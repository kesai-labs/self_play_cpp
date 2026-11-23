// spc_eval_select_actions (src/gpu/kernels/eval_actions.cu) against PyTorch: the actions the reference's evaluation
// gives (pytorch.py sample_logits, action_selection mean and mode, under bf16 autocast, eager and torch.compile'd
// alike) for 3,072 rows of logits of a float32 head and of a bf16 head, bit for bit
// (tests/golden/eval/eval_actions.safetensors, tools/export_eval_goldens.py actions); and against the plain C++
// model (src/gpu/reference/eval_actions_reference.hpp), equal up to one bf16 step of the mean.
// spc_eval_policy_outputs against the replay capture's values for the same logits (eval_replay.py capture_frame):
// the class probabilities bit for bit, the argmax class exactly, the entropy within a tolerance (PyTorch's eager and
// compiled entropies differ from each other by as much).
#include "base/float_formats.hpp"
#include "gpu/device.hpp"
#include "gpu/reference/eval_actions_reference.hpp"
#include "io/safetensors.hpp"
#include "tests/harness/test_harness.hpp"

#include <bit>
#include <cmath>
#include <format>
#include <print>
#include <string>
#include <vector>

namespace {

using namespace spc;

constexpr int CLASSES = SPC_EVAL_ACTION_CLASSES;

struct Golden {
    SafetensorsFile file;
    int rows = 0;

    std::vector<float> floats(const std::string &name) const {
        const TensorEntry *entry = file.find(name);
        SPC_CHECK(entry != nullptr, "golden tensor {} missing", name);
        std::span<const float> values = tensor_entry_as_span<float>(*entry, "F32");
        return {values.begin(), values.end()};
    }
};

Golden load_golden() {
    auto file = safetensors_read(std::string(SPC_REPO_ROOT) + "/tests/golden/eval/eval_actions.safetensors");
    SPC_CHECK(file.has_value(), "{} (regenerate with tools/export_eval_goldens.py actions)", file.error());
    Golden golden{.file = std::move(*file), .rows = 0};
    golden.rows = (int) golden.file.find("logits_f32")->shape[0];
    return golden;
}

// The table as ocean/torch.py builds it from the physical jerks, in float32.
SpcEvalActionTable table_from(const std::vector<float> &physical) {
    SpcEvalActionTable table{};
    float long_min = physical[0], long_max = physical[0], lat_max = physical[1];
    for (int k = 0; k < CLASSES; ++k) {
        table.physical[k][0] = physical[2 * k];
        table.physical[k][1] = physical[2 * k + 1];
        long_min = std::min(long_min, physical[2 * k]);
        long_max = std::max(long_max, physical[2 * k]);
        lat_max = std::max(lat_max, physical[2 * k + 1]);
    }
    table.long_negative_scale = -long_min;
    table.long_positive_scale = long_max;
    table.lateral_scale = lat_max;
    for (int k = 0; k < CLASSES; ++k) {
        const float jerk = table.physical[k][0];
        table.normalized[k][0] = jerk < 0.0f ? jerk / -long_min : jerk / long_max;
        table.normalized[k][1] = table.physical[k][1] / lat_max;
    }
    return table;
}

std::vector<float> run_kernel(gpu::Device &device, const std::vector<float> &logits, int rows, int selection,
                              const SpcEvalActionTable &table) {
    float *device_logits = gpu::device_alloc<float>(device, (size_t) rows * CLASSES, "logits");
    float *device_actions = gpu::device_alloc<float>(device, (size_t) rows * 2, "actions");
    gpu::device_upload(device, device_logits, std::span<const float>(logits.data(), (size_t) rows * CLASSES));
    SPC_CUDA(spc_eval_select_actions(device.stream, device_logits, rows, selection, table, device_actions));
    return gpu::device_download(device, device_actions, (size_t) rows * 2);
}

int bit_mismatches(const std::vector<float> &actual, const std::vector<float> &expected, size_t count) {
    int mismatches = 0;
    for (size_t index = 0; index < count; ++index) {
        mismatches += std::bit_cast<uint32_t>(actual[index]) != std::bit_cast<uint32_t>(expected[index]) ? 1 : 0;
    }
    return mismatches;
}

void check_head(const char *head) {
    const Golden golden = load_golden();
    const SpcEvalActionTable table = table_from(golden.floats("action_table_physical"));
    std::vector<float> logits;
    if (std::string(head) == "f32") {
        logits = golden.floats("logits_f32");
    } else {
        std::span<const int16_t> bits = tensor_entry_as_span<int16_t>(*golden.file.find("logits_bf16_bits"), "I16");
        for (int16_t value : bits) logits.push_back(bf16_bits_to_f32((uint16_t) value));
    }
    gpu::Device device;
    gpu::device_open(device, 0);
    for (int selection : {(int) SPC_EVAL_ACTION_MEAN, (int) SPC_EVAL_ACTION_MODE}) {
        const std::string name = std::string(selection == SPC_EVAL_ACTION_MEAN ? "mean_" : "mode_") + head;
        const std::vector<float> eager = golden.floats(name + "_eager");
        CHECK_EQ(bit_mismatches(eager, golden.floats(name + "_compiled"), eager.size()), 0);
        // every row, then a count that leaves a partial warp and a single row
        for (int rows : {golden.rows, golden.rows - 5, 1}) {
            const std::vector<float> actions = run_kernel(device, logits, rows, selection, table);
            const int mismatches = bit_mismatches(actions, eager, (size_t) rows * 2);
            CHECK_EQ(mismatches, 0);
            if (mismatches != 0) std::print(stderr, "  {} with {} rows: {} values differ\n", name, rows, mismatches);
        }
        // the plain model: mode exactly, mean within one bf16 step (2^-8 at 1, 2^-9 below 0.5, ...), or within 1e-6
        // of the tensor core's exact 0 where it drops products far below the largest (the rows with two equal
        // maxima of opposite lateral jerk)
        std::vector<float> modelled((size_t) golden.rows * 2);
        reference::eval_select_actions(logits.data(), golden.rows, selection, table, modelled.data());
        int exact = 0;
        for (size_t index = 0; index < modelled.size(); ++index) {
            exact += modelled[index] == eager[index] ? 1 : 0;
            const float step = std::ldexp(1.0f, std::ilogb(std::max(std::fabs(eager[index]), 1e-30f)) - 7);
            const float difference = std::fabs(modelled[index] - eager[index]);
            CHECK(difference <= step || (eager[index] == 0.0f && difference <= 1e-6f));
        }
        if (selection == SPC_EVAL_ACTION_MODE) CHECK_EQ(exact, (int) modelled.size());
        CHECK(exact >= (int) modelled.size() * 99 / 100);
    }
    gpu::device_close(device);
}

}  // namespace

// The replay outputs for one head's logits: probs bit for bit, classes exactly, entropy to within
// 2e-6 + tolerance * |entropy| of both of PyTorch's (eager and compiled).
void check_policy_outputs(const char *head, float tolerance) {
    const Golden golden = load_golden();
    const bool bf16 = std::string(head) == "bf16";
    std::vector<float> logits;
    if (!bf16) {
        logits = golden.floats("logits_f32");
    } else {
        std::span<const int16_t> bits = tensor_entry_as_span<int16_t>(*golden.file.find("logits_bf16_bits"), "I16");
        for (int16_t value : bits) logits.push_back(bf16_bits_to_f32((uint16_t) value));
    }
    const std::vector<float> probs = golden.floats(std::string("probs_") + head);
    gpu::Device device;
    gpu::device_open(device, 0);
    float *device_logits = gpu::device_alloc<float>(device, logits.size(), "logits");
    float *device_probs = gpu::device_alloc<float>(device, logits.size(), "probs");
    float *device_entropy = gpu::device_alloc<float>(device, (size_t) golden.rows, "entropy");
    float *device_classes = gpu::device_alloc<float>(device, (size_t) golden.rows, "classes");
    gpu::device_upload(device, device_logits, std::span<const float>(logits));
    for (int rows : {golden.rows, golden.rows - 5, 1}) {
        SPC_CUDA(spc_eval_policy_outputs(device.stream, device_logits, rows, bf16 ? 1 : 0, device_probs,
                                         device_entropy, device_classes));
        const std::vector<float> actual_probs = gpu::device_download(device, device_probs, (size_t) rows * CLASSES);
        const std::vector<float> entropy = gpu::device_download(device, device_entropy, (size_t) rows);
        const std::vector<float> classes = gpu::device_download(device, device_classes, (size_t) rows);
        CHECK_EQ(bit_mismatches(actual_probs, probs, (size_t) rows * CLASSES), 0);
        for (const char *kind : {"eager", "compiled"}) {
            const std::vector<float> expected_classes = golden.floats(std::format("class_{}_{}", head, kind));
            const std::vector<float> expected_entropy = golden.floats(std::format("entropy_{}_{}", head, kind));
            CHECK_EQ(bit_mismatches(classes, expected_classes, (size_t) rows), 0);
            float worst = 0.0f;
            int outside = 0;
            for (int row = 0; row < rows; ++row) {
                const float difference = std::fabs(entropy[row] - expected_entropy[row]);
                worst = std::max(worst, difference / std::max(std::fabs(expected_entropy[row]), 1e-6f));
                outside += difference > 2e-6f + tolerance * std::fabs(expected_entropy[row]) ? 1 : 0;
            }
            CHECK_EQ(outside, 0);
            if (rows == golden.rows) std::print("  entropy {} vs {}: largest relative difference {:.3g}\n", head, kind, worst);
        }
    }
    gpu::device_close(device);
}

TEST_CASE(float32_head_actions_match_pytorch) { check_head("f32"); }
TEST_CASE(bf16_head_actions_match_pytorch) { check_head("bf16"); }

TEST_CASE(float32_head_replay_outputs_match_pytorch) { check_policy_outputs("f32", 1e-4f); }
TEST_CASE(bf16_head_replay_outputs_match_pytorch) { check_policy_outputs("bf16", 1e-4f); }

TEST_CASE(bad_arguments_are_rejected) {
    gpu::Device device;
    gpu::device_open(device, 0);
    float *buffer = gpu::device_alloc<float>(device, 64, "buffer");
    SpcEvalActionTable table{};
    CHECK(spc_eval_select_actions(device.stream, buffer, 0, SPC_EVAL_ACTION_MEAN, table, buffer) != 0);
    CHECK(spc_eval_select_actions(device.stream, buffer, 1, 7, table, buffer) != 0);
    CHECK(spc_eval_select_actions(device.stream, nullptr, 1, SPC_EVAL_ACTION_MODE, table, buffer) != 0);
    gpu::device_close(device);
}
