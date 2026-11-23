// Development tool (not a test): runs the policy of spc_eval on observation rows that the reference's evaluation
// recorded and compares logits, values and actions bit for bit. Run from eval/:
//   eval_policy_probe <probe.safetensors> <benchmark> load_model_path=<run>/final_model.safetensors [key=value]...
// The probe file holds "observations" f32 [rows][row values], "logits" f32 [rows][12], "values" f32 [rows][1] and
// "actions" f32 [rows][2] of the reference (eager PyTorch), for the same benchmark settings.
#include "eval/eval_config.hpp"
#include "eval/eval_runner.hpp"
#include "base/float_formats.hpp"
#include "io/safetensors.hpp"

#include <bit>
#include <cmath>
#include <cstdlib>
#include <print>

using namespace spc;

namespace {

std::vector<float> floats(const SafetensorsFile &file, const char *name) {
    const TensorEntry *entry = file.find(name);
    SPC_CHECK(entry != nullptr, "probe file lacks {}", name);
    std::span<const float> values = tensor_entry_as_span<float>(*entry, "F32");
    return {values.begin(), values.end()};
}

void compare(const char *what, const std::vector<float> &ours, const std::vector<float> &reference) {
    SPC_CHECK(ours.size() == reference.size(), "{}: {} values, the reference {}", what, ours.size(), reference.size());
    size_t identical = 0;
    double max_difference = 0.0;
    size_t first_difference = ours.size();
    for (size_t index = 0; index < ours.size(); ++index) {
        if (std::bit_cast<uint32_t>(ours[index]) == std::bit_cast<uint32_t>(reference[index])) {
            ++identical;
        } else if (first_difference == ours.size()) {
            first_difference = index;
        }
        max_difference = std::max(max_difference, (double) std::fabs(ours[index] - reference[index]));
    }
    std::println("{}: {} of {} bit-identical, largest difference {:.3g}{}", what, identical, ours.size(), max_difference,
                 first_difference < ours.size() ? std::format(", first at {} ({} against {})", first_difference,
                                                              ours[first_difference], reference[first_difference])
                                                : std::string());
}

}  // namespace

int main(int argc, char **argv) {
    if (argc < 4) {
        std::println(stderr, "usage: eval_policy_probe <probe.safetensors> <benchmark> load_model_path=... [key=value]...");
        return 2;
    }
    auto probe = safetensors_read(argv[1]);
    SPC_CHECK(probe.has_value(), "{}", probe.error());
    std::vector<std::string> overrides(argv + 3, argv + argc);
    auto arguments = eval_parse_arguments(overrides);
    SPC_CHECK(arguments.has_value(), "{}", arguments.error());
    auto benchmark_file = load_benchmark_file(arguments->eval.benchmark_config);
    SPC_CHECK(benchmark_file.has_value(), "{}", benchmark_file.error());
    auto setup = eval_setup(*arguments, argv[2], *benchmark_file, std::nullopt, std::nullopt);
    SPC_CHECK(setup.has_value(), "{}", setup.error());

    gpu::Device device;
    gpu::device_open(device, 0);
    Policy policy;
    eval_load_policy(device, policy, *setup);
    const std::vector<float> observations = floats(*probe, "observations");
    const int row_floats = policy.shape.observation.row_float_count;
    const int rows = (int) (observations.size() / (size_t) row_floats);
    std::println("{} rows of {} values (the probe holds {} values)", rows, row_floats, observations.size());
    InferenceWorkspace workspace;
    inference_workspace_create(device, workspace, policy.shape, rows);
    if (std::getenv("PROBE_F16") != nullptr) {
        // the rollouts' path: the rows as f16 (the probe file then holds f16-representable values)
        std::vector<uint16_t> rows_f16(observations.size());
        for (size_t index = 0; index < observations.size(); ++index) rows_f16[index] = f32_to_f16_bits(observations[index]);
        uint16_t *device_rows = gpu::device_alloc<uint16_t>(device, rows_f16.size(), "probe.observations_f16");
        gpu::device_upload(device, device_rows, rows_f16);
        policy_forward_inference(device, policy, workspace, device_rows, nullptr, rows);
        std::println("f16 rows");
    } else {
        float *device_observations = gpu::device_alloc<float>(device, observations.size(), "probe.observations");
        gpu::device_upload(device, device_observations, observations);
        policy_forward_inference_f32(device, policy, workspace, device_observations, nullptr, rows);
    }
    float *device_actions = gpu::device_alloc<float>(device, (size_t) rows * 2, "probe.actions");
    SPC_CUDA(spc_eval_select_actions(device.stream, workspace.logits, rows, SPC_EVAL_ACTION_MEAN, eval_action_table(),
                                     device_actions));
    compare("logits", gpu::device_download(device, workspace.logits, (size_t) rows * 12), floats(*probe, "logits"));
    compare("values", gpu::device_download(device, workspace.values, (size_t) rows), floats(*probe, "values"));
    compare("actions", gpu::device_download(device, device_actions, (size_t) rows * 2), floats(*probe, "actions"));
    gpu::device_close(device);
    return 0;
}
