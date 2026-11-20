// spc_bench: times the GPU side of the trainer on synthetic data, stage by stage.
//
//   spc_bench [minibatch_rows] [chunk_rows] [inference_rows] [repeats]
//
// Prints, for the PPO update of one minibatch and for the rollout's inference pass, the wall time of every stage
// (gpu::device_stage) and the resulting model-FLOP utilisation against the measured tensor-core peak. Stage
// profiling waits for the GPU at every stage boundary, so the per-stage times add a little overhead; the totals
// are measured once more without profiling.
#include "comm/comm.hpp"
#include "base/float_formats.hpp"
#include "gpu/tensor_core_peak.hpp"
#include "policy/policy_init.hpp"
#include "ppo/ppo_update.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <numeric>
#include <print>
#include <random>

namespace {

using namespace spc;

double now_seconds() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

template <class Element>
Element *upload(gpu::Device &device, const std::vector<Element> &host, const char *name) {
    Element *pointer = gpu::device_alloc<Element>(device, host.size(), name);
    gpu::device_upload(device, pointer, host);
    return pointer;
}

// Observation rows with plausible content: values in [-1, 1], valid traffic-control indices, slot counts spread
// over their range.
std::vector<uint16_t> synthetic_observations(const PolicyShape &shape, int64_t rows, uint32_t seed) {
    const PolicyObservationLayout &layout = shape.observation;
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
    std::vector<uint16_t> observations((size_t) rows * layout.row_float_count);
    // a table of random half floats is enough and much faster than converting every value
    std::vector<uint16_t> table(4096);
    for (uint16_t &value : table) value = f32_to_f16_bits(uniform(rng));
    for (uint16_t &value : observations) value = table[rng() & 4095];
    for (const EncoderShape &encoder : shape.encoders) {
        const SpcObsBlock &block = encoder.obs;
        for (int64_t row = 0; row < rows; ++row) {
            uint16_t *values = &observations[(size_t) row * layout.row_float_count];
            if (block.count_column >= 0) {
                values[block.count_column] = f32_to_f16_bits((float) (rng() % (uint32_t) (block.slot_count + 1)));
            }
            if (block.one_hot_type_count == 0) continue;
            for (int slot = 0; slot < block.slot_count; ++slot) {
                uint16_t *slot_values = values + block.column_offset + slot * block.raw_feature_count;
                slot_values[block.raw_feature_count - 2] = f32_to_f16_bits((float) (rng() % (uint32_t) block.one_hot_type_count));
                slot_values[block.raw_feature_count - 1] = f32_to_f16_bits((float) (rng() % (uint32_t) block.one_hot_state_count));
            }
        }
    }
    return observations;
}

void print_profile(const gpu::StageProfile &profile, int repeats, double flops_per_repeat, double peak) {
    double total = 0.0;
    for (const gpu::StageProfile::Entry &entry : profile.entries) total += entry.seconds;
    std::vector<gpu::StageProfile::Entry> sorted = profile.entries;
    std::sort(sorted.begin(), sorted.end(), [](const auto &left, const auto &right) { return left.seconds > right.seconds; });
    for (const gpu::StageProfile::Entry &entry : sorted) {
        std::println("  {:<36} {:9.3f} ms {:6.1f} %", entry.name, 1e3 * entry.seconds / repeats, 100.0 * entry.seconds / total);
    }
    std::println("  {:<36} {:9.3f} ms          {:.1f} TFLOP/s = {:.1f} % of the peak (with profiling waits)", "total",
                 1e3 * total / repeats, flops_per_repeat * repeats / total / 1e12,
                 100.0 * flops_per_repeat * repeats / total / peak);
}

}  // namespace

int main(int argc, char **argv) {
    const int64_t minibatch_rows = argc > 1 ? std::atoll(argv[1]) : 65536;
    const int chunk_rows = argc > 2 ? std::atoi(argv[2]) : 65536;
    const int inference_rows = argc > 3 ? std::atoi(argv[3]) : 8192;
    const int repeats = argc > 4 ? std::atoi(argv[4]) : 5;
    const int64_t transition_count = std::max<int64_t>(minibatch_rows * 2, inference_rows);

    gpu::Device device;
    gpu::device_open(device, 0);
    Comm comm;
    PolicyShape shape = policy_shape(PolicyObservationLayout{}, PolicySizes{});
    Policy policy;
    policy_create(device, policy, shape);
    policy_upload_params(device, policy, policy_init_params(policy.layout, 1));
    PolicyFlops flops = policy_matmul_flops_per_transition(shape);
    double peak = gpu::measure_tensor_core_peak_flops_per_second(device);
    std::println("{}: tensor-core peak {:.1f} TFLOP/s; {} minibatch rows in chunks of {}, {} inference rows", device.name,
                 peak / 1e12, minibatch_rows, chunk_rows, inference_rows);

    std::mt19937 rng(7);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<int32_t> actions(transition_count), row_index(minibatch_rows);
    std::vector<float> logprobs(transition_count), values(transition_count), advantages(transition_count);
    for (int64_t index = 0; index < transition_count; ++index) {
        actions[index] = (int32_t) (rng() % (uint32_t) shape.sizes.action_count);
        logprobs[index] = -2.48f + 0.1f * normal(rng);
        values[index] = normal(rng);
        advantages[index] = normal(rng);
    }
    // a random subset of the transitions, as a minibatch of the update is
    std::vector<int32_t> all_rows(transition_count);
    std::iota(all_rows.begin(), all_rows.end(), 0);
    std::shuffle(all_rows.begin(), all_rows.end(), rng);
    std::copy_n(all_rows.begin(), minibatch_rows, row_index.begin());
    RolloutView rollout{
        .observations = upload(device, synthetic_observations(shape, transition_count, 3), "observations"),
        .actions = upload(device, actions, "actions"),
        .logprobs = upload(device, logprobs, "logprobs"),
        .values = upload(device, values, "values"),
        .advantages = upload(device, advantages, "advantages"),
    };
    int32_t *device_row_index = upload(device, row_index, "row_index");

    UpdateWorkspace workspace;
    update_workspace_create(device, workspace, policy, chunk_rows, minibatch_rows);
    InferenceWorkspace inference;
    inference_workspace_create(device, inference, shape, inference_rows);
    PpoSettings settings;

    auto run_update = [&]() {
        ppo_accumulate_minibatch(device, comm, policy, workspace, rollout, device_row_index, minibatch_rows, settings,
                                 0.01f, 1.0f);
        ppo_optimizer_step(device, comm, policy, workspace, settings, 1e-5);
    };
    auto run_inference = [&]() {
        policy_forward_inference(device, policy, inference, rollout.observations, nullptr, inference_rows);
    };
    run_update();  // warm-up: cuBLAS workspaces, kernel attributes
    run_inference();
    gpu::device_synchronize(device);

    // ---- update
    const double update_flops = (double) minibatch_rows * flops.forward_and_backward;
    double start = now_seconds();
    for (int repeat = 0; repeat < repeats; ++repeat) run_update();
    gpu::device_synchronize(device);
    double update_seconds = (now_seconds() - start) / repeats;
    std::println("\nupdate of one minibatch: {:.2f} ms = {:.0f} transitions/s, {:.1f} TFLOP/s, MFU {:.1f} %",
                 1e3 * update_seconds, (double) minibatch_rows / update_seconds, update_flops / update_seconds / 1e12,
                 100.0 * update_flops / update_seconds / peak);
    gpu::StageProfile update_profile;
    device.stage_profile = &update_profile;
    for (int repeat = 0; repeat < repeats; ++repeat) run_update();
    gpu::device_stage_end(device);
    device.stage_profile = nullptr;
    print_profile(update_profile, repeats, update_flops, peak);

    // ---- inference
    const double inference_flops = (double) inference_rows * flops.forward;
    const int inference_repeats = repeats * 20;
    start = now_seconds();
    for (int repeat = 0; repeat < inference_repeats; ++repeat) run_inference();
    gpu::device_synchronize(device);
    double inference_seconds = (now_seconds() - start) / inference_repeats;
    std::println("\ninference of {} rows: {:.3f} ms = {:.0f} rows/s, {:.1f} TFLOP/s, MFU {:.1f} %", inference_rows,
                 1e3 * inference_seconds, inference_rows / inference_seconds, inference_flops / inference_seconds / 1e12,
                 100.0 * inference_flops / inference_seconds / peak);
    gpu::device_close(device);
    return 0;
}
