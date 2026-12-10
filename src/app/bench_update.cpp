// spc_bench: times the GPU side of the trainer on synthetic data, stage by stage.
//
//   spc_bench [minibatch_rows] [chunk_rows] [inference_rows] [repeats] [design] [fp8] [optimizer]
//     The defaults of design, fp8 and optimizer are the trainer's (since 2026-12-01): second_bf16_heads_shared,
//     native and muon. (Measurements from before 2026-12-01 name all three or had reference, disabled and adamw.)
//     fp8: disabled (extensions.fp8_emulation=disabled; the default for the designs with float32 heads), emulated
//     (extensions.fp8_emulation=all), native (and fp8_kernels=native, with the trainer's default scales,
//     fp8_scaling=tensor_sticky; the default for the designs with bf16 heads),
//     native_tensor (native with fp8_scaling=tensor: the emulation's numbers) or nvfp4 (native with
//     fp8_scaling=nvfp4: the trunk's forward products and input gradients on 4-bit operands; needs the shared
//     design); the FP8 modes need a design with the ReLU trunk and bf16 heads
//     optimizer: muon (the trainer's: Muon for the hidden matrices, AdamW for the rest; its steps show as the stage
//     "optimizer step: muon"; the default) or adamw (AdamW for every parameter: the reference's update, which the
//     trainer no longer runs, for comparison)
//   spc_bench peak [seconds]       the tensor-core peak measurements repeated back to back (see run_peak)
//   spc_bench fp8 [rows] [repeats] the trunk's weight gradients: bf16, native FP8, cuBLASLt FP8 (bench_fp8.cpp)
//
// design (policy/policy.hpp, PolicyDesign): reference (GELU trunk, LayerNorm encoders), relu (ReLU trunk), rms
// (RMSNorm encoders), second (both: the second network design), second_bf16_heads (the second design with
// policy.fp32_heads: false), second_bf16_heads_shared (that with one backbone for actor and critic,
// extensions.shared_network: true; the default).
//
// Prints, for the PPO update of one minibatch and for the rollout's inference pass, the wall time of every stage
// (gpu::device_stage) and the resulting model-FLOP utilisation against the measured tensor-core peak. Stage
// profiling waits for the GPU at every stage boundary, so the per-stage times add a little overhead; the totals
// are measured once more without profiling.
#include "comm/comm.hpp"
#include "base/float_formats.hpp"
#include "gpu/tensor_core_peak.hpp"
#include "policy/policy_init.hpp"
#include "ppo/policy_config.hpp"
#include "ppo/ppo_update.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <numeric>
#include <print>
#include <random>
#include <string_view>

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

// Observation rows with plausible content: values in [-1, 1], valid traffic-control indices, and valid-slot counts.
// When realistic_occupancy is true (default), valid-slot counts match real training rows (AGENTS.md section 4.1:
// lanes ~34.8/35, boundaries ~30.0/30, partners ~17.1/20, traffic controls ~3.5/4) rather than half-empty rows.
std::vector<uint16_t> synthetic_observations(const PolicyShape &shape, int64_t rows, uint32_t seed,
                                             bool realistic_occupancy = true) {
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
                int count = 0;
                if (!realistic_occupancy) {
                    count = (int) (rng() % (uint32_t) (block.slot_count + 1));
                } else if (block.slot_count == 35) {
                    // lane: mean ~34.8 / 35
                    const uint32_t draw = rng() % 100u;
                    count = draw < 90u ? 35 : (draw < 97u ? 34 : 30 + (int) (draw % 4u));
                } else if (block.slot_count == 30) {
                    // boundary: mean ~30.0 / 30
                    count = (rng() % 100u) == 0u ? 29 : 30;
                } else if (block.slot_count == 20) {
                    // partner: mean ~17.1 / 20
                    const uint32_t draw = rng() % 100u;
                    count = draw < 30u ? 20 : (draw < 80u ? 15 + (int) (draw % 5u) : 10 + (int) (draw % 6u));
                } else if (block.slot_count == 4) {
                    // traffic control: mean ~3.5 / 4
                    const uint32_t draw = rng() % 10u;
                    count = draw < 6u ? 4 : (draw < 9u ? 3 : 2);
                } else {
                    count = block.slot_count;
                }
                values[block.count_column] = f32_to_f16_bits((float) count);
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

// model_flops_per_repeat: flops_per_repeat with the native FP8 products weighted by bf16 peak / FP8 peak (MFU)
void print_profile(const gpu::StageProfile &profile, int repeats, double flops_per_repeat, double model_flops_per_repeat,
                   double peak) {
    double total = 0.0;
    for (const gpu::StageProfile::Entry &entry : profile.entries) total += entry.seconds;
    std::vector<gpu::StageProfile::Entry> sorted = profile.entries;
    std::sort(sorted.begin(), sorted.end(), [](const auto &left, const auto &right) { return left.seconds > right.seconds; });
    for (const gpu::StageProfile::Entry &entry : sorted) {
        std::println("  {:<36} {:9.3f} ms {:6.1f} %", entry.name, 1e3 * entry.seconds / repeats, 100.0 * entry.seconds / total);
    }
    std::println("  {:<36} {:9.3f} ms          {:.1f} TFLOP/s, MFU {:.1f} % (with profiling waits)", "total",
                 1e3 * total / repeats, flops_per_repeat * repeats / total / 1e12,
                 100.0 * model_flops_per_repeat * repeats / total / peak);
}

}  // namespace

// `spc_bench peak <seconds>`: the tensor-core peak measurements of the MFU metrics (about a second of pure
// tensor-core multiplies each, bf16 then FP8) repeated back to back, to see whether the GPU holds those rates under
// sustained load (power cap, temperature). Watch `nvidia-smi --query-gpu=power.draw,clocks_throttle_reasons.active`
// next to it.
int run_peak(double seconds) {
    gpu::Device device;
    gpu::device_open(device, 0);
    const double start = now_seconds();
    double first_bf16 = 0.0, first_fp8 = 0.0;
    while (now_seconds() - start < seconds) {
        const double bf16 = gpu::measure_tensor_core_peak_flops_per_second(device, gpu::TensorCorePrecision::bf16);
        const double fp8 = gpu::measure_tensor_core_peak_flops_per_second(device, gpu::TensorCorePrecision::fp8);
        if (first_bf16 == 0.0) first_bf16 = bf16, first_fp8 = fp8;
        std::println("{:6.1f} s: tensor-core peak bf16 {:.1f} TFLOP/s ({:.1f} % of the first), FP8 {:.1f} TFLOP/s "
                     "({:.1f} %)",
                     now_seconds() - start, bf16 / 1e12, 100.0 * bf16 / first_bf16, fp8 / 1e12, 100.0 * fp8 / first_fp8);
    }
    gpu::device_close(device);
    return 0;
}

namespace spc {
int run_fp8_bench(int argc, char **argv);  // bench_fp8.cpp
}

int main(int argc, char **argv) {
    if (argc > 1 && std::string_view(argv[1]) == "peak") return run_peak(argc > 2 ? std::atof(argv[2]) : 20.0);
    if (argc > 1 && std::string_view(argv[1]) == "fp8") return spc::run_fp8_bench(argc, argv);
    const int64_t minibatch_rows = argc > 1 ? std::atoll(argv[1]) : 65536;
    const int chunk_rows = argc > 2 ? std::atoi(argv[2]) : 65536;
    const int inference_rows = argc > 3 ? std::atoi(argv[3]) : 8192;
    const int repeats = argc > 4 ? std::atoi(argv[4]) : 5;
    const std::string_view design_name = argc > 5 ? argv[5] : "second_bf16_heads_shared";
    PolicyDesign design;
    const bool shared = design_name == "second_bf16_heads_shared";
    const bool bf16_heads = design_name == "second_bf16_heads" || shared;
    const bool second_design = design_name == "second" || bf16_heads;
    if (design_name == "relu" || second_design) design.trunk_activation = TrunkActivation::relu;
    if (design_name == "rms" || second_design) design.encoder_norm = EncoderNorm::rms_norm;
    if (bf16_heads) design.fp32_heads = false;
    design.shared_network = shared;
    if (design_name != "reference" && design_name != "relu" && design_name != "rms" && !second_design) {
        std::println(stderr,
                     "unknown design '{}': reference, relu, rms, second, second_bf16_heads or second_bf16_heads_shared",
                     design_name);
        return 2;
    }
    // FP8: disabled, emulated (extensions.fp8_emulation=all), native (and extensions.fp8_kernels=native) or
    // native_tensor (native with extensions.fp8_scaling=tensor). The options are the trainer's for these settings
    // (trainer_fp8_options), so every setting that is not named has the trainer's default and the benchmark times
    // what a training runs: native lets the trunk's gradient scales stay, as fp8_scaling=tensor_sticky does.
    const std::string_view fp8_name = argc > 6 ? argv[6] : (bf16_heads ? "native" : "disabled");
    TrainerConfig fp8_config;  // from disabled (the defaults are native FP8), then the mode's settings
    fp8_config.extensions.fp8_emulation = Fp8EmulationKind::disabled;
    fp8_config.extensions.fp8_kernels = Fp8KernelsKind::emulated;
    if (fp8_name == "emulated" || fp8_name == "native" || fp8_name == "native_tensor" || fp8_name == "nvfp4") {
        fp8_config.extensions.fp8_emulation = Fp8EmulationKind::all;
        if (fp8_name != "emulated") fp8_config.extensions.fp8_kernels = Fp8KernelsKind::native;
        if (fp8_name == "native_tensor") fp8_config.extensions.fp8_scaling = Fp8ScalingKind::tensor;
        if (fp8_name == "nvfp4") fp8_config.extensions.fp8_scaling = Fp8ScalingKind::nvfp4;
    } else if (fp8_name != "disabled") {
        std::println(stderr, "unknown FP8 mode '{}': disabled, emulated, native, native_tensor or nvfp4", fp8_name);
        return 2;
    }
    const Fp8Options fp8 = trainer_fp8_options(fp8_config);
    const std::string_view optimizer = argc > 7 ? argv[7] : "muon";
    if (optimizer != "adamw" && optimizer != "muon") {
        std::println(stderr, "unknown optimizer '{}': adamw or muon", optimizer);
        return 2;
    }
    const std::string_view occupancy = argc > 8 ? argv[8] : "real";
    if (occupancy != "real" && occupancy != "half") {
        std::println(stderr, "unknown occupancy '{}': real or half", occupancy);
        return 2;
    }
    const bool realistic_occupancy = occupancy == "real";
    const int64_t transition_count = std::max<int64_t>(minibatch_rows * 2, inference_rows);

    gpu::Device device;
    gpu::device_open(device, 0);
    Comm comm;
    PolicyShape shape = policy_shape(PolicyObservationLayout{}, PolicySizes{}, design);
    Policy policy;
    policy_create(device, policy, shape);
    policy_upload_params(device, policy, policy_init_params(policy.layout, 1));
    if (fp8.emulation != Fp8Emulation::disabled) policy_set_fp8(device, policy, fp8);
    PolicyFlops flops = policy_matmul_flops_per_transition(shape, fp8);
    double peak = gpu::measure_tensor_core_peak_flops_per_second(device, gpu::TensorCorePrecision::bf16);
    // MFU counts the native FP8 products against the FP8 peak (trainer_flop_window): an FP8 FLOP weighs peak / fp8_peak
    const double fp8_peak = flops.forward_fp8 > 0.0
                                ? gpu::measure_tensor_core_peak_flops_per_second(device, gpu::TensorCorePrecision::fp8)
                                : 0.0;
    // ... and the FP4 products of an NVFP4 trunk against the FP4 peak
    const double fp4_peak = flops.forward_fp4 > 0.0
                                ? gpu::measure_tensor_core_peak_flops_per_second(device, gpu::TensorCorePrecision::fp4)
                                : 0.0;
    auto peak_weighted = [&](double all, double fp8_part, double fp4_part) {
        double weighted = all;
        if (fp8_peak > 0.0) weighted += fp8_part * (peak / fp8_peak - 1.0);
        if (fp4_peak > 0.0) weighted += fp4_part * (peak / fp4_peak - 1.0);
        return weighted;
    };
    std::println("{}: tensor-core peak {:.1f} TFLOP/s (FP8 {:.1f}, FP4 {:.1f}); {} minibatch rows in chunks of {}, {} "
                 "inference rows; design {} ({} trunk, {} encoders, {} heads, {}), FP8 {}, optimizer {}",
                 device.name, peak / 1e12, fp8_peak / 1e12, fp4_peak / 1e12, minibatch_rows, chunk_rows, inference_rows,
                 design_name,
                 trunk_activation_name(design.trunk_activation), encoder_norm_name(design.encoder_norm),
                 head_precision_name(design.fp32_heads),
                 design.shared_network ? "one shared backbone" : "a backbone each for actor and critic", fp8_name,
                 optimizer);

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
    const std::vector<uint16_t> host_observations =
        synthetic_observations(shape, transition_count, 3, realistic_occupancy);
    PolicySlotStats update_slot_stats, inference_slot_stats;
    policy_accumulate_slot_stats(shape, host_observations.data(), row_index.data(), minibatch_rows, update_slot_stats);
    policy_accumulate_slot_stats(shape, host_observations.data(), nullptr, inference_rows, inference_slot_stats);
    const PolicyFlops update_flops_spec = policy_matmul_flops_per_transition(shape, fp8, &update_slot_stats);
    const PolicyFlops inference_flops_spec = policy_matmul_flops_per_transition(shape, fp8, &inference_slot_stats);
    double valid_sum = 0.0, cap_sum = 0.0;
    for (size_t e = 0; e < shape.encoders.size(); ++e) {
        if (shape.encoders[e].obs.count_column < 0) continue;
        valid_sum += update_slot_stats.valid_slot_sum[e];
        cap_sum += (double) update_slot_stats.row_count * (double) shape.encoders[e].obs.slot_count;
    }
    if (cap_sum > 0.0) {
        std::println("true model FLOPs (observed {:.1f} % valid slots, 1-winner max-pool bwd): {:.2f} M fwd, {:.2f} M "
                     "fwd+bwd per transition",
                     100.0 * valid_sum / cap_sum, inference_flops_spec.forward / 1e6,
                     update_flops_spec.forward_and_backward / 1e6);
    }
    RolloutView rollout{
        .observations = upload(device, host_observations, "observations"),
        .actions = upload(device, actions, "actions"),
        .logprobs = upload(device, logprobs, "logprobs"),
        .values = upload(device, values, "values"),
        .advantages = upload(device, advantages, "advantages"),
    };
    int32_t *device_row_index = upload(device, row_index, "row_index");

    UpdateWorkspace workspace;
    update_workspace_create(device, workspace, policy, chunk_rows, minibatch_rows, optimizer == "muon");
    InferenceWorkspace inference;
    inference_workspace_create(device, inference, shape, inference_rows);
    PpoSettings settings;
    settings.muon = optimizer == "muon";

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
    const double update_flops = (double) minibatch_rows * update_flops_spec.forward_and_backward;
    const double update_model_flops =
        (double) minibatch_rows *
        peak_weighted(update_flops_spec.forward_and_backward, update_flops_spec.forward_and_backward_fp8,
                      update_flops_spec.forward_and_backward_fp4);
    double start = now_seconds();
    for (int repeat = 0; repeat < repeats; ++repeat) run_update();
    gpu::device_synchronize(device);
    double update_seconds = (now_seconds() - start) / repeats;
    std::println("\nupdate of one minibatch: {:.2f} ms = {:.0f} transitions/s, {:.1f} TFLOP/s, MFU {:.1f} %",
                 1e3 * update_seconds, (double) minibatch_rows / update_seconds, update_flops / update_seconds / 1e12,
                 100.0 * update_model_flops / update_seconds / peak);
    gpu::StageProfile update_profile;
    device.stage_profile = &update_profile;
    for (int repeat = 0; repeat < repeats; ++repeat) run_update();
    gpu::device_stage_end(device);
    device.stage_profile = nullptr;
    print_profile(update_profile, repeats, update_flops, update_model_flops, peak);

    // ---- inference, with the trainer's default head (first layer on the tensor cores) and with the float32 head
    const double inference_flops = (double) inference_rows * inference_flops_spec.forward;
    const double inference_model_flops =
        (double) inference_rows *
        peak_weighted(inference_flops_spec.forward, inference_flops_spec.forward_fp8, inference_flops_spec.forward_fp4);
    const int inference_repeats = repeats * 20;
    std::println("");
    for (bool head_on_tensor_cores : {true, false}) {
        if (!design.fp32_heads && !head_on_tensor_cores) break;  // bf16 heads have one inference path
        policy.inference_head_on_tensor_cores = head_on_tensor_cores;
        for (int repeat = 0; repeat < 3; ++repeat) run_inference();
        gpu::device_synchronize(device);
        start = now_seconds();
        for (int repeat = 0; repeat < inference_repeats; ++repeat) run_inference();
        gpu::device_synchronize(device);
        double inference_seconds = (now_seconds() - start) / inference_repeats;
        std::println("inference of {} rows{}: {:.3f} ms = {:.0f} rows/s, {:.1f} TFLOP/s, MFU {:.1f} %", inference_rows,
                     head_on_tensor_cores ? "" : " with the float32 head", 1e3 * inference_seconds,
                     inference_rows / inference_seconds, inference_flops / inference_seconds / 1e12,
                     100.0 * inference_model_flops / inference_seconds / peak);
        // its stages (the waits between them cost more here than in the update: the passes are short)
        gpu::StageProfile inference_profile;
        device.stage_profile = &inference_profile;
        for (int repeat = 0; repeat < inference_repeats; ++repeat) run_inference();
        gpu::device_stage_end(device);
        device.stage_profile = nullptr;
        print_profile(inference_profile, inference_repeats, inference_flops, inference_model_flops, peak);
    }
    gpu::device_close(device);
    return 0;
}
