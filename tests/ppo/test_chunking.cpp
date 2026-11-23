// The gradient of a minibatch must not depend on how the update splits it into chunks, up to rounding.
//
// Two reasons for this test:
//   1. The chunk loop itself (ppo_accumulate_minibatch): a last chunk that is shorter, whole-minibatch advantage
//      statistics, the per-chunk gather of observation rows.
//   2. Size: the trainer's default is one chunk per minibatch, 393,216 rows in production. Such a chunk stores more
//      than 2^31 lane activations (rows x 35 slots x 256), so every index into those buffers must be 64-bit. The
//      parity tests against PyTorch use a few hundred rows and cannot see a 32-bit overflow; the large case here
//      compares one big chunk with small chunks, which the parity tests do cover. It needs 20 to 35 GB of GPU
//      memory and skips itself on a device that has less free.
//
// Chunks differ in rounding only: a bf16 weight gradient is rounded once per chunk before it is added to the
// float32 gradient, and sums run in another order. Tolerance: 2 % of a tensor's largest gradient, cosine 0.9999.
#include "base/float_formats.hpp"
#include "comm/comm.hpp"
#include "policy/policy_init.hpp"
#include "ppo/ppo_update.hpp"
#include "tests/harness/test_harness.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>

namespace {

using namespace spc;

template <class Element>
Element *upload(gpu::Device &device, const std::vector<Element> &host, const char *name) {
    Element *pointer = gpu::device_alloc<Element>(device, host.size(), name);
    gpu::device_upload(device, pointer, host);
    return pointer;
}

// Observation rows with plausible content: values in [-1, 1], valid traffic-control indices, slot counts spread
// over their range (the same generator as src/app/bench_update.cpp).
std::vector<uint16_t> synthetic_observations(const PolicyShape &shape, int64_t rows, uint32_t seed) {
    const PolicyObservationLayout &layout = shape.observation;
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
    std::vector<uint16_t> observations((size_t) rows * (size_t) layout.row_float_count);
    std::vector<uint16_t> table(4096);
    for (uint16_t &value : table) value = f32_to_f16_bits(uniform(rng));
    for (uint16_t &value : observations) value = table[rng() & 4095];
    for (const EncoderShape &encoder : shape.encoders) {
        const SpcObsBlock &block = encoder.obs;
        for (int64_t row = 0; row < rows; ++row) {
            uint16_t *values = &observations[(size_t) row * (size_t) layout.row_float_count];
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

struct Problem {
    PolicyShape shape;
    std::vector<float> params;
    std::vector<uint16_t> observations;
    std::vector<int32_t> actions, row_index;
    std::vector<float> logprobs, values, advantages;
    int64_t minibatch_rows = 0;
};

// A minibatch that is a shuffled subset of twice as many transitions, as in the update.
Problem make_problem(const PolicySizes &sizes, int64_t minibatch_rows, const PolicyDesign &design = {}) {
    Problem problem;
    problem.shape = policy_shape(PolicyObservationLayout{}, sizes, design);
    problem.params = policy_init_params(param_layout(problem.shape), 1);
    problem.minibatch_rows = minibatch_rows;
    const int64_t transition_count = minibatch_rows + minibatch_rows / 4;
    problem.observations = synthetic_observations(problem.shape, transition_count, 3);
    std::mt19937 rng(7);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    problem.actions.resize((size_t) transition_count);
    problem.logprobs.resize((size_t) transition_count);
    problem.values.resize((size_t) transition_count);
    problem.advantages.resize((size_t) transition_count);
    for (int64_t index = 0; index < transition_count; ++index) {
        problem.actions[(size_t) index] = (int32_t) (rng() % (uint32_t) sizes.action_count);
        problem.logprobs[(size_t) index] = -2.48f + 0.1f * normal(rng);
        problem.values[(size_t) index] = normal(rng);
        problem.advantages[(size_t) index] = normal(rng);
    }
    std::vector<int32_t> all_rows((size_t) transition_count);
    std::iota(all_rows.begin(), all_rows.end(), 0);
    std::shuffle(all_rows.begin(), all_rows.end(), rng);
    problem.row_index.assign(all_rows.begin(), all_rows.begin() + minibatch_rows);
    return problem;
}

// The minibatch gradient with the given chunk size, on a device of its own so that its memory is free again
// afterwards.
std::vector<float> minibatch_gradient(const Problem &problem, int chunk_rows) {
    gpu::Device device;
    gpu::device_open(device, 0);
    Comm comm;
    Policy policy;
    policy_create(device, policy, problem.shape);
    policy_upload_params(device, policy, problem.params);
    RolloutView rollout{
        .observations = upload(device, problem.observations, "observations"),
        .actions = upload(device, problem.actions, "actions"),
        .logprobs = upload(device, problem.logprobs, "logprobs"),
        .values = upload(device, problem.values, "values"),
        .advantages = upload(device, problem.advantages, "advantages"),
    };
    int32_t *row_index = upload(device, problem.row_index, "row_index");
    UpdateWorkspace workspace;
    update_workspace_create(device, workspace, policy, chunk_rows, problem.minibatch_rows);
    PpoSettings settings;
    ppo_accumulate_minibatch(device, comm, policy, workspace, rollout, row_index, problem.minibatch_rows, settings, 0.01f,
                             1.0f);
    std::vector<float> gradient = gpu::device_download(device, policy.grads, (size_t) policy.layout.total_count);
    gpu::device_close(device);
    return gradient;
}

void check_gradients_agree(const Problem &problem, const std::vector<float> &actual, const std::vector<float> &expected,
                           const char *what) {
    ParamLayout layout = param_layout(problem.shape);
    REQUIRE(actual.size() == expected.size());
    double worst_error = 0.0, worst_cosine = 1.0;
    std::string worst_error_name, worst_cosine_name;
    for (const ParamTensor &tensor : layout.tensors) {
        double peak = 0.0, largest_difference = 0.0, dot = 0.0, actual_norm = 0.0, expected_norm = 0.0;
        for (int64_t i = tensor.offset; i < tensor.offset + tensor.element_count; ++i) {
            const double a = actual[(size_t) i], e = expected[(size_t) i];
            peak = std::max(peak, std::abs(e));
            largest_difference = std::max(largest_difference, std::abs(a - e));
            dot += a * e;
            actual_norm += a * a;
            expected_norm += e * e;
        }
        REQUIRE(std::isfinite(dot));
        CHECK(peak > 0.0);  // every tensor receives a gradient
        const double relative_error = largest_difference / std::max(peak, 1e-30);
        const double cosine = dot / std::max(std::sqrt(actual_norm * expected_norm), 1e-30);
        if (relative_error > worst_error) {
            worst_error = relative_error;
            worst_error_name = tensor.name;
        }
        if (cosine < worst_cosine) {
            worst_cosine = cosine;
            worst_cosine_name = tensor.name;
        }
        if (relative_error > 0.02 || cosine < 0.9999) {
            test::note(std::format("{}: {} differs: largest difference {:.4f} of the peak, cosine {:.6f}", what, tensor.name,
                                   relative_error, cosine));
        }
        CHECK(relative_error <= 0.02);
        CHECK(cosine >= 0.9999);
    }
    test::note(std::format("{}: worst difference {:.4f} of a tensor's peak ({}), worst cosine {:.6f} ({})", what,
                           worst_error, worst_error_name, worst_cosine, worst_cosine_name));
}

}  // namespace

TEST_CASE(the_minibatch_gradient_does_not_depend_on_the_chunk_size) {
    PolicySizes sizes;
    sizes.ego_width = sizes.partner_width = sizes.lane_width = sizes.boundary_width = 64;
    sizes.traffic_control_width = sizes.context_width = 64;
    sizes.hidden_width = 128;
    sizes.actor_head_width = sizes.critic_head_width = 64;
    // the reference design, the second one (ReLU trunk: masks and bias gradients per chunk; RMSNorm encoders), and
    // the second one with bf16 heads (the head's products, mask and bias gradients per chunk too)
    for (PolicyDesign design : {PolicyDesign{}, PolicyDesign{TrunkActivation::relu, EncoderNorm::rms_norm},
                                PolicyDesign{TrunkActivation::relu, EncoderNorm::rms_norm, false}}) {
        Problem problem = make_problem(sizes, 3000, design);
        std::vector<float> one_chunk = minibatch_gradient(problem, 3000);
        // 1,024 + 1,024 + 952 rows, and a chunk size that leaves a single row for the last chunk
        check_gradients_agree(problem, minibatch_gradient(problem, 1024), one_chunk, "chunks of 1,024 rows");
        check_gradients_agree(problem, minibatch_gradient(problem, 2999), one_chunk, "chunks of 2,999 rows");
        // the same chunking twice gives the same bits
        CHECK_ARRAY_EQ(minibatch_gradient(problem, 1024), minibatch_gradient(problem, 1024));
    }
}

TEST_CASE(the_memory_estimate_per_row_is_what_a_workspace_allocates_per_row) {
    // The trainer sizes its update chunks from train_workspace_bytes_per_row. Twice the rows must cost that much
    // more memory per added row (the estimate leaves out what does not grow with the rows), in every design:
    // their trunks and heads store different things, and a shared network has the critic head's buffers and a third
    // gradient buffer on top. Native FP8 adds the trunk's codes and stores the encoders' activations as codes.
    PolicySizes sizes;  // the default network
    struct Case {
        PolicyDesign design;
        Fp8Options fp8;
    };
    const PolicyDesign shared{TrunkActivation::relu, EncoderNorm::rms_norm, false, true};
    for (const Case &run : {Case{PolicyDesign{}, {}}, Case{PolicyDesign{TrunkActivation::relu, EncoderNorm::rms_norm}, {}},
                            Case{PolicyDesign{TrunkActivation::relu, EncoderNorm::rms_norm, false}, {}}, Case{shared, {}},
                            Case{shared, Fp8Options{.emulation = Fp8Emulation::all, .native = true}},
                            Case{shared, Fp8Options{.emulation = Fp8Emulation::forward, .native = true}}}) {
        const PolicyDesign &design = run.design;
        const PolicyShape shape = policy_shape(PolicyObservationLayout{}, sizes, design);
        // enough rows that the encoder kernels' partial sums grow with them (below about 40,000 rows their block
        // count sits at its floor of 8 per SM, which the estimate, taken at 2^20 rows, does not model)
        const int rows = 65536;
        size_t allocated[2] = {0, 0};
        for (int doubled = 0; doubled < 2; ++doubled) {
            gpu::Device device;
            gpu::device_open(device, 0);
            const size_t before = device.allocated_byte_count;
            TrainWorkspace workspace;
            train_workspace_create(device, workspace, shape, rows << doubled, run.fp8);
            allocated[doubled] = device.allocated_byte_count - before;
            gpu::device_close(device);
        }
        const double per_added_row = (double) (allocated[1] - allocated[0]) / rows;
        const double estimate = (double) train_workspace_bytes_per_row(shape, run.fp8);
        test::note(std::format("{} trunk, {} encoders, {} heads{}{}: {:.0f} bytes per added row, the estimate is {:.0f}",
                               trunk_activation_name(design.trunk_activation), encoder_norm_name(design.encoder_norm),
                               head_precision_name(design.fp32_heads), design.shared_network ? ", shared backbone" : "",
                               !run.fp8.native                                   ? ""
                               : run.fp8.emulation == Fp8Emulation::all ? ", native FP8 (all)"
                                                                        : ", native FP8 (forward)",
                               per_added_row, estimate));
        CHECK(estimate >= per_added_row);           // never too little: a chunk sized by it must fit
        CHECK(estimate <= 1.02 * per_added_row);    // and not wasteful
    }
}

TEST_CASE(a_chunk_with_more_than_two_billion_stored_activations_matches_small_chunks) {
    PolicySizes sizes;  // the default network: lanes are 35 slots x 256 wide
    PolicyShape shape = policy_shape(PolicyObservationLayout{}, sizes);
    size_t free_bytes = 0, total_bytes = 0;
    {
        gpu::Device device;
        gpu::device_open(device, 0);
        SPC_CUDA(cudaMemGetInfo(&free_bytes, &total_bytes));
        gpu::device_close(device);
    }
    // the production minibatch when it fits (lane and boundary buffers beyond 2^31 elements), else a size that
    // takes only the lane buffer beyond 2^31; per row: the chunk's workspace plus the observation table
    const int64_t per_row = train_workspace_bytes_per_row(shape) + 2 * shape.observation.row_float_count * 5 / 4;
    const int64_t reserve = (int64_t) 4 << 30;
    int64_t rows = 0;
    for (int64_t candidate : {int64_t{393216}, int64_t{262144}}) {
        if ((int64_t) free_bytes >= candidate * per_row + reserve) {
            rows = candidate;
            break;
        }
    }
    if (rows == 0) {
        test::note(std::format("skipped: {:.1f} GiB of GPU memory are free, the smallest case needs {:.1f} GiB",
                               (double) free_bytes / (1 << 30), (double) (262144 * per_row + reserve) / (1 << 30)));
        return;
    }
    REQUIRE((int64_t) rows * 35 * 256 > (int64_t{1} << 31));
    Problem problem = make_problem(sizes, rows);
    std::vector<float> one_chunk = minibatch_gradient(problem, (int) rows);
    std::vector<float> small_chunks = minibatch_gradient(problem, 32768);
    check_gradients_agree(problem, one_chunk, small_chunks, std::format("{} rows in one chunk", rows).c_str());
}
