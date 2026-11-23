// The inference result of an observation row must not depend on where the row sits in the batch or on the other
// rows of the batch, bit for bit, as long as the batch has the same number of rows.
//
// Why it matters: the rollout's forward pass is deterministic per (policy, observation row) only if this holds.
// Every env batch has a fixed set of workers in a fixed order today, so the trainer does not depend on it; a
// collector that fills each forward pass with whichever workers are ready would (one was built on this property
// in 2026-11, gave byte-identical models and was removed again because it was not faster). It is also what makes
// "the same batch size gives the same bits" a statement about rows and not about batches. (Another batch SIZE
// does change the last bits: cuBLAS picks its kernels by matrix shape, see test_policy_parity.cpp.)
#include "base/float_formats.hpp"
#include "policy/policy_init.hpp"
#include "tests/harness/test_harness.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>

namespace {

using namespace spc;

// Observation rows with plausible content: values in [-1, 1], valid traffic-control indices, slot counts spread
// over their range and, for one row in eight, full or empty blocks (the same generator as tests/ppo/test_chunking.cpp
// plus the extremes).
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
                uint32_t count = rng() % (uint32_t) (block.slot_count + 1);
                if (row % 8 == 3) count = (uint32_t) block.slot_count;
                if (row % 8 == 5) count = 0;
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

struct Outputs {
    std::vector<float> logits, values;
};

// Runs the batch `row_index` (physical rows of `observations`) and returns its outputs in batch order.
Outputs forward(gpu::Device &device, const Policy &policy, InferenceWorkspace &inference, const uint16_t *observations,
                const std::vector<int32_t> &row_index) {
    int32_t *device_row_index = gpu::device_alloc<int32_t>(device, row_index.size(), "row_index");
    gpu::device_upload(device, device_row_index, row_index);
    const int rows = (int) row_index.size();
    policy_forward_inference(device, policy, inference, observations, device_row_index, rows);
    return Outputs{
        gpu::device_download(device, inference.logits, (size_t) rows * policy.shape.sizes.action_count),
        gpu::device_download(device, inference.values, (size_t) rows),
    };
}

// How many batch rows have an output that differs in any bit from `expected` for the same physical row.
// expected_position[physical row] is that row's position in the expected batch.
int64_t differing_rows(const Outputs &actual, const std::vector<int32_t> &row_index, const Outputs &expected,
                       const std::vector<int32_t> &expected_position, int action_count) {
    int64_t differing = 0;
    for (size_t position = 0; position < row_index.size(); ++position) {
        const int32_t there = expected_position[(size_t) row_index[position]];
        if (there < 0) continue;  // a row the expected batch did not contain
        bool same = f32_bits(actual.values[position]) == f32_bits(expected.values[(size_t) there]);
        for (int action = 0; action < action_count && same; ++action) {
            same = f32_bits(actual.logits[position * (size_t) action_count + (size_t) action])
                   == f32_bits(expected.logits[(size_t) there * (size_t) action_count + (size_t) action]);
        }
        differing += same ? 0 : 1;
    }
    return differing;
}

// head_on_tensor_cores: Policy::inference_head_on_tensor_cores, the trainer's default; false is the float32 head.
void check_batch_size(int rows, bool head_on_tensor_cores, const PolicyDesign &design = {}) {
    PolicySizes sizes;  // the default network
    PolicyShape shape = policy_shape(PolicyObservationLayout{}, sizes, design);
    gpu::Device device;
    gpu::device_open(device, 0);
    Policy policy;
    policy_create(device, policy, shape);
    policy.inference_head_on_tensor_cores = head_on_tensor_cores;
    policy_upload_params(device, policy, policy_init_params(param_layout(shape), 11));
    const int action_count = shape.sizes.action_count;

    // twice as many physical rows as a batch holds
    const std::vector<uint16_t> host_observations = synthetic_observations(shape, 2 * (int64_t) rows, 5);
    uint16_t *observations = gpu::device_alloc<uint16_t>(device, host_observations.size(), "observations");
    gpu::device_upload(device, observations, host_observations);
    InferenceWorkspace inference;
    inference_workspace_create(device, inference, shape, rows);

    // the reference batch: physical rows 0 .. rows-1 in order
    std::vector<int32_t> in_order((size_t) rows);
    std::iota(in_order.begin(), in_order.end(), 0);
    std::vector<int32_t> position_in_order(2 * (size_t) rows, -1);
    for (int row = 0; row < rows; ++row) position_in_order[(size_t) row] = row;
    const Outputs expected = forward(device, policy, inference, observations, in_order);
    // the same batch again: the pass itself is reproducible
    CHECK_EQ(differing_rows(forward(device, policy, inference, observations, in_order), in_order, expected,
                            position_in_order, action_count),
             int64_t{0});

    std::mt19937 rng(23);
    // 1. the same rows in another order
    std::vector<int32_t> shuffled = in_order;
    std::shuffle(shuffled.begin(), shuffled.end(), rng);
    const int64_t differing_shuffled =
        differing_rows(forward(device, policy, inference, observations, shuffled), shuffled, expected, position_in_order,
                       action_count);
    // 2. half of the rows replaced by rows the reference batch did not contain, the kept rows moved around
    std::vector<int32_t> mixed = shuffled;
    for (size_t position = 0; position < mixed.size(); position += 2) mixed[position] = rows + (int32_t) position;
    std::shuffle(mixed.begin(), mixed.end(), rng);
    const int64_t differing_mixed =
        differing_rows(forward(device, policy, inference, observations, mixed), mixed, expected, position_in_order,
                       action_count);
    // 3. blocks of 1,024 rows (one worker's agents) in another order, as a collector of ready workers would do
    std::vector<int32_t> by_worker;
    if (rows % 1024 == 0) {
        std::vector<int32_t> workers((size_t) rows / 1024);
        std::iota(workers.begin(), workers.end(), 0);
        std::shuffle(workers.begin(), workers.end(), rng);
        for (int32_t worker : workers) {
            for (int32_t agent = 0; agent < 1024; ++agent) by_worker.push_back(worker * 1024 + agent);
        }
    } else {
        by_worker = shuffled;
    }
    const int64_t differing_by_worker =
        differing_rows(forward(device, policy, inference, observations, by_worker), by_worker, expected,
                       position_in_order, action_count);
    test::note(std::format("{} rows on {}, {} head: rows with other bits after a shuffle {}, with other neighbours "
                           "{}, with the workers in another order {}",
                           rows, device.name, head_on_tensor_cores ? "tensor-core" : "float32", differing_shuffled,
                           differing_mixed, differing_by_worker));
    CHECK_EQ(differing_shuffled, int64_t{0});
    CHECK_EQ(differing_mixed, int64_t{0});
    CHECK_EQ(differing_by_worker, int64_t{0});
    gpu::device_close(device);
}

}  // namespace

TEST_CASE(a_rows_result_does_not_depend_on_its_place_in_a_production_batch) {
    check_batch_size(32768, true);  // 32 workers of 1,024 agents: the driver's env batch
    check_batch_size(16384, true);  // 16 workers: the collectors' env batch
}

TEST_CASE(nor_in_smaller_batches_and_batches_that_are_not_whole_blocks) {
    check_batch_size(8192, true);
    check_batch_size(5000, true);  // not a multiple of the kernels' 64-row blocks
}

TEST_CASE(nor_with_the_float32_head) {
    check_batch_size(32768, false);
    check_batch_size(16384, false);
    check_batch_size(5000, false);
}

TEST_CASE(nor_with_the_second_network_design) {
    // a ReLU trunk (activations inside the matrix products) and RMSNorm encoders
    const PolicyDesign second{TrunkActivation::relu, EncoderNorm::rms_norm};
    check_batch_size(16384, true, second);
    check_batch_size(5000, true, second);
    check_batch_size(16384, false, second);
    // and with bf16 heads on top (policy.fp32_heads: false); the head flag has no effect then
    const PolicyDesign bf16_heads{TrunkActivation::relu, EncoderNorm::rms_norm, false};
    check_batch_size(16384, true, bf16_heads);
    check_batch_size(5000, true, bf16_heads);
    // and with one backbone for actor and critic on top of that (extensions.shared_network: true): one set of
    // encoders and one trunk, then both heads from the trunk's output
    const PolicyDesign shared{TrunkActivation::relu, EncoderNorm::rms_norm, false, true};
    check_batch_size(16384, true, shared);
    check_batch_size(5000, true, shared);
}

namespace {

// design: the head reads the trunk's output, which a ReLU trunk produces by another path (no GELU pass in front
// of the head) than a GELU trunk.
void check_tensor_core_head_against_float32_head(const PolicyDesign &design) {
    // One policy, one batch, both heads. The head's first layer sums 1,024 products per hidden unit; the two
    // paths add the same exact products in another order, so hidden units differ by a few float32 steps of the
    // sum of the terms' magnitudes, and logits and values by about 1e-6 of their scale. A wrong piece or a
    // missing bias would be off by 1e-3 or more.
    PolicySizes sizes;
    PolicyShape shape = policy_shape(PolicyObservationLayout{}, sizes, design);
    gpu::Device device;
    gpu::device_open(device, 0);
    Policy policy;
    policy_create(device, policy, shape);
    policy_upload_params(device, policy, policy_init_params(param_layout(shape), 11));
    const int rows = 16384;
    const std::vector<uint16_t> host_observations = synthetic_observations(shape, rows, 5);
    uint16_t *observations = gpu::device_alloc<uint16_t>(device, host_observations.size(), "observations");
    gpu::device_upload(device, observations, host_observations);
    InferenceWorkspace inference;
    inference_workspace_create(device, inference, shape, rows);
    std::vector<int32_t> in_order((size_t) rows);
    std::iota(in_order.begin(), in_order.end(), 0);
    policy.inference_head_on_tensor_cores = false;
    const Outputs exact = forward(device, policy, inference, observations, in_order);
    policy.inference_head_on_tensor_cores = true;
    const Outputs split = forward(device, policy, inference, observations, in_order);
    double largest_logit = 0.0, largest_logit_difference = 0.0, largest_value = 0.0, largest_value_difference = 0.0;
    size_t identical = 0;
    for (size_t idx = 0; idx < exact.logits.size(); ++idx) {
        largest_logit = std::max(largest_logit, (double) std::fabs(exact.logits[idx]));
        largest_logit_difference =
            std::max(largest_logit_difference, (double) std::fabs(exact.logits[idx] - split.logits[idx]));
        identical += f32_bits(exact.logits[idx]) == f32_bits(split.logits[idx]);
    }
    for (size_t idx = 0; idx < exact.values.size(); ++idx) {
        largest_value = std::max(largest_value, (double) std::fabs(exact.values[idx]));
        largest_value_difference =
            std::max(largest_value_difference, (double) std::fabs(exact.values[idx] - split.values[idx]));
    }
    test::note(std::format("logits up to {:.3g} differ by at most {:.3g} ({:.1f} % bit-identical), values up to "
                           "{:.3g} by at most {:.3g}",
                           largest_logit, largest_logit_difference,
                           100.0 * (double) identical / (double) exact.logits.size(), largest_value,
                           largest_value_difference));
    CHECK(largest_logit > 1e-3);  // the outputs are not trivially zero
    CHECK(largest_logit_difference <= 2e-5 * (1.0 + largest_logit));
    CHECK(largest_value_difference <= 2e-5 * (1.0 + largest_value));
    gpu::device_close(device);
}

}  // namespace

TEST_CASE(the_tensor_core_head_gives_the_float32_heads_outputs_up_to_float32_rounding) {
    check_tensor_core_head_against_float32_head(PolicyDesign{});
    check_tensor_core_head_against_float32_head(PolicyDesign{TrunkActivation::relu, EncoderNorm::rms_norm});
}
