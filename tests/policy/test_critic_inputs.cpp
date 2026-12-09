// Value-head-only inputs (policy/policy.hpp file comment, "Value-head-only inputs"; ours, for env.reward_mode carl and
// env.human_pose_reward): observation columns behind the valid counts that only the critic head reads. What must
// hold, for the CaRL mode's nine columns, for the seven of the human's pose and for its flag alone (one padded row of
// 16, two of 8):
//   - the layout: one more tensor, the critic head's last, zero at the start; everything else as without the inputs
//   - the actor never sees them: its logits keep their bits whatever the inputs and their weight
//   - a zero weight ignores them, and the values are then the network's without the inputs (up to the heads'
//     product arrangement)
//   - the weight's gradient is the product of the head's hidden gradient and the inputs
#include "base/float_formats.hpp"
#include "policy/policy_init.hpp"
#include "tests/harness/test_harness.hpp"

#include <cmath>
#include <format>
#include <random>

namespace {

using namespace spc;

constexpr int CRITIC_COLUMNS = 9;      // CARL_CRITIC_FEATURES
constexpr int HUMAN_POSE_COLUMNS = 7;  // HUMAN_POSE_CRITIC_POSE_FEATURES
constexpr int HUMAN_FLAG_COLUMNS = 1;  // HUMAN_POSE_CRITIC_FLAG_FEATURES

PolicyShape shape_with_critic_columns(int columns) {
    PolicyObservationLayout observation;
    observation.critic_feature_count = columns;
    observation.row_float_count += columns;
    return policy_shape(observation, PolicySizes{}, PolicyDesign{TrunkActivation::relu, EncoderNorm::rms_norm, false, true});
}

// Rows of `shape` (f16 bits) with plausible encoder blocks (counts in range, valid one-hot indices; the generator of
// tests/policy/test_row_independence.cpp) and the value head's columns from critic_seed in [0, 1].
std::vector<uint16_t> observation_rows(const PolicyShape &shape, int rows, uint32_t seed, uint32_t critic_seed) {
    const PolicyObservationLayout &layout = shape.observation;
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
    std::vector<uint16_t> values((size_t) rows * (size_t) layout.row_float_count);
    for (uint16_t &value : values) value = f32_to_f16_bits(uniform(rng));
    for (const EncoderShape &encoder : shape.encoders) {
        const SpcObsBlock &block = encoder.obs;
        for (int row = 0; row < rows; ++row) {
            uint16_t *row_values = &values[(size_t) row * (size_t) layout.row_float_count];
            if (block.count_column >= 0) {
                row_values[block.count_column] = f32_to_f16_bits((float) (rng() % (uint32_t) (block.slot_count + 1)));
            }
            if (block.one_hot_type_count == 0) continue;
            for (int slot = 0; slot < block.slot_count; ++slot) {
                uint16_t *slot_values = row_values + block.column_offset + slot * block.raw_feature_count;
                slot_values[block.raw_feature_count - 2] = f32_to_f16_bits((float) (rng() % (uint32_t) block.one_hot_type_count));
                slot_values[block.raw_feature_count - 1] = f32_to_f16_bits((float) (rng() % (uint32_t) block.one_hot_state_count));
            }
        }
    }
    std::mt19937 critic_rng(critic_seed);
    std::uniform_real_distribution<float> unit(0.0f, 1.0f);
    for (int row = 0; row < rows; ++row) {
        for (int c = 0; c < layout.critic_feature_count; ++c) {
            values[(size_t) row * (size_t) layout.row_float_count + (size_t) (shape.critic_input_column + c)] =
                f32_to_f16_bits(unit(critic_rng));
        }
    }
    return values;
}

// The rows of a shape with value-head-only columns without those columns (a row of the shape without them)
std::vector<uint16_t> without_critic_columns(const PolicyShape &shape, const std::vector<uint16_t> &rows_with) {
    const size_t width = (size_t) shape.observation.row_float_count;
    const size_t kept = (size_t) shape.critic_input_column;
    std::vector<uint16_t> rows;
    for (size_t row = 0; row < rows_with.size() / width; ++row) {
        rows.insert(rows.end(), rows_with.begin() + (ptrdiff_t) (row * width),
                    rows_with.begin() + (ptrdiff_t) (row * width + kept));
    }
    return rows;
}

struct Outputs {
    std::vector<float> logits, values;
};

Outputs infer(gpu::Device &device, const Policy &policy, const std::vector<uint16_t> &rows_host) {
    const int rows = (int) (rows_host.size() / (size_t) policy.shape.observation.row_float_count);
    uint16_t *rows_device = gpu::device_alloc<uint16_t>(device, rows_host.size(), "critic_inputs.rows");
    gpu::device_upload(device, rows_device, rows_host);
    InferenceWorkspace inference;
    inference_workspace_create(device, inference, policy.shape, rows);
    policy_forward_inference(device, policy, inference, rows_device, nullptr, rows);
    return Outputs{gpu::device_download(device, inference.logits, (size_t) rows * policy.shape.sizes.action_count),
                   gpu::device_download(device, inference.values, (size_t) rows)};
}

// The initial parameters with the value-head-only weight set to random values of size `scale`
std::vector<float> params_with_input_weight(const ParamLayout &layout, int columns, uint64_t seed, float scale) {
    std::vector<float> params = policy_init_params(layout, seed);
    const int64_t at = layout.networks[(int) Network::critic].head_wc;
    const int pad = (int) layout.tensors.back().shape[1];
    std::mt19937 rng((uint32_t) seed);
    std::uniform_real_distribution<float> uniform(-scale, scale);
    for (int64_t i = 0; i < layout.tensors.back().element_count; ++i) {
        params[(size_t) (at + i)] = (i % pad) < columns ? uniform(rng) : 0.0f;  // padding stays 0
    }
    return params;
}

}  // namespace

void check_the_weight_is_the_critic_heads_last_tensor_and_starts_at_zero(int columns, int pad) {
    const PolicyShape without = shape_with_critic_columns(0);
    const PolicyShape shape = shape_with_critic_columns(columns);
    CHECK_EQ(shape.critic_input_column, without.observation.row_float_count);
    CHECK_EQ(shape.critic_input_pad, pad);
    CHECK_EQ(without.critic_input_pad, 0);
    const ParamLayout layout = param_layout(shape);
    const ParamLayout reference = param_layout(without);
    REQUIRE(layout.tensors.size() == reference.tensors.size() + 1);
    for (size_t idx = 0; idx < reference.tensors.size(); ++idx) {
        CHECK(layout.tensors[idx].name == reference.tensors[idx].name);
        CHECK(layout.tensors[idx].shape == reference.tensors[idx].shape);
        CHECK_EQ(layout.tensors[idx].offset, reference.tensors[idx].offset);
    }
    const ParamTensor &weight = layout.tensors.back();
    CHECK(weight.name == "critic_head.value_inputs.weight");
    CHECK(weight.shape == (std::vector<int64_t>{256, pad}));
    const NetworkParamOffsets &critic = layout.networks[(int) Network::critic];
    CHECK_EQ(critic.head_wc, weight.offset);
    CHECK_EQ(critic.end, layout.total_count);
    CHECK(critic.begin <= weight.offset);
    CHECK_EQ(layout.networks[(int) Network::actor].head_wc, -1);
    CHECK_EQ(reference.networks[(int) Network::critic].head_wc, -1);
    // zero at the start, every other tensor as without the inputs (same seed)
    const std::vector<float> params = policy_init_params(layout, 3);
    const std::vector<float> reference_params = policy_init_params(reference, 3);
    CHECK(std::equal(reference_params.begin(), reference_params.end(), params.begin()));
    for (int64_t i = 0; i < weight.element_count; ++i) CHECK_EQ(params[(size_t) (weight.offset + i)], 0.0f);
    // on AdamW, like the encoders' first layers: not among Muon's hidden matrices
    for (const HiddenMatrix &matrix : policy_hidden_matrices(layout)) CHECK(matrix.name != weight.name);
    // one more product in the FLOP count: 2 * 256 * pad forward, the weight gradient as much again
    const PolicyFlops flops = policy_matmul_flops_per_transition(shape);
    const PolicyFlops reference_flops = policy_matmul_flops_per_transition(without);
    CHECK_NEAR(flops.forward - reference_flops.forward, 2.0 * 256 * pad, 1e-6);
    CHECK_NEAR(flops.forward_and_backward - reference_flops.forward_and_backward, 4.0 * 256 * pad, 1e-6);
}

TEST_CASE(the_value_input_weight_is_the_critic_heads_last_tensor_and_starts_at_zero) {
    check_the_weight_is_the_critic_heads_last_tensor_and_starts_at_zero(CRITIC_COLUMNS, 16);
    check_the_weight_is_the_critic_heads_last_tensor_and_starts_at_zero(HUMAN_POSE_COLUMNS, 8);
    check_the_weight_is_the_critic_heads_last_tensor_and_starts_at_zero(HUMAN_FLAG_COLUMNS, 8);
    check_the_weight_is_the_critic_heads_last_tensor_and_starts_at_zero(CRITIC_COLUMNS + HUMAN_POSE_COLUMNS, 16);
}

void check_the_actor_never_sees_the_value_inputs_and_a_zero_weight_ignores_them(int columns) {
    gpu::Device device;
    gpu::device_open(device, 0);
    const PolicyShape shape = shape_with_critic_columns(columns);
    const ParamLayout layout = param_layout(shape);
    Policy policy;
    policy_create(device, policy, shape);
    policy_upload_params(device, policy, policy_init_params(layout, 11));
    const int rows = 4096;
    const std::vector<uint16_t> rows_a = observation_rows(shape, rows, 5, 101);
    const std::vector<uint16_t> rows_b = observation_rows(shape, rows, 5, 202);  // other value-head columns only
    const Outputs zero_a = infer(device, policy, rows_a);
    const Outputs zero_b = infer(device, policy, rows_b);
    CHECK_ARRAY_EQ(zero_a.logits, zero_b.logits);
    CHECK_ARRAY_EQ(zero_a.values, zero_b.values);

    policy_upload_params(device, policy, params_with_input_weight(layout, columns, 11, 0.5f));
    const Outputs weighted_a = infer(device, policy, rows_a);
    const Outputs weighted_b = infer(device, policy, rows_b);
    CHECK_ARRAY_EQ(weighted_a.logits, zero_a.logits);
    CHECK_ARRAY_EQ(weighted_b.logits, zero_a.logits);
    int64_t changed = 0;
    for (size_t row = 0; row < weighted_a.values.size(); ++row) changed += weighted_a.values[row] != weighted_b.values[row];
    test::note(std::format("{} columns: {} of {} values change with the value-head columns", columns, changed, rows));
    CHECK(changed > rows / 2);
    gpu::device_close(device);
}

TEST_CASE(the_actor_never_sees_the_value_inputs_and_a_zero_weight_ignores_them) {
    check_the_actor_never_sees_the_value_inputs_and_a_zero_weight_ignores_them(CRITIC_COLUMNS);
    check_the_actor_never_sees_the_value_inputs_and_a_zero_weight_ignores_them(HUMAN_POSE_COLUMNS);
    check_the_actor_never_sees_the_value_inputs_and_a_zero_weight_ignores_them(HUMAN_FLAG_COLUMNS);
}

void check_with_a_zero_weight_the_outputs_are_the_networks_without_value_inputs(int columns) {
    // The heads compute one after the other instead of side by side, so cuBLASLt may add a hidden unit's sum in
    // another order: a hidden value can be one bf16 step off, the outputs a little more than their rounding.
    gpu::Device device;
    gpu::device_open(device, 0);
    const PolicyShape without = shape_with_critic_columns(0);
    const PolicyShape shape = shape_with_critic_columns(columns);
    Policy reference, policy;
    policy_create(device, reference, without);
    policy_create(device, policy, shape);
    policy_upload_params(device, reference, policy_init_params(param_layout(without), 13));
    policy_upload_params(device, policy, policy_init_params(param_layout(shape), 13));
    const std::vector<uint16_t> rows_with = observation_rows(shape, 4096, 7, 303);
    const Outputs expected = infer(device, reference, without_critic_columns(shape, rows_with));
    const Outputs actual = infer(device, policy, rows_with);
    double largest = 0.0, largest_difference = 0.0;
    for (size_t idx = 0; idx < expected.values.size(); ++idx) {
        largest = std::max(largest, (double) std::fabs(expected.values[idx]));
        largest_difference = std::max(largest_difference, (double) std::fabs(expected.values[idx] - actual.values[idx]));
    }
    for (size_t idx = 0; idx < expected.logits.size(); ++idx) {
        largest = std::max(largest, (double) std::fabs(expected.logits[idx]));
        largest_difference = std::max(largest_difference, (double) std::fabs(expected.logits[idx] - actual.logits[idx]));
    }
    test::note(std::format("{} columns: outputs up to {:.3g} differ by at most {:.3g}", columns, largest,
                           largest_difference));
    CHECK(largest > 1e-3);
    CHECK(largest_difference <= 1e-2 * (1.0 + largest));
    gpu::device_close(device);
}

TEST_CASE(with_a_zero_weight_the_outputs_are_the_networks_without_value_inputs) {
    check_with_a_zero_weight_the_outputs_are_the_networks_without_value_inputs(CRITIC_COLUMNS);
    check_with_a_zero_weight_the_outputs_are_the_networks_without_value_inputs(HUMAN_POSE_COLUMNS);
}

void check_the_value_input_weight_gets_the_product_of_the_hidden_gradient_and_the_inputs(int columns) {
    gpu::Device device;
    gpu::device_open(device, 0);
    const PolicyShape shape = shape_with_critic_columns(columns);
    const ParamLayout layout = param_layout(shape);
    Policy policy;
    policy_create(device, policy, shape);
    policy_upload_params(device, policy, params_with_input_weight(layout, columns, 17, 0.5f));
    const int rows = 4096, width = shape.sizes.critic_head_width, pad = shape.critic_input_pad;
    const std::vector<uint16_t> rows_host = observation_rows(shape, rows, 9, 404);
    uint16_t *rows_device = gpu::device_alloc<uint16_t>(device, rows_host.size(), "critic_inputs.rows");
    gpu::device_upload(device, rows_device, rows_host);
    TrainWorkspace train;
    train_workspace_create(device, train, shape, rows);
    policy_prepare_chunk(device, policy, train, rows_device, nullptr, rows);
    policy_forward_train_shared(device, policy, train, rows);
    // the value's loss gradient 1 on every row, none on the logits
    gpu::device_upload(device, train.grad_head_out, std::vector<float>((size_t) rows * shape.sizes.action_count, 0.0f));
    gpu::device_upload(device, train.critic_grad_head_out, std::vector<float>((size_t) rows, 1.0f));
    gpu::device_upload(device, policy.grads, std::vector<float>((size_t) layout.total_count, 0.0f));
    policy_backward_shared(device, policy, train, rows);

    // host: the head's hidden gradient is the output weight where the ReLU passed (1 * w2, exact in bf16)
    const std::vector<uint16_t> hidden =
        gpu::device_download(device, train.critic_head_hidden_bf16, (size_t) rows * (size_t) width);
    const std::vector<uint16_t> w2 = gpu::device_download(device, policy.weights[(int) Network::critic].head_w2, (size_t) width);
    const std::vector<uint16_t> inputs = gpu::device_download(device, train.critic_inputs, (size_t) rows * (size_t) pad);
    for (int r = 0; r < 3; ++r) {  // the gathered inputs are the rows' columns, padded with zeros
        for (int c = 0; c < pad; ++c) {
            const float column = c < columns
                                     ? f16_bits_to_f32(rows_host[(size_t) r * (size_t) shape.observation.row_float_count
                                                                 + (size_t) (shape.critic_input_column + c)])
                                     : 0.0f;
            CHECK_EQ(bf16_bits_to_f32(inputs[(size_t) (r * pad + c)]), round_to_bf16(column));
        }
    }
    std::vector<double> expected((size_t) width * (size_t) pad, 0.0);
    for (int r = 0; r < rows; ++r) {
        for (int j = 0; j < width; ++j) {
            if (!(bf16_bits_to_f32(hidden[(size_t) r * (size_t) width + (size_t) j]) > 0.0f)) continue;
            const double grad_hidden = bf16_bits_to_f32(w2[(size_t) j]);
            for (int k = 0; k < pad; ++k) {
                expected[(size_t) (j * pad + k)] += grad_hidden * bf16_bits_to_f32(inputs[(size_t) (r * pad + k)]);
            }
        }
    }
    const std::vector<float> grads = gpu::device_download(device, policy.grads, (size_t) layout.total_count);
    const int64_t at = layout.networks[(int) Network::critic].head_wc;
    double largest = 0.0;
    for (double value : expected) largest = std::max(largest, std::fabs(value));
    int64_t outside = 0;
    for (int j = 0; j < width; ++j) {
        for (int k = 0; k < pad; ++k) {
            const double want = expected[(size_t) (j * pad + k)];
            const double got = grads[(size_t) (at + j * pad + k)];
            if (k >= columns) {
                CHECK_EQ(got, 0.0);  // the padding's inputs are 0
                continue;
            }
            // one bf16 rounding of the sum (2^-8 relative) and float32 sums in another order
            outside += std::fabs(got - want) > 5e-3 * std::fabs(want) + 1e-4 * largest;
        }
    }
    test::note(std::format("{} columns: gradient entries up to {:.3g}; {} outside the rounding allowance", columns,
                           largest, outside));
    CHECK(largest > 1.0);
    CHECK_EQ(outside, 0);
    gpu::device_close(device);
}

TEST_CASE(the_value_input_weight_gets_the_product_of_the_hidden_gradient_and_the_inputs) {
    check_the_value_input_weight_gets_the_product_of_the_hidden_gradient_and_the_inputs(CRITIC_COLUMNS);
    check_the_value_input_weight_gets_the_product_of_the_hidden_gradient_and_the_inputs(HUMAN_POSE_COLUMNS);
    check_the_value_input_weight_gets_the_product_of_the_hidden_gradient_and_the_inputs(HUMAN_FLAG_COLUMNS);
}
