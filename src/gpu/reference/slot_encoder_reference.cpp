#include "gpu/reference/slot_encoder_reference.hpp"

#include "base/check.hpp"
#include "base/float_formats.hpp"

#include <cmath>

namespace spc::reference {

namespace {

constexpr float NORM_EPS = 1e-5f;  // of the LayerNorm and of the RMSNorm

// Per (row, slot) values both passes need.
struct SlotState {
    std::vector<float> input_bf16;  // [F]
    std::vector<float> normalized;  // [D] (pre_norm - mean) * rstd; with RMSNorm pre_norm * rstd
    std::vector<float> normed;      // [D] normalized * gamma + beta (RMSNorm: no beta), before ReLU and rounding
    float rstd = 0.0f;              // rsqrt(mean of the squares of (pre_norm - mean), or of pre_norm, + eps)
};

std::vector<float> rounded(const std::vector<float> &values) {
    std::vector<float> result(values.size());
    for (size_t index = 0; index < values.size(); ++index) result[index] = round_to_bf16(values[index]);
    return result;
}

void compute_slot_state(const SlotEncoderParams &params, const std::vector<float> &w1_bf16,
                        const std::vector<float> &b1_bf16, const float *slot_input, SlotState &state) {
    const int width = params.width;
    const int feature_count = params.feature_count;
    state.input_bf16.resize(feature_count);
    state.normalized.resize(width);
    state.normed.resize(width);
    for (int feature = 0; feature < feature_count; ++feature) state.input_bf16[feature] = round_to_bf16(slot_input[feature]);

    std::vector<float> pre_norm(width);
    float sum = 0.0f;
    for (int out = 0; out < width; ++out) {
        float accumulator = 0.0f;
        for (int feature = 0; feature < feature_count; ++feature) {
            accumulator += state.input_bf16[feature] * w1_bf16[(size_t) out * feature_count + feature];
        }
        pre_norm[out] = round_to_bf16(accumulator + b1_bf16[out]);
        sum += pre_norm[out];
    }
    // LayerNorm centers the values first; RMSNorm (torch.nn.RMSNorm) does not and has no beta
    float mean = params.rms_norm ? 0.0f : sum / (float) width;
    float sum_squares = 0.0f;
    for (int out = 0; out < width; ++out) {
        float centered = pre_norm[out] - mean;
        sum_squares += centered * centered;
    }
    state.rstd = 1.0f / std::sqrt(sum_squares / (float) width + NORM_EPS);
    for (int out = 0; out < width; ++out) {
        state.normalized[out] = (pre_norm[out] - mean) * state.rstd;
        state.normed[out] = state.normalized[out] * params.gamma[out] + (params.rms_norm ? 0.0f : params.beta[out]);
    }
}

}  // namespace

void slot_encoder_forward(const SlotEncoderParams &params, const std::vector<float> &inputs,
                          const std::vector<int> &valid_counts, int row_count, int slot_count,
                          SlotEncoderActivations &activations) {
    const int width = params.width;
    const int feature_count = params.feature_count;
    SPC_CHECK(inputs.size() == (size_t) row_count * slot_count * feature_count);
    SPC_CHECK(valid_counts.size() == (size_t) row_count);
    const std::vector<float> w1_bf16 = rounded(params.w1), b1_bf16 = rounded(params.b1);
    const std::vector<float> w2_bf16 = rounded(params.w2), b2_bf16 = rounded(params.b2);

    activations.pooled.assign((size_t) row_count * width, 0.0f);
    activations.normed.assign((size_t) row_count * slot_count * width, 0.0f);
    activations.argmax.assign((size_t) row_count * width, 0);
    SlotState state;
    std::vector<float> running_max(width);
    for (int row = 0; row < row_count; ++row) {
        std::fill(running_max.begin(), running_max.end(), -INFINITY);
        for (int slot = 0; slot < slot_count; ++slot) {
            const float *slot_input = &inputs[((size_t) row * slot_count + slot) * feature_count];
            compute_slot_state(params, w1_bf16, b1_bf16, slot_input, state);
            float *normed = &activations.normed[((size_t) row * slot_count + slot) * width];
            for (int out = 0; out < width; ++out) normed[out] = round_to_bf16(std::max(state.normed[out], 0.0f));
            if (slot >= valid_counts[row]) continue;
            for (int out = 0; out < width; ++out) {
                float accumulator = 0.0f;
                for (int in = 0; in < width; ++in) accumulator += normed[in] * w2_bf16[(size_t) out * width + in];
                float encoded = round_to_bf16(accumulator + b2_bf16[out]);
                if (encoded > running_max[out]) {
                    running_max[out] = encoded;
                    activations.argmax[(size_t) row * width + out] = (uint8_t) slot;
                }
            }
        }
        if (valid_counts[row] > 0) {
            for (int out = 0; out < width; ++out) {
                float pooled = running_max[out];
                if (params.relu_pooled && pooled < 0.0f) pooled = 0.0f;
                activations.pooled[(size_t) row * width + out] = pooled;
            }
        }
    }
}

void slot_encoder_backward(const SlotEncoderParams &params, const std::vector<float> &inputs,
                           const std::vector<int> &valid_counts, int row_count, int slot_count,
                           const SlotEncoderActivations &activations, const std::vector<float> &grad_pooled,
                           SlotEncoderParams &grads) {
    const int width = params.width;
    const int feature_count = params.feature_count;
    SPC_CHECK(grad_pooled.size() == (size_t) row_count * width);
    const std::vector<float> w1_bf16 = rounded(params.w1), b1_bf16 = rounded(params.b1);
    const std::vector<float> w2_bf16 = rounded(params.w2);

    std::vector<float> sum_w1((size_t) width * feature_count, 0.0f), sum_b1(width, 0.0f), sum_gamma(width, 0.0f);
    std::vector<float> sum_beta(width, 0.0f), sum_w2((size_t) width * width, 0.0f), sum_b2(width, 0.0f);
    SlotState state;
    std::vector<float> grad_encoded(width), grad_scaled(width);
    for (int row = 0; row < row_count; ++row) {
        for (int slot = 0; slot < slot_count; ++slot) {
            // the pooled gradient flows only into the winning slot of each feature, and only for valid slots
            bool slot_valid = slot < valid_counts[row];
            for (int out = 0; out < width; ++out) {
                bool winner = slot_valid && activations.argmax[(size_t) row * width + out] == slot;
                grad_encoded[out] = winner ? grad_pooled[(size_t) row * width + out] : 0.0f;
                sum_b2[out] += grad_encoded[out];
            }
            const float *normed = &activations.normed[((size_t) row * slot_count + slot) * width];
            for (int out = 0; out < width; ++out) {
                if (grad_encoded[out] == 0.0f) continue;
                for (int in = 0; in < width; ++in) sum_w2[(size_t) out * width + in] += grad_encoded[out] * normed[in];
            }

            const float *slot_input = &inputs[((size_t) row * slot_count + slot) * feature_count];
            compute_slot_state(params, w1_bf16, b1_bf16, slot_input, state);
            float mean_grad = 0.0f, mean_grad_normalized = 0.0f;
            for (int in = 0; in < width; ++in) {
                float accumulator = 0.0f;
                for (int out = 0; out < width; ++out) accumulator += grad_encoded[out] * w2_bf16[(size_t) out * width + in];
                float grad_normed = state.normed[in] > 0.0f ? round_to_bf16(accumulator) : 0.0f;
                sum_gamma[in] += grad_normed * state.normalized[in];
                sum_beta[in] += grad_normed;
                grad_scaled[in] = grad_normed * params.gamma[in];
                mean_grad += grad_scaled[in];
                mean_grad_normalized += grad_scaled[in] * state.normalized[in];
            }
            // LayerNorm: grad_pre = rstd * (gs - <gs> - n * <gs * n>); RMSNorm has no centering, so no <gs> term
            mean_grad = params.rms_norm ? 0.0f : mean_grad / (float) width;
            mean_grad_normalized /= (float) width;
            for (int in = 0; in < width; ++in) {
                float grad_pre_norm = round_to_bf16(
                    state.rstd * (grad_scaled[in] - mean_grad - state.normalized[in] * mean_grad_normalized));
                sum_b1[in] += grad_pre_norm;
                for (int feature = 0; feature < feature_count; ++feature) {
                    sum_w1[(size_t) in * feature_count + feature] += grad_pre_norm * state.input_bf16[feature];
                }
            }
        }
    }
    auto add = [](std::vector<float> &target, const std::vector<float> &sums, bool round) {
        SPC_CHECK(target.size() == sums.size(), "gradient buffer has {} elements, expected {}", target.size(), sums.size());
        for (size_t index = 0; index < sums.size(); ++index) target[index] += round ? round_to_bf16(sums[index]) : sums[index];
    };
    add(grads.w1, sum_w1, true);
    add(grads.b1, sum_b1, true);
    add(grads.gamma, sum_gamma, false);
    if (!params.rms_norm) add(grads.beta, sum_beta, false);
    add(grads.w2, sum_w2, true);
    add(grads.b2, sum_b2, true);
}

}  // namespace spc::reference
