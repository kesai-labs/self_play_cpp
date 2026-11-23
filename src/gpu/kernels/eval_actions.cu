// The evaluation's continuous actions from a discrete policy's logits (interface and the reference's arithmetic in
// gpu_api.h, spc_eval_select_actions). One warp serves 16 rows: lanes 0 to 15 compute one row's softmax each and
// put its bf16 probabilities into shared memory; then the warp computes the 16 rows' physical means with one
// tensor-core instruction, and the four lanes that hold the output columns 0 and 1 of a row pair finish them.
//
// Do not change the order of the operations: the PyTorch parity test compares bit patterns
// (tests/gpu/test_eval_actions.cpp against tests/golden/eval/eval_actions.safetensors).
#include "gpu/kernels/kernel_common.cuh"

namespace eval_actions {

constexpr int CLASSES = SPC_EVAL_ACTION_CLASSES;
constexpr int K = 16;              // the tensor-core instruction's K: the classes, zero-padded
constexpr int ROWS_PER_WARP = 16;  // its M
constexpr int WARPS = 4;
constexpr int THREADS = WARPS * 32;
static_assert(CLASSES <= K && CLASSES > K / 2, "the softmax below is PyTorch's for a warp of 16 lanes");

// PyTorch's softmax_warp_forward (aten/src/ATen/native/cuda/PersistentSoftmax.cuh) for one row of CLASSES values:
// log2_elements 4, so WARP_SIZE 16 and one element per lane; lanes past the classes hold -inf, whose exponential is 0.
// Its warp_reduce adds with __shfl_xor over the offsets 8, 4, 2, 1; every lane ends with the same sum, which is
// computed here as lane 0's tree.
__device__ __forceinline__ void softmax_row(const float *__restrict__ logits, float probabilities[CLASSES]) {
    float values[K];
#pragma unroll
    for (int k = 0; k < K; k++) values[k] = k < CLASSES ? logits[k] : SPC_NEG_INF;
    float max_value = values[0];
#pragma unroll
    for (int k = 1; k < K; k++) max_value = max_value < values[k] ? values[k] : max_value;
#pragma unroll
    for (int k = 0; k < K; k++) values[k] = expf(values[k] - max_value);
    float sum8[8], sum4[4], sum2[2];
#pragma unroll
    for (int k = 0; k < 8; k++) sum8[k] = values[k] + values[k + 8];
#pragma unroll
    for (int k = 0; k < 4; k++) sum4[k] = sum8[k] + sum8[k + 4];
#pragma unroll
    for (int k = 0; k < 2; k++) sum2[k] = sum4[k] + sum4[k + 2];
    const float sum = sum2[0] + sum2[1];
#pragma unroll
    for (int k = 0; k < CLASSES; k++) probabilities[k] = values[k] / sum;
}

__global__ void __launch_bounds__(THREADS)
select_kernel(const float *__restrict__ logits, int rows, int selection, SpcEvalActionTable table,
              float *__restrict__ actions) {
    __shared__ uint16_t probabilities_bf16[WARPS][ROWS_PER_WARP][K];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int first_row = (blockIdx.x * WARPS + warp) * ROWS_PER_WARP;
    if (first_row >= rows) return;  // whole warps only: every lane of a warp that goes on takes part in the mma

    if (lane < ROWS_PER_WARP) {
        const int row = first_row + lane;
        float probabilities[CLASSES];
        if (row < rows) {
            softmax_row(logits + (int64_t) row * CLASSES, probabilities);
        } else {
#pragma unroll
            for (int k = 0; k < CLASSES; k++) probabilities[k] = 0.0f;
        }
        if (selection == SPC_EVAL_ACTION_MODE) {
            if (row < rows) {
                int best = 0;  // torch.argmax: the first of equal maxima
#pragma unroll
                for (int k = 1; k < CLASSES; k++) best = probabilities[k] > probabilities[best] ? k : best;
                actions[(int64_t) row * 2] = table.normalized[best][0];
                actions[(int64_t) row * 2 + 1] = table.normalized[best][1];
            }
        } else {
#pragma unroll
            for (int k = 0; k < K; k++) {
                probabilities_bf16[warp][lane][k] = (uint16_t) (k < CLASSES ? f32_to_bf16_bits(probabilities[k]) : 0u);
            }
        }
    }
    if (selection == SPC_EVAL_ACTION_MODE) return;
    __syncwarp();

    // mma.m16n8k16 fragments (PTX ISA, "Matrix Fragments for mma.m16n8k16"): group = lane / 4, pair = lane % 4.
    // A (rows x classes, row-major): a0 = (group, 2 pair..+1), a1 = (group + 8, ...), a2 = (group, 2 pair + 8..+9),
    // a3 = (group + 8, 2 pair + 8..+9). B (classes x columns, column-major): b0 = (2 pair..+1, group),
    // b1 = (2 pair + 8..+9, group); column 0 is the longitudinal jerk, column 1 the lateral, the others zero.
    // D: d0, d1 = (group, 2 pair..+1), d2, d3 = (group + 8, 2 pair..+1).
    const int group = lane >> 2;
    const int pair = lane & 3;
    const uint16_t(*a)[K] = probabilities_bf16[warp];
    uint32_t a_fragment[4];
    a_fragment[0] = (uint32_t) a[group][2 * pair] | ((uint32_t) a[group][2 * pair + 1] << 16);
    a_fragment[1] = (uint32_t) a[group + 8][2 * pair] | ((uint32_t) a[group + 8][2 * pair + 1] << 16);
    a_fragment[2] = (uint32_t) a[group][2 * pair + 8] | ((uint32_t) a[group][2 * pair + 9] << 16);
    a_fragment[3] = (uint32_t) a[group + 8][2 * pair + 8] | ((uint32_t) a[group + 8][2 * pair + 9] << 16);
    auto table_bits = [&](int k) -> uint32_t {
        return k < CLASSES && group < 2 ? f32_to_bf16_bits(table.physical[k][group]) : 0u;
    };
    const uint32_t b0 = table_bits(2 * pair) | (table_bits(2 * pair + 1) << 16);
    const uint32_t b1 = table_bits(2 * pair + 8) | (table_bits(2 * pair + 9) << 16);
    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    mma_16816(d, a_fragment, b0, b1);
    if (pair != 0) return;  // the lanes with output columns 0 and 1

    const float inverse_negative = 1.0f / table.long_negative_scale;
    const float inverse_positive = 1.0f / table.long_positive_scale;
    const float inverse_lateral = 1.0f / table.lateral_scale;
#pragma unroll
    for (int half = 0; half < 2; half++) {
        const int row = first_row + group + 8 * half;
        if (row >= rows) continue;
        const float mean_long = bf16_round(d[2 * half]);
        const float mean_lat = bf16_round(d[2 * half + 1]);
        float long_norm = bf16_round(mean_long * (mean_long < 0.0f ? inverse_negative : inverse_positive));
        float lat_norm = bf16_round(mean_lat * inverse_lateral);
        // torch.clamp_(-1, 1): NaN stays NaN (the reference then refuses the actions)
        long_norm = long_norm < -1.0f ? -1.0f : (long_norm > 1.0f ? 1.0f : long_norm);
        lat_norm = lat_norm < -1.0f ? -1.0f : (lat_norm > 1.0f ? 1.0f : lat_norm);
        actions[(int64_t) row * 2] = long_norm;
        actions[(int64_t) row * 2 + 1] = lat_norm;
    }
}

}  // namespace eval_actions

extern "C" int spc_eval_select_actions(spc_stream_t stream, const float *logits, int32_t rows, int32_t selection,
                                       SpcEvalActionTable table, float *actions_out) {
    if (rows <= 0 || logits == nullptr || actions_out == nullptr
        || (selection != SPC_EVAL_ACTION_MEAN && selection != SPC_EVAL_ACTION_MODE)) {
        return cudaErrorInvalidValue;
    }
    using namespace eval_actions;
    const int64_t warps = ((int64_t) rows + ROWS_PER_WARP - 1) / ROWS_PER_WARP;
    const unsigned grid = (unsigned) ((warps + WARPS - 1) / WARPS);
    select_kernel<<<grid, THREADS, 0, stream>>>(logits, rows, selection, table, actions_out);
    return cudaGetLastError();
}

// ================================================================================================================
// The replay capture's per-step outputs (gpu_api.h, spc_eval_policy_outputs and the pool winners)
// ================================================================================================================
namespace eval_replay {

constexpr int THREADS = 128;

__global__ void policy_outputs_kernel(const float *__restrict__ logits, int rows, int round_probs_to_bf16,
                                      float *__restrict__ probs_out, float *__restrict__ entropy_out,
                                      float *__restrict__ class_out) {
    const int row = blockIdx.x * THREADS + threadIdx.x;
    if (row >= rows) return;
    using eval_actions::CLASSES;
    const float *row_logits = logits + (int64_t) row * CLASSES;
    float probabilities[CLASSES];
    eval_actions::softmax_row(row_logits, probabilities);
    float max_value = row_logits[0];
    for (int k = 1; k < CLASSES; k++) max_value = max_value < row_logits[k] ? row_logits[k] : max_value;
    float sum = 0.0f;
    for (int k = 0; k < CLASSES; k++) sum += expf(row_logits[k] - max_value);
    const float log_sum_exp = max_value + logf(sum);
    float entropy = 0.0f;
    int best = 0;
    for (int k = 0; k < CLASSES; k++) {
        entropy -= (row_logits[k] - log_sum_exp) * probabilities[k];
        if (k > 0 && probabilities[k] > probabilities[best]) best = k;
        probs_out[(int64_t) row * CLASSES + k] = round_probs_to_bf16 ? bf16_round(probabilities[k]) : probabilities[k];
    }
    entropy_out[row] = entropy;
    class_out[row] = (float) best;
}

// one thread per (row, slot, feature)
__global__ void slot_features_kernel(SpcObsBlock obs, int rows, float *__restrict__ x) {
    const int64_t index = (int64_t) blockIdx.x * THREADS + threadIdx.x;
    const int64_t per_row = (int64_t) obs.slot_count * obs.feature_count;
    if (index >= (int64_t) rows * per_row) return;
    const int row = (int) (index / per_row);
    const int slot = (int) ((index % per_row) / obs.feature_count);
    const int feature = (int) (index % obs.feature_count);
    x[index] = obs_feature(obs, obs_row(obs, obs.rows_f32, row), slot, feature);
}

// one warp per row of `width` values: the statistics in float32 by a fixed tree, then normalise, scale, ReLU
__global__ void norm_relu_kernel(float *__restrict__ values, int64_t n, int width, const float *__restrict__ gamma,
                                 const float *__restrict__ beta) {
    const int64_t row = (int64_t) blockIdx.x * (THREADS / 32) + threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    if (row >= n) return;
    float *x = values + row * width;
    float sum = 0.0f, square_sum = 0.0f;
    for (int d = lane; d < width; d += 32) {
        sum += x[d];
        square_sum += x[d] * x[d];
    }
    for (int offset = 16; offset > 0; offset /= 2) {
        sum += __shfl_xor_sync(0xffffffffu, sum, offset);
        square_sum += __shfl_xor_sync(0xffffffffu, square_sum, offset);
    }
    const float mean = beta != nullptr ? sum / width : 0.0f;
    float variance = 0.0f;
    if (beta != nullptr) {
        for (int d = lane; d < width; d += 32) variance += (x[d] - mean) * (x[d] - mean);
        for (int offset = 16; offset > 0; offset /= 2) variance += __shfl_xor_sync(0xffffffffu, variance, offset);
        variance /= width;
    } else {
        variance = square_sum / width;  // RMSNorm: the mean square
    }
    const float inverse = rsqrtf(variance + 1e-5f);
    for (int d = lane; d < width; d += 32) {
        const float normed = (x[d] - mean) * inverse * gamma[d] + (beta != nullptr ? beta[d] : 0.0f);
        x[d] = fmaxf(normed, 0.0f);
    }
}

// one thread per row: for every feature the first slot with the largest value, counted per slot
__global__ void pool_winner_kernel(const float *__restrict__ encoded, int rows, int slot_count, int width,
                                   int16_t *__restrict__ counts) {
    const int row = blockIdx.x * THREADS + threadIdx.x;
    if (row >= rows) return;
    int16_t *row_counts = counts + (int64_t) row * slot_count;
    for (int slot = 0; slot < slot_count; slot++) row_counts[slot] = 0;
    const float *base = encoded + (int64_t) row * slot_count * width;
    for (int d = 0; d < width; d++) {
        int best = 0;
        float best_value = base[d];
        for (int slot = 1; slot < slot_count; slot++) {
            const float value = base[(int64_t) slot * width + d];
            if (value > best_value) {
                best = slot;
                best_value = value;
            }
        }
        row_counts[best] += 1;
    }
}

}  // namespace eval_replay

extern "C" int spc_eval_policy_outputs(spc_stream_t stream, const float *logits, int32_t rows,
                                       int32_t round_probs_to_bf16, float *probs_out, float *entropy_out,
                                       float *class_out) {
    if (rows <= 0 || logits == nullptr || probs_out == nullptr || entropy_out == nullptr || class_out == nullptr) {
        return cudaErrorInvalidValue;
    }
    const unsigned grid = (unsigned) ((rows + eval_replay::THREADS - 1) / eval_replay::THREADS);
    eval_replay::policy_outputs_kernel<<<grid, eval_replay::THREADS, 0, stream>>>(logits, rows, round_probs_to_bf16,
                                                                                  probs_out, entropy_out, class_out);
    return cudaGetLastError();
}

extern "C" int spc_eval_slot_features_f32(spc_stream_t stream, const SpcObsBlock *obs, int32_t rows, float *x_out) {
    if (rows <= 0 || obs->rows_f32 == nullptr || x_out == nullptr || obs->slot_count < 1 || obs->feature_count < 1) {
        return cudaErrorInvalidValue;
    }
    const int64_t total = (int64_t) rows * obs->slot_count * obs->feature_count;
    const unsigned grid = (unsigned) ((total + eval_replay::THREADS - 1) / eval_replay::THREADS);
    eval_replay::slot_features_kernel<<<grid, eval_replay::THREADS, 0, stream>>>(*obs, rows, x_out);
    return cudaGetLastError();
}

extern "C" int spc_eval_norm_relu_f32(spc_stream_t stream, float *values, int64_t n, int32_t width,
                                      const float *gamma, const float *beta) {
    if (n <= 0 || width <= 0 || values == nullptr || gamma == nullptr) return cudaErrorInvalidValue;
    const unsigned grid = (unsigned) ((n + eval_replay::THREADS / 32 - 1) / (eval_replay::THREADS / 32));
    eval_replay::norm_relu_kernel<<<grid, eval_replay::THREADS, 0, stream>>>(values, n, width, gamma, beta);
    return cudaGetLastError();
}

extern "C" int spc_eval_pool_winner_counts(spc_stream_t stream, const float *encoded, int32_t rows,
                                           int32_t slot_count, int32_t width, int16_t *counts_out) {
    if (rows <= 0 || slot_count < 1 || width < 1 || encoded == nullptr || counts_out == nullptr) {
        return cudaErrorInvalidValue;
    }
    const unsigned grid = (unsigned) ((rows + eval_replay::THREADS - 1) / eval_replay::THREADS);
    eval_replay::pool_winner_kernel<<<grid, eval_replay::THREADS, 0, stream>>>(encoded, rows, slot_count, width,
                                                                               counts_out);
    return cudaGetLastError();
}

