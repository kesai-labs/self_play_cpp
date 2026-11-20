// C-style interface between the CUDA translation units (*.cu: nvcc with GCC 15, C++20) and the host code
// (*.cpp: GCC 16, C++26). Only plain structs, raw pointers and fixed-width integers cross this boundary
// (PLAN.md section 6, boundary rule). Every function that launches kernels
//   - enqueues its work on the given stream and returns without waiting for it,
//   - returns 0 on success or the cudaError_t value of the failed launch (wrap calls in SPC_CUDA on the host).
// Pointers are device pointers unless a comment says "host".
//
// Number formats used below
//   f16   IEEE half floats as uint16_t bit patterns (rollout observations)
//   bf16  bfloat16 as uint16_t bit patterns (the upper 16 bits of a float32)
//   f32   float
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct CUstream_st *spc_stream_t;  // the same type as cudaStream_t

// ---------------------------------------------------------------------------------------------------------------
// Observation access. One encoder's input inside the flat observation rows.
//
// Logical row b of a batch is the physical row row_index[b] (or b when row_index is NULL), so a minibatch reads its
// permuted transitions straight from the rollout buffer without a gather pass.
// A block has slot_count slots of raw_feature_count columns each. For traffic controls the last two raw columns are
// a type index and a state index that expand to one-hot features (one_hot_type_count, one_hot_state_count > 0):
// feature_count = raw_feature_count - 2 + one_hot_type_count + one_hot_state_count. Otherwise the counts are 0 and
// feature_count == raw_feature_count.
// The number of valid slots of batch row b is counts[b] when counts is given (already clamped to [0, slot_count]);
// otherwise it is read from count_column of the row as a float and clamped; count_column -1 without counts means
// every slot is valid (ego and context blocks, which are encoded as one slot).
typedef struct SpcObsBlock {
    const uint16_t *rows;      // f16 [physical rows][row_stride]
    const int32_t *row_index;  // [batch rows] or NULL
    const int32_t *counts;     // [batch rows] or NULL
    int64_t row_stride;        // values per physical row
    int32_t column_offset;     // column of slot 0, feature 0
    int32_t slot_count;
    int32_t raw_feature_count;
    int32_t feature_count;
    int32_t one_hot_type_count;
    int32_t one_hot_state_count;
    int32_t count_column;
} SpcObsBlock;

// Copies the rows a batch reads into contiguous memory: rows_out[b] = rows[row_index[b]], row_stride values each.
// The update does this once per chunk, so that its kernels read sequential memory instead of following row_index.
int spc_gather_observation_rows(spc_stream_t stream, const uint16_t *rows, const int32_t *row_index,
                                int32_t row_count, int32_t row_stride, uint16_t *rows_out);
// counts_out[b] = the valid-slot count of row b: the float in count_column of rows[b] (contiguous rows of
// row_stride values), truncated and clamped to [0, slot_count].
int spc_extract_slot_counts(spc_stream_t stream, const uint16_t *rows, int32_t row_count, int32_t row_stride,
                            int32_t count_column, int32_t slot_count, int32_t *counts_out);

// ---------------------------------------------------------------------------------------------------------------
// Fused slot encoder: per slot Linear(F -> D) -> LayerNorm(D, eps 1e-5) -> ReLU -> Linear(D -> D), then the maximum
// over the valid slots (0 when no slot is valid). Same math and rounding points as the reference's NVRTC kernels
// (PufferDrive/opengigaflow/ocean/cuda_slot_encoder.py), which mirror PyTorch's bf16 autocast:
//   pre_norm = bf16(x_bf16 @ W1^T + b1)        b1, b2 hold bf16-rounded values stored as f32
//   normed   = bf16(relu(layer_norm_f32(pre_norm) * gamma + beta))
//   encoded  = bf16(normed @ W2^T + b2)
// width D is 64, 128 or 256; features are zero-padded to feature_pad = 16 (F <= 16) or 32; D = 256 needs F <= 16.

// Weights of one encoder in the layouts the kernels read. All device pointers.
typedef struct SpcSlotEncoderWeights {
    int32_t width;               // D
    int32_t feature_pad;         // 16 or 32
    const uint16_t *w1_padded;   // bf16 [D][feature_pad], columns >= F are zero
    const float *b1;             // f32 [D], bf16-rounded values
    const float *gamma;          // f32 [D] LayerNorm weight
    const float *beta;           // f32 [D] LayerNorm bias
    const uint16_t *w2;          // bf16 [D][D] row-major (out, in), read by the backward kernel
    const uint16_t *w2_chunked;  // bf16 [D/32][D][32]: w2 with the input dimension split into chunks of 32, read
                                 // by the forward kernel
    const float *b2;             // f32 [D], bf16-rounded values
} SpcSlotEncoderWeights;

// pooled_out: bf16, row b at pooled_out + b * pooled_row_stride, D values (lets the caller write into a column
//             range of the concatenated feature matrix; must be 4-byte aligned)
// normed_out: bf16 [row_count * slot_count][D] post-ReLU activations for the backward pass, or NULL (inference)
// argmax_out: uint8 [row_count][D] winning slot per pooled feature, or NULL; required exactly when normed_out is
int spc_slot_encoder_forward(spc_stream_t stream, const SpcSlotEncoderWeights *weights, const SpcObsBlock *obs,
                             int32_t row_count, uint16_t *pooled_out, int64_t pooled_row_stride,
                             uint16_t *normed_out, uint8_t *argmax_out);

// Scratch memory of one backward call. Sizes come from spc_slot_encoder_backward_scratch_sizes for the largest
// row_count the caller will use.
typedef struct SpcSlotEncoderScratch {
    float *w1_partial;     // f32 [block_capacity][D][feature_pad]
    float *vec_partial;    // f32 [4][block_capacity][D]: b2, gamma, beta, b1
    float *w2_partial;     // f32 [w2_block_capacity][D][D]
    int32_t block_capacity;
    int32_t w2_block_capacity;
} SpcSlotEncoderScratch;

typedef struct SpcSlotEncoderScratchSizes {
    int32_t block_capacity;
    int32_t w2_block_capacity;
} SpcSlotEncoderScratchSizes;
SpcSlotEncoderScratchSizes spc_slot_encoder_backward_scratch_sizes(int32_t max_row_count, int32_t slot_count,
                                                                   int32_t sm_count);

// Where the parameter gradients of one encoder are accumulated (+=). f32, PyTorch layouts.
typedef struct SpcSlotEncoderGrads {
    float *w1;     // [D][F]
    float *b1;     // [D]
    float *gamma;  // [D]
    float *beta;   // [D]
    float *w2;     // [D][D]
    float *b2;     // [D]
} SpcSlotEncoderGrads;

// grad_pooled: bf16, row b at grad_pooled + b * grad_row_stride, D values (16-byte aligned rows)
// normed, argmax: what the forward call stored for the same rows
// The gradients are summed over the rows, rounded to bf16 where PyTorch's autocast would produce bf16 gradients
// (w1, b1, w2, b2) and added to grads.
int spc_slot_encoder_backward(spc_stream_t stream, const SpcSlotEncoderWeights *weights, const SpcObsBlock *obs,
                              int32_t row_count, const uint16_t *grad_pooled, int64_t grad_row_stride,
                              const uint16_t *normed, const uint8_t *argmax, const SpcSlotEncoderScratch *scratch,
                              int32_t sm_count, const SpcSlotEncoderGrads *grads);

// ---------------------------------------------------------------------------------------------------------------
// Dense layers: element-wise kernels around the cuBLAS matrix products (the products themselves are called from
// host code, see src/policy). bf16 results are computed in float32 and rounded once, as PyTorch does for bfloat16
// tensors. "n" is an element count.

// out = bf16(gelu(in)), exact (erf) GELU; in and out may be the same buffer.
int spc_gelu_bf16(spc_stream_t stream, const uint16_t *in, uint16_t *out, int64_t n);
// grad_in = bf16(grad_out * gelu'(pre_activation)); grad_in may alias grad_out.
int spc_gelu_backward_bf16(spc_stream_t stream, const uint16_t *grad_out, const uint16_t *pre_activation,
                           uint16_t *grad_in, int64_t n);
// out[r][c] = row_values[c]: the bias a following gemm with beta = 1 adds to.
int spc_fill_rows_bf16(spc_stream_t stream, const uint16_t *row_values, int32_t column_count, uint16_t *out,
                       int64_t row_count);
int spc_fill_rows_f32(spc_stream_t stream, const float *row_values, int32_t column_count, float *out,
                      int64_t row_count);
int spc_cast_bf16_to_f32(spc_stream_t stream, const uint16_t *in, float *out, int64_t n);
int spc_cast_f32_to_bf16(spc_stream_t stream, const float *in, uint16_t *out, int64_t n);
// out = the nearest bfloat16 value of in, kept as f32 (the bias format of the slot encoder kernels).
int spc_round_f32_to_bf16_values(spc_stream_t stream, const float *in, float *out, int64_t n);
// values = max(values, 0) in place.
int spc_relu_f32(spc_stream_t stream, float *values, int64_t n);
// grad = activation > 0 ? grad : 0 in place (activation is the ReLU output).
int spc_relu_backward_f32(spc_stream_t stream, float *grad, const float *activation, int64_t n);
// out[i] += (float) in[i]
int spc_accumulate_bf16(spc_stream_t stream, const uint16_t *in, float *out, int64_t n);
// out[c] += sum over rows of in[r][c], summed in f32 in row order; the bf16 variant rounds the sum to bfloat16
// first when round_to_bf16 is set (a bias gradient under autocast).
// partial_scratch: f32 [spc_column_sum_partial_rows(row_count)][column_count]
int64_t spc_column_sum_partial_rows(int64_t row_count);
int spc_column_sum_bf16(spc_stream_t stream, const uint16_t *in, int64_t row_count, int32_t column_count,
                        float *partial_scratch, float *out, int32_t round_to_bf16);
int spc_column_sum_f32(spc_stream_t stream, const float *in, int64_t row_count, int32_t column_count,
                       float *partial_scratch, float *out);
// Slot encoder weight layouts from the f32 master weights (see SpcSlotEncoderWeights).
int spc_pad_w1_bf16(spc_stream_t stream, const float *w1, int32_t width, int32_t feature_count, int32_t feature_pad,
                    uint16_t *w1_padded_out);
int spc_layout_w2_bf16(spc_stream_t stream, const float *w2, int32_t width, uint16_t *w2_out,
                       uint16_t *w2_chunked_out);

// ---------------------------------------------------------------------------------------------------------------
// PPO: rollout step, advantages, loss gradients. Port of PufferDrive/opengigaflow/rl.py (evaluate, _ppo_loss,
// _compute_advantages) and pytorch.py (sample_logits). Rollout arrays are time-major: element [step][agent] is at
// step * agent_count + agent, and that position is the "transition index" used by row_index arrays.

// One batch of agents at one rollout step: samples an action per row from softmax(logits) and stores the step.
// Random draws come from Philox with key = seed and counter (first_agent_row + row, rollout_step, stream), so they
// do not depend on how agents are batched.
typedef struct SpcRolloutStep {
    const float *logits;             // f32 [rows][action_count], actor output
    const float *values;             // f32 [rows], critic output
    const float *raw_rewards;        // f32 [rows], from the simulator
    const uint8_t *raw_terminals;    // [rows]
    const uint8_t *raw_truncations;  // [rows]
    const uint8_t *raw_masks;        // [rows]
    const float *action_table;       // f32 [action_count][2]: the continuous action of each class
    int32_t *actions_out;            // [rows] sampled class
    float *logprobs_out;             // [rows] log-probability of the sampled class
    float *rewards_out;              // [rows] reward (+ gamma * value where the step was truncated, not terminated)
    float *values_out;               // [rows]
    uint8_t *terminals_out;          // [rows] terminal | truncation
    uint8_t *masks_out;              // [rows]
    float *continuous_actions_out;   // f32 [rows][2], what the simulator receives
    int32_t row_count;
    int32_t action_count;
    int32_t first_agent_row;         // row of the first agent of this batch among all agents of the rank
    int32_t use_value_bootstrapping;
    int32_t normalize_rewards;       // reward = sign(r) * log1p(|r|) before the bootstrap term
    float gamma;
    uint64_t seed;
    uint64_t rollout_step;           // global step counter of the rank: unique per (epoch, step)
} SpcRolloutStep;
int spc_rollout_step(spc_stream_t stream, const SpcRolloutStep *step);

// Generalised advantage estimation in the reference's convention (rewards[t+1], values[t+1] and dones[t+1] feed
// advantages[t]; the last step's advantage is 0; done = terminal or masked; masked transitions get advantage 0).
// All arrays are [horizon][agent_count].
int spc_compute_advantages(spc_stream_t stream, const float *values, const float *rewards, const uint8_t *terminals,
                           const uint8_t *masks, float *advantages_out, int32_t horizon, int32_t agent_count,
                           float gamma, float gae_lambda);

// Sums over the valid (mask != 0) transitions, for the explained variance and the masked fraction:
// sums_out[0] = count, [1] = sum(returns), [2] = sum(returns^2), [3] = sum(advantages), [4] = sum(advantages^2),
// with returns = advantages + values. partial_scratch: f64 [spc_reduce_partial_count(n) * 5].
int64_t spc_reduce_partial_count(int64_t n);
int spc_valid_statistics(spc_stream_t stream, const float *advantages, const float *values, const uint8_t *masks,
                         int64_t n, double *partial_scratch, double *sums_out);

// Advantage normalisation statistics of one minibatch, in two steps so that several ranks can add up their sums
// in between (the reference all-reduces the mean and the squared deviations separately):
//   spc_indexed_sum                 sum_out[0] = sum of values[row_index[i]]
//   spc_indexed_squared_deviation   sum_out[0] = sum of (values[row_index[i]] - mean)^2, mean = *sum_in / total_count
//   spc_finish_advantage_stats      stats_out = { (float) mean, (float) sqrt(squared_deviation / (total_count - 1)) }
// partial_scratch: f64 [spc_reduce_partial_count(row_count)].
int spc_indexed_sum(spc_stream_t stream, const float *values, const int32_t *row_index, int64_t row_count,
                    double *partial_scratch, double *sum_out);
int spc_indexed_squared_deviation(spc_stream_t stream, const float *values, const int32_t *row_index,
                                  int64_t row_count, const double *sum_in, int64_t total_count,
                                  double *partial_scratch, double *sum_out);
int spc_finish_advantage_stats(spc_stream_t stream, const double *sum_in, const double *squared_deviation_in,
                               int64_t total_count, float *stats_out);

// Clipped policy loss and entropy bonus of one chunk of a minibatch: writes d loss / d logits and adds the chunk's
// share of the minibatch means to stat_sums = { policy_loss, entropy, approx_kl, clipfrac }.
//   loss = mean(max(-A * ratio, -A * clamp(ratio, 1 - clip, 1 + clip))) - ent_coef * mean(entropy)
//   A = (advantage - mean) / (std + 1e-8), ratio = exp(logprob(action) - old_logprob)
typedef struct SpcPolicyLoss {
    const float *logits;           // f32 [rows][action_count]
    const int32_t *row_index;      // [rows] transition index of each row
    const int32_t *actions;        // rollout arrays, indexed by transition
    const float *old_logprobs;
    const float *advantages;
    const float *advantage_stats;  // f32 [2]: mean and std of the whole minibatch's advantages
    float *grad_logits_out;        // f32 [rows][action_count]
    double *partial_scratch;       // f64 [spc_reduce_partial_count(rows) * 4]
    double *stat_sums;             // f64 [4], accumulated
    int32_t row_count;
    int32_t action_count;
    float clip_coef;
    float ent_coef;
    float mean_scale;              // 1 / rows of the whole minibatch: turns row sums into the minibatch mean
    float grad_weight;             // weight of this minibatch inside its gradient-accumulation group (1 if alone)
} SpcPolicyLoss;
int spc_ppo_policy_loss(spc_stream_t stream, const SpcPolicyLoss *loss);

// Value loss of one chunk: writes vf_coef * d value_loss / d values and adds to stat_sums[0] (value_loss).
//   value_loss = mean(0.5 * (value - return)^2), return = advantage + old_value; with vf_clip_coef >= 0 the
//   reference's clipped variant 0.5 * max((v - ret)^2, (old + clamp(v - old, -c, c) - ret)^2)
typedef struct SpcValueLoss {
    const float *values;           // f32 [rows], critic output
    const int32_t *row_index;
    const float *old_values;       // rollout arrays, indexed by transition
    const float *advantages;
    float *grad_values_out;        // f32 [rows]
    double *partial_scratch;       // f64 [spc_reduce_partial_count(rows)]
    double *stat_sums;             // f64 [1], accumulated
    int32_t row_count;
    float vf_coef;
    float vf_clip_coef;            // negative: no clipping
    float mean_scale;
    float grad_weight;
} SpcValueLoss;
int spc_ppo_value_loss(spc_stream_t stream, const SpcValueLoss *loss);

// ---------------------------------------------------------------------------------------------------------------
// Optimiser: gradient-norm clipping and AdamW as torch.nn.utils.clip_grad_norm_ and torch.optim.AdamW compute them.

// sum_out[0] = sum of values[i]^2, in f64. partial_scratch: f64 [spc_reduce_partial_count(n)].
int spc_sum_squares(spc_stream_t stream, const float *values, int64_t n, double *partial_scratch, double *sum_out);

// One AdamW step on params[0..n) with gradients scaled by min(1, max_grad_norm / (norm + 1e-6)), where
// norm = sqrt(*grad_sum_squares) (pass max_grad_norm <= 0 to skip clipping). Does not modify grads.
//   p *= 1 - lr * weight_decay;  m += (1 - beta1) * (g - m);  v = v * beta2 + (1 - beta2) * g * g
//   p -= (lr / bias_correction1) * m / (sqrt(v) / sqrt(bias_correction2) + eps)
typedef struct SpcAdamW {
    float *params;
    const float *grads;
    float *first_moment;
    float *second_moment;
    const double *grad_sum_squares;  // device f64 [1]
    int64_t n;
    float max_grad_norm;
    float decay_factor;           // 1 - lr * weight_decay
    float one_minus_beta1;
    float beta2;
    float one_minus_beta2;
    float step_size;              // lr / (1 - beta1^t)
    float bias_correction2_sqrt;  // sqrt(1 - beta2^t)
    float eps;
} SpcAdamW;
int spc_adamw_step(spc_stream_t stream, const SpcAdamW *step);

// values[i] = 0
int spc_zero_f32(spc_stream_t stream, float *values, int64_t n);
int spc_zero_f64(spc_stream_t stream, double *values, int64_t n);

// ---------------------------------------------------------------------------------------------------------------
// Transition selection for the PPO update (the advantage filter and the per-epoch permutation). These functions
// use Thrust; the two that return a count wait for the stream.

// Collects the indices of the valid transitions (mask != 0) into index_out and |advantage| of each into
// abs_advantage_out; with sort_descending the pairs are sorted by |advantage|, largest first (stable).
// *valid_count_out (host) receives their number.
int spc_select_valid(spc_stream_t stream, const float *advantages, const uint8_t *masks, int64_t n,
                     int32_t sort_descending, int32_t *index_out, float *abs_advantage_out,
                     int64_t *valid_count_out);
// *count_out (host) = number of leading elements of sorted_descending[0..n) that are >= threshold.
int spc_count_at_least(spc_stream_t stream, const float *sorted_descending, int64_t n, float threshold,
                       int64_t *count_out);
// permutation_out[0..n) = index[0..n) in a random order drawn from Philox(seed; element, permutation_number).
// key_scratch: u64 [n]. permutation_out must not alias index.
int spc_random_permutation(spc_stream_t stream, const int32_t *index, int64_t n, uint64_t seed,
                           uint64_t permutation_number, uint64_t *key_scratch, int32_t *permutation_out);

// ---------------------------------------------------------------------------------------------------------------
// Tensor-core peak: the denominator of the MFU metrics. The same spin kernel as the reference's
// opengigaflow/tensor_core_peak.py: bf16 mma.sync on register-held fragments, no memory traffic in the loop.

// Enqueues launch_count launches of the spin kernel on 4 blocks per SM.
// sink: f32 [spc_tensor_core_spin_sink_count(sm_count)]
int64_t spc_tensor_core_spin_sink_count(int32_t sm_count);
int spc_tensor_core_spin(spc_stream_t stream, int32_t sm_count, float *sink, int32_t launch_count);
// Model FLOPs of one launch (2 FLOPs per multiply-add of every mma the launch executes).
double spc_tensor_core_spin_flops_per_launch(int32_t sm_count);

#ifdef __cplusplus
}  // extern "C"
#endif
