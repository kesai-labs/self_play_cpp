// PPO kernels: rollout step (action sampling and bookkeeping), advantages, loss gradients and their statistics
// (interface in gpu_api.h). Port of PufferDrive/opengigaflow/rl.py (evaluate, _ppo_loss, _compute_advantages),
// pytorch.py (sample_logits, entropy) and extensions/cuda/custom_gae.cu.
//
// Every sum over rows is a deterministic float64 reduction (reduce.cuh).
#include "base/philox.h"
#include "gpu/kernels/kernel_common.cuh"
#include "gpu/kernels/reduce.cuh"

namespace {

constexpr int THREADS = REDUCE_THREADS;
constexpr int MAX_ACTION_COUNT = 64;

inline int grid_for(int64_t n) { return (int) ((n + THREADS - 1) / THREADS); }

// Softmax pieces of one logits row, computed the way torch.logsumexp and F.softmax do.
template <int MAX_K>
struct RowDistribution {
    float log_sum_exp;
    float logits[MAX_K];
    float probabilities[MAX_K];
};

template <int FIXED_ACTIONS, int MAX_K>
__device__ __forceinline__ void row_distribution(const float *__restrict__ logits_in, int action_count,
                                                 RowDistribution<MAX_K> &row) {
    const int n = FIXED_ACTIONS > 0 ? FIXED_ACTIONS : action_count;
    float max_logit = logits_in[0];
    row.logits[0] = max_logit;
    #pragma unroll
    for (int action = 1; action < (FIXED_ACTIONS > 0 ? FIXED_ACTIONS : n); action++) {
        float v = logits_in[action];
        row.logits[action] = v;
        max_logit = fmaxf(max_logit, v);
    }
    float sum = 0.0f;
    #pragma unroll
    for (int action = 0; action < (FIXED_ACTIONS > 0 ? FIXED_ACTIONS : n); action++) {
        float p = expf(row.logits[action] - max_logit);
        row.probabilities[action] = p;
        sum += p;
    }
    row.log_sum_exp = max_logit + logf(sum);
    #pragma unroll
    for (int action = 0; action < (FIXED_ACTIONS > 0 ? FIXED_ACTIONS : n); action++) {
        row.probabilities[action] /= sum;
    }
}

template <int FIXED_ACTIONS>
__global__ void rollout_step_kernel(SpcRolloutStep step) {
    constexpr int MAX_K = FIXED_ACTIONS > 0 ? FIXED_ACTIONS : MAX_ACTION_COUNT;
    const int n = FIXED_ACTIONS > 0 ? FIXED_ACTIONS : step.action_count;
    int row = blockIdx.x * THREADS + threadIdx.x;
    if (row >= step.row_count) return;
    const float *logits = step.logits + (int64_t) row * n;
    RowDistribution<MAX_K> distribution;
    row_distribution<FIXED_ACTIONS>(logits, n, distribution);

    const uint32_t agent_row = (uint32_t) (step.first_agent_row + row);
    const uint64_t rollout_step = step.rollout_step;

    // inverse-CDF sampling as torch.multinomial does it in sample_logits: a uniform in (0, 1] and the first action
    // whose cumulative probability reaches it, so every action is drawn with its own probability, however small. A
    // uniform in [0, 1) with ">" took the first action of any nonzero probability (even 1e-38) whenever the draw was
    // exactly 0, in 1 of 2^24 rows, and stored a log-probability down to -87 for it, which can make a PPO ratio
    // enormous (README.md section 1.6, the Muon study). The last sum equals total, so the default below is only for a
    // NaN target. A NaN probability counts as 1e-8, as torch.nan_to_num does in sample_logits.
    PhiloxOutput random = philox4x32((uint32_t) step.seed, (uint32_t) (step.seed >> 32), agent_row,
                                     (uint32_t) rollout_step, (uint32_t) (rollout_step >> 32),
                                     PHILOX_STREAM_ACTION_SAMPLING);
    float total = 0.0f;
    #pragma unroll
    for (int action = 0; action < (FIXED_ACTIONS > 0 ? FIXED_ACTIONS : n); action++) {
        float probability = distribution.probabilities[action];
        if (isnan(probability)) probability = 1e-8f;
        distribution.probabilities[action] = probability;
        total += probability;
    }
    float target = philox_uniform_float_positive(random.v[0]) * total;
    int sampled = n - 1;
    float cumulative = 0.0f;
    #pragma unroll
    for (int action = 0; action < (FIXED_ACTIONS > 0 ? FIXED_ACTIONS : n); action++) {
        cumulative += distribution.probabilities[action];
        if (cumulative >= target) {
            sampled = action;
            break;
        }
    }

    float value = step.values[row];
    bool terminal = step.raw_terminals[row] != 0;
    bool truncation = step.raw_truncations[row] != 0;
    float reward = step.raw_rewards[row];
    if (step.normalize_rewards) reward = copysignf(log1pf(fabsf(reward)), reward);
    // a truncated episode exposes its pre-reset state here, so V(observation) is the bootstrap value; with
    // truncation_value_max at most that much of it is paid (the stored value stays the critic's)
    if (step.use_value_bootstrapping && truncation && !terminal) {
        const float paid_value = step.truncation_value_max > 0.0f ? fminf(value, step.truncation_value_max) : value;
        reward += step.gamma * paid_value;
    }

    step.actions_out[row] = sampled;
    step.logprobs_out[row] = distribution.logits[sampled] - distribution.log_sum_exp;
    step.rewards_out[row] = reward;
    step.values_out[row] = value;
    step.terminals_out[row] = (terminal || truncation) ? 1 : 0;
    step.masks_out[row] = step.raw_masks[row];
    step.continuous_actions_out[row * 2] = step.action_table[sampled * 2];
    step.continuous_actions_out[row * 2 + 1] = step.action_table[sampled * 2 + 1];
}

// One thread per agent walks its segment backwards (custom_gae.cu, with the mask handling of
// _compute_advantages folded in). Keeps values[next] and masks[next] in registers across steps.
__global__ void advantages_kernel(const float *__restrict__ values, const float *__restrict__ rewards,
                                  const uint8_t *__restrict__ terminals, const uint8_t *__restrict__ masks,
                                  float *__restrict__ advantages, int horizon, int agent_count, float gamma,
                                  float gae_lambda) {
    int agent = blockIdx.x * THREADS + threadIdx.x;
    if (agent >= agent_count) return;
    int64_t next = (int64_t) (horizon - 1) * agent_count + agent;
    advantages[next] = 0.0f;
    float val_next = values[next];
    uint8_t mask_next = masks[next];
    float last = 0.0f;
    for (int step = horizon - 2; step >= 0; step--) {
        int64_t here = next - agent_count;
        float val_here = values[here];
        uint8_t mask_here = masks[here];
        bool done_next = terminals[next] != 0 || mask_next == 0;
        float next_nonterminal = done_next ? 0.0f : 1.0f;
        float delta = rewards[next] + gamma * val_next * next_nonterminal - val_here;
        last = delta + gamma * gae_lambda * last * next_nonterminal;
        advantages[here] = mask_here != 0 ? last : 0.0f;
        next = here;
        val_next = val_here;
        mask_next = mask_here;
    }
}

__global__ void valid_statistics_kernel(const float *advantages, const float *values, const uint8_t *masks, int64_t n,
                                        double *partial) {
    __shared__ double scratch[THREADS];
    int64_t i = (int64_t) blockIdx.x * THREADS + threadIdx.x;
    bool valid = i < n && masks[i] != 0;
    double advantage = valid ? (double) advantages[i] : 0.0;
    double ret = valid ? (double) advantages[i] + (double) values[i] : 0.0;
    double stats[5] = {valid ? 1.0 : 0.0, ret, ret * ret, advantage, advantage * advantage};
    for (int stat = 0; stat < 5; stat++) {
        double total = block_tree_sum(stats[stat], scratch);
        if (threadIdx.x == 0) partial[(int64_t) blockIdx.x * 5 + stat] = total;
    }
}

__global__ void indexed_sum_kernel(const float *values, const int32_t *row_index, int64_t row_count, double *partial) {
    __shared__ double scratch[THREADS];
    int64_t i = (int64_t) blockIdx.x * THREADS + threadIdx.x;
    double value = i < row_count ? (double) values[row_index[i]] : 0.0;
    double total = block_tree_sum(value, scratch);
    if (threadIdx.x == 0) partial[blockIdx.x] = total;
}

__global__ void indexed_sum_and_sq_kernel(const float *__restrict__ values, const int32_t *__restrict__ row_index,
                                          int64_t row_count, double *__restrict__ partial) {
    __shared__ double scratch[THREADS];
    int64_t i = (int64_t) blockIdx.x * THREADS + threadIdx.x;
    double v = i < row_count ? (double) values[row_index[i]] : 0.0;
    double sum = block_tree_sum(v, scratch);
    if (threadIdx.x == 0) partial[(int64_t) blockIdx.x * 2] = sum;
    double sum_sq = block_tree_sum(v * v, scratch);
    if (threadIdx.x == 0) partial[(int64_t) blockIdx.x * 2 + 1] = sum_sq;
}

__global__ void indexed_squared_deviation_kernel(const float *values, const int32_t *row_index, int64_t row_count,
                                                 const double *sum_in, int64_t total_count, double *partial) {
    __shared__ double scratch[THREADS];
    int64_t i = (int64_t) blockIdx.x * THREADS + threadIdx.x;
    float mean = (float) (*sum_in / (double) total_count);  // float32 mean and deviation, as torch computes them
    double value = 0.0;
    if (i < row_count) {
        float deviation = values[row_index[i]] - mean;
        value = (double) deviation * (double) deviation;
    }
    double total = block_tree_sum(value, scratch);
    if (threadIdx.x == 0) partial[blockIdx.x] = total;
}

__global__ void finish_advantage_stats_kernel(const double *sum_in, const double *squared_deviation_in,
                                              int64_t total_count, float *stats_out) {
    if (threadIdx.x != 0) return;
    stats_out[0] = (float) (*sum_in / (double) total_count);
    stats_out[1] = (float) sqrt(*squared_deviation_in / (double) (total_count - 1));  // Bessel's correction
}

__global__ void finish_advantage_stats_from_moments_kernel(const double *sums_in, int64_t total_count,
                                                           float *stats_out) {
    if (threadIdx.x != 0) return;
    const double sum = sums_in[0];
    const double sum_sq = sums_in[1];
    const double mean = sum / (double) total_count;
    const double ss = fmax(sum_sq - sum * mean, 0.0);
    stats_out[0] = (float) mean;
    stats_out[1] = (float) sqrt(ss / (double) (total_count - 1));
}

template <int FIXED_ACTIONS>
__global__ void policy_loss_kernel(SpcPolicyLoss loss) {
    constexpr int MAX_K = FIXED_ACTIONS > 0 ? FIXED_ACTIONS : MAX_ACTION_COUNT;
    const int n = FIXED_ACTIONS > 0 ? FIXED_ACTIONS : loss.action_count;
    __shared__ double scratch[THREADS];
    int row = blockIdx.x * THREADS + threadIdx.x;
    double stats[4] = {0.0, 0.0, 0.0, 0.0};
    if (row < loss.row_count) {
        const float *logits = loss.logits + (int64_t) row * n;
        RowDistribution<MAX_K> distribution;
        row_distribution<FIXED_ACTIONS>(logits, n, distribution);
        int transition = loss.row_index[row];
        int action = loss.actions[transition];

        float normalized_advantage =
            (loss.advantages[transition] - loss.advantage_stats[0]) / (loss.advantage_stats[1] + 1e-8f);
        float new_logprob = distribution.logits[action] - distribution.log_sum_exp;
        float log_ratio = new_logprob - loss.old_logprobs[transition];
        float ratio = expf(log_ratio);
        float clamped_ratio = fminf(fmaxf(ratio, 1.0f - loss.clip_coef), 1.0f + loss.clip_coef);
        float unclipped = -normalized_advantage * ratio;
        float clipped = -normalized_advantage * clamped_ratio;
        float policy_loss = fmaxf(unclipped, clipped);
        // d max(unclipped, clipped) / d ratio: the unclipped branch always carries -A; the clipped branch carries
        // -A only inside the clip range, where both are equal (torch.max splits the gradient evenly on ties,
        // which adds up to -A there).
        bool inside = ratio >= 1.0f - loss.clip_coef && ratio <= 1.0f + loss.clip_coef;
        float grad_ratio = (unclipped > clipped || inside) ? -normalized_advantage : 0.0f;
        float grad_logprob = grad_ratio * ratio;

        float entropy = 0.0f;
        #pragma unroll
        for (int k = 0; k < (FIXED_ACTIONS > 0 ? FIXED_ACTIONS : n); k++) {
            float normalized_logit = distribution.logits[k] - distribution.log_sum_exp;
            entropy -= distribution.probabilities[k] * normalized_logit;
        }
        float scale = loss.mean_scale * loss.grad_weight;
        float *grad = loss.grad_logits_out + (int64_t) row * n;
        #pragma unroll
        for (int k = 0; k < (FIXED_ACTIONS > 0 ? FIXED_ACTIONS : n); k++) {
            float probability = distribution.probabilities[k];
            float normalized_logit = distribution.logits[k] - distribution.log_sum_exp;
            float grad_policy = grad_logprob * ((k == action ? 1.0f : 0.0f) - probability);
            // loss has -ent_coef * entropy, and d entropy / d logit_k = -p_k * (log p_k + entropy)
            float grad_entropy = loss.ent_coef * probability * (normalized_logit + entropy);
            grad[k] = scale * (grad_policy + grad_entropy);
        }
        stats[0] = (double) policy_loss * loss.mean_scale;
        stats[1] = (double) entropy * loss.mean_scale;
        stats[2] = (double) ((ratio - 1.0f) - log_ratio) * loss.mean_scale;
        stats[3] = (fabsf(ratio - 1.0f) > loss.clip_coef ? 1.0 : 0.0) * loss.mean_scale;
    }
    for (int stat = 0; stat < 4; stat++) {
        double total = block_tree_sum(stats[stat], scratch);
        if (threadIdx.x == 0) loss.partial_scratch[(int64_t) blockIdx.x * 4 + stat] = total;
    }
}

__global__ void value_loss_kernel(SpcValueLoss loss) {
    __shared__ double scratch[THREADS];
    int row = blockIdx.x * THREADS + threadIdx.x;
    double stat = 0.0;
    if (row < loss.row_count) {
        int transition = loss.row_index[row];
        float value = loss.values[row];
        float old_value = loss.old_values[transition];
        float target = loss.advantages[transition] + old_value;  // the return
        float error = value - target;
        float value_loss = 0.5f * error * error;
        float grad = error;
        if (loss.vf_clip_coef >= 0.0f) {
            float clamped_delta = fminf(fmaxf(value - old_value, -loss.vf_clip_coef), loss.vf_clip_coef);
            float clipped_error = old_value + clamped_delta - target;
            bool inside = fabsf(value - old_value) <= loss.vf_clip_coef;
            float unclipped_square = error * error, clipped_square = clipped_error * clipped_error;
            value_loss = 0.5f * fmaxf(unclipped_square, clipped_square);
            float clipped_grad = inside ? clipped_error : 0.0f;
            if (unclipped_square > clipped_square) {
                grad = error;
            } else if (unclipped_square < clipped_square) {
                grad = clipped_grad;
            } else {
                grad = 0.5f * error + 0.5f * clipped_grad;  // torch.max splits the gradient evenly on ties
            }
        }
        loss.grad_values_out[row] = loss.vf_coef * grad * loss.mean_scale * loss.grad_weight;
        stat = (double) value_loss * loss.mean_scale;
    }
    double total = block_tree_sum(stat, scratch);
    if (threadIdx.x == 0) loss.partial_scratch[blockIdx.x] = total;
}

}  // namespace

extern "C" {

int64_t spc_reduce_partial_count(int64_t n) { return reduce_partial_entry_count(n); }

int spc_rollout_step(spc_stream_t stream, const SpcRolloutStep *step) {
    if (step->row_count <= 0 || step->action_count < 1 || step->action_count > MAX_ACTION_COUNT) {
        return (int) cudaErrorInvalidValue;
    }
    if (step->action_count == 12) {
        rollout_step_kernel<12><<<grid_for(step->row_count), THREADS, 0, stream>>>(*step);
    } else {
        rollout_step_kernel<0><<<grid_for(step->row_count), THREADS, 0, stream>>>(*step);
    }
    return (int) cudaGetLastError();
}

int spc_compute_advantages(spc_stream_t stream, const float *values, const float *rewards, const uint8_t *terminals,
                           const uint8_t *masks, float *advantages_out, int32_t horizon, int32_t agent_count,
                           float gamma, float gae_lambda) {
    if (horizon < 1 || agent_count < 1) return (int) cudaErrorInvalidValue;
    advantages_kernel<<<grid_for(agent_count), THREADS, 0, stream>>>(values, rewards, terminals, masks, advantages_out,
                                                                     horizon, agent_count, gamma, gae_lambda);
    return (int) cudaGetLastError();
}

int spc_valid_statistics(spc_stream_t stream, const float *advantages, const float *values, const uint8_t *masks,
                         int64_t n, double *partial_scratch, double *sums_out) {
    if (n <= 0) return (int) cudaErrorInvalidValue;
    valid_statistics_kernel<<<grid_for(n), THREADS, 0, stream>>>(advantages, values, masks, n, partial_scratch);
    cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) return (int) error;
    return (int) launch_reduce_partials(stream, partial_scratch, grid_for(n), 5, sums_out, false);
}

int spc_indexed_sum(spc_stream_t stream, const float *values, const int32_t *row_index, int64_t row_count,
                    double *partial_scratch, double *sum_out) {
    if (row_count <= 0) return (int) cudaErrorInvalidValue;
    indexed_sum_kernel<<<grid_for(row_count), THREADS, 0, stream>>>(values, row_index, row_count, partial_scratch);
    cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) return (int) error;
    return (int) launch_reduce_partials(stream, partial_scratch, grid_for(row_count), 1, sum_out, false);
}

int spc_indexed_sum_and_sq(spc_stream_t stream, const float *values, const int32_t *row_index, int64_t row_count,
                           double *partial_scratch, double *sums_out) {
    if (row_count <= 0) return (int) cudaErrorInvalidValue;
    indexed_sum_and_sq_kernel<<<grid_for(row_count), THREADS, 0, stream>>>(values, row_index, row_count, partial_scratch);
    cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) return (int) error;
    return (int) launch_reduce_partials(stream, partial_scratch, grid_for(row_count), 2, sums_out, false);
}

int spc_indexed_squared_deviation(spc_stream_t stream, const float *values, const int32_t *row_index,
                                  int64_t row_count, const double *sum_in, int64_t total_count,
                                  double *partial_scratch, double *sum_out) {
    if (row_count <= 0 || total_count <= 0) return (int) cudaErrorInvalidValue;
    indexed_squared_deviation_kernel<<<grid_for(row_count), THREADS, 0, stream>>>(values, row_index, row_count, sum_in,
                                                                                  total_count, partial_scratch);
    cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) return (int) error;
    return (int) launch_reduce_partials(stream, partial_scratch, grid_for(row_count), 1, sum_out, false);
}

int spc_finish_advantage_stats(spc_stream_t stream, const double *sum_in, const double *squared_deviation_in,
                               int64_t total_count, float *stats_out) {
    finish_advantage_stats_kernel<<<1, 32, 0, stream>>>(sum_in, squared_deviation_in, total_count, stats_out);
    return (int) cudaGetLastError();
}

int spc_finish_advantage_stats_from_moments(spc_stream_t stream, const double *sums_in, int64_t total_count,
                                            float *stats_out) {
    finish_advantage_stats_from_moments_kernel<<<1, 32, 0, stream>>>(sums_in, total_count, stats_out);
    return (int) cudaGetLastError();
}

int spc_ppo_policy_loss(spc_stream_t stream, const SpcPolicyLoss *loss) {
    if (loss->row_count <= 0 || loss->action_count < 1 || loss->action_count > MAX_ACTION_COUNT) {
        return (int) cudaErrorInvalidValue;
    }
    if (loss->action_count == 12) {
        policy_loss_kernel<12><<<grid_for(loss->row_count), THREADS, 0, stream>>>(*loss);
    } else {
        policy_loss_kernel<0><<<grid_for(loss->row_count), THREADS, 0, stream>>>(*loss);
    }
    cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) return (int) error;
    return (int) launch_reduce_partials(stream, loss->partial_scratch, grid_for(loss->row_count), 4,
                               loss->stat_sums, true);
}

int spc_ppo_value_loss(spc_stream_t stream, const SpcValueLoss *loss) {
    if (loss->row_count <= 0) return (int) cudaErrorInvalidValue;
    value_loss_kernel<<<grid_for(loss->row_count), THREADS, 0, stream>>>(*loss);
    cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) return (int) error;
    return (int) launch_reduce_partials(stream, loss->partial_scratch, grid_for(loss->row_count), 1,
                               loss->stat_sums, true);
}

}  // extern "C"
