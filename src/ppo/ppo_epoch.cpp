#include "ppo/ppo_epoch.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace spc {

void epoch_selection_create(gpu::Device &device, EpochSelection &selection, int64_t transition_capacity) {
    SPC_CHECK(transition_capacity > 0 && transition_capacity <= std::numeric_limits<int32_t>::max(),
              "{} transitions do not fit 32-bit transition indices", transition_capacity);
    selection.transition_capacity = transition_capacity;
    selection.index_a = gpu::device_alloc<int32_t>(device, transition_capacity, "selection.index_a");
    selection.index_b = gpu::device_alloc<int32_t>(device, transition_capacity, "selection.index_b");
    selection.abs_advantage = gpu::device_alloc<float>(device, transition_capacity, "selection.abs_advantage");
    selection.permutation_keys = gpu::device_alloc<uint64_t>(device, transition_capacity, "selection.permutation_keys");
    selection.valid_sums = gpu::device_alloc<double>(device, 5, "selection.valid_sums");
}

EpochResult ppo_update_epoch(gpu::Device &device, Comm &comm, Policy &policy, UpdateWorkspace &workspace,
                             EpochSelection &selection, RolloutBuffer &rollout, const EpochSettings &settings,
                             int64_t epoch, double &ema_max, uint64_t &permutation_counter) {
    const cudaStream_t stream = device.stream;
    const int64_t total_transitions = (int64_t) rollout.horizon * rollout.agent_count;
    SPC_CHECK(total_transitions <= selection.transition_capacity);
    SPC_CHECK(spc_reduce_partial_count(total_transitions) * 5 <= workspace.partial_scratch_count);
    EpochResult result;
    EpochLosses &losses = result.losses;

    // ---- advantages; returns are advantages + values (rl.py:551-557)
    gpu::device_stage(device, "advantages");
    SPC_CUDA(spc_compute_advantages(stream, rollout.values, rollout.rewards, rollout.terminals, rollout.masks,
                                    rollout.advantages, rollout.horizon, rollout.agent_count, settings.gamma,
                                    settings.gae_lambda));
    SPC_CUDA(spc_valid_statistics(stream, rollout.advantages, rollout.values, rollout.masks, total_transitions,
                                  workspace.partial_scratch, selection.valid_sums));

    // ---- which transitions train (rl.py:574-623). index_a holds the valid transitions, largest |advantage|
    // first when the filter is on, so every variant of the filter keeps a prefix of that list.
    int64_t valid_count = 0;
    gpu::device_stage(device, "select transitions");
    SPC_CUDA(spc_select_valid(stream, rollout.advantages, rollout.masks, total_transitions,
                              settings.adv_filter_enabled ? 1 : 0, selection.index_a, selection.abs_advantage,
                              &valid_count));
    losses.masked_fraction = 1.0 - (double) valid_count / (double) std::max<int64_t>(total_transitions, 1);
    // log replay: the env batches end with the replay workers' rows (env/env_pool.hpp, EnvBatch)
    const int32_t first_replay_row = rollout.batch_agent_count - rollout.replay_batch_agent_count;
    result.valid_count = valid_count;
    if (rollout.replay_batch_agent_count > 0) {
        SPC_CUDA(spc_count_batch_tail_rows(stream, selection.index_a, valid_count, rollout.batch_agent_count,
                                           first_replay_row, &result.replay_valid_count));
    }

    const int64_t optimizer_batch_size = settings.minibatch_size * settings.accumulate_minibatches;
    int32_t *kept_index = selection.index_a;
    int32_t *other_index = selection.index_b;
    int64_t kept_count = valid_count;
    if (settings.adv_filter_enabled) {
        double threshold = 0.0;
        if (settings.adv_filter_fixed_minibatch_count) {
            kept_count = std::min<int64_t>((int64_t) *settings.adv_filter_fixed_minibatch_count * optimizer_batch_size,
                                           valid_count);
            if (kept_count > 0) {
                threshold = gpu::device_download(device, selection.abs_advantage + kept_count - 1, 1)[0];
            }
        } else {
            // the largest |advantage|, or with adv_filter_quantile q < 1 the one that (1 - q) * valid_count others exceed
            const int64_t scale_rank =
                std::clamp<int64_t>((int64_t) ((1.0 - settings.adv_filter_quantile) * (double) valid_count), 0,
                                    std::max<int64_t>(valid_count - 1, 0));
            double current_max =
                valid_count > 0 ? gpu::device_download(device, selection.abs_advantage + scale_rank, 1)[0] : 0.0;
            ema_max = epoch == 0 ? current_max
                                 : settings.adv_filter_ewma_beta * current_max +
                                       (1.0 - settings.adv_filter_ewma_beta) * ema_max;
            threshold = settings.adv_filter_threshold_scale * ema_max;
            SPC_CUDA(spc_count_at_least(stream, selection.abs_advantage, valid_count, (float) threshold, &kept_count));
            losses.ema_max = ema_max;
            losses.has_ema_max = true;
        }
        // ranks keep different counts: all trim to the smallest, keeping their largest advantages
        kept_count = comm_allreduce_min_i64(comm, kept_count);
        losses.filter_threshold = threshold;
        losses.kept_fraction = (double) kept_count / (double) std::max<int64_t>(valid_count, 1);
        losses.filtered_fraction = 1.0 - losses.kept_fraction;
        losses.has_filter = true;
    } else {
        // ranks mask different row counts: all trim to the smallest count with a random subset
        int64_t min_count = comm_allreduce_min_i64(comm, valid_count);
        if (min_count < valid_count && min_count > 0) {
            SPC_CUDA(spc_random_permutation(stream, kept_index, valid_count, settings.permutation_seed,
                                            permutation_counter++, selection.permutation_keys, other_index));
            std::swap(kept_index, other_index);
        }
        kept_count = min_count;
    }

    result.kept_count = kept_count;
    if (rollout.replay_batch_agent_count > 0) {
        SPC_CUDA(spc_count_batch_tail_rows(stream, kept_index, kept_count, rollout.batch_agent_count, first_replay_row,
                                           &result.replay_kept_count));
    }

    // ---- minibatches (rl.py:631-681)
    int64_t retained_count = kept_count;
    // a lone trailing transition has no sample std to normalise its advantage with, so it sits out this update
    if (retained_count % settings.minibatch_size == 1) retained_count -= 1;
    if (settings.discard_partial_minibatch && retained_count > optimizer_batch_size) {
        retained_count -= retained_count % optimizer_batch_size;
    }
    SPC_CUDA(spc_zero_f64(stream, workspace.loss_stat_sums, LOSS_STAT_COUNT));
    RolloutView view{
        .observations = rollout.observations,
        .actions = rollout.actions,
        .logprobs = rollout.logprobs,
        .values = rollout.values,
        .advantages = rollout.advantages,
    };
    for (int update_epoch = 0; update_epoch < settings.update_epochs && retained_count > 0; ++update_epoch) {
        gpu::device_stage(device, "permutation");
        SPC_CUDA(spc_random_permutation(stream, kept_index, kept_count, settings.permutation_seed,
                                        permutation_counter++, selection.permutation_keys, other_index));
        const int32_t *permutation = other_index;
        for (int64_t start = 0; start < retained_count; start += settings.minibatch_size) {
            // the slice permutation[start : start + minibatch_size] of all kept transitions, as in the reference
            const int64_t row_count = std::min(settings.minibatch_size, kept_count - start);
            const int64_t accumulation_start = (start / optimizer_batch_size) * optimizer_batch_size;
            const int64_t accumulation_end = std::min(accumulation_start + optimizer_batch_size, retained_count);
            // mean losses contribute in proportion to their samples, including a partial final group
            float grad_weight = 1.0f;
            if (settings.accumulate_minibatches > 1) {
                grad_weight = (float) ((double) row_count / (double) (accumulation_end - accumulation_start));
            }
            // the optimizer step follows this minibatch unless more minibatches accumulate into the same step
            // (flush at the end of each PPO epoch so updates never span two permutations)
            const bool completes_optimizer_step = start + settings.minibatch_size >= accumulation_end;
            ppo_accumulate_minibatch(device, comm, policy, workspace, view, permutation + start, row_count,
                                     settings.ppo, settings.ent_coef, grad_weight, completes_optimizer_step);
            result.minibatch_count += 1;
            if (!completes_optimizer_step) continue;
            ppo_optimizer_step(device, comm, policy, workspace, settings.ppo, settings.learning_rate);
            result.optimizer_step_count += 1;
        }
    }

    // ---- statistics (one wait for everything queued above)
    gpu::device_stage(device, "epoch statistics");
    std::vector<double> stat_sums = gpu::device_download(device, workspace.loss_stat_sums, LOSS_STAT_COUNT);
    std::vector<double> valid_sums = gpu::device_download(device, selection.valid_sums, 5);
    if (result.minibatch_count > 0) {
        const double minibatches = (double) result.minibatch_count;
        losses.policy_loss = stat_sums[LOSS_STAT_POLICY] / minibatches;
        losses.value_loss = stat_sums[LOSS_STAT_VALUE] / minibatches;
        losses.entropy = stat_sums[LOSS_STAT_ENTROPY] / minibatches;
        losses.approx_kl = stat_sums[LOSS_STAT_APPROX_KL] / minibatches;
        losses.clipfrac = stat_sums[LOSS_STAT_CLIPFRAC] / minibatches;
    }
    if (result.optimizer_step_count > 0) {
        std::vector<double> sum_squares = gpu::device_download(device, workspace.grad_sum_squares, 2);
        losses.actor_grad_norm = std::sqrt(sum_squares[0]);
        losses.critic_grad_norm = std::sqrt(sum_squares[1]);
        losses.has_grad_norm = true;
    }
    // over the valid transitions: explained variance, 1 - var(returns - values) / var(returns) with biased
    // variances, the mean return (discounted_returns) and the mean value (returns - advantages)
    const double n = valid_sums[0];
    losses.explained_variance = std::numeric_limits<double>::quiet_NaN();
    losses.discounted_returns = std::numeric_limits<double>::quiet_NaN();
    losses.value_mean = std::numeric_limits<double>::quiet_NaN();
    if (n > 0.0) {
        double return_mean = valid_sums[1] / n, advantage_mean = valid_sums[3] / n;
        double return_variance = valid_sums[2] / n - return_mean * return_mean;
        double residual_variance = valid_sums[4] / n - advantage_mean * advantage_mean;
        if (return_variance > 0.0) losses.explained_variance = 1.0 - residual_variance / return_variance;
        losses.discounted_returns = return_mean;
        losses.value_mean = return_mean - advantage_mean;
    }
    result.trained_transition_count = (int64_t) settings.update_epochs * retained_count;
    gpu::device_stage(device, "other");
    return result;
}

}  // namespace spc
