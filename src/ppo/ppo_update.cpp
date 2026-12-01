#include "ppo/ppo_update.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace spc {

void update_workspace_create(gpu::Device &device, UpdateWorkspace &workspace, const Policy &policy, int chunk_rows,
                             int64_t largest_reduction_count, bool muon) {
    SPC_CHECK(chunk_rows >= 1);
    workspace.chunk_rows = chunk_rows;
    train_workspace_create(device, workspace.train, policy.shape, chunk_rows, policy.fp8);
    workspace.advantage_stats = gpu::device_alloc<float>(device, 2, "update.advantage_stats");
    workspace.advantage_sums = gpu::device_alloc<double>(device, 2, "update.advantage_sums");
    workspace.loss_stat_sums = gpu::device_alloc<double>(device, LOSS_STAT_COUNT, "update.loss_stat_sums");
    workspace.grad_sum_squares = gpu::device_alloc<double>(device, 2, "update.grad_sum_squares");
    // the widest reduction writes 5 partial sums per block
    int64_t largest = std::max<int64_t>({largest_reduction_count, policy.layout.total_count, chunk_rows});
    workspace.partial_scratch_count = spc_reduce_partial_count(largest) * 5;
    workspace.partial_scratch = gpu::device_alloc<double>(device, workspace.partial_scratch_count, "update.partial_scratch");
    workspace.first_moment = gpu::device_alloc<float>(device, policy.layout.total_count, "update.adam_first_moment");
    workspace.second_moment = gpu::device_alloc<float>(device, policy.layout.total_count, "update.adam_second_moment");
    workspace.optimizer_step_count = 0;
    if (!muon) return;
    workspace.muon_matrices = policy_hidden_matrices(policy.layout);
    SPC_CHECK(!workspace.muon_matrices.empty(), "the policy has no hidden weight matrix for Muon");
    std::vector<uint8_t> skip(policy.layout.total_count, 0);
    int64_t largest_matrix = 0;
    int largest_short_side = 0;
    for (const HiddenMatrix &matrix : workspace.muon_matrices) {
        const int64_t count = (int64_t) matrix.rows * matrix.cols;
        std::fill(skip.begin() + matrix.offset, skip.begin() + matrix.offset + count, uint8_t{1});
        largest_matrix = std::max(largest_matrix, count);
        largest_short_side = std::max(largest_short_side, std::min(matrix.rows, matrix.cols));
    }
    workspace.adamw_skip = gpu::device_alloc<uint8_t>(device, skip.size(), "update.adamw_skip");
    gpu::device_upload(device, workspace.adamw_skip, skip);

    // Compact index lists of non-Muon parameters (0.6 % of the model) so AdamW launches only over active params.
    const NetworkParamOffsets &actor = policy.layout.networks[(int) Network::actor];
    const NetworkParamOffsets &critic = policy.layout.networks[(int) Network::critic];
    const std::array<std::pair<int64_t, int64_t>, 2> group_ranges = {{{actor.begin, actor.end}, {critic.begin, critic.end}}};
    std::vector<int32_t> all_indices;
    for (int g = 0; g < 2; ++g) {
        std::vector<int32_t> group_indices;
        const int64_t begin = group_ranges[(size_t) g].first, end = group_ranges[(size_t) g].second;
        for (int64_t i = begin; i < end; ++i) {
            if (skip[(size_t) i] == 0) {
                group_indices.push_back((int32_t) (i - begin));
                all_indices.push_back((int32_t) i);
            }
        }
        workspace.adamw_index_count[g] = (int64_t) group_indices.size();
        if (!group_indices.empty()) {
            workspace.adamw_indices[g] = gpu::device_alloc<int32_t>(device, group_indices.size(), "update.adamw_indices");
            gpu::device_upload(device, workspace.adamw_indices[g], group_indices);
        }
    }
    workspace.adamw_index_count_all = (int64_t) all_indices.size();
    if (!all_indices.empty()) {
        workspace.adamw_indices_all = gpu::device_alloc<int32_t>(device, all_indices.size(), "update.adamw_indices_all");
        gpu::device_upload(device, workspace.adamw_indices_all, all_indices);
    }

    gpu::muon_workspace_create(device, workspace.muon, largest_matrix, largest_short_side);
    // Batched concurrent CUDA-graph Muon for the standard separate-grad-clip layout (PpoSettings::separate_grad_clip).
    std::vector<gpu::MuonBatchMatrix> batch_matrices;
    batch_matrices.reserve(workspace.muon_matrices.size());
    for (const HiddenMatrix &matrix : workspace.muon_matrices) {
        const int group = matrix.offset >= critic.begin ? 1 : 0;
        batch_matrices.push_back(gpu::MuonBatchMatrix{
            .params = policy.params + matrix.offset,
            .grads = policy.grads + matrix.offset,
            .momentum_buffer = workspace.first_moment + matrix.offset,
            .grad_sum_squares = workspace.grad_sum_squares + group,
            .rows = matrix.rows,
            .cols = matrix.cols,
        });
    }
    gpu::muon_batch_create(device, workspace.muon_batch, batch_matrices, gpu::NEWTON_SCHULZ_PUFFERLIB);
    workspace.muon_batch_separate_clip = true;
}

const char *optimizer_name(bool muon) { return muon ? "muon" : "adamw"; }

void ppo_accumulate_minibatch(gpu::Device &device, Comm &comm, Policy &policy, UpdateWorkspace &workspace,
                              const RolloutView &rollout, const int32_t *row_index, int64_t row_count,
                              const PpoSettings &settings, float ent_coef, float grad_weight,
                              bool completes_optimizer_step) {
    SPC_CHECK(row_count >= 2, "a minibatch needs at least two transitions for the advantage std, got {}", row_count);
    SPC_CHECK(spc_reduce_partial_count(row_count) <= workspace.partial_scratch_count);
    const cudaStream_t stream = device.stream;
    const int action_count = policy.shape.sizes.action_count;

    // ---- advantage mean and unbiased std over the minibatches of all ranks (rl.py:502-517)
    // Single-pass float64 sum & sum-of-squares, started asynchronously on the comm stream so its NCCL all-reduce
    // overlaps with the first chunk's input preparation and forward pass before spc_ppo_policy_loss reads it.
    gpu::device_stage(device, "advantage statistics");
    const int64_t total_count = row_count * comm.world_size;
    SPC_CUDA(spc_indexed_sum_and_sq(stream, rollout.advantages, row_index, row_count, workspace.partial_scratch,
                                    workspace.advantage_sums));
    const bool overlap_adv_reduce = comm.world_size > 1 && device.stage_profile == nullptr;
    if (overlap_adv_reduce) {
        comm_allreduce_sum_device_f64_start(comm, device, workspace.advantage_sums, 2);
    } else {
        comm_allreduce_sum_device_f64(comm, device, workspace.advantage_sums, 2);
        SPC_CUDA(spc_finish_advantage_stats_from_moments(stream, workspace.advantage_sums, total_count,
                                                         workspace.advantage_stats));
    }
    bool advantage_stats_ready = !overlap_adv_reduce;

    const float mean_scale = 1.0f / (float) row_count;
    // each rank contributes 1 / world_size of the averaged gradient
    const float rank_grad_weight = grad_weight / (float) comm.world_size;
    // A shared network (PolicyDesign::shared_network) computes its backbone once per chunk: one forward pass that
    // leaves the logits and the values, both loss gradients, one backward pass. Two networks run one after the other
    // through the same workspace buffers.
    const bool shared = policy.shape.design.shared_network;
    for (int64_t chunk_begin = 0; chunk_begin < row_count; chunk_begin += workspace.chunk_rows) {
        const int chunk_row_count = (int) std::min<int64_t>(workspace.chunk_rows, row_count - chunk_begin);
        const int32_t *chunk_index = row_index + chunk_begin;

        policy_prepare_chunk(device, policy, workspace.train, rollout.observations, chunk_index, chunk_row_count);
        if (shared) {
            policy_forward_train_shared(device, policy, workspace.train, chunk_row_count);
        } else {
            policy_forward_train(device, policy, Network::actor, workspace.train, chunk_row_count);
        }
        if (!advantage_stats_ready) {
            comm_allreduce_join(comm, device);
            SPC_CUDA(spc_finish_advantage_stats_from_moments(stream, workspace.advantage_sums, total_count,
                                                             workspace.advantage_stats));
            advantage_stats_ready = true;
        }
        SpcPolicyLoss policy_loss{
            .logits = workspace.train.head_out,
            .row_index = chunk_index,
            .actions = rollout.actions,
            .old_logprobs = rollout.logprobs,
            .advantages = rollout.advantages,
            .advantage_stats = workspace.advantage_stats,
            .grad_logits_out = workspace.train.grad_head_out,
            .partial_scratch = workspace.partial_scratch,
            .stat_sums = workspace.loss_stat_sums,
            .row_count = chunk_row_count,
            .action_count = action_count,
            .clip_coef = settings.clip_coef,
            .ent_coef = ent_coef,
            .mean_scale = mean_scale,
            .grad_weight = rank_grad_weight,
        };
        gpu::device_stage(device, "loss");
        SPC_CUDA(spc_ppo_policy_loss(stream, &policy_loss));
        if (!shared) {
            policy_backward(device, policy, Network::actor, workspace.train, chunk_row_count);
            const bool last_chunk = chunk_begin + workspace.chunk_rows >= row_count;
            if (completes_optimizer_step && last_chunk && settings.overlap_gradient_allreduce && comm.world_size > 1) {
                // The actor's gradients are final (its tensors come first in the parameter buffer), and nothing
                // reads or writes them until the optimizer step: their sum over the ranks travels while the critic
                // computes. (A shared network has one backward pass for everything: nothing is final before it.)
                const NetworkParamOffsets &actor = policy.layout.networks[(int) Network::actor];
                SPC_CHECK(actor.begin == 0 && workspace.grads_reduce_started_end == 0);
                comm_allreduce_sum_device_f32_start(comm, device, policy.grads, actor.end);
                workspace.grads_reduce_started_begin = 0;
                workspace.grads_reduce_started_end = actor.end;
            }
            policy_forward_train(device, policy, Network::critic, workspace.train, chunk_row_count);
        }
        SpcValueLoss value_loss{
            .values = shared ? workspace.train.critic_head_out : workspace.train.head_out,
            .row_index = chunk_index,
            .old_values = rollout.values,
            .advantages = rollout.advantages,
            .grad_values_out = shared ? workspace.train.critic_grad_head_out : workspace.train.grad_head_out,
            .partial_scratch = workspace.partial_scratch,
            .stat_sums = workspace.loss_stat_sums + LOSS_STAT_VALUE,
            .row_count = chunk_row_count,
            .vf_coef = settings.vf_coef,
            .vf_clip_coef = settings.vf_clip_coef,
            .mean_scale = mean_scale,
            .grad_weight = rank_grad_weight,
        };
        gpu::device_stage(device, "loss");
        SPC_CUDA(spc_ppo_value_loss(stream, &value_loss));
        if (shared) {
            // The trunk's and the heads' gradients (94 % of the buffer with the default sizes) are final once the
            // backward pass has left the trunk, and the encoders' pass that follows (about two fifths of the
            // backward's time) touches neither: in an optimizer step's last pass their sum over the ranks travels
            // meanwhile, as DistributedDataParallel sends its gradient buckets during backward().
            struct ReduceStart {
                Comm &comm;
                gpu::Device &device;
                Policy &policy;
                UpdateWorkspace &workspace;
            } start{comm, device, policy, workspace};
            GradientsFinal gradients_final{};
            const bool last_chunk = chunk_begin + workspace.chunk_rows >= row_count;
            if (completes_optimizer_step && last_chunk && settings.overlap_gradient_allreduce && comm.world_size > 1) {
                gradients_final.context = &start;
                gradients_final.call = [](void *context, int64_t begin, int64_t end) {
                    ReduceStart &reduce = *static_cast<ReduceStart *>(context);
                    SPC_CHECK(reduce.workspace.grads_reduce_started_end == 0 && begin < end);
                    comm_allreduce_sum_device_f32_start(reduce.comm, reduce.device, reduce.policy.grads + begin,
                                                        end - begin);
                    reduce.workspace.grads_reduce_started_begin = begin;
                    reduce.workspace.grads_reduce_started_end = end;
                };
            }
            policy_backward_shared(device, policy, workspace.train, chunk_row_count, gradients_final);
        } else {
            policy_backward(device, policy, Network::critic, workspace.train, chunk_row_count);
        }
    }
}

void ppo_optimizer_step(gpu::Device &device, Comm &comm, Policy &policy, UpdateWorkspace &workspace,
                        const PpoSettings &settings, double learning_rate) {
    const cudaStream_t stream = device.stream;
    const ParamLayout &layout = policy.layout;
    gpu::device_stage(device, "optimizer step");
    // the gradients whose all-reduce has not been started yet (all of them, or what lies in front of and behind the
    // started range), then wait for all
    const int64_t started_begin = workspace.grads_reduce_started_begin, started_end = workspace.grads_reduce_started_end;
    if (started_begin > 0) comm_allreduce_sum_device_f32_start(comm, device, policy.grads, started_begin);
    if (started_end < layout.total_count) {
        comm_allreduce_sum_device_f32_start(comm, device, policy.grads + started_end, layout.total_count - started_end);
    }
    comm_allreduce_join(comm, device);
    workspace.grads_reduce_started_begin = workspace.grads_reduce_started_end = 0;

    // clip_grad_norm_ over the actor's and the critic's parameters (rl.py:542-549). The parameter buffer holds the
    // actor's tensors first, then the critic's, so each group is one contiguous range. With a shared network the
    // actor's range is the backbone and the actor head and the critic's is the critic head: the groups the reference
    // formed by name when it had the option ("critic" in the parameter's name; pufferl.py at 73ffdcbb).
    struct Range {
        int64_t begin, end;
    };
    const NetworkParamOffsets &actor = layout.networks[(int) Network::actor];
    const NetworkParamOffsets &critic = layout.networks[(int) Network::critic];
    std::array<Range, 2> groups = {Range{actor.begin, actor.end}, Range{critic.begin, critic.end}};
    int group_count = 2;
    if (!settings.separate_grad_clip) {
        groups[0] = Range{0, layout.total_count};
        group_count = 1;
    }

    SPC_CHECK(!settings.muon || workspace.adamw_skip != nullptr,
              "Muon needs an update workspace made for it (update_workspace_create with muon)");
    workspace.optimizer_step_count += 1;
    const double step = (double) workspace.optimizer_step_count;
    const double bias_correction1 = 1.0 - std::pow(settings.adam_beta1, step);
    const double bias_correction2 = 1.0 - std::pow(settings.adam_beta2, step);
    for (int group = 0; group < group_count; ++group) {
        const int64_t begin = groups[group].begin, count = groups[group].end - groups[group].begin;
        SPC_CUDA(spc_sum_squares(stream, policy.grads + begin, count, workspace.partial_scratch,
                                 workspace.grad_sum_squares + group));
        if (settings.muon) {
            // Compact launch over only the ~0.6 % non-Muon parameters instead of scanning the whole skip array.
            const int32_t *indices = group_count == 1 ? workspace.adamw_indices_all : workspace.adamw_indices[group];
            const int64_t index_count =
                group_count == 1 ? workspace.adamw_index_count_all : workspace.adamw_index_count[group];
            SpcAdamWIndexed adamw{
                .params = policy.params + begin,
                .grads = policy.grads + begin,
                .first_moment = workspace.first_moment + begin,
                .second_moment = workspace.second_moment + begin,
                .grad_sum_squares = workspace.grad_sum_squares + group,
                .indices = indices,
                .index_count = index_count,
                .max_grad_norm = settings.max_grad_norm,
                .decay_factor = (float) (1.0 - learning_rate * settings.adam_weight_decay),
                .one_minus_beta1 = (float) (1.0 - settings.adam_beta1),
                .beta2 = (float) settings.adam_beta2,
                .one_minus_beta2 = (float) (1.0 - settings.adam_beta2),
                .step_size = (float) (learning_rate / bias_correction1),
                .bias_correction2_sqrt = (float) std::sqrt(bias_correction2),
                .eps = (float) settings.adam_eps,
            };
            SPC_CUDA(spc_adamw_step_indexed(stream, &adamw));
        } else {
            // PyTorch passes these Python floats to float32 tensor operations: computed in double, used as float32
            SpcAdamW adamw{
                .params = policy.params + begin,
                .grads = policy.grads + begin,
                .first_moment = workspace.first_moment + begin,
                .second_moment = workspace.second_moment + begin,
                .grad_sum_squares = workspace.grad_sum_squares + group,
                .n = count,
                .max_grad_norm = settings.max_grad_norm,
                .decay_factor = (float) (1.0 - learning_rate * settings.adam_weight_decay),
                .one_minus_beta1 = (float) (1.0 - settings.adam_beta1),
                .beta2 = (float) settings.adam_beta2,
                .one_minus_beta2 = (float) (1.0 - settings.adam_beta2),
                .step_size = (float) (learning_rate / bias_correction1),
                .bias_correction2_sqrt = (float) std::sqrt(bias_correction2),
                .eps = (float) settings.adam_eps,
                .skip = nullptr,
            };
            SPC_CUDA(spc_adamw_step(stream, &adamw));
        }
    }
    if (group_count == 1) {
        // one norm for everything: report it for both groups (and let muon_batch read grad_sum_squares + 1 too)
        SPC_CUDA(cudaMemcpyAsync(workspace.grad_sum_squares + 1, workspace.grad_sum_squares, sizeof(double),
                                 cudaMemcpyDeviceToDevice, stream));
    }
    if (settings.muon) {
        // the hidden matrices, each clipped by the norm of the group it belongs to (both norms are final above)
        gpu::device_stage(device, "optimizer step: muon");
        if (workspace.muon_batch.graph_exec != nullptr) {
            gpu::muon_batch_step(device, workspace.muon_batch, settings.max_grad_norm, settings.muon_momentum,
                                 learning_rate, settings.muon_weight_decay, settings.muon_update_rms);
        } else {
            for (const HiddenMatrix &matrix : workspace.muon_matrices) {
                const int group = group_count == 2 && matrix.offset >= groups[1].begin ? 1 : 0;
                SPC_CHECK(matrix.offset >= groups[group].begin &&
                          matrix.offset + (int64_t) matrix.rows * matrix.cols <= groups[group].end);
                gpu::MuonStep muon{
                    .params = policy.params + matrix.offset,
                    .grads = policy.grads + matrix.offset,
                    .momentum_buffer = workspace.first_moment + matrix.offset,
                    .grad_sum_squares = workspace.grad_sum_squares + group,
                    .rows = matrix.rows,
                    .cols = matrix.cols,
                    .max_grad_norm = settings.max_grad_norm,
                    .momentum = settings.muon_momentum,
                    .learning_rate = learning_rate,
                    .weight_decay = settings.muon_weight_decay,
                    .update_rms = settings.muon_update_rms,
                    .schedule = gpu::NEWTON_SCHULZ_PUFFERLIB,
                };
                gpu::muon_step(device, workspace.muon, muon);
            }
        }
        gpu::device_stage(device, "optimizer step");
    }
    policy_refresh_weights(device, policy);
    SPC_CUDA(spc_zero_f32(stream, policy.grads, layout.total_count));
    gpu::device_stage(device, "other");
}

double cosine_annealing_learning_rate(double base_learning_rate, int64_t epoch, int64_t schedule_epochs) {
    if (schedule_epochs <= 0) return base_learning_rate;
    return 0.5 * base_learning_rate * (1.0 + std::cos(std::numbers::pi * (double) epoch / (double) schedule_epochs));
}

}  // namespace spc
