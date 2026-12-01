// The PPO update on the GPU: the gradient of one minibatch (in chunks) and the optimiser step.
// Port of PufferDrive/opengigaflow/rl.py: _ppo_loss, the body of the minibatch loop in _train_ppo_transition,
// _clip_gradients, and the AdamW / CosineAnnealingLR set-up of PPOTrainer.__init__.
//
// Chunks. The reference runs a whole minibatch through the network at once. Here a minibatch is processed in
// chunks of at most UpdateWorkspace::chunk_rows rows; each chunk's gradient is added to policy.grads. The
// advantage normalisation uses the statistics of the whole minibatch, computed before the first chunk, so the
// result equals one large batch up to rounding. This is unrelated to train.max_minibatch_size, which splits an
// optimiser batch into minibatches that each normalise their own advantages (the caller's loop does that).
//
// Ranks. With several ranks every rank processes its own minibatch of the same size; the advantage statistics are
// summed over the ranks, and the gradients are averaged over the ranks before clipping (as DistributedDataParallel
// does). Each rank scales its gradient by 1 / world_size up front, so the all-reduce sum is the average.
#pragma once

#include "comm/comm.hpp"
#include "gpu/muon.hpp"
#include "policy/policy.hpp"

#include <array>
#include <cstdint>

namespace spc {

// Loss and optimiser settings (train.* of the config).
struct PpoSettings {
    float clip_coef = 0.2f;
    float vf_coef = 0.5f;
    float vf_clip_coef = -1.0f;  // negative: no value clipping (train.vf_clip_coef null)
    float max_grad_norm = 0.5f;
    bool separate_grad_clip = true;
    double adam_beta1 = 0.9;
    double adam_beta2 = 0.999;
    double adam_eps = 1e-8;
    double adam_weight_decay = 0.01;
    // true = Muon (gpu/muon.hpp) for the hidden layers' weight matrices (policy_hidden_matrices) at the same learning
    // rate and its own weight decay (muon_weight_decay), AdamW for the rest: what the trainer always runs (since
    // 2026-12-01, when the setting extensions.optimizer went). false = AdamW for every parameter, the reference's
    // update, which the tests compare with PyTorch's outputs (tests/ppo/test_ppo_update.cpp) and spc_bench can time.
    // The workspace must have been made for Muon (update_workspace_create).
    bool muon = false;
    double muon_momentum = 0.98;      // extensions.muon_momentum
    double muon_update_rms = 0.4;     // extensions.muon_update_rms
    double muon_weight_decay = 0.01;  // extensions.muon_weight_decay (train.adam_weight_decay when that is null)
    // Several ranks: start the all-reduce of the gradients that are complete before the last backward pass of an
    // optimizer step has ended, so that it runs while the rest of that pass computes
    // (runtime.overlap_gradient_allreduce): with two networks the actor's while the critic's passes compute, with a
    // shared network the trunk's and the heads' while the encoders' backward pass computes. Off: one all-reduce of
    // all gradients in the optimizer step. The sums are the same; with NCCL their last bits may depend on how the
    // buffer is split into reductions.
    bool overlap_gradient_allreduce = true;
};

// The rollout arrays the update reads, on the device, indexed by transition (time-major, see gpu_api.h).
struct RolloutView {
    const uint16_t *observations = nullptr;  // f16 [transitions][row_float_count]
    const int32_t *actions = nullptr;
    const float *logprobs = nullptr;
    const float *values = nullptr;
    const float *advantages = nullptr;
};

// Indices into UpdateWorkspace::loss_stat_sums.
enum LossStat { LOSS_STAT_POLICY = 0, LOSS_STAT_ENTROPY, LOSS_STAT_APPROX_KL, LOSS_STAT_CLIPFRAC, LOSS_STAT_VALUE, LOSS_STAT_COUNT };

struct UpdateWorkspace {
    TrainWorkspace train;                 // activations of one chunk
    int chunk_rows = 0;                   // rows per forward/backward pass
    float *advantage_stats = nullptr;     // device f32 [2]: mean and std of the current minibatch's advantages
    double *advantage_sums = nullptr;     // device f64 [2]: their sum and sum of squared deviations
    double *loss_stat_sums = nullptr;     // device f64 [LOSS_STAT_COUNT]: sum over minibatches of the minibatch means
    double *grad_sum_squares = nullptr;   // device f64 [2]: squared gradient norm of the actor and of the critic
    double *partial_scratch = nullptr;    // device f64 [partial_scratch_count], scratch of the reductions
    int64_t partial_scratch_count = 0;
    // device f32 [param count]: AdamW's state. With Muon, a Muon matrix's range of first_moment is its momentum buffer
    // and its range of second_moment stays zero.
    float *first_moment = nullptr;
    float *second_moment = nullptr;
    int64_t optimizer_step_count = 0;     // AdamW's t
    // Muon (made with muon true; empty otherwise): the matrices it steps (policy_hidden_matrices), their elements marked
    // in adamw_skip (device u8 [param count]) for the AdamW kernel, compact non-Muon parameter index lists per clipping
    // group (adamw_indices), and the scratch of its steps (serial workspace plus concurrent CUDA-graph batch).
    std::vector<HiddenMatrix> muon_matrices;
    uint8_t *adamw_skip = nullptr;
    int32_t *adamw_indices[2] = {nullptr, nullptr};
    int64_t adamw_index_count[2] = {0, 0};
    int32_t *adamw_indices_all = nullptr;
    int64_t adamw_index_count_all = 0;
    gpu::MuonWorkspace muon;
    gpu::MuonBatchWorkspace muon_batch;
    bool muon_batch_separate_clip = true;
    // The range of policy.grads whose all-reduce over the ranks has been started for the pending optimizer step
    // (comm_allreduce_sum_device_f32_start): empty (begin == end), the actor's parameters (two networks), or the
    // trunk's and the heads' (shared network).
    int64_t grads_reduce_started_begin = 0, grads_reduce_started_end = 0;
};

// largest_reduction_count: the largest element count a reduction over this workspace's scratch will see (the
// minibatch size; callers that reuse the scratch for other reductions pass their own maximum). muon: also the buffers
// of Muon (PpoSettings::muon), a few MB plus a byte per parameter.
void update_workspace_create(gpu::Device &device, UpdateWorkspace &workspace, const Policy &policy, int chunk_rows,
                             int64_t largest_reduction_count, bool muon = false);

// "adamw" or "muon" (PpoSettings::muon): the optimizer as trainer states record it (checkpoint.hpp).
const char *optimizer_name(bool muon);

// Adds the gradient of the PPO loss of one minibatch to policy.grads and the minibatch's loss means to
// workspace.loss_stat_sums. Enqueues everything on the stream; does not wait.
//   row_index     device [row_count]: the minibatch's transition indices
//   ent_coef      entropy coefficient in effect (the caller applies the annealing)
//   grad_weight   weight of this minibatch inside its gradient-accumulation group: rows / group rows (1 if alone)
//   completes_optimizer_step   this is the last minibatch before ppo_optimizer_step: gradients become final during
//                 its last chunk's backward passes, and with several ranks their all-reduce may start there
//                 (PpoSettings::overlap_gradient_allreduce)
void ppo_accumulate_minibatch(gpu::Device &device, Comm &comm, Policy &policy, UpdateWorkspace &workspace,
                              const RolloutView &rollout, const int32_t *row_index, int64_t row_count,
                              const PpoSettings &settings, float ent_coef, float grad_weight,
                              bool completes_optimizer_step = false);

// Averages the gradients over the ranks, clips them (actor and critic separately, or together), applies one AdamW
// step with the given learning rate (with Muon: one Muon step to each hidden matrix, AdamW to the rest), refreshes the
// policy's working weights and zeroes policy.grads.
void ppo_optimizer_step(gpu::Device &device, Comm &comm, Policy &policy, UpdateWorkspace &workspace,
                        const PpoSettings &settings, double learning_rate);

// Learning rate of torch.optim.lr_scheduler.CosineAnnealingLR(T_max = schedule_epochs, eta_min = 0) after
// `epoch` scheduler steps (closed form).
double cosine_annealing_learning_rate(double base_learning_rate, int64_t epoch, int64_t schedule_epochs);

}  // namespace spc
