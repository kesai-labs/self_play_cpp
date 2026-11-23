// The training loop of one rank: the port of train() and PPOTrainer in PufferDrive/opengigaflow/rl.py.
//
//   set-up    NUMA binding, seeds, env pool, policy (new, loaded or resumed), buffers, tensor-core peak, loggers
//   epoch     rollout_collect (rollout.hpp) -> ppo_update_epoch (ppo_epoch.hpp) -> learning-rate schedule
//             -> metrics (every epoch) -> checkpoint (every train.checkpoint_interval epochs and at the end)
//   end       final checkpoint, copy of the final model
//
// Rank 0 writes the run directory (train.data_dir): config.yaml (reference keys only), config_full.yaml,
// metrics.jsonl, TensorBoard event files when `tb` is set, models/, trainer_state.safetensors, the final model.
// Relaunching with the same train.data_dir resumes from trainer_state.safetensors.
#pragma once

#include "comm/comm.hpp"
#include "config/trainer_config.hpp"
#include "policy/policy.hpp"

namespace spc {

// Runs training to completion (total_timesteps, stop_after_epochs or a termination signal). config must have
// passed config_validate. Returns the process exit code.
int trainer_run(const TrainerConfig &config, Comm &comm);

// Ask the running trainer to stop after the current epoch (safe to call from a signal handler).
void trainer_request_stop();

// One rank's share of the MFU metrics of a log window (rl.py flop_window): the model's matmul FLOPs and the FLOPs
// its GPU does at the measured tensor-core peak rate in the same time, for the whole window, the rollouts and the
// updates. The logged percentages pool the ranks: 100 * sum of model / sum of peak (rl.py
// pooled_flop_utilization_percent), so a rank that spends longer weighs more. All zero without a measured peak or
// without new agent steps.
struct FlopWindow {
    double model = 0.0, peak = 0.0;                  // MFU
    double rollout_model = 0.0, rollout_peak = 0.0;  // MFU_rollout
    double train_model = 0.0, train_peak = 0.0;      // MFU_train
};
FlopWindow trainer_flop_window(int64_t window_agent_steps, int64_t window_trained_transitions, const PolicyFlops &flops,
                               double peak_flops_per_second, double window_seconds, double rollout_seconds,
                               double update_seconds);

// Workers per env batch: vec.batch_size, or the trainer's choice for "auto" (the rules and their measurements are
// at choose_workers_per_batch and trainer_workers_per_batch in trainer.cpp).
//   runtime.collection collectors (the default): about 16,384 agents per batch, at least two batches.
//   driver: a quarter of the workers when such a batch has at least 16,384 agents, or when the
//   workers are pinned and have fewer cores than half of the workers; else half, as in the reference.
// worker_core_count: physical cores the rank's workers can use; only read when pin_workers is set.
int trainer_workers_per_batch(const TrainerConfig &config, bool pin_workers, int worker_core_count);

}  // namespace spc
