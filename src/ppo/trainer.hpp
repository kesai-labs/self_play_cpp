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

namespace spc {

// Runs training to completion (total_timesteps, stop_after_epochs or a termination signal). config must have
// passed config_validate. Returns the process exit code.
int trainer_run(const TrainerConfig &config, Comm &comm);

// Ask the running trainer to stop after the current epoch (safe to call from a signal handler).
void trainer_request_stop();

}  // namespace spc
