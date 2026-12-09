// The training loop of one rank: the port of train() and PPOTrainer in PufferDrive/opengigaflow/rl.py.
//
//   set-up    NUMA binding, seeds, env pool, policy (new, loaded or resumed), buffers, tensor-core peak, loggers
//   epoch     rollout_collect (rollout.hpp) -> ppo_update_epoch (ppo_epoch.hpp) -> learning-rate schedule
//             -> metrics (every epoch) -> checkpoint (every train.checkpoint_interval epochs and at the end)
//   end       final checkpoint, copy of the final model
//
// Rank 0 writes the run directory (train.data_dir): config.yaml (reference keys only), config_full.yaml,
// metrics.jsonl, TensorBoard event files when `tb` is set, models/, trainer_state.safetensors, the final model, and
// TRAINING_FINISHED_FILE_NAME once the run has reached its last step.
// Relaunching with the same train.data_dir resumes from trainer_state.safetensors.
#pragma once

#include "comm/comm.hpp"
#include "config/trainer_config.hpp"
#include "policy/policy.hpp"

namespace spc {

// The mark of a finished run in its directory: one line (the epoch, the step, the final model's file), written after
// the final model once the run's step (every collected row) has reached train.total_timesteps, and removed when a
// run starts in that directory. A run that ends earlier (stop_after_epochs, a termination signal) exits 0 as well and has no mark, so the
// mark, not the exit code, tells a finished run from a stopped one: tools/cluster_train.sbatch evaluates a run only
// with it (EVALUATE=1).
inline constexpr const char *TRAINING_FINISHED_FILE_NAME = "training_finished.txt";

// Runs training to completion (total_timesteps, stop_after_epochs or a termination signal). config must have
// passed config_validate. Returns the process exit code.
int trainer_run(const TrainerConfig &config, Comm &comm);

// Ask the running trainer to stop after the current epoch (safe to call from a signal handler).
void trainer_request_stop();

// The measured tensor-core peaks in FLOP/s (gpu/tensor_core_peak.hpp): bf16, the denominator of every product the
// reference has, FP8, the denominator of the products a run computes in FP8 (0 when it computes none), and FP4, that
// of the products of an NVFP4 trunk (0 without one).
struct TensorCorePeaks {
    double bf16 = 0.0;
    double fp8 = 0.0;
    double fp4 = 0.0;
};

// One rank's share of the MFU metrics of a log window (rl.py flop_window): the model's matmul FLOPs and the FLOPs
// its GPU does at the measured tensor-core peak rate in the same time, for the whole window, the rollouts and the
// updates. The logged percentages pool the ranks: 100 * sum of model / sum of peak (rl.py
// pooled_flop_utilization_percent), so a rank that spends longer weighs more. All zero without a measured bf16 peak
// or without new agent steps.
// FP8 products (PolicyFlops::forward_fp8, forward_and_backward_fp8) count against the FP8 peak: in the time the bf16
// peak gives, an FP8 FLOP weighs peaks.bf16 / peaks.fp8 FLOPs, so model / peak stays one ratio, the MFU of the
// precision mix. A run with FP8 products must have measured the FP8 peak (checked). FP4 products
// (PolicyFlops::forward_fp4, forward_and_backward_fp4) count against the FP4 peak in the same way.
struct FlopWindow {
    double model = 0.0, peak = 0.0;                  // MFU
    double rollout_model = 0.0, rollout_peak = 0.0;  // MFU_rollout
    double train_model = 0.0, train_peak = 0.0;      // MFU_train
};
FlopWindow trainer_flop_window(int64_t window_agent_steps, int64_t window_trained_transitions, const PolicyFlops &flops,
                               const TensorCorePeaks &peaks, double window_seconds, double rollout_seconds,
                               double update_seconds);

// Workers per env batch: vec.batch_size, or the trainer's choice for "auto" (the rules and their measurements are
// at choose_workers_per_batch and trainer_workers_per_batch in trainer.cpp).
//   runtime.collection collectors (the default): about 16,384 agents per batch, at least two batches.
//   driver: a quarter of the workers when such a batch has at least 16,384 agents, or when the
//   workers are pinned and have fewer cores than half of the workers; else half, as in the reference.
// worker_core_count: physical cores the rank's workers can use; only read when pin_workers is set.
int trainer_workers_per_batch(const TrainerConfig &config, bool pin_workers, int worker_core_count);

// Log-replay workers per env batch, beside its workers_per_batch self-play workers: 0 without extensions.log_replay,
// else round(extensions.log_replay_ratio * workers_per_batch), at least 1 (4 beside 16 at the default ratio 0.25).
// A replay worker has as many rows as a self-play worker, so that is also the ratio of replay to self-play steps.
int trainer_replay_workers_per_batch(const TrainerConfig &config, int workers_per_batch);

}  // namespace spc
