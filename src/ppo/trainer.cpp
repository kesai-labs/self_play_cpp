#include "ppo/trainer.hpp"

#include "ppo/numa_binding.hpp"
#include "ppo/policy_config.hpp"

#include "env/cpu_topology.hpp"
#include "env/env_pool.hpp"
#include "env/seed_chain.hpp"
#include "env/simulator_peak.hpp"
#include "gpu/tensor_core_peak.hpp"
#include "io/file_util.hpp"
#include "io/jsonl_writer.hpp"
#include "io/tensorboard_writer.hpp"
#include "policy/policy_init.hpp"
#include "ppo/checkpoint.hpp"
#include "ppo/ppo_epoch.hpp"
#include "ppo/rollout.hpp"
#include "wandb/follower.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <print>
#include <unistd.h>

namespace spc {

namespace {

std::atomic<bool> stop_requested{false};

using Clock = std::chrono::steady_clock;

double seconds_between(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double>(end - start).count();
}

// ---- metrics

struct Metric {
    std::string name;
    double value;
};

// The loss keys in the order the reference fills its losses dict; `present` mirrors keys the reference only sets
// in some configurations.
struct LossEntry {
    const char *name;
    double value;
    bool present;
};

std::vector<LossEntry> loss_entries(const EpochLosses &losses, bool separate_grad_clip) {
    std::vector<LossEntry> entries = {
        {"masked_fraction", losses.masked_fraction, true},
        {"ema_max", losses.ema_max, losses.has_ema_max},
        {"filter_threshold", losses.filter_threshold, losses.has_filter},
        {"kept_fraction", losses.kept_fraction, losses.has_filter},
        {"filtered_fraction", losses.filtered_fraction, losses.has_filter},
        {"policy_loss", losses.policy_loss, true},
        {"value_loss", losses.value_loss, true},
        {"entropy", losses.entropy, true},
        {"approx_kl", losses.approx_kl, true},
        {"clipfrac", losses.clipfrac, true},
    };
    if (separate_grad_clip) {
        entries.push_back({"actor_grad_norm", losses.actor_grad_norm, losses.has_grad_norm});
        entries.push_back({"critic_grad_norm", losses.critic_grad_norm, losses.has_grad_norm});
    } else {
        entries.push_back({"grad_norm", losses.actor_grad_norm, losses.has_grad_norm});
    }
    entries.push_back({"explained_variance", losses.explained_variance, true});
    // not the reference's: CaRL's mean return (EpochLosses::discounted_returns)
    entries.push_back({"discounted_returns", losses.discounted_returns, true});
    // not the reference's: the critic's mean prediction (EpochLosses::value_mean)
    entries.push_back({"value_mean", losses.value_mean, true});
    return entries;
}

// What one rank contributes to a log line, as plain doubles so the ranks can add them up in one reduction
// (rl.py mean_and_log: environment sums are added, losses averaged over the ranks that have a finite value, SPS and
// the FLOP windows summed).
constexpr int MAX_LOSS_ENTRIES = 16;
struct RankLogPayload {
    double sps = 0.0;                 // rows per second of the window, the replay workers' included
    double agent_steps = 0.0;         // rows collected so far, the replay workers' included: the line's step
    double replay_agent_steps = 0.0;  // the replay workers' rows among them (0 without extensions.log_replay)
    double flops[6] = {};  // MFU: model, peak; MFU_rollout: model, peak; MFU_train: model, peak
    double loss_sum[MAX_LOSS_ENTRIES] = {};
    double loss_count[MAX_LOSS_ENTRIES] = {};
    double env_value_sum[SIM_LOG_KEY_CAPACITY] = {};
    double env_weight_sum[SIM_LOG_KEY_CAPACITY] = {};
    double env_present[SIM_LOG_KEY_CAPACITY] = {};
    // rollout, update, env wait, rollout gpu seconds; resident host memory in bytes; env batch steps received
    // ahead, env batch steps that could be; CPU seconds used during rollouts, CPU seconds available during them;
    // the rollouts' agent steps per second as a share of the rank's simulator peak, 1 when that peak was measured
    double profile[11] = {};
    // extensions.log_replay (zeros without it): replay rows per second; replay rows collected, with mask 1, kept by
    // the filter; all rows with mask 1, kept by the filter; the replay workers' episodes begun, steps simulated,
    // replayed agents in those steps' frames, episodes ended as not at fault, lean steps among the simulated ones,
    // episodes ended at the ego's route's end
    double replay[11] = {};
    double replay_env_value_sum[SIM_LOG_KEY_CAPACITY] = {};
    double replay_env_weight_sum[SIM_LOG_KEY_CAPACITY] = {};
    double replay_env_present[SIM_LOG_KEY_CAPACITY] = {};
};

// Resident set size of this process in bytes (0 when /proc is not readable).
double resident_host_bytes() {
    std::ifstream statm("/proc/self/statm");
    int64_t total_pages = 0, resident_pages = 0;
    if (!(statm >> total_pages >> resident_pages)) return 0.0;
    return (double) resident_pages * (double) sysconf(_SC_PAGESIZE);
}

std::string abbreviate(double value) {
    if (value < 1e3) return std::format("{:.0f}", value);
    if (value < 1e6) return std::format("{:.1f}K", value / 1e3);
    if (value < 1e9) return std::format("{:.1f}M", value / 1e6);
    if (value < 1e12) return std::format("{:.1f}B", value / 1e9);
    return std::format("{:.2f}T", value / 1e12);
}

// ---- the trainer

struct Trainer {
    const TrainerConfig *config = nullptr;
    Comm *comm = nullptr;
    ResolvedSizes sizes{};
    gpu::Device device;
    EnvPool *pool = nullptr;
    Policy policy;
    InferenceWorkspace inference;
    RolloutBuffer rollout;
    RolloutCollectors collectors;      // runtime.collection collectors: one per env batch, else empty
    int usable_cpu_count = 1;          // hardware threads this rank's process may run on (after the NUMA binding)
    // the simulator's ceiling on this rank's CPUs in agent steps per second; 0 = not measured
    double simulator_peak_agent_steps_per_second = 0.0;
    UpdateWorkspace update;
    EpochSelection selection;

    double *param_checksum = nullptr;  // device f64 [1], scratch of check_ranks_in_sync
    uint64_t sampling_seed = 0;        // the rank's torch seed in the reference
    TrainerCounters counters;          // epoch, global_step, replay_step, ... (optimizer_step_count lives in `update`)
    TensorCorePeaks peaks;  // 0 unless runtime.measure_tensor_core_peak
    PolicyFlops flops;

    // the window since the last log line
    int64_t last_log_step = 0;  // counters.global_step then: self-play steps, as window_replay_rows are the others
    Clock::time_point last_log_time;
    double window_rollout_seconds = 0.0, window_update_seconds = 0.0;
    // this rank's rollouts after the first of this process, for its line at the end of the run
    double later_rollout_seconds = 0.0;
    int64_t later_rollout_count = 0;
    bool first_rollout_done = false;
    int64_t window_trained_transitions = 0;
    RolloutTimings window_rollout_timings;
    EnvMetricSums window_env_sums;
    double last_score = -std::numeric_limits<double>::infinity();
    // extensions.log_replay, in the same window (zeros without it): the replay workers' rows that were collected,
    // the rows with mask 1 and those the filter kept, over all rows and over the replay workers' alone, and the
    // replay workers' env logs and counts
    int64_t window_replay_rows = 0;
    int64_t window_valid_rows = 0, window_kept_rows = 0;
    int64_t window_replay_valid_rows = 0, window_replay_kept_rows = 0;
    EnvMetricSums window_replay_env_sums;
    SimTapeStats window_replay_stats{};

    // rank 0 only
    std::optional<JsonlWriter> jsonl;
    std::optional<TensorboardWriter> tensorboard;
    std::optional<WandbFollower> wandb_follower;  // the process that uploads metrics.jsonl when `wandb` is set
    Clock::time_point start_time;
};

// How long the end of a run waits for the wandb upload to send its last lines. What is not sent by then is sent by
// `spc_wandb upload <run folder>` at any later time.
constexpr double wandb_finish_timeout_seconds = 90.0;

[[noreturn]] void fail(Trainer &trainer, const std::string &message) { comm_abort(*trainer.comm, message); }

template <class Value>
Value expect(Trainer &trainer, std::expected<Value, std::string> result, std::string_view what) {
    if (!result) fail(trainer, std::format("{}: {}", what, result.error()));
    return std::move(*result);
}

void expect(Trainer &trainer, std::expected<void, std::string> result, std::string_view what) {
    if (!result) fail(trainer, std::format("{}: {}", what, result.error()));
}


// Workers per env batch (vec.batch_size) when the config says "auto". The reference steps half of the workers
// while the GPU serves the other half. This trainer prefers a quarter:
//   - With four batches the next batch has usually finished while the GPU still works on the current one, so its
//     observations (27 MB per 16 workers) travel to the GPU during that forward pass instead of after it
//     (rollout_collect). With two batches the other half finishes too late for that.
//   - A batch is as slow as its slowest worker, and each batch has three GPU slots of time for its step instead of
//     one, which matters when workers share cores.
// Measured on 2 x RTX PRO 6000 with 64 workers and 64 CPUs per rank: rollout 0.97 s per epoch with two batches,
// 0.82 s with four. A quarter is only taken while a batch still fills the GPU: below about 16,000 rows the
// encoder kernels of both networks no longer fill their waves of blocks and the forward pass costs more per row
// (16 workers on the 5090 dev PC stay at two batches of 8,192 rows). Fewer cores than half of the workers also
// selects a quarter, whatever the batch size. The batch size does not change what is computed: sampling is keyed
// by agent and step, not by batch. It can change the last bits of a logit (cuBLAS chooses its kernels by batch
// shape), and a last bit can flip a sampled action, so two batch sizes give two samples of the same training
// process, like two seeds. With the production shape the choice does not depend on the machine.
constexpr int MIN_ROWS_OF_A_QUARTER_BATCH = 16384;
constexpr int64_t COLLECTOR_BATCH_ROWS = 16384;  // with runtime.collection collectors, see trainer_workers_per_batch

int choose_workers_per_batch(const TrainerConfig &config, bool pin_workers) {
    int worker_core_count = 0;
    if (pin_workers) {
        const size_t core_count = read_cpu_cores(current_thread_affinity()).size();
        worker_core_count = (int) core_count - (config.runtime.reserve_driver_core && core_count > 1 ? 1 : 0);
    }
    return trainer_workers_per_batch(config, pin_workers, worker_core_count);
}

// Rows per forward/backward chunk of the update. One chunk per minibatch is the fastest (RTX PRO 6000, 393,216-row
// minibatch: one chunk runs 9 % faster than six, because per-call costs such as the per-block partial sums and
// partly filled waves of blocks are paid once), so a minibatch is split only when it does not fit into the free
// device memory, and then into the fewest equal chunks that fit.
// The free memory is read after everything else of the trainer is allocated and after policy_prime_training, so
// what is still to come is the update's workspace and what the reserve below is for. Measured on an RTX PRO 6000
// (94.97 GiB) with the production network and native FP8 (2026-11-25, AGENTS.md section 6.8): 50.7 kB per row; a
// rank holds 52.5 GiB with chunks of 393,216 rows and 83.5 GiB with 1,048,576, of which 7.0 GiB are not in its
// allocation table (the collectors' buffers 2.1, the driver's memory for the FP8 weight gradient 4.0, CUDA's context
// and libraries 0.9); 1,179,648 rows in one chunk run (89.7 GiB).
int choose_chunk_rows(const Trainer &trainer) {
    const RuntimeConfig &runtime = trainer.config->runtime;
    const int64_t minibatch = trainer.sizes.minibatch_size;
    if (!runtime.update_chunk_rows.is_auto) return (int) std::min<int64_t>(runtime.update_chunk_rows.value, minibatch);
    size_t free_bytes = 0, total_bytes = 0;
    SPC_CUDA(cudaMemGetInfo(&free_bytes, &total_bytes));
    const int64_t transitions = trainer.sizes.rollout_transitions;
    // kept free: cuBLAS workspaces, Thrust's sort buffers (about 24 bytes per transition), the fixed-size parts of
    // the update workspace (weight gradient scratch, encoder partial sums), the selection buffers, and what the
    // first rollout and the first update still make CUDA take (kernel code, the collectors' plans: 0.4 GiB measured)
    const int64_t reserve = (int64_t) 3 << 30;
    const int64_t fixed = transitions * (24 + 20);
    const int64_t budget = (int64_t) free_bytes - reserve - fixed;
    const int64_t per_row = train_workspace_bytes_per_row(trainer.policy.shape, trainer.policy.fp8);
    const int64_t affordable_rows = budget / per_row;
    SPC_CHECK(affordable_rows >= std::min<int64_t>(minibatch, 1024),
              "not enough GPU memory for the update: {:.2f} GiB free, {} bytes per row; lower vec.num_envs or "
              "train.bptt_horizon, or set runtime.update_chunk_rows",
              (double) free_bytes / (1 << 30), per_row);
    if (affordable_rows >= minibatch) return (int) minibatch;
    const int64_t chunk_count = (minibatch + affordable_rows - 1) / affordable_rows;
    int64_t rows = (minibatch + chunk_count - 1) / chunk_count;
    // whole blocks of the fused kernels where the memory allows it
    const int64_t rounded_rows = (rows + 1023) / 1024 * 1024;
    if (rounded_rows <= affordable_rows) rows = rounded_rows;
    return (int) rows;
}

// Every rank applies the same averaged gradient to the same parameters, so the parameters of all ranks must stay
// equal bit for bit. This compares a checksum (the float64 sum of squares, taken in a fixed order) across the ranks
// and ends the run when they differ: ranks that drift apart train different policies while every log line still
// looks healthy. One reduction over the parameters and two tiny host reductions per call.
// SPC_TEST_DESYNC_EPOCH=<n> (tests only) makes rank 1 change one parameter before the check of epoch n.
void check_ranks_in_sync(Trainer &trainer) {
    Comm &comm = *trainer.comm;
    if (comm.world_size == 1) return;
    const gpu::Device &device = trainer.device;
    const char *desync_epoch = std::getenv("SPC_TEST_DESYNC_EPOCH");
    if (desync_epoch != nullptr && comm.rank == 1 && trainer.counters.epoch == std::atoll(desync_epoch)) {
        std::vector<float> first_value = gpu::device_download(device, trainer.policy.params, 1);
        first_value[0] += 1.0f;
        gpu::device_upload(device, trainer.policy.params, first_value);
    }
    SPC_CUDA(spc_sum_squares(device.stream, trainer.policy.params, trainer.policy.layout.total_count,
                             trainer.update.partial_scratch, trainer.param_checksum));
    const double checksum = gpu::device_download(device, trainer.param_checksum, 1)[0];
    int64_t checksum_bits = 0;
    std::memcpy(&checksum_bits, &checksum, sizeof checksum_bits);
    // a sum of squares is not negative, so its bit pattern orders like the value
    const int64_t lowest = comm_allreduce_min_i64(comm, checksum_bits);
    const int64_t highest = -comm_allreduce_min_i64(comm, -checksum_bits);
    if (lowest != highest) {
        fail(trainer, std::format("the ranks' parameters differ after epoch {}: rank {} has the checksum {:.17g}, "
                                  "the lowest and highest bit patterns over all ranks are {:#x} and {:#x}",
                                  trainer.counters.epoch, comm.rank, checksum, lowest, highest));
    }
}

void save_checkpoint(Trainer &trainer) {
    if (!comm_is_root(*trainer.comm)) return;
    const TrainerConfig &config = *trainer.config;
    const std::string &data_dir = config.train.data_dir;
    const int64_t count = trainer.policy.layout.total_count;
    TrainerStateTensors tensors{
        .params = gpu::device_download(trainer.device, trainer.policy.params, count),
        .first_moment = gpu::device_download(trainer.device, trainer.update.first_moment, count),
        .second_moment = gpu::device_download(trainer.device, trainer.update.second_moment, count),
    };
    std::string model_path = expect(
        trainer, checkpoint_save_model(data_dir, trainer.policy.layout, tensors.params, trainer.counters.epoch),
        "saving the model");

    bool new_best = trainer.last_score > trainer.counters.best_score;
    if (new_best) trainer.counters.best_score = trainer.last_score;
    trainer.counters.optimizer_step_count = trainer.update.optimizer_step_count;
    expect(trainer,
           checkpoint_save_trainer_state(data_dir, trainer.policy.layout, tensors, trainer.counters, config.run_name,
                                         optimizer_name(true)),
           "saving the trainer state");
    if (new_best) {
        namespace fs = std::filesystem;
        std::string best_dir = data_dir + "/best_models";
        expect(trainer, create_directories(best_dir), "creating best_models");
        std::string best_path = std::format("{}/best_model_{:06d}.safetensors", best_dir, trainer.counters.epoch);
        expect(trainer, checkpoint_copy_file(model_path, best_path), "copying the best model");
        std::error_code error;
        for (const fs::directory_entry &entry : fs::directory_iterator(best_dir, error)) {
            if (entry.path() != fs::path(best_path)) fs::remove(entry.path(), error);
        }
        std::println("New best model saved at epoch {} with score {:.4f}", trainer.counters.epoch,
                     trainer.counters.best_score);
    }
}

// The replay rows behind a trainer state that does not record them (LoadedTrainerState::replay_step_recorded: written
// before 2026-12-09): what the present settings collect beside the state's self-play steps, which is the count of a
// run that trained with these settings from its start, and what log_replay/agent_steps showed of such a state before.
// The budget counts them: such a run of 300 B self-play steps stands at 375 B.
int64_t replay_step_of_an_older_state(const ResolvedSizes &sizes, int64_t global_step) {
    return global_step / sizes.total_agents * sizes.replay_agents +
           global_step % sizes.total_agents * sizes.replay_agents / sizes.total_agents;
}

// Loads parameters and counters as train() does: an explicit or found trainer state resumes the run; a model path
// starts from its weights (and from the optimiser state next to it, when there is one); otherwise a new policy.
void initialise_parameters(Trainer &trainer, int64_t train_seed) {
    const TrainerConfig &config = *trainer.config;
    const ParamLayout &layout = trainer.policy.layout;
    namespace fs = std::filesystem;
    std::optional<std::string> resume_path = config.train.resume_state_path;
    if (!resume_path && !config.load_model_path) {
        std::string run_state_path = config.train.data_dir + "/" + TRAINER_STATE_FILE_NAME;
        if (fs::exists(run_state_path)) {
            if (comm_is_root(*trainer.comm)) {
                std::println("Run '{}' already exists in {}; resuming it.", config.run_name, config.train.data_dir);
            }
            resume_path = run_state_path;
        }
    }

    const std::string optimizer = optimizer_name(true);  // Muon, the trainer's only optimizer (since 2026-12-01)
    auto restore_optimizer = [&](const LoadedTrainerState &state) {
        gpu::device_upload(trainer.device, trainer.update.first_moment, state.tensors.first_moment);
        gpu::device_upload(trainer.device, trainer.update.second_moment, state.tensors.second_moment);
        trainer.update.optimizer_step_count = state.counters.optimizer_step_count;
    };
    if (resume_path) {
        LoadedTrainerState state =
            expect(trainer, checkpoint_load_trainer_state(*resume_path, layout, optimizer), "loading the trainer state");
        policy_upload_params(trainer.device, trainer.policy, state.tensors.params);
        restore_optimizer(state);
        trainer.counters = state.counters;
        if (!state.replay_step_recorded) {
            trainer.counters.replay_step = replay_step_of_an_older_state(trainer.sizes, trainer.counters.global_step);
        }
        if (comm_is_root(*trainer.comm)) {
            std::println("Resumed training from {}: epoch={}, step={} ({} self-play steps, {} replay rows)",
                         *resume_path, trainer.counters.epoch, trainer_collected_steps(trainer.counters),
                         trainer.counters.global_step, trainer.counters.replay_step);
        }
        return;
    }
    if (config.load_model_path) {
        std::vector<float> params =
            expect(trainer, checkpoint_load_model(*config.load_model_path, layout), "loading the model");
        policy_upload_params(trainer.device, trainer.policy, params);
        std::string state_path = checkpoint_run_dir_of_model(*config.load_model_path) + "/" + TRAINER_STATE_FILE_NAME;
        if (fs::exists(state_path)) {
            // optimiser moments and counters continue; the learning rate restarts from train.learning_rate at the
            // loaded epoch of the cosine schedule (rl.py:1386-1403)
            LoadedTrainerState state =
                expect(trainer, checkpoint_load_trainer_state(state_path, layout, optimizer), "loading the optimiser state");
            restore_optimizer(state);
            trainer.counters.global_step = state.counters.global_step;
            trainer.counters.replay_step =
                state.replay_step_recorded ? state.counters.replay_step
                                           : replay_step_of_an_older_state(trainer.sizes, state.counters.global_step);
            trainer.counters.epoch = state.counters.epoch;
            trainer.counters.ema_max = state.counters.ema_max;
            trainer.counters.permutation_counter = state.counters.permutation_counter;
            if (comm_is_root(*trainer.comm)) std::println("Resuming optimizer/step state from {}", state_path);
        } else if (comm_is_root(*trainer.comm)) {
            std::println("No {} next to {}; starting optimizer fresh.", TRAINER_STATE_FILE_NAME, *config.load_model_path);
        }
        return;
    }
    // A new policy. DistributedDataParallel copies rank 0's initial weights to every rank; here every rank computes
    // them from rank 0's seed instead.
    uint64_t init_seed = (uint64_t) (train_seed * trainer.comm->world_size);
    policy_upload_params(trainer.device, trainer.policy, policy_init_params(layout, init_seed));
}

void log_window(Trainer &trainer, const EpochLosses &losses, double learning_rate) {
    const TrainerConfig &config = *trainer.config;
    Comm &comm = *trainer.comm;
    const Clock::time_point now = Clock::now();
    const double window_seconds = seconds_between(trainer.last_log_time, now);
    // A step is a collected row, whichever worker it came from: the line's step and SPS count the replay workers'
    // rows with self-play's, as train.total_timesteps does (user, 2026-12-09). window_steps are self-play's alone.
    const int64_t window_steps = trainer.counters.global_step - trainer.last_log_step;
    const int64_t window_rows = window_steps + trainer.window_replay_rows;

    RankLogPayload payload;
    payload.sps = window_rows > 0 && window_seconds > 0.0 ? (double) window_rows / window_seconds : 0.0;
    payload.agent_steps = (double) trainer_collected_steps(trainer.counters);
    payload.replay_agent_steps = (double) trainer.counters.replay_step;
    const PolicyFlops window_flops =
        trainer.window_rollout_timings.slot_stats.row_count > 0
            ? policy_matmul_flops_per_transition(trainer.policy.shape, trainer.policy.fp8,
                                                 &trainer.window_rollout_timings.slot_stats)
            : trainer.flops;
    // the rollouts' forward passes ran on every row, the replay workers' included (0 without log replay)
    const FlopWindow flop_window =
        trainer_flop_window(window_rows, trainer.window_trained_transitions, window_flops,
                            trainer.peaks, window_seconds, trainer.window_rollout_seconds,
                            trainer.window_update_seconds);
    payload.flops[0] = flop_window.model;
    payload.flops[1] = flop_window.peak;
    payload.flops[2] = flop_window.rollout_model;
    payload.flops[3] = flop_window.rollout_peak;
    payload.flops[4] = flop_window.train_model;
    payload.flops[5] = flop_window.train_peak;
    std::vector<LossEntry> entries = loss_entries(losses, config.train.separate_grad_clip);
    SPC_CHECK(entries.size() <= MAX_LOSS_ENTRIES);
    for (size_t entry_idx = 0; entry_idx < entries.size(); ++entry_idx) {
        // a NaN is skipped so one degenerate rank cannot poison the mean
        if (!entries[entry_idx].present || std::isnan(entries[entry_idx].value)) continue;
        payload.loss_sum[entry_idx] = entries[entry_idx].value;
        payload.loss_count[entry_idx] = 1.0;
    }
    env_pool_drain_metrics(trainer.pool, &trainer.window_env_sums);
    for (int key = 0; key < SIM_LOG_KEY_CAPACITY; ++key) {
        payload.env_value_sum[key] = trainer.window_env_sums.value_sum[key];
        payload.env_weight_sum[key] = trainer.window_env_sums.weight_sum[key];
        payload.env_present[key] = trainer.window_env_sums.present[key] ? 1.0 : 0.0;
    }
    payload.profile[0] = trainer.window_rollout_seconds;
    payload.profile[1] = trainer.window_update_seconds;
    payload.profile[2] = trainer.window_rollout_timings.env_wait;
    payload.profile[3] = trainer.window_rollout_timings.gpu;
    // Every rank maps all of the log-replay store, whose pages are the file's page cache that the ranks share, so
    // each rank's resident size holds it: counted once, by the root.
    const double store_bytes = (double) env_pool_replay_store_bytes(trainer.pool);
    payload.profile[4] = resident_host_bytes() - store_bytes + (comm_is_root(*trainer.comm) ? store_bytes : 0.0);
    payload.profile[5] = (double) trainer.window_rollout_timings.batch_steps_received_ahead;
    payload.profile[6] = (double) trainer.window_rollout_timings.batch_steps_after_the_first;
    payload.profile[7] = trainer.window_rollout_timings.cpu;
    payload.profile[8] = trainer.window_rollout_seconds * (double) trainer.usable_cpu_count;
    if (trainer.simulator_peak_agent_steps_per_second > 0.0 && trainer.window_rollout_seconds > 0.0) {
        // self-play steps against the self-play simulator's peak: with log replay the CPUs also step the replay
        // workers, which this share does not count
        payload.profile[9] = (double) window_steps / trainer.window_rollout_seconds /
                             trainer.simulator_peak_agent_steps_per_second;
        payload.profile[10] = 1.0;
    }
    const bool log_replay = trainer.sizes.replay_agents > 0;
    if (log_replay) {
        env_pool_drain_replay(trainer.pool, &trainer.window_replay_env_sums, &trainer.window_replay_stats);
        payload.replay[0] = window_seconds > 0.0 ? (double) trainer.window_replay_rows / window_seconds : 0.0;
        payload.replay[1] = (double) trainer.window_replay_rows;
        payload.replay[2] = (double) trainer.window_replay_valid_rows;
        payload.replay[3] = (double) trainer.window_replay_kept_rows;
        payload.replay[4] = (double) trainer.window_valid_rows;
        payload.replay[5] = (double) trainer.window_kept_rows;
        payload.replay[6] = (double) trainer.window_replay_stats.episodes;
        payload.replay[7] = (double) trainer.window_replay_stats.steps;
        payload.replay[8] = (double) trainer.window_replay_stats.partner_steps;
        payload.replay[9] = (double) trainer.window_replay_stats.lean_steps;
        payload.replay[10] = (double) trainer.window_replay_stats.route_ends;
        for (int key = 0; key < SIM_LOG_KEY_CAPACITY; ++key) {
            payload.replay_env_value_sum[key] = trainer.window_replay_env_sums.value_sum[key];
            payload.replay_env_weight_sum[key] = trainer.window_replay_env_sums.weight_sum[key];
            payload.replay_env_present[key] = trainer.window_replay_env_sums.present[key] ? 1.0 : 0.0;
        }
    }
    static_assert(sizeof(RankLogPayload) % sizeof(double) == 0);
    comm_allreduce_sum_f64(comm, reinterpret_cast<double *>(&payload), (int) (sizeof(RankLogPayload) / sizeof(double)));
    // The slowest rank's rollout sets the pace of all ranks (the others wait for it at the first all-reduce of the
    // update), so it is logged next to the mean. Maximum = -min(-x), in microseconds. Also which rank that was (the
    // lowest index among equals) and the fastest rank's time: whether one rank is always the slowest or the ranks
    // take turns decides what could shorten the wait (PLAN.md, 2026-11-25 02:25: 0.15 s of a 4.06 s epoch with 8 ranks).
    const int64_t own_rollout_microseconds = (int64_t) std::llround(1e6 * trainer.window_rollout_seconds);
    const int64_t slowest_rollout_microseconds = -comm_allreduce_min_i64(comm, -own_rollout_microseconds);
    const double slowest_rollout_seconds = 1e-6 * (double) slowest_rollout_microseconds;
    const double fastest_rollout_seconds = 1e-6 * (double) comm_allreduce_min_i64(comm, own_rollout_microseconds);
    const int64_t slowest_rollout_rank = comm_allreduce_min_i64(
        comm, own_rollout_microseconds == slowest_rollout_microseconds ? (int64_t) comm.rank : (int64_t) comm.world_size);

    // start the next window on every rank
    trainer.last_log_time = now;
    trainer.last_log_step = trainer.counters.global_step;
    trainer.window_rollout_seconds = trainer.window_update_seconds = 0.0;
    trainer.window_trained_transitions = 0;
    trainer.window_rollout_timings = RolloutTimings{};
    env_metric_sums_clear(trainer.window_env_sums);
    trainer.window_replay_rows = 0;
    trainer.window_valid_rows = trainer.window_kept_rows = 0;
    trainer.window_replay_valid_rows = trainer.window_replay_kept_rows = 0;
    env_metric_sums_clear(trainer.window_replay_env_sums);
    trainer.window_replay_stats = SimTapeStats{};

    EnvMetricSums merged;
    for (int key = 0; key < SIM_LOG_KEY_CAPACITY; ++key) {
        merged.value_sum[key] = payload.env_value_sum[key];
        merged.weight_sum[key] = payload.env_weight_sum[key];
        merged.present[key] = payload.env_present[key] > 0.0;
    }
    std::vector<EnvMetric> env_metrics = finalize_env_metrics(merged);
    for (const EnvMetric &metric : env_metrics) {
        if (metric.name == "score") trainer.last_score = metric.value;
    }
    if (!comm_is_root(comm)) return;

    std::vector<Metric> metrics;
    metrics.push_back({"SPS", payload.sps});
    metrics.push_back({"learning_rate", learning_rate});
    const char *mfu_names[3] = {"MFU", "MFU_rollout", "MFU_train"};
    double mfu[3] = {0.0, 0.0, 0.0};
    for (int window = 0; window < 3; ++window) {
        if (payload.flops[window * 2 + 1] <= 0.0) continue;
        mfu[window] = 100.0 * payload.flops[window * 2] / payload.flops[window * 2 + 1];
        metrics.push_back({mfu_names[window], mfu[window]});
    }
    for (const EnvMetric &metric : env_metrics) {
        if (!is_uncharted_env_metric(metric.name)) metrics.push_back({"environment/" + metric.name, metric.value});
    }
    for (size_t entry_idx = 0; entry_idx < entries.size(); ++entry_idx) {
        if (payload.loss_count[entry_idx] <= 0.0) continue;
        metrics.push_back({std::string("losses/") + entries[entry_idx].name,
                           payload.loss_sum[entry_idx] / payload.loss_count[entry_idx]});
    }
    const double ranks = (double) comm.world_size;
    metrics.push_back({"profile/rollout_seconds", payload.profile[0] / ranks});
    metrics.push_back({"profile/rollout_seconds_slowest_rank", slowest_rollout_seconds});
    metrics.push_back({"profile/rollout_seconds_fastest_rank", fastest_rollout_seconds});
    metrics.push_back({"profile/rollout_slowest_rank", (double) slowest_rollout_rank});
    metrics.push_back({"profile/update_seconds", payload.profile[1] / ranks});
    metrics.push_back({"profile/rollout_env_wait_seconds", payload.profile[2] / ranks});
    metrics.push_back({"profile/rollout_gpu_seconds", payload.profile[3] / ranks});
    // Data collection only, pooled over the ranks: the share of the usable hardware threads' time that the
    // process used, and the share of the wall time in which at least one env batch had work on the GPU.
    if (payload.profile[8] > 0.0) {
        metrics.push_back({"profile/rollout_cpu_utilization", payload.profile[7] / payload.profile[8]});
    }
    if (payload.profile[0] > 0.0) {
        metrics.push_back({"profile/rollout_gpu_busy_fraction", payload.profile[3] / payload.profile[0]});
    }
    // Mean over the ranks of: agent steps per second of the rank's rollouts / the rank's simulator peak. Close to
    // 1 = the CPUs deliver what this simulator can deliver on them, whatever the share of busy threads says.
    if (payload.profile[10] > 0.0) {
        metrics.push_back({"profile/rollout_simulator_utilization", payload.profile[9] / payload.profile[10]});
    }
    // share of the env batch steps whose observation copy overlapped with the forward pass of the step before (a
    // profiled epoch does not receive ahead and counts as 0)
    metrics.push_back({"profile/rollout_received_ahead_fraction", payload.profile[5] / std::max(payload.profile[6], 1.0)});
    // all ranks together: a steady rise over a long run would be a leak
    metrics.push_back({"profile/host_memory_gib", payload.profile[4] / (double) (int64_t{1} << 30)});

    const int64_t agent_steps = (int64_t) payload.agent_steps;
    const int64_t replay_agent_steps = (int64_t) payload.replay_agent_steps;
    EnvMetricSums all_episodes = merged;  // self-play's episodes; the replay workers' are added below
    if (log_replay) {
        // The replay workers, pooled over the ranks (src/ppo/README.md, "Log replay"). The step of a line and SPS
        // above count their rows too, environment/* is self-play's alone, and the losses are over all rows.
        auto ratio = [](double part, double whole) { return whole > 0.0 ? part / whole : 0.0; };
        metrics.push_back({"log_replay/agent_steps", (double) replay_agent_steps});
        metrics.push_back({"log_replay/SPS", payload.replay[0]});
        // what the update saw of them: rows with mask 0, the share of the others that the advantage filter kept
        // (losses/kept_fraction is the same over all rows), and their share of all kept rows
        metrics.push_back({"log_replay/masked_fraction", 1.0 - ratio(payload.replay[2], payload.replay[1])});
        metrics.push_back({"log_replay/kept_fraction", ratio(payload.replay[3], payload.replay[2])});
        metrics.push_back({"log_replay/kept_share", ratio(payload.replay[3], payload.replay[5])});
        // replayed agents per simulated step (a row that resets its sub-environment is not a step)
        metrics.push_back({"log_replay/replayed_agents", ratio(payload.replay[8], payload.replay[7])});
        // the share of the simulated steps that read the replayed agents from the tape (sim/replay_tape.h, "The lean
        // step"): 1 in a training; below it the replay rows cost about twice the simulator time
        metrics.push_back({"log_replay/lean_step_fraction", ratio(payload.replay[9], payload.replay[7])});
        // episodes that ended at the ego's route's end, per episode begun in the window: whether the policy drives to its
        // last goal (AGENTS.md section 12, "The ego that avoids its last goal")
        metrics.push_back({"log_replay/route_end_rate", ratio(payload.replay[10], payload.replay[6])});
        EnvMetricSums replay_merged;
        for (int key = 0; key < SIM_LOG_KEY_CAPACITY; ++key) {
            replay_merged.value_sum[key] = payload.replay_env_value_sum[key];
            replay_merged.weight_sum[key] = payload.replay_env_weight_sum[key];
            replay_merged.present[key] = payload.replay_env_present[key] > 0.0;
        }
        for (const EnvMetric &metric : finalize_env_metrics(replay_merged)) {
            if (!is_uncharted_env_metric(metric.name)) metrics.push_back({"log_replay/" + metric.name, metric.value});
        }
        env_metric_sums_merge(all_episodes, replay_merged);
    }
    // total/episode_return, one return over everything the run trains on (user, 2026-12-09: "We need one plot with the
    // total return, even though we can have each one seperate as well"): the mean return of all episodes that ended in
    // the window, self-play's and the replay workers' together, so environment/episode_return and
    // log_replay/episode_return weighted by their episode counts. Without log replay it is environment/episode_return.
    // A replay episode is short, so most episodes are replay's (src/ppo/README.md, "Log replay", Metrics).
    for (const EnvMetric &metric : finalize_env_metrics(all_episodes)) {
        if (metric.name == "episode_return") metrics.push_back({"total/episode_return", metric.value});
    }
    const double wall_time = unix_wall_time_seconds();
    if (trainer.jsonl) {
        std::vector<JsonlMetric> jsonl_metrics;
        for (const Metric &metric : metrics) jsonl_metrics.push_back({metric.name, metric.value});
        expect(trainer, jsonl_append(*trainer.jsonl, agent_steps, wall_time, jsonl_metrics), "writing metrics.jsonl");
    }
    if (trainer.tensorboard) {
        for (const Metric &metric : metrics) {
            // the reference's TensorBoard logger writes every numeric value, NaN included
            tensorboard_add_scalar(*trainer.tensorboard, metric.name, metric.value, agent_steps, wall_time);
        }
        expect(trainer, tensorboard_flush(*trainer.tensorboard), "writing TensorBoard events");
    }

    auto loss_value = [&](std::string_view name) {
        for (size_t entry_idx = 0; entry_idx < entries.size(); ++entry_idx) {
            if (name == entries[entry_idx].name && payload.loss_count[entry_idx] > 0.0) {
                return payload.loss_sum[entry_idx] / payload.loss_count[entry_idx];
            }
        }
        return std::numeric_limits<double>::quiet_NaN();
    };
    std::println("epoch {:>6} | steps {:>8} | SPS {:>7} | MFU {:5.1f}% (rollout {:5.1f}%, train {:5.1f}%) | "
                 "lr {:.2e} | policy {:+.4f} value {:.4f} entropy {:.3f} kl {:.4f} clip {:.3f} ev {:+.3f} | "
                 "score {:.3f} | {:.0f}s",
                 trainer.counters.epoch, abbreviate((double) agent_steps),
                 abbreviate(payload.sps), mfu[0], mfu[1], mfu[2], learning_rate, loss_value("policy_loss"),
                 loss_value("value_loss"), loss_value("entropy"), loss_value("approx_kl"), loss_value("clipfrac"),
                 loss_value("explained_variance"), trainer.last_score, seconds_between(trainer.start_time, now));
    std::fflush(stdout);
}

}  // namespace


void trainer_request_stop() { stop_requested.store(true); }

FlopWindow trainer_flop_window(int64_t window_agent_steps, int64_t window_trained_transitions, const PolicyFlops &flops,
                               const TensorCorePeaks &peaks, double window_seconds, double rollout_seconds,
                               double update_seconds) {
    FlopWindow window;
    if (peaks.bf16 <= 0.0 || window_agent_steps <= 0) return window;
    const bool has_fp8_products = flops.forward_fp8 > 0.0 || flops.forward_and_backward_fp8 > 0.0;
    SPC_CHECK(!has_fp8_products || peaks.fp8 > 0.0, "a policy with FP8 products needs the measured FP8 peak");
    const bool has_fp4_products = flops.forward_fp4 > 0.0 || flops.forward_and_backward_fp4 > 0.0;
    SPC_CHECK(!has_fp4_products || peaks.fp4 > 0.0, "a policy with FP4 products needs the measured FP4 peak");
    // an FP8 FLOP weighs peaks.bf16 / peaks.fp8 FLOPs of bf16-peak time, an FP4 FLOP peaks.bf16 / peaks.fp4
    const double fp8_weight = has_fp8_products ? peaks.bf16 / peaks.fp8 : 1.0;
    const double fp4_weight = has_fp4_products ? peaks.bf16 / peaks.fp4 : 1.0;
    auto weighted = [&](double all, double fp8, double fp4) { return all - fp8 - fp4 + fp8 * fp8_weight + fp4 * fp4_weight; };
    window.rollout_model = (double) window_agent_steps * weighted(flops.forward, flops.forward_fp8, flops.forward_fp4);
    window.train_model = (double) window_trained_transitions *
                         weighted(flops.forward_and_backward, flops.forward_and_backward_fp8, flops.forward_and_backward_fp4);
    window.model = window.rollout_model + window.train_model;
    window.peak = peaks.bf16 * window_seconds;
    window.rollout_peak = peaks.bf16 * rollout_seconds;
    window.train_peak = peaks.bf16 * update_seconds;
    return window;
}

int trainer_workers_per_batch(const TrainerConfig &config, bool pin_workers, int worker_core_count) {
    const int worker_count = config.vec.num_envs;
    const int half = std::max(worker_count / 2, 1);
    if (!config.vec.batch_size.is_auto) return config.vec.batch_size.value;
    if (config.runtime.collection == Collection::collectors) {
        // Collectors run the forward passes of several batches at the same time (runtime.collector_gpu_slots), so
        // a batch may be half of what one pass needs to fill the GPU, and smaller batches make the workers wait
        // less for each other: batches of about COLLECTOR_BATCH_ROWS agents, at least two batches, a whole number
        // of batches. Measured on 7 RTX PRO 6000 with 128 workers of 1,024 agents (PLAN.md section 10, sweeps 6
        // and 7): batches of 16 workers with 2 on the GPU, rollout 3.07 to 3.11 s; batches of 8: 3.16 s; batches
        // of 32 with 1 or 2 on the GPU: 3.25 s and 3.46 s; the driver with batches of 32: 3.25 s.
        int per_batch = (int) std::clamp<int64_t>(COLLECTOR_BATCH_ROWS / std::max(config.env.num_agents, 1), 1, half);
        while (worker_count % per_batch != 0) --per_batch;
        return per_batch;
    }
    if (worker_count % 4 != 0) return half;
    const int quarter = worker_count / 4;
    if ((int64_t) quarter * config.env.num_agents >= MIN_ROWS_OF_A_QUARTER_BATCH) return quarter;
    if (!pin_workers) return half;
    return worker_core_count >= half ? half : quarter;
}

int trainer_replay_workers_per_batch(const TrainerConfig &config, int workers_per_batch) {
    if (!config.extensions.log_replay) return 0;
    const double wanted = config.extensions.log_replay_ratio * (double) workers_per_batch;
    return (int) std::clamp<double>(std::round(wanted), 1.0, (double) std::numeric_limits<int>::max());
}

int trainer_run(const TrainerConfig &config, Comm &comm) {
    Trainer trainer;
    trainer.config = &config;
    trainer.comm = &comm;
    trainer.sizes = config_resolve_sizes(config, comm.world_size);
    trainer.start_time = Clock::now();
    const TrainConfig &train = config.train;
    const bool is_root = comm_is_root(comm);

    // ---- device, CPU binding, seeds (rl.py:1320-1341)
    // Rank i of a node uses GPU i, as torchrun's LOCAL_RANK does. When the launcher shows every task a single GPU
    // (Slurm --gpus-per-task), that one is GPU 0 for each of them.
    int visible_device_count = 0;
    SPC_CUDA(cudaGetDeviceCount(&visible_device_count));
    int device_index = comm.local_rank;
    if (visible_device_count < comm.local_size) {
        const char *reduce_mode = std::getenv("SPC_COMM_GPU_REDUCE");
        bool gpu_sharing_allowed = reduce_mode != nullptr && std::string_view(reduce_mode) == "host";
        if (visible_device_count != 1 && !gpu_sharing_allowed) {
            fail(trainer, std::format("{} ranks on this node but {} visible GPUs", comm.local_size, visible_device_count));
        }
        device_index = comm.local_rank % visible_device_count;
    }
    // Without a core of its own the driver thread must not spin while it waits for the GPU.
    gpu::device_open(trainer.device, device_index, {.blocking_sync = !config.runtime.reserve_driver_core});
    comm_attach_device(comm, trainer.device);
    bool cpus_bound = bind_process_to_gpu_numa_node(device_index, std::min(comm.local_size, visible_device_count));
    bool pin_workers = config.runtime.pin_workers.is_auto ? cpus_bound : config.runtime.pin_workers.value;
    // An executor belongs to one hardware thread: a rank whose workers are not pinned keeps one thread per worker,
    // whatever runtime.worker_executors says (its line below says so).
    const bool worker_executors = config.runtime.worker_executors && pin_workers;
    trainer.sizes.workers_per_batch = choose_workers_per_batch(config, pin_workers);
    // log replay: the replay workers of every env batch. Their rows count towards train.total_timesteps, so the
    // schedule gets shorter with them; the other sizes stay the self-play training's.
    config_set_replay_workers(trainer.sizes, trainer_replay_workers_per_batch(config, trainer.sizes.workers_per_batch));

    int64_t train_seed = train.seed ? *train.seed
                                    : (int64_t) (std::chrono::system_clock::now().time_since_epoch().count() & 0xFFFFFFFF);
    // every rank must use the same seed, also when it comes from the clock
    train_seed = comm_broadcast_i64(comm, train_seed);
    std::optional<uint64_t> vec_seed = config.vec.seed ? std::optional<uint64_t>((uint64_t) *config.vec.seed) : std::nullopt;
    RankSeeds rank_seeds = derive_rank_seeds(vec_seed, (uint64_t) train_seed, comm.world_size, comm.rank);
    trainer.sampling_seed = (uint64_t) rank_seeds.torch_seed;

    // ---- environments
    EnvPoolConfig pool_config;
    pool_config.worker_count = trainer.sizes.worker_count;
    pool_config.workers_per_batch = trainer.sizes.workers_per_batch;
    pool_config.seed = rank_seeds.env_seed;
    pool_config.pin_workers = pin_workers;
    pool_config.reserve_driver_core = config.runtime.reserve_driver_core;
    pool_config.workers_float_in_cache_domain = config.runtime.workers_float_in_cache_domain;
    pool_config.even_worker_spread = config.runtime.even_worker_spread;
    pool_config.worker_executors = worker_executors;
    pool_config.reference_observations = config.runtime.reference_observations;
    const int red_light_rule = config.extensions.red_light_rule == RedLightRule::lanes ? SIM_RED_LIGHT_RULE_LANES
                                                                                       : SIM_RED_LIGHT_RULE_LINES;
    pool_config.red_light_rule = red_light_rule;
    pool_config.dedicated_maps = config.runtime.dedicated_maps;
    pool_config.worker_order_by_cache_domain = config.runtime.deterministic;
    pool_config.map_shard_index = comm.rank;
    pool_config.map_shard_count = comm.world_size;
    pool_config.observations_float16 = true;
    if (config.runtime.measure_simulator_peak_seconds > 0.0) {
        // Before the trainer's own pool exists, so that only the measured workers run. All ranks measure at the
        // same time, as all ranks collect at the same time: the gate is a barrier.
        const double seconds = config.runtime.measure_simulator_peak_seconds;
        try {
            const SimulatorPeak peak = measure_simulator_peak(config.env, pool_config, 0.2 * seconds, seconds,
                                                              [&] { (void) comm_allreduce_sum_i64(comm, 1); });
            trainer.simulator_peak_agent_steps_per_second = peak.agent_steps_per_second;
            const double rollout_agent_steps = (double) trainer.sizes.batch_size;
            std::println("rank {}: simulator peak {:.2f} M agent steps/s on {} CPUs (CPU utilisation {:.1f} %, {:.2f} ms "
                         "per worker step): a rollout takes at least {:.2f} s",
                         comm.rank, peak.agent_steps_per_second / 1e6, peak.usable_cpu_count,
                         100.0 * peak.cpu_utilization,
                         1000.0 * peak.measured_seconds * pool_config.worker_count / (double) std::max<int64_t>(peak.worker_steps, 1),
                         peak.agent_steps_per_second > 0.0 ? rollout_agent_steps / peak.agent_steps_per_second : 0.0);
        } catch (const EnvError &error) {
            fail(trainer, std::format("measuring the simulator peak: {}", error.what()));
        }
    }
    // log replay, set after the peak's measurement, which is the self-play simulator's
    pool_config.replay_workers_per_batch = trainer.sizes.replay_workers_per_batch;
    if (config.extensions.log_replay) {
        pool_config.replay.store_dir = config.extensions.log_replay_store_dir;
        pool_config.replay.dataset_weights = config.extensions.log_replay_dataset_weights;
        pool_config.replay.retire_at_route_end = config.extensions.log_replay_retire_at_route_end;
        pool_config.replay.truncate_at_route_end = config.extensions.log_replay_truncate_at_route_end;
        pool_config.replay.valid_starts_only = config.extensions.log_replay_valid_starts_only;
        pool_config.replay.top_speed_covers_log = config.extensions.log_replay_top_speed_covers_log;
        pool_config.replay.parking_goal_share = config.extensions.log_replay_parking_goal_share;
        pool_config.replay.min_goal_spacing = config.extensions.log_replay_min_goal_spacing;
        pool_config.replay.max_goal_spacing = config.extensions.log_replay_max_goal_spacing;
        pool_config.replay.red_light_rule = red_light_rule;
    }
    try {
        trainer.pool = env_pool_create(config.env, pool_config);
    } catch (const EnvError &error) {
        fail(trainer, std::format("creating the environments: {}", error.what()));
    }
    SPC_CHECK(env_pool_replay_agent_count(trainer.pool) == trainer.sizes.replay_agents);
    SPC_CHECK(env_pool_agent_count(trainer.pool) == trainer.sizes.total_agents + trainer.sizes.replay_agents);
    // Every rank's own line: the ranks' CPU slices differ in shape, and the plan follows the shape.
    if (const std::string plan_text = env_pool_worker_plan_text(trainer.pool); !plan_text.empty()) {
        std::println("rank {}: {}{}{}", comm.rank, plan_text,
                     worker_executors ? "; an executor thread per hardware thread runs the workers' steps" : "",
                     config.runtime.deterministic
                         ? "; the workers take their places cache domain after cache domain (runtime.deterministic)"
                         : "");
    } else if (config.runtime.worker_executors) {
        std::println("rank {}: the env workers are not pinned, so each of the {} runs on a thread of its own "
                     "(runtime.worker_executors needs pinned workers, runtime.pin_workers)",
                     comm.rank, trainer.sizes.worker_count + trainer.sizes.replay_worker_count);
    }
    // Every rank's own line again: the store is the same, the replay workers' places follow the rank's CPUs.
    if (const std::string replay_text = env_pool_replay_text(trainer.pool); !replay_text.empty()) {
        std::println("rank {}: log replay: {}", comm.rank, replay_text);
        std::println("rank {}: log replay: {}", comm.rank, env_pool_replay_load_text(trainer.pool));
    }

    // ---- policy and buffers
    const ObservationLayout layout = env_pool_observation_layout(trainer.pool);
    PolicyShape shape = trainer_policy_shape(config, layout);
    policy_create(trainer.device, trainer.policy, shape);
    policy_set_fp8(trainer.device, trainer.policy, trainer_fp8_options(config));
    trainer.policy.inference_head_on_tensor_cores = config.runtime.inference_head_on_tensor_cores;
    trainer.flops = policy_matmul_flops_per_transition(shape, trainer.policy.fp8);
    inference_workspace_create(trainer.device, trainer.inference, shape, env_pool_batch_agent_count(trainer.pool));
    rollout_buffer_create(trainer.device, trainer.rollout, trainer.pool, trainer.sizes.horizon, shape.sizes.action_count);
    if (config.runtime.collection == Collection::collectors) {
        // auto: together the batches in GPU service are about as large as the batch the forward kernels run best at
        // (log replay: the rule stays that of the batch's self-play rows, so a production batch, 16,384 self-play and
        // 4,096 replay rows, keeps two batches on the GPU)
        const int batch_agents = trainer.rollout.batch_agent_count;
        const int self_play_batch_agents = batch_agents - trainer.rollout.replay_batch_agent_count;
        const int gpu_slot_count = config.runtime.collector_gpu_slots.is_auto
                                       ? std::max(1, 32768 / std::max(self_play_batch_agents, 1))
                                       : config.runtime.collector_gpu_slots.value;
        rollout_collectors_create(trainer.collectors, trainer.device, shape, trainer.rollout, trainer.pool,
                                  !config.runtime.reserve_driver_core, gpu_slot_count,
                                  config.runtime.collector_lead_steps);
        if (is_root) {
            std::println("collection: {} collectors of {} agents, {} of them on the GPU at a time, at most {} "
                         "step(s) ahead of the slowest",
                         trainer.collectors.collectors.size(), batch_agents, gpu_slot_count,
                         config.runtime.collector_lead_steps);
        }
    }
    trainer.usable_cpu_count = (int) current_thread_affinity().size();
    epoch_selection_create(trainer.device, trainer.selection, trainer.sizes.rollout_transitions);
    // the driver's own memory for training's kernels is taken here, before the chunks are sized from what is free
    policy_prime_training(trainer.device, trainer.policy);
    int chunk_rows = choose_chunk_rows(trainer);
    // Muon's buffers (a byte per parameter and a few MB of scratch) fit into the reserve choose_chunk_rows keeps
    update_workspace_create(trainer.device, trainer.update, trainer.policy, chunk_rows,
                            trainer.sizes.rollout_transitions, true);
    // NVFP4 trunk: every rank rounds its gradients with offsets of its own (TrainWorkspace::nvfp4_stream)
    trainer.update.train.nvfp4_stream = (uint32_t) (trainer.sampling_seed ^ (trainer.sampling_seed >> 32));
    trainer.param_checksum = gpu::device_alloc<double>(trainer.device, 1, "trainer.param_checksum");
    trainer.counters.best_score = -std::numeric_limits<double>::infinity();
    initialise_parameters(trainer, train_seed);
    check_ranks_in_sync(trainer);
    if (is_root) {
        std::println("policy: {} parameters ({} trunk, {} encoders, {} heads, {}), {:.2f} M FLOPs per transition "
                     "forward, {:.2f} M forward + backward",
                     trainer.policy.layout.total_count,
                     trunk_activation_name(trainer.policy.shape.design.trunk_activation),
                     encoder_norm_name(trainer.policy.shape.design.encoder_norm),
                     head_precision_name(trainer.policy.shape.design.fp32_heads),
                     trainer.policy.shape.design.shared_network ? "one backbone shared by actor and critic"
                                                                : "a backbone each for actor and critic",
                     trainer.flops.forward / 1e6, trainer.flops.forward_and_backward / 1e6);
        {
            int64_t muon_count = 0;
            for (const HiddenMatrix &matrix : trainer.update.muon_matrices) muon_count += (int64_t) matrix.rows * matrix.cols;
            std::println("optimizer: Muon on the {} hidden weight matrices ({} parameters; momentum {}, a step RMS of {} "
                         "times the learning rate, weight decay {}, PufferLib 5.0's Newton-Schulz schedule), AdamW on "
                         "the other {}",
                         trainer.update.muon_matrices.size(), muon_count, config.extensions.muon_momentum,
                         config.extensions.muon_update_rms,
                         config.extensions.muon_weight_decay.value_or(config.train.adam_weight_decay),
                         trainer.policy.layout.total_count - muon_count);
        }
        if (trainer.policy.fp8.emulation != Fp8Emulation::disabled) {
            std::println("FP8 emulation: the backbone's weights and activations are rounded to e4m3, its gradients {}",
                         trainer.policy.fp8.emulation == Fp8Emulation::all
                             ? std::format("to {}", fp8_format_name(trainer.policy.fp8.gradient_format))
                             : std::string("are not rounded"));
            if (trainer.policy.fp8.native) {
                std::println("native FP8 on the FP8 tensor cores: the encoders' second-layer product of the forward pass{}; "
                             "the other products are emulated",
                             fp8_native_trunk(trainer.policy.fp8)
                                 ? ", their second-layer input gradient and the trunk's three products"
                                 : "");
            }
            std::println("FP8 scales: {}",
                         trainer.policy.fp8.nvfp4_trunk
                             ? "one per tensor; the trunk's forward products and input gradients read NVFP4 operands "
                               "(4-bit values, a scale per block of 16, gradients rounded stochastically; other numbers "
                               "than the emulation's)"
                         : trainer.policy.fp8.block_scaling
                             ? "one per block of 32 values along the summed dimension (MXFP8; other numbers than the "
                               "emulation's)"
                             : trainer.policy.fp8.sticky_gradient_scale
                                   ? "one per tensor; the trunk's gradient scales stay while they are at most two "
                                     "binades larger than needed (other numbers than the emulation's)"
                                   : "one per tensor");
        }
        std::println("rollout: {} workers x {} agents x {} steps = {} transitions per epoch and rank, env batches of {}"
                     " workers; minibatch {} x {} accumulated, update chunks of {} rows",
                     trainer.sizes.worker_count, trainer.sizes.agents_per_worker, trainer.sizes.horizon,
                     trainer.sizes.batch_size, trainer.sizes.workers_per_batch, trainer.sizes.minibatch_size,
                     trainer.sizes.accumulate_minibatches, chunk_rows);
        if (trainer.sizes.replay_agents > 0) {
            std::println("log replay: {} replay workers x {} single-ego scenarios x {} steps = {} more transitions per "
                         "epoch and rank, {} replay workers beside the {} self-play workers of an env batch ({:.3f} "
                         "replay steps per self-play step; extensions.log_replay_ratio {}). Steps, SPS and the "
                         "schedules count the self-play transitions only",
                         trainer.sizes.replay_worker_count, trainer.sizes.agents_per_worker, trainer.sizes.horizon,
                         trainer.sizes.replay_agents * trainer.sizes.horizon, trainer.sizes.replay_workers_per_batch,
                         trainer.sizes.workers_per_batch,
                         (double) trainer.sizes.replay_agents / (double) trainer.sizes.total_agents,
                         config.extensions.log_replay_ratio);
        }
        if (const std::string bound_text = config_truncation_value_max_text(config); !bound_text.empty()) {
            std::println("{}", bound_text);
        }
        gpu::device_print_allocations(trainer.device);
        size_t free_bytes = 0, total_bytes = 0;
        SPC_CUDA(cudaMemGetInfo(&free_bytes, &total_bytes));
        std::println("GPU {}: {:.3f} GiB in use and {:.3f} GiB free after start-up; in use beyond the table are the "
                     "collectors' buffers and what CUDA, its libraries and the driver hold themselves",
                     trainer.device.index, (double) (total_bytes - free_bytes) / (1 << 30),
                     (double) free_bytes / (1 << 30));
    }
    if (config.runtime.measure_tensor_core_peak) {
        trainer.peaks.bf16 = gpu::measure_tensor_core_peak_flops_per_second(trainer.device, gpu::TensorCorePrecision::bf16);
        std::println("rank {}: {} tensor-core peak {:.1f} TFLOP/s (bf16, fp32 accumulation)", comm.rank,
                     trainer.device.name, trainer.peaks.bf16 / 1e12);
        // the FP8 peak only for a policy with FP8 products: MFU counts them against it (trainer_flop_window)
        if (trainer.flops.forward_fp8 > 0.0 || trainer.flops.forward_and_backward_fp8 > 0.0) {
            trainer.peaks.fp8 = gpu::measure_tensor_core_peak_flops_per_second(trainer.device, gpu::TensorCorePrecision::fp8);
            std::println("rank {}: {} tensor-core peak {:.1f} TFLOP/s (FP8, fp32 accumulation); FP8 products: {:.1f} % of "
                         "the forward FLOPs, {:.1f} % of forward + backward",
                         comm.rank, trainer.device.name, trainer.peaks.fp8 / 1e12,
                         100.0 * trainer.flops.forward_fp8 / trainer.flops.forward,
                         100.0 * trainer.flops.forward_and_backward_fp8 / trainer.flops.forward_and_backward);
        }
        // the FP4 peak only for a policy with an NVFP4 trunk
        if (trainer.flops.forward_fp4 > 0.0 || trainer.flops.forward_and_backward_fp4 > 0.0) {
            trainer.peaks.fp4 = gpu::measure_tensor_core_peak_flops_per_second(trainer.device, gpu::TensorCorePrecision::fp4);
            std::println("rank {}: {} tensor-core peak {:.1f} TFLOP/s (FP4, fp32 accumulation); FP4 products: {:.1f} % of "
                         "the forward FLOPs, {:.1f} % of forward + backward",
                         comm.rank, trainer.device.name, trainer.peaks.fp4 / 1e12,
                         100.0 * trainer.flops.forward_fp4 / trainer.flops.forward,
                         100.0 * trainer.flops.forward_and_backward_fp4 / trainer.flops.forward_and_backward);
        }
    }

    // ---- run directory and loggers (rank 0)
    if (is_root) {
        expect(trainer, create_directories(train.data_dir), "creating train.data_dir");
        // a mark of an earlier end (a run continued with a larger total_timesteps): this run writes its own at its end
        {
            std::error_code error;
            std::filesystem::remove(train.data_dir + "/" + TRAINING_FINISHED_FILE_NAME, error);
            if (error) fail(trainer, std::format("removing {}/{}: {}", train.data_dir, TRAINING_FINISHED_FILE_NAME, error.message()));
        }
        for (auto [file_name, include_own_sections] : {std::pair{"config.yaml", false}, std::pair{"config_full.yaml", true}}) {
            std::string yaml = config_to_yaml(config, include_own_sections);
            auto writer = expect(trainer, atomic_file_begin(train.data_dir + "/" + file_name), "writing the config");
            expect(trainer, write_all(writer.file_descriptor, yaml.data(), yaml.size(), file_name), "writing the config");
            expect(trainer, atomic_file_commit(writer), "writing the config");
        }
        trainer.jsonl = expect(trainer, jsonl_open(train.data_dir + "/metrics.jsonl"), "opening metrics.jsonl");
        if (config.tb) {
            trainer.tensorboard =
                expect(trainer, tensorboard_open(train.data_dir, unix_wall_time_seconds()), "opening TensorBoard");
            std::println("[TensorBoardLogger] Logging locally to: {}", train.data_dir);
        }
        if (config.wandb) {
            // The upload is a process of its own that reads metrics.jsonl (src/wandb/follower.hpp): the trainer
            // never touches the network, so the server can neither slow a run down nor stop it. It is started
            // here, after the run folder has its config files and metrics.jsonl exists, and before any training.
            // wandb never stops a training (user, 2026-11-23; the reference's stops in wandb.init): metrics.jsonl
            // and TensorBoard hold the run, and what the follower does not send goes up later.
            WandbFollowerSettings follower;
            follower.program = wandb_follower_default_program();
            follower.run_dir = train.data_dir;
            follower.project = config.wandb_project;
            follower.run_id = config.run_name;  // the run id is the run name, so a resumed run continues its wandb run
            follower.group = config.wandb_group;
            follower.tag = config.tag;
            std::fflush(stdout);  // the follower writes to the same output
            std::expected<WandbFollower, std::string> started = wandb_follower_start(follower);
            if (!started) {
                std::println("wandb: {}; the run trains without the upload (send it later with: spc_wandb upload {})",
                             started.error(), train.data_dir);
            } else {
                if (!started->answered) {
                    std::println("wandb: no answer from the server within {:.0f} s; the run trains, and the upload "
                                 "keeps trying and sends every line once the server answers",
                                 follower.ready_timeout_seconds);
                }
                trainer.wandb_follower = std::move(*started);
            }
        }
    }

    // ---- the first reset (PPOTrainer.__init__: seed * world_size + rank when distributed)
    std::optional<uint64_t> reset_seed;
    if (train.seed) {
        reset_seed = comm.world_size > 1 ? (uint64_t) (*train.seed * comm.world_size + comm.rank) : (uint64_t) *train.seed;
    }
    try {
        env_pool_async_reset(trainer.pool, reset_seed);
    } catch (const EnvError &error) {
        fail(trainer, std::format("resetting the environments: {}", error.what()));
    }

    PpoSettings ppo_settings{
        .clip_coef = (float) train.clip_coef,
        .vf_coef = (float) train.vf_coef,
        .vf_clip_coef = train.vf_clip_coef ? (float) *train.vf_clip_coef : -1.0f,
        .max_grad_norm = (float) train.max_grad_norm,
        .separate_grad_clip = train.separate_grad_clip,
        .adam_beta1 = train.adam_beta1,
        .adam_beta2 = train.adam_beta2,
        .adam_eps = train.adam_eps,
        .adam_weight_decay = train.adam_weight_decay,
        .muon = true,  // the trainer's only optimizer; AdamW alone remains for the update's tests (ppo_update.hpp)
        .muon_momentum = config.extensions.muon_momentum,
        .muon_update_rms = config.extensions.muon_update_rms,
        .muon_weight_decay = config.extensions.muon_weight_decay.value_or(train.adam_weight_decay),
        .overlap_gradient_allreduce = config.runtime.overlap_gradient_allreduce,
    };
    auto learning_rate_at = [&](int64_t epoch) {
        return train.anneal_lr ? cosine_annealing_learning_rate(train.learning_rate, epoch, trainer.sizes.schedule_epochs)
                               : train.learning_rate;
    };
    auto entropy_coefficient = [&]() {
        // rl.py _current_ent_coef: linear annealing over the last part of training
        if (!train.ent_coef_anneal) return train.ent_coef;
        double progress = std::min((double) trainer_collected_steps(trainer.counters) /
                                       (double) std::max<int64_t>(trainer.sizes.rank_total_timesteps, 1), 1.0);
        if (progress <= train.ent_coef_anneal_start_frac) return train.ent_coef;
        double anneal_fraction = (progress - train.ent_coef_anneal_start_frac) /
                                 std::max(1.0 - train.ent_coef_anneal_start_frac, 1e-8);
        return train.ent_coef + anneal_fraction * (train.ent_coef_final - train.ent_coef);
    };

    trainer.last_log_step = trainer.counters.global_step;
    trainer.last_log_time = Clock::now();
    const int64_t stop_epoch = train.stop_after_epochs ? trainer.counters.epoch + *train.stop_after_epochs
                                                       : std::numeric_limits<int64_t>::max();
    // the budget counts every collected row, the replay workers' too
    while (trainer_collected_steps(trainer.counters) < trainer.sizes.rank_total_timesteps &&
           trainer.counters.epoch < stop_epoch) {
        // A stop request that reached any rank (the launcher may signal only some of them) ends the run on every
        // rank at the same epoch boundary.
        if (comm_allreduce_sum_i64(comm, stop_requested.load() ? 1 : 0) != 0) {
            if (is_root) std::println("stop requested: ending the run after epoch {}", trainer.counters.epoch);
            break;
        }
        // ---- optional stage profile of this epoch (runtime.profile_interval_epochs)
        gpu::StageProfile stage_profile;
        const int profile_interval = config.runtime.profile_interval_epochs;
        const bool profile_this_epoch =
            is_root && profile_interval > 0 && (trainer.counters.epoch + 1) % profile_interval == 0;
        if (profile_this_epoch) trainer.device.stage_profile = &stage_profile;

        // ---- rollout (PPOTrainer.evaluate)
        RolloutSettings rollout_settings{
            .gamma = (float) train.gamma,
            .use_value_bootstrapping = train.use_value_bootstrapping,
            .normalize_rewards = train.normalize_rewards,
            .truncation_value_max = (float) config.extensions.truncation_value_max.value_or(0.0),
            .sampling_seed = trainer.sampling_seed,
            .first_rollout_step = (uint64_t) trainer.counters.epoch * (uint64_t) trainer.sizes.horizon,
        };
        RolloutTimings timings;
        int64_t collected_rows = 0;
        try {
            // A profiled epoch serves the batches one after the other, so that its stage times add up.
            if (config.runtime.collection == Collection::collectors && !profile_this_epoch) {
                collected_rows = rollout_collect_concurrent(trainer.device, trainer.policy, trainer.collectors,
                                                            trainer.pool, trainer.rollout, rollout_settings, timings);
            } else {
                collected_rows = rollout_collect(trainer.device, trainer.policy, trainer.inference, trainer.pool,
                                                 trainer.rollout, rollout_settings, timings);
            }
        } catch (const EnvError &error) {
            fail(trainer, std::format("stepping the environments: {}", error.what()));
        }
        // log replay: the replay workers' rows are collected and trained on beside self-play's. global_step counts
        // self-play's and replay_step the others; train.total_timesteps, the schedules and a log line's step go by
        // both (trainer_collected_steps).
        const int64_t replay_rows = trainer.sizes.replay_agents * trainer.sizes.horizon;
        trainer.counters.global_step += collected_rows - replay_rows;
        trainer.counters.replay_step += replay_rows;
        trainer.window_replay_rows += replay_rows;
        trainer.window_rollout_seconds += timings.total;
        if (trainer.first_rollout_done) {
            trainer.later_rollout_seconds += timings.total;
            trainer.later_rollout_count += 1;
        }
        trainer.first_rollout_done = true;
        trainer.window_rollout_timings.env_wait += timings.env_wait;
        trainer.window_rollout_timings.gpu += timings.gpu;
        trainer.window_rollout_timings.cpu += timings.cpu;
        trainer.window_rollout_timings.batch_steps_received_ahead += timings.batch_steps_received_ahead;
        trainer.window_rollout_timings.batch_steps_after_the_first += timings.batch_steps_after_the_first;
        policy_add_slot_stats(trainer.window_rollout_timings.slot_stats, timings.slot_stats);

        // ---- update (PPOTrainer.train)
        const Clock::time_point update_start = Clock::now();
        const double learning_rate = learning_rate_at(trainer.counters.epoch);
        EpochSettings epoch_settings{
            .ppo = ppo_settings,
            .gamma = (float) train.gamma,
            .gae_lambda = (float) train.gae_lambda,
            .update_epochs = train.update_epochs,
            .minibatch_size = trainer.sizes.minibatch_size,
            .accumulate_minibatches = trainer.sizes.accumulate_minibatches,
            .discard_partial_minibatch = train.discard_partial_minibatch,
            .adv_filter_enabled = train.adv_filter_enabled,
            .adv_filter_ewma_beta = train.adv_filter_ewma_beta,
            .adv_filter_threshold_scale = train.adv_filter_threshold_scale,
            .adv_filter_fixed_minibatch_count = train.adv_filter_fixed_minibatch_count,
            .ent_coef = (float) entropy_coefficient(),
            .learning_rate = learning_rate,
            .permutation_seed = trainer.sampling_seed,
        };
        EpochResult result =
            ppo_update_epoch(trainer.device, comm, trainer.policy, trainer.update, trainer.selection, trainer.rollout,
                             epoch_settings, trainer.counters.epoch, trainer.counters.ema_max,
                             trainer.counters.permutation_counter);
        if (profile_this_epoch) {
            gpu::device_stage_end(trainer.device);
            trainer.device.stage_profile = nullptr;
            double total_seconds = 0.0;
            for (const gpu::StageProfile::Entry &entry : stage_profile.entries) total_seconds += entry.seconds;
            std::sort(stage_profile.entries.begin(), stage_profile.entries.end(),
                      [](const auto &left, const auto &right) { return left.seconds > right.seconds; });
            std::println("GPU stages of epoch {} ({:.3f} s between stage marks; time in \"other\" includes waiting "
                         "for the simulator):",
                         trainer.counters.epoch + 1, total_seconds);
            for (const gpu::StageProfile::Entry &entry : stage_profile.entries) {
                std::println("  {:<34} {:9.1f} ms {:5.1f} %  {:>7} calls", entry.name, 1e3 * entry.seconds,
                             100.0 * entry.seconds / total_seconds, entry.call_count);
            }
        }
        trainer.window_update_seconds += seconds_between(update_start, Clock::now());
        trainer.window_trained_transitions += result.trained_transition_count;
        trainer.window_valid_rows += result.valid_count;
        trainer.window_kept_rows += result.kept_count;
        trainer.window_replay_valid_rows += result.replay_valid_count;
        trainer.window_replay_kept_rows += result.replay_kept_count;
        trainer.counters.epoch += 1;
        check_ranks_in_sync(trainer);

        // ---- metrics and checkpoints
        const bool done_training = trainer_collected_steps(trainer.counters) >= trainer.sizes.rank_total_timesteps;
        // the scheduler has stepped: the logged learning rate is the next epoch's, as in the reference
        log_window(trainer, result.losses, learning_rate_at(trainer.counters.epoch));
        if (trainer.counters.epoch % train.checkpoint_interval == 0 || done_training) save_checkpoint(trainer);
    }

    // ---- end of the run (PPOTrainer.close)
    // Every rank's own line. An epoch lasts as long as its slowest rank's rollout, and the metrics carry only the
    // mean, the fastest and the slowest rank's time: these lines show every rank's.
    if (trainer.later_rollout_count > 0) {
        std::println("rank {}: a rollout took {:.4f} s on average ({} rollouts, the first one not counted)", comm.rank,
                     trainer.later_rollout_seconds / (double) trainer.later_rollout_count, trainer.later_rollout_count);
    }
    if (worker_executors && trainer.first_rollout_done) {
        // how often an executor without work of its own cache domain ran another domain's step (env_pool.hpp)
        const double worker_steps = (double) (trainer.later_rollout_count + 1) * (double) trainer.sizes.horizon *
                                    (double) (trainer.sizes.worker_count + trainer.sizes.replay_worker_count);
        std::println("rank {}: {:.1f} % of the worker steps ran on an executor of another cache domain", comm.rank,
                     100.0 * (double) env_pool_helped_command_count(trainer.pool) / worker_steps);
    }
    rollout_collectors_destroy(trainer.collectors);
    rollout_buffer_release_host(trainer.device, trainer.rollout);
    env_pool_destroy(trainer.pool);
    trainer.pool = nullptr;
    if (is_root) {
        save_checkpoint(trainer);
        std::string model_path = checkpoint_model_path(train.data_dir, trainer.counters.epoch);
        std::string final_name = train.final_model_name;
        if (final_name.ends_with(".pt")) final_name = final_name.substr(0, final_name.size() - 3);
        if (!final_name.ends_with(".safetensors")) final_name += ".safetensors";
        expect(trainer, checkpoint_copy_file(model_path, train.data_dir + "/" + final_name), "copying the final model");
        std::println("final model: {}/{}", train.data_dir, final_name);
        if (trainer.jsonl) expect(trainer, jsonl_close(*trainer.jsonl), "closing metrics.jsonl");
        if (trainer.tensorboard) expect(trainer, tensorboard_close(*trainer.tensorboard), "closing TensorBoard");
        // A run that stopped before its last step (a stop request, train.stop_after_epochs) can go on later.
        const bool reached_the_end = trainer_collected_steps(trainer.counters) >= trainer.sizes.rank_total_timesteps;
        if (reached_the_end) {
            // the mark of a finished run (trainer.hpp), after every file it vouches for
            const std::string mark = std::format("epoch {}, global step {} of {} (rank 0), final model {}\n",
                                                 trainer.counters.epoch, trainer_collected_steps(trainer.counters),
                                                 trainer.sizes.rank_total_timesteps, final_name);
            const std::string mark_path = train.data_dir + "/" + TRAINING_FINISHED_FILE_NAME;
            auto writer = expect(trainer, atomic_file_begin(mark_path), "writing the mark of the finished run");
            expect(trainer, write_all(writer.file_descriptor, mark.data(), mark.size(), TRAINING_FINISHED_FILE_NAME),
                   "writing the mark of the finished run");
            expect(trainer, atomic_file_commit(writer), "writing the mark of the finished run");
            std::println("the run reached its last step: {}", mark_path);
        }
        if (trainer.wandb_follower) {
            // metrics.jsonl is closed: the follower reads its last line, sends it and reports how the run ended.
            std::fflush(stdout);
            std::println("{}", wandb_follower_finish(*trainer.wandb_follower,
                                                     reached_the_end ? WandbRunEnd::finished : WandbRunEnd::stopped, 0,
                                                     wandb_finish_timeout_seconds));
        }
    }
    gpu::device_close(trainer.device);
    return 0;
}

}  // namespace spc
