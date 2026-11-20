#include "ppo/trainer.hpp"

#include "env/cpu_topology.hpp"
#include "env/env_pool.hpp"
#include "env/seed_chain.hpp"
#include "gpu/tensor_core_peak.hpp"
#include "io/file_util.hpp"
#include "io/jsonl_writer.hpp"
#include "io/tensorboard_writer.hpp"
#include "policy/policy_init.hpp"
#include "ppo/checkpoint.hpp"
#include "ppo/ppo_epoch.hpp"
#include "ppo/rollout.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <print>

namespace spc {

namespace {

std::atomic<bool> stop_requested{false};

using Clock = std::chrono::steady_clock;

double seconds_between(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double>(end - start).count();
}

// ---- NUMA binding (rl.py:1244-1290)

// NUMA node of a CUDA device from sysfs, or nullopt when it is unknown (single-socket machines report -1).
std::optional<int> gpu_numa_node(int device_index) {
    char pci_bus_id[32] = {};
    if (cudaDeviceGetPCIBusId(pci_bus_id, sizeof pci_bus_id, device_index) != cudaSuccess) return std::nullopt;
    std::string id = pci_bus_id;
    for (char &character : id) {
        if (character >= 'A' && character <= 'F') character = (char) (character - 'A' + 'a');
    }
    std::ifstream file("/sys/bus/pci/devices/" + id + "/numa_node");
    int node = -1;
    if (!(file >> node) || node < 0) return std::nullopt;
    return node;
}

// Pins this process (and the worker threads it creates later) to the CPUs of the GPU's NUMA node, shared evenly
// with the other ranks whose GPUs sit on the same node. Returns whether the CPUs were bound.
bool bind_process_to_gpu_numa_node(int device_index, int local_rank_count) {
    const char *numa_bind = std::getenv("SPC_NUMA_BIND");
    if (numa_bind != nullptr && std::string_view(numa_bind) == "0") return false;
    std::optional<int> numa_node = gpu_numa_node(device_index);
    if (!numa_node) return false;
    std::ifstream cpulist_file(std::format("/sys/devices/system/node/node{}/cpulist", *numa_node));
    std::string cpulist;
    if (!std::getline(cpulist_file, cpulist)) return false;
    std::vector<int> node_cpus = parse_cpulist(cpulist);
    std::vector<int> allowed = current_thread_affinity();
    std::sort(node_cpus.begin(), node_cpus.end());
    std::sort(allowed.begin(), allowed.end());
    std::vector<int> cpus;
    std::set_intersection(node_cpus.begin(), node_cpus.end(), allowed.begin(), allowed.end(), std::back_inserter(cpus));
    if (cpus.empty()) {
        std::println("NUMA bind skipped: GPU {} is on node {} but none of its CPUs are in this process's affinity mask",
                     device_index, *numa_node);
        return false;
    }
    std::vector<int> node_devices;
    for (int device = 0; device < local_rank_count; ++device) {
        if (gpu_numa_node(device) == numa_node) node_devices.push_back(device);
    }
    std::vector<int> share_cpus = cpus;
    if (node_devices.size() > 1) {
        std::vector<CpuCore> node_cores = read_cpu_cores(cpus);
        int share_idx = (int) (std::find(node_devices.begin(), node_devices.end(), device_index) - node_devices.begin());
        share_cpus.clear();
        for (const CpuCore &core : rank_core_share(node_cores, (int) node_devices.size(), share_idx)) {
            share_cpus.insert(share_cpus.end(), core.cpus.begin(), core.cpus.end());
        }
    }
    const std::vector<int> &bound = share_cpus.empty() ? cpus : share_cpus;
    set_current_thread_affinity(bound);
    std::println("GPU {} on NUMA node {}: process and env workers bound to {} CPUs ({} local ranks on this node)",
                 device_index, *numa_node, bound.size(), node_devices.size());
    return !share_cpus.empty();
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
    return entries;
}

// What one rank contributes to a log line, as plain doubles so the ranks can add them up in one reduction
// (rl.py mean_and_log: environment sums are added, losses averaged over the ranks that have a finite value, SPS and
// the FLOP windows summed).
constexpr int MAX_LOSS_ENTRIES = 16;
struct RankLogPayload {
    double sps = 0.0;
    double agent_steps = 0.0;
    double flops[6] = {};  // MFU: model, peak; MFU_rollout: model, peak; MFU_train: model, peak
    double loss_sum[MAX_LOSS_ENTRIES] = {};
    double loss_count[MAX_LOSS_ENTRIES] = {};
    double env_value_sum[SIM_LOG_KEY_CAPACITY] = {};
    double env_weight_sum[SIM_LOG_KEY_CAPACITY] = {};
    double env_present[SIM_LOG_KEY_CAPACITY] = {};
    double profile[4] = {};  // rollout, update, env wait, rollout gpu seconds
};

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
    UpdateWorkspace update;
    EpochSelection selection;

    uint64_t sampling_seed = 0;        // the rank's torch seed in the reference
    TrainerCounters counters;          // epoch, global_step, ... (optimizer_step_count lives in `update`)
    double peak_flops_per_second = 0.0;
    PolicyFlops flops;

    // the window since the last log line
    int64_t last_log_step = 0;
    Clock::time_point last_log_time;
    double window_rollout_seconds = 0.0, window_update_seconds = 0.0;
    int64_t window_trained_transitions = 0;
    RolloutTimings window_rollout_timings;
    EnvMetricSums window_env_sums;
    double last_score = -std::numeric_limits<double>::infinity();

    // rank 0 only
    std::optional<JsonlWriter> jsonl;
    std::optional<TensorboardWriter> tensorboard;
    Clock::time_point start_time;
};

[[noreturn]] void fail(Trainer &trainer, const std::string &message) { comm_abort(*trainer.comm, message); }

template <class Value>
Value expect(Trainer &trainer, std::expected<Value, std::string> result, std::string_view what) {
    if (!result) fail(trainer, std::format("{}: {}", what, result.error()));
    return std::move(*result);
}

void expect(Trainer &trainer, std::expected<void, std::string> result, std::string_view what) {
    if (!result) fail(trainer, std::format("{}: {}", what, result.error()));
}

PolicyShape shape_from_config(const TrainerConfig &config, const ObservationLayout &layout) {
    PolicyObservationLayout observation{
        .ego_feature_count = layout.ego_feature_count,
        .context_feature_count = layout.context_feature_count,
        .partner_slot_count = layout.partner_slot_count,
        .partner_feature_count = layout.partner_feature_count,
        .lane_slot_count = layout.lane_slot_count,
        .lane_feature_count = layout.lane_feature_count,
        .boundary_slot_count = layout.boundary_slot_count,
        .boundary_feature_count = layout.boundary_feature_count,
        .traffic_control_slot_count = layout.traffic_control_slot_count,
        .traffic_control_feature_count = layout.traffic_control_feature_count,
        .traffic_control_type_count = layout.traffic_control_type_count,
        .traffic_control_state_count = layout.traffic_control_state_count,
        .valid_count_feature_count = layout.valid_count_feature_count,
        .row_float_count = layout.row_float_count,
    };
    const PolicyConfig &policy = config.policy;
    PolicySizes sizes{
        .ego_width = policy.ego_input_size,
        .partner_width = policy.partner_input_size,
        .lane_width = policy.lane_input_size,
        .boundary_width = policy.boundary_input_size,
        .traffic_control_width = policy.traffic_control_input_size,
        .context_width = policy.context_input_size,
        .hidden_width = policy.backbone_hidden_size,
        .backbone_layer_count = policy.backbone_num_layers,
        .actor_head_width = policy.actor_hidden_size,
        .critic_head_width = policy.critic_hidden_size,
        .action_count = sim_discrete_action_count(),
    };
    return policy_shape(observation, sizes);
}

// Rows per forward/backward chunk of the update: what fits into the device memory that is still free, at most one
// minibatch.
int choose_chunk_rows(const Trainer &trainer) {
    const RuntimeConfig &runtime = trainer.config->runtime;
    const int64_t minibatch = trainer.sizes.minibatch_size;
    if (!runtime.update_chunk_rows.is_auto) return (int) std::min<int64_t>(runtime.update_chunk_rows.value, minibatch);
    size_t free_bytes = 0, total_bytes = 0;
    SPC_CUDA(cudaMemGetInfo(&free_bytes, &total_bytes));
    const int64_t transitions = trainer.sizes.batch_size;
    // kept free: cuBLAS workspaces, Thrust's sort buffers (about 24 bytes per transition), the fixed-size parts of
    // the update workspace (weight gradient scratch, encoder partial sums), and the selection buffers
    const int64_t reserve = (int64_t) 3 << 30;
    const int64_t fixed = transitions * (24 + 20);
    const int64_t budget = (int64_t) free_bytes - reserve - fixed;
    const int64_t per_row = train_workspace_bytes_per_row(trainer.policy.shape);
    int64_t rows = budget / per_row;
    rows = std::min<int64_t>({rows, minibatch, 65536});
    rows = rows / 1024 * 1024;
    SPC_CHECK(rows >= 1024,
              "not enough GPU memory for the update: {:.2f} GiB free, {} bytes per row; lower vec.num_envs or "
              "train.bptt_horizon, or set runtime.update_chunk_rows",
              (double) free_bytes / (1 << 30), per_row);
    return (int) rows;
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
           checkpoint_save_trainer_state(data_dir, trainer.policy.layout, tensors, trainer.counters, config.run_name),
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

    auto restore_optimizer = [&](const LoadedTrainerState &state) {
        gpu::device_upload(trainer.device, trainer.update.first_moment, state.tensors.first_moment);
        gpu::device_upload(trainer.device, trainer.update.second_moment, state.tensors.second_moment);
        trainer.update.optimizer_step_count = state.counters.optimizer_step_count;
    };
    if (resume_path) {
        LoadedTrainerState state =
            expect(trainer, checkpoint_load_trainer_state(*resume_path, layout), "loading the trainer state");
        policy_upload_params(trainer.device, trainer.policy, state.tensors.params);
        restore_optimizer(state);
        trainer.counters = state.counters;
        if (comm_is_root(*trainer.comm)) {
            std::println("Resumed training from {}: epoch={}, global_step={}", *resume_path, trainer.counters.epoch,
                         trainer.counters.global_step);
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
                expect(trainer, checkpoint_load_trainer_state(state_path, layout), "loading the optimiser state");
            restore_optimizer(state);
            trainer.counters.global_step = state.counters.global_step;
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
    const int64_t window_steps = trainer.counters.global_step - trainer.last_log_step;

    RankLogPayload payload;
    payload.sps = window_steps > 0 && window_seconds > 0.0 ? (double) window_steps / window_seconds : 0.0;
    payload.agent_steps = (double) trainer.counters.global_step;
    if (trainer.peak_flops_per_second > 0.0 && window_steps > 0) {
        // rl.py flop_window: model FLOPs and what the GPU does at its measured peak rate in the same time
        double rollout_flops = (double) window_steps * trainer.flops.forward;
        double update_flops = (double) trainer.window_trained_transitions * trainer.flops.forward_and_backward;
        payload.flops[0] = rollout_flops + update_flops;
        payload.flops[1] = trainer.peak_flops_per_second * window_seconds;
        payload.flops[2] = rollout_flops;
        payload.flops[3] = trainer.peak_flops_per_second * trainer.window_rollout_seconds;
        payload.flops[4] = update_flops;
        payload.flops[5] = trainer.peak_flops_per_second * trainer.window_update_seconds;
    }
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
    static_assert(sizeof(RankLogPayload) % sizeof(double) == 0);
    comm_allreduce_sum_f64(comm, reinterpret_cast<double *>(&payload), (int) (sizeof(RankLogPayload) / sizeof(double)));

    // start the next window on every rank
    trainer.last_log_time = now;
    trainer.last_log_step = trainer.counters.global_step;
    trainer.window_rollout_seconds = trainer.window_update_seconds = 0.0;
    trainer.window_trained_transitions = 0;
    trainer.window_rollout_timings = RolloutTimings{};
    env_metric_sums_clear(trainer.window_env_sums);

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
    metrics.push_back({"profile/update_seconds", payload.profile[1] / ranks});
    metrics.push_back({"profile/rollout_env_wait_seconds", payload.profile[2] / ranks});
    metrics.push_back({"profile/rollout_gpu_seconds", payload.profile[3] / ranks});

    const int64_t agent_steps = (int64_t) payload.agent_steps;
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
    gpu::device_open(trainer.device, device_index);
    comm_attach_device(comm, trainer.device);
    bool cpus_bound = bind_process_to_gpu_numa_node(device_index, std::min(comm.local_size, visible_device_count));
    bool pin_workers = config.runtime.pin_workers.is_auto ? cpus_bound : config.runtime.pin_workers.value;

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
    pool_config.observations_float16 = true;
    try {
        trainer.pool = env_pool_create(config.env, pool_config);
    } catch (const EnvError &error) {
        fail(trainer, std::format("creating the environments: {}", error.what()));
    }

    // ---- policy and buffers
    const ObservationLayout layout = env_pool_observation_layout(trainer.pool);
    PolicyShape shape = shape_from_config(config, layout);
    policy_create(trainer.device, trainer.policy, shape);
    trainer.flops = policy_matmul_flops_per_transition(shape);
    inference_workspace_create(trainer.device, trainer.inference, shape, env_pool_batch_agent_count(trainer.pool));
    rollout_buffer_create(trainer.device, trainer.rollout, trainer.pool, trainer.sizes.horizon, shape.sizes.action_count);
    epoch_selection_create(trainer.device, trainer.selection, trainer.sizes.batch_size);
    int chunk_rows = choose_chunk_rows(trainer);
    update_workspace_create(trainer.device, trainer.update, trainer.policy, chunk_rows, trainer.sizes.batch_size);
    trainer.counters.best_score = -std::numeric_limits<double>::infinity();
    initialise_parameters(trainer, train_seed);
    if (is_root) {
        std::println("policy: {} parameters, {:.2f} M FLOPs per transition forward, {:.2f} M forward + backward",
                     trainer.policy.layout.total_count, trainer.flops.forward / 1e6,
                     trainer.flops.forward_and_backward / 1e6);
        std::println("rollout: {} workers x {} agents x {} steps = {} transitions per epoch and rank; minibatch {} x {}"
                     " accumulated, update chunks of {} rows",
                     trainer.sizes.worker_count, trainer.sizes.agents_per_worker, trainer.sizes.horizon,
                     trainer.sizes.batch_size, trainer.sizes.minibatch_size, trainer.sizes.accumulate_minibatches,
                     chunk_rows);
        gpu::device_print_allocations(trainer.device);
    }
    if (config.runtime.measure_tensor_core_peak) {
        trainer.peak_flops_per_second = gpu::measure_tensor_core_peak_flops_per_second(trainer.device);
        std::println("rank {}: {} tensor-core peak {:.1f} TFLOP/s (bf16, fp32 accumulation)", comm.rank,
                     trainer.device.name, trainer.peak_flops_per_second / 1e12);
    }

    // ---- run directory and loggers (rank 0)
    if (is_root) {
        expect(trainer, create_directories(train.data_dir), "creating train.data_dir");
        for (auto [file_name, include_runtime] : {std::pair{"config.yaml", false}, std::pair{"config_full.yaml", true}}) {
            std::string yaml = config_to_yaml(config, include_runtime);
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
    };
    auto learning_rate_at = [&](int64_t epoch) {
        return train.anneal_lr ? cosine_annealing_learning_rate(train.learning_rate, epoch, trainer.sizes.schedule_epochs)
                               : train.learning_rate;
    };
    auto entropy_coefficient = [&]() {
        // rl.py _current_ent_coef: linear annealing over the last part of training
        if (!train.ent_coef_anneal) return train.ent_coef;
        double progress = std::min((double) trainer.counters.global_step /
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
    while (trainer.counters.global_step < trainer.sizes.rank_total_timesteps && trainer.counters.epoch < stop_epoch) {
        // a stop request reaches every rank at the same epoch boundary
        if (comm_broadcast_i64(comm, stop_requested.load() ? 1 : 0) != 0) {
            if (is_root) std::println("stop requested: ending the run after epoch {}", trainer.counters.epoch);
            break;
        }
        // ---- rollout (PPOTrainer.evaluate)
        RolloutSettings rollout_settings{
            .gamma = (float) train.gamma,
            .use_value_bootstrapping = train.use_value_bootstrapping,
            .normalize_rewards = train.normalize_rewards,
            .sampling_seed = trainer.sampling_seed,
            .first_rollout_step = (uint64_t) trainer.counters.epoch * (uint64_t) trainer.sizes.horizon,
        };
        RolloutTimings timings;
        try {
            trainer.counters.global_step += rollout_collect(trainer.device, trainer.policy, trainer.inference,
                                                            trainer.pool, trainer.rollout, rollout_settings, timings);
        } catch (const EnvError &error) {
            fail(trainer, std::format("stepping the environments: {}", error.what()));
        }
        trainer.window_rollout_seconds += timings.total;
        trainer.window_rollout_timings.env_wait += timings.env_wait;
        trainer.window_rollout_timings.gpu += timings.gpu;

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
        trainer.window_update_seconds += seconds_between(update_start, Clock::now());
        trainer.window_trained_transitions += result.trained_transition_count;
        trainer.counters.epoch += 1;

        // ---- metrics and checkpoints
        const bool done_training = trainer.counters.global_step >= trainer.sizes.rank_total_timesteps;
        // the scheduler has stepped: the logged learning rate is the next epoch's, as in the reference
        log_window(trainer, result.losses, learning_rate_at(trainer.counters.epoch));
        if (trainer.counters.epoch % train.checkpoint_interval == 0 || done_training) save_checkpoint(trainer);
    }

    // ---- end of the run (PPOTrainer.close)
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
    }
    gpu::device_close(trainer.device);
    return 0;
}

}  // namespace spc
