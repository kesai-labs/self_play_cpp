#include "eval/eval_runner.hpp"

#include "base/check.hpp"
#include "base/float_formats.hpp"
#include "env/eval_pool.hpp"
#include "eval/eval_replay.hpp"
#include "gpu/linear.hpp"
#include "ppo/checkpoint.hpp"
#include "ppo/policy_config.hpp"
#include "sim/sim_api.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <exception>
#include <format>
#include <iterator>
#include <print>
#include <thread>

namespace spc {

namespace {

double seconds_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

EvalReportRow report_row(const EvalEpisode &episode, const std::vector<std::string> &map_names,
                         int64_t agents_per_batch) {
    EvalReportRow row;
    row.map_name = map_names[static_cast<size_t>(episode.map_index)];
    row.scenario_id = episode.scenario_id;
    row.values = episode.values;
    row.active_agent_count = episode.active_agent_count;
    row.episode_timestep = episode.episode_timestep;
    row.seed = episode.seed;
    row.agents_per_batch = agents_per_batch;
    return row;
}

// rl.py _require_finite_eval_batch on the actions, and the action space's bounds the env pool checks.
void check_actions(const float *actions, int rows, const EvalSetup &setup, int batch_index) {
    for (int value_idx = 0; value_idx < rows * 2; ++value_idx) {
        if (!(actions[value_idx] >= -1.0f && actions[value_idx] <= 1.0f)) {
            throw EvalError(std::format("non-finite or out-of-range policy action {} (row {} of env batch {}) in "
                                        "benchmark {}", actions[value_idx], value_idx / 2, batch_index,
                                        setup.benchmark_name));
        }
    }
}

}  // namespace

SpcEvalActionTable eval_action_table() {
    int long_count = 0, lat_count = 0;
    const float *jerk_long = sim_jerk_long_values(&long_count);
    const float *jerk_lat = sim_jerk_lat_values(&lat_count);
    SPC_CHECK(long_count * lat_count == SPC_EVAL_ACTION_CLASSES && sim_discrete_action_count() == SPC_EVAL_ACTION_CLASSES,
              "{} x {} action classes, spc_eval_select_actions has {}", long_count, lat_count, SPC_EVAL_ACTION_CLASSES);
    SpcEvalActionTable table{};
    sim_discrete_action_table(&table.normalized[0][0]);
    for (int k = 0; k < SPC_EVAL_ACTION_CLASSES; ++k) {
        table.physical[k][0] = jerk_long[k / lat_count];
        table.physical[k][1] = jerk_lat[k % lat_count];
    }
    table.long_negative_scale = -jerk_long[0];
    table.long_positive_scale = jerk_long[long_count - 1];
    table.lateral_scale = jerk_lat[lat_count - 1];
    return table;
}

void eval_load_policy(gpu::Device &device, Policy &policy, const EvalSetup &setup) {
    const PolicyShape shape = trainer_policy_shape(setup.run_config, observation_layout(setup.env));
    policy_create(device, policy, shape);  // without the training's FP8 emulation (src/ppo/policy_config.hpp)
    std::expected<std::vector<float>, std::string> params = checkpoint_load_model(setup.model_path, policy.layout);
    if (!params) throw EvalError(std::format("model {}: {}", setup.model_path, params.error()));
    policy_upload_params(device, policy, *params);
    policy.inference_head_on_tensor_cores = false;  // the reference's float32 product (header comment)
}

EvalRunResult eval_run(gpu::Device &device, const Policy &policy, const EvalSetup &setup, bool pin_workers,
                       const EvalProgress &progress) {
    const SpcEvalActionTable table = eval_action_table();
    const int selection = setup.action_selection == EvalActionSelection::mode ? SPC_EVAL_ACTION_MODE
                                                                               : SPC_EVAL_ACTION_MEAN;
    EvalPool *pool = eval_pool_create(setup.env, {.windows = setup.windows,
                                                  .max_scenarios_per_batch = setup.max_scenarios_per_batch,
                                                  .seed = setup.vec_seed,
                                                  .workers_per_batch = setup.workers_per_batch,
                                                  .pin_workers = pin_workers});
    const int batch_count = eval_pool_batch_count(pool);
    const int batch_rows = eval_pool_batch_agent_count(pool);
    const size_t row_floats = static_cast<size_t>(eval_pool_observation_layout(pool).row_float_count);
    SPC_CHECK(static_cast<int>(row_floats) == policy.shape.observation.row_float_count,
              "the policy reads rows of {} values, the workers write {}", policy.shape.observation.row_float_count,
              row_floats);
    // what the reference records per episode: the rows of its single inference batch (all workers)
    const int64_t agents_per_batch = static_cast<int64_t>(setup.worker_count) * setup.env.num_agents;
    std::vector<std::string> map_names;
    for (const std::string &map_file : eval_pool_map_files(pool)) map_names.push_back(eval_map_name(map_file));

    std::span<float> host_observations = eval_pool_observation_buffer(pool);
    SPC_CUDA(cudaHostRegister(host_observations.data(), host_observations.size_bytes(), cudaHostRegisterDefault));
    float *host_actions = nullptr;
    SPC_CUDA(cudaHostAlloc(reinterpret_cast<void **>(&host_actions), static_cast<size_t>(batch_rows) * 2 * sizeof(float),
                           cudaHostAllocDefault));
    float *device_observations = gpu::device_alloc<float>(device, static_cast<size_t>(batch_rows) * row_floats,
                                                          "eval.observations");
    float *device_actions = gpu::device_alloc<float>(device, static_cast<size_t>(batch_rows) * 2, "eval.actions");
    InferenceWorkspace workspace;
    inference_workspace_create(device, workspace, policy.shape, batch_rows);

    EvalRunResult result;
    result.rows.reserve(static_cast<size_t>(setup.num_scenarios));
    const auto start = std::chrono::steady_clock::now();
    try {
        eval_pool_reset(pool, setup.train_seed);
        bool finished = false;
        while (!finished) {
            for (int batch_index = 0; batch_index < batch_count; ++batch_index) {
                const auto wait_start = std::chrono::steady_clock::now();
                const EvalBatch batch = eval_pool_recv(pool, batch_index);
                result.stats.env_wait_seconds += seconds_since(wait_start);
                for (const EvalEpisode &episode : batch.episodes) {
                    result.rows.push_back(report_row(episode, map_names, agents_per_batch));
                }
                if (!batch.episodes.empty() && progress) {
                    progress(static_cast<int64_t>(result.rows.size()), setup.num_scenarios);
                }
                // the reference stops after the step that finished the last episode
                if (static_cast<int64_t>(result.rows.size()) >= setup.num_scenarios) finished = true;
                if (finished) continue;  // receive the step's other batches for their episodes, send nothing

                const auto gpu_start = std::chrono::steady_clock::now();
                SPC_CUDA(cudaMemcpyAsync(device_observations, batch.observations,
                                         static_cast<size_t>(batch_rows) * row_floats * sizeof(float),
                                         cudaMemcpyHostToDevice, device.stream));
                policy_forward_inference_f32(device, policy, workspace, device_observations, nullptr, batch_rows);
                SPC_CUDA(spc_eval_select_actions(device.stream, workspace.logits, batch_rows, selection, table,
                                                 device_actions));
                SPC_CUDA(cudaMemcpyAsync(host_actions, device_actions, static_cast<size_t>(batch_rows) * 2 * sizeof(float),
                                         cudaMemcpyDeviceToHost, device.stream));
                gpu::device_synchronize(device);
                result.stats.gpu_seconds += seconds_since(gpu_start);
                check_actions(host_actions, batch_rows, setup, batch_index);
                eval_pool_send(pool, batch_index, host_actions);
                if (batch_index == 0) result.stats.steps += 1;
            }
        }
    } catch (...) {
        eval_pool_destroy(pool);  // waits for the workers' last commands before the registered memory goes away
        cudaHostUnregister(host_observations.data());
        cudaFreeHost(host_actions);
        throw;
    }
    result.stats.seconds = seconds_since(start);
    result.stats.agent_steps = result.stats.steps * static_cast<int64_t>(batch_rows) * batch_count;
    eval_pool_destroy(pool);
    SPC_CUDA(cudaHostUnregister(host_observations.data()));
    SPC_CUDA(cudaFreeHost(host_actions));
    if (static_cast<int64_t>(result.rows.size()) != setup.num_scenarios) {
        throw EvalError(std::format("benchmark {}: {} episodes finished, {} expected", setup.benchmark_name,
                                    result.rows.size(), setup.num_scenarios));
    }
    return result;
}

// ---- The replay pages of failed episodes

namespace {

// evaluation_utils._resolve_map_indices: a map's index in the sorted map files, by the file name before its first dot.
int map_index_of(const std::vector<std::string> &map_files, const std::string &map_name) {
    for (size_t map_idx = 0; map_idx < map_files.size(); ++map_idx) {
        if (eval_map_name(map_files[map_idx]) == map_name) return static_cast<int>(map_idx);
    }
    throw EvalError(std::format("Replay map '{}' not found in the benchmark's maps", map_name));
}

// evaluation_utils._plan_failure_replay_workers: the (map, seed) pairs split over the workers, contiguous, the
// remainder to the first ones.
std::vector<EvalWindow> failure_windows(std::span<const std::pair<int, uint64_t>> pairs, int worker_count) {
    std::vector<EvalWindow> windows;
    const size_t per_worker = pairs.size() / static_cast<size_t>(worker_count);
    const size_t remainder = pairs.size() % static_cast<size_t>(worker_count);
    size_t next = 0;
    for (int worker = 0; worker < worker_count; ++worker) {
        const size_t count = per_worker + (static_cast<size_t>(worker) < remainder ? 1 : 0);
        EvalWindow window = eval_window(0, static_cast<int>(count));
        for (size_t pair = next; pair < next + count; ++pair) {
            window.map_indices.push_back(pairs[pair].first);
            window.episode_seeds.push_back(pairs[pair].second);
        }
        windows.push_back(std::move(window));
        next += count;
    }
    return windows;
}

// ocean/torch.py pool_slot_counts: the chunk name of a slot encoder's pool winners
const char *pool_chunk_name(std::string_view encoder_name) {
    if (encoder_name == "lane_encoder") return "pool_lane";
    if (encoder_name == "boundary_encoder") return "pool_boundary";
    if (encoder_name == "partner_encoder") return "pool_partner";
    if (encoder_name == "traffic_control_encoder") return "pool_traffic";
    return nullptr;
}

// What the policy gave for every row of the wave at one step (one frame of capture_frame's history).
struct PolicyFrame {
    std::vector<float> classes, actions, values, entropies, probs;  // [rows], [rows][2], [rows], [rows], [rows][classes]
    std::vector<uint16_t> observations;                            // [rows][row floats] float16, with observations
    std::vector<std::vector<int16_t>> pools;                       // per pooled encoder: [rows][slots]
};

struct PooledEncoder {
    size_t encoder_idx = 0;
    std::string chunk_name;
    int slot_count = 0;
};

// eval_replay.py queue_replay: the frames of an episode's agents, cut from the history of all rows.
EvalReplayPolicy episode_policy(const std::vector<PolicyFrame> &history, const EvalReplayCapture &capture,
                                int first_row, int class_count, int row_floats, bool observations,
                                std::span<const PooledEncoder> pooled) {
    EvalReplayPolicy replay;
    replay.frame_count = capture.frame_count;
    replay.agent_count = static_cast<int>(capture.scenario.active_agent_indices.size());
    replay.class_count = class_count;
    replay.obs_dim = row_floats;
    if (observations) {
        for (const PooledEncoder &encoder : pooled) replay.pools.push_back({encoder.chunk_name, encoder.slot_count, {}});
    }
    const size_t agents = static_cast<size_t>(replay.agent_count);
    const size_t frames = static_cast<size_t>(replay.frame_count);
    replay.raw_action.reserve(frames * agents);
    replay.clipped_action.reserve(frames * agents * 2);
    replay.value.reserve(frames * agents);
    replay.entropy.reserve(frames * agents);
    replay.policy_probs.reserve(frames * agents * static_cast<size_t>(class_count));
    if (observations) replay.observations.reserve(frames * agents * static_cast<size_t>(row_floats));
    for (size_t frame = 0; frame < frames; ++frame) {
        const PolicyFrame &step = history[frame];
        const size_t first = static_cast<size_t>(first_row);
        const auto slice = [&](const auto &values, size_t width) {
            return std::span(values).subspan(first * width, agents * width);
        };
        std::ranges::copy(slice(step.classes, 1), std::back_inserter(replay.raw_action));
        std::ranges::copy(slice(step.actions, 2), std::back_inserter(replay.clipped_action));
        std::ranges::copy(slice(step.values, 1), std::back_inserter(replay.value));
        std::ranges::copy(slice(step.entropies, 1), std::back_inserter(replay.entropy));
        std::ranges::copy(slice(step.probs, static_cast<size_t>(class_count)), std::back_inserter(replay.policy_probs));
        if (observations) {
            std::ranges::copy(slice(step.observations, static_cast<size_t>(row_floats)),
                              std::back_inserter(replay.observations));
            for (size_t pool_idx = 0; pool_idx < pooled.size(); ++pool_idx) {
                std::ranges::copy(slice(step.pools[pool_idx], static_cast<size_t>(pooled[pool_idx].slot_count)),
                                  std::back_inserter(replay.pools[pool_idx].counts));
            }
        }
    }
    return replay;
}

// Runs jobs(index) for index in [0, count) on up to thread_count threads; rethrows the first failure.
void run_parallel(size_t count, size_t thread_count, const std::function<void(size_t)> &job) {
    thread_count = std::max<size_t>(1, std::min(thread_count, count));
    std::atomic<size_t> next{0};
    std::vector<std::exception_ptr> failures(count);
    auto work = [&] {
        for (size_t index = next++; index < count; index = next++) {
            try {
                job(index);
            } catch (...) {
                failures[index] = std::current_exception();
            }
        }
    };
    {
        std::vector<std::jthread> threads;
        for (size_t thread = 1; thread < thread_count; ++thread) threads.emplace_back(work);
        work();
    }
    for (const std::exception_ptr &failure : failures) {
        if (failure) std::rethrow_exception(failure);
    }
}

}  // namespace

void eval_pool_winner_counts(gpu::Device &device, const Policy &policy, size_t encoder_idx, const float *rows_f32,
                             int rows, const EvalPoolBuffers &buffers) {
    const EncoderShape &encoder = policy.shape.encoders[encoder_idx];
    const EncoderParamOffsets &params =
        policy.layout.networks[static_cast<size_t>(Network::actor)].encoders[encoder_idx];
    SpcObsBlock obs = encoder.obs;
    obs.rows = nullptr;
    obs.rows_f32 = rows_f32;
    obs.row_index = nullptr;
    obs.row_stride = policy.shape.observation.row_float_count;
    const int slot_rows = rows * encoder.obs.slot_count;
    SPC_CUDA(spc_eval_slot_features_f32(device.stream, &obs, rows, buffers.features));
    gpu::linear_forward_f32(device, policy.params + params.w1, policy.params + params.b1, encoder.obs.feature_count,
                            encoder.width, buffers.features, buffers.hidden, slot_rows);
    SPC_CUDA(spc_eval_norm_relu_f32(device.stream, buffers.hidden, slot_rows, encoder.width,
                                    policy.params + params.gamma,
                                    params.beta >= 0 ? policy.params + params.beta : nullptr));
    gpu::linear_forward_f32(device, policy.params + params.w2, policy.params + params.b2, encoder.width, encoder.width,
                            buffers.hidden, buffers.encoded, slot_rows);
    SPC_CUDA(spc_eval_pool_winner_counts(device.stream, buffers.encoded, rows, encoder.obs.slot_count, encoder.width,
                                         buffers.counts));
}

std::vector<EvalReplayEpisode> eval_render_failures(gpu::Device &device, const Policy &policy, const EvalSetup &setup,
                                                    std::span<const EvalReportRow> failures,
                                                    const std::string &pages_dir, bool pin_workers) {
    std::vector<EvalReplayEpisode> rendered;
    if (failures.empty()) return rendered;
    const EvalReplaySettings &settings = setup.replay;
    const std::vector<std::string> map_files = list_map_files(setup.env);
    std::vector<std::pair<int, uint64_t>> pairs;
    for (const EvalReportRow &row : failures) pairs.emplace_back(map_index_of(map_files, row.map_name), row.seed);

    // rl.py _render_eval_failures: the waves and their env
    SimEnvConfig env = setup.env;
    if (settings.capture_observations) env.num_agents = env.max_agents_per_env;  // one scenario per worker
    // The workers of one env batch of the benchmark (all of them with the default vec.batch_size): so the wave's rows
    // fit into the benchmark's inference batch.
    const int configured_workers = setup.workers_per_batch;
    const size_t wave_size = settings.capture_observations
                                 ? std::min({pairs.size(), static_cast<size_t>(configured_workers),
                                             static_cast<size_t>(settings.wave_size)})
                                 : pairs.size();
    const int max_wave_workers = static_cast<int>(std::min<size_t>(static_cast<size_t>(configured_workers), wave_size));
    const int max_pool_rows = max_wave_workers * env.num_agents;
    const int inference_rows = setup.workers_per_batch * setup.env.num_agents;  // the benchmark's batch
    if (max_pool_rows > inference_rows) {
        throw EvalError(std::format("Replay environment batch has {} agents, which exceeds the benchmark's policy batch "
                                    "of {}. Reduce num_agents or the replay worker count.", max_pool_rows,
                                    inference_rows));
    }
    const int64_t agents_per_batch = static_cast<int64_t>(setup.worker_count) * setup.env.num_agents;  // as recorded
    const int classes = policy.shape.sizes.action_count;
    const int row_floats = policy.shape.observation.row_float_count;
    const SpcEvalActionTable table = eval_action_table();
    const int selection = setup.action_selection == EvalActionSelection::mode ? SPC_EVAL_ACTION_MODE
                                                                               : SPC_EVAL_ACTION_MEAN;
    // softmax of the logits outside the autocast: in bfloat16 when the heads compute in bfloat16
    const int round_probs_to_bf16 = policy.shape.design.fp32_heads ? 0 : 1;
    std::vector<PooledEncoder> pooled;
    if (settings.capture_observations) {
        for (size_t encoder_idx = 0; encoder_idx < policy.shape.encoders.size(); ++encoder_idx) {
            const EncoderShape &encoder = policy.shape.encoders[encoder_idx];
            const char *chunk = pool_chunk_name(encoder.name);
            if (chunk != nullptr && encoder.obs.slot_count > 0) pooled.push_back({encoder_idx, chunk, encoder.obs.slot_count});
        }
    }

    // device buffers, once for all waves (src/gpu/device.hpp, memory rule)
    float *device_observations = gpu::device_alloc<float>(device, static_cast<size_t>(inference_rows) * row_floats,
                                                          "replay.observations");
    float *device_actions = gpu::device_alloc<float>(device, static_cast<size_t>(inference_rows) * 2, "replay.actions");
    float *device_probs = gpu::device_alloc<float>(device, static_cast<size_t>(max_pool_rows) * classes, "replay.probs");
    float *device_entropy = gpu::device_alloc<float>(device, static_cast<size_t>(max_pool_rows), "replay.entropy");
    float *device_classes = gpu::device_alloc<float>(device, static_cast<size_t>(max_pool_rows), "replay.classes");
    EvalPoolBuffers pool_buffers;
    if (!pooled.empty()) {
        size_t slot_floats = 0;
        int max_slots = 0;
        for (const PooledEncoder &encoder : pooled) {
            const EncoderShape &shape = policy.shape.encoders[encoder.encoder_idx];
            slot_floats = std::max(slot_floats, static_cast<size_t>(max_pool_rows) * shape.obs.slot_count
                                                    * std::max(shape.width, shape.obs.feature_count));
            max_slots = std::max(max_slots, shape.obs.slot_count);
        }
        pool_buffers.features = gpu::device_alloc<float>(device, slot_floats, "replay.pool_features");
        pool_buffers.hidden = gpu::device_alloc<float>(device, slot_floats, "replay.pool_hidden");
        pool_buffers.encoded = gpu::device_alloc<float>(device, slot_floats, "replay.pool_encoded");
        pool_buffers.counts = gpu::device_alloc<int16_t>(device, static_cast<size_t>(max_pool_rows) * max_slots,
                                                         "replay.pool_counts");
    }
    InferenceWorkspace workspace;
    inference_workspace_create(device, workspace, policy.shape, inference_rows);

    const size_t wave_count = (pairs.size() + wave_size - 1) / wave_size;
    for (size_t wave_idx = 0; wave_idx < wave_count; ++wave_idx) {
        const std::span<const std::pair<int, uint64_t>> wave =
            std::span(pairs).subspan(wave_idx * wave_size, std::min(wave_size, pairs.size() - wave_idx * wave_size));
        const int worker_count = std::min(configured_workers, static_cast<int>(wave.size()));
        const auto wave_start = std::chrono::steady_clock::now();
        const size_t rendered_before = rendered.size();
        // the padding rows are zero for the whole wave, as the reference's torch.zeros of each rollout
        SPC_CUDA(cudaMemsetAsync(device_observations, 0, static_cast<size_t>(inference_rows) * row_floats * sizeof(float),
                                 device.stream));
        std::println("replay pass{}: {} episodes on {} workers", wave_count > 1 ? std::format(" (wave {}/{})",
                     wave_idx + 1, wave_count) : std::string(), wave.size(), worker_count);
        EvalPool *pool = eval_pool_create(env, {.windows = failure_windows(wave, worker_count),
                                                .max_scenarios_per_batch = setup.max_scenarios_per_batch,
                                                .seed = setup.vec_seed,
                                                .workers_per_batch = worker_count,
                                                .pin_workers = pin_workers,
                                                .capture_replay = true});
        try {
            const int pool_rows = eval_pool_batch_agent_count(pool);
            SPC_CHECK(pool_rows <= max_pool_rows, "replay wave of {} rows, {} planned", pool_rows, max_pool_rows);
            SPC_CHECK(eval_pool_observation_layout(pool).row_float_count == row_floats,
                      "the policy reads rows of {} values, the replay workers write {}", row_floats,
                      eval_pool_observation_layout(pool).row_float_count);
            const size_t episode_writers = settings.capture_observations
                                               ? static_cast<size_t>(std::min(worker_count, settings.writer_count))
                                               : static_cast<size_t>(worker_count);
            const std::vector<std::string> &pool_map_files = eval_pool_map_files(pool);
            std::vector<std::string> map_names;
            for (const std::string &map_file : pool_map_files) map_names.push_back(eval_map_name(map_file));
            std::vector<PolicyFrame> history;  // since the start of the env batch (eval_replay.py capture_batch_steps)
            size_t finished = 0;
            eval_pool_reset(pool, setup.train_seed);
            while (true) {
                const EvalBatch batch = eval_pool_recv(pool, 0);
                // the episodes the last step finished: their pages, up to episode_writers at once
                const size_t first_new = rendered.size();
                for (const EvalEpisode &episode : batch.episodes) {
                    SPC_CHECK(episode.replay != nullptr, "a replay pass episode without its capture");
                    EvalReplayEpisode result;
                    result.row = report_row(episode, map_names, agents_per_batch);
                    const int episode_id = static_cast<int>(rendered.size());
                    result.page_path = std::format("{}/{}.html", pages_dir,
                                                   eval_replay_stem(pool_map_files[static_cast<size_t>(episode.map_index)],
                                                                    episode.seed, episode_id));
                    rendered.push_back(std::move(result));
                }
                run_parallel(batch.episodes.size(), episode_writers, [&](size_t index) {
                    const EvalEpisode &episode = batch.episodes[index];
                    const EvalReplayCapture &capture = *episode.replay;
                    const int first_row = episode.worker_index * env.num_agents - batch.first_agent_row
                                          + capture.active_agent_offset;
                    const int agent_count = static_cast<int>(capture.scenario.active_agent_indices.size());
                    if (first_row < 0 || agent_count <= 0 || first_row + agent_count > pool_rows
                        || capture.frame_count > static_cast<int>(history.size())) {
                        throw EvalError("Replay environment metadata is incompatible with the policy history");
                    }
                    EvalReplayPolicy replay = episode_policy(history, capture, first_row, classes, row_floats,
                                                             settings.capture_observations, pooled);
                    if (settings.capture_observations && settings.infracting_observations) {
                        eval_replay_keep_infracting_observations(capture, replay);
                    }
                    const std::vector<uint8_t> payload = eval_replay_compressed(capture, replay, env);
                    const std::string &page_path = rendered[first_new + index].page_path;
                    if (auto written = eval_write_replay_page(page_path, payload); !written) {
                        throw EvalError(std::format("replay page {}: {}", page_path, written.error()));
                    }
                });
                finished += batch.episodes.size();
                if (finished >= wave.size()) break;
                if (static_cast<int>(history.size()) == env.resample_frequency) history.clear();  // a new env batch

                // the step: the wave's rows into the padded batch, the policy on all of it, the outputs of the rows
                SPC_CUDA(cudaMemcpyAsync(device_observations, batch.observations,
                                         static_cast<size_t>(pool_rows) * row_floats * sizeof(float),
                                         cudaMemcpyHostToDevice, device.stream));
                policy_forward_inference_f32(device, policy, workspace, device_observations, nullptr, inference_rows);
                SPC_CUDA(spc_eval_select_actions(device.stream, workspace.logits, inference_rows, selection, table,
                                                 device_actions));
                SPC_CUDA(spc_eval_policy_outputs(device.stream, workspace.logits, pool_rows, round_probs_to_bf16,
                                                 device_probs, device_entropy, device_classes));
                PolicyFrame frame;
                for (const PooledEncoder &pooled_encoder : pooled) {
                    eval_pool_winner_counts(device, policy, pooled_encoder.encoder_idx, device_observations, pool_rows,
                                            pool_buffers);
                    frame.pools.push_back(gpu::device_download(
                        device, pool_buffers.counts, static_cast<size_t>(pool_rows) * pooled_encoder.slot_count));
                }
                frame.actions = gpu::device_download(device, device_actions, static_cast<size_t>(pool_rows) * 2);
                frame.classes = gpu::device_download(device, device_classes, static_cast<size_t>(pool_rows));
                frame.values = gpu::device_download(device, workspace.values, static_cast<size_t>(pool_rows));
                frame.entropies = gpu::device_download(device, device_entropy, static_cast<size_t>(pool_rows));
                frame.probs = gpu::device_download(device, device_probs, static_cast<size_t>(pool_rows) * classes);
                if (settings.capture_observations) {
                    // np.asarray(obs, dtype=np.float16): round to nearest even
                    frame.observations.resize(static_cast<size_t>(pool_rows) * row_floats);
                    for (size_t value = 0; value < frame.observations.size(); ++value) {
                        frame.observations[value] = f32_to_f16_bits(batch.observations[value]);
                    }
                }
                check_actions(frame.actions.data(), pool_rows, setup, 0);
                eval_pool_send(pool, 0, frame.actions.data());
                history.push_back(std::move(frame));
            }
        } catch (...) {
            eval_pool_destroy(pool);
            throw;
        }
        eval_pool_destroy(pool);
        std::println("replay pass: {} pages written in {:.1f} s", rendered.size() - rendered_before,
                     seconds_since(wave_start));
    }
    return rendered;
}

}  // namespace spc
