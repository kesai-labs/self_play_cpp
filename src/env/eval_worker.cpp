#include "env/eval_worker.hpp"

#include "base/check.hpp"

#include <cmath>
#include <algorithm>
#include <cstring>
#include <format>

namespace spc {

namespace {

size_t row_count(const EvalWorker &worker) {
    return static_cast<size_t>(worker.env_config.num_agents);
}

// drive.py _next_eval_batch_size (drive.py:642-651): the rest of the window, capped by max_scenarios_per_batch.
int next_eval_batch_size(const EvalWorker &worker) {
    const int consumed = worker.starting_map_counter - worker.starting_map_init;
    const int remaining = worker.num_eval_scenarios - consumed;
    if (worker.max_scenarios_per_batch && remaining > *worker.max_scenarios_per_batch) {
        return *worker.max_scenarios_per_batch;
    }
    return remaining;
}

// drive.py _create_env_batch (drive.py:461-504) in eval mode: one random_seed draw for my_shared, then one per
// sub-environment in sub-environment order; the scenario counter advances by the scenarios taken.
void create_env_batch(EvalWorker &worker) {
    char error[SIM_ERROR_CAPACITY] = {};
    // the pairs this re-run has played already: a later batch starts behind them (drive.py pair_start)
    const size_t pair_start = static_cast<size_t>(worker.starting_map_counter - worker.starting_map_init);
    const bool exact_pairs = !worker.map_indices.empty();
    const uint64_t shared_seed = numpy_random_seed_63(worker.rng);
    int env_count = 0;
    int maps_consumed = 0;
    if (sim_partition_plan_eval(&worker.env_config, worker.num_maps, shared_seed, worker.starting_map_counter,
                                exact_pairs ? worker.map_indices.data() + pair_start : nullptr,
                                exact_pairs ? static_cast<int>(worker.map_indices.size() - pair_start) : 0,
                                worker.current_num_eval_scenarios, worker.env_config.num_agents,
                                worker.agent_offsets.data(), worker.map_ids.data(), &env_count, &maps_consumed, error,
                                sizeof error) != 0) {
        throw EnvError(std::format("eval worker partition failed: {}", error));
    }
    for (int env_idx = 0; env_idx < env_count; ++env_idx) {
        worker.env_seeds[static_cast<size_t>(env_idx)] =
            exact_pairs ? worker.episode_seeds[pair_start + static_cast<size_t>(env_idx)]
                        : numpy_random_seed_63(worker.rng);
    }
    SimVecEnv *vec_env = sim_vec_env_create_eval(&worker.env_config, worker.map_file_pointers.data(), env_count,
                                                 worker.agent_offsets.data(), worker.map_ids.data(),
                                                 worker.env_seeds.data(), exact_pairs ? 1 : 0, worker.buffers, error,
                                                 sizeof error);
    if (vec_env == nullptr) throw EnvError(std::format("eval worker sub-environment creation failed: {}", error));
    worker.vec_env = vec_env;
    worker.env_count = env_count;
    worker.batch_first_scenario = worker.starting_map_counter;
    worker.starting_map_counter += maps_consumed;
}

// rl.py _require_finite_eval_batch on this worker's observations (the reference checks the whole batch after the
// reset and after every step and names the workers): the rows of the live batch's scenarios.
void check_finite_observations(const EvalWorker &worker, const char *when) {
    const size_t row_floats = static_cast<size_t>(worker.row_float_count);
    const size_t rows = static_cast<size_t>(worker.agent_offsets[static_cast<size_t>(worker.env_count)]);
    const float *values = worker.buffers.observations;
    bool finite = true;
    for (size_t value_idx = 0; value_idx < rows * row_floats; ++value_idx) finite &= std::isfinite(values[value_idx]);
    if (finite) return;
    throw EnvError(std::format("non-finite observations {} in the eval batch of scenarios [{}, {}) (window from {}, {} "
                               "scenarios)", when, worker.batch_first_scenario,
                               worker.batch_first_scenario + worker.env_count, worker.starting_map_init,
                               worker.num_eval_scenarios));
}

}  // namespace

EvalReplayScenario eval_replay_scenario_of(const SimVecEnv *vec_env, int env_idx) {
    SimReplayScenario scenario;
    sim_vec_env_replay_scenario(vec_env, env_idx, &scenario);
    EvalReplayScenario out;
    if (scenario.map_name != nullptr) out.map_name = scenario.map_name;
    if (scenario.scenario_id != nullptr) out.scenario_id = scenario.scenario_id;
    out.num_total_agents = scenario.num_total_agents;
    out.active_agent_indices.assign(scenario.active_agent_indices,
                                    scenario.active_agent_indices + scenario.active_agent_count);
    for (int agent_idx = 0; agent_idx < scenario.num_total_agents; ++agent_idx) {
        SimReplayAgent agent;
        sim_vec_env_replay_agent(vec_env, env_idx, agent_idx, &agent);
        const size_t size = static_cast<size_t>(agent.trajectory_size);
        out.agents.push_back({.mark_as_expert = agent.mark_as_expert,
                              .sim_length = agent.sim_length,
                              .sim_width = agent.sim_width,
                              .log_x = std::vector<float>(agent.log_x, agent.log_x + size),
                              .log_y = std::vector<float>(agent.log_y, agent.log_y + size),
                              .log_heading = std::vector<float>(agent.log_heading, agent.log_heading + size),
                              .log_valid = std::vector<int>(agent.log_valid, agent.log_valid + size)});
    }
    for (int road_idx = 0; road_idx < scenario.num_road_elements; ++road_idx) {
        SimReplayRoad road;
        sim_vec_env_replay_road(vec_env, env_idx, road_idx, &road);
        const size_t count = static_cast<size_t>(road.point_count);
        out.roads.push_back({.type = road.type,
                             .id = road_idx,
                             .x = std::vector<float>(road.x, road.x + count),
                             .y = std::vector<float>(road.y, road.y + count),
                             .z = std::vector<float>(road.z, road.z + count)});
    }
    for (int traffic_idx = 0; traffic_idx < scenario.num_traffic_elements; ++traffic_idx) {
        SimReplayTraffic traffic;
        sim_vec_env_replay_traffic(vec_env, env_idx, traffic_idx, &traffic);
        EvalReplayScenario::Traffic element;
        element.type = traffic.type;
        std::memcpy(element.stop_line, traffic.stop_line, sizeof element.stop_line);
        out.traffic.push_back(element);
    }
    return out;
}

void eval_replay_append_frame(const SimVecEnv *vec_env, int env_idx, EvalReplayCapture &capture) {
    SimReplayFieldCounts fields;
    sim_replay_field_counts(&fields);
    const size_t agents = static_cast<size_t>(capture.agent_capacity);
    const size_t traffic = static_cast<size_t>(capture.traffic_capacity);
    const size_t goal_fields = static_cast<size_t>(capture.goal_slots * fields.goal_xy);
    auto grow = [](auto &values, size_t count) {
        values.resize(values.size() + count);
        return values.data() + values.size() - count;
    };
    float *agent_f32 = grow(capture.agent_f32, agents * static_cast<size_t>(fields.agent_f32));
    int32_t *agent_i32 = grow(capture.agent_i32, agents * static_cast<size_t>(fields.agent_i32));
    float *metrics_f32 = grow(capture.metrics_f32, agents * static_cast<size_t>(fields.metrics_f32));
    int16_t *traffic_i16 = grow(capture.traffic_i16, traffic * static_cast<size_t>(fields.traffic_i16));
    float *goals_f32 = grow(capture.goals_f32, agents * goal_fields);
    float *rewards_f32 = grow(capture.rewards_f32, agents * static_cast<size_t>(fields.reward_f32));
    float *coefs_f32 = grow(capture.coefs_f32, agents * static_cast<size_t>(fields.reward_coefs));
    sim_vec_env_replay_frame(vec_env, env_idx, capture.agent_capacity, capture.traffic_capacity, capture.goal_slots,
                             agent_f32, agent_i32, metrics_f32, traffic_i16, goals_f32, rewards_f32, coefs_f32);
    capture.frame_count += 1;
}

namespace {

// drive.py _initialize_replay_captures, after every reset of a batch: each live scenario's static data and empty
// frame lists.
void initialize_replay_captures(EvalWorker &worker) {
    worker.captures.clear();
    if (!worker.capture_replay) return;
    for (int env_idx = 0; env_idx < worker.env_count; ++env_idx) {
        auto capture = std::make_shared<EvalReplayCapture>();
        capture->scenario = eval_replay_scenario_of(worker.vec_env, env_idx);
        capture->agent_capacity = capture->scenario.num_total_agents;
        capture->traffic_capacity = std::max(static_cast<int>(capture->scenario.traffic.size()), 1);
        capture->goal_slots = worker.env_config.num_goals;
        capture->active_agent_offset = worker.agent_offsets[static_cast<size_t>(env_idx)];
        worker.captures.push_back(std::move(capture));
    }
}

// drive.py _capture_replay_step, at the start of a step: the frame of every live scenario before it steps.
void capture_replay_frames(EvalWorker &worker) {
    for (int env_idx = 0; env_idx < worker.env_count; ++env_idx) {
        eval_replay_append_frame(worker.vec_env, env_idx, *worker.captures[static_cast<size_t>(env_idx)]);
    }
}

// drive.py _build_replay_environment_bundle: the capture of the episode, its frames cut to the episode's length.
std::shared_ptr<const EvalReplayCapture> episode_capture(EvalWorker &worker, int env_slot, float episode_length) {
    std::shared_ptr<EvalReplayCapture> capture = worker.captures.at(static_cast<size_t>(env_slot));
    const int length = static_cast<int>(episode_length);
    if (length <= 0 || length > capture->frame_count) {
        throw EnvError(std::format("replay episode_length={} is incompatible with captured_frame_count={} for "
                                   "env_slot={}", length, capture->frame_count, env_slot));
    }
    if (length < capture->frame_count) {
        SimReplayFieldCounts fields;
        sim_replay_field_counts(&fields);
        const size_t frames = static_cast<size_t>(length);
        const size_t agents = static_cast<size_t>(capture->agent_capacity);
        capture->agent_f32.resize(frames * agents * static_cast<size_t>(fields.agent_f32));
        capture->agent_i32.resize(frames * agents * static_cast<size_t>(fields.agent_i32));
        capture->metrics_f32.resize(frames * agents * static_cast<size_t>(fields.metrics_f32));
        capture->traffic_i16.resize(frames * static_cast<size_t>(capture->traffic_capacity * fields.traffic_i16));
        capture->goals_f32.resize(frames * agents * static_cast<size_t>(capture->goal_slots * fields.goal_xy));
        capture->rewards_f32.resize(frames * agents * static_cast<size_t>(fields.reward_f32));
        capture->coefs_f32.resize(frames * agents * static_cast<size_t>(fields.reward_coefs));
        capture->frame_count = length;
    }
    return capture;
}

// The live batch's finished episodes, read before its sub-environments are closed.
int append_batch_episodes(EvalWorker &worker, std::vector<EvalEpisode> &episodes) {
    const int count = sim_vec_env_episode_logs(worker.vec_env, worker.episode_logs.data(),
                                               static_cast<int>(worker.episode_logs.size()));
    SPC_CHECK(count >= 0, "episode log scratch of {} entries for {} sub-environments", worker.episode_logs.size(),
              worker.env_count);
    for (int log_idx = 0; log_idx < count; ++log_idx) {
        const SimEpisodeLog &log = worker.episode_logs[static_cast<size_t>(log_idx)];
        EvalEpisode episode;
        episode.values = log.values;
        episode.active_agent_count = log.active_agent_count;
        episode.episode_timestep = log.episode_timestep;
        episode.seed = log.seed;
        episode.map_index = worker.map_ids[static_cast<size_t>(log.env_slot)];
        episode.scenario_index = worker.batch_first_scenario + log.env_slot;
        episode.env_slot = log.env_slot;
        static_assert(sizeof episode.scenario_id == sizeof log.scenario_id);
        std::memcpy(episode.scenario_id, log.scenario_id, sizeof episode.scenario_id);
        if (worker.capture_replay) {
            // "episode_length", my_log's sixth key: the episode's steps, as drive.py reads it from the summary
            episode.replay = episode_capture(worker, log.env_slot, log.values.values[5]);
        }
        episodes.push_back(episode);
    }
    return count;
}

}  // namespace

EvalWorker *eval_worker_create(const SimEnvConfig &env_config, std::span<const std::string> map_files,
                               const EvalWindow &window, std::optional<int> max_scenarios_per_batch, uint64_t seed,
                               SimAgentBuffers buffers, bool capture_replay) {
    SPC_CHECK(buffers.observations && buffers.actions && buffers.rewards && buffers.terminals && buffers.truncations
                  && buffers.masks,
              "every agent buffer is required");
    char error[SIM_ERROR_CAPACITY] = {};
    if (sim_validate_env_config(&env_config, error, sizeof error) != 0) throw EnvError(error);
    if (env_config.num_maps < 1 || static_cast<size_t>(env_config.num_maps) > map_files.size()) {
        throw EnvError(std::format("num_maps {} needs 1 to {} map files", env_config.num_maps, map_files.size()));
    }
    if (env_config.resample_frequency <= 0) {
        throw EnvError(std::format("an eval worker needs resample_frequency > 0 (the scenario length), got {}",
                                   env_config.resample_frequency));
    }
    if (window.starting_map < 0 || window.num_eval_scenarios < 1) {
        throw EnvError(std::format("an eval worker needs starting_map >= 0 and at least one scenario, got {} and {}",
                                   window.starting_map, window.num_eval_scenarios));
    }
    if (max_scenarios_per_batch && *max_scenarios_per_batch < 1) {
        throw EnvError(std::format("max_scenarios_per_batch must be positive, got {}", *max_scenarios_per_batch));
    }
    if (window.map_indices.size() != window.episode_seeds.size()
        || (!window.map_indices.empty()
            && window.map_indices.size() < static_cast<size_t>(window.num_eval_scenarios))) {
        throw EnvError(std::format("an eval re-run needs one episode seed per map index and at least "
                                   "num_eval_scenarios of them, got {} maps, {} seeds, {} scenarios",
                                   window.map_indices.size(), window.episode_seeds.size(), window.num_eval_scenarios));
    }

    EvalWorker *worker = new EvalWorker{};
    worker->env_config = env_config;
    worker->map_files.assign(map_files.begin(), map_files.end());
    for (const std::string &path : worker->map_files) worker->map_file_pointers.push_back(path.c_str());
    worker->num_maps = env_config.num_maps;
    worker->max_scenarios_per_batch = max_scenarios_per_batch;
    worker->map_indices = window.map_indices;
    worker->episode_seeds = window.episode_seeds;
    worker->capture_replay = capture_replay;
    worker->rng = numpy_default_rng(seed);
    worker->buffers = buffers;
    worker->row_float_count = observation_layout(env_config).row_float_count;
    worker->starting_map_init = window.starting_map;
    worker->starting_map_counter = window.starting_map;
    worker->num_eval_scenarios = window.num_eval_scenarios;
    worker->current_num_eval_scenarios = next_eval_batch_size(*worker);
    worker->exhausted = false;  // the window holds at least one scenario
    worker->agent_offsets.resize(row_count(*worker) + 1);
    worker->map_ids.resize(row_count(*worker));
    worker->env_seeds.resize(row_count(*worker));
    worker->episode_logs.resize(row_count(*worker));
    try {
        create_env_batch(*worker);
    } catch (...) {
        delete worker;
        throw;
    }
    return worker;
}

void eval_worker_reset(EvalWorker &worker, std::optional<uint64_t> seed) {
    if (seed && worker.map_indices.empty()) {  // drive.py reset: exact episode seeds are not reseeded
        worker.rng = numpy_default_rng(*seed);
        for (int env_idx = 0; env_idx < worker.env_count; ++env_idx) {
            worker.env_seeds[static_cast<size_t>(env_idx)] = numpy_random_seed_63(worker.rng);
        }
        sim_vec_env_reset(worker.vec_env, worker.env_seeds.data());
    } else {
        sim_vec_env_reset(worker.vec_env, nullptr);
    }
    worker.tick = 0;
    std::memset(worker.buffers.truncations, 0, row_count(worker));
    check_finite_observations(worker, "after the reset");
    initialize_replay_captures(worker);
}

int eval_worker_step(EvalWorker &worker, std::vector<EvalEpisode> &episodes) {
    if (worker.exhausted) {
        std::memset(worker.buffers.rewards, 0, row_count(worker) * sizeof(float));
        std::memset(worker.buffers.terminals, 0, row_count(worker));
        std::memset(worker.buffers.truncations, 0, row_count(worker));
        return 0;
    }
    if (worker.capture_replay) capture_replay_frames(worker);  // drive.py step: the frame before the step
    sim_vec_env_step(worker.vec_env);
    worker.tick += 1;
    if (worker.tick % worker.env_config.resample_frequency != 0) {
        check_finite_observations(worker, "after a step");
        return 0;
    }
    worker.tick = 0;
    const int appended = append_batch_episodes(worker, episodes);
    worker.current_num_eval_scenarios = next_eval_batch_size(worker);
    if (worker.current_num_eval_scenarios == 0) {
        worker.exhausted = true;  // the sub-environments stay until destroy, as drive.py keeps c_envs
        return appended;
    }
    sim_vec_env_destroy(worker.vec_env);
    worker.vec_env = nullptr;
    worker.env_count = 0;
    create_env_batch(worker);
    sim_vec_env_reset(worker.vec_env, nullptr);
    std::memset(worker.buffers.truncations, 1, row_count(worker));  // drive.py: truncations[:] = eval_mode
    check_finite_observations(worker, "after the switch to the next batch");
    initialize_replay_captures(worker);
    return appended;
}

void eval_worker_destroy(EvalWorker *worker) {
    if (worker == nullptr) return;
    sim_vec_env_destroy(worker->vec_env);
    delete worker;
}

}  // namespace spc
