#include "env/tape_worker.hpp"

#include "base/check.hpp"

#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <format>

namespace spc {

namespace {

// As a DriveWorker: a log as soon as any episode ended (drive_worker.cpp, drive.py LOG_MIN_AGENT_EPISODES).
constexpr float kLogMinAgentEpisodes = 1.0f;

std::string_view trimmed(std::string_view text) {
    const size_t first = text.find_first_not_of(" \t");
    if (first == std::string_view::npos) return {};
    return text.substr(first, text.find_last_not_of(" \t") - first + 1);
}

// "nuplan (150000 scenarios), nurec (20000 scenarios)"
std::string dataset_list(const SimReplayStore *store) {
    const SimReplayStoreHeader *header = sim_replay_store_header(store);
    std::string list;
    for (uint32_t dataset_idx = 0; dataset_idx < header->dataset_count; ++dataset_idx) {
        const SimReplayStoreDataset *dataset = sim_replay_store_dataset(store, static_cast<int>(dataset_idx));
        list += std::format("{}{} ({} scenarios)", dataset_idx == 0 ? "" : ", ", dataset->name,
                            dataset->scenario_count);
    }
    return list;
}

[[noreturn]] void refuse_weights(const SimReplayStore *store, std::string_view text, const std::string &reason) {
    throw EnvError(std::format("log-replay dataset weights \"{}\": {}; the store's datasets: {}", text, reason,
                               dataset_list(store)));
}

// A dataset's weight in the draw of an episode's scenario: its scenario count without weights (SimTapeOptions).
double dataset_weight(const ReplaySource &source, uint32_t dataset_idx) {
    if (!source.dataset_weights.empty()) return source.dataset_weights[dataset_idx];
    return static_cast<double>(sim_replay_store_dataset(source.store, static_cast<int>(dataset_idx))->scenario_count);
}

}  // namespace

SimEnvConfig tape_env_config(const SimEnvConfig &env_config, const SimReplayStoreHeader &header) {
    SimEnvConfig config = env_config;
    // what a tape environment is (sim_api.h, "Tape environments")
    config.simulation_mode = SIM_SIMULATION_MODE_REPLAY;
    config.control_mode = SIM_CONTROL_MODE_CONTROL_SDC_ONLY;
    config.sdc_controller = SIM_CONTROLLER_POLICY;
    config.goal_source = SIM_GOAL_SOURCE_ROUTE;
    config.init_step = 0;
    config.scenario_length = static_cast<int>(header.max_frame_count) - 1;
    config.speed_limit_random_prob = 0.0;
    config.partner_blindness_prob = 0.0;
    config.partner_blindness_prob_min = 0.0;
    config.phantom_braking_prob = 0.0;
    config.scripted_pedestrian_ratio = 0.0;
    // replay-mode settings that self-play never reads: the values the tapes were packed and tested with
    config.non_sdc_controller = SIM_CONTROLLER_REPLAY;
    config.non_vehicle_controller = SIM_NON_VEHICLE_CONTROLLER_AUTO;
    config.replay_expert_agents = 1;
    config.init_mode = SIM_INIT_MODE_CREATE_ALL_VALID;
    // a tape worker's scenarios change at every reset and its maps are the source's
    config.resample_frequency = 0;
    config.preload_map_cache = false;
    // the maps' road lists on demand: an ego sees a small part of its map, and NuRec has a map per scene (sim_api.h)
    config.use_neighbor_cache = false;
    return config;
}

std::vector<double> replay_dataset_weights(const SimReplayStore *store, std::string_view text) {
    if (trimmed(text).empty()) return {};
    const SimReplayStoreHeader *header = sim_replay_store_header(store);
    const auto name_of = [&](uint32_t dataset_idx) {
        return std::string_view(sim_replay_store_dataset(store, static_cast<int>(dataset_idx))->name);
    };
    std::vector<double> weights(header->dataset_count, 0.0);
    std::vector<bool> named(header->dataset_count, false);
    double total = 0.0;
    size_t start = 0;
    while (start <= text.size()) {
        size_t end = text.find(',', start);
        if (end == std::string_view::npos) end = text.size();
        const std::string_view entry = trimmed(text.substr(start, end - start));
        start = end + 1;
        const size_t equals = entry.find('=');
        if (equals == std::string_view::npos) {
            refuse_weights(store, text, std::format("\"{}\" is not name=weight", entry));
        }
        const std::string_view name = trimmed(entry.substr(0, equals));
        const std::string_view number = trimmed(entry.substr(equals + 1));
        uint32_t dataset_idx = 0;
        while (dataset_idx < header->dataset_count && name != name_of(dataset_idx)) ++dataset_idx;
        if (dataset_idx == header->dataset_count) {
            refuse_weights(store, text, std::format("the store has no dataset \"{}\"", name));
        }
        if (named[dataset_idx]) refuse_weights(store, text, std::format("\"{}\" is named twice", name));
        double weight = 0.0;
        const std::from_chars_result parsed = std::from_chars(number.data(), number.data() + number.size(), weight);
        if (number.empty() || parsed.ec != std::errc() || parsed.ptr != number.data() + number.size()
            || !std::isfinite(weight) || weight < 0.0) {
            refuse_weights(store, text, std::format("the weight of \"{}\" must be a finite number >= 0, got \"{}\"",
                                                    name, number));
        }
        named[dataset_idx] = true;
        weights[dataset_idx] = weight;
        total += weight;
    }
    for (uint32_t dataset_idx = 0; dataset_idx < header->dataset_count; ++dataset_idx) {
        if (!named[dataset_idx]) {
            refuse_weights(store, text, std::format("the dataset \"{}\" has no weight (0 leaves it out)",
                                                    name_of(dataset_idx)));
        }
    }
    if (!(total > 0.0) || !std::isfinite(total)) refuse_weights(store, text, "one weight must be above 0");
    return weights;
}

ReplaySource *replay_source_open(const SimEnvConfig &env_config, const ReplaySettings &settings) {
    if (trimmed(settings.store_dir).empty()) {
        throw EnvError("log replay needs the directory of a scenario store (store.bin and maps/, written by "
                       "spc_replay_pack)");
    }
    const std::string directory = resolve_resource_path(settings.store_dir);
    ReplaySource *source = new ReplaySource{};
    source->store_path = directory + "/store.bin";
    source->retire_at_route_end = settings.retire_at_route_end;
    source->truncate_at_route_end = settings.truncate_at_route_end;
    source->valid_starts_only = settings.valid_starts_only;
    source->top_speed_covers_log = settings.top_speed_covers_log;
    source->place_all_partners = settings.place_all_partners;
    source->ego_follows_log = settings.ego_follows_log;
    if (settings.red_light_rule != SIM_RED_LIGHT_RULE_LINES && settings.red_light_rule != SIM_RED_LIGHT_RULE_LANES) {
        delete source;
        throw EnvError(std::format("log replay: unknown red-light rule {}", settings.red_light_rule));
    }
    source->red_light_rule = settings.red_light_rule;
    char error[SIM_ERROR_CAPACITY] = {};
    using Clock = std::chrono::steady_clock;
    const auto seconds_since = [](Clock::time_point start) {
        return std::chrono::duration<double>(Clock::now() - start).count();
    };
    Clock::time_point start = Clock::now();
    source->store = sim_replay_store_open(source->store_path.c_str(), error, sizeof error);
    if (source->store == nullptr) {
        delete source;
        throw EnvError(std::format("log-replay store: {}", error));
    }
    try {
        // the settings first: a refusal should not wait for the store's pages
        source->env_config = tape_env_config(env_config, *sim_replay_store_header(source->store));
        if (source->env_config.parking_goal_share.has_value) {
            source->env_config.parking_goal_share.value = settings.parking_goal_share;
        }
        if (settings.min_goal_spacing) source->env_config.min_goal_spacing = *settings.min_goal_spacing;
        if (settings.max_goal_spacing) source->env_config.max_goal_spacing = *settings.max_goal_spacing;
        const double min_spacing = source->env_config.min_goal_spacing;
        const double max_spacing = source->env_config.max_goal_spacing;
        if (!(min_spacing >= 0.0 && max_spacing > 0.0 && min_spacing <= max_spacing)) {
            throw EnvError(std::format("log replay's goal spacing from {} to {} m is no range of distances", min_spacing,
                                       max_spacing));
        }
        source->dataset_weights = replay_dataset_weights(source->store, settings.dataset_weights);
        if (sim_replay_store_populate(source->store, error, sizeof error) != 0) {
            throw EnvError(std::format("log-replay store {}: {}", source->store_path, error));
        }
        source->store_seconds = seconds_since(start);
        start = Clock::now();
        const std::string map_dir = directory + "/maps";
        source->maps = sim_tape_maps_load(&source->env_config, source->store, map_dir.c_str(), error, sizeof error);
        if (source->maps == nullptr) throw EnvError(std::format("log-replay store {}: {}", source->store_path, error));
        source->maps_seconds = seconds_since(start);
    } catch (...) {
        sim_replay_store_close(source->store);
        delete source;
        throw;
    }
    return source;
}

void replay_source_close(ReplaySource *source) {
    if (source == nullptr) return;
    char error[SIM_ERROR_CAPACITY] = {};
    const int released = sim_tape_maps_release(source->maps, error, sizeof error);
    SPC_CHECK(released == 0, "replay_source_close before its tape workers were destroyed: {}", error);
    sim_replay_store_close(source->store);
    delete source;
}

std::string describe_replay_source(const ReplaySource &source) {
    const SimReplayStoreHeader *header = sim_replay_store_header(source.store);
    double total = 0.0;
    for (uint32_t dataset_idx = 0; dataset_idx < header->dataset_count; ++dataset_idx) {
        total += dataset_weight(source, dataset_idx);
    }
    std::string episodes;
    for (uint32_t dataset_idx = 0; dataset_idx < header->dataset_count; ++dataset_idx) {
        const SimReplayStoreDataset *dataset = sim_replay_store_dataset(source.store, static_cast<int>(dataset_idx));
        episodes += std::format("{}{} {:.1f} % ({} scenarios)", dataset_idx == 0 ? "" : ", ", dataset->name,
                                100.0 * dataset_weight(source, dataset_idx) / total, dataset->scenario_count);
    }
    return std::format("store {}: {} scenarios on {} maps; episodes: {}; {} steps of {} s; the goal "
                       "at a route's end: {}; starts: {}; goals {} to {} m apart; red lights: {}{}{}",
                       source.store_path, header->scenario_count, header->map_count, episodes,
                       source.env_config.scenario_length, source.env_config.dt,
                       source.truncate_at_route_end ? "ends the episode as the log's end does, unpaid"
                       : source.retire_at_route_end ? "ends the episode"
                                                    : "given again (the reference)",
                       source.valid_starts_only ? "on the road only" : "every one (the reference)",
                       source.env_config.min_goal_spacing, source.env_config.max_goal_spacing,
                       source.red_light_rule == SIM_RED_LIGHT_RULE_LANES ? "by lane" : "by line (the reference)",
                       source.top_speed_covers_log ? "; the ego's top speed allows what its log drives" : "",
                       source.env_config.parking_goal_share.has_value
                           ? std::format("; the last goal of a set counts at any speed, in {} % of the sets for a standing ego "
                                         "only",
                                         100.0 * source.env_config.parking_goal_share.value)
                           : std::string());
}

std::string describe_replay_source_load(const ReplaySource &source) {
    const SimReplayStoreHeader *header = sim_replay_store_header(source.store);
    return std::format("the store's {:.2f} GB mapped in {:.1f} s, its {} maps loaded in {:.1f} s",
                       1e-9 * static_cast<double>(header->file_bytes), source.store_seconds, header->map_count,
                       source.maps_seconds);
}

TapeWorker *tape_worker_create(const ReplaySource &source, std::optional<uint64_t> seed, SimAgentBuffers buffers,
                               uint16_t *observations_float16, bool reference_observations) {
    SPC_CHECK((buffers.observations || observations_float16) && buffers.actions && buffers.rewards && buffers.terminals
                  && buffers.truncations && buffers.masks,
              "every agent buffer is required");
    TapeWorker *worker = new TapeWorker{};
    worker->source = &source;
    worker->rng = seed ? numpy_default_rng(*seed) : pcg64_from_seed_sequence(seed_sequence_from_os_entropy());
    worker->buffers = buffers;
    worker->observations_float16 = observations_float16;
    worker->observation_scratch = nullptr;
    worker->vec_env = nullptr;
    worker->env_count = source.env_config.num_agents;
    worker->env_seeds.resize(static_cast<size_t>(worker->env_count));
    worker->reported = SimTapeStats{};
    for (uint64_t &env_seed : worker->env_seeds) env_seed = numpy_random_seed_63(worker->rng);
    SimTapeOptions options{};
    options.dataset_weights = source.dataset_weights.empty() ? nullptr : source.dataset_weights.data();
    options.retire_at_route_end = source.retire_at_route_end ? 1 : 0;
    options.truncate_at_route_end = source.truncate_at_route_end ? 1 : 0;
    options.valid_starts_only = source.valid_starts_only ? 1 : 0;
    options.top_speed_covers_log = source.top_speed_covers_log ? 1 : 0;
    options.place_all_partners = source.place_all_partners ? 1 : 0;
    options.ego_follows_log = source.ego_follows_log ? 1 : 0;
    char error[SIM_ERROR_CAPACITY] = {};
    std::string failure;
    worker->vec_env = sim_vec_env_create_tape(&source.env_config, source.store, source.maps, &options,
                                              worker->env_count, worker->env_seeds.data(), buffers, error,
                                              sizeof error);
    if (worker->vec_env == nullptr) {
        failure = std::format("tape worker sub-environment creation failed: {}", error);
    } else if (observations_float16 != nullptr) {
        // one row, 64-byte aligned: every sub-environment has one agent and writes it in turn (drive_worker.hpp,
        // "Float16 transport")
        const size_t row_floats = static_cast<size_t>(observation_layout(source.env_config).row_float_count);
        worker->observation_scratch =
            static_cast<float *>(std::aligned_alloc(64, (row_floats * sizeof(float) + 63) / 64 * 64));
        if (worker->observation_scratch == nullptr) {
            failure = "out of memory allocating a tape worker's observation scratch";
        } else if (sim_vec_env_share_observations(worker->vec_env, worker->observation_scratch, 1, error,
                                                  sizeof error) != 0
                   || sim_vec_env_publish_float16(worker->vec_env, observations_float16, error, sizeof error) != 0) {
            failure = std::format("tape worker float16 observations: {}", error);
        }
    }
    if (!failure.empty()) {
        tape_worker_destroy(worker);
        throw EnvError(failure);
    }
    sim_vec_env_use_reference_observations(worker->vec_env, reference_observations ? 1 : 0);
    sim_vec_env_set_red_light_rule(worker->vec_env, source.red_light_rule);
    return worker;
}

void tape_worker_reset(TapeWorker &worker, std::optional<uint64_t> seed) {
    if (seed) {
        worker.rng = numpy_default_rng(*seed);
        for (uint64_t &env_seed : worker.env_seeds) env_seed = numpy_random_seed_63(worker.rng);
        sim_vec_env_reset(worker.vec_env, worker.env_seeds.data());
    } else {
        sim_vec_env_reset(worker.vec_env, nullptr);
    }
    std::memset(worker.buffers.truncations, 0, static_cast<size_t>(worker.env_count));
}

bool tape_worker_step(TapeWorker &worker, SimLogValues *log, SimTapeStats *step_stats) {
    sim_vec_env_step(worker.vec_env);
    const bool emitted_log = sim_vec_env_log(worker.vec_env, kLogMinAgentEpisodes, log) != 0;
    SimTapeStats now{};
    sim_vec_env_tape_stats(worker.vec_env, &now);
    step_stats->episodes = now.episodes - worker.reported.episodes;
    step_stats->steps = now.steps - worker.reported.steps;
    step_stats->partner_steps = now.partner_steps - worker.reported.partner_steps;
    step_stats->lean_steps = now.lean_steps - worker.reported.lean_steps;
    step_stats->route_ends = now.route_ends - worker.reported.route_ends;
    step_stats->rejected_starts = now.rejected_starts - worker.reported.rejected_starts;
    worker.reported = now;
    return emitted_log;
}

void tape_worker_destroy(TapeWorker *worker) {
    if (worker == nullptr) return;
    sim_vec_env_destroy(worker->vec_env);
    std::free(worker->observation_scratch);
    delete worker;
}

}  // namespace spc
