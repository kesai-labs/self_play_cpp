// drive_worker.cpp (the Drive object of drive.py): first-episode staggering (test_stagger_first_episode.py), map-load
// failures (test_map_load_failure.py), the resample truncation protocol, and reset semantics.
#include "env/drive_worker.hpp"
#include "env/float16.hpp"
#include "tests/harness/test_harness.hpp"

#include <cmath>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <set>

namespace {

std::string carla_dir() {
    return std::string(SPC_REPO_ROOT) + "/maps/carla";
}

// One worker's buffers.
struct Buffers {
    std::vector<float> observations, actions, rewards;
    std::vector<unsigned char> terminals, truncations, masks;

    explicit Buffers(const SimEnvConfig &config) {
        size_t rows = static_cast<size_t>(config.num_agents);
        observations.assign(rows * static_cast<size_t>(spc::observation_layout(config).row_float_count), 0.0f);
        actions.assign(rows * 2, 0.0f);
        rewards.assign(rows, 0.0f);
        terminals.assign(rows, 0);
        truncations.assign(rows, 0);
        masks.assign(rows, 1);
    }
    SimAgentBuffers view() {
        return SimAgentBuffers{observations.data(), actions.data(), rewards.data(), terminals.data(), truncations.data(),
                               masks.data()};
    }
};

std::vector<std::string> carla_maps() {
    SimEnvConfig config{};
    std::snprintf(config.map_dir, sizeof config.map_dir, "%s", carla_dir().c_str());
    config.num_maps = 8;
    return spc::list_map_files(config);
}

// test_stagger_first_episode.py: 16 single-agent sub-envs on one map, no early termination, no resampling.
constexpr int kScenarioLength = 120;
constexpr int kMinHorizon = 20;
SimEnvConfig stagger_config(bool stagger) {
    SimEnvConfig config{};
    config.num_agents = 16;
    config.min_agents_per_env = 1;
    config.max_agents_per_env = 1;
    config.num_maps = 1;
    config.scenario_length = kScenarioLength;
    config.init_step_min_horizon = kMinHorizon;
    config.resample_frequency = 1000000;
    config.termination_mode = false;
    config.stagger_first_episode = stagger;
    config.preload_map_cache = false;
    return config;
}

// Per agent, the ticks at which it was truncated (zero actions).
std::vector<std::vector<int>> truncation_ticks(uint64_t seed, bool stagger, int tick_count) {
    SimEnvConfig config = stagger_config(stagger);
    Buffers buffers(config);
    spc::DriveWorker *worker = spc::drive_worker_create(config, carla_maps(), seed, std::nullopt, buffers.view());
    spc::drive_worker_reset(*worker, seed);
    std::vector<std::vector<int>> ticks(16);
    SimLogValues log;
    for (int tick = 1; tick <= tick_count; ++tick) {
        spc::drive_worker_step(*worker, &log);
        for (size_t agent = 0; agent < 16; ++agent) {
            if (buffers.truncations[agent]) ticks[agent].push_back(tick);
        }
    }
    spc::drive_worker_destroy(worker);
    return ticks;
}

std::vector<int> first_episode_ends(uint64_t seed, bool stagger) {
    std::vector<int> ends;
    for (const std::vector<int> &agent_ticks : truncation_ticks(seed, stagger, kScenarioLength + 1)) {
        ends.push_back(agent_ticks.empty() ? -1 : agent_ticks.front());
    }
    return ends;
}

std::string creation_error(const SimEnvConfig &config, const std::vector<std::string> &maps) {
    Buffers buffers(config);
    try {
        spc::DriveWorker *worker = spc::drive_worker_create(config, maps, 3, std::nullopt, buffers.view());
        spc::drive_worker_destroy(worker);
    } catch (const spc::EnvError &error) {
        return error.what();
    }
    return {};
}

}  // namespace

TEST_CASE(first_episode_is_staggered_and_later_episodes_are_full_length) {
    std::vector<std::vector<int>> ticks = truncation_ticks(0, true, 2 * kScenarioLength + 2);
    std::set<int> first_ends;
    for (const std::vector<int> &agent_ticks : ticks) {
        REQUIRE(agent_ticks.size() >= 2);
        CHECK(agent_ticks[0] >= kMinHorizon && agent_ticks[0] <= kScenarioLength);
        first_ends.insert(agent_ticks[0]);
        CHECK_EQ(agent_ticks[1], agent_ticks[0] + kScenarioLength + 1);  // one deferred-reset tick, then a full episode
    }
    CHECK(first_ends.size() >= 2);
}

TEST_CASE(flag_off_keeps_full_length_first_episode) {
    CHECK_EQ(first_episode_ends(0, false), std::vector<int>(16, kScenarioLength));
}

TEST_CASE(first_episode_ends_are_deterministic_per_seed) {
    CHECK_EQ(first_episode_ends(7, true), first_episode_ends(7, true));
    CHECK(first_episode_ends(7, true) != first_episode_ends(8, true));
}

TEST_CASE(unloadable_map_raises_on_creation) {
    std::filesystem::path directory = std::filesystem::path(SPC_TEST_OUTPUT_DIR) / "truncated_map";
    std::filesystem::create_directories(directory);
    std::ifstream source(carla_dir() + "/opendrive__Town01.bin", std::ios::binary);
    std::vector<char> bytes((std::istreambuf_iterator<char>(source)), std::istreambuf_iterator<char>());
    std::ofstream(directory / "truncated.bin", std::ios::binary).write(bytes.data(), static_cast<std::streamsize>(bytes.size() / 2));
    std::vector<std::string> maps = {(directory / "truncated.bin").string()};
    for (SimSimulationMode mode : {SIM_SIMULATION_MODE_GIGAFLOW, SIM_SIMULATION_MODE_REPLAY}) {
        SimEnvConfig config{};
        config.num_agents = 8;
        config.min_agents_per_env = 8;
        config.max_agents_per_env = 8;
        config.num_maps = 1;
        config.scenario_length = 50;
        config.termination_mode = false;
        config.stagger_first_episode = false;
        config.preload_map_cache = false;
        config.simulation_mode = mode;
        config.scripted_pedestrian_ratio = 0.0;  // gigaflow only
        std::string error = creation_error(config, maps);
        CHECK(!error.empty());
        test::note(error);
    }
    SimEnvConfig config{};
    config.num_maps = 9;
    CHECK(creation_error(config, carla_maps()).find("num_maps 9") != std::string::npos);
}

// drive.py step: every resample_frequency ticks the rows are truncated and masked, the next step resamples without
// applying actions and clears rewards, terminals and truncations.
TEST_CASE(resampling_is_announced_by_a_truncation_step) {
    SimEnvConfig config = stagger_config(false);
    config.resample_frequency = 5;
    config.num_maps = 8;
    config.min_agents_per_env = 2;
    config.max_agents_per_env = 6;
    Buffers buffers(config);
    spc::DriveWorker *worker = spc::drive_worker_create(config, carla_maps(), 11, std::nullopt, buffers.view());
    spc::drive_worker_reset(*worker, 11);
    SimLogValues log;
    for (int tick = 1; tick <= 4; ++tick) {
        spc::drive_worker_step(*worker, &log);
        CHECK_EQ(buffers.truncations, std::vector<unsigned char>(16, 0));
    }
    spc::drive_worker_step(*worker, &log);  // tick 5: announce
    CHECK_EQ(buffers.truncations, std::vector<unsigned char>(16, 1));
    CHECK_EQ(buffers.masks, std::vector<unsigned char>(16, 0));
    CHECK(worker->resample_pending);
    std::fill(buffers.rewards.begin(), buffers.rewards.end(), 5.0f);
    std::fill(buffers.terminals.begin(), buffers.terminals.end(), 1);
    CHECK(!spc::drive_worker_step(*worker, &log));  // resample: no step, no log
    CHECK(!worker->resample_pending);
    CHECK_EQ(worker->tick, 0);
    CHECK_EQ(buffers.truncations, std::vector<unsigned char>(16, 0));
    CHECK_EQ(buffers.rewards, std::vector<float>(16, 0.0f));
    CHECK_EQ(buffers.terminals, std::vector<unsigned char>(16, 0));
    CHECK(worker->vec_env != nullptr);
    spc::drive_worker_destroy(worker);
}

// The red-light rule reaches the worker's sub-environments, and the new ones a resample creates (not in the
// reference; extensions.red_light_rule): the reference's by default.
TEST_CASE(the_red_light_rule_reaches_the_sub_environments_also_after_a_resample) {
    SimEnvConfig config = stagger_config(false);
    config.resample_frequency = 2;
    config.num_maps = 8;
    Buffers buffers(config);
    spc::DriveWorker *plain = spc::drive_worker_create(config, carla_maps(), 13, std::nullopt, buffers.view());
    CHECK_EQ(sim_vec_env_red_light_rule(plain->vec_env), SIM_RED_LIGHT_RULE_LINES);
    spc::drive_worker_destroy(plain);
    spc::DriveWorker *worker = spc::drive_worker_create(config, carla_maps(), 13, std::nullopt, buffers.view(), nullptr,
                                                        false, std::nullopt, SIM_RED_LIGHT_RULE_LANES);
    spc::drive_worker_reset(*worker, 13);
    CHECK_EQ(sim_vec_env_red_light_rule(worker->vec_env), SIM_RED_LIGHT_RULE_LANES);
    const SimVecEnv *first = worker->vec_env;
    SimLogValues log;
    for (int tick = 1; tick <= 3; ++tick) spc::drive_worker_step(*worker, &log);  // announce at 2, resample at 3
    CHECK(worker->vec_env != first);
    CHECK_EQ(sim_vec_env_red_light_rule(worker->vec_env), SIM_RED_LIGHT_RULE_LANES);
    spc::drive_worker_destroy(worker);
}

// Agents on CARLA's maps at full throttle: they speed, crash and leave the road.
SimEnvConfig throttle_config() {
    SimEnvConfig config = stagger_config(false);
    config.num_agents = 256;
    config.min_agents_per_env = 16;
    config.max_agents_per_env = 64;
    config.num_maps = 8;
    config.scenario_length = 2000;
    config.scripted_pedestrian_ratio = 0.0;
    return config;
}

// env.comfort_ignores_gas (ours; sim/README.md "Gas and the comfort term") through a worker: the drives are the same to the
// bit, and a step's reward is larger by the agent's comfort coefficient where it speeds up by more than 3 m/s^2, and nowhere
// else. Agents with engines of up to 7.5 m/s^2 speed up, corner and brake in turns.
TEST_CASE(without_gas_the_comfort_term_excuses_speeding_up_and_nothing_else) {
    SimEnvConfig config = throttle_config();
    config.accel_scale_random_max = SimOptionalDouble{true, 3.0};
    SimEnvConfig gas_ignored = config;
    gas_ignored.comfort_ignores_gas = true;
    Buffers counted(config), excused(gas_ignored);
    spc::DriveWorker *reference = spc::drive_worker_create(config, carla_maps(), 5, std::nullopt, counted.view());
    spc::DriveWorker *option = spc::drive_worker_create(gas_ignored, carla_maps(), 5, std::nullopt, excused.view());
    spc::drive_worker_reset(*reference, 5);
    spc::drive_worker_reset(*option, 5);
    const size_t row_floats = static_cast<size_t>(spc::observation_layout(config).row_float_count);
    int gas = 0, braking = 0, cornering = 0, wrong = 0;
    double hardest = 0.0;
    SimLogValues log;
    for (int step = 0; step < 200; ++step) {
        const int phase = step % 20;
        for (size_t row = 0; row < 256; ++row) {
            counted.actions[2 * row] = excused.actions[2 * row] = phase < 12 ? 1.0f : phase < 16 ? -1.0f : 0.0f;
            counted.actions[2 * row + 1] = excused.actions[2 * row + 1] = phase >= 10 && phase < 14 ? 1.0f : 0.0f;
        }
        spc::drive_worker_step(*reference, &log);
        spc::drive_worker_step(*option, &log);
        REQUIRE(counted.observations == excused.observations);
        REQUIRE(counted.terminals == excused.terminals && counted.truncations == excused.truncations);
        for (size_t row = 0; row < 256; ++row) {
            if (counted.terminals[row] || counted.truncations[row]) continue;  // the row may show another state than the paid one
            const float *ego = &counted.observations[row * row_floats];
            const double along = 5.0 * static_cast<double>(ego[4]), across = std::fabs(4.0 * static_cast<double>(ego[5]));
            // the agent's coefficient, drawn from [0, 0.1], as the observation shows it (column 11 + 4, in [-1, 1])
            const double coefficient = 0.05 * (static_cast<double>(ego[15]) + 1.0);
            const double difference = static_cast<double>(excused.rewards[row]) - static_cast<double>(counted.rewards[row]);
            if (std::fabs(along - 3.0) > 1e-4) wrong += std::fabs(difference - (along > 3.0 ? coefficient : 0.0)) > 1e-5;
            gas += along > 3.0, braking += along < -3.0, cornering += across > 3.0;
            hardest = std::max(hardest, along);
        }
    }
    CHECK_EQ(wrong, 0);
    test::note(std::format("steps that speed up by more than 3 m/s^2 {} (at most {:.2f}), that brake so {}, that corner so {}", gas,
                           hardest, braking, cornering));
    CHECK(gas > 500 && braking > 50 && cornering > 50 && hardest > 6.0);
    spc::drive_worker_destroy(reference);
    spc::drive_worker_destroy(option);
}

// env.parking_goal_share in self-play: the goal-speed column (11 + 1, 0 to 20 m/s as -1 to 1) shows every agent whether the last
// goal of its set is a parking goal (-1) or counts at any speed (1), drawn for each new set: it changes only where an agent
// reaches a goal or an episode starts. Without the setting it shows goal_speed. Goals a few metres apart on the agents' lanes;
// the second episode is a resample's.
TEST_CASE(parking_goals_are_drawn_for_every_set_and_shown_to_the_policy) {
    for (const double share : {-1.0, 0.0, 0.3, 1.0}) {
        SimEnvConfig config = throttle_config();
        config.resample_frequency = 150;
        config.goal_source = SIM_GOAL_SOURCE_ROUTE;
        config.min_goal_spacing = 5.0;
        config.max_goal_spacing = 15.0;
        if (share >= 0.0) config.parking_goal_share = SimOptionalDouble{true, share};
        Buffers buffers(config);
        spc::DriveWorker *worker = spc::drive_worker_create(config, carla_maps(), 5, std::nullopt, buffers.view());
        spc::drive_worker_reset(*worker, 5);
        const size_t row_floats = static_cast<size_t>(spc::observation_layout(config).row_float_count);
        std::vector<float> shown(256);
        std::vector<char> starts_now(256, 1);
        int starts = 0, parking = 0, other = 0, goals = 0, changed = 0, changed_alone = 0;
        SimLogValues log;
        for (int step = 0; step <= 290; ++step) {
            for (size_t row = 0; row < 256; ++row) {
                const float now = buffers.observations[row * row_floats + 12];
                other += share >= 0.0 ? now != -1.0f && now != 1.0f : std::fabs(now + 0.7f) > 1e-5f;
                const bool goal = buffers.rewards[row] > 0.5f;
                if (starts_now[row]) {
                    ++starts;
                    parking += now == -1.0f;
                } else {
                    goals += goal;
                    changed += now != shown[row];
                    changed_alone += now != shown[row] && !goal;
                }
                shown[row] = now;
                starts_now[row] = buffers.truncations[row] != 0;
            }
            for (size_t row = 0; row < 256; ++row) buffers.actions[2 * row] = step % 20 < 2 ? 0.5f : step % 20 == 19 ? -0.05f : 0.0f;
            spc::drive_worker_step(*worker, &log);
        }
        test::note(std::format("share {}: {} of {} first sets end with a parking goal; {} goals reached, the column changed {} times",
                               share, parking, starts, goals, changed));
        CHECK_EQ(other, 0);
        CHECK_EQ(changed_alone, 0);
        CHECK_EQ(starts, 512);
        CHECK(std::fabs(static_cast<double>(parking) / starts - std::max(share, 0.0)) < (share == 0.3 ? 0.08 : 1e-9));
        CHECK(goals > 20);
        CHECK(share == 0.3 ? changed > 10 : changed == 0);
        spc::drive_worker_destroy(worker);
    }
}

// The red-light rule by lane against the reference's on CARLA's maps (sim/fast_step.h, "Red lights by lane"): two workers
// on the same drives, whose steps check no red light, each asked by its own rule after every step
// (sim_test_check_red_light). By lane counts most of what the line counts, the agents on their light's lanes at once, in
// the same step; and nothing in an episode in which the line has not counted, except for agents so short and fast that
// their footprint jumps over a line in a 0.3 s step: the reference misses those, the rule by lane does not.
TEST_CASE(in_self_play_the_red_light_rule_by_lane_counts_as_the_line_does) {
    SimEnvConfig config{};
    std::snprintf(config.map_dir, sizeof config.map_dir, "%s", carla_dir().c_str());
    config.num_maps = 8;
    config.num_agents = 512;
    config.max_agents_per_env = 64;
    config.scenario_length = 300;
    config.resample_frequency = 1000000;
    config.preload_map_cache = false;
    config.disable_red_light_infractions = true;
    config.collision_behavior = SIM_INFRACTION_BEHAVIOR_IGNORE;
    config.offroad_behavior = SIM_INFRACTION_BEHAVIOR_IGNORE;
    config.stop_sign_behavior = SIM_INFRACTION_BEHAVIOR_IGNORE;
    Buffers buffers[2] = {Buffers(config), Buffers(config)};
    spc::DriveWorker *workers[2];
    for (int rule = 0; rule < 2; ++rule) {
        workers[rule] = spc::drive_worker_create(config, carla_maps(), 19, std::nullopt, buffers[rule].view(), nullptr, false,
                                                 std::nullopt, rule == 0 ? SIM_RED_LIGHT_RULE_LINES : SIM_RED_LIGHT_RULE_LANES);
        spc::drive_worker_reset(*workers[rule], 19);
    }
    struct Counted {
        bool by_line = false, by_lane = false, jumps = false;
    };
    std::vector<std::vector<Counted>> counted(static_cast<size_t>(sim_vec_env_count(workers[0]->vec_env)));
    std::vector<int> last_timestep(counted.size(), -1);
    int by_line = 0, by_lane = 0, same_step = 0, only_by_lane = 0, jumped = 0;
    for (int step = 0; step < 900; ++step) {
        for (size_t row = 0; row < buffers[0].actions.size(); row += 2) {  // full throttle, steering little
            buffers[0].actions[row] = 1.0f;
            buffers[0].actions[row + 1] = 0.1f * std::sin(0.05f * static_cast<float>(step) + static_cast<float>(row));
        }
        buffers[1].actions = buffers[0].actions;
        SimLogValues log;
        for (spc::DriveWorker *worker : workers) spc::drive_worker_step(*worker, &log);
        for (size_t env = 0; env < counted.size(); ++env) {
            const int env_idx = static_cast<int>(env);
            SimTestAgentLights lights;
            sim_test_agent_lights(workers[0]->vec_env, env_idx, 0, &lights);
            if (lights.timestep < last_timestep[env] || counted[env].empty()) {  // a new episode
                counted[env].assign(static_cast<size_t>(sim_vec_env_agent_count(workers[0]->vec_env, env_idx)), Counted{});
            }
            last_timestep[env] = lights.timestep;
            for (size_t agent = 0; agent < counted[env].size(); ++agent) {
                Counted &episode = counted[env][agent];
                SimTestAgentState state;
                sim_test_agent_state(workers[0]->vec_env, env_idx, static_cast<int>(agent), &state);
                episode.jumps |= std::hypot(state.x - state.prev_x, state.y - state.prev_y)  // the footprint's length
                                 > state.length + 1.0f + static_cast<float>(config.red_light_train_front_margin_m);
                const bool line = sim_test_check_red_light(workers[0]->vec_env, env_idx, static_cast<int>(agent)) != 0;
                const bool lane = sim_test_check_red_light(workers[1]->vec_env, env_idx, static_cast<int>(agent)) != 0;
                by_line += line && !episode.by_line;
                by_lane += lane && !episode.by_lane;
                same_step += line && lane && !episode.by_line && !episode.by_lane;
                episode.by_line |= line;
                episode.by_lane |= lane;
                only_by_lane += lane && !episode.by_line && !episode.jumps;
                jumped += lane && !episode.by_line && episode.jumps;
            }
        }
    }
    test::note(std::format("agent-episodes with a red light: {} by line, {} by lane, {} of them in the same step; by lane and not by "
                           "line {}, and {} of agents that jump over lines", by_line, by_lane, same_step, only_by_lane, jumped));
    CHECK(buffers[0].observations == buffers[1].observations);  // the same drives
    CHECK(by_line > 100);
    CHECK_EQ(only_by_lane, 0);
    CHECK(jumped > 0);
    CHECK(by_lane >= 0.7 * by_line);
    CHECK(same_step >= 0.6 * by_line);
    for (spc::DriveWorker *worker : workers) spc::drive_worker_destroy(worker);
}

// drive.py reset: a seed reseeds every sub-env from default_rng(seed); truncations are cleared, rewards and terminals
// keep their values; without a seed the sub-envs continue their own seed streams.
// A worker with a float16 destination writes there, one sub-environment at a time from a scratch they share,
// exactly the halves of the float32 observations a worker without one leaves in its buffer: after seeded and
// unseeded resets, after steps with early terminations, in the step that only announces a resample (nothing is
// rewritten) and after the resample, which creates new sub-environments with other row ranges.
TEST_CASE(a_float16_destination_receives_the_halves_of_the_float32_observations) {
    SimEnvConfig config{};
    std::snprintf(config.map_dir, sizeof config.map_dir, "%s", carla_dir().c_str());
    config.num_maps = 8;
    config.num_agents = 40;
    config.min_agents_per_env = 1;
    config.max_agents_per_env = 7;   // several sub-environments of different sizes
    config.scenario_length = 30;
    config.init_step_min_horizon = 10;
    config.resample_frequency = 9;
    config.preload_map_cache = false;
    const size_t values = static_cast<size_t>(config.num_agents) * static_cast<size_t>(spc::observation_layout(config).row_float_count);

    Buffers exact(config), half(config);
    std::vector<uint16_t> halves(values + 2, 0);
    halves.front() = halves.back() = 0xBEEF;  // guards around the destination
    spc::DriveWorker *exact_worker = spc::drive_worker_create(config, carla_maps(), 5, std::nullopt, exact.view());
    SimAgentBuffers half_view = half.view();
    half_view.observations = nullptr;  // not used with a float16 destination
    spc::DriveWorker *half_worker =
        spc::drive_worker_create(config, carla_maps(), 5, std::nullopt, half_view, halves.data() + 1);
    CHECK(half_worker->observation_scratch != nullptr);
    CHECK(exact_worker->observation_scratch == nullptr);

    std::vector<uint16_t> expected(values);
    int compared = 0, resample_steps = 0;
    auto compare = [&] {
        spc::convert_float32_to_float16(exact.observations.data(), expected.data(), values);
        CHECK_ARRAY_EQ(std::vector<uint16_t>(halves.begin() + 1, halves.end() - 1), expected);
        CHECK_ARRAY_EQ(half.rewards, exact.rewards);
        CHECK_ARRAY_EQ(half.terminals, exact.terminals);
        CHECK_ARRAY_EQ(half.truncations, exact.truncations);
        CHECK_ARRAY_EQ(half.masks, exact.masks);
        ++compared;
    };
    SimLogValues exact_log, half_log;
    auto step = [&](int tick) {
        for (size_t idx = 0; idx < exact.actions.size(); ++idx) {
            exact.actions[idx] = half.actions[idx] = static_cast<float>(static_cast<int>((idx * 7 + static_cast<size_t>(tick) * 13) % 21) - 10) / 10.0f;
        }
        const bool exact_emitted = spc::drive_worker_step(*exact_worker, &exact_log);
        const bool half_emitted = spc::drive_worker_step(*half_worker, &half_log);
        CHECK_EQ(half_emitted, exact_emitted);
        CHECK_EQ(half_worker->resample_pending, exact_worker->resample_pending);
        if (exact_worker->resample_pending) ++resample_steps;
        compare();
    };
    spc::drive_worker_reset(*exact_worker, 11);
    spc::drive_worker_reset(*half_worker, 11);
    compare();
    for (int tick = 1; tick <= 40; ++tick) step(tick);
    spc::drive_worker_reset(*exact_worker, std::nullopt);  // without a seed
    spc::drive_worker_reset(*half_worker, std::nullopt);
    compare();
    for (int tick = 41; tick <= 60; ++tick) step(tick);
    CHECK(resample_steps >= 4);
    CHECK_EQ(compared, 62);
    CHECK_EQ(halves.front(), uint16_t{0xBEEF});
    CHECK_EQ(halves.back(), uint16_t{0xBEEF});
    spc::drive_worker_destroy(exact_worker);
    spc::drive_worker_destroy(half_worker);
}

TEST_CASE(reset_reseeds_only_with_a_seed_and_clears_only_truncations) {
    SimEnvConfig config = stagger_config(true);
    config.num_maps = 8;
    Buffers first(config), second(config);
    spc::DriveWorker *worker_a = spc::drive_worker_create(config, carla_maps(), 21, std::nullopt, first.view());
    spc::DriveWorker *worker_b = spc::drive_worker_create(config, carla_maps(), 21, std::nullopt, second.view());
    spc::drive_worker_reset(*worker_a, 4);
    spc::drive_worker_reset(*worker_b, 4);
    CHECK_ARRAY_EQ(first.observations, second.observations);
    std::fill(first.rewards.begin(), first.rewards.end(), 2.5f);
    std::fill(first.terminals.begin(), first.terminals.end(), 1);
    std::fill(first.truncations.begin(), first.truncations.end(), 1);
    spc::drive_worker_reset(*worker_a, 5);
    CHECK_EQ(first.rewards, std::vector<float>(16, 2.5f));
    CHECK_EQ(first.terminals, std::vector<unsigned char>(16, 1));
    CHECK_EQ(first.truncations, std::vector<unsigned char>(16, 0));
    CHECK(first.observations != second.observations);
    spc::drive_worker_reset(*worker_a, 4);
    CHECK_ARRAY_EQ(first.observations, second.observations);  // the same seed gives the same episode again
    spc::drive_worker_reset(*worker_a, std::nullopt);
    CHECK(first.observations != second.observations);  // the seed stream moved on
    spc::drive_worker_destroy(worker_a);
    spc::drive_worker_destroy(worker_b);
}

TEST_CASE(map_cache_preload_round_trip) {
    SimEnvConfig config{};
    std::vector<std::string> maps = carla_maps();
    config.num_maps = 8;
    int before = sim_map_cache_live_count();
    CHECK_EQ(spc::preload_map_cache(config, maps), before + 8);
    spc::release_map_cache(config, maps);
    CHECK_EQ(sim_map_cache_live_count(), before);
    bool threw = false;
    try {
        spc::release_map_cache(config, maps);
    } catch (const spc::EnvError &) {
        threw = true;
    }
    CHECK(threw);
}
