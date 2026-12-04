// Shared by the log-replay tests: the scenario fixtures in the repository, a scratch directory per test, and the
// reference's replay environment with one policy-controlled vehicle (the ego) per sub-environment, which is what the
// tape environments of log-replay training have to equal.
#pragma once

#include "io/file_util.hpp"
#include "replay/scenario_bin.hpp"
#include "sim/sim_api.h"
#include "tests/harness/test_harness.hpp"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace replay_test {

// The four recorded NuRec scenes (tests/golden/alpasim: 201 frames at 10 Hz, the ego is agent 0 and has a route),
// in sorted order.
inline std::vector<std::string> nurec_scene_paths() {
    std::vector<std::string> paths;
    const std::string directory = std::string(SPC_REPO_ROOT) + "/tests/golden/alpasim";
    for (const auto &entry : std::filesystem::directory_iterator(directory)) {
        const std::string name = entry.path().filename().string();
        if (name.starts_with("nurec__") && name.ends_with(".bin")) paths.push_back(entry.path().string());
    }
    std::sort(paths.begin(), paths.end());
    return paths;
}

// A nuPlan city map without agents (the converter's output of 2026-09-02, no speed-zone section).
inline std::string pittsburgh_map_path() {
    return std::string(SPC_REPO_ROOT) + "/tests/golden/nuplan/nuplan__us-pa-pittsburgh-hazelwood.bin";
}

inline std::string carla_map_path(const char *name) {
    return std::string(SPC_REPO_ROOT) + "/maps/carla/" + name;
}

// An empty directory `name` under this test executable's scratch directory.
inline std::string fresh_directory(const std::string &name) {
    const std::string path = std::string(SPC_TEST_OUTPUT_DIR) + "/" + name;
    std::filesystem::remove_all(path);
    std::filesystem::create_directories(path);
    return path;
}

inline spc::ScenarioBin read_bin(const std::string &path) {
    std::expected<spc::ScenarioBin, std::string> bin = spc::scenario_bin_read(path);
    if (!bin) test::note(bin.error());
    REQUIRE(bin.has_value());
    return std::move(*bin);
}

inline void write_bin(const std::string &path, const spc::ScenarioBin &bin) {
    std::expected<void, std::string> written = spc::scenario_bin_write(path, bin);
    if (!written) test::note(written.error());
    REQUIRE(written.has_value());
}

// The reference's replay of a logged scenario with the ego under the policy and every other agent replayed from its
// log, one row per sub-environment. No randomness beyond the seed's: no first-episode stagger, no reward draws, no
// pose noise, no speed-limit shift (NuRec's maps have no speed zones, which the shift needs). dt must be the
// scenario's log_dt: the reference moves the replayed agents by one log frame per step.
inline SimEnvConfig single_ego_replay_config(int row_count, double dt, int scenario_length) {
    SimEnvConfig config{};
    config.simulation_mode = SIM_SIMULATION_MODE_REPLAY;
    config.control_mode = SIM_CONTROL_MODE_CONTROL_SDC_ONLY;
    config.sdc_controller = SIM_CONTROLLER_POLICY;
    config.non_sdc_controller = SIM_CONTROLLER_REPLAY;
    config.num_agents = row_count;
    config.dt = dt;
    config.scenario_length = scenario_length;
    config.goal_source = SIM_GOAL_SOURCE_ROUTE;
    config.preload_map_cache = false;
    config.stagger_first_episode = false;
    config.reward_randomization = false;
    config.pose_noise_xy_m = 0.0;
    config.pose_noise_yaw_deg = 0.0;
    config.speed_limit_random_prob = 0.0;
    config.scripted_pedestrian_ratio = 0.0;
    config.partner_blindness_prob = 0.0;
    config.partner_blindness_prob_min = 0.0;
    config.phantom_braking_prob = 0.0;
    return config;
}

// The ego keeps driving whatever it hits: no stop at an infraction, no early end of the episode.
inline SimEnvConfig undisturbed_config(int rows, double dt, int scenario_length) {
    SimEnvConfig config = single_ego_replay_config(rows, dt, scenario_length);
    config.collision_behavior = SIM_INFRACTION_BEHAVIOR_IGNORE;
    config.offroad_behavior = SIM_INFRACTION_BEHAVIOR_IGNORE;
    config.traffic_light_behavior = SIM_INFRACTION_BEHAVIOR_IGNORE;
    config.stop_sign_behavior = SIM_INFRACTION_BEHAVIOR_IGNORE;
    config.termination_mode = false;
    return config;
}

// One worker's buffers for config.num_agents rows.
struct Buffers {
    std::vector<float> observations, actions, rewards;
    std::vector<unsigned char> terminals, truncations, masks;
    int row_floats = 0;
    SimAgentBuffers view{};

    explicit Buffers(const SimEnvConfig &config) {
        SimObservationLayout layout;
        sim_observation_layout(&config, &layout);
        row_floats = layout.row_float_count;
        const size_t rows = static_cast<size_t>(config.num_agents);
        observations.assign(rows * static_cast<size_t>(row_floats), 0.0f);
        actions.assign(rows * 2, 0.0f);
        rewards.assign(rows, 0.0f);
        terminals.assign(rows, 0);
        truncations.assign(rows, 0);
        masks.assign(rows, 1);
        view = SimAgentBuffers{observations.data(), actions.data(), rewards.data(), terminals.data(),
                               truncations.data(), masks.data()};
    }
};

// One sub-environment per scenario file, sub-environment i on scenarios[i] with row i and seed seeds[i]; the test
// case ends when the simulator refuses.
inline SimVecEnv *create_reference_replay(const SimEnvConfig &config, const std::vector<std::string> &scenarios,
                                          const std::vector<uint64_t> &seeds, Buffers &buffers) {
    REQUIRE(static_cast<int>(scenarios.size()) == config.num_agents);
    REQUIRE(seeds.size() == scenarios.size());
    std::vector<const char *> paths;
    std::vector<int> offsets, map_ids;
    for (size_t index = 0; index < scenarios.size(); ++index) {
        paths.push_back(scenarios[index].c_str());
        offsets.push_back(static_cast<int>(index));
        map_ids.push_back(static_cast<int>(index));
    }
    offsets.push_back(static_cast<int>(scenarios.size()));
    char error[SIM_ERROR_CAPACITY] = {};
    SimVecEnv *vec = sim_vec_env_create(&config, paths.data(), static_cast<int>(scenarios.size()), offsets.data(),
                                        map_ids.data(), seeds.data(), buffers.view, error, sizeof error);
    if (vec == nullptr) test::note(error);
    REQUIRE(vec != nullptr);
    return vec;
}

// The simulated state of every agent of one sub-environment (sim_vec_env_replay_frame).
struct Frame {
    SimReplayFieldCounts fields{};
    int agent_count = 0;
    std::vector<float> agent_f32;    // x, y, z, heading, length, width, speed, ...
    std::vector<int32_t> agent_i32;  // index, type, valid, active, stopped, removed, ...

    float f32(int agent, int field) const {
        return agent_f32[static_cast<size_t>(agent * fields.agent_f32 + field)];
    }
    int i32(int agent, int field) const {
        return agent_i32[static_cast<size_t>(agent * fields.agent_i32 + field)];
    }
    float x(int agent) const { return f32(agent, 0); }
    float y(int agent) const { return f32(agent, 1); }
    float z(int agent) const { return f32(agent, 2); }
    float heading(int agent) const { return f32(agent, 3); }
    float length(int agent) const { return f32(agent, 4); }
    float width(int agent) const { return f32(agent, 5); }
    int valid(int agent) const { return i32(agent, 2); }
    int stopped(int agent) const { return i32(agent, 4); }
    int removed(int agent) const { return i32(agent, 5); }
};

inline Frame capture(const SimVecEnv *vec, int env_idx) {
    Frame frame;
    sim_replay_field_counts(&frame.fields);
    SimReplayScenario scenario;
    sim_vec_env_replay_scenario(vec, env_idx, &scenario);
    frame.agent_count = scenario.num_total_agents;
    const size_t agents = static_cast<size_t>(frame.agent_count);
    const size_t traffic = static_cast<size_t>(scenario.num_traffic_elements) + 1;
    const int goal_slots = 3;
    frame.agent_f32.resize(agents * static_cast<size_t>(frame.fields.agent_f32));
    frame.agent_i32.resize(agents * static_cast<size_t>(frame.fields.agent_i32));
    std::vector<float> metrics(agents * static_cast<size_t>(frame.fields.metrics_f32));
    std::vector<int16_t> traffic_rows(traffic * static_cast<size_t>(frame.fields.traffic_i16));
    std::vector<float> goals(agents * static_cast<size_t>(goal_slots * frame.fields.goal_xy));
    std::vector<float> rewards(agents * static_cast<size_t>(frame.fields.reward_f32));
    std::vector<float> coefs(agents * static_cast<size_t>(frame.fields.reward_coefs));
    sim_vec_env_replay_frame(vec, env_idx, frame.agent_count, static_cast<int>(traffic), goal_slots,
                             frame.agent_f32.data(), frame.agent_i32.data(), metrics.data(), traffic_rows.data(),
                             goals.data(), rewards.data(), coefs.data());
    return frame;
}

}  // namespace replay_test
