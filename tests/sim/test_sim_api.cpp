// sim_api.h and sim_env_config.h: the recorded defaults and key order, the enum naming rule, observation layout and
// action tables, the ported validation (test_drive_config.py), the partition (my_shared), sub-environment creation,
// map-load failures (test_map_load_failure.py) and the map cache bookkeeping.
#include "sim/sim_api.h"
#include "tests/env/sim_env_config_text.hpp"
#include "tests/harness/test_harness.hpp"

#include <bit>
#include <cmath>
#include <filesystem>
#include <format>
#include <fstream>
#include <set>
#include <string>
#include <vector>

namespace {

std::string reference_map(const char *name) {
    return std::string(SPC_REPO_ROOT) + "/maps/carla/" + name;
}

bool contains(const std::string &text, const std::string &part) {
    return text.find(part) != std::string::npos;
}

std::string validation_error(const SimEnvConfig &config) {
    char error[SIM_ERROR_CAPACITY] = {};
    return sim_validate_env_config(&config, error, sizeof error) == 0 ? std::string() : std::string(error);
}

// A small, fast config on one carla map.
SimEnvConfig small_config(int num_agents) {
    SimEnvConfig config{};
    config.num_agents = num_agents;
    config.scenario_length = 40;
    config.preload_map_cache = false;
    return config;
}

// One worker's buffers for config.num_agents rows.
struct Buffers {
    std::vector<float> observations, actions, rewards;
    std::vector<unsigned char> terminals, truncations, masks;
    SimAgentBuffers view{};

    explicit Buffers(const SimEnvConfig &config) {
        SimObservationLayout layout;
        sim_observation_layout(&config, &layout);
        size_t rows = static_cast<size_t>(config.num_agents);
        observations.assign(rows * static_cast<size_t>(layout.row_float_count), 0.0f);
        actions.assign(rows * 2, 0.0f);
        rewards.assign(rows, 0.0f);
        terminals.assign(rows, 0);
        truncations.assign(rows, 0);
        masks.assign(rows, 1);
        view = SimAgentBuffers{observations.data(), actions.data(), rewards.data(), terminals.data(),
                               truncations.data(), masks.data()};
    }
};

// Partition with seed, then create the sub-envs; NULL on failure (error in *error).
SimVecEnv *create_vec_env(const SimEnvConfig &config, const std::vector<std::string> &maps, uint64_t seed,
                          Buffers &buffers, std::string *error) {
    std::vector<const char *> map_pointers;
    for (const std::string &path : maps) map_pointers.push_back(path.c_str());
    std::vector<int> offsets(static_cast<size_t>(config.num_agents) + 1), map_ids(static_cast<size_t>(config.num_agents));
    int env_count = 0, maps_consumed = 0;
    char message[SIM_ERROR_CAPACITY] = {};
    if (sim_partition_plan(&config, map_pointers.data(), static_cast<int>(maps.size()), seed, config.num_agents,
                           offsets.data(), map_ids.data(), &env_count, &maps_consumed, message, sizeof message) != 0) {
        *error = message;
        return nullptr;
    }
    std::vector<uint64_t> seeds;
    for (int env_idx = 0; env_idx < env_count; ++env_idx) seeds.push_back(seed * 1000 + static_cast<uint64_t>(env_idx));
    SimVecEnv *vec = sim_vec_env_create(&config, map_pointers.data(), env_count, offsets.data(), map_ids.data(),
                                        seeds.data(), buffers.view, message, sizeof message);
    if (vec == nullptr) *error = message;
    return vec;
}

// create_vec_env through sim_vec_env_create_cosim.
SimVecEnv *create_cosim_vec_env(const SimEnvConfig &config, const std::vector<std::string> &maps, uint64_t seed,
                                const SimCosimSettings &cosim, Buffers &buffers, std::string *error) {
    std::vector<const char *> map_pointers;
    for (const std::string &path : maps) map_pointers.push_back(path.c_str());
    std::vector<int> offsets(static_cast<size_t>(config.num_agents) + 1), map_ids(static_cast<size_t>(config.num_agents));
    int env_count = 0, maps_consumed = 0;
    char message[SIM_ERROR_CAPACITY] = {};
    if (sim_partition_plan(&config, map_pointers.data(), static_cast<int>(maps.size()), seed, config.num_agents,
                           offsets.data(), map_ids.data(), &env_count, &maps_consumed, message, sizeof message) != 0) {
        *error = message;
        return nullptr;
    }
    std::vector<uint64_t> seeds;
    for (int env_idx = 0; env_idx < env_count; ++env_idx) seeds.push_back(seed * 1000 + static_cast<uint64_t>(env_idx));
    SimVecEnv *vec = sim_vec_env_create_cosim(&config, &cosim, map_pointers.data(), env_count, offsets.data(),
                                              map_ids.data(), seeds.data(), buffers.view, message, sizeof message);
    if (vec == nullptr) *error = message;
    return vec;
}

// The C_acc coefficients (constants.h REWARD_COEF_ACC) of the first sub-environment's agents, from the replay frame;
// agents without coefficients (0) are left out.
std::vector<float> c_acc_coefficients(const SimVecEnv *vec, int num_goals) {
    constexpr int kRewardCoefAcc = 16;
    SimReplayFieldCounts counts{};
    sim_replay_field_counts(&counts);
    const int agents = 64;
    std::vector<float> agent_f32(static_cast<size_t>(agents * counts.agent_f32));
    std::vector<int32_t> agent_i32(static_cast<size_t>(agents * counts.agent_i32));
    std::vector<float> metrics_f32(static_cast<size_t>(agents * counts.metrics_f32));
    std::vector<int16_t> traffic_i16(static_cast<size_t>(counts.traffic_i16));
    std::vector<float> goals_f32(static_cast<size_t>(agents * num_goals * counts.goal_xy));
    std::vector<float> rewards_f32(static_cast<size_t>(agents * counts.reward_f32));
    std::vector<float> coefs_f32(static_cast<size_t>(agents * counts.reward_coefs));
    sim_vec_env_replay_frame(vec, 0, agents, 1, num_goals, agent_f32.data(), agent_i32.data(), metrics_f32.data(),
                             traffic_i16.data(), goals_f32.data(), rewards_f32.data(), coefs_f32.data());
    std::vector<float> c_acc;
    for (int agent = 0; agent < agents; ++agent) {
        const float value = coefs_f32[static_cast<size_t>(agent * counts.reward_coefs + kRewardCoefAcc)];
        if (value != 0.0f) c_acc.push_back(value);
    }
    return c_acc;
}

std::string output_dir(const char *name) {
    std::string path = std::string(SPC_TEST_OUTPUT_DIR) + "/" + name;
    std::filesystem::create_directories(path);
    return path;
}

std::vector<char> read_bytes(const std::string &path) {
    std::ifstream file(path, std::ios::binary);
    return std::vector<char>((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
}

void write_bytes(const std::string &path, const std::vector<char> &bytes) {
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    file.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

template <class Field>
bool same_field(const Field &a, const Field &b) {
    if constexpr (std::is_same_v<Field, SimOptionalDouble>) {
        return a.has_value == b.has_value && (!a.has_value || std::bit_cast<uint64_t>(a.value) == std::bit_cast<uint64_t>(b.value));
    } else if constexpr (std::is_same_v<Field, double>) {
        return std::bit_cast<uint64_t>(a) == std::bit_cast<uint64_t>(b);
    } else if constexpr (std::is_array_v<Field>) {
        return std::strcmp(a, b) == 0;
    } else {
        return a == b;
    }
}

}  // namespace

// The golden tests/golden/sim/env_yaml_defaults.txt records SimEnvConfig's fields: key, type and default of every
// field in declaration order, so a changed default and a new, moved or removed field show as a difference. Until
// 2026-11-26 it was the env section of the reference's opengigaflow.yaml (sim_env_config.h rule: one field per YAML
// key, same order, YAML default), whose map_dir named the reference's folder of the same training set. In the golden
// update mode this test writes the file from the struct's defaults.
TEST_CASE(env_config_fields_match_the_recorded_keys_order_and_defaults) {
    const std::string golden_path = golden::sim_golden_path("env_yaml_defaults.txt");
    if (test::updating_goldens()) {
        std::string text = "# defaults of SimEnvConfig (sim/sim_env_config.h) in declaration order: <key> <type> <value>; "
                           "floats as C99 hex; written by test_sim_api in its golden update mode "
                           "(tools/regenerate_goldens.sh)\n";
        for (const golden::FieldText &field : golden::env_field_texts(SimEnvConfig{})) {
            text += std::format("{} {} {}\n", field.key, field.type, field.value);
        }
        test::write_golden_file(golden_path, text);
    }
    std::vector<std::vector<std::string>> recorded = golden::read_token_lines(golden_path);
    const SimEnvConfig defaults{};
    size_t field_idx = 0;
    template for (constexpr std::meta::info member : std::define_static_array(
                      std::meta::nonstatic_data_members_of(^^SimEnvConfig, std::meta::access_context::unchecked()))) {
        REQUIRE(field_idx < recorded.size());
        const std::vector<std::string> &line = recorded[field_idx];
        CHECK_EQ(std::string(std::meta::identifier_of(member)), line[0]);
        SimEnvConfig expected{};
        golden::set_env_field(expected, line[0], line[1], line.size() > 2 ? line[2] : std::string());
        if (!CHECK(same_field(defaults.[:member:], expected.[:member:]))) test::note("default differs: " + line[0]);
        ++field_idx;
    }
    CHECK_EQ(field_idx, recorded.size());
}

// Every enum option of the YAML maps to an enumerator by the prefix rule, and every enumerator follows it.
TEST_CASE(enum_options_follow_the_prefix_rule) {
    std::set<std::string> options;
    template for (constexpr std::meta::info member : std::define_static_array(
                      std::meta::nonstatic_data_members_of(^^SimEnvConfig, std::meta::access_context::unchecked()))) {
        constexpr std::meta::info type = std::meta::dealias(std::meta::type_of(member));
        if constexpr (std::meta::is_enum_type(type)) {
            template for (constexpr std::meta::info enumerator : std::define_static_array(std::meta::enumerators_of(type))) {
                options.insert(std::string(std::meta::identifier_of(member)) + "=" +
                               golden::sim_enum_option_text(std::meta::identifier_of(type), std::meta::identifier_of(enumerator)));
            }
        }
    }
    for (const char *expected : {"simulation_mode=gigaflow", "simulation_mode=replay", "collision_behavior=stop",
                                 "control_mode=control_vehicles", "control_mode=control_sdc_only",
                                 "init_mode=create_controllable_types", "non_vehicle_controller=auto",
                                 "sdc_controller=pdm", "goal_regen_mode=rolling", "goal_source=gt_map"}) {
        CHECK(options.contains(expected));
    }
    SimControlMode control_mode{};
    CHECK(golden::parse_sim_enum("control_sdc_only", control_mode) && control_mode == SIM_CONTROL_MODE_CONTROL_SDC_ONLY);
    CHECK(!golden::parse_sim_enum("sdc_only", control_mode));
}

TEST_CASE(default_observation_layout_is_824_floats) {
    SimEnvConfig config{};
    SimObservationLayout layout;
    sim_observation_layout(&config, &layout);
    CHECK_EQ(layout.ego_feature_count, 11);
    CHECK_EQ(layout.reward_coefficient_count, 18);
    CHECK_EQ(layout.goal_feature_count, 9);
    CHECK_EQ(layout.context_feature_count, 27);
    CHECK_EQ(layout.partner_slot_count, 20);
    CHECK_EQ(layout.partner_feature_count, 11);
    CHECK_EQ(layout.lane_slot_count, 35);  // int(70 * (1 - 0.5))
    CHECK_EQ(layout.lane_feature_count, 10);
    CHECK_EQ(layout.boundary_slot_count, 30);  // int(50 * (1 - 0.4)) = int(30.000000000000004)
    CHECK_EQ(layout.boundary_feature_count, 6);
    CHECK_EQ(layout.traffic_control_slot_count, 4);
    CHECK_EQ(layout.traffic_control_feature_count, 8);
    CHECK_EQ(layout.traffic_control_type_count, 4);
    CHECK_EQ(layout.traffic_control_state_count, 5);
    CHECK_EQ(layout.valid_count_feature_count, 4);
    CHECK_EQ(layout.row_float_count, 824);
}

// test_drive_config.py test_yellow_remaining_obs_widens_traffic_control_rows, plus the other derived blocks.
TEST_CASE(layout_follows_the_config) {
    SimEnvConfig config{};
    SimObservationLayout with_yellow, without_yellow, plain;
    sim_observation_layout(&config, &with_yellow);
    config.obs_traffic_light_yellow_remaining = false;
    sim_observation_layout(&config, &without_yellow);
    CHECK_EQ(with_yellow.traffic_control_feature_count, without_yellow.traffic_control_feature_count + 1);
    CHECK_EQ(with_yellow.row_float_count - without_yellow.row_float_count, 4);
    config.reward_conditioning = false;
    config.num_goals = 5;
    config.obs_dropout_lane = 0.0;
    config.obs_slots_partners_n = 0;
    sim_observation_layout(&config, &plain);
    CHECK_EQ(plain.context_feature_count, 15);
    CHECK_EQ(plain.lane_slot_count, 70);
    CHECK_EQ(plain.row_float_count, 11 + 15 + 70 * 10 + 30 * 6 + 4 * 7 + 4);
}

TEST_CASE(action_tables_come_from_the_simulator) {
    int long_count = 0, lat_count = 0;
    const float *jerk_long = sim_jerk_long_values(&long_count);
    const float *jerk_lat = sim_jerk_lat_values(&lat_count);
    CHECK_EQ(std::vector<float>(jerk_long, jerk_long + long_count), (std::vector<float>{-15.0f, -4.0f, 0.0f, 4.0f}));
    CHECK_EQ(std::vector<float>(jerk_lat, jerk_lat + lat_count), (std::vector<float>{-4.0f, 0.0f, 4.0f}));
    CHECK_EQ(sim_action_float_count(), 2);
    SimEnvConfig config{};
    REQUIRE(sim_discrete_action_count(&config) == 12);
    CHECK_EQ(sim_jerk_lat_scale(&config), 4.0f);
    std::vector<float> table(24);
    sim_discrete_action_table(&config, table.data());
    // class k = long_idx * 3 + lat_idx; long -4 -> -4 / 15 in float32 (torch.where(a < 0, a / -a[0], a / a[-1]))
    std::vector<float> expected;
    for (float long_value : {-1.0f, -4.0f / 15.0f, 0.0f, 1.0f}) {
        for (float lat_value : {-1.0f, 0.0f, 1.0f}) {
            expected.push_back(long_value);
            expected.push_back(lat_value);
        }
    }
    CHECK_ARRAY_EQ(table, expected);
    std::vector<float> jerks(24);
    sim_discrete_action_jerks(&config, jerks.data());
    for (size_t k = 0; k < 12; ++k) {
        CHECK_EQ(jerks[2 * k], jerk_long[k / 3]);
        CHECK_EQ(jerks[2 * k + 1], jerk_lat[k % 3]);
    }
}

// env.swerve_jerk_mps3 (ours, sim/README.md "The car's options"): the reference's 12 classes keep their jerks and their
// places, four swerves stand behind them, and a lateral action of 1 is the swerves' jerk.
TEST_CASE(the_swerves_are_four_classes_behind_the_references) {
    SimEnvConfig config{};
    std::vector<float> reference(24), jerks(2 * SIM_DISCRETE_ACTIONS_MAX), table(2 * SIM_DISCRETE_ACTIONS_MAX);
    sim_discrete_action_jerks(&config, reference.data());
    config.swerve_jerk_mps3 = {true, 15.0};
    CHECK(validation_error(config).empty());
    REQUIRE(sim_discrete_action_count(&config) == 16);
    CHECK_EQ(sim_jerk_lat_scale(&config), 15.0f);
    sim_discrete_action_jerks(&config, jerks.data());
    CHECK_ARRAY_EQ(std::vector<float>(jerks.begin(), jerks.begin() + 24), reference);
    CHECK_ARRAY_EQ(std::vector<float>(jerks.begin() + 24, jerks.end()),
                   (std::vector<float>{-15.0f, -15.0f, -15.0f, 15.0f, 0.0f, -15.0f, 0.0f, 15.0f}));
    sim_discrete_action_table(&config, table.data());
    for (size_t k = 0; k < 16; ++k) {
        CHECK_EQ(table[2 * k], jerks[2 * k] < 0.0f ? jerks[2 * k] / 15.0f : jerks[2 * k] / 4.0f);
        CHECK_EQ(table[2 * k + 1], jerks[2 * k + 1] / 15.0f);
    }
}

TEST_CASE(default_config_is_valid) {
    SimEnvConfig config{};
    CHECK_EQ(validation_error(config), std::string());
}

// test_drive_config.py test_speed_limit_randomization_validation / test_conditioning_speed_scale_validation, and the
// other Drive constructor and binding checks.
TEST_CASE(validation_rejects_what_the_reference_rejects) {
    struct Case {
        void (*edit)(SimEnvConfig &);
        const char *expected_text;
    };
    static const char *const human_pose_radii_message =
        "human_pose_reward_radius_m and human_pose_reward_along_radius_m must be finite and > 0";
    const Case cases[] = {
        {[](SimEnvConfig &c) { c.speed_limit_random_prob = 1.5; }, "speed_limit_random_prob"},
        {[](SimEnvConfig &c) { c.speed_limit_random_delta_mps = -1.0; }, "speed_limit_random_delta_mps"},
        {[](SimEnvConfig &c) { c.speed_limit_random_min_mps = 20.0; c.speed_limit_random_max_mps = 10.0; }, "min <= max"},
        {[](SimEnvConfig &c) { c.conditioning_speed_scale = 0.9; }, "conditioning_speed_scale"},
        {[](SimEnvConfig &c) { c.brake_limit_random_max_mps2 = {true, 5.0}; }, "brake_limit_random_max_mps2"},
        {[](SimEnvConfig &c) { c.brake_limit_random_max_mps2 = {true, 20.5}; }, "brake_limit_random_max_mps2"},
        {[](SimEnvConfig &c) { c.accel_scale_random_max = {true, 1.5}; }, "accel_scale_random_max"},
        {[](SimEnvConfig &c) { c.accel_scale_random_max = {true, 4.5}; }, "accel_scale_random_max"},
        {[](SimEnvConfig &c) { c.steer_limit_random_max_rad = {true, 0.55}; },
         "steer_limit_random_max_rad must be null or above 0.55 and at most 1.2"},
        {[](SimEnvConfig &c) { c.steer_limit_random_max_rad = {true, 1.3}; }, "steer_limit_random_max_rad"},
        {[](SimEnvConfig &c) { c.lateral_limit_random_max_mps2 = {true, 4.0}; }, "lateral_limit_random_max_mps2"},
        {[](SimEnvConfig &c) { c.swerve_jerk_mps3 = {true, 4.0}; }, "swerve_jerk_mps3"},
        {[](SimEnvConfig &c) { c.grip_circle = true; }, "grip_circle needs brake_limit_random_max_mps2"},
        {[](SimEnvConfig &c) { c.rear_axle_random_max_ratio = {true, 0.28}; }, "rear_axle_random_max_ratio"},
        {[](SimEnvConfig &c) { c.understeer_random_max_s2pm2 = {true, 0.02}; }, "understeer_random_max_s2pm2"},
        {[](SimEnvConfig &c) { c.steer_lag_random_max_s = {true, 0.0}; }, "steer_lag_random_max_s"},
        {[](SimEnvConfig &c) { c.accel_lag_random_max_s = {true, 1.1}; }, "accel_lag_random_max_s"},
        {[](SimEnvConfig &c) { c.steer_offset_random_max_rad = {true, -0.1}; }, "steer_offset_random_max_rad"},
        {[](SimEnvConfig &c) { c.wreck_clear_share = -0.1; }, "wreck_clear_share must be in [0, 1]"},
        {[](SimEnvConfig &c) { c.wreck_clear_share = 1.1; }, "wreck_clear_share must be in [0, 1]"},
        {[](SimEnvConfig &c) { c.init_step_min_horizon = 0; }, "stagger_first_episode"},
        {[](SimEnvConfig &c) { c.init_step_min_horizon = c.scenario_length + 1; }, "stagger_first_episode"},
        {[](SimEnvConfig &c) { c.spawn_lateral_offset_max_frac = 1.5; }, "spawn_lateral_offset_max_frac"},
        {[](SimEnvConfig &c) { c.spawn_heading_max_deg = 181.0; }, "spawn_heading_max_deg"},
        {[](SimEnvConfig &c) { c.pose_noise_xy_m = -0.1; }, "pose noise"},
        {[](SimEnvConfig &c) { c.traffic_light_green_min_s = 11.0; }, "traffic light cycle"},
        {[](SimEnvConfig &c) { c.traffic_light_yellow_max_s = 1.0; }, "traffic light cycle"},
        {[](SimEnvConfig &c) { c.replay_expert_agents = 2; }, "replay_expert_agents"},
        {[](SimEnvConfig &c) { c.use_map_cache = false; }, "preload_map_cache requires use_map_cache"},
        {[](SimEnvConfig &c) { c.scripted_pedestrian_ratio = -1.0; }, "scripted_pedestrian_ratio"},
        {[](SimEnvConfig &c) { c.simulation_mode = SIM_SIMULATION_MODE_REPLAY; }, "scripted_pedestrian_ratio > 0"},
        {[](SimEnvConfig &c) { c.sdc_controller = SIM_CONTROLLER_PDM; }, "pdm controller"},
        {[](SimEnvConfig &c) { c.obs_norm_speed_mps = 0.0; }, "obs_norm_speed_mps"},
        {[](SimEnvConfig &c) { c.obs_lane_width_clip_min_m = 5.0; c.obs_lane_width_clip_max_m = 4.0; }, "obs_lane_width_clip"},
        {[](SimEnvConfig &c) { c.obs_dropout_lane = 1.5; }, "obs_dropout_lane"},
        {[](SimEnvConfig &c) { c.obs_slots_lane_n = -1; }, "obs_slots_lane_n"},
        {[](SimEnvConfig &c) { c.min_agents_per_env = 200; }, "min_agents_per_env must be <= max_agents_per_env"},
        {[](SimEnvConfig &c) { c.num_agents = 0; }, "num_agents must be >= min_agents_per_env"},
        {[](SimEnvConfig &c) { c.num_goals = 21; }, "num_goals"},
        {[](SimEnvConfig &c) { c.goal_heading_max_deg = 200.0; }, "goal_heading_max_deg"},
        {[](SimEnvConfig &c) { c.partner_blindness_prob_min = 0.5; }, "partner_blindness_prob_min"},
        {[](SimEnvConfig &c) { c.max_speed_mps = SimOptionalDouble{true, -1.0}; }, "max_speed_mps"},
        {[](SimEnvConfig &c) { c.parking_goal_share = SimOptionalDouble{true, -0.1}; }, "parking_goal_share"},
        {[](SimEnvConfig &c) { c.goal_source = static_cast<SimGoalSource>(9); }, "enum"},
        {[](SimEnvConfig &c) { c.carl_share_length_m = -1.0; }, "carl_share_length_m must be finite and >= 0"},
        {[](SimEnvConfig &c) { c.human_pose_reward = -0.001; }, "human_pose_reward must be finite and >= 0"},
        {[](SimEnvConfig &c) { c.human_pose_reward = INFINITY; }, "human_pose_reward must be finite and >= 0"},
        {[](SimEnvConfig &c) { c.human_pose_reward_radius_m = 0.0; }, human_pose_radii_message},
        {[](SimEnvConfig &c) { c.human_pose_reward_radius_m = NAN; }, human_pose_radii_message},
        {[](SimEnvConfig &c) { c.human_pose_reward_along_radius_m = -2.0; }, human_pose_radii_message},
        {[](SimEnvConfig &c) { c.human_pose_reward_along_radius_m = INFINITY; }, human_pose_radii_message},
    };
    for (const Case &test_case : cases) {
        SimEnvConfig config{};
        test_case.edit(config);
        std::string error = validation_error(config);
        if (!CHECK(contains(error, test_case.expected_text))) {
            test::note(std::format("expected '{}' in '{}'", test_case.expected_text, error));
        }
    }
}

// drive.py _scripted_pedestrian_slots: int(ceil(round(ratio * agents, 6))).
TEST_CASE(scripted_pedestrian_slots_round_like_python) {
    SimEnvConfig config{};
    CHECK_EQ(sim_scripted_pedestrian_slots(&config, 1), 1);
    CHECK_EQ(sim_scripted_pedestrian_slots(&config, 7), 3);    // ceil(2.1)
    CHECK_EQ(sim_scripted_pedestrian_slots(&config, 10), 3);   // 0.3 * 10 = 3.0000000000000004 -> round -> 3
    CHECK_EQ(sim_scripted_pedestrian_slots(&config, 20), 6);
    CHECK_EQ(sim_scripted_pedestrian_slots(&config, 150), 45);
    config.scripted_pedestrian_ratio = 0.0;
    CHECK_EQ(sim_scripted_pedestrian_slots(&config, 150), 0);
}

TEST_CASE(log_keys_follow_my_log) {
    CHECK_EQ(sim_log_key_count(0), 32);
    CHECK_EQ(sim_log_key_count(1), 40);
    CHECK_EQ(std::string(sim_log_key_name(0)), "n");
    CHECK_EQ(std::string(sim_log_key_name(18)), "total_distance_travelled_sum");
    CHECK_EQ(std::string(sim_log_key_name(31)), "reward_components/overspeed");
    CHECK_EQ(std::string(sim_log_key_name(39)), "multi_lane_score");
    // ours: the reward_mode carl keys behind the eval-only ones (sim_api.h)
    CHECK_EQ(std::string(sim_log_key_name(40)), "carl/lane_center_share");
    CHECK_EQ(std::string(sim_log_key_name(43)), "carl/reverse_share");
    // ours: human_pose_reward's two keys behind those, the last of the capacity
    CHECK_EQ(SIM_LOG_KEY_CAPACITY, 46);
    CHECK_EQ(std::string(sim_log_key_name(44)), "reward_components/human_pose");
    CHECK_EQ(std::string(sim_log_key_name(45)), "human_pose_share");
    CHECK(sim_log_key_name(SIM_LOG_KEY_CAPACITY) == nullptr);
}

// reward_mode carl (ours): the value head's columns at the end of the row; none in the reference's mode
TEST_CASE(the_carl_reward_mode_adds_the_value_head_columns_to_the_layout) {
    SimEnvConfig config{};
    SimObservationLayout gigaflow{}, carl{};
    sim_observation_layout(&config, &gigaflow);
    config.reward_mode = SIM_REWARD_MODE_CARL;
    sim_observation_layout(&config, &carl);
    CHECK_EQ(gigaflow.critic_feature_count, 0);
    CHECK_EQ(gigaflow.row_float_count, 824);
    CHECK_EQ(carl.critic_feature_count, 9);
    CHECK_EQ(carl.row_float_count, gigaflow.row_float_count + 9);
    CHECK_EQ(carl.valid_count_feature_count, gigaflow.valid_count_feature_count);
}

// human_pose_reward (ours): with the reward on, the value head gets the columns human_pose_critic_inputs names (pose 7,
// flag 1, none 0), on top of reward_mode carl's 9; with the reward off none, whatever human_pose_critic_inputs says
TEST_CASE(the_human_pose_reward_adds_the_critic_inputs_columns_to_the_layout) {
    struct Case {
        SimRewardMode reward_mode;
        double reward;
        SimHumanPoseCriticInputs inputs;
        int critic_feature_count;
    };
    const Case cases[] = {
        {SIM_REWARD_MODE_GIGAFLOW, 0.0, SIM_HUMAN_POSE_CRITIC_INPUTS_POSE, 0},
        {SIM_REWARD_MODE_GIGAFLOW, 0.0, SIM_HUMAN_POSE_CRITIC_INPUTS_FLAG, 0},
        {SIM_REWARD_MODE_GIGAFLOW, 0.0, SIM_HUMAN_POSE_CRITIC_INPUTS_NONE, 0},
        {SIM_REWARD_MODE_GIGAFLOW, 0.0025, SIM_HUMAN_POSE_CRITIC_INPUTS_POSE, 7},
        {SIM_REWARD_MODE_GIGAFLOW, 0.0025, SIM_HUMAN_POSE_CRITIC_INPUTS_FLAG, 1},
        {SIM_REWARD_MODE_GIGAFLOW, 0.0025, SIM_HUMAN_POSE_CRITIC_INPUTS_NONE, 0},
        {SIM_REWARD_MODE_CARL, 0.0, SIM_HUMAN_POSE_CRITIC_INPUTS_POSE, 9},
        {SIM_REWARD_MODE_CARL, 0.0025, SIM_HUMAN_POSE_CRITIC_INPUTS_POSE, 16},
        {SIM_REWARD_MODE_CARL, 0.0025, SIM_HUMAN_POSE_CRITIC_INPUTS_FLAG, 10},
        {SIM_REWARD_MODE_CARL, 0.0025, SIM_HUMAN_POSE_CRITIC_INPUTS_NONE, 9},
    };
    for (const Case &test_case : cases) {
        SimEnvConfig config{};
        config.reward_mode = test_case.reward_mode;
        config.human_pose_reward = test_case.reward;
        config.human_pose_critic_inputs = test_case.inputs;
        SimObservationLayout layout{};
        sim_observation_layout(&config, &layout);
        if (!CHECK_EQ(layout.critic_feature_count, test_case.critic_feature_count)) {
            test::note(std::format("reward_mode {}, human_pose_reward {}, human_pose_critic_inputs {}",
                                   static_cast<int>(test_case.reward_mode), test_case.reward,
                                   static_cast<int>(test_case.inputs)));
        }
        CHECK_EQ(layout.row_float_count, 824 + test_case.critic_feature_count);
    }
}

TEST_CASE(gigaflow_partition_covers_every_agent_within_the_bounds) {
    SimEnvConfig config{};
    std::vector<const char *> maps(8, "unused.bin");  // gigaflow sampling reads no map
    std::vector<int> offsets(1025), map_ids(1024), first_offsets;
    for (uint64_t seed : {uint64_t{0}, uint64_t{7}, uint64_t{123456789}}) {
        int env_count = 0, maps_consumed = 0;
        REQUIRE(sim_partition_plan(&config, maps.data(), 8, seed, 1024, offsets.data(), map_ids.data(), &env_count,
                                   &maps_consumed, nullptr, 0) == 0);
        CHECK_EQ(offsets[0], 0);
        CHECK_EQ(offsets[static_cast<size_t>(env_count)], 1024);
        CHECK_EQ(maps_consumed, env_count);
        for (int env_idx = 0; env_idx < env_count; ++env_idx) {
            int count = offsets[static_cast<size_t>(env_idx) + 1] - offsets[static_cast<size_t>(env_idx)];
            CHECK(count >= config.min_agents_per_env && count <= config.max_agents_per_env);
            CHECK(map_ids[static_cast<size_t>(env_idx)] >= 0 && map_ids[static_cast<size_t>(env_idx)] < 8);
        }
        if (seed == 0) first_offsets.assign(offsets.begin(), offsets.begin() + env_count + 1);
    }
    int env_count = 0, maps_consumed = 0;
    REQUIRE(sim_partition_plan(&config, maps.data(), 8, 0, 1024, offsets.data(), map_ids.data(), &env_count,
                               &maps_consumed, nullptr, 0) == 0);
    CHECK_EQ(std::vector<int>(offsets.begin(), offsets.begin() + env_count + 1), first_offsets);  // deterministic
    config.min_agents_per_env = 8;
    config.max_agents_per_env = 8;
    config.num_agents = 64;
    REQUIRE(sim_partition_plan(&config, maps.data(), 8, 3, 64, offsets.data(), map_ids.data(), &env_count,
                               &maps_consumed, nullptr, 0) == 0);
    CHECK_EQ(env_count, 8);
    char error[SIM_ERROR_CAPACITY] = {};
    CHECK(sim_partition_plan(&config, maps.data(), 8, 3, 63, offsets.data(), map_ids.data(), &env_count,
                             &maps_consumed, error, sizeof error) != 0);  // capacity below num_agents
    CHECK(sim_partition_plan(&config, maps.data(), 8, uint64_t{1} << 63, 64, offsets.data(), map_ids.data(),
                             &env_count, &maps_consumed, error, sizeof error) != 0);  // seed beyond 63 bits
}

TEST_CASE(sub_envs_step_deterministically_and_log_finished_episodes) {
    SimEnvConfig config = small_config(24);
    std::vector<std::string> maps = {reference_map("opendrive__Town01.bin"), reference_map("opendrive__Town02.bin")};
    config.num_maps = 2;
    Buffers first(config), second(config);
    std::string error;
    SimVecEnv *vec_a = create_vec_env(config, maps, 5, first, &error);
    SimVecEnv *vec_b = create_vec_env(config, maps, 5, second, &error);
    REQUIRE(vec_a != nullptr && vec_b != nullptr);
    sim_vec_env_reset(vec_a, nullptr);
    sim_vec_env_reset(vec_b, nullptr);
    int logs = 0;
    for (int step = 0; step < 60; ++step) {
        for (size_t idx = 0; idx < first.actions.size(); ++idx) {
            first.actions[idx] = second.actions[idx] = static_cast<float>((step * 7 + static_cast<int>(idx)) % 5) * 0.4f - 0.8f;
        }
        sim_vec_env_step(vec_a);
        sim_vec_env_step(vec_b);
        SimLogValues log_a, log_b;
        int emitted_a = sim_vec_env_log(vec_a, 1.0f, &log_a);
        int emitted_b = sim_vec_env_log(vec_b, 1.0f, &log_b);
        CHECK_EQ(emitted_a, emitted_b);
        if (emitted_a) {
            ++logs;
            CHECK_EQ(log_a.count, 32);
            CHECK(log_a.values[0] >= 1.0f);
            CHECK(std::memcmp(log_a.values, log_b.values, sizeof log_a.values) == 0);
        }
    }
    CHECK(logs > 0);  // scenario_length 40: every agent finishes at least one episode
    CHECK_ARRAY_EQ(first.observations, second.observations);
    CHECK_ARRAY_EQ(first.rewards, second.rewards);
    CHECK_ARRAY_EQ(first.masks, second.masks);
    // reseeding changes the episode
    std::vector<uint64_t> seeds(static_cast<size_t>(sim_vec_env_count(vec_b)), 99);
    sim_vec_env_reset(vec_b, seeds.data());
    sim_vec_env_reset(vec_a, nullptr);
    CHECK(first.observations != second.observations);
    sim_vec_env_destroy(vec_a);
    sim_vec_env_destroy(vec_b);
    CHECK_EQ(sim_map_cache_live_count(), 0);  // use_map_cache without preload: the last close frees the entry
}

TEST_CASE(map_cache_preload_is_shared_and_released) {
    SimEnvConfig config = small_config(8);
    std::vector<std::string> maps = {reference_map("opendrive__Town01.bin"), reference_map("opendrive__Town02.bin")};
    std::vector<const char *> map_pointers = {maps[0].c_str(), maps[1].c_str()};
    config.num_maps = 2;
    char error[SIM_ERROR_CAPACITY] = {};
    REQUIRE(sim_map_cache_preload(&config, map_pointers.data(), 2, error, sizeof error) == 2);
    CHECK_EQ(sim_map_cache_live_count(), 2);
    Buffers buffers(config);
    std::string create_error;
    SimVecEnv *vec = create_vec_env(config, maps, 3, buffers, &create_error);
    REQUIRE(vec != nullptr);
    CHECK_EQ(sim_map_cache_live_count(), 2);  // cache hits, no new entries
    sim_vec_env_destroy(vec);
    CHECK_EQ(sim_map_cache_live_count(), 2);  // the preload still holds them
    REQUIRE(sim_map_cache_release(&config, map_pointers.data(), 2, error, sizeof error) == 0);
    CHECK_EQ(sim_map_cache_live_count(), 0);
    CHECK(sim_map_cache_release(&config, map_pointers.data(), 2, error, sizeof error) != 0);  // nothing left to release
}

// test_map_load_failure.py: a map bin that cannot be loaded fails creation with an error, not a crash.
// SimCosimSettings.conditioning_accel_scale (drive.py conditioning_accel_scale): with reward_randomization off every
// agent's C_acc coefficient is the setting (nuPlan's planner: 0.9216); other environments keep drive.py's 1.0; a
// value outside the trained C_acc range is refused as drive.py refuses it.
TEST_CASE(the_cosim_accel_scale_is_every_agents_c_acc_within_the_trained_range) {
    SimEnvConfig config = small_config(4);
    config.reward_randomization = false;
    config.num_maps = 1;
    const std::vector<std::string> maps = {reference_map("opendrive__Town01.bin")};
    std::string error;

    Buffers plain_buffers(config);
    SimVecEnv *plain = create_vec_env(config, maps, 3, plain_buffers, &error);
    REQUIRE(plain != nullptr);
    sim_vec_env_reset(plain, nullptr);
    const std::vector<float> training = c_acc_coefficients(plain, config.num_goals);
    CHECK(!training.empty());
    for (float value : training) CHECK_EQ(value, 1.0f);
    sim_vec_env_destroy(plain);

    Buffers cosim_buffers(config);
    const SimCosimSettings nuplan{.partner_slots = 0, .eval_semantics = 1, .conditioning_accel_scale = 2.304 / 2.5,
                                  .brake_limit_mps2 = 0.0, .steer_limit_rad = 0.0, .lateral_limit_mps2 = 0.0,
                                  .understeer_s2pm2 = 0.0};
    SimVecEnv *cosim = create_cosim_vec_env(config, maps, 3, nuplan, cosim_buffers, &error);
    REQUIRE(cosim != nullptr);
    sim_vec_env_reset(cosim, nullptr);
    const std::vector<float> scaled = c_acc_coefficients(cosim, config.num_goals);
    CHECK_EQ(scaled.size(), training.size());
    for (float value : scaled) CHECK_EQ(value, static_cast<float>(2.304 / 2.5));
    sim_vec_env_destroy(cosim);

    Buffers refused_buffers(config);
    const SimCosimSettings outside{.partner_slots = 0, .eval_semantics = 1, .conditioning_accel_scale = 0.5,
                                   .brake_limit_mps2 = 0.0, .steer_limit_rad = 0.0, .lateral_limit_mps2 = 0.0,
                                   .understeer_s2pm2 = 0.0};
    CHECK(create_cosim_vec_env(config, maps, 3, outside, refused_buffers, &error) == nullptr);
    CHECK(contains(error, "conditioning_accel_scale must be within the trained C_acc range"));
    CHECK_EQ(sim_map_cache_live_count(), 0);
}

// env.accel_scale_random_max (ours, sim/README.md "The range of the acceleration limit"): training draws C_acc up to the
// key, and a co-simulation may name a C_acc up to it; without the key the reference's top of 1.5 holds. The layout is
// the reference's: only the C_acc column's scale changes.
TEST_CASE(the_range_of_the_acceleration_limit_reaches_the_training_draw_and_the_cosim) {
    SimEnvConfig config = small_config(24);
    config.num_maps = 1;
    config.accel_scale_random_max = {true, 3.0};
    CHECK(validation_error(config).empty());
    SimObservationLayout reference{}, wide{};
    SimEnvConfig plain_config = config;
    plain_config.accel_scale_random_max = {false, 0.0};
    sim_observation_layout(&plain_config, &reference);
    sim_observation_layout(&config, &wide);
    CHECK_EQ(wide.row_float_count, reference.row_float_count);
    const std::vector<std::string> maps = {reference_map("opendrive__Town01.bin")};
    std::string error;

    Buffers training_buffers(config);
    SimVecEnv *training = create_vec_env(config, maps, 3, training_buffers, &error);
    REQUIRE(training != nullptr);
    sim_vec_env_reset(training, nullptr);
    const std::vector<float> drawn = c_acc_coefficients(training, config.num_goals);
    CHECK(!drawn.empty());
    for (float value : drawn) CHECK(value >= 1.0f / 1.5f && value <= 3.0f);
    sim_vec_env_destroy(training);

    config.reward_randomization = false;
    Buffers cosim_buffers(config);
    const SimCosimSettings carla{.partner_slots = 0, .eval_semantics = 1, .conditioning_accel_scale = 6.1 / 2.5,
                                 .brake_limit_mps2 = 0.0, .steer_limit_rad = 0.0, .lateral_limit_mps2 = 0.0,
                                 .understeer_s2pm2 = 0.0};
    SimVecEnv *cosim = create_cosim_vec_env(config, maps, 3, carla, cosim_buffers, &error);
    REQUIRE(cosim != nullptr);
    sim_vec_env_reset(cosim, nullptr);
    const std::vector<float> told = c_acc_coefficients(cosim, config.num_goals);
    CHECK(!told.empty());
    for (float value : told) CHECK_EQ(value, static_cast<float>(6.1 / 2.5));
    sim_vec_env_destroy(cosim);

    Buffers refused_buffers(config);
    SimCosimSettings outside = carla;
    outside.conditioning_accel_scale = 3.1;
    CHECK(create_cosim_vec_env(config, maps, 3, outside, refused_buffers, &error) == nullptr);
    CHECK(contains(error, "conditioning_accel_scale must be within the trained C_acc range"));
    config.accel_scale_random_max = {false, 0.0};  // 2.44 is beyond the reference's 1.5
    Buffers untrained_buffers(config);
    CHECK(create_cosim_vec_env(config, maps, 3, carla, untrained_buffers, &error) == nullptr);
    CHECK(contains(error, "conditioning_accel_scale must be within the trained C_acc range"));
    CHECK_EQ(sim_map_cache_live_count(), 0);
}

// env.brake_limit_random_max_mps2 (ours, sim/README.md "The braking limit per agent"): null is the reference's layout;
// a value adds one column after the 18 reward coefficients, which is one more input of the network's context encoder.
TEST_CASE(the_brake_limit_adds_one_coefficient_column_to_the_layout) {
    SimEnvConfig config{};
    SimObservationLayout reference{}, drawn{}, unconditioned{};
    sim_observation_layout(&config, &reference);
    config.brake_limit_random_max_mps2 = {true, 11.0};
    CHECK(validation_error(config).empty());
    sim_observation_layout(&config, &drawn);
    CHECK_EQ(reference.reward_coefficient_count, 18);
    CHECK_EQ(drawn.reward_coefficient_count, 19);
    CHECK_EQ(drawn.context_feature_count, reference.context_feature_count + 1);
    CHECK_EQ(drawn.row_float_count, reference.row_float_count + 1);
    CHECK_EQ(drawn.ego_feature_count, reference.ego_feature_count);
    config.reward_randomization = false;
    config.reward_conditioning = false;  // no coefficient columns at all, so none for the limit either
    sim_observation_layout(&config, &unconditioned);
    CHECK_EQ(unconditioned.reward_coefficient_count, 0);
}

namespace {

// The braking limit's column of every agent's row (after the ego's features and the 18 reward coefficients).
std::vector<float> brake_limit_columns(const SimEnvConfig &config, const Buffers &buffers) {
    SimObservationLayout layout{};
    sim_observation_layout(&config, &layout);
    std::vector<float> column;
    for (int agent = 0; agent < config.num_agents; ++agent) {
        column.push_back(buffers.observations[static_cast<size_t>(agent * layout.row_float_count + layout.ego_feature_count
                                                                  + layout.reward_coefficient_count - 1)]);
    }
    return column;
}

}  // namespace

// In training every agent draws its own limit from U(5, the key) and sees it, -1 at 5 and 1 at the key's value. In an
// evaluation (no reward_randomization) every agent's is the reference's 5. A co-simulation names its car's limit
// (SimCosimSettings.brake_limit_mps2), within the trained range and only for a run trained with the key.
TEST_CASE(the_brake_limit_is_drawn_per_agent_observed_and_set_by_a_cosim) {
    SimEnvConfig config = small_config(24);
    config.num_maps = 1;
    config.brake_limit_random_max_mps2 = {true, 11.0};
    const std::vector<std::string> maps = {reference_map("opendrive__Town01.bin")};
    std::string error;

    Buffers training_buffers(config);
    SimVecEnv *training = create_vec_env(config, maps, 3, training_buffers, &error);
    REQUIRE(training != nullptr);
    sim_vec_env_reset(training, nullptr);
    const std::vector<float> drawn = brake_limit_columns(config, training_buffers);
    float lowest = 2.0f, highest = -2.0f;
    for (float value : drawn) {
        CHECK(value >= -1.0f && value <= 1.0f);
        lowest = std::min(lowest, value);
        highest = std::max(highest, value);
    }
    CHECK(highest - lowest > 0.5f);  // 24 draws of U(-1, 1): a spread below 0.5 has a chance of 1e-13
    // the limit holds for the episode: a step changes no agent's column
    sim_vec_env_step(training);
    CHECK_ARRAY_EQ(brake_limit_columns(config, training_buffers), drawn);
    sim_vec_env_destroy(training);

    config.reward_randomization = false;
    Buffers eval_buffers(config);
    SimVecEnv *evaluation = create_vec_env(config, maps, 3, eval_buffers, &error);
    REQUIRE(evaluation != nullptr);
    sim_vec_env_reset(evaluation, nullptr);
    for (float value : brake_limit_columns(config, eval_buffers)) CHECK_EQ(value, -1.0f);
    sim_vec_env_destroy(evaluation);

    Buffers cosim_buffers(config);
    const SimCosimSettings carla{.partner_slots = 0, .eval_semantics = 1, .conditioning_accel_scale = 1.0,
                                 .brake_limit_mps2 = 7.0, .steer_limit_rad = 0.0, .lateral_limit_mps2 = 0.0,
                                 .understeer_s2pm2 = 0.0};
    SimVecEnv *cosim = create_cosim_vec_env(config, maps, 3, carla, cosim_buffers, &error);
    REQUIRE(cosim != nullptr);
    sim_vec_env_reset(cosim, nullptr);
    for (float value : brake_limit_columns(config, cosim_buffers)) CHECK(std::fabs(value - (2.0f * 2.0f / 6.0f - 1.0f)) < 1e-6f);
    sim_vec_env_destroy(cosim);

    Buffers refused_buffers(config);
    SimCosimSettings outside = carla;
    outside.brake_limit_mps2 = 11.5;
    CHECK(create_cosim_vec_env(config, maps, 3, outside, refused_buffers, &error) == nullptr);
    CHECK(contains(error, "brake_limit_mps2 must be within the trained range"));
    outside.brake_limit_mps2 = 4.0;
    CHECK(create_cosim_vec_env(config, maps, 3, outside, refused_buffers, &error) == nullptr);
    CHECK(contains(error, "brake_limit_mps2 must be within the trained range"));
    config.brake_limit_random_max_mps2 = {false, 0.0};
    Buffers untrained_buffers(config);
    CHECK(create_cosim_vec_env(config, maps, 3, carla, untrained_buffers, &error) == nullptr);
    CHECK(contains(error, "brake_limit_mps2 needs a run trained with env.brake_limit_random_max_mps2"));
    CHECK_EQ(sim_map_cache_live_count(), 0);
}

namespace {

// Every option of the car (sim/README.md "The car's options") at the values of the runs of 2026-12-13, on top of the
// drawn braking limit.
SimEnvConfig with_car_options(SimEnvConfig config) {
    config.brake_limit_random_max_mps2 = {true, 11.0};
    config.steer_limit_random_max_rad = {true, 0.85};
    config.lateral_limit_random_max_mps2 = {true, 8.0};
    config.swerve_jerk_mps3 = {true, 15.0};
    config.grip_circle = true;
    config.rear_axle_random_max_ratio = {true, 0.34};
    config.understeer_random_max_s2pm2 = {true, 0.002};
    config.steer_lag_random_max_s = {true, 0.3};
    config.accel_lag_random_max_s = {true, 0.3};
    config.steer_offset_random_max_rad = {true, 0.07};
    config.obs_measured_motion = true;
    return config;
}

}  // namespace

// The car's options (ours): the two told limits add a column each behind the braking limit's, the measured motion three
// to the ego's block; what is hidden changes no layout.
TEST_CASE(the_cars_options_add_the_columns_of_what_is_told_and_measured) {
    SimEnvConfig config{};
    SimObservationLayout reference{}, layout{};
    sim_observation_layout(&config, &reference);
    SimEnvConfig hidden = config;
    hidden.rear_axle_random_max_ratio = {true, 0.34};
    hidden.understeer_random_max_s2pm2 = {true, 0.002};
    hidden.steer_lag_random_max_s = hidden.accel_lag_random_max_s = {true, 0.3};
    hidden.steer_offset_random_max_rad = {true, 0.07};
    hidden.swerve_jerk_mps3 = {true, 15.0};
    CHECK(validation_error(hidden).empty());
    sim_observation_layout(&hidden, &layout);
    CHECK_EQ(layout.row_float_count, reference.row_float_count);
    SimEnvConfig steer = config;
    steer.steer_limit_random_max_rad = {true, 0.85};
    sim_observation_layout(&steer, &layout);
    CHECK_EQ(layout.reward_coefficient_count, 19);
    CHECK_EQ(layout.row_float_count, reference.row_float_count + 1);
    config = with_car_options(config);
    CHECK(validation_error(config).empty());
    sim_observation_layout(&config, &layout);
    CHECK_EQ(layout.ego_feature_count, reference.ego_feature_count + 3);
    CHECK_EQ(layout.reward_coefficient_count, 21);
    CHECK_EQ(layout.context_feature_count, reference.context_feature_count + 3);
    CHECK_EQ(layout.row_float_count, reference.row_float_count + 6);
}

// In training every agent draws its limits and sees them; an evaluation without a co-simulation uses the reference's
// 0.55 rad and 4 m/s^2; a co-simulation names its car's, within the trained ranges and only for a run trained with the
// key, and writes what its car really does.
TEST_CASE(the_told_limits_and_the_measured_motion_reach_the_observation) {
    SimEnvConfig config = with_car_options(small_config(24));
    config.num_maps = 1;
    const std::vector<std::string> maps = {reference_map("opendrive__Town01.bin")};
    SimObservationLayout layout{};
    sim_observation_layout(&config, &layout);
    const auto column = [&layout](const Buffers &buffers, int agent, int feature) {
        return buffers.observations[static_cast<size_t>(agent * layout.row_float_count + feature)];
    };
    const int steer = layout.ego_feature_count + 19, lateral = steer + 1, measured = layout.ego_feature_count - 3;
    std::string error;

    Buffers training_buffers(config);
    SimVecEnv *training = create_vec_env(config, maps, 3, training_buffers, &error);
    REQUIRE(training != nullptr);
    sim_vec_env_reset(training, nullptr);
    for (const int feature : {steer, lateral}) {
        float lowest = 2.0f, highest = -2.0f;
        for (int agent = 0; agent < config.num_agents; ++agent) {
            lowest = std::min(lowest, column(training_buffers, agent, feature));
            highest = std::max(highest, column(training_buffers, agent, feature));
        }
        CHECK(lowest >= -1.0f && highest <= 1.0f && highest - lowest > 0.5f);
    }
    sim_vec_env_destroy(training);

    config.reward_randomization = false;
    Buffers eval_buffers(config);
    SimVecEnv *evaluation = create_vec_env(config, maps, 3, eval_buffers, &error);
    REQUIRE(evaluation != nullptr);
    sim_vec_env_reset(evaluation, nullptr);
    for (int agent = 0; agent < config.num_agents; ++agent) {
        CHECK(std::fabs(column(eval_buffers, agent, steer) - (2.0f * 0.05f / 0.35f - 1.0f)) < 1e-6f);
        CHECK_EQ(column(eval_buffers, agent, lateral), -1.0f);
    }
    sim_vec_env_destroy(evaluation);

    Buffers cosim_buffers(config);
    const SimCosimSettings carla{.partner_slots = 0, .eval_semantics = 1, .conditioning_accel_scale = 1.0,
                                 .brake_limit_mps2 = 7.0, .steer_limit_rad = 0.83, .lateral_limit_mps2 = 7.0,
                                 .understeer_s2pm2 = 0.0};
    SimVecEnv *cosim = create_cosim_vec_env(config, maps, 3, carla, cosim_buffers, &error);
    REQUIRE(cosim != nullptr);
    sim_vec_env_reset(cosim, nullptr);
    CHECK(std::fabs(column(cosim_buffers, 0, steer) - (2.0f * 0.33f / 0.35f - 1.0f)) < 1e-6f);
    CHECK_EQ(column(cosim_buffers, 0, lateral), 0.5f);
    char message[SIM_ERROR_CAPACITY] = {};
    const int ego = 0, outside_index = 1 << 20;
    const float yaw_rate = 0.25f, accel = -2.5f;
    CHECK_EQ(sim_cosim_set_agent_measured_motion(cosim, 1, &ego, &yaw_rate, &accel, message, sizeof message), 0);
    sim_cosim_recompute_observations(cosim);
    CHECK_EQ(column(cosim_buffers, 0, measured), 0.25f);
    CHECK_EQ(column(cosim_buffers, 0, measured + 1), -0.5f);
    CHECK_EQ(sim_cosim_set_agent_measured_motion(cosim, 1, &outside_index, &yaw_rate, &accel, message, sizeof message), -1);
    CHECK(contains(message, "set_agent_measured_motion: agent index out of range"));
    sim_vec_env_destroy(cosim);

    Buffers refused_buffers(config);
    SimCosimSettings outside = carla;
    outside.steer_limit_rad = 0.86;
    CHECK(create_cosim_vec_env(config, maps, 3, outside, refused_buffers, &error) == nullptr);
    CHECK(contains(error, "steer_limit_rad must be within the trained range [0.5, 0.84999999999999998]"));
    outside = carla;
    outside.lateral_limit_mps2 = 3.9;
    CHECK(create_cosim_vec_env(config, maps, 3, outside, refused_buffers, &error) == nullptr);
    CHECK(contains(error, "lateral_limit_mps2 must be within the trained range [4, 8]"));
    config.steer_limit_random_max_rad = {false, 0.0};
    Buffers untrained_buffers(config);
    CHECK(create_cosim_vec_env(config, maps, 3, carla, untrained_buffers, &error) == nullptr);
    CHECK(contains(error, "steer_limit_rad needs a run trained with env.steer_limit_random_max_rad"));
    CHECK_EQ(sim_map_cache_live_count(), 0);
}

// The understeer that a co-simulation names (SimCosimSettings.understeer_s2pm2) is its car's, not the training's: driven as
// the shadow envs drive it, with the other simulator's state written before every step and the commands read back, the policy
// may ask for the told lateral limit itself where the car drives what is commanded, and for 1 + k v^2 times that where it
// understeers. Any value lies within the trained range and needs a run trained with the key.
TEST_CASE(a_cosim_may_command_what_its_own_cars_understeer_takes) {
    SimEnvConfig config = with_car_options(small_config(1));
    config.min_agents_per_env = 1;
    config.num_maps = 1;
    config.reward_randomization = false;
    config.scripted_pedestrian_ratio = 0.0;
    config.dt = 0.1;
    config.max_speed_mps = {true, 40.0};
    config.scenario_length = 200;  // no episode ends within the steps below, whatever the car runs into
    config.stagger_first_episode = false;
    config.termination_mode = false;
    config.collision_behavior = config.offroad_behavior = config.traffic_light_behavior = config.stop_sign_behavior
        = SIM_INFRACTION_BEHAVIOR_IGNORE;
    const std::vector<std::string> maps = {reference_map("opendrive__Town01.bin")};
    SimCosimConstants constants{};
    sim_cosim_constants(&constants);
    SimCosimSettings settings{.partner_slots = 0, .eval_semantics = 1, .conditioning_accel_scale = 1.0,
                              .brake_limit_mps2 = 0.0, .steer_limit_rad = 0.0, .lateral_limit_mps2 = 0.0,
                              .understeer_s2pm2 = 0.0};
    std::string error;
    char message[SIM_ERROR_CAPACITY] = {};
    for (const double understeer : {0.0, 0.00122}) {  // AlpaSim's car with the commands as they are has the second
        settings.understeer_s2pm2 = understeer;
        for (const float speed : {10.0f, 21.0f, 30.0f}) {
            Buffers buffers(config);
            SimVecEnv *vec = create_cosim_vec_env(config, maps, 3, settings, buffers, &error);
            REQUIRE(vec != nullptr);
            sim_vec_env_reset(vec, nullptr);
            float x = 0.0f, y = 0.0f, z = 0.0f, heading = 0.0f, length = 0.0f, width = 0.0f;
            int id = 0;
            sim_cosim_active_agent_states(vec, &x, &y, &z, &heading, &id, &length, &width);
            const int ego = 0;
            const float vx = speed * std::cos(heading), vy = speed * std::sin(heading), none = 0.0f;
            float steering = 0.0f, accel_lat = 0.0f;
            for (int step = 0; step < 40; ++step) {
                REQUIRE(sim_cosim_set_agent_states(vec, 1, &ego, &x, &y, &z, &heading, &vx, &vy, &none, &none, nullptr,
                                                   &steering, message, sizeof message) == 0);
                buffers.view.actions[0] = 0.0f;
                buffers.view.actions[1] = 1.0f;  // ever more to the left
                sim_vec_env_step(vec);
                steering = static_cast<float>(buffers.observations[3] * constants.steering_limit);
                accel_lat = static_cast<float>(buffers.observations[5] * constants.accel_lat_norm);
            }
            const double told = 4.0, allowed = told * (1.0 + understeer * static_cast<double>(speed) * speed);
            if (!CHECK(std::fabs(accel_lat - allowed) < 2e-3)) {
                test::note(std::format("k {} at {} m/s: commanded {} m/s^2, allowed {}", understeer, speed, accel_lat, allowed));
            }
            sim_vec_env_destroy(vec);
        }
    }

    Buffers refused_buffers(config);
    for (const double outside : {0.0021, -0.0001, std::nan("")}) {
        settings.understeer_s2pm2 = outside;
        CHECK(create_cosim_vec_env(config, maps, 3, settings, refused_buffers, &error) == nullptr);
        CHECK(contains(error, "understeer_s2pm2 must be within the trained range [0, 0.002]"));
    }
    settings.understeer_s2pm2 = 0.00122;
    config.understeer_random_max_s2pm2 = {false, 0.0};
    Buffers untrained_buffers(config);
    CHECK(create_cosim_vec_env(config, maps, 3, settings, untrained_buffers, &error) == nullptr);
    CHECK(contains(error, "understeer_s2pm2 needs a run trained with env.understeer_random_max_s2pm2"));
    CHECK_EQ(sim_map_cache_live_count(), 0);
}

// A co-simulation sends the light states of every step (c_set_traffic_light_states), so its schedule ends after
// COSIM_TRAFFIC_LIGHT_SCHEDULE_STEPS = 1,024 steps and the rest takes no memory (constants.h); a training's covers the
// episode. Past the schedule a co-simulation reads what it was sent, and holds it for the step that follows.
TEST_CASE(a_cosim_schedules_the_first_light_states_only_and_keeps_those_it_is_sent) {
    constexpr int kSchedule = 1024, kOff = 4, kRed = 1, kGreen = 3;
    SimEnvConfig config = small_config(1);
    config.min_agents_per_env = 1;
    config.num_maps = 1;
    config.scenario_length = 3000;
    config.termination_mode = false;
    config.obs_traffic_light_yellow_remaining = false;  // the states alone, without the yellow time left
    config.scripted_pedestrian_ratio = 0.0;             // refused beside partner slots
    config.stagger_first_episode = false;               // no episode ends, and so schedules anew, within the steps below
    const std::vector<std::string> maps = {reference_map("opendrive__Town01.bin")};
    const SimCosimSettings carla{.partner_slots = 4, .eval_semantics = 1, .conditioning_accel_scale = 1.0,
                                 .brake_limit_mps2 = 0.0, .steer_limit_rad = 0.0, .lateral_limit_mps2 = 0.0,
                                 .understeer_s2pm2 = 0.0};
    std::string error;
    Buffers training_buffers(config), alone_buffers(config), sent_buffers(config);
    SimVecEnv *training = create_vec_env(config, maps, 3, training_buffers, &error);
    SimVecEnv *alone = create_cosim_vec_env(config, maps, 3, carla, alone_buffers, &error);
    SimVecEnv *sent = create_cosim_vec_env(config, maps, 3, carla, sent_buffers, &error);
    CHECK_EQ(error, std::string());
    REQUIRE(training != nullptr && alone != nullptr && sent != nullptr);
    for (SimVecEnv *vec : {training, alone, sent}) sim_vec_env_reset(vec, nullptr);
    const int elements = sim_cosim_traffic_element_count(sent);
    const auto controls = [elements](const SimVecEnv *vec) {
        std::vector<SimTestTrafficControl> all(static_cast<size_t>(elements));
        CHECK_EQ(sim_test_traffic_controls(vec, 0, all.data(), elements), elements);
        std::erase_if(all, [](const SimTestTrafficControl &c) { return c.type != 1; });  // the traffic lights
        return all;
    };
    REQUIRE(!controls(sent).empty());
    char message[SIM_ERROR_CAPACITY] = {};
    for (int step = 0; step < kSchedule + 80; ++step) {
        for (const SimTestTrafficControl &light : controls(training)) CHECK(light.state >= kRed && light.state <= kOff);
        for (const SimTestTrafficControl &light : controls(alone)) CHECK_EQ(light.state > 0, step < kSchedule);
        const int state = step / 7 % 2 == 0 ? kRed : kGreen;
        const std::vector<int> states(static_cast<size_t>(elements), state);
        REQUIRE(sim_cosim_set_traffic_light_states(sent, states.data(), nullptr, message, sizeof message) == 0);
        for (const SimTestTrafficControl &light : controls(sent)) CHECK_EQ(light.state, state);
        for (SimVecEnv *vec : {training, alone, sent}) sim_vec_env_step(vec);
        for (const SimTestTrafficControl &light : controls(sent)) {
            CHECK_EQ(light.previous_state, state);
            CHECK_EQ(light.state, state);  // held until the next sync
        }
    }
    for (SimVecEnv *vec : {training, alone, sent}) sim_vec_env_destroy(vec);
    CHECK_EQ(sim_map_cache_live_count(), 0);
}

// The lane a co-simulation asks for before it sends a route's goals (cosim_route_lanes.hpp corrects it) is the one the
// simulator gives them, and asking changes nothing.
TEST_CASE(the_lane_found_for_a_goal_is_the_one_the_goal_gets) {
    SimEnvConfig config = small_config(1);
    config.num_maps = 1;
    const std::vector<std::string> maps = {reference_map("opendrive__Town01.bin")};
    const SimCosimSettings carla{.partner_slots = 0, .eval_semantics = 1, .conditioning_accel_scale = 1.0,
                                 .brake_limit_mps2 = 0.0, .steer_limit_rad = 0.0, .lateral_limit_mps2 = 0.0,
                                 .understeer_s2pm2 = 0.0};
    std::string error;
    Buffers buffers(config);
    SimVecEnv *vec = create_cosim_vec_env(config, maps, 3, carla, buffers, &error);
    REQUIRE(vec != nullptr);
    sim_vec_env_reset(vec, nullptr);
    float x = 0.0f, y = 0.0f, z = 0.0f, heading = 0.0f, length = 0.0f, width = 0.0f;
    int id = 0;
    sim_cosim_active_agent_states(vec, &x, &y, &z, &heading, &id, &length, &width);
    // at the ego, 4 m to either side of it and off every road; along its heading, against it, across it and without one
    const float ahead_x = std::cos(heading), ahead_y = std::sin(heading);
    std::vector<float> gx, gy, gdir_x, gdir_y;
    for (float left : {0.0f, 4.0f, -4.0f, 300.0f}) {
        for (const auto &[along, across] : {std::pair{1.0f, 0.0f}, std::pair{-1.0f, 0.0f}, std::pair{0.0f, 1.0f}, std::pair{0.0f, 0.0f}}) {
            gx.push_back(x - left * ahead_y);
            gy.push_back(y + left * ahead_x);
            gdir_x.push_back(along * ahead_x - across * ahead_y);
            gdir_y.push_back(along * ahead_y + across * ahead_x);
        }
    }
    const int count = static_cast<int>(gx.size());
    REQUIRE(count <= SIM_TEST_GOAL_CAPACITY);
    const std::vector<float> gz(gx.size(), z);
    char message[SIM_ERROR_CAPACITY] = {};
    REQUIRE(sim_cosim_set_agent_goals(vec, 0, count, gx.data(), gy.data(), gz.data(), gdir_x.data(), gdir_y.data(), message,
                                      sizeof message)
            == 0);
    SimTestAgentGoals before{}, after{};
    sim_test_agent_goals(vec, 0, 0, &before);
    std::set<int> lanes;
    for (int g = 0; g < count; ++g) {
        const size_t at = static_cast<size_t>(g);
        CHECK_EQ(sim_cosim_find_goal_lane(vec, gx[at], gy[at], gdir_x[at], gdir_y[at]), before.lane[g]);
        lanes.insert(before.lane[g]);
    }
    CHECK(lanes.size() > 2 && lanes.contains(-1));  // the two directions of the road, and none
    CHECK_EQ(sim_cosim_find_goal_lane(vec, NAN, gy[0], 1.0f, 0.0f), -1);
    sim_test_agent_goals(vec, 0, 0, &after);
    CHECK(std::memcmp(&before, &after, sizeof before) == 0);
    // what set_agent_goal_lanes is given replaces it, but for -1
    std::vector<int> given(gx.size(), -1);
    given[0] = before.lane[1];
    REQUIRE(sim_cosim_set_agent_goal_lanes(vec, 0, count, given.data(), message, sizeof message) == 0);
    sim_test_agent_goals(vec, 0, 0, &after);
    CHECK_EQ(after.lane[0], before.lane[1]);
    for (int g = 1; g < count; ++g) CHECK_EQ(after.lane[g], before.lane[g]);
    CHECK_EQ(sim_cosim_set_agent_goal_lanes(vec, 0, count - 1, given.data(), message, sizeof message), -1);
    given[0] = 1 << 30;
    CHECK_EQ(sim_cosim_set_agent_goal_lanes(vec, 0, count, given.data(), message, sizeof message), -1);
    CHECK(contains(message, "is no drivable lane"));
    sim_vec_env_destroy(vec);
    CHECK_EQ(sim_map_cache_live_count(), 0);
}

// The constants the co-sims read through the binding (env_binding.h module constants): constants.h's floats as
// doubles.
TEST_CASE(the_cosim_constants_are_the_bindings) {
    SimCosimConstants constants{};
    sim_cosim_constants(&constants);
    CHECK_EQ(constants.accel_long_norm, 5.0);            // fabsf(ACCEL_LONG_LIMIT[0])
    CHECK_EQ(constants.accel_long_max, 2.5);             // ACCEL_LONG_LIMIT[1]
    CHECK_EQ(constants.max_backward_speed, -2.0);        // MAX_BACKWARD_SPEED
    CHECK_EQ(constants.agent_stopped_speed_threshold, static_cast<double>(0.2f));
    CHECK(constants.steering_limit > 0.0);
    CHECK_EQ(constants.goal_radius_min, 2.0);  // REWARD_BOUNDS[REWARD_COEF_GOAL_RADIUS]
    CHECK_EQ(constants.goal_radius_max, 12.0);
    CHECK_EQ(constants.accel_scale_min, static_cast<double>(0.666f));  // REWARD_BOUNDS[REWARD_COEF_ACC]
    CHECK_EQ(constants.accel_scale_max, 1.5);
    CHECK_EQ(constants.stop_sign_trigger_half_depth_m, static_cast<double>(1.7f));  // STOP_SIGN_TRIGGER_HALF_DEPTH_M
}

TEST_CASE(unloadable_maps_fail_creation_cleanly) {
    std::vector<char> map_bytes = read_bytes(reference_map("opendrive__Town01.bin"));
    REQUIRE(map_bytes.size() > 1024);
    std::string directory = output_dir("bad_maps");
    std::vector<char> truncated(map_bytes.begin(), map_bytes.begin() + static_cast<std::ptrdiff_t>(map_bytes.size() / 2));
    write_bytes(directory + "/truncated.bin", truncated);
    std::vector<std::string> failures;
    for (int32_t agent_count : {-1, 2147483647}) {
        std::vector<char> corrupted = map_bytes;
        std::memcpy(corrupted.data(), &agent_count, sizeof agent_count);
        write_bytes(directory + "/agents_" + std::to_string(agent_count) + ".bin", corrupted);
    }
    for (const char *name : {"truncated.bin", "agents_-1.bin", "agents_2147483647.bin"}) {
        for (bool use_map_cache : {true, false}) {
            SimEnvConfig config = small_config(8);
            config.use_map_cache = use_map_cache;
            config.num_maps = 1;
            Buffers buffers(config);
            std::string error;
            SimVecEnv *vec = create_vec_env(config, {directory + "/" + name}, 3, buffers, &error);
            CHECK(vec == nullptr);
            if (!CHECK(contains(error, "failed to initialise the env for map"))) test::note(error);
            sim_vec_env_destroy(vec);
            CHECK_EQ(sim_map_cache_live_count(), 0);
        }
        SimEnvConfig config = small_config(8);
        std::string path = directory + "/" + name;
        const char *pointer = path.c_str();
        char error[SIM_ERROR_CAPACITY] = {};
        CHECK(sim_map_cache_preload(&config, &pointer, 1, error, sizeof error) < 0);
        CHECK_EQ(sim_map_cache_live_count(), 0);
    }
}
