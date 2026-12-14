// env_config.cpp: cache_domain_map_files (test_cache_domain_maps.py), map listing and resource validation
// (config_schema.py _validate_map_resources), map_dir resolution, the env schema rules (config_schema.py) and the
// observation layout.
#include "env/env_config.hpp"
#include "tests/harness/test_harness.hpp"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <set>

namespace {

std::vector<std::string> town_variant_maps() {
    std::vector<std::string> maps;
    for (int town = 0; town < 8; ++town) {
        for (int variant = 0; variant < 16; ++variant) maps.push_back(std::format("town{:02d}_variant{:02d}.bin", town, variant));
    }
    return maps;
}

bool contains(const std::string &text, const std::string &part) {
    return text.find(part) != std::string::npos;
}

std::string list_error(const SimEnvConfig &config) {
    try {
        spc::list_map_files(config);
    } catch (const spc::EnvError &error) {
        return error.what();
    }
    return {};
}

void set_map_dir(SimEnvConfig &config, const std::string &path) {
    std::snprintf(config.map_dir, sizeof config.map_dir, "%s", path.c_str());
}

std::string carla_dir() {
    return std::string(SPC_REPO_ROOT) + "/maps/carla";
}

}  // namespace

TEST_CASE(shares_partition_the_maps_in_proportion_and_cover_every_town) {
    std::vector<std::string> maps = town_variant_maps();
    const double bounds[] = {0.0, 0.296875, 0.59375, 0.875, 1.0};
    std::vector<std::string> all;
    std::vector<size_t> sizes;
    for (int domain = 0; domain < 4; ++domain) {
        std::vector<std::string> domain_maps = spc::cache_domain_map_files(maps, {bounds[domain], bounds[domain + 1]});
        sizes.push_back(domain_maps.size());
        all.insert(all.end(), domain_maps.begin(), domain_maps.end());
        std::set<std::string> towns;
        for (const std::string &map : domain_maps) towns.insert(map.substr(0, map.find('_')));
        CHECK_EQ(towns.size(), size_t{8});
        CHECK(std::is_sorted(domain_maps.begin(), domain_maps.end()));
    }
    CHECK_EQ(sizes, (std::vector<size_t>{38, 38, 36, 16}));
    std::sort(all.begin(), all.end());
    CHECK_EQ(all, maps);
}

TEST_CASE(whole_share_keeps_every_map_and_a_tiny_map_set_leaves_no_domain_empty) {
    std::vector<std::string> maps = town_variant_maps();
    CHECK_EQ(spc::cache_domain_map_files(maps, {0.0, 1.0}), maps);
    std::vector<std::string> two_maps(maps.begin(), maps.begin() + 2);
    std::set<std::string> covered;
    for (int start = 0; start < 4; ++start) {
        std::vector<std::string> quarter = spc::cache_domain_map_files(two_maps, {start / 4.0, (start + 1) / 4.0});
        CHECK_EQ(quarter.size(), size_t{1});
        covered.insert(quarter.begin(), quarter.end());
    }
    CHECK_EQ(covered, std::set<std::string>(two_maps.begin(), two_maps.end()));
}

TEST_CASE(map_files_are_the_sorted_bins_and_are_validated) {
    SimEnvConfig config{};
    set_map_dir(config, carla_dir());
    config.num_maps = 8;
    std::vector<std::string> maps = spc::list_map_files(config);
    REQUIRE(maps.size() == size_t{8});
    CHECK(std::is_sorted(maps.begin(), maps.end()));
    CHECK_EQ(maps.front(), carla_dir() + "/opendrive__Town01.bin");
    config.num_maps = 9;
    CHECK(contains(list_error(config), "requests 9 maps but only 8"));
    config.num_maps = 4;
    CHECK(contains(list_error(config), "allow_map_subset=true"));
    config.allow_map_subset = true;
    CHECK_EQ(spc::list_map_files(config).size(), size_t{8});  // the subset is chosen by num_maps later
    set_map_dir(config, carla_dir() + "/opendrive__Town03.bin");
    config.num_maps = 1;
    CHECK_EQ(spc::list_map_files(config), std::vector<std::string>{carla_dir() + "/opendrive__Town03.bin"});
    set_map_dir(config, carla_dir() + "/missing");
    CHECK(contains(list_error(config), "path does not exist"));
    std::filesystem::path empty_dir = std::filesystem::path(SPC_TEST_OUTPUT_DIR) / "empty_maps";
    std::filesystem::create_directories(empty_dir);
    std::ofstream(empty_dir / "readme.txt") << "not a map\n";
    set_map_dir(config, empty_dir.string());
    CHECK(contains(list_error(config), "contains no .bin maps"));
}

TEST_CASE(relative_map_dirs_resolve_against_the_resource_root_else_the_repository) {
    SimEnvConfig config{};
    set_map_dir(config, "maps/carla");
    // no resource root: this repository's root, whatever the working directory (maps/ lives there)
    unsetenv("SPC_RESOURCE_ROOT");
    CHECK_EQ(spc::resolve_map_dir(config), carla_dir());
    setenv("SPC_RESOURCE_ROOT", "", 1);  // empty counts as unset
    CHECK_EQ(spc::resolve_map_dir(config), carla_dir());
    setenv("SPC_RESOURCE_ROOT", SPC_REPO_ROOT, 1);
    CHECK_EQ(spc::resolve_map_dir(config), carla_dir());
    CHECK_EQ(std::string(SimEnvConfig{}.map_dir), std::string("maps/carla_128_affine_aug"));  // maps/README.md
    set_map_dir(config, "/absolute/maps");
    CHECK_EQ(spc::resolve_map_dir(config), std::string("/absolute/maps"));
    // the same rule for spc_eval's benchmark file
    unsetenv("SPC_RESOURCE_ROOT");
    CHECK_EQ(spc::resolve_resource_path("src/eval/benchmark.yaml"), std::string(SPC_REPO_ROOT) + "/src/eval/benchmark.yaml");
    CHECK_EQ(spc::resolve_resource_path(""), std::string());
    // runtime.resource_root (set_resource_root): a non-empty root replaces the environment's, an empty one keeps it
    set_map_dir(config, "maps/town");
    setenv("SPC_RESOURCE_ROOT", "/from/environment", 1);
    spc::set_resource_root("");
    CHECK_EQ(spc::resolve_map_dir(config), std::string("/from/environment/maps/town"));
    spc::set_resource_root("/from/the/option");
    CHECK_EQ(spc::resolve_map_dir(config), std::string("/from/the/option/maps/town"));
    unsetenv("SPC_RESOURCE_ROOT");
    spc::set_resource_root("");
    CHECK_EQ(spc::resolve_map_dir(config), std::string(SPC_REPO_ROOT) + "/maps/town");
    unsetenv("SPC_RESOURCE_ROOT");
}

TEST_CASE(schema_rules_of_the_env_section) {
    CHECK_EQ(spc::env_config_error(SimEnvConfig{}), std::string());
    struct Case {
        void (*edit)(SimEnvConfig &);
        const char *expected_text;
    };
    const Case cases[] = {
        {[](SimEnvConfig &c) { c.num_agents = 0; }, "env.num_agents: must be a positive integer"},
        {[](SimEnvConfig &c) { c.dt = std::nan(""); }, "env.dt: must be positive"},
        {[](SimEnvConfig &c) { c.resample_frequency = -1; }, "env.resample_frequency: must be a non-negative integer"},
        {[](SimEnvConfig &c) { c.inactive_agent_threshold = 1.5; }, "env.inactive_agent_threshold: must be in [0, 1]"},
        {[](SimEnvConfig &c) { c.reward_goal = INFINITY; }, "env.reward_goal: must be finite"},
        {[](SimEnvConfig &c) { c.max_speed_mps = SimOptionalDouble{true, 0.0}; }, "env.max_speed_mps: must be positive"},
        {[](SimEnvConfig &c) { c.parking_goal_share = SimOptionalDouble{true, 1.5}; }, "env.parking_goal_share"},
        {[](SimEnvConfig &c) { c.obs_lane_stride = 0; }, "env.obs_lane_stride"},
        {[](SimEnvConfig &c) { c.obs_boundary_stride = 0; }, "env.obs_boundary_stride"},
        {[](SimEnvConfig &c) { c.min_agents_per_env = 200; }, "env.min_agents_per_env: must not exceed"},
        {[](SimEnvConfig &c) { c.init_step = 1200; }, "env.init_step: must be smaller"},
        {[](SimEnvConfig &c) { c.min_goal_spacing = 300.0; }, "env.min_goal_spacing"},
        {[](SimEnvConfig &c) { c.reward_conditioning = false; }, "env.reward_randomization: requires env.reward_conditioning"},
        {[](SimEnvConfig &c) { c.goal_source = SIM_GOAL_SOURCE_GT; }, "env.goal_source"},
        {[](SimEnvConfig &c) { c.init_step_min_horizon = 1201; }, "env.stagger_first_episode"},
        {[](SimEnvConfig &c) { c.eval_training_render = true; }, "env.eval_training_render: requires env.eval_mode"},
        {[](SimEnvConfig &c) { c.preload_map_cache = true; c.use_map_cache = false; }, "env.preload_map_cache"},
        {[](SimEnvConfig &c) { c.speed_limit_random_delta_mps = INFINITY; }, "speed_limit_random_delta_mps"},
        {[](SimEnvConfig &c) { c.conditioning_speed_scale = 0.5; }, "conditioning_speed_scale must be finite and >= 1"},
        {[](SimEnvConfig &c) { c.carl_share_length_m = -1.0; }, "env.carl_share_length_m: must be non-negative"},
        {[](SimEnvConfig &c) { c.human_pose_reward = -0.001; }, "env.human_pose_reward: must be non-negative"},
        {[](SimEnvConfig &c) { c.human_pose_reward = INFINITY; }, "env.human_pose_reward: must be non-negative"},
        {[](SimEnvConfig &c) { c.human_pose_reward_radius_m = 0.0; },
         "env.human_pose_reward_radius_m: must be positive"},
        {[](SimEnvConfig &c) { c.human_pose_reward_along_radius_m = -2.0; },
         "env.human_pose_reward_along_radius_m: must be positive"},
        // ours (sim/README.md "The range of the acceleration limit"): above the reference's top of 1.5, at most 4
        {[](SimEnvConfig &c) { c.accel_scale_random_max = SimOptionalDouble{true, 1.5}; },
         "env.accel_scale_random_max: must be null or above 1.5 and at most 4"},
        {[](SimEnvConfig &c) { c.accel_scale_random_max = SimOptionalDouble{true, 4.5}; },
         "env.accel_scale_random_max: must be null or above 1.5 and at most 4"},
        {[](SimEnvConfig &c) { c.accel_scale_random_max = SimOptionalDouble{true, std::nan("")}; },
         "env.accel_scale_random_max: must be null or above 1.5 and at most 4"},
        // the car's options (ours)
        {[](SimEnvConfig &c) { c.steer_limit_random_max_rad = SimOptionalDouble{true, 0.55}; },
         "env.steer_limit_random_max_rad: must be null or above 0.55 and at most 1.2"},
        {[](SimEnvConfig &c) { c.lateral_limit_random_max_mps2 = SimOptionalDouble{true, 12.5}; },
         "env.lateral_limit_random_max_mps2: must be null or above 4 and at most 12"},
        {[](SimEnvConfig &c) { c.swerve_jerk_mps3 = SimOptionalDouble{true, 4.0}; },
         "env.swerve_jerk_mps3: must be null or above 4 and at most 40"},
        {[](SimEnvConfig &c) { c.grip_circle = true; },
         "env.grip_circle: needs env.brake_limit_random_max_mps2"},
        {[](SimEnvConfig &c) { c.rear_axle_random_max_ratio = SimOptionalDouble{true, 0.25}; },
         "env.rear_axle_random_max_ratio: must be null or above 0.28 and at most 0.5"},
        {[](SimEnvConfig &c) { c.understeer_random_max_s2pm2 = SimOptionalDouble{true, 0.0}; },
         "env.understeer_random_max_s2pm2: must be null or above 0 and at most 0.01"},
        {[](SimEnvConfig &c) { c.steer_lag_random_max_s = SimOptionalDouble{true, 1.5}; },
         "env.steer_lag_random_max_s: must be null or above 0 and at most 1"},
        {[](SimEnvConfig &c) { c.accel_lag_random_max_s = SimOptionalDouble{true, std::nan("")}; },
         "env.accel_lag_random_max_s: must be null or above 0 and at most 1"},
        {[](SimEnvConfig &c) { c.steer_offset_random_max_rad = SimOptionalDouble{true, -0.1}; },
         "env.steer_offset_random_max_rad: must be null or above 0 and at most 0.3"},
        // ours (sim/README.md "Wrecks that are cleared"): a share of the wrecks
        {[](SimEnvConfig &c) { c.wreck_clear_share = -0.1; }, "env.wreck_clear_share: must be in [0, 1]"},
        {[](SimEnvConfig &c) { c.wreck_clear_share = 1.1; }, "env.wreck_clear_share: must be in [0, 1]"},
        {[](SimEnvConfig &c) { c.wreck_clear_share = std::nan(""); }, "env.wreck_clear_share: must be in [0, 1]"},
        // ours (sim/README.md "Turn gates"): a share of the turns
        {[](SimEnvConfig &c) { c.turn_gate_share = 1.1; }, "env.turn_gate_share: must be in [0, 1]"},
        {[](SimEnvConfig &c) { c.turn_gate_share = std::nan(""); }, "env.turn_gate_share: must be in [0, 1]"},
        {[](SimEnvConfig &c) { c.turn_gate_radius_max = -2.0; }, "env.turn_gate_radius_max"},
    };
    for (const Case &test_case : cases) {
        SimEnvConfig config{};
        test_case.edit(config);
        std::string error = spc::env_config_error(config);
        if (!CHECK(contains(error, test_case.expected_text))) test::note(std::format("'{}' not in '{}'", test_case.expected_text, error));
    }
}

TEST_CASE(observation_layout_mirrors_the_simulator) {
    SimEnvConfig config{};
    spc::ObservationLayout layout = spc::observation_layout(config);
    SimObservationLayout sim_layout;
    sim_observation_layout(&config, &sim_layout);
    CHECK_EQ(layout.row_float_count, 824);
    CHECK_EQ(layout.row_float_count, sim_layout.row_float_count);
    CHECK_EQ(layout.context_feature_count, 27);
    CHECK_EQ(layout.traffic_control_feature_count, 8);
    CHECK_EQ(layout.ego_feature_count + layout.context_feature_count
                 + layout.partner_slot_count * layout.partner_feature_count
                 + layout.lane_slot_count * layout.lane_feature_count
                 + layout.boundary_slot_count * layout.boundary_feature_count
                 + layout.traffic_control_slot_count * layout.traffic_control_feature_count
                 + layout.valid_count_feature_count,
             layout.row_float_count);
}
