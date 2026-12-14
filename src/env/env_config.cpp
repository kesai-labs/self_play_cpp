#include "env/env_config.hpp"

#include "base/check.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <numeric>

namespace spc {

ObservationLayout observation_layout(const SimEnvConfig &env_config) {
    SimObservationLayout sim_layout;
    sim_observation_layout(&env_config, &sim_layout);
    return ObservationLayout{
        .ego_feature_count = sim_layout.ego_feature_count,
        .reward_coefficient_count = sim_layout.reward_coefficient_count,
        .goal_feature_count = sim_layout.goal_feature_count,
        .context_feature_count = sim_layout.context_feature_count,
        .partner_slot_count = sim_layout.partner_slot_count,
        .partner_feature_count = sim_layout.partner_feature_count,
        .lane_slot_count = sim_layout.lane_slot_count,
        .lane_feature_count = sim_layout.lane_feature_count,
        .boundary_slot_count = sim_layout.boundary_slot_count,
        .boundary_feature_count = sim_layout.boundary_feature_count,
        .traffic_control_slot_count = sim_layout.traffic_control_slot_count,
        .traffic_control_feature_count = sim_layout.traffic_control_feature_count,
        .traffic_control_type_count = sim_layout.traffic_control_type_count,
        .traffic_control_state_count = sim_layout.traffic_control_state_count,
        .valid_count_feature_count = sim_layout.valid_count_feature_count,
        .critic_feature_count = sim_layout.critic_feature_count,
        .row_float_count = sim_layout.row_float_count,
    };
}

namespace {

// config_schema.py constraint modes (config_schema.py:19-25, checked by _validate_value_constraint).
std::string schema_error(const char *key, const char *message) {
    return std::format("Invalid OpenGigaFlow configuration at env.{}: {}", key, message);
}

std::string positive_int(const char *key, int value) {
    return value > 0 ? std::string() : schema_error(key, "must be a positive integer");
}
std::string nonnegative_int(const char *key, int value) {
    return value >= 0 ? std::string() : schema_error(key, "must be a non-negative integer");
}
std::string positive_number(const char *key, double value) {
    return std::isfinite(value) && value > 0.0 ? std::string() : schema_error(key, "must be positive");
}
std::string nonnegative_number(const char *key, double value) {
    return std::isfinite(value) && value >= 0.0 ? std::string() : schema_error(key, "must be non-negative");
}
std::string probability(const char *key, double value) {
    return std::isfinite(value) && value >= 0.0 && value <= 1.0 ? std::string() : schema_error(key, "must be in [0, 1]");
}
// env.brake_limit_random_max_mps2 (ours): the upper end of the draw U(5, value), so above the reference's limit of
// 5 m/s^2; 20 m/s^2 is twice what a car's tyres give
std::string brake_limit_random_max(const char *key, double value) {
    return std::isfinite(value) && value > 5.0 && value <= 20.0 ? std::string()
                                                                 : schema_error(key, "must be null or above 5 and at most 20");
}
// env.accel_scale_random_max (ours): the top of C_acc's draw, so above the reference's 1.5; 4 x 2.5 m/s^2 = 10 m/s^2 is
// about what a car's tyres give
std::string accel_scale_random_max(const char *key, double value) {
    return std::isfinite(value) && value > 1.5 && value <= 4.0 ? std::string()
                                                                : schema_error(key, "must be null or above 1.5 and at most 4");
}
// The car's options (ours, sim/README.md "The car's options"): null, or above the value of the evaluations and at most a
// ceiling (the same bounds as sim_validate_env_config)
std::string null_or_above(const char *key, const SimOptionalDouble &value, double above, double at_most) {
    if (!value.has_value || (std::isfinite(value.value) && value.value > above && value.value <= at_most)) {
        return std::string();
    }
    return schema_error(key, std::format("must be null or above {} and at most {}", above, at_most).c_str());
}
std::string finite_number(const char *key, double value) {
    return std::isfinite(value) ? std::string() : schema_error(key, "must be finite");
}

// DriveEnvConfig field constraints (config_schema.py:162-284), in field order.
std::string field_constraint_error(const SimEnvConfig &c) {
    const std::string checks[] = {
        positive_int("num_agents", c.num_agents),
        positive_int("min_agents_per_env", c.min_agents_per_env),
        positive_int("max_agents_per_env", c.max_agents_per_env),
        positive_number("dt", c.dt),
        positive_number("base_max_speed_mps", c.base_max_speed_mps),
        c.max_speed_mps.has_value ? positive_number("max_speed_mps", c.max_speed_mps.value) : std::string(),
        positive_number("conditioning_speed_scale", c.conditioning_speed_scale),
        c.brake_limit_random_max_mps2.has_value
            ? brake_limit_random_max("brake_limit_random_max_mps2", c.brake_limit_random_max_mps2.value)
            : std::string(),
        c.accel_scale_random_max.has_value
            ? accel_scale_random_max("accel_scale_random_max", c.accel_scale_random_max.value)
            : std::string(),
        null_or_above("steer_limit_random_max_rad", c.steer_limit_random_max_rad, 0.55, 1.2),
        null_or_above("lateral_limit_random_max_mps2", c.lateral_limit_random_max_mps2, 4.0, 12.0),
        null_or_above("swerve_jerk_mps3", c.swerve_jerk_mps3, 4.0, 40.0),
        c.grip_circle && !c.brake_limit_random_max_mps2.has_value
            ? schema_error("grip_circle", "needs env.brake_limit_random_max_mps2, the circle's radius")
            : std::string(),
        null_or_above("rear_axle_random_max_ratio", c.rear_axle_random_max_ratio, 0.28, 0.5),
        null_or_above("understeer_random_max_s2pm2", c.understeer_random_max_s2pm2, 0.0, 0.01),
        null_or_above("steer_lag_random_max_s", c.steer_lag_random_max_s, 0.0, 1.0),
        null_or_above("accel_lag_random_max_s", c.accel_lag_random_max_s, 0.0, 1.0),
        null_or_above("steer_offset_random_max_rad", c.steer_offset_random_max_rad, 0.0, 0.3),
        probability("spawn_lateral_offset_max_frac", c.spawn_lateral_offset_max_frac),
        nonnegative_number("spawn_heading_max_deg", c.spawn_heading_max_deg),
        nonnegative_number("pose_noise_xy_m", c.pose_noise_xy_m),
        nonnegative_number("pose_noise_yaw_deg", c.pose_noise_yaw_deg),
        probability("speed_limit_random_prob", c.speed_limit_random_prob),
        nonnegative_number("speed_limit_random_delta_mps", c.speed_limit_random_delta_mps),
        nonnegative_number("speed_limit_random_min_mps", c.speed_limit_random_min_mps),
        nonnegative_number("speed_limit_random_max_mps", c.speed_limit_random_max_mps),
        probability("wreck_clear_share", c.wreck_clear_share),
        nonnegative_number("red_light_train_front_margin_m", c.red_light_train_front_margin_m),
        positive_number("traffic_light_green_min_s", c.traffic_light_green_min_s),
        positive_number("traffic_light_yellow_min_s", c.traffic_light_yellow_min_s),
        positive_number("traffic_light_yellow_max_s", c.traffic_light_yellow_max_s),
        positive_int("scenario_length", c.scenario_length),
        nonnegative_int("resample_frequency", c.resample_frequency),
        probability("inactive_agent_threshold", c.inactive_agent_threshold),
        nonnegative_int("init_step", c.init_step),
        positive_int("init_step_min_horizon", c.init_step_min_horizon),
        positive_number("pdm_horizon_s", c.pdm_horizon_s),
        positive_number("goal_radius", c.goal_radius),
        nonnegative_number("goal_speed", c.goal_speed),
        c.parking_goal_share.has_value ? probability("parking_goal_share", c.parking_goal_share.value) : std::string(),
        positive_int("num_goals", c.num_goals),
        probability("turn_gate_share", c.turn_gate_share),
        positive_number("turn_gate_radius_max", c.turn_gate_radius_max),
        nonnegative_number("min_goal_spacing", c.min_goal_spacing),
        positive_number("max_goal_spacing", c.max_goal_spacing),
        nonnegative_number("goal_heading_max_deg", c.goal_heading_max_deg),
        finite_number("reward_goal", c.reward_goal),
        finite_number("reward_collision", c.reward_collision),
        finite_number("reward_offroad", c.reward_offroad),
        finite_number("reward_stop_line", c.reward_stop_line),
        finite_number("reward_comfort", c.reward_comfort),
        finite_number("reward_lane_align", c.reward_lane_align),
        finite_number("reward_vel_align", c.reward_vel_align),
        finite_number("reward_lane_center", c.reward_lane_center),
        finite_number("reward_center_bias", c.reward_center_bias),
        finite_number("reward_velocity", c.reward_velocity),
        finite_number("reward_reverse", c.reward_reverse),
        finite_number("reward_timestep", c.reward_timestep),
        finite_number("reward_overspeed", c.reward_overspeed),
        probability("carl_lane_center_strength", c.carl_lane_center_strength),
        probability("carl_wrong_way_strength", c.carl_wrong_way_strength),
        probability("carl_overspeed_strength", c.carl_overspeed_strength),
        probability("carl_reverse_strength", c.carl_reverse_strength),
        probability("carl_comfort_strength", c.carl_comfort_strength),
        nonnegative_number("carl_terminal_penalty", c.carl_terminal_penalty),
        nonnegative_number("carl_velocity_reward", c.carl_velocity_reward),
        nonnegative_number("carl_share_length_m", c.carl_share_length_m),
        nonnegative_number("human_pose_reward", c.human_pose_reward),
        positive_number("human_pose_reward_radius_m", c.human_pose_reward_radius_m),
        positive_number("human_pose_reward_along_radius_m", c.human_pose_reward_along_radius_m),
        positive_int("num_maps", c.num_maps),
        nonnegative_int("obs_slots_lane_n", c.obs_slots_lane_n),
        nonnegative_int("obs_slots_boundary_n", c.obs_slots_boundary_n),
        nonnegative_int("obs_slots_partners_n", c.obs_slots_partners_n),
        nonnegative_int("obs_slots_traffic_controls_n", c.obs_slots_traffic_controls_n),
        probability("obs_dropout_lane", c.obs_dropout_lane),
        probability("obs_dropout_boundary", c.obs_dropout_boundary),
        positive_int("obs_lane_stride", c.obs_lane_stride),
        positive_int("obs_boundary_stride", c.obs_boundary_stride),
        positive_number("obs_norm_speed_mps", c.obs_norm_speed_mps),
        positive_number("obs_norm_goal_offset_m", c.obs_norm_goal_offset_m),
        positive_number("obs_norm_xy_offset_m", c.obs_norm_xy_offset_m),
        positive_number("obs_norm_veh_length_m", c.obs_norm_veh_length_m),
        positive_number("obs_norm_veh_width_m", c.obs_norm_veh_width_m),
        positive_number("obs_norm_road_seg_length_m", c.obs_norm_road_seg_length_m),
        positive_number("obs_norm_road_seg_width_m", c.obs_norm_road_seg_width_m),
        positive_number("obs_norm_z_m", c.obs_norm_z_m),
        nonnegative_number("eval_perceived_size_margin_m", c.eval_perceived_size_margin_m),
        nonnegative_number("obs_partner_split_length_m", c.obs_partner_split_length_m),
        nonnegative_number("obs_lane_width_clip_min_m", c.obs_lane_width_clip_min_m),
        nonnegative_number("obs_lane_width_clip_max_m", c.obs_lane_width_clip_max_m),
        nonnegative_number("eval_standstill_jerk_deadband_mps3", c.eval_standstill_jerk_deadband_mps3),
        positive_number("obs_range_road_front_m", c.obs_range_road_front_m),
        positive_number("obs_range_road_behind_m", c.obs_range_road_behind_m),
        positive_number("obs_range_road_side_m", c.obs_range_road_side_m),
        positive_number("obs_range_partner_m", c.obs_range_partner_m),
        positive_number("obs_range_traffic_control_m", c.obs_range_traffic_control_m),
        probability("partner_blindness_prob", c.partner_blindness_prob),
        probability("partner_blindness_prob_min", c.partner_blindness_prob_min),
        probability("partner_blindness_trigger_prob", c.partner_blindness_trigger_prob),
        positive_number("partner_blindness_duration_seconds", c.partner_blindness_duration_seconds),
        probability("phantom_braking_prob", c.phantom_braking_prob),
        probability("phantom_braking_trigger_prob", c.phantom_braking_trigger_prob),
        positive_number("phantom_braking_duration_seconds", c.phantom_braking_duration_seconds),
        nonnegative_number("scripted_pedestrian_ratio", c.scripted_pedestrian_ratio),
    };
    for (const std::string &error : checks) {
        if (!error.empty()) return error;
    }
    return {};
}

// _validate_cross_field_constraints, the env part (config_schema.py:513-552); eval_mode is 0 in training.
std::string cross_field_error(const SimEnvConfig &c) {
    if (c.min_agents_per_env > c.max_agents_per_env) {
        return schema_error("min_agents_per_env", "must not exceed env.max_agents_per_env");
    }
    if (c.num_agents < c.min_agents_per_env) {
        return schema_error("num_agents", "must be at least env.min_agents_per_env");
    }
    if (c.init_step >= c.scenario_length) {
        return schema_error("init_step", "must be smaller than env.scenario_length");
    }
    if (c.min_goal_spacing > c.max_goal_spacing) {
        return schema_error("min_goal_spacing", "must not exceed env.max_goal_spacing");
    }
    if (c.partner_blindness_prob_min > c.partner_blindness_prob) {
        return schema_error("partner_blindness_prob_min", "must not exceed env.partner_blindness_prob");
    }
    if (c.preload_map_cache && !c.use_map_cache) {
        return schema_error("preload_map_cache", "requires env.use_map_cache to be true");
    }
    if (c.reward_randomization && !c.reward_conditioning) {
        return schema_error("reward_randomization", "requires env.reward_conditioning");
    }
    if ((c.goal_source == SIM_GOAL_SOURCE_GT || c.goal_source == SIM_GOAL_SOURCE_GT_MAP)
        && c.simulation_mode != SIM_SIMULATION_MODE_REPLAY) {
        return schema_error("goal_source", "'gt' and 'gt_map' are only supported in replay mode");
    }
    if (c.stagger_first_episode && c.init_step + c.init_step_min_horizon > c.scenario_length) {
        return schema_error("stagger_first_episode",
                            "requires env.init_step + env.init_step_min_horizon <= env.scenario_length");
    }
    if (c.eval_training_render) {
        return schema_error("eval_training_render", "requires env.eval_mode");
    }
    return {};
}

}  // namespace

std::string env_config_error(const SimEnvConfig &env_config) {
    std::string error = field_constraint_error(env_config);
    if (error.empty()) error = cross_field_error(env_config);
    if (!error.empty()) return error;
    char sim_error[SIM_ERROR_CAPACITY] = {};
    if (sim_validate_env_config(&env_config, sim_error, sizeof sim_error) != 0) return sim_error;
    return {};
}

std::string resolve_resource_path(const std::string &path) {
    if (path.empty() || path.front() == '/') return path;
    const char *resource_root = std::getenv("SPC_RESOURCE_ROOT");
    const std::string root = resource_root != nullptr && resource_root[0] != '\0' ? resource_root : SPC_REPO_ROOT;
    return (std::filesystem::path(root) / path).string();
}

std::string resolve_map_dir(const SimEnvConfig &env_config) { return resolve_resource_path(env_config.map_dir); }

void set_resource_root(const std::string &resource_root) {
    if (resource_root.empty()) return;
    SPC_CHECK(setenv("SPC_RESOURCE_ROOT", resource_root.c_str(), 1) == 0, "setenv SPC_RESOURCE_ROOT={}", resource_root);
}

std::vector<std::string> list_map_files(const SimEnvConfig &env_config) {
    std::string map_dir = resolve_map_dir(env_config);
    if (map_dir.empty()) throw EnvError("Invalid OpenGigaFlow configuration at env.map_dir: must be a non-empty path");
    std::error_code error;
    std::vector<std::string> map_files;
    if (std::filesystem::is_regular_file(map_dir, error) && map_dir.ends_with(".bin")) {
        map_files.push_back(map_dir);  // drive.py:409-410: one .bin pins training to that map
    } else if (std::filesystem::is_directory(map_dir, error)) {
        // drive.py:412 sorted(os.path.join(map_dir, f) for f in os.listdir(map_dir) if f.endswith(".bin"))
        std::string prefix = map_dir.ends_with('/') ? map_dir : map_dir + "/";
        for (const std::filesystem::directory_entry &entry : std::filesystem::directory_iterator(map_dir)) {
            std::string name = entry.path().filename().string();
            if (name.ends_with(".bin")) map_files.push_back(prefix + name);
        }
        std::sort(map_files.begin(), map_files.end());  // byte order = Python's code point order for UTF-8
    } else {
        throw EnvError(std::format("Invalid OpenGigaFlow configuration at env.map_dir: path does not exist: {}", map_dir));
    }
    int available_maps = static_cast<int>(map_files.size());
    if (available_maps == 0) {
        throw EnvError(std::format("Invalid OpenGigaFlow configuration at env.map_dir: contains no .bin maps ({})", map_dir));
    }
    if (env_config.num_maps > available_maps) {
        throw EnvError(std::format("Invalid OpenGigaFlow configuration at env.num_maps: requests {} maps but only {} "
                                   "are available",
                                   env_config.num_maps, available_maps));
    }
    if (!env_config.allow_map_subset && env_config.num_maps < available_maps) {
        throw EnvError(std::format("Invalid OpenGigaFlow configuration at env.num_maps: requests {} of {} available "
                                   "maps; set env.num_maps={} or env.allow_map_subset=true",
                                   env_config.num_maps, available_maps, available_maps));
    }
    return map_files;
}

std::vector<std::string> cache_domain_map_files(std::span<const std::string> map_files, CacheDomainShare share) {
    constexpr double kMapSpreadStep = 0.6180339887498949;  // drive.py MAP_SPREAD_STEP
    SPC_CHECK(share.start >= 0.0 && share.start < share.end && share.end <= 1.0, "cache domain share [{}, {})",
              share.start, share.end);
    const size_t map_count = map_files.size();
    std::vector<size_t> spread_order(map_count);
    std::iota(spread_order.begin(), spread_order.end(), size_t{0});
    // sorted(range(n), key=lambda i: (i * MAP_SPREAD_STEP) % 1.0): Python's % equals fmod for non-negative values
    std::stable_sort(spread_order.begin(), spread_order.end(), [](size_t a, size_t b) {
        return std::fmod(static_cast<double>(a) * kMapSpreadStep, 1.0)
            < std::fmod(static_cast<double>(b) * kMapSpreadStep, 1.0);
    });
    size_t first = static_cast<size_t>(share.start * static_cast<double>(map_count));
    size_t last = std::max(static_cast<size_t>(share.end * static_cast<double>(map_count)), first + 1);
    first = std::min(first, map_count);  // Python slices clamp
    last = std::min(last, map_count);
    std::vector<size_t> selected(spread_order.begin() + static_cast<std::ptrdiff_t>(first),
                                 spread_order.begin() + static_cast<std::ptrdiff_t>(last));
    std::sort(selected.begin(), selected.end());
    std::vector<std::string> domain_maps;
    for (size_t map_idx : selected) domain_maps.push_back(map_files[map_idx]);
    return domain_maps;
}

}  // namespace spc
