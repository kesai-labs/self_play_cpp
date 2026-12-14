#include "cosim/cosim_env.hpp"

#include "config/reflect.hpp"
#include "cosim/alpasim_bridge.hpp"

#include <algorithm>
#include <cmath>
#include <format>
#include <string_view>
#include <utility>
#include <vector>

namespace spc {

namespace {

// arch.py CLEAN_EVAL_OVERRIDES: the benchmark's clean-eval profile, as YAML scalars
constexpr std::pair<std::string_view, std::string_view> kCleanEvalOverrides[] = {
    {"obs_dropout_lane", "0.0"},
    {"obs_dropout_boundary", "0.0"},
    {"partner_blindness_prob", "0.0"},
    {"partner_blindness_prob_min", "0.0"},
    {"partner_blindness_trigger_prob", "0.0"},
    {"phantom_braking_prob", "0.0"},
    {"phantom_braking_trigger_prob", "0.0"},
    {"traffic_light_behavior", "stop"},
    {"reward_randomization", "false"},
    {"goal_speed", "3.0"},
    {"goal_radius", "10.0"},
    {"reward_collision", "3.0"},
    {"reward_offroad", "3.0"},
    {"reward_stop_line", "1.0"},
    {"reward_goal", "1.0"},
    {"reward_overspeed", "0.1"},
    {"reward_comfort", "0.05"},
    {"comfort_ignores_gas", "false"},  // ours: the pages' comfort metric is the reference's, whatever a run trained with
    {"reward_velocity", "0.0025"},
    {"reward_lane_align", "0.025"},
    {"reward_lane_center", "0.0075"},
    {"reward_timestep", "0.000025"},
    {"reward_reverse", "0.005"},
    {"spawn_lateral_offset_max_frac", "0.0"},
    {"spawn_heading_max_deg", "0.0"},
    {"pose_noise_xy_m", "0.0"},
    {"pose_noise_yaw_deg", "0.0"},
    {"speed_limit_random_prob", "0.0"},
    {"stagger_first_episode", "false"},
    {"scripted_pedestrian_ratio", "0.0"},
};

// shadow_ego.py: Drive() defaults for checkpoints whose config predates the keys (read with Python's `or`)
constexpr double kDefaultBaseMaxSpeedMps = 20.0;
constexpr double kDefaultConditioningSpeedScale = 1.5;

// A run with parking goals (sim/README.md "Parking goals"): no goal asks for a stop. The last one of a window counts at any
// speed, and the goal-speed column tells the policy so; goal_speed below is for the other runs.
void no_parking_goals(TrainerConfig &config) {
    if (config.env.parking_goal_share.has_value) config.env.parking_goal_share.value = 0.0;
}

std::expected<void, std::string> apply(TrainerConfig &config, std::string_view key, std::string_view value) {
    if (ConfigResult applied = config_apply_override(config, std::format("env.{}={}", key, value)); !applied) {
        return std::unexpected(std::format("shadow env setting env.{}={}: {}", key, value, applied.error()));
    }
    return {};
}

// arch.py COSIM_EVAL_OVERRIDES without cosim_eval_semantics (a constructor key, SimCosimSettings), in its order: the
// reference's values are kCosimPerceivedSizeMarginM and kCosimStandstillJerkDeadbandMps3 (cosim_env.hpp), the CARLA
// path passes its own settings
std::expected<void, std::string> apply_cosim_eval_overrides(TrainerConfig &config, double perceived_size_margin_m,
                                                            double standstill_jerk_deadband_mps3) {
    if (auto applied = apply(config, "eval_perceived_size_margin_m", cfg::format_scalar(perceived_size_margin_m));
        !applied) {
        return applied;
    }
    return apply(config, "eval_standstill_jerk_deadband_mps3", cfg::format_scalar(standstill_jerk_deadband_mps3));
}

// A limit of the ego that a setting names (ours): empty when it is unset or one that the run's agents were trained with
// and told, [low, the key's value], else what is wrong with it
std::string named_limit_error(const std::optional<double> &limit, std::string_view variable, std::string_view key_name,
                              const SimOptionalDouble &key, double low, std::string_view what, std::string_view unit,
                              std::string_view untrained_agents) {
    if (!limit) return {};
    if (!key.has_value) {
        return std::format("{}={} needs a run trained with env.{} (this run's agents {} and were not told)", variable,
                           cfg::format_scalar(*limit), key_name, untrained_agents);
    }
    if (!(low <= *limit && *limit <= key.value)) {
        return std::format("{}={} is outside the trained {} range [{:.1f}, {}] {} ({}={})", variable,
                           cfg::format_scalar(*limit), what, low, cfg::format_scalar(key.value), unit, key_name,
                           cfg::format_scalar(key.value));
    }
    return {};
}

// The steering limit that a co-simulation's car has and the run is told (ours): within what training drew; 0, the
// reference's, for a run without env.steer_limit_random_max_rad
double told_steer_limit_rad(const TrainerConfig &run, double car_limit_rad) {
    if (!run.env.steer_limit_random_max_rad.has_value || !(car_limit_rad > 0.0)) return 0.0;
    SimCosimConstants constants{};
    sim_cosim_constants(&constants);
    return std::clamp(car_limit_rad, constants.steer_limit_random_min_rad, run.env.steer_limit_random_max_rad.value);
}

// The understeer of a co-simulation's car behind its commands, as a run that was trained with understeering cars gets it
// (ours): within what training drew; 0 for a run without env.understeer_random_max_s2pm2
double shadow_understeer_s2pm2(const TrainerConfig &run, double car_understeer_s2pm2) {
    if (!run.env.understeer_random_max_s2pm2.has_value) return 0.0;
    return std::min(car_understeer_s2pm2, run.env.understeer_random_max_s2pm2.value);
}

}  // namespace

std::expected<CosimEnvSetup, std::string> cosim_carla_env_setup(const TrainerConfig &run,
                                                                const CosimCarlaSettings &settings) {
    TrainerConfig config = run;
    no_parking_goals(config);
    for (const auto &[key, value] : kCleanEvalOverrides) {
        if (auto applied = apply(config, key, value); !applied) return std::unexpected(applied.error());
    }
    // COSIM_PERCEIVED_SIZE_MARGIN_M and COSIM_STANDSTILL_JERK_DEADBAND_MPS3 (ours): the reference's values unless set
    if (!(std::isfinite(settings.perceived_size_margin_m) && settings.perceived_size_margin_m >= 0.0)) {
        return std::unexpected(std::format("COSIM_PERCEIVED_SIZE_MARGIN_M={} must be a number of metres >= 0",
                                           cfg::format_scalar(settings.perceived_size_margin_m)));
    }
    if (!(std::isfinite(settings.standstill_jerk_deadband_mps3) && settings.standstill_jerk_deadband_mps3 >= 0.0)) {
        return std::unexpected(std::format("COSIM_STANDSTILL_JERK_DEADBAND_MPS3={} must be a number of m/s^3 >= 0",
                                           cfg::format_scalar(settings.standstill_jerk_deadband_mps3)));
    }
    if (auto applied = apply_cosim_eval_overrides(config, settings.perceived_size_margin_m,
                                                  settings.standstill_jerk_deadband_mps3);
        !applied) {
        return std::unexpected(applied.error());
    }
    // Not in the reference: no neighbour cache, as in nuPlan's shadow env below. The cache holds 16-bit indices of
    // the map's grid entities (road segments), so the simulator refuses to build it for more than 65,535 of them
    // (map_data.h cache_neighbor_offsets), and Town13 has 251,000. Without it the reference's own function writes
    // the same road rows from the same cells in the same order (tests/sim/c_tests/test_drive_map_cache.c; the
    // goldens of tests/cosim/test_cosim_shadow.cpp were recorded with the cache), for one ego at no cost that shows
    // next to a CARLA tick.
    if (auto applied = apply(config, "use_neighbor_cache", "false"); !applied) return std::unexpected(applied.error());

    // cosim_max_speed_mps: inside the trained C_vel range of the run
    if (settings.max_speed_mps) {
        const double base = run.env.base_max_speed_mps != 0.0 ? run.env.base_max_speed_mps : kDefaultBaseMaxSpeedMps;
        const double scale =
            run.env.conditioning_speed_scale != 0.0 ? run.env.conditioning_speed_scale : kDefaultConditioningSpeedScale;
        const double low = base / scale, high = base * scale;
        const double cap = *settings.max_speed_mps;
        if (!(low <= cap && cap <= high)) {
            return std::unexpected(std::format(
                "COSIM_MAX_SPEED_MPS={} is outside the trained C_vel range [{:.1f}, {:.1f}] m/s (base_max_speed_mps={}, "
                "conditioning_speed_scale={})",
                cfg::format_scalar(cap), low, high, cfg::format_scalar(base), cfg::format_scalar(scale)));
        }
    }
    if (settings.obs_slots_partners_n && *settings.obs_slots_partners_n < 1) {
        return std::unexpected(
            std::format("COSIM_OBS_SLOTS_PARTNERS_N must be >= 1, got '{}'", *settings.obs_slots_partners_n));
    }
    // The ego's limits (ours): inside the range that the run's agents drew theirs from and were told
    // (sim_vec_env_create_cosim refuses the rest too, with the simulator's message)
    SimCosimConstants sim_constants{};
    sim_cosim_constants(&sim_constants);
    for (const std::string &refused : {
             named_limit_error(settings.brake_limit_mps2, "COSIM_BRAKE_LIMIT_MPS2", "brake_limit_random_max_mps2",
                               run.env.brake_limit_random_max_mps2, sim_constants.accel_long_norm, "braking", "m/s^2",
                               "all braked at the reference's 5 m/s^2"),
             named_limit_error(settings.steer_limit_rad, "COSIM_STEER_LIMIT_RAD", "steer_limit_random_max_rad",
                               run.env.steer_limit_random_max_rad, sim_constants.steer_limit_random_min_rad, "steering",
                               "rad", "all steered by the reference's 0.55 rad at most"),
             named_limit_error(settings.lateral_limit_mps2, "COSIM_LATERAL_LIMIT_MPS2", "lateral_limit_random_max_mps2",
                               run.env.lateral_limit_random_max_mps2, sim_constants.accel_lat_norm, "cornering", "m/s^2",
                               "all cornered at the reference's 4 m/s^2 at most"),
         }) {
        if (!refused.empty()) return std::unexpected(refused);
    }
    // COSIM_ACCEL_LIMIT_MPS2 (ours): C_acc = the cap / 2.5 m/s^2 inside the run's trained C_acc range, the reference's
    // [0.666, 1.5] or up to env.accel_scale_random_max (sim_vec_env_create_cosim refuses the rest too, after a CARLA
    // server has started)
    double accel_scale = 1.0;  // shadow_ego.py leaves conditioning_accel_scale at drive.py's 1.0
    if (settings.accel_limit_mps2) {
        SimCosimConstants constants{};
        sim_cosim_constants(&constants);
        const double low = constants.accel_scale_min;
        const double high = run.env.accel_scale_random_max.has_value ? run.env.accel_scale_random_max.value
                                                                     : constants.accel_scale_max;
        const double cap = *settings.accel_limit_mps2;
        accel_scale = cap / constants.accel_long_max;
        if (!(low <= accel_scale && accel_scale <= high)) {
            // the bounds are floats in the simulator: printed as floats, 0.666 and not 0.6660000085830688
            const auto as_float = [](double value) { return static_cast<float>(value); };
            return std::unexpected(std::format(
                "COSIM_ACCEL_LIMIT_MPS2={} is outside the trained acceleration range [{}, {}] m/s^2 (C_acc [{}, {}] "
                "times {} m/s^2)",
                cfg::format_scalar(cap), as_float(low * constants.accel_long_max),
                as_float(high * constants.accel_long_max), as_float(low), as_float(high),
                as_float(constants.accel_long_max)));
        }
    }
    // COSIM_GOAL_RADIUS_M (ours): over the clean-eval profile's 10 m, inside the range training draws it from
    if (settings.goal_radius_m) {
        SimCosimConstants constants{};
        sim_cosim_constants(&constants);
        const double radius = *settings.goal_radius_m;
        if (!(constants.goal_radius_min <= radius && radius <= constants.goal_radius_max)) {
            return std::unexpected(std::format("COSIM_GOAL_RADIUS_M={} is outside the trained goal radii [{:g}, {:g}] m",
                                               cfg::format_scalar(radius), constants.goal_radius_min,
                                               constants.goal_radius_max));
        }
        if (auto applied = apply(config, "goal_radius", cfg::format_scalar(radius)); !applied) {
            return std::unexpected(applied.error());
        }
    }

    // ShadowEgo._load_policy_and_env's structural keys
    const int agent_slots = run.env.max_agents_per_env;  // ShadowEgo.num_agents
    const std::pair<std::string_view, std::string> structural[] = {
        {"map_dir", cfg::format_scalar(settings.town_bin)},
        {"num_maps", "1"},
        {"num_agents", "1"},
        {"min_agents_per_env", "1"},
        {"goal_source", "external"},
        {"dt", cfg::format_scalar(settings.tick_dt)},
        {"scenario_length", std::to_string(kCosimMaxPolicySteps + kCosimScenarioLengthMarginSteps)},
        {"resample_frequency", "0"},
        {"termination_mode", "false"},
        {"collision_behavior", "ignore"},
        {"offroad_behavior", "ignore"},
        {"traffic_light_behavior", "ignore"},
        {"stop_sign_behavior", "ignore"},
    };
    for (const auto &[key, value] : structural) {
        if (auto applied = apply(config, key, value); !applied) return std::unexpected(applied.error());
    }
    if (settings.max_speed_mps) {
        if (auto applied = apply(config, "max_speed_mps", cfg::format_scalar(*settings.max_speed_mps)); !applied) {
            return std::unexpected(applied.error());
        }
    }
    if (settings.obs_slots_partners_n) {
        if (auto applied = apply(config, "obs_slots_partners_n", std::to_string(*settings.obs_slots_partners_n));
            !applied) {
            return std::unexpected(applied.error());
        }
    }
    CosimEnvSetup setup;
    setup.env = config.env;
    setup.cosim = SimCosimSettings{.partner_slots = agent_slots - 1,
                                   .eval_semantics = 1,
                                   .conditioning_accel_scale = accel_scale,
                                   .brake_limit_mps2 = settings.brake_limit_mps2.value_or(0.0),
                                   .steer_limit_rad = settings.steer_limit_rad.value_or(0.0),
                                   .lateral_limit_mps2 = settings.lateral_limit_mps2.value_or(0.0),
                                   .understeer_s2pm2 = 0.0};  // the pedal map's steering takes it out
    setup.agent_slots = agent_slots;
    char error[SIM_ERROR_CAPACITY] = {};
    if (sim_validate_env_config(&setup.env, error, sizeof error) != 0) {
        return std::unexpected(std::format("shadow env settings: {}", error));
    }
    return setup;
}

std::expected<CosimEnvSetup, std::string> cosim_nuplan_env_setup(const TrainerConfig &run,
                                                                 const CosimNuplanSettings &settings) {
    TrainerConfig config = run;
    no_parking_goals(config);
    for (const auto &[key, value] : kCleanEvalOverrides) {
        if (auto applied = apply(config, key, value); !applied) return std::unexpected(applied.error());
    }
    if (auto applied = apply_cosim_eval_overrides(config, kCosimPerceivedSizeMarginM, kCosimStandstillJerkDeadbandMps3);
        !applied) {
        return std::unexpected(applied.error());
    }
    // Not in the reference: no neighbour cache. The simulator fills it for every grid cell of the map, which on a
    // whole city takes seconds (6 s for Las Vegas on an idle desktop core: 94 % of the server's time for a scenario,
    // and the whole of the planner's first call), while one ego reads a few hundred cells in a scenario. Without it
    // the reference's own function writes the same rows from the same cells in the same order
    // (tests/sim/c_tests/test_drive_map_cache.c; the goldens of tests/cosim/test_nuplan_planner.cpp were recorded
    // with the cache). Before env_overrides, so `use_neighbor_cache: true` there brings it back for a comparison.
    if (auto applied = apply(config, "use_neighbor_cache", "false"); !applied) return std::unexpected(applied.error());
    // _resolve_arch's overrides: env_overrides first, then the structural keys (later keys of one dict win)
    for (const auto &[key, value] : settings.env_overrides) {
        if (auto applied = apply(config, key, value); !applied) return std::unexpected(applied.error());
    }
    const std::pair<std::string_view, std::string> structural[] = {
        {"map_dir", cfg::format_scalar(settings.city_bin)},
        {"num_maps", "1"},
        {"num_agents", "1"},
        {"min_agents_per_env", "1"},
        {"goal_source", "external"},
        // training semantics: a window's final goal clears only below goal_speed
        {"goal_reach_requires_speed", "true"},
        // lockstep with nuPlan's planning iterations, not the training dt
        {"dt", cfg::format_scalar(settings.dt)},
        {"scenario_length", std::to_string(settings.iterations + kCosimScenarioLengthMarginSteps)},
        {"resample_frequency", "0"},
        // the external sim owns the episode: termination_mode 1 would reset the pool, ego included
        {"termination_mode", "false"},
        // enforcement off (the flags still fire): a "stop" latch would freeze the ego for good
        {"collision_behavior", "ignore"},
        {"offroad_behavior", "ignore"},
        {"traffic_light_behavior", "ignore"},
    };
    for (const auto &[key, value] : structural) {
        if (auto applied = apply(config, key, value); !applied) return std::unexpected(applied.error());
    }
    SimCosimConstants constants{};
    sim_cosim_constants(&constants);
    CosimEnvSetup setup;
    setup.env = config.env;
    // C_acc conditioning: the jerk model's positive acceleration capped at the planner's cap instead of 2.5 m/s^2
    setup.cosim = SimCosimSettings{.partner_slots = settings.num_agents - 1,
                                   .eval_semantics = 1,
                                   .conditioning_accel_scale = kNuplanEgoAccelCapMps2 / constants.accel_long_max,
                                   .brake_limit_mps2 = 0.0,
                                   .steer_limit_rad = told_steer_limit_rad(run, kNuplanMaxSteeringRad),
                                   .lateral_limit_mps2 = 0.0,
                                   .understeer_s2pm2 = 0.0};  // nuPlan's car is kinematic
    setup.agent_slots = settings.num_agents;
    char error[SIM_ERROR_CAPACITY] = {};
    if (sim_validate_env_config(&setup.env, error, sizeof error) != 0) {
        return std::unexpected(std::format("shadow env settings: {}", error));
    }
    return setup;
}

double cosim_alpasim_max_speed_mps(const TrainerConfig &run) {
    return run.env.base_max_speed_mps * run.env.conditioning_speed_scale;
}

std::expected<CosimEnvSetup, std::string> cosim_alpasim_env_setup(const TrainerConfig &run,
                                                                  const CosimAlpasimSettings &settings) {
    TrainerConfig config = run;
    no_parking_goals(config);
    for (const auto &[key, value] : kCleanEvalOverrides) {
        if (auto applied = apply(config, key, value); !applied) return std::unexpected(applied.error());
    }
    if (auto applied = apply_cosim_eval_overrides(config, kCosimPerceivedSizeMarginM, kCosimStandstillJerkDeadbandMps3);
        !applied) {
        return std::unexpected(applied.error());
    }
    // shadow_env_kwargs' overrides, in the order ShadowScene builds them (each key once)
    std::vector<std::pair<std::string_view, std::string>> keys = {
        {"map_dir", cfg::format_scalar(settings.scene_bin)},
        {"num_maps", "1"},
        {"num_agents", "1"},
        {"simulation_mode", "replay"},
        {"control_mode", "control_sdc_only"},
        {"sdc_controller", "policy"},
        {"non_sdc_controller", "replay"},
    };
    if (settings.route_goals) {
        keys.insert(keys.end(), {{"goal_source", "route"},
                                 {"min_goal_spacing", "30.0"},
                                 {"max_goal_spacing", "30.0"},
                                 {"goal_regen_mode", "rolling"}});
    } else {
        keys.emplace_back("goal_source", "gt_map");
    }
    keys.emplace_back("goal_radius", cfg::format_scalar(settings.goal_radius.value_or(6.0)));
    const std::pair<std::string_view, std::string> rest[] = {
        {"max_speed_mps", cfg::format_scalar(cosim_alpasim_max_speed_mps(run))},
        {"init_step", std::to_string(settings.init_step)},
        {"scenario_length", std::to_string(settings.scenario_length)},
        {"resample_frequency", "0"},  // 0 disables scenario resampling
        {"collision_behavior", "ignore"},
        {"offroad_behavior", "ignore"},
        {"traffic_light_behavior", "ignore"},
        {"stop_sign_behavior", "ignore"},
        {"stagger_first_episode", "false"},
        {"reward_randomization", "false"},
        {"dt", cfg::format_scalar(settings.dt)},
    };
    keys.insert(keys.end(), std::begin(rest), std::end(rest));
    if (settings.partner_split_length_m > 0.0) {
        keys.emplace_back("obs_partner_split_length_m", cfg::format_scalar(settings.partner_split_length_m));
    }
    for (const auto &[key, value] : keys) {
        if (auto applied = apply(config, key, value); !applied) return std::unexpected(applied.error());
    }
    CosimEnvSetup setup;
    setup.env = config.env;
    // the steering angle at which the jerk model's car of this length turns as tightly as AlpaSim's at its limit
    const double car_limit_rad = std::atan(std::tan(kAlpasimSteeringLimitRad) / kAlpasimWheelbaseM
                                           * kDriveWheelbasePerLength * settings.ego_length_m);
    setup.cosim = SimCosimSettings{.partner_slots = 0,
                                   .eval_semantics = 1,
                                   .conditioning_accel_scale = 1.0,
                                   .brake_limit_mps2 = 0.0,
                                   .steer_limit_rad = told_steer_limit_rad(run, car_limit_rad),
                                   .lateral_limit_mps2 = 0.0,
                                   .understeer_s2pm2 = shadow_understeer_s2pm2(run, settings.understeer_s2pm2)};
    char error[SIM_ERROR_CAPACITY] = {};
    if (sim_validate_env_config(&setup.env, error, sizeof error) != 0) {
        return std::unexpected(std::format("shadow env settings: {}", error));
    }
    return setup;
}

}  // namespace spc
