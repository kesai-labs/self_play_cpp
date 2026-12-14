#include "cosim/cosim_shadow.hpp"

#include "cosim/cosim_npz.hpp"
#include "cosim/cosim_numeric.hpp"
#include "cosim/cosim_route_lanes.hpp"
#include "env/env_config.hpp"
#include "eval/eval_config.hpp"
#include "eval/eval_report.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <print>
#include <tuple>

namespace spc {

namespace fs = std::filesystem;

namespace {

constexpr double kFarAway = 1.0e6;              // arch.py FAR_AWAY: unused agent slots out of observation range
// a compact replay's traffic controls: those this near to the route, the margin of its roads (cosim_obs_replay.cpp)
constexpr float kReplayTrafficMarginM = 250.0f;
constexpr int kEgoObsSpeedIdx = 0;              // arch.py EGO_OBS_*: write_ego_obs's column order
constexpr int kEgoObsSteeringIdx = 3;
constexpr int kEgoObsAccelLongIdx = 4;
constexpr double kMinPartnerSizeM = 0.1;        // shadow_ego.py MIN_PARTNER_SIZE_M
constexpr const char *kTelemetryHeader =
    "step,current_speed,target_speed,ego_action,goal_cursor,goal_dist_m,"
    "near_light_dist_m,near_light_state,"
    "pd_infr_collision,pd_infr_offroad,pd_infr_red,pd_infr_stop,"
    "carla_infr_collision,carla_infr_offroad,carla_infr_red,carla_infr_stop";
// Not in the reference, only with CosimSettings::pedal_reverse (without it the file is the reference's byte for
// byte): CARLA's speed along the car's forward axis before the step (negative backwards; current_speed is its
// magnitude) and what the pedal map answered.
constexpr const char *kTelemetryPedalColumns = ",plant_speed,steer,throttle,brake,reverse";
// shadow_ego.py ACTOR_STATE / PARTNER_ROW columns
enum { kX, kY, kZ, kYawDeg, kVx, kVy, kVz, kAngularVelocityZ, kAccelX, kAccelY };
enum { kBoxZ = 10, kExtentX, kExtentY, kExtentZ, kIsWalker, kIsTwoWheeler, kActorId };

std::optional<std::string> environment(const char *name) {
    const char *value = std::getenv(name);
    if (value == nullptr) return std::nullopt;
    return std::string(value);
}

std::string trimmed(std::string_view text) {
    const size_t first = text.find_first_not_of(" \t\n\r\f\v");
    if (first == std::string_view::npos) return {};
    const size_t last = text.find_last_not_of(" \t\n\r\f\v");
    return std::string(text.substr(first, last - first + 1));
}

// Python's float(text) for the forms an environment variable holds.
std::expected<double, std::string> python_float(std::string_view text) {
    const std::string value = trimmed(text);
    double result = 0.0;
    auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), result);
    if (value.empty() || error != std::errc{} || end != value.data() + value.size()) {
        return std::unexpected(std::format("could not convert string to float: '{}'", text));
    }
    return result;
}

std::expected<int64_t, std::string> python_int(std::string_view text) {
    std::string value = trimmed(text);
    if (!value.empty() && value[0] == '+') value.erase(0, 1);
    int64_t result = 0;
    auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), result);
    if (value.empty() || error != std::errc{} || end != value.data() + value.size()) {
        return std::unexpected(std::format("invalid literal for int() with base 10: '{}'", text));
    }
    return result;
}

std::expected<bool, std::string> env_flag(const char *name, const char *default_value) {
    const std::string raw = environment(name).value_or(default_value);
    if (raw != "0" && raw != "1") return std::unexpected(std::format("{} must be '0' or '1', got '{}'", name, raw));
    return raw == "1";
}

// A setting of ours that is a finite number >= 0 in the given unit; unset or empty: the reference's value.
std::expected<double, std::string> env_nonnegative(const char *name, double reference_value, std::string_view unit) {
    const std::string raw = environment(name).value_or("");
    if (raw.empty()) return reference_value;
    auto value = python_float(raw);
    if (!value) return std::unexpected(std::format("{}: {}", name, value.error()));
    if (!(std::isfinite(*value) && *value >= 0.0)) {
        return std::unexpected(std::format("{} must be a number of {} >= 0 (unset: the reference's {}), got '{}'", name,
                                           unit, python_float_repr(reference_value), raw));
    }
    return *value;
}

// json.dumps of the world log's meta: Python's float repr for the numbers
std::string json_string(std::string_view text) {
    std::string out = "\"";
    for (char character : text) {
        if (character == '"' || character == '\\') out += '\\';
        out += character;
    }
    return out + "\"";
}

}  // namespace

std::expected<CosimSettings, std::string> cosim_settings_from_environment(const std::string &default_town_bin_dir) {
    CosimSettings settings;
    if (auto device = environment("COSIM_DEVICE"); device && !device->empty() && *device != "cpu") {
        return std::unexpected(std::format("COSIM_DEVICE={}: this policy server runs the policy on the CPU", *device));
    }
    const std::string max_speed = environment("COSIM_MAX_SPEED_MPS").value_or("30");
    if (max_speed.empty()) {
        settings.max_speed_mps.reset();
    } else {
        auto value = python_float(max_speed);
        if (!value) return std::unexpected(std::format("COSIM_MAX_SPEED_MPS: {}", value.error()));
        settings.max_speed_mps = *value;
    }
    auto zero = env_flag("COSIM_ZERO_PARTNER_STOPPED_TIME", "1");
    if (!zero) return std::unexpected(zero.error());
    settings.zero_partner_stopped_time = *zero;
    auto yellow_margin = env_flag("COSIM_PEDAL_YELLOW_MARGIN", "1");
    if (!yellow_margin) return std::unexpected(yellow_margin.error());
    settings.pedal_yellow_margin = *yellow_margin;
    auto reverse = env_flag("COSIM_PEDAL_REVERSE", "0");
    if (!reverse) return std::unexpected(reverse.error());
    settings.pedal_reverse = *reverse;
    auto slip_forward_only = env_flag("COSIM_SLIP_FORWARD_ONLY", "0");
    if (!slip_forward_only) return std::unexpected(slip_forward_only.error());
    settings.slip_forward_only = *slip_forward_only;
    auto stop_sign_lane_lines = env_flag("COSIM_STOP_SIGN_LANE_LINES", "0");
    if (!stop_sign_lane_lines) return std::unexpected(stop_sign_lane_lines.error());
    settings.stop_sign_lane_lines = *stop_sign_lane_lines;
    // not in the reference: the ego's limits, unset or empty is its 5 m/s^2, 0.55 rad and 4 m/s^2
    // (cosim_carla_env_setup checks the run's trained ranges)
    const std::tuple<const char *, const char *, std::optional<double> *> limits[] = {
        {"COSIM_BRAKE_LIMIT_MPS2", "m/s^2", &settings.brake_limit_mps2},
        {"COSIM_STEER_LIMIT_RAD", "rad", &settings.steer_limit_rad},
        {"COSIM_LATERAL_LIMIT_MPS2", "m/s^2", &settings.lateral_limit_mps2},
    };
    for (const auto &[variable, unit, limit] : limits) {
        const std::string text = environment(variable).value_or("");
        if (text.empty()) continue;
        auto value = python_float(text);
        if (!value) return std::unexpected(std::format("{}: {}", variable, value.error()));
        if (!(std::isfinite(*value) && *value > 0.0)) {
            return std::unexpected(std::format("{} must be a positive number of {}, got '{}'", variable, unit, text));
        }
        *limit = *value;
    }
    // not in the reference: unset or empty is its C_acc 1 (cosim_carla_env_setup checks the trained C_acc range)
    if (const std::string accel = environment("COSIM_ACCEL_LIMIT_MPS2").value_or(""); !accel.empty()) {
        auto value = python_float(accel);
        if (!value) return std::unexpected(std::format("COSIM_ACCEL_LIMIT_MPS2: {}", value.error()));
        if (!(std::isfinite(*value) && *value > 0.0)) {
            return std::unexpected(
                std::format("COSIM_ACCEL_LIMIT_MPS2 must be a positive number of m/s^2, got '{}'", accel));
        }
        settings.accel_limit_mps2 = *value;
    }
    // not in the reference: unset or empty is its 10 m (cosim_carla_env_setup checks the trained range)
    if (const std::string radius = environment("COSIM_GOAL_RADIUS_M").value_or(""); !radius.empty()) {
        auto value = python_float(radius);
        if (!value) return std::unexpected(std::format("COSIM_GOAL_RADIUS_M: {}", value.error()));
        if (!(std::isfinite(*value) && *value > 0.0)) {
            return std::unexpected(
                std::format("COSIM_GOAL_RADIUS_M must be a positive number of metres, got '{}'", radius));
        }
        settings.goal_radius_m = *value;
    }
    auto route_goal_lanes = env_flag("COSIM_ROUTE_GOAL_LANES", "0");
    if (!route_goal_lanes) return std::unexpected(route_goal_lanes.error());
    settings.route_goal_lanes = *route_goal_lanes;
    // not in the reference: unset or empty is no gates (ShadowEgo::create checks the range)
    if (const std::string radius = environment("COSIM_GATE_GOAL_RADIUS_M").value_or(""); !radius.empty()) {
        auto value = python_float(radius);
        if (!value) return std::unexpected(std::format("COSIM_GATE_GOAL_RADIUS_M: {}", value.error()));
        if (!(std::isfinite(*value) && *value > 0.0)) {
            return std::unexpected(
                std::format("COSIM_GATE_GOAL_RADIUS_M must be a positive number of metres, got '{}'", radius));
        }
        settings.gate_goal_radius_m = *value;
    }
    auto pad = python_float(environment("COSIM_VRU_SIZE_PAD_M").value_or("0.8"));
    if (!pad) return std::unexpected(std::format("COSIM_VRU_SIZE_PAD_M: {}", pad.error()));
    if (!(*pad >= 0.0)) return std::unexpected(std::format("COSIM_VRU_SIZE_PAD_M must be >= 0, got {}", *pad));
    settings.vru_size_pad_m = *pad;
    // not in the reference, which pads a two-wheeler as a walker: unset or empty is 0, the true box
    if (const std::string two_wheeler_pad = environment("COSIM_TWO_WHEELER_SIZE_PAD_M").value_or("");
        !two_wheeler_pad.empty()) {
        auto value = python_float(two_wheeler_pad);
        if (!value) return std::unexpected(std::format("COSIM_TWO_WHEELER_SIZE_PAD_M: {}", value.error()));
        if (!(std::isfinite(*value) && *value >= 0.0)) {
            return std::unexpected(std::format(
                "COSIM_TWO_WHEELER_SIZE_PAD_M must be a number of metres >= 0 (unset: 0), got '{}'", two_wheeler_pad));
        }
        settings.two_wheeler_size_pad_m = *value;
    }
    // not in the reference: unset or empty is its value (cosim_env.hpp)
    auto margin = env_nonnegative("COSIM_PERCEIVED_SIZE_MARGIN_M", kCosimPerceivedSizeMarginM, "metres");
    if (!margin) return std::unexpected(margin.error());
    settings.perceived_size_margin_m = *margin;
    auto deadband = env_nonnegative("COSIM_STANDSTILL_JERK_DEADBAND_MPS3", kCosimStandstillJerkDeadbandMps3, "m/s^3");
    if (!deadband) return std::unexpected(deadband.error());
    settings.standstill_jerk_deadband_mps3 = *deadband;
    const std::string slots = environment("COSIM_OBS_SLOTS_PARTNERS_N").value_or("40");
    if (slots.empty()) {
        settings.obs_slots_partners_n.reset();
    } else {
        auto value = python_int(slots);
        if (!value) return std::unexpected(std::format("COSIM_OBS_SLOTS_PARTNERS_N: {}", value.error()));
        if (*value < 1) return std::unexpected(std::format("COSIM_OBS_SLOTS_PARTNERS_N must be >= 1, got '{}'", slots));
        settings.obs_slots_partners_n = static_cast<int>(*value);
    }
    std::string town_bin_dir = environment("COSIM_TOWN_BIN_DIR").value_or("");
    if (town_bin_dir.empty()) town_bin_dir = default_town_bin_dir;
    bool has_town = false;
    std::error_code error;
    for (const fs::directory_entry &entry : fs::directory_iterator(town_bin_dir, error)) {
        const std::string name = entry.path().filename().string();
        if (name.starts_with("opendrive__") && name.ends_with(".bin")) has_town = true;
    }
    if (!has_town) {
        return std::unexpected(
            std::format("COSIM_TOWN_BIN_DIR='{}' holds no opendrive__<Town>.bin town map", town_bin_dir));
    }
    settings.town_bin_dir = fs::weakly_canonical(fs::absolute(town_bin_dir)).string();
    settings.telemetry_dir = environment("COSIM_TELEMETRY").value_or("");
    settings.obs_html_dir = environment("COSIM_OBS_HTML").value_or("");
    settings.world_log_dir = environment("COSIM_WORLD_LOG").value_or("");
    auto max_steps = python_int(environment("COSIM_OBS_HTML_MAX_STEPS").value_or("12000"));
    if (!max_steps) return std::unexpected(std::format("COSIM_OBS_HTML_MAX_STEPS: {}", max_steps.error()));
    settings.obs_html_max_steps = static_cast<int>(*max_steps);
    auto max_parts = python_int(environment("COSIM_OBS_HTML_MAX_PARTS").value_or("1"));
    if (!max_parts) return std::unexpected(std::format("COSIM_OBS_HTML_MAX_PARTS: {}", max_parts.error()));
    if (*max_parts < 0) {
        return std::unexpected(std::format("COSIM_OBS_HTML_MAX_PARTS must be >= 0 (0: the whole route), got {}", *max_parts));
    }
    settings.obs_html_max_parts = static_cast<int>(*max_parts);
    auto compact = python_int(environment("COSIM_OBS_HTML_COMPACT").value_or("0"));
    if (!compact) return std::unexpected(std::format("COSIM_OBS_HTML_COMPACT: {}", compact.error()));
    if (*compact < 0 || *compact > 1000000) {
        return std::unexpected(std::format(
            "COSIM_OBS_HTML_COMPACT must be 0 (every agent slot of a frame) or a number of partners to keep, got {}",
            *compact));
    }
    settings.obs_html_compact = static_cast<int>(*compact);
    auto render = env_flag("COSIM_OBS_HTML_RENDER", "1");
    if (!render) return std::unexpected(render.error());
    settings.obs_html_render = *render;
    return settings;
}

ShadowEgo::~ShadowEgo() {
    if (telemetry_file_ != nullptr) std::fclose(telemetry_file_);
    drive_worker_destroy(worker_);
}

std::expected<std::unique_ptr<ShadowEgo>, std::string> ShadowEgo::create(const std::string &model_path,
                                                                         const std::string &route_tag,
                                                                         const CosimSettings &settings,
                                                                         std::optional<CosimPolicyFunction> policy) {
    std::error_code error;
    const fs::path checkpoint = fs::weakly_canonical(fs::absolute(model_path), error);
    if (error || !fs::is_regular_file(checkpoint)) {
        return std::unexpected(std::format("no checkpoint file at {}", checkpoint.string()));
    }
    std::unique_ptr<ShadowEgo> shadow(new ShadowEgo());
    shadow->model_path_ = checkpoint.string();
    shadow->route_tag_ = route_tag;
    shadow->settings_ = settings;
    // the run's settings: config_full.yaml beside the model (or one level up), else config.yaml
    // (config_load_run_settings)
    auto run_settings = config_load_run_settings(eval_resolve_run_dir(shadow->model_path_));
    if (!run_settings) return std::unexpected(std::format("the run's settings: {}", run_settings.error()));
    shadow->run_config_ = std::move(run_settings->config);
    // ShadowEgo.__init__ checks the speed cap against the run's trained range at once
    CosimCarlaSettings check{.town_bin = "unused.bin", .tick_dt = 0.05, .max_speed_mps = settings.max_speed_mps,
                             .obs_slots_partners_n = settings.obs_slots_partners_n,
                             .brake_limit_mps2 = settings.brake_limit_mps2,
                             .steer_limit_rad = settings.steer_limit_rad,
                             .lateral_limit_mps2 = settings.lateral_limit_mps2,
                             .accel_limit_mps2 = settings.accel_limit_mps2,
                             .goal_radius_m = settings.goal_radius_m,
                             .perceived_size_margin_m = settings.perceived_size_margin_m,
                             .standstill_jerk_deadband_mps3 = settings.standstill_jerk_deadband_mps3};
    auto checked = cosim_carla_env_setup(shadow->run_config_, check);
    if (!checked) return std::unexpected(checked.error());
    shadow->agent_slots_ = shadow->run_config_.env.max_agents_per_env;  // ShadowEgo.num_agents
    sim_cosim_constants(&shadow->constants_);
    if (settings.gate_goal_radius_m) {
        const double gate_m = *settings.gate_goal_radius_m, others_m = checked->env.goal_radius;
        if (gate_m < shadow->constants_.goal_radius_min || gate_m > others_m) {
            return std::unexpected(std::format(
                "COSIM_GATE_GOAL_RADIUS_M={} must be from {:g} m, the smallest trained goal radius, to the other goals' {:g} m",
                python_float_repr(gate_m), shadow->constants_.goal_radius_min, others_m));
        }
    }
    if (policy) shadow->policy_ = std::move(*policy);
    return shadow;
}

std::span<const float> ShadowEgo::observation_row() const {
    return std::span<const float>(observations_.data(), static_cast<size_t>(row_float_count_));
}

std::expected<void, std::string> ShadowEgo::init_route(const CosimRoute &route) {
    const std::string &town = route.town;
    town_ = town;
    tick_dt_ = route.tick_dt;
    dt_ = tick_dt_;  // the policy runs every CARLA tick
    ego_extent_ = route.ego.extent;
    ego_box_z_ = route.ego.box_z;
    const std::string town_bin = carla_town_bin_path(town, settings_.town_bin_dir);
    town_bin_ = town_bin;
    if (!fs::is_regular_file(town_bin)) {
        return std::unexpected(std::format("COSIM_TOWN_BIN_DIR has no map of {}: {}", town, town_bin));
    }

    // _load_policy_and_env: the shadow env (Drive(**arch), reset) and the policy
    auto setup = cosim_carla_env_setup(run_config_, CosimCarlaSettings{.town_bin = town_bin,
                                                                       .tick_dt = dt_,
                                                                       .max_speed_mps = settings_.max_speed_mps,
                                                                       .obs_slots_partners_n =
                                                                           settings_.obs_slots_partners_n,
                                                                       .brake_limit_mps2 = settings_.brake_limit_mps2,
                                                                       .steer_limit_rad = settings_.steer_limit_rad,
                                                                       .lateral_limit_mps2 = settings_.lateral_limit_mps2,
                                                                       .accel_limit_mps2 = settings_.accel_limit_mps2,
                                                                       .goal_radius_m = settings_.goal_radius_m,
                                                                       .perceived_size_margin_m =
                                                                           settings_.perceived_size_margin_m,
                                                                       .standstill_jerk_deadband_mps3 =
                                                                           settings_.standstill_jerk_deadband_mps3});
    if (!setup) return std::unexpected(setup.error());
    env_setup_ = *setup;
    const ObservationLayout layout = observation_layout(env_setup_.env);
    row_float_count_ = layout.row_float_count;
    observations_.assign(static_cast<size_t>(row_float_count_), 0.0f);
    actions_.assign(2, 0.0f);
    rewards_.assign(1, 0.0f);
    terminals_.assign(1, 0);
    truncations_.assign(1, 0);
    masks_.assign(1, 0);
    SimAgentBuffers buffers{observations_.data(), actions_.data(), rewards_.data(),
                            terminals_.data(), truncations_.data(), masks_.data()};
    try {
        worker_ = drive_worker_create(env_setup_.env, list_map_files(env_setup_.env), uint64_t{1}, std::nullopt,
                                      buffers, nullptr, false, env_setup_.cosim);
        drive_worker_reset(*worker_, std::nullopt);
    } catch (const std::exception &failure) {
        return std::unexpected(std::format("shadow env: {}", failure.what()));
    }
    if (!policy_) {
        auto network = cosim_policy_load(run_config_, layout, model_path_);
        if (!network) return std::unexpected(network.error());
        network_ = std::move(*network);
        policy_ = cosim_policy_function(*network_);
    }
    std::println("[opengigaflow_agent] loaded policy from {} (obs partner slots {})", model_path_,
                 env_setup_.env.obs_slots_partners_n);

    const auto offset = carla_town_offset(town);
    if (!offset) return std::unexpected(std::format("no TOWN_OFFSETS entry for '{}'", town));
    transform_ = *offset;
    auto town_map = town_map_read(town_bin);
    if (!town_map) return std::unexpected(town_map.error());
    auto calibration =
        carla_calibrate_town_offset(route.driving_waypoints, transform_, *town_map, fs::path(town_bin).filename());
    if (!calibration) return std::unexpected(calibration.error());
    calibration_ = *calibration;
    std::println("[opengigaflow_agent] bin offset calibrated against CARLA lanes: shift ({:+.2f}, {:+.2f}) m, z "
                 "{:+.2f} m, median lane residual {:.2f} -> {:.2f} m",
                 calibration_.tx - transform_.tx, calibration_.ty - transform_.ty, calibration_.z_offset,
                 calibration_.residual_before_m, calibration_.residual_after_m);
    transform_ = CarlaTransform{calibration_.tx, calibration_.ty, calibration_.z_offset};

    const CarlaActorState &ego_state = route.ego.state;
    std::vector<std::array<double, 3>> target_points = route.sparse_plan, dense_points = route.dense_plan;
    for (auto &point : target_points) point[2] = transform_.z_to_bin(point[2]);
    for (auto &point : dense_points) point[2] = transform_.z_to_bin(point[2]);
    dense_plan_xy_.clear();
    for (const auto &point : route.dense_plan) dense_plan_xy_.push_back({point[0], point[1]});
    const double goal_radius = env_setup_.env.goal_radius;
    try {
        route_goals_ = route_goals_from_target_points(
            target_points, dense_points, [this](double x, double y) { return transform_.loc_to_bin(x, y); },
            transform_.loc_to_bin(ego_state[kX], ego_state[kY]), goal_radius);
        // the leaderboard's target points, the next num_goals of them at all times (fewer only at the route end)
        goal_window_ = std::make_unique<RouteGoalWindow>(route_goals_, env_setup_.env.num_goals, goal_radius, true);
    } catch (const std::exception &failure) {
        return std::unexpected(failure.what());
    }

    stop_line_centers_.clear();
    for (const TownTrafficControl &traffic : town_map->traffic) {
        const auto &line = traffic.stop_line;
        stop_line_centers_.push_back({0.5 * (static_cast<double>(line[0]) + line[3]),
                                      0.5 * (static_cast<double>(line[1]) + line[4])});
    }
    light_map_ = carla_map_lights_to_bin(route.lights, transform_, *town_map);
    std::vector<std::array<double, 2>> dense_route_bin_xy;
    for (const auto &point : dense_plan_xy_) {
        const auto [bx, by] = transform_.loc_to_bin(point[0], point[1]);
        dense_route_bin_xy.push_back({bx, by});
    }
    if (settings_.route_goal_lanes || settings_.gate_goal_radius_m) {
        const RoutePath path = route_path(dense_route_bin_xy);
        const std::vector<double> goal_arcs_m = route_goal_arcs(path, route_goals_);
        if (settings_.route_goal_lanes) {
            std::vector<int> found_lanes;  // what the simulator gives each goal by its place
            for (const RouteGoal &goal : route_goals_) {
                found_lanes.push_back(sim_cosim_find_goal_lane(worker_->vec_env, goal[0], goal[1], goal[3], goal[4]));
            }
            std::vector<int> lanes = route_goal_lanes(route_stretches(path, *town_map), goal_arcs_m, found_lanes);
            int corrected_count = 0;
            for (size_t g = 0; g < lanes.size(); ++g) corrected_count += lanes[g] != found_lanes[g] ? 1 : 0;
            std::println("[opengigaflow_agent] route_goal_lanes=1: {} of {} route goals had a lane that is none of the route's, "
                         "or no lane, and got the one the route drives on next",
                         corrected_count, lanes.size());
            goal_window_->set_goal_lanes(std::move(lanes));
        }
        if (settings_.gate_goal_radius_m) {
            goal_window_->set_turn_gates(route_goal_gates(path, goal_arcs_m, *town_map), *settings_.gate_goal_radius_m);
            int gate_count = 0;
            for (int g = 0; g < static_cast<int>(route_goals_.size()); ++g) {
                gate_count += goal_window_->is_turn_gate(g) ? 1 : 0;
                goal_radii_m_.push_back(static_cast<float>(goal_window_->goal_radius(g)));
            }
            std::println("[opengigaflow_agent] gate_goal_radius_m={}: {} of {} route goals are turn gates, where the route "
                         "leaves the lane beside it; they count as reached at this distance, the others at {} m, and the "
                         "policy is told the current goal's",
                         python_float_repr(*settings_.gate_goal_radius_m), gate_count, route_goals_.size(),
                         python_float_repr(goal_radius));
        }
    }
    line_overrides_ = carla_light_stop_line_overrides(route.lights, light_map_, transform_, *town_map, dense_route_bin_xy);
    char error[SIM_ERROR_CAPACITY] = {};
    if (!line_overrides_.indices.empty()) {
        double max_shift_m = 0.0;
        std::vector<std::pair<double, double>> moved_centers;
        for (size_t k = 0; k < line_overrides_.indices.size(); ++k) {
            const float *line = line_overrides_.lines.data() + 6 * k;
            const float cx = 0.5f * (line[0] + line[3]), cy = 0.5f * (line[1] + line[4]);
            const auto &old_center = stop_line_centers_[static_cast<size_t>(line_overrides_.indices[k])];
            max_shift_m = std::max(max_shift_m, std::hypot(cx - old_center.first, cy - old_center.second));
            moved_centers.push_back({cx, cy});
        }
        if (sim_cosim_set_traffic_light_lines(worker_->vec_env, static_cast<int>(line_overrides_.indices.size()),
                                              line_overrides_.indices.data(), line_overrides_.lines.data(), error,
                                              sizeof error)
            != 0) {
            return std::unexpected(std::string(error));
        }
        for (size_t k = 0; k < moved_centers.size(); ++k) {
            stop_line_centers_[static_cast<size_t>(line_overrides_.indices[k])] = moved_centers[k];
        }
        std::println("[opengigaflow_agent] light stop lines: {} on the route moved onto the leaderboard's red-light "
                     "lines (max {:.1f} m)",
                     line_overrides_.indices.size(), max_shift_m);
    }
    // the shadow env runs on CARLA's trigger volumes: the bin's exported stop lines sit up to 9 m off
    if (settings_.stop_sign_lane_lines) {
        // ours: across the whole lane, where the leaderboard counts the stop the shadow env counts
        auto lane_lines = carla_stop_sign_lane_lines(route.stop_signs, transform_, route.ego.extent[0],
                                                     constants_.stop_sign_trigger_half_depth_m);
        if (!lane_lines) return std::unexpected(lane_lines.error());
        stop_sign_lines_ = std::move(*lane_lines);
    } else {
        stop_sign_lines_ = carla_stop_sign_lines(route.stop_signs, transform_);
    }
    const int bin_num_traffic = static_cast<int>(town_map->traffic.size());
    if (sim_cosim_set_stop_signs(worker_->vec_env, static_cast<int>(stop_sign_lines_.headings.size()),
                                 stop_sign_lines_.lines.data(), stop_sign_lines_.headings.data(), &num_traffic_, error,
                                 sizeof error)
        != 0) {
        return std::unexpected(std::string(error));
    }
    if (settings_.stop_sign_lane_lines) {
        double least_shift_m = 0.0, most_shift_m = 0.0;
        for (size_t k = 0; k < route.stop_signs.size(); ++k) {
            const double shift_m = carla_stop_sign_lane_line_shift_m(route.stop_signs[k], route.ego.extent[0],
                                                                     constants_.stop_sign_trigger_half_depth_m);
            least_shift_m = k == 0 ? shift_m : std::min(least_shift_m, shift_m);
            most_shift_m = k == 0 ? shift_m : std::max(most_shift_m, shift_m);
        }
        std::println("[opengigaflow_agent] stop signs: {} lines across their lanes, {:.3f} to {:.3f} m past CARLA's "
                     "trigger volumes (COSIM_STOP_SIGN_LANE_LINES=1), replace the bin's (traffic elements {} -> {})",
                     stop_sign_lines_.headings.size(), least_shift_m, most_shift_m, bin_num_traffic, num_traffic_);
    } else {
        std::println("[opengigaflow_agent] stop signs: {} CARLA trigger volumes replace the bin's (traffic elements {} "
                     "-> {})",
                     stop_sign_lines_.headings.size(), bin_num_traffic, num_traffic_);
    }
    light_bin_indices_by_id_.clear();
    for (size_t i = 0; i < route.lights.size(); ++i) {
        const int64_t id = route.lights[i].id;
        auto existing = std::find_if(light_bin_indices_by_id_.begin(), light_bin_indices_by_id_.end(),
                                     [id](const auto &entry) { return entry.first == id; });
        if (existing != light_bin_indices_by_id_.end()) {
            existing->second = light_map_[i];
        } else {
            light_bin_indices_by_id_.push_back({id, light_map_[i]});
        }
    }
    last_light_states_.assign(static_cast<size_t>(num_traffic_), 0);
    last_yellow_remaining_s_.assign(static_cast<size_t>(num_traffic_), 0.0f);
    yellow_countdown_ = std::make_unique<YellowCountdown>(env_setup_.env.traffic_light_yellow_min_s, dt_);

    auto gains = pedal_gains_for(route.ego.blueprint);
    if (!gains) return std::unexpected(gains.error());
    controller_ = std::make_unique<PedalMap>(*gains);
    if (settings_.pedal_yellow_margin) {
        // a sprint through a yellow can lose one gear shift without drive, which the policy does not know about
        yellow_margin_s_ = controller_->gains().gear_shift_seconds;
    }

    if (!settings_.obs_html_dir.empty()) {
        fs::create_directories(settings_.obs_html_dir);
        obs_replay_ = cosim_obs_replay_begin(worker_->vec_env, env_setup_.env.num_goals, settings_.obs_html_max_steps);
        if (settings_.obs_html_compact > 0) {
            std::vector<std::array<float, 2>> route_xy;
            for (const auto &point : dense_plan_xy_) {
                const auto [bx, by] = transform_.loc_to_bin(point[0], point[1]);
                route_xy.push_back({static_cast<float>(bx), static_cast<float>(by)});
            }
            cosim_obs_replay_compact(*obs_replay_, route_xy, kReplayTrafficMarginM, settings_.obs_html_compact);
        }
    }
    if (!settings_.telemetry_dir.empty()) {
        fs::create_directories(settings_.telemetry_dir);
        const std::string path = std::format("{}/{}.csv", settings_.telemetry_dir, route_tag_);
        telemetry_file_ = std::fopen(path.c_str(), "w");
        if (telemetry_file_ == nullptr) return std::unexpected(std::format("{}: cannot write the telemetry", path));
        std::fputs(kTelemetryHeader, telemetry_file_);
        if (settings_.pedal_reverse) std::fputs(kTelemetryPedalColumns, telemetry_file_);
        std::fputs("\n", telemetry_file_);
    }
    const SimEnvConfig &env = env_setup_.env;
    const double max_speed_mps = env.max_speed_mps.has_value ? env.max_speed_mps.value : env.base_max_speed_mps;
    std::println("[opengigaflow_agent] town={} tick_dt={} dt={} route_goals={} max_speed_mps={:.1f} (C_vel={:.2f}) "
                 "zero_partner_stopped_time={} vru_size_pad_m={:g}",
                 town, python_float_repr(tick_dt_), python_float_repr(dt_), route_goals_.size(), max_speed_mps,
                 max_speed_mps / env.base_max_speed_mps, settings_.zero_partner_stopped_time ? 1 : 0,
                 settings_.vru_size_pad_m);
    // ours: the reference pads a two-wheeler as a walker
    std::println("[opengigaflow_agent] two_wheeler_size_pad_m={:g}: a two-wheeler's box is padded by this, a walker's "
                 "by vru_size_pad_m",
                 settings_.two_wheeler_size_pad_m);
    // ours: the reference shows the margin and zeroes below the deadband at kCosimPerceivedSizeMarginM and
    // kCosimStandstillJerkDeadbandMps3
    if (env.eval_perceived_size_margin_m != kCosimPerceivedSizeMarginM
        || env.eval_standstill_jerk_deadband_mps3 != kCosimStandstillJerkDeadbandMps3) {
        std::println("[opengigaflow_agent] perceived_size_margin_m={:g} standstill_jerk_deadband_mps3={:g}: the ego is "
                     "shown its own box this much larger on each side, and a standing ego's jerk below this is zeroed",
                     env.eval_perceived_size_margin_m, env.eval_standstill_jerk_deadband_mps3);
    }
    if (settings_.pedal_reverse) {
        std::println("[opengigaflow_agent] pedal_reverse=1: a standing ego backs up when the policy asks for it, "
                     "down to {} m/s",
                     python_float_repr(constants_.max_backward_speed));
    }
    if (settings_.slip_forward_only) {
        std::println("[opengigaflow_agent] slip_forward_only=1: the ego's heading is CARLA's yaw while it stands or "
                     "backs up, the steering's slip is added only forwards (whole from {} m/s)",
                     python_float_repr(kSlipWholeForwardSpeedMps));
    }
    if (settings_.brake_limit_mps2) {
        std::println("[opengigaflow_agent] brake_limit_mps2={}: the ego's strongest braking, told to the policy "
                     "(the run trained with up to {} m/s^2)",
                     python_float_repr(*settings_.brake_limit_mps2),
                     python_float_repr(env.brake_limit_random_max_mps2.value));
    }
    if (settings_.steer_limit_rad) {
        std::println("[opengigaflow_agent] steer_limit_rad={}: the ego's largest steering angle, told to the policy "
                     "(the run trained with up to {} rad)",
                     python_float_repr(*settings_.steer_limit_rad),
                     python_float_repr(env.steer_limit_random_max_rad.value));
    }
    if (settings_.lateral_limit_mps2) {
        std::println("[opengigaflow_agent] lateral_limit_mps2={}: the ego's largest lateral acceleration, told to the "
                     "policy (the run trained with up to {} m/s^2)",
                     python_float_repr(*settings_.lateral_limit_mps2),
                     python_float_repr(env.lateral_limit_random_max_mps2.value));
    }
    if (env.rear_axle_random_max_ratio.has_value) {
        std::println("[opengigaflow_agent] rear axle: the run trained with cars that turn about it, so the ego's heading "
                     "is CARLA's yaw and its speed the one along it");
    }
    if (env.obs_measured_motion) {
        std::println("[opengigaflow_agent] measured motion: the policy is shown CARLA's yaw rate and the change of the "
                     "speed over the last {} s",
                     python_float_repr(kMeasuredAccelWindowS));
    }
    if (settings_.accel_limit_mps2) {
        std::println("[opengigaflow_agent] accel_limit_mps2={}: the ego's positive acceleration cap, told to the "
                     "policy as C_acc {}",
                     python_float_repr(*settings_.accel_limit_mps2),
                     python_float_repr(env_setup_.cosim.conditioning_accel_scale));
    }
    if (settings_.goal_radius_m) {
        std::println("[opengigaflow_agent] goal_radius_m={}: a goal counts as reached at this distance, told to the "
                     "policy (the reference: 10)",
                     python_float_repr(env.goal_radius));
    }
    std::fflush(stdout);
    initialized_ = true;
    return {};
}

std::array<double, 8> ShadowEgo::plant_state(const CarlaBinState &state) {
    double vx = state.vx, vy = state.vy;
    plant_speed_mps_ = vx * std::cos(state.heading) + vy * std::sin(state.heading);
    controller_->observe(plant_speed_mps_, -state.yaw_rate, tick_dt_);
    // a standing car is held on the brake and reads exactly stopped, its acceleration starts again from zero; it
    // backs up only with settings_.pedal_reverse (cosim_plant_hold.hpp)
    const bool rolling_car = controller_->gains().squared_throttle.has_value();  // CARLA 1.0's
    const PlantHoldReading reading =
        rolling_car ? plant_hold_read_rolling(hold_, plant_speed_mps_, target_speed_mps_, intent_accel_mps2_,
                                              settings_.pedal_reverse)
                    : plant_hold_read(hold_, plant_speed_mps_, intent_accel_mps2_, settings_.pedal_reverse);
    intent_accel_mps2_ = reading.intent_accel_mps2;
    if (reading.reads_stopped) {
        vx = 0.0;
        vy = 0.0;
    }
    if (reading.reads_stopped && reading.told_speed_mps != 0.0) {  // a held rolling car: the jerk model's in its place
        vx = reading.told_speed_mps * std::cos(state.heading);
        vy = reading.told_speed_mps * std::sin(state.heading);
    }
    measure_motion(state.yaw_rate, reading.reads_stopped);
    if (rolling_car && reading.reads_stopped) measured_accel_mps2_ = intent_accel_mps2_;
    if (env_setup_.env.rear_axle_random_max_ratio.has_value) {
        // ours: the run's own cars turn about their rear axle, with a velocity along their heading
        told_heading_rad_ = state.heading;
        const double speed_mps = reading.reads_stopped ? reading.told_speed_mps : plant_speed_mps_;
        return {state.x, state.y, state.z, state.heading, speed_mps * std::cos(state.heading),
                speed_mps * std::sin(state.heading), state.yaw_rate, intent_accel_mps2_};
    }
    // the jerk model moves the box centre along its heading; CARLA's centre swings about the rear axle instead, so the
    // heading told is the direction the centre moves in: CARLA's yaw plus the slip of the commanded steer
    const double wheelbase_m = kDriveWheelbasePerLength * 2.0 * ego_extent_[0];
    const double curvature_per_m = std::tan(intent_steering_rad_) / wheelbase_m;
    double slip_rad = std::atan(controller_->gains().rear_axle_to_center_m * curvature_per_m);
    if (settings_.slip_forward_only) {
        // backwards the slip points against the turn the steer starts (CosimSettings::slip_forward_only); faded in
        // with the forward speed, so that the heading does not jump where the car starts or stops
        const double forward_speed_mps = reading.reads_stopped ? 0.0 : plant_speed_mps_;
        slip_rad *= std::clamp(forward_speed_mps / kSlipWholeForwardSpeedMps, 0.0, 1.0);
    }
    told_heading_rad_ = state.heading + slip_rad;
    return {state.x, state.y, state.z, told_heading_rad_, vx, vy, state.yaw_rate, intent_accel_mps2_};
}

void ShadowEgo::measure_motion(double yaw_rate_radps, bool reads_stopped) {
    const size_t window_ticks = static_cast<size_t>(std::max(1L, std::lround(kMeasuredAccelWindowS / tick_dt_)));
    recent_speeds_mps_.push_back(plant_speed_mps_);
    if (recent_speeds_mps_.size() > window_ticks + 1) recent_speeds_mps_.pop_front();
    const double elapsed_s = static_cast<double>(recent_speeds_mps_.size() - 1) * tick_dt_;
    // a standing car is told that it stands (plant_hold_read), as a training car that has stopped
    measured_yaw_rate_radps_ = reads_stopped ? 0.0 : yaw_rate_radps;
    measured_accel_mps2_ = reads_stopped || !(elapsed_s > 0.0)
                               ? 0.0
                               : (recent_speeds_mps_.back() - recent_speeds_mps_.front()) / elapsed_s;
}

std::expected<void, std::string> ShadowEgo::sync(const CosimSnapshot &snapshot) {
    char error[SIM_ERROR_CAPACITY] = {};
    SimVecEnv *vec = worker_->vec_env;
    const CarlaActorState &ego_state = snapshot.ego;
    ego_speed_carla_ = carla_ego_speed(ego_state);
    plant_gear_ = snapshot.ego_gear;
    if (controller_->gains().squared_throttle && !snapshot.ego_road_slope_sin) {
        return std::unexpected("a tick without ego_road_slope, which the pedal map of CARLA 1.0's car needs");
    }
    road_slope_sin_ = snapshot.ego_road_slope_sin.value_or(0.0);

    // _sync_ego: agent 0 from the simulator's ground truth, with the jerk integrator's acceleration and steering
    const CarlaBinState bin = transform_.state_to_bin(ego_state[kX], ego_state[kY], ego_state[kZ], ego_state[kYawDeg],
                                                      ego_state[kVx], ego_state[kVy], ego_state[kAngularVelocityZ],
                                                      ego_state[kAccelX], ego_state[kAccelY], ego_box_z_,
                                                      ego_extent_[2]);
    const std::array<double, 8> plant = plant_state(bin);
    {
        const int index = 0;
        float values[8];
        for (int k = 0; k < 8; ++k) values[k] = static_cast<float>(plant[static_cast<size_t>(k)]);
        const float steering = static_cast<float>(intent_steering_rad_);
        if (sim_cosim_set_agent_states(vec, 1, &index, &values[0], &values[1], &values[2], &values[3], &values[4],
                                       &values[5], &values[6], &values[7], nullptr, &steering, error, sizeof error)
            != 0) {
            return std::unexpected(std::string(error));
        }
        if (env_setup_.env.obs_measured_motion) {  // ours: what CARLA's car does beside the commands above
            const auto yaw_rate = static_cast<float>(measured_yaw_rate_radps_);
            const auto accel = static_cast<float>(measured_accel_mps2_);
            if (sim_cosim_set_agent_measured_motion(vec, 1, &index, &yaw_rate, &accel, error, sizeof error) != 0) {
                return std::unexpected(std::string(error));
            }
        }
        const float length = static_cast<float>(2.0 * ego_extent_[0]), width = static_cast<float>(2.0 * ego_extent_[1]);
        if (sim_cosim_set_agent_sizes(vec, 1, &index, &length, &width, error, sizeof error) != 0) {
            return std::unexpected(std::string(error));
        }
    }
    float ego_x = 0.0f, ego_y = 0.0f, ego_z = 0.0f, ego_heading = 0.0f, ego_length = 0.0f, ego_width = 0.0f;
    int ego_id = 0;
    sim_cosim_active_agent_states(vec, &ego_x, &ego_y, &ego_z, &ego_heading, &ego_id, &ego_length, &ego_width);

    // the partners (agents 1..M), _read_states and _read_sizes
    const size_t partner_count = snapshot.partners.size();
    if (partner_count > 0) {
        std::vector<int> idx(partner_count);
        std::vector<float> x(partner_count), y(partner_count), z(partner_count), heading(partner_count);
        std::vector<float> vx(partner_count), vy(partner_count), yaw_rate(partner_count), accel_long(partner_count);
        std::vector<float> stopped_s(partner_count), length(partner_count), width(partner_count);
        std::vector<float> is_walker(partner_count);
        std::vector<std::pair<int64_t, double>> stopped_by_id;
        for (size_t j = 0; j < partner_count; ++j) {
            const CarlaPartnerRow &row = snapshot.partners[j];
            idx[j] = static_cast<int>(1 + j);  // agent 0 = ego; others fill 1..M
            const CarlaBinState b =
                transform_.state_to_bin(row[kX], row[kY], row[kZ], row[kYawDeg], row[kVx], row[kVy],
                                        row[kAngularVelocityZ], row[kAccelX], row[kAccelY], row[kBoxZ], row[kExtentZ]);
            x[j] = static_cast<float>(b.x);
            y[j] = static_cast<float>(b.y);
            z[j] = static_cast<float>(b.z);
            heading[j] = static_cast<float>(b.heading);
            vx[j] = static_cast<float>(b.vx);
            vy[j] = static_cast<float>(b.vy);
            yaw_rate[j] = static_cast<float>(b.yaw_rate);
            accel_long[j] = static_cast<float>(b.accel_long);
            // stopped time follows the CARLA actor, not the shadow slot (slots reshuffle by distance every step)
            const auto actor_id = static_cast<int64_t>(row[kActorId]);
            const bool is_stopped = std::hypot(b.vx, b.vy) < constants_.agent_stopped_speed_threshold;
            double previous = 0.0;
            for (const auto &[id, seconds] : partner_stopped_s_) {
                if (id == actor_id) previous = seconds;
            }
            const double seconds = is_stopped ? previous + dt_ : 0.0;
            auto existing = std::find_if(stopped_by_id.begin(), stopped_by_id.end(),
                                         [actor_id](const auto &entry) { return entry.first == actor_id; });
            if (existing != stopped_by_id.end()) {
                existing->second = seconds;
            } else {
                stopped_by_id.push_back({actor_id, seconds});
            }
            // walkers keep their counter: held at 0, a walker that stays standing reads as about to cross forever
            stopped_s[j] = static_cast<float>(settings_.zero_partner_stopped_time && !(row[kIsWalker] > 0.0) ? 0.0
                                                                                                             : seconds);
            const double pad = row[kIsWalker] > 0.0      ? settings_.vru_size_pad_m
                               : row[kIsTwoWheeler] > 0.0 ? settings_.two_wheeler_size_pad_m
                                                          : 0.0;
            length[j] = static_cast<float>(std::max(2.0 * row[kExtentX], kMinPartnerSizeM) + pad);
            width[j] = static_cast<float>(std::max(2.0 * row[kExtentY], kMinPartnerSizeM) + pad);
            is_walker[j] = row[kIsWalker] > 0.0 ? 1.0f : 0.0f;
        }
        partner_stopped_s_ = std::move(stopped_by_id);
        const int count = static_cast<int>(partner_count);
        if (sim_cosim_set_agent_states(vec, count, idx.data(), x.data(), y.data(), z.data(), heading.data(), vx.data(),
                                       vy.data(), yaw_rate.data(), accel_long.data(), stopped_s.data(), nullptr, error,
                                       sizeof error)
                != 0
            || sim_cosim_set_agent_sizes(vec, count, idx.data(), length.data(), width.data(), error, sizeof error)
                   != 0) {
            return std::unexpected(std::string(error));
        }
        last_partners_ = LastPartners{x, y, heading, vx, vy, length, width, is_walker};
    } else {
        partner_stopped_s_.clear();
        last_partners_.reset();
    }
    const int surplus_count = agent_slots_ - 1 - static_cast<int>(partner_count);
    if (surplus_count > 0) {
        std::vector<int> surplus(static_cast<size_t>(surplus_count));
        for (int k = 0; k < surplus_count; ++k) surplus[static_cast<size_t>(k)] = 1 + static_cast<int>(partner_count) + k;
        const std::vector<float> far(static_cast<size_t>(surplus_count), static_cast<float>(kFarAway));
        const std::vector<float> zero(static_cast<size_t>(surplus_count), 0.0f);
        if (sim_cosim_set_agent_states(vec, surplus_count, surplus.data(), far.data(), far.data(), far.data(),
                                       zero.data(), zero.data(), zero.data(), zero.data(), zero.data(), nullptr,
                                       nullptr, error, sizeof error)
            != 0) {
            return std::unexpected(std::string(error));
        }
    }

    // _read_light_states: unmapped light elements read OFF (a training state), never UNKNOWN
    std::vector<int32_t> states(static_cast<size_t>(num_traffic_), kCarlaLightOff);
    std::vector<float> yellow(static_cast<size_t>(num_traffic_), 0.0f);
    std::vector<std::pair<int64_t, int>> state_by_id;  // insertion order, a later entry of an id replaces the state
    for (const auto &[id, name] : snapshot.light_states) {
        const std::optional<int> state = carla_light_state(name);
        if (!state) return std::unexpected(std::format("unknown light state '{}'", name));
        auto existing = std::find_if(state_by_id.begin(), state_by_id.end(),
                                     [id](const auto &entry) { return entry.first == id; });
        if (existing != state_by_id.end()) {
            existing->second = *state;
        } else {
            state_by_id.push_back({id, *state});
        }
    }
    // _yellow_remaining_by_id: CARLA's own phase timer, or the shortest-trained-yellow countdown where a scenario froze it
    std::vector<int64_t> yellow_ids;
    for (const auto &[id, state] : state_by_id) {
        if (state == kCarlaLightYellow) yellow_ids.push_back(id);
    }
    const std::map<int64_t, double> countdown_s =
        yellow_countdown_->tick(yellow_ids, static_cast<double>(step_count_) * tick_dt_);
    std::map<int64_t, double> remaining_by_id;
    for (const auto &timer : snapshot.light_timers) {
        const auto id = static_cast<int64_t>(timer[0]);
        if (std::find(yellow_ids.begin(), yellow_ids.end(), id) == yellow_ids.end()) continue;
        const std::optional<double> timed = carla_yellow_remaining_s(timer[1], timer[2]);
        remaining_by_id[id] = timed ? *timed : countdown_s.at(id);
    }
    auto indices_of = [this](int64_t id) -> const std::vector<int> * {
        for (const auto &[light_id, indices] : light_bin_indices_by_id_) {
            if (light_id == id) return &indices;
        }
        return nullptr;
    };
    // the ego's own light is written last so it wins over any other light mapped onto the same element
    std::vector<int64_t> ordered_ids;
    for (const auto &[id, state] : state_by_id) {
        if (id != snapshot.ego_light_id) ordered_ids.push_back(id);
    }
    if (indices_of(snapshot.ego_light_id) != nullptr) ordered_ids.push_back(snapshot.ego_light_id);
    for (int64_t id : ordered_ids) {
        const std::vector<int> *indices = indices_of(id);
        if (indices == nullptr) return std::unexpected(std::format("light {} was not in the route's lights", id));
        auto state_entry = std::find_if(state_by_id.begin(), state_by_id.end(),
                                        [id](const auto &entry) { return entry.first == id; });
        if (state_entry == state_by_id.end()) return std::unexpected(std::format("light {} has no state", id));
        const int state = state_entry->second;
        auto remaining = remaining_by_id.find(id);
        const double remaining_s = remaining == remaining_by_id.end() ? 0.0 : remaining->second;
        for (int j : *indices) {
            states[static_cast<size_t>(j)] = state;
            yellow[static_cast<size_t>(j)] = static_cast<float>(std::max(remaining_s - yellow_margin_s_, 0.0));
        }
    }
    last_light_states_ = states;
    last_yellow_remaining_s_ = yellow;
    // Drive.set_traffic_light_states: finite, >= 0, clipped to the training maximum in float32
    const float *yellow_argument = nullptr;
    std::vector<float> clipped = yellow;
    if (env_setup_.env.obs_traffic_light_yellow_remaining) {
        const auto yellow_max = static_cast<float>(env_setup_.env.traffic_light_yellow_max_s);
        for (float &value : clipped) {
            if (!std::isfinite(value) || value < 0.0f) {
                return std::unexpected("yellow_remaining_s must be finite and >= 0");
            }
            value = std::min(value, yellow_max);
        }
        yellow_argument = clipped.data();
    }
    if (sim_cosim_set_traffic_light_states(vec, states.data(), yellow_argument, error, sizeof error) != 0) {
        return std::unexpected(std::string(error));
    }
    if (auto synced = goal_window_->sync(vec, ego_x, ego_y); !synced) return std::unexpected(synced.error());
    sim_cosim_recompute_observations(vec);
    return {};
}

double ShadowEgo::ego_speed() const {
    return static_cast<double>(observations_[kEgoObsSpeedIdx]) * env_setup_.env.obs_norm_speed_mps;
}

std::expected<CosimStepResult, std::string> ShadowEgo::integrate(const std::array<float, 2> &action) {
    if (step_count_ >= kCosimMaxPolicySteps) {
        return std::unexpected(std::format("route exceeded MAX_POLICY_STEPS={} policy steps", kCosimMaxPolicySteps));
    }
    actions_[0] = action[0];
    actions_[1] = action[1];
    try {
        SimLogValues log;
        drive_worker_step(*worker_, &log);
    } catch (const std::exception &failure) {
        return std::unexpected(std::format("shadow env step: {}", failure.what()));
    }
    target_speed_mps_ = ego_speed();
    intent_accel_mps2_ = static_cast<double>(observations_[kEgoObsAccelLongIdx]) * constants_.accel_long_norm;
    intent_steering_rad_ = static_cast<double>(observations_[kEgoObsSteeringIdx]) * constants_.steering_limit;
    const double wheelbase_m = kDriveWheelbasePerLength * 2.0 * ego_extent_[0];
    // the bin frame is y-mirrored: its left-positive curvature is a negative CARLA steer
    const double curvature_per_m = -std::tan(intent_steering_rad_) / wheelbase_m;
    const std::optional<SquaredThrottleDrive> &rolling_car = controller_->gains().squared_throttle;
    const PlantDrive drive =
        rolling_car ? plant_hold_drive_rolling(hold_, plant_speed_mps_, target_speed_mps_, intent_accel_mps2_,
                                               rolling_car->rolling_speed_mps, rolling_car->start_accel_mps2,
                                               settings_.pedal_reverse, constants_.max_backward_speed, dt_)
                    : plant_hold_drive(hold_, plant_speed_mps_, intent_accel_mps2_, settings_.pedal_reverse,
                                       constants_.max_backward_speed, dt_);
    try {
        const std::array<double, 3> control =
            controller_->step(drive.target_accel_mps2, curvature_per_m, plant_speed_mps_, plant_gear_,
                              drive.hold_standstill, drive.reverse, road_slope_sin_);
        return CosimStepResult{action, control, drive.reverse, std::nullopt};
    } catch (const std::exception &failure) {
        return std::unexpected(failure.what());
    }
}

std::expected<CosimStepResult, std::string> ShadowEgo::step(const CosimSnapshot &snapshot) {
    if (!initialized_) return std::unexpected("a tick before the route's init");
    step_count_ += 1;
    if (auto synced = sync(snapshot); !synced) return std::unexpected(synced.error());
    const bool capture = obs_replay_.has_value();
    last_policy_ = policy_(observation_row(), capture);
    if (!settings_.world_log_dir.empty()) record_world_state();
    if (capture) {
        // a full part with another one allowed: it goes to its file and this tick is the next part's frame 0
        const bool part_full = obs_replay_->env.frame_count > 0 && obs_replay_->env.frame_count >= obs_replay_->max_steps;
        if (part_full && (settings_.obs_html_max_parts == 0 || obs_replay_part_ < settings_.obs_html_max_parts)) {
            if (auto written = write_obs_replay_part(); !written) return std::unexpected(written.error());
            cosim_obs_replay_restart(*obs_replay_);
            obs_replay_part_ += 1;
        }
        // the ego in slot 0 and this tick's partners behind it (sync): what a compact capture keeps
        cosim_obs_replay_capture(*obs_replay_, worker_->vec_env, observation_row(), last_policy_.action, last_policy_,
                                 1 + static_cast<int>(snapshot.partners.size()));
    }
    auto integrated = integrate(last_policy_.action);
    if (!integrated) return std::unexpected(integrated.error());
    CosimStepResult result = *integrated;
    if (telemetry_file_ != nullptr) {
        float metrics[SIM_COSIM_METRIC_COUNT];
        char error[SIM_ERROR_CAPACITY] = {};
        if (sim_cosim_agent_metrics(worker_->vec_env, 0, metrics, error, sizeof error) != 0) {
            return std::unexpected(std::string(error));
        }
        result.pd_flags = InfractionFlags{metrics[0], metrics[1], metrics[2], metrics[3]};
    }
    return result;
}

void ShadowEgo::record_world_state() {
    float x = 0.0f, y = 0.0f, z = 0.0f, heading = 0.0f, length = 0.0f, width = 0.0f;
    int id = 0;
    sim_cosim_active_agent_states(worker_->vec_env, &x, &y, &z, &heading, &id, &length, &width);
    const double accel_long = static_cast<double>(observations_[kEgoObsAccelLongIdx]) * constants_.accel_long_norm;
    const auto step_idx = static_cast<float>(world_log_.ego.size());
    world_log_.ego.push_back({static_cast<float>(step_count_), x, y, heading, static_cast<float>(ego_speed()),
                              static_cast<float>(accel_long), static_cast<float>(goal_window_->current_index())});
    if (last_partners_) {
        const LastPartners &p = *last_partners_;
        for (size_t k = 0; k < p.x.size(); ++k) {
            world_log_.partners.push_back({step_idx, p.x[k], p.y[k], p.heading[k], p.length[k], p.width[k],
                                           std::hypot(p.vx[k], p.vy[k]), p.is_walker[k]});
        }
    }
    world_log_.lights.emplace_back(last_light_states_.begin(), last_light_states_.end());
    world_log_.light_yellow_s.push_back(last_yellow_remaining_s_);
}

void ShadowEgo::telemetry(const CosimStepResult &result, const std::optional<InfractionFlags> &carla_flags) {
    if (telemetry_file_ == nullptr) return;
    const InfractionFlags pd = result.pd_flags.value_or(InfractionFlags{});
    const InfractionFlags carla = carla_flags.value_or(InfractionFlags{});
    float x = 0.0f, y = 0.0f, z = 0.0f, heading = 0.0f, length = 0.0f, width = 0.0f;
    int id = 0;
    sim_cosim_active_agent_states(worker_->vec_env, &x, &y, &z, &heading, &id, &length, &width);
    const int cursor = std::min(goal_window_->current_index(), static_cast<int>(route_goals_.size()) - 1);
    // route_goals is float32 and ex a Python float: NumPy 2 computes the differences and the hypot in float32
    const RouteGoal &goal = route_goals_[static_cast<size_t>(cursor)];
    const float goal_dist = std::hypot(goal[0] - x, goal[1] - y);
    double near_dist = -1.0;
    int near_state = -1;
    if (!stop_line_centers_.empty()) {
        size_t nearest = 0;
        double nearest_d2 = 0.0;
        for (size_t j = 0; j < stop_line_centers_.size(); ++j) {
            const double dx = stop_line_centers_[j].first - x, dy = stop_line_centers_[j].second - y;
            const double d2 = dx * dx + dy * dy;
            if (j == 0 || d2 < nearest_d2) {
                nearest = j;
                nearest_d2 = d2;
            }
        }
        near_dist = std::sqrt(nearest_d2);
        near_state = last_light_states_[nearest];
    }
    std::print(telemetry_file_, "{},{:.3f},{:.3f},{},{},{:.1f},{:.1f},{},{:.0f},{:.0f},{:.0f},{:.0f},{:.0f},{:.0f},{:.0f},{:.0f}",
               step_count_, ego_speed_carla_, target_speed_mps_, python_float_repr(result.action[0]),
               goal_window_->current_index(), goal_dist, near_dist, near_state, pd.collision, pd.offroad, pd.red_light,
               pd.stop_sign, carla.collision, carla.offroad, carla.red_light, carla.stop_sign);
    if (settings_.pedal_reverse) {
        std::print(telemetry_file_, ",{:.3f},{:.4f},{:.4f},{:.4f},{}", plant_speed_mps_, result.control[0],
                   result.control[1], result.control[2], result.reverse ? 1 : 0);
    }
    std::fputs("\n", telemetry_file_);
}

std::vector<NpyArray> ShadowEgo::world_log_arrays() const {
    std::vector<float> ego, partners, light_yellow_s, dense_route, route_goals;
    std::vector<int8_t> lights;
    for (const auto &row : world_log_.ego) ego.insert(ego.end(), row.begin(), row.end());
    for (const auto &row : world_log_.partners) partners.insert(partners.end(), row.begin(), row.end());
    const int64_t steps = static_cast<int64_t>(world_log_.lights.size());
    const int64_t elements = steps > 0 ? static_cast<int64_t>(world_log_.lights[0].size()) : 0;
    for (const auto &row : world_log_.lights) lights.insert(lights.end(), row.begin(), row.end());
    for (const auto &row : world_log_.light_yellow_s) light_yellow_s.insert(light_yellow_s.end(), row.begin(), row.end());
    for (const auto &point : dense_plan_xy_) {
        const auto [bx, by] = transform_.loc_to_bin(point[0], point[1]);
        dense_route.push_back(static_cast<float>(bx));
        dense_route.push_back(static_cast<float>(by));
    }
    for (const RouteGoal &goal : route_goals_) route_goals.insert(route_goals.end(), goal.begin(), goal.end());
    std::vector<NpyArray> arrays;
    arrays.push_back(npy_array("ego", "<f4", {static_cast<int64_t>(world_log_.ego.size()), 7}, ego));
    arrays.push_back(npy_array("partners", "<f4", {static_cast<int64_t>(world_log_.partners.size()), 8}, partners));
    arrays.push_back(npy_array("lights", "|i1", {steps, elements}, lights));
    arrays.push_back(npy_array("light_yellow_s", "<f4", {steps, elements}, light_yellow_s));
    arrays.push_back(npy_array("route_goals", "<f4", {static_cast<int64_t>(route_goals_.size()), 5}, route_goals));
    arrays.push_back(npy_array("stop_signs", "<f4",
                               {static_cast<int64_t>(stop_sign_lines_.headings.size()), 6}, stop_sign_lines_.lines));
    arrays.push_back(npy_array("dense_route", "<f4", {static_cast<int64_t>(dense_plan_xy_.size()), 2}, dense_route));
    // ours, only with CosimSettings::gate_goal_radius_m: the distance at which each of route_goals counts as reached, m
    if (!goal_radii_m_.empty()) {
        arrays.push_back(npy_array("goal_radii", "<f4", {static_cast<int64_t>(goal_radii_m_.size())}, goal_radii_m_));
    }
    return arrays;
}

std::expected<void, std::string> ShadowEgo::write_obs_replay_part() {
    auto written = cosim_obs_replay_write(*obs_replay_, env_setup_.env, row_float_count_,
                                          std::format("{}/{}", settings_.obs_html_dir, route_tag_),
                                          settings_.obs_html_render, nullptr, obs_replay_part_);
    if (!written) return std::unexpected(written.error());
    if (obs_replay_part_ == 1) {
        std::println("[opengigaflow_agent] wrote obs replay ({} frames) -> {}", obs_replay_->env.frame_count, *written);
    } else {
        std::println("[opengigaflow_agent] wrote obs replay part {} ({} frames) -> {}", obs_replay_part_,
                     obs_replay_->env.frame_count, *written);
    }
    return {};
}

std::expected<void, std::string> ShadowEgo::finish() {
    if (!initialized_) return {};
    std::println("[opengigaflow_agent] route done: goals {}/{}, tracking {}", goal_window_->current_index() + 1,
                 route_goals_.size(), controller_->stats());
    if (telemetry_file_ != nullptr) {
        std::fclose(telemetry_file_);
        telemetry_file_ = nullptr;
    }
    if (obs_replay_ && obs_replay_->env.frame_count > 0) {
        if (auto written = write_obs_replay_part(); !written) return std::unexpected(written.error());
    }
    if (!settings_.world_log_dir.empty() && !world_log_.ego.empty()) {
        fs::create_directories(settings_.world_log_dir);
        std::vector<NpyArray> arrays = world_log_arrays();
        // np.savez_compressed(..., meta=json.dumps({...})): the last member
        const std::string meta = std::format(
            "{{\"town\": {}, \"town_bin\": {}, \"dt\": {}, \"tick_dt\": {}, \"offset\": [{}, {}], \"z_offset\": {}}}",
            json_string(town_), json_string(town_bin_), python_float_repr(dt_), python_float_repr(tick_dt_),
            python_float_repr(transform_.tx), python_float_repr(transform_.ty), python_float_repr(transform_.tz));
        arrays.push_back(npy_string("meta", meta));
        if (auto written = npz_write(std::format("{}/{}.npz", settings_.world_log_dir, route_tag_), arrays); !written) {
            return std::unexpected(written.error());
        }
    }
    std::fflush(stdout);
    drive_worker_destroy(worker_);
    worker_ = nullptr;
    initialized_ = false;
    return {};
}

}  // namespace spc
