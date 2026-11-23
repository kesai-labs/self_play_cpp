#include "cosim/cosim_shadow.hpp"

#include "cosim/cosim_npz.hpp"
#include "cosim/cosim_numeric.hpp"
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

namespace spc {

namespace fs = std::filesystem;

namespace {

constexpr double kFarAway = 1.0e6;              // arch.py FAR_AWAY: unused agent slots out of observation range
constexpr int kEgoObsSpeedIdx = 0;              // arch.py EGO_OBS_*: write_ego_obs's column order
constexpr int kEgoObsSteeringIdx = 3;
constexpr int kEgoObsAccelLongIdx = 4;
constexpr double kMinPartnerSizeM = 0.1;        // shadow_ego.py MIN_PARTNER_SIZE_M
constexpr double kDriveWheelbasePerLength = 0.6;  // DRIVE_WHEELBASE_PER_LENGTH
constexpr double kStandstillSpeedMps = 0.1;     // STANDSTILL_SPEED_MPS
constexpr float kObsClip = 100.0f;              // obs_replay.py OBS_CLIP
constexpr float kRoadCropMarginM = 250.0f;      // obs_replay.py ROAD_CROP_MARGIN_M
constexpr const char *kTelemetryHeader =
    "step,current_speed,target_speed,ego_action,goal_cursor,goal_dist_m,"
    "near_light_dist_m,near_light_state,"
    "pd_infr_collision,pd_infr_offroad,pd_infr_red,pd_infr_stop,"
    "carla_infr_collision,carla_infr_offroad,carla_infr_red,carla_infr_stop\n";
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
    auto pad = python_float(environment("COSIM_VRU_SIZE_PAD_M").value_or("0.8"));
    if (!pad) return std::unexpected(std::format("COSIM_VRU_SIZE_PAD_M: {}", pad.error()));
    if (!(*pad >= 0.0)) return std::unexpected(std::format("COSIM_VRU_SIZE_PAD_M must be >= 0, got {}", *pad));
    settings.vru_size_pad_m = *pad;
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
    const std::string run_dir = eval_resolve_run_dir(shadow->model_path_);
    std::string config_path = run_dir + "/config_full.yaml";
    if (!fs::is_regular_file(config_path)) config_path = run_dir + "/config.yaml";
    if (ConfigResult loaded = config_load_yaml_file(shadow->run_config_, config_path); !loaded) {
        return std::unexpected(std::format("the run's settings ({}): {}", config_path, loaded.error()));
    }
    // ShadowEgo.__init__ checks the speed cap against the run's trained range at once
    CosimCarlaSettings check{.town_bin = "unused.bin", .tick_dt = 0.05, .max_speed_mps = settings.max_speed_mps,
                             .obs_slots_partners_n = settings.obs_slots_partners_n};
    if (auto checked = cosim_carla_env_setup(shadow->run_config_, check); !checked) {
        return std::unexpected(checked.error());
    }
    shadow->agent_slots_ = shadow->run_config_.env.max_agents_per_env;  // ShadowEgo.num_agents
    sim_cosim_constants(&shadow->constants_);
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
                                                                           settings_.obs_slots_partners_n});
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
        policy_ = [this](std::span<const float> row, bool with_details) {
            CosimPolicyOutput output;
            cosim_policy_forward(*network_, row, with_details, output);
            return CosimPolicyStep{output.action, output.action_index, output.value, output.entropy,
                                   std::move(output.probs), std::move(output.pools)};
        };
    }
    std::println("[opengigaflow_agent] loaded policy from {} (obs partner slots {})", model_path_,
                 env_setup_.env.obs_slots_partners_n);

    const auto offset = carla_town_offset(town);
    if (!offset) return std::unexpected(std::format("no TOWN_OFFSETS entry for '{}'", town));
    transform_ = CarlaTransform{offset->first, offset->second, 0.0};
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
    stop_sign_lines_ = carla_stop_sign_lines(route.stop_signs, transform_);
    const int bin_num_traffic = static_cast<int>(town_map->traffic.size());
    if (sim_cosim_set_stop_signs(worker_->vec_env, static_cast<int>(stop_sign_lines_.headings.size()),
                                 stop_sign_lines_.lines.data(), stop_sign_lines_.headings.data(), &num_traffic_, error,
                                 sizeof error)
        != 0) {
        return std::unexpected(std::string(error));
    }
    std::println("[opengigaflow_agent] stop signs: {} CARLA trigger volumes replace the bin's (traffic elements {} -> "
                 "{})",
                 stop_sign_lines_.headings.size(), bin_num_traffic, num_traffic_);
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
        obs_replay_.emplace();
        EvalReplayCapture &capture = obs_replay_->env;
        capture.scenario = eval_replay_scenario_of(worker_->vec_env, 0);
        capture.agent_capacity = capture.scenario.num_total_agents;
        capture.traffic_capacity = std::max(static_cast<int>(capture.scenario.traffic.size()), 1);
        capture.goal_slots = env_setup_.env.num_goals;
    }
    if (!settings_.telemetry_dir.empty()) {
        fs::create_directories(settings_.telemetry_dir);
        const std::string path = std::format("{}/{}.csv", settings_.telemetry_dir, route_tag_);
        telemetry_file_ = std::fopen(path.c_str(), "w");
        if (telemetry_file_ == nullptr) return std::unexpected(std::format("{}: cannot write the telemetry", path));
        std::fputs(kTelemetryHeader, telemetry_file_);
    }
    const SimEnvConfig &env = env_setup_.env;
    const double max_speed_mps = env.max_speed_mps.has_value ? env.max_speed_mps.value : env.base_max_speed_mps;
    std::println("[opengigaflow_agent] town={} tick_dt={} dt={} route_goals={} max_speed_mps={:.1f} (C_vel={:.2f}) "
                 "zero_partner_stopped_time={} vru_size_pad_m={:g}",
                 town, python_float_repr(tick_dt_), python_float_repr(dt_), route_goals_.size(), max_speed_mps,
                 max_speed_mps / env.base_max_speed_mps, settings_.zero_partner_stopped_time ? 1 : 0,
                 settings_.vru_size_pad_m);
    std::fflush(stdout);
    initialized_ = true;
    return {};
}

std::array<double, 8> ShadowEgo::plant_state(const CarlaBinState &state) {
    double vx = state.vx, vy = state.vy;
    plant_speed_mps_ = vx * std::cos(state.heading) + vy * std::sin(state.heading);
    controller_->observe(plant_speed_mps_, -state.yaw_rate, tick_dt_);
    if (plant_speed_mps_ < kStandstillSpeedMps) {
        const bool braked_to_a_stop = !held_ && intent_accel_mps2_ <= 0.0;
        if (braked_to_a_stop || intent_accel_mps2_ < 0.0) {
            // like the jerk model's, the acceleration starts again from zero; the ego never reverses
            held_ = true;
            intent_accel_mps2_ = 0.0;
        }
        if (plant_speed_mps_ * intent_accel_mps2_ <= 0.0) {
            // held, or creeping against the launch: the jerk model would read that as a stop and cancel the launch
            vx = 0.0;
            vy = 0.0;
        }
    } else {
        held_ = false;
    }
    // the jerk model moves the box centre along its heading; CARLA's centre swings about the rear axle instead
    const double wheelbase_m = kDriveWheelbasePerLength * 2.0 * ego_extent_[0];
    const double curvature_per_m = std::tan(intent_steering_rad_) / wheelbase_m;
    const double travel_heading =
        state.heading + std::atan(controller_->gains().rear_axle_to_center_m * curvature_per_m);
    return {state.x, state.y, state.z, travel_heading, vx, vy, state.yaw_rate, intent_accel_mps2_};
}

std::expected<void, std::string> ShadowEgo::sync(const CosimSnapshot &snapshot) {
    char error[SIM_ERROR_CAPACITY] = {};
    SimVecEnv *vec = worker_->vec_env;
    const CarlaActorState &ego_state = snapshot.ego;
    ego_speed_carla_ = carla_ego_speed(ego_state);
    plant_gear_ = snapshot.ego_gear;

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
            const bool is_vru = row[kIsWalker] > 0.0 || row[kIsTwoWheeler] > 0.0;
            const double pad = is_vru ? settings_.vru_size_pad_m : 0.0;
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

std::expected<std::array<double, 3>, std::string> ShadowEgo::integrate(const std::array<float, 2> &action) {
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
    try {
        return controller_->step(intent_accel_mps2_, curvature_per_m, plant_speed_mps_, plant_gear_,
                                 held_ && intent_accel_mps2_ <= 0.0);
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
    if (capture && obs_replay_->env.frame_count < settings_.obs_html_max_steps) {
        ObsReplay &replay = *obs_replay_;
        eval_replay_append_frame(worker_->vec_env, 0, replay.env);
        EvalReplayPolicy &policy = replay.policy;
        for (float value : observation_row()) policy.observations_f32.push_back(std::clamp(value, -kObsClip, kObsClip));
        policy.raw_action.insert(policy.raw_action.end(), last_policy_.action.begin(), last_policy_.action.end());
        policy.action_index.push_back(last_policy_.action_index);
        policy.value.push_back(last_policy_.value);
        policy.entropy.push_back(last_policy_.entropy);
        policy.policy_probs.insert(policy.policy_probs.end(), last_policy_.probs.begin(), last_policy_.probs.end());
        policy.class_count = static_cast<int>(last_policy_.probs.size());
        for (const CosimPoolCounts &pool : last_policy_.pools) {
            auto existing = std::find_if(policy.pools.begin(), policy.pools.end(),
                                         [&](const EvalReplayPolicy::Pool &p) { return p.name == pool.name; });
            if (existing == policy.pools.end()) {
                existing = policy.pools.insert(policy.pools.end(),
                                               {pool.name, static_cast<int>(pool.counts.size()), {}});
            }
            existing->counts.insert(existing->counts.end(), pool.counts.begin(), pool.counts.end());
        }
        policy.frame_count += 1;
    }
    auto control = integrate(last_policy_.action);
    if (!control) return std::unexpected(control.error());
    CosimStepResult result{last_policy_.action, *control, std::nullopt};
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
    std::print(telemetry_file_, "{},{:.3f},{:.3f},{},{},{:.1f},{:.1f},{},{:.0f},{:.0f},{:.0f},{:.0f},{:.0f},{:.0f},{:.0f},{:.0f}\n",
               step_count_, ego_speed_carla_, target_speed_mps_, python_float_repr(result.action[0]),
               goal_window_->current_index(), goal_dist, near_dist, near_state, pd.collision, pd.offroad, pd.red_light,
               pd.stop_sign, carla.collision, carla.offroad, carla.red_light, carla.stop_sign);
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
    return arrays;
}

std::vector<uint8_t> cosim_obs_replay_raw(const EvalReplayCapture &env, const EvalReplayPolicy &policy,
                                          const SimEnvConfig &env_config) {
    return eval_replay_raw(env, policy, env_config);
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
        ObsReplay &replay = *obs_replay_;
        EvalReplayPolicy &policy = replay.policy;
        policy.agent_count = 1;
        policy.raw_action_width = 2;
        policy.clipped_action = policy.raw_action;
        policy.obs_dim = row_float_count_;
        policy.action_type = "discrete";
        // _cropped_scenario: the road elements within 250 m of the ego's driven positions
        SimReplayFieldCounts fields;
        sim_replay_field_counts(&fields);
        const size_t agent_stride = static_cast<size_t>(replay.env.agent_capacity * fields.agent_f32);
        float lo_x = replay.env.agent_f32[0], lo_y = replay.env.agent_f32[1], hi_x = lo_x, hi_y = lo_y;
        for (int frame = 0; frame < replay.env.frame_count; ++frame) {
            const float fx = replay.env.agent_f32[static_cast<size_t>(frame) * agent_stride];
            const float fy = replay.env.agent_f32[static_cast<size_t>(frame) * agent_stride + 1];
            lo_x = std::min(lo_x, fx);
            lo_y = std::min(lo_y, fy);
            hi_x = std::max(hi_x, fx);
            hi_y = std::max(hi_y, fy);
        }
        lo_x -= kRoadCropMarginM;
        lo_y -= kRoadCropMarginM;
        hi_x += kRoadCropMarginM;
        hi_y += kRoadCropMarginM;
        EvalReplayCapture cropped = replay.env;
        cropped.scenario.roads.clear();
        for (const EvalReplayScenario::Road &road : replay.env.scenario.roads) {
            if (road.x.empty() || road.y.empty()) continue;
            const auto [min_x, max_x] = std::minmax_element(road.x.begin(), road.x.end());
            const auto [min_y, max_y] = std::minmax_element(road.y.begin(), road.y.end());
            if (*max_x >= lo_x && *min_x <= hi_x && *max_y >= lo_y && *min_y <= hi_y) cropped.scenario.roads.push_back(road);
        }
        SimEnvConfig header_config = env_setup_.env;
        header_config.init_step = 0;  // the co-sim's env_cfg has no init_step
        const std::vector<uint8_t> payload = eval_replay_compressed(cropped, policy, header_config);
        const std::string stem = std::format("{}/{}", settings_.obs_html_dir, route_tag_);
        {
            std::ofstream file(stem + ".replay.zlib", std::ios::binary | std::ios::trunc);
            file.write(reinterpret_cast<const char *>(payload.data()), static_cast<std::streamsize>(payload.size()));
            if (!file) return std::unexpected(std::format("{}.replay.zlib: write failed", stem));
        }
        std::string written = stem + ".replay.zlib";
        if (settings_.obs_html_render) {
            if (auto page = eval_write_replay_page(stem + ".html", payload); !page) return std::unexpected(page.error());
            written = stem + ".html";
        }
        std::println("[opengigaflow_agent] wrote obs replay ({} frames) -> {}", replay.env.frame_count, written);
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
