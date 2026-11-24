#include "cosim/nuplan_planner.hpp"

#include "cosim/cosim_numeric.hpp"
#include "env/env_config.hpp"
#include "eval/eval_config.hpp"
#include "eval/eval_report.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <format>
#include <map>
#include <print>

namespace spc {

namespace fs = std::filesystem;

namespace {

constexpr double kFarAway = 1.0e6;          // arch.py FAR_AWAY: unused agent slots out of observation range
constexpr int kEgoObsSpeedIdx = 0;          // arch.py EGO_OBS_*: write_ego_obs's column order
constexpr int kEgoObsSteeringIdx = 3;
constexpr int kEgoObsAccelLongIdx = 4;
constexpr double kProbeToleranceM = 0.5;    // _build's round-trip probe

}  // namespace

std::expected<void, std::string> nuplan_planner_settings_check(const NuplanPlannerSettings &settings) {
    if (std::min({settings.startup_jerk_cap_seconds, settings.startup_accel_jerk_cap_mps3,
                  settings.startup_brake_jerk_cap_mps3}) < 0) {
        return std::unexpected("startup_jerk_cap_seconds and the startup jerk caps must be >= 0");
    }
    if (settings.vru_size_pad_m < 0) return std::unexpected("vru_size_pad_m must be >= 0");
    SimCosimConstants constants{};
    sim_cosim_constants(&constants);
    if (!(constants.max_backward_speed <= settings.bicycle_min_speed_mps && settings.bicycle_min_speed_mps <= 0.0)) {
        return std::unexpected(std::format("bicycle_min_speed_mps must be within [{}, 0], got {}",
                                           python_float_repr(constants.max_backward_speed),
                                           python_float_repr(settings.bicycle_min_speed_mps)));
    }
    if (!(0 < settings.bicycle_center_accel_cap_margin && settings.bicycle_center_accel_cap_margin <= 1)) {
        return std::unexpected(std::format("bicycle_center_accel_cap_margin must be in (0, 1], got {}",
                                           python_float_repr(settings.bicycle_center_accel_cap_margin)));
    }
    if (settings.num_agents < 1) {
        return std::unexpected(std::format("num_agents must be >= 1 (the ego), got {}", settings.num_agents));
    }
    return {};
}

std::pair<double, double> nuplan_startup_jerk_action_bounds(double accel_cap_mps3, double brake_cap_mps3) {
    int count = 0;
    const float *jerk_long = sim_jerk_long_values(&count);
    // the env maps action < 0 onto [JERK_LONG[0], 0] and action > 0 onto [0, JERK_LONG[-1]] m/s^3
    const double lo = brake_cap_mps3 <= 0 ? -1.0
                                          : std::max(-1.0, -brake_cap_mps3 / std::abs(static_cast<double>(jerk_long[0])));
    const double hi = accel_cap_mps3 <= 0 ? 1.0 : std::min(1.0, accel_cap_mps3 / static_cast<double>(jerk_long[count - 1]));
    return {lo, hi};
}

NuplanPlanner::~NuplanPlanner() { drive_worker_destroy(worker_); }

std::expected<std::unique_ptr<NuplanPlanner>, std::string> NuplanPlanner::create(
    const std::string &model_path, const NuplanPlannerSettings &settings, std::optional<CosimPolicyFunction> policy) {
    if (auto checked = nuplan_planner_settings_check(settings); !checked) return std::unexpected(checked.error());
    std::error_code error;
    const fs::path checkpoint = fs::weakly_canonical(fs::absolute(model_path), error);
    if (error || !fs::is_regular_file(checkpoint)) {
        return std::unexpected(std::format("no checkpoint file at {}", checkpoint.string()));
    }
    std::unique_ptr<NuplanPlanner> planner(new NuplanPlanner());
    planner->model_path_ = checkpoint.string();
    planner->settings_ = settings;
    // the run's settings: config_full.yaml beside the model (or one level up), else config.yaml
    const std::string run_dir = eval_resolve_run_dir(planner->model_path_);
    std::string config_path = run_dir + "/config_full.yaml";
    if (!fs::is_regular_file(config_path)) config_path = run_dir + "/config.yaml";
    if (ConfigResult loaded = config_load_yaml_file(planner->run_config_, config_path); !loaded) {
        return std::unexpected(std::format("the run's settings ({}): {}", config_path, loaded.error()));
    }
    sim_cosim_constants(&planner->constants_);
    if (policy) planner->policy_ = std::move(*policy);
    return planner;
}

std::span<const float> NuplanPlanner::observation_row() const {
    return std::span<const float>(observations_.data(), static_cast<size_t>(row_float_count_));
}

std::expected<NuplanSetup, std::string> NuplanPlanner::setup(const NuplanScenario &scenario) {
    if (worker_ != nullptr) return std::unexpected("the scenario is set up already");
    scenario_ = scenario;
    // _find_city_bin and _resolve_map_bin: the city bin, its traffic elements and its cached origin
    city_bin_ = (fs::path(settings_.city_bin_dir) / std::format("nuplan__{}.bin", scenario.map_name)).string();
    if (!fs::is_regular_file(city_bin_)) return std::unexpected(std::format("{}: no such city bin", city_bin_));
    auto town_map = town_map_read(city_bin_);
    if (!town_map) return std::unexpected(std::format("{}: {}", city_bin_, town_map.error()));
    town_map_ = std::move(*town_map);
    geometry_ = nuplan_bin_geometry(town_map_);
    auto cached = nuplan_cached_origin(city_bin_, settings_.bin_cache_dir);
    if (!cached) return std::unexpected(cached.error());
    cached_origin_ = *cached;
    if (!cached_origin_ && geometry_.stop_line_centers.empty()) {
        return std::unexpected(std::format("{}: no traffic elements to register the origin with", city_bin_));
    }
    if (cached_origin_) transform_ = *cached_origin_;

    // _resolve_arch and Drive(**arch).reset()
    auto setup = cosim_nuplan_env_setup(run_config_, CosimNuplanSettings{.city_bin = city_bin_,
                                                                         .dt = scenario.database_interval,
                                                                         .iterations = scenario.iterations,
                                                                         .num_agents = settings_.num_agents,
                                                                         .env_overrides = settings_.env_overrides});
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
    tick_ = 0;
    const SimEnvConfig &env = env_setup_.env;
    // nuPlan reports light status only: a yellow counts down from the shortest trained yellow
    yellow_countdown_ = std::make_unique<YellowCountdown>(env.traffic_light_yellow_min_s, env.dt);
    if (std::max(settings_.startup_accel_jerk_cap_mps3, settings_.startup_brake_jerk_cap_mps3) > 0) {
        // int(round(seconds / dt)): Python rounds half to even
        startup_jerk_cap_steps_ = static_cast<int>(std::nearbyint(settings_.startup_jerk_cap_seconds / env.dt));
        const auto [lo, hi] =
            nuplan_startup_jerk_action_bounds(settings_.startup_accel_jerk_cap_mps3, settings_.startup_brake_jerk_cap_mps3);
        startup_action_bounds_ = std::pair<float, float>{static_cast<float>(lo), static_cast<float>(hi)};
    }
    bicycle_ = BicycleCommandConfig{
        .dt_s = env.dt,
        .min_speed_mps = settings_.bicycle_min_speed_mps,
        .center_accel_cap_mps2 =
            settings_.bicycle_center_accel_cap ? kNuplanEgoAccelCapMps2 * settings_.bicycle_center_accel_cap_margin : 0.0,
        .wheel_base_m = scenario.wheel_base_m,
        .rear_axle_to_center_m = scenario.rear_axle_to_center_m,
    };
    if (auto checked = bicycle_config_check(bicycle_); !checked) return std::unexpected(checked.error());
    if (!policy_) {
        auto network = cosim_policy_load(run_config_, layout, model_path_);
        if (!network) return std::unexpected(network.error());
        network_ = std::move(*network);
        policy_ = cosim_policy_function(*network_);
    }
    return NuplanSetup{.city_bin = city_bin_,
                       .goal_radius_m = env.goal_radius,
                       .goal_min_ahead_m = env.goal_radius + kNuplanRoadblockGoalMarginM,
                       .registration_needed = !cached_origin_.has_value()};
}

std::expected<void, std::string> NuplanPlanner::register_origin(
    const std::vector<std::array<double, 2>> &stop_polygon_centroids,
    const std::vector<std::array<double, 2>> &baseline_points) {
    if (worker_ == nullptr) return std::unexpected("a registration before the setup");
    auto registered = nuplan_register_origin(city_bin_, settings_.bin_cache_dir, town_map_, geometry_,
                                             stop_polygon_centroids, baseline_points);
    if (!registered) return std::unexpected(registered.error());
    cached_origin_ = *registered;
    transform_ = *registered;
    return {};
}

std::expected<void, std::string> NuplanPlanner::init(const NuplanInit &init) {
    if (worker_ == nullptr) return std::unexpected("an init before the setup");
    if (!cached_origin_) return std::unexpected(std::format("{}: the origin was not registered", city_bin_));
    if (initialized_) return std::unexpected("the scenario is initialised already");
    char error[SIM_ERROR_CAPACITY] = {};
    SimVecEnv *vec = worker_->vec_env;
    const SimEnvConfig &env = env_setup_.env;
    connector_map_ = nuplan_match_connectors_to_stop_lines(init.light_connectors, transform_, geometry_);

    // round-trip probe: slot 0 is silently not the ego when gigaflow spawning failed on the bin
    const auto [probe_x, probe_y] = transform_.loc_to_bin(init.ego.x, init.ego.y);
    {
        const int index = 0;
        const float x = static_cast<float>(probe_x), y = static_cast<float>(probe_y), zero = 0.0f;
        const auto heading = static_cast<float>(init.ego.heading);
        if (sim_cosim_set_agent_states(vec, 1, &index, &x, &y, &zero, &heading, &zero, &zero, &zero, &zero, nullptr,
                                       nullptr, error, sizeof error)
            != 0) {
            return std::unexpected(std::string(error));
        }
        float read_x = 0.0f, read_y = 0.0f, read_z = 0.0f, read_heading = 0.0f, read_length = 0.0f, read_width = 0.0f;
        int read_id = 0;
        sim_cosim_active_agent_states(vec, &read_x, &read_y, &read_z, &read_heading, &read_id, &read_length,
                                      &read_width);
        if (std::abs(static_cast<double>(read_x) - probe_x) > kProbeToleranceM
            || std::abs(static_cast<double>(read_y) - probe_y) > kProbeToleranceM) {
            return std::unexpected(std::format(
                "{}: shadow env agent slot 0 is not the ego (set ({:.1f}, {:.1f}), read ({:.1f}, {:.1f})). Gigaflow "
                "spawning likely failed on this bin -- check for '[GIGAFLOW WARNING]'/'[ERROR]' in the worker stdout; "
                "a map-only city bin without lane connectivity (exit_lanes) is the known cause.",
                fs::path(city_bin_).filename().string(), probe_x, probe_y, read_x, read_y));
        }
    }

    // the route goals: nuPlan frame -> bin frame, directions from the ego on
    if (init.goals.empty()) return std::unexpected("the route has no goal");
    route_connector_ids_ = init.route_connector_ids;
    std::vector<std::array<double, 2>> goals_bin;
    goals_bin.reserve(init.goals.size());
    for (const auto &goal : init.goals) goals_bin.push_back({goal[0] - transform_.ox, goal[1] - transform_.oy});
    const std::vector<RouteGoal> route_goals =
        route_goals_from_xy(goals_bin, std::array<double, 2>{probe_x, probe_y});
    goal_window_ = std::make_unique<RouteGoalWindow>(route_goals, env.num_goals, env.goal_radius,
                                                     settings_.sliding_goal_window);
    {
        const int index = 0;
        const auto length = static_cast<float>(scenario_.length_m), width = static_cast<float>(scenario_.width_m);
        if (sim_cosim_set_agent_sizes(vec, 1, &index, &length, &width, error, sizeof error) != 0) {
            return std::unexpected(std::string(error));
        }
    }
    if (!settings_.obs_html_dir.empty()) {
        // logged_ego_boxes: the human-driven ego per iteration in the bin frame, float32
        ghost_.clear();
        for (const auto &box : init.logged_ego) {
            const auto [bx, by] = transform_.loc_to_bin(box[0], box[1]);
            ghost_.push_back({static_cast<float>(bx), static_cast<float>(by), static_cast<float>(box[2]),
                              static_cast<float>(box[3]), static_cast<float>(box[4])});
        }
        obs_replay_ = cosim_obs_replay_begin(vec, env.num_goals, settings_.obs_html_max_steps);
    }
    std::println("[opengigaflow_planner] bin={} lights={}/{} goals={}", fs::path(city_bin_).filename().string(),
                 connector_map_.size(), geometry_.num_traffic(), init.goals.size());
    std::fflush(stdout);
    // nuPlan's history buffer: its last entry is the current observation, which the first step counts
    for (const std::vector<NuplanTrackedSpeed> &observation : init.history) {
        advance_partner_stopped_s(observation, [](const NuplanTrackedSpeed &object) { return object.speed_mps; });
    }
    initialized_ = true;
    return {};
}

template <class Objects, class Speed>
void NuplanPlanner::advance_partner_stopped_s(const Objects &objects, Speed speed_of) {
    // _advance_partner_stopped_s: one observation step per nuPlan track; a track missing from the step starts over
    const double step_s = scenario_.database_interval;
    std::unordered_map<std::string, double> stopped;
    for (const auto &object : objects) {
        const bool is_stopped = speed_of(object) < constants_.agent_stopped_speed_threshold;
        const auto previous = partner_stopped_s_.find(object.token);
        const double previous_s = previous == partner_stopped_s_.end() ? 0.0 : previous->second;
        stopped[object.token] = is_stopped ? previous_s + step_s : 0.0;
    }
    partner_stopped_s_ = std::move(stopped);
}

std::expected<void, std::string> NuplanPlanner::check_bicycle_response(const NuplanEgoState &ego) const {
    if (!last_bicycle_step_) return {};
    const BicycleStep &last = *last_bicycle_step_;
    const double elapsed_s = static_cast<double>(ego.time_us - last.time_us) * 1e-6;
    if (elapsed_s <= 0) {
        return std::unexpected(
            std::format("nuPlan ego time did not advance since the last command ({:.6f} s)", elapsed_s));
    }
    const BicycleResponse expected =
        bicycle_response(bicycle_, last.plant_accel_mps2, last.accel_cmd_mps2, last.plant_speed_mps, elapsed_s);
    const double accel = ego.rear_axle_accel_mps2, speed = ego.rear_axle_speed_mps;
    if (std::abs(accel - expected.accel_mps2) > kNuplanBicycleResponseToleranceMps
        || std::abs(speed - expected.speed_mps) > kNuplanBicycleResponseToleranceMps) {
        return std::unexpected(std::format(
            "nuPlan ego accel/speed ({:.4f}, {:.4f}) are not the kinematic bicycle model's response ({:.4f}, {:.4f}) "
            "to the last command; the planner needs ego_controller=one_stage_controller and its bicycle time "
            "constants must match that model",
            accel, speed, expected.accel_mps2, expected.speed_mps));
    }
    return {};
}

std::expected<void, std::string> NuplanPlanner::sync(const NuplanStepInput &input) {
    char error[SIM_ERROR_CAPACITY] = {};
    SimVecEnv *vec = worker_->vec_env;
    const SimEnvConfig &env = env_setup_.env;
    const NuplanEgoState &ego = input.ego;

    // the ego (slot 0): the plant's pose, speed and yaw rate; its lagged accel/steering would make the snaps stick
    const double h = ego.heading;
    const auto [ex, ey] = transform_.loc_to_bin(ego.x, ego.y);
    if (auto checked = check_bicycle_response(ego); !checked) return std::unexpected(checked.error());
    const double speed = ego.rear_axle_speed_mps;
    const double intent_accel = last_bicycle_step_ ? last_bicycle_step_->intent_accel_mps2 : ego.rear_axle_accel_mps2;
    {
        const int index = 0;
        const float x = static_cast<float>(ex), y = static_cast<float>(ey), z = 0.0f;
        const auto heading = static_cast<float>(h);
        const auto vx = static_cast<float>(speed * std::cos(h)), vy = static_cast<float>(speed * std::sin(h));
        const auto yaw_rate = static_cast<float>(ego.yaw_rate_radps);
        const auto accel = static_cast<float>(bicycle_floor_clamped_intent_accel(bicycle_, speed, intent_accel));
        const auto steering = static_cast<float>(last_bicycle_step_ ? last_bicycle_step_->intent_steering_rad
                                                                     : ego.tire_steering_rad);
        if (sim_cosim_set_agent_states(vec, 1, &index, &x, &y, &z, &heading, &vx, &vy, &yaw_rate, &accel, nullptr,
                                       &steering, error, sizeof error)
            != 0) {
            return std::unexpected(std::string(error));
        }
    }

    // stopped time follows the nuPlan track, not the shadow slot (slots shift whenever a track appears or ends)
    advance_partner_stopped_s(input.objects, [](const NuplanTrackedObject &object) { return object.speed_mps; });
    std::vector<const NuplanTrackedObject *> kept;
    for (const NuplanTrackedObject &object : input.objects) {
        if (object.kept) kept.push_back(&object);
    }
    int partner_count = 0;
    if (!kept.empty()) {
        NuplanPartnerRows rows = nuplan_partner_rows(kept, transform_);
        std::vector<float> stopped_s;
        stopped_s.reserve(kept.size());
        for (const NuplanTrackedObject *object : kept) {
            stopped_s.push_back(static_cast<float>(partner_stopped_s_.at(object->token)));
        }
        if (settings_.vru_size_pad_m > 0) nuplan_pad_vru_partner_sizes(rows, settings_.vru_size_pad_m);
        // nearest first only when the slots run out: the devkit orders by type and token
        const std::vector<int> keep = nuplan_nearest_partner_slots(rows.x, rows.y, ex, ey, settings_.num_agents - 1);
        partner_count = static_cast<int>(keep.size());
        std::vector<int> idx(keep.size());
        std::vector<float> x, y, heading, vx, vy, length, width, stopped;
        for (size_t k = 0; k < keep.size(); ++k) {
            const auto j = static_cast<size_t>(keep[k]);
            idx[k] = static_cast<int>(1 + k);
            x.push_back(rows.x[j]);
            y.push_back(rows.y[j]);
            heading.push_back(rows.heading[j]);
            vx.push_back(rows.vx[j]);
            vy.push_back(rows.vy[j]);
            length.push_back(rows.length[j]);
            width.push_back(rows.width[j]);
            stopped.push_back(stopped_s[j]);
        }
        // tracks carry no z, yaw rate or acceleration; partner observations never read the latter two
        const std::vector<float> zeros(keep.size(), 0.0f);
        if (sim_cosim_set_agent_states(vec, partner_count, idx.data(), x.data(), y.data(), zeros.data(),
                                       heading.data(), vx.data(), vy.data(), zeros.data(), zeros.data(), stopped.data(),
                                       nullptr, error, sizeof error)
                != 0
            || sim_cosim_set_agent_sizes(vec, partner_count, idx.data(), length.data(), width.data(), error,
                                         sizeof error)
                   != 0) {
            return std::unexpected(std::string(error));
        }
    }
    const int surplus_count = settings_.num_agents - 1 - partner_count;
    if (surplus_count > 0) {
        std::vector<int> surplus(static_cast<size_t>(surplus_count));
        for (int k = 0; k < surplus_count; ++k) surplus[static_cast<size_t>(k)] = 1 + partner_count + k;
        const std::vector<float> far(static_cast<size_t>(surplus_count), static_cast<float>(kFarAway));
        const std::vector<float> zero(static_cast<size_t>(surplus_count), 0.0f);
        if (sim_cosim_set_agent_states(vec, surplus_count, surplus.data(), far.data(), far.data(), far.data(),
                                       zero.data(), zero.data(), zero.data(), zero.data(), zero.data(), nullptr, nullptr,
                                       error, sizeof error)
            != 0) {
            return std::unexpected(std::string(error));
        }
    }

    const int num_traffic = geometry_.num_traffic();
    if (num_traffic > 0) {
        last_light_states_ = nuplan_traffic_light_states(input.lights, connector_map_, num_traffic, route_connector_ids_);
        const float *yellow_argument = nullptr;
        std::vector<float> yellow_remaining_s;
        if (env.obs_traffic_light_yellow_remaining) {
            std::vector<int64_t> yellow_elements;
            for (int j = 0; j < num_traffic; ++j) {
                if (last_light_states_[static_cast<size_t>(j)] == kNuplanLightStateYellow) yellow_elements.push_back(j);
            }
            // ego_state.time_point.time_s: time_us * 1e-6
            const std::map<int64_t, double> countdown_s =
                yellow_countdown_->tick(yellow_elements, static_cast<double>(ego.time_us) * 1e-6);
            yellow_remaining_s.assign(static_cast<size_t>(num_traffic), 0.0f);
            for (const auto &[j, remaining_s] : countdown_s) {
                yellow_remaining_s[static_cast<size_t>(j)] = static_cast<float>(remaining_s);
            }
            // Drive.set_traffic_light_states: finite, >= 0, clipped to the training maximum in float32
            const auto yellow_max = static_cast<float>(env.traffic_light_yellow_max_s);
            for (float &value : yellow_remaining_s) {
                if (!std::isfinite(value) || value < 0.0f) return std::unexpected("yellow_remaining_s must be finite and >= 0");
                value = std::min(value, yellow_max);
            }
            yellow_argument = yellow_remaining_s.data();
        }
        if (sim_cosim_set_traffic_light_states(vec, last_light_states_.data(), yellow_argument, error, sizeof error)
            != 0) {
            return std::unexpected(std::string(error));
        }
    }
    if (auto synced = goal_window_->sync(vec, ex, ey); !synced) return std::unexpected(synced.error());
    return {};
}

std::expected<NuplanCommand, std::string> NuplanPlanner::step(const NuplanStepInput &input) {
    if (!initialized_) return std::unexpected("a planning step before the scenario's init");
    if (auto synced = sync(input); !synced) return std::unexpected(synced.error());
    const int scenario_length = env_setup_.env.scenario_length;
    if (tick_ + 1 > scenario_length - 1) {
        return std::unexpected(std::format(
            "shadow env tick {} reached scenario_length {}; nuPlan planned more iterations than the scenario declared",
            tick_, scenario_length));
    }
    sim_cosim_recompute_observations(worker_->vec_env);
    const bool capture = obs_replay_.has_value();
    const CosimPolicyStep policy_step = policy_(observation_row(), capture);
    std::array<float, 2> action = policy_step.action;
    if (startup_action_bounds_ && tick_ < startup_jerk_cap_steps_) {
        // np.clip(act[:, 0], lo, hi, out=act[:, 0]) on float32
        action[0] = std::min(std::max(action[0], startup_action_bounds_->first), startup_action_bounds_->second);
    }
    if (capture) cosim_obs_replay_capture(*obs_replay_, worker_->vec_env, observation_row(), action, policy_step);
    actions_[0] = action[0];
    actions_[1] = action[1];
    try {
        SimLogValues log;
        drive_worker_step(*worker_, &log);  // integrates the ego one dt; the background is synced again next call
    } catch (const std::exception &failure) {
        return std::unexpected(std::format("shadow env step: {}", failure.what()));
    }
    tick_ += 1;
    if (auto written = write_replay_at_scenario_end(input.iteration); !written) return std::unexpected(written.error());

    // _bicycle_action_trajectory: the shadow env's post-step accel and steering become the bicycle model's commands
    const NuplanEgoState &ego = input.ego;
    const double intent_accel = static_cast<double>(observations_[kEgoObsAccelLongIdx]) * constants_.accel_long_norm;
    const double intent_steering = static_cast<double>(observations_[kEgoObsSteeringIdx]) * constants_.steering_limit;
    const double shadow_speed = static_cast<double>(observations_[kEgoObsSpeedIdx]) * env_setup_.env.obs_norm_speed_mps;
    const double accel = ego.rear_axle_accel_mps2, speed = ego.rear_axle_speed_mps;
    const BicycleCommand command =
        bicycle_commands(bicycle_, intent_accel, intent_steering, accel, ego.tire_steering_rad, speed,
                         ego.yaw_rate_radps, speed != 0.0 && shadow_speed == 0.0);
    last_bicycle_step_ = BicycleStep{.time_us = ego.time_us,
                                     .plant_accel_mps2 = accel,
                                     .plant_speed_mps = speed,
                                     .accel_cmd_mps2 = command.accel_mps2,
                                     .intent_accel_mps2 = intent_accel,
                                     .intent_steering_rad = intent_steering};
    return NuplanCommand{command.accel_mps2, command.steering_rate_radps, action};
}

std::expected<void, std::string> NuplanPlanner::write_replay_at_scenario_end(int iteration) {
    if (!obs_replay_ || iteration < scenario_.iterations - 2) return {};
    const int frames = obs_replay_->env.frame_count;
    std::string written = "None";
    if (frames > 0) {
        auto path = cosim_obs_replay_write(*obs_replay_, env_setup_.env, row_float_count_,
                                           (fs::path(settings_.obs_html_dir) / scenario_.token).string(),
                                           settings_.obs_html_render, &ghost_);
        if (!path) return std::unexpected(path.error());
        written = *path;
    }
    std::println("[opengigaflow_planner] wrote obs replay ({} steps) -> {}", frames, written);
    std::fflush(stdout);
    obs_replay_.reset();
    return {};
}

void NuplanPlanner::finish() {
    drive_worker_destroy(worker_);
    worker_ = nullptr;
    obs_replay_.reset();
    initialized_ = false;
}

}  // namespace spc
