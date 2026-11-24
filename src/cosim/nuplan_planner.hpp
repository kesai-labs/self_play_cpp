// The nuPlan planner's shadow env and policy: the port of PufferDrive eval/opengigaflow/ocean/cosim/nuplan/planner.py
// (OpenGigaFlowPlanner: _build, _sync, compute_planner_trajectory, _bicycle_action_trajectory,
// _check_bicycle_response, _advance_partner_stopped_s, _write_obs_replay_at_scenario_end) behind spc_nuplan_server
// (nuplan_server.hpp).
//
// nuPlan runs the planner in its own Python process (eval/opengigaflow/ocean/cosim/nuplan/planner.py, a thin class):
// it reads nuPlan's map and objects and sends what they say; this side holds the shadow env (the simulator in co-sim
// mode on the scenario's city bin: one policy agent, every other agent slot a partner nuPlan moves, the lights, the
// route goals), the run's network on the CPU and the commands for nuPlan's kinematic bicycle model.
//
// One scenario: setup (the city bin, its origin, the shadow env, the network), register_origin when the bin's origin
// is not cached, init (the first planning call's _build: lights, route goals, the logged ego for the replay, the
// history's stopped times), then one step per planning iteration, finish.
//
// Every value in the reference's float64 or float32 and operation order; the policy is a hook (CosimPolicyFunction),
// so tests put the reference's recorded outputs in the network's place and compare everything else bit for bit
// (tests/cosim/test_nuplan_planner.cpp against tests/golden/nuplan/, tools/export_nuplan_goldens.py).
#pragma once

#include "cosim/cosim_env.hpp"
#include "cosim/cosim_goals.hpp"
#include "cosim/cosim_obs_replay.hpp"
#include "cosim/cosim_policy.hpp"
#include "cosim/nuplan_bicycle.hpp"
#include "cosim/nuplan_bridge.hpp"
#include "env/drive_worker.hpp"

#include <array>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace spc {

inline constexpr double kNuplanBicycleResponseToleranceMps = 1e-4;  // BICYCLE_RESPONSE_TOL (m/s^2 and m/s)
inline constexpr double kNuplanRoadblockGoalMarginM = 5.0;  // ROADBLOCK_GOAL_MARGIN_M: the planner's first goal lies
                                                            // this far beyond the goal radius ahead of the ego

// The planner's settings (opengigaflow_planner.yaml) the server uses; map_radius, goal_spacing and horizon_seconds
// stay with the Python planner, which uses them.
struct NuplanPlannerSettings {
    std::string city_bin_dir;   // whole-city map-only bins nuplan__<map>.bin
    std::string bin_cache_dir;  // origin sidecars when the bin's folder is read-only
    int num_agents = 64;        // the shadow agent pool: the ego and num_agents - 1 streamed partners
    bool sliding_goal_window = true;
    double startup_jerk_cap_seconds = 1.5;
    double startup_accel_jerk_cap_mps3 = 2.0;  // 0 = uncapped
    double startup_brake_jerk_cap_mps3 = 2.0;
    double vru_size_pad_m = 0.8;
    double bicycle_min_speed_mps = 0.0;
    bool bicycle_center_accel_cap = true;
    double bicycle_center_accel_cap_margin = 0.95;
    std::vector<std::pair<std::string, std::string>> env_overrides;  // Drive keys as YAML scalars, in order
    std::string obs_html_dir;   // empty: no replay
    int obs_html_max_steps = 800;
    bool obs_html_render = true;
};

// OpenGigaFlowPlanner.__init__'s checks, with its messages.
std::expected<void, std::string> nuplan_planner_settings_check(const NuplanPlannerSettings &settings);

// startup_jerk_action_bounds: [lo, hi] of the continuous longitudinal jerk action for the caps (0 = uncapped).
std::pair<double, double> nuplan_startup_jerk_action_bounds(double accel_cap_mps3, double brake_cap_mps3);

// What the planner knows of the scenario before its first planning call.
struct NuplanScenario {
    std::string map_name;       // map_api.map_name without ".gpkg": the city bin nuplan__<map_name>.bin
    std::string token;          // the scenario token: the replay's file name
    double database_interval = 0.0;  // the planning step (s)
    int iterations = 0;         // scenario.get_number_of_iterations()
    // the ego's vehicle (the first ego state's car_footprint)
    double length_m = 0.0, width_m = 0.0, wheel_base_m = 0.0, rear_axle_to_center_m = 0.0;
};

struct NuplanSetup {
    std::string city_bin;
    double goal_radius_m = 0.0;     // the shadow env's
    double goal_min_ahead_m = 0.0;  // goal_radius + ROADBLOCK_GOAL_MARGIN_M: roadblock_centroid_goals' min_ahead_m
    bool registration_needed = false;  // no cached origin: the planner sends the map's landmarks (register_origin)
};

// One EgoState as the planner reads it (nuPlan's map frame).
struct NuplanEgoState {
    double x = 0.0, y = 0.0, heading = 0.0;  // center
    double rear_axle_speed_mps = 0.0;        // dynamic_car_state.rear_axle_velocity_2d.x
    double rear_axle_accel_mps2 = 0.0;       // dynamic_car_state.rear_axle_acceleration_2d.x
    double yaw_rate_radps = 0.0;             // dynamic_car_state.angular_velocity
    double tire_steering_rad = 0.0;          // tire_steering_angle
    int64_t time_us = 0;                     // time_point.time_us
};

struct NuplanTrackedSpeed {
    std::string token;
    double speed_mps = 0.0;  // math.hypot of its velocity, 0 without one
};

// The first planning call's _build, from the planner's map queries.
struct NuplanInit {
    NuplanEgoState ego;
    std::vector<NuplanConnectorEntry> light_connectors;  // signalised lane connectors within map_radius (nuPlan frame)
    std::vector<std::string> route_connector_ids;        // the lane-graph route's lanes and connectors
    std::vector<std::array<double, 2>> goals;            // the route goals (nuPlan frame), at least one
    std::vector<std::array<double, 5>> logged_ego;       // per iteration x, y, heading, length, width (nuPlan frame)
    std::vector<std::vector<NuplanTrackedSpeed>> history;  // the history buffer's observations before the current one
};

struct NuplanStepInput {
    int iteration = 0;  // current_input.iteration.index
    NuplanEgoState ego;
    std::vector<NuplanTrackedObject> objects;  // every tracked object, the devkit's order
    std::vector<NuplanLightStatus> lights;     // traffic_light_data, the devkit's order
};

// The ActionTrajectory's content.
struct NuplanCommand {
    double accel_mps2 = 0.0;
    double steering_rate_radps = 0.0;
    std::array<float, 2> action{};  // the policy's action as the shadow env executed it (raw_action)
};

class NuplanPlanner {
  public:
    // model_path: the run's model file (its folder holds config_full.yaml or config.yaml). policy: nullopt = the
    // run's network on the CPU.
    static std::expected<std::unique_ptr<NuplanPlanner>, std::string> create(
        const std::string &model_path, const NuplanPlannerSettings &settings,
        std::optional<CosimPolicyFunction> policy = std::nullopt);
    ~NuplanPlanner();
    NuplanPlanner(const NuplanPlanner &) = delete;
    NuplanPlanner &operator=(const NuplanPlanner &) = delete;

    std::expected<NuplanSetup, std::string> setup(const NuplanScenario &scenario);
    // _city_bin_origin's registration: GPKG stop-polygon centroids and baseline points (nuPlan frame).
    std::expected<void, std::string> register_origin(const std::vector<std::array<double, 2>> &stop_polygon_centroids,
                                                     const std::vector<std::array<double, 2>> &baseline_points);
    std::expected<void, std::string> init(const NuplanInit &init);
    std::expected<NuplanCommand, std::string> step(const NuplanStepInput &input);
    // generate_planner_report: frees the shadow env.
    void finish();

    // State for tests and log lines.
    const NuplanTransform &transform() const { return transform_; }
    const NuplanConnectorMap &connector_map() const { return connector_map_; }
    int traffic_element_count() const { return geometry_.num_traffic(); }
    const std::vector<int32_t> &light_states() const { return last_light_states_; }
    const RouteGoalWindow &goal_window() const { return *goal_window_; }
    std::span<const float> observation_row() const;
    const SimEnvConfig &env_config() const { return env_setup_.env; }
    double conditioning_accel_scale() const { return env_setup_.cosim.conditioning_accel_scale; }
    int64_t tick() const { return tick_; }

  private:
    NuplanPlanner() = default;
    std::expected<void, std::string> sync(const NuplanStepInput &input);
    std::expected<void, std::string> check_bicycle_response(const NuplanEgoState &ego) const;
    template <class Objects, class Speed>
    void advance_partner_stopped_s(const Objects &objects, Speed speed_of);
    std::expected<void, std::string> write_replay_at_scenario_end(int iteration);

    // settings and run
    std::string model_path_;
    NuplanPlannerSettings settings_;
    TrainerConfig run_config_;
    SimCosimConstants constants_{};
    std::optional<CosimPolicy> network_;
    CosimPolicyFunction policy_;

    // the scenario
    NuplanScenario scenario_;
    std::string city_bin_;
    TownMap town_map_;
    NuplanBinGeometry geometry_;
    std::optional<NuplanTransform> cached_origin_;
    NuplanTransform transform_;
    CosimEnvSetup env_setup_;
    BicycleCommandConfig bicycle_{};
    int startup_jerk_cap_steps_ = 0;
    std::optional<std::pair<float, float>> startup_action_bounds_;  // float32, as np.clip uses them on float32

    // the shadow env (Drive) and its one agent row
    DriveWorker *worker_ = nullptr;
    std::vector<float> observations_, actions_, rewards_;
    std::vector<unsigned char> terminals_, truncations_, masks_;
    int row_float_count_ = 0;
    int64_t tick_ = 0;  // Drive.tick: steps since the reset

    // _build's state
    bool initialized_ = false;
    NuplanConnectorMap connector_map_;
    std::vector<std::string> route_connector_ids_;
    std::unique_ptr<RouteGoalWindow> goal_window_;
    std::unique_ptr<YellowCountdown> yellow_countdown_;
    std::vector<std::array<float, 5>> ghost_;  // the logged ego in the bin frame (the replay's ghost)
    std::optional<CosimObsReplay> obs_replay_;

    // per planning call
    struct BicycleStep {  // the plant state the last call saw, its command and the integrator's post-step state
        int64_t time_us = 0;
        double plant_accel_mps2 = 0.0, plant_speed_mps = 0.0, accel_cmd_mps2 = 0.0;
        double intent_accel_mps2 = 0.0, intent_steering_rad = 0.0;
    };
    std::optional<BicycleStep> last_bicycle_step_;
    std::unordered_map<std::string, double> partner_stopped_s_;  // track token -> seconds below the stopped speed
    std::vector<int32_t> last_light_states_;
};

}  // namespace spc
