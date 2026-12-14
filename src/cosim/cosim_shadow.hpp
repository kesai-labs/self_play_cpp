// The shadow env that drives one CARLA leaderboard ego: the port of PufferDrive
// opengigaflow/ocean/cosim/carla/shadow_ego.py (ShadowEgo) with its outputs (telemetry CSV, world log .npz,
// cosim/obs_replay.py's replay).
//
// Every CARLA tick the server gets a snapshot of the ego and its nearest actors, writes them into the shadow env (one
// policy agent, every other agent slot a partner streamed from CARLA, the lights and the route goals), recomputes the
// observations, runs the policy on the CPU, steps the shadow env once (the jerk integrator's acceleration and
// steering) and turns those into pedals and steer for CARLA's physics. The environment variables of the reference
// (COSIM_*) set the same options: cosim_settings_from_environment.
//
// The policy is a function of the observation row (CosimPolicyFunction): the server's is the run's network on the
// CPU (src/cosim/cosim_policy.hpp); tests put the reference's recorded outputs in its place, so everything else can be
// compared bit for bit.
#pragma once

#include "cosim/cosim_bridge.hpp"
#include "cosim/cosim_env.hpp"
#include "cosim/cosim_goals.hpp"
#include "cosim/cosim_npz.hpp"
#include "cosim/cosim_obs_replay.hpp"
#include "cosim/cosim_ground_truth.hpp"
#include "cosim/cosim_pedals.hpp"
#include "cosim/cosim_plant_hold.hpp"
#include "cosim/cosim_policy.hpp"
#include "env/drive_worker.hpp"
#include "env/eval_worker.hpp"
#include "eval/eval_replay.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <expected>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace spc {

// CosimSettings::slip_forward_only: the forward speed from which the ego's heading holds the whole slip (m/s)
inline constexpr double kSlipWholeForwardSpeedMps = 0.5;
// env.obs_measured_motion (ours): CARLA's longitudinal acceleration is the change of its speed over this long; the one
// CARLA reports changes from tick to tick
inline constexpr double kMeasuredAccelWindowS = 0.1;

// The options of shadow_ego.py's environment variables (COSIM_EVAL_DEFAULTS are the defaults).
struct CosimSettings {
    std::optional<double> max_speed_mps = 30.0;      // COSIM_MAX_SPEED_MPS; empty text: the run's own cap
    bool zero_partner_stopped_time = true;           // COSIM_ZERO_PARTNER_STOPPED_TIME
    // COSIM_VRU_SIZE_PAD_M: added to the length and the width of a walker's box in the policy's observation (the
    // reference's eval hack, for walkers and two-wheelers alike: self-play spawns nothing below 0.8 x 0.8 m). CARLA
    // scores the true boxes.
    double vru_size_pad_m = 0.8;
    // COSIM_TWO_WHEELER_SIZE_PAD_M (ours): the same for a two-wheeler (a bicycle or a motorbike: an actor of two
    // wheels); unset or empty: 0, the true box (user, 2026-12-11: "lets make the smaller bicycles the default then").
    // Log replay trains on nuPlan's and NuRec's cyclists at their logged boxes, in whose range CARLA's bicycles lie
    // unpadded, not padded (eval/cosim/README.md, "Eval adjustments"). 0.8, vru_size_pad_m's, is the reference's.
    double two_wheeler_size_pad_m = 0.0;
    std::optional<int> obs_slots_partners_n = 40;    // COSIM_OBS_SLOTS_PARTNERS_N; empty text: the run's
    bool pedal_yellow_margin = true;                 // COSIM_PEDAL_YELLOW_MARGIN
    // COSIM_PEDAL_REVERSE (not in the reference at the port's commit; its own setting of that name until its commit
    // cda8d310): a standing car that is asked for a negative acceleration backs up (cosim_plant_hold.hpp), down to
    // the jerk model's floor of 2 m/s, and the telemetry gets the columns of the pedals. false: it stays on the
    // brake, the reference's driving bit for bit.
    bool pedal_reverse = false;
    // COSIM_SLIP_FORWARD_ONLY (ours, not in the reference; on for Town13 validation): the ego is told CARLA's yaw plus
    // the travel heading's slip (ShadowEgo::plant_state) only while the car moves forwards, the slip growing with the
    // speed and whole from kSlipWholeForwardSpeedMps; standing and backing up it is told CARLA's yaw. Backwards the
    // slip, which follows the commanded steer at once, points against the turn that steer starts: the heading the
    // policy was shown moved against the commanded turn on 44 % of the reverse ticks of job 14998's route 7 seed 0,
    // CARLA's car on 0.1 % (eval/cosim/README.md, "The reverse gear"), and training's heading never does. Faded in
    // forwards, the heading does not jump where the car starts or stops. false: the travel heading at every speed.
    bool slip_forward_only = false;
    // COSIM_STOP_SIGN_LANE_LINES (ours, not in the reference; on for Town13 validation): a stop sign's line spans its
    // driving lane, as the training maps' lines do, and lies 0.3 m (Town13) past the trigger centre along the lane,
    // so that a standstill the shadow env counts is one Leaderboard 2.0 counts (cosim_bridge.hpp
    // carla_stop_sign_lane_lines). false: the reference's line through the trigger centre as wide as the trigger
    // volume's reported extent, which CARLA 0.9.15 turns with the road's direction: on Town13 0.02 to 3.4 m wide on
    // lanes of 2.75 m, and on its lines of 0.15 and 0.21 m the ego ran the sign in every pass of job 14998.
    bool stop_sign_lane_lines = false;
    // COSIM_BRAKE_LIMIT_MPS2 (ours; sim/README.md "The braking limit per agent"): the ego's strongest braking that the
    // policy is told and the shadow env allows, m/s^2; unset or empty: the reference's 5. Needs a run trained with
    // env.brake_limit_random_max_mps2, within its range.
    std::optional<double> brake_limit_mps2;
    // COSIM_STEER_LIMIT_RAD and COSIM_LATERAL_LIMIT_MPS2 (ours; sim/README.md "The car's options"): the same for the ego's
    // largest steering angle, the one at which the jerk model's car of its length turns as tightly (wheelbase 0.6 x the
    // length; 0.83 for both leaderboards' Lincoln MKZ, whose full steer turns on a radius of 2.7 m), and for its largest
    // lateral acceleration; unset or empty: the reference's 0.55 rad and 4 m/s^2. They need a run trained with
    // env.steer_limit_random_max_rad and env.lateral_limit_random_max_mps2, within its ranges.
    std::optional<double> steer_limit_rad;
    std::optional<double> lateral_limit_mps2;
    // COSIM_ACCEL_LIMIT_MPS2 (ours, not in the reference): the ego's positive acceleration cap that the shadow env
    // allows and the policy is told, m/s^2, as the conditioning coefficient C_acc = it / 2.5 that every run's agents
    // draw from [0.666, 1.5] and are shown; unset or empty: C_acc 1, the reference's 2.5 m/s^2. Within the run's
    // trained range: [1.665, 3.75], or up to 2.5 x env.accel_scale_random_max for a run trained with that key.
    // At 2.5 the strongest request reaches throttle 0.64 to 0.73 between 2.6 and 17 m/s on the Leaderboard 2.0 ego,
    // whose full throttle gives 5 to 7 m/s^2 there (eval/cosim/README.md, "What CARLA 0.9.15's vehicles accelerate at
    // full throttle").
    std::optional<double> accel_limit_mps2;
    // COSIM_GOAL_RADIUS_M (ours, not in the reference): the distance at which the ego's goal counts as reached, m,
    // which the policy is told as the goal-radius coefficient that every run's agents draw from [2, 12]; unset or
    // empty: the reference's 10. At 10 a goal on the route's lane is reached from the lane beside it.
    std::optional<double> goal_radius_m;
    // COSIM_ROUTE_GOAL_LANES (ours, not in the reference; README.md "Goal lanes and turn gates"): a route goal whose lane,
    // which the policy's lane distances lead to, is none that the dense route drives on at the goal gets the route's
    // (cosim_route_lanes.hpp). false: the reference's, the map's lane nearest to the goal along the step between the two
    // dense route points there. At a junction's entry these two are often one place, the direction is rounding noise and
    // the goal gets a crossing lane or none; several lanes begin and end there, and it can get another approach's or the
    // one that goes on where the route turns. Of Town13's goals 17 % have a wrong lane or none.
    bool route_goal_lanes = false;
    // COSIM_GATE_GOAL_RADIUS_M (ours, not in the reference): the distance at which a turn gate counts as reached, m: a
    // route goal where the route leaves the lane beside it (route_goal_gates). The policy is told it while the gate is
    // its current goal, and goal_radius_m's (or the reference's 10 m) otherwise. Within the trained [2, 12] and at most
    // the other goals' radius; from about the lanes' spacing on, 2.75 to 3.5 m, a gate is reached from the lane beside it
    // again. unset or empty: no gates.
    std::optional<double> gate_goal_radius_m;
    // COSIM_PERCEIVED_SIZE_MARGIN_M (ours, not in the reference): metres added on each side to the length and the
    // width of the ego's own box in its observation (eval_perceived_size_margin_m); unset or empty: the reference's
    // kCosimPerceivedSizeMarginM, 0.2. Training shows the true box. 0 on Town13 validation (user, 2026-12-11).
    double perceived_size_margin_m = kCosimPerceivedSizeMarginM;
    // COSIM_STANDSTILL_JERK_DEADBAND_MPS3 (ours, not in the reference): a standing ego's longitudinal jerk below this
    // many m/s^3 is zeroed (eval_standstill_jerk_deadband_mps3); unset or empty: the reference's
    // kCosimStandstillJerkDeadbandMps3, 1.5, a forward action below 0.375. Training has none. 0 on Town13 validation
    // (user, 2026-12-11), where the ego stood at InvadingTurn_1 asking to creep forward with 0.29 to 0.36 (job 15015).
    double standstill_jerk_deadband_mps3 = kCosimStandstillJerkDeadbandMps3;
    std::string town_bin_dir;                        // COSIM_TOWN_BIN_DIR (absolute)
    std::string telemetry_dir;                       // COSIM_TELEMETRY; empty: none
    std::string obs_html_dir;                        // COSIM_OBS_HTML; empty: no replay
    bool obs_html_render = true;                     // COSIM_OBS_HTML_RENDER: the page too, not only .replay.zlib
    int obs_html_max_steps = 12000;                  // COSIM_OBS_HTML_MAX_STEPS: the frames of one replay file
    // COSIM_OBS_HTML_MAX_PARTS (not in the reference): the replay files of obs_html_max_steps frames each that a
    // route may fill (cosim_obs_replay.hpp, parts). 1: the route's first obs_html_max_steps ticks, as the reference
    // keeps them; 0: no limit, the whole route.
    int obs_html_max_parts = 1;
    // COSIM_OBS_HTML_COMPACT (not in the reference): n above 0 makes a replay frame hold the ego's agent slot, those
    // of its n nearest partners at most and the traffic controls within 250 m of the route instead of all the
    // shadow env's (cosim_obs_replay.hpp, the compact capture), so that a Town13 tick is 71 KB no longer and a whole
    // route one file. Above the observation's partner slots, or the page's world lacks what the policy was shown.
    // 0: the reference's frames.
    int obs_html_compact = 0;
    std::string world_log_dir;                       // COSIM_WORLD_LOG; empty: none
};

// The settings from the process environment, with the reference's checks and messages. default_town_bin_dir: the
// folder COSIM_TOWN_BIN_DIR stands for when it is unset or empty (spc_cosim_server: maps/carla of this repository).
std::expected<CosimSettings, std::string> cosim_settings_from_environment(const std::string &default_town_bin_dir);

// shadow_ego.py ACTOR_STATE (CarlaActorState) plus box z, extent x y z, is walker, is two-wheeler, actor id.
using CarlaPartnerRow = std::array<double, 17>;

struct CosimEgoDescription {
    std::array<double, 3> extent{};  // half extents of the bounding box
    double box_z = 0.0;              // the box centre's height above the actor's origin
    std::string blueprint;           // the pedal gains' key
    CarlaActorState state{};
};

// ShadowEgo.init_route's dict, as the agents send it in their init message.
struct CosimRoute {
    std::string town;
    double tick_dt = 0.0;
    CosimEgoDescription ego;
    std::vector<std::array<double, 3>> sparse_plan;  // the leaderboard's target points (CARLA frame)
    std::vector<std::array<double, 3>> dense_plan;   // the dense 1 m route
    std::vector<CarlaDrivingWaypoint> driving_waypoints;
    std::vector<CarlaLightGeometry> lights;
    std::vector<CarlaStopSignGeometry> stop_signs;
    bool ground_truth = false;  // Leaderboard 1.0: the agent sends LeaderboardOneObservation each tick
};

// ShadowEgo.step's snapshot.
struct CosimSnapshot {
    CarlaActorState ego{};
    int ego_gear = 0;
    // The sine of the road's slope along the ego's heading, positive uphill ("ego_road_slope"; not in the reference):
    // sent on CARLA 1.0, whose pedal map takes the road's pull out (SquaredThrottleDrive) and refuses a tick without it
    std::optional<double> ego_road_slope_sin;
    std::vector<CarlaPartnerRow> partners;                         // nearest first
    std::vector<std::pair<int64_t, std::string>> light_states;     // [id, state name]
    std::vector<std::array<double, 3>> light_timers;               // [id, elapsed s, yellow time s]
    int64_t ego_light_id = -1;                                     // -1: none
};

struct CosimStepResult {
    std::array<float, 2> action{};
    std::array<double, 3> control{};  // steer, throttle, brake
    bool reverse = false;             // carla.VehicleControl.reverse (only ever true with CosimSettings::pedal_reverse)
    std::optional<InfractionFlags> pd_flags;  // the shadow env's infraction flags (only with telemetry)
};

class ShadowEgo {
  public:
    // model_path: the run's model file; the run's settings are read from its folder (config_full.yaml, else
    // config.yaml). policy: nullopt = the run's network on the CPU.
    static std::expected<std::unique_ptr<ShadowEgo>, std::string> create(const std::string &model_path,
                                                                         const std::string &route_tag,
                                                                         const CosimSettings &settings,
                                                                         std::optional<CosimPolicyFunction> policy = {});
    ~ShadowEgo();
    ShadowEgo(const ShadowEgo &) = delete;
    ShadowEgo &operator=(const ShadowEgo &) = delete;

    int partner_slots() const { return agent_slots_ - 1; }
    std::expected<void, std::string> init_route(const CosimRoute &route);
    std::expected<CosimStepResult, std::string> step(const CosimSnapshot &snapshot);
    // One telemetry row (COSIM_TELEMETRY): carla_flags nullopt -> all 0.
    void telemetry(const CosimStepResult &result, const std::optional<InfractionFlags> &carla_flags);
    // Flushes the route's outputs and releases the shadow env.
    std::expected<void, std::string> finish();

    // State for tests and log lines.
    const CarlaTransform &transform() const { return transform_; }
    const CarlaCalibration &calibration() const { return calibration_; }
    const std::vector<std::vector<int>> &light_map() const { return light_map_; }
    const CarlaLineOverrides &line_overrides() const { return line_overrides_; }
    const CarlaStopSignLines &stop_sign_lines() const { return stop_sign_lines_; }
    int traffic_element_count() const { return num_traffic_; }
    const RouteGoalWindow &goal_window() const { return *goal_window_; }
    const std::vector<std::pair<double, double>> &stop_line_centers() const { return stop_line_centers_; }
    std::span<const float> observation_row() const;
    double target_speed_mps() const { return target_speed_mps_; }
    double intent_accel_mps2() const { return intent_accel_mps2_; }
    double intent_steering_rad() const { return intent_steering_rad_; }
    bool held() const { return hold_.held; }
    double plant_speed_mps() const { return plant_speed_mps_; }  // CARLA's speed along the car's forward axis
    // the heading the shadow env was told for this tick's car (bin frame, rad): CARLA's yaw plus the slip, or the yaw
    // alone for a run with env.rear_axle_random_max_ratio
    double told_heading_rad() const { return told_heading_rad_; }
    // what CARLA's car did at this tick (bin frame): the policy sees it with env.obs_measured_motion
    double measured_yaw_rate_radps() const { return measured_yaw_rate_radps_; }
    double measured_accel_mps2() const { return measured_accel_mps2_; }
    const PedalMap &controller() const { return *controller_; }
    const std::vector<int32_t> &light_states() const { return last_light_states_; }
    const std::vector<float> &yellow_remaining_s() const { return last_yellow_remaining_s_; }
    const SimEnvConfig &env_config() const { return env_setup_.env; }
    // The world log's arrays and meta text as _write_world_log writes them (for tests; finish writes the file).
    std::vector<NpyArray> world_log_arrays() const;

  private:
    ShadowEgo() = default;
    std::expected<void, std::string> sync(const CosimSnapshot &snapshot);
    // writes the frames held as the route's part obs_replay_part_ (its replay file, and its page with obs_html_render)
    std::expected<void, std::string> write_obs_replay_part();
    // steps the shadow env with the action; the pedals and steer for it (pd_flags are step()'s to fill)
    std::expected<CosimStepResult, std::string> integrate(const std::array<float, 2> &action);
    void record_world_state();
    double ego_speed() const;  // the shadow ego's speed: obs[0] * obs_norm_speed_mps
    std::array<double, 8> plant_state(const CarlaBinState &state);
    void measure_motion(double yaw_rate_radps, bool reads_stopped);

    // settings and run
    std::string model_path_, route_tag_;
    CosimSettings settings_;
    TrainerConfig run_config_;
    CosimEnvSetup env_setup_;
    std::optional<CosimPolicy> network_;
    CosimPolicyFunction policy_;
    SimCosimConstants constants_{};
    int agent_slots_ = 0;

    // the shadow env (Drive) and its one agent row
    DriveWorker *worker_ = nullptr;
    std::vector<float> observations_, actions_, rewards_;
    std::vector<unsigned char> terminals_, truncations_, masks_;
    int row_float_count_ = 0;

    // the route
    std::string town_, town_bin_;  // the town and its map file (the world log's meta)
    double tick_dt_ = 0.0, dt_ = 0.0;
    std::array<double, 3> ego_extent_{};
    double ego_box_z_ = 0.0;
    CarlaTransform transform_;
    CarlaCalibration calibration_{};
    std::vector<std::array<double, 2>> dense_plan_xy_;  // CARLA frame
    std::vector<RouteGoal> route_goals_;
    std::unique_ptr<RouteGoalWindow> goal_window_;
    std::vector<float> goal_radii_m_;  // of each route goal; empty without CosimSettings::gate_goal_radius_m
    std::vector<std::pair<double, double>> stop_line_centers_;  // bin elements' line centres (moved lines updated)
    std::vector<std::vector<int>> light_map_;
    CarlaLineOverrides line_overrides_;
    CarlaStopSignLines stop_sign_lines_;
    int num_traffic_ = 0;
    std::vector<std::pair<int64_t, std::vector<int>>> light_bin_indices_by_id_;
    std::unique_ptr<YellowCountdown> yellow_countdown_;
    std::unique_ptr<PedalMap> controller_;
    double yellow_margin_s_ = 0.0;

    // per tick
    int64_t step_count_ = 0;
    bool initialized_ = false;
    double target_speed_mps_ = 0.0, ego_speed_carla_ = 0.0;
    double intent_accel_mps2_ = 0.0, intent_steering_rad_ = 0.0;
    double plant_speed_mps_ = 0.0;
    double told_heading_rad_ = 0.0;
    std::deque<double> recent_speeds_mps_;  // of the last ticks, for the measured acceleration
    double measured_yaw_rate_radps_ = 0.0, measured_accel_mps2_ = 0.0;
    int plant_gear_ = 0;
    double road_slope_sin_ = 0.0;
    PlantHold hold_;  // standing, held on the brake, the direction of the last motion (cosim_plant_hold.hpp)
    std::vector<std::pair<int64_t, double>> partner_stopped_s_;  // CARLA actor id -> seconds at standstill
    std::vector<int32_t> last_light_states_;
    std::vector<float> last_yellow_remaining_s_;
    struct LastPartners {
        std::vector<float> x, y, heading, vx, vy, length, width, is_walker;
    };
    std::optional<LastPartners> last_partners_;
    CosimPolicyStep last_policy_;

    // outputs
    std::FILE *telemetry_file_ = nullptr;
    struct WorldLog {
        std::vector<std::array<float, 7>> ego;
        std::vector<std::array<float, 8>> partners;
        std::vector<std::vector<int8_t>> lights;
        std::vector<std::vector<float>> light_yellow_s;
    } world_log_;
    std::optional<CosimObsReplay> obs_replay_;
    int obs_replay_part_ = 1;  // the part (1-based) that obs_replay_ holds the frames of
};

}  // namespace spc
