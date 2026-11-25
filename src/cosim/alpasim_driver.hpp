// The AlpaSim teacher as one rollout session's driver: the port of alpasim-training's TeacherDriver and ShadowScene
// (packages/distill/src/alpagym_distill/teacher/driver.py, shadow_scene.py), the policy the reference's AlpaSim
// evaluation drives with (eval/scripts/kesai/7_eval_alpasim.sh: alpagym_host.evaluate --model_kind teacher).
//
// One AlpaSim rollout replays one NuRec scene. Its shadow env is the replay env of the scene's converted bin: the
// logged ego is the one policy agent, every other logged agent a slot. Each AlpaSim tick the driver
//   1. converts the ego's rig pose and velocity and the actors' boxes into the bin frame (alpasim_bridge.hpp);
//   2. overwrites the whole world (ShadowScene.sync): every slot parked far away, the actors in slots assigned by
//      actor id on first sight (the nearest n - 1 when more arrive than there are slots; slots of departed actors are
//      reused in actor-id order), pedestrian and two-wheeler boxes padded, seconds at standstill counted, the ego's
//      steering and acceleration state carried over; then the goal window (time goals along the logged drive with
//      gt_time:<s>, route goals ahead with gt) and the observation;
//   3. runs the policy (its mean action on the continuous jerk env, as CARLA's and nuPlan's co-sims), steps the env
//      once (the jerk integrator) and reads the ego's integrated steering angle and longitudinal acceleration back
//      from its observation: AlpaSim's DirectControl, the steering rescaled to AlpaSim's wheelbase.
// With an observation replay directory, every tick is captured and close() writes <scene id>.replay.zlib and .html
// with the logged ego as the ghost (cosim_obs_replay.hpp).
//
// Not ported: the BEV stream of the reference's render_video (TeacherBEV) and teacher_handover's replay of a logged
// student rollout (model_kind teacher_handover).
#pragma once
#include "config/trainer_config.hpp"
#include "cosim/alpasim_bridge.hpp"
#include "cosim/cosim_env.hpp"
#include "cosim/cosim_goals.hpp"
#include "cosim/cosim_obs_replay.hpp"
#include "cosim/cosim_policy.hpp"
#include "cosim/cosim_town.hpp"
#include "env/drive_worker.hpp"

#include <array>
#include <cstdint>
#include <expected>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace spc {

// One scene of the bins' scene_manifest.jsonl (alpagym_teacher_maps bin_io.load_manifest): what the driver reads.
struct AlpasimSceneRow {
    std::string scene_id;                    // alpasim_scene_id ("clipgt-<uuid>")
    std::string bin_path;                    // the bin's file name in the bins folder
    std::optional<int64_t> rig_t0_us;        // the bin's first step on AlpaSim's clock (the replay ghost's timing)
    double dt = 0.0;                         // the bin's step (s)
    std::array<double, 3> centroid{};        // the bin's recentring centroid
    std::array<double, 3> ego_dims{};        // the ego box: length, width, height
    std::array<double, 3> rig_to_aabb{};     // the rig origin -> ego box centre translation (rig frame)
};
// The manifest's scene rows by bin file name (its first line, the header, is skipped).
std::expected<std::map<std::string, AlpasimSceneRow>, std::string> alpasim_manifest_read(const std::string &bins_dir);
// bin_io.resolve_scene_bins for one scene id (with or without "clipgt-"): the one nurec__<uuid>__*.bin of bins_dir.
std::expected<std::string, std::string> alpasim_scene_bin(const std::string &bins_dir, std::string_view scene_id);

// The teacher's goal mode: "gt" (the bin's gt_map goals, then route goals ahead), "gt_time:<s>" (a goal every <s>
// seconds of the logged drive, then along the route) or "route" (the simulator's rolling route goals).
struct AlpasimGoalMode {
    bool route = false;
    std::optional<double> time_spacing_s;
};
std::expected<AlpasimGoalMode, std::string> alpasim_goal_mode_parse(std::string_view text);

struct AlpasimDriverSettings {
    AlpasimGoalMode goal_mode;
    std::optional<double> goal_radius;    // meters; nullopt: the mode's 6
    int init_step = 0;                    // AlpaSim's force_gt_duration_us / control_timestep_us
    double vru_size_pad_m = 0.0;          // added to pedestrian and two-wheeler boxes' length and width
    double partner_split_length_m = 0.0;  // obs_partner_split_length_m; 0: one box per actor
    std::string obs_replay_dir;           // empty: no observation replay
    int obs_replay_max_steps = 800;       // ObsReplayCapture's default
};

// What one drive request gives the driver (alpagym_runtime PolicyInput: time_now_us, the last ego pose and dynamic
// state, the actors).
struct AlpasimTick {
    int64_t time_now_us = 0;
    AlpasimEgoObservation ego;
    std::vector<AlpasimActorObservation> actors;
};
// AlpaSim's DirectControl.
struct AlpasimCommand {
    double steering_rad = 0.0;  // front-wheel steering angle
    double accel_mps2 = 0.0;    // longitudinal acceleration
};

// ShadowScene's FAR_AWAY: where slots without a live actor are parked, outside every observation range.
inline constexpr float kAlpasimFarAway = 1.0e6f;
// TeacherDriver's scenario_length: never truncate, sessions end from AlpaSim's side.
inline constexpr int kAlpasimScenarioLength = 20000;
// ShadowScene's control_dt (TeacherDriver keeps the default).
inline constexpr double kAlpasimControlDt = 0.1;

// What one tick wrote into the shadow env, as the CRC32s tools/export_alpasim_goldens.py records ("-": no such write):
// the agent states (indices, x, y, z, heading, vx, vy, yaw rate, acceleration, seconds stopped, steering), the actors'
// sizes (indices, length, width) and a pushed goal window ("<agent>:<count>:<CRC of gx, gy, gz, dir x, dir y>").
struct AlpasimWriteLog {
    std::string states = "-", sizes = "-", goals = "-";
};

class AlpasimDriver {
  public:
    // run: the run's settings (config_full.yaml, else config.yaml); bin_path: the scene's bin; policy: the run's
    // network (cosim_policy_function) or a test's recording. Errors as the reference raises them.
    static std::expected<std::unique_ptr<AlpasimDriver>, std::string> create(const TrainerConfig &run,
                                                                           const std::string &bin_path,
                                                                           const AlpasimSceneRow &row,
                                                                           const AlpasimDriverSettings &settings,
                                                                           CosimPolicyFunction policy);
    ~AlpasimDriver();
    AlpasimDriver(const AlpasimDriver &) = delete;
    AlpasimDriver &operator=(const AlpasimDriver &) = delete;

    std::expected<AlpasimCommand, std::string> step(const AlpasimTick &tick);
    // TeacherDriver.close: writes the replay (when on) and releases the shadow env; returns the replay's path or "".
    std::expected<std::string, std::string> close();

    // State for tests and log lines.
    std::span<const float> observation_row() const;
    const RouteGoalWindow *goal_window() const { return goal_window_.get(); }
    const std::map<std::string, int, std::less<>> &slots() const { return slots_; }
    int slot_count() const { return slot_count_; }
    const SimEnvConfig &env_config() const { return env_setup_.env; }
    int num_goals() const { return env_setup_.env.num_goals; }
    SimVecEnv *vec_env() const;
    // Tests: log each tick's writes (off by default: it costs a few CRC32s per tick).
    void log_writes(bool on) { log_writes_ = on; }
    const AlpasimWriteLog &last_writes() const { return last_writes_; }

  private:
    AlpasimDriver() = default;
    std::expected<void, std::string> sync(const AlpasimEgoState &ego, std::vector<AlpasimActorState> actors);
    std::expected<void, std::string> advance(const std::array<float, 2> &action);

    // the scene and the settings
    AlpasimSceneRow row_;
    AlpasimDriverSettings settings_;
    double goal_radius_ = 6.0;
    TownMap bin_;
    AlpasimRoute route_;
    bool gt_goals_ = false;  // goal_mode gt or gt_time: the route polyline is kept
    std::optional<AlpasimRigConverter> converter_;
    CosimPolicyFunction policy_;
    SimCosimConstants constants_{};
    double ego_length_ = 0.0, ego_width_ = 0.0, ego_wheelbase_ = 0.0;
    // the shadow env (Drive) and its one agent row
    CosimEnvSetup env_setup_;
    DriveWorker *worker_ = nullptr;
    std::vector<float> observations_, actions_, rewards_;
    std::vector<unsigned char> terminals_, truncations_, masks_;
    int row_float_count_ = 0;
    int slot_count_ = 0;  // the bin's agents: the ego and slot_count_ - 1 actor slots
    std::map<std::string, int, std::less<>> slots_;          // actor id -> slot, kept until reused
    std::map<std::string, double, std::less<>> stopped_s_;  // "EGO" and actor ids -> seconds at standstill
    std::unique_ptr<RouteGoalWindow> goal_window_;
    // TeacherDriver's per-session state
    std::optional<int64_t> previous_time_now_us_;
    double accel_long_state_ = 0.0, accel_lat_state_ = 0.0, steering_state_ = 0.0;
    std::optional<CosimObsReplay> obs_replay_;
    std::vector<int64_t> capture_times_us_;
    bool closed_ = false;
    bool log_writes_ = false;
    AlpasimWriteLog last_writes_;
};

}  // namespace spc
