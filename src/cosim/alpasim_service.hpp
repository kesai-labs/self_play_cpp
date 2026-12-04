// AlpaSim's egodriver service without gRPC: the port of alpasim-training's EgodriverGrpcServicer
// (packages/runtime/src/alpagym_runtime/alpasim/driver_server.py, tick_buffer.py and proto_conversion.py
// policy_input_from_tick_buffer) around one AlpasimDriver per rollout session. alpasim_grpc.hpp turns AlpaSim's
// protobuf messages into these calls.
//
// AlpaSim calls, per session: start_session; every step the camera images, the ego motion, the route and the recorded
// ground truth (concurrently, in any order), then drive (skipped during the force-GT steps); after the last drive
// images may still arrive; then close_session. Steps of one session never overlap; sessions run concurrently. A
// failed rollout is retried with the same session id, so start_session replaces a session of that id (the old driver
// is dropped without writing its replay, as the reference's overwritten policy is never closed).
//
// drive consumes the step's buffer first (a failing drive still uses up its step), needs ego motion and a route since
// the last drive (the route stays from step to step), and gives the driver the latest pose (by timestamp, stable),
// the last dynamic state to arrive, every pose of the step in time order and the latest route (its timestamp and
// waypoints: the driver's goal mode alpasim_route drives to them). The session's record counts the driver's outputs
// and the executed poses (those newer than the last recorded one): evaluation.yaml's num_steps and
// num_executed_poses.
#pragma once
#include "config/trainer_config.hpp"
#include "cosim/alpasim_driver.hpp"
#include "cosim/cosim_policy.hpp"

#include <array>
#include <cstdint>
#include <expected>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace spc {

// The dynamic state that comes with each ego pose of a RolloutEgoTrajectory (AlpasimPose, alpasim_bridge.hpp), in
// the rig frame.
struct AlpasimDynamicState {
    std::array<double, 3> linear_velocity{};
    std::array<double, 3> angular_velocity{};
};
// A RouteRequest's route: AlpaSim's waypoints ahead of the ego (x, y in the rig frame, NaN padded) and their time.
struct AlpasimRouteMessage {
    int64_t timestamp_us = 0;
    std::vector<std::array<double, 2>> waypoints_xy;
};

// What the evaluation keeps of a closed session (SessionRecord).
struct AlpasimSessionRecord {
    int64_t num_steps = 0;           // the driver's outputs
    int64_t num_executed_poses = 0;  // the poses of the executed ego trajectory
};

struct AlpasimServiceSettings {
    std::string bins_dir;            // the scenes' bins and scene_manifest.jsonl
    AlpasimDriverSettings driver;    // every session's (the observation replay goes to driver.obs_replay_dir)
};

class AlpasimService {
  public:
    // run: the run's settings; manifest: the bins' scene rows (alpasim_manifest_read); policy: every session's policy
    // (it must allow concurrent calls: the run's network on the CPU does).
    AlpasimService(TrainerConfig run, std::map<std::string, AlpasimSceneRow> manifest, AlpasimServiceSettings settings,
                   CosimPolicyFunction policy);
    ~AlpasimService();

    // The submitter names each session's scene before it asks AlpaSim to run it (the reference's session_scene).
    void assign_scene(const std::string &session_uuid, const std::string &scene_id);

    std::expected<void, std::string> start_session(const std::string &session_uuid);
    std::expected<void, std::string> submit_image(const std::string &session_uuid);
    std::expected<void, std::string> submit_egomotion(const std::string &session_uuid, std::span<const AlpasimPose> poses,
                                                      std::span<const AlpasimDynamicState> states);
    std::expected<void, std::string> submit_route(const std::string &session_uuid, AlpasimRouteMessage route);
    std::expected<void, std::string> submit_ground_truth(const std::string &session_uuid);
    std::expected<AlpasimCommand, std::string> drive(const std::string &session_uuid, int64_t time_now_us,
                                                     std::vector<AlpasimActorObservation> actors);
    // Freezes the session's record, then closes its driver (which writes the replay).
    std::expected<void, std::string> close_session(const std::string &session_uuid);
    // The record of a closed session, once (pop_session_record); nullopt when there is none.
    std::optional<AlpasimSessionRecord> pop_record(const std::string &session_uuid);
    // Drops any state of a session, active or closed (the rollout worker's retry clean-up; idempotent).
    void discard_session(const std::string &session_uuid);

    size_t active_sessions() const;

  private:
    struct Session;
    std::expected<std::shared_ptr<Session>, std::string> find(const std::string &session_uuid) const;

    TrainerConfig run_;
    std::map<std::string, AlpasimSceneRow> manifest_;
    AlpasimServiceSettings settings_;
    CosimPolicyFunction policy_;
    mutable std::mutex mutex_;  // sessions_, records_, session_scene_
    std::map<std::string, std::shared_ptr<Session>> sessions_;
    std::map<std::string, AlpasimSessionRecord> records_;
    std::map<std::string, std::string> session_scene_;
};

}  // namespace spc
