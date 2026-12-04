#include "cosim/alpasim_service.hpp"

#include <algorithm>
#include <filesystem>
#include <format>
#include <utility>

namespace spc {

namespace fs = std::filesystem;

// One session (driver_server.py _Session): its step buffer under tick_mutex, its driver under driver_mutex.
struct AlpasimService::Session {
    std::mutex tick_mutex;
    int64_t step_index = 0;
    // TickBuffer: the ego motion since the last drive (nullopt: none submitted), the latest route (kept across steps)
    std::optional<std::vector<AlpasimPose>> ego_trajectory;
    std::vector<AlpasimDynamicState> dynamic_states;
    int64_t images = 0;
    std::optional<AlpasimRouteMessage> route;

    std::mutex driver_mutex;
    std::unique_ptr<AlpasimDriver> driver;
    bool closed = false;
    // the record
    int64_t outputs = 0;
    int64_t executed_poses = 0;
    std::optional<int64_t> last_executed_us;
};

AlpasimService::AlpasimService(TrainerConfig run, std::map<std::string, AlpasimSceneRow> manifest,
                               AlpasimServiceSettings settings, CosimPolicyFunction policy)
    : run_(std::move(run)), manifest_(std::move(manifest)), settings_(std::move(settings)), policy_(std::move(policy)) {}

AlpasimService::~AlpasimService() = default;

void AlpasimService::assign_scene(const std::string &session_uuid, const std::string &scene_id) {
    const std::lock_guard lock(mutex_);
    session_scene_[session_uuid] = scene_id;
}

std::expected<std::shared_ptr<AlpasimService::Session>, std::string> AlpasimService::find(
    const std::string &session_uuid) const {
    const std::lock_guard lock(mutex_);
    const auto found = sessions_.find(session_uuid);
    if (found == sessions_.end()) return std::unexpected(std::format("unknown session '{}'", session_uuid));
    return found->second;
}

std::expected<void, std::string> AlpasimService::start_session(const std::string &session_uuid) {
    std::string scene_id;
    {
        const std::lock_guard lock(mutex_);
        const auto scene = session_scene_.find(session_uuid);
        if (scene == session_scene_.end()) return std::unexpected(std::format("no scene for session '{}'", session_uuid));
        scene_id = scene->second;
    }
    // the policy factory: one driver over the session scene's converted bin
    auto bin_path = alpasim_scene_bin(settings_.bins_dir, scene_id);
    if (!bin_path) return std::unexpected(bin_path.error());
    const std::string bin_name = fs::path(*bin_path).filename().string();
    const auto row = manifest_.find(bin_name);
    if (row == manifest_.end()) return std::unexpected(std::format("'{}' is not in the bins' scene_manifest.jsonl", bin_name));
    auto driver = AlpasimDriver::create(run_, *bin_path, row->second, settings_.driver, policy_);
    if (!driver) return std::unexpected(std::format("{}: {}", scene_id, driver.error()));
    auto session = std::make_shared<Session>();
    session->driver = std::move(*driver);
    const std::lock_guard lock(mutex_);
    sessions_[session_uuid] = std::move(session);  // a retry's start replaces the session silently
    return {};
}

std::expected<void, std::string> AlpasimService::submit_image(const std::string &session_uuid) {
    auto session = find(session_uuid);
    if (!session) return std::unexpected(session.error());
    const std::lock_guard lock((*session)->tick_mutex);
    ++(*session)->images;  // the teacher never looks at the cameras
    return {};
}

std::expected<void, std::string> AlpasimService::submit_egomotion(const std::string &session_uuid,
                                                                  std::span<const AlpasimPose> poses,
                                                                  std::span<const AlpasimDynamicState> states) {
    auto session = find(session_uuid);
    if (!session) return std::unexpected(session.error());
    const std::lock_guard lock((*session)->tick_mutex);
    if (poses.size() != states.size()) {
        return std::unexpected(std::format("Egomotion poses and dynamic states must have equal lengths, got {} and {}",
                                           poses.size(), states.size()));
    }
    if (!(*session)->ego_trajectory) (*session)->ego_trajectory.emplace();
    (*session)->ego_trajectory->insert((*session)->ego_trajectory->end(), poses.begin(), poses.end());
    (*session)->dynamic_states.insert((*session)->dynamic_states.end(), states.begin(), states.end());
    return {};
}

std::expected<void, std::string> AlpasimService::submit_route(const std::string &session_uuid,
                                                              AlpasimRouteMessage route) {
    auto session = find(session_uuid);
    if (!session) return std::unexpected(session.error());
    const std::lock_guard lock((*session)->tick_mutex);
    (*session)->route = std::move(route);  // the session's latest route
    return {};
}

std::expected<void, std::string> AlpasimService::submit_ground_truth(const std::string &session_uuid) {
    auto session = find(session_uuid);
    if (!session) return std::unexpected(session.error());
    return {};  // session-level evaluation data, never part of the driver's input
}

std::expected<AlpasimCommand, std::string> AlpasimService::drive(const std::string &session_uuid, int64_t time_now_us,
                                                                 std::vector<AlpasimActorObservation> actors) {
    auto found = find(session_uuid);
    if (!found) return std::unexpected(found.error());
    Session &session = **found;
    // consume_tick: the step's buffer, and a fresh one that keeps the route
    int64_t step_index = 0;
    std::optional<std::vector<AlpasimPose>> trajectory;
    std::vector<AlpasimDynamicState> states;
    std::optional<AlpasimRouteMessage> route;
    {
        const std::lock_guard lock(session.tick_mutex);
        step_index = session.step_index++;
        trajectory = std::move(session.ego_trajectory);
        session.ego_trajectory.reset();
        states = std::move(session.dynamic_states);
        session.dynamic_states.clear();
        session.images = 0;
        route = session.route;
    }
    if (!trajectory) {
        return std::unexpected(std::format("AlpaSim drive tick at step {} (time_now_us={}) has no ego trajectory; "
                                           "submit_egomotion_observation must precede drive().",
                                           step_index, time_now_us));
    }
    if (!route) {
        return std::unexpected(std::format("AlpaSim drive tick at step {} (time_now_us={}) has no route; submit_route "
                                           "must precede drive().",
                                           step_index, time_now_us));
    }
    std::stable_sort(trajectory->begin(), trajectory->end(),
                     [](const AlpasimPose &a, const AlpasimPose &b) { return a.timestamp_us < b.timestamp_us; });
    const std::lock_guard lock(session.driver_mutex);
    if (session.closed) return std::unexpected(std::format("drive() for closed session {}", session_uuid));
    if (trajectory->empty() || states.empty()) return std::unexpected("drive tick carries no ego pose or dynamic state");
    AlpasimTick tick;
    tick.time_now_us = time_now_us;
    tick.ego.position = trajectory->back().position;
    tick.ego.quaternion_wxyz = trajectory->back().quaternion_wxyz;
    tick.ego.velocity_xy_rig = {states.back().linear_velocity[0], states.back().linear_velocity[1]};
    tick.ego.yaw_rate = states.back().angular_velocity[2];
    tick.actors = std::move(actors);
    tick.poses = *trajectory;
    tick.route_timestamp_us = route->timestamp_us;
    tick.route_xy = std::move(route->waypoints_xy);
    auto command = session.driver->step(tick);
    if (!command) return std::unexpected(command.error());
    // record_step: the output and the poses newer than the last recorded one
    ++session.outputs;
    const std::optional<int64_t> last = session.last_executed_us;
    for (const AlpasimPose &pose : *trajectory) {
        if (last && pose.timestamp_us <= *last) continue;
        ++session.executed_poses;
        session.last_executed_us = pose.timestamp_us;
    }
    return *command;
}

std::expected<void, std::string> AlpasimService::close_session(const std::string &session_uuid) {
    std::shared_ptr<Session> session;
    {
        const std::lock_guard lock(mutex_);
        const auto found = sessions_.find(session_uuid);
        if (found == sessions_.end()) return std::unexpected(std::format("unknown session '{}'", session_uuid));
        session = found->second;
        sessions_.erase(found);
    }
    // the record is frozen once no drive() runs (AlpaSim closes after the last drive returned), then the driver closes
    const std::lock_guard lock(session->driver_mutex);
    {
        const std::lock_guard records_lock(mutex_);
        records_[session_uuid] = AlpasimSessionRecord{.num_steps = session->outputs,
                                                      .num_executed_poses = session->executed_poses};
    }
    session->closed = true;
    auto closed = session->driver->close();
    if (!closed) return std::unexpected(std::format("closing session {}: {}", session_uuid, closed.error()));
    return {};
}

std::optional<AlpasimSessionRecord> AlpasimService::pop_record(const std::string &session_uuid) {
    const std::lock_guard lock(mutex_);
    const auto found = records_.find(session_uuid);
    if (found == records_.end()) return std::nullopt;
    AlpasimSessionRecord record = found->second;
    records_.erase(found);
    return record;
}

void AlpasimService::discard_session(const std::string &session_uuid) {
    std::shared_ptr<Session> session;
    {
        const std::lock_guard lock(mutex_);
        const auto found = sessions_.find(session_uuid);
        if (found != sessions_.end()) {
            session = found->second;
            sessions_.erase(found);
        }
        records_.erase(session_uuid);
    }
    if (session) {
        const std::lock_guard lock(session->driver_mutex);
        session->closed = true;
        (void)session->driver->close();
    }
}

size_t AlpasimService::active_sessions() const {
    const std::lock_guard lock(mutex_);
    return sessions_.size();
}

}  // namespace spc
