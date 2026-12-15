// AlpaSim's egodriver service without gRPC (src/cosim/alpasim_service.hpp): sessions as alpasim-training's
// EgodriverGrpcServicer keeps them. A recorded rollout's messages (the teacher of alpasim-training 2469b83,
// tests/golden/alpasim_route/), as AlpaSim's runtime sent them, through the service's calls give that teacher's commands
// bit for bit (the driver gets every pose since the drive before and the route with its time); the record counts the
// outputs and the executed poses; images may still come after the last drive. The latest pose is found by its time and
// the dynamic state is the last to arrive. A drive needs ego motion and a route since the last drive and uses up its
// step even when it fails; the route stays from step to step; a retried session replaces the old one; closed and
// discarded sessions are gone. A route of another time than the drive and a first drive without the ego's motion are
// refused as that teacher refuses them.
// A session that ends before its first drive writes no replay and harms nothing. Sessions that run at once, each on a
// thread of its own as gRPC's server runs them, give the commands they give alone.
#include "cosim/alpasim_service.hpp"
#include "cosim/cosim_obs_replay.hpp"
#include "tests/cosim/alpasim_golden.hpp"
#include "tests/harness/test_harness.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <filesystem>
#include <format>
#include <expected>
#include <latch>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <vector>

#ifndef SPC_TEST_OUTPUT_DIR
#error "SPC_TEST_OUTPUT_DIR must name a scratch folder for this test"
#endif

namespace {

using namespace alpasim_golden;

const std::string kOutput = SPC_TEST_OUTPUT_DIR;

spc::AlpasimServiceSettings route_service_settings(const std::string &replay_dir) {
    spc::AlpasimServiceSettings settings;
    settings.bins_dir = kGoldenRoute;
    settings.driver = route_driver_settings(replay_dir);
    return settings;
}

// One message of a recorded rollout into the service; a drive's command comes back.
std::optional<std::expected<spc::AlpasimCommand, std::string>> send(spc::AlpasimService &service, const std::string &session,
                                                                    const TraceMessage &message) {
    if (message.kind == "image") {
        for (int64_t k = 0; k < message.images; ++k) REQUIRE(service.submit_image(session).has_value());
    } else if (message.kind == "ego") {
        REQUIRE(service.submit_egomotion(session, message.poses, message.states).has_value());
    } else if (message.kind == "route") {
        REQUIRE(service.submit_route(session, message.route).has_value());
    } else if (message.kind == "gt") {
        REQUIRE(service.submit_ground_truth(session).has_value());
    } else if (message.kind == "drive") {
        return service.drive(session, message.time_now_us, message.actors);
    }
    return std::nullopt;  // the session line and the logged driver's answer
}

}  // namespace

TEST_CASE(the_service_refuses_and_tolerates_what_the_reference_servicer_does) {
    const auto scenes = golden_scenes(kGoldenRoute);
    REQUIRE(!scenes.empty());
    auto manifest = spc::alpasim_manifest_read(kGoldenRoute);
    REQUIRE(manifest.has_value());
    auto policy = [](std::span<const float>, bool) { return spc::CosimPolicyStep{}; };
    spc::AlpasimService service(golden_run(), *manifest, route_service_settings(""), policy);
    const std::string session = "fedcba9876543210fedcba9876543210";
    auto refused = service.start_session(session);
    REQUIRE(!refused.has_value());
    CHECK(refused.error().find("no scene for session") != std::string::npos);
    CHECK(!service.drive(session, 0, {}).has_value());  // unknown session
    service.assign_scene(session, scenes.front().first);
    REQUIRE(service.start_session(session).has_value());

    // the recorded rollout's first step: its ego motion messages and its route, then its drive
    std::vector<const TraceMessage *> motions;
    const TraceMessage *route = nullptr, *drive = nullptr;
    const std::vector<TraceMessage> trace = load_trace(scenes.front().first);
    for (const TraceMessage &message : trace) {
        if (message.kind == "ego") motions.push_back(&message);
        if (message.kind == "route") route = &message;
        if (message.kind == "drive") {
            drive = &message;
            break;
        }
    }
    REQUIRE(!motions.empty() && route != nullptr && drive != nullptr);
    auto submit_motion = [&] {
        for (const TraceMessage *motion : motions) {
            REQUIRE(service.submit_egomotion(session, motion->poses, motion->states).has_value());
        }
    };
    // drive before any ego motion: an error, and the step is used up
    auto failed = service.drive(session, drive->time_now_us, {});
    REQUIRE(!failed.has_value());
    CHECK(failed.error().find("step 0") != std::string::npos);
    CHECK(failed.error().find("has no ego trajectory") != std::string::npos);
    submit_motion();
    failed = service.drive(session, drive->time_now_us, {});  // no route yet
    REQUIRE(!failed.has_value());
    CHECK(failed.error().find("step 1") != std::string::npos);
    CHECK(failed.error().find("has no route") != std::string::npos);
    auto mismatched = service.submit_egomotion(session, motions.front()->poses, {});
    REQUIRE(!mismatched.has_value());
    CHECK(mismatched.error().find(std::format("equal lengths, got {} and 0", motions.front()->poses.size())) != std::string::npos);
    // an empty ego motion is a trajectory without poses: the driver refuses it
    REQUIRE(service.submit_egomotion(session, {}, {}).has_value());
    REQUIRE(service.submit_route(session, route->route).has_value());
    failed = service.drive(session, drive->time_now_us, {});
    REQUIRE(!failed.has_value());
    CHECK(failed.error().find("no ego pose or dynamic state") != std::string::npos);
    submit_motion();
    const auto driven = service.drive(session, drive->time_now_us, drive->actors);  // the route stays from the step before
    if (!driven) test::note(driven.error());
    REQUIRE(driven.has_value());

    // a retry starts the same session again: a fresh driver replaces the old one
    REQUIRE(service.start_session(session).has_value());
    CHECK_EQ(service.active_sessions(), size_t{1});
    submit_motion();
    REQUIRE(!service.drive(session, drive->time_now_us, drive->actors).has_value());  // the new session has no route yet
    // discard: idempotent, before or after a close
    service.discard_session(session);
    service.discard_session(session);
    CHECK_EQ(service.active_sessions(), size_t{0});
    CHECK(!service.close_session(session).has_value());
    CHECK(!service.pop_record(session).has_value());
}

// The driver gets the latest pose by its time and the dynamic state that arrived last: a rollout whose ego motion
// messages list their poses newest first, the dynamic states as they were, gives the commands of the rollout as recorded.
TEST_CASE(the_latest_pose_by_time_and_the_last_dynamic_state_reach_the_driver) {
    const auto scenes = golden_scenes(kGoldenRoute);
    REQUIRE(!scenes.empty());
    const std::string &scene_id = scenes.front().first;
    auto manifest = spc::alpasim_manifest_read(kGoldenRoute);
    REQUIRE(manifest.has_value());
    // the action is a hash of the whole observation row: one wrong float in it changes the commands
    auto policy = [](std::span<const float> row, bool) {
        const uint32_t crc = golden::crc32_zlib(row.data(), row.size_bytes());
        spc::CosimPolicyStep step;
        step.action = {static_cast<float>(crc & 0xffff) / 65535.0f - 0.5f, static_cast<float>(crc >> 16) / 65535.0f - 0.5f};
        step.action_index = static_cast<int>(crc % 12);
        return step;
    };
    spc::AlpasimService service(golden_run(), *manifest, route_service_settings(""), policy);
    using Commands = std::vector<std::array<uint64_t, 2>>;
    auto drive = [&](const std::string &session, bool newest_first, spc::AlpasimSessionRecord &record) {
        Commands commands;
        service.assign_scene(session, scene_id);
        REQUIRE(service.start_session(session).has_value());
        size_t reordered = 0;
        for (TraceMessage message : load_trace(scene_id)) {
            if (newest_first && message.poses.size() > 1) {
                std::ranges::reverse(message.poses);
                ++reordered;
            }
            const auto command = send(service, session, message);
            if (!command) continue;
            if (!*command) test::note(command->error());
            REQUIRE(command->has_value());
            commands.push_back({std::bit_cast<uint64_t>((*command)->steering_rad), std::bit_cast<uint64_t>((*command)->accel_mps2)});
        }
        CHECK(!newest_first || reordered > 0);  // the first step brings poses from before the handover
        REQUIRE(service.submit_image(session).has_value());  // images may come after the last drive
        REQUIRE(service.close_session(session).has_value());
        const auto popped = service.pop_record(session);
        REQUIRE(popped.has_value());
        CHECK(!service.pop_record(session).has_value());  // a record is taken once
        record = *popped;
        return commands;
    };
    spc::AlpasimSessionRecord in_order, newest_first;
    const Commands recorded = drive("11111111111111111111111111111111", false, in_order);
    const Commands reordered = drive("22222222222222222222222222222222", true, newest_first);
    CHECK(recorded.size() > 170);
    CHECK(reordered == recorded);
    CHECK_EQ(newest_first.num_steps, in_order.num_steps);
    CHECK_EQ(newest_first.num_executed_poses, in_order.num_executed_poses);
}

TEST_CASE(a_recorded_rollout_through_the_service_gives_the_route_teachers_commands) {
    const auto scenes = golden_scenes(kGoldenRoute);
    REQUIRE(!scenes.empty());
    const auto &[scene_id, bin_name] = scenes.front();
    const Expected expected = load_expected(scene_id, kGoldenRoute);
    auto manifest = spc::alpasim_manifest_read(kGoldenRoute);
    REQUIRE(manifest.has_value());
    const std::string replay_dir = kOutput + "/route";
    std::filesystem::remove_all(replay_dir);
    std::filesystem::create_directories(replay_dir);
    auto recorded = std::make_shared<RecordedPolicy>();
    recorded->expected = &expected;
    recorded->obs_token = kRouteObsToken;
    spc::AlpasimService service(golden_run(), *manifest, route_service_settings(replay_dir),
                                [recorded](std::span<const float> row, bool details) { return (*recorded)(row, details); });
    const std::string session = "00112233445566778899aabbccddeeff";
    service.assign_scene(session, scene_id);
    REQUIRE(service.start_session(session).has_value());
    size_t drives = 0;
    int mismatches = 0;
    std::set<int64_t> pose_times;
    for (const TraceMessage &message : load_trace(scene_id)) {
        for (const spc::AlpasimPose &pose : message.poses) pose_times.insert(pose.timestamp_us);
        const auto command = send(service, session, message);
        if (!command) continue;
        if (!*command) test::note(std::format("drive {}: {}", drives, command->error()));
        REQUIRE(command->has_value());
        REQUIRE(drives < expected.ticks.size());
        const auto &line = expected.ticks[drives++];
        mismatches += std::bit_cast<uint64_t>((*command)->steering_rad) != std::bit_cast<uint64_t>(hex_double(line[kSteeringToken])) ||
                      std::bit_cast<uint64_t>((*command)->accel_mps2) != std::bit_cast<uint64_t>(hex_double(line[kAccelToken]));
    }
    CHECK_EQ(drives, expected.ticks.size());
    CHECK(drives > 170);  // a whole rollout
    CHECK_EQ(mismatches, 0);
    CHECK_EQ(recorded->row_mismatches, 0);  // every observation row is the one the reference's policy saw
    REQUIRE(service.close_session(session).has_value());
    auto record = service.pop_record(session);
    REQUIRE(record.has_value());
    CHECK_EQ(record->num_steps, static_cast<int64_t>(drives));
    CHECK_EQ(record->num_executed_poses, static_cast<int64_t>(pose_times.size()));  // also those before the first drive
    CHECK(pose_times.size() > drives + 15);
    CHECK(std::filesystem::is_regular_file(replay_dir + "/" + scene_id + ".replay.zlib"));
}

TEST_CASE(the_service_refuses_what_the_route_teacher_refuses) {
    const auto scenes = golden_scenes(kGoldenRoute);
    REQUIRE(!scenes.empty());
    const std::string &scene_id = scenes.front().first;
    auto manifest = spc::alpasim_manifest_read(kGoldenRoute);
    REQUIRE(manifest.has_value());
    auto policy = [](std::span<const float>, bool) { return spc::CosimPolicyStep{}; };
    spc::AlpasimService service(golden_run(), *manifest, route_service_settings(""), policy);
    const std::vector<TraceMessage> trace = load_trace(scene_id);

    // the messages up to the second drive, without the second step's route: the session's route is the first step's
    const std::string stale = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    service.assign_scene(stale, scene_id);
    REQUIRE(service.start_session(stale).has_value());
    int drives = 0;
    int64_t first_route_us = 0;
    for (const TraceMessage &message : trace) {
        if (message.kind == "route") {
            if (drives == 1) continue;  // the runtime's route of the second step never arrives
            first_route_us = message.route.timestamp_us;
        }
        const auto command = send(service, stale, message);
        if (!command) continue;
        if (++drives == 1) {
            REQUIRE(command->has_value());
            continue;
        }
        REQUIRE(!command->has_value());
        CHECK_EQ(command->error(), std::format("route timestamp does not match the drive timestep: {} != {}",
                                               first_route_us, message.time_now_us));
        break;
    }
    CHECK_EQ(drives, 2);

    // a first drive after one ego motion message with one pose: no motion to continue from
    const std::string cold = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
    service.assign_scene(cold, scene_id);
    REQUIRE(service.start_session(cold).has_value());
    const TraceMessage *last_ego = nullptr, *last_route = nullptr;
    for (const TraceMessage &message : trace) {
        if (message.kind == "ego") last_ego = &message;
        if (message.kind == "route") last_route = &message;
        if (message.kind != "drive") continue;
        REQUIRE(last_ego != nullptr && last_route != nullptr && last_ego->poses.size() == 1);
        REQUIRE(send(service, cold, *last_ego) == std::nullopt);
        REQUIRE(send(service, cold, *last_route) == std::nullopt);
        const auto command = send(service, cold, message);
        REQUIRE(command.has_value());
        REQUIRE(!command->has_value());
        CHECK_EQ(command->error(), std::string("need at least 3 poses in the last 0.5 s, got 1"));
        break;
    }
}

TEST_CASE(a_session_that_ends_before_its_first_drive_writes_no_replay) {
    // AlpaSim closes the session of a rollout that fails before its first drive and starts the rollout again (job 14696:
    // its renderer failed on a scene's first frame). The replay of such a session has no frame: writing it crashed the
    // whole evaluation (jobs 14696 and 15193).
    const auto scenes = golden_scenes(kGoldenRoute);
    REQUIRE(!scenes.empty());
    const std::string &scene_id = scenes.front().first;
    auto manifest = spc::alpasim_manifest_read(kGoldenRoute);
    REQUIRE(manifest.has_value());
    const std::string replay_dir = kOutput + "/undriven";
    std::filesystem::remove_all(replay_dir);
    std::filesystem::create_directories(replay_dir);
    auto policy = [](std::span<const float>, bool) { return spc::CosimPolicyStep{}; };
    spc::AlpasimService service(golden_run(), *manifest, route_service_settings(replay_dir), policy);
    const std::string session = "cccccccccccccccccccccccccccccccc";
    service.assign_scene(session, scene_id);
    REQUIRE(service.start_session(session).has_value());
    REQUIRE(service.submit_image(session).has_value());
    const auto closed = service.close_session(session);
    if (!closed) test::note(closed.error());
    REQUIRE(closed.has_value());
    const auto record = service.pop_record(session);
    REQUIRE(record.has_value());
    CHECK_EQ(record->num_steps, int64_t{0});
    // the retry, which the evaluation gives up (a batch that failed)
    REQUIRE(service.start_session(session).has_value());
    service.discard_session(session);
    CHECK_EQ(service.active_sessions(), size_t{0});
    CHECK(std::filesystem::is_empty(replay_dir));

    const auto written = spc::cosim_obs_replay_write(spc::CosimObsReplay{}, SimEnvConfig{}, 1, replay_dir + "/none", true, nullptr);
    REQUIRE(!written.has_value());
    CHECK_EQ(written.error(), replay_dir + "/none: a replay without frames");
    CHECK(std::filesystem::is_empty(replay_dir));
}

TEST_CASE(sessions_at_once_answer_as_they_do_alone) {
    const auto scenes = golden_scenes(kGoldenRoute);
    REQUIRE(scenes.size() >= 4);
    auto manifest = spc::alpasim_manifest_read(kGoldenRoute);
    REQUIRE(manifest.has_value());
    const std::string replay_dir = kOutput + "/at_once";
    std::filesystem::remove_all(replay_dir);
    std::filesystem::create_directories(replay_dir);
    // the action is a hash of the whole observation row: one wrong float in it changes the commands
    auto policy = [](std::span<const float> row, bool) {
        const uint32_t crc = golden::crc32_zlib(row.data(), row.size_bytes());
        spc::CosimPolicyStep step;
        step.action = {static_cast<float>(crc & 0xffff) / 65535.0f - 0.5f, static_cast<float>(crc >> 16) / 65535.0f - 0.5f};
        step.action_index = static_cast<int>(crc % 12);
        step.probs.assign(12, 1.0f / 12.0f);
        return step;
    };
    spc::AlpasimService service(golden_run(), *manifest, route_service_settings(replay_dir), policy);
    using Commands = std::vector<std::array<uint64_t, 2>>;
    // a whole session; an error ends it, as its text (the harness's checks belong to the test's own thread)
    auto drive = [&service](const std::string &session, const std::string &scene_id, const std::vector<TraceMessage> &trace,
                            Commands &commands) -> std::string {
        service.assign_scene(session, scene_id);
        if (auto started = service.start_session(session); !started) return started.error();
        for (const TraceMessage &message : trace) {
            std::expected<void, std::string> sent;
            if (message.kind == "image") sent = service.submit_image(session);
            if (message.kind == "ego") sent = service.submit_egomotion(session, message.poses, message.states);
            if (message.kind == "route") sent = service.submit_route(session, message.route);
            if (!sent) return sent.error();
            if (message.kind != "drive") continue;
            const auto command = service.drive(session, message.time_now_us, message.actors);
            if (!command) return command.error();
            commands.push_back({std::bit_cast<uint64_t>(command->steering_rad), std::bit_cast<uint64_t>(command->accel_mps2)});
        }
        const auto closed = service.close_session(session);
        return closed ? "" : closed.error();
    };
    std::vector<std::vector<TraceMessage>> traces;
    for (const auto &[scene_id, bin_name] : scenes) traces.push_back(load_trace(scene_id));
    // the sessions at once come first: what the first use of something sets up is set up under them
    constexpr size_t kSessions = 16;
    std::vector<Commands> at_once(kSessions);
    std::vector<std::string> errors(kSessions);
    std::latch together(kSessions);
    std::vector<std::thread> threads;
    for (size_t k = 0; k < kSessions; ++k) {
        threads.emplace_back([&, k] {
            const size_t scene = k % scenes.size();
            together.arrive_and_wait();
            errors[k] = drive(std::format("{:032x}", k), scenes[scene].first, traces[scene], at_once[k]);
        });
    }
    for (std::thread &thread : threads) thread.join();
    std::vector<Commands> alone(scenes.size());
    for (size_t scene = 0; scene < scenes.size(); ++scene) {
        const std::string error = drive(std::format("{:032x}", kSessions + scene), scenes[scene].first, traces[scene], alone[scene]);
        if (!error.empty()) test::note(error);
        CHECK(error.empty());
        CHECK(alone[scene].size() > 170);  // a whole rollout
    }
    for (size_t k = 0; k < kSessions; ++k) {
        if (!errors[k].empty()) test::note(std::format("session {}: {}", k, errors[k]));
        CHECK(errors[k].empty());
        CHECK(at_once[k] == alone[k % scenes.size()]);
    }
    CHECK_EQ(service.active_sessions(), size_t{0});
}
