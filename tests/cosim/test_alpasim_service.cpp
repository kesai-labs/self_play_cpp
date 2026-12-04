// AlpaSim's egodriver service without gRPC (src/cosim/alpasim_service.hpp): sessions as alpasim-training's
// EgodriverGrpcServicer keeps them. A golden scene through the service's calls gives the reference teacher's commands
// bit for bit (the latest pose by timestamp, the last dynamic state); a drive needs ego motion and a route since the
// last drive and uses up its step even when it fails; the route stays from step to step; the record counts outputs and
// executed poses; a retried session replaces the old one; closed and discarded sessions are gone.
// Goal mode alpasim_route (the teacher of alpasim-training 2469b83): a recorded rollout's messages, as AlpaSim's
// runtime sent them, through the service's calls give that teacher's commands bit for bit (the driver gets every
// pose since the drive before and the route with its time); a route of another time than the drive and a first
// drive without the ego's motion are refused as that teacher refuses them.
#include "cosim/alpasim_service.hpp"
#include "tests/cosim/alpasim_golden.hpp"
#include "tests/harness/test_harness.hpp"

#include <bit>
#include <filesystem>
#include <format>
#include <expected>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <vector>

#ifndef SPC_TEST_OUTPUT_DIR
#error "SPC_TEST_OUTPUT_DIR must name a scratch folder for this test"
#endif

namespace {

using namespace alpasim_golden;

const std::string kOutput = SPC_TEST_OUTPUT_DIR;

spc::AlpasimServiceSettings service_settings(const std::string &replay_dir) {
    auto mode = spc::alpasim_goal_mode_parse("gt_time:5");
    REQUIRE(mode.has_value());
    spc::AlpasimServiceSettings settings;
    settings.bins_dir = kGolden;
    settings.driver = spc::AlpasimDriverSettings{.goal_mode = *mode,
                                                 .goal_radius = 2.0,
                                                 .init_step = 17,
                                                 .vru_size_pad_m = 0.8,
                                                 .partner_split_length_m = 7.0,
                                                 .obs_replay_dir = replay_dir};
    return settings;
}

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

spc::AlpasimPose pose_of(const spc::AlpasimTick &tick) {
    return spc::AlpasimPose{.timestamp_us = tick.time_now_us,
                            .position = tick.ego.position,
                            .quaternion_wxyz = tick.ego.quaternion_wxyz};
}

spc::AlpasimDynamicState state_of(const spc::AlpasimTick &tick) {
    return spc::AlpasimDynamicState{.linear_velocity = {tick.ego.velocity_xy_rig[0], tick.ego.velocity_xy_rig[1], 0.0},
                                    .angular_velocity = {0.0, 0.0, tick.ego.yaw_rate}};
}

}  // namespace

TEST_CASE(a_golden_scene_through_the_service_gives_the_reference_teachers_commands) {
    const auto scenes = golden_scenes();
    REQUIRE(!scenes.empty());
    const auto &[scene_id, bin_name] = scenes.front();
    const Expected expected = load_expected(scene_id);
    auto manifest = spc::alpasim_manifest_read(kGolden);
    REQUIRE(manifest.has_value());
    const std::string replay_dir = kOutput + "/golden";
    std::filesystem::remove_all(replay_dir);
    std::filesystem::create_directories(replay_dir);
    auto recorded = std::make_shared<RecordedPolicy>();
    recorded->expected = &expected;
    spc::AlpasimService service(golden_run(), *manifest, service_settings(replay_dir),
                                [recorded](std::span<const float> row, bool details) { return (*recorded)(row, details); });
    const std::string session = "0123456789abcdef0123456789abcdef";
    service.assign_scene(session, scene_id);
    REQUIRE(service.start_session(session).has_value());
    const std::vector<std::string> inputs = gzip_lines(kGolden + "/" + scene_id + ".inputs.jsonl.gz");
    int mismatches = 0;
    for (size_t k = 0; k < inputs.size(); ++k) {
        const spc::AlpasimTick tick = tick_from_json(inputs[k]);
        // AlpaSim's step: three images, the ego motion (on the first drive with older context poses before it, which
        // arrive out of order), the route and the ground truth, then drive
        for (int camera = 0; camera < 3; ++camera) REQUIRE(service.submit_image(session).has_value());
        std::vector<spc::AlpasimPose> poses = {pose_of(tick)};
        std::vector<spc::AlpasimDynamicState> states = {state_of(tick)};
        if (k == 0) {
            spc::AlpasimPose older = poses[0];
            older.timestamp_us -= 100'000;
            older.position[0] -= 1.0;
            spc::AlpasimDynamicState older_state = states[0];
            older_state.linear_velocity[0] += 3.0;
            poses = {poses[0], older};  // the latest pose is found by timestamp; the dynamic state is the last to arrive
            states = {older_state, states[0]};
        }
        REQUIRE(service.submit_egomotion(session, poses, states).has_value());
        if (k % 7 == 0) REQUIRE(service.submit_route(session, {}).has_value());  // the route stays from step to step
        REQUIRE(service.submit_ground_truth(session).has_value());
        auto command = service.drive(session, tick.time_now_us, tick.actors);
        if (!command) test::note(std::format("tick {}: {}", k, command.error()));
        REQUIRE(command.has_value());
        const auto &line = expected.ticks[k];
        mismatches += std::bit_cast<uint64_t>(command->steering_rad) != std::bit_cast<uint64_t>(hex_double(line[5])) ||
                      std::bit_cast<uint64_t>(command->accel_mps2) != std::bit_cast<uint64_t>(hex_double(line[7]));
    }
    CHECK_EQ(mismatches, 0);
    CHECK_EQ(recorded->row_mismatches, 0);
    REQUIRE(service.submit_image(session).has_value());  // images after the last drive
    REQUIRE(service.close_session(session).has_value());
    auto record = service.pop_record(session);
    REQUIRE(record.has_value());
    CHECK_EQ(record->num_steps, static_cast<int64_t>(inputs.size()));
    CHECK_EQ(record->num_executed_poses, static_cast<int64_t>(inputs.size()) + 1);  // and the older context pose
    CHECK(!service.pop_record(session).has_value());
    CHECK(std::filesystem::is_regular_file(replay_dir + "/" + scene_id + ".replay.zlib"));
    CHECK_EQ(service.active_sessions(), size_t{0});
}

TEST_CASE(the_service_refuses_and_tolerates_what_the_reference_servicer_does) {
    auto manifest = spc::alpasim_manifest_read(kGolden);
    REQUIRE(manifest.has_value());
    const auto scenes = golden_scenes();
    auto policy = [](std::span<const float>, bool) { return spc::CosimPolicyStep{}; };
    spc::AlpasimService service(golden_run(), *manifest, service_settings(""), policy);
    const std::string session = "fedcba9876543210fedcba9876543210";
    auto refused = service.start_session(session);
    REQUIRE(!refused.has_value());
    CHECK(refused.error().find("no scene for session") != std::string::npos);
    CHECK(!service.drive(session, 0, {}).has_value());  // unknown session
    service.assign_scene(session, scenes.front().first);
    REQUIRE(service.start_session(session).has_value());

    const spc::AlpasimTick tick = tick_from_json(gzip_lines(kGolden + "/" + scenes.front().first + ".inputs.jsonl.gz")[0]);
    // drive before any ego motion: an error, and the step is used up
    auto failed = service.drive(session, tick.time_now_us, {});
    REQUIRE(!failed.has_value());
    CHECK(failed.error().find("step 0") != std::string::npos);
    CHECK(failed.error().find("has no ego trajectory") != std::string::npos);
    const std::vector<spc::AlpasimPose> poses = {pose_of(tick)};
    const std::vector<spc::AlpasimDynamicState> states = {state_of(tick)};
    REQUIRE(service.submit_egomotion(session, poses, states).has_value());
    failed = service.drive(session, tick.time_now_us, {});  // no route yet
    REQUIRE(!failed.has_value());
    CHECK(failed.error().find("step 1") != std::string::npos);
    CHECK(failed.error().find("has no route") != std::string::npos);
    auto mismatched = service.submit_egomotion(session, poses, {});
    REQUIRE(!mismatched.has_value());
    CHECK(mismatched.error().find("equal lengths, got 1 and 0") != std::string::npos);
    // an empty ego motion is a trajectory without poses: the driver refuses it
    REQUIRE(service.submit_egomotion(session, {}, {}).has_value());
    REQUIRE(service.submit_route(session, {}).has_value());
    failed = service.drive(session, tick.time_now_us, {});
    REQUIRE(!failed.has_value());
    CHECK(failed.error().find("no ego pose or dynamic state") != std::string::npos);
    REQUIRE(service.submit_egomotion(session, poses, states).has_value());
    REQUIRE(service.drive(session, tick.time_now_us, tick.actors).has_value());

    // a retry starts the same session again: a fresh driver replaces the old one
    REQUIRE(service.start_session(session).has_value());
    CHECK_EQ(service.active_sessions(), size_t{1});
    REQUIRE(service.submit_egomotion(session, poses, states).has_value());
    REQUIRE(!service.drive(session, tick.time_now_us, tick.actors).has_value());  // the new session has no route yet
    // discard: idempotent, before or after a close
    service.discard_session(session);
    service.discard_session(session);
    CHECK_EQ(service.active_sessions(), size_t{0});
    CHECK(!service.close_session(session).has_value());
    CHECK(!service.pop_record(session).has_value());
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
