// AlpaSim's gRPC side (src/cosim/alpasim_grpc.hpp) on localhost, without AlpaSim. Built only with the toolchain's gRPC.
//
// A recorded rollout's messages (the teacher of alpasim-training 2469b83, tests/golden/alpasim_route/<scene>.trace.jsonl.gz),
// sent as AlpaSim's runtime sent them, give that teacher's commands as float32 and its observation rows: the server
// hands on every pose and dynamic state of an ego motion message, the route's waypoints with its NaN padding and its
// time; AlpaSim's float32 fields are read as doubles, an actor's yaw from its quaternion, and the command goes back as
// float32. The service's record of the session is the rollout's. A service error reaches the caller as UNKNOWN with
// the service's message; a route of another time than the drive is the teacher's refusal. Calls that arrive at once are
// all answered.
//
// alpasim_run_evaluation against a stand-in runtime, which drives every rollout through the driver its request names
// as AlpaSim's runtime does (the first drives of each scene's recorded rollout): the scenes in the runtime's order, in
// batches of `parallel`, one fresh uuid4 session id per rollout; AlpaSim's metrics by name and the driver's counts per
// scene; a failed rollout recorded and its open session discarded; evaluation.yaml written. Refused: scenes the runtime
// does not have, more parallel scenes than it runs. Ended: a batch of only failures, a runtime that does not answer.
// shut_down reaches the runtime.
//
// spc_alpasim itself (src/app/alpasim_main.cpp): select and cameras give what the library gives
// (tests/golden/alpasim/selection_expected.txt, camera_config.yaml), a wrong command line exits 1 with the reason.
#include "cosim/alpasim_eval.hpp"
#include "cosim/alpasim_grpc.hpp"
#include "cosim/alpasim_service.hpp"
#include "tests/cosim/alpasim_golden.hpp"
#include "tests/harness/test_harness.hpp"

#include <grpcpp/grpcpp.h>

#include "alpasim_grpc/v0/egodriver.grpc.pb.h"
#include "alpasim_grpc/v0/runtime.grpc.pb.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <latch>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include <sys/wait.h>

#ifndef SPC_TEST_OUTPUT_DIR
#error "SPC_TEST_OUTPUT_DIR must name a scratch folder for this test"
#endif

namespace {

using namespace alpasim_golden;

const std::string kOutput = SPC_TEST_OUTPUT_DIR;
constexpr std::string_view kStandInFailure = "the stand-in failed this rollout";

spc::AlpasimServiceSettings service_settings() {
    spc::AlpasimServiceSettings settings;
    settings.bins_dir = kGoldenRoute;
    settings.driver = route_driver_settings("");
    return settings;
}

std::string read_file(const std::string &path) {
    std::ifstream file(path, std::ios::binary);
    REQUIRE(file.good());
    std::stringstream text;
    text << file.rdbuf();
    return text.str();
}

// uuid4().hex: 32 lowercase hex digits, version nibble 4, variant nibble 8 to b
bool is_uuid4_hex(const std::string &uuid) {
    if (uuid.size() != 32) return false;
    for (const char c : uuid) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    }
    return uuid[12] == '4' && std::string_view("89ab").find(uuid[16]) != std::string_view::npos;
}

// ---- AlpaSim's runtime toward a driver: one session's calls in the runtime's order.
void set_pose(common::Pose *pose, const std::array<float, 3> &position, const std::array<float, 4> &quaternion_wxyz) {
    pose->mutable_vec()->set_x(position[0]);
    pose->mutable_vec()->set_y(position[1]);
    pose->mutable_vec()->set_z(position[2]);
    pose->mutable_quat()->set_w(quaternion_wxyz[0]);
    pose->mutable_quat()->set_x(quaternion_wxyz[1]);
    pose->mutable_quat()->set_y(quaternion_wxyz[2]);
    pose->mutable_quat()->set_z(quaternion_wxyz[3]);
}

struct DriverClient {
    std::unique_ptr<egodriver::EgodriverService::Stub> stub;

    explicit DriverClient(const std::string &target)
        : stub(egodriver::EgodriverService::NewStub(grpc::CreateChannel(target, grpc::InsecureChannelCredentials()))) {}

    grpc::Status start(const std::string &session) {
        grpc::ClientContext context;
        egodriver::DriveSessionRequest request;
        request.set_session_uuid(session);
        common::SessionRequestStatus reply;
        return stub->start_session(&context, request, &reply);
    }

    grpc::Status close(const std::string &session) {
        grpc::ClientContext context;
        egodriver::DriveSessionCloseRequest request;
        request.set_session_uuid(session);
        common::Empty reply;
        return stub->close_session(&context, request, &reply);
    }

    // One message of a recorded rollout as AlpaSim's runtime sends it (the trace's values are the wire's float32
    // values); a drive's answer in `response`.
    grpc::Status send(const std::string &session, const TraceMessage &message, egodriver::DriveResponse *response) {
        auto f = [](double value) { return static_cast<float>(value); };
        common::Empty empty;
        if (message.kind == "image") {
            for (int64_t k = 0; k < message.images; ++k) {
                grpc::ClientContext context;
                egodriver::RolloutCameraImage image;
                image.set_session_uuid(session);
                if (grpc::Status status = stub->submit_image_observation(&context, image, &empty); !status.ok()) return status;
            }
        } else if (message.kind == "ego") {
            grpc::ClientContext context;
            egodriver::RolloutEgoTrajectory egomotion;
            egomotion.set_session_uuid(session);
            for (const spc::AlpasimPose &from : message.poses) {
                common::PoseAtTime *pose = egomotion.mutable_trajectory()->add_poses();
                pose->set_timestamp_us(static_cast<uint64_t>(from.timestamp_us));
                set_pose(pose->mutable_pose(), {f(from.position[0]), f(from.position[1]), f(from.position[2])},
                         {f(from.quaternion_wxyz[0]), f(from.quaternion_wxyz[1]), f(from.quaternion_wxyz[2]),
                          f(from.quaternion_wxyz[3])});
            }
            for (const spc::AlpasimDynamicState &from : message.states) {
                common::DynamicState *state = egomotion.add_dynamic_states();
                state->mutable_linear_velocity()->set_x(f(from.linear_velocity[0]));
                state->mutable_linear_velocity()->set_y(f(from.linear_velocity[1]));
                state->mutable_linear_velocity()->set_z(f(from.linear_velocity[2]));
                state->mutable_angular_velocity()->set_x(f(from.angular_velocity[0]));
                state->mutable_angular_velocity()->set_y(f(from.angular_velocity[1]));
                state->mutable_angular_velocity()->set_z(f(from.angular_velocity[2]));
            }
            return stub->submit_egomotion_observation(&context, egomotion, &empty);
        } else if (message.kind == "route") {
            grpc::ClientContext context;
            egodriver::RouteRequest request;
            request.set_session_uuid(session);
            request.mutable_route()->set_timestamp_us(static_cast<uint64_t>(message.route.timestamp_us));
            for (const std::array<double, 2> &from : message.route.waypoints_xy) {
                common::Vec3 *waypoint = request.mutable_route()->add_waypoints();
                waypoint->set_x(f(from[0]));  // NaN where the route is padded
                waypoint->set_y(f(from[1]));
            }
            return stub->submit_route(&context, request, &empty);
        } else if (message.kind == "gt") {
            grpc::ClientContext context;
            egodriver::GroundTruthRequest request;
            request.set_session_uuid(session);
            return stub->submit_recording_ground_truth(&context, request, &empty);
        } else if (message.kind == "drive") {
            grpc::ClientContext context;
            egodriver::DriveRequest request;
            request.set_session_uuid(session);
            request.set_time_now_us(static_cast<uint64_t>(message.time_now_us));
            request.set_time_query_us(static_cast<uint64_t>(message.time_now_us + 100'000));
            for (size_t k = 0; k < message.actors.size(); ++k) {
                const spc::AlpasimActorObservation &actor = message.actors[k];
                const std::array<double, 4> &q = message.actor_quaternions_wxyz[k];
                egodriver::DriveRequest::ActorState *state = request.add_actor_states();
                state->set_actor_id(actor.actor_id);
                set_pose(state->mutable_pose_local_to_aabb(), {f(actor.x), f(actor.y), f(actor.z)},
                         {f(q[0]), f(q[1]), f(q[2]), f(q[3])});
                state->mutable_aabb()->set_size_x(f(actor.length));
                state->mutable_aabb()->set_size_y(f(actor.width));
                state->mutable_aabb()->set_size_z(f(actor.height));
                state->set_actor_label(actor.label);
            }
            return stub->drive(&context, request, response);
        }
        return grpc::Status::OK;  // the session line and the logged driver's answer
    }

};

// ---- AlpaSim's runtime as alpasim_run_evaluation sees it: its scenes and capacity; simulate drives the rollouts of a
// request at once through the driver the request names (each scene's recorded rollout up to its `steps`-th drive) and
// reports them; a scene in `failing` is a failed rollout whose session the runtime never closes.
class StandInRuntime final : public RuntimeService::Service {
  public:
    std::vector<std::string> scenes;
    uint32_t capacity = 2;
    size_t steps = 6;
    std::map<std::string, std::vector<TraceMessage>> traces;  // per scene, read before the runtime starts
    std::set<std::string> failing;
    std::vector<SimulationRequest> requests;
    bool shut_down_called = false;

    grpc::Status get_runtime_info(grpc::ServerContext *, const common::Empty *, RuntimeInfo *info) override {
        info->set_max_supported_concurrent_rollouts(capacity);
        for (const std::string &scene : scenes) info->add_scenes()->set_scene_id(scene);
        return grpc::Status::OK;
    }

    grpc::Status simulate(grpc::ServerContext *, const SimulationRequest *request, SimulationReturn *result) override {
        {
            const std::lock_guard lock(mutex_);
            requests.push_back(*request);
        }
        if (request->available_drivers_size() != 1) {
            return grpc::Status(grpc::StatusCode::INVALID_ARGUMENT, "the stand-in takes one driver");
        }
        const SimulationRequest::DriverAddress &driver = request->available_drivers(0);
        DriverClient client(std::format("{}:{}", driver.ip(), driver.port()));
        const int count = request->rollout_specs_size();
        std::vector<std::string> errors(static_cast<size_t>(count));
        std::vector<std::thread> rollouts;
        for (int k = 0; k < count; ++k) {
            rollouts.emplace_back([this, &client, &errors, request, k] {
                errors[static_cast<size_t>(k)] = drive_rollout(client, request->rollout_specs(k));
            });
        }
        for (std::thread &rollout : rollouts) rollout.join();
        for (int k = 0; k < count; ++k) {
            const RolloutSpec &spec = request->rollout_specs(k);
            SimulationReturn::RolloutReturn *rollout = result->add_rollout_returns();
            *rollout->mutable_rollout_spec() = spec;
            rollout->set_rollout_uuid(spec.session_uuids(0));
            const std::string &error = errors[static_cast<size_t>(k)];
            rollout->set_success(error.empty());
            if (!error.empty()) {
                rollout->set_error(error);
                continue;
            }
            (*rollout->mutable_aggregated_metrics())["progress"] = 0.25 * (k + 1);
            (*rollout->mutable_aggregated_metrics())["collision_any"] = 0.0;
        }
        return grpc::Status::OK;
    }

    grpc::Status shut_down(grpc::ServerContext *, const common::Empty *, common::Empty *) override {
        const std::lock_guard lock(mutex_);
        shut_down_called = true;
        return grpc::Status::OK;
    }

  private:
    std::mutex mutex_;

    // one rollout toward the driver; "" when it succeeded
    std::string drive_rollout(DriverClient &client, const RolloutSpec &spec) const {
        const std::string &session = spec.session_uuids(0);
        if (grpc::Status status = client.start(session); !status.ok()) return "start_session: " + status.error_message();
        const auto trace = traces.find(spec.scenario_id());
        if (trace == traces.end()) return "the stand-in has no rollout of " + spec.scenario_id();
        size_t drives = 0;
        for (const TraceMessage &message : trace->second) {
            egodriver::DriveResponse response;
            if (grpc::Status status = client.send(session, message, &response); !status.ok()) {
                return std::format("{} before drive {}: {}", message.kind, drives, status.error_message());
            }
            if (message.kind == "drive" && ++drives == steps) break;
        }
        if (failing.contains(spec.scenario_id())) return std::string(kStandInFailure);  // its session stays open
        if (grpc::Status status = client.close(session); !status.ok()) return "close_session: " + status.error_message();
        return "";
    }
};

struct RunningRuntime {
    StandInRuntime runtime;
    std::unique_ptr<grpc::Server> server;
    int port = 0;

    RunningRuntime() {
        grpc::ServerBuilder builder;
        builder.AddListeningPort("localhost:0", grpc::InsecureServerCredentials(), &port);
        builder.RegisterService(&runtime);
        server = builder.BuildAndStart();
        REQUIRE(server != nullptr && port != 0);
    }
    ~RunningRuntime() {
        server->Shutdown();
        server->Wait();
    }
    RunningRuntime(const RunningRuntime &) = delete;
    RunningRuntime &operator=(const RunningRuntime &) = delete;
    std::string target() const { return std::format("localhost:{}", port); }
};

std::vector<std::string> golden_scene_ids() {
    std::vector<std::string> scenes;
    for (const auto &[scene_id, bin_name] : golden_scenes()) scenes.push_back(scene_id);
    return scenes;
}

// The poses a recorded rollout executes in its first `drives` drives: those of the ego motion before the last of them
// (each pose once, by its time).
int64_t executed_poses(const std::vector<TraceMessage> &trace, size_t drives) {
    std::set<int64_t> times;
    size_t driven = 0;
    for (const TraceMessage &message : trace) {
        if (message.kind == "drive" && ++driven == drives) break;
        for (const spc::AlpasimPose &pose : message.poses) times.insert(pose.timestamp_us);
    }
    return static_cast<int64_t>(times.size());
}

spc::AlpasimEvaluationSettings evaluation_settings(const RunningRuntime &running, const std::string &run_dir) {
    std::filesystem::remove_all(run_dir);
    std::filesystem::create_directories(run_dir);
    spc::AlpasimEvaluationSettings settings;
    settings.runtime_target = running.target();
    settings.startup_timeout_s = 30.0;
    settings.simulation_timeout_s = 300.0;
    settings.run_dir = run_dir;
    settings.wizard_dir = run_dir + "/wizard";  // AlpaSim's aggregation is not run here (aggregation_python empty)
    return settings;
}

spc::CosimPolicyStep standing_policy(std::span<const float>, bool) { return spc::CosimPolicyStep{}; }

}  // namespace

TEST_CASE(calls_that_arrive_at_once_are_all_answered) {
    // gRPC's server refuses a call that finds no thread ("Server Threadpool Exhausted"), where the reference's pool lets it
    // wait. A rollout sends six calls at once: three images, the ego motion, the route and the ground truth. Here they
    // are calls that hold their thread while a scene loads.
    const std::vector<std::string> scenes = golden_scene_ids();
    REQUIRE(!scenes.empty());
    auto manifest = spc::alpasim_manifest_read(kGoldenRoute);
    REQUIRE(manifest.has_value());
    spc::AlpasimService service(golden_run(), *manifest, service_settings(), standing_policy);
    auto server = spc::AlpasimDriverServer::start(service, 1);
    REQUIRE(server.has_value());
    DriverClient client(std::format("localhost:{}", (*server)->port()));
    constexpr size_t kCalls = 6;
    std::vector<grpc::Status> answers(kCalls);
    std::latch together(kCalls);
    std::vector<std::thread> calls;
    for (size_t k = 0; k < kCalls; ++k) {
        service.assign_scene(std::format("{:032x}", k), scenes.front());
        calls.emplace_back([&, k] {
            together.arrive_and_wait();
            answers[k] = client.start(std::format("{:032x}", k));
        });
    }
    for (std::thread &call : calls) call.join();
    for (const grpc::Status &answer : answers) {
        if (!answer.ok()) test::note(std::format("gRPC {} {}", static_cast<int>(answer.error_code()), answer.error_message()));
        CHECK(answer.ok());
    }
    CHECK_EQ(service.active_sessions(), kCalls);
}

TEST_CASE(an_evaluation_runs_the_runtimes_scenes_in_batches_through_the_driver) {
    auto manifest = spc::alpasim_manifest_read(kGoldenRoute);
    REQUIRE(manifest.has_value());
    spc::AlpasimService service(golden_run(), *manifest, service_settings(), standing_policy);
    auto server = spc::AlpasimDriverServer::start(service, 2);
    REQUIRE(server.has_value());
    RunningRuntime running;
    std::vector<std::string> scenes = golden_scene_ids();
    REQUIRE(scenes.size() == 4);
    std::ranges::reverse(scenes);  // the runtime's order is the evaluation's, not the bins'
    running.runtime.scenes = scenes;
    for (const std::string &scene : scenes) running.runtime.traces[scene] = load_trace(scene);
    running.runtime.failing = {scenes[2]};
    spc::AlpasimEvaluationSettings settings = evaluation_settings(running, kOutput + "/evaluation");
    settings.parallel = 2;

    const auto evaluation = spc::alpasim_run_evaluation(service, **server, settings);
    if (!evaluation) test::note(evaluation.error());
    REQUIRE(evaluation.has_value());
    CHECK(evaluation->complete);
    CHECK(!evaluation->official_score.has_value());
    // two simulate requests of two rollouts each, in the runtime's order, naming this driver
    const std::vector<SimulationRequest> &requests = running.runtime.requests;
    REQUIRE(requests.size() == 2);
    std::set<std::string> uuids;
    for (size_t r = 0; r < requests.size(); ++r) {
        REQUIRE(requests[r].available_drivers_size() == 1);
        CHECK(requests[r].available_drivers(0).ip() == "localhost");
        CHECK_EQ(static_cast<int>(requests[r].available_drivers(0).port()), (*server)->port());
        CHECK_EQ(requests[r].n_concurrent_per_driver(), uint32_t{2});
        REQUIRE(requests[r].rollout_specs_size() == 2);
        for (int k = 0; k < 2; ++k) {
            const RolloutSpec &spec = requests[r].rollout_specs(k);
            CHECK(spec.scenario_id() == scenes[2 * r + static_cast<size_t>(k)]);
            CHECK_EQ(spec.nr_rollouts(), uint32_t{1});
            REQUIRE(spec.session_uuids_size() == 1);
            CHECK(is_uuid4_hex(spec.session_uuids(0)));
            uuids.insert(spec.session_uuids(0));
        }
    }
    CHECK_EQ(uuids.size(), size_t{4});
    // the finished rollouts with AlpaSim's metrics by name and the driver's counts, the failed one recorded
    const std::vector<std::string> finished = {scenes[0], scenes[1], scenes[3]};
    const std::vector<double> progress = {0.25, 0.5, 0.5};  // the stand-in's: by the rollout's place in its batch
    REQUIRE(evaluation->scenes.size() == finished.size());
    for (size_t k = 0; k < finished.size(); ++k) {
        const spc::AlpasimSceneSummary &scene = evaluation->scenes[k];
        CHECK(scene.scene_id == finished[k]);
        CHECK_EQ(scene.num_steps, static_cast<int64_t>(running.runtime.steps));
        CHECK_EQ(scene.num_executed_poses, executed_poses(running.runtime.traces.at(finished[k]), running.runtime.steps));
        REQUIRE(scene.metrics.size() == 2);
        CHECK(scene.metrics[0].first == "collision_any" && scene.metrics[0].second == 0.0);
        CHECK(scene.metrics[1].first == "progress" && scene.metrics[1].second == progress[k]);
    }
    CHECK(evaluation->scenes[0].session_uuid == requests[0].rollout_specs(0).session_uuids(0));
    REQUIRE(evaluation->failed_scenes.size() == 1);
    CHECK(evaluation->failed_scenes[0].scene_id == scenes[2]);
    CHECK(evaluation->failed_scenes[0].session_uuid == requests[1].rollout_specs(0).session_uuids(0));
    CHECK(evaluation->failed_scenes[0].error == kStandInFailure);
    CHECK_EQ(service.active_sessions(), size_t{0});  // the failed rollout's open session was discarded
    CHECK(read_file(settings.run_dir + "/evaluation.yaml") == spc::alpasim_evaluation_yaml(*evaluation));
}

TEST_CASE(an_evaluation_refuses_and_stops_where_the_reference_did) {
    auto manifest = spc::alpasim_manifest_read(kGoldenRoute);
    REQUIRE(manifest.has_value());
    spc::AlpasimService service(golden_run(), *manifest, service_settings(), standing_policy);
    auto server = spc::AlpasimDriverServer::start(service, 2);
    REQUIRE(server.has_value());
    RunningRuntime running;
    const std::vector<std::string> scenes = golden_scene_ids();
    REQUIRE(scenes.size() >= 2);
    running.runtime.scenes = scenes;
    for (const std::string &scene : scenes) running.runtime.traces[scene] = load_trace(scene);
    spc::AlpasimEvaluationSettings settings = evaluation_settings(running, kOutput + "/refusals");
    settings.parallel = 1;

    // a scene the runtime does not have
    settings.scene_ids = {scenes[0], "clipgt-not-in-the-runtime"};
    auto refused = spc::alpasim_run_evaluation(service, **server, settings);
    REQUIRE(!refused.has_value());
    CHECK(refused.error() == "Scenes not available in the AlpaSim runtime: ['clipgt-not-in-the-runtime']");
    // more parallel scenes than the runtime runs
    settings.scene_ids = {};
    settings.parallel = 3;
    refused = spc::alpasim_run_evaluation(service, **server, settings);
    REQUIRE(!refused.has_value());
    CHECK(refused.error() == "Requested 3 parallel scenes, but this AlpaSim runtime supports at most 2");
    CHECK(running.runtime.requests.empty());

    // a batch of only failures ends the evaluation, which evaluation.yaml then calls incomplete; a subset of the
    // scenes runs in the runtime's order
    settings.parallel = 1;
    settings.scene_ids = {scenes[1], scenes[0]};
    running.runtime.failing = {scenes[0]};
    refused = spc::alpasim_run_evaluation(service, **server, settings);
    REQUIRE(!refused.has_value());
    CHECK(refused.error() == std::format("every rollout in the batch failed: {}: {}", scenes[0], kStandInFailure));
    REQUIRE(running.runtime.requests.size() == 1);
    CHECK(running.runtime.requests[0].rollout_specs(0).scenario_id() == scenes[0]);
    CHECK(read_file(settings.run_dir + "/evaluation.yaml").find("complete: false") != std::string::npos);
    CHECK_EQ(service.active_sessions(), size_t{0});

    // shut_down reaches the runtime
    REQUIRE(spc::alpasim_shut_down_runtime(running.target(), 10.0).has_value());
    CHECK(running.runtime.shut_down_called);
    // a runtime that does not answer
    settings.runtime_target = "localhost:1";
    settings.startup_timeout_s = 0.5;
    refused = spc::alpasim_run_evaluation(service, **server, settings);
    REQUIRE(!refused.has_value());
    CHECK(refused.error().find("did not become ready within") != std::string::npos);
    CHECK(!spc::alpasim_shut_down_runtime("localhost:1", 0.5).has_value());
}

TEST_CASE(a_recorded_rollout_over_grpc_gives_the_route_teachers_commands) {
    const auto scenes = golden_scenes(kGoldenRoute);
    REQUIRE(scenes.size() >= 2);
    const std::string &scene_id = scenes.back().first;  // test_alpasim_service.cpp sends the first one
    const Expected expected = load_expected(scene_id, kGoldenRoute);
    auto manifest = spc::alpasim_manifest_read(kGoldenRoute);
    REQUIRE(manifest.has_value());
    auto recorded = std::make_shared<RecordedPolicy>();
    recorded->expected = &expected;
    recorded->obs_token = kRouteObsToken;
    spc::AlpasimServiceSettings settings;
    settings.bins_dir = kGoldenRoute;
    settings.driver = route_driver_settings("");
    spc::AlpasimService served(golden_run(), *manifest, settings,
                               [recorded](std::span<const float> row, bool details) { return (*recorded)(row, details); });
    auto server = spc::AlpasimDriverServer::start(served, 1);
    if (!server) test::note(server.error());
    REQUIRE(server.has_value());
    DriverClient client(std::format("localhost:{}", (*server)->port()));
    const std::string session = "fedcba9876543210fedcba9876543210";
    served.assign_scene(session, scene_id);
    REQUIRE(client.start(session).ok());

    const std::vector<TraceMessage> trace = load_trace(scene_id);
    size_t drives = 0, padded_routes = 0;
    int mismatches = 0;
    for (const TraceMessage &message : trace) {
        if (message.kind == "route") {
            padded_routes += std::any_of(message.route.waypoints_xy.begin(), message.route.waypoints_xy.end(),
                                         [](const std::array<double, 2> &w) { return std::isnan(w[0]); });
        }
        egodriver::DriveResponse response;
        const grpc::Status status = client.send(session, message, &response);
        if (!status.ok()) {
            test::note(std::format("{} before drive {}: gRPC {} {}", message.kind, drives, static_cast<int>(status.error_code()),
                                   status.error_message()));
        }
        REQUIRE(status.ok());
        if (message.kind != "drive") continue;
        REQUIRE(response.decision_case() == egodriver::DriveResponse::kDirectControl);
        REQUIRE(drives < expected.ticks.size());
        const std::vector<std::string> &line = expected.ticks[drives++];
        const controller::DirectControl &control = response.direct_control();
        mismatches += std::bit_cast<uint32_t>(control.front_wheel_steering_angle_rad()) !=
                          std::bit_cast<uint32_t>(static_cast<float>(hex_double(line[kSteeringToken]))) ||
                      std::bit_cast<uint32_t>(control.longitudinal_acceleration_mps2()) !=
                          std::bit_cast<uint32_t>(static_cast<float>(hex_double(line[kAccelToken])));
    }
    CHECK_EQ(drives, expected.ticks.size());
    CHECK(drives > 170);         // a whole rollout
    CHECK(padded_routes > 100);  // the routes carry AlpaSim's NaN padding through the wire
    CHECK_EQ(mismatches, 0);
    CHECK_EQ(recorded->row_mismatches, 0);  // every observation row is the one the reference's policy saw
    REQUIRE(client.close(session).ok());
    const auto record = served.pop_record(session);
    REQUIRE(record.has_value());
    CHECK_EQ(record->num_steps, static_cast<int64_t>(drives));
    CHECK_EQ(record->num_executed_poses, executed_poses(trace, drives + 1));  // every pose before the last drive
    CHECK_EQ(served.active_sessions(), size_t{0});

    // a service error reaches the caller as UNKNOWN with the service's message
    const auto first_drive = std::ranges::find(trace, std::string("drive"), &TraceMessage::kind);
    REQUIRE(first_drive != trace.end());
    egodriver::DriveResponse unanswered;
    const grpc::Status unknown = client.send("no-such-session", *first_drive, &unanswered);
    CHECK(unknown.error_code() == grpc::StatusCode::UNKNOWN);
    CHECK(unknown.error_message() == "unknown session 'no-such-session'");
    grpc::ClientContext context;
    common::VersionId version;
    REQUIRE(client.stub->get_version(&context, common::Empty(), &version).ok());
    CHECK(version.version_id() == "spc-alpasim-egodriver");

    // the second step's drive without its route: the teacher's refusal reaches the runtime
    const std::string stale = "0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f";
    served.assign_scene(stale, scene_id);
    recorded->tick = 0;
    REQUIRE(client.start(stale).ok());
    int stale_drives = 0;
    for (const TraceMessage &message : trace) {
        if (message.kind == "route" && stale_drives == 1) continue;
        egodriver::DriveResponse response;
        const grpc::Status status = client.send(stale, message, &response);
        if (message.kind != "drive" || ++stale_drives == 1) {
            REQUIRE(status.ok());
            continue;
        }
        CHECK(status.error_code() == grpc::StatusCode::UNKNOWN);
        CHECK(status.error_message().starts_with("route timestamp does not match the drive timestep: "));
        break;
    }
    CHECK_EQ(stale_drives, 2);
    served.discard_session(stale);
}

#ifdef SPC_ALPASIM_BINARY
namespace {

struct ProgramRun {
    int exit_code = -1;
    std::string out, err;
};

ProgramRun run_program(const std::string &arguments) {
    std::filesystem::create_directories(kOutput);
    const std::string out = kOutput + "/program.out", err = kOutput + "/program.err";
    const std::string command = std::format("'{}' {} > '{}' 2> '{}'", SPC_ALPASIM_BINARY, arguments, out, err);
    const int status = std::system(command.c_str());
    return ProgramRun{.exit_code = WIFEXITED(status) ? WEXITSTATUS(status) : -1, .out = read_file(out), .err = read_file(err)};
}

}  // namespace

TEST_CASE(the_program_selects_scenes_and_writes_the_camera_group) {
    // selection_expected.txt's third case: the list's usable scenes, the first two
    const ProgramRun selected = run_program(std::format("select --bins '{}' --scene-list '{}/selection_list.txt' --n-scenes 2", kGolden, kGolden));
    CHECK_EQ(selected.exit_code, 0);
    CHECK_EQ(selected.out, std::string("clipgt-8a365ac2-e5d5-4fd6-903d-497b2225151c\nclipgt-ca7accbc-3505-4fe3-9ef8-ad1e5a5041e4\n"));
    CHECK_EQ(selected.err, std::format("4 of 4 converted scenes passed the conversion checks\n"
                                       "3 of 4 scenes in {}/selection_list.txt usable\n",
                                       kGolden));
    // without the conversion checks: every scene of the manifest; a listed scene without a row is refused
    const ProgramRun every = run_program(std::format("select --bins '{}' --checks ignore", kGolden));
    CHECK_EQ(every.exit_code, 0);
    CHECK_EQ(every.out, std::string("clipgt-ca7accbc-3505-4fe3-9ef8-ad1e5a5041e4\nclipgt-7a824ffa-5404-478b-8f20-667d342cbc69\n"
                                    "clipgt-8a365ac2-e5d5-4fd6-903d-497b2225151c\nclipgt-32be03e4-a072-4da5-b597-114cffa52af8\n"));
    CHECK_EQ(every.err, std::string("4 of 4 converted scenes passed the conversion checks (not required: every scene is kept)\n"));
    const std::string cameras = kOutput + "/wizard/cameras/eval.yaml";  // the folder is made
    std::filesystem::remove_all(kOutput + "/wizard");
    CHECK_EQ(run_program(std::format("cameras --out '{}' --width 640 --height 360", cameras)).exit_code, 0);
    CHECK_EQ(read_file(cameras), read_file(kGolden + "/camera_config.yaml"));
    CHECK_EQ(run_program(std::format("cameras --out='{}' --width=640 --height=360 --render-video=1", cameras)).exit_code, 0);
    CHECK_EQ(read_file(cameras), spc::alpasim_camera_config_yaml(640, 360, true));
    CHECK_EQ(run_program(std::format("cameras --out '{}' --headless 1", cameras)).exit_code, 0);
    CHECK_EQ(read_file(cameras), spc::alpasim_headless_camera_config_yaml());
    CHECK_EQ(run_program(std::format("cameras --out '{}' --headless 0 --width 640 --height 360", cameras)).exit_code, 0);
    CHECK_EQ(read_file(cameras), read_file(kGolden + "/camera_config.yaml"));

    const std::vector<std::pair<std::string, std::string>> refusals = {
        {"", "usage: spc_alpasim select|cameras|evaluate|shut-down"},
        {"rewind --bins x", "usage: spc_alpasim select|cameras|evaluate|shut-down"},
        {"select", "--bins is required"},
        {"select --bins", "--bins needs a value"},
        {"select stray", "unexpected argument stray"},
        {std::format("select --bins '{}' --bogus 1", kGolden), "unknown option --bogus"},
        {std::format("select --bins '{}' --checks maybe", kGolden), "--checks: require or ignore, got 'maybe'"},
        {std::format("select --bins '{}' --scene-list '{}/selection_list.txt' --checks ignore", kGolden, kGolden),
         "scene clipgt-not-a-converted-scene has no row in"},
        {std::format("cameras --out '{}' --width 640 --height 400", cameras), "the camera size must be 16:9, got 640x400"},
        {std::format("cameras --out '{}' --width wide --height 360", cameras), "--width: a number, got 'wide'"},
        {std::format("cameras --out '{}' --headless 2", cameras), "--headless: 0 or 1, got '2'"},
        {std::format("cameras --out '{}' --headless 1 --width 640 --height 360", cameras),
         "--headless 1 declares no camera: it takes no --width, --height or --render-video"},
        {std::format("cameras --out '{}' --headless 1 --render-video 0", cameras),
         "--headless 1 declares no camera: it takes no --width, --height or --render-video"},
        {std::format("cameras --out '{}' --headless 1 --bogus 1", cameras), "unknown option --bogus"},
        {"evaluate --checkpoint c --bins b --runtime localhost:1 --run-dir r --wizard-dir w --scene-file s --parallel 0",
         "--parallel must be positive"},
        {"shut-down", "--runtime is required"},
    };
    for (const auto &[arguments, reason] : refusals) {
        const ProgramRun refused = run_program(arguments);
        if (refused.exit_code != 1 || refused.err.find(reason) == std::string::npos) {
            test::note(std::format("spc_alpasim {}: exit {}, stderr {}", arguments, refused.exit_code, refused.err));
        }
        CHECK_EQ(refused.exit_code, 1);
        CHECK(refused.err.starts_with("spc_alpasim: ") && refused.err.find(reason) != std::string::npos);
    }
}
#endif
