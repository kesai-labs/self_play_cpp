#include "cosim/alpasim_grpc.hpp"

#include "cosim/alpasim_bridge.hpp"

#include <grpcpp/grpcpp.h>

#include "alpasim_grpc/v0/egodriver.grpc.pb.h"
#include "alpasim_grpc/v0/runtime.grpc.pb.h"

#include <spawn.h>
#include <sys/wait.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <format>
#include <map>
#include <mutex>
#include <optional>
#include <random>
#include <set>
#include <string_view>
#include <utility>

extern char **environ;

namespace spc {

namespace fs = std::filesystem;

namespace {

grpc::Status status_of(const std::expected<void, std::string> &result) {
    // the reference servicer's exceptions reach the runtime as UNKNOWN with their message
    return result ? grpc::Status::OK : grpc::Status(grpc::StatusCode::UNKNOWN, result.error());
}

// driver_server.py EgodriverGrpcServicer over AlpasimService; proto_conversion.py's conversions.
class EgodriverService final : public egodriver::EgodriverService::Service {
  public:
    explicit EgodriverService(AlpasimService &service) : service_(service) {}

    grpc::Status start_session(grpc::ServerContext *, const egodriver::DriveSessionRequest *request,
                               common::SessionRequestStatus *) override {
        return status_of(service_.start_session(request->session_uuid()));
    }
    grpc::Status close_session(grpc::ServerContext *, const egodriver::DriveSessionCloseRequest *request,
                               common::Empty *) override {
        return status_of(service_.close_session(request->session_uuid()));
    }
    grpc::Status submit_image_observation(grpc::ServerContext *, const egodriver::RolloutCameraImage *request,
                                          common::Empty *) override {
        return status_of(service_.submit_image(request->session_uuid()));
    }
    grpc::Status submit_egomotion_observation(grpc::ServerContext *, const egodriver::RolloutEgoTrajectory *request,
                                              common::Empty *) override {
        std::vector<AlpasimPose> poses;
        poses.reserve(static_cast<size_t>(request->trajectory().poses_size()));
        for (const common::PoseAtTime &pose : request->trajectory().poses()) {
            const common::Vec3 &v = pose.pose().vec();
            const common::Quat &q = pose.pose().quat();
            poses.push_back(AlpasimPose{.timestamp_us = static_cast<int64_t>(pose.timestamp_us()),
                                        .position = {v.x(), v.y(), v.z()},
                                        .quaternion_wxyz = {q.w(), q.x(), q.y(), q.z()}});
        }
        std::vector<AlpasimDynamicState> states;
        states.reserve(static_cast<size_t>(request->dynamic_states_size()));
        for (const common::DynamicState &state : request->dynamic_states()) {
            const common::Vec3 &linear = state.linear_velocity();
            const common::Vec3 &angular = state.angular_velocity();
            states.push_back(AlpasimDynamicState{.linear_velocity = {linear.x(), linear.y(), linear.z()},
                                                 .angular_velocity = {angular.x(), angular.y(), angular.z()}});
        }
        return status_of(service_.submit_egomotion(request->session_uuid(), poses, states));
    }
    grpc::Status submit_route(grpc::ServerContext *, const egodriver::RouteRequest *request, common::Empty *) override {
        // _route_waypoints_from_proto, _route_timestamp_us: the float32 fields as doubles (the teacher reads x and y)
        AlpasimRouteMessage route;
        route.timestamp_us = static_cast<int64_t>(request->route().timestamp_us());
        route.waypoints_xy.reserve(static_cast<size_t>(request->route().waypoints_size()));
        for (const common::Vec3 &waypoint : request->route().waypoints()) {
            route.waypoints_xy.push_back({waypoint.x(), waypoint.y()});
        }
        return status_of(service_.submit_route(request->session_uuid(), std::move(route)));
    }
    grpc::Status submit_recording_ground_truth(grpc::ServerContext *, const egodriver::GroundTruthRequest *request,
                                               common::Empty *) override {
        return status_of(service_.submit_ground_truth(request->session_uuid()));
    }
    grpc::Status drive(grpc::ServerContext *, const egodriver::DriveRequest *request,
                       egodriver::DriveResponse *response) override {
        std::vector<AlpasimActorObservation> actors;
        actors.reserve(static_cast<size_t>(request->actor_states_size()));
        for (const egodriver::DriveRequest::ActorState &actor : request->actor_states()) {
            // _actor_observation_from_proto: the box centre, the quaternion's yaw (float32 fields read as doubles)
            const common::Quat &q = actor.pose_local_to_aabb().quat();
            const common::Vec3 &v = actor.pose_local_to_aabb().vec();
            actors.push_back(AlpasimActorObservation{
                .actor_id = actor.actor_id(),
                .x = v.x(),
                .y = v.y(),
                .z = v.z(),
                .yaw = alpasim_quaternion_yaw(q.w(), q.x(), q.y(), q.z()),
                .length = actor.aabb().size_x(),
                .width = actor.aabb().size_y(),
                .height = actor.aabb().size_z(),
                .label = actor.actor_label(),
            });
        }
        auto command = service_.drive(request->session_uuid(), static_cast<int64_t>(request->time_now_us()),
                                      std::move(actors));
        if (!command) return grpc::Status(grpc::StatusCode::UNKNOWN, command.error());
        // drive_response_from_policy_output: only the direct control (float fields)
        controller::DirectControl *control = response->mutable_direct_control();
        control->set_front_wheel_steering_angle_rad(static_cast<float>(command->steering_rad));
        control->set_longitudinal_acceleration_mps2(static_cast<float>(command->accel_mps2));
        return grpc::Status::OK;
    }
    grpc::Status get_version(grpc::ServerContext *, const common::Empty *, common::VersionId *version) override {
        version->set_version_id("spc-alpasim-egodriver");
        version->set_git_hash("unknown");
        return grpc::Status::OK;
    }

  private:
    AlpasimService &service_;
};

// uuid4().hex: 32 lowercase hex digits of 128 random bits with the version (4) and variant (10) bits.
std::string session_uuid() {
    static std::random_device device;
    static std::mutex mutex;
    std::array<uint8_t, 16> bytes{};
    {
        const std::lock_guard lock(mutex);
        for (size_t i = 0; i < bytes.size(); i += 4) {
            const uint32_t value = device();
            for (size_t k = 0; k < 4; ++k) bytes[i + k] = static_cast<uint8_t>(value >> (8 * k));
        }
    }
    bytes[6] = static_cast<uint8_t>((bytes[6] & 0x0f) | 0x40);
    bytes[8] = static_cast<uint8_t>((bytes[8] & 0x3f) | 0x80);
    std::string text;
    for (const uint8_t byte : bytes) text += std::format("{:02x}", byte);
    return text;
}

std::chrono::system_clock::time_point deadline_in(double seconds) {
    return std::chrono::system_clock::now() +
           std::chrono::duration_cast<std::chrono::system_clock::duration>(std::chrono::duration<double>(seconds));
}

std::string grpc_error(std::string_view call, const grpc::Status &status) {
    return std::format("{}: gRPC {} {}", call, static_cast<int>(status.error_code()), status.error_message());
}

// subprocess.run([...], check=True) with this process's environment and working folder.
std::expected<void, std::string> run_checked(const std::vector<std::string> &argv) {
    std::vector<char *> pointers;
    for (const std::string &arg : argv) pointers.push_back(const_cast<char *>(arg.c_str()));
    pointers.push_back(nullptr);
    pid_t pid = 0;
    if (const int error = posix_spawnp(&pid, pointers[0], nullptr, nullptr, pointers.data(), environ); error != 0) {
        return std::unexpected(std::format("starting {}: {}", argv[0], std::strerror(error)));
    }
    int status = 0;
    while (waitpid(pid, &status, 0) < 0) {
        if (errno != EINTR) return std::unexpected(std::format("waiting for {}: {}", argv[0], std::strerror(errno)));
    }
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        return std::unexpected(std::format("Command '{}' returned non-zero exit status {}", argv[0],
                                           WIFEXITED(status) ? WEXITSTATUS(status) : -WTERMSIG(status)));
    }
    return {};
}

struct OpenedRuntime {
    std::shared_ptr<grpc::Channel> channel;
    std::unique_ptr<RuntimeService::Stub> stub;
    std::vector<std::string> scene_ids;
};

// open_runtime
std::expected<OpenedRuntime, std::string> open_runtime(const AlpasimEvaluationSettings &settings) {
    grpc::ChannelArguments arguments;
    arguments.SetMaxSendMessageSize(256 * 1024 * 1024);
    arguments.SetMaxReceiveMessageSize(256 * 1024 * 1024);
    OpenedRuntime opened;
    opened.channel = grpc::CreateCustomChannel(settings.runtime_target, grpc::InsecureChannelCredentials(), arguments);
    if (!opened.channel->WaitForConnected(deadline_in(settings.startup_timeout_s))) {
        return std::unexpected(std::format("the AlpaSim runtime at {} did not become ready within {} s",
                                           settings.runtime_target, settings.startup_timeout_s));
    }
    opened.stub = RuntimeService::NewStub(opened.channel);
    grpc::ClientContext context;
    context.set_deadline(deadline_in(settings.startup_timeout_s));
    RuntimeInfo info;
    if (const grpc::Status status = opened.stub->get_runtime_info(&context, common::Empty(), &info); !status.ok()) {
        return std::unexpected(grpc_error("get_runtime_info", status));
    }
    for (const SceneInfo &scene : info.scenes()) opened.scene_ids.push_back(scene.scene_id());
    if (opened.scene_ids.empty()) return std::unexpected("AlpaSim reported no scenes to evaluate");
    if (!settings.scene_ids.empty()) {
        const std::set<std::string> wanted(settings.scene_ids.begin(), settings.scene_ids.end());
        const std::set<std::string> available(opened.scene_ids.begin(), opened.scene_ids.end());
        std::vector<std::string> missing;
        for (const std::string &scene : wanted) {
            if (!available.contains(scene)) missing.push_back(scene);
        }
        if (!missing.empty()) {
            std::string list;
            for (const std::string &scene : missing) list += (list.empty() ? "'" : ", '") + scene + "'";
            return std::unexpected(std::format("Scenes not available in the AlpaSim runtime: [{}]", list));
        }
        std::erase_if(opened.scene_ids, [&wanted](const std::string &scene) { return !wanted.contains(scene); });
    }
    const int capacity = static_cast<int>(info.max_supported_concurrent_rollouts());
    if (settings.parallel > capacity) {
        return std::unexpected(std::format("Requested {} parallel scenes, but this AlpaSim runtime supports at most {}",
                                           settings.parallel, capacity));
    }
    return opened;
}

struct BatchResult {
    std::vector<AlpasimSceneSummary> rollouts;
    std::vector<AlpasimFailedScene> failures;
};

// run_scene_batch
std::expected<BatchResult, std::string> run_scene_batch(RuntimeService::Stub &stub, AlpasimService &service, int driver_port,
                                                        const std::vector<std::string> &batch,
                                                        const std::vector<std::string> &uuids, double timeout_s) {
    SimulationRequest request;
    SimulationRequest::DriverAddress *driver = request.add_available_drivers();
    driver->set_ip("localhost");
    driver->set_port(static_cast<uint32_t>(driver_port));
    request.set_n_concurrent_per_driver(static_cast<uint32_t>(batch.size()));
    for (size_t k = 0; k < batch.size(); ++k) {
        RolloutSpec *spec = request.add_rollout_specs();
        spec->set_scenario_id(batch[k]);
        spec->set_nr_rollouts(1);
        spec->add_session_uuids(uuids[k]);
    }
    auto discard_all = [&service, &uuids] {
        for (const std::string &uuid : uuids) service.discard_session(uuid);
    };
    grpc::ClientContext context;
    context.set_deadline(deadline_in(timeout_s));
    SimulationReturn result;
    if (const grpc::Status status = stub.simulate(&context, request, &result); !status.ok()) {
        discard_all();
        return std::unexpected(grpc_error("simulate", status));
    }
    if (static_cast<size_t>(result.rollout_returns_size()) != batch.size()) {
        discard_all();
        return std::unexpected(std::format("AlpaSim returned an unexpected number of rollouts: {} != {}",
                                           result.rollout_returns_size(), batch.size()));
    }
    BatchResult out;
    for (size_t k = 0; k < batch.size(); ++k) {
        const SimulationReturn::RolloutReturn &rollout = result.rollout_returns(static_cast<int>(k));
        if (rollout.rollout_uuid() != uuids[k]) {
            discard_all();
            return std::unexpected(std::format("AlpaSim returned a rollout in an unexpected order: '{}' != '{}'",
                                               rollout.rollout_uuid(), uuids[k]));
        }
        if (!rollout.success()) {
            out.failures.push_back({batch[k], uuids[k], rollout.error()});
            service.discard_session(uuids[k]);
            continue;
        }
        const std::optional<AlpasimSessionRecord> record = service.pop_record(uuids[k]);
        if (!record) {
            discard_all();
            return std::unexpected(std::format("no driver record for the finished session '{}'", uuids[k]));
        }
        AlpasimSceneSummary summary{.scene_id = batch[k],
                                    .session_uuid = uuids[k],
                                    .num_steps = record->num_steps,
                                    .num_executed_poses = record->num_executed_poses,
                                    .metrics = {}};
        const std::map<std::string, double> metrics(rollout.aggregated_metrics().begin(), rollout.aggregated_metrics().end());
        summary.metrics.assign(metrics.begin(), metrics.end());
        out.rollouts.push_back(std::move(summary));
    }
    if (!out.failures.empty()) {
        std::string first;
        for (size_t k = 0; k < out.failures.size() && k < 3; ++k) {
            first += std::format("{}{}: {}", k > 0 ? "; " : "", out.failures[k].scene_id, out.failures[k].error);
        }
        std::fprintf(stderr, "Dropped %zu of %zu rollouts: %s\n", out.failures.size(), batch.size(), first.c_str());
    }
    if (out.rollouts.empty()) {
        std::string first;
        for (size_t k = 0; k < out.failures.size() && k < 3; ++k) {
            first += std::format("{}{}: {}", k > 0 ? "; " : "", out.failures[k].scene_id, out.failures[k].error);
        }
        return std::unexpected("every rollout in the batch failed: " + first);
    }
    return out;
}

}  // namespace

struct AlpasimDriverServer::Impl {
    std::unique_ptr<EgodriverService> service;
    std::unique_ptr<grpc::Server> server;
    int port = 0;
};

AlpasimDriverServer::AlpasimDriverServer(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
AlpasimDriverServer::~AlpasimDriverServer() { stop(0.0); }

std::expected<std::unique_ptr<AlpasimDriverServer>, std::string> AlpasimDriverServer::start(AlpasimService &service,
                                                                                         int max_concurrent_rollouts) {
    auto impl = std::make_unique<Impl>();
    impl->service = std::make_unique<EgodriverService>(service);
    grpc::ServerBuilder builder;
    builder.AddListeningPort("localhost:0", grpc::InsecureServerCredentials(), &impl->port);
    builder.RegisterService(impl->service.get());
    grpc::ResourceQuota quota("spc_alpasim_driver");
    quota.SetMaxThreads(2 * max_concurrent_rollouts + 2 + 2);  // the reference's pool, and the server's own pollers
    builder.SetResourceQuota(quota);
    impl->server = builder.BuildAndStart();
    if (!impl->server || impl->port == 0) return std::unexpected("the egodriver server could not listen on localhost");
    return std::unique_ptr<AlpasimDriverServer>(new AlpasimDriverServer(std::move(impl)));
}

int AlpasimDriverServer::port() const { return impl_->port; }

void AlpasimDriverServer::stop(double grace_s) {
    if (!impl_->server) return;
    impl_->server->Shutdown(deadline_in(grace_s));
    impl_->server->Wait();
    impl_->server.reset();
}

std::expected<AlpasimEvaluation, std::string> alpasim_run_evaluation(AlpasimService &service, AlpasimDriverServer &server,
                                                                     const AlpasimEvaluationSettings &settings) {
    AlpasimEvaluation evaluation;
    const std::string evaluation_path = (fs::path(settings.run_dir) / "evaluation.yaml").string();
    const std::string summary_path = (fs::path(settings.wizard_dir) / "aggregate" / "results-summary.json").string();
    auto finish = [&](std::expected<void, std::string> outcome) -> std::expected<AlpasimEvaluation, std::string> {
        if (auto written = alpasim_write_evaluation(evaluation_path, evaluation); !written && outcome) {
            outcome = std::unexpected(written.error());
        }
        if (!settings.results_path.empty()) {
            auto text = alpasim_results_text(evaluation, summary_path);
            if (text) {
                if (std::FILE *file = std::fopen(settings.results_path.c_str(), "w")) {
                    std::fputs(text->c_str(), file);
                    std::fclose(file);
                    std::fputs(("\n" + *text).c_str(), stdout);
                }
            } else if (outcome) {
                outcome = std::unexpected(text.error());
            }
        }
        if (!outcome) return std::unexpected(outcome.error());
        return evaluation;
    };
    auto runtime = open_runtime(settings);
    if (!runtime) return finish(std::unexpected(runtime.error()));
    std::fprintf(stderr, "Evaluating up to %d scenes concurrently (selected scenes=%zu)\n", settings.parallel,
                 runtime->scene_ids.size());
    if (auto written = alpasim_write_evaluation(evaluation_path, evaluation); !written) return std::unexpected(written.error());
    const std::vector<std::string> &scenes = runtime->scene_ids;
    for (size_t start = 0; start < scenes.size(); start += static_cast<size_t>(settings.parallel)) {
        const std::vector<std::string> batch(scenes.begin() + static_cast<std::ptrdiff_t>(start),
                                             scenes.begin() + static_cast<std::ptrdiff_t>(std::min(
                                                                  scenes.size(), start + static_cast<size_t>(settings.parallel))));
        std::vector<std::string> uuids;
        for (const std::string &scene : batch) {
            uuids.push_back(session_uuid());
            service.assign_scene(uuids.back(), scene);
        }
        auto result = run_scene_batch(*runtime->stub, service, server.port(), batch, uuids, settings.simulation_timeout_s);
        if (!result) return finish(std::unexpected(result.error()));
        evaluation.failed_scenes.insert(evaluation.failed_scenes.end(), result->failures.begin(), result->failures.end());
        if (auto written = alpasim_write_evaluation(evaluation_path, evaluation); !written) return std::unexpected(written.error());
        for (AlpasimSceneSummary &rollout : result->rollouts) {
            std::fprintf(stderr, "Scene complete: scene=%s steps=%lld\n", rollout.scene_id.c_str(),
                         static_cast<long long>(rollout.num_steps));
            evaluation.scenes.push_back(std::move(rollout));
            if (auto written = alpasim_write_evaluation(evaluation_path, evaluation); !written) {
                return std::unexpected(written.error());
            }
        }
    }
    // _official_score: AlpaSim's own aggregation, the failed rollouts scored 0
    if (!settings.aggregation_python.empty()) {
        const std::string failed_path = (fs::path(settings.wizard_dir) / "failed_rollouts.json").string();
        if (auto written = alpasim_write_failed_rollouts(failed_path, evaluation.failed_scenes); !written) {
            return finish(std::unexpected(written.error()));
        }
        auto aggregated = run_checked({settings.aggregation_python, "-m", "eval.aggregation.main", "--array_job_dir",
                                       settings.wizard_dir, "--config_path",
                                       (fs::path(settings.wizard_dir) / "eval-config.yaml").string(), "--failed_rollouts",
                                       failed_path});
        if (!aggregated) return finish(std::unexpected(aggregated.error()));
        auto official = alpasim_official_score(summary_path, static_cast<int64_t>(evaluation.failed_scenes.size()));
        if (!official) return finish(std::unexpected(official.error()));
        evaluation.official_score = *official;
        std::fprintf(stderr, "Evaluation complete: score=%.4f over %lld scenes (%lld failed, scored 0) summary=%s\n",
                     official->score, static_cast<long long>(official->num_scored),
                     static_cast<long long>(official->num_failed), evaluation_path.c_str());
    }
    evaluation.complete = true;
    return finish({});
}

std::expected<void, std::string> alpasim_shut_down_runtime(const std::string &runtime_target, double timeout_s) {
    auto channel = grpc::CreateChannel(runtime_target, grpc::InsecureChannelCredentials());
    auto stub = RuntimeService::NewStub(channel);
    grpc::ClientContext context;
    context.set_deadline(deadline_in(timeout_s));
    common::Empty reply;
    if (const grpc::Status status = stub->shut_down(&context, common::Empty(), &reply); !status.ok()) {
        return std::unexpected(grpc_error("shut_down", status));
    }
    return {};
}

}  // namespace spc
