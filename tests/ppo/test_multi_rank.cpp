// Two ranks of the real trainer under mpirun, sharing this machine's GPU (SPC_COMM_GPU_REDUCE=host: the GPU buffers
// are reduced through MPI, because NCCL needs one GPU per rank). Covers what a single process cannot: the MPI
// start-up, the reductions between ranks, and the check that ends a run whose ranks hold different parameters.
// The NCCL path itself is exercised by the cluster runs (tools/cluster_train.sbatch).
#include "tests/harness/test_harness.hpp"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <sys/wait.h>

namespace {

namespace fs = std::filesystem;

std::string read_file(const fs::path &path) {
    std::ifstream file(path, std::ios::binary);
    std::stringstream buffer;
    buffer << file.rdbuf();
    return buffer.str();
}

struct RunResult {
    int exit_code;
    std::string output;
};

// The reference's design (config_set_reference_design's seven settings; the defaults are the best configuration since
// 2026-12-01), from which the design tests below walk to this trainer's options.
constexpr const char *REFERENCE_DESIGN =
    "policy.backbone_activation=gelu policy.fp32_heads=true train.tf32=false extensions.encoder_norm=layer_norm "
    "extensions.shared_network=false extensions.fp8_emulation=disabled extensions.fp8_kernels=emulated";
// The reference's training data and world (config_set_reference_data's fifteen settings), self-play only: the defaults
// train with log replay since 2026-12-07, which test_trainer_log_replay.cpp runs on two ranks.
constexpr const char *REFERENCE_DATA =
    "extensions.log_replay=false extensions.red_light_rule=lines env.brake_limit_random_max_mps2=null "
    "env.accel_scale_random_max=null env.wreck_clear_share=0 env.steer_limit_random_max_rad=null "
    "env.lateral_limit_random_max_mps2=null env.grip_circle=false "
    "env.rear_axle_random_max_ratio=null env.understeer_random_max_s2pm2=null env.steer_lag_random_max_s=null "
    "env.accel_lag_random_max_s=null env.steer_offset_random_max_rad=null env.obs_measured_motion=false "
    "extensions.truncation_value_max=null";

// The tiny configuration of test_trainer.cpp. extra_environment: "NAME=value " pairs in front of the command;
// extra_overrides: further "section.key=value" arguments, after REFERENCE_DESIGN and REFERENCE_DATA unless
// reference_design is false (then the defaults' design and red-light rule, without log replay). --oversubscribe: inside
// a one-task Slurm job mpirun sees a single slot.
RunResult run_two_ranks(const std::string &name, const std::string &extra_environment, int epochs,
                        const std::string &extra_overrides = "", bool reference_design = true) {
    fs::path directory = fs::path(SPC_REPO_ROOT) / "build" / "test_scratch" / name;
    fs::remove_all(directory);
    fs::create_directories(directory);
    fs::path log_path = directory / "mpirun.log";
    std::string command = std::format(
        "{}SPC_COMM_GPU_REDUCE=host SPC_RESOURCE_ROOT='{}' SPC_MPI_INIT_TIMEOUT_SECONDS=60 '{}' -n 2 --bind-to none --oversubscribe "
        "'{}' train vec.num_envs=2 env.num_agents=64 env.map_dir=maps/carla env.num_maps=8 "
        "env.scenario_length=40 env.init_step_min_horizon=20 train.bptt_horizon=16 train.minibatch_size=512 "
        "train.max_minibatch_size=512 train.checkpoint_interval=2 policy.ego_input_size=64 "
        "policy.partner_input_size=64 policy.lane_input_size=64 policy.boundary_input_size=64 "
        "policy.traffic_control_input_size=64 policy.context_input_size=64 policy.backbone_hidden_size=64 "
        "policy.actor_hidden_size=64 policy.critic_hidden_size=64 runtime.measure_tensor_core_peak=false "
        "runtime.pin_workers=false train.stop_after_epochs={} train.data_dir='{}' run_name={} {} {} > '{}' 2>&1",
        extra_environment, SPC_REPO_ROOT, SPC_MPIEXEC, SPC_TRAIN_BINARY, epochs, (directory / "run").string(), name,
        reference_design ? std::format("{} {}", REFERENCE_DESIGN, REFERENCE_DATA) : "extensions.log_replay=false",
        extra_overrides, log_path.string());
    RunResult result{};
    // exit code 75: Open MPI's start-up did not finish in time (src/comm/README.md); it is safe to try again
    for (int attempt = 0; attempt < 3; ++attempt) {
        int status = std::system(command.c_str());
        result.exit_code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
        result.output = read_file(log_path);
        if (result.exit_code != 75) break;
    }
    return result;
}

}  // namespace

// The defaults (the best configuration: the shared second design with bf16 heads, native FP8 and Muon) on two ranks.
TEST_CASE(two_ranks_train_and_stay_in_sync) {
    RunResult result = run_two_ranks("multi_rank_ok", "", 3, "", false);
    if (result.exit_code != 0) test::note(result.output);
    REQUIRE(result.exit_code == 0);
    CHECK(result.output.find("(relu trunk, rms_norm encoders, bfloat16 heads, one backbone shared by actor and "
                             "critic)") != std::string::npos);
    CHECK(result.output.find("optimizer: Muon on the ") != std::string::npos);
    CHECK(result.output.find("the ranks' parameters differ") == std::string::npos);
    CHECK(result.output.find("epoch      3") != std::string::npos);
    // every rank reports its own mean rollout time at the end (three epochs: two rollouts after the first)
    for (const char *rank : {"rank 0", "rank 1"}) {
        const size_t line = result.output.find(std::string(rank) + ": a rollout took ");
        CHECK(line != std::string::npos);
        if (line == std::string::npos) continue;
        CHECK(result.output.find("s on average (2 rollouts, the first one not counted)", line) != std::string::npos);
        // runtime.worker_executors is on by default and these workers are not pinned: every rank says what it runs
        CHECK(result.output.find(std::string(rank) + ": the env workers are not pinned, so each of the 2 runs on a "
                                                     "thread of its own") != std::string::npos);
    }
    fs::path run = fs::path(SPC_REPO_ROOT) / "build" / "test_scratch" / "multi_rank_ok" / "run";
    CHECK(fs::exists(run / "final_model.safetensors"));
    CHECK(fs::exists(run / "trainer_state.safetensors"));
}

TEST_CASE(two_ranks_train_the_second_network_design_and_stay_in_sync) {
    // ReLU trunk and RMSNorm encoders: the ranks' parameters are compared after every epoch, so this also says that
    // the design's products and kernels give the same bits in two processes.
    RunResult result = run_two_ranks("multi_rank_design2", "", 3,
                                     "policy.backbone_activation=relu extensions.encoder_norm=rms_norm");
    if (result.exit_code != 0) test::note(result.output);
    REQUIRE(result.exit_code == 0);
    CHECK(result.output.find("(relu trunk, rms_norm encoders, float32 heads, a backbone each for actor and critic)") !=
          std::string::npos);
    CHECK(result.output.find("epoch      3") != std::string::npos);
    CHECK(result.output.find("the ranks' parameters differ") == std::string::npos);
    fs::path run = fs::path(SPC_REPO_ROOT) / "build" / "test_scratch" / "multi_rank_design2" / "run";
    CHECK(fs::exists(run / "final_model.safetensors"));
}

TEST_CASE(two_ranks_train_the_second_design_with_bf16_heads_and_stay_in_sync) {
    // policy.fp32_heads=false on top of it: the heads' products and their gradients in two processes
    RunResult result =
        run_two_ranks("multi_rank_bf16_heads", "", 3,
                      "policy.backbone_activation=relu extensions.encoder_norm=rms_norm policy.fp32_heads=false "
                      "train.tf32=true");
    if (result.exit_code != 0) test::note(result.output);
    REQUIRE(result.exit_code == 0);
    CHECK(result.output.find("(relu trunk, rms_norm encoders, bfloat16 heads, a backbone each for actor and critic)") !=
          std::string::npos);
    CHECK(result.output.find("epoch      3") != std::string::npos);
    CHECK(result.output.find("the ranks' parameters differ") == std::string::npos);
    fs::path run = fs::path(SPC_REPO_ROOT) / "build" / "test_scratch" / "multi_rank_bf16_heads" / "run";
    CHECK(fs::exists(run / "final_model.safetensors"));
}

TEST_CASE(two_ranks_train_a_shared_network_and_stay_in_sync) {
    // extensions.shared_network=true on top of it: one backbone pass per rank for both heads. The reduction of the
    // trunk's and the heads' gradients between the ranks starts inside the backward pass, as soon as the pass has
    // left the trunk, and that of the encoders' follows at the optimizer step (ppo_update.cpp); with the overlap
    // setting off everything is reduced at once there. The host reduction adds the ranks' values in one order
    // whatever the split, so with and without the setting the model must be the same file.
    const std::string design = "policy.backbone_activation=relu extensions.encoder_norm=rms_norm policy.fp32_heads=false "
                               "train.tf32=true extensions.shared_network=true";
    RunResult result = run_two_ranks("multi_rank_shared", "", 3, design);
    if (result.exit_code != 0) test::note(result.output);
    REQUIRE(result.exit_code == 0);
    CHECK(result.output.find("(relu trunk, rms_norm encoders, bfloat16 heads, one backbone shared by actor and critic)") !=
          std::string::npos);
    CHECK(result.output.find("epoch      3") != std::string::npos);
    CHECK(result.output.find("the ranks' parameters differ") == std::string::npos);
    fs::path run = fs::path(SPC_REPO_ROOT) / "build" / "test_scratch" / "multi_rank_shared" / "run";
    REQUIRE(fs::exists(run / "final_model.safetensors"));
    const std::string model = read_file(run / "final_model.safetensors");
    CHECK(model.find("actor_backbone.") != std::string::npos);
    CHECK(model.find("critic_backbone.") == std::string::npos);  // the file's header names every tensor
    // the rollout times over the ranks: fastest <= mean <= slowest, and the slowest rank is one of the two
    std::istringstream metric_lines(read_file(run / "metrics.jsonl"));
    int metric_line_count = 0;
    for (std::string line; std::getline(metric_lines, line); ++metric_line_count) {
        auto number = [&](const std::string &key) {
            const size_t at = line.find("\"" + key + "\":");
            REQUIRE(at != std::string::npos);
            return std::stod(line.substr(at + key.size() + 3));
        };
        const double mean = number("profile/rollout_seconds");
        const double slowest = number("profile/rollout_seconds_slowest_rank");
        const double fastest = number("profile/rollout_seconds_fastest_rank");
        const double slowest_rank = number("profile/rollout_slowest_rank");
        CHECK(fastest > 0.0);
        CHECK(fastest <= mean + 2e-6);  // the two extremes are rounded to microseconds
        CHECK(mean <= slowest + 2e-6);
        CHECK(slowest_rank == 0.0 || slowest_rank == 1.0);
    }
    CHECK_EQ(metric_line_count, 3);
    CHECK(model.find("\"design.shared_network\":\"true\"") != std::string::npos);

    RunResult single = run_two_ranks("multi_rank_shared_single_reduce", "", 3,
                                     design + " runtime.overlap_gradient_allreduce=false");
    if (single.exit_code != 0) test::note(single.output);
    REQUIRE(single.exit_code == 0);
    fs::path single_run = fs::path(SPC_REPO_ROOT) / "build" / "test_scratch" / "multi_rank_shared_single_reduce" / "run";
    CHECK(read_file(single_run / "final_model.safetensors") == model);
}

TEST_CASE(a_run_whose_ranks_hold_different_parameters_is_ended) {
    // rank 1 changes one parameter before the check that follows the second epoch
    RunResult result = run_two_ranks("multi_rank_desync", "SPC_TEST_DESYNC_EPOCH=2 ", 4);
    CHECK(result.exit_code != 0);
    if (result.output.find("the ranks' parameters differ after epoch 2") == std::string::npos) test::note(result.output);
    CHECK(result.output.find("the ranks' parameters differ after epoch 2") != std::string::npos);
    CHECK(result.output.find("epoch      3") == std::string::npos);
}

// Starting the all-reduce of the actor's gradients before the critic's passes (the default) reduces the same
// values as one all-reduce of everything before the optimizer step: with the host reduction the two give the same
// model bit for bit. (With NCCL the last bits of a sum may depend on how the buffer is split into reductions.)
TEST_CASE(the_overlapped_gradient_reduction_gives_the_same_model_as_a_single_reduction) {
    RunResult overlapped = run_two_ranks("multi_rank_overlap_on", "", 3, "runtime.overlap_gradient_allreduce=true");
    RunResult single = run_two_ranks("multi_rank_overlap_off", "", 3, "runtime.overlap_gradient_allreduce=false");
    if (overlapped.exit_code != 0) test::note(overlapped.output);
    if (single.exit_code != 0) test::note(single.output);
    REQUIRE(overlapped.exit_code == 0);
    REQUIRE(single.exit_code == 0);
    const fs::path scratch = fs::path(SPC_REPO_ROOT) / "build" / "test_scratch";
    const std::string overlapped_model = read_file(scratch / "multi_rank_overlap_on" / "run" / "final_model.safetensors");
    const std::string single_model = read_file(scratch / "multi_rank_overlap_off" / "run" / "final_model.safetensors");
    CHECK(overlapped_model.size() > 100000);
    CHECK(overlapped_model == single_model);
}
