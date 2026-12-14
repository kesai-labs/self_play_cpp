// The trainer with extensions.log_replay (log-replay workers beside the self-play workers; not in the reference) on
// test_trainer.cpp's tiny configuration and a scenario store packed from the fixtures of tests/replay:
//   - the rows of a rollout and what counts as a step: the step counter, the lines' step and the schedules stay
//     self-play's, the replay rows are collected and trained on, and the log_replay/* metrics describe them;
//   - a run is reproducible bit for bit, in every collection mode, and resumes;
//   - env.human_pose_reward: the reward at the human's pose and the value head's own columns for it train reproducibly,
//     its metrics are the replay workers' alone;
//   - off means off: the option's other settings change nothing while extensions.log_replay is false;
//   - what the trainer says at its start, and that a store or weights that do not fit end the start with the reason;
//   - two ranks under mpirun (where the build has MPI): replay workers on every rank, the ranks stay in sync.
// What the replay workers compute is tests/env/test_env_pool_replay.cpp's and tests/replay/test_replay_tape.cpp's.
#include "comm/comm.hpp"
#include "io/safetensors.hpp"
#include "ppo/trainer.hpp"
#include "sim/sim_api.h"
#include "tests/harness/test_harness.hpp"
#include "tests/replay/replay_store_test_util.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <sys/wait.h>
#include <utility>
#include <vector>

namespace {

using namespace spc;
namespace fs = std::filesystem;

// test_trainer.cpp's tiny configuration: 2 workers x 64 agents x 16 steps = 2048 self-play transitions per epoch,
// minibatches of 512, a 64-wide policy, the eight evaluation maps.
constexpr const char *TINY_OVERRIDES[] = {
    "vec.num_envs=2", "env.num_agents=64", "env.map_dir=maps/carla", "env.num_maps=8",
    "env.scenario_length=40", "env.init_step_min_horizon=20", "train.bptt_horizon=16",
    "train.minibatch_size=512", "train.max_minibatch_size=512", "train.checkpoint_interval=2",
    "policy.ego_input_size=64", "policy.partner_input_size=64", "policy.lane_input_size=64",
    "policy.boundary_input_size=64", "policy.traffic_control_input_size=64", "policy.context_input_size=64",
    "policy.backbone_hidden_size=64", "policy.actor_hidden_size=64", "policy.critic_hidden_size=64",
    "runtime.measure_tensor_core_peak=false", "runtime.pin_workers=false",
};
constexpr int64_t kSelfPlayRows = 2 * 64 * 16;  // per epoch

// The reference's design and training data as overrides (config_set_reference_design, config_set_reference_data), for
// the binary's command line.
constexpr const char *REFERENCE_OVERRIDES[] = {
    "policy.backbone_activation=gelu", "policy.fp32_heads=true",         "train.tf32=false",
    "extensions.encoder_norm=layer_norm", "extensions.shared_network=false", "extensions.fp8_emulation=disabled",
    "extensions.fp8_kernels=emulated", "extensions.log_replay=false", "extensions.red_light_rule=lines",
    "env.brake_limit_random_max_mps2=null", "env.accel_scale_random_max=null", "env.wreck_clear_share=0",
    "env.steer_limit_random_max_rad=null", "env.lateral_limit_random_max_mps2=null",
    "env.grip_circle=false", "env.rear_axle_random_max_ratio=null", "env.understeer_random_max_s2pm2=null",
    "env.steer_lag_random_max_s=null", "env.accel_lag_random_max_s=null", "env.steer_offset_random_max_rad=null",
    "env.obs_measured_motion=false", "extensions.truncation_value_max=null",
};

// The store of the tests above the simulator: four NuRec scenes (dataset nurec) and two synthetic scenarios
// (dataset synthetic), tapes of 67 frames at the tiny configuration's step of 0.3 s.
const replay_test::Packed &training_store() {
    static const replay_test::Packed packed = replay_test::pack_training_store("trainer_store");
    return packed;
}

// The log-replay settings for that store: one replay worker beside the one self-play worker of each of the two env
// batches (the collectors' batches of the tiny configuration are one worker), so as many replay rows as self-play
// rows.
std::string log_replay_overrides(const char *ratio = "1") {
    return std::format("extensions.log_replay=true extensions.log_replay_store_dir='{}' extensions.log_replay_ratio={} "
                       "extensions.log_replay_dataset_weights=nurec=1,synthetic=1",
                       training_store().directory, ratio);
}

// The tiny configuration with the reference's design and training data: without log replay, red lights by line.
TrainerConfig tiny_config(const std::string &data_dir) {
    TrainerConfig config;
    config_set_reference_design(config);
    config_set_reference_data(config);
    for (const char *override_text : TINY_OVERRIDES) {
        ConfigResult result = config_apply_override(config, override_text);
        if (!result) test::note(result.error());
        REQUIRE(result.has_value());
    }
    config.train.data_dir = data_dir;
    config.run_name = fs::path(data_dir).filename().string();
    REQUIRE(config_validate(config).has_value());
    return config;
}

// The same with log replay on the test store.
TrainerConfig replay_config(const std::string &data_dir, double ratio = 1.0) {
    TrainerConfig config = tiny_config(data_dir);
    config.extensions.log_replay = true;
    config.extensions.log_replay_store_dir = training_store().directory;
    config.extensions.log_replay_ratio = ratio;
    config.extensions.log_replay_dataset_weights = "nurec=1,synthetic=1";
    REQUIRE(config_validate(config).has_value());
    return config;
}

std::string fresh_dir(const char *name) {
    fs::path path = fs::path(SPC_REPO_ROOT) / "build" / "test_scratch" / name;
    fs::remove_all(path);
    return path.string();
}

// The file's bytes; empty when it cannot be read.
std::string file_text(const std::string &path) {
    std::ifstream file(path, std::ios::binary);
    std::stringstream buffer;
    buffer << file.rdbuf();
    return buffer.str();
}

void run(TrainerConfig config, int epochs) {
    setenv("SPC_RESOURCE_ROOT", SPC_REPO_ROOT, 1);  // maps/carla is relative to this repository
    config.train.stop_after_epochs = epochs;
    Comm comm;
    CHECK_EQ(trainer_run(config, comm), 0);
}

std::vector<std::string> lines_of(const std::string &text) {
    std::vector<std::string> lines;
    std::stringstream stream(text);
    for (std::string line; std::getline(stream, line);) lines.push_back(line);
    return lines;
}

bool has_key(const std::string &line, std::string_view key) {
    return line.find(std::format("\"{}\":", key)) != std::string::npos;
}

// The number behind "key": in a line of metrics.jsonl; the test case ends when the line has no such key.
double number_of(const std::string &line, std::string_view key) {
    const std::string quoted = std::format("\"{}\":", key);
    const size_t at = line.find(quoted);
    if (at == std::string::npos) test::note(std::format("no {} in: {}", key, line.substr(0, 200)));
    REQUIRE(at != std::string::npos);
    return std::stod(line.substr(at + quoted.size()));
}

std::string metadata_value(const SafetensorsFile &file, std::string_view key) {
    for (const auto &[metadata_key, value] : file.metadata) {
        if (metadata_key == key) return value;
    }
    return {};
}

#ifdef SPC_TRAIN_BINARY
struct BinaryRun {
    int exit_code;
    std::string output;
};

// The trainer binary on the tiny configuration with the reference's design and training data for one epoch, with its
// output.
BinaryRun run_trainer_binary(const std::string &data_dir, const std::string &extra_overrides) {
    std::string command = std::format("SPC_RESOURCE_ROOT='{}' '{}' train", SPC_REPO_ROOT, SPC_TRAIN_BINARY);
    for (const char *override_text : REFERENCE_OVERRIDES) command += std::format(" {}", override_text);
    for (const char *override_text : TINY_OVERRIDES) command += std::format(" {}", override_text);
    const std::string log_path = data_dir + "_binary.log";
    command += std::format(" train.data_dir='{}' run_name={} train.stop_after_epochs=1 {} > '{}' 2>&1", data_dir,
                           fs::path(data_dir).filename().string(), extra_overrides, log_path);
    const int status = std::system(command.c_str());
    return BinaryRun{WIFEXITED(status) ? WEXITSTATUS(status) : -1, file_text(log_path)};
}
#endif

}  // namespace

TEST_CASE(replay_workers_per_env_batch_follow_the_ratio_and_are_at_least_one) {
    TrainerConfig config;
    config.extensions.log_replay = false;
    for (int workers_per_batch : {1, 8, 16, 64}) {
        CHECK_EQ(trainer_replay_workers_per_batch(config, workers_per_batch), 0);
    }
    config.extensions.log_replay = true;
    // the default ratio, 75 B replay steps beside 300 B self-play steps: 4 beside the 16 of a production batch
    CHECK_EQ(trainer_replay_workers_per_batch(config, 16), 4);
    CHECK_EQ(trainer_replay_workers_per_batch(config, 8), 2);
    CHECK_EQ(trainer_replay_workers_per_batch(config, 64), 16);
    CHECK_EQ(trainer_replay_workers_per_batch(config, 6), 2);   // 1.5: rounded half away from zero
    CHECK_EQ(trainer_replay_workers_per_batch(config, 5), 1);   // 1.25
    CHECK_EQ(trainer_replay_workers_per_batch(config, 1), 1);   // 0.25: at least one
    config.extensions.log_replay_ratio = 1.0;
    CHECK_EQ(trainer_replay_workers_per_batch(config, 16), 16);
    config.extensions.log_replay_ratio = 0.01;
    CHECK_EQ(trainer_replay_workers_per_batch(config, 16), 1);
    config.extensions.log_replay_ratio = 2.5;
    CHECK_EQ(trainer_replay_workers_per_batch(config, 2), 5);
}

// Three epochs with as many replay rows as self-play rows. A line's step and SPS count both, and so do the budget
// and the schedules (user, 2026-12-09); the replay rows are in the update and in metrics of their own.
TEST_CASE(replay_rows_train_beside_the_self_play_rows_and_count_as_steps) {
    const std::string dir = fresh_dir("trainer_replay"), again_dir = fresh_dir("trainer_replay_again");
    // a budget of ten epochs: the rows of both kinds
    const auto with_budget = [](TrainerConfig config, int64_t total_timesteps) {
        config.train.total_timesteps = total_timesteps;
        return config;
    };
    run(with_budget(replay_config(dir), 10 * 2 * kSelfPlayRows), 3);
    run(with_budget(replay_config(again_dir), 10 * 2 * kSelfPlayRows), 3);

    // the state's counters: the self-play rows, and the replay rows beside them
    auto state = safetensors_read(dir + "/trainer_state.safetensors");
    REQUIRE(state.has_value());
    CHECK_EQ(metadata_value(*state, "epoch"), "3");
    CHECK_EQ(metadata_value(*state, "global_step"), std::to_string(3 * kSelfPlayRows));
    CHECK_EQ(metadata_value(*state, "replay_step"), std::to_string(3 * kSelfPlayRows));
    const std::vector<std::string> lines = lines_of(file_text(dir + "/metrics.jsonl"));
    REQUIRE(lines.size() == 3u);
    bool any_masked_row = false;
    for (size_t epoch = 0; epoch < lines.size(); ++epoch) {
        const std::string &line = lines[epoch];
        const double epochs_done = static_cast<double>(epoch + 1);
        // one replay row per self-play row: the step is all rows, and the line says how many are the replay workers'
        CHECK_EQ(number_of(line, "step"), epochs_done * static_cast<double>(2 * kSelfPlayRows));
        CHECK_EQ(number_of(line, "log_replay/agent_steps"), epochs_done * static_cast<double>(kSelfPlayRows));
        CHECK(number_of(line, "log_replay/SPS") > 0.0);
        // both SPS are rows over the same seconds, and the replay rows are half of all rows
        CHECK_NEAR(number_of(line, "log_replay/SPS") / number_of(line, "SPS"), 0.5, 1e-9);
        // what the update saw of the replay rows: an ego has mask 0 only in the rows between its episode's end and
        // the next one's first step, the filter keeps some of the others, and self-play's rows are kept too
        const double masked = number_of(line, "log_replay/masked_fraction");
        CHECK(masked >= 0.0 && masked < 0.9);
        any_masked_row |= masked > 0.0;
        const double kept = number_of(line, "log_replay/kept_fraction");
        CHECK(kept > 0.0 && kept <= 1.0);
        const double share = number_of(line, "log_replay/kept_share");
        CHECK(share > 0.0 && share < 1.0);
        // every scenario of the store has an agent beside the ego
        CHECK(number_of(line, "log_replay/replayed_agents") > 0.0);
        // every replay step read its replayed agents from the tape (sim/replay_tape.h, "The lean step"): the
        // simulator's fast paths run and no evaluation metrics are on
        CHECK_EQ(number_of(line, "log_replay/lean_step_fraction"),
                 sim_fast_observations_available() != 0 ? 1.0 : 0.0);
        CHECK(has_key(line, "log_replay/route_end_rate"));
        CHECK(has_key(line, "losses/kept_fraction"));                     // over all rows, as without log replay
        // total/episode_return is the mean over the episodes of both kinds that ended in the window: between the two
        // returns, and the one kind's own where the other ended no episode
        const bool self_play_ended = has_key(line, "environment/episode_return");
        const bool replay_ended = has_key(line, "log_replay/episode_return");
        CHECK_EQ(has_key(line, "total/episode_return"), self_play_ended || replay_ended);
        if (self_play_ended && replay_ended) {
            const double self_play_return = number_of(line, "environment/episode_return");
            const double replay_return = number_of(line, "log_replay/episode_return");
            const double total_return = number_of(line, "total/episode_return");
            CHECK(total_return >= std::min(self_play_return, replay_return) - 1e-9);
            CHECK(total_return <= std::max(self_play_return, replay_return) + 1e-9);
        } else if (self_play_ended || replay_ended) {
            CHECK_EQ(number_of(line, "total/episode_return"),
                     number_of(line, self_play_ended ? "environment/episode_return" : "log_replay/episode_return"));
        }
    }
    // 128 egos under an untrained policy for 48 steps, first episodes of 20 to 66 steps: episodes ended, which masks
    // rows and brings the replay workers' own environment metrics, and the return over both kinds
    CHECK(any_masked_row);
    for (const char *key : {"log_replay/score", "log_replay/collision_rate", "log_replay/offroad_rate",
                            "log_replay/episode_length", "log_replay/episode_return", "total/episode_return"}) {
        bool found = false;
        for (const std::string &line : lines) found |= has_key(line, key);
        if (!found) test::note(std::format("no line of metrics.jsonl has {}", key));
        CHECK(found);
    }

    // reproducible bit for bit, and another model than the self-play training of the same seed
    const std::string model = file_text(dir + "/final_model.safetensors");
    CHECK(model.size() > 100000);
    CHECK(model == file_text(again_dir + "/final_model.safetensors"));
    // The self-play training with the budget of its rows alone, half of the other's: ten epochs as well, so the
    // same self-play steps and the same learning-rate schedule (the default 375 B with log replay against 300 B
    // without).
    const std::string self_play_dir = fresh_dir("trainer_replay_self_play");
    run(with_budget(tiny_config(self_play_dir), 10 * kSelfPlayRows), 3);
    CHECK(file_text(self_play_dir + "/final_model.safetensors") != model);
    const std::vector<std::string> self_play_lines = lines_of(file_text(self_play_dir + "/metrics.jsonl"));
    REQUIRE(self_play_lines.size() == 3u);
    for (size_t epoch = 0; epoch < 3; ++epoch) {
        CHECK(self_play_lines[epoch].find("log_replay") == std::string::npos);
        // without replay workers the total return is self-play's
        CHECK_EQ(has_key(self_play_lines[epoch], "total/episode_return"),
                 has_key(self_play_lines[epoch], "environment/episode_return"));
        if (has_key(self_play_lines[epoch], "total/episode_return")) {
            CHECK_EQ(number_of(self_play_lines[epoch], "total/episode_return"),
                     number_of(self_play_lines[epoch], "environment/episode_return"));
        }
        CHECK_EQ(number_of(self_play_lines[epoch], "step"),
                 number_of(lines[epoch], "step") - number_of(lines[epoch], "log_replay/agent_steps"));
        CHECK_EQ(number_of(self_play_lines[epoch], "learning_rate"), number_of(lines[epoch], "learning_rate"));
        CHECK(number_of(lines[epoch], "learning_rate") < replay_config(dir).train.learning_rate);  // it anneals
    }
    // with the same budget the self-play training has twice the epochs, and its learning rate falls half as fast
    const std::string same_budget_dir = fresh_dir("trainer_replay_self_play_same_budget");
    run(with_budget(tiny_config(same_budget_dir), 10 * 2 * kSelfPlayRows), 1);
    const std::vector<std::string> same_budget_lines = lines_of(file_text(same_budget_dir + "/metrics.jsonl"));
    REQUIRE(same_budget_lines.size() == 1u);
    CHECK(number_of(same_budget_lines[0], "learning_rate") > number_of(lines[0], "learning_rate"));
}

// train.total_timesteps counts the replay rows (user, 2026-12-09): a budget of three epochs' rows of both kinds is
// reached after three epochs, at which self-play alone has collected half of it. The run's last step is the budget,
// the learning rate has reached the end of its schedule, and the run leaves the mark of a finished run.
TEST_CASE(the_budget_counts_the_replay_rows) {
    const std::string dir = fresh_dir("trainer_replay_budget");
    const int64_t budget = 3 * 2 * kSelfPlayRows;
    TrainerConfig config = replay_config(dir);
    config.train.total_timesteps = budget;
    REQUIRE(config.train.anneal_lr);
    run(config, 10);
    const std::vector<std::string> lines = lines_of(file_text(dir + "/metrics.jsonl"));
    REQUIRE(lines.size() == 3u);
    CHECK_EQ(number_of(lines[2], "step"), static_cast<double>(budget));
    CHECK_EQ(number_of(lines[2], "log_replay/agent_steps"), static_cast<double>(budget / 2));
    // a line's learning rate is the next epoch's: a cosine over three epochs, 0.75 of the first after one and 0 at
    // the end
    CHECK_NEAR(number_of(lines[0], "learning_rate") / config.train.learning_rate, 0.75, 1e-12);
    CHECK_NEAR(number_of(lines[2], "learning_rate") / config.train.learning_rate, 0.0, 1e-12);
    auto state = safetensors_read(dir + "/trainer_state.safetensors");
    REQUIRE(state.has_value());
    CHECK_EQ(metadata_value(*state, "epoch"), "3");
    CHECK_EQ(metadata_value(*state, "global_step"), std::to_string(budget / 2));
    CHECK_EQ(metadata_value(*state, "replay_step"), std::to_string(budget / 2));
    CHECK_EQ(file_text(dir + "/" + TRAINING_FINISHED_FILE_NAME),
             std::format("epoch 3, global step {} of {} (rank 0), final model final_model.safetensors\n", budget, budget));
    // started again, the finished run trains no further epoch
    run(config, 10);
    CHECK_EQ(lines_of(file_text(dir + "/metrics.jsonl")).size(), 3u);
}

// The defaults are run k_0129_1000's settings since 2026-12-07 (AGENTS.md section 4.3): the best configuration's design
// with log replay beside self-play, only starts on the road, the route's end as a truncation, the replay ego's goals 35 to
// 350 m apart, and red lights counted by lane; since 2026-12-08 with a replay ego whose top speed covers its log (run
// k_0151_1000's). They train reproducibly bit for bit; only the store and its datasets' weights are the test's.
TEST_CASE(the_defaults_train_with_log_replay_and_red_lights_by_lane_reproducibly) {
    auto defaults = [](const std::string &dir) {
        TrainerConfig config;
        for (const char *override_text : TINY_OVERRIDES) {
            REQUIRE(config_apply_override(config, override_text).has_value());
        }
        config.extensions.log_replay_store_dir = training_store().directory;
        config.extensions.log_replay_dataset_weights = "nurec=1,synthetic=1";
        config.train.data_dir = dir;
        config.run_name = fs::path(dir).filename().string();
        ConfigResult valid = config_validate(config);
        if (!valid) test::note(valid.error());
        REQUIRE(valid.has_value());
        return config;
    };
    const std::string first_dir = fresh_dir("trainer_replay_defaults_first");
    const std::string second_dir = fresh_dir("trainer_replay_defaults_second");
    run(defaults(first_dir), 2);
    run(defaults(second_dir), 2);
    const std::string model = file_text(first_dir + "/final_model.safetensors");
    CHECK(model.size() > 100000);
    CHECK(model == file_text(second_dir + "/final_model.safetensors"));
    const std::string full_yaml = file_text(first_dir + "/config_full.yaml");
    for (const char *line : {"  shared_network: true\n", "  fp8_kernels: native\n", "  log_replay: true\n",
                             "  log_replay_retire_at_route_end: true\n", "  log_replay_valid_starts_only: true\n",
                             "  log_replay_truncate_at_route_end: true\n", "  log_replay_top_speed_covers_log: true\n",
                             "  log_replay_min_goal_spacing: 35.0\n", "  log_replay_max_goal_spacing: 350.0\n",
                             "  red_light_rule: lanes\n"}) {
        if (full_yaml.find(line) == std::string::npos) test::note(std::format("config_full.yaml has no \"{}\"", line));
        CHECK(full_yaml.find(line) != std::string::npos);
    }
    // the default ratio of 0.25 gives each env batch of one self-play worker one replay worker: as many replay rows
    const std::vector<std::string> lines = lines_of(file_text(first_dir + "/metrics.jsonl"));
    REQUIRE(lines.size() == 2u);
    CHECK_EQ(number_of(lines[1], "step"), 2.0 * static_cast<double>(2 * kSelfPlayRows));
    CHECK_EQ(number_of(lines[1], "log_replay/agent_steps"), 2.0 * static_cast<double>(kSelfPlayRows));
    CHECK(number_of(lines[1], "log_replay/kept_share") > 0.0);
}

// env.human_pose_reward (ours; user, 2026-12-09; sim/README.md "The human's pose in log replay"): the defaults with
// the reward train reproducibly bit for bit. The replay workers' metrics name the reward and the mean share of it an
// ego earned (an untrained policy's ego starts on its log and leaves it, so the share is between 0 and 1); the
// self-play workers, whose agents have no log, have neither. The value head's weight of its own inputs leaves its
// initial 0 in the columns that meet an input (seven with `pose`, one with `flag`) and keeps it in the padding;
// `none` has no such tensor and still trains another model than the defaults, by the reward alone. A relaunch
// continues with the same layout.
TEST_CASE(the_human_pose_reward_trains_reproducibly_with_each_kind_of_value_head_columns) {
    auto with_reward = [](const std::string &dir, const char *inputs) {  // inputs null: the defaults, no reward
        TrainerConfig config;
        for (const char *override_text : TINY_OVERRIDES) {
            REQUIRE(config_apply_override(config, override_text).has_value());
        }
        if (inputs != nullptr) {
            REQUIRE(config_apply_override(config, "env.human_pose_reward=0.02").has_value());
            REQUIRE(config_apply_override(config, std::format("env.human_pose_critic_inputs={}", inputs)).has_value());
        }
        config.extensions.log_replay_store_dir = training_store().directory;
        config.extensions.log_replay_dataset_weights = "nurec=1,synthetic=1";
        config.train.data_dir = dir;
        config.run_name = fs::path(dir).filename().string();
        ConfigResult valid = config_validate(config);
        if (!valid) test::note(valid.error());
        REQUIRE(valid.has_value());
        return config;
    };
    const std::string pose_dir = fresh_dir("trainer_human_pose"), again_dir = fresh_dir("trainer_human_pose_again");
    const std::string flag_dir = fresh_dir("trainer_human_pose_flag"), none_dir = fresh_dir("trainer_human_pose_none");
    const std::string plain_dir = fresh_dir("trainer_human_pose_off");
    run(with_reward(pose_dir, "pose"), 3);
    run(with_reward(again_dir, "pose"), 3);
    run(with_reward(flag_dir, "flag"), 3);
    run(with_reward(none_dir, "none"), 3);
    run(with_reward(plain_dir, nullptr), 3);
    const std::string model = file_text(pose_dir + "/final_model.safetensors");
    CHECK(model.size() > 100000);
    CHECK(model == file_text(again_dir + "/final_model.safetensors"));
    const std::string full_yaml = file_text(pose_dir + "/config_full.yaml");
    for (const char *line : {"  human_pose_reward: 0.02\n", "  human_pose_reward_radius_m: 2.0\n",
                             "  human_pose_reward_along_radius_m: 2.0\n", "  human_pose_critic_inputs: pose\n",
                             "  shared_network: true\n", "  log_replay: true\n"}) {
        if (full_yaml.find(line) == std::string::npos) test::note(std::format("config_full.yaml has no \"{}\"", line));
        CHECK(full_yaml.find(line) != std::string::npos);
    }

    // the metrics: the replay workers' alone, and none in a run without the reward
    for (const std::string &dir : {pose_dir, flag_dir, none_dir}) {
        const std::vector<std::string> lines = lines_of(file_text(dir + "/metrics.jsonl"));
        REQUIRE(lines.size() == 3u);
        int with_share = 0;
        for (const std::string &line : lines) {
            CHECK(line.find("environment/human_pose_share") == std::string::npos);
            CHECK(line.find("environment/reward_components/human_pose") == std::string::npos);
            if (!has_key(line, "log_replay/human_pose_share")) continue;
            ++with_share;
            const double share = number_of(line, "log_replay/human_pose_share");
            const double reward = number_of(line, "log_replay/reward_components/human_pose");
            const double length = number_of(line, "log_replay/episode_length");
            CHECK(share > 0.0 && share < 1.0);
            // the episodes' mean reward against their mean length times their mean share: equal for episodes of one
            // length, and never more than the whole rate for the longest episode (66 steps of 0.3 s)
            CHECK(reward > 0.0 && reward <= 0.02 * 0.3 * 66.0);
            test::note(std::format("{}: a replay ego earned {:.4f} per episode of {:.1f} steps, mean share {:.3f}",
                                   fs::path(dir).filename().string(), reward, length, share));
        }
        CHECK(with_share > 0);
    }
    CHECK(file_text(plain_dir + "/metrics.jsonl").find("human_pose") == std::string::npos);

    // the value head's weight of its own inputs
    for (const auto &[dir, columns] : {std::pair{pose_dir, 7}, std::pair{flag_dir, 1}}) {
        auto file = safetensors_read(dir + "/final_model.safetensors");
        REQUIRE(file.has_value());
        const TensorEntry *weight = file->find("critic_head.value_inputs.weight");
        REQUIRE(weight != nullptr);
        REQUIRE(weight->shape.size() == 2u);
        CHECK_EQ(weight->shape[0], int64_t{64});  // policy.critic_hidden_size of the tiny configuration
        const int64_t pad = weight->shape[1];
        CHECK_EQ(pad, int64_t{8});  // the columns, padded for the kernel (policy.hpp, critic_input_pad)
        const std::span<const float> values = tensor_entry_as_span<float>(*weight, "F32");
        REQUIRE(static_cast<int64_t>(values.size()) == 64 * pad);
        std::vector<int> moved(static_cast<size_t>(pad), 0);
        bool finite_values = true;
        for (int64_t row = 0; row < 64; ++row) {
            for (int64_t column = 0; column < pad; ++column) {
                const float value = values[static_cast<size_t>(row * pad + column)];
                finite_values = finite_values && std::isfinite(value);
                moved[static_cast<size_t>(column)] += value != 0.0f;
            }
        }
        CHECK(finite_values);
        for (int64_t column = 0; column < pad; ++column) {
            if (column < columns) {
                CHECK(moved[static_cast<size_t>(column)] > 0);
            } else {
                CHECK_EQ(moved[static_cast<size_t>(column)], 0);  // the padding meets no input
            }
        }
    }
    auto none = safetensors_read(none_dir + "/final_model.safetensors");
    REQUIRE(none.has_value());
    CHECK(none->find("critic_head.value_inputs.weight") == nullptr);
    const std::string plain_model = file_text(plain_dir + "/final_model.safetensors");
    CHECK(plain_model.size() == file_text(none_dir + "/final_model.safetensors").size());
    CHECK(plain_model != file_text(none_dir + "/final_model.safetensors"));
    CHECK(file_text(flag_dir + "/final_model.safetensors") != model);

    // a relaunch continues with the same layout (its episodes start anew, so it is not the run of 3 epochs)
    const std::string resume_dir = fresh_dir("trainer_human_pose_resume");
    run(with_reward(resume_dir, "pose"), 2);
    const std::string model_before = file_text(resume_dir + "/final_model.safetensors");
    run(with_reward(resume_dir, "pose"), 1);
    auto state = safetensors_read(resume_dir + "/trainer_state.safetensors");
    REQUIRE(state.has_value());
    CHECK_EQ(metadata_value(*state, "epoch"), "3");
    CHECK(file_text(resume_dir + "/final_model.safetensors") != model_before);
    auto resumed = safetensors_read(resume_dir + "/final_model.safetensors");
    REQUIRE(resumed.has_value());
    CHECK(resumed->find("critic_head.value_inputs.weight") != nullptr);
}

// Off means off: while extensions.log_replay is false its other settings are not read, whatever they say.
TEST_CASE(the_other_log_replay_settings_change_nothing_while_the_option_is_off) {
    const std::string plain_dir = fresh_dir("trainer_replay_off_plain"), odd_dir = fresh_dir("trainer_replay_off_odd");
    run(tiny_config(plain_dir), 2);
    TrainerConfig odd = tiny_config(odd_dir);
    odd.extensions.log_replay_store_dir = "/nonexistent/store";
    odd.extensions.log_replay_ratio = 3.0;
    odd.extensions.log_replay_dataset_weights = "no such dataset";
    odd.extensions.log_replay_top_speed_covers_log = false;
    REQUIRE(config_validate(odd).has_value());
    run(odd, 2);
    CHECK(file_text(plain_dir + "/final_model.safetensors") == file_text(odd_dir + "/final_model.safetensors"));
    const std::vector<std::string> plain = lines_of(file_text(plain_dir + "/metrics.jsonl"));
    const std::vector<std::string> other = lines_of(file_text(odd_dir + "/metrics.jsonl"));
    REQUIRE(plain.size() == 2u && other.size() == 2u);
    for (size_t epoch = 0; epoch < 2; ++epoch) {
        CHECK(other[epoch].find("log_replay") == std::string::npos);
        for (const char *key : {"losses/policy_loss", "losses/value_loss", "losses/entropy", "losses/kept_fraction"}) {
            CHECK_EQ(number_of(plain[epoch], key), number_of(other[epoch], key));
        }
    }
}

// The collectors and the driver collect the same rows with replay workers too (test_trainer.cpp,
// every_collection_mode_trains_the_same_model): the trained models are identical byte for byte.
TEST_CASE(every_collection_mode_trains_the_same_model_with_replay_workers) {
    struct Variant {
        const char *name;
        Collection collection;
        std::vector<const char *> overrides;
    };
    const std::vector<Variant> variants = {
        {"trainer_replay_driver", Collection::driver, {}},
        {"trainer_replay_collectors", Collection::collectors, {}},
        {"trainer_replay_collectors_strict", Collection::collectors,
         {"runtime.collector_gpu_slots=1", "runtime.collector_lead_steps=0"}},
        {"trainer_replay_collectors_profiled", Collection::collectors, {"runtime.profile_interval_epochs=1"}},
    };
    // four self-play workers in batches of one and of two, with half as many replay workers (at least one per batch)
    for (const char *workers_per_batch : {"1", "2"}) {
        std::vector<std::string> models;
        for (const Variant &variant : variants) {
            TrainerConfig config = replay_config(fresh_dir(variant.name), 0.5);
            REQUIRE(config_apply_override(config, "vec.num_envs=4").has_value());
            REQUIRE(config_apply_override(config, std::string("vec.batch_size=") + workers_per_batch).has_value());
            config.runtime.collection = variant.collection;
            for (const char *text : variant.overrides) REQUIRE(config_apply_override(config, text).has_value());
            REQUIRE(config_validate(config).has_value());
            run(config, 3);
            models.push_back(file_text(config.train.data_dir + "/final_model.safetensors"));
            CHECK(models.back().size() > 100000);
            const std::vector<std::string> lines = lines_of(file_text(config.train.data_dir + "/metrics.jsonl"));
            REQUIRE(lines.size() == 3u);
            // batches of one: a replay worker each, 4 beside 4; batches of two: one beside two, 2 beside 4
            const double replay_per_self_play = workers_per_batch[0] == '1' ? 1.0 : 0.5;
            CHECK_EQ(number_of(lines[2], "step"), (1.0 + replay_per_self_play) * 3.0 * 4 * 64 * 16);
            CHECK_EQ(number_of(lines[2], "log_replay/agent_steps"), replay_per_self_play * 3.0 * 4 * 64 * 16);
        }
        for (size_t variant_idx = 1; variant_idx < variants.size(); ++variant_idx) {
            if (models[variant_idx] != models[0]) {
                test::note(std::format("batch size {}: {} differs from the driver", workers_per_batch,
                                       variants[variant_idx].name));
            }
            CHECK(models[variant_idx] == models[0]);
        }
    }
}

// A relaunch continues the run: the counters go on, self-play's and the replay rows', and the replay workers train
// again.
TEST_CASE(a_relaunched_run_with_log_replay_resumes) {
    const std::string dir = fresh_dir("trainer_replay_resume");
    run(replay_config(dir), 2);
    const std::string model_before = file_text(dir + "/final_model.safetensors");
    run(replay_config(dir), 1);
    auto after = safetensors_read(dir + "/trainer_state.safetensors");
    REQUIRE(after.has_value());
    CHECK_EQ(metadata_value(*after, "epoch"), "3");
    CHECK_EQ(metadata_value(*after, "global_step"), std::to_string(3 * kSelfPlayRows));
    CHECK_EQ(metadata_value(*after, "replay_step"), std::to_string(3 * kSelfPlayRows));
    const std::vector<std::string> lines = lines_of(file_text(dir + "/metrics.jsonl"));
    REQUIRE(lines.size() == 3u);
    CHECK_EQ(number_of(lines[2], "step"), 3.0 * static_cast<double>(2 * kSelfPlayRows));
    CHECK_EQ(number_of(lines[2], "log_replay/agent_steps"), 3.0 * static_cast<double>(kSelfPlayRows));
    CHECK(file_text(dir + "/final_model.safetensors") != model_before);
    // A self-play run's state continues with log replay, and the other way round: the option is not in the state,
    // the replay rows collected so far are. The step goes on by the rows of each epoch, so it never falls: one
    // epoch of self-play, one with as many replay rows beside it, one of self-play again.
    const std::string mixed_dir = fresh_dir("trainer_replay_resume_mixed");
    run(tiny_config(mixed_dir), 1);
    run(replay_config(mixed_dir), 1);
    run(tiny_config(mixed_dir), 1);
    auto mixed = safetensors_read(mixed_dir + "/trainer_state.safetensors");
    REQUIRE(mixed.has_value());
    CHECK_EQ(metadata_value(*mixed, "global_step"), std::to_string(3 * kSelfPlayRows));
    CHECK_EQ(metadata_value(*mixed, "replay_step"), std::to_string(kSelfPlayRows));
    const std::vector<std::string> mixed_lines = lines_of(file_text(mixed_dir + "/metrics.jsonl"));
    REQUIRE(mixed_lines.size() == 3u);
    CHECK(mixed_lines[0].find("log_replay") == std::string::npos);
    CHECK(has_key(mixed_lines[1], "log_replay/SPS"));
    CHECK(mixed_lines[2].find("log_replay") == std::string::npos);
    CHECK_EQ(number_of(mixed_lines[0], "step"), 1.0 * static_cast<double>(kSelfPlayRows));
    CHECK_EQ(number_of(mixed_lines[1], "step"), 3.0 * static_cast<double>(kSelfPlayRows));
    CHECK_EQ(number_of(mixed_lines[1], "log_replay/agent_steps"), 1.0 * static_cast<double>(kSelfPlayRows));
    // the third part trains no replay rows, and its line still counts the second part's
    CHECK_EQ(number_of(mixed_lines[2], "step"), 4.0 * static_cast<double>(kSelfPlayRows));
}

// A trainer state from before 2026-12-09 does not record the replay rows behind it. The run continues with the count
// its settings give: as many replay rows per self-play step as they collect, here one.
TEST_CASE(a_state_without_the_replay_rows_continues_with_the_count_of_its_settings) {
    const std::string dir = fresh_dir("trainer_replay_resume_older_state");
    run(replay_config(dir), 2);
    const std::string state_path = dir + "/trainer_state.safetensors";
    auto state = safetensors_read(state_path);
    REQUIRE(state.has_value());
    std::vector<std::pair<std::string, std::string>> older_metadata;
    for (const auto &[key, value] : state->metadata) {
        if (key != "replay_step") older_metadata.emplace_back(key, value);
    }
    REQUIRE(older_metadata.size() + 1 == state->metadata.size());
    REQUIRE(safetensors_write(state_path, state->tensors, older_metadata).has_value());
    run(replay_config(dir), 1);
    auto after = safetensors_read(state_path);
    REQUIRE(after.has_value());
    CHECK_EQ(metadata_value(*after, "global_step"), std::to_string(3 * kSelfPlayRows));
    CHECK_EQ(metadata_value(*after, "replay_step"), std::to_string(3 * kSelfPlayRows));
    const std::vector<std::string> lines = lines_of(file_text(dir + "/metrics.jsonl"));
    REQUIRE(lines.size() == 3u);
    CHECK_EQ(number_of(lines[2], "step"), 3.0 * static_cast<double>(2 * kSelfPlayRows));
    CHECK_EQ(number_of(lines[2], "log_replay/agent_steps"), 3.0 * static_cast<double>(kSelfPlayRows));
}

#ifdef SPC_TRAIN_BINARY
TEST_CASE(a_run_says_what_its_replay_workers_are_and_refuses_a_store_or_weights_that_do_not_fit) {
    // with the defaults' goal spacing and, the reference's training data having red lights by line, the defaults' rule
    const BinaryRun with_replay =
        run_trainer_binary(fresh_dir("trainer_replay_says"), log_replay_overrides() + " extensions.red_light_rule=lanes");
    if (with_replay.exit_code != 0) test::note(with_replay.output);
    REQUIRE(with_replay.exit_code == 0);
    const auto has = [](const BinaryRun &binary_run, std::string_view text) {
        if (binary_run.output.find(text) == std::string::npos) {
            test::note(std::format("the output has no \"{}\":\n{}", text, binary_run.output));
            return false;
        }
        return true;
    };
    // the rank's line: the store, the datasets' shares, the episodes, the goals, the workers
    CHECK(has(with_replay, std::format("rank 0: log replay: store {}: 6 scenarios on 5 maps; episodes: nurec 50.0 % (4 "
                                       "scenarios), synthetic 50.0 % (2 scenarios); 66 steps of 0.3 s; the goal at a "
                                       "route's end: ends the episode as the log's end "
                                       "does, unpaid; starts: on the road only; goals 35 to 350 m apart; red lights: by "
                                       "lane; the ego's top speed allows what its log drives; 2 tape workers, 1 per batch "
                                       "of 1 self-play workers\n",
                                       training_store().store_path)));
    // what opening the store took
    CHECK(has(with_replay, "rank 0: log replay: the store's 0.0"));
    CHECK(has(with_replay, " s, its 5 maps loaded in "));
    // the rollout's line and the replay workers' beside it
    CHECK(has(with_replay, "rollout: 2 workers x 64 agents x 16 steps = 2048 transitions per epoch and rank"));
    CHECK(has(with_replay, "log replay: 2 replay workers x 64 single-ego scenarios x 16 steps = 2048 more transitions "
                           "per epoch and rank, 1 replay workers beside the 1 self-play workers of an env batch (1.000 "
                           "replay steps per self-play step; extensions.log_replay_ratio 1)"));
    // the epoch's line counts every row, the replay workers' 2,048 with self-play's 2,048
    CHECK(has(with_replay, "epoch      1 | steps     4.1K |"));
    const BinaryRun without = run_trainer_binary(fresh_dir("trainer_replay_says_nothing"), "");
    REQUIRE(without.exit_code == 0);
    CHECK(without.output.find("log replay") == std::string::npos);
    CHECK(has(without, "epoch      1 | steps     2.0K |"));

    // no store there, weights for datasets the store does not have, a ratio that is not positive
    const BinaryRun no_store = run_trainer_binary(
        fresh_dir("trainer_replay_no_store"),
        "extensions.log_replay=true extensions.log_replay_store_dir=/nonexistent/log_replay_store");
    CHECK(no_store.exit_code != 0);
    CHECK(has(no_store, "creating the environments: log-replay store: "));
    CHECK(has(no_store, "/nonexistent/log_replay_store/store.bin"));
    const BinaryRun default_weights = run_trainer_binary(
        fresh_dir("trainer_replay_default_weights"),
        std::format("extensions.log_replay=true extensions.log_replay_store_dir='{}'", training_store().directory));
    CHECK(default_weights.exit_code != 0);
    CHECK(has(default_weights, "creating the environments: log-replay dataset weights \"nuplan=0.9,nurec=0.1\": the "
                               "store has no dataset \"nuplan\"; the store's datasets: nurec (4 scenarios), synthetic "
                               "(2 scenarios)"));
    const BinaryRun no_ratio = run_trainer_binary(fresh_dir("trainer_replay_no_ratio"),
                                                  log_replay_overrides("0"));
    CHECK(no_ratio.exit_code != 0);
    CHECK(has(no_ratio, "extensions.log_replay_ratio"));
}
#endif

#if defined(SPC_TRAIN_BINARY) && defined(SPC_MPIEXEC)
// Two ranks of the trainer under mpirun, sharing this machine's GPU as in test_multi_rank.cpp, with the defaults'
// design: every rank has replay workers of its own on the one store, the ranks' parameters stay equal through
// updates whose kept rows differ per rank, and the log_replay/* metrics pool both ranks.
TEST_CASE(two_ranks_train_with_log_replay_and_stay_in_sync) {
    const std::string directory = fresh_dir("trainer_replay_two_ranks");
    fs::create_directories(directory);
    const std::string log_path = directory + "/mpirun.log";
    // --oversubscribe: inside a one-task Slurm job mpirun sees a single slot
    std::string command = std::format("SPC_COMM_GPU_REDUCE=host SPC_RESOURCE_ROOT='{}' SPC_MPI_INIT_TIMEOUT_SECONDS=60 "
                                      "'{}' -n 2 --bind-to none --oversubscribe '{}' train",
                                      SPC_REPO_ROOT, SPC_MPIEXEC, SPC_TRAIN_BINARY);
    for (const char *override_text : TINY_OVERRIDES) command += std::format(" {}", override_text);
    command += std::format(" train.stop_after_epochs=3 train.data_dir='{}/run' run_name=trainer_replay_two_ranks {} "
                           "> '{}' 2>&1",
                           directory, log_replay_overrides(), log_path);
    int exit_code = -1;
    std::string output;
    // exit code 75: Open MPI's start-up did not finish in time (src/comm/README.md); it is safe to try again
    for (int attempt = 0; attempt < 3; ++attempt) {
        const int status = std::system(command.c_str());
        exit_code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
        output = file_text(log_path);
        if (exit_code != 75) break;
    }
    if (exit_code != 0) test::note(output);
    REQUIRE(exit_code == 0);
    CHECK(output.find("the ranks' parameters differ") == std::string::npos);
    CHECK(output.find("epoch      3") != std::string::npos);
    for (const char *rank : {"rank 0", "rank 1"}) {
        const std::string line = std::format("{}: log replay: store {}: 6 scenarios on 5 maps;", rank,
                                             training_store().store_path);
        if (output.find(line) == std::string::npos) test::note(std::format("the output has no \"{}\"", line));
        CHECK(output.find(line) != std::string::npos);
    }
    // the root's lines: both ranks' self-play steps and as many replay rows, the step counting both
    const std::vector<std::string> lines = lines_of(file_text(directory + "/run/metrics.jsonl"));
    REQUIRE(lines.size() == 3u);
    for (size_t epoch = 0; epoch < lines.size(); ++epoch) {
        const double steps = 2.0 * static_cast<double>(epoch + 1) * static_cast<double>(kSelfPlayRows);
        CHECK_EQ(number_of(lines[epoch], "step"), 2.0 * steps);
        CHECK_EQ(number_of(lines[epoch], "log_replay/agent_steps"), steps);
        CHECK_NEAR(number_of(lines[epoch], "log_replay/SPS") / number_of(lines[epoch], "SPS"), 0.5, 1e-9);
        const double share = number_of(lines[epoch], "log_replay/kept_share");
        CHECK(share > 0.0 && share < 1.0);
    }
}
#endif
