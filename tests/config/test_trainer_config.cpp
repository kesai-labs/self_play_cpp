// Tests of the trainer configuration: defaults, files and overrides load, validation rules. (Until 2026-11-25 two cases
// compared the defaults and their order with the reference's opengigaflow.yaml; the golden configs of
// tests/golden/config keep every default.)
#include "config/trainer_config.hpp"
#include "config/yaml_subset.hpp"
#include "tests/harness/test_harness.hpp"

#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>

namespace {

using namespace spc;

std::map<std::string, std::string> key_values_of(const TrainerConfig &config) {
    std::vector<cfg::KeyValue> key_values;
    cfg::collect_key_values(config, "", key_values);
    std::map<std::string, std::string> by_path;
    for (cfg::KeyValue &key_value : key_values) by_path[key_value.path] = std::move(key_value.value_text);
    return by_path;
}

std::string read_file(const char *path) {
    std::ifstream file(path, std::ios::binary);
    std::stringstream buffer;
    buffer << file.rdbuf();
    return buffer.str();
}

// A configuration small enough for the cross-field rules to hold with few agents.
TrainerConfig small_valid_config() {
    TrainerConfig config;
    config.vec.num_envs = 4;
    config.env.num_agents = 256;
    config.train.bptt_horizon = cfg::AutoOr<int>::of(64);
    config.train.minibatch_size = 16384;
    config.train.max_minibatch_size = 16384;
    return config;
}

// small_valid_config with the reference's design and training data (config_set_reference_design,
// config_set_reference_data): the start of the tests that walk from the reference to this trainer's options, which were
// the defaults' way until 2026-12-01 (the design) and 2026-12-07 (the data).
TrainerConfig small_reference_config() {
    TrainerConfig config = small_valid_config();
    config_set_reference_design(config);
    config_set_reference_data(config);
    return config;
}

// The paths of the settings that differ between two configurations.
std::vector<std::string> differing_keys(const TrainerConfig &first, const TrainerConfig &second) {
    const std::map<std::string, std::string> other = key_values_of(second);
    std::vector<std::string> differing;
    for (const auto &[path, value] : key_values_of(first)) {
        if (other.at(path) != value) differing.push_back(path);
    }
    return differing;
}

bool error_mentions(const ConfigResult &result, std::string_view text) {
    return !result.has_value() && result.error().find(text) != std::string::npos;
}

// A fresh, empty directory under the build tree's scratch area.
std::string scratch_dir(const char *name) {
    std::filesystem::path path = std::filesystem::path(SPC_REPO_ROOT) / "build" / "test_scratch" / name;
    std::filesystem::remove_all(path);
    std::filesystem::create_directories(path);
    return path.string();
}

}  // namespace

TEST_CASE(default_config_is_valid_and_resolves_the_reference_sizes) {
    TrainerConfig config;
    ConfigResult result = config_validate(config);
    if (!result) test::note(result.error());
    REQUIRE(result.has_value());
    ResolvedSizes sizes = config_resolve_sizes(config, 1);
    CHECK_EQ(sizes.worker_count, 128);
    CHECK_EQ(sizes.workers_per_batch, 64);
    CHECK_EQ(sizes.agents_per_worker, 1024);
    CHECK_EQ(sizes.total_agents, (int64_t) 131072);
    CHECK_EQ(sizes.horizon, 128);
    CHECK_EQ(sizes.batch_size, (int64_t) 16777216);
    CHECK_EQ(sizes.minibatch_size, (int64_t) 393216);
    CHECK_EQ(sizes.accumulate_minibatches, 1);
    // without log-replay workers, which config_resolve_sizes leaves to the trainer, every row is self-play's
    CHECK_EQ(sizes.rollout_transitions, (int64_t) 16777216);
    CHECK_EQ(sizes.schedule_epochs, (int64_t) 375000000000 / 16777216);
    // DDP divides total_timesteps by the world size
    ResolvedSizes eight_ranks = config_resolve_sizes(config, 8);
    CHECK_EQ(eight_ranks.rank_total_timesteps, (int64_t) 46875000000);
    CHECK_EQ(eight_ranks.schedule_epochs, (int64_t) 2793);
    // The budget counts the replay workers' rows (since 2026-12-09). With the default ratio, a replay worker for
    // every four self-play workers, a rollout has a quarter more rows, and the default 375 B are the epochs of 300 B
    // without the option, which was the default budget before: 2,235 schedule epochs, the run ends after 2,236.
    config_set_replay_workers(eight_ranks, eight_ranks.workers_per_batch / 4);
    CHECK_EQ(eight_ranks.replay_workers_per_batch, 16);
    CHECK_EQ(eight_ranks.replay_worker_count, 32);
    CHECK_EQ(eight_ranks.replay_agents, (int64_t) 32768);
    CHECK_EQ(eight_ranks.rollout_transitions, (int64_t) 20971520);
    CHECK_EQ(eight_ranks.batch_size, (int64_t) 16777216);
    CHECK_EQ(eight_ranks.schedule_epochs, (int64_t) 2235);
    TrainerConfig self_play_300b = config;
    self_play_300b.train.total_timesteps = 300000000000;
    CHECK_EQ(config_resolve_sizes(self_play_300b, 8).schedule_epochs, (int64_t) 2235);
    // and none again
    config_set_replay_workers(eight_ranks, 0);
    CHECK_EQ(eight_ranks.replay_agents, (int64_t) 0);
    CHECK_EQ(eight_ranks.rollout_transitions, (int64_t) 16777216);
    CHECK_EQ(eight_ranks.schedule_epochs, (int64_t) 2793);
}

// The defaults are this trainer's best configuration since 2026-12-01 (the user: "Make the best config the default"):
// run k_0109_3000's, the Muon study's best (AGENTS.md section 1.3), with run k_0117_3000's 300 B self-play samples
// since 2026-12-04, which with the replay rows of the default log replay are 375 B. config_set_reference_design gives the reference's design, which differs in exactly seven keys and is
// valid too.
TEST_CASE(the_defaults_are_the_best_configuration_and_the_reference_design_is_seven_keys_away) {
    TrainerConfig config;
    CHECK(config.policy.backbone_activation == Activation::relu);
    CHECK(!config.policy.fp32_heads);
    CHECK(config.train.tf32);
    CHECK(config.extensions.encoder_norm == EncoderNormKind::rms_norm);
    CHECK(config.extensions.shared_network);
    CHECK(config.extensions.fp8_emulation == Fp8EmulationKind::all);
    CHECK(config.extensions.fp8_gradient_format == Fp8GradientFormat::e5m2);
    CHECK(config.extensions.fp8_kernels == Fp8KernelsKind::native);
    CHECK(config.extensions.fp8_scaling == Fp8ScalingKind::tensor_sticky);
    CHECK_EQ(config.extensions.muon_momentum, 0.98);
    CHECK_EQ(config.extensions.muon_update_rms, 0.4);
    CHECK(!config.extensions.muon_weight_decay.has_value());
    // The sample budget counts every row since 2026-12-09 (the user: "Can't we rather put total timesteps to
    // 375B?"): the 300 B self-play steps of run k_0117_3000's budget (2026-12-04, the user: "Make the config of this
    // run the default (using 300 B samples)") and the 75 B replay rows the default log replay collects beside them.
    // The reference's recipe has 1 T, which config_set_reference_design leaves alone.
    CHECK_EQ(config.train.total_timesteps, (int64_t) 375000000000);

    TrainerConfig reference;
    config_set_reference_design(reference);
    CHECK(reference.policy.backbone_activation == Activation::gelu);
    CHECK(reference.policy.fp32_heads);
    CHECK(!reference.train.tf32);
    CHECK(reference.extensions.encoder_norm == EncoderNormKind::layer_norm);
    CHECK(!reference.extensions.shared_network);
    CHECK(reference.extensions.fp8_emulation == Fp8EmulationKind::disabled);
    CHECK(reference.extensions.fp8_kernels == Fp8KernelsKind::emulated);
    ConfigResult valid = config_validate(reference);
    if (!valid) test::note(valid.error());
    CHECK(valid.has_value());
    const std::vector<std::string> expected = {"extensions.encoder_norm",  "extensions.fp8_emulation",
                                               "extensions.fp8_kernels",   "extensions.shared_network",
                                               "policy.backbone_activation", "policy.fp32_heads", "train.tf32"};
    CHECK(differing_keys(config, reference) == expected);
}

// Since 2026-12-07 the defaults train run k_0129_1000's data (the user: "k_0129_1000 seems superior to 128 so it can become
// the new default"; before it k_0127_1000's): log replay beside self-play, 90 % nuPlan's train split and 10 % NuRec's, only
// starts on the road, the goal at a route's end as a truncation, the goals 35 to 350 m apart, and red lights counted by lane.
// Since 2026-12-08 with a replay ego whose top speed covers its log, which is run k_0151_1000's data, and since 2026-12-13
// in run k_0163_1000's world (the user: "add the 163 to the default then so that future runs all use this setting"): cars
// that brake at up to 11 m/s^2 and accelerate at up to 7.5 (C_acc 3.0), and three in four wrecks that leave once waited for.
// Since 2026-12-14 with run k_0168_1000's car without env.swerve_jerk_mps3 (the user: "Ok make 168 the default + 163", then
// "Ok revert to the original action space. I guess only by default for now to not brake existing policies but make a note that
// we remove this feature in the future."): nine of the ten car's options, keeping the original 12-action space by default.
// Since the same day a truncation pays at most a value of 30 (extensions.truncation_value_max; the user: "ok add this as default
// to run 170").
// config_set_reference_data gives the reference's, self-play with its red-light check, cars and wrecks, and the critic's whole
// value at a truncation: fifteen keys away, and valid. The simulator's own defaults stay the reference's.
TEST_CASE(the_default_training_data_is_k_0163_1000s_with_k_0168_1000s_car_and_the_references_is_fifteen_keys_away) {
    TrainerConfig config;
    for (const auto &[key, value] : {std::pair{config.env.steer_limit_random_max_rad, 0.85},
                                     std::pair{config.env.lateral_limit_random_max_mps2, 8.0},
                                     std::pair{config.env.rear_axle_random_max_ratio, 0.34},
                                     std::pair{config.env.understeer_random_max_s2pm2, 0.002},
                                     std::pair{config.env.steer_lag_random_max_s, 0.3},
                                     std::pair{config.env.accel_lag_random_max_s, 0.3},
                                     std::pair{config.env.steer_offset_random_max_rad, 0.07}}) {
        CHECK(key.has_value);
        CHECK_EQ(key.value, value);
    }
    CHECK(!config.env.swerve_jerk_mps3.has_value);
    CHECK(config.env.grip_circle && config.env.obs_measured_motion);
    CHECK(config.env.brake_limit_random_max_mps2.has_value);
    CHECK_EQ(config.env.brake_limit_random_max_mps2.value, 11.0);
    CHECK(config.env.accel_scale_random_max.has_value);
    CHECK_EQ(config.env.accel_scale_random_max.value, 3.0);
    CHECK_EQ(config.env.wreck_clear_share, 0.75);
    const SimEnvConfig simulator;
    CHECK(!simulator.brake_limit_random_max_mps2.has_value && !simulator.accel_scale_random_max.has_value);
    CHECK_EQ(simulator.wreck_clear_share, 0.0);
    CHECK(config.extensions.log_replay);
    CHECK_EQ(config.extensions.log_replay_store_dir, "experiments/log_replay_store_nuplan_nurec");
    CHECK_EQ(config.extensions.log_replay_dataset_weights, "nuplan=0.9,nurec=0.1");
    CHECK(config.extensions.log_replay_retire_at_route_end);
    CHECK(config.extensions.log_replay_valid_starts_only);
    CHECK(config.extensions.log_replay_truncate_at_route_end);
    CHECK(config.extensions.log_replay_top_speed_covers_log);
    CHECK_EQ(config.extensions.log_replay_min_goal_spacing, std::optional<double>(35.0));
    CHECK_EQ(config.extensions.log_replay_max_goal_spacing, std::optional<double>(350.0));
    CHECK(config.extensions.red_light_rule == RedLightRule::lanes);
    CHECK_EQ(config.extensions.truncation_value_max, std::optional<double>(30.0));
    TrainerConfig reference = config;
    reference.env.swerve_jerk_mps3 = {true, 15.0};
    config_set_reference_data(reference);
    CHECK(!reference.env.swerve_jerk_mps3.has_value);
    CHECK(!reference.extensions.log_replay);
    CHECK(reference.extensions.red_light_rule == RedLightRule::lines);
    CHECK(!reference.extensions.truncation_value_max.has_value());
    ConfigResult valid = config_validate(reference);
    if (!valid) test::note(valid.error());
    CHECK(valid.has_value());
    const std::vector<std::string> expected = {
        "env.accel_lag_random_max_s",     "env.accel_scale_random_max",      "env.brake_limit_random_max_mps2",
        "env.grip_circle",                "env.lateral_limit_random_max_mps2", "env.obs_measured_motion",
        "env.rear_axle_random_max_ratio", "env.steer_lag_random_max_s",      "env.steer_limit_random_max_rad",
        "env.steer_offset_random_max_rad", "env.understeer_random_max_s2pm2", "env.wreck_clear_share",
        "extensions.log_replay",          "extensions.red_light_rule",       "extensions.truncation_value_max"};
    CHECK(differing_keys(config, reference) == expected);
    // and those twelve env keys are all that a training's env section has beside the simulator's defaults
    reference.env = simulator;
    CHECK(differing_keys(config, reference) == expected);
}

TEST_CASE(accumulation_and_auto_horizon_resolve_like_the_reference) {
    TrainerConfig config = small_valid_config();
    config.train.minibatch_size = 65536;
    config.train.max_minibatch_size = 16384;
    REQUIRE(config_validate(config).has_value());
    ResolvedSizes sizes = config_resolve_sizes(config, 1);
    CHECK_EQ(sizes.minibatch_size, (int64_t) 16384);
    CHECK_EQ(sizes.accumulate_minibatches, 4);
    CHECK_EQ(sizes.optimizer_batch_size, (int64_t) 65536);

    TrainerConfig auto_horizon = small_valid_config();
    auto_horizon.train.bptt_horizon = cfg::AutoOr<int>::automatic();
    auto_horizon.train.batch_size = cfg::AutoOr<int64_t>::of(4 * 256 * 32);
    REQUIRE(config_validate(auto_horizon).has_value());
    CHECK_EQ(config_resolve_sizes(auto_horizon, 1).horizon, 32);
}

TEST_CASE(overrides_use_the_section_key_value_syntax) {
    TrainerConfig config;
    CHECK(config_apply_override(config, "train.learning_rate=0.001").has_value());
    CHECK_EQ(config.train.learning_rate, 0.001);
    CHECK(config_apply_override(config, "vec.num_envs=16").has_value());
    CHECK_EQ(config.vec.num_envs, 16);
    CHECK(config_apply_override(config, "run_name=test_run").has_value());
    CHECK_EQ(config.run_name, "test_run");
    CHECK(config_apply_override(config, "train.stop_after_epochs=8").has_value());
    CHECK(config.train.stop_after_epochs == std::optional<int>(8));
    CHECK(config_apply_override(config, "env.scenario_length=600").has_value());
    CHECK_EQ(config.env.scenario_length, 600);
    CHECK(config_apply_override(config, "train.data_dir=/tmp/a=b").has_value());
    CHECK_EQ(config.train.data_dir, "/tmp/a=b");

    CHECK(error_mentions(config_apply_override(config, "train.learning_rat=0.001"), "unknown setting"));
    CHECK(error_mentions(config_apply_override(config, "train.learning_rate"), "not of the form"));
    CHECK(error_mentions(config_apply_override(config, "train.update_epochs=three"), "not an integer"));
    CHECK(error_mentions(config_apply_override(config, "eval.num_agents=4"), "unknown setting"));
}

TEST_CASE(yaml_output_reads_back_to_the_same_configuration) {
    TrainerConfig config = small_valid_config();
    config.run_name = "run: with # odd chars";
    config.tag = "nightly";
    config.train.vf_clip_coef = 0.2;
    config.train.stop_after_epochs = 3;
    config.runtime.update_chunk_rows = cfg::AutoOr<int>::of(32768);
    config.policy.backbone_activation = Activation::relu;
    config.extensions.encoder_norm = EncoderNormKind::rms_norm;

    TrainerConfig reloaded;
    ConfigResult result = config_load_yaml_text(reloaded, config_to_yaml(config, true), "round trip");
    if (!result) test::note(result.error());
    REQUIRE(result.has_value());
    CHECK(key_values_of(reloaded) == key_values_of(config));

    CHECK(reloaded.extensions.encoder_norm == EncoderNormKind::rms_norm);
    CHECK(config_to_yaml(config, true).find("extensions:\n  encoder_norm: rms_norm\n") != std::string::npos);

    // without this trainer's own sections the text has only keys the reference knows
    std::string reference_yaml = config_to_yaml(config, false);
    CHECK(reference_yaml.find("runtime:") == std::string::npos);
    CHECK(reference_yaml.find("extensions:") == std::string::npos);
    CHECK(reference_yaml.find("backbone_activation: relu") != std::string::npos);
    CHECK(reference_yaml.find("train:") != std::string::npos);
}

// The two files a run directory gets (config.yaml: only keys the reference knows; config_full.yaml: everything),
// for the defaults and four network designs, as files in tests/golden/config/<design>/. They pin every default and
// the writer's text; tools/make_wandb_golden.py reads the same files with PyYAML for the wandb goldens
// (tests/golden/wandb/, eval/tests/spc/test_wandb_config_golden.py and tests/wandb/test_wandb_run_data.cpp). After a
// deliberate change of the writer or of a default, the golden update mode writes them anew (SPC_UPDATE_GOLDENS=1,
// tools/regenerate_goldens.sh, which then also writes the wandb goldens). default_design is the defaults (since
// 2026-12-01 the best configuration: native FP8 on the second design with bf16 heads and a shared network; since
// 2026-12-07 with run k_0127_1000's log replay and red-light rule, since 2026-12-13 in run k_0163_1000's world, since
// 2026-12-14 with run k_0168_1000's car); the four others start from the reference's design
// (config_set_reference_design), have bf16 products and the defaults' training data.
TEST_CASE(the_config_files_of_a_run_are_the_golden_files) {
    struct Design {
        const char *name;
        bool from_reference_design;
        std::vector<const char *> overrides;
    };
    const std::vector<Design> designs = {
        {"default_design", false, {}},
        {"reference_design", true, {}},
        {"second_design", true, {"policy.backbone_activation=relu", "extensions.encoder_norm=rms_norm"}},
        {"second_design_bf16_heads", true,
         {"policy.backbone_activation=relu", "extensions.encoder_norm=rms_norm", "policy.fp32_heads=false", "train.tf32=true"}},
        {"second_design_bf16_heads_shared", true,
         {"policy.backbone_activation=relu", "extensions.encoder_norm=rms_norm", "policy.fp32_heads=false", "train.tf32=true",
          "extensions.shared_network=true"}},
    };
    for (const Design &design : designs) {
        TrainerConfig config;
        if (design.from_reference_design) config_set_reference_design(config);
        for (const char *assignment : design.overrides) REQUIRE(config_apply_override(config, assignment).has_value());
        ConfigResult valid = config_validate(config);
        if (!valid) test::note(valid.error());
        REQUIRE(valid.has_value());
        const std::string directory = std::string(SPC_REPO_ROOT) + "/tests/golden/config/" + design.name;
        for (auto [file_name, include_own_sections] : {std::pair{"config.yaml", false}, std::pair{"config_full.yaml", true}}) {
            const std::string path = directory + "/" + file_name;
            const std::string yaml = config_to_yaml(config, include_own_sections);
            if (test::updating_goldens()) {
                std::filesystem::create_directories(directory);
                test::write_golden_file(path, yaml);
            }
            test::note(path);
            CHECK(read_file(path.c_str()) == yaml);
        }
    }
}

// runtime.even_worker_spread is not in the reference: off by default, and only config_full.yaml carries it.
TEST_CASE(the_even_worker_spread_is_off_by_default_and_an_own_setting) {
    TrainerConfig config;
    CHECK(!config.runtime.even_worker_spread);
    CHECK(config_to_yaml(config, true).find("  even_worker_spread: false\n") != std::string::npos);
    REQUIRE(config_apply_override(config, "runtime.even_worker_spread=true").has_value());
    CHECK(config.runtime.even_worker_spread);
    CHECK(config_to_yaml(config, true).find("  even_worker_spread: true\n") != std::string::npos);
    CHECK(config_to_yaml(config, false).find("even_worker_spread") == std::string::npos);
}

// The red-light rule (extensions.red_light_rule, not in the reference): by lane by default since 2026-12-07, the
// reference's by the name lines, another name refused; only config_full.yaml carries it.
TEST_CASE(the_red_light_rule_is_by_lane_by_default) {
    TrainerConfig config;
    CHECK(config.extensions.red_light_rule == RedLightRule::lanes);
    CHECK(config_to_yaml(config, true).find("  red_light_rule: lanes\n") != std::string::npos);
    CHECK(config_to_yaml(config, false).find("red_light_rule") == std::string::npos);
    ConfigResult applied = config_apply_override(config, "extensions.red_light_rule=lines");
    if (!applied) test::note(applied.error());
    REQUIRE(applied.has_value());
    CHECK(config.extensions.red_light_rule == RedLightRule::lines);
    CHECK(config_validate(config).has_value());
    CHECK(!config_apply_override(config, "extensions.red_light_rule=extended").has_value());
}

// The range of the acceleration limit (env.accel_scale_random_max, ours, 2026-12-11; sim/README.md "The range of the
// acceleration limit"): 3.0 by default since 2026-12-13, null is the reference's C_acc draw; a value is the top of the
// draw, and either is written into both of a run's files. Its range (above 1.5, at most 4) is the env section's check,
// which the trainer runs at its start (env_config_error, tests/env/test_env_config.cpp), not config_validate's.
TEST_CASE(the_range_of_the_acceleration_limit_reaches_3_by_default_and_is_written_into_both_files) {
    TrainerConfig config;
    CHECK(config_to_yaml(config, true).find("  accel_scale_random_max: 3.0\n") != std::string::npos);
    CHECK(config_to_yaml(config, false).find("  accel_scale_random_max: 3.0\n") != std::string::npos);
    REQUIRE(config_apply_override(config, "env.accel_scale_random_max=null").has_value());
    CHECK(!config.env.accel_scale_random_max.has_value);
    ConfigResult valid = config_validate(config);
    if (!valid) test::note(valid.error());
    CHECK(valid.has_value());
    CHECK(config_to_yaml(config, true).find("  accel_scale_random_max: null\n") != std::string::npos);
    REQUIRE(config_apply_override(config, "env.accel_scale_random_max=2.0").has_value());
    CHECK(config.env.accel_scale_random_max.has_value);
    CHECK_EQ(config.env.accel_scale_random_max.value, 2.0);
}

// Wrecks that are cleared (env.wreck_clear_share, ours, 2026-12-13; sim/README.md "Wrecks that are cleared"): 0.75 by
// default, 0 is the reference, whose wrecks stay; either is written into both of a run's files. The env section's check
// keeps it within [0, 1] (tests/env/test_env_config.cpp).
TEST_CASE(three_in_four_wrecks_leave_by_default_and_the_share_is_written_into_both_files) {
    TrainerConfig config;
    CHECK(config_to_yaml(config, true).find("  wreck_clear_share: 0.75\n") != std::string::npos);
    CHECK(config_to_yaml(config, false).find("  wreck_clear_share: 0.75\n") != std::string::npos);
    REQUIRE(config_apply_override(config, "env.wreck_clear_share=0").has_value());
    CHECK_EQ(config.env.wreck_clear_share, 0.0);
    ConfigResult valid = config_validate(config);
    if (!valid) test::note(valid.error());
    CHECK(valid.has_value());
    CHECK(config_to_yaml(config, true).find("  wreck_clear_share: 0.0\n") != std::string::npos);
}

// The comfort term without gas (env.comfort_ignores_gas, ours, 2026-12-14; sim/README.md "Gas and the comfort term"): an
// ablation, off by default for the simulator and for a training; either value is written into both of a run's files.
TEST_CASE(the_comfort_term_counts_gas_by_default_and_the_key_is_written_into_both_files) {
    TrainerConfig config;
    CHECK(!config.env.comfort_ignores_gas && !SimEnvConfig{}.comfort_ignores_gas);
    CHECK(config_to_yaml(config, true).find("  comfort_ignores_gas: false\n") != std::string::npos);
    CHECK(config_to_yaml(config, false).find("  comfort_ignores_gas: false\n") != std::string::npos);
    const TrainerConfig defaults = config;
    REQUIRE(config_apply_override(config, "env.comfort_ignores_gas=true").has_value());
    CHECK(config.env.comfort_ignores_gas);
    ConfigResult valid = config_validate(config);
    if (!valid) test::note(valid.error());
    CHECK(valid.has_value());
    CHECK(differing_keys(config, defaults) == std::vector<std::string>{"env.comfort_ignores_gas"});
    CHECK(config_to_yaml(config, true).find("  comfort_ignores_gas: true\n") != std::string::npos);
    CHECK(config_to_yaml(config, false).find("  comfort_ignores_gas: true\n") != std::string::npos);
    CHECK(!config_apply_override(config, "env.comfort_ignores_gas=gas").has_value());
}

// Log-replay training (extensions.log_replay, user 2026-12-04) is on by default since 2026-12-07 and has ten settings
// of its own, with run k_0129_1000's values as defaults: 75 B replay steps beside 300 B self-play steps, the store of
// the nuPlan train split and NuRec's train scenes at 90 and 10 %, only starts on the road, the goal
// at a route's end ends the episode as a truncation, the goals 35 to 350 m apart. Only config_full.yaml carries them. The sizes
// config_resolve_sizes gives stay the self-play training's: the trainer adds the replay workers'
// (tests/ppo/test_trainer.cpp).
TEST_CASE(log_replay_is_on_by_default_and_has_ten_settings_of_its_own) {
    TrainerConfig config;
    CHECK(config.extensions.log_replay);
    CHECK_EQ(config.extensions.log_replay_store_dir, "experiments/log_replay_store_nuplan_nurec");
    CHECK_EQ(config.extensions.log_replay_ratio, 0.25);
    CHECK_EQ(config.extensions.log_replay_dataset_weights, "nuplan=0.9,nurec=0.1");
    CHECK(config.extensions.log_replay_retire_at_route_end);
    CHECK(config.extensions.log_replay_valid_starts_only);
    CHECK(config.extensions.log_replay_truncate_at_route_end);
    CHECK(config.extensions.log_replay_top_speed_covers_log);
    CHECK_EQ(config.extensions.log_replay_parking_goal_share, 0.0);
    CHECK_EQ(config.extensions.log_replay_min_goal_spacing, std::optional<double>(35.0));
    CHECK_EQ(config.extensions.log_replay_max_goal_spacing, std::optional<double>(350.0));
    const std::string defaults_yaml = config_to_yaml(config, true);
    CHECK(defaults_yaml.find("  log_replay: true\n  log_replay_store_dir: experiments/log_replay_store_nuplan_nurec\n"
                             "  log_replay_ratio: 0.25\n  log_replay_dataset_weights: \"nuplan=0.9,nurec=0.1\"\n"
                             "  log_replay_retire_at_route_end: true\n  log_replay_valid_starts_only: true\n"
                             "  log_replay_truncate_at_route_end: true\n"
                             "  log_replay_top_speed_covers_log: true\n  log_replay_parking_goal_share: 0.0\n"
                             "  log_replay_min_goal_spacing: 35.0\n  log_replay_max_goal_spacing: 350.0\n")
          != std::string::npos);
    CHECK(config_to_yaml(config, false).find("log_replay") == std::string::npos);
    TrainerConfig self_play = config;
    self_play.extensions.log_replay = false;
    const ResolvedSizes sizes = config_resolve_sizes(self_play, 8);
    CHECK_EQ(sizes.replay_workers_per_batch, 0);
    CHECK_EQ(sizes.replay_worker_count, 0);
    CHECK_EQ(sizes.replay_agents, (int64_t) 0);
    CHECK_EQ(sizes.rollout_transitions, sizes.batch_size);
    // the self-play sizes do not move with the option, and its workers are the trainer's to set
    // (config_set_replay_workers)
    const ResolvedSizes with_replay = config_resolve_sizes(config, 8);
    CHECK_EQ(with_replay.batch_size, sizes.batch_size);
    CHECK_EQ(with_replay.schedule_epochs, sizes.schedule_epochs);
    CHECK_EQ(with_replay.rollout_transitions, sizes.batch_size);

    // the overrides, each away from its default; the weights' text has '=' and ',' of its own, null spaces the goals
    // as env does
    for (const char *assignment :
         {"extensions.log_replay=false", "extensions.log_replay_store_dir=/data/a store",
          "extensions.log_replay_ratio=0.5", "extensions.log_replay_dataset_weights=nuplan=0.7, nurec=0.3",
          "extensions.log_replay_retire_at_route_end=false",
          "extensions.log_replay_valid_starts_only=false", "extensions.log_replay_truncate_at_route_end=false",
          "extensions.log_replay_top_speed_covers_log=false", "extensions.log_replay_parking_goal_share=0.2",
          "extensions.log_replay_min_goal_spacing=null", "extensions.log_replay_max_goal_spacing=250"}) {
        ConfigResult applied = config_apply_override(config, assignment);
        if (!applied) test::note(applied.error());
        CHECK(applied.has_value());
    }
    CHECK(!config.extensions.log_replay);
    CHECK_EQ(config.extensions.log_replay_store_dir, "/data/a store");
    CHECK_EQ(config.extensions.log_replay_ratio, 0.5);
    CHECK_EQ(config.extensions.log_replay_dataset_weights, "nuplan=0.7, nurec=0.3");
    CHECK(!config.extensions.log_replay_retire_at_route_end);
    CHECK(!config.extensions.log_replay_valid_starts_only);
    CHECK(!config.extensions.log_replay_truncate_at_route_end);
    CHECK(!config.extensions.log_replay_top_speed_covers_log);
    CHECK_EQ(config.extensions.log_replay_parking_goal_share, 0.2);
    CHECK(!config.extensions.log_replay_min_goal_spacing.has_value());
    CHECK_EQ(config.extensions.log_replay_max_goal_spacing, std::optional<double>(250.0));
    ConfigResult valid = config_validate(config);
    if (!valid) test::note(valid.error());
    CHECK(valid.has_value());

    // the file reads back, with the texts as they are
    TrainerConfig reloaded;
    ConfigResult loaded = config_load_yaml_text(reloaded, config_to_yaml(config, true), "round trip");
    if (!loaded) test::note(loaded.error());
    REQUIRE(loaded.has_value());
    CHECK(key_values_of(reloaded) == key_values_of(config));
    // an empty weights text (every scenario as likely as any other) too
    config.extensions.log_replay_dataset_weights = "";
    CHECK(config_validate(config).has_value());
    // the replay goals' spacing must be a range, a null end being env's (20 or 200 m)
    TrainerConfig spaced;
    spaced.extensions.log_replay_min_goal_spacing = 300.0;
    CHECK(config_validate(spaced).has_value());  // below the default's 350 m
    spaced.extensions.log_replay_max_goal_spacing.reset();
    ConfigResult no_range = config_validate(spaced);
    REQUIRE(!no_range.has_value());
    CHECK(no_range.error().find("extensions.log_replay_min_goal_spacing: 300 m is more than "
                                "extensions.log_replay_max_goal_spacing 200 m") != std::string::npos);
    spaced.extensions.log_replay_max_goal_spacing = 300.0;
    CHECK(config_validate(spaced).has_value());
    spaced.extensions.log_replay_min_goal_spacing.reset();
    spaced.extensions.log_replay_max_goal_spacing = 10.0;
    CHECK(!config_validate(spaced).has_value());  // env's 20 m is more than 10
    spaced.extensions.log_replay_max_goal_spacing = 0.0;
    CHECK(!config_validate(spaced).has_value());  // a positive one
    spaced.extensions.log_replay_max_goal_spacing.reset();
    spaced.extensions.log_replay_min_goal_spacing = -1.0;
    CHECK(!config_validate(spaced).has_value());  // a non-negative one
    TrainerConfig reloaded_empty;
    REQUIRE(config_load_yaml_text(reloaded_empty, config_to_yaml(config, true), "round trip").has_value());
    CHECK_EQ(reloaded_empty.extensions.log_replay_dataset_weights, "");

    // refused: a ratio that is not positive, no store directory
    for (const char *assignment : {"extensions.log_replay_ratio=0", "extensions.log_replay_ratio=-0.25"}) {
        TrainerConfig bad;
        REQUIRE(config_apply_override(bad, assignment).has_value());
        CHECK(error_mentions(config_validate(bad), "extensions.log_replay_ratio"));
    }
    TrainerConfig no_store;
    no_store.extensions.log_replay_store_dir = "";
    CHECK(error_mentions(config_validate(no_store), "extensions.log_replay_store_dir"));

    // No truncation pays anything, in self-play and in replay (every episode is finite). The route's end must then be
    // the terminal that pays its goal: its truncation takes the goal back for a value that nothing pays.
    TrainerConfig all_terminal;
    all_terminal.train.use_value_bootstrapping = false;
    CHECK(error_mentions(config_validate(all_terminal), "train.use_value_bootstrapping: false needs "
                                                        "extensions.log_replay_truncate_at_route_end=false"));
    all_terminal.extensions.log_replay_truncate_at_route_end = false;
    CHECK(config_validate(all_terminal).has_value());
    all_terminal.extensions.log_replay_retire_at_route_end = false;  // the reference's replay: the goal given again
    CHECK(config_validate(all_terminal).has_value());
    all_terminal.extensions.log_replay_truncate_at_route_end = true;
    all_terminal.extensions.log_replay = false;  // self-play alone has no route's end
    CHECK(config_validate(all_terminal).has_value());
}

// The reward at the human's logged pose (env.human_pose_reward and three more env keys, ours, 2026-12-09): off by
// default, written with the env keys after carl_share_length_m, read back. With the reward on it needs log replay
// (only a replay ego has a logged pose), and the value head's own columns (flag, pose) need the shared network; none
// does not.
TEST_CASE(the_human_pose_reward_is_off_by_default_and_needs_log_replay_and_for_its_critic_inputs_the_shared_network) {
    const char *needs_replay = "env.human_pose_reward: above 0 needs extensions.log_replay=true";
    const char *needs_shared = "env.human_pose_critic_inputs: flag and pose need extensions.shared_network=true";
    TrainerConfig config;
    CHECK_EQ(config.env.human_pose_reward, 0.0);
    CHECK_EQ(config.env.human_pose_reward_radius_m, 2.0);
    CHECK_EQ(config.env.human_pose_reward_along_radius_m, 2.0);
    CHECK(config.env.human_pose_critic_inputs == SIM_HUMAN_POSE_CRITIC_INPUTS_POSE);
    const char *default_lines = "  carl_share_length_m: 0.0\n  human_pose_reward: 0.0\n"
                                "  human_pose_reward_radius_m: 2.0\n  human_pose_reward_along_radius_m: 2.0\n"
                                "  human_pose_critic_inputs: pose\n";
    CHECK(config_to_yaml(config, true).find(default_lines) != std::string::npos);
    CHECK(config_to_yaml(config, false).find(default_lines) != std::string::npos);

    for (const char *assignment : {"env.human_pose_reward=0.0025", "env.human_pose_reward_radius_m=1.5",
                                   "env.human_pose_reward_along_radius_m=3.0", "env.human_pose_critic_inputs=flag"}) {
        ConfigResult applied = config_apply_override(config, assignment);
        if (!applied) test::note(applied.error());
        CHECK(applied.has_value());
    }
    CHECK_EQ(config.env.human_pose_reward, 0.0025);
    CHECK_EQ(config.env.human_pose_reward_radius_m, 1.5);
    CHECK_EQ(config.env.human_pose_reward_along_radius_m, 3.0);
    CHECK(config.env.human_pose_critic_inputs == SIM_HUMAN_POSE_CRITIC_INPUTS_FLAG);
    CHECK(!config_apply_override(config, "env.human_pose_critic_inputs=banana").has_value());
    CHECK(config.env.human_pose_critic_inputs == SIM_HUMAN_POSE_CRITIC_INPUTS_FLAG);  // a refused value changes nothing
    REQUIRE(config_apply_override(config, "env.human_pose_critic_inputs=none").has_value());
    CHECK(config.env.human_pose_critic_inputs == SIM_HUMAN_POSE_CRITIC_INPUTS_NONE);
    REQUIRE(config_apply_override(config, "env.human_pose_critic_inputs=pose").has_value());
    CHECK(config.env.human_pose_critic_inputs == SIM_HUMAN_POSE_CRITIC_INPUTS_POSE);
    ConfigResult valid = config_validate(config);  // the defaults have log replay and the shared network
    if (!valid) test::note(valid.error());
    CHECK(valid.has_value());

    // the file reads back
    REQUIRE(config_apply_override(config, "env.human_pose_critic_inputs=flag").has_value());
    TrainerConfig reloaded;
    ConfigResult loaded = config_load_yaml_text(reloaded, config_to_yaml(config, true), "round trip");
    if (!loaded) test::note(loaded.error());
    REQUIRE(loaded.has_value());
    CHECK_EQ(reloaded.env.human_pose_reward, 0.0025);
    CHECK_EQ(reloaded.env.human_pose_reward_radius_m, 1.5);
    CHECK_EQ(reloaded.env.human_pose_reward_along_radius_m, 3.0);
    CHECK(reloaded.env.human_pose_critic_inputs == SIM_HUMAN_POSE_CRITIC_INPUTS_FLAG);
    CHECK(key_values_of(reloaded) == key_values_of(config));

    // the reward needs log replay, whatever the critic's inputs; off, nothing is asked of replay
    TrainerConfig self_play = config;
    self_play.extensions.log_replay = false;
    CHECK(error_mentions(config_validate(self_play), needs_replay));
    self_play.env.human_pose_critic_inputs = SIM_HUMAN_POSE_CRITIC_INPUTS_NONE;
    CHECK(error_mentions(config_validate(self_play), needs_replay));
    self_play.env.human_pose_reward = 0.0;
    CHECK(!error_mentions(config_validate(self_play), needs_replay));

    // two networks: flag and pose are refused with the reward on, none is not, and with the reward off neither is
    for (const SimHumanPoseCriticInputs inputs :
         {SIM_HUMAN_POSE_CRITIC_INPUTS_FLAG, SIM_HUMAN_POSE_CRITIC_INPUTS_POSE, SIM_HUMAN_POSE_CRITIC_INPUTS_NONE}) {
        TrainerConfig two_networks = config;
        two_networks.extensions.shared_network = false;
        two_networks.env.human_pose_critic_inputs = inputs;
        const bool own_columns = inputs != SIM_HUMAN_POSE_CRITIC_INPUTS_NONE;
        CHECK_EQ(error_mentions(config_validate(two_networks), needs_shared), own_columns);
        CHECK(!error_mentions(config_validate(two_networks), needs_replay));
        two_networks.env.human_pose_reward = 0.0;
        CHECK(!error_mentions(config_validate(two_networks), needs_shared));
        TrainerConfig shared = config;
        shared.env.human_pose_critic_inputs = inputs;
        CHECK(!error_mentions(config_validate(shared), needs_shared));
    }
}

// runtime.worker_executors is not in the reference: on by default (user decision of 2026-11-25), only
// config_full.yaml carries it, and it is valid with every runtime.pin_workers: a rank whose workers are not pinned
// has no executors and says so in its log (tests/ppo/test_trainer.cpp, tests/ppo/test_multi_rank.cpp).
TEST_CASE(worker_executors_are_on_by_default_an_own_setting_and_valid_with_every_pinning) {
    TrainerConfig config = small_valid_config();
    CHECK(config.runtime.worker_executors);
    CHECK(config_to_yaml(config, true).find("  worker_executors: true\n") != std::string::npos);
    CHECK(config_to_yaml(config, false).find("worker_executors") == std::string::npos);
    for (const char *executors : {"runtime.worker_executors=true", "runtime.worker_executors=false"}) {
        REQUIRE(config_apply_override(config, executors).has_value());
        for (const char *pinning : {"runtime.pin_workers=auto", "runtime.pin_workers=true", "runtime.pin_workers=false"}) {
            REQUIRE(config_apply_override(config, pinning).has_value());
            ConfigResult valid = config_validate(config);
            if (!valid) test::note(valid.error());
            CHECK(valid.has_value());
        }
    }
    CHECK(!config.runtime.worker_executors);
    CHECK(config_to_yaml(config, true).find("  worker_executors: false\n") != std::string::npos);
    // the config file of a run from before the setting: the default
    TrainerConfig older;
    REQUIRE(config_load_yaml_text(older, "runtime:\n  pin_workers: false\n", "f.yaml").has_value());
    CHECK(older.runtime.worker_executors);
}

// runtime.deterministic is not in the reference: off by default (user decision of 2026-11-25: it costs speed), only
// config_full.yaml carries it, and it needs runtime.dedicated_maps, whose maps it makes independent of the CPUs
// (tests/env/test_env_pool.cpp, tests/ppo/test_trainer.cpp).
TEST_CASE(deterministic_is_off_by_default_an_own_setting_and_needs_dedicated_maps) {
    TrainerConfig config = small_valid_config();
    CHECK(!config.runtime.deterministic);
    CHECK(config_to_yaml(config, true).find("  dedicated_maps: true\n  deterministic: false\n") != std::string::npos);
    // the reference's own key train.torch_deterministic is another thing and stays in both files
    CHECK(config_to_yaml(config, false).find("\n  deterministic:") == std::string::npos);
    REQUIRE(config_apply_override(config, "runtime.deterministic=true").has_value());
    CHECK(config.runtime.deterministic);
    CHECK(config_to_yaml(config, true).find("  deterministic: true\n") != std::string::npos);
    for (const char *pinning : {"runtime.pin_workers=auto", "runtime.pin_workers=true", "runtime.pin_workers=false"}) {
        REQUIRE(config_apply_override(config, pinning).has_value());
        ConfigResult valid = config_validate(config);
        if (!valid) test::note(valid.error());
        CHECK(valid.has_value());
    }
    REQUIRE(config_apply_override(config, "runtime.dedicated_maps=false").has_value());
    ConfigResult without_maps = config_validate(config);
    REQUIRE(!without_maps.has_value());
    CHECK(without_maps.error().find("runtime.deterministic: needs runtime.dedicated_maps=true") != std::string::npos);
    REQUIRE(config_apply_override(config, "runtime.deterministic=false").has_value());
    CHECK(config_validate(config).has_value());
    // the config file of a run from before the setting: the default
    TrainerConfig older;
    REQUIRE(config_load_yaml_text(older, "runtime:\n  dedicated_maps: true\n", "f.yaml").has_value());
    CHECK(!older.runtime.deterministic);
}

TEST_CASE(a_tag_that_wandb_would_refuse_is_refused_at_the_start) {
    // wandb answers a tag of more than 64 characters with HTTP 400, and the run then trains without its upload
    TrainerConfig config = small_valid_config();
    CHECK(config_validate(config).has_value());  // no tag
    REQUIRE(config_apply_override(config, "tag=" + std::string(64, 't')).has_value());
    CHECK(config_validate(config).has_value());
    REQUIRE(config_apply_override(config, "tag=" + std::string(65, 't')).has_value());
    ConfigResult too_long = config_validate(config);
    REQUIRE(!too_long.has_value());
    CHECK(too_long.error().find("tag: wandb takes 1 to 64 characters, this one has 65") != std::string::npos);
    config.tag = std::string();
    ConfigResult empty = config_validate(config);
    REQUIRE(!empty.has_value());
    CHECK(empty.error().find("tag: wandb takes 1 to 64 characters, this one has 0") != std::string::npos);
}

TEST_CASE(loading_reports_unknown_keys_and_bad_values_with_the_line) {
    TrainerConfig config;
    CHECK(error_mentions(config_load_yaml_text(config, "train:\n  learning_rat: 1\n", "f.yaml"),
                         "f.yaml: line 2: unknown setting 'train.learning_rat'"));
    CHECK(error_mentions(config_load_yaml_text(config, "wandb: maybe\n", "f.yaml"), "f.yaml: line 1: wandb"));
    CHECK(error_mentions(config_load_yaml_file(config, "/nonexistent/config.yaml"), "cannot open"));
}

TEST_CASE(validation_ports_the_reference_cross_field_rules) {
    {
        TrainerConfig config = small_valid_config();
        config.train.minibatch_size = 24576;  // exceeds max_minibatch_size without being a multiple
        CHECK(error_mentions(config_validate(config), "must be divisible by train.max_minibatch_size"));
    }
    {
        TrainerConfig config = small_valid_config();
        config.train.minibatch_size = 16400;
        config.train.max_minibatch_size = 16400;
        CHECK(error_mentions(config_validate(config), "must be divisible by train.bptt_horizon"));
    }
    {
        TrainerConfig config = small_valid_config();
        config.train.minibatch_size = 131072;  // more than the 65,536 transitions one rollout collects
        config.train.max_minibatch_size = 131072;
        CHECK(error_mentions(config_validate(config), "must be at least train.minibatch_size"));
    }
    {
        TrainerConfig config = small_valid_config();
        config.train.batch_size = cfg::AutoOr<int64_t>::automatic();
        config.train.bptt_horizon = cfg::AutoOr<int>::automatic();
        CHECK(error_mentions(config_validate(config), "cannot both be 'auto'"));
    }
    {
        TrainerConfig config = small_valid_config();
        config.train.adv_filter_fixed_minibatch_count = 3;
        CHECK(config_validate(config).has_value());
        config.train.adv_filter_fixed_minibatch_count = 5;  // 5 * 16384 > 65536
        CHECK(error_mentions(config_validate(config), "transitions exceed the batch_size"));
        config.train.adv_filter_fixed_minibatch_count = 3;
        config.train.adv_filter_enabled = false;
        CHECK(error_mentions(config_validate(config), "requires train.adv_filter_enabled"));
    }
    {
        TrainerConfig config = small_valid_config();
        config.vec.seed = (int64_t) 0x80000000;
        CHECK(error_mentions(config_validate(config), "vec.seed: must not exceed the C RNG maximum"));
    }
    {
        TrainerConfig config = small_valid_config();
        config.train.gamma = 1.5;
        config.train.update_epochs = 0;
        ConfigResult result = config_validate(config);
        CHECK(error_mentions(result, "train.gamma: must be in [0, 1]"));
        CHECK(error_mentions(result, "train.update_epochs: must be positive"));
    }
}

TEST_CASE(the_second_network_design_is_selected_by_two_keys) {
    TrainerConfig config = small_reference_config();
    CHECK(config.policy.backbone_activation == Activation::gelu);
    CHECK(config.extensions.encoder_norm == EncoderNormKind::layer_norm);
    REQUIRE(config_apply_override(config, "policy.backbone_activation=relu").has_value());
    REQUIRE(config_apply_override(config, "extensions.encoder_norm=rms_norm").has_value());
    CHECK(config.policy.backbone_activation == Activation::relu);
    CHECK(config.extensions.encoder_norm == EncoderNormKind::rms_norm);
    ConfigResult result = config_validate(config);
    if (!result) test::note(result.error());
    CHECK(result.has_value());
    // each part alone is valid too
    TrainerConfig relu_only = small_reference_config();
    relu_only.policy.backbone_activation = Activation::relu;
    CHECK(config_validate(relu_only).has_value());
    TrainerConfig rms_only = small_reference_config();
    rms_only.extensions.encoder_norm = EncoderNormKind::rms_norm;
    CHECK(config_validate(rms_only).has_value());
    CHECK(!config_apply_override(config, "extensions.encoder_norm=batch_norm").has_value());
    CHECK(config_load_yaml_text(config, "extensions:\n  encoder_norm: layer_norm\n", "f.yaml").has_value());
    CHECK(config.extensions.encoder_norm == EncoderNormKind::layer_norm);
}

TEST_CASE(bf16_heads_are_selected_by_the_reference_key_and_need_the_relu_trunk) {
    TrainerConfig config = small_reference_config();
    CHECK(config.policy.fp32_heads);  // the reference's default
    REQUIRE(config_apply_override(config, "policy.fp32_heads=false").has_value());
    ConfigResult with_gelu = config_validate(config);
    CHECK(error_mentions(with_gelu, "policy.fp32_heads: false (bf16 heads) is implemented for policy.backbone_activation=relu only"));
    REQUIRE(config_apply_override(config, "policy.backbone_activation=relu").has_value());
    // the reference's rule: tf32=false (pure float32 products) with bf16 precision requires float32 heads
    ConfigResult without_tf32 = config_validate(config);
    CHECK(error_mentions(without_tf32, "train.tf32: false with train.precision=bfloat16 requires policy.fp32_heads=true"));
    REQUIRE(config_apply_override(config, "train.tf32=true").has_value());
    ConfigResult with_relu = config_validate(config);
    if (!with_relu) test::note(with_relu.error());
    CHECK(with_relu.has_value());
    REQUIRE(config_apply_override(config, "extensions.encoder_norm=rms_norm").has_value());
    CHECK(config_validate(config).has_value());
    // reference keys: both are in the config.yaml the evaluation reads
    const std::string reference_yaml = config_to_yaml(config, false);
    CHECK(reference_yaml.find("fp32_heads: false") != std::string::npos);
    CHECK(reference_yaml.find("tf32: true") != std::string::npos);
    // with float32 heads TensorFloat-32 products would be needed, which this trainer does not have
    TrainerConfig float32_heads = small_reference_config();
    float32_heads.train.tf32 = true;
    CHECK(error_mentions(config_validate(float32_heads), "train.tf32"));
}

// extensions.shared_network: one backbone for actor and critic. The reference removed the option (as
// policy.shared_network) with its commit cda8d310, so here it is a key of this trainer's own section: config.yaml,
// which holds only keys the reference knows, does not carry it, and config_full.yaml does.
TEST_CASE(a_shared_network_is_selected_by_one_key_and_needs_the_relu_trunk_and_bf16_heads) {
    const char *requirement = "extensions.shared_network: true (one backbone for actor and critic) is implemented for "
                              "policy.backbone_activation=relu with policy.fp32_heads=false only";
    TrainerConfig config = small_reference_config();
    CHECK(!config.extensions.shared_network);  // two networks, as in the reference
    CHECK(!config_apply_override(config, "policy.shared_network=true").has_value());  // not a key of the reference
    REQUIRE(config_apply_override(config, "extensions.shared_network=true").has_value());
    CHECK(config.extensions.shared_network);
    CHECK(error_mentions(config_validate(config), requirement));  // GELU trunk, float32 heads
    REQUIRE(config_apply_override(config, "policy.backbone_activation=relu").has_value());
    CHECK(error_mentions(config_validate(config), requirement));  // float32 heads
    REQUIRE(config_apply_override(config, "policy.fp32_heads=false").has_value());
    REQUIRE(config_apply_override(config, "train.tf32=true").has_value());
    ConfigResult with_layer_norm = config_validate(config);
    if (!with_layer_norm) test::note(with_layer_norm.error());
    CHECK(with_layer_norm.has_value());  // either encoder norm
    REQUIRE(config_apply_override(config, "extensions.encoder_norm=rms_norm").has_value());
    ConfigResult fastest = config_validate(config);
    if (!fastest) test::note(fastest.error());
    CHECK(fastest.has_value());
    {
        TrainerConfig with_gelu = config;
        with_gelu.policy.backbone_activation = Activation::gelu;
        CHECK(error_mentions(config_validate(with_gelu), requirement));
    }

    const std::string full_yaml = config_to_yaml(config, true);
    CHECK(full_yaml.find("extensions:\n  encoder_norm: rms_norm\n  shared_network: true\n") != std::string::npos);
    CHECK(config_to_yaml(config, false).find("shared_network") == std::string::npos);
    TrainerConfig reloaded;
    REQUIRE(config_load_yaml_text(reloaded, full_yaml, "round trip").has_value());
    CHECK(reloaded.extensions.shared_network);
    CHECK(key_values_of(reloaded) == key_values_of(config));
    // (a config_full.yaml written before the option existed has no such key and means two networks:
    // config_load_run_settings, a_runs_settings_read_as_what_it_trained)
    CHECK(error_mentions(config_load_yaml_text(reloaded, "extensions:\n  shared_network: both\n", "f.yaml"),
                         "f.yaml: line 2"));
}

// extensions.fp8_emulation and extensions.fp8_gradient_format: the FP8 emulation of the backbone's matrix products
// (policy/policy.hpp). Keys of this trainer's own section, like the shared network: config.yaml does not carry them.
// The value for "no emulation" is "disabled": PyYAML, which the evaluation and the wandb uploader's golden files read
// a run's settings with, takes "off" for a boolean, and this module's own reader takes "none" for null.
TEST_CASE(the_fp8_emulation_is_selected_by_two_keys_and_needs_the_relu_trunk_and_bf16_heads) {
    const char *requirement = "extensions.fp8_emulation: forward and all are implemented for "
                              "policy.backbone_activation=relu with policy.fp32_heads=false only";
    TrainerConfig config = small_reference_config();
    CHECK(config.extensions.fp8_emulation == Fp8EmulationKind::disabled);  // bf16 products
    CHECK(config.extensions.fp8_gradient_format == Fp8GradientFormat::e5m2);
    // the gradient format alone changes nothing and is valid with every design
    REQUIRE(config_apply_override(config, "extensions.fp8_gradient_format=e4m3").has_value());
    CHECK(config_validate(config).has_value());
    for (const char *mode : {"forward", "all"}) {
        TrainerConfig with_mode = config;
        REQUIRE(config_apply_override(with_mode, std::format("extensions.fp8_emulation={}", mode)).has_value());
        CHECK(error_mentions(config_validate(with_mode), requirement));  // GELU trunk, float32 heads
        REQUIRE(config_apply_override(with_mode, "policy.backbone_activation=relu").has_value());
        CHECK(error_mentions(config_validate(with_mode), requirement));  // float32 heads
        REQUIRE(config_apply_override(with_mode, "policy.fp32_heads=false").has_value());
        REQUIRE(config_apply_override(with_mode, "train.tf32=true").has_value());
        ConfigResult two_networks = config_validate(with_mode);
        if (!two_networks) test::note(two_networks.error());
        CHECK(two_networks.has_value());  // shared or not, either encoder norm
        REQUIRE(config_apply_override(with_mode, "extensions.encoder_norm=rms_norm").has_value());
        REQUIRE(config_apply_override(with_mode, "extensions.shared_network=true").has_value());
        ConfigResult fastest = config_validate(with_mode);
        if (!fastest) test::note(fastest.error());
        CHECK(fastest.has_value());

        const std::string full_yaml = config_to_yaml(with_mode, true);
        CHECK(full_yaml.find(std::format("  shared_network: true\n  fp8_emulation: {}\n  fp8_gradient_format: e4m3\n", mode))
              != std::string::npos);
        CHECK(config_to_yaml(with_mode, false).find("fp8") == std::string::npos);
        TrainerConfig reloaded;
        REQUIRE(config_load_yaml_text(reloaded, full_yaml, "round trip").has_value());
        CHECK(reloaded.extensions.fp8_emulation == with_mode.extensions.fp8_emulation);
        CHECK(reloaded.extensions.fp8_gradient_format == Fp8GradientFormat::e4m3);
        CHECK(key_values_of(reloaded) == key_values_of(with_mode));
    }
    CHECK(!config_apply_override(config, "extensions.fp8_emulation=off").has_value());
    CHECK(!config_apply_override(config, "extensions.fp8_emulation=true").has_value());
    CHECK(!config_apply_override(config, "extensions.fp8_gradient_format=bf16").has_value());
    // (a config_full.yaml written before the options existed has no such keys and means bf16 products:
    // config_load_run_settings, a_runs_settings_read_as_what_it_trained)
    // "no emulation" is written as a word no YAML reader takes for a boolean
    const std::string reference_yaml = config_to_yaml(small_reference_config(), true);
    CHECK(reference_yaml.find("  fp8_emulation: disabled\n  fp8_gradient_format: e5m2\n") != std::string::npos);
}

// extensions.fp8_kernels (native FP8 products, policy/policy.hpp Fp8Options::native): native by default (since
// 2026-12-01; emulated in the reference's design); native computes the emulation's numbers natively, so it needs an
// emulation mode, and a config_full.yaml written before the key existed means emulated (config_load_run_settings).
TEST_CASE(native_fp8_kernels_are_a_third_key_and_need_an_emulation_mode) {
    const char *requirement = "extensions.fp8_kernels: native computes the FP8 emulation's numbers natively: it needs "
                              "extensions.fp8_emulation forward or all";
    TrainerConfig config = small_reference_config();
    CHECK(config.extensions.fp8_kernels == Fp8KernelsKind::emulated);
    for (const char *assignment : {"policy.backbone_activation=relu", "policy.fp32_heads=false", "train.tf32=true",
                                   "extensions.fp8_kernels=native"}) {
        REQUIRE(config_apply_override(config, assignment).has_value());
    }
    CHECK(error_mentions(config_validate(config), requirement));  // fp8_emulation disabled
    for (const char *mode : {"forward", "all"}) {
        TrainerConfig with_mode = config;
        REQUIRE(config_apply_override(with_mode, std::format("extensions.fp8_emulation={}", mode)).has_value());
        ConfigResult valid = config_validate(with_mode);
        if (!valid) test::note(valid.error());
        CHECK(valid.has_value());
        const std::string full_yaml = config_to_yaml(with_mode, true);
        CHECK(full_yaml.find(std::format("  fp8_emulation: {}\n  fp8_gradient_format: e5m2\n  fp8_kernels: native\n", mode))
              != std::string::npos);
        TrainerConfig reloaded;
        REQUIRE(config_load_yaml_text(reloaded, full_yaml, "round trip").has_value());
        CHECK(reloaded.extensions.fp8_kernels == Fp8KernelsKind::native);
    }
    CHECK(!config_apply_override(config, "extensions.fp8_kernels=fp8").has_value());
}

TEST_CASE(fp8_scaling_is_a_fourth_key_sticky_tensor_scales_are_the_default_and_block_needs_native_kernels_with_all) {
    const char *requirement = "extensions.fp8_scaling: block is implemented for extensions.fp8_kernels=native with "
                              "extensions.fp8_emulation=all only";
    TrainerConfig config = small_reference_config();
    // The default (user decision of 2026-11-25) asks for nothing, like tensor: it applies to the native trunk's
    // gradient products and is tensor everywhere else (trainer_fp8_options, tests/ppo/test_trainer.cpp).
    CHECK(config.extensions.fp8_scaling == Fp8ScalingKind::tensor_sticky);
    CHECK(config_validate(config).has_value());  // no FP8 at all
    CHECK(config_to_yaml(config, true).find("  fp8_kernels: emulated\n  fp8_scaling: tensor_sticky\n") != std::string::npos);
    CHECK(config_to_yaml(config, false).find("fp8_scaling") == std::string::npos);
    for (const char *assignment : {"policy.backbone_activation=relu", "policy.fp32_heads=false", "train.tf32=true",
                                   "extensions.fp8_scaling=block"}) {
        REQUIRE(config_apply_override(config, assignment).has_value());
    }
    CHECK(error_mentions(config_validate(config), requirement));  // no FP8 at all
    // per-tensor emulation only; native with the forward emulation only
    const std::vector<std::vector<const char *>> partial_settings = {
        {"extensions.fp8_emulation=all"}, {"extensions.fp8_emulation=forward", "extensions.fp8_kernels=native"}};
    for (const std::vector<const char *> &settings : partial_settings) {
        TrainerConfig partial = config;
        for (const char *assignment : settings) REQUIRE(config_apply_override(partial, assignment).has_value());
        CHECK(error_mentions(config_validate(partial), requirement));
        // the two per-tensor scalings are valid there
        for (const char *scaling : {"extensions.fp8_scaling=tensor", "extensions.fp8_scaling=tensor_sticky"}) {
            REQUIRE(config_apply_override(partial, scaling).has_value());
            ConfigResult partial_valid = config_validate(partial);
            if (!partial_valid) test::note(partial_valid.error());
            CHECK(partial_valid.has_value());
        }
    }
    for (const char *assignment : {"extensions.fp8_emulation=all", "extensions.fp8_kernels=native"}) {
        REQUIRE(config_apply_override(config, assignment).has_value());
    }
    ConfigResult valid = config_validate(config);
    if (!valid) test::note(valid.error());
    CHECK(valid.has_value());
    const std::string full_yaml = config_to_yaml(config, true);
    CHECK(full_yaml.find("  fp8_kernels: native\n  fp8_scaling: block\n") != std::string::npos);
    TrainerConfig reloaded;
    REQUIRE(config_load_yaml_text(reloaded, full_yaml, "round trip").has_value());
    CHECK(reloaded.extensions.fp8_scaling == Fp8ScalingKind::block);
    CHECK(!config_apply_override(config, "extensions.fp8_scaling=mx").has_value());
    // the config file of a run from before the key: the default
    TrainerConfig older;
    REQUIRE(config_load_yaml_text(older, "extensions:\n  fp8_kernels: native\n", "f.yaml").has_value());
    CHECK(older.extensions.fp8_scaling == Fp8ScalingKind::tensor_sticky);

    // tensor and tensor_sticky with native kernels and fp8_emulation=all: valid, and each comes back from its file
    for (const auto &[text, kind] : {std::pair{"tensor", Fp8ScalingKind::tensor},
                                     std::pair{"tensor_sticky", Fp8ScalingKind::tensor_sticky}}) {
        TrainerConfig per_tensor = config;
        REQUIRE(config_apply_override(per_tensor, std::format("extensions.fp8_scaling={}", text)).has_value());
        CHECK(config_validate(per_tensor).has_value());
        const std::string per_tensor_yaml = config_to_yaml(per_tensor, true);
        CHECK(per_tensor_yaml.find(std::format("  fp8_kernels: native\n  fp8_scaling: {}\n", text)) != std::string::npos);
        TrainerConfig per_tensor_reloaded;
        REQUIRE(config_load_yaml_text(per_tensor_reloaded, per_tensor_yaml, "round trip").has_value());
        CHECK(per_tensor_reloaded.extensions.fp8_scaling == kind);
    }
}

// extensions.fp8_scaling=nvfp4 (the trunk's forward products and input gradients on 4-bit operands): needs native
// kernels with fp8_emulation=all, a shared network, and widths the products' 128-value k steps divide.
TEST_CASE(nvfp4_scaling_needs_native_kernels_with_all_a_shared_network_and_widths_that_are_multiples_of_128) {
    const char *requirement = "extensions.fp8_scaling: nvfp4 is implemented for extensions.fp8_kernels=native with "
                              "extensions.fp8_emulation=all and extensions.shared_network=true";
    TrainerConfig config = small_reference_config();
    for (const char *assignment : {"policy.backbone_activation=relu", "policy.fp32_heads=false", "train.tf32=true",
                                   "extensions.fp8_scaling=nvfp4"}) {
        REQUIRE(config_apply_override(config, assignment).has_value());
    }
    CHECK(error_mentions(config_validate(config), requirement));  // no FP8 at all
    for (const char *assignment : {"extensions.fp8_emulation=all", "extensions.fp8_kernels=native"}) {
        REQUIRE(config_apply_override(config, assignment).has_value());
    }
    CHECK(error_mentions(config_validate(config), requirement));  // two networks
    REQUIRE(config_apply_override(config, "extensions.shared_network=true").has_value());
    ConfigResult valid = config_validate(config);  // the default widths: 1024 hidden, 1152 from the encoders
    if (!valid) test::note(valid.error());
    CHECK(valid.has_value());
    const std::string full_yaml = config_to_yaml(config, true);
    CHECK(full_yaml.find("  fp8_kernels: native\n  fp8_scaling: nvfp4\n") != std::string::npos);
    TrainerConfig reloaded;
    REQUIRE(config_load_yaml_text(reloaded, full_yaml, "round trip").has_value());
    CHECK(reloaded.extensions.fp8_scaling == Fp8ScalingKind::nvfp4);
    // widths that are no multiples of 128: the hidden one, or the encoders' sum (five of 128 and one of 64)
    TrainerConfig narrow = config;
    REQUIRE(config_apply_override(narrow, "policy.backbone_hidden_size=192").has_value());
    CHECK(error_mentions(config_validate(narrow), requirement));
    TrainerConfig odd_sum = config;
    for (const char *assignment : {"policy.ego_input_size=64", "policy.partner_input_size=128", "policy.lane_input_size=128",
                                   "policy.boundary_input_size=128"}) {
        REQUIRE(config_apply_override(odd_sum, assignment).has_value());
    }
    CHECK(error_mentions(config_validate(odd_sum), requirement));
    // forward-only emulation has no native trunk
    TrainerConfig forward_only = config;
    REQUIRE(config_apply_override(forward_only, "extensions.fp8_emulation=forward").has_value());
    CHECK(error_mentions(config_validate(forward_only), requirement));
}

TEST_CASE(validation_rejects_settings_this_trainer_does_not_implement) {
    auto rejects = [](auto &&change, std::string_view key) {  // from the reference's design: GELU, float32 heads
        TrainerConfig config = small_reference_config();
        change(config);
        ConfigResult result = config_validate(config);
        bool rejected = error_mentions(result, key);
        if (!rejected) test::note(std::format("expected a complaint about {}", key));
        return rejected;
    };
    CHECK(rejects([](TrainerConfig &config) { config.policy.encoder_activation = Activation::tanh; }, "policy.encoder_activation"));
    CHECK(rejects([](TrainerConfig &config) { config.policy.backbone_activation = Activation::tanh; }, "policy.backbone_activation"));
    CHECK(rejects([](TrainerConfig &config) { config.policy.encoder_layer_norm = false; }, "policy.encoder_layer_norm"));
    CHECK(rejects([](TrainerConfig &config) { config.policy.backbone_layer_norm = true; }, "policy.backbone_layer_norm"));
    CHECK(rejects([](TrainerConfig &config) { config.policy.action_type = ActionType::continuous; }, "policy.action_type"));
    CHECK(rejects([](TrainerConfig &config) { config.policy.lane_input_size = 512; }, "policy.lane_input_size"));
    CHECK(rejects([](TrainerConfig &config) { config.policy.fp32_heads = false; }, "policy.fp32_heads"));
    CHECK(rejects([](TrainerConfig &config) { config.train.precision = Precision::float32; }, "train.precision"));
    CHECK(rejects([](TrainerConfig &config) { config.train.rollout_dtype = RolloutDtype::float32; }, "train.rollout_dtype"));
    CHECK(rejects([](TrainerConfig &config) { config.train.device = "cpu"; }, "train.device"));
    CHECK(rejects([](TrainerConfig &config) { config.train.batch_size = cfg::AutoOr<int64_t>::of(2 * 4 * 256 * 64); }, "train.batch_size"));
    // wandb is supported: the trainer starts an uploader process for it (src/wandb)
    TrainerConfig with_wandb;
    with_wandb.wandb = true;
    CHECK(config_validate(with_wandb).has_value());
}

// The optimizer is Muon for the hidden matrices (AdamW for the rest) with three settings of its own. The setting
// extensions.optimizer (adamw or muon, the user's ablation of 2026-11-26) was removed on 2026-12-01: as a setting for
// training it is an error that says so (config_load_run_settings drops it from a finished run's file). The keys
// belong to this trainer's section: config_full.yaml carries them, config.yaml does not.
TEST_CASE(muon_is_the_optimizer_with_three_settings_and_the_optimizer_setting_is_gone) {
    TrainerConfig config = small_valid_config();
    CHECK_EQ(config.extensions.muon_momentum, 0.98);  // the Muon study's best (user, 2026-12-01)
    CHECK_EQ(config.extensions.muon_update_rms, 0.4);
    CHECK(!config.extensions.muon_weight_decay.has_value());  // null: train.adam_weight_decay
    CHECK(config_to_yaml(config, true).find("  muon_momentum: 0.98\n  muon_update_rms: 0.4\n  muon_weight_decay: null\n")
          != std::string::npos);
    for (const char *value : {"muon", "adamw"}) {
        CHECK(error_mentions(config_apply_override(config, std::format("extensions.optimizer={}", value)),
                             "the setting 'extensions.optimizer' was removed on 2026-12-01"));
        const std::string file_text = std::format("extensions:\n  optimizer: {}\n", value);
        CHECK(error_mentions(config_load_yaml_text(config, file_text, "f.yaml"),
                             "f.yaml: line 2: the setting 'extensions.optimizer' was removed on 2026-12-01"));
    }
    CHECK(!config_apply_override(config, "train.optimizer=muon").has_value());  // never a key of the reference
    REQUIRE(config_apply_override(config, "extensions.muon_momentum=0.9").has_value());
    REQUIRE(config_apply_override(config, "extensions.muon_update_rms=0.2").has_value());
    REQUIRE(config_apply_override(config, "extensions.muon_weight_decay=0.05").has_value());
    ConfigResult valid = config_validate(config);
    if (!valid) test::note(valid.error());
    CHECK(valid.has_value());
    TrainerConfig reference_design = config;  // with every design: Muon steps the float32 master weights
    config_set_reference_design(reference_design);
    CHECK(config_validate(reference_design).has_value());
    {
        TrainerConfig bad = config;
        bad.extensions.muon_momentum = 1.5;
        CHECK(error_mentions(config_validate(bad), "extensions.muon_momentum"));
        bad = config;
        bad.extensions.muon_update_rms = 0.0;
        CHECK(error_mentions(config_validate(bad), "extensions.muon_update_rms"));
        bad = config;
        bad.extensions.muon_weight_decay = -0.01;
        CHECK(error_mentions(config_validate(bad), "extensions.muon_weight_decay"));
    }
    const std::string full_yaml = config_to_yaml(config, true);
    CHECK(full_yaml.find("  fp8_scaling: tensor_sticky\n  muon_momentum: 0.9\n  muon_update_rms: 0.2\n"
                         "  muon_weight_decay: 0.05\n") != std::string::npos);
    CHECK(full_yaml.find("optimizer") == std::string::npos);
    CHECK(config_to_yaml(config, false).find("muon") == std::string::npos);
    TrainerConfig reloaded;
    REQUIRE(config_load_yaml_text(reloaded, full_yaml, "round trip").has_value());
    CHECK_EQ(reloaded.extensions.muon_momentum, 0.9);
    CHECK_EQ(reloaded.extensions.muon_update_rms, 0.2);
    CHECK_EQ(reloaded.extensions.muon_weight_decay.value_or(-1.0), 0.05);
}

// extensions.truncation_value_max (ours; user, 2026-12-09, after run k_0154_1000, where a replay scene's value ran
// away through the value its log's end pays): the most of the critic's value that a truncated step pays. 30 by default
// since 2026-12-14 (the user: "ok add this as default to run 170"), null pays all of it, as the reference does; a key of
// this trainer's section, above 0, and without train.use_value_bootstrapping nothing it could bound. The number
// is in units of reward: the line a run prints about it warns when the rewards' size, the reward mode or the discount
// are not the ones 30 was chosen for (the user: "that number would need to be changed potentially as we change the
// reward in the future so note down this warning").
TEST_CASE(the_bound_on_the_value_paid_at_a_truncation_is_30_by_default_and_warns_when_the_rewards_change) {
    TrainerConfig config = small_valid_config();
    CHECK_EQ(config.extensions.truncation_value_max, std::optional<double>(30.0));
    CHECK(config_to_yaml(config, true).find("  red_light_rule: lanes\n  truncation_value_max: 30.0\nruntime:\n")
          != std::string::npos);
    CHECK(config_to_yaml(config, false).find("truncation_value_max") == std::string::npos);
    TrainerConfig whole_value = config;
    REQUIRE(config_apply_override(whole_value, "extensions.truncation_value_max=null").has_value());
    CHECK(!whole_value.extensions.truncation_value_max.has_value());
    CHECK(config_validate(whole_value).has_value());
    CHECK(config_truncation_value_max_text(whole_value).empty());
    CHECK(config_to_yaml(whole_value, true).find("  truncation_value_max: null\n") != std::string::npos);

    REQUIRE(config_apply_override(config, "extensions.truncation_value_max=25").has_value());
    CHECK_EQ(config.extensions.truncation_value_max, std::optional<double>(25.0));
    REQUIRE(config_apply_override(config, "extensions.truncation_value_max=30").has_value());
    CHECK_EQ(config.extensions.truncation_value_max, std::optional<double>(30.0));
    ConfigResult valid = config_validate(config);
    if (!valid) test::note(valid.error());
    CHECK(valid.has_value());
    CHECK_EQ(config_truncation_value_max_text(config),
             std::string("truncations: a truncated step pays at most a value of 30 (extensions.truncation_value_max, "
                         "a number in units of reward)"));
    // a config file's null is read as null, not as the default
    TrainerConfig reloaded;
    REQUIRE(config_load_yaml_text(reloaded, config_to_yaml(whole_value, true), "round trip").has_value());
    CHECK(!reloaded.extensions.truncation_value_max.has_value());
    REQUIRE(config_load_yaml_text(reloaded, config_to_yaml(config, true), "round trip").has_value());
    CHECK_EQ(reloaded.extensions.truncation_value_max, std::optional<double>(30.0));

    for (double bad_value : {0.0, -1.0}) {
        TrainerConfig bad = config;
        bad.extensions.truncation_value_max = bad_value;
        CHECK(error_mentions(config_validate(bad), "extensions.truncation_value_max"));
    }
    // with no value paid at a truncation the default is no reason to refuse the run, and the run says nothing about it
    TrainerConfig no_value_paid = config;
    no_value_paid.train.use_value_bootstrapping = false;
    no_value_paid.extensions.log_replay_truncate_at_route_end = false;
    ConfigResult unpaid = config_validate(no_value_paid);
    if (!unpaid) test::note(unpaid.error());
    CHECK(unpaid.has_value());
    CHECK(config_truncation_value_max_text(no_value_paid).empty());

    // the warning names every setting that is not the one the number was chosen for
    auto text_with = [&](auto change) {
        TrainerConfig changed = config;
        change(changed);
        return config_truncation_value_max_text(changed);
    };
    CHECK(config_truncation_value_max_text(config).find("WARNING") == std::string::npos);
    const std::string goal = text_with([](TrainerConfig &changed) { changed.env.reward_goal = 3.0; });
    CHECK(goal.find("; WARNING: 30 was chosen for env.reward_goal=1, env.reward_mode=gigaflow, "
                    "train.normalize_rewards=false and train.gamma=0.999, and this run has env.reward_goal=3: check")
          != std::string::npos);
    CHECK(text_with([](TrainerConfig &changed) { changed.env.reward_mode = SIM_REWARD_MODE_CARL; })
              .find("this run has env.reward_mode=carl:") != std::string::npos);
    CHECK(text_with([](TrainerConfig &changed) { changed.train.normalize_rewards = true; })
              .find("this run has train.normalize_rewards=true:") != std::string::npos);
    const std::string two = text_with([](TrainerConfig &changed) {
        changed.env.reward_goal = 0.5;
        changed.train.gamma = 0.99;
    });
    CHECK(two.find("this run has env.reward_goal=0.5, train.gamma=0.99:") != std::string::npos);
}

// Thirteen settings were removed on 2026-12-08 (user: "Ok remove those then", "Ok do it"): seven of the high-speed work, three of
// log replay, the comfort term's two bounds and the advantage filter's quantile. As a setting for training each is an error that
// says so; from a run's file they are dropped, so that the runs that had them still load (k_0136_1000's, k_0146_1000's,
// k_0130_1000's, k_0147_1000's and k_0131_1000's files hold values that are not the defaults).
TEST_CASE(the_settings_removed_on_december_8_are_errors_for_a_training_and_dropped_from_a_runs_file) {
    TrainerConfig config = small_valid_config();
    const std::pair<const char *, const char *> removed[] = {
        {"extensions", "overspeed_reward_scale: 3.0"},    {"extensions", "crashed_agent_seconds: null"},
        {"extensions", "light_traffic_maps: \"Town04,Town06\""}, {"extensions", "light_traffic_max_agents: 30"},
        {"extensions", "light_traffic_penalty_scale: 1.0"}, {"extensions", "goal_reward_spread: 0.0"},
        {"env", "obs_merge_max_deviation_m: 0.0"},        {"extensions", "log_replay_at_fault_collisions_only: true"},
        {"extensions", "log_replay_excuse_hits_from_behind: true"}, {"extensions", "log_replay_next_scenario_at_route_end: true"},
        {"env", "comfort_max_brake_mps2: 4.05"},          {"env", "comfort_max_lateral_mps2: 4.05"},
        {"extensions", "adv_filter_quantile: 0.9999"}};
    const std::string dir = scratch_dir("config_removed_settings");
    std::string run_file = config_to_yaml(config, true);
    for (const auto &[section, line] : removed) {
        const std::string name = std::string(line).substr(0, std::string(line).find(':'));
        const std::string message = std::format("the setting '{}.{}' was removed on 2026-12-08", section, name);
        CHECK(error_mentions(config_apply_override(config, std::format("{}.{}=0", section, name)), message));
        CHECK(error_mentions(config_load_yaml_text(config, std::format("{}:\n  {}\n", section, line), "f.yaml"),
                             "f.yaml: line 2: " + message));
        const std::string header = std::format("\n{}:\n", section);
        REQUIRE(run_file.find(header) != std::string::npos);
        run_file.insert(run_file.find(header) + header.size(), std::format("  {}\n", line));
    }
    std::ofstream(dir + "/config_full.yaml") << run_file;
    const auto settings = config_load_run_settings(dir);
    if (!settings) test::note(settings.error());
    REQUIRE(settings.has_value());
    CHECK(key_values_of(settings->config) == key_values_of(config));
}

// Four settings of the work on what a replay log's end is worth were removed on 2026-12-09 (user, after run k_0153_1000:
// "remove the code that is not needed anymore"). For a training each is an error that says so; from a run's file they are
// dropped, so that k_0153_1000's file, which holds all four (two of them not at their default), still loads.
TEST_CASE(the_settings_removed_on_december_9_are_errors_for_a_training_and_dropped_from_a_runs_file) {
    TrainerConfig config = small_valid_config();
    const std::pair<const char *, const char *> removed[] = {
        {"extensions", "log_replay_end_value: last_view"}, {"extensions", "log_replay_route_ends_with_log: true"},
        {"env", "critic_time_left: false"},                {"env", "time_limit_terminal: true"}};
    const std::string dir = scratch_dir("config_removed_settings_december_9");
    std::string run_file = config_to_yaml(config, true);
    for (const auto &[section, line] : removed) {
        const std::string name = std::string(line).substr(0, std::string(line).find(':'));
        const std::string message = std::format("the setting '{}.{}' was removed on 2026-12-09", section, name);
        CHECK(error_mentions(config_apply_override(config, std::format("{}.{}=true", section, name)), message));
        CHECK(error_mentions(config_load_yaml_text(config, std::format("{}:\n  {}\n", section, line), "f.yaml"),
                             "f.yaml: line 2: " + message));
        const std::string header = std::format("\n{}:\n", section);
        REQUIRE(run_file.find(header) != std::string::npos);
        run_file.insert(run_file.find(header) + header.size(), std::format("  {}\n", line));
    }
    std::ofstream(dir + "/config_full.yaml") << run_file;
    const auto settings = config_load_run_settings(dir);
    if (!settings) test::note(settings.error());
    REQUIRE(settings.has_value());
    CHECK(key_values_of(settings->config) == key_values_of(config));
}

// The two settings of self-play's turn gates were removed on 2026-12-14, the day they were built (user: "yes remove it"). No
// run was trained with gates, but commit c18e039 writes both keys into the files of every run: those still load.
TEST_CASE(the_settings_removed_on_december_14_are_errors_for_a_training_and_dropped_from_a_runs_file) {
    TrainerConfig config = small_valid_config();
    const std::string dir = scratch_dir("config_removed_settings_december_14");
    std::string run_file = config_to_yaml(config, true);
    for (const char *line : {"turn_gate_share: 0.0", "turn_gate_radius_max: 2.5"}) {
        const std::string name = std::string(line).substr(0, std::string(line).find(':'));
        const std::string message = std::format("the setting 'env.{}' was removed on 2026-12-14", name);
        CHECK(error_mentions(config_apply_override(config, std::format("env.{}=1", name)), message));
        CHECK(error_mentions(config_load_yaml_text(config, std::format("env:\n  {}\n", line), "f.yaml"),
                             "f.yaml: line 2: " + message));
        REQUIRE(run_file.find("\nenv:\n") != std::string::npos);
        run_file.insert(run_file.find("\nenv:\n") + 6, std::format("  {}\n", line));
    }
    std::ofstream(dir + "/config_full.yaml") << run_file;
    const auto settings = config_load_run_settings(dir);
    if (!settings) test::note(settings.error());
    REQUIRE(settings.has_value());
    CHECK(key_values_of(settings->config) == key_values_of(config));
}

// config_load_run_settings: what the evaluation programs read of a finished run. config_full.yaml comes first; a key
// the file lacks takes the value of the behaviour before the key existed (the reference's design and training data,
// and of log replay no retirement at the route's end and env's goal spacing: what its run trained), any other its
// default; extensions.optimizer, which the files of 2026-11-26 to 2026-11-30 hold, is dropped.
TEST_CASE(a_runs_settings_read_as_what_it_trained) {
    const std::string dir = scratch_dir("config_run_settings");
    auto write = [&](const char *name, const std::string &text) { std::ofstream(dir + "/" + name) << text; };
    auto read = [&](std::string_view expected_file) {
        auto settings = config_load_run_settings(dir);
        if (!settings) test::note(settings.error());
        REQUIRE(settings.has_value());
        CHECK_EQ(settings->path, dir + "/" + std::string(expected_file));
        return settings->config;
    };
    auto check_reference_design_but = [](const TrainerConfig &config, bool relu, bool rms_norm) {
        CHECK(config.policy.backbone_activation == (relu ? Activation::relu : Activation::gelu));
        CHECK(config.extensions.encoder_norm == (rms_norm ? EncoderNormKind::rms_norm : EncoderNormKind::layer_norm));
        CHECK(config.policy.fp32_heads);
        CHECK(!config.train.tf32);
        CHECK(!config.extensions.shared_network);
        CHECK(config.extensions.fp8_emulation == Fp8EmulationKind::disabled);
        CHECK(config.extensions.fp8_kernels == Fp8KernelsKind::emulated);
    };
    auto check_data = [](const TrainerConfig &config, bool log_replay, bool retire, bool spaced_35_to_350, bool lanes) {
        CHECK_EQ(config.extensions.log_replay, log_replay);
        CHECK_EQ(config.extensions.log_replay_retire_at_route_end, retire);
        CHECK(!config.extensions.log_replay_valid_starts_only);  // newer than every file checked with this
        CHECK(!config.extensions.log_replay_truncate_at_route_end);
        CHECK(!config.extensions.log_replay_top_speed_covers_log);  // newer too: no file checked with this holds the key
        CHECK_EQ(config.extensions.log_replay_min_goal_spacing.has_value(), spaced_35_to_350);
        CHECK_EQ(config.extensions.log_replay_max_goal_spacing.has_value(), spaced_35_to_350);
        CHECK(config.extensions.red_light_rule == (lanes ? RedLightRule::lanes : RedLightRule::lines));
    };

    // a run of this trainer as it is: both files, and config_full.yaml gives back every setting
    TrainerConfig trained = small_valid_config();
    trained.run_name = "today";
    write("config_full.yaml", config_to_yaml(trained, true));
    write("config.yaml", config_to_yaml(trained, false));
    CHECK(key_values_of(read("config_full.yaml")) == key_values_of(trained));

    // a Muon run of 2026-11-30 (the study's k_0109_3000): its design, momentum and the dropped optimizer setting
    write("config_full.yaml",
          "policy:\n  backbone_activation: relu\n  fp32_heads: false\ntrain:\n  tf32: true\nextensions:\n"
          "  encoder_norm: rms_norm\n  shared_network: true\n  fp8_emulation: all\n  fp8_gradient_format: e5m2\n"
          "  fp8_kernels: native\n  fp8_scaling: tensor_sticky\n  optimizer: muon\n  muon_momentum: 0.98\n"
          "  muon_update_rms: 0.4\n  muon_weight_decay: null\n");
    TrainerConfig muon_run = read("config_full.yaml");
    CHECK(muon_run.extensions.shared_network);
    CHECK(muon_run.extensions.fp8_emulation == Fp8EmulationKind::all);
    CHECK(muon_run.extensions.fp8_kernels == Fp8KernelsKind::native);
    CHECK_EQ(muon_run.extensions.muon_momentum, 0.98);

    // the files of runs from before the keys: run 1 (2026-11-20; the reference's keys only, no extensions design key),
    // the second design (2026-11-21; RMSNorm named, nothing about bf16 heads, sharing or FP8) and an AdamW run
    write("config_full.yaml", "policy:\n  backbone_activation: gelu\n  fp32_heads: true\ntrain:\n  tf32: false\n");
    check_reference_design_but(read("config_full.yaml"), false, false);
    check_data(read("config_full.yaml"), false, false, false, false);
    write("config_full.yaml", "policy:\n  backbone_activation: relu\nextensions:\n  encoder_norm: rms_norm\n");
    check_reference_design_but(read("config_full.yaml"), true, true);
    write("config_full.yaml", "extensions:\n  encoder_norm: layer_norm\n  optimizer: adamw\n");
    check_reference_design_but(read("config_full.yaml"), false, false);

    // the log-replay runs of 2026-12-04 to 2026-12-07, whose files gained a key each: k_0123_1000's has neither the
    // retirement at the route's end nor the goals' spacing nor the red-light rule, k_0124_1000's has the first,
    // k_0125_1000's the spacing too, k_0127_1000's all of them
    std::string log_replay_run = "extensions:\n  log_replay: true\n"
                                 "  log_replay_store_dir: /dev/shm/spcpp_log_replay_store\n  log_replay_ratio: 0.25\n"
                                 "  log_replay_dataset_weights: nuplan=1\n  log_replay_at_fault_collisions_only: false\n";
    write("config_full.yaml", log_replay_run);
    check_data(read("config_full.yaml"), true, false, false, false);
    log_replay_run += "  log_replay_retire_at_route_end: true\n";
    write("config_full.yaml", log_replay_run);
    check_data(read("config_full.yaml"), true, true, false, false);
    log_replay_run += "  log_replay_min_goal_spacing: 35.0\n  log_replay_max_goal_spacing: 350.0\n";
    write("config_full.yaml", log_replay_run);
    check_data(read("config_full.yaml"), true, true, true, false);
    log_replay_run += "  red_light_rule: lanes\n";
    write("config_full.yaml", log_replay_run);
    check_data(read("config_full.yaml"), true, true, true, true);
    // the runs after them: k_0129_1000's file has the starts and the truncation at the route's end
    write("config_full.yaml", log_replay_run + "  log_replay_valid_starts_only: true\n  log_replay_truncate_at_route_end: true\n");
    CHECK(read("config_full.yaml").extensions.log_replay_valid_starts_only);
    CHECK(read("config_full.yaml").extensions.log_replay_truncate_at_route_end);
    // k_0129_1000's file has no top-speed key and its ego drove the top speed as drawn; k_0151_1000's file names it
    CHECK(!read("config_full.yaml").extensions.log_replay_top_speed_covers_log);
    write("config_full.yaml", log_replay_run + "  log_replay_top_speed_covers_log: true\n");
    CHECK(read("config_full.yaml").extensions.log_replay_top_speed_covers_log);
    write("config_full.yaml", log_replay_run + "  log_replay_top_speed_covers_log: false\n");
    CHECK(!read("config_full.yaml").extensions.log_replay_top_speed_covers_log);
    // the bound on what a truncation pays, 30 by default since 2026-12-14: k_0151_1000's file has no such key,
    // k_0163_1000's names null, and both trained without one; k_0155_1000's names 30
    write("config_full.yaml", log_replay_run);
    CHECK(!read("config_full.yaml").extensions.truncation_value_max.has_value());
    write("config_full.yaml", log_replay_run + "  truncation_value_max: null\n");
    CHECK(!read("config_full.yaml").extensions.truncation_value_max.has_value());
    write("config_full.yaml", log_replay_run + "  truncation_value_max: 30.0\n");
    CHECK_EQ(read("config_full.yaml").extensions.truncation_value_max, std::optional<double>(30.0));

    // the cars and the wrecks of the training's world (config_default_env): the defaults since 2026-12-13, but a file
    // without a key is a run's from before it. k_0151_1000's has none of the three, k_0161_1000's the braking limit,
    // k_0162_1000's the range of C_acc too, k_0163_1000's all of them
    auto check_world = [&](const std::string &text, double brake_limit, double accel_scale, double wreck_share) {
        write("config_full.yaml", text);
        const SimEnvConfig env = read("config_full.yaml").env;
        CHECK_EQ(env.brake_limit_random_max_mps2.has_value, brake_limit > 0.0);
        CHECK_EQ(env.brake_limit_random_max_mps2.value, brake_limit);
        CHECK_EQ(env.accel_scale_random_max.has_value, accel_scale > 0.0);
        CHECK_EQ(env.accel_scale_random_max.value, accel_scale);
        CHECK_EQ(env.wreck_clear_share, wreck_share);
    };
    std::string world_run = log_replay_run + "env:\n  num_agents: 1024\n";
    check_world(world_run, 0.0, 0.0, 0.0);
    check_world(world_run += "  brake_limit_random_max_mps2: 11.0\n", 11.0, 0.0, 0.0);
    check_world(world_run += "  accel_scale_random_max: 3.0\n", 11.0, 3.0, 0.0);
    check_world(world_run += "  wreck_clear_share: 0.75\n", 11.0, 3.0, 0.75);
    check_world(world_run + "  brake_limit_random_max_mps2: null\n", 0.0, 3.0, 0.75);
    // the car's options (nine on by default since 2026-12-14, swerve_jerk_mps3 null by default and kept for k_0167 to k_0169):
    // k_0163_1000's file has none of the ten, k_0168_1000's all ten including swerve_jerk_mps3
    auto read_car = [&](const std::string &text) {
        write("config_full.yaml", text);
        return read("config_full.yaml").env;
    };
    const SimEnvConfig old_car = read_car(world_run);
    CHECK(!old_car.steer_limit_random_max_rad.has_value && !old_car.lateral_limit_random_max_mps2.has_value);
    CHECK(!old_car.swerve_jerk_mps3.has_value && !old_car.grip_circle && !old_car.obs_measured_motion);
    CHECK(!old_car.rear_axle_random_max_ratio.has_value && !old_car.understeer_random_max_s2pm2.has_value);
    CHECK(!old_car.steer_lag_random_max_s.has_value && !old_car.accel_lag_random_max_s.has_value);
    CHECK(!old_car.steer_offset_random_max_rad.has_value);
    const std::string default_car_yaml =
        world_run + "  steer_limit_random_max_rad: 0.85\n  lateral_limit_random_max_mps2: 8.0\n"
                    "  grip_circle: true\n  rear_axle_random_max_ratio: 0.34\n  understeer_random_max_s2pm2: 0.002\n"
                    "  steer_lag_random_max_s: 0.3\n  accel_lag_random_max_s: 0.3\n  steer_offset_random_max_rad: 0.07\n"
                    "  obs_measured_motion: true\n";
    const SimEnvConfig new_car = read_car(default_car_yaml);
    TrainerConfig with_new_car, defaults;
    with_new_car.env = new_car;
    with_new_car.env.num_agents = defaults.env.num_agents;  // the file names its own count
    CHECK(differing_keys(with_new_car, defaults).empty());
    // the comfort term without gas (2026-12-14): a file from before the key is a run's that counted the gas
    CHECK(!read_car(default_car_yaml).comfort_ignores_gas);
    CHECK(!read_car(default_car_yaml + "  comfort_ignores_gas: false\n").comfort_ignores_gas);
    CHECK(read_car(default_car_yaml + "  comfort_ignores_gas: true\n").comfort_ignores_gas);
    const SimEnvConfig swerve_car = read_car(default_car_yaml + "  swerve_jerk_mps3: 15.0\n");
    CHECK(swerve_car.swerve_jerk_mps3.has_value);
    CHECK_EQ(swerve_car.swerve_jerk_mps3.value, 15.0);

    // the reference's own run: only config.yaml, with no extensions section at all
    std::filesystem::remove(dir + "/config_full.yaml");
    TrainerConfig reference_run = small_reference_config();
    write("config.yaml", config_to_yaml(reference_run, false));
    reference_run.extensions.log_replay_retire_at_route_end = false;  // of keys the reference never had, as before them
    reference_run.extensions.log_replay_valid_starts_only = false;
    reference_run.extensions.log_replay_truncate_at_route_end = false;
    reference_run.extensions.log_replay_top_speed_covers_log = false;
    reference_run.extensions.log_replay_min_goal_spacing.reset();
    reference_run.extensions.log_replay_max_goal_spacing.reset();
    CHECK(key_values_of(read("config.yaml")) == key_values_of(reference_run));

    // errors name the file and the line
    write("config.yaml", "train:\n  learning_rat: 1\n");
    CHECK(error_mentions(config_load_run_settings(dir).transform([](const RunSettings &) {}),
                         "config.yaml: line 2: unknown setting 'train.learning_rat'"));
    CHECK(error_mentions(config_load_run_settings(dir + "/missing").transform([](const RunSettings &) {}),
                         "cannot open config file"));
}
