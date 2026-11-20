// Tests of the trainer configuration: defaults equal the reference YAML, files and overrides load, validation rules.
#include "config/trainer_config.hpp"
#include "config/yaml_subset.hpp"
#include "tests/harness/test_harness.hpp"

#include <array>
#include <fstream>
#include <map>
#include <sstream>

namespace {

using namespace spc;

const char *REFERENCE_YAML_PATH = SPC_REFERENCE_ROOT "/opengigaflow/config/opengigaflow.yaml";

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

bool error_mentions(const ConfigResult &result, std::string_view text) {
    return !result.has_value() && result.error().find(text) != std::string::npos;
}

}  // namespace

TEST_CASE(defaults_equal_the_reference_yaml) {
    std::string yaml_text = read_file(REFERENCE_YAML_PATH);
    REQUIRE(!yaml_text.empty());

    const TrainerConfig defaults;
    TrainerConfig loaded;
    ConfigResult load_result = config_load_yaml_text(loaded, yaml_text, REFERENCE_YAML_PATH);
    if (!load_result) test::note(load_result.error());
    REQUIRE(load_result.has_value());

    // every value the YAML sets equals our compiled-in default
    std::map<std::string, std::string> default_values = key_values_of(defaults);
    std::map<std::string, std::string> loaded_values = key_values_of(loaded);
    for (const auto &[path, default_text] : default_values) {
        if (loaded_values[path] != default_text) {
            test::note(std::format("{}: default {} but the reference YAML says {}", path, default_text, loaded_values[path]));
        }
        CHECK(loaded_values[path] == default_text);
    }

    // every parameter of ours outside `runtime` is present in the YAML (so a renamed or removed key is noticed)
    constexpr std::array<std::string_view, 3> ignored = {"eval", "git", "no_model_upload"};
    auto entries = cfg::parse_yaml_subset(yaml_text, ignored);
    REQUIRE(entries.has_value());
    std::map<std::string, int> yaml_paths;
    for (const cfg::YamlEntry &entry : *entries) yaml_paths[entry.path] = entry.line_number;
    for (const auto &[path, default_text] : default_values) {
        if (path.starts_with("runtime.")) continue;
        if (!yaml_paths.contains(path)) test::note(std::format("{} is not in the reference YAML", path));
        CHECK(yaml_paths.contains(path));
    }
}

TEST_CASE(defaults_keep_the_declaration_order_of_the_reference_yaml) {
    std::string yaml_text = read_file(REFERENCE_YAML_PATH);
    constexpr std::array<std::string_view, 3> ignored = {"eval", "git", "no_model_upload"};
    auto entries = cfg::parse_yaml_subset(yaml_text, ignored);
    REQUIRE(entries.has_value());
    std::vector<cfg::KeyValue> key_values;
    cfg::collect_key_values(TrainerConfig{}, "", key_values);
    size_t entry_idx = 0;
    for (const cfg::KeyValue &key_value : key_values) {
        if (key_value.path.starts_with("runtime.")) continue;
        REQUIRE(entry_idx < entries->size());
        CHECK_EQ(key_value.path, (*entries)[entry_idx].path);
        ++entry_idx;
    }
    CHECK_EQ(entry_idx, entries->size());
}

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
    CHECK_EQ(sizes.schedule_epochs, (int64_t) 1000000000000 / 16777216);
    // DDP divides total_timesteps by the world size
    CHECK_EQ(config_resolve_sizes(config, 8).rank_total_timesteps, (int64_t) 125000000000);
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

    TrainerConfig reloaded;
    ConfigResult result = config_load_yaml_text(reloaded, config_to_yaml(config, true), "round trip");
    if (!result) test::note(result.error());
    REQUIRE(result.has_value());
    CHECK(key_values_of(reloaded) == key_values_of(config));

    // without the runtime section the text has only keys the reference knows
    std::string reference_yaml = config_to_yaml(config, false);
    CHECK(reference_yaml.find("runtime:") == std::string::npos);
    CHECK(reference_yaml.find("train:") != std::string::npos);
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

TEST_CASE(validation_rejects_settings_this_trainer_does_not_implement) {
    auto rejects = [](auto &&change, std::string_view key) {
        TrainerConfig config = small_valid_config();
        change(config);
        ConfigResult result = config_validate(config);
        bool rejected = error_mentions(result, key);
        if (!rejected) test::note(std::format("expected a complaint about {}", key));
        return rejected;
    };
    CHECK(rejects([](TrainerConfig &config) { config.policy.encoder_activation = Activation::tanh; }, "policy.encoder_activation"));
    CHECK(rejects([](TrainerConfig &config) { config.policy.backbone_layer_norm = true; }, "policy.backbone_layer_norm"));
    CHECK(rejects([](TrainerConfig &config) { config.policy.action_type = ActionType::continuous; }, "policy.action_type"));
    CHECK(rejects([](TrainerConfig &config) { config.policy.lane_input_size = 512; }, "policy.lane_input_size"));
    CHECK(rejects([](TrainerConfig &config) { config.policy.fp32_heads = false; }, "policy.fp32_heads"));
    CHECK(rejects([](TrainerConfig &config) { config.train.precision = Precision::float32; }, "train.precision"));
    CHECK(rejects([](TrainerConfig &config) { config.train.rollout_dtype = RolloutDtype::float32; }, "train.rollout_dtype"));
    CHECK(rejects([](TrainerConfig &config) { config.train.device = "cpu"; }, "train.device"));
    CHECK(rejects([](TrainerConfig &config) { config.train.batch_size = cfg::AutoOr<int64_t>::of(2 * 4 * 256 * 64); }, "train.batch_size"));
    CHECK(rejects([](TrainerConfig &config) { config.wandb = true; }, "wandb"));
}
