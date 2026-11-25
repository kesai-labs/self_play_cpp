// The configuration of the C++ self-play evaluation (src/eval/eval_config.hpp) against the reference:
//   - EvalConfig has exactly the keys and defaults of the eval: section of the reference checkout's
//     opengigaflow.yaml, except benchmark_config (the reference's benchmark file is this repository's
//     src/eval/benchmark.yaml);
//   - the benchmark file (src/eval/benchmark.yaml) reads as the reference reads it, and malformed files are refused
//     with the line;
//   - eval_setup resolves the env, the seeds, the scenario count and the worker windows exactly as the reference's
//     eval did for the eval traces (tests/golden/eval/trace_*.txt: every env kwarg of the workers);
//   - the shard and worker plans of parallel_eval.py and evaluation_utils.
#include "eval/eval_config.hpp"
#include "tests/env/eval_trace_golden.hpp"
#include "tests/harness/test_harness.hpp"

#include <filesystem>
#include <fstream>
#include <print>
#include <sstream>

namespace {

using namespace spc;

const std::string kBenchmarkFile = std::string(SPC_REPO_ROOT) + "/src/eval/benchmark.yaml";
const std::string kReferenceYaml = std::string(SPC_REFERENCE_ROOT) + "/opengigaflow/config/opengigaflow.yaml";

std::string read_file(const std::string &path) {
    std::ifstream file(path);
    SPC_CHECK(file.good(), "cannot open {}", path);
    std::ostringstream text;
    text << file.rdbuf();
    return text.str();
}

std::vector<cfg::KeyValue> key_values(const auto &object) {
    std::vector<cfg::KeyValue> values;
    cfg::collect_key_values(object, "", values);
    return values;
}

bool same_settings(const std::vector<cfg::KeyValue> &actual, const std::vector<cfg::KeyValue> &expected) {
    bool same = actual.size() == expected.size();
    for (size_t index = 0; same && index < actual.size(); ++index) {
        if (actual[index].path != expected[index].path || actual[index].value_text != expected[index].value_text) {
            std::print(stderr, "  {} = {}, expected {} = {}\n", actual[index].path, actual[index].value_text,
                       expected[index].path, expected[index].value_text);
            same = false;
        }
    }
    return same;
}

BenchmarkFile reference_benchmark_file() {
    auto file = load_benchmark_file(kBenchmarkFile);
    SPC_CHECK(file.has_value(), "{}", file.error());
    return *file;
}

// A run directory whose settings are the reference's defaults (what the trace goldens' evaluations ran with: the
// exporter starts from the defaults instead of a checkpoint's config) and a model file to point at.
std::string make_default_run_dir(const std::string &name) {
    const std::string run_dir = std::string(SPC_TEST_OUTPUT_DIR) + "/" + name;
    std::filesystem::create_directories(run_dir);
    std::ofstream(run_dir + "/config_full.yaml") << config_to_yaml(TrainerConfig{}, true);  // as the trainer
    std::ofstream(run_dir + "/config.yaml") << config_to_yaml(TrainerConfig{}, false);      // writes both
    std::ofstream(run_dir + "/final_model.safetensors") << "not read by eval_setup";
    return run_dir;
}

}  // namespace

TEST_CASE(eval_config_has_the_reference_keys_and_defaults) {
    auto entries = cfg::parse_yaml_subset(read_file(kReferenceYaml), {});
    REQUIRE(entries.has_value());
    EvalConfig from_yaml;
    int eval_keys = 0;
    for (const cfg::YamlEntry &entry : *entries) {
        if (!entry.path.starts_with("eval.")) continue;
        ++eval_keys;
        const cfg::SetResult result = cfg::set_by_path(from_yaml, std::string_view(entry.path).substr(5), entry.value_text);
        CHECK(result.status == cfg::SetStatus::applied);
        if (result.status != cfg::SetStatus::applied) std::print(stderr, "  {}: {}\n", entry.path, result.message);
    }
    CHECK_EQ(eval_keys, (int) key_values(EvalConfig{}).size());  // no key of the YAML is missing here, none extra
    // the one intended difference: the reference's benchmark file is this repository's src/eval/benchmark.yaml
    CHECK_EQ(from_yaml.benchmark_config, std::string("opengigaflow/config/evaluation/benchmark.yaml"));
    CHECK_EQ(EvalConfig{}.benchmark_config, std::string("src/eval/benchmark.yaml"));
    from_yaml.benchmark_config = EvalConfig{}.benchmark_config;
    CHECK(same_settings(key_values(from_yaml), key_values(EvalConfig{})));
}

TEST_CASE(the_reference_benchmark_file_reads_completely) {
    const BenchmarkFile file = reference_benchmark_file();
    std::vector<std::string> names;
    for (const BenchmarkDefinition &benchmark : file.benchmarks) names.push_back(benchmark.name);
    CHECK(names == std::vector<std::string>({"selfplay", "selfplay_fast", "carla_render", "womd_multi", "womd_single",
                                             "nuplan_multi", "nuplan_single"}));
    const BenchmarkDefinition &selfplay = file.benchmarks[0];
    CHECK_EQ(selfplay.seed, 42);
    CHECK_EQ(selfplay.num_scenarios, 80000);
    CHECK_EQ(file.benchmarks[1].num_scenarios, 250);
    CHECK(file.env.size() > 30);
    bool found = false;
    for (const cfg::YamlEntry &entry : selfplay.env) {
        if (entry.path == "scenario_length") found = entry.value_text == "9000";
    }
    CHECK(found);
    // quoted values keep their quotes until a config parses them
    for (const cfg::YamlEntry &entry : file.env) {
        if (entry.path == "goal_source") CHECK_EQ(entry.value_text, std::string("\"route\""));
    }
}

TEST_CASE(malformed_benchmark_files_are_refused_with_the_line) {
    auto refused = [](std::string_view text, std::string_view expected_part) {
        auto file = parse_benchmark_file(text, "test.yaml");
        if (file.has_value()) return false;
        if (file.error().find(expected_part) == std::string::npos) {
            std::print(stderr, "  error '{}' lacks '{}'\n", file.error(), expected_part);
            return false;
        }
        return true;
    };
    CHECK(refused("env:\n  a: 1\nother:\n  b: 2\n", "line 3"));                           // unknown section
    CHECK(refused("env:\n   a: 1\n", "line 2"));                                           // three spaces
    CHECK(refused("benchmarks:\n  - name: x\n    num_scenarios: 1\n    colour: red\n", "line 4"));
    CHECK(refused("benchmarks:\n  - name: x\n    num_scenarios: [1, 2]\n", "line 3"));     // flow collection
    CHECK(refused("benchmarks:\n  - name: x\n    seed: 4.5\n    num_scenarios: 3\n", "line 3"));
    CHECK(refused("benchmarks:\n  - name: x\n", "positive num_scenarios"));
    auto fine = parse_benchmark_file("# c\nenv:\n  a: 1  # c\nbenchmarks:\n  - name: 'x'\n    seed: 3\n"
                                     "    num_scenarios: 2\n    env:\n      b: \"q # r\"\n",
                                     "test.yaml");
    REQUIRE(fine.has_value());
    CHECK_EQ(fine->benchmarks[0].name, std::string("x"));
    CHECK_EQ(fine->benchmarks[0].env[0].value_text, std::string("\"q # r\""));
}

TEST_CASE(shard_and_worker_plans_are_the_references) {
    // parallel_eval.py plan_shards(80000, 8) and (10, 3); evaluation_utils plans 10,000 scenarios over 60 workers
    std::vector<EvalShard> shards = eval_plan_shards(80000, 8);
    CHECK_EQ(shards[3].scenario_offset, 30000);
    CHECK_EQ(shards[7].num_scenarios, 10000);
    shards = eval_plan_shards(10, 3);
    CHECK(shards[0].num_scenarios == 4 && shards[1].scenario_offset == 4 && shards[2].scenario_offset == 7);
    std::vector<EvalWindow> windows = eval_plan_windows(10000, 60, 30000);
    CHECK(windows[0].starting_map == 30000 && windows[0].num_eval_scenarios == 167);
    CHECK(windows[39].num_eval_scenarios == 167 && windows[40].num_eval_scenarios == 166);
    CHECK(windows[59].starting_map + windows[59].num_eval_scenarios == 40000);
}

TEST_CASE(the_run_directory_is_found_like_the_references) {
    const std::string run_dir = make_default_run_dir("run_dir_lookup");
    std::filesystem::create_directories(run_dir + "/models");
    CHECK_EQ(eval_resolve_run_dir(run_dir + "/models/model_000050.safetensors"), run_dir);  // no config.yaml in models/
    CHECK_EQ(eval_resolve_run_dir(run_dir + "/final_model.safetensors"), run_dir);
    CHECK_EQ(eval_resolve_run_dir(run_dir + "/models/../final_model.safetensors"), run_dir);
}

// eval_setup gives every worker exactly the env kwargs the reference's eval gave its workers in the trace cases
// (defaults as the run's settings, the benchmark file, the command line, a shard offset and a capped batch).
TEST_CASE(eval_setup_resolves_the_trace_cases_as_the_reference) {
    for (const char *name : {"selfplay_small", "selfplay_offset_capped"}) {
        const golden::EvalTraceCase trace = golden::load_eval_trace_case(name);
        const std::string run_dir = make_default_run_dir(std::string("setup_") + name);
        std::vector<std::string> overrides = trace.overrides;
        overrides.push_back("load_model_path=" + run_dir + "/final_model.safetensors");
        auto arguments = eval_parse_arguments(overrides);
        REQUIRE(arguments.has_value());
        BenchmarkFile file = reference_benchmark_file();
        for (BenchmarkDefinition &benchmark : file.benchmarks) {  // what the exporter sets on the loaded benchmark
            for (const std::string &setting : trace.benchmark_env) {
                const size_t equals = setting.find('=');
                benchmark.env.push_back({setting.substr(0, equals), setting.substr(equals + 1), 0});
            }
        }
        golden::use_eval_resources();
        auto setup = eval_setup(*arguments, trace.benchmark, file, std::nullopt,
                                trace.scenario_offset != 0 ? std::optional<int>(trace.scenario_offset) : std::nullopt);
        if (!setup) std::print(stderr, "  {}: {}\n", name, setup.error());
        REQUIRE(setup.has_value());
        CHECK(same_settings(key_values(setup->env), key_values(trace.env_config)));
        CHECK(setup->max_scenarios_per_batch == trace.max_scenarios_per_batch);
        CHECK_EQ(setup->num_scenarios, (int64_t) trace.num_scenarios);
        CHECK_EQ(setup->train_seed, trace.train_seed);
        CHECK_EQ(setup->vec_seed, trace.vec_seed);
        CHECK_EQ(setup->worker_count, trace.worker_count);
        REQUIRE(setup->windows.size() == trace.windows.size());
        for (size_t worker = 0; worker < trace.windows.size(); ++worker) {
            CHECK_EQ(setup->windows[worker].starting_map, trace.windows[worker].starting_map);
            CHECK_EQ(setup->windows[worker].num_eval_scenarios, trace.windows[worker].num_eval_scenarios);
        }
    }
}

TEST_CASE(what_spc_eval_does_not_do_is_refused) {
    const std::string run_dir = make_default_run_dir("refusals");
    const BenchmarkFile file = reference_benchmark_file();
    golden::use_eval_resources();
    auto setup_with = [&](std::vector<std::string> overrides, std::string_view benchmark = "selfplay_fast") {
        overrides.push_back("load_model_path=" + run_dir + "/final_model.safetensors");
        auto arguments = eval_parse_arguments(overrides);
        if (!arguments) return std::string(arguments.error());
        auto setup = eval_setup(*arguments, benchmark, file, std::nullopt, std::nullopt);
        return setup ? std::string() : setup.error();
    };
    const std::string plain_error = setup_with({});
    CHECK(plain_error.empty());
    if (!plain_error.empty()) std::print(stderr, "  {}\n", plain_error);
    CHECK(!setup_with({"eval.render_scenarios=true"}).empty());          // pages of every scenario
    CHECK(!setup_with({"eval.failure_replay_csv=metrics.csv"}).empty()); // pages from an earlier evaluation
    CHECK(!setup_with({"eval.render_filter=no_such_metric"}).empty());   // not a column of episode_metrics.csv
    CHECK(!setup_with({"eval.render_filter=,"}).empty());
    CHECK(!setup_with({"eval.capture_observations_agents=some"}).empty());
    CHECK(!setup_with({"eval.max_rendered_failures=0"}).empty());
    CHECK(!setup_with({"eval.action_selection=sample"}).empty());
    CHECK(!setup_with({}, "womd_multi").empty());                       // replay simulation
    CHECK(!setup_with({}, "no_such_benchmark").empty());
    CHECK(!setup_with({"vec.num_envs=3", "vec.batch_size=2"}).empty()); // does not divide the workers
    CHECK(!setup_with({"eval.no_such_key=1"}).empty());
    // the model must be the trainer's safetensors file
    auto arguments = eval_parse_arguments(std::vector<std::string>{"load_model_path=" + run_dir + "/final_model.pt"});
    REQUIRE(arguments.has_value());
    CHECK(!eval_setup(*arguments, "selfplay_fast", file, std::nullopt, std::nullopt).has_value());
}

// The replay settings as the reference's job sets them, and the selection of a shard's failures.
TEST_CASE(replay_settings_resolve_and_select_the_failures) {
    const std::string run_dir = make_default_run_dir("replay_settings");
    const BenchmarkFile file = reference_benchmark_file();
    golden::use_eval_resources();
    auto setup_with = [&](std::vector<std::string> overrides) {
        overrides.push_back("load_model_path=" + run_dir + "/final_model.safetensors");
        auto arguments = eval_parse_arguments(overrides);
        REQUIRE(arguments.has_value());
        auto setup = eval_setup(*arguments, "selfplay_fast", file, std::nullopt, std::nullopt);
        if (!setup) std::print(stderr, "  {}\n", setup.error());
        REQUIRE(setup.has_value());
        return *setup;
    };
    const EvalSetup plain = setup_with({});
    CHECK(plain.replay.render_filter_columns.empty());
    CHECK(!plain.replay.capture_observations);
    CHECK_EQ(plain.replay.wave_size, 16);
    CHECK_EQ(plain.replay.writer_count, 4);
    const EvalSetup job = setup_with({"eval.render_filter=all_infractions", "eval.capture_observations=true",
                                      "eval.capture_observations_agents=infracting", "eval.max_rendered_failures=2",
                                      "eval.observation_replay_wave_size=8", "eval.keep_zlib_replays=true"});
    CHECK(job.replay.render_filter_columns
          == (std::vector<std::string>{"collision_rate", "at_fault_collision_rate", "offroad_rate",
                                       "red_light_violation_rate", "stop_sign_violation_rate"}));
    CHECK(job.replay.capture_observations);
    CHECK(job.replay.infracting_observations);
    CHECK(job.replay.max_rendered_failures == std::optional<int>(2));
    CHECK_EQ(job.replay.wave_size, 8);
    const std::string yaml = eval_setup_to_yaml(job);
    CHECK(yaml.find("render_filter: \"collision_rate,at_fault_collision_rate,offroad_rate,red_light_violation_rate,"
                    "stop_sign_violation_rate\"\n") != std::string::npos);
    CHECK(yaml.find("capture_observations_agents: infracting\n") != std::string::npos);

    // eval_select_failures: the filter's rows in their order, the first max_rendered_failures of them
    std::vector<EvalReportRow> rows(5);
    for (size_t row = 0; row < rows.size(); ++row) {
        rows[row].values.count = sim_log_key_count(1);
        rows[row].seed = row + 1;
    }
    int collision_key = -1;
    for (int key = 0; key < sim_log_key_count(1); ++key) {
        if (std::string_view(sim_log_key_name(key)) == "collision_rate") collision_key = key;
    }
    REQUIRE(collision_key >= 0);
    for (size_t row : {1u, 2u, 4u}) rows[row].values.values[collision_key] = 0.02f;
    const std::vector<EvalReportRow> selected = eval_select_failures(job.replay, rows);
    REQUIRE(selected.size() == 2);
    CHECK_EQ(selected[0].seed, 2u);
    CHECK_EQ(selected[1].seed, 3u);
    CHECK_EQ(eval_select_failures(setup_with({"eval.render_filter=collision_rate"}).replay, rows).size(), 3u);
    CHECK(eval_select_failures(plain.replay, rows).empty());
}

