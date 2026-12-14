// The configuration of the C++ self-play evaluation (src/eval/eval_config.hpp) against the reference's (until
// 2026-11-25 a case also compared EvalConfig's keys and defaults with the reference checkout's opengigaflow.yaml):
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

namespace {

using namespace spc;

const std::string kBenchmarkFile = std::string(SPC_REPO_ROOT) + "/src/eval/benchmark.yaml";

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
// exporter starts from the defaults instead of a checkpoint's config; the reference's design is
// config_set_reference_design's since 2026-12-01, its world config_set_reference_data's since 2026-12-13) and a model
// file to point at.
std::string make_default_run_dir(const std::string &name) {
    const std::string run_dir = std::string(SPC_TEST_OUTPUT_DIR) + "/" + name;
    std::filesystem::create_directories(run_dir);
    TrainerConfig reference;
    config_set_reference_design(reference);
    config_set_reference_data(reference);
    std::ofstream(run_dir + "/config_full.yaml") << config_to_yaml(reference, true);  // as the trainer
    std::ofstream(run_dir + "/config.yaml") << config_to_yaml(reference, false);      // writes both
    std::ofstream(run_dir + "/final_model.safetensors") << "not read by eval_setup";
    return run_dir;
}

}  // namespace

TEST_CASE(the_reference_benchmark_file_reads_completely) {
    const BenchmarkFile file = reference_benchmark_file();
    std::vector<std::string> names;
    for (const BenchmarkDefinition &benchmark : file.benchmarks) names.push_back(benchmark.name);
    CHECK(names == std::vector<std::string>({"selfplay", "selfplay_fast", "carla_render", "womd_multi", "womd_single",
                                             "nuplan_multi", "nuplan_single"}));
    const BenchmarkDefinition &selfplay = file.benchmarks[0];
    CHECK_EQ(selfplay.seed, 42);
    CHECK_EQ(selfplay.num_scenarios, 20000);  // the reference's 80,000 until 2026-12-04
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
// Golden update mode: the case's setup lines (num_scenarios, the seeds, workers, env, window) are written first from
// what eval_setup resolves for the case's inputs; test_eval_trace_parity then writes the outputs (CTest DEPENDS).
TEST_CASE(eval_setup_resolves_the_trace_cases_as_the_reference) {
    for (const char *name : {"selfplay_small", "selfplay_offset_capped"}) {
        // the inputs (case, benchmark, overrides, benchmark_env, scenario_offset); the setup lines are compared below
        const golden::EvalTraceCase inputs = golden::load_eval_trace_case(name, !test::updating_goldens());
        const std::string run_dir = make_default_run_dir(std::string("setup_") + name);
        std::vector<std::string> overrides = inputs.overrides;
        overrides.push_back("load_model_path=" + run_dir + "/final_model.safetensors");
        auto arguments = eval_parse_arguments(overrides);
        REQUIRE(arguments.has_value());
        BenchmarkFile file = reference_benchmark_file();
        for (BenchmarkDefinition &benchmark : file.benchmarks) {  // what the exporter sets on the loaded benchmark
            for (const std::string &setting : inputs.benchmark_env) {
                const size_t equals = setting.find('=');
                benchmark.env.push_back({setting.substr(0, equals), setting.substr(equals + 1), 0});
            }
        }
        golden::use_eval_resources();
        auto setup = eval_setup(*arguments, inputs.benchmark, file, std::nullopt,
                                inputs.scenario_offset != 0 ? std::optional<int>(inputs.scenario_offset) : std::nullopt);
        if (!setup) std::print(stderr, "  {}: {}\n", name, setup.error());
        REQUIRE(setup.has_value());
        if (test::updating_goldens()) {
            const golden::EvalTraceSetup resolved{.num_scenarios = setup->num_scenarios,
                                                  .train_seed = setup->train_seed,
                                                  .vec_seed = setup->vec_seed,
                                                  .worker_count = setup->worker_count,
                                                  .env_config = setup->env,
                                                  .max_scenarios_per_batch = setup->max_scenarios_per_batch,
                                                  .windows = setup->windows};
            const std::string path = golden::eval_golden_path(std::string("trace_") + name + ".txt");
            test::write_golden_file(path, golden::eval_trace_text_with_setup(golden::read_golden_file(path), name, resolved));
        }
        const golden::EvalTraceCase trace = golden::load_eval_trace_case(name);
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

// A run that trained with parking goals is evaluated without them: every last goal counts at any speed. Another run keeps the
// reference's rule (the benchmark's goal_speed).
TEST_CASE(a_run_with_parking_goals_is_evaluated_without_one) {
    const BenchmarkFile file = reference_benchmark_file();
    golden::use_eval_resources();
    for (const bool parking : {false, true}) {
        const std::string run_dir = make_default_run_dir(parking ? "parking_goals" : "no_parking_goals");
        if (parking) {
            TrainerConfig run;
            run.env.parking_goal_share = SimOptionalDouble{true, 0.1};
            std::ofstream(run_dir + "/config_full.yaml") << config_to_yaml(run, true);
        }
        auto arguments = eval_parse_arguments(std::vector<std::string>{"load_model_path=" + run_dir + "/final_model.safetensors"});
        REQUIRE(arguments.has_value());
        auto setup = eval_setup(*arguments, "selfplay_fast", file, std::nullopt, std::nullopt);
        if (!setup) std::print(stderr, "  {}\n", setup.error());
        REQUIRE(setup.has_value());
        CHECK_EQ(setup->env.parking_goal_share.has_value, parking);
        CHECK_EQ(setup->env.parking_goal_share.value, 0.0);
        CHECK_EQ(setup->env.goal_speed, 3.0);
    }
}

// A run whose comfort term left the gas out (env.comfort_ignores_gas) is scored as every other run: the benchmark file counts
// it. The command line can still ask for the run's own rule.
TEST_CASE(a_run_trained_without_gas_in_the_comfort_term_is_scored_with_it) {
    const BenchmarkFile file = reference_benchmark_file();
    golden::use_eval_resources();
    const std::string run_dir = make_default_run_dir("comfort_ignores_gas");
    TrainerConfig run;
    run.env.comfort_ignores_gas = true;
    std::ofstream(run_dir + "/config_full.yaml") << config_to_yaml(run, true);
    for (const bool asked : {false, true}) {
        std::vector<std::string> command = {"load_model_path=" + run_dir + "/final_model.safetensors"};
        if (asked) command.push_back("env.comfort_ignores_gas=true");
        auto arguments = eval_parse_arguments(command);
        REQUIRE(arguments.has_value());
        for (const char *benchmark : {"selfplay", "selfplay_fast"}) {
            auto setup = eval_setup(*arguments, benchmark, file, std::nullopt, std::nullopt);
            if (!setup) std::print(stderr, "  {}\n", setup.error());
            REQUIRE(setup.has_value());
            CHECK(setup->run_config.env.comfort_ignores_gas);
            CHECK_EQ(setup->env.comfort_ignores_gas, asked);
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
    // at most 10 pages per shard unless the command line says otherwise (the reference: null, every one)
    CHECK(plain.replay.max_rendered_failures == std::optional<int>(10));
    CHECK(eval_setup_to_yaml(plain).find("max_rendered_failures: 10\n") != std::string::npos);
    const EvalSetup uncapped = setup_with({"eval.max_rendered_failures=null"});
    CHECK(!uncapped.replay.max_rendered_failures.has_value());
    CHECK(eval_setup_to_yaml(uncapped).find("max_rendered_failures: null\n") != std::string::npos);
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

    // a shard whose 25 episodes all failed: the default keeps the first 10 in episode order, null every one
    std::vector<EvalReportRow> failed(25);
    for (size_t row = 0; row < failed.size(); ++row) {
        failed[row].values.count = sim_log_key_count(1);
        failed[row].seed = row + 1;
        failed[row].values.values[collision_key] = 0.01f;
    }
    const std::vector<EvalReportRow> capped =
        eval_select_failures(setup_with({"eval.render_filter=all_infractions"}).replay, failed);
    REQUIRE(capped.size() == 10);
    for (size_t row = 0; row < capped.size(); ++row) CHECK_EQ(capped[row].seed, row + 1);
    CHECK_EQ(eval_select_failures(
                 setup_with({"eval.render_filter=all_infractions", "eval.max_rendered_failures=null"}).replay, failed)
                 .size(),
             25u);
}

