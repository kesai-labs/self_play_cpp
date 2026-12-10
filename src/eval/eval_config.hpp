// What spc_eval evaluates: the port of the configuration steps of the reference's evaluation (PufferDrive
// opengigaflow/rl.py eval, ocean/evaluation_utils/evaluation_utils.py load_benchmark_config,
// load_checkpoint_architecture, build_benchmark_args and _plan_benchmark_eval_workers, scripts/parallel_eval.py
// plan_shards). The order in which settings win is the reference's:
//
//   1. the run's own settings: the model's policy (with the trainer's extensions) and every env key of the run's
//      config_full.yaml (or config.yaml for a run without one, such as the reference's own runs);
//   2. the benchmark file's env section, then the benchmark's env;
//   3. the eval.* overrides that are set (eval.reward_comfort, ...; eval.dt rescales the scenario length);
//   4. env.num_agents = eval.num_agents;
//   5. the command line's overrides once more (as Hydra/OmegaConf merges them after the benchmark);
//   6. eval mode, the benchmark's seed for both seeds, and for a shard with scenario_offset > 0 the seed
//      (seed + offset) % 2^31 (rl.py: "identical seeds make every shard re-draw the same scenarios").
//
// Only the self-play benchmarks' code path is ported (gigaflow simulation, sim_api.h "Eval mode"); a benchmark
// that needs anything else is refused with the reason.
#pragma once

#include "config/reflect.hpp"
#include "config/trainer_config.hpp"
#include "config/yaml_subset.hpp"
#include "env/eval_worker.hpp"
#include "eval/eval_report.hpp"
#include "sim/sim_env_config.h"

#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace spc {

enum class EvalActionSelection { sample, mode, mean };

// The eval: section of the reference's opengigaflow.yaml: every key with the reference's default (a test compared
// them with the reference checkout's opengigaflow/config/opengigaflow.yaml until 2026-11-25), except
// benchmark_config (the reference's benchmark file lives in this repository as src/eval/benchmark.yaml) and
// max_rendered_failures (below). Keys that only the Python tooling
// uses (the replay pages, the failure re-runs) are declared so that the reference's files and command lines load, and
// refused by eval_setup when they ask for something spc_eval does not do.
struct EvalConfig {
    [[=cfg::positive]] int num_agents = 256;              // rows of a worker (scenarios of max_agents_per_env each)
    [[=cfg::positive]] int max_sdc_replay_workers = 4;    // replay benchmarks only
    [[=cfg::nonempty]] std::string benchmark_config = "src/eval/benchmark.yaml";  // resolve_resource_path
    std::optional<std::string> benchmarks;               // the command line names the benchmark instead
    std::optional<std::string> map_dir;                  // replaces env.map_dir of the benchmark
    [[=cfg::positive]] std::optional<int64_t> num_scenarios;  // replaces the benchmark's num_scenarios
    std::optional<double> reward_comfort;                // these replace the benchmark's env value when set
    std::optional<double> reward_lane_center;
    [[=cfg::positive]] std::optional<double> dt;         // also rescales scenario_length to the same duration
    std::optional<double> goal_radius;
    std::optional<double> base_max_speed_mps;
    std::optional<std::string> goal_regen_mode;
    std::optional<std::string> goal_source;
    std::optional<double> goal_speed;
    std::optional<double> min_goal_spacing;
    std::optional<double> max_goal_spacing;
    std::optional<int> obs_slots_partners_n;
    std::optional<bool> disable_red_light_infractions;
    std::optional<bool> disable_stop_sign_infractions;
    std::optional<std::string> output_name;              // results folder "<benchmark>_<output_name>"
    [[=cfg::nonempty]] std::string output_dir_name = "eval";  // results folder inside the run directory
    [[=cfg::nonnegative]] int scenario_offset = 0;       // first scenario of this process (sharding)
    std::optional<std::string> output_subdir;            // instead of the time stamp
    bool render_scenarios = false;                       // pages of every scenario: not in spc_eval
    bool keep_zlib_replays = false;                      // no effect: spc_eval writes the pages directly
    std::optional<std::string> render_filter;            // pages of the episodes it selects (EvalReplaySettings)
    // Pages per shard at most: the first episodes the filter selects, in episode order; null renders every one (the
    // reference's default). A page takes 430 to 770 MB with observations. The evaluations of the full runs up to
    // 2026-11-26 selected at most 23 episodes on a shard, but a weak policy selected 6,613 in all and its pages
    // filled the cluster's 5 TiB home quota (AGENTS.md section 9.3). With 10, 8 shards write at most 80 pages
    // (20 until 2026-12-10, halved on the user's word).
    [[=cfg::positive]] std::optional<int> max_rendered_failures = 10;
    std::optional<std::string> failure_replay_csv;       // pages from an earlier evaluation's CSV: not in spc_eval
    bool capture_observations = false;
    [[=cfg::nonempty]] std::string capture_observations_agents = "all";
    [[=cfg::positive]] int observation_replay_wave_size = 16;
    [[=cfg::positive]] int observation_replay_writer_count = 4;
    EvalActionSelection action_selection = EvalActionSelection::mean;
};

// The benchmark file (src/eval/benchmark.yaml, the reference's): an env section and a list of
// benchmarks, each with a name, a seed, a scenario count and an env section of its own. Values stay text until
// they are applied to a config.
struct BenchmarkDefinition {
    std::string name;
    int64_t seed = 0;
    int64_t num_scenarios = 0;
    std::vector<cfg::YamlEntry> env;  // path = the env key
};
struct BenchmarkFile {
    std::vector<cfg::YamlEntry> env;  // path = the env key
    std::vector<BenchmarkDefinition> benchmarks;
};
// Reads exactly that structure (two-space indentation, "- name: ..." items, comments, plain or quoted scalars) and
// refuses anything else with the line number.
std::expected<BenchmarkFile, std::string> parse_benchmark_file(std::string_view text, std::string_view source_name);
std::expected<BenchmarkFile, std::string> load_benchmark_file(const std::string &path);

// spc_eval's command line in the reference's form: "key=value", "section.key=value"; eval.* goes to EvalConfig,
// everything else to TrainerConfig. The overrides are kept: eval_setup applies them a second time (step 5 above).
struct EvalArguments {
    TrainerConfig trainer;  // the defaults with the overrides: train.*, vec.*, runtime.*, load_model_path, ...
    EvalConfig eval;
    std::vector<std::string> overrides;  // as given, in order
};
std::expected<EvalArguments, std::string> eval_parse_arguments(std::span<const std::string> overrides);

// The replay pages of failed episodes (rl.py _render_eval_failures), resolved from the eval.* keys.
struct EvalReplaySettings {
    std::vector<std::string> render_filter_columns;  // eval.render_filter; empty: no pages, no failure tables
    std::optional<int> max_rendered_failures;        // per shard, the first ones; none: every selected episode
    bool capture_observations = false;               // observations and pool winners on the pages
    bool infracting_observations = false;            // capture_observations_agents infracting
    int wave_size = 16;                              // observation_replay_wave_size
    int writer_count = 4;                            // observation_replay_writer_count: pages written at once
};

// One shard's evaluation, resolved.
struct EvalSetup {
    std::string benchmark_name;
    std::string model_path;          // the run's model file (safetensors)
    std::string run_dir;             // where config_full.yaml / config.yaml was read and results go
    std::string run_config_path;     // the config file read
    TrainerConfig run_config;        // the run's settings (policy, extensions, env as trained)
    SimEnvConfig env;                // every worker's env: eval benchmark settings, num_agents = eval.num_agents
    std::optional<int> max_scenarios_per_batch;
    int64_t benchmark_num_scenarios = 0;  // all scenarios of the evaluation (before sharding)
    int64_t num_scenarios = 0;            // this shard's
    int scenario_offset = 0;
    uint64_t train_seed = 0;         // reset seed of the workers
    uint64_t vec_seed = 0;           // creation seed of the workers
    int worker_count = 0;            // min(vec.num_envs, num_scenarios)
    int workers_per_batch = 0;       // vec.batch_size; auto = all workers (the reference's eval: one batch)
    EvalActionSelection action_selection = EvalActionSelection::mean;
    std::vector<EvalWindow> windows; // _plan_benchmark_eval_workers
    EvalReplaySettings replay;
};
// benchmark_name: the benchmark to run; num_scenarios_total / scenario_offset: this shard of it (parallel_eval.py
// gives each shard "num_scenarios=<n> eval.scenario_offset=<k>" on its command line; spc_eval computes them from
// its rank instead and passes them here). benchmark_file: the parsed file eval.benchmark_config names.
std::expected<EvalSetup, std::string> eval_setup(const EvalArguments &arguments, std::string_view benchmark_name,
                                                 const BenchmarkFile &benchmark_file,
                                                 std::optional<int64_t> shard_num_scenarios,
                                                 std::optional<int> shard_scenario_offset);

// rl.py _render_eval_failures: the rows the render filter selects (select_render_rows), the first
// max_rendered_failures of them; none without a filter.
std::vector<EvalReportRow> eval_select_failures(const EvalReplaySettings &settings, std::span<const EvalReportRow> rows);

// parallel_eval.py plan_shards: [offset, count) of each of shard_count shards, the remainder to the first ones.
struct EvalShard {
    int64_t scenario_offset = 0;
    int64_t num_scenarios = 0;
};
std::vector<EvalShard> eval_plan_shards(int64_t total_scenarios, int shard_count);

// evaluation_utils._plan_benchmark_eval_workers: contiguous windows, the remainder to the first workers.
std::vector<EvalWindow> eval_plan_windows(int64_t num_scenarios, int worker_count, int64_t scenario_offset);

// rl.py: the run directory of a checkpoint is its own folder when that holds config.yaml, else the parent
// (models/, best_models/).
std::string eval_resolve_run_dir(const std::string &model_path);

// Every setting of the resolved evaluation as "key: value" lines (details/resolved_benchmark.yaml).
std::string eval_setup_to_yaml(const EvalSetup &setup);

}  // namespace spc
