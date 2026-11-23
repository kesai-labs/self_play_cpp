// The report files of a self-play evaluation, byte for byte as the reference writes them from the same episodes
// (PufferDrive opengigaflow/ocean/evaluation_utils/evaluation_utils.py _build_eval_report / _write_eval_reports,
// opengigaflow/utils.py reduce_environment_metrics):
//
//   episode_metrics.csv      one row per episode: pandas DataFrame(list of episode dicts) with summary_type and
//                            env_slot dropped, map_name reduced to the file name before its first dot, map_name and
//                            scenario_id moved to the front, written by DataFrame.to_csv(index=False)
//   evaluation_summary.json  {"num_scenarios", "num_episodes", "metrics_mean"} by json.dump(indent=2): the mean of
//                            every numeric column but seed (numpy's pairwise sum over the column, divided by the row
//                            count), "n" summed instead, and the distance and infraction totals of
//                            finalize_environment_metrics
//
// Numbers are written as Python writes a float (repr: the shortest digits that read back to the same double,
// exponent notation below 1e-4 and from 1e16 on) or an integer. The values are the episode logs' float32 values,
// widened to double as the reference's binding hands them to Python.
//
// With eval.render_filter also the failure tables of the reference's tidied evaluation (scripts/eval/
// tidy_selfplay_eval.py over the shards' failures/ folders): selected_failures.csv (each shard's episodes that the
// filter selects) and failure_episodes.csv (their re-runs, which have the replay pages), both with the shard's name in
// front. The reference writes those from CSV files re-read by pandas, whose default float parser keeps about 16
// decimals (0.00015860887651797384 comes back as 0.0001586088765179); here the rows come from the episodes
// themselves, so such values differ in their last digits from the reference's file.
// episode_metrics.csv and evaluation_summary.json have no such step.
#pragma once

#include "sim/sim_api.h"

#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace spc {

// One episode as the report holds it.
struct EvalReportRow {
    std::string map_name;     // the map file's name up to its first dot ("opendrive__Town01")
    std::string scenario_id;  // empty: the episode has none (the reference's dict has no key then)
    SimLogValues values;      // my_log keys in sim_log_key_name order; all rows have the same count
    float active_agent_count = 0.0f;
    float episode_timestep = 0.0f;
    uint64_t seed = 0;
    int64_t agents_per_batch = 0;  // rows of the policy batch the episode was evaluated in (rl.py adds it)
};

// "map_name" of the CSV from a map file path: os.path.basename(path).split(".")[0].
std::string eval_map_name(std::string_view map_path);

// repr(float(value)) of Python 3: "50.0", "0.0046266671270132065", "-6.436549301724881e-05", "1e+16", "inf", "nan".
std::string python_float_repr(double value);

// float(np.sum(values)) for a float64 array: numpy's pairwise summation (blocks of 8 accumulators up to 128 values,
// halves above), the order numpy's add.reduce adds a contiguous array in.
double numpy_pairwise_sum(std::span<const double> values);

// The files' contents. num_scenarios: the benchmark's scenario count (the reference's "num_scenarios"), which the
// wandb report compares with the episode count to tell a complete evaluation from a partial one.
std::string eval_episode_metrics_csv(std::span<const EvalReportRow> rows);
std::string eval_summary_json(std::span<const EvalReportRow> rows, int64_t num_scenarios);
// evaluation_utils.parse_render_filter_columns: eval.render_filter (column names separated by commas;
// "all_infractions" stands for FAILURE_RENDER_FILTER_COLUMNS: collision_rate, at_fault_collision_rate, offroad_rate,
// red_light_violation_rate, stop_sign_violation_rate) as its columns, each once, in their order. The check that
// select_render_rows makes on the CSV is made here, before the evaluation: each must be a numeric column of
// episode_metrics.csv (one of the first log_key_count log keys, sim_log_key_count of the env, or active_agent_count,
// episode_timestep, seed, agents_per_batch).
std::expected<std::vector<std::string>, std::string> eval_render_filter_columns(std::string_view render_filter,
                                                                               int log_key_count);
// select_render_rows: the rows with any of the columns above zero, in their order.
std::vector<EvalReportRow> eval_select_render_rows(std::span<const EvalReportRow> rows,
                                                   std::span<const std::string> columns);

// A row of the failure tables: the shard that evaluated the episode, as tidy_selfplay_eval.py names it after
// parallel_eval.py's shard folder ("shard00"), and for a re-run the page written.
struct EvalShardRow {
    std::string shard;
    EvalReportRow row;
    std::string replay_path;  // failure_episodes.csv: the page (the reference names its .replay.zlib file, which
                              // its tidy step deletes once the page exists)
};
// details/selected_failures.csv: "shard", then the columns of episode_metrics.csv. columns_of: the evaluation's
// rows, which give the columns when nothing was selected (pandas writes the header alone then).
std::string eval_selected_failures_csv(std::span<const EvalShardRow> rows, std::span<const EvalReportRow> columns_of);
// details/failure_episodes.csv: "shard", the columns of episode_metrics.csv with has_replay (1) and replay_path in
// front of agents_per_batch (rl.py adds agents_per_batch after the replay capture has added those two).
std::string eval_failure_episodes_csv(std::span<const EvalShardRow> rows);

// tidy_selfplay_eval.py gallery_metrics for a re-run's page: the finite numbers of its failure_episodes.csv row but
// the shard and replay_path, by column name in the table's order (the gallery's filter inputs).
std::vector<std::pair<std::string, double>> eval_page_metrics(const EvalReportRow &row);

// The failure pass's tables (eval.render_filter set), for eval_write_results.
struct EvalFailureTables {
    std::vector<EvalShardRow> selected;  // all shards' selections, by shard
    std::vector<EvalShardRow> rendered;  // their re-runs with the pages, by shard; none: no failure_episodes.csv
};

// Creates the results directory of an evaluation with its details/ folder; it must not exist yet (the reference's
// os.makedirs of the time-stamped folder, before the evaluation starts).
std::expected<void, std::string> eval_create_results_directory(const std::string &directory);
// Writes the results of an evaluation into that directory in the layout the reference's tidied evaluation has, each
// file atomically:
//   evaluation_summary.json, details/episode_metrics.csv, details/resolved_benchmark.yaml (resolved_yaml: the
//   settings of the run, eval_setup_to_yaml), and with failures details/selected_failures.csv and, when an episode
//   was re-run, details/failure_episodes.csv
// The wandb report (eval/scripts/kesai/report_run_evals.sh) reads evaluation_summary.json from there.
std::expected<void, std::string> eval_write_results(const std::string &directory, std::span<const EvalReportRow> rows,
                                                    int64_t num_scenarios, const std::string &resolved_yaml,
                                                    const EvalFailureTables *failures);

// The metric means as the summary holds them, in its key order (for logs and tests).
struct EvalMetricMean {
    std::string key;
    double value;
};
std::vector<EvalMetricMean> eval_metric_means(std::span<const EvalReportRow> rows);

}  // namespace spc
