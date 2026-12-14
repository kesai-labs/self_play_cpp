// The headline number of a finished evaluation, read from its result file, and the run the result belongs to.
// Files only, no network: the report that sends the number is eval_report.hpp.
//
// This is the reading half of the reference's report, opengigaflow/ocean/evaluation_utils/eval_wandb_report.py
// (PufferDrive; this repository's copy went with eval/opengigaflow on 2026-11-25), with the same evaluation types, files, checks and refusals
// (town13_val, CARLA's Town13 validation routes, and town13_1_0, the same routes on CARLA 1.0, are this project's own:
// read as longest6_v2 is):
//
//   type                 result file                headline metric (on the run's page)          refused when
//   longest6_v1, _v2,    results.csv                final_eval/longest6_<v>_DS,                  not exactly one
//   town13_val,          ("Avg. driving score")     final_eval/town13_val_DS                     "Avg. driving score" row;
//   town13_1_0                                      final_eval/town13_1_0_DS                     route records next to it
//                                                                                                != expected route runs;
//                                                                                                the score is not their
//                                                                                                mean within 0.01 (stale)
//   nuplan_reactive,     overview.csv (CLS)         final_eval/nuplan_<reactive|nonreactive>_CLS not one row with a CLS
//   nuplan_nonreactive                                                                           column; rows of
//                                                                                                scenarios.csv next to it
//                                                                                                != expected scenarios
//   selfplay             evaluation_summary.json    final_eval/selfplay_km_per_infraction        num_episodes !=
//                        (metrics_mean.avg_distance_per_infraction / 1000)                        num_scenarios
//   alpasim              results.txt (first line    final_eval/alpasim_score, and                no score line; scenes !=
//                        "official_score S  scenes  final_eval/alpasim_km_per_at_fault_incident  expected or a failed
//                        N  failed F")              (none when no incident was at fault)          scene; not exactly one
//                                                                                                at-fault row, or its km
//                                                                                                not finite and > 0
// Every type: a result file that is not there; a headline that is not finite; every type but selfplay: no expected
// episode count (route runs, scenarios or scenes of the complete benchmark).
//
// The files are read as the Python report reads them (the wandb_python_* functions below): CSV as Python's csv
// module (excel dialect), JSON as Python's json module (NaN, Infinity and -Infinity included: the evaluations write
// them with json.dump), numbers as Python's float() reads them. Error texts follow the Python report's.
#pragma once

#include "io/json.hpp"
#include "io/python_text.hpp"

#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace spc {

// ---- evaluation types

enum class WandbEvalType {
    longest6_v1,
    longest6_v2,
    nuplan_reactive,
    nuplan_nonreactive,
    selfplay,
    alpasim,
    town13_val,
    town13_1_0,
};

struct WandbEvalTypeInfo {
    WandbEvalType type;
    std::string_view name;          // as the report's command line takes it, for example "longest6_v2"
    std::string_view headline_key;  // the metric on the run's page, for example "final_eval/longest6_v2_DS"
};

// All eight, sorted by name (the order of the Python report's choices).
std::span<const WandbEvalTypeInfo> wandb_eval_types();
std::optional<WandbEvalType> wandb_eval_type_of(std::string_view name);
const WandbEvalTypeInfo &wandb_eval_type_info(WandbEvalType type);

// AlpaSim's second metric, and the suffix of the summary entry that names a metric's result file.
inline constexpr std::string_view wandb_alpasim_at_fault_key = "final_eval/alpasim_km_per_at_fault_incident";
inline constexpr std::string_view wandb_eval_source_suffix = "_source";

// ---- reading a result

struct WandbEvalMetric {
    std::string key;  // for example "final_eval/selfplay_km_per_infraction"
    double value = 0.0;  // finite
};

struct WandbEvalResult {
    std::vector<WandbEvalMetric> metrics;  // the headline first; AlpaSim: then the km per at-fault incident, if any
    std::vector<std::string> notes;        // to print, not refusals ("no at-fault incident, ... is not reported")
};

// The metrics of one result file, or why it cannot be reported (an incomplete or stale evaluation, a file that is
// not there or cannot be read). expected_episode_count: route runs (longest6, Town13 validation), scenarios (nuPlan)
// or scenes (AlpaSim) of the complete benchmark; selfplay reads it from its summary and ignores this.
[[nodiscard]] std::expected<WandbEvalResult, std::string> wandb_read_eval_result(WandbEvalType type,
                                                                               const std::string &result_path,
                                                                               std::optional<int64_t> expected_episode_count);

// The readers of the single types, as wandb_read_eval_result uses them (no check for a finite value here).
[[nodiscard]] std::expected<double, std::string> wandb_read_longest6_driving_score(const std::string &results_csv_path,
                                                                                 int64_t expected_route_run_count);
[[nodiscard]] std::expected<double, std::string> wandb_read_nuplan_closed_loop_score(const std::string &overview_csv_path,
                                                                                   int64_t expected_scenario_count);
[[nodiscard]] std::expected<double, std::string> wandb_read_selfplay_km_per_infraction(const std::string &summary_json_path);
[[nodiscard]] std::expected<double, std::string> wandb_read_alpasim_score(const std::string &results_txt_path,
                                                                        int64_t expected_scene_count);
// km per at-fault incident; std::nullopt when the run had none ("n/a").
[[nodiscard]] std::expected<std::optional<double>, std::string> wandb_read_alpasim_at_fault_km(const std::string &results_txt_path);

// The route records behind a longest6 results.csv, sorted: routes/*.result.json next to it (a tidied run), else
// every *.json in the tree of its folder. Like Python's glob, names that start with '.' are left out.
std::vector<std::string> wandb_longest6_route_record_paths(const std::string &results_csv_path);

// ---- the run a result belongs to

struct WandbEvalRun {
    std::string run_name;  // the run's id on the server
    std::string project;
};

// run_name and wandb_project of the run's config.yaml (the text of the file at config_path), as PyYAML reads the
// top level of it: both must be text that is not blank. project_override (WANDB_PROJECT; leading and trailing
// whitespace removed, empty: none) replaces the project, which for a run trained without wandb=true is only the
// default of the settings file; the config must name one all the same.
[[nodiscard]] std::expected<WandbEvalRun, std::string> wandb_eval_run_of_config(std::string_view config_text,
                                                                              std::string_view config_path,
                                                                              std::optional<std::string> project_override);

// The same for <run_dir>/config.yaml. Error also when the file is not there ("missing run config ...").
[[nodiscard]] std::expected<WandbEvalRun, std::string> wandb_read_eval_run(const std::string &run_dir,
                                                                         std::optional<std::string> project_override);

// Where a result lies relative to its run folder, as Python's os.path.relpath of the two absolute paths gives it:
// "eval/selfplay_x/20261122_021500/evaluation_summary.json". Both paths are made absolute against the working
// directory and normalised without looking at the file system (no symbolic link is followed).
std::string wandb_eval_result_source(const std::string &result_path, const std::string &run_dir);

// A number as the messages show it: the JSON text that is sent for it ("80.00001", "1.0"), or nan, inf, -inf.
std::string wandb_number_text(double value);

// ---- Python's readings of text

// json.dumps(left, sort_keys=True) == json.dumps(right, sort_keys=True) of Python: object members in any order,
// numbers by their exact value (so 1 and 1.0 differ, and -0.0 and 0.0), everything else equal.
bool wandb_python_dumps_equal(const JsonValue &left, const JsonValue &right);

}  // namespace spc
