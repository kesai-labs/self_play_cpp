// The report of one evaluation result into the wandb run that trained the checkpoint: `spc_wandb report`. It leaves
// on the server what the reference's Python report leaves there (eval/opengigaflow/ocean/evaluation_utils/
// eval_wandb_report.py: wandb.init(resume="must"), log(metrics), summary.update(sources), finish()), with the
// requests of wandb_api.hpp and without wandb's library.
//
// What the run holds after a report, and why that is what the library leaves (wandb-core 0.31.0 resumes a run from
// RunResumeStatus: runbranch.processHistory, processSummary, extractRuntime; RunRecord.starting_step and .runtime,
// the latter whole seconds):
//   history   one more line, at position historyLineCount (where the library's stream goes on): the metrics, and
//               _step       the step after the run's last line (the library: historyTail's _step + 1)
//               _runtime    the run's time so far, whole seconds as the library keeps it on resume (the largest of the
//                           summary's _wandb.runtime and _runtime and the last line's _runtime), plus the seconds since
//                           the report read the run
//               _timestamp  the time of the report, seconds since 1970 to the microsecond
//   summary   the summary the server showed (the library starts from it), with the metrics, the line's _step,
//             _runtime and _timestamp (each logged line updates them), <metric>_source = the result file relative to
//             the run folder (summary.update), and _wandb.runtime = whole seconds of _runtime. Values that others
//             put there stay: the run's training values and the other evaluations' results.
//   state     finished (finish(): exit code 0)
// What the library's session does besides, and a report does not: it rewrites wandb's own entry in the settings
// (_wandb), the run's host, and uploads the files of its session (summary, settings, requirements) to the run's file
// list. None of it is history or summary.
//
// One deliberate difference: the step continues after the larger of historyTail's _step and the history index's
// lastStep. The library takes the tail alone, which the server shows as a placeholder (_step 0) for some seconds
// after it took lines (src/wandb/README.md); the library then logs at step 1, and its own read-back calls that
// report failed.
//
// The steps; everything that can refuse a report comes before anything is sent:
//   wandb_prepare_report  the result's metrics (eval_result.hpp), the run from the run folder's config.yaml, the
//                         result's place relative to the run folder
//   wandb_send_report     1. the lock <run folder>/.eval_wandb_report.lock (flock): one report of a run at a time
//                         2. the run as the server holds it (RunReportStatus); a run that is running is refused, as
//                            a second session would collide with its writer
//                         3. one post with the history line and the summary, one with {"complete":true,"exitcode":0}
//                            (each repeated while the server is busy or an answer is lost: lines are stored by
//                            position, so a post that arrived twice changes nothing). The second is sent also when
//                            the first failed, as the Python report's finish() runs in a finally: part of the first
//                            may have arrived, and a run that got lines is running again, which refuses every
//                            later report
//                         4. read back until the summary is the one before plus the new values (names that start
//                            with '_' aside, numbers equal within a relative 1e-9) and the history index's lastStep
//                            has passed the one before with every metric's name in its keys: up to 12 reads, 0, 3,
//                            6, ... 33 s apart, as the Python report waits
#pragma once

#include "io/json.hpp"
#include "wandb/eval_result.hpp"
#include "wandb/wandb_api.hpp"

#include <cstdint>
#include <expected>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace spc {

inline constexpr std::string_view wandb_report_lock_file_name = ".eval_wandb_report.lock";

struct WandbReportRequest {
    WandbEvalType type = WandbEvalType::selfplay;
    std::string result_path;                        // the evaluation's result file (wandb_read_eval_result)
    std::string run_dir;                            // the training run's folder; its config.yaml names the run
    std::optional<int64_t> expected_episode_count;  // route runs, scenarios or scenes of the complete benchmark
    std::string entity;                             // the team or user the run's project belongs to
    std::optional<std::string> project_override;    // --project or WANDB_PROJECT; else the config's wandb_project
};

// A report that is ready to be sent: the server is not asked for anything to make it.
struct WandbPreparedReport {
    WandbRunAddress address;               // run id: the config's run_name
    std::vector<WandbEvalMetric> metrics;  // what goes into the history line and the summary
    std::string source;                    // the result file relative to the run folder: the value of <metric>_source
    std::vector<std::string> notes;        // what the reading wants said (wandb_read_eval_result)
};

// Reads the result and the run's identity. Error: the evaluation is incomplete or stale, a file is missing, the
// config names no usable run (messages as the Python report's).
[[nodiscard]] std::expected<WandbPreparedReport, std::string> wandb_prepare_report(const WandbReportRequest &request);

// All times in seconds. The defaults are for real use; tests shorten them.
struct WandbReportTiming {
    double first_retry = 2.0;        // wait after the first request that got no usable answer; doubles up to longest_retry
    double longest_retry = 60.0;
    double read_patience = 60.0;     // how long the first read of the run is tried while the server does not answer
    double post_patience = 600.0;    // the same for each of the two posts; once the first arrived, the run shows as
                                     // running until the second does
    int read_back_attempts = 12;     // reads of the run after the posts until it shows the report
    double read_back_backoff = 3.0;  // read k (from 0) waits k times this long before it reads
};

struct WandbReportOptions {
    WandbReportTiming timing;
    std::function<void(std::string_view)> log;  // progress lines, no line break at the end; null: silent. Never the key.
};

struct WandbReportOutcome {
    int64_t history_offset = 0;  // position of the report's line in the run's history
    int64_t step = 0;            // its _step
    std::string state_before;    // the run's state before the report
    int read_backs = 0;          // reads it took until the server showed the report
};

// Sends a prepared report into its run, under the run folder's lock. Error: the run is not there or is running,
// the server refused a request or stayed away longer than the timing's patience, or the run read back is not what
// the report sent.
[[nodiscard]] std::expected<WandbReportOutcome, std::string> wandb_send_report(const WandbServer &server,
                                                                             const WandbPreparedReport &report,
                                                                             const std::string &run_dir,
                                                                             const WandbReportOptions &options);

// ---- the parts without network or files, used by wandb_send_report

// Where a report continues a run: its step, and the run's time so far in whole seconds (the top of this file).
struct WandbReportContinuation {
    int64_t step = 0;
    int64_t runtime_seconds = 0;
};
// Error: the run has history lines, but the server shows no step for the last of them.
[[nodiscard]] std::expected<WandbReportContinuation, std::string> wandb_report_continuation(const WandbRunReportStatus &status);

// The report's history line: the metrics, then _step, _runtime and _timestamp. JSON object text.
std::string wandb_report_history_line(std::span<const WandbEvalMetric> metrics, int64_t step, double runtime_seconds,
                                      double timestamp_seconds);

// The summary a report sends: `server_summary` (an object; anything else counts as empty) with the metrics, their
// <metric>_source entries, _step, _runtime, _timestamp and _wandb.runtime set. Other entries keep their place and
// value, and so do other members of _wandb.
JsonValue wandb_report_summary(const JsonValue &server_summary, std::span<const WandbEvalMetric> metrics,
                               std::string_view source, int64_t step, double runtime_seconds, double timestamp_seconds);

// The summary the read-back must find, as the Python report expects it: `server_summary` with the metrics and their
// <metric>_source entries (wandb's own entries, which start with '_', are not compared).
JsonValue wandb_report_expected_summary(const JsonValue &server_summary, std::span<const WandbEvalMetric> metrics,
                                        std::string_view source);

// The names whose stored value is not the expected one, sorted; names that start with '_' are skipped. Numbers
// (and booleans, as in Python) match within a relative 1e-9; other values must be equal, objects in any member
// order. A name that one side lacks counts as null there.
std::vector<std::string> wandb_summary_mismatches(const JsonValue &expected, const JsonValue &stored);

}  // namespace spc
