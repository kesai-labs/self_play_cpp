// From the files of a run folder to what a wandb server stores for the run. Pure functions: no files, no network.
//
//   config_full.yaml  ->  the run's settings        wandb_config_json_from_yaml
//   metrics.jsonl     ->  history lines and summary wandb_parse_metrics_line, wandb_history_line, wandb_summary_update
//
// What the reference trainer sends, and what this reproduces (opengigaflow/rl.py, class WandbLogger):
//   wandb.init(config=<all settings as nested dictionaries>)   the settings, nested under their sections
//   wandb.log(logs, step=agent_steps)   once per epoch         one history line per line of metrics.jsonl, with
//                                                              _step = the agent steps
// wandb's own library adds three values to every history line, and so does this code:
//   _step       the step given to log()
//   _timestamp  seconds since 1970 when the line was logged   (the line's wall_time)
//   _runtime    seconds the run has been running               (WandbRuntimeClock: time without waits between jobs)
#pragma once

#include "io/json.hpp"

#include <array>
#include <cstdint>
#include <expected>
#include <optional>
#include <string>
#include <string_view>

namespace spc {

// ---- settings

// The value of a plain or quoted YAML scalar of a run's config file, as JSON. For everything this trainer's config
// writer produces it is the value Python's YAML reader gives it (PyYAML, YAML 1.1: what the reference's tooling
// reads a run's config with, and what the reference hands to wandb):
//   empty, ~, null, Null, NULL                      null
//   true/false, yes/no, on/off (any of the three capitalisations PyYAML knows)   boolean
//   decimal integers                                integer
//   decimal numbers: 0.0005, 20.0, 1.0e-08, .5      number
//   .inf, -.inf, .nan                               the strings "Infinity", "-Infinity", "NaN" (JSON has no such numbers)
//   "double quoted" and 'single quoted'             string
//   anything else                                   string
// One deliberate difference: a decimal number without a point or without a sign in its exponent (1e-08, 1.5e3) is a
// number here, while PyYAML reads it as text. This trainer wrote train.adam_eps as 1e-08 until 2026-11-21 (every run
// folder of before has it), and it is a number in the reference's runs. The config writer quotes every text that
// reads as a number, so an unquoted one can only be a number.
// PyYAML also reads octal (017), hexadecimal (0x1f), binary (0b11), digit groups (1_000) and base-60 (1:30) numbers
// and dates. The config writer never produces them, so a plain scalar of such a form is an error here instead of a
// guess.
[[nodiscard]] std::expected<JsonValue, std::string> wandb_value_of_yaml_scalar(std::string_view value_text);

// The settings of a run, from the text of its config_full.yaml (or config.yaml), in the form wandb stores them:
//   {"run_name":{"value":"k_scaled"},"train":{"value":{"learning_rate":0.0005,...}},...}
// as JSON text. Top-level keys and one level of sections, in file order.
[[nodiscard]] std::expected<std::string, std::string> wandb_config_json_from_yaml(std::string_view yaml_text);

// wandb's own entry in a run's settings, stored under the key "_wandb" next to the trainer's settings:
//   {"value":{"cli_version":"0.31.0","t":{"5":"0.31.0","13":"linux-x86_64"}}}
// "t" is the telemetry record wandb's library writes when a run starts (5: the version of the client, 13: the
// platform), and it is how that library tells a run that has started from one that was only created ahead of
// time: without it, wandb.init(resume="must") refuses the run ("does not exist or has not been initialized";
// seen on 2026-11-22), and the evaluations report their results into a run exactly that way. The version is the
// one of the wandb client whose requests this uploader makes (src/wandb/README.md).
JsonValue wandb_own_settings_entry();

// The value of one setting, for example "run_name" or "train.total_timesteps", or std::nullopt when the file does
// not have it.
[[nodiscard]] std::expected<std::optional<JsonValue>, std::string> wandb_setting_from_yaml(std::string_view yaml_text,
                                                                                           std::string_view path);

// ---- metrics

// One line of metrics.jsonl: {"step":<agent steps>,"wall_time":<seconds since 1970>,"<name>":<value>,...}. The step
// is every row collected so far, the log-replay workers' included (io/jsonl_writer.hpp).
struct MetricsRow {
    int64_t step = 0;
    double wall_time = 0.0;
    JsonValue metrics = json_object();  // every other member of the line whose value is not null, in file order
};

// Reads one line (without its line break). Values that are null are left out: the trainer writes null for NaN and
// infinity, and a metric without a value in an epoch is simply not logged in that epoch.
[[nodiscard]] std::expected<MetricsRow, std::string> wandb_parse_metrics_line(std::string_view line);

// The self-play steps behind a line, which are what train.total_timesteps counts: the line's member
// METRICS_SELF_PLAY_STEPS_KEY (io/jsonl_writer.hpp), which a line has when its step holds log-replay rows, else its
// step (a training without log replay, and every line written before 2026-12-09, whose step was self-play's alone).
[[nodiscard]] double wandb_self_play_steps(const MetricsRow &row);

// How long the run has been running, as wandb counts it: time passes while the trainer runs and stands still
// between two jobs of the same run (a preempted job that is requeued, a restart by hand).
//
// metrics.jsonl has a wall-clock time per epoch and nothing that marks a restart, so a restart is recognised by
// its gap: a line that comes more than max(120 s, 5 x the usual interval) after the one before it starts a new
// job. The usual interval is the median of the last 21 counted intervals, or, while fewer than 5 are known, the
// line's own epoch time. For such a line, and for the very first line of a run, the epoch's own time is counted
// (profile/rollout_seconds + profile/update_seconds; without those values the usual interval, or nothing).
struct WandbRuntimeClock {
    double runtime_seconds = 0.0;           // _runtime of the last line that was counted
    bool has_previous_line = false;
    double previous_wall_time = 0.0;        // wall_time of that line
    std::array<double, 21> intervals{};     // the last counted intervals between lines, as a ring
    int interval_count = 0;                 // how many entries of `intervals` are filled
    int next_interval = 0;                  // the entry the next interval goes to
};

// Counts `row` and returns its _runtime.
double wandb_runtime_advance(WandbRuntimeClock &clock, const MetricsRow &row);

// The history line for a row: its metrics, then _step, _runtime and _timestamp. JSON object text, no line break.
std::string wandb_history_line(const MetricsRow &row, double runtime_seconds);

// Brings a run's summary up to date with a row: every metric of the row replaces the summary's value of that name
// (other names keep theirs, for example the results an evaluation wrote there), and _step, _runtime, _timestamp
// and _wandb.runtime are set. `summary` must be an object.
void wandb_summary_update(JsonValue &summary, const MetricsRow &row, double runtime_seconds);

}  // namespace spc
