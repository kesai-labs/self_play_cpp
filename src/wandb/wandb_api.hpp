// The requests the uploader and the evaluation report make to a wandb server, and nothing else of wandb's interface.
//
//   wandb_viewer             GraphQL query Viewer            who the key belongs to and which teams it sees
//   wandb_run_status         GraphQL query RunResumeStatus   what the server already holds of a run
//   wandb_run_report_status  GraphQL query RunReportStatus   the same, and the run's state and history index
//                                                            (the evaluation report: eval_report.hpp)
//   wandb_upsert_run         GraphQL mutation UpsertBucket   creates a run, or attaches to the one with that id
//   wandb_stream_post        POST files/<entity>/<project>/<run>/file_stream
//                                                            history lines, the summary, and how the run ended
//
// None of this is a documented public interface. The operations and their field names were read out of the
// uploader that wandb's own library ships (wandb/bin/wandb-core of wandb 0.31.0), which is what the reference
// trainer's runs talk to the same server with; see README.md, "Where the requests come from". The two fields that
// RunReportStatus adds, `state` and `historyKeys`, are the ones wandb's public API reads of a run (RunFragment of
// wandb/apis/public/runs.py, 0.31.0), which is how the reference's Python report read them (run.state,
// run.history_keys).
//
// Login: HTTP Basic with the user name "api" and the API key as the password. THE KEY IS A SECRET: no error text
// of this module contains it.
#pragma once

#include "io/json.hpp"
#include "wandb/http.hpp"

#include <cstdint>
#include <expected>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace spc {

struct WandbServer {
    std::string base_url;      // for example "https://api.wandb.ai"; a slash at the end is ignored
    std::string api_key;       // SECRET
    HttpClient http;
    int timeout_seconds = 60;  // per request
};

// One run on the server. Its page is <entity>/<project>/runs/<run_id>.
struct WandbRunAddress {
    std::string entity;   // the team or user the project belongs to
    std::string project;
    std::string run_id;   // the run's permanent id on the server; this trainer uses the run_name, as the reference does
};

enum class WandbErrorKind {
    transient,   // no answer, or the server is busy or failing (HTTP 408, 429, 5xx): the same request may work later
    refused,     // the server answered no (any other 4xx, or errors in a GraphQL answer): wrong key, no access,
                 // unknown project. Trying again does not help.
    unexpected,  // nothing that trying again would mend, and not the server's refusal: an answer this code does
                 // not understand, or a request that could not be made at all (curl is missing)
};

struct WandbError {
    WandbErrorKind kind = WandbErrorKind::unexpected;
    int http_status = 0;  // 0 when there was no HTTP response
    std::string message;  // one line, safe to print
};

struct WandbViewer {
    std::string username;
    std::string default_entity;      // where the server puts runs that name no entity; this code always names one
    std::vector<std::string> teams;  // every entity the key's user is a member of
};
[[nodiscard]] std::expected<WandbViewer, WandbError> wandb_viewer(const WandbServer &server);

struct WandbRunStatus {
    bool project_exists = false;
    bool run_exists = false;
    // The fields below are meaningful when run_exists. Measured on the server (2026-11-22): history_line_count is
    // right as soon as a post has been answered; the last line's values follow some seconds later (until then the
    // server shows a placeholder line with _step 0); the summary of a run that is still running reads as empty.
    std::string display_name;
    int64_t history_line_count = 0;      // lines of history the server holds; the position of the next one
    std::optional<int64_t> last_step;    // _step of the last history line the server shows; nullopt when it shows none
    std::optional<double> last_runtime;  // its _runtime in seconds
    JsonValue summary = json_object();   // the run's summary, an object (empty when the server shows none)
};
[[nodiscard]] std::expected<WandbRunStatus, WandbError> wandb_run_status(const WandbServer &server,
                                                                         const WandbRunAddress &run);

// What the report of an evaluation result reads of a run (eval_report.hpp): everything of WandbRunStatus, and
//   state           "running", "finished", "failed", "crashed", "preempting", ...; empty when the run does not exist
//   historyKeys     the server's index of the run's history, a JSON object {"keys":{<name>:{...},...},"lastStep":N}
//                   (also accepted as text holding that object). The reference's report checked a report's line
//                   against it ("the index, not a history query: sampled history trails a finished session by
//                   seconds", eval_wandb_report.py).
// Like the summary, the index shows a new line some seconds after the post that brought it.
struct WandbRunReportStatus {
    WandbRunStatus status;                  // as wandb_run_status reads it
    std::string state;
    std::optional<int64_t> keys_last_step;  // historyKeys.lastStep; nullopt when the server shows no index or no step
    std::vector<std::string> history_keys;  // the names in historyKeys.keys, in the server's order
};
[[nodiscard]] std::expected<WandbRunReportStatus, WandbError> wandb_run_report_status(const WandbServer &server,
                                                                                      const WandbRunAddress &run);

struct WandbRunSettings {
    std::string display_name;       // the name shown in lists and charts
    std::string group;              // empty: no group
    std::vector<std::string> tags;
    std::string config_json;        // the run's settings as wandb stores them, {"key":{"value":...},...} as JSON
                                    // text; empty: leave the settings the server has
    std::string host;               // host name shown on the run's page; empty: none
    std::string program;            // program name shown on the run's page; empty: none
};

struct WandbUpsertResult {
    bool inserted = false;           // true: the run is new; false: a run with this id existed and is attached to
    std::string entity;              // as the server names them
    std::string project;
    std::string run_id;
    std::string display_name;
    int64_t history_line_count = 0;
};
// Creates the run, and the project when it does not exist yet, or updates the settings of the run with that id.
[[nodiscard]] std::expected<WandbUpsertResult, WandbError> wandb_upsert_run(const WandbServer &server,
                                                                            const WandbRunAddress &run,
                                                                            const WandbRunSettings &settings);

// One post to a run's stream. Everything is optional: a post with nothing set is the heartbeat that tells the
// server the run is alive. Lines are stored by position, so sending a line again at the same offset replaces it
// with itself: a post that may or may not have arrived can simply be repeated.
struct WandbStreamPost {
    int64_t history_offset = 0;               // position of history_lines[0] in the run's history, counted from 0
    std::vector<std::string> history_lines;   // one JSON object each, as text without a line break
    std::optional<std::string> summary_line;  // JSON object text that replaces the run's summary
    std::optional<int> exit_code;             // set: the run is over; 0 shows as finished, anything else as failed
    bool preempting = false;                  // the run was stopped from outside and is expected to go on later
};
[[nodiscard]] std::expected<void, WandbError> wandb_stream_post(const WandbServer &server, const WandbRunAddress &run,
                                                                const WandbStreamPost &post);

// The JSON body wandb_stream_post sends.
std::string wandb_stream_body(const WandbStreamPost &post);

// `text` as one segment of a URL path: letters, digits, '-', '.', '_' and '~' stay, every other byte becomes %XX.
std::string wandb_percent_encode(std::string_view text);

}  // namespace spc
