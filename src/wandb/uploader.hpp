// Uploads one run folder to a wandb server: once (a finished or stopped run), or as a follower that keeps sending
// the lines the trainer appends to metrics.jsonl until the run ends.
//
// How it finds its place. The server stores history lines by position and reports how many it has
// (historyLineCount; right as soon as a post is answered). The uploader reads metrics.jsonl from the start every
// time it begins, and the k-th usable line of the file is history line k. So it sends the lines from position
// historyLineCount on, and nothing is kept on disk about what was sent: an upload can be stopped and started
// again at any time, by this program or by its follower mode, and each line arrives exactly once. A post whose
// answer got lost is simply sent again to the same positions.
//
// Usable lines: a line of the file counts when it is a JSON object with "step" and "wall_time" and its step is
// larger than that of every line before it. Other lines are skipped and counted: a line cut off by a crash (the
// trainer ends such a line when it reopens the file), and the epochs a trainer runs a second time after it was
// killed without saving its state (wandb keeps the first values for a step; so does the reference's logging).
//
// One run id belongs to one run folder. If the server already has history lines for the id, their count and the
// step of the last one must fit this folder's file, or the upload is refused. A server that has more lines than
// the file (an evaluation appended its results to the finished run) is fine: nothing is sent then, and lines that
// the trainer writes later go behind what is there.
//
// When the run ends, the server is told how:
//   finished   {"complete":true,"exitcode":0}       the training reached train.total_timesteps (self-play steps:
//                                                   wandb_self_play_steps of the last line, run_data.hpp)
//   failed     {"complete":true,"exitcode":<code>}   the trainer ended with an error
//   stopped    {"complete":false,"preempting":true}  the trainer stopped before the end and can go on later
// A run that gets lines again after any of these shows as running again.
#pragma once

#include "wandb/wandb_api.hpp"

#include <csignal>
#include <cstdint>
#include <expected>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace spc {

// A run folder and where it goes.
struct WandbRunTarget {
    std::string run_dir;            // holds metrics.jsonl and config_full.yaml (or only config.yaml)
    WandbRunAddress address;        // entity, project and run id on the server
    std::string display_name;       // empty: the run id
    std::string group;              // empty: none
    std::vector<std::string> tags;
};

enum class WandbUploadMode {
    upload,  // send what the folder holds now, tell the server how the run stands, return
    follow,  // keep sending lines as they are written, until the run has ended or a stop is requested
};

enum class WandbRunEnd {
    open,      // nothing is reported: the run keeps the state it has on the server
    finished,
    stopped,
    failed,
};

// All times in seconds. The defaults are for real use; tests shorten them.
struct WandbUploadTiming {
    double file_poll = 1.0;            // follow: how often metrics.jsonl is looked at
    double transmit_interval = 15.0;   // follow: lines are collected for this long and sent in one post
    double heartbeat_interval = 30.0;  // follow: a post at least this often, so that the server sees the run alive
    double between_posts = 0.25;       // pause between two posts of one run when there is more to send than fits
                                       // into one (a whole run at once): the server limits the posts per run and
                                       // answers faster ones with HTTP 429, seen on 2026-11-22 after about ten
    double first_retry = 2.0;          // wait after the first failed request; doubles up to longest_retry
    double longest_retry = 60.0;
    double start_patience = 60.0;      // upload: how long the first requests (run status, creating the run) are retried.
                                       // A follower retries them for as long as the run goes on, then for end_patience
    double tail_patience = 120.0;      // how long the server may take to show the last line that it holds
    double end_patience = 60.0;        // follow: how long sending the rest and the end state may take once the run is over
    double upload_patience = 600.0;    // upload: how long a server that is not reachable is retried
    double stop_grace = 45.0;          // follow with a trainer: after a stop request, how long to wait for the trainer's
                                       // own report (it finishes its epoch and saves its state first)
    double idle_before_stopped = 900.0;  // follow without a trainer: no new line for this long means the trainer stopped
    size_t lines_per_post = 500;
    size_t bytes_per_post = size_t{2} << 20;
};

struct WandbUploadOptions {
    WandbUploadMode mode = WandbUploadMode::upload;
    WandbUploadTiming timing;

    // upload: the state to report instead of the one the folder shows (finished when the last line's self-play
    // steps reached train.total_timesteps, else stopped).
    std::optional<WandbRunEnd> mark;

    // follow, started by the trainer (both -1 otherwise):
    //   status_fd  read end of a pipe. The trainer writes one line when the run is over, "finished", "stopped" or
    //              "failed <exit code>", and closes the pipe. A pipe that closes without a line means the trainer
    //              died: the run is reported as failed.
    //   ready_fd   write end of a pipe. One line is written when the run exists on the server and the upload is
    //              under way ("ready"), or when that is not possible ("error <reason>"); then it is closed. While
    //              the server does not answer there is no line yet: the follower keeps trying for as long as the
    //              run goes on (the trainer does not wait for it, src/wandb/follower.hpp).
    int status_fd = -1;
    int ready_fd = -1;

    // Set to nonzero from a signal handler to end a follower: it sends what it has read, reports the run as
    // stopped (or what the trainer says within stop_grace) and returns.
    const volatile std::sig_atomic_t *stop_requested = nullptr;

    // Receives progress and error lines (no line break at the end). Never receives the key. Null: silent.
    std::function<void(std::string_view)> log;
};

struct WandbUploadReport {
    int64_t usable_lines = 0;     // lines of metrics.jsonl that are history lines
    int64_t skipped_lines = 0;    // lines of the file that are not (see the top of this file)
    int64_t sent_lines = 0;       // history lines this call sent
    int64_t unsent_lines = 0;     // history lines this call read but could not send before it had to end
    int64_t server_lines = 0;     // history lines the server holds at the end
    bool created = false;         // the run did not exist on the server before
    WandbRunEnd reported_end = WandbRunEnd::open;
};

// Runs the upload. An error is returned when the server refuses a request, when the folder does not fit the run on
// the server, and in upload mode when the run cannot be created or attached to; a follower that merely could not
// reach the server (at the very end, or at all while the run went on) returns its report with unsent_lines > 0.
[[nodiscard]] std::expected<WandbUploadReport, std::string> wandb_upload_run(const WandbServer &server,
                                                                             const WandbRunTarget &target,
                                                                             const WandbUploadOptions &options);

// The lines of the trainer-to-follower pipe (status_fd), shared with the trainer's side of it.
std::string wandb_status_line(WandbRunEnd end, int exit_code);
// What a status line says: the end and, for "failed", the exit code. std::nullopt for anything else.
std::optional<std::pair<WandbRunEnd, int>> wandb_parse_status_line(std::string_view line);

const char *wandb_run_end_name(WandbRunEnd end);

}  // namespace spc
