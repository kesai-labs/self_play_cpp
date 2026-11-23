// The trainer's side of the wandb upload: it starts the program spc_wandb as a child process ("follower") and
// tells it at the end how the run ended. The trainer itself never talks to the network: the follower reads the
// lines the trainer appends to metrics.jsonl and sends them (src/wandb/uploader.hpp). A server that is slow or
// away can therefore neither slow a run down nor stop it, and whatever was not sent can be sent later with
// `spc_wandb upload <run folder>`.
//
// wandb never stops a training (user, 2026-11-23): metrics.jsonl and TensorBoard hold the run, and what does not
// reach the server goes up later. A follower that cannot start (no key, no access, the program is missing) is a
// warning, and the run trains without it. A server that does not answer is waited for in the background: the
// trainer waits ready_timeout_seconds for the first word and then trains, while the follower keeps trying for as
// long as the run goes on and sends every line once the server answers.
//
//   trainer (rank 0)                              spc_wandb follow <run folder> --status-fd 3 --ready-fd 4
//   ----------------                              ----------------------------------------------------------
//   wandb_follower_start      -- starts -->       logs in, creates the run or attaches to it
//   (waits up to ready_timeout_seconds)
//                             <-- "ready" --      (or "error <reason>": the trainer trains without the upload; no
//                                                  word in time: the server does not answer, and the follower
//                                                  goes on trying while the trainer trains)
//   ... trains, appends to metrics.jsonl ...      sends the new lines every few seconds
//   wandb_follower_finish     -- "finished" -->   sends the rest and the end of the run, exits
//   (waits for it, bounded)   <-- exit code --
//
// The pipe is also how the follower notices a trainer that died: its end of the pipe closes without a word, and
// the run is reported as failed.
//
// The follower inherits the environment: WANDB_BASE_URL and WANDB_ENTITY must be set, and the key must be in one
// of the places src/wandb/credentials.hpp names. It inherits standard output and error too, so its few lines
// ("wandb <run>: ...") appear in the trainer's log.
#pragma once

#include "wandb/uploader.hpp"

#include <expected>
#include <optional>
#include <string>

#include <sys/types.h>

namespace spc {

struct WandbFollowerSettings {
    std::string program;             // the spc_wandb executable (wandb_follower_default_program)
    std::string run_dir;             // the run folder: train.data_dir
    std::string project;             // wandb_project
    std::string run_id;              // run_name
    std::string group;               // wandb_group; empty: none
    std::optional<std::string> tag;  // tag
    double ready_timeout_seconds = 30.0;  // how long the trainer waits for the follower's first word (a few seconds
                                          // when the server answers)
};

struct WandbFollower {
    pid_t process_id = -1;  // the follower, or -1 when there is none (never started, or already waited for)
    int status_fd = -1;     // write end of the pipe the trainer reports the run's end on
    int ready_fd = -1;      // read end of the ready pipe, kept open until the end when the follower had not answered
                            // in time, so that its late "ready" finds a reader
    bool answered = false;  // the follower said "ready" within ready_timeout_seconds
    std::string run_dir;
};

// Starts the follower and waits up to settings.ready_timeout_seconds for its first word. "ready": the run exists on
// the server (answered). No word by then: the server does not answer; the follower is returned all the same
// (answered false) and goes on trying in the background. An error (the program cannot be started, no key, no
// access, the server refuses, the follower ended) leaves nothing running; the trainer then trains without it.
[[nodiscard]] std::expected<WandbFollower, std::string> wandb_follower_start(const WandbFollowerSettings &settings);

// Tells the follower how the run ended (never WandbRunEnd::open) and waits up to `timeout_seconds` for it to send
// what is left. Returns one line for the trainer's log that says whether the run is on the server completely. A
// follower that is still busy after the timeout is left to finish on its own.
std::string wandb_follower_finish(WandbFollower &follower, WandbRunEnd end, int exit_code, double timeout_seconds);

// $SPC_WANDB_PROGRAM when it is set, else the file spc_wandb next to the running executable.
std::string wandb_follower_default_program();

}  // namespace spc
