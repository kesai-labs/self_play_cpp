# src/wandb: uploading a run to Weights & Biases, and reporting evaluation results into it

Host C++ (GCC 16, C++26), library target `spc_wandb_client`, program `spc_wandb` (`src/app/wandb_main.cpp`). No third-party library: requests go through the system's `curl` program. Tests are in `tests/wandb/`.

The trainer never talks to the network. With `wandb=true` its rank 0 starts `spc_wandb follow <run folder>` as a child process, which reads the lines the trainer appends to `metrics.jsonl` and sends them. A server that is slow or away can therefore neither slow a run down nor stop it, and anything that was not sent can be sent later from the same file.

## Using it

**A new training** (same settings as the reference trainer's `wandb=True wandb_project=...`):

```bash
source tools/wandb_env.sh        # server, team and key file of this project (the cluster batch scripts do this)
spc_train ... wandb=true wandb_project=self_play_cpp wandb_group=<group> run_name=<name> train.data_dir=experiments/<name>
```

- The run id on the server is `run_name`. A job that is requeued or started again with the same `run_name` and `train.data_dir` continues the same wandb run.
- **wandb never stops a training** (user, 2026-11-23: "Wouldn't it be better if wandb does not crash the job as it still writes to the disc via tensorboard and wandb can upload later if theres a longer outage"; the reference's stops in `wandb.init`). `metrics.jsonl` and TensorBoard hold the run; what does not reach the server goes up later, exactly once per line (see "How an upload finds its place").
  - An upload that cannot start (no key, no access to the team, the program missing) is a warning with the reason, and the run trains without it. Send it later with `spc_wandb upload <run folder>`; an evaluation job of the run does that at its end anyway.
  - A server that does not answer at the start: the trainer waits 30 s for the follower's first word, then trains. The follower asks again for as long as the run goes on and sends every line once the server answers; if it never does, it gives up 60 s after the run's end (exit code 3).
- At the end the trainer waits up to 90 s for the last lines to be sent and prints whether the run is on the server completely.

**A run folder, outside of the trainer:**

```bash
spc_wandb check                                              # logs in, prints the user and the teams of the key
spc_wandb upload experiments/<name> --project self_play_cpp         # a finished or stopped run; repeatable
spc_wandb follow experiments/<name> --project self_play_cpp         # a training that is running without wandb=true
spc_wandb config experiments/<name>                                 # prints the settings as they would be uploaded
```

**An evaluation result** (the reference's `eval_wandb_report.py`, in C++; see "Evaluation results" below):

```bash
spc_wandb report <evaluation> <result file> --run-dir experiments/<name> [--expected-episode-count N] [--project NAME]
#   evaluation: longest6_v1, longest6_v2 (results.csv), nuplan_reactive, nuplan_nonreactive (overview.csv),
#               selfplay (evaluation_summary.json), alpasim (results.txt)
```

- The run is the `run_name` of the run folder's `config.yaml`, in the project `--project`, else `WANDB_PROJECT`, else the config's `wandb_project`; the entity, server and key as for `upload`.
- Exit codes: 0 reported and seen on the server, 1 refused or failed, 2 wrong arguments. A refusal of the result (an incomplete or stale evaluation) comes before the key is looked for or the server is asked.

- `upload` reports the run as finished when its last step reached `train.total_timesteps`, else as stopped; `--mark finished|stopped|failed|open` overrides that.
- `follow` without a trainer ends when the run is complete. A trainer that writes nothing for 15 minutes (`--idle-seconds`) shows as stopped until lines come again. A server that does not answer at its start is asked again until it answers or the follower is stopped (SIGTERM, Ctrl-C; then 60 s more); `upload` gives it 60 s.
- **None of this is ever a Slurm job of its own** (user, 2026-11-23: a small extra job takes a few CPUs of a node and keeps whole-node jobs off it). A training uploads itself (`wandb=true`); an evaluation job brings its run up to date (`upload`) and reports its result as its last step (`eval/scripts/kesai/eval_then_report.sh`, `eval/README.md`). Anything by hand (an upload of an old run, a look at what the server holds) runs at the end of, or as a step inside (`srun --jobid=<job> --overlap ...`), a job that runs anyway.
- Exit codes: 0 done, 1 error, 2 wrong arguments, 3 the server could not be reached (at the end, or by a follower at all while its run went on) and part of the run or all of it is not on it (upload the folder again).

**Where things go is never guessed.** The server (`--base-url` or `WANDB_BASE_URL`) and the entity (`--entity` or `WANDB_ENTITY`) must be given: the default entity of a key can be a team the runs do not belong in. The project comes from `--project`, `WANDB_PROJECT`, or the run's `wandb_project` when the run was trained with `wandb=true` (a run trained without it carries only the default of the settings file). After creating a run the answer is checked: a run that the server put anywhere but where it was sent is never written to.

**The key** is looked for in `WANDB_API_KEY`, then the file `WANDB_API_KEY_FILE`, then the netrc file (`NETRC`, else `~/.netrc`); the first place that is set decides. Key and netrc files must belong to the user and be readable by nobody else. The key is handed to `curl` on its standard input; it is never printed, never put on a command line, never written to a file, and no error text quotes a key or netrc file. `spc_wandb` disables core dumps for itself.

## What is uploaded

What the reference trainer uploads (`opengigaflow/rl.py`, class `WandbLogger`), from the run folder's files:

| On the server | From | Notes |
|---|---|---|
| settings (config) | `config_full.yaml`, else `config.yaml` | nested under their sections; typed as Python's YAML reader types them, see `run_data.hpp` |
| one history line per epoch | one line of `metrics.jsonl` | `_step` = the line's `step` (agent steps), `_timestamp` = its `wall_time`, `_runtime` = training time without the waits between two jobs of a run |
| summary | the last line's values | values other writers put there stay (the evaluations' results) |
| name, group, tags, host | `run_name`, `wandb_group`, `tag`, the node | |
| how the run ended | the trainer's word, or the folder | finished, failed (with the exit code), or stopped and able to go on |
| `_wandb` in the settings | fixed (`wandb_own_settings_entry`) | `{cli_version: "0.31.0", t: {"5": "0.31.0", "13": "linux-x86_64"}}`: the telemetry entry by which wandb's own library tells a started run from one that was only created. Without it `wandb.init(resume="must")` refuses the run, and that is how the reference's Python report (`eval_wandb_report.py`) attaches to a run; `spc_wandb report` does not need it |

Not uploaded: the model (the user decided against it on 2026-11-22; the reference uploads it as an artifact), the console log and system metrics (the reference turns both off).

Lines of `metrics.jsonl` that are not usable are skipped and counted: a line cut off by a crash, and the epochs a trainer runs a second time after it was killed without saving its state (the first values for a step stay, as with the reference's logging). Values the trainer wrote as `null` (NaN, infinity) are left out of their line.

## How an upload finds its place

The server stores history lines by position and reports how many it has. The uploader reads `metrics.jsonl` from the start every time it begins; the k-th usable line of the file is history line k; it sends from the server's count on. Nothing is kept on disk about what was sent, so an upload can be stopped and started again at any time and every line arrives exactly once. A post whose answer got lost is sent again to the same positions.

One run id belongs to one run folder. Before anything is sent to a run that already has lines, the step of the server's last line is compared with the folder's line of that position; a folder that does not fit is refused. A server that has more lines than the folder (an evaluation appended its result to the finished run) is fine: nothing is sent, and lines the trainer writes later go behind what is there.

## Files

| File | What it does |
|---|---|
| `credentials.{hpp,cpp}` | Where the key comes from; netrc reader; the host of a server address. No network. |
| `http.{hpp,cpp}` | One HTTP POST of a JSON body through `curl` (options and login on its standard input, body on descriptor 3). |
| `wandb_api.{hpp,cpp}` | The five requests: `wandb_viewer`, `wandb_run_status`, `wandb_run_report_status`, `wandb_upsert_run`, `wandb_stream_post`; errors sorted into transient, refused, unexpected. |
| `run_data.{hpp,cpp}` | Pure conversions: settings YAML to wandb's config JSON, a metrics line to a history line, the run-time clock, the summary. |
| `uploader.{hpp,cpp}` | The upload of one folder, once or as a follower: reading the file, positions, retries, heartbeats, the end of the run. |
| `eval_result.{hpp,cpp}` | An evaluation's headline number from its result file, with the Python report's checks and refusals; the run from the run folder's `config.yaml`; CSV, JSON and numbers read as Python reads them. No network. |
| `eval_report.{hpp,cpp}` | The report of one result into its run (`spc_wandb report`): lock, refusals, the history line and the merged summary (pure functions), the posts, the read-back. |
| `follower.{hpp,cpp}` | The trainer's side: starts `spc_wandb follow`, waits for "ready", reports the end, waits for the exit. |
| `sigpipe.hpp` | Blocks SIGPIPE around writes to child processes that can end at any time. |

## Where the requests come from

None of this is a documented public interface of wandb. The operations and their field names were read out of the uploader that wandb's own library ships, `wandb/bin/wandb-core` of wandb 0.31.0 (with `strings`): it is what the reference trainer's runs talk to the same server with. Server: `https://api.forge.coreweave.com`; login: HTTP Basic, user `api`, the key as password.

| Request | Body | Answer |
|---|---|---|
| `POST /graphql`, `query Viewer` | | `viewer {username entity teams}` |
| `POST /graphql`, `query RunResumeStatus(project, entity, name)` | | `model: null` for an unknown project, `bucket: null` for an unknown run, else `historyLineCount`, `historyTail`, `summaryMetrics` |
| `POST /graphql`, `query RunReportStatus(project, entity, name)` (the report) | | the same, and `state` and `historyKeys` (`{"keys":{<name>:...},"lastStep":N}`): the two fields of a run that wandb's public API reads (`RunFragment` of `wandb/apis/public/runs.py`, 0.31.0), which the Python report used (`run.state`, `run.history_keys`). Not yet sent to the real server (`tools/wandb_report_oracle.sh` (removed 2026-11-25; git history) will) |
| `POST /graphql`, `mutation UpsertBucket(name, project, entity, displayName, groupName, tags, config, host, program)` | | `bucket {name displayName historyLineCount project{name entity{name}}} inserted`; creates the project too |
| `POST /files/<entity>/<project>/<run>/file_stream` | `{"files":{"wandb-history.jsonl":{"offset":N,"content":[...]},"wandb-summary.json":{"offset":0,"content":[...]}}}`, `{"complete":true,"exitcode":0}`, `{"complete":false,"preempting":true}`, heartbeat `{"complete":false,"failed":false}` | HTTP 200 and a JSON object of limits (ignored) |

Measured on that server on 2026-11-22 (PLAN.md section 10 has the transcripts):

- `historyLineCount` is right as soon as a post is answered. Lines are stored by position: the same lines again at the same offset do not raise the count.
- `historyTail` holds only `_step` and `_runtime` of the last line, and for some seconds after a post a placeholder (`_step` 0). The uploader therefore waits (up to 120 s) before it calls a mismatch a mismatch.
- `summaryMetrics` and `config` read as `{}` while a run is running and are complete once it has ended.
- A finished run that gets lines again is running again. `preempting` shows as the state "preempting".
- A key without write access to a team: `UpsertBucket` answers HTTP 403, "the provided API key cannot access this resource".
- Posts per run are limited: about ten posts of 500 lines within two seconds got HTTP 429, "rate limit exceeded: per_run limit on filestream requests". It counts as transient and is retried; an upload of a whole run pauses 0.25 s between its posts.
- wandb's library attaches to a run of this uploader (`resume="must"`) and adds lines to it; an upload of the folder afterwards finds more lines on the server than in the folder and sends nothing.
- `run.scan_history` of wandb's public API cannot read these runs, nor the reference's: it pages by step number with 32-bit bounds, and the steps are agent steps ("could not unmarshal ... into int32"). `run.history` and the charts work.

If wandb changes these requests, the uploads fail with the server's answer in the error; the trainings do not. The files of every run stay complete, and `tools/wandb_oracle_check.py upload` sends a folder with wandb's own library instead.

## Tests

`tests/wandb/`, all labelled `cpu`, none needs the network or a key (they do start `curl`):

| Test | Checks |
|---|---|
| `test_wandb_credentials` | netrc layouts, order of the key's places, file modes, that no error repeats a file's content |
| `test_wandb_http` | what reaches a server and comes back (large bodies both ways), every failure of `curl` and of the network, SIGPIPE |
| `test_wandb_run_data` | settings typed as PyYAML types them (golden files `tests/golden/wandb/`, made by `tools/make_wandb_golden.py`), metrics lines, the run-time clock, summary |
| `test_wandb_api` | the requests' bodies and the reading of the answers the real server gives; error sorting |
| `test_wandb_uploader` | every line exactly once and in place through partial uploads, outages, lost answers, unusable lines; wrong folder refused; followers with and without a trainer; a follower waits out an outage at its start and ends with the run when the server never answers |
| `test_wandb_follower` | the trainer's side with the real `spc_wandb` as the follower; starts that fail leave no process behind; a follower that has not answered in time goes on next to the training (its late answer finds a reader), and a run that starts during an outage arrives complete |
| `test_wandb_eval_result` | the headline number of every evaluation type from files written as the evaluations write them, every refusal (incomplete, stale, unusable, missing), the run from its `config.yaml` (also the reference trainer's `yaml.dump`), CSV, JSON (NaN, Infinity) and numbers read as Python reads them; mirrors the reference's `test_eval_wandb_reporting.py` |
| `test_wandb_report` | the report against the fake server: one line at the next step and the merged summary for every type, nothing else of the run sent, a repeated report, a running run refused, the read-back's waits and its findings (a damaged summary, a value only in the summary), busy servers and lost answers, a refused post still ends the session, the step after a placeholder tail, the lock; the program's command line |
| `eval/tests/spc/test_wandb_report.py`, `test_site_scripts.py` (Python, CTest `eval_python_tests`) | the report at the end of an evaluation job: only when asked for and only after an evaluation that went through, for the job's own evaluation; the run's upload first, then `spc_wandb report`, with the key file and never the key in the program's environment; nothing reported after a failed upload or without a program; one upload or report of a run at a time |
| `tests/ppo/test_trainer` (gpu) | a tiny training with `wandb=true`: same model bit for bit as without, lines on the server, a relaunch continues the run; a refused start is a warning and the run trains, its lines go up with the next launch |

`stand_in_server.hpp` is a small HTTP server on 127.0.0.1; `fake_wandb_server.hpp` puts a wandb server on it that answers as the real one was seen to answer, with failures that can be ordered in advance.

**Against the real server** (not a unit test; it leaves runs in the scratch project): `tools/wandb_oracle_job.sh <run folder>` uploads one folder with `spc_wandb` (at once, and in three pieces) and with wandb's Python library using the reference trainer's calls, reads all three runs back through wandb's public API and compares them value by value (`tools/wandb_oracle_check.py`), then lets the library attach to the uploader's run and add a line, and uploads the folder once more, which must send nothing. Last run: 2026-11-22, job 6927: 18,269 values (300 history lines with every metric, the summary, the settings), no difference; the one listed exception is `train.adam_eps: 1e-08` of old run folders, a number here and text for PyYAML.

**The report against the real server** (prepared on 2026-11-23, **not run yet**): `tools/wandb_report_oracle.sh [tag]` (removed 2026-11-25; git history), as a step inside a job that runs anyway (`srun --jobid=<job> --overlap bash tools/wandb_report_oracle.sh`, from a checkout with a built `spc_wandb`, with `source tools/wandb_env.sh`). It uploads two identical five-epoch runs `report_<tag>_py` and `report_<tag>_cpp` into `self_play_cpp_scratch` (it refuses `emerge_` and any project that is not a scratch project), reports the same four results into each (self-play, nuPlan, AlpaSim with two values, self-play again from another folder), one run with `eval_wandb_report.py` and wandb's library of the reference venv, the other with `spc_wandb report`, waiting 60 s between steps so that the server's placeholder tail does not mislead the library, and compares both runs through the public API (`tools/wandb_oracle_check.py report-compare`): every line's step, names and values, the summary with the `_source` entries and `_step`, the state and the settings must be equal; the reports' `_runtime` and `_timestamp` must lie after the run's last time and within the check. It leaves the two runs and nothing else; nothing is deleted.

## Evaluation results

The evaluations (`eval/`) write their headline numbers into a run's page as `final_eval/...` with `spc_wandb report`, each evaluation job at its own end: `eval/scripts/kesai/eval_then_report.sh` calls `report_run_evals.sh` for the job's evaluation (see `eval/README.md`, "On the cluster"). The report needs the run to be on the server and no longer running; the step runs `spc_wandb upload <run folder>` first, which makes sure of both and sends nothing for a run whose training uploaded itself. It looks for the program in the checkout the run was trained in (`<checkout>/build/release/src/app/spc_wandb`), which `tools/cluster_train.sbatch` builds with the trainer, then in the evaluation checkout's repository; a program built before `report` existed (the checkouts of the runs trained until 2026-11-23) is passed over, and without a program that can report nothing is reported.

`spc_wandb report` is the reference's `opengigaflow/ocean/evaluation_utils/eval_wandb_report.py` (wandb's library: `wandb.init(resume="must")`, `log(metrics)`, `summary.update(sources)`, `finish()`) in C++, with the same evaluation types, files, checks, refusals and messages (`eval_result.hpp`), the same lock (`<run folder>/.eval_wandb_report.lock`) and the same read-back (12 reads, 0, 3, ... 33 s apart, until the summary is the one before plus the new values, names with `_` aside and numbers within a relative 1e-9, and the history index's `lastStep` has passed the one before with the metrics' names). What it sends, after `RunReportStatus` has shown the run (refused when it is running):

| Post to `file_stream` | Content | Why this is what the library leaves |
|---|---|---|
| 1 | one history line at offset `historyLineCount`: the metrics, `_step` = the last step + 1, `_runtime` = the run's time so far in whole seconds (the largest of the summary's `_wandb.runtime` and `_runtime` and the last line's `_runtime`) + the seconds since the run was read, `_timestamp` = now; and the summary: the server's, with the metrics, `<metric>_source` (the result file relative to the run folder), the line's `_step`, `_runtime`, `_timestamp`, and `_wandb.runtime` | wandb-core resumes a run from `RunResumeStatus` (`runbranch`: starting step = the tail's `_step` + 1, runtime = whole seconds, summary = the server's, stream offsets = the line counts); each logged line updates the summary |
| 2 | `{"complete":true,"exitcode":0}` | `finish()`: the run shows as finished; sent also when post 1 failed, as `finish()` runs in a `finally` |

It sends no `UpsertBucket`: name, group, tags, settings, host and program stay the training's (the library's session would rewrite `_wandb` of the settings and the host, and upload its own files; none of that is history or summary). One deliberate difference: the step continues after the larger of the tail's `_step` and the history index's `lastStep`, because the server shows a placeholder tail (`_step` 0) for some seconds after it took lines, after which the library would log at step 1. Documented in full in `eval_report.hpp`.
