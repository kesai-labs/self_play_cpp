# self_play_cpp

C, C++ and CUDA port of the OpenGigaFlow PPO trainer, with no Python at training time.

**Read AGENTS.md before doing anything**: always its introduction, section 3 (the repository map) and section 12 (what is running or open), and section 2 before you build, run or submit anything. The reference is in `docs/`, one file per topic, under the section numbers it had in AGENTS.md (the table at the top of AGENTS.md maps them, so "AGENTS.md section 9.2" is section 9.2 of `docs/cluster.md`). Read the file you work on: `docs/training.md` before you change what is trained, `docs/cluster.md` before anything on the cluster, `docs/decisions.md` before you change a default or ask the user something they may have decided, `docs/results.md` before you judge a run. Together they hold the results, how to build, run and evaluate, what development found out about speed, exactness, evaluation and the cluster, the user's decisions and what is open. Keep them current as you work: put what you measure and what is decided into the file of its topic, or into the module's `README.md`. They are a reference, not a diary: what a piece of work tried in which order, with its job numbers and the user's words, goes into `docs/history/<topic>.md`, which nobody reads by default (`docs/history/README.md`). Section 12 holds at most five lines for each open or running item and a pointer to its log; remove an entry when it is settled. The test `test_agents_md_size` fails when section 12 grows beyond 15,000 bytes or AGENTS.md beyond 50,000 (user, 2026-12-09, to moving the logs out: "ok do it", and to the 2,600 lines left: "seems a lot"; the file, `README.md` until 2026-12-10, had grown to 538 KB, 235 KB of it section 12).

`README.md` is the introduction for human readers (user, 2026-12-10: "a small file written for humans giving a brief introudction what this repo does and achieved"): one page, nothing an agent needs. Its numbers are those of `docs/results.md`: when one of them changes there, change it in `README.md` too.

## Hard rules
- No sudo, not even as a probe. Hand the user the exact command if root is needed.
- No containers. Exception (user, 2026-11-21): the evaluations in `eval/` keep the reference's Python environments and containers.
- Never modify `/home/jaeger/ordnung/internal/PufferDrive` or `/home/jaeger/ordnung/internal/ppo.cpp`. They are read-only references. That includes side effects: run the reference's `.venv` only with `PYTHONDONTWRITEBYTECODE=1` (Python writes `.pyc` files next to what it imports; with `python -I` or `-E` the variable is ignored, so add `-B`), and run git in that checkout with `GIT_OPTIONAL_LOCKS=0`.
- On the cluster use only the nodes `rtx-01` and `rtx-06`, always through Slurm, and never more than 7 GPUs in total across all jobs and both nodes (multi-node tests may use both nodes with fewer GPUs each). The 7 GPUs are the limit for debugging jobs (user, 2026-12-07: "this was for debugging jobs not production runs"): a full run the user has approved, whatever its GPU count, and its evaluations do not count towards it and wait for no check.
  Exception: a full 8-GPU training run that the user has approved, and the evaluations of a finished one (`docs/cluster.md` section 9.2: every approval so far named one run). Those go to the `dev` partition and need no particular node (user, 2026-11-22: "you dont have to pick a specific node for doing 8 gpu runs on dev. just the debugging and dev should happen on the 7 gpu nodes as to not block an 8 gpu node"). `dev` allows this account 32 GPUs and 1,920 CPUs, which four 8-GPU jobs of 480 CPUs fill completely: small jobs go to `low`.
- On the cluster this project lives in its own new folder. Work only inside it. Never delete data from any existing folder there; treat everything outside the project folder as read-only.
- The cluster project folder is `/cephfs/home/bjaeger/self_play_cpp`. A user hook blocks every command that writes to a remote machine unless it starts with `APPROVED_NETWORK_WRITE=1`; that prefix means the user approved it, so use it only for what `docs/cluster.md` (section 9.2) says the user approved.
- Everything a run or a job writes goes into `experiments/` in the repository's root, whose contents git ignores
  (user, 2026-11-25: "We should have a folder called experiments in the root of the repo whose contents are
  gitignored and all the experiments / runs should be in there"): run directories as `experiments/<run_name>`
  (`train.data_dir`), Slurm logs in `experiments/logs/`, other job output in `experiments/scratch/`. On the cluster
  the code is a git clone of this repository in the project folder, which the user sets up and updates; no further
  checkout folders next to it.
- Cluster access from the dev PC is `ssh kesai-00 '<command>'` (host first, no client options). Use no other host over SSH, never read `~/.ssh`, and never route SSH through another session.
- This PC is the user's desktop: size every heavy run first and cap it with `systemd-run --user --scope -p MemoryMax=<n>G -p MemorySwapMax=0`.
- Priorities: correct > fast > memory-efficient > short. Procedural style preferred. Zero compiler warnings.
- Every module gets unit tests in the same change as its code. Run the whole suite before calling anything done.
- `toolchain/` holds the local CUDA and GCC installs. It is gitignored; never add it to git.
- This code is read and edited only by agents. Write it so an agent can navigate, verify and change it safely, as long as that costs no SPS or MFU. The PufferDrive `CLAUDE.md` standards are inspiration, not rules.

## Evaluation
- `eval/` holds the reference's evaluation code (Python: self-play, nuPlan, CARLA longest6, AlpaSim), copied and
  adapted for this trainer's models. Read `eval/README.md` before touching it.
- Eval jobs run for a full training once it has finished. Every result, log and cache stays in the cluster project
  folder; the environments and checkouts they use outside of it are only read.
- A full run evaluates itself: its training job runs the evaluations one after the other once the training has
  finished (user, 2026-12-06: "also in the future can you start evals alls on the same job as the train sequentially
  then they dont need to requeue"): submit it with `EVALUATE=1` and `--mem=0` (AGENTS.md section 2). The evaluations
  of a run that has already ended are submitted all at once and run in parallel in `dev` (user, 2026-11-23: "You can
  let them run in parallel on the dev partition"): `eval/scripts/kesai/submit_run_evals.sh`.
- A benchmark is driven as it is (user, 2026-12-09: "we definetly don't drop scenarios or hack the benchmark in any other way", and "If there is an issue with parking we work on the
  harness or policy"): no scenario is dropped and no route, scenario or scoring rule is changed, also not for a
  try-out whose numbers are written down. What a policy fails at in a benchmark is work on the harness (what the
  policy is shown, how its actions reach the simulator) or on the policy.

## wandb
- Runs go to the server, team and project named in `tools/wandb_env.sh` (user, 2026-11-22): team `bern_jaeger-ke-sai`,
  project `self_play_cpp`, scratch project `self_play_cpp_scratch` for checks. Never write to the team `emerge_` (the
  reference's runs) and never delete anything on the server.
- The key is the file `.wandb_key` in the cluster project folder. Never print it, copy it, or put it on a command line;
  the tools read it themselves (`src/wandb/README.md`).
- The trainer uploads through `spc_wandb` (`wandb=true wandb_project=self_play_cpp`); it never talks to the network
  itself. No model upload.
- wandb work is never a Slurm job of its own (user, 2026-11-23: "we need to let the wandb stuff not be seperate jobs
  but be part of the eval or train job so it doesn't use additional cpus (leads to fragmentation)"). A training
  uploads itself (`wandb=true`), an evaluation job reports its result at its end
  (`eval/scripts/kesai/eval_then_report.sh`). Anything else (an upload by hand, reading the server) runs at the end
  of, or as a step inside (`srun --jobid=<job> --overlap`), a job that runs anyway.

## Models
- Never run sub-agents on Sonnet or Haiku. Use Fable, or Opus 5.5 when the task allows.
- A session on Fable hands the tasks it judges easy to a sub-agent on Opus 5.5 (Agent tool, `model: "opus"`) and keeps its
  own context for the hard ones (user, 2026-12-08: "Fable should delegate tasks that it thinks are easy to Opus 5.5 model").
  - Easy: the outcome can be checked mechanically. A change spelled out file by file (a default with its tests, goldens and
    docs), regenerating goldens, running the suite and reading its failures, collecting numbers from finished runs or logs,
    a small analysis script with given input and output, finding where something is in the code.
  - Stays with Fable: naming a cause, deciding what a result means or what runs next, designing an option, kernels and
    numerics, and whatever changes something on the cluster or on wandb.
  - The sub-agent knows only what its prompt says: give it the goal, the files, the exact commands, the rules of this file
    that apply and what done looks like. Check what comes back (read the diff, run the tests) before relying on it.
  - Not for a handful of tool calls (the briefing costs more than the task); one sub-agent per task, no fan-outs.
- The user will not buy usage credits: avoid broad research fan-outs and keep AGENTS.md current (section 12 for what is running or open), so work can resume after a usage-limit stop.

## Git
- Development happens on `main`.
- Never commit. The user makes all commits.
- Never push, create or switch branches, stash, reset, or otherwise change git state.
- Read-only git commands (`status`, `diff`, `log`, `show`) are fine.
- Leave your changes in the working tree and tell the user what changed.
