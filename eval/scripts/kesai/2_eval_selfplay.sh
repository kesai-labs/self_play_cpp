#!/bin/bash
#SBATCH --job-name selfplay_eval
#SBATCH --nodes 1
#SBATCH --ntasks-per-node 1
#SBATCH --cpus-per-task 480              # whole kesai node without --exclusive (480 schedulable CPUs)
#SBATCH --gres gpu:8
#SBATCH --mem=0
#SBATCH --time 6:00:00
#SBATCH --output experiments/logs/selfplay_eval_%j.out
#SBATCH --error experiments/logs/selfplay_eval_%j.err
#SBATCH --open-mode=append               # a requeued job (partition low) keeps the log of its first start
#SBATCH --partition dev
# Self-play eval of one trained run on our cluster: our values for scripts/slurm/eval_selfplay_cpp.sh (this
# repository's C++ evaluation, spc_eval), which documents the settings. It evaluates the reference's scenarios,
# renders the replay pages of the failed episodes (RENDER_FILTER, CAPTURE_OBSERVATIONS; at most 20 per shard,
# MAX_RENDERED_FAILURES) and writes the reference's results layout, which the wandb report reads. The reference's
# Python job (scripts/slurm/eval_selfplay.sh with parallel_eval.py) was removed after the C++ one matched it on two
# full runs (PLAN.md, 2026-11-23); it is in the git history (commit a898fc9) and in the reference. Submit from the
# checkout root (eval/), once experiments/logs exists:
#   RUN_DIR=<run directory inside the project folder> sbatch -w <node> scripts/kesai/2_eval_selfplay.sh
# TOTAL_SCENARIOS and SCENARIO_LENGTH empty = the benchmark's. WANDB_REPORT stays 0 (the C++ job refuses a report
# of its own); with REPORT_TO_WANDB=1 the job reports its result to wandb at its end (eval_then_report.sh).
# Changed against the reference, whose script is a job array over the three seeds of one of its experiments on four
# nodes: one run per job, named by RUN_DIR, on one node (the 80,000 scenarios took 30 minutes on four nodes there;
# here about 45 to 50 minutes with the pages), and every setting can be given in the environment (a try-out, for example:
# BENCHMARK=selfplay_fast GPUS_PER_NODE=1 with --gres=gpu:1 --cpus-per-task=64 --mem=64G).
source scripts/kesai/cluster_env.sh || exit 1

set -a  # every assignment up to "set +a" reaches scripts/slurm/eval_selfplay_cpp.sh
RUN_DIR=${RUN_DIR:?set RUN_DIR to the run directory}
MAP_DIR=${MAP_DIR:-$(dirname "$PD")/maps/carla}  # the 8 towns: the benchmark reads only the folder's first 8 sorted maps
EVAL_OUTPUT_DIR_NAME=${EVAL_OUTPUT_DIR_NAME:-}
TOTAL_SCENARIOS=${TOTAL_SCENARIOS:-}
SCENARIO_LENGTH=${SCENARIO_LENGTH:-}
WANDB_REPORT=${WANDB_REPORT:-0}
REPORT_TO_WANDB=${REPORT_TO_WANDB:-0}
# empty = the node's CPUs / GPUS_PER_NODE: 60 env workers per shard on a whole node (x 5 scenarios = 300 per
# 9000-step episode)
WORKERS_PER_GPU=${WORKERS_PER_GPU:-}
# Not in the reference: the C++ job also takes WORKERS_PER_BATCH and SPC_EVAL (scripts/slurm/eval_selfplay_cpp.sh).
set +a
require_inside_project "$RUN_DIR" RUN_DIR || exit 1
# the results folder is joined to RUN_DIR: a plain name, or it would lead out of the run
case "$EVAL_OUTPUT_DIR_NAME" in
    */*|..) echo "EVAL_OUTPUT_DIR_NAME=$EVAL_OUTPUT_DIR_NAME must be a folder name without a slash" >&2; exit 1 ;;
esac

# The Python evaluation is gone: a job that still asks for it is told so instead of running the C++ one silently.
if [ -n "${SELFPLAY_IMPLEMENTATION:-}" ] && [ "$SELFPLAY_IMPLEMENTATION" != cpp ]; then
    echo "SELFPLAY_IMPLEMENTATION=$SELFPLAY_IMPLEMENTATION: the Python self-play evaluation was removed (git history," \
         "commit a898fc9); leave it unset for the C++ one" >&2
    exit 1
fi
GENERIC_JOB=scripts/slurm/eval_selfplay_cpp.sh
REPORT_KIND=selfplay exec bash scripts/kesai/eval_then_report.sh "$GENERIC_JOB"
