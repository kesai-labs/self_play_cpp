#!/bin/bash
#SBATCH --job-name eval_town13_1_0
#SBATCH --ntasks 1
#SBATCH --nodes 1
#SBATCH --cpus-per-task 160
#SBATCH --mem=480G
#SBATCH --time 4:00:00
#SBATCH --output experiments/logs/carla_town13_1_0_%j.out
#SBATCH --error experiments/logs/carla_town13_1_0_%j.err
#SBATCH --partition dev
# "Town 13 1.0" on our cluster (user, 2026-12-14): the 20 Town13 validation routes of 8_eval_town13_val.sh on CARLA 1.0
# with Leaderboard 2.1, driven by the same job with BENCHMARK=town13_1_0. It runs beside 8_ for now and is to replace it
# (user: "In the future we will remove the original one once we successfully transistioned to the new one."). Our values
# for scripts/slurm/eval_longest6_v2.sh, which documents the settings; the COSIM_* defaults are 8_'s.
#   RUN_DIR=<run directory inside the project folder> sbatch scripts/kesai/9_eval_town13_1_0.sh
# It asks for what 8_ asks for: a route run of CARLA 1.0 took 1.9 cores and 10 GB on the dev PC (docs/history/carla_1_0.md),
# as one of 0.9.15 does, and needs no GPU either. Route runs at a time (WORKERS, unless given): one per 12 GB of the job's
# memory, at most one per route run (64).
# From EXTERNAL_HOME (cluster_env.sh), only read: CARLA_1.0 with its additional maps, the checkout of the benchmarking
# repository (the evaluator, the routes and the scoring, as they are), the conda environment carla1 (Python 3.12 with the
# carla 1.0 wheel; eval/README.md, "Town 13 1.0", has how it is made), and CaRL with its environment for the result parser.
# Not in the reference.
source scripts/kesai/cluster_env.sh || exit 1

set -a  # every assignment up to "set +a" reaches scripts/slurm/eval_longest6_v2.sh
BENCHMARK=town13_1_0
PY=$EXTERNAL_HOME/miniconda3/envs/carla1/bin/python  # never the submitting shell's PY, a common variable name
PARSER_PY=$EXTERNAL_HOME/miniconda3/envs/carl/bin/python
CARLA_ROOT=${CARLA_ROOT:-$EXTERNAL_HOME/CARLA_1.0}
BENCHMARKING_DIR=${BENCHMARKING_DIR:-$EXTERNAL_HOME/benchmarking}
CARL_WORK_DIR=${CARL_WORK_DIR:-$EXTERNAL_HOME/CaRL/CARLA}
STAGE_DIR=${STAGE_DIR-$([ "$CLUSTER" = kesai ] && echo /dev/shm)}
RUN_DIR=${RUN_DIR:?set RUN_DIR to the run directory}
WANDB_REPORT=${WANDB_REPORT:-0}  # the generic job refuses a report of its own: REPORT_TO_WANDB=1 reports
REPORT_TO_WANDB=${REPORT_TO_WANDB:-0}  # 1: this job reports its result at its end (eval_then_report.sh)
# SLURM_MEM_PER_NODE is in MB; without it (not under Slurm), or 0, the generic job's default (64) holds.
if [ -z "${WORKERS:-}" ] && [[ "${SLURM_MEM_PER_NODE:-}" =~ ^[0-9]+$ ]] && [ "$SLURM_MEM_PER_NODE" -gt 0 ]; then
    WORKERS=$((SLURM_MEM_PER_NODE / 12288))
    [ "$WORKERS" -gt 64 ] && WORKERS=64
    [ "$WORKERS" -lt 1 ] && WORKERS=1
fi
set +a
require_inside_project "$RUN_DIR" RUN_DIR || exit 1

REPORT_KIND=town13_1_0 exec bash scripts/kesai/eval_then_report.sh scripts/slurm/eval_longest6_v2.sh
