#!/bin/bash
#SBATCH --job-name eval_longest6_v2
#SBATCH --ntasks 1
#SBATCH --nodes 1
#SBATCH --time 1-00:00
#SBATCH --gres gpu:8
#SBATCH --mem=0
#SBATCH --exclusive                      # whole node on either cluster, --mem=0 = all of its memory
#SBATCH --output experiments/logs/carla_longest6_v2_%j.out
#SBATCH --error experiments/logs/carla_longest6_v2_%j.err
#SBATCH --partition dev
# CARLA longest6 v2 eval on our cluster: our values for scripts/slurm/eval_longest6_v2.sh, which documents the settings
# (SEEDS, WORKERS, the COSIM_* ablation settings, ...).
#   RUN_DIR=<run directory inside the project folder> sbatch -w <node> scripts/kesai/6_eval_longest6_v2.sh
# Changed against the reference: RUN_DIR must be given, and CARLA, CaRL and the conda environment are taken from
# EXTERNAL_HOME (cluster_env.sh).
source scripts/kesai/cluster_env.sh || exit 1

set -a  # every assignment up to "set +a" reaches scripts/slurm/eval_longest6_v2.sh
# cp310: CARLA 0.9.15 ships no newer wheel. Never the submitting shell's PY, a common variable name.
PY=$EXTERNAL_HOME/miniconda3/envs/carl/bin/python
CARLA_ROOT=${CARLA_ROOT:-$EXTERNAL_HOME/CARLA_0.9.15}
CARL_WORK_DIR=${CARL_WORK_DIR:-$EXTERNAL_HOME/CaRL/CARLA}
STAGE_DIR=${STAGE_DIR-$([ "$CLUSTER" = kesai ] && echo /dev/shm)}
RUN_DIR=${RUN_DIR:?set RUN_DIR to the run directory}
WANDB_REPORT=${WANDB_REPORT:-0}  # the generic job refuses a report of its own: REPORT_TO_WANDB=1 reports
REPORT_TO_WANDB=${REPORT_TO_WANDB:-0}  # 1: this job reports its result at its end (eval_then_report.sh)
set +a
require_inside_project "$RUN_DIR" RUN_DIR || exit 1

REPORT_KIND=longest6_v2 exec bash scripts/kesai/eval_then_report.sh scripts/slurm/eval_longest6_v2.sh
