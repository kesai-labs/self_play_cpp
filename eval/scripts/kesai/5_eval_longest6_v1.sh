#!/bin/bash
#SBATCH --job-name eval_longest6_v1
#SBATCH --ntasks 1
#SBATCH --nodes 1
#SBATCH --time 1-00:00
#SBATCH --gres gpu:8
#SBATCH --mem=0
#SBATCH --exclusive                      # whole node on either cluster, --mem=0 = all of its memory
#SBATCH --output experiments/logs/carla_longest6_v1_%j.out
#SBATCH --error experiments/logs/carla_longest6_v1_%j.err
#SBATCH --open-mode=append               # a requeued job keeps the log of the instance it resumes
#SBATCH --partition dev
# CARLA longest6 v1 eval on our cluster: our values for scripts/slurm/eval_longest6_v1.sh, which documents the settings
# (SEEDS, WORKERS, COMPLETE_RUN, the COSIM_* ablation settings, ...).
#   RUN_DIR=<run directory inside the project folder> sbatch -w <node> scripts/kesai/5_eval_longest6_v1.sh
# Changed against the reference: RUN_DIR must be given, and CARLA, carla_garage and the conda environments are
# taken from EXTERNAL_HOME (cluster_env.sh).
source scripts/kesai/cluster_env.sh || exit 1

set -a  # every assignment up to "set +a" reaches scripts/slurm/eval_longest6_v1.sh
GARAGE_PY=${GARAGE_PY:-$EXTERNAL_HOME/miniconda3/envs/garage/bin/python}   # cp37: the CARLA 0.9.10 egg
SERVER_PY=${SERVER_PY:-$EXTERNAL_HOME/miniconda3/envs/carl/bin/python}     # helper steps and REPORT=1's HTML report
CARLA_ROOT=${CARLA_ROOT:-$EXTERNAL_HOME/CARLA_0.9.10}
GARAGE_WORK_DIR=${GARAGE_WORK_DIR:-$EXTERNAL_HOME/carla_garage_1}
STAGE_DIR=${STAGE_DIR-$([ "$CLUSTER" = kesai ] && echo /dev/shm)}
RUN_DIR=${RUN_DIR:?set RUN_DIR to the run directory}
WANDB_REPORT=${WANDB_REPORT:-0}  # the generic job refuses a report of its own: REPORT_TO_WANDB=1 reports
REPORT_TO_WANDB=${REPORT_TO_WANDB:-0}  # 1: this job reports its result at its end (eval_then_report.sh)
set +a
require_inside_project "$RUN_DIR" RUN_DIR || exit 1
# a run folder the job completes is written to as well; another model file of the run stays inside too
[ -z "${COMPLETE_RUN:-}" ] || require_inside_project "$COMPLETE_RUN" COMPLETE_RUN || exit 1
[ -z "${CKPT:-}" ] || require_inside_project "$CKPT" CKPT || exit 1

REPORT_KIND=longest6_v1 exec bash scripts/kesai/eval_then_report.sh scripts/slurm/eval_longest6_v1.sh
