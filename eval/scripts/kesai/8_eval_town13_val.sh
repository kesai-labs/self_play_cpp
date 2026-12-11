#!/bin/bash
#SBATCH --job-name eval_town13_val
#SBATCH --ntasks 1
#SBATCH --nodes 1
#SBATCH --time 1-00:00
#SBATCH --gres gpu:8
#SBATCH --mem=0
#SBATCH --exclusive                      # whole node on either cluster, --mem=0 = all of its memory
#SBATCH --output experiments/logs/carla_town13_val_%j.out
#SBATCH --error experiments/logs/carla_town13_val_%j.err
#SBATCH --partition dev
# CARLA Town13 validation on our cluster (user, 2026-12-09): Leaderboard 2.0's 20 validation routes on Town13
# (routes_validation.xml of CaRL's original_leaderboard), driven by the job of longest6 v2 with BENCHMARK=town13_val:
# the same evaluator, agent and policy server, other routes. Our values for scripts/slurm/eval_longest6_v2.sh, which
# documents the settings (SEEDS, WORKERS, the COSIM_* ablation settings, ...).
#   RUN_DIR=<run directory inside the project folder> sbatch scripts/kesai/8_eval_town13_val.sh
# Every route run gets a worker of its own (20 routes x the 3 seeds = 60 CARLA servers on the node), because one of
# these routes takes about as long as all of longest6. Among the evaluations of a run, the last of them
# (default_evaluations.sh; user, 2026-12-09: "Make town 13 eval one that is automatically queued at the end of
# training (or executed in parallel)").
# The generic job does not zero the other vehicles' stopped time for this benchmark (COSIM_ZERO_PARTNER_STOPPED_TIME 0;
# user, 2026-12-09: "turn it off for town 13 please."); longest6 keeps the server's 1.
# The generic job lets the ego back up on this benchmark (COSIM_PEDAL_REVERSE 1; user, 2026-12-11: "turn it on by
# default for the Town 13 eval"); longest6 keeps the server's 0.
# The routes file is driven as it is, the 8 routes that start in a parking lane included (user, 2026-12-09: "we
# definetly don't drop scenarios or hack the benchmark in any other way"): the generic job takes no other file.
# Not in the reference. RUN_DIR must be given, and CARLA, CaRL and the conda environment are taken from EXTERNAL_HOME
# (cluster_env.sh), as in 6_eval_longest6_v2.sh.
source scripts/kesai/cluster_env.sh || exit 1

set -a  # every assignment up to "set +a" reaches scripts/slurm/eval_longest6_v2.sh
BENCHMARK=town13_val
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

REPORT_KIND=town13_val exec bash scripts/kesai/eval_then_report.sh scripts/slurm/eval_longest6_v2.sh
