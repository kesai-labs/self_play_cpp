#!/bin/bash
#SBATCH --job-name eval_town13_val
#SBATCH --ntasks 1
#SBATCH --nodes 1
#SBATCH --cpus-per-task 160
#SBATCH --mem=480G
#SBATCH --time 4:00:00
#SBATCH --output experiments/logs/carla_town13_val_%j.out
#SBATCH --error experiments/logs/carla_town13_val_%j.err
#SBATCH --partition dev
# CARLA Town13 validation on our cluster (user, 2026-12-09): Leaderboard 2.0's 20 validation routes on Town13
# (routes_validation.xml of CaRL's original_leaderboard), driven by the job of longest6 v2 with BENCHMARK=town13_val:
# the same evaluator, agent and policy server, other routes. Our values for scripts/slurm/eval_longest6_v2.sh, which
# documents the settings (SEEDS, WORKERS, the COSIM_* ablation settings, ...).
#   RUN_DIR=<run directory inside the project folder> sbatch scripts/kesai/8_eval_town13_val.sh
# As a job of its own it asks for what it uses (user, 2026-12-11, on two of its jobs that waited for whole 8-GPU
# nodes: "So update it for future training runs to only request the ressources they need"): no GPU and not the whole
# node, so it starts on any node with this much free. Nothing in it computes on a GPU (CARLA runs under -nullrhi, the
# policy server and the agent on the CPU). A route run holds 9 to 12 GB and about 2 cores; 160 CPUs and 480 GB run 40
# of the 60 route runs (20 routes x the 3 seeds) at a time, which took 50 min with k_0151_1000's model (job 14998; 48
# at a time on 160 CPUs and 536 GB: 35 min, job 14772). The 4 hours leave room for a worker that drives two of the
# longest routes. A job of more than 32 workers takes two of a node's four CARLA port ranges (claim_port_base,
# scripts/slurm/job_env.sh). Inside a training job (run_evals_in_job.sh) these lines do not apply.
# Route runs at a time (WORKERS, unless given): one per 12 GB of the job's memory, at most one per route run (64);
# on a whole node (--mem=0, as a training job that evaluates itself holds it) every route run has a worker of its own
# from the start, because one of these routes takes about as long as all of longest6.
# Among the evaluations of a run, the last of them (default_evaluations.sh; user, 2026-12-09: "Make town 13 eval one
# that is automatically queued at the end of training (or executed in parallel)").
# The generic job does not zero the other vehicles' stopped time for this benchmark (COSIM_ZERO_PARTNER_STOPPED_TIME 0;
# user, 2026-12-09: "turn it off for town 13 please."); longest6 keeps the server's 1.
# The generic job lets the ego back up on this benchmark (COSIM_PEDAL_REVERSE 1; user, 2026-12-11: "turn it on by
# default for the Town 13 eval"); longest6 keeps the server's 0.
# The generic job shows the ego its own true box and zeroes no small jerk of a standing ego on this benchmark
# (COSIM_PERCEIVED_SIZE_MARGIN_M 0, COSIM_STANDSTILL_JERK_DEADBAND_MPS3 0; user, 2026-12-11: "I want to keep this
# setting as default for now"); longest6 keeps the server's, the reference's 0.2 m and 1.5 m/s^3.
# The generic job gives the route's goals the lanes the route drives on, counts those where the route leaves the lane
# beside it as reached at 2 m, and sends no parked vehicle that the ego could not be at within 3 s on this benchmark
# (COSIM_ROUTE_GOAL_LANES 1, COSIM_GATE_GOAL_RADIUS_M 2, COSIM_PARKED_HORIZON_S 3; user, 2026-12-14: "Ok make it the
# default"); longest6 keeps the lanes the simulator finds, has no gates and is sent every vehicle.
# On longest6 as here, the generic job draws stop lines across their lanes, counts a goal as reached at 5 m and caps the
# ego's acceleration at 2.6 m/s^2 (COSIM_STOP_SIGN_LANE_LINES 1, COSIM_GOAL_RADIUS_M 5, COSIM_ACCEL_LIMIT_MPS2 2.6; user,
# 2026-12-12: "Also make those the default values."), where the server's defaults are the reference's.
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
# One route run per 12 GB of the job's memory (job 14998: 40 in 480 GB), at most one per route run. SLURM_MEM_PER_NODE
# is in MB; without it (not under Slurm), or 0, the generic job's default (64) holds.
if [ -z "${WORKERS:-}" ] && [[ "${SLURM_MEM_PER_NODE:-}" =~ ^[0-9]+$ ]] && [ "$SLURM_MEM_PER_NODE" -gt 0 ]; then
    WORKERS=$((SLURM_MEM_PER_NODE / 12288))
    [ "$WORKERS" -gt 64 ] && WORKERS=64
    [ "$WORKERS" -lt 1 ] && WORKERS=1
fi
set +a
require_inside_project "$RUN_DIR" RUN_DIR || exit 1

REPORT_KIND=town13_val exec bash scripts/kesai/eval_then_report.sh scripts/slurm/eval_longest6_v2.sh
