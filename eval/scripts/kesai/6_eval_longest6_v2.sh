#!/bin/bash
#SBATCH --job-name eval_longest6_v2
#SBATCH --ntasks 1
#SBATCH --nodes 1
#SBATCH --cpus-per-task 128
#SBATCH --mem=160G
#SBATCH --time 2:00:00
#SBATCH --output experiments/logs/carla_longest6_v2_%j.out
#SBATCH --error experiments/logs/carla_longest6_v2_%j.err
#SBATCH --partition dev
# CARLA longest6 v2 eval on our cluster: our values for scripts/slurm/eval_longest6_v2.sh, which documents the settings
# (SEEDS, WORKERS, the COSIM_* ablation settings, ...).
#   RUN_DIR=<run directory inside the project folder> sbatch scripts/kesai/6_eval_longest6_v2.sh
# As a job of its own it asks for what it uses (user, 2026-12-09: "update the longest6 eval script for future runs so
# that it only requests the ressources that it effectively uses"): no GPU and not the whole node, so it starts on any
# node that has this much free. Nothing in it computes on a GPU (CARLA runs under -nullrhi, the policy server and the
# agent on the CPU). Its 32 workers keep about 66 threads busy and hold 114 GiB at the peak (the job's cgroup). With
# k_0151_1000's model the whole job took 10 min 43 s on these 128 CPUs (64 cores with both threads; job 14742), 8 min
# 36 s on 256 (job 14744) and 10 min 10 s on a whole 8-GPU node (job 14614). Another CARLA job may run on the node:
# each takes a port range of its own (claim_port_base, scripts/slurm/job_env.sh); two of these jobs started in one
# second beside a 7-GPU training, on a node with 480 of its 512 CPUs taken, took 11 min 49 s and 12 min 34 s (jobs
# 14750 and 14751). Inside a training job (run_evals_in_job.sh) these lines do not apply.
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
