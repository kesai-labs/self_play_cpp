#!/bin/bash
# Submits the evaluations of one training run, all at once: they run side by side on as many nodes as are free.
#   RUN_DIR=<absolute run directory> [AFTER_JOB=<training job id>] bash scripts/kesai/submit_run_evals.sh [sbatch options]
# A new full run evaluates itself instead, one evaluation after the other inside its training job (EVALUATE=1 of
# tools/cluster_train.sbatch, run_evals_in_job.sh; user, 2026-12-06); this script is for a run that has ended.
# The evaluations: default_evaluations.sh (nuPlan reactive and non-reactive, self-play, longest6 v2, AlpaSim and
# CARLA's Town13 validation, on CARLA 0.9.15 and on 1.0; not longest6 v1). EVALUATIONS replaces the list of site scripts.
# In parallel (user, 2026-11-23: "You can let them run in parallel on the dev partition"): every job but longest6 v2
# and the two of Town13 asks for a whole 8-GPU node of the site scripts' partition (dev) and names none, so Slurm
# takes whichever is free. The partition gives this account 32 GPUs, so four such jobs run at once and the others
# start as these end. longest6 v2 asks for 128 CPUs and 160 GB without a GPU (user, 2026-12-09;
# 6_eval_longest6_v2.sh), Town13's for 160 CPUs and 480 GB each without one (user, 2026-12-11;
# 8_eval_town13_val.sh, 9_eval_town13_1_0.sh), and they start on any node that has them free. With -w <node> among the sbatch options they all wait for that node, and the
# whole-node ones run there one after the other.
# What jobs of one run share is made for it: the .pt conversion, the binding's build and the copy of the nuPlan
# city bins hold locks, the CARLA map cache of the job home is put in place by renaming, CARLA's ports are per
# node, and every job writes a results folder of its own.
# AFTER_JOB: each evaluation starts only when that job has ended successfully (afterok), so the evaluations of a
# training that is still running can be submitted.
# Every job reports its result to wandb at its end (REPORT_TO_WANDB=1 unless it is set otherwise here; see
# eval_then_report.sh): there is no report job. Prints one line per submitted job. Not in the reference.
set -u
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P) || exit 1
source "$SCRIPT_DIR/default_evaluations.sh" || exit 1
EVALUATIONS=${EVALUATIONS:-$DEFAULT_EVALUATIONS}
export REPORT_TO_WANDB=${REPORT_TO_WANDB:-1}  # sbatch hands the submitting shell's environment to the job
dependency=${AFTER_JOB:+afterok:$AFTER_JOB}
for site_script in $EVALUATIONS; do
    job_id=$(bash "$SCRIPT_DIR/submit_eval.sh" "$site_script" --parsable ${dependency:+--dependency="$dependency"} "$@") \
        || { echo "submit_run_evals.sh: submitting $site_script failed; the jobs listed above stay queued" >&2; exit 1; }
    job_id=${job_id%%;*}  # --parsable prints <job id>[;<cluster>]
    case "$job_id" in
        ''|*[!0-9]*) echo "submit_run_evals.sh: no job id for $site_script (sbatch printed: $job_id)" >&2; exit 1 ;;
    esac
    echo "$site_script: job $job_id${dependency:+, starts $dependency}"
done
