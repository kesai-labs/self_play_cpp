#!/bin/bash
# Submits the evaluations of one training run, all at once: they run side by side on as many nodes as are free.
#   RUN_DIR=<absolute run directory> [AFTER_JOB=<training job id>] bash scripts/kesai/submit_run_evals.sh [sbatch options]
# nuPlan reactive, nuPlan non-reactive, longest6 v2, self-play and AlpaSim (about 2, 1.5, 25, 12 and 38 minutes on a
# whole 8-GPU node: the evaluations of k_0117_3000, nuPlan as it runs since 2026-12-04, self-play estimated for its
# 20,000 scenarios; AlpaSim since 2026-11-29, user: "when you run eval suites include alpasim"). Not by default:
# longest6 v1 (user, 2026-11-26: "disable evals for longest6 v1 by default"; add 5_eval_longest6_v1.sh to
# EVALUATIONS for it). EVALUATIONS replaces the list of site scripts.
# In parallel (user, 2026-11-23: "You can let them run in parallel on the dev partition"): every job asks for a
# whole 8-GPU node of the site scripts' partition (dev) and names none, so Slurm takes whichever is free. The
# partition gives this account 32 GPUs, so four jobs run at once and the fifth starts when one has ended.
# With -w <node> among the sbatch options they all wait for that node and run there one after the other.
# What jobs of one run share is made for it: the .pt conversion, the binding's build and the copy of the nuPlan
# city bins hold locks, the CARLA map cache of the job home is put in place by renaming, CARLA's ports are per
# node, and every job writes a results folder of its own.
# AFTER_JOB: each evaluation starts only when that job has ended successfully (afterok), so the evaluations of a
# training that is still running can be submitted.
# Every job reports its result to wandb at its end (REPORT_TO_WANDB=1 unless it is set otherwise here; see
# eval_then_report.sh): there is no report job. Prints one line per submitted job. Not in the reference.
set -u
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P) || exit 1
EVALUATIONS=${EVALUATIONS:-3_eval_nuplan_reactive.sh 4_eval_nuplan_nonreactive.sh 6_eval_longest6_v2.sh 2_eval_selfplay.sh 7_eval_alpasim.sh}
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
