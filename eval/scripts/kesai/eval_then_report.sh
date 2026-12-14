#!/bin/bash
# The last step of a site script (2_ to 9_): runs the generic evaluation job and then, inside the same Slurm job,
# reports the evaluation's result to the run's page on wandb.
#   REPORT_KIND=<evaluation> exec bash scripts/kesai/eval_then_report.sh scripts/slurm/<generic job>
# REPORT_TO_WANDB=1 switches the report on. submit_run_evals.sh sets it for the evaluations of a run; a job that is
# submitted by hand (a try-out on part of a node, fewer scenarios, another results folder) does not report unless
# it is set. The report is scripts/kesai/report_run_evals.sh for this job's evaluation alone: the run's other
# evaluations run on other nodes at the same time and report themselves.
# What is reported is the folder this job wrote, which the generic job names through RESULT_FOLDER_FILE
# (name_result_folder, scripts/slurm/job_env.sh), never one that is looked for: an ablation in $RUN_DIR/eval or an
# evaluation that runs beside this one is not mistaken for it. A folder without a result fails the report.
# Why here: wandb work is never a Slurm job of its own (user, 2026-11-23). A small extra job takes a few CPUs of a
# node and keeps every whole-node job off it; inside the evaluation job the report costs nothing.
# Exit code: the evaluation's when it failed (nothing is reported then), else the report's, so that a job whose
# result did not reach wandb shows as failed. Its result is in $RUN_DIR/eval all the same, and
# `RUN_DIR=<run> bash scripts/kesai/report_run_evals.sh <evaluation>=<result folder>` at the end of any later job of
# the run reports it.
# Not in the reference, whose generic jobs report themselves (WANDB_REPORT=1) with the key in the job's environment.
GENERIC_JOB=${1:?usage: REPORT_KIND=<evaluation> bash scripts/kesai/eval_then_report.sh scripts/slurm/<generic job>}
unset RESULT_FOLDER_FILE
if [ "${REPORT_TO_WANDB:-0}" = 1 ]; then
    if [ -z "${REPORT_KIND:-}" ]; then
        echo "eval_then_report.sh: REPORT_KIND must name the evaluation that $GENERIC_JOB runs" >&2
        exit 1
    fi
    # A run's CARLA number on wandb is the whole benchmark's, and report_run_evals.sh takes no other: refused here,
    # before the hours of driving, as 7_eval_alpasim.sh refuses another protocol. What the policy is told of its car
    # and how the harness drives it (COSIM_*) is the caller's choice and stands in the result folder's name.
    case "$REPORT_KIND" in
        longest6_v1 | longest6_v2 | town13_val | town13_1_0)
            if [ "${SEEDS-0 1 2}" != "0 1 2" ] || [ "${REPETITIONS:-1}" != 1 ] || [ "${SCENARIOS:-1}" != 1 ] \
                || [ -n "${ROUTE_SUBSET:-}" ]; then
                echo "eval_then_report.sh: SEEDS=\"${SEEDS-0 1 2}\" REPETITIONS=${REPETITIONS:-1} SCENARIOS=${SCENARIOS:-1}" \
                     "ROUTE_SUBSET=\"${ROUTE_SUBSET:-}\" is not what a run's $REPORT_KIND number on wandb means (every route" \
                     "with its scenarios, once for each of the seeds 0 1 2); submit it with REPORT_TO_WANDB=0" >&2
                exit 1
            fi
            ;;
    esac
    RESULT_FOLDER_FILE=$(mktemp) || exit 1
    export RESULT_FOLDER_FILE
fi
bash "$GENERIC_JOB"
status=$?
[ "${REPORT_TO_WANDB:-0}" = 1 ] || exit "$status"
result_folder=$(cat "$RESULT_FOLDER_FILE")
rm -f "$RESULT_FOLDER_FILE"
if [ "$status" -ne 0 ]; then
    echo "eval_then_report.sh: the evaluation ended with exit code $status; nothing is reported to wandb"
    exit "$status"
fi
if [ -z "$result_folder" ]; then
    echo "eval_then_report.sh: $GENERIC_JOB named no result folder (name_result_folder); nothing is reported to wandb" >&2
    exit 1
fi
echo "== $(date '+%F %T') the evaluation has ended; reporting $REPORT_KIND to wandb: $result_folder"
bash scripts/kesai/report_run_evals.sh "$REPORT_KIND=$result_folder"
report_status=$?
echo "== $(date '+%F %T') the report ended with exit code $report_status"
exit "$report_status"
