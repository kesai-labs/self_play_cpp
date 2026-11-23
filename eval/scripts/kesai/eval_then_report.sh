#!/bin/bash
# The last step of a site script (2_ to 6_): runs the generic evaluation job and then, inside the same Slurm job,
# reports the evaluation's result to the run's page on wandb.
#   REPORT_KIND=<evaluation> exec bash scripts/kesai/eval_then_report.sh scripts/slurm/<generic job>
# REPORT_TO_WANDB=1 switches the report on. submit_run_evals.sh sets it for the evaluations of a run; a job that is
# submitted by hand (a try-out on part of a node, fewer scenarios, another results folder) does not report unless
# it is set. The report is scripts/kesai/report_run_evals.sh for this job's evaluation alone: the run's other
# evaluations run on other nodes at the same time and report themselves.
# Why here: wandb work is never a Slurm job of its own (user, 2026-11-23). A small extra job takes a few CPUs of a
# node and keeps every whole-node job off it; inside the evaluation job the report costs nothing.
# Exit code: the evaluation's when it failed (nothing is reported then), else the report's, so that a job whose
# result did not reach wandb shows as failed. Its result is in $RUN_DIR/eval all the same, and
# `RUN_DIR=<run> bash scripts/kesai/report_run_evals.sh` at the end of any later job of the run reports it.
# Not in the reference, whose generic jobs report themselves (WANDB_REPORT=1) with the key in the job's environment.
GENERIC_JOB=${1:?usage: REPORT_KIND=<evaluation> bash scripts/kesai/eval_then_report.sh scripts/slurm/<generic job>}
if [ "${REPORT_TO_WANDB:-0}" = 1 ] && [ -z "${REPORT_KIND:-}" ]; then
    echo "eval_then_report.sh: REPORT_KIND must name the evaluation that $GENERIC_JOB runs" >&2
    exit 1
fi
bash "$GENERIC_JOB"
status=$?
[ "${REPORT_TO_WANDB:-0}" = 1 ] || exit "$status"
if [ "$status" -ne 0 ]; then
    echo "eval_then_report.sh: the evaluation ended with exit code $status; nothing is reported to wandb"
    exit "$status"
fi
echo "== $(date '+%F %T') the evaluation has ended; reporting $REPORT_KIND to wandb"
bash scripts/kesai/report_run_evals.sh "$REPORT_KIND"
report_status=$?
echo "== $(date '+%F %T') the report ended with exit code $report_status"
exit "$report_status"
