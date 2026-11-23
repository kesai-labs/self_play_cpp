#!/bin/bash
# Queues the evaluations of one training run, one after the other, on the node the sbatch options name:
#   RUN_DIR=<absolute run directory> [AFTER_JOB=<training job id>] bash scripts/kesai/submit_run_evals.sh -w <node> [more sbatch options]
# Order: nuPlan reactive, nuPlan non-reactive, longest6 v2, longest6 v1, self-play: the shortest first (about 20,
# 20, 30 to 80, 60 to 75 and 120 minutes on a whole 8-GPU node), so that a node lost on the way costs the least.
# No AlpaSim: 7_eval_alpasim.sh refuses to run. EVALUATIONS names other site scripts or another order.
# AFTER_JOB: the first evaluation starts only when that job has ended successfully (afterok), so the evaluations
# of a training that is still running can be queued. Every further evaluation starts when the one before it has
# ended, however it ended (afterany): a failed evaluation does not hold up the others. Each of the jobs asks for
# the whole node, so they never run side by side. Prints one line per submitted job. Not in the reference.
set -u
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P) || exit 1
EVALUATIONS=${EVALUATIONS:-3_eval_nuplan_reactive.sh 4_eval_nuplan_nonreactive.sh 6_eval_longest6_v2.sh 5_eval_longest6_v1.sh 2_eval_selfplay.sh}
dependency=${AFTER_JOB:+afterok:$AFTER_JOB}
for site_script in $EVALUATIONS; do
    job_id=$(bash "$SCRIPT_DIR/submit_eval.sh" "$site_script" --parsable ${dependency:+--dependency="$dependency"} "$@") \
        || { echo "submit_run_evals.sh: submitting $site_script failed; the jobs listed above stay queued" >&2; exit 1; }
    job_id=${job_id%%;*}  # --parsable prints <job id>[;<cluster>]
    case "$job_id" in
        ''|*[!0-9]*) echo "submit_run_evals.sh: no job id for $site_script (sbatch printed: $job_id)" >&2; exit 1 ;;
    esac
    echo "$site_script: job $job_id${dependency:+, starts $dependency}"
    dependency=afterany:$job_id
done
