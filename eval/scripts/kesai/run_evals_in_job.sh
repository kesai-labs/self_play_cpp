#!/bin/bash
# Runs the evaluations of a finished training run one after the other inside the Slurm job that trained it, so that
# they do not wait for nodes of their own (user, 2026-12-06: "in the future can you start evals alls on the same job as
# the train sequentially then they dont need to requeue"). tools/cluster_train.sbatch calls it with EVALUATE=1 once
# the trainer has left its mark of a finished run:
#   RUN_DIR=<absolute run directory> bash eval/scripts/kesai/run_evals_in_job.sh
# EVALUATIONS replaces the list (default_evaluations.sh, the one submit_run_evals.sh submits). Each site script runs
# from eval/ with bash, as sbatch runs it in a job of its own, but in this job's allocation, so its #SBATCH lines do not
# apply: the job must hold what the evaluations ask for, a whole 8-GPU node with all its memory (--mem=0; AlpaSim alone
# asks for 400 GB, and the 60 route runs of either Town13 validation take about 550 GB). What the training job's environment
# would tell them otherwise is set as a job of their own has it:
#   - PD names eval/ (job_env.sh would take the training's SLURM_SUBMIT_DIR, the repository's root);
#   - one task with every CPU of the node (the training's eight ranks of 60 CPUs would be the default of every srun
#     in them that names no task count, as SLURM_NTASKS and SLURM_CPUS_PER_TASK are srun's -n and -c).
# Each writes experiments/logs/<site script>_<job id>.out and .err under eval/, appended to as a requeued job's log is.
# nuPlan copies the job's logs that exist when it ends (experiments/logs/*_<job id>.out) next to its results, so a
# later evaluation's log would be among them: nuPlan runs first. Each reports its own result to wandb at its end
# (REPORT_TO_WANDB=1 unless set otherwise; eval_then_report.sh). A failed evaluation does not stop the ones after it.
# Exit code: 0 when every one succeeded, else 1. Not in the reference.
set -u
EVAL_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P) || exit 1
source "$EVAL_ROOT/scripts/kesai/default_evaluations.sh" || exit 1
EVALUATIONS=${EVALUATIONS:-$DEFAULT_EVALUATIONS}
case "${RUN_DIR:-}" in
    /*) [ -d "$RUN_DIR" ] || { echo "run_evals_in_job.sh: RUN_DIR=$RUN_DIR is not a directory" >&2; exit 1; } ;;
    *) echo "run_evals_in_job.sh: set RUN_DIR to the absolute path of the run directory" >&2; exit 1 ;;
esac
for site_script in $EVALUATIONS; do  # every name before the first evaluation starts
    [ -f "$EVAL_ROOT/scripts/kesai/$site_script" ] \
        || { echo "run_evals_in_job.sh: no scripts/kesai/$site_script in $EVAL_ROOT" >&2; exit 1; }
done
cd "$EVAL_ROOT" || exit 1
mkdir -p experiments/logs || exit 1
node_cpus=${SLURM_CPUS_ON_NODE:-$(nproc)}
export RUN_DIR PD="$EVAL_ROOT" REPORT_TO_WANDB=${REPORT_TO_WANDB:-1}
export SLURM_NTASKS=1 SLURM_NPROCS=1 SLURM_TASKS_PER_NODE=1 SLURM_CPUS_PER_TASK="$node_cpus"
unset SLURM_NTASKS_PER_NODE
failed=()
for site_script in $EVALUATIONS; do
    log=experiments/logs/${site_script%.sh}_${SLURM_JOB_ID:-local}
    start=$SECONDS
    echo "== $(date '+%F %T') $site_script, log $EVAL_ROOT/$log.out"
    bash "scripts/kesai/$site_script" >> "$log.out" 2>> "$log.err"
    status=$?
    echo "== $(date '+%F %T') $site_script ended with exit code $status after $(((SECONDS - start) / 60)) min"
    [ "$status" -eq 0 ] || failed+=("$site_script")
done
if [ "${#failed[@]}" -gt 0 ]; then
    echo "run_evals_in_job.sh: failed: ${failed[*]} (their logs above)" >&2
    exit 1
fi
