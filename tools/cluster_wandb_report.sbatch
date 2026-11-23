#!/usr/bin/env bash
# Puts one run on wandb completely, with the results of its evaluations:
#   1. `spc_wandb upload <run folder>`: every line of metrics.jsonl is on the server and the run is marked as ended,
#      also when no uploader was running when its training ended;
#   2. eval/scripts/kesai/report_run_evals.sh: the headline number of each finished evaluation becomes
#      final_eval/... on the run's page. It refuses a run that is still running on the server, hence the order.
#
#   sbatch -w rtx-01 [--dependency=afterany:<the run's last evaluation job>] \
#       [--export=ALL,SPC_WANDB_BINARY=bin/<a kept copy of spc_wandb>] \
#       tools/cluster_wandb_report.sbatch <project> <run folder>
#
# Submit it from the checkout whose tools/ and eval/ it shall use; the run folder may be relative to that checkout.
# Safe to run again at any time: the upload sends only the lines the server lacks, and a result that was reported
# carries the marker .reported_to_wandb. The job fails with the uploader's exit code, and reports nothing, when the
# upload fails; it fails when a report fails. Small on purpose (2 CPUs, 4 GB, no GPU, `low`:
# tools/cluster_wandb_follow.sbatch says why). Memory is what makes a small job wait on a busy node: a node gives
# out 959,271 MB, and on 2026-11-22 other users' jobs left about 40 GB of it on rtx-01 and on rtx-06.
#
# A batch script on purpose, not `sbatch --wrap`: a wrapped command line runs under /bin/sh, which is dash on this
# cluster and has no `source`. The four jobs queued on 2026-11-22 with `--wrap="source ../tools/wandb_env.sh && ..."`
# could only fail (job 6929 did: "source: not found", exit code 127, after 0 seconds).
#SBATCH --job-name spcpp_wandb_report
#SBATCH --partition low
#SBATCH --nodes 1
#SBATCH --ntasks 1
#SBATCH --cpus-per-task 2
#SBATCH --mem 4G
#SBATCH --time 20
#SBATCH --requeue
#SBATCH --open-mode append
#SBATCH --output tmp/wandb_report_%j.log
set -uo pipefail

if [ $# -ne 2 ]; then
    echo "usage: cluster_wandb_report.sbatch <project> <run folder> (got $# arguments)" >&2
    exit 2
fi
cd "${SLURM_SUBMIT_DIR:?not started by Slurm: SLURM_SUBMIT_DIR names the checkout}" || exit 1
project=$1
# absolute, as the evaluations' report wants it
run_dir=$(cd "$2" 2>/dev/null && pwd -P) || { echo "cluster_wandb_report.sbatch: no such run folder: $2" >&2; exit 1; }
source tools/wandb_env.sh || exit 1
# SPC_WANDB_BINARY names another program than this checkout's build, for example a kept copy while the checkout is
# being rebuilt
program=${SPC_WANDB_BINARY:-build/release/src/app/spc_wandb}
if [ ! -f "$program" ] || [ ! -x "$program" ]; then
    echo "cluster_wandb_report.sbatch: $program is not a program (build spc_wandb, or name a copy with SPC_WANDB_BINARY)" >&2
    exit 1
fi

echo "== $(date '+%F %T') node $(hostname): run folder $run_dir, project $project"
"$program" upload "$run_dir" --project "$project"
upload_status=$?
if [ "$upload_status" -ne 0 ]; then
    echo "== $(date '+%F %T') the upload failed (exit code $upload_status): no evaluation is reported" >&2
    exit "$upload_status"
fi
WANDB_PROJECT=$project RUN_DIR=$run_dir bash eval/scripts/kesai/report_run_evals.sh
report_status=$?
echo "== $(date '+%F %T') the evaluations' report ended with exit code $report_status"
exit "$report_status"
