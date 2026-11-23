#!/usr/bin/env bash
# Uploads run folders to wandb with spc_wandb, outside of the trainer: for trainings that were started without
# `wandb=true` (they keep running untouched: the uploader only reads their metrics.jsonl) and for runs that have
# ended. A training started with `wandb=true wandb_project=...` needs none of this: it starts its own uploader.
#
#   sbatch -w rtx-06 tools/cluster_wandb_follow.sbatch <project> <group> <run folder>[=<tag>[,<tag>...]] ...
#
# One uploader per folder, all in this one job; the job ends when every run has ended (its last line reached
# train.total_timesteps) or when it is cancelled. A folder whose trainer goes quiet for 15 minutes (preempted,
# waiting in the queue) shows as stopped on the server until lines come again. Starting this job again for the
# same folders at any time is safe: an uploader continues behind the last line the server has.
#
# Small on purpose: 2 CPUs, no GPU. It is in the `low` partition because four 8-GPU jobs of 480 CPUs fill this
# account's limit of 1,920 CPUs in `dev` to the last CPU; a `low` job that is preempted is requeued and simply
# attaches again. Uses a copy of the program, so a later build in this checkout does not touch a running job.
# A job of 2 days does not start while pending `dev` jobs hold the node's coming hours; `--time=7:00:00` did.
#
# How it ends when Slurm takes the job away (cancelled, preempted, out of time): each uploader gets SIGTERM, sends
# what it has read, reports its run as stopped and exits; Slurm waits for that (KillWait, 30 s). Three things are
# needed for it, each found by cancelling a job (2026-11-22, jobs 6916, 6936 and 6937, whose uploaders died silently):
#   - the uploaders run in a job step (srun): at a preemption only the processes of steps are signalled;
#   - the shell around them in the step is the process Slurm signals; it hands the signal on to the uploaders and
#     waits for them (left alone it would die and take them with it, or, ignoring the signal, leave them
#     unaware until they are killed);
#   - this batch script survives the signal too (the trap at its end): a cancelled job signals the batch script,
#     and when that ends, Slurm kills every step at once.
#SBATCH --job-name spcpp_wandb_follow
#SBATCH --partition low
#SBATCH --nodes 1
#SBATCH --ntasks 1
#SBATCH --cpus-per-task 2
#SBATCH --mem 4G
#SBATCH --time 2-00:00
#SBATCH --requeue
#SBATCH --open-mode append
#SBATCH --output tmp/wandb_follow_%j.log
set -uo pipefail

if [ "${1:-}" = "--step" ]; then
    # inside the job step: <program> <project> <group> <run folder>[=<tag>,...] ...
    program=$2
    project=$3
    group=$4
    shift 4
    uploaders=()
    for spec in "$@"; do
        folder=${spec%%=*}
        tag_options=()
        if [ "$spec" != "$folder" ]; then
            IFS=, read -r -a tags <<< "${spec#*=}"
            for tag in "${tags[@]}"; do tag_options+=(--tag "$tag"); done
        fi
        "$program" follow "$folder" --project "$project" --group "$group" "${tag_options[@]}" &
        uploaders+=($!)
    done
    # Slurm signals this shell, the step's task, and not its children: hand the signal on. `wait` returns when
    # the handler has run, so wait again until every uploader has ended.
    trap 'kill -TERM "${uploaders[@]}" 2>/dev/null' TERM INT
    while [ -n "$(jobs -rp)" ]; do wait; done
    exit 0
fi

cd "$SLURM_SUBMIT_DIR"
source tools/wandb_env.sh
project=${1:?usage: cluster_wandb_follow.sbatch <project> <group> <run folder>[=<tag>,...] ...}
group=${2:?the group is missing}
shift 2
# a copy of the program: SPC_WANDB_BINARY names another one than this checkout's build, for example a kept copy
# while the checkout is being rebuilt
program=tmp/spc_wandb_follow_${SLURM_JOB_ID}
cp "${SPC_WANDB_BINARY:-build/release/src/app/spc_wandb}" "$program" || exit 1
echo "== $(date '+%F %T') node $(hostname): following $# run folder(s) for project $project, group $group"
# A handler that does nothing: the script lives on until srun returns, and srun (which a plain `trap ''` would
# make deaf to the signal as well) keeps its own handling.
trap ':' TERM INT
srun --ntasks=1 bash tools/cluster_wandb_follow.sbatch --step "$program" "$project" "$group" "$@"
echo "== $(date '+%F %T') every uploader has ended (exit code $?)"
