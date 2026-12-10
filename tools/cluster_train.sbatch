#!/usr/bin/env bash
# Runs spc_train on the cluster with one rank per GPU. Submit from the project folder on the login node.
#
# One node:
#   sbatch -w rtx-06 --ntasks=<ranks> --gres=gpu:<ranks> --cpus-per-task=<cpus per rank> --mem=<memory> \
#          --time=<minutes> tools/cluster_train.sbatch <section.key=value>...
# Two nodes (--gres and --mem count per node):
#   sbatch -N 2 -w rtx-01,rtx-06 --ntasks-per-node=<ranks per node> --gres=gpu:<ranks per node> \
#          --cpus-per-task=<cpus per rank> --mem=<memory per node> --time=<minutes> tools/cluster_train.sbatch ...
#
# Sizing (measured 2026-11-20): a rank with 64 workers and the 128 training maps holds 6.3 GiB of host memory, so
# 16 GB per rank are plenty. A node offers 480 CPUs to jobs; 64 workers want at least 60 CPUs per rank. Slurm
# splits a job's CPUs over the two sockets as it likes, and each rank uses the CPUs of its GPU's socket (4 of the
# 7 GPUs sit on socket 0), so with 7 ranks ask for 68 CPUs per rank to give the ranks on socket 0 about 60.
# With log replay (extensions.log_replay, the default since 2026-12-07) the job copies the scenario store into its
# /dev/shm (below), so --mem must also hold the store (the nuPlan train split: 67 GB), and a rank holds the store's maps
# (0.3 GB, with NuRec's 1,739 scenes 5 GB; sim/README.md, "The maps' road lists").
#
# Rules of this project on the cluster (CLAUDE.md): nodes rtx-01 and rtx-06 only, at most 7 GPUs in total.
# Exception approved by the user on 2026-11-20 (PLAN.md section 11): one full 8-GPU training run with the config of
# reference run k_scaled_0085 on an 8-GPU node, for example
#   sbatch -w rtx-02 --ntasks=8 --gres=gpu:8 --cpus-per-task=60 --mem=320G --time=3-00:00 --requeue \
#          --open-mode=append tools/cluster_train.sbatch \
#          train.seed=1000 train.data_dir=experiments/<name> run_name=<name> tb=true
# (the maps: the default env.map_dir, maps/carla_128_affine_aug of this checkout, maps/README.md)
# A requeued or restarted job resumes from experiments/<name>/trainer_state.safetensors.
# A full run evaluates itself (user, 2026-12-06: "in the future can you start evals alls on the same job as the train
# sequentially then they dont need to requeue"): with EVALUATE=1 in the submitting shell (sbatch hands its environment
# to the job) the job runs the run's evaluations one after the other once the training has finished
# (eval/scripts/kesai/run_evals_in_job.sh: nuPlan reactive and non-reactive, self-play, longest6 v2 and AlpaSim, about
# 80 minutes on an 8-GPU node, then CARLA's Town13 validation, which takes as long as its slowest route, up to two
# hours; each reporting to wandb at its end), so they need no node of their own:
#   EVALUATE=1 sbatch --ntasks=8 --gres=gpu:8 --cpus-per-task=60 --mem=0 --time=<the training's + 5 h> --requeue \
#          --open-mode=append tools/cluster_train.sbatch train.data_dir=experiments/<name> run_name=<name> ...
# --mem=0: the evaluations ask for all of a node's memory (AlpaSim alone for 400 GB). One node, and the run directory
# must be named. "Finished" is the trainer's mark training_finished.txt in the run directory (TRAINING_FINISHED_FILE_NAME,
# src/ppo/trainer.hpp), not the exit code: a run stopped early (preemption, train.stop_after_epochs) exits 0 as well,
# has no mark and is not evaluated. A job requeued while it evaluates starts the finished run again (the trainer ends
# at once and writes the mark again) and then every evaluation again. Exit code: the training's when it failed, else
# 0 when every evaluation succeeded and 1 when one failed (their results are in <run>/eval all the same).
# With `wandb=true wandb_project=self_play_cpp wandb_group=<group> tag=<tag>` among the settings the run is uploaded
# to wandb while it trains (src/wandb/README.md); a requeued job continues the same wandb run. Give every full run
# these settings: wandb work is never a Slurm job of its own (user, 2026-11-23), so there is no uploader job for a
# training that runs without them (the run's evaluation jobs would upload it at their end, eval/README.md).
# A long run must keep its binary although this script builds in the checkout it is submitted from: the first
# start copies the programs into the run directory and a requeued job takes them from there (see below). So
# several runs can be submitted from the one checkout, and the checkout can be updated while they train.
# The settings above train the defaults, which since 2026-12-01 are the best configuration (AGENTS.md section 4.3:
# the second network design with bf16 heads and one shared backbone, native FP8, Muon). The reference's design is
# the same command with
#          policy.backbone_activation=gelu extensions.encoder_norm=layer_norm policy.fp32_heads=true train.tf32=false
#          extensions.shared_network=false extensions.fp8_emulation=disabled extensions.fp8_kernels=emulated
# (a checkout from before 2026-12-01 trains the reference's design with AdamW by default: check the defaults with
# build/release/src/app/spc_train --print-config).
# The build is brought up to date first (on the first node; the folder is shared). With more than one rank the
# trainer is started through `srun --mpi=pmix --cpu-bind=none`: every rank sees all GPUs of its node and binds
# itself to the CPUs of its GPU's NUMA node, as the reference does under torchrun. Exit code 75 (MPI start-up
# hang, see src/comm/README.md) is retried twice.
#SBATCH --job-name spcpp_train
#SBATCH --partition dev
#SBATCH --nodes 1
#SBATCH --output experiments/logs/train_%j.log
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
export PATH="$PWD/toolchain/cmake-4.5.1/bin:$PATH"
# maps/ of this checkout for relative map paths (also for a run's copied programs)
export SPC_RESOURCE_ROOT="${SPC_RESOURCE_ROOT:-$PWD}"
# Where a run with wandb=true is uploaded to (server, team, key file). The trainer starts spc_wandb for it, which
# is built below together with the trainer; a run without wandb=true ignores all of it.
source tools/wandb_env.sh

# NCCL on this cluster, as the reference sets it (PufferDrive/scripts/kesai/cluster_env.sh): bootstrap over the
# cluster network (the nodes also carry a BMC USB NIC), RDMA (RoCE v2) on the GPU-network card mlx5_0 with GID
# index 3, direct GPU-to-GPU copies inside a node, and NCCL's tree pattern when the job spans nodes.
cluster_interface=$(ip -o -4 addr show to 192.168.20.0/24 2>/dev/null | head -n 1 | cut -d' ' -f2)
[ -n "$cluster_interface" ] && export NCCL_SOCKET_IFNAME="$cluster_interface"
export NCCL_IB_HCA="${NCCL_IB_HCA:-mlx5_0}" NCCL_IB_GID_INDEX="${NCCL_IB_GID_INDEX:-3}"
export NCCL_P2P_LEVEL="${NCCL_P2P_LEVEL:-SYS}"
[ "${SLURM_JOB_NUM_NODES:-1}" -gt 1 ] && export NCCL_ALGO="${NCCL_ALGO:-Tree}"

echo "== node(s) ${SLURM_JOB_NODELIST}: ${SLURM_NTASKS} rank(s), ${SLURM_CPUS_PER_TASK:-?} CPUs per rank, GPUs on $(hostname): ${CUDA_VISIBLE_DEVICES:-all}"
# A run keeps the programs it started with. The cluster has one checkout, a git clone that is updated while runs
# train, and a requeued job must not continue with another trainer: the first start builds and copies spc_train and
# spc_wandb (which the trainer starts from its own folder) into <run directory>/programs, and every later start of
# that run directory takes those copies without building. Remove the folder to restart with the checkout's programs.
run_dir=""
for word in "$@"; do
    case "$word" in train.data_dir=*) run_dir="${word#train.data_dir=}" ;; esac
done
# the evaluations' conditions, before anything is built or trained
evaluate="${EVALUATE:-0}"
case "$evaluate" in 0|1) ;; *) echo "== EVALUATE=$evaluate: 1 evaluates the finished run in this job, 0 does not"; exit 1 ;; esac
if [ "$evaluate" = 1 ]; then
    [ -n "$run_dir" ] || { echo "== EVALUATE=1 needs the run directory as train.data_dir=<directory>"; exit 1; }
    [ "${SLURM_JOB_NUM_NODES:-1}" -eq 1 ] || { echo "== EVALUATE=1: the evaluations run on one node; this job has ${SLURM_JOB_NUM_NODES}"; exit 1; }
fi
programs=build/release/src/app
if [ -n "$run_dir" ] && [ -x "$run_dir/programs/spc_train" ] && [ -x "$run_dir/programs/spc_wandb" ]; then
    programs="$run_dir/programs"
    echo "== the run's own programs: $programs ($(head -n 1 "$programs/built_from.txt" 2>/dev/null)), no build"
else
    # configures when there is no build yet, afresh when CMakePresets.json changed (tools/configure_release.sh)
    tools/with_build_lock.sh tools/configure_release.sh "experiments/logs/train_${SLURM_JOB_ID}_configure.log" || exit 1
    tools/with_build_lock.sh cmake --build --preset release -j "${SLURM_CPUS_PER_TASK:-16}" --target spc_train spc_wandb 2>&1 | tail -3 || exit 1
    if [ -n "$run_dir" ]; then
        mkdir -p "$run_dir/programs" || exit 1
        # under other names first: a job that is cancelled here leaves no half-written program behind
        for program in spc_wandb spc_train; do
            cp "build/release/src/app/$program" "$run_dir/programs/.$program.${SLURM_JOB_ID}" || exit 1
            mv "$run_dir/programs/.$program.${SLURM_JOB_ID}" "$run_dir/programs/$program" || exit 1
        done
        # the sources they were built from: the commit when this folder is a git clone itself (a copy of a tree that
        # lies inside the clone, for example under experiments/scratch, is not)
        if [ "$(git rev-parse --show-toplevel 2>/dev/null)" = "$(pwd -P)" ]; then
            built_from="commit $(git rev-parse HEAD), $(git status --porcelain | wc -l) changed or untracked file(s)"
        else
            built_from="no git clone: the tree in $(pwd -P)"
        fi
        echo "job ${SLURM_JOB_ID}, $(date +%Y-%m-%dT%H:%M:%S), ${built_from}" > "$run_dir/programs/built_from.txt"
        programs="$run_dir/programs"
        echo "== the run's own programs: $programs ($(head -n 1 "$programs/built_from.txt"))"
    fi
fi
# Log replay (extensions.log_replay) maps its scenario store into every rank, which fills the mapping when it
# starts. From CephFS that is a page fault per 4 KB page and the ranks' faults wait for each other: eight ranks took
# 190 s each for the 67 GB store of the nuPlan train split, from a copy in /dev/shm 2 s (jobs 13172 and 13174). So
# the job copies the store into its /dev/shm (Slurm gives every job a private one on each of its nodes and removes it
# with the job; tools/stage_log_replay_store.sh) and hands the trainer the copy in a last setting, which wins. The
# copy's pages count against the job's memory: --mem must hold the store on top of the ranks (AGENTS.md section 12).
# LOG_REPLAY_STAGE=no reads the store where it is. Tried on one node (job 13176); the copy on each of two nodes is not.
stage_settings=()
staged=""
if [ "${LOG_REPLAY_STAGE:-yes}" != no ]; then
    printed=$("$programs/spc_train" "$@" --print-config 2> /dev/null)  # after "$@": a leading word "train" stays first
    extension() {  # the value of extensions.<key> in the printed config, without quotes
        printf '%s\n' "$printed" | awk -v key="$1:" '/^extensions:/ {inside = 1; next} /^[^ ]/ {inside = 0}
            inside && $1 == key {sub(/^ *[a-z_]*: */, ""); gsub(/^"|"$/, ""); print}'
    }
    if [ "$(extension log_replay)" = true ]; then
        store_dir=$(extension log_replay_store_dir)
        case "$store_dir" in /*) ;; *) store_dir="$SPC_RESOURCE_ROOT/$store_dir" ;; esac
        staged=/dev/shm/spcpp_log_replay_store
        echo "== log replay: copying the store $store_dir into $staged on every node of the job"
        stage_start=$SECONDS
        if [ "${SLURM_JOB_NUM_NODES:-1}" -gt 1 ]; then
            srun --overlap --ntasks-per-node=1 -N "$SLURM_JOB_NUM_NODES" -n "$SLURM_JOB_NUM_NODES" \
                tools/stage_log_replay_store.sh "$store_dir" "$staged" || exit 1
        else
            tools/stage_log_replay_store.sh "$store_dir" "$staged" || exit 1
        fi
        echo "== log replay: copied in $((SECONDS - stage_start)) s; /dev/shm: $(df -h /dev/shm | tail -n 1)"
        stage_settings=("extensions.log_replay_store_dir=$staged")
    fi
fi
for attempt in 1 2 3; do
    if [ "${SLURM_NTASKS}" -gt 1 ]; then
        srun --mpi=pmix --cpu-bind=none -n "${SLURM_NTASKS}" "$programs/spc_train" "$@" "${stage_settings[@]}"
    else
        "$programs/spc_train" "$@" "${stage_settings[@]}"
    fi
    exit_code=$?
    [ "${exit_code}" -eq 75 ] || break
    echo "== attempt ${attempt}: MPI start-up timed out (exit code 75), retrying"
done
echo "== exit code ${exit_code}"
if [ "$evaluate" = 1 ] && [ "${exit_code}" -eq 0 ]; then
    if [ -f "$run_dir/training_finished.txt" ]; then
        echo "== $(date '+%F %T') the run has finished ($(head -n 1 "$run_dir/training_finished.txt")); its evaluations, one after the other"
        # the store's copy is the training's alone, and the evaluations want the memory
        [ -z "$staged" ] || rm -rf "$staged"
        RUN_DIR="$(cd "$run_dir" && pwd -P)" bash eval/scripts/kesai/run_evals_in_job.sh
        exit_code=$?
        echo "== $(date '+%F %T') evaluations: exit code ${exit_code}"
    else
        echo "== the run stopped before its last step (no $run_dir/training_finished.txt): no evaluations"
    fi
fi
exit "${exit_code}"
