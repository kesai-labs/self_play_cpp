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
#
# Rules of this project on the cluster (CLAUDE.md): nodes rtx-01 and rtx-06 only, at most 7 GPUs in total.
# Exception approved by the user on 2026-11-20 (PLAN.md section 11): one full 8-GPU training run with the config of
# reference run k_scaled_0085 on an 8-GPU node, for example
#   sbatch -w rtx-02 --ntasks=8 --gres=gpu:8 --cpus-per-task=60 --mem=320G --time=3-00:00 --requeue \
#          --open-mode=append tools/cluster_train.sbatch \
#          train.seed=1000 train.data_dir=experiments/<name> run_name=<name> tb=true
# (the maps: the default env.map_dir, maps/carla_128_affine_aug of this checkout, maps/README.md)
# A requeued or restarted job resumes from experiments/<name>/trainer_state.safetensors.
# With `wandb=true wandb_project=self_play_cpp wandb_group=<group> tag=<tag>` among the settings the run is uploaded
# to wandb while it trains (src/wandb/README.md); a requeued job continues the same wandb run. Give every full run
# these settings: wandb work is never a Slurm job of its own (user, 2026-11-23), so there is no uploader job for a
# training that runs without them (the run's evaluation jobs would upload it at their end, eval/README.md).
# A long run must keep its binary although this script builds in the checkout it is submitted from: the first
# start copies the programs into the run directory and a requeued job takes them from there (see below). So
# several runs can be submitted from the one checkout, and the checkout can be updated while they train.
# The second network design (ablation run) is the same command with
#          policy.backbone_activation=relu extensions.encoder_norm=rms_norm
# and bf16 heads on top of it (third ablation run) with also
#          policy.fp32_heads=false train.tf32=true
# and one backbone for actor and critic on top of that (fourth ablation run, user 2026-11-22) with also
#          extensions.shared_network=true
# and the FP8 emulation of the backbone's matrix products on top of that (user 2026-11-23) with also
#          extensions.fp8_emulation=all        (extensions.fp8_gradient_format=e5m2 is the default)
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
# maps/ of this checkout for relative map paths (also for a run's copied programs); the reference checkout only for
# the build (CMake's SPC_REFERENCE_ROOT: the reference's C tests of tests/sim)
export SPC_RESOURCE_ROOT="${SPC_RESOURCE_ROOT:-$PWD}"
REFERENCE_ROOT="${SPC_CLUSTER_REFERENCE_ROOT:-/cephfs/home/bjaeger/PufferDrive}"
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
programs=build/release/src/app
if [ -n "$run_dir" ] && [ -x "$run_dir/programs/spc_train" ] && [ -x "$run_dir/programs/spc_wandb" ]; then
    programs="$run_dir/programs"
    echo "== the run's own programs: $programs ($(head -n 1 "$programs/built_from.txt" 2>/dev/null)), no build"
else
    # configures when there is no build yet, afresh when CMakePresets.json changed (tools/configure_release.sh)
    tools/with_build_lock.sh tools/configure_release.sh "experiments/logs/train_${SLURM_JOB_ID}_configure.log" -DSPC_REFERENCE_ROOT="$REFERENCE_ROOT" || exit 1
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
for attempt in 1 2 3; do
    if [ "${SLURM_NTASKS}" -gt 1 ]; then
        srun --mpi=pmix --cpu-bind=none -n "${SLURM_NTASKS}" "$programs/spc_train" "$@"
    else
        "$programs/spc_train" "$@"
    fi
    exit_code=$?
    [ "${exit_code}" -eq 75 ] || break
    echo "== attempt ${attempt}: MPI start-up timed out (exit code 75), retrying"
done
echo "== exit code ${exit_code}"
exit "${exit_code}"
