#!/usr/bin/env bash
# Installs the toolchain (CMake, Ninja, CUDA 13.0.2, GCC 16.2, gRPC 1.84.4, the Python venv of the eval tests) into
# <project>/toolchain on the cluster; NCCL is the system's (tools/setup_toolchain.sh).
# CPU only, no GPU. Submit from the project folder on the login node:
#   sbatch -w rtx-06 tools/cluster_setup_toolchain.sbatch
# The GCC and gRPC builds run in the node's RAM-backed /tmp (the node has 1 TB of RAM) because CephFS is slow for the
# hundreds of thousands of small files of a compiler build; only the finished installs are written to CephFS.
# Partition low: dev is kept for 8-GPU runs (CLAUDE.md). A preempted job is requeued and redoes only the unfinished
# steps.
#SBATCH --job-name spcpp_toolchain
#SBATCH --partition low
#SBATCH --nodes 1
#SBATCH --ntasks 1
#SBATCH --cpus-per-task 64
#SBATCH --mem 96G
#SBATCH --time 90
#SBATCH --output experiments/logs/toolchain_%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export SPC_TOOLCHAIN_WORK_DIR="/tmp/spcpp_toolchain_$SLURM_JOB_ID"
export GCC_BUILD_JOBS="$SLURM_CPUS_PER_TASK"
export GRPC_BUILD_JOBS="$((SLURM_CPUS_PER_TASK / 2))"  # up to ~2 GB per gRPC compile job: stays within --mem
trap 'rm -rf -- "$SPC_TOOLCHAIN_WORK_DIR"' EXIT
tools/setup_toolchain.sh all
