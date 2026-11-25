#!/usr/bin/env bash
# Builds the release preset on a cluster node, runs the test suite and the GPU benchmark. One GPU.
# Submit from the project folder on the login node:   sbatch -w rtx-06 tools/cluster_build_test.sbatch
# The reference checkout is only read (maps, the reference's C tests, its config YAML, git objects for the drift
# check).
#SBATCH --job-name spcpp_build_test
#SBATCH --partition dev
#SBATCH --nodes 1
#SBATCH --ntasks 1
#SBATCH --cpus-per-task 32
#SBATCH --mem 64G
#SBATCH --gres gpu:1
#SBATCH --time 45
#SBATCH --output experiments/logs/build_test_%j.log
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
export PATH="$PWD/toolchain/cmake-4.5.1/bin:$PATH"
REFERENCE_ROOT="${SPC_CLUSTER_REFERENCE_ROOT:-/cephfs/home/bjaeger/PufferDrive}"
echo "== node $(hostname), $(nproc) CPUs in this job"
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv
echo "== toolchain check"
tools/setup_toolchain.sh check || exit 1
echo "== configure and build"
tools/with_build_lock.sh cmake --preset release -DSPC_REFERENCE_ROOT="$REFERENCE_ROOT" || exit 1
# pipefail: a pipeline fails when one of its commands fails. A build or test failure ends the job with a
# non-zero exit code after the benchmarks, so that a job chained with --dependency=afterok does not start.
tools/with_build_lock.sh cmake --build --preset release -j "$SLURM_CPUS_PER_TASK" 2>&1 | tail -25 || { echo "== build failed"; exit 1; }
echo "== tests"
ctest --preset release -j 4 2>&1 | tail -40
test_status=$?
echo "== benchmark: update of a 65,536-row minibatch, inference of 32,768 rows"
build/release/src/app/spc_bench 65536 65536 32768 5
echo "== benchmark: update of a 393,216-row minibatch in 65,536-row chunks"
build/release/src/app/spc_bench 393216 65536 16384 3
echo "== done (tests: exit code ${test_status})"
exit "${test_status}"
