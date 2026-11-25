#!/usr/bin/env bash
# Runs shell commands on a compute node, from the checkout it is submitted from: for profiling sessions with the
# node's tools (perf with hardware counters, Nsight Compute `ncu`, Nsight Systems `nsys`), where every session
# needs other commands. The first argument names the build targets to bring up to date first ("" for none); every
# further argument is one command line, run with `bash -c` in the checkout. Output: experiments/logs/run_<job>.log.
#
#   sbatch -w rtx-01 --ntasks=1 --cpus-per-task=68 --mem=64G --time=20 tools/cluster_run.sbatch \
#          "env_throughput" "perf stat -d -- build/release/tests/env/env_throughput single 600"
#   sbatch -w rtx-06 --ntasks=1 --cpus-per-task=16 --gres=gpu:1 --mem=64G --time=20 tools/cluster_run.sbatch \
#          "spc_bench" "ncu --kernel-name regex:slot_encoder -c 4 -o experiments/logs/ncu_\$SLURM_JOB_ID build/release/src/app/spc_bench 393216 393216 32768 1"
#
# perf: /usr/bin/perf, kernel.perf_event_paranoid is 2 on the compute nodes (counters of the user's own processes).
# Call `perf record` as `perf --buildid-dir "$PWD/experiments/scratch/perf_buildid" record -N ...`: without that it copies every
# binary it saw into ~/.debug, outside the project folder (job 6724 did, before this note).
# ncu, nsys: /usr/local/cuda-13.4/bin (added to PATH here). SPC_MAP_DIR and SPC_RESOURCE_ROOT are set for
# env_throughput. Keep to the project's cluster rules (CLAUDE.md): this script only saves typing.
#SBATCH --job-name spcpp_run
#SBATCH --partition dev
#SBATCH --nodes 1
#SBATCH --output experiments/logs/run_%j.log
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
export PATH="$PWD/toolchain/cmake-4.5.1/bin:/usr/local/cuda-13.4/bin:$PATH"
# maps/ of this checkout for relative map paths (also for a run's copied programs); the reference checkout only for
# the build (CMake's SPC_REFERENCE_ROOT: the reference's C tests of tests/sim)
export SPC_RESOURCE_ROOT="${SPC_RESOURCE_ROOT:-$PWD}"
REFERENCE_ROOT="${SPC_CLUSTER_REFERENCE_ROOT:-/cephfs/home/bjaeger/PufferDrive}"
export SPC_MAP_DIR="${SPC_MAP_DIR:-$PWD/maps/carla_128_affine_aug}"

echo "== node $(hostname): ${SLURM_CPUS_PER_TASK:-?} CPUs, GPUs ${CUDA_VISIBLE_DEVICES:-none}"
targets="$1"
shift
if [ -n "$targets" ]; then
    # configures when there is no build yet, afresh when CMakePresets.json changed (tools/configure_release.sh)
    tools/with_build_lock.sh tools/configure_release.sh "experiments/logs/run_${SLURM_JOB_ID}_configure.log" -DSPC_REFERENCE_ROOT="$REFERENCE_ROOT" || exit 1
    # shellcheck disable=SC2086  # the target list is split into words on purpose
    tools/with_build_lock.sh cmake --build --preset release -j "${SLURM_CPUS_PER_TASK:-16}" --target $targets 2>&1 | tail -2 || exit 1
fi
for command in "$@"; do
    echo "== $command"
    bash -c "$command"
    echo "== exit code $?"
done
echo "== done"
