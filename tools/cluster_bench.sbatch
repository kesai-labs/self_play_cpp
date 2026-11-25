#!/usr/bin/env bash
# Builds spc_bench on a cluster node and runs it once per quoted argument set. One GPU.
# Submit from the project folder on the login node, for example:
#
#   sbatch -w rtx-06 tools/cluster_bench.sbatch "393216 393216 32768 3" "393216 65536 32768 3"
#
# spc_bench arguments: [minibatch_rows] [chunk_rows] [inference_rows] [repeats] (src/app/README.md).
#
# To compare kernel variants that are selected by compile-time macros, put their flags into the environment
# variable SPC_BENCH_VARIANT_FLAGS, variants separated by ";":
#   SPC_BENCH_VARIANT_FLAGS="-DNAME=0;-DNAME=2 -DOTHER=1" sbatch --export=ALL -w rtx-06 tools/cluster_bench.sbatch ...
# One more tree per variant is then built (build/bench_variant_<n>, CUDA flags only) and every argument set runs
# on all trees, twice, alternating. SPC_BENCH_FILTER is an optional grep -E pattern for the lines to print.
#SBATCH --job-name spcpp_bench
#SBATCH --partition dev
#SBATCH --nodes 1
#SBATCH --ntasks 1
#SBATCH --cpus-per-task 32
#SBATCH --mem 64G
#SBATCH --gres gpu:1
#SBATCH --time 20
#SBATCH --output experiments/logs/bench_%j.log
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
export PATH="$PWD/toolchain/cmake-4.5.1/bin:$PATH"
echo "== node $(hostname)"
# maps/ of this checkout for relative map paths; the reference checkout only for the build (CMake's
# SPC_REFERENCE_ROOT: the reference's C tests of tests/sim)
export SPC_RESOURCE_ROOT="${SPC_RESOURCE_ROOT:-$PWD}"
REFERENCE_ROOT="${SPC_CLUSTER_REFERENCE_ROOT:-/cephfs/home/bjaeger/PufferDrive}"
# configures when there is no build yet, afresh when CMakePresets.json changed (tools/configure_release.sh)
tools/with_build_lock.sh tools/configure_release.sh "experiments/logs/bench_${SLURM_JOB_ID}_configure.log" -DSPC_REFERENCE_ROOT="$REFERENCE_ROOT" || exit 1
tools/with_build_lock.sh cmake --build --preset release -j "$SLURM_CPUS_PER_TASK" --target spc_bench 2>&1 | tail -3 || exit 1
trees=(build/release)
if [ -n "${SPC_BENCH_VARIANT_FLAGS:-}" ]; then
    IFS=';' read -r -a variant_flags <<< "${SPC_BENCH_VARIANT_FLAGS}"
    for variant_index in "${!variant_flags[@]}"; do
        tree="build/bench_variant_$((variant_index + 1))"
        echo "== variant tree ${tree} with CUDA flags: ${variant_flags[$variant_index]}"
        tools/with_build_lock.sh cmake --preset release -B "$tree" -DSPC_REFERENCE_ROOT="$REFERENCE_ROOT" \
            -DCMAKE_CUDA_FLAGS="${variant_flags[$variant_index]}" > "experiments/logs/bench_${SLURM_JOB_ID}_variant_$((variant_index + 1))_configure.log" 2>&1 || exit 1
        tools/with_build_lock.sh cmake --build "$tree" -j "$SLURM_CPUS_PER_TASK" --target spc_bench 2>&1 | tail -3 || exit 1
        trees+=("$tree")
    done
    trees+=("${trees[@]}")  # every tree twice, alternating
fi
for arguments in "$@"; do
    for tree in "${trees[@]}"; do
        echo "== ${tree}: spc_bench $arguments"
        # shellcheck disable=SC2086  # the argument set is split into words on purpose
        "$tree/src/app/spc_bench" $arguments | grep -E "${SPC_BENCH_FILTER:-.}"
    done
done
echo "== done"
