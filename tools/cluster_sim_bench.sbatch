#!/usr/bin/env bash
# Simulator-only measurements on a compute node: runs tests/env/env_throughput in several parallel instances, one
# per Slurm task, each bound to the cores of its task, and prints every instance's result and their sum. No GPU.
# For questions about what limits the simulator on a node (cores, hardware threads, memory): compare variants
# that differ in the number of instances, the workers per instance or the transport.
#
#   sbatch -w rtx-06 --ntasks=7 --cpus-per-task=68 --mem=100G --time=20 tools/cluster_sim_bench.sbatch \
#          "<instances> [NAME=VALUE ...] -- <env_throughput arguments>" ...
#
# Example variants:
#   "7 SPC_PIN_WORKERS=1 -- peak 128 10"                        every task: 128 pinned workers that never wait
#   "7 SPC_PIN_WORKERS=1 SPC_FLOAT32_TRANSPORT=1 -- peak 128 10" the same without the float16 pass
#   "1 SPC_PIN_WORKERS=1 -- peak 128 10"                        one instance alone on the node
#   "1 -- single 300"                                           one worker alone
# Submit it from a checkout of its own while a training runs from the project folder (it builds in the checkout),
# and not while a GPU job of this project runs on the same node: both would measure each other.
#SBATCH --job-name spcpp_simbench
#SBATCH --partition dev
#SBATCH --nodes 1
#SBATCH --output experiments/logs/simbench_%j.log
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
export PATH="$PWD/toolchain/cmake-4.5.1/bin:$PATH"
# maps/ of this checkout for relative map paths; the reference checkout only for the build (CMake's
# SPC_REFERENCE_ROOT: the reference's C tests of tests/sim)
export SPC_RESOURCE_ROOT="${SPC_RESOURCE_ROOT:-$PWD}"
REFERENCE_ROOT="${SPC_CLUSTER_REFERENCE_ROOT:-/cephfs/home/bjaeger/PufferDrive}"

echo "== node $(hostname): ${SLURM_NTASKS} task(s), ${SLURM_CPUS_PER_TASK:-?} CPUs per task"
# configures when there is no build yet, afresh when CMakePresets.json changed (tools/configure_release.sh)
tools/with_build_lock.sh tools/configure_release.sh "experiments/logs/simbench_${SLURM_JOB_ID}_configure.log" -DSPC_REFERENCE_ROOT="$REFERENCE_ROOT" || exit 1
tools/with_build_lock.sh cmake --build --preset release -j "${SLURM_CPUS_PER_TASK:-16}" --target env_throughput 2>&1 | tail -1 || exit 1

variant_index=0
for variant in "$@"; do
    variant_index=$((variant_index + 1))
    echo "== variant ${variant_index}: ${variant}"
    instances="${variant%% *}"
    rest="${variant#* }"
    environment="${rest%%--*}"
    arguments="${rest#*-- }"
    output="experiments/logs/simbench_${SLURM_JOB_ID}_${variant_index}.log"
    # shellcheck disable=SC2086  # the strings are split into words on purpose
    srun -n "$instances" -c "${SLURM_CPUS_PER_TASK:-1}" --cpu-bind=cores --label \
        env $environment build/release/tests/env/env_throughput $arguments > "$output" 2>&1
    echo "exit code $?"
    grep -E "agent steps/s|float32 ->|fatal|check failed" "$output" | sort -n | cut -c1-230
    python3 - "$output" <<'PYTHON'
import re, sys
rates = [float(match.group(1)) for line in open(sys.argv[1])
         for match in [re.search(r"([0-9.]+) agent steps/s", line)] if match]
if len(rates) > 1:
    print(f"   {len(rates)} instances: sum {sum(rates) / 1e6:.2f} M agent steps/s, mean {sum(rates) / len(rates) / 1e6:.3f} M")
PYTHON
done
echo "== done"
