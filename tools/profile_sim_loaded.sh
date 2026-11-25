#!/usr/bin/env bash
# Profiles the simulator with perf while the node is as loaded as in a training run: several instances of
# `env_throughput peak` run side by side on disjoint cores, and one of them is measured.
#
#   tools/profile_sim_loaded.sh <instances> <workers per instance> <seconds> [stat|record] [extra perf arguments...]
#
# Run it inside a Slurm job that holds the CPUs (tools/cluster_run.sbatch with --cpus-per-task=476 for a whole
# node). The job's CPUs are split into <instances> runs of whole cores in CPU order (hardware threads c and c+256
# are one core on the 2 x EPYC 9755 nodes), so an instance has neighbouring cores on one socket, as a rank has.
#   stat    (default) perf stat on the last instance; extra arguments go to perf stat (for example -e <events>)
#   record  perf record on the last instance, then the hottest symbols and source lines
# Environment: SPC_PIN_WORKERS=1 is set for every instance; SPC_FLOAT32_TRANSPORT, SPC_REFERENCE_OBSERVATIONS etc.
# are passed through.
# perf record normally copies every binary it saw into ~/.debug (its build-id cache): here it is told not to (-N),
# and the cache directory is moved to experiments/scratch/perf_buildid, so nothing is written outside the checkout.
set -euo pipefail
instances="$1"
workers="$2"
seconds="$3"
mode="${4:-stat}"
shift $(( $# < 4 ? $# : 4 ))
binary=build/release/tests/env/env_throughput
[ -x "$binary" ] || { echo "missing $binary: build the target env_throughput first" >&2; exit 2; }

# one comma-separated CPU list per instance
mapfile -t cpu_lists < <(python3 - "$instances" <<'PYTHON'
import os, sys
instances = int(sys.argv[1])
allowed = sorted(os.sched_getaffinity(0))
half = 256 if max(allowed) >= 256 else (max(allowed) + 1)
cores = sorted({cpu % half for cpu in allowed})  # core id = first hardware thread
per_instance = len(cores) // instances
for index in range(instances):
    mine = cores[index * per_instance:(index + 1) * per_instance]
    cpus = [cpu for core in mine for cpu in (core, core + half) if cpu in allowed]
    print(",".join(str(cpu) for cpu in sorted(cpus)))
PYTHON
)
echo "== ${instances} instances of ${workers} workers for ${seconds} s; CPUs of the measured instance: ${cpu_lists[$((instances - 1))]}"
export SPC_PIN_WORKERS=1
background=()
for index in $(seq 0 $((instances - 2))); do
    # the others run longer, so that the measured instance is never alone
    taskset -c "${cpu_lists[$index]}" "$binary" peak "$workers" "$((seconds + 25))" > "/dev/null" 2>&1 &
    background+=($!)
done
sleep 12  # the others have created their workers by now (map preload and reset)
measured_cpus="${cpu_lists[$((instances - 1))]}"
if [ "$mode" = "record" ]; then
    mkdir -p experiments/scratch || exit 1
    data="experiments/scratch/perf_loaded_${SLURM_JOB_ID:-local}.data"
    taskset -c "$measured_cpus" perf --buildid-dir "$PWD/experiments/scratch/perf_buildid" record -N -F 1499 -o "$data" "$@" -- "$binary" peak "$workers" "$seconds" 2>&1 | grep -E "simulator peak|Captured" || true
    echo "== hottest symbols"
    perf --buildid-dir "$PWD/experiments/scratch/perf_buildid" report -i "$data" --stdio --sort symbol --percent-limit 0.7 2>/dev/null | grep -v "^#" | grep -v "^$" | head -45
    echo "== hottest source lines"
    perf --buildid-dir "$PWD/experiments/scratch/perf_buildid" report -i "$data" --stdio --sort srcline --percent-limit 0.5 2>/dev/null | grep -v "^#" | grep -v "^$" | head -70
else
    taskset -c "$measured_cpus" perf stat -d -d "$@" -- "$binary" peak "$workers" "$seconds" 2>&1 | grep -v "^$" | tail -45
fi
for pid in "${background[@]}"; do wait "$pid" || true; done
