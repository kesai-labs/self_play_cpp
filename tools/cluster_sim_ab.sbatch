#!/usr/bin/env bash
# Simulator A/B on a cluster node inside one allocation: tests/env/env_throughput of two checkouts in turns on the
# same CPUs (one instance per Slurm task, bound to its task's cores, as tools/cluster_sim_bench.sbatch runs them).
# Both binaries then see the same cores and nearly the same neighbours, which separate jobs on a shared node do
# not: there the same binary varied by 5 % from job to job (PLAN.md, 2026-11-25 01:57), and a 3 % difference only
# showed in paired rounds. No GPU.
#
#   sbatch -w <node> --ntasks=<instances> --cpus-per-task=60 --mem=<20G per instance> --time=20 --no-requeue \
#          tools/cluster_sim_ab.sbatch <rounds> <base checkout> <new checkout>
#
# Both checkouts must hold a built build/release/tests/env/env_throughput (for example from
# tools/cluster_sim_bench.sbatch); nothing is built here. Each round runs the base, then the new binary, every
# instance with 128 pinned workers that never wait (peak 128 20) on the maps of rank 0 of 8, and prints the sum
# and the instances' rates. Not while a GPU job of this project runs on the same node.
#SBATCH --job-name spcpp_sim_ab
#SBATCH --partition low
#SBATCH --nodes 1
#SBATCH --output experiments/logs/sim_ab_%j.log
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
# maps/ of this checkout for relative map paths
export SPC_RESOURCE_ROOT="${SPC_RESOURCE_ROOT:-$PWD}"
if [ "$#" -ne 3 ]; then
    echo "usage: sbatch ... tools/cluster_sim_ab.sbatch <rounds> <base checkout> <new checkout>" >&2
    exit 2
fi
rounds="$1"; base="$2"; new="$3"
for checkout in "$base" "$new"; do
    [ -x "$checkout/build/release/tests/env/env_throughput" ] || { echo "no built env_throughput in $checkout" >&2; exit 2; }
done
echo "== node $(hostname): ${SLURM_NTASKS} task(s), ${SLURM_CPUS_PER_TASK:-?} CPUs per task; base ${base}, new ${new}"
for round in $(seq "$rounds"); do
    for name in base new; do
        checkout="$base"; [ "$name" = new ] && checkout="$new"
        output="experiments/logs/sim_ab_${SLURM_JOB_ID}_${round}_${name}.log"
        srun -n "$SLURM_NTASKS" -c "${SLURM_CPUS_PER_TASK:-1}" --cpu-bind=cores --label \
            env SPC_PIN_WORKERS=1 SPC_DEDICATED_MAPS=0/8 "$checkout/build/release/tests/env/env_throughput" peak 128 20 \
            > "$output" 2>&1
        python3 - "$output" "$round" "$name" <<'PYTHON'
import re, sys
rates = sorted(float(match.group(1)) for line in open(sys.argv[1])
               for match in [re.search(r"([0-9.]+) agent steps/s", line)] if match)
print(f"round {sys.argv[2]} {sys.argv[3]:4s}: sum {sum(rates) / 1e6:6.2f} M agent steps/s   instances "
      + " ".join(f"{rate / 1e6:.2f}" for rate in rates))
PYTHON
    done
done
echo "== done"
