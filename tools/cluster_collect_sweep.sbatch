#!/usr/bin/env bash
# Runs spc_train several times in one job, each time with other overrides, and prints the rollout metrics of each
# run: for experiments on the data collection (env batch size, collectors, pinning). One rank per GPU.
#
#   sbatch -w rtx-06 --ntasks=7 --gres=gpu:7 --cpus-per-task=68 --mem=160G --time=40 \
#          tools/cluster_collect_sweep.sbatch "<overrides of every run>" "<overrides of run 1>" "<run 2>" ...
#
# A word of the form env:NAME=VALUE in a run's overrides sets that environment variable for the run instead of
# being passed to spc_train (for example env:GLIBC_TUNABLES=glibc.malloc.hugetlb=1). A word bin:PATH runs that
# spc_train binary instead of the one built here (for example an older build, to compare its model with this one's:
# the script prints the SHA-256 of every run's final model file and of its tensor data alone, and equal seeds must
# give equal tensor data; the file hash also covers the metadata, which gained the design keys on 2026-11-21).
#
# The runs go to experiments/sweep_<job>_<n> of the checkout this is submitted from, their output to
# experiments/logs/sweep_<job>_<n>.log. The script builds in that checkout, and a requeued training job rebuilds from
# the sources of the checkout it was submitted from: while a long training runs from a checkout, submit this from
# another copy of the tree (for example under experiments/scratch/, with links to the toolchain and to
# tests/golden_large), not from the training's.
#SBATCH --job-name spcpp_sweep
#SBATCH --partition dev
#SBATCH --nodes 1
#SBATCH --output experiments/logs/sweep_%j.log
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
export PATH="$PWD/toolchain/cmake-4.5.1/bin:$PATH"
# maps/ of this checkout for relative map paths; the reference checkout only for the build (CMake's
# SPC_REFERENCE_ROOT: the reference's C tests of tests/sim)
export SPC_RESOURCE_ROOT="${SPC_RESOURCE_ROOT:-$PWD}"
REFERENCE_ROOT="${SPC_CLUSTER_REFERENCE_ROOT:-/cephfs/home/bjaeger/PufferDrive}"
# NCCL on this cluster, as in tools/cluster_train.sbatch
cluster_interface=$(ip -o -4 addr show to 192.168.20.0/24 2>/dev/null | head -n 1 | cut -d' ' -f2)
[ -n "$cluster_interface" ] && export NCCL_SOCKET_IFNAME="$cluster_interface"
export NCCL_IB_HCA="${NCCL_IB_HCA:-mlx5_0}" NCCL_IB_GID_INDEX="${NCCL_IB_GID_INDEX:-3}"
export NCCL_P2P_LEVEL="${NCCL_P2P_LEVEL:-SYS}"

echo "== node $(hostname): ${SLURM_NTASKS} rank(s), ${SLURM_CPUS_PER_TASK:-?} CPUs per rank"
# configures when there is no build yet, afresh when CMakePresets.json changed (tools/configure_release.sh)
tools/with_build_lock.sh tools/configure_release.sh "experiments/logs/sweep_${SLURM_JOB_ID}_configure.log" -DSPC_REFERENCE_ROOT="$REFERENCE_ROOT" || exit 1
tools/with_build_lock.sh cmake --build --preset release -j "${SLURM_CPUS_PER_TASK:-16}" --target spc_train 2>&1 | tail -2 || exit 1

common_overrides="$1"
shift
run_index=0
for run_overrides in "$@"; do
    run_index=$((run_index + 1))
    run_name="sweep_${SLURM_JOB_ID}_${run_index}"
    echo "== run ${run_index}: ${run_overrides}"
    run_environment=()
    run_arguments=()
    run_binary=build/release/src/app/spc_train
    # shellcheck disable=SC2086  # the override strings are split into words on purpose
    for word in $run_overrides; do
        case "$word" in
            env:*) run_environment+=("${word#env:}") ;;
            bin:*) run_binary="${word#bin:}" ;;
            *) run_arguments+=("$word") ;;
        esac
    done
    # shellcheck disable=SC2086
    env "${run_environment[@]}" srun --mpi=pmix --cpu-bind=none -n "${SLURM_NTASKS}" "$run_binary" \
        $common_overrides "${run_arguments[@]}" train.data_dir="experiments/${run_name}" run_name="${run_name}" \
        > "experiments/logs/${run_name}.log" 2>&1
    echo "exit code $?"
    [ -f "experiments/${run_name}/final_model.safetensors" ] && echo "   final model sha256 $(sha256sum "experiments/${run_name}/final_model.safetensors" | cut -c1-16)"
    # the same without the file's header: what to compare across trainer versions (the metadata keys can change)
    [ -f "experiments/${run_name}/final_model.safetensors" ] && python3 - "experiments/${run_name}/final_model.safetensors" <<'PYTHON'
import hashlib, struct, sys
data = open(sys.argv[1], "rb").read()
header_bytes = struct.unpack("<Q", data[:8])[0]
print(f"   final model tensor data sha256 {hashlib.sha256(data[8 + header_bytes:]).hexdigest()[:16]}")
PYTHON
    grep -E "^rollout:|bound to" "experiments/logs/${run_name}.log" | head -2 | cut -c1-200
    grep -E "simulator peak" "experiments/logs/${run_name}.log" | sort | cut -c1-200
    # every rank's worker plan and its mean rollout time (the ranks' CPU slices differ, and an epoch waits for the slowest)
    grep -E "workers / threads per cache domain|a rollout took" "experiments/logs/${run_name}.log" | sort | cut -c1-200
    grep -E "fatal|check failed" "experiments/logs/${run_name}.log" | head -5
    # means over the epochs after the first (start-up) one
    python3 - "experiments/${run_name}/metrics.jsonl" <<'PYTHON'
import json, sys
try:
    rows = [json.loads(line) for line in open(sys.argv[1])][1:]
except OSError as error:
    raise SystemExit(f"no metrics: {error}")
if not rows:
    raise SystemExit("fewer than two epochs logged")
def mean(key):
    values = [row[key] for row in rows if key in row]
    return sum(values) / len(values) if values else float("nan")
print(f"   epochs {len(rows)}  SPS {mean('SPS') / 1e6:.2f} M  MFU {mean('MFU'):.1f} %  "
      f"rollout {mean('MFU_rollout'):.1f} %  train {mean('MFU_train'):.1f} %")
slowest_ranks = [int(row["profile/rollout_slowest_rank"]) for row in rows if "profile/rollout_slowest_rank" in row]
slowest_note = ""
if slowest_ranks:
    most = max(set(slowest_ranks), key=slowest_ranks.count)
    slowest_note = f", rank {most} in {slowest_ranks.count(most)} of {len(slowest_ranks)} epochs"
print(f"   rollout {mean('profile/rollout_seconds'):.3f} s (slowest rank {mean('profile/rollout_seconds_slowest_rank'):.3f} s{slowest_note})  "
      f"CPU {100 * mean('profile/rollout_cpu_utilization'):.1f} %  GPU busy {100 * mean('profile/rollout_gpu_busy_fraction'):.1f} %  "
      f"simulator wait {mean('profile/rollout_env_wait_seconds'):.3f} s  update {mean('profile/update_seconds'):.3f} s")
if any("profile/rollout_simulator_utilization" in row for row in rows):
    print(f"   rollouts at {100 * mean('profile/rollout_simulator_utilization'):.1f} % of the simulator peak (mean over ranks)")
PYTHON
done
echo "== done"
