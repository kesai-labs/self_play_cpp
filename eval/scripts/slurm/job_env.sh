# Environment of the scripts/slurm jobs, sourced after the #SBATCH block by a job submitted from the checkout root:
#   source scripts/slurm/job_env.sh || exit 1
# Sets PD (this checkout) and SLURM_CPUS_PER_TASK (the node's CPUs: the jobs take whole nodes), raises the open-file limit
# and defines numa_pin_for_gpu, pick_port_base, claim_port_base and name_result_folder.
# Every Python step of a job names its interpreter itself (the conda environments of CARLA and nuPlan, AlpaSim's own
# .venv); the reference's VENV (its .venv, then on the cluster the reference checkout's) went on 2026-11-25.
PD=${PD:-${SLURM_SUBMIT_DIR:-$PWD}}
# The mark of this repository's eval/ folder: scripts/slurm/build_spc_program.sh, which no other checkout has (the
# reference's own scripts/slurm/job_env.sh sits next to setup.py). It was setup.py, then REFERENCE_COMMIT (both gone).
if [ ! -f "$PD/scripts/slurm/job_env.sh" ] || [ ! -f "$PD/scripts/slurm/build_spc_program.sh" ]; then
    echo "job_env.sh: $PD is not the repository's eval/ folder; submit from it or set PD" >&2
    return 1 2>/dev/null || exit 1
fi
export SLURM_CPUS_PER_TASK=${SLURM_CPUS_ON_NODE:-${SLURM_CPUS_PER_TASK:-$(nproc)}}
# the soft open-file limit up to the hard one (set for the reference's Python env workers, 4 pipe fds each)
ulimit -n "$(ulimit -Hn)" 2>/dev/null || echo "job_env.sh: could not raise the open-file limit (soft $(ulimit -Sn), hard $(ulimit -Hn))" >&2
export PD
# once per job: a site script and the job it starts both source this file
if [ "${JOB_ENV_PRINTED_FOR:-}" != "${SLURM_JOB_ID:-local}" ]; then
    echo "checkout: $PD  cpus per task: $SLURM_CPUS_PER_TASK"
    export JOB_ENV_PRINTED_FOR=${SLURM_JOB_ID:-local}
fi

# "taskset -c <cpus>" for the NUMA node of GPU index $1 (nvidia-smi order), empty when unknown; prefix per-GPU workers with it
numa_pin_for_gpu() {
    local bus node
    bus=$(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader -i "$1" 2>/dev/null | tr 'A-F' 'a-f')
    node=$(cat "/sys/bus/pci/devices/${bus:4}/numa_node" 2>/dev/null) || return 0
    [ "$node" -ge 0 ] 2>/dev/null && echo "taskset -c $(cat "/sys/devices/system/node/node${node}/cpulist")"
}

# first of the port bases $2... whose rpc (base+50w), streaming (rpc+1) and TM (rpc+6000) ports of $1 workers are all free
pick_port_base() {
    local worker_count=$1 listening base w port busy
    shift
    listening=" $(ss -ltun 2>/dev/null | awk 'NR > 1 {sub(/.*:/, "", $5); print $5}' | sort -u | tr '\n' ' ') "
    for base in "$@"; do
        busy=0
        for ((w = 0; w < worker_count; w++)); do
            for port in $((base + 50 * w)) $((base + 50 * w + 1)) $((base + 6000 + 50 * w)); do
                [[ "$listening" == *" $port "* ]] && { busy=$port; break 2; }
            done
        done
        [ "$busy" = 0 ] && { echo "$base"; return 0; }
        echo "port base $base: port $busy is in use, trying the next range" >&2
    done
    return 1
}

# Claims a port range for a CARLA job that may share its node with another one (longest6 v2 asks for part of a node
# since 2026-12-09), also when both start in the same second, before either's servers listen:
#   claim_port_base <workers> <base>...   sets PORT_BASE to the first base that is free; returns 1 when none is
# A node's ranges are slots of 32 workers (rpc and streaming ports base..base+1599, traffic manager base+6000..
# base+7599): 12000, 14000, 22000 and 24000 interleave without touching. A job of up to 32 workers takes the slot of
# its base, a larger one also the slot 2000 above (64 workers from 12000 or 22000 reach into it). A slot is taken with
# a flock on $PORT_LOCK_DIR/spc_carla_ports_<node>_<base>.lock, which the calling shell and what it starts hold until
# they have ended; the empty lock files stay. PORT_LOCK_DIR must be a folder that every job of the node sees: the
# default /dev/shm is one only where jobs share it. On kesai Slurm gives every job a /dev/shm and /tmp of its own
# (two jobs that started together both took 12000: jobs 14747 and 14748), so cluster_env.sh names a folder of the
# project there. A base whose ports something listens on is passed over, as by pick_port_base. Not in the reference.
PORT_LOCK_DIR=${PORT_LOCK_DIR:-/dev/shm}
claim_port_base() {
    local workers=$1 base slot fd file held tried=" " node
    shift
    node=$(hostname -s)
    mkdir -p "$PORT_LOCK_DIR" 2>/dev/null
    for base in "$@"; do
        [[ "$tried" == *" $base "* ]] && continue
        tried+="$base "
        local slots=("$base") fds=()
        [ "$workers" -gt 32 ] && slots+=("$((base + 2000))")
        held=1
        for slot in "${slots[@]}"; do
            file=$PORT_LOCK_DIR/spc_carla_ports_${node}_$slot.lock
            { exec {fd}>> "$file"; } 2>/dev/null \
                || { echo "claim_port_base: cannot open $file (PORT_LOCK_DIR: a folder that every CARLA job of the node sees and can write to)" >&2; return 1; }
            fds+=("$fd")
            flock -n "$fd" || { held=0; break; }
        done
        if [ "$held" = 1 ]; then
            pick_port_base "$workers" "$base" > /dev/null && { PORT_BASE=$base; return 0; }
        else
            echo "port base $base: another CARLA job of this node holds it, trying the next range" >&2
        fi
        for fd in "${fds[@]}"; do exec {fd}>&-; done
    done
    return 1
}

# Tells the script that started this job which folder the job's results go to: writes the folder's path into the file
# that RESULT_FOLDER_FILE names (scripts/kesai/eval_then_report.sh, which reports that folder to wandb); does nothing
# without one. Every generic job calls it. Not in the reference, whose jobs report their own folder themselves.
name_result_folder() {  # $1 the folder; it need not exist yet
    [ -z "${RESULT_FOLDER_FILE:-}" ] || realpath -m "$1" > "$RESULT_FOLDER_FILE"
}
