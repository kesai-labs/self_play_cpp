# Our clusters on top of scripts/slurm/job_env.sh, sourced after the #SBATCH block by a job submitted from the checkout root:
#   source scripts/kesai/cluster_env.sh || exit 1
# Sets CLUSTER (kesai | scaleway | local), HOME_BASE (other users' homes: $HOME_BASE/<user>) and SHARED_DATA (nuplan,
# nurec, ...), then everything job_env.sh sets (PD, SLURM_CPUS_PER_TASK, numa_pin_for_gpu, pick_port_base).
# Not in the reference (this repository's rules for its evaluation jobs, eval/README.md "On the cluster"):
#   EXTERNAL_HOME   the user's real home, from the user database (never from $HOME, which this file replaces, nor
#                   from the environment): it holds what the evaluations use and never change, the reference's
#                   environment (VENV), the conda environments, CARLA, carla_garage, CaRL, nuplan-devkit, alpasim.
#                   The site scripts take every such path from it.
#   SPC_REFERENCE_ROOT the reference's checkout $EXTERNAL_HOME/PufferDrive where it exists (unset elsewhere), with
#                   which scripts/slurm/build_spc_program.sh configures this repository's build.
#   PROJECT_ROOT    on kesai: the folder everything this project writes must stay in, $EXTERNAL_HOME/self_play_cpp
#                   (fixed here, never taken from the environment); require_inside_project <path> <what> fails for
#                   a path outside it. The site scripts call it for RUN_DIR and for every other place they are told
#                   to write to. On other machines there is no such rule: PROJECT_ROOT is empty unless set, and the
#                   check passes.
#   HOME            is replaced by a folder of this checkout (experiments/home) for the job, with the XDG folders in
#                   it, and Python writes no bytecode: see the end of this file.
if [ -d /cephfs/data ]; then
    CLUSTER=kesai
    HOME_BASE=/cephfs/home
    SHARED_DATA=/cephfs/data
    # the nodes also carry the BMC's USB NIC (169.254.x.x): pin NCCL and Gloo to the cluster network
    CLUSTER_IFACE=$(ip -o -4 addr show to 192.168.20.0/24 2>/dev/null | head -n 1 | cut -d' ' -f2)
    [ -n "$CLUSTER_IFACE" ] && export NCCL_SOCKET_IFNAME=$CLUSTER_IFACE GLOO_SOCKET_IFNAME=$CLUSTER_IFACE
    # multi-node NCCL: RDMA (RoCE v2) on the 400G GPU network since 18 Nov 2026. mlx5_0 is the GPU-network card of the
    # RTX nodes, GID index 3 its RoCE v2 entry with the IPv4 address (the cluster's login default, repeated here for
    # jobs that do not start from a login shell). NCCL_SOCKET_IFNAME above stays: NCCL uses it for its bootstrap.
    # NCCL_IB_DISABLE=1 in the environment of a job forces sockets.
    export NCCL_IB_HCA=${NCCL_IB_HCA:-mlx5_0} NCCL_IB_GID_INDEX=${NCCL_IB_GID_INDEX:-3}
    # direct GPU-to-GPU copies between all GPUs of a node (cluster default since 18 Nov 2026: 8-GPU all_reduce
    # 13.3 -> 21-22 GB/s), and NCCL's tree pattern for jobs on more than one node (256 MiB all_reduce with direct
    # copies: two nodes 11.4 -> 18.5 GB/s, six nodes 10.3 -> 13.0; inside one node the tree is slower, so only there)
    export NCCL_P2P_LEVEL=${NCCL_P2P_LEVEL:-SYS}
    [ "${SLURM_JOB_NUM_NODES:-1}" -gt 1 ] && export NCCL_ALGO=${NCCL_ALGO:-Tree}
elif [ -d /home/shared/data ]; then
    CLUSTER=scaleway
    HOME_BASE=/home
    SHARED_DATA=/home/shared/data
else
    CLUSTER=local
    HOME_BASE=/home
    SHARED_DATA=
fi
export CLUSTER HOME_BASE SHARED_DATA
# A job of this file's own kind has HOME replaced already (4_ starts 3_; a job submitted from a job), and the
# submitting shell could carry any EXTERNAL_HOME: the user database is the one source that is always right.
EXTERNAL_HOME=$(getent passwd "$(id -un)" | cut -d: -f6)
[ -n "$EXTERNAL_HOME" ] && [ -d "$EXTERNAL_HOME" ] \
    || { echo "cluster_env.sh: the user database names no home directory for $(id -un)" >&2; return 1 2>/dev/null || exit 1; }
export EXTERNAL_HOME VENV=${VENV:-$EXTERNAL_HOME/PufferDrive/.venv}
# CMake's SPC_REFERENCE_ROOT for the builds of scripts/slurm/build_spc_program.sh: the reference's checkout that VENV
# belongs to. CMake's own default, ../PufferDrive next to the repository, is the dev PC's layout and missing here (a
# fresh build folder failed to configure, job 10777). Only read; never taken from the submitting shell.
if [ -d "$EXTERNAL_HOME/PufferDrive" ]; then
    export SPC_REFERENCE_ROOT=$EXTERNAL_HOME/PufferDrive
else
    unset SPC_REFERENCE_ROOT
fi
source scripts/slurm/job_env.sh || return 1 2>/dev/null || exit 1
echo "cluster: $CLUSTER  shared data: ${SHARED_DATA:-none}"

# kesai is also recognised by the home's place: the rule must hold on a node that lost its /cephfs/data mount
case "$CLUSTER:$EXTERNAL_HOME/" in
    kesai:*|*:/cephfs/*) PROJECT_ROOT=$EXTERNAL_HOME/self_play_cpp ;;
    *) PROJECT_ROOT=${PROJECT_ROOT:-} ;;
esac
export PROJECT_ROOT
require_inside_project() {  # $1 a path, $2 what it is; always true where no PROJECT_ROOT is set
    [ -n "$PROJECT_ROOT" ] || return 0
    [ -n "$1" ] || { echo "cluster_env.sh: $2 is empty" >&2; return 1; }
    # realpath follows links, so a link that leads out of the project folder is outside it
    case "$(realpath -m "$1")/" in
        "$(realpath -m "$PROJECT_ROOT")"/*) return 0 ;;
    esac
    echo "cluster_env.sh: $2 $1 is outside the project folder $PROJECT_ROOT; nothing may be written there" >&2
    return 1
}
require_inside_project "$PD" "this checkout" || return 1 2>/dev/null || exit 1
# git looks for a repository in every folder above the one it is called for (the launchers record git -C "$PD"):
# never above the project's own folders, and never with a write to a repository's index as a side effect
export GIT_CEILING_DIRECTORIES=$EXTERNAL_HOME GIT_OPTIONAL_LOCKS=0

# Everything a job writes besides its results must stay in the project folder too, and what the evaluations use
# outside of it is only read. But the tools they start keep caches and settings under $HOME (CARLA: ~/carlaCache and
# ~/.config/Epic; the CARLA egg: ~/.cache/Python-Eggs; enroot: ~/.cache/enroot and ~/.local/share/enroot; torch,
# triton, matplotlib, the CUDA and OpenGL drivers: ~/.cache, ~/.triton, ~/.nv), and Python writes bytecode next to
# every source file it imports from the environments and checkouts of EXTERNAL_HOME. So the job gets a home of its
# own inside this checkout, shared by the jobs of the checkout, and writes no bytecode. Temporary files need no such
# care on kesai: Slurm gives every job a private /tmp and /dev/shm (its tmpfs namespace plugin, slurm.conf
# NamespaceType) and removes them with the job; ray's sessions and the compilers' temporary files go there.
JOB_HOME=$PD/experiments/home
require_inside_project "$JOB_HOME" "the job home" || return 1 2>/dev/null || exit 1  # experiments/ could be a link
mkdir -p "$JOB_HOME" || { echo "cluster_env.sh: cannot create $JOB_HOME" >&2; return 1 2>/dev/null || exit 1; }
export HOME=$JOB_HOME XDG_CACHE_HOME=$JOB_HOME/.cache XDG_CONFIG_HOME=$JOB_HOME/.config XDG_DATA_HOME=$JOB_HOME/.local/share
export PYTHONDONTWRITEBYTECODE=1
# One cache must not start empty. The clients of CARLA 0.9.15 keep the map files a server sends them in
# ~/carlaCache and write each file in place, so the workers of the first job with an empty job home would fill it
# side by side, and one of them could read a file another one is still writing. The job home therefore starts
# with the real home's cache, which the reference's own evaluations filled once and have only read since (read
# there, copied once per checkout; CARLA_CACHE_SOURCE names another one).
CARLA_CACHE_SOURCE=${CARLA_CACHE_SOURCE:-$EXTERNAL_HOME/carlaCache}
if [ ! -e "$JOB_HOME/carlaCache" ] && [ -d "$CARLA_CACHE_SOURCE" ]; then
    # a complete copy under another name first: a job that starts meanwhile must never see half a cache
    CARLA_CACHE_INCOMING=$JOB_HOME/carlaCache.incoming.$(hostname).$$  # two jobs on two nodes can have one PID
    cp -a "$CARLA_CACHE_SOURCE" "$CARLA_CACHE_INCOMING" && mv -T "$CARLA_CACHE_INCOMING" "$JOB_HOME/carlaCache" 2>/dev/null
    rm -rf "$CARLA_CACHE_INCOMING"  # still there when the copy failed or another job was first
    [ -d "$JOB_HOME/carlaCache" ] \
        || { echo "cluster_env.sh: could not copy $CARLA_CACHE_SOURCE into the job home" >&2; return 1 2>/dev/null || exit 1; }
    echo "job home: CARLA map cache copied from $CARLA_CACHE_SOURCE"
fi
echo "job home: $HOME  external home: $EXTERNAL_HOME  project folder: ${PROJECT_ROOT:-not set}"
