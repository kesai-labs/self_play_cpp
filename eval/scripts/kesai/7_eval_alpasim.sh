#!/bin/bash
#SBATCH --job-name eval_alpasim
#SBATCH --ntasks 1
#SBATCH --nodes 1
#SBATCH --time 1-00:00
#SBATCH --gres gpu:8
#SBATCH --mem=400G                       # --gres, --mem and --cpus-per-task are overridable on the sbatch line
#SBATCH --cpus-per-task 96
#SBATCH --output experiments/logs/alpasim_%j.out
#SBATCH --error experiments/logs/alpasim_%j.err
#SBATCH --partition dev
# AlpaSim eval on our cluster: our values for scripts/slurm/eval_alpasim.sh, which documents the settings.
#   RUN_DIR=<run directory inside the project folder> sbatch -w <node> scripts/kesai/7_eval_alpasim.sh
# The topology follows the job's GPUs (8, 2 or 1), e.g.
#   sbatch --gres gpu:2 --mem 200G --cpus-per-task 48 scripts/kesai/7_eval_alpasim.sh
#   N_SCENES=2 sbatch --gres gpu:1 --mem 200G --cpus-per-task 48 scripts/kesai/7_eval_alpasim.sh   # smoke test
#   PROTOCOL=405 RUN_DIR=<run> sbatch ...   # the evaluation until 2026-12-14: 400 scenes, goals every 5 s of the log
# One-time setup, outside this repository (read here, never written): AlpaSim's checkout ALPASIM_ROOT with its synced
# .venv, the scenes' bins (BINS) and NuRec scenes as real files (USDZ_DIR), the base and renderer images in SQSH_DIR as
# <image basename with ':' and '-' replaced by '_'>.sqsh, the fuse tools in FUSE_DIR. Protocol 441's scenes are a copy
# in the project folder (experiments/alpasim_eval441, its SOURCE.txt: the bins of the released weights' evaluation and
# links to the scenes in $SHARED_DATA/nurec/sample_set, of which $SHARED_DATA/nurec/usdz holds only the 405):
#   enroot import -o $SQSH_DIR/nre_ga_26.04.sqsh docker://nvcr.io#nvidia/nre/nre-ga:26.04
#   python scripts/kesai/docker_archive_to_sqsh.py alpasim-base-<version>.tar.zst $SQSH_DIR/alpasim_base_<version>.sqsh
# Replaced against the reference (eval/README.md): the reference's script ran alpasim-training's host and teacher, which
# synced and ran git in the AlpaSim checkout and worked in alpasim-training; this one runs AlpaSim's own wizard and this
# repository's spc_alpasim, and needs no alpasim-training. RUN_DIR must be given and lie in the project folder.
source scripts/kesai/cluster_env.sh || exit 1

set -a  # every assignment up to "set +a" reaches scripts/slurm/eval_alpasim.sh
ALPASIM_ROOT=${ALPASIM_ROOT:-$EXTERNAL_HOME/alpasim}
# scripts/slurm/eval_alpasim.sh: 441, the AlpaSim challenge's scenes and goals (our evaluations since 2026-12-15, user: "Make
# it the default now") | 405 (our evaluations until then: section 1.2's column)
PROTOCOL=${PROTOCOL:-441}
if [ "$PROTOCOL" = 441 ]; then
    BINS=${BINS:-$PROJECT_ROOT/experiments/alpasim_eval441/bins}  # with stop marks (py123d f736f22), 2026-11-05
    USDZ_DIR=${USDZ_DIR:-$PROJECT_ROOT/experiments/alpasim_eval441/usdz}
    # links into $SHARED_DATA: every enroot container on this cluster mounts /cephfs (/etc/enroot/mounts.d/20-cluster.fstab)
    USDZ_LINKS=${USDZ_LINKS:-mounted}
else
    BINS=${BINS:-$SHARED_DATA/nurec/bins/eval405_130kmh_ndshoulders}  # shoulder lanes off-road (py123d 1_bernhard_dev)
    USDZ_DIR=${USDZ_DIR:-$SHARED_DATA/nurec/usdz}
fi
SQSH_DIR=${SQSH_DIR:-$SHARED_DATA/nurec/sqsh}
FUSE_DIR=${FUSE_DIR:-$EXTERNAL_HOME/.cache/alpasim-fuse-tools}  # squashfuse + fuse-overlayfs, downloaded once by a wizard
CONTAINER_RUNTIME=${CONTAINER_RUNTIME:-enroot}  # enroot | pyxis
STAGE_DIR=${STAGE_DIR-$([ "$CLUSTER" = kesai ] && echo /dev/shm)}
RUN_DIR=${RUN_DIR:?set RUN_DIR to the run directory}
# The corrected steering: off by default in the driver and the generic job, on in our evaluations of either protocol (user,
# 2026-12-08: "Off by default but on in our evals", "The alpasim score in our evals should include it"). The released weights'
# protocol-441 numbers are without it: CORRECT_COMMANDS=0 gives their evaluation (eval/README.md, "AlpaSim's two protocols").
CORRECT_COMMANDS=${CORRECT_COMMANDS:-1}
REPORT_TO_WANDB=${REPORT_TO_WANDB:-0}  # 1: this job reports its result at its end (eval_then_report.sh)
set +a
require_inside_project "$RUN_DIR" RUN_DIR || exit 1
# a run's AlpaSim number on wandb is protocol 441's with the corrected steering since 2026-12-15, 405's before
# (report_run_evals.sh takes no other folder than an alpasim_p441_corrected_<date>_<job>)
if { [ "$PROTOCOL" != 441 ] || [ "$CORRECT_COMMANDS" != 1 ]; } && [ "$REPORT_TO_WANDB" = 1 ]; then
    echo "7_eval_alpasim.sh: PROTOCOL=$PROTOCOL CORRECT_COMMANDS=$CORRECT_COMMANDS is not what a run's AlpaSim number on wandb means; submit it with REPORT_TO_WANDB=0" >&2
    exit 1
fi

REPORT_KIND=alpasim exec bash scripts/kesai/eval_then_report.sh scripts/slurm/eval_alpasim.sh
