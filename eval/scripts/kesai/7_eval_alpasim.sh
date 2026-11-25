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
# One-time setup, outside this repository (read here, never written): AlpaSim's checkout ALPASIM_ROOT with its synced
# .venv, the scenes' bins (BINS) and NuRec scenes as real files (USDZ_DIR), the base and renderer images in SQSH_DIR as
# <image basename with ':' and '-' replaced by '_'>.sqsh, the fuse tools in FUSE_DIR:
#   enroot import -o $SQSH_DIR/nre_ga_26.04.sqsh docker://nvcr.io#nvidia/nre/nre-ga:26.04
#   python scripts/kesai/docker_archive_to_sqsh.py alpasim-base-<version>.tar.zst $SQSH_DIR/alpasim_base_<version>.sqsh
# Replaced against the reference (eval/README.md): the reference's script ran alpasim-training's host and teacher, which
# synced and ran git in the AlpaSim checkout and worked in alpasim-training; this one runs AlpaSim's own wizard and this
# repository's spc_alpasim, and needs no alpasim-training. RUN_DIR must be given and lie in the project folder.
source scripts/kesai/cluster_env.sh || exit 1

set -a  # every assignment up to "set +a" reaches scripts/slurm/eval_alpasim.sh
ALPASIM_ROOT=${ALPASIM_ROOT:-$EXTERNAL_HOME/alpasim}
BINS=${BINS:-$SHARED_DATA/nurec/bins/eval405_130kmh_ndshoulders}  # shoulder lanes off-road (py123d 1_bernhard_dev)
USDZ_DIR=${USDZ_DIR:-$SHARED_DATA/nurec/usdz}
SQSH_DIR=${SQSH_DIR:-$SHARED_DATA/nurec/sqsh}
FUSE_DIR=${FUSE_DIR:-$EXTERNAL_HOME/.cache/alpasim-fuse-tools}  # squashfuse + fuse-overlayfs, downloaded once by a wizard
CONTAINER_RUNTIME=${CONTAINER_RUNTIME:-enroot}  # enroot | pyxis
RUN_DIR=${RUN_DIR:?set RUN_DIR to the run directory}
REPORT_TO_WANDB=${REPORT_TO_WANDB:-0}  # 1: this job reports its result at its end (eval_then_report.sh)
set +a
require_inside_project "$RUN_DIR" RUN_DIR || exit 1

REPORT_KIND=alpasim exec bash scripts/kesai/eval_then_report.sh scripts/slurm/eval_alpasim.sh
