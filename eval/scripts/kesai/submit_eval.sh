#!/bin/bash
# Submits one of this folder's evaluation jobs from the directory the jobs expect, wherever it is called from:
#   RUN_DIR=<absolute run directory> [settings] bash scripts/kesai/submit_eval.sh <site script> [sbatch options]
#   RUN_DIR=/.../experiments/my_run bash scripts/kesai/submit_eval.sh 2_eval_selfplay.sh -w rtx-02
# The jobs' log paths (#SBATCH --output experiments/logs/...) and the scripts they source are relative to the
# directory sbatch is called in. Called anywhere else, sbatch would put the logs under that directory. sbatch
# options given here come before the script and override its #SBATCH lines. SBATCH names another submit command
# (the tests use it, so that they can never submit a job). Not in the reference.
set -u
EVAL_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P) || exit 1
SITE_SCRIPT=${1:?usage: submit_eval.sh <site script, for example 2_eval_selfplay.sh> [sbatch options]}
shift
[ -f "$EVAL_ROOT/scripts/kesai/$SITE_SCRIPT" ] || { echo "submit_eval.sh: no scripts/kesai/$SITE_SCRIPT in $EVAL_ROOT" >&2; exit 1; }
case "${RUN_DIR:-}" in
    /*) [ -d "$RUN_DIR" ] || { echo "submit_eval.sh: RUN_DIR=$RUN_DIR is not a directory" >&2; exit 1; } ;;
    *) echo "submit_eval.sh: set RUN_DIR to the absolute path of the run directory" >&2; exit 1 ;;
esac
cd "$EVAL_ROOT" || exit 1
mkdir -p experiments/logs || exit 1
exec "${SBATCH:-sbatch}" "$@" "scripts/kesai/$SITE_SCRIPT"
