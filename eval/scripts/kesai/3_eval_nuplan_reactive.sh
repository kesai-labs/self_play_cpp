#!/bin/bash
#SBATCH --job-name eval_nuplan
#SBATCH --ntasks 1
#SBATCH --nodes 1
#SBATCH --time 1-00:00
#SBATCH --gres gpu:8
#SBATCH --mem=0
#SBATCH --exclusive                      # whole node on either cluster, --mem=0 = all of its memory
#SBATCH --output experiments/logs/nuPlan_reactive_%j.out
#SBATCH --error experiments/logs/nuPlan_reactive_%j.err
#SBATCH --partition dev
# nuPlan Val14 eval on our cluster: our values for scripts/slurm/eval_nuplan.sh, which documents the settings.
#   RUN_DIR=<run directory inside the project folder> sbatch -w <node> scripts/kesai/3_eval_nuplan_reactive.sh
# 4_eval_nuplan_nonreactive.sh starts this script with CHALLENGES.
# Changed against the reference: RUN_DIR must be given, the paths of the nuPlan environment and checkouts are set
# here (the reference takes some of them from the login shell), and NUPLAN_EXP_ROOT lies in this checkout.
source scripts/kesai/cluster_env.sh || exit 1

# drop inherited entries of other OpenGigaFlow checkouts, whose opengigaflow Python would import instead
export PYTHONPATH=$(echo "${PYTHONPATH:-}" | tr ':' '\n' | grep -v "cosim_Puffer\|/PufferDrive" | paste -sd: -)

set -a  # every assignment up to "set +a" reaches scripts/slurm/eval_nuplan.sh
PY=$EXTERNAL_HOME/miniconda3/envs/carl_nuplan/bin/python  # never the submitting shell's PY, a common variable name
RUN_DIR=${RUN_DIR:?set RUN_DIR to the run directory}
CITY_BIN_DIR=${CITY_BIN_DIR:-$SHARED_DATA/nuplan/PufferDrive}
NUPLAN_DEVKIT_ROOT=${NUPLAN_DEVKIT_ROOT:-$EXTERNAL_HOME/nuplan-devkit}
CARL_DEVKIT_ROOT=${CARL_DEVKIT_ROOT:-$EXTERNAL_HOME/CaRL/nuPlan}
# shell env still exports the pre-rename nuPlan casing; pin the renamed paths here
NUPLAN_DATA_ROOT=$SHARED_DATA/nuplan
NUPLAN_MAPS_ROOT=$SHARED_DATA/nuplan/maps
NUPLAN_EXP_ROOT=$PD/experiments/nuplan_exp  # never the login shell's, which lies outside the project folder
# CPU-bound. 384 workers on a kesai node's 240 cores (480 threads for a job): 480 were no faster (Val14's
# simulations in 79 against 78 s, jobs 12992 and 12991) and take 250 against 207 GB beside the 89 GB of copies.
THREADS_PER_NODE=${THREADS_PER_NODE:-$([ "$CLUSTER" = kesai ] && echo 384 || echo 128)}
# What the simulations read is copied to the node first and read from there (the generic job's STAGE_DIR: 87 GB
# of databases for Val14, 2 GB for the rest): hundreds of workers that open files of the shared file system at
# once spend their time in the kernel, and the evaluation takes six times as long. On kesai the copies go into the
# job's memory (user, 2026-12-04: "if ram is faster and fits use the ram as default"): /dev/shm takes them in 3 to
# 5 s, and 89 GB of copies beside 207 GB for 384 workers are a third of a node's 959 GB. STAGE_DIR=/tmp, the node's
# 1 TB local SSD, takes 20 s to fill and no memory, with the same simulation time (jobs 13009 and 13007): for a job
# with less memory than that. STAGE_DIR= (set, empty) reads everything where it is.
STAGE_DIR=${STAGE_DIR-$([ "$CLUSTER" = kesai ] && echo /dev/shm)}
WANDB_REPORT=${WANDB_REPORT:-0}  # the generic job refuses a report of its own: REPORT_TO_WANDB=1 reports
REPORT_TO_WANDB=${REPORT_TO_WANDB:-0}  # 1: this job reports its result at its end (eval_then_report.sh)
[ "$CITY_BIN_DIR" != "$SHARED_DATA/nuplan/PufferDrive" ] && EVAL_TAG=_bins$(basename "$CITY_BIN_DIR")
set +a
require_inside_project "$RUN_DIR" RUN_DIR || exit 1
require_inside_project "$NUPLAN_EXP_ROOT" NUPLAN_EXP_ROOT || exit 1

# The planner caches every city bin's frame origin in a file next to the bin, nuplan__<map>.origin.json, and writes
# that file when it is missing or was computed for another bin (planner.py, _city_bin_origin). The shared data
# folder is writable for this user, and nothing outside the project folder may be written: the job therefore reads
# the bins and their origin files from a copy inside this checkout, brought up to date here from the given folder.
# The copy keeps each file's size and modification time (cp -p), which is what the planner tells a regenerated bin
# by, and a file is replaced by renaming, so a job that is reading the copy never sees half a file.
if [ -n "$PROJECT_ROOT" ] && ! require_inside_project "$CITY_BIN_DIR" CITY_BIN_DIR 2>/dev/null; then
    CITY_BIN_SOURCE=$CITY_BIN_DIR
    CITY_BIN_DIR=$PD/experiments/nuplan_city_bins/$(basename "$CITY_BIN_SOURCE")  # still exported (set -a above)
    require_inside_project "$CITY_BIN_DIR" "the copy of the city bins" || exit 1
    mkdir -p "$CITY_BIN_DIR" || exit 1
    same_file() { cmp -s "$1" "$2" && [ "$(stat -c '%s %Y' "$1")" = "$(stat -c '%s %Y' "$2")" ]; }
    replace_copy() { cp -p "$1" "$2.incoming" && mv -f "$2.incoming" "$2"; }  # $1 source file, $2 its copy
    (
        flock 9 || exit 1  # the two nuPlan evals of a run start together
        for source_bin in "$CITY_BIN_SOURCE"/nuplan__*.bin; do
            [ -f "$source_bin" ] || continue
            copied_bin=$CITY_BIN_DIR/$(basename "$source_bin")
            if ! same_file "$source_bin" "$copied_bin"; then
                rm -f "${copied_bin%.bin}.origin.json"  # the origin of the bin that this one replaces
                replace_copy "$source_bin" "$copied_bin" || exit 1
                echo "city bins: copied $source_bin"
            fi
            source_origin=${source_bin%.bin}.origin.json
            if [ -f "$source_origin" ] && ! same_file "$source_origin" "${copied_bin%.bin}.origin.json"; then
                replace_copy "$source_origin" "${copied_bin%.bin}.origin.json" || exit 1
            fi
        done
        for copied_bin in "$CITY_BIN_DIR"/nuplan__*.bin; do  # a bin the given folder no longer has is not used either
            [ -f "$copied_bin" ] || continue
            [ -f "$CITY_BIN_SOURCE/$(basename "$copied_bin")" ] || rm -f "$copied_bin" "${copied_bin%.bin}.origin.json"
        done
    ) 9> "$CITY_BIN_DIR.lock" || { echo "could not copy the city bins from $CITY_BIN_SOURCE to $CITY_BIN_DIR" >&2; exit 1; }
    ls "$CITY_BIN_DIR"/nuplan__*.bin > /dev/null 2>&1 || { echo "no city bins (nuplan__*.bin) in $CITY_BIN_SOURCE" >&2; exit 1; }
    echo "city bins: $CITY_BIN_DIR (a copy of $CITY_BIN_SOURCE)"
fi

# which of the two nuPlan evaluations this job is, for its report (the generic job's own rule for CHALLENGES)
case "${CHALLENGES:-}" in
    closed_loop_nonreactive_agents_opengigaflow) REPORT_KIND=nuplan_nonreactive ;;
    *) REPORT_KIND=nuplan_reactive ;;
esac
REPORT_KIND=$REPORT_KIND exec bash scripts/kesai/eval_then_report.sh scripts/slurm/eval_nuplan.sh
