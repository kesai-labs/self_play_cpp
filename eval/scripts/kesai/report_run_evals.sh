#!/bin/bash
# Reports the finished evaluations of one training run to the run's page on wandb: the headline number of each
# evaluation becomes final_eval/<name> there (opengigaflow/ocean/evaluation_utils/eval_wandb_report.py, the
# reference's report, with wandb's Python library of $VENV).
#   RUN_DIR=<absolute run directory> bash scripts/kesai/report_run_evals.sh
# Run it when the run's evaluations are through, on a node (a small job without a GPU: the repository's
# tools/cluster_wandb_report.sbatch, which uploads the run first and can wait behind the last evaluation). Not in the
# reference, whose evaluation jobs report by themselves (WANDB_REPORT=1). The jobs of this repository run with
# WANDB_REPORT=0 and are reported afterwards, for two reasons: a run of the C++ trainer may reach wandb only after
# its training (spc_wandb upload, src/wandb/README.md of the repository), and the report needs the API key, which
# should not sit in the environment of a whole evaluation job (CARLA, ray, nuPlan) for hours.
#
# What is reported: for each of nuPlan reactive, nuPlan non-reactive, longest6 v2, longest6 v1 and self-play the
# newest result folder in $RUN_DIR/eval that has its result file (a folder of a job that was cut off has none).
# The report itself refuses an evaluation that is not complete (too few scenarios or route runs) and a run that is
# still running on wandb. A reported result gets the file .reported_to_wandb next to it and is not reported again
# (FORCE=1 does; the summary value is then replaced and the run gets one more history line).
#
# Where the run is: WANDB_BASE_URL, WANDB_ENTITY and WANDB_PROJECT, by default this project's place (the same as
# tools/wandb_env.sh of the repository). WANDB_PROJECT also overrides the wandb_project of the run's config.yaml,
# which is only the default for a run that was trained without wandb=true.
# The key: WANDB_API_KEY, else the single line of WANDB_API_KEY_FILE (default: .wandb_key in the project folder).
# It is put into the environment of the report's Python process only, and never printed.
set -u
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P) || exit 1
cd "$SCRIPT_DIR/../.." || exit 1
# The checkout is the one this script lies in, whatever job calls it: job_env.sh would otherwise take the folder the
# surrounding Slurm job was submitted from (tools/cluster_wandb_report.sbatch is submitted from the repository's
# root, one folder up; job 6956 of 2026-11-22 ended with "is not the OpenGigaFlow checkout").
export PD=$PWD
: "${RUN_DIR:?RUN_DIR=<absolute run directory> bash scripts/kesai/report_run_evals.sh}"
source scripts/kesai/cluster_env.sh || exit 1
require_inside_project "$RUN_DIR" "RUN_DIR" || exit 1
[ -f "$RUN_DIR/config.yaml" ] || { echo "report_run_evals.sh: $RUN_DIR has no config.yaml: not a run directory" >&2; exit 1; }

export WANDB_BASE_URL=${WANDB_BASE_URL:-https://api.forge.coreweave.com}
export WANDB_ENTITY=${WANDB_ENTITY:-bern_jaeger-ke-sai}
export WANDB_PROJECT=${WANDB_PROJECT:-self_play_cpp}
KEY_FILE=${WANDB_API_KEY_FILE:-${PROJECT_ROOT:+$PROJECT_ROOT/.wandb_key}}
if [ -z "${WANDB_API_KEY:-}" ] && [ ! -f "${KEY_FILE:-/nonexistent}" ]; then
    echo "report_run_evals.sh: no wandb key: set WANDB_API_KEY or WANDB_API_KEY_FILE (looked for ${KEY_FILE:-no file})" >&2
    exit 1
fi
# what wandb's library keeps between calls goes into the job home, like every other cache of an evaluation job
export WANDB_DIR=$HOME/wandb WANDB_CACHE_DIR=$HOME/.cache/wandb WANDB_CONFIG_DIR=$HOME/.config/wandb WANDB_DATA_DIR=$HOME/.local/share/wandb
mkdir -p "$WANDB_DIR" || exit 1

VAL14_SCENARIO_COUNT=1118  # scripts/slurm/eval_nuplan.sh
LONGEST6_ROUTE_COUNT=36    # routes of longest6; a complete evaluation has one run per route, seed and repetition

# The result file of the newest folder that has one. $1: a pattern of result folders in $RUN_DIR/eval (their names
# end with the time they were made, so the last in sorting order is the newest); $2...: where the result file can
# be in such a folder. Prints nothing when no folder has one.
newest_result() {
    local folder file
    while IFS= read -r folder; do
        for file in "${@:2}"; do
            if [ -f "$folder/$file" ]; then
                echo "$folder/$file"
                return 0
            fi
        done
    done < <(compgen -G "$RUN_DIR/eval/$1" | sort -r)
    return 0
}

# Route runs of a complete longest6 evaluation, from the run_info.txt of its result folder ($1: the result file).
longest6_run_count() {
    local folder=$1 seeds repetitions
    while [ "$folder" != "/" ] && [ ! -f "$folder/run_info.txt" ]; do folder=$(dirname "$folder"); done
    seeds=$(sed -n 's/^seeds //p' "$folder/run_info.txt" 2>/dev/null | wc -w)
    repetitions=$(sed -n 's/^repetitions //p' "$folder/run_info.txt" 2>/dev/null)
    [ "$seeds" -gt 0 ] && [[ "$repetitions" =~ ^[0-9]+$ ]] || return 1
    echo $((LONGEST6_ROUTE_COUNT * seeds * repetitions))
}

failures=0
# $1 the evaluation's name for the report, $2 its result file ("" when there is none), $3 the size of the complete
# evaluation ("" for self-play, whose summary carries it)
report() {
    local type=$1 result=$2 count=$3 marker
    if [ -z "$result" ]; then
        echo "$type: no finished result in $RUN_DIR/eval"
        return 0
    fi
    marker=$(dirname "$result")/.reported_to_wandb
    if [ -f "$marker" ] && [ "${FORCE:-0}" != "1" ]; then
        echo "$type: already reported ($(cat "$marker")); FORCE=1 reports it again"
        return 0
    fi
    if (
        if [ -z "${WANDB_API_KEY:-}" ]; then WANDB_API_KEY=$(cat "$KEY_FILE") || exit 1; fi
        export WANDB_API_KEY
        env -u PYTHONPATH "$VENV/bin/python" opengigaflow/ocean/evaluation_utils/eval_wandb_report.py \
            "$type" "$result" --run-dir "$RUN_DIR" ${count:+--expected-episode-count "$count"}
    ); then
        echo "$WANDB_ENTITY/$WANDB_PROJECT, $(date '+%F %T')" > "$marker"
    else
        echo "$type: the report failed ($result)"
        failures=$((failures + 1))
    fi
}

echo "wandb: $WANDB_BASE_URL, $WANDB_ENTITY/$WANDB_PROJECT, run directory $RUN_DIR"
report nuplan_reactive "$(newest_result 'nuplan_val14_[0-9]*' overview.csv)" "$VAL14_SCENARIO_COUNT"
report nuplan_nonreactive "$(newest_result 'nuplan_val14_nonreactive_*' overview.csv)" "$VAL14_SCENARIO_COUNT"
for version in v2 v1; do
    result=$(newest_result "carla_longest6_${version}_*" results.csv aggregate/results.csv)
    count=""
    if [ -n "$result" ] && ! count=$(longest6_run_count "$result"); then
        echo "longest6_$version: $result has no usable run_info.txt (seeds, repetitions) next to it"
        failures=$((failures + 1))
        continue
    fi
    report "longest6_$version" "$result" "$count"
done
report selfplay "$(newest_result 'selfplay_*/*' evaluation_summary.json)" ""
[ "$failures" -eq 0 ] || { echo "report_run_evals.sh: $failures report(s) failed" >&2; exit 1; }
