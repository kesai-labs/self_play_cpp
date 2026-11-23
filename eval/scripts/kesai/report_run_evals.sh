#!/bin/bash
# Reports finished evaluations of one training run to the run's page on wandb: the headline number of each
# evaluation becomes final_eval/<name> there (opengigaflow/ocean/evaluation_utils/eval_wandb_report.py, the
# reference's report, with wandb's Python library of $VENV).
#   RUN_DIR=<absolute run directory> bash scripts/kesai/report_run_evals.sh [evaluation ...]
# evaluation: nuplan_reactive, nuplan_nonreactive, longest6_v2, longest6_v1, selfplay; none = all five.
#
# Who calls it: every evaluation job of a run, as its last step and for its own evaluation
# (scripts/kesai/eval_then_report.sh, with REPORT_TO_WANDB=1, which submit_run_evals.sh sets). wandb work is never
# a Slurm job of its own (user, 2026-11-23): a small extra job takes CPUs of a node and keeps whole-node jobs off
# it. To report what is left of a run by hand, call it without arguments at the end of, or as a step inside, a job
# of this project that runs anyway.
# Not in the reference, whose generic jobs report themselves (WANDB_REPORT=1) with the key in the job's environment
# from the start. Here they run with WANDB_REPORT=0 and this step comes after them, for two reasons: the key should
# not sit in the environment of a whole evaluation (CARLA, ray, nuPlan) for hours, and the run may have to be
# completed on wandb first.
#
# The run is brought up to date first, when it is a run of this repository's trainer (it has a metrics.jsonl) and
# a spc_wandb program is there: SPC_WANDB_BINARY, else build/release/src/app/spc_wandb of the checkout the run
# directory lies in (<checkout>/runs/<run>), else of this checkout's repository. `spc_wandb upload` sends the lines
# of metrics.jsonl the server lacks and marks the run as ended (src/wandb/README.md of the repository): a training
# with wandb=true has done both itself and nothing is sent, a training without it or one whose uploader died is
# completed here. When the upload fails nothing is reported. Without a program the run is expected to be on wandb.
#
# The evaluation jobs of a run end at different times on different nodes, so the whole step holds a lock in the
# run directory (.wandb_report.lock): two of them never upload or report at the same time.
#
# What is reported: for each named evaluation the newest result folder in $RUN_DIR/eval that has its result file
# (a folder of a job that was cut off has none). The report itself refuses an evaluation that is not complete (too
# few scenarios or route runs) and a run that is still running on wandb. A reported result gets the file
# .reported_to_wandb next to it and is not reported again (FORCE=1 does; the summary value is then replaced and the
# run gets one more history line).
#
# Where the run is: WANDB_BASE_URL, WANDB_ENTITY and WANDB_PROJECT, by default this project's place (the same as
# tools/wandb_env.sh of the repository). WANDB_PROJECT also overrides the wandb_project of the run's config.yaml,
# which is only the default for a run that was trained without wandb=true.
# The key: WANDB_API_KEY, else the single line of WANDB_API_KEY_FILE (default: .wandb_key in the project folder).
# The report's Python process gets it in its environment and spc_wandb reads the file itself; it is never printed.
set -u
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P) || exit 1
cd "$SCRIPT_DIR/../.." || exit 1
# The checkout is the one this script lies in, whatever job calls it: job_env.sh would otherwise take the folder the
# surrounding Slurm job was submitted from, which is another one when a job that was submitted from the repository's
# root, one folder up, calls this script by its path (job 6956 of 2026-11-22 ended with "is not the OpenGigaFlow
# checkout").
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

# The evaluations to report: the arguments, or all of them.
KINDS="nuplan_reactive nuplan_nonreactive longest6_v2 longest6_v1 selfplay"
if [ $# -gt 0 ]; then
    for kind in "$@"; do
        case " $KINDS " in
            *" $kind "*) ;;
            *) echo "report_run_evals.sh: unknown evaluation '$kind' (one of: $KINDS)" >&2; exit 2 ;;
        esac
    done
    KINDS="$*"
fi
wanted() { case " $KINDS " in *" $1 "*) return 0 ;; esac; return 1; }

echo "wandb: $WANDB_BASE_URL, $WANDB_ENTITY/$WANDB_PROJECT, run directory $RUN_DIR, evaluations: $KINDS"

# One upload or report of a run at a time: the run's evaluation jobs end on different nodes at their own times.
exec 8> "$RUN_DIR/.wandb_report.lock" || exit 1
flock 8 || exit 1

# The run on wandb must be complete and ended before a result is reported into it (header).
uploader=${SPC_WANDB_BINARY:-}
if [ -z "$uploader" ]; then
    for candidate in "$(dirname "$(dirname "$RUN_DIR")")/build/release/src/app/spc_wandb" "$(dirname "$PD")/build/release/src/app/spc_wandb"; do
        if [ -f "$candidate" ] && [ -x "$candidate" ]; then
            uploader=$candidate
            break
        fi
    done
fi
if [ ! -f "$RUN_DIR/metrics.jsonl" ]; then
    echo "wandb: $RUN_DIR has no metrics.jsonl (not a run of this repository's trainer): nothing to upload, the run is expected to be on wandb"
elif [ -z "$uploader" ]; then
    echo "wandb: no spc_wandb program (SPC_WANDB_BINARY, the run's checkout, this repository): the run is expected to be on wandb"
elif [ ! -f "$uploader" ] || [ ! -x "$uploader" ]; then
    echo "report_run_evals.sh: $uploader is not a program (SPC_WANDB_BINARY)" >&2
    exit 1
else
    echo "wandb: bringing the run up to date with $uploader"
    (
        # spc_wandb reads the key file itself; a key that is given in the environment stays there for it
        [ -n "${WANDB_API_KEY:-}" ] || export WANDB_API_KEY_FILE=$KEY_FILE
        "$uploader" upload "$RUN_DIR" --project "$WANDB_PROJECT"
    )
    upload_status=$?
    if [ "$upload_status" -ne 0 ]; then
        echo "report_run_evals.sh: the upload of $RUN_DIR failed (exit code $upload_status): nothing is reported" >&2
        exit "$upload_status"
    fi
fi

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

wanted nuplan_reactive && report nuplan_reactive "$(newest_result 'nuplan_val14_[0-9]*' overview.csv)" "$VAL14_SCENARIO_COUNT"
wanted nuplan_nonreactive && report nuplan_nonreactive "$(newest_result 'nuplan_val14_nonreactive_*' overview.csv)" "$VAL14_SCENARIO_COUNT"
for version in v2 v1; do
    wanted "longest6_$version" || continue
    result=$(newest_result "carla_longest6_${version}_*" results.csv aggregate/results.csv)
    count=""
    if [ -n "$result" ] && ! count=$(longest6_run_count "$result"); then
        echo "longest6_$version: $result has no usable run_info.txt (seeds, repetitions) next to it"
        failures=$((failures + 1))
        continue
    fi
    report "longest6_$version" "$result" "$count"
done
wanted selfplay && report selfplay "$(newest_result 'selfplay_*/*' evaluation_summary.json)" ""
[ "$failures" -eq 0 ] || { echo "report_run_evals.sh: $failures report(s) failed" >&2; exit 1; }
