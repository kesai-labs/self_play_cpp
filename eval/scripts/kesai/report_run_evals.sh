#!/bin/bash
# Reports finished evaluations of one training run to the run's page on wandb: the headline number of each
# evaluation becomes final_eval/<name> there, with `spc_wandb report` of the repository (src/wandb/eval_report.hpp:
# the reference's report, opengigaflow/ocean/evaluation_utils/eval_wandb_report.py, in C++; no Python and no wandb
# library are needed).
#   RUN_DIR=<absolute run directory> bash scripts/kesai/report_run_evals.sh [evaluation ...]
# evaluation: nuplan_reactive, nuplan_nonreactive, longest6_v2, longest6_v1, town13_val, selfplay, alpasim; none =
# all seven.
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
# The program: SPC_WANDB_BINARY, else build/release/src/app/spc_wandb of the checkout the run directory lies in
# (<checkout>/experiments/<run>), else of this checkout's repository; a program built before `spc_wandb report` existed
# (2026-11-23: the checkouts of the runs trained until then) is passed over in that search, and is an error when
# SPC_WANDB_BINARY names it. Without a program nothing is reported (an error): nothing else can report.
#
# The run is brought up to date first, when it is a run of this repository's trainer (it has a metrics.jsonl):
# `spc_wandb upload` sends the lines of metrics.jsonl the server lacks and marks the run as ended (src/wandb/README.md
# of the repository): a training with wandb=true has done both itself and nothing is sent, a training without it or
# one whose uploader died is completed here. When the upload fails nothing is reported. A run without metrics.jsonl
# is expected to be on wandb.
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
# spc_wandb reads the key file itself (a key given in the environment stays there for it); it is never printed.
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
# spc_wandb reads the key file itself; a key that is given in the environment stays there for it
[ -n "${WANDB_API_KEY:-}" ] || export WANDB_API_KEY_FILE=$KEY_FILE

VAL14_SCENARIO_COUNT=1118  # scripts/slurm/eval_nuplan.sh
LONGEST6_ROUTE_COUNT=36    # routes of longest6; a complete evaluation has one run per route, seed and repetition
TOWN13_VAL_ROUTE_COUNT=20  # routes of Leaderboard 2.0's routes_validation.xml (Town13), counted the same way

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

# Route runs of a complete CARLA evaluation, from the run_info.txt of its result folder ($1: the result file, $2: the
# benchmark's routes).
carla_run_count() {
    local folder=$1 routes=$2 seeds repetitions
    while [ "$folder" != "/" ] && [ ! -f "$folder/run_info.txt" ]; do folder=$(dirname "$folder"); done
    seeds=$(sed -n 's/^seeds //p' "$folder/run_info.txt" 2>/dev/null | wc -w)
    repetitions=$(sed -n 's/^repetitions //p' "$folder/run_info.txt" 2>/dev/null)
    [ "$seeds" -gt 0 ] && [[ "$repetitions" =~ ^[0-9]+$ ]] || return 1
    echo $((routes * seeds * repetitions))
}

# The evaluations to report: the arguments, or all of them.
KINDS="nuplan_reactive nuplan_nonreactive longest6_v2 longest6_v1 town13_val selfplay alpasim"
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

# The program that uploads and reports (header). Whether a program can report: one built before `spc_wandb report`
# existed answers the command without arguments with "unknown command 'report'"; a newer one with its usage (both
# without a request to anywhere).
can_report() { ! "$1" report 2>&1 | grep -q "unknown command 'report'"; }
spc_wandb=${SPC_WANDB_BINARY:-}
if [ -n "$spc_wandb" ]; then
    if [ ! -f "$spc_wandb" ] || [ ! -x "$spc_wandb" ]; then
        echo "report_run_evals.sh: $spc_wandb is not a program (SPC_WANDB_BINARY)" >&2
        exit 1
    fi
    if ! can_report "$spc_wandb"; then
        echo "report_run_evals.sh: $spc_wandb has no report command (built before 2026-11-23): name a newer build (SPC_WANDB_BINARY)" >&2
        exit 1
    fi
else
    for candidate in "$(dirname "$(dirname "$RUN_DIR")")/build/release/src/app/spc_wandb" "$(dirname "$PD")/build/release/src/app/spc_wandb"; do
        [ -f "$candidate" ] && [ -x "$candidate" ] || continue
        if can_report "$candidate"; then
            spc_wandb=$candidate
            break
        fi
        echo "wandb: $candidate has no report command (built before 2026-11-23); looking further"
    done
    if [ -z "$spc_wandb" ]; then
        echo "report_run_evals.sh: no spc_wandb program that can report (SPC_WANDB_BINARY, build/release/src/app/spc_wandb of the run's checkout or of this repository): nothing can be reported" >&2
        exit 1
    fi
fi

echo "wandb: $WANDB_BASE_URL, $WANDB_ENTITY/$WANDB_PROJECT, run directory $RUN_DIR, evaluations: $KINDS, program $spc_wandb"

# One upload or report of a run at a time: the run's evaluation jobs end on different nodes at their own times.
exec 8> "$RUN_DIR/.wandb_report.lock" || exit 1
flock 8 || exit 1

# The run on wandb must be complete and ended before a result is reported into it (header).
if [ ! -f "$RUN_DIR/metrics.jsonl" ]; then
    echo "wandb: $RUN_DIR has no metrics.jsonl (not a run of this repository's trainer): nothing to upload, the run is expected to be on wandb"
else
    echo "wandb: bringing the run up to date with $spc_wandb"
    "$spc_wandb" upload "$RUN_DIR" --project "$WANDB_PROJECT"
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
    if "$spc_wandb" report "$type" "$result" --run-dir "$RUN_DIR" --project "$WANDB_PROJECT" \
        ${count:+--expected-episode-count "$count"}; then
        echo "$WANDB_ENTITY/$WANDB_PROJECT, $(date '+%F %T')" > "$marker"
    else
        echo "$type: the report failed ($result)"
        failures=$((failures + 1))
    fi
}

wanted nuplan_reactive && report nuplan_reactive "$(newest_result 'nuplan_val14_[0-9]*' overview.csv)" "$VAL14_SCENARIO_COUNT"
wanted nuplan_nonreactive && report nuplan_nonreactive "$(newest_result 'nuplan_val14_nonreactive_*' overview.csv)" "$VAL14_SCENARIO_COUNT"
# The CARLA evaluations: the newest result folder of each (carla_<kind>_*), with the benchmark's routes for the count
# of a complete evaluation.
for carla_kind in longest6_v2:$LONGEST6_ROUTE_COUNT longest6_v1:$LONGEST6_ROUTE_COUNT town13_val:$TOWN13_VAL_ROUTE_COUNT; do
    kind=${carla_kind%%:*}
    wanted "$kind" || continue
    result=$(newest_result "carla_${kind}_*" results.csv aggregate/results.csv)
    count=""
    if [ -n "$result" ] && ! count=$(carla_run_count "$result" "${carla_kind##*:}"); then
        echo "$kind: $result has no usable run_info.txt (seeds, repetitions) next to it"
        failures=$((failures + 1))
        continue
    fi
    report "$kind" "$result" "$count"
done
wanted selfplay && report selfplay "$(newest_result 'selfplay_*/*' evaluation_summary.json)" ""
# AlpaSim: the newest evaluation with the corrected steering and no other setting changed (alpasim_corrected_<date>_<job>;
# user, 2026-12-08: "The alpasim score in our evals should include it"; until then the one without it,
# alpasim_<date>_<job>), only a complete one (the reference reported neither a subset nor a run with failed scenes): its
# scene count from its run_info.txt
if wanted alpasim; then
    result=$(newest_result 'alpasim_corrected_2[0-9]*' results.txt)
    if [ -n "$result" ]; then
        info=$(dirname "$result")/run_info.txt
        count=$(awk '$1 == "n_scenes" && $2 != "0" {subset = 1} $1 == "scenes" {count = $2} END {if (!subset) print count}' "$info" 2>/dev/null)
        if [ -z "$count" ]; then
            echo "alpasim: $result is a subset of the scenes or has no usable run_info.txt: not reported"
        else
            report alpasim "$result" "$count"
        fi
    else
        report alpasim "" ""
    fi
fi
[ "$failures" -eq 0 ] || { echo "report_run_evals.sh: $failures report(s) failed" >&2; exit 1; }
