#!/bin/bash
# Reports finished evaluations of one training run to the run's page on wandb: the headline number of each
# evaluation becomes final_eval/<name> there, with `spc_wandb report` of the repository (src/wandb/eval_report.hpp:
# the reference's report, opengigaflow/ocean/evaluation_utils/eval_wandb_report.py, in C++; no Python and no wandb
# library are needed).
#   RUN_DIR=<absolute run directory> bash scripts/kesai/report_run_evals.sh [evaluation[=<result folder>] ...]
# evaluation: nuplan_reactive, nuplan_nonreactive, longest6_v2, longest6_v1, town13_val, town13_1_0, selfplay, alpasim;
# none = all eight. <result folder>: the result to report, as a full path or by its name in $RUN_DIR/eval.
#
# Who calls it: every evaluation job of a run, as its last step and with the folder it has just written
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
# What is reported: the result folder the call names, or an error when that folder holds no finished result of the
# whole evaluation (check_result). For an evaluation without a folder: the newest finished result in $RUN_DIR/eval, as
# long as all of them were driven with the same settings, which the folders' names say (choose_result). With more than
# one set of settings the script cannot know which of them is the run's number: it lists them and reports none. Until
# 2026-12-14 every call took the folder whose name sorted last, which puts almost any ablation before the standard
# evaluation, whatever their dates: job 15025's result of k_0161_1000 never reached wandb, because the older folder of
# job 15024 has a tag (_brake7).
# The report itself refuses an evaluation that is not complete (too few scenarios or route runs) and a run that is
# still running on wandb. A reported result gets the file .reported_to_wandb next to it and is not reported again
# (FORCE=1 does; the summary value is then replaced and the run gets one more history line).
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

# The evaluations in the order they are reported, the names of their result folders in $RUN_DIR/eval, and where the result
# file can lie in one. A nuPlan or AlpaSim folder with a tag is an ablation and not the evaluation's result; of AlpaSim the
# result is protocol 441's (user, 2026-12-15: "Make it the default now") with the corrected steering (user, 2026-12-08: "The
# alpasim score in our evals should include it"). Until 2026-12-14 it was protocol 405's, alpasim_corrected_<date>_<job>,
# which is not reported any more: the two protocols' scores do not compare.
# The CARLA jobs also tag what a standard evaluation tells the policy of its car (_brake7_steer0.83_lateral7), so there
# the name alone does not tell an ablation.
EVALUATIONS="nuplan_reactive nuplan_nonreactive longest6_v2 longest6_v1 town13_val town13_1_0 selfplay alpasim"
declare -A FOLDER_NAMES=(
    [nuplan_reactive]='nuplan_val14_[0-9]*' [nuplan_nonreactive]='nuplan_val14_nonreactive_[0-9]*'
    [longest6_v2]='carla_longest6_v2_*' [longest6_v1]='carla_longest6_v1_*' [town13_val]='carla_town13_val_*'
    [town13_1_0]='carla_town13_1_0_*'
    [selfplay]="selfplay_$(basename "$RUN_DIR")/*" [alpasim]='alpasim_p441_corrected_2[0-9]*'
)
declare -A RESULT_FILES=(
    [nuplan_reactive]=overview.csv [nuplan_nonreactive]=overview.csv [longest6_v2]="results.csv aggregate/results.csv"
    [longest6_v1]="results.csv aggregate/results.csv" [town13_val]="results.csv aggregate/results.csv"
    [town13_1_0]="results.csv aggregate/results.csv"
    [selfplay]=evaluation_summary.json [alpasim]=results.txt
)
VAL14_SCENARIO_COUNT=1118  # scripts/slurm/eval_nuplan.sh
LONGEST6_RUN_COUNT=108     # 36 routes, once for each of the traffic-manager seeds 0, 1 and 2
TOWN13_RUN_COUNT=60        # the 20 routes of the leaderboards' routes_validation.xml (Town13), with the same seeds

# Whether the folder $2 holds a finished result of the whole evaluation $1. When it does, RESULT is its result file and
# COUNT the episodes of a complete evaluation, which the report checks (none for self-play, whose summary carries them).
# When it does not, PROBLEM says why and the status is 1; it is 2 for a result whose settings cannot be told.
check_result() {
    local evaluation=$1 folder=$2 file seeds repetitions info=$2/run_info.txt
    RESULT="" COUNT="" PROBLEM=""
    for file in ${RESULT_FILES[$evaluation]}; do
        [ -f "$folder/$file" ] && { RESULT=$folder/$file; break; }
    done
    [ -n "$RESULT" ] || { PROBLEM="has no finished result (${RESULT_FILES[$evaluation]})"; return 1; }
    case "$evaluation" in
        nuplan_*) COUNT=$VAL14_SCENARIO_COUNT ;;
        longest6_* | town13_*)
            seeds=$(sed -n 's/^seeds //p' "$info" 2>/dev/null)
            repetitions=$(sed -n 's/^repetitions //p' "$info" 2>/dev/null)
            if [ -z "$seeds" ] || [ -z "$repetitions" ]; then
                PROBLEM="has no usable run_info.txt (seeds, repetitions)"
                return 2
            fi
            # longest6 without its scenarios: v2's routes file is longest6_no_scenarios.xml, v1's scenario file no_scenarios.json
            if [ "$seeds" != "0 1 2" ] || [ "$repetitions" != 1 ] || grep -qE '^(routes|scenarios) .*no_scenarios' "$info"; then
                PROBLEM="is not the whole benchmark, with its scenarios and once for each of the seeds 0 1 2 (run_info.txt)"
                return 1
            fi
            [[ "$evaluation" = town13_* ]] && COUNT=$TOWN13_RUN_COUNT || COUNT=$LONGEST6_RUN_COUNT
            ;;
        alpasim)  # only a complete one: the reference reported neither a subset nor a run with failed scenes
            COUNT=$(awk '$1 == "n_scenes" && $2 != "0" {subset = 1} $1 == "scenes" {count = $2} END {if (!subset) print count}' "$info" 2>/dev/null)
            [ -n "$COUNT" ] || { PROBLEM="is a subset of the scenes or has no usable run_info.txt"; return 1; }
            ;;
    esac
    return 0
}

# The result to report of the evaluation $1 when the call names none, checked as check_result does: the newest finished one
# when the run has them with one set of settings. RESULT is empty when there is nothing to report; the reason is printed.
# The settings are the folder's name without the _<date>_<time>_<job> it ends with (self-play: the folder of the stamps).
choose_result() {
    local evaluation=$1 folder name settings listed marker reported=0
    local -A newest=()  # the settings -> their newest folder
    while IFS= read -r folder; do
        check_result "$evaluation" "$folder"
        case $? in
            1) [ -z "$RESULT" ] || echo "$evaluation: $RESULT $PROBLEM: not reported"; continue ;;
            2) echo "$evaluation: $RESULT $PROBLEM next to it"; failures=$((failures + 1)); continue ;;
        esac
        name=${folder#"$RUN_DIR/eval/"}
        [[ "$name" =~ ^(.*)_[0-9]{8}_[0-9]{6}_[^_/]+$ ]] && settings=${BASH_REMATCH[1]} || settings=${name%/*}
        newest[$settings]=$folder
    done < <(compgen -G "$RUN_DIR/eval/${FOLDER_NAMES[$evaluation]}" | LC_ALL=C sort)  # within one set by date
    RESULT=""
    case ${#newest[@]} in
        0) echo "$evaluation: no finished result in $RUN_DIR/eval" ;;
        1) check_result "$evaluation" "${newest[@]}" ;;
        *)
            listed=$(printf '%s\n' "${newest[@]}" | LC_ALL=C sort)
            echo "$evaluation: $RUN_DIR/eval has results with different settings; name the one to report, $evaluation=<folder>:"
            while IFS= read -r folder; do
                check_result "$evaluation" "$folder"
                marker=$(dirname "$RESULT")/.reported_to_wandb
                [ -f "$marker" ] && reported=1
                echo "    ${folder#"$RUN_DIR/eval/"}$([ -f "$marker" ] && echo "  already reported ($(cat "$marker"))")"
            done <<< "$listed"
            RESULT=""
            # one of them is on wandb: nothing has to be left, the others may be ablations
            [ "$reported" = 1 ] && [ "${FORCE:-0}" != 1 ] || failures=$((failures + 1))
            ;;
    esac
}

# The evaluations to report, the arguments or all of them, each with the folder that is named for it ("": none). A folder
# that cannot be reported ends the call here, before anything is uploaded.
declare -A NAMED_FOLDER=()
[ $# -gt 0 ] || set -- $EVALUATIONS
for argument in "$@"; do
    evaluation=${argument%%=*}
    case " $EVALUATIONS " in
        *" $evaluation "*) ;;
        *) echo "report_run_evals.sh: unknown evaluation '$evaluation' (one of: $EVALUATIONS)" >&2; exit 2 ;;
    esac
    [ -z "${NAMED_FOLDER[$evaluation]+set}" ] || { echo "report_run_evals.sh: $evaluation is named twice" >&2; exit 2; }
    NAMED_FOLDER[$evaluation]=""
    [ "$argument" != "$evaluation" ] || continue
    folder=${argument#*=}
    case "$folder" in /*) ;; *) folder=$RUN_DIR/eval/$folder ;; esac
    # its name in $RUN_DIR/eval, whatever path it was given by; of a folder outside, the whole path, which fits no pattern
    name=$(realpath -m "$folder")
    name=${name#"$(realpath -m "$RUN_DIR/eval")"/}
    case "$name" in
        ${FOLDER_NAMES[$evaluation]}) ;;  # unquoted: a pattern
        *)
            echo "report_run_evals.sh: $folder is not a result of $evaluation: those are named ${FOLDER_NAMES[$evaluation]} and lie in $RUN_DIR/eval" >&2
            exit 1
            ;;
    esac
    NAMED_FOLDER[$evaluation]=$RUN_DIR/eval/$name
    check_result "$evaluation" "$RUN_DIR/eval/$name" \
        || { echo "report_run_evals.sh: $RUN_DIR/eval/$name $PROBLEM: not reported" >&2; exit 1; }
done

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

echo "wandb: $WANDB_BASE_URL, $WANDB_ENTITY/$WANDB_PROJECT, run directory $RUN_DIR, evaluations: $*, program $spc_wandb"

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
report() {  # $1 the evaluation, $2 its result file, $3 the episodes of a complete evaluation ("" for self-play)
    local evaluation=$1 result=$2 count=$3 marker
    marker=$(dirname "$result")/.reported_to_wandb
    if [ -f "$marker" ] && [ "${FORCE:-0}" != "1" ]; then
        echo "$evaluation: already reported ($(cat "$marker")); FORCE=1 reports it again"
        return 0
    fi
    if "$spc_wandb" report "$evaluation" "$result" --run-dir "$RUN_DIR" --project "$WANDB_PROJECT" \
        ${count:+--expected-episode-count "$count"}; then
        echo "$WANDB_ENTITY/$WANDB_PROJECT, $(date '+%F %T')" > "$marker"
    else
        echo "$evaluation: the report failed ($result)"
        failures=$((failures + 1))
    fi
}

for evaluation in $EVALUATIONS; do
    [ -n "${NAMED_FOLDER[$evaluation]+set}" ] || continue
    if [ -n "${NAMED_FOLDER[$evaluation]}" ]; then
        check_result "$evaluation" "${NAMED_FOLDER[$evaluation]}"
    else
        choose_result "$evaluation"
    fi
    [ -z "$RESULT" ] || report "$evaluation" "$RESULT" "$COUNT"
done
[ "$failures" -eq 0 ] || { echo "report_run_evals.sh: $failures report(s) failed" >&2; exit 1; }
