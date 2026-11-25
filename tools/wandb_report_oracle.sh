#!/usr/bin/env bash
# `spc_wandb report` against the real wandb server and against the reference's Python report: two scratch runs with
# the same content, the same evaluation results reported into each, one by eval_wandb_report.py with wandb's library
# (what the evaluations used before), one by spc_wandb; both read back through wandb's public API and compared value
# by value (tools/wandb_oracle_check.py report-compare).
#
#   WANDB_BASE_URL=... WANDB_ENTITY=bern_jaeger-ke-sai WANDB_API_KEY_FILE=... bash tools/wandb_report_oracle.sh [tag]
#
# Run it from a checkout with a built spc_wandb (build/release/src/app/spc_wandb, or SPC_WANDB=<program>), on a
# compute node, at the end of or as a step inside a job that runs anyway (`srun --jobid=<job> --overlap ...`): wandb
# work is never a Slurm job of its own (CLAUDE.md). Everything it and the library write stays under
# experiments/scratch/wandb_report_oracle/<tag> of the checkout; the reference's venv is only read (no bytecode). The two runs,
# report_<tag>_py and report_<tag>_cpp, stay in the scratch project (self_play_cpp_scratch of the team; never
# emerge_); nothing is deleted on the server.
#
# The steps:
#   1. two run folders of this trainer's kind with the same five epochs, one per run id, and the same results in both
#      (eval/...: self-play, nuPlan reactive, AlpaSim with two values, self-play again from another folder: a report
#      that replaces a value)
#   2. spc_wandb upload of each, marked finished: two runs that differ only in their id
#   3. the four reports, in that order, into each run: eval_wandb_report.py into report_<tag>_py, spc_wandb report
#      into report_<tag>_cpp. Between two steps the check waits SETTLE_SECONDS (60): right after it took lines the
#      server shows a placeholder as a run's last line (_step 0), and the library would continue from that (spc_wandb
#      does not; src/wandb/eval_report.hpp), which is not what is compared here
#   4. report-compare: every line (steps, names, values), the summary, the state and the settings must be equal; the
#      reports' _runtime and _timestamp must lie where the library puts them
set -uo pipefail
TAG=${1:-$(date +%m%d%H%M%S)}
: "${WANDB_BASE_URL:?set WANDB_BASE_URL}" "${WANDB_ENTITY:?set WANDB_ENTITY}" "${WANDB_API_KEY_FILE:?set WANDB_API_KEY_FILE}"
PROJECT=${WANDB_SCRATCH_PROJECT:-self_play_cpp_scratch}
case "$WANDB_ENTITY" in emerge*) echo "wandb_report_oracle.sh: never the team $WANDB_ENTITY (the reference's runs)" >&2; exit 1 ;; esac
case "$PROJECT" in *_scratch) ;; *) echo "wandb_report_oracle.sh: $PROJECT is no scratch project (WANDB_SCRATCH_PROJECT)" >&2; exit 1 ;; esac
PYTHON=${SPC_REFERENCE_PYTHON:-/cephfs/home/bjaeger/PufferDrive/.venv/bin/python}
SPC_WANDB=${SPC_WANDB:-build/release/src/app/spc_wandb}
SETTLE_SECONDS=${SETTLE_SECONDS:-60}
REPORT_SCRIPT=$PWD/eval/opengigaflow/ocean/evaluation_utils/eval_wandb_report.py
[ -x "$SPC_WANDB" ] || { echo "wandb_report_oracle.sh: no spc_wandb at $SPC_WANDB" >&2; exit 1; }
[ -f "$REPORT_SCRIPT" ] || { echo "wandb_report_oracle.sh: run it from the repository's root ($REPORT_SCRIPT is missing)" >&2; exit 1; }
WORK=$PWD/experiments/scratch/wandb_report_oracle/$TAG
mkdir -p "$WORK/home" || exit 1
ADDRESS=$WANDB_ENTITY/$PROJECT/report_$TAG

# ---- 1. the run folders and their results
for side in py cpp; do
    DIR=$WORK/report_${TAG}_$side
    mkdir -p "$DIR" || exit 1
    printf 'run_name: report_%s_%s\nwandb: false\nwandb_project: opengigaflow\nwandb_group: oracle\ntag: oracle\ntrain:\n  total_timesteps: 500\n' \
        "$TAG" "$side" > "$DIR/config.yaml" || exit 1
    : > "$DIR/metrics.jsonl"
    for epoch in 1 2 3 4 5; do
        printf '{"step":%d,"wall_time":%d.25,"SPS":%d.5,"environment/score":0.%d,"profile/rollout_seconds":3.0,"profile/update_seconds":6.0}\n' \
            $((epoch * 100)) $((1763800000 + epoch * 10)) $((1000 + epoch)) "$epoch" >> "$DIR/metrics.jsonl"
    done
    mkdir -p "$DIR/eval/selfplay_oracle/20261124_000000" "$DIR/eval/selfplay_oracle/20261124_010000" \
        "$DIR/eval/nuplan_val14_oracle" "$DIR/eval/alpasim_oracle" || exit 1
    printf '{\n  "num_scenarios": 3,\n  "num_episodes": 3,\n  "metrics_mean": {\n    "avg_distance_per_infraction": 244218962.33697918,\n    "collision_rate": 2.7e-05\n  }\n}' \
        > "$DIR/eval/selfplay_oracle/20261124_000000/evaluation_summary.json"
    printf '{\n  "num_scenarios": 3,\n  "num_episodes": 3,\n  "metrics_mean": {\n    "avg_distance_per_infraction": 200820400.0\n  }\n}' \
        > "$DIR/eval/selfplay_oracle/20261124_010000/evaluation_summary.json"
    printf 'CLS,NAC,DAC\n0.9028013951163436,0.98,0.99\n' > "$DIR/eval/nuplan_val14_oracle/overview.csv"
    printf 'scenario,log_name,score\ntoken0,log,1.0\ntoken1,log,0.5\n' > "$DIR/eval/nuplan_val14_oracle/scenarios.csv"
    printf 'official_score 0.7832  scenes 4  failed 0\navg_dist_between_incidents             3.2251 km  (0.3101 incidents/km)\navg_dist_between_incidents_at_fault    6.4502 km  (0.1550 incidents/km)\n' \
        > "$DIR/eval/alpasim_oracle/results.txt"
done

# ---- 2. the two runs
for side in py cpp; do
    echo "== spc_wandb upload report_${TAG}_$side"
    "$SPC_WANDB" upload "$WORK/report_${TAG}_$side" --project "$PROJECT" --group oracle --tag oracle --mark finished || exit 1
done

# ---- 3. the reports: <evaluation> <result file in the run folder> <expected episode count or "">
REPORTS=(
    "selfplay eval/selfplay_oracle/20261124_000000/evaluation_summary.json"
    "nuplan_reactive eval/nuplan_val14_oracle/overview.csv 2"
    "alpasim eval/alpasim_oracle/results.txt 4"
    "selfplay eval/selfplay_oracle/20261124_010000/evaluation_summary.json"
)
for entry in "${REPORTS[@]}"; do
    read -r type result count <<< "$entry"
    echo "== waiting $SETTLE_SECONDS s for the server to settle"
    sleep "$SETTLE_SECONDS"
    echo "== $type: eval_wandb_report.py into report_${TAG}_py"
    (
        # the key goes into the environment of this process only, as the evaluations' Python report had it
        WANDB_API_KEY=$(cat "$WANDB_API_KEY_FILE") || exit 1
        export WANDB_API_KEY WANDB_PROJECT=$PROJECT HOME=$WORK/home WANDB_DIR=$WORK WANDB_CACHE_DIR=$WORK/cache \
            WANDB_CONFIG_DIR=$WORK/config WANDB_DATA_DIR=$WORK/data PYTHONDONTWRITEBYTECODE=1
        env -u PYTHONPATH "$PYTHON" "$REPORT_SCRIPT" "$type" "$WORK/report_${TAG}_py/$result" --run-dir "$WORK/report_${TAG}_py" \
            ${count:+--expected-episode-count "$count"}
    ) || exit 1
    echo "== $type: spc_wandb report into report_${TAG}_cpp"
    "$SPC_WANDB" report "$type" "$WORK/report_${TAG}_cpp/$result" --run-dir "$WORK/report_${TAG}_cpp" --project "$PROJECT" \
        ${count:+--expected-episode-count "$count"} || exit 1
done

# ---- 4. the comparison
(
    WANDB_API_KEY=$(cat "$WANDB_API_KEY_FILE") || exit 1
    export WANDB_API_KEY HOME=$WORK/home WANDB_DIR=$WORK WANDB_CACHE_DIR=$WORK/cache WANDB_CONFIG_DIR=$WORK/config \
        WANDB_DATA_DIR=$WORK/data PYTHONDONTWRITEBYTECODE=1
    echo "== compare: the Python report against spc_wandb report"
    "$PYTHON" tools/wandb_oracle_check.py report-compare "$WORK/report_${TAG}_cpp" "${#REPORTS[@]}" "${ADDRESS}_py" "${ADDRESS}_cpp"
) || exit 1
echo "== the Python report and spc_wandb report left the same history and summary on the server"
