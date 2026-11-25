#!/usr/bin/env bash
# The uploader against the real wandb server and against wandb's own library: uploads one run folder into the
# scratch project three ways and compares what the server then holds (tools/wandb_oracle_check.py).
#
#   WANDB_BASE_URL=... WANDB_ENTITY=... WANDB_API_KEY_FILE=... bash tools/wandb_oracle_job.sh <run folder> [tag] [compare]
#
# With "compare" as the third argument the uploads of the first part are skipped: the three runs of an earlier call
# with that tag are read back and compared again. In both cases the last part then lets wandb's library attach to
# spc_wandb's run and add a line (that is how the evaluations report their results), and runs spc_wandb on the
# folder once more, which must find nothing to send.
#
#   oracle_<tag>_cpp      spc_wandb, the whole folder at once
#   oracle_<tag>_pieces   spc_wandb, a third of the file, then two thirds, then all of it (three uploads that each
#                         go on where the one before ended)
#   oracle_<tag>_py       wandb's Python library with the reference trainer's calls
#
# Run it from a checkout with a built spc_wandb, on a compute node, at the end of or as a step inside a job that runs
# anyway (`srun --jobid=<job> --overlap ...`): wandb work is never a Slurm job of its own (CLAUDE.md). Everything it and
# the library write stays under experiments/scratch/wandb_oracle of the checkout; the reference's venv is only read. The runs stay
# in the scratch project.
set -uo pipefail
RUN_DIR=${1:?usage: wandb_oracle_job.sh <run folder> [tag]}
TAG=${2:-$(date +%m%d%H%M%S)}
: "${WANDB_BASE_URL:?set WANDB_BASE_URL}" "${WANDB_ENTITY:?set WANDB_ENTITY}" "${WANDB_API_KEY_FILE:?set WANDB_API_KEY_FILE}"
PROJECT=${WANDB_SCRATCH_PROJECT:-self_play_cpp_scratch}
PYTHON=${SPC_REFERENCE_PYTHON:-/cephfs/home/bjaeger/PufferDrive/.venv/bin/python}
SPC_WANDB=build/release/src/app/spc_wandb
WORK=$PWD/experiments/scratch/wandb_oracle/$TAG
mkdir -p "$WORK/home" "$WORK/pieces" || exit 1
ADDRESS=$WANDB_ENTITY/$PROJECT/oracle_$TAG
COMPARE_ONLY=${3:-}

if [ "$COMPARE_ONLY" != "compare" ]; then
echo "== spc_wandb, all at once"
"$SPC_WANDB" upload "$RUN_DIR" --project "$PROJECT" --run-id "oracle_${TAG}_cpp" --group oracle --tag oracle --mark finished || exit 1

echo "== spc_wandb, in three pieces"
LINES=$(wc -l < "$RUN_DIR/metrics.jsonl")
cp "$RUN_DIR/config_full.yaml" "$WORK/pieces/" || exit 1
for PART in $((LINES / 3)) $((2 * LINES / 3)) "$LINES"; do
    head -n "$PART" "$RUN_DIR/metrics.jsonl" > "$WORK/pieces/metrics.jsonl"
    MARK=stopped
    [ "$PART" = "$LINES" ] && MARK=finished
    "$SPC_WANDB" upload "$WORK/pieces" --project "$PROJECT" --run-id "oracle_${TAG}_pieces" --group oracle --tag oracle --mark "$MARK" || exit 1
done
fi

echo "== wandb's library"
(
    # the key goes into the environment of these two processes only
    WANDB_API_KEY=$(cat "$WANDB_API_KEY_FILE") || exit 1
    export WANDB_API_KEY HOME=$WORK/home WANDB_DIR=$WORK WANDB_CACHE_DIR=$WORK/cache WANDB_CONFIG_DIR=$WORK/config \
        WANDB_DATA_DIR=$WORK/data PYTHONDONTWRITEBYTECODE=1
    if [ "$COMPARE_ONLY" != "compare" ]; then
        "$PYTHON" tools/wandb_oracle_check.py upload "$RUN_DIR" "${ADDRESS}_py" || exit 1
    fi
    echo "== compare: all at once against the library"
    "$PYTHON" tools/wandb_oracle_check.py compare "$RUN_DIR" "${ADDRESS}_cpp" "${ADDRESS}_py" || exit 1
    echo "== compare: in three pieces against the library"
    "$PYTHON" tools/wandb_oracle_check.py compare "$RUN_DIR" "${ADDRESS}_pieces" "${ADDRESS}_py" || exit 1
    echo "== the library attaches to the uploader's run, as the evaluations' report does"
    "$PYTHON" tools/wandb_oracle_check.py attach "${ADDRESS}_cpp" || exit 1
) || exit 1
echo "== spc_wandb again, after the library added a line: nothing of the folder may be sent"
"$SPC_WANDB" upload "$RUN_DIR" --project "$PROJECT" --run-id "oracle_${TAG}_cpp" --group oracle --tag oracle --mark finished || exit 1
echo "== the uploader and the library left the same run on the server, and each can go on after the other"
