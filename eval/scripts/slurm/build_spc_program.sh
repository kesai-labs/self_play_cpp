#!/bin/bash
# Not in the reference: builds one program of this repository (the release preset, build/release) or brings it up to
# date, under a lock, and prints its path on the last line of standard output. The evaluation jobs of a run start at
# once in the same checkout (scripts/kesai/submit_run_evals.sh), and two builds in one build folder would collide.
#   PROGRAM=$(bash scripts/slurm/build_spc_program.sh spc_cosim_server | tail -n 1) || exit 1
# The repository is the one this eval/ folder lies in; it needs its toolchain/ (tools/setup_toolchain.sh).
set -u
TARGET=${1:?usage: build_spc_program.sh <cmake target>}
REPOSITORY=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd -P) || exit 1
[ -d "$REPOSITORY/toolchain" ] || { echo "no toolchain in $REPOSITORY (link the project's toolchain/ there)" >&2; exit 1; }
mkdir -p "$REPOSITORY/build" || exit 1
JOBS=${SLURM_CPUS_PER_TASK:-$(nproc)}
(
    flock 9 || exit 1
    cd "$REPOSITORY" || exit 1
    export PATH="$REPOSITORY/toolchain/cmake-4.5.1/bin:$PATH"
    echo "== $(date '+%F %T') building $TARGET in $REPOSITORY" >&2
    [ -f build/release/build.ninja ] || cmake --preset release > /dev/null || exit 1
    cmake --build --preset release -j "$JOBS" --target "$TARGET" | tail -3 >&2
    exit "${PIPESTATUS[0]}"
) 9> "$REPOSITORY/build/.build_release.lock" || { echo "building $TARGET failed" >&2; exit 1; }
PROGRAM=$(find "$REPOSITORY/build/release/src/app" -maxdepth 1 -name "$TARGET" -type f -perm -u+x | head -n 1)
[ -n "$PROGRAM" ] || { echo "no program $TARGET in $REPOSITORY/build/release/src/app" >&2; exit 1; }
echo "$PROGRAM"
