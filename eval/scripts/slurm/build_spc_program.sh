#!/bin/bash
# Not in the reference: builds one program of this repository (the release preset, build/release) or brings it up to
# date, under a lock, and prints its path on the last line of standard output. The evaluation jobs of a run start at
# once in the same checkout (scripts/kesai/submit_run_evals.sh), and two builds in one build folder would collide.
#   PROGRAM=$(bash scripts/slurm/build_spc_program.sh spc_cosim_server | tail -n 1) || exit 1
# Used by eval_longest6_v{1,2}.sh (spc_cosim_server, spc_cosim_pages), eval_nuplan.sh (spc_nuplan_server, the
# pages), eval_selfplay_cpp.sh (spc_eval) and eval_alpasim.sh (spc_alpasim, the pages); tested by
# tests/spc/test_build_spc_program.py with a stand-in cmake.
# The repository is the one this eval/ folder lies in; it needs its toolchain/ (tools/setup_toolchain.sh).
# Configures with SPC_REFERENCE_ROOT when it is set (scripts/kesai/cluster_env.sh: the reference's checkout in the real
# home). CMake's own default, ../PufferDrive next to the repository, is the dev PC's layout: on the cluster a build
# folder configured without it fails, since tests/sim compiles the reference's C tests from there (job 10777).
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
    # configures when there is no build yet, afresh when CMakePresets.json changed (a synced checkout); cmake's output
    # goes to build/configure_release.log, whose end the job's log shows when configuring failed
    tools/configure_release.sh build/configure_release.log \
        ${SPC_REFERENCE_ROOT:+"-DSPC_REFERENCE_ROOT=$SPC_REFERENCE_ROOT"} \
        || { tail -n 40 build/configure_release.log >&2; exit 1; }
    cmake --build --preset release -j "$JOBS" --target "$TARGET" | tail -3 >&2
    exit "${PIPESTATUS[0]}"
) 9> "$REPOSITORY/build/.build_release.lock" || { echo "building $TARGET failed" >&2; exit 1; }
PROGRAM=$(find "$REPOSITORY/build/release/src/app" -maxdepth 1 -name "$TARGET" -type f -perm -u+x | head -n 1)
[ -n "$PROGRAM" ] || { echo "no program $TARGET in $REPOSITORY/build/release/src/app" >&2; exit 1; }
echo "$PROGRAM"
