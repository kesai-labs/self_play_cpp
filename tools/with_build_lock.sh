#!/usr/bin/env bash
# Runs a command while holding the checkout's build lock, build/.build_release.lock (the lock that
# eval/scripts/slurm/build_spc_program.sh takes, and the one builds on the dev PC use):
#
#   tools/with_build_lock.sh <command> [arguments...]
#
# The cluster has one checkout, a git clone in the project folder, and every job script configures and builds in its
# build/release before it starts. Jobs that start at the same time must not do that at once. Run from the checkout's
# root. The lock is released when this script ends.
set -u
mkdir -p build || exit 1
exec 9> build/.build_release.lock || exit 1
flock 9 || exit 1
"$@"
