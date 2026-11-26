#!/usr/bin/env bash
# Writes the golden files of tests/golden/ anew from this repository's own code, after a change that is meant to
# change what the code computes (a simulator value, a numerical path, a report's text):
#
#   tools/regenerate_goldens.sh [<ctest name regex>]
#
# 1. configures (tools/configure_release.sh) and builds build/release under the build lock (tools/with_build_lock.sh);
# 2. runs the tests that have a golden update mode (CTest label golden; with a regex, those of them whose name
#    matches) with SPC_UPDATE_GOLDENS=1: each writes its golden files from what the code computes, in their format and
#    keeping the inputs they hold, and then checks itself against them (tests/harness/test_harness.hpp); a test that
#    reads another test's goldens runs after it (CTest DEPENDS);
# 3. runs the suite in normal mode (with a regex only the matching tests: run the whole suite before relying on it);
# 4. lists the golden files that now differ from git HEAD. Nothing is committed: the diff is the change in behaviour,
#    review it like code.
#
# What each golden holds, which test writes it and which files are fixed data that nothing here writes (references
# from other libraries, recorded and synthetic inputs): tests/golden/README.md.
# The Python tests' goldens are written by the CTest eval_python_tests, which needs toolchain/python
# (tools/setup_toolchain.sh python). Without it CTest skips that test, this script says so, and those files stay.
# Needs the machine the suite needs (a GPU for the gpu tests). On the dev PC cap it like the suite:
#   systemd-run --user --scope -p MemoryMax=40G -p MemorySwapMax=0 tools/regenerate_goldens.sh
# CTEST_PARALLEL_LEVEL sets the tests run at once (default 8). Exit code 0 when every step passed, else non-zero.
set -uo pipefail
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root" || exit 1
print_usage() { sed -n '2,/^set -uo/p' "${BASH_SOURCE[0]}" | sed '$d; s/^# \{0,1\}//'; }
if [ "${1:-}" = "-h" ] || [ "${1:-}" = "--help" ]; then
    print_usage
    exit 0
fi
if [ $# -gt 1 ]; then
    print_usage >&2
    exit 2
fi
name_regex="${1:-}"
name_filter=()
[ -n "$name_regex" ] && name_filter=(-R "$name_regex")
parallel_level="${CTEST_PARALLEL_LEVEL:-8}"
export PATH="$repo_root/toolchain/cmake-4.5.1/bin:$PATH"
mkdir -p build || exit 1

echo "== build: build/release"
if ! tools/with_build_lock.sh bash -c \
        'tools/configure_release.sh build/configure_release.log && cmake --build --preset release -j 12'; then
    echo "regenerate_goldens: the build failed (configure log: build/configure_release.log)" >&2
    exit 1
fi

echo "== write: the tests labelled golden, with SPC_UPDATE_GOLDENS=1"
update_log=build/regenerate_goldens_update.log
SPC_UPDATE_GOLDENS=1 ctest --preset release -L golden "${name_filter[@]}" -j "$parallel_level" 2>&1 | tee "$update_log"
update_status=${PIPESTATUS[0]}
if grep -q 'eval_python_tests (Skipped)' "$update_log"; then
    echo "regenerate_goldens: eval_python_tests was skipped (no toolchain/python: tools/setup_toolchain.sh python)," \
         "so the Python tests' golden files were not written (tests/golden/README.md)" >&2
fi
if [ "$update_status" -ne 0 ]; then
    echo "regenerate_goldens: the update run failed ($update_log); golden files may be half written" >&2
    exit "$update_status"
fi

echo "== check: the suite in normal mode"
ctest --preset release "${name_filter[@]}" -j "$parallel_level"
check_status=$?

echo "== golden files that differ from git HEAD"
git status --short -- tests/golden
git diff --stat -- tests/golden
if [ "$check_status" -ne 0 ]; then
    echo "regenerate_goldens: the check run failed" >&2
    exit "$check_status"
fi
