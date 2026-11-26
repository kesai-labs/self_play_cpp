#!/usr/bin/env bash
# tools/regenerate_goldens.sh against stub cmake, ctest and git that record their calls: it builds, runs the golden
# tests with SPC_UPDATE_GOLDENS=1 and then the suite without it, passes a name regex to both, reports a skipped
# eval_python_tests, stops before the check when the update run fails, and fails when the check run fails.
#   test_regenerate_goldens.sh <repository root>
set -euo pipefail
source_root="${1:?usage: test_regenerate_goldens.sh <repository root>}"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
mkdir -p "$work/bin" "$work/repo/tools"
cp "$source_root/tools/regenerate_goldens.sh" "$source_root/tools/with_build_lock.sh" \
   "$source_root/tools/configure_release.sh" "$work/repo/tools/"
cat > "$work/bin/cmake" <<'STUB'
#!/usr/bin/env bash
echo "cmake $*" >> "$CALLS"
mkdir -p build/release && touch build/release/build.ninja build/release/CMakeCache.txt
STUB
cat > "$work/bin/ctest" <<'STUB'
#!/usr/bin/env bash
echo "ctest update=${SPC_UPDATE_GOLDENS:-unset} $*" >> "$CALLS"
if [ "${SPC_UPDATE_GOLDENS:-}" = 1 ]; then
    [ -z "${SKIP_PYTHON:-}" ] || echo "	 74 - eval_python_tests (Skipped)"
    exit "${UPDATE_STATUS:-0}"
fi
exit "${CHECK_STATUS:-0}"
STUB
cat > "$work/bin/git" <<'STUB'
#!/usr/bin/env bash
echo "git $*" >> "$CALLS"
STUB
chmod +x "$work/bin/cmake" "$work/bin/ctest" "$work/bin/git"
export PATH="$work/bin:$PATH" CALLS="$work/calls"
script="$work/repo/tools/regenerate_goldens.sh"
fail() { echo "FAIL: $*"; exit 1; }
run() { : > "$CALLS"; "$script" "$@" > "$work/out" 2>&1; }

run || fail "a passing run returned non-zero: $(cat "$work/out")"
expected="cmake --preset release
cmake --build --preset release -j 12
ctest update=1 --preset release -L golden -j 8
ctest update=unset --preset release -j 8
git status --short -- tests/golden
git diff --stat -- tests/golden"
[ "$(cat "$CALLS")" = "$expected" ] || fail "passing run, calls were:
$(cat "$CALLS")"
if grep -q 'eval_python_tests was skipped' "$work/out"; then fail "a skip was reported that did not happen"; fi

CTEST_PARALLEL_LEVEL=3 run 'test_eval|test_env' || fail "a run with a regex returned non-zero"
grep -qx "ctest update=1 --preset release -L golden -R test_eval|test_env -j 3" "$CALLS" \
    || fail "regex: the update run got: $(grep 'update=1' "$CALLS")"
grep -qx "ctest update=unset --preset release -R test_eval|test_env -j 3" "$CALLS" \
    || fail "regex: the check run got: $(grep 'update=unset' "$CALLS")"

SKIP_PYTHON=1 run || fail "a run with a skipped eval_python_tests returned non-zero"
grep -q 'eval_python_tests was skipped' "$work/out" || fail "the skipped eval_python_tests was not reported"

if UPDATE_STATUS=8 run; then fail "a failing update run was reported as success"; fi
if grep -q 'update=unset' "$CALLS"; then fail "the check ran after a failing update run"; fi

if CHECK_STATUS=8 run; then fail "a failing check run was reported as success"; fi
grep -q '^git diff' "$CALLS" || fail "a failing check run did not list the changed goldens"

if run a b; then fail "two arguments were accepted"; fi
usage=$("$script" --help) || fail "--help returned non-zero"
grep -q 'regenerate_goldens.sh \[<ctest name regex>\]' <<< "$usage" || fail "--help does not print the usage"
echo "PASS: passing run, regex, skipped Python tests, failing update run, failing check run, usage"
