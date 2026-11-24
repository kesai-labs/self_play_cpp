#!/usr/bin/env bash
# tools/configure_release.sh against a stub cmake that records its arguments: it configures a checkout without a
# build, leaves an up-to-date one alone, configures afresh (--fresh) when CMakePresets.json is newer than the cache,
# and fails when cmake fails.
#   test_configure_release.sh <repository root>
set -euo pipefail
helper="${1:?usage: test_configure_release.sh <repository root>}/tools/configure_release.sh"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
mkdir -p "$work/bin" "$work/repo"
cat > "$work/bin/cmake" <<'STUB'
#!/usr/bin/env bash
echo "$*" >> "$CMAKE_CALLS"
[ -z "${CMAKE_FAIL:-}" ] || exit 3
mkdir -p build/release && touch build/release/build.ninja build/release/CMakeCache.txt
STUB
chmod +x "$work/bin/cmake"
export PATH="$work/bin:$PATH" CMAKE_CALLS="$work/calls"
cd "$work/repo"
fail() { echo "FAIL: $*"; exit 1; }

touch -d '2001-01-01' CMakePresets.json
"$helper" log -DX=1 || fail "configuring a checkout without a build returned non-zero"
[ "$(cat "$CMAKE_CALLS")" = "--preset release -DX=1" ] || fail "no build: expected one plain configure, got: $(cat "$CMAKE_CALLS")"

"$helper" log -DX=1 || fail "an up-to-date build returned non-zero"
[ "$(wc -l < "$CMAKE_CALLS")" -eq 1 ] || fail "up to date: cmake ran again"

touch -d '2000-01-01' build/release/CMakeCache.txt  # the presets are newer now
"$helper" log -DX=1 2> /dev/null || fail "configuring afresh returned non-zero"
[ "$(tail -n 1 "$CMAKE_CALLS")" = "--preset release --fresh -DX=1" ] \
    || fail "newer presets: expected a fresh configure, got: $(tail -n 1 "$CMAKE_CALLS")"

touch -d '2000-01-01' build/release/CMakeCache.txt
if CMAKE_FAIL=1 "$helper" log 2> /dev/null; then fail "a failing cmake was reported as success"; fi
echo "PASS: no build, up to date, newer presets, failing cmake"
