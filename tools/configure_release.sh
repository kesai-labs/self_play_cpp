#!/usr/bin/env bash
# Configures build/release when it has no build.ninja yet, and configures it afresh when CMakePresets.json is newer
# than its CMakeCache.txt or an earlier configure failed (a cache without build.ninja: CMake's generate step stopped).
# `cmake --build` never re-reads the presets, so without this a changed compiler in the
# presets (the simulator moved from the system gcc 15 to the toolchain's gcc 16 on 2026-11-24) would never reach a
# checkout that already has a build, and runs could differ by checkout. Run from the checkout's root, with the
# toolchain's cmake first on PATH; extra arguments go to cmake (for example -DSPC_REFERENCE_ROOT=...).
#   tools/configure_release.sh <log file> [cmake options...]
# Exits 0 when the build folder is up to date or was configured, non-zero (cmake's status) when configuring failed.
set -uo pipefail
log="${1:?usage: tools/configure_release.sh <log file> [cmake options...]}"
shift
cache=build/release/CMakeCache.txt
if [ -f build/release/build.ninja ] && [ -f "$cache" ] && [ ! CMakePresets.json -nt "$cache" ]; then
    exit 0
fi
if [ -f "$cache" ]; then
    if [ -f build/release/build.ninja ]; then
        echo "== CMakePresets.json is newer than $cache: configuring build/release afresh" >&2
    else
        echo "== build/release has a cache but no build.ninja (an earlier configure failed): configuring it afresh" >&2
    fi
    cmake --preset release --fresh "$@" > "$log" 2>&1
else
    cmake --preset release "$@" > "$log" 2>&1
fi
