#!/usr/bin/env bash
# Copies a log-replay scenario store (store.bin and maps/, src/replay/README.md) into a folder in the machine's
# memory, for tools/cluster_train.sbatch:
#   tools/stage_log_replay_store.sh <store dir> <target dir> [streams]
# Why a copy: every rank of a training maps all of the store when it starts (src/env/README.md, "The source"). From
# CephFS that is a page fault per 4 KB page and the faults of the ranks wait for each other (the 67 GB store of the
# nuPlan train split: one rank 7 s, eight at once 190 s each, job 13172); from tmpfs eight ranks took 2 s (job 13174).
# store.bin is read by `streams` dd processes at once (8 by default), each a contiguous part of it: one stream reads
# CephFS at about 0.5 GB/s when the node does not hold the file in its page cache (job 13174). The copy's pages are
# spread over the NUMA nodes in turn (numactl --interleave=all), so that every rank reads half of its tapes from its
# own node's memory; with every tape on the step's own node a replay step took 3.96 ms per 1,024 rows, on the other
# node 4.45 ms (job 13174), and every rank waits for the slowest.
# Ends with status 1 and a message when the target has no room for the store or the copy is not the store's size.
# The maps are checked by size and hash when the trainer loads them, store.bin's size when it opens it.
set -uo pipefail
source_dir=${1:?the store directory}
target_dir=${2:?the target directory}
streams=${3:-8}
if [ ! -f "$source_dir/store.bin" ] || [ ! -d "$source_dir/maps" ]; then
    echo "$source_dir: no store.bin and maps/" >&2
    exit 1
fi
size=$(stat -c %s "$source_dir/store.bin") || exit 1
maps_size=$(du -sb "$source_dir/maps" | cut -f1) || exit 1
mkdir -p "$target_dir" || exit 1
available=$(df --output=avail -B1 "$target_dir" | tail -n 1) || exit 1
if [ "$available" -lt $((size + maps_size)) ]; then
    echo "$target_dir has $available bytes free, the store needs $((size + maps_size))" >&2
    exit 1
fi
interleave=()
command -v numactl > /dev/null && interleave=(numactl --interleave=all)
rm -rf "${target_dir:?}/store.bin" "${target_dir:?}/maps"
block=$((64 * 1024 * 1024))
blocks=$(((size + block - 1) / block))
per_stream=$(((blocks + streams - 1) / streams))
pids=()
for ((stream = 0; stream < streams; stream++)); do
    first=$((stream * per_stream))
    [ "$first" -lt "$blocks" ] || break
    "${interleave[@]}" dd if="$source_dir/store.bin" of="$target_dir/store.bin" bs="$block" skip="$first" \
        seek="$first" count="$per_stream" conv=notrunc status=none &
    pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
"${interleave[@]}" cp -r "$source_dir/maps" "$target_dir/maps" || failed=1
copied=$(stat -c %s "$target_dir/store.bin" 2>/dev/null || echo 0)
copied_maps=$(du -sb "$target_dir/maps" 2>/dev/null | cut -f1)
if [ "$failed" -ne 0 ] || [ "$copied" -ne "$size" ] || [ "${copied_maps:-0}" -ne "$maps_size" ]; then
    echo "copying $source_dir to $target_dir failed: store.bin $copied of $size bytes, maps ${copied_maps:-0} of" \
        "$maps_size" >&2
    exit 1
fi
