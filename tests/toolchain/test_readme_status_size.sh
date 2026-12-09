#!/usr/bin/env bash
# README.md stays the short entry file: it is at most README_LIMIT bytes, its section 12 ("Open and running") at most
# LIMIT bytes, and every file under docs/ that it names exists. Until 2026-12-09 README.md held the whole reference and
# the logs of pieces of work (538 KB, 235 KB of it section 12), and every session read a large part of it (CLAUDE.md).
# When this fails on a size: reference text belongs into the docs/ file of its topic, what an entry of section 12 logs
# into docs/history/<topic>.md, and entries that are settled are removed.
#   test_readme_status_size.sh <repository root>
set -euo pipefail
source_root="${1:?usage: test_readme_status_size.sh <repository root>}"
LIMIT=15000
README_LIMIT=50000
readme="$source_root/README.md"
fail() { echo "FAIL: $*" >&2; exit 1; }
[ -f "$readme" ] || fail "no $readme"
headings=$(grep -c '^## 12\. ' "$readme" || true)
[ "$headings" = 1 ] || fail "README.md has $headings headings '## 12. ', expected 1"
# From the heading '## 12. ' to the line before the next '## ' heading.
bytes=$(awk '/^## /{on = /^## 12\. /} on' "$readme" | wc -c)
[ "$bytes" -gt 0 ] || fail "README.md section 12 is empty"
[ "$bytes" -le "$LIMIT" ] || fail "README.md section 12 has $bytes bytes, the limit is $LIMIT: move logs to docs/history/"
total=$(wc -c < "$readme")
[ "$total" -le "$README_LIMIT" ] || fail "README.md has $total bytes, the limit is $README_LIMIT: move reference text to docs/"
missing=0
for path in $(grep -o 'docs/[A-Za-z0-9_/]*\.md' "$readme" | sort -u); do
    [ -f "$source_root/$path" ] || { echo "README.md names $path, which does not exist" >&2; missing=1; }
done
[ "$missing" = 0 ] || fail "README.md points to files under docs/ that do not exist"
echo "ok: README.md has $total of $README_LIMIT bytes, its section 12 $bytes of $LIMIT, and every docs/ file it names exists"
