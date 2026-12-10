#!/usr/bin/env bash
# AGENTS.md stays the short entry file: it is at most FILE_LIMIT bytes, its section 12 ("Open and running") at most
# LIMIT bytes, and every file under docs/ that it names exists. Until 2026-12-09 AGENTS.md held the whole reference and
# the logs of pieces of work (538 KB, 235 KB of it section 12), and every session read a large part of it (CLAUDE.md).
# The file was README.md until 2026-12-10, and this test test_readme_status_size.
# When this fails on a size: reference text belongs into the docs/ file of its topic, what an entry of section 12 logs
# into docs/history/<topic>.md, and entries that are settled are removed.
#   test_agents_md_size.sh <repository root>
set -euo pipefail
source_root="${1:?usage: test_agents_md_size.sh <repository root>}"
LIMIT=15000
FILE_LIMIT=50000
agents_md="$source_root/AGENTS.md"
fail() { echo "FAIL: $*" >&2; exit 1; }
[ -f "$agents_md" ] || fail "no $agents_md"
headings=$(grep -c '^## 12\. ' "$agents_md" || true)
[ "$headings" = 1 ] || fail "AGENTS.md has $headings headings '## 12. ', expected 1"
# From the heading '## 12. ' to the line before the next '## ' heading.
bytes=$(awk '/^## /{on = /^## 12\. /} on' "$agents_md" | wc -c)
[ "$bytes" -gt 0 ] || fail "AGENTS.md section 12 is empty"
[ "$bytes" -le "$LIMIT" ] || fail "AGENTS.md section 12 has $bytes bytes, the limit is $LIMIT: move logs to docs/history/"
total=$(wc -c < "$agents_md")
[ "$total" -le "$FILE_LIMIT" ] || fail "AGENTS.md has $total bytes, the limit is $FILE_LIMIT: move reference text to docs/"
missing=0
for path in $(grep -o 'docs/[A-Za-z0-9_/]*\.md' "$agents_md" | sort -u); do
    [ -f "$source_root/$path" ] || { echo "AGENTS.md names $path, which does not exist" >&2; missing=1; }
done
[ "$missing" = 0 ] || fail "AGENTS.md points to files under docs/ that do not exist"
echo "ok: AGENTS.md has $total of $FILE_LIMIT bytes, its section 12 $bytes of $LIMIT, and every docs/ file it names exists"
