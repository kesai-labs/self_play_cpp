#!/usr/bin/env bash
# Tests tools/cluster_wandb_follow.sbatch without Slurm: that it starts one uploader per run folder with the right
# arguments, and that a stop signal reaches the uploaders and is waited for. On the cluster this failed three
# times in three ways before it worked (2026-11-22, the script's header): the uploaders died without sending
# their last lines, because the shells around them either died first or kept the signal to themselves.
#
#   test_follow_launcher.sh <repository root> <scratch directory>
#
# Stand-ins: `srun` runs the step's command in place (as the step's task), and the uploader program records how
# it was started and, like spc_wandb, ends when it gets SIGTERM, leaving a mark. The signal is sent the way Slurm
# sends it at a cancel: to the batch script and to the step's task, never to the uploaders themselves.
set -uo pipefail
repo_root=${1:?usage: test_follow_launcher.sh <repository root> <scratch directory>}
work=${2:?the scratch directory is missing}
rm -rf "$work"
mkdir -p "$work" || exit 1
work=$(cd "$work" && pwd)  # the script changes its directory below
mkdir -p "$work/checkout/tools" "$work/checkout/tmp" "$work/checkout/build/release/src/app" "$work/bin" "$work/marks" \
    "$work/runs/run_a" "$work/runs/run_b" || exit 1
cp "$repo_root/tools/cluster_wandb_follow.sbatch" "$repo_root/tools/wandb_env.sh" "$work/checkout/tools/" || exit 1

cat > "$work/checkout/build/release/src/app/spc_wandb" <<'EOF'
#!/usr/bin/env bash
name=$(basename "$2")
trap 'echo told > "$MARKS/$name.stopped"; exit 0' TERM
echo "$*" > "$MARKS/$name.started"
while :; do sleep 0.05; done
EOF
cat > "$work/bin/srun" <<'EOF'
#!/usr/bin/env bash
while [[ "${1:-}" == --* ]]; do shift; done
exec "$@"
EOF
chmod +x "$work/checkout/build/release/src/app/spc_wandb" "$work/bin/srun" || exit 1

failures=0
check() {  # $1 what is checked, $2... a command that must succeed
    if "${@:2}"; then
        echo "ok: $1"
    else
        echo "FAILED: $1"
        failures=$((failures + 1))
    fi
}
wait_for() {  # $1 seconds, $2... a command that must succeed within them
    local rounds=$(($1 * 20))
    while [ "$rounds" -gt 0 ]; do
        "${@:2}" && return 0
        sleep 0.05
        rounds=$((rounds - 1))
    done
    return 1
}
both_exist() { [ -f "$1" ] && [ -f "$2" ]; }
is_gone() { ! kill -0 "$1" 2>/dev/null; }

cd "$work/checkout" || exit 1
SLURM_SUBMIT_DIR=$PWD SLURM_JOB_ID=7 PATH="$work/bin:$PATH" MARKS="$work/marks" \
    bash tools/cluster_wandb_follow.sbatch the_project the_group "$work/runs/run_a=design_x,seed_1" "$work/runs/run_b" \
    > "$work/launcher.log" 2>&1 &
batch_script=$!

check "both uploaders start" wait_for 10 both_exist "$work/marks/run_a.started" "$work/marks/run_b.started"
check "an uploader gets its folder, the project, the group and its tags" \
    test "$(cat "$work/marks/run_a.started" 2>/dev/null)" = "follow $work/runs/run_a --project the_project --group the_group --tag design_x --tag seed_1"
check "a folder without tags gets none" \
    test "$(cat "$work/marks/run_b.started" 2>/dev/null)" = "follow $work/runs/run_b --project the_project --group the_group"
check "the job runs a copy of the program" test -x "$work/checkout/tmp/spc_wandb_follow_7"

step_task=$(pgrep -P "$batch_script" | head -n 1)
check "the step's task runs under the batch script" test -n "$step_task"
kill -TERM "$batch_script" "$step_task" 2>/dev/null
check "the signal is handed on to both uploaders" wait_for 10 both_exist "$work/marks/run_a.stopped" "$work/marks/run_b.stopped"
check "the batch script ends once the uploaders have" wait_for 10 is_gone "$batch_script"
wait "$batch_script"
check "the batch script ends without an error" test $? -eq 0
check "it outlived the step (its last line is written)" grep -q "every uploader has ended (exit code 0)" "$work/launcher.log"
check "no uploader is left running" test -z "$(pgrep -f "$work/checkout/tmp/spc_wandb_follow_7" || true)"

# a kept copy of the program instead of the checkout's build
rm -f "$work/marks"/*
cp "$work/checkout/build/release/src/app/spc_wandb" "$work/kept_copy" || exit 1
rm "$work/checkout/build/release/src/app/spc_wandb"
SLURM_SUBMIT_DIR=$PWD SLURM_JOB_ID=8 PATH="$work/bin:$PATH" MARKS="$work/marks" SPC_WANDB_BINARY="$work/kept_copy" \
    bash tools/cluster_wandb_follow.sbatch the_project the_group "$work/runs/run_a" > "$work/launcher_kept.log" 2>&1 &
batch_script=$!
check "an uploader starts from the kept copy" wait_for 10 test -f "$work/marks/run_a.started"
kill -TERM "$batch_script" "$(pgrep -P "$batch_script" | head -n 1)" 2>/dev/null
check "and ends when told" wait_for 10 test -f "$work/marks/run_a.stopped"
wait "$batch_script"

# without the program the job fails before it starts anything
rm -f "$work/marks"/*
SLURM_SUBMIT_DIR=$PWD SLURM_JOB_ID=9 PATH="$work/bin:$PATH" MARKS="$work/marks" \
    bash tools/cluster_wandb_follow.sbatch the_project the_group "$work/runs/run_a" > "$work/launcher_missing.log" 2>&1
check "a missing program fails the job" test $? -ne 0
check "and nothing was started" test ! -e "$work/marks/run_a.started"

if [ "$failures" -ne 0 ]; then
    echo "$failures check(s) failed; the launcher's output:"
    cat "$work/launcher.log"
    exit 1
fi
echo "all checks passed"
