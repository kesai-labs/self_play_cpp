#!/usr/bin/env bash
# Tests tools/cluster_wandb_report.sbatch without Slurm and without a server: that it uploads the run folder first,
# to this project's server and team, reports the evaluations only when the upload succeeded, and ends with the exit
# code of what failed. The job's first form, a wrapped command line, failed on the cluster before it did anything
# (2026-11-22, the script's header), so the script is started here the way Slurm starts it: as a program of its
# own, through its first line, from another directory.
#
#   test_report_job.sh <repository root> <scratch directory>
#
# Stand-ins: the uploader program and eval/scripts/kesai/report_run_evals.sh each append one line about how they
# were started to the file `calls` and end with the exit code a file names (0 without the file).
set -uo pipefail
repo_root=${1:?usage: test_report_job.sh <repository root> <scratch directory>}
work=${2:?the scratch directory is missing}
rm -rf "$work"
mkdir -p "$work" || exit 1
work=$(cd "$work" && pwd -P)
checkout=$work/checkout
marks=$work/marks
mkdir -p "$checkout/tools" "$checkout/tmp" "$checkout/build/release/src/app" "$checkout/eval/scripts/kesai" \
    "$checkout/bin" "$marks" "$work/runs/run_a" "$work/spool" || exit 1
cp "$repo_root/tools/wandb_env.sh" "$checkout/tools/" || exit 1
# as Slurm does: a copy of the script, run as a program
cp "$repo_root/tools/cluster_wandb_report.sbatch" "$work/spool/slurm_script" || exit 1
chmod +x "$work/spool/slurm_script" || exit 1

cat > "$checkout/build/release/src/app/spc_wandb" <<'EOF'
#!/usr/bin/env bash
echo "uploader: $* | server=${WANDB_BASE_URL:-} entity=${WANDB_ENTITY:-}" >> "$MARKS/calls"
exit "$(cat "$MARKS/upload_exit_code" 2>/dev/null || echo 0)"
EOF
cat > "$checkout/bin/kept_copy" <<'EOF'
#!/usr/bin/env bash
echo "kept copy: $*" >> "$MARKS/calls"
EOF
cat > "$checkout/eval/scripts/kesai/report_run_evals.sh" <<'EOF'
#!/usr/bin/env bash
echo "report: RUN_DIR=${RUN_DIR:-} WANDB_PROJECT=${WANDB_PROJECT:-} server=${WANDB_BASE_URL:-} entity=${WANDB_ENTITY:-}" >> "$MARKS/calls"
exit "$(cat "$MARKS/report_exit_code" 2>/dev/null || echo 0)"
EOF
chmod +x "$checkout/build/release/src/app/spc_wandb" "$checkout/bin/kept_copy" || exit 1

failures=0
check() {  # $1 what is checked, $2... a command that must succeed
    if "${@:2}"; then
        echo "ok: $1"
    else
        echo "FAILED: $1"
        failures=$((failures + 1))
    fi
}
# Starts the job with the given arguments; nothing of the caller's wandb settings reaches it. Sets $status, leaves
# the job's output in $work/job.log and what the stand-ins saw in $marks/calls.
run_job() {
    rm -f "$marks/calls"
    (
        cd / || exit 1
        env -u WANDB_BASE_URL -u WANDB_ENTITY -u WANDB_PROJECT -u WANDB_API_KEY -u WANDB_API_KEY_FILE \
            -u SPC_WANDB_BINARY ${kept_copy:+SPC_WANDB_BINARY="$kept_copy"} \
            SLURM_SUBMIT_DIR="$checkout" SLURM_JOB_ID=7 MARKS="$marks" "$work/spool/slurm_script" "$@"
    ) > "$work/job.log" 2>&1
    status=$?
}
calls() { cat "$marks/calls" 2>/dev/null; }
job_gave() {  # $1 the exit code the job must have ended with ("failure": any but 0), $2 what `calls` must hold
    if [ "$1" = failure ]; then
        [ "$status" -ne 0 ] || return 1
    else
        [ "$status" -eq "$1" ] || return 1
    fi
    [ "$(calls)" = "$2" ]
}
server="server=https://api.forge.coreweave.com entity=bern_jaeger-ke-sai"
upload_line="uploader: upload $work/runs/run_a --project the_project | $server"
report_line="report: RUN_DIR=$work/runs/run_a WANDB_PROJECT=the_project $server"
both_lines=$upload_line$'\n'$report_line
kept_copy=""

check "the script's first line names bash" test "$(head -n 1 "$work/spool/slurm_script")" = "#!/usr/bin/env bash"

run_job the_project ../runs/run_a
check "a run folder relative to the checkout: the upload, then the report, each once, with the folder's absolute path, the project, and this project's server and team" \
    job_gave 0 "$both_lines"

run_job the_project "$work/runs/run_a"
check "an absolute run folder gives the same two calls" job_gave 0 "$both_lines"

echo 3 > "$marks/upload_exit_code"
run_job the_project ../runs/run_a
check "an upload that could not send everything fails the job with the uploader's exit code, and nothing is reported" \
    job_gave 3 "$upload_line"
check "which the log says" grep -q "the upload failed (exit code 3): no evaluation is reported" "$work/job.log"
rm "$marks/upload_exit_code"

echo 1 > "$marks/report_exit_code"
run_job the_project ../runs/run_a
check "a failed report fails the job, after the upload" job_gave 1 "$both_lines"
rm "$marks/report_exit_code"

kept_copy=bin/kept_copy
run_job the_project ../runs/run_a
check "a kept copy of the program is used when it is named" \
    job_gave 0 "kept copy: upload $work/runs/run_a --project the_project"$'\n'"$report_line"
kept_copy=bin/no_such_copy
run_job the_project ../runs/run_a
check "a named program that does not exist fails the job before anything starts" job_gave failure ""
kept_copy=""

run_job the_project ../runs/no_such_run
check "a run folder that does not exist fails the job before anything starts" job_gave failure ""
check "and is named" grep -q "no such run folder: ../runs/no_such_run" "$work/job.log"

run_job the_project
check "one argument is a usage error" job_gave 2 ""
run_job the_project ../runs/run_a ../runs/run_a
check "so are three" job_gave 2 ""

rm "$checkout/build/release/src/app/spc_wandb"
run_job the_project ../runs/run_a
check "without the program the job fails before anything starts" job_gave failure ""

if [ "$failures" -ne 0 ]; then
    echo "$failures check(s) failed; the last job's output:"
    cat "$work/job.log"
    exit 1
fi
echo "all checks passed"
