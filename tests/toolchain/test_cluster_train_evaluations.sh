#!/usr/bin/env bash
# tools/cluster_train.sbatch's evaluations inside the training job (EVALUATE=1, user 2026-12-06), against a stub
# trainer and a stub eval/scripts/kesai/run_evals_in_job.sh: they run once the trainer has left its mark of a finished
# run, with the run directory's absolute path; not for a run stopped before its last step (exit code 0 as well), not
# after a failed training and not without EVALUATE=1; a failed evaluation fails the job; a job without a run directory,
# on two nodes or with another EVALUATE is refused before anything is built or trained.
#   test_cluster_train_evaluations.sh <repository root>
set -euo pipefail
repo="${1:?usage: test_cluster_train_evaluations.sh <repository root>}"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
fail() { echo "FAIL: $*"; [ -f "$work/log" ] && sed 's/^/  log: /' "$work/log"; exit 1; }

# the file the script looks for is the trainer's mark
grep -q 'TRAINING_FINISHED_FILE_NAME = "training_finished.txt"' "$repo/src/ppo/trainer.hpp" \
    || fail "src/ppo/trainer.hpp no longer names the mark training_finished.txt, which the script tests for"

root="$work/root"  # the repository as the job sees it: the script under test and stand-ins
mkdir -p "$root/tools" "$root/eval/scripts/kesai"
cp "$repo/tools/cluster_train.sbatch" "$root/tools/"
: > "$root/tools/wandb_env.sh"  # the real one names the cluster's key file
cat > "$root/eval/scripts/kesai/run_evals_in_job.sh" <<'STUB'
echo "EVALUATED RUN_DIR=$RUN_DIR" >> "$CALLS"
exit "${EVAL_STUB_EXIT:-0}"
STUB
run="$root/experiments/a_run"
mkdir -p "$run/programs"
cat > "$run/programs/spc_train" <<'STUB'
#!/usr/bin/env bash
# --print-config: no log replay, so nothing is staged; a training: the mark only with TRAIN_STUB_FINISH
for word in "$@"; do [ "$word" = --print-config ] && { printf 'extensions:\n  log_replay: false\n'; exit 0; }; done
echo "TRAINED $*" >> "$CALLS"
for word in "$@"; do case "$word" in train.data_dir=*) dir="${word#train.data_dir=}" ;; esac; done
rm -f "$dir/training_finished.txt"
[ -z "${TRAIN_STUB_FINISH:-}" ] || echo "epoch 3, global step 6144 of 6144 (rank 0), final model final_model.safetensors" > "$dir/training_finished.txt"
exit "${TRAIN_STUB_EXIT:-0}"
STUB
printf '#!/usr/bin/env bash\n' > "$run/programs/spc_wandb"
chmod +x "$run/programs/spc_train" "$run/programs/spc_wandb"
echo "job 1, a stand-in" > "$run/programs/built_from.txt"
export CALLS="$work/calls" SLURM_SUBMIT_DIR="$root" SLURM_NTASKS=1 SLURM_JOB_ID=7 SLURM_JOB_NODELIST=node SLURM_JOB_NUM_NODES=1
unset EVALUATE TRAIN_STUB_FINISH TRAIN_STUB_EXIT EVAL_STUB_EXIT LOG_REPLAY_STAGE
absolute_run=$(cd "$run" && pwd -P)
# job <settings...>: the batch script with these settings -> its exit code in $status, its calls in $CALLS
job() { : > "$CALLS"; status=0; bash "$root/tools/cluster_train.sbatch" "$@" > "$work/log" 2>&1 || status=$?; }
calls() { cat "$CALLS"; }

TRAIN_STUB_FINISH=1 EVALUATE=1 job train.data_dir=experiments/a_run train.seed=1
[ "$status" -eq 0 ] || fail "finished and evaluated: exit code $status"
[ "$(calls)" = "TRAINED train.data_dir=experiments/a_run train.seed=1
EVALUATED RUN_DIR=$absolute_run" ] || fail "finished: expected the training, then the evaluations of $absolute_run, got: $(calls)"
grep -q "the run has finished (epoch 3, global step 6144" "$work/log" || fail "finished: the log does not say why it evaluates"

EVALUATE=1 job train.data_dir=experiments/a_run
[ "$status" -eq 0 ] || fail "stopped: exit code $status"
[ "$(calls)" = "TRAINED train.data_dir=experiments/a_run" ] || fail "stopped before the last step: evaluated anyway: $(calls)"
grep -q "stopped before its last step" "$work/log" || fail "stopped: the log does not say why nothing is evaluated"

TRAIN_STUB_FINISH=1 TRAIN_STUB_EXIT=3 EVALUATE=1 job train.data_dir=experiments/a_run
[ "$status" -eq 3 ] || fail "a failed training: expected its exit code 3, got $status"
[ "$(calls)" = "TRAINED train.data_dir=experiments/a_run" ] || fail "a failed training was evaluated: $(calls)"

TRAIN_STUB_FINISH=1 job train.data_dir=experiments/a_run
[ "$status" -eq 0 ] && [ "$(calls)" = "TRAINED train.data_dir=experiments/a_run" ] \
    || fail "without EVALUATE=1: expected the training alone (exit code 0), got $status: $(calls)"

TRAIN_STUB_FINISH=1 EVALUATE=1 EVAL_STUB_EXIT=1 job train.data_dir=experiments/a_run
[ "$status" -eq 1 ] || fail "a failed evaluation: expected exit code 1, got $status"
[ "$(calls | wc -l)" -eq 2 ] || fail "a failed evaluation: expected the training and the evaluations, got: $(calls)"

for refused in "EVALUATE=1 job train.seed=1" "EVALUATE=1 SLURM_JOB_NUM_NODES=2 job train.data_dir=experiments/a_run" \
               "EVALUATE=yes job train.data_dir=experiments/a_run"; do
    eval "$refused"
    [ "$status" -ne 0 ] && [ -z "$(calls)" ] && grep -q '^== EVALUATE' "$work/log" \
        || fail "$refused: expected a refusal before the training, got $status: $(calls)"
done
echo "PASS: finished and evaluated, stopped, failed training, without EVALUATE, failed evaluation, three refusals"
