#!/bin/bash
#SBATCH --job-name eval_selfplay_cpp
#SBATCH --nodes 1                        # one MPI rank per GPU of the node
#SBATCH --ntasks-per-node 1
#SBATCH --gres gpu:8
#SBATCH --exclusive                      # whole nodes: the env workers use every CPU
#SBATCH --mem=0
#SBATCH --time 6:00:00
#SBATCH --output experiments/logs/eval_selfplay_cpp_%j.out
#SBATCH --error experiments/logs/eval_selfplay_cpp_%j.err
##SBATCH --partition <partition>         # site-specific options: uncomment and set, or pass them to sbatch
# Not in the reference: the self-play benchmark of a run by this repository's C++ evaluation (spc_eval,
# src/eval/README.md), in place of the reference's Python job scripts/slurm/eval_selfplay.sh (removed here after this
# one matched it on two full runs; git history, commit a898fc9). The same scenarios as that job for the same settings
# (8 shards of 60 workers on a whole node), the same settings and defaults, and the results in the layout of its
# tidied output, which the wandb report reads: $RUN_DIR/eval/<benchmark>_<run name>/<stamp>/
# evaluation_summary.json, details/ (episode_metrics.csv, resolved_benchmark.yaml, and with the render filter
# selected_failures.csv and failure_episodes.csv) and obs_html/ (the replay pages of the failed episodes, about
# 600 MB each with the observations, at most 10 per shard, and their index.html). No Python, no .pt conversion.
# Submit from the checkout root (eval/), once experiments/logs exists:
#   RUN_DIR=experiments/<run> sbatch scripts/slurm/eval_selfplay_cpp.sh
# Settings, from the environment or edited here:
#   RUN_DIR                      the training run: final_model.safetensors, config.yaml and config_full.yaml
#   GPUS_PER_NODE (8)            MPI ranks, one GPU each; rank k evaluates shard k of the benchmark
#   WORKERS_PER_GPU              env workers per rank (default: the node's CPUs / GPUS_PER_NODE, as the Python job)
#   WORKERS_PER_BATCH            workers stepped together while the GPU serves the others (default: all of a rank's,
#                                as the reference's eval loop; another value gives other last bits of the actions)
#   BENCHMARK (selfplay)         another benchmark of the benchmark file, for example selfplay_fast to try the job out
#   MAP_DIR                      maps instead of the benchmark's; the benchmark reads only the folder's first num_maps
#   TOTAL_SCENARIOS, SCENARIO_LENGTH  instead of the benchmark's
#   EVAL_OUTPUT_DIR_NAME         results folder inside the run instead of eval
#   RENDER_FILTER (all_infractions), CAPTURE_OBSERVATIONS (true)  replay pages of the failed episodes, as the Python
#                                job; RENDER_FILTER= for none
#   MAX_RENDERED_FAILURES        pages per shard at most, the first failed episodes (default: spc_eval's, 10; not in
#                                the Python job, which rendered every one); null for every one. A weak policy's pages
#                                once filled the cluster's home quota (AGENTS.md section 9.3)
#   SPC_EVAL                     the program; default: this repository's build, made or brought up to date here by
#                                scripts/slurm/build_spc_program.sh (under the build folder's lock: the run's other
#                                evaluations build in the same checkout at once), which needs <repository>/toolchain
# No WANDB_REPORT: spc_eval does not talk to wandb. scripts/kesai/2_eval_selfplay.sh reports the result at the end of
# the job (REPORT_TO_WANDB=1, eval_then_report.sh).
RUN_DIR=${RUN_DIR:-experiments/my_run}
GPUS_PER_NODE=${GPUS_PER_NODE:-8}
WORKERS_PER_GPU=${WORKERS_PER_GPU:-}
WORKERS_PER_BATCH=${WORKERS_PER_BATCH:-}
MAP_DIR=${MAP_DIR:-}
TOTAL_SCENARIOS=${TOTAL_SCENARIOS:-}
SCENARIO_LENGTH=${SCENARIO_LENGTH:-}
EVAL_OUTPUT_DIR_NAME=${EVAL_OUTPUT_DIR_NAME:-}
RENDER_FILTER=${RENDER_FILTER-all_infractions}
CAPTURE_OBSERVATIONS=${CAPTURE_OBSERVATIONS:-true}
MAX_RENDERED_FAILURES=${MAX_RENDERED_FAILURES:-}

source scripts/slurm/job_env.sh || exit 1
if [ "${WANDB_REPORT:-0}" != 0 ]; then
    echo "WANDB_REPORT=$WANDB_REPORT: spc_eval does not report to wandb; scripts/kesai/2_eval_selfplay.sh does at the" \
         "end of the job with REPORT_TO_WANDB=1" >&2
    exit 1
fi

case "$RUN_DIR" in /*) ;; *) RUN_DIR=$PD/$RUN_DIR ;; esac
MODEL_PATH=$RUN_DIR/final_model.safetensors
[ -f "$MODEL_PATH" ] || { echo "missing model $MODEL_PATH (set RUN_DIR)" >&2; exit 1; }
[ -z "$MAP_DIR" ] || [ -d "$MAP_DIR" ] || { echo "missing map dir $MAP_DIR" >&2; exit 1; }
CPUS_PER_RANK=$((SLURM_CPUS_PER_TASK / GPUS_PER_NODE))
[ "$CPUS_PER_RANK" -ge 1 ] || { echo "$SLURM_CPUS_PER_TASK CPUs cannot serve $GPUS_PER_NODE ranks" >&2; exit 1; }
WORKERS_PER_GPU=${WORKERS_PER_GPU:-$CPUS_PER_RANK}

REPOSITORY=$(cd "$PD/.." && pwd)
if [ -z "${SPC_EVAL:-}" ]; then
    [ -d "$REPOSITORY/toolchain" ] \
        || { echo "no toolchain in $REPOSITORY (link the project's toolchain/ there) or set SPC_EVAL" >&2; exit 1; }
    # under the build folder's lock: the longest6 jobs of the run build spc_cosim_server there at the same time
    # (scripts/kesai/submit_run_evals.sh), and their configure may start afresh after a sync
    SPC_EVAL=$(bash "$PD/scripts/slurm/build_spc_program.sh" spc_eval) || exit 1
fi
[ -x "$SPC_EVAL" ] || { echo "no program at SPC_EVAL=$SPC_EVAL" >&2; exit 1; }

echo "START TIME: $(date)"
start=$(date +%s)
echo "run $RUN_DIR  maps ${MAP_DIR:-benchmark default}  output dir ${EVAL_OUTPUT_DIR_NAME:-eval}  scenarios ${TOTAL_SCENARIOS:-benchmark default}  scenario_length ${SCENARIO_LENGTH:-benchmark default}  replay pages ${RENDER_FILTER:-none} (per shard at most ${MAX_RENDERED_FAILURES:-the default of spc_eval}, observations $CAPTURE_OBSERVATIONS)"
echo "$GPUS_PER_NODE ranks of $CPUS_PER_RANK CPUs, $WORKERS_PER_GPU env workers each, program $SPC_EVAL"
cd "$PD" || exit 1  # the benchmark file and its map folder are relative to the checkout
for attempt in 1 2 3; do
    # the results folder's stamp, spc_eval's own unless given: a new one for each attempt, since one that failed may have
    # left its folder
    STAMP=$(date +%Y%m%d-%H%M%S)
    # one task per GPU; each binds itself to its GPU's socket (spc_eval, as spc_train), hence --cpu-bind=none
    srun --mpi=pmix --cpu-bind=none --nodes=1 -n "$GPUS_PER_NODE" --cpus-per-task="$CPUS_PER_RANK" \
        --gres=gpu:"$GPUS_PER_NODE" \
        "$SPC_EVAL" "${BENCHMARK:-selfplay}" \
        load_model_path="$MODEL_PATH" \
        vec.num_envs="$WORKERS_PER_GPU" \
        ${WORKERS_PER_BATCH:+vec.batch_size="$WORKERS_PER_BATCH"} \
        ${TOTAL_SCENARIOS:+num_scenarios="$TOTAL_SCENARIOS"} \
        ${MAP_DIR:+env.map_dir="$MAP_DIR"} \
        ${SCENARIO_LENGTH:+env.scenario_length="$SCENARIO_LENGTH"} \
        ${EVAL_OUTPUT_DIR_NAME:+eval.output_dir_name="$EVAL_OUTPUT_DIR_NAME"} \
        ${RENDER_FILTER:+eval.render_filter="$RENDER_FILTER"} \
        ${MAX_RENDERED_FAILURES:+eval.max_rendered_failures="$MAX_RENDERED_FAILURES"} \
        eval.capture_observations="$CAPTURE_OBSERVATIONS" \
        eval.output_name="$(basename "$RUN_DIR")" \
        eval.output_subdir="$STAMP"
    EVAL_STATUS=$?
    [ "$EVAL_STATUS" -eq 75 ] || break  # spc_eval's exit code when MPI does not start in time (src/comm/README.md)
    echo "== attempt $attempt: MPI start-up timed out (exit code 75), retrying"
done
name_result_folder "$RUN_DIR/${EVAL_OUTPUT_DIR_NAME:-eval}/${BENCHMARK:-selfplay}_$(basename "$RUN_DIR")/$STAMP"

end=$(date +%s)
echo "END TIME: $(date)"
echo "Runtime: $((end-start))"
exit $EVAL_STATUS
