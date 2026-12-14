#!/bin/bash
#SBATCH --job-name eval_nuplan
#SBATCH --ntasks 1
#SBATCH --nodes 1
#SBATCH --time 1-00:00
#SBATCH --gres gpu:8
#SBATCH --mem=0
#SBATCH --exclusive                      # whole node: the simulations are CPU-bound
#SBATCH --output experiments/logs/eval_nuplan_%j.out
#SBATCH --error experiments/logs/eval_nuplan_%j.err
##SBATCH --partition <partition>         # site-specific options: uncomment and set, or pass them to sbatch
# nuPlan Val14 closed-loop eval of a run's final_model.safetensors on one node: nuplan-devkit's unmodified
# run_simulation.py with this repository's planner (cosim/nuplan_planner.py, which starts spc_nuplan_server per scenario);
# results go to $RUN_DIR/eval/nuplan_val14[_nonreactive]_<date>_<job>. Submit from the checkout root, once experiments/logs exists:
#   RUN_DIR=experiments/<run> sbatch scripts/slurm/eval_nuplan.sh
# Settings, from the environment or edited here:
#   RUN_DIR             the training run (final_model.safetensors with config_full.yaml or config.yaml beside it)
#   SPC_NUPLAN_SERVER   the planner's server (NUPLAN_SERVER_BINARY); default: spc_nuplan_server of the repository this
#                       eval/ lies in, built or brought up to date here (scripts/slurm/build_spc_program.sh)
#   SPC_COSIM_PAGES     the replay pages (spc_cosim_pages --nuplan, after scripts/eval/nuplan_page_data.py); default:
#                       spc_cosim_pages of that repository, built like the server; unused with COSIM_OBS_HTML=0
#   PY                  python of the nuPlan environment (CaRL's carl_nuplan conda env)
#   NUPLAN_DEVKIT_ROOT, CARL_DEVKIT_ROOT  the nuplan-devkit checkout and CaRL's nuPlan folder (holds carl_nuplan)
#   NUPLAN_DATA_ROOT, NUPLAN_MAPS_ROOT, NUPLAN_EXP_ROOT  as nuplan-devkit reads them; NUPLAN_EXP_ROOT defaults to
#                       experiments/nuplan_exp of this checkout (the reference: $HOME/nuplan_exp)
#   NUPLAN_VAL_DB_DIR   the scenario databases (default: $NUPLAN_DATA_ROOT/nuplan-v1.1/splits/val)
#   CITY_BIN_DIR        the nuPlan city maps as .bin files (nuplan__<map>.bin)
#   CHALLENGES          closed_loop_reactive_agents_opengigaflow (IDM agents, CLS-R, the default) or
#                       closed_loop_nonreactive_agents_opengigaflow (log-replay agents, CLS-NR)
#   SPLIT               carl_nuplan scenario_filter (default val14_split; filter_pgh = a quick Pittsburgh-only check)
#   THREADS_PER_NODE    simulation workers (default: the worker's, one per CPU); each needs about 1 GB with its server
#   WORKER (forked_pool)  nuPlan's worker: forked_pool (this repository's, cosim/nuplan_worker.py: workers forked
#                       from the simulation's process), ray_distributed (nuPlan's own default; the same scores) or
#                       sequential (one process; its scores differ slightly from the others', AGENTS.md section 8.3)
#   STAGE_DIR           a folder on storage of this node (the kesai script: /dev/shm, the job's memory). What the
#                       simulations read is copied into a new folder there and read from it: the split's scenario
#                       databases (when cosim/nuplan_<SPLIT>_logs.txt names its logs: 87 GB for val14_split), the
#                       maps, the city bins, the model with its settings, and the planner's server with the libraries
#                       it loads from outside the system's folders. The folder is removed at the end.
#                       Empty: everything is read where it is, which on a shared file system and with hundreds of
#                       workers is several times slower (AGENTS.md section 8.1)
#   LIMIT_TOTAL_SCENARIOS, SCENARIO_TOKENS  scenario_filter.limit_total_scenarios / .scenario_tokens
#   COSIM_OBS_HTML (infractions)  replay pages of what the policy saw: all | failures | infractions | 0
#   COSIM_OBS_HTML_MAX_SCORE (0.9)  failures: the scenarios scoring below this
#   CALLBACKS           + carl_visualization_callback: ground-truth videos of every scenario (14 GB; set OPENCV_FOR_THREADS_NUM=1)
#   TIDY (1)            scripts/eval/tidy_nuplan_run.py flattens the results; 0 keeps nuPlan's tree
#   WANDB_REPORT        refused: no report of its own since 2026-11-25 (the kesai scripts' REPORT_TO_WANDB=1)
#   EVAL_TAG            appended to the result folder's name
#   EXTRA_HYDRA         further Hydra overrides, space-separated
# The planner's eval settings are cosim/nuplan_config/planner/opengigaflow_planner.yaml's; each of these overrides one
# and tags the result folder (cosim/README.md): SLIDING_GOAL_WINDOW, STARTUP_JERK_CAP_SECONDS, STARTUP_ACCEL_JERK_CAP,
# STARTUP_BRAKE_JERK_CAP, VRU_SIZE_PAD_M, BICYCLE_MIN_SPEED_MPS, BICYCLE_CENTER_ACCEL_CAP,
# BICYCLE_CENTER_ACCEL_CAP_MARGIN, and of the shadow env STANDSTILL_JERK_DEADBAND, OBS_SLOTS_PARTNERS_N,
# EVAL_PERCEIVED_SIZE_MARGIN_M, REWARD_OVERSPEED, LANE_WIDTH_CLIP_MIN_M, LANE_WIDTH_CLIP_MAX_M.
# Not in the reference, whose job called opengigaflow/ocean/cosim/nuplan/run_nuplan_planner.sh for the simulation, the
# pages and the tidy step (in a container on its cluster): that script's steps are here since 2026-11-24.
set -u
RUN_DIR=${RUN_DIR:-experiments/my_run}
PY=${PY:-/path/to/envs/carl_nuplan/bin/python}
NUPLAN_DEVKIT_ROOT=${NUPLAN_DEVKIT_ROOT:-/path/to/nuplan-devkit}
CARL_DEVKIT_ROOT=${CARL_DEVKIT_ROOT:-/path/to/CaRL/nuPlan}
NUPLAN_DATA_ROOT=${NUPLAN_DATA_ROOT:-/path/to/nuplan}
NUPLAN_MAPS_ROOT=${NUPLAN_MAPS_ROOT:-$NUPLAN_DATA_ROOT/maps}
NUPLAN_EXP_ROOT=${NUPLAN_EXP_ROOT:-}
CITY_BIN_DIR=${CITY_BIN_DIR:-/path/to/nuplan_city_bins}
CHALLENGES=${CHALLENGES:-closed_loop_reactive_agents_opengigaflow}
THREADS_PER_NODE=${THREADS_PER_NODE:-}
COSIM_OBS_HTML=${COSIM_OBS_HTML:-infractions}
CALLBACKS=${CALLBACKS:-"[simulation_log_callback]"}
WORKER=${WORKER:-forked_pool}
STAGE_DIR=${STAGE_DIR:-}
SPLIT=${SPLIT:-val14_split}
if [ "${WANDB_REPORT:-0}" != 0 ]; then  # the job's own report (the reference's eval_wandb_report.py) went on 2026-11-25
    echo "WANDB_REPORT=$WANDB_REPORT: this job has no wandb report of its own; the kesai scripts report its result at" \
         "the end of the job with REPORT_TO_WANDB=1 (scripts/kesai/eval_then_report.sh)" >&2
    exit 1
fi
EVAL_TAG=${EVAL_TAG:-}

source scripts/slurm/job_env.sh || exit 1

NUPLAN_EXP_ROOT=${NUPLAN_EXP_ROOT:-$PD/experiments/nuplan_exp}
case "$RUN_DIR" in /*) ;; *) RUN_DIR=$PD/$RUN_DIR ;; esac
# not in the reference: the planner's work runs in this repository's spc_nuplan_server (src/cosim/README.md), on the
# run's model file; it finds config_full.yaml (or config.yaml) next to it (or one level above a models/* file)
export CKPT=$RUN_DIR/final_model.safetensors
if [ -z "${SPC_NUPLAN_SERVER:-}" ]; then
    SPC_NUPLAN_SERVER=$(bash "$PD/scripts/slurm/build_spc_program.sh" spc_nuplan_server | tail -n 1) || exit 1
fi
[ -x "$SPC_NUPLAN_SERVER" ] || { echo "no program at SPC_NUPLAN_SERVER=$SPC_NUPLAN_SERVER"; exit 1; }
export NUPLAN_SERVER_BINARY=$SPC_NUPLAN_SERVER
# not in the reference: the replay pages are spc_cosim_pages's (render_obs_html.py's port), after
# scripts/eval/nuplan_page_data.py has read nuPlan's metric files
if [ "$COSIM_OBS_HTML" != "0" ]; then
    if [ -z "${SPC_COSIM_PAGES:-}" ]; then
        SPC_COSIM_PAGES=$(bash "$PD/scripts/slurm/build_spc_program.sh" spc_cosim_pages | tail -n 1) || exit 1
    fi
    [ -x "$SPC_COSIM_PAGES" ] || { echo "no program at SPC_COSIM_PAGES=$SPC_COSIM_PAGES"; exit 1; }
    export SPC_COSIM_PAGES
fi
for path in "$CKPT" "$PY" "$NUPLAN_DEVKIT_ROOT" "$CARL_DEVKIT_ROOT" "$NUPLAN_DATA_ROOT" "$NUPLAN_MAPS_ROOT" "$CITY_BIN_DIR"; do
    [ -e "$path" ] || { echo "missing $path (the settings are listed at the top of scripts/slurm/eval_nuplan.sh)"; exit 1; }
done
case "$CHALLENGES" in
    closed_loop_reactive_agents_opengigaflow) CHALLENGE_TAG="" ;;
    closed_loop_nonreactive_agents_opengigaflow) CHALLENGE_TAG="_nonreactive" ;;
    *) echo "CHALLENGES must be closed_loop_reactive_agents_opengigaflow or closed_loop_nonreactive_agents_opengigaflow"; exit 1 ;;
esac
case "$WORKER" in
    forked_pool|ray_distributed|sequential) ;;
    *) echo "WORKER must be forked_pool, ray_distributed or sequential, got '$WORKER'"; exit 1 ;;
esac

# Not in the reference: copies on this node of what the simulations read (STAGE_DIR; AGENTS.md section 8.1). nuPlan
# opens the scenario's database anew for every query, about 1,500 times a scenario, and every worker loads maps, a
# city bin and the model: with hundreds of workers on a shared file system that time goes to the kernel (74 % of a
# kesai node's CPU time, 81 ms a query against 1 ms from a local disk).
DB_DIR=${NUPLAN_VAL_DB_DIR:-$NUPLAN_DATA_ROOT/nuplan-v1.1/splits/val}
EXPECTED_SCENARIOS=""
if [ -n "$STAGE_DIR" ]; then
    mkdir -p "$STAGE_DIR" && STAGED=$(mktemp -d "$STAGE_DIR/spc_nuplan.XXXXXX") \
        || { echo "could not make a folder in STAGE_DIR=$STAGE_DIR"; exit 1; }
    trap 'rm -rf "$STAGED"' EXIT
    trap 'exit 143' TERM INT HUP  # the EXIT trap then removes the copies
    stage_start=$SECONDS
    mkdir "$STAGED/maps" "$STAGED/city_bins" "$STAGED/run" || exit 1
    # The scenario databases of a whole split: cosim/nuplan_<split>_logs.txt holds "scenarios <count>" and then the
    # logs those scenarios come from, one a line (a part of the split reads the databases where they are)
    SPLIT_LOGS=$PD/cosim/nuplan_${SPLIT}_logs.txt
    if [ -f "$SPLIT_LOGS" ] && [ -z "${LIMIT_TOTAL_SCENARIOS:-}${SCENARIO_TOKENS:-}" ]; then
        read -r split_key EXPECTED_SCENARIOS < "$SPLIT_LOGS"
        [ "$split_key" = scenarios ] && [ "$EXPECTED_SCENARIOS" -gt 0 ] 2>/dev/null \
            || { echo "$SPLIT_LOGS must begin with the line 'scenarios <count>'"; exit 1; }
        mkdir "$STAGED/databases" || exit 1
        tail -n +2 "$SPLIT_LOGS" | sed 's/$/.db/' | (cd "$DB_DIR" && xargs -r -n 4 -P 32 cp -t "$STAGED/databases" --) \
            || { echo "could not copy the databases that $SPLIT_LOGS names from $DB_DIR to $STAGED/databases"; exit 1; }
        DB_DIR=$STAGED/databases
    fi
    # --no-preserve=mode: the maps' folders may be read-only (kesai's are), and copies with their modes cannot be
    # emptied by the rm of the EXIT trap ("Permission denied" for every file, job 13361)
    cp -r --no-preserve=mode "$NUPLAN_MAPS_ROOT"/* "$STAGED/maps/" \
        || { echo "could not copy the maps of $NUPLAN_MAPS_ROOT"; exit 1; }
    cp -p "$CITY_BIN_DIR"/nuplan__* "$STAGED/city_bins/" || { echo "could not copy the city bins of $CITY_BIN_DIR"; exit 1; }
    cp -p "$CKPT" "$STAGED/run/" || exit 1
    for run_settings in config_full.yaml config.yaml; do  # the server reads the model's design from them
        [ ! -f "$RUN_DIR/$run_settings" ] || cp -p "$RUN_DIR/$run_settings" "$STAGED/run/" || exit 1
    done
    # The planner's server is started once per scenario and loads its libraries each time (cuBLAS: 600 MB, which
    # come in with the policy's code and are never called): the program and every library that ldd finds outside
    # the system's folders are copied, and a launcher of the program's name starts the copy with the copied
    # libraries first on the loader's path (server_link.py gives the server no LD_LIBRARY_PATH of its own).
    mkdir "$STAGED/programs" "$STAGED/programs/copy" "$STAGED/programs/lib" || exit 1
    cp -p "$SPC_NUPLAN_SERVER" "$STAGED/programs/copy/" || exit 1
    ldd "$SPC_NUPLAN_SERVER" 2>/dev/null | awk '$2 == "=>" && $3 ~ /^\// && $3 !~ /^\/(usr\/)?lib(32|64)?\// {print $1, $3}' \
        | while read -r library_name library_path; do
            cp -L "$library_path" "$STAGED/programs/lib/$library_name" || exit 1
        done || { echo "could not copy the libraries of $SPC_NUPLAN_SERVER"; exit 1; }
    server_name=$(basename "$SPC_NUPLAN_SERVER")
    printf "#!/bin/sh\nLD_LIBRARY_PATH='%s' exec '%s' \"\$@\"\n" "$STAGED/programs/lib" "$STAGED/programs/copy/$server_name" \
        > "$STAGED/programs/$server_name" && chmod +x "$STAGED/programs/$server_name" || exit 1
    export NUPLAN_SERVER_BINARY=$STAGED/programs/$server_name
    NUPLAN_MAPS_ROOT=$STAGED/maps
    CITY_BIN_SOURCE_DIR=$CITY_BIN_DIR
    CITY_BIN_DIR=$STAGED/city_bins
    CKPT=$STAGED/run/$(basename "$CKPT")
    echo "staged in $STAGED ($(du -sh "$STAGED" | cut -f1)) in $((SECONDS - stage_start)) s"
fi
echo "Evaluating checkpoint: $CKPT"
export NUPLAN_DATA_ROOT NUPLAN_MAPS_ROOT NUPLAN_EXP_ROOT NUPLAN_DEVKIT_ROOT
mkdir -p "$NUPLAN_EXP_ROOT"
# this checkout's planner first: cosim/ holds nuplan_planner.py and server_link.py; nothing of opengigaflow is imported
export PYTHONPATH=$PD/cosim:$CARL_DEVKIT_ROOT:$NUPLAN_DEVKIT_ROOT${PYTHONPATH:+:$PYTHONPATH}
cd "$PD" || exit 1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
OBS_HTML=$COSIM_OBS_HTML
[ "$OBS_HTML" = "1" ] && OBS_HTML=all
# the planner's settings and the shadow env's overrides: variable, its tag in the folder's name, its Hydra key
PLANNER_KEY=planner.opengigaflow_planner
ABLATION_TAG=""
EXTRA_ARGS=()
# (in the order of the folder tags since before 2026-11-24, so a run's folder keeps its name)
for override in SLIDING_GOAL_WINDOW:slide:sliding_goal_window STARTUP_JERK_CAP_SECONDS:jsec:startup_jerk_cap_seconds \
    STARTUP_ACCEL_JERK_CAP:jacc:startup_accel_jerk_cap_mps3 STARTUP_BRAKE_JERK_CAP:jbrk:startup_brake_jerk_cap_mps3 \
    VRU_SIZE_PAD_M:vrupad:vru_size_pad_m OBS_SLOTS_PARTNERS_N:slots:env_overrides.obs_slots_partners_n \
    EVAL_PERCEIVED_SIZE_MARGIN_M:margin:env_overrides.eval_perceived_size_margin_m \
    REWARD_OVERSPEED:overspeed:env_overrides.reward_overspeed \
    LANE_WIDTH_CLIP_MIN_M:lanewmin:env_overrides.obs_lane_width_clip_min_m \
    LANE_WIDTH_CLIP_MAX_M:lanewmax:env_overrides.obs_lane_width_clip_max_m \
    BICYCLE_MIN_SPEED_MPS:vmin:bicycle_min_speed_mps BICYCLE_CENTER_ACCEL_CAP:centercap:bicycle_center_accel_cap \
    BICYCLE_CENTER_ACCEL_CAP_MARGIN:centercapmargin:bicycle_center_accel_cap_margin \
    STANDSTILL_JERK_DEADBAND:deadband:env_overrides.eval_standstill_jerk_deadband_mps3; do
    IFS=: read -r override_name override_tag override_key <<< "$override"
    [ -n "${!override_name:-}" ] || continue
    ABLATION_TAG="${ABLATION_TAG}_${override_tag}${!override_name}"
    case "$override_key" in env_overrides.*) prefix="++" ;; *) prefix="" ;; esac
    EXTRA_ARGS+=("${prefix}$PLANNER_KEY.$override_key=${!override_name}")
done
# results: the model's own eval folder, next to the OpenGigaFlow benchmark evals (overview.csv, scenarios.csv, obs_html/, simulation_log/, details/)
GROUP=$RUN_DIR/eval/nuplan_val14${CHALLENGE_TAG}${ABLATION_TAG}${EVAL_TAG}_$(date +%Y%m%d_%H%M%S)_${SLURM_JOB_ID:-local}
name_result_folder "$GROUP"
EXTRA_ARGS+=("$PLANNER_KEY.city_bin_dir=$CITY_BIN_DIR")
[ "$OBS_HTML" != "0" ] && EXTRA_ARGS+=("$PLANNER_KEY.obs_html_dir=$GROUP/obs_html" "$PLANNER_KEY.obs_html_render=false")
# the workers name their worker count differently, and the sequential one has none
EXTRA_ARGS+=("worker=$WORKER")
case "$WORKER" in
    forked_pool) [ -n "$THREADS_PER_NODE" ] && EXTRA_ARGS+=("worker.max_workers=$THREADS_PER_NODE") ;;
    ray_distributed) [ -n "$THREADS_PER_NODE" ] && EXTRA_ARGS+=("worker.threads_per_node=$THREADS_PER_NODE") ;;
    sequential) ;;
esac
[ -n "${LIMIT_TOTAL_SCENARIOS:-}" ] && EXTRA_ARGS+=("scenario_filter.limit_total_scenarios=$LIMIT_TOTAL_SCENARIOS")
[ -n "${SCENARIO_TOKENS:-}" ] && EXTRA_ARGS+=("scenario_filter.scenario_tokens=$SCENARIO_TOKENS")
[ -n "${EXTRA_HYDRA:-}" ] && EXTRA_ARGS+=($EXTRA_HYDRA)

# The planner must come from this checkout, and it loads nothing of opengigaflow (no torch, no simulator binding).
IMPORTED_PLANNER=$("$PY" -c "import nuplan_planner, server_link; print(nuplan_planner.__file__); print(server_link.__file__)") \
    || { echo "ERROR: planner import failed (see traceback above)"; exit 1; }
for imported in $IMPORTED_PLANNER; do
    case "$imported" in
        "$PD"/cosim/*) echo "planner: $imported" ;;
        *) echo "ERROR: planner module imported from '$imported', expected $PD/cosim"; exit 1 ;;
    esac
done
"$PY" "$PD/scripts/check_import_origin.py" "$PD" nuplan_planner || exit 1

declare -A STATUS
# no metric_summary_callback: it crashes on read-only pyarrow arrays and would skip csv_main_callback (the results)
for CHALLENGE in $CHALLENGES; do
    echo "[eval_nuplan] challenge=$CHALLENGE split=$SPLIT group=$GROUP"
    "$PY" "$NUPLAN_DEVKIT_ROOT/nuplan/planning/script/run_simulation.py" \
        +simulation=$CHALLENGE \
        scenario_builder=nuplan \
        scenario_builder.data_root="$DB_DIR" \
        scenario_filter=$SPLIT \
        planner=opengigaflow_planner \
        $PLANNER_KEY.checkpoint_path="$CKPT" \
        callback="$CALLBACKS" \
        main_callback="[time_callback, metric_file_callback, metric_aggregator_callback, csv_main_callback]" \
        hydra.searchpath="[file://$PD/cosim/nuplan_config, pkg://carl_nuplan.planning.script.config.common, pkg://carl_nuplan.planning.script.config.simulation, pkg://nuplan.planning.script.config.common, pkg://nuplan.planning.script.experiments]" \
        group="$GROUP" \
        "${EXTRA_ARGS[@]}"
    STATUS[$CHALLENGE]=$?
    echo "[eval_nuplan] $CHALLENGE exit ${STATUS[$CHALLENGE]}"
done

# An origin that a server worked out for a copied city bin (a bin whose origin was not cached: the server writes it
# next to the bin) goes back next to the bin it was copied from, where the next job finds it.
if [ -n "$STAGE_DIR" ]; then
    for staged_origin in "$CITY_BIN_DIR"/nuplan__*.origin.json; do
        [ -f "$staged_origin" ] || continue
        kept_origin=$CITY_BIN_SOURCE_DIR/$(basename "$staged_origin")
        cmp -s "$staged_origin" "$kept_origin" && continue
        { cp -p "$staged_origin" "$kept_origin.incoming" && mv -f "$kept_origin.incoming" "$kept_origin"; } 2>/dev/null \
            || echo "the origin $(basename "$staged_origin") is not kept: $CITY_BIN_SOURCE_DIR cannot be written"
    done
fi

render_pages() {  # the reference's render_obs_html.py arguments: its parquet reading in Python, the pages in C++
    "$PY" "$PD/scripts/eval/nuplan_page_data.py" "$GROUP" && "$SPC_COSIM_PAGES" --nuplan "$GROUP" "$@"
}
if [ "$OBS_HTML" = "all" ]; then
    render_pages --max-score 1.01
elif [ "$OBS_HTML" = "failures" ]; then
    render_pages --max-score "${COSIM_OBS_HTML_MAX_SCORE:-0.9}" --prune
elif [ "$OBS_HTML" = "infractions" ]; then
    render_pages --max-score 0 --prune \
        --metric no_ego_at_fault_collisions --metric drivable_area_compliance \
        --metric driving_direction_compliance --metric ego_is_making_progress
fi
TIDY_KEEP=$OBS_HTML
[ "$OBS_HTML" = "0" ] && TIDY_KEEP=infractions
if [ "${TIDY:-1}" = "1" ]; then
    "$PY" "$PD/scripts/eval/tidy_nuplan_run.py" "$GROUP" \
        --keep "$TIDY_KEEP" --max-score "${COSIM_OBS_HTML_MAX_SCORE:-0.9}" \
        || echo "tidy failed (results above are unaffected)"
fi
echo "=========== SUMMARY ==========="
RUNNER_STATUS=0
# With the databases copied by a list, a log missing from it would show only as fewer scenarios: count them
if [ -n "$EXPECTED_SCENARIOS" ]; then
    scenario_table=$(find "$GROUP" -name scenarios.csv 2>/dev/null | head -n 1)
    scenario_rows=$([ -n "$scenario_table" ] && tail -n +2 "$scenario_table" | wc -l)
    if [ "${scenario_rows:-0}" != "$EXPECTED_SCENARIOS" ]; then
        echo "FAIL  ${scenario_rows:-no} scenarios in ${scenario_table:-a scenarios.csv that is missing}, $SPLIT has" \
             "$EXPECTED_SCENARIOS (cosim/nuplan_${SPLIT}_logs.txt: is a log of the split missing from the list?)"
        RUNNER_STATUS=1
    fi
fi
for c in "${!STATUS[@]}"; do
    if [ "${STATUS[$c]}" -eq 0 ]; then s=PASS; else s="FAIL(${STATUS[$c]})"; RUNNER_STATUS=1; fi
    echo "$s  $c"
done
echo "group -> $GROUP"
[ -f "$GROUP/obs_html/index.html" ] && echo "obs replays -> $GROUP/obs_html/index.html"
[ -f "$GROUP/overview.csv" ] && echo "overview -> $GROUP/overview.csv"

# the job's own log next to the results
JOB_LOGS=(experiments/logs/*_"${SLURM_JOB_ID:-none}".out experiments/logs/*_"${SLURM_JOB_ID:-none}".err)
for job_log in "${JOB_LOGS[@]}"; do
    [ -f "$job_log" ] && [ -d "$GROUP/details" ] && cp "$job_log" "$GROUP/details/"
done
exit $RUNNER_STATUS
