#!/bin/bash
##SBATCH --partition <partition>         # site-specific options: uncomment and set, or pass them to sbatch
#SBATCH --job-name eval_alpasim
#SBATCH --ntasks 1
#SBATCH --nodes 1
#SBATCH --time 1-00:00
#SBATCH --gres gpu:8
#SBATCH --mem=400G
#SBATCH --cpus-per-task 96
#SBATCH --output experiments/logs/alpasim_%j.out
#SBATCH --error experiments/logs/alpasim_%j.err
# AlpaSim closed-loop eval of a run of this repository's trainer on NuRec scenes. Not in the reference, whose
# scripts/kesai/7_eval_alpasim.sh ran alpasim-training's host and teacher (replaced here on 2026-11-24, user's decision):
# AlpaSim's own wizard ($ALPASIM_ROOT and its .venv) starts AlpaSim's services in containers inside this job (enroot,
# or pyxis job steps) and serves its runtime; spc_alpasim (src/cosim/alpasim_grpc.hpp of the repository) serves the
# driver on localhost, the run's network on the CPU driving the ego in a shadow env of each scene's bin (the port of
# alpasim-training's teacher, bit for bit: tests/cosim/test_alpasim_driver), submits the scenes in batches and has
# AlpaSim's own aggregation score them, as alpasim-training's closed_loop_evaluation.py did.
# Two protocols (PROTOCOL): 441, the AlpaSim challenge's validation split, which the released opengigaflow v1.0.0
# weights were evaluated with (2026-12-04; the default since 2026-12-15), and 405, this repository's evaluations from
# 2026-11-24 to 2026-12-14 (section 1.2's numbers).
# Results in $RUN_DIR/eval/alpasim<tags>_<date>_<job>: results.txt (the official score, AlpaSim's distance between
# incidents, every metric's mean), run_info.txt, obs_html/ (replay pages), details/ (logs, per-scene scores and
# metrics, after scripts/eval/tidy_alpasim_run.py).
# Submit from the checkout root, once experiments/logs exists: RUN_DIR=<run> sbatch scripts/slurm/eval_alpasim.sh
# Settings, from the environment (default):
#   RUN_DIR                the training run (final_model.safetensors, config.yaml, config_full.yaml); required
#   ALPASIM_ROOT           AlpaSim's checkout (the fork with the actor states and the direct control), its .venv
#                          synced; only read
#   PROTOCOL (441)         which evaluation; it sets the defaults of SCENE_LIST, SCENE_CHECKS and GOAL_MODE, and BINS
#                          and USDZ_DIR must hold its scenes:
#                          405  the held-out scenes of $PD/cosim/alpasim_eval_405.txt that passed the conversion
#                               checks (400 with the eval405_130kmh_ndshoulders bins), the teacher of alpasim-training
#                               3b8a0b0 with goals every 5 s of the logged drive (GOAL_MODE gt_time:5); results in
#                               alpasim_<date>_<job>. The default until 2026-12-15
#                          441  every scene of $PD/cosim/alpasim_eval_441.txt (the AlpaSim challenge's validation
#                               split nurec_curated_val), the teacher of alpasim-training 2469b83, which takes its
#                               goals from AlpaSim's route (GOAL_MODE alpasim_route), the bins built with stop marks
#                               (bins_2202_130kmh_ndshoulders_stopmark); results in alpasim_p441_<date>_<job>. The
#                               default since 2026-12-15
#   BINS                   the scenes' converted bins and scene_manifest.jsonl (alpasim-training's converter); read
#   USDZ_DIR               the NuRec scenes; read
#   USDZ_LINKS (refuse)    refuse: the scenes must be real files (a link dangles inside the renderer's container,
#                          which sees only USDZ_DIR) | mounted: links are fine, their targets lie under the same
#                          path inside the containers (a site that mounts the scenes' file system into every one)
#   CONTAINER_RUNTIME      enroot (containers in this job) | pyxis (job steps)
#   SQSH_DIR, FUSE_DIR     the base and renderer images as .sqsh; the wizard's FUSE tools (enroot), a copy that the
#                          wizard's own test calls complete (scripts/eval/alpasim_fuse_tools_ready.py); both read
#   SCENE_LIST             the scenes to run, one id per line (the protocol's list; empty: the bins' manifest)
#   SCENE_CHECKS           require: only scenes that passed the conversion checks, a listed scene that did not is
#                          left out (protocol 405) | ignore: every scene, a listed scene without bin is an error
#                          (protocol 441: the released weights' evaluation ran all 441, 12 of them fail a check)
#   N_SCENES (0)           only the first n scenes (0: all)
#   TOPOLOGY               empty: from the job's GPUs (8 -> 8gpu_64rollouts, 2 -> 2gpu, 1 -> 1gpu)
#   GOAL_MODE (the protocol's), GOAL_RADIUS_M (2), VRU_SIZE_PAD_M (0.8), PARTNER_SPLIT_LENGTH_M (7)
#                          the driver's settings, the reference evaluations' (alpasim-training's teacher options).
#                          With GOAL_MODE alpasim_route AlpaSim sends its route from 40 m ahead
#                          (route_start_offset_m, as the reference's wizard call since 2469b83): the route's first
#                          point is the teacher's first goal
#   CORRECT_COMMANDS (0)   1: the driver's commands cancel the understeer and the lags of AlpaSim's car, so that it drives
#                          what the policy's car would (src/cosim/alpasim_driver.hpp, alpasim_correct_command); not in the
#                          reference; result folder tagged _corrected. Our site script sets it (scripts/kesai/
#                          7_eval_alpasim.sh), and a run's AlpaSim number on wandb is the one with it
#   OBS_REPLAY (imperfect) replay pages in $OUT/obs_html: imperfect (score < 1) | failed | all | 0 (none)
#   RENDERER (1)           1: AlpaSim's NRE 3DGS renderer with the three cameras, the protocol of every score so far |
#                          0: AlpaSim's headless rollouts, no renderer and no camera (the teacher never looks at the
#                          cameras; a skipped renderer offers none and the runtime refuses a rollout that declares
#                          one), the renderer's GPUs for physics and trafficsim, result folder tagged _headless. The
#                          policy then starts at the recording's trajectory start, not at the end of the first camera
#                          frame. AlpaSim b04a6ad cannot score such a rollout: its first step logs the actors' poses
#                          twice at that one time and its scorer refuses the repeated timestamp (job 13652; eval/
#                          README.md, "AlpaSim without its renderer")
#   CAM_W, CAM_H (640, 360) the cameras AlpaSim declares with RENDERER=1 (16:9)
#   STAGE_DIR              node-local folder (the kesai script: /dev/shm) for staging container .sqsh image(s),
#                          AlpaSim's src/ and plugins/, FUSE tools, bins, model, spc_alpasim + its non-system shared
#                          libraries, and (with RENDERER=0 when space allows) the selected .usdz scenes stripped of
#                          3DGS renderer blobs; removed on exit. Empty: read everything where it is
#   SIM_TIMEOUT_S (3600)   per batch of scenes
#   ALPASIM_LOG_LEVEL (WARNING), PROMETHEUS (0)
#   KEEP_ROLLOUT_LOGS (none) rollout.asl per scene (~36 MB): all | imperfect | failed | none (never written)
#   SPC_ALPASIM            the program; default: the repository's build, made or brought up to date here
#                          (scripts/slurm/build_spc_program.sh; needs tools/setup_toolchain.sh grpc)
#   SPC_COSIM_PAGES        the replay pages' renderer (spc_cosim_pages --alpasim: the reference's
#                          render_alpasim_obs_html.py in C++, after scripts/eval/alpasim_page_data.py read AlpaSim's
#                          parquet metrics with AlpaSim's Python); default: the repository's build, as SPC_ALPASIM
# Writes outside the run's eval folder and this checkout only node-local scratch: AlpaSim's checkout, its .venv, the
# fuse tools, the images and the scenes are only read (Python writes no bytecode; the containers mount AlpaSim's src/
# and plugins/ and the scenes read-only), the wizard's Hydra output is pointed into the run and the wizard runs in the
# run's wizard folder (its config check is a Hydra subprocess without our run.dir, whose outputs/<date>/<time> lands
# in the working folder: AlpaSim's checkout up to job 10787), its scene cache is the scenes' folder, which it only
# reads with local scenes, its Prometheus file discovery is off (it would delete other runs' files), enroot's data and
# cache folders follow HOME
# (the job home in this checkout, cluster_env.sh); /tmp/alpasim-enroot-runtime-<job> on the node is the wizard's
# runtime folder, which it removes when the runtime shuts down at the end.
set -u
source scripts/slurm/job_env.sh || exit 1
# a submission from an array job inherits SLURM_ARRAY_*: the wizard would split the scenes and skip the aggregation
unset SLURM_ARRAY_TASK_COUNT SLURM_ARRAY_TASK_ID SLURM_ARRAY_TASK_MIN SLURM_ARRAY_TASK_MAX SLURM_ARRAY_JOB_ID

RUN_DIR=${RUN_DIR:?set RUN_DIR to the run directory}
case "$RUN_DIR" in /*) ;; *) RUN_DIR=$PD/$RUN_DIR ;; esac
ALPASIM_ROOT=${ALPASIM_ROOT:-/path/to/alpasim}
PROTOCOL=${PROTOCOL:-441}
case "$PROTOCOL" in
    405) PROTOCOL_LIST=$PD/cosim/alpasim_eval_405.txt; PROTOCOL_CHECKS=require; PROTOCOL_GOAL_MODE=gt_time:5
         PROTOCOL_BINS=/path/to/nurec/bins/eval405_130kmh_ndshoulders ;;
    441) PROTOCOL_LIST=$PD/cosim/alpasim_eval_441.txt; PROTOCOL_CHECKS=ignore; PROTOCOL_GOAL_MODE=alpasim_route
         PROTOCOL_BINS=/path/to/nurec/bins/bins_2202_130kmh_ndshoulders_stopmark ;;
    *) echo "PROTOCOL must be 405 or 441, got $PROTOCOL"; exit 1 ;;
esac
BINS=${BINS:-$PROTOCOL_BINS}
USDZ_DIR=${USDZ_DIR:-/path/to/nurec/usdz}
USDZ_LINKS=${USDZ_LINKS:-refuse}
SQSH_DIR=${SQSH_DIR:-/path/to/nurec/sqsh}
FUSE_DIR=${FUSE_DIR:-/path/to/alpasim-fuse-tools}
CONTAINER_RUNTIME=${CONTAINER_RUNTIME:-enroot}
SCENE_LIST=${SCENE_LIST-$PROTOCOL_LIST}
SCENE_CHECKS=${SCENE_CHECKS:-$PROTOCOL_CHECKS}
N_SCENES=${N_SCENES:-0}
TOPOLOGY=${TOPOLOGY:-}
GOAL_MODE=${GOAL_MODE:-$PROTOCOL_GOAL_MODE}
GOAL_RADIUS_M=${GOAL_RADIUS_M:-2}             # the radius Damiano's reference evals use; the teacher's gt_time default is 6
VRU_SIZE_PAD_M=${VRU_SIZE_PAD_M:-0.8}         # added to the length and width of every pedestrian and two-wheeler box
PARTNER_SPLIT_LENGTH_M=${PARTNER_SPLIT_LENGTH_M:-7}  # longer actors reach the driver as touching pieces (training max 7 m)
CORRECT_COMMANDS=${CORRECT_COMMANDS:-0}       # 1: commands that make AlpaSim's car drive what the policy's car would
OBS_REPLAY=${OBS_REPLAY:-imperfect}
RENDERER=${RENDERER:-1}
CAM_W=${CAM_W:-640}
CAM_H=${CAM_H:-360}
STAGE_DIR=${STAGE_DIR:-}
SIM_TIMEOUT_S=${SIM_TIMEOUT_S:-3600}
ALPASIM_LOG_LEVEL=${ALPASIM_LOG_LEVEL:-WARNING}
PROMETHEUS=${PROMETHEUS:-0}
KEEP_ROLLOUT_LOGS=${KEEP_ROLLOUT_LOGS:-none}
FORCE_GT_DURATION_US=1700000   # alpasim-training's GlobalConfig: the force-GT phase before the driver takes over
CONTROL_TIMESTEP_US=100000
STARTUP_TIMEOUT_S=1200         # the wizard until its runtime answers

CKPT=$RUN_DIR/final_model.safetensors
case "$KEEP_ROLLOUT_LOGS" in all|imperfect|failed|none) ;; *) echo "KEEP_ROLLOUT_LOGS must be all, imperfect, failed or none, got $KEEP_ROLLOUT_LOGS"; exit 1 ;; esac
case "$SCENE_CHECKS" in require|ignore) ;; *) echo "SCENE_CHECKS must be require or ignore, got $SCENE_CHECKS"; exit 1 ;; esac
case "$USDZ_LINKS" in refuse|mounted) ;; *) echo "USDZ_LINKS must be refuse or mounted, got $USDZ_LINKS"; exit 1 ;; esac
case "$RENDERER" in 0|1) ;; *) echo "RENDERER must be 0 or 1, got $RENDERER"; exit 1 ;; esac
case "$OBS_REPLAY" in 1) OBS_REPLAY=imperfect ;; 0|imperfect|failed|all) ;; *) echo "OBS_REPLAY must be 0, 1, imperfect, failed or all, got $OBS_REPLAY"; exit 1 ;; esac
case "$CONTAINER_RUNTIME" in
    enroot) RUNTIME_TOOLS="enroot /usr/bin/fusermount"; WIZARD_RUN_METHOD=SLURM_ENROOT ;;  # fusermount: the wizard's fusermount3 points at it
    pyxis) RUNTIME_TOOLS="srun"; WIZARD_RUN_METHOD=SLURM ;;
    *) echo "CONTAINER_RUNTIME must be enroot or pyxis, got $CONTAINER_RUNTIME (the reference's docker path is not ported)"; exit 1 ;;
esac
AS_PY=$ALPASIM_ROOT/.venv/bin/python
for path in "$CKPT" "$RUN_DIR/config.yaml" "$AS_PY" "$ALPASIM_ROOT/pyproject.toml" "$BINS/scene_manifest.jsonl" "$USDZ_DIR" \
    ${SCENE_LIST:+"$SCENE_LIST"}; do
    [ -r "$path" ] || { echo "missing or not readable: $path"; exit 1; }
done
if [ "$USDZ_LINKS" = refuse ]; then
    [ -z "$(find "$USDZ_DIR" -type l -print -quit)" ] \
        || { echo "$USDZ_DIR holds symlinks, which dangle inside the renderer container; point USDZ_DIR at the real" \
                  "files (or USDZ_LINKS=mounted where the containers see the links' targets)"; exit 1; }
else  # the links' targets are the site's to mount; here only that none is broken (find -L: a link it cannot follow)
    BROKEN_LINK=$(find -L "$USDZ_DIR" -type l -print -quit)
    [ -z "$BROKEN_LINK" ] || { echo "$USDZ_DIR holds a link without target: $BROKEN_LINK"; exit 1; }
fi
for tool in $RUNTIME_TOOLS nvidia-smi; do
    command -v "$tool" > /dev/null || { echo "missing tool: $tool"; exit 1; }
done
[ "$CONTAINER_RUNTIME" != pyxis ] || srun --help 2>&1 | grep -q -- --container-image \
    || { echo "srun has no --container-image option: pyxis is not installed on $(hostname)"; exit 1; }
if [ "$CONTAINER_RUNTIME" = enroot ]; then  # the wizard's own test: with less than the copy its manifest describes,
    # it downloads into FUSE_DIR and leaves a lock file there
    "$AS_PY" -B "$PD/scripts/eval/alpasim_fuse_tools_ready.py" "$FUSE_DIR" || { echo "$FUSE_DIR is no complete copy of" \
        "the FUSE tools this AlpaSim expects (the wizard would download into it): point FUSE_DIR at one"; exit 1; }
fi
NUM_GPUS=$(nvidia-smi -L | grep -c "^GPU")  # SLURM shows the job only its own GPUs
if [ -z "$TOPOLOGY" ]; then
    case "$NUM_GPUS" in
        8) TOPOLOGY=8gpu_64rollouts ;;
        2) TOPOLOGY=2gpu ;;
        1) TOPOLOGY=1gpu ;;
        *) echo "no topology for $NUM_GPUS GPUs: request 8, 2 or 1 (--gres) or set TOPOLOGY"; exit 1 ;;
    esac
fi
TOPOLOGY_SKIP_ARGS=()
case "$TOPOLOGY" in
    8gpu*)
        [ "$NUM_GPUS" -eq 8 ] || { echo "$TOPOLOGY pins its services to GPUs 0-7 and needs all 8, got $NUM_GPUS"; exit 1; }
        PARALLEL=64
        if [ "$RENDERER" = 0 ] && [ "$TOPOLOGY" = 8gpu_64rollouts ]; then
            PARALLEL=128
            TOPOLOGY_SKIP_ARGS=(
                "services.physics.gpus=[0,1,2,3,4,5,6,7]"
                "services.trafficsim.gpus=[0,1,2,3,4,5,6,7]"
                services.controller.replicas_per_container=32
                runtime.nr_workers=16
            )
        fi ;;
    2gpu)
        PARALLEL=12
        if [ "$RENDERER" = 0 ]; then
            PARALLEL=32
            TOPOLOGY_SKIP_ARGS=(
                services.physics.replicas_per_container=4
                runtime.endpoints.physics.n_concurrent_rollouts=4
                trafficsim.server.max_workers=16
                runtime.endpoints.trafficsim.n_concurrent_rollouts=16
                services.controller.replicas_per_container=8
                runtime.endpoints.controller.n_concurrent_rollouts=4
                runtime.nr_workers=8
            )
        fi ;;
    1gpu)
        PARALLEL=4
        if [ "$RENDERER" = 0 ]; then
            PARALLEL=16
            TOPOLOGY_SKIP_ARGS=(
                services.physics.replicas_per_container=4
                trafficsim.server.max_workers=16
                runtime.endpoints.trafficsim.n_concurrent_rollouts=16
                services.controller.replicas_per_container=4
                runtime.nr_workers=4
            )
        fi ;;
    *) PARALLEL=4 ;;
esac
ALPASIM_VERSION=$(grep -m1 '^version' "$ALPASIM_ROOT/pyproject.toml" | sed -E 's/.*"(.*)".*/\1/')
BASE_TAG=alpasim-base:$ALPASIM_VERSION
REQUIRED_IMAGES=("$BASE_TAG")
if [ "$RENDERER" = 1 ]; then
    NRE_TAG=$(grep -m1 -oE 'nvcr.io/nvidia/nre/[^[:space:]"]+' "$ALPASIM_ROOT/src/wizard/configs/base_config.yaml")
    [ -n "$NRE_TAG" ] || { echo "no NRE renderer image in $ALPASIM_ROOT/src/wizard/configs/base_config.yaml"; exit 1; }
    REQUIRED_IMAGES+=("$NRE_TAG")
fi
REQUIRED_SQSH=()
for image in "${REQUIRED_IMAGES[@]}"; do  # present images are only read; a missing one the wizard would import
    sqsh=$SQSH_DIR/$(basename "$image" | sed 's/[:-]/_/g').sqsh
    [ -r "$sqsh" ] || { echo "missing image $sqsh (enroot import -o $sqsh docker://$image, as the site script describes)"; exit 1; }
    REQUIRED_SQSH+=("$sqsh")
done
if [ -z "${SPC_ALPASIM:-}" ]; then
    SPC_ALPASIM=$(bash "$PD/scripts/slurm/build_spc_program.sh" spc_alpasim | tail -n 1) || exit 1
fi
[ -x "$SPC_ALPASIM" ] || { echo "no program at SPC_ALPASIM=$SPC_ALPASIM"; exit 1; }
echo "Evaluating checkpoint: $CKPT"

# results in the model's own eval folder, alpasim_<date>_<job> plus a tag for every setting that differs from the
# above: the protocol (405 has none, as while it was the default, so that a folder's name keeps saying what it holds;
# 441's is _p441), then what differs from the protocol's
FOLDER_TAG=$([ "$PROTOCOL" = 405 ] || echo "_p$PROTOCOL")
FOLDER_TAG=$FOLDER_TAG$([ "$GOAL_MODE" = "$PROTOCOL_GOAL_MODE" ] || echo "_${GOAL_MODE//:/}")$([ "$GOAL_RADIUS_M" = "2" ] || echo "_r$GOAL_RADIUS_M")
FOLDER_TAG=$FOLDER_TAG$([ "$VRU_SIZE_PAD_M" = "0.8" ] || echo "_vrupad$VRU_SIZE_PAD_M")$([ "$PARTNER_SPLIT_LENGTH_M" = "7" ] || echo "_split$PARTNER_SPLIT_LENGTH_M")
FOLDER_TAG=$FOLDER_TAG$([ "$CORRECT_COMMANDS" = "0" ] || echo "_corrected")
FOLDER_TAG=$FOLDER_TAG$([ "$RENDERER" = "1" ] || echo "_headless")
OUT=$RUN_DIR/eval/alpasim${FOLDER_TAG}_$(date +%Y%m%d_%H%M%S)_${SLURM_JOB_ID:-local}
ALPAGYM=$OUT/alpagym          # the reference's layout (alpasim-training's run dir), which tidy_alpasim_run.py tidies
WIZ=$ALPAGYM/alpasim/wizard_0
mkdir -p "$WIZ/configs/cameras" "$ALPAGYM/logs" || exit 1
# the scenes: the manifest's (those that passed its checks, with SCENE_CHECKS=require), of them the list's, the first
# N_SCENES
"$SPC_ALPASIM" select --bins "$BINS" ${SCENE_LIST:+--scene-list "$SCENE_LIST"} --n-scenes "$N_SCENES" \
    --checks "$SCENE_CHECKS" > "$OUT/scenes.txt" || { echo "scene selection failed"; exit 1; }
mapfile -t SCENES < "$OUT/scenes.txt"
[ ${#SCENES[@]} -gt 0 ] || { echo "no scenes to evaluate"; exit 1; }
if [ "$RENDERER" = 0 ]; then
    "$SPC_ALPASIM" cameras --out "$WIZ/configs/cameras/student.yaml" --headless 1 || exit 1
else
    "$SPC_ALPASIM" cameras --out "$WIZ/configs/cameras/student.yaml" --width "$CAM_W" --height "$CAM_H" --render-video 0 || exit 1
fi
{
    echo "checkpoint $CKPT"; echo "scenes ${#SCENES[@]}"; echo "n_scenes $N_SCENES"; echo "topology $TOPOLOGY parallel $PARALLEL goal_mode $GOAL_MODE goal_radius_m $GOAL_RADIUS_M"
    echo "protocol $PROTOCOL"; echo "bins $BINS"; echo "scene_list ${SCENE_LIST:-none}"; echo "scene_checks $SCENE_CHECKS"
    echo "vru_size_pad_m $VRU_SIZE_PAD_M"; echo "correct_commands $CORRECT_COMMANDS"
    echo "partner_split_length_m $PARTNER_SPLIT_LENGTH_M"
    echo "renderer $RENDERER"
    echo "container_runtime $CONTAINER_RUNTIME"
    echo "driver $SPC_ALPASIM"
    for repo in "$PD" "$ALPASIM_ROOT"; do
        echo "git $repo $(git -C "$repo" rev-parse --short HEAD 2>/dev/null) $(git -C "$repo" diff --quiet 2>/dev/null || echo dirty)"
    done
} > "$OUT/run_info.txt"
echo "Results -> $OUT"
name_result_folder "$OUT"

# own port window per job (100 ports; the 8-GPU topology takes 86), so evaluations sharing a node never meet, and one
# whose every port binds: AlpaSim's own port test misses a port held on another address (scripts/eval/alpasim_port_window.py)
BASEPORT=$("$AS_PY" -B "$PD/scripts/eval/alpasim_port_window.py" "${SLURM_JOB_ID:-$$}") \
    || { echo "no free AlpaSim port window on $(hostname) (scripts/eval/alpasim_port_window.py)"; exit 1; }
echo "AlpaSim ports from $BASEPORT"
WIZARD_PID=
STAGED=
cleanup() {
    # the wizard ends its services when its runtime shuts down; this is for an interrupted job
    if [ -n "$WIZARD_PID" ] && kill -0 "$WIZARD_PID" 2>/dev/null; then
        kill -TERM -- "-$WIZARD_PID" 2>/dev/null; sleep 10; kill -KILL -- "-$WIZARD_PID" 2>/dev/null
    fi
    case "$CONTAINER_RUNTIME" in
        enroot)  # this job's containers only
            for pid in $(scontrol listpids "${SLURM_JOB_ID:-0}" 2>/dev/null | awk 'NR > 1 {print $1}'); do
                # 2>/dev/null first: a process that has ended has no cmdline, and the shell reports the failed < there
                tr '\0' ' ' 2>/dev/null < "/proc/$pid/cmdline" | grep -q "enroot start --rw" && kill -TERM "$pid" 2>/dev/null
            done
            ;;
        pyxis)
            squeue -h -s -j "${SLURM_JOB_ID:-0}" -o "%i %j" 2>/dev/null | while read -r step_id step_name; do
                case "$step_name" in alpasim-*) scancel --signal=TERM "$step_id" > /dev/null 2>&1 ;; esac
            done
            ;;
    esac
    if [ -n "$STAGED" ]; then
        rm -rf "$STAGED"
        STAGED=
    fi
}
trap cleanup EXIT
trap 'exit 143' TERM INT HUP

USDZ_REAL=$(realpath "$USDZ_DIR")
EVAL_SQSH_DIR=$SQSH_DIR
EVAL_FUSE_DIR=$FUSE_DIR
EVAL_ALPASIM_SRC=$ALPASIM_ROOT/src
EVAL_ALPASIM_PLUGINS=$ALPASIM_ROOT/plugins
EVAL_BINS=$BINS
EVAL_CKPT=$CKPT
EVAL_SPC_ALPASIM=$SPC_ALPASIM
if [ -n "$STAGE_DIR" ]; then
    mkdir -p "$STAGE_DIR" && STAGED=$(mktemp -d "$STAGE_DIR/spc_alpasim.XXXXXX") \
        || { echo "could not make a folder in STAGE_DIR=$STAGE_DIR"; exit 1; }
    stage_start=$SECONDS
    stage_needed_kb=$(du -skL "${REQUIRED_SQSH[@]}" "$BINS" "$CKPT" 2>/dev/null | awk '{s += $1} END {print s + 0}')
    stage_headroom_kb=$([ "$stage_needed_kb" -gt 1048576 ] && echo 16777216 || echo 0)
    stage_free_kb=$(df -Pk "$STAGED" | awk 'NR == 2 {print $4}')
    if [ "${stage_free_kb:-0}" -ge "$((stage_needed_kb + stage_headroom_kb))" ]; then
        mkdir -p "$STAGED/sqsh" "$STAGED/alpasim" "$STAGED/bins" "$STAGED/run" "$STAGED/programs/copy" "$STAGED/programs/lib" || exit 1
        for sqsh in "${REQUIRED_SQSH[@]}"; do cp -L "$sqsh" "$STAGED/sqsh/$(basename "$sqsh")" || exit 1; done
        cp -r "$ALPASIM_ROOT/src" "$STAGED/alpasim/src" || exit 1
        cp -r "$ALPASIM_ROOT/plugins" "$STAGED/alpasim/plugins" || exit 1
        if [ "$CONTAINER_RUNTIME" = enroot ]; then
            cp -r "$FUSE_DIR" "$STAGED/fuse" || exit 1
            EVAL_FUSE_DIR=$STAGED/fuse
        fi
        cp -rL "$BINS"/. "$STAGED/bins/" || exit 1
        cp -p "$CKPT" "$STAGED/run/" || exit 1
        for run_settings in config_full.yaml config.yaml; do
            [ ! -f "$RUN_DIR/$run_settings" ] || cp -p "$RUN_DIR/$run_settings" "$STAGED/run/" || exit 1
        done
        cp -p "$SPC_ALPASIM" "$STAGED/programs/copy/" || exit 1
        ldd "$SPC_ALPASIM" 2>/dev/null | awk '$2 == "=>" && $3 ~ /^\// && $3 !~ /^\/(usr\/)?lib(32|64)?\// {print $1, $3}' \
            | while read -r library_name library_path; do
                cp -L "$library_path" "$STAGED/programs/lib/$library_name" || exit 1
            done || { echo "could not copy the libraries of $SPC_ALPASIM"; exit 1; }
        alpasim_prog_name=$(basename "$SPC_ALPASIM")
        printf "#!/bin/sh\nLD_LIBRARY_PATH='%s' exec '%s' \"\$@\"\n" "$STAGED/programs/lib" "$STAGED/programs/copy/$alpasim_prog_name" \
            > "$STAGED/programs/$alpasim_prog_name" && chmod +x "$STAGED/programs/$alpasim_prog_name" || exit 1
        EVAL_SQSH_DIR=$STAGED/sqsh
        EVAL_ALPASIM_SRC=$STAGED/alpasim/src
        EVAL_ALPASIM_PLUGINS=$STAGED/alpasim/plugins
        EVAL_BINS=$STAGED/bins
        EVAL_CKPT=$STAGED/run/$(basename "$CKPT")
        EVAL_SPC_ALPASIM=$STAGED/programs/$alpasim_prog_name
        if [ "$RENDERER" = 0 ]; then
            "$AS_PY" -B "$PD/scripts/eval/stage_alpasim_usdz.py" "$USDZ_DIR" "$OUT/scenes.txt" "$STAGED/usdz" "$USDZ_LINKS"
            usdz_stage_rc=$?
            if [ $usdz_stage_rc -eq 0 ]; then
                USDZ_REAL=$STAGED/usdz
            elif [ $usdz_stage_rc -ne 2 ]; then
                echo "staging USDZ scenes failed (exit $usdz_stage_rc)"; exit 1
            fi
        fi
        echo "staged in $STAGED ($(du -sh "$STAGED" | cut -f1)) in $((SECONDS - stage_start)) s"
    else
        echo "STAGE_DIR=$STAGE_DIR has $((stage_free_kb / 1048576)) GiB free, need $(((stage_needed_kb + stage_headroom_kb) / 1048576)) GiB: reading files in place"
    fi
fi

SCENE_JSON=$(printf '"%s",' "${SCENES[@]}")
[ "$PROMETHEUS" = "1" ] && PROMETHEUS_FLAG=true || PROMETHEUS_FLAG=false
[ "$KEEP_ROLLOUT_LOGS" = "none" ] && SAVE_ROLLOUT_LOG_FLAG=false || SAVE_ROLLOUT_LOG_FLAG=true
# the reference's wizard command (alpasim-training's alpasim_wizard.py with the evaluation's settings), then 7_eval's
# overrides, then this repository's: nothing written outside the run (Hydra's output, the scene cache, no file
# discovery) and AlpaSim's source and the scenes mounted read-only into every container
WIZARD_ARGS=(
    "hydra.searchpath=[file://$WIZ/configs]"
    deploy=local "topology=$TOPOLOGY" driver_source=external_dynamic
    "wizard.run_method=$WIZARD_RUN_METHOD" wizard.run_mode=SERVER wizard.debug_flags.use_localhost=true
    runtime.simulation_config.send_recording_ground_truth=true
    runtime.simulation_config.skip_driver_during_force_gt=true
    "runtime.simulation_config.force_gt_duration_us=$FORCE_GT_DURATION_US"
    "runtime.simulation_config.control_timestep_us=$CONTROL_TIMESTEP_US"
    runtime.simulation_config.n_sim_steps=4294967295   # uint32 max: the scenes' own length
    +cameras=student
    "scenes.local_usdz_dir=$USDZ_REAL"
    defines.physics_cache_size=32
    runtime.scene_provider.usdz.artifact_cache_size=null
    # 7_eval_alpasim.sh of the reference: the driver is external; the 8gpu topologies re-assert driver.skip=false
    "wizard.baseport=$BASEPORT" runtime.endpoints.driver.skip=true "wizard.log_level=$ALPASIM_LOG_LEVEL"
    "wizard.prometheus.start_prometheus=$PROMETHEUS_FLAG"
    "runtime.simulation_config.save_rollout_log=$SAVE_ROLLOUT_LOG_FLAG"
    # root inside the containers (the image's venv and caches are root's), started in the image's /repo
    "defines.base_image=$BASE_TAG" "wizard.sqshcaches=[$EVAL_SQSH_DIR]" wizard.slurm_cpu_bind_none=true
)
# the route teacher's first goal is the first point of AlpaSim's route: 40 m ahead and further, as the reference's
# wizard call asks for since alpasim-training 2469b83 (AlpaSim's default sends the route from the ego on); the other
# goal modes never read the route
[ "$GOAL_MODE" = alpasim_route ] && WIZARD_ARGS+=(runtime.simulation_config.route_start_offset_m=40.0)
if [ "$RENDERER" = 0 ]; then
    WIZARD_ARGS+=(runtime.endpoints.renderer.skip=true "${TOPOLOGY_SKIP_ARGS[@]}")
    for service in physics controller trafficsim runtime prometheus; do
        WIZARD_ARGS+=("services.$service.remap_root=true" "services.$service.workdir=/repo")
    done
    [ "$CONTAINER_RUNTIME" = enroot ] && WIZARD_ARGS+=("wizard.fuse_dir=$EVAL_FUSE_DIR")
else
    for service in renderer physics controller trafficsim runtime prometheus; do WIZARD_ARGS+=("services.$service.remap_root=true"); done
    for service in physics controller trafficsim runtime prometheus; do WIZARD_ARGS+=("services.$service.workdir=/repo"); done
    # enroot's import leaves the NRE entrypoint's $0.runfiles empty: name the real Bazel runfiles tree
    NRE_RUNFILES=/app/internal/scripts/pycena/runtime/pycena_nrm_full.runfiles
    WIZARD_ARGS+=("services.renderer.environments=[\"HOME=/tmp\",\"XDG_CACHE_HOME=/tmp/.cache\",\"OMP_NUM_THREADS=1\",\"RUNFILES_DIR=$NRE_RUNFILES\"]"
                  "services.renderer.workdir=$NRE_RUNFILES/_main")
    RENDERER_VOLUMES="\"$USDZ_REAL:/mnt/nre-data:ro\",\"$ALPASIM_ROOT/data/nre-artifacts/ego-hoods:/mnt/ego-hoods:ro\""
    if [ "$CONTAINER_RUNTIME" = enroot ]; then
        # enroot runs the NRE image's entrypoint (the app itself) in front of the command; /etc/rc sources rc.local first
        printf 'exec "$@"\n' > "$OUT/nre_rc.local"
        RENDERER_VOLUMES="$RENDERER_VOLUMES,\"$OUT/nre_rc.local:/etc/rc.local:ro\""
        WIZARD_ARGS+=("wizard.fuse_dir=$EVAL_FUSE_DIR")
    fi
    WIZARD_ARGS+=("services.renderer.volumes=[$RENDERER_VOLUMES]")
fi
SOURCE_RO="\"$EVAL_ALPASIM_SRC:/repo/src:ro\",\"$EVAL_ALPASIM_PLUGINS:/repo/plugins:ro\""
WIZARD_ARGS+=(
    "hydra.run.dir=$WIZ/hydra" "scenes.scene_cache=$USDZ_REAL" wizard.prometheus.file_sd_dir=null
    "services.physics.volumes=[\"$USDZ_REAL:/mnt/nre-data:ro\",$SOURCE_RO]"
    "services.controller.volumes=[\"$WIZ/controller:/mnt/output\",\"$WIZ:/mnt/config\",$SOURCE_RO]"
    "services.runtime.volumes=[\"$USDZ_REAL:/mnt/nre-data:ro\",\"$WIZ:/mnt/log_dir\",\"$WIZ:/mnt/array_job_dir\",$SOURCE_RO]"
    "services.prometheus.volumes=[\"$WIZ:/mnt/log_dir\",$SOURCE_RO,\"/proc:/host/proc:ro\",\"/sys:/host/sys:ro\"]"
    "wizard.log_dir=$WIZ"
    "scenes.scene_ids=[${SCENE_JSON%,}]"
)

echo "${#SCENES[@]} scenes, $TOPOLOGY with $PARALLEL in flight (renderer=$RENDERER) on $CONTAINER_RUNTIME; logs: $OUT/evaluate.log, $OUT/services.log (details/ once tidied)"
# the wizard from AlpaSim's checkout with its own interpreter, no venv variables (its services' srun would copy them),
# in a session of its own (the clean-up ends the whole group). Its working folder is the run's wizard folder: the
# wizard finds its own files from its install place, and its config check (alpasim_wizard.utils, a Hydra subprocess
# without run.dir) writes outputs/<date>/<time> into the working folder, which AlpaSim's checkout must not get.
( cd "$WIZ" && exec env -u VIRTUAL_ENV -u UV_PROJECT_ENVIRONMENT PYTHONDONTWRITEBYTECODE=1 \
    setsid "$AS_PY" -B -m alpasim_wizard "${WIZARD_ARGS[@]}" ) > "$OUT/services.log" 2>&1 &
WIZARD_PID=$!
# the runtime is up once the port the wizard wrote into generated-runtime-server.yaml accepts connections
RUNTIME_PORT=
for _ in $(seq "$STARTUP_TIMEOUT_S"); do
    kill -0 "$WIZARD_PID" 2>/dev/null || { echo "the AlpaSim wizard exited before its runtime was ready; last lines of $OUT/services.log:"; tail -n 30 "$OUT/services.log"; exit 1; }
    RUNTIME_PORT=$(grep -oE 'port: *[0-9]+' "$WIZ/generated-runtime-server.yaml" 2>/dev/null | grep -oE '[0-9]+' | head -n 1)
    [ -n "$RUNTIME_PORT" ] && (exec 3<>"/dev/tcp/127.0.0.1/$RUNTIME_PORT") 2>/dev/null && break
    RUNTIME_PORT=
    sleep 1
done
[ -n "$RUNTIME_PORT" ] || { echo "the AlpaSim runtime did not open its port within $STARTUP_TIMEOUT_S s"; exit 1; }
echo "AlpaSim runtime ready on port $RUNTIME_PORT"

# the driver's network computes on one thread per session
export OMP_NUM_THREADS=1
"$EVAL_SPC_ALPASIM" evaluate --checkpoint "$EVAL_CKPT" --bins "$EVAL_BINS" --runtime "127.0.0.1:$RUNTIME_PORT" \
    --run-dir "$ALPAGYM" --wizard-dir "$WIZ" --scene-file "$OUT/scenes.txt" --parallel "$PARALLEL" \
    --goal-mode "$GOAL_MODE" --goal-radius "$GOAL_RADIUS_M" --vru-size-pad-m "$VRU_SIZE_PAD_M" --correct-commands "$CORRECT_COMMANDS" \
    --partner-split-length-m "$PARTNER_SPLIT_LENGTH_M" --init-step $((FORCE_GT_DURATION_US / CONTROL_TIMESTEP_US)) \
    $([ "$OBS_REPLAY" != 0 ] && echo --obs-replay-dir "$ALPAGYM/obs_replays") \
    --startup-timeout-s "$STARTUP_TIMEOUT_S" --simulation-timeout-s "$SIM_TIMEOUT_S" \
    --aggregation-python "$AS_PY" --results "$OUT/results.txt" --shut-down-runtime 1 \
    > "$OUT/evaluate.log" 2>&1
EVAL_STATUS=$?
tail -n 20 "$OUT/evaluate.log"
# the runtime was told to shut down: the wizard ends its services and removes its runtime folder
for _ in $(seq 120); do kill -0 "$WIZARD_PID" 2>/dev/null || break; sleep 1; done
cleanup
WIZARD_PID=
if [ $EVAL_STATUS -ne 0 ]; then
    echo "AlpaSim evaluation failed (exit $EVAL_STATUS); last lines of $OUT/services.log:"
    tail -n 20 "$OUT/services.log"
    for service_log in "$WIZ"/txt-logs/out-*-log.txt; do
        [ -f "$service_log" ] || continue
        echo "last lines of $service_log:"
        tail -n 5 "$service_log"
    done
fi
# results.txt, run_info.txt, obs_html/, details/; container INFO lines stay in the logs for debugging and failed runs
TIDY_FLAGS=""
{ [ "$ALPASIM_LOG_LEVEL" = "INFO" ] || [ $EVAL_STATUS -ne 0 ]; } && TIDY_FLAGS="--keep_container_info"
"$AS_PY" -B "$PD/scripts/eval/tidy_alpasim_run.py" "$OUT" --keep_rollout_logs "$KEEP_ROLLOUT_LOGS" $TIDY_FLAGS || echo "tidy failed"
# score-named pages of the OBS_REPLAY scenes with the AlpaSim score panel + index.html gallery: the per-step metrics
# read with AlpaSim's own pandas, then spc_cosim_pages --alpasim
if [ "$OBS_REPLAY" != 0 ] && [ -d "$OUT/obs_html" ] && [ -f "$OUT/details/results-summary.json" ]; then
    if [ -z "${SPC_COSIM_PAGES:-}" ]; then
        SPC_COSIM_PAGES=$(bash "$PD/scripts/slurm/build_spc_program.sh" spc_cosim_pages | tail -n 1) || SPC_COSIM_PAGES=
    fi
    { [ -x "$SPC_COSIM_PAGES" ] && "$AS_PY" -B "$PD/scripts/eval/alpasim_page_data.py" "$OUT" \
        && "$SPC_COSIM_PAGES" --alpasim "$OUT" --select "$OBS_REPLAY" --prune; } || echo "obs replay gallery failed"
fi
echo "results -> $OUT/results.txt; obs replays -> $OUT/obs_html/index.html; logs, per-scene scores + per-step metrics -> $OUT/details"
echo "Done -> $OUT"
exit $EVAL_STATUS
