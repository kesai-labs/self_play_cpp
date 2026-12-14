#!/bin/bash
#SBATCH --job-name eval_longest6_v2
#SBATCH --ntasks 1
#SBATCH --nodes 1
#SBATCH --time 1-00:00
#SBATCH --gres gpu:8
#SBATCH --mem=0
#SBATCH --exclusive                      # whole node: WORKERS CARLA servers and evaluators share its CPUs and GPUs
#SBATCH --output experiments/logs/eval_longest6_v2_%j.out
#SBATCH --error experiments/logs/eval_longest6_v2_%j.err
##SBATCH --partition <partition>         # site-specific options: uncomment and set, or pass them to sbatch
# CARLA longest6 v2 eval of an OpenGigaFlow checkpoint through CaRL's unmodified original_leaderboard (Leaderboard 2.0,
# CARLA 0.9.15) and cosim/carla_agent.py (COSIM_LEADERBOARD=2), which starts a policy server per route (not in
# the reference, where the agent ran the policy inside the evaluator): this repository's spc_cosim_server (the
# reference's ShadowEgo and lb1/policy_server.py were removed here on 2026-11-24).
# WORKERS workers pull route runs (routes x SEEDS) from one shared queue, longest first, keeping one warm CARLA server
# per worker across healthy routes; results.csv from CaRL's tools/result_parser.py, the replay gallery in $OUT/obs_html,
# then scripts/eval/tidy_carla_run.py flattens $OUT to results.csv, run_info.txt, obs_html/, routes/ and details/.
# Submit from the checkout root, once experiments/logs exists: RUN_DIR=experiments/<run> sbatch scripts/slurm/eval_longest6_v2.sh
# Not in the reference: BENCHMARK. The job is the Leaderboard 2.0 job whatever the routes are; BENCHMARK names the
# benchmark, which sets the routes file, the results folder's name, the folder of the town maps and the workers:
#   longest6    (default) CaRL's 36 longest6 routes on Town01 to Town06; results in eval/carla_longest6_v2_<date>_<job>
#   town13_val  Leaderboard 2.0's 20 validation routes on Town13 (routes_validation.xml of CaRL's original_leaderboard,
#               about 12 km each with scenarios); results in eval/carla_town13_val_<date>_<job>; the town map is
#               experiments/carla_large_maps/opendrive__Town13.bin of the checkout (857 MB, so not in git;
#               maps/README.md says how it is made); every route run gets a worker of its own, because one route
#               takes about as long as the whole of longest6; the other vehicles' stopped time is the measured one
#               (COSIM_ZERO_PARTNER_STOPPED_TIME 0; user, 2026-12-09: "turn it off for town 13 please.")
#   town13_1_0  "Town 13 1.0" (user, 2026-12-14: "add this as a second town 13 benchmark, which we call Town 13 1.0 for
#               now. In the future we will remove the original one once we successfully transistioned to the new one."):
#               the same 20 routes on CARLA 1.0 with Leaderboard 2.1, the benchmarking repository's evaluator, routes
#               and scoring as they are (BENCHMARKING_DIR; its bench/BENCHMARK.md defines the benchmark), and of its
#               protocol a new CARLA server per route run and two attempts at most. Everything else, the COSIM_* defaults
#               included, is town13_val's. Results in eval/carla_town13_1_0_<date>_<job>. The driving score is Leaderboard
#               2.1's, which does not compare with town13_val's; the normalized one does, and score/ has the driving
#               score by the rules of both. eval/README.md, "Town 13 1.0"
# Settings, from the environment or edited below (default):
#   BENCHMARK (longest6)       longest6, town13_val or town13_1_0, see above
#   RUN_DIR                    the training run of this repository's trainer (final_model.safetensors, config.yaml,
#                              config_full.yaml)
#   SPC_COSIM_SERVER           not in the reference: the policy server spc_cosim_server (src/cosim/README.md of the
#                              repository: the shadow env and the policy in C++, the policy on the CPU in float32 like
#                              the reference's) on the run's final_model.safetensors; default: the repository's build,
#                              made or brought up to date here (scripts/slurm/build_spc_program.sh)
#   SPC_COSIM_PAGES            the replay pages' renderer spc_cosim_pages (the reference's render_carla_obs_html.py in
#                              C++); default: the repository's build, as SPC_COSIM_SERVER
#   CARLA_ROOT, CARL_WORK_DIR  the CARLA 0.9.15 install and the CARLA folder of the CaRL checkout (<CaRL>/CARLA).
#                              town13_1_0: the CARLA 1.0 package with its additional maps; of CaRL the result parser only
#   BENCHMARKING_DIR           town13_1_0: the checkout of the benchmarking repository
#   PY                         python of CaRL's `carl` conda env (3.10); runs the evaluator and the job's helper steps.
#                              town13_1_0: an environment of Python 3.12 with the carla 1.0 wheel and what the benchmarking
#                              repository's bench/README.md names
#   PARSER_PY (PY)             python of CaRL's tools/result_parser.py and of the HTML report of REPORT=1: they need ujson,
#                              pandas and matplotlib, which town13_1_0's PY lacks
#   ROUTES                     route xml: CaRL's longest6.xml (SCENARIOS=0: cosim/longest6_no_scenarios.xml).
#                              town13_val is CaRL's original_leaderboard/leaderboard/data/routes_validation.xml as it
#                              is: another file under ROUTES is refused, and no setting leaves a scenario out (user,
#                              2026-12-09: "we definetly don't drop scenarios or hack the benchmark in any other way");
#                              so is town13_1_0's, data/routes_validation.xml of BENCHMARKING_DIR
#   SCENARIOS (1)              0 = opengigaflow's scenario-free longest6 (longest6 only)
#   SEEDS ("0 1 2")            traffic-manager seeds, one pass over the routes each; "0" = one pass, the default seed
#   REPETITIONS (1)            leaderboard repetitions within a pass
#   ROUTE_SUBSET               "0 5 17": only these route ids
#   WORKERS (32; Town13: 64, so one per route run), NUM_GPUS (the allocation's), STAGGER_S (1 s under -nullrhi,
#                              5 s with CARLA_VIEW=1), MAX_ATTEMPTS (3; town13_1_0: 2); never more workers than route runs.
#                              FREEZE_POLL_S (15): how often a route run's log is read for a frozen CARLA server
#                              (watch_for_frozen_server)
#                              The job computes on no GPU (CARLA runs under -nullrhi, the policy server and the agent
#                              on the CPU): a GPU only names the NUMA node its workers are pinned to and renders
#                              CARLA_VIEW=1. NUM_GPUS=0, also what a job without a GPU gets: no worker is pinned
#   STAGE_DIR                  node-local folder (kesai: /dev/shm) for staging spc_cosim_server + its non-system shared
#                              libraries, the model + configs, and the town map bins; removed on exit
#   PORT_BASE (12000)          worker w: rpc port PORT_BASE+50w, TM PORT_BASE+6000+50w; run_info.txt: the base used.
#                              The first free of PORT_BASE, 12000, 14000, 22000 and 24000 (more than 32 workers:
#                              12000 and 22000), held until the job ends, so that CARLA jobs can share a node
#                              (claim_port_base of job_env.sh; PORT_LOCK_DIR has the lock files and must be a
#                              folder every job of the node sees: kesai's cluster_env.sh sets it)
#   OMP_NUM_THREADS            threads of the job's Python processes (2 from 16 workers on, else 4; a job chained by a
#                              training script inherits its 1); spc_cosim_server computes on one thread
#   LOGGING (1)                telemetry, world log and obs replay per route; 0 = scores only
#   CARLA_VIEW (0)             1 = chase-cam mp4 per route on a rendering server (needs LOGGING=1; not with town13_1_0)
#   OBS_HTML (1 = failures)    replay pages of the route runs with a flagged infraction or failed status; all; 0 = none
#   REPORT (0)                 1 = scripts/eval/analyze_carla_cosim.py's HTML report in $OUT/report (needs LOGGING=1)
#   COSIM_OBS_HTML_COMPACT (50), COSIM_OBS_HTML_MAX_STEPS (100000), COSIM_OBS_HTML_MAX_PARTS (0 = the whole route)
#                              a route's replay is one page (user, 2026-12-11: "could we have 1 bigger replay"):
#                              COMPACT=<n> keeps of a tick the ego, its n nearest partners at most and the traffic
#                              controls within 250 m of the route (a tick of Town13 with 50: 20 KB in the browser
#                              where every agent slot and control are 71 KB; the policy is shown 20 partners),
#                              and MAX_STEPS is the policy server's limit of a route's ticks. A smaller MAX_STEPS
#                              gives a replay page per MAX_STEPS ticks, at most MAX_PARTS of them (1: the route's
#                              first MAX_STEPS ticks only, as the reference). COMPACT=0 keeps every slot and
#                              control (the reference's frames): then set MAX_STEPS=20000, since a page of more
#                              is too large for a browser
#   TIDY (1)                   0 = keep every file
#   WANDB_REPORT               refused: no report of its own since 2026-11-25 (the kesai scripts' REPORT_TO_WANDB=1)
#   COSIM_MAX_SPEED_MPS, COSIM_ZERO_PARTNER_STOPPED_TIME, COSIM_VRU_SIZE_PAD_M, COSIM_PEDAL_YELLOW_MARGIN
#                              the shadow env's eval settings (spc_cosim_server --print-settings, the reference's
#                              COSIM_EVAL_DEFAULTS); set one only for an ablation
#   COSIM_ZERO_PARTNER_STOPPED_TIME (longest6: the server's 1; Town13: 0)
#                              1 = the policy reads a stopped time of 0 s for every other vehicle (walkers keep
#                              theirs), 0 = the time the server has measured. Set by the caller, whatever the value,
#                              the results folder's name gets _zerostopped<value>
#   COSIM_TWO_WHEELER_SIZE_PAD_M (0)
#                              metres added to the length and the width of a two-wheeler's box (a bicycle's or a
#                              motorbike's) in the policy's observation; 0, the true box, is the server's default since
#                              2026-12-11 on every benchmark (user: "lets make the smaller bicycles the default then"):
#                              log replay trains on logged cyclists at their true size, in whose range CARLA's bicycles
#                              lie unpadded (eval/cosim/README.md, "Eval adjustments"). 0.8 is the reference's (it
#                              padded two-wheelers as walkers, COSIM_VRU_SIZE_PAD_M), as in every result before that day.
#                              A value other than 0 names the results folder: _twowheelerpad<value>. run_info.txt:
#                              two_wheeler_size_pad_m
#   COSIM_OBS_SLOTS_PARTNERS_N (empty)  partner slots in the policy's obs; empty = the checkpoint's training value
#   COSIM_PEDAL_REVERSE (longest6: 0; Town13: 1)
#                              1 = a standing ego that the policy asks to drive backwards does so, in CARLA's reverse
#                              gear and down to the 2 m/s that training allows (src/cosim/cosim_plant_hold.hpp; not in
#                              the reference at the port's commit); 0 = it stays on the brake. A value that is not
#                              the benchmark's default names the results folder: _reverse (longest6 with 1),
#                              _noreverse (town13_val with 0). run_info.txt: pedal_reverse
#   COSIM_SLIP_FORWARD_ONLY (longest6: 0; Town13: 1)
#                              1 = the policy is told CARLA's yaw as its heading while the ego stands or backs up, and
#                              the travel heading's slip (the commanded steer's, about the rear axle) only forwards,
#                              faded in up to 0.5 m/s (src/cosim/cosim_shadow.hpp; not in the reference); 0 = the
#                              travel heading at every speed, which turns against the steer while the ego backs up. A
#                              value that is not the benchmark's default names the results folder: _slipforward
#                              (longest6 with 1), _slipalways (town13_val with 0). run_info.txt: slip_forward_only
#   COSIM_STOP_SIGN_LANE_LINES (1; longest6 had 0 until 2026-12-12)
#                              1 = a stop sign's line spans its driving lane, as the training maps' lines do, and lies
#                              0.3 m past its trigger volume's centre (Town13), so that a stop the policy makes is one
#                              the leaderboard counts (src/cosim/cosim_bridge.hpp; not in the reference); 0 = the line
#                              is as wide as the trigger volume CARLA 0.9.15 reports, which it turns with the road's
#                              direction: 0.02 to 3.4 m on Town13 (eval/cosim/README.md, "Stop signs"); the results
#                              folder's name then gets _stoplinestrigger. run_info.txt: stop_sign_lane_lines
#   COSIM_PERCEIVED_SIZE_MARGIN_M (longest6: unset; Town13: 0)
#                              metres added on each side to the length and the width of the ego's own box in its
#                              observation; unset or empty: the server's, the reference's 0.2 (its COSIM_EVAL_OVERRIDES;
#                              a setting of ours, src/cosim/cosim_shadow.hpp). Training shows the true box. A value
#                              that is not the benchmark's default names the results folder: _sizemargin<value>.
#                              run_info.txt: perceived_size_margin_m
#   COSIM_STANDSTILL_JERK_DEADBAND_MPS3 (longest6: unset; Town13: 0)
#                              a standing ego's longitudinal jerk below this many m/s^3 is zeroed; unset or empty: the
#                              server's, the reference's 1.5, a forward action below 0.375. Training has none. A value
#                              that is not the benchmark's default names the results folder: _deadband<value>.
#                              run_info.txt: standstill_jerk_deadband_mps3
#   COSIM_BRAKE_LIMIT_MPS2 (7 for a run trained with env.brake_limit_random_max_mps2 of 7 or more, else unset)
#                              the ego's strongest braking in m/s^2 that the policy is told and the shadow env allows
#                              (not in the reference, whose cars all brake at 5 m/s^2 and are not told;
#                              src/cosim/README.md). Only for a run trained with env.brake_limit_random_max_mps2,
#                              within [5, that value]: the policy server refuses the rest before a CARLA server
#                              starts. 7 is what CARLA 0.9.15's cars brake at (cosim/README.md); empty text: the
#                              reference's 5. Set, by the caller or by this default, the results folder's name gets
#                              _brake<value>. run_info.txt: brake_limit_mps2 (empty: unset)
#   COSIM_STEER_LIMIT_RAD (0.83 for a run trained with env.steer_limit_random_max_rad of 0.83 or more, else unset),
#   COSIM_LATERAL_LIMIT_MPS2 (7 for a run trained with env.lateral_limit_random_max_mps2 of 7 or more, else unset)
#                              the same for the ego's largest steering angle (the reference: 0.55 rad) and its largest
#                              lateral acceleration (4 m/s^2), for a run trained with one of these keys, within [0.5, that
#                              value] and [4, that value]; empty text: the reference's. 0.83 is what the leaderboards'
#                              Lincoln steers by (src/cosim/README.md). Set, they name the results folder: _steer<value>,
#                              _lateral<value>. run_info.txt: steer_limit_rad, lateral_limit_mps2
#   COSIM_ACCEL_LIMIT_MPS2 (2.6; the reference's 2.5 until 2026-12-12)
#                              the ego's positive acceleration cap in m/s^2 that the shadow env allows and the policy
#                              is told, as the conditioning coefficient C_acc = value / 2.5 that every run is trained
#                              with (drawn from [0.666, 1.5]; the reference evaluates at C_acc 1; src/cosim/README.md).
#                              Within the run's trained range, [1.665, 3.75] or up to 2.5 x env.accel_scale_random_max for
#                              a run trained with that key: the policy server refuses the rest before a CARLA server
#                              starts. Another value than the default names the results folder: _accel<value>.
#                              run_info.txt: accel_limit_mps2
#   COSIM_GOAL_RADIUS_M (5; the reference's 10 until 2026-12-12)
#                              the distance in m at which the ego's goal counts as reached, told to the policy (not in
#                              the reference; src/cosim/README.md). At the reference's 10 a goal is reached from the lane
#                              beside the route's. Within the [2, 12] every run draws it from: the policy server refuses
#                              the rest before a CARLA server starts. Another value than the default names the results
#                              folder: _goalradius<value>. run_info.txt: goal_radius_m
#   COSIM_ROUTE_GOAL_LANES (longest6: 0; Town13: 1)
#                              0 = a route goal belongs to the lane the simulator finds nearest to it, the reference's way,
#                              which names a lane that is none of the route's, or none, for one goal in six on Town13; 1 =
#                              such a goal gets the lane that the route drives on there, the others keep theirs
#                              (src/cosim/README.md, "Goal lanes and turn gates"). A value that is not the benchmark's
#                              default names the results folder: _routelanes (with 1), _noroutelanes (with 0).
#                              run_info.txt: route_goal_lanes
#   COSIM_GATE_GOAL_RADIUS_M (longest6: empty, no gates; Town13: 2)
#                              the distance in m at which a turn gate counts as reached, told to the policy while the gate
#                              is its goal: the route goal where the route leaves the lane beside it, so that only the
#                              route's lane follows the route (src/cosim/README.md, "Goal lanes and turn gates").
#                              COSIM_GOAL_RADIUS_M then holds for the other goals. From 2, the smallest trained radius, to
#                              COSIM_GOAL_RADIUS_M: the policy server refuses the rest. Set to empty text: no gates. A value
#                              that is not the benchmark's default names the results folder: _gate<value>, _nogates.
#                              run_info.txt: gate_goal_radius_m
#   COSIM_PARKED_HORIZON_S (longest6: empty, any distance; Town13: 3)
#                              a parked vehicle, one that stands and touches no driving lane, is sent only when the ego could
#                              be at it within this many seconds, from its speed and with its strongest acceleration:
#                              11.7 m at a standstill, 53 m at 50 km/h (cosim/carla_agent.py). An adjustment of the
#                              evaluation to today's policies, which leave the route before a street full of parked cars
#                              (eval/README.md, "Parked vehicles out of the ego's reach are not sent"). Set to empty text:
#                              any distance. A value that is not the benchmark's default names the results folder:
#                              _parkedhorizon<value>, _parkedall. run_info.txt: parked_horizon_s
#   COSIM_STATIC_PROPS (longest6: 0; Town13: 1)
#                              1 = the agent also sends the static props on a driving lane (a construction site's
#                              warning sign and cones) as standing partners (not in the reference; cosim/carla_agent.py).
#                              A value that is not the benchmark's default names the results folder: _staticprops
#                              (longest6 with 1), _nostaticprops (town13_val with 0)
#   COSIM_PARKED_CARS (longest6: 0; Town13: 1)
#                              1 = the agent also sends the static props on a parking lane (the parked cars
#                              Leaderboard 2.0 puts along a route of Town12 and Town13) as standing partners: the
#                              policy's maps hold a parking lane as road (not in the reference; cosim/carla_agent.py).
#                              A value that is not the benchmark's default names the results folder: _parkedcars
#                              (longest6 with 1), _noparkedcars (town13_val with 0)
#   COSIM_OPEN_DOORS (1)       1 = the agent sends the open door of a vehicle (the scenario VehicleOpensDoorTwoWays;
#                              no longest6 route has it, 40 of Town13's scenarios are it) as a standing partner
#                              beside the vehicle; 0 = the vehicle's box only, as in the reference and in every
#                              result before 2026-12-09. The results folder's name gets _nodoors
#   COSIM_TOWN_BIN_DIR         folder of the town maps (opendrive__<Town>.bin) the shadow env loads: set it for a checkpoint
#                              trained on another map version than the repository's maps/carla (empty: that folder;
#                              Town13: experiments/carla_large_maps of the checkout)
set -u
source scripts/slurm/job_env.sh || exit 1

RUN_DIR=${RUN_DIR:-experiments/my_run}
export PY=${PY:-/path/to/envs/carl/bin/python}   # cp310: CARLA 0.9.15 ships no newer wheel
PARSER_PY=${PARSER_PY:-$PY}
export CARLA_ROOT=${CARLA_ROOT:-/path/to/CARLA_0.9.15}
export CARL_WORK_DIR=${CARL_WORK_DIR:-/path/to/CaRL/CARLA}
BENCHMARKING_DIR=${BENCHMARKING_DIR:-/path/to/benchmarking}
case "$RUN_DIR" in /*) ;; *) RUN_DIR=$PD/$RUN_DIR ;; esac
# not in the reference: the policy server in C++, on the run's own model file. The reference's Python server
# (POLICY_SERVER=python up to 2026-11-24) is no longer in this checkout.
case "${POLICY_SERVER:-cpp}" in
    cpp) ;;
    *) echo "POLICY_SERVER=$POLICY_SERVER: only cpp is left (the reference's Python server was removed on 2026-11-24; a checkout of commit 4ec4d34 or earlier still has it)"; exit 1 ;;
esac
export CKPT=$RUN_DIR/final_model.safetensors
if [ -z "${SPC_COSIM_SERVER:-}" ]; then
    SPC_COSIM_SERVER=$(bash "$PD/scripts/slurm/build_spc_program.sh" spc_cosim_server | tail -n 1) || exit 1
fi
[ -x "$SPC_COSIM_SERVER" ] || { echo "no program at SPC_COSIM_SERVER=$SPC_COSIM_SERVER"; exit 1; }
BENCHMARK=${BENCHMARK:-longest6}
SCENARIOS=${SCENARIOS:-1}
# DEFAULT_TOWN_BIN_DIR: the benchmark's town maps when COSIM_TOWN_BIN_DIR names none (the results folder's name leaves
# that folder out); DEFAULT_WORKERS: its workers when WORKERS names none; REQUIRED_TOWN_BIN: a town map the benchmark
# cannot run without and git does not hold (checked below, before a CARLA server starts);
# DEFAULT_ZERO_PARTNER_STOPPED_TIME: its COSIM_ZERO_PARTNER_STOPPED_TIME when the caller sets none (empty: the
# server's own default, 1). DEFAULT_STATIC_PROPS, DEFAULT_PARKED_CARS, DEFAULT_PEDAL_REVERSE,
# DEFAULT_SLIP_FORWARD_ONLY: its COSIM_STATIC_PROPS, COSIM_PARKED_CARS, COSIM_PEDAL_REVERSE and COSIM_SLIP_FORWARD_ONLY
# when the caller sets none. DEFAULT_PERCEIVED_SIZE_MARGIN_M, DEFAULT_STANDSTILL_JERK_DEADBAND_MPS3: its
# COSIM_PERCEIVED_SIZE_MARGIN_M and COSIM_STANDSTILL_JERK_DEADBAND_MPS3 when the caller sets none (empty: the server's,
# the reference's 0.2 m and 1.5 m/s^3). DEFAULT_ROUTE_GOAL_LANES, DEFAULT_GATE_GOAL_RADIUS_M, DEFAULT_PARKED_HORIZON_S: its
# COSIM_ROUTE_GOAL_LANES, COSIM_GATE_GOAL_RADIUS_M and COSIM_PARKED_HORIZON_S when the caller sets none (empty: no gates,
# parked vehicles at any distance). The same on every benchmark: DEFAULT_STOP_SIGN_LANE_LINES,
# DEFAULT_ACCEL_LIMIT_MPS2 and DEFAULT_GOAL_RADIUS_M, for COSIM_STOP_SIGN_LANE_LINES, COSIM_ACCEL_LIMIT_MPS2 and
# COSIM_GOAL_RADIUS_M. DEFAULT_MAX_ATTEMPTS: its MAX_ATTEMPTS.
REQUIRED_TOWN_BIN=
DEFAULT_MAX_ATTEMPTS=3
DEFAULT_ZERO_PARTNER_STOPPED_TIME=
DEFAULT_STATIC_PROPS=0
DEFAULT_PARKED_CARS=0
DEFAULT_PEDAL_REVERSE=0
DEFAULT_SLIP_FORWARD_ONLY=0
DEFAULT_PERCEIVED_SIZE_MARGIN_M=
DEFAULT_STANDSTILL_JERK_DEADBAND_MPS3=
DEFAULT_ROUTE_GOAL_LANES=0
DEFAULT_GATE_GOAL_RADIUS_M=
DEFAULT_PARKED_HORIZON_S=
# user, 2026-12-11: "In the town 13 evaluations the model still gets stop sign infractions. This is likely due to stop
# signs not being correctly put into the map of the policy. Fix it." CARLA reports Town13's stop sign trigger volumes
# turned by the road's direction, so the reference's lines were 0.02 to 3.4 m wide; on those of 0.15 and 0.21 m the ego
# ran the sign in all 8 passes of job 14998. And 2026-12-12, after the sweeps of the goal radius and the acceleration cap
# with k_0162_1000 (eval/README.md, "The goal radius"): "Use 5m radius, limit of 2.6 and the stop sign fix. Also make
# those the default values.", "Also put the same values on longest6 than on Town 13."
DEFAULT_STOP_SIGN_LANE_LINES=1
DEFAULT_ACCEL_LIMIT_MPS2=2.6
DEFAULT_GOAL_RADIUS_M=5
case "$BENCHMARK" in
    longest6)
        BENCHMARK_TAG=longest6_v2
        DEFAULT_TOWN_BIN_DIR=$(dirname "$PD")/maps/carla
        DEFAULT_WORKERS=32
        if [ "$SCENARIOS" = "1" ]; then
            ROUTES=${ROUTES:-$CARL_WORK_DIR/custom_leaderboard/leaderboard/data/longest6.xml}
        else
            ROUTES=${ROUTES:-$PD/cosim/longest6_no_scenarios.xml}
        fi
        ;;
    town13_val | town13_1_0)
        BENCHMARK_TAG=$BENCHMARK
        DEFAULT_TOWN_BIN_DIR=$(dirname "$PD")/experiments/carla_large_maps
        REQUIRED_TOWN_BIN=opendrive__Town13.bin
        DEFAULT_WORKERS=64  # the most the job takes: one worker per route run (20 routes x 3 seeds)
        DEFAULT_ZERO_PARTNER_STOPPED_TIME=0  # user, 2026-12-09: "turn it off for town 13 please."
        # user, 2026-12-11, on two collisions with what the policy was not shown: "I thought we had fixed this kind
        # of issues already but they are still all there." The policy sees what stands on its road: a construction
        # site's sign and cones, and the parked cars of the parking lanes (which its map holds as road)
        DEFAULT_STATIC_PROPS=1
        DEFAULT_PARKED_CARS=1
        # user, 2026-12-11, on the parking starts where the policy asks to back up and the harness held it on the
        # brake: "ok implement it and make it optional. turn it on by default for the Town 13 eval."
        DEFAULT_PEDAL_REVERSE=1
        # user, 2026-12-11, on the heading the policy is shown while it backs up, which turned against its steer:
        # "Can you fix it?"
        DEFAULT_SLIP_FORWARD_ONLY=1
        # user, 2026-12-11, after the one-seed run with both at 0 (job 15017: no run ended "blocked", against 6 with the
        # reference's values in job 15018): "i have seen the agent now solve some scenarios that required tight
        # maneuvering. I want to keep this setting as default for now"
        DEFAULT_PERCEIVED_SIZE_MARGIN_M=0
        DEFAULT_STANDSTILL_JERK_DEADBAND_MPS3=0
        # user, 2026-12-14, on the runs of k_0163_1000 and k_0169_2000 with the three together (route completion 69.0 and
        # 54.3 % for 56.0 and 48.9 %): "Ok make it the default and try to see if you can improve it with your careful
        # version. But make sure you use principled solutions /heuristic not benchmark specific hacks."
        DEFAULT_ROUTE_GOAL_LANES=1
        DEFAULT_GATE_GOAL_RADIUS_M=2
        DEFAULT_PARKED_HORIZON_S=3
        [ "$SCENARIOS" = "1" ] || { echo "SCENARIOS=$SCENARIOS: BENCHMARK=$BENCHMARK has no routes without scenarios"; exit 1; }
        # The benchmark is this file as it is (header, ROUTES): a result with its name never comes from another.
        BENCHMARK_ROUTES=$CARL_WORK_DIR/original_leaderboard/leaderboard/data/routes_validation.xml
        if [ "$BENCHMARK" = town13_1_0 ]; then
            BENCHMARK_ROUTES=$BENCHMARKING_DIR/data/routes_validation.xml
            DEFAULT_MAX_ATTEMPTS=2  # bench/BENCHMARK.md there, "Protocol"
        fi
        [ "${ROUTES:-$BENCHMARK_ROUTES}" = "$BENCHMARK_ROUTES" ] \
            || { echo "ROUTES=$ROUTES: BENCHMARK=$BENCHMARK drives $BENCHMARK_ROUTES as it is, no other routes file"; exit 1; }
        ROUTES=$BENCHMARK_ROUTES
        ;;
    *) echo "BENCHMARK=\"$BENCHMARK\" must be longest6, town13_val or town13_1_0"; exit 1 ;;
esac
# The simulator and the leaderboard around it. COSIM_LEADERBOARD: the agent's part for them (cosim/carla_agent.py).
# WARM_SERVER: 1 = a worker keeps its CARLA server for its next route run, 0 = a new one for each
if [ "$BENCHMARK" = town13_1_0 ]; then
    COSIM_LEADERBOARD=2.1
    # the program itself: CarlaUnreal.sh only adds the right to execute it, in an install that is not ours to change.
    # -corelimit=4, as the benchmark's launcher starts it (carla_guard/launch.py): Unreal makes its threads for that many
    # cores and not for all of a node's; the pace is the same (docs/history/carla_1_0.md)
    CARLA_SERVER=("$CARLA_ROOT/CarlaUnreal/Binaries/Linux/CarlaUnreal-Linux-Shipping" CarlaUnreal -corelimit=4)
    EVALUATOR=$BENCHMARKING_DIR/leaderboard/leaderboard_evaluator.py
    EVALUATOR_OPTIONS=(--timeout 600)  # as bench/eval_agent.sh there calls it
    LEADERBOARD_PYTHONPATH=$BENCHMARKING_DIR
    SCORE_SCRIPT=$BENCHMARKING_DIR/bench/common/score.py
    WARM_SERVER=0
else
    COSIM_LEADERBOARD=2
    CARLA_SERVER=("$CARLA_ROOT/CarlaUE4.sh")
    EVALUATOR=$CARL_WORK_DIR/original_leaderboard/leaderboard/leaderboard/leaderboard_evaluator.py
    EVALUATOR_OPTIONS=()
    LEADERBOARD_PYTHONPATH=$CARL_WORK_DIR/original_leaderboard/leaderboard:$CARL_WORK_DIR/original_leaderboard/scenario_runner
    SCORE_SCRIPT=
    WARM_SERVER=1
fi
REPETITIONS=${REPETITIONS:-1}
SEEDS=${SEEDS:-0 1 2}   # traffic-manager seeds, one pass over the routes each (the CaRL / carla_garage protocol)
for seed in $SEEDS; do [[ "$seed" =~ ^[0-9]+$ ]] || { echo "SEEDS=\"$SEEDS\" must be integers"; exit 1; }; done
read -r -a SEED_LIST <<< "$SEEDS"
[ "${#SEED_LIST[@]}" -gt 0 ] || { echo "SEEDS must name at least one seed"; exit 1; }
ROUTE_SUBSET=${ROUTE_SUBSET:-}
PORT_BASE=${PORT_BASE:-12000}
MAX_ATTEMPTS=${MAX_ATTEMPTS:-$DEFAULT_MAX_ATTEMPTS}
FREEZE_POLL_S=${FREEZE_POLL_S:-15}
WORKERS=${WORKERS:-$DEFAULT_WORKERS}
LOGGING=${LOGGING:-1}
CARLA_VIEW=${CARLA_VIEW:-0}
STAGGER_S=${STAGGER_S:-$([ "$CARLA_VIEW" = "1" ] && echo 5 || echo 1)}
STAGE_DIR=${STAGE_DIR:-}
[ "$CARLA_VIEW" = "1" ] && [ "$LOGGING" != "1" ] && { echo "CARLA_VIEW=1 needs LOGGING=1"; exit 1; }
[ "$CARLA_VIEW" = "1" ] && [ "$BENCHMARK" = town13_1_0 ] && { echo "CARLA_VIEW=1: no chase camera on CARLA 1.0 (never tried)"; exit 1; }
COSIM_STATIC_PROPS=${COSIM_STATIC_PROPS:-$DEFAULT_STATIC_PROPS}
case "$COSIM_STATIC_PROPS" in 0|1) ;; *) echo "COSIM_STATIC_PROPS=\"$COSIM_STATIC_PROPS\" must be 0 or 1"; exit 1 ;; esac
COSIM_PARKED_CARS=${COSIM_PARKED_CARS:-$DEFAULT_PARKED_CARS}
case "$COSIM_PARKED_CARS" in 0|1) ;; *) echo "COSIM_PARKED_CARS=\"$COSIM_PARKED_CARS\" must be 0 or 1"; exit 1 ;; esac
COSIM_OPEN_DOORS=${COSIM_OPEN_DOORS:-1}
case "$COSIM_OPEN_DOORS" in 0|1) ;; *) echo "COSIM_OPEN_DOORS=\"$COSIM_OPEN_DOORS\" must be 0 or 1"; exit 1 ;; esac
COSIM_PEDAL_REVERSE=${COSIM_PEDAL_REVERSE:-$DEFAULT_PEDAL_REVERSE}
case "$COSIM_PEDAL_REVERSE" in 0|1) ;; *) echo "COSIM_PEDAL_REVERSE=\"$COSIM_PEDAL_REVERSE\" must be 0 or 1"; exit 1 ;; esac
COSIM_SLIP_FORWARD_ONLY=${COSIM_SLIP_FORWARD_ONLY:-$DEFAULT_SLIP_FORWARD_ONLY}
case "$COSIM_SLIP_FORWARD_ONLY" in 0|1) ;; *) echo "COSIM_SLIP_FORWARD_ONLY=\"$COSIM_SLIP_FORWARD_ONLY\" must be 0 or 1"; exit 1 ;; esac
COSIM_STOP_SIGN_LANE_LINES=${COSIM_STOP_SIGN_LANE_LINES:-$DEFAULT_STOP_SIGN_LANE_LINES}
case "$COSIM_STOP_SIGN_LANE_LINES" in 0|1) ;; *) echo "COSIM_STOP_SIGN_LANE_LINES=\"$COSIM_STOP_SIGN_LANE_LINES\" must be 0 or 1"; exit 1 ;; esac
COSIM_TWO_WHEELER_SIZE_PAD_M=${COSIM_TWO_WHEELER_SIZE_PAD_M:-0}  # the server's default, set so every run records it
if ! [[ "$COSIM_TWO_WHEELER_SIZE_PAD_M" =~ ^[0-9]+([.][0-9]+)?$ ]]; then
    echo "COSIM_TWO_WHEELER_SIZE_PAD_M=\"$COSIM_TWO_WHEELER_SIZE_PAD_M\" must be a number of metres >= 0 (unset: 0)"
    exit 1
fi
# empty: unset, so that the server uses and --print-settings records the reference's value
COSIM_PERCEIVED_SIZE_MARGIN_M=${COSIM_PERCEIVED_SIZE_MARGIN_M:-$DEFAULT_PERCEIVED_SIZE_MARGIN_M}
if [ -z "$COSIM_PERCEIVED_SIZE_MARGIN_M" ]; then
    unset COSIM_PERCEIVED_SIZE_MARGIN_M
elif ! [[ "$COSIM_PERCEIVED_SIZE_MARGIN_M" =~ ^[0-9]+([.][0-9]+)?$ ]]; then
    echo "COSIM_PERCEIVED_SIZE_MARGIN_M=\"$COSIM_PERCEIVED_SIZE_MARGIN_M\" must be a number of metres >= 0 (unset: the reference's 0.2)"
    exit 1
fi
COSIM_STANDSTILL_JERK_DEADBAND_MPS3=${COSIM_STANDSTILL_JERK_DEADBAND_MPS3:-$DEFAULT_STANDSTILL_JERK_DEADBAND_MPS3}
if [ -z "$COSIM_STANDSTILL_JERK_DEADBAND_MPS3" ]; then
    unset COSIM_STANDSTILL_JERK_DEADBAND_MPS3
elif ! [[ "$COSIM_STANDSTILL_JERK_DEADBAND_MPS3" =~ ^[0-9]+([.][0-9]+)?$ ]]; then
    echo "COSIM_STANDSTILL_JERK_DEADBAND_MPS3=\"$COSIM_STANDSTILL_JERK_DEADBAND_MPS3\" must be a number of m/s^3 >= 0 (unset: the reference's 1.5)"
    exit 1
fi
# A run whose cars' limits were drawn up to what the CARLA car can do, or beyond, is told the CARLA car's unless the caller
# names another (empty: the reference's): 7 m/s^2 of braking, 0.83 rad of steering, 7 m/s^2 of cornering. The trainer's
# defaults since 2026-12-14 are such a run (the braking limit since 2026-12-13), and k_0161_1000 to k_0168_1000 were
# evaluated so by name. A run without a key has no input for it
for told in "COSIM_BRAKE_LIMIT_MPS2 brake_limit_random_max_mps2 7" "COSIM_STEER_LIMIT_RAD steer_limit_random_max_rad 0.83" \
            "COSIM_LATERAL_LIMIT_MPS2 lateral_limit_random_max_mps2 7"; do
    read -r limit_name trained_key car_limit <<< "$told"
    trained_limit=$(sed -n "s/^  $trained_key: \([0-9][0-9.]*\)\$/\1/p" "$RUN_DIR/config_full.yaml" 2>/dev/null)
    if [ -z "${!limit_name+set}" ] \
        && awk -v trained="${trained_limit:-0}" -v car="$car_limit" 'BEGIN { exit !(trained + 0 >= car + 0) }'; then
        printf -v "$limit_name" %s "$car_limit"
    fi
done
# no other defaults: unset or empty is the reference's limit; the server checks a set value against the run's trained range
for limit in "COSIM_BRAKE_LIMIT_MPS2 m/s^2 5" "COSIM_STEER_LIMIT_RAD rad 0.55" "COSIM_LATERAL_LIMIT_MPS2 m/s^2 4"; do
    read -r limit_name limit_unit reference_limit <<< "$limit"
    limit_value=${!limit_name:-}
    if [ -n "$limit_value" ] && { ! [[ "$limit_value" =~ ^[0-9]+([.][0-9]+)?$ ]] || [[ "$limit_value" =~ ^0+([.]0+)?$ ]]; }; then
        echo "$limit_name=\"$limit_value\" must be a positive number of $limit_unit (unset: the reference's $reference_limit)"
        exit 1
    fi
done
# the server checks both against the run's trained ranges
COSIM_ACCEL_LIMIT_MPS2=${COSIM_ACCEL_LIMIT_MPS2:-$DEFAULT_ACCEL_LIMIT_MPS2}
if ! [[ "$COSIM_ACCEL_LIMIT_MPS2" =~ ^[0-9]+([.][0-9]+)?$ ]] || [[ "$COSIM_ACCEL_LIMIT_MPS2" =~ ^0+([.]0+)?$ ]]; then
    echo "COSIM_ACCEL_LIMIT_MPS2=\"$COSIM_ACCEL_LIMIT_MPS2\" must be a positive number of m/s^2 (unset: $DEFAULT_ACCEL_LIMIT_MPS2)"
    exit 1
fi
COSIM_GOAL_RADIUS_M=${COSIM_GOAL_RADIUS_M:-$DEFAULT_GOAL_RADIUS_M}
if ! [[ "$COSIM_GOAL_RADIUS_M" =~ ^[0-9]+([.][0-9]+)?$ ]] || [[ "$COSIM_GOAL_RADIUS_M" =~ ^0+([.]0+)?$ ]]; then
    echo "COSIM_GOAL_RADIUS_M=\"$COSIM_GOAL_RADIUS_M\" must be a positive number of metres (unset: $DEFAULT_GOAL_RADIUS_M)"
    exit 1
fi
COSIM_ROUTE_GOAL_LANES=${COSIM_ROUTE_GOAL_LANES:-$DEFAULT_ROUTE_GOAL_LANES}
case "$COSIM_ROUTE_GOAL_LANES" in 0|1) ;; *) echo "COSIM_ROUTE_GOAL_LANES=\"$COSIM_ROUTE_GOAL_LANES\" must be 0 or 1"; exit 1 ;; esac
# the benchmark's when the caller sets none; empty text is the caller's word for none: no gates, parked vehicles at any
# distance. The server checks a gate's radius against the trained ones and COSIM_GOAL_RADIUS_M
COSIM_GATE_GOAL_RADIUS_M=${COSIM_GATE_GOAL_RADIUS_M-$DEFAULT_GATE_GOAL_RADIUS_M}
COSIM_PARKED_HORIZON_S=${COSIM_PARKED_HORIZON_S-$DEFAULT_PARKED_HORIZON_S}
for setting in "COSIM_GATE_GOAL_RADIUS_M metres no turn gates" "COSIM_PARKED_HORIZON_S seconds parked vehicles at any distance"; do
    read -r name unit without <<< "$setting"
    if [ -z "${!name}" ]; then
        unset "$name"
    elif ! [[ "${!name}" =~ ^[0-9]+([.][0-9]+)?$ ]] || [[ "${!name}" =~ ^0+([.]0+)?$ ]]; then
        echo "$name=\"${!name}\" must be a positive number of $unit (empty: $without)"
        exit 1
    fi
done
OBS_HTML=${OBS_HTML:-1}   # 1|failures: replay pages of the failed route runs; all: every route run; 0: none
case "$OBS_HTML" in 1) OBS_HTML=failures ;; 0|failures|all) ;; *) echo "OBS_HTML=\"$OBS_HTML\" must be 0, 1, failures or all"; exit 1 ;; esac
REPORT=${REPORT:-0}
TIDY=${TIDY:-1}
if [ "${WANDB_REPORT:-0}" != 0 ]; then  # the job's own report (the reference's eval_wandb_report.py) went on 2026-11-25
    echo "WANDB_REPORT=$WANDB_REPORT: this job has no wandb report of its own; the kesai scripts report its result at" \
         "the end of the job with REPORT_TO_WANDB=1 (scripts/kesai/eval_then_report.sh)" >&2
    exit 1
fi
for path in "$CKPT" "$PY" "$PARSER_PY" "${CARLA_SERVER[0]}" "$EVALUATOR" "$ROUTES" "$CARL_WORK_DIR/tools/result_parser.py" \
            ${SCORE_SCRIPT:+"$SCORE_SCRIPT"}; do
    [ -e "$path" ] || { echo "missing $path (the settings are listed at the top of scripts/slurm/eval_longest6_v2.sh)"; exit 1; }
done
for path in "$PY" "$PARSER_PY" "${CARLA_SERVER[0]}"; do
    [ -x "$path" ] || { echo "not executable: $path (chmod +x, or the filesystem is mounted noexec)"; exit 1; }
done
echo "Evaluating checkpoint: $CKPT"

# GPUs of this allocation; the workers share them round-robin. None is fine: nothing here computes on one
NUM_GPUS=${NUM_GPUS:-$(nvidia-smi -L 2>/dev/null | grep -c "^GPU")}
[[ "$NUM_GPUS" =~ ^[0-8]$ ]] || { echo "NUM_GPUS=$NUM_GPUS must be 0..8"; exit 1; }
if [ "$NUM_GPUS" -eq 0 ] && [ "$CARLA_VIEW" = "1" ]; then echo "CARLA_VIEW=1 renders on a GPU, and this job has none (NUM_GPUS=0)"; exit 1; fi
if [ "$WORKERS" -lt 1 ] || [ "$WORKERS" -gt 64 ]; then echo "WORKERS=$WORKERS must be 1..64"; exit 1; fi
command -v flock >/dev/null 2>&1 || { echo "flock (util-linux) is needed for the route queue"; exit 1; }

# bases below the ephemeral range (32768+) and clear of node_exporter (9100) and dcgm-exporter (9400). The job holds
# its range until it ends (claim_port_base, job_env.sh): another CARLA job may run on this node and start with it
PORT_BASES=(12000 14000 22000 24000)
[ "$WORKERS" -gt 32 ] && PORT_BASES=(12000 22000)
claim_port_base "$WORKERS" "$PORT_BASE" "${PORT_BASES[@]}" \
    || { echo "no free port range for $WORKERS workers on this node (ss -ltun; held ranges: flock on $PORT_LOCK_DIR/spc_carla_ports_*.lock)"; exit 1; }
echo "port base $PORT_BASE: rpc $PORT_BASE+50w, TM $((PORT_BASE + 6000))+50w"

# PD first; drop inherited entries of other OpenGigaFlow checkouts
INHERITED_PYTHONPATH=$(echo "${PYTHONPATH:-}" | tr ':' '\n' | grep -v "cosim_Puffer\|/PufferDrive" | paste -sd: -)
export PYTHONPATH="$PD:$LEADERBOARD_PYTHONPATH:$CARLA_ROOT/PythonAPI/carla${INHERITED_PYTHONPATH:+:$INHERITED_PYTHONPATH}"
export SCENARIO_RUNNER_ROOT=$CARL_WORK_DIR/original_leaderboard/scenario_runner  # Leaderboard 2.1 has none and does not look
cd "$PD" || exit 1
OMP_THREADS=${OMP_NUM_THREADS:-$([ "$WORKERS" -ge 16 ] && echo 2 || echo 4)}
export OMP_NUM_THREADS=$OMP_THREADS MKL_NUM_THREADS=$OMP_THREADS OPENBLAS_NUM_THREADS=$OMP_THREADS NUMEXPR_NUM_THREADS=$OMP_THREADS
export COSIM_DEVICE=${COSIM_DEVICE:-cpu}
COSIM_OBS_SLOTS_PARTNERS_N=${COSIM_OBS_SLOTS_PARTNERS_N-}  # the longest6 v2 numbers so far use the checkpoint's slots, not the server's 40
# not in the reference, which keeps every agent slot and traffic control of a route's first MAX_STEPS ticks: the whole
# route as one page (up to 100000 ticks, 83 min, about 2 GB in the browser; a longer route gets a second page), of a tick the
# ego and its 50 nearest partners (with the parked cars sent a Town13 tick has up to all 149)
export COSIM_OBS_HTML_COMPACT=${COSIM_OBS_HTML_COMPACT:-50}
export COSIM_OBS_HTML_MAX_STEPS=${COSIM_OBS_HTML_MAX_STEPS:-100000}
export COSIM_OBS_HTML_MAX_PARTS=${COSIM_OBS_HTML_MAX_PARTS:-0}
export COSIM_OBS_HTML_RENDER=0  # routes save the compact replay only; the job renders all pages into $OUT/obs_html at its end
# the server's own default is maps/carla (longest6's), so another benchmark's default folder is named to it
case "${COSIM_TOWN_BIN_DIR:-}" in
    "") if [ "$BENCHMARK" = longest6 ]; then unset COSIM_TOWN_BIN_DIR; else COSIM_TOWN_BIN_DIR=$DEFAULT_TOWN_BIN_DIR; fi ;;
    /*) ;;
    *) COSIM_TOWN_BIN_DIR=$PD/$COSIM_TOWN_BIN_DIR ;;
esac
if [ -n "$REQUIRED_TOWN_BIN" ] && [ ! -f "$COSIM_TOWN_BIN_DIR/$REQUIRED_TOWN_BIN" ]; then
    echo "missing $COSIM_TOWN_BIN_DIR/$REQUIRED_TOWN_BIN: BENCHMARK=$BENCHMARK needs this town map, which is too large" \
         "for git (maps/README.md says how it is made and where it is kept)"
    exit 1
fi
# The benchmark's own stopped-time setting, when the caller set none. The results folder's name says what the caller
# set (ZERO_STOPPED_TAG), not what the benchmark's default is: town13_val's standard folder stays carla_town13_val_*.
ZERO_STOPPED_TAG=${COSIM_ZERO_PARTNER_STOPPED_TIME+_zerostopped$COSIM_ZERO_PARTNER_STOPPED_TIME}
if [ -z "${COSIM_ZERO_PARTNER_STOPPED_TIME+set}" ] && [ -n "$DEFAULT_ZERO_PARTNER_STOPPED_TIME" ]; then
    COSIM_ZERO_PARTNER_STOPPED_TIME=$DEFAULT_ZERO_PARTNER_STOPPED_TIME
fi
# a COSIM_* setting assigned above reaches the agent only when exported
for setting_name in "${!COSIM_@}"; do export "$setting_name"; done

# The standard eval's folder is carla_<longest6_v2|town13_val>_<date>_<job>; a setting that differs from its default, or a shadow-env setting set for the run, adds its tag.
TAG=$BENCHMARK_TAG$([ "$SCENARIOS" = "1" ] || echo "_noscen")$([ "$REPETITIONS" = "1" ] || echo "_rep$REPETITIONS")
TAG=$TAG$([ "$SEEDS" = "0 1 2" ] || echo "_seeds$(echo "$SEEDS" | tr ' ' '-')")
TAG=$TAG${COSIM_MAX_SPEED_MPS+_maxspeed${COSIM_MAX_SPEED_MPS:-trained}}$ZERO_STOPPED_TAG
TAG=$TAG${COSIM_VRU_SIZE_PAD_M+_vrupad$COSIM_VRU_SIZE_PAD_M}${COSIM_OBS_SLOTS_PARTNERS_N:+_partners$COSIM_OBS_SLOTS_PARTNERS_N}
[ "${COSIM_PEDAL_YELLOW_MARGIN:-}" = "0" ] && TAG=${TAG}_noyellowmargin
[ "$COSIM_PEDAL_REVERSE" = "$DEFAULT_PEDAL_REVERSE" ] || TAG=${TAG}_$([ "$COSIM_PEDAL_REVERSE" = "1" ] || echo no)reverse
[ "$COSIM_SLIP_FORWARD_ONLY" = "$DEFAULT_SLIP_FORWARD_ONLY" ] \
    || TAG=${TAG}_slip$([ "$COSIM_SLIP_FORWARD_ONLY" = "1" ] && echo forward || echo always)
[ "$COSIM_STOP_SIGN_LANE_LINES" = "$DEFAULT_STOP_SIGN_LANE_LINES" ] || TAG=${TAG}_stoplinestrigger
[[ "$COSIM_TWO_WHEELER_SIZE_PAD_M" =~ ^0+([.]0+)?$ ]] || TAG=${TAG}_twowheelerpad$COSIM_TWO_WHEELER_SIZE_PAD_M
[ "${COSIM_PERCEIVED_SIZE_MARGIN_M:-}" = "$DEFAULT_PERCEIVED_SIZE_MARGIN_M" ] \
    || TAG=${TAG}_sizemargin${COSIM_PERCEIVED_SIZE_MARGIN_M:-}
[ "${COSIM_STANDSTILL_JERK_DEADBAND_MPS3:-}" = "$DEFAULT_STANDSTILL_JERK_DEADBAND_MPS3" ] \
    || TAG=${TAG}_deadband${COSIM_STANDSTILL_JERK_DEADBAND_MPS3:-}
TAG=$TAG${COSIM_BRAKE_LIMIT_MPS2:+_brake$COSIM_BRAKE_LIMIT_MPS2}${COSIM_STEER_LIMIT_RAD:+_steer$COSIM_STEER_LIMIT_RAD}
TAG=$TAG${COSIM_LATERAL_LIMIT_MPS2:+_lateral$COSIM_LATERAL_LIMIT_MPS2}
[ "$COSIM_ACCEL_LIMIT_MPS2" = "$DEFAULT_ACCEL_LIMIT_MPS2" ] || TAG=${TAG}_accel$COSIM_ACCEL_LIMIT_MPS2
[ "$COSIM_GOAL_RADIUS_M" = "$DEFAULT_GOAL_RADIUS_M" ] || TAG=${TAG}_goalradius$COSIM_GOAL_RADIUS_M
[ "$COSIM_ROUTE_GOAL_LANES" = "$DEFAULT_ROUTE_GOAL_LANES" ] \
    || TAG=${TAG}_$([ "$COSIM_ROUTE_GOAL_LANES" = "1" ] || echo no)routelanes
[ "${COSIM_GATE_GOAL_RADIUS_M:-}" = "$DEFAULT_GATE_GOAL_RADIUS_M" ] \
    || TAG=${TAG}_${COSIM_GATE_GOAL_RADIUS_M+gate}${COSIM_GATE_GOAL_RADIUS_M-nogates}
[ "${COSIM_PARKED_HORIZON_S:-}" = "$DEFAULT_PARKED_HORIZON_S" ] \
    || TAG=${TAG}_${COSIM_PARKED_HORIZON_S+parkedhorizon}${COSIM_PARKED_HORIZON_S-parkedall}
[ "$COSIM_STATIC_PROPS" = "$DEFAULT_STATIC_PROPS" ] || TAG=${TAG}_$([ "$COSIM_STATIC_PROPS" = "1" ] || echo no)staticprops
[ "$COSIM_PARKED_CARS" = "$DEFAULT_PARKED_CARS" ] || TAG=${TAG}_$([ "$COSIM_PARKED_CARS" = "1" ] || echo no)parkedcars
[ "$COSIM_OPEN_DOORS" = "0" ] && TAG=${TAG}_nodoors
case "${COSIM_TOWN_BIN_DIR:-}" in ""|"$DEFAULT_TOWN_BIN_DIR") ;; *) TAG=${TAG}_bins$(basename "$COSIM_TOWN_BIN_DIR") ;; esac
# results live in the model's own eval folder, next to the OpenGigaFlow benchmark evals
OUT=$RUN_DIR/eval/carla_${TAG}_$(date +%Y%m%d_%H%M%S)_${SLURM_JOB_ID:-local}
mkdir -p "$OUT/routes" "$OUT/aggregate"
: > "$OUT/server_pids"
{
    echo "checkpoint $CKPT"; echo "benchmark $BENCHMARK"; echo "routes $ROUTES"; echo "seeds $SEEDS"; echo "repetitions $REPETITIONS"; echo "gpus $NUM_GPUS"
    echo "dynamics_source carla_pedals"
    echo "static_props $COSIM_STATIC_PROPS"
    echo "parked_cars $COSIM_PARKED_CARS"
    echo "parked_horizon_s ${COSIM_PARKED_HORIZON_S:-}"
    echo "open_doors $COSIM_OPEN_DOORS"
    echo "policy_server cpp"
    echo "leaderboard $COSIM_LEADERBOARD"
    if [ "$BENCHMARK" = town13_1_0 ]; then
        # not our checkout: git must not refresh its index either
        echo "benchmarking_git $(git -C "$BENCHMARKING_DIR" rev-parse --short HEAD 2>/dev/null) $(GIT_OPTIONAL_LOCKS=0 git -C "$BENCHMARKING_DIR" diff --quiet 2>/dev/null || echo dirty)"
    fi
    echo "git $(git -C "$PD" rev-parse --short HEAD 2>/dev/null) $(git -C "$PD" diff --quiet 2>/dev/null || echo dirty)"
    echo "port_base $PORT_BASE"
} > "$OUT/run_info.txt"
echo "Results -> $OUT"
name_result_folder "$OUT"

export COSIM_SERVER_BINARY=$SPC_COSIM_SERVER
export COSIM_LEADERBOARD
echo "policy server: $SPC_COSIM_SERVER"
# the leaderboard loads the agent by its path; it imports nothing of opengigaflow
"$PY" -c "import sys; sys.path.insert(0, '$PD/cosim'); import carla_agent; print('agent:', carla_agent.get_entry_point())" \
    || { echo "ERROR: agent import failed (see traceback above)"; exit 1; }
# the shadow env's eval settings of this run: the defaults unless set, validated against the checkpoint's run
SHADOW_SETTINGS=$(env -u LD_LIBRARY_PATH "$SPC_COSIM_SERVER" --checkpoint "$CKPT" --print-settings) \
    || { echo "ERROR: invalid COSIM_* eval settings for $CKPT (see the message above)"; exit 1; }
# not in the reference: the replay pages in C++ too (render_carla_obs_html.py's port), built before the routes run
if [ "$OBS_HTML" != "0" ] && [ "$LOGGING" = "1" ]; then
    if [ -z "${SPC_COSIM_PAGES:-}" ]; then
        SPC_COSIM_PAGES=$(bash "$PD/scripts/slurm/build_spc_program.sh" spc_cosim_pages | tail -n 1) || exit 1
    fi
    [ -x "$SPC_COSIM_PAGES" ] || { echo "no program at SPC_COSIM_PAGES=$SPC_COSIM_PAGES"; exit 1; }
fi
echo "$SHADOW_SETTINGS" >> "$OUT/run_info.txt"

STAGED=
CLIENT_HOMES=
cleanup_job() {
    # only the servers this job started (children first: the UE4 binary outlives its wrapper shell otherwise)
    for p in $(cat "$OUT/server_pids" 2>/dev/null); do
        pkill -9 -P "$p" 2>/dev/null
        kill -9 "$p" 2>/dev/null
    done
    if [ -n "$STAGED" ]; then
        rm -rf "$STAGED"
        STAGED=
    fi
    if [ -n "$CLIENT_HOMES" ]; then
        rm -rf "$CLIENT_HOMES"
        CLIENT_HOMES=
    fi
}
trap cleanup_job EXIT
trap 'exit 143' TERM INT HUP

if [ -n "$STAGE_DIR" ]; then
    mkdir -p "$STAGE_DIR" && STAGED=$(mktemp -d "$STAGE_DIR/spc_carla_v2.XXXXXX") \
        || { echo "could not make a folder in STAGE_DIR=$STAGE_DIR"; exit 1; }
    stage_start=$SECONDS
    mkdir -p "$STAGED/run" "$STAGED/town_bins" "$STAGED/programs/copy" "$STAGED/programs/lib" || exit 1
    cp -p "$CKPT" "$STAGED/run/" || exit 1
    for run_settings in config_full.yaml config.yaml; do
        [ ! -f "$RUN_DIR/$run_settings" ] || cp -p "$RUN_DIR/$run_settings" "$STAGED/run/" || exit 1
    done
    town_src=${COSIM_TOWN_BIN_DIR:-$DEFAULT_TOWN_BIN_DIR}
    if [ -d "$town_src" ] && ls "$town_src"/opendrive__*.bin >/dev/null 2>&1; then
        cp -p "$town_src"/opendrive__*.bin "$STAGED/town_bins/" || exit 1
        export COSIM_TOWN_BIN_DIR=$STAGED/town_bins
    fi
    cp -p "$SPC_COSIM_SERVER" "$STAGED/programs/copy/" || exit 1
    ldd "$SPC_COSIM_SERVER" 2>/dev/null | awk '$2 == "=>" && $3 ~ /^\// && $3 !~ /^\/(usr\/)?lib(32|64)?\// {print $1, $3}' \
        | while read -r library_name library_path; do
            cp -L "$library_path" "$STAGED/programs/lib/$library_name" || exit 1
        done || { echo "could not copy the libraries of $SPC_COSIM_SERVER"; exit 1; }
    server_name=$(basename "$SPC_COSIM_SERVER")
    printf "#!/bin/sh\nLD_LIBRARY_PATH='%s' exec '%s' \"\$@\"\n" "$STAGED/programs/lib" "$STAGED/programs/copy/$server_name" \
        > "$STAGED/programs/$server_name" && chmod +x "$STAGED/programs/$server_name" || exit 1
    export COSIM_SERVER_BINARY=$STAGED/programs/$server_name
    export CKPT=$STAGED/run/$(basename "$CKPT")
    echo "staged in $STAGED ($(du -sh "$STAGED" | cut -f1)) in $((SECONDS - stage_start)) s"
fi

# CARLA's clients keep the map files a server sends them in $HOME/carlaCache and write each one in place: workers that
# start together on a cache without them could read a file another one is writing. For 0.9.15 the job's home holds a filled
# cache (cluster_env.sh); for 1.0 every worker gets a home of its own (105 MB for Town13), in which its servers also leave
# what they write (.config/Epic, whatever XDG_CONFIG_HOME says)
if [ "$BENCHMARK" = town13_1_0 ]; then
    CLIENT_HOMES=$(mktemp -d "${TMPDIR:-/tmp}/spc_carla_homes.XXXXXX") || { echo "could not make a folder for the workers' homes"; exit 1; }
fi

mapfile -t ROUTE_IDS < <("$PY" -c "
import sys, xml.etree.ElementTree as ET
print('\n'.join(r.attrib['id'] for r in ET.parse(sys.argv[1]).getroot().iter('route')))" "$ROUTES")
TOTAL_ROUTES=${#ROUTE_IDS[@]}
[ -n "$ROUTE_SUBSET" ] && read -r -a ROUTE_IDS <<< "$ROUTE_SUBSET"
# work units = route x seed ("<route id>:<seed>"), pulled dynamically from one shared queue, longest route first
UNITS=()
for seed in "${SEED_LIST[@]}"; do for route_id in "${ROUTE_IDS[@]}"; do UNITS+=("$route_id:$seed"); done; done
TOTAL_UNITS=$((TOTAL_ROUTES * ${#SEED_LIST[@]}))
[ "$WORKERS" -gt "${#UNITS[@]}" ] && WORKERS=${#UNITS[@]}
QUEUE=$OUT/queue
"$PY" - "$ROUTES" "${UNITS[@]}" > "$QUEUE" <<'EOF'
import math, sys, xml.etree.ElementTree as ET
routes_xml, units = sys.argv[1], sys.argv[2:]  # unit = "<route id>:<seed>"
length = {}
for route in ET.parse(routes_xml).getroot().iter("route"):
    pts = [(float(e.get("x")), float(e.get("y"))) for e in route.iter() if e.tag in ("waypoint", "position")]
    length[route.get("id")] = sum(math.dist(a, b) for a, b in zip(pts, pts[1:]))
for unit in sorted(units, key=lambda u: -length[u.split(":")[0]]):
    print(unit)
EOF
[ "$(wc -l < "$QUEUE")" -eq "${#UNITS[@]}" ] || { echo "ERROR: route queue $QUEUE holds $(wc -l < "$QUEUE") of ${#UNITS[@]} route runs"; exit 1; }
: > "$QUEUE.lock"
echo "${#ROUTE_IDS[@]} routes x ${#SEED_LIST[@]} seeds = ${#UNITS[@]} route runs over $WORKERS workers on $NUM_GPUS GPUs, Python threads $OMP_THREADS"
echo "  queue, longest first: $(tr '\n' ' ' < "$QUEUE")"
echo "route,worker,gpu,attempt,start,wall_s,game_s,pace,status,driving_score,seed" > "$OUT/timing.csv"

route_done() {  # 0 when the route json holds a record that is not one of the crash states CaRL resubmits
    "$PY" - "$1" <<'EOF'
import json, sys
try:
    records = json.load(open(sys.argv[1]))["_checkpoint"]["records"]
except Exception:
    sys.exit(1)
crashed = ("Failed - Agent couldn't be set up", "Failed", "Failed - Simulation crashed", "Failed - Agent crashed")
sys.exit(0 if records and all(r["status"] not in crashed for r in records) else 1)
EOF
}

log_route_timing() {  # $1 worker, $2 gpu, $3 route id, $4 attempt, $5 start epoch, $6 result json, $7 seed
    "$PY" - "$@" "$(date +%s)" "$OUT/timing.csv" <<'EOF'
import json, sys, time
w, gpu, route_id, attempt, t0, path, seed, t1, csv_path = sys.argv[1:10]
rec = json.load(open(path))["_checkpoint"]["records"][0]
wall = int(t1) - int(t0); game = float(rec["meta"]["duration_game"]); ds = float(rec["scores"]["score_composed"])
pace = game / wall if wall > 0 else 0.0
with open(csv_path, "a") as f:
    f.write(f"{route_id},{w},{gpu},{attempt},{time.strftime('%H:%M:%S', time.localtime(int(t0)))},{wall},{game:.1f},{pace:.3f},{rec['status']},{ds:.2f},{seed}\n")
print(f"[w{w} gpu{gpu} route{route_id}{' s' + seed if seed else ''}] done: {wall} s wall, {game:.0f} s game, {pace:.2f}x real time, DS {ds:.1f}, {rec['status']}")
EOF
}

WORKER_SERVER_PID=
WORKER_SERVER_GPU=
WORKER_SERVER_LOG=

worker_pin() {  # $1 gpu -> the taskset prefix of that GPU's NUMA node; nothing in a job without GPUs
    [ "$NUM_GPUS" -eq 0 ] || numa_pin_for_gpu "$1"
}

stop_worker_server() {
    if [ -n "$WORKER_SERVER_PID" ]; then
        # children first: killing the wrapper shell first reparents the UE4 binary and leaves it running
        pkill -9 -P "$WORKER_SERVER_PID" 2>/dev/null
        kill -9 "$WORKER_SERVER_PID" 2>/dev/null
        wait "$WORKER_SERVER_PID" 2>/dev/null
        WORKER_SERVER_PID=
        WORKER_SERVER_GPU=
        WORKER_SERVER_LOG=
    fi
}

carla_ready() {  # $1 rpc port
    "$PY" -c "
import carla, sys
try:
    c = carla.Client('localhost', $1); c.set_timeout(10.0); c.get_world().get_map()
except Exception:
    sys.exit(1)" 2>/dev/null
}

ensure_worker_server() {  # $1 worker, $2 gpu, $3 port, $4 server_log, $5 label
    local w=$1 gpu=$2 port=$3 server_log=$4 label=$5
    if [ -n "$WORKER_SERVER_PID" ] && [ "$WORKER_SERVER_GPU" = "$gpu" ] \
        && kill -0 "$WORKER_SERVER_PID" 2>/dev/null && carla_ready "$port"; then
        return 0
    fi
    stop_worker_server
    # only the chase camera needs the renderer; collision sensors and telemetry work under -nullrhi
    local pin render_args=(-RenderOffScreen -nullrhi)
    pin=$(worker_pin "$gpu")
    [ "$CARLA_VIEW" = "1" ] && render_args=(-RenderOffScreen -graphicsadapter="$gpu")
    $pin "${CARLA_SERVER[@]}" "${render_args[@]}" -nosound \
        -carla-rpc-port="$port" -carla-streaming-port=$((port + 1)) > "$server_log" 2>&1 &
    WORKER_SERVER_PID=$!
    WORKER_SERVER_GPU=$gpu
    WORKER_SERVER_LOG=$server_log
    echo "$WORKER_SERVER_PID" >> "$OUT/server_pids"
    local up=1
    for _ in $(seq 1 600); do
        kill -0 "$WORKER_SERVER_PID" 2>/dev/null || { echo "[$label] CARLA server died"; break; }
        carla_ready "$port" && up=0 && break
        sleep 0.5
    done
    # A server that could not bind its port stays alive, and the port then answers from whatever holds it: another
    # job's CARLA server, which two evaluators would drive at once. Never use it
    if [ $up -eq 0 ] && grep -q "Address already in use" "$WORKER_SERVER_LOG" 2>/dev/null; then
        echo "[$label] port $port belongs to another process (bind: Address already in use); this route run is not driven"
        up=1
    fi
    if [ $up -ne 0 ]; then
        echo "[$label] last lines of $WORKER_SERVER_LOG:"; tail -n 20 "$WORKER_SERVER_LOG"
        stop_worker_server
        return 1
    fi
    return 0
}

# CARLA 0.9.15 can freeze without dying: on a large map (Town13) its game thread loops for ever in
# FActorRegistry::PutActorToSleep when it puts an actor to sleep that a scenario has just destroyed (jobs 15100 and
# 15113, docs/cluster.md section 9.3). The evaluator notices after its client's 300 s and then waits as long again for
# every actor it destroys. No route run recovers from such a time-out: this ends the server at the first one, which
# run_route takes for the server's death, and the route is driven again.
watch_for_frozen_server() {  # $1 evaluator log, $2 server pid, $3 label
    while sleep "$FREEZE_POLL_S"; do
        grep -q "time-out of [0-9]*ms while waiting for the simulator" "$1" 2>/dev/null || continue
        echo "[$3] the CARLA server is frozen (time-out in $1); ending it $(date +%H:%M:%S)"
        pkill -9 -P "$2" 2>/dev/null
        kill -9 "$2" 2>/dev/null
        return 0
    done
}

run_route() {  # $1 worker, $2 gpu, $3 route id, $4 attempt, $5 seed: warm CARLA server + one evaluator run, into $OUT/routes/route_<id>_s<seed>
    local w=$1 gpu=$2 route_id=$3 attempt=$4 seed=$5
    local route_dir=$OUT/routes/route_$(printf "%02d" "$route_id")_s$seed
    local port=$((PORT_BASE + w * 50)) tm_port=$((PORT_BASE + 6000 + w * 50))
    local server_log=$route_dir/carla_server_attempt$attempt.log evaluator_log=$route_dir/evaluator_attempt$attempt.log
    local label="w$w gpu$gpu route$route_id s$seed"
    local t_start
    t_start=$(date +%s)
    mkdir -p "$route_dir"
    rm -f "$route_dir/result.json"
    ensure_worker_server "$w" "$gpu" "$port" "$server_log" "$label" || return 1
    local pin log_env=() visible_gpu=$gpu
    pin=$(worker_pin "$gpu")
    [ "$NUM_GPUS" -gt 0 ] || visible_gpu=
    if [ "$LOGGING" = "1" ]; then
        log_env=(COSIM_TELEMETRY="$route_dir/telemetry" COSIM_WORLD_LOG="$route_dir/world_log")
        [ "$CARLA_VIEW" = "1" ] && log_env+=(COSIM_DEBUG_CARLA_VIEW="$route_dir/carla_view")
        [ "$OBS_HTML" != "0" ] && log_env+=(COSIM_OBS_HTML="$route_dir/obs_html")
    fi
    $pin env CUDA_VISIBLE_DEVICES="$visible_gpu" "${log_env[@]}" \
        "$PY" -u "$EVALUATOR" ${EVALUATOR_OPTIONS[@]+"${EVALUATOR_OPTIONS[@]}"} \
        --routes "$ROUTES" --routes-subset "$route_id" --repetitions "$REPETITIONS" \
        --agent "$PD/cosim/carla_agent.py" --agent-config "$CKPT" \
        --checkpoint "$route_dir/result.json" --track MAP --port "$port" --traffic-manager-port "$tm_port" \
        --traffic-manager-seed "$seed" \
        > "$evaluator_log" 2>&1 &
    local evaluator_pid=$!
    watch_for_frozen_server "$evaluator_log" "$WORKER_SERVER_PID" "$label" &
    local watcher_pid=$!
    wait -n 2>/dev/null  # the evaluator, or the server when it dies mid-route or the watcher has ended it
    pkill -P "$watcher_pid" 2>/dev/null; kill "$watcher_pid" 2>/dev/null; wait "$watcher_pid" 2>/dev/null
    if kill -0 "$evaluator_pid" 2>/dev/null; then
        echo "[$label] CARLA server died mid-route; stopping the evaluator"
        pkill -9 -P "$evaluator_pid" 2>/dev/null; kill -9 "$evaluator_pid" 2>/dev/null; wait "$evaluator_pid" 2>/dev/null
    fi
    if ! kill -0 "$WORKER_SERVER_PID" 2>/dev/null; then
        WORKER_SERVER_PID=
    fi
    if ! route_done "$route_dir/result.json"; then
        echo "[$label] no valid route record; last lines of $evaluator_log:"; tail -n 20 "$evaluator_log"
        [ -n "$WORKER_SERVER_LOG" ] && [ -f "$WORKER_SERVER_LOG" ] && { echo "[$label] last lines of $WORKER_SERVER_LOG:"; tail -n 20 "$WORKER_SERVER_LOG"; }
        stop_worker_server
        return 1
    fi
    log_route_timing "$w" "$gpu" "$route_id" "$attempt" "$t_start" "$route_dir/result.json" "$seed"
    [ "$WARM_SERVER" = 1 ] || stop_worker_server
    return 0
}

next_unit() {  # pops the longest remaining route run off $QUEUE under its lock; status 1 once the queue is empty
    (
        flock 9 || exit 1
        unit=$(head -n 1 "$QUEUE")
        [ -n "$unit" ] || exit 1
        tail -n +2 "$QUEUE" > "$QUEUE.next" && mv "$QUEUE.next" "$QUEUE" || exit 1
        echo "$unit"
    ) 9>>"$QUEUE.lock"
}

run_worker() {  # $1 worker: pulls route runs from the queue until empty, reusing its warm CARLA server across healthy routes
    local w=$1 unit route_id seed attempt gpu
    [ -z "$CLIENT_HOMES" ] || { export HOME=$CLIENT_HOMES/w$w; mkdir -p "$HOME"; }  # of this worker's subshell only
    WORKER_SERVER_PID=
    WORKER_SERVER_GPU=
    WORKER_SERVER_LOG=
    while unit=$(next_unit); do
        route_id=${unit%%:*}; seed=${unit##*:}
        for ((attempt = 1; attempt <= MAX_ATTEMPTS; attempt++)); do
            if [ "$attempt" -eq 1 ] && [ -n "$WORKER_SERVER_PID" ]; then
                gpu=$WORKER_SERVER_GPU
            else
                gpu=$(( NUM_GPUS > 0 ? (w + attempt - 1) % NUM_GPUS : 0 ))  # without GPUs the 0 is a label only
            fi
            echo "[w$w] route $route_id${seed:+ seed $seed} attempt $attempt gpu $gpu $(date +%H:%M:%S)"
            run_route "$w" "$gpu" "$route_id" "$attempt" "$seed" && break
            echo "[w$w] route $route_id${seed:+ seed $seed} attempt $attempt failed"
        done
    done
    stop_worker_server
    echo "[w$w] queue empty $(date +%H:%M:%S)"
}

WORKER_PIDS=()
ROUTES_T0=$(date +%s)
for ((w = 0; w < WORKERS; w++)); do
    [ "$w" -gt 0 ] && [ "$STAGGER_S" != "0" ] && sleep "$STAGGER_S"
    run_worker "$w" > "$OUT/worker_w$w.log" 2>&1 &
    WORKER_PIDS+=($!)
done
wait ${WORKER_PIDS[@]+"${WORKER_PIDS[@]}"}
ROUTES_WALL_S=$(( $(date +%s) - ROUTES_T0 ))
rm -f "$QUEUE" "$QUEUE.lock"
cat "$OUT"/worker_w*.log
"$PY" - "$OUT/timing.csv" "$ROUTES_WALL_S" "$WORKERS" "$NUM_GPUS" "${#UNITS[@]}" <<'EOF' | tee -a "$OUT/run_info.txt"
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1]))); wall, workers, gpus, n_routes = (int(x) for x in sys.argv[2:6])
if not rows:
    print(f"speed: no route finished in {wall / 3600:.2f} h wall ({workers} workers on {gpus} GPUs)"); sys.exit(0)
game = sum(float(r["game_s"]) for r in rows); route_wall = sum(int(r["wall_s"]) for r in rows)
per_worker = {}
for r in rows:
    per_worker[r["worker"]] = per_worker.get(r["worker"], 0) + int(r["wall_s"])
print(f"speed: {len(rows)}/{n_routes} route runs in {wall / 3600:.2f} h wall, {workers} workers on {gpus} GPUs; game time {game / 3600:.2f} h; "
      f"per-route pace {game / route_wall:.2f}x real time; busiest worker {max(per_worker.values()) / 3600:.2f} h, "
      f"idlest {min(per_worker.values()) / 3600:.2f} h; route runs/h {len(rows) / (wall / 3600):.1f}")
EOF

# CaRL's parser over the per-route jsons, one subfolder per seed (mean/std over seeds) -> $OUT/aggregate/results.csv
for f in "$OUT"/routes/route_*/result.json; do
    # a route that no attempt finished has no record in the benchmark of BENCHMARKING_DIR, and such a run is no result
    [ -z "$SCORE_SCRIPT" ] || route_done "$f" || continue
    name=$(basename "$(dirname "$f")")
    mkdir -p "$OUT/aggregate/s${name##*_s}" && cp "$f" "$OUT/aggregate/s${name##*_s}/${name%_s*}.json"
done
"$PARSER_PY" "$CARL_WORK_DIR/tools/result_parser.py" --xml "$ROUTES" --results "$OUT/aggregate"
if [ -n "$SCORE_SCRIPT" ]; then
    # the benchmark's own scoring of the same records, by the rules of both leaderboards; it takes one record per route,
    # so one seed at a time
    printf '%s\n' "${ROUTE_IDS[@]}" > "$OUT/planned_routes.txt"
    for seed in "${SEED_LIST[@]}"; do
        [ -d "$OUT/aggregate/s$seed" ] || continue
        "$PY" "$SCORE_SCRIPT" --records "$OUT/aggregate/s$seed" --pattern 'route_*.json' --routes "$ROUTES" \
            --planned "$OUT/planned_routes.txt" --out "$OUT/score/s$seed" > /dev/null \
            || echo "the benchmark's scoring of seed $seed failed (results above are unaffected)"
    done
    rm -f "$OUT/planned_routes.txt"
    "$PY" - "$OUT/score" "${#UNITS[@]}" "${SEED_LIST[@]}" <<'EOF'
import csv, json, os, statistics, sys
folder, route_runs, seeds = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
MEANS, COUNTS = ("driving_score_lb21", "driving_score_lb20", "route_completion"), ("routes", "recorded")
rows = {}
for seed in seeds:
    path = os.path.join(folder, f"s{seed}", "results.json")
    if os.path.isfile(path):
        rows[seed] = json.load(open(path))
if rows:
    mean = {key: statistics.mean(row[key] for row in rows.values()) for key in MEANS}
    recorded = sum(row["recorded"] for row in rows.values())
    with open(os.path.join(folder, "over_seeds.csv"), "w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("seed",) + MEANS + COUNTS)
        for seed, row in rows.items():
            writer.writerow([seed] + [row[key] for key in MEANS + COUNTS])
        writer.writerow(["mean"] + [mean[key] for key in MEANS] + [route_runs, recorded])
    print(f"by the benchmark's score.py, mean over {len(rows)} seeds: DS {mean['driving_score_lb21']:.2f} by Leaderboard 2.1's "
          f"rules, {mean['driving_score_lb20']:.2f} by 2.0's (score/over_seeds.csv)"
          + ("" if recorded == route_runs else f"; INCOMPLETE, {recorded} of {route_runs} route runs have a record: not a result"))
EOF
fi
"$PY" - "$OUT/aggregate" "${#UNITS[@]}" "**/route_*.json" <<'EOF'
import glob, json, os, re, statistics, sys
rows = []  # (seed, route_id, status, DS, RC, IP); seed "" = a run from before the seeds layout
for f in glob.glob(os.path.join(sys.argv[1], sys.argv[3]), recursive=True):
    parent = os.path.basename(os.path.dirname(f))
    seed = parent[1:] if parent.startswith("s") and parent[1:].isdigit() else ""
    for r in json.load(open(f))["_checkpoint"]["records"]:
        rows.append((seed, r["route_id"], r["status"], r["scores"]["score_composed"], r["scores"]["score_route"], r["scores"]["score_penalty"]))
def route_index(route_id):
    m = re.search(r"_(\d+)", route_id)
    return int(m.group(1)) if m else 0
rows.sort(key=lambda r: (int(r[0]) if r[0] else -1, route_index(r[1])))
print(f"\n{len(rows)} route records of {sys.argv[2]} route runs")
for seed, route_id, status, ds, rc, ip in rows:
    print(f"  {('s' + seed) if seed else '-':>3s} {route_id:22s} {status:34s} DS {ds:6.2f} RC {rc:6.2f} IP {ip:5.3f}")
if rows:
    n = len(rows)
    print(f"mean DS {sum(r[3] for r in rows)/n:.2f}  RC {sum(r[4] for r in rows)/n:.2f}  IP {sum(r[5] for r in rows)/n:.3f}  (all {n} route runs)")
    by_seed = {}
    for r in rows:
        by_seed.setdefault(r[0], []).append(r)
    if len(by_seed) > 1:  # the paper-style number: the benchmark DS per seed, mean +- std over the seeds
        ds = {s: sum(r[3] for r in v) / len(v) for s, v in by_seed.items()}
        rc = {s: sum(r[4] for r in v) / len(v) for s, v in by_seed.items()}
        for s in sorted(by_seed, key=lambda s: int(s) if s else -1):
            print(f"seed {s}: DS {ds[s]:.2f}  RC {rc[s]:.2f}  ({len(by_seed[s])} routes)")
        print(f"over seeds: DS {statistics.mean(ds.values()):.2f} +- {statistics.pstdev(ds.values()):.2f}  "
              f"RC {statistics.mean(rc.values()):.2f} +- {statistics.pstdev(rc.values()):.2f}  (population std over {len(by_seed)} seeds, as in results.csv)")
EOF
REPORT_ARGS=()
[ "$OBS_HTML" != "0" ] && REPORT_ARGS+=(--obs-html-dir "$OUT/obs_html")
if [ "$REPORT" = "1" ] && [ "$LOGGING" = "1" ]; then
    "$PARSER_PY" "$PD/scripts/eval/analyze_carla_cosim.py" "$OUT"/routes/route_* "$OUT/report" "${REPORT_ARGS[@]}" || echo "HTML report failed (results above are unaffected)"
fi
# after the report: the gallery links to it when it exists
if [ "$OBS_HTML" != "0" ] && [ "$LOGGING" = "1" ]; then
    env -u LD_LIBRARY_PATH "$SPC_COSIM_PAGES" "$OUT" --routes "$ROUTES" --select "$OBS_HTML" \
        || echo "obs replay gallery failed (results above are unaffected)"
fi
# the pages are rendered: flatten the route folders, keep the logs of the failed (OBS_HTML=all: every) route runs
if [ "$TIDY" = "1" ]; then
    "$PY" "$PD/scripts/eval/tidy_carla_run.py" "$OUT" --keep "$([ "$OBS_HTML" = "all" ] && echo all || echo failures)" \
        || echo "tidy failed (results above are unaffected)"
fi
[ -f "$OUT/report/index.html" ] && echo "report -> $OUT/report/index.html"
[ -f "$OUT/obs_html/index.html" ] && echo "obs replays -> $OUT/obs_html/index.html"
for results in "$OUT/results.csv" "$OUT/aggregate/results.csv"; do [ -f "$results" ] && { echo "results -> $results"; break; }; done
echo "Done -> $OUT"
