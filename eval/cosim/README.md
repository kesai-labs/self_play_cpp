# cosim: what CARLA's leaderboards and nuPlan load

The CARLA and nuPlan evaluations run the policy in this repository's C++ (`src/cosim/README.md`): `spc_cosim_server`
per CARLA route, `spc_nuplan_server` per nuPlan scenario, and the replay pages `spc_cosim_pages`. The simulators
import their agent or planner as a Python class and call it with Python objects, so that class stays Python; this
folder holds it and nothing else:

| File | What |
|---|---|
| `carla_agent.py` | the agent of both CARLA leaderboards (`--agent eval/cosim/carla_agent.py`; `COSIM_LEADERBOARD=1` for Leaderboard 1.0, `2` for 2.0): reads CARLA, sends the route and every tick's snapshot to `spc_cosim_server`, applies its controls |
| `nuplan_planner.py` | nuPlan's planner class (Hydra `planner=opengigaflow_planner`, target `nuplan_planner.OpenGigaFlowPlanner`): reads nuPlan's map and objects (CaRL's route correction, the route's lanes, the roadblock goals, the static objects on lanes), sends them to `spc_nuplan_server`, turns its commands into CaRL's `ActionTrajectory`; its docstring holds the protocol |
| `server_link.py` | starts the C++ server per route or scenario on an inherited socket, and the messages' framing; Python 3.7 |
| `nuplan_worker.py` | nuPlan's worker pool for the simulations (Hydra `worker=forked_pool`, target `nuplan_worker.ForkedWorkerPool`): workers forked from nuPlan's own process at every `map()`, with the scenarios' maps loaded once before the fork; each task's arguments pickled once, as on the way into a Ray worker (that decides nuPlan's scores, see the module); a task that raises or a worker that dies ends the evaluation with its traceback or its scenario |
| `nuplan_config/` | the Hydra configs that plug the planner and the worker pool into nuPlan: `planner/opengigaflow_planner.yaml` (the planner's settings), `worker/forked_pool.yaml` and the challenges `simulation/closed_loop_{nonreactive,reactive}_agents_opengigaflow.yaml`; found through `hydra.searchpath=[file://<eval>/cosim/nuplan_config, ...]` with this folder on `PYTHONPATH` |
| `nuplan_val14_split_logs.txt` | `scenarios 1118`, then the 328 logs of nuPlan's val split that hold the scenarios of CaRL's `val14_split`: the databases `eval_nuplan.sh` copies to the node (the log names of a Val14 run's `runner_report.parquet`, job 12709); a split's list is `nuplan_<split>_logs.txt` |
| `longest6_no_scenarios.xml` | CaRL's longest6 routes without scenarios (`eval_longest6_v2.sh` with `SCENARIOS=0`) |
| `alpasim_eval_405.txt` | the 405 held-out NuRec scenes of AlpaSim's protocol 405 (`eval_alpasim.sh`, the default): alpasim-training's `scene_splits/eval_405.txt` of commit `3b8a0b0`, byte-identical; one `clipgt-<uuid>` per line |
| `alpasim_eval_441.txt` | the 441 scenes of AlpaSim's protocol 441 (`PROTOCOL=441`, the released weights' evaluation): the suite `nurec_curated_val` of the AlpaSim challenge (`data/scenes/sim_suites_curated.csv`, branch `e2e_challenge` of NVlabs/alpasim), the same lines in the same order as alpasim-training's `eval_441.txt` since `2469b83`; holds the 405 |

Python 3.7 (`carla_agent.py`, `server_link.py`: carla_garage's env), standard library, numpy and each simulator's API
only; nothing imports `opengigaflow`. Tests: `eval/tests/cosim/` (the agent against a stand-in CARLA world, with the
messages of the two agents it replaced as the golden, but for the stop waypoints the leaderboard cannot score, which
this agent leaves out; the link with the real servers; the planner's messages, lifecycle and map queries).

**History.** Not in the reference (PufferDrive at commit `c36636c5`), whose co-simulation was a Python package,
`opengigaflow/ocean/cosim/carla/` and `nuplan/`. Its servers and their numerics were ported to C++ on 2026-11-23/24
(`src/cosim/README.md`); what the simulators load moved here on 2026-11-24 from
`eval/opengigaflow/ocean/cosim/`: the two leaderboard agents in one file, the planner with its messages and the
map half of `nuplan_bridge.py` in one, the agents' link with `lb1_protocol.py` in one. The reference's local starters
(`carla/run_evaluator.py`, `carla/lb1/run_evaluator.py`, `carla/lb1/run_leaderboard.sh`) are gone: the job scripts
call the leaderboards' own evaluators.

## CARLA

### Running

All 36 longest6 routes on a node: `scripts/slurm/eval_longest6_v1.sh` (Leaderboard 1.0, CARLA 0.9.10.1, the
`garage` env) and `eval_longest6_v2.sh` (Leaderboard 2.0, CARLA 0.9.15, CaRL's env); the site scripts are
`scripts/kesai/5_` and `6_`. They build `spc_cosim_server` and `spc_cosim_pages`, start CARLA servers and run the
leaderboard's own evaluator per route with this agent. By hand, against a CARLA server you started yourself:

```bash
# Leaderboard 2.0 (CaRL's env, CARLA 0.9.15 at port 2000)
COSIM_LEADERBOARD=2 COSIM_SERVER_BINARY=<repo>/build/release/src/app/spc_cosim_server \
SCENARIO_RUNNER_ROOT=$CARL_WORK_DIR/scenario_runner \
python $CARL_WORK_DIR/original_leaderboard/leaderboard/leaderboard/leaderboard_evaluator.py \
    --routes <routes.xml> --agent eval/cosim/carla_agent.py --agent-config <run>/final_model.safetensors \
    --checkpoint <out>/result.json --track MAP
# Leaderboard 1.0 (the garage env, Python 3.7, CARLA 0.9.10.1; BENCHMARK=longest6: traffic on every spawn point,
# stop-sign penalty 1.0; ROUTES names the route records)
COSIM_LEADERBOARD=1 COSIM_SERVER_BINARY=... BENCHMARK=longest6 ROUTES=<routes.xml> \
SCENARIO_RUNNER_ROOT=$GARAGE_WORK_DIR/scenario_runner \
PYTHONPATH=$CARLA_ROOT/PythonAPI/carla:$CARLA_ROOT/PythonAPI/carla/dist/carla-0.9.10-py3.7-linux-x86_64.egg:$GARAGE_WORK_DIR/scenario_runner:$GARAGE_WORK_DIR/leaderboard \
python $GARAGE_WORK_DIR/leaderboard/leaderboard/leaderboard_evaluator_local.py \
    --routes <routes.xml> --scenarios $GARAGE_WORK_DIR/leaderboard/data/scenarios/eval_scenarios.json \
    --agent eval/cosim/carla_agent.py --agent-config <run>/final_model.safetensors --checkpoint <out>/result.json \
    --track MAP --timeout 600
```

The 0.9.10 egg links `libtiff.so.5`, which newer distros no longer ship (Ubuntu 24.04: `libtiff.so.6` only):
`conda install -n garage "libtiff<4.5"` and the env's `lib/` on `LD_LIBRARY_PATH`, or a link
`libtiff.so.5 -> /usr/lib/x86_64-linux-gnu/libtiff.so.6` in a folder on it (`eval_longest6_v1.sh` does either).
The agent's variables are in `carla_agent.py`'s docstring, the server's (`COSIM_*`: telemetry, world log, replay)
in `src/cosim/README.md`. Three of the agent's change what the policy is shown (`../README.md`, "CARLA Town13
validation"): `COSIM_STATIC_PROPS=1` adds the static props on a driving lane (a construction site's warning sign and
cones) to the partners it sends (default 0), `COSIM_PARKED_CARS=1` those on a parking lane (Leaderboard 2.0's parked
cars; default 0), and `COSIM_OPEN_DOORS=0` leaves out the open door of a vehicle, which on
Leaderboard 2.0 is otherwise a partner of its own beside the vehicle (default 1; the scenario
VehicleOpensDoorTwoWays, which CARLA's bounding boxes do not show).

### Outputs

The leaderboard's `result.json`; with `COSIM_TELEMETRY`, `COSIM_WORLD_LOG`, `COSIM_OBS_HTML` and
`COSIM_DEBUG_CARLA_VIEW` (the job scripts set them per route folder) `telemetry/<route>.csv`,
`world_log/<route>.npz`, `obs_html/<route>.replay.zlib` and `carla_view/<route>.mp4`. A route longer than
`COSIM_OBS_HTML_MAX_STEPS` ticks (20,000 in the job scripts) leaves one more replay file per further part,
`obs_html/<route>.replay.part<k>.zlib` (`COSIM_OBS_HTML_MAX_PARTS`, `../README.md`, "CARLA Town13 validation"). The job scripts render the
pages of the failed route runs (`spc_cosim_pages`) and flatten every route folder (`scripts/eval/tidy_carla_run.py`:
`results.csv` at the top, `routes/route_<id>_s<seed>.result.json` per route run plus `.telemetry.csv` and
`.world_log.npz` of the failed ones, `details/`); `TIDY=0` keeps the route folders.
`scripts/eval/analyze_carla_cosim.py` (`REPORT=1`) builds an HTML report from a run folder: score table worst first,
failure categories, per-route diagnosis, top-down strips over the bin map, speed plots, the videos.

### Leaderboard 1.0 against 2.0

- Target points every **50 m** (`downsample_route(route, 50)`) instead of 200 m, so the sliding goal window is
  denser; junction entries/exits and lane changes are target points in both. Leaderboard 1.0 calls the agent's
  `set_global_plan` after `setup`, 2.0 before.
- Scoring is Leaderboard 1.0's: penalties 0.50/0.60/0.65/0.70 (pedestrian/vehicle/layout/red light), stop sign 1.0
  under `BENCHMARK=longest6`, no min-speed or scenario-timeout infractions, blocked after 180 s, route timeout
  0.8 s/m; `result.json` records carry nine infraction keys.
- The ego is `vehicle.lincoln.mkz2017` (2.0: `mkz_2020`); routes carry weather.
- CARLA 0.9.10 has no `get_stop_waypoints`: the lights' stop waypoints come from the trigger volume (both leaderboards
  use that reading, `light_stop_waypoints`).
- **A stop waypoint the leaderboard can never score is not sent** (2026-12-10; not in the agents this one replaced).
  `RunningRedLightTest` looks at a light only while the ego's centre is within 15 m of the trigger volume's centre, so
  a waypoint farther from that centre than 15 m + the ego's half length + 1 m (the tail the test follows) + 0.6 lane
  widths (the scored line's half width) is left out: 20.55 m for the leaderboards' ego on a 3.5 m lane. In Town13
  that is 50 of 1,370 waypoints, one each at 50 of 1,138 lights (67 to 200 m from the trigger; all others within
  3.4 m): the trigger volume reaches over a lane that leaves the junction, whose waypoint advances to the next
  junction or to the 200 m of `MAX_JUNCTION_ADVANCE_STEPS`. With them the server tied the light to the other
  junction's light as well (29 of the 50 end on another light's stop line) and moved the light's own stop line by
  that distance where the route crosses it (routes 2 and 12 of the Town13 validation: one line by 202.3 m, job
  14772). In Town01 to Town07 and Town10HD no waypoint is farther than 13.5 m from its trigger (246 lights, 400
  waypoints; job 14796, `experiments/scratch/town13_stop_points/light_reach/` on the cluster), so nothing changes
  there.
- The telemetry's `carla_*` ground truth: on 1.0 the server's own criteria on what the agent measures (a collision
  sensor, the ego's lane; `src/cosim/cosim_ground_truth.hpp`), on 2.0 CaRL's criteria run in the agent.

### How the co-simulation works

The agent drives the CARLA vehicle the way the leaderboards prescribe: it only returns a `carla.VehicleControl`
(steer, throttle, brake) from `run_step`, nothing else touches the ego, and the gearbox stays automatic (the
leaderboard resets `manual_gear_shift` on every control). CARLA is the plant: the server's shadow env (the simulator
in co-sim mode: one policy agent, every other agent slot a partner CARLA moves) re-reads pose, speed, yaw rate and
the gear every tick, while acceleration and steering angle stay the jerk integrator's own state.

- **Heading.** The jerk model moves the box centre along its heading, whereas the CARLA car turns about its rear axle,
  so its centre travels up to 13 degrees inside its heading in a tight turn. The policy is therefore given the
  direction of travel as its heading (body heading + the slip the commanded steering gives at
  `rear_axle_to_center_m` ahead of the rear axle); with the body heading it cut every corner (0.6 m at a 7 m radius).
  The replay pages and the world log draw that heading, not CARLA's yaw: when the policy moves its steering at a
  standstill the drawn box turns about its centre (up to 17 degrees/s and 19 degrees in Town13 route 13 of job 14731)
  while the CARLA car stands still (position within 3 cm, yaw within 0.1 degrees once the steering term is taken out).
- **Pedals** (`src/cosim/cosim_pedals.hpp`, the reference's `PedalMap`): constant gains per ego blueprint and gear,
  no feedback (the policy closes the loop), measured open loop on a straight road with each gear held; an unmeasured
  car is refused. For the gear CARLA reports, throttle = the throttle that holds the current speed + the target
  acceleration divided by that gear's acceleration per unit throttle, clipped at zero (CARLA's engine braking makes
  the throttle the main brake too). The brake supplies what exceeds the gear's engine braking, capped at
  `max_engine_braking_mps2` so that hard braking acts at once, and the whole deceleration while the gearbox shifts.
  Steer = path curvature divided by the curvature one unit of steer gives, which falls with speed. A car braked
  below `STANDSTILL_SPEED_MPS` is held on the full brake, reads exactly stopped and starts its acceleration again
  from zero; it never backs up (reversing scored 88.9 against 91.3 driving score on longest6 v1). An automatic
  shift leaves the car without drive for `gear_shift_seconds` (0.5 s on the v1 car), so the policy sees that much
  less remaining yellow than CARLA reports and stops at those lights (`COSIM_PEDAL_YELLOW_MARGIN=0`: CARLA's value;
  the longest6 scripts tag that `_noyellowmargin`). Road grade is not compensated.
- **Bin frame calibration.** The town bins sit a fraction of a metre off the CARLA frame (Town01 0.28 m, Town02
  0.62 m, Town06 1.2 m along x), so every actor would drive that far off CARLA's lane centre. The server fits the
  translation against CARLA's driving waypoints (`driving_waypoints` of the agent's route message) at init (median
  lane residual 0.00 m on Town01-06) and refuses a bin whose lanes do not match the loaded map.
- **Route goals.** The leaderboard's own target points (`set_global_plan`'s sparse plan: junction entries/exits,
  lane changes and a point every 50 or 200 m, the list every leaderboard agent gets); the ego sees the next
  `num_goals` as a sliding window, refilled after every consumed point, so the window shrinks only at the route end.
  The route's first point sits under the ego and is skipped. Each goal's direction is the dense plan's there, and the
  simulator snaps each goal to its nearest direction-matched lane (`find_goal_lane`), so the GPS lane-distance
  observations are live as in training.
- **Not obtainable from CARLA.** A partner's `seconds_stopped` accumulates at the shadow env's step cadence from the
  synced speeds. Partners' yaw rate and acceleration (CARLA's physics) feed only the ego's own observation features.

## nuPlan

### Running

Val14 on a node: `scripts/slurm/eval_nuplan.sh` (site scripts `scripts/kesai/3_` reactive, `4_` non-reactive; all
1118 scenarios in 2 minutes per challenge with 384 workers on a kesai node, `docs/evaluation.md` section 8.1). It builds
`spc_nuplan_server` (named by `NUPLAN_SERVER_BINARY`) and `spc_cosim_pages`, checks where the planner's modules come
from, copies what the simulations read to the node (`STAGE_DIR`), runs nuPlan's `run_simulation.py` with this
folder's configs and worker pool, renders the replay pages and tidies the run; its header lists the settings
(challenge, split, workers, the eval adjustments below as variables). No simulator binding and no torch in nuPlan's
processes: 384 workers with their servers take 207 GB (job 12991, beside 89 GB of copies in the job's memory).
`NUPLAN_RECORD_DIR=<dir>` records every message and reply of a scenario.

### The planner (what the C++ server ports)

- One shadow `Drive` env per scenario with ONE policy agent (the ego) plus `num_agents - 1` partner slots that the
  simulator never spawns or steps. Per planning iteration (dt = the scenario's `database_interval`) the server takes
  nuPlan's ego, tracked objects and lights, recomputes observations, runs the policy on the ego, steps the jerk model
  one dt and answers its intent as acceleration and steering-rate commands for nuPlan's ego plant.
- **Ego plant:** nuPlan's `KinematicBicycleModel` behind CaRL's `one_stage_controller`, exactly like CaRL (the
  challenge presets pin the controller), with the model's own actuator lag. Every step the shadow ego takes nuPlan's
  pose, speed and yaw rate but keeps its own jerk-integrated acceleration and steering (restamping the lagged plant's
  values made the zero-crossing snaps fire every step). The model low-passes both commands (gain dt/(dt+tau), tau
  0.2 s / 0.05 s) and has neither a speed floor nor a stop snap: `bicycle_min_speed_mps` (0 = CaRL's no-reverse
  driving, -2 = Drive's floor) is enforced on the command, and a shadow stop snap commands exactly zero speed. Every
  step checks that nuPlan's acceleration and speed are the model's response to the last command (a perfect-tracking
  controller or other time constants abort the scenario). nuPlan scores comfort at the vehicle centre (rear-axle
  acceleration + d*yaw_rate^2 + d*yaw_accel, d = 1.46 m): `bicycle_center_accel_cap` (CaRL's
  clip_angular_adjustment) reduces the plant's acceleration in turns to stay under the bound, with
  `bicycle_center_accel_cap_margin` for nuPlan's Savitzky-Golay overshoot. Known and left to training: the jerk
  model's kinematic reference is the box centre, nuPlan's bicycle rotates about the rear axle 1.46 m behind it.
- **Route goals** (`goal_source: external`): the centroids of the CaRL-corrected route roadblocks (off-polygon
  centroids moved onto a lane baseline, thinned to `goal_spacing`), from the challenge's route roadblock ids only;
  the planner never reads the logged ego for them. With `sliding_goal_window` (default) the window is refilled after
  every consumed goal. Lights nuPlan does not report are green (training never produces unknown).
- **Start-up jerk caps** (`startup_accel_jerk_cap_mps3` / `startup_brake_jerk_cap_mps3`, 2 m/s^3 each for the first
  `startup_jerk_cap_seconds` = 1.5 s): nuPlan's `ego_lon_jerk` extrapolates at the trajectory edges, so the policy's
  full +4 m/s^3 ramp reads 5.0 m/s^3 (bound 4.13) when it starts at t = 0.
- **Eval adjustments:** `vru_size_pad_m` (0.8 m added to pedestrian and bicycle boxes in the policy's observation:
  training spawns nothing below 0.8 x 0.8 m; nuPlan scores the true boxes), `obs_lane_width_clip_min_m` /
  `_max_m` (2.85-4.4 m, the CARLA training maps' range; nuPlan's connectors reach 50 m), `stop_signs_enabled: false`
  (the city bins export TURN_STOP zones as stop signs).
- **City bins** (`nuplan__<map>.bin` in `city_bin_dir`) carry lane graphs (123Drive's bin_factory: directed Dijkstra
  over lane connectivity; Las Vegas 4583 lanes, 84 MB), so the GPS lane-distance goal columns are live here too. To
  rebuild them from a 123Drive checkout:
  `uv run convert --preset nuplan --map_only --py123d_path <nuplan>/py123d_output --output <nuplan>/maps`.
  The server places nuPlan's map frame on a bin through its origin (`<bin>.origin.json`, registered once from the
  map's landmarks when missing).
- **Not obtainable from nuPlan:** tracked objects carry no acceleration or angular velocity (zeros are exact for
  partners, the ego's come from `EgoState.dynamic_car_state`); a partner's `seconds_stopped` is counted per track
  token at 10 Hz from the planner's history buffer on, starting over when a track leaves the detections.

### Pages and run layout

- `COSIM_OBS_HTML=all|failures|infractions|0` (`eval_nuplan.sh`: `infractions`): one interactive replay per selected
  scenario in `$GROUP/obs_html/` with the exact observation the policy received each step, its outputs and the
  encoder's max-pool winners (road geometry within 250 m of the driven path); `failures` renders the scenarios
  scoring below `COSIM_OBS_HTML_MAX_SCORE` (0.9), `infractions` the collision, drivable-area, direction and progress
  failures. `scripts/eval/nuplan_page_data.py` reads nuPlan's parquet metric files into `obs_html/page_data.json`,
  then `spc_cosim_pages --nuplan` renders the pages (`s<score>_<flags>_<type>_<token>.html`) and `index.html`; every
  replay is deleted afterwards (a page embeds its replay and is re-rendered from itself). By hand:
  `<nuPlan python> scripts/eval/nuplan_page_data.py $GROUP && spc_cosim_pages --nuplan $GROUP --max-score 0.9`.
- nuPlan's ground-truth videos are opt-in: `CALLBACKS="[simulation_log_callback, carl_visualization_callback]"`
  (14 GB for Val14); the kept simulation logs render the same view offline (`analyze_nuplan_cosim.py`).
- After the run `scripts/eval/tidy_nuplan_run.py` (`TIDY`, default on) flattens `$GROUP` to `overview.csv` (CLS,
  sub-metrics, loss importance), `scenarios.csv` (worst first), `obs_html/`, `simulation_log/<token>.msgpack.xz` of
  the selected scenarios and `details/` (`aggregated_metrics.csv`, `metrics/`, the Hydra configs, the runner report,
  the job log): a Val14 run shrinks to about 220 files and 0.2 GB. `scripts/eval/nuplan_run_layout.py` resolves both
  layouts for the analysis scripts.
