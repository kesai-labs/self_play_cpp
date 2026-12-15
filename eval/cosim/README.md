# cosim: what CARLA's leaderboards and nuPlan load

The CARLA and nuPlan evaluations run the policy in this repository's C++ (`src/cosim/README.md`): `spc_cosim_server`
per CARLA route, `spc_nuplan_server` per nuPlan scenario, and the replay pages `spc_cosim_pages`. The simulators
import their agent or planner as a Python class and call it with Python objects, so that class stays Python; this
folder holds it and nothing else:

| File | What |
|---|---|
| `carla_agent.py` | the agent of the three CARLA leaderboards (`--agent eval/cosim/carla_agent.py`; `COSIM_LEADERBOARD=1` for Leaderboard 1.0, `2` for 2.0, `2.1` for 2.1 on CARLA 1.0): reads CARLA, sends the route and every tick's snapshot to `spc_cosim_server`, applies its controls |
| `nuplan_planner.py` | nuPlan's planner class (Hydra `planner=opengigaflow_planner`, target `nuplan_planner.OpenGigaFlowPlanner`): reads nuPlan's map and objects (CaRL's route correction, the route's lanes, the roadblock goals, the static objects on lanes), sends them to `spc_nuplan_server`, turns its commands into CaRL's `ActionTrajectory`; its docstring holds the protocol |
| `server_link.py` | starts the C++ server per route or scenario on an inherited socket, and the messages' framing; Python 3.7 |
| `nuplan_worker.py` | nuPlan's worker pool for the simulations (Hydra `worker=forked_pool`, target `nuplan_worker.ForkedWorkerPool`): workers forked from nuPlan's own process at every `map()`, with the scenarios' maps loaded once before the fork; each task's arguments pickled once, as on the way into a Ray worker (that decides nuPlan's scores, see the module); a task that raises or a worker that dies ends the evaluation with its traceback or its scenario |
| `nuplan_config/` | the Hydra configs that plug the planner and the worker pool into nuPlan: `planner/opengigaflow_planner.yaml` (the planner's settings), `worker/forked_pool.yaml` and the challenges `simulation/closed_loop_{nonreactive,reactive}_agents_opengigaflow.yaml`; found through `hydra.searchpath=[file://<eval>/cosim/nuplan_config, ...]` with this folder on `PYTHONPATH` |
| `nuplan_val14_split_logs.txt` | `scenarios 1118`, then the 328 logs of nuPlan's val split that hold the scenarios of CaRL's `val14_split`: the databases `eval_nuplan.sh` copies to the node (the log names of a Val14 run's `runner_report.parquet`, job 12709); a split's list is `nuplan_<split>_logs.txt` |
| `longest6_no_scenarios.xml` | CaRL's longest6 routes without scenarios (`eval_longest6_v2.sh` with `SCENARIOS=0`) |
| `alpasim_eval_405.txt` | the 405 held-out NuRec scenes of AlpaSim's protocol 405 (`PROTOCOL=405` of `eval_alpasim.sh`, the default until 2026-12-15): alpasim-training's `scene_splits/eval_405.txt` of commit `3b8a0b0`, byte-identical; one `clipgt-<uuid>` per line |
| `alpasim_eval_441.txt` | the 441 scenes of AlpaSim's protocol 441 (`eval_alpasim.sh`, the default since 2026-12-15, and the released weights' evaluation): the suite `nurec_curated_val` of the AlpaSim challenge (`data/scenes/sim_suites_curated.csv`, branch `e2e_challenge` of NVlabs/alpasim), the same lines in the same order as alpasim-training's `eval_441.txt` since `2469b83`; holds the 405 |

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
# Leaderboard 2.1 (CARLA 1.0 at port 2000, the environment of ../README.md, "Town 13 1.0")
COSIM_LEADERBOARD=2.1 COSIM_SERVER_BINARY=... COSIM_TOWN_BIN_DIR=<repo>/experiments/carla_large_maps \
PYTHONPATH=$BENCHMARKING_DIR:$CARLA_ROOT/PythonAPI/carla \
python $BENCHMARKING_DIR/leaderboard/leaderboard_evaluator.py --timeout 600 \
    --routes $BENCHMARKING_DIR/data/routes_validation.xml --routes-subset <id> --agent eval/cosim/carla_agent.py \
    --agent-config <run>/final_model.safetensors --checkpoint <out>/result.json --track MAP
```

The 0.9.10 egg links `libtiff.so.5`, which newer distros no longer ship (Ubuntu 24.04: `libtiff.so.6` only):
`conda install -n garage "libtiff<4.5"` and the env's `lib/` on `LD_LIBRARY_PATH`, or a link
`libtiff.so.5 -> /usr/lib/x86_64-linux-gnu/libtiff.so.6` in a folder on it (`eval_longest6_v1.sh` does either).
The agent's variables are in `carla_agent.py`'s docstring, the server's (`COSIM_*`: telemetry, world log, replay)
in `src/cosim/README.md`. Four of the agent's change what the policy is shown (`../README.md`, "CARLA Town13
validation"): `COSIM_STATIC_PROPS=1` adds the static props on a driving lane (a construction site's warning sign and
cones) to the partners it sends (the agent's default 0; the Town13 validation job sets 1), `COSIM_PARKED_CARS=1`
those on a parking lane (Leaderboard 2.0's parked cars; 0, and 1 in the Town13 job), `COSIM_PARKED_HORIZON_S=<s>` leaves out
parked vehicles that the ego could not be at within that time (unset: sent at any distance; the Town13 job sets 3), and
`COSIM_OPEN_DOORS=0` leaves out the open door of a vehicle, which on
Leaderboard 2.0 is otherwise a partner of its own beside the vehicle (default 1; the scenario
VehicleOpensDoorTwoWays, which CARLA's bounding boxes do not show). One of the server's does too:
`COSIM_BRAKE_LIMIT_MPS2` (not in the reference; unset: its 5 m/s^2; the jobs set 7 for such a run) tells a run trained with
`env.brake_limit_random_max_mps2` what its car can brake and lets the shadow env brake that hard (`src/cosim/README.md`;
CARLA's cars brake at about 7 m/s^2 at full pedal, "What CARLA 0.9.15's vehicles brake at full pedal" below),
`COSIM_STEER_LIMIT_RAD` and `COSIM_LATERAL_LIMIT_MPS2` (not in the reference; unset: its 0.55 rad and 4 m/s^2; the jobs set 0.83
and 7 for a run trained up to them) are the same for
how far its car steers and how hard it corners, for a run trained with those limits drawn (`src/cosim/README.md`, "What a run
with the car's options is told"), and
`COSIM_ACCEL_LIMIT_MPS2` (not in the reference; unset: its 2.5 m/s^2, C_acc 1; the jobs set 2.6) tells any run what its car can
accelerate at, as the C_acc every run is trained with, within the run's trained range: [1.665, 3.75], or up to 2.5 ×
`env.accel_scale_random_max` for a run trained with that key ("What throttle the policy's strongest
request gives" below).

**Static props: the box a prop is sent with is not CARLA's.** CARLA 0.9.15 reports the bounding box of a static
prop wrongly once the prop is turned: `actor.bounding_box.extent` is the prop's own half sizes (L, W) turned as a
vector by the actor's yaw t, (|L cos t - W sin t|, |L sin t + W cos t|), and the box's rotation is the actor's yaw
once more (what a box made from two opposite corners of the turned box gives; CARLA's source was not read). That
is the prop's box at yaw 0 and 180 only. At 90 degrees the half sizes are swapped, and with the two yaws added it is still
the right rectangle, described as a vehicle 1.8 m long and 4.8 m wide that points across the road; at 45 degrees a
parked car is reported 2.2 m by 4.7 m and a cone has no length; at 15 degrees a parked car is 4.2 m by 2.9 m and
was sent with a yaw of 30. Measured 2026-12-11 in a local CARLA 0.9.15 (each prop spawned at yaw 0, 15, 30, 45, 90, -89.8, 180 and
200; `world.get_level_bbs` returns the right box, but without the actor it belongs to). The box's centre and height
are right, the centre's offset that of the mesh at scale 1. CaRL's observation draws the reported boxes
(`bev_observation.py`). The agent therefore keeps the props' own half sizes, as CARLA reports them at yaw 0
(`STATIC_PROP_HALF_SIZES_M`: the twelve props that scenario_runner's scenarios and the route files' `blocker_model`
spawn, without dirt; `PARKED_MESH_HALF_SIZES_M`: the eight meshes of the leaderboard's parked cars at scale 1, sent
times the actor's `scale`, 0.9), and sends a prop as that box at the actor's yaw; a prop of another kind is refused
with the way to measure it. A parked car's front is its actor's +x (pictures of the eight meshes beside a
vehicle), so its yaw is the car's heading. The policy reads a partner's heading, length and width and was trained
with vehicles longer than wide: a prop that is longer across its x axis (the sign trailer, 2.4 m by 2.9 m; a food
cart; a bus stop) is sent as the same rectangle with the long side as its length and the yaw turned by 90 degrees.
Until 2026-12-11 the agent sent CARLA's box with both yaws added (every run up to job 14977).

### Outputs

The leaderboard's `result.json`; with `COSIM_TELEMETRY`, `COSIM_WORLD_LOG`, `COSIM_OBS_HTML` and
`COSIM_DEBUG_CARLA_VIEW` (the job scripts set them per route folder) `telemetry/<route>.csv`,
`world_log/<route>.npz`, `obs_html/<route>.replay.zlib` and `carla_view/<route>.mp4`. The job scripts keep a whole
route in the one replay file (`COSIM_OBS_HTML_COMPACT=50`: of a tick the ego, its 50 nearest partners at most and
the traffic controls near the route; `COSIM_OBS_HTML_MAX_STEPS=100000`). A route longer than `COSIM_OBS_HTML_MAX_STEPS` ticks leaves one more
replay file per further part, `obs_html/<route>.replay.part<k>.zlib` (`COSIM_OBS_HTML_MAX_PARTS`, `../README.md`,
"CARLA Town13 validation"). The job scripts render the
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
  from zero; it backs up only with `COSIM_PEDAL_REVERSE=1` (the next item; the reference's reversing scored 88.9
  against 91.3 driving score on longest6 v1 and was removed there). An automatic
  shift leaves the car without drive for `gear_shift_seconds` (0.5 s on the v1 car), so the policy sees that much
  less remaining yellow than CARLA reports and stops at those lights (`COSIM_PEDAL_YELLOW_MARGIN=0`: CARLA's value;
  the longest6 scripts tag that `_noyellowmargin`). Road grade is not compensated.
- **The reverse gear** (`COSIM_PEDAL_REVERSE`: 0 in the server and on longest6, 1 on Town13 validation; not in the
  reference at the port's commit, built after its `COSIM_PEDAL_REVERSE` of commit 73ffdcbb;
  `src/cosim/cosim_plant_hold.hpp`). A standing ego (slower than 0.1 m/s) whose intended acceleration is negative is
  driven with CARLA's `VehicleControl.reverse`: the pedal map then works along the direction of travel with the
  reverse gear's gains, the steer is the forward one, and a positive acceleration slows the car until it stands, from
  where it starts forwards in first gear. Backwards the pedals are never asked for more than what reaches the jerk
  model's floor in one tick, (`MAX_BACKWARD_SPEED` - speed) / dt: training clips the speed at 2 m/s. With 0 a negative
  intended acceleration at standstill holds the car on the brake, as in the reference. The server's reply carries
  `"reverse"`; with the setting the telemetry has five more columns (`plant_speed,steer,throttle,brake,reverse`) and
  the route's summary line the reverse gear as gear -1 and `yaw_rate_gain_reverse` (realised over commanded yaw rate
  on the ticks faster than 0.5 m/s backwards: 1 = the steer turns the car as the gains say, a negative value = the
  wrong way). Measured on 2026-12-11 in local servers (`experiments/scratch/reverse_gear/`: 20 Hz, a straight flat
  lane):
  - *The reverse gears' gains are measured, not the reference's.* The 2.0 car (CARLA 0.9.15) starts to move at 0.19
    throttle and holds 1.0, 1.5 and 2.0 m/s at 0.20, 0.25 and 0.28 (the reference: 0.21 at every speed), answers a
    change of throttle with 3.5 to 4.3 m/s^2 per unit (4.8), and with the throttle released brakes 0.49 m/s^2 per m/s
    of speed (the reference's form, the holding throttle's worth: 1.0 m/s^2 at every speed). The 1.0 car (CARLA
    0.9.10; the benchmark runs 0.9.10.1) stands at 0.22 and starts at 0.25 (the reference's 0.20 does not move it),
    holds the three speeds at 0.22, 0.25 and 0.27, gives 3.9 to 4.4 m/s^2 per unit and brakes 0.56 m/s^2 per m/s.
    Neither gearbox takes time between the directions (gear -1 is reported after one and two ticks, the car moves
    after 0.2 s). The steer needs no reverse gain: at 1 and 2 m/s a unit of steer (0.05 to 0.4 held) gives a
    curvature of 0.39 to 0.45 1/m backwards and 0.39 to 0.43 forwards, on both cars.
  - *Below about 1.5 m/s any brake stops the car at once, in both directions.* From 1 m/s a brake of 0.01 stops the
    2.0 car within 0.1 s (the 1.0 car within 0.2 s); from 2 m/s a brake of 0.01 to 0.1 slows it by 1.0 to 1.4 m/s^2
    for half a second and then stops it within two ticks. A gentle stop at walking speed is the throttle's alone.
  - *The floor holds.* A scripted request to back up (0.5, 1.5 and 4 m/s^2) settles at 2.000 m/s without a brake
    tick (with the reference's gains at 1.98 m/s); taking the excess back over 2, 4 or 10 ticks instead of one is no
    better.
  - *Closed loop* (Town13 validation route 0 seed 0 through the job script, the first 192 s). With the reference's
    gains the car rolled on when the policy asked it to slow down gently backwards: over 572 such ticks it asked for
    0.40 and got 0.16 m/s^2, and after the first such request of a back-up the car went 1.15 m further on average
    (2.8 m at most, once to 1.1 m before the car behind it), because a request below the assumed engine braking met
    neither pedal. With the measured gains it went 0.47 m (0.5 s) further, and asked to go faster backwards it got
    0.69 for 0.63 m/s^2 (before: 0.48 for 0.67). `yaw_rate_gain_reverse` was 0.92, 1.05 and 1.07 in three runs (the
    forward gain 1.02 to 1.04). The policy uses the gear: 9 to 31 back-ups in 192 s.
  - *The heading the policy is shown turned against its steer backwards* (job 14998, route 7 seed 0, measured
    2026-12-11). The car itself turns as commanded (2,197 of 2,198 reverse ticks with the commanded sign, gain 1.07),
    and the policy steers the way that works backwards (84 to 86 % of its lateral actions). But the shadow env told
    the ego its travel heading, CARLA's yaw + atan(`rear_axle_to_center_m` × curvature): the term follows the steer at
    once (up to 14.6°) and backwards points against the turn the steer starts. The shown heading moved against the
    commanded direction on 44 % of the reverse ticks (62 % below 1 m/s; forwards above 3 m/s 3 %), e.g. -5.0° turned
    and +8.5° shown while the steer wound up over 0.8 s. Training's heading has no such term. **The fix,
    `COSIM_SLIP_FORWARD_ONLY=1`** (user, 2026-12-11: "Can you fix it?"; the server's default 0, the reference's; on by
    default on Town13 validation, where the ego can back up; longest6 keeps 0): the ego is told CARLA's yaw while it
    stands or backs up, and the slip only forwards, in proportion to the speed up to 0.5 m/s and whole from there, so
    that the heading does not jump where the car starts or stops. Fading it in forwards rather than out backwards puts
    the remaining jumps against the turn at the forward stops, where the steer is small (in that run median 0.8°, 12
    of 83 stops above 5°), not at the ends of the back-ups (median 7.6°, 48 of 68 above 5°). Driven on the dev PC
    (route 7 seed 0, the first 4,100 ticks, once with and once without; `experiments/scratch/reverse_steering/`): the
    told heading turned against the commanded turn on 0.8 % of the reverse ticks (43.5 % without), and the policy
    backed up nearly straight, 2.6° per back-up in the median and 3.5° at most with its steer within -0.03 to +0.16,
    where without it steered to full lock both ways and turned the car 10 to 29° per back-up. `run_info.txt`:
    `slip_forward_only`; a results folder whose value is not its benchmark's default gets `_slipalways` (Town13) or
    `_slipforward` (longest6). `docs/history/town13_val.md`, "Backing up: the heading the policy is shown turns
    against its steer".
  - *Slowing down backwards stops the car at once* (the same run): asked for 0.57, 1.67 and 1.78 m/s^2 (the last on
    the ticks with brake) it got 2.26, 4.73 and 6.05; speeding up backwards it got 1.01 for 1.32. 41 of the run's 70
    back-ups start one tick after a forward creep of 0.3 to 1.1 m/s was stopped within one tick by a brake of
    mostly 0.001 to 0.008.
- **Forwards at walking speed the car creeps on when it is asked to slow down gently** (found with the above on
  2026-12-11, not changed). First gear's assumed engine braking is the holding throttle's worth, 1.3 to 2.0 m/s^2;
  with the throttle released the 2.0 car brakes 0.87 m/s^2 per m/s of speed (the 1.0 car 0.66). Slower than about
  2 m/s a request of less than that 1.3 m/s^2 therefore lowers the throttle and touches no brake: on the route start
  above, 660 ticks slower than 2 m/s asked for 0.72 and got 0.07 m/s^2 (the second run: 410 ticks, 0.77 and 0.19),
  and the ego crept on at 0.2 to 0.5 m/s for 25 s while the policy asked it to stop. With first gear's measured
  value in the reverse gear's form (a try-out binary, one run) those requests stopped the car (15 such ticks, got
  1.8 for 0.44 m/s^2) and it stood still where it had crept. The forward gears are the reference's and every longest6
  number was driven with them: a change is the user's call.
- **What CARLA 0.9.15's vehicles brake at full pedal** (measured 2026-12-11 in a local server: Town04, the
  leaderboard's 20 Hz, brake 1.0 and throttle 0 held from 5 to 36 m/s, all 41 vehicle blueprints;
  `experiments/scratch/town13_hard_brake/brake_sweep.py` and `brake_sweep_table.py`). The training's floor is
  -5 m/s² (`ACCEL_LONG_LIMIT`), and the pedal map turns it into brake 0.66 on the Leaderboard 2.0 ego (0.22 ×
  (5 - 2.0)): 5.5 m/s² from 20 to 15 m/s, against 7.0 at 1.0. At full pedal the 23 cars brake at 6.6 to 7.5 m/s²
  above 15 m/s (median 7.0 to 7.7 by speed band; the ego 6.9 to 7.3; 100 to 0 km/h in 50 to 58 m, the ego 54.7 m;
  130 km/h in 88 to 98 m), 8 at 10 to 15 m/s, 10 at 5 to 10 m/s, and 20 m/s² and more below 5 m/s (beyond any tyre:
  CARLA's low-speed stop, also in the traffic manager's cars). Three electric cars brake harder at speed (Tesla
  Model 3 12.6, Audi e-tron 11.3, Cybertruck 11.1 m/s² at 25 to 30 m/s; Prius 9.2), the vans at 6, the trucks at
  5.3 (Carla Cola), 2.8 (European HGV) and 2.4 (fire truck); the motorcycles stop at 30 m/s² (3 g) at every speed
  and the bicycles erratically. The brake takes 0.15 to 0.4 s to act fully (a jerk of about 30 m/s³), and a
  downshift during the stop adds engine braking (peaks of 9 to 14 m/s² for a few ticks). The traffic manager's cars
  stop the same way: HardBreakRoute's charger in route 13 of job 14799 held 7.0 to 7.4 m/s² at 20 m/s, peaked
  after its downshifts and stopped from 7 m/s within 0.3 s (`docs/history/town13_val.md`, "Cars ahead that brake
  hard").
- **What CARLA 0.9.15's vehicles accelerate at full throttle** (measured 2026-12-11 the same way: a standing start
  with throttle 1.0 and the automatic gearbox over 205 m, the bands above the speed reached there from a set and
  held speed; `accel_sweep.py`, `accel_sweep_table.py` beside the brake scripts). The training's cap is 2.5 m/s² ×
  C_acc (1.67 to 3.75; in the CARLA evaluations 2.5, since 2026-12-12 2.6), the same at every speed. The 25 cars by speed band (median;
  the Leaderboard 2.0 ego in brackets): 3.7 m/s² at 0 to 5 m/s (3.9), 5.7 at 5 to 10 (6.1), 5.1 at 10 to 15 (6.0),
  3.9 at 15 to 20 (4.2), 3.3 at 20 to 25 (3.4), 2.7 at 25 to 30 (2.7), 2.1 at 30 to 35 (2.3), 1.9 at 35 to 40
  (2.2); the peak over 0.5 s is 7.4 (7.5), 0 to 100 km/h takes 6.8 s (6.6 s; 4.4 to 9.8 s over the cars). Above
  10 m/s that is constant power, acceleration × speed of 65 to 75 W/kg (the ego 75); below, a cap of about 6. The
  Tesla Model 3 and the Cybertruck hold 5 to 7 m/s² up to 40 m/s (190 W/kg), the vans reach 3.6 and fall to 1.2 at
  25 to 30 m/s (0 to 100 km/h in 10.4 to 12.8 s), the three big trucks 1.0 to 1.7 above 5 m/s and 0.4 to 0.8 above
  25 m/s. From rest the ego does nothing for 0.5 s (the gearbox engages), then starts at 9 m/s².
- **What throttle the policy's strongest request gives** (2026-12-11; the user: "iirc than the fastest acceleration
  the model does by default does not translate to 1.0 throttle"). The pedal map's gains for the Leaderboard 2.0 ego
  (`cosim_pedals.cpp`, throttle = holding throttle + acceleration / gain) give for the cap of 2.5 m/s² (C_acc 1)
  throttle 0.87 at rest, 0.64 to 0.73 in gears 1 to 3 (2.6 to 17 m/s), 0.78 to 0.81 in gear 4, 0.95 to 0.96 in gear
  5 and 1.0 in gear 6 (above 24.5 m/s); the linear map reaches throttle 1.0 at 5 to 7 m/s² in gears 1 to 3. Driven,
  job 14998 (`k_0151_1000`, all 60 Town13 route runs, the telemetry's forward ticks) never gave full throttle: at
  most 0.85 slower than 2 m/s and 0.70 to 0.79 from 2 to 20 m/s, 99 % of the ticks at most 0.70 to 0.80. With
  `COSIM_ACCEL_LIMIT_MPS2=3.75` (C_acc 1.5, the most any run is trained with) the strongest request gives 1.0 at
  rest, 0.73 to 0.86 in gears 1 to 3 and 0.94 to 1.0 from gear 4 on; between 2.6 and 17 m/s the car keeps 2 to 3
  m/s² the policy cannot ask for without a C_acc above its trained range, which the simulator refuses. Braking needs
  no such setting: with `COSIM_BRAKE_LIMIT_MPS2=7` the strongest request gives brake 1.0 in every gear (from
  -6.55 m/s² on), and the car brakes 7 m/s² and more at full pedal at every speed (above).
  At the default cap of 2.6 m/s² (2026-12-12) the strongest request gives, by the map and, in brackets, as `k_0162_1000`
  reached it on Town13 (job 15100, at speeds that only one gear covers): gear 1 0.89 at rest (0.88) and 0.68 to 0.71
  from 2 m/s on, gear 2 0.65 to 0.71 (0.70), gear 3 0.70 to 0.74 (0.71), gear 4 0.79 to 0.83 (0.80), gear 5 0.97 to 0.98
  (0.97), gear 6 1.0 (1.0); 0.01 to 0.02 more than at 2.5. Full throttle would take a cap of 3.1 at rest and 5.2 to 5.5
  in gear 1 from 2.6 m/s on, 5.0 to 7.3 in gear 2, 4.9 to 5.1 in gear 3, 3.6 to 4.2 in gear 4 and 2.7 to 2.8 in gear 5.
  Scripts on `jaeger-home`: `experiments/scratch/throttle_by_gear/` (`pedal_map_throttle.py`, `telemetry_throttle.py`).
- **A higher cap makes the car slower** (measured 2026-12-12 on the Town13 telemetry, 60 route runs each, the told
  braking limit 7). Told 2.5 m/s² the policy asks for all of it; told 2.95 and more it stops asking at about 1.5 m/s²,
  whether its training knew such caps (`k_0162_1000`) or not (`k_0161_1000`):

  | Model, told cap (job) | 0 to 8 m/s, median | fastest tenth | ticks asking above 2.0 m/s² | above 3.0 |
  |---|---|---|---|---|
  | `k_0161_1000`, 2.5 (15024) | 3.95 s | 2.80 s | 23.7 % | 0 |
  | `k_0161_1000`, 3.75 (15027) | 5.50 s | 4.00 s | 1.3 % | 0.64 % |
  | `k_0162_1000`, 2.5 (15035) | 4.20 s | 2.85 s | 28.0 % | 0.01 % |
  | `k_0162_1000`, 2.95 (15089) | 5.35 s | 3.55 s | 3.3 % | 0 |
  | `k_0162_1000`, 6.1 (15032) | 6.00 s | 4.00 s | 2.1 % | 1.03 % |

  At 2.6, 2.7 and 2.9 (jobs 15100, 15098 and 15099) `k_0162_1000` launches in 4.25, 4.20 and 5.45 s (fastest tenth 2.80,
  2.80 and 3.45), and 26.1, 18.3 and 4.3 % of the ticks ask for more than 2.0 m/s²
  (`experiments/scratch/throttle_by_gear/launches_by_limit.py` on `jaeger-home`).
  The launches are those without a touch of the brake; the shares are of the ticks asking for more than 0.2 m/s² at 6
  to 9.5 m/s, where second gear's gain turns the throttle back into the request (exact against the integrated actions
  at 2.5). Not the harness: the throttle follows the policy's actions tick by tick, and these go to 0 at 1.5 to 1.7
  m/s². The cause is the comfort term, which counts a step above 3.0 m/s² (shown on 2026-12-14 without CARLA, in the world
  the policies train in: a launch stops at the last gas step below 3, whatever that step's size and the comfort weight, and
  at 1.7 with the mean action every 0.05 s; `docs/history/launch_accel.md`; `env.comfort_ignores_gas` trains without that
  count, off by default, run `k_0171_2000`, `sim/README.md`, "Gas and the comfort term"). A cap of 2.5 keeps the car below
  it whatever the policy asks; above it the policy has to keep away itself, and one training step of full jerk adds 1.2
  m/s² (4 m/s³ over 0.3 s), so from 1.8 on another push would cross it. The highest cap that cannot cross it is 3.0
  itself: the test is a strict > 3.0f, and 3.0 told gives a cap of exactly 3.0f (2.5f × 1.2f). The measured switch lies
  just below: on longest6 v2 (`k_0162_1000`, 108 route runs each; launches by their speed alone: from the last tick
  below 0.3 m/s to 8 m/s without slowing) the policy uses the whole cap up to 2.7, begins to hold back at 2.8 and does
  so from 2.9 on. It sees the cap only as a smooth input, which fits a switch somewhat before 3.0:

  | Told cap (job) | median | fastest tenth | slowest quarter from | launches under 3.5 s |
  |---|---|---|---|---|
  | 2.5 (15034) | 2.95 s | 2.75 s | 3.70 s | 73 % |
  | 2.6 (15096) | 2.95 s | 2.70 s | 3.90 s | 70 % |
  | 2.7 (15094) | 2.85 s | 2.60 s | 3.50 s | 73 % |
  | 2.8 (15097) | 2.90 s | 2.55 s | 4.45 s | 64 % |
  | 2.9 (15095) | 5.00 s | 2.80 s | 6.95 s | 24 % |
  | 2.95 (15088) | 4.80 s | 3.20 s | 6.75 s | 15 % |
  | 6.1 (15031) | 5.55 s | 3.90 s | 7.65 s | 9 % |

  So a higher cap gains at most 0.2 s per launch (2.7 and 2.8, the fastest tenth), and no longest6 score shows it:
  -3.4 to +2.6 DS against 2.5 at 2.6 to 2.95, with standard errors of 1.7 to 2.6. Nor does one on Town13 (jobs 15100,
  15098, 15101, 15099 and 15089 at 2.6 to 2.95): route completion 32.7 to 42.4 % and a normalized driving score of 8.5 to
  10.9, against 37.2 % and 9.7 at 2.5. The jobs' default is 2.6 since then (user; `eval/README.md`, "The goal radius").
  The comfort weight is only a small part of the cause: told 6.1 with an α_comfort of 0 (job 15127; 0.05 in every other
  evaluation, training draws U(0, 0.1)) a Town13 launch takes 5.30 s, 6.00 s with 0.05 and 4.00 s at a cap of 2.6.
- **The C_acc range that would cover the ego** (worked out 2026-12-11; `k_0162_1000` trains C_acc up to 3.0 with
  `env.accel_scale_random_max`, `sim/README.md` "The range of the acceleration limit"). Its full throttle by speed band (above) in units of 2.5 m/s²: 1.56 at 0 to 5 m/s, 2.44 at 5 to
  10, 2.40 at 10 to 15, 1.68 at 15 to 20, 1.36 at 20 to 25, 1.08 at 25 to 30, 0.92 at 30 to 35, 0.88 at 35 to 40;
  its 7.5 m/s² peaks and the pedal map's 7.3 m/s² at full throttle at the top of gear 2 are 3.0. So the top of the
  range would be about 2.5 (3.0 for the peaks), and the bottom could stay at 0.666 for this car (1.67 m/s², below its
  2.2 at 40 m/s); the reference's draw, half in U(1/a, 1) and half in U(1, a), makes it 0.4 for a top of 2.5. A cap
  that is the same at every speed overstates the car above about 12 m/s, where its constant power (75 W/kg) gives
  less than 6.1 m/s²: min(2.5 × C_acc, 75 W/kg / v) with C_acc 2.45 is within 0.2 m/s² of every band from 5 m/s on.
  Two other limits would hold the policy below the range: the jerk model reaches 6 m/s² in 1.5 s (4 m/s³), and the
  comfort term counts every step above 3 m/s² (`COMFORT_ACCEL_THRESHOLD_MPS2`) at the α_comfort the policy is shown,
  0.05 in the CARLA evaluations (training draws U(0, 0.1)).
- **The comfort thresholds against nuPlan's comfort limits** (nuplan-devkit's
  `nuplan/planning/script/config/common/simulation_metric/low_level/ego_*_statistics.yaml`, read 2026-12-11). nuPlan:
  longitudinal acceleration -4.05 to 2.40 m/s², lateral 4.89 m/s², longitudinal jerk 4.13 m/s³, jerk magnitude
  8.37 m/s³, yaw rate 0.95 rad/s, yaw acceleration 1.93 rad/s². Training's comfort term: |longitudinal| and |lateral|
  acceleration above 3.0 m/s², |jerk| above 5.0 m/s³. Positive acceleration and jerk are already above nuPlan's limits,
  so neither can be raised within them (user, 2026-12-11: "If not we keep them"; `docs/decisions.md`); braking (4.05)
  and lateral acceleration (4.89) could be, with the threshold split by sign. The nuPlan evaluation caps the ego at
  2.30 m/s² itself (C_acc 0.9216, `kNuplanEgoAccelCapMps2`), so training's term never counts that car's gas, and the cap and
  the gas step (4 m/s³) keep it inside nuPlan's limits: in 13,416 recorded scenes one passed 2.40, and the gas alone broke the jerk
  limit only at a scene's first or last sample (40). nuPlan's comfort (0.93 to 0.96) is lost mostly in braking, below -4.05 or in jerk
  (2026-12-14; `docs/history/launch_accel.md`, "Would it cost nuPlan anything?").
- **What real cars accelerate at** (published numbers, collected 2026-12-11; the user: "did our past research into the
  distribution for real cars give a hint on the maximum acceleration limit for different types of cars? If not look up
  the numbers and document some". It had not: the sweeps above are CARLA's vehicles only.)
  - *Passenger cars of 1995 to 2001, measured* (M. C. Snare, "Dynamics model for predicting maximum and typical
    acceleration rates of passenger vehicles", MSc thesis, Virginia Tech 2002, under H. Rakha,
    https://vtechworks.lib.vt.edu/handle/10919/34779: 13 vehicles from a subcompact to an SUV, a pickup and a minivan,
    full throttle from a stop on the Smart Road, GPS at 1 Hz). Power over mass with the occupants 36 W/kg (Geo Metro,
    41 kW, 1,130 kg) to 89 W/kg (BMW 740i, 210 kW, 2,370 kg), most 55 to 66 W/kg (its Table 4-2). From a stop they
    reach 2.6 to 3.3 m/s², held by traction to 50 to 55 km/h (its model: 9.81 m/s² × the driven axle's share of the
    mass, 0.38 to 0.72, × a friction coefficient of 0.6 on good asphalt), then falling as at constant power: the
    Saturn SL (75 W/kg) 2.65 m/s² to 55 km/h and 1.9 at 72 km/h (Table 4-3), the Ford Taurus (55 W/kg) 3.3 m/s² at 20
    to 30 km/h, 1 at 100 km/h and 0.5 at 130 to 150 km/h (Figure 4-10). Constant power fits 10 of the 13 with R² above
    0.93. Drivers use 0.60 of the maximum on average (normally distributed, standard deviation 0.08; its 20 drivers
    0.50 to 0.85).
  - *Cars on sale now, from their 0 to 100 km/h times* (the average acceleration is 27.8 m/s over the time, 26.8 m/s
    to 60 mph; the peak at low speed is higher: CARLA's ego 7.5 m/s² against its average of 4.2). Economy cars and
    compact SUVs 7 to 9 s to 60 mph (3.0 to 3.8 m/s²), family sedans and mainstream SUVs 5.5 to 7.5 s (3.6 to 4.9),
    sporty compacts 5 to 6 s (4.5 to 5.4) (motorbiscuit.com, "What is a respectable 0 to 60 mph time", and
    engineerfix.com, "What is the average 0-60 time for a car?"); 122 models on sale in Europe reach 100 km/h in 5.0 s
    or less (5.6 m/s² and more), the quickest in 2.3 s (12 m/s²) (cars-data.com, "Cars that do 0-100 under 5
    seconds"); electric cars bring such times to mainstream classes, the Volvo EX30 Twin Motor Performance 3.7 s (7.5
    m/s², volvocars.com) and a Porsche Taycan wagon measured at 4.1 s (6.8 m/s², whichcar.com.au); a small SUV claimed
    at 9.3 s took 10.4 s in a test (2.7 m/s²).
  - *Heavy vehicles and the rest.* A single-unit truck reaches about 1.4 m/s² (4.7 ft/s²) against 2.6 to 2.9 m/s² (8.5
    to 9.5 ft/s²) for the passenger cars of the same drive-cycle study (arXiv 2003.07861, "Longitudinal control of
    vehicles in traffic microsimulation"); transit vehicles are designed for 0.9 m/s² (3 ft/s², TxDOT Roadway Design
    Manual, 22.3.4); in mixed traffic in India the largest accelerations seen were 1.0 m/s² for trucks, 1.95 for
    two-wheelers, 2.23 for diesel and 2.87 for petrol cars (Bokare and Maurya 2017, as quoted on endless-sphere.com;
    the paper itself was not read). Power over mass: a small car 57 W/kg (Ford Fiesta, 66 kW, 1,155 kg) and a pickup
    117 W/kg (Ford F-Series, 216 kW, 1,846 kg) (the examples of omnicalculator.com's power-to-weight calculator), sports
    cars about 200 W/kg (Lotus Exige 206, Corvette C6 223; automobile.fandom.com, a fan wiki), hypercars 470 to 1,050
    W/kg (motor1.com's list in kg/PS, converted); a loaded semi-trailer truck about 10 W/kg (370 kW and 36 t, an
    estimate without a source).
  - *In C_acc units* (÷ 2.5 m/s²): trucks and buses 0.36 to 0.56, the cars of 2001 1.05 to 1.3 at their peak, today's
    family cars 1.4 to 2.0 on average to 100 km/h, sporty and quick electric cars 2.2 to 3.0, CARLA's ego 2.44 at 5 to
    15 m/s; training draws 0.666 to 1.5. The constant power of real cars (36 to 223 W/kg outside hypercars) is what
    the cap by power would draw.
- **Bin frame calibration.** The town bins sit a fraction of a metre off the CARLA frame (Town01 0.28 m, Town02
  0.62 m, Town06 1.2 m along x), so every actor would drive that far off CARLA's lane centre. The server fits the
  translation against CARLA's driving waypoints (`driving_waypoints` of the agent's route message) at init (median
  lane residual 0.00 m on Town01-06) and refuses a bin whose lanes do not match the loaded map.
- **Stop signs** (`COSIM_STOP_SIGN_LANE_LINES`, not in the reference: 0 in the server, 1 on Town13 validation since
  2026-12-11 and on longest6 v2 since 2026-12-12). The agent sends every `traffic.stop` actor's trigger volume, and the server puts a
  stop line for each into the shadow env in place of the bin's. The simulator's rule, which the policy learned
  (`sim/drive/drive.h`): a stop sign reads red until the ego has stood still with its box in the zone of the line
  +-1.7 m along the lane, then green; it becomes the ego's sign only while the ego's centre passes within 1.2 half
  lines of the line's middle, and a sign that is not the ego's reads no state. Leaderboard 2.0's `RunningStopTest`
  counts a standstill while the ego's lane point lies within 4 m (3D) of the trigger centre and it or one of its 8
  lane waypoints 0.5 m apart ahead lies in the trigger box scaled by 1.2 along the world's axes, and books a run when
  that ends without one. What CARLA 0.9.15 reports, and where along the lane that test counts a stop, for every
  `traffic.stop` actor of Town13 and of the eight smaller towns: job 15028 (`experiments/scratch/town13_stop_signs/`
  of the cluster's project folder and of `jaeger-home`; `docs/history/town13_val.md`, "Stop signs").
  - **What CARLA reports.** Town13's 1,064 stop signs come from its OpenDRIVE file: a box 1.5 m along the lane and a
    quarter of the lane's width across (0.69 m on its 2.75 m lanes), its centre 3.0 to 3.25 m before the junction,
    at the lane's height. CARLA reports it as a box along the world's axes whose extent is those half sizes turned
    by the lane's yaw: (1.50, 0.71) on a lane along x, (0.107, 1.637) on a lane at 249 degrees. The reference's line
    spans twice the extent it takes for "across the lane", judged by the sign actor's yaw, not the box's: 0.02 to
    3.41 m on Town13 (30 signs under 0.5 m; on the validation routes 18 of the 384 places a route passes a sign).
    The eight smaller towns hold 84 signs placed by hand, whose lines are 2.52 to 5.12 m long on lanes of 3.1 to
    3.5 m (the 62 in longest6's Town01 to Town06: 2.70 to 5.12 m on 3.5 m lanes).
  - **What the policy did** (job 14998, `k_0151_1000`, 60 route runs: 153 passes of a stop sign). Shown a line of
    0.15 or 0.21 m it never had the sign as its own and drove through, 8 times in 8, each booked (routes 2 and 12 at
    the sign at CARLA (2997.2, 2839.7), routes 7 and 17 at (-4121.3, 3943.4)). On the 145 other passes (lines of
    0.48 to 3.03 m) it stood still before the trigger centre 144 times, its centre 0.2 to 4.0 m before it, and 2
    were booked: a standstill 4.00 m before it, where the leaderboard's 4 m had not begun (route 16 seed 0), and one
    after which the ego backed up 1.6 m out of them and drove through without a second stop (route 2 seed 0: the
    shadow env keeps a completed stop until the ego is 20 m away).
  - **With the setting** the line spans the lane's width, which the agent sends with each sign (`lane_width`),
    across the lane's heading, centred on the lane point under the trigger centre and moved forward along the lane
    until the earliest standstill the shadow env counts (the ego's centre 1.7 m and its half length before the line)
    lies 0.15 m inside the leaderboard's 4 m: by 0.295 m on Town13 for the 4.89 m car, by up to 0.68 m in the
    smaller towns, whose trigger centres lie up to 1.7 m off the lane (`src/cosim/cosim_bridge.hpp`,
    `carla_stop_sign_lane_lines`). On CARLA's own scoring that earliest standstill counts at all 1,050 Town13 signs
    whose scoring is one stretch of lane (with the reference's line at none), and the 144 standstills of job 14998,
    moved with the line, would all have counted. Driven: job 15068 (`eval/README.md`, "Stop lines across the lane").
  - **Left as they are.** 13 of Town13's signs, 3 on the validation routes ((2997.2, 2839.7) on routes 2 and 12,
    (-4647.7, -171.3) on 7 and 17, (-1049.0, 2223.6) on 6 and 16), whose reported box covers less than 0.5 m of the
    lane's centre line: the test's waypoints, 0.5 m apart, meet it only at some places, so it takes the sign up at
    the first such place the ego reaches within 4 m and books it at the first tick the ego is between two of them,
    unless it has stood still by then; an ego that comes braking is booked whatever it does after. And a stop the ego backs out of with the reverse gear, which the
    leaderboard books unless the ego stops again.
- **Route goals.** The leaderboard's own target points (`set_global_plan`'s sparse plan: junction entries/exits,
  lane changes and a point every 50 or 200 m, the list every leaderboard agent gets); the ego sees the next
  `num_goals` as a sliding window, refilled after every consumed point, so the window shrinks only at the route end.
  The route's first point sits under the ego and is skipped. Each goal's direction is the dense plan's there, and the
  simulator snaps each goal to its nearest direction-matched lane (`find_goal_lane`), so the GPS lane-distance
  observations are live as in training.
- **Not obtainable from CARLA.** A partner's `seconds_stopped` accumulates at the shadow env's step cadence from the
  synced speeds. Partners' yaw rate and acceleration (CARLA's physics) feed only the ego's own observation features.

### Leaderboard 2.1 on CARLA 1.0

`COSIM_LEADERBOARD=2.1` (Town 13 1.0, `../README.md`): the agent for the leaderboard of the benchmarking repository on CARLA 1.0.
It gets its calls, the route and its target points as on Leaderboard 2.0, at 20 Hz, and drives the same pipeline. Different (2026-12-14;
probes and logs in `experiments/scratch/carla_1_0_port/` on `bernhard-jaeger-kesai`):

- **No scenario_runner.** The ego is the one actor with the role name `hero`; the telemetry's `carla_*` columns come from the
  server's own criteria, as on Leaderboard 1.0, because CaRL's need scenario_runner.
- **Stop signs come from the map** (`map_stop_sign_geometry`). CARLA 1.0 gives Town13's signs the type `traffic.unknown`, all with
  one default trigger volume up to 12 m from the place, and has no `traffic.stop`. The leaderboard looks for that type, so it
  can book no stop sign there. The policy is shown them all the same, as in training: the signs of the OpenDRIVE file, each with
  the trigger volume CARLA 0.9.15 makes for it. That gives 0.9.15's 1,064 signs within 0.011 m and one more.
- **Doors**: CARLA is asked (`Vehicle.is_door_open`). **Props and parked cars** have tables of their own
  (`STATIC_PROP_HALF_SIZES_1_0_M`, `PARKED_MESH_HALF_SIZES_1_0_M`): CARLA 1.0 reports the box of a turned prop as wrongly as 0.9.15
  ("Static props" above), and some are other models. A prop without an entry ends the route with how to measure it.
- **The road's slope** goes with every tick (`ego_road_slope`, the sine along the ego's heading). The pedal map of CARLA 1.0's
  car needs it, and the server refuses a tick without it.

### CARLA 1.0's car

The ego `vehicle.lincoln.mkz` has the box of 0.9.15's Lincoln (4.89 by 1.84 m) and another drive train (Unreal's Chaos physics). Its
part of the pedal map has a form of its own (`SquaredThrottleDrive`, `src/cosim/cosim_pedals.hpp`; the numbers are in
`cosim_pedals.cpp`). Measured on 2026-12-14 at 20 Hz under `-nullrhi`:

- **Throttle.** Acceleration = r × E(r × speed) × throttle² - drag - the road's pull. r is the gear's ratio over first gear's
  (1, 0.625, 0.478, 0.403, 0.25, 0.187; reverse 0.736), and E is one curve for all gears: 5.4 m/s² at rest, 8.5 at 5 m/s, 10.5 from
  10 m/s on. A line per gear, the other cars' form, does not fit it. The drag is 0.03 m/s² at 5 m/s, 0.15 at 13 and 0.55 at 30.
  A throttle of exactly 0 brakes with the engine on top (0.1 to 0.4 m/s² by gear); the map gives 0.01 instead, which drives
  nothing.
- **Gears** go up at 11.7, 18.6, 24.3, 28.8 and 46.5 m/s, with 0.1 s without drive. The car reads gear 0 then and while it stands.
  In first gear the tyres hold 8 m/s²; from a throttle of 0.9 on the wheels slip and the gearbox skips gears. The policy asks for
  2.6 at most.
- **Brake.** 6.65 m/s² times the pedal at every speed down to the stop, so it can stop gently, which 0.9.15's car cannot.
- **The road's pull** is g × the slope's sine from 4.4 m/s on and less below (0.45 of it at 2 m/s). A standing car stays where it is.
  The slope is the lane's: the actor's pitch is the body's, 0.25° lower at rest and more when it brakes.
- **Steer.** The front wheels of a bicycle model with a wheelbase of 2.867 m turn by 57.4° per unit at 1 m/s and 37.5° at 31 m/s, the
  same for small and large steers. The car turns about a point 1.45 to 1.6 m behind its centre (`rear_axle_to_center_m` 1.5).
- **Standing still.** The standing car moves only from 0.34 m/s² of drive on, and from 0.05 m/s on it follows any smaller one. The
  other cars' hold would let it go at every small request, and it would jerk and stop all the time. So while CARLA's car is
  held, the jerk model's own car goes on in its place: the policy is told that one's speed, and CARLA's is let go once that
  speed is one it can roll at, or the policy asks for 0.34 m/s² (`plant_hold_drive_rolling`, `src/cosim/cosim_plant_hold.hpp`).
- **What the jobs tell the policy** is what they tell it of 0.9.15's car. It holds here: 7 m/s² of braking and of cornering (the
  car corners at 15), and 2.6 m/s² of gas up to 28.8 m/s, where fifth gear leaves 2.0.
- **Driven** (`k_0169_2000`, the first 280 s of route 0 and 330 s of route 5, with the leaderboard's parked cars and 14 and 17 cars of
  the traffic manager, without the scenarios): no collision. The acceleration reached is 0.03 m/s² from the one asked for on
  average (0.9.15's saved drives: 0.8 to 1.0), the yaw rate 0.996 of it. The car stands for up to 16 s at a time and moves off when
  the policy wants it to. `docs/history/carla_1_0.md` has how the form was found.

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
  self-play spawns nothing below 0.8 x 0.8 m and its scripted pedestrians at 1.0 to 1.5 m; nuPlan scores the true
  boxes; the CARLA evaluations pad walkers the same, `COSIM_VRU_SIZE_PAD_M`, and since 2026-12-11 no two-wheeler, see
  below). Since log replay (2026-12-07) training also
  shows VRUs at their logged sizes, unpadded (the observation has no type column, size and motion are the cues).
  Measured 2026-12-11 on `experiments/log_replay_store_local` (200 nuPlan tapes, 1,739 NuRec ones), per track,
  length x width p5-p95: nuPlan cyclists 1.20-2.54 x 0.71-1.09 m (median 1.89 x 0.86), pedestrians 0.66-0.94 x
  0.69-0.84; NuRec cyclists 1.64-2.11 x 0.67-0.91 (1.85 x 0.75), pedestrians 0.50-0.76 x 0.61-0.77. A cyclist within
  30 m of the logged ego in 6 % of replay frames, ahead in its path (|lateral| < 2.5 m) in 0.4 % (nuPlan) and 0.75 %
  (NuRec). CARLA 0.9.15's boxes (spawned on the dev PC): crossbike 1.51 x 0.87, century 1.66 x 0.58, omafiets 1.84 x
  0.66 (the three of HazardAtSideLane), motorbikes 1.82-2.35 x 0.77-0.87, walkers 0.38 x 0.38 (five of 51: 0.50).
  So CARLA's two-wheelers lie in the cyclists' range unpadded and beyond it padded (2.31-2.64 x 1.38-1.67 m), while
  its walkers are smaller than any pedestrian in training unpadded. HazardAtSideLane rides its bicycles
  0.55 x half the lane width right of the centre (0.96 m on 3.5 m): their inner edge is 0.52-0.67 m from the centre,
  padded 0.13-0.27 m. Hence the CARLA path's `COSIM_TWO_WHEELER_SIZE_PAD_M` (`src/cosim/README.md`), 0 by default on
  every CARLA benchmark since 2026-12-11 (user; the reference's 0.8 drives as before; `eval/README.md`); nuPlan and
  AlpaSim keep one pad for both. The ego's own box is shown 0.2 m larger on each side (`eval_perceived_size_margin_m`)
  and a standing ego's jerk below 1.5 m/s^3 is zeroed (`eval_standstill_jerk_deadband_mps3`), the reference's
  `COSIM_EVAL_OVERRIDES` for every co-simulation; training has neither. The CARLA path's `COSIM_PERCEIVED_SIZE_MARGIN_M`
  and `COSIM_STANDSTILL_JERK_DEADBAND_MPS3` (`src/cosim/README.md`) set both, 0 and 0 by default on Town13 since
  2026-12-11 (user, `eval/README.md`).
  `obs_lane_width_clip_min_m` /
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
