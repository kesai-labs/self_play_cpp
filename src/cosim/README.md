# cosim: the co-simulations' policy servers in C++: CARLA's (spc_cosim_server), nuPlan's (spc_nuplan_server), the replay pages of both (spc_cosim_pages), and AlpaSim's driver (spc_alpasim)

The policy behind the CARLA evaluations (longest6 on Leaderboard 1.0 and 2.0, Town13 on 2.0 and 2.1) without Python: the port of the reference's
policy server and shadow env (PufferDrive at commit `c36636c5`: `opengigaflow/ocean/cosim/carla/shadow_ego.py`,
`carla/lb1/policy_server.py`, `carla/lb1/lb1_protocol.py`, `carla/lb1/ground_truth.py`, `carla/controller.py`,
`carla_bridge.py`, `goals.py`, `light_timing.py`, `arch.py`, `obs_replay.py`). The leaderboard agent stays Python,
because the leaderboards import it and CARLA's API is Python: `eval/cosim/carla_agent.py` (one file for Leaderboard
1.0, CARLA 0.9.10.1, Python 3.7, Leaderboard 2.0, CARLA 0.9.15, Python 3.10, and Leaderboard 2.1, CARLA 1.0, Python 3.12;
`eval/cosim/README.md`) reads CARLA
and starts one server per route through `eval/cosim/server_link.py`; it imports nothing of opengigaflow. nuPlan's
planner: section "nuPlan" below; AlpaSim's driver: section "AlpaSim". The reference's Python server and
page renderer were removed from `eval/` on 2026-11-24; until 2026-11-25 `tools/reference_cosim.py` put them back
from the reference checkout for `tools/export_cosim_goldens.py` and `tools/replay_cosim_messages.py --python` (all
three gone since; git history). The committed goldens are what they recorded. Since 2026-11-26 the tests write the
expected outputs anew from this code in their golden update mode (`tools/regenerate_goldens.sh`, `tests/golden/README.md`);
the recorded inputs (streams, messages, scenes, the policy outputs that stand in for the network) stay fixed.

Every CARLA tick the agent sends a snapshot of the ego and its nearest actors (CARLA frame); the server writes it into
a shadow env (the simulator in co-sim mode: one policy agent, every other agent slot a partner CARLA moves, CARLA's
lights and stop signs, the route's goals), recomputes the observations, runs the run's network on the CPU, steps the
shadow env once (the jerk integrator) and turns its acceleration and steering into CARLA pedals and steer.

| File | Port of | What it does |
|---|---|---|
| `cosim_policy.{hpp,cpp}` | `ocean/torch.py` `Drive.forward_eval` on the CPU, `pytorch.py` `sample_logits` (mean action), `pool_slot_counts` | the run's network from its model file (the trainer's `ParamLayout`), float32 on the CPU as the reference's co-sims run it: logits, value, probabilities, entropy, mean action, class, pool winners |
| `cosim_env.{hpp,cpp}` | `arch.py` `shadow_env_kwargs`, `CLEAN_EVAL_OVERRIDES`, `COSIM_EVAL_OVERRIDES`; `ShadowEgo._load_policy_and_env` | the shadow env's settings from the run's: clean-eval profile, co-sim keys (`sim_api.h` `SimCosimSettings`), speed cap and partner slots checked against the run |
| `cosim_town.{hpp,cpp}` | `data_utils/mirror_map_bin.py` `read_bin` (roads, traffic controls) | a town's map file as the bridge reads it |
| `cosim_segment_grid.{hpp,cpp}` | not in the reference (numpy scans every lane segment of the town) | a grid over a town's lane segments for the bridge's two lane searches, which finds exactly what the scans find ("Town13" below) |
| `cosim_bridge.{hpp,cpp}` | `carla_bridge.py` (its numeric part) | CARLA frame <-> bin frame (a town's offset, with a height for Town13), the offset calibration against CARLA's lanes, lights mapped onto bin elements (junction outliers dropped), light stop lines moved onto the leaderboard's, CARLA's stop-sign trigger volumes as stop lines (or, ours, `carla_stop_sign_lane_lines`: lines across the lane where the leaderboard counts the stop), light states and timers |
| `cosim_goals.{hpp,cpp}` | `goals.py`, `light_timing.py` | route goals from the leaderboard's target points, the sliding goal window, the yellow countdown |
| `cosim_route_lanes.{hpp,cpp}` | not in the reference | which lane a route goal belongs to, and which goals are turn gates, read off the dense route ("Goal lanes and turn gates" below) |
| `cosim_pedals.{hpp,cpp}` | `carla/controller.py` | `PedalMap`: acceleration and curvature -> throttle, brake, steer per blueprint and gear, the reverse gear included |
| `cosim_plant_hold.{hpp,cpp}` | `carla/shadow_ego.py` `_plant_state` and the standstill part of `_integrate`, with the reverse gear of the reference's commit 73ffdcbb | when CARLA's car counts as standing and as held on the brake, which gear drives it next (`COSIM_PEDAL_REVERSE`), and the speed floor backwards |
| `cosim_ground_truth.{hpp,cpp}` | `carla/lb1/ground_truth.py` | the Leaderboard 1.0 criteria for the telemetry's carla_* columns |
| `cosim_npz.{hpp,cpp}` | `np.savez_compressed` | the world log's .npz (numpy's format: a ZIP of .npy files) |
| `cosim_shadow.{hpp,cpp}` | `carla/shadow_ego.py` `ShadowEgo`, `obs_replay.py` | the route's set-up, one tick, telemetry, world log, replay (through `src/eval/eval_replay.hpp`) |
| `cosim_server.{hpp,cpp}` | `carla/lb1/policy_server.py` `serve`, `lb1_protocol.py` | the protocol and the message loop |
| `../app/cosim_server_main.cpp` | `policy_server.py` `main` | `spc_cosim_server --checkpoint <model> --socket-fd <fd> --route-tag <tag>`; `--print-settings` |
| `cosim_pages.{hpp,cpp}` | the reference's `scripts/eval/render_carla_obs_html.py`; `eval/scripts/eval/carla_run_layout.py`, `viz.py` `read_replay_source`, `read_replay_zlib` | after the routes: the replay page of each failed (or every) route run with its leaderboard panel (scores, infractions, a link to the frame of each) and the ego's infraction marks, and `obs_html/index.html`; reads route folders and tidied runs, takes the replay from a page rendered before when only that is left, removes a route run's older page. Not in the reference: a route run in several replay files (parts) gets a page for each, with the infractions placed on the whole route |
| `nuplan_pages.{hpp,cpp}` | the reference's `scripts/eval/render_obs_html.py` but its parquet reading; `viz.py` `read_replay_zlib` | after a nuPlan run: the replay page of each selected scenario (a score below `--max-score`, a `--metric` below 1, `--tokens`) with its score panel (the score, every scored metric with a link to the step it was first violated at, the shadow env's collision step, nuPlan's comfort failures), `obs_html/index.html`, `--prune`; from `obs_html/page_data.json`, which `eval/scripts/eval/nuplan_page_data.py` (pandas, the nuPlan environment) writes first |
| `../app/cosim_pages_main.cpp` | `render_carla_obs_html.py` `main`, `render_obs_html.py` `main` | `spc_cosim_pages <run dir> [--routes <xml>] [--select failures\|all] [--workers <n>]`; `spc_cosim_pages --nuplan <group dir> [--max-score <x>] [--metric <column>]... [--tokens <token>...] [--prune] [--workers <n>]` |
| `cosim_obs_replay.{hpp,cpp}` | `obs_replay.py` `ObsReplayCapture` | the replay of a shadow env's policy agent (frames, clipped observation rows, policy outputs), written with the road elements near the ego's path; an explicit ghost (nuPlan's logged ego). Shared by `cosim_shadow` and `nuplan_planner`. Not in the reference: the parts of a long route (a file per `max_steps` frames; `cosim_shadow` only) |
| `cosim_json.hpp` | the reference's reads of the clients' dicts | members and numbers of the clients' JSON messages (both servers) |
| `nuplan_bicycle.{hpp,cpp}` | `nuplan_bicycle.py` | the commands for nuPlan's kinematic bicycle model (low-pass gains, speed floor, stop snap, centre-acceleration cap) and its response (the tracking guard) |
| `nuplan_bridge.{hpp,cpp}` | `nuplan_bridge.py` (its numeric half) | nuPlan frame <-> city-bin frame, the bin's traffic elements and lane points, the origin's cache (`<bin>.origin.json`) and registration (stop-line vote, translation ICP), light connectors onto stop lines, partner rows (VRU pad, nearest slots), light states |
| `nuplan_planner.{hpp,cpp}` | `nuplan/planner.py` `OpenGigaFlowPlanner` (`_build`, `_sync`, `compute_planner_trajectory`, `_bicycle_action_trajectory`, ...), `arch.py` `_resolve_arch` via `cosim_env.hpp` `cosim_nuplan_env_setup` | one scenario: the shadow env on the city bin (C_acc from nuPlan's comfort bound), the route goals, per planning call the ego, partners, lights and goal window into the shadow env, the policy, the start-up jerk cap, one step, the bicycle commands; the replay with the logged ego as ghost |
| `nuplan_server.{hpp,cpp}`, `../app/nuplan_server_main.cpp` | not in the reference (its planner ran in nuPlan's process) | `spc_nuplan_server --checkpoint <model> --socket-fd <fd> --scenario-tag <token>`, `--check-settings <json>`: the protocol of `eval/cosim/nuplan_planner.py`, error answers, an idle timeout |

Below it: `sim/sim_api.h` "Co-simulation" (`sim_vec_env_create_cosim` and the `sim_cosim_*` setters, the simulator's
own `drive.h` co-sim functions), `src/env/drive_worker.hpp` (drive.py's Drive object; the shadow env is one with the
co-sim settings), `src/env/eval_worker.hpp` (`eval_replay_scenario_of`, `eval_replay_append_frame`). The pages read
the leaderboard's records, telemetry and world logs as Python does (`src/io/python_text.hpp`: `json.loads` with NaN,
`float()`, `csv`) and write the page and gallery with `src/eval/eval_replay.hpp`, the self-play evaluation's writer.

## Running it

The agents start it; the job scripts build it and name it: `eval/scripts/slurm/eval_longest6_v{1,2}.sh` with
`SPC_COSIM_SERVER` (default: the repository's build, `eval/scripts/slurm/build_spc_program.sh`), and for a single route
on this machine `carla/lb1/run_leaderboard.sh` and the two `run_evaluator.py` of `eval/`. The agents' `--agent-config`
is the run's `final_model.safetensors`, next to its `config.yaml` / `config_full.yaml` (or one level up for
`models/*`; read through `config_load_run_settings`, `src/config/README.md`); no `.pt` file is needed. The options are the reference's environment variables (`CosimSettings` in `cosim_shadow.hpp`):
`COSIM_MAX_SPEED_MPS` (30), `COSIM_ZERO_PARTNER_STOPPED_TIME` (1; the Town13 validation job sets 0, `eval/README.md`), `COSIM_VRU_SIZE_PAD_M` (0.8,
added to the length and the width of a walker's box in the policy's observation),
`COSIM_TWO_WHEELER_SIZE_PAD_M` (0 since 2026-12-11, the true box, on every CARLA benchmark; the same for a two-wheeler,
whose box lies in the range of the logged cyclists log replay trains on; the reference padded it as a walker, 0.8:
set that to drive as it did; `eval/cosim/README.md`, "Eval adjustments"),
`COSIM_OBS_SLOTS_PARTNERS_N` (40), `COSIM_PEDAL_YELLOW_MARGIN` (1), `COSIM_PEDAL_REVERSE` (0; not the reference's at the
port's commit; the Town13 validation job sets 1: the reverse gear, `eval/cosim/README.md`), `COSIM_SLIP_FORWARD_ONLY`
(0; not the reference's; the Town13 validation job sets 1: the ego is told CARLA's yaw while it stands or backs up and
the travel heading's slip only forwards, faded in up to 0.5 m/s, because backwards the slip turns the heading against
the steer; `CosimSettings::slip_forward_only`, `eval/cosim/README.md` "The reverse gear"), `COSIM_STOP_SIGN_LANE_LINES`
(0; not the reference's; the longest6 v2 and the Town13 job set 1: a stop sign's line spans its driving lane, whose width the
agent sends, and lies 0.295 m past the trigger centre on Town13, so that a standstill the shadow env counts is one
Leaderboard 2.0 counts; 0: the reference's line as wide as the trigger volume CARLA reports, which CARLA 0.9.15 turns
with the road's direction, 0.02 to 3.41 m on Town13; `cosim_bridge.hpp` `carla_stop_sign_lane_lines`,
`eval/cosim/README.md` "Stop signs"), `COSIM_BRAKE_LIMIT_MPS2`
(not the reference's; unset or empty: its 5 m/s^2; the ego's strongest braking that the policy is told and the shadow
env allows, `SimCosimSettings.brake_limit_mps2`, only for a run trained with `env.brake_limit_random_max_mps2` and
within [5, that value], else the server refuses to start, `sim/README.md` "The braking limit per agent"),
`COSIM_STEER_LIMIT_RAD` and `COSIM_LATERAL_LIMIT_MPS2` (not the reference's; unset or empty: its 0.55 rad and 4 m/s^2; the same
for the ego's largest steering angle and lateral acceleration, only for a run trained with `env.steer_limit_random_max_rad` or
`env.lateral_limit_random_max_mps2` and within its range, `sim/README.md` "The car's options"; the next paragraph has the values),
`COSIM_ACCEL_LIMIT_MPS2` (not the reference's; unset or empty: its C_acc 1, 2.5 m/s^2; the longest6 v2 and the Town13
job set 2.6; the ego's positive acceleration
cap that the shadow env allows and the policy is told, as `SimCosimSettings.conditioning_accel_scale` = the value / 2.5,
the conditioning coefficient every run draws from [0.666, 1.5], or up to `env.accel_scale_random_max`, and is shown;
within the run's trained range, [1.665, 3.75] or up to 2.5 × that key, else the server
refuses to start; `eval/cosim/README.md`, "What CARLA 0.9.15's vehicles accelerate at full throttle"),
`COSIM_GOAL_RADIUS_M` (not the reference's as a setting; unset or empty: its clean-eval profile's 10 m; the longest6 v2
and the Town13 job set 5; the distance at
which the ego's goal counts as reached, `env.goal_radius`, which the policy is told as its goal-radius coefficient;
within the [2, 12] m every run draws it from, else the server refuses to start; `eval/README.md`),
`COSIM_ROUTE_GOAL_LANES` (0; not the reference's; 1: a route goal whose lane is none that the route drives on gets the route's; the
Town13 job sets 1) and `COSIM_GATE_GOAL_RADIUS_M` (not the reference's; unset or empty: no gates; the radius of the goals where the
route leaves the lane beside it, from 2 m to the other goals'; the Town13 job sets 2; for both "Goal lanes and turn gates" below),
`COSIM_PERCEIVED_SIZE_MARGIN_M` and `COSIM_STANDSTILL_JERK_DEADBAND_MPS3` (not the reference's as settings; unset or
empty: its `COSIM_EVAL_OVERRIDES`, 0.2 m and 1.5 m/s^3, `kCosimPerceivedSizeMarginM` and
`kCosimStandstillJerkDeadbandMps3` in `cosim_env.hpp`, which nuPlan and AlpaSim keep: the metres added on each side to
the ego's own box in its observation, and the jerk below which a standing ego's is zeroed; the Town13 validation job
sets 0 and 0, `eval/README.md`; a value other than the reference's is printed when a route starts), `COSIM_TOWN_BIN_DIR`
(`maps/carla` of the repository, `resolve_resource_path`), the outputs `COSIM_TELEMETRY`, `COSIM_WORLD_LOG`,
`COSIM_OBS_HTML` (+ `COSIM_OBS_HTML_RENDER`, `COSIM_OBS_HTML_MAX_STEPS`, and two that are not the reference's:
`COSIM_OBS_HTML_MAX_PARTS`, 1, a route's first `COSIM_OBS_HTML_MAX_STEPS` ticks as in the reference; 0, the whole
route in files of that many ticks; and `COSIM_OBS_HTML_COMPACT`, 0, every agent slot and traffic control of every
tick as in the reference; n, the ego, its n nearest partners at most and the controls within 250 m of the route
(with 50 less than a third of the bytes on Town13), which the CARLA job scripts set to 50 together with 100,000
ticks so that a route is one file;
`cosim_obs_replay.hpp`); `COSIM_DEVICE` must be `cpu` or unset. On Leaderboard
2.0 the agent sends its CaRL-criteria flags with each tick (`"carla_flags"`), on Leaderboard 1.0 and 2.1 its observations, from
which the server computes them (`cosim_server.hpp`).

`COSIM_RECORD_DIR=<dir>` makes the agent record every message and reply of a route;
`tools/replay_cosim_messages.py` replays a recording into `spc_cosim_server` or, with `--python`, into the reference's
server (put back from the reference checkout) and compares the pedals.

The jobs also render the replay pages with `spc_cosim_pages` (`OBS_HTML`, `SPC_COSIM_PAGES`), so a CARLA job imports
nothing of opengigaflow unless `REPORT=1` asks for the HTML report.

### What a run with the car's options is told

A run trained with the keys of `sim/README.md`, "The car's options" (ours, 2026-12-13; a training's defaults since 2026-12-14) is told the car of each simulator; nothing
of this touches any other run. `cosim_*_env_setup`, the limits; `ShadowEgo::plant_state`, `NuplanPlanner::sync` and
`AlpasimDriver::step`, the motion:

| The run's key | CARLA | nuPlan | AlpaSim |
|---|---|---|---|
| `env.steer_limit_random_max_rad` | `COSIM_STEER_LIMIT_RAD`, else 0.55; the jobs set 0.83. Both leaderboards' Lincoln turn on 1 / 0.376 = 2.7 m: 0.83 rad of the jerk model's car of their length | its car steers by π / 3: the top of the trained range | the angle at which the jerk model's car of the scene's length turns as tightly as AlpaSim's at 0.667 rad, 0.66 to 0.71 |
| `env.lateral_limit_random_max_mps2` | `COSIM_LATERAL_LIMIT_MPS2`, else 4; the jobs set 7 (what the Lincoln can do sideways was not measured) | 4 (its comfort bound is 4.89) | 4 |
| `env.rear_axle_random_max_ratio` | the heading is CARLA's yaw, without the slip that other runs' is turned by, and the speed the one along it | as for every run: nuPlan's heading, the rear axle's speed | the speed along the heading, without the swing of the box centre |
| `env.obs_measured_motion` | CARLA's yaw rate, and the change of the speed over the last 0.1 s | nuPlan's yaw rate and the acceleration behind its lag | AlpaSim's yaw rate, and the change of the speed since the last tick (at the takeover the motion of the past poses) |
| `env.understeer_random_max_s2pm2` | none behind the commands: the pedal map takes the car's out of the steering | none: its car is kinematic | none with the corrected commands; with the commands as they are (`CORRECT_COMMANDS=0`) the car's own, k = 0.00122 |

A car that stands is told no motion, as a training car that has stopped. The policy's own steering and acceleration stay the commands.

The understeer is not told (`SimCosimSettings.understeer_s2pm2`). It says how much of a command the car has on the road, which is
what the lateral limit, the grip circle and the comfort thresholds count: where there is none the policy may command the told limit
itself, else 1 + k v² times it. On the recorded drives of `k_0166_1000`, `k_0168_1000` and `k_0169_2000` the car's own lateral
acceleration in steady turns is 1.00 to 1.03 of the commanded one on CARLA (up to 30 m/s), nuPlan (12) and AlpaSim with the correction (40), and 0.94
at 5 m/s to 0.55 at 27 without it. Until 2026-12-14 every shadow env allowed what k = 0.002, the key's value, would need
(`docs/history/vehicle_dynamics.md`, "The lateral limit in the co-simulations"). `test_nuplan_planner` and `test_alpasim_driver`
drive the two simulators' own car models with a policy that steers ever more: they corner at the told 4 m/s² at every speed.

### Goal lanes and turn gates

Two settings of ours for CARLA's route goals (user, 2026-12-14: "keep 10 m on straight multi-lane cruising segments and place a
tighter (3–4 m) pre-junction gate goal on the mandatory turn-connector entry lane"; `cosim_route_lanes.hpp`,
`RouteGoalWindow::set_goal_lanes` and `set_turn_gates`), both off in the server unless it is told otherwise, as the Town13 job does. The
goals, their order and their places stay the leaderboard's target points. What they do to the scores: `eval/README.md`, "Goal lanes and
turn gates".

**Goal lanes** (`COSIM_ROUTE_GOAL_LANES`). The policy finds its lane by the lanes' distances to the current goal's lane, two columns
of every lane row. The reference names that lane by the goal's position and the step between the two points of the dense route there.
At a junction's entry and exit, where most goals are, this goes wrong in two ways. The route holds the end of one stretch and the
start of the next at the same place, 0.5 mm apart by rounding, so the direction is noise and the goal gets a crossing lane or none:
then the columns are zero and no lane leads anywhere. And several lanes begin or end in that point, so a goal there may get another
approach's connector, which the ego's own lane reaches only by a detour of kilometres, or the one that goes straight on where the route
turns. With the setting the dense route is matched to the map's lanes first (`route_stretches`): along a lane to its end and on along the
one that the route stays on the longest from there, 60 m ahead, or to where the route changes lanes. Then (`route_goal_lanes`)

- a goal keeps its lane where the route drives on it, be it up to the goal or from there on;
- it gets the lane the route goes on along where the route is on another one at the goal;
- where the route is changing lanes at the goal it is on none: the goal keeps its lane, and one without any gets the next lane.

So only what is wrong is changed, 444 of Town13's goals and 254 of longest6's:

| | Goals | keep their lane | had a lane that is none of the route's | had none |
|---|---|---|---|---|
| Town13 validation, 20 routes | 2,592 | 2,148 | 400 | 44 |
| longest6, 36 routes | 1,401 | 1,147 | 219 | 35 |

In the first version of 2026-12-14 every goal got the lane that the route drives on 5 m past it: 1,358 and 871 goals changed, two thirds of
them from one of the route's lanes to the next without need (`docs/history/town13_val.md`, "Two forks where `k_0169_2000` takes the wrong
branch").

**Turn gates** (`COSIM_GATE_GOAL_RADIUS_M`). A goal counts as reached within one radius, whatever lane the ego is in, and lanes are
2.75 to 3.5 m apart. A gate is a route goal where the route leaves the lane beside it: a lane of the route's direction runs beside it
at the goal, and no way on along that lane stays with the route for the next 40 m (`route_goal_gates`). It counts only within the
gate's radius, which the policy is told while the gate is its goal; every other goal keeps `COSIM_GOAL_RADIUS_M`. A turn that the lane
beside takes as well is no gate, nor is one without a lane beside it: there the radius changes nothing (12,590 turns of
`k_0162_1000`'s runs told 2 to 10 m, taken in 95 to 99 % at every radius). 94 of Town13's 2,592 goals are gates and 120 of longest6's
1,401; every turn of Town13's routes of 30 degrees or more with a lane beside it has one. A gate that the ego passes on another lane is
skipped once its radius lies behind the ego, up to 8 m beside it, also when the ego goes on straight: the reference's rule for a passed
goal measures along the line to the next goal and may never let go of it.

**What radius.** The share of `k_0162_1000`'s approaches that were in another lane 10 m before such a turn, by the radius told for
every goal (3,911 approaches in the 33 CARLA jobs of 2026-12-12):

| Radius | Town13, the goal on its lane | Town13, the goal without it | longest6 v2 |
|---|---|---|---|
| 2 m | 8 % | 75 % | 4 % |
| 3 m | 31 % | 75 % | 11 % |
| 4 to 5 m | 37 % | 93 % | 24 % |
| 6 to 9 m | 47 % | 98 % | 39 % |
| 10 m | 59 % | 97 % | 39 % |

So a gate of 2 m, the smallest trained radius, keeps to the lane, one of 3 m does so in part, and one of 4 m is reached from the lane
beside.

## What holds (tests in `tests/cosim/`, `eval/tests/cosim/`)

The goldens (`tests/golden/cosim/`, recorded by `tools/export_cosim_goldens.py` until 2026-11-25 (git history), which
ran the reference's files from the reference checkout; `test_cosim_shadow`, `test_cosim_pages` and
`eval/tests/cosim/test_carla_agent.py` rewrite their expected outputs in the golden update mode) are the reference's own server on a synthetic Leaderboard 1.0 route through a Town01 junction (300 ticks; a CARLA frame shifted against the stored town offset; all
36 lights, one light's walk-back off the lanes, one pole far off its junction; two stop signs; five partners incl. a
walker and a bicycle; the ego runs a red light, passes a stop sign, leaves the road, stops in a queue, starts again,
gets hit), with two small runs (the reference design; the second design with bf16 heads and a shared backbone).

- **The shadow env, the bridge and the pedals are the reference's bit for bit:** with the reference's policy outputs in
  place of the network, every one of the 300 ticks gives the same observation row, pedals, infraction flags (shadow env
  and Leaderboard 1.0 criteria), target speed, goal window, integrator state, gear and light states; the route's set-up
  (calibration, light map, moved stop line, stop-sign lines, route goals) is equal (the calibration's least squares are
  solved through the normal equations, not LAPACK's SVD: compared to 1e-9 m, here equal to the last bit); the telemetry
  file is the same bytes, the world log the same arrays (numpy reads the .npz), the replay the same header and chunks
  (`test_cosim_shadow`).
- **The reverse gear** (`COSIM_PEDAL_REVERSE=1`; with 0 the golden route above is driven as before, bit for bit): the
  reference's own standstill cases of its commit 73ffdcbb pass on `plant_hold_read`, and the pedal map's reverse
  cases on plain numbers (`test_cosim_pedals`). The whole shadow ego with a scripted policy and a stand-in car that
  answers the pedals exactly as the gains say backs up to -2.000 m/s, stays there, brakes in reverse, stands and
  drives off forwards; without the setting the same requests leave it on the brake, and the telemetry file is the
  reference's (`test_cosim_shadow`, its last three cases). With `COSIM_SLIP_FORWARD_ONLY=1` the same back-up, which
  steers, tells the shadow env CARLA's yaw itself on every tick the car stands or backs up, the travel heading from
  0.5 m/s forwards and the slip in proportion to the speed below; without it the told heading turns against the car
  on some of the steering ticks backwards, with it on none. What CARLA's car does: `eval/cosim/README.md`, "The reverse
  gear".
- **CARLA 1.0's car** (`vehicle.lincoln.mkz`; the other cars go through the code they went through, bit for bit): the throttle,
  the brake, the steer and the start on plain numbers (`test_cosim_pedals`), and the whole shadow ego with a stand-in car
  that moves as the measured one (`test_cosim_shadow`): it follows the jerk model over a launch, a creep, a stop and the
  reverse gear, level and on a slope of 3 %, stays where it stands while the policy asks for less than moves it, and a tick
  without the road's slope is refused. What CARLA's does: `eval/cosim/README.md`, "CARLA 1.0's car".
- **Stop lines across the lane** (`COSIM_STOP_SIGN_LANE_LINES=1`; with 0 the golden route's lines are the reference's
  bit for bit): their width, place, height and heading on plain numbers, among them Town13's sign whose reported box
  is 0.107 m wide on a lane at 249 degrees, how far they move for a trigger centre off its lane and for a short car,
  and the refusal of a sign without a lane width (`test_cosim_bridge`); on the golden route the shadow env runs on
  them, and the ego that runs the first sign at tick 76 on the reference's line runs it on the moved one a tick later
  at most (`test_cosim_shadow`).
- **Goal lanes and turn gates** (with both off the golden route's goals and lanes are the reference's bit for bit): the lanes a route
  drives on at a hand-made junction, through a turn that the map does not join, lanes of 0.1 m and changes of lanes, which goals keep
  their lane and what the others get, the gates, a route that drives a loop twice, coinciding points (`test_cosim_route_lanes`); the
  window's radius per goal and when it lets go of a gate (`test_cosim_goals`); the lane asked for is the one the simulator gives a goal
  (`test_sim_api`); a whole route at Town05's junction, whose goal gets the wrong lane without the setting, the radius the simulator
  counts by and the policy is told, the refused values (`test_cosim_shadow`). All 56 routes of the two benchmarks were judged from the
  map alone (`experiments/scratch/gate_goals/lane_follow_check.py`, 2026-12-14): the route lies on the corrected goals' lanes for 4 m on
  Town13 and 6 m on longest6 (medians) before the correction and for 14 and 26 m after it, and for less only where another approach's
  connector runs alongside for longer than the short piece of road behind the junction.
- **The network is the reference's up to float32 rounding:** against PyTorch's CPU outputs, logits within 1.6e-6, the
  action, value, entropy and probabilities within 2e-5 relative, pool winners equal (`test_cosim_policy`). With the
  network in place, the pedals over the golden route are the reference's within 1e-7, in process and through the
  agent's link into the real `spc_cosim_server` (`the_network_drives_the_golden_route_like_the_reference`,
  `eval/tests/cosim/test_server_link.py`; both pad the two-wheeler as the reference does, not as the server's default).
- **A CaRL-reward run** (`env.reward_mode carl`, `sim/README.md`): the shadow env keeps the run's reward mode, so its
  rows end in the value head's own nine columns and the network loads with the run's `critic_head.value_inputs.weight`
  (`src/policy/README.md`); the actor never reads them (logits bit for bit those of the network without them), the
  value head adds Wc times them before its ReLU, as a bias of that size would
  (`the_value_head_adds_its_own_inputs_and_the_actor_ignores_them`). The shadow env steps the simulator every policy
  step (`drive_worker_step`), so the ride those columns describe follows the ego as in training; only the value on
  the replay pages depends on them.
- **A run with `env.human_pose_reward`** (`sim/README.md`, "The human's pose in log replay") goes the same way: the
  shadow env keeps the option, so its rows end in the value head's seven columns (one with `flag`), which are 0 there
  (the shadow ego has no log), and the network loads with the run's `critic_head.value_inputs.weight` [256][8]; the
  same test covers both column counts.
- **The agent** (`eval/tests/cosim/test_carla_agent.py`): on a stand-in CARLA world, driven the way each leaderboard
  drives an agent, it sends the route and tick messages, returns the controls and changes the world exactly as the
  two agents it replaced did (`tests/golden/cosim/carla_agent_messages.json`; its exporter
  `tools/export_carla_agent_goldens.py` went on 2026-11-25, git history; the test rewrites it in the golden update
  mode). One difference since 2026-12-10, written into the golden by that mode: the route message names no stop
  waypoint the leaderboard cannot score (`eval/cosim/README.md`; 3 of the stand-in world's 5 are such).
- The protocol over a socket, the settings and their refusals, numpy's .npz, Python's and numpy's arithmetic.
- **The replay pages are the reference's files:** a synthetic run folder (`tests/golden/cosim/pages_input/`: route
  folders and tidied flat files, a crashed attempt, a route whose replay survives only in its page, an older page, a
  passing route) rendered twice as the reference's script rendered it (failures with the routes file, then all): every
  file of `obs_html/` has the reference's size and CRC32, every page its panel and marks, the printed lines are the
  script's (`test_cosim_pages`).
- **Not checked here: CARLA itself.** The closed loop was compared statistically (PLAN.md section 10, 2026-11-24):
  four full longest6 runs (two models, v1 and v2) against the reference's server, paired by route run, **DS -1.5 (95 %
  interval -3.9 to +1.0) over 432 route runs**. The two servers' first controls differ by float32 rounding (1e-8), which
  CARLA grows to metres within a minute, so only 1 of 108 route runs ends alike; that is why the jobs repeat the routes
  over seeds. Routes recorded in CARLA (`COSIM_RECORD_DIR`) and replayed into both servers
  (`tools/replay_cosim_messages.py`) agree within 1e-4 apart from short bursts that re-converge; where a C++ run got
  stuck, the reference's server brakes the same way on every tick. Leaderboard 1.0 runs differ from run to run even with
  one server; Leaderboard 2.0 runs mostly repeat.

## Town13

Not in the reference, whose CARLA co-sim knows Town01 to Town06 and Town10HD: Town13 is CARLA's large map of
Leaderboard 2.0's validation routes (`eval/README.md`, "CARLA Town13 validation"). Four things carry it, each with the
other towns' results unchanged:

- **The map** is `opendrive__Town13.bin`, 857 MB and not in git (`maps/README.md`, "Town13"); the job names its
  folder to the server (`COSIM_TOWN_BIN_DIR`).
- **The town's offset has a height** (`carla_town_offset`: tx, ty, tz = -1100.98, 2642.11, -164.79). The map pipeline
  centres a bin on the mean of its lane points, and Town13 lies 165 m up in CARLA, so its bin is 165 m lower than
  CARLA; the reference's towns have tz 0. The calibration's height test, the reference's "more than 5 m off", is
  taken against the town's tz (`carla_calibrate_town_offset`; for tz 0 the same test and message).
- **The lane searches of the route start go through a grid** (`cosim_segment_grid.hpp`). The reference computes the
  distance from every driving waypoint of the town to every lane segment four times (the calibration) and from every
  light's probe points to every segment (the light map). Town13 has 127,700 lane segments and CARLA gives about as many
  waypoints: 0.7 ms for one waypoint's scan, six minutes for the calibration, at every route start. The grid (20 m
  cells, each listing the segments that touch it) answers both searches with exactly the scan's result: the same
  segment, the same float64 bits, the first of equal distances, and the scan itself wherever its argument does not hold
  (a non-finite or far coordinate). Town13's four passes take 0.33 s. `tests/cosim/test_cosim_segment_grid.cpp`
  compares grid and scan on the eight towns of `maps/carla` and on made-up segments with exact ties, points on cell
  borders and far outside, and five cell sizes; Town13 itself was compared at 3,831 points (2026-12-09, the dev PC).
- **The CARLA shadow env has no neighbour cache** (`cosim_carla_env_setup`, since 2026-12-09; nuPlan's has none since
  2026-12-04, below). The simulator's cache names a map's grid entities with 16 bits and refuses a map with more than
  65,535 (`map_data.h` `cache_neighbor_offsets`); Town13 has 251,000. Without the cache the reference's own function
  writes the same road rows, so the setting is the same for every town; `test_cosim_shadow`'s goldens, recorded with
  the cache, hold.

What a route on Town13 costs a server besides: the simulator keeps the 850 MB table of lane distances and a light
state per driven step and light (1,141 lights x 4 bytes: 4.6 KB a tick, 110 MB for a run of 20 min), and the agent
sends every light's state each tick. A route may take `kCosimMaxPolicySteps` = 400,000 ticks (20,000 s of game time at
20 Hz), after which the server answers with an error. No route gets there: Leaderboard 2.0 itself ends one when it has
run for 300 s plus the time its progress would take at a tenth of the speed limit (`RouteTimeoutBehavior`), at most
16,558 s on the longest of the Town13 and longest6 routes. The reference's cap is 100,000 ticks, 5,000 s; until
2026-12-13 it was this server's, with the light states of all of them in memory from the start (456 MB), and it ended 4
of some 1,600 Town13 route runs, which the job then drove again from their start (`docs/history/town13_val.md`, "The
sweeps' Town13 half").

## nuPlan

nuplan-devkit imports the planner class (`eval/cosim/nuplan_planner.py`, Hydra target
`nuplan_planner.OpenGigaFlowPlanner` with `eval/cosim` on `PYTHONPATH`) and calls it with its own Python objects, so the
class stays Python, thin: it checks its settings once per process (`spc_nuplan_server --check-settings`), and in a
scenario's first planning call starts one `spc_nuplan_server` (`NUPLAN_SERVER_BINARY`, through
`eval/cosim/server_link.py`) and sends what nuPlan's map says (CaRL's route correction, the route's lanes, the roadblock goals,
the signalised connectors near the ego, the logged ego for the replay; the city's GPKG landmarks when the city bin's
origin is not cached); every call it sends the ego, the tracked objects (static clutter marked when its box lies on a
lane) and the light statuses, and turns the reply into CaRL's `ActionTrajectory`. Every failure ends the server at
once (nuPlan keeps failed runners referenced). The job (`eval/scripts/slurm/eval_nuplan.sh`) builds the server and
`spc_cosim_pages` (`build_spc_program.sh`), evaluates `final_model.safetensors`, and renders the replay pages:
`eval/scripts/eval/nuplan_page_data.py` reads what the pages show from nuPlan's parquet metric files (pandas, as the
reference's `render_obs_html.py` read them) into `obs_html/page_data.json`, then `spc_cosim_pages --nuplan` renders.
No simulator binding is built for nuPlan any more. `NUPLAN_RECORD_DIR=<dir>` records every message and reply of a
scenario. A server holds one city bin: Las Vegas (87 MB) peaks at 319 MB per server, 223 MB of which is the program
and its shared libraries (cuBLAS and cuBLASLt, 600 MB on disk, come in through the parameter layout of `src/policy`;
the server never calls them, and every server start loads them).

**No neighbour cache in nuPlan's shadow env** (`cosim_nuplan_env_setup`, since 2026-12-04; not in the reference). The
simulator's neighbour cache (`use_neighbor_cache`, the list of road elements around every grid cell of the map) is
filled for the whole city when the env is made, and one ego reads a few hundred cells in a 15 s scenario. On the
Las Vegas bin that was 6.2 of the 6.4 s a server ran for a scenario on the dev PC (`cache_neighbor_offsets`, 94 % of
its samples) and the whole of the planner's first call; without it the setup takes 0.16 s, the 149 steps 0.22
instead of 0.21 s, and the server peaks at 319 instead of 650 MB. The observations are the same: the reference's own
function reads the same cells in the same order (`tests/sim/c_tests/test_drive_map_cache.c`), the goldens of
`test_nuplan_planner` (recorded with the cache) hold bit for bit, a second case of that test runs every golden
scenario both ways, and Val14 gives byte-identical `scenarios.csv` and `overview.csv` (job 12981 against job 12709).
`use_neighbor_cache: true` among the planner's `env_overrides` brings the cache back. CARLA's shadow env has none
either since 2026-12-09 ("Town13" above); AlpaSim's keeps it: its map is a scene.

What holds (`tests/cosim/test_nuplan_*.cpp`, `test_cosim_goals.cpp`; Python: `eval/tests/cosim/test_nuplan_planner.py`):
- **Bit for bit with the reference's planner on real scenarios:** `tools/export_nuplan_goldens.py` (removed 2026-11-25;
  git history; `test_nuplan_planner` rewrites the `<token>.expected.txt` files in the golden update mode) ran the reference's
  planner (put back from the reference checkout) in nuPlan's `run_simulation.py` on three Pittsburgh scenarios of
  nuPlan's mini split (`tests/golden/nuplan/`, with the whole city bin) and recorded the thin planner's messages next
  to what the reference computed. With the reference's policy outputs in the network's place, every observation row,
  the origin, the light connectors' elements, the route goals, C_acc, per call the commands, raw action, goal window
  and light states, and the replay file are the reference's bits; with the run's network on the CPU the commands
  are within 2e-6 (`test_nuplan_planner`). The protocol through a socket, the settings with the reference's messages.
- The bicycle commands with the reference's bits in every branch, the light matching, slots, pads, light states, the
  origin cache and the registration (its ICP gives the reference's bits; on the real Pittsburgh bin it wrote exactly
  the reference's origin), the goal window and the yellow countdown with the reference's own cases.
- **In nuPlan, closed loop** (this machine, the golden scenarios): the thin planner's first messages are the
  export's, and its commands stay within 2.2e-6 of the reference planner's over whole scenarios. Val14 on the cluster:
  PLAN.md section 10.
- **The replay pages byte for byte** (`test_nuplan_pages`, which rewrites `pages_expected.txt` in the golden update
  mode): `tools/export_nuplan_page_goldens.py` (removed 2026-11-25; git history) ran the reference's
  `render_obs_html.py` (put back from the reference checkout) three times on a synthetic group folder
  (`tests/golden/nuplan/pages_input`: the aggregator's table with the real one's columns, the metric files, replays,
  an older page as the only source of a scenario, a scenario without a score, one nuPlan never scored); every file of
  `obs_html/` after each render is the reference's. `eval/tests/spc/test_nuplan_page_data.py` writes that folder's
  `page_data.json` again byte for byte.

## AlpaSim

AlpaSim (NVIDIA's closed-loop simulator on NuRec scenes; the fork in `~/alpasim` with the actor states and the direct
control in its protocol, its branch `damiano/e2e-corridor-fix` since 2026-12-04: AGENTS.md sections 8.3 and 11) calls
its driver over gRPC, so nothing of AlpaSim imports this repository's code. The
reference's evaluation used alpasim-training's host and its teacher, a Python driver over the reference's package;
since 2026-11-24 `spc_alpasim` replaces both (`src/app/alpasim_main.cpp`; the protocol: `third_party/alpasim_grpc`,
compiled with the toolchain's gRPC, `tools/setup_toolchain.sh grpc`). The job (`eval/scripts/slurm/eval_alpasim.sh`)
starts AlpaSim's own wizard, which starts AlpaSim's services in containers and serves its runtime, then
`spc_alpasim evaluate`:
- `alpasim_driver.hpp`: the teacher (alpasim-training's `TeacherDriver` and `ShadowScene`): per rollout a replay env of
  the scene's bin (`cosim_alpasim_env_setup`), each tick AlpaSim's rig pose and actors into the bin frame
  (`alpasim_bridge.hpp`), every bin agent slot overwritten (slots by actor id, the nearest when too many,
  pedestrian and two-wheeler boxes padded, seconds at standstill), the goals (three from AlpaSim's route every tick,
  below), the policy's mean action, one step, steering and acceleration read back from the observation and rescaled
  to AlpaSim's wheelbase; the observation replay with the logged ego as the ghost.
- `alpasim_service.hpp`: the egodriver service without gRPC (alpasim-training's `EgodriverGrpcServicer`): sessions, the
  step buffers, the records the evaluation keeps. A session may end before its first drive: AlpaSim closes the session of a
  rollout that fails on its scene's first frame and plays it again (its renderer does that now and then). It writes no replay.
- `alpasim_grpc.hpp`: the gRPC server and the runtime client (`closed_loop_evaluation.py`): the runtime's scenes in its
  order, batches of the topology's capacity, failed rollouts recorded and scored 0, AlpaSim's own
  `eval.aggregation.main` for the official score. The server has up to 8 threads for each rollout of a batch: gRPC refuses a
  call that finds no thread, and a rollout sends six at once.
- `alpasim_eval.hpp`: `evaluation.yaml`, `failed_rollouts.json`, the official score, `results.txt`, the scene selection
  and the camera group, as the reference wrote them; and the group without a camera for AlpaSim's headless rollouts
  (`spc_alpasim cameras --headless 1`, the evaluation without the renderer: `eval/README.md`, "AlpaSim without its
  renderer").
- `alpasim_pages.hpp` (`spc_cosim_pages --alpasim`): the replay pages (the reference's `render_alpasim_obs_html.py`),
  after `eval/scripts/eval/alpasim_page_data.py` read AlpaSim's per-step parquet metrics with AlpaSim's own pandas.

**The teacher** (`alpasim_driver.hpp`) is alpasim-training's `main` at `2469b83` (merged 2026-11-27), ported on
2026-12-04 because the released opengigaflow v1.0.0 weights were evaluated with it; it is the evaluation job's
protocol 441 (`eval/README.md`, "AlpaSim's protocol"), whose goals are what the AlpaSim challenge allows.
- **The goals:** every tick the teacher takes three goals from the route AlpaSim sends with the drive request
  (`AlpasimRouteGoals`, the reference's `RouteGoals`): the route's first finite waypoint, its last, and a third 200 m
  beyond the last on the line through both. AlpaSim sends 20 waypoints up to 80 m ahead; with
  `runtime.simulation_config.route_start_offset_m=40`, which the reference's wizard call and the job pass, the first
  lies 800/19 = 42.1 m ahead, so the goals are about 42, 80 and 280 m away and are written into the env at the ego's
  height (`alpasim_goal_write`). A route with fewer than two finite waypoints keeps the goals of the tick before. The
  goal radius is 2 m (`--goal-radius`), the reference's. Each goal's direction is the step towards it, from the ego or
  from the goal before (the reference's), and the simulator takes as a goal's lane one within 45 degrees of that
  direction (`find_goal_lane`): a goal around a corner has no lane, or a neighbouring one, until the ego is about 20 m
  before the corner, and the lane rows' two goal-distance columns are 0 meanwhile. It costs nothing measurable
  (`docs/evaluation.md` section 8.3).
- **The handover:** at a session's first drive the jerk integrator starts from the ego's own motion, not from zero:
  its speed, yaw rate and longitudinal acceleration from parabolas fitted to its poses of the last 0.5 s
  (`alpasim_motion_from_poses`, `alpasim_takeover_state`: the reference's `motion_from_poses` and `takeover_state`),
  so the acceleration and the steering continue across the handover. The reference's refusals are kept: a route
  whose timestamp is not the drive's, a first drive with fewer than three poses in those 0.5 s.
- **The simulator** behind `2469b83` is PufferDrive `cda8d310`, the parent of the reference commit `c36636c5` with the
  same C code; its `use_neighbor_cache=false` gives the same observations (`tests/sim/c_tests/test_drive_map_cache.c`);
  VRU pad, partner split, force-GT phase and step are the values here.
- **The teacher before it, removed:** alpasim-training's `main` at `3b8a0b0` (2026-11-17), the teacher of the
  reference's own AlpaSim evaluation (job 10994 of `spc_alpasim` reproduced job 6823's score and every scene's
  discrete metrics, `eval/README.md`), took its goals from the scene's bin along the logged drive (the goal modes
  `gt_time:<s>`, the evaluation's `gt_time:5` one every 5 s of the logged drive, `gt` and `route`) and started the
  integrator from zero. It was the job's protocol 405, whose scores `docs/results.md` section 1.2 lists, and went with
  that protocol on 2026-12-15 (user: "yes", to removing its goal modes and tests too), with `--goal-mode` and its
  goldens (git history). The two protocols' scores do not compare: other goals, another handover, other scenes (441:
  the AlpaSim challenge's validation split `nurec_curated_val`, which holds protocol 405's 405 scenes and 36 more,
  every scene whatever its conversion checks) and other bins (the stop-mark build, in which 175 of the 405 scenes'
  bins differ from protocol 405's).
- **The commands** (2026-12-08; not in the reference). The driver sends the steering angle and acceleration of the policy's own
  car, a kinematic one. AlpaSim's car has tyre slip and two lags of 0.1 s, and turns 0.89, 0.67 and 0.48 of what the policy
  wants at 10, 20 and 30 m/s. With `AlpasimDriverSettings.correct_commands` (`--correct-commands 1`; off by default) the driver
  sends what makes AlpaSim's car drive the wanted path (`alpasim_correct_command`; the test drives a copy of AlpaSim's vehicle
  model with it).

What holds besides the teacher (`tests/cosim/test_alpasim_*.cpp`; `tests/golden/alpasim/`: the golden run, the scene
bins, the inputs of the selection, the evaluation and the replay pages; `test_alpasim_eval` and `test_alpasim_pages`
rewrite their expected outputs in the golden update mode, `python_numeric.txt` is CPython's and numpy's and stays):
- **More actors than the bin has slots** (`test_alpasim_driver`; none of the recorded rollouts has that): the nearest
  slot_count - 1 get slots, by squared distance and then id, new ones in the order of their ids; a later tick's new
  actors take the slots of departed ones in those ids' order. The bit-for-bit evidence of this was 3b8a0b0's goldens.
- **The service** (`test_alpasim_service`): the latest pose by its time and the dynamic state that arrived last reach the
  driver (a rollout whose messages list their poses newest first gives the same commands), a drive needs ego motion
  and a route and uses up its step when it fails, a retry replaces the session, images may come after the last drive,
  16 sessions at once give the commands they give alone.
- CPython's `math.hypot`, `math.dist` and numpy's `arange`, which the teacher's arithmetic relies on (libm's `hypot`
  differs in 0.5 % of cases), on 4,400 values of Python 3.12 (`test_alpasim_bridge`).
- `results.txt` byte for byte as the reference job's snippet writes it, the official score's rounding, PyYAML's float
  spellings, the scene selection as the reference job's, the camera group as the host's, the headless group with the
  camera group's keys and no camera (`test_alpasim_eval`; the program's options and refusals: `test_alpasim_grpc`).
- **The replay pages byte for byte** (`test_alpasim_pages`, which rewrites `pages_expected.txt` in the golden update
  mode; `eval/tests/spc/test_alpasim_page_data.py` checks and rewrites the folder's `page_data.json`):
  `tools/export_alpasim_page_goldens.py` (removed 2026-11-25; git history) ran the reference's
  `render_alpasim_obs_html.py` (put back from the reference checkout) three times on a synthetic tidied run
  (`tests/golden/alpasim/pages_input`: scenes passing, colliding at fault, off-road with scoring stopped, failed,
  slow, with steps before the handover, one whose replay is gone, one never scored); every file of `obs_html/` after
  each render, every panel and the printed line are the reference's.
- The job script itself with stand-ins for AlpaSim's wizard and the programs, the protocol and the refusal of 405's
  settings (`eval/tests/spc/test_alpasim_job.py`).

What holds for the teacher (goldens `tests/golden/alpasim_route/`, `tests/golden/README.md`). The inputs are real:
what AlpaSim's runtime sent the driver in four rollouts of the released weights' own evaluation (seed 2000, its
`rollout.asl` logs as traces, `tools/alpasim_asl_trace.py`: every ego pose, route, actor and the commands that driver
returned), with that evaluation's bins. `tools/make_alpasim_route_goldens.py` replays them through alpasim-training
`2469b83`'s `TeacherDriver` on the CPU, open loop (the logged poses, the teacher's own integrator state), and records
what it computed; the C++ tests replay the same traces.
- **Bit for bit with the teacher:** with the reference's policy outputs in the network's place, on all 727 drives of
  the four rollouts the steering angle and acceleration, the three goals, every state, size and goal write into the
  shadow env, the observation rows and the replay files are the reference's (`test_alpasim_driver`, which rewrites
  `<scene>.expected.txt` in the golden update mode), also through the service's calls (`test_alpasim_service`) and
  over gRPC with the messages as AlpaSim sends them (`test_alpasim_grpc`). The integrator state enters the env only
  as float32 at the first tick, and the command is read back from the env's observation, so the fit's last bits
  (next bullet) reach no later number.
- **The takeover's fit meets numpy's to its rounding, not bit for bit:** `np.polyfit` is a LAPACK SVD whose last
  bits depend on the BLAS build; `alpasim_motion_from_poses` solves the same least squares by a QR decomposition in
  extended precision. On the four rollouts' takeovers the seven numbers (the fitted motion and the integrator state)
  differ from numpy's by at most 1.9e-13 relative (`<scene>.takeover.txt`, written by the tool only and compared
  with a 1e-12 bound); on 49 synthetic pose windows by at most 4.0e-12 from numpy and 1.8e-15 from the exact
  rational solution (`python_numeric.txt`, `test_alpasim_bridge`).
- **The parts on fixed inputs** (`python_numeric.txt`, 379 cases from the reference's own functions and numpy;
  `test_alpasim_bridge`): numpy's `unwrap`, the route goals (routes with NaN padding, fewer than two finite
  waypoints, coincident ends), the goal write's float32 arithmetic and the takeover state within the simulator's
  limits, all bit for bit.
- **The reference's refusals:** a stale route and a first drive with too few poses give the reference's messages,
  from the driver, the service and over gRPC (there as the call's error).
- **With the run's own network, the commands are the logged run's within float32 rounding**
  (`tests/cosim/alpasim_trace_probe.cpp`, a development tool: the released seed 2000 weights through the C++ driver
  over the four traces, against the commands the logged driver sent from a GPU). Three rollouts: steering within
  2.0e-6 rad and acceleration within 1.5e-3 m/s^2 on every drive. The fourth (32be03e4): 2.9e-4 rad and 0.26 m/s^2,
  first more than 0.01 m/s^2 apart at drive 138, while the ego brakes to a standstill; the reference's own teacher
  on the CPU is as far from that log (0.24 m/s^2, from drive 135), so that is PyTorch's GPU against a CPU, not the
  port. Against the reference's teacher on the CPU the probe's commands are within 1.3e-5 rad and 1.1e-3 m/s^2 on
  the three and 3.4e-4 rad and 0.27 m/s^2 on the fourth.
- **In AlpaSim itself** (job 13100, 2026-12-04; `eval/README.md`, "Checked"): ten scenes with the seed 2000
  weights give that evaluation's infraction flags in every scene and its score (82.21 against 82.22), and the four
  rollouts above, run again closed loop, stay within 0.05 mm, 0.6 mm, 4.6 cm and 13.8 cm of its egos over their
  20 s. The 441 scenes of the three released seeds: `docs/history/alpasim.md`.

## Not ported

- AlpaSim's teacher BEV stream (`RENDER_VIDEO=1`) and `teacher_handover`; the reading of AlpaSim's parquet metrics for
  the pages (`eval/scripts/eval/alpasim_page_data.py`, pandas, as for nuPlan).
- The reading of nuPlan's parquet metric files for the pages (`eval/scripts/eval/nuplan_page_data.py`, pandas): C++
  has no parquet reader here, and the page data is a few hundred kilobytes.
- The HTML report (`eval/scripts/eval/analyze_carla_cosim.py`, `REPORT=1`, off by default) stays Python and reads
  what the server writes (world log, telemetry); `tidy_carla_run.py` and the result parsers are plain Python without
  opengigaflow.
