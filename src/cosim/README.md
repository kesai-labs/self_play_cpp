# cosim: the co-simulations' policy servers in C++: CARLA's (spc_cosim_server), nuPlan's (spc_nuplan_server), the replay pages of both (spc_cosim_pages), and AlpaSim's driver (spc_alpasim)

The policy behind the CARLA longest6 evaluations (Leaderboard 1.0 and 2.0) without Python: the port of the reference's
policy server and shadow env (PufferDrive at commit `c36636c5`: `opengigaflow/ocean/cosim/carla/shadow_ego.py`,
`carla/lb1/policy_server.py`, `carla/lb1/lb1_protocol.py`, `carla/lb1/ground_truth.py`, `carla/controller.py`,
`carla_bridge.py`, `goals.py`, `light_timing.py`, `arch.py`, `obs_replay.py`). The leaderboard agent stays Python,
because the leaderboards import it and CARLA's API is Python: `eval/cosim/carla_agent.py` (one file for Leaderboard
1.0, CARLA 0.9.10.1, Python 3.7, and Leaderboard 2.0, CARLA 0.9.15, Python 3.10; `eval/cosim/README.md`) reads CARLA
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
| `cosim_bridge.{hpp,cpp}` | `carla_bridge.py` (its numeric part) | CARLA frame <-> bin frame, the offset calibration against CARLA's lanes, lights mapped onto bin elements (junction outliers dropped), light stop lines moved onto the leaderboard's, CARLA's stop-sign trigger volumes as stop lines, light states and timers |
| `cosim_goals.{hpp,cpp}` | `goals.py`, `light_timing.py` | route goals from the leaderboard's target points, the sliding goal window, the yellow countdown |
| `cosim_pedals.{hpp,cpp}` | `carla/controller.py` | `PedalMap`: acceleration and curvature -> throttle, brake, steer per blueprint and gear |
| `cosim_ground_truth.{hpp,cpp}` | `carla/lb1/ground_truth.py` | the Leaderboard 1.0 criteria for the telemetry's carla_* columns |
| `cosim_npz.{hpp,cpp}` | `np.savez_compressed` | the world log's .npz (numpy's format: a ZIP of .npy files) |
| `cosim_shadow.{hpp,cpp}` | `carla/shadow_ego.py` `ShadowEgo`, `obs_replay.py` | the route's set-up, one tick, telemetry, world log, replay (through `src/eval/eval_replay.hpp`) |
| `cosim_server.{hpp,cpp}` | `carla/lb1/policy_server.py` `serve`, `lb1_protocol.py` | the protocol and the message loop |
| `../app/cosim_server_main.cpp` | `policy_server.py` `main` | `spc_cosim_server --checkpoint <model> --socket-fd <fd> --route-tag <tag>`; `--print-settings` |
| `cosim_pages.{hpp,cpp}` | the reference's `scripts/eval/render_carla_obs_html.py`; `eval/scripts/eval/carla_run_layout.py`, `viz.py` `read_replay_source`, `read_replay_zlib` | after the routes: the replay page of each failed (or every) route run with its leaderboard panel (scores, infractions, a link to the frame of each) and the ego's infraction marks, and `obs_html/index.html`; reads route folders and tidied runs, takes the replay from a page rendered before when only that is left, removes a route run's older page |
| `nuplan_pages.{hpp,cpp}` | the reference's `scripts/eval/render_obs_html.py` but its parquet reading; `viz.py` `read_replay_zlib` | after a nuPlan run: the replay page of each selected scenario (a score below `--max-score`, a `--metric` below 1, `--tokens`) with its score panel (the score, every scored metric with a link to the step it was first violated at, the shadow env's collision step, nuPlan's comfort failures), `obs_html/index.html`, `--prune`; from `obs_html/page_data.json`, which `eval/scripts/eval/nuplan_page_data.py` (pandas, the nuPlan environment) writes first |
| `../app/cosim_pages_main.cpp` | `render_carla_obs_html.py` `main`, `render_obs_html.py` `main` | `spc_cosim_pages <run dir> [--routes <xml>] [--select failures\|all] [--workers <n>]`; `spc_cosim_pages --nuplan <group dir> [--max-score <x>] [--metric <column>]... [--tokens <token>...] [--prune] [--workers <n>]` |
| `cosim_obs_replay.{hpp,cpp}` | `obs_replay.py` `ObsReplayCapture` | the replay of a shadow env's policy agent (frames, clipped observation rows, policy outputs), written with the road elements near the ego's path; an explicit ghost (nuPlan's logged ego). Shared by `cosim_shadow` and `nuplan_planner` |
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
`COSIM_MAX_SPEED_MPS` (30), `COSIM_ZERO_PARTNER_STOPPED_TIME` (1), `COSIM_VRU_SIZE_PAD_M` (0.8),
`COSIM_OBS_SLOTS_PARTNERS_N` (40), `COSIM_PEDAL_YELLOW_MARGIN` (1), `COSIM_TOWN_BIN_DIR`
(`maps/carla` of the repository, `resolve_resource_path`), the outputs `COSIM_TELEMETRY`, `COSIM_WORLD_LOG`,
`COSIM_OBS_HTML` (+ `COSIM_OBS_HTML_RENDER`, `COSIM_OBS_HTML_MAX_STEPS`); `COSIM_DEVICE` must be `cpu` or unset. On Leaderboard
2.0 the agent sends its CaRL-criteria flags with each tick (`"carla_flags"`), on Leaderboard 1.0 its observations, from
which the server computes them (`cosim_server.hpp`).

`COSIM_RECORD_DIR=<dir>` makes the agent record every message and reply of a route;
`tools/replay_cosim_messages.py` replays a recording into `spc_cosim_server` or, with `--python`, into the reference's
server (put back from the reference checkout) and compares the pedals.

The jobs also render the replay pages with `spc_cosim_pages` (`OBS_HTML`, `SPC_COSIM_PAGES`), so a CARLA job imports
nothing of opengigaflow unless `REPORT=1` asks for the HTML report.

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
- **The network is the reference's up to float32 rounding:** against PyTorch's CPU outputs, logits within 1.6e-6, the
  action, value, entropy and probabilities within 2e-5 relative, pool winners equal (`test_cosim_policy`). With the
  network in place, the pedals over the golden route are the reference's within 1e-7, in process and through the
  agent's link into the real `spc_cosim_server` (`the_network_drives_the_golden_route_like_the_reference`,
  `eval/tests/cosim/test_server_link.py`).
- **A CaRL-reward run** (`env.reward_mode carl`, `sim/README.md`): the shadow env keeps the run's reward mode, so its
  rows end in the value head's own nine columns and the network loads with the run's `critic_head.value_inputs.weight`
  (`src/policy/README.md`); the actor never reads them (logits bit for bit those of the network without them), the
  value head adds Wc times them before its ReLU, as a bias of that size would
  (`the_value_head_adds_its_own_inputs_and_the_actor_ignores_them`). The shadow env steps the simulator every policy
  step (`drive_worker_step`), so the ride those columns describe follows the ego as in training; only the value on
  the replay pages depends on them.
- **The agent** (`eval/tests/cosim/test_carla_agent.py`): on a stand-in CARLA world, driven the way each leaderboard
  drives an agent, it sends the route and tick messages, returns the controls and changes the world exactly as the
  two agents it replaced did (`tests/golden/cosim/carla_agent_messages.json`; its exporter
  `tools/export_carla_agent_goldens.py` went on 2026-11-25, git history; the test rewrites it in the golden update
  mode).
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
`use_neighbor_cache: true` among the planner's `env_overrides` brings the cache back. CARLA's and AlpaSim's shadow
envs keep it: their maps are a town or a scene, and a server runs for a whole route.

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
control in its protocol, its branch `damiano/e2e-corridor-fix` since 2026-12-04: README.md sections 8.3 and 11) calls
its driver over gRPC, so nothing of AlpaSim imports this repository's code. The
reference's evaluation used alpasim-training's host and its teacher, a Python driver over the reference's package;
since 2026-11-24 `spc_alpasim` replaces both (`src/app/alpasim_main.cpp`; the protocol: `third_party/alpasim_grpc`,
compiled with the toolchain's gRPC, `tools/setup_toolchain.sh grpc`). The job (`eval/scripts/slurm/eval_alpasim.sh`)
starts AlpaSim's own wizard, which starts AlpaSim's services in containers and serves its runtime, then
`spc_alpasim evaluate`:
- `alpasim_driver.hpp`: the teacher (alpasim-training's `TeacherDriver` and `ShadowScene`): per rollout a replay env of
  the scene's bin (`cosim_alpasim_env_setup`), each tick AlpaSim's rig pose and actors into the bin frame
  (`alpasim_bridge.hpp`), every bin agent slot overwritten (slots by actor id, the nearest when too many,
  pedestrian and two-wheeler boxes padded, seconds at standstill), the time goals along the logged drive
  (`gt_time:5`), the policy's mean action, one step, steering and acceleration read back from the observation and
  rescaled to AlpaSim's wheelbase; the observation replay with the logged ego as the ghost.
- `alpasim_service.hpp`: the egodriver service without gRPC (alpasim-training's `EgodriverGrpcServicer`): sessions, the
  step buffers, the records the evaluation keeps.
- `alpasim_grpc.hpp`: the gRPC server and the runtime client (`closed_loop_evaluation.py`): the runtime's scenes in its
  order, batches of the topology's capacity, failed rollouts recorded and scored 0, AlpaSim's own
  `eval.aggregation.main` for the official score.
- `alpasim_eval.hpp`: `evaluation.yaml`, `failed_rollouts.json`, the official score, `results.txt`, the scene selection
  and the camera group, as the reference wrote them.
- `alpasim_pages.hpp` (`spc_cosim_pages --alpasim`): the replay pages (the reference's `render_alpasim_obs_html.py`),
  after `eval/scripts/eval/alpasim_page_data.py` read AlpaSim's per-step parquet metrics with AlpaSim's own pandas.

**Which teacher.** The port is the teacher of alpasim-training's `main` at commit `3b8a0b0` (2026-11-17), the one the
reference's AlpaSim evaluation drove with (job 10994 of `spc_alpasim` reproduced job 6823's score and every scene's
discrete metrics, `eval/README.md`). That `main` has moved on (`2469b83`, merged 2026-11-27; compared on 2026-12-04)
and nothing here follows it, since no job reads that checkout. Its teacher now takes three goals from AlpaSim's route
each step (the route's first point 42.1 m ahead, its last 80 m ahead, a third 200 m beyond; its wizard passes
`runtime.simulation_config.route_start_offset_m=40`), where `gt_time:5` here puts them along the logged drive (that
option is gone there), and at the handover it continues the ego's acceleration and turn, fitted over its last 0.5 s
of poses, where this driver starts from zero. The same in effect: its simulator is PufferDrive `cda8d310`, the parent
of the reference commit `c36636c5` with the same C code; its `use_neighbor_cache=false` gives the same observations
(`tests/sim/c_tests/test_drive_map_cache.c`); goal radius, VRU pad, partner split, force-GT phase and step are the
values here. Its held-out split is `eval_441.txt`: the 405 scenes of `eval/cosim/alpasim_eval_405.txt` and 36 more.
The scores here compare with each other and with job 6823, not with an evaluation by today's alpasim-training.

What holds (`tests/cosim/test_alpasim_*.cpp`; goldens `tests/golden/alpasim/` from `tools/export_alpasim_goldens.py`
(removed 2026-11-25; git history; `test_alpasim_driver` and `test_alpasim_eval` rewrite the expected outputs in the
golden update mode, `python_numeric.txt` is CPython's and numpy's and stays),
which runs alpasim-training's teacher, with the reference's `goals.py` and `obs_replay.py` put back, on four NuRec
scenes closed loop through a stand-in AlpaSim with the evaluation's settings and run 1's model):
- **Bit for bit with the teacher:** with the reference's policy outputs in the network's place, per tick the steering
  angle and acceleration, the env action, every state, size and goal-window write into the shadow env, the slots, all
  600 observation rows, the time goals and the replay files (`test_alpasim_driver`), also through the service's calls
  (`test_alpasim_service`). One scene has more actors than slots.
- CPython's `math.hypot`, `math.dist` and numpy's `arange`, which the teacher's arithmetic relies on (libm's `hypot`
  differs in 0.5 % of cases), on 4,400 values of Python 3.12 (`test_alpasim_bridge`).
- `results.txt` byte for byte as the reference job's snippet writes it, the official score's rounding, PyYAML's float
  spellings, the scene selection as the reference job's, the camera group as the host's (`test_alpasim_eval`).
- **The replay pages byte for byte** (`test_alpasim_pages`, which rewrites `pages_expected.txt` in the golden update
  mode; `eval/tests/spc/test_alpasim_page_data.py` checks and rewrites the folder's `page_data.json`):
  `tools/export_alpasim_page_goldens.py` (removed 2026-11-25; git history) ran the reference's
  `render_alpasim_obs_html.py` (put back from the reference checkout) three times on a synthetic tidied run
  (`tests/golden/alpasim/pages_input`: scenes passing, colliding at fault, off-road with scoring stopped, failed,
  slow, with steps before the handover, one whose replay is gone, one never scored); every file of `obs_html/` after
  each render, every panel and the printed line are the reference's.
- The job script itself with stand-ins for AlpaSim's wizard and the programs (`eval/tests/spc/test_alpasim_job.py`).
- Not yet: a run in AlpaSim itself (the gRPC side needs the toolchain's gRPC; PLAN.md section 10 has the state).

## Not ported

- AlpaSim's teacher BEV stream (`RENDER_VIDEO=1`) and `teacher_handover`; the reading of AlpaSim's parquet metrics for
  the pages (`eval/scripts/eval/alpasim_page_data.py`, pandas, as for nuPlan).
- The reading of nuPlan's parquet metric files for the pages (`eval/scripts/eval/nuplan_page_data.py`, pandas): C++
  has no parquet reader here, and the page data is a few hundred kilobytes.
- The HTML report (`eval/scripts/eval/analyze_carla_cosim.py`, `REPORT=1`, off by default) stays Python and reads
  what the server writes (world log, telemetry); `tidy_carla_run.py` and the result parsers are plain Python without
  opengigaflow.
