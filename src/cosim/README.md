# cosim: the CARLA leaderboard agents' policy server in C++ (spc_cosim_server) and the runs' replay pages (spc_cosim_pages)

The policy behind the CARLA longest6 evaluations (Leaderboard 1.0 and 2.0) without Python: the port of the reference's
policy server and shadow env (PufferDrive at `sim/REFERENCE_COMMIT`: `opengigaflow/ocean/cosim/carla/shadow_ego.py`,
`carla/lb1/policy_server.py`, `carla/lb1/lb1_protocol.py`, `carla/lb1/ground_truth.py`, `carla/controller.py`,
`carla_bridge.py`, `goals.py`, `light_timing.py`, `arch.py`, `obs_replay.py`). The leaderboard agents stay Python,
because the leaderboards import them and CARLA's API is Python: `eval/opengigaflow/ocean/cosim/carla/lb1/
leaderboard_agent.py` (Leaderboard 1.0, CARLA 0.9.10.1, Python 3.7) and `carla/leaderboard_agent.py` (Leaderboard
2.0, CARLA 0.9.15, Python 3.10) read CARLA and start one server per route through `carla/lb1/policy_server_link.py`;
they import nothing of opengigaflow. nuPlan and AlpaSim stay in Python (`eval/`). The reference's Python server and
page renderer were removed from `eval/` on 2026-11-24; `tools/reference_cosim.py` puts them back from the reference
checkout (git show at `eval/REFERENCE_COMMIT`, into a temporary copy of `eval/`) for the two tools that still run them:
`tools/export_cosim_goldens.py` and `tools/replay_cosim_messages.py --python`.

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
| `../app/cosim_pages_main.cpp` | `render_carla_obs_html.py` `main` | `spc_cosim_pages <run dir> [--routes <xml>] [--select failures\|all] [--workers <n>]` |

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
`models/*`); no `.pt` file is needed. The options are the reference's environment variables (`CosimSettings` in `cosim_shadow.hpp`):
`COSIM_MAX_SPEED_MPS` (30), `COSIM_ZERO_PARTNER_STOPPED_TIME` (1), `COSIM_VRU_SIZE_PAD_M` (0.8),
`COSIM_OBS_SLOTS_PARTNERS_N` (40), `COSIM_PEDAL_YELLOW_MARGIN` (1), `COSIM_TOWN_BIN_DIR`
(`eval/opengigaflow/resources/carla` of the repository it was built in), the outputs `COSIM_TELEMETRY`, `COSIM_WORLD_LOG`,
`COSIM_OBS_HTML` (+ `COSIM_OBS_HTML_RENDER`, `COSIM_OBS_HTML_MAX_STEPS`); `COSIM_DEVICE` must be `cpu` or unset. Leaderboard
2.0's agent sends its CaRL-criteria flags with each tick (`"carla_flags"`), Leaderboard 1.0's its observations, from
which the server computes them (`cosim_server.hpp`).

`COSIM_RECORD_DIR=<dir>` makes the agents record every message and reply of a route;
`tools/replay_cosim_messages.py` replays a recording into `spc_cosim_server` or, with `--python`, into the reference's
server (put back from the reference checkout) and compares the pedals.

The jobs also render the replay pages with `spc_cosim_pages` (`OBS_HTML`, `SPC_COSIM_PAGES`), so a CARLA job imports
nothing of opengigaflow unless `REPORT=1` asks for the HTML report.

## What holds (tests in `tests/cosim/`, `eval/tests/spc/test_cosim_client.py`)

The goldens (`tests/golden/cosim/`, `tools/export_cosim_goldens.py`, which runs the reference's files from the reference
checkout) are the reference's own server on a synthetic Leaderboard 1.0 route through a Town01 junction (300 ticks; a CARLA frame shifted against the stored town offset; all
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
  agents' link into the real `spc_cosim_server` (`the_network_drives_the_golden_route_like_the_reference`,
  `test_cosim_client.py`).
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

## Not ported

- nuPlan's planner and AlpaSim's teacher (their evaluators import the Python package).
- The HTML report (`eval/scripts/eval/analyze_carla_cosim.py`, `REPORT=1`, off by default) stays Python and reads
  what the server writes (world log, telemetry); `tidy_carla_run.py` and the result parsers are plain Python without
  opengigaflow.
