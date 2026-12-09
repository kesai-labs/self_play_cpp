# eval: the reference's evaluation code, adapted for this trainer's models

Training in this repository is C, C++ and CUDA, and so is the self-play evaluation (`spc_eval`, `src/eval/README.md`,
run by `scripts/kesai/2_eval_selfplay.sh`; the reference's Python self-play job was removed once the C++ one matched it
on two full runs, 2026-11-23), and so are the policy behind the CARLA evaluations (`spc_cosim_server`,
`src/cosim/README.md`, since 2026-11-23: the leaderboard agents stay Python and start it per route) and their replay
pages (`spc_cosim_pages`; the reference's Python server and page renderer were removed here on 2026-11-24, after four
full longest6 runs of the C++ server matched the reference's statistically), and so is the work of the nuPlan planner
(`spc_nuplan_server`, since 2026-11-24: nuplan-devkit imports the planner class, which stays Python, reads nuPlan's map
and objects and starts the server per scenario; the server reproduces the reference's planner bit for bit with the
reference's policy outputs, tests/cosim/test_nuplan_planner.cpp) and its replay pages (`spc_cosim_pages --nuplan` since
2026-11-24, from what `scripts/eval/nuplan_page_data.py` reads of nuPlan's parquet files), and so is AlpaSim's driver
(`spc_alpasim`, since 2026-11-24: AlpaSim's own wizard starts its services, `spc_alpasim` serves the driver and
submits the scenes; the driver reproduces alpasim-training's teacher bit for bit with the reference's policy outputs,
tests/cosim/test_alpasim_driver.cpp; alpasim-training is no longer used) and its replay pages (`spc_cosim_pages
--alpasim`, from what `scripts/eval/alpasim_page_data.py` reads of AlpaSim's parquet metrics with AlpaSim's own pandas).
Otherwise this folder holds the evaluation parts of
the reference repository (PufferDrive, MIT licence in `LICENSE`) that the jobs still need: the job scripts, the result
tools, the map helpers `data_utils/` and the co-simulation agents, copied at the reference's commit `c36636c5` and
changed where this trainer's models needed it (user's decision of 2026-11-21: "move the necessary eval code into
our directory", "keeping the envs or docker for the eval part of the code is fine"). The reference's Python package
`opengigaflow` is no longer here (2026-11-25, "What was changed", last row): no evaluation runs PyTorch or the
reference's policy any more. The four evaluations, and CARLA's Town13 validation, which is this repository's own:

| Evaluation | Site script (`scripts/kesai/`) | Generic job | What runs the policy |
|---|---|---|---|
| Self-play (20,000 scenarios of 9,000 steps on the 8 CARLA towns; 80,000 until 2026-12-04) | `2_eval_selfplay.sh` | `scripts/slurm/eval_selfplay_cpp.sh` | this repository's C++ evaluation `spc_eval` (`src/eval/README.md`: no Python, the reference's scenarios, reports and replay pages), one MPI rank per GPU |
| nuPlan Val14, reactive and non-reactive | `3_eval_nuplan_reactive.sh`, `4_eval_nuplan_nonreactive.sh` | `scripts/slurm/eval_nuplan.sh` | `spc_nuplan_server` (`src/cosim/README.md`), one per scenario, started by `cosim/nuplan_planner.py` inside nuplan-devkit's simulation |
| CARLA longest6, Leaderboard 1.0 and 2.0 | `5_eval_longest6_v1.sh`, `6_eval_longest6_v2.sh` | `scripts/slurm/eval_longest6_v{1,2}.sh` | this repository's C++ policy server `spc_cosim_server` (`src/cosim/README.md`), one per route, started by `cosim/carla_agent.py`, and its replay pages `spc_cosim_pages` |
| CARLA Town13 validation (Leaderboard 2.0's 20 validation routes of about 12 km with scenarios; not in the reference; "CARLA Town13 validation" below) | `8_eval_town13_val.sh` | `scripts/slurm/eval_longest6_v2.sh` with `BENCHMARK=town13_val` | as longest6 v2: `spc_cosim_server`, one per route run, on the Town13 map of `experiments/carla_large_maps/` |
| AlpaSim (NuRec scenes) | `7_eval_alpasim.sh` | `scripts/slurm/eval_alpasim.sh` | this repository's `spc_alpasim` (`src/cosim/README.md`): AlpaSim's driver service and the scene submission, beside AlpaSim's own wizard and services in the job (enroot containers) |

## What is here

The layout is the reference's: `data_utils/` (the reference's second top-level package: the map-file helpers the
co-simulations and the CARLA report import), `scripts/` (`eval/` result tools, `slurm/` generic jobs, `kesai/` this
cluster's values), `tests/` (`unit_tests/`: the reference's tests of the tidy scripts;
`spc/`: this repository's tests of what it changed). Not the reference's: `cosim/`, what CARLA's leaderboards and
nuplan-devkit load (`cosim/README.md`; tests in `tests/cosim/`).
Moved out on 2026-11-25, with the package: the maps to the repository's `maps/` (training reads them too,
`maps/README.md`), the self-play benchmark file to `src/eval/benchmark.yaml`, the replay viewer's two HTML templates
to `src/eval/viz_*.html`, the video writer to `scripts/eval/mp4.py`.
Not copied: training scripts and configs, released weights. The simulator's C tests are the repository's
`tests/sim/c_tests/` (since 2026-11-25).

**Nothing here is compared with the reference any more** (since 2026-11-25, last row of the table below): the
inventory `REFERENCE_COMMIT`, which listed every file as byte-identical, adapted, replaced or added, and
`tools/check_eval_drift.sh`, which checked it against the reference checkout, are gone. The table keeps what was
changed and why; the files are this repository's to change.

## What was changed

Each change is marked by a comment at its place ("Not in the reference", "Evaluation-only copy").

| File | Change | Why |
|---|---|---|
| `data_utils/__init__.py` (added) | makes `data_utils` a regular package | in the reference it is a namespace package, which spans every folder of that name Python finds: with the editable install that includes the reference checkout's |
| `scripts/slurm/job_env.sh` | recognises this folder by `scripts/slurm/build_spc_program.sh` (the reference: `setup.py`; `REFERENCE_COMMIT` until 2026-11-25); no Python environment of its own: every Python step of a job names its interpreter (CARLA's and nuPlan's conda environments, AlpaSim's `.venv`). Until 2026-11-25 it required `VENV` (the reference: `.venv` in the checkout; on the cluster the reference checkout's), which no step used any more | the jobs need nothing of the reference checkout |
| `scripts/slurm/eval_*.sh` | no `.venv` (`eval_longest6_v1.sh`'s `SERVER_PY` comes from the site script: the `carl` conda env on kesai); `eval_nuplan.sh` evaluates the run's `final_model.safetensors` (no `.pt` conversion since 2026-11-24), builds `spc_nuplan_server` (`SPC_NUPLAN_SERVER`, `build_spc_program.sh`) and names it `NUPLAN_SERVER_BINARY`, builds `spc_cosim_pages` for the replay pages (`SPC_COSIM_PAGES`, unless `COSIM_OBS_HTML=0`) and no simulator binding (since 2026-11-24: neither the planner's process nor the pages need one), calls `scripts/check_import_origin.py` on the planner module with the interpreter that then runs it, and puts `NUPLAN_EXP_ROOT` into this folder | see below |
| `scripts/check_import_origin.py` (added) | imports the modules it is given (default: `data_utils`'s map helpers; the nuPlan launcher names its planner) and fails unless every loaded module of `opengigaflow` and `data_utils` comes from this folder; since 2026-11-25 any `opengigaflow` module is foreign | the reference's `.venv` has the reference installed in editable mode, and that install's import hook serves what this folder lacks from the reference checkout, silently (it did so for the training extension `opengigaflow._C` and for `data_utils`) |
| `scripts/kesai/cluster_env.sh` | `EXTERNAL_HOME` (the real home, from the user database), `PROJECT_ROOT` (fixed on kesai) with `require_inside_project`, a job home inside this folder, no bytecode, git never looks above the home | the rules of this project on the cluster, see "On the cluster". None of it is taken from the submitting shell's environment |
| `scripts/kesai/2_` to `7_*.sh` | `RUN_DIR` must be given, and it and every other place a script is told to write to (`COMPLETE_RUN`, `CKPT`, the self-play results folder name) must lie in the project folder; external paths from `EXTERNAL_HOME`; `PY` is never the submitting shell's; `WANDB_REPORT=0`, and the generic job is started through `eval_then_report.sh`, which reports the result to wandb at the end of the job when `REPORT_TO_WANDB=1`; `2_`: one run per job on one node (the reference: an array over its three seeds on four nodes); `3_`: the city bins are read from a copy inside this folder; `7_`: refuses to run (see "On the cluster"), and has the changes it will need besides (`config_full.yaml` copied next to the evaluated checkpoint copy, a clean-up that ends only this job's enroot containers) | results must stay in the project folder; the report is part of the evaluation job, never a job of its own, and the key is not in the environment of the evaluation itself |
| `scripts/kesai/submit_eval.sh`, `submit_run_evals.sh`, `run_evals_in_job.sh`, `default_evaluations.sh` (added) | the first calls `sbatch` for a site script from this folder, wherever it is called from; the second submits the evaluations of a run with it (the list of the fourth: nuPlan reactive and non-reactive, self-play, longest6 v2 and, since 2026-11-29, AlpaSim; longest6 v1 only when named, since 2026-11-26), all at once, each behind the training job when that is still running, and switches each job's report to wandb on; the third runs that list one after the other inside the training job (`EVALUATE=1` of `tools/cluster_train.sbatch`, since 2026-12-06) | the jobs' log paths are relative to the directory `sbatch` is called in; a run's evaluations start without anyone waiting for its training to end and run side by side on the free nodes (user, 2026-11-23); a new full run evaluates itself in its training job, so its evaluations wait for no node (user, 2026-12-06) |
| `scripts/kesai/eval_then_report.sh`, `report_run_evals.sh` (added) | the first is the last step of every site script: it runs the generic job and then, with `REPORT_TO_WANDB=1`, the second for this job's evaluation. The second finds the repository's `spc_wandb` (`SPC_WANDB_BINARY`, else the build of the run's checkout, else of this repository; a build from before the report command, 2026-11-23, is passed over; none found: an error, nothing is reported), brings the run up to date on wandb with `spc_wandb upload` (when the run has a `metrics.jsonl`) and reports the named evaluations (none named: all) with `spc_wandb report`, the reference's report script `eval_wandb_report.py` in C++ (same checks, refusals, lock and read-back; no Python, no wandb library; `src/wandb/README.md`, "Evaluation results"): the newest result folder of each that has its result file; a reported result gets `.reported_to_wandb` next to it and is not reported twice. The whole step holds a lock in the run directory; the key is read from `.wandb_key` of the project folder by `spc_wandb` itself and is in no process's environment (unless the caller's environment holds it) | wandb work is never a Slurm job of its own (user, 2026-11-23: a small extra job takes CPUs of a node and keeps whole-node jobs off it). The generic jobs' own report (`WANDB_REPORT=1`, the reference's `eval_wandb_report.py`) was never used and is refused since 2026-11-25: it wanted the key in the environment of the whole evaluation, and a run may have to be completed on wandb first |
| `scripts/slurm/eval_selfplay_cpp.sh` (added) | the self-play benchmark by `spc_eval` (`src/eval/README.md`) with one MPI rank per GPU, in place of the reference's Python job `scripts/slurm/eval_selfplay.sh` (with `scripts/parallel_eval.py` and `scripts/eval/tidy_selfplay_eval.py`, removed here on 2026-11-23 after the C++ job matched it on two full runs; git history, commit a898fc9): that job's settings (`RUN_DIR`, `GPUS_PER_NODE`, `WORKERS_PER_GPU`, `BENCHMARK`, `MAP_DIR`, `TOTAL_SCENARIOS`, `SCENARIO_LENGTH`, `EVAL_OUTPUT_DIR_NAME`, `RENDER_FILTER` all_infractions, `CAPTURE_OBSERVATIONS` true), plus `WORKERS_PER_BATCH`, `SPC_EVAL` and `MAX_RENDERED_FAILURES` (pages per shard; empty: `spc_eval`'s 20, `null`: every one); builds `spc_eval` in the checkout's repository when `SPC_EVAL` is not set, through `build_spc_program.sh` (its lock: the longest6 jobs of the run build in the same folder at once); retries an MPI start-up that timed out. No `WANDB_REPORT` (refused: `2_eval_selfplay.sh` reports at the end of the job); `2_eval_selfplay.sh` refuses `SELFPLAY_IMPLEMENTATION=python` with that history | the self-play evaluation without Python, twice as fast (user, 2026-11-23); the results land where the wandb report reads them |
| `cosim/` (added: `carla_agent.py`, `nuplan_planner.py`, `server_link.py`, `nuplan_config/`, `longest6_no_scenarios.xml`, `drop_route_scenarios.py`, `README.md`); `tests/cosim/` (added); the reference's `opengigaflow/ocean/cosim/carla/` (both leaderboard agents, `lb1/lb1_protocol.py`, the starters `run_evaluator.py`, `lb1/run_evaluator.py`, `lb1/run_leaderboard.sh`, the READMEs, `routes/`), `opengigaflow/ocean/cosim/nuplan/` (`planner.py`, `config/`, `run_nuplan_planner.sh`, `README.md`) and `opengigaflow/ocean/cosim/nuplan_bridge.py`, with their tests (`tests/unit_tests/test_lb1_protocol.py`, `test_nuplan_bridge_goals.py`, `test_nuplan_partner_filter.py`, `test_nuplan_planner_log_state.py`) | what CARLA's leaderboards and nuplan-devkit load moved out of the package into `cosim/` (2026-11-24), the rest of the co-simulation being this repository's C++ (`spc_cosim_server`, `spc_nuplan_server`, `spc_cosim_pages`; `src/cosim/README.md`): **`carla_agent.py`**, one agent for both leaderboards (`COSIM_LEADERBOARD=1` or `2`; the two agents, which since 2026-11-23/24 started `spc_cosim_server` per route through a link and imported nothing of opengigaflow, merged: `tests/cosim/test_carla_agent.py` drives it through a stand-in CARLA world as each leaderboard does and requires the messages, controls and world changes of the two agents it replaced, `tests/golden/cosim/carla_agent_messages.json` from `tools/export_carla_agent_goldens.py`); **`nuplan_planner.py`**, the thin planner (same class and settings; Hydra target `nuplan_planner.OpenGigaFlowPlanner`, configs in `nuplan_config/`, found through a `file://` search path) with the messages it sends `spc_nuplan_server` and the map half of `nuplan_bridge.py` (the reference's map queries, unchanged); **`server_link.py`**, the link that starts the C++ server per route or scenario, with `lb1_protocol.py`'s framing. The starters are gone: the job scripts call the leaderboards' own evaluators (`eval_longest6_v{1,2}.sh` with `--agent cosim/carla_agent.py`), and `run_nuplan_planner.sh`'s steps are `eval_nuplan.sh`'s. The tests of the moved files moved to `tests/cosim/` (`test_server_link.py`, `test_nuplan_planner.py`); `opengigaflow/ocean/cosim/` kept `arch.py` and `mp4.py` until the package went (last row) | user, 2026-11-24: "I do not want to have an opengigaflow folder long term. Can you move the files into eval/cosim?", and the starters: "why do we need a custom starter? The carla leaderboard comes with a starter file." |
| `scripts/slurm/eval_longest6_v{1,2}.sh`; `scripts/slurm/build_spc_program.sh` (added) | the agents' policy server is `spc_cosim_server`: their `--agent-config` is the run's `final_model.safetensors` (no `.pt` file), `COSIM_SERVER_BINARY` is `SPC_COSIM_SERVER` (default: built in the repository by `build_spc_program.sh`, which builds one program under a lock, since a run's evaluations start at once in one checkout; it configures through the repository's `tools/configure_release.sh`, afresh when `CMakePresets.json` changed or the last configure failed, into `build/configure_release.log`, whose end a failed configure shows), the settings are checked and recorded by `spc_cosim_server --print-settings`, the replay pages are `spc_cosim_pages`'s (`SPC_COSIM_PAGES`, built like the server; `render_carla_obs_html.py`'s port), and no simulator binding is built (`REPORT=1`'s `analyze_carla_cosim.py` needs only `scripts/eval/mp4.py` and `data_utils` since 2026-11-25); `POLICY_SERVER` other than `cpp` is refused (`python` chose the reference's server up to 2026-11-24); `run_info.txt` records `policy_server cpp`, and `COMPLETE_RUN` refuses a run the Python server drove | the CARLA evaluations' policy and pages in C++ (user, 2026-11-23: "start with longest6 v1 and v2"; 2026-11-24: the reference's Python code removed) |
| `scripts/kesai/7_eval_alpasim.sh` (replaced); `scripts/slurm/eval_alpasim.sh`, `scripts/eval/alpasim_fuse_tools_ready.py`, `scripts/eval/alpasim_port_window.py`, `cosim/alpasim_eval_405.txt`, `cosim/alpasim_eval_441.txt` (added) | the reference's script ran alpasim-training's host with its teacher (`alpagym_host.evaluate --model_kind teacher`), the driver in Python importing this package. Now the site script sets the cluster's paths and the generic job starts AlpaSim's own wizard (the reference's settings: topologies `8gpu_64rollouts`/`2gpu`/`1gpu`, force-GT 1.7 s, 0.1 s steps, the driver external, the evaluation's three 640 x 360 cameras; without the renderer none: "AlpaSim without its renderer" under "On the cluster") and `spc_alpasim` (src/cosim/README.md), which serves the egodriver service (the teacher's port: rig conversion, actor slots, VRU pad, partner split, the goals of the protocol's teacher, steering and acceleration read back from the shadow env), submits the scenes in the runtime's order in batches, writes `evaluation.yaml` and has AlpaSim's own `eval.aggregation.main` score them; results.txt as the reference job wrote it. The wizard's ports (`wizard.baseport`) are the first window of 100 from the job's own (6000 + (job id % 40) x 100; the 8-GPU topology takes 86 ports from its base, the 1-GPU one 13) on which every port binds on all interfaces (`alpasim_port_window.py`, since 2026-12-04): the wizard's own test, a connect to localhost, calls a port free that the node's Ceph daemons hold on its storage address (6800 to 6831 on `rtx-01`), and job 13016 ended when its host process exporter could not bind 6803; the fork's commit b52dbf2 tested with a bind, its branch `damiano/e2e-corridor-fix` does not. `alpasim_eval_405.txt` is alpasim-training's `scene_splits/eval_405.txt` of commit `3b8a0b0` (byte-identical): protocol 405, the job's default. Since its commit `2469b83` of 2026-11-27 alpasim-training holds out `eval_441.txt` (`alpasim_eval_441.txt` here, byte-identical: the AlpaSim challenge's validation split `nurec_curated_val`, these 405 scenes and 36 more) and drives with another teacher; `PROTOCOL=441` runs that evaluation (since 2026-12-04: "AlpaSim's two protocols" under "On the cluster", and `src/cosim/README.md`, "Two teachers"). Not ported: `RENDER_VIDEO=1` (the teacher's BEV stream), the docker path of the reference's other cluster; the replay pages: next row | the user's decision of 2026-11-24 ("rewrite the cosim code in this repo ... no need to use the Alpasim training stuff"); no writes outside the project (On the cluster) |
| `scripts/eval/render_alpasim_obs_html.py` (removed); `scripts/eval/alpasim_page_data.py` (added); `tests/unit_tests/test_tidy_alpasim_run.py` | AlpaSim's replay pages removed from Python (2026-11-24): `spc_cosim_pages --alpasim` renders them (`src/cosim/alpasim_pages.hpp`), byte for byte the reference's script on a synthetic tidied run rendered three times in a row (`tests/golden/alpasim/pages_*`, `tests/cosim/test_alpasim_pages.cpp`; exported by `tools/export_alpasim_page_goldens.py`, removed 2026-11-25, see git history), from `obs_html/page_data.json`, which `alpasim_page_data.py` writes first with the script's own pandas functions (`scene_series`, `scoring_timeline` up to its offset, which the C++ side applies with the replay's frame count). The tidy test keeps its four tidy tests; its two gallery tests became a test of the data step | the AlpaSim job needs neither the reference's environment nor the simulator binding any more |
| `opengigaflow/ocean/cosim/carla/shadow_ego.py`, `carla/controller.py`, `carla_bridge.py`, `carla/lb1/policy_server.py`, `carla/lb1/ground_truth.py`, `scripts/eval/render_carla_obs_html.py`; the reference's tests of them (`tests/unit_tests/test_shadow_ego_*.py`, `test_carla_light_stop_lines.py`, `test_carla_offset_calibration.py`, `test_carla_pedal_map.py`, `test_lb1_ground_truth.py`) | removed (2026-11-24). Those that only used them in part are adapted: `analyze_carla_cosim.py` holds `render_carla_obs_html.py`'s page names itself (`tests/spc/test_analyze_carla_cosim.py`), `test_render_infraction_steps.py` kept its nuPlan and `viz.py` tests (the nuPlan ones went with the nuPlan pages, see below; the rest with the package, last row), `test_tidy_carla_run.py` writes the gallery as `spc_cosim_pages` names it and keeps its tidy tests, `test_light_timing.py` keeps `YellowCountdown`'s; `carla/run_evaluator.py`, `carla/lb1/run_evaluator.py` and `carla/lb1/run_leaderboard.sh` started the agents on `final_model.safetensors` with `spc_cosim_server` (`COSIM_SERVER_BINARY`, default the repository's release build), until all of `carla/` went to `cosim/` (the row of `cosim/` above) | `spc_cosim_server` and `spc_cosim_pages` replace them (user, 2026-11-24: "remove the original carla cosim eval code"): the goldens of `tests/golden/cosim` are the reference's own server and renderer bit for bit, and four full longest6 runs agreed with the reference's (`src/cosim/README.md`). Until 2026-11-25 `tools/reference_cosim.py` put the reference's files back for `tools/export_cosim_goldens.py` and `tools/replay_cosim_messages.py --python`; all three went with the package (last row) |
| `opengigaflow/ocean/cosim/nuplan_bicycle.py`, `goals.py`, `light_timing.py`, `obs_replay.py`; the reference's tests of them and of the planner's numeric half (`test_nuplan_bicycle_command.py`, `test_nuplan_bridge_light_matching.py`, `test_nuplan_partner_slots.py`, `test_nuplan_bridge_partner_sizes.py`, `test_route_goal_window_sliding.py`, `test_light_timing.py`, `test_obs_replay_capture.py`, `test_nuplan_planner_startup_jerk_cap.py`, `test_nuplan_planner_stopped_time.py`) | removed (2026-11-24): ported to `src/cosim/` (`nuplan_bicycle`, `nuplan_bridge`, `cosim_goals`, `cosim_obs_replay`, `nuplan_planner`) with C++ tests (`tests/cosim/test_nuplan_*.cpp`, `test_cosim_goals.cpp`, the reference's cases ported); `tests/unit_tests/test_replay_ghost.py` lost its case of `logged_ego_boxes`. `tools/export_nuplan_goldens.py` (the reference's planner in a nuPlan run, `tests/golden/nuplan/`) went with the package (last row) | the nuPlan port, as the CARLA one |
| `scripts/slurm/eval_nuplan.sh`, `scripts/kesai/3_eval_nuplan_reactive.sh`; `cosim/nuplan_worker.py`, `cosim/nuplan_config/worker/forked_pool.yaml`, `cosim/nuplan_val14_split_logs.txt` (added) | the nuPlan job reads nothing from the shared file system while it simulates (2026-12-04). **Copies on the node** (`STAGE_DIR`; the kesai script: `/dev/shm`, the job's memory; `/tmp` there is the node's 1 TB local SSD, 15 s slower to fill and no memory; empty: everything where it is): the job copies into a new folder there, and removes it at its end, the split's scenario databases (the logs that `cosim/nuplan_<SPLIT>_logs.txt` names after its first line `scenarios <count>`: for `val14_split` 328 of the val split's 1,381, 87 GB; a part of a split, `LIMIT_TOTAL_SCENARIOS` or `SCENARIO_TOKENS`, and a split without a list read their databases where they are), the maps, the city bins (an origin that a server registers for a copied bin goes back next to the bin), the model with its settings, and `spc_nuplan_server` with the libraries `ldd` finds outside the system's folders, behind a launcher of the server's name that puts the copies first on the loader's path. The results folder stays in the run's `eval/`. After a whole split the job counts the rows of `scenarios.csv` against the list's count, so a log missing from a list fails the job. **Workers** (`WORKER`): `forked_pool` by default, `nuplan_worker.ForkedWorkerPool`, nuPlan's `WorkerPool` built from Hydra like the planner: every `map()` (the scenario filter, then the simulations) forks its workers from nuPlan's own process, after loading every layer of the scenarios' maps once, hands the tasks out as workers become free and returns the results in the tasks' order; each task's arguments go through pickle once in the worker (nuPlan's `Simulation` gains a step of history when pickled, `docs/evaluation.md` section 8.3: only then are the scores Ray's); a task that raises ends the evaluation with the worker's traceback and a worker that dies with its scenario. `ray_distributed` (nuPlan's default, the reference's) and `sequential` remain. Tests: `tests/spc/test_nuplan_job.py` (the job in a stand-in checkout), `tests/cosim/test_nuplan_worker.py` | with Ray's 384 workers and everything on CephFS the node spent 74 % of its CPU time in the kernel and 7 % in user code (`docs/evaluation.md` section 8.1): nuPlan opens a scenario's database for every query (1,526 a scenario), each Ray worker imports nuPlan and loads maps by itself, and every scenario starts a server that loads 600 MB of libraries. Val14 reactive on `rtx-01`: 13 min 17 s before (job 12709), 2 min 3 s through the site script beside another user's job (job 13007; 1 min 54 s on a whole node, job 12991), `scenarios.csv` and `overview.csv` byte for byte the same |
| `scripts/eval/render_obs_html.py`; `scripts/eval/nuplan_page_data.py` (added); `scripts/eval/tidy_nuplan_run.py`, the planner's config (a comment; now `cosim/nuplan_config/planner/opengigaflow_planner.yaml`), `tests/unit_tests/test_render_infraction_steps.py` | `render_obs_html.py` (nuPlan's replay pages) removed (2026-11-24): `spc_cosim_pages --nuplan` renders the pages (`src/cosim/nuplan_pages.hpp`), byte for byte the script's on a synthetic group folder (`tests/golden/nuplan/pages_*`, `tests/cosim/test_nuplan_pages.cpp`), from `obs_html/page_data.json`, which `nuplan_page_data.py` writes first: the script's own functions that read nuPlan's parquet files with pandas (`scenario_rows`, which reads the aggregator's table with `float_precision="round_trip"`: the default parser of pandas 3.0.3 read `0.9500000000000001` as `0.95`, the one of pandas 3.1.0 exactly, `violation_steps`, `comfort_failures` with numbers instead of panel text), and its selection helpers, which `tidy_nuplan_run.py` imports from there now (`tests/spc/test_nuplan_page_data.py`: the golden folder's `page_data.json` again byte for byte, and the reference's tests of those functions). `test_render_infraction_steps.py` kept its `viz.py` tests until the package went (last row) | the nuPlan job needs no simulator binding any more (user, 2026-11-24: "remove as much of the opengigaflow cosim-code as possible"); C++ has no parquet reader here, so the reading stays pandas |

| `scripts/eval/analyze_nuplan_cosim.py`, `scripts/eval/analyze_carla_cosim.py`, `scripts/eval/mp4.py` (added: the reference's `opengigaflow/ocean/cosim/mp4.py`, moved) | the video writer from `scripts/eval/mp4.py`; `analyze_carla_cosim.py` finds a town map of another machine's log in the repository's `maps/carla` | the package is gone (last row) |
| `tests/unit_tests/replay_fixtures.py`, `test_tidy_alpasim_run.py`, `test_tidy_carla_run.py` | the replay files of a run are placeholder bytes (the tidy scripts move them unread); `replay_fixtures.py` keeps `relative_tree` only | they were written with the package's `viz.py` |
| **`opengigaflow/`, the whole package** (the Python trainer, environment, policy, simulator binding, `viz.py`, `eval_wandb_report.py`, `arch.py`, the config files), `setup.py`, `setup.cfg`, `pyproject.toml`, `MANIFEST.in`, `scripts/ensure_pt_checkpoint.sh`, `scripts/slurm/build_ext_if_changed.sh`, the reference's tests of the package (`tests/unit_tests/` but the tidy tests, `tests/smoke_tests/`, `tests/eval/`), this repository's tests against it (`tests/spc/test_trainer_run_dirs.py`, `test_trainer_designs.py`, `test_eval_only_copy.py`, `test_ensure_pt_checkpoint.py`, `test_reference_cosim.py`, two cases of `test_wandb_report.py`); outside this folder the golden exporters that ran the reference's Python (`tools/export_{sim,policy,eval,cosim,nuplan,nuplan_page,alpasim,alpasim_page}_goldens.py`), `tools/reference_cosim.py`, `tools/measure_reference_env_throughput.py`, `tools/wandb_report_oracle.sh` (removed 2026-11-25; git history keeps them) | moved: the maps to `maps/`, the benchmark file to `src/eval/benchmark.yaml`, the viewer's templates to `src/eval/viz_*.html`, `mp4.py` to `scripts/eval/`; removed: the rest. No job used the package any more: every evaluation runs the policy in C++ from the run's `final_model.safetensors` (no `.pt` file), and the wandb reports are `spc_wandb report`'s. The generic jobs refuse `WANDB_REPORT=1`. The committed goldens stay as fixed test data | user, 2026-11-25: "Seperate the files that we still need and those we do not. Move all the files that we still need into our folders ... Then remove the remaining files", "This is a new repo now independent of the opengigaflow one" |
| `REFERENCE_COMMIT` (the inventory) and outside this folder `tools/check_eval_drift.sh` (CTest `eval_drift_check`); `docs/evaluation.md`, `scripts/eval/compare_nuplan_evals.py`, `scripts/eval/nuplan_comfort_breakdown.py`; the job scripts' `VENV` and `SPC_REFERENCE_ROOT` | removed (2026-11-25, after the package): nothing here is compared with the reference, no job reads the reference checkout, and the tests run in the toolchain's Python environment (`tools/setup_toolchain.sh python`) instead of the reference's `.venv`. The three files were the reference's: its manual of `opengigaflow eval` and two analysis scripts no job ran | user, 2026-11-25: "Our repo should be standalone", "we don't need reference files or checks comparing to the original anymore" |

**How a run of this trainer reaches the policy.** Every evaluation runs the policy in this repository's C++
(`spc_eval`, `spc_cosim_server`, `spc_nuplan_server`, `spc_alpasim`) straight from the run's
`final_model.safetensors` and `config_full.yaml` (else `config.yaml`; `config_load_run_settings`, which reads the
keys an older file lacks as the reference's design, so runs from before the defaults changed on 2026-12-01 evaluate
as trained); up to 2026-11-25 the Python side here loaded runs too (`arch.apply_trainer_extensions`, a `.pt` copy of
the model; git history).

## Checked

- The self-play benchmark `selfplay_fast` of one model gave byte-identical `episode_metrics.csv` and
  `evaluation_summary.json` from this copy and from the reference checkout (2026-11-21, run 1's model of epoch 4,950;
  with the Python job that was removed on 2026-11-23).
- **nuPlan Val14 of the reference's own run 85 (seed 1000), evaluated on the cluster with this folder's launchers
  from a copy of its checkpoint (`experiments/reference_runs/k_scaled_0085_1000` in the project folder): `overview.csv` is
  byte for byte the one of the reference's evaluation of 2026-11-19, and all 1,118 rows of `scenarios.csv` are
  equal, for the reactive challenge (CLS 0.9176055657612284) and the non-reactive one (0.8762581996476405).**
- **AlpaSim: the reference's run 86, evaluated by `spc_alpasim` (job 10994, 2026-11-25), gives the official score of
  the reference's own evaluation (job 6823, alpasim-training's Python teacher): 0.7901 on the same 400 scenes;** every
  discrete metric (collisions, off-road, wrong lane) is equal in every scene, the continuous ones differ in the
  last digits (the reference ran the network on the GPU, ours on the CPU; two runs of ours are identical).
- **AlpaSim b04a6ad, the fork's branch `damiano/e2e-corridor-fix` (2026-12-04):** `k_0117_3000` with job 12713's
  programs, job 13030 (all 400 scenes, 34 min on an 8-GPU node) and job 13026 (its 144 scenes that came 4 m from
  the recorded path, 1-GPU topology), ran through the whole job: every per-step value of every metric but the
  corridor's is job 12713's (b52dbf2) bit for bit, and the two topologies give the same values, the corridor's
  included. The score is 0.8138 against 0.7338 from the corridor verdict alone (`docs/evaluation.md` section 8.3). Nothing new
  after them in the AlpaSim checkout, the scenes, their bins, the images, the fuse tools or the real home's caches
  (`find -newermt` of job 13016's start).
- **AlpaSim protocol 441 against the evaluation it ports (2026-12-04):** that evaluation ran alpasim-training
  `2469b83`'s Python teacher on a GPU, on AlpaSim 3f66939 (the simulation code of our b04a6ad; only the corridor
  scorer differs, and its runs were re-scored with b04a6ad's), and kept every rollout's log. Its bins are the ones
  in `experiments/alpasim_eval441/` (copies, hashes checked), its scene list is `cosim/alpasim_eval_441.txt`. Job
  13100 ran ten of the scenes with the released seed 2000 weights on one GPU (`KEEP_ROLLOUT_LOGS=all`): the four
  whose logged rollouts are the route goldens, four of the 36 that protocol 405 never ran, two that fail the
  conversion's logged-replay check. Every scored infraction flag (at-fault collision, off-road, corridor exit) and
  every collision and wrong-lane flag is that evaluation's in all ten, the score is 82.21 against 82.22, the
  distance driven differs by 0.02 mm in the median and 14 cm at most. Drive by drive against its logs
  (`tools/alpasim_asl_trace.py` on both): AlpaSim sent the same routes (the first waypoint 42 m ahead) at the same
  times, and over the 20 s the egos stay within 0.05 mm, 0.6 mm, 4.6 cm and 13.8 cm of that evaluation's (commands
  within 7e-7 rad and 3e-5 m/s^2 in the first; the third is the rollout in which a braking ego's acceleration
  differs between its GPU and any CPU, `src/cosim/README.md`; in the fourth the two rollouts part by more than 5 cm
  from drive 111 of 182 on).
- **AlpaSim's `results.txt` holds two aggregations (seen on job 13100, 2026-12-04):** the official score and the two
  distances between incidents are of each rollout's scored part, which ends at the first step 4 m from the logged
  path (AlpaSim's `aggregation_modifiers.max_dist_to_gt_trajectory`; per rollout in `details/results-summary.json`).
  The metric means below them are AlpaSim's values over whole rollouts (per scene in `details/evaluation.yaml`).
  In job 13100's ten scenes, four rollouts are scored on less than they drove; the whole rollouts count 2 corridor
  exits and 1 rollout with a collision, the scored parts 1 and 0. Set an evaluation against another one in one of
  the two only: the released weights' evaluation reports the scored parts.
- `tests/cosim/` (the files of `cosim/`): the CARLA agent against the two agents it replaced on a stand-in CARLA world,
  its imports (nothing of opengigaflow, Python 3.7's grammar, compiled by carla_garage's Python where it is
  installed), the server link's framing, command line, environment and recording, the golden route of
  `tests/golden/cosim` through the link into the real `spc_cosim_server` (CTest names it), whose pedals are the
  reference server's within 1e-7, and the nuPlan planner's messages, server lifecycle, map queries and pickled state; `test_site_scripts.py`: the site scripts refuse every
  place outside the project folder they are given (also through a link), take the real home from the user
  database, copy the city bins, `7_` does not run, and the two submit scripts call `sbatch` from this folder with
  the right dependencies (against a stand-in for `sbatch`). On the cluster these tests run against the real project
  folder.

## CARLA Town13 validation

Leaderboard 2.0's validation routes (user, 2026-12-09; `routes_validation.xml` of CaRL's `original_leaderboard`, the
same file as in its `custom_leaderboard` and in carla_garage): 20 routes on Town13 of 11.0 to 13.5 km with 58 to 125
scenarios each, 1,786 in all; routes 10 to 19 drive the waypoints of routes 0 to 9 with other scenarios. Not in the
reference. It is the longest6 v2 job with `BENCHMARK=town13_val`: the same evaluator, agent, policy server, result
table and replay pages, and the headline number is the mean driving score over the route runs
(`final_eval/town13_val_DS`).

- **Run it:** `RUN_DIR=<absolute run directory> bash scripts/kesai/submit_eval.sh 8_eval_town13_val.sh` asks for a
  whole 8-GPU node of `dev` for a day at most and runs 20 routes x 3 seeds = 60 route runs, each on a worker and a
  CARLA server of its own from the start (`WORKERS` 64), because one route is as long as all of longest6. It is not
  among a run's evaluations (`default_evaluations.sh`): name it in `EVALUATIONS` to have it there. A try-out on part
  of a node, from this folder of a cluster checkout (a job submitted by hand reports nothing to wandb):
  `RUN_DIR=<run> SEEDS=0 ROUTE_SUBSET="3 7" WORKERS=2 sbatch -w rtx-01 -p dev --ntasks=1 --cpus-per-task=32 --mem=96G
  --gres=gpu:1 --time=8:00:00 --output=experiments/logs/%x_%j.out --error=experiments/logs/%x_%j.err
  --wrap="bash scripts/kesai/8_eval_town13_val.sh"`. Without `ROUTE_SUBSET` and with `WORKERS=20 --cpus-per-task=64
  --mem=220G` that is one seed of the whole benchmark.
- **The map** is `experiments/carla_large_maps/opendrive__Town13.bin` of the checkout's root (858 MB, so not in git;
  `maps/README.md`, "Town13", has how it was made and its md5). The job stops before it starts a CARLA server when
  the file is missing; `COSIM_TOWN_BIN_DIR` names another folder. What Town13 needed in the policy server (an offset
  with a height, lane searches on a grid, no neighbour cache) is in `src/cosim/README.md`, "Town13".
- **What a route run costs** (jobs 14723, 14730 and 14731 on `rtx-01`, 2026-12-09): the world and the agent are up
  within a minute; the pace is about real time (0.97 and 1.09 with two route runs on the node); 9 GB of memory (CARLA
  3.9 to 6.1 GB, the policy server 1.85 GB, the evaluator 1.4 to 1.6 GB), so 60 route runs take about 550 GB of a
  node's 1 TB; 2.2 cores (CARLA 1.1, the evaluator 0.6, the server 0.2 to 0.5); no GPU memory (CARLA runs with
  `-nullrhi`, the policy on the CPU).
- **Parking starts.** Routes 0, 1, 2, 9, 10, 11, 12 and 19 start with the scenario ParkingExit: the ego stands in
  the parking lane beside the route's first waypoint, 9 m behind and 9 m in front of a parked car, while traffic passes
  in the route's lane. The policy does not get out. On the map as it is, the parking lane is a hole in the road (road
  edges on both sides, the ego's side on one of them): route 0 crept 4 m in 240 s, DS 0.06 (job 14723). With both
  edges turned into road lines between the two parked cars (a patch of the map, tried and not kept: job 14730,
  `docs/history/town13_val.md`) the ego turns its nose 11 to 14 degrees towards the lane within 3 m and then waits
  beside the passing traffic until the scenario gives up after 240 s; three of four such routes then ran into the
  leaderboard's route timeout (DS 0.06 to 0.09), the fourth went on to DS 1.55. `DROP_SCENARIOS=ParkingExit` drives
  the routes without that scenario (`cosim/drop_route_scenarios.py`): the ego then starts on the route's first
  waypoint, in its lane, and the results folder is `carla_town13_val_..._noParkingExit_...`. The default is the
  routes file as it is; which of the two is this repository's Town13 number is the user's call.
- **What the policy does not see:** the agent sends vehicles and pedestrians (`cosim/carla_agent.py`,
  `_nearby_actors`). Leaderboard 2.0 also puts static actors on and beside the lane: parked cars along the route
  (`static.prop.mesh`, on Town12 and Town13 only; they stand in parking lanes, outside the policy's road edges), the
  cones and warning signs of ConstructionObstacle (74 scenarios in the 20 routes) and InvadingTurn, the warning sign
  of Accident and ParkedObstacle (their cars are vehicles and are sent). CaRL's own observation draws every static
  actor.
- **Limits a long route can reach:** the policy server ends a route after 100,000 ticks (5,000 s of game time; the
  leaderboard's own timeout grows with the progress and can be later: `src/cosim/README.md`, "Town13"), and a replay
  page holds a route's first 20,000 ticks (`COSIM_OBS_HTML_MAX_STEPS`). In job 14731 the longest route runs passed
  29,000 ticks: far from the server's cap, and beyond what their replay pages show.

## Build and test

```
export PYTHONDONTWRITEBYTECODE=1                    # no __pycache__ folders next to the sources
EVAL_PYTHON=../toolchain/python/bin/python          # tools/setup_toolchain.sh python (tools/python_requirements.txt)
cd eval && $EVAL_PYTHON -B -m pytest tests -q -p no:cacheprovider     # 2 need the nuPlan environment and are skipped
```
`tools/run_eval_tests.sh` does that (CTest `eval_python_tests`; skipped only where the toolchain has no Python
environment). Nothing is built. Always run Python with this folder as the working directory or first on
`PYTHONPATH` (`scripts/check_import_origin.py`).

One self-play evaluation by hand: `spc_eval selfplay_fast load_model_path=<run>/final_model.safetensors`
(`src/eval/README.md`).

## On the cluster

Rules (CLAUDE.md and PLAN.md section 11): everything this project writes stays in the project folder
`/cephfs/home/bjaeger/self_play_cpp`; everything outside is only read. Eval jobs may be submitted for a full
training once it has finished.

- **Results on wandb:** every evaluation job that `submit_run_evals.sh` submits reports its own result as its
  last step (`REPORT_TO_WANDB=1`, `scripts/kesai/eval_then_report.sh`): the evaluation's headline number goes into
  the run's page as `final_eval/...` (`nuplan_reactive_CLS`, `nuplan_nonreactive_CLS`, `longest6_v2_DS`,
  `longest6_v1_DS`, `town13_val_DS`, `selfplay_km_per_infraction`), sent by `spc_wandb report` (no Python). **There is no report
  job and no other wandb job** (user, 2026-11-23): a training uploads itself (`wandb=true`), an evaluation reports
  itself. Before it reports, the step makes sure the run is complete and ended on wandb (`spc_wandb upload`,
  `src/wandb/README.md`; the program of the checkout the run was trained in is found by itself, `SPC_WANDB_BINARY`
  names another, and without a program nothing is reported), so a training that ran without `wandb=true` gets
  there too. A job whose report fails ends as failed although its result is in
  `$RUN_DIR/eval`; to report what is left of a run, run
  `RUN_DIR=<absolute run directory> bash scripts/kesai/report_run_evals.sh` at the end of, or as a step inside
  (`srun --jobid=<job> --overlap ...`), a job of this project that runs anyway. A job submitted by hand does not
  report unless `REPORT_TO_WANDB=1` is set: try-outs leave the run's page alone. By default the run is looked for
  in this project's place (server, team and project as in `tools/wandb_env.sh`); `WANDB_BASE_URL`, `WANDB_ENTITY`
  and `WANDB_PROJECT` name another.
- **A new full run evaluates itself** (user, 2026-12-06: "in the future can you start evals alls on the same job as
  the train sequentially then they dont need to requeue"): `EVALUATE=1 sbatch ... --mem=0 --time=<the training's + 3
  h> tools/cluster_train.sbatch train.data_dir=experiments/<name> ...` (the script's head has the whole command). Once
  the trainer has left its mark of a finished run (`training_finished.txt` in the run directory; a run stopped early
  exits 0 as well and has none), the job runs `scripts/kesai/run_evals_in_job.sh`: the list of
  `scripts/kesai/default_evaluations.sh` (nuPlan reactive and non-reactive, self-play, longest6 v2, AlpaSim; about 80
  minutes on an 8-GPU node), one after the other from this folder in the training job's allocation, each reporting to
  wandb at its end, each logging to `experiments/logs/<site script>_<job id>.out` and `.err`. It sets what a job of
  their own would show them: `PD` this folder, one task with every CPU of the node (`SLURM_NTASKS` and
  `SLURM_CPUS_PER_TASK` are the defaults of every `srun` that names none). `--mem=0` because the evaluations ask for a
  node's whole memory (AlpaSim alone 400 GB). A failed evaluation does not stop the next; the job then ends with exit
  code 1. `EVALUATIONS` replaces the list here too. Tests: `tests/spc/test_site_scripts.py` and
  `tests/toolchain/test_cluster_train_evaluations.sh` of the repository.
- **Submit with `scripts/kesai/submit_eval.sh`** from a cluster checkout:
  `RUN_DIR=<absolute run directory> bash scripts/kesai/submit_eval.sh <script> -w <node> [-p low]`. It calls
  `sbatch` in this folder (the scripts' `PD`), which the jobs' log paths are relative to. **All evaluations of a
  run that has ended:** `RUN_DIR=<run> [AFTER_JOB=<training job id>] bash scripts/kesai/submit_run_evals.sh` submits
  nuPlan reactive and non-reactive, self-play, longest6 v2 and AlpaSim (since 2026-11-29, user: "when you run eval
  suites include alpasim") at once, each behind the training job when one is named (it then starts only if the training
  ended successfully). longest6 v1 runs only when it is named (user, 2026-11-26: "disable evals for longest6 v1 by
  default"): `EVALUATIONS` replaces the list of site scripts, so give it the five and `5_eval_longest6_v1.sh`, or
  submit that one alone with `submit_eval.sh`. They run side by side: each asks for a whole 8-GPU node of `dev` and
  names none, four fit the partition's 32 GPUs per user, the fifth follows. What they share holds locks or is put in place by renaming (the builds of the programs, the city-bin
  copy, the CARLA map cache of the job home). Results go to `$RUN_DIR/eval/`, job logs to `experiments/logs/`.
  The site scripts ask for a whole 8-GPU node. For a try-out on part of a node give the matching settings
  (`GPUS_PER_NODE=1 BENCHMARK=selfplay_fast`; nuPlan: `THREADS_PER_NODE`, which is 384 otherwise, and
  `LIMIT_TOTAL_SCENARIOS`, with which the databases are read where they are and the copies take 2 GB; CARLA:
  `WORKERS`, `SEEDS`, `ROUTE_SUBSET`) and the resources on the command line:
  `2_` takes them as sbatch options (`--gres=gpu:1 --cpus-per-task=64 --mem=64G`). `3_` to `6_` carry
  `#SBATCH --exclusive`, which this Slurm (25.11) lets no option take back (`--oversubscribe` is refused) and which
  takes every CPU and GPU of the node: start those as a plain script inside a job of the wanted size, from this
  folder, `sbatch <options> --output=experiments/logs/%x_%j.out --error=experiments/logs/%x_%j.err
  --wrap="bash scripts/kesai/<script>"` (`--wrap` does not read the script's `#SBATCH` lines, and the wrapped line
  itself runs under `/bin/sh`, which is dash here: no `source`, no `[[`, so call `bash` in it). Never start two
  CARLA evaluations on one node at the same time without giving the second one its own `PORT_BASE` (22000): each
  looks for a free port range before its servers listen, so both take 12000, and the servers that come second
  die with "bind: Address already in use" (seen in the first try-outs; the whole-node jobs cannot meet).
- **What the jobs use and do not change** (`EXTERNAL_HOME`, the user's home): the conda environments `carl_nuplan`,
  `carl` (also the CARLA jobs' helper steps and HTML report), `garage`, the checkouts `nuplan-devkit`,
  `CaRL`, `carla_garage_1`, `CARLA_0.9.10`, `CARLA_0.9.15`, `alpasim` (AlpaSim's checkout and its `.venv`), the fuse
  tools in `.cache/alpasim-fuse-tools`, and the data under `/cephfs/data` (nuPlan, NuRec: the AlpaSim scenes, their
  bins and images). `alpasim-training` is no longer used (it made the bins once; its held-out scene lists are
  `cosim/alpasim_eval_405.txt` and `cosim/alpasim_eval_441.txt` here).
- **AlpaSim's two protocols** (`PROTOCOL`, `scripts/slurm/eval_alpasim.sh`). **405** is the default and what every
  evaluation suite runs: the scenes of `cosim/alpasim_eval_405.txt` that passed the conversion checks (400), the
  teacher with goals every 5 s of the logged drive, the bins `/cephfs/data/nurec/bins/eval405_130kmh_ndshoulders`, the
  scenes of `/cephfs/data/nurec/usdz`. Our site script runs it with the corrected steering (`CORRECT_COMMANDS=1`; off by
  default in the generic job and the driver; user, 2026-12-08: "Off by default but on in our evals"): result folder
  `alpasim_corrected_<date>_<job>`, the one a run's wandb number is read from. Runs evaluated before 2026-12-08 have the
  number without it there (`alpasim_<date>_<job>`), 0.016 and 0.019 lower in the two runs that have both. **441** (2026-12-04) is the evaluation the released opengigaflow v1.0.0 weights were evaluated with,
  for comparing with those numbers: every scene of `cosim/alpasim_eval_441.txt` whatever its conversion checks (12
  fail the logged-replay check), the route teacher (`GOAL_MODE=alpasim_route`: goals from AlpaSim's route, which the
  wizard then sends from 40 m ahead; the handover continues the ego's motion), bins built with stop marks; result
  folder `alpasim_p441_<date>_<job>`, never reported to wandb (the site script refuses `REPORT_TO_WANDB=1` for it).
  Its scenes are a copy in the project folder, `experiments/alpasim_eval441/` (`SOURCE.txt` there): `bins/`, the 441
  bins and manifest rows of
  `/cephfs/home/ddacol/repro65/alpasim-training/data/challenge/bins_2202_130kmh_ndshoulders_stopmark` (in which 175
  of the 405 scenes' bins differ from protocol 405's), and `usdz/`, links to the scenes in
  `/cephfs/data/nurec/sample_set` (`/cephfs/data/nurec/usdz` holds real files of the 405 only). The generic job
  refuses scenes given as links, which dangle inside a container that sees only the scenes' folder; the site script
  sets `USDZ_LINKS=mounted` for this protocol because every enroot container on kesai mounts `/cephfs`
  (`/etc/enroot/mounts.d/20-cluster.fstab`). The two protocols' scores do not compare with each other. Submit:
  `PROTOCOL=441 RUN_DIR=<run> bash scripts/kesai/submit_eval.sh 7_eval_alpasim.sh -w <node> --gres gpu:1 --mem 100G
  --cpus-per-task 48`; one GPU runs the 441 scenes about as fast as two (a 2-GPU job held 30 GB of its 200 GB
  itself, the rest was page cache).
- **AlpaSim without its renderer** (`RENDERER`, `scripts/slurm/eval_alpasim.sh`). Commit 8088a43 (2026-12-04) made
  0 the default, to make the evaluation faster (the user, 2026-12-06: "the removing cameras was a change to speed up
  eval"): the teacher never looks at the cameras, so the job skips AlpaSim's NRE renderer
  (`runtime.endpoints.renderer.skip=true`), gives its GPUs to physics and trafficsim and runs 128 scenes at once
  instead of 64. No evaluation of that default ran a scene (jobs 13365, 13465, 13470, 13552 and job 13593's in-job
  step: 0 of 400 each). A skipped renderer offers no camera, and AlpaSim's runtime refuses every rollout whose
  config declares one (`camera_catalog.py`, `merge_local_and_sensorsim_cameras`: "Local camera definitions ... are
  not available in sensorsim"); the job declared the evaluation's three. With no camera declared (`spc_alpasim
  cameras --headless 1`, since 2026-12-06), AlpaSim's headless rollouts, the runtime starts the policy at the
  recording's trajectory start instead of the end of the first camera frame (`unbound_rollout.py`,
  `_build_rollout_timing`), and the rollouts run to their end (32 scenes in about a minute on 2 GPUs, job 13652),
  but AlpaSim b04a6ad cannot score them: its first step logs every actor's pose at the trajectory's start and again
  at the first policy step, the same time when headless (`events/step.py`, `InitialStepEvent` and `StepEvent`), and
  its scorer refuses the repeated timestamp (`eval/accumulator.py`: "timestamps must be strictly increasing"). So
  since 2026-12-06 the default is 1 again, the renderer, the protocol of every AlpaSim score here (result folder
  `alpasim_<date>_<job>`, the one a run's wandb number is read from; job 13654, `k_0117_3000`'s first 12 scenes on
  one GPU, gives job 13030's values bit for bit, 372 of 372); `RENDERER=0` stays as the option for an
  AlpaSim that scores headless rollouts (folder `alpasim_headless_<date>_<job>`). Its scores would compare only with
  each other: the policy's start and step times differ from the rendered protocol's.
- **The job home.** The tools the evaluations start write under `$HOME` (CARLA: `~/carlaCache`, `~/.config/Epic`;
  the CARLA egg: `~/.cache/Python-Eggs`; enroot; torch, triton, matplotlib; the CUDA and OpenGL drivers), and
  Python writes bytecode next to the sources it imports. `cluster_env.sh` therefore gives the job
  `HOME=experiments/home` (with the XDG folders in it) and `PYTHONDONTWRITEBYTECODE=1`. Temporary files need no
  such care: Slurm gives every job a private `/tmp` and `/dev/shm` and removes them with the job. One cache does
  not start empty: `carlaCache` (the map files CARLA 0.9.15's clients get from a server and write in place) is
  copied once from the real home, where the reference's evaluations filled it, so that the workers of a first job
  do not fill it side by side.
- **Writes outside the project folder** (state on 2026-11-21; PLAN.md section 10 has the findings): none, for
  self-play, nuPlan and both CARLA evaluations. Checked with the try-outs and with full evaluations of a copy of
  the reference's run 85 checkpoint: CephFS reports for every folder the newest change time of anything beneath
  it (`getfattr --only-values -n ceph.dir.rctime <folder>`), and after every job those times were the old ones
  for the CARLA installs, `carla_garage_1`, `CaRL`, `nuplan-devkit`, the conda environments, `PufferDrive/.venv`,
  the shared city bins and the real home's own caches. Read them again after changing a launcher. nuPlan: the map
  folder under `/cephfs/data` is read-only for this user, so nuplan-devkit takes no lock files there; the
  city-bin folder is writable and the planner would write an origin file next to a bin whose origin is not
  cached, so `3_` lets it read a copy (`experiments/nuplan_city_bins/`, kept equal to the shared folder at every
  job start). **AlpaSim** (since 2026-11-24; the reference's script ran `alpasim-training`'s host, which ran `uv sync`
  and git in the `alpasim` checkout, could download the fuse tools into the real home and worked inside
  `alpasim-training`): `scripts/slurm/eval_alpasim.sh` runs AlpaSim's wizard with AlpaSim's own interpreter and no
  bytecode, in the run's wizard folder as its working folder (its config check, a Hydra subprocess without
our `hydra.run.dir`, writes `outputs/<date>/<time>` there: job 10787 left one in the AlpaSim checkout before that
fix), points its Hydra output (`hydra.run.dir`) into the run, gives it the scenes' folder as its scene cache (which it
only reads with local scenes), turns
  its Prometheus file discovery off (`wizard.prometheus.file_sd_dir=null`: it would delete other runs' files older
  than 5 h in the checkout's `data/prometheus`), mounts AlpaSim's `src/` and `plugins/` and the scenes read-only in
  every container, refuses fuse tools that the wizard's own test does not call complete
  (`scripts/eval/alpasim_fuse_tools_ready.py`: its manifest and every file's SHA-256; with anything less the wizard
  downloads into the folder and leaves a lock file there) and missing images (it would import them); enroot's data
  and cache folders follow the job home. Left outside: the wizard's runtime folder
  `/tmp/alpasim-enroot-runtime-<job>` on the node, which it removes when the runtime shuts down. Checked after jobs
  10990 and 10994 (2026-11-25, 2 and 400 scenes): nothing new in the AlpaSim checkout, the scenes, their bins, the
  images, the fuse tools or the real home's caches (`find -newermt` of the job's start).
- Run 85's own results (the reference's three seeds, evaluated with older commits of this code) are in
  `/cephfs/home/bjaeger/PufferDrive/experiments/k_scaled_0085_<seed>/eval/`; the repository's `maps/carla` holds
  the map version (`carla_v21`, the same files) those used.
