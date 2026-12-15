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
the reference repository (PufferDrive, published as OpenGigaflow under the Apache License 2.0: `third_party/opengigaflow/`) that the jobs still need: the job scripts, the result
tools, the map helpers `data_utils/` and the co-simulation agents, copied at the reference's commit `c36636c5` and
changed where this trainer's models needed it (user's decision of 2026-11-21: "move the necessary eval code into
our directory", "keeping the envs or docker for the eval part of the code is fine"). The reference's Python package
`opengigaflow` is no longer here (2026-11-25, "What was changed", last row): no evaluation runs PyTorch or the
reference's policy any more. The four evaluations, and CARLA's two Town13 validations, which are this repository's own:

| Evaluation | Site script (`scripts/kesai/`) | Generic job | What runs the policy |
|---|---|---|---|
| Self-play (20,000 scenarios of 9,000 steps on the 8 CARLA towns; 80,000 until 2026-12-04) | `2_eval_selfplay.sh` | `scripts/slurm/eval_selfplay_cpp.sh` | this repository's C++ evaluation `spc_eval` (`src/eval/README.md`: no Python, the reference's scenarios, reports and replay pages), one MPI rank per GPU |
| nuPlan Val14, reactive and non-reactive | `3_eval_nuplan_reactive.sh`, `4_eval_nuplan_nonreactive.sh` | `scripts/slurm/eval_nuplan.sh` | `spc_nuplan_server` (`src/cosim/README.md`), one per scenario, started by `cosim/nuplan_planner.py` inside nuplan-devkit's simulation |
| CARLA longest6, Leaderboard 1.0 and 2.0 | `5_eval_longest6_v1.sh`, `6_eval_longest6_v2.sh` | `scripts/slurm/eval_longest6_v{1,2}.sh` | this repository's C++ policy server `spc_cosim_server` (`src/cosim/README.md`), one per route, started by `cosim/carla_agent.py`, and its replay pages `spc_cosim_pages` |
| CARLA Town13 validation (Leaderboard 2.0's 20 validation routes of about 12 km with scenarios; not in the reference; "CARLA Town13 validation" below) | `8_eval_town13_val.sh` | `scripts/slurm/eval_longest6_v2.sh` with `BENCHMARK=town13_val` | as longest6 v2: `spc_cosim_server`, one per route run, on the Town13 map of `experiments/carla_large_maps/` |
| Town 13 1.0 (the same 20 routes on CARLA 1.0 with Leaderboard 2.1; not in the reference; "Town 13 1.0" below) | `9_eval_town13_1_0.sh` | `scripts/slurm/eval_longest6_v2.sh` with `BENCHMARK=town13_1_0` | as the row above |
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
| `scripts/kesai/eval_then_report.sh`, `report_run_evals.sh` (added) | the first is the last step of every site script: it runs the generic job and then, with `REPORT_TO_WANDB=1`, the second for the folder this job wrote, which the generic job names (`name_result_folder` of `scripts/slurm/job_env.sh`, through `RESULT_FOLDER_FILE`). The second finds the repository's `spc_wandb` (`SPC_WANDB_BINARY`, else the build of the run's checkout, else of this repository; a build from before the report command, 2026-11-23, is passed over; none found: an error, nothing is reported), brings the run up to date on wandb with `spc_wandb upload` (when the run has a `metrics.jsonl`) and reports the named evaluations (none named: all) with `spc_wandb report`, the reference's report script `eval_wandb_report.py` in C++ (same checks, refusals, lock and read-back; no Python, no wandb library; `src/wandb/README.md`, "Evaluation results"): the result folder the call names (which is what the reference's jobs report), or for a call by hand that names none the newest finished result, unless the run has results with different settings ("Results on wandb" under "On the cluster"); a reported result gets `.reported_to_wandb` next to it and is not reported twice. The whole step holds a lock in the run directory; the key is read from `.wandb_key` of the project folder by `spc_wandb` itself and is in no process's environment (unless the caller's environment holds it) | wandb work is never a Slurm job of its own (user, 2026-11-23: a small extra job takes CPUs of a node and keeps whole-node jobs off it). The generic jobs' own report (`WANDB_REPORT=1`, the reference's `eval_wandb_report.py`) was never used and is refused since 2026-11-25: it wanted the key in the environment of the whole evaluation, and a run may have to be completed on wandb first |
| `scripts/slurm/eval_selfplay_cpp.sh` (added) | the self-play benchmark by `spc_eval` (`src/eval/README.md`) with one MPI rank per GPU, in place of the reference's Python job `scripts/slurm/eval_selfplay.sh` (with `scripts/parallel_eval.py` and `scripts/eval/tidy_selfplay_eval.py`, removed here on 2026-11-23 after the C++ job matched it on two full runs; git history, commit a898fc9): that job's settings (`RUN_DIR`, `GPUS_PER_NODE`, `WORKERS_PER_GPU`, `BENCHMARK`, `MAP_DIR`, `TOTAL_SCENARIOS`, `SCENARIO_LENGTH`, `EVAL_OUTPUT_DIR_NAME`, `RENDER_FILTER` all_infractions, `CAPTURE_OBSERVATIONS` true), plus `WORKERS_PER_BATCH`, `SPC_EVAL` and `MAX_RENDERED_FAILURES` (pages per shard; empty: `spc_eval`'s 20, `null`: every one); builds `spc_eval` in the checkout's repository when `SPC_EVAL` is not set, through `build_spc_program.sh` (its lock: the longest6 jobs of the run build in the same folder at once); retries an MPI start-up that timed out. No `WANDB_REPORT` (refused: `2_eval_selfplay.sh` reports at the end of the job); `2_eval_selfplay.sh` refuses `SELFPLAY_IMPLEMENTATION=python` with that history | the self-play evaluation without Python, twice as fast (user, 2026-11-23); the results land where the wandb report reads them |
| `cosim/` (added: `carla_agent.py`, `nuplan_planner.py`, `server_link.py`, `nuplan_config/`, `longest6_no_scenarios.xml`, `README.md`); `tests/cosim/` (added); the reference's `opengigaflow/ocean/cosim/carla/` (both leaderboard agents, `lb1/lb1_protocol.py`, the starters `run_evaluator.py`, `lb1/run_evaluator.py`, `lb1/run_leaderboard.sh`, the READMEs, `routes/`), `opengigaflow/ocean/cosim/nuplan/` (`planner.py`, `config/`, `run_nuplan_planner.sh`, `README.md`) and `opengigaflow/ocean/cosim/nuplan_bridge.py`, with their tests (`tests/unit_tests/test_lb1_protocol.py`, `test_nuplan_bridge_goals.py`, `test_nuplan_partner_filter.py`, `test_nuplan_planner_log_state.py`) | what CARLA's leaderboards and nuplan-devkit load moved out of the package into `cosim/` (2026-11-24), the rest of the co-simulation being this repository's C++ (`spc_cosim_server`, `spc_nuplan_server`, `spc_cosim_pages`; `src/cosim/README.md`): **`carla_agent.py`**, one agent for both leaderboards (`COSIM_LEADERBOARD=1` or `2`; the two agents, which since 2026-11-23/24 started `spc_cosim_server` per route through a link and imported nothing of opengigaflow, merged: `tests/cosim/test_carla_agent.py` drives it through a stand-in CARLA world as each leaderboard does and requires the messages, controls and world changes of the two agents it replaced, `tests/golden/cosim/carla_agent_messages.json` from `tools/export_carla_agent_goldens.py`); **`nuplan_planner.py`**, the thin planner (same class and settings; Hydra target `nuplan_planner.OpenGigaFlowPlanner`, configs in `nuplan_config/`, found through a `file://` search path) with the messages it sends `spc_nuplan_server` and the map half of `nuplan_bridge.py` (the reference's map queries, unchanged); **`server_link.py`**, the link that starts the C++ server per route or scenario, with `lb1_protocol.py`'s framing. The starters are gone: the job scripts call the leaderboards' own evaluators (`eval_longest6_v{1,2}.sh` with `--agent cosim/carla_agent.py`), and `run_nuplan_planner.sh`'s steps are `eval_nuplan.sh`'s. The tests of the moved files moved to `tests/cosim/` (`test_server_link.py`, `test_nuplan_planner.py`); `opengigaflow/ocean/cosim/` kept `arch.py` and `mp4.py` until the package went (last row) | user, 2026-11-24: "I do not want to have an opengigaflow folder long term. Can you move the files into eval/cosim?", and the starters: "why do we need a custom starter? The carla leaderboard comes with a starter file." |
| `scripts/slurm/eval_longest6_v{1,2}.sh`; `scripts/slurm/build_spc_program.sh` (added) | the agents' policy server is `spc_cosim_server`: their `--agent-config` is the run's `final_model.safetensors` (no `.pt` file), `COSIM_SERVER_BINARY` is `SPC_COSIM_SERVER` (default: built in the repository by `build_spc_program.sh`, which builds one program under a lock, since a run's evaluations start at once in one checkout; it configures through the repository's `tools/configure_release.sh`, afresh when `CMakePresets.json` changed or the last configure failed, into `build/configure_release.log`, whose end a failed configure shows), the settings are checked and recorded by `spc_cosim_server --print-settings`, the replay pages are `spc_cosim_pages`'s (`SPC_COSIM_PAGES`, built like the server; `render_carla_obs_html.py`'s port), and no simulator binding is built (`REPORT=1`'s `analyze_carla_cosim.py` needs only `scripts/eval/mp4.py` and `data_utils` since 2026-11-25); `POLICY_SERVER` other than `cpp` is refused (`python` chose the reference's server up to 2026-11-24); `run_info.txt` records `policy_server cpp`, and `COMPLETE_RUN` refuses a run the Python server drove | the CARLA evaluations' policy and pages in C++ (user, 2026-11-23: "start with longest6 v1 and v2"; 2026-11-24: the reference's Python code removed) |
| `scripts/kesai/7_eval_alpasim.sh` (replaced); `scripts/slurm/eval_alpasim.sh`, `scripts/eval/alpasim_fuse_tools_ready.py`, `scripts/eval/alpasim_port_window.py`, `cosim/alpasim_eval_441.txt` (added; `cosim/alpasim_eval_405.txt` too, removed on 2026-12-15) | the reference's script ran alpasim-training's host with its teacher (`alpagym_host.evaluate --model_kind teacher`), the driver in Python importing this package. Now the site script sets the cluster's paths and the generic job starts AlpaSim's own wizard (the reference's settings: topologies `8gpu_64rollouts`/`2gpu`/`1gpu`, force-GT 1.7 s, 0.1 s steps, the driver external, the evaluation's three 640 x 360 cameras; without the renderer none: "AlpaSim without its renderer" under "On the cluster") and `spc_alpasim` (src/cosim/README.md), which serves the egodriver service (the teacher's port: rig conversion, actor slots, VRU pad, partner split, the goals of the protocol's teacher, steering and acceleration read back from the shadow env), submits the scenes in the runtime's order in batches, writes `evaluation.yaml` and has AlpaSim's own `eval.aggregation.main` score them; results.txt as the reference job wrote it. The wizard's ports (`wizard.baseport`) are the first window of 100 from the job's own (6000 + (job id % 40) x 100; the 8-GPU topology takes 86 ports from its base, the 1-GPU one 13) on which every port binds on all interfaces (`alpasim_port_window.py`, since 2026-12-04): the wizard's own test, a connect to localhost, calls a port free that the node's Ceph daemons hold on its storage address (6800 to 6831 on `rtx-01`), and job 13016 ended when its host process exporter could not bind 6803; the fork's commit b52dbf2 tested with a bind, its branch `damiano/e2e-corridor-fix` does not. `alpasim_eval_405.txt` was alpasim-training's `scene_splits/eval_405.txt` of commit `3b8a0b0` (byte-identical): protocol 405, the job's default until it was removed on 2026-12-15. Since its commit `2469b83` of 2026-11-27 alpasim-training holds out `eval_441.txt` (`alpasim_eval_441.txt` here, byte-identical: the AlpaSim challenge's validation split `nurec_curated_val`, those 405 scenes and 36 more) and drives with another teacher; `PROTOCOL=441` runs that evaluation (since 2026-12-04, the only one since 2026-12-15: "AlpaSim's protocol" under "On the cluster", and `src/cosim/README.md`, "The teacher"). Not ported: `RENDER_VIDEO=1` (the teacher's BEV stream), the docker path of the reference's other cluster; the replay pages: next row | the user's decision of 2026-11-24 ("rewrite the cosim code in this repo ... no need to use the Alpasim training stuff"); no writes outside the project (On the cluster) |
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
  folder. `test_carla_v1_job.py`: that every setting `spc_cosim_server --print-settings` prints (the list in
  `src/app/cosim_server_main.cpp`) names the longest6 v1 job's results folder and is restored by `COMPLETE_RUN`.

## CARLA Town13 validation

Leaderboard 2.0's validation routes (user, 2026-12-09; `routes_validation.xml` of CaRL's `original_leaderboard`, the
same file as in its `custom_leaderboard` and in carla_garage): 20 routes on Town13 of 11.0 to 13.5 km with 58 to 125
scenarios each, 1,786 in all; routes 10 to 19 drive the waypoints of routes 0 to 9 with other scenarios. Not in the
reference. It is the longest6 v2 job with `BENCHMARK=town13_val`: the same evaluator, agent, policy server, result
table and replay pages, and the headline number is the mean driving score over the route runs
(`final_eval/town13_val_DS`). `results.csv` has the normalized driving score beside it ("Avg. Normalized DS"): route
completion times the penalties with the infractions per km as exponents, so that it does not fall with the distance
driven (user, 2026-12-12: "more robust to the exponential nature of collisions").

- **Run it:** `RUN_DIR=<absolute run directory> bash scripts/kesai/submit_eval.sh 8_eval_town13_val.sh` asks for 160
  CPUs and 480 GB of `dev` for 4 hours at most, no GPU and not the whole node (user, 2026-12-11: "So update it for
  future training runs to only request the ressources they need"; nothing in the job computes on a GPU, and until
  then it asked for a whole 8-GPU node for a day), and runs 20 routes x 3 seeds = 60 route runs, 40 at a time: one
  per 12 GB of the job's memory, at most one per route run (`WORKERS`, unless given). Job 14998 drove the 60 so in
  50 min. On a whole node (`--mem=0`, as inside a training job) each route run has a worker and a CARLA server of its
  own from the start, because one route is as long as all of longest6. It is the
  last of a run's evaluations (`default_evaluations.sh`; user, 2026-12-09: "Make town 13 eval one that is
  automatically queued at the end of training (or executed in parallel)"): a training job with `EVALUATE=1` runs it
  after AlpaSim, and `submit_run_evals.sh` submits it with the others. A try-out on part
  of a node, from this folder of a cluster checkout (a job submitted by hand reports nothing to wandb):
  `RUN_DIR=<run> SEEDS=0 ROUTE_SUBSET="3 7" WORKERS=2 sbatch -w rtx-01 -p dev --ntasks=1 --cpus-per-task=32 --mem=96G
  --time=8:00:00 --output=experiments/logs/%x_%j.out --error=experiments/logs/%x_%j.err
  --wrap="bash scripts/kesai/8_eval_town13_val.sh"`. Without `ROUTE_SUBSET` and with `WORKERS=20 --cpus-per-task=64
  --mem=220G` that is one seed of the whole benchmark.
- **The map** is `experiments/carla_large_maps/opendrive__Town13.bin` of the checkout's root (857 MB, so not in git;
  `maps/README.md`, "Town13", has how it was made and its md5). The job stops before it starts a CARLA server when
  the file is missing; `COSIM_TOWN_BIN_DIR` names another folder. What Town13 needed in the policy server (an offset
  with a height, lane searches on a grid, no neighbour cache) is in `src/cosim/README.md`, "Town13".
- **The lights' stop lines are the leaderboard's since 2026-12-10 00:51** (user, 2026-12-09: "Ah I see we forgot to
  merge 0_bernhard_dev. Use that branch then to convert the maps."): the map in place is converted with the
  stop-line stage of 123Drive's branch `0_bernhard_dev`, as the training maps are (`maps/README.md`, "Town13"). No
  whole-benchmark score on it yet: job 14772 drove the map before it, whose lines lay 0.24 to 0.98 m past the
  scored points. With it came a fix of the agent (`cosim/README.md`): 50 of Town13's 1,370 stop waypoints lie 67 to
  200 m from their light, are never scored, and are no longer sent; in job 14772 one of them moved a stop line by
  202 m on routes 2 and 12, and 29 tied a light to another junction's light. Try-out on the new map with the fixed
  agent (job 14798, routes 13 and 2, seed 0): no line is moved at run time, the ego stops at red and leaves at green
  at its first light as in job 14772, and the light states it is shown over the first 10,180 ticks of route 13 are
  that run's (one tick apart). Route 13 ended blocked at 21.95 % (DS 2.71; job 14772: completed, DS 0.04) after it
  hit a standing police car at a junction's exit at 12 m/s; the one red light counted there is the opposite
  direction's, whose line the ego's rear crossed as the hit turned it round.
- **What a route run costs** (jobs 14723, 14730 and 14731 on `rtx-01`, 2026-12-09): the world and the agent are up
  within a minute; the pace is about real time (0.97 and 1.09 with two route runs on the node); 9 GB of memory (CARLA
  3.9 to 6.1 GB, the policy server 1.85 GB, the evaluator 1.4 to 1.6 GB), so 60 route runs take about 550 GB of a
  node's 1 TB; 2.2 cores (CARLA 1.1, the evaluator 0.6, the server 0.2 to 0.5); no GPU memory (CARLA runs with
  `-nullrhi`, the policy on the CPU).
- **Parking starts.** Routes 0, 1, 2, 9, 10, 11, 12 and 19 start with the scenario ParkingExit: the ego stands in
  the parking lane beside the route's first waypoint, 9 m behind and 9 m in front of a parked car, while traffic passes
  in the route's lane. The map holds a parking lane as road, as the training maps do, since the evening of
  2026-12-09 (`maps/README.md`, "Town13": py123d v0.8.0 or newer). The first Town13 map, made from an older py123d,
  held it as a hole in the road, with road edges on both sides and the ego's side on one of them (user, 2026-12-09:
  "there is a bug in the map here"), and every job up to 14770 drove on it. On that map the policy did not get out:
  route 0 crept 4 m in 240 s, DS 0.06 (job 14723), and 0.007 with open doors and the measured stopped time (job
  14766). The routes are driven as they are (user, 2026-12-09: "we definetly don't drop scenarios or hack the benchmark in any other way. [...] If there is an issue with
  parking we work on the harness or policy"): for this benchmark the job takes no routes file but
  `routes_validation.xml` of CaRL's `original_leaderboard` (`ROUTES` with another file is refused) and has no setting
  that leaves a scenario out. A setting that did (`DROP_SCENARIOS`, a few hours old) was removed on those words.
- **Turn lanes of 2.5 m.** Town13's rural junctions split an arm into two turn lanes around a triangle; such a lane
  is 2.50 m wide at its mouth in CARLA's OpenDRIVE, without a shoulder, and the map has a road edge on each of its
  borders and around the triangle: 2.51 m for an ego of 1.84 m (CARLA 0.9.15's Lincoln; until 2026-12-11 this
  point said 2.13 m, carla_garage's width of CARLA 0.9.10's car). The shadow env then marks the ego off-road
  (`pd_infr_offroad`, which costs no score) while the leaderboard's test allows the ego's centre 1.75 m from the
  lane's centre line. Route 16 of job 14731 stood at two such mouths, 26 s and 325 s, and crossed the second
  triangle; traffic passed on the road ahead all that time, so what made it stand is not known. 0.52 % of Town13's
  lane length is narrower than 2.6 m; the reference's eight towns have no lane below 3.0 m. Nothing is changed:
  wider edges in the map are the user's call (`docs/history/town13_val.md`, "The turn lanes of 2.5 m").
- **What the policy does not see:** the agent sends vehicles, pedestrians and open doors (next point;
  `cosim/carla_agent.py`, `_nearby_partner_rows`). Leaderboard 2.0 also puts static actors on and beside the lane: parked cars along the route
  (`static.prop.mesh`, on Town12 and Town13 only; they stand in parking lanes, which the policy's map holds as road), the
  warning sign, dirt and cones of ConstructionObstacle (74 scenarios in the 20 routes) and InvadingTurn, the warning
  sign of Accident and ParkedObstacle beside the road (their cars are vehicles and are sent). CaRL's own observation
  draws every static actor but the dirt. A construction site stands in the ego's lane 50 to 100 m behind its trigger
  point: a sign trailer across the lane (`static.prop.trafficwarning`), 7 m behind it a heap of dirt
  (`static.prop.dirtdebris02`), cones along the lane's side and across it; the scenario lifts them into place when
  the ego passes the trigger point and removes them once the ego is 50 m past them or after 240 s. The policy drives
  into what it does not see and then stands in it until the 240 s are over (route 13 of job 14731: into the sign at
  53 km/h, then 234 s with full throttle asked for and no movement; `docs/history/town13_val.md`).
  **`COSIM_STATIC_PROPS=1`** (not in the reference; the job's default here since 2026-12-11 and 0 on longest6: the
  point after this one) makes the agent send the static props that stand on a
  driving lane as partners too: each `static.prop.*` actor but dirt (CaRL's rule; ControlLoss lays three patches of
  it into the lane, which a car drives over) whose box has its centre or a corner on a driving lane, as a
  standing vehicle of the box's size and heading, among the nearest actors. The box is the prop's own, from sizes
  the agent keeps per kind of prop: CARLA 0.9.15 reports a turned prop's bounding box wrongly, and up to job 14977
  the agent sent that (`cosim/README.md`, "Static props"). That is the rule of the nuPlan
  evaluation, which sends cones, barriers and signs where their box lies on a lane (`cosim/nuplan_planner.py`,
  `partner_tracked_objects`). The policy server needs no change: it takes any partner row, the shadow env's own
  collision test then counts the props, and the replay page and the world log show them. `run_info.txt` has the
  line `static_props 1`, and a results folder is named for the value that is not its benchmark's default
  (`_nostaticprops` here, `_staticprops` on longest6).
  **`COSIM_PARKED_CARS=1`** (not in the reference; the job's default here since 2026-12-11, 0 on longest6) sends
  by the same rule the static props whose box lies
  on a parking lane: the parked cars. Without it the policy does not see them, and since its map holds a parking
  lane as road it drives into them: in job 14772 (2026-12-09, the first on the corrected map) the ego of all 12
  route runs of routes 0, 9, 10 and 19 stood the 240 s of the ParkingExit scenario beside the passing traffic, then
  drove on along the parking lane, hit a parked car ("Collision with static.prop.mesh", at 1.7 to 3.9 m/s in the
  three runs read tick by tick, 14 m from its start on route 0) and stood against it until the route timeout (DS
  0.06 to 0.15). `run_info.txt` has the line `parked_cars 1`; the results folder's name gets `_noparkedcars` here
  for 0 and `_parkedcars` on longest6 for 1. The setting takes partner slots (20 in the runs so far) for the parked cars nearest to the ego.
  Tried on routes 0 and 9 (jobs 14773 and 14774): no collision, and no way out either. The ego stops behind the
  parked car and stays there until the route timeout (DS 0.06 and 0.20). In the 240 s before, the scenario's traffic
  passes every 4 s at 8 m/s and the policy takes none of the gaps (`docs/history/town13_val.md`, "The parking starts
  on the corrected map"). **The policy asks to drive backwards there** (user,
  2026-12-09, from the replay: "From the action it looks like it is attempting a backwards driving maneuver"): in the
  parking lane its longitudinal action is negative on 86 to 100 % of the standing ticks (mean -0.11 to -0.20 of its
  range; all 24 parking starts of job 14772; waiting at a red light it is 0.00 on average). Training lets the ego
  reverse down to -2 m/s (`MAX_BACKWARD_SPEED`, `sim/drive/constants.h`); up to 2026-12-11 the CARLA path held the
  ego at standstill instead (every result up to job 14799; the next item).
- **The ego can back up: `COSIM_PEDAL_REVERSE`, on by default on Town13** (user, 2026-12-11, to the plan for it: "ok
  implement it and make it optional. turn it on by default for the Town 13 eval."; 0 on longest6 and in the server).
  A standing ego whose policy asks for a negative acceleration drives in CARLA's reverse gear, no faster than
  training's 2 m/s, and starts forwards again from standstill (`cosim/README.md`, "The reverse gear", with what was
  measured in CARLA; the reverse gears' gains are measured there, not the reference's). `run_info.txt` has the line
  `pedal_reverse 1`; the results folder's name gets `_noreverse` here for 0 and `_reverse` on longest6 for 1.
  In the whole benchmark (job 14998, below) the 232 s wait at the parking starts is gone, and backing up costs runs:
  the leaderboard ends a route when the ego is 30 m from the stretch of route ahead of the farthest point it has
  reached, so backing up 30 m along the route counts as leaving it (12 of the 60 runs; "The score with the harness
  of 2026-12-11" below). Driven on this PC (2026-12-11: CARLA 0.9.15, route 0 seed 0 through the job
  script with the defaults, the first 192 s, three times; `experiments/scratch/reverse_gear/`): the ego backs up 2 to
  4 m at up to 2.1 m/s, pulls out between the scenario's passing cars and has left the parking lane after 17 to 30 s,
  where it stood through the 240 s of ParkingExit before. It gets no further than 70 m. Between the two rows of
  parked cars it drives 1.0 to 1.5 m left of its lane's centre, astride the centre line, and stops; the oncoming
  cars stop in front of it or hit it (one and two vehicle collisions in two of the runs, each an oncoming car at
  8 m/s against the standing or creeping ego). The reverse gear is not the cause (the ego stands there in first gear
  with its policy asking for nothing), and why the policy keeps that far from the parked row is open.
- **Backing up, the ego is told CARLA's yaw: `COSIM_SLIP_FORWARD_ONLY`, on by default on Town13** (user,
  2026-12-11, on the heading that turned against the steer while the ego backed up: "Can you fix it?"; 0 on longest6
  and in the server). The server tells the policy the direction the car's centre moves in, CARLA's yaw plus the slip
  of the commanded steer about the rear axle; backwards that slip points against the turn the steer starts, and in
  job 14998's route 7 seed 0 the heading the policy was shown moved against the commanded turn on 44 % of the reverse
  ticks (the car itself on 0.1 %). With the setting the slip is added only forwards, faded in up to 0.5 m/s
  (`cosim/README.md`, "The reverse gear"). `run_info.txt` has the line `slip_forward_only 1`; the results folder's
  name gets `_slipalways` here for 0 and `_slipforward` on longest6 for 1.
- **Stop lines across the lane: `COSIM_STOP_SIGN_LANE_LINES`, on by default** (user, 2026-12-11: "In the
  town 13 evaluations the model still gets stop sign infractions. This is likely due to stop signs not being correctly
  put into the map of the policy. Fix it."; on longest6 since 2026-12-12; 0 in the server). CARLA 0.9.15 reports Town13's stop
  sign trigger volumes turned by the road's direction, so the reference's lines were 0.02 to 3.41 m wide; on those of
  0.15 and 0.21 m the policy never had the sign as its own and drove through, in all 8 such passes of job 14998 (8 of
  that job's 10 stop signs run). With the setting the line spans the lane and lies where Leaderboard 2.0 counts the
  stop the shadow env counts. Left as they are: 3 signs on the routes whose scoring CARLA's report breaks into
  pieces, and a stop the ego backs out of (`cosim/README.md`, "Stop signs"). Driven on Town13 (job 15068,
  `k_0151_1000`, two evaluations): 0.062 stop signs run per km against 0.120 in job 14998. Where the line had been under
  0.5 m the ego stood still on all 27 passes (before: 4 of 12). 13 of the 22 infractions left are at two of those 3
  signs, which ask for a standstill in each piece (`docs/history/town13_val.md`, "Stop signs"). `run_info.txt` has the line
  `stop_sign_lane_lines`; the results folder's name gets `_stoplinestrigger` for 0.
- **Bicycles are shown their true box: `COSIM_TWO_WHEELER_SIZE_PAD_M`, 0 by default on every CARLA benchmark**
  (user, 2026-12-11, on bicycles of HazardAtSideLane the policy failed to overtake: first for Town13, "So you suggest
  splitting the setting for bicycles and pedestrians and turning it off for bicycles on Town 13? If yes do it", then
  after job 15018: "lets make the smaller bicycles the default then", for all CARLA evaluations). The reference padded
  a two-wheeler as a walker, by `COSIM_VRU_SIZE_PAD_M`'s 0.8 m, which walkers keep, and so does every longest6
  result before that day: set `COSIM_TWO_WHEELER_SIZE_PAD_M=0.8` to drive as they did. HazardAtSideLane's bicycles
  are 1.51 to 1.84 m long and 0.58 to 0.87 m wide, which the pad made 2.31 to 2.64 by 1.38 to 1.67 m: wider than
  95 % of the logged cyclists that log replay trains on (nuPlan and NuRec: 1.2 to 2.5 by 0.7 to 1.1 m), and its inner
  edge 0.13 to 0.27 m from the lane's centre where the bicycle's is 0.52 to 0.67 m (`cosim/README.md`, "Eval
  adjustments"). Walkers keep the pad: CARLA's 0.38 m walkers are smaller than any pedestrian in training. Town13
  seed 0 with it (job 15018, against job 14998): a riding pair passed at once where padded the ego followed it for
  35 s, but 0.16 to 0.88 m from the bicycle's true box (padded 1.3 to 2.2 m); behind a standing pair the ego still
  waited about 100 s, padded or not; no score difference came from the bicycles (`docs/history/town13_val.md`,
  "Bicycles shown at their true size"). `run_info.txt` has the line `two_wheeler_size_pad_m`; a value other than 0
  names the results folder (`_twowheelerpad<value>`).
- **The ego is shown its true box and creeps from standstill: `COSIM_PERCEIVED_SIZE_MARGIN_M` and
  `COSIM_STANDSTILL_JERK_DEADBAND_MPS3`, both 0 by default on Town13** (user, 2026-12-11, after job 15017: "i have
  seen the agent now solve some scenarios that required tight maneuvering. I want to keep this setting as default for
  now", and for Town13 only; longest6, nuPlan and AlpaSim keep the reference's 0.2 m and 1.5 m/s^3, the server's
  defaults). The reference shows the ego its own box 0.2 m larger on each side and zeroes a standing ego's jerk below
  1.5 m/s^3, a forward action below 0.375; training has neither. Town13 seed 0 with both at 0 (job 15017) against the
  same code with the reference's values (job 15018): route completion 15.00 against 8.59 %, 37.0 against 21.3 km, no
  run ended "blocked" against 6, vehicle collisions 23 against 5 (17 of them on route 5, which drove its whole route),
  red lights 0 and 0, stop signs 3 and 1; routes 4 and 14 leave the route at their first junction with the smaller
  margin (RC 1.45 against 7.11). Route 7 still misses its last right turn at its true size. `run_info.txt` has the
  lines `perceived_size_margin_m` and `standstill_jerk_deadband_mps3`; another value names the results folder
  (`_sizemargin<value>`, `_deadband<value>`). `docs/history/town13_val.md`, "The last right turn of route 7 seed 0
  and the ego's size margin".
- **The car's braking limit** (`COSIM_BRAKE_LIMIT_MPS2`, not in the reference; on both benchmarks 7 m/s^2 since 2026-12-13
  for a run trained with `env.brake_limit_random_max_mps2` of 7 or more, as the trainer's defaults are, else and with empty
  text the reference's 5)
  tells the policy how hard its car can brake and lets the shadow env brake that hard (the policy server's setting,
  `src/cosim/README.md`), for a run trained with `env.brake_limit_random_max_mps2` and within [5, that value]: for
  any other the job stops before a CARLA server starts. CARLA 0.9.15's cars brake at about 7 m/s^2 at full pedal
  above 15 m/s (`cosim/README.md`, "What CARLA 0.9.15's vehicles brake at full pedal"), and the pedal map sends
  brake 1.0 from -6.55 m/s^2 on. The results folder's name gets `_brake<value>`, `run_info.txt` the line
  `brake_limit_mps2` (empty when unset).
- **The car's steering and lateral limits** (`COSIM_STEER_LIMIT_RAD` and `COSIM_LATERAL_LIMIT_MPS2`, not in the reference; since
  2026-12-14 0.83 rad and 7 m/s^2 on both benchmarks for a run whose `env.steer_limit_random_max_rad` or
  `env.lateral_limit_random_max_mps2` reaches them, as the trainer's defaults do, else and with empty text the reference's 0.55
  and 4) are the same for a run trained with these keys (`src/cosim/README.md`, "What a run with the car's options is told"):
  0.83 is the Lincoln's tightest turn. The results folder's name gets `_steer<value>` and `_lateral<value>`, `run_info.txt` the lines
  `steer_limit_rad` and `lateral_limit_mps2`.
- **The car's acceleration cap** (`COSIM_ACCEL_LIMIT_MPS2`, not in the reference; 2.6 m/s^2 by default on both
  benchmarks since 2026-12-12 (user, next item), before that the reference's 2.5, C_acc 1) tells the policy how hard its
  car can accelerate and lets the shadow env accelerate that hard, as the
  conditioning coefficient C_acc = value / 2.5 that every run draws from [0.666, 1.5] and is shown (the policy
  server's setting, `src/cosim/README.md`); a value outside the run's trained range, [1.665, 3.75] or up to 2.5 ×
  `env.accel_scale_random_max` for a run trained with that key, stops the job before a CARLA server starts.
  At 2.5 the strongest request gives the Leaderboard 2.0 ego throttle 0.64 to 0.73 between 2.6 and 17 m/s, where its
  full throttle gives 5 to 7 m/s^2; at 3.75, the top of the trained range, 0.73 to 0.86 there, full throttle from a
  standstill and 0.94 to 1.0 from gear 4 on (13 to 18 m/s and faster, as the gearbox shifts; `cosim/README.md`,
  "What throttle the policy's strongest request gives"). **Not above 2.8: from 2.9 on the car accelerates less, not
  more**, and 2.6 to 2.8 gain at most 0.2 s from a standstill to 8 m/s (measured 2026-12-12 with `k_0162_1000`,
  `cosim/README.md`, "A higher cap makes the car slower"); no cap from 2.5 to 2.95 changed a score beyond the noise on
  either benchmark. Another value names the results folder (`_accel<value>`); `run_info.txt` has the line
  `accel_limit_mps2`.
- **The goal radius** (`COSIM_GOAL_RADIUS_M`, not in the reference; 5 m by default on both benchmarks since 2026-12-12,
  before that the reference's 10; user, after the sweeps below: "Use 5m radius, limit of 2.6 and the stop sign fix.
  Also make those the default values.", "Also put the same values on longest6 than on Town 13.") is the distance at
  which the ego's goal counts as reached, and the policy is told it (the policy server's setting,
  `src/cosim/README.md`); a value outside the [2, 12] m that training draws it from stops the job before a CARLA
  server starts. At 10 m a goal on the route's lane is reached from the lane beside it, where 18 of job 14998's 27
  missed right turns began ("The score with the harness of 2026-12-11"; at three junctions parked cars decide, not the lane: "Parked
  vehicles out of the ego's reach" below). Measured on 2026-12-12 with `k_0162_1000`, told 7 m/s^2 of braking, the cap at 2.5. On Town13, 60 route runs each:

  | Goal radius (job) | Route completion | Driving score | Normalized driving score |
  |---|---|---|---|
  | 3 m (15111) | 43.3 % | 5.12 | 9.58 |
  | 4 m (15113) | 47.2 % | 5.77 | 11.86 |
  | 5 m (15110) | 45.3 % | 5.42 | 11.13 |
  | 6 m (15114) | 46.0 % | 4.15 | 9.30 |
  | 7 m (15112) | 48.1 % | 5.27 | 11.44 |
  | 8 m (15115) | 36.7 % | 6.13 | 10.23 |
  | 9 m (15116) | 38.6 % | 6.24 | 9.21 |
  | 10 m (15035) | 37.2 % | 5.40 | 9.72 |

  3 to 7 m gave 8.5 +- 2.4 points more route completion than 8 to 10 m (46.0 against 37.5 %; -1.30 +- 0.48 points per metre
  over all eight radii) and a normalized score of 10.7 against 9.7 (+0.9 +- 0.8); from 4 to 7 m no radius stands out. The
  three defaults of 2026-12-12 together (job 15125): 44.0 %, 4.88 and 10.05, and 0.027 stop signs run per km against 0.053
  in job 15035. On
  longest6 v2 a smaller radius costs route completion (jobs 15103 to 15109 at 3 to 9 m against 15034 at 10 m): it rises
  by 0.94 +- 0.36 points per metre from 3 to 10 m, and the driving score does not change (-0.1 +- 0.4 per metre); at 5 m
  88.1 % and DS 72.6 against 92.4 % and 71.3. The three defaults of 2026-12-12 together gave 85.8 % and DS 67.4 there (job
  15126: -6.6 +- 3.1 points and -3.8 +- 3.5 DS against 15034). At 2 m it lost 9.1 +- 4.0 points of driving score (job 15092 against
  15088). At 2 and 3 m 26 and 20 of the 108 runs end blocked (12 to 19 at 4 to 9 m, 9 to 15 in the seven jobs at 10 m),
  12 and 7 of them within 3 m of reaching their goal (0 to 5 at 10 m). Another value names the results folder
  (`_goalradius<value>`); `run_info.txt` has the line `goal_radius_m`.
- **Goal lanes and turn gates** (`COSIM_ROUTE_GOAL_LANES`, 1, and `COSIM_GATE_GOAL_RADIUS_M`, 2, by default on Town13 since 2026-12-14; not
  in the reference; user, to the runs below: "Ok make it the default and try to see if you can improve it with your careful version. But
  make sure you use principled solutions /heuristic not benchmark specific hacks."). The first gives a goal whose lane is none of the
  route's, or that has none, the lane the route drives on there: 444 of Town13's 2,592 goals and 254 of longest6's 1,401, most of them at
  junctions, where several lanes begin and end in one point. The second gives the 94 and 120 goals where the route leaves the lane beside
  it a radius of their own, so that they count only from the route's lane. Both read the map and the route alone (`src/cosim/README.md`,
  "Goal lanes and turn gates"). `run_info.txt` has `route_goal_lanes` and `gate_goal_radius_m`; a value that is not the benchmark's default
  names the results folder (`_noroutelanes`, `_nogates`, `_gate<value>`; `_routelanes` on longest6).
  Measured on 2026-12-14, all routes and three seeds each (route completion, DS; on Town13 also NDS):

  | Goals and parked vehicles | longest6 v2, `k_0163_1000` | longest6 v2, `k_0169_2000` | Town13, `k_0163_1000` | Town13, `k_0169_2000` |
  |---|---|---|---|---|
  | none of the three, the runs' standard jobs | 95.0 %, 70.2 (15153) | 85.8 %, 66.9 (15250) | 56.0 %, 7.9, 16.3 (15154) | 48.9 %, 5.4, 10.5 (15251) |
  | the same again | 94.7 %, 70.4 (15327) | 86.9 %, 68.5 (15326) | 50.2 %, 7.0, 14.2, 59 runs (15352) | 51.6 %, 7.8, 12.9 (15351) |
  | the first form of the three (every goal's lane set anew, parked cars by CARLA's label and 12 m) | | | 69.0 %, 9.7, 23.2 (15346) | 54.3 %, 6.4, 11.7, 58 runs (15347) |
  | **Town13's default** | 94.7 %, 70.9 (15401) | 89.8 %, 70.6 (15400) | 65.7 %, 9.9, 22.7 (15399) | 68.4 %, 4.0, 13.6 (15412 to 15416) |
  | the default without the goals' lanes | | | 66.2 %, 10.8, 22.4 (15405) | 67.4 %, 5.0, 15.1 (15404) |

  With the standard error over the routes, against the mean of a model's runs without the three: the default on Town13 +15.2 +- 6.3 points of
  route completion, -0.1 +- 0.8 DS and +4.7 +- 2.2 NDS for these two models, and +14.4 +- 4.0 points, +0.2 +- 0.7 DS and +4.7 +- 1.4 NDS over four
  with `k_0170_2000` and `k_0171_2000` (52.4 against 40.3 % and 43.5 against 28.5 %; jobs 15418 and 15419 against 15367 and 15372): the ego
  goes further at about the same infractions per km, which the DS does not reward. The goals' lanes add nothing to the other two (+0.3 +- 3.8
  points, -0.9 +- 0.9 DS with them; the last row against the one above it). The first form +10.4 +- 5.3 points, +1.0 +- 1.0 DS and +4.2 +- 2.1 NDS.
  On longest6 the three change nothing over the four models (+1.1 +- 1.3 points, -0.2 +- 1.3 DS), and longest6 drives without them (user,
  2026-12-15: "ok so the new setting is clearly better on Town 13. Make it the default on that benchmark"). The goals' lanes alone, in the first
  form, -5.2 +- 2.7 points on Town13 and +3.4 +- 1.9 on longest6. The runs: `docs/history/town13_val.md`, "The careful goal lanes, ...".
- **Parked vehicles out of the ego's reach are not sent** (`COSIM_PARKED_HORIZON_S`, 3 by default on Town13 since 2026-12-14, the same words
  of the user; not in the reference; the agent's, `cosim/carla_agent.py`, `_is_parked` and `_parked_reach_m`). A vehicle, or a prop sent as
  one, that stands and touches no driving lane goes to the policy only when the ego could be at it within 3 s, from its speed and with its
  strongest acceleration: 11.7 m from centre to centre at a standstill, 53 m at 50 km/h, the time a full stop from there takes. It counts by
  how it stands, not by what CARLA calls it, so it holds for the cars of the scenarios too; what stands in a lane or reaches into it, what
  moves, what has an open door, and every walker is always sent. `run_info.txt` has `parked_horizon_s`; another value names the results folder
  (`_parkedhorizon<value>`, `_parkedall` for none).
  **Why: parked cars the ego cannot reach make these policies leave the route.** BlockedIntersection parks a car in the street a turn
  leads into and takes it away 10 s after the ego has come near. `k_0163_1000` and `k_0169_2000`, trained with wrecks that leave once someone
  waits, get past it in 241 of 244 meetings at the 32 junctions without parked cars, whatever lane they come in, and in 4 of 36 at the three
  with: routes 0 and 10 at metre 884, 1 and 11 at 1,812, 9 and 19 at 1,720; 14 and 18 of the two models' 60 runs ended there. Shown at metre
  884 *only* the parked cars more than 12 m away, both leave as they do with all of them (4 of 4 drives on the dev PC, against 3 of 3): at
  2 to 3 m/s, 12 to 15 m behind the blocking car and with the next parked car 16 to 18 m away, they swing out and drive off
  (`experiments/scratch/gate_goals/local/far_test.sh`). So the cars are no obstacle to them but a sign of where they are. A likely reason, not
  shown: in training only log replay has parked cars, and there a car that stands in the lane never clears, while in self-play, where nothing
  is parked, three in four do.
  Turns taken of 18 at the three junctions driven alone (routes 0, 1, 9, 10, 11 and 19, three seeds): 18 and 17 for the two models with 3 s, 18 and 16 with
  12 m or 2 s at the ego's speed instead, 17 for `k_0163_1000` with 20 m, and 4 and 0 in the standard jobs: the number matters little. 2 s alone are
  too few: the car that a parking start has 9 m in front is then shown only when the ego touches it.
  **It is an adjustment of the evaluation to today's policies** (user, 2026-12-14: "This is a policy specific eval hack you should note that
  down for future documentation"). The rule is general, the need for it is theirs: it withholds cars that are there. Therefore a score with
  it says so and is compared only with scores that have it; another policy is driven without it too (`COSIM_PARKED_HORIZON_S=`), since it may not need
  it; and what it stands in for is the training's: parked cars in self-play, after which it goes. It changes no route, scenario or scoring rule.
  `docs/history/town13_val.md`, "Turn gates, the goals' lanes, and the parked cars beside a blocked turn" and the section after it.
- **Static props and parked cars are sent by default on Town13** (user, 2026-12-11, on two collisions of route 13
  seed 0 of job 14799 with what the policy was not shown: "I thought we had fixed this kind of issues already but
  they are still all there."). Both settings existed and were off: job 14799 (60 route runs, `static_props 0`,
  `parked_cars 0`) has 39 layout collisions, 25 with a parked car (`static.prop.mesh`), 9 with a construction site's
  sign trailer (`static.prop.trafficwarning`; the user's step 17582: the sign of ConstructionObstacleTwoWays at
  10.4 m/s, tick 17,570), one with a cone, one with the heap of dirt behind a sign and 3 with a guardrail (next
  point). `eval_longest6_v2.sh` now sets `COSIM_STATIC_PROPS=1` and `COSIM_PARKED_CARS=1` for
  `BENCHMARK=town13_val`. longest6 keeps 0: no static prop was hit in the nine longest6 v2 evaluations on the dev
  PC (108 route runs each), and its numbers stay comparable. Still not sent: dirt (CaRL's rule, the
  point above), so the heap behind a construction site's sign is seen only through the sign and cones around it.
  In the whole benchmark (job 14998, below) 3 layout collisions in 60 runs (job 14799: 39), none with a prop: the
  guardrail of the next point twice and a fence once. Driven on routes 0, 2, 12 and 13 with three seeds each
  (try-out jobs 14956 to 14983 of 2026-12-11 from scratch trees; `docs/history/town13_val.md`, "Two collisions
  with what the policy was not shown"):
  - No collision with a static prop in any of them with both settings on (job 14799: 11 in the 9 runs of routes
    0, 2 and 12); one with the guardrail of the next point (route 13 seed 2 of job 14956).
  - **Before a construction site the ego stops and waits.** With the sign trailer shown it stands 218 to 228 s
    before the site until the scenario gives up and takes its props away, then drives on (job 14970, routes 2 and
    12 without the parked cars: no hit of the sign in six runs, where job 14799 hit it in six of six; DS 6.0 to
    6.1 in the three runs without a collision, 3.9 to 4.0 in job 14799's three with the sign as their only
    collision). It does not go around the site through
    the oncoming lane, and the scenario's timeout stays an infraction.
  - **The parked cars had the wrong shape for the policy, which then stood between them.** Up to job 14977 the
    agent sent CARLA's own box of a prop, which is wrong for a prop that is turned (`cosim/README.md`, "Static
    props"): on a street along the map's y axis every parked car reached the policy as a vehicle 1.8 m long and
    4.8 m wide pointing across the street. Between two such rows the ego stopped and did not start again (job
    14960: all six runs of routes 2 and 12 end at 3 % of the route, DS 1.49 on average; job 14799, which did not
    show the cars, drove through at 8 m/s and has 2.50). Sent as cars along the street the ego drives through in
    all six runs (job 14983: DS 3.53 on average; job 14970 without the parked cars: 4.09). The try-outs of the
    parked cars before that day (jobs 14773 and 14774, "no way out either", and the three local drives of the
    reverse gear, next to this point) had the wrong boxes too.
  - **The ego stood in the junction of BlockedIntersection_1 on routes 2 and 12** (at (3058, 2396), from
    tick 8,300 to "blocked" 180 s later, the scenario's car gone and the cross traffic passing in front of it):
    in no run of job 14799, in two of six with the signs shown (job 14970), in five of six with signs and parked
    cars (jobs 14977 and 14983), asking to drive backwards all the while. With the reverse gear it no longer stands:
    it backs away from the scenario's car and loops through the junction, which ends the run as "deviated" when
    the loop is wider than 30 m (3 of 6 in try-out job 15001; with a goal radius of 2 m none of 5, job 15007;
    `docs/history/town13_val.md`, "The validation at commit 0b528ac"). Zeroing the other vehicles' stopped time
    does not help with the parked cars shown: all six runs then stand at the route's start to the route timeout
    (job 14971, DS 0.15).
- **A guardrail stands inside the policy's road** (user, 2026-12-11, route 13 seed 0 of job 14799, step 12758: "a
  collision with an object that is invisible in the policy input"). The leaderboard's message names
  `static.terrain` with id 0 at (1550.8, 1110.7): a mesh of the level that is no actor, which CARLA names by its
  semantic tag. It is the road's guardrail, which Town13 tags Terrain. Ray casts in CARLA 0.9.15 find it as a strip
  8 cm wide, 1.54 to 1.62 m to the right of the lane's centre line (the lane is 3.25 m wide: on its edge line),
  from 0.5 to 1.4 m above the road, and the same on the road's other side. The policy's map has the road edge
  2.15 m from the centre line, at the outer border of the 0.525 m shoulder that the conversion counts as road. So
  the rail stands 0.5 m inside what the policy reads as road, an ego 0.6 m right of the centre line touches it,
  and the shadow env sees neither a collision nor off-road. The place is 9 m behind the third dirt patch of a
  ControlLoss scenario, which adds steering noise near each patch (mean 0.055 to one side, drawn per scenario): of
  the six times job 14799 passed it (routes 3 and 13, three seeds) the ego drifted 0.57 to 0.60 m to the right and
  hit the rail in three (13.2 to 12.7 m/s in one tick, a layout collision) and drifted 0.3 to 0.6 m to the left in
  the other three. Nothing is changed: a rail is neither an actor the agent can send nor in the map, and where the
  map puts a road edge is the conversion's rule and the user's call (the edge at the driving lane's border where a
  shoulder follows, or a stage that puts edges at the rails found in CARLA, as the stop lines' stage does). How
  many of Town13's roads have a rail on the lane line is not measured. Job 14998 hit the same road's rail 60 m
  earlier, at (1490.7, 1113.0), on routes 3 and 13 seed 0. longest6 v2 has such messages too
  (`static.guardrail`, id 0: 17 in nine evaluations of 108 route runs), not looked at.
  `docs/history/town13_val.md`, "Two collisions with what the policy was not shown".
- **Open doors** (user, 2026-12-09: "We should add these open doors into the observation of the policy"). The
  scenario VehicleOpensDoorTwoWays (40 of the 20 routes' scenarios; no longest6 route has it) parks a car in the
  lane to the right of the route's, close to the route's lane, and opens its front door on the ego's side when the
  ego is 3 s or 10 m away; the door stays open until the ego is 50 m past the car or 240 s are over. CARLA's bounding
  box of the car stays the closed car's and CARLA has no query for a door, so the policy saw a parked car with room
  beside it: in job 14731 the ego came to six such cars and hit the door of every one (routes 1, 9 and 11, and 19
  three times; booked as collisions with the vehicle, 6 of the run's 19), its body passing 0.1 to 0.8 m from the
  car's side. CaRL's scenario_runner keeps which door a scenario opened (`CarlaDataProvider._vehicles_with_open_doors`,
  in the `original_leaderboard` this job runs), and CaRL's observation draws a box for it
  (`team_code/birds_eye_view/bev_observation.py`, `BoxType.DOOR`). The agent sends that box as a standing partner of
  its own among the nearest actors (`cosim/carla_agent.py`, `open_door_row`): 0.4 m along the car and 2.0 m across
  it, its centre 0.7 m before the centre of the car's bounding box (a rear door: behind it) and 1.8 m to the door's
  side, with the car's heading, motion and ground, under the car's id, negative. The box is CaRL's guess ("where the
  door should roughly be") and is not measured against CARLA's doors: it reaches 2.8 m from the car's centre line,
  1.7 m beyond the side of a car 2.1 m wide, which with the car where the scenario puts it is about the middle of
  the route's lane. Tried on four routes (jobs 14753 and 14754, 2026-12-09): at the two doors the ego reached it hit
  none and went around none. It stopped 3 to 5 m before the box and stood for 180 s, the oncoming lane empty, until
  the leaderboard ended the route as blocked; around CaRL's box it needs about 0.9 m of that lane
  (`docs/history/town13_val.md`, "Open doors"). The policy server needs no change, and the replay page and the world log show the door. It is
  on by default on Leaderboard 2.0; `COSIM_OPEN_DOORS=0` drives as before (the results folder's name gets `_nodoors`;
  `run_info.txt` has the line `open_doors`). No longest6 number moves, since no door opens there, and Leaderboard 1.0
  has no doors that open (CARLA 0.9.10.1). A scenario_runner without the record is refused at a route's start.
- **Other vehicles' stopped time** is the measured one here (`COSIM_ZERO_PARTNER_STOPPED_TIME` 0; user, 2026-12-09:
  "turn it off for town 13 please."). The server's default, which longest6 v1 and v2 keep, is 1: the policy reads 0 s
  for every other car and two-wheeler, however long it has stood (the reference's setting; walkers keep their
  counter). The generic job sets the 0 for `BENCHMARK=town13_val` when the caller sets none, so the standard results
  folder has no tag for it; `run_info.txt` has the line `zero_partner_stopped_time 0`. A value the caller sets wins
  and names the folder (`_zerostopped1`). Job 14772 is the first run with the measured time. **With it the ego
  stands in a junction of stop signs until the leaderboard ends the route as blocked:** on routes 5 and 15 it enters
  the junction at route metre 226 and stops 17 m past its stop line, the vehicles on the other three approaches and
  behind it stand, their stopped time grows in what the policy is shown, and it does not move again (5 of the 6
  runs of job 14772, DS 1.79). The setting decides
  it, not the map: with the time zeroed the ego drives through that junction on the corrected map (job 14775) as it
  did on the first one (job 14731, routes 5 and 15), and with the measured time it stands there on the first map
  too (job 14776). How much of the whole benchmark that costs is not measured: one seed of route 5 was compared.
  The junction is BlockedIntersection_1's: the scenario holds the cars at the other entries and removes the car it
  parked in the ego's exit 10 s after the ego came within 13 m. The policy then asks to start with a mean action of
  0.05 to 0.32 (all six runs of job 14998; 0.995 with the time zeroed, job 14775), under the 0.375 that the CARLA
  path's standstill deadband lets through (a jerk of 1.5 m/s³, `src/cosim/cosim_env.cpp`), and the ego never moves.
  The deadband is not simply too strict: standing at red lights the policy asks for as much seconds before the green
  (with 0.2 in place of 0.375, 12 of the 64 red-light stands would pass it with more than 3 s of red left;
  `docs/history/town13_val.md`, "Routes 5 and 15 blocked at BlockedIntersection_1"). Since 2026-12-11 Town13 has no
  deadband (above): in job 15017 routes 5 and 15 passed this junction, route 5 to its route's end, and no red light
  was run.
- **Limits a long route can reach:** the policy server ends a route after 100,000 ticks (5,000 s of game time; the
  leaderboard's own timeout grows with the progress and can be later: `src/cosim/README.md`, "Town13"). In job 14731
  the longest route run took 78,887 ticks (route 16, driven to its end in 66 minutes of game time, standing on 56 %
  of them): 79 % of the server's cap.
- **A replay page holds the whole route** (user, 2026-12-09: "Can we store the whole run?", and 2026-12-11, to the
  pages of 20,000 ticks each that answered it: "could we have 1 bigger replay"; not in the reference, which keeps
  a route's first `COSIM_OBS_HTML_MAX_STEPS` ticks, and so did every run until 2026-12-09: of job 14731's 340,571
  ticks its pages show 240,499). As the reference writes it, a tick of Town13 is 71 KB uncompressed, in the policy
  server's memory until the file is written and in the browser, which inflates a page into one buffer: all 150
  agent slots (47 KB; the unused ones are agents parked far away) and all 3,521 traffic controls of the town
  (21 KB). 20,000 ticks are 1.42 GB, the 78,887 of job 14731's longest route 5.6 GB. With
  `COSIM_OBS_HTML_COMPACT=<n>` (not in the reference; 50 in the job scripts since 2026-12-11, 0 the server's
  default) the server keeps of a tick the agent slots of the ego and of its n nearest partners at most (the agent
  sends a tick's partners nearest first) and the traffic controls with a stop-line end within 250 m of the route;
  the file gets as many slots as the fullest tick kept, with zero rows where a tick has fewer, which the viewer
  reads as no agent. The limit is needed since the parked cars are sent: without them a Town13 tick has 15
  partners on average and 50 at most (job 14799), with them up to all 149 (job 14956: every tick of route 0, 20 to
  24 on average on route 13), and a page with every slot in use was 51 KB a tick again. What the limit leaves out
  is missing in the page's view of the world; the observation the page shows is the policy's own row (20
  partners) in any case. With 50 a tick is 20.5 to 23.2 KB in the browser (job 14960: 51 slots of 312 bytes, 264
  controls of 6 bytes on route 0 and 720 on routes 2 and 12, 3 KB of the policy's outputs), so job 14799's longest
  route (route 13 seed 0, 42,533 ticks, three pages of 1.42, 1.42 and 0.18 GB until then) would be one page of 0.9
  to 1.0 GB inflated, and a route of job 14731's 78,887 ticks 1.6 to 1.8 GB. Checked on the golden route: the
  compact page and the page of every slot are the same picture in Firefox, and the file's other chunks the same
  bytes; a page of job 14960 (route 2 seed 2, 10,500 ticks, 244 MB inflated) opens in Firefox with its panel. The
  job scripts set
  `COSIM_OBS_HTML_MAX_STEPS=100000`: a route of up to 83 min is one page, and one that takes longer (4 of some 1,600;
  until 2026-12-13 the server ended them there) gets a second, since a page of more ticks passes 2 GB in the browser.
  The parts stay as a setting: with a smaller `COSIM_OBS_HTML_MAX_STEPS` the server writes a file every that many ticks
  and starts the next (`COSIM_OBS_HTML_MAX_PARTS`: 0 in the job scripts, no limit; the server's own default 1 is
  the reference's cut): `<stem>.replay.zlib`, then `<stem>.replay.part2.zlib` and so on, and `spc_cosim_pages`
  renders a page for each (the others with `_part<k>`), places the infractions on the whole route, links the other
  parts' steps to their page, and says in the panel which ticks a page shows. A step of a page is the route's tick
  minus one; the mark of an infraction is put on the first frame where the ego is nearest to the message's position
  and stays for 40 frames. So a "blocked" mark sits where the ego began to stand, about 180 s before the leaderboard
  ended the route (job 14998, route 5 seed 0: frame 1208 against 4,860).
- **The score with the harness of 2026-12-11: DS 7.00** (job 14998, commit 0b528ac, `k_0151_1000`, the 20 routes
  with seeds 0 to 2: props and parked cars sent as their own boxes, the reverse gear). Route completion 11.19 %,
  infraction penalty 0.797; per km 0.25 collisions with vehicles, 0.036 with layout, 0.12 stop signs run, no red
  light, 0.37 scenario timeouts (job 14799, the day before without these changes: DS 3.18, route completion 8.58 %,
  0.41, 0.62, 0.11, 0.032, 0.83). 52 runs end "deviated from the route", 8 blocked (routes 5 and 15 at the
  junction of stop signs at metre 226, all six: "Other vehicles' stopped time" above), none completed. How the
  leaderboard decides it (`InRouteTest`, `offroad_max=30`): the distance to the 6 points of the 1 m route from the farthest point reached, which never
  moves back, reaches 30 m. Replayed on the world logs (`experiments/scratch/town13_junction/inroute.py`), the rule
  ends all 52 runs on their last tick. Of the 52:
  - *12 backed up 30 m along the route*: routes 8 and 18 (all seeds), which drive in the lane beside the route's for
    600 m, go straight on where the route's lane forks off and back up to it; routes 6, 7, 16 and 17 seed 2 in a
    stand-off with an oncoming car in their lane beside InvadingTurn's cones; routes 9 and 19 seed 0 turn round in
    a junction. Training makes backing up cheap: the reverse penalty α_reverse is drawn from U(2.5e-4, 7.5e-3) per
    second (the evaluation tells 0.005), a goal is worth 1. These runs had already failed (a missed fork, a
    stand-off, or blocked at the same place in job 14799), and the leaderboard puts no penalty on how a route
    ends, so a limit on backing up would not raise their scores.
  - *27 left at right turns*, 18 of them from the lane left of the route's (3.1 to 3.5 m beside it for the last 60
    m and more); in 22 a vehicle stood in the street the route turns into (BlockedIntersection). The turn's goals
    are consumed from the lane beside them: the evaluation's goal radius was 10 m (training draws it from U(2, 12)
    and shows it to the policy). With 2 m (try-out job 15014: routes 0, 1, 3, 4, 8 and 9, seeds 0 and 1, from a
    scratch tree) 4 of those 12 runs got past the place where all of job 14998's runs of their route left it: route
    3 seed 0 to the route's end, route 4 seed 0 to 61 %, route 8 seed 0 changed lanes before its fork. In the other
    eight the ego still came in the lane beside the route's, or drove straight on past the car in the turn's exit
    from the route's lane (route 4 seed 1). Mean over the 12: route completion 9.6 against 22.7 %, DS 8.45 against
    7.50 (16 vehicle collisions against 3 on 2.4 times the distance). The radius the policy is told is
    5 m since 2026-12-12 (user, "The goal radius"); the lane choice and the blocked turn are the policy's.
  - *13 left at left turns*, all from the route's lane: the policy does not take the turn across oncoming traffic
    (the T-junction of routes 2 and 12, NonSignalizedJunctionLeftTurn_1: unchanged with a goal radius of 2 m).
  Route by route in `docs/history/town13_val.md`, "The validation at commit 0b528ac".
- **The first score of the whole benchmark: DS 2.92** (job 14772, 2026-12-09: `k_0151_1000`, which has 65.89 DS on
  longest6 v2; the 20 routes with seeds 0, 1 and 2 on the corrected map with the job's defaults of that day: open
  doors sent, static props and parked cars not, the measured stopped time). Mean over the 60 route runs: driving score 2.92,
  route completion 9.51 %, infraction penalty 0.588. One route run reached its end (route 13, seed 0: DS 0.04 with
  11 layout and 4 vehicle collisions), 29 ended blocked, 16 off the route and 14 with the route timeout; 57 of the
  60 ended in the first 2.5 km. Per km driven: 0.44 collisions with vehicles, 0.57 with layout (of the 40, 26 with
  a construction site's warning signs, cones and debris, 12 with a parked car), 0.70 scenario timeouts, 0.057 stop
  signs run; no red light and no pedestrian. Where the runs ended (routes 10 to 19 drive the waypoints of routes 0
  to 9, and the pairs end alike; route by route in `docs/history/town13_val.md`, "The first score of the whole
  benchmark"):
  - *The 8 routes with a parking start* (0, 1, 2, 9, 10, 11, 12 and 19; mean DS 1.79): in all 24 runs the ego stood
    the 240 s of ParkingExit and moved when the scenario gave up, which costs a scenario timeout. On routes 0, 9, 10
    and 19 it then hit a parked car and stood until the route timeout (DS 0.06 to 0.15; `COSIM_PARKED_CARS` above);
    on routes 1, 2, 11 and 12 it reached the route's lane and came 0.1 to 1.9 km.
  - *Routes 5 to 8 and 15 to 18* (mean DS 2.41): 23 of the 24 runs ended blocked in the first 760 m. Nine stood at a
    junction of stop signs until the end (routes 5 and 15 at metre 226, five runs: the measured stopped time, above;
    routes 6 and 16 at metre 134 and 7 and 17 at metre 133, where the route turns left, one run each), eight stood
    among standing vehicles further on (routes 7 and 17 at metre 641 to 644 and at 758 to 759, 5 to 9 m in front of
    a standing oncoming vehicle, as on the first map; routes 6 and 16 at metre 225 to 229, 1.4 to 2.4 m beside the
    route between a standing oncoming vehicle and standing vehicles of their own direction), and all six of routes
    8 and 18 stood at metre 650 in the right lane, which leaves the road there, after the route had changed to the
    left one (as on the first map).
  - *Routes 3, 4, 13 and 14* (mean DS 6.21) hold the three runs that came further than 2.5 km (route 13 to its end,
    route 3 to 96 %, route 14 to 36 %). Of the other nine, seven left the route where it turns (metre 940 and metre
    2,163) and two stood: 14.5 m before a stop sign, and at a traffic light through seven green phases while a
    scenario's crossing traffic passed 11 m in front of the ego.
  - 16 runs left the route, 11 of them at three places: metre 940 (routes 4 and 14), 1,862 (routes 2 and 12) and
    2,163 (routes 3 and 13).
  - *What the policy asks for in its last stand:* in 17 of the 29 blocked runs it asks to drive backwards (its
    longitudinal action below -0.05 on more than 60 % of the stand's ticks, mean -0.11 to -0.54; routes 8 and 18
    in the lane that leaves the road are six of them), in six more the mean is negative (-0.06 to -0.13), and in six
    it waits (0.00: the five stands in the stop-sign junction of routes 5 and 15, and route 7 seed 0). The CARLA
    path had no reverse then (`COSIM_PEDAL_REVERSE` above, since 2026-12-11), so what the ego does with one in these
    stands is not known yet.
  The job took 35 minutes: 48 route runs at a time on 160 CPUs and 536 GB of `rtx-00`, without a GPU and beside
  another job (pace 0.73 times real time, 8.1 h of game time). The results folder holds 2.3 GB, 2.0 GB of it the
  replay pages.
- **Cars ahead that brake hard: a failure of the policy, not of the harness** (user, 2026-12-11, on route 13 seed 0
  of job 14799: "seems the policy often fails at that type of scenario"). HardBreakRoute (188 of the 1,786
  scenarios, 5 to 13 per route) stops every background car ahead of the ego for 10 s: from 15 to 22 m/s they stop at
  9 to 10.5 m/s² (11 to 13 over the hardest second), a held full brake: 7 to 7.5 m/s² above 10 m/s, peaks after
  downshifts and CARLA's stop below 7 m/s at 20 m/s² and more (`cosim/README.md`, "What CARLA 0.9.15's vehicles
  brake at full pedal"). No car in training brakes harder than the ego's own -5 m/s²
  (`ACCEL_LONG_LIMIT`; the phantom brakers brake at it), and the stateless policy sees the car's gap and speed, not
  its deceleration. It follows at 0.7 to 1.8 s, brakes with 0.5 to 5.5 m/s³ of jerk in the first second (the
  comfort reward's threshold is 5; 15 is available) and reaches full braking 1.2 to 2.5 s after the car began. In
  job 14799 that stopped it in time in all 20 hard brakes from 13 m/s or less (8 of them 0.6 to 2.0 m behind the
  car) and in the 6 from 19 to 22 m/s with a gap of 2.0 to 3.6 s, and ran it into a car in 6 of the 7 from 15 to
  22 m/s with a gap below 2 s, at 6 to 16 m/s (all six vehicle collisions of route 13 seed 0, which alone drove that
  far; full braking within 0.1 to 0.75 s would have avoided five of them in the policy's own dynamics). The harness
  showed the car on every tick (the shadow env's collision check fired before CARLA's), the features are training's,
  and CARLA braked at 5.8 to 7.4 m/s² when the policy asked for 5. The pedal map sends brake 0.66 there, not 1.0;
  1.0 gives the car about 1.5 m/s² more (measured in CARLA 0.9.15), and from the tick the policy reached its floor
  it would have avoided one of the six hits. A fix is training against cars that brake harder than the ego, or a
  stronger braking floor: the user's call. `docs/history/town13_val.md`, "Cars ahead that brake
  hard".
- **Oncoming cars in the ego's lane: the ego does not pass where it is told the room is tight** (user, 2026-12-11,
  on route 7 seed 0 of job 14998, step 3388: "it looks like there is not enough space for the model to pass by").
  InvadingTurn (90 of the 1,786 scenarios, in 14 of the 20 routes) sends a flow of oncoming cars shifted into the
  ego's lane: a car's near side stands `offset` (0.2 to 0.6) + half its width - 0.7 m inside it, whatever the lane's
  width, and the car stops and waits while the ego's box is in its path. The scenario ends when the ego is past them,
  or after 240 s with a scenario timeout that takes them away. 44 of the 90 are on lanes of 2.75 m with a shoulder
  of 0.50 or 0.63 m: on route 7 (`offset` 0.5) 1.88 m of the lane stay free beside a car 2.15 m wide, 2.37 m with
  the shoulder. The ego is 1.84 m wide (CARLA 0.9.15's Lincoln) and fits even in its lane, but the policy is told
  2.24 m (`eval_perceived_size_margin_m`, 0.2 m on each side in the co-sims, none in training): to it 0.13 m remain
  with the shoulder. Passing is no off-road for the leaderboard (`OutsideRouteLanesTest` allows the ego's centre
  half the lane plus 0.5 m from the lane's centre) nor for the policy (its map has the road edge at the shoulder's
  outer border). In jobs 14998 and 14799 the ego got past without the timeout in 9 of the 12 encounters where it is
  told 0.42 m or more to spare, moving about 0.4 m right without stopping, and in 1 of the 18 where it is told 0.02
  to 0.35 m (0.42 to 0.75 m with its true size); in the others it stood in front of the cars, which stood for it,
  until the 240 s ran out (12, route 7 seed 0 among them), until "blocked" after 180 s (4, job 14799, without the
  reverse gear: the stands of routes 7 and 17 near route metre 640), or it backed up 30 m and the route ended
  "deviated" (4). The margin is not enough by itself: with 0.05 m (job 15015, seed 0; told 0.46 m to spare) routes 7
  and 17 still stood there until "blocked", the policy asking to creep forward below the 0.375 that the standstill
  deadband lets through. With both at 0, Town13's default since 2026-12-11 (above), no run of job 15017 ended
  "blocked". `docs/history/town13_val.md`, "Oncoming cars that invade the ego's lane".
- **The first map's numbers do not stand.** The one run of all 20 routes on it (job 14731, 2026-12-09: seed 0, the
  stopped time zeroed, a routes file without the 8 ParkingExit scenarios) had a mean DS of 3.72 and a route
  completion of 20.07 %, which is no Town13 validation score: the benchmark is driven as it is (user, 2026-12-09,
  "Parking starts" above). Its 12 routes without a parking start, the benchmark's own, had DS 3.59 and route
  completion 24.5 %; the same 12 with seed 0 in job 14772 have DS 2.20 and route completion 22.1 %.
  26 of its 30 layout collisions were with a construction site's warning signs, cones and debris, which the policy
  does not see. Route by route: `docs/history/town13_val.md`, "The first run of all 20 routes".

## Town 13 1.0

The 20 routes of "CARLA Town13 validation" on CARLA 1.0 with Leaderboard 2.1 (user, 2026-12-14: "add this as a second town 13
benchmark, which we call Town 13 1.0 for now. In the future we will remove the original one once we successfully transistioned
to the new one."). It is the same job with `BENCHMARK=town13_1_0`: the section above holds for it too, with our settings, their
defaults, the map and the replay pages. What is different:

- **The benchmark is the benchmarking repository's** (`kesai-labs/benchmarking`; `BENCHMARKING_DIR`, its commit stands in
  `run_info.txt`): its evaluator, its `data/routes_validation.xml` and its scoring, as they are. `bench/BENCHMARK.md` there
  defines it. Routes and scenarios are those of 0.9.15's file but for the model of 12 obstacles. Of its protocol: a new CARLA
  server for every route run, two attempts at most, seeds 0, 1 and 2, and no rendering, which it allows an agent without cameras.
  Our job drives it and not its `bench/eval_agent.sh`, which counts its workers by GPUs, runs one seed a job and keeps no pages.
- **Run it:** `RUN_DIR=<absolute run directory> bash scripts/kesai/submit_eval.sh 9_eval_town13_1_0.sh`, 160 CPUs and 480 GB of
  `dev` without a GPU, as `8_eval_town13_val.sh`. It is the last of a run's evaluations (`default_evaluations.sh`).
- **Its environment, `carla1`,** has Python 3.12 (the leaderboard needs `py_trees` 2.6.0, CaRL's environment holds 0.8.3). Once
  per machine, by the user; `<envs>` is the folder of the conda environments:

  ```bash
  conda create -n carla1 python=3.12 pip
  <envs>/carla1/bin/python -m pip install -r <benchmarking>/requirements.txt shapely==2.2.0 networkx==3.7 \
      <CARLA_1.0>/PythonAPI/carla/dist/carla-1.0-cp312-cp312-linux_x86_64.whl
  ```

  CaRL's result parser keeps CaRL's environment (`PARSER_PY`).
- **Which numbers compare.** The driving score of `results.csv` and wandb (`final_eval/town13_1_0_DS`) is Leaderboard 2.1's: route
  completion / (1 + the sum of the infractions' costs), where 2.0 multiplies by a factor per infraction. It does not compare with
  `town13_val`'s. Route completion and the normalized driving score do. `score/over_seeds.csv` has the driving score by both
  rules, from the benchmark's own `bench/common/score.py` (its summaries: `score/s<seed>/`). A route that no attempt finished has
  no record there, and such a run is INCOMPLETE: no result, and wandb's report refuses it.
- **No stop sign can be booked:** the leaderboard looks for actors of the type `traffic.stop`, and CARLA 1.0 has none on Town13. The
  policy is shown the signs all the same, from the map.
- **The agent's part and the car** (`vehicle.lincoln.mkz`, with a pedal map of its own): `cosim/README.md`, "Leaderboard 2.1 on
  CARLA 1.0" and "CARLA 1.0's car". How it was found out: `docs/history/carla_1_0.md`.
- **Checked so far** (2026-12-14, `bernhard-jaeger-kesai`): the agent, the policy server and the car on routes 0 and 5, without the
  scenarios (`cosim/README.md`). The job script with real CARLA 1.0 servers and the real scoring, where a stand-in for the
  evaluator wrote the 60 route records of the 0.9.15 job 15251: `results.csv` has that job's numbers to the last digits, and the same
  records are DS 5.42 by Leaderboard 2.0's rules and 10.72 by 2.1's. The new evaluator with its scenarios on routes 0, 3 and 13, ended
  by hand after 139, 193 and 192 s of game time: 5.3 to 6.4 % of the route, no infraction. **On the cluster** (job 15417, 2026-12-14, the clone at
  27cbce6): `k_0169_2000`, all 60 route runs in 2.6 h on 160 CPUs, route completion 49.6 %, DS 10.95 by Leaderboard 2.1's rule, NDS 10.76, 17
  runs completed (its 0.9.15 runs: 48.9 and 51.6 %, NDS 10.5 and 12.9, without the goal settings of 2026-12-14). `k_0170_2000` (job 15429,
  2026-12-15, the same clone, 2.25 h on 40 workers): 52.2 %, DS 13.47, NDS 14.71, 18 runs completed; route by route against `k_0169_2000`
  DS +2.5 ± 1.5, NDS +4.0 ± 2.6, route completion +2.6 ± 8.3. In both, 35 and 38 of the 60 runs end in a route deviation. `k_0163_1000`
  (job 15430, 2026-12-15, the same clone, 2.35 h on 38 workers): 67.9 %, DS 14.67, NDS 17.04, 26 runs completed, 27 route deviations;
  route by route against `k_0170_2000` route completion +15.7 ± 7.8, DS +1.2 ± 2.2, NDS +2.3 ± 4.1, vehicle collisions per run
  5.65 against 3.18 (+2.5 ± 0.9).
- **To remove the original one:** `8_eval_town13_val.sh`, the `town13_val` cases of `scripts/slurm/eval_longest6_v2.sh`, of
  `default_evaluations.sh`, `report_run_evals.sh` and `eval_then_report.sh` in `scripts/kesai/` and of `src/wandb/eval_result.cpp`,
  with their tests. The agent's part for Leaderboard 2.0 and the gains of 0.9.15's car stay: longest6 v2 drives with them.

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
  `longest6_v1_DS`, `town13_val_DS`, `town13_1_0_DS`, `selfplay_km_per_infraction`), sent by `spc_wandb report` (no Python). **There is no report
  job and no other wandb job** (user, 2026-11-23): a training uploads itself (`wandb=true`), an evaluation reports
  itself. Before it reports, the step makes sure the run is complete and ended on wandb (`spc_wandb upload`,
  `src/wandb/README.md`; the program of the checkout the run was trained in is found by itself, `SPC_WANDB_BINARY`
  names another, and without a program nothing is reported), so a training that ran without `wandb=true` gets
  there too. **A job reports the folder it wrote** (user, 2026-12-14), whatever else lies in the run's `eval/`, and
  its report fails when that folder has no result. Until then the step took the folder whose name sorted last, which
  puts almost any ablation before the standard evaluation, whatever their dates: `k_0161_1000`'s Town13 job 15025 (DS
  7.05) ended with exit code 0 and "already reported", because it had found the older `_brake7` folder of job 15024
  (6.43). A CARLA job with `SEEDS`, `REPETITIONS`, `SCENARIOS` or `ROUTE_SUBSET` of its own cannot report: a run's
  CARLA number is the whole benchmark's. One with other `COSIM_*` settings can, when it is submitted to (`k_0162_1000`
  shows its jobs told 6.1 m/s²). A job whose report fails ends as failed although its result is in
  `$RUN_DIR/eval`; to report what is left of a run, run
  `RUN_DIR=<absolute run directory> bash scripts/kesai/report_run_evals.sh` at the end of, or as a step inside
  (`srun --jobid=<job> --overlap ...`), a job of this project that runs anyway. It takes an evaluation's newest finished
  result; where the folders' names show different settings it lists them instead and reports none: name the one that is
  the run's number, `report_run_evals.sh town13_val=<folder>`. A job submitted by hand does not
  report unless `REPORT_TO_WANDB=1` is set: try-outs leave the run's page alone. By default the run is looked for
  in this project's place (server, team and project as in `tools/wandb_env.sh`); `WANDB_BASE_URL`, `WANDB_ENTITY`
  and `WANDB_PROJECT` name another.
- **A new full run evaluates itself** (user, 2026-12-06: "in the future can you start evals alls on the same job as
  the train sequentially then they dont need to requeue"): `EVALUATE=1 sbatch ... --mem=0 --time=<the training's + 7
  h> tools/cluster_train.sbatch train.data_dir=experiments/<name> ...` (the script's head has the whole command). Once
  the trainer has left its mark of a finished run (`training_finished.txt` in the run directory; a run stopped early
  exits 0 as well and has none), the job runs `scripts/kesai/run_evals_in_job.sh`: the list of
  `scripts/kesai/default_evaluations.sh` (nuPlan reactive and non-reactive, self-play, longest6 v2, AlpaSim; about 80
  minutes on an 8-GPU node; then the two Town13 validations, each up to two hours), one after the other from this folder in the training job's allocation, each reporting to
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
  nuPlan reactive and non-reactive, self-play, longest6 v2, AlpaSim (since 2026-11-29, user: "when you run eval
  suites include alpasim") and CARLA's Town13 validation (since 2026-12-09; on CARLA 1.0 too since 2026-12-14) at once, each behind the training job
  when one is named (it then starts only if the training
  ended successfully). longest6 v1 runs only when it is named (user, 2026-11-26: "disable evals for longest6 v1 by
  default"): `EVALUATIONS` replaces the list of site scripts, so give it the seven and `5_eval_longest6_v1.sh`, or
  submit that one alone with `submit_eval.sh`. They run side by side: each but longest6 v2 and the two Town13 validations asks
  for a whole 8-GPU node of `dev` and names none, four fit the partition's 32 GPUs per user, the others follow. longest6 v2 asks for
  what it uses (user, 2026-12-09: "update the longest6 eval script for future runs so that it only requests the
  ressources that it effectively uses"): 128 CPUs and 160 GB, no GPU, for two hours at most, so it starts on any node
  with that much free (its 32 workers keep about 66 threads busy and hold 114 GiB at the peak; with `k_0151_1000`'s
  model the job took 10 min 43 s so, 8 min 36 s on 256 CPUs and 10 min 10 s on a whole node: jobs 14742, 14744,
  14614; two at once on a node with 480 of its 512 CPUs taken took 11 min 49 s and 12 min 34 s: jobs 14750, 14751). Town13 validation likewise since 2026-12-11: 160 CPUs and 480 GB, no GPU, for four hours at
  most ("CARLA Town13 validation" above), and Town 13 1.0 the same. What they share holds locks or is put in place by renaming (the builds of the programs, the city-bin
  copy, the CARLA map cache of the job home). Results go to `$RUN_DIR/eval/`, job logs to `experiments/logs/`.
  The other site scripts ask for a whole 8-GPU node. For a try-out on part of a node give the matching settings
  (`GPUS_PER_NODE=1 BENCHMARK=selfplay_fast`; nuPlan: `THREADS_PER_NODE`, which is 384 otherwise, and
  `LIMIT_TOTAL_SCENARIOS`, with which the databases are read where they are and the copies take 2 GB; CARLA:
  `WORKERS`, `SEEDS`, `ROUTE_SUBSET`) and the resources on the command line:
  `2_`, `6_`, `8_` and `9_` take them as sbatch options (`--gres=gpu:1 --cpus-per-task=64 --mem=64G`; `6_`, `8_` and `9_` need
  no GPU). `3_` to `5_` carry
  `#SBATCH --exclusive`, which this Slurm (25.11) lets no option take back (`--oversubscribe` is refused) and which
  takes every CPU and GPU of the node: start those as a plain script inside a job of the wanted size, from this
  folder, `sbatch <options> --output=experiments/logs/%x_%j.out --error=experiments/logs/%x_%j.err
  --wrap="bash scripts/kesai/<script>"` (`--wrap` does not read the script's `#SBATCH` lines, and the wrapped line
  itself runs under `/bin/sh`, which is dash here: no `source`, no `[[`, so call `bash` in it). Two CARLA
  evaluations of Leaderboard 2.0 or 2.1 (longest6 v2, the Town13 validations) on one node take port ranges of their own, also
  when they start in the same second (since 2026-12-09, when longest6 v2 stopped taking the whole node:
  `claim_port_base` of `scripts/slurm/job_env.sh` holds a lock file per node and range in `PORT_LOCK_DIR`, which
  `cluster_env.sh` sets to `experiments/scratch/carla_port_locks/` of the project folder, because a job's `/dev/shm`
  and `/tmp` are its own here; four ranges of 32 workers, 12000, 14000, 22000 and 24000, and a job of more than 32
  workers takes two). Before, each only looked for listening ports, so two that started together both took 12000:
  the servers that came second said "bind: Address already in use", stayed alive, and their evaluators drove the
  first job's servers (seen in the first try-outs, and again in jobs 14747 and 14748). A server whose log has that
  line is no longer used. longest6 v1 still only looks for listening ports: give a v1 try-out beside
  another CARLA job its own `PORT_BASE`. The Leaderboard 2.0 job needs no GPU (`NUM_GPUS=0`, also what a job without
  one gets: the workers are then not pinned to a GPU's NUMA node); only `CARLA_VIEW=1` renders.
- **What the jobs use and do not change** (`EXTERNAL_HOME`, the user's home): the conda environments `carl_nuplan`,
  `carl` (also the CARLA jobs' helper steps and HTML report), `garage`, the checkouts `nuplan-devkit`,
  `CaRL`, `carla_garage_1`, `CARLA_0.9.10`, `CARLA_0.9.15`, `alpasim` (AlpaSim's checkout and its `.venv`), the fuse
  tools in `.cache/alpasim-fuse-tools`, and the data under `/cephfs/data` (nuPlan, NuRec: the AlpaSim scenes, their
  bins and images). `alpasim-training` is no longer used (it made the bins once; its held-out scene list is
  `cosim/alpasim_eval_441.txt` here).
- **AlpaSim's protocol** (`PROTOCOL`, `scripts/slurm/eval_alpasim.sh`): **441**, what every evaluation suite runs
  since 2026-12-15 (user: "Make it the default now", after it turned out that protocol 405's goals tell the policy more
  than the AlpaSim challenge allows; `docs/decisions.md`). It is the evaluation the released opengigaflow v1.0.0
  weights were evaluated with (2026-12-04): every scene of `cosim/alpasim_eval_441.txt` whatever its conversion checks
  (12 fail the logged-replay check), the route teacher (goals from AlpaSim's route, which the wizard then sends from
  40 m ahead; the handover continues the ego's motion), bins built with stop marks. Our site script runs it with the
  corrected steering (`CORRECT_COMMANDS=1`; off by default in the generic job and the driver; user, 2026-12-08: "Off by
  default but on in our evals"): result folder `alpasim_p441_corrected_<date>_<job>`, the one a run's wandb number is
  read from. `CORRECT_COMMANDS=0` gives the evaluation of the released weights' numbers (`docs/evaluation.md` section
  8.3), result folder `alpasim_p441_<date>_<job>`. **Protocol 405 was removed on 2026-12-15** (user: "remove the old
  405 setting we don't need it anymore"), with its scene list `cosim/alpasim_eval_405.txt` (405 scenes, all among the
  441, of which the 400 that passed the conversion checks ran) and the two settings that made it, `SCENE_CHECKS` and
  `GOAL_MODE` (its teacher's goals every 5 s of the logged drive); the job refuses all three. Its numbers stay where
  they are: section 1.2's column, the runs' `eval/alpasim_corrected_<date>_<job>` (a run's wandb number until
  2026-12-14; `alpasim_<date>_<job>` before 2026-12-08, 0.016 and 0.019 lower in the two runs that have both, without
  the correction). That teacher's goal modes went from `spc_alpasim` the same day, with their goldens (user: "yes";
  `src/cosim/README.md`, "The teacher before it, removed"). Protocol 441's scenes are a copy in the project folder,
  `experiments/alpasim_eval441/` (`SOURCE.txt` there): `bins/`, the 441 bins and manifest rows of
  `/cephfs/home/ddacol/repro65/alpasim-training/data/challenge/bins_2202_130kmh_ndshoulders_stopmark` (in which 175
  of the 405 scenes' bins differ from protocol 405's), and `usdz/`, links to the scenes in
  `/cephfs/data/nurec/sample_set` (`/cephfs/data/nurec/usdz` holds real files of the 405 only). The generic job
  refuses scenes given as links, which dangle inside a container that sees only the scenes' folder; the site script
  sets `USDZ_LINKS=mounted` for this protocol because every enroot container on kesai mounts `/cephfs`
  (`/etc/enroot/mounts.d/20-cluster.fstab`). The two protocols' scores do not compare with each other. A job of its
  own on one GPU: `RUN_DIR=<run> bash scripts/kesai/submit_eval.sh 7_eval_alpasim.sh -w <node> --gres gpu:1 --mem 100G
  --cpus-per-task 48`; one GPU runs the 441 scenes about as fast as two, in about 2 h 15 min (a 2-GPU job held 30 GB of
  its 200 GB itself, the rest was page cache). The suite's job and a training's own evaluations take the whole 8-GPU
  node, where protocol 441 first ran in job 15432 (2026-12-15, `k_0163_1000`: 35 min, all scenes driven to their end).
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
  `alpasim_<date>_<job>` then, the one a run's wandb number was read from; job 13654, `k_0117_3000`'s first 12 scenes on
  one GPU, gives job 13030's values bit for bit, 372 of 372); `RENDERER=0` stays as the option for an
  AlpaSim that scores headless rollouts (folder tag `_headless`). Its scores would compare only with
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
