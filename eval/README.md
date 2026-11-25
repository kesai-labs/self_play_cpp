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
the reference repository (PufferDrive, Python package `opengigaflow`, MIT licence in `LICENSE`), copied at the
commit in `REFERENCE_COMMIT` and changed only where this trainer's models need it (user's decision of 2026-11-21:
"move the necessary eval code into our directory", "keeping the envs or docker for the eval part of the code is
fine"). The four evaluations:

| Evaluation | Site script (`scripts/kesai/`) | Generic job | What runs the policy |
|---|---|---|---|
| Self-play (80,000 scenarios of 9,000 steps on the 8 CARLA towns) | `2_eval_selfplay.sh` | `scripts/slurm/eval_selfplay_cpp.sh` | this repository's C++ evaluation `spc_eval` (`src/eval/README.md`: no Python, the reference's scenarios, reports and replay pages), one MPI rank per GPU |
| nuPlan Val14, reactive and non-reactive | `3_eval_nuplan_reactive.sh`, `4_eval_nuplan_nonreactive.sh` | `scripts/slurm/eval_nuplan.sh` | `spc_nuplan_server` (`src/cosim/README.md`), one per scenario, started by `cosim/nuplan_planner.py` inside nuplan-devkit's simulation |
| CARLA longest6, Leaderboard 1.0 and 2.0 | `5_eval_longest6_v1.sh`, `6_eval_longest6_v2.sh` | `scripts/slurm/eval_longest6_v{1,2}.sh` | this repository's C++ policy server `spc_cosim_server` (`src/cosim/README.md`), one per route, started by `cosim/carla_agent.py`, and its replay pages `spc_cosim_pages` |
| AlpaSim (NuRec scenes) | `7_eval_alpasim.sh` | `scripts/slurm/eval_alpasim.sh` | this repository's `spc_alpasim` (`src/cosim/README.md`): AlpaSim's driver service and the scene submission, beside AlpaSim's own wizard and services in the job (enroot containers) |

`docs/evaluation.md` is the reference's own description and still applies; paths in it are relative to this folder.

## What is here

The layout is the reference's, so its scripts, docs and tests work unchanged: `opengigaflow/` (the package without
the training extension `extensions/` and `tensor_core_peak.py`; with the evaluation maps `resources/carla`,
`resources/nuplan`, `resources/sdc_replay_test`), `data_utils/` (the reference's second top-level package: the
map-file helpers the co-simulations import), `scripts/` (`eval/` result tools, `slurm/` generic jobs, `kesai/`
this cluster's values), `docs/evaluation.md`, `tests/` (the reference's tests of the copied
modules; `tests/spc/` are this repository's tests of what it changed), `setup.py` (builds the simulator binding).
Not the reference's: `cosim/`, what CARLA's leaderboards and nuplan-devkit load (`cosim/README.md`; tests in
`tests/cosim/`).
Not copied: training maps, training scripts and configs, released weights, the simulator's C tests (`tests/sim`
compiles them from the reference checkout).

**`REFERENCE_COMMIT` is the inventory:** every file is listed as `file` (byte-identical to the reference), `adapted`,
`replaced` or `added`. `tools/check_eval_drift.sh` (CTest `eval_drift_check`) checks all of it against the reference
checkout, checks that the simulator headers in `opengigaflow/ocean/drive/` are the ones in `sim/drive/` (training
and evaluation must run the same simulator), and fails for any symbolic link in this folder. Change a `file` entry
only by relisting it as `adapted` and describing the change below.

## What was changed

Each change is marked by a comment at its place ("Not in the reference", "Evaluation-only copy").

| File | Change | Why |
|---|---|---|
| `opengigaflow/rl.py` | `opengigaflow._C` (the advantage kernel) is never imported; `train` and `compute_puff_advantage` refuse | this copy has no training extension. It must not even try the import: the reference's `.venv` has the reference installed in editable mode, and that install's import hook serves any `opengigaflow` submodule this copy lacks from the PufferDrive checkout, silently (it did so for `_C`) |
| `data_utils/__init__.py` (added) | makes `data_utils` a regular package | in the reference it is a namespace package, which spans every folder of that name Python finds: with the editable install that includes the reference checkout's |
| `opengigaflow/ocean/torch.py` | policy setting `encoder_norm`: `layer_norm` (default) or `rms_norm` = `torch.nn.RMSNorm(width, eps=1e-5)`; with `rms_norm` the fused NVRTC kernels are not used. Policy setting `shared_network` (default `false`): `critic_backbone` is the `actor_backbone` module, `forward` (and `forward_eval`, which calls it) computes it once for both heads, and `load_state_dict` refuses a state_dict whose `critic_backbone.*` differ from `actor_backbone.*` | the trainer's `extensions.encoder_norm` (`src/policy/README.md`). The reference's fused kernels compute a LayerNorm, and the trainer writes `fused_slot_encoder: true` for every design. `shared_network` is the trainer's `extensions.shared_network`, the reference's own setting of that name as it was up to its commit `73ffdcbb` (removed since). Loading writes `critic_backbone.*` over `actor_backbone.*` in the shared module, so a run of two backbones would otherwise run its critic's backbone as the actor's |
| `opengigaflow/config_schema.py` | `policy.encoder_norm` with default `layer_norm`, `policy.shared_network` with default `false` | `rl.py` validates the policy settings against this schema |
| `opengigaflow/ocean/cosim/arch.py` | `apply_trainer_extensions`: merges `extensions.*` of the run's `config_full.yaml` (`encoder_norm`, `shared_network`) into the policy settings; knows `fp8_emulation`, `fp8_gradient_format`, `fp8_kernels` and `fp8_scaling` and leaves them out (they say how the trainer computed; an evaluation runs the model with bf16 products); refuses an extension it does not know and config files of two runs. Called by `load_checkpoint_config`, after `drop_retired_settings` | the trainer writes `config.yaml` with the reference's settings only. `load_checkpoint_config` is what the co-simulations and the external AlpaSim teacher read a checkpoint's config with. The order: `policy.shared_network` is a removed setting of the reference (`RETIRED_SETTINGS`: a `config.yaml` that sets it true is still refused) and an extension of the trainer |
| `opengigaflow/ocean/evaluation_utils/evaluation_utils.py` | `load_checkpoint_architecture` calls `apply_trainer_extensions`, after `drop_retired_settings` | the same for `rl.py eval` |
| `setup.py` | builds the simulator binding only | no training extension |
| `scripts/slurm/job_env.sh` | `VENV`: the environment that runs `opengigaflow` (the reference: `.venv` in the checkout) | this copy has no environment of its own |
| `scripts/slurm/eval_*.sh` | `$VENV` instead of `.venv`; `eval_nuplan.sh` evaluates the run's `final_model.safetensors` (no `.pt` conversion since 2026-11-24), builds `spc_nuplan_server` (`SPC_NUPLAN_SERVER`, `build_spc_program.sh`) and names it `NUPLAN_SERVER_BINARY`, builds `spc_cosim_pages` for the replay pages (`SPC_COSIM_PAGES`, unless `COSIM_OBS_HTML=0`) and no simulator binding (since 2026-11-24: neither the planner's process nor the pages need one), calls `scripts/check_import_origin.py` on the planner module with the interpreter that then runs it, and puts `NUPLAN_EXP_ROOT` into this folder | see below |
| `scripts/check_import_origin.py` (added) | imports the modules it is given (default: `opengigaflow`, the compiled binding, `data_utils`; the nuPlan launcher names its planner) and fails unless every loaded module of `opengigaflow` and `data_utils` comes from this folder | the first row: an editable install of the reference serves what this copy lacks. The reference's launchers check one module each, and not the binding |
| `scripts/kesai/cluster_env.sh` | `EXTERNAL_HOME` (the real home, from the user database), `VENV`, `SPC_REFERENCE_ROOT` (the reference's checkout in the real home, where it exists, for the builds of `build_spc_program.sh`), `PROJECT_ROOT` (fixed on kesai) with `require_inside_project`, a job home inside this folder, no bytecode, git never looks above the home | the rules of this project on the cluster, see "On the cluster". None of it is taken from the submitting shell's environment |
| `scripts/kesai/2_` to `7_*.sh` | `RUN_DIR` must be given, and it and every other place a script is told to write to (`COMPLETE_RUN`, `CKPT`, the self-play results folder name) must lie in the project folder; external paths from `EXTERNAL_HOME`; `PY` is never the submitting shell's; `WANDB_REPORT=0`, and the generic job is started through `eval_then_report.sh`, which reports the result to wandb at the end of the job when `REPORT_TO_WANDB=1`; `2_`: one run per job on one node (the reference: an array over its three seeds on four nodes); `3_`: the city bins are read from a copy inside this folder; `7_`: refuses to run (see "On the cluster"), and has the changes it will need besides (`config_full.yaml` copied next to the evaluated checkpoint copy, a clean-up that ends only this job's enroot containers) | results must stay in the project folder; the report is part of the evaluation job, never a job of its own, and the key is not in the environment of the evaluation itself |
| `scripts/kesai/submit_eval.sh`, `submit_run_evals.sh` (added) | the first calls `sbatch` for a site script from this folder, wherever it is called from; the second submits the five evaluations of a run with it, all at once, each behind the training job when that is still running, and switches each job's report to wandb on | the jobs' log paths are relative to the directory `sbatch` is called in; a run's evaluations start without anyone waiting for its training to end and run side by side on the free nodes (user, 2026-11-23) |
| `opengigaflow/ocean/evaluation_utils/eval_wandb_report.py` | the environment variable `WANDB_PROJECT`, when set, names the run's project instead of `wandb_project` of the run's `config.yaml`; after a report it waits up to 12 rounds (0, 3, ... 33 s) instead of 3 (0, 2, 4 s) for the server to show the new values | a run of the C++ trainer can reach wandb after its training (`spc_wandb upload`, `src/wandb/README.md`) in a project its config does not name: a run trained without `wandb=true` carries only the default. The wait: the server showed three reports only after the reference's 6 seconds, and all three were called failed although they had arrived (2026-11-22) |
| `scripts/kesai/eval_then_report.sh`, `report_run_evals.sh` (added) | the first is the last step of every site script: it runs the generic job and then, with `REPORT_TO_WANDB=1`, the second for this job's evaluation. The second finds the repository's `spc_wandb` (`SPC_WANDB_BINARY`, else the build of the run's checkout, else of this repository; a build from before the report command, 2026-11-23, is passed over; none found: an error, nothing is reported), brings the run up to date on wandb with `spc_wandb upload` (when the run has a `metrics.jsonl`) and reports the named evaluations (none named: all) with `spc_wandb report`, the reference's report script `eval_wandb_report.py` in C++ (same checks, refusals, lock and read-back; no Python, no wandb library; `src/wandb/README.md`, "Evaluation results"): the newest result folder of each that has its result file; a reported result gets `.reported_to_wandb` next to it and is not reported twice. The whole step holds a lock in the run directory; the key is read from `.wandb_key` of the project folder by `spc_wandb` itself and is in no process's environment (unless the caller's environment holds it) | wandb work is never a Slurm job of its own (user, 2026-11-23: a small extra job takes CPUs of a node and keeps whole-node jobs off it). The generic jobs' own report (`WANDB_REPORT=1`) is not used: it wants the key in the environment of the whole evaluation, and a run may have to be completed on wandb first |
| `scripts/slurm/eval_selfplay_cpp.sh` (added) | the self-play benchmark by `spc_eval` (`src/eval/README.md`) with one MPI rank per GPU, in place of the reference's Python job `scripts/slurm/eval_selfplay.sh` (with `scripts/parallel_eval.py` and `scripts/eval/tidy_selfplay_eval.py`, removed here on 2026-11-23 after the C++ job matched it on two full runs; git history, commit a898fc9): that job's settings (`RUN_DIR`, `GPUS_PER_NODE`, `WORKERS_PER_GPU`, `BENCHMARK`, `MAP_DIR`, `TOTAL_SCENARIOS`, `SCENARIO_LENGTH`, `EVAL_OUTPUT_DIR_NAME`, `RENDER_FILTER` all_infractions, `CAPTURE_OBSERVATIONS` true), plus `WORKERS_PER_BATCH` and `SPC_EVAL`; builds `spc_eval` in the checkout's repository when `SPC_EVAL` is not set, through `build_spc_program.sh` (its lock: the longest6 jobs of the run build in the same folder at once); retries an MPI start-up that timed out. No `WANDB_REPORT` (refused: `2_eval_selfplay.sh` reports at the end of the job); `2_eval_selfplay.sh` refuses `SELFPLAY_IMPLEMENTATION=python` with that history | the self-play evaluation without Python, twice as fast (user, 2026-11-23); the results land where the wandb report reads them |
| `cosim/` (added: `carla_agent.py`, `nuplan_planner.py`, `server_link.py`, `nuplan_config/`, `longest6_no_scenarios.xml`, `README.md`); `tests/cosim/` (added); the reference's `opengigaflow/ocean/cosim/carla/` (both leaderboard agents, `lb1/lb1_protocol.py`, the starters `run_evaluator.py`, `lb1/run_evaluator.py`, `lb1/run_leaderboard.sh`, the READMEs, `routes/`), `opengigaflow/ocean/cosim/nuplan/` (`planner.py`, `config/`, `run_nuplan_planner.sh`, `README.md`) and `opengigaflow/ocean/cosim/nuplan_bridge.py`, with their tests (`tests/unit_tests/test_lb1_protocol.py`, `test_nuplan_bridge_goals.py`, `test_nuplan_partner_filter.py`, `test_nuplan_planner_log_state.py`) | what CARLA's leaderboards and nuplan-devkit load moved out of the package into `cosim/` (2026-11-24), the rest of the co-simulation being this repository's C++ (`spc_cosim_server`, `spc_nuplan_server`, `spc_cosim_pages`; `src/cosim/README.md`): **`carla_agent.py`**, one agent for both leaderboards (`COSIM_LEADERBOARD=1` or `2`; the two agents, which since 2026-11-23/24 started `spc_cosim_server` per route through a link and imported nothing of opengigaflow, merged: `tests/cosim/test_carla_agent.py` drives it through a stand-in CARLA world as each leaderboard does and requires the messages, controls and world changes of the two agents it replaced, `tests/golden/cosim/carla_agent_messages.json` from `tools/export_carla_agent_goldens.py`); **`nuplan_planner.py`**, the thin planner (same class and settings; Hydra target `nuplan_planner.OpenGigaFlowPlanner`, configs in `nuplan_config/`, found through a `file://` search path) with the messages it sends `spc_nuplan_server` and the map half of `nuplan_bridge.py` (the reference's map queries, unchanged); **`server_link.py`**, the link that starts the C++ server per route or scenario, with `lb1_protocol.py`'s framing. The starters are gone: the job scripts call the leaderboards' own evaluators (`eval_longest6_v{1,2}.sh` with `--agent cosim/carla_agent.py`), and `run_nuplan_planner.sh`'s steps are `eval_nuplan.sh`'s. The tests of the moved files moved to `tests/cosim/` (`test_server_link.py`, `test_nuplan_planner.py`); `opengigaflow/ocean/cosim/` keeps `arch.py` (the PyTorch side's loading of this trainer's runs) and `mp4.py` (the analysis scripts' video writer). `tools/reference_cosim.py` puts the reference's packages, framing and nuPlan configs back for the tools that run the reference's servers | user, 2026-11-24: "I do not want to have an opengigaflow folder long term. Can you move the files into eval/cosim?", and the starters: "why do we need a custom starter? The carla leaderboard comes with a starter file." |
| `scripts/slurm/eval_longest6_v{1,2}.sh`; `scripts/slurm/build_spc_program.sh` (added) | the agents' policy server is `spc_cosim_server`: their `--agent-config` is the run's `final_model.safetensors` (no `.pt` file), `COSIM_SERVER_BINARY` is `SPC_COSIM_SERVER` (default: built in the repository by `build_spc_program.sh`, which builds one program under a lock, since a run's evaluations start at once in one checkout; it configures through the repository's `tools/configure_release.sh`, afresh when `CMakePresets.json` changed or the last configure failed, with `SPC_REFERENCE_ROOT` when it is set (`cluster_env.sh`: CMake's own default, `../PufferDrive` next to the repository, is the dev PC's layout, and a fresh build folder on the cluster failed to configure without it, job 10777), into `build/configure_release.log`, whose end a failed configure shows), the settings are checked and recorded by `spc_cosim_server --print-settings`, the replay pages are `spc_cosim_pages`'s (`SPC_COSIM_PAGES`, built like the server; `render_carla_obs_html.py`'s port), and the simulator binding is built only for `REPORT=1` (`analyze_carla_cosim.py` imports opengigaflow); `POLICY_SERVER` other than `cpp` is refused (`python` chose the reference's server up to 2026-11-24); `run_info.txt` records `policy_server cpp`, and `COMPLETE_RUN` refuses a run the Python server drove | the CARLA evaluations' policy and pages in C++ (user, 2026-11-23: "start with longest6 v1 and v2"; 2026-11-24: the reference's Python code removed) |
| `scripts/kesai/7_eval_alpasim.sh` (replaced); `scripts/slurm/eval_alpasim.sh`, `scripts/eval/alpasim_fuse_tools_ready.py`, `cosim/alpasim_eval_405.txt` (added) | the reference's script ran alpasim-training's host with its teacher (`alpagym_host.evaluate --model_kind teacher`), the driver in Python importing this package. Now the site script sets the cluster's paths and the generic job starts AlpaSim's own wizard (the reference's settings: topologies `8gpu_64rollouts`/`2gpu`/`1gpu`, force-GT 1.7 s, 0.1 s steps, the driver external, the evaluation's three 640 x 360 cameras) and `spc_alpasim` (src/cosim/README.md), which serves the egodriver service (the teacher's port: rig conversion, actor slots, VRU pad, partner split, `gt_time:5` goals, steering and acceleration read back from the shadow env), submits the scenes in the runtime's order in batches, writes `evaluation.yaml` and has AlpaSim's own `eval.aggregation.main` score them; results.txt as the reference job wrote it. `alpasim_eval_405.txt` is alpasim-training's `scene_splits/eval_405.txt` (byte-identical). Not ported: `RENDER_VIDEO=1` (the teacher's BEV stream), the docker path of the reference's other cluster; the replay pages: next row | the user's decision of 2026-11-24 ("rewrite the cosim code in this repo ... no need to use the Alpasim training stuff"); no writes outside the project (On the cluster) |
| `scripts/eval/render_alpasim_obs_html.py` (removed); `scripts/eval/alpasim_page_data.py` (added); `tests/unit_tests/test_tidy_alpasim_run.py` | AlpaSim's replay pages removed from Python (2026-11-24): `spc_cosim_pages --alpasim` renders them (`src/cosim/alpasim_pages.hpp`), byte for byte the reference's script on a synthetic tidied run rendered three times in a row (`tests/golden/alpasim/pages_*`, `tests/cosim/test_alpasim_pages.cpp`; `tools/export_alpasim_page_goldens.py` runs the reference's script, put back by `tools/reference_cosim.py`), from `obs_html/page_data.json`, which `alpasim_page_data.py` writes first with the script's own pandas functions (`scene_series`, `scoring_timeline` up to its offset, which the C++ side applies with the replay's frame count). The tidy test keeps its four tidy tests; its two gallery tests became a test of the data step | the AlpaSim job needs neither the reference's environment nor the simulator binding any more |
| `opengigaflow/ocean/cosim/carla/shadow_ego.py`, `carla/controller.py`, `carla_bridge.py`, `carla/lb1/policy_server.py`, `carla/lb1/ground_truth.py`, `scripts/eval/render_carla_obs_html.py`; the reference's tests of them (`tests/unit_tests/test_shadow_ego_*.py`, `test_carla_light_stop_lines.py`, `test_carla_offset_calibration.py`, `test_carla_pedal_map.py`, `test_lb1_ground_truth.py`) | removed (2026-11-24). Those that only used them in part are adapted: `analyze_carla_cosim.py` holds `render_carla_obs_html.py`'s page names itself (`tests/spc/test_analyze_carla_cosim.py`), `test_render_infraction_steps.py` kept its nuPlan and `viz.py` tests (the nuPlan ones went with the nuPlan pages, see below), `test_tidy_carla_run.py` writes the gallery as `spc_cosim_pages` names it and keeps its tidy tests, `test_light_timing.py` keeps `YellowCountdown`'s; `carla/run_evaluator.py`, `carla/lb1/run_evaluator.py` and `carla/lb1/run_leaderboard.sh` started the agents on `final_model.safetensors` with `spc_cosim_server` (`COSIM_SERVER_BINARY`, default the repository's release build), until all of `carla/` went to `cosim/` (the row of `cosim/` above) | `spc_cosim_server` and `spc_cosim_pages` replace them (user, 2026-11-24: "remove the original carla cosim eval code"): the goldens of `tests/golden/cosim` are the reference's own server and renderer bit for bit, and four full longest6 runs agreed with the reference's (`src/cosim/README.md`). The files were the reference's byte for byte, so `tools/reference_cosim.py` puts them back from the reference checkout into a copy of this folder for the two tools that still run them, `tools/export_cosim_goldens.py` and `tools/replay_cosim_messages.py --python` (`tests/spc/test_reference_cosim.py`: that server replays the golden route to the goldens' pedals within 1e-6, bit for bit with the math settings of the export; another instruction set rounds the float32 network differently) |
| `opengigaflow/ocean/cosim/nuplan_bicycle.py`, `goals.py`, `light_timing.py`, `obs_replay.py`; the reference's tests of them and of the planner's numeric half (`test_nuplan_bicycle_command.py`, `test_nuplan_bridge_light_matching.py`, `test_nuplan_partner_slots.py`, `test_nuplan_bridge_partner_sizes.py`, `test_route_goal_window_sliding.py`, `test_light_timing.py`, `test_obs_replay_capture.py`, `test_nuplan_planner_startup_jerk_cap.py`, `test_nuplan_planner_stopped_time.py`) | removed (2026-11-24): ported to `src/cosim/` (`nuplan_bicycle`, `nuplan_bridge`, `cosim_goals`, `cosim_obs_replay`, `nuplan_planner`) with C++ tests (`tests/cosim/test_nuplan_*.cpp`, `test_cosim_goals.cpp`, the reference's cases ported); `tests/unit_tests/test_replay_ghost.py` lost its case of `logged_ego_boxes`. `tools/reference_cosim.py` puts them back from the reference checkout for `tools/export_nuplan_goldens.py` (the reference's planner in a nuPlan run, `tests/golden/nuplan/`) and the CARLA tools | the nuPlan port, as the CARLA one |
| `scripts/eval/render_obs_html.py`; `scripts/eval/nuplan_page_data.py` (added); `scripts/eval/tidy_nuplan_run.py`, the planner's config (a comment; now `cosim/nuplan_config/planner/opengigaflow_planner.yaml`), `tests/unit_tests/test_render_infraction_steps.py` | `render_obs_html.py` (nuPlan's replay pages) removed (2026-11-24): `spc_cosim_pages --nuplan` renders the pages (`src/cosim/nuplan_pages.hpp`), byte for byte the script's on a synthetic group folder (`tests/golden/nuplan/pages_*`, `tests/cosim/test_nuplan_pages.cpp`), from `obs_html/page_data.json`, which `nuplan_page_data.py` writes first: the script's own functions that read nuPlan's parquet files with pandas (`scenario_rows`, which reads the aggregator's table with `float_precision="round_trip"`: the default parser of pandas 3.0.3 read `0.9500000000000001` as `0.95`, the one of pandas 3.1.0 exactly, `violation_steps`, `comfort_failures` with numbers instead of panel text), and its selection helpers, which `tidy_nuplan_run.py` imports from there now (`tests/spc/test_nuplan_page_data.py`: the golden folder's `page_data.json` again byte for byte, and the reference's tests of those functions). `test_render_infraction_steps.py` keeps its `viz.py` tests. `tools/reference_cosim.py` puts the script back for `tools/export_nuplan_page_goldens.py` | the nuPlan job needs no simulator binding any more (user, 2026-11-24: "remove as much of the opengigaflow cosim-code as possible"); C++ has no parquet reader here, so the reading stays pandas |
| `scripts/ensure_pt_checkpoint.sh` (added) | compares `<checkpoint>.pt` with `<checkpoint>.safetensors` bit for bit and writes it (`tools/convert_checkpoint.py to-pt`) when it is missing or holds other tensors | every evaluation loads a PyTorch state_dict file; the trainer writes safetensors. The files' times decide nothing: a checkpoint copied over another one can be older than the `.pt` file of the one it replaced |

**How a run of this trainer reaches the policy class.** The run directory holds `final_model.safetensors`,
`config.yaml` and `config_full.yaml`. A job first writes `final_model.pt`. Every loader then builds the policy as
`Drive(env, **config["policy"])` from `load_checkpoint_config` or `load_checkpoint_architecture`, which add
`encoder_norm` and `shared_network` from `config_full.yaml`; `backbone_activation` and `fp32_heads` are reference
settings and are in `config.yaml` already. The weights are loaded strictly, so a run directory that lost its
`config_full.yaml` fails with missing `<encoder>.1.bias` keys instead of evaluating another network.
`fp8_emulation`, `fp8_gradient_format`, `fp8_kernels` and `fp8_scaling` in `config_full.yaml` (the trainer's FP8
emulation, whether parts of it ran on the FP8 tensor cores and with which scales, `src/policy/README.md`) are known
and not applied: they say how
the training computed, the model file holds the float32 weights either way, and every evaluation here runs them with
bf16 products, without the rounding the training and its rollouts had.

**Shared network (`extensions.shared_network: true`).** The trainer's model file holds the one backbone once, as
`actor_backbone.*`, with the metadata `design.shared_network: "true"`; `tools/convert_checkpoint.py to-pt` writes it
twice into `final_model.pt` (`critic_backbone.*` = `actor_backbone.*`), as the state_dict of such a policy holds it,
and `compare` reads the model file that way (so `ensure_pt_checkpoint.sh` keeps a current `.pt` file). A run
directory that lost its `config_full.yaml` then loads into a policy of two equal backbones, which computes the same
outputs.

**bf16 heads (`policy.fp32_heads: false`)** are a setting of the reference, so the policy class needs no change.
A Python self-play evaluation (`rl.py eval`) needs `train.tf32=True` for such a run: `rl.py` refuses a policy with
bf16 heads on a GPU under `train.tf32=false` (its rule: tf32 off means pure float32 products, which needs float32
heads), and an evaluation takes `train.tf32` from its own defaults, not from the run. The removed Python job passed
the override (`tests/spc/test_trainer_run_dirs.py` checks the hand-over); it changes no number, because under the
bf16 autocast such a policy has no float32 matrix product left. `spc_eval` reads the heads' design from the run. The
co-simulations run the policy on the CPU in float32 in any case.

## Checked

- The self-play benchmark `selfplay_fast` of one model gave byte-identical `episode_metrics.csv` and
  `evaluation_summary.json` from this copy and from the reference checkout (2026-11-21, run 1's model of epoch 4,950;
  with the Python job that was removed on 2026-11-23).
- **nuPlan Val14 of the reference's own run 85 (seed 1000), evaluated on the cluster with this folder's launchers
  from a copy of its checkpoint (`experiments/reference_runs/k_scaled_0085_1000` in the project folder): `overview.csv` is
  byte for byte the one of the reference's evaluation of 2026-11-19, and all 1,118 rows of `scenarios.csv` are
  equal, for the reactive challenge (CLS 0.9176055657612284) and the non-reactive one (0.8762581996476405).**
- `tests/spc/test_trainer_designs.py`: the policy class, built from the settings a run hands over, takes the
  parameters of the trainer's golden files (`tests/golden/policy/policy_small*.safetensors`, every design) under
  the trainer's state_dict names and reproduces their outputs bit for bit on the GPU model and torch version they
  were computed with. Those are the files the trainer's own kernels are tested against. For the shared network
  (`policy_small_*_bf16_heads_shared`) also: one backbone module, computed once, whose hidden tensor receives the
  sum of both heads' gradients; the trainer's model file goes through `to-pt` into the policy and the policy's
  state_dict back through `to-safetensors --shared-network` to the same bytes; a state_dict of two backbones is
  refused.
- `tests/spc/test_trainer_run_dirs.py`: the config hand-over, one evaluation end to end from an RMSNorm run
  directory and one from a shared-network run directory (its `.pt` file written by `ensure_pt_checkpoint.sh`), the
  tf32 hand-over of a run with bf16 heads, and the trainer's own `config.yaml` and
  `config_full.yaml` for its three designs (`tests/golden/config/`, files the C++ writer is tested to produce):
  every setting is one the reference has, with the reference's type and, apart from the design's own settings, its
  default (this found `train.adam_eps` written as `1e-08`, a string for PyYAML; fixed in the writer); `test_eval_only_copy.py`: every loaded module of the
  reference's packages comes from this folder and no module at all from another source checkout (it failed for
  `data_utils` before that package was copied: the cluster's environment has no editable install, the dev PC's
  has), `scripts/check_import_origin.py` finds a module of another checkout, training is refused;
  `test_ensure_pt_checkpoint.py`: the conversion step; `test_reference_cosim.py`: the reference's CARLA server put
  back from the reference checkout drives the golden route of `tests/golden/cosim` to its goldens' pedals within 1e-6
  (bit for bit with the export's math settings), and none of its modules can be imported from this folder;
  `tests/cosim/` (the files of `cosim/`): the CARLA agent against the two agents it replaced on a stand-in CARLA world,
  its imports (nothing of opengigaflow, Python 3.7's grammar, compiled by carla_garage's Python where it is
  installed), the server link's framing, command line, environment and recording, the golden route of
  `tests/golden/cosim` through the link into the real `spc_cosim_server` (CTest names it), whose pedals are the
  reference server's within 1e-7, and the nuPlan planner's messages, server lifecycle, map queries and pickled state; `test_site_scripts.py`: the site scripts refuse every
  place outside the project folder they are given (also through a link), take the real home from the user
  database, copy the city bins, `7_` does not run, and the two submit scripts call `sbatch` from this folder with
  the right dependencies (against a stand-in for `sbatch`). On the cluster these tests run against the real project
  folder.

## Build and test

```
export PYTHONDONTWRITEBYTECODE=1                    # the environment is another checkout's: write nothing into it
EVAL_PYTHON=<reference checkout>/.venv/bin/python   # any environment with torch, hydra-core, pandas, pytest
cd eval && $EVAL_PYTHON setup.py build_ext --inplace    # the binding, into opengigaflow/ocean/drive/ (not in git)
$EVAL_PYTHON -m pytest tests -q -p no:cacheprovider     # 3 need the nuPlan environment and are skipped
```
`tools/run_eval_tests.sh` does all of it (CTest `eval_python_tests`, part of the suite where the reference's `.venv`
exists; skipped only where there is no such interpreter). Always run Python with this folder as the working
directory or first on `PYTHONPATH`, and never import `opengigaflow` from elsewhere in the same environment: see the
first row of the table above. **Without `PYTHONDONTWRITEBYTECODE=1` Python writes a `.pyc` file next to every
source file it imports, also into the reference checkout** when that checkout serves a module (it happened once,
for `data_utils`, before that package was copied).

One evaluation by hand, on one GPU (with the two settings above):
```
cd eval && VENV=<reference checkout>/.venv bash scripts/ensure_pt_checkpoint.sh <run>/final_model.pt
$EVAL_PYTHON -m opengigaflow.rl eval selfplay_fast load_model_path=<run>/final_model.pt vec.num_envs=8 eval.num_agents=50 wandb=false
```
Results go to `<run>/eval/<benchmark>/<timestamp>/`. A run with bf16 heads on a GPU also needs `train.tf32=True`.

## On the cluster

Rules (CLAUDE.md and PLAN.md section 11): everything this project writes stays in the project folder
`/cephfs/home/bjaeger/self_play_cpp`; everything outside is only read. Eval jobs may be submitted for a full
training once it has finished.

- **Results on wandb:** every evaluation job that `submit_run_evals.sh` submits reports its own result as its
  last step (`REPORT_TO_WANDB=1`, `scripts/kesai/eval_then_report.sh`): the evaluation's headline number goes into
  the run's page as `final_eval/...` (`nuplan_reactive_CLS`, `nuplan_nonreactive_CLS`, `longest6_v2_DS`,
  `longest6_v1_DS`, `selfplay_km_per_infraction`), sent by `spc_wandb report` (no Python). **There is no report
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
- **Submit with `scripts/kesai/submit_eval.sh`** from a cluster checkout:
  `RUN_DIR=<absolute run directory> bash scripts/kesai/submit_eval.sh <script> -w <node> [-p low]`. It calls
  `sbatch` in this folder (the scripts' `PD`), which the jobs' log paths are relative to. **All evaluations of a
  run:** `RUN_DIR=<run> [AFTER_JOB=<training job id>] bash scripts/kesai/submit_run_evals.sh` submits nuPlan
  reactive and non-reactive, longest6 v2 and v1 and self-play at once, each behind the training job when one is
  named (it then starts only if the training ended successfully). They run side by side: each asks for a whole
  8-GPU node of `dev` and names none, four fit the partition's 32 GPUs per user, the fifth follows. What they
  share holds locks or is put in place by renaming (the `.pt` conversion, the binding's build, the city-bin
  copy, the CARLA map cache of the job home). Results go to
  `$RUN_DIR/eval/`, job logs to `experiments/logs/`, the binding's builds (one per Python version) into the package.
  The site scripts ask for a whole 8-GPU node. For a try-out on part of a node give the matching settings
  (`GPUS_PER_NODE=1 BENCHMARK=selfplay_fast`; nuPlan: `THREADS_PER_NODE`, which is 384 otherwise, and
  `LIMIT_TOTAL_SCENARIOS`; CARLA: `WORKERS`, `SEEDS`, `ROUTE_SUBSET`) and the resources on the command line:
  `2_` takes them as sbatch options (`--gres=gpu:1 --cpus-per-task=64 --mem=64G`). `3_` to `6_` carry
  `#SBATCH --exclusive`, which this Slurm (25.11) lets no option take back (`--oversubscribe` is refused) and which
  takes every CPU and GPU of the node: start those as a plain script inside a job of the wanted size, from this
  folder, `sbatch <options> --output=experiments/logs/%x_%j.out --error=experiments/logs/%x_%j.err
  --wrap="bash scripts/kesai/<script>"` (`--wrap` does not read the script's `#SBATCH` lines, and the wrapped line
  itself runs under `/bin/sh`, which is dash here: no `source`, no `[[`, so call `bash` in it). Never start two
  CARLA evaluations on one node at the same time without giving the second one its own `PORT_BASE` (22000): each
  looks for a free port range before its servers listen, so both take 12000, and the servers that come second
  die with "bind: Address already in use" (seen in the first try-outs; the whole-node jobs cannot meet).
- **What the jobs use and do not change** (`EXTERNAL_HOME`, the user's home): `PufferDrive/.venv` (the `.pt`
  conversion, the jobs' helper steps, the CARLA HTML report), the conda
  environments `carl_nuplan`, `carl`, `garage`, the checkouts `nuplan-devkit`,
  `CaRL`, `carla_garage_1`, `CARLA_0.9.10`, `CARLA_0.9.15`, `alpasim` (AlpaSim's checkout and its `.venv`), the fuse
  tools in `.cache/alpasim-fuse-tools`, and the data under `/cephfs/data` (nuPlan, NuRec: the AlpaSim scenes, their
  bins and images). `alpasim-training` is no longer used (it made the bins once; its held-out scene list is
  `cosim/alpasim_eval_405.txt` here).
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
  bytecode, points its Hydra output (`hydra.run.dir`) and its scene cache (`scenes.scene_cache`) into the run, turns
  its Prometheus file discovery off (`wizard.prometheus.file_sd_dir=null`: it would delete other runs' files older
  than 5 h in the checkout's `data/prometheus`), mounts AlpaSim's `src/` and `plugins/` and the scenes read-only in
  every container, refuses fuse tools that the wizard's own test does not call complete
  (`scripts/eval/alpasim_fuse_tools_ready.py`: its manifest and every file's SHA-256; with anything less the wizard
  downloads into the folder and leaves a lock file there) and missing images (it would import them); enroot's data
  and cache folders follow the job home. Left outside: the wizard's runtime folder
  `/tmp/alpasim-enroot-runtime-<job>` on the node, which it removes when the runtime shuts down. Not yet read back
  with `ceph.dir.rctime` after a job (no AlpaSim job of this project has run yet).
- Run 85's own results (the reference's three seeds, evaluated with older commits of this code) are in
  `/cephfs/home/bjaeger/PufferDrive/experiments/k_scaled_0085_<seed>/eval/`; `resources/carla` here is the map
  version (`carla_v21`) those used.
