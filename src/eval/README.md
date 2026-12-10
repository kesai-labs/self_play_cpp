# eval: the self-play evaluation in C++ (spc_eval)

The self-play benchmark of a trained run without Python: the port of the reference's `python -m opengigaflow.rl eval
<benchmark>` (PufferDrive at commit `c36636c5`: `rl.py eval` and `_run_eval_rollout`,
`ocean/evaluation_utils/evaluation_utils.py`, `utils.py reduce_environment_metrics`, `scripts/parallel_eval.py`) for
the benchmarks whose code path is self-play in gigaflow simulation (`selfplay`, `selfplay_fast` of
`src/eval/benchmark.yaml`, the reference's benchmark file, with its maps in `maps/`). It reads the run directory as the trainer wrote it
(`config.yaml`, `config_full.yaml`, `final_model.safetensors`; the settings through `config_load_run_settings`, which
reads a key that an older file lacks as the reference's design, `src/config/README.md`) and writes the results in the layout of the Python
path's tidied output (the reference's `scripts/eval/tidy_selfplay_eval.py`), which the wandb report reads, with the replay pages of the
failed episodes (`rl.py _render_eval_failures`, `eval_replay.py`, `viz.py`). The nuPlan, CARLA and AlpaSim evaluations
stay in Python (`eval/`).

| File | Port of | What it does |
|---|---|---|
| `eval_config.{hpp,cpp}` | the `eval:` section of `opengigaflow.yaml`; `load_benchmark_config`, `load_checkpoint_architecture`, `build_benchmark_args`, `_plan_benchmark_eval_workers`, `resolve_run_dir`; `parallel_eval.py plan_shards`; `rl.py eval`'s shard seed | `EvalConfig` (every key of the reference's section, its defaults), the benchmark file reader, `eval_setup`: the settings of one shard in the reference's order (header comment), the shard and worker plans |
| `eval_runner.{hpp,cpp}` | `rl.py _run_eval_rollout`, `load_policy`, `_render_eval_failures`; `ocean/torch.py pool_slot_counts`; `eval_replay.py EvalReplayCapture` | the loop on the GPU: env workers (`src/env/eval_pool.hpp`) -> float32 observations -> `policy_forward_inference_f32` -> `spc_eval_select_actions` (`src/gpu`) -> actions; the policy of the run for the benchmark's observation layout; the failure pass: the selected episodes played again by map and seed with replay capture, the policy's per-step outputs kept, a page per episode |
| `eval_replay.{hpp,cpp}` | `viz.py encode_interactive_replay`, `_pack_replay_binary`, `render_interactive_replay_zlib`, `build_gallery_index`; `eval_replay.py queue_replay`, `keep_observations_of_infracting_agents` | a replay's header and chunks, its zlib stream, the page (the viewer's HTML taken from `eval/opengigaflow/viz.py` at build time, `extract_viz_templates.cmake`; optionally with HTML after its `<body>`, the CARLA pages' score panel), the gallery index (optionally with links next to its title); also used by `src/cosim` for the CARLA runs' replays and pages |
| `eval_report.{hpp,cpp}` | `evaluation_utils._build_eval_report`, `_write_eval_reports`, `utils.reduce_environment_metrics`, `parse_render_filter_columns`, `select_render_rows`; `tidy_selfplay_eval.py` | `episode_metrics.csv` as pandas writes it, `evaluation_summary.json` as `json.dump(indent=2)` writes it (numpy's pairwise sums, Python's float repr), the render filter, `selected_failures.csv` and `failure_episodes.csv` as the tidy step folds them, the results folder |
| `../app/eval_main.cpp` | `parallel_eval.py` + `rl.py eval` + `tidy_selfplay_eval.py` | `spc_eval`: the command line, MPI ranks as shards, each rank's failure pass, the episodes and re-runs gathered on rank 0, the results |

Below it: `sim/sim_api.h` "Eval mode" (the simulator's eval mode, `vec_per_episode_log`, the replay capture),
`src/env/eval_worker.hpp` (drive.py's eval branches, re-runs by map and seed, the capture of an episode's frames),
`src/env/eval_pool.hpp` (the worker threads), `src/gpu/kernels/eval_actions.cu` (the mean and mode actions; the
replay's class, entropy and probabilities; the pool winners), `SpcObsBlock::rows_f32` (float32 observations into the
encoders).

## Results

```
<run>/<eval.output_dir_name>/<benchmark>[_<eval.output_name>]/<eval.output_subdir or YYYYmmdd-HHMMSS>/
    evaluation_summary.json                  the headline numbers (the wandb report reads km per infraction here)
    details/episode_metrics.csv              one row per episode
    details/resolved_benchmark.yaml          the settings of the evaluation
    details/selected_failures.csv            with eval.render_filter: each shard's selected episodes ("shard" first),
                                             at most eval.max_rendered_failures of them
    details/failure_episodes.csv             their re-runs, with has_replay and replay_path (the page)
    obs_html/<map>__seed_<seed>__episode_<id>.html, obs_html/index.html   the pages and their gallery
```

The failure pass (`eval.render_filter`, the reference's job passes `all_infractions`): each rank selects the episodes
of its shard with a filter column above zero (the first `eval.max_rendered_failures`, in episode order), plays them
again by map and episode seed and writes a page for each; rank 0 writes the tables and the gallery.
`eval.max_rendered_failures` is 10 here (20 until 2026-12-10) and `null` (every episode) in the reference, since a
weak policy's pages filled the cluster's home quota on 2026-11-26 (6,613 failed episodes, 1.31 TiB; the full runs
before had at most 23 on a shard). `null` restores the reference's behaviour. The two failure tables list the rendered episodes only;
`episode_metrics.csv` and `evaluation_summary.json` count every episode, and each rank prints how many the filter
selected and how many it played again. With `eval.capture_observations`
(the job's default) a page also holds every agent's observations and the pool winners (about 600 MB a page for 9,000
steps; `eval.capture_observations_agents infracting` keeps those of the agents with an infraction only); then at most
`eval.observation_replay_wave_size` scenarios run at a time, one per worker with `max_agents_per_env` rows, and their
policy history takes about 1.5 GB per scenario of host memory. The policy's batch is padded to the benchmark's, so a
re-run repeats its episode bit for bit; `spc_eval` checks that and prints how many did.

## Running it

```
# from any directory: src/eval/benchmark.yaml and maps/ resolve against the repository (or runtime.resource_root)
spc_eval selfplay load_model_path=<run>/final_model.safetensors vec.num_envs=60 eval.output_name=<run name>
srun --mpi=pmix --cpu-bind=none -n 8 --cpus-per-task=60 --gres=gpu:8 spc_eval selfplay ...   # 8 shards
```

On the cluster `eval/scripts/kesai/2_eval_selfplay.sh` runs it (`scripts/slurm/eval_selfplay_cpp.sh`). The reference's
Python job (`eval_selfplay.sh`, `parallel_eval.py`, `tidy_selfplay_eval.py`) was removed from `eval/` on 2026-11-23,
after `spc_eval` matched it on the full benchmark of two runs (PLAN.md section 10; git history, commit a898fc9).
Settings are the reference's
(`eval.*`, `env.*`, `num_scenarios`, `vec.num_envs`, ...), plus two of this program: `vec.batch_size` (auto: all of a
rank's workers step together, the reference's loop; a divisor lets the GPU serve one batch while the others simulate)
and `runtime.pin_workers` (auto: pin when the rank was bound to its GPU's socket, as the trainer does).

## What holds (tests in `tests/eval/`, `tests/env/test_eval_trace_parity.cpp`, `tests/gpu/test_eval_actions.cpp`)

- **The scenarios are the reference's:** for the same settings every worker gets the reference's window, seeds and
  maps; the episodes come in the reference's order. The env side is bit-identical to the reference's eval loop for
  equal actions (`test_eval_trace_parity`: every stream at every step, every value of every episode summary).
- **The configuration is the reference's:** `EvalConfig` has the keys and defaults of the YAML; `eval_setup` gives the
  workers exactly the env kwargs the reference's eval gave them (`test_eval_config`, against the trace goldens).
- **The reports are the reference's:** for the same episodes `episode_metrics.csv` and `evaluation_summary.json` are
  byte-identical (`test_eval_report`), and so is the reading of the wandb report (`final_eval/selfplay_km_per_infraction`
  = `avg_distance_per_infraction` / 1000).
- **The actions are PyTorch's, up to rare bf16 flips:** the mean and mode selection is bit-identical to PyTorch's
  (`test_eval_actions`; the 12-class dot product of the mean must be one bf16 tensor-core instruction, as cuBLAS
  computes it). The policy's forward pass on float32 rows equals PyTorch eager's bit for bit on a tiled 15,360-row
  batch; on a real one 24 of 15,360 rows' logits differ (the reference runs the ego and context encoders as dense
  layers with PyTorch's LayerNorm). At 512 and 1,024 rows cuBLAS (13.0 here, 13.1 in PyTorch's wheel) picks other
  kernels than PyTorch's and more values differ.
- **The reference's own evaluation is further from eager PyTorch than that:** its default `torch.compile` changes the
  logits of every row and the actions of 2,874 of 15,360 rows of the same batch. Trajectories of chaotic scenarios
  part within a few hundred steps either way, so the two evaluations agree statistically, not bit for bit (PLAN.md
  section 10, 2026-11-23).
- **The pages are the reference's:** for the same frames a replay's header and every chunk are the reference's bytes,
  the page and the gallery index the reference's files (`test_eval_replay`, against `replay_rerun.txt` and the
  reference's page and gallery); the failure tables and the gallery are those of the reference's tidy step over two
  shards of the trace episodes (`test_eval_report`, cell for cell: pandas' parser keeps about 16 decimals of a number,
  so the reference's tables differ from these in the last digits of small values). The policy's outputs on a page:
  the class probabilities and the argmax class bit for bit as PyTorch's (`torch.softmax` outside the autocast), the
  entropy to 1e-4 of PyTorch's (whose eager and compiled values differ by as much; `test_eval_actions`), the pool
  winners as a plain double-precision model of `pool_slot_counts` wherever no two slots are within 1e-4 of a
  feature's maximum (`test_eval_runner`; the reference computes them with TF32 products when `train.tf32` is on).
  A re-run repeats the benchmark's episode bit for bit, with and without observations (`test_eval_runner`).
- **A CaRL-reward run** (`env.reward_mode carl`, `sim/README.md`) is evaluated like any other: the benchmark's env
  keeps the run's reward mode, so its rows carry the value head's own columns and the policy loads with the run's
  extra weight; the episodes are the benchmark's scenarios, and each reports the evaluation's keys and the four
  `carl/*_share` keys, also in `details/episode_metrics.csv` (`a_run_trained_with_the_carl_reward_is_evaluated`).
- **A run with `env.human_pose_reward`** (`sim/README.md`, "The human's pose in log replay") likewise: the benchmark's
  env keeps the option, its rows end in the value head's seven columns (or one), all 0 because a self-play agent has
  no log, and the policy loads with the run's extra weight. Each episode's log has 46 keys, of which the option's two
  and the CaRL mode's four in front of them are "no metric" (empty in `details/episode_metrics.csv`)
  (`a_run_trained_with_the_human_pose_reward_is_evaluated`).

## Not ported

- `eval.render_scenarios` (pages of every scenario) and `eval.failure_replay_csv` (pages from an earlier evaluation's
  CSV); `spc_eval` refuses them. `eval.keep_zlib_replays` has no effect: the pages are written directly, and the
  reference's tidy step deletes the `.replay.zlib` files of rendered pages anyway (so `replay_path` names the page).
- Replay simulation (the `womd_*` and `nuplan_*` benchmarks), `eval_training_render`, `action_selection: sample`.
- The wandb report: `eval/scripts/kesai/report_run_evals.sh` (`spc_wandb report`, `src/wandb/README.md`) reads
  `evaluation_summary.json` from the results folder as it did for the Python evaluation.

## Regenerating the goldens

The committed goldens of `tests/golden/eval/` are the reference's, recorded by `tools/export_eval_goldens.py` until
2026-11-25 (git history): `trace` (the eval traces and the reference's reports of them), `actions` (PyTorch's mean and
mode actions and the replay outputs), `numbers` (Python's repr and numpy's sums), `replay` (a re-run with the
reference's capture, the page and the gallery), `tidy` (the tidy step's failure tables and gallery). After a
deliberate change of what the evaluation computes, `tools/regenerate_goldens.sh test_eval` writes
them from this repository's code (`tests/golden/README.md`): `test_eval_config` the traces' setup lines,
`test_eval_trace_parity` their steps and episodes, `test_eval_report` the reports and the tidy tables and gallery,
`test_eval_replay` the re-run's summaries, replay checksums, page and gallery, and `test_eval_actions` the action
and replay outputs (one result for PyTorch's eager and compiled names). `numbers.txt` stays: it is Python's and
numpy's. Paths under the checkout are written as `${REPO_ROOT}/...`, which the tests read as this checkout's.
