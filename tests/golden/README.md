# tests/golden

The files the tests compare this repository's results with. The committed ones were recorded from the reference
(PufferDrive at commit `c36636c5`: its Python simulator binding, PyTorch policy, evaluation and co-simulation code) by
Python exporters that went on 2026-11-25 (`tools/export_*_goldens.py`, git history), or come from third-party
libraries, or are recorded and synthetic inputs. So a passing test says "equal to the reference" (or to the library).

## Regenerating

After a deliberate change of what the code computes, the goldens that hold this repository's outputs are written
anew from its own code:

```
tools/regenerate_goldens.sh [<ctest name regex>]     # on the dev PC under a memory cap, see the script's header
```

Every test with the CTest label `golden` has a golden update mode (`SPC_UPDATE_GOLDENS=1`,
`test::updating_goldens()` and `test::write_golden_file()` in `tests/harness/test_harness.hpp`; in Python
`os.environ.get("SPC_UPDATE_GOLDENS") == "1"`): it first writes its files from what the code computes, in their
format and keeping the inputs they hold, then compares as usual. The script runs those tests in that mode, then the
suite normally, and lists the changed files. Review the diff like code: it is the change in behaviour. A regenerated
golden pins this repository's earlier results, no longer the reference's; for the simulator traces that is a
departure from the reference, which needs the user's decision (AGENTS.md section 3, the simulator's rule).

On unchanged code an update run rewrites every file byte for byte (checked 2026-11-26 family by family), except:
- comment lines and provenance keys that named the exporter now name the writing test;
- values a test compares with a tolerance against what the reference's Python computed: the tidy tables'
  numbers (pandas re-read them, last digits) and the entropies of `eval_actions.safetensors` (up to 4e-6), whose
  metadata also changes from PyTorch's to the writer's;
- the network's outputs in `policy/` and the co-sims' `policy_*.safetensors`, which are PyTorch's (measured
  2026-11-26 on the RTX 5090, a first regeneration against the committed files): with the reference's fused encoders
  logits bit-identical and one row's value off (as the parity tests' comments say), with PyTorch's module encoders
  (the second design's files) outputs up to a few bf16 steps off (0.02 at most); gradients and optimizer steps as
  far as those outputs; the advantages, learning rates and gradient norms identical; the loss gradients and the CPU
  network's outputs within 1e-4 relative; a `gpu_name` and an `outputs_written_by` (or `written_by`) metadata entry
  added. A second update run then changes nothing.

The Python goldens are written by the CTest `eval_python_tests`, which needs `toolchain/python`
(`tools/setup_toolchain.sh python`); the two `page_data.json` tests also need pyarrow, which that environment does not
pin, so they skip there (any interpreter with the packages runs them: `tools/run_eval_tests.sh <python>`).

Kinds of file:
- **written**: this repository's outputs on fixed inputs; the named test writes them in the update mode.
- **input**: recorded (CARLA, nuPlan, AlpaSim, a training run) or synthetic inputs, weights, maps, and the recorded
  policy outputs that stand in for the network in the co-simulation tests; never written.
- **fixed reference**: made by a third-party library whose behaviour the code ports (numpy, torch's float16
  conversion and optimizer, PyYAML, TensorBoard, CPython, a safetensors converter). Never written by this code: the
  tests measure this code against them, and a rewrite would leave them nothing to check. (The network's outputs are
  not among them: since 2026-11-26 `policy/` and the co-sims' `policy_*.safetensors` are written like everything
  else; the committed values are still PyTorch's.)

## The files

| Folder | Files | Kind | Read by | Written by |
|---|---|---|---|---|
| `config/<design>/` | `config.yaml`, `config_full.yaml` of the defaults (`default_design`, the best configuration since 2026-12-01) and of four designs from the reference's | written | `test_trainer_config`, `test_wandb_run_data`, `tools/make_wandb_golden.py` | `test_trainer_config` |
| `wandb/` | `<design>.config.json` | written (PyYAML's reading of `config/`) | `test_wandb_run_data`, `eval/tests/spc/test_wandb_config_golden.py` | `eval_python_tests` (`tools/make_wandb_golden.py`) |
| `io/` | `converter_all_dtypes.safetensors`, `tensorboard_scalars.tfevents` | fixed reference (Python's converter, TensorBoard's writer) | `test_safetensors_golden`, `test_tensorboard_golden` | — |
| `sim/` | `trace_carla8_*.txt` (5 cases) | written: the recv and metric lines; the other lines are the case's inputs | `test_env_trace_parity` | `test_env_trace_parity` (the drive-worker run) |
| `sim/` | `trace_default_maps128.txt`, `trace_default_scenario_end.txt` | as above | `test_env_trace_parity_maps128` | `test_env_trace_parity_maps128` |
| `sim/` | `env_yaml_defaults.txt` | written: `SimEnvConfig`'s defaults in declaration order (until 2026-11-26 the reference YAML's env section) | `test_sim_api` | `test_sim_api` |
| `sim/` | `numpy_rng_vectors.txt`, `float16_vectors.txt` | fixed reference (numpy 2.5.1, torch's float16 conversion) | `test_numpy_rng`, `test_float16` | — |
| `eval/` | `trace_selfplay_small.txt`, `trace_selfplay_offset_capped.txt` | inputs (case, benchmark, overrides, benchmark_env, scenario_offset, total_steps, action_seed); written: the setup lines (num_scenarios, seeds, workers, env, window) and the outputs (agents_per_batch, reset, steps, episodes) | `test_eval_trace_parity`, `test_eval_config`, `test_eval_report`, `test_eval_replay`, `test_eval_runner` | setup: `test_eval_config`; outputs: `test_eval_trace_parity` |
| `eval/` | `selfplay_*_episode_metrics.csv`, `selfplay_*_evaluation_summary.json` | written | `test_eval_report` | `test_eval_report` |
| `eval/` | `tidy_selected_failures.csv`, `tidy_failure_episodes.csv`, `tidy_gallery/index.html` | written (the tables compared to 1e-16 + 1e-14) | `test_eval_report` | `test_eval_report` |
| `eval/` | `numbers.txt` | fixed reference (Python's `repr`, numpy's sums) | `test_eval_report` | — |
| `eval/` | `replay_rerun.txt` | inputs (trace, workers, total_steps, seeds, pairs); written: the episode lines | `test_eval_replay` | `test_eval_replay` |
| `eval/` | `replay_page_tiny.html`, `replay_gallery/index.html` | written | `test_eval_replay`, `test_eval_runner` | `test_eval_replay` |
| `eval/` | `eval_actions.safetensors` | inputs (logits, action table); written: the actions, probabilities, classes and entropies (one result under PyTorch's eager and compiled names) | `test_eval_actions`, `test_eval_runner` | `test_eval_actions` |
| `policy/` | `policy_small*.safetensors` (8 designs) | inputs: the parameters, observations, the minibatch (`ppo/actions`, `old_*`, `advantages`, `returns`), the gradients of the optimizer's later steps (`opt/grad_step*`), the GAE inputs, and outside `policy_small` the reference's loss gradients and statistics (`ppo/grad_*`, `ppo/loss_stats`), from which the backward check starts; written: the forward outputs (`infer/*`, `train/*`) and one backward pass (`grad/*`), in `policy_small` also the loss (`ppo/loss_stats`, `ppo/grad_*`), the minibatch gradient (`grad/*`), the optimizer's steps (`opt/step*`, `opt/grad_norms`, `opt/learning_rates`) and the advantages (`gae/advantages`), in the shared files `ppo/grad_group_norms` | `test_policy_parity`, `test_fp8_emulation`, `test_ppo_update`, `test_ppo_kernels` | `test_policy_parity` (forward, backward), then `test_ppo_update` (loss, minibatch gradient, optimizer, group norms), `test_ppo_kernels` (advantages) |
| `gpu/` | `muon_torch.safetensors` | fixed reference (torch.optim.Muon of PyTorch 2.12 on an RTX 5090: three matrices, wide, tall and square, three steps each, and the first step's Nesterov and orthogonalised updates) | `test_muon` | — (`tools/make_muon_golden.py`, with the reference checkout's PyTorch) |
| `cosim/` | `lb1_expected.txt`, `lb1_telemetry.csv`, `lb1_replay.txt` | written (the uncompared `controller_stats` and `world_log_meta` lines stay as recorded) | `test_cosim_shadow` | `test_cosim_shadow` |
| `cosim/` | `lb1_stream.jsonl`, `lb1_expected.safetensors`, `run_reference/`, `run_shared/` | input (the route's messages, the recorded policy outputs, the runs) | `test_cosim_shadow`, `test_cosim_policy`, `eval/tests/cosim/test_server_link.py` | — |
| `cosim/` | `policy_reference.safetensors`, `policy_shared.safetensors` | input: `obs_rows`; written: the CPU network's outputs (logits, value, entropy, probabilities, action and its index, the slot encoders' pool counts) | `test_cosim_policy` | `test_cosim_policy` |
| `cosim/` | `pages_expected.txt` (`pages_input/`: input) | written | `test_cosim_pages` | `test_cosim_pages` |
| `cosim/` | `carla_agent_messages.json` | written | `eval/tests/cosim/test_carla_agent.py` | `eval_python_tests` (that test, per case) |
| `nuplan/` | `<token>.expected.txt` (3 scenarios) | written | `test_nuplan_planner` | `test_nuplan_planner` |
| `nuplan/` | `<token>.messages.jsonl.gz`, `<token>.expected.safetensors`, the city bin, `scenarios.txt` | input (messages, recorded policy outputs, map) | `test_nuplan_planner` | — |
| `nuplan/` | `pages_expected.txt`; `pages_input/obs_html/page_data.json` (the rest of `pages_input/`: input) | written | `test_nuplan_pages`; `eval/tests/spc/test_nuplan_page_data.py` | `test_nuplan_pages`; `eval_python_tests` (needs pyarrow) |
| `alpasim/` | NuRec bins, `run/`, `scene_manifest.jsonl`, `camera_config.yaml`, `results_input.json`, `results_summary.json`, `selection_list.txt` (the goldens of alpasim-training `3b8a0b0`'s teacher, `<scene>.inputs.jsonl.gz`, `.expected.safetensors` and `.expected.txt` and `scenes.txt`, went with that teacher on 2026-12-15) | input | the AlpaSim tests; the bins also `tests/replay` | — |
| `alpasim/` | `results_expected.txt`, `selection_expected.txt`, the `official_score` line of `results_scalars.txt` | written | `test_alpasim_eval` | `test_alpasim_eval` |
| `alpasim/` | the `yaml_float` lines of `results_scalars.txt`; `python_numeric.txt` | fixed reference (PyYAML; CPython's `math.hypot`, `math.dist`, numpy's `arange`) | `test_alpasim_eval`, `test_alpasim_bridge` | — |
| `alpasim/` | `pages_expected.txt`; `pages_input/obs_html/page_data.json` (the rest of `pages_input/`: input) | written | `test_alpasim_pages`; `eval/tests/spc/test_alpasim_page_data.py` | `test_alpasim_pages`; `eval_python_tests` (needs pyarrow) |
| `alpasim_route/` | `<scene>.expected.txt` (4 rollouts: per drive the command, the goals, the CRC32s of the shadow env's writes and of the observation row; the replay files' CRC32s) | written; the committed ones are the reference's (alpasim-training `2469b83`'s teacher on the CPU, `tools/make_alpasim_route_goldens.py`), which this code reproduces byte for byte | `test_alpasim_driver`, `test_alpasim_service`, `test_alpasim_grpc`, the tool `alpasim_trace_probe` | `test_alpasim_driver` |
| `alpasim_route/` | `<scene>.trace.jsonl.gz` (what AlpaSim's runtime sent the driver in a rollout of the released weights' evaluation, and the commands that driver returned; `tools/alpasim_asl_trace.py` from its `rollout.asl`), `<scene>.expected.safetensors` (the reference's policy outputs, which stand in for the network), the scenes' NuRec bins (the stop-mark build), `scene_manifest.jsonl`, `scenes.txt` | input | the AlpaSim tests | — (`tools/alpasim_asl_trace.py`, `tools/make_alpasim_route_goldens.py`) |
| `alpasim_route/` | `<scene>.takeover.txt` (the takeover's fit on the rollout's poses); `python_numeric.txt` (379 cases: `unwrap`, the route goals, the goal write, the pose fit with numpy's and the exact rational solution, the takeover state) | fixed reference (alpasim-training `2469b83`'s `motion_from_poses`, `takeover_state` and `RouteGoals`, its `ShadowScene`'s goal arithmetic, numpy's `polyfit` and `unwrap`) | `test_alpasim_driver`; `test_alpasim_bridge` | — (`tools/make_alpasim_route_goldens.py`; `--numeric-only` for `python_numeric.txt` alone) |

Order of the writers (CTest `DEPENDS`): `test_trainer_config` before `eval_python_tests`, which comes before
`test_nuplan_pages` and `test_alpasim_pages`; `test_eval_config` before `test_eval_trace_parity`, which comes before
`test_eval_report` and `test_eval_replay`; `test_policy_parity` before `test_ppo_update` (the loss starts from the
forward outputs, and `policy_small`'s gradient is then the minibatch's). In the update mode a policy test checks
against the files as they are when it runs; the normal run after it checks everything against the final files.

Production-size goldens of the policy tests lived in `tests/golden_large/` (outside git) until 2026-11-25; nothing
reads them any more (AGENTS.md section 2.2).
