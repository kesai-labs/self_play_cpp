# app: executables

- `spc_train` (`main.cpp`): the trainer. `spc_train [train] [--config file.yaml]... [section.key=value]...`
  Environment: `SPC_RESOURCE_ROOT` (directory that a relative `env.map_dir` is resolved against; unset: this
  repository, whose `maps/` holds the default training set, `maps/README.md`), `SPC_NUMA_BIND=0` (no NUMA binding), `SPC_COMM_GPU_REDUCE`, `SPC_MPI_INIT_TIMEOUT_SECONDS` (see
  `src/comm/README.md`). SIGINT or SIGTERM ends the run after the current epoch with a checkpoint.
- `spc_bench` (`bench_update.cpp`): stage-by-stage GPU timing of the update and of the inference pass on synthetic
  data. `spc_bench [minibatch_rows] [chunk_rows] [inference_rows] [repeats] [design] [fp8] [optimizer] [occupancy]`;
  the defaults of design, fp8 and optimizer are the trainer's (since 2026-12-01; before they were
  `reference disabled adamw`).
  design = `reference`, `relu`, `rms`, `second` (the second network design: ReLU trunk and RMSNorm encoders),
  `second_bf16_heads` (the second design with `policy.fp32_heads=false`) or `second_bf16_heads_shared` (that with
  `extensions.shared_network=true`: one backbone for actor and critic; the default). fp8 = `disabled` (the default
  for the designs with float32 heads), `emulated`, `native` (the default for the designs with bf16 heads),
  `native_tensor` or `nvfp4`: the FP8 emulation (`fp8_emulation=all`), its native products
  (`fp8_kernels=native`, with the trainer's default scales `fp8_scaling=tensor_sticky`), the native products
  with `fp8_scaling=tensor` (the emulation's numbers) or the NVFP4 trunk (`fp8_scaling=nvfp4`, shared design
  only); the options come from `trainer_fp8_options`, so the benchmark times what a training with these settings
  runs. optimizer = `muon` (the default: the trainer's Muon and AdamW, the stage "optimizer step: muon") or
  `adamw` (AdamW for every parameter, the reference's update, which the trainer no longer runs). occupancy =
  `real` (the default since commit c8c1548: the synthetic rows have about the valid slots of real rows, lanes
  34.8 of 35, boundaries 30.0 of 30, partners 17.1 of 20, traffic controls 3.5 of 4) or `half` (every count
  uniform from none to all, the benchmark's rows before that commit; older numbers in the READMEs are on those).
  MFU counts as the trainer does: the products the model requires, with the valid slots of the benchmark's own
  rows (the line "true model FLOPs" prints them; `PolicyFlops` in `policy/policy.hpp`, root `README.md` section
  5), native products against the FP8 peak. The stage
  table runs the stages one by one; the `inference of ... rows` line below it is the real, overlapped inference
  pass. `spc_bench peak [seconds]` repeats the bf16 and FP8 peak measurements; `spc_bench fp8 [rows] [repeats]`
  (`bench_fp8.cpp`) times the trunk's weight gradients as bf16, native FP8 and cuBLASLt FP8 (the gate of the native
  FP8 plan, PLAN.md 2026-11-23).

- `spc_eval` (`eval_main.cpp`): the self-play evaluation of a trained run, without Python:
  `spc_eval <benchmark> load_model_path=<run>/final_model.safetensors [section.key=value]...`, from any working
  directory (the benchmark file `src/eval/benchmark.yaml` and its maps resolve against the repository, or
  `runtime.resource_root`). One MPI rank per GPU (`srun --mpi=pmix`), each a shard of the benchmark as the
  reference's `parallel_eval.py` plans it; with `eval.render_filter` each rank then writes the replay pages of its
  shard's failed episodes (the first 10, `eval.max_rendered_failures`); rank 0 writes the results into the run.
  `src/eval/README.md`.
- `spc_wandb` (`wandb_main.cpp`): uploads a run folder to a Weights & Biases server: `spc_wandb check`,
  `spc_wandb upload <run folder>`, `spc_wandb follow <run folder>`, `spc_wandb config <run folder>`. The trainer
  starts `spc_wandb follow` itself when `wandb=true` (it looks for the program next to `spc_train`, or at
  `SPC_WANDB_PROGRAM`); the trainer never talks to the network. Needs `WANDB_BASE_URL`, `WANDB_ENTITY` and a key
  (`WANDB_API_KEY`, `WANDB_API_KEY_FILE` or the netrc file); `tools/wandb_env.sh` sets this project's. Everything
  else: `src/wandb/README.md`. Needs no GPU module and is built in every preset.
- `spc_cosim_server` (`cosim_server_main.cpp`): the CARLA leaderboard agents' policy server, one per route,
  started by the agents (`spc_cosim_server --checkpoint <model> --socket-fd <fd> --route-tag <tag>`;
  `--print-settings`). CPU only. `src/cosim/README.md`.
- `spc_nuplan_server` (`nuplan_server_main.cpp`): the nuPlan planner's server, one per scenario, started by the thin
  planner in nuplan-devkit (`spc_nuplan_server --checkpoint <model> --socket-fd <fd> --scenario-tag <token>`;
  `--check-settings <json>`). CPU only. `src/cosim/README.md`, section "nuPlan".
- `spc_cosim_pages` (`cosim_pages_main.cpp`): the replay pages and gallery of a co-simulation run: a CARLA longest6
  run (`spc_cosim_pages <run dir> [--routes <xml>] [--select failures|all] [--workers <n>]`) or a nuPlan run
  (`spc_cosim_pages --nuplan <group dir> [--max-score <x>] [--metric <column>]... [--tokens <token>...] [--prune]
  [--workers <n>]`, after `eval/scripts/eval/nuplan_page_data.py`). `src/cosim/README.md`.
- `spc_replay_pack` (`replay_pack_main.cpp`): the scenario store of log-replay training. `spc_replay_pack pack
  --output <store dir> [--nuplan <dir> --nuplan-city <dir> --nuplan-city-source-ids <dir>] [--nurec <dir>]
  [--stride 3] [--frames 67] [--threads <n>] [--limit <n>]` packs converted scenarios, `spc_replay_pack check
  <store dir>` checks a store directory completely (run it after copying one), `spc_replay_pack info <store dir>`
  prints its tables. Host only, no GPU. `src/replay/README.md`.

Cluster (see the headers of the scripts): `tools/cluster_build_test.sbatch` (build, whole suite, benchmark),
`tools/cluster_bench.sbatch "<spc_bench arguments>"...`, `tools/cluster_train.sbatch <overrides>` (one rank per
GPU, one or two nodes; with `wandb=true wandb_project=self_play_cpp`, which every full run gets, the trainer
uploads the run itself: there are no wandb jobs, `src/wandb/README.md`).

Example (dev PC, 32 GB GPU):

    systemd-run --user --scope -p MemoryMax=24G -p MemorySwapMax=0 \
    build/release/src/app/spc_train vec.num_envs=16 train.minibatch_size=65536 train.max_minibatch_size=65536 \
        extensions.log_replay=false train.data_dir=experiments/example run_name=example tb=true

(`extensions.log_replay=false`: the defaults train with log replay since 2026-12-07, whose store is on the cluster
only, README.md section 2.3)
