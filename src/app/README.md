# app: executables

- `spc_train` (`main.cpp`): the trainer. `spc_train [train] [--config file.yaml]... [section.key=value]...`
  Environment: `SPC_RESOURCE_ROOT` (directory that a relative `env.map_dir` is resolved against; the reference
  checkout), `SPC_NUMA_BIND=0` (no NUMA binding), `SPC_COMM_GPU_REDUCE`, `SPC_MPI_INIT_TIMEOUT_SECONDS` (see
  `src/comm/README.md`). SIGINT or SIGTERM ends the run after the current epoch with a checkpoint.
- `spc_bench` (`bench_update.cpp`): stage-by-stage GPU timing of the update and of the inference pass on synthetic
  data. `spc_bench [minibatch_rows] [chunk_rows] [inference_rows] [repeats] [design]`, design = `reference`
  (default), `relu`, `rms`, `second` (the second network design: ReLU trunk and RMSNorm encoders),
  `second_bf16_heads` (the second design with `policy.fp32_heads=false`) or `second_bf16_heads_shared` (that with
  `extensions.shared_network=true`: one backbone for actor and critic). The stage
  table runs the stages one by one; the `inference of ... rows` line below it is the real, overlapped inference
  pass.

- `spc_wandb` (`wandb_main.cpp`): uploads a run folder to a Weights & Biases server: `spc_wandb check`,
  `spc_wandb upload <run folder>`, `spc_wandb follow <run folder>`, `spc_wandb config <run folder>`. The trainer
  starts `spc_wandb follow` itself when `wandb=true` (it looks for the program next to `spc_train`, or at
  `SPC_WANDB_PROGRAM`); the trainer never talks to the network. Needs `WANDB_BASE_URL`, `WANDB_ENTITY` and a key
  (`WANDB_API_KEY`, `WANDB_API_KEY_FILE` or the netrc file); `tools/wandb_env.sh` sets this project's. Everything
  else: `src/wandb/README.md`. Needs no GPU module and is built in every preset.

Cluster (see the headers of the scripts): `tools/cluster_build_test.sbatch` (build, whole suite, benchmark),
`tools/cluster_bench.sbatch "<spc_bench arguments>"...`, `tools/cluster_train.sbatch <overrides>` (one rank per
GPU, one or two nodes; add `wandb=true wandb_project=self_play_cpp` to upload the run),
`tools/cluster_wandb_follow.sbatch <project> <group> <run folder>...` (uploaders for trainings that run without
`wandb=true`, as one small job).

Example (dev PC, 32 GB GPU):

    SPC_RESOURCE_ROOT=/home/jaeger/ordnung/internal/PufferDrive \
    systemd-run --user --scope -p MemoryMax=24G -p MemorySwapMax=0 \
    build/release/src/app/spc_train vec.num_envs=16 train.minibatch_size=65536 train.max_minibatch_size=65536 \
        train.data_dir=runs/example run_name=example tb=true
