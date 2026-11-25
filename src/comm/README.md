# comm: reductions between the ranks of a multi-GPU run

One process per GPU ("rank"), started by `mpirun -n <gpus>` or `srun --mpi=pmix`. `comm.hpp` is the interface.

| File | Backend |
|---|---|
| `comm_single.cpp` | One rank; every reduction is the identity. Target `spc_comm_single` (tests link it). |
| `comm_mpi_nccl.cpp` | MPI (C API) for rank numbering, the NCCL id broadcast and small host reductions; NCCL all-reduce for GPU buffers. Target `spc_comm` when MPI and NCCL are found (`mpi_nccl.cmake`), else `spc_comm` is the single-rank backend. `comm_gather_bytes` (MPI_Gatherv) collects the evaluation's episodes on rank 0. |

## Things to know
- A process started without a launcher never touches MPI and is a single rank. With a launcher, a watchdog ends the
  process with exit code 75 when `MPI_Init` does not return within `SPC_MPI_INIT_TIMEOUT_SECONDS` (default 120):
  Open MPI start-up can hang on port collisions. Job scripts should retry on 75.
- `SPC_COMM_GPU_REDUCE=host` reduces GPU buffers through MPI on the host and lets ranks share a GPU. It exists to
  test the multi-rank logic on a single-GPU machine: `SPC_COMM_GPU_REDUCE=host mpirun -n 2 spc_train ...`.
- Rank i of a node uses GPU i (when the launcher shows each task one GPU, that GPU).
- Ranks must hold bit-identical parameters at all times: each applies the same all-reduced gradient with the same
  kernels. The trainer checks this after initialisation and after every epoch (`check_ranks_in_sync` in
  `src/ppo/trainer.cpp`) and ends the run when a checksum differs.
- Tests: `tests/ppo/test_multi_rank.cpp` runs two ranks under `mpirun` on one GPU with host reduction. The NCCL
  path needs one GPU per rank and is exercised on the cluster (`tools/cluster_train.sbatch`; NCCL's network
  settings for that cluster are set there).
- The cluster needs `srun --mpi=pmix` (no default MPI plugin is configured there).
- Every NCCL call of a communicator runs on a stream of the backend's own, ordered against the trainer's stream by
  events: `comm_allreduce_sum_device_f32_start` enqueues an all-reduce that then runs beside whatever the trainer's
  stream computes next, `comm_allreduce_join` makes the trainer's stream wait for all started ones. The plain
  `comm_allreduce_sum_device_*` calls are start + join. The PPO update uses this to reduce the gradients that are
  final early in an optimizer step's last backward pass while the rest of that pass computes
  (`runtime.overlap_gradient_allreduce`): with two networks the actor's while the critic's passes compute (0.9 ms
  per optimizer step on 7 GPUs), with a shared network the trunk's and the heads' while the encoders' backward pass
  computes (`GradientsFinal` in `policy.hpp`; two ranks on RTX PRO 6000s, jobs 7774 and 7778 of 2026-11-24: the
  stage "optimizer step", which waits for the reduction, 0.95 to 1.12 ms -> 0.44 ms per step, the encoders'
  backward pass 0.15 ms longer beside it).
  NCCL sums a buffer in an order that depends on how it is split into calls, so a run with the overlap and one
  without differ in the last bits of the reduced gradient; each is deterministic.
