# ppo: rollout, PPO update, training loop

Port of `opengigaflow/rl.py` (`PPOTrainer`, `train`).

| File | What it is | Reference lines in rl.py |
|---|---|---|
| `rollout.{hpp,cpp}` | Rollout buffer on the GPU (time-major) and `rollout_collect`: env batch in, forward, sample, actions out. | 337-430 |
| `ppo_update.{hpp,cpp}` | Gradient of one minibatch in chunks (`ppo_accumulate_minibatch`), clipped AdamW step (`ppo_optimizer_step`), cosine schedule. | 485-549, 241-282 |
| `ppo_epoch.{hpp,cpp}` | One update over a rollout: GAE, advantage filter, permutations, minibatch loop, loss statistics. | 551-693 |
| `checkpoint.{hpp,cpp}` | Model files, trainer state, final model. | 310-324, 750-811 |
| `trainer.{hpp,cpp}` | Set-up, the epoch loop, metrics, logging, resume. | 144-308, 695-748, 1300-1445 |
| `policy_config.{hpp,cpp}` | `trainer_policy_shape`: the policy a configuration describes, for an observation layout (the trainer's, and the evaluation's with more slots per row). | `load_policy` |
| `numa_binding.{hpp,cpp}` | A rank's process bound to its GPU's socket (the trainer and `spc_eval`). | 1244-1290 |

## Things to know
- A flat transition index is `step * agent_count + agent` (time-major). The reference uses agent-major; this only
  changes which transitions a given random permutation picks.
- Random draws are Philox functions of (seed, agent row, step) and (seed, element, permutation number), see
  `base/philox.h`. Two runs with the same seed give byte-identical models (`tests/ppo/test_trainer.cpp`).
- Chunks (`runtime.update_chunk_rows`) split a minibatch for memory only: advantage statistics come from the whole
  minibatch. The default is one chunk per minibatch when it fits (about 83 kB of GPU memory per row), which is
  also the fastest. `train.max_minibatch_size` is the reference's gradient accumulation and is implemented as
  there.
- Multi-rank: the hooks are the `comm_*` calls in `ppo_update.cpp`, `ppo_epoch.cpp` and `trainer.cpp`; every rank
  runs the same sequence of calls. The all-reduce of the gradients that are final before an optimizer step's last
  backward pass has ended starts there and runs while the rest of the pass computes
  (`runtime.overlap_gradient_allreduce`, `ppo_accumulate_minibatch`): the actor's while the critic's passes compute
  (two networks), or the trunk's and the heads', 94 % of the buffer, while the encoders' backward pass computes
  (shared network; `policy_backward_shared` reports the point through `GradientsFinal`; about 0.5 ms per optimizer
  step with two ranks, `src/comm/README.md`). After every epoch `check_ranks_in_sync` (trainer.cpp) compares a parameter
  checksum across the ranks and ends the run when they differ.
- The FP8 emulation (`extensions.fp8_emulation`, `src/policy/README.md`) and its native products
  (`extensions.fp8_kernels: native`) live in the policy's passes; the trainer only switches them on (`policy_set_fp8`
  after `policy_create`, `trainer_fp8_options` in `policy_config.cpp`) and says so in its start-up lines. With native
  products it also measures the FP8 tensor-core peak and counts those products against it in MFU
  (`trainer_flop_window`, `TensorCorePeaks`), and sizes the update chunks with the native trunk's codes
  (`train_workspace_bytes_per_row(shape, fp8)`).
- A shared network (`extensions.shared_network`, `src/policy/README.md`) has one forward pass, both losses and one
  backward pass per chunk (`ppo_accumulate_minibatch`). The loss is the reference's single sum
  `policy_loss + vf_coef * value_loss - ent_coef * entropy`, which with one backbone means that `train.vf_coef`
  weighs the critic's part of the backbone's gradient. No gradient is final before that backward pass, so there is
  no early all-reduce: all gradients are reduced together at the optimizer step. The two clipping groups are the
  backbone with the actor head (the actor's range of the parameter buffer) and the critic head.
- Rollout streams (`rollout.cpp`): the observation copy of an env batch runs on `RolloutBuffer::copy_stream` and
  starts as soon as the batch is received; when the next batch is ready while the current one's forward pass still
  runs, it is received one batch ahead (`env_pool_next_batch_ready`), so its copy overlaps with that forward pass.
  This changes timing only. A profiled epoch does not receive ahead, so its stage times add up.
- Collection modes (`runtime.collection`; the collected data is byte-identical in both for the same
  `vec.batch_size`, `test_trainer`):
  - `collectors` (default, `rollout_collect_concurrent`): one collector per env batch with a thread, CUDA streams
    and cuBLASLt plans of its own; a scheduler in rollout.cpp (`GpuScheduler`) limits how many batches are on the
    GPU at once (`runtime.collector_gpu_slots`) and how far a batch may run ahead (`runtime.collector_lead_steps`).
    `vec.batch_size: auto` gives batches of about 16,384 agents.
  - `driver` (`rollout_collect`): one thread serves the env batches in turn, as the reference does; also used for
    the profiled epochs of the collectors mode.
  Measured 2026-11-21 on 7 RTX PRO 6000 with run 85's shape, after the simulator and kernel work of that day
  (the GPU limits the rollout on every rank, busy 98 %): collectors with batches of 16 workers, 2 on the GPU,
  2.80 s per rollout (slowest rank 2.94 to 2.98 s); driver with batches of 32 workers 2.97 s (3.09 s). More
  batches on the GPU at once (3 or 4), batches of 8 or 32 workers: equal or slower. A third mode that filled
  every forward pass with whichever workers were ready was correct (byte-identical models) but never faster,
  neither while the CPUs limited the rollout nor now, and was removed; a row's forward result does not depend on
  its place in the pass (`tests/policy/test_row_independence.cpp`), should anyone try again.
- Is the collection limited by the CPUs or the GPU? `runtime.measure_simulator_peak_seconds=10` measures at
  start-up what the simulator delivers on the rank's CPUs when no worker waits (env/simulator_peak.hpp) and logs
  every rollout as a share of it (`profile/rollout_simulator_utilization`); `profile/rollout_gpu_busy_fraction` is
  the GPU's side. `profile/rollout_cpu_utilization` (busy hardware threads) is not a measure of capacity: 70 %
  busy threads were 94 % of the ceiling.
- A stop signal (SIGINT, SIGTERM) on any rank ends the run on all ranks at the next epoch boundary, with a
  checkpoint.
- CPU layout of a rank (trainer.cpp): the process binds to its share of the cores of its GPU's NUMA node; workers
  are pinned one per hardware thread and, by default, no core is kept for the driver thread, which sleeps while it
  waits for the GPU (`runtime.reserve_driver_core`). `vec.batch_size: auto` is a quarter of the workers when such
  a batch has at least 16,384 agents or the rank has fewer cores than half of the workers, else half as in the
  reference (`choose_workers_per_batch`).
- Metric names equal the reference's (`SPS`, `MFU*`, `learning_rate`, `environment/*`, `losses/*`); `profile/*` are
  ours: seconds per log window and rank for the rollout (mean over the ranks, the slowest and the fastest rank's,
  and the slowest rank's index, `profile/rollout_slowest_rank`: every rank waits for the slowest), the update,
  the wait for the simulator and the GPU part of the rollout; `profile/rollout_received_ahead_fraction`; the
  utilisation metrics of the point above; and `profile/host_memory_gib` (resident memory of all ranks together).
- Two lines per rank in the log, for the question why ranks differ: at start "rank r: 128 workers on 60 hardware
  threads; workers / threads per cache domain: ..." (the pinning plan, `describe_worker_plan`), and at the end
  "rank r: a rollout took ... s on average" (all rollouts of the process but the first). The lines of ranks other
  than 0 reach the log when the job ends. `runtime.even_worker_spread` changes the plan (`src/env/README.md`).
  With `runtime.deterministic` (off by default: it costs 3 % SPS) the plan line ends with "; the workers take their
  places cache domain after cache domain (runtime.deterministic)", and a seed trains the same model on any CPUs,
  the one of a run whose workers are not pinned (`src/env/README.md`, "Which worker gets which place").
  With `runtime.worker_executors` (on by default; one thread per hardware thread runs the workers' steps,
  `src/env/README.md` "Executors") the plan line ends with "; an executor thread per hardware thread runs the
  workers' steps" and a third line follows at the end: "rank r: x % of the worker steps ran on an executor of
  another cache domain". Executors need pinned workers. A rank whose workers are not pinned (`runtime.pin_workers`
  false, or auto on a machine without a NUMA node for its GPU, as the dev PC) has no plan line and no executors,
  whatever the setting says, and prints "rank r: the env workers are not pinned, so each of the N runs on a thread
  of its own" instead (`a_run_says_whether_executors_run_its_workers_and_which_fp8_scales_it_uses`).
- Comparing a run with a reference run: `tools/compare_with_reference_run.py --ours <run dir> --reference <run
  dirs>` prints the metrics at equal agent steps and splits each run's epoch time into a fixed part (collection)
  and a part per minibatch step (update); it needs only Python's standard library.

## Tests
`tests/ppo/`: `test_ppo_kernels` (GAE against the reference op, sampling, selection), `test_ppo_update` (loss
gradients, minibatch gradient, AdamW steps against PyTorch; for a shared network the minibatch gradient and the
norms of the two clipping groups against PyTorch, and the whole update against two networks with one backbone),
`test_ppo_epoch` (filter and minibatch rules),
`test_chunking` (the minibatch gradient does not depend on the chunk size, including one chunk with more than
2^31 stored activations), `test_checkpoint`, `test_trainer` (end to end with the real simulator on the eight
evaluation maps), `test_multi_rank` (two ranks under `mpirun` on one GPU: they train in sync, and a run whose
ranks differ is ended).
