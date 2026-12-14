# ppo: rollout, PPO update, training loop

Port of `opengigaflow/rl.py` (`PPOTrainer`, `train`).

| File | What it is | Reference lines in rl.py |
|---|---|---|
| `rollout.{hpp,cpp}` | Rollout buffer on the GPU (time-major) and `rollout_collect`: env batch in, forward, sample, actions out. | 337-430 |
| `ppo_update.{hpp,cpp}` | Gradient of one minibatch in chunks (`ppo_accumulate_minibatch`), clipped AdamW step, or Muon on the hidden matrices with AdamW on the rest (`ppo_optimizer_step`), cosine schedule. | 485-549, 241-282 |
| `ppo_epoch.{hpp,cpp}` | One update over a rollout: GAE, advantage filter, permutations, minibatch loop, loss statistics. | 551-693 |
| `checkpoint.{hpp,cpp}` | Model files, trainer state, final model. | 310-324, 750-811 |
| `trainer.{hpp,cpp}` | Set-up, the epoch loop, metrics, logging, resume; log-replay workers beside self-play ("Log replay"). | 144-308, 695-748, 1300-1445 |
| `policy_config.{hpp,cpp}` | `trainer_policy_shape`: the policy a configuration describes, for an observation layout (the trainer's, and the evaluation's with more slots per row). | `load_policy` |
| `numa_binding.{hpp,cpp}` | A rank's process bound to its GPU's socket (the trainer and `spc_eval`). | 1244-1290 |

## Things to know
- A flat transition index is `step * agent_count + agent` (time-major). The reference uses agent-major; this only
  changes which transitions a given random permutation picks.
- Random draws are Philox functions of (seed, agent row, step) and (seed, element, permutation number), see
  `base/philox.h`. Two runs with the same seed give byte-identical models (`tests/ppo/test_trainer.cpp`).
- Chunks (`runtime.update_chunk_rows`) split a minibatch for memory only: advantage statistics come from the whole
  minibatch. The default is one chunk per minibatch when it fits, which is also the fastest; otherwise the fewest
  equal chunks that fit (`choose_chunk_rows` in trainer.cpp: the free device memory after everything else is
  allocated, less a reserve, divided by `train_workspace_bytes_per_row`). `train.max_minibatch_size` is the
  reference's gradient accumulation and is implemented as there: a larger minibatch needs both
  `train.minibatch_size` and `train.max_minibatch_size` raised, or it is accumulated from pieces of the smaller.
- GPU memory of a rank, measured on an RTX PRO 6000 (94.97 GiB for CUDA) with the production rollout (16,777,216
  transitions) and network (second design, bf16 heads, shared backbone, native FP8) on 2026-11-25 (the root
  `docs/speed.md`, section 6.8): the update's workspace takes 50.7 kB per row (67.7 kB in bf16; the reference design 80.3 kB),
  everything else 33.9 GiB: the rollout's observations 25.75 GiB, the other buffers of the allocation table 1.1,
  the collectors' buffers 2.1, CUDA's context and libraries 0.9, and 4.03 GiB that the driver takes at the first
  launch of the native FP8 weight-gradient kernel. The last three are not in the table the trainer prints; the
  line after it says what is in use in all. `policy_prime_training` makes that launch at start-up, before the
  chunks are sized, so the first update takes no memory (before it did, and a 1,310,720-row chunk that the sizing
  had accepted ran out of memory there).

  | minibatch rows per rank | in one chunk | device memory in use |
  |---|---|---|
  | 393,216 | yes | 52.5 GiB |
  | 786,432 | yes | 71.1 GiB |
  | 1,048,576 | yes | 83.5 GiB |
  | 1,179,648 | yes | 89.7 GiB |
  | 1,310,720 and more | no: two or more chunks | |

  One chunk of 1,048,576 or 1,179,648 rows gives the gradient of small chunks (`tests/ppo/test_chunking.cpp`). The
  update is 2 to 3 % faster per row above 393,216 rows in `spc_bench` (52.3 ms for 393,216 rows, 135.7 ms for
  1,048,576) and equally fast in a training (MFU of the update 54.9 against 54.7 % in the reference's FLOP count,
  which the trainer logged until commit 249b514; `docs/speed.md` section 5).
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
  (`trainer_flop_window`, `TensorCorePeaks`; the FLOPs are the products the model requires, with the valid slots
  the rollout counted, `PolicyFlops` in `policy/policy.hpp`), and sizes the update chunks with the native trunk's codes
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
- What a truncation pays (`spc_rollout_step`, `gpu/kernels/ppo.cu`): a step that is truncated and not terminal shows
  the episode's last observation, and its reward gets `gamma x V` of it (`train.use_value_bootstrapping`). With
  `extensions.truncation_value_max` (30 by default; `RolloutSettings::truncation_value_max`, 0 for `null`) it gets
  `gamma x min(V, the bound)`; the stored value stays the critic's (the row is a terminal for the advantages and has
  mask 0). The bound is a number in units of reward (`src/config/README.md`; `docs/training.md`, section 4.2: the
  warning on changing the rewards).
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
- Muon (the user's ablation of 2026-11-26, `docs/training.md` section 4.2; the trainer's only optimizer since
  2026-12-01, when the setting `extensions.optimizer` went: the trainer always sets `PpoSettings::muon`, whose false,
  AdamW for every parameter, remains for the tests against PyTorch and `spc_bench ... adamw`): the update
  workspace is made with it (`update_workspace_create(..., muon)`): the hidden matrices
  (`policy_hidden_matrices`: the encoders' second layers, the trunk, the heads' first layers; 11 with a shared
  network, 20 with two), a byte per parameter that tells the AdamW kernel to leave their elements alone, and the
  scratch of `gpu/muon.hpp`. `ppo_optimizer_step` computes both groups' gradient norms, runs AdamW on everything
  else, then one `gpu::muon_step` per matrix, clipped by its group's norm, with `train.learning_rate` at this step,
  `extensions.muon_weight_decay` (null: `train.adam_weight_decay`), `extensions.muon_momentum` and
  `extensions.muon_update_rms` and PufferLib 5.0's Newton-Schulz schedule. A matrix's momentum buffer is its range of the first moment; its second moment stays zero.
  The trainer state records the optimizer (`checkpoint.hpp`). In the stage profile the matrices' steps are the stage
  "optimizer step: muon": 1.23 ms per optimizer step on an RTX 5090 for the shared network, and the update of a
  196,608-row minibatch took 0.8 to 1.2 ms (3 %) longer than with AdamW (`spc_bench ... native muon`, 2026-11-26).
- A stop signal (SIGINT, SIGTERM) on any rank ends the run on all ranks at the next epoch boundary, with a
  checkpoint.
- CPU layout of a rank (trainer.cpp): the process binds to its share of the cores of its GPU's NUMA node; workers
  are pinned one per hardware thread and, by default, no core is kept for the driver thread, which sleeps while it
  waits for the GPU (`runtime.reserve_driver_core`). `vec.batch_size: auto` is a quarter of the workers when such
  a batch has at least 16,384 agents or the rank has fewer cores than half of the workers, else half as in the
  reference (`choose_workers_per_batch`).
- Metric names equal the reference's (`SPS`, `MFU*`, `learning_rate`, `environment/*`, `losses/*`); `profile/*`,
  `log_replay/*` and `total/episode_return` ("Log replay" below, its metrics) are ours. `profile/*`: seconds per log window and rank for the rollout (mean
  over the ranks, the slowest and the fastest rank's, and the slowest rank's index, `profile/rollout_slowest_rank`:
  every rank waits for the slowest), the update, the wait for the simulator and the GPU part of the rollout;
  `profile/rollout_received_ahead_fraction`; the utilisation metrics of the point above; and
  `profile/host_memory_gib` (resident memory of all ranks together, the log-replay store counted once).
- `losses/discounted_returns` is CaRL's, not the reference's (the user's request, 2026-11-26). CaRL logs it as
  `charts/discounted_returns` in `carla_closed_loop/team_code_roach/dd_ppo.py` and as `losses/discounted_returns`
  in ppo.cpp's `src/carla/ac_ppo_carla.cpp`. Here it is the mean, over the rollout's valid transitions, of the
  returns advantages + values: the critic's targets, lambda-returns with `train.gamma` and `train.gae_lambda`,
  bootstrapped from the critic's values (`EpochLosses::discounted_returns`). Like every `losses/*` value it is
  averaged over the ranks. It estimates the discounted objective PPO optimises, from the states the policy visits;
  `environment/episode_return` is the undiscounted sum per episode. It depends on `train.gamma`, so runs with
  different discounts are not comparable by it (job 11061 has 0.99, the default is 0.999). It differs from CaRL's
  in two ways. Masked transitions stay out. The last step of each agent's segment has advantage 0, because the
  reference's GAE takes no value after the segment, so that step's return is its own value; CaRL bootstraps it
  with the value of the next observation.
- `losses/value_mean` is ours (2026-11-27, for the question whether the critic lags behind the policy): the mean,
  over the same transitions, of the critic's values from the rollout (`EpochLosses::value_mean`, the mean return
  minus the mean advantage), so next to `losses/discounted_returns` it shows what the critic predicts against what
  it is trained toward. For a policy whose reward per step hardly changes over an episode (agents that stand still,
  every episode running to the time limit, where the value is bootstrapped), a correct critic's mean is about the
  reward per step, `environment/episode_return` / `environment/episode_length`, divided by 1 - `train.gamma`.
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

## Log replay
`extensions.log_replay` (not in the reference; on by default since 2026-12-07, `docs/training.md` section 4.3; off is the
self-play training bit for bit: `test_trainer_log_replay`) trains the same policy on logged scenarios beside self-play.
In a logged scenario only the ego is the policy's; every other agent replays its log (`sim/sim_api.h`, "Tape
environments"; `src/env/README.md`, "Tape workers"; the data and its store: `src/replay/README.md`).

- **Workers.** Every env batch gets `trainer_replay_workers_per_batch` replay workers beside its self-play workers:
  `extensions.log_replay_ratio` times the batch's self-play workers, rounded, at least one. The default 0.25 gives 4
  beside the 16 of a production batch, per rank 32 replay workers of 1,024 single-ego scenarios beside 128 self-play
  workers of 1,024 agents: 75 B replay steps beside 300 B self-play steps. A replay worker has `env.num_agents` rows,
  one sub-environment each. The start-up line "log replay: N replay workers x ..." says what the rounding gave.
- **Rows.** An env batch's rows are its self-play workers' rows, then its replay workers' rows
  (`RolloutBuffer::replay_batch_agent_count` of `batch_agent_count`), so transition `t` is a replay row when
  `t % batch_agent_count >= batch_agent_count - replay_batch_agent_count`. The self-play workers keep the seeds they
  have without the option (the pool spawns theirs first). Their sampled actions differ all the same: sampling is
  keyed by the agent row, and the rows of every batch but the first move back by the replay rows before them.
- **What counts as a step.** Every collected row, whichever worker it came from (user, 2026-12-09: "Clearly wandb
  should show all samples", "and log replay samples should also be included in SPS", "Can't we rather put total
  timesteps to 375B?"):
  - `train.total_timesteps` is the samples the run trains on, and the `step` of its last log line. The schedules
    follow it: `ResolvedSizes::schedule_epochs` is the rank's share of the budget over `rollout_transitions`, the
    rows of a rollout (`batch_size`, self-play's, plus `replay_agents * horizon`; `config_set_replay_workers`), and
    the entropy annealing and the mark of a finished run go by the same count.
  - The `step` of a log line (wandb's x axis, TensorBoard's, the console line's "steps") is the ranks' rows of both
    kinds, and `SPS` is all rows per second. `log_replay/agent_steps` and `log_replay/SPS` are the replay rows'
    part; `environment/*` is self-play's alone (the replay workers': `log_replay/*`), and `total/episode_return` is
    the return over the episodes of both kinds.
  - The default 375 B with the default ratio of 0.25 are 300 B self-play steps and 75 B replay steps in 2,236 epochs
    on 8 GPUs. That is the training of `train.total_timesteps=300000000000` before 2026-12-09, when the budget, the
    step and `SPS` counted self-play alone (run `k_0151_1000` and every run with log replay before that day: on
    wandb they end at 300 B and their `SPS` reads a fifth lower). A run of that time called 100 B or 300 B with
    log replay is `125000000000` or `375000000000` now; without log replay nothing changed, and a self-play run
    with the default budget trains 375 B of self-play. Measured: four epochs with the defaults on the dev PC's
    store give the same final model byte for byte, the same learning rates and every metric but `step`, `SPS` and
    the timings equal, with that morning's trainer (300 B of self-play steps) and with the new one (375 B of all
    rows): `experiments/scratch/step_count_ab`, `old` and `new_375b`, steps 8.4 M and 10.5 M.
  - The trainer state counts the two kinds apart (`TrainerCounters::global_step` self-play's rows,
    `replay_step` the replay workers'; `trainer_collected_steps` is their sum).
- **The update** treats a replay row as any other: advantages per row, mask 0 out, one advantage filter over all
  rows with mask 1, minibatches drawn from everything it kept. `losses/*` are over all rows. An epoch therefore has
  more minibatches and optimizer steps than without the option, by the replay rows' share of the kept rows.
- **MFU** counts every row's forward pass in the rollout and every trained transition, the replay rows included.
  `profile/rollout_simulator_utilization` does not: the simulator peak is measured with the self-play workers alone,
  before the replay settings reach the pool, and the metric divides the self-play steps by it, so it falls by the
  replay workers' share of the CPUs.
- **The collectors' GPU slots** (`runtime.collector_gpu_slots: auto`) follow a batch's self-play rows, so a
  production batch with its 4,096 replay rows still shares the GPU with one other batch.
- **Metrics** (`log_replay/*`, only with the option, pooled over the ranks):

  | Metric | What it is |
  |---|---|
  | `log_replay/agent_steps` | Replay rows collected so far, all ranks (`TrainerCounters::replay_step`): the part of the line's `step` that is not self-play's. |
  | `log_replay/SPS` | Replay rows per second of the window: the part of `SPS` that is not self-play's. |
  | `log_replay/masked_fraction` | Share of the replay rows with mask 0 (an ego between its episode's end and the next episode's first step). |
  | `log_replay/kept_fraction` | Share of the replay rows with mask 1 that the advantage filter kept (`losses/kept_fraction` is the same over all rows). |
  | `log_replay/kept_share` | Replay rows among all kept rows: the replay data's share of what the update trained on. |
  | `log_replay/replayed_agents` | Replayed agents in the scene per simulated step. |
  | `log_replay/lean_step_fraction` | Share of the simulated replay steps that read their replayed agents from the store instead of copying each into an `Agent` struct (`sim/README.md`, "The lean step"). 1 in a training; below 1 the replay rows cost about twice as much. |
  | `log_replay/route_end_rate` | Episodes that ended at the ego's route's end (`SimTapeStats.route_ends`: removed there, or truncated with `extensions.log_replay_truncate_at_route_end`), per episode begun in the window. Whether the policy drives to its last goal (`docs/history/log_replay.md`, "The ego that avoids its last goal"). |
  | `log_replay/<name>` | The replay workers' own `environment/<name>`: `score`, `collision_rate`, `offroad_rate`, `episode_length`, `episode_return`, `num_goals_reached` and the rest. |
  | `total/episode_return` | One return over everything the run trains on (user, 2026-12-09: "We need one plot with the total return, even though we can have each one seperate as well"): the mean return of all episodes that ended in the window, self-play's and the replay workers' together, so `environment/episode_return` and `log_replay/episode_return` weighted by their episode counts (the two kinds' sums merged like two ranks', `env_metric_sums_merge`). Logged without the option too, where it equals `environment/episode_return`. A replay episode lasts about 66 steps and a self-play episode 1,200, so about five of six episodes are replay's although a fifth of the rows are: it follows `log_replay/episode_return` closely and says how much reward the run collects in all, not how well it drives in self-play. |

  The counts behind the three filter metrics come from `spc_count_batch_tail_rows` over the valid and the kept
  transitions (`EpochResult::replay_valid_count`, `replay_kept_count`); the two after them from the tape workers'
  `SimTapeStats` (`env_pool_drain_replay`).
- **Start-up.** When the pool is made, each rank opens the store, maps every page of it (so that no step of the
  rollout takes a page fault for a tape: `src/env/README.md`, "The source") and loads its maps; a store directory
  without a store, a store whose file cannot be read to its end, or `extensions.log_replay_dataset_weights` that do
  not name exactly the store's datasets, ends the start with the reason in the message ("creating the environments:
  ..."). Each rank then prints "rank r: log replay: store ...: N scenarios on M maps; episodes: ...; 66 steps of
  0.3 s; collisions: ...; N tape workers, ..." and "rank r: log replay: the store's 67.17 GB mapped in N s, its 4
  maps loaded in M s".
- **Memory.** The store's pages are the file's page cache: every rank maps all of them and the ranks share them,
  so the machine holds the store once, and a job needs that much memory on top (the whole nuPlan train split:
  67 GB). Each rank's resident size includes the store; `profile/host_memory_gib` counts it once.
- **Files.** No new file. The trainer state does not record the option, and a run continues with or without it
  (`a_relaunched_run_with_log_replay_resumes`), for example a self-play model with log replay added. It records the
  replay rows collected so far (metadata `replay_step`, beside `global_step`, which stays self-play's), so the
  budget and a line's step go on from the rows that were collected, whatever the parts of a run trained. A state
  from before 2026-12-09 has no such count and continues with the one its present settings give
  (`replay_step_of_an_older_state`: `global_step` times replay agents per self-play agent, right for a run that had
  these settings from its start), so a finished run of 300 B self-play steps stands at 375 B. **A run from before
  that day that is not finished must not be relaunched with its old command:** its `train.total_timesteps` named
  self-play steps and now names all rows (a 300 B run would end after 240 B of self-play, on a shorter schedule);
  name a quarter more, and expect its step to jump from the self-play steps to all rows at the relaunch.

## Tests
`tests/ppo/`: `test_ppo_kernels` (GAE against the reference op, sampling, selection, the bound on the value a
truncation pays), `test_ppo_update` (loss
gradients, minibatch gradient, AdamW steps against PyTorch; for a shared network the minibatch gradient and the
norms of the two clipping groups against PyTorch, and the whole update against two networks with one backbone; the
hidden matrices of both designs; a step with Muon: AdamW's bits outside the hidden matrices, `gpu::muon_step`'s bits
in each of them with its group's norm, zero second moments there; "against PyTorch" means against the committed
goldens of `tests/golden/policy/`, which the golden update mode rewrites from this code: `test_ppo_update`
`policy_small`'s loss, minibatch gradient and optimizer steps and the shared files' group norms, `test_ppo_kernels`
its advantages, `tests/golden/README.md`),
`test_ppo_epoch` (filter and minibatch rules),
`test_chunking` (the minibatch gradient does not depend on the chunk size, including one chunk with more than
2^31 stored activations), `test_checkpoint` (also: a trainer state records its optimizer and is refused for the
other one), `test_trainer` (also a run with Muon: reproducible, recorded, continued, refused by AdamW; the bound on the value a
truncation pays reaches the rollout and the run says it; end to end with
the real simulator on the eight
evaluation maps), `test_trainer_log_replay` (the trainer with `extensions.log_replay` on a store packed from the
fixtures of `tests/replay`: replay rows are trained on and count in a line's step, `SPS` and the budget (the
schedule of a run with as many replay rows is that of the self-play run with half the budget), the `log_replay/*`
metrics, the same model in every collection mode, resuming with and without the option and
from a state without the replay count, the at-fault option's metric, the start-up lines
and refusals, that the option's other settings change nothing while it is off, and `env.human_pose_reward` with each
kind of the value head's columns: reproducible, its two metrics among the replay workers' alone, the columns' weight
leaves 0, a relaunch continues), `test_multi_rank` (two ranks
under `mpirun` on one GPU: they train in sync, and a run whose ranks differ is ended).
