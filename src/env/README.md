# env: from the simulator to the trainer

Everything between `sim/sim_api.h` and the trainer: the reference's Python env layer (`drive.py`'s `Drive` object,
`vector.py`'s Multiprocessing backend, the seed chain, the metric aggregation) in C++, with threads instead of worker
processes. For equal seeds and actions the observation, reward, terminal, truncation and mask streams, the env logs
and the final `environment/*` metrics are bit-identical to the reference (tests/env/test_env_trace_parity*.cpp).

## Files

| File | Port of (PufferDrive at commit c36636c5) | What it does |
|---|---|---|
| `numpy_rng.{hpp,cpp}` | numpy 2.5.1 `SeedSequence`, `PCG64`, `Generator.integers` (int64, ranges > 2^32) | Exact numpy streams. |
| `seed_chain.{hpp,cpp}` | `vector.py:18-21` `spawn_child_seeds`, `rl.py:1214-1220` `derive_rank_seeds` | Worker and rank seeds. |
| `env_config.{hpp,cpp}` | `drive.py` `num_obs`, `cache_domain_map_files` (drive.py:19-24), map list (drive.py:409-412); `config_schema.py` `DriveEnvConfig` constraints, env cross-field rules (config_schema.py:513-552), `_validate_map_resources` | `ObservationLayout`, `env_config_error`, `list_map_files`, `resolve_map_dir`, `EnvError`. |
| `drive_worker.{hpp,cpp}` | `drive.py` class `Drive` (training mode): `__init__`/`_create_env_batch` (drive.py:28-504), `reset` (657-668), `step` (670-719), `close`, `preload_shared_resources` | One worker = one Python Drive object. |
| `env_pool.{hpp,cpp}` | `vector.py` `Multiprocessing` (vector.py:264-512) and `_worker_process` (207-261) | The threaded pool the trainer uses. |
| `cpu_topology.{hpp,cpp}` | `vector.py:163-204` `read_cpu_cores`, `plan_worker_cpus`, `cache_domain_shares`; `vector.py:355-363`; `rl.py` `parse_cpulist`, `rank_core_share` | Pinning plan, driver core, cache-domain shares, affinity syscalls. |
| `tape_worker.{hpp,cpp}` | (none: log-replay training, `extensions.log_replay`) | The tape workers a pool runs beside its self-play workers, their shared scenario store and maps (`ReplaySource`), the config they derive from the self-play one. "Tape workers" below. |
| `env_metrics.{hpp,cpp}` | `utils.py` `accumulate_environment_metric` / `finalize_environment_metrics`, `rl.py:404-409` (weights) and `mean_and_log:715-731` (rank merge) | `EnvMetricSums`. |
| `futex_sequence.{hpp,cpp}` | (none) | The pool's wake/sleep: release store + `FUTEX_WAKE`, acquire load + `FUTEX_WAIT`. |
| `float16.{hpp,cpp}` | `vector.py:259-260` torch `copy_` float32 -> float16 | AVX-512 `VCVTPS2PH`, round to nearest even; a variant with non-temporal stores for the transport buffer. |
| `simulator_peak.{hpp,cpp}` | (none) | `measure_simulator_peak`: agent steps per second of workers that never wait, the ceiling a rollout is measured against. |
| `eval_worker.{hpp,cpp}` | `drive.py` class `Drive` in eval mode (the benchmark path of `rl.py _run_eval_rollout`, and its failure re-runs with `eval_map_indices` / `eval_scenario_seeds` and `capture_replay`) | One eval worker: its scenario window in batches, per-episode logs, exhaustion; for a re-run the (map, seed) pairs and the replay capture of every episode's frames (`EvalReplayCapture`, `drive.py` `_initialize_replay_captures`, `_capture_replay_step`, `_build_replay_environment_bundle`). |
| `eval_pool.{hpp,cpp}` | `vector.py` `Multiprocessing` as `_run_eval_rollout` uses it | The eval workers' threads, in batches; float32 observations; the finished episodes per batch (with their captures when `capture_replay`). |

## What limits the simulator, and the float16 path

On a node whose cores all simulate, the simulator is limited by memory traffic, not by cores (2 x EPYC 9755, seven
instances of 34 cores, `tools/cluster_sim_bench.sbatch`, 2026-11-21): one worker alone needs 4.5 ms per step of
1,024 agents and its float32 -> float16 pass 0.9 % of that, but with every core busy the same pass cost a third of
the throughput (4.78 M agent steps per second and instance with it, 6.31 M without), one instance alone on the node
was 51 % faster than with its six neighbours, and one worker per core delivered more than two workers per hardware
thread. A worker's float32 observations are 3.4 MB per step, three times a core's L2 cache.

So with float16 transport no float32 observation ever goes to main memory. Since 2026-11-24 (evening) none goes
further than the first-level cache: the simulator writes the float16 rows into the transport buffer itself
(`sim_vec_env_publish_float16`), its fast observation code building one agent's row at a time in a 3.3 KB buffer
and converting it there with non-temporal stores. Before that the sub-environments of a worker shared one float32
scratch that held the largest sub-environment (`sim_vec_env_share_observations`, at most 0.5 MB, half of a core's
second-level cache) and the worker converted each sub-environment's rows after its step; a sub-environment that
runs the reference's functions still goes that way, converted inside `sim.c`. Both are exact, because every
`c_step` and `c_reset` of training mode rewrites all observation rows of its sub-environment and the simulator
never reads them; the float16 trace parity tests compare the result with the Python reference bit for bit.

The second lever was the observation code itself: `sim/fast_observations.h` (exact AVX-512 versions of its scans,
see `sim/README.md`) took the simulator's ceiling from 6.55 M to 8.2 M agent steps per second and rank on the same
node. `EnvPoolConfig::reference_observations` / `runtime.reference_observations` runs the reference's functions
instead (same values). With it and the prepared encoder inputs on the GPU side, a rollout of run 85's shape is
limited by the GPU on every rank of a 7-GPU node (GPU busy 98 %, 2026-11-21).

Before changing how workers are scheduled, measure the ceiling: `env_throughput peak <workers> <seconds>` or
`runtime.measure_simulator_peak_seconds` in the trainer (logs `profile/rollout_simulator_utilization`). The share
of busy hardware threads says little: rollouts that kept 70 % of the threads busy were at 94 % of the ceiling.

## Using the pool (what the trainer needs to know)

```cpp
spc::EnvPool *pool = spc::env_pool_create(env_config, {.worker_count = 128, .workers_per_batch = 64,
                                                       .seed = rank_seeds.env_seed, .pin_workers = numa_bound,
                                                       .observations_float16 = true});
spc::EnvPoolObservationBuffer buffer = spc::env_pool_observation_buffer(pool);   // cudaHostRegister(buffer.data, ...)
spc::env_pool_async_reset(pool, train_seed);           // rl.py: vecenv.async_reset(config["seed"])
spc::env_pool_bind_driver_thread(pool);                // rl.py evaluate: bind_driver_thread
while (rollout not full) {
    spc::EnvBatch batch = spc::env_pool_recv(pool);    // blocks for this batch's workers only
    ... copy batch.observations_float16 rows [first_agent_row, +agent_row_count) to the GPU, run the policy ...
    spc::env_pool_send(pool, actions);                 // float32 [agent_row_count][2] in [-1, 1]; copied, returns
}
spc::env_pool_release_driver_thread(pool);
spc::env_pool_drain_metrics(pool, &metric_sums);       // once per log interval into cleared sums (bit-exact values)
spc::env_pool_destroy(pool);                           // waits for in-flight commands; unregister CUDA memory first
```

- **Ownership and lifetimes:** the pool owns every buffer: observations (float32, or float16 when compressing: one
  of the two), actions, rewards, terminals, truncations, masks, one row per agent, worker after worker, page-aligned, allocated
  once in `env_pool_create` and first touched by the worker that owns the rows. `EnvBatch` views stay valid until
  the next `env_pool_recv`, `env_pool_async_reset` or `env_pool_destroy`; while a batch is being stepped (after
  `send`) its rows change, so copy or transfer them before sending. The observation buffer pointer is stable for
  the pool's lifetime. `EnvBatch.observations_float16` is null without compression and `observations_float32` is
  null with it. `EnvBatch.logs` (at most one log per worker of the batch) follow the same lifetime.
- **Blocking:** `env_pool_create` blocks until every worker has built its sub-environments (about 25 s for the
  default 128 maps, dominated by the map cache preload). `recv` blocks until the batch's workers finished their
  last command. `async_reset` blocks until every in-flight command finished, then returns while the resets run.
  `send` never blocks. `destroy` blocks for in-flight commands.
- **Threads:** call every `env_pool_*` function from one driver thread. The pool is not thread-safe; worker threads
  only touch their own rows and their `DriveWorker`. Wake/sleep is a raw futex per worker and direction
  (`futex_sequence.hpp`; not `std::atomic::wait`, which loses wakeups in GCC 16.2's libstdc++), no locks and no
  allocation per step (a resample re-creates sub-environments, which allocates inside the simulator, as
  in the reference).
- **Pinning (`pin_workers`):** `plan_worker_pinning` places worker `w` on hardware thread `w` of the list "first
  thread of every core (cores interleaved over the L3 cache domains), then the sibling threads in the same order".
  With `reserve_driver_core` (the reference's layout) the last core is kept for a busy-waiting driver thread and
  surplus workers wrap around onto taken hardware threads. Without it (the trainer's default, for a driver that
  sleeps while it waits for the GPU) every core goes to the workers, so with as many cores as workers per batch no
  two workers of a batch share a core, and surplus workers float inside their cache domain. A batch is as slow as
  its slowest worker, so two stepping workers on one core (or worse, on one hardware thread) set the pace of the
  rollout: 64 workers on 64 CPUs wait 0.43 s per epoch for the simulator with the reference's layout and 0.20 s
  with the shared one (RTX PRO 6000 node, 2026-11-20).
- **Which worker gets which place (`WorkerOrder`, `runtime.deterministic`):** in the reference's order worker `w`
  takes the `w`-th place of that list, so neighbouring workers sit in different cache domains and the workers of an
  env batch spread over all of them. Dedicated maps (`runtime.dedicated_maps`, the trainer's default) are then dealt
  out along the cache domains, so that a domain works on few maps: which worker simulates which map depends on the
  CPUs a rank happens to get, and the same seed on other CPUs trains another model (2 ranks, 3 epochs: one model on
  the regular 60-CPU slices, another on 44-CPU ranks). With `runtime.deterministic` (off by default) the pool takes
  `WorkerOrder::by_cache_domain`: the same places with the same number of workers each, dealt out domain after domain
  (the domains in first-seen order, a domain's places in the list's order). A block of neighbouring workers then
  shares a domain, the maps dealt along the domains are the maps dealt along the worker index, and the pool collects
  the data of a pool that does not pin, with worker threads or executors, with either worker spread, on any CPUs
  (`a_pool_in_cache_domain_order_collects_the_data_of_an_unpinned_pool_on_any_cpus`,
  `the_order_by_cache_domain_deals_the_references_places_domain_after_domain`,
  `deterministic_trains_the_model_of_unpinned_workers`; on the cluster the same model pinned, unpinned, without
  executors, with the even spread and on another CPU shape). It is opt-in because it costs speed: an env batch
  (16 neighbouring workers) then lies in one cache domain or two instead of in all, a domain's hardware threads serve
  two whole batches in turn and idle while those wait for the GPU, and the rollout's CPU utilisation falls from 92.5
  to 82 %. Half-scale copy of a full run (4 ranks on one socket, a trained model, 2026-11-25): 22.07 against
  21.40 M SPS (-3.0 %), rollouts 6.8 % longer; without executors 20.72 against 19.44 M (-6.2 %). Every cache domain
  needs a share of every batch; with the maps dealt in blocks of the worker index a batch has two maps, so it cannot
  lie in more than two domains without the maps' data spreading over the domains too. For a check that only compares
  models, `runtime.pin_workers=false` gives the same model without the setting.
- **More workers than hardware threads (`WorkerSpread`, `even_worker_spread`):** the plan makes whole passes over
  the hardware threads and then places the rest. The reference's order starts one more pass, and because that order
  interleaves the cache domains core by core, a small piece of a domain gets as many of the rest as a whole
  domain. A rank's CPUs are a contiguous slice of its NUMA node (`rank_core_share`), so pieces are the rule: on the
  cluster (15 domains of 8 cores per NUMA node, 4 ranks of 30 cores, 128 workers) the slices are 8+8+8+6,
  2+8+8+8+4, 4+8+8+8+2 and 6+8+8+8 cores, and the second rank's 2-core piece carries 10 workers on 4 hardware
  threads (2.5 per thread; the other pieces 2.1). `WorkerSpread::even` gives each of the rest to the domain that
  then has the fewest workers per thread (8 workers on that piece, at most 2.19 per thread anywhere). Off by
  default: a worker's domain decides its maps, so the setting changes a seed's numbers, and with executors (below,
  the trainer's default) it gains nothing. `describe_worker_plan` is
  the line every rank prints at start ("workers / threads per cache domain"). Measured on the cluster (job 9569,
  the four slices of one socket with run 7630's final model, PLAN.md 2026-11-25 04:20): with the reference's spread
  the ranks take 1.48, 1.58, 1.52 and 1.48 s per rollout, in the order of their fullest piece (2.17, 2.50, 2.25,
  2.17 workers per thread); with the even spread 1.51, 1.50, 1.51 and 1.50 s. Every rank waits for the slowest, so
  the epoch gains the difference of the slowest (-4 % rollout, +2 % SPS).
- **Executors (`worker_executors`, not in the reference):** with one thread per worker and more workers than
  hardware threads, two or three workers of different env batches share a hardware thread in whatever phase their
  batches arrive. The kernel time-slices them, a step then takes one to two step times, and every batch waits for
  its slowest worker: on the dev PC (64 workers on 32 threads, batches of 16) a worker waits 3.1 ms of a 10.3 ms
  cycle for its batch's last worker, and the hardware threads are 77 % busy. With `worker_executors` the pool
  starts one thread per hardware thread instead (`ExecutorGroup`, `executor_main`): the workers of a cache-domain
  piece queue their commands, and the piece's executors run them oldest first, each from start to end, on whichever
  hardware thread is free. No step is interrupted by another, and a free hardware thread always takes the next
  queued step of its piece. An executor that finds nothing queued for its piece runs the oldest command that waits
  in a piece that was planned clearly fuller than its own (`take_waiting_command_elsewhere`; a command posted to
  such a piece while its executors are busy wakes one waiting executor of a helping piece, `call_for_help`).
  "Clearly fuller" is `EXECUTOR_HELP_LOAD_RATIO`, 1.05 times the workers per hardware thread: with the reference's
  spread those are a rank's pieces at 2.5 and 2.25 workers per thread (the rest has 2.1), which then no longer pace
  the rank; with `even_worker_spread` only the emptiest piece helps the fullest. The bar is there because a step
  in another cache domain is dear (its worker's state and its map are not in that domain's cache): on the cluster,
  help between pieces of equal load made rollouts 3 to 5 % longer, while help for the fuller pieces alone moves
  2 % of those ranks' steps and brings all ranks of a socket to 1.35 to 1.39 s per rollout where the crowded rank
  took 1.53 s without help (jobs 10600, 10687, 10731, 10752; PLAN.md 2026-11-25). The trainer prints the share at
  the end ("x % of the worker steps ran on an executor of another cache domain"). A worker's state is
  then used by different threads over time, never by two at once (a worker has one command in flight), and the
  simulator keeps nothing per thread between calls. Every worker sees
  the same command sequence as before, so the data and the trained model are the same byte for byte
  (`worker_executors_give_the_streams_of_worker_threads`,
  `executors_without_work_help_a_fuller_cache_domain_and_only_a_fuller_one`,
  `worker_executors_train_the_model_of_worker_threads`).
  Measured on the dev PC: threads 94 % busy, rollouts 8 % shorter (0.327 to 0.301 s; 86.5 % of the simulator's
  ceiling against 80.6 %). Measured on the cluster (4 ranks on one socket with run 7630's final model, the default
  plan; jobs 10731 and 10752, PLAN.md 2026-11-25): 21.5 M SPS against 20.2 M with worker threads (+6 %), the
  slowest rank's rollout 1.39 s against 1.59 s, 93 % of the simulator's ceiling against 86 %, the same model. With
  executors `even_worker_spread` adds nothing (21.5 M with either plan). Needs `pin_workers` (the pool refuses
  executors without it); a worker's maps and cache domain are those of the plan above. The pool's own default is
  off. The trainer's `runtime.worker_executors` is on by default (user decision of 2026-11-25): it asks the pool
  for executors when its workers are pinned, and a rank whose workers are not pinned keeps one thread per worker
  and says so in its log (`src/ppo/README.md`).
- **One batch ahead (not in the reference):** a second batch may be received while the first still waits for its
  actions; `send` then serves the batch received first. `env_pool_next_batch_ready` says whether a recv would
  return at once. The trainer uses it to copy the next batch's observations to the GPU during the current batch's
  forward pass. Workers see the same command sequences either way.
- **Order and determinism:** `recv` returns batch 0, 1, ..., then 0 again; after `async_reset` the next `recv` is
  batch 0. `send` steps the batch last received. Each worker sees exactly the command sequence its Python process
  would (create, reset(seed_i), step, ...), so results never depend on thread timing; only the cache-domain shares
  depend on the machine (CPU topology), as in the reference.
- **Failures:** a worker that cannot (re)create its scenarios throws `spc::EnvError` from `env_pool_create`,
  `env_pool_recv` or `env_pool_async_reset` ("env worker <i> failed: <reason>"); the pool can then only be
  destroyed. Config and map problems throw `EnvError` from `env_pool_create` before any worker starts. Protocol
  misuse (recv without reset, a third recv without send, a recv of the batch that still waits for its actions,
  first actions outside [-1, 1]) fails an `SPC_CHECK`.
- **Seeding:** the reference passes `env_seed` from `derive_rank_seeds(vec.seed, train.seed, world_size, rank)` as
  the pool seed, and the trainer's `train.seed` (times world size plus rank under DDP) to `async_reset`. Worker `i`
  gets `spawn_child_seeds(seed, n)[i]` at creation and `spawn_child_seeds(reset_seed, n)[i]` at every reset;
  `nullopt` means OS entropy (creation) or no reseed (reset), like Python's `None`.
- **Metrics:** `env_pool_drain_metrics` adds the pool's sums into the caller's. The pool accumulates log by log in
  recv order (= the reference trainer's order); draining into cleared sums once per log interval reproduces the
  reference values bit for bit. Logs of commands that `async_reset` drains are dropped, as in the reference.
  `is_uncharted_env_metric` names the keys the reference trainer does not chart.

## Tape workers (log replay)

Not in the reference: `extensions.log_replay` trains the policy on logged scenarios beside self-play (the trainer's
side: `src/ppo/README.md`, "Log replay"; the data and its store: `src/replay/README.md`).

- **A tape worker** (`tape_worker.{hpp,cpp}`) stands where a `DriveWorker` stands: `env.num_agents` rows and the
  same three calls. Each of its rows is a sub-environment of its own that holds one logged scenario
  (`sim/sim_api.h`, "Tape environments"): the ego is the policy's, every other agent replays its log, and each
  reset takes another scenario of the store, drawn by the sub-environment's own generator: a dataset by
  `ReplaySettings::dataset_weights`, then one of its scenarios, each as likely as any other. One numpy
  `random_seed` draw per sub-environment seeds that generator, as a `DriveWorker` seeds its sub-environments.
- **The source** (`ReplaySource`, `replay_source_open`) is what a pool's tape workers share: the store (`store.bin`,
  mapped read-only) and its maps, loaded once into the map cache (the four nuPlan cities: 0.3 GB and 0.4 s in a
  training rank; with NuRec's 1,739 scenes 5 GB and 7 s, job 13831). Afterwards the workers only add the road lists of
  the grid cells their egos visit (`sim/README.md`, "The maps' road lists"). The weights must name exactly the store's
  datasets (`replay_dataset_weights` says which they are when they do not).
  The open maps every page of the store in the process (`sim_replay_store_populate`), so no step of a tape worker
  takes a page fault for a tape. Left to the steps, the first touch of the tapes stalled a training's first epochs
  (`sim/README.md`, "The store's pages"). The pages are the file's page cache, which the processes that map the
  store share: the machine must have the memory for the whole store, once. For the whole nuPlan train split (67
  GB) it takes 7 s from CephFS for one process, but 190 s each for eight at once, and 2 s each for eight from a copy
  in tmpfs, which `tools/cluster_train.sbatch` therefore makes in the job's `/dev/shm`
  (`tools/stage_log_replay_store.sh`). A store whose file cannot be read to its end is refused there, with the
  reason, instead of ending a rollout with a SIGBUS. `describe_replay_source_load` (`env_pool_replay_load_text`)
  says what the mapping and the maps took.
- **The sub-environments' config** (`tape_env_config`) is the pool's self-play config with what a tape needs in
  place: replay mode with only the ego under the policy, goals along the ego's route, episodes of the tapes' length
  from frame 0, no resampling, and none of the randomizations that need self-play's maps or agents (speed-limit
  shifts, blind and phantom-braking partners, scripted pedestrians). Everything the two share stays: rewards,
  observations, noise, what an infraction does, the goals' radius and spacing, the staggered first episodes, `dt`.
  The tapes' step must be `env.dt`; a store of another one is refused.
- **In the pool** (`EnvPoolConfig::replay_workers_per_batch`, `replay`) every env batch ends with that many tape
  workers. They are workers like the others for the protocol and the buffers: a batch's rows are its self-play
  workers' rows, then its tape workers' (`env_pool_replay_batch_agent_count` of `env_pool_batch_agent_count`). In
  everything that is the self-play workers' own they stand apart, so the self-play workers are the same with any
  number of them: the child seeds are spawned for all workers and the self-play workers take the first
  `worker_count`; the pinning plan and the map shares are made for the self-play workers; `EnvBatch::logs` and
  `env_pool_drain_metrics` hold the self-play workers' env logs only. The tape workers' logs and what their steps did
  (`SimTapeStats`: episodes begun, steps simulated and how many of them lean, replayed agents in the frames of those
  steps, episodes ended as not at fault, episodes ended at the route's end, scenarios drawn and not played) come from
  `env_pool_drain_replay`.
- **CPUs.** With pinned workers each tape worker goes, one after the other, to the cache domain that then has the
  fewest workers per CPU and may run on the CPUs of that domain's planned workers (`plan_extra_workers` in
  `cpu_topology.hpp`): with executors it joins their piece, with one hardware thread per worker it floats over the
  domain's planned threads. The planned workers keep their places. `env_pool_replay_text` ends with the tape
  workers each domain took.
- **The at-fault option** (`ReplaySettings::at_fault_collisions_only`, the user's ablation of 2026-12-04) reaches
  the sub-environments as `SimTapeOptions`: a collision counts only when the ego is at fault by the simulator's rule;
  a step in which it overlaps only agents it is not at fault for has no collision and ends the episode as a
  truncation.
- **The route's end** (`ReplaySettings::retire_at_route_end`; false in `ReplaySettings`, true in a training through
  `extensions.log_replay_retire_at_route_end`) reaches them the same way: reaching the goal at the route's end ends
  the ego's episode, where the reference gives that goal again (`sim/README.md`, "`retire_at_route_end`"). With
  `ReplaySettings::truncate_at_route_end` (false, also in a training: `extensions.log_replay_truncate_at_route_end`) it
  ends the episode as the log's end does instead, a truncation with the goal unpaid and still in the last observation
  (`sim/README.md`, "`truncate_at_route_end`"). With `ReplaySettings::next_scenario_at_route_end` (false, also in a
  training: `extensions.log_replay_next_scenario_at_route_end`) the ego is paid for it and goes on in another scenario: a
  truncation whose row is the next episode's first, with that episode's mask.
  `ReplaySettings::ego_follows_log` (measurements only; no config key sets it) makes the ego replay its own log:
  `tests/env/replay_audit.cpp` measures with it what the logged drivers do in the simulator's terms.
- **The starts** (`ReplaySettings::valid_starts_only`; false in `ReplaySettings`, true in a training through
  `extensions.log_replay_valid_starts_only`): a reset draws another scenario while the ego's logged start fails
  self-play's road-edge test of a spawn or ends the episode (`sim/README.md`, "`valid_starts_only`"). The start-up line
  names it.
- **The goals' spacing** (`ReplaySettings::min_goal_spacing`, `max_goal_spacing`; unset in `ReplaySettings`, and a
  training sets them from `extensions.log_replay_min_goal_spacing` and `log_replay_max_goal_spacing`, 35 and 350 m by
  default since 2026-12-07): `replay_source_open` puts them into the sub-environments' config after `tape_env_config`,
  so self-play keeps env's (20 to 200 m), and refuses a pair that is no range. The reference's
  `generate_new_goals_from_route` draws each goal's distance beyond the one before from that range; the observation's
  scale of the goals' offsets stays self-play's. `replay_audit tape <store> <n> expert retire spacing=<min>,<max>`
  prints the goals reached per km driven; on the dev PC's 200-scenario sample, with the logged ego: 5.63 for 20 to 200
  m, 3.25 for 30 to 300, 2.59 for 35 to 350, 2.05 for 40 to 400 (README.md section 12).
- **The red-light rule** (`ReplaySettings::red_light_rule` for the replay workers, `EnvPoolConfig::red_light_rule`
  and `drive_worker_create`'s last argument for the self-play workers; `extensions.red_light_rule` of a training):
  `sim_vec_env_set_red_light_rule` on every `SimVecEnv`, also the new ones a self-play worker's resample creates.
  The replay workers' start-up line names it.
- **The lean step** is the simulator's (`sim/README.md`, "The lean step": a replay step reads its replayed agents
  from the store instead of copying each into an `Agent` struct) and runs wherever it can, which in a training is
  every step. `ReplaySettings::place_all_partners` turns it off for tests and measurements; no config key sets it.

## Invariants worth knowing

- `DriveWorker` is the only place that draws from numpy streams (a `TapeWorker` makes the same kind of draws for
  its sub-environments): one `random_seed` for the partition, then one per
  sub-env at creation and at every resample; one per sub-env on `reset(seed)`.
- On `reset`, only truncations are cleared; rewards and terminals keep their last values (reference behaviour).
- Every `resample_frequency` ticks a step marks all rows truncated and masked without other changes; the next step
  ignores its actions, recreates the sub-environments and clears rewards, terminals and truncations.
- Masks start at 1 for every row (vector.py:249), then the simulator owns them.
- The float16 transport rounds to nearest even exactly like torch's cast on x86 (checked on torch-exported vectors,
  including NaN, infinities and subnormals).

## Tests and goldens

`tests/env/`: `test_numpy_rng` (numpy vectors), `test_float16` (torch vectors), `test_env_metrics`,
`test_cpu_topology`, `test_env_config`, `test_drive_worker`, `test_env_pool`, `test_tape_worker` (the tape config, a
worker against tape environments driven by hand, reseeding, float16 rows, the lean step's count and its switch, the
dataset weights, the at-fault option, what a source refuses, every page of an open source's store mapped),
`test_env_pool_replay` (a pool with tape workers: the rows and batches, the self-play workers against the pool
without tape workers, the tape workers against workers driven by hand with the pool's seeds, the two kinds'
separate logs, float16, independent batches, pinning with and without executors, refusals; both on a store packed
from the fixtures of `tests/replay`), `test_env_trace_parity` (8-map cases,
labels cpu/parity) and `test_env_trace_parity_maps128` (YAML default config, labels parity/slow, about 45 s and 5 GB,
release only). Each trace case runs twice: through `DriveWorker` + `sim_api.h` on one thread (emulating vector.py's
protocol) and through the threaded `EnvPool`, and compares every recv's CRC32 of every stream plus the final metrics
(bitwise).

Trace cases (`tests/golden/sim/trace_<case>.txt`; `TRACE_CASES` of the removed exporter `tools/export_sim_goldens.py`,
git history): float32 transport with a mid-run reset to a new seed; float16 with pinned workers and cache-domain
shares (derived from the topology when the machine's CPU affinity matches the recording, else replayed from the
golden) and a reset without seed; one worker; six workers in three batches;
resampling every 25 ticks without preload; the YAML default with 96 agents and short scenarios (128 maps, float16,
pinned); and `default_scenario_end`, one training worker exactly as the full runs have it (the YAML default with
nothing overridden: 1,024 agents in sub-environments of up to 150, scenarios of 1,200 steps that the simulator
restarts itself) for 1,350 steps, so that every sub-environment passes the end of its first, randomly shortened
scenario and the early ones the end of a full-length one. It is the only case at the full runs' size and the only one
that runs past a full-length scenario.

A trace file holds the case's inputs (the env overrides, the vec settings, the action seed, for pinned cases the
recording machine's CPUs and map shares, the resets between the recvs) and its outputs (one recv line per recv with
the CRC32 of every stream, the final metrics); `tests/env/trace_golden.hpp` documents the format. The committed
outputs are the Python reference's, recorded by `tools/export_sim_goldens.py` until 2026-11-25 (git history).
Regenerating them from this repository's code: `tools/regenerate_goldens.sh test_env_trace_parity` (both executables;
`tests/golden/README.md`). In the golden update mode the drive-worker run writes the recv and metric lines and keeps
the inputs; the `EnvPool` run then compares with them. Regenerated traces pin this code's earlier results, no longer
the reference's: a change of what the simulator computes is a departure from the reference (README.md section 3,
the simulator's rule). `tests/env/env_throughput.cpp` measures agent steps per second of this pool (its counterpart
for the reference, `tools/measure_reference_env_throughput.py`, went on 2026-11-25; git history). Its `tape` mode
steps one tape worker on a packed store on one thread, as `single` steps one `DriveWorker`: the two times per row
say what a replay row costs against a self-play row, and `SPC_REPLAY_PLACE_ALL` steps it without the lean step. It
also prints the time per step of each quarter of the run, the page faults and the system time of the steps, and how
much of the process is in transparent huge pages.

## Known limitations

- The training pool is training mode only. The self-play evaluation has its own worker and pool (`eval_worker.hpp`,
  `eval_pool.hpp`, gigaflow benchmarks only), bit-identical to the reference's eval loop for equal actions
  (`tests/env/test_eval_trace_parity.cpp`, goldens `tests/golden/eval/trace_*.txt`, recorded from the reference by
  `tools/export_eval_goldens.py trace` until 2026-11-25, git history; written by `test_eval_config` and this test in
  the golden update mode: every stream at every step and every episode summary, through the workers directly and
  through the pool with one batch and with a batch per worker). The replay capture of the failure
  re-runs is checked against the reference's capture in `tests/eval/test_eval_replay.cpp`. Co-simulation is not
  ported.
- Hangs inside the simulator are not detected (the reference only detects dead processes); a crash in a worker
  thread ends the whole process.
- `numpy_integers_int64_closed` ports only numpy's 64-bit path (ranges wider than 2^32), the only one the env uses.
