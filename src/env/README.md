# env: from the simulator to the trainer

Everything between `sim/sim_api.h` and the trainer: the reference's Python env layer (`drive.py`'s `Drive` object,
`vector.py`'s Multiprocessing backend, the seed chain, the metric aggregation) in C++, with threads instead of worker
processes. For equal seeds and actions the observation, reward, terminal, truncation and mask streams, the env logs
and the final `environment/*` metrics are bit-identical to the reference (tests/env/test_env_trace_parity*.cpp).

## Files

| File | Port of (PufferDrive at sim/REFERENCE_COMMIT) | What it does |
|---|---|---|
| `numpy_rng.{hpp,cpp}` | numpy 2.5.1 `SeedSequence`, `PCG64`, `Generator.integers` (int64, ranges > 2^32) | Exact numpy streams. |
| `seed_chain.{hpp,cpp}` | `vector.py:18-21` `spawn_child_seeds`, `rl.py:1214-1220` `derive_rank_seeds` | Worker and rank seeds. |
| `env_config.{hpp,cpp}` | `drive.py` `num_obs`, `cache_domain_map_files` (drive.py:19-24), map list (drive.py:409-412); `config_schema.py` `DriveEnvConfig` constraints, env cross-field rules (config_schema.py:513-552), `_validate_map_resources` | `ObservationLayout`, `env_config_error`, `list_map_files`, `resolve_map_dir`, `EnvError`. |
| `drive_worker.{hpp,cpp}` | `drive.py` class `Drive` (training mode): `__init__`/`_create_env_batch` (drive.py:28-504), `reset` (657-668), `step` (670-719), `close`, `preload_shared_resources` | One worker = one Python Drive object. |
| `env_pool.{hpp,cpp}` | `vector.py` `Multiprocessing` (vector.py:264-512) and `_worker_process` (207-261) | The threaded pool the trainer uses. |
| `cpu_topology.{hpp,cpp}` | `vector.py:163-204` `read_cpu_cores`, `plan_worker_cpus`, `cache_domain_shares`; `vector.py:355-363`; `rl.py` `parse_cpulist`, `rank_core_share` | Pinning plan, driver core, cache-domain shares, affinity syscalls. |
| `env_metrics.{hpp,cpp}` | `utils.py` `accumulate_environment_metric` / `finalize_environment_metrics`, `rl.py:404-409` (weights) and `mean_and_log:715-731` (rank merge) | `EnvMetricSums`. |
| `futex_sequence.{hpp,cpp}` | (none) | The pool's wake/sleep: release store + `FUTEX_WAKE`, acquire load + `FUTEX_WAIT`. |
| `float16.{hpp,cpp}` | `vector.py:259-260` torch `copy_` float32 -> float16 | AVX-512 `VCVTPS2PH`, round to nearest even. |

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

- **Ownership and lifetimes:** the pool owns every buffer: observations (float32 always, float16 when compressing),
  actions, rewards, terminals, truncations, masks, one row per agent, worker after worker, page-aligned, allocated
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
- **Order and determinism:** `recv` returns batch 0, 1, ..., then 0 again; after `async_reset` the next `recv` is
  batch 0. `send` steps the batch last received. Each worker sees exactly the command sequence its Python process
  would (create, reset(seed_i), step, ...), so results never depend on thread timing; only the cache-domain shares
  depend on the machine (CPU topology), as in the reference.
- **Failures:** a worker that cannot (re)create its scenarios throws `spc::EnvError` from `env_pool_create`,
  `env_pool_recv` or `env_pool_async_reset` ("env worker <i> failed: <reason>"); the pool can then only be
  destroyed. Config and map problems throw `EnvError` from `env_pool_create` before any worker starts. Protocol
  misuse (recv without reset, two recvs without send, first actions outside [-1, 1]) fails an `SPC_CHECK`.
- **Seeding:** the reference passes `env_seed` from `derive_rank_seeds(vec.seed, train.seed, world_size, rank)` as
  the pool seed, and the trainer's `train.seed` (times world size plus rank under DDP) to `async_reset`. Worker `i`
  gets `spawn_child_seeds(seed, n)[i]` at creation and `spawn_child_seeds(reset_seed, n)[i]` at every reset;
  `nullopt` means OS entropy (creation) or no reseed (reset), like Python's `None`.
- **Metrics:** `env_pool_drain_metrics` adds the pool's sums into the caller's. The pool accumulates log by log in
  recv order (= the reference trainer's order); draining into cleared sums once per log interval reproduces the
  reference values bit for bit. Logs of commands that `async_reset` drains are dropped, as in the reference.
  `is_uncharted_env_metric` names the keys the reference trainer does not chart.

## Invariants worth knowing

- `DriveWorker` is the only place that draws from numpy streams: one `random_seed` for the partition, then one per
  sub-env at creation and at every resample; one per sub-env on `reset(seed)`.
- On `reset`, only truncations are cleared; rewards and terminals keep their last values (reference behaviour).
- Every `resample_frequency` ticks a step marks all rows truncated and masked without other changes; the next step
  ignores its actions, recreates the sub-environments and clears rewards, terminals and truncations.
- Masks start at 1 for every row (vector.py:249), then the simulator owns them.
- The float16 transport rounds to nearest even exactly like torch's cast on x86 (checked on torch-exported vectors,
  including NaN, infinities and subnormals).

## Tests and goldens

`tests/env/`: `test_numpy_rng` (numpy vectors), `test_float16` (torch vectors), `test_env_metrics`,
`test_cpu_topology`, `test_env_config`, `test_drive_worker`, `test_env_pool`, `test_env_trace_parity` (8-map cases,
labels cpu/parity) and `test_env_trace_parity_maps128` (YAML default config, labels parity/slow, about 30 s and 5 GB,
release only). Each trace case runs twice: through `DriveWorker` + `sim_api.h` on one thread (emulating vector.py's
protocol) and through the threaded `EnvPool`, and compares every recv's CRC32 of every stream plus the final metrics
(bitwise).

Trace cases (tools/export_sim_goldens.py `TRACE_CASES`): float32 transport with a mid-run reset to a new seed; float16
with pinned workers and cache-domain shares (derived from the topology when the machine's CPU affinity matches the
recording, else replayed from the golden) and a reset without seed; one worker; six workers in three batches;
resampling every 25 ticks without preload; the YAML default (128 maps, float16, pinned).

Regenerate (reference venv, from the reference root; writes only into this repo):

```
cd /home/jaeger/ordnung/internal/PufferDrive && systemd-run --user --scope -p MemoryMax=12G -p MemorySwapMax=0 \
    .venv/bin/python /home/jaeger/ordnung/internal/self_play_cpp/tools/export_sim_goldens.py all [--dump-raw]
```

`--dump-raw` also writes the raw arrays to the gitignored `tests/golden_large/sim/` for debugging a mismatch;
`--binding <so>` replays with another build of `binding.c` (the installed one and a rebuild from the commit's
sources give identical traces); `--output-dir` writes elsewhere. `tests/env/env_throughput.cpp` and
`tools/measure_reference_env_throughput.py` measure agent steps per second of this pool and of the reference.

## Known limitations

- Training mode only: eval mode, eval batching, replay capture and co-simulation are not ported.
- Hangs inside the simulator are not detected (the reference only detects dead processes); a crash in a worker
  thread ends the whole process.
- `numpy_integers_int64_closed` ports only numpy's 64-bit path (ranges wider than 2^32), the only one the env uses.
