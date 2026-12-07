// The env pool: the port of vector.py's Multiprocessing backend (PufferDrive opengigaflow/vector.py:264-512) with
// threads instead of processes. worker_count worker threads each own one DriveWorker (= one Python Drive object of
// env.num_agents agents) and are stepped in batches of workers_per_batch workers, in the reference's fixed order.
//
// Protocol (the trainer's rollout loop, rl.py PPOTrainer.evaluate):
//     env_pool_async_reset(pool, seed);          // every worker resets; the first recv returns batch 0
//     loop: batch = env_pool_recv(pool);         // blocks until that batch's workers have finished their command
//           ... policy forward on batch ...
//           env_pool_send(pool, actions);        // starts stepping the batch last received, returns immediately
// recv returns batch 0, 1, ..., worker_count / workers_per_batch - 1, then 0 again. While the trainer works on one
// batch, the others simulate. async_reset may be called at any time: it first waits for every in-flight command
// (their env logs are discarded, as in the reference) and makes the next recv return batch 0.
//
// Threads: every env_pool_* function must be called from one driver thread (the pool is not thread-safe). Worker
// threads touch only their own rows. Results never depend on thread timing: each worker sees the same command
// sequence as its Python process would.
//
// Buffers: pool-owned, page-aligned, one row per agent (all workers' agents, worker after worker), allocated once at
// creation; how long the views of an EnvBatch stay valid is stated at the struct.
//
// Log replay (not in the reference; EnvPoolConfig::replay_workers_per_batch, tape_worker.hpp): every env batch then
// ends with tape workers, whose rows are single-ego log-replay sub-environments. They are workers like the others
// for the protocol and the buffers (rows in batch order: a batch's self-play workers, then its tape workers), and
// apart from them in everything that is the self-play workers' own: seeds, CPUs, map shares, env logs.
// Nothing is allocated and no lock is taken per step besides the futex wake/sleep of futex_sequence.hpp.
//
// Failures: a worker that cannot create or recreate its scenarios (bad map, ...) makes env_pool_create,
// env_pool_recv or env_pool_async_reset throw EnvError with the worker index and reason instead of hanging; the pool
// can then only be destroyed. Protocol misuse (recv without reset, send without recv, bad actions) fails a check.
#pragma once

#include "env/env_config.hpp"
#include "env/env_metrics.hpp"
#include "env/tape_worker.hpp"
#include "sim/sim_api.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace spc {

struct EnvPoolConfig {
    int worker_count = 0;           // vec.num_envs (= vec.num_workers): one Drive of env.num_agents agents each
    int workers_per_batch = 0;      // vec.batch_size after "auto" (= max(worker_count / 2, 1)); divides worker_count
    std::optional<uint64_t> seed;   // vec seed after derive_rank_seeds; nullopt = OS entropy for every worker
    bool pin_workers = false;       // vector.py pin_workers: one hardware thread per worker, a core for the driver
    // With pin_workers: true keeps the last core free of workers for a busy-waiting driver thread, as vector.py
    // does; false gives every core to the workers, for a driver thread that sleeps while it waits (DriverCore in
    // cpu_topology.hpp). env_pool_bind_driver_thread is then a no-op.
    bool reserve_driver_core = true;
    // With pin_workers: false = one hardware thread per worker (vector.py); true = a worker may run on any
    // hardware thread of its L3 cache domain (WorkerAffinity in cpu_topology.hpp).
    bool workers_float_in_cache_domain = false;
    // With pin_workers and more workers than hardware threads: false = the workers beyond the last whole pass over
    // the hardware threads take the first threads of the plan's order (vector.py); true = they go to the cache
    // domains with the fewest workers per hardware thread (WorkerSpread in cpu_topology.hpp).
    bool even_worker_spread = false;
    // Not in the reference (runtime.worker_executors). With pin_workers: false = one thread per worker, as vector.py
    // has one process per worker; with more workers than hardware threads the kernel then time-slices two or three
    // workers of different batches on a hardware thread in whatever phase they arrive, a step takes one to two step
    // times, and each batch waits for its slowest worker. true = one executor thread per hardware thread; the workers
    // of a cache-domain piece queue their commands, and the piece's executors run them one after the other, each
    // from start to end; an executor whose piece has nothing queued runs a command that waits in a piece that was
    // planned clearly fuller than its own (the reference's plan crowds small pieces, WorkerSpread).
    // Every worker still sees its own command sequence, so the data is the same; the hardware threads stay busy
    // (dev PC, 64 workers on 32 threads: 94 % against 77 %, rollouts 8 % shorter).
    bool worker_executors = false;
    bool observations_float16 = false;  // train.rollout_dtype float16: transport observations as IEEE half
    // Workers compute observations with the reference's functions instead of the exact AVX-512 versions
    // (drive_worker.hpp, sim/fast_observations.h): the same values, slower.
    bool reference_observations = false;
    // Which red lights count in the self-play workers (sim_vec_env_set_red_light_rule; extensions.red_light_rule). The
    // replay workers take ReplaySettings::red_light_rule.
    int red_light_rule = SIM_RED_LIGHT_RULE_LINES;
    // Cache-domain shares that replace the ones derived from the CPU topology (vector.py passes the shares only
    // when pinning). Tests use it to replay a trace recorded on another machine; empty = derive when pinning.
    std::vector<CacheDomainShare> cache_domain_shares_override;
    // Not in the reference (runtime.dedicated_maps): every worker simulates one map, from this rank's slice
    // map_shard_index / map_shard_count of the first env.num_maps maps, handed out along the workers' cache domains
    // (dedicated_map_shares in cpu_topology.hpp). Replaces the cache-domain shares above.
    bool dedicated_maps = false;
    // Not in the reference (runtime.deterministic). A pinned pool deals its hardware threads to the workers cache
    // domain after cache domain (WorkerOrder::by_cache_domain) instead of in the reference's order. With dedicated
    // maps the maps then go to the same workers as in a pool that does not pin, so the pool collects the same data
    // pinned or not and on whichever CPUs it runs: the worker's index alone decides its map. It costs speed: an env
    // batch then lies in one cache domain or two instead of in all (cpu_topology.hpp). Without dedicated maps the
    // reference's shares still follow the cache domains, and the data still depends on the CPUs.
    bool worker_order_by_cache_domain = false;
    int map_shard_index = 0;
    int map_shard_count = 1;
    // Not in the reference (extensions.log_replay). Every env batch gets this many tape workers after its
    // workers_per_batch self-play workers: each a worker of env.num_agents rows like those, every row a sub-environment
    // of its own on a scenario of `replay`'s store with the config tape_env_config derives from the pool's. 0: none,
    // and the pool is the reference's. The self-play workers are the same with any number of tape workers: the child
    // seeds are spawned for all workers and the self-play workers take the first worker_count of them; the pinning
    // plan and the map shares are made for the self-play workers, and each tape worker then goes to the cache domain
    // with the fewest workers per CPU (plan_extra_workers; no CPUs of its own without pin_workers). What a batch's
    // actions are for the self-play rows depends on the rows before them, though: the trainer draws them by row.
    int replay_workers_per_batch = 0;
    ReplaySettings replay;  // read only with replay_workers_per_batch > 0
};

// Views into pool-owned arrays for the rows of one batch. The row arrays are valid until the batch's actions are
// sent (its workers then write the next step into them), the logs until the recv after the next one; both end at
// async_reset and destroy.
struct EnvBatch {
    int first_agent_row;             // first row of the batch in the whole-pool arrays
    // (workers_per_batch + replay_workers_per_batch) * env.num_agents: the self-play workers' rows, then the tape
    // workers' (the last env_pool_replay_batch_agent_count rows)
    int agent_row_count;
    const uint16_t *observations_float16;  // [agent_row_count][row_float_count] IEEE half bits; nullptr unless float16
    const float *observations_float32;     // [agent_row_count][row_float_count]; nullptr when float16
    const float *rewards;            // [agent_row_count]
    const uint8_t *terminals;        // [agent_row_count], 0 or 1
    const uint8_t *truncations;      // [agent_row_count], 0 or 1
    const uint8_t *masks;            // [agent_row_count], 0 or 1: 0 = the next action is not trained on
    // [log_count] env logs of this batch's self-play workers, worker order (also in drain_metrics); the tape workers'
    // logs are in env_pool_drain_replay only
    const SimLogValues *logs;
    int log_count;
};

// The transport observation buffer of all agents, [agent_count][row_float_count] of float16 (or float32 without
// compression); stable for the pool's lifetime. The trainer page-locks it with cudaHostRegister.
struct EnvPoolObservationBuffer {
    void *data;
    size_t byte_count;  // a multiple of the page size; data is page-aligned
};

// All host-to-device transport buffers of the pool (observations, rewards, terminals, truncations, masks) for
// page-locking via cudaHostRegister so step copies avoid pageable host staging.
struct EnvPoolPinnedBuffers {
    EnvPoolObservationBuffer observations;
    EnvPoolObservationBuffer rewards;
    EnvPoolObservationBuffer terminals;
    EnvPoolObservationBuffer truncations;
    EnvPoolObservationBuffer masks;
};

struct EnvPool;

// Validates the config (env_config_error), lists the maps, preloads the map cache when env.preload_map_cache,
// starts the workers and waits until every worker has created its sub-environments. Throws EnvError.
EnvPool *env_pool_create(const SimEnvConfig &env_config, const EnvPoolConfig &pool_config);
// vector.py async_reset(seed): seed nullopt = reset without reseeding (the reference's seed=None).
void env_pool_async_reset(EnvPool *pool, std::optional<uint64_t> seed);
// Waits for the next batch's workers and returns the batch (batches come round-robin: workers 0.., then the next
// workers_per_batch, ...). vector.py allows one received batch at a time; here a second, different batch may be
// received while the first still waits for its actions, so that the driver can move the second batch's
// observations to the GPU while the GPU computes the first batch's actions. A third recv, or a recv of the batch
// that still waits (a pool with a single batch), fails a check.
EnvBatch env_pool_recv(EnvPool *pool);
// True when env_pool_recv is allowed now and would return without waiting.
bool env_pool_next_batch_ready(const EnvPool *pool);
// actions: [agent_row_count][2] float32 in [-1, 1] for the batch received first among those that wait for actions
// (copied before the call returns); steps that batch's workers.
void env_pool_send(EnvPool *pool, const float *actions);
// ---- Independent batches (not in the reference)
// Each batch can be received and sent on its own, in any order relative to the other batches, and different
// threads may serve different batches at the same time (one thread per batch at a time). The trainer's collector
// threads use this: every batch cycles between its workers and the GPU at its own pace instead of waiting for its
// turn. A batch must not be driven through both interfaces at once; between two rollouts either may be used.
// Workers see the same command sequences as with env_pool_recv / env_pool_send.
int env_pool_batch_count(const EnvPool *pool);  // worker_count / workers_per_batch
// True when env_pool_recv_batch would return without waiting.
bool env_pool_batch_ready(const EnvPool *pool, int batch_index);
// Waits for the batch's workers and returns the batch; its logs stay valid until the batch's next recv.
EnvBatch env_pool_recv_batch(EnvPool *pool, int batch_index);
// actions: [agent_row_count][2] float32 in [-1, 1] for that batch (copied before the call returns); steps it.
void env_pool_send_batch(EnvPool *pool, int batch_index, const float *actions);

// Adds every env log received since the last drain into *sums (merge), then forgets them. The reference
// accumulates log by log into sums it clears once per log interval: drain once per interval into cleared sums to
// get its values bit for bit. Logs received through the independent-batch interface are summed per batch and
// merged in batch order, which is reproducible but adds in another order than the reference. Call it from the
// driver thread while no other thread serves a batch.
void env_pool_drain_metrics(EnvPool *pool, EnvMetricSums *sums);
// The same for the tape workers: merges their env logs received since the last drain into *sums and adds what their
// steps since then did to *stats (SimTapeStats: episodes begun, steps simulated, replayed agents placed, episodes
// ended as not at fault), then forgets both. Nothing to add without tape workers. Same threading rule.
void env_pool_drain_replay(EnvPool *pool, EnvMetricSums *sums, SimTapeStats *stats);
// Waits for in-flight commands, stops the workers, releases the map cache preload, frees the buffers.
void env_pool_destroy(EnvPool *pool);

// ---- Facts about the pool
ObservationLayout env_pool_observation_layout(const EnvPool *pool);
int env_pool_agent_count(const EnvPool *pool);        // all rows: every worker's env.num_agents, tape workers included
int env_pool_batch_agent_count(const EnvPool *pool);  // the rows of one batch: its self-play and its tape workers'
// The tape workers' rows: of the whole pool, and of one batch (its last rows). 0 without tape workers.
int env_pool_replay_agent_count(const EnvPool *pool);
int env_pool_replay_batch_agent_count(const EnvPool *pool);
// For the log, with tape workers: describe_replay_source and how many tape workers each cache domain of the plan
// took ("...; 32 tape workers, 4 per batch of 16 self-play workers; per cache domain: 1, 9, 9, 9, 4"; the last part
// only with pin_workers). Empty without tape workers.
std::string env_pool_replay_text(const EnvPool *pool);
// For the log, with tape workers: describe_replay_source_load, what opening the store and its maps took. Empty
// without tape workers.
std::string env_pool_replay_load_text(const EnvPool *pool);
// The size of the store's file, every page of which the process maps (replay_source_open); 0 without tape workers.
uint64_t env_pool_replay_store_bytes(const EnvPool *pool);
EnvPoolObservationBuffer env_pool_observation_buffer(EnvPool *pool);
EnvPoolPinnedBuffers env_pool_pinned_buffers(EnvPool *pool);
const std::vector<int> &env_pool_worker_cpus(const EnvPool *pool);   // self-play workers; empty unless pin_workers
const std::vector<int> &env_pool_driver_cpus(const EnvPool *pool);   // empty unless pin_workers and > 1 core
// describe_worker_plan of the pool's pinning plan (cpu_topology.hpp), for the log; empty unless pin_workers
std::string env_pool_worker_plan_text(const EnvPool *pool);
// The hardware thread of every executor as the executor itself recorded it after pinning, group after group (tests);
// empty without worker_executors.
std::vector<int> env_pool_executor_cpus(const EnvPool *pool);
// How many commands so far were run by an executor of another cache-domain piece than their worker's (one that had
// nothing queued of its own and whose piece was planned clearly less full); 0 without worker_executors.
int64_t env_pool_helped_command_count(const EnvPool *pool);
const std::vector<CacheDomainShare> &env_pool_worker_shares(const EnvPool *pool);  // empty when no share applies
// The CPUs each worker could run on after pinning, as recorded by the worker's thread itself or, with
// worker_executors, by the executors of its cache-domain piece (tests). One entry per worker in row order: a batch's
// self-play workers, then its tape workers.
const std::vector<std::vector<int>> &env_pool_worker_affinities(const EnvPool *pool);

// vector.py bind_driver_thread / release_driver_thread: move the calling thread onto the core kept free of pinned
// workers, and back to its previous CPUs. No-ops without a driver core.
void env_pool_bind_driver_thread(EnvPool *pool);
void env_pool_release_driver_thread(EnvPool *pool);

}  // namespace spc
