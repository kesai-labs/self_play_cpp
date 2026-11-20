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
// creation; EnvBatch views stay valid until the next env_pool_recv, env_pool_async_reset or env_pool_destroy.
// Nothing is allocated and no lock is taken per step besides the futex wake/sleep of std::atomic wait/notify.
//
// Failures: a worker that cannot create or recreate its scenarios (bad map, ...) makes env_pool_create,
// env_pool_recv or env_pool_async_reset throw EnvError with the worker index and reason instead of hanging; the pool
// can then only be destroyed. Protocol misuse (recv without reset, send without recv, bad actions) fails a check.
#pragma once

#include "env/env_config.hpp"
#include "env/env_metrics.hpp"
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
    bool observations_float16 = false;  // train.rollout_dtype float16: transport observations as IEEE half
    // Cache-domain shares that replace the ones derived from the CPU topology (vector.py passes the shares only
    // when pinning). Tests use it to replay a trace recorded on another machine; empty = derive when pinning.
    std::vector<CacheDomainShare> cache_domain_shares_override;
};

// Views into pool-owned arrays for the rows of one batch; valid until the next recv, async_reset or destroy.
struct EnvBatch {
    int first_agent_row;             // first row of the batch in the whole-pool arrays
    int agent_row_count;             // workers_per_batch * env.num_agents
    const uint16_t *observations_float16;  // [agent_row_count][row_float_count] IEEE half bits; nullptr unless float16
    const float *observations_float32;     // [agent_row_count][row_float_count]; nullptr when float16
    const float *rewards;            // [agent_row_count]
    const uint8_t *terminals;        // [agent_row_count], 0 or 1
    const uint8_t *truncations;      // [agent_row_count], 0 or 1
    const uint8_t *masks;            // [agent_row_count], 0 or 1: 0 = the next action is not trained on
    const SimLogValues *logs;        // [log_count] env logs of this batch, worker order (also in drain_metrics)
    int log_count;
};

// The transport observation buffer of all agents, [agent_count][row_float_count] of float16 (or float32 without
// compression); stable for the pool's lifetime. The trainer page-locks it with cudaHostRegister.
struct EnvPoolObservationBuffer {
    void *data;
    size_t byte_count;  // a multiple of the page size; data is page-aligned
};

struct EnvPool;

// Validates the config (env_config_error), lists the maps, preloads the map cache when env.preload_map_cache,
// starts the workers and waits until every worker has created its sub-environments. Throws EnvError.
EnvPool *env_pool_create(const SimEnvConfig &env_config, const EnvPoolConfig &pool_config);
// vector.py async_reset(seed): seed nullopt = reset without reseeding (the reference's seed=None).
void env_pool_async_reset(EnvPool *pool, std::optional<uint64_t> seed);
EnvBatch env_pool_recv(EnvPool *pool);
// actions: [agent_row_count][2] float32 in [-1, 1] for the batch last received (copied before the call returns).
void env_pool_send(EnvPool *pool, const float *actions);
// Adds every env log received since the last drain into *sums (merge), then forgets them. The reference
// accumulates log by log into sums it clears once per log interval: drain once per interval into cleared sums to
// get its values bit for bit.
void env_pool_drain_metrics(EnvPool *pool, EnvMetricSums *sums);
// Waits for in-flight commands, stops the workers, releases the map cache preload, frees the buffers.
void env_pool_destroy(EnvPool *pool);

// ---- Facts about the pool
ObservationLayout env_pool_observation_layout(const EnvPool *pool);
int env_pool_agent_count(const EnvPool *pool);     // worker_count * env.num_agents
int env_pool_batch_agent_count(const EnvPool *pool);  // workers_per_batch * env.num_agents
EnvPoolObservationBuffer env_pool_observation_buffer(EnvPool *pool);
const std::vector<int> &env_pool_worker_cpus(const EnvPool *pool);   // empty unless pin_workers
const std::vector<int> &env_pool_driver_cpus(const EnvPool *pool);   // empty unless pin_workers and > 1 core
const std::vector<CacheDomainShare> &env_pool_worker_shares(const EnvPool *pool);  // empty when no share applies
// The CPUs each worker thread could run on after pinning, as recorded by the worker itself (tests).
const std::vector<std::vector<int>> &env_pool_worker_affinities(const EnvPool *pool);

// vector.py bind_driver_thread / release_driver_thread: move the calling thread onto the core kept free of pinned
// workers, and back to its previous CPUs. No-ops without a driver core.
void env_pool_bind_driver_thread(EnvPool *pool);
void env_pool_release_driver_thread(EnvPool *pool);

}  // namespace spc
