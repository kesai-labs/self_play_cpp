// The env workers of a self-play evaluation: vector.py's Multiprocessing backend as rl.py _run_eval_rollout uses it
// (one eval-mode Drive per worker, each with its own scenario window, float32 observations), with threads instead of
// processes. The training pool is env_pool.hpp; this one has eval_worker.hpp workers, no float16 transport and no
// metrics, and hands out the finished episodes instead.
//
//     EvalPool *pool = eval_pool_create(env_config, pool_config);  // workers create their first batches
//     eval_pool_reset(pool, seed);                    // vecenv.reset(seed): every worker resets, waits for all
//     loop over batches b = 0, 1, ..., batch_count - 1, again and again:
//         EvalBatch batch = eval_pool_recv(pool, b);  // waits for batch b's workers (after the reset: at once)
//         ... policy on batch.observations, the episodes the batch's last step finished ...
//         eval_pool_send(pool, b, actions);           // copies the actions, starts the step, returns
//     eval_pool_destroy(pool);
//
// With one batch (workers_per_batch = worker count) this is the reference's eval loop: every step waits for all
// workers. With more, the workers of one batch simulate while the policy serves another. Each worker sees the same
// command sequence either way (create, reset(seed_i), step, step, ...), so the episodes do not depend on the batching
// or on thread timing, only the actions do.
//
// Seeds: worker i is created with spawn_child_seeds(pool seed, n)[i] and reset with spawn_child_seeds(reset seed,
// n)[i], as vector.py does.
//
// Threads: call every eval_pool_* function from one thread. Worker threads touch only their own rows. A worker that
// fails (a map that does not load, ...) makes eval_pool_create, eval_pool_reset or eval_pool_recv throw EnvError
// naming the worker; the pool can then only be destroyed.
#pragma once

#include "env/env_config.hpp"
#include "env/eval_worker.hpp"
#include "sim/sim_api.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace spc {

struct EvalPoolConfig {
    // one per worker: its scenario window (evaluation_utils plan), or for a failure re-run its pairs (all windows then
    // have map_indices, _plan_failure_replay_workers)
    std::vector<EvalWindow> windows;
    std::optional<int> max_scenarios_per_batch;  // drive.py max_scenarios_per_batch for every worker
    uint64_t seed = 0;                // vec.seed: worker i is created with spawn_child_seeds(seed, n)[i]
    int workers_per_batch = 0;        // divides the worker count; the worker count = the reference's single batch
    // Restrict worker i to one hardware thread of the calling thread's CPUs (plan_worker_pinning, one thread per
    // worker, cores round-robin over the L3 domains); false leaves placement to the kernel.
    bool pin_workers = false;
    bool capture_replay = false;      // every episode carries its replay capture (eval_worker.hpp)
};

// Views into pool-owned arrays for the rows of one batch, valid until the batch is sent (its workers then write the
// next step into them), eval_pool_reset or eval_pool_destroy.
struct EvalBatch {
    int first_agent_row = 0;        // first row of the batch in the pool's arrays
    int agent_row_count = 0;        // workers_per_batch * env.num_agents
    const float *observations = nullptr;  // [agent_row_count][row_float_count]
    const float *rewards = nullptr;       // [agent_row_count]
    const uint8_t *terminals = nullptr;   // [agent_row_count], 0 or 1
    const uint8_t *truncations = nullptr; // [agent_row_count], 0 or 1 (1 on the first step of a new batch)
    // Episodes the batch's last step finished, worker after worker, each worker's in sub-environment order (= the
    // order of the reference's info list); empty after a reset and between batch ends.
    std::span<const EvalEpisode> episodes;
    int exhausted_worker_count = 0;  // workers of this batch whose window is done
};

struct EvalPool;

// Validates the config and the windows, lists the maps, preloads the map cache when env.preload_map_cache, starts
// the workers and waits until each has created its first batch. Throws EnvError.
EvalPool *eval_pool_create(const SimEnvConfig &env_config, const EvalPoolConfig &pool_config);
// vecenv.reset(seed): waits for every in-flight step, then resets every worker and waits for all.
void eval_pool_reset(EvalPool *pool, uint64_t seed);
// Waits for batch b's workers and returns the batch. Requires a reset first; a batch is received at most once per
// step (recv, send, recv, ...).
EvalBatch eval_pool_recv(EvalPool *pool, int batch_index);
// actions: [agent_row_count][2] float32 for that batch, each in [-1, 1] (checked); copied before the call returns.
void eval_pool_send(EvalPool *pool, int batch_index, const float *actions);
// Waits for in-flight steps, stops the workers, releases the map cache preload, frees the buffers. nullptr is ignored.
void eval_pool_destroy(EvalPool *pool);

// ---- Facts about the pool
int eval_pool_worker_count(const EvalPool *pool);
int eval_pool_batch_count(const EvalPool *pool);
int eval_pool_batch_agent_count(const EvalPool *pool);  // workers_per_batch * env.num_agents
ObservationLayout eval_pool_observation_layout(const EvalPool *pool);
const std::vector<std::string> &eval_pool_map_files(const EvalPool *pool);  // what EvalEpisode::map_index indexes
// The float32 observation rows of all workers, [worker_count * num_agents][row_float_count]; page-aligned, a whole
// number of pages long, stable for the pool's lifetime (the caller may page-lock it for the GPU).
std::span<float> eval_pool_observation_buffer(EvalPool *pool);

}  // namespace spc
