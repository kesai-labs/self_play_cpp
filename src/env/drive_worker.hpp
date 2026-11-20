// One worker of the env pool: the port of the Python Drive object (PufferDrive opengigaflow/ocean/drive/drive.py,
// class Drive) in training mode. It owns the numpy RNG that seeds map sampling and the sub-environments, the
// sub-environment vector (sim_api.h SimVecEnv) and the resample state; the agent buffers belong to the caller.
//
//   drive_worker_create   Drive(**env, buf=buffers, seed=seed[, cache_domain_share=share])   drive.py:28-504
//   drive_worker_reset    Drive.reset(seed)                                                  drive.py:657-668
//   drive_worker_step     Drive.step(actions) with actions already in buffers.actions        drive.py:670-719
//   drive_worker_destroy  Drive.close()                                                      drive.py:917-924
//
// Not thread-safe: one thread at a time per worker (different workers may run concurrently). Creation, resampling
// and destruction touch the simulator's map cache, which sim.c serialises internally.
#pragma once

#include "env/env_config.hpp"
#include "env/numpy_rng.hpp"
#include "sim/sim_api.h"

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace spc {

struct DriveWorker {
    SimEnvConfig env_config;
    std::vector<std::string> map_files;            // drive.py self.map_files (after the cache-domain selection)
    std::vector<const char *> map_file_pointers;   // C view of map_files for sim_api.h
    int num_maps;                                  // drive.py self.num_maps: maps sampled from map_files[0, num_maps)
    Pcg64 rng;                                     // drive.py self.rng = np.random.default_rng(seed)
    SimAgentBuffers buffers;                       // caller-owned rows [num_agents]; see SimAgentBuffers
    SimVecEnv *vec_env;                            // drive.py self.c_envs; owned
    int env_count;                                 // drive.py self.num_envs: sub-environments
    int tick;                                      // drive.py self.tick: steps since the last (re)sample or reset
    bool resample_pending;                         // drive.py self._resample_pending
    // _create_env_batch scratch, sized once at creation: [num_agents + 1], [num_agents], [num_agents]
    std::vector<int> agent_offsets;
    std::vector<int> map_ids;
    std::vector<uint64_t> env_seeds;
};

// map_files: list_map_files(env_config). seed: nullopt = numpy's OS entropy (default_rng(None)). share: the worker's
// cache-domain share (vector.py passes it when pinning), which restricts it to cache_domain_map_files of the first
// num_maps maps. Validates the config like the Drive constructor (sim_validate_env_config). Throws EnvError.
DriveWorker *drive_worker_create(const SimEnvConfig &env_config, std::span<const std::string> map_files,
                                 std::optional<uint64_t> seed, std::optional<CacheDomainShare> share,
                                 SimAgentBuffers buffers);

// With a seed: rng = default_rng(seed) and every sub-env is reseeded with a fresh random_seed draw; without: the
// sub-envs reset on their own seed streams. Clears the truncations and the resample state; rewards and terminals
// keep their last values, as in the reference.
void drive_worker_reset(DriveWorker &worker, std::optional<uint64_t> seed);

// One Drive.step. Returns true and fills *log when the step emits an env log (vec_log with at least one finished
// agent-episode, drive.py LOG_MIN_AGENT_EPISODES). Every resample_frequency ticks the step only marks all rows
// truncated and masked; the next step then resamples maps and sub-envs (throws EnvError if that fails).
bool drive_worker_step(DriveWorker &worker, SimLogValues *log);

// Closes the sub-environments and frees the worker. nullptr is ignored.
void drive_worker_destroy(DriveWorker *worker);

// drive.py preload_shared_resources / close: retain (release) the map cache for map_files[0, num_maps).
// Returns the number of live cache entries. Throws EnvError.
int preload_map_cache(const SimEnvConfig &env_config, std::span<const std::string> map_files);
void release_map_cache(const SimEnvConfig &env_config, std::span<const std::string> map_files);

}  // namespace spc
