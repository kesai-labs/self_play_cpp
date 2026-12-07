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
//
// Float16 transport: a worker created with a float16 destination has the simulator write its observations there
// itself (sim_api.h sim_vec_env_share_observations and sim_vec_env_publish_float16): the fast observation code
// converts each agent's row from a buffer in the core's first-level cache; sub-environments that run the reference's
// functions go through a float32 scratch that they share. The values are the ones vector.py's worker casts from the
// float32 buffer after a command, but no float32 row reaches main memory, which is what limits the simulator when
// every core of a node simulates.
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
    // Float16 transport (see the file comment); null = the sub-environments write float32 rows to buffers.observations.
    uint16_t *observations_float16;                // caller-owned [num_agents][row_float_count] IEEE half
    float *observation_scratch;                    // owned, [num_agents][row_float_count]; only the rows of the
                                                   // largest sub-environment are ever touched
    int row_float_count;                           // observation values per agent
    bool reference_observations;                   // sim_vec_env_use_reference_observations for every vec_env
    int red_light_rule;                            // sim_vec_env_set_red_light_rule for every vec_env
    std::optional<SimCosimSettings> cosim;         // drive.py cosim_partner_slots / cosim_eval_semantics (src/cosim);
                                                   // nullopt: drive.py's defaults (0, 0)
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
// observations_float16: when given, the worker writes its observations there as IEEE half after every reset and
// step and buffers.observations is not used (it may be null).
// reference_observations: compute observations with the reference's functions instead of the exact AVX-512
// versions of sim/fast_observations.h (same values; for the test that compares them and for measuring).
// cosim: the co-simulation's constructor keys (sim_api.h SimCosimSettings), for src/cosim's shadow env.
// red_light_rule: sim_vec_env_set_red_light_rule (SIM_RED_LIGHT_RULE_LINES, the reference's, or _LANES).
DriveWorker *drive_worker_create(const SimEnvConfig &env_config, std::span<const std::string> map_files,
                                 std::optional<uint64_t> seed, std::optional<CacheDomainShare> share,
                                 SimAgentBuffers buffers, uint16_t *observations_float16 = nullptr,
                                 bool reference_observations = false,
                                 std::optional<SimCosimSettings> cosim = std::nullopt,
                                 int red_light_rule = SIM_RED_LIGHT_RULE_LINES);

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
// Same for an explicit subset of map paths (e.g. a rank's dedicated-maps slice).
int preload_map_list(const SimEnvConfig &env_config, std::span<const std::string> map_files);
void release_map_list(const SimEnvConfig &env_config, std::span<const std::string> map_files);

}  // namespace spc
