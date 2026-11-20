#include "env/drive_worker.hpp"

#include "base/check.hpp"

#include <cstring>
#include <format>

namespace spc {

namespace {

// drive.py LOG_MIN_AGENT_EPISODES: emit env logs as soon as any episode completed (the trainer weights them by n).
constexpr float kLogMinAgentEpisodes = 1.0f;

size_t row_count(const DriveWorker &worker) {
    return static_cast<size_t>(worker.env_config.num_agents);
}

// drive.py _create_env_batch (drive.py:461-504), training mode: one random_seed draw for my_shared, then one per
// sub-env in sub-env order.
void create_env_batch(DriveWorker &worker) {
    char error[SIM_ERROR_CAPACITY] = {};
    uint64_t shared_seed = numpy_random_seed_63(worker.rng);
    int env_count = 0;
    int maps_consumed = 0;
    if (sim_partition_plan(&worker.env_config, worker.map_file_pointers.data(), worker.num_maps, shared_seed,
                           worker.env_config.num_agents, worker.agent_offsets.data(), worker.map_ids.data(),
                           &env_count, &maps_consumed, error, sizeof error) != 0) {
        throw EnvError(std::format("worker partition failed: {}", error));
    }
    for (int env_idx = 0; env_idx < env_count; ++env_idx) {
        worker.env_seeds[static_cast<size_t>(env_idx)] = numpy_random_seed_63(worker.rng);
    }
    SimVecEnv *vec_env = sim_vec_env_create(&worker.env_config, worker.map_file_pointers.data(), env_count,
                                            worker.agent_offsets.data(), worker.map_ids.data(),
                                            worker.env_seeds.data(), worker.buffers, error, sizeof error);
    if (vec_env == nullptr) throw EnvError(std::format("worker sub-environment creation failed: {}", error));
    worker.vec_env = vec_env;
    worker.env_count = env_count;
}

}  // namespace

DriveWorker *drive_worker_create(const SimEnvConfig &env_config, std::span<const std::string> map_files,
                                 std::optional<uint64_t> seed, std::optional<CacheDomainShare> share,
                                 SimAgentBuffers buffers) {
    SPC_CHECK(buffers.observations && buffers.actions && buffers.rewards && buffers.terminals && buffers.truncations
                  && buffers.masks,
              "every agent buffer is required");
    char error[SIM_ERROR_CAPACITY] = {};
    if (sim_validate_env_config(&env_config, error, sizeof error) != 0) throw EnvError(error);
    if (env_config.num_maps < 1 || static_cast<size_t>(env_config.num_maps) > map_files.size()) {
        throw EnvError(std::format("num_maps {} needs 1 to {} map files", env_config.num_maps, map_files.size()));
    }

    DriveWorker *worker = new DriveWorker{};
    worker->env_config = env_config;
    worker->rng = seed ? numpy_default_rng(*seed) : pcg64_from_seed_sequence(seed_sequence_from_os_entropy());
    if (share) {
        // drive.py:413-416: a cache domain trains on its share of the first num_maps maps
        worker->map_files = cache_domain_map_files(map_files.first(static_cast<size_t>(env_config.num_maps)), *share);
        worker->num_maps = static_cast<int>(worker->map_files.size());
    } else {
        worker->map_files.assign(map_files.begin(), map_files.end());
        worker->num_maps = env_config.num_maps;
    }
    for (const std::string &path : worker->map_files) worker->map_file_pointers.push_back(path.c_str());
    worker->buffers = buffers;
    worker->vec_env = nullptr;
    worker->env_count = 0;
    worker->tick = 0;
    worker->resample_pending = false;
    worker->agent_offsets.resize(row_count(*worker) + 1);
    worker->map_ids.resize(row_count(*worker));
    worker->env_seeds.resize(row_count(*worker));
    try {
        create_env_batch(*worker);
    } catch (...) {
        delete worker;
        throw;
    }
    return worker;
}

void drive_worker_reset(DriveWorker &worker, std::optional<uint64_t> seed) {
    if (seed) {
        worker.rng = numpy_default_rng(*seed);
        for (int env_idx = 0; env_idx < worker.env_count; ++env_idx) {
            worker.env_seeds[static_cast<size_t>(env_idx)] = numpy_random_seed_63(worker.rng);
        }
        sim_vec_env_reset(worker.vec_env, worker.env_seeds.data());
    } else {
        sim_vec_env_reset(worker.vec_env, nullptr);
    }
    worker.tick = 0;
    worker.resample_pending = false;
    std::memset(worker.buffers.truncations, 0, row_count(worker));
}

bool drive_worker_step(DriveWorker &worker, SimLogValues *log) {
    if (!worker.resample_pending) {
        sim_vec_env_step(worker.vec_env);
        worker.tick += 1;
    }
    bool emitted_log = false;
    if (!worker.resample_pending) {
        emitted_log = sim_vec_env_log(worker.vec_env, kLogMinAgentEpisodes, log) != 0;
    }
    const int resample_frequency = worker.env_config.resample_frequency;
    if (worker.tick <= 0 || resample_frequency <= 0 || worker.tick % resample_frequency != 0) return emitted_log;
    if (!worker.resample_pending) {
        // Training resample is a truncation: expose the pre-resample state for the value bootstrap first.
        worker.resample_pending = true;
        std::memset(worker.buffers.truncations, 1, row_count(worker));
        std::memset(worker.buffers.masks, 0, row_count(worker));
        return emitted_log;
    }
    worker.resample_pending = false;
    worker.tick = 0;
    sim_vec_env_destroy(worker.vec_env);
    worker.vec_env = nullptr;
    worker.env_count = 0;
    create_env_batch(worker);
    sim_vec_env_reset(worker.vec_env, nullptr);
    std::memset(worker.buffers.truncations, 0, row_count(worker));
    std::memset(worker.buffers.rewards, 0, row_count(worker) * sizeof(float));
    std::memset(worker.buffers.terminals, 0, row_count(worker));
    return emitted_log;
}

void drive_worker_destroy(DriveWorker *worker) {
    if (worker == nullptr) return;
    sim_vec_env_destroy(worker->vec_env);
    delete worker;
}

namespace {

std::vector<const char *> first_map_pointers(const SimEnvConfig &env_config, std::span<const std::string> map_files) {
    SPC_CHECK(env_config.num_maps >= 1 && static_cast<size_t>(env_config.num_maps) <= map_files.size(),
              "num_maps {} with {} map files", env_config.num_maps, map_files.size());
    std::vector<const char *> pointers;
    for (int map_idx = 0; map_idx < env_config.num_maps; ++map_idx) {
        pointers.push_back(map_files[static_cast<size_t>(map_idx)].c_str());
    }
    return pointers;
}

}  // namespace

int preload_map_cache(const SimEnvConfig &env_config, std::span<const std::string> map_files) {
    std::vector<const char *> pointers = first_map_pointers(env_config, map_files);
    char error[SIM_ERROR_CAPACITY] = {};
    int cached = sim_map_cache_preload(&env_config, pointers.data(), static_cast<int>(pointers.size()), error,
                                       sizeof error);
    if (cached < 0) throw EnvError(error);
    return cached;
}

void release_map_cache(const SimEnvConfig &env_config, std::span<const std::string> map_files) {
    std::vector<const char *> pointers = first_map_pointers(env_config, map_files);
    char error[SIM_ERROR_CAPACITY] = {};
    if (sim_map_cache_release(&env_config, pointers.data(), static_cast<int>(pointers.size()), error, sizeof error)
        != 0) {
        throw EnvError(error);
    }
}

}  // namespace spc
