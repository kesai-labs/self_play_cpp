#include "env/eval_pool.hpp"

#include "base/check.hpp"
#include "env/cpu_topology.hpp"
#include "env/drive_worker.hpp"
#include "env/futex_sequence.hpp"
#include "env/seed_chain.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <format>
#include <memory>
#include <string>
#include <thread>
#include <unistd.h>

namespace spc {

namespace {

enum class EvalCommand : uint8_t { create, reset, step, exit };

// Page-aligned host memory owned by the pool; the worker threads touch their rows first.
struct PageBuffer {
    void *data = nullptr;
    size_t byte_count = 0;  // rounded up to whole pages
};

PageBuffer page_buffer_allocate(size_t byte_count) {
    const size_t page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    PageBuffer buffer;
    buffer.byte_count = std::max<size_t>(page, (byte_count + page - 1) / page * page);
    buffer.data = std::aligned_alloc(page, buffer.byte_count);
    SPC_CHECK(buffer.data != nullptr, "cannot allocate {} bytes of eval env buffers", buffer.byte_count);
    return buffer;
}

// One worker thread's mailbox (the protocol of env_pool.cpp's WorkerSlot): the driver writes the command, then
// publishes it by advancing command_sequence; the worker writes its results, then publishes them by setting
// done_sequence to the command's sequence number. Each side reads the other's fields only after seeing the matching
// sequence (futex_sequence.hpp: release store, acquire load).
struct alignas(64) EvalWorkerSlot {
    // fixed before the thread starts
    int worker_idx = 0;
    EvalWindow window;
    uint64_t creation_seed = 0;
    std::vector<int> allowed_cpus;  // empty = not pinned
    // driver -> worker
    EvalCommand command = EvalCommand::create;
    uint64_t reset_seed = 0;
    std::atomic<uint32_t> command_sequence{0};
    // worker -> driver
    std::atomic<uint32_t> done_sequence{0};
    std::vector<EvalEpisode> episodes;  // finished by the last step (cleared at the start of every command)
    bool exhausted = false;
    bool failed = false;  // sticky: a failed worker runs no further command
    std::string failure;
    // worker thread only
    EvalWorker *eval_worker = nullptr;
    // driver thread only
    uint32_t posted_sequence = 0;
    bool pending = false;
    std::thread thread;
};

}  // namespace

struct EvalPool {
    SimEnvConfig env_config{};
    EvalPoolConfig pool_config;
    ObservationLayout layout{};
    std::vector<std::string> map_files;
    bool map_cache_preloaded = false;
    int worker_count = 0;
    int agents_per_worker = 0;
    int batch_count = 0;
    // Whole-pool arrays, one row per agent, worker after worker.
    PageBuffer observations;  // [agents][row_float_count] float
    PageBuffer actions;       // [agents][2] float
    PageBuffer rewards;       // [agents] float
    PageBuffer terminals;     // [agents] uint8
    PageBuffer truncations;   // [agents] uint8
    PageBuffer masks;         // [agents] uint8
    std::vector<std::unique_ptr<EvalWorkerSlot>> slots;
    // driver thread only
    bool reset_done = false;
    std::vector<uint8_t> batch_received;          // [batch_count]: received and waiting for its actions
    std::vector<std::vector<EvalEpisode>> batch_episodes;  // [batch_count], filled by recv
};

namespace {

template <class Element>
Element *rows_of(const PageBuffer &buffer, size_t first_row, size_t values_per_row) {
    return static_cast<Element *>(buffer.data) + first_row * values_per_row;
}

size_t row_float_count(const EvalPool &pool) {
    return static_cast<size_t>(pool.layout.row_float_count);
}

SimAgentBuffers worker_buffers(const EvalPool &pool, int worker_idx) {
    const size_t first_row = static_cast<size_t>(worker_idx) * static_cast<size_t>(pool.agents_per_worker);
    return SimAgentBuffers{
        rows_of<float>(pool.observations, first_row, row_float_count(pool)),
        rows_of<float>(pool.actions, first_row, 2),
        rows_of<float>(pool.rewards, first_row, 1),
        rows_of<unsigned char>(pool.terminals, first_row, 1),
        rows_of<unsigned char>(pool.truncations, first_row, 1),
        rows_of<unsigned char>(pool.masks, first_row, 1),
    };
}

// The worker's first touch of its rows (so they live on its NUMA node) and vector.py:249 masks[:] = True.
void initialize_worker_rows(const EvalPool &pool, int worker_idx) {
    const size_t rows = static_cast<size_t>(pool.agents_per_worker);
    SimAgentBuffers buffers = worker_buffers(pool, worker_idx);
    std::memset(buffers.observations, 0, rows * row_float_count(pool) * sizeof(float));
    std::memset(buffers.actions, 0, rows * 2 * sizeof(float));
    std::memset(buffers.rewards, 0, rows * sizeof(float));
    std::memset(buffers.terminals, 0, rows);
    std::memset(buffers.truncations, 0, rows);
    std::memset(buffers.masks, 1, rows);
}

void run_worker_command(const EvalPool &pool, EvalWorkerSlot &slot, EvalCommand command) {
    switch (command) {
    case EvalCommand::create:
        slot.eval_worker = eval_worker_create(pool.env_config, pool.map_files, slot.window,
                                              pool.pool_config.max_scenarios_per_batch, slot.creation_seed,
                                              worker_buffers(pool, slot.worker_idx), pool.pool_config.capture_replay);
        return;
    case EvalCommand::reset:
        eval_worker_reset(*slot.eval_worker, slot.reset_seed);
        return;
    case EvalCommand::step:
        eval_worker_step(*slot.eval_worker, slot.episodes);
        return;
    case EvalCommand::exit:
        return;
    }
}

void worker_main(const EvalPool *pool, EvalWorkerSlot *slot) {
    if (!slot->allowed_cpus.empty()) set_current_thread_affinity(slot->allowed_cpus);
    initialize_worker_rows(*pool, slot->worker_idx);
    uint32_t seen_sequence = 0;
    while (true) {
        seen_sequence = futex_sequence_wait_change(slot->command_sequence, seen_sequence);
        const EvalCommand command = slot->command;
        slot->episodes.clear();
        if (command == EvalCommand::exit) {
            eval_worker_destroy(slot->eval_worker);
            slot->eval_worker = nullptr;
        } else if (!slot->failed) {
            try {
                run_worker_command(*pool, *slot, command);
                slot->exhausted = slot->eval_worker->exhausted;
            } catch (const std::exception &error) {
                slot->failed = true;
                slot->failure = error.what();
            }
        }
        futex_sequence_publish(slot->done_sequence, seen_sequence);
        if (command == EvalCommand::exit) return;
    }
}

void post_command(EvalWorkerSlot &slot, EvalCommand command, uint64_t reset_seed = 0) {
    SPC_CHECK(!slot.pending, "eval worker {} still has a command in flight", slot.worker_idx);
    slot.command = command;
    slot.reset_seed = reset_seed;
    slot.posted_sequence += 1;
    slot.pending = true;
    futex_sequence_publish(slot.command_sequence, slot.posted_sequence);
}

// Waits for the worker's last command; false when the worker has failed (now or earlier).
bool wait_command_done(EvalWorkerSlot &slot) {
    if (slot.pending) {
        uint32_t done = slot.done_sequence.load(std::memory_order_acquire);
        while (done != slot.posted_sequence) done = futex_sequence_wait_change(slot.done_sequence, done);
        slot.pending = false;
    }
    return !slot.failed;
}

void wait_or_throw(EvalWorkerSlot &slot) {
    if (!wait_command_done(slot)) {
        throw EnvError(std::format("eval env worker {} failed: {}", slot.worker_idx, slot.failure));
    }
}

// Stops every started worker thread and frees everything; safe on a partially created or failed pool.
void teardown(EvalPool *pool) {
    for (std::unique_ptr<EvalWorkerSlot> &slot : pool->slots) {
        if (!slot->thread.joinable()) continue;
        wait_command_done(*slot);
        post_command(*slot, EvalCommand::exit);
    }
    for (std::unique_ptr<EvalWorkerSlot> &slot : pool->slots) {
        if (slot->thread.joinable()) slot->thread.join();
    }
    if (pool->map_cache_preloaded) {
        try {
            release_map_cache(pool->env_config, pool->map_files);
        } catch (const EnvError &error) {
            fatal("map cache release failed: {}", error.what());
        }
    }
    for (PageBuffer *buffer : {&pool->observations, &pool->actions, &pool->rewards, &pool->terminals,
                               &pool->truncations, &pool->masks}) {
        std::free(buffer->data);
        *buffer = PageBuffer{};
    }
    delete pool;
}

// The benchmark's windows must be disjoint, contiguous and in worker order (evaluation_utils.
// _plan_benchmark_eval_workers); anything else would evaluate scenarios twice or not at all. A failure re-run's
// windows name their scenarios (map, seed) instead; then every window must.
void check_windows(const std::vector<EvalWindow> &windows) {
    if (windows.empty()) throw EnvError("an eval pool needs at least one worker window");
    const bool rerun = !windows.front().map_indices.empty();
    for (size_t worker_idx = 0; worker_idx < windows.size(); ++worker_idx) {
        const EvalWindow &window = windows[worker_idx];
        if (window.starting_map < 0 || window.num_eval_scenarios < 1) {
            throw EnvError(std::format("eval worker {}: window [{}, +{}) is empty or negative", worker_idx,
                                       window.starting_map, window.num_eval_scenarios));
        }
        if (window.map_indices.empty() == rerun) {
            throw EnvError("an eval pool's windows are either all re-runs of named scenarios or all benchmark windows");
        }
        if (worker_idx > 0 && !rerun) {
            const EvalWindow &previous = windows[worker_idx - 1];
            if (window.starting_map != previous.starting_map + previous.num_eval_scenarios) {
                throw EnvError(std::format("eval worker {}: window starts at {}, the previous one ends at {}",
                                           worker_idx, window.starting_map,
                                           previous.starting_map + previous.num_eval_scenarios));
            }
        }
    }
}

void start_workers(EvalPool *pool) {
    const std::vector<std::optional<uint64_t>> worker_seeds =
        spawn_child_seeds(pool->pool_config.seed, pool->worker_count);
    std::vector<std::vector<int>> worker_affinities;
    if (pool->pool_config.pin_workers) {
        WorkerPinningPlan plan = plan_worker_pinning(read_cpu_cores(current_thread_affinity()), pool->worker_count,
                                                     DriverCore::shared, WorkerAffinity::hardware_thread);
        worker_affinities = std::move(plan.worker_affinities);
    }
    for (int worker_idx = 0; worker_idx < pool->worker_count; ++worker_idx) {
        auto slot = std::make_unique<EvalWorkerSlot>();
        slot->worker_idx = worker_idx;
        slot->window = pool->pool_config.windows[static_cast<size_t>(worker_idx)];
        slot->creation_seed = *worker_seeds[static_cast<size_t>(worker_idx)];
        if (!worker_affinities.empty()) slot->allowed_cpus = worker_affinities[static_cast<size_t>(worker_idx)];
        pool->slots.push_back(std::move(slot));
    }
    for (std::unique_ptr<EvalWorkerSlot> &slot : pool->slots) {
        post_command(*slot, EvalCommand::create);  // published before the thread exists
        slot->thread = std::thread(worker_main, pool, slot.get());
    }
    int failed_worker = -1;
    for (std::unique_ptr<EvalWorkerSlot> &slot : pool->slots) {
        if (!wait_command_done(*slot) && failed_worker < 0) failed_worker = slot->worker_idx;
    }
    if (failed_worker >= 0) wait_or_throw(*pool->slots[static_cast<size_t>(failed_worker)]);
}

std::span<std::unique_ptr<EvalWorkerSlot>> batch_slots(EvalPool *pool, int batch_index) {
    SPC_CHECK(batch_index >= 0 && batch_index < pool->batch_count, "batch {} of {}", batch_index, pool->batch_count);
    const size_t workers_per_batch = static_cast<size_t>(pool->pool_config.workers_per_batch);
    return std::span(pool->slots).subspan(static_cast<size_t>(batch_index) * workers_per_batch, workers_per_batch);
}

}  // namespace

EvalPool *eval_pool_create(const SimEnvConfig &env_config, const EvalPoolConfig &pool_config) {
    check_windows(pool_config.windows);
    const int worker_count = static_cast<int>(pool_config.windows.size());
    if (pool_config.workers_per_batch < 1 || worker_count % pool_config.workers_per_batch != 0) {
        throw EnvError(std::format("eval pool: workers_per_batch {} must divide the {} workers",
                                   pool_config.workers_per_batch, worker_count));
    }
    char error[SIM_ERROR_CAPACITY] = {};
    if (sim_validate_env_config(&env_config, error, sizeof error) != 0) throw EnvError(error);

    EvalPool *pool = new EvalPool{};
    try {
        pool->env_config = env_config;
        pool->pool_config = pool_config;
        pool->layout = observation_layout(env_config);
        pool->map_files = list_map_files(env_config);
        pool->worker_count = worker_count;
        pool->agents_per_worker = env_config.num_agents;
        pool->batch_count = worker_count / pool_config.workers_per_batch;
        const size_t agents = static_cast<size_t>(worker_count) * static_cast<size_t>(env_config.num_agents);
        pool->observations = page_buffer_allocate(agents * row_float_count(*pool) * sizeof(float));
        pool->actions = page_buffer_allocate(agents * 2 * sizeof(float));
        pool->rewards = page_buffer_allocate(agents * sizeof(float));
        pool->terminals = page_buffer_allocate(agents);
        pool->truncations = page_buffer_allocate(agents);
        pool->masks = page_buffer_allocate(agents);
        pool->batch_received.assign(static_cast<size_t>(pool->batch_count), 0);
        pool->batch_episodes.resize(static_cast<size_t>(pool->batch_count));
        if (env_config.preload_map_cache) {
            preload_map_cache(env_config, pool->map_files);
            pool->map_cache_preloaded = true;
        }
        start_workers(pool);
    } catch (...) {
        teardown(pool);
        throw;
    }
    return pool;
}

void eval_pool_reset(EvalPool *pool, uint64_t seed) {
    for (std::unique_ptr<EvalWorkerSlot> &slot : pool->slots) wait_or_throw(*slot);
    const std::vector<std::optional<uint64_t>> reset_seeds = spawn_child_seeds(seed, pool->worker_count);
    for (std::unique_ptr<EvalWorkerSlot> &slot : pool->slots) {
        post_command(*slot, EvalCommand::reset, *reset_seeds[static_cast<size_t>(slot->worker_idx)]);
    }
    for (std::unique_ptr<EvalWorkerSlot> &slot : pool->slots) wait_or_throw(*slot);
    std::fill(pool->batch_received.begin(), pool->batch_received.end(), 0);
    for (std::vector<EvalEpisode> &episodes : pool->batch_episodes) episodes.clear();
    pool->reset_done = true;
}

EvalBatch eval_pool_recv(EvalPool *pool, int batch_index) {
    SPC_CHECK(pool->reset_done, "eval_pool_recv before eval_pool_reset");
    std::span<std::unique_ptr<EvalWorkerSlot>> slots = batch_slots(pool, batch_index);
    SPC_CHECK(!pool->batch_received[static_cast<size_t>(batch_index)], "batch {} received twice without a send",
              batch_index);
    std::vector<EvalEpisode> &episodes = pool->batch_episodes[static_cast<size_t>(batch_index)];
    episodes.clear();
    EvalBatch batch;
    for (std::unique_ptr<EvalWorkerSlot> &slot : slots) {
        wait_or_throw(*slot);
        for (EvalEpisode &episode : slot->episodes) episode.worker_index = slot->worker_idx;
        episodes.insert(episodes.end(), slot->episodes.begin(), slot->episodes.end());
        batch.exhausted_worker_count += slot->exhausted ? 1 : 0;
    }
    pool->batch_received[static_cast<size_t>(batch_index)] = 1;
    const size_t first_row = static_cast<size_t>(batch_index) * static_cast<size_t>(pool->pool_config.workers_per_batch)
                             * static_cast<size_t>(pool->agents_per_worker);
    batch.first_agent_row = static_cast<int>(first_row);
    batch.agent_row_count = pool->pool_config.workers_per_batch * pool->agents_per_worker;
    batch.observations = rows_of<float>(pool->observations, first_row, row_float_count(*pool));
    batch.rewards = rows_of<float>(pool->rewards, first_row, 1);
    batch.terminals = rows_of<uint8_t>(pool->terminals, first_row, 1);
    batch.truncations = rows_of<uint8_t>(pool->truncations, first_row, 1);
    batch.episodes = episodes;
    return batch;
}

void eval_pool_send(EvalPool *pool, int batch_index, const float *actions) {
    std::span<std::unique_ptr<EvalWorkerSlot>> slots = batch_slots(pool, batch_index);
    SPC_CHECK(pool->batch_received[static_cast<size_t>(batch_index)], "batch {} sent without a recv", batch_index);
    const size_t rows = static_cast<size_t>(pool->pool_config.workers_per_batch)
                        * static_cast<size_t>(pool->agents_per_worker);
    const size_t first_row = static_cast<size_t>(batch_index) * rows;
    for (size_t value_idx = 0; value_idx < rows * 2; ++value_idx) {
        const float action = actions[value_idx];
        SPC_CHECK(action >= -1.0f && action <= 1.0f, "eval action {} of batch {} is {}, outside [-1, 1]", value_idx,
                  batch_index, action);
    }
    std::memcpy(rows_of<float>(pool->actions, first_row, 2), actions, rows * 2 * sizeof(float));
    pool->batch_received[static_cast<size_t>(batch_index)] = 0;
    for (std::unique_ptr<EvalWorkerSlot> &slot : slots) post_command(*slot, EvalCommand::step);
}

void eval_pool_destroy(EvalPool *pool) {
    if (pool == nullptr) return;
    teardown(pool);
}

int eval_pool_worker_count(const EvalPool *pool) {
    return pool->worker_count;
}

int eval_pool_batch_count(const EvalPool *pool) {
    return pool->batch_count;
}

int eval_pool_batch_agent_count(const EvalPool *pool) {
    return pool->pool_config.workers_per_batch * pool->agents_per_worker;
}

ObservationLayout eval_pool_observation_layout(const EvalPool *pool) {
    return pool->layout;
}

const std::vector<std::string> &eval_pool_map_files(const EvalPool *pool) {
    return pool->map_files;
}

std::span<float> eval_pool_observation_buffer(EvalPool *pool) {
    return std::span(static_cast<float *>(pool->observations.data), pool->observations.byte_count / sizeof(float));
}

}  // namespace spc
