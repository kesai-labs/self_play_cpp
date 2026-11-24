#include "env/env_pool.hpp"

#include "base/check.hpp"
#include "env/cpu_topology.hpp"
#include "env/drive_worker.hpp"
#include "env/futex_sequence.hpp"
#include "env/seed_chain.hpp"

#include <array>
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

enum class WorkerCommand : uint8_t { create, reset, step, exit };

// Page-aligned host memory, owned by the pool; contents are first touched by the worker threads.
struct PageBuffer {
    void *data = nullptr;
    size_t byte_count = 0;  // rounded up to whole pages
};

PageBuffer page_buffer_allocate(size_t byte_count) {
    const size_t page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    PageBuffer buffer;
    buffer.byte_count = std::max<size_t>(page, (byte_count + page - 1) / page * page);
    buffer.data = std::aligned_alloc(page, buffer.byte_count);
    SPC_CHECK(buffer.data != nullptr, "cannot allocate {} bytes of env buffers", buffer.byte_count);
    return buffer;
}

void page_buffer_free(PageBuffer &buffer) {
    std::free(buffer.data);
    buffer = PageBuffer{};
}

// One worker thread's mailbox. The driver writes command/reset_seed, then publishes them by advancing
// command_sequence; the worker writes its results, then publishes them by setting done_sequence to the command's
// sequence number. Both go through futex_sequence.hpp (release store + futex wake, acquire load + futex wait), so each
// side reads the other's fields only after seeing the matching sequence.
struct alignas(64) WorkerSlot {
    // fixed before the thread starts
    int worker_idx = 0;
    std::vector<int> allowed_cpus;  // the CPUs the thread is restricted to (WorkerPinningPlan); empty = not pinned
    std::optional<uint64_t> creation_seed;
    std::optional<CacheDomainShare> share;
    // driver -> worker
    WorkerCommand command = WorkerCommand::create;
    std::optional<uint64_t> reset_seed;
    std::atomic<uint32_t> command_sequence{0};
    // worker -> driver
    std::atomic<uint32_t> done_sequence{0};
    bool log_emitted = false;
    SimLogValues log{};
    bool failed = false;   // sticky: a failed worker runs no further command
    std::string failure;
    std::vector<int> affinity;
    // worker thread only
    DriveWorker *drive_worker = nullptr;
    // driver thread only
    uint32_t posted_sequence = 0;
    bool pending = false;
    std::thread thread;
};

}  // namespace

// State of one batch for the independent-batch interface (env_pool_recv_batch / env_pool_send_batch). Everything a
// call for one batch writes lives here or in the batch's worker slots, so different threads can serve different
// batches at the same time; the alignment keeps two batches' flags off one cache line.
struct alignas(64) BatchState {
    bool received = false;           // received through the batch interface and waiting for its actions
    bool actions_checked = false;    // the first actions sent to this batch were checked against the action space
    std::vector<SimLogValues> logs;  // [workers_per_batch], filled by env_pool_recv_batch
    EnvMetricSums metric_sums;       // logs received through the batch interface since the last drain
};

struct EnvPool {
    SimEnvConfig env_config{};
    EnvPoolConfig pool_config;
    ObservationLayout layout{};
    std::vector<std::string> map_files;
    bool map_cache_preloaded = false;
    int agents_per_worker = 0;
    int agent_count = 0;
    int batch_agent_count = 0;
    // Whole-pool arrays, one row per agent, worker after worker.
    // The observations in the transport dtype: one of the two is allocated. With float16 the workers write the
    // halves themselves and no float32 copy of the observations exists (drive_worker.hpp).
    PageBuffer observations_float32;  // [agent_count][row_float_count] float; only without observations_float16
    PageBuffer observations_float16;  // [agent_count][row_float_count] IEEE half; only with observations_float16
    PageBuffer actions;               // [agent_count][2] float
    PageBuffer rewards;               // [agent_count] float
    PageBuffer terminals;             // [agent_count] uint8
    PageBuffer truncations;           // [agent_count] uint8
    PageBuffer masks;                 // [agent_count] uint8
    std::vector<std::unique_ptr<WorkerSlot>> slots;
    WorkerPinningPlan pinning;
    std::vector<CacheDomainShare> worker_shares;
    std::vector<std::vector<int>> worker_affinities;
    // Protocol state, driver thread only (vector.py flag / next_batch_start / initialized). vector.py holds one
    // received batch at a time; here a second one may be received while the first still waits for its actions.
    bool reset_done = false;                 // env_pool_async_reset has run
    int next_batch_start = 0;                // first worker of the batch the next recv returns
    std::array<int, 2> held_batch_start{};   // first worker of each received batch that waits for actions, oldest first
    int held_batch_count = 0;
    bool actions_checked = false;
    int next_log_array = 0;                  // 0 or 1: the log array the next recv fills
    std::array<std::vector<SimLogValues>, 2> batch_logs;  // each [workers_per_batch], filled by alternate recvs
    EnvMetricSums metric_sums;             // logs received by env_pool_recv since the last drain
    std::vector<BatchState> batch_states;  // [worker_count / workers_per_batch]
    std::vector<int> released_driver_cpus;
    bool driver_bound = false;
};

namespace {

size_t row_float_count(const EnvPool &pool) {
    return static_cast<size_t>(pool.layout.row_float_count);
}

template <class Element>
Element *rows_of(const PageBuffer &buffer, size_t first_row, size_t values_per_row) {
    return static_cast<Element *>(buffer.data) + first_row * values_per_row;
}

// The worker's rows of the float16 transport buffer; null without float16 transport.
uint16_t *worker_float16_observations(const EnvPool &pool, int worker_idx) {
    if (!pool.pool_config.observations_float16) return nullptr;
    size_t first_row = static_cast<size_t>(worker_idx) * static_cast<size_t>(pool.agents_per_worker);
    return rows_of<uint16_t>(pool.observations_float16, first_row, row_float_count(pool));
}

SimAgentBuffers worker_buffers(const EnvPool &pool, int worker_idx) {
    size_t first_row = static_cast<size_t>(worker_idx) * static_cast<size_t>(pool.agents_per_worker);
    return SimAgentBuffers{
        pool.pool_config.observations_float16
            ? nullptr
            : rows_of<float>(pool.observations_float32, first_row, row_float_count(pool)),
        rows_of<float>(pool.actions, first_row, 2),
        rows_of<float>(pool.rewards, first_row, 1),
        rows_of<unsigned char>(pool.terminals, first_row, 1),
        rows_of<unsigned char>(pool.truncations, first_row, 1),
        rows_of<unsigned char>(pool.masks, first_row, 1),
    };
}

// The worker's first touch of its rows (so they live on its NUMA node) and vector.py:249 masks[:] = True.
void initialize_worker_rows(const EnvPool &pool, int worker_idx) {
    const size_t rows = static_cast<size_t>(pool.agents_per_worker);
    const size_t first_row = static_cast<size_t>(worker_idx) * rows;
    SimAgentBuffers buffers = worker_buffers(pool, worker_idx);
    if (pool.pool_config.observations_float16) {
        std::memset(rows_of<uint16_t>(pool.observations_float16, first_row, row_float_count(pool)), 0,
                    rows * row_float_count(pool) * sizeof(uint16_t));
    } else {
        std::memset(buffers.observations, 0, rows * row_float_count(pool) * sizeof(float));
    }
    std::memset(buffers.actions, 0, rows * 2 * sizeof(float));
    std::memset(buffers.rewards, 0, rows * sizeof(float));
    std::memset(buffers.terminals, 0, rows);
    std::memset(buffers.truncations, 0, rows);
    std::memset(buffers.masks, 1, rows);
}

// vector.py:259-260 casts the worker's float32 observations into the float16 transport buffer after every command.
// Here the DriveWorker writes the halves itself while it resets or steps (drive_worker.hpp): the same values
// without a float32 copy of the observations in main memory.
void run_worker_command(const EnvPool &pool, WorkerSlot &slot, WorkerCommand command) {
    switch (command) {
    case WorkerCommand::create:
        slot.drive_worker = drive_worker_create(pool.env_config, pool.map_files, slot.creation_seed, slot.share,
                                                worker_buffers(pool, slot.worker_idx),
                                                worker_float16_observations(pool, slot.worker_idx),
                                                pool.pool_config.reference_observations);
        return;  // vector.py sends no observations before the first reset
    case WorkerCommand::reset:
        drive_worker_reset(*slot.drive_worker, slot.reset_seed);
        return;
    case WorkerCommand::step:
        slot.log_emitted = drive_worker_step(*slot.drive_worker, &slot.log);
        return;
    case WorkerCommand::exit:
        return;
    }
}

void worker_main(const EnvPool *pool, WorkerSlot *slot) {
    if (!slot->allowed_cpus.empty()) set_current_thread_affinity(slot->allowed_cpus);
    slot->affinity = current_thread_affinity();
    initialize_worker_rows(*pool, slot->worker_idx);
    uint32_t seen_sequence = 0;
    while (true) {
        seen_sequence = futex_sequence_wait_change(slot->command_sequence, seen_sequence);
        WorkerCommand command = slot->command;
        slot->log_emitted = false;
        if (command == WorkerCommand::exit) {
            drive_worker_destroy(slot->drive_worker);
            slot->drive_worker = nullptr;
        } else if (!slot->failed) {
            try {
                run_worker_command(*pool, *slot, command);
            } catch (const std::exception &error) {
                slot->failed = true;
                slot->failure = error.what();
            }
        }
        futex_sequence_publish(slot->done_sequence, seen_sequence);
        if (command == WorkerCommand::exit) return;
    }
}

void post_command(WorkerSlot &slot, WorkerCommand command, std::optional<uint64_t> reset_seed) {
    SPC_CHECK(!slot.pending, "worker {} still has a command in flight", slot.worker_idx);
    slot.command = command;
    slot.reset_seed = reset_seed;
    slot.posted_sequence += 1;
    slot.pending = true;
    futex_sequence_publish(slot.command_sequence, slot.posted_sequence);
}

// Waits for the worker's last command; false when the worker has failed (now or earlier).
bool wait_command_done(WorkerSlot &slot) {
    if (slot.pending) {
        uint32_t done = slot.done_sequence.load(std::memory_order_acquire);
        while (done != slot.posted_sequence) done = futex_sequence_wait_change(slot.done_sequence, done);
        slot.pending = false;
    }
    return !slot.failed;
}

[[noreturn]] void throw_worker_failure(const WorkerSlot &slot) {
    throw EnvError(std::format("env worker {} failed: {}", slot.worker_idx, slot.failure));
}

void wait_or_throw(WorkerSlot &slot) {
    if (!wait_command_done(slot)) throw_worker_failure(slot);
}

// Stops every started worker thread and frees everything; safe on a partially created or failed pool.
void teardown(EnvPool *pool) {
    for (std::unique_ptr<WorkerSlot> &slot : pool->slots) {
        if (!slot->thread.joinable()) continue;
        wait_command_done(*slot);
        post_command(*slot, WorkerCommand::exit, std::nullopt);
    }
    for (std::unique_ptr<WorkerSlot> &slot : pool->slots) {
        if (slot->thread.joinable()) slot->thread.join();
    }
    if (pool->driver_bound) env_pool_release_driver_thread(pool);
    if (pool->map_cache_preloaded) {
        try {
            release_map_cache(pool->env_config, pool->map_files);
        } catch (const EnvError &error) {
            fatal("map cache release failed: {}", error.what());
        }
    }
    for (PageBuffer *buffer : {&pool->observations_float32, &pool->observations_float16, &pool->actions,
                               &pool->rewards, &pool->terminals, &pool->truncations, &pool->masks}) {
        page_buffer_free(*buffer);
    }
    delete pool;
}

void start_workers(EnvPool *pool) {
    const int worker_count = pool->pool_config.worker_count;
    std::vector<std::optional<uint64_t>> worker_seeds = spawn_child_seeds(pool->pool_config.seed, worker_count);
    for (int worker_idx = 0; worker_idx < worker_count; ++worker_idx) {
        auto slot = std::make_unique<WorkerSlot>();
        slot->worker_idx = worker_idx;
        slot->creation_seed = worker_seeds[static_cast<size_t>(worker_idx)];
        if (!pool->pinning.worker_affinities.empty()) {
            slot->allowed_cpus = pool->pinning.worker_affinities[static_cast<size_t>(worker_idx)];
        }
        if (!pool->worker_shares.empty()) slot->share = pool->worker_shares[static_cast<size_t>(worker_idx)];
        pool->slots.push_back(std::move(slot));
    }
    for (std::unique_ptr<WorkerSlot> &slot : pool->slots) {
        post_command(*slot, WorkerCommand::create, std::nullopt);  // published before the thread exists
        slot->thread = std::thread(worker_main, pool, slot.get());
    }
    int failed_worker = -1;
    for (std::unique_ptr<WorkerSlot> &slot : pool->slots) {
        if (!wait_command_done(*slot) && failed_worker < 0) failed_worker = slot->worker_idx;
        pool->worker_affinities.push_back(slot->affinity);
    }
    if (failed_worker >= 0) throw_worker_failure(*pool->slots[static_cast<size_t>(failed_worker)]);
}

}  // namespace

EnvPool *env_pool_create(const SimEnvConfig &env_config, const EnvPoolConfig &pool_config) {
    SPC_CHECK(pool_config.worker_count >= 1 && pool_config.workers_per_batch >= 1
                  && pool_config.worker_count % pool_config.workers_per_batch == 0,
              "worker_count {} must be a positive multiple of workers_per_batch {}", pool_config.worker_count,
              pool_config.workers_per_batch);
    SPC_CHECK(pool_config.cache_domain_shares_override.empty()
                  || pool_config.cache_domain_shares_override.size() == static_cast<size_t>(pool_config.worker_count),
              "cache_domain_shares_override needs one share per worker");
    std::string config_error = env_config_error(env_config);
    if (!config_error.empty()) throw EnvError(config_error);

    EnvPool *pool = new EnvPool{};
    try {
        pool->env_config = env_config;
        pool->pool_config = pool_config;
        pool->layout = observation_layout(env_config);
        pool->map_files = list_map_files(env_config);
        pool->agents_per_worker = env_config.num_agents;
        pool->agent_count = pool_config.worker_count * env_config.num_agents;
        pool->batch_agent_count = pool_config.workers_per_batch * env_config.num_agents;
        const size_t agents = static_cast<size_t>(pool->agent_count);
        const size_t observation_values = agents * row_float_count(*pool);
        if (pool_config.observations_float16) {
            pool->observations_float16 = page_buffer_allocate(observation_values * sizeof(uint16_t));
        } else {
            pool->observations_float32 = page_buffer_allocate(observation_values * sizeof(float));
        }
        pool->actions = page_buffer_allocate(agents * 2 * sizeof(float));
        pool->rewards = page_buffer_allocate(agents * sizeof(float));
        pool->terminals = page_buffer_allocate(agents);
        pool->truncations = page_buffer_allocate(agents);
        pool->masks = page_buffer_allocate(agents);
        for (std::vector<SimLogValues> &logs : pool->batch_logs) {
            logs.resize(static_cast<size_t>(pool_config.workers_per_batch));
        }
        pool->batch_states = std::vector<BatchState>(
            static_cast<size_t>(pool_config.worker_count / pool_config.workers_per_batch));
        for (BatchState &state : pool->batch_states) {
            state.logs.resize(static_cast<size_t>(pool_config.workers_per_batch));
        }
        if (pool_config.pin_workers) {
            pool->pinning =
                plan_worker_pinning(read_cpu_cores(current_thread_affinity()), pool_config.worker_count,
                                    pool_config.reserve_driver_core ? DriverCore::reserved : DriverCore::shared,
                                    pool_config.workers_float_in_cache_domain ? WorkerAffinity::cache_domain
                                                                              : WorkerAffinity::hardware_thread);
            pool->worker_shares = pool->pinning.worker_shares;
        }
        if (!pool_config.cache_domain_shares_override.empty()) {
            pool->worker_shares = pool_config.cache_domain_shares_override;
        }
        if (pool_config.dedicated_maps) {
            pool->worker_shares = dedicated_map_shares(pool->worker_shares, pool_config.worker_count,
                                                       env_config.num_maps, pool_config.map_shard_index,
                                                       pool_config.map_shard_count);
        }
        if (env_config.preload_map_cache) {
            preload_map_cache(env_config, pool->map_files);  // drive.py preload_shared_resources, before the workers
            pool->map_cache_preloaded = true;
        }
        start_workers(pool);
    } catch (...) {
        teardown(pool);
        throw;
    }
    return pool;
}

void env_pool_async_reset(EnvPool *pool, std::optional<uint64_t> seed) {
    // Commands in flight finish first; their logs are dropped, as vector.py drops self.infos here.
    for (std::unique_ptr<WorkerSlot> &slot : pool->slots) wait_or_throw(*slot);
    pool->reset_done = true;
    pool->next_batch_start = 0;
    pool->held_batch_count = 0;
    for (BatchState &state : pool->batch_states) state.received = false;
    std::vector<std::optional<uint64_t>> reset_seeds = spawn_child_seeds(seed, pool->pool_config.worker_count);
    for (std::unique_ptr<WorkerSlot> &slot : pool->slots) {
        post_command(*slot, WorkerCommand::reset, reset_seeds[static_cast<size_t>(slot->worker_idx)]);
    }
}

namespace {

// Whether the protocol allows a recv now: after a reset, with at most one batch waiting for its actions, and that
// batch must not be the one the recv would return (its workers have not been stepped since).
bool recv_allowed(const EnvPool &pool) {
    if (!pool.reset_done || pool.held_batch_count >= 2) return false;
    const size_t next_batch = static_cast<size_t>(pool.next_batch_start / pool.pool_config.workers_per_batch);
    if (pool.batch_states[next_batch].received) return false;  // held through the independent-batch interface
    return pool.held_batch_count == 0 || pool.held_batch_start[0] != pool.next_batch_start;
}

// The views of the batch that starts at worker batch_start, with `logs` as its log array.
EnvBatch batch_views(const EnvPool &pool, int batch_start, const SimLogValues *logs, int log_count) {
    const size_t first_row = static_cast<size_t>(batch_start) * static_cast<size_t>(pool.agents_per_worker);
    const bool float16 = pool.pool_config.observations_float16;
    return EnvBatch{
        .first_agent_row = static_cast<int>(first_row),
        .agent_row_count = pool.batch_agent_count,
        .observations_float16 = float16 ? rows_of<uint16_t>(pool.observations_float16, first_row, row_float_count(pool))
                                        : nullptr,
        .observations_float32 = float16 ? nullptr : rows_of<float>(pool.observations_float32, first_row, row_float_count(pool)),
        .rewards = rows_of<float>(pool.rewards, first_row, 1),
        .terminals = rows_of<uint8_t>(pool.terminals, first_row, 1),
        .truncations = rows_of<uint8_t>(pool.truncations, first_row, 1),
        .masks = rows_of<uint8_t>(pool.masks, first_row, 1),
        .logs = logs,
        .log_count = log_count,
    };
}

// vector.py send_precheck: the first actions must lie in the Box(-1, 1) action space.
void check_first_actions(const float *actions, size_t action_count) {
    for (size_t action_idx = 0; action_idx < action_count; ++action_idx) {
        SPC_CHECK(actions[action_idx] >= -1.0f && actions[action_idx] <= 1.0f,
                  "actions do not match the action space [-1, 1]: actions[{}] = {}", action_idx, actions[action_idx]);
    }
}

// Copies the actions into the rows of the batch that starts at worker batch_start and steps its workers.
void step_batch(EnvPool &pool, int batch_start, const float *actions) {
    const size_t action_count = static_cast<size_t>(pool.batch_agent_count) * 2;
    const size_t first_row = static_cast<size_t>(batch_start) * static_cast<size_t>(pool.agents_per_worker);
    std::memcpy(rows_of<float>(pool.actions, first_row, 2), actions, action_count * sizeof(float));
    const int workers_per_batch = pool.pool_config.workers_per_batch;
    for (int worker_idx = batch_start; worker_idx < batch_start + workers_per_batch; ++worker_idx) {
        post_command(*pool.slots[static_cast<size_t>(worker_idx)], WorkerCommand::step, std::nullopt);
    }
}

bool workers_done(const EnvPool &pool, int batch_start) {
    const int workers_per_batch = pool.pool_config.workers_per_batch;
    for (int worker_idx = batch_start; worker_idx < batch_start + workers_per_batch; ++worker_idx) {
        const WorkerSlot &slot = *pool.slots[static_cast<size_t>(worker_idx)];
        if (slot.pending && slot.done_sequence.load(std::memory_order_acquire) != slot.posted_sequence) return false;
    }
    return true;
}

}  // namespace

bool env_pool_next_batch_ready(const EnvPool *pool) {
    return recv_allowed(*pool) && workers_done(*pool, pool->next_batch_start);
}

EnvBatch env_pool_recv(EnvPool *pool) {
    SPC_CHECK(pool->reset_done, "env_pool_recv needs env_pool_async_reset first");
    SPC_CHECK(recv_allowed(*pool),
              "env_pool_recv: the batch of workers {}.. still waits for its actions (env_pool_send); at most two "
              "different batches can be held",
              pool->held_batch_start[0]);
    const int workers_per_batch = pool->pool_config.workers_per_batch;
    const int batch_start = pool->next_batch_start;
    pool->held_batch_start[static_cast<size_t>(pool->held_batch_count++)] = batch_start;
    pool->next_batch_start = (batch_start + workers_per_batch) % pool->pool_config.worker_count;
    std::vector<SimLogValues> &batch_logs = pool->batch_logs[static_cast<size_t>(pool->next_log_array)];
    pool->next_log_array = 1 - pool->next_log_array;
    int log_count = 0;
    for (int worker_idx = batch_start; worker_idx < batch_start + workers_per_batch; ++worker_idx) {
        WorkerSlot &slot = *pool->slots[static_cast<size_t>(worker_idx)];
        wait_or_throw(slot);
        if (slot.log_emitted) {
            batch_logs[static_cast<size_t>(log_count++)] = slot.log;
            env_metric_sums_accumulate(pool->metric_sums, slot.log);
        }
    }
    return batch_views(*pool, batch_start, batch_logs.data(), log_count);
}

void env_pool_send(EnvPool *pool, const float *actions) {
    SPC_CHECK(pool->held_batch_count >= 1, "env_pool_send needs an env_pool_recv first");
    if (!pool->actions_checked) {
        pool->actions_checked = true;
        check_first_actions(actions, static_cast<size_t>(pool->batch_agent_count) * 2);
    }
    // the actions belong to the batch received first
    const int batch_start = pool->held_batch_start[0];
    pool->held_batch_start[0] = pool->held_batch_start[1];
    pool->held_batch_count -= 1;
    step_batch(*pool, batch_start, actions);
}

// ---- independent batches

int env_pool_batch_count(const EnvPool *pool) {
    return static_cast<int>(pool->batch_states.size());
}

bool env_pool_batch_ready(const EnvPool *pool, int batch_index) {
    SPC_CHECK(batch_index >= 0 && batch_index < env_pool_batch_count(pool), "batch {} of {}", batch_index,
              env_pool_batch_count(pool));
    const BatchState &state = pool->batch_states[static_cast<size_t>(batch_index)];
    return pool->reset_done && !state.received && workers_done(*pool, batch_index * pool->pool_config.workers_per_batch);
}

EnvBatch env_pool_recv_batch(EnvPool *pool, int batch_index) {
    SPC_CHECK(pool->reset_done, "env_pool_recv_batch needs env_pool_async_reset first");
    SPC_CHECK(batch_index >= 0 && batch_index < env_pool_batch_count(pool), "batch {} of {}", batch_index,
              env_pool_batch_count(pool));
    BatchState &state = pool->batch_states[static_cast<size_t>(batch_index)];
    const int workers_per_batch = pool->pool_config.workers_per_batch;
    const int batch_start = batch_index * workers_per_batch;
    SPC_CHECK(!state.received, "env_pool_recv_batch: batch {} still waits for its actions", batch_index);
    for (int held = 0; held < pool->held_batch_count; ++held) {
        SPC_CHECK(pool->held_batch_start[static_cast<size_t>(held)] != batch_start,
                  "env_pool_recv_batch: batch {} is held through env_pool_recv", batch_index);
    }
    int log_count = 0;
    for (int worker_idx = batch_start; worker_idx < batch_start + workers_per_batch; ++worker_idx) {
        WorkerSlot &slot = *pool->slots[static_cast<size_t>(worker_idx)];
        wait_or_throw(slot);
        if (slot.log_emitted) {
            state.logs[static_cast<size_t>(log_count++)] = slot.log;
            env_metric_sums_accumulate(state.metric_sums, slot.log);
        }
    }
    state.received = true;
    return batch_views(*pool, batch_start, state.logs.data(), log_count);
}

void env_pool_send_batch(EnvPool *pool, int batch_index, const float *actions) {
    SPC_CHECK(batch_index >= 0 && batch_index < env_pool_batch_count(pool), "batch {} of {}", batch_index,
              env_pool_batch_count(pool));
    BatchState &state = pool->batch_states[static_cast<size_t>(batch_index)];
    SPC_CHECK(state.received, "env_pool_send_batch: batch {} was not received", batch_index);
    if (!state.actions_checked) {
        state.actions_checked = true;
        check_first_actions(actions, static_cast<size_t>(pool->batch_agent_count) * 2);
    }
    state.received = false;
    step_batch(*pool, batch_index * pool->pool_config.workers_per_batch, actions);
}

void env_pool_drain_metrics(EnvPool *pool, EnvMetricSums *sums) {
    env_metric_sums_merge(*sums, pool->metric_sums);
    env_metric_sums_clear(pool->metric_sums);
    // logs received through the independent-batch interface: batch after batch, so the sums do not depend on the
    // order in which the batches happened to be served
    for (BatchState &state : pool->batch_states) {
        env_metric_sums_merge(*sums, state.metric_sums);
        env_metric_sums_clear(state.metric_sums);
    }
}

void env_pool_destroy(EnvPool *pool) {
    if (pool == nullptr) return;
    teardown(pool);
}

ObservationLayout env_pool_observation_layout(const EnvPool *pool) {
    return pool->layout;
}

int env_pool_agent_count(const EnvPool *pool) {
    return pool->agent_count;
}

int env_pool_batch_agent_count(const EnvPool *pool) {
    return pool->batch_agent_count;
}

EnvPoolObservationBuffer env_pool_observation_buffer(EnvPool *pool) {
    const PageBuffer &buffer = pool->pool_config.observations_float16 ? pool->observations_float16
                                                                      : pool->observations_float32;
    return EnvPoolObservationBuffer{buffer.data, buffer.byte_count};
}

const std::vector<int> &env_pool_worker_cpus(const EnvPool *pool) {
    return pool->pinning.worker_cpus;
}

const std::vector<int> &env_pool_driver_cpus(const EnvPool *pool) {
    return pool->pinning.driver_cpus;
}

const std::vector<CacheDomainShare> &env_pool_worker_shares(const EnvPool *pool) {
    return pool->worker_shares;
}

const std::vector<std::vector<int>> &env_pool_worker_affinities(const EnvPool *pool) {
    return pool->worker_affinities;
}

void env_pool_bind_driver_thread(EnvPool *pool) {
    if (pool->pinning.driver_cpus.empty() || pool->driver_bound) return;
    pool->released_driver_cpus = current_thread_affinity();
    set_current_thread_affinity(pool->pinning.driver_cpus);
    pool->driver_bound = true;
}

void env_pool_release_driver_thread(EnvPool *pool) {
    if (!pool->driver_bound) return;
    set_current_thread_affinity(pool->released_driver_cpus);
    pool->driver_bound = false;
}

}  // namespace spc
