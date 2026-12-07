#include "env/env_pool.hpp"

#include "base/check.hpp"
#include "env/cpu_topology.hpp"
#include "env/drive_worker.hpp"
#include "env/futex_sequence.hpp"
#include "env/seed_chain.hpp"
#include "env/tape_worker.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <format>
#include <memory>
#include <mutex>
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

struct ExecutorGroup;

// One worker's mailbox. The driver writes command/reset_seed, then publishes them by advancing command_sequence
// (worker threads) or by queueing the command with its sequence number in the worker's ExecutorGroup (executors);
// whoever runs the command writes the results, then publishes them by setting done_sequence to the command's
// sequence number. Publishing goes through futex_sequence.hpp (release store + futex wake, acquire load + futex
// wait) or through the group's mutex, so each side reads the other's fields only after seeing the matching sequence.
struct alignas(64) WorkerSlot {
    // fixed before the thread starts
    int row_slot = 0;    // the worker's place in the pool's rows: its rows start at row_slot * agents_per_worker
    bool tape = false;   // a tape worker (EnvPoolConfig::replay_workers_per_batch) in place of a DriveWorker
    int worker_idx = 0;  // its index among the workers of its kind: the self-play workers, or the tape workers
    int seed_idx = 0;    // its child of the pool's seed: worker_idx, for a tape worker after the self-play workers'
    std::vector<int> allowed_cpus;  // the CPUs the thread is restricted to (WorkerPinningPlan); empty = not pinned
    std::optional<uint64_t> creation_seed;
    std::optional<CacheDomainShare> share;  // self-play workers only
    // driver -> worker
    WorkerCommand command = WorkerCommand::create;
    std::optional<uint64_t> reset_seed;
    std::atomic<uint32_t> command_sequence{0};
    // worker -> driver
    std::atomic<uint32_t> done_sequence{0};
    bool log_emitted = false;
    SimLogValues log{};
    SimTapeStats step_stats{};  // a tape worker's last step (tape_worker_step); zeros after any other command
    bool failed = false;   // sticky: a failed worker runs no further command
    std::string failure;
    std::vector<int> affinity;
    // the thread that runs the worker's command only (one command of a worker is in flight at a time)
    DriveWorker *drive_worker = nullptr;  // a self-play worker's
    TapeWorker *tape_worker = nullptr;    // a tape worker's
    bool rows_touched = false;  // executors: the worker's rows have had their first touch (a worker thread does it at start)
    // driver thread only
    uint32_t posted_sequence = 0;
    bool pending = false;
    std::thread thread;                        // worker threads: the worker's own thread
    ExecutorGroup *executor_group = nullptr;   // executors: where the worker's commands go; fixed before the first one
};

// A piece's executors help another piece only if that one was planned with this many times their own piece's workers
// per hardware thread, or more. Measured on the cluster (2026-11-25, 4 ranks of 60 CPUs on one socket; jobs 10600,
// 10687, 10731, 10752): a step that runs in another cache domain finds neither its worker's state nor its map in
// that domain's cache, so help between pieces of the same load made every rank's rollouts 3 to 5 % longer (7 to
// 12 % of the steps moved), while without any help the reference's plan lets its fullest piece pace the rank (10
// workers on 4 hardware threads where the others have 2.1 per thread: 1.53 s per rollout against 1.33 to 1.41 s).
// With this bar the fuller pieces of that plan are helped (ratios 1.18 for the piece at 2.5 workers per thread, 1.06
// to 1.09 for the pieces at 2.25): 2 % of those ranks' steps move and all four ranks take 1.35 to 1.39 s. A bar of
// 1.1 left the pieces at 2.25 out and their rank at 1.42 s. On the even plan (WorkerSpread::even) only its emptiest
// piece helps its fullest (2.0 against 2.19), under 1 % of the steps, with no measurable effect.
constexpr double EXECUTOR_HELP_LOAD_RATIO = 1.05;

// Executors (EnvPoolConfig::worker_executors): one cache-domain piece of the pool's CPUs. The commands of its workers
// wait here in the order in which they were posted, and one thread per hardware thread of the piece runs them, each
// from start to end. An executor whose piece has nothing queued runs a command that waits in a clearly fuller piece
// (take_waiting_command_elsewhere, EXECUTOR_HELP_LOAD_RATIO), so a crowded piece does not pace the pool while
// hardware threads idle next to it. Locks: one group's mutex at a time, never two.
struct ExecutorGroup {
    struct PostedCommand {
        WorkerSlot *slot;
        uint32_t sequence;
    };
    std::vector<int> cpus;  // the piece's hardware threads, sorted; executor i is pinned to cpus[i]
    int worker_count = 0;   // the workers planned into the piece
    // fixed before the executors start: the fuller pieces this piece's executors help, and the pieces that help it
    std::vector<ExecutorGroup *> helped_pieces;
    std::vector<ExecutorGroup *> helping_pieces;
    std::mutex mutex;
    std::condition_variable changed;    // a command was posted, help was called for, or stop was set
    std::condition_variable started;    // an executor has pinned itself
    std::deque<PostedCommand> posted;   // guarded by mutex
    int waiting_count = 0;              // guarded by mutex: executors of the piece that wait in `changed`
    int help_calls = 0;                 // guarded by mutex: another piece asked a waiting executor to look around
    bool stop = false;                  // guarded by mutex
    size_t started_count = 0;           // guarded by mutex
    std::atomic<int64_t> helped_count{0};  // commands of other pieces that this piece's executors ran
    std::vector<std::vector<int>> executor_affinities;  // [cpus.size()]: what executor i may run on, as it recorded it
    std::vector<std::thread> executors;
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
    // the same for the batch's tape workers (env_pool_drain_replay)
    EnvMetricSums replay_metric_sums;
    SimTapeStats replay_stats{};
};

struct EnvPool {
    SimEnvConfig env_config{};
    EnvPoolConfig pool_config;
    ObservationLayout layout{};
    std::vector<std::string> map_files;
    std::vector<std::string> preloaded_map_files;
    bool map_cache_preloaded = false;
    int agents_per_worker = 0;
    int agent_count = 0;
    int batch_agent_count = 0;
    // Workers in row order: batch after batch, in each its workers_per_batch self-play workers and then its
    // replay_workers_per_batch tape workers. Without tape workers a worker's slot is its index.
    int slots_per_batch = 0;  // workers_per_batch + replay_workers_per_batch
    int slot_count = 0;       // every worker of the pool
    ReplaySource *replay_source = nullptr;  // the tape workers' store and maps; owned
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
    std::vector<std::unique_ptr<ExecutorGroup>> executor_groups;  // empty with worker threads
    WorkerPinningPlan pinning;       // of the self-play workers
    ExtraWorkerPlan replay_pinning;  // the tape workers' CPUs beside that plan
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
    EnvMetricSums replay_metric_sums;      // the tape workers' (env_pool_drain_replay)
    SimTapeStats replay_stats{};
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

size_t first_row_of(const EnvPool &pool, const WorkerSlot &slot) {
    return static_cast<size_t>(slot.row_slot) * static_cast<size_t>(pool.agents_per_worker);
}

// The worker's rows of the float16 transport buffer; null without float16 transport.
uint16_t *worker_float16_observations(const EnvPool &pool, const WorkerSlot &slot) {
    if (!pool.pool_config.observations_float16) return nullptr;
    return rows_of<uint16_t>(pool.observations_float16, first_row_of(pool, slot), row_float_count(pool));
}

SimAgentBuffers worker_buffers(const EnvPool &pool, const WorkerSlot &slot) {
    const size_t first_row = first_row_of(pool, slot);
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
void initialize_worker_rows(const EnvPool &pool, const WorkerSlot &slot) {
    const size_t rows = static_cast<size_t>(pool.agents_per_worker);
    const size_t first_row = first_row_of(pool, slot);
    SimAgentBuffers buffers = worker_buffers(pool, slot);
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
        if (slot.tape) {
            slot.tape_worker = tape_worker_create(*pool.replay_source, slot.creation_seed, worker_buffers(pool, slot),
                                                  worker_float16_observations(pool, slot),
                                                  pool.pool_config.reference_observations);
            return;
        }
        slot.drive_worker = drive_worker_create(pool.env_config, pool.map_files, slot.creation_seed, slot.share,
                                                worker_buffers(pool, slot), worker_float16_observations(pool, slot),
                                                pool.pool_config.reference_observations, std::nullopt,
                                                pool.pool_config.red_light_rule);
        return;  // vector.py sends no observations before the first reset
    case WorkerCommand::reset:
        if (slot.tape) {
            tape_worker_reset(*slot.tape_worker, slot.reset_seed);
        } else {
            drive_worker_reset(*slot.drive_worker, slot.reset_seed);
        }
        return;
    case WorkerCommand::step:
        if (slot.tape) {
            slot.log_emitted = tape_worker_step(*slot.tape_worker, &slot.log, &slot.step_stats);
        } else {
            slot.log_emitted = drive_worker_step(*slot.drive_worker, &slot.log);
        }
        return;
    case WorkerCommand::exit:
        return;
    }
}

// Runs the command the driver posted to the slot and publishes its end under the command's sequence number: the body
// of a worker thread's loop and of an executor's.
void run_posted_command(const EnvPool &pool, WorkerSlot &slot, uint32_t sequence) {
    const WorkerCommand command = slot.command;
    slot.log_emitted = false;
    slot.step_stats = SimTapeStats{};
    if (command == WorkerCommand::exit) {
        drive_worker_destroy(slot.drive_worker);
        slot.drive_worker = nullptr;
        tape_worker_destroy(slot.tape_worker);
        slot.tape_worker = nullptr;
    } else if (!slot.failed) {
        try {
            run_worker_command(pool, slot, command);
        } catch (const std::exception &error) {
            slot.failed = true;
            slot.failure = error.what();
        }
    }
    futex_sequence_publish(slot.done_sequence, sequence);
}

void worker_main(const EnvPool *pool, WorkerSlot *slot) {
    if (!slot->allowed_cpus.empty()) set_current_thread_affinity(slot->allowed_cpus);
    slot->affinity = current_thread_affinity();
    initialize_worker_rows(*pool, *slot);
    uint32_t seen_sequence = 0;
    while (true) {
        seen_sequence = futex_sequence_wait_change(slot->command_sequence, seen_sequence);
        const bool last_command = slot->command == WorkerCommand::exit;  // read before the driver may post again
        run_posted_command(*pool, *slot, seen_sequence);
        if (last_command) return;
    }
}

// For an executor whose own piece has nothing queued: a command that waits in one of the fuller pieces it helps
// without an executor of that piece free for it, the oldest one of the piece where the most wait. A step leaves its
// cache domain only in exchange for a hardware thread that would have been idle; its worker's later steps are queued
// at home again.
bool take_waiting_command_elsewhere(ExecutorGroup &group, ExecutorGroup::PostedCommand &posted) {
    while (true) {
        ExecutorGroup *fullest = nullptr;
        int most_waiting = 0;
        for (ExecutorGroup *other : group.helped_pieces) {
            std::lock_guard lock(other->mutex);
            const int waiting = static_cast<int>(other->posted.size()) - other->waiting_count;
            if (waiting > most_waiting) {
                most_waiting = waiting;
                fullest = other;
            }
        }
        if (fullest == nullptr) return false;
        std::lock_guard lock(fullest->mutex);
        if (static_cast<int>(fullest->posted.size()) <= fullest->waiting_count) continue;  // taken meanwhile: look again
        posted = fullest->posted.front();
        fullest->posted.pop_front();
        group.helped_count.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
}

// A command was posted to `group` and none of its executors is free for it: wakes one waiting executor of a piece
// that helps this one, if there is one that neither a command of its own piece nor an earlier call will take.
void call_for_help(ExecutorGroup &group) {
    for (ExecutorGroup *other : group.helping_pieces) {
        {
            std::lock_guard lock(other->mutex);
            if (other->waiting_count <= other->help_calls + static_cast<int>(other->posted.size())) continue;
            other->help_calls += 1;
        }
        other->changed.notify_one();
        return;
    }
}

// The executor of one hardware thread of a cache-domain piece: takes the piece's oldest posted command and runs it to
// its end, whichever of the piece's workers it belongs to; with nothing queued for its piece, a command that waits in
// another piece. No two commands of one worker are in flight, so a worker's state is only ever used by one thread at
// a time; the simulator keeps nothing per thread between calls (sim.c sets its thread-local context around every
// call).
void executor_main(const EnvPool *pool, ExecutorGroup *group, size_t executor_idx) {
    const int cpu[1] = {group->cpus[executor_idx]};
    set_current_thread_affinity(cpu);
    {
        std::lock_guard lock(group->mutex);
        group->executor_affinities[executor_idx] = current_thread_affinity();
        group->started_count += 1;
    }
    group->started.notify_all();
    while (true) {
        ExecutorGroup::PostedCommand posted{};
        bool have_command = false;
        bool pass_call_on = false;
        {
            std::lock_guard lock(group->mutex);
            if (!group->posted.empty()) {
                posted = group->posted.front();
                group->posted.pop_front();
                have_command = true;
                // a call for help may have woken this executor instead of one without work
                pass_call_on = group->help_calls > 0 && group->waiting_count > 0;
            } else if (group->stop) {
                return;  // every command posted to the piece has run
            } else if (group->help_calls > 0) {
                group->help_calls -= 1;  // this executor is the one that looks around
            }
        }
        if (pass_call_on) group->changed.notify_one();
        if (!have_command) have_command = take_waiting_command_elsewhere(*group, posted);
        if (!have_command) {
            std::unique_lock lock(group->mutex);
            group->waiting_count += 1;
            group->changed.wait(lock, [&] { return group->stop || !group->posted.empty() || group->help_calls > 0; });
            group->waiting_count -= 1;
            continue;
        }
        if (!posted.slot->rows_touched) {
            initialize_worker_rows(*pool, *posted.slot);
            posted.slot->rows_touched = true;
        }
        run_posted_command(*pool, *posted.slot, posted.sequence);
    }
}

void post_command(WorkerSlot &slot, WorkerCommand command, std::optional<uint64_t> reset_seed) {
    SPC_CHECK(!slot.pending, "worker {} still has a command in flight", slot.row_slot);
    slot.command = command;
    slot.reset_seed = reset_seed;
    slot.posted_sequence += 1;
    slot.pending = true;
    if (slot.executor_group != nullptr) {
        ExecutorGroup &group = *slot.executor_group;
        bool no_executor_free = false;
        {
            std::lock_guard lock(group.mutex);
            group.posted.push_back({&slot, slot.posted_sequence});
            no_executor_free = static_cast<int>(group.posted.size()) > group.waiting_count;
        }
        group.changed.notify_one();
        if (no_executor_free && !group.helping_pieces.empty()) call_for_help(group);
        return;
    }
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
    throw EnvError(std::format("env {} {} failed: {}", slot.tape ? "tape worker" : "worker", slot.worker_idx,
                               slot.failure));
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
    // Executors: every worker that was given a command ends it and gives up its simulator, then the executors end.
    for (std::unique_ptr<WorkerSlot> &slot : pool->slots) {
        if (slot->executor_group == nullptr || slot->posted_sequence == 0) continue;
        wait_command_done(*slot);
        post_command(*slot, WorkerCommand::exit, std::nullopt);
    }
    for (std::unique_ptr<WorkerSlot> &slot : pool->slots) {
        if (slot->executor_group != nullptr) wait_command_done(*slot);
    }
    for (std::unique_ptr<ExecutorGroup> &group : pool->executor_groups) {
        {
            std::lock_guard lock(group->mutex);
            group->stop = true;
        }
        group->changed.notify_all();
        for (std::thread &executor : group->executors) executor.join();
    }
    if (pool->driver_bound) env_pool_release_driver_thread(pool);
    replay_source_close(pool->replay_source);  // every tape worker is destroyed by now
    if (pool->map_cache_preloaded) {
        try {
            release_map_list(pool->env_config, pool->preloaded_map_files);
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
    const int workers_per_batch = pool->pool_config.workers_per_batch;
    const int replay_workers_per_batch = pool->pool_config.replay_workers_per_batch;
    const int replay_worker_count = worker_count / workers_per_batch * replay_workers_per_batch;
    // one child seed per worker; the self-play workers' are the first worker_count, as without tape workers
    std::vector<std::optional<uint64_t>> worker_seeds =
        spawn_child_seeds(pool->pool_config.seed, worker_count + replay_worker_count);
    pool->replay_pinning = plan_extra_workers(pool->pinning, replay_worker_count);
    for (int row_slot = 0; row_slot < pool->slot_count; ++row_slot) {
        const int batch_idx = row_slot / pool->slots_per_batch;
        const int place = row_slot % pool->slots_per_batch;
        auto slot = std::make_unique<WorkerSlot>();
        slot->row_slot = row_slot;
        slot->tape = place >= workers_per_batch;
        if (slot->tape) {
            slot->worker_idx = batch_idx * replay_workers_per_batch + place - workers_per_batch;
            slot->seed_idx = worker_count + slot->worker_idx;
            slot->allowed_cpus = pool->replay_pinning.worker_affinities[static_cast<size_t>(slot->worker_idx)];
        } else {
            slot->worker_idx = batch_idx * workers_per_batch + place;
            slot->seed_idx = slot->worker_idx;
            if (!pool->pinning.worker_affinities.empty()) {
                slot->allowed_cpus = pool->pinning.worker_affinities[static_cast<size_t>(slot->worker_idx)];
            }
            if (!pool->worker_shares.empty()) slot->share = pool->worker_shares[static_cast<size_t>(slot->worker_idx)];
        }
        slot->creation_seed = worker_seeds[static_cast<size_t>(slot->seed_idx)];
        pool->slots.push_back(std::move(slot));
    }
    if (pool->pool_config.worker_executors) {
        // one group per cache-domain piece (the workers of a piece have the same allowed CPUs), in the order in
        // which the self-play workers name them; a tape worker's CPUs are a piece of theirs (plan_extra_workers)
        for (const bool tape : {false, true}) {
            for (std::unique_ptr<WorkerSlot> &slot : pool->slots) {
                if (slot->tape != tape) continue;
                SPC_CHECK(!slot->allowed_cpus.empty(), "worker {} has no CPUs for its executors", slot->row_slot);
                for (std::unique_ptr<ExecutorGroup> &group : pool->executor_groups) {
                    if (group->cpus == slot->allowed_cpus) slot->executor_group = group.get();
                }
                if (slot->executor_group != nullptr) continue;
                pool->executor_groups.push_back(std::make_unique<ExecutorGroup>());
                slot->executor_group = pool->executor_groups.back().get();
                slot->executor_group->cpus = slot->allowed_cpus;
                slot->executor_group->executor_affinities.resize(slot->allowed_cpus.size());
            }
        }
        for (std::unique_ptr<WorkerSlot> &slot : pool->slots) slot->executor_group->worker_count += 1;
        // who helps whom: only a piece that is clearly fuller gets help (EXECUTOR_HELP_LOAD_RATIO)
        for (std::unique_ptr<ExecutorGroup> &group : pool->executor_groups) {
            for (std::unique_ptr<ExecutorGroup> &other : pool->executor_groups) {
                // workers per hardware thread of `other` >= ratio * those of `group`, without the divisions
                const double other_load = static_cast<double>(other->worker_count) * static_cast<double>(group->cpus.size());
                const double own_load = static_cast<double>(group->worker_count) * static_cast<double>(other->cpus.size());
                if (other != group && other_load >= EXECUTOR_HELP_LOAD_RATIO * own_load) {
                    group->helped_pieces.push_back(other.get());
                    other->helping_pieces.push_back(group.get());
                }
            }
        }
        for (std::unique_ptr<ExecutorGroup> &group : pool->executor_groups) {
            for (size_t executor_idx = 0; executor_idx < group->cpus.size(); ++executor_idx) {
                group->executors.emplace_back(executor_main, pool, group.get(), executor_idx);
            }
        }
        for (std::unique_ptr<ExecutorGroup> &group : pool->executor_groups) {
            std::unique_lock lock(group->mutex);
            group->started.wait(lock, [&] { return group->started_count == group->cpus.size(); });
        }
        for (std::unique_ptr<WorkerSlot> &slot : pool->slots) post_command(*slot, WorkerCommand::create, std::nullopt);
    } else {
        for (std::unique_ptr<WorkerSlot> &slot : pool->slots) {
            post_command(*slot, WorkerCommand::create, std::nullopt);  // published before the thread exists
            slot->thread = std::thread(worker_main, pool, slot.get());
        }
    }
    int failed_worker = -1;
    for (std::unique_ptr<WorkerSlot> &slot : pool->slots) {
        if (!wait_command_done(*slot) && failed_worker < 0) failed_worker = slot->row_slot;
        if (slot->executor_group != nullptr) {
            // a worker runs wherever one of its piece's executors runs
            for (const std::vector<int> &executor_affinity : slot->executor_group->executor_affinities) {
                slot->affinity.insert(slot->affinity.end(), executor_affinity.begin(), executor_affinity.end());
            }
            std::sort(slot->affinity.begin(), slot->affinity.end());
        }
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
    SPC_CHECK(pool_config.replay_workers_per_batch >= 0, "replay_workers_per_batch {}",
              pool_config.replay_workers_per_batch);
    if (pool_config.worker_executors && !pool_config.pin_workers) {
        throw EnvError("worker_executors needs pin_workers: an executor belongs to one hardware thread");
    }
    std::string config_error = env_config_error(env_config);
    if (!config_error.empty()) throw EnvError(config_error);

    EnvPool *pool = new EnvPool{};
    try {
        pool->env_config = env_config;
        pool->pool_config = pool_config;
        pool->layout = observation_layout(env_config);
        pool->map_files = list_map_files(env_config);
        pool->agents_per_worker = env_config.num_agents;
        pool->slots_per_batch = pool_config.workers_per_batch + pool_config.replay_workers_per_batch;
        pool->slot_count = pool_config.worker_count / pool_config.workers_per_batch * pool->slots_per_batch;
        pool->agent_count = pool->slot_count * env_config.num_agents;
        pool->batch_agent_count = pool->slots_per_batch * env_config.num_agents;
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
                                    // executors: a worker's CPUs are its cache-domain piece, served by the
                                    // piece's executors
                                    pool_config.workers_float_in_cache_domain || pool_config.worker_executors
                                        ? WorkerAffinity::cache_domain
                                        : WorkerAffinity::hardware_thread,
                                    pool_config.even_worker_spread ? WorkerSpread::even : WorkerSpread::reference,
                                    pool_config.worker_order_by_cache_domain ? WorkerOrder::by_cache_domain
                                                                             : WorkerOrder::reference);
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
            // Only preload maps this rank's workers actually use (e.g. 1/8 of maps with dedicated_maps).
            const std::span<const std::string> active_maps =
                std::span<const std::string>(pool->map_files).first(static_cast<size_t>(env_config.num_maps));
            if (pool_config.dedicated_maps && !pool->worker_shares.empty()) {
                for (const CacheDomainShare &share : pool->worker_shares) {
                    for (const std::string &path : cache_domain_map_files(active_maps, share)) {
                        if (std::find(pool->preloaded_map_files.begin(), pool->preloaded_map_files.end(), path) ==
                            pool->preloaded_map_files.end()) {
                            pool->preloaded_map_files.push_back(path);
                        }
                    }
                }
            } else {
                pool->preloaded_map_files.assign(active_maps.begin(), active_maps.end());
            }
            preload_map_list(env_config, pool->preloaded_map_files);
            pool->map_cache_preloaded = true;
        }
        if (pool_config.replay_workers_per_batch > 0) {
            pool->replay_source = replay_source_open(env_config, pool_config.replay);
            // the policy reads the rows of both kinds of worker
            SPC_CHECK(observation_layout(pool->replay_source->env_config).row_float_count
                          == pool->layout.row_float_count,
                      "a tape worker's observation row differs from a self-play worker's");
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
    // as at creation: one child per worker, the self-play workers' first
    std::vector<std::optional<uint64_t>> reset_seeds = spawn_child_seeds(seed, pool->slot_count);
    for (std::unique_ptr<WorkerSlot> &slot : pool->slots) {
        post_command(*slot, WorkerCommand::reset, reset_seeds[static_cast<size_t>(slot->seed_idx)]);
    }
}

namespace {

// Whether the protocol allows a recv now: after a reset, with at most one batch waiting for its actions, and that
// batch must not be the one the recv would return (its workers have not been stepped since).
bool recv_allowed(const EnvPool &pool) {
    if (!pool.reset_done || pool.held_batch_count >= 2) return false;
    const size_t next_batch = static_cast<size_t>(pool.next_batch_start / pool.slots_per_batch);
    if (pool.batch_states[next_batch].received) return false;  // held through the independent-batch interface
    return pool.held_batch_count == 0 || pool.held_batch_start[0] != pool.next_batch_start;
}

// The views of the batch that starts at worker slot batch_start, with `logs` as its log array.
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

// Copies the actions into the rows of the batch that starts at worker slot batch_start and steps its workers.
void step_batch(EnvPool &pool, int batch_start, const float *actions) {
    const size_t action_count = static_cast<size_t>(pool.batch_agent_count) * 2;
    const size_t first_row = static_cast<size_t>(batch_start) * static_cast<size_t>(pool.agents_per_worker);
    std::memcpy(rows_of<float>(pool.actions, first_row, 2), actions, action_count * sizeof(float));
    for (int row_slot = batch_start; row_slot < batch_start + pool.slots_per_batch; ++row_slot) {
        post_command(*pool.slots[static_cast<size_t>(row_slot)], WorkerCommand::step, std::nullopt);
    }
}

bool workers_done(const EnvPool &pool, int batch_start) {
    for (int row_slot = batch_start; row_slot < batch_start + pool.slots_per_batch; ++row_slot) {
        const WorkerSlot &slot = *pool.slots[static_cast<size_t>(row_slot)];
        if (slot.pending && slot.done_sequence.load(std::memory_order_acquire) != slot.posted_sequence) return false;
    }
    return true;
}

void add_tape_stats(SimTapeStats &total, const SimTapeStats &added) {
    total.episodes += added.episodes;
    total.steps += added.steps;
    total.partner_steps += added.partner_steps;
    total.lean_steps += added.lean_steps;
    total.blameless_collisions += added.blameless_collisions;
    total.route_ends += added.route_ends;
    total.rejected_starts += added.rejected_starts;
}

// Waits for the workers of the batch that starts at worker slot batch_start and takes what their last command left:
// the self-play workers' env logs into logs [workers_per_batch] and metric_sums, the tape workers' into
// replay_metric_sums, with their steps' counts in replay_stats. Returns the number of logs written to `logs`.
int receive_batch(EnvPool &pool, int batch_start, SimLogValues *logs, EnvMetricSums &metric_sums,
                  EnvMetricSums &replay_metric_sums, SimTapeStats &replay_stats) {
    int log_count = 0;
    for (int row_slot = batch_start; row_slot < batch_start + pool.slots_per_batch; ++row_slot) {
        WorkerSlot &slot = *pool.slots[static_cast<size_t>(row_slot)];
        wait_or_throw(slot);
        if (slot.tape) {
            if (slot.log_emitted) env_metric_sums_accumulate(replay_metric_sums, slot.log);
            add_tape_stats(replay_stats, slot.step_stats);
            slot.step_stats = SimTapeStats{};  // a batch can be received once per step: nothing is counted twice
        } else if (slot.log_emitted) {
            logs[log_count++] = slot.log;
            env_metric_sums_accumulate(metric_sums, slot.log);
        }
    }
    return log_count;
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
    const int batch_start = pool->next_batch_start;
    pool->held_batch_start[static_cast<size_t>(pool->held_batch_count++)] = batch_start;
    pool->next_batch_start = (batch_start + pool->slots_per_batch) % pool->slot_count;
    std::vector<SimLogValues> &batch_logs = pool->batch_logs[static_cast<size_t>(pool->next_log_array)];
    pool->next_log_array = 1 - pool->next_log_array;
    const int log_count = receive_batch(*pool, batch_start, batch_logs.data(), pool->metric_sums,
                                        pool->replay_metric_sums, pool->replay_stats);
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
    return pool->reset_done && !state.received && workers_done(*pool, batch_index * pool->slots_per_batch);
}

EnvBatch env_pool_recv_batch(EnvPool *pool, int batch_index) {
    SPC_CHECK(pool->reset_done, "env_pool_recv_batch needs env_pool_async_reset first");
    SPC_CHECK(batch_index >= 0 && batch_index < env_pool_batch_count(pool), "batch {} of {}", batch_index,
              env_pool_batch_count(pool));
    BatchState &state = pool->batch_states[static_cast<size_t>(batch_index)];
    const int batch_start = batch_index * pool->slots_per_batch;
    SPC_CHECK(!state.received, "env_pool_recv_batch: batch {} still waits for its actions", batch_index);
    for (int held = 0; held < pool->held_batch_count; ++held) {
        SPC_CHECK(pool->held_batch_start[static_cast<size_t>(held)] != batch_start,
                  "env_pool_recv_batch: batch {} is held through env_pool_recv", batch_index);
    }
    const int log_count = receive_batch(*pool, batch_start, state.logs.data(), state.metric_sums,
                                        state.replay_metric_sums, state.replay_stats);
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
    step_batch(*pool, batch_index * pool->slots_per_batch, actions);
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

void env_pool_drain_replay(EnvPool *pool, EnvMetricSums *sums, SimTapeStats *stats) {
    env_metric_sums_merge(*sums, pool->replay_metric_sums);
    env_metric_sums_clear(pool->replay_metric_sums);
    add_tape_stats(*stats, pool->replay_stats);
    pool->replay_stats = SimTapeStats{};
    for (BatchState &state : pool->batch_states) {  // batch after batch, as env_pool_drain_metrics
        env_metric_sums_merge(*sums, state.replay_metric_sums);
        env_metric_sums_clear(state.replay_metric_sums);
        add_tape_stats(*stats, state.replay_stats);
        state.replay_stats = SimTapeStats{};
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

int env_pool_replay_agent_count(const EnvPool *pool) {
    return env_pool_replay_batch_agent_count(pool) * env_pool_batch_count(pool);
}

int env_pool_replay_batch_agent_count(const EnvPool *pool) {
    return pool->pool_config.replay_workers_per_batch * pool->agents_per_worker;
}

std::string env_pool_replay_text(const EnvPool *pool) {
    if (pool->replay_source == nullptr) return {};
    const int replay_workers_per_batch = pool->pool_config.replay_workers_per_batch;
    std::string text = std::format("{}; {} tape workers, {} per batch of {} self-play workers",
                                   describe_replay_source(*pool->replay_source),
                                   env_pool_batch_count(pool) * replay_workers_per_batch, replay_workers_per_batch,
                                   pool->pool_config.workers_per_batch);
    for (size_t domain_idx = 0; domain_idx < pool->replay_pinning.domain_worker_counts.size(); ++domain_idx) {
        text += std::format("{}{}", domain_idx == 0 ? "; per cache domain: " : ", ",
                            pool->replay_pinning.domain_worker_counts[domain_idx]);
    }
    return text;
}

std::string env_pool_replay_load_text(const EnvPool *pool) {
    return pool->replay_source == nullptr ? std::string() : describe_replay_source_load(*pool->replay_source);
}

uint64_t env_pool_replay_store_bytes(const EnvPool *pool) {
    return pool->replay_source == nullptr ? 0 : sim_replay_store_header(pool->replay_source->store)->file_bytes;
}

EnvPoolObservationBuffer env_pool_observation_buffer(EnvPool *pool) {
    const PageBuffer &buffer = pool->pool_config.observations_float16 ? pool->observations_float16
                                                                      : pool->observations_float32;
    return EnvPoolObservationBuffer{buffer.data, buffer.byte_count};
}

EnvPoolPinnedBuffers env_pool_pinned_buffers(EnvPool *pool) {
    return EnvPoolPinnedBuffers{
        .observations = env_pool_observation_buffer(pool),
        .rewards = {pool->rewards.data, pool->rewards.byte_count},
        .terminals = {pool->terminals.data, pool->terminals.byte_count},
        .truncations = {pool->truncations.data, pool->truncations.byte_count},
        .masks = {pool->masks.data, pool->masks.byte_count},
    };
}

const std::vector<int> &env_pool_worker_cpus(const EnvPool *pool) {
    return pool->pinning.worker_cpus;
}

std::string env_pool_worker_plan_text(const EnvPool *pool) {
    return pool->pinning.worker_cpus.empty() ? std::string() : describe_worker_plan(pool->pinning);
}

int64_t env_pool_helped_command_count(const EnvPool *pool) {
    int64_t count = 0;
    for (const std::unique_ptr<ExecutorGroup> &group : pool->executor_groups) {
        count += group->helped_count.load(std::memory_order_relaxed);
    }
    return count;
}

std::vector<int> env_pool_executor_cpus(const EnvPool *pool) {
    std::vector<int> cpus;
    for (const std::unique_ptr<ExecutorGroup> &group : pool->executor_groups) {
        for (const std::vector<int> &executor_affinity : group->executor_affinities) {
            cpus.insert(cpus.end(), executor_affinity.begin(), executor_affinity.end());
        }
    }
    return cpus;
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
