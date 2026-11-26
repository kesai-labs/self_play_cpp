// Runs a trace case (trace_golden.hpp) through the C++ env stack and reports every mismatch:
//   run_with_drive_workers  one thread, DriveWorker + sim_api.h directly; the Multiprocessing protocol of
//                           vector.py is emulated: a worker runs its pending command when its result is received
//                           (recv, or the drain at the start of a reset)
//   run_with_env_pool       the threaded EnvPool, as the trainer will use it
// Golden update mode (SPC_UPDATE_GOLDENS=1, tests/harness/test_harness.hpp): the first test case of a case in a
// process first writes the case's recv and metric lines from what run_with_drive_workers measures, keeping the
// case's inputs; every test case then compares with the file as usual, so the threaded pool is checked against what
// the single-threaded workers wrote.
#pragma once

#include "env/cpu_topology.hpp"
#include "env/drive_worker.hpp"
#include "env/env_config.hpp"
#include "env/env_metrics.hpp"
#include "env/env_pool.hpp"
#include "env/float16.hpp"
#include "env/seed_chain.hpp"
#include "tests/env/trace_golden.hpp"
#include "tests/harness/test_harness.hpp"

#include <algorithm>
#include <bit>
#include <set>

namespace golden {

struct TraceReport {
    int recv_count = 0;
    int mismatch_count = 0;
    std::string first_mismatches;  // up to 5 recv mismatches
    std::vector<TraceRecv> recvs;  // what the run measured, with the golden's recv numbers
    std::vector<spc::EnvMetric> metrics;

    // One recv of the run: `measured` (measure_batch) against the golden's recv of the same position.
    void add(const TraceRecv &expected, TraceRecv measured) {
        measured.index = expected.index;
        recvs.push_back(measured);
        ++recv_count;
        const std::string mismatches = compare_recv(expected, measured);
        if (mismatches.empty()) return;
        if (++mismatch_count <= 5) first_mismatches += std::format("\n    recv {}:{}", expected.index, mismatches);
    }
};

inline void check_report(const golden::TraceCase &trace, const TraceReport &report, const char *path_name) {
    int expected_recvs = 0;
    for (const golden::TraceEvent &event : trace.events) expected_recvs += event.is_reset ? 0 : 1;
    CHECK_EQ(report.recv_count, expected_recvs);
    if (!CHECK_EQ(report.mismatch_count, 0)) {
        test::note(std::format("{} {}: {} of {} recvs differ{}", trace.name, path_name, report.mismatch_count,
                               report.recv_count, report.first_mismatches));
    }
    CHECK_EQ(report.metrics.size(), trace.metrics.size());
    for (size_t metric_idx = 0; metric_idx < std::min(report.metrics.size(), trace.metrics.size()); ++metric_idx) {
        CHECK_EQ(report.metrics[metric_idx].name, trace.metrics[metric_idx].first);
        if (!CHECK_EQ(std::bit_cast<uint64_t>(report.metrics[metric_idx].value),
                      std::bit_cast<uint64_t>(trace.metrics[metric_idx].second))) {
            test::note(std::format("{} {}: metric {} = {:a}, golden {:a}", trace.name, path_name,
                                   report.metrics[metric_idx].name, report.metrics[metric_idx].value,
                                   trace.metrics[metric_idx].second));
        }
    }
}

// ---- Single-threaded emulation of vector.py Multiprocessing on DriveWorkers ----

enum class Command { none, step, reset };

struct EmulatedPool {
    SimEnvConfig env_config{};
    spc::ObservationLayout layout{};
    int worker_count = 0;
    int workers_per_batch = 0;
    int agents_per_worker = 0;
    bool observations_float16 = false;
    std::vector<std::string> map_files;
    std::vector<float> observations;            // [workers * agents][row] float32, written by the simulator
    std::vector<uint16_t> observations_half;    // [workers * agents][row], the float16 transport copy
    std::vector<float> actions;                 // [workers * agents][2]
    std::vector<float> rewards;
    std::vector<uint8_t> terminals, truncations, masks;
    std::vector<spc::DriveWorker *> workers;
    std::vector<Command> pending;
    std::vector<std::optional<uint64_t>> pending_seed;
    int next_batch_start = 0;
    spc::EnvMetricSums metric_sums;
};

inline size_t worker_row(const EmulatedPool &pool, int worker) {
    return static_cast<size_t>(worker) * static_cast<size_t>(pool.agents_per_worker);
}

inline SimAgentBuffers worker_buffers(EmulatedPool &pool, int worker) {
    size_t row = worker_row(pool, worker);
    size_t row_floats = static_cast<size_t>(pool.layout.row_float_count);
    return SimAgentBuffers{pool.observations.data() + row * row_floats, pool.actions.data() + row * 2,
                           pool.rewards.data() + row, pool.terminals.data() + row, pool.truncations.data() + row,
                           pool.masks.data() + row};
}

// Runs the worker's pending command, as its process would have done by the time its result is received.
inline void run_pending(EmulatedPool &pool, int worker, std::vector<SimLogValues> *logs) {
    Command command = pool.pending[static_cast<size_t>(worker)];
    pool.pending[static_cast<size_t>(worker)] = Command::none;
    if (command == Command::none) return;
    spc::DriveWorker &drive_worker = *pool.workers[static_cast<size_t>(worker)];
    if (command == Command::reset) {
        spc::drive_worker_reset(drive_worker, pool.pending_seed[static_cast<size_t>(worker)]);
    } else {
        SimLogValues log;
        if (spc::drive_worker_step(drive_worker, &log) && logs != nullptr) logs->push_back(log);
    }
    if (pool.observations_float16) {
        size_t first = worker_row(pool, worker) * static_cast<size_t>(pool.layout.row_float_count);
        size_t count = static_cast<size_t>(pool.agents_per_worker) * static_cast<size_t>(pool.layout.row_float_count);
        spc::convert_float32_to_float16(pool.observations.data() + first, pool.observations_half.data() + first, count);
    }
}

inline TraceReport run_with_drive_workers(const golden::TraceCase &trace) {
    EmulatedPool pool;
    pool.env_config = trace.env_config;
    pool.layout = spc::observation_layout(pool.env_config);
    pool.worker_count = trace.worker_count;
    pool.workers_per_batch = trace.workers_per_batch;
    pool.agents_per_worker = pool.env_config.num_agents;
    pool.observations_float16 = trace.observations_float16;
    pool.map_files = spc::list_map_files(pool.env_config);
    size_t total_rows = static_cast<size_t>(pool.worker_count) * static_cast<size_t>(pool.agents_per_worker);
    size_t row_floats = static_cast<size_t>(pool.layout.row_float_count);
    pool.observations.assign(total_rows * row_floats, 0.0f);
    pool.observations_half.assign(total_rows * row_floats, 0);
    pool.actions.assign(total_rows * 2, 0.0f);
    pool.rewards.assign(total_rows, 0.0f);
    pool.terminals.assign(total_rows, 0);
    pool.truncations.assign(total_rows, 0);
    pool.masks.assign(total_rows, 1);  // vector.py _worker_process: buf["masks"][:] = True
    pool.pending.assign(static_cast<size_t>(pool.worker_count), Command::none);
    pool.pending_seed.assign(static_cast<size_t>(pool.worker_count), std::nullopt);

    if (pool.env_config.preload_map_cache) spc::preload_map_cache(pool.env_config, pool.map_files);
    std::vector<std::optional<uint64_t>> worker_seeds = spc::spawn_child_seeds(trace.seed, pool.worker_count);
    for (int worker = 0; worker < pool.worker_count; ++worker) {
        std::optional<spc::CacheDomainShare> share;
        if (trace.pin_workers) share = trace.worker_shares.at(static_cast<size_t>(worker));
        pool.workers.push_back(spc::drive_worker_create(pool.env_config, pool.map_files,
                                                        worker_seeds[static_cast<size_t>(worker)], share,
                                                        worker_buffers(pool, worker)));
    }

    TraceReport report;
    std::vector<float> batch_actions;
    for (const golden::TraceEvent &event : trace.events) {
        if (event.is_reset) {
            for (int worker = 0; worker < pool.worker_count; ++worker) run_pending(pool, worker, nullptr);
            std::vector<std::optional<uint64_t>> reset_seeds = spc::spawn_child_seeds(event.reset_seed, pool.worker_count);
            for (int worker = 0; worker < pool.worker_count; ++worker) {
                pool.pending[static_cast<size_t>(worker)] = Command::reset;
                pool.pending_seed[static_cast<size_t>(worker)] = reset_seeds[static_cast<size_t>(worker)];
            }
            pool.next_batch_start = 0;
            continue;
        }
        int batch_start = pool.next_batch_start;
        pool.next_batch_start = (batch_start + pool.workers_per_batch) % pool.worker_count;
        std::vector<SimLogValues> logs;
        for (int worker = batch_start; worker < batch_start + pool.workers_per_batch; ++worker) run_pending(pool, worker, &logs);
        for (const SimLogValues &log : logs) spc::env_metric_sums_accumulate(pool.metric_sums, log);

        int first_row = static_cast<int>(worker_row(pool, batch_start));
        int row_count = pool.workers_per_batch * pool.agents_per_worker;
        size_t value_count = static_cast<size_t>(row_count) * row_floats;
        golden::BatchView batch{
            .first_row = first_row,
            .row_count = row_count,
            .observations = pool.observations_float16
                ? static_cast<const void *>(pool.observations_half.data() + static_cast<size_t>(first_row) * row_floats)
                : static_cast<const void *>(pool.observations.data() + static_cast<size_t>(first_row) * row_floats),
            .observation_bytes = value_count * (pool.observations_float16 ? sizeof(uint16_t) : sizeof(float)),
            .rewards = pool.rewards.data() + first_row,
            .terminals = pool.terminals.data() + first_row,
            .truncations = pool.truncations.data() + first_row,
            .masks = pool.masks.data() + first_row,
        };
        report.add(event.recv, golden::measure_batch(batch, logs));

        batch_actions.resize(static_cast<size_t>(row_count) * 2);
        golden::fill_trace_actions(trace, event.recv.index, first_row, row_count, batch_actions.data());
        std::copy(batch_actions.begin(), batch_actions.end(), pool.actions.begin() + static_cast<std::ptrdiff_t>(first_row) * 2);
        for (int worker = batch_start; worker < batch_start + pool.workers_per_batch; ++worker) {
            pool.pending[static_cast<size_t>(worker)] = Command::step;
        }
    }
    report.metrics = spc::finalize_env_metrics(pool.metric_sums);
    for (spc::DriveWorker *worker : pool.workers) spc::drive_worker_destroy(worker);
    if (pool.env_config.preload_map_cache) spc::release_map_cache(pool.env_config, pool.map_files);
    return report;
}

// ---- The threaded pool ----

inline TraceReport run_with_env_pool(const golden::TraceCase &trace) {
    spc::EnvPoolConfig pool_config;
    pool_config.worker_count = trace.worker_count;
    pool_config.workers_per_batch = trace.workers_per_batch;
    pool_config.seed = trace.seed;
    pool_config.pin_workers = trace.pin_workers;
    pool_config.observations_float16 = trace.observations_float16;
    // The cache-domain shares depend on the CPU topology: derive them when this machine looks like the one that
    // recorded the trace (and check the plan), otherwise replay the recorded shares.
    const bool same_cpus = trace.pin_workers && spc::current_thread_affinity() == trace.affinity;
    if (trace.pin_workers && !same_cpus) {
        pool_config.cache_domain_shares_override = trace.worker_shares;
        test::note(trace.name + ": CPU affinity differs from the recording machine; replaying its cache-domain shares");
    }
    spc::EnvPool *pool = spc::env_pool_create(trace.env_config, pool_config);
    if (same_cpus) {
        CHECK_EQ(spc::env_pool_worker_cpus(pool), trace.worker_cpus);
        CHECK_EQ(spc::env_pool_driver_cpus(pool), trace.driver_cpus);
        const std::vector<spc::CacheDomainShare> &shares = spc::env_pool_worker_shares(pool);
        REQUIRE(shares.size() == trace.worker_shares.size());
        for (size_t worker = 0; worker < shares.size(); ++worker) {
            CHECK_EQ(shares[worker].start, trace.worker_shares[worker].start);
            CHECK_EQ(shares[worker].end, trace.worker_shares[worker].end);
            const std::vector<int> &affinity = spc::env_pool_worker_affinities(pool)[worker];
            CHECK_EQ(affinity, std::vector<int>{trace.worker_cpus[worker]});
        }
    }
    const spc::ObservationLayout layout = spc::env_pool_observation_layout(pool);
    TraceReport report;
    std::vector<float> actions;
    for (const golden::TraceEvent &event : trace.events) {
        if (event.is_reset) {
            spc::env_pool_async_reset(pool, event.reset_seed);
            continue;
        }
        spc::EnvBatch batch = spc::env_pool_recv(pool);
        size_t value_count = static_cast<size_t>(batch.agent_row_count) * static_cast<size_t>(layout.row_float_count);
        golden::BatchView view{
            .first_row = batch.first_agent_row,
            .row_count = batch.agent_row_count,
            .observations = trace.observations_float16 ? static_cast<const void *>(batch.observations_float16)
                                                       : static_cast<const void *>(batch.observations_float32),
            .observation_bytes = value_count * (trace.observations_float16 ? sizeof(uint16_t) : sizeof(float)),
            .rewards = batch.rewards,
            .terminals = batch.terminals,
            .truncations = batch.truncations,
            .masks = batch.masks,
        };
        std::vector<SimLogValues> logs(batch.logs, batch.logs + batch.log_count);
        report.add(event.recv, golden::measure_batch(view, logs));
        actions.resize(static_cast<size_t>(batch.agent_row_count) * 2);
        golden::fill_trace_actions(trace, event.recv.index, batch.first_agent_row, batch.agent_row_count, actions.data());
        spc::env_pool_send(pool, actions.data());
    }
    spc::EnvMetricSums sums;
    spc::env_pool_drain_metrics(pool, &sums);
    report.metrics = spc::finalize_env_metrics(sums);
    spc::env_pool_destroy(pool);
    return report;
}

// Golden update mode: writes the case's file anew, once per process. The outputs are what the single-threaded
// drive workers measure for the inputs the file holds; `writing_test` (the CTest name of the executable) goes into the
// file's comment line.
inline void update_trace_golden_once(const char *writing_test, const std::string &name) {
    static std::set<std::string> written_cases;
    if (!written_cases.insert(name).second) return;
    const std::string path = sim_golden_path("trace_" + name + ".txt");
    const TraceCase trace = load_trace_case(name);
    const TraceReport report = run_with_drive_workers(trace);
    const std::string provenance_line = std::format(
        "# simulator trace, case {}: the recv and metric lines are written by {} in its golden update mode "
        "(tools/regenerate_goldens.sh), the other lines are the case's inputs", name, writing_test);
    test::write_golden_file(path, trace_text_with_outputs(read_golden_file(path), provenance_line, report.recvs,
                                                          report.metrics));
}

// writing_test: the CTest name of the calling executable (it writes the golden in the update mode).
inline void check_trace_case(const char *writing_test, const std::string &name, bool through_env_pool) {
    use_repository_maps();
    if (test::updating_goldens()) update_trace_golden_once(writing_test, name);
    TraceCase trace = load_trace_case(name);
    if (through_env_pool) {
        check_report(trace, run_with_env_pool(trace), "env_pool");
    } else {
        check_report(trace, run_with_drive_workers(trace), "drive_workers");
    }
}

}  // namespace golden
