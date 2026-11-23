#include "env/simulator_peak.hpp"

#include "base/check.hpp"
#include "env/cpu_topology.hpp"

#include <algorithm>
#include <chrono>
#include <ctime>
#include <random>
#include <sys/prctl.h>
#include <thread>
#include <vector>

namespace spc {

namespace {

using Clock = std::chrono::steady_clock;

// CPU time of the whole process (all threads), in seconds.
double process_cpu_seconds() {
    timespec time{};
    SPC_CHECK(clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &time) == 0, "clock_gettime(CLOCK_PROCESS_CPUTIME_ID) failed");
    return (double) time.tv_sec + 1e-9 * (double) time.tv_nsec;
}

// Random action arrays for one worker, [ACTION_SET_COUNT][agents][2]. Worker w sends set (its step + w) %
// ACTION_SET_COUNT, so that neither the agents of a worker nor the workers repeat each other.
constexpr int ACTION_SET_COUNT = 61;

// The driver thread sleeps this long when no worker has finished. A finished worker waits at most this long (plus
// the timer slack set below) for its next actions: well under 1 % of a step of the production config.
constexpr std::chrono::microseconds POLL_SLEEP{20};

}  // namespace

SimulatorPeak measure_simulator_peak(const SimEnvConfig &env_config, EnvPoolConfig pool_config, double warmup_seconds,
                                     double measure_seconds, const std::function<void()> &start_gate) {
    SPC_CHECK(warmup_seconds >= 0.0 && measure_seconds > 0.0, "warm-up {} s, window {} s", warmup_seconds, measure_seconds);
    pool_config.workers_per_batch = 1;
    EnvPool *pool = env_pool_create(env_config, pool_config);
    // The sleep below must not be stretched by the default timer slack of 50 us; restored before returning.
    const int previous_timer_slack = prctl(PR_GET_TIMERSLACK, 0, 0, 0, 0);
    prctl(PR_SET_TIMERSLACK, 1000UL, 0, 0, 0);  // nanoseconds
    SimulatorPeak peak;
    try {
        env_pool_async_reset(pool, pool_config.seed);
        const int worker_count = env_pool_batch_count(pool);
        const size_t values_per_set = (size_t) env_pool_batch_agent_count(pool) * 2;
        std::vector<float> action_sets((size_t) ACTION_SET_COUNT * values_per_set);
        std::mt19937 generator(20261121);
        std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
        for (float &action : action_sets) action = uniform(generator);
        std::vector<int64_t> steps_sent((size_t) worker_count, 0);
        if (start_gate) start_gate();

        // Gives every finished worker its next actions; returns how many workers that were.
        auto serve_finished_workers = [&]() {
            int64_t served = 0;
            for (int worker = 0; worker < worker_count; ++worker) {
                if (!env_pool_batch_ready(pool, worker)) continue;
                env_pool_recv_batch(pool, worker);
                const size_t set = (size_t) ((steps_sent[(size_t) worker] + worker) % ACTION_SET_COUNT);
                env_pool_send_batch(pool, worker, &action_sets[set * values_per_set]);
                ++steps_sent[(size_t) worker];
                ++served;
            }
            return served;
        };
        auto run_for = [&](double seconds) {
            const Clock::time_point deadline =
                Clock::now() + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(seconds));
            int64_t served = 0;
            while (Clock::now() < deadline) {
                const int64_t served_now = serve_finished_workers();
                served += served_now;
                if (served_now == 0) std::this_thread::sleep_for(POLL_SLEEP);
            }
            return served;
        };

        run_for(warmup_seconds);
        const double cpu_start = process_cpu_seconds();
        const Clock::time_point window_start = Clock::now();
        // every worker received in the window finished a command in it (the first of them possibly began before)
        peak.worker_steps = run_for(measure_seconds);
        peak.measured_seconds = std::chrono::duration<double>(Clock::now() - window_start).count();
        const double cpu_seconds = process_cpu_seconds() - cpu_start;
        peak.usable_cpu_count = (int) current_thread_affinity().size();
        peak.agent_steps_per_second =
            (double) peak.worker_steps * (double) env_config.num_agents / peak.measured_seconds;
        peak.cpu_utilization = cpu_seconds / (peak.measured_seconds * (double) peak.usable_cpu_count);
    } catch (...) {
        prctl(PR_SET_TIMERSLACK, (unsigned long) std::max(previous_timer_slack, 0), 0, 0, 0);
        env_pool_destroy(pool);
        throw;
    }
    prctl(PR_SET_TIMERSLACK, (unsigned long) std::max(previous_timer_slack, 0), 0, 0, 0);
    env_pool_destroy(pool);
    return peak;
}

}  // namespace spc
