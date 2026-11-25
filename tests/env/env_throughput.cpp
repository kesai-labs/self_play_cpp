// Simulator throughput on the YAML default env config (128 maps preloaded, 1024 agents per worker), not a test:
//
//   env_throughput single  <steps>                 one DriveWorker on the calling thread
//   env_throughput pool    <workers> <recv count>  EnvPool with workers / 2 workers per batch, float16 transport
//   env_throughput peak    <workers> <seconds>     the simulator's ceiling: no worker ever waits (simulator_peak.hpp)
//   [zero]                                          optional last argument: zero actions instead of random ones
//
// Prints agent steps per second (agents stepped / wall time, after a warm-up); `single` also prints what the
// float32 -> float16 pass of the transport costs per step and the mean number of valid slots per agent and
// observation block. `pool` and `peak` pin the workers when SPC_PIN_WORKERS is set (no reserved driver core), and
// `peak` lets them float in their cache domain when SPC_FLOAT_WORKERS is set as well and transports float32
// observations (no float16 pass) when SPC_FLOAT32_TRANSPORT is set. SPC_MAP_DIR replaces the config's map
// directory in every mode, SPC_NUM_MAPS=n takes the first n maps of it instead of 128 (with a directory of one map
// and n = 1: the cost of that map), and SPC_REFERENCE_OBSERVATIONS makes the workers of every mode compute observations
// with the reference's functions instead of sim/fast_observations.h. SPC_DEDICATED_MAPS=r/R makes the workers of
// `pool` and `peak` run with dedicated maps as rank r of R would (runtime.dedicated_maps). Needs SPC_RESOURCE_ROOT or
// runs with the reference maps via SPC_REFERENCE_ROOT.
// Memory: about 5 GB for the map cache plus 5 MB per worker.
#include "env/drive_worker.hpp"
#include "env/env_pool.hpp"
#include "env/float16.hpp"
#include "env/simulator_peak.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <print>
#include <random>
#include <string>

namespace {

using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

// The YAML default env config, with the map directory from SPC_MAP_DIR when that is set.
SimEnvConfig benchmark_config() {
    SimEnvConfig config{};
    if (const char *map_dir = std::getenv("SPC_MAP_DIR")) {
        std::snprintf(config.map_dir, sizeof config.map_dir, "%s", map_dir);
    }
    if (const char *num_maps = std::getenv("SPC_NUM_MAPS")) {
        config.num_maps = std::atoi(num_maps);
        config.allow_map_subset = true;
    }
    return config;
}

bool reference_observations() {
    return std::getenv("SPC_REFERENCE_OBSERVATIONS") != nullptr;
}

// SPC_DEDICATED_MAPS=r/R: dedicated maps as rank r of R (runtime.dedicated_maps)
void apply_dedicated_maps(spc::EnvPoolConfig &pool_config) {
    const char *text = std::getenv("SPC_DEDICATED_MAPS");
    if (text == nullptr) return;
    int shard_index = 0, shard_count = 0;
    if (std::sscanf(text, "%d/%d", &shard_index, &shard_count) != 2) {
        std::println(stderr, "SPC_DEDICATED_MAPS={} is not r/R", text);
        std::exit(2);
    }
    pool_config.dedicated_maps = true;
    pool_config.map_shard_index = shard_index;
    pool_config.map_shard_count = shard_count;
}

void fill_actions(std::vector<float> &actions, std::mt19937 &generator, bool zero) {
    std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
    for (float &action : actions) action = zero ? 0.0f : uniform(generator);
}

int run_single(int steps, bool zero_actions) {
    SimEnvConfig config = benchmark_config();
    std::vector<std::string> map_files = spc::list_map_files(config);
    spc::preload_map_cache(config, map_files);
    size_t rows = static_cast<size_t>(config.num_agents);
    std::vector<float> observations(rows * static_cast<size_t>(spc::observation_layout(config).row_float_count));
    std::vector<float> actions(rows * 2), rewards(rows);
    std::vector<unsigned char> terminals(rows), truncations(rows), masks(rows, 1);
    spc::DriveWorker *worker = spc::drive_worker_create(
        config, map_files, 42, std::nullopt,
        SimAgentBuffers{observations.data(), actions.data(), rewards.data(), terminals.data(), truncations.data(),
                        masks.data()},
        nullptr, reference_observations());
    spc::drive_worker_reset(*worker, 1);
    std::mt19937 generator(7);
    SimLogValues log;
    for (int step = 0; step < 20; ++step) {
        fill_actions(actions, generator, zero_actions);
        spc::drive_worker_step(*worker, &log);
    }
    // The last four values of an observation row are the valid slot counts: lanes, boundaries, partners, traffic
    // controls. Their means say how much of the slot encoders' input is padding.
    const spc::ObservationLayout layout = spc::observation_layout(config);
    const size_t row_floats = static_cast<size_t>(layout.row_float_count);
    double count_sums[4] = {0.0, 0.0, 0.0, 0.0};
    double stepping_seconds = 0.0, conversion_seconds = 0.0;
    // the pool's workers cast their observations to float16 after every step (the transport buffer)
    std::vector<uint16_t> observations_float16(observations.size());
    for (int step = 0; step < steps; ++step) {
        fill_actions(actions, generator, zero_actions);  // not timed
        Clock::time_point start = Clock::now();
        spc::drive_worker_step(*worker, &log);
        stepping_seconds += seconds_since(start);
        start = Clock::now();
        spc::convert_float32_to_float16(observations.data(), observations_float16.data(), observations.size());
        conversion_seconds += seconds_since(start);
        for (size_t row = 0; row < rows; ++row) {
            const float *counts = &observations[(row + 1) * row_floats - 4];
            for (int block = 0; block < 4; ++block) count_sums[block] += counts[block];
        }
    }
    std::println("single worker, {} agents, {} steps, {} actions: {:.0f} agent steps/s ({:.3f} ms per step)",
                 config.num_agents, steps, zero_actions ? "zero" : "random",
                 static_cast<double>(steps) * static_cast<double>(config.num_agents) / stepping_seconds,
                 1000.0 * stepping_seconds / steps);
    std::println("float32 -> float16 pass over the {} values of a step: {:.3f} ms, {:.1f} % on top of the step",
                 observations.size(), 1000.0 * conversion_seconds / steps, 100.0 * conversion_seconds / stepping_seconds);
    const double row_steps = static_cast<double>(steps) * static_cast<double>(rows);
    std::println("mean valid slots per agent: lanes {:.1f} of {}, boundaries {:.1f} of {}, partners {:.1f} of {}, "
                 "traffic controls {:.2f} of {}",
                 count_sums[0] / row_steps, layout.lane_slot_count, count_sums[1] / row_steps,
                 layout.boundary_slot_count, count_sums[2] / row_steps, layout.partner_slot_count,
                 count_sums[3] / row_steps, layout.traffic_control_slot_count);
    spc::drive_worker_destroy(worker);
    spc::release_map_cache(config, map_files);
    return 0;
}

int run_pool(int worker_count, int recv_count, bool zero_actions) {
    SimEnvConfig config = benchmark_config();
    spc::EnvPoolConfig pool_config;
    pool_config.worker_count = worker_count;
    pool_config.workers_per_batch = std::max(worker_count / 2, 1);
    pool_config.seed = 42;
    pool_config.observations_float16 = true;
    pool_config.pin_workers = std::getenv("SPC_PIN_WORKERS") != nullptr;
    pool_config.reserve_driver_core = false;
    pool_config.reference_observations = reference_observations();
    apply_dedicated_maps(pool_config);
    Clock::time_point create_start = Clock::now();
    spc::EnvPool *pool = spc::env_pool_create(config, pool_config);
    std::println("pool of {} workers created in {:.1f} s (pin_workers {})", worker_count, seconds_since(create_start),
                 pool_config.pin_workers);
    spc::env_pool_async_reset(pool, 1);
    std::vector<float> actions(static_cast<size_t>(spc::env_pool_batch_agent_count(pool)) * 2);
    std::mt19937 generator(7);
    auto exchange = [&] {
        spc::EnvBatch batch = spc::env_pool_recv(pool);
        fill_actions(actions, generator, zero_actions);
        spc::env_pool_send(pool, actions.data());
        return batch.agent_row_count;
    };
    for (int recv = 0; recv < 2 * (worker_count / pool_config.workers_per_batch) * 10; ++recv) exchange();
    Clock::time_point start = Clock::now();
    double agent_steps = 0.0;
    for (int recv = 0; recv < recv_count; ++recv) agent_steps += exchange();
    double seconds = seconds_since(start);
    std::println("pool, {} workers x {} agents, {} recvs, {} actions: {:.0f} agent steps/s",
                 worker_count, config.num_agents, recv_count, zero_actions ? "zero" : "random", agent_steps / seconds);
    spc::env_pool_destroy(pool);
    return 0;
}

int run_peak(int worker_count, double seconds) {
    SimEnvConfig config = benchmark_config();
    spc::EnvPoolConfig pool_config;
    pool_config.worker_count = worker_count;
    pool_config.seed = 42;
    pool_config.observations_float16 = std::getenv("SPC_FLOAT32_TRANSPORT") == nullptr;
    pool_config.pin_workers = std::getenv("SPC_PIN_WORKERS") != nullptr;
    pool_config.reserve_driver_core = false;
    pool_config.workers_float_in_cache_domain = std::getenv("SPC_FLOAT_WORKERS") != nullptr;
    pool_config.reference_observations = reference_observations();
    apply_dedicated_maps(pool_config);
    spc::SimulatorPeak peak = spc::measure_simulator_peak(config, pool_config, 0.2 * seconds, seconds);
    std::println("simulator peak, {} workers x {} agents on {} CPUs (pin_workers {}, float {}, float16 {}): {:.0f} agent "
                 "steps/s, {:.3f} ms per worker step, CPU utilisation {:.1f} %",
                 worker_count, config.num_agents, peak.usable_cpu_count, pool_config.pin_workers,
                 pool_config.workers_float_in_cache_domain, pool_config.observations_float16,
                 peak.agent_steps_per_second,
                 1000.0 * peak.measured_seconds * worker_count / static_cast<double>(peak.worker_steps),
                 100.0 * peak.cpu_utilization);
    return 0;
}

}  // namespace

int main(int argc, char **argv) {
    if (std::getenv("SPC_RESOURCE_ROOT") == nullptr) setenv("SPC_RESOURCE_ROOT", SPC_REFERENCE_ROOT, 1);
    bool zero_actions = argc > 1 && std::strcmp(argv[argc - 1], "zero") == 0;
    if (argc >= 3 && std::strcmp(argv[1], "single") == 0) return run_single(std::atoi(argv[2]), zero_actions);
    if (argc >= 4 && std::strcmp(argv[1], "pool") == 0) {
        return run_pool(std::atoi(argv[2]), std::atoi(argv[3]), zero_actions);
    }
    if (argc >= 4 && std::strcmp(argv[1], "peak") == 0) return run_peak(std::atoi(argv[2]), std::atof(argv[3]));
    std::println(stderr, "usage: {} single <steps> [zero] | pool <workers> <recv count> [zero] | peak <workers> <seconds>",
                 argv[0]);
    return 2;
}
