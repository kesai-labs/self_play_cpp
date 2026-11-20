// Simulator throughput on the YAML default env config (128 maps preloaded, 1024 agents per worker), not a test:
//
//   env_throughput single  <steps>                 one DriveWorker on the calling thread
//   env_throughput pool    <workers> <recv count>  EnvPool with workers / 2 workers per batch, float16 transport
//   [zero]                                          optional last argument: zero actions instead of random ones
//
// Prints agent steps per second (agents stepped / wall time, after a warm-up). Needs SPC_RESOURCE_ROOT or runs with
// the reference maps via SPC_REFERENCE_ROOT. Memory: about 5 GB for the map cache plus 5 MB per worker.
#include "env/drive_worker.hpp"
#include "env/env_pool.hpp"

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

void fill_actions(std::vector<float> &actions, std::mt19937 &generator, bool zero) {
    std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
    for (float &action : actions) action = zero ? 0.0f : uniform(generator);
}

int run_single(int steps, bool zero_actions) {
    SimEnvConfig config{};
    std::vector<std::string> map_files = spc::list_map_files(config);
    spc::preload_map_cache(config, map_files);
    size_t rows = static_cast<size_t>(config.num_agents);
    std::vector<float> observations(rows * static_cast<size_t>(spc::observation_layout(config).row_float_count));
    std::vector<float> actions(rows * 2), rewards(rows);
    std::vector<unsigned char> terminals(rows), truncations(rows), masks(rows, 1);
    spc::DriveWorker *worker = spc::drive_worker_create(
        config, map_files, 42, std::nullopt,
        SimAgentBuffers{observations.data(), actions.data(), rewards.data(), terminals.data(), truncations.data(),
                        masks.data()});
    spc::drive_worker_reset(*worker, 1);
    std::mt19937 generator(7);
    SimLogValues log;
    for (int step = 0; step < 20; ++step) {
        fill_actions(actions, generator, zero_actions);
        spc::drive_worker_step(*worker, &log);
    }
    double stepping_seconds = 0.0;
    for (int step = 0; step < steps; ++step) {
        fill_actions(actions, generator, zero_actions);  // not timed
        Clock::time_point start = Clock::now();
        spc::drive_worker_step(*worker, &log);
        stepping_seconds += seconds_since(start);
    }
    std::println("single worker, {} agents, {} steps, {} actions: {:.0f} agent steps/s ({:.3f} ms per step)",
                 config.num_agents, steps, zero_actions ? "zero" : "random",
                 static_cast<double>(steps) * static_cast<double>(config.num_agents) / stepping_seconds,
                 1000.0 * stepping_seconds / steps);
    spc::drive_worker_destroy(worker);
    spc::release_map_cache(config, map_files);
    return 0;
}

int run_pool(int worker_count, int recv_count, bool zero_actions) {
    SimEnvConfig config{};
    spc::EnvPoolConfig pool_config;
    pool_config.worker_count = worker_count;
    pool_config.workers_per_batch = std::max(worker_count / 2, 1);
    pool_config.seed = 42;
    pool_config.observations_float16 = true;
    pool_config.pin_workers = std::getenv("SPC_PIN_WORKERS") != nullptr;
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

}  // namespace

int main(int argc, char **argv) {
    if (std::getenv("SPC_RESOURCE_ROOT") == nullptr) setenv("SPC_RESOURCE_ROOT", SPC_REFERENCE_ROOT, 1);
    bool zero_actions = argc > 1 && std::strcmp(argv[argc - 1], "zero") == 0;
    if (argc >= 3 && std::strcmp(argv[1], "single") == 0) return run_single(std::atoi(argv[2]), zero_actions);
    if (argc >= 4 && std::strcmp(argv[1], "pool") == 0) {
        return run_pool(std::atoi(argv[2]), std::atoi(argv[3]), zero_actions);
    }
    std::println(stderr, "usage: {} single <steps> [zero] | pool <workers> <recv count> [zero]", argv[0]);
    return 2;
}
