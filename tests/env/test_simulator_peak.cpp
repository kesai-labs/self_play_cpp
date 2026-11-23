// simulator_peak.cpp: the measurement counts the steps of free-running workers, calls its start gate once, leaves
// no trace in pools created afterwards, and passes a worker failure on instead of hanging.
#include "env/cpu_topology.hpp"
#include "env/simulator_peak.hpp"
#include "tests/env/crc32.hpp"
#include "tests/harness/test_harness.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <vector>

namespace {

std::string carla_dir() {
    return std::string(SPC_REFERENCE_ROOT) + "/opengigaflow/resources/carla";
}

SimEnvConfig small_config() {
    SimEnvConfig config{};
    std::snprintf(config.map_dir, sizeof config.map_dir, "%s", carla_dir().c_str());
    config.num_maps = 8;
    config.num_agents = 12;
    config.max_agents_per_env = 6;
    config.scenario_length = 30;
    config.init_step_min_horizon = 10;
    return config;
}

spc::EnvPoolConfig pool_config(int worker_count, int workers_per_batch) {
    spc::EnvPoolConfig config;
    config.worker_count = worker_count;
    config.workers_per_batch = workers_per_batch;
    config.seed = 42;
    config.observations_float16 = true;
    return config;
}

// Checksums of the observations and rewards of the first recvs of a fresh pool, with fixed actions.
std::vector<uint32_t> first_recvs_of_a_fresh_pool(const SimEnvConfig &env_config, const spc::EnvPoolConfig &config) {
    spc::EnvPool *pool = spc::env_pool_create(env_config, config);
    spc::env_pool_async_reset(pool, 7);
    const size_t row_floats = static_cast<size_t>(spc::env_pool_observation_layout(pool).row_float_count);
    std::vector<uint32_t> checksums;
    std::vector<float> actions;
    for (int recv = 0; recv < 24; ++recv) {
        spc::EnvBatch batch = spc::env_pool_recv(pool);
        const size_t rows = static_cast<size_t>(batch.agent_row_count);
        checksums.push_back(golden::crc32_zlib(batch.observations_float16, rows * row_floats * sizeof(uint16_t)));
        checksums.push_back(golden::crc32_zlib(batch.rewards, rows * sizeof(float)));
        actions.assign(rows * 2, 0.0f);
        for (size_t idx = 0; idx < actions.size(); ++idx) {
            actions[idx] = static_cast<float>(static_cast<int>((idx * 31 + static_cast<size_t>(recv) * 17) % 41) - 20) / 20.0f;
        }
        spc::env_pool_send(pool, actions.data());
    }
    spc::env_pool_destroy(pool);
    return checksums;
}

}  // namespace

TEST_CASE(the_peak_is_the_step_count_of_the_window_over_its_length) {
    const SimEnvConfig env_config = small_config();
    // workers_per_batch 3 is ignored: every worker is stepped on its own
    spc::SimulatorPeak peak = spc::measure_simulator_peak(env_config, pool_config(3, 3), 0.05, 0.3);
    CHECK(peak.worker_steps > 3);  // every worker stepped more than once: nobody waited for a batch
    CHECK(peak.measured_seconds >= 0.3);
    CHECK(peak.measured_seconds < 5.0);
    CHECK_EQ(peak.usable_cpu_count, static_cast<int>(spc::current_thread_affinity().size()));
    const double expected_rate =
        static_cast<double>(peak.worker_steps) * static_cast<double>(env_config.num_agents) / peak.measured_seconds;
    CHECK(std::abs(peak.agent_steps_per_second - expected_rate) <= 1e-9 * expected_rate);
    // three workers cannot use more than three hardware threads, and they did use some CPU time
    CHECK(peak.cpu_utilization > 0.0);
    CHECK(peak.cpu_utilization <= 4.0 / static_cast<double>(peak.usable_cpu_count));
}

TEST_CASE(the_start_gate_is_called_once) {
    int gate_calls = 0;
    spc::measure_simulator_peak(small_config(), pool_config(2, 1), 0.0, 0.05, [&] { ++gate_calls; });
    CHECK_EQ(gate_calls, 1);
}

// The trainer measures the peak before it creates its own pool: that pool must behave as if nothing had run.
TEST_CASE(a_pool_created_after_the_measurement_gives_the_same_streams_as_without_it) {
    const SimEnvConfig env_config = small_config();
    const spc::EnvPoolConfig config = pool_config(4, 2);
    const std::vector<uint32_t> before = first_recvs_of_a_fresh_pool(env_config, config);
    spc::measure_simulator_peak(env_config, config, 0.02, 0.1);
    CHECK_EQ(sim_map_cache_live_count(), 0);  // the temporary pool released its map cache preload
    const std::vector<uint32_t> after = first_recvs_of_a_fresh_pool(env_config, config);
    CHECK_ARRAY_EQ(after, before);
}

TEST_CASE(a_failing_worker_fails_the_measurement) {
    // a map directory whose only map is truncated: the workers cannot create their scenarios
    std::filesystem::path directory = std::filesystem::path(SPC_TEST_OUTPUT_DIR) / "bad_map_only";
    std::filesystem::remove_all(directory);
    std::filesystem::create_directories(directory);
    std::ifstream source(carla_dir() + "/opendrive__Town01.bin", std::ios::binary);
    std::vector<char> bytes((std::istreambuf_iterator<char>(source)), std::istreambuf_iterator<char>());
    REQUIRE(!bytes.empty());
    std::ofstream(directory / "b_bad.bin", std::ios::binary).write(bytes.data(), static_cast<std::streamsize>(bytes.size() / 3));
    SimEnvConfig env_config = small_config();
    std::snprintf(env_config.map_dir, sizeof env_config.map_dir, "%s", directory.c_str());
    env_config.num_maps = 1;
    env_config.preload_map_cache = false;
    std::string error;
    try {
        spc::measure_simulator_peak(env_config, pool_config(2, 1), 0.0, 0.05);
    } catch (const spc::EnvError &caught) {
        error = caught.what();
    }
    CHECK(error.find("env worker 0 failed") != std::string::npos);
    CHECK_EQ(sim_map_cache_live_count(), 0);
}
