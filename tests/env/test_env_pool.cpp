// env_pool.cpp: the batch protocol and its fixed order, reset draining (test_vector_driver.py), independence from
// thread timing, receiving one batch ahead, the float16 transport (test_float16_transport_delivers_the_rounded_env_observations), pinning
// (test_pinned_workers_run_on_their_planned_cpu), the observation buffer, and fail-fast on failing workers.
#include "env/cpu_topology.hpp"
#include "env/env_pool.hpp"
#include "env/float16.hpp"
#include "tests/env/crc32.hpp"
#include "tests/harness/test_harness.hpp"

#include <algorithm>
#include <filesystem>
#include <format>
#include <fstream>
#include <set>
#include <span>
#include <stdfloat>
#include <thread>
#include <unistd.h>

namespace {

std::string carla_dir() {
    return std::string(SPC_REPO_ROOT) + "/maps/carla";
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

spc::EnvPoolConfig pool_config(int worker_count, int workers_per_batch, bool float16) {
    spc::EnvPoolConfig config;
    config.worker_count = worker_count;
    config.workers_per_batch = workers_per_batch;
    config.seed = 42;
    config.observations_float16 = float16;
    return config;
}

// Deterministic actions in [-1, 1] for one batch.
void fill_actions(std::vector<float> &actions, int step, int row_count) {
    actions.resize(static_cast<size_t>(row_count) * 2);
    for (size_t idx = 0; idx < actions.size(); ++idx) {
        actions[idx] = static_cast<float>(static_cast<int>((idx * 31 + static_cast<size_t>(step) * 17) % 41) - 20) / 20.0f;
    }
}

// Everything one recv shows, as a checksum per stream (observations in the transport dtype).
struct RecvDigest {
    int first_row;
    uint32_t observations, rewards, terminals, truncations, masks;
    int log_count;
    bool operator==(const RecvDigest &) const = default;
};

RecvDigest digest(const spc::EnvBatch &batch, const spc::ObservationLayout &layout) {
    size_t rows = static_cast<size_t>(batch.agent_row_count);
    size_t values = rows * static_cast<size_t>(layout.row_float_count);
    uint32_t observations = batch.observations_float16
        ? golden::crc32_zlib(batch.observations_float16, values * sizeof(uint16_t))
        : golden::crc32_zlib(batch.observations_float32, values * sizeof(float));
    return RecvDigest{batch.first_agent_row, observations, golden::crc32_zlib(batch.rewards, rows * sizeof(float)),
                      golden::crc32_zlib(batch.terminals, rows), golden::crc32_zlib(batch.truncations, rows),
                      golden::crc32_zlib(batch.masks, rows), batch.log_count};
}

std::vector<RecvDigest> run_steps(spc::EnvPool *pool, int recv_count) {
    std::vector<RecvDigest> digests;
    std::vector<float> actions;
    spc::ObservationLayout layout = spc::env_pool_observation_layout(pool);
    for (int step = 0; step < recv_count; ++step) {
        spc::EnvBatch batch = spc::env_pool_recv(pool);
        digests.push_back(digest(batch, layout));
        fill_actions(actions, step, batch.agent_row_count);
        spc::env_pool_send(pool, actions.data());
    }
    return digests;
}

std::string create_error(const SimEnvConfig &env_config, const spc::EnvPoolConfig &config) {
    try {
        spc::env_pool_destroy(spc::env_pool_create(env_config, config));
    } catch (const spc::EnvError &error) {
        return error.what();
    }
    return {};
}

std::filesystem::path write_map_dir(const char *name, bool with_good_map, bool with_bad_map) {
    std::filesystem::path directory = std::filesystem::path(SPC_TEST_OUTPUT_DIR) / name;
    std::filesystem::remove_all(directory);
    std::filesystem::create_directories(directory);
    std::ifstream source(carla_dir() + "/opendrive__Town01.bin", std::ios::binary);
    std::vector<char> bytes((std::istreambuf_iterator<char>(source)), std::istreambuf_iterator<char>());
    if (with_good_map) std::ofstream(directory / "a_good.bin", std::ios::binary).write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    if (with_bad_map) std::ofstream(directory / "b_bad.bin", std::ios::binary).write(bytes.data(), static_cast<std::streamsize>(bytes.size() / 3));
    return directory;
}

}  // namespace

TEST_CASE(recv_returns_the_batches_in_fixed_order) {
    SimEnvConfig env_config = small_config();
    spc::EnvPool *pool = spc::env_pool_create(env_config, pool_config(6, 2, false));
    CHECK_EQ(spc::env_pool_agent_count(pool), 72);
    CHECK_EQ(spc::env_pool_batch_agent_count(pool), 24);
    spc::env_pool_async_reset(pool, 1);
    std::vector<float> actions(48, 0.0f);
    for (int step = 0; step < 7; ++step) {
        spc::EnvBatch batch = spc::env_pool_recv(pool);
        CHECK_EQ(batch.first_agent_row, 24 * (step % 3));
        CHECK_EQ(batch.agent_row_count, 24);
        CHECK(batch.observations_float32 != nullptr && batch.observations_float16 == nullptr);
        spc::env_pool_send(pool, actions.data());
    }
    spc::env_pool_destroy(pool);
}

// test_reset_drains_pending_workers_and_steps_again: a reset right after recv finds half the workers idle and half
// mid-step; both reset, and the next recv returns batch 0 again.
TEST_CASE(reset_drains_pending_workers_and_steps_again) {
    SimEnvConfig env_config = small_config();
    spc::EnvPool *pool = spc::env_pool_create(env_config, pool_config(4, 2, false));
    spc::env_pool_async_reset(pool, 1);
    CHECK_EQ(spc::env_pool_recv(pool).first_agent_row, 0);
    std::vector<float> actions(48, 0.0f);
    spc::env_pool_send(pool, actions.data());
    CHECK_EQ(spc::env_pool_recv(pool).first_agent_row, 24);
    spc::env_pool_async_reset(pool, 2);
    for (int step = 0; step < 4; ++step) {
        spc::EnvBatch batch = spc::env_pool_recv(pool);
        CHECK_EQ(batch.first_agent_row, 24 * (step % 2));
        spc::env_pool_send(pool, actions.data());
    }
    spc::env_pool_async_reset(pool, std::nullopt);  // reset while a batch is in flight, without reseeding
    CHECK_EQ(spc::env_pool_recv(pool).first_agent_row, 0);
    spc::env_pool_destroy(pool);  // with a command in flight
}

// Results depend only on each worker's command sequence, never on thread timing or how many workers share a CPU.
TEST_CASE(streams_do_not_depend_on_thread_timing) {
    SimEnvConfig env_config = small_config();
    std::vector<RecvDigest> first, second;
    for (std::vector<RecvDigest> *digests : {&first, &second}) {
        spc::EnvPool *pool = spc::env_pool_create(env_config, pool_config(4, 2, true));
        spc::env_pool_async_reset(pool, 9);
        *digests = run_steps(pool, 80);
        spc::env_pool_async_reset(pool, 10);
        std::vector<RecvDigest> after_reset = run_steps(pool, 40);
        digests->insert(digests->end(), after_reset.begin(), after_reset.end());
        spc::env_pool_destroy(pool);
    }
    CHECK(first == second);
    int logs = 0;
    for (const RecvDigest &recv : first) logs += recv.log_count;
    CHECK(logs > 0);  // episodes finished and were logged
}

// Not in the reference: a second batch may be received while the first still waits for its actions (the trainer
// copies the second batch's observations to the GPU while the GPU computes the first batch's actions). Each worker
// still sees the same commands, so every recv shows the same data as with strict recv/send alternation.
TEST_CASE(receiving_one_batch_ahead_gives_the_same_streams) {
    SimEnvConfig env_config = small_config();
    const int recv_count = 90;
    spc::EnvPool *reference_pool = spc::env_pool_create(env_config, pool_config(6, 2, true));
    spc::env_pool_async_reset(reference_pool, 9);
    std::vector<RecvDigest> expected = run_steps(reference_pool, recv_count);
    spc::env_pool_destroy(reference_pool);

    spc::EnvPool *pool = spc::env_pool_create(env_config, pool_config(6, 2, true));
    spc::ObservationLayout layout = spc::env_pool_observation_layout(pool);
    CHECK(!spc::env_pool_next_batch_ready(pool));  // no reset yet
    spc::env_pool_async_reset(pool, 9);
    std::vector<RecvDigest> digests;
    std::vector<float> actions;
    int ahead_count = 0;
    spc::EnvBatch batch = spc::env_pool_recv(pool);
    for (int step = 0; step < recv_count; ++step) {
        digests.push_back(digest(batch, layout));  // before the look-ahead: the views of `batch` stay valid
        // every third step waits until the next batch is ready and takes it early; the others take it late
        bool take_ahead = step % 3 != 2 && step + 1 < recv_count;
        spc::EnvBatch next{};
        if (take_ahead) {
            while (!spc::env_pool_next_batch_ready(pool)) usleep(50);
            next = spc::env_pool_recv(pool);
            ++ahead_count;
            CHECK(!spc::env_pool_next_batch_ready(pool));  // two batches are held
            CHECK(digest(batch, layout) == digests.back());  // the first batch's rows were not touched
        }
        fill_actions(actions, step, batch.agent_row_count);
        spc::env_pool_send(pool, actions.data());
        if (step + 1 < recv_count) batch = take_ahead ? next : spc::env_pool_recv(pool);
    }
    CHECK(digests == expected);
    CHECK(ahead_count > 0);
    spc::env_pool_destroy(pool);
}

TEST_CASE(a_pool_with_one_batch_never_reports_the_next_batch_ready_while_it_is_held) {
    SimEnvConfig env_config = small_config();
    spc::EnvPool *pool = spc::env_pool_create(env_config, pool_config(2, 2, false));
    spc::env_pool_async_reset(pool, 3);
    std::vector<float> actions(48, 0.0f);
    for (int step = 0; step < 3; ++step) {
        spc::EnvBatch batch = spc::env_pool_recv(pool);
        CHECK_EQ(batch.first_agent_row, 0);
        usleep(2000);  // the workers are idle now
        CHECK(!spc::env_pool_next_batch_ready(pool));  // the next batch is the one that waits for its actions
        spc::env_pool_send(pool, actions.data());
    }
    spc::env_pool_destroy(pool);
}

// Not in the reference: every batch served on its own by its own thread, at its own pace (the trainer's collector
// threads). Each worker still sees the same commands, so every batch shows the same data as in the round-robin
// run, step for step.
TEST_CASE(independent_batches_served_by_their_own_threads_give_the_same_streams) {
    SimEnvConfig env_config = small_config();
    const int batch_count = 3, steps_per_batch = 30;
    spc::EnvPool *reference_pool = spc::env_pool_create(env_config, pool_config(6, 2, true));
    spc::env_pool_async_reset(reference_pool, 9);
    std::vector<RecvDigest> expected = run_steps(reference_pool, batch_count * steps_per_batch);
    spc::env_pool_destroy(reference_pool);

    spc::EnvPool *pool = spc::env_pool_create(env_config, pool_config(6, 2, true));
    CHECK_EQ(spc::env_pool_batch_count(pool), batch_count);
    CHECK(!spc::env_pool_batch_ready(pool, 0));  // no reset yet
    spc::env_pool_async_reset(pool, 9);
    spc::ObservationLayout layout = spc::env_pool_observation_layout(pool);
    std::vector<std::vector<RecvDigest>> digests(batch_count);
    std::vector<int> ready_violations(batch_count, 0);
    std::vector<std::thread> threads;
    for (int batch_index = 0; batch_index < batch_count; ++batch_index) {
        threads.emplace_back([&, batch_index] {
            std::vector<float> actions;
            for (int step = 0; step < steps_per_batch; ++step) {
                spc::EnvBatch batch = spc::env_pool_recv_batch(pool, batch_index);
                if (spc::env_pool_batch_ready(pool, batch_index)) ++ready_violations[static_cast<size_t>(batch_index)];
                digests[static_cast<size_t>(batch_index)].push_back(digest(batch, layout));
                if (batch_index == 1) usleep(300);  // one batch is slower than the others
                // the actions the round-robin run sent at this batch's step
                fill_actions(actions, step * batch_count + batch_index, batch.agent_row_count);
                spc::env_pool_send_batch(pool, batch_index, actions.data());
            }
        });
    }
    for (std::thread &thread : threads) thread.join();
    int logs = 0;
    for (int batch_index = 0; batch_index < batch_count; ++batch_index) {
        CHECK_EQ(ready_violations[static_cast<size_t>(batch_index)], 0);  // a received batch is not ready again
        REQUIRE(digests[static_cast<size_t>(batch_index)].size() == static_cast<size_t>(steps_per_batch));
        for (int step = 0; step < steps_per_batch; ++step) {
            const RecvDigest &actual = digests[static_cast<size_t>(batch_index)][static_cast<size_t>(step)];
            CHECK(actual == expected[static_cast<size_t>(step * batch_count + batch_index)]);
            logs += actual.log_count;
        }
    }
    CHECK(logs > 0);
    // the logs arrive in the drained metrics, whichever interface received them
    spc::EnvMetricSums sums;
    spc::env_pool_drain_metrics(pool, &sums);
    CHECK_EQ(sums.weight_sum[0] > 0.0, true);
    spc::EnvMetricSums empty;
    spc::env_pool_drain_metrics(pool, &empty);
    CHECK_EQ(empty.weight_sum[0], 0.0);

    // after a rollout through one interface the other can take over: every batch has a command in flight
    spc::EnvBatch next = spc::env_pool_recv(pool);
    CHECK_EQ(next.first_agent_row, 0);
    std::vector<float> actions;
    fill_actions(actions, 0, next.agent_row_count);
    spc::env_pool_send(pool, actions.data());
    spc::env_pool_destroy(pool);
}

TEST_CASE(float16_transport_delivers_the_rounded_float32_observations) {
    SimEnvConfig env_config = small_config();
    spc::EnvPool *exact = spc::env_pool_create(env_config, pool_config(2, 1, false));
    spc::EnvPool *rounded = spc::env_pool_create(env_config, pool_config(2, 1, true));
    spc::env_pool_async_reset(exact, 3);
    spc::env_pool_async_reset(rounded, 3);
    size_t values = static_cast<size_t>(spc::env_pool_batch_agent_count(exact))
        * static_cast<size_t>(spc::env_pool_observation_layout(exact).row_float_count);
    std::vector<uint16_t> converted(values);
    std::vector<float> actions;
    int differing_from_float32 = 0;
    for (int step = 0; step < 30; ++step) {
        spc::EnvBatch exact_batch = spc::env_pool_recv(exact);
        spc::EnvBatch rounded_batch = spc::env_pool_recv(rounded);
        REQUIRE(rounded_batch.observations_float16 != nullptr && rounded_batch.observations_float32 == nullptr);
        spc::convert_float32_to_float16(exact_batch.observations_float32, converted.data(), values);
        CHECK(std::equal(converted.begin(), converted.end(), rounded_batch.observations_float16));
        for (size_t idx = 0; idx < values; ++idx) {
            float value = exact_batch.observations_float32[idx];
            differing_from_float32 += static_cast<float>(static_cast<std::float16_t>(value)) != value ? 1 : 0;
        }
        CHECK(std::equal(exact_batch.rewards, exact_batch.rewards + exact_batch.agent_row_count, rounded_batch.rewards));
        fill_actions(actions, step, exact_batch.agent_row_count);
        spc::env_pool_send(exact, actions.data());
        spc::env_pool_send(rounded, actions.data());
    }
    CHECK(differing_from_float32 > 0);  // the transport really rounds
    spc::env_pool_destroy(exact);
    spc::env_pool_destroy(rounded);
}

TEST_CASE(observation_buffer_covers_every_agent_and_is_page_aligned) {
    SimEnvConfig env_config = small_config();
    for (bool float16 : {false, true}) {
        spc::EnvPool *pool = spc::env_pool_create(env_config, pool_config(4, 2, float16));
        spc::EnvPoolObservationBuffer buffer = spc::env_pool_observation_buffer(pool);
        size_t page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
        CHECK_EQ(reinterpret_cast<uintptr_t>(buffer.data) % page, uintptr_t{0});
        CHECK_EQ(buffer.byte_count % page, size_t{0});
        CHECK(buffer.byte_count >= static_cast<size_t>(spc::env_pool_agent_count(pool)) * 824 * (float16 ? 2 : 4));
        spc::env_pool_async_reset(pool, 1);
        spc::EnvBatch batch = spc::env_pool_recv(pool);
        const void *first_rows = float16 ? static_cast<const void *>(batch.observations_float16)
                                         : static_cast<const void *>(batch.observations_float32);
        CHECK(first_rows == buffer.data);
        spc::env_pool_destroy(pool);
    }
}

// test_pinned_workers_run_on_their_planned_cpu
TEST_CASE(pinned_workers_run_on_their_planned_cpu) {
    SimEnvConfig env_config = small_config();
    spc::EnvPoolConfig config = pool_config(2, 2, false);
    config.pin_workers = true;
    std::vector<int> process_cpus = spc::current_thread_affinity();
    spc::EnvPool *pool = spc::env_pool_create(env_config, config);
    const std::vector<int> &worker_cpus = spc::env_pool_worker_cpus(pool);
    REQUIRE(worker_cpus.size() == size_t{2});
    for (size_t worker = 0; worker < 2; ++worker) {
        CHECK(std::find(process_cpus.begin(), process_cpus.end(), worker_cpus[worker]) != process_cpus.end());
        CHECK_EQ(spc::env_pool_worker_affinities(pool)[worker], std::vector<int>{worker_cpus[worker]});
    }
    const std::vector<spc::CacheDomainShare> &shares = spc::env_pool_worker_shares(pool);
    REQUIRE(shares.size() == size_t{2});
    double lowest = std::min(shares[0].start, shares[1].start), highest = std::max(shares[0].end, shares[1].end);
    CHECK_EQ(lowest, 0.0);
    CHECK_EQ(highest, 1.0);
    const std::vector<int> &driver_cpus = spc::env_pool_driver_cpus(pool);
    spc::env_pool_bind_driver_thread(pool);
    CHECK_EQ(spc::current_thread_affinity(), driver_cpus.empty() ? process_cpus : driver_cpus);
    for (int cpu : worker_cpus) CHECK(std::find(driver_cpus.begin(), driver_cpus.end(), cpu) == driver_cpus.end());
    spc::env_pool_release_driver_thread(pool);
    CHECK_EQ(spc::current_thread_affinity(), process_cpus);
    spc::env_pool_destroy(pool);
}

TEST_CASE(dedicated_maps_give_every_worker_one_map_of_its_ranks_slice) {
    // rank 0 of 2 with the 8 maps: 4 maps for 4 workers, one each, and the workers step on them
    SimEnvConfig env_config = small_config();
    spc::EnvPoolConfig config = pool_config(4, 2, false);
    config.dedicated_maps = true;
    config.map_shard_index = 0;
    config.map_shard_count = 2;
    spc::EnvPool *pool = spc::env_pool_create(env_config, config);
    const std::vector<spc::CacheDomainShare> &shares = spc::env_pool_worker_shares(pool);
    REQUIRE(shares.size() == size_t{4});
    const std::vector<std::string> maps = spc::list_map_files(env_config);
    std::set<std::string> chosen;
    for (const spc::CacheDomainShare &share : shares) {
        std::vector<std::string> selected =
            spc::cache_domain_map_files(std::span(maps).first(static_cast<size_t>(env_config.num_maps)), share);
        CHECK_EQ(selected.size(), size_t{1});
        if (!selected.empty()) chosen.insert(selected.front());
    }
    CHECK_EQ(chosen.size(), size_t{4});
    spc::env_pool_async_reset(pool, 7);
    std::vector<float> actions(static_cast<size_t>(2 * 2 * env_config.num_agents), 0.0f);
    for (int recv = 0; recv < 4; ++recv) {
        spc::EnvBatch batch = spc::env_pool_recv(pool);
        CHECK_EQ(batch.agent_row_count, 2 * env_config.num_agents);
        spc::env_pool_send(pool, actions.data());
    }
    spc::env_pool_destroy(pool);
}

TEST_CASE(dedicated_maps_give_fewer_workers_than_maps_a_block_each) {
    // one rank, 2 workers, the 8 maps (the trainer tests' setting): 4 maps each, every map one worker
    SimEnvConfig env_config = small_config();
    spc::EnvPoolConfig config = pool_config(2, 2, false);
    config.dedicated_maps = true;
    spc::EnvPool *pool = spc::env_pool_create(env_config, config);
    const std::vector<spc::CacheDomainShare> &shares = spc::env_pool_worker_shares(pool);
    REQUIRE(shares.size() == size_t{2});
    const std::vector<std::string> maps = spc::list_map_files(env_config);
    std::set<std::string> chosen;
    for (const spc::CacheDomainShare &share : shares) {
        std::vector<std::string> selected =
            spc::cache_domain_map_files(std::span(maps).first(static_cast<size_t>(env_config.num_maps)), share);
        CHECK_EQ(selected.size(), size_t{4});
        chosen.insert(selected.begin(), selected.end());
    }
    CHECK_EQ(chosen.size(), size_t{8});
    spc::env_pool_async_reset(pool, 7);
    std::vector<float> actions(static_cast<size_t>(2 * 2 * env_config.num_agents), 0.0f);
    for (int recv = 0; recv < 4; ++recv) {
        spc::EnvBatch batch = spc::env_pool_recv(pool);
        CHECK_EQ(batch.agent_row_count, 2 * env_config.num_agents);
        spc::env_pool_send(pool, actions.data());
    }
    spc::env_pool_destroy(pool);
}

// EnvPoolConfig::even_worker_spread reaches the plan: on one core of one cache domain and two cores of another (any
// three cores on a machine with a single domain), 2 whole passes over the hardware threads and 2 workers more.
TEST_CASE(the_even_worker_spread_is_the_plan_of_a_pool_that_asks_for_it) {
    const std::vector<int> process_cpus = spc::current_thread_affinity();
    const std::vector<spc::CpuCore> all_cores = spc::read_cpu_cores(process_cpus);
    if (all_cores.size() < 3) {
        test::note("fewer than three cores: not checked");
        return;
    }
    std::vector<spc::CpuCore> cores = {all_cores[0]};
    for (const spc::CpuCore &core : all_cores) {
        if (cores.size() < 3 && core.cache_domain != all_cores[0].cache_domain) cores.push_back(core);
    }
    for (size_t core = 1; core < all_cores.size() && cores.size() < 3; ++core) cores.push_back(all_cores[core]);
    std::vector<int> cpus;
    for (const spc::CpuCore &core : cores) cpus.insert(cpus.end(), core.cpus.begin(), core.cpus.end());
    const int worker_count = 2 * static_cast<int>(cpus.size()) + 2;

    spc::set_current_thread_affinity(cpus);
    cores = spc::read_cpu_cores(spc::current_thread_affinity());  // in CPU order, as the pool reads them
    std::vector<std::vector<int>> pool_plans;
    std::vector<std::string> pool_texts;
    for (bool even : {false, true}) {
        spc::EnvPoolConfig config = pool_config(worker_count, worker_count / 2, false);
        config.pin_workers = true;
        config.reserve_driver_core = false;
        config.even_worker_spread = even;
        spc::EnvPool *pool = spc::env_pool_create(small_config(), config);
        pool_plans.push_back(spc::env_pool_worker_cpus(pool));
        pool_texts.push_back(spc::env_pool_worker_plan_text(pool));
        spc::env_pool_destroy(pool);
    }
    spc::set_current_thread_affinity(process_cpus);

    const spc::WorkerPinningPlan reference = spc::plan_worker_pinning(cores, worker_count, spc::DriverCore::shared);
    const spc::WorkerPinningPlan even = spc::plan_worker_pinning(cores, worker_count, spc::DriverCore::shared,
                                                                 spc::WorkerAffinity::hardware_thread, spc::WorkerSpread::even);
    CHECK_EQ(pool_plans[0], reference.worker_cpus);
    CHECK_EQ(pool_plans[1], even.worker_cpus);
    CHECK_EQ(pool_texts[0], spc::describe_worker_plan(reference));
    CHECK_EQ(pool_texts[1], spc::describe_worker_plan(even));
    if (cores[0].cache_domain != cores[1].cache_domain || cores[1].cache_domain != cores[2].cache_domain) {
        CHECK(pool_plans[0] != pool_plans[1]);  // with two domains of unequal size the two spreads differ
    } else {
        test::note("one cache domain: the two spreads are the same plan here");
    }
    // a pool that does not pin has no plan to describe
    spc::EnvPool *unpinned = spc::env_pool_create(small_config(), pool_config(2, 2, false));
    CHECK(spc::env_pool_worker_plan_text(unpinned).empty());
    spc::env_pool_destroy(unpinned);
}

// Not in the reference (EnvPoolConfig::worker_order_by_cache_domain, the trainer's runtime.deterministic): a pinned
// pool with dedicated maps then gives the maps to the workers an unpinned pool gives them to, so it collects the
// same data whether it pins or not, with worker threads or executors, and on whichever CPUs it runs.
TEST_CASE(a_pool_in_cache_domain_order_collects_the_data_of_an_unpinned_pool_on_any_cpus) {
    const std::vector<int> process_cpus = spc::current_thread_affinity();
    const std::vector<spc::CpuCore> all_cores = spc::read_cpu_cores(process_cpus);
    struct Run {
        std::vector<double> share_bounds;
        std::vector<RecvDigest> digests;
        std::string plan;
    };
    auto run = [&](bool pin, bool executors, bool by_cache_domain) {
        spc::EnvPoolConfig config = pool_config(8, 2, false);
        config.dedicated_maps = true;  // the 8 maps, one per worker
        config.pin_workers = pin;
        config.reserve_driver_core = false;
        config.worker_executors = executors;
        config.worker_order_by_cache_domain = by_cache_domain;
        spc::EnvPool *pool = spc::env_pool_create(small_config(), config);
        Run result;
        for (const spc::CacheDomainShare &share : spc::env_pool_worker_shares(pool)) {
            result.share_bounds.push_back(share.start);
            result.share_bounds.push_back(share.end);
        }
        result.plan = spc::env_pool_worker_plan_text(pool);
        spc::env_pool_async_reset(pool, 11);
        result.digests = run_steps(pool, 60);
        spc::env_pool_destroy(pool);
        return result;
    };
    const Run unpinned = run(false, false, false);
    REQUIRE(unpinned.share_bounds.size() == size_t{16});
    CHECK(run(false, false, true).digests == unpinned.digests);  // without pinning the order has nothing to deal out
    for (bool executors : {false, true}) {
        const Run pinned = run(true, executors, true);
        CHECK_EQ(pinned.share_bounds, unpinned.share_bounds);
        CHECK(pinned.digests == unpinned.digests);
    }
    // The reference's order deals the maps along the cache domains. That is the unpinned pool's deal only where the
    // domains' order is the workers' own: on one domain, and with a domain per worker (these eight workers on the
    // eight domains of a 2-rank cluster job). On the dev PC's two domains the workers alternate between them, the
    // maps go to other workers and the pool collects other data.
    std::set<std::string> domains;
    for (const spc::CpuCore &core : all_cores) domains.insert(core.cache_domain);
    const Run reference_order = run(true, true, false);
    const bool same_deal = reference_order.share_bounds == unpinned.share_bounds;
    test::note(std::format("{} cache domains: the reference's order deals the maps {}", domains.size(),
                           same_deal ? "as an unpinned pool does: the same data" : "to other workers: other data"));
    CHECK_EQ(reference_order.digests == unpinned.digests, same_deal);
    // on three cores that span two cache domains where the machine has two: another plan, the same data
    if (all_cores.size() < 3) {
        test::note("fewer than three cores: a second CPU set is not checked");
        return;
    }
    std::vector<spc::CpuCore> cores = {all_cores[0]};
    for (const spc::CpuCore &core : all_cores) {
        if (cores.size() < 3 && core.cache_domain != all_cores[0].cache_domain) cores.push_back(core);
    }
    for (size_t core = 1; core < all_cores.size() && cores.size() < 3; ++core) cores.push_back(all_cores[core]);
    std::vector<int> cpus;
    for (const spc::CpuCore &core : cores) cpus.insert(cpus.end(), core.cpus.begin(), core.cpus.end());
    spc::set_current_thread_affinity(cpus);
    const Run on_few_cpus = run(true, true, true);
    spc::set_current_thread_affinity(process_cpus);
    CHECK_EQ(on_few_cpus.share_bounds, unpinned.share_bounds);
    CHECK(on_few_cpus.digests == unpinned.digests);
    CHECK(on_few_cpus.plan != run(true, true, true).plan);  // the plan itself is another one
}

// A pinned pool with one thread per worker or with executors (EnvPoolConfig::worker_executors).
spc::EnvPoolConfig pinned_pool_config(int worker_count, int workers_per_batch, bool float16, bool executors) {
    spc::EnvPoolConfig config = pool_config(worker_count, workers_per_batch, float16);
    config.pin_workers = true;
    config.reserve_driver_core = false;
    config.worker_executors = executors;
    return config;
}

// Not in the reference (EnvPoolConfig::worker_executors): one executor thread per hardware thread runs the workers'
// commands, whichever worker of its cache domain is next, instead of one thread per worker. Every worker still sees
// its own command sequence, so every recv shows the data of the pool with worker threads, also after a second reset.
TEST_CASE(worker_executors_give_the_streams_of_worker_threads) {
    SimEnvConfig env_config = small_config();
    std::vector<std::vector<RecvDigest>> runs;
    for (bool executors : {false, true}) {
        spc::EnvPool *pool = spc::env_pool_create(env_config, pinned_pool_config(6, 2, true, executors));
        CHECK_EQ(spc::env_pool_executor_cpus(pool).empty(), !executors);
        spc::env_pool_async_reset(pool, 9);
        std::vector<RecvDigest> digests = run_steps(pool, 90);
        spc::env_pool_async_reset(pool, 10);
        std::vector<RecvDigest> after_reset = run_steps(pool, 30);
        digests.insert(digests.end(), after_reset.begin(), after_reset.end());
        runs.push_back(std::move(digests));
        spc::env_pool_destroy(pool);
    }
    CHECK(runs[0] == runs[1]);
    int logs = 0;
    for (const RecvDigest &recv : runs[1]) logs += recv.log_count;
    CHECK(logs > 0);  // episodes finished and were logged
    CHECK_EQ(sim_map_cache_live_count(), 0);  // the executors gave every worker's simulator back
}

// With executors the batches may be served by threads of their own, as the trainer's collectors do: several threads
// post commands to the same executor groups at the same time, and every batch still sees the round-robin run's data.
TEST_CASE(worker_executors_serve_independent_batches_with_the_same_streams) {
    SimEnvConfig env_config = small_config();
    const int batch_count = 3, steps_per_batch = 30;
    spc::EnvPool *reference_pool = spc::env_pool_create(env_config, pinned_pool_config(6, 2, true, false));
    spc::env_pool_async_reset(reference_pool, 9);
    std::vector<RecvDigest> expected = run_steps(reference_pool, batch_count * steps_per_batch);
    spc::env_pool_destroy(reference_pool);

    spc::EnvPool *pool = spc::env_pool_create(env_config, pinned_pool_config(6, 2, true, true));
    spc::env_pool_async_reset(pool, 9);
    spc::ObservationLayout layout = spc::env_pool_observation_layout(pool);
    std::vector<std::vector<RecvDigest>> digests(batch_count);
    std::vector<std::thread> threads;
    for (int batch_index = 0; batch_index < batch_count; ++batch_index) {
        threads.emplace_back([&, batch_index] {
            std::vector<float> actions;
            for (int step = 0; step < steps_per_batch; ++step) {
                spc::EnvBatch batch = spc::env_pool_recv_batch(pool, batch_index);
                digests[static_cast<size_t>(batch_index)].push_back(digest(batch, layout));
                if (batch_index == 1) usleep(300);  // one batch is slower than the others
                fill_actions(actions, step * batch_count + batch_index, batch.agent_row_count);
                spc::env_pool_send_batch(pool, batch_index, actions.data());
            }
        });
    }
    for (std::thread &thread : threads) thread.join();
    for (int batch_index = 0; batch_index < batch_count; ++batch_index) {
        REQUIRE(digests[static_cast<size_t>(batch_index)].size() == static_cast<size_t>(steps_per_batch));
        for (int step = 0; step < steps_per_batch; ++step) {
            CHECK(digests[static_cast<size_t>(batch_index)][static_cast<size_t>(step)]
                  == expected[static_cast<size_t>(step * batch_count + batch_index)]);
        }
    }
    spc::env_pool_destroy(pool);
}

// One executor per hardware thread of every cache domain that has a worker, each pinned to its own; a worker may
// run wherever its domain's executors run; the driver thread keeps its CPUs.
TEST_CASE(worker_executors_take_every_hardware_thread_of_the_workers_cache_domains) {
    const std::vector<int> process_cpus = spc::current_thread_affinity();
    spc::EnvPool *pool = spc::env_pool_create(small_config(), pinned_pool_config(4, 2, false, true));
    const spc::WorkerPinningPlan plan =
        spc::plan_worker_pinning(spc::read_cpu_cores(process_cpus), 4, spc::DriverCore::shared, spc::WorkerAffinity::cache_domain);
    std::vector<int> expected_executor_cpus;
    std::vector<std::vector<int>> domains_seen;
    const std::vector<std::vector<int>> &worker_affinities = spc::env_pool_worker_affinities(pool);
    REQUIRE(worker_affinities.size() == size_t{4});
    for (size_t worker = 0; worker < 4; ++worker) {
        CHECK_EQ(worker_affinities[worker], plan.worker_affinities[worker]);  // its cache domain's CPUs, sorted
        if (std::find(domains_seen.begin(), domains_seen.end(), plan.worker_affinities[worker]) != domains_seen.end()) continue;
        domains_seen.push_back(plan.worker_affinities[worker]);
        expected_executor_cpus.insert(expected_executor_cpus.end(), plan.worker_affinities[worker].begin(),
                                      plan.worker_affinities[worker].end());
    }
    CHECK_EQ(spc::env_pool_executor_cpus(pool), expected_executor_cpus);
    CHECK_EQ(spc::current_thread_affinity(), process_cpus);
    spc::env_pool_async_reset(pool, 3);
    CHECK_EQ(run_steps(pool, 8).size(), size_t{8});
    spc::env_pool_destroy(pool);

    // an executor belongs to one hardware thread: without pinning there is nothing to give it
    spc::EnvPoolConfig unpinned = pool_config(2, 1, false);
    unpinned.worker_executors = true;
    CHECK(create_error(small_config(), unpinned).find("worker_executors needs pin_workers") != std::string::npos);
}

// An executor whose cache-domain piece has nothing queued runs a command that waits in a piece that was planned
// clearly fuller than its own, and only there. Twice a pool on cores of two cache domains, of which only the first
// piece's workers are stepped, all at once and more of them than the piece has hardware threads:
//   one core and two cores, 2 passes over the hardware threads and 1 worker more: the one-core piece has 2.5
//     workers per hardware thread, the other 2.0, so the other piece's executors take what waits;
//   two cores and two cores, with 2 workers more: both pieces have 2.25, and nothing leaves its piece.
// The stepped workers show the data they show with worker threads either way.
TEST_CASE(executors_without_work_help_a_fuller_cache_domain_and_only_a_fuller_one) {
    const std::vector<int> process_cpus = spc::current_thread_affinity();
    const std::vector<spc::CpuCore> all_cores = spc::read_cpu_cores(process_cpus);
    std::vector<spc::CpuCore> first_domain, second_domain;
    for (const spc::CpuCore &core : all_cores) {
        if (core.cache_domain == all_cores[0].cache_domain) first_domain.push_back(core);
        else if (second_domain.empty() || core.cache_domain == second_domain[0].cache_domain) second_domain.push_back(core);
    }
    if (first_domain.size() < 2 || second_domain.size() < 2) {
        test::note("fewer than two cache domains of two cores: not checked");
        return;
    }
    SimEnvConfig env_config = small_config();
    env_config.num_agents = 512;  // a step of some tenths of a millisecond, so that commands do wait
    env_config.max_agents_per_env = 64;
    struct Layout {
        size_t first_domain_cores;
        int surplus_workers;
        bool help_expected;
    };
    for (const Layout &layout_case : {Layout{1, 1, true}, Layout{2, 2, false}}) {
        std::vector<int> cpus;
        for (size_t core = 0; core < layout_case.first_domain_cores; ++core) {
            cpus.insert(cpus.end(), first_domain[core].cpus.begin(), first_domain[core].cpus.end());
        }
        for (size_t core = 0; core < 2; ++core) {
            cpus.insert(cpus.end(), second_domain[core].cpus.begin(), second_domain[core].cpus.end());
        }
        const int worker_count = 2 * static_cast<int>(cpus.size()) + layout_case.surplus_workers;
        spc::set_current_thread_affinity(cpus);
        const spc::WorkerPinningPlan plan =
            spc::plan_worker_pinning(spc::read_cpu_cores(spc::current_thread_affinity()), worker_count,
                                     spc::DriverCore::shared, spc::WorkerAffinity::cache_domain);
        std::vector<int> stepped_workers;  // the workers of the first piece
        for (int worker = 0; worker < worker_count; ++worker) {
            if (plan.worker_affinities[static_cast<size_t>(worker)] == plan.worker_affinities[0]) stepped_workers.push_back(worker);
        }
        REQUIRE(stepped_workers.size() > plan.worker_affinities[0].size());

        const int rounds = 25;
        std::vector<std::vector<RecvDigest>> runs;
        int64_t helped_with_executors = 0;
        for (bool executors : {false, true}) {
            spc::EnvPool *pool = spc::env_pool_create(env_config, pinned_pool_config(worker_count, 1, true, executors));
            spc::env_pool_async_reset(pool, 21);
            spc::ObservationLayout layout = spc::env_pool_observation_layout(pool);
            std::vector<RecvDigest> digests;
            std::vector<float> actions;
            for (int round = 0; round < rounds; ++round) {
                for (int worker : stepped_workers) {  // every stepped worker has finished its command
                    spc::EnvBatch batch = spc::env_pool_recv_batch(pool, worker);
                    digests.push_back(digest(batch, layout));
                }
                for (int worker : stepped_workers) {  // and all get their next one at once
                    fill_actions(actions, round * worker_count + worker, env_config.num_agents);
                    spc::env_pool_send_batch(pool, worker, actions.data());
                }
            }
            if (executors) helped_with_executors = spc::env_pool_helped_command_count(pool);
            else CHECK_EQ(spc::env_pool_helped_command_count(pool), int64_t{0});
            runs.push_back(std::move(digests));
            spc::env_pool_destroy(pool);
        }
        spc::set_current_thread_affinity(process_cpus);
        CHECK(runs[0] == runs[1]);
        test::note(std::format("{} + 2 cores: {} commands ran on the other piece's executors ({} steps of the first piece)",
                               layout_case.first_domain_cores, helped_with_executors,
                               rounds * static_cast<int>(stepped_workers.size())));
        if (layout_case.help_expected) CHECK(helped_with_executors > 0);
        else CHECK_EQ(helped_with_executors, int64_t{0});
    }
    CHECK_EQ(sim_map_cache_live_count(), 0);
}

TEST_CASE(without_a_reserved_driver_core_the_driver_thread_keeps_its_cpus) {
    SimEnvConfig env_config = small_config();
    spc::EnvPoolConfig config = pool_config(2, 2, false);
    config.pin_workers = true;
    config.reserve_driver_core = false;
    std::vector<int> process_cpus = spc::current_thread_affinity();
    spc::EnvPool *pool = spc::env_pool_create(env_config, config);
    CHECK(spc::env_pool_driver_cpus(pool).empty());
    const std::vector<int> &worker_cpus = spc::env_pool_worker_cpus(pool);
    REQUIRE(worker_cpus.size() == size_t{2});
    for (size_t worker = 0; worker < 2; ++worker) {
        CHECK_EQ(spc::env_pool_worker_affinities(pool)[worker], std::vector<int>{worker_cpus[worker]});
    }
    spc::env_pool_bind_driver_thread(pool);
    CHECK_EQ(spc::current_thread_affinity(), process_cpus);
    spc::env_pool_release_driver_thread(pool);
    CHECK_EQ(spc::current_thread_affinity(), process_cpus);
    spc::env_pool_destroy(pool);
}

TEST_CASE(drained_metrics_are_the_received_logs) {
    SimEnvConfig env_config = small_config();
    spc::EnvPool *pool = spc::env_pool_create(env_config, pool_config(2, 1, false));
    spc::env_pool_async_reset(pool, 5);
    spc::EnvMetricSums expected;
    std::vector<float> actions;
    for (int step = 0; step < 120; ++step) {
        spc::EnvBatch batch = spc::env_pool_recv(pool);
        for (int log_idx = 0; log_idx < batch.log_count; ++log_idx) spc::env_metric_sums_accumulate(expected, batch.logs[log_idx]);
        fill_actions(actions, step, batch.agent_row_count);
        spc::env_pool_send(pool, actions.data());
    }
    spc::EnvMetricSums drained;
    spc::env_pool_drain_metrics(pool, &drained);
    CHECK(expected.present[0]);
    CHECK_EQ(drained.value_sum, expected.value_sum);
    CHECK_EQ(drained.weight_sum, expected.weight_sum);
    spc::EnvMetricSums empty;
    spc::env_pool_drain_metrics(pool, &empty);
    CHECK(spc::finalize_env_metrics(empty).empty());
    spc::env_pool_destroy(pool);
}

TEST_CASE(invalid_configs_fail_before_any_worker_starts) {
    SimEnvConfig env_config = small_config();
    env_config.num_maps = 7;
    CHECK(create_error(env_config, pool_config(2, 1, false)).find("allow_map_subset") != std::string::npos);
    env_config = small_config();
    env_config.dt = -1.0;
    CHECK(create_error(env_config, pool_config(2, 1, false)).find("env.dt") != std::string::npos);
}

// A worker that cannot create its sub-environments fails pool creation with its index and reason.
TEST_CASE(a_worker_failing_at_creation_fails_the_pool) {
    std::filesystem::path directory = write_map_dir("bad_map_only", false, true);
    SimEnvConfig env_config = small_config();
    std::snprintf(env_config.map_dir, sizeof env_config.map_dir, "%s", directory.c_str());
    env_config.num_maps = 1;
    env_config.preload_map_cache = false;
    std::string error = create_error(env_config, pool_config(3, 1, false));
    CHECK(error.find("env worker 0 failed") != std::string::npos);
    CHECK(error.find("b_bad.bin") != std::string::npos);
    // the same with executors in place of worker threads
    error = create_error(env_config, pinned_pool_config(3, 1, false, true));
    CHECK(error.find("env worker 0 failed") != std::string::npos);
    CHECK(error.find("b_bad.bin") != std::string::npos);
    env_config.preload_map_cache = true;  // the preload meets the bad map first
    CHECK(create_error(env_config, pool_config(3, 1, false)).find("map_cache_preload failed") != std::string::npos);
    CHECK_EQ(sim_map_cache_live_count(), 0);
}

// A worker that fails while recreating its scenarios (resample onto a corrupt map) makes recv throw instead of
// hanging, and the pool can still be destroyed.
TEST_CASE(a_worker_failing_mid_run_fails_recv) {
    std::filesystem::path directory = write_map_dir("good_and_bad_maps", true, true);
    SimEnvConfig env_config = small_config();
    std::snprintf(env_config.map_dir, sizeof env_config.map_dir, "%s", directory.c_str());
    env_config.num_maps = 2;
    env_config.num_agents = 2;
    env_config.min_agents_per_env = 2;
    env_config.max_agents_per_env = 2;  // one sub-env per worker: each (re)sample picks one of the two maps
    env_config.preload_map_cache = false;
    env_config.resample_frequency = 2;
    for (bool executors : {false, true}) {  // one thread per worker, then executors: the same behaviour
        bool saw_mid_run_failure = false;
        for (uint64_t seed = 0; seed < 32 && !saw_mid_run_failure; ++seed) {
            spc::EnvPoolConfig config = executors ? pinned_pool_config(1, 1, false, true) : pool_config(1, 1, false);
            config.seed = seed;
            spc::EnvPool *pool = nullptr;
            try {
                pool = spc::env_pool_create(env_config, config);
            } catch (const spc::EnvError &) {
                continue;  // this seed already picked the corrupt map at creation
            }
            spc::env_pool_async_reset(pool, seed);
            std::vector<float> actions(4, 0.0f);
            try {
                for (int step = 0; step < 60; ++step) {
                    spc::env_pool_recv(pool);
                    spc::env_pool_send(pool, actions.data());
                }
            } catch (const spc::EnvError &error) {
                saw_mid_run_failure = true;
                CHECK(std::string(error.what()).find("env worker 0 failed") != std::string::npos);
            }
            spc::env_pool_destroy(pool);
        }
        CHECK(saw_mid_run_failure);
        CHECK_EQ(sim_map_cache_live_count(), 0);
    }
}
