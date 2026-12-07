// env_pool.cpp with tape workers (EnvPoolConfig::replay_workers_per_batch; log-replay training, not in the reference):
// the rows and the batches, the self-play workers against the pool without tape workers, the tape workers against
// tape workers driven by hand with the pool's seeds, the two kinds' separate logs, the float16 transport, the
// independent-batch interface, pinning with and without executors, and what a pool refuses.
// A pool without tape workers is test_env_pool.cpp's.
#include "env/cpu_topology.hpp"
#include "env/env_pool.hpp"
#include "env/float16.hpp"
#include "env/seed_chain.hpp"
#include "tests/harness/test_harness.hpp"
#include "tests/replay/replay_store_test_util.hpp"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <memory>
#include <set>
#include <thread>

namespace {

using replay_test::contains;

constexpr int kRows = 12;     // per worker
constexpr int kWorkers = 4;   // self-play workers
constexpr int kPerBatch = 2;  // self-play workers per batch: two batches
constexpr uint64_t kPoolSeed = 42;

const replay_test::Packed &training_store() {
    static const replay_test::Packed packed = replay_test::pack_training_store("training_store");
    return packed;
}

SimEnvConfig small_config() {
    SimEnvConfig config{};
    std::snprintf(config.map_dir, sizeof config.map_dir, "%s/maps/carla", SPC_REPO_ROOT);
    config.num_maps = 8;
    config.num_agents = kRows;
    config.max_agents_per_env = 6;
    config.scenario_length = 30;
    config.init_step_min_horizon = 10;
    return config;
}

spc::ReplaySettings replay_settings() {
    return spc::ReplaySettings{training_store().directory, "", false};
}

spc::EnvPoolConfig pool_config(int replay_workers_per_batch, bool float16 = false) {
    spc::EnvPoolConfig config;
    config.worker_count = kWorkers;
    config.workers_per_batch = kPerBatch;
    config.seed = kPoolSeed;
    config.observations_float16 = float16;
    config.replay_workers_per_batch = replay_workers_per_batch;
    config.replay = replay_settings();
    return config;
}

// Deterministic actions in [-1, 1] for the rows [first_row, first_row + row_count) of a pool at a step: a row's
// actions depend on the row and the step alone.
void fill_actions(std::vector<float> &actions, int step, int first_row, int row_count) {
    actions.resize(static_cast<size_t>(row_count) * 2);
    for (size_t idx = 0; idx < actions.size(); ++idx) {
        const size_t value = (static_cast<size_t>(first_row) * 2 + idx) * 31 + static_cast<size_t>(step) * 17;
        actions[idx] = static_cast<float>(static_cast<int>(value % 41) - 20) / 20.0f;
    }
}

// The rows [first, first + count) of a batch, copied.
struct RowsCopy {
    std::vector<float> observations, rewards;
    std::vector<uint8_t> terminals, truncations, masks;
    bool operator==(const RowsCopy &other) const {
        return observations.size() == other.observations.size()
               && std::memcmp(observations.data(), other.observations.data(), observations.size() * sizeof(float)) == 0
               && std::memcmp(rewards.data(), other.rewards.data(), rewards.size() * sizeof(float)) == 0
               && terminals == other.terminals && truncations == other.truncations && masks == other.masks;
    }
};

RowsCopy copy_rows(const spc::EnvBatch &batch, int row_floats, int first, int count) {
    const size_t floats = static_cast<size_t>(row_floats);
    RowsCopy copy;
    copy.observations.assign(batch.observations_float32 + static_cast<size_t>(first) * floats,
                             batch.observations_float32 + static_cast<size_t>(first + count) * floats);
    copy.rewards.assign(batch.rewards + first, batch.rewards + first + count);
    copy.terminals.assign(batch.terminals + first, batch.terminals + first + count);
    copy.truncations.assign(batch.truncations + first, batch.truncations + first + count);
    copy.masks.assign(batch.masks + first, batch.masks + first + count);
    return copy;
}

// A tape worker outside a pool, with its own rows.
struct HandTapeWorker {
    std::vector<float> observations, actions, rewards;
    std::vector<uint8_t> terminals, truncations, masks;
    spc::TapeWorker *worker = nullptr;

    HandTapeWorker(const spc::ReplaySource &source, std::optional<uint64_t> seed, int row_floats) {
        observations.assign(static_cast<size_t>(kRows) * static_cast<size_t>(row_floats), 0.0f);
        actions.assign(static_cast<size_t>(kRows) * 2, 0.0f);
        rewards.assign(kRows, 0.0f);
        terminals.assign(kRows, 0);
        truncations.assign(kRows, 0);
        masks.assign(kRows, 1);
        worker = spc::tape_worker_create(source, seed,
                                         SimAgentBuffers{observations.data(), actions.data(), rewards.data(),
                                                         terminals.data(), truncations.data(), masks.data()});
    }
    HandTapeWorker(const HandTapeWorker &) = delete;
    HandTapeWorker &operator=(const HandTapeWorker &) = delete;
    ~HandTapeWorker() { spc::tape_worker_destroy(worker); }
    RowsCopy rows() const { return RowsCopy{observations, rewards, terminals, truncations, masks}; }
};

bool same_sums(const spc::EnvMetricSums &left, const spc::EnvMetricSums &right) {
    return std::memcmp(left.value_sum.data(), right.value_sum.data(), sizeof(double) * left.value_sum.size()) == 0
           && std::memcmp(left.weight_sum.data(), right.weight_sum.data(), sizeof(double) * left.weight_sum.size()) == 0
           && left.present == right.present;
}

bool same_stats(const SimTapeStats &left, const SimTapeStats &right) {
    return left.episodes == right.episodes && left.steps == right.steps && left.partner_steps == right.partner_steps
           && left.lean_steps == right.lean_steps && left.blameless_collisions == right.blameless_collisions
           && left.route_ends == right.route_ends;
}

void add_stats(SimTapeStats &total, const SimTapeStats &added) {
    total.episodes += added.episodes;
    total.steps += added.steps;
    total.partner_steps += added.partner_steps;
    total.lean_steps += added.lean_steps;
    total.blameless_collisions += added.blameless_collisions;
    total.route_ends += added.route_ends;
}

std::string create_error(const SimEnvConfig &env_config, const spc::EnvPoolConfig &config) {
    try {
        spc::env_pool_destroy(spc::env_pool_create(env_config, config));
    } catch (const spc::EnvError &error) {
        return error.what();
    }
    return {};
}

}  // namespace

// Two batches of two self-play workers and one tape worker each. Every recv shows, in the batch's first rows, what
// the pool without tape workers shows for the batch (same seeds, same actions for those rows) and, in its last rows,
// a tape worker created and reset with the pool's child seeds after the self-play workers'. The env logs of the two
// kinds stay apart.
TEST_CASE(a_batch_is_its_self_play_workers_rows_then_its_tape_workers) {
    const SimEnvConfig env_config = small_config();
    const int steps = 150, self_play_rows = kPerBatch * kRows, batch_rows = self_play_rows + kRows;
    spc::EnvPool *plain = spc::env_pool_create(env_config, pool_config(0));
    spc::EnvPool *pool = spc::env_pool_create(env_config, pool_config(1));
    const int row_floats = spc::env_pool_observation_layout(pool).row_float_count;
    CHECK_EQ(spc::env_pool_batch_count(pool), 2);
    CHECK_EQ(spc::env_pool_agent_count(pool), 2 * batch_rows);
    CHECK_EQ(spc::env_pool_batch_agent_count(pool), batch_rows);
    CHECK_EQ(spc::env_pool_replay_agent_count(pool), 2 * kRows);
    CHECK_EQ(spc::env_pool_replay_batch_agent_count(pool), kRows);
    CHECK_EQ(spc::env_pool_replay_agent_count(plain), 0);
    CHECK_EQ(spc::env_pool_replay_batch_agent_count(plain), 0);
    CHECK(spc::env_pool_replay_text(plain).empty());
    CHECK_EQ(spc::env_pool_replay_text(pool),
             std::format("store {}: 6 scenarios on 5 maps; episodes: nurec 66.7 % (4 scenarios), synthetic 33.3 % (2 "
                         "scenarios); 66 steps of 0.3 s; collisions: every one counts; the goal at a route's end: "
                         "given again (the reference); starts: every one (the reference); goals 20 to 200 m apart; "
                         "red lights: by line (the reference); "
                         "2 tape workers, 1 per batch of 2 self-play workers",
                         training_store().store_path));
    // what opening the store took: its size, the two times, its maps
    CHECK_EQ(spc::env_pool_replay_store_bytes(plain), uint64_t{0});
    CHECK_EQ(spc::env_pool_replay_store_bytes(pool), std::filesystem::file_size(training_store().store_path));
    CHECK(spc::env_pool_replay_load_text(plain).empty());
    const std::string load_text = spc::env_pool_replay_load_text(pool);
    CHECK(load_text.starts_with("the store's 0.0"));
    CHECK(contains(load_text, " GB mapped in "));
    CHECK(contains(load_text, " s, its 5 maps loaded in "));
    CHECK(spc::env_pool_worker_affinities(pool).size() == size_t{6});

    // the tape workers by hand: the pool spawns one child seed per worker, the self-play workers' first
    spc::ReplaySource *source = spc::replay_source_open(env_config, replay_settings());
    const std::vector<std::optional<uint64_t>> creation_seeds = spc::spawn_child_seeds(kPoolSeed, kWorkers + 2);
    const std::unique_ptr<HandTapeWorker> hand[2] = {
        std::make_unique<HandTapeWorker>(*source, creation_seeds[kWorkers], row_floats),
        std::make_unique<HandTapeWorker>(*source, creation_seeds[kWorkers + 1], row_floats),
    };

    spc::EnvMetricSums expected_replay_sums;
    SimTapeStats expected_replay_stats{};
    int different_self_play = 0, different_tape = 0, different_logs = 0, self_play_logs = 0, tape_logs = 0;
    std::vector<float> actions;
    for (const uint64_t reset_seed : {uint64_t{7}, uint64_t{8}}) {
        spc::env_pool_async_reset(plain, reset_seed);
        spc::env_pool_async_reset(pool, reset_seed);
        const std::vector<std::optional<uint64_t>> reset_seeds = spc::spawn_child_seeds(reset_seed, kWorkers + 2);
        for (int batch_idx = 0; batch_idx < 2; ++batch_idx) {
            spc::tape_worker_reset(*hand[batch_idx]->worker, reset_seeds[static_cast<size_t>(kWorkers + batch_idx)]);
        }
        for (int step = 0; step < steps; ++step) {
            for (int batch_idx = 0; batch_idx < 2; ++batch_idx) {
                const spc::EnvBatch expected = spc::env_pool_recv(plain);
                const spc::EnvBatch batch = spc::env_pool_recv(pool);
                CHECK_EQ(batch.first_agent_row, batch_idx * batch_rows);
                CHECK_EQ(batch.agent_row_count, batch_rows);
                CHECK_EQ(expected.first_agent_row, batch_idx * self_play_rows);
                different_self_play += !(copy_rows(batch, row_floats, 0, self_play_rows)
                                         == copy_rows(expected, row_floats, 0, self_play_rows));
                different_tape += !(copy_rows(batch, row_floats, self_play_rows, kRows) == hand[batch_idx]->rows());
                // a batch's logs are its self-play workers'
                different_logs += batch.log_count != expected.log_count
                                  || (batch.log_count > 0
                                      && std::memcmp(batch.logs, expected.logs,
                                                     static_cast<size_t>(batch.log_count) * sizeof(SimLogValues)) != 0);
                self_play_logs += batch.log_count;
                if (step + 1 == steps) continue;  // the last round only receives
                // the self-play rows get the actions they get in the pool without tape workers
                fill_actions(actions, step, expected.first_agent_row, self_play_rows);
                spc::env_pool_send(plain, actions.data());
                std::vector<float> tape_actions;
                fill_actions(tape_actions, step, 1000 + batch_idx * kRows, kRows);
                actions.insert(actions.end(), tape_actions.begin(), tape_actions.end());
                spc::env_pool_send(pool, actions.data());
                std::copy(tape_actions.begin(), tape_actions.end(), hand[batch_idx]->actions.begin());
                SimLogValues log{};
                SimTapeStats step_stats{};
                if (spc::tape_worker_step(*hand[batch_idx]->worker, &log, &step_stats)) {
                    spc::env_metric_sums_accumulate(expected_replay_sums, log);
                    tape_logs += 1;
                }
                add_stats(expected_replay_stats, step_stats);
            }
        }
    }
    CHECK_EQ(different_self_play, 0);
    CHECK_EQ(different_tape, 0);
    CHECK_EQ(different_logs, 0);
    CHECK(self_play_logs > 0 && tape_logs > 10);

    // the self-play logs are those of the pool without tape workers, the tape workers' are drained apart
    spc::EnvMetricSums plain_sums, pool_sums, replay_sums, empty_sums;
    spc::env_pool_drain_metrics(plain, &plain_sums);
    spc::env_pool_drain_metrics(pool, &pool_sums);
    CHECK(same_sums(pool_sums, plain_sums));
    SimTapeStats replay_stats{}, empty_stats{};
    spc::env_pool_drain_replay(pool, &replay_sums, &replay_stats);
    CHECK(same_sums(replay_sums, expected_replay_sums));
    CHECK(same_stats(replay_stats, expected_replay_stats));
    CHECK(replay_stats.steps > 0u && replay_stats.episodes > 2u * kRows);
    // a drain forgets what it gave, and a pool without tape workers has nothing
    spc::env_pool_drain_replay(pool, &empty_sums, &empty_stats);
    spc::env_pool_drain_replay(plain, &empty_sums, &empty_stats);
    CHECK(same_sums(empty_sums, spc::EnvMetricSums{}));
    CHECK(same_stats(empty_stats, SimTapeStats{}));
    test::note(std::format("{} self-play logs, {} tape worker logs; tape workers: {} episodes, {} steps, {:.1f} "
                           "replayed agents per step",
                           self_play_logs, tape_logs, replay_stats.episodes, replay_stats.steps,
                           static_cast<double>(replay_stats.partner_steps) / static_cast<double>(replay_stats.steps)));

    spc::env_pool_destroy(plain);
    spc::env_pool_destroy(pool);
    CHECK_EQ(sim_map_cache_live_count(), 5);  // the pool gave the store's maps back; the source here holds them
    spc::tape_worker_destroy(hand[0]->worker);
    spc::tape_worker_destroy(hand[1]->worker);
    hand[0]->worker = hand[1]->worker = nullptr;
    spc::replay_source_close(source);
    CHECK_EQ(sim_map_cache_live_count(), 0);
}

namespace {

// Everything one recv shows, the observations in the transport dtype's bytes.
struct RecvBytes {
    int first_row = 0;
    std::vector<uint8_t> observations, rewards, terminals, truncations, masks;
    bool operator==(const RecvBytes &) const = default;
};

RecvBytes recv_bytes(const spc::EnvBatch &batch, int row_floats) {
    const size_t rows = static_cast<size_t>(batch.agent_row_count);
    const size_t values = rows * static_cast<size_t>(row_floats);
    RecvBytes bytes;
    bytes.first_row = batch.first_agent_row;
    const uint8_t *observations = batch.observations_float16 != nullptr
                                      ? reinterpret_cast<const uint8_t *>(batch.observations_float16)
                                      : reinterpret_cast<const uint8_t *>(batch.observations_float32);
    bytes.observations.assign(observations,
                              observations + values * (batch.observations_float16 != nullptr ? 2 : 4));
    const uint8_t *rewards = reinterpret_cast<const uint8_t *>(batch.rewards);
    bytes.rewards.assign(rewards, rewards + rows * sizeof(float));
    bytes.terminals.assign(batch.terminals, batch.terminals + rows);
    bytes.truncations.assign(batch.truncations, batch.truncations + rows);
    bytes.masks.assign(batch.masks, batch.masks + rows);
    return bytes;
}

// What a pool of two batches with `replay_workers_per_batch` tape workers each shows over the round-robin interface:
// after a reset with seed 9, recv_count recvs with fill_actions' actions.
std::vector<RecvBytes> run_round_robin(const spc::EnvPoolConfig &config, int recv_count) {
    spc::EnvPool *pool = spc::env_pool_create(small_config(), config);
    const int row_floats = spc::env_pool_observation_layout(pool).row_float_count;
    spc::env_pool_async_reset(pool, 9);
    std::vector<RecvBytes> recvs;
    std::vector<float> actions;
    for (int recv = 0; recv < recv_count; ++recv) {
        const spc::EnvBatch batch = spc::env_pool_recv(pool);
        recvs.push_back(recv_bytes(batch, row_floats));
        fill_actions(actions, recv / 2, batch.first_agent_row, batch.agent_row_count);
        spc::env_pool_send(pool, actions.data());
    }
    spc::env_pool_destroy(pool);
    return recvs;
}

}  // namespace

TEST_CASE(the_float16_transport_carries_the_tape_workers_rows_too) {
    if (!sim_fast_observations_available()) {
        test::note("no AVX-512 on this CPU: the float16 rows cannot run here");
        return;
    }
    const int recv_count = 120;
    const std::vector<RecvBytes> plain = run_round_robin(pool_config(2, false), recv_count);
    const std::vector<RecvBytes> half = run_round_robin(pool_config(2, true), recv_count);
    REQUIRE(plain.size() == half.size());
    int different = 0;
    for (size_t recv = 0; recv < plain.size(); ++recv) {
        std::vector<uint16_t> expected(plain[recv].observations.size() / sizeof(float));
        spc::convert_float32_to_float16(reinterpret_cast<const float *>(plain[recv].observations.data()),
                                        expected.data(), expected.size());
        different += half[recv].observations.size() != expected.size() * sizeof(uint16_t)
                     || std::memcmp(half[recv].observations.data(), expected.data(),
                                    expected.size() * sizeof(uint16_t)) != 0
                     || half[recv].rewards != plain[recv].rewards || half[recv].terminals != plain[recv].terminals
                     || half[recv].truncations != plain[recv].truncations || half[recv].masks != plain[recv].masks;
    }
    CHECK_EQ(different, 0);
    CHECK_EQ(plain[1].first_row, 4 * kRows);  // two batches of 2 + 2 workers
}

// Each batch served by a thread of its own through the independent-batch interface, as the trainer's collectors do,
// sees what the round-robin interface shows it; and the drained logs of the two kinds are the same sums.
TEST_CASE(independent_batches_see_the_round_robin_streams_with_tape_workers) {
    const int steps_per_batch = 60;
    const spc::EnvPoolConfig config = pool_config(1);
    const std::vector<RecvBytes> expected = run_round_robin(config, 2 * steps_per_batch);

    spc::EnvPool *pool = spc::env_pool_create(small_config(), config);
    const int row_floats = spc::env_pool_observation_layout(pool).row_float_count;
    spc::env_pool_async_reset(pool, 9);
    std::vector<std::vector<RecvBytes>> seen(2);
    const auto serve = [&](int batch_idx) {
        std::vector<float> actions;
        for (int step = 0; step < steps_per_batch; ++step) {
            const spc::EnvBatch batch = spc::env_pool_recv_batch(pool, batch_idx);
            seen[static_cast<size_t>(batch_idx)].push_back(recv_bytes(batch, row_floats));
            fill_actions(actions, step, batch.first_agent_row, batch.agent_row_count);
            spc::env_pool_send_batch(pool, batch_idx, actions.data());
        }
    };
    std::thread first(serve, 0), second(serve, 1);
    first.join();
    second.join();
    int different = 0;
    for (int step = 0; step < steps_per_batch; ++step) {
        for (int batch_idx = 0; batch_idx < 2; ++batch_idx) {
            different += !(seen[static_cast<size_t>(batch_idx)][static_cast<size_t>(step)]
                           == expected[static_cast<size_t>(2 * step + batch_idx)]);
        }
    }
    CHECK_EQ(different, 0);
    // the last step of each batch was sent and not received: receive it, then both kinds' logs are complete
    CHECK(spc::env_pool_recv_batch(pool, 0).agent_row_count == 3 * kRows);
    CHECK(spc::env_pool_recv_batch(pool, 1).agent_row_count == 3 * kRows);
    spc::EnvMetricSums replay_sums;
    SimTapeStats replay_stats{};
    spc::env_pool_drain_replay(pool, &replay_sums, &replay_stats);
    // every tape worker call is a simulated step or a reset onto the next scenario; the first reset's episodes count
    CHECK_EQ(replay_stats.steps + replay_stats.episodes - 2u * kRows,
             static_cast<uint64_t>(2 * kRows) * static_cast<uint64_t>(steps_per_batch));
    CHECK(replay_sums.present[0]);
    spc::env_pool_destroy(pool);
}

// A pinned pool, with one thread per worker or with executors: the tape workers go to the cache domains of the
// self-play workers' plan, the executors get no further piece, and the two show the same data (a pinned pool's
// self-play workers have their cache domains' maps, so an unpinned pool is no comparison).
TEST_CASE(pinned_pools_place_the_tape_workers_in_the_plans_cache_domains) {
    const int recv_count = 80;
    std::vector<std::vector<RecvBytes>> runs;
    for (const bool executors : {false, true}) {
        spc::EnvPoolConfig config = pool_config(2);
        config.pin_workers = true;
        config.reserve_driver_core = false;
        config.worker_executors = executors;
        runs.push_back(run_round_robin(config, recv_count));

        spc::EnvPool *pool = spc::env_pool_create(small_config(), config);
        const std::vector<std::vector<int>> &affinities = spc::env_pool_worker_affinities(pool);
        REQUIRE(affinities.size() == size_t{8});  // two batches of 2 self-play and 2 tape workers
        // the cache domains of the self-play workers: the union of their CPUs per domain share
        const std::vector<spc::CacheDomainShare> &shares = spc::env_pool_worker_shares(pool);
        REQUIRE(shares.size() == size_t{kWorkers});
        std::vector<std::set<int>> domains;
        std::vector<double> domain_starts;
        for (int worker = 0; worker < kWorkers; ++worker) {
            const size_t row_slot = static_cast<size_t>(worker / kPerBatch * 4 + worker % kPerBatch);
            size_t domain = static_cast<size_t>(
                std::find(domain_starts.begin(), domain_starts.end(), shares[static_cast<size_t>(worker)].start)
                - domain_starts.begin());
            if (domain == domains.size()) {
                domain_starts.push_back(shares[static_cast<size_t>(worker)].start);
                domains.emplace_back();
            }
            domains[domain].insert(affinities[row_slot].begin(), affinities[row_slot].end());
        }
        int tape_workers = 0;
        for (size_t row_slot = 0; row_slot < affinities.size(); ++row_slot) {
            if (row_slot % 4 < 2) continue;
            tape_workers += 1;
            const std::set<int> cpus(affinities[row_slot].begin(), affinities[row_slot].end());
            CHECK(!cpus.empty());
            CHECK(std::find(domains.begin(), domains.end(), cpus) != domains.end());
        }
        CHECK_EQ(tape_workers, 4);
        // executors: one per hardware thread of the plan's pieces, none twice
        const std::vector<int> executor_cpus = spc::env_pool_executor_cpus(pool);
        CHECK_EQ(executor_cpus.empty(), !executors);
        CHECK_EQ(std::set<int>(executor_cpus.begin(), executor_cpus.end()).size(), executor_cpus.size());
        const std::string text = spc::env_pool_replay_text(pool);
        CHECK(contains(text, "; 4 tape workers, 2 per batch of 2 self-play workers; per cache domain: "));
        test::note(std::format("{}: {}", executors ? "executors" : "worker threads",
                               text.substr(text.find("; 4 tape workers") + 2)));
        spc::env_pool_destroy(pool);
    }
    CHECK(runs[0] == runs[1]);
    CHECK_EQ(sim_map_cache_live_count(), 0);
}

TEST_CASE(a_pool_refuses_tape_workers_without_a_store_for_them) {
    const SimEnvConfig env_config = small_config();
    spc::EnvPoolConfig config = pool_config(1);
    config.replay.store_dir = "";
    CHECK(contains(create_error(env_config, config), "needs the directory"));
    config.replay.store_dir = replay_test::fresh_directory("no_store");
    CHECK(contains(create_error(env_config, config), "log-replay store: "));
    config = pool_config(1);
    config.replay.dataset_weights = "nurec=1";
    CHECK(contains(create_error(env_config, config), "the dataset \"synthetic\" has no weight"));
    // a self-play config the tapes do not fit
    SimEnvConfig other_step = small_config();
    other_step.dt = 0.1;
    CHECK(contains(create_error(other_step, pool_config(1)), "between two frames"));
    // nothing stays behind: no map of the self-play workers, none of the store
    CHECK_EQ(sim_map_cache_live_count(), 0);
    // and without tape workers the settings are not read
    config = pool_config(0);
    config.replay.store_dir = "/nowhere";
    CHECK(create_error(env_config, config).empty());
}
