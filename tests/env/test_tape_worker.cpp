// tape_worker.cpp (the tape workers of log-replay training, not in the reference): the config they derive from the
// self-play one, a worker against the simulator's tape environments driven by hand (the tape environments themselves
// are compared with the reference's replay mode in tests/replay/test_replay_tape.cpp), reseeding, the float16 rows,
// the lean step's count and its switch, the dataset weights, the at-fault option, the option that ends an episode at
// the route's end, the ego that replays its log (measurements), what a source refuses, and that an open source has
// every page of its store mapped.
#include "env/float16.hpp"
#include "env/tape_worker.hpp"
#include "tests/harness/test_harness.hpp"
#include "tests/replay/replay_store_test_util.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <set>

namespace {

using replay_test::contains;

constexpr int kRows = 6;

// The store of the fixtures, packed once: scenarios 0 to 3 are the NuRec scenes, 4 the small scenario, 5 the rear-end
// scenario.
const replay_test::Packed &training_store() {
    static const replay_test::Packed packed = replay_test::pack_training_store("training_store");
    return packed;
}

// The training's self-play env config (the defaults) with `rows` agents per worker.
SimEnvConfig self_play_config(int rows) {
    SimEnvConfig config{};
    config.num_agents = rows;
    return config;
}

spc::ReplaySettings settings(const std::string &weights = "") {
    spc::ReplaySettings replay;
    replay.store_dir = training_store().directory;
    replay.dataset_weights = weights;
    return replay;
}

spc::ReplaySettings settings_of(const std::string &store_dir) {
    spc::ReplaySettings replay;
    replay.store_dir = store_dir;
    return replay;
}

// One worker's buffers.
struct Rows {
    std::vector<float> observations, actions, rewards;
    std::vector<unsigned char> terminals, truncations, masks;
    size_t row_floats;

    explicit Rows(const SimEnvConfig &config)
        : row_floats(static_cast<size_t>(spc::observation_layout(config).row_float_count)) {
        const size_t rows = static_cast<size_t>(config.num_agents);
        observations.assign(rows * row_floats, 0.0f);
        actions.assign(rows * 2, 0.0f);
        rewards.assign(rows, 0.0f);
        terminals.assign(rows, 0);
        truncations.assign(rows, 0);
        masks.assign(rows, 1);
    }
    SimAgentBuffers view() {
        return SimAgentBuffers{observations.data(), actions.data(), rewards.data(), terminals.data(),
                               truncations.data(), masks.data()};
    }
};

bool same_floats(const std::vector<float> &left, const std::vector<float> &right) {
    return left.size() == right.size() && std::memcmp(left.data(), right.data(), left.size() * sizeof(float)) == 0;
}

// Observations, rewards, terminals, truncations and masks, bit for bit.
bool same_rows(const Rows &left, const Rows &right) {
    return same_floats(left.observations, right.observations) && same_floats(left.rewards, right.rewards)
           && left.terminals == right.terminals && left.truncations == right.truncations && left.masks == right.masks;
}

// Actions in [-1, 1] from a fixed stream, written to every given buffer.
struct ActionStream {
    std::mt19937 stream;
    std::uniform_real_distribution<float> uniform{-1.0f, 1.0f};

    explicit ActionStream(uint32_t seed) : stream(seed) {}
    void fill(std::initializer_list<Rows *> all) {
        const size_t count = (*all.begin())->actions.size();
        for (size_t index = 0; index < count; ++index) {
            const float action = uniform(stream);
            for (Rows *rows : all) rows->actions[index] = action;
        }
    }
};

// The message with which a call is refused; empty when it is not.
template <class Call>
std::string refusal(Call &&call) {
    try {
        call();
    } catch (const spc::EnvError &error) {
        return error.what();
    }
    return {};
}

int log_key(const char *name) {
    for (int key = 0; key < SIM_LOG_KEY_CAPACITY; ++key) {
        const char *key_name = sim_log_key_name(key);
        if (key_name != nullptr && std::strcmp(key_name, name) == 0) return key;
    }
    REQUIRE(false);
    return -1;
}

}  // namespace

TEST_CASE(the_tape_config_keeps_what_self_play_shares_and_sets_what_a_tape_needs) {
    const replay_test::Store store(training_store().store_path);
    SimEnvConfig self_play = self_play_config(kRows);
    self_play.reward_collision = 2.25;   // shared settings, away from their defaults
    self_play.pose_noise_xy_m = 0.05;
    self_play.obs_slots_partners_n = 16;
    self_play.resample_frequency = 500;  // and settings a tape environment must not take over
    self_play.init_step = 7;
    self_play.init_mode = SIM_INIT_MODE_CREATE_CONTROLLABLE_TYPES;
    const SimEnvConfig tape = spc::tape_env_config(self_play, *sim_replay_store_header(store.handle));
    // the training's defaults are a self-play configuration
    CHECK_EQ(self_play.simulation_mode, SIM_SIMULATION_MODE_GIGAFLOW);
    CHECK_EQ(self_play.scenario_length, 1200);
    CHECK(self_play.speed_limit_random_prob > 0.0 && self_play.partner_blindness_prob > 0.0
          && self_play.phantom_braking_prob > 0.0 && self_play.scripted_pedestrian_ratio > 0.0);
    // what a tape environment is
    CHECK_EQ(tape.simulation_mode, SIM_SIMULATION_MODE_REPLAY);
    CHECK_EQ(tape.control_mode, SIM_CONTROL_MODE_CONTROL_SDC_ONLY);
    CHECK_EQ(tape.sdc_controller, SIM_CONTROLLER_POLICY);
    CHECK_EQ(tape.non_sdc_controller, SIM_CONTROLLER_REPLAY);
    CHECK_EQ(tape.non_vehicle_controller, SIM_NON_VEHICLE_CONTROLLER_AUTO);
    CHECK_EQ(tape.replay_expert_agents, 1);
    CHECK_EQ(tape.init_mode, SIM_INIT_MODE_CREATE_ALL_VALID);
    CHECK_EQ(tape.goal_source, SIM_GOAL_SOURCE_ROUTE);
    CHECK_EQ(tape.init_step, 0);
    CHECK_EQ(tape.scenario_length, 66);  // the tapes' 67 frames
    CHECK_EQ(tape.resample_frequency, 0);
    CHECK_EQ(tape.preload_map_cache, false);
    CHECK_EQ(self_play.use_neighbor_cache, true);
    CHECK_EQ(tape.use_neighbor_cache, false);  // the maps' road lists are built on demand
    CHECK_EQ(tape.speed_limit_random_prob, 0.0);
    CHECK_EQ(tape.partner_blindness_prob, 0.0);
    CHECK_EQ(tape.partner_blindness_prob_min, 0.0);
    CHECK_EQ(tape.phantom_braking_prob, 0.0);
    CHECK_EQ(tape.scripted_pedestrian_ratio, 0.0);
    // what the two share
    CHECK_EQ(tape.num_agents, kRows);
    CHECK_EQ(tape.dt, self_play.dt);
    CHECK_EQ(tape.reward_collision, 2.25);
    CHECK_EQ(tape.pose_noise_xy_m, 0.05);
    CHECK_EQ(tape.obs_slots_partners_n, 16);
    CHECK_EQ(tape.reward_randomization, self_play.reward_randomization);
    CHECK_EQ(tape.stagger_first_episode, self_play.stagger_first_episode);
    CHECK_EQ(tape.collision_behavior, self_play.collision_behavior);
    CHECK_EQ(tape.termination_mode, self_play.termination_mode);
    CHECK_EQ(tape.goal_regen_mode, self_play.goal_regen_mode);
    CHECK_EQ(tape.num_goals, self_play.num_goals);
    // and the observation row is the self-play one: the policy reads both
    CHECK_EQ(spc::observation_layout(tape).row_float_count, spc::observation_layout(self_play).row_float_count);
    // the simulator takes it (a tape environment refuses every config it was not made for)
    spc::ReplaySource *source = spc::replay_source_open(self_play, settings());
    Rows rows(source->env_config);
    spc::TapeWorker *worker = spc::tape_worker_create(*source, 1, rows.view());
    CHECK_EQ(worker->env_count, kRows);
    spc::tape_worker_destroy(worker);
    spc::replay_source_close(source);
}

// A tape worker is the simulator's tape SimVecEnv with one row per sub-environment, seeded like a DriveWorker's
// sub-environments from numpy's stream, plus the log and the step's counts.
TEST_CASE(a_tape_worker_is_a_tape_vec_env_seeded_from_numpys_stream) {
    const int steps = 400;
    spc::ReplaySource *source = spc::replay_source_open(self_play_config(kRows), settings());
    Rows worker_rows(source->env_config), hand_rows(source->env_config);
    spc::TapeWorker *worker = spc::tape_worker_create(*source, 11, worker_rows.view());

    spc::Pcg64 rng = spc::numpy_default_rng(11);
    std::vector<uint64_t> seeds(kRows);
    for (uint64_t &seed : seeds) seed = spc::numpy_random_seed_63(rng);
    char error[SIM_ERROR_CAPACITY] = {};
    SimVecEnv *hand = sim_vec_env_create_tape(&source->env_config, source->store, source->maps, nullptr, kRows,
                                              seeds.data(), hand_rows.view(), error, sizeof error);
    if (hand == nullptr) test::note(error);
    REQUIRE(hand != nullptr);

    // a reset clears the truncations and leaves rewards and terminals alone, as a DriveWorker's
    std::fill(worker_rows.truncations.begin(), worker_rows.truncations.end(), 1);
    std::fill(worker_rows.rewards.begin(), worker_rows.rewards.end(), 0.5f);
    std::fill(hand_rows.rewards.begin(), hand_rows.rewards.end(), 0.5f);
    spc::tape_worker_reset(*worker, std::nullopt);
    sim_vec_env_reset(hand, nullptr);
    CHECK(same_rows(worker_rows, hand_rows));
    CHECK_EQ(worker_rows.rewards[0], 0.5f);

    ActionStream actions(5);
    SimTapeStats total{};
    int different_steps = 0, different_logs = 0, logs = 0;
    for (int step = 0; step < steps; ++step) {
        actions.fill({&worker_rows, &hand_rows});
        SimLogValues worker_log{}, hand_log{};
        SimTapeStats step_stats{};
        const bool worker_logged = spc::tape_worker_step(*worker, &worker_log, &step_stats);
        sim_vec_env_step(hand);
        const bool hand_logged = sim_vec_env_log(hand, 1.0f, &hand_log) != 0;
        different_steps += !same_rows(worker_rows, hand_rows);
        different_logs += worker_logged != hand_logged
                          || (worker_logged && std::memcmp(&worker_log, &hand_log, sizeof worker_log) != 0);
        logs += worker_logged;
        // every call is, per sub-environment, a simulated step or the reset onto its next scenario
        const uint64_t resets = step_stats.episodes - (step == 0 ? static_cast<uint64_t>(kRows) : 0u);
        CHECK_EQ(step_stats.steps + resets, static_cast<uint64_t>(kRows));
        total.episodes += step_stats.episodes;
        total.steps += step_stats.steps;
        total.partner_steps += step_stats.partner_steps;
        total.lean_steps += step_stats.lean_steps;
    }
    CHECK_EQ(different_steps, 0);
    CHECK_EQ(different_logs, 0);
    CHECK(logs > 10);  // episodes ended, so scenarios were switched in the steps compared
    SimTapeStats counted{};
    sim_vec_env_tape_stats(hand, &counted);
    CHECK_EQ(total.episodes, counted.episodes);
    CHECK_EQ(total.steps, counted.steps);
    CHECK_EQ(total.partner_steps, counted.partner_steps);
    CHECK_EQ(total.lean_steps, counted.lean_steps);
    // a training's steps read the replayed agents from the tape (the fast paths run, no evaluation metrics)
    CHECK_EQ(total.lean_steps, sim_fast_observations_available() != 0 ? total.steps : 0u);
    CHECK(total.episodes > static_cast<uint64_t>(3 * kRows));
    CHECK(total.partner_steps > total.steps);  // the scenes have more than one replayed agent
    test::note(std::format("{} steps of {} sub-environments: {} episodes, {} logs, {:.1f} replayed agents per step",
                           steps, kRows, total.episodes, logs,
                           static_cast<double>(total.partner_steps) / static_cast<double>(total.steps)));

    sim_vec_env_destroy(hand);
    spc::tape_worker_destroy(worker);
    spc::replay_source_close(source);
}

// After a reset with a seed, what a worker gives depends on that seed alone: not on the seed it was created with, nor
// on what it played before (only a sub-environment's very first episode is staggered).
TEST_CASE(a_reset_with_a_seed_makes_the_episodes_depend_on_that_seed_only) {
    spc::ReplaySource *source = spc::replay_source_open(self_play_config(kRows), settings());
    Rows first_rows(source->env_config), second_rows(source->env_config), other_rows(source->env_config);
    spc::TapeWorker *first = spc::tape_worker_create(*source, 1, first_rows.view());
    spc::TapeWorker *second = spc::tape_worker_create(*source, 2, second_rows.view());
    spc::TapeWorker *other = spc::tape_worker_create(*source, 1, other_rows.view());
    SimLogValues log{};
    SimTapeStats stats{};
    // different pasts
    spc::tape_worker_reset(*first, std::nullopt);
    spc::tape_worker_reset(*second, std::nullopt);
    spc::tape_worker_reset(*other, std::nullopt);
    CHECK(!same_rows(first_rows, second_rows));  // other creation seeds, other scenarios
    CHECK(same_rows(first_rows, other_rows));    // the same creation seed, the same ones
    ActionStream past(3);
    for (int step = 0; step < 30; ++step) {
        past.fill({&first_rows});
        past.fill({&second_rows});
        past.fill({&other_rows});
        spc::tape_worker_step(*first, &log, &stats);
        if (step < 20) spc::tape_worker_step(*second, &log, &stats);
        spc::tape_worker_step(*other, &log, &stats);
    }
    spc::tape_worker_reset(*first, 5);
    spc::tape_worker_reset(*second, 5);
    spc::tape_worker_reset(*other, 6);
    // the reset leaves the rewards and terminals of the step before it, which differ; what it writes is the same
    CHECK(same_floats(first_rows.observations, second_rows.observations));
    CHECK(first_rows.truncations == second_rows.truncations && first_rows.masks == second_rows.masks);
    CHECK(!same_floats(first_rows.observations, other_rows.observations));
    ActionStream actions(4);
    int different_steps = 0, steps_like_the_other_seed = 0;
    for (int step = 0; step < 200; ++step) {
        actions.fill({&first_rows, &second_rows, &other_rows});
        spc::tape_worker_step(*first, &log, &stats);
        spc::tape_worker_step(*second, &log, &stats);
        spc::tape_worker_step(*other, &log, &stats);
        different_steps += !same_rows(first_rows, second_rows);
        steps_like_the_other_seed += same_floats(first_rows.observations, other_rows.observations);
    }
    CHECK_EQ(different_steps, 0);
    CHECK_EQ(steps_like_the_other_seed, 0);
    // a reset without a seed goes on in the generators' streams: the two stay together
    spc::tape_worker_reset(*first, std::nullopt);
    spc::tape_worker_reset(*second, std::nullopt);
    CHECK(same_rows(first_rows, second_rows));
    spc::tape_worker_destroy(first);
    spc::tape_worker_destroy(second);
    spc::tape_worker_destroy(other);
    spc::replay_source_close(source);
}

// The float16 transport gives the halves of the float32 rows, and the reference's functions the fast paths' bits.
TEST_CASE(float16_rows_and_the_reference_functions_change_no_value) {
    spc::ReplaySource *source = spc::replay_source_open(self_play_config(kRows), settings());
    Rows plain_rows(source->env_config), half_rows(source->env_config), reference_rows(source->env_config);
    std::vector<uint16_t> halves(plain_rows.observations.size() + 32, 0);
    SimAgentBuffers half_view = half_rows.view();
    half_view.observations = nullptr;
    if (!sim_fast_observations_available()) {
        const std::string message =
            refusal([&] { spc::tape_worker_destroy(spc::tape_worker_create(*source, 3, half_view, halves.data())); });
        CHECK(contains(message, "AVX-512"));
        test::note("no AVX-512 on this CPU: the float16 rows cannot run here");
        spc::replay_source_close(source);
        return;
    }
    spc::TapeWorker *plain = spc::tape_worker_create(*source, 3, plain_rows.view());
    spc::TapeWorker *half = spc::tape_worker_create(*source, 3, half_view, halves.data());
    spc::TapeWorker *reference = spc::tape_worker_create(*source, 3, reference_rows.view(), nullptr, true);
    CHECK_EQ(sim_vec_env_fast_paths_active(plain->vec_env), 1);
    CHECK_EQ(sim_vec_env_fast_paths_active(reference->vec_env), 0);
    std::vector<uint16_t> expected(plain_rows.observations.size());
    int different_halves = 0, different_rows = 0, different_references = 0;
    const auto compare = [&] {
        spc::convert_float32_to_float16(plain_rows.observations.data(), expected.data(), expected.size());
        different_halves += std::memcmp(expected.data(), halves.data(), expected.size() * sizeof(uint16_t)) != 0;
        different_rows += !same_floats(plain_rows.rewards, half_rows.rewards)
                          || plain_rows.terminals != half_rows.terminals
                          || plain_rows.truncations != half_rows.truncations || plain_rows.masks != half_rows.masks;
        different_references += !same_rows(plain_rows, reference_rows);
    };
    spc::tape_worker_reset(*plain, std::nullopt);
    spc::tape_worker_reset(*half, std::nullopt);
    spc::tape_worker_reset(*reference, std::nullopt);
    compare();
    ActionStream actions(8);
    SimLogValues log{};
    SimTapeStats stats{};
    uint64_t plain_steps = 0, plain_lean_steps = 0, reference_lean_steps = 0;
    for (int step = 0; step < 300; ++step) {
        actions.fill({&plain_rows, &half_rows, &reference_rows});
        spc::tape_worker_step(*plain, &log, &stats);
        plain_steps += stats.steps;
        plain_lean_steps += stats.lean_steps;
        spc::tape_worker_step(*half, &log, &stats);
        spc::tape_worker_step(*reference, &log, &stats);
        reference_lean_steps += stats.lean_steps;
        compare();
    }
    CHECK_EQ(different_halves, 0);
    CHECK_EQ(different_rows, 0);
    CHECK_EQ(different_references, 0);
    // the fast paths read the replayed agents from the tape; the reference's functions need them as Agent structs
    CHECK(plain_steps > 0u);
    CHECK_EQ(plain_lean_steps, plain_steps);
    CHECK_EQ(reference_lean_steps, 0u);
    // the float16 worker never wrote a float32 row, and nothing beyond its rows
    CHECK(std::all_of(half_rows.observations.begin(), half_rows.observations.end(),
                      [](float value) { return value == 0.0f; }));
    CHECK(std::all_of(halves.begin() + static_cast<std::ptrdiff_t>(expected.size()), halves.end(),
                      [](uint16_t value) { return value == 0; }));
    spc::tape_worker_destroy(plain);
    spc::tape_worker_destroy(half);
    spc::tape_worker_destroy(reference);
    spc::replay_source_close(source);
}

// ReplaySettings::place_all_partners reaches the sub-environments: no step of such a worker is lean (every replayed
// agent is copied into its Agent struct first), every step of a default worker is, and both give the same rows and
// logs.
TEST_CASE(place_all_partners_turns_the_lean_step_off_and_changes_no_value) {
    if (!sim_fast_observations_available()) {
        test::note("no AVX-512 on this CPU: no step is lean here");
        return;
    }
    spc::ReplaySettings placed_settings = settings();
    placed_settings.place_all_partners = true;
    spc::ReplaySource *source = spc::replay_source_open(self_play_config(kRows), settings());
    spc::ReplaySource *placed_source = spc::replay_source_open(self_play_config(kRows), placed_settings);
    Rows lean_rows(source->env_config), placed_rows(placed_source->env_config);
    spc::TapeWorker *lean = spc::tape_worker_create(*source, 3, lean_rows.view());
    spc::TapeWorker *placed = spc::tape_worker_create(*placed_source, 3, placed_rows.view());
    spc::tape_worker_reset(*lean, std::nullopt);
    spc::tape_worker_reset(*placed, std::nullopt);
    CHECK(same_rows(lean_rows, placed_rows));
    ActionStream actions(8);
    uint64_t lean_steps = 0, lean_lean_steps = 0, placed_steps = 0, placed_lean_steps = 0;
    int different_rows = 0, different_logs = 0, logs = 0;
    for (int step = 0; step < 300; ++step) {
        actions.fill({&lean_rows, &placed_rows});
        SimLogValues lean_log{}, placed_log{};
        SimTapeStats lean_stats{}, placed_stats{};
        const bool lean_logged = spc::tape_worker_step(*lean, &lean_log, &lean_stats);
        const bool placed_logged = spc::tape_worker_step(*placed, &placed_log, &placed_stats);
        different_rows += !same_rows(lean_rows, placed_rows);
        different_logs += lean_logged != placed_logged
                          || (lean_logged && std::memcmp(&lean_log, &placed_log, sizeof lean_log) != 0);
        logs += lean_logged;
        lean_steps += lean_stats.steps;
        lean_lean_steps += lean_stats.lean_steps;
        placed_steps += placed_stats.steps;
        placed_lean_steps += placed_stats.lean_steps;
    }
    CHECK_EQ(different_rows, 0);
    CHECK_EQ(different_logs, 0);
    CHECK(logs > 10);
    CHECK(lean_steps > 0u);
    CHECK_EQ(placed_steps, lean_steps);
    CHECK_EQ(lean_lean_steps, lean_steps);
    CHECK_EQ(placed_lean_steps, 0u);
    spc::tape_worker_destroy(lean);
    spc::tape_worker_destroy(placed);
    spc::replay_source_close(source);
    spc::replay_source_close(placed_source);
}

TEST_CASE(dataset_weights_are_read_against_the_stores_datasets_and_steer_the_draw) {
    const replay_test::Store store(training_store().store_path);
    const SimReplayStore *handle = store.handle;
    CHECK(spc::replay_dataset_weights(handle, "").empty());
    CHECK(spc::replay_dataset_weights(handle, "  ").empty());
    CHECK_EQ(spc::replay_dataset_weights(handle, "nurec=0.9,synthetic=0.1"), (std::vector<double>{0.9, 0.1}));
    CHECK_EQ(spc::replay_dataset_weights(handle, " synthetic = 1 , nurec = 3e0 "), (std::vector<double>{3.0, 1.0}));
    CHECK_EQ(spc::replay_dataset_weights(handle, "nurec=0,synthetic=2"), (std::vector<double>{0.0, 2.0}));
    const auto refused = [&](const char *text) {
        const std::string message = refusal([&] { spc::replay_dataset_weights(handle, text); });
        CHECK(contains(message, std::format("log-replay dataset weights \"{}\"", text)));
        CHECK(contains(message, "the store's datasets: nurec (4 scenarios), synthetic (2 scenarios)"));
        return message;
    };
    CHECK(contains(refused("nurec=0.9"), "the dataset \"synthetic\" has no weight"));
    CHECK(contains(refused("nurec=0.9,carla=0.1"), "the store has no dataset \"carla\""));
    CHECK(contains(refused("nurec=0.9,nurec=0.1,synthetic=1"), "\"nurec\" is named twice"));
    CHECK(contains(refused("nurec,synthetic=1"), "\"nurec\" is not name=weight"));
    CHECK(contains(refused("nurec=1,synthetic=1,"), "\"\" is not name=weight"));
    CHECK(contains(refused("nurec=,synthetic=1"), "the weight of \"nurec\" must be a finite number >= 0, got \"\""));
    CHECK(contains(refused("nurec=much,synthetic=1"), "got \"much\""));
    CHECK(contains(refused("nurec=1x,synthetic=1"), "got \"1x\""));
    CHECK(contains(refused("nurec=-1,synthetic=1"), "got \"-1\""));
    CHECK(contains(refused("nurec=nan,synthetic=1"), "got \"nan\""));
    CHECK(contains(refused("nurec=inf,synthetic=1"), "got \"inf\""));
    CHECK(contains(refused("nurec=1e999,synthetic=1"), "got \"1e999\""));
    CHECK(contains(refused("nurec=0,synthetic=0"), "one weight must be above 0"));

    // the draw: with all the weight on one dataset every episode is one of its scenarios
    const auto scenarios_played = [&](const std::string &weights) {
        spc::ReplaySource *source = spc::replay_source_open(self_play_config(kRows), settings(weights));
        Rows rows(source->env_config);
        spc::TapeWorker *worker = spc::tape_worker_create(*source, 21, rows.view());
        std::set<int> played;
        for (int reset = 0; reset < 40; ++reset) {
            spc::tape_worker_reset(*worker, std::nullopt);
            for (int row = 0; row < kRows; ++row) {
                SimTapeEpisode episode{};
                REQUIRE(sim_vec_env_tape_episode(worker->vec_env, row, &episode) == 0);
                played.insert(episode.scenario);
            }
        }
        spc::tape_worker_destroy(worker);
        spc::replay_source_close(source);
        return played;
    };
    CHECK_EQ(scenarios_played("nurec=0,synthetic=1"), (std::set<int>{4, 5}));
    CHECK_EQ(scenarios_played("nurec=2.5,synthetic=0"), (std::set<int>{0, 1, 2, 3}));
    CHECK_EQ(scenarios_played(""), (std::set<int>{0, 1, 2, 3, 4, 5}));
    CHECK_EQ(scenarios_played("nurec=0.5,synthetic=0.5"), (std::set<int>{0, 1, 2, 3, 4, 5}));
}

// The option reaches the sub-environments: on a store of the scenario whose ego stands 5 m before its route's end
// (replay_store_test_util.hpp), an ego that keeps its logged speed gets the goal at every step of most episodes by
// default (the reference), and with the option at most once in an episode, which then ends a step later: about three
// times the episodes in the same steps (an episode whose drawn radius misses the goal still runs its 66 steps).
// truncate_at_route_end, with the other option on beside it as in a training, ends as many of them, with no goal paid
// and no terminal. The steps' counts say how many ended so.
TEST_CASE(the_route_end_options_reach_the_sub_environments) {
    static const replay_test::Packed packed = [] {
        const spc::ScenarioBin scenario = replay_test::stands_before_route_end_scenario(5.0f);
        return replay_test::pack("route_end_store", {spc::replay_map_only(scenario)}, {"small.bin"},
                                 {replay_test::Item{replay_test::subsampled(scenario), 0, "synthetic"}});
    }();
    const int goals_key = log_key("num_goals_reached");
    struct Outcome {
        double goals_per_episode = 0.0;  // the mean of the logs' per-episode means
        uint64_t episodes = 0, route_ends = 0;
        int terminals = 0;
    };
    const auto run = [&](bool retire, bool truncate) {
        spc::ReplaySettings route_end = settings_of(packed.directory);
        route_end.retire_at_route_end = retire;
        route_end.truncate_at_route_end = truncate;
        spc::ReplaySource *source = spc::replay_source_open(self_play_config(kRows), route_end);
        Rows rows(source->env_config);  // actions stay 0: the ego keeps its logged speed, 0
        spc::TapeWorker *worker = spc::tape_worker_create(*source, 17, rows.view());
        spc::tape_worker_reset(*worker, std::nullopt);
        Outcome outcome;
        int logs = 0;
        for (int step = 0; step < 400; ++step) {
            SimLogValues log{};
            SimTapeStats stats{};
            if (spc::tape_worker_step(*worker, &log, &stats)) {
                outcome.goals_per_episode += static_cast<double>(log.values[goals_key]);
                ++logs;
            }
            outcome.episodes += stats.episodes;
            outcome.route_ends += stats.route_ends;
            for (const unsigned char terminal : rows.terminals) outcome.terminals += terminal != 0;
        }
        REQUIRE(logs > 0);
        outcome.goals_per_episode /= logs;
        spc::tape_worker_destroy(worker);
        spc::replay_source_close(source);
        return outcome;
    };
    const Outcome reference = run(false, false);
    const Outcome retired = run(true, false);
    const Outcome truncated = run(true, true);
    CHECK(reference.goals_per_episode > 10.0);
    CHECK_EQ(reference.terminals, 0);
    CHECK_EQ(reference.route_ends, 0u);
    CHECK(retired.goals_per_episode > 0.0 && retired.goals_per_episode <= 1.0);
    CHECK(retired.episodes > 2 * reference.episodes);
    CHECK(retired.terminals > 0);
    CHECK(retired.route_ends > retired.episodes / 2);
    CHECK_EQ(truncated.goals_per_episode, 0.0);
    CHECK(truncated.episodes > 2 * reference.episodes);
    CHECK_EQ(truncated.terminals, 0);
    CHECK(truncated.route_ends > truncated.episodes / 2);
    test::note(std::format("an ego standing 5 m before its route's end: {:.1f} goals per episode in {} episodes by "
                           "default, {:.2f} in {} when the route's end removes it, {:.2f} in {} when it truncates",
                           reference.goals_per_episode, reference.episodes, retired.goals_per_episode,
                           retired.episodes, truncated.goals_per_episode, truncated.episodes));
}

// The option reaches the sub-environments, and what it rejected comes back with the steps' counts: on a store of the
// small scenario and one whose ego starts with its box 5 cm over the road's edge, about half of the episodes start dead
// (mask 0) by default and none with the option.
TEST_CASE(valid_starts_only_reaches_the_sub_environments) {
    static const replay_test::Packed packed = [] {
        const spc::ScenarioBin on_road = replay_test::small_scenario();
        spc::ScenarioBin off_road = on_road;
        std::fill(off_road.agents[0].y.begin(), off_road.agents[0].y.end(), 3.05f);  // 2 m wide, the edge at y = 4
        return replay_test::pack("off_road_start_store", {spc::replay_map_only(on_road)}, {"small.bin"},
                                 {replay_test::Item{replay_test::subsampled(on_road), 0, "synthetic"},
                                  replay_test::Item{replay_test::subsampled(off_road), 0, "synthetic"}});
    }();
    struct Outcome {
        uint64_t episodes = 0, rejected = 0;
        int resets = 0, dead = 0;
    };
    const auto run = [&](bool valid_only) {
        spc::ReplaySettings starts = settings_of(packed.directory);
        starts.valid_starts_only = valid_only;
        spc::ReplaySource *source = spc::replay_source_open(self_play_config(kRows), starts);
        Rows rows(source->env_config);
        spc::TapeWorker *worker = spc::tape_worker_create(*source, 41, rows.view());
        spc::tape_worker_reset(*worker, std::nullopt);
        Outcome outcome;
        for (int step = 0; step < 400; ++step) {
            for (int row = 0; row < kRows; ++row) {
                SimTapeEpisode episode{};
                REQUIRE(sim_vec_env_tape_episode(worker->vec_env, row, &episode) == 0);
                if (episode.timestep != 0) continue;
                ++outcome.resets;
                outcome.dead += rows.masks[static_cast<size_t>(row)] == 0;
            }
            SimLogValues log{};
            SimTapeStats stats{};
            spc::tape_worker_step(*worker, &log, &stats);
            outcome.episodes += stats.episodes;
            outcome.rejected += stats.rejected_starts;
        }
        spc::tape_worker_destroy(worker);
        spc::replay_source_close(source);
        return outcome;
    };
    const Outcome every = run(false);
    CHECK(every.dead > every.resets / 4);
    CHECK_EQ(every.rejected, 0u);
    const Outcome valid = run(true);
    CHECK(valid.resets > kRows);
    CHECK_EQ(valid.dead, 0);
    CHECK(valid.rejected > valid.episodes / 4);
    test::note(std::format("half the store starts off the road: {} of {} episodes start dead by default; with the option "
                           "{} of {}, {} drawn and not played",
                           every.dead, every.resets, valid.dead, valid.resets, valid.rejected));
}

// Parking goals in log replay: with env.parking_goal_share the replay workers have a share of their own, 0 by default, which the
// goal-speed column of every ego shows (-1 a parking goal, 1 any speed); without it the share is not read and the column
// shows goal_speed. describe_replay_source names the rule.
TEST_CASE(the_replay_workers_have_a_parking_goal_share_of_their_own) {
    for (const bool parking_goals : {false, true}) {
        for (const double replay_share : {0.0, 1.0}) {
            SimEnvConfig self_play = self_play_config(kRows);
            if (parking_goals) self_play.parking_goal_share = SimOptionalDouble{true, 0.5};
            spc::ReplaySettings replay = settings();
            CHECK_EQ(replay.parking_goal_share, 0.0);
            replay.parking_goal_share = replay_share;
            spc::ReplaySource *source = spc::replay_source_open(self_play, replay);
            const std::string rule = std::format("; the last goal of a set counts at any speed, in {} % of the sets for a "
                                                 "standing ego only",
                                                 100.0 * replay_share);
            CHECK_EQ(spc::describe_replay_source(*source).ends_with(rule), parking_goals);
            Rows rows(source->env_config);
            spc::TapeWorker *worker = spc::tape_worker_create(*source, 43, rows.view());
            spc::tape_worker_reset(*worker, std::nullopt);
            const size_t row_floats = rows.observations.size() / static_cast<size_t>(kRows);
            const float expected = !parking_goals ? -0.7f : replay_share == 1.0 ? -1.0f : 1.0f;
            int wrong = 0;
            for (int step = 0; step < 150; ++step) {
                SimLogValues log{};
                SimTapeStats stats{};
                spc::tape_worker_step(*worker, &log, &stats);
                for (size_t row = 0; row < static_cast<size_t>(kRows); ++row) {
                    wrong += std::fabs(rows.observations[row * row_floats + 12] - expected) > 1e-5f;
                }
            }
            CHECK_EQ(wrong, 0);
            spc::tape_worker_destroy(worker);
            spc::replay_source_close(source);
        }
    }
}

// The option reaches the sub-environments: with a log of 30 m/s every ego's top speed (C_vel, the last of the style's
// columns, times 20 m/s) is 33 m/s and more, by default most are below it. describe_replay_source names the option.
TEST_CASE(top_speed_covers_log_reaches_the_sub_environments) {
    static const replay_test::Packed packed = [] {
        spc::ScenarioBin fast = replay_test::small_scenario();
        std::fill(fast.agents[0].vx.begin(), fast.agents[0].vx.end(), 30.0f);
        return replay_test::pack("fast_log_store", {spc::replay_map_only(fast)}, {"small.bin"},
                                 {replay_test::Item{replay_test::subsampled(fast), 0, "synthetic"}});
    }();
    for (const bool covers : {false, true}) {
        spc::ReplaySettings speeds = settings_of(packed.directory);
        speeds.top_speed_covers_log = covers;
        SimEnvConfig self_play = self_play_config(kRows);
        self_play.base_max_speed_mps = 20.0;
        self_play.conditioning_speed_scale = 2.0;
        self_play.reward_randomization = true;
        spc::ReplaySource *source = spc::replay_source_open(self_play, speeds);
        CHECK_EQ(spc::describe_replay_source(*source).find("top speed") != std::string::npos, covers);
        Rows rows(source->env_config);
        spc::TapeWorker *worker = spc::tape_worker_create(*source, 43, rows.view());
        const size_t row_floats = rows.observations.size() / static_cast<size_t>(kRows);
        int episodes = 0, too_slow = 0;
        for (uint64_t seed = 1; seed <= 8; ++seed) {
            spc::tape_worker_reset(*worker, seed);
            for (size_t row = 0; row < static_cast<size_t>(kRows); ++row, ++episodes) {
                too_slow += 20.0f * (1.25f + 0.75f * rows.observations[row * row_floats + 28]) < 33.0f - 1e-3f;
            }
        }
        spc::tape_worker_destroy(worker);
        spc::replay_source_close(source);
        CHECK(covers ? too_slow == 0 : too_slow > episodes / 2);
    }
}

// The goals' spacing reaches the sub-environments and only them: with every goal 40 m beyond the one before (the
// first 40 m beyond the ego) no two goals in a row of a reset lie further apart than 40 m, and some lie almost 40 m
// apart; with 150 m some lie further apart than 100 m. The self-play config keeps its own (20 to 200 m).
TEST_CASE(the_goal_spacing_reaches_the_sub_environments) {
    const auto goal_steps = [&](double spacing_m) {
        spc::ReplaySettings spaced = settings();
        spaced.min_goal_spacing = spacing_m;
        spaced.max_goal_spacing = spacing_m;
        const SimEnvConfig self_play = self_play_config(kRows);
        spc::ReplaySource *source = spc::replay_source_open(self_play, spaced);
        CHECK_EQ(source->env_config.min_goal_spacing, spacing_m);
        CHECK_EQ(source->env_config.max_goal_spacing, spacing_m);
        CHECK_EQ(self_play.min_goal_spacing, 20.0);
        CHECK_EQ(self_play.max_goal_spacing, 200.0);
        Rows rows(source->env_config);
        spc::TapeWorker *worker = spc::tape_worker_create(*source, 29, rows.view());
        std::vector<double> steps;  // the distances between two goals in a row, at the resets of 8 seeds
        for (uint64_t seed = 1; seed <= 8; ++seed) {
            spc::tape_worker_reset(*worker, seed);
            for (int row = 0; row < kRows; ++row) {
                SimTestAgentGoals goals{};
                sim_test_agent_goals(worker->vec_env, row, 0, &goals);
                for (int slot = goals.current_goal_idx + 1; slot < goals.goal_count; ++slot) {
                    steps.push_back(std::hypot(static_cast<double>(goals.x[slot] - goals.x[slot - 1]),
                                               static_cast<double>(goals.y[slot] - goals.y[slot - 1])));
                }
            }
        }
        spc::tape_worker_destroy(worker);
        spc::replay_source_close(source);
        REQUIRE(!steps.empty());
        std::sort(steps.begin(), steps.end());
        return steps;
    };
    const std::vector<double> near = goal_steps(40.0);
    CHECK(near.back() <= 40.0 + 0.05);  // a straight line is no longer than the route (float positions: 0.05 m)
    CHECK(near.back() > 35.0);
    const std::vector<double> far = goal_steps(150.0);
    CHECK(far.back() > 100.0);
    test::note(std::format("two goals in a row at a reset: {} pairs, at most {:.1f} m apart with 40 m, {} pairs, at "
                           "most {:.1f} m apart with 150 m",
                           near.size(), near.back(), far.size(), far.back()));
}

// The measurement hooks of the red-light audit (sim_api.h, sim_test_traffic_controls and sim_test_agent_lights):
// every traffic control of a scenario with valid types and states, the step before and the step, the ego's route, and
// no light latched at a reset.
TEST_CASE(the_red_light_hooks_show_a_scenarios_traffic_controls_and_the_egos_latch) {
    spc::ReplaySource *source = spc::replay_source_open(self_play_config(kRows), settings());
    Rows rows(source->env_config);
    spc::TapeWorker *worker = spc::tape_worker_create(*source, 31, rows.view());
    spc::tape_worker_reset(*worker, std::nullopt);
    std::vector<SimTestTrafficControl> controls(1024);
    int with_controls = 0;
    for (int step = 0; step < 3; ++step) {
        for (int row = 0; row < kRows; ++row) {
            SimReplayScenario scenario{};
            sim_vec_env_replay_scenario(worker->vec_env, row, &scenario);
            const int count = sim_test_traffic_controls(worker->vec_env, row, controls.data(),
                                                        static_cast<int>(controls.size()));
            CHECK_EQ(count, scenario.num_traffic_elements);
            with_controls += count > 0;
            for (int i = 0; i < std::min(count, static_cast<int>(controls.size())); ++i) {
                const SimTestTrafficControl &control = controls[static_cast<size_t>(i)];
                CHECK(control.type >= 0 && control.type <= 3);
                CHECK(control.state >= -1 && control.state <= 4);
                CHECK(control.previous_state >= -1 && control.previous_state <= 4);
                CHECK(control.controlled_lane_count >= 0);
                if (step == 0) CHECK_EQ(control.previous_state, -1);  // no step before the first
            }
            SimTestAgentLights lights{};
            sim_test_agent_lights(worker->vec_env, row, 0, &lights);
            CHECK_EQ(lights.timestep, step);
            CHECK(lights.route_length > 0);  // a replayed ego drives along its logged route
            if (step == 0) CHECK_EQ(lights.red_light_latched_idx, -1);
            CHECK(lights.red_light_latched_idx >= -1 && lights.red_light_latched_idx < count);
        }
        SimLogValues log{};
        SimTapeStats stats{};
        spc::tape_worker_step(*worker, &log, &stats);
    }
    CHECK(with_controls > 0);  // the NuRec scenes have traffic controls
    spc::tape_worker_destroy(worker);
    spc::replay_source_close(source);
}

// The red-light rule by lane (ReplaySettings::red_light_rule, sim/fast_step.h "Red lights by lane") against the
// reference's, on the intersection of replay_store_test_util.hpp with the ego replaying its log: the share of its
// episodes that end with a red-light violation. By line every red light whose line, extended by 15 m, the footprint
// crosses counts: another movement's on the ego's line, the neighbouring lane's, the ego stopping over its line. By lane
// a light counts when the ego's centre passes its line, on it or beside it, and the ego drives on along a way that was
// red: at once when no way on from its lane is open, else by the way it takes. So the cases come in groups:
// - the ego's own way: on red, on green, the other way of its line or the neighbouring lane's on red, only stopping
//   over the line, crossing a red way inside the junction (the first version of the rule counted that: the lane
//   association names the crossed lane);
// - the lights' order in the scenario and the place of their lines, which must not matter: the second version judged
//   only the first light it met, and counted nothing in the cases where the ego's own red light comes behind the
//   neighbouring lane's;
// - ways around the line, which the second version let pass: cutting the corner so that no connector fits, changing
//   over to a red connector past the line, also without ever being on it, around the line through the oncoming lane,
//   and starting with the front already over it;
// - the recorded lights' times: no yellow after green, a red that is only noise, the last second of red.
// by_line -1: not played by line (the reference ends an episode at its reset, uncounted and masked, when the ego starts
// over a red line). Every episode is a real one: by lane without the latch's fresh mark (sim/fast_step.h) the one that
// starts in the junction would end at its reset. By lane once more with the reference's functions, which scan the lights
// without the step's lists.
TEST_CASE(the_red_light_rule_by_lane_counts_driving_on_along_a_red_way) {
    using replay_test::IntersectionEgo;
    struct Case {
        const char *name;
        IntersectionEgo kind;
        int straight, left, neighbour;
        double by_line, by_lane;
        replay_test::IntersectionOptions options{};
        double latest = 1e9;  // the mean length of the episodes by lane, in steps of 0.3 s: when the light counts
    };
    constexpr int red = 1, green = 3;
    const Case cases[] = {
        {"straight on red", IntersectionEgo::straight, red, red, red, 1, 1},
        {"straight on green", IntersectionEgo::straight, green, green, green, 0, 0},
        {"straight on green beside the red left arrow of its line", IntersectionEgo::straight, green, red, green, 1, 0},
        {"left on the red arrow beside the green straight light", IntersectionEgo::left, green, red, green, 1, 1},
        {"straight on green beside the neighbouring lane's red light", IntersectionEgo::straight, green, green, red, 1, 0},
        {"straight on red, its light controlling the approach lane", IntersectionEgo::straight, red, green, green, 1, 1,
         {.approach_light = true}},
        {"stopping with its front 1 m over the line on red", IntersectionEgo::stops, red, red, red, 1, 0},
        {"the same, its light controlling the approach lane", IntersectionEgo::stops, red, red, red, 1, 0,
         {.approach_light = true}},
        {"left on green, cutting across the neighbouring lane's connector while its light is red",
         IntersectionEgo::cuts_left, green, green, red, 1, 0},
        {"starting 10 m past the line on red", IntersectionEgo::inside, red, red, red, 0, 0},
        // the ego's first frame past the two connectors' common end is 2.1 m past it
        {"through on green from another approach, into the lane that a red connector leads to", IntersectionEgo::straight,
         green, green, red, 1, 0, {.neighbour_merges = true, .speed = 9.0f}},

        {"straight on red, the neighbouring lane's red light first in the list", IntersectionEgo::straight, red, red, red,
         1, 1, {.neighbour_lights_first = 1}},
        {"the same on a lane that leads straight on only", IntersectionEgo::straight, red, red, red, 1, 1,
         {.only_straight = true, .neighbour_lights_first = 1}},
        {"straight on red, the neighbouring lane's red line 3 m before its own", IntersectionEgo::straight, red, red, red,
         1, 1, {.neighbour_line_x = 97.0f}},
        {"straight on red behind 20 red lights of the neighbouring lane", IntersectionEgo::straight, red, red, red, 1, 1,
         {.neighbour_lights_first = 20}},
        {"straight on green, the neighbouring lane's red light first in the list", IntersectionEgo::straight, green, green,
         red, 1, 0, {.neighbour_lights_first = 1}},
        {"straight on red, at the line half way to the neighbouring lane", IntersectionEgo::drifts, red, red, red, 1, 1,
         {.neighbour_lights_first = 1, .neighbour_split_x = 95.0f, .neighbour_y = 3.0f}},
        {"straight on green, at the line half way to the neighbouring lane, whose light is red", IntersectionEgo::drifts,
         green, green, red, 1, 0, {.neighbour_split_x = 95.0f, .neighbour_y = 3.0f}},

        {"cutting the corner to the left, fitting no connector, both on red", IntersectionEgo::cuts_early, red, red, green,
         1, 1},
        {"the same, left on red and straight on green", IntersectionEgo::cuts_early, green, red, green, 1, 1},
        {"the same, left on green and straight on red", IntersectionEgo::cuts_early, red, green, green, 1, 0},
        {"the same, left turning red when the ego is 10 m past the line", IntersectionEgo::cuts_early, red, green, green, 1,
         0, {.left_red_from_frame = 50}},
        // on that connector from x = 112 m on (step 18), at its end at 130 m (step 25)
        {"past the line on green, then over to the neighbouring lane's connector, whose light is red",
         IntersectionEgo::joins_neighbour, green, green, red, 1, 1, {}, 20},
        {"the same with that light on green", IntersectionEgo::joins_neighbour, red, green, green, 1, 0},
        {"past the line on green, then 2 m beyond the neighbouring lane's connector, whose light is red",
         IntersectionEgo::beyond_neighbour, green, green, red, 1, 1},
        // past the line at step 13
        {"straight on red, around the line through the oncoming lane", IntersectionEgo::around, red, red, red, 1, 1,
         {.neighbour_oncoming = true}, 14},
        {"the same, left on green", IntersectionEgo::around, red, green, red, 1, 1, {.neighbour_oncoming = true}},
        {"the same, straight on green and left on red", IntersectionEgo::around, green, red, red, 1, 0,
         {.neighbour_oncoming = true}},
        {"starting with its front over the line, then straight on red", IntersectionEgo::starts_over, red, red, red, -1, 1},
        {"the same, its light on green from 2 s on", IntersectionEgo::starts_over, red, red, red, -1, 0,
         {.straight_changes_at_frame = 20, .straight_then = green}},
        // 9 m a step, more than the 5.8 m that the footprint is long: by line some episodes miss the line
        {"straight on red at 30 m/s", IntersectionEgo::straight, red, red, red, -1, 1, {.speed = 30.0f}},

        // the ego's centre passes the line after 3.75 s
        {"straight, its light red from 3 s on", IntersectionEgo::straight, green, green, green, 1, 0,
         {.straight_changes_at_frame = 30}},
        {"straight, its light red from 1 s on", IntersectionEgo::straight, green, red, red, 1, 1,
         {.straight_changes_at_frame = 10}},
        {"straight on red that ends after 4.5 s", IntersectionEgo::straight, red, red, red, 1, 0,
         {.straight_changes_at_frame = 45, .straight_then = green}},
        {"straight on red that ends after 5.5 s", IntersectionEgo::straight, red, red, red, 1, 1,
         {.straight_changes_at_frame = 55, .straight_then = green}},
    };
    const int rate_key = log_key("red_light_violation_rate");
    const int length_key = log_key("episode_length");
    int index = 0;
    for (const Case &c : cases) {
        const spc::ScenarioBin scenario =
            replay_test::intersection_scenario(c.kind, c.straight, c.left, c.neighbour, c.options);
        const replay_test::Packed packed = replay_test::pack(
            std::format("intersection_{}", index++), {spc::replay_map_only(scenario)}, {"intersection.bin"},
            {replay_test::Item{replay_test::subsampled(scenario), 0, "synthetic"}});
        constexpr std::array<std::pair<int, bool>, 3> runs = {{{SIM_RED_LIGHT_RULE_LINES, false},
                                                               {SIM_RED_LIGHT_RULE_LANES, false},
                                                               {SIM_RED_LIGHT_RULE_LANES, true}}};
        for (const auto &[rule, reference_functions] : runs) {
            if (rule == SIM_RED_LIGHT_RULE_LINES && c.by_line < 0) continue;
            spc::ReplaySettings replay = settings_of(packed.directory);
            replay.retire_at_route_end = true;
            replay.ego_follows_log = true;
            replay.red_light_rule = rule;
            spc::ReplaySource *source = spc::replay_source_open(self_play_config(kRows), replay);
            Rows rows(source->env_config);
            spc::TapeWorker *worker = spc::tape_worker_create(*source, 37, rows.view(), nullptr, reference_functions);
            CHECK_EQ(sim_vec_env_fast_paths_active(worker->vec_env), reference_functions ? 0 : 1);
            spc::tape_worker_reset(*worker, std::nullopt);
            double sum = 0.0, length_sum = 0.0;
            int logs = 0;
            bool on_crossed_lane = false;  // cuts_left: the association names lane 6 (light 2's) past light 2's line
            for (int step = 0; step < 140; ++step) {
                SimLogValues log{};
                SimTapeStats stats{};
                if (spc::tape_worker_step(*worker, &log, &stats)) {
                    sum += static_cast<double>(log.values[rate_key]);
                    length_sum += static_cast<double>(log.values[length_key]);
                    ++logs;
                }
                SimTestAgentLights lights{};
                SimTestRedLightRelation neighbour{};
                sim_test_agent_lights(worker->vec_env, 0, 0, &lights);
                sim_test_red_light_relation(worker->vec_env, 0, 0, 2, &neighbour);
                on_crossed_lane |= lights.current_lane_idx == 6 && neighbour.on && neighbour.past && neighbour.near;
            }
            spc::tape_worker_destroy(worker);
            spc::replay_source_close(source);
            REQUIRE(logs > 0);
            // the case the rule's first version counted: the ego on the red light's movement lane past its line, only
            // because it crosses that lane (its heading is 60 degrees off it); by line the ego stops at the line before
            if (c.kind == IntersectionEgo::cuts_left && rule == SIM_RED_LIGHT_RULE_LANES) CHECK(on_crossed_lane);
            const double rate = sum / logs;
            const double expected = rule == SIM_RED_LIGHT_RULE_LANES ? c.by_lane : c.by_line;
            if (rate != expected) {
                test::note(std::format("{}, {}{}: red-light share {} (expected {})", c.name,
                                       rule == SIM_RED_LIGHT_RULE_LANES ? "by lane" : "by line",
                                       reference_functions ? ", the reference's functions" : "", rate, expected));
            }
            CHECK_EQ(rate, expected);
            // at 8 m/s the ego reaches the line after about 10 steps; no episode ends at its reset
            const double shortest = 5.0 * 8.0 / static_cast<double>(c.options.speed);
            if (!(length_sum / logs > shortest)) test::note(std::format("{}: episodes of {} steps", c.name, length_sum / logs));
            CHECK(length_sum / logs > shortest);
            if (rule == SIM_RED_LIGHT_RULE_LANES && !(length_sum / logs <= c.latest)) {
                test::note(std::format("{}: counted at step {} in the mean", c.name, length_sum / logs));
            }
            if (rule == SIM_RED_LIGHT_RULE_LANES) CHECK(length_sum / logs <= c.latest);
        }
    }
}

// ego_follows_log reaches the sub-environments: the ego replays its log, so the actions change nothing (without the
// option they change everything).
TEST_CASE(ego_follows_log_reaches_the_sub_environments) {
    const auto run = [&](bool follow, bool random) {
        spc::ReplaySettings logged = settings();
        logged.ego_follows_log = follow;
        spc::ReplaySource *source = spc::replay_source_open(self_play_config(kRows), logged);
        Rows rows(source->env_config);
        spc::TapeWorker *worker = spc::tape_worker_create(*source, 23, rows.view());
        spc::tape_worker_reset(*worker, std::nullopt);
        std::mt19937 stream(3);
        std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
        std::vector<float> seen;
        for (int step = 0; step < 40; ++step) {
            for (float &action : rows.actions) action = random ? uniform(stream) : 0.0f;
            SimLogValues log{};
            SimTapeStats stats{};
            spc::tape_worker_step(*worker, &log, &stats);
            seen.insert(seen.end(), rows.rewards.begin(), rows.rewards.end());
        }
        seen.insert(seen.end(), rows.observations.begin(), rows.observations.end());
        spc::tape_worker_destroy(worker);
        spc::replay_source_close(source);
        return seen;
    };
    CHECK(run(true, false) == run(true, true));
    CHECK(run(false, false) != run(false, true));
}

TEST_CASE(a_source_describes_itself_and_refuses_what_is_not_a_store_for_the_config) {
    const int live_maps = sim_map_cache_live_count();
    const std::string path = training_store().store_path;
    spc::ReplaySource *source = spc::replay_source_open(self_play_config(kRows), settings());
    CHECK_EQ(sim_map_cache_live_count(), live_maps + 5);
    CHECK_EQ(spc::describe_replay_source(*source),
             std::format("store {}: 6 scenarios on 5 maps; episodes: nurec 66.7 % (4 scenarios), synthetic 33.3 % (2 "
                         "scenarios); 66 steps of 0.3 s; the goal at a route's end: given "
                         "again (the reference); starts: every one (the reference); goals 20 to 200 m apart; red "
                         "lights: by line (the reference)",
                         path));
    // the open mapped every page of the store: no step of a worker takes a page fault for a tape
    CHECK_EQ(replay_test::faults_reading_every_page(source->store), 0u);
    CHECK(source->store_seconds > 0.0);
    CHECK(source->maps_seconds > 0.0);
    CHECK_EQ(spc::describe_replay_source_load(*source),
             std::format("the store's {:.2f} GB mapped in {:.1f} s, its 5 maps loaded in {:.1f} s",
                         1e-9 * static_cast<double>(sim_replay_store_header(source->store)->file_bytes),
                         source->store_seconds, source->maps_seconds));
    spc::replay_source_close(source);
    CHECK_EQ(sim_map_cache_live_count(), live_maps);
    spc::ReplaySettings both = settings("nurec=0.9,synthetic=0.1");
    both.retire_at_route_end = true;
    both.valid_starts_only = true;
    both.min_goal_spacing = 35.0;
    both.max_goal_spacing = 350.0;
    both.red_light_rule = SIM_RED_LIGHT_RULE_LANES;
    source = spc::replay_source_open(self_play_config(kRows), both);
    CHECK_EQ(spc::describe_replay_source(*source),
             std::format("store {}: 6 scenarios on 5 maps; episodes: nurec 90.0 % (4 scenarios), synthetic 10.0 % (2 "
                         "scenarios); 66 steps of 0.3 s; the goal at a route's end: ends the episode; starts: on the road "
                         "only; goals 35 to 350 m apart; "
                         "red lights: by lane",
                         path));
    spc::replay_source_close(source);
    both.truncate_at_route_end = true;
    source = spc::replay_source_open(self_play_config(kRows), both);
    CHECK(contains(spc::describe_replay_source(*source),
                   "; the goal at a route's end: ends the episode as the log's end does, unpaid; starts: "));
    spc::replay_source_close(source);
    spc::replay_source_close(nullptr);

    const auto open_refusal = [&](const SimEnvConfig &config, const spc::ReplaySettings &with) {
        const std::string message = refusal([&] { spc::replay_source_close(spc::replay_source_open(config, with)); });
        CHECK(!message.empty());
        CHECK_EQ(sim_map_cache_live_count(), live_maps);  // nothing stays loaded after a refusal
        return message;
    };
    CHECK(contains(open_refusal(self_play_config(kRows), spc::ReplaySettings{}), "needs the directory"));
    CHECK(contains(open_refusal(self_play_config(kRows), settings_of("  ")), "needs the directory"));
    const std::string empty_directory = replay_test::fresh_directory("no_store");
    CHECK(contains(open_refusal(self_play_config(kRows), settings_of(empty_directory)),
                   "log-replay store: "));
    CHECK(contains(open_refusal(self_play_config(kRows), settings("nurec=1")), "has no weight"));
    // a goal spacing that is no range, also with self-play's other end (max 200 m)
    spc::ReplaySettings no_range = settings();
    no_range.min_goal_spacing = 300.0;
    CHECK(contains(open_refusal(self_play_config(kRows), no_range), "goal spacing from 300 to 200 m is no range"));
    no_range.max_goal_spacing = 0.0;
    no_range.min_goal_spacing = 0.0;
    CHECK(contains(open_refusal(self_play_config(kRows), no_range), "goal spacing from 0 to 0 m is no range"));
    spc::ReplaySettings no_rule = settings();
    no_rule.red_light_rule = 7;
    CHECK(contains(open_refusal(self_play_config(kRows), no_rule), "unknown red-light rule 7"));
    // a store without its maps
    const std::string store_only = replay_test::fresh_directory("store_only");
    std::filesystem::copy_file(path, store_only + "/store.bin");
    CHECK(contains(open_refusal(self_play_config(kRows), settings_of(store_only)),
                   "cannot be read"));
    // a self-play config the tapes do not fit: another step
    SimEnvConfig other_step = self_play_config(kRows);
    other_step.dt = 0.1;
    CHECK(contains(open_refusal(other_step, settings()), "between two frames"));
}
