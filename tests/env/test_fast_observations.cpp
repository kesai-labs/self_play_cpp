// The simulator's fast paths (sim/fast_observations.h, sim/fast_step.h) against the reference's functions: two
// workers with the same config, seed and actions, one running the fast paths and one the reference's own functions
// (drive_worker_create's reference_observations), must agree on every byte of every buffer after every reset and
// step. The replaced code also draws random numbers (partner blindness, road dropout) and moves, stops and counts down
// per-agent state, so a difference would also show up later in rewards, terminals and the next episodes. Every
// comparison first checks that the fast worker really runs every fast path (sim_vec_env_fast_paths_active).
//
// The configs are chosen to reach every branch of the replaced code: lists that end before the slots are full and
// lists that fill them, road dropout on and off, the neighbour cache on and off, partners split into pieces, more
// partners in range than slots, blind agents, resampling onto other maps, collisions and offroad driving that do not
// stop the agents, steps long enough to leave the lane query window, and maps of the 128-map training set.
#include "env/drive_worker.hpp"
#include "tests/harness/test_harness.hpp"

#include <cstring>
#include <limits>
#include <print>
#include <random>

namespace {

std::string carla_dir() {
    return std::string(SPC_REFERENCE_ROOT) + "/opengigaflow/resources/carla";
}

// One worker's buffers.
struct Buffers {
    std::vector<float> observations, actions, rewards;
    std::vector<unsigned char> terminals, truncations, masks;

    explicit Buffers(const SimEnvConfig &config) {
        size_t rows = static_cast<size_t>(config.num_agents);
        observations.assign(rows * static_cast<size_t>(spc::observation_layout(config).row_float_count), 0.0f);
        actions.assign(rows * 2, 0.0f);
        rewards.assign(rows, 0.0f);
        terminals.assign(rows, 0);
        truncations.assign(rows, 0);
        masks.assign(rows, 1);
    }
    SimAgentBuffers view() {
        return SimAgentBuffers{observations.data(), actions.data(), rewards.data(), terminals.data(), truncations.data(),
                               masks.data()};
    }
};

// 96 agents on the 8 CARLA towns of the reference checkout, new maps every 150 steps, short episodes.
SimEnvConfig base_config() {
    SimEnvConfig config{};
    std::snprintf(config.map_dir, sizeof config.map_dir, "%s", carla_dir().c_str());
    config.num_maps = 8;
    config.num_agents = 96;
    config.max_agents_per_env = 40;
    config.scenario_length = 200;
    config.resample_frequency = 150;
    config.preload_map_cache = false;
    return config;
}

// The pool's path: float16 transport, where a worker steps its sub-environments one at a time into a shared
// scratch (sim_vec_env_step_one / _reset_one) and publishes halves. Returns the number of steps after which the
// two workers' float16 observations or any other buffer differed.
int differing_steps_with_float16_transport(const SimEnvConfig &config, uint64_t seed, int step_count) {
    const std::vector<std::string> maps = spc::list_map_files(config);
    Buffers fast_buffers(config), reference_buffers(config);
    std::vector<uint16_t> fast_halves(fast_buffers.observations.size(), 0), reference_halves(fast_halves.size(), 0);
    SimAgentBuffers fast_view = fast_buffers.view(), reference_view = reference_buffers.view();
    fast_view.observations = nullptr;
    reference_view.observations = nullptr;
    spc::DriveWorker *fast = spc::drive_worker_create(config, maps, seed, std::nullopt, fast_view, fast_halves.data());
    spc::DriveWorker *reference =
        spc::drive_worker_create(config, maps, seed, std::nullopt, reference_view, reference_halves.data(), true);
    int differing = 0;
    int64_t nonzero = 0;
    auto compare = [&] {
        const bool same = fast_halves == reference_halves && fast_buffers.rewards == reference_buffers.rewards
                          && fast_buffers.terminals == reference_buffers.terminals
                          && fast_buffers.truncations == reference_buffers.truncations
                          && fast_buffers.masks == reference_buffers.masks;
        differing += same ? 0 : 1;
        for (uint16_t half : fast_halves) nonzero += half != 0;
    };
    spc::drive_worker_reset(*fast, seed);
    spc::drive_worker_reset(*reference, seed);
    CHECK_EQ(sim_vec_env_fast_paths_active(fast->vec_env), 1);
    CHECK_EQ(sim_vec_env_fast_paths_active(reference->vec_env), 0);
    compare();
    std::mt19937 generator(static_cast<uint32_t>(seed) + 17u);
    std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
    SimLogValues log;
    for (int step = 1; step <= step_count; ++step) {
        for (size_t idx = 0; idx < fast_buffers.actions.size(); ++idx) {
            fast_buffers.actions[idx] = uniform(generator);
            reference_buffers.actions[idx] = fast_buffers.actions[idx];
        }
        spc::drive_worker_step(*fast, &log);
        spc::drive_worker_step(*reference, &log);
        compare();
    }
    spc::drive_worker_destroy(fast);
    spc::drive_worker_destroy(reference);
    CHECK(nonzero > static_cast<int64_t>(fast_halves.size()));  // the halves were written
    return differing;
}

struct Comparison {
    int steps = 0;
    int64_t differing_steps = 0;      // steps after which any buffer differed
    int64_t observation_values = 0;   // observation values compared
    int64_t nonzero_values = 0;       // of them not zero: the comparison is not of empty rows
    int logs = 0;                     // env logs compared
    std::string first_difference;
};

// Steps a fast and a reference worker side by side with the same random actions.
Comparison compare_workers(const SimEnvConfig &config, uint64_t seed, int step_count) {
    const std::vector<std::string> maps = spc::list_map_files(config);
    Buffers fast_buffers(config), reference_buffers(config);
    spc::DriveWorker *fast = spc::drive_worker_create(config, maps, seed, std::nullopt, fast_buffers.view());
    spc::DriveWorker *reference =
        spc::drive_worker_create(config, maps, seed, std::nullopt, reference_buffers.view(), nullptr, true);
    Comparison comparison;
    int inactive_steps = 0; // steps the fast worker took without every fast path (resampling builds new vec envs)
    auto compare = [&](int step) {
        inactive_steps += sim_vec_env_fast_paths_active(fast->vec_env) == 1 ? 0 : 1;
        inactive_steps += sim_vec_env_fast_paths_active(reference->vec_env) == 0 ? 0 : 1;
        const char *differing = nullptr;
        auto same = [](const auto &a, const auto &b) {
            return std::memcmp(a.data(), b.data(), a.size() * sizeof(a[0])) == 0;
        };
        if (!same(fast_buffers.observations, reference_buffers.observations)) differing = "observations";
        else if (!same(fast_buffers.rewards, reference_buffers.rewards)) differing = "rewards";
        else if (!same(fast_buffers.terminals, reference_buffers.terminals)) differing = "terminals";
        else if (!same(fast_buffers.truncations, reference_buffers.truncations)) differing = "truncations";
        else if (!same(fast_buffers.masks, reference_buffers.masks)) differing = "masks";
        if (differing != nullptr) {
            if (comparison.differing_steps == 0) {
                comparison.first_difference = std::format("{} differ after step {}", differing, step);
                if (std::string_view(differing) == "observations") {
                    const size_t row_floats = fast_buffers.observations.size() / static_cast<size_t>(config.num_agents);
                    for (size_t value = 0; value < fast_buffers.observations.size(); ++value) {
                        if (std::memcmp(&fast_buffers.observations[value], &reference_buffers.observations[value],
                                        sizeof(float)) != 0) {
                            comparison.first_difference += std::format(
                                ": agent row {}, column {}: {} against the reference's {}", value / row_floats,
                                value % row_floats, fast_buffers.observations[value],
                                reference_buffers.observations[value]);
                            break;
                        }
                    }
                }
            }
            ++comparison.differing_steps;
        }
        comparison.observation_values += static_cast<int64_t>(fast_buffers.observations.size());
        for (float value : fast_buffers.observations) comparison.nonzero_values += value != 0.0f;
    };
    spc::drive_worker_reset(*fast, seed);
    spc::drive_worker_reset(*reference, seed);
    compare(0);
    std::mt19937 generator(static_cast<uint32_t>(seed) + 17u);
    std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
    SimLogValues fast_log, reference_log;
    for (int step = 1; step <= step_count; ++step) {
        for (size_t idx = 0; idx < fast_buffers.actions.size(); ++idx) {
            fast_buffers.actions[idx] = uniform(generator);
            reference_buffers.actions[idx] = fast_buffers.actions[idx];
        }
        const bool fast_logged = spc::drive_worker_step(*fast, &fast_log);
        const bool reference_logged = spc::drive_worker_step(*reference, &reference_log);
        compare(step);
        if (fast_logged != reference_logged
            || (fast_logged && std::memcmp(&fast_log, &reference_log, sizeof fast_log) != 0)) {
            if (comparison.differing_steps == 0) comparison.first_difference = std::format("logs differ at step {}", step);
            ++comparison.differing_steps;
        }
        comparison.logs += fast_logged ? 1 : 0;
    }
    comparison.steps = step_count;
    CHECK_EQ(inactive_steps, 0);
    spc::drive_worker_destroy(fast);
    spc::drive_worker_destroy(reference);
    return comparison;
}

void check_identical(const SimEnvConfig &config, uint64_t seed, int step_count, const char *what) {
    Comparison comparison = compare_workers(config, seed, step_count);
    std::println("{}: {} steps, {} observation values compared ({:.0f} % non-zero), {} env logs{}{}", what,
                 comparison.steps, comparison.observation_values,
                 100.0 * static_cast<double>(comparison.nonzero_values)
                     / static_cast<double>(comparison.observation_values),
                 comparison.logs, comparison.first_difference.empty() ? "" : "; ", comparison.first_difference);
    CHECK_EQ(comparison.differing_steps, 0);
    // the rows are not empty: at least a tenth of the values is set
    CHECK(comparison.nonzero_values * 10 > comparison.observation_values);
}

}  // namespace

TEST_CASE(this_machine_runs_the_avx512_versions) {
    // Every machine of this project has AVX-512. Without it both workers of the cases below run the reference's
    // functions and the comparisons prove nothing, so say so loudly.
    CHECK_EQ(sim_fast_observations_available(), 1);
}

TEST_CASE(the_vector_partner_selection_leaves_the_arrays_of_the_references_loop) {
    // Distances drawn from a handful of values, so that nearly every minimum is tied several times (in a
    // simulation exact ties are rare, and the order among equal distances decides which partner gets which row),
    // with infinities, at every list length around the vector width and for more and fewer slots than candidates.
    REQUIRE(sim_fast_observations_available() == 1);
    std::mt19937 generator(11);
    const float values[] = {0.0f, 0.25f, 0.25f, 1.0f, 2.5f, 2.5f, 7.0f, 1e30f, std::numeric_limits<float>::infinity()};
    std::uniform_real_distribution<float> uniform(0.0f, 40000.0f);
    int cases = 0, swaps_seen = 0, one_pass_done = 0, one_pass_declined = 0;
    for (int count = 0; count <= 150; count += count < 70 ? 1 : 13) {
        for (int to_write : {0, 1, 2, 15, 16, 17, 20, 32, 33, 70}) {
            if (to_write > count) continue;
            for (int repeat = 0; repeat < 8; ++repeat) {
                // repeat 0: all equal; 1: strictly increasing; 2: strictly decreasing; 3, 4: random with ties;
                // 5 to 7: random distances as a simulation has them (no two equal, almost surely)
                std::vector<float> distance(static_cast<size_t>(count) + 16), dz(distance.size());
                std::vector<int> index(distance.size());
                for (int j = 0; j < count; ++j) {
                    size_t slot = static_cast<size_t>(j);
                    if (repeat == 0) distance[slot] = 3.0f;
                    else if (repeat == 1) distance[slot] = static_cast<float>(j);
                    else if (repeat == 2) distance[slot] = static_cast<float>(count - j);
                    else if (repeat <= 4) distance[slot] = values[generator() % (repeat == 3 ? 3 : std::size(values))];
                    else distance[slot] = uniform(generator);
                    dz[slot] = static_cast<float>(j) * 0.5f - 3.0f;
                    index[slot] = 1000 + j;
                }
                const std::vector<float> original_distance = distance, original_dz = dz;
                const std::vector<int> original_index = index;
                std::vector<float> reference_distance = distance, reference_dz = dz;
                std::vector<int> reference_index = index;
                sim_test_select_nearest_partners(reference_distance.data(), reference_dz.data(),
                                                 reference_index.data(), count, to_write, 0);
                // the one-pass version: the reference's first to_write entries, or it declines and changes nothing
                std::vector<float> sorted_distance = distance, sorted_dz = dz;
                std::vector<int> sorted_index = index;
                const int done = sim_test_select_nearest_partners(sorted_distance.data(), sorted_dz.data(),
                                                                  sorted_index.data(), count, to_write, 2);
                bool one_pass_right = true;
                if (done) {
                    for (size_t j = 0; j < static_cast<size_t>(to_write); ++j) {
                        one_pass_right = one_pass_right
                                         && std::memcmp(&sorted_distance[j], &reference_distance[j], sizeof(float)) == 0
                                         && sorted_dz[j] == reference_dz[j] && sorted_index[j] == reference_index[j];
                    }
                    ++one_pass_done;
                } else {
                    one_pass_right = sorted_distance == original_distance && sorted_dz == original_dz
                                     && sorted_index == original_index;
                    ++one_pass_declined;
                }
                if (!one_pass_right) std::println("one pass: count {} to_write {} repeat {} is wrong", count, to_write, repeat);
                CHECK(one_pass_right);
                // lists of distinct distances must not be declined (to_write of at most 32)
                if (repeat == 1 || repeat == 2) CHECK_EQ(done, to_write <= 32 ? 1 : 0);
                sim_test_select_nearest_partners(distance.data(), dz.data(), index.data(), count, to_write, 1);
                bool same = true;
                for (size_t j = 0; j < static_cast<size_t>(count); ++j) {
                    same = same && std::memcmp(&distance[j], &reference_distance[j], sizeof(float)) == 0
                           && dz[j] == reference_dz[j] && index[j] == reference_index[j];
                    swaps_seen += index[j] != 1000 + static_cast<int>(j);
                }
                if (!same) std::println("count {} to_write {} repeat {} differs", count, to_write, repeat);
                CHECK(same);
                // and it is a selection: the front is ascending
                for (int j = 1; j < to_write; ++j) {
                    CHECK(reference_distance[static_cast<size_t>(j - 1)] <= reference_distance[static_cast<size_t>(j)]);
                }
                ++cases;
            }
        }
    }
    std::println("{} selections compared, {} entries moved; the one-pass version did {} and declined {}", cases,
                 swaps_seen, one_pass_done, one_pass_declined);
    CHECK(swaps_seen > 1000);
    CHECK(one_pass_done > 1000);
    CHECK(one_pass_declined > 1000);
}

TEST_CASE(default_config_observations_equal_the_references) {
    // YAML defaults: 70 lane and 50 boundary rows found, half of them kept by the road dropout; blind partners
    check_identical(base_config(), 1, 700, "defaults");
    check_identical(base_config(), 2, 300, "defaults, another seed");
}

TEST_CASE(full_slots_without_dropout_equal_the_references) {
    // No dropout: the rows go straight to the observation and the scan stops at the slot count. Few slots, so
    // that every list is cut short and there are more partners in range than slots.
    SimEnvConfig config = base_config();
    config.obs_dropout_lane = 0.0;
    config.obs_dropout_boundary = 0.0;
    config.obs_slots_lane_n = 9;
    config.obs_slots_boundary_n = 5;
    config.obs_slots_partners_n = 3;
    check_identical(config, 3, 500, "few slots, no dropout");
}

TEST_CASE(short_ranges_equal_the_references) {
    // Short ranges: most candidates are rejected and most lists end before the slots are full.
    SimEnvConfig config = base_config();
    config.obs_range_road_front_m = 25.0;
    config.obs_range_road_behind_m = 4.0;
    config.obs_range_road_side_m = 6.0;
    config.obs_range_partner_m = 12.0;
    check_identical(config, 4, 500, "short ranges");
}

TEST_CASE(split_partners_and_always_blind_agents_equal_the_references) {
    // Long partners are written as several rows; every agent can go blind and draws for it at every step.
    SimEnvConfig config = base_config();
    config.obs_partner_split_length_m = 1.5;
    config.partner_blindness_prob = 1.0;
    config.partner_blindness_prob_min = 1.0;
    config.partner_blindness_trigger_prob = 0.2;
    config.partner_blindness_duration_seconds = 0.5;
    check_identical(config, 5, 500, "split partners, blind agents");
}

TEST_CASE(without_the_neighbor_cache_equal_the_references) {
    // The road rows then come from the reference's function in both workers; the partner rows do not.
    SimEnvConfig config = base_config();
    config.use_neighbor_cache = false;
    check_identical(config, 6, 300, "no neighbour cache");
}

TEST_CASE(float16_transport_equals_the_references) {
    // what the env pool runs: one sub-environment at a time through the shared scratch
    CHECK_EQ(differing_steps_with_float16_transport(base_config(), 8, 400), 0);
}

TEST_CASE(more_partner_slots_than_the_one_pass_selection_holds_equal_the_references) {
    // 40 slots: the one-pass selection declines (its buffer has 32 lanes) and the vector selection with the
    // reference's swaps runs inside a simulation, not only on the synthetic lists above
    SimEnvConfig config = base_config();
    config.num_agents = 150;
    config.min_agents_per_env = 150;
    config.max_agents_per_env = 150;
    config.obs_slots_partners_n = 40;
    check_identical(config, 9, 250, "40 partner slots");
}

TEST_CASE(without_any_slots_equal_the_references) {
    // no partner, lane or boundary slots: the scans' zero-slot branches (the reference's loop still takes one
    // candidate from the list before it sees that no row fits)
    SimEnvConfig config = base_config();
    config.obs_slots_partners_n = 0;
    config.obs_slots_lane_n = 0;
    config.obs_slots_boundary_n = 0;
    char error[SIM_ERROR_CAPACITY] = {};
    if (sim_validate_env_config(&config, error, sizeof error) != 0) {
        std::println("zero slots are not a valid config here ({}): nothing to compare", error);
        return;
    }
    Comparison comparison = compare_workers(config, 10, 200);
    std::println("no slots: {} steps, {} observation values compared{}{}", comparison.steps,
                 comparison.observation_values, comparison.first_difference.empty() ? "" : "; ",
                 comparison.first_difference);
    CHECK_EQ(comparison.differing_steps, 0);
}

TEST_CASE(one_big_sub_environment_equals_the_references) {
    // One sub-environment of 150 agents: partner scans of several vectors with a partial last one.
    SimEnvConfig config = base_config();
    config.num_agents = 150;
    config.min_agents_per_env = 150;
    config.max_agents_per_env = 150;
    check_identical(config, 7, 300, "150 agents in one sub-environment");
}

TEST_CASE(collisions_and_offroad_that_do_not_stop_the_agents_equal_the_references) {
    // Agents keep driving after collisions and offroad: the pair pre-test and the box test run between moving agents
    // all episode long, the lane search keeps running for agents far off their lanes, and no episode ends early.
    SimEnvConfig config = base_config();
    config.collision_behavior = SIM_INFRACTION_BEHAVIOR_IGNORE;
    config.offroad_behavior = SIM_INFRACTION_BEHAVIOR_IGNORE;
    config.traffic_light_behavior = SIM_INFRACTION_BEHAVIOR_IGNORE;
    config.stop_sign_behavior = SIM_INFRACTION_BEHAVIOR_IGNORE;
    check_identical(config, 11, 400, "infractions ignored");
}

TEST_CASE(long_steps_equal_the_references) {
    // 0.6 s steps: steps long enough to leave the 5 x 5-cell lane query window reach the previous cell's road edges,
    // and the swept collision tests see long sweeps
    SimEnvConfig config = base_config();
    config.dt = 0.6;
    config.collision_behavior = SIM_INFRACTION_BEHAVIOR_IGNORE;
    config.offroad_behavior = SIM_INFRACTION_BEHAVIOR_IGNORE;
    check_identical(config, 12, 300, "0.6 s steps");
}

TEST_CASE(training_maps_equal_the_references) {
    // 8 of the 128 maps the training runs on (affine-augmented CARLA towns), at the training's 1,024 agents
    SimEnvConfig config = base_config();
    std::snprintf(config.map_dir, sizeof config.map_dir, "%s",
                  (std::string(SPC_REFERENCE_ROOT) + "/opengigaflow/resources/carla_128_affine_aug").c_str());
    config.num_maps = 8;
    config.allow_map_subset = true;
    config.num_agents = 1024;
    config.max_agents_per_env = 150;
    check_identical(config, 13, 150, "training maps");
}
