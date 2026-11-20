// numpy_rng.cpp and seed_chain.cpp against vectors exported from numpy (tests/golden/sim/numpy_rng_vectors.txt).
#include "env/numpy_rng.hpp"
#include "env/seed_chain.hpp"
#include "tests/env/golden_text.hpp"
#include "tests/harness/test_harness.hpp"

#include <set>

namespace {

struct Vector {
    std::string kind;
    std::vector<std::string> inputs;
    std::vector<std::string> outputs;
};

std::vector<Vector> load_vectors() {
    std::vector<Vector> vectors;
    for (const std::vector<std::string> &tokens : golden::read_token_lines(golden::sim_golden_path("numpy_rng_vectors.txt"))) {
        Vector vector{.kind = tokens[0], .inputs = {}, .outputs = {}};
        bool after_arrow = false;
        for (size_t token_idx = 1; token_idx < tokens.size(); ++token_idx) {
            if (tokens[token_idx] == "->") {
                after_arrow = true;
            } else {
                (after_arrow ? vector.outputs : vector.inputs).push_back(tokens[token_idx]);
            }
        }
        vectors.push_back(std::move(vector));
    }
    return vectors;
}

uint64_t u64(const std::string &text) { return golden::parse_integer<uint64_t>(text); }
int64_t i64(const std::string &text) { return golden::parse_integer<int64_t>(text); }

std::vector<uint64_t> expected_u64(const Vector &vector) {
    std::vector<uint64_t> values;
    for (const std::string &text : vector.outputs) values.push_back(u64(text));
    return values;
}

std::vector<uint64_t> state_u32(const spc::SeedSequence &sequence, size_t word_count) {
    std::vector<uint32_t> words(word_count);
    spc::seed_sequence_generate_state_u32(sequence, words);
    return std::vector<uint64_t>(words.begin(), words.end());
}

}  // namespace

TEST_CASE(seed_sequence_matches_numpy) {
    std::set<std::string> kinds_seen;
    for (const Vector &vector : load_vectors()) {
        const std::string &kind = vector.kind;
        std::vector<uint64_t> actual;
        if (kind == "ss_int_u32") {
            actual = state_u32(spc::seed_sequence_from_int(u64(vector.inputs[0])), u64(vector.inputs[1]));
        } else if (kind == "ss_int_u64") {
            std::vector<uint64_t> words(u64(vector.inputs[1]));
            spc::seed_sequence_generate_state_u64(spc::seed_sequence_from_int(u64(vector.inputs[0])), words);
            actual = words;
        } else if (kind == "ss_list_u32") {
            size_t count = u64(vector.inputs[0]);
            std::vector<uint64_t> entropy;
            for (size_t idx = 0; idx < count; ++idx) entropy.push_back(u64(vector.inputs[1 + idx]));
            actual = state_u32(spc::seed_sequence_from_ints(entropy), u64(vector.inputs[1 + count]));
        } else if (kind == "ss_spawn_u32") {
            spc::SeedSequence parent = spc::seed_sequence_from_int(u64(vector.inputs[0]));
            std::vector<spc::SeedSequence> children = spc::seed_sequence_spawn(parent, (int) u64(vector.inputs[1]));
            actual = state_u32(children[u64(vector.inputs[2])], u64(vector.inputs[3]));
        } else if (kind == "ss_respawn_u32") {
            spc::SeedSequence parent = spc::seed_sequence_from_int(u64(vector.inputs[0]));
            spc::seed_sequence_spawn(parent, (int) u64(vector.inputs[1]));
            std::vector<spc::SeedSequence> second = spc::seed_sequence_spawn(parent, (int) u64(vector.inputs[2]));
            actual = state_u32(second[u64(vector.inputs[3])], u64(vector.inputs[4]));
        } else if (kind == "ss_grandchild_u32") {
            spc::SeedSequence parent = spc::seed_sequence_from_int(u64(vector.inputs[0]));
            spc::SeedSequence child = spc::seed_sequence_spawn(parent, (int) u64(vector.inputs[1]))[u64(vector.inputs[2])];
            spc::SeedSequence grandchild = spc::seed_sequence_spawn(child, (int) u64(vector.inputs[3]))[u64(vector.inputs[4])];
            actual = state_u32(grandchild, u64(vector.inputs[5]));
        } else {
            continue;
        }
        kinds_seen.insert(kind);
        if (!CHECK_EQ(actual, expected_u64(vector))) test::note("vector kind " + kind + " input " + vector.inputs[0]);
    }
    CHECK_EQ(kinds_seen.size(), size_t{6});
}

TEST_CASE(pcg64_and_integers_match_numpy) {
    int checked = 0;
    for (const Vector &vector : load_vectors()) {
        std::vector<uint64_t> actual;
        if (vector.kind == "pcg64_raw") {
            spc::Pcg64 generator = spc::numpy_default_rng(u64(vector.inputs[0]));
            for (uint64_t idx = 0; idx < u64(vector.inputs[1]); ++idx) actual.push_back(spc::pcg64_next_u64(generator));
            CHECK_EQ(actual, expected_u64(vector));
        } else if (vector.kind == "random_seed_63") {
            spc::Pcg64 generator = spc::numpy_default_rng(u64(vector.inputs[0]));
            for (uint64_t idx = 0; idx < u64(vector.inputs[1]); ++idx) actual.push_back(spc::numpy_random_seed_63(generator));
            CHECK_EQ(actual, expected_u64(vector));
        } else if (vector.kind == "integers_int64") {
            spc::Pcg64 generator = spc::numpy_default_rng(u64(vector.inputs[0]));
            int64_t low = i64(vector.inputs[1]);
            int64_t high_exclusive_minus_one = (int64_t) ((uint64_t) i64(vector.inputs[2]) - 1);
            std::vector<int64_t> expected;
            std::vector<int64_t> values;
            for (const std::string &text : vector.outputs) expected.push_back(i64(text));
            for (uint64_t idx = 0; idx < u64(vector.inputs[3]); ++idx) {
                values.push_back(spc::numpy_integers_int64_closed(generator, low, high_exclusive_minus_one));
            }
            CHECK_EQ(values, expected);
        } else {
            continue;
        }
        ++checked;
    }
    CHECK(checked >= 30);
}

TEST_CASE(seed_chain_matches_the_reference) {
    int checked = 0;
    for (const Vector &vector : load_vectors()) {
        if (vector.kind == "spawn_child_seeds") {
            std::vector<std::optional<uint64_t>> seeds = spc::spawn_child_seeds(u64(vector.inputs[0]), (int) u64(vector.inputs[1]));
            std::vector<uint64_t> actual;
            for (const std::optional<uint64_t> &seed : seeds) actual.push_back(seed.value());
            CHECK_EQ(actual, expected_u64(vector));
            ++checked;
        } else if (vector.kind == "derive_rank_seeds") {
            spc::RankSeeds seeds = spc::derive_rank_seeds(u64(vector.inputs[0]), u64(vector.inputs[1]),
                                                          (int) u64(vector.inputs[2]), (int) u64(vector.inputs[3]));
            CHECK_EQ(seeds.torch_seed, i64(vector.outputs[0]));
            CHECK_EQ(seeds.env_seed.value(), u64(vector.outputs[1]));
            ++checked;
        }
    }
    CHECK(checked >= 20);
}

// test_rank_seeding.py: distinct, deterministic per-rank seeds; unseeded envs pass through.
TEST_CASE(rank_seeds_are_distinct_across_ranks_and_sweeps) {
    for (int world_size : {2, 4, 8, 16}) {
        std::set<int64_t> torch_seeds;
        std::set<uint64_t> env_seeds;
        for (int rank = 0; rank < world_size; ++rank) {
            spc::RankSeeds seeds = spc::derive_rank_seeds(42, 42, world_size, rank);
            torch_seeds.insert(seeds.torch_seed);
            env_seeds.insert(seeds.env_seed.value());
        }
        CHECK_EQ(torch_seeds.size(), (size_t) world_size);
        CHECK_EQ(env_seeds.size(), (size_t) world_size);
    }
    CHECK_EQ(spc::derive_rank_seeds(42, 123, 1, 0).torch_seed, int64_t{123});
    CHECK(!spc::derive_rank_seeds(std::nullopt, 42, 8, 3).env_seed.has_value());
    std::set<uint64_t> grid;
    for (uint64_t train_seed = 0; train_seed < 5; ++train_seed) {
        for (int rank = 0; rank < 64; ++rank) grid.insert(spc::derive_rank_seeds(42, train_seed, 64, rank).env_seed.value());
    }
    CHECK_EQ(grid.size(), size_t{5 * 64});
}

TEST_CASE(missing_seeds_stay_missing_and_os_entropy_differs) {
    std::vector<std::optional<uint64_t>> seeds = spc::spawn_child_seeds(std::nullopt, 3);
    CHECK_EQ(seeds.size(), size_t{3});
    for (const std::optional<uint64_t> &seed : seeds) CHECK(!seed.has_value());
    spc::Pcg64 first = spc::pcg64_from_seed_sequence(spc::seed_sequence_from_os_entropy());
    spc::Pcg64 second = spc::pcg64_from_seed_sequence(spc::seed_sequence_from_os_entropy());
    CHECK(spc::pcg64_next_u64(first) != spc::pcg64_next_u64(second));
}
