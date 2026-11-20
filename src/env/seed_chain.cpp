#include "env/seed_chain.hpp"

#include "base/check.hpp"
#include "env/numpy_rng.hpp"

#include <array>

namespace spc {

std::vector<std::optional<uint64_t>> spawn_child_seeds(std::optional<uint64_t> seed, int count) {
    SPC_CHECK(count >= 0, "count {}", count);
    std::vector<std::optional<uint64_t>> seeds(static_cast<size_t>(count));
    if (!seed) return seeds;
    SeedSequence parent = seed_sequence_from_int(*seed);
    std::vector<SeedSequence> children = seed_sequence_spawn(parent, count);
    for (int child_idx = 0; child_idx < count; ++child_idx) {
        std::array<uint32_t, 1> state;
        seed_sequence_generate_state_u32(children[static_cast<size_t>(child_idx)], state);
        seeds[static_cast<size_t>(child_idx)] = static_cast<uint64_t>(state[0]) & kMaxCSeed;
    }
    return seeds;
}

RankSeeds derive_rank_seeds(std::optional<uint64_t> vec_seed, uint64_t train_seed, int world_size, int global_rank) {
    SPC_CHECK(world_size >= 1 && global_rank >= 0 && global_rank < world_size, "world_size {} global_rank {}",
              world_size, global_rank);
    RankSeeds seeds;
    seeds.torch_seed = static_cast<int64_t>(train_seed) * world_size + global_rank;
    if (vec_seed) {
        std::array<uint64_t, 3> entropy = {*vec_seed, train_seed, static_cast<uint64_t>(global_rank)};
        std::array<uint32_t, 1> state;
        seed_sequence_generate_state_u32(seed_sequence_from_ints(entropy), state);
        seeds.env_seed = state[0];
    }
    return seeds;
}

}  // namespace spc
