// The reference's seed derivations above the simulator, built on the numpy port (numpy_rng.hpp):
//   vector.py:18-21  spawn_child_seeds: one 31-bit seed per worker, at creation and at every reset;
//   rl.py:1214-1220  derive_rank_seeds: per-rank torch and env seeds.
// Seeds are optional exactly where the reference passes None: a missing seed means "no reseed" or OS entropy.
#pragma once

#include <cstdint>
#include <optional>
#include <vector>

namespace spc {

// core.py MAX_C_SEED = 2**31 - 1: spawn_child_seeds masks the child seeds with it.
inline constexpr uint64_t kMaxCSeed = 0x7FFFFFFFull;

// [int(child.generate_state(1)[0]) & MAX_C_SEED for child in SeedSequence(seed).spawn(count)]; count nullopts for
// a missing seed.
std::vector<std::optional<uint64_t>> spawn_child_seeds(std::optional<uint64_t> seed, int count);

struct RankSeeds {
    int64_t torch_seed;                // train_seed * world_size + global_rank
    std::optional<uint64_t> env_seed;  // int(SeedSequence([vec_seed, train_seed, global_rank]).generate_state(1)[0])
};
RankSeeds derive_rank_seeds(std::optional<uint64_t> vec_seed, uint64_t train_seed, int world_size, int global_rank);

}  // namespace spc
