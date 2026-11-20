// Bit-exact ports of the numpy random pieces the reference env seed chain uses (numpy 2.5.1 in the reference venv):
//   np.random.SeedSequence (numpy/random/bit_generator.pyx): construction from an int, a list of ints or OS entropy,
//     spawn(n), generate_state(n, uint32 | uint64); pool_size 4 (the default, the only one used);
//   np.random.default_rng(seed) = Generator(PCG64(SeedSequence(seed))) (numpy/random/_pcg64.pyx, pcg64.h);
//   Generator.integers(low, high, dtype=np.int64) for ranges wider than 2^32 (random_bounded_uint64_fill with
//     Lemire's method, numpy/random/src/distributions/distributions.c).
// Nothing else is drawn from numpy on the env path: drive.py only calls rng.integers(0, 2**63, dtype=np.int64).
// Verified against vectors exported from numpy: tests/env/test_numpy_rng.cpp, tests/golden/sim/numpy_rng_vectors.txt.
#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace spc {

// np.random.SeedSequence(entropy, spawn_key=...). Plain value; copying it copies the spawn counter too.
struct SeedSequence {
    std::vector<uint32_t> entropy_words;  // the run entropy as uint32 words (_coerce_to_uint32_array)
    std::vector<uint64_t> spawn_key;      // spawn indices from the root, outermost first
    std::array<uint32_t, 4> pool{};       // mixed entropy pool (mix_entropy)
    uint64_t children_spawned = 0;        // n_children_spawned
};

// SeedSequence(entropy) for a non-negative Python int.
SeedSequence seed_sequence_from_int(uint64_t entropy);
// SeedSequence([e0, e1, ...]) for a list of non-negative Python ints; an empty list is allowed.
SeedSequence seed_sequence_from_ints(std::span<const uint64_t> entropy);
// SeedSequence(None): 128 bits from std::random_device, converted like numpy converts randbits(128).
SeedSequence seed_sequence_from_os_entropy();
// SeedSequence.spawn(child_count): children get spawn_key + (parent.children_spawned + i,); advances the parent.
std::vector<SeedSequence> seed_sequence_spawn(SeedSequence &parent, int child_count);
// SeedSequence.generate_state(out.size(), np.uint32).
void seed_sequence_generate_state_u32(const SeedSequence &sequence, std::span<uint32_t> out);
// SeedSequence.generate_state(out.size(), np.uint64): 2 * out.size() uint32 words read as little-endian pairs.
void seed_sequence_generate_state_u64(const SeedSequence &sequence, std::span<uint64_t> out);

__extension__ typedef unsigned __int128 Uint128;  // __extension__: GCC's 128-bit integer under -Wpedantic

// numpy's PCG64 bit generator: 128-bit LCG state, XSL-RR output.
struct Pcg64 {
    Uint128 state = 0;
    Uint128 increment = 0;  // always odd
};

// PCG64(sequence): seeded from sequence.generate_state(4, np.uint64) as (state, stream) = (w0:w1, w2:w3).
Pcg64 pcg64_from_seed_sequence(const SeedSequence &sequence);
// np.random.default_rng(seed).bit_generator for an int seed.
Pcg64 numpy_default_rng(uint64_t seed);
// bit_generator.random_raw(): advance, then output (numpy's order).
uint64_t pcg64_next_u64(Pcg64 &generator);
// Generator.integers(low, high_inclusive + 1, dtype=np.int64), i.e. numpy's closed-range core (_rand_int64 after
// its high -= 1), for ranges with high_inclusive - low > 2^32 - 1; draws one value. The closed form lets the
// reference's integers(0, 2**63) be expressed: high_inclusive = INT64_MAX.
int64_t numpy_integers_int64_closed(Pcg64 &generator, int64_t low, int64_t high_inclusive);
// drive.py Drive.random_seed: int(rng.integers(0, 2**63, dtype=np.int64)), a 63-bit non-negative seed.
uint64_t numpy_random_seed_63(Pcg64 &generator);

}  // namespace spc
