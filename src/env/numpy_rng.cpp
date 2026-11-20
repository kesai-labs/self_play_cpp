// Ports of numpy/random/bit_generator.pyx (SeedSequence), numpy/random/src/pcg64/pcg64.h (PCG64) and
// numpy/random/src/distributions/distributions.c (bounded 64-bit integers). Names follow numpy's where it helps.
#include "env/numpy_rng.hpp"

#include "base/check.hpp"

#include <random>

namespace spc {

namespace {

constexpr int kPoolSize = 4;               // DEFAULT_POOL_SIZE
constexpr uint32_t kInitA = 0x43b0d7e5u;   // INIT_A
constexpr uint32_t kMultA = 0x931e8875u;   // MULT_A
constexpr uint32_t kInitB = 0x8b51f9ddu;   // INIT_B
constexpr uint32_t kMultB = 0x58f38dedu;   // MULT_B
constexpr uint32_t kMixMultL = 0xca01f9ddu;  // MIX_MULT_L
constexpr uint32_t kMixMultR = 0x4973f715u;  // MIX_MULT_R
constexpr int kXShift = 16;                // XSHIFT = 32 // 2

// _int_to_uint32_array: little-endian 32-bit words of a non-negative int; 0 becomes one zero word.
void append_int_words(std::vector<uint32_t> &words, uint64_t value) {
    if (value == 0) {
        words.push_back(0);
        return;
    }
    while (value > 0) {
        words.push_back(static_cast<uint32_t>(value & 0xFFFFFFFFu));
        value >>= 32;
    }
}

uint32_t hashmix(uint32_t value, uint32_t &hash_const) {
    value ^= hash_const;
    hash_const *= kMultA;
    value *= hash_const;
    value ^= value >> kXShift;
    return value;
}

uint32_t mix(uint32_t x, uint32_t y) {
    uint32_t result = kMixMultL * x - kMixMultR * y;
    result ^= result >> kXShift;
    return result;
}

// get_assembled_entropy: run entropy, zero-padded to the pool size when a spawn key follows, then the spawn key.
std::vector<uint32_t> assembled_entropy(const SeedSequence &sequence) {
    std::vector<uint32_t> words = sequence.entropy_words;
    std::vector<uint32_t> spawn_words;
    for (uint64_t key : sequence.spawn_key) append_int_words(spawn_words, key);
    if (!spawn_words.empty() && words.size() < static_cast<size_t>(kPoolSize)) {
        words.resize(kPoolSize, 0u);
    }
    words.insert(words.end(), spawn_words.begin(), spawn_words.end());
    return words;
}

// mix_entropy
void mix_entropy(SeedSequence &sequence) {
    std::vector<uint32_t> entropy = assembled_entropy(sequence);
    std::array<uint32_t, kPoolSize> &mixer = sequence.pool;
    uint32_t hash_const = kInitA;
    for (size_t i = 0; i < mixer.size(); ++i) {
        mixer[i] = hashmix(i < entropy.size() ? entropy[i] : 0u, hash_const);
    }
    for (size_t i_src = 0; i_src < mixer.size(); ++i_src) {
        for (size_t i_dst = 0; i_dst < mixer.size(); ++i_dst) {
            if (i_src != i_dst) mixer[i_dst] = mix(mixer[i_dst], hashmix(mixer[i_src], hash_const));
        }
    }
    for (size_t i_src = mixer.size(); i_src < entropy.size(); ++i_src) {
        for (size_t i_dst = 0; i_dst < mixer.size(); ++i_dst) {
            mixer[i_dst] = mix(mixer[i_dst], hashmix(entropy[i_src], hash_const));
        }
    }
}

SeedSequence make_sequence(std::vector<uint32_t> entropy_words, std::vector<uint64_t> spawn_key) {
    SeedSequence sequence;
    sequence.entropy_words = std::move(entropy_words);
    sequence.spawn_key = std::move(spawn_key);
    mix_entropy(sequence);
    return sequence;
}

// PCG_DEFAULT_MULTIPLIER_128
constexpr Uint128 kPcgMultiplier = (static_cast<Uint128>(0x2360ED051FC65DA4ull) << 64) | 0x4385DF649FCCF645ull;

void pcg64_step(Pcg64 &generator) {
    generator.state = generator.state * kPcgMultiplier + generator.increment;
}

// pcg_output_xsl_rr_128_64
uint64_t pcg64_output(Uint128 state) {
    uint64_t value = static_cast<uint64_t>(state >> 64) ^ static_cast<uint64_t>(state);
    unsigned rotation = static_cast<unsigned>(state >> 122);
    return (value >> rotation) | (value << ((64u - rotation) & 63u));
}

// bounded_lemire_uint64: uniform in [0, range_inclusive] for 0 < range_inclusive < 2^64 - 1.
uint64_t bounded_lemire_uint64(Pcg64 &generator, uint64_t range_inclusive) {
    const uint64_t range_exclusive = range_inclusive + 1;
    Uint128 product = static_cast<Uint128>(pcg64_next_u64(generator)) * range_exclusive;
    uint64_t leftover = static_cast<uint64_t>(product);
    if (leftover < range_exclusive) {
        const uint64_t threshold = (UINT64_MAX - range_inclusive) % range_exclusive;
        while (leftover < threshold) {
            product = static_cast<Uint128>(pcg64_next_u64(generator)) * range_exclusive;
            leftover = static_cast<uint64_t>(product);
        }
    }
    return static_cast<uint64_t>(product >> 64);
}

}  // namespace

SeedSequence seed_sequence_from_int(uint64_t entropy) {
    std::vector<uint32_t> words;
    append_int_words(words, entropy);
    return make_sequence(std::move(words), {});
}

SeedSequence seed_sequence_from_ints(std::span<const uint64_t> entropy) {
    std::vector<uint32_t> words;
    for (uint64_t value : entropy) append_int_words(words, value);
    return make_sequence(std::move(words), {});
}

SeedSequence seed_sequence_from_os_entropy() {
    std::random_device device;
    uint64_t low = (static_cast<uint64_t>(device()) << 32) | device();
    uint64_t high = (static_cast<uint64_t>(device()) << 32) | device();
    // randbits(128) as a Python int: little-endian words with the leading zero words dropped.
    std::vector<uint32_t> words = {static_cast<uint32_t>(low), static_cast<uint32_t>(low >> 32),
                                   static_cast<uint32_t>(high), static_cast<uint32_t>(high >> 32)};
    while (words.size() > 1 && words.back() == 0) words.pop_back();
    return make_sequence(std::move(words), {});
}

std::vector<SeedSequence> seed_sequence_spawn(SeedSequence &parent, int child_count) {
    SPC_CHECK(child_count >= 0, "child_count {}", child_count);
    std::vector<SeedSequence> children;
    children.reserve(static_cast<size_t>(child_count));
    for (int child_idx = 0; child_idx < child_count; ++child_idx) {
        std::vector<uint64_t> spawn_key = parent.spawn_key;
        spawn_key.push_back(parent.children_spawned + static_cast<uint64_t>(child_idx));
        children.push_back(make_sequence(parent.entropy_words, std::move(spawn_key)));
    }
    parent.children_spawned += static_cast<uint64_t>(child_count);
    return children;
}

void seed_sequence_generate_state_u32(const SeedSequence &sequence, std::span<uint32_t> out) {
    uint32_t hash_const = kInitB;
    for (size_t i_dst = 0; i_dst < out.size(); ++i_dst) {
        uint32_t data_value = sequence.pool[i_dst % kPoolSize];  // cycle(self.pool)
        data_value ^= hash_const;
        hash_const *= kMultB;
        data_value *= hash_const;
        data_value ^= data_value >> kXShift;
        out[i_dst] = data_value;
    }
}

void seed_sequence_generate_state_u64(const SeedSequence &sequence, std::span<uint64_t> out) {
    std::vector<uint32_t> words(out.size() * 2);
    seed_sequence_generate_state_u32(sequence, words);
    for (size_t i = 0; i < out.size(); ++i) {
        out[i] = static_cast<uint64_t>(words[2 * i]) | (static_cast<uint64_t>(words[2 * i + 1]) << 32);
    }
}

Pcg64 pcg64_from_seed_sequence(const SeedSequence &sequence) {
    std::array<uint64_t, 4> words;
    seed_sequence_generate_state_u64(sequence, words);
    Uint128 initial_state = (static_cast<Uint128>(words[0]) << 64) | words[1];
    Uint128 initial_sequence = (static_cast<Uint128>(words[2]) << 64) | words[3];
    // pcg_setseq_128_srandom_r
    Pcg64 generator;
    generator.state = 0;
    generator.increment = (initial_sequence << 1) | 1u;
    pcg64_step(generator);
    generator.state += initial_state;
    pcg64_step(generator);
    return generator;
}

Pcg64 numpy_default_rng(uint64_t seed) {
    return pcg64_from_seed_sequence(seed_sequence_from_int(seed));
}

uint64_t pcg64_next_u64(Pcg64 &generator) {
    pcg64_step(generator);
    return pcg64_output(generator.state);
}

int64_t numpy_integers_int64_closed(Pcg64 &generator, int64_t low, int64_t high_inclusive) {
    SPC_CHECK(low <= high_inclusive, "low {} > high {}", low, high_inclusive);
    const uint64_t range = static_cast<uint64_t>(high_inclusive) - static_cast<uint64_t>(low);
    // random_bounded_uint64_fill: ranges up to 2^32 - 1 take a 32-bit path that is not ported (unused).
    SPC_CHECK(range > 0xFFFFFFFFull, "range {} needs numpy's 32-bit path, which is not ported", range);
    uint64_t offset = range == UINT64_MAX ? pcg64_next_u64(generator) : bounded_lemire_uint64(generator, range);
    return static_cast<int64_t>(static_cast<uint64_t>(low) + offset);
}

uint64_t numpy_random_seed_63(Pcg64 &generator) {
    return static_cast<uint64_t>(numpy_integers_int64_closed(generator, 0, INT64_MAX));
}

}  // namespace spc
