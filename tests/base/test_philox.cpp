// Philox4x32-10 against the known-answer vectors of the Random123 library (kat_vectors, philox4x32 with 10 rounds).
#include "base/philox.h"
#include "tests/harness/test_harness.hpp"

#include <array>

namespace {
std::array<uint32_t, 4> run(std::array<uint32_t, 2> key, std::array<uint32_t, 4> counter) {
    PhiloxOutput output = philox4x32(key[0], key[1], counter[0], counter[1], counter[2], counter[3]);
    return {output.v[0], output.v[1], output.v[2], output.v[3]};
}
}  // namespace

TEST_CASE(philox4x32_10_known_answers) {
    CHECK(run({0, 0}, {0, 0, 0, 0}) == (std::array<uint32_t, 4>{0x6627e8d5u, 0xe169c58du, 0xbc57ac4cu, 0x9b00dbd8u}));
    CHECK(run({0xffffffffu, 0xffffffffu}, {0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu}) ==
          (std::array<uint32_t, 4>{0x408f276du, 0x41c83b0eu, 0xa20bc7c6u, 0x6d5451fdu}));
    CHECK(run({0xa4093822u, 0x299f31d0u}, {0x243f6a88u, 0x85a308d3u, 0x13198a2eu, 0x03707344u}) ==
          (std::array<uint32_t, 4>{0xd16cfe09u, 0x94fdccebu, 0x5001e420u, 0x24126ea1u}));
}

TEST_CASE(philox_uniforms_stay_in_their_half_open_unit_intervals) {
    // the float uniform is in (0, 1] (curand_uniform's range), the double uniform in [0, 1)
    CHECK_EQ(philox_uniform_float_positive(0u), 1.0f / 16777216.0f);
    CHECK_EQ(philox_uniform_float_positive(0xffu), 1.0f / 16777216.0f);  // the low 8 bits are not used
    CHECK_EQ(philox_uniform_float_positive(0xffffffffu), 1.0f);
    CHECK_EQ(philox_uniform_double(0u, 0u), 0.0);
    CHECK(philox_uniform_double(0xffffffffu, 0xffffffffu) < 1.0);
    // mean of many draws is near one half (a coarse check that the bits are used correctly)
    double sum = 0.0;
    const int draw_count = 100000;
    for (int draw = 0; draw < draw_count; ++draw) {
        PhiloxOutput output = philox4x32(42, 7, (uint32_t) draw, 0, 0, PHILOX_STREAM_ACTION_SAMPLING);
        sum += philox_uniform_float_positive(output.v[0]);
    }
    CHECK_NEAR(sum / draw_count, 0.5, 0.005);
}
