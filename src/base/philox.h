// Philox4x32-10: a counter-based random number generator (Salmon et al., "Parallel Random Numbers: As Easy as
// 1, 2, 3", 2011). The output is a pure function of (key, counter), so random draws on the GPU do not depend on
// thread scheduling or batching, and the host can reproduce them in tests.
//
// This header is included from CUDA code (device functions) and from host C++; it uses no library.
//
// Counter conventions of this trainer (so streams never collide):
//   counter[3] = stream id, one of the PHILOX_STREAM_* constants
//   counter[0..2] = what the stream is indexed by, documented where the stream is drawn
#pragma once

#include <stdint.h>

#ifdef __CUDACC__
#define SPC_PHILOX_FUNCTION __host__ __device__ __forceinline__
#else
#define SPC_PHILOX_FUNCTION inline
#endif

enum {
    PHILOX_STREAM_ACTION_SAMPLING = 1,  // counter = (agent row, rollout step low, rollout step high)
    PHILOX_STREAM_PERMUTATION = 2,      // counter = (element index, permutation number low, permutation number high)
    PHILOX_STREAM_PARAMETER_INIT = 3,   // counter = (element index, tensor index, draw index)
};

typedef struct PhiloxOutput {
    uint32_t v[4];
} PhiloxOutput;

SPC_PHILOX_FUNCTION PhiloxOutput philox4x32(uint32_t key0, uint32_t key1, uint32_t counter0, uint32_t counter1,
                                            uint32_t counter2, uint32_t counter3) {
    const uint32_t multiplier0 = 0xD2511F53u, multiplier1 = 0xCD9E8D57u;
    const uint32_t weyl0 = 0x9E3779B9u, weyl1 = 0xBB67AE85u;
    uint32_t c0 = counter0, c1 = counter1, c2 = counter2, c3 = counter3;
    for (int round = 0; round < 10; round++) {
        uint64_t product0 = (uint64_t) multiplier0 * c0;
        uint64_t product1 = (uint64_t) multiplier1 * c2;
        uint32_t n0 = (uint32_t) (product1 >> 32) ^ c1 ^ key0;
        uint32_t n1 = (uint32_t) product1;
        uint32_t n2 = (uint32_t) (product0 >> 32) ^ c3 ^ key1;
        uint32_t n3 = (uint32_t) product0;
        c0 = n0;
        c1 = n1;
        c2 = n2;
        c3 = n3;
        key0 += weyl0;
        key1 += weyl1;
    }
    PhiloxOutput output;
    output.v[0] = c0;
    output.v[1] = c1;
    output.v[2] = c2;
    output.v[3] = c3;
    return output;
}

// Uniform float in (0, 1] with 24 random bits: (bits >> 8) + 1 in steps of 2^-24, the range of curand_uniform (which
// torch.multinomial draws from). Never 0, so inverse-CDF sampling cannot take a class of negligible probability.
SPC_PHILOX_FUNCTION float philox_uniform_float_positive(uint32_t bits) {
    return (float) ((bits >> 8) + 1u) * (1.0f / 16777216.0f);
}

// Uniform double in [0, 1) with 53 random bits from two outputs.
SPC_PHILOX_FUNCTION double philox_uniform_double(uint32_t high_bits, uint32_t low_bits) {
    uint64_t bits = (((uint64_t) high_bits << 32) | low_bits) >> 11;
    return (double) bits * (1.0 / 9007199254740992.0);
}
