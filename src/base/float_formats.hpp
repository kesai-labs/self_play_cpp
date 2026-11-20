// Bit-level conversions between float32, bfloat16 and IEEE half floats on the host, matching what the GPU does.
//   bf16 (bfloat16): the upper 16 bits of a float32; conversion rounds to nearest, ties to even.
//   f16  (IEEE half): the rollout observation format; conversion rounds to nearest, ties to even (F16C).
#pragma once

#include <cstdint>
#include <cstring>
#include <immintrin.h>

namespace spc {

inline uint32_t f32_bits(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof bits);
    return bits;
}

inline float f32_from_bits(uint32_t bits) {
    float value;
    std::memcpy(&value, &bits, sizeof value);
    return value;
}

// Same result as the PTX instruction cvt.rn.bf16.f32 and as PyTorch's float32 -> bfloat16 cast.
inline uint16_t f32_to_bf16_bits(float value) {
    uint32_t bits = f32_bits(value);
    if ((bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0) {
        return (uint16_t) ((bits >> 16) | 0x0040u);  // NaN stays a (quiet) NaN
    }
    uint32_t round_to_even = 0x7FFFu + ((bits >> 16) & 1u);
    return (uint16_t) ((bits + round_to_even) >> 16);
}

inline float bf16_bits_to_f32(uint16_t bits) { return f32_from_bits((uint32_t) bits << 16); }

// The nearest bfloat16 value, as a float32.
inline float round_to_bf16(float value) { return bf16_bits_to_f32(f32_to_bf16_bits(value)); }

inline uint16_t f32_to_f16_bits(float value) { return _cvtss_sh(value, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC); }

inline float f16_bits_to_f32(uint16_t bits) { return _cvtsh_ss(bits); }

}  // namespace spc
