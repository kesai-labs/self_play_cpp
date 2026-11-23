// FP8 emulation, device side (gpu_api.h, "FP8 emulation"): rounding float32 values to the values of an 8-bit float
// format at a power-of-two scale. The result is returned as bfloat16, which holds every such value exactly: an FP8
// value has at most 4 significant bits, and the scale only moves the exponent.
//
// The formats (the ones of the tensor cores' FP8 products, OCP 8-bit floating point):
//   e4m3  sign, 4 exponent bits (bias 7), 3 mantissa bits: (1 + m / 8) * 2^(e - 7), subnormals m * 2^-9;
//         largest finite value 448 = 1.75 * 2^8; the code with e = 15 and m = 7 is NaN, there is no infinity
//   e5m2  sign, 5 exponent bits (bias 15), 2 mantissa bits: (1 + m / 4) * 2^(e - 15), subnormals m * 2^-16;
//         largest finite value 57344 = 1.75 * 2^15; e = 31 is infinity (m = 0) or NaN
// The conversion is the GPU's own instruction (round to nearest even, saturating at the largest finite value),
// which is what a kernel that stores FP8 operands would use; tests/gpu/test_fp8.cpp checks it against that rule
// written out on the host.
#pragma once

#include "gpu/kernels/kernel_common.cuh"

// two float32 -> two FP8 codes in the low 16 bits (lo in the low byte)
__device__ __forceinline__ uint32_t f32x2_to_e4m3x2(float lo, float hi) {
    uint16_t codes;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(codes) : "f"(hi), "f"(lo));
    return codes;
}
__device__ __forceinline__ uint32_t f32x2_to_e5m2x2(float lo, float hi) {
    uint16_t codes;
    asm("cvt.rn.satfinite.e5m2x2.f32 %0, %1, %2;" : "=h"(codes) : "f"(hi), "f"(lo));
    return codes;
}

// The float32 value of a finite FP8 code (the saturating conversions above give no other for a number).
__device__ __forceinline__ float e4m3_to_f32(uint32_t code) {
    const uint32_t exponent = (code >> 3) & 15u, mantissa = code & 7u;
    const float magnitude = exponent != 0u ? __uint_as_float(((exponent + 120u) << 23) | (mantissa << 20))
                                           : (float) mantissa * 0x1p-9f;
    return (code & 0x80u) ? -magnitude : magnitude;
}
__device__ __forceinline__ float e5m2_to_f32(uint32_t code) {
    const uint32_t exponent = (code >> 2) & 31u, mantissa = code & 3u;
    const float magnitude = exponent != 0u ? __uint_as_float(((exponent + 112u) << 23) | (mantissa << 21))
                                           : (float) mantissa * 0x1p-16f;
    return (code & 0x80u) ? -magnitude : magnitude;
}

// A power-of-two scale 2^shift as the two factors of a rounding: into the format's range and back.
struct Fp8Scale {
    float into_format;  // 2^-shift
    float from_format;  // 2^shift
};
constexpr int FP8_SHIFT_MIN = -100, FP8_SHIFT_MAX = 118;  // both factors and 448 * 2^shift are finite float32
__device__ __forceinline__ Fp8Scale fp8_scale(int shift) {
    return {__uint_as_float((uint32_t) (127 - shift) << 23), __uint_as_float((uint32_t) (127 + shift) << 23)};
}

// The scale of a tensor whose largest magnitude has the bf16 bits amax_bits (not 0, finite): the smallest shift with
// amax <= the format's largest finite value * 2^shift, kept inside [FP8_SHIFT_MIN, FP8_SHIFT_MAX].
__device__ __forceinline__ int fp8_shift_of_amax(uint32_t amax_bits, int format) {
    const int exponent = amax_bits < 0x80u ? -126 : (int) (amax_bits >> 7) - 127;  // a subnormal amax is below 2^-126
    const uint32_t mantissa = amax_bits < 0x80u ? 0u : amax_bits & 0x7Fu;           // amax = (1 + mantissa / 128) * 2^exponent
    const int top = format == SPC_FP8_E4M3 ? 8 : 15;                               // the largest finite value is 1.75 * 2^top
    const int shift = exponent - top + (mantissa > 0x60u ? 1 : 0);                 // 1.75 = 1 + 0x60 / 128
    return min(max(shift, FP8_SHIFT_MIN), FP8_SHIFT_MAX);
}

// lo and hi rounded to the format at the scale: the format's value nearest to x * 2^-shift (ties to even, saturating
// at the largest finite value), times 2^shift; as two bf16 in one word, lo in the low half. A NaN stays a NaN, an
// infinity becomes the largest finite value of the format at the scale.
__device__ __forceinline__ uint32_t fp8_round_pack_bf16x2(float lo, float hi, Fp8Scale scale, int format) {
    float rounded_lo, rounded_hi;
    if (format == SPC_FP8_E4M3) {
        const uint32_t codes = f32x2_to_e4m3x2(lo * scale.into_format, hi * scale.into_format);
        rounded_lo = e4m3_to_f32(codes & 0xFFu) * scale.from_format;
        rounded_hi = e4m3_to_f32(codes >> 8) * scale.from_format;
    } else {
        const uint32_t codes = f32x2_to_e5m2x2(lo * scale.into_format, hi * scale.into_format);
        rounded_lo = e5m2_to_f32(codes & 0xFFu) * scale.from_format;
        rounded_hi = e5m2_to_f32(codes >> 8) * scale.from_format;
    }
    return pack_bf16x2(lo != lo ? lo : rounded_lo, hi != hi ? hi : rounded_hi);
}
