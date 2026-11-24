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

// Four e4m3 codes (one word, the first code in the low byte) -> their float32 values, by the GPU's conversion to f16
// (exact: every e4m3 value is an f16 value); a NaN code gives a NaN.
__device__ __forceinline__ void e4m3x4_to_f32(uint32_t codes, float values[4]) {
    uint32_t low, high;  // f16 pairs, the lower code in the lower half
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(low) : "h"((uint16_t) (codes & 0xFFFFu)));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(high) : "h"((uint16_t) (codes >> 16)));
    values[0] = f16_bits_to_f32((uint16_t) (low & 0xFFFFu));
    values[1] = f16_bits_to_f32((uint16_t) (low >> 16));
    values[2] = f16_bits_to_f32((uint16_t) (high & 0xFFFFu));
    values[3] = f16_bits_to_f32((uint16_t) (high >> 16));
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

template <int FORMAT>
__device__ __forceinline__ float fp8_code_to_f32(uint32_t code) {
    if constexpr (FORMAT == SPC_FP8_E5M2) return e5m2_to_f32(code);
    else return e4m3_to_f32(code);
}

// Native FP8 products (gpu_api.h, "Native FP8"): c += a (m16 x k32, format A_FORMAT) * b (k32 x n8, e4m3), float32
// sums. The fragments are those of the PTX manual (measured, PLAN.md 2026-11-23): A row lane / 4 + 8 (reg & 1), k
// (lane % 4) * 4 + byte + 16 (reg >> 1); B k (lane % 4) * 4 + byte + 16 reg, n lane / 4. The sums are those of two
// bf16 m16n8k16 products of the same values (measured bit for bit), so the scales can wait for the epilogue.
//
// The instruction is the block-scaled form (kind::mxf8f6f4, QMMA.SF) with every scale 2^0, not the plain FP8 mma
// (QMMA): on the RTX 5090 the plain form runs at half the rate (494 against 950 TFLOP/s in a loop of independent
// products, scratch qmma_probe, PLAN.md 2026-11-24 16:05), and the two give the same sums bit for bit (a scale of
// 2^0 is exact). cuBLASLt's sm_120 FP8 kernels use the scaled form too, also for per-tensor scales.
template <int A_FORMAT>
__device__ __forceinline__ void mma_fp8_16832(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
    const uint32_t unit_scales = 0x7F7F7F7Fu;  // ue8m0 127 = 2^0 in every byte
    if constexpr (A_FORMAT == SPC_FP8_E5M2) {
        asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e5m2.e4m3.f32.ue8m0 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %10, {0, 0};"
                     : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(unit_scales));
    } else {
        asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %10, {0, 0};"
                     : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(unit_scales));
    }
}

// Per-block scaling (gpu_api.h, "Per-block scaling"): mma_fp8_16832 with a scale per row of A and per column of B
// for this k32 step, applied inside the tensor core (QMMA.SF). The scales are byte 0 of scale_a and scale_b (ue8m0:
// 2^(byte - 127)); measured (PLAN.md, 2026-11-23 21:31): row r of A takes lane 4 (r % 8) + r / 8's byte (the lanes
// with lane % 4 = 0 give rows lane / 4, those with lane % 4 = 1 rows lane / 4 + 8; lanes 2 and 3 are not read),
// column c of B lane 4 c's (lane % 4 = 0).
template <int A_FORMAT>
__device__ __forceinline__ void mma_mx_16832(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1, uint32_t scale_a,
                                             uint32_t scale_b) {
    if constexpr (A_FORMAT == SPC_FP8_E5M2) {
        asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e5m2.e4m3.f32.ue8m0 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %11, {0, 0};"
                     : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(scale_a), "r"(scale_b));
    } else {
        asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %11, {0, 0};"
                     : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(scale_a), "r"(scale_b));
    }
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

// Two codes (low 16 bits, the first in the low byte) -> their float32 values through f16, which holds every value
// of both formats exactly: an e5m2 code is the high byte of the f16 with its value (subnormals, infinities and NaNs
// included), an e4m3 pair has the GPU's conversion. A few instructions where fp8_code_to_f32 takes about ten.
template <int FORMAT>
__device__ __forceinline__ void fp8x2_to_f32(uint32_t codes, float &lo, float &hi) {
    uint32_t halves;  // two f16, the first in the low half
    if constexpr (FORMAT == SPC_FP8_E5M2) {
        halves = ((codes & 0xFFu) << 8) | ((codes & 0xFF00u) << 16);
    } else {
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(halves) : "h"((uint16_t) (codes & 0xFFFFu)));
    }
    lo = f16_bits_to_f32((uint16_t) (halves & 0xFFFFu));
    hi = f16_bits_to_f32((uint16_t) (halves >> 16));
}

// One code -> its float32 value through f16 (fp8x2_to_f32 with one code): exact, a NaN code gives a NaN, and a few
// instructions where fp8_code_to_f32 takes about ten.
template <int FORMAT>
__device__ __forceinline__ float fp8_code_to_f32_by_f16(uint32_t code) {
    float value, unused;
    fp8x2_to_f32<FORMAT>(code & 0xFFu, value, unused);
    return value;
}

// The rounding above for two finite values, as their codes (low 16 bits, lo in the low byte) and the float32 values
// those stand for at the scale (value_lo, value_hi: what fp8_round_pack_bf16x2 stores, bf16 values).
template <int FORMAT>
__device__ __forceinline__ uint32_t fp8x2_codes_and_values(float lo, float hi, Fp8Scale scale, float &value_lo,
                                                           float &value_hi) {
    const uint32_t codes = FORMAT == SPC_FP8_E4M3 ? f32x2_to_e4m3x2(lo * scale.into_format, hi * scale.into_format)
                                                  : f32x2_to_e5m2x2(lo * scale.into_format, hi * scale.into_format);
    fp8x2_to_f32<FORMAT>(codes, value_lo, value_hi);
    value_lo *= scale.from_format;
    value_hi *= scale.from_format;
    return codes;
}

// The scale at which a tensor is rounded, from its largest magnitude (bf16 bits): a tensor that is all zero or holds a
// value that is not finite is left as it is by the rounding (fp8.cu), and its codes are those of spc_fp8_cast_bf16.
struct Fp8TensorScale {
    Fp8Scale scale;    // fp8_scale(shift)
    int shift;         // 0 for a tensor that is all zero or not finite
    bool not_finite;   // the tensor holds an infinity or a NaN: every code is NaN (0x7F), no value is rounded
};
__device__ __forceinline__ Fp8TensorScale fp8_tensor_scale(uint32_t amax_bits, int format) {
    const bool not_finite = amax_bits >= 0x7F80u;
    const int shift = amax_bits == 0u || not_finite ? 0 : fp8_shift_of_amax(amax_bits, format);
    return {fp8_scale(shift), shift, not_finite};
}

// Per-block scaling (gpu_api.h, "Per-block scaling"): the scale bytes per row (or column) of a matrix whose rows (or
// columns) have `count` values: one per block of 32, rounded up to four (one 32-bit word holds four).
__host__ __device__ __forceinline__ int mx_scale_stride(int count) { return ((count + 31) / 32 + 3) / 4 * 4; }

// The scale of a block of float32 values whose largest magnitude has the float32 bits amax_bits (magnitude bits: a
// NaN above an infinity above every number, so an integer maximum over the values' bits & 0x7FFFFFFF finds it): the
// rule of fp8_tensor_scale for float32 instead of bf16 values. For kernels that quantize float32 results directly
// (the encoders' normed values, which the per-tensor recipe rounds from float32 too).
__device__ __forceinline__ Fp8TensorScale fp8_block_scale_f32(uint32_t amax_bits, int format) {
    const bool not_finite = amax_bits >= 0x7F800000u;
    int shift = 0;
    if (amax_bits != 0u && !not_finite) {
        const int exponent = (int) (amax_bits >> 23) - 127;  // a subnormal amax is below 2^-126: clamped below
        const int top = format == SPC_FP8_E4M3 ? 8 : 15;    // the largest finite value is 1.75 * 2^top
        shift = exponent - top + ((amax_bits & 0x7FFFFFu) > 0x600000u ? 1 : 0);
        shift = min(max(shift, FP8_SHIFT_MIN), FP8_SHIFT_MAX);
    }
    return {fp8_scale(shift), shift, not_finite};
}

// A block scale as its ue8m0 byte: 2^(byte - 127)
__device__ __forceinline__ uint32_t mx_scale_byte(const Fp8TensorScale &scale) { return (uint32_t) (127 + scale.shift); }
__device__ __forceinline__ float mx_scale_value(uint32_t byte) { return __uint_as_float(byte << 23); }
