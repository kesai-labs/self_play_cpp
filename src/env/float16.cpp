#include "env/float16.hpp"

#include <algorithm>
#include <bit>
#include <immintrin.h>

namespace spc {

void convert_float32_to_float16(const float *source, uint16_t *destination, size_t count) {
    constexpr int kRounding = _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC;
    size_t index = 0;
    for (; index + 16 <= count; index += 16) {
        __m512 values = _mm512_loadu_ps(source + index);
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(destination + index), _mm512_cvtps_ph(values, kRounding));
    }
    if (index < count) {
        __mmask16 mask = static_cast<__mmask16>((1u << (count - index)) - 1u);
        __m512 values = _mm512_maskz_loadu_ps(mask, source + index);
        _mm256_mask_storeu_epi16(destination + index, mask, _mm512_cvtps_ph(values, kRounding));
    }
}

void convert_float32_to_float16_streaming(const float *source, uint16_t *destination, size_t count) {
    constexpr int kRounding = _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC;
    // values up to the first 32-byte boundary of the destination: ordinary masked store
    const size_t misaligned_bytes = reinterpret_cast<uintptr_t>(destination) & 31u;
    size_t index = 0;
    if (misaligned_bytes != 0) {
        const size_t head = std::min(count, (32 - misaligned_bytes) / sizeof(uint16_t));
        __mmask16 mask = static_cast<__mmask16>((1u << head) - 1u);
        __m512 values = _mm512_maskz_loadu_ps(mask, source);
        _mm256_mask_storeu_epi16(destination, mask, _mm512_cvtps_ph(values, kRounding));
        index = head;
    }
    for (; index + 16 <= count; index += 16) {
        __m512 values = _mm512_loadu_ps(source + index);
        _mm256_stream_si256(reinterpret_cast<__m256i *>(destination + index), _mm512_cvtps_ph(values, kRounding));
    }
    if (index < count) {
        __mmask16 mask = static_cast<__mmask16>((1u << (count - index)) - 1u);
        __m512 values = _mm512_maskz_loadu_ps(mask, source + index);
        _mm256_mask_storeu_epi16(destination + index, mask, _mm512_cvtps_ph(values, kRounding));
    }
    _mm_sfence();
}

uint16_t float16_bits_reference(float value) {
    uint32_t bits = std::bit_cast<uint32_t>(value);
    uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
    uint32_t exponent = (bits >> 23) & 0xFFu;
    uint32_t mantissa = bits & 0x7FFFFFu;
    if (exponent == 0xFFu) {
        // inf, or NaN: quiet bit set, top 9 payload bits kept (VCVTPS2PH behaviour)
        return mantissa == 0 ? static_cast<uint16_t>(sign | 0x7C00u)
                             : static_cast<uint16_t>(sign | 0x7E00u | (mantissa >> 13));
    }
    int unbiased = static_cast<int>(exponent) - 127;
    if (unbiased > 15) return static_cast<uint16_t>(sign | 0x7C00u);  // overflows even before rounding
    uint32_t significand;  // 24-bit significand with the implicit bit (0 for float32 zeros and subnormals)
    int shift;             // right shift that aligns it to the half's 10-bit mantissa (plus the implicit bit)
    if (unbiased >= -14) {
        significand = mantissa | 0x800000u;
        shift = 13;
    } else {
        if (exponent == 0) return sign;  // float32 subnormals are far below the smallest half subnormal
        significand = mantissa | 0x800000u;
        shift = 13 + (-14 - unbiased);
        if (shift > 24) return sign;  // rounds to zero
    }
    uint32_t kept = significand >> shift;
    uint32_t remainder = significand & ((1u << shift) - 1u);
    uint32_t half_way = 1u << (shift - 1);
    if (remainder > half_way || (remainder == half_way && (kept & 1u))) ++kept;
    if (unbiased >= -14) {
        // normal: kept holds 1.mmmmmmmmmm (11 bits); a carry into bit 11 bumps the exponent
        uint32_t half_exponent = static_cast<uint32_t>(unbiased + 15);
        if (kept & 0x800u) {
            kept >>= 1;
            ++half_exponent;
        }
        if (half_exponent >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
        return static_cast<uint16_t>(sign | (half_exponent << 10) | (kept & 0x3FFu));
    }
    // subnormal half: kept is the 10-bit mantissa; rounding up to 0x400 yields the smallest normal, which is right
    return static_cast<uint16_t>(sign | kept);
}

}  // namespace spc
