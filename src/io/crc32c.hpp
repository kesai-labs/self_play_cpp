// CRC-32C (Castagnoli) in software, and the masked form TFRecord files use.
//
// CRC-32C: reflected polynomial 0x82F63B78, initial value 0xFFFFFFFF, final XOR 0xFFFFFFFF (RFC 3720 appendix B.4).
// Check value: crc32c("123456789") == 0xE3069283. Byte-at-a-time table lookup: the event writer checksums a few
// hundred bytes per log step, so speed does not matter here.
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>

namespace spc {

// CRC-32C of `size` bytes.
uint32_t crc32c(const void *data, size_t size);
inline uint32_t crc32c(std::string_view bytes) { return crc32c(bytes.data(), bytes.size()); }
inline uint32_t crc32c(std::span<const std::byte> bytes) { return crc32c(bytes.data(), bytes.size()); }

// Continues a CRC: crc32c_extend(crc32c(a), b) == crc32c(a + b), and crc32c_extend(0, a) == crc32c(a).
uint32_t crc32c_extend(uint32_t crc, const void *data, size_t size);

// TFRecord's masked CRC (tensorflow/core/lib/hash/crc32c.h, Mask): rotate right by 15 bits, add 0xA282EAD8.
// Masking exists because a CRC of data that itself contains CRCs is weak.
inline uint32_t crc32c_mask(uint32_t crc) { return ((crc >> 15) | (crc << 17)) + 0xA282EAD8u; }
inline uint32_t crc32c_unmask(uint32_t masked_crc) {
    uint32_t rotated = masked_crc - 0xA282EAD8u;
    return (rotated >> 17) | (rotated << 15);
}

}  // namespace spc
