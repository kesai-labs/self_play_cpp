// zlib's CRC-32 (zlib.crc32 in Python): the checksum of the trace goldens.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace golden {

inline uint32_t crc32_zlib(const void *data, size_t byte_count, uint32_t crc = 0) {
    static const std::array<uint32_t, 256> table = [] {
        std::array<uint32_t, 256> entries{};
        for (uint32_t entry_idx = 0; entry_idx < 256; ++entry_idx) {
            uint32_t value = entry_idx;
            for (int bit = 0; bit < 8; ++bit) value = (value & 1u) ? 0xEDB88320u ^ (value >> 1) : value >> 1;
            entries[entry_idx] = value;
        }
        return entries;
    }();
    const unsigned char *bytes = static_cast<const unsigned char *>(data);
    crc = ~crc;
    for (size_t byte_idx = 0; byte_idx < byte_count; ++byte_idx) crc = table[(crc ^ bytes[byte_idx]) & 0xFFu] ^ (crc >> 8);
    return ~crc;
}

}  // namespace golden
