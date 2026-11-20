// Table-driven CRC-32C; see crc32c.hpp.
#include "io/crc32c.hpp"

#include <array>

namespace spc {

namespace {

constexpr uint32_t crc32c_reflected_polynomial = 0x82F63B78u;

// table[b] = CRC register after shifting the byte b through 8 rounds of the reflected polynomial division
constexpr std::array<uint32_t, 256> make_crc32c_table() {
    std::array<uint32_t, 256> table{};
    for (uint32_t byte = 0; byte < 256; ++byte) {
        uint32_t crc = byte;
        for (int bit = 0; bit < 8; ++bit) crc = (crc & 1u) ? (crc >> 1) ^ crc32c_reflected_polynomial : crc >> 1;
        table[byte] = crc;
    }
    return table;
}

constexpr std::array<uint32_t, 256> crc32c_table = make_crc32c_table();

}  // namespace

uint32_t crc32c_extend(uint32_t crc, const void *data, size_t size) {
    const unsigned char *bytes = (const unsigned char *) data;
    uint32_t state = ~crc;
    for (size_t index = 0; index < size; ++index) state = crc32c_table[(state ^ bytes[index]) & 0xFFu] ^ (state >> 8);
    return ~state;
}

uint32_t crc32c(const void *data, size_t size) { return crc32c_extend(0, data, size); }

}  // namespace spc
