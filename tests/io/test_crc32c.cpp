// Tests of src/io/crc32c against published CRC-32C check values and TFRecord's masking.
#include "io/crc32c.hpp"
#include "tests/harness/test_harness.hpp"

#include <array>
#include <random>
#include <string>

TEST_CASE(known_vectors) {
    // standard check value of the CRC-32C catalogue entry
    CHECK_EQ(spc::crc32c(std::string_view("123456789")), 0xE3069283u);
    CHECK_EQ(spc::crc32c(std::string_view("")), 0x00000000u);
    CHECK_EQ(spc::crc32c(std::string_view("a")), 0xC1D04330u);
    CHECK_EQ(spc::crc32c(std::string_view("The quick brown fox jumps over the lazy dog")), 0x22620404u);

    // RFC 3720 (iSCSI), appendix B.4
    std::array<unsigned char, 32> zeros{};
    CHECK_EQ(spc::crc32c(zeros.data(), zeros.size()), 0x8A9136AAu);
    std::array<unsigned char, 32> ones;
    ones.fill(0xFF);
    CHECK_EQ(spc::crc32c(ones.data(), ones.size()), 0x62A8AB43u);
    std::array<unsigned char, 32> ascending;
    std::array<unsigned char, 32> descending;
    for (int index = 0; index < 32; ++index) {
        ascending[index] = (unsigned char) index;
        descending[index] = (unsigned char) (31 - index);
    }
    CHECK_EQ(spc::crc32c(ascending.data(), ascending.size()), 0x46DD794Eu);
    CHECK_EQ(spc::crc32c(descending.data(), descending.size()), 0x113FDB5Cu);
    const std::array<unsigned char, 48> iscsi_read_pdu = {
        0x01, 0xc0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x14, 0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x00, 0x14, 0x00, 0x00, 0x00, 0x18,
        0x28, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00};
    CHECK_EQ(spc::crc32c(iscsi_read_pdu.data(), iscsi_read_pdu.size()), 0xD9963A56u);
}

TEST_CASE(masked_crc_matches_tensorboard) {
    // values computed with tensorboard.compat.tensorflow_stub.pywrap_tensorflow.masked_crc32c
    CHECK_EQ(spc::crc32c_mask(spc::crc32c(std::string_view(""))), 0xA282EAD8u);
    CHECK_EQ(spc::crc32c_mask(spc::crc32c(std::string_view("a"))), 0x28E46E78u);
    CHECK_EQ(spc::crc32c_mask(spc::crc32c(std::string_view("123456789"))), 0xC78AB0E5u);
    CHECK_EQ(spc::crc32c_mask(spc::crc32c(std::string_view("The quick brown fox jumps over the lazy dog"))),
             0xAA8B2F9Cu);
    std::mt19937 generator(7);
    for (int iteration = 0; iteration < 1000; ++iteration) {
        uint32_t crc = (uint32_t) generator();
        if (spc::crc32c_unmask(spc::crc32c_mask(crc)) != crc) {
            CHECK_EQ(spc::crc32c_unmask(spc::crc32c_mask(crc)), crc);
            return;
        }
    }
}

TEST_CASE(extend_equals_crc_of_concatenation) {
    std::mt19937 generator(11);
    std::string bytes(1000, '\0');
    for (char &byte : bytes) byte = (char) generator();
    uint32_t whole = spc::crc32c(std::string_view(bytes));
    for (size_t split : {size_t(0), size_t(1), size_t(7), size_t(500), size_t(999), size_t(1000)}) {
        uint32_t first = spc::crc32c(bytes.data(), split);
        CHECK_EQ(spc::crc32c_extend(first, bytes.data() + split, bytes.size() - split), whole);
    }
    CHECK_EQ(spc::crc32c_extend(0, bytes.data(), bytes.size()), whole);
}
