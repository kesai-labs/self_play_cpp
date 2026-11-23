// float16.cpp against torch's float32 -> float16 copy_ (tests/golden/sim/float16_vectors.txt) and the portable
// reference on random bit patterns, every tail length and the whole float16 range.
#include "env/float16.hpp"
#include "tests/env/golden_text.hpp"
#include "tests/harness/test_harness.hpp"

#include <bit>
#include <random>

TEST_CASE(conversion_matches_torch_on_edge_cases) {
    std::vector<float> source;
    std::vector<uint16_t> expected;
    for (const std::vector<std::string> &tokens : golden::read_token_lines(golden::sim_golden_path("float16_vectors.txt"))) {
        source.push_back(std::bit_cast<float>(golden::parse_integer<uint32_t>(tokens.at(0), 16)));
        expected.push_back(golden::parse_integer<uint16_t>(tokens.at(1), 16));
    }
    REQUIRE(source.size() > 200);
    std::vector<uint16_t> converted(source.size());
    spc::convert_float32_to_float16(source.data(), converted.data(), source.size());
    CHECK_ARRAY_EQ(converted, expected);
    std::vector<uint16_t> reference;
    for (float value : source) reference.push_back(spc::float16_bits_reference(value));
    CHECK_ARRAY_EQ(reference, expected);
}

TEST_CASE(vectorised_conversion_equals_the_reference_on_random_bits) {
    std::mt19937_64 generator(12345);
    std::vector<float> source(1 << 18);
    for (float &value : source) value = std::bit_cast<float>(static_cast<uint32_t>(generator()));
    for (int exponent = -30; exponent <= 20; ++exponent) {  // dense around the float16 range, incl. subnormals and ties
        for (int step = 0; step < 2048; ++step) source.push_back(std::ldexp(1.0f + static_cast<float>(step) / 2048.0f, exponent));
    }
    std::vector<uint16_t> converted(source.size());
    spc::convert_float32_to_float16(source.data(), converted.data(), source.size());
    std::vector<uint16_t> reference;
    for (float value : source) reference.push_back(spc::float16_bits_reference(value));
    CHECK_ARRAY_EQ(converted, reference);
}

TEST_CASE(every_tail_length_converts_exactly_its_elements) {
    std::vector<float> source(40);
    for (size_t idx = 0; idx < source.size(); ++idx) source[idx] = static_cast<float>(idx) * 0.37f - 3.0f;
    for (size_t count = 0; count <= source.size(); ++count) {
        for (size_t offset : {size_t{0}, size_t{1}, size_t{3}}) {
            if (offset + count > source.size()) continue;
            std::vector<uint16_t> converted(source.size() + 2, 0xBEEF);
            spc::convert_float32_to_float16(source.data() + offset, converted.data() + 1, count);
            CHECK_EQ(converted.front(), uint16_t{0xBEEF});
            for (size_t idx = 0; idx < count; ++idx) CHECK_EQ(converted[1 + idx], spc::float16_bits_reference(source[offset + idx]));
            CHECK_EQ(converted[1 + count], uint16_t{0xBEEF});  // nothing written past the end
        }
    }
}

// The streaming variant writes the same bits for every alignment of the destination (it stores up to a 32-byte
// boundary with a masked store, then whole 32-byte blocks without reading them first) and nothing outside.
TEST_CASE(the_streaming_conversion_writes_the_same_values_at_every_alignment) {
    std::vector<float> source(203);
    for (size_t idx = 0; idx < source.size(); ++idx) source[idx] = static_cast<float>(idx) * 0.0731f - 7.0f;
    alignas(64) uint16_t storage[300];
    for (size_t destination_offset = 0; destination_offset < 40; ++destination_offset) {
        for (size_t count : {size_t{0}, size_t{1}, size_t{5}, size_t{15}, size_t{16}, size_t{17}, size_t{47}, size_t{203}}) {
            std::fill(std::begin(storage), std::end(storage), uint16_t{0xBEEF});
            uint16_t *destination = storage + 1 + destination_offset;
            spc::convert_float32_to_float16_streaming(source.data(), destination, count);
            std::vector<uint16_t> expected(count);
            spc::convert_float32_to_float16(source.data(), expected.data(), count);
            CHECK_ARRAY_EQ(std::vector<uint16_t>(destination, destination + count), expected);
            CHECK_EQ(destination[-1], uint16_t{0xBEEF});
            CHECK_EQ(destination[count], uint16_t{0xBEEF});
        }
    }
}
