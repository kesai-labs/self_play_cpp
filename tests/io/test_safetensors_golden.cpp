// Parity of src/io/safetensors with a file written by Python's .pt -> safetensors converter: the C++ reader loads
// tests/golden/io/converter_all_dtypes.safetensors with exact values, and the C++ writer reproduces that file byte
// for byte. The file is fixed data: the converter and its golden script (tools/convert_checkpoint.py,
// tools/make_io_golden.py) went with the reference tools on 2026-11-25 (git history).
#include "io/safetensors.hpp"
#include "tests/harness/test_harness.hpp"
#include "tests/io/io_test_util.hpp"

#include <bit>
#include <cmath>
#include <cstring>
#include <limits>

namespace {

const std::string golden_path = std::string(SPC_REPO_ROOT) + "/tests/golden/io/converter_all_dtypes.safetensors";

struct ExpectedTensor {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    std::string bytes;  // little-endian element bytes, row-major
};

template <class T>
std::string bytes_of_values(std::initializer_list<T> values) {
    std::string bytes(values.size() * sizeof(T), '\0');
    if (values.size() > 0) std::memcpy(bytes.data(), values.begin(), bytes.size());
    return bytes;
}

// In file order (the converter writes state_dict order; the prefix of the last key is stripped).
std::vector<ExpectedTensor> expected_tensors() {
    constexpr int64_t i64_min = std::numeric_limits<int64_t>::min();
    constexpr int64_t i64_max = std::numeric_limits<int64_t>::max();
    constexpr int32_t i32_min = std::numeric_limits<int32_t>::min();
    constexpr int32_t i32_max = std::numeric_limits<int32_t>::max();
    return {
        {"f64.matrix", "F64", {2, 3}, bytes_of_values<double>({0.0, -0.0, 1.5, -2.25, 1e-310, 1.7976931348623157e308})},
        {"f64.special", "F64", {3}, bytes_of_values<uint64_t>({0x7FF0000000000000, 0xFFF0000000000000, 0x7FF8000000000001})},
        {"f32.cube", "F32", {2, 2, 2}, bytes_of_values<float>({-1.0f, -0.625f, -0.25f, 0.125f, 0.5f, 0.875f, 1.25f, 1.625f})},
        {"f32.scalar", "F32", {}, bytes_of_values<float>({0.1f})},
        {"f32.transposed", "F32", {3, 2}, bytes_of_values<float>({0, 3, 1, 4, 2, 5})},
        {"f16.vector", "F16", {4}, bytes_of_values<uint16_t>({0x3C00, 0xC000, 0x7BFF, 0x0001})},
        {"bf16.vector", "BF16", {4}, bytes_of_values<uint16_t>({0x3F80, 0xBF80, 0x7F7F, 0x0001})},
        {"i64.vector", "I64", {3}, bytes_of_values<int64_t>({i64_min, -1, i64_max})},
        {"i32.matrix", "I32", {2, 2}, bytes_of_values<int32_t>({i32_min, -7, 0, i32_max})},
        {"i16.vector", "I16", {3}, bytes_of_values<int16_t>({-32768, 12345, 32767})},
        {"i8.vector", "I8", {4}, bytes_of_values<int8_t>({-128, -1, 0, 127})},
        {"u8.vector", "U8", {5}, bytes_of_values<uint8_t>({0, 1, 127, 128, 255})},
        {"bool.vector", "BOOL", {3}, bytes_of_values<uint8_t>({1, 0, 1})},
        {"u16.vector", "U16", {2}, bytes_of_values<uint16_t>({0, 65535})},
        {"u32.vector", "U32", {2}, bytes_of_values<uint32_t>({0, 4294967295u})},
        {"u64.vector", "U64", {2}, bytes_of_values<uint64_t>({0, std::numeric_limits<uint64_t>::max()})},
        {"f8_e4m3.vector", "F8_E4M3", {3}, bytes_of_values<uint8_t>({0x38, 0xB8, 0x7E})},
        {"f8_e5m2.vector", "F8_E5M2", {3}, bytes_of_values<uint8_t>({0x3C, 0xBC, 0x7B})},
        {"empty.f32", "F32", {0}, ""},
        {"empty.i64", "I64", {2, 0, 3}, ""},
        {"scalar.i64", "I64", {}, bytes_of_values<int64_t>({42})},
        {"prefixed.weight", "F32", {2}, bytes_of_values<float>({0.5f, -0.5f})},
    };
}

const std::vector<std::pair<std::string, std::string>> expected_metadata = {{"format", "pt"},
                                                                           {"note", "golden f\xc3\xbcr spc_io"}};

}  // namespace

TEST_CASE(reader_loads_converter_golden_exactly) {
    std::expected<spc::SafetensorsFile, std::string> file = spc::safetensors_read(golden_path);
    if (!file) test::note(file.error());
    REQUIRE(file.has_value());
    std::vector<ExpectedTensor> expected = expected_tensors();
    REQUIRE(file->tensors.size() == expected.size());
    for (size_t index = 0; index < expected.size(); ++index) {
        const spc::TensorEntry &entry = file->tensors[index];
        CHECK_EQ(entry.name, expected[index].name);
        CHECK_EQ(entry.dtype, expected[index].dtype);
        CHECK(entry.shape == expected[index].shape);
        CHECK_EQ(entry.byte_count, expected[index].bytes.size());
        bool same_bytes = std::string_view((const char *) entry.data, entry.byte_count) == expected[index].bytes;
        if (!same_bytes) test::note(std::format("bytes of {} differ", entry.name));
        CHECK(same_bytes);
        CHECK((uintptr_t) entry.data % spc::safetensors_dtype_size_bytes(entry.dtype) == 0);
    }
    CHECK(file->metadata == expected_metadata);

    // typed reads of the special values
    std::span<const double> matrix = spc::tensor_entry_as_span<double>(*file->find("f64.matrix"), "F64");
    CHECK(std::signbit(matrix[1]) && matrix[1] == 0.0);
    CHECK_EQ(matrix[4], 1e-310);
    std::span<const double> special = spc::tensor_entry_as_span<double>(*file->find("f64.special"), "F64");
    CHECK(std::isinf(special[0]) && special[0] > 0);
    CHECK(std::isinf(special[1]) && special[1] < 0);
    CHECK_EQ(std::bit_cast<uint64_t>(special[2]), 0x7FF8000000000001ull);  // NaN payload preserved
    CHECK_EQ(spc::tensor_entry_as_span<int64_t>(*file->find("i64.vector"), "I64")[0], std::numeric_limits<int64_t>::min());
    CHECK_EQ(spc::tensor_entry_as_span<uint64_t>(*file->find("u64.vector"), "U64")[1], std::numeric_limits<uint64_t>::max());
    CHECK_EQ(spc::tensor_entry_as_span<float>(*file->find("f32.scalar"), "F32")[0], 0.1f);
}

TEST_CASE(writer_reproduces_converter_golden_bytes) {
    const std::string golden = io_test::read_file(golden_path);
    REQUIRE(!golden.empty());
    std::string directory = io_test::fresh_directory("golden_rewrite");

    // from the hard-coded expectations
    std::vector<ExpectedTensor> expected = expected_tensors();
    std::vector<spc::TensorEntry> entries;
    for (const ExpectedTensor &tensor : expected) {
        entries.push_back({tensor.name, tensor.dtype, tensor.shape, tensor.bytes.data(), tensor.bytes.size()});
    }
    std::string from_values = directory + "/from_values.safetensors";
    REQUIRE(spc::safetensors_write(from_values, entries, expected_metadata).has_value());
    CHECK(io_test::read_file(from_values) == golden);

    // from what the reader returned (the checkpoint round-trip path: read, then write back)
    std::expected<spc::SafetensorsFile, std::string> file = spc::safetensors_read(golden_path);
    REQUIRE(file.has_value());
    std::string rewritten = directory + "/rewritten.safetensors";
    REQUIRE(spc::safetensors_write(rewritten, file->tensors, file->metadata).has_value());
    CHECK(io_test::read_file(rewritten) == golden);
}
