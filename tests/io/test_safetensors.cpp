// Tests of src/io/safetensors: exact header format, round trips for every dtype, empty and 0-d tensors, metadata,
// realignment, and rejection of malformed, truncated and corrupted files.
#include "io/safetensors.hpp"
#include "tests/harness/test_harness.hpp"
#include "tests/io/io_test_util.hpp"

#include <cstring>
#include <filesystem>
#include <random>

namespace {

using Metadata = std::vector<std::pair<std::string, std::string>>;

// A tensor that owns its bytes, for building test inputs.
struct OwnedTensor {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    std::string bytes;
};

std::vector<spc::TensorEntry> entries_of(const std::vector<OwnedTensor> &tensors) {
    std::vector<spc::TensorEntry> entries;
    for (const OwnedTensor &tensor : tensors) {
        entries.push_back({tensor.name, tensor.dtype, tensor.shape, tensor.bytes.data(), tensor.bytes.size()});
    }
    return entries;
}

std::string random_bytes(size_t count, std::mt19937_64 &generator) {
    std::string bytes(count, '\0');
    for (char &byte : bytes) byte = (char) generator();
    return bytes;
}

// A file from a raw header text (no padding added) and a raw data section.
std::string make_file(std::string_view header, std::string_view data) {
    uint64_t header_length = header.size();
    std::string file(8, '\0');
    std::memcpy(file.data(), &header_length, 8);
    file.append(header);
    file.append(data);
    return file;
}

std::expected<spc::SafetensorsFile, std::string> parse_bytes(std::string_view file) {
    return spc::safetensors_parse(std::string(file));
}

void check_rejected(std::string_view file, std::string_view message_part,
                    std::source_location where = std::source_location::current()) {
    std::expected<spc::SafetensorsFile, std::string> parsed = parse_bytes(file);
    if (parsed) {
        test::record_check(false, where, std::format("expected rejection containing \"{}\"", message_part));
        return;
    }
    test::record_check(parsed.error().find(message_part) != std::string::npos, where,
                       std::format("error \"{}\" does not contain \"{}\"", parsed.error(), message_part));
}

std::string_view bytes_of(const spc::TensorEntry &entry) {
    return std::string_view((const char *) entry.data, entry.byte_count);
}

bool data_is_aligned(const spc::TensorEntry &entry) {
    return (uintptr_t) entry.data % spc::safetensors_dtype_size_bytes(entry.dtype) == 0;
}

// The valid two-tensor file the corruption tests start from: a F32[2] at [0,8), b U8[3] at [8,11).
const std::string valid_header =
    R"({"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"b":{"dtype":"U8","shape":[3],"data_offsets":[8,11]}})";
const std::string valid_data = std::string("\x00\x00\x80\x3f\x00\x00\x00\xc0\x01\x02\x03", 11);

}  // namespace

TEST_CASE(dtype_sizes) {
    CHECK_EQ(spc::safetensors_dtype_size_bytes("F64"), 8u);
    CHECK_EQ(spc::safetensors_dtype_size_bytes("F32"), 4u);
    CHECK_EQ(spc::safetensors_dtype_size_bytes("F16"), 2u);
    CHECK_EQ(spc::safetensors_dtype_size_bytes("BF16"), 2u);
    CHECK_EQ(spc::safetensors_dtype_size_bytes("F8_E4M3"), 1u);
    CHECK_EQ(spc::safetensors_dtype_size_bytes("F8_E5M2"), 1u);
    CHECK_EQ(spc::safetensors_dtype_size_bytes("I64"), 8u);
    CHECK_EQ(spc::safetensors_dtype_size_bytes("I32"), 4u);
    CHECK_EQ(spc::safetensors_dtype_size_bytes("I16"), 2u);
    CHECK_EQ(spc::safetensors_dtype_size_bytes("I8"), 1u);
    CHECK_EQ(spc::safetensors_dtype_size_bytes("U64"), 8u);
    CHECK_EQ(spc::safetensors_dtype_size_bytes("U32"), 4u);
    CHECK_EQ(spc::safetensors_dtype_size_bytes("U16"), 2u);
    CHECK_EQ(spc::safetensors_dtype_size_bytes("U8"), 1u);
    CHECK_EQ(spc::safetensors_dtype_size_bytes("BOOL"), 1u);
    CHECK_EQ(spc::safetensors_dtype_size_bytes("f32"), 0u);
    CHECK_EQ(spc::safetensors_dtype_size_bytes("F4"), 0u);
    CHECK_EQ(spc::safetensors_dtype_size_bytes("C64"), 0u);
    CHECK_EQ(spc::safetensors_dtype_size_bytes(""), 0u);
    const int64_t scalar_shape[] = {1};
    CHECK_EQ(spc::tensor_element_count(std::span<const int64_t>()), 1);
    CHECK_EQ(spc::tensor_element_count(scalar_shape), 1);
    CHECK_EQ(spc::tensor_element_count(std::vector<int64_t>{2, 0, 5}), 0);
    CHECK_EQ(spc::tensor_element_count(std::vector<int64_t>{3, 4, 5}), 60);
}

TEST_CASE(header_format_is_exact) {
    float a_values[2] = {1.0f, -2.0f};
    int64_t b_value = 7;
    std::vector<spc::TensorEntry> tensors = {{"a", "F32", {2}, a_values, sizeof a_values},
                                             {"b", "I64", {}, &b_value, sizeof b_value}};
    Metadata metadata = {{"format", "pt"}, {"k\"ey", "v\xc3\xa4l"}};
    std::string header = spc::safetensors_build_header(tensors, metadata);
    std::string expected_json =
        "{\"__metadata__\":{\"format\":\"pt\",\"k\\\"ey\":\"v\xc3\xa4l\"},"
        "\"a\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]},"
        "\"b\":{\"dtype\":\"I64\",\"shape\":[],\"data_offsets\":[8,16]}}";
    CHECK_EQ(header.substr(0, expected_json.size()), expected_json);
    CHECK_EQ(header.size() % 8, 0u);
    CHECK(header.size() - expected_json.size() < 8);
    CHECK_EQ(header.find_first_not_of(' ', expected_json.size()), std::string::npos);  // padding is spaces

    // no metadata: no __metadata__ key at all; no tensors: "{}" padded
    std::string without_metadata = spc::safetensors_build_header(tensors, {});
    CHECK(without_metadata.starts_with("{\"a\":"));
    CHECK_EQ(spc::safetensors_build_header({}, {}), "{}      ");

    // the whole file: length prefix, header, data in the given order
    std::string directory = io_test::fresh_directory("header_format");
    std::string path = directory + "/two.safetensors";
    REQUIRE(spc::safetensors_write(path, tensors, metadata).has_value());
    std::string file = io_test::read_file(path);
    std::string expected_file = make_file(header, std::string((const char *) a_values, 8) +
                                                      std::string((const char *) &b_value, 8));
    CHECK(file == expected_file);
}

TEST_CASE(round_trip_every_dtype) {
    std::mt19937_64 generator(42);
    std::vector<OwnedTensor> tensors = {
        {"f64", "F64", {2, 3}, {}},     {"f32", "F32", {4}, {}},          {"f16", "F16", {3, 1}, {}},
        {"bf16", "BF16", {5}, {}},      {"f8_e4m3", "F8_E4M3", {7}, {}},  {"f8_e5m2", "F8_E5M2", {2, 2}, {}},
        {"i64", "I64", {1}, {}},        {"i32", "I32", {2, 2, 2}, {}},    {"i16", "I16", {3}, {}},
        {"i8", "I8", {9}, {}},          {"u64", "U64", {2}, {}},          {"u32", "U32", {3}, {}},
        {"u16", "U16", {1, 1, 1}, {}},  {"u8", "U8", {13}, {}},           {"bool", "BOOL", {4}, {}},
    };
    for (OwnedTensor &tensor : tensors) {
        size_t count = (size_t) spc::tensor_element_count(tensor.shape);
        tensor.bytes = random_bytes(count * spc::safetensors_dtype_size_bytes(tensor.dtype), generator);
    }
    tensors.back().bytes = std::string("\x01\x00\x00\x01", 4);
    Metadata metadata = {{"format", "pt"}, {"step", "123"}, {"empty", ""}};

    std::string path = io_test::fresh_directory("round_trip") + "/all.safetensors";
    REQUIRE(spc::safetensors_write(path, entries_of(tensors), metadata).has_value());
    std::expected<spc::SafetensorsFile, std::string> file = spc::safetensors_read(path);
    if (!file) test::note(file.error());
    REQUIRE(file.has_value());
    REQUIRE(file->tensors.size() == tensors.size());
    for (size_t index = 0; index < tensors.size(); ++index) {
        const spc::TensorEntry &entry = file->tensors[index];
        CHECK_EQ(entry.name, tensors[index].name);
        CHECK_EQ(entry.dtype, tensors[index].dtype);
        CHECK(entry.shape == tensors[index].shape);
        CHECK_EQ(entry.byte_count, tensors[index].bytes.size());
        CHECK(bytes_of(entry) == tensors[index].bytes);
        CHECK(data_is_aligned(entry));
        CHECK(file->find(tensors[index].name) == &entry);
    }
    CHECK(file->metadata == metadata);
    CHECK(file->find("missing") == nullptr);
}

TEST_CASE(empty_and_scalar_tensors) {
    double scalar = -1.25;
    int32_t matrix[2][2] = {{1, 2}, {3, 4}};
    std::vector<spc::TensorEntry> tensors = {
        {"empty_first", "F32", {0}, nullptr, 0},       {"scalar", "F64", {}, &scalar, sizeof scalar},
        {"empty_middle", "I64", {2, 0, 3}, nullptr, 0}, {"matrix", "I32", {2, 2}, matrix, sizeof matrix},
        {"empty_last", "BF16", {0, 0}, nullptr, 0},
    };
    std::string path = io_test::fresh_directory("empty_and_scalar") + "/t.safetensors";
    REQUIRE(spc::safetensors_write(path, tensors, {}).has_value());
    std::expected<spc::SafetensorsFile, std::string> file = spc::safetensors_read(path);
    REQUIRE(file.has_value());
    CHECK(file->metadata.empty());
    REQUIRE(file->tensors.size() == 5u);
    // data-offset order; empty tensors at the same offset keep their header order
    CHECK_EQ(file->tensors[0].name, "empty_first");
    CHECK_EQ(file->tensors[1].name, "scalar");
    CHECK_EQ(file->tensors[2].name, "empty_middle");
    CHECK_EQ(file->tensors[3].name, "matrix");
    CHECK_EQ(file->tensors[4].name, "empty_last");
    const spc::TensorEntry *scalar_entry = file->find("scalar");
    REQUIRE(scalar_entry != nullptr);
    CHECK(scalar_entry->shape.empty());
    CHECK_EQ(tensor_entry_as_span<double>(*scalar_entry, "F64")[0], -1.25);
    const spc::TensorEntry *empty_entry = file->find("empty_middle");
    REQUIRE(empty_entry != nullptr);
    CHECK_EQ(empty_entry->byte_count, 0u);
    CHECK(empty_entry->data != nullptr);  // empty tensors get a valid, aligned placeholder address
    CHECK(empty_entry->shape == (std::vector<int64_t>{2, 0, 3}));
    CHECK(spc::tensor_entry_as_span<int64_t>(*empty_entry, "I64").empty());
    std::span<const int32_t> matrix_values = spc::tensor_entry_as_span<int32_t>(*file->find("matrix"), "I32");
    CHECK_ARRAY_EQ(matrix_values, (std::vector<int32_t>{1, 2, 3, 4}));

    // a file with only empty tensors has an empty data section
    std::vector<spc::TensorEntry> only_empty = {{"e", "U8", {0}, nullptr, 0}};
    REQUIRE(spc::safetensors_write(path, only_empty, {}).has_value());
    std::expected<spc::SafetensorsFile, std::string> empty_file = spc::safetensors_read(path);
    REQUIRE(empty_file.has_value());
    CHECK_EQ(empty_file->tensors.size(), 1u);
    // and a file with no tensors at all is valid too
    REQUIRE(spc::safetensors_write(path, {}, {}).has_value());
    std::expected<spc::SafetensorsFile, std::string> no_tensors = spc::safetensors_read(path);
    REQUIRE(no_tensors.has_value());
    CHECK(no_tensors->tensors.empty());
}

TEST_CASE(misaligned_offsets_are_realigned) {
    // U8[3] first puts every following tensor at an odd offset
    std::string u8_bytes = "\x01\x02\x03";
    float f32_values[3] = {1.5f, -0.25f, 3.0f};
    double f64_values[2] = {1e300, -2.5};
    uint16_t u16_value = 0xBEEF;
    std::vector<spc::TensorEntry> tensors = {
        {"u8", "U8", {3}, u8_bytes.data(), 3},
        {"f32", "F32", {3}, f32_values, sizeof f32_values},
        {"f64", "F64", {2}, f64_values, sizeof f64_values},
        {"u16", "U16", {}, &u16_value, sizeof u16_value},
    };
    std::string path = io_test::fresh_directory("misaligned") + "/m.safetensors";
    REQUIRE(spc::safetensors_write(path, tensors, {}).has_value());
    std::expected<spc::SafetensorsFile, std::string> file = spc::safetensors_read(path);
    REQUIRE(file.has_value());
    for (const spc::TensorEntry &entry : file->tensors) CHECK(data_is_aligned(entry));
    CHECK_ARRAY_EQ(spc::tensor_entry_as_span<float>(*file->find("f32"), "F32"), std::span<const float>(f32_values));
    CHECK_ARRAY_EQ(spc::tensor_entry_as_span<double>(*file->find("f64"), "F64"), std::span<const double>(f64_values));
    CHECK_EQ(spc::tensor_entry_as_span<uint16_t>(*file->find("u16"), "U16")[0], 0xBEEF);

    // the same through safetensors_parse, which owns its bytes
    std::expected<spc::SafetensorsFile, std::string> from_memory = spc::safetensors_parse(io_test::read_file(path));
    REQUIRE(from_memory.has_value());
    for (const spc::TensorEntry &entry : from_memory->tensors) CHECK(data_is_aligned(entry));
    CHECK_ARRAY_EQ(spc::tensor_entry_as_span<double>(*from_memory->find("f64"), "F64"),
                   std::span<const double>(f64_values));
}

TEST_CASE(header_order_and_file_order_may_differ) {
    // written by hand: header lists b before a, but a comes first in the data section
    std::string header =
        R"({"b":{"dtype":"U8","shape":[3],"data_offsets":[8,11]},"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}})";
    std::expected<spc::SafetensorsFile, std::string> file = parse_bytes(make_file(header, valid_data));
    REQUIRE(file.has_value());
    REQUIRE(file->tensors.size() == 2u);
    CHECK_EQ(file->tensors[0].name, "a");
    CHECK_EQ(file->tensors[1].name, "b");
    CHECK_ARRAY_EQ(spc::tensor_entry_as_span<float>(file->tensors[0], "F32"), (std::vector<float>{1.0f, -2.0f}));
    CHECK(bytes_of(file->tensors[1]) == "\x01\x02\x03");
    // whitespace inside the header and as padding is allowed (it is JSON)
    std::string spaced = "{ \"a\" : {\"dtype\": \"U8\", \"shape\": [ 1 ], \"data_offsets\": [0, 1]}\n}\t \r\n  ";
    CHECK(parse_bytes(make_file(spaced, "z")).has_value());
}

TEST_CASE(copies_keep_the_storage_alive) {
    float values[4] = {1, 2, 3, 4};
    std::vector<spc::TensorEntry> tensors = {{"v", "F32", {4}, values, sizeof values}};
    std::string path = io_test::fresh_directory("storage") + "/v.safetensors";
    REQUIRE(spc::safetensors_write(path, tensors, {}).has_value());
    spc::SafetensorsFile copy;
    {
        std::expected<spc::SafetensorsFile, std::string> file = spc::safetensors_read(path);
        REQUIRE(file.has_value());
        copy = *file;
    }
    std::filesystem::remove(path);  // the mapping stays valid after the file is unlinked
    CHECK_ARRAY_EQ(spc::tensor_entry_as_span<float>(copy.tensors[0], "F32"), std::span<const float>(values));
}

TEST_CASE(writer_replaces_atomically) {
    std::string directory = io_test::fresh_directory("replace");
    std::string path = directory + "/w.safetensors";
    uint8_t first[2] = {1, 2};
    uint8_t second[3] = {7, 8, 9};
    REQUIRE(spc::safetensors_write(path, std::vector<spc::TensorEntry>{{"x", "U8", {2}, first, 2}}, {}).has_value());
    REQUIRE(spc::safetensors_write(path, std::vector<spc::TensorEntry>{{"y", "U8", {3}, second, 3}}, {}).has_value());
    std::expected<spc::SafetensorsFile, std::string> file = spc::safetensors_read(path);
    REQUIRE(file.has_value());
    REQUIRE(file->tensors.size() == 1u);
    CHECK_EQ(file->tensors[0].name, "y");
    CHECK_EQ(io_test::list_directory(directory).size(), 1u);  // no temporary files left

    std::expected<void, std::string> failed =
        spc::safetensors_write(directory + "/no/such/dir/w.safetensors", std::vector<spc::TensorEntry>{}, {});
    REQUIRE(!failed.has_value());
    CHECK(failed.error().find("no/such/dir") != std::string::npos);
}

TEST_CASE(read_errors_name_the_file) {
    std::string directory = io_test::fresh_directory("read_errors");
    std::expected<spc::SafetensorsFile, std::string> missing = spc::safetensors_read(directory + "/missing.safetensors");
    REQUIRE(!missing.has_value());
    CHECK(missing.error().find("missing.safetensors: cannot open") != std::string::npos);
    std::expected<spc::SafetensorsFile, std::string> is_directory = spc::safetensors_read(directory);
    REQUIRE(!is_directory.has_value());
    CHECK(is_directory.error().find("not a regular file") != std::string::npos);
    io_test::write_file(directory + "/short", "1234567");
    std::expected<spc::SafetensorsFile, std::string> short_file = spc::safetensors_read(directory + "/short");
    REQUIRE(!short_file.has_value());
    CHECK(short_file.error().find("shorter than the 8-byte") != std::string::npos);
    io_test::write_file(directory + "/garbage", make_file("{\"a\":", ""));
    std::expected<spc::SafetensorsFile, std::string> garbage = spc::safetensors_read(directory + "/garbage");
    REQUIRE(!garbage.has_value());
    CHECK(garbage.error().starts_with(directory + "/garbage: header is not valid JSON"));
}

TEST_CASE(rejects_malformed_files) {
    REQUIRE(parse_bytes(make_file(valid_header, valid_data)).has_value());

    // length prefix
    check_rejected("", "shorter than the 8-byte");
    check_rejected(std::string(7, '\0'), "shorter than the 8-byte");
    std::string length_too_large = make_file(valid_header, valid_data);
    uint64_t too_large = valid_header.size() + valid_data.size() + 1;
    std::memcpy(length_too_large.data(), &too_large, 8);
    check_rejected(length_too_large, "exceeds the");
    uint64_t huge = 0x8000000000000000ull;
    std::memcpy(length_too_large.data(), &huge, 8);
    check_rejected(length_too_large, "limit of 100000000 bytes");
    check_rejected(make_file("", valid_data), "does not start with '{'");
    check_rejected(make_file(" " + valid_header, valid_data), "does not start with '{'");

    // header JSON
    check_rejected(make_file("{abc}", ""), "header is not valid JSON at file byte 9");
    check_rejected(make_file("{\"a\":1} x", ""), "header is not valid JSON");
    check_rejected(make_file("{\"\xff\":1}", ""), "invalid UTF-8");
    check_rejected(make_file(R"({"a":1})", ""), "expected an object");
    check_rejected(make_file(R"({"a":{"dtype":"F32","shape":[2]}})", valid_data.substr(0, 8)), "needs the fields");
    check_rejected(make_file(R"({"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8],"x":1}})", valid_data.substr(0, 8)),
                   "unknown field \"x\"");
    check_rejected(make_file(R"({"a":{"dtype":4,"shape":[2],"data_offsets":[0,8]}})", valid_data.substr(0, 8)),
                   "dtype must be a string");
    check_rejected(make_file(R"({"a":{"dtype":"F4","shape":[2],"data_offsets":[0,1]}})", "x"), "unsupported dtype \"F4\"");
    check_rejected(make_file(R"({"a":{"dtype":"f32","shape":[2],"data_offsets":[0,8]}})", valid_data.substr(0, 8)),
                   "unsupported dtype");
    check_rejected(make_file(R"({"a":{"dtype":"F32","shape":2,"data_offsets":[0,8]}})", valid_data.substr(0, 8)),
                   "shape must be an array");
    check_rejected(make_file(R"({"a":{"dtype":"F32","shape":[-2],"data_offsets":[0,8]}})", valid_data.substr(0, 8)),
                   "shape extent must be a non-negative integer");
    check_rejected(make_file(R"({"a":{"dtype":"F32","shape":[2.0],"data_offsets":[0,8]}})", valid_data.substr(0, 8)),
                   "shape extent must be a non-negative integer");
    check_rejected(make_file(R"({"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8,8]}})", valid_data.substr(0, 8)),
                   "array of two integers");
    check_rejected(make_file(R"({"a":{"dtype":"F32","shape":[2],"data_offsets":"0,8"}})", valid_data.substr(0, 8)),
                   "array of two integers");
    check_rejected(make_file(R"({"a":{"dtype":"F32","shape":[2],"data_offsets":[0,-8]}})", valid_data.substr(0, 8)),
                   "data_offsets must be a non-negative integer");
    check_rejected(make_file(R"({"a":{"dtype":"F32","shape":[2],"data_offsets":[0,18446744073709551624]}})", ""),
                   "data_offsets must be a non-negative integer");
    check_rejected(make_file(R"({"a":{"dtype":"F32","shape":[0],"data_offsets":[8,0]}})", ""), "begin > end");
    check_rejected(make_file(R"({"a":{"dtype":"F32","shape":[3],"data_offsets":[0,8]}})", valid_data.substr(0, 8)),
                   "need 12 bytes");
    check_rejected(make_file(R"({"a":{"dtype":"F32","shape":[4294967296,4294967296],"data_offsets":[0,0]}})", ""),
                   "overflows");
    check_rejected(make_file(R"({"a":{"dtype":"F64","shape":[4611686018427387904],"data_offsets":[0,0]}})", ""),
                   "overflows");
    check_rejected(make_file(R"({"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},"a":{"dtype":"U8","shape":[1],)"
                             R"("data_offsets":[1,2]}})", "xy"),
                   "duplicate object key \"a\"");

    // metadata
    check_rejected(make_file(R"({"__metadata__":[1]})", ""), "__metadata__ must be an object");
    check_rejected(make_file(R"({"__metadata__":null})", ""), "__metadata__ must be an object");
    check_rejected(make_file(R"({"__metadata__":{"k":1}})", ""), "expected a string");

    // tiling of the data section
    check_rejected(make_file(valid_header, valid_data + "!"), "trailing bytes are not allowed");
    check_rejected(make_file(valid_header, valid_data.substr(0, 10)), "extend past the end");
    check_rejected(make_file(R"({"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"b":{"dtype":"U8","shape":[3],)"
                             R"("data_offsets":[4,7]}})", valid_data.substr(0, 8)),
                   "overlap");
    check_rejected(make_file(R"({"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"b":{"dtype":"U8","shape":[3],)"
                             R"("data_offsets":[9,12]}})", valid_data + "!"),
                   "leave a hole");
    check_rejected(make_file(R"({"b":{"dtype":"U8","shape":[3],"data_offsets":[1,4]}})", "abcd"), "leave a hole");
    check_rejected(make_file(R"({"a":{"dtype":"U8","shape":[2],"data_offsets":[0,2]},"b":{"dtype":"U8","shape":[2],)"
                             R"("data_offsets":[0,2]}})", "ab"),
                   "overlap");
    check_rejected(make_file("{}", "x"), "trailing bytes");
}

TEST_CASE(every_truncation_is_rejected) {
    std::mt19937_64 generator(3);
    std::vector<OwnedTensor> tensors = {{"w", "F32", {3, 2}, random_bytes(24, generator)},
                                        {"b", "BF16", {5}, random_bytes(10, generator)},
                                        {"n", "I64", {}, random_bytes(8, generator)}};
    std::string path = io_test::fresh_directory("truncation") + "/t.safetensors";
    REQUIRE(spc::safetensors_write(path, entries_of(tensors), Metadata{{"format", "pt"}}).has_value());
    std::string file = io_test::read_file(path);
    REQUIRE(parse_bytes(file).has_value());
    int accepted = 0;
    for (size_t length = 0; length < file.size(); ++length) {
        if (parse_bytes(std::string_view(file).substr(0, length)).has_value()) ++accepted;
    }
    CHECK_EQ(accepted, 0);
}

TEST_CASE(byte_corruption_never_crashes) {
    // Replace every byte of a valid file with a few interesting values. Each result must either be rejected with an
    // error or still be a consistent file; AddressSanitizer catches any out-of-bounds read.
    std::mt19937_64 generator(5);
    std::vector<OwnedTensor> tensors = {{"weight", "F32", {2, 2}, random_bytes(16, generator)},
                                        {"mask", "BOOL", {3}, std::string("\x01\x00\x01", 3)},
                                        {"count", "I64", {1}, random_bytes(8, generator)}};
    std::string path = io_test::fresh_directory("corruption") + "/c.safetensors";
    REQUIRE(spc::safetensors_write(path, entries_of(tensors), Metadata{{"k", "v"}}).has_value());
    const std::string original = io_test::read_file(path);
    const unsigned char replacements[] = {0x00, 0x01, 0x20, '"', ',', '0', '9', '[', ']', '{', '}', 0x7F, 0x80, 0xFF};
    int accepted = 0;
    int rejected = 0;
    for (size_t position = 0; position < original.size(); ++position) {
        for (unsigned char replacement : replacements) {
            if ((unsigned char) original[position] == replacement) continue;
            std::string corrupted = original;
            corrupted[position] = (char) replacement;
            std::expected<spc::SafetensorsFile, std::string> parsed = parse_bytes(corrupted);
            if (!parsed) {
                ++rejected;
                continue;
            }
            ++accepted;
            // an accepted file must satisfy the invariants: tensors tile the data section, data aligned and readable
            size_t covered = 0;
            uint64_t checksum = 0;
            for (const spc::TensorEntry &entry : parsed->tensors) {
                covered += entry.byte_count;
                CHECK(data_is_aligned(entry));
                for (char byte : bytes_of(entry)) checksum += (unsigned char) byte;
            }
            uint64_t header_length = 0;
            std::memcpy(&header_length, corrupted.data(), 8);
            CHECK_EQ(covered, corrupted.size() - 8 - header_length);
            (void) checksum;
        }
    }
    test::note(std::format("{} corrupted files rejected, {} still valid (data bytes or harmless header bytes)", rejected,
                           accepted));
    CHECK(rejected > 0);
}

TEST_CASE(typed_span_access) {
    int16_t values[3] = {-1, 0, 1};
    spc::TensorEntry entry{"x", "I16", {3}, values, sizeof values};
    std::span<const int16_t> span = spc::tensor_entry_as_span<int16_t>(entry, "I16");
    CHECK_EQ(span.size(), 3u);
    CHECK_EQ(span[0], -1);
    CHECK_EQ(span.data(), values);
}
