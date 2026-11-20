// Helpers shared by the io tests: scratch directories, whole-file I/O, and an independent TFRecord + protobuf
// decoder for TensorBoard event files (written from the format specs, not from src/io/tensorboard_writer.cpp).
#pragma once

#include "io/crc32c.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <string>
#include <string_view>
#include <vector>

#ifndef SPC_TEST_OUTPUT_DIR
#error "tests/io/CMakeLists.txt defines SPC_TEST_OUTPUT_DIR, a per-test scratch directory inside the build tree"
#endif

namespace io_test {

// A fresh, empty directory <SPC_TEST_OUTPUT_DIR>/<name> (removed first if it exists).
inline std::string fresh_directory(std::string_view name) {
    std::filesystem::path path = std::filesystem::path(SPC_TEST_OUTPUT_DIR) / name;
    std::filesystem::remove_all(path);
    std::filesystem::create_directories(path);
    return path.string();
}

inline std::string read_file(const std::string &path) {
    std::ifstream stream(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>());
}

inline void write_file(const std::string &path, std::string_view bytes) {
    std::ofstream stream(path, std::ios::binary | std::ios::trunc);
    stream.write(bytes.data(), (std::streamsize) bytes.size());
}

inline std::vector<std::string> list_directory(const std::string &path) {
    std::vector<std::string> names;
    for (const auto &entry : std::filesystem::directory_iterator(path)) names.push_back(entry.path().filename().string());
    return names;
}

// ---- TFRecord reader: checks both masked CRCs of every record

inline uint32_t load_u32(const char *bytes) {
    uint32_t value;
    std::memcpy(&value, bytes, sizeof value);
    return value;
}

inline uint64_t load_u64(const char *bytes) {
    uint64_t value;
    std::memcpy(&value, bytes, sizeof value);
    return value;
}

inline std::expected<std::vector<std::string>, std::string> read_tfrecords(std::string_view file_bytes) {
    std::vector<std::string> payloads;
    size_t position = 0;
    while (position < file_bytes.size()) {
        if (file_bytes.size() - position < 12) return std::unexpected(std::format("truncated header at {}", position));
        const char *header = file_bytes.data() + position;
        uint64_t length = load_u64(header);
        uint32_t stored_length_crc = load_u32(header + 8);
        // masked CRC per tensorflow/core/lib/hash/crc32c.h, written out here independently of crc32c_mask
        uint32_t length_crc = spc::crc32c(header, 8);
        uint32_t expected_length_crc = ((length_crc >> 15) | (length_crc << 17)) + 0xA282EAD8u;
        if (stored_length_crc != expected_length_crc) {
            return std::unexpected(std::format("length CRC mismatch at {}", position));
        }
        if (file_bytes.size() - position - 12 < length + 4) {
            return std::unexpected(std::format("truncated payload at {}", position));
        }
        std::string_view payload = file_bytes.substr(position + 12, length);
        uint32_t stored_payload_crc = load_u32(file_bytes.data() + position + 12 + length);
        uint32_t payload_crc = spc::crc32c(payload);
        uint32_t expected_payload_crc = ((payload_crc >> 15) | (payload_crc << 17)) + 0xA282EAD8u;
        if (stored_payload_crc != expected_payload_crc) {
            return std::unexpected(std::format("payload CRC mismatch at {}", position));
        }
        payloads.emplace_back(payload);
        position += 12 + length + 4;
    }
    return payloads;
}

// ---- protobuf decoder for Event / Summary / Summary.Value (only the fields our writer may produce; anything
// else is reported as an error so that unexpected bytes cannot go unnoticed)

struct DecodedSummaryValue {
    bool has_tag = false;
    std::string tag;
    bool has_simple_value = false;
    float simple_value = 0.0f;
};

struct DecodedEvent {
    bool has_wall_time = false;
    double wall_time = 0.0;
    bool has_step = false;
    int64_t step = 0;
    bool has_file_version = false;
    std::string file_version;
    bool has_summary = false;
    std::vector<DecodedSummaryValue> summary_values;
};

struct ProtobufCursor {
    std::string_view bytes;
    size_t position = 0;
};

inline std::expected<uint64_t, std::string> read_varint(ProtobufCursor &cursor) {
    uint64_t value = 0;
    for (int shift = 0; shift < 64; shift += 7) {
        if (cursor.position >= cursor.bytes.size()) return std::unexpected(std::string("truncated varint"));
        uint8_t byte = (uint8_t) cursor.bytes[cursor.position++];
        value |= (uint64_t) (byte & 0x7F) << shift;
        if ((byte & 0x80) == 0) return value;
    }
    return std::unexpected(std::string("varint longer than 10 bytes"));
}

inline std::expected<std::string_view, std::string> read_length_delimited(ProtobufCursor &cursor) {
    std::expected<uint64_t, std::string> length = read_varint(cursor);
    if (!length) return std::unexpected(length.error());
    if (cursor.bytes.size() - cursor.position < *length) return std::unexpected(std::string("truncated bytes field"));
    std::string_view field = cursor.bytes.substr(cursor.position, *length);
    cursor.position += *length;
    return field;
}

inline std::expected<std::string_view, std::string> read_fixed(ProtobufCursor &cursor, size_t size) {
    if (cursor.bytes.size() - cursor.position < size) return std::unexpected(std::string("truncated fixed field"));
    std::string_view field = cursor.bytes.substr(cursor.position, size);
    cursor.position += size;
    return field;
}

inline std::expected<DecodedSummaryValue, std::string> decode_summary_value(std::string_view bytes) {
    DecodedSummaryValue value;
    ProtobufCursor cursor{bytes};
    while (cursor.position < bytes.size()) {
        std::expected<uint64_t, std::string> key = read_varint(cursor);
        if (!key) return std::unexpected(key.error());
        if (*key == ((1u << 3) | 2u)) {  // tag, string
            auto field = read_length_delimited(cursor);
            if (!field) return std::unexpected(field.error());
            value.has_tag = true;
            value.tag = std::string(*field);
        } else if (*key == ((2u << 3) | 5u)) {  // simple_value, float (fixed32)
            auto field = read_fixed(cursor, 4);
            if (!field) return std::unexpected(field.error());
            value.has_simple_value = true;
            std::memcpy(&value.simple_value, field->data(), 4);
        } else {
            return std::unexpected(std::format("unexpected Summary.Value key {}", *key));
        }
    }
    return value;
}

inline std::expected<DecodedEvent, std::string> decode_event(std::string_view bytes) {
    DecodedEvent event;
    ProtobufCursor cursor{bytes};
    while (cursor.position < bytes.size()) {
        std::expected<uint64_t, std::string> key = read_varint(cursor);
        if (!key) return std::unexpected(key.error());
        if (*key == ((1u << 3) | 1u)) {  // wall_time, double (fixed64)
            auto field = read_fixed(cursor, 8);
            if (!field) return std::unexpected(field.error());
            event.has_wall_time = true;
            std::memcpy(&event.wall_time, field->data(), 8);
        } else if (*key == ((2u << 3) | 0u)) {  // step, int64 varint
            auto step = read_varint(cursor);
            if (!step) return std::unexpected(step.error());
            event.has_step = true;
            event.step = (int64_t) *step;
        } else if (*key == ((3u << 3) | 2u)) {  // file_version, string
            auto field = read_length_delimited(cursor);
            if (!field) return std::unexpected(field.error());
            event.has_file_version = true;
            event.file_version = std::string(*field);
        } else if (*key == ((5u << 3) | 2u)) {  // summary, Summary message
            auto summary = read_length_delimited(cursor);
            if (!summary) return std::unexpected(summary.error());
            event.has_summary = true;
            ProtobufCursor summary_cursor{*summary};
            while (summary_cursor.position < summary->size()) {
                auto summary_key = read_varint(summary_cursor);
                if (!summary_key) return std::unexpected(summary_key.error());
                if (*summary_key != ((1u << 3) | 2u)) {
                    return std::unexpected(std::format("unexpected Summary key {}", *summary_key));
                }
                auto value_bytes = read_length_delimited(summary_cursor);
                if (!value_bytes) return std::unexpected(value_bytes.error());
                auto value = decode_summary_value(*value_bytes);
                if (!value) return std::unexpected(value.error());
                event.summary_values.push_back(std::move(*value));
            }
        } else {
            return std::unexpected(std::format("unexpected Event key {}", *key));
        }
    }
    return event;
}

}  // namespace io_test
