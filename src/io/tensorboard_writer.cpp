// TensorBoard scalar event writer; the file format is documented in tensorboard_writer.hpp.
#include "io/tensorboard_writer.hpp"

#include "base/check.hpp"
#include "io/crc32c.hpp"
#include "io/file_util.hpp"
#include "io/json.hpp"

#include <atomic>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <format>
#include <utility>

#include <fcntl.h>
#include <limits.h>
#include <unistd.h>

namespace spc {

static_assert(std::endian::native == std::endian::little, "TFRecord and protobuf fixed-width fields are little-endian");

namespace {

// ---- protobuf wire format (https://protobuf.dev/programming-guides/encoding/)
enum ProtobufWireType : uint32_t { wire_varint = 0, wire_fixed64 = 1, wire_length_delimited = 2, wire_fixed32 = 5 };

// Field numbers from tensorboard/compat/proto/event.proto and summary.proto.
constexpr uint32_t event_field_wall_time = 1;     // double
constexpr uint32_t event_field_step = 2;          // int64
constexpr uint32_t event_field_file_version = 3;  // string
constexpr uint32_t event_field_summary = 5;       // Summary
constexpr uint32_t summary_field_value = 1;       // repeated Summary.Value
constexpr uint32_t summary_value_field_tag = 1;   // string
constexpr uint32_t summary_value_field_simple_value = 2;  // float

constexpr std::string_view event_file_version = "brain.Event:2";

void append_varint(std::string &out, uint64_t value) {
    while (value >= 0x80) {
        out.push_back((char) ((value & 0x7F) | 0x80));
        value >>= 7;
    }
    out.push_back((char) value);
}

void append_field_key(std::string &out, uint32_t field_number, ProtobufWireType wire_type) {
    append_varint(out, ((uint64_t) field_number << 3) | wire_type);
}

void append_little_endian(std::string &out, const void *value, size_t size) { out.append((const char *) value, size); }

void append_length_delimited(std::string &out, uint32_t field_number, std::string_view bytes) {
    append_field_key(out, field_number, wire_length_delimited);
    append_varint(out, bytes.size());
    out.append(bytes);
}

// wall_time and step have proto3 implicit presence: the official serializer skips them at their default value
// (+0.0 compared bitwise, so -0.0 is written; 0).
void append_event_header(std::string &out, double wall_time_seconds, int64_t step) {
    if (std::bit_cast<uint64_t>(wall_time_seconds) != 0) {
        append_field_key(out, event_field_wall_time, wire_fixed64);
        append_little_endian(out, &wall_time_seconds, sizeof wall_time_seconds);
    }
    if (step != 0) {
        append_field_key(out, event_field_step, wire_varint);
        append_varint(out, (uint64_t) step);  // int64: negative values are 10-byte two's complement varints
    }
}

std::string event_file_name(double wall_time_seconds) {
    static std::atomic<uint64_t> event_file_counter{0};  // like tensorboard's _global_uid
    SPC_CHECK(wall_time_seconds >= 0.0 && wall_time_seconds < 1e15, "implausible wall time {}", wall_time_seconds);
    char hostname[HOST_NAME_MAX + 1] = {};
    if (::gethostname(hostname, sizeof hostname - 1) != 0) std::snprintf(hostname, sizeof hostname, "unknown");
    // Python formats the float time with %010d, which truncates toward zero
    return std::format("events.out.tfevents.{:010d}.{}.{}.{}", (long long) wall_time_seconds, hostname,
                       (long) ::getpid(), event_file_counter.fetch_add(1));
}

}  // namespace

std::string tensorboard_encode_file_version_event(double wall_time_seconds) {
    std::string event;
    append_event_header(event, wall_time_seconds, 0);
    append_length_delimited(event, event_field_file_version, event_file_version);
    return event;
}

std::string tensorboard_encode_scalar_event(std::string_view tag, float value, int64_t step, double wall_time_seconds) {
    std::string summary_value;
    if (!tag.empty()) append_length_delimited(summary_value, summary_value_field_tag, tag);
    append_field_key(summary_value, summary_value_field_simple_value, wire_fixed32);
    append_little_endian(summary_value, &value, sizeof value);

    std::string summary;
    append_length_delimited(summary, summary_field_value, summary_value);

    std::string event;
    append_event_header(event, wall_time_seconds, step);
    append_length_delimited(event, event_field_summary, summary);
    return event;
}

void tfrecord_append(std::string &out, std::string_view payload) {
    uint64_t length = payload.size();
    char length_bytes[sizeof length];
    std::memcpy(length_bytes, &length, sizeof length);
    uint32_t length_crc = crc32c_mask(crc32c(length_bytes, sizeof length_bytes));
    uint32_t payload_crc = crc32c_mask(crc32c(payload));
    out.append(length_bytes, sizeof length_bytes);
    append_little_endian(out, &length_crc, sizeof length_crc);
    out.append(payload);
    append_little_endian(out, &payload_crc, sizeof payload_crc);
}

double unix_wall_time_seconds() {
    return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
}

TensorboardWriter::TensorboardWriter(TensorboardWriter &&other) noexcept
    : file_descriptor(std::exchange(other.file_descriptor, -1)),
      file_path(std::move(other.file_path)),
      pending_records(std::move(other.pending_records)) {}

TensorboardWriter &TensorboardWriter::operator=(TensorboardWriter &&other) noexcept {
    if (this != &other) {
        std::expected<void, std::string> closed = tensorboard_close(*this);
        if (!closed) std::fprintf(stderr, "TensorboardWriter: %s\n", closed.error().c_str());
        file_descriptor = std::exchange(other.file_descriptor, -1);
        file_path = std::move(other.file_path);
        pending_records = std::move(other.pending_records);
    }
    return *this;
}

TensorboardWriter::~TensorboardWriter() {
    std::expected<void, std::string> closed = tensorboard_close(*this);
    if (!closed) std::fprintf(stderr, "TensorboardWriter: %s\n", closed.error().c_str());
}

std::expected<TensorboardWriter, std::string> tensorboard_open(const std::string &directory, double wall_time_seconds) {
    std::expected<void, std::string> created = create_directories(directory);
    if (!created) return std::unexpected(created.error());
    TensorboardWriter writer;
    writer.file_path = directory + "/" + event_file_name(wall_time_seconds);
    writer.file_descriptor = ::open(writer.file_path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0666);
    if (writer.file_descriptor < 0) {
        return std::unexpected(
            std::format("creating event file {} failed: {}", writer.file_path, errno_message(errno)));
    }
    tfrecord_append(writer.pending_records, tensorboard_encode_file_version_event(wall_time_seconds));
    std::expected<void, std::string> flushed = tensorboard_flush(writer);
    if (!flushed) return std::unexpected(flushed.error());
    return writer;
}

void tensorboard_add_scalar(TensorboardWriter &writer, std::string_view tag, double value, int64_t step,
                            double wall_time_seconds) {
    SPC_CHECK(writer.file_descriptor >= 0, "tensorboard_add_scalar on a closed writer (tag {})", tag);
    SPC_CHECK(!tag.empty(), "tensorboard_add_scalar: empty tag");
    SPC_CHECK(utf8_is_valid(tag), "tensorboard_add_scalar: tag is not valid UTF-8");  // proto3 strings must be
    std::string event = tensorboard_encode_scalar_event(tag, (float) value, step, wall_time_seconds);
    tfrecord_append(writer.pending_records, event);
}

std::expected<void, std::string> tensorboard_flush(TensorboardWriter &writer) {
    if (writer.pending_records.empty()) return {};
    if (writer.file_descriptor < 0) return std::unexpected(std::string("tensorboard_flush on a closed writer"));
    std::expected<void, std::string> written = write_all(writer.file_descriptor, writer.pending_records.data(),
                                                         writer.pending_records.size(), writer.file_path);
    // Drop the records even on failure: after a partial write, retrying would duplicate the records that made it.
    writer.pending_records.clear();
    return written;
}

std::expected<void, std::string> tensorboard_close(TensorboardWriter &writer) {
    if (writer.file_descriptor < 0) return {};
    std::expected<void, std::string> flushed = tensorboard_flush(writer);
    if (::close(std::exchange(writer.file_descriptor, -1)) != 0 && flushed) {
        return std::unexpected(std::format("closing {} failed: {}", writer.file_path, errno_message(errno)));
    }
    return flushed;
}

}  // namespace spc
