// Minimal TensorBoard event-file writer for scalars (what the reference's TensorBoardLogger writes through
// torch.utils.tensorboard.SummaryWriter.add_scalar).
//
// File: <directory>/events.out.tfevents.<unix seconds, 10 digits>.<hostname>.<pid>.<n>, the name tensorboard's
// EventFileWriter uses (n counts the writers this process opened, from 0). Created with O_EXCL, never overwritten.
//
// Records use TFRecord framing (tensorflow/core/lib/io/record_writer.cc), all integers little-endian:
//   uint64 payload length | uint32 masked CRC-32C of those 8 bytes | payload | uint32 masked CRC-32C of payload
// Payloads are hand-encoded protobuf messages (tensorboard/compat/proto/event.proto, summary.proto):
//   Event   { double wall_time = 1; int64 step = 2; string file_version = 3; Summary summary = 5; }
//   Summary { repeated Value value = 1; }    Value { string tag = 1; float simple_value = 2; }
// encoded like the official proto3 serializer: fields in number order, wall_time omitted when +0.0 and step when 0
// (proto3 defaults), simple_value always written (it is a oneof member). The first record is
// Event{wall_time, file_version = "brain.Event:2"}; every scalar is its own Event with one Summary.Value.
// A golden test checks these bytes against the official Python protobuf + RecordWriter output.
//
// Buffering: tensorboard_add_scalar only appends to `pending_records`; tensorboard_flush writes them to the file
// (no fsync). Call it after every logging step so a crash loses at most the current step.
#pragma once

#include <cstdint>
#include <expected>
#include <string>
#include <string_view>

namespace spc {

struct TensorboardWriter {
    int file_descriptor = -1;     // open event file, or -1 when closed
    std::string file_path;
    std::string pending_records;  // complete TFRecords not yet written to the file

    TensorboardWriter() = default;
    TensorboardWriter(const TensorboardWriter &) = delete;
    TensorboardWriter &operator=(const TensorboardWriter &) = delete;
    TensorboardWriter(TensorboardWriter &&other) noexcept;
    TensorboardWriter &operator=(TensorboardWriter &&other) noexcept;
    // Flushes and closes an open writer; prints to stderr if that fails (call tensorboard_close to see the error).
    ~TensorboardWriter();
};

// Seconds since the Unix epoch as a double (what Python's time.time() returns), for the wall_time arguments.
double unix_wall_time_seconds();

// Creates `directory` if needed and a new event file in it whose first record (file_version) is already written.
// `wall_time_seconds` is that record's wall time and the <unix seconds> part of the file name.
[[nodiscard]] std::expected<TensorboardWriter, std::string> tensorboard_open(const std::string &directory,
                                                                             double wall_time_seconds);
// Queues one scalar. `value` is stored as float32 (simple_value), as SummaryWriter.add_scalar does.
// SPC_CHECKs that the writer is open and `tag` is non-empty valid UTF-8.
void tensorboard_add_scalar(TensorboardWriter &writer, std::string_view tag, double value, int64_t step,
                            double wall_time_seconds);
[[nodiscard]] std::expected<void, std::string> tensorboard_flush(TensorboardWriter &writer);
// Flushes and closes. Closing a closed writer does nothing.
[[nodiscard]] std::expected<void, std::string> tensorboard_close(TensorboardWriter &writer);

// ---- encoding, exposed for tests
// Event payloads (protobuf bytes, without TFRecord framing).
std::string tensorboard_encode_file_version_event(double wall_time_seconds);
std::string tensorboard_encode_scalar_event(std::string_view tag, float value, int64_t step, double wall_time_seconds);
// Appends one framed TFRecord holding `payload` to `out`.
void tfrecord_append(std::string &out, std::string_view payload);

}  // namespace spc
