// Tests of src/io/tensorboard_writer: protobuf bytes, TFRecord framing, and event files read back record by record
// with the independent reader in io_test_util.hpp (checks both CRCs, decodes every field).
#include "io/tensorboard_writer.hpp"
#include "tests/harness/test_harness.hpp"
#include "tests/io/io_test_util.hpp"

#include <bit>
#include <cmath>
#include <limits>
#include <unistd.h>

namespace {

std::string little_endian_bytes(const void *value, size_t size) { return std::string((const char *) value, size); }

std::vector<io_test::DecodedEvent> read_events(const std::string &path) {
    std::expected<std::vector<std::string>, std::string> records = io_test::read_tfrecords(io_test::read_file(path));
    if (!records) {
        test::note(records.error());
        throw test::AbortTestCase{};
    }
    std::vector<io_test::DecodedEvent> events;
    for (const std::string &record : *records) {
        std::expected<io_test::DecodedEvent, std::string> event = io_test::decode_event(record);
        if (!event) {
            test::note(event.error());
            throw test::AbortTestCase{};
        }
        events.push_back(std::move(*event));
    }
    return events;
}

}  // namespace

TEST_CASE(file_version_event_bytes) {
    double wall_time = 1.5;
    std::string expected = "\x09" + little_endian_bytes(&wall_time, 8) + "\x1a\x0d" + "brain.Event:2";
    CHECK(spc::tensorboard_encode_file_version_event(1.5) == expected);
    // wall_time 0 is the proto3 default and is left out
    CHECK(spc::tensorboard_encode_file_version_event(0.0) == std::string("\x1a\x0d") + "brain.Event:2");
}

TEST_CASE(scalar_event_bytes) {
    float value = 1.0f;
    std::string summary_value = std::string("\x0a\x01" "a" "\x15", 4) + little_endian_bytes(&value, 4);
    std::string summary = std::string("\x0a\x08", 2) + summary_value;
    std::string expected = std::string("\x10\x03\x2a\x0a", 4) + summary;
    CHECK(spc::tensorboard_encode_scalar_event("a", 1.0f, 3, 0.0) == expected);

    // negative steps are 10-byte two's complement varints; step 0 is left out
    std::expected<io_test::DecodedEvent, std::string> negative =
        io_test::decode_event(spc::tensorboard_encode_scalar_event("t", 0.0f, -1, 2.0));
    REQUIRE(negative.has_value());
    CHECK(negative->has_step);
    CHECK_EQ(negative->step, -1);
    CHECK(negative->has_wall_time);
    CHECK_EQ(negative->wall_time, 2.0);
    REQUIRE(negative->summary_values.size() == 1u);
    CHECK(negative->summary_values[0].has_simple_value);  // 0.0 is still written (oneof member)
    CHECK_EQ(negative->summary_values[0].simple_value, 0.0f);
    std::string encoded = spc::tensorboard_encode_scalar_event("t", 0.0f, -1, 0.0);
    CHECK_EQ(encoded.substr(0, 11), std::string("\x10\xff\xff\xff\xff\xff\xff\xff\xff\xff\x01", 11));
    std::expected<io_test::DecodedEvent, std::string> zero_step =
        io_test::decode_event(spc::tensorboard_encode_scalar_event("t", 1.0f, 0, 0.0));
    REQUIRE(zero_step.has_value());
    CHECK(!zero_step->has_step && !zero_step->has_wall_time);

    // a long tag needs a multi-byte length varint
    std::string long_tag(300, 'x');
    std::expected<io_test::DecodedEvent, std::string> long_event =
        io_test::decode_event(spc::tensorboard_encode_scalar_event(long_tag, 2.5f, int64_t(1) << 40, 1.0));
    REQUIRE(long_event.has_value());
    REQUIRE(long_event->summary_values.size() == 1u);
    CHECK_EQ(long_event->summary_values[0].tag, long_tag);
    CHECK_EQ(long_event->summary_values[0].simple_value, 2.5f);
    CHECK_EQ(long_event->step, int64_t(1) << 40);
}

TEST_CASE(tfrecord_framing_and_crc_checks) {
    std::string records;
    spc::tfrecord_append(records, "abc");
    spc::tfrecord_append(records, "");
    CHECK_EQ(records.size(), (8u + 4u + 3u + 4u) + (8u + 4u + 0u + 4u));
    uint64_t length = 0;
    std::memcpy(&length, records.data(), 8);
    CHECK_EQ(length, 3u);
    CHECK_EQ(io_test::load_u32(records.data() + 8), spc::crc32c_mask(spc::crc32c(records.data(), 8)));
    CHECK_EQ(io_test::load_u32(records.data() + 15), spc::crc32c_mask(spc::crc32c(std::string_view("abc"))));
    std::expected<std::vector<std::string>, std::string> read = io_test::read_tfrecords(records);
    REQUIRE(read.has_value());
    CHECK(*read == (std::vector<std::string>{"abc", ""}));

    // the test reader really checks both CRCs (otherwise the file tests below would prove little)
    std::string bad_length_crc = records;
    bad_length_crc[8] ^= 1;
    CHECK(!io_test::read_tfrecords(bad_length_crc).has_value());
    std::string bad_payload = records;
    bad_payload[12] ^= 1;
    CHECK(!io_test::read_tfrecords(bad_payload).has_value());
    CHECK(!io_test::read_tfrecords(std::string_view(records).substr(0, records.size() - 1)).has_value());
}

TEST_CASE(writer_produces_readable_event_file) {
    std::string directory = io_test::fresh_directory("events") + "/nested/run";  // created by tensorboard_open
    std::expected<spc::TensorboardWriter, std::string> writer = spc::tensorboard_open(directory, 1700000000.75);
    if (!writer) test::note(writer.error());
    REQUIRE(writer.has_value());

    // name: events.out.tfevents.<10-digit seconds>.<hostname>.<pid>.<counter>
    char hostname[256] = {};
    ::gethostname(hostname, sizeof hostname - 1);
    std::string prefix = std::format("{}/events.out.tfevents.1700000000.{}.{}.", directory, hostname, (long) ::getpid());
    CHECK(writer->file_path.starts_with(prefix));
    std::string counter = writer->file_path.substr(prefix.size());
    CHECK(!counter.empty() && counter.find_first_not_of("0123456789") == std::string::npos);

    // the file_version record is on disk right after open
    std::vector<io_test::DecodedEvent> header_only = read_events(writer->file_path);
    REQUIRE(header_only.size() == 1u);
    CHECK(header_only[0].has_file_version);
    CHECK_EQ(header_only[0].file_version, "brain.Event:2");
    CHECK_EQ(header_only[0].wall_time, 1700000000.75);
    CHECK(!header_only[0].has_step);
    CHECK(!header_only[0].has_summary);

    struct Scalar {
        std::string tag;
        double value;
        int64_t step;
        double wall_time;
    };
    const std::vector<Scalar> scalars = {
        {"SPS", 123456.789, 0, 1700000001.0},
        {"losses/policy_loss", -0.015625, 1024, 1700000001.5},
        {"environment/score", std::numeric_limits<double>::quiet_NaN(), 2048, 1700000002.0},
        {"learning_rate", 3e-4, int64_t(1) << 40, 1700000002.5},
        {"environment/gr\xc3\xb6\xc3\x9f" "e", -std::numeric_limits<double>::infinity(), -5, 1700000003.0},
    };
    for (const Scalar &scalar : scalars) {
        spc::tensorboard_add_scalar(*writer, scalar.tag, scalar.value, scalar.step, scalar.wall_time);
    }
    CHECK_EQ(read_events(writer->file_path).size(), 1u);  // queued, not yet written
    REQUIRE(spc::tensorboard_flush(*writer).has_value());
    CHECK(writer->pending_records.empty());

    std::vector<io_test::DecodedEvent> events = read_events(writer->file_path);
    REQUIRE(events.size() == 1 + scalars.size());
    for (size_t index = 0; index < scalars.size(); ++index) {
        const io_test::DecodedEvent &event = events[1 + index];
        const Scalar &scalar = scalars[index];
        CHECK(!event.has_file_version);
        CHECK(event.has_summary);
        CHECK_EQ(event.wall_time, scalar.wall_time);
        CHECK_EQ(event.step, scalar.step);
        CHECK_EQ(event.has_step, scalar.step != 0);
        REQUIRE(event.summary_values.size() == 1u);
        CHECK_EQ(event.summary_values[0].tag, scalar.tag);
        CHECK(event.summary_values[0].has_simple_value);
        float expected = (float) scalar.value;
        CHECK_EQ(std::bit_cast<uint32_t>(event.summary_values[0].simple_value), std::bit_cast<uint32_t>(expected));
    }

    // more scalars after a flush append; close flushes; closing twice is fine
    spc::tensorboard_add_scalar(*writer, "SPS", 1.0, 7, 1700000004.0);
    REQUIRE(spc::tensorboard_close(*writer).has_value());
    CHECK_EQ(writer->file_descriptor, -1);
    CHECK(spc::tensorboard_close(*writer).has_value());
    CHECK_EQ(read_events(writer->file_path).size(), 2 + scalars.size());
}

TEST_CASE(each_writer_gets_its_own_file) {
    std::string directory = io_test::fresh_directory("two_writers");
    std::expected<spc::TensorboardWriter, std::string> first = spc::tensorboard_open(directory, 1700000000.0);
    std::expected<spc::TensorboardWriter, std::string> second = spc::tensorboard_open(directory, 1700000000.0);
    REQUIRE(first.has_value() && second.has_value());
    CHECK(first->file_path != second->file_path);
    CHECK_EQ(io_test::list_directory(directory).size(), 2u);
}

TEST_CASE(destructor_and_move_flush_pending_records) {
    std::string directory = io_test::fresh_directory("destructor");
    std::string path;
    {
        std::expected<spc::TensorboardWriter, std::string> opened = spc::tensorboard_open(directory, 1700000000.0);
        REQUIRE(opened.has_value());
        spc::TensorboardWriter writer = std::move(*opened);
        CHECK_EQ(opened->file_descriptor, -1);
        path = writer.file_path;
        spc::tensorboard_add_scalar(writer, "x", 2.0, 1, 1700000000.5);
        spc::TensorboardWriter moved_again;
        moved_again = std::move(writer);
        spc::tensorboard_add_scalar(moved_again, "y", 3.0, 2, 1700000000.5);
        // moved_again's destructor flushes both scalars
    }
    std::vector<io_test::DecodedEvent> events = read_events(path);
    REQUIRE(events.size() == 3u);
    CHECK_EQ(events[1].summary_values[0].tag, "x");
    CHECK_EQ(events[2].summary_values[0].tag, "y");
}

TEST_CASE(open_errors_are_reported) {
    std::string directory = io_test::fresh_directory("open_errors");
    io_test::write_file(directory + "/not_a_directory", "x");
    std::expected<spc::TensorboardWriter, std::string> writer =
        spc::tensorboard_open(directory + "/not_a_directory", 1700000000.0);
    REQUIRE(!writer.has_value());
    CHECK(writer.error().find("not_a_directory") != std::string::npos);
    CHECK(spc::unix_wall_time_seconds() > 1.7e9);
}
