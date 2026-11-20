// Tests of src/io/jsonl_writer: exact line format, append on reopen, recovery from a partial last line, and every
// written line parsed back with src/io/json.
#include "io/json.hpp"
#include "io/jsonl_writer.hpp"
#include "tests/harness/test_harness.hpp"
#include "tests/io/io_test_util.hpp"

#include <limits>
#include <sstream>

namespace {

std::vector<std::string> lines_of(const std::string &text) {
    std::vector<std::string> lines;
    std::istringstream stream(text);
    for (std::string line; std::getline(stream, line);) lines.push_back(line);
    return lines;
}

}  // namespace

TEST_CASE(line_format_is_exact) {
    const spc::JsonlMetric metrics[] = {
        {"SPS", 1000.0},
        {"losses/policy_loss", -0.25},
        {"environment/nan", std::numeric_limits<double>::quiet_NaN()},
        {"environment/inf", std::numeric_limits<double>::infinity()},
        {"tiny", 1e-300},
        {"quote\"d", 0.1},
    };
    CHECK_EQ(spc::jsonl_format_line(5, 1700000000.5, metrics),
             "{\"step\":5,\"wall_time\":1700000000.5,\"SPS\":1000.0,\"losses/policy_loss\":-0.25,"
             "\"environment/nan\":null,\"environment/inf\":null,\"tiny\":1e-300,\"quote\\\"d\":0.1}\n");
    CHECK_EQ(spc::jsonl_format_line(-1, 0.0, {}), "{\"step\":-1,\"wall_time\":0.0}\n");
}

TEST_CASE(appends_and_reopens) {
    std::string path = io_test::fresh_directory("append") + "/logs/run/metrics.jsonl";  // parents are created
    {
        std::expected<spc::JsonlWriter, std::string> writer = spc::jsonl_open(path);
        if (!writer) test::note(writer.error());
        REQUIRE(writer.has_value());
        for (int64_t step = 0; step < 3; ++step) {
            const spc::JsonlMetric metrics[] = {{"SPS", 100.5 * (double) step}, {"losses/value_loss", 1.0 / 3.0}};
            REQUIRE(spc::jsonl_append(*writer, step * 1000, 1700000000.0 + (double) step, metrics).has_value());
        }
        // every line is in the file immediately (no user-space buffering)
        CHECK_EQ(lines_of(io_test::read_file(path)).size(), 3u);
        REQUIRE(spc::jsonl_close(*writer).has_value());
        CHECK(spc::jsonl_close(*writer).has_value());
    }
    {
        // resume: reopening appends
        std::expected<spc::JsonlWriter, std::string> writer = spc::jsonl_open(path);
        REQUIRE(writer.has_value());
        const spc::JsonlMetric metrics[] = {{"SPS", 7.0}};
        REQUIRE(spc::jsonl_append(*writer, 3000, 1700000003.0, metrics).has_value());
        spc::JsonlWriter moved = std::move(*writer);
        REQUIRE(spc::jsonl_append(moved, 4000, 1700000004.0, metrics).has_value());
    }
    std::vector<std::string> lines = lines_of(io_test::read_file(path));
    REQUIRE(lines.size() == 5u);
    for (size_t index = 0; index < lines.size(); ++index) {
        std::expected<spc::JsonValue, spc::JsonParseError> parsed = spc::json_parse(lines[index]);
        REQUIRE(parsed.has_value());
        REQUIRE(parsed->kind == spc::JsonKind::object);
        CHECK_EQ(parsed->object_members[0].key, "step");
        CHECK_EQ(parsed->object_members[1].key, "wall_time");
        const spc::JsonValue *step = spc::json_find(*parsed, "step");
        REQUIRE(step != nullptr && step->kind == spc::JsonKind::integer);
        CHECK_EQ(step->integer_value, (int64_t) index * 1000);
        const spc::JsonValue *wall_time = spc::json_find(*parsed, "wall_time");
        REQUIRE(wall_time != nullptr && wall_time->kind == spc::JsonKind::number);
        CHECK_EQ(wall_time->number_value, 1700000000.0 + (double) index);
        const spc::JsonValue *sps = spc::json_find(*parsed, "SPS");
        REQUIRE(sps != nullptr && sps->kind == spc::JsonKind::number);
        CHECK_EQ(sps->number_value, index < 3 ? 100.5 * (double) index : 7.0);
    }
    const spc::JsonValue *third = nullptr;
    std::expected<spc::JsonValue, spc::JsonParseError> first_line = spc::json_parse(lines[0]);
    REQUIRE(first_line.has_value());
    third = spc::json_find(*first_line, "losses/value_loss");
    REQUIRE(third != nullptr);
    CHECK_EQ(third->number_value, 1.0 / 3.0);  // shortest round-trip representation is exact
}

TEST_CASE(partial_last_line_is_terminated_on_reopen) {
    std::string path = io_test::fresh_directory("partial") + "/metrics.jsonl";
    io_test::write_file(path, "{\"step\":1,\"wall_time\":1.0}\n{\"step\":2,\"wall");  // crash mid-line
    {
        std::expected<spc::JsonlWriter, std::string> writer = spc::jsonl_open(path);
        REQUIRE(writer.has_value());
        REQUIRE(spc::jsonl_append(*writer, 3, 3.0, {}).has_value());
    }
    std::vector<std::string> lines = lines_of(io_test::read_file(path));
    REQUIRE(lines.size() == 3u);
    CHECK(spc::json_parse(lines[0]).has_value());
    CHECK_EQ(lines[1], "{\"step\":2,\"wall");  // kept as it was, on its own line
    CHECK(!spc::json_parse(lines[1]).has_value());
    CHECK_EQ(lines[2], "{\"step\":3,\"wall_time\":3.0}");

    // an empty existing file gets no extra newline
    std::string empty_path = io_test::fresh_directory("empty_existing") + "/metrics.jsonl";
    io_test::write_file(empty_path, "");
    {
        std::expected<spc::JsonlWriter, std::string> writer = spc::jsonl_open(empty_path);
        REQUIRE(writer.has_value());
        REQUIRE(spc::jsonl_append(*writer, 1, 1.0, {}).has_value());
    }
    CHECK_EQ(io_test::read_file(empty_path), "{\"step\":1,\"wall_time\":1.0}\n");
}

TEST_CASE(open_errors_are_reported) {
    std::string directory = io_test::fresh_directory("open_errors");
    io_test::write_file(directory + "/file", "x");
    std::expected<spc::JsonlWriter, std::string> under_file = spc::jsonl_open(directory + "/file/metrics.jsonl");
    CHECK(!under_file.has_value());
    std::expected<spc::JsonlWriter, std::string> is_directory = spc::jsonl_open(directory);
    REQUIRE(!is_directory.has_value());
    CHECK(is_directory.error().find(directory) != std::string::npos);
}
