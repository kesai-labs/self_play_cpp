// JSONL metrics writer; the format is documented in jsonl_writer.hpp.
#include "io/jsonl_writer.hpp"

#include "base/check.hpp"
#include "io/file_util.hpp"
#include "io/json.hpp"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <format>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace spc {

JsonlWriter::JsonlWriter(JsonlWriter &&other) noexcept
    : file_descriptor(std::exchange(other.file_descriptor, -1)), file_path(std::move(other.file_path)) {}

JsonlWriter &JsonlWriter::operator=(JsonlWriter &&other) noexcept {
    if (this != &other) {
        std::expected<void, std::string> closed = jsonl_close(*this);
        if (!closed) std::fprintf(stderr, "JsonlWriter: %s\n", closed.error().c_str());
        file_descriptor = std::exchange(other.file_descriptor, -1);
        file_path = std::move(other.file_path);
    }
    return *this;
}

JsonlWriter::~JsonlWriter() {
    std::expected<void, std::string> closed = jsonl_close(*this);
    if (!closed) std::fprintf(stderr, "JsonlWriter: %s\n", closed.error().c_str());
}

std::expected<JsonlWriter, std::string> jsonl_open(const std::string &path) {
    std::string directory = std::filesystem::path(path).parent_path().string();
    if (!directory.empty()) {
        std::expected<void, std::string> created = create_directories(directory);
        if (!created) return std::unexpected(created.error());
    }
    JsonlWriter writer;
    writer.file_path = path;
    // O_RDWR (not O_WRONLY) so the last byte can be read back; O_APPEND puts every write at the end of the file
    writer.file_descriptor = ::open(path.c_str(), O_RDWR | O_CREAT | O_APPEND | O_CLOEXEC, 0666);
    if (writer.file_descriptor < 0) {
        return std::unexpected(std::format("opening {} for appending failed: {}", path, errno_message(errno)));
    }
    struct stat file_status {};
    if (::fstat(writer.file_descriptor, &file_status) != 0) {
        return std::unexpected(std::format("fstat of {} failed: {}", path, errno_message(errno)));
    }
    if (file_status.st_size > 0) {
        char last_byte = 0;
        ssize_t read_count = ::pread(writer.file_descriptor, &last_byte, 1, file_status.st_size - 1);
        if (read_count != 1) {
            return std::unexpected(std::format("reading the last byte of {} failed: {}", path, errno_message(errno)));
        }
        if (last_byte != '\n') {
            // an interrupted line from an earlier run: terminate it so the next line starts on its own
            std::expected<void, std::string> written = write_all(writer.file_descriptor, "\n", 1, path);
            if (!written) return std::unexpected(written.error());
        }
    }
    return writer;
}

std::string jsonl_format_line(int64_t step, double wall_time_seconds, std::span<const JsonlMetric> metrics) {
    // duplicate or reserved names would make an object with duplicate keys, which strict readers reject
    std::vector<std::string_view> names;
    names.reserve(metrics.size());
    for (const JsonlMetric &metric : metrics) {
        SPC_CHECK(metric.name != "step" && metric.name != "wall_time", "metric name \"{}\" is reserved", metric.name);
        names.push_back(metric.name);
    }
    std::sort(names.begin(), names.end());
    for (size_t index = 1; index < names.size(); ++index) {
        SPC_CHECK(names[index - 1] != names[index], "duplicate metric name \"{}\"", names[index]);
    }

    std::string line = "{\"step\":";
    json_write_integer_to(line, step);
    line += ",\"wall_time\":";
    json_write_double_to(line, wall_time_seconds);
    for (const JsonlMetric &metric : metrics) {
        line += ',';
        json_write_string_to(line, metric.name);  // SPC_CHECKs UTF-8
        line += ':';
        json_write_double_to(line, metric.value);
    }
    line += "}\n";
    return line;
}

std::expected<void, std::string> jsonl_append(JsonlWriter &writer, int64_t step, double wall_time_seconds,
                                              std::span<const JsonlMetric> metrics) {
    SPC_CHECK(writer.file_descriptor >= 0, "jsonl_append on a closed writer");
    std::string line = jsonl_format_line(step, wall_time_seconds, metrics);
    return write_all(writer.file_descriptor, line.data(), line.size(), writer.file_path);
}

std::expected<void, std::string> jsonl_close(JsonlWriter &writer) {
    if (writer.file_descriptor < 0) return {};
    if (::close(std::exchange(writer.file_descriptor, -1)) != 0) {
        return std::unexpected(std::format("closing {} failed: {}", writer.file_path, errno_message(errno)));
    }
    return {};
}

}  // namespace spc
