// POSIX file helpers shared by the io writers and readers: whole-file reads, complete writes, directory creation,
// atomic file replacement.
//
// Errors with external files are returned as text (std::expected<..., std::string>), never thrown or aborted on.
#pragma once

#include <cstddef>
#include <expected>
#include <string>
#include <string_view>

namespace spc {

// Text for an errno value, for example "No such file or directory". Thread-safe.
std::string errno_message(int error_number);

// The whole content of a regular file (any bytes), retrying EINTR. Error: "reading <path> failed: <reason>".
[[nodiscard]] std::expected<std::string, std::string> read_file(const std::string &path);

// Writes all `size` bytes, retrying partial writes and EINTR. `path_for_errors` only labels the error text.
[[nodiscard]] std::expected<void, std::string> write_all(int file_descriptor, const void *data, size_t size,
                                                         std::string_view path_for_errors);

// Creates `path` and missing parents (like mkdir -p). Succeeds if the directory already exists.
[[nodiscard]] std::expected<void, std::string> create_directories(const std::string &path);

// Writes a file so that readers see either the old content or the complete new content, never a partial file,
// even after a crash or power loss:
//   1. atomic_file_begin   creates "<final_path>.tmp.<pid>.<n>" in the same directory (O_EXCL; mode 0666 & ~umask)
//   2. the caller writes through `file_descriptor` (write_all)
//   3. atomic_file_commit  fsyncs the file, closes it, renames it over final_path and fsyncs the directory
// On any failure, and in atomic_file_abort or the destructor of an uncommitted writer, the temporary file is removed.
struct AtomicFileWriter {
    int file_descriptor = -1;    // open temporary file while uncommitted, else -1
    std::string final_path;
    std::string temporary_path;  // same directory as final_path, so the rename cannot cross file systems

    AtomicFileWriter() = default;
    AtomicFileWriter(const AtomicFileWriter &) = delete;
    AtomicFileWriter &operator=(const AtomicFileWriter &) = delete;
    AtomicFileWriter(AtomicFileWriter &&other) noexcept;
    AtomicFileWriter &operator=(AtomicFileWriter &&other) noexcept;
    ~AtomicFileWriter();
};

[[nodiscard]] std::expected<AtomicFileWriter, std::string> atomic_file_begin(const std::string &final_path);
[[nodiscard]] std::expected<void, std::string> atomic_file_commit(AtomicFileWriter &writer);
// Closes and removes the temporary file. Does nothing for a committed or empty writer.
void atomic_file_abort(AtomicFileWriter &writer);

}  // namespace spc
