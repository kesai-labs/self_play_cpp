// POSIX file helpers; see file_util.hpp.
#include "io/file_util.hpp"

#include <atomic>
#include <cerrno>
#include <filesystem>
#include <format>
#include <system_error>
#include <utility>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace spc {

std::string errno_message(int error_number) { return std::error_code(error_number, std::generic_category()).message(); }

std::expected<std::string, std::string> read_file(const std::string &path) {
    const int file_descriptor = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (file_descriptor < 0) return std::unexpected(std::format("reading {} failed: {}", path, errno_message(errno)));
    std::expected<std::string, std::string> result = [&]() -> std::expected<std::string, std::string> {
        struct stat status{};
        if (::fstat(file_descriptor, &status) != 0) {
            return std::unexpected(std::format("reading {} failed: {}", path, errno_message(errno)));
        }
        if (!S_ISREG(status.st_mode)) return std::unexpected(std::format("reading {} failed: not a regular file", path));
        std::string content(static_cast<size_t>(status.st_size) + 1, '\0');  // one byte more: the end reads as 0
        size_t filled = 0;
        while (true) {
            if (filled == content.size()) content.resize(content.size() * 2);
            const ssize_t got = ::read(file_descriptor, content.data() + filled, content.size() - filled);
            if (got < 0) {
                if (errno == EINTR) continue;
                return std::unexpected(std::format("reading {} failed: {}", path, errno_message(errno)));
            }
            if (got == 0) break;
            filled += static_cast<size_t>(got);
        }
        content.resize(filled);
        return content;
    }();
    ::close(file_descriptor);
    return result;
}

std::expected<void, std::string> write_all(int file_descriptor, const void *data, size_t size,
                                           std::string_view path_for_errors) {
    const char *bytes = (const char *) data;
    size_t written = 0;
    while (written < size) {
        ssize_t result = ::write(file_descriptor, bytes + written, size - written);
        if (result < 0) {
            if (errno == EINTR) continue;
            return std::unexpected(std::format("writing {} failed: {}", path_for_errors, errno_message(errno)));
        }
        if (result == 0) return std::unexpected(std::format("writing {} failed: write returned 0", path_for_errors));
        written += (size_t) result;
    }
    return {};
}

std::expected<void, std::string> create_directories(const std::string &path) {
    std::error_code error;
    std::filesystem::create_directories(path, error);
    if (error) return std::unexpected(std::format("creating directory {} failed: {}", path, error.message()));
    if (!std::filesystem::is_directory(path, error)) {
        return std::unexpected(std::format("{} exists and is not a directory", path));
    }
    return {};
}

AtomicFileWriter::AtomicFileWriter(AtomicFileWriter &&other) noexcept
    : file_descriptor(std::exchange(other.file_descriptor, -1)),
      final_path(std::move(other.final_path)),
      temporary_path(std::move(other.temporary_path)) {}

AtomicFileWriter &AtomicFileWriter::operator=(AtomicFileWriter &&other) noexcept {
    if (this != &other) {
        atomic_file_abort(*this);
        file_descriptor = std::exchange(other.file_descriptor, -1);
        final_path = std::move(other.final_path);
        temporary_path = std::move(other.temporary_path);
    }
    return *this;
}

AtomicFileWriter::~AtomicFileWriter() { atomic_file_abort(*this); }

std::expected<AtomicFileWriter, std::string> atomic_file_begin(const std::string &final_path) {
    // pid + process-wide counter makes the name unique among live writers; O_EXCL guards against leftovers of a
    // crashed process that had the same pid
    static std::atomic<uint64_t> temporary_file_counter{0};
    for (int attempt = 0; attempt < 100; ++attempt) {
        AtomicFileWriter writer;
        writer.final_path = final_path;
        writer.temporary_path =
            std::format("{}.tmp.{}.{}", final_path, (long) ::getpid(), temporary_file_counter.fetch_add(1));
        int file_descriptor = ::open(writer.temporary_path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0666);
        if (file_descriptor >= 0) {
            writer.file_descriptor = file_descriptor;
            return writer;
        }
        if (errno != EEXIST) {
            return std::unexpected(
                std::format("creating temporary file {} failed: {}", writer.temporary_path, errno_message(errno)));
        }
    }
    return std::unexpected(std::format("could not find a free temporary file name next to {}", final_path));
}

namespace {

// fsync of the directory makes the rename itself durable. Some file systems reject fsync on directories (EINVAL);
// the rename is still atomic there, so that case is not an error.
std::expected<void, std::string> fsync_parent_directory(const std::string &path) {
    std::string directory = std::filesystem::path(path).parent_path().string();
    if (directory.empty()) directory = ".";
    int directory_descriptor = ::open(directory.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (directory_descriptor < 0) {
        return std::unexpected(std::format("opening directory {} failed: {}", directory, errno_message(errno)));
    }
    int result = ::fsync(directory_descriptor);
    int fsync_errno = errno;
    ::close(directory_descriptor);
    if (result != 0 && fsync_errno != EINVAL) {
        return std::unexpected(std::format("fsync of directory {} failed: {}", directory, errno_message(fsync_errno)));
    }
    return {};
}

}  // namespace

std::expected<void, std::string> atomic_file_commit(AtomicFileWriter &writer) {
    if (writer.file_descriptor < 0) return std::unexpected(std::string("atomic_file_commit: writer is not open"));
    if (::fsync(writer.file_descriptor) != 0) {
        std::string message = std::format("fsync of {} failed: {}", writer.temporary_path, errno_message(errno));
        atomic_file_abort(writer);
        return std::unexpected(message);
    }
    int close_result = ::close(std::exchange(writer.file_descriptor, -1));
    if (close_result != 0) {
        std::string message = std::format("closing {} failed: {}", writer.temporary_path, errno_message(errno));
        atomic_file_abort(writer);  // removes the temporary file
        return std::unexpected(message);
    }
    if (::rename(writer.temporary_path.c_str(), writer.final_path.c_str()) != 0) {
        std::string message = std::format("renaming {} to {} failed: {}", writer.temporary_path, writer.final_path,
                                          errno_message(errno));
        atomic_file_abort(writer);
        return std::unexpected(message);
    }
    writer.temporary_path.clear();
    return fsync_parent_directory(writer.final_path);
}

void atomic_file_abort(AtomicFileWriter &writer) {
    if (writer.file_descriptor >= 0) ::close(std::exchange(writer.file_descriptor, -1));
    if (!writer.temporary_path.empty()) {
        ::unlink(writer.temporary_path.c_str());
        writer.temporary_path.clear();
    }
}

}  // namespace spc
