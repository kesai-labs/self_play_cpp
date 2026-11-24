// Tests of src/io/file_util: whole-file reads, complete writes, directory creation, atomic replacement and cleanup.
#include "io/file_util.hpp"
#include "tests/harness/test_harness.hpp"
#include "tests/io/io_test_util.hpp"

#include <filesystem>

namespace {

std::string write_atomically(const std::string &path, std::string_view content) {
    std::expected<spc::AtomicFileWriter, std::string> writer = spc::atomic_file_begin(path);
    if (!writer) return writer.error();
    std::expected<void, std::string> written =
        spc::write_all(writer->file_descriptor, content.data(), content.size(), writer->temporary_path);
    if (!written) return written.error();
    std::expected<void, std::string> committed = spc::atomic_file_commit(*writer);
    if (!committed) return committed.error();
    return {};
}

}  // namespace

TEST_CASE(atomic_write_creates_and_replaces) {
    std::string directory = io_test::fresh_directory("atomic_write");
    std::string path = directory + "/file.bin";
    CHECK_EQ(write_atomically(path, "first version"), "");
    CHECK_EQ(io_test::read_file(path), "first version");
    CHECK_EQ(write_atomically(path, "v2"), "");
    CHECK_EQ(io_test::read_file(path), "v2");
    std::string large(3 << 20, 'x');  // several MB, so write_all loops if the kernel splits the write
    large[12345] = 'y';
    CHECK_EQ(write_atomically(path, large), "");
    CHECK(io_test::read_file(path) == large);
    CHECK_EQ(write_atomically(path, ""), "");
    CHECK_EQ(io_test::read_file(path), "");
    // no temporary files are left behind
    CHECK_EQ(io_test::list_directory(directory).size(), 1u);
}

TEST_CASE(aborted_write_leaves_the_old_file) {
    std::string directory = io_test::fresh_directory("aborted_write");
    std::string path = directory + "/file.bin";
    CHECK_EQ(write_atomically(path, "original"), "");
    {
        std::expected<spc::AtomicFileWriter, std::string> writer = spc::atomic_file_begin(path);
        REQUIRE(writer.has_value());
        CHECK(spc::write_all(writer->file_descriptor, "partial", 7, writer->temporary_path).has_value());
        CHECK(std::filesystem::exists(writer->temporary_path));
        CHECK_EQ(io_test::list_directory(directory).size(), 2u);
        // destroyed without commit
    }
    CHECK_EQ(io_test::read_file(path), "original");
    CHECK_EQ(io_test::list_directory(directory).size(), 1u);

    std::expected<spc::AtomicFileWriter, std::string> writer = spc::atomic_file_begin(path);
    REQUIRE(writer.has_value());
    spc::AtomicFileWriter moved = std::move(*writer);
    CHECK_EQ(writer->file_descriptor, -1);
    spc::atomic_file_abort(moved);
    spc::atomic_file_abort(moved);  // idempotent
    CHECK_EQ(io_test::list_directory(directory).size(), 1u);
    CHECK(!spc::atomic_file_commit(moved).has_value());  // nothing to commit
}

TEST_CASE(errors_are_reported_not_fatal) {
    std::string directory = io_test::fresh_directory("errors");
    std::expected<spc::AtomicFileWriter, std::string> writer =
        spc::atomic_file_begin(directory + "/missing_directory/file.bin");
    REQUIRE(!writer.has_value());
    CHECK(writer.error().find("missing_directory") != std::string::npos);

    CHECK(spc::create_directories(directory + "/a/b/c").has_value());
    CHECK(std::filesystem::is_directory(directory + "/a/b/c"));
    CHECK(spc::create_directories(directory + "/a/b/c").has_value());  // already exists
    io_test::write_file(directory + "/plain_file", "x");
    CHECK(!spc::create_directories(directory + "/plain_file").has_value());
    CHECK(!spc::write_all(-1, "x", 1, "invalid descriptor").has_value());
    CHECK(!spc::errno_message(2).empty());
}

TEST_CASE(whole_files_are_read_with_every_byte) {
    std::string directory = io_test::fresh_directory("read_file");
    std::string bytes = std::string("a\0b\r\n", 5) + std::string(3 << 20, 'y');  // NUL and CR kept, several reads
    CHECK_EQ(write_atomically(directory + "/data.bin", bytes), "");
    std::expected<std::string, std::string> read = spc::read_file(directory + "/data.bin");
    REQUIRE(read.has_value());
    CHECK(*read == bytes);
    CHECK_EQ(write_atomically(directory + "/empty", ""), "");
    CHECK_EQ(spc::read_file(directory + "/empty").value_or("x"), "");
    // a missing file and a folder: errors naming the path
    std::expected<std::string, std::string> missing = spc::read_file(directory + "/missing");
    REQUIRE(!missing.has_value());
    CHECK(missing.error().starts_with("reading " + directory + "/missing failed: "));
    CHECK(!spc::read_file(directory).has_value());
}
