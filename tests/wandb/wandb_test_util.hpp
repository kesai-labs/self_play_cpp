// Helpers shared by the wandb tests: scratch directories and whole-file I/O with an explicit file mode.
#pragma once

#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <string_view>

#include <sys/stat.h>

#ifndef SPC_TEST_OUTPUT_DIR
#error "tests/wandb/CMakeLists.txt defines SPC_TEST_OUTPUT_DIR, a per-test scratch directory inside the build tree"
#endif

namespace wandb_test {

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

// Writes the file anew and gives it exactly `mode` (0600 for files that hold a key). An existing file is removed
// first, so one that was made read-only by an earlier call is replaced too.
inline void write_file(const std::string &path, std::string_view bytes, mode_t mode = 0644) {
    std::filesystem::remove(path);
    {
        std::ofstream stream(path, std::ios::binary | std::ios::trunc);
        stream.write(bytes.data(), (std::streamsize) bytes.size());
    }
    ::chmod(path.c_str(), mode);
}

inline void append_file(const std::string &path, std::string_view bytes) {
    std::ofstream stream(path, std::ios::binary | std::ios::app);
    stream.write(bytes.data(), (std::streamsize) bytes.size());
}

}  // namespace wandb_test
