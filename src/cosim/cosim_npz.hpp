// numpy's .npz files (np.savez_compressed): a ZIP archive with one deflated .npy file per array. The co-sim's world
// log is one (shadow_ego.py _write_world_log), read by scripts/eval/analyze_carla_cosim.py with np.load. The files are
// numpy's format, not numpy's bytes: the archive carries no timestamps and the .npy headers are numpy's text.
#pragma once

#include <cstdint>
#include <expected>
#include <string>
#include <vector>

namespace spc {

struct NpyArray {
    std::string name;             // the member is <name>.npy
    std::string descr;            // numpy's dtype string: "<f4", "<f8", "|i1", "<i4", "<U<n>"
    std::vector<int64_t> shape;   // empty: a 0-d array
    std::vector<uint8_t> bytes;   // C order, little-endian
};

template <class T>
NpyArray npy_array(std::string name, std::string descr, std::vector<int64_t> shape, const std::vector<T> &values) {
    NpyArray array{std::move(name), std::move(descr), std::move(shape), {}};
    array.bytes.resize(values.size() * sizeof(T));
    if (!values.empty()) __builtin_memcpy(array.bytes.data(), values.data(), array.bytes.size());
    return array;
}
// A 0-d unicode array of a string (np.array("..."): dtype <U<length>, UTF-32LE); text must be ASCII here.
NpyArray npy_string(std::string name, const std::string &text);

// The .npy bytes of one array (format 1.0, header padded to a multiple of 64 bytes).
std::vector<uint8_t> npy_bytes(const NpyArray &array);

// Writes the archive atomically (temporary file, rename).
std::expected<void, std::string> npz_write(const std::string &path, const std::vector<NpyArray> &arrays);

}  // namespace spc
