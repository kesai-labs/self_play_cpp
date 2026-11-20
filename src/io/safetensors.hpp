// Reader and writer for the safetensors format (https://github.com/huggingface/safetensors, README "Format").
//
// File layout:
//   bytes [0, 8)        N, unsigned 64-bit little-endian: size of the header in bytes
//   bytes [8, 8 + N)    UTF-8 JSON object, starting with '{', optionally padded with trailing spaces:
//                         "<tensor name>": {"dtype": "F32", "shape": [2, 3], "data_offsets": [begin, end]}
//                         "__metadata__": {"<key>": "<value>", ...}            (optional, string values only)
//   bytes [8 + N, end)  the data section: every tensor's bytes, little-endian, row-major (C order)
// data_offsets are relative to the data section. The tensors must tile the data section exactly: sorted by offset,
// the first begins at 0, each begins where the previous ends, the last ends at the file end (no holes, no overlap,
// no trailing bytes). end - begin must equal element count * dtype size. Shape [] is a scalar (one element); a 0
// extent is an empty tensor with begin == end. Duplicate keys are forbidden. The header is at most 100,000,000 bytes.
// These are the rules the reference Rust implementation enforces when it loads a file.
//
// Writer (safetensors_write): compact JSON header in the field order the Rust library writes (__metadata__ first,
// then per tensor dtype, shape, data_offsets), padded with spaces to a multiple of 8 bytes so the data section
// starts 8-byte aligned, tensors in the given order. The file is replaced atomically (file_util.hpp).
// Note: the Rust library sorts tensors by descending alignment; we keep the caller's order, so to keep every tensor
// aligned in the file put larger element sizes first (the reader copes either way, see below).
//
// Reader (safetensors_read): maps the file read-only and validates all of the above, returning an error text for
// any truncated or malformed file instead of crashing. Invariant of the result: every TensorEntry::data is aligned
// to its element size (a tensor whose file offset is misaligned is copied into an aligned buffer owned by
// `storage`), and stays valid while any copy of the SafetensorsFile exists.
#pragma once

#include "base/check.hpp"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace spc {

struct TensorEntry {
    std::string name;
    std::string dtype;           // F64 F32 F16 BF16 F8_E4M3 F8_E5M2 I64 I32 I16 I8 U64 U32 U16 U8 BOOL
    std::vector<int64_t> shape;  // row-major; {} is a scalar, an extent of 0 makes the tensor empty
    const void *data = nullptr;  // byte_count bytes, little-endian, row-major; may be null when byte_count == 0
    size_t byte_count = 0;       // == element count * safetensors_dtype_size_bytes(dtype)
};

// Element size in bytes of a supported dtype, or 0 if the dtype is unknown or unsupported (sub-byte and complex types).
size_t safetensors_dtype_size_bytes(std::string_view dtype);

// Product of the extents (1 for a scalar). SPC_CHECKs that no extent is negative and that the product fits int64.
int64_t tensor_element_count(std::span<const int64_t> shape);

// The header bytes safetensors_write puts between the length prefix and the data: JSON plus space padding to a
// multiple of 8. SPC_CHECKs the inputs (see safetensors_write).
std::string safetensors_build_header(std::span<const TensorEntry> tensors,
                                     std::span<const std::pair<std::string, std::string>> metadata);

// Writes `tensors` (in the given order) and `metadata` (written as __metadata__ when not empty) to `path`,
// atomically: temporary file in the same directory, fsync, rename, fsync of the directory.
// SPC_CHECKs (programming errors): supported dtype, non-negative extents, byte_count == element count * dtype size,
// data != nullptr when byte_count > 0, unique tensor names other than "__metadata__", unique metadata keys,
// valid UTF-8 everywhere. Returns an error text for I/O failures.
[[nodiscard]] std::expected<void, std::string> safetensors_write(
    const std::string &path, std::span<const TensorEntry> tensors,
    std::span<const std::pair<std::string, std::string>> metadata);

struct SafetensorsFile {
    std::vector<TensorEntry> tensors;                           // in data-offset order (the order in the file)
    std::vector<std::pair<std::string, std::string>> metadata;  // in header order
    std::shared_ptr<const void> storage;                        // owns the mapped file and any realigned copies

    // The tensor called `name`, or nullptr. Linear search.
    const TensorEntry *find(std::string_view name) const;
};

// Maps and validates the file at `path`. The error text names the file and the problem.
std::expected<SafetensorsFile, std::string> safetensors_read(const std::string &path);

// Validates a complete safetensors file held in memory, with the same rules and error texts as safetensors_read
// (without the path prefix). Takes ownership of the bytes: `storage` keeps them, so the entries cannot dangle.
std::expected<SafetensorsFile, std::string> safetensors_parse(std::string file_bytes);

// The elements of `entry` as T. SPC_CHECKs that entry.dtype == expected_dtype, that sizeof(T) is the dtype's
// element size and that the data is aligned for T. Example: tensor_entry_as_span<float>(entry, "F32").
template <class T>
std::span<const T> tensor_entry_as_span(const TensorEntry &entry, std::string_view expected_dtype) {
    SPC_CHECK(entry.dtype == expected_dtype, "tensor {} has dtype {}, expected {}", entry.name, entry.dtype,
              expected_dtype);
    SPC_CHECK(sizeof(T) == safetensors_dtype_size_bytes(entry.dtype), "tensor {}: sizeof(T) = {} does not match {}",
              entry.name, sizeof(T), entry.dtype);
    if (entry.byte_count == 0) return {};
    SPC_CHECK(reinterpret_cast<uintptr_t>(entry.data) % alignof(T) == 0, "tensor {} data is misaligned", entry.name);
    return std::span<const T>(static_cast<const T *>(entry.data), entry.byte_count / sizeof(T));
}

}  // namespace spc
