// The golden update mode for safetensors goldens (SPC_UPDATE_GOLDENS=1, tools/regenerate_goldens.sh,
// tests/harness/test_harness.hpp): a test replaces a golden file's output tensors with what this repository's code
// computes and keeps every other tensor (the inputs), the order of the tensors and the metadata it does not set. What
// each file holds and which test writes which tensor: tests/golden/README.md.
#pragma once

#include "io/safetensors.hpp"
#include "tests/harness/test_harness.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <format>
#include <string>
#include <utility>
#include <vector>

namespace golden {

// New contents of one tensor: its name and dtype as the file has them, and exactly its byte count.
struct TensorBytes {
    std::string name;
    std::string dtype;
    std::vector<uint8_t> bytes;
};

template <class Element>
TensorBytes tensor_bytes(std::string name, std::string dtype, const std::vector<Element> &values) {
    TensorBytes tensor{std::move(name), std::move(dtype), std::vector<uint8_t>(values.size() * sizeof(Element))};
    if (!values.empty()) std::memcpy(tensor.bytes.data(), values.data(), tensor.bytes.size());
    return tensor;
}

// Rewrites the safetensors file at `path`: the tensors named in `replacements` get their new bytes (each must exist
// with that dtype and byte count), the metadata keys of `metadata_updates` their values (appended when new); every
// other tensor and metadata entry stays as it is, in the file's order.
inline void replace_tensors(const std::string &path, const std::vector<TensorBytes> &replacements,
                            const std::vector<std::pair<std::string, std::string>> &metadata_updates) {
    auto file = spc::safetensors_read(path);
    if (!file) test::note(file.error());
    REQUIRE(file.has_value());
    std::vector<spc::TensorEntry> tensors = file->tensors;
    for (const TensorBytes &replacement : replacements) {
        const auto entry = std::ranges::find(tensors, replacement.name, &spc::TensorEntry::name);
        if (entry == tensors.end()) test::note(std::format("golden tensor {} is not in {}", replacement.name, path));
        REQUIRE(entry != tensors.end());
        REQUIRE(entry->dtype == replacement.dtype && entry->byte_count == replacement.bytes.size());
        entry->data = replacement.bytes.data();
    }
    std::vector<std::pair<std::string, std::string>> metadata = file->metadata;
    for (const auto &[key, value] : metadata_updates) {
        const auto entry = std::ranges::find(metadata, key, &std::pair<std::string, std::string>::first);
        if (entry == metadata.end()) {
            metadata.emplace_back(key, value);
        } else {
            entry->second = value;
        }
    }
    const std::string header = spc::safetensors_build_header(tensors, metadata);
    std::string bytes(8, '\0');
    for (size_t byte = 0; byte < 8; ++byte) bytes[byte] = static_cast<char>((header.size() >> (8 * byte)) & 0xFFu);
    bytes += header;
    for (const spc::TensorEntry &tensor : tensors) {
        if (tensor.byte_count > 0) bytes.append(static_cast<const char *>(tensor.data), tensor.byte_count);
    }
    test::write_golden_file(path, bytes);
}

}  // namespace golden
