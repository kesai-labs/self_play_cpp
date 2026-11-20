// safetensors reader and writer; the format and the invariants are documented in safetensors.hpp.
#include "io/safetensors.hpp"

#include "io/file_util.hpp"
#include "io/json.hpp"

#include <algorithm>
#include <bit>
#include <cstring>
#include <format>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace spc {

static_assert(std::endian::native == std::endian::little,
              "safetensors stores little-endian data; this code copies bytes without swapping");

namespace {

// The reference implementation's limit (MAX_HEADER_SIZE in safetensors/src/tensor.rs).
constexpr uint64_t safetensors_max_header_bytes = 100'000'000;
constexpr size_t safetensors_length_prefix_bytes = 8;
constexpr std::string_view safetensors_metadata_key = "__metadata__";

struct SafetensorsDtype {
    std::string_view name;
    size_t size_bytes;
};

// Byte-sized dtypes only: sub-byte (F4, F6_*) and complex (C64) dtypes of the spec are not supported.
constexpr SafetensorsDtype safetensors_dtypes[] = {
    {"F64", 8}, {"F32", 4}, {"F16", 2}, {"BF16", 2}, {"F8_E4M3", 1}, {"F8_E5M2", 1}, {"I64", 8}, {"I32", 4},
    {"I16", 2}, {"I8", 1},  {"U64", 8}, {"U32", 4},  {"U16", 2},     {"U8", 1},      {"BOOL", 1},
};

// Product of the extents; false on a negative extent or when the product exceeds int64. Overflow is checked at
// every step (as the Rust reader does), so [2^40, 2^40, 0] is an error although its product is 0.
bool checked_element_count(std::span<const int64_t> shape, uint64_t &element_count) {
    uint64_t count = 1;
    for (int64_t extent : shape) {
        if (extent < 0) return false;
        if (__builtin_mul_overflow(count, (uint64_t) extent, &count)) return false;
        if (count > (uint64_t) INT64_MAX) return false;
    }
    element_count = count;
    return true;
}

// Owner of everything TensorEntry::data points to in a SafetensorsFile. Lives on the heap behind a shared_ptr and is
// never moved, so pointers into owned_bytes (even into its small-string buffer) stay valid.
struct SafetensorsStorage {
    void *mapped_address = nullptr;  // read-only private mapping of the whole file (safetensors_read), or null
    size_t mapped_size = 0;
    std::string owned_bytes;                       // the file bytes given to safetensors_parse
    std::unique_ptr<std::byte[]> realigned_bytes;  // copies of tensors whose address is misaligned

    SafetensorsStorage() = default;
    SafetensorsStorage(const SafetensorsStorage &) = delete;
    SafetensorsStorage &operator=(const SafetensorsStorage &) = delete;
    ~SafetensorsStorage() {
        if (mapped_address != nullptr) ::munmap(mapped_address, mapped_size);
    }
};

// Non-null, maximally aligned address for empty tensors, so consumers never see a null or misaligned pointer.
alignas(16) const std::byte empty_tensor_placeholder[16] = {};

struct ParsedTensorInfo {
    size_t header_index = 0;  // position in the header, for a deterministic order among equal offsets
    TensorEntry entry;
    uint64_t begin = 0;  // data_offsets, relative to the data section
    uint64_t end = 0;
    size_t element_size_bytes = 0;
};

std::expected<uint64_t, std::string> read_non_negative_integer(const JsonValue &value, std::string_view what) {
    if (value.kind != JsonKind::integer || value.integer_value < 0) {
        return std::unexpected(std::format("{} must be a non-negative integer (found {})", what,
                                           value.kind == JsonKind::integer ? json_write(value)
                                                                           : json_kind_name(value.kind)));
    }
    return (uint64_t) value.integer_value;
}

std::expected<ParsedTensorInfo, std::string> parse_tensor_info(const std::string &name, const JsonValue &info) {
    if (info.kind != JsonKind::object) {
        return std::unexpected(std::format("tensor \"{}\": header entry is a {}, expected an object", name,
                                           json_kind_name(info.kind)));
    }
    for (const JsonMember &member : info.object_members) {
        if (member.key != "dtype" && member.key != "shape" && member.key != "data_offsets") {
            return std::unexpected(std::format("tensor \"{}\": unknown field \"{}\"", name, member.key));
        }
    }
    const JsonValue *dtype = json_find(info, "dtype");
    const JsonValue *shape = json_find(info, "shape");
    const JsonValue *data_offsets = json_find(info, "data_offsets");
    if (dtype == nullptr || shape == nullptr || data_offsets == nullptr) {
        return std::unexpected(std::format("tensor \"{}\": needs the fields dtype, shape and data_offsets", name));
    }

    ParsedTensorInfo parsed;
    parsed.entry.name = name;
    if (dtype->kind != JsonKind::string) {
        return std::unexpected(std::format("tensor \"{}\": dtype must be a string", name));
    }
    parsed.entry.dtype = dtype->string_value;
    parsed.element_size_bytes = safetensors_dtype_size_bytes(parsed.entry.dtype);
    if (parsed.element_size_bytes == 0) {
        return std::unexpected(std::format("tensor \"{}\": unsupported dtype \"{}\"", name, parsed.entry.dtype));
    }

    if (shape->kind != JsonKind::array) {
        return std::unexpected(std::format("tensor \"{}\": shape must be an array", name));
    }
    for (const JsonValue &extent : shape->array_items) {
        auto value = read_non_negative_integer(extent, std::format("tensor \"{}\": shape extent", name));
        if (!value) return std::unexpected(value.error());
        if (*value > (uint64_t) INT64_MAX) return std::unexpected(std::format("tensor \"{}\": extent too large", name));
        parsed.entry.shape.push_back((int64_t) *value);
    }

    if (data_offsets->kind != JsonKind::array || data_offsets->array_items.size() != 2) {
        return std::unexpected(std::format("tensor \"{}\": data_offsets must be an array of two integers", name));
    }
    std::string offsets_label = std::format("tensor \"{}\": data_offsets", name);
    auto begin = read_non_negative_integer(data_offsets->array_items[0], offsets_label);
    if (!begin) return std::unexpected(begin.error());
    auto end = read_non_negative_integer(data_offsets->array_items[1], offsets_label);
    if (!end) return std::unexpected(end.error());
    if (*begin > *end) {
        return std::unexpected(std::format("tensor \"{}\": data_offsets [{}, {}] has begin > end", name, *begin, *end));
    }
    parsed.begin = *begin;
    parsed.end = *end;

    uint64_t element_count = 0;
    uint64_t expected_bytes = 0;
    if (!checked_element_count(parsed.entry.shape, element_count) ||
        __builtin_mul_overflow(element_count, (uint64_t) parsed.element_size_bytes, &expected_bytes)) {
        return std::unexpected(std::format("tensor \"{}\": element count of the shape overflows", name));
    }
    if (parsed.end - parsed.begin != expected_bytes) {
        return std::unexpected(std::format("tensor \"{}\": data_offsets [{}, {}] span {} bytes, but shape and dtype {} "
                                           "need {} bytes",
                                           name, parsed.begin, parsed.end, parsed.end - parsed.begin,
                                           parsed.entry.dtype, expected_bytes));
    }
    parsed.entry.byte_count = (size_t) expected_bytes;
    return parsed;
}

std::expected<SafetensorsFile, std::string> parse_with_storage(std::span<const std::byte> file_bytes,
                                                               std::shared_ptr<SafetensorsStorage> storage) {
    if (file_bytes.size() < safetensors_length_prefix_bytes) {
        return std::unexpected(std::format("file has {} bytes, shorter than the 8-byte header length prefix",
                                           file_bytes.size()));
    }
    uint64_t header_bytes = 0;
    std::memcpy(&header_bytes, file_bytes.data(), sizeof header_bytes);  // little-endian host (static_assert above)
    uint64_t bytes_after_prefix = file_bytes.size() - safetensors_length_prefix_bytes;
    if (header_bytes > safetensors_max_header_bytes) {
        return std::unexpected(std::format("header length {} exceeds the format's limit of {} bytes", header_bytes,
                                           safetensors_max_header_bytes));
    }
    if (header_bytes > bytes_after_prefix) {
        return std::unexpected(std::format("header length {} exceeds the {} bytes that follow the length prefix "
                                           "(truncated file?)",
                                           header_bytes, bytes_after_prefix));
    }
    std::string_view header_text((const char *) file_bytes.data() + safetensors_length_prefix_bytes,
                                 (size_t) header_bytes);
    if (header_text.empty() || header_text[0] != '{') {
        return std::unexpected(std::string("header does not start with '{'"));
    }
    std::expected<JsonValue, JsonParseError> header = json_parse(header_text);
    if (!header) {
        // offsets in the message are file offsets
        return std::unexpected(std::format("header is not valid JSON at file byte {}: {}",
                                           header.error().byte_offset + safetensors_length_prefix_bytes,
                                           header.error().message));
    }
    if (header->kind != JsonKind::object) return std::unexpected(std::string("header is not a JSON object"));

    const std::byte *data_section = file_bytes.data() + safetensors_length_prefix_bytes + header_bytes;
    const uint64_t data_section_bytes = bytes_after_prefix - header_bytes;

    SafetensorsFile result;
    std::vector<ParsedTensorInfo> parsed_tensors;
    parsed_tensors.reserve(header->object_members.size());
    for (const JsonMember &member : header->object_members) {
        if (member.key == safetensors_metadata_key) {
            if (member.value.kind != JsonKind::object) {
                return std::unexpected(std::string("__metadata__ must be an object of strings"));
            }
            for (const JsonMember &metadata_member : member.value.object_members) {
                if (metadata_member.value.kind != JsonKind::string) {
                    return std::unexpected(std::format("__metadata__ value of \"{}\" is a {}, expected a string",
                                                       metadata_member.key,
                                                       json_kind_name(metadata_member.value.kind)));
                }
                result.metadata.emplace_back(metadata_member.key, metadata_member.value.string_value);
            }
            continue;
        }
        std::expected<ParsedTensorInfo, std::string> parsed = parse_tensor_info(member.key, member.value);
        if (!parsed) return std::unexpected(parsed.error());
        parsed->header_index = parsed_tensors.size();
        parsed_tensors.push_back(std::move(*parsed));
    }

    // the tensors must tile [0, data_section_bytes) exactly
    auto by_offsets = [](const ParsedTensorInfo &left, const ParsedTensorInfo &right) {
        if (left.begin != right.begin) return left.begin < right.begin;
        if (left.end != right.end) return left.end < right.end;
        return left.header_index < right.header_index;
    };
    std::sort(parsed_tensors.begin(), parsed_tensors.end(), by_offsets);
    uint64_t expected_begin = 0;
    for (const ParsedTensorInfo &parsed : parsed_tensors) {
        if (parsed.begin != expected_begin) {
            return std::unexpected(std::format(
                "tensor \"{}\": data_offsets [{}, {}] {} the previous tensor, which ends at {} (tensors must tile the "
                "data section without holes or overlap)",
                parsed.entry.name, parsed.begin, parsed.end,
                parsed.begin < expected_begin ? "overlap" : "leave a hole after", expected_begin));
        }
        if (parsed.end > data_section_bytes) {
            return std::unexpected(std::format(
                "tensor \"{}\": data_offsets [{}, {}] extend past the end of the {}-byte data section (truncated file?)",
                parsed.entry.name, parsed.begin, parsed.end, data_section_bytes));
        }
        expected_begin = parsed.end;
    }
    if (expected_begin != data_section_bytes) {
        return std::unexpected(std::format("the tensors cover {} bytes but the data section has {} bytes (trailing "
                                           "bytes are not allowed)",
                                           expected_begin, data_section_bytes));
    }

    // point the entries at their bytes; copy the ones whose address is misaligned for their element size
    constexpr size_t realigned_alignment = 16;  // >= every element size, <= new[]'s guaranteed alignment
    static_assert(realigned_alignment <= __STDCPP_DEFAULT_NEW_ALIGNMENT__);
    size_t realigned_total_bytes = 0;
    for (const ParsedTensorInfo &parsed : parsed_tensors) {
        uintptr_t address = (uintptr_t) (data_section + parsed.begin);
        if (parsed.entry.byte_count > 0 && address % parsed.element_size_bytes != 0) {
            realigned_total_bytes = (realigned_total_bytes + realigned_alignment - 1) / realigned_alignment *
                                        realigned_alignment +
                                    parsed.entry.byte_count;
        }
    }
    if (realigned_total_bytes > 0) {
        storage->realigned_bytes = std::make_unique_for_overwrite<std::byte[]>(realigned_total_bytes);
    }
    size_t realigned_offset = 0;
    result.tensors.reserve(parsed_tensors.size());
    for (ParsedTensorInfo &parsed : parsed_tensors) {
        const std::byte *source = data_section + parsed.begin;
        if (parsed.entry.byte_count == 0) {
            parsed.entry.data = empty_tensor_placeholder;
        } else if ((uintptr_t) source % parsed.element_size_bytes == 0) {
            parsed.entry.data = source;
        } else {
            realigned_offset = (realigned_offset + realigned_alignment - 1) / realigned_alignment * realigned_alignment;
            std::byte *destination = storage->realigned_bytes.get() + realigned_offset;
            std::memcpy(destination, source, parsed.entry.byte_count);
            parsed.entry.data = destination;
            realigned_offset += parsed.entry.byte_count;
        }
        result.tensors.push_back(std::move(parsed.entry));
    }
    SPC_CHECK(realigned_offset == realigned_total_bytes);
    result.storage = std::move(storage);
    return result;
}

}  // namespace

size_t safetensors_dtype_size_bytes(std::string_view dtype) {
    for (const SafetensorsDtype &known : safetensors_dtypes) {
        if (known.name == dtype) return known.size_bytes;
    }
    return 0;
}

int64_t tensor_element_count(std::span<const int64_t> shape) {
    uint64_t element_count = 0;
    SPC_CHECK(checked_element_count(shape, element_count), "shape has a negative extent or more than 2^63 elements");
    return (int64_t) element_count;
}

const TensorEntry *SafetensorsFile::find(std::string_view name) const {
    for (const TensorEntry &entry : tensors) {
        if (entry.name == name) return &entry;
    }
    return nullptr;
}

std::string safetensors_build_header(std::span<const TensorEntry> tensors,
                                     std::span<const std::pair<std::string, std::string>> metadata) {
    // uniqueness checks by sorting, so headers with many tensors stay O(n log n)
    std::vector<std::string_view> names;
    names.reserve(tensors.size());
    for (const TensorEntry &tensor : tensors) names.push_back(tensor.name);
    std::sort(names.begin(), names.end());
    for (size_t index = 1; index < names.size(); ++index) {
        SPC_CHECK(names[index - 1] != names[index], "safetensors: duplicate tensor name \"{}\"", names[index]);
    }
    std::vector<std::string_view> metadata_keys;
    metadata_keys.reserve(metadata.size());
    for (const auto &[key, value] : metadata) metadata_keys.push_back(key);
    std::sort(metadata_keys.begin(), metadata_keys.end());
    for (size_t index = 1; index < metadata_keys.size(); ++index) {
        SPC_CHECK(metadata_keys[index - 1] != metadata_keys[index], "safetensors: duplicate metadata key \"{}\"",
                  metadata_keys[index]);
    }

    std::string header = "{";
    if (!metadata.empty()) {
        json_write_string_to(header, safetensors_metadata_key);
        header += ":{";
        for (size_t index = 0; index < metadata.size(); ++index) {
            if (index > 0) header += ',';
            json_write_string_to(header, metadata[index].first);
            header += ':';
            json_write_string_to(header, metadata[index].second);
        }
        header += '}';
    }
    uint64_t data_offset = 0;
    for (size_t tensor_index = 0; tensor_index < tensors.size(); ++tensor_index) {
        const TensorEntry &tensor = tensors[tensor_index];
        SPC_CHECK(tensor.name != safetensors_metadata_key, "safetensors: a tensor must not be called __metadata__");
        size_t element_size = safetensors_dtype_size_bytes(tensor.dtype);
        SPC_CHECK(element_size > 0, "safetensors: tensor \"{}\" has unsupported dtype \"{}\"", tensor.name,
                  tensor.dtype);
        uint64_t element_count = 0;
        uint64_t expected_bytes = 0;
        SPC_CHECK(checked_element_count(tensor.shape, element_count) &&
                      !__builtin_mul_overflow(element_count, (uint64_t) element_size, &expected_bytes),
                  "safetensors: tensor \"{}\" has a negative extent or too many elements", tensor.name);
        SPC_CHECK(tensor.byte_count == expected_bytes, "safetensors: tensor \"{}\" has byte_count {}, shape and dtype "
                  "{} need {}", tensor.name, tensor.byte_count, tensor.dtype, expected_bytes);
        SPC_CHECK(tensor.byte_count == 0 || tensor.data != nullptr, "safetensors: tensor \"{}\" has no data",
                  tensor.name);

        if (!metadata.empty() || tensor_index > 0) header += ',';
        json_write_string_to(header, tensor.name);
        header += ":{\"dtype\":";
        json_write_string_to(header, tensor.dtype);
        header += ",\"shape\":[";
        for (size_t dim = 0; dim < tensor.shape.size(); ++dim) {
            if (dim > 0) header += ',';
            json_write_integer_to(header, tensor.shape[dim]);
        }
        header += "],\"data_offsets\":[";
        json_write_integer_to(header, (int64_t) data_offset);
        header += ',';
        SPC_CHECK(!__builtin_add_overflow(data_offset, expected_bytes, &data_offset) &&
                      data_offset <= (uint64_t) INT64_MAX,
                  "safetensors: total data size overflows");
        json_write_integer_to(header, (int64_t) data_offset);
        header += "]}";
    }
    header += '}';
    // pad with spaces so the data section starts at a multiple of 8 bytes (as the Rust writer does)
    header.append((8 - header.size() % 8) % 8, ' ');
    return header;
}

std::expected<void, std::string> safetensors_write(const std::string &path, std::span<const TensorEntry> tensors,
                                                   std::span<const std::pair<std::string, std::string>> metadata) {
    std::string header = safetensors_build_header(tensors, metadata);
    if (header.size() > safetensors_max_header_bytes) {
        return std::unexpected(std::format("{}: header of {} bytes exceeds the format's limit of {} bytes", path,
                                           header.size(), safetensors_max_header_bytes));
    }
    std::expected<AtomicFileWriter, std::string> writer = atomic_file_begin(path);
    if (!writer) return std::unexpected(writer.error());
    uint64_t header_length = header.size();
    unsigned char length_prefix[safetensors_length_prefix_bytes];
    std::memcpy(length_prefix, &header_length, sizeof length_prefix);  // little-endian host
    std::expected<void, std::string> written =
        write_all(writer->file_descriptor, length_prefix, sizeof length_prefix, writer->temporary_path);
    if (written) written = write_all(writer->file_descriptor, header.data(), header.size(), writer->temporary_path);
    for (size_t index = 0; written && index < tensors.size(); ++index) {
        if (tensors[index].byte_count == 0) continue;
        written = write_all(writer->file_descriptor, tensors[index].data, tensors[index].byte_count,
                            writer->temporary_path);
    }
    if (!written) return std::unexpected(written.error());  // the writer's destructor removes the temporary file
    return atomic_file_commit(*writer);
}

std::expected<SafetensorsFile, std::string> safetensors_parse(std::string file_bytes) {
    auto storage = std::make_shared<SafetensorsStorage>();
    storage->owned_bytes = std::move(file_bytes);
    std::span<const std::byte> bytes((const std::byte *) storage->owned_bytes.data(), storage->owned_bytes.size());
    return parse_with_storage(bytes, std::move(storage));
}

std::expected<SafetensorsFile, std::string> safetensors_read(const std::string &path) {
    int file_descriptor = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (file_descriptor < 0) return std::unexpected(std::format("{}: cannot open: {}", path, errno_message(errno)));
    struct stat file_status {};
    if (::fstat(file_descriptor, &file_status) != 0) {
        std::string message = std::format("{}: fstat failed: {}", path, errno_message(errno));
        ::close(file_descriptor);
        return std::unexpected(message);
    }
    if (!S_ISREG(file_status.st_mode)) {
        ::close(file_descriptor);
        return std::unexpected(std::format("{}: not a regular file", path));
    }
    size_t file_size = (size_t) file_status.st_size;
    if (file_size < safetensors_length_prefix_bytes) {
        ::close(file_descriptor);
        return std::unexpected(std::format("{}: file has {} bytes, shorter than the 8-byte header length prefix", path,
                                           file_size));
    }
    // A private read-only mapping: the bytes are not copied, and an atomic replacement of the file (rename) leaves
    // this mapping on the old, unchanged file. Truncating the file in place while it is mapped would raise SIGBUS.
    void *address = ::mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, file_descriptor, 0);
    int mmap_errno = errno;
    ::close(file_descriptor);  // the mapping keeps the file referenced
    if (address == MAP_FAILED) {
        return std::unexpected(std::format("{}: mmap failed: {}", path, errno_message(mmap_errno)));
    }

    auto storage = std::make_shared<SafetensorsStorage>();
    storage->mapped_address = address;
    storage->mapped_size = file_size;
    std::span<const std::byte> file_bytes((const std::byte *) address, file_size);
    std::expected<SafetensorsFile, std::string> parsed = parse_with_storage(file_bytes, std::move(storage));
    if (!parsed) return std::unexpected(std::format("{}: {}", path, parsed.error()));
    return parsed;
}

}  // namespace spc
