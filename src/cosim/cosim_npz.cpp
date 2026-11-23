#include "cosim/cosim_npz.hpp"

#include <zlib.h>

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>

namespace spc {

namespace {

void put16(std::vector<uint8_t> &out, uint32_t value) {
    out.push_back(static_cast<uint8_t>(value & 0xff));
    out.push_back(static_cast<uint8_t>((value >> 8) & 0xff));
}
void put32(std::vector<uint8_t> &out, uint32_t value) {
    put16(out, value & 0xffff);
    put16(out, value >> 16);
}

// numpy's repr of a shape tuple: (), (n,), (a, b)
std::string shape_text(const std::vector<int64_t> &shape) {
    if (shape.empty()) return "()";
    if (shape.size() == 1) return std::format("({},)", shape[0]);
    std::string text = "(";
    for (size_t k = 0; k < shape.size(); ++k) text += std::format("{}{}", k == 0 ? "" : ", ", shape[k]);
    return text + ")";
}

// zlib's raw deflate (no zlib header), as zipfile's ZIP_DEFLATED writes members
std::expected<std::vector<uint8_t>, std::string> deflate_raw(const std::vector<uint8_t> &data) {
    z_stream stream{};
    if (deflateInit2(&stream, Z_DEFAULT_COMPRESSION, Z_DEFLATED, -15, 8, Z_DEFAULT_STRATEGY) != Z_OK) {
        return std::unexpected("deflateInit2 failed");
    }
    std::vector<uint8_t> out(deflateBound(&stream, static_cast<uLong>(data.size())));
    stream.next_in = const_cast<Bytef *>(data.data());
    stream.avail_in = static_cast<uInt>(data.size());
    stream.next_out = out.data();
    stream.avail_out = static_cast<uInt>(out.size());
    const int status = deflate(&stream, Z_FINISH);
    out.resize(stream.total_out);
    deflateEnd(&stream);
    if (status != Z_STREAM_END) return std::unexpected("deflate did not finish");
    return out;
}

constexpr uint32_t kDosTime = 0;      // 00:00:00
constexpr uint32_t kDosDate = 0x21;   // 1980-01-01: the archive records no time

}  // namespace

NpyArray npy_string(std::string name, const std::string &text) {
    NpyArray array{std::move(name), std::format("<U{}", text.size()), {}, {}};
    for (char character : text) {
        const auto code = static_cast<uint32_t>(static_cast<unsigned char>(character));
        for (int byte = 0; byte < 4; ++byte) array.bytes.push_back(static_cast<uint8_t>((code >> (8 * byte)) & 0xff));
    }
    return array;
}

std::vector<uint8_t> npy_bytes(const NpyArray &array) {
    std::string header =
        std::format("{{'descr': '{}', 'fortran_order': False, 'shape': {}, }}", array.descr, shape_text(array.shape));
    // magic (6) + version (2) + length (2) + header + newline: padded with spaces to a multiple of 64
    const size_t unpadded = 10 + header.size() + 1;
    header.append((64 - unpadded % 64) % 64, ' ');
    header += '\n';
    std::vector<uint8_t> out = {0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0};
    put16(out, static_cast<uint32_t>(header.size()));
    out.insert(out.end(), header.begin(), header.end());
    out.insert(out.end(), array.bytes.begin(), array.bytes.end());
    return out;
}

std::expected<void, std::string> npz_write(const std::string &path, const std::vector<NpyArray> &arrays) {
    std::vector<uint8_t> archive, directory;
    for (const NpyArray &array : arrays) {
        const std::vector<uint8_t> data = npy_bytes(array);
        auto compressed = deflate_raw(data);
        if (!compressed) return std::unexpected(std::format("{}: {}", path, compressed.error()));
        const std::string member = array.name + ".npy";
        const auto crc = static_cast<uint32_t>(crc32(0L, data.data(), static_cast<uInt>(data.size())));
        const auto offset = static_cast<uint32_t>(archive.size());
        // local file header
        put32(archive, 0x04034b50);
        put16(archive, 20);  // version needed
        put16(archive, 0);   // flags
        put16(archive, 8);   // deflated
        put16(archive, kDosTime);
        put16(archive, kDosDate);
        put32(archive, crc);
        put32(archive, static_cast<uint32_t>(compressed->size()));
        put32(archive, static_cast<uint32_t>(data.size()));
        put16(archive, static_cast<uint32_t>(member.size()));
        put16(archive, 0);  // extra
        archive.insert(archive.end(), member.begin(), member.end());
        archive.insert(archive.end(), compressed->begin(), compressed->end());
        // its central directory entry
        put32(directory, 0x02014b50);
        put16(directory, 20);  // made by
        put16(directory, 20);  // needed
        put16(directory, 0);
        put16(directory, 8);
        put16(directory, kDosTime);
        put16(directory, kDosDate);
        put32(directory, crc);
        put32(directory, static_cast<uint32_t>(compressed->size()));
        put32(directory, static_cast<uint32_t>(data.size()));
        put16(directory, static_cast<uint32_t>(member.size()));
        put16(directory, 0);  // extra
        put16(directory, 0);  // comment
        put16(directory, 0);  // disk
        put16(directory, 0);  // internal attributes
        put32(directory, 0);  // external attributes
        put32(directory, offset);
        directory.insert(directory.end(), member.begin(), member.end());
    }
    const auto directory_offset = static_cast<uint32_t>(archive.size());
    archive.insert(archive.end(), directory.begin(), directory.end());
    put32(archive, 0x06054b50);
    put16(archive, 0);
    put16(archive, 0);
    put16(archive, static_cast<uint32_t>(arrays.size()));
    put16(archive, static_cast<uint32_t>(arrays.size()));
    put32(archive, static_cast<uint32_t>(directory.size()));
    put32(archive, directory_offset);
    put16(archive, 0);  // comment

    const std::string temporary = path + ".tmp";
    {
        std::ofstream file(temporary, std::ios::binary | std::ios::trunc);
        if (!file) return std::unexpected(std::format("{}: cannot write", temporary));
        file.write(reinterpret_cast<const char *>(archive.data()), static_cast<std::streamsize>(archive.size()));
        if (!file) return std::unexpected(std::format("{}: write failed", temporary));
    }
    std::error_code error;
    std::filesystem::rename(temporary, path, error);
    if (error) return std::unexpected(std::format("{}: {}", path, error.message()));
    return {};
}

}  // namespace spc
