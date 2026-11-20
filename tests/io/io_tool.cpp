// spc_io_tool: command-line helper for the manual Python cross-checks of the io module (not run by CTest).
//
//   spc_io_tool copy-safetensors <input> <output>
//       Reads <input> with safetensors_read and writes it back with safetensors_write (same tensors in file order,
//       same metadata). Used by tools/verify_checkpoint_roundtrip.sh on the released checkpoint.
//   spc_io_tool write-samples <directory>
//       Writes <directory>/sample.safetensors, <directory>/events/events.out.tfevents.* and
//       <directory>/metrics.jsonl with the fixed contents that tools/check_io_with_python.py asserts.
//       <directory> must not exist yet or be empty, so a rerun never mixes old and new samples.
#include "io/jsonl_writer.hpp"
#include "io/safetensors.hpp"
#include "io/tensorboard_writer.hpp"

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <print>
#include <string>
#include <vector>

namespace {

int copy_safetensors(const std::string &input, const std::string &output) {
    std::expected<spc::SafetensorsFile, std::string> file = spc::safetensors_read(input);
    if (!file) {
        std::println(stderr, "error: {}", file.error());
        return 1;
    }
    std::expected<void, std::string> written = spc::safetensors_write(output, file->tensors, file->metadata);
    if (!written) {
        std::println(stderr, "error: {}", written.error());
        return 1;
    }
    size_t total_bytes = 0;
    for (const spc::TensorEntry &entry : file->tensors) total_bytes += entry.byte_count;
    std::println("copied {} tensors ({} data bytes, {} metadata entries) from {} to {}", file->tensors.size(),
                 total_bytes, file->metadata.size(), input, output);
    return 0;
}

// The sample contents; tools/check_io_with_python.py repeats these formulas.
constexpr double sample_wall_time_base = 1700000000.0;
constexpr int sample_log_steps = 10;

double sample_sps(int k) { return 1000.0 + k * 10.5; }
double sample_policy_loss(int k) { return -0.01 * k; }
double sample_score(int k) { return k == 5 ? std::numeric_limits<double>::quiet_NaN() : k / 8.0; }

int write_samples(const std::string &directory) {
    std::error_code error;
    if (std::filesystem::exists(directory, error) && !std::filesystem::is_empty(directory, error)) {
        std::println(stderr, "error: {} exists and is not empty", directory);
        return 1;
    }
    std::filesystem::create_directories(directory, error);

    // safetensors: mixed dtypes, a misaligned F64 scalar, an empty tensor, metadata
    std::vector<float> weights(12);
    for (int i = 0; i < 12; ++i) weights[i] = (float) (i * 0.5 - 3.0);
    std::vector<int64_t> counts(5);
    for (int i = 0; i < 5; ++i) counts[i] = (int64_t) i * i * 1000003 - 7;
    const uint16_t half_bits[4] = {0x3F80, 0x4000, 0xC040, 0x0000};  // bf16 1, 2, -3, 0
    const uint8_t flags[2] = {1, 0};
    const double scalar = 2.718281828459045;
    const std::vector<spc::TensorEntry> tensors = {
        {"weights.f32", "F32", {3, 4}, weights.data(), weights.size() * sizeof(float)},
        {"counts.i64", "I64", {5}, counts.data(), counts.size() * sizeof(int64_t)},
        {"half.bf16", "BF16", {2, 2}, half_bits, sizeof half_bits},
        {"flag.bool", "BOOL", {2}, flags, sizeof flags},
        {"scalar.f64", "F64", {}, &scalar, sizeof scalar},
        {"empty.f32", "F32", {0, 4}, nullptr, 0},
    };
    const std::vector<std::pair<std::string, std::string>> metadata = {{"format", "pt"}, {"writer", "spc_io_tool"}};
    std::expected<void, std::string> written = spc::safetensors_write(directory + "/sample.safetensors", tensors, metadata);
    if (!written) {
        std::println(stderr, "error: {}", written.error());
        return 1;
    }

    // TensorBoard events and the JSONL log with the same scalars
    std::expected<spc::TensorboardWriter, std::string> events = spc::tensorboard_open(directory + "/events",
                                                                                      sample_wall_time_base);
    std::expected<spc::JsonlWriter, std::string> jsonl = spc::jsonl_open(directory + "/metrics.jsonl");
    if (!events || !jsonl) {
        std::println(stderr, "error: {}", !events ? events.error() : jsonl.error());
        return 1;
    }
    for (int k = 0; k < sample_log_steps; ++k) {
        int64_t step = (int64_t) k * 1000;
        double wall_time = sample_wall_time_base + k + 0.25;
        const spc::JsonlMetric metrics[] = {
            {"SPS", sample_sps(k)},
            {"losses/policy_loss", sample_policy_loss(k)},
            {"environment/score", sample_score(k)},
        };
        for (const spc::JsonlMetric &metric : metrics) {
            spc::tensorboard_add_scalar(*events, metric.name, metric.value, step, wall_time);
        }
        std::expected<void, std::string> flushed = spc::tensorboard_flush(*events);
        std::expected<void, std::string> appended = spc::jsonl_append(*jsonl, step, wall_time, metrics);
        if (!flushed || !appended) {
            std::println(stderr, "error: {}", !flushed ? flushed.error() : appended.error());
            return 1;
        }
    }
    std::string event_path = events->file_path;
    if (std::expected<void, std::string> closed = spc::tensorboard_close(*events); !closed) {
        std::println(stderr, "error: {}", closed.error());
        return 1;
    }
    std::println("wrote {}/sample.safetensors, {} and {}/metrics.jsonl", directory, event_path, directory);
    return 0;
}

}  // namespace

int main(int argc, char **argv) {
    std::vector<std::string> args(argv + 1, argv + argc);
    if (args.size() == 3 && args[0] == "copy-safetensors") return copy_safetensors(args[1], args[2]);
    if (args.size() == 2 && args[0] == "write-samples") return write_samples(args[1]);
    std::println(stderr, "usage: {} copy-safetensors <input> <output>\n       {} write-samples <directory>", argv[0],
                 argv[0]);
    return 2;
}
