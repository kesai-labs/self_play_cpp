// JSON Lines metrics log: one JSON object per logging step, one line each (https://jsonlines.org).
//
// Line format (compact JSON, keys in this order, then '\n'):
//   {"step":<int64>,"wall_time":<seconds since the Unix epoch>,"<metric name>":<value>,...}
// Values are doubles written with the shortest round-trip representation; NaN and infinities become null
// (json.hpp). Metric names are the TensorBoard tags (for example "losses/policy_loss").
//
// The trainer's step (ppo/trainer.cpp, log_window) is every row collected so far by all ranks, the log-replay
// workers' included (since 2026-12-09; in older lines the self-play steps alone). A line whose step holds replay rows
// names the self-play steps among them as METRICS_SELF_PLAY_STEPS_KEY: those are what train.total_timesteps counts.
//
// Durability: the file is opened with O_APPEND and every line goes to the kernel in one write() call, so a line is
// never left in a user-space buffer. No fsync. Reopening an existing file appends (resume); if the file does not
// end with '\n' (a crash in the middle of a line), a '\n' is written first so the partial line stays on its own and
// every new line still parses. Lines already in the file are never changed.
#pragma once

#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <string_view>

namespace spc {

inline constexpr std::string_view METRICS_SELF_PLAY_STEPS_KEY = "self_play/agent_steps";

struct JsonlMetric {
    std::string_view name;  // valid UTF-8, unique within one line, not "step" or "wall_time"
    double value;
};

struct JsonlWriter {
    int file_descriptor = -1;  // open in append mode, or -1 when closed
    std::string file_path;

    JsonlWriter() = default;
    JsonlWriter(const JsonlWriter &) = delete;
    JsonlWriter &operator=(const JsonlWriter &) = delete;
    JsonlWriter(JsonlWriter &&other) noexcept;
    JsonlWriter &operator=(JsonlWriter &&other) noexcept;
    ~JsonlWriter();  // closes the file
};

// Opens `path` for appending, creating it and its parent directories if needed.
[[nodiscard]] std::expected<JsonlWriter, std::string> jsonl_open(const std::string &path);
// Appends one line. SPC_CHECKs that the writer is open and the metric names follow the rules above.
[[nodiscard]] std::expected<void, std::string> jsonl_append(JsonlWriter &writer, int64_t step, double wall_time_seconds,
                                                            std::span<const JsonlMetric> metrics);
// Closing a closed writer does nothing.
[[nodiscard]] std::expected<void, std::string> jsonl_close(JsonlWriter &writer);

// The line jsonl_append writes, including the trailing '\n'. Same SPC_CHECKs on the metric names.
std::string jsonl_format_line(int64_t step, double wall_time_seconds, std::span<const JsonlMetric> metrics);

}  // namespace spc
