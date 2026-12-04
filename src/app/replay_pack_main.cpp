// spc_replay_pack: the scenario store of log-replay training (src/replay/replay_pack.hpp).
//
//   spc_replay_pack pack --output <store dir>
//                        [--nuplan <scenario dir> --nuplan-city <dir> --nuplan-city-source-ids <dir>]
//                        [--nurec <scene dir>] [--stride <n>] [--frames <n>] [--threads <n>] [--limit <n>]
//       packs the converted scenarios into <store dir>: store.bin, maps/ and report.json. --nuplan: the folder of
//       `convert --preset nuplan --no_reindex --emit_metadata` (scenario files and metadata.jsonl); --nuplan-city
//       and --nuplan-city-source-ids: the city maps of `--map_only --emit_metadata` without and with `--no_reindex`.
//       --nurec: a folder of NuRec scene files. --stride (default 3) and --frames (default 67): a tape holds every
//       stride-th log frame, frames of them. --limit: at most that many scenario files per dataset, the first by
//       name (for a trial). <store dir> must not hold a store yet. Prints the report.
//   spc_replay_pack check <store dir> [--threads <n>]
//       checks a store directory completely (every tape, every map file, this machine's cosf and sinf): what a job
//       runs after copying a store.
//   spc_replay_pack info <store dir> [--maps <n>]
//       the store's header and tables as text; --maps: how many maps to list (default 8).
//
// --threads: default min(64, CPU count). Exit code 0 on success, 1 on an error (the message on stderr), 2 on a bad
// command line.
#include "replay/replay_pack.hpp"

#include <algorithm>
#include <charconv>
#include <optional>
#include <print>
#include <string>
#include <string_view>
#include <thread>

namespace {

constexpr std::string_view kUsage =
    "usage: spc_replay_pack pack --output <store dir> [--nuplan <scenario dir> --nuplan-city <dir> "
    "--nuplan-city-source-ids <dir>]\n"
    "                            [--nurec <scene dir>] [--stride <n>] [--frames <n>] [--threads <n>] [--limit <n>]\n"
    "       spc_replay_pack check <store dir> [--threads <n>]\n"
    "       spc_replay_pack info <store dir> [--maps <n>]";

int default_threads() { return static_cast<int>(std::min(64u, std::max(1u, std::thread::hardware_concurrency()))); }

std::optional<int64_t> parse_count(std::string_view text, int64_t least) {
    int64_t value = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc{} || end != text.data() + text.size() || value < least || value > INT32_MAX) {
        return std::nullopt;
    }
    return value;
}

int usage() {
    std::println(stderr, "{}", kUsage);
    return 2;
}

int fail(const std::string &message) {
    std::println(stderr, "spc_replay_pack: {}", message);
    return 1;
}

int run_pack(int argc, char **argv) {
    spc::ReplayPackOptions options;
    options.threads = default_threads();
    options.progress = true;
    for (int i = 2; i < argc; ++i) {
        const std::string_view argument = argv[i];
        if (i + 1 >= argc) return usage();
        const std::string_view value = argv[++i];
        std::optional<int64_t> count;
        if (argument == "--output") {
            options.output_dir = value;
        } else if (argument == "--nuplan") {
            options.nuplan_dir = value;
        } else if (argument == "--nuplan-city") {
            options.nuplan_city_dir = value;
        } else if (argument == "--nuplan-city-source-ids") {
            options.nuplan_city_source_ids_dir = value;
        } else if (argument == "--nurec") {
            options.nurec_dir = value;
        } else if (argument == "--stride" && (count = parse_count(value, 1))) {
            options.tape.stride = static_cast<int>(*count);
        } else if (argument == "--frames" && (count = parse_count(value, 2))) {
            options.tape.frame_count = static_cast<int>(*count);
        } else if (argument == "--threads" && (count = parse_count(value, 1))) {
            options.threads = static_cast<int>(*count);
        } else if (argument == "--limit" && (count = parse_count(value, 0))) {
            options.limit = *count;
        } else {
            return usage();
        }
    }
    if (options.output_dir.empty() || (options.nuplan_dir.empty() && options.nurec_dir.empty())) return usage();
    const std::expected<spc::ReplayPackReport, std::string> report = spc::replay_pack(options);
    if (!report) return fail(report.error());
    std::println("{}", spc::replay_pack_report_json(*report));
    std::println("packed {} bytes into {} in {:.0f} s", report->store_bytes, options.output_dir, report->seconds);
    return 0;
}

int run_check(int argc, char **argv) {
    if (argc < 3) return usage();
    const std::string store_dir = argv[2];
    int threads = default_threads();
    for (int i = 3; i < argc; ++i) {
        const std::optional<int64_t> count = i + 1 < argc ? parse_count(argv[i + 1], 1) : std::nullopt;
        if (std::string_view(argv[i]) != "--threads" || !count) return usage();
        threads = static_cast<int>(*count);
        ++i;
    }
    const std::expected<spc::ReplayStoreCheck, std::string> check = spc::replay_store_check(store_dir, threads);
    if (!check) return fail(check.error());
    std::println("{}: {} scenarios, {} maps, {} bytes, {} partner frames: every tape and map file is sound ({:.0f} s)",
                 store_dir, check->scenario_count, check->map_count, check->store_bytes, check->partner_frame_count,
                 check->seconds);
    return 0;
}

int run_info(int argc, char **argv) {
    if (argc < 3) return usage();
    int map_limit = 8;
    for (int i = 3; i < argc; ++i) {
        const std::optional<int64_t> count = i + 1 < argc ? parse_count(argv[i + 1], 0) : std::nullopt;
        if (std::string_view(argv[i]) != "--maps" || !count) return usage();
        map_limit = static_cast<int>(*count);
        ++i;
    }
    const std::expected<std::string, std::string> info = spc::replay_store_info(argv[2], map_limit);
    if (!info) return fail(info.error());
    std::print("{}", *info);
    return 0;
}

}  // namespace

int main(int argc, char **argv) {
    const std::string_view command = argc > 1 ? argv[1] : "";
    if (command == "pack") return run_pack(argc, argv);
    if (command == "check") return run_check(argc, argv);
    if (command == "info") return run_info(argc, argv);
    return usage();
}
