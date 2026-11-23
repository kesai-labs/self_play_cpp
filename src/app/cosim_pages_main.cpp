// spc_cosim_pages: the replay pages of a CARLA longest6 run (src/cosim/cosim_pages.hpp), the C++ replacement of the
// reference's scripts/eval/render_carla_obs_html.py with the same command line:
//
//   spc_cosim_pages <run dir> [--routes <routes xml>] [--select failures|all] [--workers <n>]
//
// <run dir>: the output folder of eval_longest6_v{1,2}.sh (holds routes/); the pages and their index.html go to
// <run dir>/obs_html. --routes names the town of every route in the page names (without it: the world logs' town).
// --workers: render threads, default min(16, CPU count). Exit code 0 when every selected page was written, 1 on any
// error (the message on stderr), 2 on a bad command line.
#include "cosim/cosim_pages.hpp"

#include <algorithm>
#include <charconv>
#include <filesystem>
#include <print>
#include <string>
#include <string_view>
#include <thread>

namespace {

constexpr std::string_view kUsage =
    "usage: spc_cosim_pages <run dir> [--routes <routes xml>] [--select failures|all] [--workers <n>]";

std::optional<spc::CosimPagesOptions> parse_arguments(int argc, char **argv) {
    spc::CosimPagesOptions options;
    options.workers = static_cast<int>(std::min(16u, std::max(1u, std::thread::hardware_concurrency())));
    bool have_run_dir = false;
    for (int i = 1; i < argc; ++i) {
        const std::string_view argument = argv[i];
        const bool has_value = i + 1 < argc;
        if (argument == "--routes" && has_value) {
            options.routes_xml = argv[++i];
        } else if (argument == "--select" && has_value) {
            const std::string_view mode = argv[++i];
            if (mode != "failures" && mode != "all") return std::nullopt;
            options.all = mode == "all";
        } else if (argument == "--workers" && has_value) {
            const std::string_view text = argv[++i];
            int workers = 0;
            const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), workers);
            if (error != std::errc{} || end != text.data() + text.size()) return std::nullopt;
            options.workers = std::max(1, workers);  // max(1, args.workers)
        } else if (!argument.starts_with("--") && !have_run_dir) {
            options.run_dir = argument;
            have_run_dir = true;
        } else {
            return std::nullopt;
        }
    }
    if (!have_run_dir) return std::nullopt;
    return options;
}

}  // namespace

int main(int argc, char **argv) {
    const std::optional<spc::CosimPagesOptions> options = parse_arguments(argc, argv);
    if (!options) {
        std::println(stderr, "{}", kUsage);
        return 2;
    }
    try {
        const auto summary = spc::cosim_render_pages(*options);
        if (!summary) {
            std::println(stderr, "spc_cosim_pages: {}", summary.error());
            return 1;
        }
    } catch (const std::filesystem::filesystem_error &error) {  // a folder that cannot be listed mid-way
        std::println(stderr, "spc_cosim_pages: {}", error.what());
        return 1;
    }
    return 0;
}
