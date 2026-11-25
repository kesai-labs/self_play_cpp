// spc_cosim_pages: the replay pages of a co-simulation run, the C++ replacement of the reference's page scripts with
// their command lines:
//
//   spc_cosim_pages <run dir> [--routes <routes xml>] [--select failures|all] [--workers <n>]
//       a CARLA longest6 run (src/cosim/cosim_pages.hpp; scripts/eval/render_carla_obs_html.py). <run dir>: the output
//       folder of eval_longest6_v{1,2}.sh (holds routes/); the pages and their index.html go to <run dir>/obs_html.
//       --routes names the town of every route in the page names (without it: the world logs' town).
//   spc_cosim_pages --nuplan <group dir> [--max-score <x>] [--metric <column>]... [--tokens <token>...] [--prune]
//                   [--workers <n>]
//       a nuPlan run (src/cosim/nuplan_pages.hpp; scripts/eval/render_obs_html.py) once
//       eval/scripts/eval/nuplan_page_data.py has read its metric files. <group dir>: run_nuplan_planner.sh's GROUP;
//       the pages of the scenarios scoring below --max-score (default 1.01), or below 1 in a --metric column, and of
//       the --tokens scenarios go to <group dir>/obs_html. --prune deletes every replay afterwards.
//   spc_cosim_pages --alpasim <run dir> [--select imperfect|failed|all] [--prune] [--workers <n>]
//       an AlpaSim run (src/cosim/alpasim_pages.hpp; scripts/eval/render_alpasim_obs_html.py) once
//       eval/scripts/eval/alpasim_page_data.py has read its metrics. <run dir>: the tidied output folder of
//       eval_alpasim.sh (obs_html/, details/); the pages of the selected scenes (default imperfect: a score below 1)
//       go to <run dir>/obs_html. --prune deletes every replay afterwards.
//
// --workers: render threads, default min(16, CPU count). Exit code 0 when every selected page was written, 1 on any
// error (the message on stderr), 2 on a bad command line.
#include "cosim/alpasim_pages.hpp"
#include "cosim/cosim_pages.hpp"
#include "cosim/nuplan_pages.hpp"
#include "io/python_text.hpp"

#include <algorithm>
#include <charconv>
#include <filesystem>
#include <optional>
#include <print>
#include <string>
#include <string_view>
#include <thread>
#include <variant>

namespace {

constexpr std::string_view kUsage =
    "usage: spc_cosim_pages <run dir> [--routes <routes xml>] [--select failures|all] [--workers <n>]\n"
    "       spc_cosim_pages --nuplan <group dir> [--max-score <x>] [--metric <column>]... [--tokens <token>...] "
    "[--prune] [--workers <n>]\n"
    "       spc_cosim_pages --alpasim <run dir> [--select imperfect|failed|all] [--prune] [--workers <n>]";

using Options = std::variant<spc::CosimPagesOptions, spc::NuplanPagesOptions, spc::AlpasimPagesOptions>;

int default_workers() { return static_cast<int>(std::min(16u, std::max(1u, std::thread::hardware_concurrency()))); }

std::optional<int> parse_workers(std::string_view text) {
    int workers = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), workers);
    if (error != std::errc{} || end != text.data() + text.size()) return std::nullopt;
    return std::max(1, workers);  // max(1, args.workers)
}

std::optional<spc::CosimPagesOptions> parse_carla(int argc, char **argv) {
    spc::CosimPagesOptions options;
    options.workers = default_workers();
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
            const std::optional<int> workers = parse_workers(argv[++i]);
            if (!workers) return std::nullopt;
            options.workers = *workers;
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

// render_obs_html.py's arguments: --tokens takes the arguments after it up to the next option (argparse's nargs="*",
// a later --tokens replacing it), --metric adds one column each time
std::optional<spc::NuplanPagesOptions> parse_nuplan(int argc, char **argv) {
    spc::NuplanPagesOptions options;
    options.workers = default_workers();
    bool have_group_dir = false;
    for (int i = 1; i < argc; ++i) {
        const std::string_view argument = argv[i];
        const bool has_value = i + 1 < argc;
        if (argument == "--nuplan") {
            continue;
        } else if (argument == "--max-score" && has_value) {
            const std::optional<double> max_score = spc::python_float(argv[++i]);
            if (!max_score) return std::nullopt;
            options.max_score = *max_score;
        } else if (argument == "--metric" && has_value) {
            options.metrics.emplace_back(argv[++i]);
        } else if (argument == "--tokens") {
            options.tokens.clear();
            while (i + 1 < argc && !std::string_view(argv[i + 1]).starts_with('-')) options.tokens.emplace_back(argv[++i]);
        } else if (argument == "--prune") {
            options.prune = true;
        } else if (argument == "--workers" && has_value) {
            const std::optional<int> workers = parse_workers(argv[++i]);
            if (!workers) return std::nullopt;
            options.workers = *workers;
        } else if (!argument.starts_with("-") && !have_group_dir) {
            options.group_dir = argument;
            have_group_dir = true;
        } else {
            return std::nullopt;
        }
    }
    if (!have_group_dir) return std::nullopt;
    return options;
}

// render_alpasim_obs_html.py's arguments
std::optional<spc::AlpasimPagesOptions> parse_alpasim(int argc, char **argv) {
    spc::AlpasimPagesOptions options;
    options.workers = default_workers();
    bool have_run_dir = false;
    for (int i = 1; i < argc; ++i) {
        const std::string_view argument = argv[i];
        const bool has_value = i + 1 < argc;
        if (argument == "--alpasim") {
            continue;
        } else if (argument == "--select" && has_value) {
            const std::string_view mode = argv[++i];
            if (mode != "imperfect" && mode != "failed" && mode != "all") return std::nullopt;
            options.select = mode;
        } else if (argument == "--prune") {
            options.prune = true;
        } else if (argument == "--workers" && has_value) {
            const std::optional<int> workers = parse_workers(argv[++i]);
            if (!workers) return std::nullopt;
            options.workers = *workers;
        } else if (!argument.starts_with("-") && !have_run_dir) {
            options.run_dir = argument;
            have_run_dir = true;
        } else {
            return std::nullopt;
        }
    }
    if (!have_run_dir) return std::nullopt;
    return options;
}

std::optional<Options> parse_arguments(int argc, char **argv) {
    const bool alpasim = std::any_of(argv + 1, argv + argc, [](const char *argument) { return std::string_view(argument) == "--alpasim"; });
    if (alpasim) {
        if (auto options = parse_alpasim(argc, argv)) return Options(std::move(*options));
        return std::nullopt;
    }
    const bool nuplan = std::any_of(argv + 1, argv + argc, [](const char *argument) { return std::string_view(argument) == "--nuplan"; });
    if (nuplan) {
        if (auto options = parse_nuplan(argc, argv)) return Options(std::move(*options));
        return std::nullopt;
    }
    if (auto options = parse_carla(argc, argv)) return Options(std::move(*options));
    return std::nullopt;
}

}  // namespace

int main(int argc, char **argv) {
    const std::optional<Options> options = parse_arguments(argc, argv);
    if (!options) {
        std::println(stderr, "{}", kUsage);
        return 2;
    }
    try {
        std::optional<std::string> error;
        if (const auto *carla = std::get_if<spc::CosimPagesOptions>(&*options)) {
            if (auto summary = spc::cosim_render_pages(*carla); !summary) error = summary.error();
        } else if (const auto *alpasim = std::get_if<spc::AlpasimPagesOptions>(&*options)) {
            if (auto summary = spc::alpasim_render_pages(*alpasim); !summary) error = summary.error();
        } else if (auto summary = spc::nuplan_render_pages(std::get<spc::NuplanPagesOptions>(*options)); !summary) {
            error = summary.error();
        }
        if (error) {
            std::println(stderr, "spc_cosim_pages: {}", *error);
            return 1;
        }
    } catch (const std::filesystem::filesystem_error &error) {  // a folder that cannot be listed mid-way
        std::println(stderr, "spc_cosim_pages: {}", error.what());
        return 1;
    }
    return 0;
}
