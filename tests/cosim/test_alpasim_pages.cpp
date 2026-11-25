// The AlpaSim runs' replay pages (src/cosim/alpasim_pages) against the reference's
// scripts/eval/render_alpasim_obs_html.py (tests/golden/alpasim/pages_*, written by
// tools/export_alpasim_page_goldens.py): the synthetic tidied run pages_input/ (with the page_data.json
// eval/scripts/eval/alpasim_page_data.py wrote of it) is rendered three times in a row as the golden's renders were
// (every scene, the job's imperfect ones with --prune, the failed ones from the pages alone), and after each render
// every file of obs_html/ must have the reference's size and CRC32, each page the reference's panel, and the printed
// line must be the script's. Then the refusals and spc_cosim_pages --alpasim's command line.
#include "cosim/alpasim_pages.hpp"
#include "tests/env/crc32.hpp"
#include "tests/harness/test_harness.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <map>
#include <sstream>

#include <sys/wait.h>

#ifndef SPC_TEST_OUTPUT_DIR
#error "SPC_TEST_OUTPUT_DIR must name a scratch folder for this test"
#endif

namespace {

namespace fs = std::filesystem;

const fs::path kGolden = fs::path(SPC_REPO_ROOT) / "tests/golden/alpasim";
const fs::path kOutput = SPC_TEST_OUTPUT_DIR;
constexpr std::string_view kRunPlaceholder = "${RUN}";
constexpr std::string_view kPanelEnd = "</details>";

std::string read_file(const fs::path &path) {
    std::ifstream file(path, std::ios::binary);
    REQUIRE(file.good());
    std::stringstream text;
    text << file.rdbuf();
    return text.str();
}

std::vector<std::string> lines_of(const std::string &text) {
    std::vector<std::string> lines;
    std::stringstream stream(text);
    for (std::string line; std::getline(stream, line);) lines.push_back(line);
    return lines;
}

std::string replace_all(std::string text, std::string_view from, std::string_view to) {
    for (size_t at = text.find(from); at != std::string::npos; at = text.find(from, at + to.size())) {
        text.replace(at, from.size(), to);
    }
    return text;
}

struct ExpectedRender {
    std::string name;
    std::vector<std::string> arguments;
    std::vector<std::string> printed;
    std::vector<std::string> files;
    std::map<std::string, std::string> panels;
};

std::vector<ExpectedRender> expected_renders() {
    std::vector<ExpectedRender> renders;
    for (const std::string &line : lines_of(read_file(kGolden / "pages_expected.txt"))) {
        const size_t space = line.find(' ');
        const std::string kind = line.substr(0, space);
        const std::string rest = space == std::string::npos ? "" : line.substr(space + 1);
        if (kind == "render") {
            ExpectedRender render;
            std::stringstream words(rest);
            words >> render.name;
            for (std::string word; words >> word;) render.arguments.push_back(word);
            renders.push_back(std::move(render));
        } else if (kind == "stdout") {
            renders.back().printed.push_back(rest);
        } else if (kind == "file") {
            renders.back().files.push_back(rest);
        } else if (kind == "panel") {
            const size_t name_end = rest.find(' ');
            renders.back().panels[rest.substr(0, name_end)] = name_end == std::string::npos ? "" : rest.substr(name_end + 1);
        } else {
            REQUIRE(kind == "end");
        }
    }
    return renders;
}

spc::AlpasimPagesOptions options_of(const ExpectedRender &render, const fs::path &run) {
    spc::AlpasimPagesOptions options;
    options.run_dir = run;
    for (size_t k = 0; k < render.arguments.size(); ++k) {
        const std::string &option = render.arguments[k];
        if (option == "--prune") {
            options.prune = true;
            continue;
        }
        REQUIRE(k + 1 < render.arguments.size());
        const std::string &value = render.arguments[++k];
        if (option == "--select") {
            options.select = value;
        } else {
            REQUIRE(option == "--workers");
            options.workers = std::stoi(value);
        }
    }
    return options;
}

struct Printed {
    std::FILE *file = std::tmpfile();
    ~Printed() { std::fclose(file); }
    std::vector<std::string> lines(const fs::path &run) {
        std::fflush(file);
        std::rewind(file);
        std::string text;
        for (int character; (character = std::fgetc(file)) != EOF;) text += static_cast<char>(character);
        std::vector<std::string> out;
        for (const std::string &line : lines_of(text)) out.push_back(replace_all(line, run.string(), kRunPlaceholder));
        return out;
    }
};

std::vector<std::string> obs_html_files(const fs::path &run) {
    std::vector<fs::path> paths;
    for (const fs::directory_entry &entry : fs::directory_iterator(run / "obs_html")) paths.push_back(entry.path());
    std::ranges::sort(paths);
    std::vector<std::string> files;
    for (const fs::path &path : paths) {
        const std::string data = read_file(path);
        files.push_back(std::format("{} {} {:08x}", path.filename().string(), data.size(),
                                    golden::crc32_zlib(data.data(), data.size())));
    }
    return files;
}

std::string panel_of(const fs::path &page) {
    const std::string text = read_file(page);
    const size_t body = text.find("<body>");
    REQUIRE(body != std::string::npos);
    const size_t start = body + std::string_view("<body>").size();
    if (text.compare(start, 8, "<details") != 0) return "";
    const size_t end = text.find(kPanelEnd, start);
    REQUIRE(end != std::string::npos);
    return text.substr(start, end + kPanelEnd.size() - start);
}

fs::path fresh_run(std::string_view name) {
    const fs::path run = kOutput / name;
    fs::remove_all(run);
    fs::create_directories(run.parent_path());
    fs::copy(kGolden / "pages_input", run, fs::copy_options::recursive);
    return run;
}

}  // namespace

TEST_CASE(the_pages_of_a_run_are_the_reference_renderers) {
    const fs::path run = fresh_run("pages_run");
    const std::vector<ExpectedRender> renders = expected_renders();
    REQUIRE(renders.size() == 3);
    for (const ExpectedRender &render : renders) {
        test::note(std::format("render {}", render.name));
        spc::AlpasimPagesOptions options = options_of(render, run);
        Printed printed;
        options.log = printed.file;
        const auto summary = spc::alpasim_render_pages(options);
        if (!summary) test::note(summary.error());
        REQUIRE(summary.has_value());
        CHECK_EQ(summary->pages, static_cast<int>(render.panels.size()));
        CHECK_EQ(printed.lines(run), render.printed);
        CHECK_EQ(obs_html_files(run), render.files);
        for (const auto &[page, panel] : render.panels) {
            REQUIRE(fs::is_regular_file(run / "obs_html" / page));
            const std::string written = panel_of(run / "obs_html" / page);
            if (written != panel) test::note(std::format("{}:\n  C++       {}\n  reference {}", page, written, panel));
            CHECK(written == panel);
        }
    }
}

TEST_CASE(a_run_the_script_could_not_render_is_refused) {
    Printed printed;
    spc::AlpasimPagesOptions options;
    options.log = printed.file;
    options.run_dir = kOutput / "no_such_run";
    auto refused = spc::alpasim_render_pages(options);
    REQUIRE(!refused.has_value());
    CHECK(refused.error().find("no obs_html/ under") != std::string::npos);
    // no results-summary.json: the run was not scored or tidied
    const fs::path untidied = fresh_run("untidied");
    fs::remove(untidied / "details" / "results-summary.json");
    options.run_dir = untidied;
    refused = spc::alpasim_render_pages(options);
    REQUIRE(!refused.has_value());
    CHECK(refused.error().find("has not been scored or tidied") != std::string::npos);
    // no page_data.json: alpasim_page_data.py did not run
    const fs::path no_data = fresh_run("no_data");
    fs::remove(no_data / "obs_html" / "page_data.json");
    options.run_dir = no_data;
    refused = spc::alpasim_render_pages(options);
    REQUIRE(!refused.has_value());
    CHECK(refused.error().find("alpasim_page_data.py writes it") != std::string::npos);
    options.run_dir = fresh_run("bad_select");
    options.select = "worst";
    CHECK(!spc::alpasim_render_pages(options).has_value());
}

#ifdef SPC_COSIM_PAGES_BINARY
TEST_CASE(the_program_takes_the_reference_scripts_command_line) {
    const fs::path run = fresh_run("program_run");
    const std::string command = std::format("'{}' --alpasim '{}' --select all --prune --workers 2 > '{}' 2>&1",
                                            SPC_COSIM_PAGES_BINARY, run.string(), (kOutput / "program.log").string());
    const int status = std::system(command.c_str());
    CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);
    CHECK(read_file(kOutput / "program.log").starts_with("[render_alpasim_obs_html] "));
    CHECK(fs::is_regular_file(run / "obs_html" / "index.html"));
    const std::string bad = std::format("'{}' --alpasim '{}' --select worst > /dev/null 2>&1", SPC_COSIM_PAGES_BINARY, run.string());
    const int usage = std::system(bad.c_str());
    CHECK(WIFEXITED(usage) && WEXITSTATUS(usage) == 2);
}
#endif
