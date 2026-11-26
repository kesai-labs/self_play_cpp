// The AlpaSim runs' replay pages (src/cosim/alpasim_pages) against the golden tests/golden/alpasim/pages_expected.txt
// (the committed one is the reference's scripts/eval/render_alpasim_obs_html.py, recorded by
// tools/export_alpasim_page_goldens.py until 2026-11-25, git history; in the golden update mode this test writes it):
// the synthetic tidied run pages_input/ (with the page_data.json
// eval/scripts/eval/alpasim_page_data.py wrote of it) is rendered three times in a row as the golden's renders were
// (every scene, the job's imperfect ones with --prune, the failed ones from the pages alone), and after each render
// every file of obs_html/ must have the reference's size and CRC32, each page the reference's panel, and the printed
// line must be the script's. Then the refusals and spc_cosim_pages --alpasim's command line.
#include "cosim/alpasim_pages.hpp"
#include "tests/env/crc32.hpp"
#include "tests/harness/test_harness.hpp"

#include <algorithm>
#include <chrono>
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

// What one render did, in pages_expected.txt's terms.
struct ObservedRender {
    int pages = 0;
    fs::path gallery;
    std::vector<std::string> printed, files;
    std::map<std::string, std::string> panels;  // the panel of every page the render wrote
};

// The renders of pages_expected.txt, one after the other on the run folder, as the golden's renders were. The pages
// a render wrote are those whose modification time is new: every file of obs_html/ is dated a day back before each
// render (file times come from a coarse clock, so comparing with the render's start could miss a page; the renderer
// reads no file times).
std::vector<ObservedRender> render_all(const std::vector<ExpectedRender> &renders, const fs::path &run) {
    std::vector<ObservedRender> observed;
    for (const ExpectedRender &render : renders) {
        spc::AlpasimPagesOptions options = options_of(render, run);
        Printed printed;
        options.log = printed.file;
        const fs::file_time_type started = fs::file_time_type::clock::now() - std::chrono::hours(1);
        if (fs::is_directory(run / "obs_html")) {
            for (const fs::directory_entry &entry : fs::directory_iterator(run / "obs_html")) {
                fs::last_write_time(entry.path(), started - std::chrono::hours(23));
            }
        }
        const auto summary = spc::alpasim_render_pages(options);
        if (!summary) test::note(summary.error());
        REQUIRE(summary.has_value());
        ObservedRender &done = observed.emplace_back();
        done.pages = summary->pages;
        done.printed = printed.lines(run);
        done.files = obs_html_files(run);
        for (const fs::directory_entry &entry : fs::directory_iterator(run / "obs_html")) {
            const fs::path &page = entry.path();
            if (page.extension() != ".html" || page.filename() == "index.html") continue;
            if (fs::last_write_time(page) >= started) done.panels[page.filename().string()] = panel_of(page);
        }
        REQUIRE(static_cast<int>(done.panels.size()) == done.pages);
    }
    return observed;
}

// pages_expected.txt from the renders: each render's command line (the input), then what it printed, the files of
// obs_html/ after it and the panel of each page it wrote (empty for a page without one: "panel <page> ").
std::string pages_expected_text(const std::vector<ExpectedRender> &renders, const std::vector<ObservedRender> &observed) {
    std::string text;
    for (size_t render_idx = 0; render_idx < renders.size(); ++render_idx) {
        text += "render " + renders[render_idx].name;
        for (const std::string &argument : renders[render_idx].arguments) text += " " + argument;
        text += "\n";
        for (const std::string &line : observed[render_idx].printed) text += "stdout " + line + "\n";
        for (const std::string &file : observed[render_idx].files) text += "file " + file + "\n";
        for (const auto &[page, panel] : observed[render_idx].panels) text += "panel " + page + " " + panel + "\n";
    }
    return text + "end\n";
}

}  // namespace

// Golden update mode (SPC_UPDATE_GOLDENS=1, tools/regenerate_goldens.sh): pages_expected.txt is written first from
// the same renders on a fresh copy of pages_input/ (the render lines are the inputs and stay).
TEST_CASE(the_pages_of_a_run_are_the_reference_renderers) {
    if (test::updating_goldens()) {
        const std::vector<ExpectedRender> inputs = expected_renders();
        const std::string text = pages_expected_text(inputs, render_all(inputs, fresh_run("pages_update")));
        test::write_golden_file((kGolden / "pages_expected.txt").string(), text);
    }
    const fs::path run = fresh_run("pages_run");
    const std::vector<ExpectedRender> renders = expected_renders();
    REQUIRE(renders.size() == 3);
    const std::vector<ObservedRender> observed = render_all(renders, run);
    for (size_t render_idx = 0; render_idx < renders.size(); ++render_idx) {
        const ExpectedRender &render = renders[render_idx];
        const ObservedRender &done = observed[render_idx];
        test::note(std::format("render {}", render.name));
        CHECK_EQ(done.pages, static_cast<int>(render.panels.size()));
        CHECK_EQ(done.printed, render.printed);
        CHECK_EQ(done.files, render.files);
        for (const auto &[page, panel] : render.panels) {
            const auto written = done.panels.find(page);
            REQUIRE(written != done.panels.end());
            if (written->second != panel) {
                test::note(std::format("{}:\n  C++    {}\n  golden {}", page, written->second, panel));
            }
            CHECK(written->second == panel);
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
