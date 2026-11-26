// The nuPlan runs' replay pages (src/cosim/nuplan_pages) against the golden tests/golden/nuplan/pages_expected.txt
// (the committed one is the reference's scripts/eval/render_obs_html.py, recorded by
// tools/export_nuplan_page_goldens.py until 2026-11-25, git history; in the golden update mode this test writes it):
// the synthetic group folder
// pages_input/ (with the page_data.json eval/scripts/eval/nuplan_page_data.py wrote of it) is rendered three times in
// a row as the golden's renders were (every scenario, the job's failures with --prune, the infractions from the pages
// alone), and after each render every file of obs_html/ must have the reference's size and CRC32, each page the
// reference's panel, and the printed line must be the script's. Then: a page holds the replay it was rendered from,
// page tokens, the refusals, and spc_cosim_pages --nuplan's command line.
#include "cosim/cosim_pages.hpp"
#include "cosim/nuplan_pages.hpp"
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

namespace {

namespace fs = std::filesystem;

const fs::path kGolden = fs::path(SPC_REPO_ROOT) / "tests/golden/nuplan";
const fs::path kOutput = SPC_TEST_OUTPUT_DIR;
constexpr std::string_view kGroupPlaceholder = "${GROUP}";
constexpr std::string_view kPanelEnd = "</details>";

std::string read_file(const fs::path &path) {
    std::ifstream file(path, std::ios::binary);
    REQUIRE(file.good());
    std::stringstream text;
    text << file.rdbuf();
    return text.str();
}

void write_file(const fs::path &path, std::string_view text) {
    fs::create_directories(path.parent_path());
    std::ofstream file(path, std::ios::binary);
    file << text;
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

// One render of pages_expected.txt: its command line, the lines it printed, the files of obs_html/ after it
// ("<name> <size> <crc32>") and the panel of each page it wrote ("" for a scenario without a row).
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

// render_obs_html.py's arguments as the golden lists them (the forms the job scripts use)
spc::NuplanPagesOptions options_of(const ExpectedRender &render, const fs::path &group) {
    spc::NuplanPagesOptions options;
    options.group_dir = group;
    for (size_t k = 0; k < render.arguments.size(); ++k) {
        const std::string &option = render.arguments[k];
        if (option == "--prune") {
            options.prune = true;
        } else if (option == "--tokens") {
            while (k + 1 < render.arguments.size() && !render.arguments[k + 1].starts_with("--")) {
                options.tokens.push_back(render.arguments[++k]);
            }
        } else {
            REQUIRE(k + 1 < render.arguments.size());
            const std::string &value = render.arguments[++k];
            if (option == "--max-score") {
                options.max_score = std::stod(value);
            } else if (option == "--metric") {
                options.metrics.push_back(value);
            } else {
                REQUIRE(option == "--workers");
                options.workers = std::stoi(value);
            }
        }
    }
    return options;
}

// A render's printed lines, with the group folder written as ${GROUP} as the golden has it.
struct Printed {
    std::FILE *file = std::tmpfile();
    ~Printed() { std::fclose(file); }
    std::vector<std::string> lines(const fs::path &group) {
        std::fflush(file);
        std::rewind(file);
        std::string text;
        for (int character; (character = std::fgetc(file)) != EOF;) text += static_cast<char>(character);
        std::vector<std::string> out;
        for (const std::string &line : lines_of(text)) out.push_back(replace_all(line, group.string(), kGroupPlaceholder));
        return out;
    }
};

std::vector<std::string> obs_html_files(const fs::path &group) {
    std::vector<fs::path> paths;
    for (const fs::directory_entry &entry : fs::directory_iterator(group / "obs_html")) paths.push_back(entry.path());
    std::ranges::sort(paths);
    std::vector<std::string> files;
    for (const fs::path &path : paths) {
        const std::string data = read_file(path);
        files.push_back(std::format("{} {} {:08x}", path.filename().string(), data.size(),
                                    golden::crc32_zlib(data.data(), data.size())));
    }
    return files;
}

// What the renderer put after the page's <body>: the panel, or nothing.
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

fs::path fresh_group(std::string_view name) {
    const fs::path group = kOutput / name;
    fs::remove_all(group);
    fs::create_directories(group.parent_path());
    fs::copy(kGolden / "pages_input", group, fs::copy_options::recursive);
    return group;
}

// What one render did, in pages_expected.txt's terms.
struct ObservedRender {
    int pages = 0;
    fs::path gallery;
    std::vector<std::string> printed, files;
    std::map<std::string, std::string> panels;  // the panel of every page the render wrote
};

// The renders of pages_expected.txt, one after the other on the group folder, as the golden's renders were. The pages
// a render wrote are those whose modification time is new: every file of obs_html/ is dated a day back before each
// render (file times come from a coarse clock, so comparing with the render's start could miss a page; the renderer
// reads no file times).
std::vector<ObservedRender> render_all(const std::vector<ExpectedRender> &renders, const fs::path &group) {
    std::vector<ObservedRender> observed;
    for (const ExpectedRender &render : renders) {
        spc::NuplanPagesOptions options = options_of(render, group);
        Printed printed;
        options.log = printed.file;
        const fs::file_time_type started = fs::file_time_type::clock::now() - std::chrono::hours(1);
        if (fs::is_directory(group / "obs_html")) {
            for (const fs::directory_entry &entry : fs::directory_iterator(group / "obs_html")) {
                fs::last_write_time(entry.path(), started - std::chrono::hours(23));
            }
        }
        const auto summary = spc::nuplan_render_pages(options);
        if (!summary) test::note(summary.error());
        REQUIRE(summary.has_value());
        ObservedRender &done = observed.emplace_back();
        done.pages = summary->pages;
        done.gallery = summary->gallery;
        done.printed = printed.lines(group);
        done.files = obs_html_files(group);
        for (const fs::directory_entry &entry : fs::directory_iterator(group / "obs_html")) {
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

spc::NuplanPagesOptions quiet_options(const fs::path &group, Printed &printed) {
    spc::NuplanPagesOptions options;
    options.group_dir = group;
    options.workers = 2;
    options.log = printed.file;
    return options;
}

}  // namespace

// Golden update mode (SPC_UPDATE_GOLDENS=1, tools/regenerate_goldens.sh): pages_expected.txt is written first from
// the same renders on a fresh copy of pages_input/ (the render lines are the inputs and stay).
TEST_CASE(the_pages_of_a_group_are_the_reference_renderers) {
    if (test::updating_goldens()) {
        const std::vector<ExpectedRender> inputs = expected_renders();
        const std::string text = pages_expected_text(inputs, render_all(inputs, fresh_group("pages_update")));
        test::write_golden_file((kGolden / "pages_expected.txt").string(), text);
    }
    const fs::path group = fresh_group("pages_group");
    const std::vector<ExpectedRender> renders = expected_renders();
    REQUIRE(renders.size() == 3);
    const std::vector<ObservedRender> observed = render_all(renders, group);
    for (size_t render_idx = 0; render_idx < renders.size(); ++render_idx) {
        const ExpectedRender &render = renders[render_idx];
        const ObservedRender &done = observed[render_idx];
        test::note(std::format("render {}", render.name));
        CHECK_EQ(done.pages, static_cast<int>(render.panels.size()));
        CHECK_EQ(done.gallery, group / "obs_html" / "index.html");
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

TEST_CASE(a_page_holds_the_replay_it_was_rendered_from) {
    // scenario ...05 has no replay: its older page under another name is the source, and goes once rendered again
    const fs::path group = fresh_group("pages_source");
    const auto old_payload = spc::read_replay_source(group / "obs_html/s0.60_DIR_old_type_1f00a7c3e5b20005.html");
    const auto replay_payload = spc::read_replay_source(group / "obs_html/1f00a7c3e5b20001.replay.zlib");
    REQUIRE(old_payload.has_value());
    REQUIRE(replay_payload.has_value());
    Printed printed;
    spc::NuplanPagesOptions options = quiet_options(group, printed);
    options.max_score = 0.9;
    options.prune = true;
    const auto summary = spc::nuplan_render_pages(options);
    REQUIRE(summary.has_value());
    CHECK_EQ(summary->pages, 4);
    CHECK_EQ(summary->pruned, 6);
    CHECK(!fs::exists(group / "obs_html/s0.60_DIR_old_type_1f00a7c3e5b20005.html"));
    const auto from_old = spc::read_replay_source(group / "obs_html/s0.00_OFF_DIR_STALL_near_multiple_vehicles_1f00a7c3e5b20005.html");
    const auto from_replay = spc::read_replay_source(group / "obs_html/s0.00_COL_starting_left_turn_1f00a7c3e5b20001.html");
    REQUIRE(from_old.has_value());
    REQUIRE(from_replay.has_value());
    CHECK(*from_old == *old_payload);
    CHECK(*from_replay == *replay_payload);
    // the ego's collision flags read from the page as from the replay: the first is frame 37
    const auto metrics = spc::read_replay_chunk_f32(group / "obs_html/s0.00_COL_starting_left_turn_1f00a7c3e5b20001.html", "metrics_f32");
    REQUIRE(metrics.has_value());
    CHECK_EQ(metrics->frames, size_t{150});
    CHECK_EQ(metrics->at(36, 0, 0), 0.0f);
    CHECK_EQ(metrics->at(37, 0, 0), 1.0f);
    CHECK_EQ(metrics->at(0, 1, 0), 1.0f);  // a partner's flags, which the page does not link
    CHECK(!spc::read_replay_chunk_f32(group / "obs_html/s0.00_COL_starting_left_turn_1f00a7c3e5b20001.html", "absent_f32"));
}

TEST_CASE(a_pages_token_is_the_last_part_of_its_name) {
    CHECK_EQ(spc::nuplan_page_token("obs_html/s0.00_COL_DIR_turn_1f00a7c3e5b20001.html"), std::string("1f00a7c3e5b20001"));
    CHECK_EQ(spc::nuplan_page_token("1f00a7c3e5b20001.html"), std::string("1f00a7c3e5b20001"));
    CHECK_EQ(spc::nuplan_page_token("notes.html"), std::string("notes"));
    CHECK_EQ(spc::nuplan_page_token("a_b_.html"), std::string(""));
    CHECK_EQ(spc::nuplan_page_token("s0.95_x.y_tok.html"), std::string("tok"));
}

TEST_CASE(a_group_the_script_could_not_render_is_refused) {
    Printed printed;
    // no replay and no page
    const fs::path empty = kOutput / "pages_empty";
    fs::remove_all(empty);
    fs::create_directories(empty / "obs_html");
    auto refused = spc::nuplan_render_pages(quiet_options(empty, printed));
    REQUIRE(!refused.has_value());
    CHECK(refused.error().starts_with("no obs_html/*.replay.zlib or rendered pages under"));
    // replays without page_data.json: nuplan_page_data.py did not run
    const fs::path group = fresh_group("pages_refused");
    const fs::path data = group / "obs_html" / spc::kNuplanPageDataFile;
    const std::string page_data = read_file(data);
    fs::remove(data);
    refused = spc::nuplan_render_pages(quiet_options(group, printed));
    REQUIRE(!refused.has_value());
    CHECK(refused.error().find("nuplan_page_data.py") != std::string::npos);
    // a --metric the table does not have, or one holding text: the script's KeyError and TypeError, only where the
    // score did not select the scenario already
    write_file(data, page_data);
    spc::NuplanPagesOptions options = quiet_options(group, printed);
    options.max_score = 0.0;
    options.metrics = {"no_such_metric"};
    refused = spc::nuplan_render_pages(options);
    REQUIRE(!refused.has_value());
    CHECK(refused.error().find("no column no_such_metric") != std::string::npos);
    options.metrics = {"log_name"};
    CHECK(!spc::nuplan_render_pages(options).has_value());
    options.max_score = 2.0;  // the scores select every scenario but the one without a score: only it reads the metric
    options.metrics = {"no_such_metric"};
    refused = spc::nuplan_render_pages(options);
    REQUIRE(!refused.has_value());
    CHECK(refused.error().starts_with("scenario 1f00a7c3e5b20004: no column no_such_metric"));
    // a file nuplan_page_data.py does not write
    for (std::string_view broken : {R"({"rows": {"t": 1}, "violation_steps": {}, "comfort": {}})",
                                    R"({"rows": {}, "violation_steps": {"t": {"speed_limit_compliance": -1}}, "comfort": {}})",
                                    R"({"rows": {}, "violation_steps": {}, "comfort": {"t": [{"metric": "ego_jerk"}]}})",
                                    R"({"rows": {}, "violation_steps": {}})", "[]"}) {
        write_file(data, broken);
        if (spc::nuplan_render_pages(quiet_options(group, printed))) test::note(std::format("taken: {}", broken));
        CHECK(!spc::nuplan_render_pages(quiet_options(group, printed)).has_value());
    }
}

#ifdef SPC_COSIM_PAGES_BINARY
TEST_CASE(the_program_takes_the_reference_scripts_command_line) {
    const fs::path group = fresh_group("pages_program");
    const fs::path log = kOutput / "pages_program.log";
    const std::string command =
        std::format("'{}' --nuplan '{}' --max-score 0.9 --prune --workers 2 --tokens 2a00b8d4f6c30006 3b00c9e507d40007 "
                    "--metric ego_is_comfortable > '{}' 2>&1",
                    SPC_COSIM_PAGES_BINARY, group.string(), log.string());
    CHECK_EQ(std::system(command.c_str()), 0);
    // failures (4) and the comfort failure of ...02 (already one), the unscored replay, a token without a replay
    CHECK_EQ(read_file(log), std::format("[render_obs_html] 8 replays, 6 scenarios selected, 5 pages rendered, 1 selected "
                                         "without a replay, 6 replays pruned -> {}/obs_html/index.html\n",
                                         group.string()));
    CHECK(fs::is_regular_file(group / "obs_html/2a00b8d4f6c30006.html"));
    // a bad command line: exit code 2 and the usage
    for (std::string_view arguments : {"--nuplan", "--nuplan a b", "--nuplan a --max-score x", "--nuplan a --select all"}) {
        const std::string bad = std::format("'{}' {} > '{}' 2>&1", SPC_COSIM_PAGES_BINARY, arguments, log.string());
        const int status = std::system(bad.c_str());
        CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 2);
        CHECK(read_file(log).starts_with("usage: spc_cosim_pages"));
    }
}
#endif
