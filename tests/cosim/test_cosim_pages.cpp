// The CARLA runs' replay pages (src/cosim/cosim_pages) against the golden tests/golden/cosim/pages_expected.txt (the
// committed one is the reference's scripts/eval/render_carla_obs_html.py, recorded by tools/export_cosim_goldens.py
// until 2026-11-25, git history): the synthetic run folder pages_input/ (an input, never written) is rendered twice
// as the golden's renders were (failures with the routes file, then all without it), and after each render every file
// of obs_html/ must have the golden's size and CRC32, each page the golden's panel and marks, and the printed lines
// must be the golden's. Then the pieces: page names, the failure rule, the world logs' meta, the replay inside a page,
// the pages of a route run in several parts (not in the reference), and the refusals. In the golden update mode the
// test writes pages_expected.txt (see below).
#include "cosim/cosim_pages.hpp"
#include "tests/env/crc32.hpp"
#include "tests/harness/test_harness.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <format>
#include <fstream>
#include <map>
#include <sstream>

namespace {

namespace fs = std::filesystem;

const fs::path kGolden = fs::path(SPC_REPO_ROOT) / "tests/golden/cosim";
const fs::path kOutput = SPC_TEST_OUTPUT_DIR;
constexpr std::string_view kRunPlaceholder = "${RUN}";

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

// One render of pages_expected.txt: its command line, the lines it printed, the files of obs_html/ after it
// ("<name> <size> <crc32>") and the panel of each page it wrote.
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
            renders.back().panels[rest.substr(0, name_end)] = rest.substr(name_end + 1);
        } else {
            REQUIRE(kind == "end");
        }
    }
    return renders;
}

spc::CosimPagesOptions options_of(const ExpectedRender &render, const fs::path &run) {
    spc::CosimPagesOptions options;
    options.run_dir = run;
    for (size_t k = 0; k + 1 < render.arguments.size(); k += 2) {
        const std::string &option = render.arguments[k];
        const std::string &value = render.arguments[k + 1];
        if (option == "--routes") {
            REQUIRE(value.starts_with("{run}/"));
            options.routes_xml = run / value.substr(6);
        } else if (option == "--select") {
            options.all = value == "all";
        } else {
            REQUIRE(option == "--workers");
            options.workers = std::stoi(value);
        }
    }
    return options;
}

// A render's printed lines, with the run folder written as ${RUN} as the golden has it.
struct Printed {
    std::FILE *file = std::tmpfile();
    ~Printed() { std::fclose(file); }
    std::vector<std::string> lines(const fs::path &run) {
        std::fflush(file);
        std::rewind(file);
        std::string text;
        for (int character; (character = std::fgetc(file)) != EOF;) text += static_cast<char>(character);
        std::vector<std::string> out;
        for (std::string line : lines_of(text)) {
            for (size_t at = line.find(run.string()); at != std::string::npos; at = line.find(run.string())) {
                line.replace(at, run.string().size(), kRunPlaceholder);
            }
            out.push_back(line);
        }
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

// What the renderer put after the page's <body>: the panel, then the marks script.
std::string panel_of(const fs::path &page) {
    const std::string text = read_file(page);
    const size_t body = text.find("<body>");
    REQUIRE(body != std::string::npos);
    const size_t start = body + std::string_view("<body>").size();
    const size_t end = text.find("</script>", start);
    REQUIRE(end != std::string::npos);
    return text.substr(start, end + std::string_view("</script>").size() - start);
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

// The renders of pages_expected.txt, one after the other on the run folder, as the golden's renders were. The pages a
// render wrote are those whose modification time is new: every file of obs_html/ is dated a day back before each
// render (file times come from a coarse clock, so comparing with the render's start could miss a page; the renderer
// reads no file times).
std::vector<ObservedRender> render_all(const std::vector<ExpectedRender> &renders, const fs::path &run) {
    std::vector<ObservedRender> observed;
    for (const ExpectedRender &render : renders) {
        spc::CosimPagesOptions options = options_of(render, run);
        Printed printed;
        options.log = printed.file;
        const fs::file_time_type started = fs::file_time_type::clock::now() - std::chrono::hours(1);
        if (fs::is_directory(run / "obs_html")) {
            for (const fs::directory_entry &entry : fs::directory_iterator(run / "obs_html")) {
                fs::last_write_time(entry.path(), started - std::chrono::hours(23));
            }
        }
        const auto summary = spc::cosim_render_pages(options);
        if (!summary) test::note(summary.error());
        REQUIRE(summary.has_value());
        ObservedRender &done = observed.emplace_back();
        done.pages = summary->pages;
        done.gallery = summary->gallery;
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
// obs_html/ after it and the panel of each page it wrote.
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

spc::JsonValue parse(std::string_view text) {
    auto json = spc::json_parse(text);
    REQUIRE(json.has_value());
    return std::move(*json);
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
    REQUIRE(renders.size() == 2);
    const std::vector<ObservedRender> observed = render_all(renders, run);
    for (size_t render_idx = 0; render_idx < renders.size(); ++render_idx) {
        const ExpectedRender &render = renders[render_idx];
        const ObservedRender &done = observed[render_idx];
        test::note(std::format("render {}", render.name));
        CHECK_EQ(done.pages, static_cast<int>(render.panels.size()));
        CHECK_EQ(done.gallery, run / "obs_html" / "index.html");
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
    // the input's page of route 2 has its replay in two payload chunks; the rendered page in one
    const fs::path run = fresh_run("pages_source");
    const fs::path old_page = kGolden / "pages_input/obs_html/ds012.5_TIMEOUT_route02_s1.html";
    const auto from_old = spc::read_replay_source(old_page);
    REQUIRE(from_old.has_value());
    spc::CosimPagesOptions options;
    options.run_dir = run;
    options.routes_xml = run / "routes.xml";
    Printed printed;
    options.log = printed.file;
    REQUIRE(spc::cosim_render_pages(options).has_value());
    const auto from_new = spc::read_replay_source(run / "obs_html/ds012.5_COL_TIMEOUT_Town02_route02_s1.html");
    REQUIRE(from_new.has_value());
    CHECK(*from_new == *from_old);
    CHECK(!fs::exists(run / "obs_html/ds012.5_TIMEOUT_route02_s1.html"));  // the older page is gone
    // a .replay.zlib is read as it is
    const fs::path replay = kGolden / "pages_input/routes/route_01_s2.obs_html.replay.zlib";
    const std::string bytes = read_file(replay);
    const auto read = spc::read_replay_source(replay);
    REQUIRE(read.has_value());
    CHECK(std::string(read->begin(), read->end()) == bytes);
}

// Not in the reference, whose route runs have one replay file: a route run longer than the file's frames has one
// more file per further part (cosim_obs_replay.hpp) and gets one page per part.
TEST_CASE(a_long_route_run_gets_one_page_per_part) {
    // route 0's second record (rep 1, the attempt of 10-00-00) as three parts of 120 frames each, with three
    // different tracks: route 3's replay, its own and its third record's
    const fs::path run = fresh_run("pages_parts");
    const fs::path route_obs = run / "routes/route_00_s1/obs_html";
    const fs::path golden_replay = kGolden / "pages_input/routes/route_00_s1/obs_html/2026-11-20_10-00-00.replay.zlib";
    fs::rename(route_obs / "2026-11-20_10-00-00.replay.zlib", route_obs / "2026-11-20_10-00-00.replay.part2.zlib");
    fs::copy_file(run / "routes/route_03/obs_html/2026-11-21_09-00-00.replay.zlib", route_obs / "2026-11-20_10-00-00.replay.zlib");
    fs::copy_file(route_obs / "2026-11-20_11-00-00.replay.zlib", route_obs / "2026-11-20_10-00-00.replay.part3.zlib");
    const std::vector<fs::path> sources = {route_obs / "2026-11-20_10-00-00.replay.zlib",
                                           route_obs / "2026-11-20_10-00-00.replay.part2.zlib",
                                           route_obs / "2026-11-20_10-00-00.replay.part3.zlib"};
    std::vector<std::vector<uint8_t>> replays;
    for (const fs::path &source : sources) {
        const auto frames = spc::read_replay_chunk_f32(source, "agent_f32");
        REQUIRE(frames.has_value() && frames->frames == 120);
        replays.push_back(spc::read_replay_source(source).value());
    }
    spc::CosimPagesOptions options;
    options.run_dir = run;
    options.routes_xml = run / "routes.xml";
    Printed printed;
    options.log = printed.file;
    const auto rendered = spc::cosim_render_pages(options);
    if (!rendered) test::note(rendered.error());
    REQUIRE(rendered.has_value());
    CHECK_EQ(rendered->pages, 6);  // the golden's four pages of the failed route runs and the two further parts

    // part 1 under the reference's page name, the others with _part<k>; each page holds its part's replay
    const std::string stem = "ds027.4_COL_RED_BLOCK_Town01_route00_rep1_s1";
    const std::vector<std::string> names = {stem + ".html", stem + "_part2.html", stem + "_part3.html"};
    std::vector<std::string> panels;
    const std::string gallery = read_file(run / "obs_html/index.html");
    for (size_t part = 0; part < 3; ++part) {
        REQUIRE(fs::is_regular_file(run / "obs_html" / names[part]));
        const auto embedded = spc::read_replay_source(run / "obs_html" / names[part]);
        REQUIRE(embedded.has_value());
        CHECK(*embedded == replays[part]);
        CHECK(gallery.contains("value=\"" + names[part] + "\""));
        panels.push_back(panel_of(run / "obs_html" / names[part]));
    }
    CHECK(!fs::exists(run / "obs_html" / (stem + "_part4.html")));

    // the panel: which part the page is, its ticks of the route's, links to the other parts
    CHECK(panels[0].contains("Town01 route 0 rep 1 seed 1 part 1 of 3 &middot; Failed - Agent got blocked</summary>"));
    CHECK(panels[0].contains("<div style=\"color:#7f8ba0\">part 1 of 3: ticks 0 to 119 of the route's 360 &middot; <a href=\""
                             + names[1] + "\" style=\"color:inherit\">part 2</a> &middot; <a href=\"" + names[2]
                             + "\" style=\"color:inherit\">part 3</a></div>"));
    CHECK(panels[1].contains("part 2 of 3: ticks 120 to 239 of the route's 360 &middot; <a href=\"" + names[0]
                             + "\" style=\"color:inherit\">part 1</a> &middot; <a href=\"" + names[2]
                             + "\" style=\"color:inherit\">part 3</a></div>"));
    CHECK(panels[2].contains("seed 1 part 3 of 3 &middot;") && panels[2].contains("part 3 of 3: ticks 240 to 359 of the route's 360"));
    // the infractions are placed on the whole route: the red light on the telemetry's row 50 (part 1's step 50), the
    // first collision and the block on part 2's track (the route's ticks 131 and 236: its steps 11 and 116), the
    // second collision within 5 m of no part. A page links its own steps and names the other parts' with their page;
    // the seconds are the route's
    const std::string other = "\" style=\"color:inherit;text-decoration:underline dotted\">";
    CHECK(panels[0].contains("onclick=\"step=50;play=false;updateBtn();draw(true);return false\">step 50 (2.5 s)</a>"));
    CHECK(panels[1].contains("<a href=\"" + names[0] + other + "part 1, step 50 (2.5 s)</a>"));
    CHECK(panels[2].contains("<a href=\"" + names[0] + other + "part 1, step 50 (2.5 s)</a>"));
    CHECK(panels[1].contains("onclick=\"step=11;play=false;updateBtn();draw(true);return false\">step 11 (6.6 s)</a>"));
    CHECK(panels[1].contains("onclick=\"step=116;play=false;updateBtn();draw(true);return false\">step 116 (11.8 s)</a>"));
    CHECK(panels[0].contains("<a href=\"" + names[1] + other + "part 2, step 11 (6.6 s)</a>"));
    CHECK(panels[2].contains("<a href=\"" + names[1] + other + "part 2, step 116 (11.8 s)</a>"));
    for (const std::string &panel : panels) CHECK(panel.contains("id=212 at (x=364.0, y=183.5, z=0.032) &middot; beyond the replay"));
    // the ego's marks in each page's own steps; the block's 40 frames from the route's tick 236 go on in part 3
    CHECK(panels[0].ends_with("<script>window.REPLAY_AGENT_MARKS=[[0,50,90,\"LEADERBOARD RED LIGHT\"]];</script>"));
    CHECK(panels[1].ends_with("<script>window.REPLAY_AGENT_MARKS=[[0,11,51,\"LEADERBOARD COLLISION\"],"
                              "[0,116,156,\"LEADERBOARD BLOCKED\"]];</script>"));
    CHECK(panels[2].ends_with("<script>window.REPLAY_AGENT_MARKS=[[0,0,36,\"LEADERBOARD BLOCKED\"]];</script>"));

    // a tidied run keeps only the pages: rendered again from them, every file of obs_html/ is the same
    const std::vector<std::string> files = obs_html_files(run);
    for (const fs::path &source : sources) fs::remove(source);
    fs::remove(route_obs / "2026-11-20_11-00-00.replay.zlib");
    const auto from_pages = spc::cosim_render_pages(options);
    if (!from_pages) test::note(from_pages.error());
    REQUIRE(from_pages.has_value());
    CHECK_EQ(from_pages->pages, 6);
    CHECK_EQ(obs_html_files(run), files);

    // the route run with one replay file again (driven again, or rendered with the first part only): its page is
    // the golden's and the further parts' pages are gone
    fs::copy_file(golden_replay, route_obs / "2026-11-20_10-00-00.replay.zlib");
    const auto one_part = spc::cosim_render_pages(options);
    if (!one_part) test::note(one_part.error());
    REQUIRE(one_part.has_value());
    CHECK_EQ(one_part->pages, 4);
    CHECK(panel_of(run / "obs_html" / names[0]) == expected_renders().front().panels.at(names[0]));
    CHECK(!fs::exists(run / "obs_html" / names[1]) && !fs::exists(run / "obs_html" / names[2]));
}

TEST_CASE(a_replay_page_needs_canonical_payload_chunks) {
    const fs::path dir = kOutput / "pages_chunks";
    const std::string open = "<script type=\"application/octet-stream\" class=\"payload-chunk\">";
    write_file(dir / "good.html", "<body>" + open + "QUJD</script>\n" + open + "QQ==</script></body>");
    const auto good = spc::read_replay_source(dir / "good.html");
    REQUIRE(good.has_value());
    CHECK(*good == (std::vector<uint8_t>{'A', 'B', 'C', 'A'}));
    // a chunk with other characters is not one (the pattern does not match it); without any chunk: an error
    write_file(dir / "none.html", "<body>" + open + "QU JD</script></body>");
    CHECK(!spc::read_replay_source(dir / "none.html").has_value());
    // padding inside a chunk, or a chunk that is not a multiple of four: Pythons differ, refused
    for (std::string_view chunk : {"QQ==QUJD", "QUJ", "Q==="}) {
        write_file(dir / "bad.html", "<body>" + open + std::string(chunk) + "</script></body>");
        if (spc::read_replay_source(dir / "bad.html")) test::note(std::format("'{}' was taken", chunk));
        CHECK(!spc::read_replay_source(dir / "bad.html").has_value());
    }
}

TEST_CASE(the_world_logs_meta_is_read_from_stored_and_deflated_archives) {
    // np.savez (stored) and np.savez_compressed (deflated) archives of the golden input
    const auto stored = spc::npz_read_string(kGolden / "pages_input/routes/route_01_s2.world_log.npz", "meta");
    if (!stored) test::note(stored.error());
    REQUIRE(stored.has_value());
    CHECK_EQ(*stored, std::string(R"json({"town": "Town01", "dt": 0.1, "tick_dt": 0.05, "offset": [-204.0, 148.5]})json"));
    const auto deflated =
        spc::npz_read_string(kGolden / "pages_input/routes/route_00_s1/world_log/2026-11-20_11-00-00.npz", "meta");
    REQUIRE(deflated.has_value());
    CHECK_EQ(*deflated, std::string(R"json({"town": "Town01", "offset": []})json"));
    // a member that is not there, a member that is no unicode scalar, a file that is no archive
    CHECK(!spc::npz_read_string(kGolden / "pages_input/routes/route_01_s2.world_log.npz", "absent").has_value());
    CHECK(!spc::npz_read_string(kGolden / "pages_input/routes/route_01_s2.world_log.npz", "ego").has_value());
    CHECK(!spc::npz_read_string(kGolden / "pages_input/routes.xml", "meta").has_value());
}

TEST_CASE(page_names_and_the_failure_rule_follow_the_reference) {
    const spc::JsonValue blocked = parse(R"json({"route_id": "RouteScenario_7_rep2", "status": "Failed - Agent got blocked",
        "scores": {"score_composed": 4.25, "score_route": 10, "score_penalty": 0.5},
        "infractions": {"vehicle_blocked": ["Agent got blocked at (x=1.0, y=2.0, z=0.0)"], "collisions_layout": null,
                        "scenario_timeouts": ["Agent timed out"], "min_speed_infractions": ["slow"]}})json");
    CHECK(spc::carla_route_failed(blocked));
    CHECK_EQ(spc::carla_page_name(blocked, "Town05", "3").value_or(""), std::string("ds004.2_BLOCK_TIMEOUT_Town05_route07_rep2_s3.html"));
    CHECK_EQ(spc::carla_page_name(blocked, "", std::nullopt).value_or(""), std::string("ds004.2_BLOCK_TIMEOUT_route07_rep2.html"));
    // completed with only a minimum-speed infraction: passed; any other status: failed
    const spc::JsonValue passed = parse(R"json({"route_id": "RouteScenario_12", "status": "Perfect",
        "scores": {"score_composed": 100, "score_route": 100, "score_penalty": 1},
        "infractions": {"min_speed_infractions": ["slow"]}})json");
    CHECK(!spc::carla_route_failed(passed));
    CHECK_EQ(spc::carla_page_name(passed, "Town10HD", std::nullopt).value_or(""), std::string("ds100.0_Town10HD_route12.html"));
    CHECK(spc::carla_route_failed(parse(R"json({"route_id": "RouteScenario_1", "status": "Failed - Agent crashed"})json")));
    CHECK(spc::carla_route_failed(parse(R"json({"route_id": "RouteScenario_1"})json")));
    // Python's format: zero padding also before nan and inf; a score in text as float() reads it
    CHECK_EQ(spc::carla_page_name(parse(R"json({"route_id": "RouteScenario_1", "scores": {"score_composed": " 7.5 "}})json"), "", std::nullopt)
                 .value_or(""),
             std::string("ds007.5_route01.html"));
    // refused: no route id the leaderboard writes, a score that is not a number, infractions that are not lists
    CHECK(!spc::carla_page_name(parse(R"json({"route_id": "Route_1", "scores": {"score_composed": 1}})json"), "", std::nullopt));
    CHECK(!spc::carla_page_name(parse(R"json({"route_id": "RouteScenario_1", "scores": {"score_composed": "n/a"}})json"), "", std::nullopt));
    CHECK(!spc::carla_page_name(parse(R"json({"route_id": "RouteScenario_1", "scores": {}})json"), "", std::nullopt));
    CHECK(!spc::carla_page_name(parse(R"json({"route_id": "RouteScenario_1", "scores": {"score_composed": 1},
        "infractions": {"red_light": "one"}})json"), "", std::nullopt));
}

TEST_CASE(a_run_without_a_page_to_render_is_refused) {
    const fs::path run = kOutput / "pages_empty";
    fs::remove_all(run);
    fs::create_directories(run / "routes");
    spc::CosimPagesOptions options;
    options.run_dir = run;
    Printed printed;
    options.log = printed.file;
    const auto summary = spc::cosim_render_pages(options);
    REQUIRE(!summary.has_value());
    CHECK(summary.error().starts_with("no selected route run with a replay or a rendered page under"));
    // a routes file with a route without id
    const fs::path copy = fresh_run("pages_bad_routes");
    write_file(copy / "routes.xml", "<routes><route town=\"Town01\"/></routes>");
    options.run_dir = copy;
    options.routes_xml = copy / "routes.xml";
    CHECK(!spc::cosim_render_pages(options).has_value());
}
