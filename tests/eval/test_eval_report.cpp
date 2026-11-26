// The report files of the C++ self-play evaluation against the goldens (src/eval/eval_report.hpp; the committed
// goldens are the reference's files, from tools/export_eval_goldens.py, removed 2026-11-25, git history):
//   - python_float_repr against Python's repr and numpy_pairwise_sum against np.sum (tests/golden/eval/numbers.txt:
//     fixed data from Python and numpy, never written here);
//   - episode_metrics.csv and evaluation_summary.json byte for byte, for the episodes of the eval traces;
//   - the render filter as evaluation_utils parses and applies it;
//   - selected_failures.csv, failure_episodes.csv and the gallery of the tidy step over two shards of the trace
//     episodes: the gallery byte for byte, the tables cell for cell (the reference's tidy step re-read the tables
//     with pandas, whose default float parser keeps about 16 decimals, so numbers compare to within
//     1e-16 + 1e-14 of their value, everything else exactly);
//   - the results folder with the failure tables.
// Golden update mode (SPC_UPDATE_GOLDENS=1, tools/regenerate_goldens.sh): the reports and the tidy tables and gallery
// are written from what this code makes of the trace episodes (after test_eval_trace_parity wrote them, CTest
// DEPENDS); numbers.txt stays.
#include "eval/eval_replay.hpp"
#include "eval/eval_report.hpp"
#include "tests/env/eval_trace_golden.hpp"
#include "tests/harness/test_harness.hpp"

#include <algorithm>
#include <bit>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <format>
#include <fstream>
#include <print>
#include <sstream>
#include <unistd.h>

namespace {

std::string read_file(const std::string &path) {
    std::ifstream file(path, std::ios::binary);
    SPC_CHECK(file.good(), "cannot open {}", path);
    std::ostringstream text;
    text << file.rdbuf();
    return text.str();
}

// The values of numbers.txt's sum vectors (number_value of the removed exporter): exact in both languages.
double number_value(uint64_t seed, uint64_t index) {
    const uint64_t bits = golden::splitmix64(seed * 1000003u + index);
    const double value = (static_cast<double>(bits >> 11) / 9007199254740992.0 - 0.5)
                         * std::ldexp(1.0, static_cast<int>(bits & 63u) - 32);
    return seed % 2 ? static_cast<double>(static_cast<float>(value)) : value;
}

// The episodes of an eval trace as report rows (the reference's dicts, field by field).
std::vector<spc::EvalReportRow> trace_rows(const golden::EvalTraceCase &trace) {
    std::vector<spc::EvalReportRow> rows;
    for (const golden::EvalTraceEpisode &episode : trace.episodes) {
        spc::EvalReportRow row;
        for (const golden::EvalTraceField &field : episode.fields) {
            if (row.values.count < sim_log_key_count(1) && field.key == sim_log_key_name(row.values.count)) {
                row.values.values[row.values.count++] = static_cast<float>(golden::parse_hex_double(field.value));
            } else if (field.key == "active_agent_count") {
                row.active_agent_count = static_cast<float>(golden::parse_hex_double(field.value));
            } else if (field.key == "episode_timestep") {
                row.episode_timestep = static_cast<float>(golden::parse_hex_double(field.value));
            } else if (field.key == "seed") {
                row.seed = golden::parse_integer<uint64_t>(field.value);
            } else if (field.key == "map_name") {
                row.map_name = spc::eval_map_name(field.value);
            } else if (field.key == "scenario_id") {
                row.scenario_id = field.value;
            } else if (field.key == "agents_per_batch") {
                row.agents_per_batch = golden::parse_integer<int64_t>(field.value);
            }
        }
        rows.push_back(row);
    }
    return rows;
}

// Golden update mode: writes <name>_episode_metrics.csv and <name>_evaluation_summary.json from the case's episodes.
void check_reports(const std::string &name) {
    const golden::EvalTraceCase trace = golden::load_eval_trace_case(name);
    const std::vector<spc::EvalReportRow> rows = trace_rows(trace);
    REQUIRE(rows.size() == trace.episodes.size());
    const std::string csv = spc::eval_episode_metrics_csv(rows);
    const std::string csv_path = golden::eval_golden_path(name + "_episode_metrics.csv");
    const std::string json = spc::eval_summary_json(rows, trace.num_scenarios);
    const std::string json_path = golden::eval_golden_path(name + "_evaluation_summary.json");
    if (test::updating_goldens()) {
        test::write_golden_file(csv_path, csv);
        test::write_golden_file(json_path, json);
    }
    const std::string expected_csv = read_file(csv_path);
    CHECK(csv == expected_csv);
    if (csv != expected_csv) std::print(stderr, "ours:\n{}\ngolden:\n{}\n", csv, expected_csv);
    const std::string expected_json = read_file(json_path);
    CHECK(json == expected_json);
    if (json != expected_json) std::print(stderr, "ours:\n{}\ngolden:\n{}\n", json, expected_json);
}

}  // namespace

TEST_CASE(python_float_repr_matches_python) {
    int checked = 0;
    for (const std::vector<std::string> &tokens : golden::read_token_lines(golden::eval_golden_path("numbers.txt"))) {
        if (tokens[0] != "repr") continue;
        const double value = golden::parse_hex_double(tokens[1]);
        const std::string text = spc::python_float_repr(value);
        CHECK_EQ(text, tokens[2]);
        ++checked;
    }
    CHECK(checked > 400);
}

TEST_CASE(numpy_pairwise_sum_matches_numpy) {
    int checked = 0;
    for (const std::vector<std::string> &tokens : golden::read_token_lines(golden::eval_golden_path("numbers.txt"))) {
        if (tokens[0] != "sum") continue;
        const uint64_t seed = golden::parse_integer<uint64_t>(tokens[1]);
        const size_t count = golden::parse_integer<size_t>(tokens[2]);
        std::vector<double> values;
        for (size_t index = 0; index < count; ++index) values.push_back(number_value(seed, index));
        const double sum = spc::numpy_pairwise_sum(values);
        CHECK_EQ(std::bit_cast<uint64_t>(sum), std::bit_cast<uint64_t>(golden::parse_hex_double(tokens[3])));
        ++checked;
    }
    CHECK_EQ(checked, 34);
}

TEST_CASE(map_names_as_the_reference_reduces_them) {
    CHECK_EQ(spc::eval_map_name("/a/b/opendrive__Town01.bin"), std::string("opendrive__Town01"));
    CHECK_EQ(spc::eval_map_name("relative/x.y.bin"), std::string("x"));
    CHECK_EQ(spc::eval_map_name("plain"), std::string("plain"));
}

TEST_CASE(selfplay_small_reports_byte_identical) { check_reports("selfplay_small"); }
TEST_CASE(selfplay_offset_capped_reports_byte_identical) { check_reports("selfplay_offset_capped"); }

// The failure rows are the episodes with any infraction column above zero, in their order; the golden cases have
// collisions and off-road episodes (selfplay_small: collision_rate and offroad_rate of 0.0062 in its summary).
TEST_CASE(failure_rows_are_the_infraction_episodes) {
    const std::vector<spc::EvalReportRow> rows = trace_rows(golden::load_eval_trace_case("selfplay_small"));
    const std::vector<std::string> columns = *spc::eval_render_filter_columns("all_infractions", sim_log_key_count(1));
    const std::vector<spc::EvalReportRow> failures = spc::eval_select_render_rows(rows, columns);
    size_t expected = 0;
    for (const spc::EvalReportRow &row : rows) {
        bool failed = false;
        for (int key_idx = 0; key_idx < row.values.count; ++key_idx) {
            const std::string_view key = sim_log_key_name(key_idx);
            if ((key == "collision_rate" || key == "at_fault_collision_rate" || key == "offroad_rate"
                 || key == "red_light_violation_rate" || key == "stop_sign_violation_rate")
                && row.values.values[key_idx] > 0.0f) {
                failed = true;
            }
        }
        if (failed) {
            REQUIRE(expected < failures.size());
            CHECK_EQ(failures[expected].seed, row.seed);
            ++expected;
        }
    }
    CHECK_EQ(failures.size(), expected);
    CHECK(expected > 0);
}

TEST_CASE(render_filter_columns_as_the_reference_resolves_them) {
    const int keys = sim_log_key_count(1);
    const std::vector<std::string> all = {"collision_rate", "at_fault_collision_rate", "offroad_rate",
                                          "red_light_violation_rate", "stop_sign_violation_rate"};
    CHECK(*spc::eval_render_filter_columns("all_infractions", keys) == all);
    // stripped, empty names left out, each column once in the order of its first mention
    CHECK(*spc::eval_render_filter_columns(" collision_rate , all_infractions,,offroad_rate ", keys) == all);
    CHECK(*spc::eval_render_filter_columns("offroad_rate,collision_rate", keys)
          == (std::vector<std::string>{"offroad_rate", "collision_rate"}));
    CHECK(*spc::eval_render_filter_columns("seed,agents_per_batch,episode_timestep", keys)
          == (std::vector<std::string>{"seed", "agents_per_batch", "episode_timestep"}));
    CHECK(!spc::eval_render_filter_columns("", keys).has_value());
    CHECK(!spc::eval_render_filter_columns(" , ", keys).has_value());
    CHECK(!spc::eval_render_filter_columns("map_name", keys).has_value());  // text: pandas cannot compare it
    CHECK(!spc::eval_render_filter_columns("collision_rate,no_such_metric", keys).has_value());
    // a key that only the evaluation metrics have needs them
    CHECK(spc::eval_render_filter_columns("at_fault_collision_rate", sim_log_key_count(0)).has_value()
          == (sim_log_key_count(0) == keys));
    // selection: any column above zero
    const std::vector<spc::EvalReportRow> rows = trace_rows(golden::load_eval_trace_case("selfplay_small"));
    CHECK_EQ(spc::eval_select_render_rows(rows, std::vector<std::string>{"seed"}).size(), rows.size());
    CHECK(spc::eval_select_render_rows(rows, std::vector<std::string>{"pedestrian_collision_rate"}).empty());
    CHECK(spc::eval_select_render_rows({}, all).empty());
}

namespace {

// The cells of a CSV (no quoted fields in these tables).
std::vector<std::vector<std::string>> csv_cells(const std::string &text) {
    std::vector<std::vector<std::string>> rows;
    std::istringstream lines(text);
    for (std::string line; std::getline(lines, line);) {
        std::vector<std::string> cells;
        size_t start = 0;
        while (true) {
            const size_t comma = line.find(',', start);
            cells.push_back(line.substr(start, comma == std::string::npos ? std::string::npos : comma - start));
            if (comma == std::string::npos) break;
            start = comma + 1;
        }
        rows.push_back(cells);
    }
    return rows;
}

// Cell for cell: equal text, or numbers (with a '.' or an exponent) within 1e-16 + 1e-14 of the expected value.
void check_table(const std::string &actual, const std::string &expected_path) {
    const std::vector<std::vector<std::string>> got = csv_cells(actual);
    const std::vector<std::vector<std::string>> want = csv_cells(read_file(expected_path));
    REQUIRE(got.size() == want.size());
    int numeric = 0;
    for (size_t row = 0; row < got.size(); ++row) {
        REQUIRE(got[row].size() == want[row].size());
        for (size_t cell = 0; cell < got[row].size(); ++cell) {
            const std::string &a = got[row][cell], &b = want[row][cell];
            if (a == b) continue;
            const bool number = row > 0 && b.find_first_of(".e") != std::string::npos && !b.empty()
                                && (std::isdigit(static_cast<unsigned char>(b[0])) || b[0] == '-');
            CHECK(number);
            if (!number) {
                std::print(stderr, "  row {} cell {}: '{}' vs '{}'\n", row, cell, a, b);
                continue;
            }
            ++numeric;
            const double x = std::stod(a), y = std::stod(b);
            CHECK(std::fabs(x - y) <= 1e-16 + 1e-14 * std::fabs(y));
        }
    }
    std::print("  {}: {} numbers differ in their last digits (pandas' parser)\n", expected_path.substr(expected_path.rfind('/') + 1), numeric);
}

}  // namespace

TEST_CASE(failure_tables_and_gallery_as_the_reference_tidies_them) {
    std::vector<spc::EvalShardRow> selected, rendered;
    std::vector<spc::EvalReportRow> all_rows;
    std::vector<spc::EvalGalleryPage> pages;
    const std::vector<std::string> columns = *spc::eval_render_filter_columns("all_infractions", sim_log_key_count(1));
    int shard = 0;
    for (const char *name : {"selfplay_small", "selfplay_offset_capped"}) {
        const std::vector<spc::EvalReportRow> rows = trace_rows(golden::load_eval_trace_case(name));
        all_rows.insert(all_rows.end(), rows.begin(), rows.end());
        const std::string shard_name = std::format("shard{:02d}", shard++);
        int episode_id = 0;
        for (const spc::EvalReportRow &row : spc::eval_select_render_rows(rows, columns)) {
            selected.push_back({shard_name, row, {}});
            const std::string page = spc::eval_replay_stem(row.map_name, row.seed, episode_id++) + ".html";
            rendered.push_back({shard_name, row, "/results/obs_html/" + page});
            pages.push_back({page, spc::eval_page_metrics(row)});
        }
    }
    REQUIRE(!rendered.empty());
    const std::string golden_dir = std::string(SPC_REPO_ROOT) + "/tests/golden/eval/";
    const std::string selected_csv = spc::eval_selected_failures_csv(selected, all_rows);
    const std::string failure_csv = spc::eval_failure_episodes_csv(rendered);
    const std::string gallery = std::string(SPC_TEST_OUTPUT_DIR) + "/tidy_gallery";
    std::filesystem::create_directories(gallery);
    REQUIRE(spc::eval_write_gallery_index(gallery, pages).has_value());
    if (test::updating_goldens()) {  // our text: the numbers then equal exactly, not only to pandas' precision
        test::write_golden_file(golden_dir + "tidy_selected_failures.csv", selected_csv);
        test::write_golden_file(golden_dir + "tidy_failure_episodes.csv", failure_csv);
        test::write_golden_file(golden_dir + "tidy_gallery/index.html", read_file(gallery + "/index.html"));
    }
    check_table(selected_csv, golden_dir + "tidy_selected_failures.csv");
    check_table(failure_csv, golden_dir + "tidy_failure_episodes.csv");
    CHECK(read_file(gallery + "/index.html") == read_file(golden_dir + "tidy_gallery/index.html"));
    // nothing selected anywhere: the header alone, with the shard column
    const std::string empty = spc::eval_selected_failures_csv({}, all_rows);
    CHECK_EQ(empty, read_file(golden_dir + "tidy_selected_failures.csv").substr(0, empty.size()));
    CHECK_EQ(std::count(empty.begin(), empty.end(), '\n'), 1);
}

TEST_CASE(page_metrics_are_the_finite_numbers_of_the_row) {
    std::vector<spc::EvalReportRow> rows = trace_rows(golden::load_eval_trace_case("selfplay_small"));
    spc::EvalReportRow row = rows.front();
    row.values.values[0] = std::nanf("");
    const std::vector<std::pair<std::string, double>> metrics = spc::eval_page_metrics(row);
    CHECK_EQ(metrics.size(), static_cast<size_t>(row.values.count - 1 + 5));
    CHECK_EQ(metrics.front().first, std::string(sim_log_key_name(1)));
    CHECK_EQ(metrics[metrics.size() - 2].first, std::string("has_replay"));
    CHECK_EQ(metrics[metrics.size() - 2].second, 1.0);
    CHECK_EQ(metrics.back().first, std::string("agents_per_batch"));
    CHECK_EQ(metrics.back().second, static_cast<double>(row.agents_per_batch));
}

TEST_CASE(results_folder_with_failure_tables) {
    const std::vector<spc::EvalReportRow> rows = trace_rows(golden::load_eval_trace_case("selfplay_small"));
    const std::string folder = std::format("{}/results_{}", SPC_TEST_OUTPUT_DIR, getpid());
    REQUIRE(spc::eval_create_results_directory(folder).has_value());
    CHECK(!spc::eval_create_results_directory(folder).has_value());
    // a write into a folder that was not made for it is refused
    CHECK(!spc::eval_write_results(folder + "_missing", rows, 13, "", nullptr).has_value());
    spc::EvalFailureTables failures;
    failures.selected.push_back({"shard00", rows[1], {}});
    REQUIRE(spc::eval_write_results(folder, rows, 13, "benchmark: selfplay\n", &failures).has_value());
    CHECK(std::filesystem::is_regular_file(folder + "/details/selected_failures.csv"));
    CHECK(!std::filesystem::exists(folder + "/details/failure_episodes.csv"));  // nothing re-run
    failures.rendered.push_back({"shard00", rows[1], folder + "/obs_html/page.html"});
    REQUIRE(spc::eval_write_results(folder, rows, 13, "benchmark: selfplay\n", &failures).has_value());
    CHECK_EQ(read_file(folder + "/details/failure_episodes.csv"), spc::eval_failure_episodes_csv(failures.rendered));
    CHECK_EQ(read_file(folder + "/evaluation_summary.json"), spc::eval_summary_json(rows, 13));
    CHECK_EQ(read_file(folder + "/details/resolved_benchmark.yaml"), std::string("benchmark: selfplay\n"));
}

