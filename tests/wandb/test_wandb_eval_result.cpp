// Tests of src/wandb/eval_result: the headline number of each evaluation type read from files written here as the
// evaluations write them, every refusal of an incomplete, stale or unusable result, the run a result belongs to, and
// the readings of CSV, JSON and numbers that have to match Python's. The cases mirror the reference's tests of
// eval_wandb_report.py (eval/tests/unit_tests/test_eval_wandb_reporting.py) and eval/tests/spc/test_wandb_report.py.
#include "tests/harness/test_harness.hpp"
#include "tests/wandb/wandb_test_util.hpp"
#include "wandb/eval_result.hpp"

#include <cmath>
#include <filesystem>
#include <format>
#include <limits>
#include <vector>

namespace {

bool contains(std::string_view text, std::string_view part) { return text.find(part) != std::string_view::npos; }

// the sizes of the Python test's benchmarks
constexpr int route_count = 3;
constexpr int seed_count = 2;
constexpr int scenario_count = 5;
constexpr int scene_count = 4;
constexpr std::string_view alpasim_at_fault_row = "avg_dist_between_incidents_at_fault    6.4502 km  (0.1550 incidents/km)";
constexpr std::string_view alpasim_no_at_fault_incident_row = "avg_dist_between_incidents_at_fault n/a  (no incidents)";

void make_parent(const std::string &path) { std::filesystem::create_directories(std::filesystem::path(path).parent_path()); }

void write(const std::string &path, std::string_view text) {
    make_parent(path);
    wandb_test::write_file(path, text);
}

// results.csv as csv.writer writes it, and one route record per score in the layout of the longest6 scripts'
// aggregate folder (s<seed>/longest_weathers_<n>.json).
std::string write_longest6_results(const std::string &run_dir, const std::vector<double> &route_scores, std::string_view driving_score) {
    std::string aggregate = run_dir + "/eval/carla_longest6_v1_seeds0-1_20261105_085352_2176/aggregate";
    for (size_t index = 0; index < route_scores.size(); ++index) {
        write(std::format("{}/s{}/longest_weathers_{}.json", aggregate, index % seed_count, index),
              std::format("{{\"_checkpoint\": {{\"records\": [{{\"route_id\": \"RouteScenario_{}\", \"status\": \"Completed\", "
                          "\"scores\": {{\"score_composed\": {}}}}}]}}}}",
                          index, route_scores[index]));
    }
    write(aggregate + "/results.csv",
          std::format("\"sep=,\"\r\nAvg. driving score,{}\r\nAvg. route completion,93.3\r\n", driving_score));
    return aggregate + "/results.csv";
}

std::string write_nuplan_results(const std::string &run_dir, std::string_view closed_loop_score, int scored_scenarios) {
    std::string group = run_dir + "/eval/nuplan_val14_roadblock_20261105_085444_2173";
    write(group + "/overview.csv", std::format("CLS,NAC,DAC\n{},0.98,0.99\n", closed_loop_score));
    std::string rows = "scenario,log_name,score\n";
    for (int index = 0; index < scored_scenarios; ++index) rows += std::format("token{},log,1.0\n", index);
    write(group + "/scenarios.csv", rows);
    return group + "/overview.csv";
}

// evaluation_summary.json as json.dump writes it; the distance as Python writes the float
std::string write_selfplay_summary(const std::string &run_dir, std::string_view distance_per_infraction_meters, std::string_view episodes,
                                   std::string_view folder = "carla_k_exp_0002_1000/20261105-081916") {
    std::string path = std::format("{}/eval/{}/evaluation_summary.json", run_dir, folder);
    write(path, std::format("{{\n  \"num_scenarios\": {},\n  \"num_episodes\": {},\n  \"metrics_mean\": {{\n    "
                            "\"avg_distance_per_infraction\": {},\n    \"collision_rate\": 2.7e-05\n  }}\n}}",
                            scenario_count, episodes, distance_per_infraction_meters));
    return path;
}

// results.txt as 7_eval_alpasim.sh writes it: score line, km between incidents (all, at fault), per-metric means
std::string write_alpasim_results(const std::string &run_dir, std::string_view score_line,
                                  const std::vector<std::string_view> &at_fault_rows = {alpasim_at_fault_row}) {
    std::string path = run_dir + "/eval/alpasim_gt_time5_r2_final_model_20261102_013615_909/results.txt";
    std::string text = std::string(score_line) + "\navg_dist_between_incidents             3.2251 km  (0.3101 incidents/km)\n";
    for (std::string_view row : at_fault_rows) text += std::string(row) + "\n";
    text += "collision_any                       mean    0.0925  n 400\n";
    write(path, text);
    return path;
}

std::string score_line(std::string_view score, int scenes, int failed) {
    return std::format("official_score {}  scenes {}  failed {}", score, scenes, failed);
}

struct CompleteResult {
    std::string path;
    std::optional<int64_t> expected_episode_count;
    double headline;
};

// A complete result of each type, with the value the Python report reports for it.
CompleteResult complete_result(const std::string &run_dir, spc::WandbEvalType type) {
    switch (type) {
        case spc::WandbEvalType::longest6_v1:
        case spc::WandbEvalType::longest6_v2:
        case spc::WandbEvalType::town13_1_0:
        case spc::WandbEvalType::town13_val:
            return {write_longest6_results(run_dir, {100.0, 60.0, 80.0, 90.0, 70.0, 80.0}, "80.00001"), route_count * seed_count, 80.00001};
        case spc::WandbEvalType::nuplan_reactive:
        case spc::WandbEvalType::nuplan_nonreactive:
            return {write_nuplan_results(run_dir, "0.9028013951163436", scenario_count), scenario_count, 0.9028013951163436};
        case spc::WandbEvalType::alpasim:
            return {write_alpasim_results(run_dir, score_line("0.7832", scene_count, 0)), scene_count, 0.7832};
        case spc::WandbEvalType::selfplay:
            return {write_selfplay_summary(run_dir, "244218962.33697918", "5"), std::nullopt, 244218.96233697918};
    }
    return {};
}

std::string refusal(spc::WandbEvalType type, const std::string &path, std::optional<int64_t> expected) {
    std::expected<spc::WandbEvalResult, std::string> result = spc::wandb_read_eval_result(type, path, expected);
    if (result) return "(not refused)";
    return result.error();
}

}  // namespace

TEST_CASE(headline_keys_are_one_per_eval_type) {
    std::vector<std::string> listed;
    for (const spc::WandbEvalTypeInfo &info : spc::wandb_eval_types()) {
        listed.push_back(std::format("{} {}", info.name, info.headline_key));
        CHECK(spc::wandb_eval_type_of(info.name) == info.type);
        CHECK_EQ(spc::wandb_eval_type_info(info.type).name, info.name);
    }
    CHECK_EQ(listed, (std::vector<std::string>{
                         "alpasim final_eval/alpasim_score",
                         "longest6_v1 final_eval/longest6_v1_DS",
                         "longest6_v2 final_eval/longest6_v2_DS",
                         "nuplan_nonreactive final_eval/nuplan_nonreactive_CLS",
                         "nuplan_reactive final_eval/nuplan_reactive_CLS",
                         "selfplay final_eval/selfplay_km_per_infraction",
                         "town13_1_0 final_eval/town13_1_0_DS",
                         "town13_val final_eval/town13_val_DS",
                     }));
    CHECK_EQ(spc::wandb_alpasim_at_fault_key, "final_eval/alpasim_km_per_at_fault_incident");
    CHECK(!spc::wandb_eval_type_of("longest6_v3").has_value());
    CHECK(!spc::wandb_eval_type_of("").has_value());
}

TEST_CASE(each_eval_type_reads_its_headline_value) {
    for (const spc::WandbEvalTypeInfo &info : spc::wandb_eval_types()) {
        std::string run_dir = wandb_test::fresh_directory(std::format("headline_{}", info.name));
        CompleteResult complete = complete_result(run_dir, info.type);
        std::expected<spc::WandbEvalResult, std::string> result =
            spc::wandb_read_eval_result(info.type, complete.path, complete.expected_episode_count);
        if (!result) test::note(result.error());
        REQUIRE(result.has_value());
        REQUIRE(!result->metrics.empty());
        CHECK_EQ(result->metrics[0].key, std::string(info.headline_key));
        CHECK_EQ(result->metrics[0].value, complete.headline);
        if (info.type == spc::WandbEvalType::alpasim) {
            REQUIRE(result->metrics.size() == 2u);
            CHECK_EQ(result->metrics[1].key, std::string(spc::wandb_alpasim_at_fault_key));
            CHECK_EQ(result->metrics[1].value, 6.4502);
        } else {
            CHECK_EQ(result->metrics.size(), 1u);
        }
        CHECK(result->notes.empty());
    }
    // self-play: the distance in meters per infraction, as km
    CHECK_EQ(244218962.33697918 / 1000.0, 244218.96233697918);
}

TEST_CASE(alpasim_without_at_fault_incident_reports_only_the_score) {
    // no at-fault incident means no finite distance between them: the score is reported, the distance is not
    std::string run_dir = wandb_test::fresh_directory("alpasim_no_incident");
    std::string path = write_alpasim_results(run_dir, score_line("1.0000", scene_count, 0), {alpasim_no_at_fault_incident_row});
    std::expected<spc::WandbEvalResult, std::string> result = spc::wandb_read_eval_result(spc::WandbEvalType::alpasim, path, scene_count);
    REQUIRE(result.has_value());
    REQUIRE(result->metrics.size() == 1u);
    CHECK_EQ(result->metrics[0].key, "final_eval/alpasim_score");
    CHECK_EQ(result->metrics[0].value, 1.0);
    CHECK_EQ(result->notes, (std::vector<std::string>{path + ": no at-fault incident, final_eval/alpasim_km_per_at_fault_incident is not reported"}));
}

TEST_CASE(incomplete_evals_are_refused) {
    std::string run_dir = wandb_test::fresh_directory("incomplete");
    struct Case {
        spc::WandbEvalType type;
        std::string path;
        std::optional<int64_t> expected;
        std::string message_part;
    };
    std::vector<Case> cases;
    std::string longest6 = write_longest6_results(run_dir + "/l", {100.0, 60.0, 80.0, 90.0, 70.0}, "80.0");
    cases.push_back({spc::WandbEvalType::longest6_v1, longest6, route_count * seed_count,
                     "incomplete longest6 eval: 5 of 6 route runs have a record next to " + longest6});
    std::string nuplan = write_nuplan_results(run_dir + "/n", "0.9028", scenario_count - 1);
    cases.push_back({spc::WandbEvalType::nuplan_reactive, nuplan, scenario_count,
                     "incomplete nuPlan eval: 4 of 5 scenarios scored in " +
                         (std::filesystem::path(nuplan).parent_path() / "scenarios.csv").string()});
    std::string selfplay = write_selfplay_summary(run_dir + "/s", "244218962.3", "4");
    cases.push_back({spc::WandbEvalType::selfplay, selfplay, std::nullopt, "incomplete self-play eval: 4 of 5 scenarios finished in " + selfplay});
    std::string failed_scene = write_alpasim_results(run_dir + "/a1", score_line("0.7832", scene_count, 1));
    cases.push_back({spc::WandbEvalType::alpasim, failed_scene, scene_count, "incomplete AlpaSim eval: 4 of 4 scenes scored, 1 failed in " + failed_scene});
    std::string subset = write_alpasim_results(run_dir + "/a2", "official_score 0.7832  scenes 2  failed 0");
    cases.push_back({spc::WandbEvalType::alpasim, subset, scene_count, "2 of 4 scenes"});
    std::string no_score = write_alpasim_results(run_dir + "/a3", "official_score n/a  (incomplete: 398 scenes finished, 2 failed)");
    cases.push_back({spc::WandbEvalType::alpasim, no_score, scene_count,
                     no_score + " holds no official score: 'official_score n/a  (incomplete: 398 scenes finished, 2 failed)'"});
    std::string no_row = write_alpasim_results(run_dir + "/a4", score_line("0.7832", scene_count, 0), {});
    cases.push_back({spc::WandbEvalType::alpasim, no_row, scene_count, "exactly one 'avg_dist_between_incidents_at_fault' row"});
    std::string two_rows = write_alpasim_results(run_dir + "/a5", score_line("0.7832", scene_count, 0), {alpasim_at_fault_row, alpasim_at_fault_row});
    cases.push_back({spc::WandbEvalType::alpasim, two_rows, scene_count, "exactly one 'avg_dist_between_incidents_at_fault' row"});
    std::string zero_km = write_alpasim_results(run_dir + "/a6", score_line("0.7832", scene_count, 0),
                                                {"avg_dist_between_incidents_at_fault    0.0000 km  (inf incidents/km)"});
    cases.push_back({spc::WandbEvalType::alpasim, zero_km, scene_count, "holds an unusable 'avg_dist_between_incidents_at_fault' value: 0.0000"});
    for (const Case &item : cases) {
        std::string message = refusal(item.type, item.path, item.expected);
        if (!contains(message, item.message_part)) test::note(std::format("expected '{}' in '{}'", item.message_part, message));
        CHECK(contains(message, item.message_part));
    }
}

TEST_CASE(stale_longest6_results_csv_is_refused) {
    // results.csv left over from before a completion no longer matches the route records next to it
    std::string run_dir = wandb_test::fresh_directory("stale_longest6");
    std::string path = write_longest6_results(run_dir, {100.0, 60.0, 80.0, 90.0, 70.0, 80.0}, "85.6");
    CHECK_EQ(refusal(spc::WandbEvalType::longest6_v1, path, route_count * seed_count),
             path + " is stale: its driving score 85.6 is not the mean 80.0 of the route records next to it");
    // within 0.01 of the mean it is not stale
    write(path, "\"sep=,\"\r\nAvg. driving score,80.0099\r\n");
    CHECK(spc::wandb_read_longest6_driving_score(path, 6).value_or(-1.0) == 80.0099);
}

TEST_CASE(longest6_results_csv_needs_exactly_one_driving_score) {
    std::string run_dir = wandb_test::fresh_directory("longest6_rows");
    std::string path = write_longest6_results(run_dir, {80.0, 80.0, 80.0, 80.0, 80.0, 80.0}, "80.0");
    write(path, "Avg. driving score,80.0\nAvg. driving score,80.0\n");
    CHECK_EQ(refusal(spc::WandbEvalType::longest6_v2, path, 6), path + " must hold exactly one 'Avg. driving score' row");
    write(path, "Avg. driving score\nAvg. route completion,93.3\n");  // a row without its value does not count
    CHECK(contains(refusal(spc::WandbEvalType::longest6_v2, path, 6), "must hold exactly one 'Avg. driving score' row"));
    write(path, "Avg. driving score,eighty\n");
    CHECK_EQ(refusal(spc::WandbEvalType::longest6_v2, path, 6), path + ": the 'Avg. driving score' is not a number: 'eighty'");
    // a quoted value with a comma is one field, as in Python's csv
    write(path, "\"Avg. driving score\",\" 80.0 \",\"x,y\"\n");
    CHECK(spc::wandb_read_longest6_driving_score(path, 6).value_or(-1.0) == 80.0);
}

TEST_CASE(a_json_file_that_is_no_route_record_is_refused) {
    std::string run_dir = wandb_test::fresh_directory("longest6_not_a_record");
    std::string path = write_longest6_results(run_dir, {80.0, 80.0, 80.0, 80.0, 80.0, 80.0}, "80.0");
    std::string folder = std::filesystem::path(path).parent_path().string();
    write(folder + "/s0/statistics.json", "{\"values\": [1, 2]}");
    CHECK_EQ(refusal(spc::WandbEvalType::longest6_v1, path, 6), folder + "/s0/statistics.json is not a route record: it has no _checkpoint.records list");
    write(folder + "/s0/statistics.json", "{\"_checkpoint\": {\"records\": [{\"scores\": {}}]}}");
    CHECK(contains(refusal(spc::WandbEvalType::longest6_v1, path, 6), "a route record has no number scores.score_composed"));
    write(folder + "/s0/statistics.json", "{not json");
    CHECK(contains(refusal(spc::WandbEvalType::longest6_v1, path, 6), "statistics.json is not JSON"));
    // a hidden file or folder is not looked at, as Python's glob does not
    std::filesystem::remove(folder + "/s0/statistics.json");
    write(folder + "/.hidden.json", "{not json");
    write(folder + "/.cache/x.json", "{not json");
    CHECK(spc::wandb_read_longest6_driving_score(path, 6).has_value());
}

TEST_CASE(tidied_longest6_run_reads_its_flat_route_records) {
    // a tidied run keeps results.csv on top and its records as routes/*.result.json; other json is no record
    std::string run = wandb_test::fresh_directory("tidied_longest6") + "/carla_longest6_v2_seeds0-1_20261109_120000_7";
    write(run + "/details/not_a_record.json", "{}");
    const double scores[] = {100.0, 60.0, 80.0};
    for (int index = 0; index < 3; ++index) {
        write(std::format("{}/routes/route_{:02}_s0.result.json", run, index),
              std::format("{{\"_checkpoint\": {{\"records\": [{{\"route_id\": \"RouteScenario_{}\", \"status\": \"Completed\", "
                          "\"scores\": {{\"score_composed\": {}}}}}]}}}}",
                          index, scores[index]));
    }
    write(run + "/results.csv", "\"sep=,\"\r\nAvg. driving score,80.0\r\n");
    CHECK_EQ(spc::wandb_longest6_route_record_paths(run + "/results.csv"),
             (std::vector<std::string>{run + "/routes/route_00_s0.result.json", run + "/routes/route_01_s0.result.json",
                                       run + "/routes/route_02_s0.result.json"}));
    CHECK(spc::wandb_read_longest6_driving_score(run + "/results.csv", 3).value_or(-1.0) == 80.0);
    std::expected<double, std::string> incomplete = spc::wandb_read_longest6_driving_score(run + "/results.csv", 4);
    REQUIRE(!incomplete.has_value());
    CHECK(contains(incomplete.error(), "incomplete"));
}

TEST_CASE(nuplan_overview_needs_one_row_with_a_cls_column) {
    std::string run_dir = wandb_test::fresh_directory("nuplan_rows");
    std::string path = write_nuplan_results(run_dir, "0.9", scenario_count);
    write(path, "CLS,NAC\n0.9,0.98\n0.8,0.97\n");
    CHECK_EQ(refusal(spc::WandbEvalType::nuplan_reactive, path, scenario_count), path + " must hold exactly one row with a CLS column");
    write(path, "NAC,DAC\n0.98,0.99\n");
    CHECK_EQ(refusal(spc::WandbEvalType::nuplan_reactive, path, scenario_count), path + " must hold exactly one row with a CLS column");
    write(path, "");
    CHECK(contains(refusal(spc::WandbEvalType::nuplan_reactive, path, scenario_count), "must hold exactly one row"));
    // empty lines are no rows, here and in scenarios.csv (csv.DictReader skips them)
    write(path, "CLS,NAC\n\n0.75,0.98\n\n");
    write(std::filesystem::path(path).parent_path().string() + "/scenarios.csv", "scenario,log_name,score\n\na,l,1\nb,l,1\n\nc,l,1\nd,l,1\ne,l,1\n");
    CHECK(spc::wandb_read_nuplan_closed_loop_score(path, scenario_count).value_or(-1.0) == 0.75);
    // the value is read after the scenarios are counted, as in Python
    write(path, "CLS,NAC\nn/a,0.98\n");
    CHECK_EQ(refusal(spc::WandbEvalType::nuplan_reactive, path, scenario_count), path + ": the CLS value is not a number: 'n/a'");
    CHECK(contains(refusal(spc::WandbEvalType::nuplan_reactive, path, scenario_count + 1), "incomplete nuPlan eval: 5 of 6"));
    // a row shorter than the header has no value
    write(path, "NAC,CLS\n0.98\n");
    CHECK_EQ(refusal(spc::WandbEvalType::nuplan_reactive, path, scenario_count), path + ": the CLS value is not a number: '(none)'");
    // without scenarios.csv
    std::filesystem::remove(std::filesystem::path(path).parent_path() / "scenarios.csv");
    write(path, "CLS\n0.9\n");
    CHECK(contains(refusal(spc::WandbEvalType::nuplan_nonreactive, path, scenario_count), "scenarios.csv cannot be read"));
}

TEST_CASE(selfplay_summary_reads_as_python_reads_it) {
    std::string run_dir = wandb_test::fresh_directory("selfplay_summary");
    // json.dump writes NaN and Infinity for numbers that are not finite: a summary with them is JSON for Python
    std::string path = write_selfplay_summary(run_dir, "Infinity", "5");
    CHECK_EQ(refusal(spc::WandbEvalType::selfplay, path, std::nullopt), path + " holds a non-finite selfplay headline value: inf");
    write_selfplay_summary(run_dir, "NaN", "5");
    CHECK_EQ(refusal(spc::WandbEvalType::selfplay, path, std::nullopt), path + " holds a non-finite selfplay headline value: nan");
    // NaN in another metric does not matter
    write(path, "{\"num_scenarios\": 5, \"num_episodes\": 5, \"metrics_mean\": {\"avg_distance_per_infraction\": 2000.0, \"x\": NaN, "
                "\"y\": -Infinity}}");
    CHECK(spc::wandb_read_selfplay_km_per_infraction(path).value_or(-1.0) == 2.0);
    // 5 and 5.0 are the same count for Python
    write(path, "{\"num_scenarios\": 5, \"num_episodes\": 5.0, \"metrics_mean\": {\"avg_distance_per_infraction\": 3000}}");
    CHECK(spc::wandb_read_selfplay_km_per_infraction(path).value_or(-1.0) == 3.0);
    write(path, "{\"num_scenarios\": 5, \"num_episodes\": 4.0, \"metrics_mean\": {\"avg_distance_per_infraction\": 3000}}");
    CHECK_EQ(refusal(spc::WandbEvalType::selfplay, path, std::nullopt), "incomplete self-play eval: 4.0 of 5 scenarios finished in " + path);
    write(path, "{\"num_scenarios\": 5, \"metrics_mean\": {\"avg_distance_per_infraction\": 3000}}");
    CHECK_EQ(refusal(spc::WandbEvalType::selfplay, path, std::nullopt), path + " has no num_episodes");
    write(path, "{\"num_scenarios\": 5, \"num_episodes\": 5, \"metrics_mean\": {}}");
    CHECK_EQ(refusal(spc::WandbEvalType::selfplay, path, std::nullopt), path + " has no number metrics_mean.avg_distance_per_infraction");
    write(path, "[1, 2]");
    CHECK(contains(refusal(spc::WandbEvalType::selfplay, path, std::nullopt), "has no num_episodes"));
    write(path, "{\"num_scenarios\": 5,");
    CHECK(contains(refusal(spc::WandbEvalType::selfplay, path, std::nullopt), path + " is not JSON"));
    // the expected count is the summary's own; a given one is not used
    std::string complete = write_selfplay_summary(run_dir, "1000.0", "5", "other/1");
    CHECK(spc::wandb_read_eval_result(spc::WandbEvalType::selfplay, complete, 99).has_value());
}

TEST_CASE(missing_episode_count_and_missing_result_file_are_refused) {
    std::string run_dir = wandb_test::fresh_directory("missing_count");
    CompleteResult nuplan = complete_result(run_dir, spc::WandbEvalType::nuplan_reactive);
    CHECK_EQ(refusal(spc::WandbEvalType::nuplan_reactive, nuplan.path, std::nullopt),
             "nuplan_reactive needs the benchmark's episode count to tell a complete eval from a subset");
    CHECK_EQ(refusal(spc::WandbEvalType::alpasim, run_dir + "/results.txt", scene_count), "missing result file " + run_dir + "/results.txt");
    // a folder is no result file
    CHECK_EQ(refusal(spc::WandbEvalType::selfplay, run_dir, std::nullopt), "missing result file " + run_dir);
}

TEST_CASE(alpasim_rows_are_matched_as_the_python_patterns_match_them) {
    std::string run_dir = wandb_test::fresh_directory("alpasim_rows");
    // the first line only, stripped; scores in Python's float() forms
    std::string path = write_alpasim_results(run_dir, "  official_score 7.832e-1  scenes 4  failed 0  ");
    CHECK(spc::wandb_read_alpasim_score(path, scene_count).value_or(-1.0) == 0.7832);
    write(path, "header\nofficial_score 0.7832  scenes 4  failed 0\n");
    CHECK(contains(spc::wandb_read_alpasim_score(path, scene_count).error(), "holds no official score: 'header'"));
    // one space after "scenes" and "failed", at least one blank between the parts
    write(path, "official_score 0.7832 scenes  4  failed 0\n");
    CHECK(!spc::wandb_read_alpasim_score(path, scene_count).has_value());
    write(path, "official_score 0.7832\tscenes 4\tfailed 0\r\n");
    CHECK(spc::wandb_read_alpasim_score(path, scene_count).value_or(-1.0) == 0.7832);
    write(path, "official_score 0.7832  scenes 4  failed 0 extra\n");
    CHECK(!spc::wandb_read_alpasim_score(path, scene_count).has_value());
    write(path, "official_score high  scenes 4  failed 0\n");
    CHECK_EQ(spc::wandb_read_alpasim_score(path, scene_count).error(), path + " holds an official score that is not a number: 'high'");
    // the at-fault row: "<km> km" or "n/a", then a blank and anything
    write(path, "x\n  avg_dist_between_incidents_at_fault 12.5 km (0.08 incidents/km)  \n");
    CHECK(spc::wandb_read_alpasim_at_fault_km(path).value().value_or(-1.0) == 12.5);
    write(path, "avg_dist_between_incidents_at_fault 12.5 km\n");  // nothing after "km": no match
    CHECK(contains(spc::wandb_read_alpasim_at_fault_km(path).error(), "exactly one"));
    write(path, "avg_dist_between_incidents_at_fault 12.5  km (x)\n");
    CHECK(contains(spc::wandb_read_alpasim_at_fault_km(path).error(), "exactly one"));
    write(path, "avg_dist_between_incidents_at_fault12.5 km (x)\n");
    CHECK(contains(spc::wandb_read_alpasim_at_fault_km(path).error(), "exactly one"));
    write(path, "avg_dist_between_incidents_at_fault inf km (x)\n");
    CHECK(contains(spc::wandb_read_alpasim_at_fault_km(path).error(), "unusable 'avg_dist_between_incidents_at_fault' value: inf"));
    write(path, "avg_dist_between_incidents_at_fault n/a km (x)\n");
    CHECK(contains(spc::wandb_read_alpasim_at_fault_km(path).error(), "unusable 'avg_dist_between_incidents_at_fault' value: n/a"));
    write(path, "avg_dist_between_incidents_at_fault   n/a (none)\r");
    CHECK(spc::wandb_read_alpasim_at_fault_km(path).has_value() && !spc::wandb_read_alpasim_at_fault_km(path)->has_value());
}

// ---- the run a result belongs to

TEST_CASE(the_run_comes_from_the_config) {
    std::string text = "run_name: cpp_k_scaled_0085_1000\nwandb: false\nwandb_project: opengigaflow\n";
    std::expected<spc::WandbEvalRun, std::string> run = spc::wandb_eval_run_of_config(text, "c.yaml", std::nullopt);
    REQUIRE(run.has_value());
    CHECK_EQ(run->run_name, "cpp_k_scaled_0085_1000");
    CHECK_EQ(run->project, "opengigaflow");
    // WANDB_PROJECT names the project of a run that was uploaded later; an empty setting is no setting
    CHECK_EQ(spc::wandb_eval_run_of_config(text, "c.yaml", "self_play_cpp").value().project, "self_play_cpp");
    CHECK_EQ(spc::wandb_eval_run_of_config(text, "c.yaml", "  self_play_cpp \t").value().project, "self_play_cpp");
    CHECK_EQ(spc::wandb_eval_run_of_config(text, "c.yaml", "  ").value().project, "opengigaflow");
    CHECK_EQ(spc::wandb_eval_run_of_config(text, "c.yaml", "").value().project, "opengigaflow");
    // the config must still be a run's config
    std::expected<spc::WandbEvalRun, std::string> no_name = spc::wandb_eval_run_of_config("wandb_project: opengigaflow\n", "c.yaml", "self_play_cpp");
    REQUIRE(!no_name.has_value());
    CHECK_EQ(no_name.error(), "run config c.yaml is missing a usable run_name; cannot attach eval results to the training run");
    CHECK(contains(spc::wandb_eval_run_of_config("run_name: a\n", "c.yaml", "self_play_cpp").error(), "missing a usable wandb_project"));
}

TEST_CASE(a_run_name_must_be_usable_text) {
    for (std::string_view value : {"", "'   '", "~", "null", "1000", "1.5", "true", "[a, b]", "{a: 1}", "|", "&anchor x"}) {
        std::string text = std::format("run_name: {}\nwandb_project: p\n", value);
        std::expected<spc::WandbEvalRun, std::string> run = spc::wandb_eval_run_of_config(text, "c.yaml", std::nullopt);
        if (run) test::note(std::format("run_name: {} was taken", value));
        CHECK(!run.has_value() && contains(run.error(), "missing a usable run_name"));
    }
    // quoted, with a comment, the last of two entries (PyYAML keeps the last), CRLF line ends
    CHECK_EQ(spc::wandb_eval_run_of_config("run_name: '1000'\nwandb_project: p\n", "c", std::nullopt).value().run_name, "1000");
    CHECK_EQ(spc::wandb_eval_run_of_config("run_name: \"a # b\"  # the run\nwandb_project: p\n", "c", std::nullopt).value().run_name, "a # b");
    CHECK_EQ(spc::wandb_eval_run_of_config("run_name: first\nrun_name: second\nwandb_project: p\n", "c", std::nullopt).value().run_name, "second");
    CHECK_EQ(spc::wandb_eval_run_of_config("run_name: a\r\nwandb_project: p\r\n", "c", std::nullopt).value().project, "p");
}

TEST_CASE(a_config_of_the_reference_trainer_reads_too) {
    // yaml.dump of the reference's settings: sorted keys, nested sections, lists (at the key's own indentation),
    // empty collections
    std::string text =
        "benchmarks:\n- selfplay\n- nuplan\nenv:\n  map_dirs:\n  - /data/a\n  - /data/b\n  reward:\n    collision: -1.0\n"
        "    nested:\n      deep: 1\nload_model_path: null\nrun_name: k_scaled_0085_1000\ntags: []\ntrain:\n"
        "  learning_rate: 0.0005\n  milestones:\n  - 100\nwandb: true\nwandb_group: emerge_\nwandb_project: nightly-multi-long\n";
    std::expected<spc::WandbEvalRun, std::string> run = spc::wandb_eval_run_of_config(text, "c.yaml", std::nullopt);
    if (!run) test::note(run.error());
    REQUIRE(run.has_value());
    CHECK_EQ(run->run_name, "k_scaled_0085_1000");
    CHECK_EQ(run->project, "nightly-multi-long");
    // a file whose top level is no mapping
    for (std::string_view other : {"- a\n- b\n", "just text\n", "", "# only a comment\n"}) {
        std::expected<spc::WandbEvalRun, std::string> refused = spc::wandb_eval_run_of_config(other, "c.yaml", std::nullopt);
        CHECK(!refused.has_value() && refused.error().starts_with("run config c.yaml must be a mapping"));
    }
}

TEST_CASE(the_run_config_is_read_from_the_run_folder) {
    std::string run_dir = wandb_test::fresh_directory("run_config");
    std::expected<spc::WandbEvalRun, std::string> missing = spc::wandb_read_eval_run(run_dir, std::nullopt);
    REQUIRE(!missing.has_value());
    CHECK_EQ(missing.error(), "missing run config " + run_dir + "/config.yaml");
    wandb_test::write_file(run_dir + "/config.yaml", "run_name: run_a\nwandb_project: opengigaflow\n");
    CHECK_EQ(spc::wandb_read_eval_run(run_dir, "proj").value().project, "proj");
    CHECK_EQ(spc::wandb_read_eval_run(run_dir + "/", std::nullopt).value().run_name, "run_a");
}

TEST_CASE(the_source_is_the_result_relative_to_the_run_folder) {
    CHECK_EQ(spc::wandb_eval_result_source("/p/runs/r/eval/x/overview.csv", "/p/runs/r"), "eval/x/overview.csv");
    CHECK_EQ(spc::wandb_eval_result_source("/p/runs/r/eval/./x/../y/overview.csv", "/p/runs/r/"), "eval/y/overview.csv");
    CHECK_EQ(spc::wandb_eval_result_source("/p/other/results.txt", "/p/runs/r"), "../../other/results.txt");
    CHECK_EQ(spc::wandb_eval_result_source("/p/runs/r", "/p/runs/r"), ".");
    // relative paths are taken against the working directory, both alike
    CHECK_EQ(spc::wandb_eval_result_source("runs/r/eval/a.json", "runs/r"), "eval/a.json");
    CHECK_EQ(spc::wandb_eval_result_source(std::filesystem::current_path().string() + "/runs/r/eval/a.json", "runs/r"), "eval/a.json");
}

// ---- Python's readings of text

TEST_CASE(python_dumps_equality_ignores_member_order_only) {
    auto parse = [](std::string_view text) { return spc::json_parse(text).value(); };
    CHECK(spc::wandb_python_dumps_equal(parse("{\"a\":1,\"b\":[1,{\"c\":\"x\",\"d\":null}]}"), parse("{\"b\":[1,{\"d\":null,\"c\":\"x\"}],\"a\":1}")));
    CHECK(!spc::wandb_python_dumps_equal(parse("{\"a\":1}"), parse("{\"a\":1.0}")));
    CHECK(!spc::wandb_python_dumps_equal(parse("[1,2]"), parse("[2,1]")));
    CHECK(!spc::wandb_python_dumps_equal(parse("{\"a\":1}"), parse("{\"a\":1,\"b\":2}")));
    CHECK(!spc::wandb_python_dumps_equal(parse("-0.0"), parse("0.0")));
    CHECK(spc::wandb_python_dumps_equal(parse("\"x\""), parse("\"x\"")));
    CHECK_EQ(spc::wandb_number_text(80.00001), "80.00001");
    CHECK_EQ(spc::wandb_number_text(1.0), "1.0");
    CHECK_EQ(spc::wandb_number_text(-std::numeric_limits<double>::infinity()), "-inf");
}
