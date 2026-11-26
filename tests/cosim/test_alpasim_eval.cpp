// The AlpaSim evaluation's records and results (src/cosim/alpasim_eval.hpp) against the goldens of a synthetic
// evaluation (tests/golden/alpasim/results_*; the committed ones are the reference's code's, recorded by
// tools/export_alpasim_goldens.py until 2026-11-25, git history): results.txt byte for byte as the reference job's
// snippet writes it, the official score as _official_score rounds it, floats spelled as PyYAML spells them;
// evaluation.yaml's layout and failed_rollouts.json read back; the scene selection of the job.
// Inputs, never written: results_input.json (the records), results_summary.json (AlpaSim's aggregate),
// scene_manifest.jsonl, selection_list.txt; fixed reference: results_scalars.txt's yaml_float lines (PyYAML).
// Golden update mode (SPC_UPDATE_GOLDENS=1, tools/regenerate_goldens.sh): results_scalars.txt's official_score line,
// results_expected.txt and selection_expected.txt are written from this code first.
#include "cosim/alpasim_eval.hpp"
#include "io/file_util.hpp"
#include "io/json.hpp"
#include "tests/env/golden_text.hpp"
#include "tests/harness/test_harness.hpp"

#include <bit>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#ifndef SPC_TEST_OUTPUT_DIR
#error "SPC_TEST_OUTPUT_DIR must name a scratch folder for this test"
#endif

namespace {

const std::string kGolden = std::string(SPC_REPO_ROOT) + "/tests/golden/alpasim";
const std::string kOutput = SPC_TEST_OUTPUT_DIR;

std::string text_of(const std::string &path) {
    auto text = spc::read_file(path);
    REQUIRE(text.has_value());
    return *text;
}

std::vector<std::vector<std::string>> scalar_lines() {
    std::vector<std::vector<std::string>> lines;
    std::stringstream stream(text_of(kGolden + "/results_scalars.txt"));
    for (std::string line; std::getline(stream, line);) {
        std::stringstream tokens(line);
        std::vector<std::string> row;
        for (std::string token; tokens >> token;) row.push_back(token);
        if (!row.empty()) lines.push_back(std::move(row));
    }
    return lines;
}

spc::AlpasimEvaluation golden_evaluation() {
    auto input = spc::json_parse(text_of(kGolden + "/results_input.json"));
    REQUIRE(input.has_value());
    spc::AlpasimEvaluation evaluation;
    for (const spc::JsonValue &scene : spc::json_find(*input, "scenes")->array_items) {
        spc::AlpasimSceneSummary summary;
        summary.scene_id = spc::json_find(scene, "scene_id")->string_value;
        summary.session_uuid = spc::json_find(scene, "session_uuid")->string_value;
        summary.num_steps = spc::json_find(scene, "num_steps")->integer_value;
        summary.num_executed_poses = spc::json_find(scene, "num_executed_poses")->integer_value;
        for (const spc::JsonValue &metric : spc::json_find(scene, "metrics")->array_items) {
            summary.metrics.emplace_back(metric.array_items[0].string_value,
                                         std::strtod(metric.array_items[1].string_value.c_str(), nullptr));
        }
        evaluation.scenes.push_back(std::move(summary));
    }
    for (const spc::JsonValue &failed : spc::json_find(*input, "failed_scenes")->array_items) {
        evaluation.failed_scenes.push_back({spc::json_find(failed, "scene_id")->string_value,
                                            spc::json_find(failed, "session_uuid")->string_value,
                                            spc::json_find(failed, "error")->string_value});
    }
    return evaluation;
}

}  // namespace

TEST_CASE(floats_are_spelled_as_pyyaml_spells_them) {
    int checked = 0;
    for (const auto &line : scalar_lines()) {
        if (line[0] != "yaml_float") continue;
        ++checked;
        CHECK_EQ(spc::alpasim_yaml_float(std::strtod(line[1].c_str(), nullptr)), line[2]);
    }
    CHECK(checked > 15);
}

TEST_CASE(the_official_score_and_results_txt_are_the_references) {
    spc::AlpasimEvaluation evaluation = golden_evaluation();
    const std::string summary_path = kGolden + "/results_summary.json";
    auto official = spc::alpasim_official_score(summary_path, static_cast<int64_t>(evaluation.failed_scenes.size()));
    if (!official) test::note(official.error());
    REQUIRE(official.has_value());
    if (test::updating_goldens()) {  // the official_score line anew; the yaml_float lines are PyYAML's and stay
        std::string scalars;
        std::stringstream lines(text_of(kGolden + "/results_scalars.txt"));
        for (std::string line; std::getline(lines, line);) {
            scalars += line.starts_with("official_score ")
                           ? std::format("official_score {} {} {}", golden::python_float_hex(official->score),
                                         official->num_scored, official->num_failed)
                           : line;
            scalars += "\n";
        }
        test::write_golden_file(kGolden + "/results_scalars.txt", scalars);
    }
    for (const auto &line : scalar_lines()) {
        if (line[0] != "official_score") continue;
        CHECK_EQ(std::bit_cast<uint64_t>(official->score), std::bit_cast<uint64_t>(std::strtod(line[1].c_str(), nullptr)));
        CHECK_EQ(official->num_scored, std::atoll(line[2].c_str()));
        CHECK_EQ(official->num_failed, std::atoll(line[3].c_str()));
    }
    evaluation.official_score = *official;
    evaluation.complete = true;
    auto text = spc::alpasim_results_text(evaluation, summary_path);
    REQUIRE(text.has_value());
    if (test::updating_goldens()) test::write_golden_file(kGolden + "/results_expected.txt", *text);
    CHECK_EQ(*text, text_of(kGolden + "/results_expected.txt"));
    // without an aggregate (AlpaSim's scoring did not run): no distance lines; incomplete: no score
    evaluation.official_score.reset();
    text = spc::alpasim_results_text(evaluation, kGolden + "/no_such_results_summary.json");
    REQUIRE(text.has_value());
    CHECK(text->starts_with("official_score n/a  (incomplete: 4 scenes finished, 1 failed)\n"));
    CHECK(text->find("avg_dist") == std::string::npos);
    CHECK(!spc::alpasim_official_score(kGolden + "/scene_manifest.jsonl", 0).has_value());
}

TEST_CASE(evaluation_yaml_and_failed_rollouts_hold_every_record) {
    spc::AlpasimEvaluation evaluation = golden_evaluation();
    evaluation.official_score = spc::AlpasimOfficialScore{.score = 0.5535, .num_scored = 5, .num_failed = 1};
    const std::string yaml = spc::alpasim_evaluation_yaml(evaluation);
    CHECK(yaml.starts_with("model_kind: teacher\nimage_architecture: resnet34\nweights_path: null\nseed: 0\n"));
    CHECK(yaml.find("complete: false\nscenes:\n- scene_id: clipgt-00000000-aaaa-bbbb-cccc-dddddddddddd\n  session_uuid: "
                    "\"00000000000000000000000000000000\"\n  num_steps: 140\n  num_executed_poses: 160\n  metrics:\n") !=
          std::string::npos);
    CHECK(yaml.find("failed_scenes:\n- scene_id: clipgt-ffffffff-aaaa-bbbb-cccc-dddddddddddd\n  session_uuid: "
                    "ffffffffffffffffffffffffffffffff\n  error: \"Traceback: 'renderer' said \\\"no\\\": timeout\\nsecond "
                    "line\"\n") != std::string::npos);
    CHECK(yaml.ends_with("official_score:\n  score: 0.5535\n  num_scored: 5\n  num_failed: 1\n"));
    spc::AlpasimEvaluation empty;
    CHECK(spc::alpasim_evaluation_yaml(empty).find("scenes: []\nfailed_scenes: []\n") != std::string::npos);

    std::filesystem::create_directories(kOutput);
    const std::string path = kOutput + "/evaluation.yaml";
    REQUIRE(spc::alpasim_write_evaluation(path, evaluation).has_value());
    CHECK_EQ(text_of(path), yaml);
    const std::string failed_path = kOutput + "/failed_rollouts.json";
    REQUIRE(spc::alpasim_write_failed_rollouts(failed_path, evaluation.failed_scenes).has_value());
    auto rows = spc::json_parse(text_of(failed_path));
    REQUIRE(rows.has_value());
    REQUIRE(rows->array_items.size() == 1);
    const spc::JsonValue &row = rows->array_items[0];
    CHECK(spc::json_find(row, "run_name")->kind == spc::JsonKind::null);
    CHECK_EQ(spc::json_find(row, "clipgt_id")->string_value, evaluation.failed_scenes[0].scene_id);
    CHECK_EQ(spc::json_find(row, "rollout_id")->string_value, evaluation.failed_scenes[0].session_uuid);
    CHECK_EQ(spc::json_find(row, "error")->string_value, evaluation.failed_scenes[0].error);
    REQUIRE(spc::alpasim_write_failed_rollouts(failed_path, {}).has_value());
    CHECK_EQ(text_of(failed_path), std::string("[]"));
}

// The selection's lines of one case: its notes (the golden folder written as ${GOLDEN}), then its scenes.
static std::vector<std::string> selection_lines(int n_scenes, bool with_list) {
    auto selection = spc::alpasim_select_scenes(kGolden + "/scene_manifest.jsonl",
                                                with_list ? kGolden + "/selection_list.txt" : std::string(), n_scenes);
    REQUIRE(selection.has_value());
    std::vector<std::string> lines;
    for (std::string note : selection->notes) {
        if (const size_t at = note.find(kGolden); at != std::string::npos) note.replace(at, kGolden.size(), "${GOLDEN}");
        lines.push_back("note " + note);
    }
    for (const std::string &scene : selection->scene_ids) lines.push_back("scene " + scene);
    return lines;
}

// Golden update mode: selection_expected.txt anew, each case line (the input: n_scenes, with or without the list)
// followed by what the selection gives for it.
TEST_CASE(scenes_are_selected_as_the_reference_job_selects_them) {
    if (test::updating_goldens()) {
        std::stringstream inputs(text_of(kGolden + "/selection_expected.txt"));
        std::string text;
        for (std::string line; std::getline(inputs, line);) {
            if (!line.starts_with("case ")) continue;
            std::stringstream tokens(line);
            std::string word, n, list_word, list;
            tokens >> word >> word >> n >> list_word >> list;
            text += line + "\n";
            for (const std::string &selected : selection_lines(std::atoi(n.c_str()), list == "yes")) text += selected + "\n";
        }
        test::write_golden_file(kGolden + "/selection_expected.txt", text);
    }
    std::stringstream expected(text_of(kGolden + "/selection_expected.txt"));
    std::vector<std::vector<std::string>> cases;  // per case: its notes, then its scenes
    std::vector<std::pair<int, bool>> settings;
    for (std::string line; std::getline(expected, line);) {
        if (line.starts_with("case ")) {
            std::stringstream tokens(line);
            std::string word, n, list_word, list;
            tokens >> word >> word >> n >> list_word >> list;
            settings.emplace_back(std::atoi(n.c_str()), list == "yes");
            cases.emplace_back();
        } else {
            REQUIRE(!cases.empty());
            cases.back().push_back(line);
        }
    }
    REQUIRE(cases.size() == 3);
    for (size_t k = 0; k < cases.size(); ++k) {
        const auto [n_scenes, with_list] = settings[k];
        CHECK(selection_lines(n_scenes, with_list) == cases[k]);
    }
    auto refused = spc::alpasim_select_scenes(kGolden + "/results_summary.json", "", 0);  // not a manifest
    CHECK(!refused.has_value());
}

TEST_CASE(the_camera_group_is_the_hosts) {
    const std::string expected = text_of(kGolden + "/camera_config.yaml");
    CHECK_EQ(spc::alpasim_camera_config_yaml(640, 360, false), expected);
    std::string with_video = expected;
    const size_t at = with_video.find("render_video: false");
    REQUIRE(at != std::string::npos);
    with_video.replace(at, std::string("render_video: false").size(), "render_video: true");
    CHECK_EQ(spc::alpasim_camera_config_yaml(640, 360, true), with_video);
}
