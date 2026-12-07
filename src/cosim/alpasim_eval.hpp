// The AlpaSim evaluation's records and results, without gRPC: the port of alpasim-training's
// closed_loop_evaluation.py (evaluation.yaml, failed_rollouts.json, _official_score) and of the reference job's
// results.txt (eval/scripts/kesai/7_eval_alpasim.sh).
//
//   evaluation.yaml       rewritten after every scene (a temporary file, then a rename): the run's fixed settings,
//                         complete, scenes (scene_id, session_uuid, num_steps, num_executed_poses, metrics), the
//                         failed scenes (scene_id, session_uuid, error) and at the end the official score; in
//                         yaml.safe_dump's key order and float spelling, so PyYAML reads the same values
//   failed_rollouts.json  the failed rollouts for AlpaSim's aggregation (python -m eval.aggregation.main), which
//                         scores them 0
//   official score        round(mean of results-summary.json's rollouts' scores, 4), the scored and failed counts
//   results.txt           the official score, AlpaSim's distance between incidents (all, at fault) and the mean of
//                         every per-scene metric
#pragma once
#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace spc {

struct AlpasimSceneSummary {
    std::string scene_id, session_uuid;
    int64_t num_steps = 0, num_executed_poses = 0;
    std::vector<std::pair<std::string, double>> metrics;  // AlpaSim's aggregated metrics, by name
};
struct AlpasimFailedScene {
    std::string scene_id, session_uuid, error;
};
struct AlpasimOfficialScore {
    double score = 0.0;  // rounded to 4 decimals
    int64_t num_scored = 0, num_failed = 0;
};
struct AlpasimEvaluation {
    bool complete = false;
    std::vector<AlpasimSceneSummary> scenes;
    std::vector<AlpasimFailedScene> failed_scenes;
    std::optional<AlpasimOfficialScore> official_score;
};

// PyYAML's spelling of a float: Python's repr with a "." in the mantissa (1e-05 -> 1.0e-05), .inf, -.inf, .nan.
std::string alpasim_yaml_float(double value);
// The YAML text of evaluation.yaml.
std::string alpasim_evaluation_yaml(const AlpasimEvaluation &evaluation);
std::expected<void, std::string> alpasim_write_evaluation(const std::string &path, const AlpasimEvaluation &evaluation);
// failed_rollouts.json: [{"run_name": null, "run_uuid": null, "clipgt_id", "rollout_id", "error"}, ...].
std::expected<void, std::string> alpasim_write_failed_rollouts(const std::string &path,
                                                               std::span<const AlpasimFailedScene> failed);
// _official_score after AlpaSim's aggregation wrote results-summary.json (its rollouts include the failed ones at 0).
std::expected<AlpasimOfficialScore, std::string> alpasim_official_score(const std::string &results_summary_path,
                                                                        int64_t num_failed);
// results.txt; results_summary_path may name a missing file (no aggregate: no distance lines).
std::expected<std::string, std::string> alpasim_results_text(const AlpasimEvaluation &evaluation,
                                                             const std::string &results_summary_path);

// The scene selection. require_checks (the reference job's selection): the bins' manifest rows that passed the
// conversion checks (source parity and the GT replay; manifests built before 2026-08-31: source parity and
// offroad_verdict both_pass), in manifest order; with a scene list (one id per line, "clipgt-" optional, "#"
// comments) the listed usable ones in list order. Without require_checks (alpasim-training's evaluation of an
// explicit scene list, as the evaluations of the released weights on the 441 scenes): every row of the manifest,
// with a list every listed scene, and a listed scene without a row is an error. Then the first n_scenes (0: all).
// notes: the counts (with require_checks the two the reference prints).
struct AlpasimSceneSelection {
    std::vector<std::string> scene_ids;
    std::vector<std::string> notes;
};
std::expected<AlpasimSceneSelection, std::string> alpasim_select_scenes(const std::string &manifest_path,
                                                                        const std::string &scene_list_path,
                                                                        int n_scenes, bool require_checks = true);

// The Wizard config group of the rendered cameras (alpasim-training's GlobalConfig.camera_config_yaml, the file
// cameras/student.yaml selected with +cameras=student): AlpaSim's three 120 degree cameras at width x height as
// distortion-free pinholes, 100 ms frames, 30 ms shutter; render_video: an mp4 per scene with the driver's BEV.
std::string alpasim_camera_config_yaml(int width, int height, bool render_video);

// The same group for AlpaSim's headless rollouts (the evaluation's RENDERER=0, runtime.endpoints.renderer.skip=true):
// no camera. A skipped renderer offers none, and the runtime refuses every rollout whose group declares one
// (camera_catalog.py, merge_local_and_sensorsim_cameras). Without cameras the runtime anchors the render start and the
// first policy step at the recording's trajectory start instead of the end of the first camera frame
// (unbound_rollout.py, _build_rollout_timing): the evaluation's protocol differs from the rendered one in that.
std::string alpasim_headless_camera_config_yaml();

}  // namespace spc
