#include "cosim/alpasim_eval.hpp"

#include "cosim/cosim_numeric.hpp"
#include "eval/eval_report.hpp"
#include "io/file_util.hpp"
#include "io/json.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <format>
#include <map>
#include <set>

namespace spc {

namespace {

// A YAML scalar for a string: plain when PyYAML would write it plain and read it back as this string, else double
// quoted with JSON's escapes (valid YAML).
std::string yaml_string(std::string_view text) {
    const bool safe_letters = !text.empty() && std::all_of(text.begin(), text.end(), [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-' || c == '_' ||
               c == '.' || c == '/';
    });
    const bool letter_first = !text.empty() && ((text[0] >= 'a' && text[0] <= 'z') || (text[0] >= 'A' && text[0] <= 'Z'));
    static const std::set<std::string_view> kResolved = {"null", "Null", "NULL", "true", "True", "TRUE", "false",
                                                        "False", "FALSE", "yes", "Yes", "YES", "no", "No", "NO",
                                                        "on", "On", "ON", "off", "Off", "OFF", "y", "Y", "n", "N"};
    if (safe_letters && letter_first && !kResolved.contains(text)) return std::string(text);
    std::string quoted;
    json_write_string_to(quoted, text);
    return quoted;
}

// math.fsum: the correctly rounded sum (Shewchuk's partials, as CPython's msum).
double exact_sum(const std::vector<double> &values) {
    std::vector<double> partials;
    for (double x : values) {
        size_t i = 0;
        for (double y : partials) {
            if (std::fabs(x) < std::fabs(y)) std::swap(x, y);
            const double hi = x + y;
            const double lo = y - (hi - x);
            if (lo != 0.0) partials[i++] = lo;
            x = hi;
        }
        partials.resize(i);
        if (x != 0.0) partials.push_back(x);
    }
    double total = 0.0;
    while (!partials.empty()) {  // add the partials from the largest, rounding once as msum does
        const double x = partials.back();
        partials.pop_back();
        const double hi = total + x;
        const double lo = x - (hi - total);
        total = hi;
        if (lo == 0.0) continue;
        if (!partials.empty() &&
            ((lo < 0.0 && partials.back() < 0.0) || (lo > 0.0 && partials.back() > 0.0))) {
            const double y = lo * 2.0;
            const double corrected = total + y;
            if (y == corrected - total) total = corrected;
        }
        break;  // the sum became inexact
    }
    return total;
}

// statistics.mean of floats, up to the last bit (fsum, then one division; statistics.mean divides the exact sum):
// the results' 4 decimals never see the difference.
double mean(const std::vector<double> &values) { return exact_sum(values) / static_cast<double>(values.size()); }

}  // namespace

std::string alpasim_yaml_float(double value) {
    if (std::isnan(value)) return ".nan";
    if (std::isinf(value)) return value < 0 ? "-.inf" : ".inf";
    std::string text = python_float_repr(value);
    if (text.find('.') == std::string::npos) {
        if (const size_t exponent = text.find('e'); exponent != std::string::npos) text.insert(exponent, ".0");
    }
    return text;
}

std::string alpasim_evaluation_yaml(const AlpasimEvaluation &evaluation) {
    // closed_loop_evaluation.py's summary: the run's settings first (this repository's driver runs on the CPU)
    std::string out =
        "model_kind: teacher\nimage_architecture: resnet34\nweights_path: null\nseed: 0\ndevice: cpu\n"
        "action_selection: mean\n";
    out += std::format("complete: {}\n", evaluation.complete ? "true" : "false");
    if (evaluation.scenes.empty()) {
        out += "scenes: []\n";
    } else {
        out += "scenes:\n";
        for (const AlpasimSceneSummary &scene : evaluation.scenes) {
            out += std::format("- scene_id: {}\n  session_uuid: {}\n  num_steps: {}\n  num_executed_poses: {}\n",
                               yaml_string(scene.scene_id), yaml_string(scene.session_uuid), scene.num_steps,
                               scene.num_executed_poses);
            if (scene.metrics.empty()) {
                out += "  metrics: {}\n";
                continue;
            }
            out += "  metrics:\n";
            for (const auto &[name, value] : scene.metrics) {
                out += std::format("    {}: {}\n", yaml_string(name), alpasim_yaml_float(value));
            }
        }
    }
    if (evaluation.failed_scenes.empty()) {
        out += "failed_scenes: []\n";
    } else {
        out += "failed_scenes:\n";
        for (const AlpasimFailedScene &failed : evaluation.failed_scenes) {
            out += std::format("- scene_id: {}\n  session_uuid: {}\n  error: {}\n", yaml_string(failed.scene_id),
                               yaml_string(failed.session_uuid), yaml_string(failed.error));
        }
    }
    if (evaluation.official_score) {
        out += std::format("official_score:\n  score: {}\n  num_scored: {}\n  num_failed: {}\n",
                           alpasim_yaml_float(evaluation.official_score->score), evaluation.official_score->num_scored,
                           evaluation.official_score->num_failed);
    }
    return out;
}

namespace {

std::expected<void, std::string> write_atomically(const std::string &path, const std::string &text) {
    auto writer = atomic_file_begin(path);
    if (!writer) return std::unexpected(writer.error());
    if (auto written = write_all(writer->file_descriptor, text.data(), text.size(), path); !written) {
        return std::unexpected(written.error());
    }
    return atomic_file_commit(*writer);
}

}  // namespace

std::expected<void, std::string> alpasim_write_evaluation(const std::string &path, const AlpasimEvaluation &evaluation) {
    return write_atomically(path, alpasim_evaluation_yaml(evaluation));
}

std::expected<void, std::string> alpasim_write_failed_rollouts(const std::string &path,
                                                               std::span<const AlpasimFailedScene> failed) {
    JsonValue rows = json_array();
    for (const AlpasimFailedScene &scene : failed) {
        JsonValue row = json_object();
        json_object_set(row, "run_name", json_null());
        json_object_set(row, "run_uuid", json_null());
        json_object_set(row, "clipgt_id", json_string(scene.scene_id));
        json_object_set(row, "rollout_id", json_string(scene.session_uuid));
        json_object_set(row, "error", json_string(scene.error));
        json_array_append(rows, std::move(row));
    }
    return write_atomically(path, json_write(rows));
}

namespace {

std::expected<JsonValue, std::string> read_json(const std::string &path) {
    auto text = read_file(path);
    if (!text) return std::unexpected(text.error());
    auto parsed = json_parse(*text);
    if (!parsed) return std::unexpected(std::format("{}: {}", path, json_format_parse_error(parsed.error())));
    return std::move(*parsed);
}

std::optional<double> number_of(const JsonValue *value) {
    if (value == nullptr) return std::nullopt;
    if (value->kind == JsonKind::number) return value->number_value;
    if (value->kind == JsonKind::integer) return static_cast<double>(value->integer_value);
    return std::nullopt;
}

}  // namespace

std::expected<AlpasimOfficialScore, std::string> alpasim_official_score(const std::string &results_summary_path,
                                                                        int64_t num_failed) {
    auto summary = read_json(results_summary_path);
    if (!summary) return std::unexpected(summary.error());
    const JsonValue *rollouts = json_find(*summary, "rollouts");
    if (rollouts == nullptr || rollouts->kind != JsonKind::array) {
        return std::unexpected(std::format("{}: no 'rollouts' list", results_summary_path));
    }
    std::vector<double> scores;
    for (const JsonValue &rollout : rollouts->array_items) {
        const std::optional<double> score = number_of(json_find(rollout, "score"));
        if (!score) return std::unexpected(std::format("{}: a rollout without a numeric 'score'", results_summary_path));
        scores.push_back(*score);
    }
    if (scores.empty()) return std::unexpected("mean requires at least one data point");  // statistics.mean
    // round(x, 4): the correctly rounded 4-decimal string read back (round half to even on the exact value)
    const double rounded = std::stod(std::format("{:.4f}", mean(scores)));
    return AlpasimOfficialScore{.score = rounded, .num_scored = static_cast<int64_t>(scores.size()), .num_failed = num_failed};
}

std::expected<std::string, std::string> alpasim_results_text(const AlpasimEvaluation &evaluation,
                                                             const std::string &results_summary_path) {
    std::vector<std::string> lines;
    if (!evaluation.official_score) {
        lines.push_back(std::format("official_score n/a  (incomplete: {} scenes finished, {} failed)",
                                    evaluation.scenes.size(), evaluation.failed_scenes.size()));
    } else {
        lines.push_back(std::format("official_score {:.4f}  scenes {}  failed {}", evaluation.official_score->score,
                                    evaluation.official_score->num_scored, evaluation.official_score->num_failed));
    }
    std::vector<std::pair<std::string, std::string>> rows;
    std::error_code missing;
    if (std::filesystem::exists(results_summary_path, missing)) {
        auto summary = read_json(results_summary_path);
        if (!summary) return std::unexpected(summary.error());
        const JsonValue *runs = json_find(*summary, "metrics_results");
        if (runs == nullptr || runs->kind != JsonKind::array) {
            return std::unexpected(std::format("{}: no 'metrics_results' list", results_summary_path));
        }
        for (const JsonValue &run : runs->array_items) {
            std::string prefix;
            if (runs->array_items.size() > 1) {
                const JsonValue *name = json_find(run, "run_name");
                prefix = (name != nullptr && name->kind == JsonKind::string ? name->string_value : std::string("None")) + " ";
            }
            for (const char *name : {"avg_dist_between_incidents", "avg_dist_between_incidents_at_fault"}) {
                const std::optional<double> km_per_incident = number_of(json_find(run, name));
                if (!km_per_incident) {
                    rows.emplace_back(prefix + name, "n/a  (no incidents)");
                    continue;
                }
                const std::string per_km = *km_per_incident > 0.0
                                               ? std::format("{:.4f} incidents/km", 1.0 / *km_per_incident)
                                               : std::string("inf incidents/km");
                rows.emplace_back(prefix + name, std::format("{:9.4f} km  ({})", *km_per_incident, per_km));
            }
        }
    }
    std::map<std::string, std::vector<double>> by_metric;  // sorted names
    for (const AlpasimSceneSummary &scene : evaluation.scenes) {
        for (const auto &[name, value] : scene.metrics) by_metric[name].push_back(value);
    }
    for (const auto &[name, values] : by_metric) {
        rows.emplace_back(name, std::format("mean {:9.4f}  n {}", mean(values), values.size()));
    }
    size_t width = 0;
    for (const auto &[name, value] : rows) width = std::max(width, name.size());
    for (const auto &[name, value] : rows) lines.push_back(std::format("{:<{}} {}", name, width, value));
    std::string text;
    for (const std::string &line : lines) text += line + "\n";
    return text;
}

std::expected<AlpasimSceneSelection, std::string> alpasim_select_scenes(const std::string &manifest_path,
                                                                        const std::string &scene_list_path,
                                                                        int n_scenes, bool require_checks) {
    auto text = read_file(manifest_path);
    if (!text) return std::unexpected(text.error());
    AlpasimSceneSelection selection;
    int rows = 0, passed_rows = 0;
    size_t start = 0;
    for (int line_number = 1; start < text->size(); ++line_number) {
        size_t end = text->find('\n', start);
        if (end == std::string::npos) end = text->size();
        const std::string_view line(text->data() + start, end - start);
        start = end + 1;
        if (line_number == 1) continue;  // the header
        auto row = json_parse(line);
        if (!row) return std::unexpected(std::format("{} line {}: {}", manifest_path, line_number, json_format_parse_error(row.error())));
        ++rows;
        auto truthy = [](const JsonValue *value) {
            return value != nullptr && ((value->kind == JsonKind::boolean && value->boolean_value) ||
                                        (value->kind == JsonKind::integer && value->integer_value != 0) ||
                                        (value->kind == JsonKind::number && value->number_value != 0.0) ||
                                        (value->kind == JsonKind::string && !value->string_value.empty()));
        };
        bool passed = false;
        if (const JsonValue *replay = json_find(*row, "gt_replay_pass"); replay != nullptr) {
            passed = truthy(json_find(*row, "source_parity_pass")) && truthy(replay);
        } else if (const JsonValue *offroad = json_find(*row, "offroad_verdict"); offroad != nullptr) {
            passed = truthy(json_find(*row, "source_parity_pass")) && offroad->kind == JsonKind::string &&
                     offroad->string_value == "both_pass";
        } else {
            std::string keys;
            std::vector<std::string> names;
            for (const JsonMember &member : row->object_members) names.push_back(member.key);
            std::sort(names.begin(), names.end());
            for (const std::string &name : names) keys += (keys.empty() ? "'" : ", '") + name + "'";
            return std::unexpected(std::format("{}: unknown scene row schema, keys: [{}]", manifest_path, keys));
        }
        passed_rows += passed;
        if (!passed && require_checks) continue;
        const JsonValue *id = json_find(*row, "alpasim_scene_id");
        if (id == nullptr || id->kind != JsonKind::string) {
            return std::unexpected(std::format("{} line {}: no alpasim_scene_id", manifest_path, line_number));
        }
        selection.scene_ids.push_back(id->string_value);
    }
    selection.notes.push_back(std::format("{} of {} converted scenes passed the conversion checks{}", passed_rows, rows,
                                          require_checks ? "" : " (not required: every scene is kept)"));
    if (!scene_list_path.empty()) {
        auto list = read_file(scene_list_path);
        if (!list) return std::unexpected(list.error());
        const std::set<std::string> usable(selection.scene_ids.begin(), selection.scene_ids.end());
        std::vector<std::string> listed;
        size_t at = 0;
        while (at < list->size()) {
            size_t end = list->find('\n', at);
            if (end == std::string::npos) end = list->size();
            const std::string_view raw(list->data() + at, end - at);
            at = end + 1;
            // s.strip() and not s.startswith("#"): the comment test sees the line before stripping
            size_t first = 0, last = raw.size();
            while (first < last && std::isspace(static_cast<unsigned char>(raw[first]))) ++first;
            while (last > first && std::isspace(static_cast<unsigned char>(raw[last - 1]))) --last;
            if (first == last || raw.starts_with('#')) continue;
            listed.emplace_back(raw.substr(first, last - first));
        }
        std::vector<std::string> chosen;
        for (const std::string &scene : listed) {
            const std::string id = scene.starts_with("clipgt-") ? scene : "clipgt-" + scene;
            if (usable.contains(id)) {
                chosen.push_back(id);
            } else if (!require_checks) {
                return std::unexpected(std::format("{}: scene {} has no row in {}", scene_list_path, id, manifest_path));
            }
        }
        selection.notes.push_back(std::format("{} of {} scenes in {} usable", chosen.size(), listed.size(), scene_list_path));
        selection.scene_ids = std::move(chosen);
    }
    if (n_scenes > 0 && selection.scene_ids.size() > static_cast<size_t>(n_scenes)) {
        selection.scene_ids.resize(static_cast<size_t>(n_scenes));
    }
    return selection;
}

std::string alpasim_camera_config_yaml(int width, int height, bool render_video) {
    static constexpr const char *kCameras[] = {"camera_cross_left_120fov", "camera_front_wide_120fov",
                                               "camera_cross_right_120fov"};
    constexpr double kHfovDeg = 120.0;
    constexpr int kFrameIntervalUs = 100'000, kShutterUs = 30'000;
    // width / (2 tan(radians(hfov) / 2)), as Python computes it
    const double focal = static_cast<double>(width) / (2.0 * std::tan(py::radians(kHfovDeg) / 2.0));
    const std::string f = alpasim_yaml_float(focal);
    std::string out = "# @package _global_\n\nruntime:\n  simulation_config:\n    cameras:\n";
    for (const char *camera : kCameras) {
        out += std::format("    - logical_id: {}\n      height: {}\n      width: {}\n      frame_interval_us: {}\n"
                           "      shutter_duration_us: {}\n",
                           camera, height, width, kFrameIntervalUs, kShutterUs);
    }
    out += "  extra_cameras:\n";
    for (const char *camera : kCameras) {
        out += std::format("  - logical_id: {}\n    resolution_hw:\n    - {}\n    - {}\n    intrinsics:\n"
                           "      model: opencv_pinhole\n      opencv_pinhole:\n        focal_length:\n        - {}\n"
                           "        - {}\n        principal_point:\n        - {}\n        - {}\n        radial:\n",
                           camera, height, width, f, f, alpasim_yaml_float(static_cast<double>(width) / 2.0),
                           alpasim_yaml_float(static_cast<double>(height) / 2.0));
        for (int k = 0; k < 6; ++k) out += "        - 0.0\n";
        out += "        tangential:\n        - 0.0\n        - 0.0\n        thin_prism:\n";
        for (int k = 0; k < 4; ++k) out += "        - 0.0\n";
    }
    out += std::format("eval:\n  video:\n    render_video: {}\n    camera_ids_to_render:\n", render_video ? "true" : "false");
    for (const char *camera : kCameras) out += std::format("    - {}\n", camera);
    out += "    render_driver_bev: true\n";
    return out;
}

std::string alpasim_headless_camera_config_yaml() {
    // the keys of alpasim_camera_config_yaml with empty camera lists: lists replace the defaults' in Hydra's merge
    return "# @package _global_\n\nruntime:\n  simulation_config:\n    cameras: []\n  extra_cameras: []\n"
           "eval:\n  video:\n    render_video: false\n    camera_ids_to_render: []\n    render_driver_bev: true\n";
}

}  // namespace spc
