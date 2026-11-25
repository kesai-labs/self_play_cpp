#include "cosim/alpasim_pages.hpp"

#include "cosim/cosim_pages.hpp"
#include "eval/eval_replay.hpp"
#include "io/file_util.hpp"
#include "io/json.hpp"
#include "io/python_text.hpp"

#include <algorithm>
#include <atomic>
#include <format>
#include <map>
#include <optional>
#include <print>
#include <set>
#include <thread>
#include <utility>
#include <vector>

namespace spc {

namespace fs = std::filesystem;

namespace {

constexpr std::string_view kReplaySuffix = ".replay.zlib";
constexpr std::string_view kPageSuffix = ".html";
constexpr std::string_view kGalleryIndex = "index.html";
constexpr std::string_view kProgressFlag = "PROG";
constexpr double kStepSeconds = 0.1;  // ALPASIM_STEP_SECONDS
struct ScoredMetric {
    std::string_view metric, flag, label;
};
constexpr ScoredMetric kScoredMetrics[] = {
    {"collision_at_fault", "COL", "at-fault collision"},
    {"offroad", "OFF", "offroad"},
    {"left_corridor_laterally", "CORR", "left corridor laterally"},
};
constexpr std::pair<std::string_view, std::string_view> kUnscoredSeries[] = {
    {"collision_any", "collision (any)"},     {"collision_front", "collision front"},
    {"collision_lateral", "collision lateral"}, {"collision_rear", "collision rear"},
    {"wrong_lane", "wrong lane"},
};

// html.escape(text) (quote=True)
std::string html_escape(std::string_view text) {
    std::string out;
    out.reserve(text.size());
    for (const char character : text) {
        switch (character) {
            case '&': out += "&amp;"; break;
            case '<': out += "&lt;"; break;
            case '>': out += "&gt;"; break;
            case '"': out += "&quot;"; break;
            case '\'': out += "&#x27;"; break;
            default: out += character;
        }
    }
    return out;
}

std::string fixed(double value, int precision) { return python_format_fixed(value, precision); }

// One results-summary.json rollout row, as the panel reads it.
struct Row {
    std::string clipgt, rollout_id, status, failure_reason;
    double score = 0.0;
    std::map<std::string, double, std::less<>> metrics, score_metrics;
};

// The scoring timeline of a scene in replay steps (scoring_timeline): first step > 0 inside / after the window, where
// scoring stopped and why.
struct Timeline {
    std::map<std::string, int, std::less<>> scored, after;
    std::optional<int> stop_step;
    std::vector<std::string> stop_reasons;
};

// page_data.json's timeline of a scene, in the metrics table's rows
struct TableTimeline {
    int length = 0;
    std::optional<int> stop;
    std::vector<std::string> stop_reasons;
    std::map<std::string, int, std::less<>> scored, after;
};

std::expected<double, std::string> number_in(const JsonValue &object, std::string_view key, const std::string &where) {
    const JsonValue *value = json_find(object, key);
    std::optional<double> number = value != nullptr ? python_float_of(*value) : std::nullopt;
    if (!number) return std::unexpected(std::format("{}: '{}' is not a number", where, key));
    return *number;
}

std::expected<std::map<std::string, double, std::less<>>, std::string> numbers_of(const JsonValue &object,
                                                                                   std::string_view key,
                                                                                   const std::string &where) {
    const JsonValue *table = json_find(object, key);
    if (table == nullptr || table->kind != JsonKind::object) return std::unexpected(std::format("{}: no '{}'", where, key));
    std::map<std::string, double, std::less<>> out;
    for (const JsonMember &member : table->object_members) {
        if (const std::optional<double> value = python_float_of(member.value)) out[member.key] = *value;
    }
    return out;
}

struct Summary {
    std::map<std::string, Row, std::less<>> rows;
    std::map<std::string, std::string, std::less<>> criteria;
};

// scene_rows: {clipgt: row} and the summary's score criteria
std::expected<Summary, std::string> read_summary(const fs::path &path) {
    auto text = read_file(path.string());
    if (!text) return std::unexpected(text.error());
    auto parsed = python_json_parse(*text);
    if (!parsed) return std::unexpected(std::format("{}: {}", path.string(), parsed.error()));
    const JsonValue *rollouts = json_find(*parsed, "rollouts");
    if (rollouts == nullptr || rollouts->kind != JsonKind::array) {
        return std::unexpected(std::format("{}: no 'rollouts' list", path.string()));
    }
    Summary summary;
    for (const JsonValue &rollout : rollouts->array_items) {
        auto string_of = [&rollout](std::string_view key) -> std::optional<std::string> {
            const JsonValue *value = json_find(rollout, key);
            if (value == nullptr || value->kind != JsonKind::string) return std::nullopt;
            return value->string_value;
        };
        Row row;
        const std::optional<std::string> clipgt = string_of("clipgt_id");
        if (!clipgt) return std::unexpected(std::format("{}: a rollout without clipgt_id", path.string()));
        row.clipgt = *clipgt;
        const std::string where = std::format("{} ({})", path.string(), row.clipgt);
        row.rollout_id = string_of("rollout_id").value_or("");
        row.status = string_of("status").value_or("");
        row.failure_reason = string_of("failure_reason").value_or("");  // null or "": no failure text
        auto score = number_in(rollout, "score", where);
        if (!score) return std::unexpected(score.error());
        row.score = *score;
        auto metrics = numbers_of(rollout, "metrics", where);
        if (!metrics) return std::unexpected(metrics.error());
        row.metrics = std::move(*metrics);
        auto score_metrics = numbers_of(rollout, "score_metrics", where);
        if (!score_metrics) return std::unexpected(score_metrics.error());
        row.score_metrics = std::move(*score_metrics);
        if (summary.rows.contains(row.clipgt)) {
            return std::unexpected(std::format("{} has several rollouts; the scene's single replay cannot be paired", row.clipgt));
        }
        summary.rows.emplace(row.clipgt, std::move(row));
    }
    if (const JsonValue *criteria = json_find(*parsed, "score_criteria"); criteria != nullptr && criteria->kind == JsonKind::object) {
        for (const JsonMember &member : criteria->object_members) {
            if (member.value.kind == JsonKind::string) summary.criteria[member.key] = member.value.string_value;
        }
    }
    return summary;
}

std::expected<std::map<std::string, TableTimeline, std::less<>>, std::string> read_page_data(const fs::path &path) {
    auto text = read_file(path.string());
    if (!text) return std::unexpected(std::format("{} (eval/scripts/eval/alpasim_page_data.py writes it)", text.error()));
    auto parsed = python_json_parse(*text);
    if (!parsed) return std::unexpected(std::format("{}: {}", path.string(), parsed.error()));
    const JsonValue *timelines = json_find(*parsed, "timelines");
    if (timelines == nullptr || timelines->kind != JsonKind::object) {
        return std::unexpected(std::format("{}: no 'timelines'", path.string()));
    }
    std::map<std::string, TableTimeline, std::less<>> out;
    for (const JsonMember &scene : timelines->object_members) {
        TableTimeline timeline;
        const JsonValue *length = json_find(scene.value, "length");
        if (length == nullptr || length->kind != JsonKind::integer) {
            return std::unexpected(std::format("{}: {} has no row count", path.string(), scene.key));
        }
        timeline.length = static_cast<int>(length->integer_value);
        if (const JsonValue *stop = json_find(scene.value, "stop"); stop != nullptr && stop->kind == JsonKind::integer) {
            timeline.stop = static_cast<int>(stop->integer_value);
        }
        if (const JsonValue *reasons = json_find(scene.value, "stop_reasons"); reasons != nullptr) {
            for (const JsonValue &reason : reasons->array_items) timeline.stop_reasons.push_back(reason.string_value);
        }
        for (auto [key, target] : {std::pair{"scored", &timeline.scored}, std::pair{"after", &timeline.after}}) {
            if (const JsonValue *table = json_find(scene.value, key); table != nullptr) {
                for (const JsonMember &member : table->object_members) {
                    (*target)[member.key] = static_cast<int>(member.value.integer_value);
                }
            }
        }
        out.emplace(scene.key, std::move(timeline));
    }
    return out;
}

// scoring_timeline's `- offset`: rows -> replay steps (offset = the table's rows - the replay's frames)
Timeline in_replay_steps(const TableTimeline &table, size_t frames) {
    const int offset = table.length - static_cast<int>(frames);
    Timeline timeline;
    if (table.stop) {
        timeline.stop_step = *table.stop - offset;
        timeline.stop_reasons = table.stop_reasons;
    }
    for (const auto &[name, row] : table.scored) timeline.scored[name] = row - offset;
    for (const auto &[name, row] : table.after) timeline.after[name] = row - offset;
    return timeline;
}

std::string step_html(int step) {
    if (step < 0) return fixed(static_cast<double>(-step) * kStepSeconds, 1) + " s before the handover";
    return replay_step_link(step, static_cast<double>(step) * kStepSeconds);
}

std::string metric_line(std::string_view label, const std::string &value, bool failed, std::string_view name,
                        const Timeline &timeline) {
    const std::string_view color = failed ? "#ff6b6b" : "#7ed491";
    const std::string_view mark = failed ? "&#10007;" : "&#10003;";
    std::string detail;
    if (const auto scored = timeline.scored.find(name); failed && scored != timeline.scored.end()) {
        detail = " &middot; " + step_html(scored->second);
    } else if (const auto after = timeline.after.find(name); !failed && after != timeline.after.end()) {
        detail = std::format(" <span style=\"color:#7f8ba0\">&middot; {}, after scoring stopped</span>", step_html(after->second));
    }
    return std::format("<div style=\"display:flex;justify-content:space-between;gap:16px\"><span style=\"color:{}\">{} {}</span>"
                       "<span style=\"color:{}\">{}{}</span></div>",
                       color, mark, label, color, value, detail);
}

std::expected<double, std::string> value_of(const std::map<std::string, double, std::less<>> &table, std::string_view key,
                                            const Row &row) {
    const auto found = table.find(key);
    if (found == table.end()) return std::unexpected(std::format("{}: no '{}' in its results-summary row", row.clipgt, key));
    return found->second;
}

std::expected<std::string, std::string> score_panel(const Row &row, const std::map<std::string, std::string, std::less<>> &criteria,
                                                    const Timeline &timeline) {
    std::string lines;
    for (const ScoredMetric &scored : kScoredMetrics) {
        auto value = value_of(row.score_metrics, scored.metric, row);
        if (!value) return std::unexpected(value.error());
        const auto criterion = criteria.find(scored.metric);
        const std::string text = std::format("{} <span style=\"color:#7f8ba0\">({})</span>", fixed(*value, 0),
                                             html_escape(criterion != criteria.end() ? criterion->second : ""));
        lines += metric_line(scored.label, text, *value > 0, scored.metric, timeline);
    }
    auto progress = value_of(row.score_metrics, "progress_score", row);
    auto clipped = value_of(row.score_metrics, "progress_clipped_rel", row);
    if (!progress || !clipped) return std::unexpected(!progress ? progress.error() : clipped.error());
    lines += metric_line("progress score",
                         std::format("{} <span style=\"color:#7f8ba0\">(clipped rel {}, full at 0.8)</span>",
                                     fixed(*progress, 2), fixed(*clipped, 2)),
                         *progress < 1.0, "progress", timeline);
    if (timeline.stop_step) {
        std::string reasons;
        for (const std::string &reason : timeline.stop_reasons) reasons += (reasons.empty() ? "" : ", ") + reason;
        lines += std::format("<div style=\"color:#7f8ba0\">scoring stopped at {}: {}</div>", step_html(*timeline.stop_step),
                             reasons);
    }
    for (const auto &[series, label] : kUnscoredSeries) {
        auto value = value_of(row.metrics, series, row);
        if (!value) return std::unexpected(value.error());
        lines += metric_line(std::format("<span style=\"color:#7f8ba0\">{}</span>", label), fixed(*value, 0), *value > 0,
                             series, timeline);
    }
    std::array<double, 4> distances{};
    const std::string_view names[] = {"dist_traveled_m", "gt_dist_traveled_m", "dist_to_gt_trajectory",
                                      "lateral_dist_to_gt_trajectory"};
    for (size_t k = 0; k < distances.size(); ++k) {
        auto value = value_of(row.metrics, names[k], row);
        if (!value) return std::unexpected(value.error());
        distances[k] = *value;
    }
    lines += std::format("<div style=\"color:#7f8ba0\">driven {} m of gt {} m &middot; gt trajectory dist {} m (lateral {} m)</div>",
                         fixed(distances[0], 0), fixed(distances[1], 0), fixed(distances[2], 1), fixed(distances[3], 1));
    const std::string failure = row.failure_reason.empty() ? "" : " &middot; " + html_escape(row.failure_reason);
    return "<details open style=\"position:fixed;top:8px;left:50%;transform:translateX(-50%);z-index:1000;"
           "background:rgba(13,20,32,.93);color:#c4cddc;font:12px/1.5 ui-monospace,monospace;padding:6px 12px;"
           "border-radius:8px;box-shadow:0 2px 12px rgba(0,0,0,.4);max-width:640px\">" +
           std::format("<summary style=\"cursor:pointer;font-weight:600\">AlpaSim score {} &middot; {}{} &middot; {}</summary>",
                       fixed(row.score, 2), html_escape(row.status), failure, html_escape(row.clipgt)) +
           lines + "</details>";
}

// CLIPGT_PATTERN.search(stem): the scene id that ends a page's or replay's name
std::optional<std::string> scene_id_of(std::string_view stem) {
    constexpr size_t kLength = 7 + 36;  // "clipgt-" and a UUID's 36 characters
    if (stem.size() < kLength) return std::nullopt;
    const std::string_view tail = stem.substr(stem.size() - kLength);
    if (!tail.starts_with("clipgt-")) return std::nullopt;
    for (const char c : tail.substr(7)) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || c == '-')) return std::nullopt;
    }
    return std::string(tail);
}

std::vector<fs::path> sorted_files(const fs::path &folder, std::string_view suffix) {
    std::vector<fs::path> files;
    std::error_code error;
    for (const fs::directory_entry &entry : fs::directory_iterator(folder, error)) {
        if (entry.path().filename().string().ends_with(suffix)) files.push_back(entry.path());
    }
    std::sort(files.begin(), files.end());
    return files;
}

bool selected(const Row *row, std::string_view select) {
    if (select == "all" || row == nullptr) return true;  // a scene without a summary row never finished scoring
    return select == "failed" ? row->status == "fail" : row->score < 1.0;
}

std::expected<std::string, std::string> page_name(const std::string &clipgt, const Row *row) {
    if (row == nullptr) return clipgt + ".html";
    std::string flags;
    for (const ScoredMetric &scored : kScoredMetrics) {
        auto value = value_of(row->score_metrics, scored.metric, *row);
        if (!value) return std::unexpected(value.error());
        if (*value > 0) flags += std::string(scored.flag) + "_";
    }
    auto progress = value_of(row->score_metrics, "progress_score", *row);
    if (!progress) return std::unexpected(progress.error());
    if (*progress < 1.0) flags += std::string(kProgressFlag) + "_";
    return std::format("s{}_{}{}.html", fixed(row->score, 2), flags, clipgt);
}

std::vector<std::pair<std::string, double>> gallery_metrics(const Row *row) {
    if (row == nullptr) return {};
    auto get = [](const std::map<std::string, double, std::less<>> &table, std::string_view key) {
        const auto found = table.find(key);
        return found != table.end() ? found->second : 0.0;
    };
    return {{"collision_rate", get(row->metrics, "collision_any")},
            {"at_fault_collision_rate", get(row->score_metrics, "collision_at_fault")},
            {"offroad_rate", get(row->score_metrics, "offroad")}};
}

struct Job {
    std::string clipgt;
    fs::path source, page;
    const Row *row = nullptr;
};

}  // namespace

std::expected<AlpasimPagesSummary, std::string> alpasim_render_pages(const AlpasimPagesOptions &options) {
    if (options.select != "imperfect" && options.select != "failed" && options.select != "all") {
        return std::unexpected(std::format("--select must be imperfect, failed or all, got {}", options.select));
    }
    // run_layout
    const fs::path obs_dir = options.run_dir / "obs_html", details_dir = options.run_dir / "details";
    if (!fs::is_directory(obs_dir)) return std::unexpected(std::format("no obs_html/ under {}", options.run_dir.string()));
    const fs::path summary_path = details_dir / "results-summary.json";
    if (!fs::is_regular_file(summary_path)) {
        return std::unexpected(std::format("no {}: the run has not been scored or tidied (tidy_alpasim_run.py)", summary_path.string()));
    }
    // replay_sources: the replays, then pages of scenes without one
    std::vector<std::pair<std::string, fs::path>> sources;
    std::set<std::string, std::less<>> source_ids;
    for (const fs::path &replay : sorted_files(obs_dir, kReplaySuffix)) {
        const std::string name = replay.filename().string();
        const std::string clipgt = name.substr(0, name.size() - kReplaySuffix.size());
        if (source_ids.insert(clipgt).second) sources.emplace_back(clipgt, replay);
    }
    std::map<std::string, std::vector<fs::path>, std::less<>> old_pages;  // scene_pages
    for (const fs::path &page : sorted_files(obs_dir, kPageSuffix)) {
        const std::optional<std::string> clipgt = scene_id_of(page.stem().string());
        if (!clipgt) continue;
        if (source_ids.insert(*clipgt).second) sources.emplace_back(*clipgt, page);
        old_pages[*clipgt].push_back(page);
    }
    if (sources.empty()) return std::unexpected(std::format("no {}/*{} or rendered pages", obs_dir.string(), kReplaySuffix));
    auto summary = read_summary(summary_path);
    if (!summary) return std::unexpected(summary.error());
    auto tables = read_page_data(obs_dir / kAlpasimPageDataFile);
    if (!tables) return std::unexpected(tables.error());

    std::vector<Job> jobs;
    for (const auto &[clipgt, source] : sources) {
        const auto row = summary->rows.find(clipgt);
        const Row *row_pointer = row != summary->rows.end() ? &row->second : nullptr;
        if (!selected(row_pointer, options.select)) continue;
        auto name = page_name(clipgt, row_pointer);
        if (!name) return std::unexpected(name.error());
        jobs.push_back({clipgt, source, obs_dir / *name, row_pointer});
    }

    // render: up to `workers` threads; the error of the first failed job (in job order) is the one reported
    std::vector<std::optional<std::string>> errors(jobs.size());
    std::atomic<size_t> next{0};
    auto render = [&](const Job &job) -> std::expected<void, std::string> {
        auto payload = read_replay_source(job.source);
        if (!payload) return std::unexpected(payload.error());
        std::string panel;
        if (job.row != nullptr) {
            auto frames = read_replay_chunk_f32(std::span<const uint8_t>(*payload), "metrics_f32", job.source.string());
            if (!frames) return std::unexpected(frames.error());
            const auto table = tables->find(job.clipgt);
            if (table == tables->end()) return std::unexpected(std::format("no per-step metrics for {} in page_data.json", job.clipgt));
            auto built = score_panel(*job.row, summary->criteria, in_replay_steps(table->second, frames->frames));
            if (!built) return std::unexpected(built.error());
            panel = std::move(*built);
        }
        if (auto written = eval_write_replay_page(job.page.string(), *payload, panel); !written) {
            return std::unexpected(written.error());
        }
        const auto pages = old_pages.find(job.clipgt);
        for (const fs::path &page : pages != old_pages.end() ? pages->second : std::vector<fs::path>{}) {
            std::error_code removed;
            if (page != job.page) fs::remove(page, removed);  // the run's own page, or a render under a stale name
        }
        return {};
    };
    auto work = [&] {
        for (size_t index = next++; index < jobs.size(); index = next++) {
            if (auto rendered = render(jobs[index]); !rendered) errors[index] = rendered.error();
        }
    };
    {
        std::vector<std::jthread> workers;
        const size_t count = std::min(static_cast<size_t>(std::max(options.workers, 1)), jobs.size());
        for (size_t w = 0; w < count; ++w) workers.emplace_back(work);
    }
    for (const std::optional<std::string> &failure : errors) {
        if (failure) return std::unexpected(*failure);
    }
    AlpasimPagesSummary result;
    std::set<std::string, std::less<>> rendered;
    for (const Job &job : jobs) rendered.insert(job.clipgt);
    for (const auto &[clipgt, pages] : old_pages) {
        if (rendered.contains(clipgt)) continue;
        for (const fs::path &page : pages) {  // an unselected scene keeps no page
            std::error_code removed;
            fs::remove(page, removed);
            ++result.dropped;
        }
    }
    const fs::path index = obs_dir / kGalleryIndex;
    if (!jobs.empty()) {  // build_gallery_index over every page in obs_html, with the filters of the pages rendered now
        std::map<std::string, std::vector<std::pair<std::string, double>>> file_metrics;
        for (const Job &job : jobs) file_metrics[job.page.filename().string()] = gallery_metrics(job.row);
        std::vector<EvalGalleryPage> gallery;
        for (const fs::path &page : sorted_files(obs_dir, kPageSuffix)) {
            const std::string name = page.filename().string();
            if (name == kGalleryIndex) continue;
            const auto known = file_metrics.find(name);
            gallery.push_back({name, known != file_metrics.end() ? known->second : std::vector<std::pair<std::string, double>>{}});
        }
        if (auto written = eval_write_gallery_index(obs_dir.string(), std::move(gallery)); !written) {
            return std::unexpected(written.error());
        }
        result.gallery = index;
    }
    if (options.prune) {
        for (const auto &[clipgt, source] : sources) {
            if (!source.string().ends_with(kReplaySuffix)) continue;
            std::error_code removed;
            if (!fs::remove(source, removed)) return std::unexpected(std::format("{}: cannot be removed", source.string()));
            ++result.pruned;
        }
    }
    for (const Job &job : jobs) result.unscored += job.row == nullptr;
    result.sources = static_cast<int>(sources.size());
    result.pages = static_cast<int>(jobs.size());
    std::println(options.log, "[render_alpasim_obs_html] {} of {} scenes paged ({}){}{}{} -> {}", jobs.size(), sources.size(),
                 options.select, result.unscored ? std::format(", {} without a score (no panel)", result.unscored) : "",
                 result.dropped ? std::format(", {} unselected pages removed", result.dropped) : "",
                 result.pruned ? std::format(", {} replays pruned", result.pruned) : "", index.string());
    return result;
}

}  // namespace spc
