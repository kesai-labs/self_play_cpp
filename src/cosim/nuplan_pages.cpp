// The replay pages of a nuPlan run; the rules are in nuplan_pages.hpp. Each function names the Python it mirrors (the
// reference's scripts/eval/render_obs_html.py, eval/opengigaflow/viz.py).
// A page data file nuplan_page_data.py would not write (a row that is not an object, a step that is not a whole
// number) is an error here, and so is a row the reference's script could not read (a column it reads that is missing,
// or text where it compares a number): the script stops there with a KeyError or a TypeError.
#include "cosim/nuplan_pages.hpp"

#include "cosim/cosim_pages.hpp"
#include "eval/eval_replay.hpp"
#include "io/file_util.hpp"
#include "io/json.hpp"
#include "io/python_text.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <format>
#include <limits>
#include <map>
#include <optional>
#include <print>
#include <set>
#include <span>
#include <thread>
#include <utility>

namespace spc {

namespace fs = std::filesystem;

namespace {

// ---- render_obs_html.py
constexpr std::string_view kObsHtmlDir = "obs_html";
constexpr std::string_view kReplaySuffix = ".replay.zlib";
constexpr std::string_view kPageSuffix = ".html";
constexpr std::string_view kGalleryIndex = "index.html";
struct FlagMetric {
    std::string_view flag, metric;
};
constexpr FlagMetric kFlagMetrics[] = {
    {"COL", "no_ego_at_fault_collisions"},
    {"OFF", "drivable_area_compliance"},
    {"DIR", "driving_direction_compliance"},
    {"STALL", "ego_is_making_progress"},
};
struct ScoredMetric {
    std::string_view metric, label, role;
};
constexpr ScoredMetric kScoredMetrics[] = {
    {"no_ego_at_fault_collisions", "no at-fault collision", "multiplier"},
    {"drivable_area_compliance", "drivable area", "multiplier"},
    {"driving_direction_compliance", "driving direction", "multiplier"},
    {"ego_is_making_progress", "making progress", "multiplier"},
    {"time_to_collision_within_bound", "time to collision", "weight 5"},
    {"ego_progress_along_expert_route", "progress along expert route", "weight 5"},
    {"speed_limit_compliance", "speed limit", "weight 4"},
    {"ego_is_comfortable", "comfort", "weight 2"},
};
constexpr double kNuplanStepSeconds = 0.1;
constexpr std::string_view kCollisionMetric = "no_ego_at_fault_collisions";
constexpr std::string_view kScoreColumn = "score";
constexpr std::string_view kScenarioTypeColumn = "scenario_type";
constexpr size_t kCollisionMetricIdx = 0;  // viz.METRIC_LABELS.index("collision")
constexpr size_t kEgoAgentIdx = 0;
constexpr std::string_view kPanelOpen =
    "<details open style=\"position:fixed;top:8px;left:50%;transform:translateX(-50%);z-index:1000;"
    "background:rgba(13,20,32,.93);color:#c4cddc;font:12px/1.5 ui-monospace,monospace;padding:6px 12px;"
    "border-radius:8px;box-shadow:0 2px 12px rgba(0,0,0,.4);max-width:640px\">";

// ---- page_data.json (eval/scripts/eval/nuplan_page_data.py)

struct ComfortFailure {  // one line of render_obs_html.comfort_failures
    std::string metric;
    double min = 0.0, max = 0.0;
    std::string bound;  // COMFORT_BOUNDS' label
    std::optional<int> step;
};

using MetricSteps = std::map<std::string, int, std::less<>>;  // scored metric -> first violating step

struct PageData {
    std::map<std::string, JsonValue, std::less<>> rows;  // token -> its aggregator row, an object
    std::map<std::string, MetricSteps, std::less<>> violation_steps;
    std::map<std::string, std::vector<ComfortFailure>, std::less<>> comfort;
};

std::optional<double> json_number(const JsonValue &value) {
    if (value.kind == JsonKind::integer) return static_cast<double>(value.integer_value);
    if (value.kind == JsonKind::number) return value.number_value;
    return std::nullopt;
}

std::optional<int> json_step(const JsonValue &value) {
    if (value.kind != JsonKind::integer || value.integer_value < 0 || value.integer_value > std::numeric_limits<int>::max()) {
        return std::nullopt;
    }
    return static_cast<int>(value.integer_value);
}

std::expected<PageData, std::string> read_page_data(const fs::path &path) {
    auto text = read_file(path.string());
    if (!text) return std::unexpected(text.error() + " (eval/scripts/eval/nuplan_page_data.py writes it)");
    auto json = python_json_parse(*text);
    if (!json) return std::unexpected(std::format("{}: {}", path.string(), json.error()));
    const std::string where = path.string();
    const JsonValue *rows = json->kind == JsonKind::object ? json_find(*json, "rows") : nullptr;
    const JsonValue *steps = json->kind == JsonKind::object ? json_find(*json, "violation_steps") : nullptr;
    const JsonValue *comfort = json->kind == JsonKind::object ? json_find(*json, "comfort") : nullptr;
    if (rows == nullptr || steps == nullptr || comfort == nullptr || rows->kind != JsonKind::object
        || steps->kind != JsonKind::object || comfort->kind != JsonKind::object) {
        return std::unexpected(std::format("{}: not an object of rows, violation_steps and comfort", where));
    }
    PageData data;
    for (const JsonMember &row : rows->object_members) {
        if (row.value.kind != JsonKind::object) return std::unexpected(std::format("{}: the row of {} is not an object", where, row.key));
        data.rows.emplace(row.key, row.value);
    }
    for (const JsonMember &token : steps->object_members) {
        if (token.value.kind != JsonKind::object) {
            return std::unexpected(std::format("{}: the violation steps of {} are not an object", where, token.key));
        }
        MetricSteps &metric_steps = data.violation_steps[token.key];
        for (const JsonMember &metric : token.value.object_members) {
            const std::optional<int> step = json_step(metric.value);
            if (!step) return std::unexpected(std::format("{}: {} of {} is not a step", where, metric.key, token.key));
            metric_steps.emplace(metric.key, *step);
        }
    }
    for (const JsonMember &token : comfort->object_members) {
        if (token.value.kind != JsonKind::array) {
            return std::unexpected(std::format("{}: the comfort failures of {} are not a list", where, token.key));
        }
        std::vector<ComfortFailure> &failures = data.comfort[token.key];
        for (const JsonValue &entry : token.value.array_items) {
            const JsonValue *metric = entry.kind == JsonKind::object ? json_find(entry, "metric") : nullptr;
            const JsonValue *min = entry.kind == JsonKind::object ? json_find(entry, "min") : nullptr;
            const JsonValue *max = entry.kind == JsonKind::object ? json_find(entry, "max") : nullptr;
            const JsonValue *bound = entry.kind == JsonKind::object ? json_find(entry, "bound") : nullptr;
            const JsonValue *step = entry.kind == JsonKind::object ? json_find(entry, "step") : nullptr;
            ComfortFailure failure;
            const bool complete = metric != nullptr && metric->kind == JsonKind::string && min != nullptr && json_number(*min)
                                  && max != nullptr && json_number(*max) && bound != nullptr && bound->kind == JsonKind::string
                                  && step != nullptr && (step->kind == JsonKind::null || json_step(*step));
            if (!complete) {
                return std::unexpected(std::format("{}: a comfort failure of {} without metric, min, max, bound and step",
                                                   where, token.key));
            }
            failure.metric = metric->string_value;
            failure.min = *json_number(*min);
            failure.max = *json_number(*max);
            failure.bound = bound->string_value;
            if (step->kind != JsonKind::null) failure.step = json_step(*step);
            failures.push_back(std::move(failure));
        }
    }
    return data;
}

// float(row[column]), and the number `row[column] < x` compares: a missing column is a KeyError of the reference's
// script, text a TypeError (nuplan_page_data.py writes every other cell as a float)
std::expected<double, std::string> row_number(const std::string &token, const JsonValue &row, std::string_view column) {
    const JsonValue *cell = json_find(row, column);
    if (cell == nullptr) return std::unexpected(std::format("scenario {}: no column {} in the aggregator's table", token, column));
    const std::optional<double> number = json_number(*cell);
    if (!number) return std::unexpected(std::format("scenario {}: column {} is not a number", token, column));
    return *number;
}

// str(row["scenario_type"]), which nuplan_page_data.py writes
std::expected<std::string, std::string> row_scenario_type(const std::string &token, const JsonValue &row) {
    const JsonValue *cell = json_find(row, kScenarioTypeColumn);
    if (cell == nullptr || cell->kind != JsonKind::string) {
        return std::unexpected(std::format("scenario {}: no text column {} in the aggregator's table", token, kScenarioTypeColumn));
    }
    return cell->string_value;
}

// ---- render_obs_html.py

// selected_tokens: the scored scenarios below max_score or below 1 in any of `metrics`
std::expected<std::set<std::string>, std::string> selected_tokens(const PageData &data, double max_score,
                                                                  const std::vector<std::string> &metrics) {
    std::set<std::string> wanted;
    for (const auto &[token, row] : data.rows) {
        auto score = row_number(token, row, kScoreColumn);
        if (!score) return std::unexpected(score.error());
        bool selected = *score < max_score;
        for (size_t k = 0; !selected && k < metrics.size(); ++k) {  // `or any(...)`: only when the score did not select
            auto value = row_number(token, row, metrics[k]);
            if (!value) return std::unexpected(value.error());
            selected = *value < 1.0;
        }
        if (selected) wanted.insert(token);
    }
    return wanted;
}

// page_name: "s<score:.2f>_<flags><scenario type>_<token>.html", "<token>.html" for a scenario without a row
std::expected<std::string, std::string> page_name(const std::string &token, const JsonValue *row) {
    if (row == nullptr) return token + std::string(kPageSuffix);
    std::string flags;
    for (const FlagMetric &flag : kFlagMetrics) {
        auto value = row_number(token, *row, flag.metric);
        if (!value) return std::unexpected(value.error());
        if (*value < 1.0) flags += std::string(flag.flag) + "_";
    }
    auto score = row_number(token, *row, kScoreColumn);
    if (!score) return std::unexpected(score.error());
    auto scenario_type = row_scenario_type(token, *row);
    if (!scenario_type) return std::unexpected(scenario_type.error());
    return std::format("s{}_{}{}_{}{}", python_format_fixed(*score, 2), flags, *scenario_type, token, kPageSuffix);
}

// replay_sources: token -> its .replay.zlib, or its rendered page once the replay was pruned (of several pages of a
// token the first in the folder's order, as the script's glob lists them)
std::map<std::string, fs::path> replay_sources(const fs::path &obs_dir) {
    std::map<std::string, fs::path> sources;
    std::vector<fs::path> pages;
    std::error_code error;
    for (const fs::directory_entry &entry : fs::directory_iterator(obs_dir, error)) {
        const std::string name = entry.path().filename().string();
        if (name.ends_with(kReplaySuffix)) {
            sources[name.substr(0, name.size() - kReplaySuffix.size())] = entry.path();
        } else if (name.ends_with(kPageSuffix)) {
            pages.push_back(entry.path());
        }
    }
    for (const fs::path &page : pages) {
        if (page.filename() != kGalleryIndex) sources.try_emplace(nuplan_page_token(page), page);
    }
    return sources;
}

// step_link
std::string step_link(int step) { return replay_step_link(step, static_cast<double>(step) * kNuplanStepSeconds); }

// replay_collision_step: the first replay step where the shadow env flagged an ego collision (at fault or not)
std::expected<std::optional<int>, std::string> replay_collision_step(std::span<const uint8_t> compressed,
                                                                     const fs::path &source) {
    auto metrics = read_replay_chunk_f32(compressed, "metrics_f32", source.string());
    if (!metrics) return std::unexpected(metrics.error());
    if (metrics->agents <= kEgoAgentIdx || metrics->fields <= kCollisionMetricIdx) {
        return std::unexpected(std::format("{}: metrics_f32 chunk of shape [{}, {}, {}]", source.string(), metrics->frames,
                                           metrics->agents, metrics->fields));
    }
    for (size_t frame = 0; frame < metrics->frames; ++frame) {
        if (metrics->at(frame, kEgoAgentIdx, kCollisionMetricIdx) > 0.0f) return std::optional<int>(static_cast<int>(frame));
    }
    return std::optional<int>();
}

// score_panel: the fixed panel put into the page, "" for a scenario without a row
std::expected<std::string, std::string> score_panel(const std::string &token, const JsonValue *row,
                                                    const std::vector<ComfortFailure> &comfort, const MetricSteps &steps) {
    if (row == nullptr) return std::string();
    std::string lines;
    for (const ScoredMetric &scored : kScoredMetrics) {
        auto value = row_number(token, *row, scored.metric);
        if (!value) return std::unexpected(value.error());
        const bool violated = *value < 1.0;
        const std::string_view color = violated ? "#ff6b6b" : "#7ed491";
        const std::string_view mark = violated ? "&#10007;" : "&#10003;";
        std::string step_html;
        if (auto step = steps.find(scored.metric); violated && step != steps.end()) {
            const std::string_view source =
                scored.metric == kCollisionMetric ? " <span style=\"color:#7f8ba0\">(shadow env flag)</span>" : "";
            step_html = std::format(" &middot; {}{}", step_link(step->second), source);
        }
        lines += std::format("<div style=\"display:flex;justify-content:space-between;gap:16px\"><span style=\"color:{}\">"
                             "{} {}</span><span style=\"color:{}\">{} <span style=\"color:#7f8ba0\">({})</span>{}</span></div>",
                             color, mark, scored.label, color, python_format_fixed(*value, 2), scored.role, step_html);
    }
    for (const ComfortFailure &failure : comfort) {  // comfort_failures' text
        const std::string step_html = failure.step ? " &middot; " + step_link(*failure.step) : "";
        lines += std::format("<div style=\"color:#ff6b6b;padding-left:14px\">&#8627; {} {}..{} (bound {}){}</div>",
                             failure.metric, python_format_fixed(failure.min, 2), python_format_fixed(failure.max, 2),
                             failure.bound, step_html);
    }
    auto score = row_number(token, *row, kScoreColumn);
    if (!score) return std::unexpected(score.error());
    auto scenario_type = row_scenario_type(token, *row);
    if (!scenario_type) return std::unexpected(scenario_type.error());
    return std::format("{}<summary style=\"cursor:pointer;font-weight:600\">nuPlan score {} &middot; {} &middot; {}</summary>"
                       "{}</details>",
                       kPanelOpen, python_format_fixed(*score, 2), *scenario_type, token, lines);
}

// gallery_metrics: the failure flags under the names the gallery filters on (rate > 0 = flagged)
std::expected<std::vector<std::pair<std::string, double>>, std::string> gallery_metrics(const std::string &token,
                                                                                         const JsonValue *row) {
    if (row == nullptr) return std::vector<std::pair<std::string, double>>{};
    auto collision = row_number(token, *row, "no_ego_at_fault_collisions");
    if (!collision) return std::unexpected(collision.error());
    auto drivable = row_number(token, *row, "drivable_area_compliance");
    if (!drivable) return std::unexpected(drivable.error());
    return std::vector<std::pair<std::string, double>>{
        {"at_fault_collision_rate", 1.0 - *collision}, {"offroad_rate", 1.0 - *drivable}, {"collision_rate", 1.0 - *collision}};
}

struct Job {
    std::string token;
    fs::path source;  // a .replay.zlib, or the page rendered before
    fs::path page;
    const JsonValue *row = nullptr;  // nullptr: the scenario was not scored
};

// render: the page of one scenario; a page it was rendered from under another name goes
std::expected<void, std::string> render(const Job &job, const PageData &data) {
    auto payload = read_replay_source(job.source);
    if (!payload) return std::unexpected(payload.error());
    MetricSteps steps;
    if (auto found = data.violation_steps.find(job.token); found != data.violation_steps.end()) steps = found->second;
    if (job.row != nullptr) {
        auto collision = row_number(job.token, *job.row, kCollisionMetric);
        if (!collision) return std::unexpected(collision.error());
        if (*collision < 1.0) {
            auto step = replay_collision_step(*payload, job.source);
            if (!step) return std::unexpected(step.error());
            if (*step) steps[std::string(kCollisionMetric)] = **step;
        }
    }
    static const std::vector<ComfortFailure> no_failures;
    const auto comfort = data.comfort.find(job.token);
    auto panel = score_panel(job.token, job.row, comfort != data.comfort.end() ? comfort->second : no_failures, steps);
    if (!panel) return std::unexpected(panel.error());
    if (auto written = eval_write_replay_page(job.page.string(), *payload, *panel); !written) {
        return std::unexpected(written.error());
    }
    if (job.source.string().ends_with(kPageSuffix) && job.source != job.page) {
        std::error_code removed;
        if (!fs::remove(job.source, removed)) return std::unexpected(std::format("{}: cannot be removed", job.source.string()));
    }
    return {};
}

}  // namespace

std::string nuplan_page_token(const fs::path &page) {
    const std::string stem = page.stem().string();
    const size_t underscore = stem.rfind('_');
    return underscore == std::string::npos ? stem : stem.substr(underscore + 1);
}

std::expected<NuplanPagesSummary, std::string> nuplan_render_pages(const NuplanPagesOptions &options) {
    const fs::path obs_dir = options.group_dir / kObsHtmlDir;
    const std::map<std::string, fs::path> sources = replay_sources(obs_dir);
    if (sources.empty()) {
        return std::unexpected(std::format("no obs_html/*{} or rendered pages under {}", kReplaySuffix, options.group_dir.string()));
    }
    auto data = read_page_data(obs_dir / kNuplanPageDataFile);
    if (!data) return std::unexpected(data.error());
    auto selected = selected_tokens(*data, options.max_score, options.metrics);
    if (!selected) return std::unexpected(selected.error());
    std::set<std::string> wanted = std::move(*selected);
    wanted.insert(options.tokens.begin(), options.tokens.end());
    std::vector<Job> jobs;
    for (const std::string &token : wanted) {  // sorted(wanted)
        const auto source = sources.find(token);
        if (source == sources.end()) continue;
        const auto row = data->rows.find(token);
        Job job{token, source->second, {}, row != data->rows.end() ? &row->second : nullptr};
        auto name = page_name(token, job.row);
        if (!name) return std::unexpected(name.error());
        job.page = obs_dir / *name;
        jobs.push_back(std::move(job));
    }

    // up to `workers` threads; the error of the first failed job (in job order) is the one reported
    std::vector<std::optional<std::string>> errors(jobs.size());
    std::atomic<size_t> next{0};
    auto work = [&] {
        for (size_t index = next++; index < jobs.size(); index = next++) {
            if (auto rendered = render(jobs[index], *data); !rendered) errors[index] = rendered.error();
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

    std::map<std::string, std::vector<std::pair<std::string, double>>> file_metrics;
    for (const Job &job : jobs) {
        auto metrics = gallery_metrics(job.token, job.row);
        if (!metrics) return std::unexpected(metrics.error());
        file_metrics[job.page.filename().string()] = std::move(*metrics);
    }
    NuplanPagesSummary summary;
    if (options.prune) {
        for (const auto &[token, source] : sources) {
            if (!source.string().ends_with(kReplaySuffix)) continue;
            std::error_code removed;
            if (!fs::remove(source, removed)) return std::unexpected(std::format("{}: cannot be removed", source.string()));
            ++summary.pruned;
        }
    }
    const fs::path index = obs_dir / kGalleryIndex;
    if (!jobs.empty()) {  // build_gallery_index over every page in obs_html
        std::vector<EvalGalleryPage> gallery;
        std::error_code error;
        for (const fs::directory_entry &entry : fs::directory_iterator(obs_dir, error)) {
            const std::string name = entry.path().filename().string();
            if (name == kGalleryIndex || !name.ends_with(kPageSuffix)) continue;
            auto known = file_metrics.find(name);
            gallery.push_back({name, known != file_metrics.end() ? known->second : std::vector<std::pair<std::string, double>>{}});
        }
        if (error) return std::unexpected(std::format("{}: {}", obs_dir.string(), error.message()));
        if (auto written = eval_write_gallery_index(obs_dir.string(), std::move(gallery)); !written) {
            return std::unexpected(written.error());
        }
        summary.gallery = index;
    }
    summary.sources = static_cast<int>(sources.size());
    summary.selected = static_cast<int>(wanted.size());
    summary.pages = static_cast<int>(jobs.size());
    const size_t missing = wanted.size() - jobs.size();
    std::println(options.log, "[render_obs_html] {} replays, {} scenarios selected, {} pages rendered{}{} -> {}", sources.size(),
                 wanted.size(), jobs.size(), missing ? std::format(", {} selected without a replay", missing) : "",
                 summary.pruned ? std::format(", {} replays pruned", summary.pruned) : "", index.string());
    return summary;
}

}  // namespace spc
