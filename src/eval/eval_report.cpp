#include "eval/eval_report.hpp"

#include "base/check.hpp"
#include "io/file_util.hpp"

#include <algorithm>
#include <charconv>
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <optional>
#include <string_view>

namespace spc {

namespace {

// evaluation_utils.py EPISODE_COUNT_KEY / WINDOW_SUM_KEYS (opengigaflow/utils.py).
constexpr std::string_view kEpisodeCountKey = "n";
constexpr std::string_view kDistanceSumKey = "total_distance_travelled_sum";
constexpr std::string_view kInfractionCountKey = "total_infraction_count";
// evaluation_utils.py FAILURE_RENDER_FILTER_COLUMNS (the render filter all_infractions).
constexpr std::string_view kFailureColumns[] = {"collision_rate", "at_fault_collision_rate", "offroad_rate",
                                                "red_light_violation_rate", "stop_sign_violation_rate"};

// A CSV field as pandas' writer quotes it (csv.QUOTE_MINIMAL): only text with a separator, quote or line break.
void append_csv_text(std::string &out, std::string_view text) {
    if (text.find_first_of(",\"\r\n") == std::string_view::npos) {
        out += text;
        return;
    }
    out += '"';
    for (char letter : text) {
        if (letter == '"') out += '"';
        out += letter;
    }
    out += '"';
}

// json.dumps of a key: ASCII text with the escapes Python's encoder uses (ensure_ascii).
void append_json_string(std::string &out, std::string_view text) {
    out += '"';
    for (unsigned char letter : text) {
        switch (letter) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        case '\b': out += "\\b"; break;
        case '\f': out += "\\f"; break;
        default:
            if (letter < 0x20 || letter >= 0x7f) {
                SPC_CHECK(letter < 0x80, "non-ASCII key in an eval summary");
                char escaped[8];
                std::snprintf(escaped, sizeof escaped, "\\u%04x", letter);
                out += escaped;
            } else {
                out += static_cast<char>(letter);
            }
        }
    }
    out += '"';
}

// json.dump of a float: repr, with NaN and Infinity as Python's encoder writes them (allow_nan).
std::string json_float(double value) {
    if (std::isnan(value)) return "NaN";
    if (std::isinf(value)) return value < 0 ? "-Infinity" : "Infinity";
    return python_float_repr(value);
}

bool has_scenario_ids(std::span<const EvalReportRow> rows) {
    for (const EvalReportRow &row : rows) {
        if (!row.scenario_id.empty()) return true;
    }
    return false;
}

int metric_key_count(std::span<const EvalReportRow> rows) {
    SPC_CHECK(!rows.empty(), "an eval report needs at least one episode (the reference writes none then)");
    const int count = rows.front().values.count;
    for (const EvalReportRow &row : rows) SPC_CHECK(row.values.count == count, "episodes with different log keys");
    return count;
}

// A float field of the CSV: repr, and NaN as the empty text pandas writes for a missing value (na_rep).
std::string csv_float(double value) {
    return std::isnan(value) ? std::string() : python_float_repr(value);
}

// One numeric column of the report, as reduce_environment_metrics receives it: the key and the column's values
// without NaN (numeric_metrics[key].dropna().tolist()).
struct NumericColumn {
    std::string key;
    std::vector<double> values;
    bool integer = false;  // an int64 column: numpy sums it exactly
};

// The numeric columns of the DataFrame in its order (map_name and scenario_id are text, seed is left out by
// _build_eval_report).
std::vector<NumericColumn> numeric_columns(std::span<const EvalReportRow> rows) {
    const int key_count = metric_key_count(rows);
    std::vector<NumericColumn> columns;
    for (int key_idx = 0; key_idx < key_count; ++key_idx) {
        NumericColumn column{.key = sim_log_key_name(key_idx), .values = {}, .integer = false};
        for (const EvalReportRow &row : rows) {
            if (!std::isnan(row.values.values[key_idx])) column.values.push_back(row.values.values[key_idx]);
        }
        columns.push_back(std::move(column));
    }
    NumericColumn active{.key = "active_agent_count", .values = {}, .integer = false};
    NumericColumn timestep{.key = "episode_timestep", .values = {}, .integer = false};
    NumericColumn batch{.key = "agents_per_batch", .values = {}, .integer = true};
    for (const EvalReportRow &row : rows) {
        if (!std::isnan(row.active_agent_count)) active.values.push_back(row.active_agent_count);
        if (!std::isnan(row.episode_timestep)) timestep.values.push_back(row.episode_timestep);
        batch.values.push_back(static_cast<double>(row.agents_per_batch));
    }
    columns.push_back(std::move(active));
    columns.push_back(std::move(timestep));
    columns.push_back(std::move(batch));
    return columns;
}

double column_sum(const NumericColumn &column) {
    if (!column.integer) return numpy_pairwise_sum(column.values);
    int64_t sum = 0;  // np.sum of Python ints: an int64 sum, then float()
    for (double value : column.values) sum += static_cast<int64_t>(value);
    return static_cast<double>(sum);
}

}  // namespace

std::string eval_map_name(std::string_view map_path) {
    const size_t slash = map_path.find_last_of('/');
    std::string_view name = slash == std::string_view::npos ? map_path : map_path.substr(slash + 1);
    return std::string(name.substr(0, name.find('.')));
}

std::string python_float_repr(double value) {
    if (std::isnan(value)) return "nan";
    if (std::isinf(value)) return value < 0 ? "-inf" : "inf";
    // the shortest digits that read back to the same double, the closest such if there are several (as Python's
    // dtoa mode 0); to_chars writes them as d[.ddd]e<sign><two or more digits>
    char buffer[64];
    const std::to_chars_result result =
        std::to_chars(buffer, buffer + sizeof buffer, value, std::chars_format::scientific);
    SPC_CHECK(result.ec == std::errc(), "to_chars failed");
    std::string_view text(buffer, static_cast<size_t>(result.ptr - buffer));
    const bool negative = text.starts_with('-');
    if (negative) text.remove_prefix(1);
    const size_t exponent_at = text.find('e');
    SPC_CHECK(exponent_at != std::string_view::npos, "unexpected to_chars output {}", text);
    std::string digits;
    for (char letter : text.substr(0, exponent_at)) {
        if (letter != '.') digits += letter;
    }
    std::string_view exponent_text = text.substr(exponent_at + 1);
    if (exponent_text.starts_with('+')) exponent_text.remove_prefix(1);
    int exponent = 0;
    std::from_chars(exponent_text.data(), exponent_text.data() + exponent_text.size(), exponent);
    // Python's format_float_short, mode 'r': the decimal point sits decpt digits into the digit string
    const int decpt = exponent + 1;
    const int digit_count = static_cast<int>(digits.size());
    std::string out = negative ? "-" : "";
    if (decpt <= -4 || decpt > 16) {
        out += digits[0];
        if (digit_count > 1) {
            out += '.';
            out += digits.substr(1);
        }
        out += exponent < 0 ? "e-" : "e+";
        const int magnitude = std::abs(exponent);
        if (magnitude < 10) out += '0';
        out += std::to_string(magnitude);
    } else if (decpt <= 0) {
        out += "0.";
        out.append(static_cast<size_t>(-decpt), '0');
        out += digits;
    } else if (decpt < digit_count) {
        out += digits.substr(0, static_cast<size_t>(decpt));
        out += '.';
        out += digits.substr(static_cast<size_t>(decpt));
    } else {
        out += digits;
        out.append(static_cast<size_t>(decpt - digit_count), '0');
        out += ".0";
    }
    return out;
}

double numpy_pairwise_sum(std::span<const double> values) {
    const size_t count = values.size();
    if (count < 8) {
        double sum = 0.0;
        for (double value : values) sum += value;
        return sum;
    }
    if (count <= 128) {  // numpy PW_BLOCKSIZE
        double partial[8];
        for (size_t lane = 0; lane < 8; ++lane) partial[lane] = values[lane];
        size_t index = 8;
        for (; index < count - count % 8; index += 8) {
            for (size_t lane = 0; lane < 8; ++lane) partial[lane] += values[index + lane];
        }
        double sum = ((partial[0] + partial[1]) + (partial[2] + partial[3]))
                     + ((partial[4] + partial[5]) + (partial[6] + partial[7]));
        for (; index < count; ++index) sum += values[index];
        return sum;
    }
    size_t half = count / 2;
    half -= half % 8;
    return numpy_pairwise_sum(values.first(half)) + numpy_pairwise_sum(values.subspan(half));
}

namespace {

// The columns of an episode table: episode_metrics.csv, and with the shard and replay columns the failure tables.
struct CsvLayout {
    int key_count = 0;
    bool scenario_ids = false;
    bool shard = false;   // "shard" first
    bool replay = false;  // has_replay and replay_path in front of agents_per_batch
};

void append_csv_header(std::string &out, const CsvLayout &layout) {
    if (layout.shard) out += "shard,";
    out += "map_name,";
    if (layout.scenario_ids) out += "scenario_id,";
    for (int key_idx = 0; key_idx < layout.key_count; ++key_idx) {
        out += sim_log_key_name(key_idx);
        out += ',';
    }
    out += "active_agent_count,episode_timestep,seed,";
    if (layout.replay) out += "has_replay,replay_path,";
    out += "agents_per_batch\n";
}

void append_csv_row(std::string &out, const CsvLayout &layout, const EvalReportRow &row, std::string_view shard,
                    std::string_view replay_path) {
    SPC_CHECK(row.values.count == layout.key_count, "episodes with different log keys");
    if (layout.shard) {
        append_csv_text(out, shard);
        out += ',';
    }
    append_csv_text(out, row.map_name);
    out += ',';
    if (layout.scenario_ids) {
        append_csv_text(out, row.scenario_id);  // empty = the reference's NaN, which to_csv writes as ""
        out += ',';
    }
    for (int key_idx = 0; key_idx < layout.key_count; ++key_idx) {
        out += csv_float(row.values.values[key_idx]);
        out += ',';
    }
    out += csv_float(row.active_agent_count);
    out += ',';
    out += csv_float(row.episode_timestep);
    out += ',';
    out += std::to_string(row.seed);
    out += ',';
    if (layout.replay) {
        out += "1,";
        append_csv_text(out, replay_path);
        out += ',';
    }
    out += std::to_string(row.agents_per_batch);
    out += '\n';
}

}  // namespace

std::string eval_episode_metrics_csv(std::span<const EvalReportRow> rows) {
    const CsvLayout layout{.key_count = metric_key_count(rows), .scenario_ids = has_scenario_ids(rows)};
    std::string out;
    append_csv_header(out, layout);
    for (const EvalReportRow &row : rows) append_csv_row(out, layout, row, {}, {});
    return out;
}

std::string eval_selected_failures_csv(std::span<const EvalShardRow> rows, std::span<const EvalReportRow> columns_of) {
    // pd.concat of the shards' tables: the columns of all of them (a shard with scenario ids gives the column)
    CsvLayout layout{.key_count = metric_key_count(columns_of), .scenario_ids = has_scenario_ids(columns_of),
                     .shard = true};
    std::string out;
    append_csv_header(out, layout);
    for (const EvalShardRow &row : rows) append_csv_row(out, layout, row.row, row.shard, {});
    return out;
}

std::vector<std::pair<std::string, double>> eval_page_metrics(const EvalReportRow &row) {
    std::vector<std::pair<std::string, double>> metrics;
    auto add = [&](std::string_view key, double value) {
        if (std::isfinite(value)) metrics.emplace_back(key, value);
    };
    for (int key_idx = 0; key_idx < row.values.count; ++key_idx) add(sim_log_key_name(key_idx), row.values.values[key_idx]);
    add("active_agent_count", row.active_agent_count);
    add("episode_timestep", row.episode_timestep);
    add("seed", static_cast<double>(row.seed));
    add("has_replay", 1.0);
    add("agents_per_batch", static_cast<double>(row.agents_per_batch));
    return metrics;
}

std::string eval_failure_episodes_csv(std::span<const EvalShardRow> rows) {
    SPC_CHECK(!rows.empty(), "failure_episodes.csv needs at least one re-run (the reference writes none then)");
    CsvLayout layout{.key_count = rows.front().row.values.count, .scenario_ids = false, .shard = true, .replay = true};
    for (const EvalShardRow &row : rows) layout.scenario_ids = layout.scenario_ids || !row.row.scenario_id.empty();
    std::string out;
    append_csv_header(out, layout);
    for (const EvalShardRow &row : rows) append_csv_row(out, layout, row.row, row.shard, row.replay_path);
    return out;
}

std::vector<EvalMetricMean> eval_metric_means(std::span<const EvalReportRow> rows) {
    // reduce_environment_metrics: per numeric column [sum, count]; finalize_environment_metrics: means, "n" summed,
    // the window sums replaced by their totals at the end (avg_distance_per_infraction keeps its place)
    std::vector<NumericColumn> columns = numeric_columns(rows);
    std::vector<EvalMetricMean> means;
    double distance_sum = 0.0, infraction_sum = 0.0, episode_count = 0.0;
    bool have_distance = false, have_infractions = false;
    for (const NumericColumn &column : columns) {
        const double sum = column_sum(column);
        const double count = static_cast<double>(column.values.size());
        if (column.key == kDistanceSumKey) {
            distance_sum = sum;
            have_distance = true;
            continue;
        }
        if (column.key == kInfractionCountKey) {
            infraction_sum = sum;
            have_infractions = true;
            continue;
        }
        if (column.key == kEpisodeCountKey) {
            episode_count = sum;
            means.push_back({column.key, sum});
            continue;
        }
        means.push_back({column.key, sum / std::max(count, 1.0)});
    }
    if (have_distance && have_infractions) {
        auto set = [&](std::string_view key, double value) {
            for (EvalMetricMean &mean : means) {
                if (mean.key == key) {
                    mean.value = value;
                    return;
                }
            }
            means.push_back({std::string(key), value});
        };
        set("total_distance_travelled", distance_sum);
        set("total_infractions", infraction_sum);
        set("distance_per_agent", distance_sum / std::max(episode_count, 1.0));
        set("infractions_per_agent", infraction_sum / std::max(episode_count, 1.0));
        set("avg_distance_per_infraction", distance_sum / std::max(infraction_sum, 1.0));
    }
    return means;
}

std::string eval_summary_json(std::span<const EvalReportRow> rows, int64_t num_scenarios) {
    std::string out = "{\n  \"num_scenarios\": " + std::to_string(num_scenarios) + ",\n  \"num_episodes\": "
                      + std::to_string(rows.size()) + ",\n  \"metrics_mean\": {";
    bool first = true;
    for (const EvalMetricMean &mean : eval_metric_means(rows)) {
        out += first ? "\n    " : ",\n    ";
        first = false;
        append_json_string(out, mean.key);
        out += ": ";
        out += json_float(mean.value);
    }
    out += "\n  }\n}";
    return out;
}

namespace {

// A numeric column of episode_metrics.csv by name: a log key (its index), or one of the episode's other numbers.
enum class ColumnSource { log_key, active_agent_count, episode_timestep, seed, agents_per_batch };
struct NumericColumnRef {
    ColumnSource source = ColumnSource::log_key;
    int key_idx = -1;
};

std::optional<NumericColumnRef> numeric_column(std::string_view name, int log_key_count) {
    for (int key_idx = 0; key_idx < log_key_count; ++key_idx) {
        if (name == sim_log_key_name(key_idx)) return NumericColumnRef{ColumnSource::log_key, key_idx};
    }
    if (name == "active_agent_count") return NumericColumnRef{ColumnSource::active_agent_count};
    if (name == "episode_timestep") return NumericColumnRef{ColumnSource::episode_timestep};
    if (name == "seed") return NumericColumnRef{ColumnSource::seed};
    if (name == "agents_per_batch") return NumericColumnRef{ColumnSource::agents_per_batch};
    return std::nullopt;
}

// rows[column] > 0 of pandas for one row (NaN: false)
bool column_positive(const EvalReportRow &row, const NumericColumnRef &column) {
    switch (column.source) {
    case ColumnSource::log_key:
        return row.values.values[column.key_idx] > 0.0f;
    case ColumnSource::active_agent_count: return row.active_agent_count > 0.0f;
    case ColumnSource::episode_timestep: return row.episode_timestep > 0.0f;
    case ColumnSource::seed: return row.seed > 0;
    case ColumnSource::agents_per_batch: return row.agents_per_batch > 0;
    }
    return false;
}

}  // namespace

std::expected<std::vector<std::string>, std::string> eval_render_filter_columns(std::string_view render_filter,
                                                                               int log_key_count) {
    std::vector<std::string> named;
    size_t start = 0;
    while (start <= render_filter.size()) {
        size_t end = render_filter.find(',', start);
        if (end == std::string_view::npos) end = render_filter.size();
        std::string_view column = render_filter.substr(start, end - start);
        // str.strip(): the whitespace Python strips (ASCII here)
        while (!column.empty() && std::string_view(" \t\n\r\v\f").contains(column.front())) column.remove_prefix(1);
        while (!column.empty() && std::string_view(" \t\n\r\v\f").contains(column.back())) column.remove_suffix(1);
        if (!column.empty()) named.emplace_back(column);
        start = end + 1;
    }
    if (named.empty()) return std::unexpected("eval.render_filter must contain non-empty metric names");
    std::vector<std::string> columns;
    auto add = [&](std::string_view column) {
        if (std::ranges::find(columns, column) == columns.end()) columns.emplace_back(column);
    };
    for (const std::string &column : named) {
        if (column == "all_infractions") {
            for (std::string_view failure_column : kFailureColumns) add(failure_column);
        } else {
            add(column);
        }
    }
    std::string missing;
    for (const std::string &column : columns) {
        if (!numeric_column(column, log_key_count)) missing += (missing.empty() ? "" : ", ") + column;
    }
    if (!missing.empty()) {
        return std::unexpected(std::format("eval.render_filter names columns that episode_metrics.csv has not as "
                                           "numbers: {}", missing));
    }
    return columns;
}

std::vector<EvalReportRow> eval_select_render_rows(std::span<const EvalReportRow> rows,
                                                   std::span<const std::string> columns) {
    if (rows.empty()) return {};
    std::vector<NumericColumnRef> refs;
    for (const std::string &column : columns) {
        const std::optional<NumericColumnRef> ref = numeric_column(column, metric_key_count(rows));
        SPC_CHECK(ref.has_value(), "render filter column {} unknown (eval_render_filter_columns checks it)", column);
        refs.push_back(*ref);
    }
    std::vector<EvalReportRow> selected;
    for (const EvalReportRow &row : rows) {
        if (std::ranges::any_of(refs, [&](const NumericColumnRef &ref) { return column_positive(row, ref); })) {
            selected.push_back(row);
        }
    }
    return selected;
}

namespace {

std::expected<void, std::string> write_file(const std::string &path, std::string_view content) {
    std::expected<AtomicFileWriter, std::string> writer = atomic_file_begin(path);
    if (!writer) return std::unexpected(writer.error());
    if (auto written = write_all(writer->file_descriptor, content.data(), content.size(), path); !written) {
        atomic_file_abort(*writer);
        return std::unexpected(written.error());
    }
    return atomic_file_commit(*writer);
}

}  // namespace

std::expected<void, std::string> eval_create_results_directory(const std::string &directory) {
    std::error_code error;
    if (std::filesystem::exists(directory, error)) return std::unexpected(std::format("{} exists already", directory));
    if (auto created = create_directories(directory + "/details"); !created) return std::unexpected(created.error());
    return {};
}

std::expected<void, std::string> eval_write_results(const std::string &directory, std::span<const EvalReportRow> rows,
                                                    int64_t num_scenarios, const std::string &resolved_yaml,
                                                    const EvalFailureTables *failures) {
    const std::string details = directory + "/details";
    if (!std::filesystem::is_directory(details)) {
        return std::unexpected(std::format("{} is no directory (eval_create_results_directory makes it)", details));
    }
    std::vector<std::pair<std::string, std::string>> files = {
        {details + "/episode_metrics.csv", eval_episode_metrics_csv(rows)},
        {details + "/resolved_benchmark.yaml", resolved_yaml},
    };
    if (failures != nullptr) {
        files.emplace_back(details + "/selected_failures.csv", eval_selected_failures_csv(failures->selected, rows));
        if (!failures->rendered.empty()) {
            files.emplace_back(details + "/failure_episodes.csv", eval_failure_episodes_csv(failures->rendered));
        }
    }
    // the summary last: its presence marks a finished evaluation (tidy_selfplay_eval.py, the wandb report)
    files.emplace_back(directory + "/evaluation_summary.json", eval_summary_json(rows, num_scenarios));
    for (const auto &[path, content] : files) {
        if (auto written = write_file(path, content); !written) return std::unexpected(written.error());
    }
    return {};
}

}  // namespace spc
