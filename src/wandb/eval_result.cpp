// Reading evaluation results the way the reference's Python report reads them; the rules are in eval_result.hpp,
// the Python this mirrors is the reference's opengigaflow/ocean/evaluation_utils/eval_wandb_report.py.
#include "wandb/eval_result.hpp"

#include "base/check.hpp"
#include "io/file_util.hpp"
#include "io/python_text.hpp"
#include "wandb/run_data.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <limits>
#include <system_error>
#include <utility>

#include <fcntl.h>
#include <unistd.h>

namespace spc {

namespace {

// Sorted by name, as the Python report's command line lists them (sorted(HEADLINE_METRIC_KEYS)).
constexpr std::array<WandbEvalTypeInfo, 8> eval_types = {{
    {WandbEvalType::alpasim, "alpasim", "final_eval/alpasim_score"},
    {WandbEvalType::longest6_v1, "longest6_v1", "final_eval/longest6_v1_DS"},
    {WandbEvalType::longest6_v2, "longest6_v2", "final_eval/longest6_v2_DS"},
    {WandbEvalType::nuplan_nonreactive, "nuplan_nonreactive", "final_eval/nuplan_nonreactive_CLS"},
    {WandbEvalType::nuplan_reactive, "nuplan_reactive", "final_eval/nuplan_reactive_CLS"},
    {WandbEvalType::selfplay, "selfplay", "final_eval/selfplay_km_per_infraction"},
    {WandbEvalType::town13_1_0, "town13_1_0", "final_eval/town13_1_0_DS"},
    {WandbEvalType::town13_val, "town13_val", "final_eval/town13_val_DS"},
}};

constexpr std::string_view longest6_driving_score_row = "Avg. driving score";
constexpr double longest6_driving_score_tolerance = 0.01;
constexpr std::string_view longest6_routes_dir_name = "routes";
constexpr std::string_view longest6_record_suffix = ".result.json";
constexpr std::string_view nuplan_score_column = "CLS";
constexpr std::string_view nuplan_scenarios_file_name = "scenarios.csv";
constexpr std::string_view alpasim_score_line_prefix = "official_score ";
constexpr std::string_view alpasim_at_fault_row_name = "avg_dist_between_incidents_at_fault";
constexpr double meters_per_km = 1000.0;
constexpr size_t max_result_file_bytes = size_t{256} << 20;  // result files are small; this only stops a wrong file

bool is_digit(char character) { return character >= '0' && character <= '9'; }

size_t count_leading(std::string_view text, bool (*predicate)(char)) {
    size_t count = 0;
    while (count < text.size() && predicate(text[count])) ++count;
    return count;
}

bool is_not_python_space(char character) { return !python_is_space(character); }

// The whole file, or why it cannot be read.
std::expected<std::string, std::string> read_text_file(const std::string &path) {
    int file_descriptor = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (file_descriptor < 0) return std::unexpected(std::format("{} cannot be read: {}", path, errno_message(errno)));
    std::string text;
    char buffer[65536];
    for (;;) {
        ssize_t count = ::read(file_descriptor, buffer, sizeof buffer);
        if (count < 0 && errno == EINTR) continue;
        if (count < 0) {
            int error_number = errno;
            ::close(file_descriptor);
            return std::unexpected(std::format("{} cannot be read: {}", path, errno_message(error_number)));
        }
        if (count == 0) break;
        if (text.size() + (size_t) count > max_result_file_bytes) {
            ::close(file_descriptor);
            return std::unexpected(std::format("{} is larger than {} bytes: not a result file", path, max_result_file_bytes));
        }
        text.append(buffer, (size_t) count);
    }
    ::close(file_descriptor);
    return text;
}

// The lines of a text as Python's iteration over a file in text mode gives them (universal newlines: \n, \r\n and
// \r end a line), without their line ends. A line end at the very end makes no empty last line.
std::vector<std::string_view> python_text_lines(std::string_view text) {
    std::vector<std::string_view> lines;
    size_t begin = 0;
    for (size_t index = 0; index < text.size(); ++index) {
        if (text[index] != '\n' && text[index] != '\r') continue;
        lines.push_back(text.substr(begin, index - begin));
        if (text[index] == '\r' && index + 1 < text.size() && text[index + 1] == '\n') ++index;
        begin = index + 1;
    }
    if (begin < text.size()) lines.push_back(text.substr(begin));
    return lines;
}

// str() of a value json.loads gave, for messages: 5, 5.0, nan, text as it is, None, True.
std::string python_value_text(const JsonValue *value) {
    if (value == nullptr) return "None";
    switch (value->kind) {
        case JsonKind::null: return "None";
        case JsonKind::boolean: return value->boolean_value ? "True" : "False";
        case JsonKind::integer: return std::to_string(value->integer_value);
        case JsonKind::number: return wandb_number_text(value->number_value);
        case JsonKind::string: return value->string_value;
        case JsonKind::array:
        case JsonKind::object: return json_write(*value);
    }
    return "?";
}

// `left == right` of Python for two values json.loads gave: numbers (and booleans) by value, everything else
// structurally (dicts in any order).
bool python_values_equal(const JsonValue &left, const JsonValue &right) {
    auto is_numeric = [](const JsonValue &value) {
        return value.kind == JsonKind::integer || value.kind == JsonKind::number || value.kind == JsonKind::boolean;
    };
    if (is_numeric(left) && is_numeric(right)) {
        if (left.kind == JsonKind::integer && right.kind == JsonKind::integer) return left.integer_value == right.integer_value;
        return python_float_of(left).value() == python_float_of(right).value();
    }
    return wandb_python_dumps_equal(left, right);
}

// The file of `path` as Python's json.load reads it.
std::expected<JsonValue, std::string> read_python_json_file(const std::string &path) {
    std::expected<std::string, std::string> text = read_text_file(path);
    if (!text) return std::unexpected(text.error());
    std::expected<JsonValue, std::string> parsed = python_json_parse(*text);
    if (!parsed) return std::unexpected(std::format("{} is not JSON: {}", path, parsed.error()));
    return parsed;
}

// A member of an object, or nullptr when `object` is not an object or has no such member.
const JsonValue *member_of(const JsonValue *object, std::string_view key) {
    if (object == nullptr || object->kind != JsonKind::object) return nullptr;
    return json_find(*object, key);
}

// The first line of a file as Python's readline().strip() gives it.
std::string_view python_first_line_stripped(std::string_view text) {
    std::vector<std::string_view> lines = python_text_lines(text);
    return lines.empty() ? std::string_view{} : python_strip(lines.front());
}

// fullmatch of r"official_score (\S+)\s+scenes (\d+)\s+failed (\d+)" (the Python report's score line pattern).
struct AlpasimScoreLine {
    std::string_view score;
    std::string_view scenes;
    std::string_view failed;
};
std::optional<AlpasimScoreLine> match_alpasim_score_line(std::string_view line) {
    AlpasimScoreLine parts;
    if (!line.starts_with(alpasim_score_line_prefix)) return std::nullopt;
    line.remove_prefix(alpasim_score_line_prefix.size());
    size_t length = count_leading(line, is_not_python_space);
    if (length == 0) return std::nullopt;
    parts.score = line.substr(0, length);
    line.remove_prefix(length);
    length = count_leading(line, python_is_space);
    if (length == 0) return std::nullopt;
    line.remove_prefix(length);
    if (!line.starts_with("scenes ")) return std::nullopt;
    line.remove_prefix(7);
    length = count_leading(line, is_digit);
    if (length == 0) return std::nullopt;
    parts.scenes = line.substr(0, length);
    line.remove_prefix(length);
    length = count_leading(line, python_is_space);
    if (length == 0) return std::nullopt;
    line.remove_prefix(length);
    if (!line.starts_with("failed ")) return std::nullopt;
    line.remove_prefix(7);
    length = count_leading(line, is_digit);
    if (length == 0 || length != line.size()) return std::nullopt;
    parts.failed = line;
    return parts;
}

// fullmatch of r"avg_dist_between_incidents_at_fault\s+(?:(\S+) km|n/a)\s.*". No match: std::nullopt; a match:
// the km text, or an empty optional for "n/a".
std::optional<std::optional<std::string_view>> match_alpasim_at_fault_row(std::string_view line) {
    if (!line.starts_with(alpasim_at_fault_row_name)) return std::nullopt;
    line.remove_prefix(alpasim_at_fault_row_name.size());
    size_t spaces = count_leading(line, python_is_space);
    if (spaces == 0) return std::nullopt;
    line.remove_prefix(spaces);  // \S+ cannot start inside the spaces, so \s+ takes all of them
    size_t token = count_leading(line, is_not_python_space);
    std::string_view after_token = line.substr(token);
    if (token > 0 && after_token.starts_with(" km") && after_token.size() > 3 && python_is_space(after_token[3])) {
        return std::optional<std::string_view>{line.substr(0, token)};
    }
    if (line.starts_with("n/a") && line.size() > 3 && python_is_space(line[3])) return std::optional<std::string_view>{};
    return std::nullopt;
}

// int() of a run of ASCII digits; std::nullopt when it does not fit into 64 bits.
std::optional<int64_t> digits_value(std::string_view digits) {
    int64_t value = 0;
    auto [end, error] = std::from_chars(digits.data(), digits.data() + digits.size(), value);
    if (error != std::errc{} || end != digits.data() + digits.size()) return std::nullopt;
    return value;
}

// Python's csv.DictReader: the first row names the columns, the other rows that are not empty are the records.
struct CsvTable {
    std::vector<std::string> header;
    std::vector<std::vector<std::string>> records;
};
CsvTable python_dict_reader(std::string_view text) {
    CsvTable table;
    std::vector<std::vector<std::string>> rows = python_csv_rows(text);
    for (size_t index = 0; index < rows.size(); ++index) {
        if (index == 0) {
            table.header = std::move(rows[0]);
        } else if (!rows[index].empty()) {
            table.records.push_back(std::move(rows[index]));
        }
    }
    return table;
}

// ---- the run's config.yaml

struct TopLevelEntry {
    std::string key;
    std::string value_text;  // as written, comment and surrounding blanks removed
};

// Cuts a trailing comment: a '#' at the start or after a blank, outside quotes.
std::string_view without_yaml_comment(std::string_view text) {
    char open_quote = 0;
    for (size_t index = 0; index < text.size(); ++index) {
        char character = text[index];
        if (open_quote != 0) {
            if (character == '\\' && open_quote == '"') {
                ++index;
            } else if (character == open_quote) {
                open_quote = 0;
            }
        } else if (character == '"' || character == '\'') {
            open_quote = character;
        } else if (character == '#' && (index == 0 || text[index - 1] == ' ' || text[index - 1] == '\t')) {
            return text.substr(0, index);
        }
    }
    return text;
}

// The top-level entries "key: value" of a YAML mapping, in file order. Nested content (indented lines) is not looked
// at, so a config with lists or deeper sections (the reference trainer's yaml.dump) reads as well. Error: the top
// level is not a mapping (a list, a lone scalar, nothing at all).
std::expected<std::vector<TopLevelEntry>, std::string> yaml_top_level_entries(std::string_view text) {
    std::vector<TopLevelEntry> entries;
    for (std::string_view line : python_text_lines(text)) {
        if (line.empty() || line[0] == ' ' || line[0] == '\t' || line[0] == '#' || line[0] == '%') continue;
        if (line == "---" || line.starts_with("--- ") || line == "..." || line.starts_with("... ")) continue;
        std::string_view body = without_yaml_comment(line);
        while (!body.empty() && (body.back() == ' ' || body.back() == '\t')) body.remove_suffix(1);
        if (body.empty()) continue;
        if (body == "-" || body.starts_with("- ")) {
            // an item of the list the entry before holds: yaml.dump writes them at the entry's own indentation
            if (entries.empty()) return std::unexpected(std::format("its top level is a list (\"{}\")", line));
            continue;
        }
        size_t colon = body.find(':');
        while (colon != std::string_view::npos && colon + 1 < body.size() && body[colon + 1] != ' ' && body[colon + 1] != '\t') {
            colon = body.find(':', colon + 1);  // a colon inside a plain key, for example a URL
        }
        if (colon == std::string_view::npos || colon == 0) {
            return std::unexpected(std::format("its top level is not a mapping (\"{}\")", line));
        }
        std::string_view value = body.substr(colon + 1);
        while (!value.empty() && (value.front() == ' ' || value.front() == '\t')) value.remove_prefix(1);
        std::string_view key = body.substr(0, colon);
        while (!key.empty() && (key.back() == ' ' || key.back() == '\t')) key.remove_suffix(1);
        entries.push_back({std::string(key), std::string(value)});
    }
    if (entries.empty()) return std::unexpected("it holds no mapping");
    return entries;
}

}  // namespace

// ---- evaluation types

std::span<const WandbEvalTypeInfo> wandb_eval_types() { return eval_types; }

std::optional<WandbEvalType> wandb_eval_type_of(std::string_view name) {
    for (const WandbEvalTypeInfo &info : eval_types) {
        if (info.name == name) return info.type;
    }
    return std::nullopt;
}

const WandbEvalTypeInfo &wandb_eval_type_info(WandbEvalType type) {
    for (const WandbEvalTypeInfo &info : eval_types) {
        if (info.type == type) return info;
    }
    fatal("unknown evaluation type {}", (int) type);
}

// ---- Python's readings of text

bool wandb_python_dumps_equal(const JsonValue &left, const JsonValue &right) {
    if (left.kind != right.kind) return false;
    switch (left.kind) {
        case JsonKind::null: return true;
        case JsonKind::boolean: return left.boolean_value == right.boolean_value;
        case JsonKind::integer: return left.integer_value == right.integer_value;
        case JsonKind::number: return std::bit_cast<uint64_t>(left.number_value) == std::bit_cast<uint64_t>(right.number_value);
        case JsonKind::string: return left.string_value == right.string_value;
        case JsonKind::array:
            if (left.array_items.size() != right.array_items.size()) return false;
            for (size_t index = 0; index < left.array_items.size(); ++index) {
                if (!wandb_python_dumps_equal(left.array_items[index], right.array_items[index])) return false;
            }
            return true;
        case JsonKind::object:
            if (left.object_members.size() != right.object_members.size()) return false;
            for (const JsonMember &member : left.object_members) {
                const JsonValue *other = json_find(right, member.key);
                if (other == nullptr || !wandb_python_dumps_equal(member.value, *other)) return false;
            }
            return true;
    }
    return false;
}

std::string wandb_number_text(double value) {
    if (std::isnan(value)) return "nan";
    if (std::isinf(value)) return value < 0 ? "-inf" : "inf";
    std::string text;
    json_write_double_to(text, value);
    return text;
}

// ---- the readers

std::vector<std::string> wandb_longest6_route_record_paths(const std::string &results_csv_path) {
    namespace fs = std::filesystem;
    fs::path folder = fs::path(results_csv_path).parent_path();
    // a file (or a link to one) whose name ends with the suffix and does not start with '.' (the suffixes start with
    // '.', so the name has more than the suffix)
    auto is_visible_file_ending_in = [](const fs::directory_entry &entry, std::string_view suffix) {
        std::string name = entry.path().filename().string();
        std::error_code error;
        return !name.starts_with('.') && name.ends_with(suffix) && entry.is_regular_file(error);
    };
    std::vector<std::string> paths;
    std::error_code error;
    fs::path routes = folder / longest6_routes_dir_name;
    for (fs::directory_iterator iterator(routes, error), end; !error && iterator != end; iterator.increment(error)) {
        if (is_visible_file_ending_in(*iterator, longest6_record_suffix)) paths.push_back((routes / iterator->path().filename()).string());
    }
    if (paths.empty()) {
        // every *.json of the folder's tree, hidden folders left out, as glob("<folder>/**/*.json", recursive=True)
        error.clear();
        fs::path start = folder.empty() ? fs::path(".") : folder;
        fs::recursive_directory_iterator iterator(start, fs::directory_options::skip_permission_denied, error);
        for (fs::recursive_directory_iterator end; !error && iterator != end; iterator.increment(error)) {
            std::string name = iterator->path().filename().string();
            std::error_code type_error;
            if (iterator->is_directory(type_error) && name.starts_with('.')) {
                iterator.disable_recursion_pending();
                continue;
            }
            if (is_visible_file_ending_in(*iterator, ".json")) {
                paths.push_back(folder.empty() ? iterator->path().lexically_relative(".").string() : iterator->path().string());
            }
        }
    }
    std::sort(paths.begin(), paths.end());
    return paths;
}

std::expected<double, std::string> wandb_read_longest6_driving_score(const std::string &results_csv_path,
                                                                   int64_t expected_route_run_count) {
    std::expected<std::string, std::string> text = read_text_file(results_csv_path);
    if (!text) return std::unexpected(text.error());
    std::vector<std::string> driving_scores;
    for (const std::vector<std::string> &row : python_csv_rows(*text)) {
        if (row.size() >= 2 && row[0] == longest6_driving_score_row) driving_scores.push_back(row[1]);
    }
    if (driving_scores.size() != 1) {
        return std::unexpected(std::format("{} must hold exactly one '{}' row", results_csv_path, longest6_driving_score_row));
    }
    std::optional<double> driving_score = python_float(driving_scores[0]);
    if (!driving_score) {
        return std::unexpected(std::format("{}: the '{}' is not a number: '{}'", results_csv_path, longest6_driving_score_row,
                                           driving_scores[0]));
    }

    std::vector<double> route_scores;
    for (const std::string &record_path : wandb_longest6_route_record_paths(results_csv_path)) {
        std::expected<JsonValue, std::string> record_file = read_python_json_file(record_path);
        if (!record_file) return std::unexpected(record_file.error());
        const JsonValue *records = member_of(member_of(&*record_file, "_checkpoint"), "records");
        if (records == nullptr || records->kind != JsonKind::array) {
            return std::unexpected(std::format("{} is not a route record: it has no _checkpoint.records list", record_path));
        }
        for (const JsonValue &record : records->array_items) {
            const JsonValue *score = member_of(member_of(&record, "scores"), "score_composed");
            std::optional<double> value = score != nullptr ? python_float_of(*score) : std::nullopt;
            if (!value) return std::unexpected(std::format("{}: a route record has no number scores.score_composed", record_path));
            route_scores.push_back(*value);
        }
    }
    if ((int64_t) route_scores.size() != expected_route_run_count) {
        return std::unexpected(std::format("incomplete longest6 eval: {} of {} route runs have a record next to {}",
                                           route_scores.size(), expected_route_run_count, results_csv_path));
    }
    if (route_scores.empty()) return std::unexpected(std::format("no route record next to {}", results_csv_path));
    double score_sum = 0.0;
    for (double score : route_scores) score_sum += score;  // in order, as Python's sum()
    double mean_route_score = score_sum / (double) route_scores.size();
    if (std::fabs(*driving_score - mean_route_score) > longest6_driving_score_tolerance) {
        return std::unexpected(std::format("{} is stale: its driving score {} is not the mean {} of the route records next to it",
                                           results_csv_path, wandb_number_text(*driving_score), wandb_number_text(mean_route_score)));
    }
    return *driving_score;
}

std::expected<double, std::string> wandb_read_nuplan_closed_loop_score(const std::string &overview_csv_path,
                                                                     int64_t expected_scenario_count) {
    std::expected<std::string, std::string> overview_text = read_text_file(overview_csv_path);
    if (!overview_text) return std::unexpected(overview_text.error());
    CsvTable overview = python_dict_reader(*overview_text);
    // dict(zip(header, row)): the last column of that name gives the value
    auto score_column = std::find(overview.header.rbegin(), overview.header.rend(), nuplan_score_column);
    if (overview.records.size() != 1 || score_column == overview.header.rend()) {
        return std::unexpected(std::format("{} must hold exactly one row with a {} column", overview_csv_path, nuplan_score_column));
    }

    std::string scenarios_csv_path =
        (std::filesystem::path(overview_csv_path).parent_path() / nuplan_scenarios_file_name).string();
    std::expected<std::string, std::string> scenarios_text = read_text_file(scenarios_csv_path);
    if (!scenarios_text) return std::unexpected(scenarios_text.error());
    int64_t scenario_count = (int64_t) python_dict_reader(*scenarios_text).records.size();
    if (scenario_count != expected_scenario_count) {
        return std::unexpected(std::format("incomplete nuPlan eval: {} of {} scenarios scored in {}", scenario_count,
                                           expected_scenario_count, scenarios_csv_path));
    }

    size_t column = (size_t) (overview.header.rend() - score_column - 1);
    const std::vector<std::string> &record = overview.records.front();
    std::optional<double> score = column < record.size() ? python_float(record[column]) : std::nullopt;
    if (!score) {
        return std::unexpected(std::format("{}: the {} value is not a number: '{}'", overview_csv_path, nuplan_score_column,
                                           column < record.size() ? record[column] : std::string("(none)")));
    }
    return *score;
}

std::expected<double, std::string> wandb_read_selfplay_km_per_infraction(const std::string &summary_json_path) {
    std::expected<JsonValue, std::string> summary = read_python_json_file(summary_json_path);
    if (!summary) return std::unexpected(summary.error());
    const JsonValue *episodes = member_of(&*summary, "num_episodes");
    const JsonValue *scenarios = member_of(&*summary, "num_scenarios");
    if (episodes == nullptr || scenarios == nullptr) {
        return std::unexpected(std::format("{} has no {}", summary_json_path, episodes == nullptr ? "num_episodes" : "num_scenarios"));
    }
    if (!python_values_equal(*episodes, *scenarios)) {
        return std::unexpected(std::format("incomplete self-play eval: {} of {} scenarios finished in {}", python_value_text(episodes),
                                           python_value_text(scenarios), summary_json_path));
    }
    const JsonValue *distance = member_of(member_of(&*summary, "metrics_mean"), "avg_distance_per_infraction");
    std::optional<double> meters = distance != nullptr ? python_float_of(*distance) : std::nullopt;
    if (!meters) {
        return std::unexpected(std::format("{} has no number metrics_mean.avg_distance_per_infraction", summary_json_path));
    }
    return *meters / meters_per_km;
}

std::expected<double, std::string> wandb_read_alpasim_score(const std::string &results_txt_path, int64_t expected_scene_count) {
    std::expected<std::string, std::string> text = read_text_file(results_txt_path);
    if (!text) return std::unexpected(text.error());
    std::string_view score_line = python_first_line_stripped(*text);
    std::optional<AlpasimScoreLine> parts = match_alpasim_score_line(score_line);
    if (!parts) return std::unexpected(std::format("{} holds no official score: '{}'", results_txt_path, score_line));
    std::optional<int64_t> scored_scene_count = digits_value(parts->scenes);
    std::optional<int64_t> failed_scene_count = digits_value(parts->failed);
    if (!scored_scene_count || !failed_scene_count || *scored_scene_count != expected_scene_count || *failed_scene_count != 0) {
        // int() of the digits, as Python prints them (a count beyond 64 bits as it is written)
        auto count_text = [](std::optional<int64_t> count, std::string_view digits) {
            return count ? std::to_string(*count) : std::string(digits);
        };
        return std::unexpected(std::format("incomplete AlpaSim eval: {} of {} scenes scored, {} failed in {}",
                                           count_text(scored_scene_count, parts->scenes), expected_scene_count,
                                           count_text(failed_scene_count, parts->failed), results_txt_path));
    }
    std::optional<double> score = python_float(parts->score);
    if (!score) return std::unexpected(std::format("{} holds an official score that is not a number: '{}'", results_txt_path, parts->score));
    return *score;
}

std::expected<std::optional<double>, std::string> wandb_read_alpasim_at_fault_km(const std::string &results_txt_path) {
    std::expected<std::string, std::string> text = read_text_file(results_txt_path);
    if (!text) return std::unexpected(text.error());
    std::vector<std::optional<std::string_view>> matches;
    for (std::string_view line : python_text_lines(*text)) {
        if (std::optional<std::optional<std::string_view>> match = match_alpasim_at_fault_row(python_strip(line))) {
            matches.push_back(*match);
        }
    }
    if (matches.size() != 1) {
        return std::unexpected(std::format("{} must hold exactly one '{}' row", results_txt_path, alpasim_at_fault_row_name));
    }
    if (!matches.front()) return std::optional<double>{};
    std::string_view km_text = *matches.front();
    std::optional<double> km_per_at_fault_incident = python_float(km_text);
    if (!km_per_at_fault_incident || !std::isfinite(*km_per_at_fault_incident) || *km_per_at_fault_incident <= 0.0) {
        return std::unexpected(std::format("{} holds an unusable '{}' value: {}", results_txt_path, alpasim_at_fault_row_name, km_text));
    }
    return std::optional<double>{*km_per_at_fault_incident};
}

std::expected<WandbEvalResult, std::string> wandb_read_eval_result(WandbEvalType type, const std::string &result_path,
                                                                 std::optional<int64_t> expected_episode_count) {
    const WandbEvalTypeInfo &info = wandb_eval_type_info(type);
    std::error_code error;
    if (!std::filesystem::is_regular_file(result_path, error)) return std::unexpected(std::format("missing result file {}", result_path));
    if (type != WandbEvalType::selfplay && !expected_episode_count) {
        return std::unexpected(std::format("{} needs the benchmark's episode count to tell a complete eval from a subset", info.name));
    }
    std::expected<double, std::string> headline = std::unexpected(std::string("not read"));
    switch (type) {
        case WandbEvalType::selfplay: headline = wandb_read_selfplay_km_per_infraction(result_path); break;
        case WandbEvalType::alpasim: headline = wandb_read_alpasim_score(result_path, *expected_episode_count); break;
        case WandbEvalType::nuplan_reactive:
        case WandbEvalType::nuplan_nonreactive:
            headline = wandb_read_nuplan_closed_loop_score(result_path, *expected_episode_count);
            break;
        case WandbEvalType::longest6_v1:
        case WandbEvalType::longest6_v2:
        case WandbEvalType::town13_val:
        case WandbEvalType::town13_1_0:
            headline = wandb_read_longest6_driving_score(result_path, *expected_episode_count);
            break;
    }
    if (!headline) return std::unexpected(headline.error());
    if (!std::isfinite(*headline)) {
        return std::unexpected(std::format("{} holds a non-finite {} headline value: {}", result_path, info.name, wandb_number_text(*headline)));
    }
    WandbEvalResult result;
    result.metrics.push_back({std::string(info.headline_key), *headline});
    if (type == WandbEvalType::alpasim) {
        std::expected<std::optional<double>, std::string> at_fault = wandb_read_alpasim_at_fault_km(result_path);
        if (!at_fault) return std::unexpected(at_fault.error());
        if (*at_fault) {
            result.metrics.push_back({std::string(wandb_alpasim_at_fault_key), **at_fault});
        } else {
            result.notes.push_back(std::format("{}: no at-fault incident, {} is not reported", result_path, wandb_alpasim_at_fault_key));
        }
    }
    return result;
}

// ---- the run a result belongs to

std::expected<WandbEvalRun, std::string> wandb_eval_run_of_config(std::string_view config_text, std::string_view config_path,
                                                                std::optional<std::string> project_override) {
    std::expected<std::vector<TopLevelEntry>, std::string> entries = yaml_top_level_entries(config_text);
    if (!entries) return std::unexpected(std::format("run config {} must be a mapping: {}", config_path, entries.error()));
    WandbEvalRun run;
    for (std::string_view key : {std::string_view("run_name"), std::string_view("wandb_project")}) {
        // PyYAML keeps the last of two entries with one key
        auto entry = std::find_if(entries->rbegin(), entries->rend(), [&](const TopLevelEntry &item) { return item.key == key; });
        std::optional<std::string> text;
        if (entry != entries->rend() && !entry->value_text.empty() &&
            std::string_view("|>[{&*!").find(entry->value_text.front()) == std::string_view::npos) {
            std::expected<JsonValue, std::string> value = wandb_value_of_yaml_scalar(entry->value_text);
            if (value && value->kind == JsonKind::string && !python_strip(value->string_value).empty()) text = value->string_value;
        }
        if (!text) {
            return std::unexpected(std::format("run config {} is missing a usable {}; cannot attach eval results to the training run",
                                               config_path, key));
        }
        (key == "run_name" ? run.run_name : run.project) = std::move(*text);
    }
    if (project_override) {
        std::string_view override_text = python_strip(*project_override);
        if (!override_text.empty()) run.project = std::string(override_text);
    }
    return run;
}

std::expected<WandbEvalRun, std::string> wandb_read_eval_run(const std::string &run_dir, std::optional<std::string> project_override) {
    std::string config_path = (std::filesystem::path(run_dir) / "config.yaml").string();
    std::error_code error;
    if (!std::filesystem::is_regular_file(config_path, error)) return std::unexpected(std::format("missing run config {}", config_path));
    std::expected<std::string, std::string> text = read_text_file(config_path);
    if (!text) return std::unexpected(text.error());
    return wandb_eval_run_of_config(*text, config_path, std::move(project_override));
}

std::string wandb_eval_result_source(const std::string &result_path, const std::string &run_dir) {
    namespace fs = std::filesystem;
    auto absolute_normal = [](const std::string &path) {
        std::error_code error;
        fs::path normal = fs::absolute(path, error).lexically_normal();
        // "/a/b/" as Python's abspath gives it: "/a/b"
        if (normal.has_relative_path() && normal.filename().empty()) normal = normal.parent_path();
        return normal;
    };
    std::string relative = absolute_normal(result_path).lexically_relative(absolute_normal(run_dir)).string();
    return relative.empty() ? "." : relative;
}

}  // namespace spc
