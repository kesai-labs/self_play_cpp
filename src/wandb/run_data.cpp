// A run folder's files as wandb stores them; the rules are documented in run_data.hpp.
#include "wandb/run_data.hpp"

#include "base/check.hpp"
#include "config/yaml_subset.hpp"
#include "io/jsonl_writer.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <format>
#include <utility>
#include <vector>

namespace spc {

namespace {

bool is_digit(char character) { return character >= '0' && character <= '9'; }

bool is_one_of(std::string_view text, std::initializer_list<std::string_view> words) {
    return std::find(words.begin(), words.end(), text) != words.end();
}

// The number of leading digits of `text`.
size_t count_digits(std::string_view text) {
    size_t count = 0;
    while (count < text.size() && is_digit(text[count])) ++count;
    return count;
}

// PyYAML's decimal integer: [-+]?(0|[1-9][0-9]*)
bool is_decimal_integer(std::string_view text) {
    if (!text.empty() && (text[0] == '-' || text[0] == '+')) text.remove_prefix(1);
    if (text.empty() || count_digits(text) != text.size()) return false;
    return text == "0" || text[0] != '0';
}

// A decimal number as a whole: digits with an optional point and an optional exponent, for example 0.0005, 20.0,
// 1.0e-08, .5, and also 1e-08 (no point). The value is in `value`. Words (inf, nan) and numbers outside the range
// of a double are not numbers here.
bool is_decimal_number(std::string_view text, double &value) {
    if (text.starts_with('+')) text.remove_prefix(1);  // std::from_chars takes no '+'
    std::string_view digits = text.starts_with('-') ? text.substr(1) : text;
    if (digits.empty() || !(is_digit(digits[0]) || (digits[0] == '.' && digits.size() > 1 && is_digit(digits[1])))) return false;
    auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    return error == std::errc{} && end == text.data() + text.size() && std::isfinite(value);
}

// Digits behind a leading zero: PyYAML reads 0755 as the octal number 493 and 0085 as text.
bool has_leading_zero(std::string_view text) {
    if (!text.empty() && (text[0] == '-' || text[0] == '+')) text.remove_prefix(1);
    return text.size() > 1 && text[0] == '0' && is_digit(text[1]);
}

// A plain scalar that starts like a number and consists only of characters PyYAML's other number forms use
// (octal, hexadecimal, binary, digit groups, base 60) or its dates.
bool looks_like_another_number_form(std::string_view text) {
    if (text.empty()) return false;
    size_t first = (text[0] == '-' || text[0] == '+') ? 1 : 0;
    if (first < text.size() && text[first] == '.') ++first;
    if (first >= text.size() || !is_digit(text[first])) return false;
    return text.find_first_not_of("0123456789abcdefABCDEFxXoO_.:+-TtZz ") == std::string_view::npos;
}

std::expected<JsonValue, std::string> unquoted_double(std::string_view inner) {
    std::string text;
    for (size_t index = 0; index < inner.size(); ++index) {
        char character = inner[index];
        if (character == '\\') {
            if (index + 1 >= inner.size() || (inner[index + 1] != '"' && inner[index + 1] != '\\')) {
                return std::unexpected("a double-quoted value with an escape other than \\\" and \\\\");
            }
            character = inner[++index];
        } else if (character == '"') {
            return std::unexpected("a double-quoted value with a quote inside it");
        }
        text += character;
    }
    return json_string(std::move(text));
}

std::expected<JsonValue, std::string> unquoted_single(std::string_view inner) {
    std::string text;
    for (size_t index = 0; index < inner.size(); ++index) {
        if (inner[index] == '\'') {
            if (index + 1 >= inner.size() || inner[index + 1] != '\'') {
                return std::unexpected("a single-quoted value with a quote inside it");
            }
            ++index;  // '' stands for '
        }
        text += inner[index];
    }
    return json_string(std::move(text));
}

std::expected<std::vector<cfg::YamlEntry>, std::string> entries_of(std::string_view yaml_text) {
    return cfg::parse_yaml_subset(yaml_text, {});
}

std::optional<double> number_member(const JsonValue &object, std::string_view key) {
    const JsonValue *value = json_find(object, key);
    if (value == nullptr) return std::nullopt;
    if (value->kind == JsonKind::integer) return (double) value->integer_value;
    if (value->kind == JsonKind::number) return value->number_value;
    return std::nullopt;
}

}  // namespace

std::expected<JsonValue, std::string> wandb_value_of_yaml_scalar(std::string_view text) {
    if (!text.empty() && (text.front() == '"' || text.front() == '\'')) {
        if (text.size() < 2 || text.back() != text.front()) return std::unexpected("a quoted value that is not closed");
        std::string_view inner = text.substr(1, text.size() - 2);
        return text.front() == '"' ? unquoted_double(inner) : unquoted_single(inner);
    }
    if (text.empty() || is_one_of(text, {"~", "null", "Null", "NULL"})) return json_null();
    if (is_one_of(text, {"true", "True", "TRUE", "yes", "Yes", "YES", "on", "On", "ON"})) return json_bool(true);
    if (is_one_of(text, {"false", "False", "FALSE", "no", "No", "NO", "off", "Off", "OFF"})) return json_bool(false);
    if (is_one_of(text, {".inf", ".Inf", ".INF", "+.inf", "+.Inf", "+.INF"})) return json_string("Infinity");
    if (is_one_of(text, {"-.inf", "-.Inf", "-.INF"})) return json_string("-Infinity");
    if (is_one_of(text, {".nan", ".NaN", ".NAN"})) return json_string("NaN");

    std::string_view unsigned_text = text.starts_with('+') ? text.substr(1) : text;  // from_chars takes no '+'
    if (is_decimal_integer(text)) {
        int64_t value = 0;
        auto [end, error] = std::from_chars(unsigned_text.data(), unsigned_text.data() + unsigned_text.size(), value);
        if (error != std::errc{} || end != unsigned_text.data() + unsigned_text.size()) {
            return std::unexpected(std::format("the integer {} does not fit into 64 bits", text));
        }
        return json_integer(value);
    }
    double number = 0.0;
    if (!has_leading_zero(text) && is_decimal_number(text, number)) return json_number(number);
    if (looks_like_another_number_form(text)) {
        return std::unexpected(std::format(
            "'{}' is a number or date in a form this trainer's config writer does not produce; quote it if it is text", text));
    }
    return json_string(std::string(text));
}

std::expected<std::string, std::string> wandb_config_json_from_yaml(std::string_view yaml_text) {
    std::expected<std::vector<cfg::YamlEntry>, std::string> entries = entries_of(yaml_text);
    if (!entries) return std::unexpected(entries.error());

    // top-level keys in file order; a section collects its keys in an object
    struct TopLevel {
        std::string key;
        bool is_section = false;
        JsonValue value;
    };
    std::vector<TopLevel> top_level;
    for (const cfg::YamlEntry &entry : *entries) {
        std::expected<JsonValue, std::string> value = wandb_value_of_yaml_scalar(entry.value_text);
        if (!value) return std::unexpected(std::format("line {} ({}): {}", entry.line_number, entry.path, value.error()));
        size_t dot = entry.path.find('.');
        std::string key = entry.path.substr(0, dot);
        auto existing = std::find_if(top_level.begin(), top_level.end(), [&](const TopLevel &item) { return item.key == key; });
        if (dot == std::string::npos) {
            if (existing != top_level.end()) {
                return std::unexpected(std::format("line {}: '{}' appears twice", entry.line_number, key));
            }
            top_level.push_back({key, false, std::move(*value)});
            continue;
        }
        if (existing == top_level.end()) {
            top_level.push_back({key, true, json_object()});
            existing = top_level.end() - 1;
        } else if (!existing->is_section) {
            return std::unexpected(std::format("line {}: '{}' is both a value and a section", entry.line_number, key));
        }
        std::string member = entry.path.substr(dot + 1);
        if (json_find(existing->value, member) != nullptr) {
            return std::unexpected(std::format("line {}: '{}' appears twice", entry.line_number, entry.path));
        }
        json_object_set(existing->value, member, std::move(*value));
    }

    JsonValue config = json_object();
    for (TopLevel &item : top_level) {
        JsonValue holder = json_object();
        json_object_set(holder, "value", std::move(item.value));
        json_object_set(config, item.key, std::move(holder));
    }
    return json_write(config);
}

JsonValue wandb_own_settings_entry() {
    JsonValue telemetry = json_object();
    json_object_set(telemetry, "5", json_string("0.31.0"));
    json_object_set(telemetry, "13", json_string("linux-x86_64"));
    JsonValue value = json_object();
    json_object_set(value, "cli_version", json_string("0.31.0"));
    json_object_set(value, "t", std::move(telemetry));
    JsonValue entry = json_object();
    json_object_set(entry, "value", std::move(value));
    return entry;
}

std::expected<std::optional<JsonValue>, std::string> wandb_setting_from_yaml(std::string_view yaml_text,
                                                                             std::string_view path) {
    std::expected<std::vector<cfg::YamlEntry>, std::string> entries = entries_of(yaml_text);
    if (!entries) return std::unexpected(entries.error());
    for (const cfg::YamlEntry &entry : *entries) {
        if (entry.path != path) continue;
        std::expected<JsonValue, std::string> value = wandb_value_of_yaml_scalar(entry.value_text);
        if (!value) return std::unexpected(std::format("line {} ({}): {}", entry.line_number, entry.path, value.error()));
        return std::optional<JsonValue>{std::move(*value)};
    }
    return std::optional<JsonValue>{};
}

std::expected<MetricsRow, std::string> wandb_parse_metrics_line(std::string_view line) {
    std::expected<JsonValue, JsonParseError> parsed = json_parse(line);
    if (!parsed) return std::unexpected(std::format("not JSON ({})", json_format_parse_error(parsed.error())));
    if (parsed->kind != JsonKind::object) return std::unexpected("not a JSON object");
    MetricsRow row;
    bool has_step = false;
    bool has_wall_time = false;
    for (JsonMember &member : parsed->object_members) {
        if (member.key == "step") {
            if (member.value.kind != JsonKind::integer) return std::unexpected("\"step\" is not a whole number");
            row.step = member.value.integer_value;
            has_step = true;
        } else if (member.key == "wall_time") {
            if (member.value.kind == JsonKind::integer) {
                row.wall_time = (double) member.value.integer_value;
            } else if (member.value.kind == JsonKind::number) {
                row.wall_time = member.value.number_value;
            } else {
                return std::unexpected("\"wall_time\" is not a number");
            }
            has_wall_time = true;
        } else if (member.key.starts_with('_')) {
            // _step, _runtime, _timestamp and _wandb are wandb's own; no metric of this trainer starts with '_'
            return std::unexpected(std::format("the name \"{}\" starts with '_', which wandb keeps for itself", member.key));
        } else if (member.value.kind != JsonKind::null) {
            json_object_set(row.metrics, member.key, std::move(member.value));
        }
    }
    if (!has_step) return std::unexpected("no \"step\"");
    if (!has_wall_time) return std::unexpected("no \"wall_time\"");
    return row;
}

double wandb_self_play_steps(const MetricsRow &row) {
    const JsonValue *self_play_steps = json_find(row.metrics, METRICS_SELF_PLAY_STEPS_KEY);
    if (self_play_steps && self_play_steps->kind == JsonKind::integer) return (double) self_play_steps->integer_value;
    if (self_play_steps && self_play_steps->kind == JsonKind::number) return self_play_steps->number_value;
    return (double) row.step;
}

double wandb_runtime_advance(WandbRuntimeClock &clock, const MetricsRow &row) {
    constexpr double shortest_gap_seconds = 120.0;
    constexpr double gap_factor = 5.0;
    constexpr int intervals_for_a_median = 5;

    // the time the trainer measured for this epoch itself, when the line has it
    std::optional<double> own_epoch_seconds;
    std::optional<double> rollout_seconds = number_member(row.metrics, "profile/rollout_seconds");
    std::optional<double> update_seconds = number_member(row.metrics, "profile/update_seconds");
    if (rollout_seconds && update_seconds && *rollout_seconds >= 0.0 && *update_seconds >= 0.0) {
        own_epoch_seconds = *rollout_seconds + *update_seconds;
    }
    std::optional<double> median_interval;
    if (clock.interval_count >= intervals_for_a_median) {
        std::array<double, 21> sorted = clock.intervals;
        std::sort(sorted.begin(), sorted.begin() + clock.interval_count);
        median_interval = sorted[(size_t) clock.interval_count / 2];
    }

    double counted_seconds = 0.0;
    if (!clock.has_previous_line) {
        counted_seconds = own_epoch_seconds.value_or(0.0);
    } else {
        double interval = row.wall_time - clock.previous_wall_time;
        double usual_interval = median_interval ? *median_interval : own_epoch_seconds.value_or(0.0);
        bool new_job = interval < 0.0 || interval > std::max(shortest_gap_seconds, gap_factor * usual_interval);
        if (new_job) {
            counted_seconds = own_epoch_seconds ? *own_epoch_seconds : median_interval.value_or(0.0);
        } else {
            counted_seconds = interval;
            clock.intervals[(size_t) clock.next_interval] = interval;
            clock.next_interval = (clock.next_interval + 1) % (int) clock.intervals.size();
            clock.interval_count = std::min(clock.interval_count + 1, (int) clock.intervals.size());
        }
    }
    clock.runtime_seconds += counted_seconds;
    clock.previous_wall_time = row.wall_time;
    clock.has_previous_line = true;
    return clock.runtime_seconds;
}

std::string wandb_history_line(const MetricsRow &row, double runtime_seconds) {
    SPC_CHECK(row.metrics.kind == JsonKind::object, "the metrics of a row are an object");
    JsonValue line = row.metrics;
    json_object_set(line, "_step", json_integer(row.step));
    json_object_set(line, "_runtime", json_number(runtime_seconds));
    json_object_set(line, "_timestamp", json_number(row.wall_time));
    return json_write(line);
}

void wandb_summary_update(JsonValue &summary, const MetricsRow &row, double runtime_seconds) {
    SPC_CHECK(summary.kind == JsonKind::object, "a summary is an object");
    for (const JsonMember &member : row.metrics.object_members) json_object_set(summary, member.key, member.value);
    json_object_set(summary, "_step", json_integer(row.step));
    json_object_set(summary, "_runtime", json_number(runtime_seconds));
    json_object_set(summary, "_timestamp", json_number(row.wall_time));
    JsonValue wandb_own = json_object();
    json_object_set(wandb_own, "runtime", json_integer((int64_t) runtime_seconds));
    json_object_set(summary, "_wandb", std::move(wandb_own));
}

}  // namespace spc
