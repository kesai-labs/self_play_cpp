#include "config/yaml_subset.hpp"

#include <algorithm>
#include <format>

namespace spc::cfg {

namespace {

struct Line {
    int number;             // 1-based
    int indent;             // leading spaces
    std::string_view body;  // without indentation, comment and trailing spaces; never empty
};

// Cuts a trailing comment: a '#' at the start of the body or after whitespace, outside quotes.
std::string_view strip_comment(std::string_view body) {
    char open_quote = 0;
    for (size_t index = 0; index < body.size(); ++index) {
        char character = body[index];
        if (open_quote != 0) {
            if (character == '\\' && open_quote == '"') {
                ++index;
            } else if (character == open_quote) {
                open_quote = 0;
            }
        } else if (character == '"' || character == '\'') {
            open_quote = character;
        } else if (character == '#' && (index == 0 || body[index - 1] == ' ' || body[index - 1] == '\t')) {
            return body.substr(0, index);
        }
    }
    return body;
}

std::string_view trim_right(std::string_view text) {
    while (!text.empty() && (text.back() == ' ' || text.back() == '\t' || text.back() == '\r')) text.remove_suffix(1);
    return text;
}

std::string_view trim_left(std::string_view text) {
    while (!text.empty() && (text.front() == ' ' || text.front() == '\t')) text.remove_prefix(1);
    return text;
}

// Splits "key: value" / "key:"; returns false when the body is not a mapping entry.
bool split_key_value(std::string_view body, std::string_view &key, std::string_view &value) {
    size_t colon = body.find(':');
    while (colon != std::string_view::npos && colon + 1 < body.size() && body[colon + 1] != ' ') {
        colon = body.find(':', colon + 1);  // a colon inside a plain key or value, for example a URL
    }
    if (colon == std::string_view::npos || colon == 0) return false;
    key = trim_right(body.substr(0, colon));
    value = trim_left(body.substr(colon + 1));
    bool key_is_plain = std::all_of(key.begin(), key.end(), [](char character) {
        return (character >= 'a' && character <= 'z') || (character >= 'A' && character <= 'Z') ||
               (character >= '0' && character <= '9') || character == '_';
    });
    return key_is_plain && !key.empty();
}

bool is_quoted_scalar_complete(std::string_view value) {
    if (value.empty()) return true;
    char quote = value.front();
    if (quote != '"' && quote != '\'') return true;
    return value.size() >= 2 && value.back() == quote;
}

}  // namespace

std::expected<std::vector<YamlEntry>, std::string> parse_yaml_subset(
    std::string_view text, std::span<const std::string_view> ignored_sections) {
    std::vector<Line> lines;
    int line_number = 0;
    while (!text.empty()) {
        size_t newline = text.find('\n');
        std::string_view raw = text.substr(0, newline);
        text = newline == std::string_view::npos ? std::string_view{} : text.substr(newline + 1);
        ++line_number;

        size_t indent = 0;
        while (indent < raw.size() && raw[indent] == ' ') ++indent;
        if (indent < raw.size() && raw[indent] == '\t') {
            return std::unexpected(std::format("line {}: tab used for indentation", line_number));
        }
        std::string_view body = trim_right(strip_comment(raw.substr(indent)));
        if (body.empty() || body == "---") continue;
        lines.push_back({line_number, (int) indent, body});
    }

    auto is_ignored = [&](std::string_view key) {
        return std::find(ignored_sections.begin(), ignored_sections.end(), key) != ignored_sections.end();
    };

    std::vector<YamlEntry> entries;
    size_t line_idx = 0;
    while (line_idx < lines.size()) {
        const Line &line = lines[line_idx];
        if (line.indent != 0) {
            return std::unexpected(std::format("line {}: unexpected indentation", line.number));
        }
        std::string_view key, value;
        if (!split_key_value(line.body, key, value)) {
            return std::unexpected(std::format("line {}: expected 'key: value', got '{}'", line.number, line.body));
        }
        bool has_children = line_idx + 1 < lines.size() && lines[line_idx + 1].indent > 0;

        if (is_ignored(key)) {
            ++line_idx;
            while (line_idx < lines.size() && lines[line_idx].indent > 0) ++line_idx;
            continue;
        }
        if (!has_children) {
            if (!is_quoted_scalar_complete(value) || (!value.empty() && (value.front() == '{' || value.front() == '[' ||
                                                                         value.front() == '|' || value.front() == '>'))) {
                return std::unexpected(std::format("line {}: unsupported value syntax for '{}'", line.number, key));
            }
            entries.push_back({std::string(key), std::string(value), line.number});
            ++line_idx;
            continue;
        }
        if (!value.empty()) {
            return std::unexpected(std::format("line {}: '{}' has both a value and indented lines", line.number, key));
        }

        // a section: every child line has the same indentation and is a scalar entry
        std::string section(key);
        int child_indent = lines[line_idx + 1].indent;
        ++line_idx;
        while (line_idx < lines.size() && lines[line_idx].indent > 0) {
            const Line &child = lines[line_idx];
            if (child.indent != child_indent) {
                return std::unexpected(std::format("line {}: nested mappings are not supported (section '{}')",
                                                   child.number, section));
            }
            std::string_view child_key, child_value;
            if (!split_key_value(child.body, child_key, child_value)) {
                return std::unexpected(std::format("line {}: expected 'key: value' in section '{}', got '{}'",
                                                   child.number, section, child.body));
            }
            bool child_has_children = line_idx + 1 < lines.size() && lines[line_idx + 1].indent > child_indent;
            if (child_has_children || !is_quoted_scalar_complete(child_value) ||
                (!child_value.empty() && (child_value.front() == '{' || child_value.front() == '[' ||
                                          child_value.front() == '|' || child_value.front() == '>'))) {
                return std::unexpected(std::format("line {}: unsupported value syntax for '{}.{}'", child.number,
                                                   section, child_key));
            }
            entries.push_back({section + "." + std::string(child_key), std::string(child_value), child.number});
            ++line_idx;
        }
    }
    return entries;
}

}  // namespace spc::cfg
