// Python's readings of text; the rules are in python_text.hpp.
#include "io/python_text.hpp"

#include "base/check.hpp"

#include <cmath>
#include <cstdlib>
#include <format>
#include <limits>
#include <utility>

namespace spc {

namespace {

bool is_digit(char character) { return character >= '0' && character <= '9'; }

// What NaN, Infinity and -Infinity of Python's JSON become before the strict parser sees them: strings that start
// with a NUL byte, which no result file holds, turned back into numbers after parsing.
constexpr std::string_view nan_marker{"\0NaN", 4};
constexpr std::string_view infinity_marker{"\0Infinity", 9};
constexpr std::string_view minus_infinity_marker{"\0-Infinity", 10};

bool equals_ignoring_case(std::string_view text, std::string_view lower_case_word) {
    if (text.size() != lower_case_word.size()) return false;
    for (size_t index = 0; index < text.size(); ++index) {
        char character = text[index];
        if (character >= 'A' && character <= 'Z') character = (char) (character - 'A' + 'a');
        if (character != lower_case_word[index]) return false;
    }
    return true;
}

// Turns the markers of the non-finite numbers back into numbers. Error: a marker where JSON has no value (a key).
std::expected<void, std::string> restore_non_finite_numbers(JsonValue &value) {
    switch (value.kind) {
        case JsonKind::string:
            if (value.string_value == nan_marker) value = json_number(std::numeric_limits<double>::quiet_NaN());
            else if (value.string_value == infinity_marker) value = json_number(std::numeric_limits<double>::infinity());
            else if (value.string_value == minus_infinity_marker) value = json_number(-std::numeric_limits<double>::infinity());
            return {};
        case JsonKind::array:
            for (JsonValue &item : value.array_items) {
                std::expected<void, std::string> restored = restore_non_finite_numbers(item);
                if (!restored) return restored;
            }
            return {};
        case JsonKind::object:
            for (JsonMember &member : value.object_members) {
                if (!member.key.empty() && member.key[0] == '\0') return std::unexpected("NaN or Infinity where a name belongs");
                std::expected<void, std::string> restored = restore_non_finite_numbers(member.value);
                if (!restored) return restored;
            }
            return {};
        default: return {};
    }
}

}  // namespace

bool python_is_space(char character) {
    return character == ' ' || (character >= '\t' && character <= '\r') || (character >= '\x1c' && character <= '\x1f');
}

std::string_view python_strip(std::string_view text) {
    while (!text.empty() && python_is_space(text.front())) text.remove_prefix(1);
    while (!text.empty() && python_is_space(text.back())) text.remove_suffix(1);
    return text;
}

std::vector<std::vector<std::string>> python_csv_rows(std::string_view text) {
    // The state machine of CPython's _csv.c (parse_process_char) for the excel dialect, fed line by line with an
    // end-of-line mark after each line, as Reader_iternext does.
    enum class State { start_record, start_field, in_field, in_quoted_field, quote_in_quoted_field, eat_crnl };
    constexpr int end_of_line = -1;
    std::vector<std::vector<std::string>> rows;
    std::vector<std::string> fields;
    std::string field;
    State state = State::start_record;
    auto save_field = [&] {
        fields.push_back(std::move(field));
        field.clear();
    };
    auto process = [&](int character) {
        bool line_break = character == '\n' || character == '\r';
        switch (state) {
            case State::start_record:
                if (character == end_of_line) return;  // an empty line: an empty row
                if (line_break) {
                    state = State::eat_crnl;
                    return;
                }
                state = State::start_field;
                [[fallthrough]];
            case State::start_field:
                if (line_break || character == end_of_line) {
                    save_field();
                    state = character == end_of_line ? State::start_record : State::eat_crnl;
                } else if (character == '"') {
                    state = State::in_quoted_field;
                } else if (character == ',') {
                    save_field();
                } else {
                    field += (char) character;
                    state = State::in_field;
                }
                return;
            case State::in_field:
                if (line_break || character == end_of_line) {
                    save_field();
                    state = character == end_of_line ? State::start_record : State::eat_crnl;
                } else if (character == ',') {
                    save_field();
                    state = State::start_field;
                } else {
                    field += (char) character;
                }
                return;
            case State::in_quoted_field:
                if (character == end_of_line) return;
                if (character == '"') {
                    state = State::quote_in_quoted_field;
                } else {
                    field += (char) character;
                }
                return;
            case State::quote_in_quoted_field:
                if (character == '"') {
                    field += '"';
                    state = State::in_quoted_field;
                } else if (character == ',') {
                    save_field();
                    state = State::start_field;
                } else if (line_break || character == end_of_line) {
                    save_field();
                    state = character == end_of_line ? State::start_record : State::eat_crnl;
                } else {
                    field += (char) character;  // not strict: the character is kept
                    state = State::in_field;
                }
                return;
            case State::eat_crnl:
                if (character == end_of_line) state = State::start_record;
                return;  // a further \r or \n of the same line end
        }
    };
    // lines as a file opened with newline="" yields them: ended by \n, \r\n or \r, the line end included
    size_t begin = 0;
    while (begin < text.size()) {
        size_t end = begin;
        while (end < text.size() && text[end] != '\n' && text[end] != '\r') ++end;
        if (end < text.size()) end += (text[end] == '\r' && end + 1 < text.size() && text[end + 1] == '\n') ? 2 : 1;
        for (size_t index = begin; index < end; ++index) process((unsigned char) text[index]);
        process(end_of_line);
        begin = end;
        if (state == State::start_record) {
            rows.push_back(std::move(fields));
            fields.clear();
        }
    }
    // the text ends inside a quoted field: Python keeps what was read (not strict)
    if (state != State::start_record && (!field.empty() || state == State::in_quoted_field)) {
        save_field();
        rows.push_back(std::move(fields));
    }
    return rows;
}

std::optional<double> python_float(std::string_view text) {
    text = python_strip(text);
    bool negative = false;
    if (!text.empty() && (text[0] == '+' || text[0] == '-')) {
        negative = text[0] == '-';
        text.remove_prefix(1);
    }
    if (equals_ignoring_case(text, "inf") || equals_ignoring_case(text, "infinity")) {
        return negative ? -std::numeric_limits<double>::infinity() : std::numeric_limits<double>::infinity();
    }
    if (equals_ignoring_case(text, "nan")) return std::numeric_limits<double>::quiet_NaN();

    // digitpart ["." [digitpart]] [exponent] | "." digitpart [exponent], with '_' only between two digits
    std::string number = negative ? "-" : "";
    size_t index = 0;
    auto digit_part = [&] {
        if (index >= text.size() || !is_digit(text[index])) return false;
        while (index < text.size()) {
            if (is_digit(text[index])) {
                number += text[index++];
            } else if (text[index] == '_' && index + 1 < text.size() && is_digit(text[index + 1])) {
                ++index;
            } else {
                break;
            }
        }
        return true;
    };
    bool has_integer_digits = digit_part();
    bool has_fraction_digits = false;
    if (index < text.size() && text[index] == '.') {
        number += text[index++];
        has_fraction_digits = digit_part();
    }
    if (!has_integer_digits && !has_fraction_digits) return std::nullopt;
    if (index < text.size() && (text[index] == 'e' || text[index] == 'E')) {
        number += text[index++];
        if (index < text.size() && (text[index] == '+' || text[index] == '-')) number += text[index++];
        if (!digit_part()) return std::nullopt;
    }
    if (index != text.size()) return std::nullopt;
    // strtod on text that is a decimal number by now: correctly rounded, infinity above the double range and zero
    // below it, as Python. This program never changes the C locale, so the point is the decimal point.
    char *end = nullptr;
    double value = std::strtod(number.c_str(), &end);
    SPC_CHECK(end == number.c_str() + number.size(), "strtod stopped early in the decimal number '{}'", number);
    return value;
}

std::optional<double> python_float_of(const JsonValue &value) {
    switch (value.kind) {
        case JsonKind::integer: return (double) value.integer_value;
        case JsonKind::number: return value.number_value;
        case JsonKind::boolean: return value.boolean_value ? 1.0 : 0.0;
        case JsonKind::string: return python_float(value.string_value);
        default: return std::nullopt;
    }
}

std::string python_format_fixed(double value, int precision, size_t width) {
    std::string text = std::isnan(value)   ? "nan"
                       : std::isinf(value) ? (value < 0 ? "-inf" : "inf")
                                           : std::format("{:.{}f}", value, precision);
    const size_t sign = !text.empty() && text[0] == '-' ? 1 : 0;
    if (text.size() < width) text.insert(sign, width - text.size(), '0');
    return text;
}

std::expected<JsonValue, std::string> python_json_parse(std::string_view text) {
    // The words outside strings become marker strings, which the strict parser takes.
    std::string strict;
    strict.reserve(text.size());
    bool in_string = false;
    for (size_t index = 0; index < text.size(); ++index) {
        char character = text[index];
        if (in_string) {
            strict += character;
            if (character == '\\' && index + 1 < text.size()) {
                strict += text[++index];
            } else if (character == '"') {
                in_string = false;
            }
            continue;
        }
        std::string_view rest = text.substr(index);
        if (rest.starts_with("NaN")) {
            strict += "\"\\u0000NaN\"";
            index += 2;
        } else if (rest.starts_with("Infinity")) {
            strict += "\"\\u0000Infinity\"";
            index += 7;
        } else if (rest.starts_with("-Infinity")) {
            strict += "\"\\u0000-Infinity\"";
            index += 8;
        } else {
            strict += character;
            if (character == '"') in_string = true;
        }
    }
    std::expected<JsonValue, JsonParseError> parsed = json_parse(strict);
    if (!parsed) return std::unexpected(json_format_parse_error(parsed.error()));
    std::expected<void, std::string> restored = restore_non_finite_numbers(*parsed);
    if (!restored) return std::unexpected(restored.error());
    return std::move(*parsed);
}

}  // namespace spc
