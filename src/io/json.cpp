// JSON parser and writer; the rules are documented in json.hpp.
#include "io/json.hpp"

#include "base/check.hpp"

#include <algorithm>
#include <bit>
#include <charconv>
#include <cmath>
#include <format>
#include <limits>
#include <system_error>
#include <utility>

namespace spc {

// ---------------------------------------------------------------------------------------------------------------
// UTF-8

namespace {

// Length of the well-formed UTF-8 sequence starting at text[0] (1 to 4), or 0 if the bytes there are not one.
// Implements the table of well-formed byte sequences in the Unicode standard (chapter 3, table 3-7): rejects
// overlong forms, encoded UTF-16 surrogates (U+D800..U+DFFF) and code points above U+10FFFF.
size_t utf8_sequence_length(const unsigned char *text, size_t remaining) {
    unsigned char lead = text[0];
    if (lead < 0x80) return 1;
    auto is_continuation = [](unsigned char byte) { return (byte & 0xC0) == 0x80; };
    if (lead >= 0xC2 && lead <= 0xDF) {
        return remaining >= 2 && is_continuation(text[1]) ? 2 : 0;
    }
    if (lead >= 0xE0 && lead <= 0xEF) {
        if (remaining < 3) return 0;
        unsigned char second_min = lead == 0xE0 ? 0xA0 : 0x80;  // E0: no overlong
        unsigned char second_max = lead == 0xED ? 0x9F : 0xBF;  // ED: no surrogates
        if (text[1] < second_min || text[1] > second_max) return 0;
        return is_continuation(text[2]) ? 3 : 0;
    }
    if (lead >= 0xF0 && lead <= 0xF4) {
        if (remaining < 4) return 0;
        unsigned char second_min = lead == 0xF0 ? 0x90 : 0x80;  // F0: no overlong
        unsigned char second_max = lead == 0xF4 ? 0x8F : 0xBF;  // F4: nothing above U+10FFFF
        if (text[1] < second_min || text[1] > second_max) return 0;
        return is_continuation(text[2]) && is_continuation(text[3]) ? 4 : 0;
    }
    return 0;  // 0x80..0xC1 (continuation or overlong lead) and 0xF5..0xFF
}

void append_utf8(std::string &out, uint32_t code_point) {
    if (code_point < 0x80) {
        out.push_back((char) code_point);
    } else if (code_point < 0x800) {
        out.push_back((char) (0xC0 | (code_point >> 6)));
        out.push_back((char) (0x80 | (code_point & 0x3F)));
    } else if (code_point < 0x10000) {
        out.push_back((char) (0xE0 | (code_point >> 12)));
        out.push_back((char) (0x80 | ((code_point >> 6) & 0x3F)));
        out.push_back((char) (0x80 | (code_point & 0x3F)));
    } else {
        out.push_back((char) (0xF0 | (code_point >> 18)));
        out.push_back((char) (0x80 | ((code_point >> 12) & 0x3F)));
        out.push_back((char) (0x80 | ((code_point >> 6) & 0x3F)));
        out.push_back((char) (0x80 | (code_point & 0x3F)));
    }
}

}  // namespace

bool utf8_is_valid(std::string_view text) {
    const unsigned char *bytes = (const unsigned char *) text.data();
    size_t position = 0;
    while (position < text.size()) {
        size_t length = utf8_sequence_length(bytes + position, text.size() - position);
        if (length == 0) return false;
        position += length;
    }
    return true;
}

// ---------------------------------------------------------------------------------------------------------------
// construction and lookup

JsonValue json_null() { return JsonValue{}; }

JsonValue json_bool(bool value) {
    JsonValue result;
    result.kind = JsonKind::boolean;
    result.boolean_value = value;
    return result;
}

JsonValue json_integer(int64_t value) {
    JsonValue result;
    result.kind = JsonKind::integer;
    result.integer_value = value;
    return result;
}

JsonValue json_number(double value) {
    JsonValue result;
    result.kind = JsonKind::number;
    result.number_value = value;
    return result;
}

JsonValue json_string(std::string value) {
    JsonValue result;
    result.kind = JsonKind::string;
    result.string_value = std::move(value);
    return result;
}

JsonValue json_array() {
    JsonValue result;
    result.kind = JsonKind::array;
    return result;
}

JsonValue json_object() {
    JsonValue result;
    result.kind = JsonKind::object;
    return result;
}

void json_array_append(JsonValue &array, JsonValue item) {
    SPC_CHECK(array.kind == JsonKind::array, "json_array_append on a {} value", json_kind_name(array.kind));
    array.array_items.push_back(std::move(item));
}

void json_object_set(JsonValue &object, std::string_view key, JsonValue value) {
    SPC_CHECK(object.kind == JsonKind::object, "json_object_set on a {} value", json_kind_name(object.kind));
    for (JsonMember &member : object.object_members) {
        if (member.key == key) {
            member.value = std::move(value);
            return;
        }
    }
    object.object_members.push_back(JsonMember{std::string(key), std::move(value)});
}

const JsonValue *json_find(const JsonValue &object, std::string_view key) {
    if (object.kind != JsonKind::object) return nullptr;
    for (const JsonMember &member : object.object_members) {
        if (member.key == key) return &member.value;
    }
    return nullptr;
}

const char *json_kind_name(JsonKind kind) {
    switch (kind) {
        case JsonKind::null: return "null";
        case JsonKind::boolean: return "boolean";
        case JsonKind::integer: return "integer";
        case JsonKind::number: return "number";
        case JsonKind::string: return "string";
        case JsonKind::array: return "array";
        case JsonKind::object: return "object";
    }
    return "invalid";
}

bool json_equal(const JsonValue &left, const JsonValue &right) {
    if (left.kind != right.kind) return false;
    switch (left.kind) {
        case JsonKind::null: return true;
        case JsonKind::boolean: return left.boolean_value == right.boolean_value;
        case JsonKind::integer: return left.integer_value == right.integer_value;
        case JsonKind::number:
            return std::bit_cast<uint64_t>(left.number_value) == std::bit_cast<uint64_t>(right.number_value);
        case JsonKind::string: return left.string_value == right.string_value;
        case JsonKind::array:
            if (left.array_items.size() != right.array_items.size()) return false;
            for (size_t index = 0; index < left.array_items.size(); ++index) {
                if (!json_equal(left.array_items[index], right.array_items[index])) return false;
            }
            return true;
        case JsonKind::object:
            if (left.object_members.size() != right.object_members.size()) return false;
            for (size_t index = 0; index < left.object_members.size(); ++index) {
                if (left.object_members[index].key != right.object_members[index].key) return false;
                if (!json_equal(left.object_members[index].value, right.object_members[index].value)) return false;
            }
            return true;
    }
    return false;
}

// ---------------------------------------------------------------------------------------------------------------
// parser: recursive descent over the text; `position` always indexes the next unread byte

namespace {

struct JsonParser {
    std::string_view text;
    size_t position = 0;
    int depth = 0;
    JsonParseError error;  // set by fail(); valid when a parse function returned false
};

bool fail(JsonParser &parser, size_t byte_offset, std::string message) {
    parser.error = JsonParseError{byte_offset, std::move(message)};
    return false;
}

std::string describe_byte_at(const JsonParser &parser, size_t offset) {
    if (offset >= parser.text.size()) return "end of input";
    unsigned char byte = (unsigned char) parser.text[offset];
    if (byte >= 0x20 && byte < 0x7F) return std::format("'{}'", (char) byte);
    return std::format("byte 0x{:02x}", byte);
}

void skip_whitespace(JsonParser &parser) {
    while (parser.position < parser.text.size()) {
        char c = parser.text[parser.position];
        if (c != ' ' && c != '\t' && c != '\n' && c != '\r') break;
        ++parser.position;
    }
}

bool is_digit(char c) { return c >= '0' && c <= '9'; }

int hex_digit_value(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

// Reads the 4 hex digits of a \u escape starting at `offset`.
bool parse_hex4(JsonParser &parser, size_t offset, uint32_t &code_unit) {
    if (offset + 4 > parser.text.size()) return fail(parser, offset, "truncated \\u escape");
    code_unit = 0;
    for (size_t index = 0; index < 4; ++index) {
        int digit = hex_digit_value(parser.text[offset + index]);
        if (digit < 0) return fail(parser, offset + index, "invalid hex digit in \\u escape");
        code_unit = code_unit * 16 + (uint32_t) digit;
    }
    return true;
}

// Precondition: text[position] == '"'. On success `position` is past the closing quote.
bool parse_string(JsonParser &parser, std::string &out) {
    size_t opening_quote = parser.position;
    ++parser.position;
    const unsigned char *bytes = (const unsigned char *) parser.text.data();
    const size_t size = parser.text.size();
    while (true) {
        // copy a run of plain characters at once
        size_t run_begin = parser.position;
        while (parser.position < size) {
            unsigned char byte = bytes[parser.position];
            if (byte == '"' || byte == '\\' || byte < 0x20 || byte >= 0x80) break;
            ++parser.position;
        }
        out.append(parser.text.data() + run_begin, parser.position - run_begin);
        if (parser.position >= size) return fail(parser, opening_quote, "unterminated string");

        unsigned char byte = bytes[parser.position];
        if (byte == '"') {
            ++parser.position;
            return true;
        }
        if (byte < 0x20) {
            return fail(parser, parser.position, std::format("unescaped control character 0x{:02x} in string", byte));
        }
        if (byte >= 0x80) {
            size_t length = utf8_sequence_length(bytes + parser.position, size - parser.position);
            if (length == 0) return fail(parser, parser.position, "invalid UTF-8 in string");
            out.append(parser.text.data() + parser.position, length);
            parser.position += length;
            continue;
        }
        // backslash escape
        size_t escape_offset = parser.position;
        if (parser.position + 1 >= size) return fail(parser, escape_offset, "unterminated escape sequence");
        char kind = parser.text[parser.position + 1];
        parser.position += 2;
        switch (kind) {
            case '"': out.push_back('"'); break;
            case '\\': out.push_back('\\'); break;
            case '/': out.push_back('/'); break;
            case 'b': out.push_back('\b'); break;
            case 'f': out.push_back('\f'); break;
            case 'n': out.push_back('\n'); break;
            case 'r': out.push_back('\r'); break;
            case 't': out.push_back('\t'); break;
            case 'u': {
                uint32_t code_unit = 0;
                if (!parse_hex4(parser, parser.position, code_unit)) return false;
                parser.position += 4;
                if (code_unit >= 0xDC00 && code_unit <= 0xDFFF) {
                    return fail(parser, escape_offset, "unpaired low surrogate in \\u escape");
                }
                uint32_t code_point = code_unit;
                if (code_unit >= 0xD800 && code_unit <= 0xDBFF) {
                    // a high surrogate must be followed directly by an escaped low surrogate
                    if (parser.position + 1 >= size || parser.text[parser.position] != '\\' ||
                        parser.text[parser.position + 1] != 'u') {
                        return fail(parser, escape_offset, "unpaired high surrogate in \\u escape");
                    }
                    uint32_t low_unit = 0;
                    if (!parse_hex4(parser, parser.position + 2, low_unit)) return false;
                    if (low_unit < 0xDC00 || low_unit > 0xDFFF) {
                        return fail(parser, escape_offset, "high surrogate not followed by a low surrogate");
                    }
                    parser.position += 6;
                    code_point = 0x10000 + ((code_unit - 0xD800) << 10) + (low_unit - 0xDC00);
                }
                append_utf8(out, code_point);
                break;
            }
            default:
                return fail(parser, escape_offset, std::format("invalid escape sequence \\{}",
                                                               describe_byte_at(parser, escape_offset + 1)));
        }
    }
}

// Validates the JSON number grammar  -?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?  and converts the token.
bool parse_number(JsonParser &parser, JsonValue &out) {
    const std::string_view text = parser.text;
    size_t begin = parser.position;
    size_t cursor = begin;
    if (cursor < text.size() && text[cursor] == '-') ++cursor;
    if (cursor >= text.size() || !is_digit(text[cursor])) {
        return fail(parser, cursor, std::format("invalid number: expected a digit, found {}",
                                                describe_byte_at(parser, cursor)));
    }
    if (text[cursor] == '0') {
        ++cursor;
        if (cursor < text.size() && is_digit(text[cursor])) {
            return fail(parser, begin, "invalid number: leading zeros are not allowed");
        }
    } else {
        while (cursor < text.size() && is_digit(text[cursor])) ++cursor;
    }
    bool is_integer_token = true;
    if (cursor < text.size() && text[cursor] == '.') {
        is_integer_token = false;
        ++cursor;
        if (cursor >= text.size() || !is_digit(text[cursor])) {
            return fail(parser, cursor, "invalid number: expected a digit after the decimal point");
        }
        while (cursor < text.size() && is_digit(text[cursor])) ++cursor;
    }
    if (cursor < text.size() && (text[cursor] == 'e' || text[cursor] == 'E')) {
        is_integer_token = false;
        ++cursor;
        if (cursor < text.size() && (text[cursor] == '+' || text[cursor] == '-')) ++cursor;
        if (cursor >= text.size() || !is_digit(text[cursor])) {
            return fail(parser, cursor, "invalid number: expected a digit in the exponent");
        }
        while (cursor < text.size() && is_digit(text[cursor])) ++cursor;
    }
    const char *token_begin = text.data() + begin;
    const char *token_end = text.data() + cursor;
    parser.position = cursor;

    if (is_integer_token) {
        int64_t integer = 0;
        std::from_chars_result result = std::from_chars(token_begin, token_end, integer);
        if (result.ec == std::errc{} && result.ptr == token_end) {
            out = json_integer(integer);
            return true;
        }
        // larger than int64: fall through and keep it as a double, like other JSON readers do
    }
    double number = 0.0;
    std::from_chars_result result = std::from_chars(token_begin, token_end, number, std::chars_format::general);
    if (result.ec == std::errc::result_out_of_range) {
        return fail(parser, begin, "number is outside the finite double range (overflow or underflow to zero)");
    }
    if (result.ec != std::errc{} || result.ptr != token_end) {
        return fail(parser, begin, "invalid number");  // unreachable after the grammar check above
    }
    out = json_number(number);
    return true;
}

bool parse_literal(JsonParser &parser, std::string_view literal) {
    if (parser.text.substr(parser.position, literal.size()) != literal) {
        return fail(parser, parser.position, std::format("invalid literal, expected '{}'", literal));
    }
    parser.position += literal.size();
    return true;
}

bool parse_value(JsonParser &parser, JsonValue &out);

// Duplicate keys are found after the object is complete (sorting, so large objects stay O(n log n)).
bool check_unique_keys(JsonParser &parser, const JsonValue &object, const std::vector<size_t> &key_offsets) {
    size_t member_count = object.object_members.size();
    if (member_count < 2) return true;
    std::vector<size_t> order(member_count);
    for (size_t index = 0; index < member_count; ++index) order[index] = index;
    std::sort(order.begin(), order.end(), [&](size_t left, size_t right) {
        const std::string &left_key = object.object_members[left].key;
        const std::string &right_key = object.object_members[right].key;
        return left_key != right_key ? left_key < right_key : left < right;
    });
    for (size_t sorted_index = 1; sorted_index < member_count; ++sorted_index) {
        size_t previous = order[sorted_index - 1];
        size_t current = order[sorted_index];
        if (object.object_members[previous].key == object.object_members[current].key) {
            return fail(parser, key_offsets[current],
                        std::format("duplicate object key \"{}\"", object.object_members[current].key));
        }
    }
    return true;
}

bool parse_object(JsonParser &parser, JsonValue &out) {
    out = json_object();
    std::vector<size_t> key_offsets;  // byte offset of each member's key, for duplicate-key errors
    ++parser.position;                // '{'
    skip_whitespace(parser);
    if (parser.position < parser.text.size() && parser.text[parser.position] == '}') {
        ++parser.position;
        return true;
    }
    while (true) {
        skip_whitespace(parser);
        if (parser.position >= parser.text.size() || parser.text[parser.position] != '"') {
            return fail(parser, parser.position,
                        std::format("expected a string key, found {}", describe_byte_at(parser, parser.position)));
        }
        key_offsets.push_back(parser.position);
        JsonMember member;
        if (!parse_string(parser, member.key)) return false;
        skip_whitespace(parser);
        if (parser.position >= parser.text.size() || parser.text[parser.position] != ':') {
            return fail(parser, parser.position,
                        std::format("expected ':' after object key, found {}",
                                    describe_byte_at(parser, parser.position)));
        }
        ++parser.position;
        if (!parse_value(parser, member.value)) return false;
        out.object_members.push_back(std::move(member));
        skip_whitespace(parser);
        if (parser.position < parser.text.size() && parser.text[parser.position] == ',') {
            ++parser.position;
            continue;
        }
        if (parser.position < parser.text.size() && parser.text[parser.position] == '}') {
            ++parser.position;
            return check_unique_keys(parser, out, key_offsets);
        }
        return fail(parser, parser.position,
                    std::format("expected ',' or '}}' in object, found {}", describe_byte_at(parser, parser.position)));
    }
}

bool parse_array(JsonParser &parser, JsonValue &out) {
    out = json_array();
    ++parser.position;  // '['
    skip_whitespace(parser);
    if (parser.position < parser.text.size() && parser.text[parser.position] == ']') {
        ++parser.position;
        return true;
    }
    while (true) {
        JsonValue item;
        if (!parse_value(parser, item)) return false;
        out.array_items.push_back(std::move(item));
        skip_whitespace(parser);
        if (parser.position < parser.text.size() && parser.text[parser.position] == ',') {
            ++parser.position;
            continue;
        }
        if (parser.position < parser.text.size() && parser.text[parser.position] == ']') {
            ++parser.position;
            return true;
        }
        return fail(parser, parser.position,
                    std::format("expected ',' or ']' in array, found {}", describe_byte_at(parser, parser.position)));
    }
}

// Skips leading whitespace, then parses one value.
bool parse_value(JsonParser &parser, JsonValue &out) {
    skip_whitespace(parser);
    if (parser.position >= parser.text.size()) {
        return fail(parser, parser.position, "expected a value, found end of input");
    }
    char c = parser.text[parser.position];
    switch (c) {
        case '{':
        case '[': {
            if (parser.depth >= json_max_nesting_depth) {
                return fail(parser, parser.position,
                            std::format("nesting deeper than {} levels", json_max_nesting_depth));
            }
            ++parser.depth;
            bool parsed = c == '{' ? parse_object(parser, out) : parse_array(parser, out);
            --parser.depth;
            return parsed;
        }
        case '"':
            out = json_string({});
            return parse_string(parser, out.string_value);
        case 't':
            out = json_bool(true);
            return parse_literal(parser, "true");
        case 'f':
            out = json_bool(false);
            return parse_literal(parser, "false");
        case 'n':
            out = json_null();
            return parse_literal(parser, "null");
        default:
            if (c == '-' || is_digit(c)) return parse_number(parser, out);
            return fail(parser, parser.position,
                        std::format("expected a value, found {}", describe_byte_at(parser, parser.position)));
    }
}

}  // namespace

std::expected<JsonValue, JsonParseError> json_parse(std::string_view text) {
    JsonParser parser;
    parser.text = text;
    JsonValue value;
    if (!parse_value(parser, value)) return std::unexpected(std::move(parser.error));
    skip_whitespace(parser);
    if (parser.position != text.size()) {
        return std::unexpected(JsonParseError{
            parser.position,
            std::format("unexpected {} after the JSON value", describe_byte_at(parser, parser.position))});
    }
    return value;
}

std::string json_format_parse_error(const JsonParseError &error) {
    return std::format("byte {}: {}", error.byte_offset, error.message);
}

// ---------------------------------------------------------------------------------------------------------------
// writer

void json_write_string_to(std::string &out, std::string_view text) {
    SPC_CHECK(utf8_is_valid(text), "json_write_string_to: string is not valid UTF-8 ({} bytes)", text.size());
    static constexpr char hex_digits[] = "0123456789abcdef";
    out.push_back('"');
    size_t run_begin = 0;
    for (size_t index = 0; index < text.size(); ++index) {
        unsigned char byte = (unsigned char) text[index];
        if (byte >= 0x20 && byte != '"' && byte != '\\') continue;
        out.append(text.data() + run_begin, index - run_begin);
        run_begin = index + 1;
        switch (byte) {
            case '"': out.append("\\\""); break;
            case '\\': out.append("\\\\"); break;
            case '\b': out.append("\\b"); break;
            case '\f': out.append("\\f"); break;
            case '\n': out.append("\\n"); break;
            case '\r': out.append("\\r"); break;
            case '\t': out.append("\\t"); break;
            default:
                out.append("\\u00");
                out.push_back(hex_digits[byte >> 4]);
                out.push_back(hex_digits[byte & 0xF]);
                break;
        }
    }
    out.append(text.data() + run_begin, text.size() - run_begin);
    out.push_back('"');
}

void json_write_integer_to(std::string &out, int64_t value) {
    char buffer[24];
    std::to_chars_result result = std::to_chars(buffer, buffer + sizeof buffer, value);
    SPC_CHECK(result.ec == std::errc{});
    out.append(buffer, result.ptr);
}

void json_write_double_to(std::string &out, double value) {
    if (!std::isfinite(value)) {
        out.append("null");
        return;
    }
    char buffer[40];
    // shortest representation that round-trips (std::to_chars without a format or precision)
    std::to_chars_result result = std::to_chars(buffer, buffer + sizeof buffer, value);
    SPC_CHECK(result.ec == std::errc{});
    std::string_view written(buffer, (size_t) (result.ptr - buffer));
    out.append(written);
    if (written.find_first_of(".e") == std::string_view::npos) out.append(".0");  // keep it a number, not an integer
}

void json_write_to(std::string &out, const JsonValue &value) {
    switch (value.kind) {
        case JsonKind::null: out.append("null"); return;
        case JsonKind::boolean: out.append(value.boolean_value ? "true" : "false"); return;
        case JsonKind::integer: json_write_integer_to(out, value.integer_value); return;
        case JsonKind::number: json_write_double_to(out, value.number_value); return;
        case JsonKind::string: json_write_string_to(out, value.string_value); return;
        case JsonKind::array: {
            out.push_back('[');
            for (size_t index = 0; index < value.array_items.size(); ++index) {
                if (index > 0) out.push_back(',');
                json_write_to(out, value.array_items[index]);
            }
            out.push_back(']');
            return;
        }
        case JsonKind::object: {
            out.push_back('{');
            for (size_t index = 0; index < value.object_members.size(); ++index) {
                if (index > 0) out.push_back(',');
                json_write_string_to(out, value.object_members[index].key);
                out.push_back(':');
                json_write_to(out, value.object_members[index].value);
            }
            out.push_back('}');
            return;
        }
    }
    fatal("json_write_to: invalid JsonKind {}", (int) value.kind);
}

std::string json_write(const JsonValue &value) {
    std::string out;
    json_write_to(out, value);
    return out;
}

}  // namespace spc
