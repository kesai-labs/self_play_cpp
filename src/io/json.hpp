// Small JSON value type with a strict RFC 8259 parser and a compact writer.
//
// Used for the safetensors header, the JSONL metrics log and small config/state files. Not used in hot loops.
//
// Value model (JsonValue, a plain tagged struct; only the fields of `kind` are meaningful):
//   null, boolean, integer (int64, exact), number (double), string (UTF-8 bytes), array, object.
//   Objects keep their members in insertion order (parse order or json_object_set order); keys are unique.
//
// Parser (json_parse) rules, all violations return JsonParseError{byte_offset, message} and never abort:
//   - exactly one value, optionally surrounded by JSON whitespace (space, tab, LF, CR); anything else is an error
//   - numbers follow the JSON grammar exactly (no leading '+', no leading zeros, no "1.", no ".5", no NaN/Infinity);
//     a number without fraction and exponent that fits int64 becomes kind integer, every other number kind number
//     (correctly rounded by std::from_chars); a number outside the finite double range is an error, and so is a
//     nonzero decimal so small that it rounds to zero (1e-400, 2e-324); an exact zero with any exponent is fine.
//     (Python's json would return inf or 0.0 there; our writer never produces such text.)
//   - strings must be valid UTF-8 (no overlong forms, no encoded surrogates, nothing above U+10FFFF); raw control
//     characters below 0x20 are errors; \u escapes are decoded to UTF-8, surrogate pairs combined, lone surrogates
//     are errors
//   - duplicate keys in one object are errors (the safetensors spec forbids them; RFC 8259 leaves them undefined)
//   - nesting deeper than json_max_nesting_depth is an error (keeps the recursive parser's stack bounded)
//
// Writer (json_write / json_write_to): compact, no whitespace. Strings are escaped minimally ('"', '\\', and
// control characters below 0x20) and other bytes pass through, so non-ASCII text stays UTF-8. Integers are written
// exactly. Finite doubles use the shortest representation that parses back to the same bits (std::to_chars), with
// ".0" appended when that representation has no '.' or exponent, so a number value never re-parses as an integer.
// NaN and +-infinity have no JSON form and are written as null.
//
// Round-trip invariant (tested): for every value v without NaN/infinity, json_parse(json_write(v)) equals v,
// including member order, int64 extremes, -0.0 and every double bit pattern.
#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <string>
#include <string_view>
#include <vector>

namespace spc {

enum class JsonKind : uint8_t { null, boolean, integer, number, string, array, object };

struct JsonMember;

struct JsonValue {
    JsonKind kind = JsonKind::null;
    bool boolean_value = false;             // kind == boolean
    int64_t integer_value = 0;              // kind == integer
    double number_value = 0.0;              // kind == number
    std::string string_value;               // kind == string; UTF-8
    std::vector<JsonValue> array_items;     // kind == array
    std::vector<JsonMember> object_members; // kind == object; insertion order, unique keys
};

struct JsonMember {
    std::string key;  // UTF-8
    JsonValue value;
};

struct JsonParseError {
    size_t byte_offset = 0;  // offset into the parsed text where the problem was detected
    std::string message;
};

// Deeper nesting than this (arrays and objects counted together) is a parse error.
inline constexpr int json_max_nesting_depth = 256;

// ---- construction
JsonValue json_null();
JsonValue json_bool(bool value);
JsonValue json_integer(int64_t value);
JsonValue json_number(double value);
JsonValue json_string(std::string value);
JsonValue json_array();
JsonValue json_object();

// Appends to an array value. SPC_CHECKs that `array` is an array.
void json_array_append(JsonValue &array, JsonValue item);
// Replaces the member's value if `key` exists (keeping its position), else appends a new member. O(member count).
// SPC_CHECKs that `object` is an object.
void json_object_set(JsonValue &object, std::string_view key, JsonValue value);

// ---- lookup
// The member value for `key`, or nullptr if `object` is not an object or has no such key. O(member count).
const JsonValue *json_find(const JsonValue &object, std::string_view key);
const char *json_kind_name(JsonKind kind);

// Structural equality: same kinds, same member order, numbers compared bit for bit (so -0.0 != 0.0).
bool json_equal(const JsonValue &left, const JsonValue &right);

// ---- parsing
std::expected<JsonValue, JsonParseError> json_parse(std::string_view text);
// "byte <offset>: <message>", for error reports.
std::string json_format_parse_error(const JsonParseError &error);

// ---- writing
std::string json_write(const JsonValue &value);
void json_write_to(std::string &out, const JsonValue &value);
// Token writers for callers that stream JSON without building a JsonValue (JSONL and safetensors writers).
// json_write_string_to SPC_CHECKs that `text` is valid UTF-8.
void json_write_string_to(std::string &out, std::string_view text);
void json_write_integer_to(std::string &out, int64_t value);
void json_write_double_to(std::string &out, double value);  // NaN and infinities become null

// True when `text` is well-formed UTF-8 (the rules the parser enforces for strings).
bool utf8_is_valid(std::string_view text);

}  // namespace spc
