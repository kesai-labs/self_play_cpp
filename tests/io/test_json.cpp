// Tests of src/io/json: parsing, writing, round trips and error reporting.
#include "io/json.hpp"
#include "tests/harness/test_harness.hpp"

#include <bit>
#include <cmath>
#include <limits>
#include <random>

namespace {

spc::JsonValue parse_or_fail(std::string_view text) {
    std::expected<spc::JsonValue, spc::JsonParseError> parsed = spc::json_parse(text);
    if (!parsed) {
        test::note(std::format("unexpected parse error for {}: {}", text, spc::json_format_parse_error(parsed.error())));
        throw test::AbortTestCase{};
    }
    return std::move(*parsed);
}

// Checks that `text` fails to parse at `byte_offset` with a message containing `message_part`.
void check_parse_error(std::string_view text, size_t byte_offset, std::string_view message_part,
                       std::source_location where = std::source_location::current()) {
    std::expected<spc::JsonValue, spc::JsonParseError> parsed = spc::json_parse(text);
    if (parsed) {
        test::record_check(false, where, std::format("expected a parse error for input of {} bytes", text.size()));
        return;
    }
    bool offset_ok = parsed.error().byte_offset == byte_offset;
    bool message_ok = parsed.error().message.find(message_part) != std::string::npos;
    test::record_check(offset_ok && message_ok, where,
                       std::format("error was \"{}\", expected offset {} and a message containing \"{}\"",
                                   spc::json_format_parse_error(parsed.error()), byte_offset, message_part));
}

std::string write_double(double value) {
    std::string out;
    spc::json_write_double_to(out, value);
    return out;
}

// The JSON escape backslash-u followed by `hex` (4 hex digits). Built at run time on purpose: agent tooling has
// been seen to decode such escapes inside source text, which would silently turn an escape test into a raw UTF-8
// test.
std::string unicode_escape(std::string_view hex) { return std::string(1, '\\') + "u" + std::string(hex); }

}  // namespace

TEST_CASE(parses_scalars) {
    CHECK(parse_or_fail("null").kind == spc::JsonKind::null);
    spc::JsonValue true_value = parse_or_fail(" true ");
    CHECK(true_value.kind == spc::JsonKind::boolean && true_value.boolean_value);
    spc::JsonValue false_value = parse_or_fail("\tfalse\r\n");
    CHECK(false_value.kind == spc::JsonKind::boolean && !false_value.boolean_value);
    spc::JsonValue integer = parse_or_fail("-42");
    CHECK(integer.kind == spc::JsonKind::integer);
    CHECK_EQ(integer.integer_value, -42);
    spc::JsonValue number = parse_or_fail("2.5e-3");
    CHECK(number.kind == spc::JsonKind::number);
    CHECK_EQ(number.number_value, 2.5e-3);
    spc::JsonValue string = parse_or_fail("\"hello\"");
    CHECK(string.kind == spc::JsonKind::string);
    CHECK_EQ(string.string_value, "hello");
}

TEST_CASE(integers_keep_int64_exactly) {
    spc::JsonValue max_value = parse_or_fail("9223372036854775807");
    CHECK(max_value.kind == spc::JsonKind::integer);
    CHECK_EQ(max_value.integer_value, std::numeric_limits<int64_t>::max());
    spc::JsonValue min_value = parse_or_fail("-9223372036854775808");
    CHECK(min_value.kind == spc::JsonKind::integer);
    CHECK_EQ(min_value.integer_value, std::numeric_limits<int64_t>::min());
    // one past int64: stays a JSON number, read as the nearest double
    spc::JsonValue too_large = parse_or_fail("9223372036854775808");
    CHECK(too_large.kind == spc::JsonKind::number);
    CHECK_EQ(too_large.number_value, 9223372036854775808.0);
    spc::JsonValue negative_zero = parse_or_fail("-0");
    CHECK(negative_zero.kind == spc::JsonKind::integer);
    CHECK_EQ(negative_zero.integer_value, 0);
    // a fraction or an exponent makes it a number even when the value is integral
    CHECK(parse_or_fail("1.0").kind == spc::JsonKind::number);
    CHECK(parse_or_fail("1E2").kind == spc::JsonKind::number);
    CHECK(parse_or_fail("0e0").kind == spc::JsonKind::number);
    CHECK_EQ(spc::json_write(spc::json_integer(std::numeric_limits<int64_t>::min())), "-9223372036854775808");
}

TEST_CASE(numbers_parse_correctly_rounded) {
    CHECK_EQ(parse_or_fail("0.1").number_value, 0.1);
    CHECK_EQ(parse_or_fail("5e-324").number_value, std::numeric_limits<double>::denorm_min());
    CHECK_EQ(parse_or_fail("1.7976931348623157e308").number_value, std::numeric_limits<double>::max());
    CHECK_EQ(parse_or_fail("2.2250738585072014E-308").number_value, std::numeric_limits<double>::min());
    double negative_zero = parse_or_fail("-0.0").number_value;
    CHECK(negative_zero == 0.0 && std::signbit(negative_zero));
}

TEST_CASE(strings_decode_escapes_and_pass_utf8_through) {
    CHECK_EQ(parse_or_fail(R"("a\"b\\c\/d\b\f\n\r\t")").string_value, "a\"b\\c/d\b\f\n\r\t");
    // escaped A, e-acute, euro sign; then a surrogate pair for U+1F600
    std::string escaped_bmp = "\"" + unicode_escape("0041") + unicode_escape("00e9") + unicode_escape("20AC") + "\"";
    CHECK_EQ(escaped_bmp.size(), 20u);  // proves the source still holds escapes, not decoded characters
    CHECK_EQ(parse_or_fail(escaped_bmp).string_value, "A\xc3\xa9\xe2\x82\xac");
    std::string escaped_pair = "\"" + unicode_escape("d83d") + unicode_escape("DE00") + "\"";
    CHECK_EQ(parse_or_fail(escaped_pair).string_value, "\xf0\x9f\x98\x80");
    CHECK_EQ(parse_or_fail("\"" + unicode_escape("007f") + unicode_escape("0080") + unicode_escape("07FF") +
                           unicode_escape("0800") + unicode_escape("FFFF") + "\"")
                 .string_value,
             "\x7f\xc2\x80\xdf\xbf\xe0\xa0\x80\xef\xbf\xbf");  // UTF-8 length boundaries
    spc::JsonValue with_nul = parse_or_fail(R"("a\u0000b")");
    CHECK_EQ(with_nul.string_value.size(), 3u);
    CHECK_EQ(with_nul.string_value[1], '\0');
    // raw UTF-8 passes through unchanged, including 4-byte sequences and U+10FFFF
    std::string raw = "\"gr\xc3\xb6\xc3\x9f" "e \xf0\x9f\x98\x80 \xf4\x8f\xbf\xbf\"";
    CHECK_EQ(parse_or_fail(raw).string_value, raw.substr(1, raw.size() - 2));
}

TEST_CASE(objects_keep_insertion_order) {
    spc::JsonValue object = parse_or_fail(R"({"zeta": 1, "alpha": [true, null], "mid": {"b": 2, "a": 3}})");
    REQUIRE(object.kind == spc::JsonKind::object);
    REQUIRE(object.object_members.size() == 3u);
    CHECK_EQ(object.object_members[0].key, "zeta");
    CHECK_EQ(object.object_members[1].key, "alpha");
    CHECK_EQ(object.object_members[2].key, "mid");
    CHECK_EQ(spc::json_write(object), R"({"zeta":1,"alpha":[true,null],"mid":{"b":2,"a":3}})");
    const spc::JsonValue *alpha = spc::json_find(object, "alpha");
    REQUIRE(alpha != nullptr);
    CHECK_EQ(alpha->array_items.size(), 2u);
    CHECK(spc::json_find(object, "missing") == nullptr);
    CHECK(spc::json_find(spc::json_integer(1), "zeta") == nullptr);

    // json_object_set replaces in place and appends new keys at the end
    spc::json_object_set(object, "alpha", spc::json_string("replaced"));
    spc::json_object_set(object, "new", spc::json_number(0.5));
    CHECK_EQ(spc::json_write(object), R"({"zeta":1,"alpha":"replaced","mid":{"b":2,"a":3},"new":0.5})");
    CHECK(parse_or_fail("{}").object_members.empty());
    CHECK(parse_or_fail("[ ]").array_items.empty());
}

TEST_CASE(writer_escapes_minimally) {
    CHECK_EQ(spc::json_write(spc::json_string("q\"b\\")), R"("q\"b\\")");
    CHECK_EQ(spc::json_write(spc::json_string("\b\f\n\r\t")), R"("\b\f\n\r\t")");
    CHECK_EQ(spc::json_write(spc::json_string(std::string("\x01\x1f\x7f", 3))), "\"\\u0001\\u001f\x7f\"");
    CHECK_EQ(spc::json_write(spc::json_string(std::string("a\0b", 3))), R"("a\u0000b")");
    CHECK_EQ(spc::json_write(spc::json_string("/ \xc3\xa9")), "\"/ \xc3\xa9\"");  // no escaping of '/' or UTF-8
}

TEST_CASE(writer_doubles_are_shortest_and_stay_numbers) {
    CHECK_EQ(write_double(0.1), "0.1");
    CHECK_EQ(write_double(1.0), "1.0");
    CHECK_EQ(write_double(-0.0), "-0.0");
    CHECK_EQ(write_double(0.0), "0.0");
    CHECK_EQ(write_double(1e21), "1e+21");
    CHECK_EQ(write_double(1.5e-7), "1.5e-07");
    CHECK_EQ(write_double(5e-324), "5e-324");
    CHECK_EQ(write_double(1700000000.25), "1700000000.25");
    CHECK_EQ(write_double(std::numeric_limits<double>::quiet_NaN()), "null");
    CHECK_EQ(write_double(std::numeric_limits<double>::infinity()), "null");
    CHECK_EQ(write_double(-std::numeric_limits<double>::infinity()), "null");
    CHECK_EQ(spc::json_write(spc::json_number(std::nan(""))), "null");
}

TEST_CASE(random_doubles_round_trip_bit_exactly) {
    std::mt19937_64 generator(20261120);
    int checked = 0;
    for (int iteration = 0; iteration < 200000; ++iteration) {
        // half random bit patterns (all exponents), half float32 values (typical metrics)
        double value = iteration % 2 == 0 ? std::bit_cast<double>(generator())
                                          : (double) std::bit_cast<float>((uint32_t) generator());
        if (!std::isfinite(value)) continue;
        std::string text = write_double(value);
        std::expected<spc::JsonValue, spc::JsonParseError> parsed = spc::json_parse(text);
        bool ok = parsed && parsed->kind == spc::JsonKind::number &&
                  std::bit_cast<uint64_t>(parsed->number_value) == std::bit_cast<uint64_t>(value);
        if (!ok) {
            CHECK(ok);
            test::note(std::format("value {:a} wrote {}", value, text));
            return;
        }
        ++checked;
    }
    CHECK(checked > 190000);
}

TEST_CASE(nested_value_round_trips) {
    spc::JsonValue root = spc::json_object();
    spc::json_object_set(root, "name", spc::json_string("policy \xe2\x80\x94 \"v1\"\n"));
    spc::json_object_set(root, "max", spc::json_integer(std::numeric_limits<int64_t>::max()));
    spc::json_object_set(root, "min", spc::json_integer(std::numeric_limits<int64_t>::min()));
    spc::json_object_set(root, "negative_zero", spc::json_number(-0.0));
    spc::json_object_set(root, "tiny", spc::json_number(std::numeric_limits<double>::denorm_min()));
    spc::json_object_set(root, "flag", spc::json_bool(false));
    spc::json_object_set(root, "nothing", spc::json_null());
    spc::JsonValue list = spc::json_array();
    for (int index = 0; index < 5; ++index) spc::json_array_append(list, spc::json_number(index * 0.1));
    spc::json_array_append(list, spc::json_object());
    spc::json_array_append(list, spc::json_array());
    spc::json_object_set(root, "list", std::move(list));

    std::string text = spc::json_write(root);
    spc::JsonValue parsed = parse_or_fail(text);
    CHECK(spc::json_equal(parsed, root));
    CHECK_EQ(spc::json_write(parsed), text);
    // json_equal distinguishes -0.0 from 0.0, integers from numbers, and member order
    CHECK(!spc::json_equal(spc::json_number(-0.0), spc::json_number(0.0)));
    CHECK(!spc::json_equal(spc::json_integer(1), spc::json_number(1.0)));
    CHECK(!spc::json_equal(parse_or_fail(R"({"a":1,"b":2})"), parse_or_fail(R"({"b":2,"a":1})")));
}

TEST_CASE(syntax_errors_report_byte_offsets) {
    check_parse_error("", 0, "expected a value, found end of input");
    check_parse_error("   ", 3, "expected a value");
    check_parse_error("[1,]", 3, "expected a value, found ']'");
    check_parse_error(R"({"a":1,})", 7, "expected a string key");
    check_parse_error(R"({"a" 1})", 5, "expected ':'");
    check_parse_error(R"({1:2})", 1, "expected a string key");
    check_parse_error("[1 2]", 3, "expected ',' or ']'");
    check_parse_error(R"({"a":1 "b":2})", 7, "expected ',' or '}'");
    check_parse_error("[1] x", 4, "unexpected 'x' after the JSON value");
    check_parse_error("{} {}", 3, "after the JSON value");
    check_parse_error("tru", 0, "invalid literal");
    check_parse_error("nul", 0, "invalid literal");
    check_parse_error("True", 0, "expected a value");
    check_parse_error("NaN", 0, "expected a value");
    check_parse_error("Infinity", 0, "expected a value");
    check_parse_error("-Infinity", 1, "expected a digit");
    check_parse_error("[", 1, "expected a value, found end of input");
    check_parse_error("{", 1, "expected a string key");
    check_parse_error("'a'", 0, "expected a value");
}

TEST_CASE(number_grammar_is_strict) {
    check_parse_error("01", 0, "leading zeros");
    check_parse_error("-01", 0, "leading zeros");
    check_parse_error("-", 1, "expected a digit");
    check_parse_error("1.", 2, "after the decimal point");
    check_parse_error("1.e5", 2, "after the decimal point");
    check_parse_error(".5", 0, "expected a value");
    check_parse_error("+1", 0, "expected a value");
    check_parse_error("1e", 2, "exponent");
    check_parse_error("1e+", 3, "exponent");
    check_parse_error("0x10", 1, "unexpected 'x'");
    check_parse_error("1e400", 0, "outside the finite double range");
    check_parse_error("-1e400", 0, "outside the finite double range");
    check_parse_error("1e-400", 0, "outside the finite double range");  // rounds to zero: rejected, not 0.0
    check_parse_error("2e-324", 0, "outside the finite double range");
    CHECK_EQ(parse_or_fail("3e-324").number_value, std::numeric_limits<double>::denorm_min());
    CHECK_EQ(parse_or_fail("0.0e-999999").number_value, 0.0);  // an exact zero is fine with any exponent
}

TEST_CASE(string_errors_report_byte_offsets) {
    check_parse_error("\"abc", 0, "unterminated string");
    check_parse_error("\"a\x01\"", 2, "unescaped control character 0x01");
    check_parse_error("\"a\nb\"", 2, "unescaped control character 0x0a");
    check_parse_error(R"("\x")", 1, "invalid escape sequence");
    check_parse_error("\"\\", 1, "unterminated escape");
    check_parse_error(R"("\u12xy")", 5, "invalid hex digit");
    check_parse_error(R"("\u12")", 3, "truncated \\u escape");
    check_parse_error(R"("\u12)", 3, "truncated \\u escape");
    check_parse_error(R"("\ud800")", 1, "unpaired high surrogate");
    check_parse_error(R"("\ud800x")", 1, "unpaired high surrogate");
    check_parse_error(R"("\udc00")", 1, "unpaired low surrogate");
    check_parse_error("\"" + unicode_escape("d800") + unicode_escape("0041") + "\"", 1,
                      "not followed by a low surrogate");
    check_parse_error("\"" + unicode_escape("dbff") + unicode_escape("dbff") + "\"", 1,
                      "not followed by a low surrogate");
    check_parse_error("\"ab\xff\"", 3, "invalid UTF-8");
    check_parse_error("\"\xc0\xaf\"", 1, "invalid UTF-8");          // overlong '/'
    check_parse_error("\"\xe0\x80\xaf\"", 1, "invalid UTF-8");      // overlong 3-byte
    check_parse_error("\"\xed\xa0\x80\"", 1, "invalid UTF-8");      // encoded surrogate U+D800
    check_parse_error("\"\xf4\x90\x80\x80\"", 1, "invalid UTF-8");  // above U+10FFFF
    check_parse_error("\"\xc3\"", 1, "invalid UTF-8");              // truncated sequence
    check_parse_error("\"\x80\"", 1, "invalid UTF-8");              // lone continuation byte
}

TEST_CASE(duplicate_keys_are_rejected) {
    check_parse_error(R"({"a":1,"a":2})", 7, "duplicate object key \"a\"");
    check_parse_error(R"({"b":1,"a":2,"c":3,"a":4})", 19, "duplicate object key \"a\"");
    // the same key in different objects is fine
    CHECK(spc::json_parse(R"({"a":{"a":1},"b":{"a":2}})").has_value());
}

TEST_CASE(nesting_depth_is_limited) {
    std::string deep_ok = std::string(spc::json_max_nesting_depth, '[') + std::string(spc::json_max_nesting_depth, ']');
    CHECK(spc::json_parse(deep_ok).has_value());
    std::string too_deep(spc::json_max_nesting_depth + 1, '[');
    check_parse_error(too_deep, (size_t) spc::json_max_nesting_depth, "nesting deeper than");
    std::string very_deep(100000, '[');  // must not overflow the stack
    check_parse_error(very_deep, (size_t) spc::json_max_nesting_depth, "nesting deeper than");
}

TEST_CASE(utf8_validation) {
    CHECK(spc::utf8_is_valid(""));
    CHECK(spc::utf8_is_valid("plain ascii"));
    CHECK(spc::utf8_is_valid("\xc3\xa9\xe2\x82\xac\xf0\x9f\x98\x80\xf4\x8f\xbf\xbf"));
    CHECK(spc::utf8_is_valid("\xed\x9f\xbf"));   // U+D7FF, just below the surrogates
    CHECK(spc::utf8_is_valid("\xee\x80\x80"));   // U+E000, just above
    CHECK(!spc::utf8_is_valid("\xed\xbf\xbf"));  // U+DFFF
    CHECK(!spc::utf8_is_valid("\xc1\xbf"));      // overlong
    CHECK(!spc::utf8_is_valid("\xf0\x8f\xbf\xbf"));  // overlong 4-byte
    CHECK(!spc::utf8_is_valid("\xf5\x80\x80\x80"));
    CHECK(!spc::utf8_is_valid("\xe2\x82"));
}
