// Tests of src/io/python_text: the rows of Python's csv.reader, float() and json.loads (with NaN and Infinity), and
// format(value, "0<width>.<precision>f").
#include "io/python_text.hpp"
#include "tests/harness/test_harness.hpp"

#include <cmath>
#include <format>
#include <limits>
#include <optional>
#include <string>
#include <vector>

TEST_CASE(csv_rows_are_the_rows_of_pythons_csv_reader) {
    using Rows = std::vector<std::vector<std::string>>;
    CHECK_EQ(spc::python_csv_rows("a,b\r\nc,d\n"), (Rows{{"a", "b"}, {"c", "d"}}));
    CHECK_EQ(spc::python_csv_rows("a,b"), (Rows{{"a", "b"}}));  // no line end at the end
    CHECK_EQ(spc::python_csv_rows("a\n\nb\r\rc\n"), (Rows{{"a"}, {}, {"b"}, {}, {"c"}}));  // empty lines: empty rows
    CHECK_EQ(spc::python_csv_rows(",a,\n"), (Rows{{"", "a", ""}}));
    CHECK_EQ(spc::python_csv_rows("\"sep=,\"\r\n\"x \"\"y\"\"\",z\n"), (Rows{{"sep=,"}, {"x \"y\"", "z"}}));
    CHECK_EQ(spc::python_csv_rows("\"two\nlines\",b\nc\n"), (Rows{{"two\nlines", "b"}, {"c"}}));
    CHECK_EQ(spc::python_csv_rows("\"ab\"cd,e\n"), (Rows{{"abcd", "e"}}));  // text behind a closing quote is kept
    CHECK_EQ(spc::python_csv_rows("a,\"open"), (Rows{{"a", "open"}}));    // the end of the text inside quotes
    CHECK_EQ(spc::python_csv_rows(" a , b \n"), (Rows{{" a ", " b "}}));
    CHECK_EQ(spc::python_csv_rows(""), Rows{});
    CHECK_EQ(spc::python_csv_rows("\n"), (Rows{{}}));
}

TEST_CASE(numbers_are_read_as_pythons_float_reads_them) {
    struct Case {
        std::string_view text;
        double value;
    };
    for (const Case &item : std::vector<Case>{{"80.00001", 80.00001}, {" 0.5\n", 0.5}, {"+1", 1.0}, {"-2.5e-3", -0.0025},
                                              {"1.", 1.0}, {".5", 0.5}, {"1_000.000_1", 1000.0001}, {"1e1_0", 1e10},
                                              {"7.832E-1", 0.7832}, {"1e400", std::numeric_limits<double>::infinity()},
                                              {"1e-400", 0.0}, {"Infinity", std::numeric_limits<double>::infinity()},
                                              {"-inf", -std::numeric_limits<double>::infinity()},
                                              {"iNfInItY", std::numeric_limits<double>::infinity()}}) {
        std::optional<double> value = spc::python_float(item.text);
        if (!value || *value != item.value) test::note(std::format("float('{}')", item.text));
        CHECK(value.has_value() && *value == item.value);
    }
    CHECK(std::isnan(spc::python_float("nan").value_or(0.0)));
    CHECK(std::isnan(spc::python_float(" -NaN ").value_or(0.0)));
    for (std::string_view refused : {"", " ", ".", "e5", "1e", "1e+", "_1", "1_", "1__0", "1_.5", "1._5", "0x10", "1.2.3", "1 2",
                                     "n/a", "nan(1)", "infinit", "--1", "1e5.5"}) {
        if (spc::python_float(refused)) test::note(std::format("float('{}') was taken", refused));
        CHECK(!spc::python_float(refused).has_value());
    }
    CHECK_EQ(spc::python_float_of(spc::json_integer(5)).value_or(-1.0), 5.0);
    CHECK_EQ(spc::python_float_of(spc::json_bool(true)).value_or(-1.0), 1.0);
    CHECK_EQ(spc::python_float_of(spc::json_string("2.5")).value_or(-1.0), 2.5);
    CHECK(!spc::python_float_of(spc::json_null()).has_value());
    CHECK(!spc::python_float_of(spc::json_array()).has_value());
}

TEST_CASE(json_is_read_as_pythons_json_reads_it) {
    std::expected<spc::JsonValue, std::string> parsed =
        spc::python_json_parse("{\"a\": NaN, \"b\": [Infinity, -Infinity, 1], \"NaN\": \"NaN\", \"c\": \"x\\\"NaN\"}");
    if (!parsed) test::note(parsed.error());
    REQUIRE(parsed.has_value());
    CHECK(std::isnan(spc::json_find(*parsed, "a")->number_value));
    const spc::JsonValue *list = spc::json_find(*parsed, "b");
    CHECK_EQ(list->array_items[0].number_value, std::numeric_limits<double>::infinity());
    CHECK_EQ(list->array_items[1].number_value, -std::numeric_limits<double>::infinity());
    CHECK_EQ(list->array_items[2].integer_value, 1);
    // inside a string the words are text
    CHECK_EQ(spc::json_find(*parsed, "NaN")->string_value, "NaN");
    CHECK_EQ(spc::json_find(*parsed, "c")->string_value, "x\"NaN");
    for (std::string_view refused : {"{NaN: 1}", "-NaN", "nan", "NaNa", "{\"a\": Infinityx}", "{\"a\": 1", ""}) {
        if (spc::python_json_parse(refused)) test::note(std::format("'{}' was taken", refused));
        CHECK(!spc::python_json_parse(refused).has_value());
    }
}

TEST_CASE(fixed_point_numbers_are_formatted_as_pythons_format_writes_them) {
    // format(value, spec) of Python 3 for each (value, precision, width); ties of the exact binary value go to even
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    struct Case {
        double value;
        int precision;
        size_t width;
        std::string_view python;
    };
    const Case cases[] = {
        {2.675, 2, 0, "2.67"},   {0.125, 2, 0, "0.12"},      {-0.0, 2, 0, "-0.00"},  {nan, 1, 5, "00nan"},
        {-inf, 1, 6, "-00inf"},  {-nan, 2, 0, "nan"},        {1e16, 2, 0, "10000000000000000.00"},
        {7.5, 1, 5, "007.5"},    {-3.14159, 2, 6, "-03.14"}, {0.05, 1, 0, "0.1"},    {0.25, 1, 0, "0.2"},
        {0.35, 1, 0, "0.3"},     {inf, 0, 0, "inf"},         {123.456, 1, 2, "123.5"}, {4.2 * 0.1, 1, 0, "0.4"},
    };
    for (const Case &item : cases) {
        const std::string written = spc::python_format_fixed(item.value, item.precision, item.width);
        if (written != item.python) test::note(std::format("{} .{}f width {}: '{}'", item.value, item.precision, item.width, written));
        CHECK(written == item.python);
    }
}
