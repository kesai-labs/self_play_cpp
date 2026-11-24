// Python's readings of text, for files the reference's Python scripts write and read: the rows of csv.reader,
// float(), and json.loads (which also takes NaN, Infinity and -Infinity); and its fixed-point format of a float.
// Users: src/wandb (the evaluation results it reports) and src/cosim (the CARLA runs' leaderboard records and
// telemetry, the nuPlan runs' page data, the numbers of the replay pages). Tests: tests/io/test_python_text.cpp.
#pragma once

#include "io/json.hpp"

#include <cstddef>
#include <expected>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace spc {

// Whitespace as Python's str.strip() and the regular expression \s see it, for ASCII text.
bool python_is_space(char character);

// text.strip() of Python, for ASCII whitespace.
std::string_view python_strip(std::string_view text);

// The rows of a CSV text as Python's csv.reader gives them for a file opened with newline="" (excel dialect: ',' and
// '"', a doubled quote inside quotes; \n, \r\n and \r end a row, except inside quotes; an empty line is an empty row).
std::vector<std::vector<std::string>> python_csv_rows(std::string_view text);

// float(text) of Python: surrounding whitespace, a sign, decimal digits with '_' between digits, a point, an
// exponent, or inf, infinity, nan in any case. A number too large for a double is infinite, as in Python.
// std::nullopt for anything Python refuses, and for digits other than ASCII ones, which Python would take.
std::optional<double> python_float(std::string_view text);

// float(value) of Python for a value json.loads gave: a number, a boolean, or text float() reads. std::nullopt else.
std::optional<double> python_float_of(const JsonValue &value);

// format(value, f"0{width}.{precision}f") of Python, f"{value:.{precision}f}" for width 0: the correctly rounded
// digits; nan and inf as words, without the sign of a NaN; zeros after the sign up to the width, also before nan and
// inf. Users: the replay pages of src/cosim.
std::string python_format_fixed(double value, int precision, size_t width = 0);

// json.loads of Python: strict JSON, and the words NaN, Infinity and -Infinity as numbers (kind number with that
// value). Error: why the text is not JSON. Unlike Python, a key twice in one object is refused (json_parse).
[[nodiscard]] std::expected<JsonValue, std::string> python_json_parse(std::string_view text);

}  // namespace spc
