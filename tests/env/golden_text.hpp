// Reading and writing the whitespace-separated text goldens of tests/golden/sim/ and tests/golden/eval/: token lines,
// integers, and Python's float.hex() text in both directions (the goldens came from Python exporters, and the tests
// that write them in the golden update mode keep that format). What each file holds and which test writes it:
// tests/golden/README.md.
#pragma once

#include "base/check.hpp"

#include <bit>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <format>
#include <fstream>
#include <iterator>
#include <string>
#include <string_view>
#include <vector>

namespace golden {

// SPC_REPO_ROOT/tests/golden/sim/<name>
inline std::string sim_golden_path(std::string_view name) {
    return std::string(SPC_REPO_ROOT) + "/tests/golden/sim/" + std::string(name);
}

// The whole file, byte for byte.
inline std::string read_golden_file(const std::string &path) {
    std::ifstream file(path, std::ios::binary);
    SPC_CHECK(file.good(), "cannot open golden file {} (tests/golden/README.md says what it holds)", path);
    return std::string((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
}

// The lines of a text without their '\n'; a last line without one counts too.
inline std::vector<std::string> text_lines(std::string_view text) {
    std::vector<std::string> lines;
    size_t start = 0;
    while (start < text.size()) {
        size_t end = text.find('\n', start);
        if (end == std::string_view::npos) end = text.size();
        lines.emplace_back(text.substr(start, end - start));
        start = end + 1;
    }
    return lines;
}

// Every non-empty line that does not start with '#', split at whitespace.
inline std::vector<std::vector<std::string>> read_token_lines(const std::string &path) {
    std::ifstream file(path);
    SPC_CHECK(file.good(), "cannot open golden file {} (tests/golden/README.md says what it holds)", path);
    std::vector<std::vector<std::string>> lines;
    std::string line;
    while (std::getline(file, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::vector<std::string> tokens;
        size_t position = 0;
        while (position < line.size()) {
            size_t start = line.find_first_not_of(" \t", position);
            if (start == std::string::npos) break;
            size_t end = line.find_first_of(" \t", start);
            if (end == std::string::npos) end = line.size();
            tokens.push_back(line.substr(start, end - start));
            position = end;
        }
        if (!tokens.empty()) lines.push_back(std::move(tokens));
    }
    return lines;
}

template <class Integer>
Integer parse_integer(std::string_view text, int base = 10) {
    Integer value{};
    auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value, base);
    SPC_CHECK(error == std::errc() && end == text.data() + text.size(), "not an integer: '{}'", text);
    return value;
}

// Python float.hex() text, for example 0x1.3333333333333p-2 or -0x0.0p+0 (also inf / nan).
inline double parse_hex_double(std::string_view text) {
    bool negative = !text.empty() && text[0] == '-';
    std::string_view body = negative ? text.substr(1) : text;
    double value = 0.0;
    if (body == "inf") {
        value = __builtin_inf();
    } else if (body == "nan") {
        value = __builtin_nan("");
    } else {
        SPC_CHECK(body.starts_with("0x"), "not a hex float: '{}'", text);
        body.remove_prefix(2);
        auto [end, error] = std::from_chars(body.data(), body.data() + body.size(), value, std::chars_format::hex);
        SPC_CHECK(error == std::errc() && end == body.data() + body.size(), "not a hex float: '{}'", text);
    }
    return negative ? -value : value;
}

// float.hex() of Python: "0x1.<13 hex digits>p<exponent with sign>", "0x0.0p+0" for zero, "0x0.<13 digits>p-1022"
// for a subnormal, "inf", "-inf", and "nan" for every NaN. parse_hex_double reads the text back to the same bits
// (a NaN: to the quiet one), so two doubles other than NaN have the same text exactly when they have the same bits.
inline std::string python_float_hex(double value) {
    if (std::isnan(value)) return "nan";
    const uint64_t bits = std::bit_cast<uint64_t>(value);
    const char *sign = (bits >> 63) != 0 ? "-" : "";
    const uint64_t exponent_field = (bits >> 52) & 0x7FFu;
    const uint64_t mantissa = bits & 0xFFFFFFFFFFFFFull;
    if (exponent_field == 0x7FFu) return std::format("{}inf", sign);
    if (exponent_field == 0 && mantissa == 0) return std::format("{}0x0.0p+0", sign);
    if (exponent_field == 0) return std::format("{}0x0.{:013x}p-1022", sign, mantissa);
    return std::format("{}0x1.{:013x}p{:+d}", sign, mantissa, static_cast<int>(exponent_field) - 1023);
}

}  // namespace golden
