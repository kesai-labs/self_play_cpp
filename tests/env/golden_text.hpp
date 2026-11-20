// Reading the whitespace-separated text goldens of tests/golden/sim/ (written by tools/export_sim_goldens.py).
#pragma once

#include "base/check.hpp"

#include <charconv>
#include <cstdint>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

namespace golden {

// SPC_REPO_ROOT/tests/golden/sim/<name>
inline std::string sim_golden_path(std::string_view name) {
    return std::string(SPC_REPO_ROOT) + "/tests/golden/sim/" + std::string(name);
}

// Every non-empty line that does not start with '#', split at whitespace.
inline std::vector<std::vector<std::string>> read_token_lines(const std::string &path) {
    std::ifstream file(path);
    SPC_CHECK(file.good(), "cannot open golden file {} (regenerate with tools/export_sim_goldens.py)", path);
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

}  // namespace golden
