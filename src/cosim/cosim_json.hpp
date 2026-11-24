// Reading the co-sim clients' JSON messages (the CARLA agents' and nuPlan's planner's): members and numbers as the
// reference's Python read them (a JSON integer is a number too, a bool is float(True) = 1.0, int() truncates), each
// failure an error naming where in the message it is.
#pragma once

#include "io/json.hpp"

#include <array>
#include <cstdint>
#include <expected>
#include <format>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace spc::cosim_json {

inline std::expected<const JsonValue *, std::string> member(const JsonValue &object, std::string_view key,
                                                            std::string_view where) {
    if (object.kind != JsonKind::object) return std::unexpected(std::format("{}: not an object", where));
    const JsonValue *value = json_find(object, key);
    if (value == nullptr) return std::unexpected(std::format("{}: no '{}'", where, key));
    return value;
}

inline std::expected<double, std::string> number(const JsonValue &value, std::string_view where) {
    if (value.kind == JsonKind::number) return value.number_value;
    if (value.kind == JsonKind::integer) return static_cast<double>(value.integer_value);
    if (value.kind == JsonKind::boolean) return value.boolean_value ? 1.0 : 0.0;  // float(True) in the reference
    return std::unexpected(std::format("{}: a number expected, got {}", where, json_kind_name(value.kind)));
}

inline std::expected<int64_t, std::string> integer(const JsonValue &value, std::string_view where) {
    if (value.kind == JsonKind::integer) return value.integer_value;
    if (value.kind == JsonKind::number) return static_cast<int64_t>(value.number_value);  // int(x) truncates
    if (value.kind == JsonKind::boolean) return value.boolean_value ? 1 : 0;
    return std::unexpected(std::format("{}: an integer expected, got {}", where, json_kind_name(value.kind)));
}

inline std::expected<bool, std::string> boolean(const JsonValue &value, std::string_view where) {
    if (value.kind == JsonKind::boolean) return value.boolean_value;
    return std::unexpected(std::format("{}: a boolean expected, got {}", where, json_kind_name(value.kind)));
}

inline std::expected<std::string, std::string> string(const JsonValue &value, std::string_view where) {
    if (value.kind == JsonKind::string) return value.string_value;
    return std::unexpected(std::format("{}: a string expected, got {}", where, json_kind_name(value.kind)));
}

inline std::expected<double, std::string> number_member(const JsonValue &object, std::string_view key,
                                                        std::string_view where) {
    auto value = member(object, key, where);
    if (!value) return std::unexpected(value.error());
    return number(**value, std::format("{}.{}", where, key));
}

template <size_t N>
std::expected<std::array<double, N>, std::string> numbers(const JsonValue &value, std::string_view where) {
    if (value.kind != JsonKind::array || value.array_items.size() != N) {
        return std::unexpected(std::format("{}: an array of {} numbers expected", where, N));
    }
    std::array<double, N> out{};
    for (size_t k = 0; k < N; ++k) {
        auto item = number(value.array_items[k], where);
        if (!item) return std::unexpected(item.error());
        out[k] = *item;
    }
    return out;
}

template <size_t N>
std::expected<std::vector<std::array<double, N>>, std::string> rows(const JsonValue &value, std::string_view where) {
    if (value.kind != JsonKind::array) return std::unexpected(std::format("{}: an array expected", where));
    std::vector<std::array<double, N>> out;
    out.reserve(value.array_items.size());
    for (const JsonValue &item : value.array_items) {
        auto row = numbers<N>(item, where);
        if (!row) return std::unexpected(row.error());
        out.push_back(*row);
    }
    return out;
}

template <size_t N>
std::expected<std::vector<std::optional<std::array<double, N>>>, std::string> optional_rows(const JsonValue &value,
                                                                                         std::string_view where) {
    if (value.kind != JsonKind::array) return std::unexpected(std::format("{}: an array expected", where));
    std::vector<std::optional<std::array<double, N>>> out;
    for (const JsonValue &item : value.array_items) {
        if (item.kind == JsonKind::null) {
            out.emplace_back(std::nullopt);
            continue;
        }
        auto row = numbers<N>(item, where);
        if (!row) return std::unexpected(row.error());
        out.emplace_back(*row);
    }
    return out;
}

}  // namespace spc::cosim_json

// `auto &target = *expression`, or return its error from the enclosing function (which returns std::expected).
#define COSIM_TRY(target, expression)                                                                                 \
    auto target##_result = (expression);                                                                               \
    if (!target##_result) return std::unexpected(target##_result.error());                                              \
    auto &target = *target##_result
