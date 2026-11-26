// Test-only access to SimEnvConfig fields by YAML key through C++26 reflection, following the rules documented in
// sim/sim_env_config.h (field types, enum option naming): from a golden's "<key> <type> <value>" text to a field
// (set_env_field) and from a config to that text (env_field_texts, for the tests that write goldens in the update
// mode). The trace and env-defaults tests use it; the real config system (src/config) has its own implementation.
#pragma once

#include "sim/sim_env_config.h"
#include "tests/env/golden_text.hpp"

#include <cctype>
#include <cstring>
#include <meta>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace golden {

// One value as the text goldens write it: "<key> <type> <value>" with type bool, int, float (Python's float.hex()),
// str or null (value "null").
struct FieldText {
    std::string key, type, value;
};

// "SimGoalRegenMode" -> "SIM_GOAL_REGEN_MODE_": the enumerator prefix rule of sim_env_config.h.
inline std::string sim_enum_prefix(std::string_view type_name) {
    std::string prefix = "SIM_";
    std::string_view words = type_name.substr(3);  // drop "Sim"
    for (size_t char_idx = 0; char_idx < words.size(); ++char_idx) {
        char letter = words[char_idx];
        if (char_idx > 0 && std::isupper(static_cast<unsigned char>(letter))) prefix += '_';
        prefix += static_cast<char>(std::toupper(static_cast<unsigned char>(letter)));
    }
    return prefix + "_";
}

// Option text of an enumerator: its name without the prefix, lower case.
inline std::string sim_enum_option_text(std::string_view type_name, std::string_view enumerator_name) {
    std::string prefix = sim_enum_prefix(type_name);
    SPC_CHECK(enumerator_name.starts_with(prefix), "enumerator {} lacks the prefix {}", enumerator_name, prefix);
    std::string text(enumerator_name.substr(prefix.size()));
    for (char &letter : text) letter = static_cast<char>(std::tolower(static_cast<unsigned char>(letter)));
    return text;
}

template <class Enum>
bool parse_sim_enum(std::string_view text, Enum &out) {
    constexpr std::meta::info enum_type = std::meta::dealias(^^Enum);
    template for (constexpr std::meta::info enumerator : std::define_static_array(std::meta::enumerators_of(enum_type))) {
        if (sim_enum_option_text(std::meta::identifier_of(enum_type), std::meta::identifier_of(enumerator)) == text) {
            out = [:enumerator:];
            return true;
        }
    }
    return false;
}

// The option text of an enum value (the inverse of parse_sim_enum).
template <class Enum>
std::string sim_enum_value_text(Enum value) {
    constexpr std::meta::info enum_type = std::meta::dealias(^^Enum);
    std::string text;
    template for (constexpr std::meta::info enumerator : std::define_static_array(std::meta::enumerators_of(enum_type))) {
        if ([:enumerator:] == value) {
            text = sim_enum_option_text(std::meta::identifier_of(enum_type), std::meta::identifier_of(enumerator));
        }
    }
    SPC_CHECK(!text.empty(), "{} has no enumerator of value {}", std::meta::identifier_of(enum_type), static_cast<int>(value));
    return text;
}

template <class Field>
void parse_field_value(Field &field, std::string_view key, std::string_view type, std::string_view value) {
    if constexpr (std::is_same_v<Field, bool>) {
        SPC_CHECK(type == "bool" && (value == "true" || value == "false"), "{}: bad bool {} {}", key, type, value);
        field = value == "true";
    } else if constexpr (std::is_same_v<Field, int>) {
        SPC_CHECK(type == "int", "{}: expected int, got {}", key, type);
        field = parse_integer<int>(value);
    } else if constexpr (std::is_same_v<Field, double>) {
        SPC_CHECK(type == "float" || type == "int", "{}: expected float, got {}", key, type);
        field = type == "float" ? parse_hex_double(value) : static_cast<double>(parse_integer<int64_t>(value));
    } else if constexpr (std::is_same_v<Field, SimOptionalDouble>) {
        if (type == "null") {
            field = SimOptionalDouble{false, 0.0};
        } else {
            double parsed = 0.0;
            parse_field_value(parsed, key, type, value);
            field = SimOptionalDouble{true, parsed};
        }
    } else if constexpr (std::is_enum_v<Field>) {
        SPC_CHECK(type == "str" && parse_sim_enum(value, field), "{}: unknown option {}", key, value);
    } else if constexpr (std::is_array_v<Field>) {
        SPC_CHECK(type == "str" && value.size() < sizeof(Field), "{}: bad string {}", key, value);
        std::memset(field, 0, sizeof(Field));
        std::memcpy(field, value.data(), value.size());
    } else {
        static_assert(false, "SimEnvConfig field type not covered by the sim_env_config.h rules");
    }
}

// {type, value} of a field as the goldens write it; parse_field_value reads the pair back to the same value.
template <class Field>
std::pair<std::string, std::string> field_value_text(const Field &field) {
    if constexpr (std::is_same_v<Field, bool>) {
        return {"bool", field ? "true" : "false"};
    } else if constexpr (std::is_same_v<Field, int>) {
        return {"int", std::to_string(field)};
    } else if constexpr (std::is_same_v<Field, double>) {
        return {"float", python_float_hex(field)};
    } else if constexpr (std::is_same_v<Field, SimOptionalDouble>) {
        if (!field.has_value) return {"null", "null"};
        return {"float", python_float_hex(field.value)};
    } else if constexpr (std::is_enum_v<Field>) {
        return {"str", sim_enum_value_text(field)};
    } else if constexpr (std::is_array_v<Field>) {
        return {"str", std::string(field)};
    } else {
        static_assert(false, "SimEnvConfig field type not covered by the sim_env_config.h rules");
    }
}

// Every field of the config in declaration order.
inline std::vector<FieldText> env_field_texts(const SimEnvConfig &config) {
    std::vector<FieldText> fields;
    template for (constexpr std::meta::info member : std::define_static_array(
                      std::meta::nonstatic_data_members_of(^^SimEnvConfig, std::meta::access_context::unchecked()))) {
        std::pair<std::string, std::string> text = field_value_text(config.[:member:]);
        fields.push_back({std::string(std::meta::identifier_of(member)), std::move(text.first), std::move(text.second)});
    }
    return fields;
}

// Sets config.<key> from a golden value (type: bool, int, float as hex, str, null). Fails on an unknown key.
inline void set_env_field(SimEnvConfig &config, std::string_view key, std::string_view type, std::string_view value) {
    bool found = false;
    template for (constexpr std::meta::info member : std::define_static_array(
                      std::meta::nonstatic_data_members_of(^^SimEnvConfig, std::meta::access_context::unchecked()))) {
        if (std::meta::identifier_of(member) == key) {
            found = true;
            parse_field_value(config.[:member:], key, type, value);
        }
    }
    SPC_CHECK(found, "SimEnvConfig has no field {}", key);
}

}  // namespace golden
