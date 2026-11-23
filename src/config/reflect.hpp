// Reflection-driven access to configuration structs (C++26 reflection, GCC 16 with -freflection).
//
// A configuration parameter is declared exactly once, as a data member with a default value:
//
//     struct TrainConfig {
//         [[=cfg::positive]] int update_epochs = 3;
//         std::optional<double> vf_clip_coef;          // YAML null <-> std::nullopt
//         Precision precision = Precision::bfloat16;   // option text is the enumerator name
//     };
//
// Everything else (parsing "section.key=value" overrides and YAML scalars, printing, constraint checks, listing the
// keys) is generated from the declaration by the functions in this header.
//
// Supported member types
//   bool, int, int64_t, double                       scalars
//   std::string, char[N]                             strings (char[N] is for structs shared with C)
//   enums                                            scoped enum: option text = enumerator name
//                                                    C enum: enumerator name minus the type name in upper snake
//                                                    case, lower-cased (SimGoalSource: SIM_GOAL_SOURCE_GT_MAP ->
//                                                    "gt_map")
//   std::optional<T>, struct {bool has_value; T value;}   "null" <-> no value (the struct form is usable from C)
//   cfg::AutoOr<T>                                   "auto" <-> computed later from other parameters
//   any other struct                                 a section; its members are addressed as "section.member"
#pragma once

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <expected>
#include <format>
#include <meta>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace spc::cfg {

// Value constraints, attached to a member as an annotation: [[=cfg::positive]] int num_envs = 128;
// A parameter without a value (null) always passes; "auto" always passes.
enum class Constraint {
    positive,     // number > 0
    nonnegative,  // number >= 0
    probability,  // 0 <= number <= 1
    finite,       // not NaN, not infinite
    nonempty,     // string with at least one non-space character
};
inline constexpr Constraint positive = Constraint::positive;
inline constexpr Constraint nonnegative = Constraint::nonnegative;
inline constexpr Constraint probability = Constraint::probability;
inline constexpr Constraint finite = Constraint::finite;
inline constexpr Constraint nonempty = Constraint::nonempty;

// A parameter that is either the text "auto" or a value.
template <class Value>
struct AutoOr {
    bool is_auto = true;
    Value value{};

    static AutoOr automatic() { return {}; }
    static AutoOr of(Value value) { return {.is_auto = false, .value = value}; }
    bool operator==(const AutoOr &) const = default;
};

// ---- type classification

template <class Type>
inline constexpr bool is_std_optional = false;
template <class Value>
inline constexpr bool is_std_optional<std::optional<Value>> = true;

template <class Type>
inline constexpr bool is_auto_or = false;
template <class Value>
inline constexpr bool is_auto_or<AutoOr<Value>> = true;

// The C-compatible optional: struct { bool has_value; T value; }
template <class Type>
concept OptionalStruct = std::is_aggregate_v<Type> && !is_auto_or<Type> && requires(Type object) {
    { object.has_value } -> std::same_as<bool &>;
    object.value;
};

template <class Type>
inline constexpr bool is_char_array = false;
template <size_t capacity>
inline constexpr bool is_char_array<char[capacity]> = true;

template <class Type>
inline constexpr bool is_section =
    std::is_class_v<Type> && !std::is_same_v<Type, std::string> && !is_std_optional<Type> && !is_auto_or<Type> &&
    !OptionalStruct<Type>;

// ---- struct traversal

template <class Annotation>
consteval std::optional<Annotation> annotation_of_type(std::meta::info member) {
    for (std::meta::info annotation : std::meta::annotations_of_with_type(member, ^^Annotation)) {
        return std::meta::extract<Annotation>(annotation);
    }
    return std::nullopt;
}

// Calls visit(std::string_view member_name, member_reference, std::optional<Constraint>) for every data member of
// object, in declaration order. Sections are passed like any other member; the visitor decides whether to recurse.
template <class Struct, class Visitor>
void for_each_member(Struct &object, Visitor &&visit) {
    using Plain = std::remove_const_t<Struct>;
    template for (constexpr std::meta::info member :
                  std::define_static_array(
                      std::meta::nonstatic_data_members_of(^^Plain, std::meta::access_context::unchecked()))) {
        constexpr std::optional<Constraint> constraint = annotation_of_type<Constraint>(member);
        visit(std::meta::identifier_of(member), object.[:member:], constraint);
    }
}

// ---- enums

// For a C enum: the length of the prefix every enumerator carries, which is the type name in upper snake case
// plus an underscore (SimGoalRegenMode -> "SIM_GOAL_REGEN_MODE_"). The prefix comes from the type name, not from
// what the enumerators have in common, because options may share a first word (CONTROL_VEHICLES, CONTROL_SDC_ONLY).
// Returns npos when an enumerator does not start with that prefix.
template <class Enum>
consteval size_t c_enumerator_prefix_length() {
    std::string_view type_name = std::meta::identifier_of(std::meta::dealias(^^Enum));
    std::string prefix;
    for (size_t index = 0; index < type_name.size(); ++index) {
        char character = type_name[index];
        bool is_upper = character >= 'A' && character <= 'Z';
        bool previous_is_lower_or_digit =
            index > 0 && ((type_name[index - 1] >= 'a' && type_name[index - 1] <= 'z') ||
                          (type_name[index - 1] >= '0' && type_name[index - 1] <= '9'));
        if (is_upper && previous_is_lower_or_digit) prefix += '_';
        prefix += (character >= 'a' && character <= 'z') ? (char) (character - 'a' + 'A') : character;
    }
    prefix += '_';
    for (std::meta::info enumerator : std::meta::enumerators_of(^^Enum)) {
        if (!std::meta::identifier_of(enumerator).starts_with(prefix)) return std::string_view::npos;
    }
    return prefix.size();
}

// Option text of one enumerator name (see the header comment for the two naming rules).
template <class Enum>
std::string enum_option_text(std::string_view enumerator_name) {
    if constexpr (std::is_scoped_enum_v<Enum>) {
        return std::string(enumerator_name);
    } else {
        constexpr size_t prefix_length = c_enumerator_prefix_length<Enum>();
        static_assert(prefix_length != std::string_view::npos,
                      "every enumerator of a C config enum must start with the type name in upper snake case");
        std::string text(enumerator_name.substr(prefix_length));
        for (char &character : text) {
            if (character >= 'A' && character <= 'Z') character = (char) (character - 'A' + 'a');
        }
        return text;
    }
}

template <class Enum>
std::string enum_to_text(Enum value) {
    std::string text;
    template for (constexpr std::meta::info enumerator : std::define_static_array(std::meta::enumerators_of(^^Enum))) {
        if (text.empty() && value == [:enumerator:]) text = enum_option_text<Enum>(std::meta::identifier_of(enumerator));
    }
    if (text.empty()) text = std::format("<invalid enum value {}>", (long long) value);
    return text;
}

template <class Enum>
std::string enum_options_text() {
    std::string options;
    template for (constexpr std::meta::info enumerator : std::define_static_array(std::meta::enumerators_of(^^Enum))) {
        if (!options.empty()) options += ", ";
        options += enum_option_text<Enum>(std::meta::identifier_of(enumerator));
    }
    return options;
}

template <class Enum>
bool enum_from_text(Enum &value, std::string_view text) {
    bool found = false;
    template for (constexpr std::meta::info enumerator : std::define_static_array(std::meta::enumerators_of(^^Enum))) {
        if (!found && text == enum_option_text<Enum>(std::meta::identifier_of(enumerator))) {
            value = [:enumerator:];
            found = true;
        }
    }
    return found;
}

// ---- scalar text <-> value

using ParseResult = std::expected<void, std::string>;

inline bool is_null_text(std::string_view text) {
    return text == "null" || text == "~" || text == "None" || text.empty();
}

// Removes one pair of matching single or double quotes; handles the escapes of a double-quoted YAML scalar that the
// writer below produces (\" and \\).
inline std::string unquote(std::string_view text) {
    if (text.size() >= 2 && text.front() == '\'' && text.back() == '\'') {
        std::string result;
        for (size_t index = 1; index + 1 < text.size(); ++index) {
            result += text[index];
            if (text[index] == '\'' && index + 2 < text.size() && text[index + 1] == '\'') ++index;  // '' -> '
        }
        return result;
    }
    if (text.size() >= 2 && text.front() == '"' && text.back() == '"') {
        std::string result;
        for (size_t index = 1; index + 1 < text.size(); ++index) {
            if (text[index] == '\\' && index + 2 < text.size()) ++index;
            result += text[index];
        }
        return result;
    }
    return std::string(text);
}

inline ParseResult parse_scalar(bool &field, std::string_view text) {
    if (text == "true" || text == "True") {
        field = true;
    } else if (text == "false" || text == "False") {
        field = false;
    } else {
        return std::unexpected(std::format("'{}' is not a boolean (true or false)", text));
    }
    return {};
}

template <std::integral Integer>
    requires(!std::same_as<Integer, bool>)
ParseResult parse_scalar(Integer &field, std::string_view text) {
    Integer parsed{};
    auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), parsed);
    if (error == std::errc{} && end == text.data() + text.size()) {
        field = parsed;
        return {};
    }
    // Accept an integer written in float notation, for example total_timesteps=1e9.
    double as_double = 0.0;
    auto [double_end, double_error] = std::from_chars(text.data(), text.data() + text.size(), as_double);
    bool is_whole_number = double_error == std::errc{} && double_end == text.data() + text.size() &&
                           std::isfinite(as_double) && as_double == std::floor(as_double);
    if (is_whole_number && std::abs(as_double) < 9.0e15 &&
        as_double >= (double) std::numeric_limits<Integer>::min() &&
        as_double <= (double) std::numeric_limits<Integer>::max()) {
        field = (Integer) as_double;
        return {};
    }
    return std::unexpected(std::format("'{}' is not an integer in range", text));
}

inline ParseResult parse_scalar(double &field, std::string_view text) {
    if (text == ".inf" || text == "inf") {
        field = INFINITY;
        return {};
    }
    if (text == "-.inf" || text == "-inf") {
        field = -INFINITY;
        return {};
    }
    if (!text.empty() && text.front() == '+') text.remove_prefix(1);
    double parsed = 0.0;
    auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), parsed);
    if (error != std::errc{} || end != text.data() + text.size()) {
        return std::unexpected(std::format("'{}' is not a number", text));
    }
    field = parsed;
    return {};
}

inline ParseResult parse_scalar(std::string &field, std::string_view text) {
    field = unquote(text);
    return {};
}

template <size_t capacity>
ParseResult parse_scalar(char (&field)[capacity], std::string_view text) {
    std::string value = unquote(text);
    if (value.size() + 1 > capacity) {
        return std::unexpected(std::format("text of {} characters does not fit into {} bytes", value.size(), capacity));
    }
    std::memset(field, 0, capacity);
    std::memcpy(field, value.data(), value.size());
    return {};
}

template <class Enum>
    requires std::is_enum_v<Enum>
ParseResult parse_scalar(Enum &field, std::string_view text) {
    if (enum_from_text(field, unquote(text))) return {};
    return std::unexpected(std::format("'{}' is not one of: {}", text, enum_options_text<Enum>()));
}

template <class Value>
ParseResult parse_scalar(std::optional<Value> &field, std::string_view text) {
    if (is_null_text(text)) {
        field.reset();
        return {};
    }
    Value value{};
    ParseResult result = parse_scalar(value, text);
    if (result) field = std::move(value);
    return result;
}

template <OptionalStruct Optional>
ParseResult parse_scalar(Optional &field, std::string_view text) {
    if (is_null_text(text)) {
        field.has_value = false;
        field.value = {};
        return {};
    }
    ParseResult result = parse_scalar(field.value, text);
    if (result) field.has_value = true;
    return result;
}

template <class Value>
ParseResult parse_scalar(AutoOr<Value> &field, std::string_view text) {
    if (text == "auto") {
        field = AutoOr<Value>::automatic();
        return {};
    }
    Value value{};
    ParseResult result = parse_scalar(value, text);
    if (result) field = AutoOr<Value>::of(value);
    return result;
}

// A YAML plain scalar would be read back as something else (number, bool, null, date) or break the line structure.
// The readers that count are this file's own and PyYAML (YAML 1.1), which the reference's tooling reads a run's
// config.yaml with and whose reading the wandb uploader follows (src/wandb/run_data.hpp). Quoting more than needed
// costs nothing: quoted text is text for every reader.
inline bool string_needs_quotes(std::string_view text) {
    if (text.empty() || text == "auto" || text == "=" || text == "<<") return true;
    if (text.front() == ' ' || text.back() == ' ') return true;
    // null and the booleans of YAML 1.1 in any capitalisation (PyYAML: yes, No, ON, True, NULL, ~, ...), and the
    // words this file's own reader takes for null
    std::string lower(text);
    for (char &character : lower) {
        if (character >= 'A' && character <= 'Z') character = (char) (character - 'A' + 'a');
    }
    for (std::string_view word : {"null", "~", "none", "true", "false", "yes", "no", "on", "off", "y", "n"}) {
        if (lower == word) return true;
    }
    // What starts like a number is one for some reader: decimal and scientific numbers, octal (017), hexadecimal
    // (0x1f), digit groups (1_000), base 60 (1:30), .inf and .nan, and dates (2026-11-21).
    char first = text.front();
    if ((first >= '0' && first <= '9') || first == '+' || first == '-' || first == '.') return true;
    // inf, nan and infinity as words
    double ignored = 0.0;
    auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), ignored);
    if (error == std::errc{} && end == text.data() + text.size()) return true;
    return text.find_first_of(":#'\"{}[],&*!|>%@`\\\n") != std::string_view::npos;
}

inline std::string format_scalar(bool field) { return field ? "true" : "false"; }

template <std::integral Integer>
    requires(!std::same_as<Integer, bool>)
std::string format_scalar(Integer field) {
    return std::format("{}", field);
}

// Shortest text that parses back to the same double and that every YAML reader takes for a float. Like Python's
// repr it uses plain notation for moderate magnitudes (0.0005, 20.0) and scientific notation otherwise (2.5e-05,
// 1.0e+16). The mantissa always has a point: PyYAML, which the reference's tooling reads a run's config.yaml with,
// follows YAML 1.1, where "1e-08" is a string and "1.0e-08" a float (yaml.dump writes the latter too).
inline std::string format_scalar(double field) {
    if (std::isnan(field)) return ".nan";
    if (std::isinf(field)) return field > 0 ? ".inf" : "-.inf";
    char buffer[64];
    double magnitude = std::abs(field);
    bool plain = magnitude == 0.0 || (magnitude >= 1e-4 && magnitude < 1e16);
    auto [end, error] = std::to_chars(buffer, buffer + sizeof buffer, field,
                                      plain ? std::chars_format::fixed : std::chars_format::scientific);
    std::string text(buffer, end);
    if (text.find('.') == std::string::npos) text.insert(std::min(text.find('e'), text.size()), ".0");
    return text;
}

inline std::string format_scalar(std::string_view field) {
    if (!string_needs_quotes(field)) return std::string(field);
    std::string quoted = "\"";
    for (char character : field) {
        if (character == '"' || character == '\\') quoted += '\\';
        quoted += character;
    }
    return quoted + "\"";
}

inline std::string format_scalar(const std::string &field) { return format_scalar(std::string_view(field)); }

template <size_t capacity>
std::string format_scalar(const char (&field)[capacity]) {
    return format_scalar(std::string_view(field, strnlen(field, capacity)));
}

template <class Enum>
    requires std::is_enum_v<Enum>
std::string format_scalar(Enum field) {
    return enum_to_text(field);
}

template <class Value>
std::string format_scalar(const std::optional<Value> &field) {
    return field ? format_scalar(*field) : "null";
}

template <OptionalStruct Optional>
std::string format_scalar(const Optional &field) {
    return field.has_value ? format_scalar(field.value) : "null";
}

template <class Value>
std::string format_scalar(const AutoOr<Value> &field) {
    return field.is_auto ? "auto" : format_scalar(field.value);
}

// ---- constraints

inline std::optional<std::string> constraint_violation(Constraint constraint, double value) {
    switch (constraint) {
        case Constraint::positive:
            if (!(std::isfinite(value) && value > 0)) return "must be positive";
            break;
        case Constraint::nonnegative:
            if (!(std::isfinite(value) && value >= 0)) return "must be non-negative";
            break;
        case Constraint::probability:
            if (!(value >= 0.0 && value <= 1.0)) return "must be in [0, 1]";
            break;
        case Constraint::finite:
            if (!std::isfinite(value)) return "must be finite";
            break;
        case Constraint::nonempty:
            return "the nonempty constraint applies to strings only";
    }
    return std::nullopt;
}

inline std::optional<std::string> constraint_violation(Constraint constraint, std::string_view value) {
    if (constraint != Constraint::nonempty) return "this constraint applies to numbers only";
    if (value.find_first_not_of(" \t") == std::string_view::npos) return "must be a non-empty string";
    return std::nullopt;
}

template <class Field>
std::optional<std::string> check_constraint(Constraint constraint, const Field &field) {
    if constexpr (is_std_optional<Field>) {
        return field ? check_constraint(constraint, *field) : std::nullopt;
    } else if constexpr (OptionalStruct<Field>) {
        return field.has_value ? check_constraint(constraint, field.value) : std::nullopt;
    } else if constexpr (is_auto_or<Field>) {
        return field.is_auto ? std::nullopt : check_constraint(constraint, field.value);
    } else if constexpr (std::is_arithmetic_v<Field>) {
        return constraint_violation(constraint, (double) field);
    } else if constexpr (std::is_same_v<Field, std::string>) {
        return constraint_violation(constraint, std::string_view(field));
    } else if constexpr (is_char_array<Field>) {
        return constraint_violation(constraint, std::string_view(field, strnlen(field, sizeof field)));
    } else {
        return "this member type cannot carry a constraint";
    }
}

// ---- whole-struct operations

// One addressable parameter: "train.learning_rate" with its current value as text.
struct KeyValue {
    std::string path;
    std::string value_text;
};

template <class Struct>
void collect_key_values(const Struct &object, const std::string &path_prefix, std::vector<KeyValue> &out) {
    for_each_member(object, [&](std::string_view name, const auto &member, std::optional<Constraint>) {
        using Member = std::remove_cvref_t<decltype(member)>;
        std::string path = path_prefix.empty() ? std::string(name) : path_prefix + "." + std::string(name);
        if constexpr (is_section<Member>) {
            collect_key_values(member, path, out);
        } else {
            out.push_back({std::move(path), format_scalar(member)});
        }
    });
}

enum class SetStatus { applied, unknown_key, bad_value };
struct SetResult {
    SetStatus status = SetStatus::unknown_key;
    std::string message;  // for bad_value: why the text was rejected
};

// Sets the parameter addressed by path ("section.key" or "key") from its text form.
template <class Struct>
SetResult set_by_path(Struct &object, std::string_view path, std::string_view value_text) {
    size_t dot = path.find('.');
    std::string_view head = path.substr(0, dot);
    std::string_view tail = dot == std::string_view::npos ? std::string_view{} : path.substr(dot + 1);
    SetResult result;
    for_each_member(object, [&](std::string_view name, auto &member, std::optional<Constraint>) {
        if (name != head) return;
        using Member = std::remove_cvref_t<decltype(member)>;
        if constexpr (is_section<Member>) {
            if (!tail.empty()) result = set_by_path(member, tail, value_text);
        } else {
            if (!tail.empty()) return;  // "scalar.something" addresses nothing
            ParseResult parsed = parse_scalar(member, value_text);
            result.status = parsed ? SetStatus::applied : SetStatus::bad_value;
            if (!parsed) result.message = parsed.error();
        }
    });
    return result;
}

// Appends "path: message" for every member whose annotated constraint is violated.
template <class Struct>
void collect_constraint_violations(const Struct &object, const std::string &path_prefix,
                                   std::vector<std::string> &violations) {
    for_each_member(object, [&](std::string_view name, const auto &member, std::optional<Constraint> constraint) {
        using Member = std::remove_cvref_t<decltype(member)>;
        std::string path = path_prefix.empty() ? std::string(name) : path_prefix + "." + std::string(name);
        if constexpr (is_section<Member>) {
            collect_constraint_violations(member, path, violations);
        } else {
            if (!constraint) return;
            if (std::optional<std::string> violation = check_constraint(*constraint, member)) {
                violations.push_back(std::format("{}: {} (value {})", path, *violation, format_scalar(member)));
            }
        }
    });
}

}  // namespace spc::cfg
