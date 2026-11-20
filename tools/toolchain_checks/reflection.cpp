// Toolchain check 2: C++26 reflection (GCC 16, -std=c++26 -freflection) can drive a config struct.
// One struct declaration is the only place a parameter is named: listing, printing and key=value overrides
// are generated from it. Exits non-zero if any expectation fails.
#include <charconv>
#include <cstdlib>
#include <meta>
#include <print>
#include <string>
#include <string_view>

struct TrainConfig {
    float learning_rate = 5e-4f;
    float gamma = 0.999f;
    int update_epochs = 3;
    bool anneal_lr = true;
};

// Calls visit(field_name, field_reference) for every data member of config, in declaration order.
template <class Config, class Visitor>
void for_each_field(Config &config, Visitor &&visit) {
    template for (constexpr std::meta::info member :
                  std::define_static_array(
                      std::meta::nonstatic_data_members_of(^^Config, std::meta::access_context::unchecked()))) {
        visit(std::meta::identifier_of(member), config.[:member:]);
    }
}

static bool parse_value(float &field, std::string_view text) {
    auto result = std::from_chars(text.data(), text.data() + text.size(), field);
    return result.ec == std::errc{} && result.ptr == text.data() + text.size();
}

static bool parse_value(int &field, std::string_view text) {
    auto result = std::from_chars(text.data(), text.data() + text.size(), field);
    return result.ec == std::errc{} && result.ptr == text.data() + text.size();
}

static bool parse_value(bool &field, std::string_view text) {
    field = text == "true";
    return text == "true" || text == "false";
}

enum class OverrideResult { applied, unknown_key, bad_value };

static OverrideResult apply_override(TrainConfig &config, std::string_view key, std::string_view value) {
    OverrideResult result = OverrideResult::unknown_key;
    for_each_field(config, [&](std::string_view field_name, auto &field) {
        if (field_name != key) return;
        result = parse_value(field, value) ? OverrideResult::applied : OverrideResult::bad_value;
    });
    return result;
}

static void expect(bool condition, std::string_view what) {
    if (condition) return;
    std::println(stderr, "reflection check FAILED: {}", what);
    std::exit(1);
}

int main() {
    TrainConfig config;

    std::string field_names;
    int field_count = 0;
    for_each_field(config, [&](std::string_view field_name, auto &) {
        field_names += field_name;
        field_names += ' ';
        ++field_count;
    });
    expect(field_count == 4, "four fields are visited");
    expect(field_names == "learning_rate gamma update_epochs anneal_lr ", "field names come out in declaration order");

    expect(apply_override(config, "learning_rate", "0.001") == OverrideResult::applied, "a float override applies");
    expect(config.learning_rate == 0.001f, "the float override changed the field");
    expect(apply_override(config, "update_epochs", "5") == OverrideResult::applied, "an int override applies");
    expect(config.update_epochs == 5, "the int override changed the field");
    expect(apply_override(config, "anneal_lr", "false") == OverrideResult::applied, "a bool override applies");
    expect(!config.anneal_lr, "the bool override changed the field");
    expect(apply_override(config, "learning_rat", "0.001") == OverrideResult::unknown_key, "a misspelled key is rejected");
    expect(apply_override(config, "update_epochs", "three") == OverrideResult::bad_value, "an unparsable value is rejected");
    expect(config.gamma == 0.999f, "an untouched field keeps its default");

    for_each_field(config, [](std::string_view field_name, auto &field) { std::println("  train.{} = {}", field_name, field); });
    std::println("reflection: ok (g++ {}.{}.{}, __cplusplus {}, __cpp_impl_reflection {})", __GNUC__, __GNUC_MINOR__,
                 __GNUC_PATCHLEVEL__, __cplusplus, __cpp_impl_reflection);
    return 0;
}
