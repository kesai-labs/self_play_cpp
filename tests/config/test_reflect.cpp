// Unit tests of the generic reflection machinery in src/config/reflect.hpp on a struct that uses every member kind.
#include "config/reflect.hpp"
#include "tests/harness/test_harness.hpp"

namespace {

using namespace spc;

// A C-style enum as the simulator header declares them: option text = name minus the common prefix, lower-cased.
typedef enum SampleBehavior { SAMPLE_BEHAVIOR_IGNORE = 0, SAMPLE_BEHAVIOR_STOP = 1, SAMPLE_BEHAVIOR_STATIC = 7 } SampleBehavior;
enum class SampleScoped { relu, tanh, Mixed_Case };
struct SampleOptionalDouble {
    bool has_value;
    double value;
};

struct SampleInner {
    [[=cfg::probability]] double gamma = 0.999;
    [[=cfg::nonempty]] std::string data_dir = "experiments";
    cfg::AutoOr<int64_t> batch_size = cfg::AutoOr<int64_t>::automatic();
};

struct SampleConfig {
    bool flag = true;
    [[=cfg::positive]] int count = 128;
    [[=cfg::positive]] int64_t big = 1000000000000;
    [[=cfg::nonnegative]] double rate = 0.0005;
    std::string name = "default_run";
    char map_dir[32] = "maps/carla";
    SampleBehavior behavior = SAMPLE_BEHAVIOR_STOP;
    SampleScoped scoped = SampleScoped::tanh;
    [[=cfg::positive]] std::optional<int> stop_after;
    SampleOptionalDouble max_speed = {false, 0.0};
    SampleInner inner;
};

std::string value_of(const SampleConfig &config, std::string_view path) {
    std::vector<cfg::KeyValue> key_values;
    cfg::collect_key_values(config, "", key_values);
    for (const cfg::KeyValue &key_value : key_values) {
        if (key_value.path == path) return key_value.value_text;
    }
    return "<missing>";
}

}  // namespace

TEST_CASE(members_are_listed_in_declaration_order_with_section_paths) {
    SampleConfig config;
    std::vector<cfg::KeyValue> key_values;
    cfg::collect_key_values(config, "", key_values);
    std::vector<std::string> paths;
    for (const cfg::KeyValue &key_value : key_values) paths.push_back(key_value.path);
    std::vector<std::string> expected = {"flag",      "count",      "big",        "rate",        "name",
                                         "map_dir",   "behavior",   "scoped",     "stop_after",  "max_speed",
                                         "inner.gamma", "inner.data_dir", "inner.batch_size"};
    CHECK_EQ(paths.size(), expected.size());
    for (size_t index = 0; index < std::min(paths.size(), expected.size()); ++index) CHECK_EQ(paths[index], expected[index]);
}

TEST_CASE(defaults_format_as_yaml_scalars) {
    SampleConfig config;
    CHECK_EQ(value_of(config, "flag"), "true");
    CHECK_EQ(value_of(config, "count"), "128");
    CHECK_EQ(value_of(config, "big"), "1000000000000");
    CHECK_EQ(value_of(config, "rate"), "0.0005");
    CHECK_EQ(value_of(config, "name"), "default_run");
    CHECK_EQ(value_of(config, "map_dir"), "maps/carla");
    CHECK_EQ(value_of(config, "behavior"), "stop");
    CHECK_EQ(value_of(config, "scoped"), "tanh");
    CHECK_EQ(value_of(config, "stop_after"), "null");
    CHECK_EQ(value_of(config, "max_speed"), "null");
    CHECK_EQ(value_of(config, "inner.gamma"), "0.999");
    CHECK_EQ(value_of(config, "inner.batch_size"), "auto");
}

// What PyYAML (YAML 1.1) takes for a float among the texts format_scalar can produce: sign, digits, a point,
// digits, and then nothing or an exponent with its sign. "1e-08" and "1.0e8" are strings there.
bool reads_as_a_float_in_yaml_1_1(std::string_view text) {
    size_t at = 0;
    auto digits = [&] {
        size_t start = at;
        while (at < text.size() && text[at] >= '0' && text[at] <= '9') at++;
        return at - start;
    };
    if (at < text.size() && (text[at] == '-' || text[at] == '+')) at++;
    if (digits() == 0 || at == text.size() || text[at++] != '.') return false;
    digits();
    if (at == text.size()) return true;
    if (text[at++] != 'e' || at == text.size() || (text[at] != '-' && text[at] != '+')) return false;
    at++;
    return digits() > 0 && at == text.size();
}

TEST_CASE(doubles_keep_a_float_marker_and_round_trip) {
    CHECK_EQ(cfg::format_scalar(20.0), "20.0");
    CHECK_EQ(cfg::format_scalar(0.0001), "0.0001");
    CHECK_EQ(cfg::format_scalar(2.5e-05), "2.5e-05");
    CHECK_EQ(cfg::format_scalar(1.0e-08), "1.0e-08");  // train.adam_eps; "1e-08" is a string for PyYAML
    CHECK_EQ(cfg::format_scalar(-1.0e-08), "-1.0e-08");
    CHECK_EQ(cfg::format_scalar(1.0e16), "1.0e+16");
    CHECK(reads_as_a_float_in_yaml_1_1("1.0e-08"));
    CHECK(!reads_as_a_float_in_yaml_1_1("1e-08"));
    CHECK(!reads_as_a_float_in_yaml_1_1("1.0e8"));
    CHECK(!reads_as_a_float_in_yaml_1_1("20"));
    for (double value : {0.1, 1.0 / 3.0, 2.5e-05, 1e-8, 36.11, 123456789.125, -0.0, 0.0, 1e16, 1e15, 9.999999999999998e15,
                         1e-4, 9.9e-5, 3e-5, -7e22, 1e-300, 5e-324, 1.7976931348623157e308, 6.0, -128.0}) {
        const std::string text = cfg::format_scalar(value);
        test::note(text);
        CHECK(reads_as_a_float_in_yaml_1_1(text));
        double parsed = 12345.0;
        CHECK(cfg::parse_scalar(parsed, text).has_value());
        CHECK_EQ(parsed, value);
    }
}

TEST_CASE(set_by_path_parses_every_member_kind) {
    SampleConfig config;
    auto set = [&](std::string_view path, std::string_view text) { return cfg::set_by_path(config, path, text).status; };
    CHECK(set("flag", "false") == cfg::SetStatus::applied);
    CHECK_EQ(config.flag, false);
    CHECK(set("count", "16") == cfg::SetStatus::applied);
    CHECK_EQ(config.count, 16);
    CHECK(set("big", "1e9") == cfg::SetStatus::applied);
    CHECK_EQ(config.big, (int64_t) 1000000000);
    CHECK(set("rate", "1.0e-08") == cfg::SetStatus::applied);
    CHECK_EQ(config.rate, 1.0e-08);
    CHECK(set("name", "\"quoted: name\"") == cfg::SetStatus::applied);
    CHECK_EQ(config.name, "quoted: name");
    CHECK(set("map_dir", "resources/carla") == cfg::SetStatus::applied);
    CHECK_EQ(std::string(config.map_dir), "resources/carla");
    CHECK(set("behavior", "static") == cfg::SetStatus::applied);
    CHECK(config.behavior == SAMPLE_BEHAVIOR_STATIC);
    CHECK(set("behavior", "ignore") == cfg::SetStatus::applied);
    CHECK(config.behavior == SAMPLE_BEHAVIOR_IGNORE);
    CHECK(set("scoped", "Mixed_Case") == cfg::SetStatus::applied);
    CHECK(config.scoped == SampleScoped::Mixed_Case);
    CHECK(set("stop_after", "8") == cfg::SetStatus::applied);
    CHECK(config.stop_after == std::optional<int>(8));
    CHECK(set("stop_after", "null") == cfg::SetStatus::applied);
    CHECK(!config.stop_after.has_value());
    CHECK(set("max_speed", "13.5") == cfg::SetStatus::applied);
    CHECK(config.max_speed.has_value);
    CHECK_EQ(config.max_speed.value, 13.5);
    CHECK(set("max_speed", "null") == cfg::SetStatus::applied);
    CHECK(!config.max_speed.has_value);
    CHECK(set("inner.batch_size", "65536") == cfg::SetStatus::applied);
    CHECK(config.inner.batch_size == cfg::AutoOr<int64_t>::of(65536));
    CHECK(set("inner.batch_size", "auto") == cfg::SetStatus::applied);
    CHECK(config.inner.batch_size.is_auto);
}

TEST_CASE(set_by_path_rejects_unknown_keys_and_bad_values) {
    SampleConfig config;
    auto set = [&](std::string_view path, std::string_view text) { return cfg::set_by_path(config, path, text).status; };
    CHECK(set("cnt", "1") == cfg::SetStatus::unknown_key);
    CHECK(set("inner", "1") == cfg::SetStatus::unknown_key);
    CHECK(set("inner.gama", "1") == cfg::SetStatus::unknown_key);
    CHECK(set("count.deeper", "1") == cfg::SetStatus::unknown_key);
    CHECK(set("flag", "yes") == cfg::SetStatus::bad_value);
    CHECK(set("count", "1.5") == cfg::SetStatus::bad_value);
    CHECK(set("count", "99999999999") == cfg::SetStatus::bad_value);
    CHECK(set("count", "") == cfg::SetStatus::bad_value);
    CHECK(set("rate", "fast") == cfg::SetStatus::bad_value);
    CHECK(set("behavior", "STOP") == cfg::SetStatus::bad_value);
    CHECK(set("scoped", "gelu") == cfg::SetStatus::bad_value);
    CHECK(set("map_dir", "a/path/that/is/far/too/long/for/the/buffer") == cfg::SetStatus::bad_value);
    // nothing was changed by the rejected assignments
    CHECK_EQ(config.count, 128);
    CHECK_EQ(std::string(config.map_dir), "maps/carla");
    CHECK(config.behavior == SAMPLE_BEHAVIOR_STOP);
}

TEST_CASE(strings_that_would_change_type_are_quoted) {
    CHECK_EQ(cfg::format_scalar(std::string("plain_text")), "plain_text");
    CHECK_EQ(cfg::format_scalar(std::string("")), "\"\"");
    CHECK_EQ(cfg::format_scalar(std::string("null")), "\"null\"");
    CHECK_EQ(cfg::format_scalar(std::string("123")), "\"123\"");
    CHECK_EQ(cfg::format_scalar(std::string("a: b")), "\"a: b\"");
    // Text that Python's YAML reader (PyYAML, YAML 1.1) would take for a boolean, null, a number or a date. The
    // reference's tooling reads a run's config.yaml with it, and the wandb uploader types settings as it does.
    for (const char *text : {"yes", "No", "ON", "off", "True", "FALSE", "Null", "NULL", "None", "~", "y", "N",
                             "0085", "0x1F", "0b101", "1_000", "1e5", ".5", "-.inf", ".nan", "+1", "-relative/path",
                             "2026-11-21", "3d_model", "./runs/a", "inf", "NaN", "=", "<<", " padded", "padded "}) {
        std::string quoted = cfg::format_scalar(std::string(text));
        if (quoted != std::format("\"{}\"", text)) test::note(std::format("'{}' is written as {}", text, quoted));
        CHECK_EQ(quoted, std::format("\"{}\"", text));
        std::string read_back;
        CHECK(cfg::parse_scalar(read_back, quoted).has_value());
        CHECK_EQ(read_back, text);
    }
    // ordinary names and paths stay as they are
    for (const char *text : {"Drive", "runs/cpp_k_scaled_0085_1000", "k_scaled_0085_1000", "a-b.c", "/abs/path_1", "yesterday",
                             "nonsense", "online", "truthy", "x0085", "e5"}) {
        CHECK_EQ(cfg::format_scalar(std::string(text)), text);
    }
    std::string round_trip;
    CHECK(cfg::parse_scalar(round_trip, cfg::format_scalar(std::string("say \"hi\" \\ there"))).has_value());
    CHECK_EQ(round_trip, "say \"hi\" \\ there");
}

TEST_CASE(constraints_report_violations_with_paths) {
    SampleConfig config;
    std::vector<std::string> violations;
    cfg::collect_constraint_violations(config, "", violations);
    CHECK_EQ(violations.size(), (size_t) 0);

    config.count = 0;
    config.rate = -1.0;
    config.stop_after = 0;
    config.inner.gamma = 1.5;
    config.inner.data_dir = "  ";
    cfg::collect_constraint_violations(config, "", violations);
    CHECK_EQ(violations.size(), (size_t) 5);
    if (violations.size() == 5) {
        CHECK(violations[0].starts_with("count: must be positive"));
        CHECK(violations[1].starts_with("rate: must be non-negative"));
        CHECK(violations[2].starts_with("stop_after: must be positive"));
        CHECK(violations[3].starts_with("inner.gamma: must be in [0, 1]"));
        CHECK(violations[4].starts_with("inner.data_dir: must be a non-empty string"));
    }
}
