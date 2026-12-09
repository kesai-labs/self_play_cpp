// Tests of src/wandb/run_data: the settings as Python's YAML reader types them (golden files made with PyYAML),
// metrics lines, the run-time clock, history lines and the summary.
#include "io/json.hpp"
#include "io/jsonl_writer.hpp"
#include "tests/harness/test_harness.hpp"
#include "tests/wandb/wandb_test_util.hpp"
#include "wandb/run_data.hpp"

#include <limits>

namespace {

// A YAML scalar as JSON text, or "error: <text>".
std::string typed(std::string_view yaml_scalar) {
    std::expected<spc::JsonValue, std::string> value = spc::wandb_value_of_yaml_scalar(yaml_scalar);
    return value ? spc::json_write(*value) : "error: " + value.error();
}

std::string config_of(std::string_view yaml_text) {
    std::expected<std::string, std::string> config = spc::wandb_config_json_from_yaml(yaml_text);
    return config ? *config : "error: " + config.error();
}

spc::MetricsRow row_at(int64_t step, double wall_time, std::optional<double> rollout_seconds = std::nullopt,
                       std::optional<double> update_seconds = std::nullopt) {
    spc::MetricsRow row;
    row.step = step;
    row.wall_time = wall_time;
    spc::json_object_set(row.metrics, "SPS", spc::json_number(1000.0));
    if (rollout_seconds) spc::json_object_set(row.metrics, "profile/rollout_seconds", spc::json_number(*rollout_seconds));
    if (update_seconds) spc::json_object_set(row.metrics, "profile/update_seconds", spc::json_number(*update_seconds));
    return row;
}

bool contains(std::string_view text, std::string_view part) { return text.find(part) != std::string_view::npos; }

}  // namespace

TEST_CASE(yaml_scalars_are_typed_as_pyyaml_types_them) {
    // null
    for (const char *text : {"", "~", "null", "Null", "NULL"}) CHECK_EQ(typed(text), "null");
    // booleans, in every spelling PyYAML knows
    for (const char *text : {"true", "True", "TRUE", "yes", "Yes", "YES", "on", "On", "ON"}) CHECK_EQ(typed(text), "true");
    for (const char *text : {"false", "False", "FALSE", "no", "No", "NO", "off", "Off", "OFF"}) CHECK_EQ(typed(text), "false");
    // words that only look like them stay text
    for (const char *text : {"y", "n", "tRue", "nil", "none", "None", "Yes."}) CHECK_EQ(typed(text), std::format("\"{}\"", text));
    // integers
    CHECK_EQ(typed("0"), "0");
    CHECK_EQ(typed("-0"), "0");
    CHECK_EQ(typed("42"), "42");
    CHECK_EQ(typed("-17"), "-17");
    CHECK_EQ(typed("+17"), "17");
    CHECK_EQ(typed("9223372036854775807"), "9223372036854775807");
    CHECK_EQ(typed("-9223372036854775808"), "-9223372036854775808");
    CHECK(typed("9223372036854775808").starts_with("error: the integer"));
    // numbers: a point is needed, and an exponent needs its sign
    // (the JSON writer prints the shortest text that reads back as the same double: 0.0005 is 5e-04)
    CHECK_EQ(typed("0.0005"), "5e-04");
    CHECK_EQ(typed("20.0"), "20.0");
    CHECK_EQ(typed("-1.5"), "-1.5");
    CHECK_EQ(typed("+1.5"), "1.5");
    CHECK_EQ(typed("1."), "1.0");
    CHECK_EQ(typed(".5"), "0.5");
    CHECK_EQ(typed("1.0e-08"), "1e-08");
    CHECK_EQ(typed("2.5e-05"), "2.5e-05");
    CHECK_EQ(typed("1.0e+16"), "1e+16");
    CHECK_EQ(typed("1.0E+3"), "1000.0");
    // Numbers PyYAML would read as text (no point, or no sign in the exponent). This trainer wrote adam_eps as
    // 1e-08 until 2026-11-21, and its writer quotes every text that reads as a number.
    CHECK_EQ(typed("1e-08"), "1e-08");
    CHECK_EQ(typed("1e+16"), "1e+16");
    CHECK_EQ(typed("1e5"), "1e+05");
    CHECK_EQ(typed("1.5e3"), "1500.0");
    CHECK_EQ(typed("-.5"), "-0.5");
    CHECK_EQ(typed("+.5e-3"), "5e-04");
    // words for numbers, and numbers no double can hold, stay text
    CHECK_EQ(typed("inf"), "\"inf\"");
    CHECK_EQ(typed("nan"), "\"nan\"");
    CHECK_EQ(typed("-infinity"), "\"-infinity\"");
    CHECK(typed("1.0e+999").starts_with("error: "));
    // infinities and NaN have no JSON number
    CHECK_EQ(typed(".inf"), "\"Infinity\"");
    CHECK_EQ(typed("-.inf"), "\"-Infinity\"");
    CHECK_EQ(typed(".nan"), "\"NaN\"");
    // quoted text is text, whatever it looks like
    CHECK_EQ(typed("\"\""), "\"\"");
    CHECK_EQ(typed("\"true\""), "\"true\"");
    CHECK_EQ(typed("\"0085\""), "\"0085\"");
    CHECK_EQ(typed("\"a \\\"quoted\\\" back\\\\slash\""), "\"a \\\"quoted\\\" back\\\\slash\"");
    CHECK_EQ(typed("'it''s'"), "\"it's\"");
    CHECK_EQ(typed("'1.5'"), "\"1.5\"");
    // plain text
    CHECK_EQ(typed("Drive"), "\"Drive\"");
    CHECK_EQ(typed("auto"), "\"auto\"");
    CHECK_EQ(typed("runs/cpp_k_scaled_0085_1000"), "\"runs/cpp_k_scaled_0085_1000\"");
    CHECK_EQ(typed("/cephfs/home/user/maps_v21"), "\"/cephfs/home/user/maps_v21\"");
    CHECK_EQ(typed("3d_model"), "\"3d_model\"");
    CHECK_EQ(typed("-relative/path"), "\"-relative/path\"");
    CHECK_EQ(typed("k_scaled_0085_1000"), "\"k_scaled_0085_1000\"");
}

TEST_CASE(number_forms_the_config_writer_never_produces_are_errors_not_guesses) {
    // PyYAML reads these as numbers or dates (octal 8.5, hexadecimal, digit groups, base 60, no exponent sign...)
    for (const char *text : {"0085", "0755", "-012", "00.5", "0x1F", "0b101", "0o17", "1_000", "1:30", "2026-11-21", "12:30:00", "1.2.3", "1e5x"}) {
        std::string result = typed(text);
        if (!result.starts_with("error: ")) test::note(std::format("'{}' was read as {}", text, result));
        CHECK(result.starts_with("error: "));
        CHECK(contains(result, text));
    }
    // unusable quotes
    CHECK(typed("\"open").starts_with("error: "));
    CHECK(typed("'open").starts_with("error: "));
    CHECK(typed("\"").starts_with("error: "));
    CHECK(typed("\"a\\nb\"").starts_with("error: "));
    CHECK(typed("\"a\"b\"").starts_with("error: "));
    CHECK(typed("'a'b'").starts_with("error: "));
}

TEST_CASE(settings_become_values_under_their_sections) {
    CHECK_EQ(config_of("run_name: k_scaled\nwandb: true\ntag: null\n"
                       "train:\n  learning_rate: 0.0005\n  seed: 1000\n  data_dir: \"runs/k\"\n"
                       "extensions:\n  encoder_norm: rms_norm\n"),
             "{\"run_name\":{\"value\":\"k_scaled\"},\"wandb\":{\"value\":true},\"tag\":{\"value\":null},"
             "\"train\":{\"value\":{\"learning_rate\":5e-04,\"seed\":1000,\"data_dir\":\"runs/k\"}},"
             "\"extensions\":{\"value\":{\"encoder_norm\":\"rms_norm\"}}}");
    CHECK_EQ(config_of(""), "{}");
    CHECK_EQ(config_of("# only a comment\n\n"), "{}");
    // errors name the line and the setting
    CHECK_EQ(config_of("a: 1\ntrain:\n  seed: 0x10\n"),
             "error: line 3 (train.seed): '0x10' is a number or date in a form this trainer's config writer does not "
             "produce; quote it if it is text");
    CHECK(config_of("a: 1\na: 2\n").starts_with("error: line 2: 'a' appears twice"));
    CHECK(config_of("train:\n  seed: 1\n  seed: 2\n").starts_with("error: line 3: 'train.seed' appears twice"));
    CHECK(config_of("list:\n  - 1\n").starts_with("error: "));
}

TEST_CASE(one_setting_can_be_read_by_its_path) {
    const char *yaml = "run_name: k_scaled\nwandb: true\ntag: null\ntrain:\n  total_timesteps: 1000000000000\n  rate: 1.0e-08\n";
    auto read = [&](std::string_view path) {
        std::expected<std::optional<spc::JsonValue>, std::string> value = spc::wandb_setting_from_yaml(yaml, path);
        if (!value) return "error: " + value.error();
        return value->has_value() ? spc::json_write(**value) : std::string("<absent>");
    };
    CHECK_EQ(read("run_name"), "\"k_scaled\"");
    CHECK_EQ(read("wandb"), "true");
    CHECK_EQ(read("tag"), "null");
    CHECK_EQ(read("train.total_timesteps"), "1000000000000");
    CHECK_EQ(read("train.rate"), "1e-08");
    CHECK_EQ(read("train.missing"), "<absent>");
    CHECK_EQ(read("missing"), "<absent>");
}

TEST_CASE(settings_of_every_design_are_what_pyyaml_reads) {
    // tests/golden/wandb/*.config.json: made by tools/make_wandb_golden.py with PyYAML from the same YAML files
    for (const char *design : {"default_design", "reference_design", "second_design", "second_design_bf16_heads",
                               "second_design_bf16_heads_shared"}) {
        std::string yaml = wandb_test::read_file(std::format("{}/tests/golden/config/{}/config_full.yaml", SPC_REPO_ROOT, design));
        std::string golden = wandb_test::read_file(std::format("{}/tests/golden/wandb/{}.config.json", SPC_REPO_ROOT, design));
        REQUIRE(!yaml.empty());
        REQUIRE(!golden.empty());
        std::expected<std::string, std::string> ours = spc::wandb_config_json_from_yaml(yaml);
        if (!ours) test::note(ours.error());
        REQUIRE(ours.has_value());
        std::expected<spc::JsonValue, spc::JsonParseError> ours_parsed = spc::json_parse(*ours);
        std::expected<spc::JsonValue, spc::JsonParseError> golden_parsed = spc::json_parse(golden);
        REQUIRE(ours_parsed.has_value());
        REQUIRE(golden_parsed.has_value());
        // same keys in the same order, same types, numbers equal bit for bit
        CHECK(spc::json_equal(*ours_parsed, *golden_parsed));
        CHECK(ours_parsed->object_members.size() > 10u);
        // on a difference, say where
        if (!spc::json_equal(*ours_parsed, *golden_parsed)) {
            for (size_t index = 0; index < std::min(ours_parsed->object_members.size(), golden_parsed->object_members.size()); ++index) {
                const spc::JsonMember &mine = ours_parsed->object_members[index];
                const spc::JsonMember &theirs = golden_parsed->object_members[index];
                if (mine.key != theirs.key || !spc::json_equal(mine.value, theirs.value)) {
                    test::note(std::format("{}: first difference at '{}' / '{}': {} against {}", design, mine.key, theirs.key,
                                           spc::json_write(mine.value).substr(0, 300), spc::json_write(theirs.value).substr(0, 300)));
                    break;
                }
            }
        }
    }
}

TEST_CASE(wandbs_own_entry_marks_a_run_as_started) {
    CHECK_EQ(spc::json_write(spc::wandb_own_settings_entry()),
             "{\"value\":{\"cli_version\":\"0.31.0\",\"t\":{\"5\":\"0.31.0\",\"13\":\"linux-x86_64\"}}}");
}

TEST_CASE(a_metrics_line_gives_step_time_and_the_values_that_exist) {
    const spc::JsonlMetric metrics[] = {
        {"SPS", 12500000.0},
        {"environment/score", 0.25},
        {"environment/episode_return", std::numeric_limits<double>::quiet_NaN()},  // written as null
        {"losses/value_loss", -0.5},
    };
    std::string line = spc::jsonl_format_line(134217728, 1795300000.5, metrics);
    line.pop_back();  // the uploader hands over lines without their line break
    std::expected<spc::MetricsRow, std::string> row = spc::wandb_parse_metrics_line(line);
    if (!row) test::note(row.error());
    REQUIRE(row.has_value());
    CHECK_EQ(row->step, 134217728);
    CHECK_EQ(row->wall_time, 1795300000.5);
    CHECK_EQ(spc::json_write(row->metrics), "{\"SPS\":12500000.0,\"environment/score\":0.25,\"losses/value_loss\":-0.5}");

    // a whole-numbered time, and no metrics at all
    std::expected<spc::MetricsRow, std::string> bare = spc::wandb_parse_metrics_line("{\"step\":5,\"wall_time\":17}");
    REQUIRE(bare.has_value());
    CHECK_EQ(bare->wall_time, 17.0);
    CHECK_EQ(spc::json_write(bare->metrics), "{}");
}

// train.total_timesteps counts self-play steps. A line's step counts every row, and a line with log-replay rows
// names its self-play steps; without that member the step is self-play's alone.
TEST_CASE(the_self_play_steps_of_a_line_are_its_own_member_or_its_step) {
    auto self_play_steps_of = [](std::string_view line) {
        std::expected<spc::MetricsRow, std::string> row = spc::wandb_parse_metrics_line(line);
        REQUIRE(row.has_value());
        return spc::wandb_self_play_steps(*row);
    };
    CHECK_EQ(spc::METRICS_SELF_PLAY_STEPS_KEY, std::string_view("self_play/agent_steps"));
    CHECK_EQ(self_play_steps_of("{\"step\":2500,\"wall_time\":1.0,\"SPS\":10.0}"), 2500.0);
    // as the trainer writes it (a double), and as a whole number
    const spc::JsonlMetric metrics[] = {{"SPS", 10.0}, {spc::METRICS_SELF_PLAY_STEPS_KEY, 2000.0}, {"log_replay/agent_steps", 500.0}};
    std::string written = spc::jsonl_format_line(2500, 1.0, metrics);
    written.pop_back();  // the line break
    CHECK_EQ(self_play_steps_of(written), 2000.0);
    CHECK_EQ(self_play_steps_of("{\"step\":2500,\"wall_time\":1.0,\"self_play/agent_steps\":2000}"), 2000.0);
    // a line from before 2026-12-09 has the replay rows next to a step of self-play steps
    CHECK_EQ(self_play_steps_of("{\"step\":2500,\"wall_time\":1.0,\"log_replay/agent_steps\":625.0}"), 2500.0);
    // a value the trainer could not write (null for NaN) is no member: the step stands in
    CHECK_EQ(self_play_steps_of("{\"step\":2500,\"wall_time\":1.0,\"self_play/agent_steps\":null}"), 2500.0);
}

TEST_CASE(unusable_metrics_lines_say_why) {
    auto error_of = [](std::string_view line) {
        std::expected<spc::MetricsRow, std::string> row = spc::wandb_parse_metrics_line(line);
        return row ? std::string("accepted") : row.error();
    };
    CHECK(error_of("{\"step\":1,\"wall_time\":1.0,\"SPS\":10").starts_with("not JSON"));
    CHECK(error_of("").starts_with("not JSON"));
    CHECK_EQ(error_of("[1,2]"), "not a JSON object");
    CHECK_EQ(error_of("{\"wall_time\":1.0}"), "no \"step\"");
    CHECK_EQ(error_of("{\"step\":1}"), "no \"wall_time\"");
    CHECK_EQ(error_of("{\"step\":1.5,\"wall_time\":1.0}"), "\"step\" is not a whole number");
    CHECK_EQ(error_of("{\"step\":\"1\",\"wall_time\":1.0}"), "\"step\" is not a whole number");
    CHECK_EQ(error_of("{\"step\":1,\"wall_time\":null}"), "\"wall_time\" is not a number");
    CHECK_EQ(error_of("{\"step\":1,\"wall_time\":1.0,\"_step\":3}"),
             "the name \"_step\" starts with '_', which wandb keeps for itself");
}

TEST_CASE(runtime_counts_the_time_between_lines) {
    spc::WandbRuntimeClock clock;
    // the first line of a run: its own epoch time, since nothing says when the run began
    CHECK_EQ(spc::wandb_runtime_advance(clock, row_at(1, 1000.0, 3.0, 7.0)), 10.0);
    CHECK_EQ(spc::wandb_runtime_advance(clock, row_at(2, 1011.0, 3.0, 7.0)), 21.0);
    CHECK_EQ(spc::wandb_runtime_advance(clock, row_at(3, 1023.5, 3.0, 7.0)), 33.5);

    // without the trainer's own times the first line counts nothing
    spc::WandbRuntimeClock bare;
    CHECK_EQ(spc::wandb_runtime_advance(bare, row_at(1, 500.0)), 0.0);
    CHECK_EQ(spc::wandb_runtime_advance(bare, row_at(2, 512.0)), 12.0);
}

TEST_CASE(runtime_stands_still_between_two_jobs_of_a_run) {
    spc::WandbRuntimeClock clock;
    double wall_time = 1000.0;
    double runtime = 0.0;
    for (int64_t step = 1; step <= 30; ++step) {
        runtime = spc::wandb_runtime_advance(clock, row_at(step, wall_time, 3.0, 7.0));
        wall_time += 11.0;
    }
    CHECK_NEAR(runtime, 10.0 + 29 * 11.0, 1e-9);
    // preempted: the next line comes two and a half hours later; only its own epoch counts
    wall_time += 9000.0;
    CHECK_NEAR(spc::wandb_runtime_advance(clock, row_at(31, wall_time, 3.5, 7.5)), runtime + 11.0, 1e-9);
    // and the clock goes on as before
    CHECK_NEAR(spc::wandb_runtime_advance(clock, row_at(32, wall_time + 11.0, 3.0, 7.0)), runtime + 22.0, 1e-9);

    // a slow epoch is not a new job: 100 s is below max(120 s, 5 x 11 s)
    spc::WandbRuntimeClock slow;
    wall_time = 0.0;
    for (int64_t step = 1; step <= 10; ++step) spc::wandb_runtime_advance(slow, row_at(step, wall_time += 11.0, 3.0, 7.0));
    double before = slow.runtime_seconds;
    CHECK_NEAR(spc::wandb_runtime_advance(slow, row_at(11, wall_time + 100.0, 3.0, 7.0)), before + 100.0, 1e-9);
    // 130 s is a gap
    spc::WandbRuntimeClock gap = slow;
    CHECK_NEAR(spc::wandb_runtime_advance(gap, row_at(12, wall_time + 100.0 + 130.0, 3.0, 7.0)), before + 100.0 + 10.0, 1e-9);
}

TEST_CASE(runtime_of_long_epochs_and_of_files_without_epoch_times) {
    // epochs of 10 minutes: an interval of 30 minutes is still training, 60 minutes is a new job
    spc::WandbRuntimeClock long_epochs;
    double wall_time = 0.0;
    for (int64_t step = 1; step <= 8; ++step) spc::wandb_runtime_advance(long_epochs, row_at(step, wall_time += 600.0, 200.0, 390.0));
    double before = long_epochs.runtime_seconds;
    CHECK_NEAR(before, 590.0 + 7 * 600.0, 1e-9);
    CHECK_NEAR(spc::wandb_runtime_advance(long_epochs, row_at(9, wall_time + 1800.0, 200.0, 390.0)), before + 1800.0, 1e-9);
    CHECK_NEAR(spc::wandb_runtime_advance(long_epochs, row_at(10, wall_time + 1800.0 + 3600.0, 200.0, 390.0)), before + 1800.0 + 590.0, 1e-9);

    // no epoch times in the file: a gap counts as one usual interval
    spc::WandbRuntimeClock bare;
    wall_time = 0.0;
    for (int64_t step = 1; step <= 10; ++step) spc::wandb_runtime_advance(bare, row_at(step, wall_time += 10.0));
    before = bare.runtime_seconds;
    CHECK_NEAR(before, 90.0, 1e-9);
    CHECK_NEAR(spc::wandb_runtime_advance(bare, row_at(11, wall_time + 5000.0)), before + 10.0, 1e-9);

    // a clock that was set back between two jobs
    spc::WandbRuntimeClock set_back;
    spc::wandb_runtime_advance(set_back, row_at(1, 1000.0, 3.0, 7.0));
    CHECK_NEAR(spc::wandb_runtime_advance(set_back, row_at(2, 900.0, 3.0, 7.0)), 20.0, 1e-9);
    CHECK_NEAR(spc::wandb_runtime_advance(set_back, row_at(3, 911.0, 3.0, 7.0)), 31.0, 1e-9);
}

TEST_CASE(history_lines_carry_the_metrics_and_wandbs_three_values) {
    spc::MetricsRow row = row_at(1000022736896, 1795289116.8426013);
    spc::json_object_set(row.metrics, "environment/score", spc::json_number(0.8012));
    std::string line = spc::wandb_history_line(row, 109850.29461016);
    CHECK_EQ(line, "{\"SPS\":1000.0,\"environment/score\":0.8012,\"_step\":1000022736896,\"_runtime\":109850.29461016,"
                   "\"_timestamp\":1795289116.8426013}");
    // one line, valid JSON, and the step is a whole number
    CHECK(line.find('\n') == std::string::npos);
    std::expected<spc::JsonValue, spc::JsonParseError> parsed = spc::json_parse(line);
    REQUIRE(parsed.has_value());
    CHECK(spc::json_find(*parsed, "_step")->kind == spc::JsonKind::integer);
}

TEST_CASE(the_summary_keeps_what_other_writers_put_there) {
    // an evaluation wrote its result into the finished run's summary
    spc::JsonValue summary = spc::json_parse("{\"final_eval/nuplan_reactive_CLS\":0.9122,\"SPS\":5.0,\"_step\":10}").value();
    spc::MetricsRow row = row_at(20, 1700000000.0);
    spc::json_object_set(row.metrics, "environment/score", spc::json_number(0.5));
    spc::wandb_summary_update(summary, row, 123.9);
    CHECK_EQ(spc::json_write(summary),
             "{\"final_eval/nuplan_reactive_CLS\":0.9122,\"SPS\":1000.0,\"_step\":20,\"environment/score\":0.5,"
             "\"_runtime\":123.9,\"_timestamp\":1.7e+09,\"_wandb\":{\"runtime\":123}}");
    // a metric that the next line lacks keeps its last value
    spc::MetricsRow later;
    later.step = 30;
    later.wall_time = 1700000010.0;
    spc::wandb_summary_update(summary, later, 133.9);
    CHECK_EQ(spc::json_find(summary, "environment/score")->number_value, 0.5);
    CHECK_EQ(spc::json_find(summary, "_step")->integer_value, 30);
}
