// Unit tests of the YAML subset reader (src/config/yaml_subset.hpp).
#include "config/yaml_subset.hpp"
#include "tests/harness/test_harness.hpp"

#include <array>

namespace {
constexpr std::array<std::string_view, 2> IGNORED = {"eval", "git"};
}

TEST_CASE(reads_top_level_scalars_and_one_level_of_sections) {
    const char *text =
        "# a comment\n"
        "load_model_path: null\n"
        "run_name: default_run   # trailing comment\n"
        "tag:\n"
        "\n"
        "train:\n"
        "  # comment inside a section\n"
        "  learning_rate: 0.0005\n"
        "  data_dir: \"my # dir\"\n"
        "  goal_regen_mode: 'finite'\n"
        "env:\n"
        "  map_dir: opengigaflow/resources/carla\n";
    auto entries = spc::cfg::parse_yaml_subset(text, IGNORED);
    REQUIRE(entries.has_value());
    REQUIRE(entries->size() == 7);
    CHECK_EQ((*entries)[0].path, "load_model_path");
    CHECK_EQ((*entries)[0].value_text, "null");
    CHECK_EQ((*entries)[1].path, "run_name");
    CHECK_EQ((*entries)[1].value_text, "default_run");
    CHECK_EQ((*entries)[2].path, "tag");
    CHECK_EQ((*entries)[2].value_text, "");
    CHECK_EQ((*entries)[3].path, "train.learning_rate");
    CHECK_EQ((*entries)[3].value_text, "0.0005");
    CHECK_EQ((*entries)[3].line_number, 8);
    CHECK_EQ((*entries)[4].path, "train.data_dir");
    CHECK_EQ((*entries)[4].value_text, "\"my # dir\"");
    CHECK_EQ((*entries)[5].value_text, "'finite'");
    CHECK_EQ((*entries)[6].path, "env.map_dir");
}

TEST_CASE(skips_ignored_sections_whatever_they_contain) {
    const char *text =
        "git:\n"
        "  commit_hash: abc\n"
        "  nested:\n"
        "    deeper: [1, 2]\n"
        "eval:\n"
        "  benchmarks:\n"
        "  - one\n"
        "  - two\n"
        "wandb: false\n";
    auto entries = spc::cfg::parse_yaml_subset(text, IGNORED);
    REQUIRE(entries.has_value());
    REQUIRE(entries->size() == 1);
    CHECK_EQ((*entries)[0].path, "wandb");
}

TEST_CASE(rejects_what_the_subset_does_not_cover) {
    auto fails = [](const char *text) { return !spc::cfg::parse_yaml_subset(text, IGNORED).has_value(); };
    CHECK(fails("train:\n  nested:\n    deeper: 1\n"));
    CHECK(fails("train:\n\tlearning_rate: 1\n"));
    CHECK(fails("items: [1, 2]\n"));
    CHECK(fails("mapping: {a: 1}\n"));
    CHECK(fails("- list_item\n"));
    CHECK(fails("  indented_top_level: 1\n"));
    CHECK(fails("text: \"unterminated\n"));
    CHECK(fails("block: |\n  text\n"));
    auto error = spc::cfg::parse_yaml_subset("a: 1\nb\n", IGNORED);
    REQUIRE(!error.has_value());
    CHECK(error.error().starts_with("line 2:"));
}
