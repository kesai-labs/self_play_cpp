// Checks the pieces of the test harness and of src/base that other tests rely on.
#include "base/check.hpp"
#include "tests/harness/test_harness.hpp"

#include <array>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <vector>

// The golden update mode is on only for SPC_UPDATE_GOLDENS=1, read once per process.
TEST_CASE(updating_goldens_follows_the_environment) {
    const char *value = std::getenv("SPC_UPDATE_GOLDENS");
    CHECK_EQ(test::updating_goldens(), value != nullptr && std::string(value) == "1");
}

// write_golden_file replaces a file whole and leaves no temporary file behind.
TEST_CASE(write_golden_file_replaces_the_file) {
    const std::filesystem::path directory = std::filesystem::path(SPC_REPO_ROOT) / "build" / "test_scratch" / "harness_self";
    std::filesystem::create_directories(directory);
    const std::string path = (directory / "golden.txt").string();
    test::write_golden_file(path, "a longer first version\n");
    test::write_golden_file(path, std::string_view("second\0bytes", 12));
    std::ifstream file(path, std::ios::binary);
    std::string content((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    CHECK_EQ(content, std::string("second\0bytes", 12));
    CHECK(!std::filesystem::exists(path + ".writing"));
    std::filesystem::remove_all(directory);
}

TEST_CASE(bf16_ordinal_orders_values_and_spans_zero) {
    // 1.0 = 0x3F80, the next value above = 0x3F81; -1.0 = 0xBF80
    CHECK_EQ(test::bf16_ordinal(0x3F81) - test::bf16_ordinal(0x3F80), 1);
    CHECK_EQ(test::bf16_ordinal(0xBF80), -test::bf16_ordinal(0x3F80));
    // +0 and -0 are the same point; the smallest positive and negative values are 2 apart
    CHECK_EQ(test::bf16_ordinal(0x0000), test::bf16_ordinal(0x8000));
    CHECK_EQ(test::bf16_ordinal(0x0001) - test::bf16_ordinal(0x8001), 2);
}

TEST_CASE(array_comparators_accept_equal_data) {
    std::vector<float> values = {1.0f, -2.5f, 0.0f};
    std::array<float, 3> same = {1.0f, -2.5f, 0.0f};
    CHECK_ARRAY_EQ(values, same);
    std::vector<float> close = {1.0f + 1e-6f, -2.5f, 1e-7f};
    CHECK_ARRAY_NEAR(close, values, (test::Tolerance{.abs = 1e-6, .rel = 1e-5}));
    std::vector<uint16_t> bits = {0x3F80, 0xBF80};
    std::vector<uint16_t> one_ulp_off = {0x3F81, 0xBF7F};
    CHECK_ARRAY_BF16_ULP(one_ulp_off, bits, 1);
}

TEST_CASE(checks_pass_on_true_conditions) {
    CHECK(1 + 1 == 2);
    CHECK_EQ(std::string("a") + "b", "ab");
    CHECK_NEAR(0.1 + 0.2, 0.3, 1e-12);
    SPC_CHECK(true, "never printed {}", 1);
    SPC_DCHECK(true);
}
