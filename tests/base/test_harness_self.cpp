// Checks the pieces of the test harness and of src/base that other tests rely on.
#include "base/check.hpp"
#include "tests/harness/test_harness.hpp"

#include <array>
#include <vector>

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
