// A kernel compiled by nvcc with GCC 15 runs from a C++26 test built by GCC 16 (PLAN.md section 6, boundary rule).
#include "tests/harness/test_harness.hpp"

#include <vector>

extern "C" int toolchain_check_scale_on_gpu(float *host_values, int value_count, float factor);

TEST_CASE(cuda_object_links_and_runs_from_gcc16_code) {
    const int value_count = 100000;
    std::vector<float> values(value_count);
    std::vector<float> expected(value_count);
    for (int value_idx = 0; value_idx < value_count; ++value_idx) {
        values[value_idx] = (float) value_idx;
        expected[value_idx] = 3.0f * (float) value_idx;
    }
    CHECK_EQ(toolchain_check_scale_on_gpu(values.data(), value_count, 3.0f), 0);
    CHECK_ARRAY_EQ(values, expected);
}
