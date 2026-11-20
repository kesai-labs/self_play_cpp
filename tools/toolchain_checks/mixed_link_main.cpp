// Toolchain check 3, host half: compiled by GCC 16 (C++26) and linked against an object that nvcc built with
// GCC 15. Proves that the two halves link and run together when the boundary is plain C.
#include <cstdlib>
#include <print>
#include <vector>

extern "C" int toolchain_check_scale_on_gpu(float *host_values, int value_count, float factor);

int main() {
    const int value_count = 100000;
    const float factor = 3.0f;
    std::vector<float> values(value_count);
    for (int value_idx = 0; value_idx < value_count; ++value_idx) values[value_idx] = (float) value_idx;

    int cuda_error = toolchain_check_scale_on_gpu(values.data(), value_count, factor);
    if (cuda_error != 0) {
        std::println(stderr, "mixed link check FAILED: CUDA error {}", cuda_error);
        return EXIT_FAILURE;
    }
    for (int value_idx = 0; value_idx < value_count; ++value_idx) {
        if (values[value_idx] == factor * (float) value_idx) continue;
        std::println(stderr, "mixed link check FAILED: values[{}] = {}", value_idx, values[value_idx]);
        return EXIT_FAILURE;
    }
    std::println("mixed link: ok ({} values scaled on the GPU, host code built by g++ {}.{}.{})", value_count, __GNUC__,
                 __GNUC_MINOR__, __GNUC_PATCHLEVEL__);
    return EXIT_SUCCESS;
}
