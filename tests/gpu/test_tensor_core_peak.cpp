// The tensor-core peak measurement returns a plausible, repeatable rate.
#include "gpu/tensor_core_peak.hpp"
#include "tests/harness/test_harness.hpp"

TEST_CASE(tensor_core_peak_is_plausible_and_repeatable) {
    spc::gpu::Device device;
    spc::gpu::device_open(device, 0);
    double first = spc::gpu::measure_tensor_core_peak_flops_per_second(device);
    double second = spc::gpu::measure_tensor_core_peak_flops_per_second(device);
    test::note(std::format("{}: {:.1f} and {:.1f} TFLOP/s", device.name, first / 1e12, second / 1e12));
    // any GPU this trainer targets (sm_120) is far above 50 TFLOP/s; the two runs agree unless the GPU is shared
    CHECK(first > 50e12);
    CHECK(first < 5000e12);
    CHECK_NEAR(second / first, 1.0, 0.15);
    spc::gpu::device_close(device);
}
