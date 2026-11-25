// The tensor-core peak measurements return plausible, repeatable rates, and the FP8 peak is about twice the bf16
// peak, as on every GPU this trainer targets (sm_120: RTX 5090 and RTX PRO 6000, PLAN.md entry of 2026-11-23 15:18).
#include "gpu/tensor_core_peak.hpp"
#include "tests/harness/test_harness.hpp"

using spc::gpu::TensorCorePrecision;

TEST_CASE(tensor_core_peak_is_plausible_and_repeatable) {
    spc::gpu::Device device;
    spc::gpu::device_open(device, 0);
    double first = spc::gpu::measure_tensor_core_peak_flops_per_second(device, TensorCorePrecision::bf16);
    double second = spc::gpu::measure_tensor_core_peak_flops_per_second(device, TensorCorePrecision::bf16);
    test::note(std::format("{}: {:.1f} and {:.1f} TFLOP/s", device.name, first / 1e12, second / 1e12));
    // any GPU this trainer targets (sm_120) is far above 50 TFLOP/s; the two runs agree unless the GPU is shared
    CHECK(first > 50e12);
    CHECK(first < 5000e12);
    CHECK_NEAR(second / first, 1.0, 0.15);
    spc::gpu::device_close(device);
}

TEST_CASE(the_fp8_peak_is_about_twice_the_bf16_peak) {
    spc::gpu::Device device;
    spc::gpu::device_open(device, 0);
    double bf16 = spc::gpu::measure_tensor_core_peak_flops_per_second(device, TensorCorePrecision::bf16);
    double fp8 = spc::gpu::measure_tensor_core_peak_flops_per_second(device, TensorCorePrecision::fp8);
    test::note(std::format("{}: bf16 {:.1f}, FP8 {:.1f} TFLOP/s", device.name, bf16 / 1e12, fp8 / 1e12));
    // RTX 5090: 241 and 482; RTX PRO 6000: 446 and 892 (single launches, PLAN.md); a shared GPU moves both
    CHECK(fp8 > 100e12);
    CHECK_NEAR(fp8 / bf16, 2.0, 0.3);
    CHECK_EQ(spc_tensor_core_spin_flops_per_launch(SPC_TENSOR_CORE_FP8, 10),
             2.0 * spc_tensor_core_spin_flops_per_launch(SPC_TENSOR_CORE_BF16, 10));
    CHECK_EQ(spc_tensor_core_spin(device.stream, 7, device.sm_count, nullptr, 1), (int) cudaErrorInvalidValue);
    spc::gpu::device_close(device);
}

// The FP4 peak (the NVFP4 product, 64 products per instruction): twice the FP8 products per instruction at the FP8
// instruction's rate where that runs at full rate (RTX PRO 6000), four times the plain FP8 instruction's on an RTX
// 5090, whose plain FP8 instruction runs at half rate (PLAN.md, 2026-11-24 15:52 and 2026-11-25 11:34).
TEST_CASE(the_fp4_peak_is_at_least_twice_the_fp8_peak) {
    spc::gpu::Device device;
    spc::gpu::device_open(device, 0);
    double fp8 = spc::gpu::measure_tensor_core_peak_flops_per_second(device, TensorCorePrecision::fp8);
    double fp4 = spc::gpu::measure_tensor_core_peak_flops_per_second(device, TensorCorePrecision::fp4);
    test::note(std::format("{}: FP8 {:.1f}, FP4 {:.1f} TFLOP/s", device.name, fp8 / 1e12, fp4 / 1e12));
    CHECK(fp4 > 200e12);
    CHECK(fp4 / fp8 > 1.7);
    CHECK(fp4 / fp8 < 4.6);
    CHECK_EQ(spc_tensor_core_spin_flops_per_launch(SPC_TENSOR_CORE_FP4, 10),
             4.0 * spc_tensor_core_spin_flops_per_launch(SPC_TENSOR_CORE_BF16, 10));
    spc::gpu::device_close(device);
}
