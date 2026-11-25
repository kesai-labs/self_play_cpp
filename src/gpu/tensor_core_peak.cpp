#include "gpu/tensor_core_peak.hpp"

#include <algorithm>
#include <chrono>

namespace spc::gpu {

namespace {

constexpr int WARMUP_LAUNCH_COUNT = 2;
constexpr int CALIBRATION_LAUNCH_COUNT = 4;
constexpr int MAX_LAUNCH_COUNT = 4096;
constexpr double MEASURE_SECONDS = 1.0;

double spin_seconds(Device &device, int32_t precision, float *sink, int launch_count) {
    device_synchronize(device);
    auto start_time = std::chrono::steady_clock::now();
    SPC_CUDA(spc_tensor_core_spin(device.stream, precision, device.sm_count, sink, launch_count));
    device_synchronize(device);
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start_time).count();
}

}  // namespace

double measure_tensor_core_peak_flops_per_second(Device &device, TensorCorePrecision precision) {
    const int32_t kernel_precision = precision == TensorCorePrecision::fp4   ? SPC_TENSOR_CORE_FP4
                                     : precision == TensorCorePrecision::fp8 ? SPC_TENSOR_CORE_FP8
                                                                             : SPC_TENSOR_CORE_BF16;
    float *sink = device_alloc<float>(device, spc_tensor_core_spin_sink_count(device.sm_count), "tensor_core_peak.sink");
    spin_seconds(device, kernel_precision, sink, WARMUP_LAUNCH_COUNT);
    double calibration_seconds = spin_seconds(device, kernel_precision, sink, CALIBRATION_LAUNCH_COUNT);
    int launch_count = (int) (MEASURE_SECONDS * CALIBRATION_LAUNCH_COUNT / calibration_seconds);
    launch_count = std::min(std::max(launch_count, CALIBRATION_LAUNCH_COUNT), MAX_LAUNCH_COUNT);
    double measured_seconds = spin_seconds(device, kernel_precision, sink, launch_count);
    return spc_tensor_core_spin_flops_per_launch(kernel_precision, device.sm_count) * launch_count / measured_seconds;
}

}  // namespace spc::gpu
