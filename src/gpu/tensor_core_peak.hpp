// Measures the GPU's bf16 tensor-core peak in FLOP/s: the denominator of the MFU metrics (model FLOPs divided by
// what the tensor cores could do in the same time). Port of measure_tensor_core_peak_flops_per_second in
// PufferDrive/opengigaflow/tensor_core_peak.py: two warm-up launches, four calibration launches, then about one
// second of launches queued as one batch, so the GPU never waits for the launching thread.
#pragma once

#include "gpu/device.hpp"

namespace spc::gpu {

// Takes about 1.2 seconds. Allocates one small device buffer on first use.
double measure_tensor_core_peak_flops_per_second(Device &device);

}  // namespace spc::gpu
