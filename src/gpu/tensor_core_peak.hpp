// Measures the GPU's tensor-core peak in FLOP/s: the denominator of the MFU metrics (model FLOPs divided by what
// the tensor cores could do in the same time). Port of measure_tensor_core_peak_flops_per_second in
// PufferDrive/opengigaflow/tensor_core_peak.py: two warm-up launches, four calibration launches, then about one
// second of launches queued as one batch, so the GPU never waits for the launching thread. The reference measures
// bf16 products only; the FP8 peak (8-bit products, twice the bf16 rate on an RTX PRO 6000) is this trainer's, for
// runs whose products are FP8 (extensions.fp8_kernels: native).
#pragma once

#include "gpu/device.hpp"

namespace spc::gpu {

enum class TensorCorePrecision { bf16, fp8, fp4 };

// Takes about 1.2 seconds. Allocates one small device buffer per call.
double measure_tensor_core_peak_flops_per_second(Device &device, TensorCorePrecision precision);

}  // namespace spc::gpu
