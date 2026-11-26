// Plain C++ reference of Muon's step (gpu/muon.hpp), used by tests to check the kernels and the products: the same
// rounding points (bf16 values between the operations, float32 element-wise arithmetic as gpu_api.h spells it out), with
// the sums of the products and of the norm taken in double instead of the GPU's float32 order.
#pragma once

#include "gpu/muon.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace spc::reference {

// torch.lerp(start, end, weight) in float32 as PyTorch's CUDA kernel computes it (gpu_api.h, spc_muon_momentum).
float torch_lerp(float start, float end, float weight);

// spc_muon_momentum on the host: updates momentum_buffer in place and returns the bf16 update. clip is the factor the
// gradient is multiplied by (1 without clipping).
std::vector<uint16_t> muon_momentum(const std::vector<float> &grads, std::vector<float> &momentum_buffer, float clip,
                                    double momentum);

// spc_muon_normalize on the host (the norm summed in double), in place.
void muon_normalize(std::vector<uint16_t> &x, float eps);

// The Newton-Schulz iteration of muon_newton_schulz on a bf16 [rows][cols] matrix: every product's inputs are the bf16
// values, its sums are taken in double, alpha * sum + beta * c is rounded to bf16 once. Uses every hardware thread.
std::vector<uint16_t> muon_newton_schulz(const std::vector<uint16_t> &x, int rows, int cols,
                                         std::span<const gpu::NewtonSchulzStep> schedule);

// spc_muon_apply on the host, in place.
void muon_apply(std::vector<float> &params, const std::vector<uint16_t> &orthogonalized, float decay_factor,
                float step_size);

// The whole step of gpu::muon_step on the host (step's device pointers are not read: params, grads and the momentum
// buffer are the vectors here). Returns the orthogonalised update.
std::vector<uint16_t> muon_step(std::vector<float> &params, const std::vector<float> &grads,
                                std::vector<float> &momentum_buffer, float clip, const gpu::MuonStep &step);

}  // namespace spc::reference
