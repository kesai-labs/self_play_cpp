// Plain C++ reference of the fused slot encoder (forward and backward), used by tests to check the CUDA kernels.
// It follows the same rounding points as the kernels (see gpu_api.h, "Fused slot encoder") but computes every sum
// sequentially in float32, so it agrees with the tensor-core results up to accumulation order: compare with a
// tolerance of a few bfloat16 steps, not bitwise.
#pragma once

#include <cstdint>
#include <vector>

namespace spc::reference {

// One encoder's parameters in PyTorch layouts and float32 (the master weights; the reference rounds them itself),
// and the two options of the second network design (gpu_api.h, SpcSlotEncoderWeights).
struct SlotEncoderParams {
    int width = 0;          // D
    int feature_count = 0;  // F
    bool rms_norm = false;     // RMSNorm instead of LayerNorm: beta is not used
    bool relu_pooled = false;  // the pooled output goes through a ReLU; the backward pass then expects the gradient
                               // of the value in front of that ReLU (grad_pooled already masked)
    std::vector<float> w1;     // [D][F]
    std::vector<float> b1;     // [D]
    std::vector<float> gamma;  // [D]
    std::vector<float> beta;   // [D]
    std::vector<float> w2;     // [D][D]
    std::vector<float> b2;     // [D]
};

struct SlotEncoderActivations {
    std::vector<float> pooled;    // [rows][D] bf16-representable values
    std::vector<float> normed;    // [rows][S][D] post-ReLU, bf16-representable values
    std::vector<uint8_t> argmax;  // [rows][D] first slot that attains the maximum (0 when no slot is valid)
};

// inputs: [rows][S][F] feature values after any one-hot expansion; valid_counts: [rows], each in [0, S]
void slot_encoder_forward(const SlotEncoderParams &params, const std::vector<float> &inputs,
                          const std::vector<int> &valid_counts, int row_count, int slot_count,
                          SlotEncoderActivations &activations);

// Adds the parameter gradients for grad_pooled ([rows][D], bf16-representable values) to grads (same shapes as
// SlotEncoderParams). The sums over rows are rounded to bfloat16 for w1, b1, w2 and b2 before they are added.
// With rms_norm, grads.beta is left alone.
void slot_encoder_backward(const SlotEncoderParams &params, const std::vector<float> &inputs,
                           const std::vector<int> &valid_counts, int row_count, int slot_count,
                           const SlotEncoderActivations &activations, const std::vector<float> &grad_pooled,
                           SlotEncoderParams &grads);

}  // namespace spc::reference
