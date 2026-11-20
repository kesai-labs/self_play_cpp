// Host-side conversion of one slot encoder's float32 master weights into the layouts the fused kernels read
// (SpcSlotEncoderWeights in gpu_api.h). Used by tests and by the policy module when it loads parameters; the
// training loop refreshes the same layouts on the device after every optimiser step.
#pragma once

#include "base/check.hpp"
#include "base/float_formats.hpp"

#include <cstdint>
#include <vector>

namespace spc::gpu {

constexpr int SLOT_ENCODER_MIN_FEATURE_PAD = 16;
constexpr int SLOT_ENCODER_MAX_FEATURE_PAD = 32;
constexpr int SLOT_ENCODER_W2_CHUNK_COLUMNS = 32;

// Padded feature count of the first layer: 16 for up to 16 features, otherwise 32.
inline int slot_encoder_feature_pad(int feature_count) {
    SPC_CHECK(feature_count >= 1 && feature_count <= SLOT_ENCODER_MAX_FEATURE_PAD, "feature_count {}", feature_count);
    return feature_count <= SLOT_ENCODER_MIN_FEATURE_PAD ? SLOT_ENCODER_MIN_FEATURE_PAD : SLOT_ENCODER_MAX_FEATURE_PAD;
}

// True when the fused kernels exist for this shape (reference: validate_fused_encoder in fused_slot_encoder.py).
inline bool slot_encoder_shape_supported(int width, int feature_count) {
    if (width != 64 && width != 128 && width != 256) return false;
    int max_features = width == 256 ? SLOT_ENCODER_MIN_FEATURE_PAD : SLOT_ENCODER_MAX_FEATURE_PAD;
    return feature_count >= 1 && feature_count <= max_features;
}

struct SlotEncoderHostLayout {
    int width = 0;
    int feature_pad = 0;
    std::vector<uint16_t> w1_padded;   // bf16 [D][feature_pad]
    std::vector<float> b1;             // bf16-rounded values
    std::vector<uint16_t> w2;          // bf16 [D][D]
    std::vector<uint16_t> w2_chunked;  // bf16 [D/32][D][32]
    std::vector<float> b2;             // bf16-rounded values
};

// w1: [D][F], b1: [D], w2: [D][D], b2: [D], all float32 in PyTorch layout.
inline SlotEncoderHostLayout slot_encoder_host_layout(int width, int feature_count, const float *w1, const float *b1,
                                                      const float *w2, const float *b2) {
    SPC_CHECK(slot_encoder_shape_supported(width, feature_count), "width {} feature_count {}", width, feature_count);
    SlotEncoderHostLayout layout;
    layout.width = width;
    layout.feature_pad = slot_encoder_feature_pad(feature_count);
    layout.w1_padded.assign((size_t) width * layout.feature_pad, 0);
    layout.b1.resize(width);
    layout.w2.resize((size_t) width * width);
    layout.w2_chunked.resize((size_t) width * width);
    layout.b2.resize(width);
    const int chunk_columns = SLOT_ENCODER_W2_CHUNK_COLUMNS;
    for (int out = 0; out < width; ++out) {
        for (int feature = 0; feature < feature_count; ++feature) {
            layout.w1_padded[(size_t) out * layout.feature_pad + feature] =
                f32_to_bf16_bits(w1[(size_t) out * feature_count + feature]);
        }
        layout.b1[out] = round_to_bf16(b1[out]);
        layout.b2[out] = round_to_bf16(b2[out]);
        for (int in = 0; in < width; ++in) {
            uint16_t bits = f32_to_bf16_bits(w2[(size_t) out * width + in]);
            layout.w2[(size_t) out * width + in] = bits;
            int chunk = in / chunk_columns, column = in % chunk_columns;
            layout.w2_chunked[((size_t) chunk * width + out) * chunk_columns + column] = bits;
        }
    }
    return layout;
}

}  // namespace spc::gpu
