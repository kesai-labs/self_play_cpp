// What the slot encoder kernels of slot_encoder.cu and slot_encoder_native_backward.cu share.
#pragma once

#include "gpu/gpu_api.h"
#include "gpu/kernels/kernel_common.cuh"

#include <cuda_runtime.h>
#include <stdint.h>

// Native FP8 (forward modes 2 and 3, the backward kernels with an FP8 gradient): a stage of W2's codes holds one chunk
// of 32 codes per row n in 32 bytes, without padding; the two 16-byte halves of row n are swapped when bit 2 of n is
// set. So the 8 rows that one 8 x 16-byte ldmatrix matrix reads lie in 8 different groups of banks, and 8 lanes'
// 16-byte copies fill one 128-byte window (with rows padded to 48 bytes they spanned two: Nsight Compute, 2026-11-23,
// half of the copies' shared-memory wavefronts were excess). The second backward kernel lays its x tiles (32-byte
// rows of 16 bf16 features) out the same way.
__device__ __forceinline__ uint32_t w2_code_offset(int n, int half) {
    return (uint32_t) (n * 32 + ((half ^ ((n >> 2) & 1)) << 4));
}

// The prepared input of the (batch row, slot) pair `pair` = row * slot_count + slot, the backward kernels' row
// order: its feature_pad values in SpcSlotInput::x_by_block ([block of 64 rows][slot][row in block][feature_pad]).
// Pairs index with 32 bits (the backward entry points check row_count * slot_count against INT32_MAX).
__device__ __forceinline__ const uint16_t *slot_input_pair(const SpcSlotInput &input, uint32_t pair, int feature_pad) {
    const uint32_t slot_count = (uint32_t) input.slot_count;
    const uint32_t row = pair / slot_count, slot = pair - row * slot_count;
    const uint32_t block_rows = SPC_SLOT_INPUT_BLOCK_ROWS;
    const int64_t at = ((int64_t) (row / block_rows) * slot_count + slot) * block_rows + row % block_rows;
    return input.x_by_block + at * feature_pad;
}

// The second native FP8 backward kernel (slot_encoder_native_backward.cu), which spc_slot_encoder_backward_main
// uses where it exists unless SpcSlotEncoderWeights::kernel asks for the first.
namespace native_bwd {

// True when the kernel exists for this call: width 256 with 16 padded features, RMSNorm, a native FP8 gradient with
// one scale per tensor, and at least 16 slots (so that a tile of 32 rows touches at most three batch rows).
bool supported(const SpcSlotEncoderWeights &weights, const SpcSlotInput &input,
               const SpcSlotEncoderFp8Gradient *fp8_gradient);

// The main backward pass (spc_slot_encoder_backward_main's contract) for a call that supported() accepts: the partial
// sums of the first layer's weight gradient, b1, gamma and b2 per block into scratch, the number of blocks into
// *block_count_out.
cudaError_t launch(cudaStream_t stream, const SpcSlotEncoderWeights &weights, const SpcSlotInput &input, int row_count,
                   const uint16_t *grad_pooled, int64_t grad_row_stride, const SpcSlotEncoderFp8Gradient &fp8_gradient,
                   const uint8_t *argmax, const SpcSlotEncoderScratch &scratch, int sm_count, int *block_count_out);

}  // namespace native_bwd

// The second native FP8 forward kernel (slot_encoder_native_forward.cu), which spc_slot_encoder_forward_with_mask uses
// where it exists unless SpcSlotEncoderWeights::kernel asks for the first.
namespace native_fwd {

// True when the kernel exists for this call: width 256 with 16 padded features, RMSNorm, native FP8 (fp8_normed 2),
// and the activations stored as codes (normed_codes 1) or not at all.
bool supported(const SpcSlotEncoderWeights &weights, const SpcSlotInput &input, const void *normed_out);

// The forward pass (spc_slot_encoder_forward_with_mask's contract) for a call that supported() accepts, on sm_count
// persistent blocks at most.
cudaError_t launch(cudaStream_t stream, const SpcSlotEncoderWeights &weights, const SpcSlotInput &input, int row_count,
                   uint16_t *pooled_out, int64_t pooled_row_stride, void *normed_out, uint8_t *argmax_out,
                   uint8_t *pooled_mask_out, int64_t pooled_mask_row_bytes, uint32_t *pooled_amax_out,
                   const SpcPooledCodes &pooled_codes, int sm_count);

}  // namespace native_fwd
