// C-style interface between the CUDA translation units (*.cu: nvcc with GCC 15, C++20) and the host code
// (*.cpp: GCC 16, C++26). Only plain structs, raw pointers and fixed-width integers cross this boundary
// (PLAN.md section 6, boundary rule). Every function that launches kernels
//   - enqueues its work on the given stream and returns without waiting for it,
//   - returns 0 on success or the cudaError_t value of the failed launch (wrap calls in SPC_CUDA on the host).
// Pointers are device pointers unless a comment says "host".
//
// Number formats used below
//   f16   IEEE half floats as uint16_t bit patterns (rollout observations)
//   bf16  bfloat16 as uint16_t bit patterns (the upper 16 bits of a float32)
//   f32   float
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct CUstream_st *spc_stream_t;  // the same type as cudaStream_t

// ---------------------------------------------------------------------------------------------------------------
// Observation access. One encoder's input inside the flat observation rows.
//
// Logical row b of a batch is the physical row row_index[b] (or b when row_index is NULL), so a minibatch reads its
// permuted transitions straight from the rollout buffer.
// A block has slot_count slots of raw_feature_count columns each. For traffic controls the last two raw columns are
// a type index and a state index that expand to one-hot features (one_hot_type_count, one_hot_state_count > 0):
// feature_count = raw_feature_count - 2 + one_hot_type_count + one_hot_state_count. Otherwise the counts are 0 and
// feature_count == raw_feature_count.
// The number of valid slots of batch row b is the float in count_column of the row, truncated and clamped to
// [0, slot_count]; count_column -1 means every slot is valid (ego and context blocks, which are encoded as one
// slot).
typedef struct SpcObsBlock {
    const uint16_t *rows;      // f16 [physical rows][row_stride] (rollouts: the f16 transport)
    // f32 [physical rows][row_stride], read instead of rows when not NULL: the evaluation feeds float32 rows, as the
    // reference's eval does, and each value is then rounded to bf16 once (from f16 it is the f16 value's bf16)
    const float *rows_f32;
    const int32_t *row_index;  // [batch rows] or NULL
    int64_t row_stride;        // values per physical row
    int32_t column_offset;     // column of slot 0, feature 0
    int32_t slot_count;
    int32_t raw_feature_count;
    int32_t feature_count;
    int32_t one_hot_type_count;
    int32_t one_hot_state_count;
    int32_t count_column;
} SpcObsBlock;

// One encoder's input for a batch of rows, decoded once per batch by spc_slot_encoder_prepare_input into the
// layout the encoder kernels' first matrix product reads; the kernels of both networks then read the same prepared
// input. The forward kernel walks a block of 64 rows slot by slot, and reads its tiles as contiguous memory:
//   x_by_block  [ceil(row_count / 64)][slot_count][64][feature_pad]   rows past row_count are zero
// The backward kernels walk the (row, slot) pairs row by row and gather each pair's feature_pad values from there
// (slot_input_pair in kernels/slot_encoder_common.cuh: 32 bytes each, whole sectors; a second copy in their order
// cost the preparation a write of 1.2 GB per update of 393,216 rows, PLAN.md 2026-11-24). The columns from
// feature_count to feature_pad are zero; the array is 16-byte aligned.
#define SPC_SLOT_INPUT_BLOCK_ROWS 64
typedef struct SpcSlotInput {
    const uint16_t *x_by_block;
    const int32_t *counts;   // [row_count] valid slots per row, in [0, slot_count]; NULL: every slot is valid
    int32_t slot_count;
    int32_t feature_count;
    int32_t feature_pad;     // the tile width the input was prepared with; must equal the encoder's feature_pad
} SpcSlotInput;

// Decodes the block of every batch row (from obs->rows_f32 when set, else from obs->rows): bf16(feature f of slot s)
// with the traffic-control columns expanded to one-hot features, in SpcSlotInput's layout, and counts_out[b] = the
// row's valid-slot count. counts_out is required exactly when obs->count_column >= 0. feature_pad is 16 or 32.
// x_by_block_out holds spc_slot_input_block_rows(row_count) * slot_count * feature_pad values.
int spc_slot_encoder_prepare_input(spc_stream_t stream, const SpcObsBlock *obs, int32_t row_count,
                                   int32_t feature_pad, uint16_t *x_by_block_out, int32_t *counts_out);
// The same for `count` encoders (obs[e], feature_pad[e], x_by_block_out[e], counts_out[e]) of the same observation
// rows (equal rows, rows_f32, row_index and row_stride in every obs[e]) in one pass: each row is read once, whole, in
// 16-byte pieces (one pass per encoder reads its block of every row, value by value: 1.27 against 1.50 ms for the six
// encoders of 393,216 rows on an RTX PRO 6000, job 7585). Bit for bit spc_slot_encoder_prepare_input's results. Rows
// that are not whole 16-byte pieces at a 16-byte aligned address, or longer than 6 KiB, get one pass per encoder.
#define SPC_PREPARE_MAX_ENCODERS 8
int spc_slot_encoder_prepare_inputs(spc_stream_t stream, const SpcObsBlock *obs, int32_t count, int32_t row_count,
                                    const int32_t *feature_pad, uint16_t *const *x_by_block_out,
                                    int32_t *const *counts_out);
// Same as spc_slot_encoder_prepare_inputs, additionally accumulating per-encoder valid-slot sums and non-empty row
// counts on the GPU into slot_stats_out ([2 * SPC_PREPARE_MAX_ENCODERS + 1] uint64_t: [2*e]=valid_slot_sum,
// [2*e+1]=nonempty_row_sum, [2*MAX]=row_count) when slot_stats_out is non-null. Zero host overhead.
int spc_slot_encoder_prepare_inputs_stats(spc_stream_t stream, const SpcObsBlock *obs, int32_t count, int32_t row_count,
                                          const int32_t *feature_pad, uint16_t *const *x_by_block_out,
                                          int32_t *const *counts_out, uint64_t *slot_stats_out);
// row_count rounded up to whole blocks of the forward kernel.
static inline int64_t spc_slot_input_block_rows(int64_t row_count) {
    return (row_count + SPC_SLOT_INPUT_BLOCK_ROWS - 1) / SPC_SLOT_INPUT_BLOCK_ROWS * SPC_SLOT_INPUT_BLOCK_ROWS;
}

// ---------------------------------------------------------------------------------------------------------------
// Fused slot encoder: per slot Linear(F -> D) -> LayerNorm(D, eps 1e-5) -> ReLU -> Linear(D -> D), then the maximum
// over the valid slots (0 when no slot is valid). Same math and rounding points as the reference's NVRTC kernels
// (PufferDrive/opengigaflow/ocean/cuda_slot_encoder.py), which mirror PyTorch's bf16 autocast:
//   pre_norm = bf16(x_bf16 @ W1^T + b1)        b1, b2 hold bf16-rounded values stored as f32
//   normed   = bf16(relu(layer_norm_f32(pre_norm) * gamma + beta))
//   encoded  = bf16(normed @ W2^T + b2)
// width D is 64, 128 or 256; features are zero-padded to feature_pad = 16 (F <= 16) or 32; D = 256 needs F <= 16.
//
// Two options of this trainer's second network design (the reference's kernels have neither):
//   SPC_ENCODER_NORM_RMS  torch.nn.RMSNorm(D, eps 1e-5) in place of the LayerNorm:
//                         normed = bf16(relu(pre_norm * rsqrt(mean(pre_norm^2) + eps) * gamma)), no beta.
//                         On an RTX PRO 6000 the backward kernel is 20 % faster with it (two row reductions
//                         instead of four) and the forward kernel 3 %.
//   relu_pooled           the pooled output goes through a ReLU, the first activation of a ReLU trunk, for free
//                         in the kernel's last store: a negative maximum is stored as +0 (a maximum of -0 or NaN
//                         as it is). The backward pass then expects the gradient of the value in front of that
//                         ReLU: the caller masks grad_pooled with the ReLU mask of the pooled output.

enum { SPC_ENCODER_NORM_LAYER = 0, SPC_ENCODER_NORM_RMS = 1 };

// Weights of one encoder in the layouts the kernels read. All device pointers.
typedef struct SpcSlotEncoderWeights {
    int32_t width;               // D
    int32_t feature_pad;         // 16 or 32
    int32_t norm;                // SPC_ENCODER_NORM_LAYER or SPC_ENCODER_NORM_RMS
    int32_t relu_pooled;         // 1: pooled_out = relu(max over the valid slots)
    const uint16_t *w1_padded;   // bf16 [D][feature_pad], columns >= F are zero
    const float *b1;             // f32 [D], bf16-rounded values
    const float *gamma;          // f32 [D] norm weight
    const float *beta;           // f32 [D] LayerNorm bias (required then); not read with SPC_ENCODER_NORM_RMS
                                 // (may be NULL)
    const uint16_t *w2;          // bf16 [D][D] row-major (out, in), read by the backward kernel
    const uint16_t *w2_chunked;  // bf16 [D/32][D][32]: w2 with the input dimension split into chunks of 32, read
                                 // by the forward kernel
    const float *b2;             // f32 [D], bf16-rounded values
    int32_t fp8_normed;          // 1: FP8 emulation of the second layer's input (see "FP8 emulation" at the end of
                                 // this file): normed is rounded to e4m3 at the scale 2^SPC_FP8_NORMED_SHIFT, in
                                 // the forward kernel, which stores those values. 0: bf16, as in the reference.
                                 // 2: the same values, and the forward kernel's second-layer product runs on the
                                 // FP8 tensor cores ("Native FP8" at the end of this file) from w2_fp8_chunked;
                                 // the stored activations are those of 1 (or their codes, normed_codes) and the
                                 // backward kernels compute what they compute with 1.
                                 // 3: per-block scaling ("Per-block scaling" at the end of this file): normed is
                                 // rounded to e4m3 per block of 32 values of a row at the block's own scale (from its
                                 // float32 values), and the product multiplies its codes by w2_fp8_chunked's with
                                 // the block scales w2_mx_scales. Other numbers than 1 and 2.
    const uint8_t *w2_fp8_chunked;  // e4m3 codes in w2_chunked's layout, the weight at the scale 2^(*w2_fp8_shift)
                                    // (spc_fp8_cast_bf16 of w2_chunked); read with fp8_normed 2, else may be NULL
    const int32_t *w2_fp8_shift;    // i32 [1]
    const uint8_t *w2t_fp8_chunked;  // the same codes for w2 transposed, chunk-major [D/32][D][32]: chunk c holds
                                     // w2[c * 32 + k][n] at [c][n][k] (spc_fp8_transpose_chunked_codes of
                                     // w2_fp8_chunked); read by the backward kernel with a native FP8 gradient
                                     // (SpcSlotEncoderFp8Gradient), else may be NULL
    int32_t normed_codes;  // with fp8_normed 2: 1 = the stored activations (normed_out of the forward kernel, normed
                           // of the backward calls) are e4m3 codes, one byte per value, whose value times
                           // 2^SPC_FP8_NORMED_SHIFT is the bf16 value fp8_normed 1 stores: half the bytes for the
                           // forward kernel to write and the W2 kernel to read, the same numbers. 0: bf16 values.
                           // With fp8_normed 3: 2 = the codes [rows * slots][D] followed by their block scales
                           // [rows * slots][spc_mx_scale_stride(D)] (by rows), 0 = the bf16 values those stand for.
                           // Must be 0 with fp8_normed 0 or 1.
    // per-block scaling (fp8_normed 3, "Per-block scaling"): w2_fp8_chunked and w2t_fp8_chunked hold codes by blocks,
    // w2 [out][in] quantized by rows (blocks of 32 inputs: one per chunk) and by columns (blocks of 32 outputs), with
    // these scales: w2_mx_scales [D (out)][spc_mx_scale_stride(D)], w2t_mx_scales [D (in)][...]; else may be NULL
    const uint8_t *w2_mx_scales;
    const uint8_t *w2t_mx_scales;
    int32_t kernel;  // SPC_ENCODER_KERNELS_FASTEST or SPC_ENCODER_KERNELS_FIRST (below)
} SpcSlotEncoderWeights;
// SpcSlotEncoderWeights::kernel: which kernels the encoder's calls run. SPC_ENCODER_KERNELS_FASTEST: the second kernels
// where they exist, else the first. The second backward kernel (slot_encoder_native_backward.cu: width 256, RMSNorm, a
// native FP8 gradient with one scale per tensor, 16 slots or more) sums the same weight-gradient values in another
// order; the second forward kernel (slot_encoder_native_forward.cu: width 256, RMSNorm, native FP8, codes or nothing
// stored) gives the first's results bit for bit. SPC_ENCODER_KERNELS_FIRST: always the first kernels (slot_encoder.cu),
// for comparisons.
enum { SPC_ENCODER_KERNELS_FASTEST = 0, SPC_ENCODER_KERNELS_FIRST = 1 };

// pooled_out: bf16, row b at pooled_out + b * pooled_row_stride, D values (lets the caller write into a column
//             range of the concatenated feature matrix; 16-byte aligned, pooled_row_stride a multiple of 8)
// normed_out: [row_count * slot_count][D] post-ReLU activations for the backward pass (bf16, or e4m3 codes with
//             weights->normed_codes), or NULL (inference)
// argmax_out: uint8 [row_count][D] winning slot per pooled feature, or NULL; required exactly when normed_out is
int spc_slot_encoder_forward(spc_stream_t stream, const SpcSlotEncoderWeights *weights, const SpcSlotInput *input,
                             int32_t row_count, uint16_t *pooled_out, int64_t pooled_row_stride,
                             void *normed_out, uint8_t *argmax_out);
// The same for an encoder with relu_pooled, which also writes the ReLU mask of its pooled output (the layout of
// spc_relu_mask_bf16, below) in its last store, so the caller needs no pass over the pooled matrix for it:
// pooled_mask_out: the encoder's D / 8 mask bytes of row b at pooled_mask_out + b * pooled_mask_row_bytes. A caller
//             whose encoders write column ranges of one matrix passes the matrix's mask plus the range's first
//             column / 8 (a multiple of 8 columns) and the mask's bytes per row. Bytes outside are not touched.
//             NULL: no mask.
// pooled_amax_out (or NULL): raised to the largest magnitude of the stored pooled values as bf16 bits (atomicMax,
//             the rule of spc_fp8_cast_bf16: set it to 0 before; encoders that write one matrix share the word), for
//             spc_fp8_cast_bf16_with_amax of that matrix. Both NULL: the call is spc_slot_encoder_forward.
// pooled_codes (or NULL): the e4m3 codes of the stored pooled values too (native FP8 trunk: layer 0's input as codes
//             with no cast pass), at a predicted scale: SpcPooledCodes below.
// NVFP4 trunk (nvfp4_codes, or NULL): the stored pooled values' NVFP4 codes too ("NVFP4" below), rounded to nearest,
// at a predicted tensor shift, nvfp4_shift[1] (spc_nvfp4_resolve_codes_bf16 then checks it): the encoder's first
// column of row 0 in the matrix's packed codes ([rows][row_stride / 2] bytes, so the encoder's column offset / 2) and
// in its block scales ([rows][row_stride / 16], the offset / 16); the encoder's first column and row_stride are
// multiples of 16. With nvfp4_codes, codes may be NULL (the rollout's pass needs no FP8 codes).
typedef struct SpcPooledCodes {
    uint8_t *codes;        // the encoder's first column of row 0, like pooled_out (8-byte aligned)
    int64_t row_stride;    // codes per row, a multiple of 8
    const int32_t *shift;  // [2]: shift[1] is the prediction (spc_fp8_resolve_codes_bf16 then checks it)
    uint8_t *nvfp4_codes;
    uint8_t *nvfp4_scales;
    const int32_t *nvfp4_shift;  // [2]
} SpcPooledCodes;
int spc_slot_encoder_forward_with_mask(spc_stream_t stream, const SpcSlotEncoderWeights *weights,
                                       const SpcSlotInput *input, int32_t row_count, uint16_t *pooled_out,
                                       int64_t pooled_row_stride, void *normed_out, uint8_t *argmax_out,
                                       uint8_t *pooled_mask_out, int64_t pooled_mask_row_bytes,
                                       uint32_t *pooled_amax_out, const SpcPooledCodes *pooled_codes);

// Scratch memory of one backward call. Sizes come from spc_slot_encoder_backward_scratch_sizes for the largest
// row_count the caller will use.
typedef struct SpcSlotEncoderScratch {
    float *w1_partial;     // f32 [block_capacity][D][feature_pad]
    float *vec_partial;    // f32 [4][block_capacity][D]: b2, gamma, beta (unused with RMSNorm), b1
    float *w2_partial;     // f32 [w2_block_capacity][D][D]
    int32_t block_capacity;     // rows for the main kernel's blocks plus the upper levels of their reduction
    int32_t w2_block_capacity;  // the same for the W2 kernel's row blocks
} SpcSlotEncoderScratch;

typedef struct SpcSlotEncoderScratchSizes {
    int32_t block_capacity;
    int32_t w2_block_capacity;
} SpcSlotEncoderScratchSizes;
SpcSlotEncoderScratchSizes spc_slot_encoder_backward_scratch_sizes(int32_t max_row_count, int32_t slot_count,
                                                                   int32_t sm_count);

// Where the parameter gradients of one encoder are accumulated (+=). f32, PyTorch layouts.
typedef struct SpcSlotEncoderGrads {
    float *w1;     // [D][F]
    float *b1;     // [D]
    float *gamma;  // [D]
    float *beta;   // [D] (required with LayerNorm); not written with SPC_ENCODER_NORM_RMS (may be NULL)
    float *w2;     // [D][D]
    float *b2;     // [D]
} SpcSlotEncoderGrads;

// Native FP8 in the backward pass ("Native FP8" at the end of this file; with fp8_normed 2 and the FP8 emulation of
// the gradients): grad_pooled comes unrounded, a column range of a tensor whose largest magnitude is known (the
// trunk's first input gradient reported it). The kernels round every value they load to the format at that
// tensor's scale, as spc_fp8_round_bf16_with_amax would (so the caller needs no rounding pass), and the main kernel's
// input-gradient product (the pooled gradient routed to its slots, times W2) multiplies the codes by
// weights->w2t_fp8_chunked on the FP8 tensor cores; the results are those of the bf16 kernels on the rounded
// tensor. A tensor that is not finite (amax >= 0x7F80) gives NaN codes (spc_fp8_cast_bf16's rule) and the bias
// gradient sums its values unrounded, as the emulation does.
// With block_scaling (fp8_normed 3, "Per-block scaling"): grad_pooled is already rounded by rows
// (spc_mx_round_bf16_rows); the main kernel takes each block's scale from its values (exactly) and multiplies the codes
// by w2t_fp8_chunked with w2t_mx_scales; the W2 kernel reads the values as they are; amax_bits is not read.
typedef struct SpcSlotEncoderFp8Gradient {
    int32_t format;             // SPC_FP8_E4M3 or SPC_FP8_E5M2
    const uint32_t *amax_bits;  // u32 [1]: the tensor's largest magnitude as bf16 bits
    int32_t block_scaling;      // 0 or 1
} SpcSlotEncoderFp8Gradient;

// grad_pooled: bf16, row b at grad_pooled + b * grad_row_stride, D values (16-byte aligned rows)
// fp8_gradient: NULL (grad_pooled is used as it is), or native FP8 (above)
// normed, argmax: what the forward call stored for the same rows (normed in the format weights->normed_codes says)
// The gradients are summed over the rows, rounded to bf16 where PyTorch's autocast would produce bf16 gradients
// (w1, b1, w2, b2) and added to grads.
int spc_slot_encoder_backward(spc_stream_t stream, const SpcSlotEncoderWeights *weights, const SpcSlotInput *input,
                              int32_t row_count, const uint16_t *grad_pooled, int64_t grad_row_stride,
                              const SpcSlotEncoderFp8Gradient *fp8_gradient, const void *normed, const uint8_t *argmax,
                              const SpcSlotEncoderScratch *scratch, int32_t sm_count, const SpcSlotEncoderGrads *grads);

// The three phases of spc_slot_encoder_backward, for callers that time them separately. They must run in this
// order on the same scratch: the main kernel (everything but the second layer's weight gradient) fills
// scratch.w1_partial and scratch.vec_partial, the W2 kernel fills scratch.w2_partial, and the reduction adds the
// sums over the blocks to grads. block_count_out and row_block_count_out are handed on to the reduction.
// A caller that computes the second layer's weight gradient itself skips the W2 kernel and passes
// row_block_count 0; the reduction then leaves grads->w2 alone.
int spc_slot_encoder_backward_main(spc_stream_t stream, const SpcSlotEncoderWeights *weights, const SpcSlotInput *input,
                                   int32_t row_count, const uint16_t *grad_pooled, int64_t grad_row_stride,
                                   const SpcSlotEncoderFp8Gradient *fp8_gradient, const uint8_t *argmax,
                                   const SpcSlotEncoderScratch *scratch, int32_t sm_count, int32_t *block_count_out);
int spc_slot_encoder_backward_w2(spc_stream_t stream, const SpcSlotEncoderWeights *weights, const SpcSlotInput *input,
                                 int32_t row_count, const uint16_t *grad_pooled, int64_t grad_row_stride,
                                 const SpcSlotEncoderFp8Gradient *fp8_gradient, const void *normed,
                                 const uint8_t *argmax, const SpcSlotEncoderScratch *scratch, int32_t sm_count,
                                 int32_t *row_block_count_out);
int spc_slot_encoder_backward_reduce(spc_stream_t stream, const SpcSlotEncoderWeights *weights,
                                     const SpcSlotInput *input, const SpcSlotEncoderScratch *scratch,
                                     int32_t block_count, int32_t row_block_count, const SpcSlotEncoderGrads *grads);

// ---------------------------------------------------------------------------------------------------------------
// Dense layers: element-wise kernels around the cuBLAS matrix products (the products themselves are called from
// host code, see src/policy). bf16 results are computed in float32 and rounded once, as PyTorch does for bfloat16
// tensors. "n" is an element count.

// out = bf16(gelu(in)), exact (erf) GELU; in and out may be the same buffer.
int spc_gelu_bf16(spc_stream_t stream, const uint16_t *in, uint16_t *out, int64_t n);
// grad_in = bf16(grad_out * gelu'(pre_activation)); grad_in may alias grad_out.
int spc_gelu_backward_bf16(spc_stream_t stream, const uint16_t *grad_out, const uint16_t *pre_activation,
                           uint16_t *grad_in, int64_t n);
// Fused pairs at the border between the bf16 trunk and the float32 head (same roundings as the separate steps):
//   out_f32 = float(bf16(gelu(in)))                              last GELU + cast to float32
//   grad_in = bf16(bf16(grad_out_f32) * gelu'(pre_activation))   cast of the head gradient + GELU backward
int spc_gelu_bf16_to_f32(spc_stream_t stream, const uint16_t *in, float *out, int64_t n);
int spc_gelu_backward_from_f32(spc_stream_t stream, const float *grad_out, const uint16_t *pre_activation,
                               uint16_t *grad_in, int64_t n);
// grad = activation > 0 ? grad : 0 in place (activation is the ReLU output).
int spc_relu_backward_f32(spc_stream_t stream, float *grad, const float *activation, int64_t n);

// ---- ReLU trunk (the second network design): the ReLU itself runs inside the matrix products (cuBLASLt's
// RELU_BIAS epilogue forward, DRELU backward, see gpu/linear.hpp), and DRELU reads which activations were positive
// from a bit mask. cuBLASLt can write that mask itself (RELU_AUX_BIAS), but below about 500 rows that epilogue
// selects an algorithm that is wrong by several bf16 steps in a fifth of the values (measured 2026-11-21, CUDA
// 13.0.2), so the masks are written by the kernels here, from the activations.
//
// A ReLU mask of a row-major [row_count][column_count] activation matrix: one bit per value, 0 where the
// activation is <= 0 and 1 elsewhere. That is PyTorch's rule for the ReLU's gradient (threshold_backward: no
// gradient where the output is <= 0), so a NaN activation passes its gradient on, as there. Row r takes
// spc_relu_mask_row_bits(column_count) bits, bit c of the row is bit (c % 8) of byte c / 8, and the bits past
// column_count are 0. This is the layout cuBLASLt's DRELU epilogue reads with
// CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_LD = spc_relu_mask_row_bits(column_count).
static inline int64_t spc_relu_mask_row_bits(int64_t column_count) { return (column_count + 127) / 128 * 128; }
static inline int64_t spc_relu_mask_bytes(int64_t row_count, int64_t column_count) {
    return row_count * (spc_relu_mask_row_bits(column_count) / 8);
}
// mask_out = the ReLU mask of activation (bf16).
int spc_relu_mask_bf16(spc_stream_t stream, const uint16_t *activation, int64_t row_count, int32_t column_count,
                       uint8_t *mask_out);
// out_f32 = float(activation): the cast in front of the float32 head. With mask_out != NULL the same pass also
// writes the activation's ReLU mask.
int spc_bf16_to_f32(spc_stream_t stream, const uint16_t *activation, int64_t row_count, int32_t column_count,
                    float *out, uint8_t *mask_out);
// grad_in = mask bit ? bf16(grad_out_f32) : 0: the cast of the head's float32 gradient back to bf16 and the ReLU
// backward of the last trunk layer in one pass.
int spc_relu_backward_from_f32(spc_stream_t stream, const float *grad_out, const uint8_t *mask, int64_t row_count,
                               int32_t column_count, uint16_t *grad_in);
// out[i] = bf16(in[i]), round to nearest even: the gradient of a bf16 tensor that was cast to float32 (bf16 heads:
// the loss gradient of the logits or values on its way back into the head).
int spc_f32_to_bf16(spc_stream_t stream, const float *in, uint16_t *out, int64_t n);
// out[i] += (float) in[i]
int spc_accumulate_bf16(spc_stream_t stream, const uint16_t *in, float *out, int64_t n);
// Value-head-only inputs (policy/policy.hpp, "Value-head-only inputs"). spc_gather_columns_bf16 writes columns
// [column, column + count) of a batch of observation rows as a bf16 matrix [row_count][pad], zeros in columns count
// .. pad - 1: out[b][c] = bf16(row[column + c]) with row = the observation row row_index ? row_index[b] : b of rows
// (IEEE half bits) or of rows_f32 (read instead when not NULL), row_stride values apart. count <= pad.
int spc_gather_columns_bf16(spc_stream_t stream, const uint16_t *rows, const float *rows_f32, const int32_t *row_index,
                            int64_t row_stride, int32_t column, int32_t count, int32_t pad, int64_t row_count,
                            uint16_t *out);
// hidden[r][j] = bf16(max((float) hidden[r][j] + s, 0)) with s = the float32 sum over k < pad of
// (float) inputs[r][k] * (float) weight[j][k], one fused multiply-add per k in k order from 0: the critic head's
// first layer with value-head-only
// inputs, on the bf16 output of its product with the trunk's output and the bias (rows hidden_stride values apart).
// inputs [row_count][pad], weight [width][pad].
int spc_add_inputs_product_relu_bf16(spc_stream_t stream, uint16_t *hidden, int64_t hidden_stride, int32_t width,
                                     const uint16_t *inputs, const uint16_t *weight, int32_t pad, int64_t row_count);
// out[i] = bf16((float) a[i] + (float) b[i]), round to nearest even: torch.add on two bf16 tensors, the way autograd
// adds the gradients of a bf16 tensor that has two consumers (the shared backbone's output under the two heads,
// policy_backward_shared). out may be a or b.
int spc_add_bf16(spc_stream_t stream, const uint16_t *a, const uint16_t *b, uint16_t *out, int64_t n);
// The same, and *amax_out (set it to 0 before) raised to the largest magnitude of the sums as bf16 bits (atomicMax, the
// rule of spc_fp8_cast_bf16's amax pass): for a native FP8 trunk, which casts that sum with it.
int spc_add_bf16_with_amax(spc_stream_t stream, const uint16_t *a, const uint16_t *b, uint16_t *out, int64_t n,
                           uint32_t *amax_out);
// The same sums written as FP8 codes of `format` instead of bf16 values: the codes spc_fp8_cast_bf16_with_amax would
// write for them, at the scale of their largest magnitude (*amax_out, set it to 0 before), whose shift lands in
// shift[0]. On entry shift[0] is the prediction of that shift (shift[1] is scratch): the codes are written at the
// predicted scale, and a second launch writes them again only when the prediction was wrong
// (spc_fp8_linear_forward_relu_codes's rule). For a native FP8 trunk, which reads the sum only as codes.
int spc_add_bf16_to_codes(spc_stream_t stream, const uint16_t *a, const uint16_t *b, int64_t n, int32_t format,
                          uint8_t *codes, int32_t *shift, uint32_t *amax_out);
// out[c] += sum over rows of in[r][c], summed in f32 by a fixed tree (chunks of rows in row order, then the levels
// of kernels/reduce.cuh), so the result is reproducible; the bf16 variant rounds the sum to bfloat16 first when
// round_to_bf16 is set (a bias gradient under autocast).
// partial_scratch: f32 [spc_column_sum_partial_rows(row_count)][column_count]
int64_t spc_column_sum_partial_rows(int64_t row_count);
int spc_column_sum_bf16(spc_stream_t stream, const uint16_t *in, int64_t row_count, int32_t column_count,
                        float *partial_scratch, float *out, int32_t round_to_bf16);
int spc_column_sum_f32(spc_stream_t stream, const float *in, int64_t row_count, int32_t column_count,
                       float *partial_scratch, float *out);
// Weight gradient of a layer with few outputs (a bf16 head's output layer: 12 logits or 1 value), where the matrix
// products are the wrong tool: cuBLASLt's product with the bias gradient takes 5.5 ms for 196,608 x 256 -> 12 on an
// RTX 5090, and cublasGemmEx adds its partial sums in bf16 (errors of several bf16 steps on small entries).
//   grad_weight[o][i] += bf16(sum over rows of grad_out[r][o] * in[r][i]),  o < out_width <= 16, i < in_width
// in: bf16 [row_count][in_width], grad_out: bf16 [row_count][out_width], grad_weight: f32 [out_width][in_width]
// (PyTorch's layout). The sum is taken in float32 by the fixed tree of the column sums (reproducible), and rounded
// once. partial_scratch: f32 [spc_column_sum_partial_rows(row_count)][out_width * in_width]
int spc_narrow_weight_gradient_bf16(spc_stream_t stream, const uint16_t *in, const uint16_t *grad_out,
                                    int64_t row_count, int32_t in_width, int32_t out_width, float *partial_scratch,
                                    float *grad_weight);
// The whole backward pass of a bf16 head's output layer (behind a ReLU, few outputs: 12 logits or 1 value) in one
// pass over the rows, in place of a cast, spc_narrow_weight_gradient_bf16, a column sum, a ReLU mask pass and the
// masked input-gradient product (each of those reads or writes all rows; this reads `in` once):
//   g[r][o]         = bf16(grad_out[r][o])                                  (spc_f32_to_bf16's rounding)
//   grad_weight[o][i] += bf16(sum over rows of g[r][o] * in[r][i])          (spc_narrow_weight_gradient_bf16's bits)
//   grad_bias[o]    += bf16(sum over rows of g[r][o])                       (spc_column_sum_bf16's bits, rounded)
//   grad_in[r][i]   = in[r][i] <= 0 ? +0 : bf16(sum over o of g[r][o] * weight[o][i])
// in is the ReLU's output (bf16 [row_count][in_width]), so it is also the mask (a value that is not <= 0 passes,
// spc_relu_mask_bf16's rule). grad_in's sum runs in float32 over o = 0, 1, ... from +0, one fused multiply-add per
// term (each product of two bf16 values is exact): the bits of std::fma in that order. tests/gpu/test_dense.cpp
// counts the values that differ from cuBLASLt's masked product of the same terms (RTX 5090, 2026-11-24: none of
// 31 million). weight: bf16 [out_width][in_width]; grad_out: f32 [row_count][out_width];
// grad_weight: f32 [out_width][in_width]; grad_bias: f32 [out_width]; grad_in: bf16 [row_count][in_width].
// out_width <= 16. partial_scratch: f32 [spc_column_sum_partial_rows(row_count)][out_width * (in_width + 1)]
int spc_head_output_backward_bf16(spc_stream_t stream, const uint16_t *in, const uint16_t *weight,
                                  const float *grad_out, int64_t row_count, int32_t in_width, int32_t out_width,
                                  float *partial_scratch, float *grad_weight, float *grad_bias, uint16_t *grad_in);
// The same for rows that are columns of wider row-major buffers (the shared network's two heads, whose hidden values
// and hidden gradients lie side by side in each row): row r of in starts at in + r * in_row_stride, row r of grad_in at
// grad_in + r * grad_in_row_stride (strides in values, each >= in_width). The same sums in the same order.
int spc_head_output_backward_bf16_strided(spc_stream_t stream, const uint16_t *in, int64_t in_row_stride,
                                          const uint16_t *weight, const float *grad_out, int64_t row_count,
                                          int32_t in_width, int32_t out_width, float *partial_scratch,
                                          float *grad_weight, float *grad_bias, uint16_t *grad_in,
                                          int64_t grad_in_row_stride);
// GELU backward of a row-major [row_count][column_count] layer fused with the bias gradient of the layer in front
// of the GELU: grad_in as spc_gelu_backward_bf16 / spc_gelu_backward_from_f32 compute it, and in the same pass
// column_sum_out[c] += bf16(sum over rows of grad_in[r][c]), the result of spc_column_sum_bf16(grad_in, ...,
// round_to_bf16 = 1). grad_in may alias a bf16 grad_out. column_count must be a multiple of 8 and all buffers
// 16-byte aligned (every device_alloc buffer is); other shapes take the two separate calls.
// partial_scratch: f32 [spc_column_sum_partial_rows(row_count)][column_count]
int spc_gelu_backward_bias_bf16(spc_stream_t stream, const uint16_t *grad_out, const uint16_t *pre_activation,
                                uint16_t *grad_in, int64_t row_count, int32_t column_count, float *partial_scratch,
                                float *column_sum_out);
int spc_gelu_backward_bias_from_f32(spc_stream_t stream, const float *grad_out, const uint16_t *pre_activation,
                                    uint16_t *grad_in, int64_t row_count, int32_t column_count,
                                    float *partial_scratch, float *column_sum_out);
// The working copies of the weights after an optimiser step, one launch per encoder and per trunk layer:
//   slot encoder (see SpcSlotEncoderWeights): padded bf16 w1, bf16 w2 in both layouts, bf16-rounded biases
//   trunk layer: bf16 weight and bias
int spc_refresh_slot_encoder_weights(spc_stream_t stream, const float *w1, const float *b1, const float *w2,
                                     const float *b2, int32_t width, int32_t feature_count, int32_t feature_pad,
                                     uint16_t *w1_padded_out, float *b1_out, uint16_t *w2_out,
                                     uint16_t *w2_chunked_out, float *b2_out);
int spc_cast_linear_bf16(spc_stream_t stream, const float *weight, const float *bias, int64_t weight_count,
                         int32_t bias_count, uint16_t *weight_out, uint16_t *bias_out);
// out[c][r] = bf16(in[r][c]) for a float32 [rows][columns] matrix (spc_cast_linear_bf16's rounding): a weight's bf16
// copy for the products that read it transposed (spc_bf16_linear_backward_input_masked_sum).
int spc_cast_bf16_transposed(spc_stream_t stream, const float *in, int32_t rows, int32_t columns, uint16_t *out);
// Every float32 value as three bf16 values whose sum is the value exactly (for finite values of magnitude at
// least 1e-31; a value that is not finite goes to the high piece): high = bf16(value), or the largest bf16 value
// where that would round to infinity, middle = bf16(value - high), low = value - high - middle. A product with a
// bf16 operand can then run on the tensor cores as three bf16 products without losing a bit of the float32
// weight (gpu/linear.hpp linear_forward_relu_bf16x3).
int spc_split_f32_bf16x3(spc_stream_t stream, const float *values, uint16_t *high_out, uint16_t *middle_out,
                         uint16_t *low_out, int64_t n);

// ---------------------------------------------------------------------------------------------------------------
// PPO: rollout step, advantages, loss gradients. Port of PufferDrive/opengigaflow/rl.py (evaluate, _ppo_loss,
// _compute_advantages) and pytorch.py (sample_logits). Rollout arrays are time-major: element [step][agent] is at
// step * agent_count + agent, and that position is the "transition index" used by row_index arrays.

// One batch of agents at one rollout step: samples an action per row from softmax(logits) and stores the step.
// Random draws come from Philox with key = seed and counter (agent row, rollout_step, stream), so they
// do not depend on how agents are batched. Row r is agent first_agent_row + r at rollout_step.
typedef struct SpcRolloutStep {
    const float *logits;             // f32 [rows][action_count], actor output
    const float *values;             // f32 [rows], critic output
    const float *raw_rewards;        // f32 [rows], from the simulator
    const uint8_t *raw_terminals;    // [rows]
    const uint8_t *raw_truncations;  // [rows]
    const uint8_t *raw_masks;        // [rows]
    const float *action_table;       // f32 [action_count][2]: the continuous action of each class
    int32_t *actions_out;            // [rows] sampled class
    float *logprobs_out;             // [rows] log-probability of the sampled class
    float *rewards_out;              // [rows] reward (+ gamma * value where the step was truncated, not terminated;
                                     // the value at most truncation_value_max)
    float *values_out;               // [rows]
    uint8_t *terminals_out;          // [rows] terminal | truncation
    uint8_t *masks_out;              // [rows]
    float *continuous_actions_out;   // f32 [rows][2], what the simulator receives
    int32_t row_count;
    int32_t action_count;
    int32_t first_agent_row;         // row of the first agent of this batch among all agents of the rank
    int32_t use_value_bootstrapping;
    int32_t normalize_rewards;       // reward = sign(r) * log1p(|r|) before the bootstrap term
    float gamma;
    float truncation_value_max;      // > 0: a truncated step pays gamma * min(value, this); 0: gamma * value
    uint64_t seed;
    uint64_t rollout_step;           // global step counter of the rank: unique per (epoch, step)
} SpcRolloutStep;
int spc_rollout_step(spc_stream_t stream, const SpcRolloutStep *step);

// Generalised advantage estimation in the reference's convention (rewards[t+1], values[t+1] and dones[t+1] feed
// advantages[t]; the last step's advantage is 0; done = terminal or masked; masked transitions get advantage 0).
// All arrays are [horizon][agent_count].
int spc_compute_advantages(spc_stream_t stream, const float *values, const float *rewards, const uint8_t *terminals,
                           const uint8_t *masks, float *advantages_out, int32_t horizon, int32_t agent_count,
                           float gamma, float gae_lambda);

// Sums over the valid (mask != 0) transitions, for the explained variance and the masked fraction:
// sums_out[0] = count, [1] = sum(returns), [2] = sum(returns^2), [3] = sum(advantages), [4] = sum(advantages^2),
// with returns = advantages + values. partial_scratch: f64 [spc_reduce_partial_count(n) * 5].
int64_t spc_reduce_partial_count(int64_t n);
int spc_valid_statistics(spc_stream_t stream, const float *advantages, const float *values, const uint8_t *masks,
                         int64_t n, double *partial_scratch, double *sums_out);

// Advantage normalisation statistics of one minibatch, in two steps so that several ranks can add up their sums
// in between (the reference all-reduces the mean and the squared deviations separately):
//   spc_indexed_sum                 sum_out[0] = sum of values[row_index[i]]
//   spc_indexed_squared_deviation   sum_out[0] = sum of (values[row_index[i]] - mean)^2, mean = *sum_in / total_count
//   spc_finish_advantage_stats      stats_out = { (float) mean, (float) sqrt(squared_deviation / (total_count - 1)) }
// partial_scratch: f64 [spc_reduce_partial_count(row_count)].
int spc_indexed_sum(spc_stream_t stream, const float *values, const int32_t *row_index, int64_t row_count,
                    double *partial_scratch, double *sum_out);
int spc_indexed_sum_and_sq(spc_stream_t stream, const float *values, const int32_t *row_index, int64_t row_count,
                           double *partial_scratch, double *sums_out);
int spc_indexed_squared_deviation(spc_stream_t stream, const float *values, const int32_t *row_index,
                                  int64_t row_count, const double *sum_in, int64_t total_count,
                                  double *partial_scratch, double *sum_out);
int spc_finish_advantage_stats(spc_stream_t stream, const double *sum_in, const double *squared_deviation_in,
                               int64_t total_count, float *stats_out);
int spc_finish_advantage_stats_from_moments(spc_stream_t stream, const double *sums_in, int64_t total_count,
                                            float *stats_out);

// Clipped policy loss and entropy bonus of one chunk of a minibatch: writes d loss / d logits and adds the chunk's
// share of the minibatch means to stat_sums = { policy_loss, entropy, approx_kl, clipfrac }.
//   loss = mean(max(-A * ratio, -A * clamp(ratio, 1 - clip, 1 + clip))) - ent_coef * mean(entropy)
//   A = (advantage - mean) / (std + 1e-8), ratio = exp(logprob(action) - old_logprob)
typedef struct SpcPolicyLoss {
    const float *logits;           // f32 [rows][action_count]
    const int32_t *row_index;      // [rows] transition index of each row
    const int32_t *actions;        // rollout arrays, indexed by transition
    const float *old_logprobs;
    const float *advantages;
    const float *advantage_stats;  // f32 [2]: mean and std of the whole minibatch's advantages
    float *grad_logits_out;        // f32 [rows][action_count]
    double *partial_scratch;       // f64 [spc_reduce_partial_count(rows) * 4]
    double *stat_sums;             // f64 [4], accumulated
    int32_t row_count;
    int32_t action_count;
    float clip_coef;
    float ent_coef;
    float mean_scale;              // 1 / rows of the whole minibatch: turns row sums into the minibatch mean
    float grad_weight;             // weight of this minibatch inside its gradient-accumulation group (1 if alone)
} SpcPolicyLoss;
int spc_ppo_policy_loss(spc_stream_t stream, const SpcPolicyLoss *loss);

// Value loss of one chunk: writes vf_coef * d value_loss / d values and adds to stat_sums[0] (value_loss).
//   value_loss = mean(0.5 * (value - return)^2), return = advantage + old_value; with vf_clip_coef >= 0 the
//   reference's clipped variant 0.5 * max((v - ret)^2, (old + clamp(v - old, -c, c) - ret)^2)
typedef struct SpcValueLoss {
    const float *values;           // f32 [rows], critic output
    const int32_t *row_index;
    const float *old_values;       // rollout arrays, indexed by transition
    const float *advantages;
    float *grad_values_out;        // f32 [rows]
    double *partial_scratch;       // f64 [spc_reduce_partial_count(rows)]
    double *stat_sums;             // f64 [1], accumulated
    int32_t row_count;
    float vf_coef;
    float vf_clip_coef;            // negative: no clipping
    float mean_scale;
    float grad_weight;
} SpcValueLoss;
int spc_ppo_value_loss(spc_stream_t stream, const SpcValueLoss *loss);

// ---------------------------------------------------------------------------------------------------------------
// Optimiser: gradient-norm clipping and AdamW as torch.nn.utils.clip_grad_norm_ and torch.optim.AdamW compute them.

// sum_out[0] = sum of values[i]^2, in f64. partial_scratch: f64 [spc_reduce_partial_count(n)].
int spc_sum_squares(spc_stream_t stream, const float *values, int64_t n, double *partial_scratch, double *sum_out);

// One AdamW step on params[0..n) with gradients scaled by min(1, max_grad_norm / (norm + 1e-6)), where
// norm = sqrt(*grad_sum_squares) (pass max_grad_norm <= 0 to skip clipping). Does not modify grads.
//   p *= 1 - lr * weight_decay;  m += (1 - beta1) * (g - m);  v = v * beta2 + (1 - beta2) * g * g
//   p -= (lr / bias_correction1) * m / (sqrt(v) / sqrt(bias_correction2) + eps)
// An element i with skip[i] != 0 is left alone (its parameter and both moments): the weight matrices that Muon steps
// (gpu/muon.hpp; the trainer's optimizer). skip null: none (AdamW for every parameter, the reference's update).
typedef struct SpcAdamW {
    float *params;
    const float *grads;
    float *first_moment;
    float *second_moment;
    const double *grad_sum_squares;  // device f64 [1]
    int64_t n;
    float max_grad_norm;
    float decay_factor;           // 1 - lr * weight_decay
    float one_minus_beta1;
    float beta2;
    float one_minus_beta2;
    float step_size;              // lr / (1 - beta1^t)
    float bias_correction2_sqrt;  // sqrt(1 - beta2^t)
    float eps;
    const uint8_t *skip;          // u8 [n] or null
} SpcAdamW;
int spc_adamw_step(spc_stream_t stream, const SpcAdamW *step);
// Indexed AdamW over only the non-Muon parameter indices (0..index_count) within params/grads/moments.
typedef struct SpcAdamWIndexed {
    float *params;
    const float *grads;
    float *first_moment;
    float *second_moment;
    const double *grad_sum_squares;  // device f64 [1]
    const int32_t *indices;          // device i32 [index_count]
    int64_t index_count;
    float max_grad_norm;
    float decay_factor;
    float one_minus_beta1;
    float beta2;
    float one_minus_beta2;
    float step_size;
    float bias_correction2_sqrt;
    float eps;
} SpcAdamWIndexed;
int spc_adamw_step_indexed(spc_stream_t stream, const SpcAdamWIndexed *step);

// Muon's element-wise steps on one weight matrix of n values (gpu/muon.hpp runs the whole step: these, a Newton-Schulz
// iteration of bf16 products, and the parameter update). The arithmetic is that of torch.optim.Muon (PyTorch 2.12,
// nesterov=True) on the GPU, operation by operation; torch's lerp is a + w (b - a) for |w| < 0.5 and
// b - (b - a)(1 - w) otherwise, each one fused multiply-add (tests/gpu/test_muon.cpp compares with torch's values).
//
// The momentum and the Nesterov update, from the gradient clipped as spc_adamw_step clips it:
//   g = grad * clip                     clip = min(1, max_grad_norm / (sqrt(*grad_sum_squares) + 1e-6))
//   m = lerp(m, g, first_weight)        buf.lerp_(grad, 1 - momentum)
//   u = lerp(g, m, momentum)            grad.lerp(buf, momentum)
//   update_out[i] = bf16(u)             update.bfloat16()
// and *sum_squares_out = the sum of the squares of the bf16 values, in f64 by a fixed tree (the input of the
// normalisation). Does not modify grads. max_grad_norm <= 0: no clipping.
typedef struct SpcMuonMomentum {
    const float *grads;              // f32 [n]
    float *momentum_buffer;          // f32 [n]
    const double *grad_sum_squares;  // device f64 [1]: the squared norm of the gradient's clipping group
    uint16_t *update_out;            // bf16 [n]
    double *partial_scratch;         // f64 [spc_reduce_partial_count(n)]
    double *sum_squares_out;         // device f64 [1]
    int64_t n;
    float max_grad_norm;
    float first_weight;              // (float) (1 - momentum), the difference taken in double as Python takes it
    float momentum;                  // (float) momentum
} SpcMuonMomentum;
int spc_muon_momentum(spc_stream_t stream, const SpcMuonMomentum *step);

// The input of the Newton-Schulz iteration, in place: x[i] = bf16(x[i] / d) with
// d = max(bf16(sqrt(*sum_squares)), bf16(eps)) (torch: ortho_grad.div_(ortho_grad.norm().clamp(min=eps)) on bf16).
int spc_muon_normalize(spc_stream_t stream, uint16_t *x, int64_t n, const double *sum_squares, float eps);

// The parameter update: params[i] = fma(-step_size, orthogonalized[i], params[i] * decay_factor)
// (torch: param.mul_(1 - lr * weight_decay); param.add_(update, alpha=-adjusted_lr)).
int spc_muon_apply(spc_stream_t stream, float *params, const uint16_t *orthogonalized, int64_t n, float decay_factor,
                   float step_size);

// Batched Muon element-wise kernels: one launch across all hidden matrices.
typedef struct SpcMuonBatchEntry {
    float *params;
    const float *grads;
    float *momentum_buffer;
    const double *grad_sum_squares;
    uint16_t *x_in;
    const uint16_t *x_out;
    double *partial_scratch;
    double *sum_squares;
    double sqrt_max_side;
    int64_t n;
    int32_t block_offset;
    int32_t block_count;
} SpcMuonBatchEntry;
int spc_muon_momentum_batch(spc_stream_t stream, const SpcMuonBatchEntry *entries, int32_t entry_count,
                            int32_t total_blocks, float max_grad_norm, float first_weight, float momentum);
int spc_muon_normalize_batch(spc_stream_t stream, const SpcMuonBatchEntry *entries, int32_t entry_count,
                             int32_t total_blocks, float eps);
int spc_muon_apply_batch(spc_stream_t stream, const SpcMuonBatchEntry *entries, int32_t entry_count,
                         int32_t total_blocks, float decay_factor, double learning_rate, double update_rms);

// values[i] = 0
int spc_zero_f32(spc_stream_t stream, float *values, int64_t n);
int spc_zero_f64(spc_stream_t stream, double *values, int64_t n);

// ---------------------------------------------------------------------------------------------------------------
// Transition selection for the PPO update (the advantage filter and the per-epoch permutation). These functions
// use Thrust; the three that return a count wait for the stream.

// Collects the indices of the valid transitions (mask != 0) into index_out and |advantage| of each into
// abs_advantage_out; with sort_descending the pairs are sorted by |advantage|, largest first (stable).
// *valid_count_out (host) receives their number.
int spc_select_valid(spc_stream_t stream, const float *advantages, const uint8_t *masks, int64_t n,
                     int32_t sort_descending, int32_t *index_out, float *abs_advantage_out,
                     int64_t *valid_count_out);
// *count_out (host) = number of leading elements of sorted_descending[0..n) that are >= threshold.
int spc_count_at_least(spc_stream_t stream, const float *sorted_descending, int64_t n, float threshold,
                       int64_t *count_out);
// *count_out (host) = how many of the transitions index[0..n) are a row of their env batch's tail: transition %
// batch_rows >= tail_first, with 0 <= tail_first <= batch_rows. Transitions are numbered step * agents + agent and
// the agents are whole env batches of batch_rows rows, so that is the transition's row within its batch; the tail
// of a batch holds the rows of its log-replay workers (env/env_pool.hpp, EnvBatch). Waits for the stream.
int spc_count_batch_tail_rows(spc_stream_t stream, const int32_t *index, int64_t n, int32_t batch_rows,
                              int32_t tail_first, int64_t *count_out);
// permutation_out[0..n) = index[0..n) in a random order drawn from Philox(seed; element, permutation_number).
// key_scratch: u64 [n]. permutation_out must not alias index.
int spc_random_permutation(spc_stream_t stream, const int32_t *index, int64_t n, uint64_t seed,
                           uint64_t permutation_number, uint64_t *key_scratch, int32_t *permutation_out);

// ---------------------------------------------------------------------------------------------------------------
// Evaluation actions: the continuous action the reference's evaluation gives a discrete policy
// (PufferDrive opengigaflow/pytorch.py sample_logits with action_selection "mean" or "mode", env_continuous, as
// rl.py _run_eval_rollout calls it under bf16 autocast; ocean/torch.py discrete_probs_to_continuous_mean and
// action_table). Bit for bit as PyTorch 2.12 computes it on the GPU (tests/gpu/test_eval_actions.cpp):
//   probabilities  softmax of the row's logits in float32, by the arithmetic of PyTorch's warp softmax for 12
//                  classes: the maximum, expf(logit - maximum), their sum added in the butterfly order of a warp of
//                  16 lanes (the classes beyond 12 add zero), each exponential divided by the sum
//   mean           physical = bf16(bf16(probabilities) . bf16(physical table)), the dot product of all 12 classes
//                  in one bf16 tensor-core instruction with float32 accumulation (m16n8k16, the classes zero-padded
//                  to 16), as the reference's bf16 cuBLAS product computes it: a tensor core adds its 16 products
//                  in a way a sequence of float32 additions does not reproduce; then longitudinal =
//                  bf16(physical_long * (1 / long scale)), the negative or the positive scale by the sign,
//                  lateral = bf16(physical_lat * (1 / lateral scale)) (PyTorch divides by a scalar as a product with
//                  its float32 reciprocal), both clamped to [-1, 1]
//   mode           the normalised table's row of the most probable class, the first of equal ones (torch.argmax)
// The reference then widens the bf16 values to float32, as the output here holds them.
#define SPC_EVAL_ACTION_CLASSES 12
enum { SPC_EVAL_ACTION_MEAN = 0, SPC_EVAL_ACTION_MODE = 1 };
typedef struct SpcEvalActionTable {
    float physical[SPC_EVAL_ACTION_CLASSES][2];    // class k: (longitudinal, lateral) jerk in m/s^3
    float normalized[SPC_EVAL_ACTION_CLASSES][2];  // class k: the policy's action table, each in [-1, 1]
    float long_negative_scale;                     // -JERK_LONG[0]: divides a negative longitudinal mean
    float long_positive_scale;                     // JERK_LONG[last]: divides any other longitudinal mean
    float lateral_scale;                           // JERK_LAT[last]
} SpcEvalActionTable;
// logits: f32 [rows][SPC_EVAL_ACTION_CLASSES]; actions_out: f32 [rows][2]. selection: SPC_EVAL_ACTION_MEAN or
// SPC_EVAL_ACTION_MODE.
int spc_eval_select_actions(spc_stream_t stream, const float *logits, int32_t rows, int32_t selection,
                            SpcEvalActionTable table, float *actions_out);

// The rest of what the reference's replay capture records per step (eval_replay.py capture_frame, outside the
// autocast): the softmax probabilities (rounded to bf16 when round_probs_to_bf16: a bf16 head's softmax returns bf16),
// the entropy of the distribution, and the most probable class (the first of equal ones) as a float. The
// probabilities are spc_eval_select_actions' bit for bit; the entropy is -sum(p * (logit - logsumexp)) in float32
// (the reference computes the same terms, its sum order may differ in the last bit: a displayed value).
// logits: f32 [rows][SPC_EVAL_ACTION_CLASSES]; probs_out [rows][classes], entropy_out [rows], class_out [rows].
int spc_eval_policy_outputs(spc_stream_t stream, const float *logits, int32_t rows, int32_t round_probs_to_bf16,
                            float *probs_out, float *entropy_out, float *class_out);
// The "pool winners" of the replay pages (ocean/torch.py pool_slot_counts): a slot encoder run in float32 on every
// slot of a row, valid or not, and per slot the number of the encoder's D features whose maximum over the slots it
// holds (the first of equal ones). Three steps around two float32 products (gpu/linear.hpp linear_forward_f32):
//   spc_eval_slot_features_f32  x [rows][slot_count][feature_count]: the block's features as float32 (from
//                               obs->rows_f32; traffic-control indices expanded to one-hot)
//   spc_eval_norm_relu_f32      in place on [n][width]: LayerNorm (beta given) or RMSNorm (beta NULL) with eps 1e-5,
//                               times gamma (plus beta), then ReLU
//   spc_eval_pool_winner_counts encoded [rows][slot_count][width] -> counts_out int16 [rows][slot_count]
int spc_eval_slot_features_f32(spc_stream_t stream, const SpcObsBlock *obs, int32_t rows, float *x_out);
int spc_eval_norm_relu_f32(spc_stream_t stream, float *values, int64_t n, int32_t width, const float *gamma,
                           const float *beta);
int spc_eval_pool_winner_counts(spc_stream_t stream, const float *encoded, int32_t rows, int32_t slot_count,
                                int32_t width, int16_t *counts_out);

// ---------------------------------------------------------------------------------------------------------------
// Tensor-core peak: the denominator of the MFU metrics. The same spin kernel as the reference's
// opengigaflow/tensor_core_peak.py: bf16 mma.sync on register-held fragments, no memory traffic in the loop. The
// FP8 variant (not in the reference) runs the 8-bit product (m16n8k32, e4m3 x e4m3, float32 accumulators) the same
// way: the peak for the products a run computes in FP8. The FP4 variant runs the NVFP4 product (m16n8k64, e2m1 x
// e2m1 with unit block scales: 64 products per instruction): the peak for the products of an NVFP4 trunk.
enum { SPC_TENSOR_CORE_BF16 = 0, SPC_TENSOR_CORE_FP8 = 1, SPC_TENSOR_CORE_FP4 = 2 };

// Enqueues launch_count launches of the spin kernel of the given precision on 4 blocks per SM.
// sink: f32 [spc_tensor_core_spin_sink_count(sm_count)]
int64_t spc_tensor_core_spin_sink_count(int32_t sm_count);
int spc_tensor_core_spin(spc_stream_t stream, int32_t precision, int32_t sm_count, float *sink, int32_t launch_count);
// Model FLOPs of one launch (2 FLOPs per multiply-add of every mma the launch executes).
double spc_tensor_core_spin_flops_per_launch(int32_t precision, int32_t sm_count);

// ---------------------------------------------------------------------------------------------------------------
// FP8 emulation (extensions.fp8_emulation; the user's experiment of 2026-11-23, PLAN.md section 10): what a trainer
// whose matrix products read 8-bit float operands would compute, on the bf16 products that exist.
//
// Why bf16 products can stand in: an FP8 value (e4m3: 3 mantissa bits, largest finite value 448; e5m2: 2 mantissa
// bits, 57344) times a power of two is a bf16 value, and the tensor cores add the products of FP8 operands exactly
// as they add those of bf16 operands (float32 accumulator; measured on an RTX 5090 and an RTX PRO 6000, PLAN.md
// entry of 2026-11-23 15:18). So a product whose operands were rounded to FP8 values at power-of-two scales gives
// the bits an FP8 product with those scales would give.
//
// With a power-of-two scale the rounding itself does not depend on the scale: every value is rounded to 4
// significant bits (e4m3) or 3 (e5m2), ties to even. The scale 2^shift only sets where the format ends: magnitudes
// above 448 * 2^shift (e4m3) or 57344 * 2^shift (e5m2) saturate there, magnitudes below 2^-6 * 2^shift or
// 2^-14 * 2^shift keep fewer bits (the format's subnormals, multiples of 2^-9 * 2^shift or 2^-16 * 2^shift), and
// half of that last step or less becomes 0.
enum { SPC_FP8_E4M3 = 0, SPC_FP8_E5M2 = 1 };

// Rounds a bf16 tensor in place to the format's values at the tensor's own scale: shift is the smallest integer
// with (largest magnitude of the tensor) <= (largest finite value of the format) * 2^shift, so nothing saturates.
// A tensor that is all zero, or that holds an infinity or a NaN, is left as it is. A signed zero keeps its sign.
// values: bf16 [n], 16-byte aligned. amax_scratch: u32 [1], overwritten (the largest magnitude as bf16 bits).
int spc_fp8_round_bf16(spc_stream_t stream, uint16_t *values, int64_t n, int32_t format, uint32_t *amax_scratch);

// The fixed scale of SpcSlotEncoderWeights::fp8_normed. normed = relu(norm(pre_norm) * gamma [+ beta]) is bounded
// by sqrt(D) * |gamma| [+ |beta|] (16 |gamma| for D = 256), so with shift -3 the e4m3 range is [2^-12, 56]: no
// value of a network whose norm weights stay below 3.5 can saturate, and values under 0.002 keep fewer bits.
#define SPC_FP8_NORMED_SHIFT (-3)

// ---------------------------------------------------------------------------------------------------------------
// Native FP8 (extensions.fp8_kernels: native; PLAN.md, entries of 2026-11-23 19:25 and later): the products of the
// emulation above computed from 8-bit operands on the FP8 tensor cores (m16n8k32, float32 accumulators). The
// numbers are the emulation's: the same scale and rounding per tensor, so a product differs from the emulated one
// only in the order its float32 sums are added. A tensor is stored as its FP8 codes and its shift: element i is
// code_value(codes[i]) * 2^shift, the value spc_fp8_round_bf16 leaves in the bf16 tensor.

// Converts a bf16 tensor to FP8 codes at the tensor's own scale (the scale and rounding of spc_fp8_round_bf16) and
// writes the shift to *shift. An all-zero tensor gets shift 0. A tensor that holds an infinity or a NaN gets NaN codes
// throughout (0x7F in both formats) and shift 0, so every product that reads it is NaN (the emulation leaves such a
// tensor as it is, and its products are not finite either). n <= 0: nothing is written.
// values: bf16 [n], 16-byte aligned. codes: u8 [n], 8-byte aligned. shift: i32 [1]. amax_scratch: u32 [1].
int spc_fp8_cast_bf16(spc_stream_t stream, const uint16_t *values, int64_t n, int32_t format, uint8_t *codes,
                      int32_t *shift, uint32_t *amax_scratch);
// The same in one pass, for a tensor whose largest magnitude (as bf16 bits, the rule of spc_fp8_cast_bf16's first
// pass) is already known: from the kernel that wrote the tensor (spc_fp8_linear_*'s amax_out).
int spc_fp8_cast_bf16_with_amax(spc_stream_t stream, const uint16_t *values, int64_t n, int32_t format,
                                const uint32_t *amax_bits, uint8_t *codes, int32_t *shift);
// The same for a tensor whose producers already wrote the codes at a predicted shift, shift[1] (SpcPooledCodes, the
// encoders' outputs that are layer 0's input): writes the shift to shift[0] and casts only when it differs from the
// prediction or the tensor is not finite (then all values, as above). The codes are spc_fp8_cast_bf16_with_amax's
// either way. shift: i32 [2].
int spc_fp8_resolve_codes_bf16(spc_stream_t stream, const uint16_t *values, int64_t n, int32_t format,
                               const uint32_t *amax_bits, uint8_t *codes, int32_t *shift);
// spc_fp8_round_bf16 in one pass, for a tensor whose largest magnitude (bf16 bits) is already known.
int spc_fp8_round_bf16_with_amax(spc_stream_t stream, uint16_t *values, int64_t n, int32_t format,
                                 const uint32_t *amax_bits);
// transposed[c][r] = codes[r][c] for a [rows][columns] matrix of codes (a weight's copy for the input gradient).
int spc_fp8_transpose_codes(spc_stream_t stream, const uint8_t *codes, int32_t rows, int32_t columns,
                            uint8_t *transposed);
// An encoder's W2 codes for its backward kernel (SpcSlotEncoderWeights::w2t_fp8_chunked): from w2_fp8_chunked
// ([D/32][D][32]: chunk c holds the inputs c * 32 .. c * 32 + 31 of every output), transposed_chunked[c][n][k] = the
// code of output c * 32 + k, input n. width: D, a multiple of 32.
int spc_fp8_transpose_chunked_codes(spc_stream_t stream, const uint8_t *chunked, int32_t width,
                                    uint8_t *transposed_chunked);
// spc_fp8_round_bf16_with_amax on a column range of a matrix: values[r * row_stride + c] for r < rows, c < columns,
// at the scale of the whole tensor's largest magnitude. columns and row_stride: multiples of 8; values 16-byte aligned.
int spc_fp8_round_bf16_columns_with_amax(spc_stream_t stream, uint16_t *values, int64_t rows, int32_t columns,
                                         int64_t row_stride, int32_t format, const uint32_t *amax_bits);

// A dense layer's forward product with its ReLU, from FP8 operands (the native form of linear_forward_relu_bf16,
// src/gpu/linear.hpp, on the emulation's tensors):
//   out[r][o] = bf16(relu(2^(*in_shift + *weight_shift) * sum_i code_value(in[r][i]) * code_value(weight[o][i])
//                         + bias[o]))
// in: e4m3 codes [row_count][in_width]; weight: e4m3 codes [out_width][in_width]; bias: bf16 [out_width]; out: bf16
// [row_count][out_width]. out_mask (or NULL): out's ReLU mask (the layout of spc_relu_mask_bf16). amax_out (or
// NULL): raised to the largest |out| as bf16 bits (atomicMax; set it to 0 before), for spc_fp8_cast_bf16_with_amax.
// in_width and out_width: multiples of 64. float32 sums, each output's in one fixed order.
int spc_fp8_linear_forward_relu(spc_stream_t stream, const uint8_t *in, const int32_t *in_shift,
                                const uint8_t *weight, const int32_t *weight_shift, const uint16_t *bias,
                                int32_t in_width, int32_t out_width, int32_t row_count, uint16_t *out,
                                uint8_t *out_mask, uint32_t *amax_out);
// The input gradient masked by the ReLU of the layer's input (the native form of linear_backward_input_drelu_bf16):
//   grad_in[r][i] = bit i of row r of input_relu_mask ? bf16(2^(*grad_out_shift + *weight_shift) *
//                   sum_o code_value(grad_out[r][o]) * code_value(weight[o][i])) : 0
// grad_out: codes [row_count][out_width] of grad_out_format; weight_transposed: the weight's e4m3 codes transposed,
// [in_width][out_width] (spc_fp8_transpose_codes); input_relu_mask: [row_count] rows of in_width bits; grad_in: bf16
// [row_count][in_width]; amax_out as above. out_width and in_width: multiples of 64.
int spc_fp8_linear_backward_input_masked(spc_stream_t stream, const uint8_t *grad_out, const int32_t *grad_out_shift,
                                         int32_t grad_out_format, const uint8_t *weight_transposed,
                                         const int32_t *weight_shift, const uint8_t *input_relu_mask, int32_t in_width,
                                         int32_t out_width, int32_t row_count, uint16_t *grad_in, uint32_t *amax_out);
// spc_fp8_linear_backward_input_masked's product with bf16 operands, on the same tiles (mma m16n8k16, the summed
// dimension in order): grad_in[r][i] = bit i of row r of input_relu_mask ? bf16(sum_o grad_out[r][o] *
// weight_transposed[i][o]) : 0. grad_out: bf16 [row_count][out_width]; weight_transposed: bf16 [in_width][out_width];
// amax_out (or NULL) as above. out_width: a multiple of 32; in_width: of 64.
int spc_bf16_linear_backward_input_masked(spc_stream_t stream, const uint16_t *grad_out,
                                          const uint16_t *weight_transposed, const uint8_t *input_relu_mask,
                                          int32_t in_width, int32_t out_width, int32_t row_count, uint16_t *grad_in,
                                          uint32_t *amax_out);
// The gradient of a bf16 tensor that feeds two bf16 layers behind a ReLU (the shared network's trunk output, read by
// both heads): the two masked input gradients above (a and b), each rounded to bf16, then added and rounded as
// spc_add_bf16 adds them, in one kernel (each block computes its tile of a, stores it to first_scratch [row_count]
// [in_width], computes b's and adds). Output either bf16 (grad_in; codes_out NULL; amax_out or NULL) or FP8 codes
// (codes_out, codes_shift, amax_out, codes_format: the scale prediction of spc_fp8_linear_backward_input_masked_codes;
// grad_in not written). out_width_a and out_width_b (each layer's outputs, summed over): multiples of 32.
int spc_bf16_linear_backward_input_masked_sum(spc_stream_t stream, const uint16_t *grad_out_a,
                                              const uint16_t *weight_transposed_a, int32_t out_width_a,
                                              const uint16_t *grad_out_b, const uint16_t *weight_transposed_b,
                                              int32_t out_width_b, const uint8_t *input_relu_mask, int32_t in_width,
                                              int32_t row_count, uint16_t *first_scratch, uint16_t *grad_in,
                                              int32_t codes_format, uint8_t *codes_out, int32_t *codes_shift,
                                              uint32_t *amax_out);
// The same for gradients whose rows lie grad_out_row_stride values apart in both buffers (the two heads' hidden
// gradients side by side in each row of one buffer: grad_out_b = grad_out_a + out_width_a). grad_out_row_stride: 0 (rows
// without gaps, as above) or a multiple of 8 that is at least both widths. The same bits.
int spc_bf16_linear_backward_input_masked_sum_strided(spc_stream_t stream, const uint16_t *grad_out_a,
                                                      const uint16_t *weight_transposed_a, int32_t out_width_a,
                                                      const uint16_t *grad_out_b, const uint16_t *weight_transposed_b,
                                                      int32_t out_width_b, int32_t grad_out_row_stride,
                                                      const uint8_t *input_relu_mask, int32_t in_width,
                                                      int32_t row_count, uint16_t *first_scratch, uint16_t *grad_in,
                                                      int32_t codes_format, uint8_t *codes_out, int32_t *codes_shift,
                                                      uint32_t *amax_out);
// The two products above with their output written as FP8 codes instead of bf16 values: for a native FP8 trunk, whose
// hidden activations and inner gradients are only ever read as codes, this saves the bf16 store and the cast pass.
// codes_out[r][o] is the code spc_fp8_cast_bf16_with_amax would write for the bf16 value the product computes (out or
// grad_in above), at the scale of the output's largest magnitude; amax_out (required, set to 0 before) gets that
// magnitude as above, and codes_shift[0] the scale's shift. On entry codes_shift[0] is the prediction of that shift (the
// tensor's shift in the pass before; any value is correct): the product writes the codes at the predicted scale, and a
// second launch returns at once when the prediction held, else computes the product again and writes them at the
// right scale. codes_shift: i32 [2] ([1] is scratch). codes_format: the backward product's codes (the gradient's
// format); the forward product writes e4m3.
int spc_fp8_linear_forward_relu_codes(spc_stream_t stream, const uint8_t *in, const int32_t *in_shift,
                                      const uint8_t *weight, const int32_t *weight_shift, const uint16_t *bias,
                                      int32_t in_width, int32_t out_width, int32_t row_count, uint8_t *codes_out,
                                      int32_t *codes_shift, uint8_t *out_mask, uint32_t *amax_out);
int spc_fp8_linear_backward_input_masked_codes(spc_stream_t stream, const uint8_t *grad_out,
                                               const int32_t *grad_out_shift, int32_t grad_out_format,
                                               const uint8_t *weight_transposed, const int32_t *weight_shift,
                                               const uint8_t *input_relu_mask, int32_t in_width, int32_t out_width,
                                               int32_t row_count, int32_t codes_format, uint8_t *codes_out,
                                               int32_t *codes_shift, uint32_t *amax_out);
// The gradient products that write codes, with a scale that may stay (extensions.fp8_scaling: tensor_sticky; other
// numbers than the emulation's, see PLAN.md, 2026-11-24 22:00). In training a gradient's largest magnitude crosses a
// power of two between two minibatches in every third or fourth pass (measured: 22 to 44 % per tensor), and with the
// rule above each crossing computes a product twice. scale_slack (0 to SPC_FP8_SCALE_SLACK_MAX; 0 is the rule above):
// the prediction is also kept when it is up to scale_slack binades larger than the tensor's scale, and when the codes
// are written again their scale is the tensor's plus scale_slack / 2 binades. So codes_shift[0] ends between the
// tensor's shift and that plus scale_slack, and the codes are spc_fp8_cast_bf16_with_amax's for a largest magnitude
// of the format's largest value * 2^codes_shift[0]: every value rounded to the format as before, at a scale up to
// 2^scale_slack coarser at the small end (an e5m2 gradient has 30 binades of normal values, an e4m3 one 15).
#define SPC_FP8_SCALE_SLACK_MAX 4
int spc_fp8_linear_backward_input_masked_codes_slack(spc_stream_t stream, const uint8_t *grad_out,
                                                     const int32_t *grad_out_shift, int32_t grad_out_format,
                                                     const uint8_t *weight_transposed, const int32_t *weight_shift,
                                                     const uint8_t *input_relu_mask, int32_t in_width,
                                                     int32_t out_width, int32_t row_count, int32_t codes_format,
                                                     uint8_t *codes_out, int32_t *codes_shift, uint32_t *amax_out,
                                                     int32_t scale_slack);
int spc_bf16_linear_backward_input_masked_sum_strided_slack(spc_stream_t stream, const uint16_t *grad_out_a,
                                                            const uint16_t *weight_transposed_a, int32_t out_width_a,
                                                            const uint16_t *grad_out_b,
                                                            const uint16_t *weight_transposed_b, int32_t out_width_b,
                                                            int32_t grad_out_row_stride, const uint8_t *input_relu_mask,
                                                            int32_t in_width, int32_t row_count, uint16_t *first_scratch,
                                                            uint16_t *grad_in, int32_t codes_format, uint8_t *codes_out,
                                                            int32_t *codes_shift, uint32_t *amax_out,
                                                            int32_t scale_slack);

// A dense layer's weight and bias gradients from FP8 operands: the native form of linear_backward_weight_bias_bf16
// (src/gpu/linear.hpp) on the emulation's tensors.
//   grad_weight[o][i] = bf16(2^(*grad_out_shift + *in_shift) * sum_r code_value(grad_out[r][o]) * code_value(in[r][i]))
//   grad_bias[o]      = bf16(2^(*grad_out_shift) * sum_r code_value(grad_out[r][o]))
// both overwritten. grad_out: FP8 codes [rows][out_width] of grad_out_format; in: e4m3 codes [rows][in_width]; both
// 16-byte aligned. The sums are float32 with a fixed order (the rows in `splits` parts, each part's sums added in
// order of the parts), so the result is reproducible; the emulated product differs only in that order. out_width
// and in_width: multiples of 64; rows >= 0 (0 rows: zero gradients). splits: spc_fp8_weight_gradient_splits fills
// the GPU (two blocks per SM). workspace: f32 [spc_fp8_weight_gradient_workspace_floats(out_width, in_width, splits)].
int32_t spc_fp8_weight_gradient_splits(int32_t sm_count, int32_t out_width, int32_t in_width, int32_t rows);
int64_t spc_fp8_weight_gradient_workspace_floats(int32_t out_width, int32_t in_width, int32_t splits);
int spc_fp8_weight_gradient(spc_stream_t stream, const uint8_t *grad_out, const int32_t *grad_out_shift,
                            int32_t grad_out_format, const uint8_t *in, const int32_t *in_shift, int32_t in_width,
                            int32_t out_width, int32_t rows, int32_t splits, float *workspace, uint16_t *grad_weight,
                            uint16_t *grad_bias);

// ---------------------------------------------------------------------------------------------------------------
// Per-block scaling (MXFP8; extensions.fp8_scaling: block; PLAN.md, entries of 2026-11-23 from 21:25): instead of
// one scale per tensor, every block of 32 consecutive values along the dimension that a product sums over has a
// power-of-two scale of its own, stored as one byte (ue8m0: the scale is 2^(byte - 127)). A block's scale is the
// tensor rule applied to the block: the smallest 2^s with the block's largest magnitude <= the format's largest finite
// value * 2^s, s kept inside [-100, 118]. Its values are rounded to the format at that scale (to nearest even,
// saturating) and stored as codes. A block that holds a value that is not finite gets NaN codes (0x7F) and the scale
// byte 127; an all-zero block keeps its zeros' codes and gets 127. The quantized values are bf16 values: a kernel
// that quantizes its float32 results rounds them to bf16 first, so a fused quantization stores the pass's codes.
// Two layouts, by the dimension the blocks run along (scale strides: spc_mx_scale_stride, four scales per 32-bit
// word):
//   by rows     blocks of 32 columns of a row. codes [rows][columns]; scales [rows][spc_mx_scale_stride(columns)]:
//               the block of columns 32 b .. 32 b + 31 of row r has scales[r * stride + b]
//   by columns  blocks of 32 rows of a column (rows past the end count as zeros). codes [rows][columns]; scales
//               [columns][spc_mx_scale_stride(rows)]: rows 32 b .. 32 b + 31 of column c have scales[c * stride + b]
// The products are mma.sync ... kind::mxf8f6f4.block_scale.scale_vec::1X (QMMA.SF on sm_120a): one scale per row of
// A, per column of B and per k32 step, applied inside the tensor core (operands measured, PLAN.md 21:31).
int32_t spc_mx_scale_stride(int32_t count);  // (count + 31) / 32, rounded up to a multiple of 4

// Quantizes a bf16 matrix (rows x columns at row_stride; columns and row_stride multiples of 64 and 8, values 16-byte
// aligned) by rows and/or by columns in one read: row_codes with row_scales and/or column_codes with column_scales
// (each pair both or neither; codes 8-byte aligned). format: SPC_FP8_E4M3 or SPC_FP8_E5M2. rows <= 0: nothing.
int spc_mx_quantize_bf16(spc_stream_t stream, const uint16_t *values, int32_t rows, int32_t columns, int64_t row_stride,
                         int32_t format, uint8_t *row_codes, uint8_t *row_scales, uint8_t *column_codes,
                         uint8_t *column_scales);
// Rounds a bf16 matrix in place by rows: every value becomes the value its row code stands for (the codes of
// spc_mx_quantize_bf16 by rows, as bf16); blocks that are all zero or hold a value that is not finite stay as they
// are. Same shapes as there. For the gradient of the encoders' pooled values, which several kernels read as bf16.
int spc_mx_round_bf16_rows(spc_stream_t stream, uint16_t *values, int32_t rows, int32_t columns, int64_t row_stride,
                           int32_t format);
// chunked[i / 32][o][i % 32] = codes[o][i]: a row-major [width][width] matrix of codes in the encoder kernels'
// chunk-major layout (SpcSlotEncoderWeights::w2_fp8_chunked). width: a multiple of 32.
int spc_fp8_chunk_codes(spc_stream_t stream, const uint8_t *codes, int32_t width, uint8_t *chunked);

// spc_fp8_linear_forward_relu and spc_fp8_linear_backward_input_masked with per-block scaling: the operands by rows
// along the summed dimension (in [rows][in_width] and weight [out_width][in_width] with scales per 32 of in_width;
// grad_out [rows][out_width] and the transposed weight [in_width][out_width] with scales per 32 of out_width), each
// with its scales; the rest as there (no amax).
int spc_mx_linear_forward_relu(spc_stream_t stream, const uint8_t *in, const uint8_t *in_scales, const uint8_t *weight,
                               const uint8_t *weight_scales, const uint16_t *bias, int32_t in_width, int32_t out_width,
                               int32_t row_count, uint16_t *out, uint8_t *out_mask);
int spc_mx_linear_backward_input_masked(spc_stream_t stream, const uint8_t *grad_out, const uint8_t *grad_out_scales,
                                        int32_t grad_out_format, const uint8_t *weight_transposed,
                                        const uint8_t *weight_transposed_scales, const uint8_t *input_relu_mask,
                                        int32_t in_width, int32_t out_width, int32_t row_count, uint16_t *grad_in);
// spc_fp8_weight_gradient with per-block scaling: grad_out [rows][out_width] and in [rows][in_width] by columns
// (blocks of 32 rows, the summed dimension), each with its scales [width][spc_mx_scale_stride(rows)]; splits and
// workspace as there; the bias gradient sums each block's values at its scale.
int spc_mx_weight_gradient(spc_stream_t stream, const uint8_t *grad_out, const uint8_t *grad_out_scales,
                           int32_t grad_out_format, const uint8_t *in, const uint8_t *in_scales, int32_t in_width,
                           int32_t out_width, int32_t rows, int32_t splits, float *workspace, uint16_t *grad_weight,
                           uint16_t *grad_bias);

// ---------------------------------------------------------------------------------------------------------------
// NVFP4 (extensions.fp8_scaling: nvfp4; PLAN.md, entries of 2026-11-25 from 11:34): the trunk's forward products and
// input gradients on 4-bit operands. A value is e2m1 (sign, 2 exponent bits, 1 mantissa bit: 0, 0.5, 1, 1.5, 2, 3, 4,
// 6) times its block's scale times the tensor's power-of-two scale 2^shift. Codes are packed two per byte, the first
// in the low nibble ([rows][width / 2] bytes); every block of 16 values along the dimension a product sums over has a
// scale byte (ue4m3: (1 + m / 8) * 2^(e - 7), bit 7 zero; [rows][width / 16] bytes); the tensor cores multiply the
// block scales in (mma.sync ... kind::mxf4nvf4.block_scale.scale_vec::4X ... e2m1.e2m1.f32.ue4m3: 64 products per
// instruction, twice FP8's). The tensor shift comes from the tensor's largest magnitude (spc_nvfp4_shift_of_amax_bits:
// with amax in [2^e, 2^(e + 1)) it is e - 10, so the largest block scale lies in [170.7, 341.3) of ue4m3's 448). A
// block's scale is the ue4m3 value nearest to its largest magnitude / 6 (as NVIDIA's recipe: the largest value of
// about half of the blocks then lies up to 6 % above 6 units and saturates). A tensor that holds an infinity or a NaN
// gets the shift SPC_NVFP4_SHIFT_NOT_FINITE (and codes and scales of 0): the products multiply the sums of such an
// operand by NaN, which is what the NaN codes of an FP8 tensor that is not finite give.
enum { SPC_NVFP4_SHIFT_NOT_FINITE = 1 << 20 };
int32_t spc_nvfp4_shift_of_amax_bits(uint32_t amax_bits);
// values [rows][columns] bf16 at row_stride (columns a multiple of 64, values 16-byte aligned) -> codes
// [rows][columns / 2] (4-byte aligned) and scales [rows][columns / 16], and *shift = the tensor shift of *amax_bits
// (the tensor's largest magnitude as bf16 bits: what the kernel that wrote the values reported, or
// spc_nvfp4_amax_bf16). stochastic = 0: round to nearest even (weights and activations). stochastic != 0: stochastic
// rounding (gradients): each value goes to one of its two neighbours with the probability of the distance covered,
// from a hash of its row, its column and seed (the same seed gives the same codes).
// fp8_codes (or NULL): the same read also writes the tensor's per-tensor FP8 codes ([rows][columns], no stride) in
// fp8_format and their shift to *fp8_shift: spc_fp8_cast_bf16_with_amax's codes and shift, for a product that stays
// FP8 (the trunk's weight gradient).
int spc_nvfp4_quantize_bf16_rows(spc_stream_t stream, const uint16_t *values, int32_t rows, int32_t columns,
                                 int64_t row_stride, const uint32_t *amax_bits, int32_t stochastic, uint32_t seed,
                                 uint8_t *codes, uint8_t *scales, int32_t *shift, int32_t fp8_format, uint8_t *fp8_codes,
                                 int32_t *fp8_shift);
// spc_nvfp4_quantize_bf16_rows (to nearest, no FP8 codes) for a tensor whose producers already wrote the codes and
// scales at a predicted shift, shift[1] (SpcPooledCodes: the encoders' outputs that are layer 0's input): writes the
// tensor's shift to shift[0], and quantizes only when the prediction does not lie 0 to 2 binades above the shift of
// *amax_bits (then at that shift plus one). The values are the quantizer's wherever a block's scale is a normal ue4m3
// number at both shifts. shift: i32 [2].
int spc_nvfp4_resolve_codes_bf16(spc_stream_t stream, const uint16_t *values, int32_t rows, int32_t columns,
                                 int64_t row_stride, const uint32_t *amax_bits, uint8_t *codes, uint8_t *scales,
                                 int32_t *shift);
// *amax_bits = the largest magnitude of count bf16 values as bf16 bits (0 for count 0)
int spc_nvfp4_amax_bf16(spc_stream_t stream, const uint16_t *values, int64_t count, uint32_t *amax_bits);
// A weight [out_width][in_width] (bf16; both widths multiples of 16) in tiles of 16 x 16 values with one scale each
// (NVIDIA's 2D block scaling), rounded to nearest even, written twice from the same rounded values: by rows for the
// forward product (codes [out][in / 2], scales [out][in / 16]) and transposed for the input gradient
// (codes_transposed [in][out / 2], scales_transposed [in][out / 16]); *shift: the tensor shift. amax_scratch: one word.
int spc_nvfp4_quantize_weight(spc_stream_t stream, const uint16_t *weight, int32_t out_width, int32_t in_width,
                              uint32_t *amax_scratch, uint8_t *codes, uint8_t *scales, uint8_t *codes_transposed,
                              uint8_t *scales_transposed, int32_t *shift);
// spc_fp8_linear_forward_relu and spc_fp8_linear_backward_input_masked for NVFP4 operands: the same kernel
// (tn::linear_kernel, operand format NVFP4_OPERANDS), the same epilogues and outputs. The summed width (in_width of
// the forward product, out_width of the input gradient) must be a multiple of 128, and both operands' scale bytes
// must start at a multiple of 8 (the kernel reads a row's eight scale bytes of a pipeline stage as one word); this
// holds for all four entry points here.
int spc_nvfp4_linear_forward_relu(spc_stream_t stream, const uint8_t *in, const int32_t *in_shift, const uint8_t *in_scales,
                                  const uint8_t *weight, const int32_t *weight_shift, const uint8_t *weight_scales,
                                  const uint16_t *bias, int32_t in_width, int32_t out_width, int32_t row_count,
                                  uint16_t *out, uint8_t *out_mask, uint32_t *amax_out);
int spc_nvfp4_linear_backward_input_masked(spc_stream_t stream, const uint8_t *grad_out, const int32_t *grad_out_shift,
                                           const uint8_t *grad_out_scales, const uint8_t *weight_transposed,
                                           const int32_t *weight_shift, const uint8_t *weight_transposed_scales,
                                           const uint8_t *input_relu_mask, int32_t in_width, int32_t out_width,
                                           int32_t row_count, uint16_t *grad_in, uint32_t *amax_out);
// The two products with their output as NVFP4 codes instead of bf16, written by the kernel that computes it (no bf16
// copy, no quantization pass), as spc_fp8_linear_forward_relu_codes writes FP8 codes: nvfp4_codes [rows][width / 2]
// and nvfp4_scales [rows][width / 16] of the output at a predicted tensor shift, nvfp4_shift[0], the shift of the
// pass before (the pair's second word is scratch). A second launch takes the shift of the largest magnitude the
// first one reported (*amax_out, zeroed by the caller) and returns at once in every block when the prediction lies 0
// to 2 binades above it; else it computes the product again and writes the codes at that shift plus one. The values
// are those of spc_nvfp4_quantize_bf16_rows on the bf16 output wherever a block's scale is a normal ue4m3 number at
// both shifts (a shift that is s too large makes the scale bytes 2^s times smaller and leaves the values alone).
// fp8_codes (or NULL) with fp8_shift [2]: the same launches also write the output's per-tensor FP8 codes, as the FP8
// codes variants do (the forward product e4m3; the input gradient in fp8_format with fp8_scale_slack), for a product
// that stays FP8 (the trunk's weight gradient). A launch that writes again writes both outputs.
// The forward product rounds to nearest even; the input gradient rounds stochastically from nvfp4_seed.
int spc_nvfp4_linear_forward_relu_codes(spc_stream_t stream, const uint8_t *in, const int32_t *in_shift,
                                        const uint8_t *in_scales, const uint8_t *weight, const int32_t *weight_shift,
                                        const uint8_t *weight_scales, const uint16_t *bias, int32_t in_width,
                                        int32_t out_width, int32_t row_count, uint8_t *fp8_codes, int32_t *fp8_shift,
                                        uint8_t *nvfp4_codes, uint8_t *nvfp4_scales, int32_t *nvfp4_shift,
                                        uint8_t *out_mask, uint32_t *amax_out);
int spc_nvfp4_linear_backward_input_masked_codes(spc_stream_t stream, const uint8_t *grad_out, const int32_t *grad_out_shift,
                                                 const uint8_t *grad_out_scales, const uint8_t *weight_transposed,
                                                 const int32_t *weight_shift, const uint8_t *weight_transposed_scales,
                                                 const uint8_t *input_relu_mask, int32_t in_width, int32_t out_width,
                                                 int32_t row_count, int32_t fp8_format, uint8_t *fp8_codes,
                                                 int32_t *fp8_shift, int32_t fp8_scale_slack, uint8_t *nvfp4_codes,
                                                 uint8_t *nvfp4_scales, int32_t *nvfp4_shift, uint32_t nvfp4_seed,
                                                 uint32_t *amax_out);
// spc_bf16_linear_backward_input_masked_sum_strided_slack with the sum's codes (codes_out, required) and an NVFP4
// copy of them beside it, rounded stochastically from nvfp4_seed: the gradient of the trunk's output as the two
// operands an NVFP4 trunk's backward pass reads.
int spc_bf16_linear_backward_input_masked_sum_strided_slack_nvfp4(
    spc_stream_t stream, const uint16_t *grad_out_a, const uint16_t *weight_transposed_a, int32_t out_width_a,
    const uint16_t *grad_out_b, const uint16_t *weight_transposed_b, int32_t out_width_b, int32_t grad_out_row_stride,
    const uint8_t *input_relu_mask, int32_t in_width, int32_t row_count, uint16_t *first_scratch, int32_t codes_format,
    uint8_t *codes_out, int32_t *codes_shift, uint32_t *amax_out, int32_t scale_slack, uint8_t *nvfp4_codes,
    uint8_t *nvfp4_scales, int32_t *nvfp4_shift, uint32_t nvfp4_seed);

#ifdef __cplusplus
}  // extern "C"
#endif
