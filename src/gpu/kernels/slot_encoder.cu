// Fused slot encoder kernels: forward, backward and the second-layer weight gradient (interface in gpu_api.h).
//
// Ported from the reference's NVRTC sources (PufferDrive/opengigaflow/ocean/cuda_slot_encoder.py: CUDA_SRC_FWD,
// CUDA_SRC_BWD, CUDA_SRC_W2 and their launch code). The tensor-core math, tiling, rounding points and reduction
// layout are unchanged. What differs from the reference:
//   - the input is a SpcSlotInput: the padded bf16 features of every (row, slot), written once per batch by the
//     preparation kernel below from the f16 observation rows (row gather, one-hot expansion of the
//     traffic-control columns, valid-slot counts; the reference gets a float32 tensor that PyTorch gathered,
//     widened and expanded), in the forward kernel's order and in the backward kernel's order. The encoder
//     kernels copy their x tiles from it in 16-byte pieces, each tile one contiguous run. Reading the observation
//     rows value by value inside the encoder kernels instead cost 10 % of the whole update on an RTX PRO 6000.
//   - the pooled output has a row stride, so it lands directly in the concatenated feature matrix
//   - the partial sums are reduced, rounded and accumulated into the gradient buffers by a kernel here (the
//     reference does that with torch ops)
//
// Do not change the arithmetic in these kernels without re-running tests/gpu/test_slot_encoder.cpp and the PyTorch
// parity tests: they compare bit patterns.
#include "gpu/kernels/fp8_common.cuh"
#include "gpu/kernels/kernel_common.cuh"
#include "gpu/kernels/reduce.cuh"
#include "gpu/kernels/slot_encoder_common.cuh"

// The stored activations' format (SpcSlotEncoderWeights::normed_codes): bf16 values, codes with the native kernel,
// codes with block scales with per-block scaling.
static bool normed_format_supported(const SpcSlotEncoderWeights *weights) {
    return weights->normed_codes == 0 || (weights->normed_codes == 1 && weights->fp8_normed == 2) ||
           (weights->normed_codes == 2 && weights->fp8_normed == 3);
}

// ================================================================================================================
// Input preparation
// ================================================================================================================
namespace prep {

constexpr int THREADS = 256;

// One thread decodes one 16-byte piece: 8 consecutive (padded) features of one slot of one row. A piece index counts
// row-major over [row][slot][piece of the slot], over the rows rounded up to whole forward blocks (the rows past
// row_count are zero in x_by_block); piece_shift is log2 of the pieces per slot.
template <class Value>
__global__ void prepare_x_kernel(SpcObsBlock obs, const Value *__restrict__ rows, int row_count, int piece_shift,
                                 uint16_t *__restrict__ x_by_block) {
    const uint32_t piece = blockIdx.x * (uint32_t) THREADS + threadIdx.x;
    const uint32_t flat_slot = piece >> piece_shift;
    const uint32_t q = piece - (flat_slot << piece_shift);
    const uint32_t slot_count = (uint32_t) obs.slot_count;
    const uint32_t b = flat_slot / slot_count;
    const uint32_t block_rows = (uint32_t) SPC_SLOT_INPUT_BLOCK_ROWS;
    if (b >= ((uint32_t) row_count + block_rows - 1) / block_rows * block_rows) return;
    const uint32_t slot = flat_slot - b * slot_count;
    uint4 values = make_uint4(0u, 0u, 0u, 0u);
    if (b < (uint32_t) row_count) {
        const Value *row = obs_row(obs, rows, b);
        uint32_t words[4];
        #pragma unroll
        for (int t = 0; t < 4; t++) {
            const int feature = (int) q * 8 + t * 2;
            float low = feature < obs.feature_count ? obs_feature(obs, row, (int) slot, feature) : 0.0f;
            float high = feature + 1 < obs.feature_count ? obs_feature(obs, row, (int) slot, feature + 1) : 0.0f;
            words[t] = pack_bf16x2(low, high);
        }
        values = make_uint4(words[0], words[1], words[2], words[3]);
    }
    // [block][slot][row in block][piece]
    const int64_t block_slot_row = ((int64_t) (b / block_rows) * slot_count + slot) * block_rows + b % block_rows;
    *(uint4 *) (x_by_block + ((block_slot_row << piece_shift) + q) * 8) = values;
}

template <class Value>
__global__ void prepare_counts_kernel(SpcObsBlock obs, const Value *__restrict__ rows, int row_count,
                                      int32_t *__restrict__ counts_out) {
    const int b = blockIdx.x * THREADS + threadIdx.x;
    if (b < row_count) counts_out[b] = obs_valid_count(obs, obs_row(obs, rows, b));
}

template <class Value>
cudaError_t launch_prepare(cudaStream_t stream, const SpcObsBlock &obs, const Value *rows, int32_t row_count,
                           int piece_shift, unsigned x_grid, uint16_t *x_by_block_out, int32_t *counts_out) {
    prepare_x_kernel<Value><<<x_grid, THREADS, 0, stream>>>(obs, rows, row_count, piece_shift, x_by_block_out);
    cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess || counts_out == nullptr) return error;
    const unsigned counts_grid = (unsigned) ((row_count + THREADS - 1) / THREADS);
    prepare_counts_kernel<Value><<<counts_grid, THREADS, 0, stream>>>(obs, rows, row_count, counts_out);
    return cudaGetLastError();
}

// ---- Every encoder of one observation buffer in one pass (spc_slot_encoder_prepare_inputs). A block owns
// FUSED_ROWS consecutive batch rows: it copies their observation rows, whole, into shared memory in 16-byte pieces
// (one read of each row instead of one per encoder, and those value by value), then writes each encoder's pieces slot
// by slot, so a slot's pieces of the block's rows are one contiguous range of x_by_block, and the counts. Each piece
// is prepare_x_kernel's, decoded by the same functions from the same bytes.
constexpr int FUSED_ROWS = 16;
constexpr int FUSED_THREADS = 256;
static_assert(SPC_SLOT_INPUT_BLOCK_ROWS % FUSED_ROWS == 0, "a block's rows lie in one forward block");
constexpr int FUSED_MAX_SHARED_BYTES = 96 * 1024;

struct FusedEncoder {
    SpcObsBlock obs;  // the encoder's columns; the rows, row_index and row_stride are the kernel's own arguments
    uint16_t *x_by_block;
    int32_t *counts;  // or null
    int piece_shift;  // log2 of the 16-byte pieces per slot
};
struct FusedEncoders {
    FusedEncoder encoder[SPC_PREPARE_MAX_ENCODERS];
    int count;
};

template <class Value, bool STATS>
__global__ void __launch_bounds__(FUSED_THREADS)
    prepare_fused_kernel(const __grid_constant__ FusedEncoders encoders, const Value *__restrict__ rows,
                         const int32_t *__restrict__ row_index, int64_t row_stride, int row_count,
                         uint64_t *__restrict__ slot_stats_out) {
    extern __shared__ uint4 shared_rows[];
    const int vectors_per_row = (int) (row_stride * (int64_t) sizeof(Value) / 16);
    const int first_row = (int) blockIdx.x * FUSED_ROWS;
    // the block's rows below row_count (i grows with the row, so the first row past it ends the copy)
    for (int i = (int) threadIdx.x; i < FUSED_ROWS * vectors_per_row; i += FUSED_THREADS) {
        const int r = i / vectors_per_row;
        const int b = first_row + r;
        if (b >= row_count) break;
        const int64_t physical = row_index != nullptr ? (int64_t) row_index[b] : (int64_t) b;
        shared_rows[i] = reinterpret_cast<const uint4 *>(rows + physical * row_stride)[i - r * vectors_per_row];
    }
    __syncthreads();
    const Value *shared_values = reinterpret_cast<const Value *>(shared_rows);
    const uint32_t block_rows = (uint32_t) SPC_SLOT_INPUT_BLOCK_ROWS;
    const int block_valid_rows = first_row < row_count ? min(FUSED_ROWS, row_count - first_row) : 0;
    if constexpr (STATS) {
        if (threadIdx.x == 0 && block_valid_rows > 0) {
            atomicAdd((unsigned long long *) &slot_stats_out[2 * SPC_PREPARE_MAX_ENCODERS],
                      (unsigned long long) block_valid_rows);
        }
    }
    for (int e = 0; e < encoders.count; ++e) {
        const FusedEncoder &encoder = encoders.encoder[e];
        const SpcObsBlock &obs = encoder.obs;
        const int piece_shift = encoder.piece_shift;
        const int pieces = (obs.slot_count * FUSED_ROWS) << piece_shift;
        for (int i = (int) threadIdx.x; i < pieces; i += FUSED_THREADS) {
            // i = (slot * FUSED_ROWS + r) * pieces per slot + q
            const int q = i & ((1 << piece_shift) - 1);
            const int slot_row = i >> piece_shift;
            const int slot = slot_row / FUSED_ROWS, r = slot_row - slot * FUSED_ROWS;
            const uint32_t b = (uint32_t) (first_row + r);
            uint4 values = make_uint4(0u, 0u, 0u, 0u);
            if (b < (uint32_t) row_count) {
                const Value *row = shared_values + (int64_t) r * row_stride;
                uint32_t words[4];
                #pragma unroll
                for (int t = 0; t < 4; t++) {
                    const int feature = q * 8 + t * 2;
                    float low = feature < obs.feature_count ? obs_feature(obs, row, slot, feature) : 0.0f;
                    float high = feature + 1 < obs.feature_count ? obs_feature(obs, row, slot, feature + 1) : 0.0f;
                    words[t] = pack_bf16x2(low, high);
                }
                values = make_uint4(words[0], words[1], words[2], words[3]);
            }
            // [block][slot][row in block][piece], as prepare_x_kernel writes it
            const int64_t block_slot_row =
                ((int64_t) (b / block_rows) * obs.slot_count + slot) * block_rows + b % block_rows;
            *(uint4 *) (encoder.x_by_block + ((block_slot_row << piece_shift) + q) * 8) = values;
        }
        if (encoder.counts != nullptr && (int) threadIdx.x < FUSED_ROWS) {
            const int b = first_row + (int) threadIdx.x;
            int vc = 0;
            if (b < row_count) {
                vc = obs_valid_count(obs, shared_values + (int64_t) threadIdx.x * row_stride);
                encoder.counts[b] = vc;
            }
            if constexpr (STATS) {
                int vc_sum = b < row_count ? vc : 0;
                int ne_sum = (b < row_count && vc > 0) ? 1 : 0;
                #pragma unroll
                for (int off = FUSED_ROWS / 2; off > 0; off >>= 1) {
                    vc_sum += __shfl_down_sync(0xFFFFu, vc_sum, off);
                    ne_sum += __shfl_down_sync(0xFFFFu, ne_sum, off);
                }
                if (threadIdx.x == 0) {
                    if (vc_sum > 0) {
                        atomicAdd((unsigned long long *) &slot_stats_out[2 * e], (unsigned long long) vc_sum);
                    }
                    if (ne_sum > 0) {
                        atomicAdd((unsigned long long *) &slot_stats_out[2 * e + 1], (unsigned long long) ne_sum);
                    }
                }
            }
        } else if constexpr (STATS) {
            if (encoder.counts == nullptr && threadIdx.x == 0 && block_valid_rows > 0) {
                atomicAdd((unsigned long long *) &slot_stats_out[2 * e],
                          (unsigned long long) block_valid_rows * (unsigned long long) obs.slot_count);
                atomicAdd((unsigned long long *) &slot_stats_out[2 * e + 1], (unsigned long long) block_valid_rows);
            }
        }
    }
}

template <class Value>
cudaError_t launch_prepare_fused(cudaStream_t stream, const FusedEncoders &encoders, const Value *rows,
                                 const int32_t *row_index, int64_t row_stride, int32_t row_count, int shared_bytes,
                                 uint64_t *slot_stats_out) {
    const unsigned grid = (unsigned) (spc_slot_input_block_rows(row_count) / FUSED_ROWS);
    if (slot_stats_out != nullptr) {
        static bool shared_memory_allowed_stats = false;
        if (!shared_memory_allowed_stats) {
            cudaError_t error = cudaFuncSetAttribute(prepare_fused_kernel<Value, true>,
                                                     cudaFuncAttributeMaxDynamicSharedMemorySize, FUSED_MAX_SHARED_BYTES);
            if (error != cudaSuccess) return error;
            shared_memory_allowed_stats = true;
        }
        prepare_fused_kernel<Value, true><<<grid, FUSED_THREADS, shared_bytes, stream>>>(
            encoders, rows, row_index, row_stride, row_count, slot_stats_out);
    } else {
        static bool shared_memory_allowed = false;
        if (!shared_memory_allowed) {
            cudaError_t error = cudaFuncSetAttribute(prepare_fused_kernel<Value, false>,
                                                     cudaFuncAttributeMaxDynamicSharedMemorySize, FUSED_MAX_SHARED_BYTES);
            if (error != cudaSuccess) return error;
            shared_memory_allowed = true;
        }
        prepare_fused_kernel<Value, false><<<grid, FUSED_THREADS, shared_bytes, stream>>>(
            encoders, rows, row_index, row_stride, row_count, nullptr);
    }
    return cudaGetLastError();
}

}  // namespace prep

// ================================================================================================================
// Forward
// ================================================================================================================
namespace fwd {

constexpr int BLOCK_B = SPC_SLOT_INPUT_BLOCK_ROWS;  // batch rows per block: the block of SpcSlotInput.x_by_block
constexpr int WARP_M = 16;
constexpr int WARP_N = 64;
constexpr int NWARPS_M = 4;
constexpr int MT = WARP_M / 16;

// D: encoder width (64/128/256), F_PAD: padded input features (16/32), STORE: the per-slot activations normed_out
// gets: 0 none (inference), 1 their bf16 values, 2 their e4m3 codes (FP8_MODE 2 only, SpcSlotEncoderWeights::
// normed_codes: half the bytes), RMS: RMSNorm between the two layers instead of LayerNorm (no mean, no beta; beta is
// not read).
// FP8_MODE (SpcSlotEncoderWeights::fp8_normed): 0 bf16, as in the reference. 1: FP8 emulation of the second layer's
// input: normed is rounded to e4m3 at the scale 2^SPC_FP8_NORMED_SHIFT instead of to bf16, for GEMM2 and for the
// stored activations. 2: native FP8 (gpu_api.h, "Native FP8"): the same rounding, and GEMM2 multiplies the e4m3
// codes of normed (kept in sA8) by those of W2 (w2_fp8, at the scale 2^*w2_fp8_shift) on the FP8 tensor cores
// (mma m16n8k32: one per 32 inputs where mode 1 does two m16n8k16), then applies both scales before the bias; the
// stored activations are mode 1's. Modes 0 and 1 are the same code as before mode 2 existed.
// relu_pooled: the pooled output is relu(max over the slots). pooled_mask_out (or NULL): the ReLU mask of the pooled
// output, the D / 8 bytes of row b at pooled_mask_out + b * pooled_mask_row_bytes (gpu_api.h, spc_relu_mask_bf16).
template <int D, int F_PAD, int FP8_MODE>
struct ForwardSmem {
    static constexpr int LDX = F_PAD + 8;    // bf16 elements per sX / sW1 row
    static constexpr int KCHUNK = 32;        // W2 inputs per streamed chunk
    static constexpr int LDW2 = KCHUNK + 8;  // bf16 per sW2 row (modes 0, 1)
    static constexpr int W2_CODE_ROW = KCHUNK;  // bytes per sW2 row (modes 2, 3: e4m3 codes, w2_code_offset)
    static constexpr int LDA = D + 8;        // bf16 per sAct row
    static constexpr int LDA8 = LDA * 2;     // bytes per sA8 row (overlaid on sAct, bank-conflict-free)
    static constexpr int X_BYTES = BLOCK_B * LDX * 2;
    static constexpr int W1_BYTES = D * LDX * 2;
    static constexpr bool NATIVE = FP8_MODE >= 2;  // codes overlaid in sAct, W2's codes resident or streamed
    // Keep all of W2's FP8 codes resident in shared memory when it fits without extra smem (D == 64: 4 KiB == 2 stages).
    static constexpr bool W2_RESIDENT = NATIVE && D == 64;
    static constexpr int W2_BYTES = W2_RESIDENT ? D * D : (NATIVE ? 2 * D * W2_CODE_ROW : 2 * D * LDW2 * 2);
    static constexpr int ACT_BYTES = BLOCK_B * LDA * 2;
    static constexpr int ACT8_BYTES = 0;  // sA8 overlays the first D bytes of each sAct row
    static constexpr int BLOCKS = D / 32;  // blocks of 32 inputs (mode 3): one per W2 chunk
    static constexpr int SCALE_BYTES = FP8_MODE == 3 ? (BLOCK_B + D) * BLOCKS : 0;  // sScaleA, sScaleW
    static constexpr int PARAM_BYTES = 4 * D * 4;
    static constexpr int BYTES = X_BYTES + W1_BYTES + W2_BYTES + ACT_BYTES + ACT8_BYTES + SCALE_BYTES + PARAM_BYTES;
    static_assert(SCALE_BYTES % 16 == 0, "the parameters behind the scales stay 16-byte aligned");
    static_assert(BYTES <= 101376, "within the 99 KiB of shared memory a block may have on sm_120");
};

// two float32 -> two e4m3 codes of value * 2^-shift in the low 16 bits (the rounding of fp8_round_pack_bf16x2)
__device__ __forceinline__ uint32_t e4m3x2_at_scale(float lo, float hi, Fp8Scale scale) {
    return f32x2_to_e4m3x2(lo * scale.into_format, hi * scale.into_format);
}
// the two bf16 values those codes stand for (a NaN stays a NaN, as in fp8_round_pack_bf16x2)
__device__ __forceinline__ uint32_t e4m3x2_values_bf16x2(uint32_t codes, float lo, float hi, Fp8Scale scale) {
    const float value_lo = e4m3_to_f32(codes & 0xFFu) * scale.from_format;
    const float value_hi = e4m3_to_f32((codes >> 8) & 0xFFu) * scale.from_format;
    return pack_bf16x2(lo != lo ? lo : value_lo, hi != hi ? hi : value_hi);
}

// Blocks per SM the forward kernel is built for: two where two fit into the SM's shared memory (100 KiB, 1 KiB of it
// per block for the driver: D = 128 with 16 padded features), then at most 128 registers; else one. (With one, the
// training variants of D = 128 took 140 to 157 registers and ran 8 warps per SM.)
template <int D, int F_PAD, int FP8_MODE>
constexpr int FORWARD_MIN_BLOCKS = 2 * (ForwardSmem<D, F_PAD, FP8_MODE>::BYTES + 1024) <= 102400 ? 2 : 1;

template <int D, int F_PAD, int STORE, bool RMS, int FP8_MODE>
__global__ void __launch_bounds__(32 * NWARPS_M * (D / WARP_N), (FORWARD_MIN_BLOCKS<D, F_PAD, FP8_MODE>))
slot_encoder_forward_kernel(SpcSlotInput input, const uint16_t *__restrict__ w1, const float *__restrict__ b1,
                            const float *__restrict__ gamma, const float *__restrict__ beta,
                            const uint16_t *__restrict__ w2, const uint8_t *__restrict__ w2_fp8,
                            const int32_t *__restrict__ w2_fp8_shift, const uint8_t *__restrict__ w2_mx_scales,
                            const float *__restrict__ b2,
                            void *__restrict__ normed_out, uint16_t *__restrict__ pooled_out,
                            int64_t pooled_row_stride, uint8_t *__restrict__ argmax_out, int B, int relu_pooled,
                            uint8_t *__restrict__ pooled_mask_out, int64_t pooled_mask_row_bytes,
                            uint32_t *__restrict__ pooled_amax_out, SpcPooledCodes pooled_codes) {
    using Smem = ForwardSmem<D, F_PAD, FP8_MODE>;
    constexpr bool FP8 = FP8_MODE != 0;      // the second layer's input is rounded to e4m3
    constexpr bool NATIVE = FP8_MODE >= 2;   // ... and multiplied as e4m3 codes
    constexpr bool MX = FP8_MODE == 3;       // ... in blocks of 32 inputs with their own scales (per-block scaling)
    static_assert(STORE >= 0 && STORE <= 2 && (STORE != 2 || NATIVE), "codes are stored by the native kernel only");
    uint16_t *const normed_values_out = (uint16_t *) normed_out;  // STORE 1
    uint8_t *const normed_codes_out = (uint8_t *) normed_out;     // STORE 2
    // mode 3, STORE 2: the codes [B * S][D] are followed by their scales [B * S][mx_scale_stride(D)]
    uint8_t *const normed_scales_out = normed_codes_out + (int64_t) B * input.slot_count * D;
    constexpr int BLOCKS = Smem::BLOCKS;
    constexpr int NWARPS_N = D / WARP_N;
    constexpr int THREADS = 32 * NWARPS_M * NWARPS_N;
    constexpr int LDX = Smem::LDX;
    constexpr int KCHUNK = Smem::KCHUNK;
    constexpr int LDW2 = Smem::LDW2;
    constexpr int NCHUNK = D / KCHUNK;
    constexpr int LDA = Smem::LDA;
    constexpr int LDA8 = Smem::LDA8;
    constexpr int TPR = D / 32;      // LayerNorm threads per row (32 columns each)
    constexpr int ROWS_PER_PASS = THREADS / TPR;
    constexpr int X_PIECES = BLOCK_B * (F_PAD / 8);  // 16-byte pieces of one slot's x tile
    constexpr int X_PIECES_PER_THREAD = (X_PIECES + THREADS - 1) / THREADS;
    static_assert(LDX % 8 == 0, "sX rows start on 16-byte boundaries (cp.async)");
    static_assert(!NATIVE || (D * KCHUNK / 16) % THREADS == 0, "a W2 chunk of codes is a whole number of copies per thread");
    const int S = input.slot_count;

    extern __shared__ __align__(16) unsigned char smem_raw[];
    uint16_t *sX = (uint16_t *) smem_raw;                                        // [BLOCK_B][LDX]
    uint16_t *sW1 = (uint16_t *) (smem_raw + Smem::X_BYTES);                     // [D][LDX]
    unsigned char *sW2_bytes = smem_raw + Smem::X_BYTES + Smem::W1_BYTES;        // [2][D][LDW2] bf16 or [2][D][32] codes
    uint16_t *sW2 = (uint16_t *) sW2_bytes;
    uint16_t *sAct = (uint16_t *) (sW2_bytes + Smem::W2_BYTES);                  // [BLOCK_B][LDA]
    uint8_t *sA8 = (uint8_t *) sAct;                                             // overlaid on sAct (modes 2, 3)
    uint8_t *sScaleA = (uint8_t *) sAct + Smem::ACT_BYTES;     // mode 3: [BLOCK_B][BLOCKS]
    uint8_t *sScaleW = sScaleA + BLOCK_B * BLOCKS;  // mode 3: [D][BLOCKS], W2's (the row of output o, block = chunk)
    float *sGamma = (float *) ((uint8_t *) sAct + Smem::ACT_BYTES + Smem::SCALE_BYTES);  // [D] each of gamma, beta, b1, b2
    float *sBeta = sGamma + D;
    float *sB1 = sBeta + D;
    float *sB2 = sB1 + D;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm = warp / NWARPS_N;
    const int wn = warp % NWARPS_N;
    const int b0 = blockIdx.x * BLOCK_B;

    // W1 ([D][F_PAD] bf16) resident in smem, zero-padded columns
    for (int i = tid; i < D * (F_PAD / 8); i += THREADS) {
        int n = i / (F_PAD / 8), q = i % (F_PAD / 8);
        *(uint4 *) &sW1[n * LDX + q * 8] = *(const uint4 *) &w1[n * F_PAD + q * 8];
    }
    // gamma and beta in the norm pass's order: lane c of a row reads the four values e of half `half` of its column
    // group j (columns 8 (c + TPR j) + 4 half + e) at ((j * 2 + half) * TPR + c) * 4 + e, so the TPR lanes of a row read
    // consecutive 16 bytes (in the plain order they were 32 bytes apart: two-way bank conflicts)
    for (int i = tid; i < D; i += THREADS) {
        const int group = i / 8, t = i % 8;
        const int permuted = ((group / TPR * 2 + t / 4) * TPR + group % TPR) * 4 + t % 4;
        sGamma[permuted] = gamma[i];
        if (!RMS) sBeta[permuted] = beta[i];
        sB1[i] = b1[i];
        sB2[i] = b2[i];
    }
    if constexpr (MX) {
        for (int i = tid; i < D * BLOCKS; i += THREADS) sScaleW[i] = w2_mx_scales[(i / BLOCKS) * mx_scale_stride(D) + i % BLOCKS];
    }
    // counts for the rows this lane owns in the mma C layout: (wm*WARP_M + i*16 + lane/4 + {0, 8})
    int my_counts[MT * 2];
    #pragma unroll
    for (int i = 0; i < MT; i++) {
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            int row = wm * WARP_M + i * 16 + (lane >> 2) + h * 8;
            int b = b0 + row;
            my_counts[i * 2 + h] = (b < B) ? input_valid_count(input, b) : 0;
        }
    }
    // w2 is chunk-major [NCHUNK][D][KCHUNK]: one chunk is a run of full cache lines for the L1 path (mode 2: the
    // e4m3 codes in the same layout, half the bytes)
    auto issue_w2_chunk = [&](int chunk, int stage) {
        if constexpr (NATIVE) {
            const uint8_t *src = w2_fp8 + chunk * (D * KCHUNK);
            unsigned char *dst = sW2_bytes + stage * D * Smem::W2_CODE_ROW;
            #pragma unroll
            for (int i = 0; i < (D * KCHUNK / 16) / THREADS; i++) {
                int e = tid + i * THREADS;
                int n = e >> 1, q = e & 1;
                cp_async16(smem_u32(dst + w2_code_offset(n, q)), src + n * KCHUNK + q * 16);
            }
        } else {
            const uint16_t *src = w2 + chunk * (D * KCHUNK);
            uint16_t *dst = sW2 + stage * D * LDW2;
            #pragma unroll
            for (int i = 0; i < (D * 4) / THREADS; i++) {
                int e = tid + i * THREADS;
                int n = e >> 2, q = e & 3;
                cp_async16(smem_u32(&dst[n * LDW2 + q * 8]), src + n * KCHUNK + q * 8);
            }
        }
        cp_async_commit();
    };
    if constexpr (Smem::W2_RESIDENT) {
        for (int piece = tid; piece < (D * D) / 16; piece += THREADS) {
            const int chunk = piece / (D * 2);
            const int e = piece - chunk * (D * 2);
            const int n = e >> 1, q = e & 1;
            cp_async16(smem_u32(sW2_bytes + chunk * D * Smem::W2_CODE_ROW + w2_code_offset(n, q)),
                       w2_fp8 + (int64_t) piece * 16);
        }
        cp_async_commit();
    } else {
        issue_w2_chunk(0, 0);
    }

    // The x tile of a slot is BLOCK_B rows of F_PAD bf16 values: in input.x_by_block one contiguous run, the tiles
    // of this block's slots one after the other (rows past the batch end are zero there). It is copied to sX in
    // 16-byte pieces by cp.async, as its own group; piece e is piece e % (F_PAD / 8) of block row e / (F_PAD / 8).
    // The copy is asynchronous on purpose: the tile of the next slot is requested as soon as GEMM1 is done with
    // the current one and has the whole LayerNorm phase to arrive from global memory. Loading it into registers
    // and storing it right after GEMM1 instead (as this kernel once did) made every slot wait for that load at
    // the barrier in front of LayerNorm: 9 % of the kernel's time on an RTX PRO 6000 (Nsight Compute, 2026-11-21).
    const uint16_t *x_block = input.x_by_block + (int64_t) blockIdx.x * S * (BLOCK_B * F_PAD);
    auto issue_x = [&](int slot) {
        #pragma unroll
        for (int p = 0; p < X_PIECES_PER_THREAD; p++) {
            int e = tid + p * THREADS;
            if (e >= X_PIECES) continue;
            int row = e / (F_PAD / 8), q = e % (F_PAD / 8);
            cp_async16(smem_u32(&sX[row * LDX + q * 8]), x_block + (int64_t) slot * (BLOCK_B * F_PAD) + e * 8);
        }
        cp_async_commit();
    };
    issue_x(0);

    float rmax[MT][8][4];
    uint32_t amax[MT][8];
    #pragma unroll
    for (int i = 0; i < MT; i++)
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            amax[i][j] = 0u;
            #pragma unroll
            for (int e = 0; e < 4; e++) rmax[i][j][e] = SPC_NEG_INF;
        }

    const uint32_t sAct_base = smem_u32(sAct);
    const uint32_t sA8_base = smem_u32(sA8);
    const uint32_t sX_base = smem_u32(sX);
    const uint32_t sW1_base = smem_u32(sW1);
    const uint32_t sW2_base = smem_u32(sW2);
    // mode 2: GEMM2's float32 sums are of codes; times 2^(normed's shift + W2's shift) they are mode 1's sums (mode 3:
    // the tensor core applied the block scales)
    const float gemm2_scale = NATIVE && !MX ? ldexpf(1.0f, SPC_FP8_NORMED_SHIFT + *w2_fp8_shift) : 1.0f;
    cp_async_wait<0>();  // the first x tile (and the first W2 chunk) landed
    __syncthreads();

    for (int slot = 0; slot < S; slot++) {
        // ---- GEMM1: pre_norm = bf16(x @ W1^T + b1) -> sAct (bf16)
        {
            float acc[MT][8][4];
            #pragma unroll
            for (int i = 0; i < MT; i++)
                #pragma unroll
                for (int j = 0; j < 8; j++)
                    #pragma unroll
                    for (int e = 0; e < 4; e++) acc[i][j][e] = 0.0f;
            #pragma unroll
            for (int kk = 0; kk < F_PAD / 16; kk++) {
                uint32_t afrag[MT][4];
                #pragma unroll
                for (int i = 0; i < MT; i++) {
                    int row = wm * WARP_M + i * 16 + (lane & 15);
                    int col = kk * 16 + (lane >> 4) * 8;
                    ldmatrix_x4(afrag[i], sX_base + (row * LDX + col) * 2);
                }
                #pragma unroll
                for (int jj = 0; jj < 4; jj++) {
                    uint32_t bfrag[4];
                    int m = lane >> 3, r = lane & 7;
                    int n = wn * WARP_N + jj * 16 + (m >> 1) * 8 + r;
                    int k = kk * 16 + (m & 1) * 8;
                    ldmatrix_x4(bfrag, sW1_base + (n * LDX + k) * 2);
                    #pragma unroll
                    for (int i = 0; i < MT; i++) {
                        mma_16816(acc[i][jj * 2], afrag[i], bfrag[0], bfrag[1]);
                        mma_16816(acc[i][jj * 2 + 1], afrag[i], bfrag[2], bfrag[3]);
                    }
                }
            }
            __syncthreads();  // every warp is done reading sAct (previous slot's GEMM2) and sX
            #pragma unroll
            for (int i = 0; i < MT; i++)
                #pragma unroll
                for (int j = 0; j < 8; j++) {
                    int col = wn * WARP_N + j * 8 + (lane & 3) * 2;
                    float2 bb = *(const float2 *) &sB1[col];
                    #pragma unroll
                    for (int h = 0; h < 2; h++) {
                        int row = wm * WARP_M + i * 16 + (lane >> 2) + h * 8;
                        *(uint32_t *) &sAct[row * LDA + col] =
                            pack_bf16x2(acc[i][j][h * 2] + bb.x, acc[i][j][h * 2 + 1] + bb.y);
                    }
                }
        }
        // every warp read this slot's x before the barrier above; the next slot's tile lands before the barrier
        // of the first W2 chunk below (cp_async_wait<0> there covers this group too)
        if (slot + 1 < S) issue_x(slot + 1);
        __syncthreads();
        // ---- LayerNorm or RMSNorm, then ReLU, in place (bf16), optional global store of normed_relu
        //   LayerNorm  relu((v - mean(v)) * rsqrt(mean((v - mean(v))^2) + eps) * gamma + beta)
        //   RMSNorm    relu(v * rsqrt(mean(v^2) + eps) * gamma)      (torch.nn.RMSNorm with eps = 1e-5)
        // computed in float32 and rounded once to bf16, as PyTorch's autocast does for both modules (FP8: rounded
        // once to e4m3 at the fixed scale, which is a bf16 value too)
        #pragma unroll
        for (int pass = 0; pass < BLOCK_B / ROWS_PER_PASS; pass++) {
            int row = pass * ROWS_PER_PASS + tid / TPR;
            int c = tid % TPR;
            float v[32];
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                uint4 raw = *(const uint4 *) &sAct[row * LDA + 8 * (c + TPR * j)];
                uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
                #pragma unroll
                for (int t = 0; t < 4; t++) {
                    v[j * 8 + t * 2] = bf16_bits_to_f32(w[t] & 0xFFFFu);
                    v[j * 8 + t * 2 + 1] = bf16_bits_to_f32(w[t] >> 16);
                }
            }
            if (!RMS) {
                float s = 0.0f;
                #pragma unroll
                for (int t = 0; t < 32; t++) s += v[t];
                #pragma unroll
                for (int off = TPR / 2; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
                float mean = s / (float) D;
                #pragma unroll
                for (int t = 0; t < 32; t++) v[t] -= mean;
            }
            float ss = 0.0f;
            #pragma unroll
            for (int t = 0; t < 32; t++) ss += v[t] * v[t];
            #pragma unroll
            for (int off = TPR / 2; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
            float rstd = rsqrtf(ss / (float) D + 1e-5f);
            // All TPR lanes of this row (same warp) finished reading sAct[row]; safe to overlay sA8 codes in place.
            if constexpr (NATIVE) __syncwarp();
            int b = b0 + row;
            if constexpr (MX) {
                // per-block scaling: the 32 columns of block q are the column groups 4 q .. 4 q + 3 (thread c holds
                // groups c + TPR j, 8 columns each); a block is quantized at the scale of its float32 values
                static_assert(TPR == 2 || TPR % 4 == 0, "a block's four groups lie in four lanes or in two lanes x 2");
                float normed_values[32];
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    #pragma unroll
                    for (int t = 0; t < 8; t++) {
                        const int param = ((j * 2 + t / 4) * TPR + c) * 4 + t % 4;  // sGamma's order, above
                        normed_values[j * 8 + t] = RMS ? fmaxf(v[j * 8 + t] * rstd * sGamma[param], 0.0f)
                                                       : fmaxf(v[j * 8 + t] * rstd * sGamma[param] + sBeta[param], 0.0f);
                    }
                }
                uint32_t block_amax[4];  // of the block group (c, j) belongs to
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    uint32_t largest = 0u;
                    #pragma unroll
                    for (int t = 0; t < 8; t++) largest = max(largest, __float_as_uint(normed_values[j * 8 + t]) & 0x7FFFFFFFu);
                    block_amax[j] = largest;
                }
                if constexpr (TPR % 4 == 0) {
                    // the four lanes c with the same c / 4 hold the four groups of one block, for every j
                    #pragma unroll
                    for (int j = 0; j < 4; j++) {
                        block_amax[j] = max(block_amax[j], __shfl_xor_sync(0xffffffffu, block_amax[j], 1));
                        block_amax[j] = max(block_amax[j], __shfl_xor_sync(0xffffffffu, block_amax[j], 2));
                    }
                } else {
                    // D = 64: block q is j = 2 q and 2 q + 1 of both lanes of the row
                    #pragma unroll
                    for (int q = 0; q < 2; q++) {
                        uint32_t largest = max(block_amax[2 * q], block_amax[2 * q + 1]);
                        largest = max(largest, __shfl_xor_sync(0xffffffffu, largest, 1));
                        block_amax[2 * q] = largest;
                        block_amax[2 * q + 1] = largest;
                    }
                }
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    const int col = 8 * (c + TPR * j), group = c + TPR * j, block = group / 4;
                    const Fp8TensorScale scale = fp8_block_scale_f32(block_amax[j], SPC_FP8_E4M3);
                    uint32_t codes[2], w[4];
                    #pragma unroll
                    for (int half = 0; half < 2; half++) {
                        const float *n = &normed_values[j * 8 + half * 4];
                        const uint32_t low = scale.not_finite ? 0x7F7Fu : e4m3x2_at_scale(n[0], n[1], scale.scale);
                        const uint32_t high = scale.not_finite ? 0x7F7Fu : e4m3x2_at_scale(n[2], n[3], scale.scale);
                        codes[half] = low | (high << 16);
                        if (STORE == 1) {
                            w[half * 2] = e4m3x2_values_bf16x2(low, n[0], n[1], scale.scale);
                            w[half * 2 + 1] = e4m3x2_values_bf16x2(high, n[2], n[3], scale.scale);
                        }
                    }
                    const uint2 code_word = make_uint2(codes[0], codes[1]);
                    *(uint2 *) &sA8[row * LDA8 + col] = code_word;
                    const bool first_of_block = group % 4 == 0;  // its lane writes the block's scale
                    if (first_of_block) sScaleA[row * BLOCKS + block] = (uint8_t) mx_scale_byte(scale);
                    const int64_t stored = ((int64_t) b * S + slot) * D + col;
                    if (STORE == 2 && b < B) {
                        *(uint2 *) &normed_codes_out[stored] = code_word;
                        if (first_of_block) {
                            normed_scales_out[((int64_t) b * S + slot) * mx_scale_stride(D) + block] = (uint8_t) mx_scale_byte(scale);
                        }
                    }
                    if (STORE == 1 && b < B) *(uint4 *) &normed_values_out[stored] = make_uint4(w[0], w[1], w[2], w[3]);
                }
            } else {
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                int col = 8 * (c + TPR * j);
                uint32_t w[4];
                uint32_t codes[2];  // mode 2: the eight e4m3 codes of these columns
                #pragma unroll
                for (int half = 0; half < 2; half++) {
                    const int param = ((j * 2 + half) * TPR + c) * 4;  // sGamma's order (above): columns col + half * 4 ..
                    float4 g4 = *(const float4 *) &sGamma[param];
                    float n0, n1, n2, n3;
                    if (RMS) {
                        n0 = fmaxf(v[j * 8 + half * 4] * rstd * g4.x, 0.0f);
                        n1 = fmaxf(v[j * 8 + half * 4 + 1] * rstd * g4.y, 0.0f);
                        n2 = fmaxf(v[j * 8 + half * 4 + 2] * rstd * g4.z, 0.0f);
                        n3 = fmaxf(v[j * 8 + half * 4 + 3] * rstd * g4.w, 0.0f);
                    } else {
                        float4 be4 = *(const float4 *) &sBeta[param];
                        n0 = fmaxf(v[j * 8 + half * 4] * rstd * g4.x + be4.x, 0.0f);
                        n1 = fmaxf(v[j * 8 + half * 4 + 1] * rstd * g4.y + be4.y, 0.0f);
                        n2 = fmaxf(v[j * 8 + half * 4 + 2] * rstd * g4.z + be4.z, 0.0f);
                        n3 = fmaxf(v[j * 8 + half * 4 + 3] * rstd * g4.w + be4.w, 0.0f);
                    }
                    if (NATIVE) {
                        const Fp8Scale scale = fp8_scale(SPC_FP8_NORMED_SHIFT);
                        const uint32_t low = e4m3x2_at_scale(n0, n1, scale), high = e4m3x2_at_scale(n2, n3, scale);
                        codes[half] = low | (high << 16);
                        if (STORE == 1) {
                            w[half * 2] = e4m3x2_values_bf16x2(low, n0, n1, scale);
                            w[half * 2 + 1] = e4m3x2_values_bf16x2(high, n2, n3, scale);
                        }
                    } else if (FP8) {
                        const Fp8Scale scale = fp8_scale(SPC_FP8_NORMED_SHIFT);
                        w[half * 2] = fp8_round_pack_bf16x2(n0, n1, scale, SPC_FP8_E4M3);
                        w[half * 2 + 1] = fp8_round_pack_bf16x2(n2, n3, scale, SPC_FP8_E4M3);
                    } else {
                        w[half * 2] = pack_bf16x2(n0, n1);
                        w[half * 2 + 1] = pack_bf16x2(n2, n3);
                    }
                }
                const int64_t stored = ((int64_t) b * S + slot) * D + col;  // the first of these columns in normed_out
                if (NATIVE) {
                    const uint2 code_word = make_uint2(codes[0], codes[1]);
                    *(uint2 *) &sA8[row * LDA8 + col] = code_word;
                    if (STORE == 2 && b < B) *(uint2 *) &normed_codes_out[stored] = code_word;
                    if (STORE == 1 && b < B) *(uint4 *) &normed_values_out[stored] = make_uint4(w[0], w[1], w[2], w[3]);
                } else {
                    uint4 packed = make_uint4(w[0], w[1], w[2], w[3]);
                    *(uint4 *) &sAct[row * LDA + col] = packed;
                    if (STORE == 1 && b < B) *(uint4 *) &normed_values_out[stored] = packed;
                }
            }
            }  // modes 0 to 2
        }
        // ---- GEMM2: encoded = normed @ W2^T, W2 streamed in K chunks; invalid slots accumulate onto -inf
        float acc[MT][8][4];
        #pragma unroll
        for (int i = 0; i < MT; i++)
            #pragma unroll
            for (int h = 0; h < 2; h++) {
                float start = (slot < my_counts[i * 2 + h]) ? 0.0f : SPC_NEG_INF;
                #pragma unroll
                for (int j = 0; j < 8; j++) {
                    acc[i][j][h * 2] = start;
                    acc[i][j][h * 2 + 1] = start;
                }
            }
        if constexpr (Smem::W2_RESIDENT) {
            // sA8 codes and (if slot + 1 < S) next slot's sX cp.async both land before this single barrier.
            if (slot + 1 < S) cp_async_wait<0>();
            __syncthreads();
            #pragma unroll
            for (int chunk = 0; chunk < NCHUNK; chunk++) {
                const uint32_t stage_base = sW2_base + chunk * D * Smem::W2_CODE_ROW;
                uint32_t afrag[MT][4];
                #pragma unroll
                for (int i = 0; i < MT; i++) {
                    int row = wm * WARP_M + i * 16 + (lane & 15);
                    int byte = chunk * KCHUNK + (lane >> 4) * 16;
                    ldmatrix_x4(afrag[i], sA8_base + row * LDA8 + byte);
                }
                #pragma unroll
                for (int jj = 0; jj < 4; jj++) {
                    uint32_t bfrag[4];
                    int m = lane >> 3, r = lane & 7;
                    int n = wn * WARP_N + jj * 16 + (m >> 1) * 8 + r;
                    ldmatrix_x4(bfrag, stage_base + w2_code_offset(n, m & 1));
                    #pragma unroll
                    for (int i = 0; i < MT; i++) {
                        if constexpr (MX) {
                            const uint32_t a_scale =
                                sScaleA[(wm * WARP_M + i * 16 + (lane >> 2) + 8 * (lane & 1)) * BLOCKS + chunk];
                            const int o = wn * WARP_N + jj * 16 + (lane >> 2);
                            mma_mx_16832<SPC_FP8_E4M3>(acc[i][jj * 2], afrag[i], bfrag[0], bfrag[1], a_scale,
                                                       sScaleW[o * BLOCKS + chunk]);
                            mma_mx_16832<SPC_FP8_E4M3>(acc[i][jj * 2 + 1], afrag[i], bfrag[2], bfrag[3], a_scale,
                                                       sScaleW[(o + 8) * BLOCKS + chunk]);
                        } else {
                            mma_fp8_16832<SPC_FP8_E4M3>(acc[i][jj * 2], afrag[i], bfrag[0], bfrag[1]);
                            mma_fp8_16832<SPC_FP8_E4M3>(acc[i][jj * 2 + 1], afrag[i], bfrag[2], bfrag[3]);
                        }
                    }
                }
            }
        } else {
        for (int chunk = 0; chunk < NCHUNK; chunk++) {
            cp_async_wait<0>();
            __syncthreads();  // this chunk landed for every thread; every warp is done with the other stage
            if (chunk + 1 < NCHUNK) issue_w2_chunk(chunk + 1, (chunk + 1) & 1);
            else if (slot + 1 < S) issue_w2_chunk(0, (chunk + 1) & 1);
            if constexpr (NATIVE) {
                // one k32 step: both operands hold their 32 inputs contiguously (normed's codes along its row, W2's
                // along each output's row), so the 16-bit ldmatrix (pairs of codes) gives the 8-bit fragments
                const uint32_t stage_base = sW2_base + (chunk & 1) * D * Smem::W2_CODE_ROW;
                uint32_t afrag[MT][4];
                #pragma unroll
                for (int i = 0; i < MT; i++) {
                    int row = wm * WARP_M + i * 16 + (lane & 15);
                    int byte = chunk * KCHUNK + (lane >> 4) * 16;
                    ldmatrix_x4(afrag[i], sA8_base + row * LDA8 + byte);
                }
                #pragma unroll
                for (int jj = 0; jj < 4; jj++) {
                    uint32_t bfrag[4];
                    int m = lane >> 3, r = lane & 7;
                    int n = wn * WARP_N + jj * 16 + (m >> 1) * 8 + r;
                    ldmatrix_x4(bfrag, stage_base + w2_code_offset(n, m & 1));
                    #pragma unroll
                    for (int i = 0; i < MT; i++) {
                        if constexpr (MX) {
                            // the scales of the rows and columns this lane supplies (fp8_common.cuh, mma_mx_16832):
                            // normed row lane / 4 + 8 (lane & 1), W2 rows (outputs) lane / 4 of both n8 tiles
                            const uint32_t a_scale = sScaleA[(wm * WARP_M + i * 16 + (lane >> 2) + 8 * (lane & 1)) * BLOCKS + chunk];
                            const int o = wn * WARP_N + jj * 16 + (lane >> 2);
                            mma_mx_16832<SPC_FP8_E4M3>(acc[i][jj * 2], afrag[i], bfrag[0], bfrag[1], a_scale,
                                                       sScaleW[o * BLOCKS + chunk]);
                            mma_mx_16832<SPC_FP8_E4M3>(acc[i][jj * 2 + 1], afrag[i], bfrag[2], bfrag[3], a_scale,
                                                       sScaleW[(o + 8) * BLOCKS + chunk]);
                        } else {
                            mma_fp8_16832<SPC_FP8_E4M3>(acc[i][jj * 2], afrag[i], bfrag[0], bfrag[1]);
                            mma_fp8_16832<SPC_FP8_E4M3>(acc[i][jj * 2 + 1], afrag[i], bfrag[2], bfrag[3]);
                        }
                    }
                }
                continue;
            }
            const uint32_t stage_base = sW2_base + (chunk & 1) * D * LDW2 * 2;
            #pragma unroll
            for (int kk = 0; kk < KCHUNK / 16; kk++) {
                uint32_t afrag[MT][4];
                #pragma unroll
                for (int i = 0; i < MT; i++) {
                    int row = wm * WARP_M + i * 16 + (lane & 15);
                    int col = chunk * KCHUNK + kk * 16 + (lane >> 4) * 8;
                    ldmatrix_x4(afrag[i], sAct_base + (row * LDA + col) * 2);
                }
                #pragma unroll
                for (int jj = 0; jj < 4; jj++) {
                    uint32_t bfrag[4];
                    int m = lane >> 3, r = lane & 7;
                    int n = wn * WARP_N + jj * 16 + (m >> 1) * 8 + r;
                    int k = kk * 16 + (m & 1) * 8;
                    ldmatrix_x4(bfrag, stage_base + (n * LDW2 + k) * 2);
                    #pragma unroll
                    for (int i = 0; i < MT; i++) {
                        mma_16816(acc[i][jj * 2], afrag[i], bfrag[0], bfrag[1]);
                        mma_16816(acc[i][jj * 2 + 1], afrag[i], bfrag[2], bfrag[3]);
                    }
                }
            }
        }
        }
        // ---- epilogue: bias, running max; rounding is monotone, so the no-store path rounds once at the end
        #pragma unroll
        for (int i = 0; i < MT; i++)
            #pragma unroll
            for (int j = 0; j < 8; j++) {
                int col = wn * WARP_N + j * 8 + (lane & 3) * 2;
                float2 bb = *(const float2 *) &sB2[col];
                uint32_t a4 = amax[i][j];
                #pragma unroll
                for (int h = 0; h < 2; h++) {
                    #pragma unroll
                    for (int e = 0; e < 2; e++) {
                        // mode 2: the code sums times 2^(shifts) are mode 1's sums exactly (a power of two)
                        float v = (NATIVE ? acc[i][j][h * 2 + e] * gemm2_scale : acc[i][j][h * 2 + e]) + (e ? bb.y : bb.x);
                        float &m = rmax[i][j][h * 2 + e];
                        if (STORE) {
                            v = bf16_round(v);
                            int sh = (h * 2 + e) * 8;
                            uint32_t updated = (a4 & ~(0xFFu << sh)) | ((uint32_t) slot << sh);
                            a4 = (v > m) ? updated : a4;
                        }
                        m = fmaxf(m, v);
                    }
                }
                amax[i][j] = a4;
            }
    }
    // ---- pooled = counts > 0 ? running max : 0, through a ReLU when relu_pooled is set (a negative maximum
    // becomes +0; the comparison leaves -0 and NaN as they are); arg-max slots; the ReLU mask; the largest stored
    // magnitude; the stored values' e4m3 codes at the predicted scale (pooled_codes). One row (i, h) and 32 columns
    // (four 8-column blocks) at a time: quad_transpose gives lane q all 8 columns of block q, which it stores in one
    // piece (16 bytes of pooled values, 8 of arg-max slots and of codes, the mask byte), whole sectors per quad.
    uint32_t largest = 0u;  // bf16 bits of the largest |pooled| this thread stores (pooled_amax_out)
    const bool mask_vec_ok = pooled_mask_out != nullptr &&
                             (((uintptr_t) pooled_mask_out | (uintptr_t) pooled_mask_row_bytes) & 3u) == 0;
    const Fp8Scale codes_scale = pooled_codes.codes != nullptr ? fp8_scale(pooled_codes.shift[1]) : Fp8Scale{};
    // ... and their NVFP4 codes at the predicted tensor shift (SpcPooledCodes::nvfp4_codes)
    const int nvfp4_shift = pooled_codes.nvfp4_codes != nullptr ? pooled_codes.nvfp4_shift[1] : 0;
    const Fp8Scale nvfp4_scale = nvfp4_tensor_scale(nvfp4_shift);
    #pragma unroll
    for (int i = 0; i < MT; i++)
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            const int row = wm * WARP_M + i * 16 + (lane >> 2) + h * 8;
            const int b = b0 + row;
            const bool any = my_counts[i * 2 + h] > 0;  // false for the rows past the batch end
            #pragma unroll
            for (int group = 0; group < WARP_N / 32; group++) {
                uint32_t pooled_pairs[4], argmax_pairs[4] = {0u, 0u, 0u, 0u};  // by block j: columns 2 q, 2 q + 1
                #pragma unroll
                for (int jj = 0; jj < 4; jj++) {
                    const int j = group * 4 + jj;
                    float p0 = any ? rmax[i][j][h * 2] : 0.0f;
                    float p1 = any ? rmax[i][j][h * 2 + 1] : 0.0f;
                    if (relu_pooled) {
                        p0 = p0 < 0.0f ? 0.0f : p0;
                        p1 = p1 < 0.0f ? 0.0f : p1;
                    }
                    pooled_pairs[jj] = pack_bf16x2(p0, p1);
                    if (STORE) {
                        const uint32_t a4 = amax[i][j];
                        argmax_pairs[jj] = ((a4 >> (h * 16)) & 0xFFu) | (((a4 >> (h * 16 + 8)) & 0xFFu) << 8);
                    }
                }
                uint32_t pooled_values[4], argmax_values[4];  // by column pair k of this lane's block
                quad_transpose(pooled_pairs, pooled_values);  // every lane, the rows past the batch end too
                if (STORE) quad_transpose(argmax_pairs, argmax_values);
                uint32_t mask_byte = 0u, mask_word = 0u;  // the rule of spc_relu_mask_bf16: above zero (NaN included)
                if (pooled_mask_out != nullptr) {
                    #pragma unroll
                    for (int k = 0; k < 4; k++) {
                        const uint32_t lo = pooled_values[k] & 0xFFFFu;
                        const uint32_t hi = pooled_values[k] >> 16;
                        mask_byte |= ((lo > 0u && lo < 0x8000u) || lo > 0xFF80u ? 1u : 0u) << (2 * k);
                        mask_byte |= ((hi > 0u && hi < 0x8000u) || hi > 0xFF80u ? 1u : 0u) << (2 * k + 1);
                    }
                    if (mask_vec_ok) {
                        mask_word = mask_byte;
                        mask_word |= __shfl_xor_sync(0xffffffffu, mask_word, 1) << 8;
                        mask_word |= __shfl_xor_sync(0xffffffffu, mask_word, 2) << 16;
                    }
                }
                if (b >= B) continue;
                const int col = wn * WARP_N + group * 32 + (lane & 3) * 8;  // this lane's 8 columns
                *(uint4 *) &pooled_out[(int64_t) b * pooled_row_stride + col] =
                    make_uint4(pooled_values[0], pooled_values[1], pooled_values[2], pooled_values[3]);
                uint32_t code_pairs[4];
                #pragma unroll
                for (int k = 0; k < 4; k++) {
                    largest = max(largest, max(pooled_values[k] & 0x7FFFu, (pooled_values[k] >> 16) & 0x7FFFu));
                    if (pooled_codes.codes != nullptr) {
                        const float lo = bf16_bits_to_f32(pooled_values[k] & 0xFFFFu);
                        const float hi = bf16_bits_to_f32(pooled_values[k] >> 16);
                        code_pairs[k] = e4m3x2_at_scale(lo, hi, codes_scale);
                    }
                }
                if (pooled_mask_out != nullptr) {
                    if (mask_vec_ok) {
                        if ((lane & 3) == 0) {
                            *(uint32_t *) &pooled_mask_out[(int64_t) b * pooled_mask_row_bytes +
                                                           (wn * WARP_N + group * 32) / 8] = mask_word;
                        }
                    } else {
                        pooled_mask_out[(int64_t) b * pooled_mask_row_bytes + col / 8] = (uint8_t) mask_byte;
                    }
                }
                if (pooled_codes.codes != nullptr) {
                    *(uint2 *) &pooled_codes.codes[(int64_t) b * pooled_codes.row_stride + col] =
                        make_uint2(code_pairs[0] | (code_pairs[1] << 16), code_pairs[2] | (code_pairs[3] << 16));
                }
                if (pooled_codes.nvfp4_codes != nullptr) {
                    // the quad's four lanes are here together (b is theirs)
                    nvfp4_store_block_half(pooled_values, lane, b, col, (int) pooled_codes.row_stride, nvfp4_scale,
                                           nvfp4_shift == SPC_NVFP4_SHIFT_NOT_FINITE, false, 0u, pooled_codes.nvfp4_codes,
                                           pooled_codes.nvfp4_scales);
                }
                if (STORE) {
                    *(uint2 *) &argmax_out[(int64_t) b * D + col] =
                        make_uint2(argmax_values[0] | (argmax_values[1] << 16), argmax_values[2] | (argmax_values[3] << 16));
                }
            }
        }
    // the rule of spc_fp8_cast_bf16's amax pass (magnitude bits, a NaN above everything); every lane gets here
    if (pooled_amax_out != nullptr) {
        largest = __reduce_max_sync(0xffffffffu, largest);
        if (lane == 0 && largest != 0u) atomicMax(pooled_amax_out, largest);
    }
}

template <int D, int F_PAD>
constexpr int THREADS = 32 * NWARPS_M * (D / WARP_N);

// Raises the kernel's dynamic shared memory limit once (the default limit is 48 KiB).
template <class Kernel>
cudaError_t allow_shared_memory(Kernel kernel, int smem_bytes, bool &done_flag) {
    if (done_flag) return cudaSuccess;
    cudaError_t error = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
    if (error == cudaSuccess) done_flag = true;
    return error;
}

template <int D, int F_PAD, int STORE, bool RMS, int FP8_MODE>
cudaError_t launch(cudaStream_t stream, const SpcSlotEncoderWeights &weights, const SpcSlotInput &input, int row_count,
                   uint16_t *pooled_out, int64_t pooled_row_stride, void *normed_out, uint8_t *argmax_out,
                   uint8_t *pooled_mask_out, int64_t pooled_mask_row_bytes, uint32_t *pooled_amax_out,
                   const SpcPooledCodes &pooled_codes) {
    static bool shared_memory_allowed = false;
    constexpr int smem_bytes = ForwardSmem<D, F_PAD, FP8_MODE>::BYTES;
    auto kernel = slot_encoder_forward_kernel<D, F_PAD, STORE, RMS, FP8_MODE>;
    cudaError_t error = allow_shared_memory(kernel, smem_bytes, shared_memory_allowed);
    if (error != cudaSuccess) return error;
    int grid = (row_count + BLOCK_B - 1) / BLOCK_B;
    kernel<<<grid, THREADS<D, F_PAD>, smem_bytes, stream>>>(
        input, weights.w1_padded, weights.b1, weights.gamma, weights.beta, weights.w2_chunked, weights.w2_fp8_chunked,
        weights.w2_fp8_shift, weights.w2_mx_scales, weights.b2, normed_out, pooled_out, pooled_row_stride, argmax_out,
        row_count,
        weights.relu_pooled, pooled_mask_out, pooled_mask_row_bytes, pooled_amax_out, pooled_codes);
    return cudaGetLastError();
}

// The twenty kernel variants of one shape: LayerNorm or RMSNorm; the second layer's input in bf16, emulated FP8,
// native FP8 or block-scaled FP8 (SpcSlotEncoderWeights::fp8_normed 0 to 3); no stored activations, their bf16 values,
// or (native and block-scaled only, SpcSlotEncoderWeights::normed_codes) their codes.
template <int D, int F_PAD>
cudaError_t launch_variant(cudaStream_t stream, const SpcSlotEncoderWeights &weights, const SpcSlotInput &input,
                           int row_count, uint16_t *pooled_out, int64_t pooled_row_stride, void *normed_out,
                           uint8_t *argmax_out, uint8_t *pooled_mask_out, int64_t pooled_mask_row_bytes,
                           uint32_t *pooled_amax_out, const SpcPooledCodes &pooled_codes) {
    const int store = normed_out == nullptr ? 0 : weights.normed_codes ? 2 : 1;
    const bool rms = weights.norm == SPC_ENCODER_NORM_RMS;
    const int mode = weights.fp8_normed;
    if (mode < 0 || mode > 3) return cudaErrorInvalidValue;
    if (mode == 2 && (weights.w2_fp8_chunked == nullptr || weights.w2_fp8_shift == nullptr)) return cudaErrorInvalidValue;
    if (mode == 3 && (weights.w2_fp8_chunked == nullptr || weights.w2_mx_scales == nullptr)) return cudaErrorInvalidValue;
    if (!normed_format_supported(&weights)) return cudaErrorInvalidValue;
#define SPC_LAUNCH_FORWARD(STORE, RMS, MODE)                                                                     \
    launch<D, F_PAD, STORE, RMS, MODE>(stream, weights, input, row_count, pooled_out, pooled_row_stride, normed_out, \
                                       argmax_out, pooled_mask_out, pooled_mask_row_bytes, pooled_amax_out,      \
                                       pooled_codes)
#define SPC_LAUNCH_FORWARD_MODE(MODE)                                                                              \
    if (store == 1) return rms ? SPC_LAUNCH_FORWARD(1, true, MODE) : SPC_LAUNCH_FORWARD(1, false, MODE);           \
    return rms ? SPC_LAUNCH_FORWARD(0, true, MODE) : SPC_LAUNCH_FORWARD(0, false, MODE)
    if (mode == 3) {
        if (store == 2) return rms ? SPC_LAUNCH_FORWARD(2, true, 3) : SPC_LAUNCH_FORWARD(2, false, 3);
        SPC_LAUNCH_FORWARD_MODE(3);
    }
    if (mode == 2) {
        if (store == 2) return rms ? SPC_LAUNCH_FORWARD(2, true, 2) : SPC_LAUNCH_FORWARD(2, false, 2);
        SPC_LAUNCH_FORWARD_MODE(2);
    }
    if (mode == 1) {
        SPC_LAUNCH_FORWARD_MODE(1);
    }
    SPC_LAUNCH_FORWARD_MODE(0);
#undef SPC_LAUNCH_FORWARD_MODE
#undef SPC_LAUNCH_FORWARD
}

}  // namespace fwd

// ================================================================================================================
// Backward
// ================================================================================================================
namespace bwd {

constexpr int TILE_ROWS = 64;
constexpr int WARP_M = 32;
constexpr int WARP_N = 64;
constexpr int NWARPS_M = 2;
constexpr int MAX_ROWS_PER_BLOCK = 1024;
constexpr int BLOCKS_PER_SM_TARGET = 4;

// Row-wise sums over the mma C layout: lane partial over its 16 columns -> 4-lane shuffle -> cross-warp smem.
// TRAILING_SYNC: false when consecutive reductions write to disjoint sRed slots (RMSNorm uses slots 0 and 1).
template <int NWARPS_N, bool TRAILING_SYNC = true>
__device__ __forceinline__ void row_reduce_finish(float part[2][2], float row_sum[2][2], float *sRed, int wm, int wn,
                                                  int lane) {
    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            float s = part[i][h];
            s += __shfl_xor_sync(0xffffffffu, s, 1);
            s += __shfl_xor_sync(0xffffffffu, s, 2);
            if ((lane & 3) == 0) {
                int row = wm * WARP_M + i * 16 + (lane >> 2) + h * 8;
                sRed[wn * TILE_ROWS + row] = s;
            }
        }
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            int row = wm * WARP_M + i * 16 + (lane >> 2) + h * 8;
            float s = 0.0f;
            #pragma unroll
            for (int w = 0; w < NWARPS_N; w++) s += sRed[w * TILE_ROWS + row];
            row_sum[i][h] = s;
        }
    if constexpr (TRAILING_SYNC) __syncthreads();
}

template <int NWARPS_N, bool TRAILING_SYNC = true>
__device__ __forceinline__ void row_reduce_c_layout(const float vals[2][8][4], float row_sum[2][2], float *sRed,
                                                    int wm, int wn, int lane) {
    float part[2][2];
    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            float s = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; j++) s += vals[i][j][h * 2] + vals[i][j][h * 2 + 1];
            part[i][h] = s;
        }
    row_reduce_finish<NWARPS_N, TRAILING_SYNC>(part, row_sum, sRed, wm, wn, lane);
}

template <int NWARPS_N, bool TRAILING_SYNC = true>
__device__ __forceinline__ void row_reduce_sq_c_layout(const float vals[2][8][4], float row_sum[2][2], float *sRed,
                                                       int wm, int wn, int lane) {
    float part[2][2];
    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            float s = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; j++) {
                const float a = vals[i][j][h * 2], b = vals[i][j][h * 2 + 1];
                s += a * a + b * b;
            }
            part[i][h] = s;
        }
    row_reduce_finish<NWARPS_N, TRAILING_SYNC>(part, row_sum, sRed, wm, wn, lane);
}

template <int NWARPS_N, bool TRAILING_SYNC = true>
__device__ __forceinline__ void row_reduce_prod_c_layout(const float lhs[2][8][4], const float rhs[2][8][4],
                                                         float row_sum[2][2], float *sRed, int wm, int wn, int lane) {
    float part[2][2];
    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            float s = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; j++) {
                s += lhs[i][j][h * 2] * rhs[i][j][h * 2] + lhs[i][j][h * 2 + 1] * rhs[i][j][h * 2 + 1];
            }
            part[i][h] = s;
        }
    row_reduce_finish<NWARPS_N, TRAILING_SYNC>(part, row_sum, sRed, wm, wn, lane);
}

constexpr int KCHUNK = 32;  // W2 rows (outputs of the forward) per streamed chunk
// bf16 per sW1 row: padded by 16 bytes with a native FP8 gradient, so that the 8 rows of one ldmatrix matrix lie in
// different banks (32-byte rows put rows r and r + 4 in the same banks: Nsight Compute, 2026-11-23); the bf16 kernel
// keeps F_PAD, its shared memory is at the limit at width 256.
template <int F_PAD, bool NATIVE>
constexpr int W1_ROW = NATIVE ? F_PAD + 8 : F_PAD;

// Bytes of one of the two W2 stages: bf16 rows of W2 [KCHUNK][D + 8], or (native FP8) codes of W2^T [D][KCHUNK]
// (w2_code_offset). For native FP8 with D <= 128, keep all D * D bytes of W2^T resident in shared memory.
template <int D, bool NATIVE>
constexpr int W2_STAGE_BYTES = NATIVE ? D * KCHUNK : KCHUNK * (D + 8) * 2;
template <int D, int F_PAD, bool NATIVE>
constexpr bool W2_RESIDENT = NATIVE && (D == 64 || (D == 128 && F_PAD == 32));
template <int D, int F_PAD, bool NATIVE>
constexpr int W2_TOTAL_BYTES = W2_RESIDENT<D, F_PAD, NATIVE> ? (D * D) : (2 * W2_STAGE_BYTES<D, NATIVE>);

// RMS: RMSNorm instead of LayerNorm (beta and grad_beta_partial are not touched).
// GRAD_FP8: -1, or (native FP8, gpu_api.h SpcSlotEncoderFp8Gradient) the format the pooled gradient is rounded to at
// load, at the scale of the largest magnitude *grad_amax of the tensor it is part of; the input-gradient product
// grad_encoded @ W2 then multiplies the gradient's codes (sA8, in the place of sA) by those of W2^T (w2t_fp8,
// chunk-major [D/32][D][32], at the scale 2^*w2_fp8_shift) on the FP8 tensor cores: one m16n8k32 where the bf16 path
// does two m16n8k16, which gives the same float32 sums, then both scales. Every other step is the bf16 path's.
// MX (per-block scaling, with GRAD_FP8): grad_pooled is already rounded by rows (spc_mx_round_bf16_rows); a block's
// scale is taken from its 32 values (four lanes, two shuffles), the codes and the scales of the tile go to sA8 and
// sAscale, and GEMM3 multiplies them by W2^T's block codes with w2t_mx_scales (sWscale), scales applied in the
// tensor core. grad_amax and w2_fp8_shift are not read.
template <int D, int F_PAD, bool RMS, int GRAD_FP8, bool MX>
__global__ void __launch_bounds__(32 * NWARPS_M * (D / WARP_N), 1)
slot_encoder_backward_kernel(SpcSlotInput input, const uint16_t *__restrict__ w1, const float *__restrict__ b1,
                             const float *__restrict__ gamma, const float *__restrict__ beta,
                             const uint16_t *__restrict__ w2, const uint8_t *__restrict__ w2t_fp8,
                             const int32_t *__restrict__ w2_fp8_shift, const uint8_t *__restrict__ w2t_mx_scales,
                             const uint32_t *__restrict__ grad_amax,
                             const uint8_t *__restrict__ argmax, const uint16_t *__restrict__ grad_pooled,
                             float *__restrict__ grad_w1_partial, float *__restrict__ grad_b2_partial,
                             float *__restrict__ grad_gamma_partial, float *__restrict__ grad_beta_partial,
                             float *__restrict__ grad_b1_partial, int B, int64_t stride_grad_row, int rows_per_block) {
    constexpr bool NATIVE = GRAD_FP8 >= 0;
    static_assert(!MX || NATIVE, "per-block scaling is a native FP8 gradient");
    constexpr int BLOCKS = D / 32;  // blocks of 32 outputs of W2 (one per chunk of GEMM3)
    constexpr int NWARPS_N = D / WARP_N;
    constexpr int THREADS = 32 * NWARPS_M * NWARPS_N;
    constexpr int LDX = F_PAD + 8;
    constexpr int LDW2 = D + 8;  // W2 chunk rows are K (= n of the forward), columns N (= k)
    constexpr int NCHUNK = D / KCHUNK;
    constexpr int LDA = D + 8;
    constexpr int LDA8 = D + 16;  // bytes per sA8 row (native)
    constexpr int PIECES_PER_ROW = D / 8;
    constexpr int ROWS_PER_PASS = THREADS / PIECES_PER_ROW;
    constexpr int X_PIECES = TILE_ROWS * (F_PAD / 8);  // 16-byte pieces of one x tile
    constexpr int X_PIECES_PER_THREAD = (X_PIECES + THREADS - 1) / THREADS;
    constexpr int POOL_PASSES = TILE_ROWS / ROWS_PER_PASS;
    constexpr int STAGE_BYTES = W2_STAGE_BYTES<D, NATIVE>;
    constexpr int LDW1 = W1_ROW<F_PAD, NATIVE>;
    static_assert(LDX % 8 == 0, "sX rows start on 16-byte boundaries (cp.async)");
    static_assert(TILE_ROWS * LDA8 <= TILE_ROWS * LDA * 2, "the gradient's codes fit where its bf16 values would be");
    static_assert(!NATIVE || (D * KCHUNK / 16) % THREADS == 0, "a W2 chunk of codes is a whole number of copies per thread");
    const int S = input.slot_count;
    const int64_t total_rows = (int64_t) B * S;

    extern __shared__ __align__(16) unsigned char smem_raw[];
    uint16_t *sX = (uint16_t *) smem_raw;            // [TILE_ROWS][LDX]
    uint16_t *sW1 = sX + TILE_ROWS * LDX;            // [D][LDW1]
    unsigned char *sW2_bytes = (unsigned char *) (sW1 + D * LDW1);  // [NCHUNK] resident or [2] stages
    uint16_t *sW2 = (uint16_t *) sW2_bytes;          // [2][KCHUNK][LDW2] (bf16 path)
    uint16_t *sA = (uint16_t *) (sW2_bytes + W2_TOTAL_BYTES<D, F_PAD, NATIVE>);  // [TILE_ROWS][LDA]
    uint8_t *sA8 = (uint8_t *) sA;                   // native: the gradient's codes [TILE_ROWS][LDA8] until GEMM3 is done
    float *sRed = (float *) (sA + TILE_ROWS * LDA);  // [2][NWARPS_N][TILE_ROWS]
    float *sCol = sRed + 2 * NWARPS_N * TILE_ROWS;   // [NWARPS_M * 8][D] column partial scratch
    float *sGamma = sCol + F_PAD * D;                // [D] each of gamma, beta, b1
    float *sBeta = sGamma + D;
    float *sB1 = sBeta + D;
    uint8_t *sAscale = (uint8_t *) (sB1 + D);         // MX: [TILE_ROWS][BLOCKS], the scales of the tile's codes
    uint8_t *sWscale = sAscale + TILE_ROWS * BLOCKS;  // MX: [D][BLOCKS], W2^T's (input n, block = chunk)

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm = warp / NWARPS_N;
    const int wn = warp % NWARPS_N;

    for (int i = tid; i < D * (F_PAD / 8); i += THREADS) {
        int n = i / (F_PAD / 8), q = i % (F_PAD / 8);
        *(uint4 *) &sW1[n * LDW1 + q * 8] = *(const uint4 *) &w1[n * F_PAD + q * 8];
    }
    for (int i = tid; i < D; i += THREADS) {
        sGamma[i] = gamma[i];
        if (!RMS) sBeta[i] = beta[i];
        sB1[i] = b1[i];
    }
    if constexpr (MX) {
        for (int i = tid; i < D * BLOCKS; i += THREADS) sWscale[i] = w2t_mx_scales[(i / BLOCKS) * mx_scale_stride(D) + i % BLOCKS];
    }
    float *sAccW1 = sCol;  // [D][F_PAD] W1 weight gradient of this block
    for (int i = tid; i < D * F_PAD; i += THREADS) sAccW1[i] = 0.0f;
    // W2 chunk c = rows [c*32, +32) of W2[n][k] (K = n for this GEMM), 16-byte pieces; native: the codes of W2^T for
    // those 32 K, which w2t_fp8 holds as one contiguous [D][32] block per chunk
    auto issue_w2_chunk = [&](int chunk, int stage) {
        if constexpr (NATIVE) {
            const uint8_t *src = w2t_fp8 + (int64_t) chunk * D * KCHUNK;
            unsigned char *dst = sW2_bytes + stage * STAGE_BYTES;
            #pragma unroll
            for (int i = 0; i < (D * KCHUNK / 16) / THREADS; i++) {
                int e = tid + i * THREADS;
                int n = e >> 1, q = e & 1;
                cp_async16(smem_u32(dst + w2_code_offset(n, q)), src + n * KCHUNK + q * 16);
            }
        } else {
            const uint16_t *src = w2 + (int64_t) chunk * KCHUNK * D;
            uint16_t *dst = sW2 + stage * KCHUNK * LDW2;
            #pragma unroll
            for (int i = 0; i < (KCHUNK * PIECES_PER_ROW) / THREADS; i++) {
                int e = tid + i * THREADS;
                int r = e / PIECES_PER_ROW, q = e % PIECES_PER_ROW;
                cp_async16(smem_u32(&dst[r * LDW2 + q * 8]), src + r * D + q * 8);
            }
        }
        cp_async_commit();
    };
    if constexpr (W2_RESIDENT<D, F_PAD, NATIVE>) {
        for (int piece = tid; piece < (D * D) / 16; piece += THREADS) {
            const int chunk = piece / (D * 2);
            const int e = piece - chunk * (D * 2);
            const int n = e >> 1, q = e & 1;
            cp_async16(smem_u32(sW2_bytes + chunk * STAGE_BYTES + w2_code_offset(n, q)),
                       w2t_fp8 + (int64_t) piece * 16);
        }
        cp_async_commit();
    } else {
        issue_w2_chunk(0, 0);
        issue_w2_chunk(1, 1);
    }

    float acc_gamma[2][8][2], acc_beta[2][8][2], acc_b1[2][8][2];
    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 8; j++)
            #pragma unroll
            for (int e = 0; e < 2; e++) {
                acc_gamma[i][j][e] = 0.0f;
                acc_beta[i][j][e] = 0.0f;
                acc_b1[i][j][e] = 0.0f;
            }
    float acc_b2[8];
    #pragma unroll
    for (int t = 0; t < 8; t++) acc_b2[t] = 0.0f;

    const uint32_t sA_base = smem_u32(sA);
    const uint32_t sX_base = smem_u32(sX);
    const uint32_t sW1_base = smem_u32(sW1);
    const uint32_t sW2_base = smem_u32(sW2);
    // native: the pooled gradient's rounding (the scale of spc_fp8_round_bf16_with_amax) and GEMM3's two scales
    Fp8TensorScale grad_scale{};
    float gemm3_scale = 1.0f;
    if constexpr (NATIVE && !MX) {
        grad_scale = fp8_tensor_scale(*grad_amax, GRAD_FP8);
        gemm3_scale = ldexpf(1.0f, grad_scale.shift + *w2_fp8_shift);
    }
    const int64_t block_row0 = (int64_t) blockIdx.x * rows_per_block;
    // (batch row, slot) of the tile's first row; the added half makes the float reciprocal division exact
    uint32_t tile_b = (uint32_t) (block_row0 / S);
    uint32_t tile_s = (uint32_t) (block_row0 - (int64_t) tile_b * S);
    const float inv_s = 1.0f / (float) S;
    const float half_inv_s = 0.5f * inv_s;
    if constexpr (W2_RESIDENT<D, F_PAD, NATIVE>) cp_async_wait<0>();
    __syncthreads();

    for (int tile = 0; tile < rows_per_block / TILE_ROWS; tile++) {
        const int64_t row0 = block_row0 + (int64_t) tile * TILE_ROWS;
        if (row0 >= total_rows) break;
        // ---- x tile -> sX (bf16): the prepared input holds the (row, slot) pairs in this kernel's row order, so
        // a tile is one contiguous run of it, copied in 16-byte pieces (zero past the last row). The copy is a
        // cp.async group of its own that lands while the pool backward below computes; cp_async_wait<0> in front
        // of the barrier after it covers this group and the two W2 chunks in flight.
        #pragma unroll
        for (int p = 0; p < X_PIECES_PER_THREAD; p++) {
            int e = tid + p * THREADS;
            if (e >= X_PIECES) continue;
            int r = e / (F_PAD / 8), q = e % (F_PAD / 8);
            int64_t row = row0 + r;
            if (row < total_rows) {
                cp_async16(smem_u32(&sX[r * LDX + q * 8]), slot_input_pair(input, (uint32_t) row, F_PAD) + q * 8);
            } else {
                *(uint4 *) &sX[r * LDX + q * 8] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        cp_async_commit();
        // ---- pool backward -> grad_encoded (sA). A thread serves one 16-byte piece of POOL_PASSES tile rows, one
        // row per pass. The global loads of a pass are issued one pass ahead of their use (0.3 % of the update on
        // an RTX PRO 6000; issuing the loads of all passes first was 12 % slower for the 256-wide encoders).
        int next_valid_count = 0;
        uint2 next_argmax = make_uint2(0u, 0u);
        uint4 next_grad = make_uint4(0u, 0u, 0u, 0u);
        auto load_pool_pass = [&](int pass) {
            int r = pass * ROWS_PER_PASS + tid / PIECES_PER_ROW;
            int p = tid % PIECES_PER_ROW;
            if (row0 + r < total_rows) {
                uint32_t lane_s = tile_s + (uint32_t) r;
                uint32_t wraps = (uint32_t) ((float) lane_s * inv_s + half_inv_s);
                int64_t b = tile_b + wraps;
                next_valid_count = input_valid_count(input, b);
                next_argmax = *(const uint2 *) &argmax[b * D + p * 8];
                next_grad = *(const uint4 *) &grad_pooled[b * stride_grad_row + p * 8];
            }
        };
        load_pool_pass(0);
        #pragma unroll
        for (int pass = 0; pass < POOL_PASSES; pass++) {
            int r = pass * ROWS_PER_PASS + tid / PIECES_PER_ROW;
            int p = tid % PIECES_PER_ROW;
            int64_t row = row0 + r;
            uint32_t packed[4] = {0u, 0u, 0u, 0u};
            const int valid_count = next_valid_count;
            const uint2 am = next_argmax;
            const uint4 gpl = next_grad;
            if (pass + 1 < POOL_PASSES) load_pool_pass(pass + 1);
            Fp8TensorScale block_scale{};  // MX: the scale of the block of 32 features this piece is in (of row b)
            if constexpr (MX) {
                // the values are on their blocks' grid already: the block's largest magnitude gives its scale back
                // exactly; the four pieces of a block are four neighbouring lanes (every lane takes part)
                uint32_t largest = 0u;
                const uint32_t words[4] = {gpl.x, gpl.y, gpl.z, gpl.w};
                #pragma unroll
                for (int t = 0; t < 4; t++) largest = max(largest, max(words[t] & 0x7FFFu, (words[t] >> 16) & 0x7FFFu));
                largest = max(largest, __shfl_xor_sync(0xffffffffu, largest, 1));
                largest = max(largest, __shfl_xor_sync(0xffffffffu, largest, 2));
                block_scale = fp8_tensor_scale(largest, GRAD_FP8);
                if (p % 4 == 0) sAscale[r * BLOCKS + p / 4] = (uint8_t) mx_scale_byte(block_scale);
            }
            if (row < total_rows) {
                uint32_t lane_s = tile_s + (uint32_t) r;
                uint32_t wraps = (uint32_t) ((float) lane_s * inv_s + half_inv_s);
                int64_t s = lane_s - wraps * (uint32_t) S;
                bool valid = s < valid_count;
                uint32_t aw[2] = {am.x, am.y};
                uint32_t gw[4] = {gpl.x, gpl.y, gpl.z, gpl.w};
                #pragma unroll
                for (int t = 0; t < 4; t++) {
                    float out[2];
                    #pragma unroll
                    for (int e = 0; e < 2; e++) {
                        int64_t winner = (aw[t >> 1] >> (8 * ((t & 1) * 2 + e))) & 0xFFu;
                        float gv = bf16_bits_to_f32((gw[t] >> (16 * e)) & 0xFFFFu);
                        out[e] = (valid && winner == s) ? gv : 0.0f;
                    }
                    if constexpr (MX) {
                        // the values are on the grid: their codes at the block's scale (NaN codes for a block that
                        // is not finite), and the bias sums the values as they are
                        float unused_lo, unused_hi;
                        packed[t] = block_scale.not_finite ? 0x7F7Fu
                                                           : fp8x2_codes_and_values<GRAD_FP8>(out[0], out[1], block_scale.scale,
                                                                                              unused_lo, unused_hi);
                    } else if constexpr (NATIVE) {
                        // the emulation's rounding of the pooled gradient, here at load: two codes, and the values
                        // they stand for go into the bias gradient (a tensor that is not finite: NaN codes, and the
                        // bias sums the values as the emulation, which leaves such a tensor unrounded, does)
                        packed[t] = grad_scale.not_finite
                                        ? 0x7F7Fu
                                        : fp8x2_codes_and_values<GRAD_FP8>(out[0], out[1], grad_scale.scale, out[0], out[1]);
                    } else {
                        packed[t] = pack_bf16x2(out[0], out[1]);
                    }
                    acc_b2[t * 2] += out[0];
                    acc_b2[t * 2 + 1] += out[1];
                }
            }
            if constexpr (NATIVE) {
                *(uint2 *) &sA8[r * LDA8 + p * 8] = make_uint2(packed[0] | (packed[1] << 16), packed[2] | (packed[3] << 16));
            } else {
                *(uint4 *) &sA[r * LDA + p * 8] = make_uint4(packed[0], packed[1], packed[2], packed[3]);
            }
        }
        cp_async_wait<0>();  // the x tile landed (and both W2 chunks in flight, which the chunk loop needs first)
        __syncthreads();
        // ---- GEMM1 recompute: pre_norm = bf16(x @ W1^T + b1), kept in registers (C layout)
        float pre[2][8][4];
        #pragma unroll
        for (int i = 0; i < 2; i++)
            #pragma unroll
            for (int j = 0; j < 8; j++)
                #pragma unroll
                for (int e = 0; e < 4; e++) pre[i][j][e] = 0.0f;
        #pragma unroll
        for (int kk = 0; kk < F_PAD / 16; kk++) {
            uint32_t afrag[2][4];
            #pragma unroll
            for (int i = 0; i < 2; i++) {
                int row = wm * WARP_M + i * 16 + (lane & 15);
                int col = kk * 16 + (lane >> 4) * 8;
                ldmatrix_x4(afrag[i], sX_base + (row * LDX + col) * 2);
            }
            #pragma unroll
            for (int jj = 0; jj < 4; jj++) {
                uint32_t bfrag[4];
                int m = lane >> 3, r = lane & 7;
                int n = wn * WARP_N + jj * 16 + (m >> 1) * 8 + r;
                int k = kk * 16 + (m & 1) * 8;
                ldmatrix_x4(bfrag, sW1_base + (n * LDW1 + k) * 2);
                #pragma unroll
                for (int i = 0; i < 2; i++) {
                    mma_16816(pre[i][jj * 2], afrag[i], bfrag[0], bfrag[1]);
                    mma_16816(pre[i][jj * 2 + 1], afrag[i], bfrag[2], bfrag[3]);
                }
            }
        }
        #pragma unroll
        for (int i = 0; i < 2; i++)
            #pragma unroll
            for (int j = 0; j < 8; j++) {
                int col = wn * WARP_N + j * 8 + (lane & 3) * 2;
                float2 bb = *(const float2 *) &sB1[col];
                #pragma unroll
                for (int h = 0; h < 2; h++) {
                    pre[i][j][h * 2] = bf16_round(pre[i][j][h * 2] + bb.x);
                    pre[i][j][h * 2 + 1] = bf16_round(pre[i][j][h * 2 + 1] + bb.y);
                }
            }
        // ---- GEMM3: grad_normed_relu = bf16(grad_encoded @ W2), W2 rows streamed as K chunks (ldmatrix.trans)
        float gnr[2][8][4];
        #pragma unroll
        for (int i = 0; i < 2; i++)
            #pragma unroll
            for (int j = 0; j < 8; j++)
                #pragma unroll
                for (int e = 0; e < 4; e++) gnr[i][j][e] = 0.0f;
        if constexpr (W2_RESIDENT<D, F_PAD, NATIVE>) {
            #pragma unroll
            for (int chunk = 0; chunk < NCHUNK; chunk++) {
                const uint32_t stage_base = sW2_base + chunk * STAGE_BYTES;
                uint32_t afrag[2][4];
                #pragma unroll
                for (int i = 0; i < 2; i++) {
                    int row = wm * WARP_M + i * 16 + (lane & 15);
                    int byte = chunk * KCHUNK + (lane >> 4) * 16;
                    ldmatrix_x4(afrag[i], sA_base + row * LDA8 + byte);
                }
                #pragma unroll
                for (int jj = 0; jj < 4; jj++) {
                    uint32_t bfrag[4];
                    int m = lane >> 3, r = lane & 7;
                    int n = wn * WARP_N + jj * 16 + (m >> 1) * 8 + r;
                    ldmatrix_x4(bfrag, stage_base + w2_code_offset(n, m & 1));
                    #pragma unroll
                    for (int i = 0; i < 2; i++) {
                        if constexpr (MX) {
                            const uint32_t a_scale =
                                sAscale[(wm * WARP_M + i * 16 + (lane >> 2) + 8 * (lane & 1)) * BLOCKS + chunk];
                            const int column = wn * WARP_N + jj * 16 + (lane >> 2);
                            mma_mx_16832<GRAD_FP8>(gnr[i][jj * 2], afrag[i], bfrag[0], bfrag[1], a_scale,
                                                   sWscale[column * BLOCKS + chunk]);
                            mma_mx_16832<GRAD_FP8>(gnr[i][jj * 2 + 1], afrag[i], bfrag[2], bfrag[3], a_scale,
                                                   sWscale[(column + 8) * BLOCKS + chunk]);
                        } else {
                            mma_fp8_16832<GRAD_FP8>(gnr[i][jj * 2], afrag[i], bfrag[0], bfrag[1]);
                            mma_fp8_16832<GRAD_FP8>(gnr[i][jj * 2 + 1], afrag[i], bfrag[2], bfrag[3]);
                        }
                    }
                }
            }
        } else {
        for (int chunk = 0; chunk < NCHUNK; chunk++) {
            cp_async_wait<1>();
            __syncthreads();
            if constexpr (NATIVE) {
                // one k32 step: the gradient's codes along its row (sA8), W2^T's along each output's row (the
                // stage), so the 16-bit ldmatrix (pairs of codes) gives the 8-bit fragments, as in the forward kernel
                const uint32_t stage_base = sW2_base + (chunk & 1) * STAGE_BYTES;
                uint32_t afrag[2][4];
                #pragma unroll
                for (int i = 0; i < 2; i++) {
                    int row = wm * WARP_M + i * 16 + (lane & 15);
                    int byte = chunk * KCHUNK + (lane >> 4) * 16;
                    ldmatrix_x4(afrag[i], sA_base + row * LDA8 + byte);
                }
                #pragma unroll
                for (int jj = 0; jj < 4; jj++) {
                    uint32_t bfrag[4];
                    int m = lane >> 3, r = lane & 7;
                    int n = wn * WARP_N + jj * 16 + (m >> 1) * 8 + r;
                    ldmatrix_x4(bfrag, stage_base + w2_code_offset(n, m & 1));
                    #pragma unroll
                    for (int i = 0; i < 2; i++) {
                        if constexpr (MX) {
                            // the rows and columns this lane supplies (fp8_common.cuh, mma_mx_16832)
                            const uint32_t a_scale = sAscale[(wm * WARP_M + i * 16 + (lane >> 2) + 8 * (lane & 1)) * BLOCKS + chunk];
                            const int column = wn * WARP_N + jj * 16 + (lane >> 2);
                            mma_mx_16832<GRAD_FP8>(gnr[i][jj * 2], afrag[i], bfrag[0], bfrag[1], a_scale,
                                                   sWscale[column * BLOCKS + chunk]);
                            mma_mx_16832<GRAD_FP8>(gnr[i][jj * 2 + 1], afrag[i], bfrag[2], bfrag[3], a_scale,
                                                   sWscale[(column + 8) * BLOCKS + chunk]);
                        } else {
                            mma_fp8_16832<GRAD_FP8>(gnr[i][jj * 2], afrag[i], bfrag[0], bfrag[1]);
                            mma_fp8_16832<GRAD_FP8>(gnr[i][jj * 2 + 1], afrag[i], bfrag[2], bfrag[3]);
                        }
                    }
                }
            } else {
                const uint32_t stage_base = sW2_base + (chunk & 1) * KCHUNK * LDW2 * 2;
                #pragma unroll
                for (int kk = 0; kk < KCHUNK / 16; kk++) {
                    uint32_t afrag[2][4];
                    #pragma unroll
                    for (int i = 0; i < 2; i++) {
                        int row = wm * WARP_M + i * 16 + (lane & 15);
                        int col = chunk * KCHUNK + kk * 16 + (lane >> 4) * 8;
                        ldmatrix_x4(afrag[i], sA_base + (row * LDA + col) * 2);
                    }
                    #pragma unroll
                    for (int jj = 0; jj < 4; jj++) {
                        // B[k][n] row-major tile: matrices (k 0-7 | n-tile j), (k 8-15 | j), (k 0-7 | j+1), (k 8-15 | j+1)
                        uint32_t bfrag[4];
                        int m = lane >> 3, r = lane & 7;
                        int k = kk * 16 + (m & 1) * 8 + r;
                        int n = wn * WARP_N + jj * 16 + (m >> 1) * 8;
                        ldmatrix_x4_trans(bfrag, stage_base + (k * LDW2 + n) * 2);
                        #pragma unroll
                        for (int i = 0; i < 2; i++) {
                            mma_16816(gnr[i][jj * 2], afrag[i], bfrag[0], bfrag[1]);
                            mma_16816(gnr[i][jj * 2 + 1], afrag[i], bfrag[2], bfrag[3]);
                        }
                    }
                }
            }
            __syncthreads();
            int next = chunk + 2;
            issue_w2_chunk(next < NCHUNK ? next : next - NCHUNK, chunk & 1);
        }
        }
        if constexpr (NATIVE) {
            // the code sums times 2^(the gradient's shift + W2's shift) are the bf16 path's sums exactly
            #pragma unroll
            for (int i = 0; i < 2; i++)
                #pragma unroll
                for (int j = 0; j < 8; j++)
                    #pragma unroll
                    for (int e = 0; e < 4; e++) gnr[i][j][e] *= gemm3_scale;
        }
        // ---- norm forward stats + ReLU/norm backward in the C layout. With n = normalized value, g = gamma,
        // gs = grad_normed * g and <.> the mean over the row:
        //   LayerNorm  n = (pre - <pre>) * rstd, rstd = rsqrt(<(pre - <pre>)^2> + eps)
        //              grad_pre = rstd * (gs - <gs> - n * <gs * n>)
        //   RMSNorm    n = pre * rstd, rstd = rsqrt(<pre^2> + eps)
        //              grad_pre = rstd * (gs - n * <gs * n>)
        // RMSNorm needs two row reductions instead of four, and each costs two block-wide barriers.
        float row_sum[2][2];
        float mean[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
        if (!RMS) {
            row_reduce_c_layout<NWARPS_N, true>(pre, row_sum, sRed, wm, wn, lane);
            #pragma unroll
            for (int i = 0; i < 2; i++)
                #pragma unroll
                for (int h = 0; h < 2; h++) mean[i][h] = row_sum[i][h] / (float) D;
            #pragma unroll
            for (int i = 0; i < 2; i++)
                #pragma unroll
                for (int j = 0; j < 8; j++)
                    #pragma unroll
                    for (int e = 0; e < 4; e++) pre[i][j][e] -= mean[i][e >> 1];
        }
        // Compute sum(pre^2) on the fly (eliminates 64-float sq array); RMSNorm uses slot 0 without trailing sync.
        row_reduce_sq_c_layout<NWARPS_N, !RMS>(pre, row_sum, sRed, wm, wn, lane);
        float rstd[2][2];
        #pragma unroll
        for (int i = 0; i < 2; i++)
            #pragma unroll
            for (int h = 0; h < 2; h++) rstd[i][h] = rsqrtf(row_sum[i][h] / (float) D + 1e-5f);
        // pre -> normalized; gnr -> grad_scaled (= grad_normed * gamma)
        #pragma unroll
        for (int i = 0; i < 2; i++)
            #pragma unroll
            for (int j = 0; j < 8; j++) {
                int col = wn * WARP_N + j * 8 + (lane & 3) * 2;
                float2 g2 = *(const float2 *) &sGamma[col];
                float2 be2 = make_float2(0.0f, 0.0f);
                if (!RMS) be2 = *(const float2 *) &sBeta[col];
                float g[2] = {g2.x, g2.y};
                float be[2] = {be2.x, be2.y};
                #pragma unroll
                for (int e = 0; e < 4; e++) {
                    float normalized = pre[i][j][e] * rstd[i][e >> 1];
                    float normed = RMS ? normalized * g[e & 1] : normalized * g[e & 1] + be[e & 1];
                    float grad_normed = normed > 0.0f ? bf16_round(gnr[i][j][e]) : 0.0f;
                    acc_gamma[i][j][e & 1] += grad_normed * normalized;
                    if (!RMS) acc_beta[i][j][e & 1] += grad_normed;
                    float grad_scaled = grad_normed * g[e & 1];
                    pre[i][j][e] = normalized;
                    gnr[i][j][e] = grad_scaled;
                }
            }
        float mean_grad[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}}, mean_grad_normalized[2][2];
        if (!RMS) {
            row_reduce_c_layout<NWARPS_N, true>(gnr, row_sum, sRed, wm, wn, lane);
            #pragma unroll
            for (int i = 0; i < 2; i++)
                #pragma unroll
                for (int h = 0; h < 2; h++) mean_grad[i][h] = row_sum[i][h] / (float) D;
        }
        // Compute sum(grad_scaled * normalized) on the fly; RMSNorm uses slot 1 without trailing sync.
        row_reduce_prod_c_layout<NWARPS_N, !RMS>(gnr, pre, row_sum, sRed + (RMS ? NWARPS_N * TILE_ROWS : 0), wm, wn, lane);
        #pragma unroll
        for (int i = 0; i < 2; i++)
            #pragma unroll
            for (int h = 0; h < 2; h++) mean_grad_normalized[i][h] = row_sum[i][h] / (float) D;
        // grad_pre_norm = bf16(rstd * (grad_scaled - mean_grad - normalized * mean_grad_normalized)) -> sA
        #pragma unroll
        for (int i = 0; i < 2; i++)
            #pragma unroll
            for (int j = 0; j < 8; j++) {
                int col = wn * WARP_N + j * 8 + (lane & 3) * 2;
                #pragma unroll
                for (int h = 0; h < 2; h++) {
                    float v[2];
                    #pragma unroll
                    for (int e = 0; e < 2; e++) {
                        int idx = h * 2 + e;
                        v[e] = RMS ? bf16_round(rstd[i][h] * (gnr[i][j][idx] - pre[i][j][idx] * mean_grad_normalized[i][h]))
                                   : bf16_round(rstd[i][h] * (gnr[i][j][idx] - mean_grad[i][h] -
                                                              pre[i][j][idx] * mean_grad_normalized[i][h]));
                        acc_b1[i][j][e] += v[e];
                    }
                    int row = wm * WARP_M + i * 16 + (lane >> 2) + h * 8;
                    *(uint32_t *) &sA[row * LDA + col] = pack_bf16x2(v[0], v[1]);
                }
            }
        __syncthreads();
        // ---- grad_w1 += grad_pre_norm^T @ x over this tile: A = sA read transposed, B = sX, K = the 64 lanes
        {
            float acc_w1[2][F_PAD / 8][4];
            #pragma unroll
            for (int i = 0; i < 2; i++)
                #pragma unroll
                for (int jn = 0; jn < F_PAD / 8; jn++)
                    #pragma unroll
                    for (int e = 0; e < 4; e++) acc_w1[i][jn][e] = 0.0f;
            const int m = lane >> 3, r = lane & 7;
            #pragma unroll
            for (int ks = 0; ks < TILE_ROWS / 16; ks++) {
                uint32_t bfrag[F_PAD / 16][4];
                #pragma unroll
                for (int jj = 0; jj < F_PAD / 16; jj++) {
                    int k = ks * 16 + (m & 1) * 8 + r;
                    int n = jj * 16 + (m >> 1) * 8;
                    ldmatrix_x4_trans(bfrag[jj], sX_base + (k * LDX + n) * 2);
                }
                #pragma unroll
                for (int i = 0; i < 2; i++) {
                    uint32_t afrag[4];
                    int k = ks * 16 + (m >> 1) * 8 + r;
                    int d = warp * 32 + i * 16 + (m & 1) * 8;
                    ldmatrix_x4_trans(afrag, sA_base + (k * LDA + d) * 2);
                    #pragma unroll
                    for (int jj = 0; jj < F_PAD / 16; jj++) {
                        mma_16816(acc_w1[i][jj * 2], afrag, bfrag[jj][0], bfrag[jj][1]);
                        mma_16816(acc_w1[i][jj * 2 + 1], afrag, bfrag[jj][2], bfrag[jj][3]);
                    }
                }
            }
            #pragma unroll
            for (int i = 0; i < 2; i++)
                #pragma unroll
                for (int jn = 0; jn < F_PAD / 8; jn++)
                    #pragma unroll
                    for (int h = 0; h < 2; h++) {
                        int d = warp * 32 + i * 16 + (lane >> 2) + h * 8;
                        int f = jn * 8 + (lane & 3) * 2;
                        sAccW1[d * F_PAD + f] += acc_w1[i][jn][h * 2];
                        sAccW1[d * F_PAD + f + 1] += acc_w1[i][jn][h * 2 + 1];
                    }
        }
        __syncthreads();
        tile_s += TILE_ROWS;
        uint32_t tile_wraps = (uint32_t) ((float) tile_s * inv_s + half_inv_s);
        tile_b += tile_wraps;
        tile_s -= tile_wraps * (uint32_t) S;
    }
    for (int i = tid; i < D * F_PAD; i += THREADS) grad_w1_partial[(int64_t) blockIdx.x * D * F_PAD + i] = sAccW1[i];
    __syncthreads();
    // ---- partial sums: columns owned per lane (C layout) -> reduce over the 8 lanes sharing lane&3 and over wm
    auto store_c_layout_partial = [&](float (*acc)[8][2], float *dst) {
        #pragma unroll
        for (int i = 0; i < 2; i++)
            #pragma unroll
            for (int j = 0; j < 8; j++)
                #pragma unroll
                for (int e = 0; e < 2; e++) {
                    float s = acc[i][j][e];
                    s += __shfl_xor_sync(0xffffffffu, s, 4);
                    s += __shfl_xor_sync(0xffffffffu, s, 8);
                    s += __shfl_xor_sync(0xffffffffu, s, 16);
                    if ((lane >> 2) == 0) {
                        int col = wn * WARP_N + j * 8 + (lane & 3) * 2 + e;
                        sCol[(wm * 2 + i) * D + col] = s;
                    }
                }
        __syncthreads();
        for (int col = tid; col < D; col += THREADS) {
            float s = 0.0f;
            #pragma unroll
            for (int g = 0; g < NWARPS_M * 2; g++) s += sCol[g * D + col];
            dst[(int64_t) blockIdx.x * D + col] = s;
        }
        __syncthreads();
    };
    store_c_layout_partial(acc_gamma, grad_gamma_partial);
    if (!RMS) store_c_layout_partial(acc_beta, grad_beta_partial);
    store_c_layout_partial(acc_b1, grad_b1_partial);
    // grad_b2: thread owns cols [8*(tid % PIECES_PER_ROW), +8); reduce over the ROWS_PER_PASS row groups
    #pragma unroll
    for (int t = 0; t < 8; t++) {
        sCol[(tid / PIECES_PER_ROW) * D + (tid % PIECES_PER_ROW) * 8 + t] = acc_b2[t];
    }
    __syncthreads();
    for (int col = tid; col < D; col += THREADS) {
        float s = 0.0f;
        #pragma unroll
        for (int g = 0; g < ROWS_PER_PASS; g++) s += sCol[g * D + col];
        grad_b2_partial[(int64_t) blockIdx.x * D + col] = s;
    }
}

template <int D, int F_PAD>
constexpr int THREADS = 32 * NWARPS_M * (D / WARP_N);
template <int D, int F_PAD>
constexpr int ROWS_PER_PASS = THREADS<D, F_PAD> / (D / 8);
template <int D, int F_PAD>
constexpr int COLUMN_SCRATCH_ROWS = (F_PAD > ROWS_PER_PASS<D, F_PAD> ? F_PAD : ROWS_PER_PASS<D, F_PAD>) > 4
                                        ? (F_PAD > ROWS_PER_PASS<D, F_PAD> ? F_PAD : ROWS_PER_PASS<D, F_PAD>)
                                        : 4;
template <int D, int F_PAD, bool NATIVE, bool MX>
constexpr int SMEM_BYTES = (TILE_ROWS * (F_PAD + 8) + D * W1_ROW<F_PAD, NATIVE> + TILE_ROWS * (D + 8)) * 2 +
                           W2_TOTAL_BYTES<D, F_PAD, NATIVE> +
                           (2 * (D / WARP_N) * TILE_ROWS + COLUMN_SCRATCH_ROWS<D, F_PAD> * D + 3 * D) * 4 +
                           (MX ? (TILE_ROWS + D) * (D / 32) : 0);
static_assert(SMEM_BYTES<256, 16, false, false> <= 101376 && SMEM_BYTES<256, 16, true, true> <= 101376 &&
                  SMEM_BYTES<128, 32, false, false> <= 101376 && SMEM_BYTES<128, 32, true, true> <= 101376,
              "within the 99 KiB of shared memory a block may have on sm_120");

// Lanes (batch row, slot pairs) per block: enough blocks for BLOCKS_PER_SM_TARGET waves, capped so the W1 partials
// stay small.
int rows_per_block(int64_t rows, int sm_count) {
    int64_t per_block = rows / ((int64_t) BLOCKS_PER_SM_TARGET * sm_count) / TILE_ROWS * TILE_ROWS;
    if (per_block > MAX_ROWS_PER_BLOCK) per_block = MAX_ROWS_PER_BLOCK;
    if (per_block < TILE_ROWS) per_block = TILE_ROWS;
    return (int) per_block;
}

}  // namespace bwd

// ================================================================================================================
// Second-layer weight gradient
// ================================================================================================================
namespace w2grad {

constexpr int FEATURES_PER_BLOCK = 64;
constexpr int ROW_BLOCKS_PER_SM = 2;
constexpr int MIN_ROWS_PER_BLOCK = 16;
// A thread's share of a block's 64 features x D inputs: 8 x 8 with bf16 values (one 16-byte gather per feature and
// batch row), 2 x 32 with codes (STORED 1, 2: two 16-byte gathers at one address per feature and batch row). With
// codes the loop is bound by instruction issue, and per batch row a thread computes the gathers' addresses and the
// gradient's codes for its features: 4 x 16 needed twice that (PLAN.md, 2026-11-24 02:00 and 04:00).
template <int STORED>
constexpr int FEATURES_PER_THREAD = STORED == 0 ? 8 : 2;
template <int STORED>
constexpr int INPUTS_PER_THREAD = STORED == 0 ? 8 : 32;


// d = a * b + c with f16 a and b and float32 c and d, one rounding (PTX fma.rn.f32.f16: one FHFMA on sm_120a)
__device__ __forceinline__ float fma_f16_f16_f32(uint16_t a, uint16_t b, float c) {
    float d;
    asm("fma.rn.f32.f16 %0, %1, %2, %3;" : "=f"(d) : "h"(a), "h"(b), "f"(c));
    return d;
}
// two e4m3 codes (low 16 bits, the first in the low byte) -> two f16 (exact: every e4m3 value is an f16 value)
__device__ __forceinline__ uint32_t e4m3x2_to_f16x2(uint32_t codes) {
    uint32_t halves;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(halves) : "h"((uint16_t) (codes & 0xFFFFu)));
    return halves;
}

// grad_w2[n][k] = sum_b grad_pooled[b][n] * normed[b, argmax[b][n]][k]; a thread owns FEATURES_PER_THREAD features n x
// INPUTS_PER_THREAD inputs k.
// CODES: normed holds e4m3 codes, each standing for its value times 2^SPC_FP8_NORMED_SHIFT. That power of two moves
// onto the gradient, exactly (a bf16 value times 2^-3 is a float32 value, subnormals included, and no float flushes
// to zero here), so every fused product and every sum is the one the bf16 values give, bit for bit.
// GRAD_FP8 (native FP8, as in the main kernel): the pooled gradient is rounded at load to that format at the scale
// of *grad_amax, as spc_fp8_round_bf16_with_amax rounds it.
// STORED: normed holds bf16 values (0), codes at the fixed scale (1, SpcSlotEncoderWeights::normed_codes 1) or codes
// followed by their block scales (2, per-block scaling: the scale of row (b, slot) and inputs k0 .. k0 + 15, which lie in
// one block, moves onto the gradient like the fixed one; exact unless the product is a subnormal float32).
// Codes at the fixed scale with a finite FP8 gradient (STORED 1, GRAD_FP8, the native path): both factors of every
// product are FP8 codes, which f16 holds exactly, so the products run as f16 x f16 + float32 (FHFMA: 1 instruction per
// product, the codes unpacked two at a time) and both scales (the gradient's 2^shift, the activations'
// 2^SPC_FP8_NORMED_SHIFT) multiply the float32 sums once at the end. Powers of two: the sums are the other paths' sums
// times that factor, exactly, while no sum or product is a subnormal float32 in either form (gradients above about
// 2^-90). The kernel was bound by instruction issue (Nsight Compute, 2026-11-24, job 7524: issue slots 81 %).
// Blocks per SM the kernel is built for: two for bf16 values; with codes as many as hold 512 threads, so a grid of
// ROW_BLOCKS_PER_SM row blocks per SM for each of the D / 64 feature ranges is one wave whatever D is (D = 128 at two
// blocks per SM took 147 registers, fitted 3 blocks of 4 warps per SM and ran 1.33 waves).
template <int D, int STORED>
constexpr int W2_MIN_BLOCKS = STORED == 0 ? 2 : 512 / D;

template <int D, int STORED, int GRAD_FP8>
__global__ void __launch_bounds__(D, W2_MIN_BLOCKS<D, STORED>)
slot_encoder_w2_kernel(SpcSlotInput input, const void *__restrict__ normed, const uint8_t *__restrict__ argmax,
                       const uint16_t *__restrict__ grad_pooled, const uint32_t *__restrict__ grad_amax,
                       float *__restrict__ grad_w2_partial, int B, int64_t stride_grad_row, int rows_per_block) {
    constexpr bool CODES = STORED != 0;
    constexpr int FPT = FEATURES_PER_THREAD<STORED>, IPT = INPUTS_PER_THREAD<STORED>;
    constexpr int INPUT_GROUPS = D / IPT;
    constexpr int FEATURE_RANGES = D / FEATURES_PER_BLOCK;
    constexpr int64_t VALUE_BYTES = CODES ? 1 : 2;
    static_assert(INPUT_GROUPS * (FEATURES_PER_BLOCK / FPT) == D, "D threads cover a block's features and inputs");
    constexpr int GATHERS = IPT * (int) VALUE_BYTES / 16;  // 16-byte loads per feature and batch row
    static_assert(GATHERS * 16 == IPT * VALUE_BYTES && (GATHERS == 1 || GATHERS == 2), "16 or 32 bytes per gather");
    static_assert(STORED != 2 || IPT <= 32, "a thread's inputs lie in one block of 32 (one scale)");
    const int S = input.slot_count;
    const int tid = threadIdx.x;
    const int row_block = blockIdx.x / FEATURE_RANGES;
    const int n0 = (blockIdx.x % FEATURE_RANGES) * FEATURES_PER_BLOCK + (tid / INPUT_GROUPS) * FPT;
    const int k0 = (tid % INPUT_GROUPS) * IPT;
    const int b_start = row_block * rows_per_block;
    const int b_end = min(B, b_start + rows_per_block);
    const float grad_scale = STORED == 1 ? fp8_scale(SPC_FP8_NORMED_SHIFT).from_format : 1.0f;
    // STORED 2: the scales behind the codes, by rows of (b, slot), the block of this thread's inputs
    const uint8_t *block_scales = STORED == 2 ? (const uint8_t *) normed + (int64_t) B * S * D + k0 / 32 : nullptr;
    const int scale_stride = mx_scale_stride(D);
    Fp8TensorScale grad_rounding{};
    if constexpr (GRAD_FP8 >= 0) grad_rounding = fp8_tensor_scale(*grad_amax, GRAD_FP8);
    // the f16 products (above): codes at the fixed scale, a finite FP8 gradient
    const bool f16_products = STORED == 1 && GRAD_FP8 >= 0 && !grad_rounding.not_finite;

    float acc[FPT][IPT];
    #pragma unroll
    for (int i = 0; i < FPT; i++)
        #pragma unroll
        for (int j = 0; j < IPT; j++) acc[i][j] = 0.0f;

    // Loads run ahead of their use. The arg-max slots, the gradient and the valid count of a batch row are loaded
    // LOOKAHEAD rows ahead; with stored codes the inputs gathered from the winning slots one row ahead too (their slots
    // are known by then): the kernel waited on those gathered loads most of its time (Nsight Compute, 2026-11-23:
    // long-scoreboard stalls 47 % + 22 %). bf16 values keep the gathers in the same row: their double set would not
    // fit the 128 registers of two blocks per SM. Most gathers hit L1 (the features a slot wins gather the same row):
    // staging them through a cp.async ring in shared memory, 3 rows ahead, took L1's room and was 15 % slower (job
    // 7556, 2026-11-24).
#ifndef SPC_W2_GATHER_AHEAD
#define SPC_W2_GATHER_AHEAD 1
#endif
    constexpr int LOOKAHEAD = CODES && SPC_W2_GATHER_AHEAD ? 2 : 1;
    constexpr bool GATHER_AHEAD = LOOKAHEAD == 2;
    struct RowLoads {
        uint32_t winners[(FPT + 3) / 4];  // the arg-max slots of this thread's features, four per word
        uint32_t grads[FPT / 2];          // their gradient values, bf16 pairs
        int valid;                        // the row's valid-slot count
    };
    const auto load_row = [&](int b) {
        RowLoads row;
        const uint8_t *winners = &argmax[(int64_t) b * D + n0];
        const uint16_t *grads = &grad_pooled[(int64_t) b * stride_grad_row + n0];
        if constexpr (FPT == 8) {
            const uint2 w = *(const uint2 *) winners;
            const uint4 g = *(const uint4 *) grads;
            row.winners[0] = w.x;
            row.winners[1] = w.y;
            row.grads[0] = g.x;
            row.grads[1] = g.y;
            row.grads[2] = g.z;
            row.grads[3] = g.w;
        } else {
            static_assert(FPT == 2, "8 or 2 features per thread");
            row.winners[0] = *(const uint16_t *) winners;
            row.grads[0] = *(const uint32_t *) grads;
        }
        row.valid = input_valid_count(input, b);
        return row;
    };
    // the winning slot of feature i (byte i of the winners, one byte permutation)
    const auto slot_of = [&](const RowLoads &row, int i) {
        return (int) __byte_perm(row.winners[i >> 2], 0u, 0x4440u | (uint32_t) (i & 3));
    };
    using Gathered = uint4[GATHERS];
    // the stored inputs k0 .. k0 + IPT - 1 of the winning slot of each feature in row b: from the row's base, the slot's
    // offset in 32 bits (S * D values per row, the slot's D)
    const auto gather = [&](int b, const RowLoads &row, Gathered (&acts)[FPT]) {
        const unsigned char *row_base = (const unsigned char *) normed + ((int64_t) b * S * D + k0) * VALUE_BYTES;
        #pragma unroll
        for (int i = 0; i < FPT; i++) {
            const uint4 *from = (const uint4 *) (row_base + (uint32_t) slot_of(row, i) * (uint32_t) (D * VALUE_BYTES));
            #pragma unroll
            for (int v = 0; v < GATHERS; v++) acts[i][v] = from[v];
        }
    };
    // the row's products, added in the same order whichever loop below feeds them
    const auto accumulate_row = [&](int b, const RowLoads &row, const Gathered (&acts)[FPT]) {
        const int valid_count = row.valid;
        if (STORED == 1 && GRAD_FP8 >= 0 && f16_products) {
            // the gradient's codes as f16 pairs (feature 2 q in the low half of pair q), zero where the winning slot is
            // not valid (the code of +0)
            uint32_t grad_pairs[FPT / 2];
            #pragma unroll
            for (int q = 0; q < FPT / 2; q++) {
                const float lo = __uint_as_float(row.grads[q] << 16), hi = __uint_as_float(row.grads[q] & 0xFFFF0000u);
                uint32_t codes = GRAD_FP8 == SPC_FP8_E4M3
                                     ? f32x2_to_e4m3x2(lo * grad_rounding.scale.into_format, hi * grad_rounding.scale.into_format)
                                     : f32x2_to_e5m2x2(lo * grad_rounding.scale.into_format, hi * grad_rounding.scale.into_format);
                codes &= (slot_of(row, 2 * q) < valid_count ? 0x00FFu : 0u) | (slot_of(row, 2 * q + 1) < valid_count ? 0xFF00u : 0u);
                // an e5m2 code is the high byte of its f16; e4m3 codes convert exactly
                grad_pairs[q] = GRAD_FP8 == SPC_FP8_E4M3 ? e4m3x2_to_f16x2(codes) : __byte_perm(codes, 0u, 0x1404);
            }
            #pragma unroll
            for (int i = 0; i < FPT; i++) {
                const uint16_t grad = (uint16_t) (grad_pairs[i >> 1] >> (16 * (i & 1)));
                #pragma unroll
                for (int v = 0; v < GATHERS; v++) {
                    const uint32_t words[4] = {acts[i][v].x, acts[i][v].y, acts[i][v].z, acts[i][v].w};
                    #pragma unroll
                    for (int w = 0; w < 4; w++) {
                        const int k = 16 * v + 4 * w;
                        const uint32_t low = e4m3x2_to_f16x2(words[w]), high = e4m3x2_to_f16x2(words[w] >> 16);
                        acc[i][k] = fma_f16_f16_f32(grad, (uint16_t) low, acc[i][k]);
                        acc[i][k + 1] = fma_f16_f16_f32(grad, (uint16_t) (low >> 16), acc[i][k + 1]);
                        acc[i][k + 2] = fma_f16_f16_f32(grad, (uint16_t) high, acc[i][k + 2]);
                        acc[i][k + 3] = fma_f16_f16_f32(grad, (uint16_t) (high >> 16), acc[i][k + 3]);
                    }
                }
            }
        } else {
            float grad_values[FPT];  // of this thread's features (native: rounded as the tensor is)
            #pragma unroll
            for (int i = 0; i < FPT; i++) grad_values[i] = __uint_as_float((row.grads[i >> 1] >> (16 * (i & 1))) << 16);
            if constexpr (GRAD_FP8 >= 0) {
                if (!grad_rounding.not_finite) {
                    #pragma unroll
                    for (int i = 0; i < FPT; i += 2) {
                        fp8x2_codes_and_values<GRAD_FP8>(grad_values[i], grad_values[i + 1], grad_rounding.scale,
                                                         grad_values[i], grad_values[i + 1]);
                    }
                }
            }
            #pragma unroll
            for (int i = 0; i < FPT; i++) {
                const int slot = slot_of(row, i);
                // a row without valid slots carries no gradient: masked by bits so sm_120 emits no branch
                const uint32_t keep = (uint32_t) ((slot - valid_count) >> 31);
                const float grad = __uint_as_float(__float_as_uint(grad_values[i]) & keep);
                if constexpr (CODES) {
                    float scaled_grad = grad * grad_scale;
                    if constexpr (STORED == 2) scaled_grad = grad * mx_scale_value(block_scales[((int64_t) b * S + slot) * scale_stride]);
                    #pragma unroll
                    for (int v = 0; v < GATHERS; v++) {
                        const uint32_t words[4] = {acts[i][v].x, acts[i][v].y, acts[i][v].z, acts[i][v].w};
                        #pragma unroll
                        for (int w = 0; w < 4; w++) {
                            float values[4];
                            e4m3x4_to_f32(words[w], values);
                            #pragma unroll
                            for (int t = 0; t < 4; t++) acc[i][16 * v + 4 * w + t] += scaled_grad * values[t];
                        }
                    }
                } else {
                    const uint32_t words[4] = {acts[i][0].x, acts[i][0].y, acts[i][0].z, acts[i][0].w};
                    #pragma unroll
                    for (int t = 0; t < 4; t++) {
                        acc[i][t * 2] += grad * __uint_as_float(words[t] << 16);
                        acc[i][t * 2 + 1] += grad * __uint_as_float(words[t] & 0xFFFF0000u);
                    }
                }
            }
        }
    };
    RowLoads rows[LOOKAHEAD];
    #pragma unroll
    for (int ahead = 0; ahead < LOOKAHEAD; ahead++) {
        if (b_start + ahead < b_end) rows[ahead] = load_row(b_start + ahead);
    }
    Gathered acts[FPT];
    if constexpr (GATHER_AHEAD) {
        if (b_start < b_end) gather(b_start, rows[0], acts);
    }
    // with codes two batch rows per pass: the copies of the look-ahead buffers between rows become renamed registers
    // (bf16 values: no room for that in 128 registers)
    constexpr int ROW_UNROLL = CODES ? 2 : 1;
    #pragma unroll ROW_UNROLL
    for (int b = b_start; b < b_end; b++) {
        const RowLoads row = rows[0];
        Gathered acts_next[FPT];
        if constexpr (GATHER_AHEAD) {
            if (b + 1 < b_end) gather(b + 1, rows[1], acts_next);
        } else {
            gather(b, row, acts);
        }
        #pragma unroll
        for (int ahead = 0; ahead + 1 < LOOKAHEAD; ahead++) rows[ahead] = rows[ahead + 1];
        if (b + LOOKAHEAD < b_end) rows[LOOKAHEAD - 1] = load_row(b + LOOKAHEAD);
        accumulate_row(b, row, acts);
        if constexpr (GATHER_AHEAD) {
            #pragma unroll
            for (int i = 0; i < FPT; i++)
                #pragma unroll
                for (int v = 0; v < GATHERS; v++) acts[i][v] = acts_next[i][v];
        }
    }
    // the f16 products' sums are of codes: times both scales they are the values' sums
    const float sum_scale = f16_products ? ldexpf(1.0f, grad_rounding.shift + SPC_FP8_NORMED_SHIFT) : 1.0f;
    #pragma unroll
    for (int i = 0; i < FPT; i++) {
        float *dst = grad_w2_partial + ((int64_t) row_block * D + n0 + i) * D + k0;
        #pragma unroll
        for (int q = 0; q < IPT / 4; q++) {
            *(float4 *) (dst + 4 * q) = make_float4(acc[i][4 * q] * sum_scale, acc[i][4 * q + 1] * sum_scale,
                                                    acc[i][4 * q + 2] * sum_scale, acc[i][4 * q + 3] * sum_scale);
        }
    }
}

// Tensor-core W2 weight gradient kernel for stored e4m3 normed codes (STORED == 1, D in {128, 256}, GRAD_FP8 >= 0).
// Reformulates grad_w2[n, k] = sum_b grad_pooled[b, n] * normed[b, argmax[b, n], k] as a packed valid-slot FP8 GEMM
// G^T @ normed over only the valid (b, slot) pairs. For D == 256 we tile as BM = 256, BN = 64 (1 M-tile x 4 N-tiles,
// WINDOW = 8, 45 KiB smem -> 2 blocks/SM) so every 256-byte row of normed is read from HBM exactly ONCE instead of
// twice (halving DRAM traffic on full lane/boundary rows). For D == 128 we use BM = 128, BN = 128 (1x1 tile, WINDOW = 32).
constexpr int TC_BK = 64;
constexpr int TC_THREADS = 256;
constexpr int TC_MAX_SLOTS = 64;

template <int D> constexpr int TC_BM_FOR = D;
template <int D> constexpr int TC_BN_FOR = (D == 256) ? 64 : 128;
template <int D> constexpr int TC_WINDOW_FOR = (D == 256) ? 8 : 32;

__device__ __forceinline__ uint32_t tc_b128_offset(int row, int col_byte) {
    return (uint32_t) (row * 128 + (((col_byte >> 4) ^ (row & 7)) << 4));
}
// 64-byte row swizzle: 8 consecutive rows hit all 32 smem banks cleanly for ldmatrix_b8_x2_trans (0 bank conflicts).
__device__ __forceinline__ uint32_t tc_b64_offset(int row, int col_byte) {
    return (uint32_t) (row * 64 + (((col_byte >> 4) ^ ((row >> 1) & 3)) << 4));
}
template <int BN>
__device__ __forceinline__ uint32_t tc_b_offset(int row, int col_byte) {
    if constexpr (BN == 64) return tc_b64_offset(row, col_byte);
    else return tc_b128_offset(row, col_byte);
}
__device__ __forceinline__ void tc_cp_async16_cg(uint32_t smem_addr, const void *src, bool valid) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(smem_addr), "l"(src), "r"(valid ? 16 : 0));
}
__device__ __forceinline__ void tc_ldmatrix_b8_x2_trans(uint32_t r[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m16n16.x2.trans.shared.b8 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}

template <int D>
__device__ __noinline__ void w2_tc_not_finite_fallback(SpcSlotInput input, const uint8_t *__restrict__ normed,
                                                       const uint8_t *__restrict__ argmax,
                                                       const uint16_t *__restrict__ grad_pooled,
                                                       float *__restrict__ grad_w2_partial, int row_block,
                                                       int b_start, int b_end, int m0, int n0, int64_t stride_grad_row) {
    const int S = input.slot_count;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = (D == 256) ? warp : (warp >> 1);
    const int warp_n = (D == 256) ? 0 : (warp & 1);
    const float grad_scale = fp8_scale(SPC_FP8_NORMED_SHIFT).from_format;
    const int n_lane = warp_n * 64 + lane * 2;
    float acc_nf[32][2];
    #pragma unroll
    for (int i = 0; i < 32; ++i) acc_nf[i][0] = acc_nf[i][1] = 0.0f;
    for (int b = b_start; b < b_end; ++b) {
        const int valid = input_valid_count(input, b);
        for (int i = 0; i < 32; ++i) {
            const int m = m0 + warp_m * 32 + i;
            const int slot = (int) argmax[(int64_t) b * D + m];
            const uint32_t keep = (uint32_t) ((slot - valid) >> 31);
            const float g =
                __uint_as_float(((uint32_t) grad_pooled[(int64_t) b * stride_grad_row + m] << 16) & keep) * grad_scale;
            const uint8_t *src = normed + ((int64_t) b * S + slot) * D + n0 + n_lane;
            const uint32_t pair = (uint32_t) src[0] | ((uint32_t) src[1] << 8);
            const uint32_t h2 = e4m3x2_to_f16x2(pair);
            acc_nf[i][0] += g * f16_bits_to_f32((uint16_t) (h2 & 0xFFFFu));
            acc_nf[i][1] += g * f16_bits_to_f32((uint16_t) (h2 >> 16));
        }
    }
    for (int i = 0; i < 32; ++i) {
        float *dst = grad_w2_partial + ((int64_t) row_block * D + m0 + warp_m * 32 + i) * D + n0 + n_lane;
        dst[0] = acc_nf[i][0];
        dst[1] = acc_nf[i][1];
    }
}

template <int D, int GRAD_FP8>
__global__ void __launch_bounds__(TC_THREADS, 2)
slot_encoder_w2_tc_kernel(SpcSlotInput input, const uint8_t *__restrict__ normed, const uint8_t *__restrict__ argmax,
                          const uint16_t *__restrict__ grad_pooled, const uint32_t *__restrict__ grad_amax,
                          float *__restrict__ grad_w2_partial, int B, int64_t stride_grad_row, int rows_per_block) {
    static_assert(D == 256 || D == 128, "width 128 or 256");
    static_assert(GRAD_FP8 >= 0, "requires native FP8 gradient");
    constexpr int BM = TC_BM_FOR<D>;
    constexpr int BN = TC_BN_FOR<D>;
    constexpr int WINDOW = TC_WINDOW_FOR<D>;
    constexpr int TILES_N = D / BN;  // 4 for D=256, 1 for D=128
    constexpr int A_CHUNK_BYTES = BM * 32;  // 8192 for D=256, 4096 for D=128
    constexpr int B_CHUNK_BYTES = 32 * BN;  // 2048 for D=256, 4096 for D=128

    const int S = input.slot_count;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = (D == 256) ? warp : (warp >> 1);  // 32 features/warp (2 x m16)
    const int warp_n = (D == 256) ? 0 : (warp & 1);      // 64 inputs/warp (8 x n8)

    const int row_block = (int) blockIdx.x / TILES_N;
    const int tile_id = (int) blockIdx.x % TILES_N;
    const int m0 = 0;
    const int n0 = tile_id * BN;
    const int b_start = row_block * rows_per_block;
    const int b_end = min(B, b_start + rows_per_block);

    const Fp8TensorScale grad_rounding = fp8_tensor_scale(*grad_amax, GRAD_FP8);
    if (grad_rounding.not_finite) {
        w2_tc_not_finite_fallback<D>(input, normed, argmax, grad_pooled, grad_w2_partial, row_block, b_start, b_end, m0,
                                     n0, stride_grad_row);
        return;
    }

    // D=256: 32 KiB (sA) + 8 KiB (sB) + 2 KiB + 2 KiB + 1 KiB + 36 B = 45.0 KiB -> 2 blocks/SM.
    // D=128: 16 KiB (sA) + 16 KiB (sB) + 4 KiB + 4 KiB + 4 KiB + 132 B = 44.1 KiB -> 2 blocks/SM.
    __shared__ __align__(16) uint8_t sA[2][BM * TC_BK];
    __shared__ __align__(16) uint8_t sB[2][TC_BK * BN];
    __shared__ __align__(16) uint8_t sWinArgmax[WINDOW][BM];
    __shared__ __align__(16) uint8_t sWinGrad[WINDOW][BM];
    __shared__ uint16_t sSlotRS[WINDOW * TC_MAX_SLOTS];  // (r << 8) | s for each packed valid slot in the window
    __shared__ int sPrefix[WINDOW + 1];

    const uint32_t sA_u32[2] = {smem_u32(sA[0]), smem_u32(sA[1])};
    const uint32_t sB_u32[2] = {smem_u32(sB[0]), smem_u32(sB[1])};

    // Precomputed ldmatrix offsets for A (2 x m16 tiles per warp) and B (4 x n16 pairs per warp).
    const uint32_t a_frag[2] = {
        w2_code_offset(warp_m * 32 + (lane & 15), lane >> 4),
        w2_code_offset(warp_m * 32 + 16 + (lane & 15), lane >> 4),
    };
    uint32_t b_frag[4];
    #pragma unroll
    for (int pair = 0; pair < 4; ++pair) {
        b_frag[pair] = tc_b_offset<BN>(lane, warp_n * 64 + pair * 16);
    }

    // Precomputed sB cp_async16_cg coordinates:
    //   BN == 64  (D=256): 256 threads copy 64 x 64 B = 1 row x 16 B per thread!
    //   BN == 128 (D=128): 256 threads copy 64 x 128 B = 2 rows x 16 B per thread!
    const int b_row0 = BN == 64 ? (tid >> 2) : (tid >> 3);
    const int b_col_off = BN == 64 ? ((tid & 3) * 16) : ((tid & 7) * 16);
    const uint32_t b_off0 = tc_b_offset<BN>(b_row0, b_col_off);
    const uint32_t b_off1 = b_off0 + 32 * BN;
    const int b_col = n0 + b_col_off;

    // sA zeroing/scattering offsets:
    //   D == 256: 256 threads, each owns 1 feature m_local = tid across both 32-byte chunks (c = 0, 1).
    //   D == 128: 256 threads, each owns feature m_local = tid & 127 in chunk half_tid = tid >> 7.
    const int m_local = D == 256 ? tid : (tid & 127);
    const int half_tid = D == 256 ? 0 : (tid >> 7);
    const uint32_t sa_base_lo = w2_code_offset(m_local, 0);
    const uint32_t sa_base_hi = w2_code_offset(m_local, 1);

    float acc[2][8][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            #pragma unroll
            for (int r = 0; r < 4; ++r) acc[i][j][r] = 0.0f;

    const float into_format = grad_rounding.scale.into_format;

    for (int b_win = b_start; b_win < b_end; b_win += WINDOW) {
        const int win_rows = min(WINDOW, b_end - b_win);
        // Warp 0 computes the prefix sum of valid counts over this window.
        if (warp == 0) {
            int v = lane < win_rows ? input_valid_count(input, b_win + lane) : 0;
            v = v < 0 ? 0 : (v > S ? S : v);
            #pragma unroll
            for (int off = 1; off < WINDOW; off <<= 1) {
                const int t = __shfl_up_sync(0xffffffffu, v, off);
                if (lane >= off) v += t;
            }
            if (lane == 0) sPrefix[0] = 0;
            if (lane < WINDOW) sPrefix[lane + 1] = v;
        }
        // Concurrently, all 256 threads preload argmax and pre-quantize grad_pooled for this window into smem.
        if constexpr (D == 256) {
            // 8 rows x 256 features = 256 threads x 8 features each (all 256 threads active!)
            const int pre_r = tid >> 5;         // 0..7
            const int pre_f = (tid & 31) * 8;   // 0, 8, ..., 248
            if (pre_r < win_rows) {
                const int b = b_win + pre_r;
                *(uint2 *) &sWinArgmax[pre_r][pre_f] = *(const uint2 *) (argmax + (int64_t) b * D + pre_f);
                const uint4 g = *(const uint4 *) (grad_pooled + (int64_t) b * stride_grad_row + pre_f);
                const uint32_t gp[4] = {g.x, g.y, g.z, g.w};
                uint32_t packed[2];
                #pragma unroll
                for (int q = 0; q < 2; ++q) {
                    const float l0 = __uint_as_float(gp[q * 2] << 16), h0 = __uint_as_float(gp[q * 2] & 0xFFFF0000u);
                    const float l1 = __uint_as_float(gp[q * 2 + 1] << 16), h1 = __uint_as_float(gp[q * 2 + 1] & 0xFFFF0000u);
                    const uint32_t c0 = GRAD_FP8 == SPC_FP8_E4M3 ? f32x2_to_e4m3x2(l0 * into_format, h0 * into_format)
                                                                 : f32x2_to_e5m2x2(l0 * into_format, h0 * into_format);
                    const uint32_t c1 = GRAD_FP8 == SPC_FP8_E4M3 ? f32x2_to_e4m3x2(l1 * into_format, h1 * into_format)
                                                                 : f32x2_to_e5m2x2(l1 * into_format, h1 * into_format);
                    packed[q] = c0 | (c1 << 16);
                }
                *(uint2 *) &sWinGrad[pre_r][pre_f] = make_uint2(packed[0], packed[1]);
            }
        } else {
            // 32 rows x 128 features = 256 threads x 16 features each
            const int pre_r = tid >> 3;         // 0..31
            const int pre_f = (tid & 7) * 16;   // 0, 16, ..., 112
            if (pre_r < win_rows) {
                const int b = b_win + pre_r;
                *(uint4 *) &sWinArgmax[pre_r][pre_f] = *(const uint4 *) (argmax + (int64_t) b * D + pre_f);
                const uint4 g_lo = *(const uint4 *) (grad_pooled + (int64_t) b * stride_grad_row + pre_f);
                const uint4 g_hi = *(const uint4 *) (grad_pooled + (int64_t) b * stride_grad_row + pre_f + 8);
                const uint32_t gp[8] = {g_lo.x, g_lo.y, g_lo.z, g_lo.w, g_hi.x, g_hi.y, g_hi.z, g_hi.w};
                uint32_t packed[4];
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float l0 = __uint_as_float(gp[q * 2] << 16), h0 = __uint_as_float(gp[q * 2] & 0xFFFF0000u);
                    const float l1 = __uint_as_float(gp[q * 2 + 1] << 16), h1 = __uint_as_float(gp[q * 2 + 1] & 0xFFFF0000u);
                    const uint32_t c0 = GRAD_FP8 == SPC_FP8_E4M3 ? f32x2_to_e4m3x2(l0 * into_format, h0 * into_format)
                                                                 : f32x2_to_e5m2x2(l0 * into_format, h0 * into_format);
                    const uint32_t c1 = GRAD_FP8 == SPC_FP8_E4M3 ? f32x2_to_e4m3x2(l1 * into_format, h1 * into_format)
                                                                 : f32x2_to_e5m2x2(l1 * into_format, h1 * into_format);
                    packed[q] = c0 | (c1 << 16);
                }
                *(uint4 *) &sWinGrad[pre_r][pre_f] = make_uint4(packed[0], packed[1], packed[2], packed[3]);
            }
        }
        __syncthreads();
        const int total_valid = sPrefix[WINDOW];
        if (total_valid == 0) continue;
        // Expand flat valid-slot lookup table sSlotRS[0..total_valid-1] in parallel.
        {
            const int r_exp = D == 256 ? (tid >> 5) : (tid >> 3);
            const int s_lane = D == 256 ? (tid & 31) : (tid & 7);
            const int s_stride = D == 256 ? 32 : 8;
            const int p0 = sPrefix[r_exp], p1 = sPrefix[r_exp + 1];
            const int valid_r = p1 - p0;
            for (int s = s_lane; s < valid_r; s += s_stride) {
                sSlotRS[p0 + s] = (uint16_t) ((r_exp << 8) | s);
            }
        }
        __syncthreads();

        const int num_tiles = (total_valid + TC_BK - 1) / TC_BK;
        const uint8_t *normed_win = normed + (int64_t) b_win * S * D + b_col;

        const auto issue_sB = [&](int tile, int stage) {
            const int t_start = tile * TC_BK;
            const uint32_t dst_base = sB_u32[stage];
            const int p0 = t_start + b_row0;
            if (p0 < total_valid) {
                const uint32_t rs = (uint32_t) sSlotRS[p0];
                const int off = (int) (rs >> 8) * S + (int) (rs & 0xFFu);
                tc_cp_async16_cg(dst_base + b_off0, normed_win + (int64_t) off * D, true);
            } else {
                tc_cp_async16_cg(dst_base + b_off0, normed_win, false);
            }
            if constexpr (BN == 128) {
                const int p1 = p0 + 32;
                if (p1 < total_valid) {
                    const uint32_t rs = (uint32_t) sSlotRS[p1];
                    const int off = (int) (rs >> 8) * S + (int) (rs & 0xFFu);
                    tc_cp_async16_cg(dst_base + b_off1, normed_win + (int64_t) off * D, true);
                } else {
                    tc_cp_async16_cg(dst_base + b_off1, normed_win, false);
                }
            }
            cp_async_commit();
        };

        const auto build_sA = [&](int tile, int stage) {
            uint8_t *dst_stage = sA[stage];
            if constexpr (D == 256) {
                *(uint4 *) (dst_stage + sa_base_lo) = make_uint4(0u, 0u, 0u, 0u);
                *(uint4 *) (dst_stage + sa_base_hi) = make_uint4(0u, 0u, 0u, 0u);
                *(uint4 *) (dst_stage + A_CHUNK_BYTES + sa_base_lo) = make_uint4(0u, 0u, 0u, 0u);
                *(uint4 *) (dst_stage + A_CHUNK_BYTES + sa_base_hi) = make_uint4(0u, 0u, 0u, 0u);
                const int t_start = tile * TC_BK;
                if (t_start >= total_valid) return;
                const int t_end = min(t_start + TC_BK, total_valid);
                const int r_first = (int) (sSlotRS[t_start] >> 8);
                const int r_last = (int) (sSlotRS[t_end - 1] >> 8);
                for (int r = r_first; r <= r_last; ++r) {
                    const int p0 = sPrefix[r], p1 = sPrefix[r + 1];
                    const int slot = (int) sWinArgmax[r][m_local];
                    const int pos = p0 + slot;
                    if (slot < (p1 - p0) && pos >= t_start && pos < t_end) {
                        const int k_local = pos - t_start;
                        const int c = k_local >> 5;
                        const int k_in = k_local & 31;
                        const uint32_t off = (uint32_t) (c * A_CHUNK_BYTES) + (k_in < 16 ? sa_base_lo : sa_base_hi) +
                                             (uint32_t) (k_in & 15);
                        dst_stage[off] = sWinGrad[r][m_local];
                    }
                }
            } else {
                *(uint4 *) (dst_stage + (uint32_t) (half_tid * A_CHUNK_BYTES) + sa_base_lo) = make_uint4(0u, 0u, 0u, 0u);
                *(uint4 *) (dst_stage + (uint32_t) (half_tid * A_CHUNK_BYTES) + sa_base_hi) = make_uint4(0u, 0u, 0u, 0u);
                const int half_start = tile * TC_BK + half_tid * 32;
                if (half_start >= total_valid) return;
                const int half_end = min(half_start + 32, total_valid);
                const int r_first = (int) (sSlotRS[half_start] >> 8);
                const int r_last = (int) (sSlotRS[half_end - 1] >> 8);
                uint8_t *chunk_dst = dst_stage + half_tid * A_CHUNK_BYTES;
                for (int r = r_first; r <= r_last; ++r) {
                    const int p0 = sPrefix[r], p1 = sPrefix[r + 1];
                    const int slot = (int) sWinArgmax[r][m_local];
                    const int pos = p0 + slot;
                    if (slot < (p1 - p0) && pos >= half_start && pos < half_end) {
                        const int k_local = pos - half_start;
                        const uint32_t off = (k_local < 16 ? sa_base_lo : sa_base_hi) + (uint32_t) (k_local & 15);
                        chunk_dst[off] = sWinGrad[r][m_local];
                    }
                }
            }
        };

        // Prologue for this window
        issue_sB(0, 0);
        build_sA(0, 0);
        if (num_tiles > 1) {
            issue_sB(1, 1);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        for (int t = 0; t < num_tiles; ++t) {
            const int cur = t & 1;
            const int next = cur ^ 1;
            const uint32_t a_base = sA_u32[cur];
            const uint32_t b_base = sB_u32[cur];
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                uint32_t a[2][4], b[8][2];
                ldmatrix_x4(a[0], a_base + (uint32_t) (c * A_CHUNK_BYTES) + a_frag[0]);
                ldmatrix_x4(a[1], a_base + (uint32_t) (c * A_CHUNK_BYTES) + a_frag[1]);
                #pragma unroll
                for (int pair = 0; pair < 4; ++pair) {
                    uint32_t r[4];
                    tc_ldmatrix_b8_x2_trans(r, b_base + (uint32_t) (c * B_CHUNK_BYTES) + b_frag[pair]);
                    b[2 * pair][0] = r[0];
                    b[2 * pair][1] = r[2];
                    b[2 * pair + 1][0] = r[1];
                    b[2 * pair + 1][1] = r[3];
                }
                #pragma unroll
                for (int i = 0; i < 2; ++i)
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) mma_fp8_16832<GRAD_FP8>(acc[i][j], a[i], b[j][0], b[j][1]);
            }
            if (t + 1 < num_tiles) {
                build_sA(t + 1, next);
                cp_async_wait<0>();
            }
            __syncthreads();
            if (t + 2 < num_tiles) issue_sB(t + 2, cur);
        }
    }

    const float sum_scale = ldexpf(1.0f, grad_rounding.shift + SPC_FP8_NORMED_SHIFT);
    const int lane_r = lane >> 2;
    const int lane_c = (lane & 3) * 2;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int row0 = m0 + warp_m * 32 + i * 16 + lane_r;
        const int row1 = row0 + 8;
        float *dst0 = grad_w2_partial + ((int64_t) row_block * D + row0) * D + n0 + warp_n * 64 + lane_c;
        float *dst1 = grad_w2_partial + ((int64_t) row_block * D + row1) * D + n0 + warp_n * 64 + lane_c;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            *(float2 *) (dst0 + j * 8) = make_float2(acc[i][j][0] * sum_scale, acc[i][j][1] * sum_scale);
            *(float2 *) (dst1 + j * 8) = make_float2(acc[i][j][2] * sum_scale, acc[i][j][3] * sum_scale);
        }
    }
}

int rows_per_block(int row_count, int sm_count) {
    int target_blocks = ROW_BLOCKS_PER_SM * sm_count;
    int per_block = (row_count + target_blocks - 1) / target_blocks;
    return per_block < MIN_ROWS_PER_BLOCK ? MIN_ROWS_PER_BLOCK : per_block;
}

}  // namespace w2grad

// GRAD_FP8: -1 (bf16) or the format of a native FP8 gradient (SpcSlotEncoderFp8Gradient; grad_amax its amax word).
template <int D, int F_PAD, bool RMS, int GRAD_FP8, bool MX>
static cudaError_t launch_backward(cudaStream_t stream, const SpcSlotEncoderWeights &weights, const SpcSlotInput &input,
                                   int row_count, const uint16_t *grad_pooled, int64_t grad_row_stride,
                                   const uint32_t *grad_amax, const uint8_t *argmax, const SpcSlotEncoderScratch &scratch,
                                   int sm_count, int *block_count_out) {
    static bool shared_memory_allowed = false;
    constexpr int smem_bytes = bwd::SMEM_BYTES<D, F_PAD, (GRAD_FP8 >= 0), MX>;
    auto kernel = bwd::slot_encoder_backward_kernel<D, F_PAD, RMS, GRAD_FP8, MX>;
    cudaError_t error = fwd::allow_shared_memory(kernel, smem_bytes, shared_memory_allowed);
    if (error != cudaSuccess) return error;
    int64_t rows = (int64_t) row_count * input.slot_count;
    int rows_per_block = bwd::rows_per_block(rows, sm_count);
    int blocks = (int) ((rows + rows_per_block - 1) / rows_per_block);
    if (blocks + column_reduce_scratch_rows(blocks) > scratch.block_capacity) return cudaErrorInvalidValue;
    float *vec = scratch.vec_partial;
    int64_t vec_stride = (int64_t) scratch.block_capacity * D;
    kernel<<<blocks, bwd::THREADS<D, F_PAD>, smem_bytes, stream>>>(
        input, weights.w1_padded, weights.b1, weights.gamma, weights.beta, weights.w2, weights.w2t_fp8_chunked,
        weights.w2_fp8_shift, weights.w2t_mx_scales, grad_amax, argmax, grad_pooled, scratch.w1_partial, vec, vec + vec_stride,
        vec + 2 * vec_stride, vec + 3 * vec_stride, row_count, grad_row_stride, rows_per_block);
    *block_count_out = blocks;
    return cudaGetLastError();
}

// The ten variants of one shape: LayerNorm or RMSNorm, and a bf16, native FP8 (e4m3 or e5m2) or block-scaled FP8
// gradient.
template <int D, int F_PAD>
static cudaError_t launch_backward_variant(cudaStream_t stream, const SpcSlotEncoderWeights &weights,
                                           const SpcSlotInput &input, int row_count, const uint16_t *grad_pooled,
                                           int64_t grad_row_stride, const SpcSlotEncoderFp8Gradient *fp8_gradient,
                                           const uint8_t *argmax, const SpcSlotEncoderScratch &scratch, int sm_count,
                                           int *block_count_out) {
    const bool rms = weights.norm == SPC_ENCODER_NORM_RMS;
    const int format = fp8_gradient == nullptr ? -1 : fp8_gradient->format;
    const bool mx = fp8_gradient != nullptr && fp8_gradient->block_scaling;
    const uint32_t *amax = fp8_gradient == nullptr ? nullptr : fp8_gradient->amax_bits;
#define SPC_LAUNCH_BACKWARD(RMS, FORMAT, MX)                                                                       \
    launch_backward<D, F_PAD, RMS, FORMAT, MX>(stream, weights, input, row_count, grad_pooled, grad_row_stride,      \
                                               amax, argmax, scratch, sm_count, block_count_out)
#define SPC_LAUNCH_BACKWARD_FORMAT(FORMAT)                                                                         \
    if (mx) return rms ? SPC_LAUNCH_BACKWARD(true, FORMAT, true) : SPC_LAUNCH_BACKWARD(false, FORMAT, true);       \
    return rms ? SPC_LAUNCH_BACKWARD(true, FORMAT, false) : SPC_LAUNCH_BACKWARD(false, FORMAT, false)
    if (format == SPC_FP8_E5M2) {
        SPC_LAUNCH_BACKWARD_FORMAT(SPC_FP8_E5M2);
    }
    if (format == SPC_FP8_E4M3) {
        SPC_LAUNCH_BACKWARD_FORMAT(SPC_FP8_E4M3);
    }
    return rms ? SPC_LAUNCH_BACKWARD(true, -1, false) : SPC_LAUNCH_BACKWARD(false, -1, false);
#undef SPC_LAUNCH_BACKWARD_FORMAT
#undef SPC_LAUNCH_BACKWARD
}

// The variants of the W2 kernel of one width: stored bf16 values, codes, or codes with block scales; a bf16 or native
// FP8 gradient (with per-block scaling the gradient comes rounded: nothing to round at load).
template <int D>
static cudaError_t launch_w2(cudaStream_t stream, const SpcSlotEncoderWeights &weights, const SpcSlotInput &input,
                             int row_count, const void *normed, const uint8_t *argmax, const uint16_t *grad_pooled,
                             int64_t grad_row_stride, const SpcSlotEncoderFp8Gradient *fp8_gradient,
                             const SpcSlotEncoderScratch &scratch, int sm_count, int *row_block_count_out) {
    int rows_per_block = w2grad::rows_per_block(row_count, sm_count);
    int row_blocks = (row_count + rows_per_block - 1) / rows_per_block;
    if (row_blocks + column_reduce_scratch_rows(row_blocks) > scratch.w2_block_capacity) return cudaErrorInvalidValue;
    const int format = fp8_gradient == nullptr || fp8_gradient->block_scaling ? -1 : fp8_gradient->format;
    const uint32_t *amax = fp8_gradient == nullptr ? nullptr : fp8_gradient->amax_bits;
    const int stored = weights.normed_codes;
    int grid = row_blocks * (D / w2grad::FEATURES_PER_BLOCK);
    if constexpr (D == 128 || D == 256) {
        const bool tc_ok = weights.kernel != SPC_ENCODER_KERNELS_FIRST && stored == 1 &&
                           (format == SPC_FP8_E5M2 || format == SPC_FP8_E4M3) && input.slot_count <= w2grad::TC_MAX_SLOTS &&
                           ((uintptr_t) normed & 15u) == 0 && ((uintptr_t) argmax & 15u) == 0 &&
                           ((uintptr_t) grad_pooled & 15u) == 0 && (grad_row_stride & 7) == 0;
        if (tc_ok) {
            constexpr int tiles_per_rb = (D / w2grad::TC_BM_FOR<D>) * (D / w2grad::TC_BN_FOR<D>);
            const int tc_grid = row_blocks * tiles_per_rb;
            if (format == SPC_FP8_E5M2) {
                w2grad::slot_encoder_w2_tc_kernel<D, SPC_FP8_E5M2><<<tc_grid, w2grad::TC_THREADS, 0, stream>>>(
                    input, (const uint8_t *) normed, argmax, grad_pooled, amax, scratch.w2_partial, row_count,
                    grad_row_stride, rows_per_block);
            } else {
                w2grad::slot_encoder_w2_tc_kernel<D, SPC_FP8_E4M3><<<tc_grid, w2grad::TC_THREADS, 0, stream>>>(
                    input, (const uint8_t *) normed, argmax, grad_pooled, amax, scratch.w2_partial, row_count,
                    grad_row_stride, rows_per_block);
            }
            *row_block_count_out = row_blocks;
            return cudaGetLastError();
        }
    }
#define SPC_LAUNCH_W2(STORED, FORMAT)                                                                              \
    w2grad::slot_encoder_w2_kernel<D, STORED, FORMAT><<<grid, D, 0, stream>>>(                                    \
        input, normed, argmax, grad_pooled, amax, scratch.w2_partial, row_count, grad_row_stride, rows_per_block)
    if (stored == 2) {
        SPC_LAUNCH_W2(2, -1);
    } else if (format == SPC_FP8_E5M2) {
        if (stored == 1) SPC_LAUNCH_W2(1, SPC_FP8_E5M2); else SPC_LAUNCH_W2(0, SPC_FP8_E5M2);
    } else if (format == SPC_FP8_E4M3) {
        if (stored == 1) SPC_LAUNCH_W2(1, SPC_FP8_E4M3); else SPC_LAUNCH_W2(0, SPC_FP8_E4M3);
    } else {
        if (stored == 1) SPC_LAUNCH_W2(1, -1); else SPC_LAUNCH_W2(0, -1);
    }
#undef SPC_LAUNCH_W2
    *row_block_count_out = row_blocks;
    return cudaGetLastError();
}

// ================================================================================================================
// C interface
// ================================================================================================================

// Supported (width, feature_pad) pairs: 64/16, 64/32, 128/16, 128/32, 256/16.
#define SPC_FOR_EACH_SLOT_ENCODER_SHAPE(X) X(64, 16) X(64, 32) X(128, 16) X(128, 32) X(256, 16)

// A known norm with the parameters it reads: a LayerNorm needs its beta, an RMSNorm has none.
static bool norm_supported(const SpcSlotEncoderWeights *weights) {
    if (weights->gamma == nullptr) return false;
    if (weights->norm == SPC_ENCODER_NORM_LAYER) return weights->beta != nullptr;
    return weights->norm == SPC_ENCODER_NORM_RMS;
}

// The arguments spc_slot_encoder_prepare_input takes (and spc_slot_encoder_prepare_inputs for each encoder).
static bool prepare_input_supported(const SpcObsBlock *obs, int32_t row_count, int32_t feature_pad,
                                    const uint16_t *x_by_block_out, const int32_t *counts_out) {
    if (row_count <= 0 || obs->slot_count < 1 || obs->slot_count > 255 || (feature_pad != 16 && feature_pad != 32) ||
        obs->feature_count > feature_pad || x_by_block_out == nullptr || ((uintptr_t) x_by_block_out & 15u) != 0 ||
        (counts_out != nullptr) != (obs->count_column >= 0) || (obs->rows == nullptr && obs->rows_f32 == nullptr)) {
        return false;
    }
    // prepare_x_kernel indexes pieces with 32 bits
    const int64_t pieces = (spc_slot_input_block_rows(row_count) * obs->slot_count) << (feature_pad == 32 ? 2 : 1);
    return pieces <= INT32_MAX;
}

extern "C" int spc_slot_encoder_prepare_input(spc_stream_t stream, const SpcObsBlock *obs, int32_t row_count,
                                              int32_t feature_pad, uint16_t *x_by_block_out, int32_t *counts_out) {
    if (!prepare_input_supported(obs, row_count, feature_pad, x_by_block_out, counts_out)) {
        return cudaErrorInvalidValue;
    }
    const int piece_shift = feature_pad == 32 ? 2 : 1;
    const int64_t pieces = (spc_slot_input_block_rows(row_count) * obs->slot_count) << piece_shift;
    const unsigned x_grid = (unsigned) ((pieces + prep::THREADS - 1) / prep::THREADS);
    if (obs->rows_f32 != nullptr) {
        return prep::launch_prepare(stream, *obs, obs->rows_f32, row_count, piece_shift, x_grid, x_by_block_out,
                                    counts_out);
    }
    if (obs->rows == nullptr) return cudaErrorInvalidValue;
    return prep::launch_prepare(stream, *obs, obs->rows, row_count, piece_shift, x_grid, x_by_block_out, counts_out);
}

extern "C" int spc_slot_encoder_prepare_inputs_stats(spc_stream_t stream, const SpcObsBlock *obs, int32_t count,
                                                     int32_t row_count, const int32_t *feature_pad,
                                                     uint16_t *const *x_by_block_out, int32_t *const *counts_out,
                                                     uint64_t *slot_stats_out) {
    if (count < 1 || count > SPC_PREPARE_MAX_ENCODERS) return cudaErrorInvalidValue;
    for (int e = 0; e < count; ++e) {
        if (!prepare_input_supported(&obs[e], row_count, feature_pad[e], x_by_block_out[e], counts_out[e]) ||
            obs[e].rows != obs[0].rows || obs[e].rows_f32 != obs[0].rows_f32 ||
            obs[e].row_index != obs[0].row_index || obs[e].row_stride != obs[0].row_stride) {
            return cudaErrorInvalidValue;
        }
    }
    // one pass needs rows of whole 16-byte pieces that fit the block's shared memory; else one pass per encoder
    const bool f32 = obs[0].rows_f32 != nullptr;
    const void *rows = f32 ? (const void *) obs[0].rows_f32 : (const void *) obs[0].rows;
    const int64_t row_bytes = obs[0].row_stride * (f32 ? 4 : 2);
    if (row_bytes <= 0 || row_bytes % 16 != 0 || ((uintptr_t) rows & 15u) != 0 ||
        row_bytes * prep::FUSED_ROWS > prep::FUSED_MAX_SHARED_BYTES) {
        for (int e = 0; e < count; ++e) {
            const int error =
                spc_slot_encoder_prepare_input(stream, &obs[e], row_count, feature_pad[e], x_by_block_out[e], counts_out[e]);
            if (error != cudaSuccess) return error;
        }
        return cudaSuccess;
    }
    prep::FusedEncoders encoders{};
    encoders.count = count;
    for (int e = 0; e < count; ++e) {
        encoders.encoder[e] = prep::FusedEncoder{.obs = obs[e], .x_by_block = x_by_block_out[e],
                                                 .counts = counts_out[e], .piece_shift = feature_pad[e] == 32 ? 2 : 1};
    }
    const int shared_bytes = (int) (row_bytes * prep::FUSED_ROWS);
    if (f32) {
        return prep::launch_prepare_fused(stream, encoders, obs[0].rows_f32, obs[0].row_index, obs[0].row_stride,
                                          row_count, shared_bytes, slot_stats_out);
    }
    return prep::launch_prepare_fused(stream, encoders, obs[0].rows, obs[0].row_index, obs[0].row_stride, row_count,
                                      shared_bytes, slot_stats_out);
}

extern "C" int spc_slot_encoder_prepare_inputs(spc_stream_t stream, const SpcObsBlock *obs, int32_t count,
                                               int32_t row_count, const int32_t *feature_pad,
                                               uint16_t *const *x_by_block_out, int32_t *const *counts_out) {
    return spc_slot_encoder_prepare_inputs_stats(stream, obs, count, row_count, feature_pad, x_by_block_out, counts_out,
                                                 nullptr);
}

extern "C" int spc_slot_encoder_forward_with_mask(spc_stream_t stream, const SpcSlotEncoderWeights *weights,
                                                  const SpcSlotInput *input, int32_t row_count, uint16_t *pooled_out,
                                                  int64_t pooled_row_stride, void *normed_out,
                                                  uint8_t *argmax_out, uint8_t *pooled_mask_out,
                                                  int64_t pooled_mask_row_bytes, uint32_t *pooled_amax_out,
                                                  const SpcPooledCodes *pooled_codes) {
    if (row_count <= 0 || input->x_by_block == nullptr || input->slot_count < 1 || input->slot_count > 255 ||
        input->feature_pad != weights->feature_pad || input->feature_count > weights->feature_pad ||
        (normed_out == nullptr) != (argmax_out == nullptr) || !norm_supported(weights)) {
        return cudaErrorInvalidValue;
    }
    // the kernels store 8 pooled values (16 bytes) and 8 arg-max slots at a time
    if (((uintptr_t) pooled_out & 15u) != 0 || pooled_row_stride % 8 != 0 || ((uintptr_t) argmax_out & 7u) != 0) {
        return cudaErrorInvalidValue;
    }
    // a mask is the mask of the pooled ReLU, and a mask row must hold the encoder's D / 8 bytes
    if (pooled_mask_out != nullptr && (!weights->relu_pooled || pooled_mask_row_bytes < weights->width / 8)) {
        return cudaErrorInvalidValue;
    }
    // codes: a row holds the encoder's D codes, written eight at a time
    // FP8 codes, NVFP4 codes or both (SpcPooledCodes)
    const bool fp8_codes_bad = pooled_codes != nullptr && pooled_codes->codes != nullptr &&
                               (pooled_codes->shift == nullptr || ((uintptr_t) pooled_codes->codes & 7u) != 0);
    const bool nvfp4_codes_bad = pooled_codes != nullptr && pooled_codes->nvfp4_codes != nullptr &&
                                 (pooled_codes->nvfp4_scales == nullptr || pooled_codes->nvfp4_shift == nullptr ||
                                  pooled_codes->row_stride % 16 != 0 || ((uintptr_t) pooled_codes->nvfp4_codes & 3u) != 0);
    if (pooled_codes != nullptr && ((pooled_codes->codes == nullptr && pooled_codes->nvfp4_codes == nullptr) ||
                                    fp8_codes_bad || nvfp4_codes_bad || pooled_codes->row_stride < weights->width ||
                                    pooled_codes->row_stride % 8 != 0)) {
        return cudaErrorInvalidValue;
    }
    const SpcPooledCodes codes = pooled_codes != nullptr ? *pooled_codes : SpcPooledCodes{};
    if (native_fwd::supported(*weights, *input, normed_out)) {
        // its blocks are persistent: one per SM (cached per device to avoid per-launch driver queries)
        static int cached_sm_counts[32] = {};
        int device = 0;
        cudaError_t error = cudaGetDevice(&device);
        if (error != cudaSuccess) return error;
        int sm_count = (device >= 0 && device < 32) ? cached_sm_counts[device] : 0;
        if (sm_count == 0) {
            error = cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device);
            if (error != cudaSuccess) return error;
            if (device >= 0 && device < 32) cached_sm_counts[device] = sm_count;
        }
        return native_fwd::launch(stream, *weights, *input, row_count, pooled_out, pooled_row_stride, normed_out,
                                  argmax_out, pooled_mask_out, pooled_mask_row_bytes, pooled_amax_out, codes, sm_count);
    }
#define SPC_DISPATCH(D, F_PAD)                                                                                     \
    if (weights->width == D && weights->feature_pad == F_PAD) {                                                    \
        return fwd::launch_variant<D, F_PAD>(stream, *weights, *input, row_count, pooled_out, pooled_row_stride,     \
                                             normed_out, argmax_out, pooled_mask_out, pooled_mask_row_bytes,       \
                                             pooled_amax_out, codes);                                              \
    }
    SPC_FOR_EACH_SLOT_ENCODER_SHAPE(SPC_DISPATCH)
#undef SPC_DISPATCH
    return cudaErrorInvalidValue;
}

extern "C" int spc_slot_encoder_forward(spc_stream_t stream, const SpcSlotEncoderWeights *weights,
                                        const SpcSlotInput *input, int32_t row_count, uint16_t *pooled_out,
                                        int64_t pooled_row_stride, void *normed_out, uint8_t *argmax_out) {
    return spc_slot_encoder_forward_with_mask(stream, weights, input, row_count, pooled_out, pooled_row_stride,
                                              normed_out, argmax_out, nullptr, 0, nullptr, nullptr);
}

extern "C" SpcSlotEncoderScratchSizes spc_slot_encoder_backward_scratch_sizes(int32_t max_row_count,
                                                                              int32_t slot_count, int32_t sm_count) {
    // Upper bounds of the block counts for any row_count <= max_row_count (see bwd::rows_per_block and
    // w2grad::rows_per_block): the backward kernel uses at most max(rows / 1024, 8 * sm_count) + 1 blocks, the
    // W2 kernel at most 2 * sm_count + 1 row blocks. The reduction of the partial sums needs a few more rows behind
    // them for its upper levels.
    int64_t max_rows = (int64_t) max_row_count * slot_count;
    int64_t capped_blocks = (max_rows + bwd::MAX_ROWS_PER_BLOCK - 1) / bwd::MAX_ROWS_PER_BLOCK;
    int64_t small_blocks = (int64_t) 2 * bwd::BLOCKS_PER_SM_TARGET * sm_count;
    int64_t max_blocks = (capped_blocks > small_blocks ? capped_blocks : small_blocks) + 1;
    int64_t max_row_blocks = w2grad::ROW_BLOCKS_PER_SM * sm_count + 1;
    SpcSlotEncoderScratchSizes sizes;
    sizes.block_capacity = (int32_t) (max_blocks + column_reduce_scratch_rows(max_blocks));
    sizes.w2_block_capacity = (int32_t) (max_row_blocks + column_reduce_scratch_rows(max_row_blocks));
    return sizes;
}

static bool backward_shape_supported(const SpcSlotEncoderWeights *weights, const SpcSlotInput *input, int32_t row_count) {
    // pairs index with 32 bits (slot_input_pair)
    return row_count > 0 && input->x_by_block != nullptr && input->slot_count >= 1 && input->slot_count <= 255 &&
           (int64_t) row_count * input->slot_count <= INT32_MAX &&
           input->feature_pad == weights->feature_pad && input->feature_count <= weights->feature_pad &&
           norm_supported(weights) && normed_format_supported(weights);
}

// A native FP8 gradient (or none): a format, its amax word, and the native encoder whose W2^T codes it multiplies.
static bool fp8_gradient_supported(const SpcSlotEncoderWeights *weights, const SpcSlotEncoderFp8Gradient *fp8_gradient) {
    if (fp8_gradient == nullptr) return true;
    if (fp8_gradient->format != SPC_FP8_E4M3 && fp8_gradient->format != SPC_FP8_E5M2) return false;
    if (weights->w2t_fp8_chunked == nullptr) return false;
    if (fp8_gradient->block_scaling) return weights->fp8_normed == 3 && weights->w2t_mx_scales != nullptr;
    return fp8_gradient->amax_bits != nullptr && weights->fp8_normed == 2 && weights->w2_fp8_shift != nullptr;
}

extern "C" int spc_slot_encoder_backward_main(spc_stream_t stream, const SpcSlotEncoderWeights *weights,
                                              const SpcSlotInput *input, int32_t row_count,
                                              const uint16_t *grad_pooled, int64_t grad_row_stride,
                                              const SpcSlotEncoderFp8Gradient *fp8_gradient, const uint8_t *argmax,
                                              const SpcSlotEncoderScratch *scratch, int32_t sm_count,
                                              int32_t *block_count_out) {
    if (!backward_shape_supported(weights, input, row_count) || !fp8_gradient_supported(weights, fp8_gradient)) {
        return cudaErrorInvalidValue;
    }
    int blocks = 0;
    cudaError_t error = cudaErrorInvalidValue;
    if (native_bwd::supported(*weights, *input, fp8_gradient)) {
        error = native_bwd::launch(stream, *weights, *input, row_count, grad_pooled, grad_row_stride, *fp8_gradient,
                                   argmax, *scratch, sm_count, &blocks);
        *block_count_out = blocks;
        return error;
    }
#define SPC_DISPATCH(D_VALUE, F_PAD_VALUE)                                                                         \
    if (weights->width == D_VALUE && weights->feature_pad == F_PAD_VALUE) {                                        \
        error = launch_backward_variant<D_VALUE, F_PAD_VALUE>(stream, *weights, *input, row_count, grad_pooled,      \
                                                              grad_row_stride, fp8_gradient, argmax, *scratch,     \
                                                              sm_count, &blocks);                                  \
    }
    SPC_FOR_EACH_SLOT_ENCODER_SHAPE(SPC_DISPATCH)
#undef SPC_DISPATCH
    *block_count_out = blocks;
    return error;
}

extern "C" int spc_slot_encoder_backward_w2(spc_stream_t stream, const SpcSlotEncoderWeights *weights,
                                            const SpcSlotInput *input, int32_t row_count, const uint16_t *grad_pooled,
                                            int64_t grad_row_stride, const SpcSlotEncoderFp8Gradient *fp8_gradient,
                                            const void *normed, const uint8_t *argmax,
                                            const SpcSlotEncoderScratch *scratch, int32_t sm_count,
                                            int32_t *row_block_count_out) {
    if (!backward_shape_supported(weights, input, row_count) || !fp8_gradient_supported(weights, fp8_gradient)) {
        return cudaErrorInvalidValue;
    }
    int row_blocks = 0;
    cudaError_t error = cudaErrorInvalidValue;
#define SPC_DISPATCH(D_VALUE, F_PAD_VALUE)                                                                         \
    if (weights->width == D_VALUE && weights->feature_pad == F_PAD_VALUE) {                                        \
        error = launch_w2<D_VALUE>(stream, *weights, *input, row_count, normed, argmax, grad_pooled,                 \
                                   grad_row_stride, fp8_gradient, *scratch, sm_count, &row_blocks);                \
    }
    SPC_FOR_EACH_SLOT_ENCODER_SHAPE(SPC_DISPATCH)
#undef SPC_DISPATCH
    *row_block_count_out = row_blocks;
    return error;
}

extern "C" int spc_slot_encoder_backward_reduce(spc_stream_t stream, const SpcSlotEncoderWeights *weights,
                                                const SpcSlotInput *input, const SpcSlotEncoderScratch *scratch,
                                                int32_t block_count, int32_t row_block_count,
                                                const SpcSlotEncoderGrads *grads) {
    const int D = weights->width;
    const int F_PAD = weights->feature_pad;
    if (block_count <= 0 || block_count + column_reduce_scratch_rows(block_count) > scratch->block_capacity ||
        row_block_count < 0 ||
        row_block_count + column_reduce_scratch_rows(row_block_count) > scratch->w2_block_capacity ||
        input->feature_count > F_PAD || !norm_supported(weights) ||
        (weights->norm == SPC_ENCODER_NORM_LAYER && grads->beta == nullptr)) {
        return cudaErrorInvalidValue;
    }
    // RMSNorm has no beta: the main kernel left that partial alone
    const int beta_block_count = weights->norm == SPC_ENCODER_NORM_RMS ? 0 : block_count;
    float *vec = scratch->vec_partial;
    int64_t vec_stride = (int64_t) scratch->block_capacity * D;
    // out[r][c] += sum over the blocks of partial[block][r][c] for c < out_cols, rounded to bf16 where the
    // reference's partial.sum(0).to(bf16).float() rounds. partial: f32 [block_count][row_count][partial_cols].
    struct Reduction {
        float *partial;
        int block_count, row_count, partial_cols, out_cols;
        float *out;
        bool round_to_bf16;
    };
    const Reduction reductions[] = {
        {scratch->w1_partial, block_count, D, F_PAD, input->feature_count, grads->w1, true},
        {vec, block_count, 1, D, D, grads->b2, true},
        {vec + vec_stride, block_count, 1, D, D, grads->gamma, false},
        {vec + 2 * vec_stride, beta_block_count, 1, D, D, grads->beta, false},
        {vec + 3 * vec_stride, block_count, 1, D, D, grads->b1, true},
        {scratch->w2_partial, row_block_count, D, D, D, grads->w2, true},
    };
    for (const Reduction &reduction : reductions) {
        // skipped: the second layer's weight gradient when the caller computed it itself, beta with RMSNorm
        if (reduction.block_count == 0) continue;
        cudaError_t error = launch_column_reduce(stream, reduction.partial, reduction.block_count,
                                                 reduction.row_count * reduction.partial_cols, reduction.partial_cols,
                                                 reduction.out_cols, reduction.row_count * reduction.out_cols,
                                                 reduction.out, reduction.round_to_bf16);
        if (error != cudaSuccess) return error;
    }
    return cudaSuccess;
}

extern "C" int spc_slot_encoder_backward(spc_stream_t stream, const SpcSlotEncoderWeights *weights,
                                         const SpcSlotInput *input, int32_t row_count, const uint16_t *grad_pooled,
                                         int64_t grad_row_stride, const SpcSlotEncoderFp8Gradient *fp8_gradient,
                                         const void *normed, const uint8_t *argmax,
                                         const SpcSlotEncoderScratch *scratch, int32_t sm_count,
                                         const SpcSlotEncoderGrads *grads) {
    int32_t block_count = 0, row_block_count = 0;
    int error = spc_slot_encoder_backward_main(stream, weights, input, row_count, grad_pooled, grad_row_stride,
                                               fp8_gradient, argmax, scratch, sm_count, &block_count);
    if (error != cudaSuccess) return error;
    error = spc_slot_encoder_backward_w2(stream, weights, input, row_count, grad_pooled, grad_row_stride, fp8_gradient,
                                         normed, argmax, scratch, sm_count, &row_block_count);
    if (error != cudaSuccess) return error;
    return spc_slot_encoder_backward_reduce(stream, weights, input, scratch, block_count, row_block_count, grads);
}
