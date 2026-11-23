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

// The stored activations' format (SpcSlotEncoderWeights::normed_codes): bf16 values, or codes with the native kernel.
static bool normed_format_supported(const SpcSlotEncoderWeights *weights) {
    return weights->normed_codes == 0 || (weights->normed_codes == 1 && weights->fp8_normed == 2);
}

// ================================================================================================================
// Input preparation
// ================================================================================================================
namespace prep {

constexpr int THREADS = 256;

// One thread decodes one 16-byte piece: 8 consecutive (padded) features of one slot of one row, and stores it in
// both orders. A piece index counts row-major over [row][slot][piece of the slot], over the rows rounded up to
// whole forward blocks (the rows past row_count are zero in x_by_block); piece_shift is log2 of the pieces per slot.
template <class Value>
__global__ void prepare_x_kernel(SpcObsBlock obs, const Value *__restrict__ rows, int row_count, int piece_shift,
                                 uint16_t *__restrict__ x_by_block, uint16_t *__restrict__ x_by_row) {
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
        if (x_by_row != nullptr) *(uint4 *) (x_by_row + ((((int64_t) flat_slot) << piece_shift) + q) * 8) = values;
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
                           int piece_shift, unsigned x_grid, uint16_t *x_by_block_out, uint16_t *x_by_row_out,
                           int32_t *counts_out) {
    prepare_x_kernel<Value><<<x_grid, THREADS, 0, stream>>>(obs, rows, row_count, piece_shift, x_by_block_out,
                                                            x_by_row_out);
    cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess || counts_out == nullptr) return error;
    const unsigned counts_grid = (unsigned) ((row_count + THREADS - 1) / THREADS);
    prepare_counts_kernel<Value><<<counts_grid, THREADS, 0, stream>>>(obs, rows, row_count, counts_out);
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
    static constexpr int LDW2B = KCHUNK + 16;  // bytes per sW2 row (mode 2: e4m3 codes)
    static constexpr int LDA = D + 8;        // bf16 per sAct row
    static constexpr int LDA8 = D + 16;      // bytes per sA8 row (mode 2)
    static constexpr int X_BYTES = BLOCK_B * LDX * 2;
    static constexpr int W1_BYTES = D * LDX * 2;
    static constexpr int W2_BYTES = FP8_MODE == 2 ? 2 * D * LDW2B : 2 * D * LDW2 * 2;
    static constexpr int ACT_BYTES = BLOCK_B * LDA * 2;
    static constexpr int ACT8_BYTES = FP8_MODE == 2 ? BLOCK_B * LDA8 : 0;
    static constexpr int PARAM_BYTES = 4 * D * 4;
    static constexpr int BYTES = X_BYTES + W1_BYTES + W2_BYTES + ACT_BYTES + ACT8_BYTES + PARAM_BYTES;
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

template <int D, int F_PAD, int STORE, bool RMS, int FP8_MODE>
__global__ void __launch_bounds__(32 * NWARPS_M * (D / WARP_N), 1)
slot_encoder_forward_kernel(SpcSlotInput input, const uint16_t *__restrict__ w1, const float *__restrict__ b1,
                            const float *__restrict__ gamma, const float *__restrict__ beta,
                            const uint16_t *__restrict__ w2, const uint8_t *__restrict__ w2_fp8,
                            const int32_t *__restrict__ w2_fp8_shift, const float *__restrict__ b2,
                            void *__restrict__ normed_out, uint16_t *__restrict__ pooled_out,
                            int64_t pooled_row_stride, uint8_t *__restrict__ argmax_out, int B, int relu_pooled,
                            uint8_t *__restrict__ pooled_mask_out, int64_t pooled_mask_row_bytes,
                            uint32_t *__restrict__ pooled_amax_out) {
    using Smem = ForwardSmem<D, F_PAD, FP8_MODE>;
    constexpr bool FP8 = FP8_MODE != 0;      // the second layer's input is rounded to e4m3
    constexpr bool NATIVE = FP8_MODE == 2;   // ... and multiplied as e4m3 codes
    static_assert(STORE >= 0 && STORE <= 2 && (STORE != 2 || NATIVE), "codes are stored by the native kernel only");
    uint16_t *const normed_values_out = (uint16_t *) normed_out;  // STORE 1
    uint8_t *const normed_codes_out = (uint8_t *) normed_out;     // STORE 2
    constexpr int NWARPS_N = D / WARP_N;
    constexpr int THREADS = 32 * NWARPS_M * NWARPS_N;
    constexpr int LDX = Smem::LDX;
    constexpr int KCHUNK = Smem::KCHUNK;
    constexpr int LDW2 = Smem::LDW2;
    constexpr int LDW2B = Smem::LDW2B;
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
    unsigned char *sW2_bytes = smem_raw + Smem::X_BYTES + Smem::W1_BYTES;        // [2][D][LDW2] bf16 or [2][D][LDW2B]
    uint16_t *sW2 = (uint16_t *) sW2_bytes;
    uint16_t *sAct = (uint16_t *) (sW2_bytes + Smem::W2_BYTES);                  // [BLOCK_B][LDA]
    uint8_t *sA8 = (uint8_t *) sAct + Smem::ACT_BYTES;                           // [BLOCK_B][LDA8] (mode 2)
    float *sGamma = (float *) (sA8 + Smem::ACT8_BYTES);  // [D] each of gamma, beta (unused with RMS), b1, b2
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
    for (int i = tid; i < D; i += THREADS) {
        sGamma[i] = gamma[i];
        if (!RMS) sBeta[i] = beta[i];
        sB1[i] = b1[i];
        sB2[i] = b2[i];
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
            unsigned char *dst = sW2_bytes + stage * D * LDW2B;
            #pragma unroll
            for (int i = 0; i < (D * KCHUNK / 16) / THREADS; i++) {
                int e = tid + i * THREADS;
                int n = e >> 1, q = e & 1;
                cp_async16(smem_u32(dst + n * LDW2B + q * 16), src + n * KCHUNK + q * 16);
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
    issue_w2_chunk(0, 0);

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
    // mode 2: GEMM2's float32 sums are of codes; times 2^(normed's shift + W2's shift) they are mode 1's sums
    const float gemm2_scale = NATIVE ? ldexpf(1.0f, SPC_FP8_NORMED_SHIFT + *w2_fp8_shift) : 1.0f;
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
            int b = b0 + row;
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                int col = 8 * (c + TPR * j);
                uint32_t w[4];
                uint32_t codes[2];  // mode 2: the eight e4m3 codes of these columns
                #pragma unroll
                for (int half = 0; half < 2; half++) {
                    float4 g4 = *(const float4 *) &sGamma[col + half * 4];
                    float n0, n1, n2, n3;
                    if (RMS) {
                        n0 = fmaxf(v[j * 8 + half * 4] * rstd * g4.x, 0.0f);
                        n1 = fmaxf(v[j * 8 + half * 4 + 1] * rstd * g4.y, 0.0f);
                        n2 = fmaxf(v[j * 8 + half * 4 + 2] * rstd * g4.z, 0.0f);
                        n3 = fmaxf(v[j * 8 + half * 4 + 3] * rstd * g4.w, 0.0f);
                    } else {
                        float4 be4 = *(const float4 *) &sBeta[col + half * 4];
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
        for (int chunk = 0; chunk < NCHUNK; chunk++) {
            cp_async_wait<0>();
            __syncthreads();  // this chunk landed for every thread; every warp is done with the other stage
            issue_w2_chunk(chunk + 1 < NCHUNK ? chunk + 1 : 0, (chunk + 1) & 1);
            if constexpr (NATIVE) {
                // one k32 step: both operands hold their 32 inputs contiguously (normed's codes along its row, W2's
                // along each output's row), so the 16-bit ldmatrix (pairs of codes) gives the 8-bit fragments
                const uint32_t stage_base = sW2_base + (chunk & 1) * D * LDW2B;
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
                    int byte = (m & 1) * 16;
                    ldmatrix_x4(bfrag, stage_base + n * LDW2B + byte);
                    #pragma unroll
                    for (int i = 0; i < MT; i++) {
                        mma_fp8_16832<SPC_FP8_E4M3>(acc[i][jj * 2], afrag[i], bfrag[0], bfrag[1]);
                        mma_fp8_16832<SPC_FP8_E4M3>(acc[i][jj * 2 + 1], afrag[i], bfrag[2], bfrag[3]);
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
    // becomes +0; the comparison leaves -0 and NaN as they are); arg-max slots; the largest stored magnitude
    uint32_t largest = 0u;  // bf16 bits of the largest |pooled| this thread stores (pooled_amax_out)
    #pragma unroll
    for (int i = 0; i < MT; i++)
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            int col = wn * WARP_N + j * 8 + (lane & 3) * 2;
            #pragma unroll
            for (int h = 0; h < 2; h++) {
                int row = wm * WARP_M + i * 16 + (lane >> 2) + h * 8;
                int b = b0 + row;
                bool any = my_counts[i * 2 + h] > 0;  // false for the rows past the batch end
                float p0 = any ? rmax[i][j][h * 2] : 0.0f;
                float p1 = any ? rmax[i][j][h * 2 + 1] : 0.0f;
                if (relu_pooled) {
                    p0 = p0 < 0.0f ? 0.0f : p0;
                    p1 = p1 < 0.0f ? 0.0f : p1;
                }
                const uint32_t packed = pack_bf16x2(p0, p1);
                // The ReLU mask byte of this row's columns [j * 8, j * 8 + 8) of the warp's 64: this lane holds two
                // of the eight values (bits (lane & 3) * 2 and + 1), the four lanes with the same row hold the
                // rest. The bits are those of the stored bf16 values, by the rule of spc_relu_mask_bf16. Every
                // lane of the warp takes part in the shuffles, the rows past the batch end too.
                uint32_t mask_byte = 0u;
                if (pooled_mask_out != nullptr) {
                    mask_byte = ((bf16_bits_to_f32(packed & 0xFFFFu) <= 0.0f ? 0u : 1u) |
                                 (bf16_bits_to_f32(packed >> 16) <= 0.0f ? 0u : 2u))
                                << ((lane & 3) * 2);
                    mask_byte |= __shfl_xor_sync(0xffffffffu, mask_byte, 1);
                    mask_byte |= __shfl_xor_sync(0xffffffffu, mask_byte, 2);
                }
                if (b >= B) continue;
                *(uint32_t *) &pooled_out[(int64_t) b * pooled_row_stride + col] = packed;
                largest = max(largest, max(packed & 0x7FFFu, (packed >> 16) & 0x7FFFu));
                if (pooled_mask_out != nullptr && (lane & 3) == 0) {
                    pooled_mask_out[(int64_t) b * pooled_mask_row_bytes + wn * (WARP_N / 8) + j] = (uint8_t) mask_byte;
                }
                if (STORE) {
                    uint32_t a4 = amax[i][j];
                    uint16_t ap = (uint16_t) (((a4 >> (h * 16)) & 0xFFu) | (((a4 >> (h * 16 + 8)) & 0xFFu) << 8));
                    *(uint16_t *) &argmax_out[(int64_t) b * D + col] = ap;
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
                   uint8_t *pooled_mask_out, int64_t pooled_mask_row_bytes, uint32_t *pooled_amax_out) {
    static bool shared_memory_allowed = false;
    constexpr int smem_bytes = ForwardSmem<D, F_PAD, FP8_MODE>::BYTES;
    auto kernel = slot_encoder_forward_kernel<D, F_PAD, STORE, RMS, FP8_MODE>;
    cudaError_t error = allow_shared_memory(kernel, smem_bytes, shared_memory_allowed);
    if (error != cudaSuccess) return error;
    int grid = (row_count + BLOCK_B - 1) / BLOCK_B;
    kernel<<<grid, THREADS<D, F_PAD>, smem_bytes, stream>>>(
        input, weights.w1_padded, weights.b1, weights.gamma, weights.beta, weights.w2_chunked, weights.w2_fp8_chunked,
        weights.w2_fp8_shift, weights.b2, normed_out, pooled_out, pooled_row_stride, argmax_out, row_count,
        weights.relu_pooled, pooled_mask_out, pooled_mask_row_bytes, pooled_amax_out);
    return cudaGetLastError();
}

// The fourteen kernel variants of one shape: LayerNorm or RMSNorm; the second layer's input in bf16, emulated FP8
// or native FP8 (SpcSlotEncoderWeights::fp8_normed 0, 1, 2); no stored activations, their bf16 values, or (native
// only, SpcSlotEncoderWeights::normed_codes) their codes.
template <int D, int F_PAD>
cudaError_t launch_variant(cudaStream_t stream, const SpcSlotEncoderWeights &weights, const SpcSlotInput &input,
                           int row_count, uint16_t *pooled_out, int64_t pooled_row_stride, void *normed_out,
                           uint8_t *argmax_out, uint8_t *pooled_mask_out, int64_t pooled_mask_row_bytes,
                           uint32_t *pooled_amax_out) {
    const int store = normed_out == nullptr ? 0 : weights.normed_codes ? 2 : 1;
    const bool rms = weights.norm == SPC_ENCODER_NORM_RMS;
    const int mode = weights.fp8_normed;
    if (mode < 0 || mode > 2) return cudaErrorInvalidValue;
    if (mode == 2 && (weights.w2_fp8_chunked == nullptr || weights.w2_fp8_shift == nullptr)) return cudaErrorInvalidValue;
    if (!normed_format_supported(&weights)) return cudaErrorInvalidValue;
#define SPC_LAUNCH_FORWARD(STORE, RMS, MODE)                                                                     \
    launch<D, F_PAD, STORE, RMS, MODE>(stream, weights, input, row_count, pooled_out, pooled_row_stride, normed_out, \
                                       argmax_out, pooled_mask_out, pooled_mask_row_bytes, pooled_amax_out)
#define SPC_LAUNCH_FORWARD_MODE(MODE)                                                                              \
    if (store == 1) return rms ? SPC_LAUNCH_FORWARD(1, true, MODE) : SPC_LAUNCH_FORWARD(1, false, MODE);           \
    return rms ? SPC_LAUNCH_FORWARD(0, true, MODE) : SPC_LAUNCH_FORWARD(0, false, MODE)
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

// Row-wise sum over the mma C layout: lane partial over its 16 columns -> 4-lane shuffle -> cross-warp smem.
// vals[i][j][e]; result per (i, h) row in row_sum[i][h]. sRed: [NWARPS_N][TILE_ROWS] floats.
template <int NWARPS_N>
__device__ __forceinline__ void row_reduce_c_layout(const float vals[2][8][4], float row_sum[2][2], float *sRed,
                                                    int wm, int wn, int lane) {
    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            float s = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; j++) s += vals[i][j][h * 2] + vals[i][j][h * 2 + 1];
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
    __syncthreads();
}

constexpr int KCHUNK = 32;  // W2 rows (outputs of the forward) per streamed chunk
constexpr int LDW2B = KCHUNK + 16;  // bytes per sW2 row with native FP8 (codes of W2^T: [D][KCHUNK] per chunk)

// Bytes of one of the two W2 stages: bf16 rows of W2 [KCHUNK][D + 8], or (native FP8) codes of W2^T [D][LDW2B].
template <int D, bool NATIVE>
constexpr int W2_STAGE_BYTES = NATIVE ? D * LDW2B : KCHUNK * (D + 8) * 2;

// RMS: RMSNorm instead of LayerNorm (beta and grad_beta_partial are not touched).
// GRAD_FP8: -1, or (native FP8, gpu_api.h SpcSlotEncoderFp8Gradient) the format the pooled gradient is rounded to at
// load, at the scale of the largest magnitude *grad_amax of the tensor it is part of; the input-gradient product
// grad_encoded @ W2 then multiplies the gradient's codes (sA8, in the place of sA) by those of W2^T (w2t_fp8,
// chunk-major [D/32][D][32], at the scale 2^*w2_fp8_shift) on the FP8 tensor cores: one m16n8k32 where the bf16 path
// does two m16n8k16, which gives the same float32 sums, then both scales. Every other step is the bf16 path's.
template <int D, int F_PAD, bool RMS, int GRAD_FP8>
__global__ void __launch_bounds__(32 * NWARPS_M * (D / WARP_N), 1)
slot_encoder_backward_kernel(SpcSlotInput input, const uint16_t *__restrict__ w1, const float *__restrict__ b1,
                             const float *__restrict__ gamma, const float *__restrict__ beta,
                             const uint16_t *__restrict__ w2, const uint8_t *__restrict__ w2t_fp8,
                             const int32_t *__restrict__ w2_fp8_shift, const uint32_t *__restrict__ grad_amax,
                             const uint8_t *__restrict__ argmax, const uint16_t *__restrict__ grad_pooled,
                             float *__restrict__ grad_w1_partial, float *__restrict__ grad_b2_partial,
                             float *__restrict__ grad_gamma_partial, float *__restrict__ grad_beta_partial,
                             float *__restrict__ grad_b1_partial, int B, int64_t stride_grad_row, int rows_per_block) {
    constexpr bool NATIVE = GRAD_FP8 >= 0;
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
    static_assert(LDX % 8 == 0, "sX rows start on 16-byte boundaries (cp.async)");
    static_assert(TILE_ROWS * LDA8 <= TILE_ROWS * LDA * 2, "the gradient's codes fit where its bf16 values would be");
    static_assert(!NATIVE || (D * KCHUNK / 16) % THREADS == 0, "a W2 chunk of codes is a whole number of copies per thread");
    const int S = input.slot_count;
    const int64_t total_rows = (int64_t) B * S;

    extern __shared__ __align__(16) unsigned char smem_raw[];
    uint16_t *sX = (uint16_t *) smem_raw;            // [TILE_ROWS][LDX]
    uint16_t *sW1 = sX + TILE_ROWS * LDX;            // [D][F_PAD]
    unsigned char *sW2_bytes = (unsigned char *) (sW1 + D * F_PAD);  // [2] stages of STAGE_BYTES
    uint16_t *sW2 = (uint16_t *) sW2_bytes;          // [2][KCHUNK][LDW2] (bf16 path)
    uint16_t *sA = (uint16_t *) (sW2_bytes + 2 * STAGE_BYTES);  // [TILE_ROWS][LDA]
    uint8_t *sA8 = (uint8_t *) sA;                   // native: the gradient's codes [TILE_ROWS][LDA8] until GEMM3 is done
    float *sRed = (float *) (sA + TILE_ROWS * LDA);  // [NWARPS_N][TILE_ROWS]
    float *sCol = sRed + NWARPS_N * TILE_ROWS;       // [NWARPS_M * 8][D] column partial scratch
    float *sGamma = sCol + F_PAD * D;                // [D] each of gamma, beta, b1
    float *sBeta = sGamma + D;
    float *sB1 = sBeta + D;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm = warp / NWARPS_N;
    const int wn = warp % NWARPS_N;

    for (int i = tid; i < D * (F_PAD / 8); i += THREADS) {
        int n = i / (F_PAD / 8), q = i % (F_PAD / 8);
        *(uint4 *) &sW1[n * F_PAD + q * 8] = *(const uint4 *) &w1[n * F_PAD + q * 8];
    }
    for (int i = tid; i < D; i += THREADS) {
        sGamma[i] = gamma[i];
        if (!RMS) sBeta[i] = beta[i];
        sB1[i] = b1[i];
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
                cp_async16(smem_u32(dst + n * LDW2B + q * 16), src + n * KCHUNK + q * 16);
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
    issue_w2_chunk(0, 0);
    issue_w2_chunk(1, 1);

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
    if constexpr (NATIVE) {
        grad_scale = fp8_tensor_scale(*grad_amax, GRAD_FP8);
        gemm3_scale = ldexpf(1.0f, grad_scale.shift + *w2_fp8_shift);
    }
    const int64_t block_row0 = (int64_t) blockIdx.x * rows_per_block;
    // (batch row, slot) of the tile's first row; the added half makes the float reciprocal division exact
    uint32_t tile_b = (uint32_t) (block_row0 / S);
    uint32_t tile_s = (uint32_t) (block_row0 - (int64_t) tile_b * S);
    const float inv_s = 1.0f / (float) S;
    const float half_inv_s = 0.5f * inv_s;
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
                cp_async16(smem_u32(&sX[r * LDX + q * 8]), input.x_by_row + row * F_PAD + q * 8);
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
                    if constexpr (NATIVE) {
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
                ldmatrix_x4(bfrag, sW1_base + (n * F_PAD + k) * 2);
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
                    int byte = (m & 1) * 16;
                    ldmatrix_x4(bfrag, stage_base + n * LDW2B + byte);
                    #pragma unroll
                    for (int i = 0; i < 2; i++) {
                        mma_fp8_16832<GRAD_FP8>(gnr[i][jj * 2], afrag[i], bfrag[0], bfrag[1]);
                        mma_fp8_16832<GRAD_FP8>(gnr[i][jj * 2 + 1], afrag[i], bfrag[2], bfrag[3]);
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
            row_reduce_c_layout<NWARPS_N>(pre, row_sum, sRed, wm, wn, lane);
            #pragma unroll
            for (int i = 0; i < 2; i++)
                #pragma unroll
                for (int h = 0; h < 2; h++) mean[i][h] = row_sum[i][h] / (float) D;
        }
        float sq[2][8][4];
        #pragma unroll
        for (int i = 0; i < 2; i++)
            #pragma unroll
            for (int j = 0; j < 8; j++)
                #pragma unroll
                for (int e = 0; e < 4; e++) {
                    float c = RMS ? pre[i][j][e] : pre[i][j][e] - mean[i][e >> 1];
                    pre[i][j][e] = c;  // centered (LayerNorm) or as it is (RMSNorm)
                    sq[i][j][e] = c * c;
                }
        row_reduce_c_layout<NWARPS_N>(sq, row_sum, sRed, wm, wn, lane);
        float rstd[2][2];
        #pragma unroll
        for (int i = 0; i < 2; i++)
            #pragma unroll
            for (int h = 0; h < 2; h++) rstd[i][h] = rsqrtf(row_sum[i][h] / (float) D + 1e-5f);
        // pre -> normalized; gnr -> grad_scaled (= grad_normed * gamma); sq -> grad_scaled * normalized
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
                    sq[i][j][e] = grad_scaled * normalized;
                }
            }
        float mean_grad[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}}, mean_grad_normalized[2][2];
        if (!RMS) {
            row_reduce_c_layout<NWARPS_N>(gnr, row_sum, sRed, wm, wn, lane);
            #pragma unroll
            for (int i = 0; i < 2; i++)
                #pragma unroll
                for (int h = 0; h < 2; h++) mean_grad[i][h] = row_sum[i][h] / (float) D;
        }
        row_reduce_c_layout<NWARPS_N>(sq, row_sum, sRed, wm, wn, lane);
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
template <int D, int F_PAD, bool NATIVE>
constexpr int SMEM_BYTES = (TILE_ROWS * (F_PAD + 8) + D * F_PAD + TILE_ROWS * (D + 8)) * 2 + 2 * W2_STAGE_BYTES<D, NATIVE> +
                           ((D / WARP_N) * TILE_ROWS + COLUMN_SCRATCH_ROWS<D, F_PAD> * D + 3 * D) * 4;
static_assert(SMEM_BYTES<256, 16, false> <= 101376 && SMEM_BYTES<256, 16, true> <= 101376 &&
                  SMEM_BYTES<128, 32, false> <= 101376 && SMEM_BYTES<128, 32, true> <= 101376,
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
constexpr int FEATURES_PER_THREAD = 8;
constexpr int INPUTS_PER_THREAD = 8;
constexpr int ROW_BLOCKS_PER_SM = 2;
constexpr int MIN_ROWS_PER_BLOCK = 16;

// 8 stored inputs of one slot: 8 bf16 values, or 8 e4m3 codes (SpcSlotEncoderWeights::normed_codes)
template <bool CODES>
struct StoredInputs {
    using Word = uint4;
};
template <>
struct StoredInputs<true> {
    using Word = uint2;
};

// grad_w2[n][k] = sum_b grad_pooled[b][n] * normed[b, argmax[b][n]][k]; a thread owns 8 features n x 8 inputs k.
// CODES: normed holds e4m3 codes, each standing for its value times 2^SPC_FP8_NORMED_SHIFT. That power of two moves
// onto the gradient, exactly (a bf16 value times 2^-3 is a float32 value, subnormals included, and no float flushes
// to zero here), so every fused product and every sum is the one the bf16 values give, bit for bit.
// GRAD_FP8 (native FP8, as in the main kernel): the pooled gradient is rounded at load to that format at the scale
// of *grad_amax, as spc_fp8_round_bf16_with_amax rounds it.
template <int D, bool CODES, int GRAD_FP8>
__global__ void __launch_bounds__(D, 2)
slot_encoder_w2_kernel(SpcSlotInput input, const void *__restrict__ normed, const uint8_t *__restrict__ argmax,
                       const uint16_t *__restrict__ grad_pooled, const uint32_t *__restrict__ grad_amax,
                       float *__restrict__ grad_w2_partial, int B, int64_t stride_grad_row, int rows_per_block) {
    constexpr int INPUT_GROUPS = D / INPUTS_PER_THREAD;
    constexpr int FEATURE_RANGES = D / FEATURES_PER_BLOCK;
    using Word = typename StoredInputs<CODES>::Word;
    constexpr int64_t VALUE_BYTES = CODES ? 1 : 2;
    const int S = input.slot_count;
    const int tid = threadIdx.x;
    const int row_block = blockIdx.x / FEATURE_RANGES;
    const int n0 = (blockIdx.x % FEATURE_RANGES) * FEATURES_PER_BLOCK + (tid / INPUT_GROUPS) * FEATURES_PER_THREAD;
    const int k0 = (tid % INPUT_GROUPS) * INPUTS_PER_THREAD;
    const int b_start = row_block * rows_per_block;
    const int b_end = min(B, b_start + rows_per_block);
    const float grad_scale = CODES ? fp8_scale(SPC_FP8_NORMED_SHIFT).from_format : 1.0f;
    Fp8TensorScale grad_rounding{};
    if constexpr (GRAD_FP8 >= 0) grad_rounding = fp8_tensor_scale(*grad_amax, GRAD_FP8);

    float acc[FEATURES_PER_THREAD][INPUTS_PER_THREAD];
    #pragma unroll
    for (int i = 0; i < FEATURES_PER_THREAD; i++)
        #pragma unroll
        for (int j = 0; j < INPUTS_PER_THREAD; j++) acc[i][j] = 0.0f;

    uint2 winners_next = *(const uint2 *) &argmax[(int64_t) b_start * D + n0];
    uint4 grads_next = *(const uint4 *) &grad_pooled[(int64_t) b_start * stride_grad_row + n0];
    int valid_next = input_valid_count(input, b_start);
    for (int b = b_start; b < b_end; b++) {
        const uint32_t winners[2] = {winners_next.x, winners_next.y};
        const uint32_t grads[4] = {grads_next.x, grads_next.y, grads_next.z, grads_next.w};
        const int valid_count = valid_next;
        // the stored inputs of row b, slot 0, input k0 (one byte per code, two per bf16 value)
        const unsigned char *row_base = (const unsigned char *) normed + ((int64_t) b * S * D + k0) * VALUE_BYTES;
        Word acts[FEATURES_PER_THREAD];
        #pragma unroll
        for (int i = 0; i < FEATURES_PER_THREAD; i++) {
            uint32_t slot = (winners[i >> 2] >> (8 * (i & 3))) & 0xFFu;
            acts[i] = *(const Word *) (row_base + (int64_t) slot * D * VALUE_BYTES);
        }
        if (b + 1 < b_end) {
            winners_next = *(const uint2 *) &argmax[(int64_t) (b + 1) * D + n0];
            grads_next = *(const uint4 *) &grad_pooled[(int64_t) (b + 1) * stride_grad_row + n0];
            valid_next = input_valid_count(input, b + 1);
        }
        float grad_values[FEATURES_PER_THREAD];  // of this thread's features (native: rounded as the tensor is)
        #pragma unroll
        for (int i = 0; i < FEATURES_PER_THREAD; i++) grad_values[i] = __uint_as_float((grads[i >> 1] >> (16 * (i & 1))) << 16);
        if constexpr (GRAD_FP8 >= 0) {
            if (!grad_rounding.not_finite) {
                #pragma unroll
                for (int i = 0; i < FEATURES_PER_THREAD; i += 2) {
                    fp8x2_codes_and_values<GRAD_FP8>(grad_values[i], grad_values[i + 1], grad_rounding.scale,
                                                     grad_values[i], grad_values[i + 1]);
                }
            }
        }
        #pragma unroll
        for (int i = 0; i < FEATURES_PER_THREAD; i++) {
            int slot = (int) ((winners[i >> 2] >> (8 * (i & 3))) & 0xFFu);
            // a row without valid slots carries no gradient: masked by bits so sm_120 emits no branch
            uint32_t keep = (uint32_t) ((slot - valid_count) >> 31);
            float grad = __uint_as_float(__float_as_uint(grad_values[i]) & keep);
            if constexpr (CODES) {
                const float scaled_grad = grad * grad_scale;
                float values[8];
                e4m3x4_to_f32(acts[i].x, values);
                e4m3x4_to_f32(acts[i].y, values + 4);
                #pragma unroll
                for (int t = 0; t < 8; t++) acc[i][t] += scaled_grad * values[t];
            } else {
                const uint32_t words[4] = {acts[i].x, acts[i].y, acts[i].z, acts[i].w};
                #pragma unroll
                for (int t = 0; t < 4; t++) {
                    acc[i][t * 2] += grad * __uint_as_float(words[t] << 16);
                    acc[i][t * 2 + 1] += grad * __uint_as_float(words[t] & 0xFFFF0000u);
                }
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < FEATURES_PER_THREAD; i++) {
        float *dst = grad_w2_partial + ((int64_t) row_block * D + n0 + i) * D + k0;
        *(float4 *) dst = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
        *(float4 *) (dst + 4) = make_float4(acc[i][4], acc[i][5], acc[i][6], acc[i][7]);
    }
}

int rows_per_block(int row_count, int sm_count) {
    int target_blocks = ROW_BLOCKS_PER_SM * sm_count;
    int per_block = (row_count + target_blocks - 1) / target_blocks;
    return per_block < MIN_ROWS_PER_BLOCK ? MIN_ROWS_PER_BLOCK : per_block;
}

}  // namespace w2grad

// GRAD_FP8: -1 (bf16) or the format of a native FP8 gradient (SpcSlotEncoderFp8Gradient; grad_amax its amax word).
template <int D, int F_PAD, bool RMS, int GRAD_FP8>
static cudaError_t launch_backward(cudaStream_t stream, const SpcSlotEncoderWeights &weights, const SpcSlotInput &input,
                                   int row_count, const uint16_t *grad_pooled, int64_t grad_row_stride,
                                   const uint32_t *grad_amax, const uint8_t *argmax, const SpcSlotEncoderScratch &scratch,
                                   int sm_count, int *block_count_out) {
    static bool shared_memory_allowed = false;
    constexpr int smem_bytes = bwd::SMEM_BYTES<D, F_PAD, (GRAD_FP8 >= 0)>;
    auto kernel = bwd::slot_encoder_backward_kernel<D, F_PAD, RMS, GRAD_FP8>;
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
        weights.w2_fp8_shift, grad_amax, argmax, grad_pooled, scratch.w1_partial, vec, vec + vec_stride,
        vec + 2 * vec_stride, vec + 3 * vec_stride, row_count, grad_row_stride, rows_per_block);
    *block_count_out = blocks;
    return cudaGetLastError();
}

// The six variants of one shape: LayerNorm or RMSNorm, and a bf16 or native FP8 (e4m3 or e5m2) gradient.
template <int D, int F_PAD>
static cudaError_t launch_backward_variant(cudaStream_t stream, const SpcSlotEncoderWeights &weights,
                                           const SpcSlotInput &input, int row_count, const uint16_t *grad_pooled,
                                           int64_t grad_row_stride, const SpcSlotEncoderFp8Gradient *fp8_gradient,
                                           const uint8_t *argmax, const SpcSlotEncoderScratch &scratch, int sm_count,
                                           int *block_count_out) {
    const bool rms = weights.norm == SPC_ENCODER_NORM_RMS;
    const int format = fp8_gradient == nullptr ? -1 : fp8_gradient->format;
    const uint32_t *amax = fp8_gradient == nullptr ? nullptr : fp8_gradient->amax_bits;
#define SPC_LAUNCH_BACKWARD(RMS, FORMAT)                                                                           \
    launch_backward<D, F_PAD, RMS, FORMAT>(stream, weights, input, row_count, grad_pooled, grad_row_stride, amax,    \
                                           argmax, scratch, sm_count, block_count_out)
    if (format == SPC_FP8_E5M2) return rms ? SPC_LAUNCH_BACKWARD(true, SPC_FP8_E5M2) : SPC_LAUNCH_BACKWARD(false, SPC_FP8_E5M2);
    if (format == SPC_FP8_E4M3) return rms ? SPC_LAUNCH_BACKWARD(true, SPC_FP8_E4M3) : SPC_LAUNCH_BACKWARD(false, SPC_FP8_E4M3);
    return rms ? SPC_LAUNCH_BACKWARD(true, -1) : SPC_LAUNCH_BACKWARD(false, -1);
#undef SPC_LAUNCH_BACKWARD
}

// The six variants of the W2 kernel of one width: stored bf16 values or codes, and a bf16 or native FP8 gradient.
template <int D>
static cudaError_t launch_w2(cudaStream_t stream, const SpcSlotEncoderWeights &weights, const SpcSlotInput &input,
                             int row_count, const void *normed, const uint8_t *argmax, const uint16_t *grad_pooled,
                             int64_t grad_row_stride, const SpcSlotEncoderFp8Gradient *fp8_gradient,
                             const SpcSlotEncoderScratch &scratch, int sm_count, int *row_block_count_out) {
    int rows_per_block = w2grad::rows_per_block(row_count, sm_count);
    int row_blocks = (row_count + rows_per_block - 1) / rows_per_block;
    if (row_blocks + column_reduce_scratch_rows(row_blocks) > scratch.w2_block_capacity) return cudaErrorInvalidValue;
    int grid = row_blocks * (D / w2grad::FEATURES_PER_BLOCK);
    const int format = fp8_gradient == nullptr ? -1 : fp8_gradient->format;
    const uint32_t *amax = fp8_gradient == nullptr ? nullptr : fp8_gradient->amax_bits;
#define SPC_LAUNCH_W2(CODES, FORMAT)                                                                               \
    w2grad::slot_encoder_w2_kernel<D, CODES, FORMAT><<<grid, D, 0, stream>>>(                                     \
        input, normed, argmax, grad_pooled, amax, scratch.w2_partial, row_count, grad_row_stride, rows_per_block)
    const bool codes = weights.normed_codes != 0;
    if (format == SPC_FP8_E5M2) {
        if (codes) SPC_LAUNCH_W2(true, SPC_FP8_E5M2); else SPC_LAUNCH_W2(false, SPC_FP8_E5M2);
    } else if (format == SPC_FP8_E4M3) {
        if (codes) SPC_LAUNCH_W2(true, SPC_FP8_E4M3); else SPC_LAUNCH_W2(false, SPC_FP8_E4M3);
    } else {
        if (codes) SPC_LAUNCH_W2(true, -1); else SPC_LAUNCH_W2(false, -1);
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

extern "C" int spc_slot_encoder_prepare_input(spc_stream_t stream, const SpcObsBlock *obs, int32_t row_count,
                                              int32_t feature_pad, uint16_t *x_by_block_out, uint16_t *x_by_row_out,
                                              int32_t *counts_out) {
    if (row_count <= 0 || obs->slot_count < 1 || obs->slot_count > 255 || (feature_pad != 16 && feature_pad != 32) ||
        obs->feature_count > feature_pad || x_by_block_out == nullptr || ((uintptr_t) x_by_block_out & 15u) != 0 ||
        ((uintptr_t) x_by_row_out & 15u) != 0 || (counts_out != nullptr) != (obs->count_column >= 0)) {
        return cudaErrorInvalidValue;
    }
    const int piece_shift = feature_pad == 32 ? 2 : 1;
    const int64_t pieces = (spc_slot_input_block_rows(row_count) * obs->slot_count) << piece_shift;
    if (pieces > INT32_MAX) return cudaErrorInvalidValue;  // the kernel indexes pieces with 32 bits
    const unsigned x_grid = (unsigned) ((pieces + prep::THREADS - 1) / prep::THREADS);
    if (obs->rows_f32 != nullptr) {
        return prep::launch_prepare(stream, *obs, obs->rows_f32, row_count, piece_shift, x_grid, x_by_block_out,
                                    x_by_row_out, counts_out);
    }
    if (obs->rows == nullptr) return cudaErrorInvalidValue;
    return prep::launch_prepare(stream, *obs, obs->rows, row_count, piece_shift, x_grid, x_by_block_out, x_by_row_out,
                                counts_out);
}

extern "C" int spc_slot_encoder_forward_with_mask(spc_stream_t stream, const SpcSlotEncoderWeights *weights,
                                                  const SpcSlotInput *input, int32_t row_count, uint16_t *pooled_out,
                                                  int64_t pooled_row_stride, void *normed_out,
                                                  uint8_t *argmax_out, uint8_t *pooled_mask_out,
                                                  int64_t pooled_mask_row_bytes, uint32_t *pooled_amax_out) {
    if (row_count <= 0 || input->x_by_block == nullptr || input->slot_count < 1 || input->slot_count > 255 ||
        input->feature_pad != weights->feature_pad || input->feature_count > weights->feature_pad ||
        (normed_out == nullptr) != (argmax_out == nullptr) || !norm_supported(weights)) {
        return cudaErrorInvalidValue;
    }
    // a mask is the mask of the pooled ReLU, and a mask row must hold the encoder's D / 8 bytes
    if (pooled_mask_out != nullptr && (!weights->relu_pooled || pooled_mask_row_bytes < weights->width / 8)) {
        return cudaErrorInvalidValue;
    }
#define SPC_DISPATCH(D, F_PAD)                                                                                     \
    if (weights->width == D && weights->feature_pad == F_PAD) {                                                    \
        return fwd::launch_variant<D, F_PAD>(stream, *weights, *input, row_count, pooled_out, pooled_row_stride,     \
                                             normed_out, argmax_out, pooled_mask_out, pooled_mask_row_bytes,       \
                                             pooled_amax_out);                                                     \
    }
    SPC_FOR_EACH_SLOT_ENCODER_SHAPE(SPC_DISPATCH)
#undef SPC_DISPATCH
    return cudaErrorInvalidValue;
}

extern "C" int spc_slot_encoder_forward(spc_stream_t stream, const SpcSlotEncoderWeights *weights,
                                        const SpcSlotInput *input, int32_t row_count, uint16_t *pooled_out,
                                        int64_t pooled_row_stride, void *normed_out, uint8_t *argmax_out) {
    return spc_slot_encoder_forward_with_mask(stream, weights, input, row_count, pooled_out, pooled_row_stride,
                                              normed_out, argmax_out, nullptr, 0, nullptr);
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
    return row_count > 0 && input->x_by_row != nullptr && input->slot_count >= 1 && input->slot_count <= 255 &&
           input->feature_pad == weights->feature_pad && input->feature_count <= weights->feature_pad &&
           norm_supported(weights) && normed_format_supported(weights);
}

// A native FP8 gradient (or none): a format, its amax word, and the native encoder whose W2^T codes it multiplies.
static bool fp8_gradient_supported(const SpcSlotEncoderWeights *weights, const SpcSlotEncoderFp8Gradient *fp8_gradient) {
    if (fp8_gradient == nullptr) return true;
    return (fp8_gradient->format == SPC_FP8_E4M3 || fp8_gradient->format == SPC_FP8_E5M2) &&
           fp8_gradient->amax_bits != nullptr && weights->fp8_normed == 2 && weights->w2t_fp8_chunked != nullptr &&
           weights->w2_fp8_shift != nullptr;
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
