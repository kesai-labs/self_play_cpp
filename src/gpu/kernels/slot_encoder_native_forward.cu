// Native FP8 forward pass of the 256-wide slot encoders with RMSNorm: the second kernel for that case (the first is
// fwd::slot_encoder_forward_kernel in slot_encoder.cu, which every other shape and mode uses).
// spc_slot_encoder_forward_with_mask picks this one where it exists (native_fwd::supported) unless
// SpcSlotEncoderWeights::kernel asks for the first.
//
// Design:
//   - Persistent blocks of GROUPS independent groups of 4 warps (warp w owns outputs [64 w, 64 w + 64)), with W2
//     resident in 64 KiB of shared memory.
//   - Valid-slot GEMM2 packing (100% bit-for-bit identical to slot_encoder.cu):
//     * STORE == 0 (inference, GROUPS = 3): skips invalid slots completely (Layer 1, RMSNorm, and Layer 2). Each group
//       packs only valid (row, slot) pairs of its 16-row work item into dense 16-row tiles via 16-lane warp ballot,
//       runs GEMM1 + RMSNorm + GEMM2, and routes bf16 outputs via per-warp sWarpOut (overlaid on sAct) into register
//       rmax in ascending slot order.
//     * STORE == 2 (training, GROUPS = 2): computes Layer 1 + RMSNorm on all slots to store bit-exact normed_codes_out,
//       but buffers only valid rows (slot < valid_count, via 1-instruction warp ballot) into a dedicated 16-row
//       sValidA buffer (LDA8 = 272 B, bank-conflict-free). GEMM2 (normed @ W2^T, ~94% of forward FLOPs) fires only
//       when 16 valid rows fill sValidA (plus one optional flush per item), cutting GEMM2 work in half on ~50%-valid
//       slots while routing bf16 outputs via sWarpOut (overlaid on free sAct) into register rmax/amax in exact
//       ascending slot order.
#include "gpu/kernels/fp8_common.cuh"
#include "gpu/kernels/kernel_common.cuh"
#include "gpu/kernels/slot_encoder_common.cuh"

namespace native_fwd {

namespace {

constexpr int D = 256;                        // encoder width
constexpr int F_PAD = 16;                     // padded features of the first layer
constexpr int ITEM_ROWS = 16;                 // batch rows of a work item (one m16 block)
constexpr int BLOCK_B = SPC_SLOT_INPUT_BLOCK_ROWS;  // the batch-row blocks of SpcSlotInput::x_by_block
static_assert(BLOCK_B % ITEM_ROWS == 0, "a work item is one part of an input block");
constexpr int GROUP_WARPS = D / 64;
constexpr int GROUP_THREADS = 32 * GROUP_WARPS;
constexpr int KCHUNK = 32;                    // inputs per k32 step of the second layer
constexpr int NCHUNK = D / KCHUNK;
constexpr int TPR = D / 32;                   // norm threads per row (32 columns each), as in the first kernel
static_assert(ITEM_ROWS * TPR == GROUP_THREADS, "one norm pass covers the tile");
constexpr int LDX = F_PAD + 8;                // bf16 per sX row (the first kernel's padding)
constexpr int LDA = D + 8;                    // bf16 per sAct row (rows 528 bytes apart)
constexpr int ROW_BYTES = LDA * 2;            // 528 B
constexpr int VALID_LDA8 = D + 16;            // 272 B per row of sValidA (bank-conflict-free ldmatrix_x4)
constexpr int WARP_OUT_STRIDE = 33;           // uint32_t bf16x2 pairs per row of sWarpOut (gcd(33, 32) = 1)
static_assert(GROUP_WARPS * ITEM_ROWS * WARP_OUT_STRIDE * 4 == ITEM_ROWS * ROW_BYTES,
              "per-warp bf16x2 scatter buffer fits exactly inside sAct");

template <int STORE>
constexpr int GROUPS_FOR = STORE == 0 ? 3 : 2;

template <int STORE>
struct ForwardLayout {
    static constexpr int GROUPS = GROUPS_FOR<STORE>;
    static constexpr int THREADS = GROUPS * GROUP_THREADS;
    static constexpr int W2_BYTES = D * D;
    static constexpr int PARAM_BYTES = 3 * D * 4;
    static constexpr int ACT_BYTES = ITEM_ROWS * ROW_BYTES;  // 8448 B (sAct / sWarpOut)
    static constexpr int VALID_A_BYTES = STORE == 2 ? ITEM_ROWS * VALID_LDA8 : 0;  // 4352 B for STORE == 2
    static constexpr int X_BYTES = ITEM_ROWS * LDX * 2;  // 768 B
    // STORE == 0: sOwnerR[2][16] (32) + sOwnerS[2][16] (32) = 64 B
    // STORE == 2: sOwnerR[16] (16) + sOwnerS[16] (16) = 32 B
    static constexpr int META_BYTES = STORE == 0 ? 64 : 32;
    static constexpr int GROUP_ACT = 0;
    static constexpr int GROUP_VALID_A = GROUP_ACT + ACT_BYTES;
    static constexpr int GROUP_X = GROUP_VALID_A + VALID_A_BYTES;
    static constexpr int GROUP_META = GROUP_X + 2 * X_BYTES;
    static constexpr int GROUP_BYTES = GROUP_META + META_BYTES;
    static constexpr int SMEM_BYTES = W2_BYTES + PARAM_BYTES + GROUPS * GROUP_BYTES;
    static_assert(GROUP_BYTES % 16 == 0 && ROW_BYTES % 16 == 0, "16-byte alignment");
    static_assert(SMEM_BYTES <= 101376, "within the 99 KiB of shared memory a block may have on sm_120");
};

__device__ __forceinline__ void group_barrier(int group) {
    asm volatile("bar.sync %0, %1;" ::"r"(group + 1), "n"(GROUP_THREADS) : "memory");
}
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_group 0;" ::: "memory"); }

// Returns a 4-bit mask of which bytes in `word` equal `byte_splat` (= target * 0x01010101u).
__device__ __forceinline__ uint32_t bytes_eq_4bit(uint32_t word, uint32_t byte_splat) {
    const uint32_t x = word ^ byte_splat;
    const uint32_t eq = ~(((x & 0x7F7F7F7Fu) + 0x7F7F7F7Fu) | x) & 0x80808080u;
    // Bit 7 of byte k -> bit 28+k via multiply-shift: (eq>>7) has bits at 0,8,16,24; * 0x10204080 -> bits 28..31
    return ((eq >> 7) * 0x10204080u) >> 28;
}

// STORE: 0 nothing stored (inference), 2 the e4m3 codes of the normalized activations and the arg-max slots.
template <int STORE>
__global__ void __launch_bounds__(ForwardLayout<STORE>::THREADS, 1)
forward_kernel(SpcSlotInput input, const uint16_t *__restrict__ w1, const float *__restrict__ b1,
               const float *__restrict__ gamma, const uint8_t *__restrict__ w2_fp8,
               const int32_t *__restrict__ w2_fp8_shift, const float *__restrict__ b2,
               uint8_t *__restrict__ normed_codes_out, uint16_t *__restrict__ pooled_out, int64_t pooled_row_stride,
               uint8_t *__restrict__ argmax_out, int B, int relu_pooled, uint8_t *__restrict__ pooled_mask_out,
               int64_t pooled_mask_row_bytes, uint32_t *__restrict__ pooled_amax_out, SpcPooledCodes pooled_codes,
               int item_count) {
    static_assert(STORE == 0 || STORE == 2, "nothing or codes");
    using L = ForwardLayout<STORE>;
    constexpr int GROUPS = L::GROUPS;
    constexpr int THREADS = L::THREADS;
    const int S = input.slot_count;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    unsigned char *sW2 = smem_raw;
    float *sGamma = (float *) (smem_raw + L::W2_BYTES);
    float *sB1 = sGamma + D;
    float *sB2 = sB1 + D;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int group = tid / GROUP_THREADS;
    const int gtid = tid % GROUP_THREADS;
    const int wn = gtid / 32;
    const int g = lane >> 2, t = lane & 3;
    unsigned char *group_smem = smem_raw + L::W2_BYTES + L::PARAM_BYTES + group * L::GROUP_BYTES;
    uint16_t *sAct = (uint16_t *) (group_smem + L::GROUP_ACT);
    uint32_t *sWarpOut = (uint32_t *) ((unsigned char *) sAct + wn * ITEM_ROWS * WARP_OUT_STRIDE * 4);
    unsigned char *sValidA = group_smem + L::GROUP_VALID_A;
    uint8_t *sOwnerR0 = group_smem + L::GROUP_META;
    uint8_t *sOwnerS0 = sOwnerR0 + (STORE == 0 ? 2 * ITEM_ROWS : ITEM_ROWS);
    const uint32_t sAct_base = smem_u32(sAct);
    const uint32_t sValidA_base = smem_u32(sValidA);
    const uint32_t sW2_base = smem_u32(sW2);

    const int share = item_count / (int) gridDim.x, extra = item_count % (int) gridDim.x;
    const int block_item_begin = (int) blockIdx.x * share + ((int) blockIdx.x < extra ? (int) blockIdx.x : extra);
    const int block_item_end = block_item_begin + share + ((int) blockIdx.x < extra ? 1 : 0);
    const int block_items = block_item_end - block_item_begin;
    const int group_items = (block_items - group + GROUPS - 1) / GROUPS;

    // ---- once per block: W2's codes, the vectors, W1's fragments
    for (int piece = tid; piece < L::W2_BYTES / 16; piece += THREADS) {
        const int chunk = piece / (D * 2), n = (piece / 2) % D, half = piece % 2;
        cp_async16(smem_u32(sW2 + chunk * D * KCHUNK + w2_code_offset(n, half)), w2_fp8 + (int64_t) piece * 16);
    }
    for (int i = tid; i < D; i += THREADS) {
        const int column_group = i / 8, k = i % 8;
        sGamma[((column_group / TPR * 2 + k / 4) * TPR + column_group % TPR) * 4 + k % 4] = gamma[i];
        sB1[i] = b1[i];
        sB2[i] = b2[i];
    }
    uint32_t w1_fragment[8][2];
    {
        const uint32_t *w1_words = (const uint32_t *) w1;
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            const int n = 64 * wn + 8 * j + g;
            w1_fragment[j][0] = w1_words[n * (F_PAD / 2) + t];
            w1_fragment[j][1] = w1_words[n * (F_PAD / 2) + 4 + t];
        }
    }
    const float gemm2_scale = ldexpf(1.0f, SPC_FP8_NORMED_SHIFT + *w2_fp8_shift);
    const Fp8Scale normed_scale = fp8_scale(SPC_FP8_NORMED_SHIFT);

    auto issue_x_slot = [&](int item, int slot, int dst_parity) {
        if (gtid < ITEM_ROWS * (F_PAD / 8)) {
            const int r = gtid / (F_PAD / 8), q = gtid % (F_PAD / 8);
            const uint16_t *src = input.x_by_block +
                                  (((int64_t) (item / (BLOCK_B / ITEM_ROWS)) * S + slot) * BLOCK_B +
                                   (item % (BLOCK_B / ITEM_ROWS)) * ITEM_ROWS + r) * F_PAD + q * 8;
            cp_async16(smem_u32(group_smem + L::GROUP_X + dst_parity * L::X_BYTES + (r * LDX + q * 8) * 2), src);
        }
        cp_async_commit();
    };

    int item = block_item_begin + group;
    if constexpr (STORE == 2) {
        if (item < block_item_end) issue_x_slot(item, 0, 0);
    } else {
        cp_async_commit();
    }
    cp_async_wait_all();
    __syncthreads();  // W2's codes, vectors, and (for STORE==2) first x tile are in place

    const bool mask_vec_ok = pooled_mask_out != nullptr &&
                             (((uintptr_t) pooled_mask_out | (uintptr_t) pooled_mask_row_bytes) & 3u) == 0;
    int parity = 0;
    uint32_t largest = 0u;
    const Fp8Scale codes_scale = pooled_codes.codes != nullptr ? fp8_scale(pooled_codes.shift[1]) : Fp8Scale{};
    const int nvfp4_shift = pooled_codes.nvfp4_codes != nullptr ? pooled_codes.nvfp4_shift[1] : 0;
    const Fp8Scale nvfp4_scale = nvfp4_tensor_scale(nvfp4_shift);

    // Run GEMM2 on `src_base` (stride `src_row_bytes`), then scatter-reduce bf16 outputs into rmax/amax via sWarpOut.
    auto run_gemm2_and_reduce = [&](uint32_t src_base, int src_row_bytes, const uint8_t *owner_r,
                                    const uint8_t *owner_s, float (&rmax)[8][4], uint32_t (&amax)[8]) {
        float acc[8][4];
        #pragma unroll
        for (int j = 0; j < 8; j++)
            #pragma unroll
            for (int e = 0; e < 4; e++) acc[j][e] = 0.0f;
        #pragma unroll
        for (int chunk = 0; chunk < NCHUNK; chunk++) {
            uint32_t a[4];
            ldmatrix_x4(a, src_base + (lane & 15) * src_row_bytes + chunk * KCHUNK + (lane >> 4) * 16);
            const uint32_t chunk_base = sW2_base + chunk * D * KCHUNK;
            #pragma unroll
            for (int jj = 0; jj < 4; jj++) {
                uint32_t b[4];
                const int m = lane >> 3, r = lane & 7;
                const int n = 64 * wn + 16 * jj + (m >> 1) * 8 + r;
                ldmatrix_x4(b, chunk_base + w2_code_offset(n, m & 1));
                mma_fp8_16832<SPC_FP8_E4M3>(acc[2 * jj], a, b[0], b[1]);
                mma_fp8_16832<SPC_FP8_E4M3>(acc[2 * jj + 1], a, b[2], b[3]);
            }
        }
        // The rows' owners, as one 16-byte load. Inference (STORE == 0) reads them in front of the barrier: the list
        // is one of two that the group's first warp fills in turn (fill_next_owners), and it fills this one again,
        // as the tile after next's, as soon as it is behind this barrier. A load behind the barrier would share its
        // barrier interval with that write (the fault of the backward kernel's queue position until 2026-12-02,
        // slot_encoder_native_backward.cu, QueueState); in front of it, the first warp cannot be behind the barrier
        // before every thread has arrived at it, which is after this load.
        uint4 owners = make_uint4(0u, 0u, 0u, 0u);
        if constexpr (STORE == 0) {
            owners = *(const uint4 *) owner_r;
            group_barrier(group);  // all warps finished reading sAct before sAct is reused as sWarpOut
        }
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            const int col = 64 * wn + 8 * j + 2 * t;
            const float2 bias = *(const float2 *) &sB2[col];
            #pragma unroll
            for (int h = 0; h < 2; h++) {
                const float v0 = acc[j][h * 2] * gemm2_scale + bias.x;
                const float v1 = acc[j][h * 2 + 1] * gemm2_scale + bias.y;
                sWarpOut[(g + 8 * h) * WARP_OUT_STRIDE + 4 * j + t] = pack_bf16x2(v0, v1);
            }
        }
        __syncwarp();
        // Branchless 4-byte equality masks on the owners. Training (STORE == 2) loads them here: its list is written
        // in front of the barrier that precedes this call and not again before the next one (the overflow rows'
        // owners behind a barrier of their own).
        if constexpr (STORE != 0) owners = *(const uint4 *) owner_r;
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            const uint32_t tgt4 = (uint32_t) (g + 8 * h) * 0x01010101u;
            uint32_t hit_mask = bytes_eq_4bit(owners.x, tgt4) | (bytes_eq_4bit(owners.y, tgt4) << 4) |
                                (bytes_eq_4bit(owners.z, tgt4) << 8) | (bytes_eq_4bit(owners.w, tgt4) << 12);
            while (hit_mask != 0u) {
                const int p = __ffs(hit_mask) - 1;
                hit_mask &= hit_mask - 1;
                const uint32_t p_slot = (uint32_t) owner_s[p];
                #pragma unroll
                for (int j = 0; j < 8; j++) {
                    const uint32_t pair = sWarpOut[p * WARP_OUT_STRIDE + 4 * j + t];
                    const float v0 = __uint_as_float(pair << 16);
                    const float v1 = __uint_as_float(pair & 0xFFFF0000u);
                    float &m0 = rmax[j][h * 2];
                    float &m1 = rmax[j][h * 2 + 1];
                    if constexpr (STORE != 0) {
                        uint32_t a4 = amax[j];
                        const int sh0 = (h * 2) * 8;
                        const int sh1 = (h * 2 + 1) * 8;
                        a4 = v0 > m0 ? ((a4 & ~(0xFFu << sh0)) | (p_slot << sh0)) : a4;
                        a4 = v1 > m1 ? ((a4 & ~(0xFFu << sh1)) | (p_slot << sh1)) : a4;
                        amax[j] = a4;
                    }
                    m0 = fmaxf(m0, v0);
                    m1 = fmaxf(m1, v1);
                }
            }
        }
    };

    for (int item_number = 0; item_number < group_items; item_number++, item += GROUPS) {
        float rmax[8][4];
        uint32_t amax[8];
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            amax[j] = 0u;
            #pragma unroll
            for (int e = 0; e < 4; e++) rmax[j][e] = SPC_NEG_INF;
        }
        // Each warp's lanes 0..15 hold the valid counts of all 16 batch rows of this item in registers (zero smem).
        const int lane_b = item * ITEM_ROWS + lane;
        const int lane_vc = (lane < ITEM_ROWS && lane_b < B) ? input_valid_count(input, lane_b) : 0;
        const int my_counts[2] = {__shfl_sync(0xffffffffu, lane_vc, g), __shfl_sync(0xffffffffu, lane_vc, g + 8)};

        if constexpr (STORE == 0) {
            // ---- Inference path: pack only valid (r, slot) pairs into dense 16-row tiles using 16-lane warp ballot.
            int item_valid = lane_vc;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) item_valid += __shfl_xor_sync(0xffffffffu, item_valid, off);
            item_valid = __shfl_sync(0xffffffffu, item_valid, 0);
            const int item_tiles = (item_valid + ITEM_ROWS - 1) / ITEM_ROWS;
            if (item_tiles > 0) {
                const uint16_t *x_item_base = input.x_by_block +
                                              ((int64_t) (item / (BLOCK_B / ITEM_ROWS)) * S * BLOCK_B +
                                               (item % (BLOCK_B / ITEM_ROWS)) * ITEM_ROWS) * F_PAD;
                int cur_slot = 0;
                uint32_t rem_mask = 0u;
                // 16-lane parallel owner-list generator (warp 0, lanes 0..15): processes 16 rows per clock cycle.
                auto fill_next_owners = [&](uint8_t *dst_r, uint8_t *dst_s) {
                    if (wn == 0 && lane < ITEM_ROWS) {
                        int filled = 0;
                        while (filled < ITEM_ROWS && cur_slot < S) {
                            uint32_t m = rem_mask;
                            if (m == 0u) {
                                m = __ballot_sync(0xFFFFu, cur_slot < lane_vc);
                                if (m == 0u) {
                                    cur_slot++;
                                    continue;
                                }
                            }
                            const int cnt = __popc(m);
                            const int space = ITEM_ROWS - filled;
                            const int rank = __popc(m & ((1u << lane) - 1u));
                            if (((m >> lane) & 1u) && rank < space) {
                                dst_r[filled + rank] = (uint8_t) lane;
                                dst_s[filled + rank] = (uint8_t) cur_slot;
                            }
                            if (cnt <= space) {
                                filled += cnt;
                                rem_mask = 0u;
                                cur_slot++;
                            } else {
                                uint32_t keep = m;
                                for (int k = 0; k < space; k++) keep &= keep - 1;
                                rem_mask = keep;
                                filled = ITEM_ROWS;
                            }
                        }
                        if (lane >= filled) {
                            dst_r[lane] = 0xFFu;
                            dst_s[lane] = 0u;
                        }
                    }
                };
                auto issue_x_packed = [&](const uint8_t *orow, const uint8_t *oslot, int dst_parity) {
                    if (gtid < ITEM_ROWS * (F_PAD / 8)) {
                        const int p = gtid / (F_PAD / 8), q = gtid % (F_PAD / 8);
                        unsigned char *dst = group_smem + L::GROUP_X + dst_parity * L::X_BYTES + (p * LDX + q * 8) * 2;
                        const uint8_t rr = orow[p];
                        if (rr != 0xFFu) {
                            const uint16_t *src =
                                x_item_base + ((int64_t) oslot[p] * BLOCK_B + (int64_t) rr) * F_PAD + q * 8;
                            cp_async16(smem_u32(dst), src);
                        } else {
                            *(uint4 *) dst = make_uint4(0u, 0u, 0u, 0u);
                        }
                    }
                    cp_async_commit();
                };
                int p_buf = 0;
                fill_next_owners(sOwnerR0, sOwnerS0);
                group_barrier(group);
                issue_x_packed(sOwnerR0, sOwnerS0, 0);
                for (int t_idx = 0; t_idx < item_tiles; t_idx++, p_buf ^= 1) {
                    const uint8_t *cur_or = sOwnerR0 + p_buf * ITEM_ROWS;
                    const uint8_t *cur_os = sOwnerS0 + p_buf * ITEM_ROWS;
                    uint8_t *nxt_or = sOwnerR0 + (p_buf ^ 1) * ITEM_ROWS;
                    uint8_t *nxt_os = sOwnerS0 + (p_buf ^ 1) * ITEM_ROWS;
                    const uint32_t x_base = smem_u32(group_smem + L::GROUP_X + p_buf * L::X_BYTES);
                    if (t_idx + 1 < item_tiles) fill_next_owners(nxt_or, nxt_os);
                    cp_async_wait_all();
                    group_barrier(group);  // X landed, sAct free, nxt_or/nxt_os ready
                    if (t_idx + 1 < item_tiles) issue_x_packed(nxt_or, nxt_os, p_buf ^ 1);
                    // Layer 1
                    {
                        uint32_t a[4];
                        ldmatrix_x4(a, x_base + ((lane & 15) * LDX + (lane >> 4) * 8) * 2);
                        #pragma unroll
                        for (int j = 0; j < 8; j++) {
                            float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                            mma_16816(c, a, w1_fragment[j][0], w1_fragment[j][1]);
                            const int col = 64 * wn + 8 * j + 2 * t;
                            const float2 bias = *(const float2 *) &sB1[col];
                            #pragma unroll
                            for (int h = 0; h < 2; h++) {
                                *(uint32_t *) &sAct[(g + 8 * h) * LDA + col] =
                                    pack_bf16x2(c[2 * h] + bias.x, c[2 * h + 1] + bias.y);
                            }
                        }
                    }
                    group_barrier(group);
                    // RMSNorm -> codes in place in sAct
                    {
                        const int row = gtid / TPR, c = gtid % TPR;
                        float v[32];
                        #pragma unroll
                        for (int j = 0; j < 4; j++) {
                            const uint4 raw = *(const uint4 *) &sAct[row * LDA + 8 * (c + TPR * j)];
                            const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
                            #pragma unroll
                            for (int q = 0; q < 4; q++) {
                                v[j * 8 + q * 2] = bf16_bits_to_f32(w[q] & 0xFFFFu);
                                v[j * 8 + q * 2 + 1] = bf16_bits_to_f32(w[q] >> 16);
                            }
                        }
                        float ss = 0.0f;
                        #pragma unroll
                        for (int q = 0; q < 32; q++) ss += v[q] * v[q];
                        #pragma unroll
                        for (int off = TPR / 2; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
                        const float rstd = rsqrtf(ss / (float) D + 1e-5f);
                        uint2 code_words[4];
                        #pragma unroll
                        for (int j = 0; j < 4; j++) {
                            uint32_t codes[2];
                            #pragma unroll
                            for (int half = 0; half < 2; half++) {
                                const float4 g4 = *(const float4 *) &sGamma[((j * 2 + half) * TPR + c) * 4];
                                const float n0 = fmaxf(v[j * 8 + half * 4] * rstd * g4.x, 0.0f);
                                const float n1 = fmaxf(v[j * 8 + half * 4 + 1] * rstd * g4.y, 0.0f);
                                const float n2 = fmaxf(v[j * 8 + half * 4 + 2] * rstd * g4.z, 0.0f);
                                const float n3 = fmaxf(v[j * 8 + half * 4 + 3] * rstd * g4.w, 0.0f);
                                const uint32_t low =
                                    f32x2_to_e4m3x2(n0 * normed_scale.into_format, n1 * normed_scale.into_format);
                                const uint32_t high =
                                    f32x2_to_e4m3x2(n2 * normed_scale.into_format, n3 * normed_scale.into_format);
                                codes[half] = low | (high << 16);
                            }
                            code_words[j] = make_uint2(codes[0], codes[1]);
                        }
                        __syncwarp();
                        #pragma unroll
                        for (int j = 0; j < 4; j++) {
                            *(uint2 *) ((unsigned char *) sAct + row * ROW_BYTES + 8 * (c + TPR * j)) = code_words[j];
                        }
                    }
                    group_barrier(group);
                    run_gemm2_and_reduce(sAct_base, ROW_BYTES, cur_or, cur_os, rmax, amax);
                }
            }
        } else {
            // ---- Training path (STORE == 2): run Layer 1 + RMSNorm on all slots for bit-exact normed_codes_out,
            // compact valid rows into sValidA using 1-instruction warp ballot, and fire GEMM2 only when 16 valid rows
            // fill sValidA (plus one optional flush per item).
            int vbuf_len = 0;
            for (int slot = 0; slot < S; slot++, parity ^= 1) {
                const uint32_t x_base = smem_u32(group_smem + L::GROUP_X + parity * L::X_BYTES);
                cp_async_wait_all();
                group_barrier(group);  // X landed; previous slot's sAct / sX reads finished
                if (slot + 1 < S) issue_x_slot(item, slot + 1, parity ^ 1);
                else if (item_number + 1 < group_items) issue_x_slot(item + GROUPS, 0, parity ^ 1);

                // Layer 1 -> sAct
                {
                    uint32_t a[4];
                    ldmatrix_x4(a, x_base + ((lane & 15) * LDX + (lane >> 4) * 8) * 2);
                    #pragma unroll
                    for (int j = 0; j < 8; j++) {
                        float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        mma_16816(c, a, w1_fragment[j][0], w1_fragment[j][1]);
                        const int col = 64 * wn + 8 * j + 2 * t;
                        const float2 bias = *(const float2 *) &sB1[col];
                        #pragma unroll
                        for (int h = 0; h < 2; h++) {
                            *(uint32_t *) &sAct[(g + 8 * h) * LDA + col] =
                                pack_bf16x2(c[2 * h] + bias.x, c[2 * h + 1] + bias.y);
                        }
                    }
                }
                group_barrier(group);  // B1: sAct pre-norm ready

                // RMSNorm + ReLU + E4M3 -> normed_codes_out (all rows) and valid rows compacted into sValidA.
                const int row = gtid / TPR, c = gtid % TPR;
                uint2 code_words[4];
                {
                    float v[32];
                    #pragma unroll
                    for (int j = 0; j < 4; j++) {
                        const uint4 raw = *(const uint4 *) &sAct[row * LDA + 8 * (c + TPR * j)];
                        const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
                        #pragma unroll
                        for (int q = 0; q < 4; q++) {
                            v[j * 8 + q * 2] = bf16_bits_to_f32(w[q] & 0xFFFFu);
                            v[j * 8 + q * 2 + 1] = bf16_bits_to_f32(w[q] >> 16);
                        }
                    }
                    float ss = 0.0f;
                    #pragma unroll
                    for (int q = 0; q < 32; q++) ss += v[q] * v[q];
                    #pragma unroll
                    for (int off = TPR / 2; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
                    const float rstd = rsqrtf(ss / (float) D + 1e-5f);
                    const int b = item * ITEM_ROWS + row;
                    #pragma unroll
                    for (int j = 0; j < 4; j++) {
                        uint32_t codes[2];
                        #pragma unroll
                        for (int half = 0; half < 2; half++) {
                            const float4 g4 = *(const float4 *) &sGamma[((j * 2 + half) * TPR + c) * 4];
                            const float n0 = fmaxf(v[j * 8 + half * 4] * rstd * g4.x, 0.0f);
                            const float n1 = fmaxf(v[j * 8 + half * 4 + 1] * rstd * g4.y, 0.0f);
                            const float n2 = fmaxf(v[j * 8 + half * 4 + 2] * rstd * g4.z, 0.0f);
                            const float n3 = fmaxf(v[j * 8 + half * 4 + 3] * rstd * g4.w, 0.0f);
                            const uint32_t low =
                                f32x2_to_e4m3x2(n0 * normed_scale.into_format, n1 * normed_scale.into_format);
                            const uint32_t high =
                                f32x2_to_e4m3x2(n2 * normed_scale.into_format, n3 * normed_scale.into_format);
                            codes[half] = low | (high << 16);
                        }
                        code_words[j] = make_uint2(codes[0], codes[1]);
                        if (b < B) {
                            const int col = 8 * (c + TPR * j);
                            *(uint2 *) &normed_codes_out[((int64_t) b * S + slot) * D + col] = code_words[j];
                        }
                    }
                }
                const uint32_t valid_mask = __ballot_sync(0xffffffffu, lane < ITEM_ROWS && slot < lane_vc);
                const int n_valid = __popc(valid_mask);
                const bool row_valid = ((valid_mask >> row) & 1u) != 0u;
                const int dst = vbuf_len + __popc(valid_mask & ((1u << row) - 1u));
                if (row_valid && dst < ITEM_ROWS) {
                    #pragma unroll
                    for (int j = 0; j < 4; j++) {
                        *(uint2 *) (sValidA + dst * VALID_LDA8 + 8 * (c + TPR * j)) = code_words[j];
                    }
                    if (c == 0) {
                        sOwnerR0[dst] = (uint8_t) row;
                        sOwnerS0[dst] = (uint8_t) slot;
                    }
                }
                if (vbuf_len + n_valid >= ITEM_ROWS) {
                    group_barrier(group);  // sValidA[0..15] ready AND all RMSNorm reads of sAct finished!
                    run_gemm2_and_reduce(sValidA_base, VALID_LDA8, sOwnerR0, sOwnerS0, rmax, amax);
                    const int new_len = vbuf_len + n_valid - ITEM_ROWS;
                    if (new_len > 0) {
                        group_barrier(group);  // all warps finished reading sValidA before writing overflow rows
                        if (row_valid && dst >= ITEM_ROWS) {
                            const int od = dst - ITEM_ROWS;
                            #pragma unroll
                            for (int j = 0; j < 4; j++) {
                                *(uint2 *) (sValidA + od * VALID_LDA8 + 8 * (c + TPR * j)) = code_words[j];
                            }
                            if (c == 0) {
                                sOwnerR0[od] = (uint8_t) row;
                                sOwnerS0[od] = (uint8_t) slot;
                            }
                        }
                    }
                    vbuf_len = new_len;
                } else {
                    vbuf_len += n_valid;
                }
            }
            if (vbuf_len > 0) {
                if (gtid >= vbuf_len && gtid < ITEM_ROWS) {
                    sOwnerR0[gtid] = 0xFFu;
                    sOwnerS0[gtid] = 0u;
                }
                group_barrier(group);
                run_gemm2_and_reduce(sValidA_base, VALID_LDA8, sOwnerR0, sOwnerS0, rmax, amax);
            }
        }

        // ---- the item's outputs: pooled, argmax, ReLU mask (quad-packed STG.32 when aligned), codes
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            const int b = item * ITEM_ROWS + g + 8 * h;
            const bool any = my_counts[h] > 0;
            #pragma unroll
            for (int grp = 0; grp < 2; grp++) {
                uint32_t pooled_pairs[4], argmax_pairs[4] = {0u, 0u, 0u, 0u};
                #pragma unroll
                for (int jj = 0; jj < 4; jj++) {
                    const int j = grp * 4 + jj;
                    float p0 = any ? rmax[j][h * 2] : 0.0f;
                    float p1 = any ? rmax[j][h * 2 + 1] : 0.0f;
                    if (relu_pooled) {
                        p0 = p0 < 0.0f ? 0.0f : p0;
                        p1 = p1 < 0.0f ? 0.0f : p1;
                    }
                    pooled_pairs[jj] = pack_bf16x2(p0, p1);
                    if constexpr (STORE != 0) {
                        const uint32_t a4 = amax[j];
                        argmax_pairs[jj] = ((a4 >> (h * 16)) & 0xFFu) | (((a4 >> (h * 16 + 8)) & 0xFFu) << 8);
                    }
                }
                uint32_t pooled_values[4], argmax_values[4];
                quad_transpose(pooled_pairs, pooled_values);
                if constexpr (STORE != 0) quad_transpose(argmax_pairs, argmax_values);
                uint32_t mask_byte = 0u, mask_word = 0u;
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
                const int col = 64 * wn + 32 * grp + 8 * t;
                *(uint4 *) &pooled_out[(int64_t) b * pooled_row_stride + col] =
                    make_uint4(pooled_values[0], pooled_values[1], pooled_values[2], pooled_values[3]);
                uint32_t code_pairs[4];
                #pragma unroll
                for (int k = 0; k < 4; k++) {
                    largest = max(largest, max(pooled_values[k] & 0x7FFFu, (pooled_values[k] >> 16) & 0x7FFFu));
                    if (pooled_codes.codes != nullptr) {
                        const float lo = bf16_bits_to_f32(pooled_values[k] & 0xFFFFu);
                        const float hi = bf16_bits_to_f32(pooled_values[k] >> 16);
                        code_pairs[k] = f32x2_to_e4m3x2(lo * codes_scale.into_format, hi * codes_scale.into_format);
                    }
                }
                if (pooled_mask_out != nullptr) {
                    if (mask_vec_ok) {
                        if (t == 0) {
                            *(uint32_t *) &pooled_mask_out[(int64_t) b * pooled_mask_row_bytes + (64 * wn + 32 * grp) / 8] =
                                mask_word;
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
                    nvfp4_store_block_half(pooled_values, lane, b, col, (int) pooled_codes.row_stride, nvfp4_scale,
                                           nvfp4_shift == SPC_NVFP4_SHIFT_NOT_FINITE, false, 0u, pooled_codes.nvfp4_codes,
                                           pooled_codes.nvfp4_scales);
                }
                if constexpr (STORE != 0) {
                    *(uint2 *) &argmax_out[(int64_t) b * D + col] =
                        make_uint2(argmax_values[0] | (argmax_values[1] << 16), argmax_values[2] | (argmax_values[3] << 16));
                }
            }
        }
    }
    if (pooled_amax_out != nullptr) {
        largest = __reduce_max_sync(0xffffffffu, largest);
        if (lane == 0 && largest != 0u) atomicMax(pooled_amax_out, largest);
    }
}

}  // namespace

bool supported(const SpcSlotEncoderWeights &weights, const SpcSlotInput &input, const void *normed_out) {
#if defined(SPC_ENCODER_FORWARD_FIRST_ONLY) && SPC_ENCODER_FORWARD_FIRST_ONLY
    if (weights.width > 0) return false;
#endif
    return weights.kernel == SPC_ENCODER_KERNELS_FASTEST && weights.width == D && weights.feature_pad == F_PAD &&
           weights.norm == SPC_ENCODER_NORM_RMS && weights.fp8_normed == 2 && weights.w2_fp8_chunked != nullptr &&
           weights.w2_fp8_shift != nullptr && (normed_out == nullptr || weights.normed_codes == 1) &&
           input.x_by_block != nullptr && input.slot_count <= 255;
}

cudaError_t launch(cudaStream_t stream, const SpcSlotEncoderWeights &weights, const SpcSlotInput &input, int row_count,
                   uint16_t *pooled_out, int64_t pooled_row_stride, void *normed_out, uint8_t *argmax_out,
                   uint8_t *pooled_mask_out, int64_t pooled_mask_row_bytes, uint32_t *pooled_amax_out,
                   const SpcPooledCodes &pooled_codes, int sm_count) {
    const int item_count = (row_count + ITEM_ROWS - 1) / ITEM_ROWS;
#define SPC_NATIVE_FORWARD(STORE)                                                                                  \
    {                                                                                                              \
        using L = ForwardLayout<STORE>;                                                                            \
        const int blocks_by_items = (item_count + L::GROUPS - 1) / L::GROUPS;                                      \
        const int blocks = blocks_by_items < sm_count ? blocks_by_items : sm_count;                                \
        if (blocks <= 0) return cudaErrorInvalidValue;                                                             \
        static bool shared_memory_allowed = false;                                                                 \
        auto kernel = forward_kernel<STORE>;                                                                       \
        if (!shared_memory_allowed) {                                                                              \
            cudaError_t error =                                                                                    \
                cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, L::SMEM_BYTES);          \
            if (error != cudaSuccess) return error;                                                                \
            shared_memory_allowed = true;                                                                          \
        }                                                                                                          \
        kernel<<<blocks, L::THREADS, L::SMEM_BYTES, stream>>>(                                                     \
            input, weights.w1_padded, weights.b1, weights.gamma, weights.w2_fp8_chunked, weights.w2_fp8_shift,     \
            weights.b2, (uint8_t *) normed_out, pooled_out, pooled_row_stride, argmax_out, row_count,              \
            weights.relu_pooled, pooled_mask_out, pooled_mask_row_bytes, pooled_amax_out, pooled_codes,            \
            item_count);                                                                                           \
    }
    if (normed_out == nullptr) {
        SPC_NATIVE_FORWARD(0)
    } else {
        SPC_NATIVE_FORWARD(2)
    }
#undef SPC_NATIVE_FORWARD
    return cudaGetLastError();
}

}  // namespace native_fwd
