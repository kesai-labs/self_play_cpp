// Native FP8 backward pass of the 256-wide slot encoders with RMSNorm: the second kernel for that case (the first is
// bwd::slot_encoder_backward_kernel in slot_encoder.cu, which every other shape and mode uses).
// spc_slot_encoder_backward_main picks this one where it exists (native_bwd::supported) unless
// SpcSlotEncoderWeights::kernel asks for the first.
//
// Key optimizations for RTX PRO 6000 Blackwell:
//   - Two (TILE_ROWS=32) or three (TILE_ROWS=16) independent 4-warp groups per SM with named barriers and resident
//     64 KiB W2^T codes in shared memory.
//   - Direct 1-winner scatter routing into zeroed sA: the threads that convert each batch row's bf16 grad_pooled to
//     FP8 codes scatter only the winning bytes directly into swizzled sA, eliminating sCodes, STAGE_ARGMAX read-back,
//     and 2,048 bytes_equal_mask compares per tile while remaining bit-for-bit identical to the first kernel.
//   - Software-pipelined ldmatrix_x4(b) inside the m16n8k32 FP8 tensor-core loop to hide LDS latency behind QMMA.
#include "gpu/kernels/fp8_common.cuh"
#include "gpu/kernels/kernel_common.cuh"
#include "gpu/kernels/reduce.cuh"
#include "gpu/kernels/slot_encoder_common.cuh"

namespace native_bwd {

namespace {

constexpr int D = 256;
constexpr int F_PAD = 16;
#ifndef SPC_NATIVE_BACKWARD_TILE_ROWS
#define SPC_NATIVE_BACKWARD_TILE_ROWS 32
#endif
constexpr int TILE_ROWS = SPC_NATIVE_BACKWARD_TILE_ROWS;
static_assert(TILE_ROWS == 32 || TILE_ROWS == 16, "tiles of one or two m16 blocks");
constexpr int MT = TILE_ROWS / 16;
constexpr int GROUPS = TILE_ROWS == 32 ? 2 : 3;
constexpr int GROUP_WARPS = D / 64;
constexpr int GROUP_THREADS = 32 * GROUP_WARPS;
constexpr int THREADS = GROUPS * GROUP_THREADS;
constexpr int MIN_SLOTS = 16;
constexpr int TILE_BATCH_ROWS = (TILE_ROWS - 2) / MIN_SLOTS + 2;
constexpr int KCHUNK = 32;
constexpr int NCHUNK = D / KCHUNK;
constexpr int PIECES_PER_BATCH_ROW = D / 8;

// Shared memory layout (bytes):
constexpr int W2_BYTES = D * D;
constexpr int VECTOR_BYTES = 2 * D * 4;  // gamma and b1 (float32)
constexpr int A_BYTES = TILE_ROWS * D;
constexpr int X_BYTES = TILE_ROWS * F_PAD * 2;
constexpr int CODE_BYTES = TILE_BATCH_ROWS * D;
constexpr int STAGE_ARGMAX = 0;
constexpr int STAGE_GRAD = STAGE_ARGMAX + TILE_BATCH_ROWS * D;
constexpr int STAGE_BYTES = STAGE_GRAD + TILE_BATCH_ROWS * D * 2;
constexpr int RED_BYTES = 2 * GROUP_WARPS * TILE_ROWS * 4;
constexpr int GROUP_A = 0;
constexpr int GROUP_X = GROUP_A + A_BYTES;
constexpr int GROUP_CODES = GROUP_X + 2 * X_BYTES;
constexpr int GROUP_STAGE = GROUP_CODES + CODE_BYTES;
constexpr int GROUP_RED = GROUP_STAGE + 2 * STAGE_BYTES;
constexpr int GROUP_BYTES = GROUP_RED + RED_BYTES;
constexpr int SMEM_BYTES = W2_BYTES + VECTOR_BYTES + GROUPS * GROUP_BYTES;
static_assert(STAGE_BYTES % 16 == 0 && GROUP_BYTES % 16 == 0, "16-byte copies stay aligned");
static_assert(SMEM_BYTES <= 101376, "within the 99 KiB of shared memory a block may have on sm_120");
static_assert((D * F_PAD + 3 * D) * 4 <= GROUPS * GROUP_BYTES, "the epilogue's sums fit into the group areas");

__device__ __forceinline__ void group_barrier(int group) {
    asm volatile("bar.sync %0, %1;" ::"r"(group + 1), "n"(GROUP_THREADS) : "memory");
}
#ifndef SPC_NATIVE_BACKWARD_PING_PONG
#define SPC_NATIVE_BACKWARD_PING_PONG 1
#endif
__device__ __forceinline__ int product_done_barrier(int group) { return GROUPS + 1 + group; }
static_assert(2 * GROUPS + 1 <= 16, "named barriers 1 .. 2 GROUPS");
__device__ __forceinline__ void pair_barrier_wait(int id) {
    asm volatile("bar.sync %0, %1;" ::"r"(id), "n"(2 * GROUP_THREADS) : "memory");
}
__device__ __forceinline__ void pair_barrier_arrive(int id) {
    asm volatile("bar.arrive %0, %1;" ::"r"(id), "n"(2 * GROUP_THREADS) : "memory");
}
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_group 0;" ::: "memory"); }
__device__ __forceinline__ void cp_async8(uint32_t smem_addr, const void *gptr) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" ::"r"(smem_addr), "l"(gptr));
}
__device__ __forceinline__ uint32_t movmatrix_trans(uint32_t pair) {
    uint32_t out;
    asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(out) : "r"(pair));
    return out;
}
__device__ __forceinline__ float bf16_low(uint32_t pair) { return __uint_as_float(pair << 16); }
__device__ __forceinline__ float bf16_high(uint32_t pair) { return __uint_as_float(pair & 0xFFFF0000u); }

struct TileStart {
    int64_t row0;
    int64_t batch0;
    int slot0;
    int batch_rows;
};
__device__ __forceinline__ int tile_batch_rows(const TileStart &tile, int S, int64_t total_rows) {
    const int64_t last = (tile.row0 + TILE_ROWS < total_rows ? tile.row0 + TILE_ROWS : total_rows) - 1;
    return (int) ((last - tile.row0 + tile.slot0) / S) + 1;
}
__device__ __forceinline__ TileStart tile_after(const TileStart &tile, int rows, int S, float inv_s, float half_inv_s,
                                                int64_t total_rows) {
    TileStart next;
    next.row0 = tile.row0 + rows;
    const uint32_t slot = (uint32_t) tile.slot0 + (uint32_t) rows;
    const uint32_t wraps = (uint32_t) ((float) slot * inv_s + half_inv_s);
    next.batch0 = tile.batch0 + wraps;
    next.slot0 = (int) (slot - wraps * (uint32_t) S);
    next.batch_rows = tile_batch_rows(next, S, total_rows);
    return next;
}

template <int GRAD_FORMAT>
__global__ void __launch_bounds__(THREADS, 1)
backward_kernel(SpcSlotInput input, const uint16_t *__restrict__ w1, const float *__restrict__ b1,
                const float *__restrict__ gamma, const uint8_t *__restrict__ w2t_fp8,
                const int32_t *__restrict__ w2_fp8_shift, const uint32_t *__restrict__ grad_amax,
                const uint8_t *__restrict__ argmax, const uint16_t *__restrict__ grad_pooled, int64_t grad_row_stride,
                int batch_row_count, int64_t tile_count, float *__restrict__ grad_w1_partial,
                float *__restrict__ grad_b2_partial, float *__restrict__ grad_gamma_partial,
                float *__restrict__ grad_b1_partial) {
    const int S = input.slot_count;
    const int64_t total_rows = (int64_t) batch_row_count * S;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    unsigned char *sW2 = smem_raw;
    float *sGamma = (float *) (smem_raw + W2_BYTES);
    float *sB1 = sGamma + D;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int group = tid / GROUP_THREADS;
    const int gtid = tid % GROUP_THREADS;
    const int wn = gtid / 32;
    const int g = lane >> 2, t = lane & 3;
    unsigned char *group_smem = smem_raw + W2_BYTES + VECTOR_BYTES + group * GROUP_BYTES;
    unsigned char *sA = group_smem + GROUP_A;
    unsigned char *sCodes = group_smem + GROUP_CODES;
    float *sRed = (float *) (group_smem + GROUP_RED);  // [2][GROUP_WARPS][TILE_ROWS]

    const int64_t share = tile_count / gridDim.x, extra = tile_count % gridDim.x;
    const int64_t block_tile_begin = (int64_t) blockIdx.x * share + (blockIdx.x < extra ? blockIdx.x : extra);
    const int64_t block_tile_end = block_tile_begin + share + (blockIdx.x < extra ? 1 : 0);

    // ---- once per block: W2^T's codes and the vectors into shared memory
    for (int piece = tid; piece < W2_BYTES / 16; piece += THREADS) {
        const int chunk = piece / (D * 2), n = (piece / 2) % D, half = piece % 2;
        cp_async16(smem_u32(sW2 + chunk * D * KCHUNK + w2_code_offset(n, half)), w2t_fp8 + (int64_t) piece * 16);
    }
    for (int i = tid; i < D; i += THREADS) {
        sGamma[i] = gamma[i];
        sB1[i] = b1[i];
    }
    const uint32_t *w1_words = (const uint32_t *) w1;
    const Fp8TensorScale grad_scale = fp8_tensor_scale(*grad_amax, GRAD_FORMAT);
    const float product_scale = ldexpf(1.0f, grad_scale.shift + *w2_fp8_shift);

    auto issue_copies = [&](const TileStart &tile, int parity, int &valid_count) {
        unsigned char *x_tile = group_smem + GROUP_X + parity * X_BYTES;
        if (gtid < TILE_ROWS * 2) {
            const int r = gtid >> 1, half = gtid & 1;
            const int64_t row = tile.row0 + r;
            unsigned char *dst = x_tile + w2_code_offset(r, half);
            if (row < total_rows) {
                cp_async16(smem_u32(dst), slot_input_pair(input, (uint32_t) row, F_PAD) + half * 8);
            } else {
                *(uint4 *) dst = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        const int batch_index = gtid / PIECES_PER_BATCH_ROW, piece = gtid % PIECES_PER_BATCH_ROW;
        if (batch_index < tile.batch_rows) {
            unsigned char *stage = group_smem + GROUP_STAGE + parity * STAGE_BYTES;
            const int64_t batch_row = tile.batch0 + batch_index;
            cp_async16(smem_u32(stage + STAGE_GRAD + (batch_index * D + piece * 8) * 2),
                       grad_pooled + batch_row * grad_row_stride + piece * 8);
            cp_async8(smem_u32(stage + STAGE_ARGMAX + batch_index * D + piece * 8), argmax + batch_row * D + piece * 8);
            valid_count = input_valid_count(input, batch_row);
        }
        cp_async_commit();
    };

    float acc_w1[4][2][4];
    float acc_gamma[8][2], acc_b1[8][2];
    float acc_b2[8];
    #pragma unroll
    for (int a = 0; a < 4; a++)
        #pragma unroll
        for (int b = 0; b < 2; b++)
            #pragma unroll
            for (int e = 0; e < 4; e++) acc_w1[a][b][e] = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; j++) {
        acc_gamma[j][0] = acc_gamma[j][1] = 0.0f;
        acc_b1[j][0] = acc_b1[j][1] = 0.0f;
    }
    #pragma unroll
    for (int e = 0; e < 8; e++) acc_b2[e] = 0.0f;

    int64_t tile_index = block_tile_begin + group;
    TileStart tile{};
    tile.row0 = tile_index * TILE_ROWS;
    tile.batch0 = tile.row0 / S;
    tile.slot0 = (int) (tile.row0 - tile.batch0 * S);
    tile.batch_rows = tile_batch_rows(tile, S, total_rows);
    int valid_count = 0;
    if (tile_index < block_tile_end) issue_copies(tile, 0, valid_count);
    cp_async_wait_all();
    __syncthreads();

    const float inv_s = 1.0f / (float) S;
    const float half_inv_s = 0.5f * inv_s;
    const uint32_t sA_base = smem_u32(sA);
    const uint32_t sW2_base = smem_u32(sW2);
    const int block_tiles = (int) (block_tile_end - block_tile_begin);
    const auto tiles_of_group = [&](int other) { return (block_tiles - other + GROUPS - 1) / GROUPS; };
    const int arrive_limit = group + 1 < GROUPS ? tiles_of_group(group + 1) : tiles_of_group(0) - 1;

    int group_tile = 0;
    int parity = 0;
    for (; tile_index < block_tile_end; tile_index += GROUPS, parity ^= 1, group_tile++) {
        unsigned char *stage = group_smem + GROUP_STAGE + parity * STAGE_BYTES;
        const uint32_t x_base = smem_u32(group_smem + GROUP_X + parity * X_BYTES);

        // Zero sA (or fill NaN codes if grad_scale.not_finite) while cp.async finishes landing.
        {
            const int unit = gtid & 15;
            #pragma unroll
            for (int q = 0; q < TILE_ROWS / 8; q++) {
                const int r = (gtid >> 4) + 8 * q;
                const uint32_t fill = (grad_scale.not_finite && tile.row0 + r < total_rows) ? 0x7F7F7F7Fu : 0u;
                *(uint4 *) (sA + r * D + ((unit ^ (r & 7)) << 4)) = make_uint4(fill, fill, fill, fill);
            }
        }

        // Convert batch rows' gradients to FP8 codes into sCodes and accumulate b2.
        const int batch_index = gtid / PIECES_PER_BATCH_ROW, piece = gtid % PIECES_PER_BATCH_ROW;
        cp_async_wait_all();
        if (batch_index < tile.batch_rows) {
            const uint4 raw = *(const uint4 *) (stage + STAGE_GRAD + (batch_index * D + piece * 8) * 2);
            const uint2 slots = *(const uint2 *) (stage + STAGE_ARGMAX + batch_index * D + piece * 8);
            const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
            uint32_t codes[4];
            const int slot_row = batch_index * S - tile.slot0;
            #pragma unroll
            for (int q = 0; q < 4; q++) {
                float value_lo = bf16_low(words[q]), value_hi = bf16_high(words[q]);
                codes[q] = grad_scale.not_finite
                               ? 0x7F7Fu
                               : fp8x2_codes_and_values<GRAD_FORMAT>(value_lo, value_hi, grad_scale.scale, value_lo,
                                                                     value_hi);
                const uint32_t slot_word = q < 2 ? slots.x : slots.y;
                const int slot_lo = (int) ((slot_word >> (16 * (q & 1))) & 0xFFu);
                const int slot_hi = (int) ((slot_word >> (16 * (q & 1) + 8)) & 0xFFu);
                if (slot_lo < valid_count && (unsigned) (slot_row + slot_lo) < (unsigned) TILE_ROWS) acc_b2[2 * q] += value_lo;
                if (slot_hi < valid_count && (unsigned) (slot_row + slot_hi) < (unsigned) TILE_ROWS) acc_b2[2 * q + 1] += value_hi;
            }
            *(uint2 *) (sCodes + batch_index * D + piece * 8) =
                make_uint2(codes[0] | (codes[1] << 16), codes[2] | (codes[3] << 16));
        }
        group_barrier(group);  // A: sA zeroed, sCodes written, x_tile landed

        // Issue next tile's copies into the other buffer (now completely free).
        int next_valid_count = 0;
        if (tile_index + GROUPS < block_tile_end) {
            issue_copies(tile_after(tile, GROUPS * TILE_ROWS, S, inv_s, half_inv_s, total_rows), parity ^ 1,
                         next_valid_count);
        }

        // Direct 1-winner scatter into zeroed swizzled sA (zero redundant reads, zero bytes_equal_mask, 100% bit-exact).
        if (!grad_scale.not_finite && batch_index < tile.batch_rows) {
            const uint2 c2 = *(const uint2 *) (sCodes + batch_index * D + piece * 8);
            const uint2 slots = *(const uint2 *) (stage + STAGE_ARGMAX + batch_index * D + piece * 8);
            const int slot_row = batch_index * S - tile.slot0;
            const int vc = valid_count < S ? valid_count : S;
            const int f_base = piece * 8;
            const int unit = f_base >> 4;
            const int f_in = f_base & 15;
            #pragma unroll
            for (int q = 0; q < 4; q++) {
                const uint32_t slot_word = q < 2 ? slots.x : slots.y;
                const uint32_t code_word = q < 2 ? c2.x : c2.y;
                const int shift = 16 * (q & 1);
                const int slot_lo = (int) ((slot_word >> shift) & 0xFFu);
                const int slot_hi = (int) ((slot_word >> (shift + 8)) & 0xFFu);
                const uint8_t c_lo = (uint8_t) ((code_word >> shift) & 0xFFu);
                const uint8_t c_hi = (uint8_t) ((code_word >> (shift + 8)) & 0xFFu);
                const int r_lo = slot_row + slot_lo;
                if (c_lo != 0u && slot_lo < vc && (unsigned) r_lo < (unsigned) TILE_ROWS && tile.row0 + r_lo < total_rows) {
                    sA[r_lo * D + ((unit ^ (r_lo & 7)) << 4) + f_in + 2 * q] = c_lo;
                }
                const int r_hi = slot_row + slot_hi;
                if (c_hi != 0u && slot_hi < vc && (unsigned) r_hi < (unsigned) TILE_ROWS && tile.row0 + r_hi < total_rows) {
                    sA[r_hi * D + ((unit ^ (r_hi & 7)) << 4) + f_in + 2 * q + 1] = c_hi;
                }
            }
        }

        // ---- the first layer, recomputed: pre_norm = bf16(x @ W1^T + b1), and RMSNorm sum of squares
        uint32_t pre[MT][8][2];
        {
            uint32_t w1_fragment[8][2];
            #pragma unroll
            for (int j = 0; j < 8; j++) {
                const int n = 64 * wn + 8 * j + g;
                w1_fragment[j][0] = w1_words[n * (F_PAD / 2) + t];
                w1_fragment[j][1] = w1_words[n * (F_PAD / 2) + 4 + t];
            }
            uint32_t a[MT][4];
            #pragma unroll
            for (int i = 0; i < MT; i++) ldmatrix_x4(a[i], x_base + w2_code_offset(16 * i + (lane & 15), lane >> 4));
            float row_part[MT][2];
            #pragma unroll
            for (int i = 0; i < MT; i++) row_part[i][0] = row_part[i][1] = 0.0f;
            #pragma unroll
            for (int i = 0; i < MT; i++)
                #pragma unroll
                for (int j = 0; j < 8; j++) {
                    float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    mma_16816(c, a[i], w1_fragment[j][0], w1_fragment[j][1]);
                    const float2 bias = *(const float2 *) &sB1[64 * wn + 8 * j + 2 * t];
                    #pragma unroll
                    for (int h = 0; h < 2; h++) {
                        pre[i][j][h] = pack_bf16x2(c[2 * h] + bias.x, c[2 * h + 1] + bias.y);
                        const float lo = bf16_low(pre[i][j][h]), hi = bf16_high(pre[i][j][h]);
                        row_part[i][h] += lo * lo + hi * hi;
                    }
                }
            #pragma unroll
            for (int i = 0; i < MT; i++)
                #pragma unroll
                for (int h = 0; h < 2; h++) {
                    float s = row_part[i][h];
                    s += __shfl_xor_sync(0xffffffffu, s, 1);
                    s += __shfl_xor_sync(0xffffffffu, s, 2);
                    if (t == 0) sRed[wn * TILE_ROWS + 16 * i + 8 * h + g] = s;
                }
        }
        group_barrier(group);  // B: the routed codes in sA and the first row sums are in place

        float rstd[MT][2];
        #pragma unroll
        for (int i = 0; i < MT; i++)
            #pragma unroll
            for (int h = 0; h < 2; h++) {
                float s = 0.0f;
                #pragma unroll
                for (int w = 0; w < GROUP_WARPS; w++) s += sRed[w * TILE_ROWS + 16 * i + 8 * h + g];
                rstd[i][h] = rsqrtf(s / (float) D + 1e-5f);
            }

        if (SPC_NATIVE_BACKWARD_PING_PONG) {
            if (group > 0) pair_barrier_wait(product_done_barrier(group - 1));
            else if (group_tile > 0) pair_barrier_wait(product_done_barrier(GROUPS - 1));
        }

        // ---- grad_normed_relu = (routed codes) @ W2 on FP8 tensor cores, software-pipelined ldmatrix_x4(b)
        float gnr[MT][8][4];
        #pragma unroll
        for (int i = 0; i < MT; i++)
            #pragma unroll
            for (int j = 0; j < 8; j++)
                #pragma unroll
                for (int e = 0; e < 4; e++) gnr[i][j][e] = 0.0f;
        #pragma unroll 2
        for (int chunk = 0; chunk < NCHUNK; chunk++) {
            uint32_t a[MT][4];
            #pragma unroll
            for (int i = 0; i < MT; i++) {
                const int r = 16 * i + (lane & 15);
                const int unit = 2 * chunk + (lane >> 4);
                ldmatrix_x4(a[i], sA_base + r * D + ((unit ^ (r & 7)) << 4));
            }
            const uint32_t chunk_base = sW2_base + chunk * D * KCHUNK;
            const int m = lane >> 3, r = lane & 7;
            #pragma unroll
            for (int jj = 0; jj < 4; jj++) {
                uint32_t b[4];
                const int n = 64 * wn + 16 * jj + (m >> 1) * 8 + r;
                ldmatrix_x4(b, chunk_base + w2_code_offset(n, m & 1));
                #pragma unroll
                for (int i = 0; i < MT; i++) {
                    mma_fp8_16832<GRAD_FORMAT>(gnr[i][2 * jj], a[i], b[0], b[1]);
                    mma_fp8_16832<GRAD_FORMAT>(gnr[i][2 * jj + 1], a[i], b[2], b[3]);
                }
            }
        }
        if (SPC_NATIVE_BACKWARD_PING_PONG) {
            if (group_tile < arrive_limit) pair_barrier_arrive(product_done_barrier(group));
        }

        // Pre-zero sA for the next tile while RMSNorm runs; barrier C ensures every thread finishes reading sA first!
        // Wait: all warps in this group only finish reading sA after group_barrier C, so zero sA AFTER barrier C!

        // ---- RMSNorm and ReLU backward
        {
            float row_part[MT][2];
            #pragma unroll
            for (int i = 0; i < MT; i++) row_part[i][0] = row_part[i][1] = 0.0f;
            #pragma unroll
            for (int i = 0; i < MT; i++)
                #pragma unroll
                for (int j = 0; j < 8; j++) {
                    const float2 g2 = *(const float2 *) &sGamma[64 * wn + 8 * j + 2 * t];
                    const float gm[2] = {g2.x, g2.y};
                    #pragma unroll
                    for (int h = 0; h < 2; h++) {
                        const float pre_value[2] = {bf16_low(pre[i][j][h]), bf16_high(pre[i][j][h])};
                        const uint32_t product = pack_bf16x2(gnr[i][j][2 * h] * product_scale,
                                                             gnr[i][j][2 * h + 1] * product_scale);
                        const float product_value[2] = {bf16_low(product), bf16_high(product)};
                        float square[2];
                        #pragma unroll
                        for (int e = 0; e < 2; e++) {
                            const float normalized = pre_value[e] * rstd[i][h];
                            const float normed = normalized * gm[e];
                            const float grad_normed = normed > 0.0f ? product_value[e] : 0.0f;
                            acc_gamma[j][e] += grad_normed * normalized;
                            const float grad_scaled = grad_normed * gm[e];
                            gnr[i][j][2 * h + e] = grad_scaled;
                            square[e] = grad_scaled * normalized;
                        }
                        row_part[i][h] += square[0] + square[1];
                    }
                }
            #pragma unroll
            for (int i = 0; i < MT; i++)
                #pragma unroll
                for (int h = 0; h < 2; h++) {
                    float s = row_part[i][h];
                    s += __shfl_xor_sync(0xffffffffu, s, 1);
                    s += __shfl_xor_sync(0xffffffffu, s, 2);
                    if (t == 0) sRed[(GROUP_WARPS + wn) * TILE_ROWS + 16 * i + 8 * h + g] = s;
                }
        }
        group_barrier(group);  // C: second row sums are in place

        // ---- grad_pre_norm -> acc_b1 and W1 weight gradient, one m16 block i at a time (halves grad_pre registers)
        {
            const int m = lane >> 3, r = lane & 7;
            #pragma unroll
            for (int i = 0; i < MT; i++) {
                uint32_t b[4];
                ldmatrix_x4_trans(b, x_base + w2_code_offset(16 * i + (m & 1) * 8 + r, m >> 1));
                uint32_t grad_pre_i[8][2];
                #pragma unroll
                for (int h = 0; h < 2; h++) {
                    float s = 0.0f;
                    #pragma unroll
                    for (int w = 0; w < GROUP_WARPS; w++) s += sRed[(GROUP_WARPS + w) * TILE_ROWS + 16 * i + 8 * h + g];
                    const float mean_grad_normalized = s / (float) D;
                    #pragma unroll
                    for (int j = 0; j < 8; j++) {
                        float unrounded[2];
                        #pragma unroll
                        for (int e = 0; e < 2; e++) {
                            const float normalized =
                                (e == 0 ? bf16_low(pre[i][j][h]) : bf16_high(pre[i][j][h])) * rstd[i][h];
                            unrounded[e] = rstd[i][h] * (gnr[i][j][2 * h + e] - normalized * mean_grad_normalized);
                        }
                        grad_pre_i[j][h] = pack_bf16x2(unrounded[0], unrounded[1]);
                        acc_b1[j][0] += bf16_low(grad_pre_i[j][h]);
                        acc_b1[j][1] += bf16_high(grad_pre_i[j][h]);
                    }
                }
                #pragma unroll
                for (int jj = 0; jj < 4; jj++) {
                    const uint32_t a[4] = {movmatrix_trans(grad_pre_i[2 * jj][0]), movmatrix_trans(grad_pre_i[2 * jj + 1][0]),
                                           movmatrix_trans(grad_pre_i[2 * jj][1]), movmatrix_trans(grad_pre_i[2 * jj + 1][1])};
                    mma_16816(acc_w1[jj][0], a, b[0], b[1]);
                    mma_16816(acc_w1[jj][1], a, b[2], b[3]);
                }
            }
        }
        tile = tile_after(tile, GROUPS * TILE_ROWS, S, inv_s, half_inv_s, total_rows);
        valid_count = next_valid_count;
    }

    // ---- epilogue
    __syncthreads();
    float *sSum = (float *) (smem_raw + W2_BYTES + VECTOR_BYTES);
    float *sW1Sum = sSum;
    float *sB2Sum = sW1Sum + D * F_PAD;
    float *sGammaSum = sB2Sum + D;
    float *sB1Sum = sGammaSum + D;
    #pragma unroll
    for (int j = 0; j < 8; j++)
        #pragma unroll
        for (int e = 0; e < 2; e++) {
            float sg = acc_gamma[j][e], sb = acc_b1[j][e];
            #pragma unroll
            for (int offset = 4; offset < 32; offset <<= 1) {
                sg += __shfl_xor_sync(0xffffffffu, sg, offset);
                sb += __shfl_xor_sync(0xffffffffu, sb, offset);
            }
            acc_gamma[j][e] = sg;
            acc_b1[j][e] = sb;
        }
    for (int adding = GROUPS - 1; adding >= 0; adding--) {
        if (group == adding) {
            float *w1_out = grad_w1_partial + (int64_t) blockIdx.x * D * F_PAD;
            #pragma unroll
            for (int jj = 0; jj < 4; jj++)
                #pragma unroll
                for (int nf = 0; nf < 2; nf++)
                    #pragma unroll
                    for (int e = 0; e < 4; e++) {
                        const int d = 64 * wn + 16 * jj + g + 8 * (e >> 1), f = 8 * nf + 2 * t + (e & 1);
                        const float sum = adding == GROUPS - 1 ? acc_w1[jj][nf][e] : acc_w1[jj][nf][e] + sW1Sum[d * F_PAD + f];
                        if (adding > 0) sW1Sum[d * F_PAD + f] = sum;
                        else w1_out[d * F_PAD + f] = sum;
                    }
            if (g == 0) {
                #pragma unroll
                for (int j = 0; j < 8; j++)
                    #pragma unroll
                    for (int e = 0; e < 2; e++) {
                        const int column = 64 * wn + 8 * j + 2 * t + e;
                        const float gamma_sum = adding == GROUPS - 1 ? acc_gamma[j][e] : acc_gamma[j][e] + sGammaSum[column];
                        const float b1_sum = adding == GROUPS - 1 ? acc_b1[j][e] : acc_b1[j][e] + sB1Sum[column];
                        if (adding > 0) {
                            sGammaSum[column] = gamma_sum;
                            sB1Sum[column] = b1_sum;
                        } else {
                            grad_gamma_partial[(int64_t) blockIdx.x * D + column] = gamma_sum;
                            grad_b1_partial[(int64_t) blockIdx.x * D + column] = b1_sum;
                        }
                    }
            }
        }
        __syncthreads();
    }
    const int b2_batch_index = gtid / PIECES_PER_BATCH_ROW, b2_piece = gtid % PIECES_PER_BATCH_ROW;
    for (int i = tid; i < D; i += THREADS) sB2Sum[i] = 0.0f;
    __syncthreads();
    for (int source = 0; source < GROUPS * TILE_BATCH_ROWS; source++) {
        if (group == source / TILE_BATCH_ROWS && b2_batch_index == source % TILE_BATCH_ROWS) {
            #pragma unroll
            for (int e = 0; e < 8; e++) sB2Sum[8 * b2_piece + e] += acc_b2[e];
        }
        __syncthreads();
    }
    for (int i = tid; i < D; i += THREADS) grad_b2_partial[(int64_t) blockIdx.x * D + i] = sB2Sum[i];
}

}  // namespace

bool supported(const SpcSlotEncoderWeights &weights, const SpcSlotInput &input,
               const SpcSlotEncoderFp8Gradient *fp8_gradient) {
#if defined(SPC_ENCODER_BACKWARD_FIRST_ONLY) && SPC_ENCODER_BACKWARD_FIRST_ONLY
    if (weights.width > 0) return false;
#endif
    return fp8_gradient != nullptr && weights.kernel == SPC_ENCODER_KERNELS_FASTEST &&
           !fp8_gradient->block_scaling && weights.width == D && weights.feature_pad == F_PAD &&
           weights.norm == SPC_ENCODER_NORM_RMS && input.slot_count >= MIN_SLOTS;
}

cudaError_t launch(cudaStream_t stream, const SpcSlotEncoderWeights &weights, const SpcSlotInput &input, int row_count,
                   const uint16_t *grad_pooled, int64_t grad_row_stride, const SpcSlotEncoderFp8Gradient &fp8_gradient,
                   const uint8_t *argmax, const SpcSlotEncoderScratch &scratch, int sm_count, int *block_count_out) {
    const int64_t total_rows = (int64_t) row_count * input.slot_count;
    const int64_t tile_count = (total_rows + TILE_ROWS - 1) / TILE_ROWS;
    const int64_t blocks_by_tiles = (tile_count + GROUPS - 1) / GROUPS;
    const int blocks = (int) (blocks_by_tiles < sm_count ? blocks_by_tiles : sm_count);
    if (blocks <= 0 || blocks + column_reduce_scratch_rows(blocks) > scratch.block_capacity) return cudaErrorInvalidValue;
    float *vec = scratch.vec_partial;
    const int64_t vec_stride = (int64_t) scratch.block_capacity * D;
#define SPC_NATIVE_BACKWARD(FORMAT)                                                                                \
    {                                                                                                              \
        static bool shared_memory_allowed = false;                                                                 \
        auto kernel = backward_kernel<FORMAT>;                                                                     \
        if (!shared_memory_allowed) {                                                                              \
            cudaError_t error = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES); \
            if (error != cudaSuccess) return error;                                                                \
            shared_memory_allowed = true;                                                                          \
        }                                                                                                          \
        kernel<<<blocks, THREADS, SMEM_BYTES, stream>>>(                                                           \
            input, weights.w1_padded, weights.b1, weights.gamma, weights.w2t_fp8_chunked, weights.w2_fp8_shift,    \
            fp8_gradient.amax_bits, argmax, grad_pooled, grad_row_stride, row_count, tile_count, scratch.w1_partial, \
            vec, vec + vec_stride, vec + 3 * vec_stride);                                                          \
    }
    if (fp8_gradient.format == SPC_FP8_E5M2) {
        SPC_NATIVE_BACKWARD(SPC_FP8_E5M2)
    } else {
        SPC_NATIVE_BACKWARD(SPC_FP8_E4M3)
    }
#undef SPC_NATIVE_BACKWARD
    *block_count_out = blocks;
    return cudaGetLastError();
}

}  // namespace native_bwd
