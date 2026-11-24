// Native FP8 backward pass of the 256-wide slot encoders with RMSNorm: the second kernel for that case (the first is
// bwd::slot_encoder_backward_kernel in slot_encoder.cu, which every other shape and mode uses).
// spc_slot_encoder_backward_main picks this one where it exists (native_bwd::supported) unless
// SpcSlotEncoderWeights::kernel asks for the first.
//
// Why a second kernel (Nsight Compute on an RTX PRO 6000, 2026-11-23, PLAN.md): the first kernel runs one block of 8
// warps per SM at 255 registers, and block-wide barriers separate its phases (23 per 64 rows, 16 of them for the
// chunks of W2 it streams), so the tensor cores wait while the warps do the norm arithmetic and the other way round:
// the SM issued instructions in 37 % of its cycles. And 29 % of its time went into routing the pooled gradient to
// the slots: every (row, feature) loaded the batch row's gradient and arg-max slot, compared and converted to FP8,
// about 13 instructions per value, although each value goes to one slot in S.
//
// What this kernel does instead:
//   - Two independent groups of 4 warps per block (warp w of a group owns columns [64 w, 64 w + 64)); each group
//     takes every other tile of 32 rows and synchronizes with a named barrier of its own, three times per tile, so
//     one group's products overlap the other group's norm arithmetic.
//   - W2^T's codes stay in shared memory for the whole kernel (64 KiB, the first kernel's chunk layout).
//   - The batch rows' gradients are converted to codes once per tile, by the threads that copied them (no barrier
//     in between), and the routing to a slot is a byte compare with the arg-max bytes (bytes_equal_mask).
//   - The first layer's weight gradient takes grad_pre_norm^T from the registers (movmatrix transposes the bf16 pairs
//     of the norm's results) and accumulates in registers over all of the block's tiles.
//   - One block per SM over a contiguous run of tiles, so there is one partial sum per SM, not one per 1024 rows.
//
// Numbers: every per-value step (the pooled gradient's codes, the products, the norm statistics with their row sums,
// grad_normed, grad_pre_norm) is the first kernel's operation in the first kernel's order. The weight gradients (W1,
// b1, gamma, b2) are sums of those values in another order: per thread over its tiles, then over the lanes, the two
// groups and the blocks. tests/gpu/test_fp8.cpp compares both kernels.
#include "gpu/kernels/fp8_common.cuh"
#include "gpu/kernels/kernel_common.cuh"
#include "gpu/kernels/reduce.cuh"
#include "gpu/kernels/slot_encoder_common.cuh"

namespace native_bwd {

namespace {

constexpr int D = 256;                         // encoder width
constexpr int F_PAD = 16;                      // padded features of the first layer
// SPC_NATIVE_BACKWARD_TILE_ROWS: rows (batch row, slot) of a group's tile. 32 (two m16 blocks per warp): two groups
// of 4 warps, up to 255 registers each. 16 (one m16 block): three groups, 12 warps per SM in 168 registers each.
#ifndef SPC_NATIVE_BACKWARD_TILE_ROWS
#define SPC_NATIVE_BACKWARD_TILE_ROWS 32
#endif
constexpr int TILE_ROWS = SPC_NATIVE_BACKWARD_TILE_ROWS;
static_assert(TILE_ROWS == 32 || TILE_ROWS == 16, "tiles of one or two m16 blocks");
constexpr int MT = TILE_ROWS / 16;              // m16 blocks of a tile
constexpr int GROUPS = TILE_ROWS == 32 ? 2 : 3;  // independent warp groups per block
constexpr int GROUP_WARPS = D / 64;            // warp w owns columns [64 w, 64 w + 64)
constexpr int GROUP_THREADS = 32 * GROUP_WARPS;
constexpr int THREADS = GROUPS * GROUP_THREADS;
constexpr int MIN_SLOTS = 16;                  // a tile then touches at most TILE_BATCH_ROWS batch rows
constexpr int TILE_BATCH_ROWS = (TILE_ROWS - 2) / MIN_SLOTS + 2;  // its slots s0 .. s0 + TILE_ROWS - 1, s0 < S
constexpr int KCHUNK = 32;                     // features of W2^T per chunk (one m16n8k32 step)
constexpr int NCHUNK = D / KCHUNK;
constexpr int PIECES_PER_BATCH_ROW = D / 8;    // 16-byte pieces of a batch row's bf16 gradient

// Shared memory, in bytes. The block's part first:
constexpr int W2_BYTES = D * D;               // W2^T's codes, chunk-major [NCHUNK][D][KCHUNK], rows by w2_code_offset
constexpr int VECTOR_BYTES = 2 * D * 4;       // gamma and b1 (float32)
// then per group: the gradient's codes of the tile, routed to its rows ([TILE_ROWS][D], the 16-byte units of row r
// at unit ^ (r & 7)); the x tiles, double buffered ([TILE_ROWS][F_PAD] bf16, rows by w2_code_offset); the codes of the
// tile's batch rows ([TILE_BATCH_ROWS][D]); the copies of the next tile's batch rows (arg-max bytes, bf16 gradients
// and valid counts, double buffered); the partial row sums of the two reductions.
constexpr int A_BYTES = TILE_ROWS * D;
constexpr int X_BYTES = TILE_ROWS * F_PAD * 2;
constexpr int CODE_BYTES = TILE_BATCH_ROWS * D;
constexpr int STAGE_ARGMAX = 0;
constexpr int STAGE_GRAD = STAGE_ARGMAX + TILE_BATCH_ROWS * D;
constexpr int STAGE_COUNT = STAGE_GRAD + TILE_BATCH_ROWS * D * 2;
constexpr int STAGE_BYTES = STAGE_COUNT + 16;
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
// the epilogue reuses the group areas for the sums over the groups: W1 [D][F_PAD], then b2, gamma and b1 [D]
static_assert((D * F_PAD + 3 * D) * 4 <= GROUPS * GROUP_BYTES, "the epilogue's sums fit into the group areas");

// The named barrier of group g (barrier 0 is __syncthreads).
__device__ __forceinline__ void group_barrier(int group) {
    asm volatile("bar.sync %0, %1;" ::"r"(group + 1), "n"(GROUP_THREADS) : "memory");
}
// The input-gradient products of the groups take turns (ping-pong, a rotation with three groups): group g > 0 starts
// the product of its k-th tile when group g - 1's product of its k-th tile is done, group 0 its (k + 1)-th when the
// last group's k-th is done (barrier product_done_barrier(g): group g arrives, the next group in the rotation waits).
// Nsight Compute (job 7509, 2026-11-24) found two groups in lockstep without it: both warps of each SM sub-partition
// in the product at once (each QMMA then waits 32 cycles instead of 16) and both in the norm arithmetic at once, the
// tensor pipe busy 45 % of the time. A group waits only when its product would overlap the previous one's; the arrive
// and wait counts match exactly (no barrier is left half-used at exit). SPC_NATIVE_BACKWARD_PING_PONG=0 turns the
// turns off (comparisons).
#ifndef SPC_NATIVE_BACKWARD_PING_PONG
#define SPC_NATIVE_BACKWARD_PING_PONG 1
#endif
__device__ __forceinline__ int product_done_barrier(int group) { return GROUPS + 1 + group; }
static_assert(2 * GROUPS + 1 <= 16, "named barriers 1 .. 2 GROUPS");
// waits for (or arrives at) a barrier that one group arrives at and one other group waits on
__device__ __forceinline__ void pair_barrier_wait(int id) {
    asm volatile("bar.sync %0, %1;" ::"r"(id), "n"(2 * GROUP_THREADS) : "memory");
}
__device__ __forceinline__ void pair_barrier_arrive(int id) {
    asm volatile("bar.arrive %0, %1;" ::"r"(id), "n"(2 * GROUP_THREADS) : "memory");
}
// cp.async.wait_group 0, also a compiler barrier: a thread reads what it copied itself right after it.
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_group 0;" ::: "memory"); }
__device__ __forceinline__ void cp_async8(uint32_t smem_addr, const void *gptr) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" ::"r"(smem_addr), "l"(gptr));
}
// The transpose of the 8 x 8 bf16 matrix whose rows lane / 4 hold the pairs (2 (lane % 4), +1), in the same layout.
__device__ __forceinline__ uint32_t movmatrix_trans(uint32_t pair) {
    uint32_t out;
    asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(out) : "r"(pair));
    return out;
}
// 0xFF in each byte where a and b have the same byte, 0x00 elsewhere: (x & 0x7F..) + 0x7F.. sets bit 7 of every
// byte of x = a ^ b whose low bits are not all zero, the OR with x adds those whose bit 7 is set, and prmt copies the
// remaining bits 7 (the equal bytes) into whole bytes (selector nibbles 8 to 11: the sign of byte 0 to 3; PTX's prmt,
// as CUDA's __byte_perm documents only three bits per nibble).
__device__ __forceinline__ uint32_t bytes_equal_mask(uint32_t a, uint32_t b) {
    const uint32_t x = a ^ b;
    const uint32_t not_zero = ((x & 0x7F7F7F7Fu) + 0x7F7F7F7Fu) | x;
    uint32_t mask;
    asm("prmt.b32 %0, %1, 0, 0xBA98;" : "=r"(mask) : "r"(~not_zero & 0x80808080u));
    return mask;
}
__device__ __forceinline__ float bf16_low(uint32_t pair) { return __uint_as_float(pair << 16); }
__device__ __forceinline__ float bf16_high(uint32_t pair) { return __uint_as_float(pair & 0xFFFF0000u); }

// Where a tile of 32 rows starts: rows are (batch row, slot) pairs, row = batch_row * S + slot.
struct TileStart {
    int64_t row0;      // the first row
    int64_t batch0;    // its batch row
    int slot0;         // its slot
    int batch_rows;    // the batch rows that its rows below total_rows touch (1 to TILE_BATCH_ROWS)
};
__device__ __forceinline__ int tile_batch_rows(const TileStart &tile, int S, int64_t total_rows) {
    const int64_t last = (tile.row0 + TILE_ROWS < total_rows ? tile.row0 + TILE_ROWS : total_rows) - 1;
    return (int) ((last - tile.row0 + tile.slot0) / S) + 1;
}
// The tile `rows` rows (fewer than 255 + S) after `tile`, by a float reciprocal of S that is exact at these sizes
// (the first kernel's way).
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

// GRAD_FORMAT: the format of the pooled gradient's codes (SPC_FP8_E4M3 or SPC_FP8_E5M2).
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
    const int gtid = tid % GROUP_THREADS;   // thread in the group
    const int wn = gtid / 32;               // the warp's 64 columns
    const int g = lane >> 2, t = lane & 3;  // mma fragment coordinates
    unsigned char *group_smem = smem_raw + W2_BYTES + VECTOR_BYTES + group * GROUP_BYTES;
    unsigned char *sA = group_smem + GROUP_A;
    unsigned char *sCodes = group_smem + GROUP_CODES;
    float *sRed = (float *) (group_smem + GROUP_RED);  // [2][GROUP_WARPS][TILE_ROWS]

    // the block's tiles: an equal share of tile_count, the first tile_count % gridDim.x blocks one more
    const int64_t share = tile_count / gridDim.x, extra = tile_count % gridDim.x;
    const int64_t block_tile_begin = (int64_t) blockIdx.x * share + (blockIdx.x < extra ? blockIdx.x : extra);
    const int64_t block_tile_end = block_tile_begin + share + (blockIdx.x < extra ? 1 : 0);

    // ---- once per block: W2^T's codes and the vectors into shared memory, W1's mma fragments into registers
    for (int piece = tid; piece < W2_BYTES / 16; piece += THREADS) {
        const int chunk = piece / (D * 2), n = (piece / 2) % D, half = piece % 2;
        cp_async16(smem_u32(sW2 + chunk * D * KCHUNK + w2_code_offset(n, half)), w2t_fp8 + (int64_t) piece * 16);
    }
    for (int i = tid; i < D; i += THREADS) {
        sGamma[i] = gamma[i];
        sB1[i] = b1[i];
    }
    // W1 as pairs [D][F_PAD / 2]: the B fragments of x @ W1^T are loaded at the start of each tile (from L1), so that
    // their registers are free during the products and the norm
    const uint32_t *w1_words = (const uint32_t *) w1;
    const Fp8TensorScale grad_scale = fp8_tensor_scale(*grad_amax, GRAD_FORMAT);
    const float product_scale = ldexpf(1.0f, grad_scale.shift + *w2_fp8_shift);

    // ---- the copies of a tile's inputs, issued one tile ahead into buffer `parity`: the x rows (threads 0 to 63),
    // and for each batch row the tile touches its gradient and arg-max bytes in 32 pieces of 8 features (thread
    // 32 batch_row + piece copies its own piece, converts it when the tile starts, and loads the row's valid count)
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

    // per-thread sums over the block's tiles (the epilogue adds them up)
    float acc_w1[4][2][4];  // [16-column block of the warp's d][8-feature block][C fragment]
    float acc_gamma[8][2], acc_b1[8][2];  // [n8 tile][column 2 t + e]
    float acc_b2[8];  // features 8 piece + e of the batch rows this thread converts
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

    // the group's first tile and the first copies
    int64_t tile_index = block_tile_begin + group;
    TileStart tile{};
    tile.row0 = tile_index * TILE_ROWS;
    tile.batch0 = tile.row0 / S;
    tile.slot0 = (int) (tile.row0 - tile.batch0 * S);
    tile.batch_rows = tile_batch_rows(tile, S, total_rows);
    int valid_count = 0;  // of the batch row this thread copies for the current tile
    if (tile_index < block_tile_end) issue_copies(tile, 0, valid_count);
    cp_async_wait_all();
    __syncthreads();  // W2^T, the vectors and every group's first copies are in place

    const float inv_s = 1.0f / (float) S;
    const float half_inv_s = 0.5f * inv_s;
    const uint32_t sA_base = smem_u32(sA);
    const uint32_t sW2_base = smem_u32(sW2);
    // the tiles of each group (group g takes the block's tiles g, g + GROUPS, ...) and this group's tile number
    const int block_tiles = (int) (block_tile_end - block_tile_begin);
    const auto tiles_of_group = [&](int other) { return (block_tiles - other + GROUPS - 1) / GROUPS; };
    // the turns: this group arrives after the product of its tile k for k below this limit, where the next group in
    // the rotation waits for it (it has tile number k; group 0: k + 1)
    const int arrive_limit = group + 1 < GROUPS ? tiles_of_group(group + 1) : tiles_of_group(0) - 1;
    int group_tile = 0;
    int parity = 0;
    for (; tile_index < block_tile_end; tile_index += GROUPS, parity ^= 1, group_tile++) {
        unsigned char *stage = group_smem + GROUP_STAGE + parity * STAGE_BYTES;
        const uint32_t x_base = smem_u32(group_smem + GROUP_X + parity * X_BYTES);
        // B fragments of x @ W1^T (k = feature, n = output): n-tile j holds W1[64 wn + 8 j + g][2 t, +1], [8 + 2 t, +1]
        uint32_t w1_fragment[8][2];
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            const int n = 64 * wn + 8 * j + g;
            w1_fragment[j][0] = w1_words[n * (F_PAD / 2) + t];
            w1_fragment[j][1] = w1_words[n * (F_PAD / 2) + 4 + t];
        }
        // ---- the codes of the batch rows (each thread its own copied piece), the valid counts, and b2's sums: the
        // value of (batch row, feature) goes to the row of its arg-max slot, counted by the tile that holds that row
        {
            const int batch_index = gtid / PIECES_PER_BATCH_ROW, piece = gtid % PIECES_PER_BATCH_ROW;
            if (batch_index < tile.batch_rows) {
                const uint4 raw = *(const uint4 *) (stage + STAGE_GRAD + (batch_index * D + piece * 8) * 2);
                const uint2 slots = *(const uint2 *) (stage + STAGE_ARGMAX + batch_index * D + piece * 8);
                if (piece == 0) ((int *) (stage + STAGE_COUNT))[batch_index] = valid_count;
                const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
                uint32_t codes[4];
                const int slot_row = batch_index * S - tile.slot0;  // the tile row of slot 0 of this batch row
                #pragma unroll
                for (int q = 0; q < 4; q++) {
                    float value_lo = bf16_low(words[q]), value_hi = bf16_high(words[q]);
                    // a tensor that is not finite: NaN codes, and b2 sums the values as they are (the first kernel's
                    // rule, which is the emulation's)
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
        }
        cp_async_wait_all();
        group_barrier(group);  // A: codes, counts, arg-max bytes and the x tile of this tile are in place

        // the copies for the group's next tile (GROUPS tiles on) into the other buffers, whose last readers (the tile
        // before this one) are done: every thread of the group passed barrier A
        int next_valid_count = 0;
        if (tile_index + GROUPS < block_tile_end) {
            issue_copies(tile_after(tile, GROUPS * TILE_ROWS, S, inv_s, half_inv_s, total_rows), parity ^ 1,
                         next_valid_count);
        }

        // ---- the pooled gradient routed to the slots: row (b, s) gets the code of (b, f) where s is f's arg-max
        // slot and s < b's valid count, else 0 (a tensor that is not finite: NaN codes everywhere, as the first
        // kernel writes them). Thread: one 16-byte unit of 16 features in rows gtid / 16 + 8 q.
        {
            const int unit = gtid & 15;
            #pragma unroll
            for (int q = 0; q < TILE_ROWS / 8; q++) {
                const int r = (gtid >> 4) + 8 * q;
                uint4 out = make_uint4(0u, 0u, 0u, 0u);
                if (tile.row0 + r < total_rows) {
                    if (grad_scale.not_finite) {
                        out = make_uint4(0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
                    } else {
                        const int slot_in_tile = tile.slot0 + r;
                        const int batch_index = (slot_in_tile >= S) + (slot_in_tile >= 2 * S);
                        const int slot = slot_in_tile - batch_index * S;
                        if (slot < ((const int *) (stage + STAGE_COUNT))[batch_index]) {
                            const uint4 codes = *(const uint4 *) (sCodes + batch_index * D + unit * 16);
                            const uint4 slots = *(const uint4 *) (stage + STAGE_ARGMAX + batch_index * D + unit * 16);
                            const uint32_t slot4 = (uint32_t) slot * 0x01010101u;
                            out.x = codes.x & bytes_equal_mask(slots.x, slot4);
                            out.y = codes.y & bytes_equal_mask(slots.y, slot4);
                            out.z = codes.z & bytes_equal_mask(slots.z, slot4);
                            out.w = codes.w & bytes_equal_mask(slots.w, slot4);
                        }
                    }
                }
                *(uint4 *) (sA + r * D + ((unit ^ (r & 7)) << 4)) = out;
            }
        }

        // ---- the first layer, recomputed: pre_norm = bf16(x @ W1^T + b1), kept as bf16 pairs; and the partial row
        // sums of pre_norm^2 (RMSNorm), in the first kernel's order
        uint32_t pre[MT][8][2];  // [m16 block i][n8 tile j][row g, g + 8]: (columns 2 t, 2 t + 1)
        {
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
                        // rounded to bf16 as a pair (the same rounding as bf16_round, one instruction per two values)
                        pre[i][j][h] = pack_bf16x2(c[2 * h] + bias.x, c[2 * h + 1] + bias.y);
                        const float lo = bf16_low(pre[i][j][h]), hi = bf16_high(pre[i][j][h]);
                        const float square_lo = lo * lo, square_hi = hi * hi;
                        row_part[i][h] += square_lo + square_hi;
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
        group_barrier(group);  // B: the routed codes and the first row sums are in place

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
            // group g after group g - 1's product of the same tile number, group 0 after the last group's of the tile
            // before
            if (group > 0) pair_barrier_wait(product_done_barrier(group - 1));
            else if (group_tile > 0) pair_barrier_wait(product_done_barrier(GROUPS - 1));
        }
        // ---- grad_normed_relu = (routed codes) @ W2 on the FP8 tensor cores, chunk by chunk as the first kernel
        float gnr[MT][8][4];
        #pragma unroll
        for (int i = 0; i < MT; i++)
            #pragma unroll
            for (int j = 0; j < 8; j++)
                #pragma unroll
                for (int e = 0; e < 4; e++) gnr[i][j][e] = 0.0f;
        #pragma unroll
        for (int chunk = 0; chunk < NCHUNK; chunk++) {
            uint32_t a[MT][4];
            #pragma unroll
            for (int i = 0; i < MT; i++) {
                const int r = 16 * i + (lane & 15);
                const int unit = 2 * chunk + (lane >> 4);
                ldmatrix_x4(a[i], sA_base + r * D + ((unit ^ (r & 7)) << 4));
            }
            const uint32_t chunk_base = sW2_base + chunk * D * KCHUNK;
            #pragma unroll
            for (int jj = 0; jj < 4; jj++) {
                uint32_t b[4];
                const int m = lane >> 3, r = lane & 7;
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
            // only where the next group will wait for it: it has this tile number (group 0: the next one)
            if (group_tile < arrive_limit) pair_barrier_arrive(product_done_barrier(group));
        }

        // ---- RMSNorm and ReLU backward, the first kernel's steps (slot_encoder.cu): with n = pre * rstd,
        // grad_scaled = grad_normed * gamma, grad_pre = rstd * (grad_scaled - n * <grad_scaled * n>)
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
                        // the code sums times 2^(the gradient's shift + W2's shift) are the bf16 path's sums; rounded
                        // to bf16 as a pair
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
        group_barrier(group);  // C: the second row sums are in place

        // ---- grad_pre_norm = bf16(rstd * (grad_scaled - normalized * <grad_scaled * normalized>)) -> b1's sums, and
        // as bf16 pairs (C layout) for the first layer's weight gradient
        uint32_t grad_pre[MT][8][2];
        #pragma unroll
        for (int i = 0; i < MT; i++)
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
                        const float normalized = (e == 0 ? bf16_low(pre[i][j][h]) : bf16_high(pre[i][j][h])) * rstd[i][h];
                        unrounded[e] = rstd[i][h] * (gnr[i][j][2 * h + e] - normalized * mean_grad_normalized);
                    }
                    grad_pre[i][j][h] = pack_bf16x2(unrounded[0], unrounded[1]);  // bf16_round of each, as a pair
                    acc_b1[j][0] += bf16_low(grad_pre[i][j][h]);
                    acc_b1[j][1] += bf16_high(grad_pre[i][j][h]);
                }
            }

        // ---- W1's gradient += grad_pre_norm^T @ x over the tile's rows: A (d x rows) is the transpose of the C
        // layout's 8 x 8 blocks (movmatrix), B (rows x features) the x tile read transposed
        {
            const int m = lane >> 3, r = lane & 7;
            #pragma unroll
            for (int i = 0; i < MT; i++) {
                uint32_t b[4];  // features 0-7 (rows 0-7, 8-15 of block i), then features 8-15
                ldmatrix_x4_trans(b, x_base + w2_code_offset(16 * i + (m & 1) * 8 + r, m >> 1));
                #pragma unroll
                for (int jj = 0; jj < 4; jj++) {
                    const uint32_t a[4] = {movmatrix_trans(grad_pre[i][2 * jj][0]), movmatrix_trans(grad_pre[i][2 * jj + 1][0]),
                                           movmatrix_trans(grad_pre[i][2 * jj][1]), movmatrix_trans(grad_pre[i][2 * jj + 1][1])};
                    mma_16816(acc_w1[jj][0], a, b[0], b[1]);
                    mma_16816(acc_w1[jj][1], a, b[2], b[3]);
                }
            }
        }
        tile = tile_after(tile, GROUPS * TILE_ROWS, S, inv_s, half_inv_s, total_rows);
        valid_count = next_valid_count;
    }

    // ---- epilogue: the per-thread sums over the lanes and the groups, one partial per block, summed in the group
    // areas of shared memory (free now)
    __syncthreads();
    float *sSum = (float *) (smem_raw + W2_BYTES + VECTOR_BYTES);
    float *sW1Sum = sSum;                  // [D][F_PAD]
    float *sB2Sum = sW1Sum + D * F_PAD;    // [D]
    float *sGammaSum = sB2Sum + D;
    float *sB1Sum = sGammaSum + D;
    // gamma and b1: column 64 wn + 8 j + 2 t + e of this thread, summed over the 8 lanes g (the warp's rows)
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
    // W1, gamma and b1: the groups add theirs in turn, the last first (sums in shared memory), group 0 writes the
    // block's partial: acc of group 0 + (acc of group 1 + (... + acc of the last group))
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
    // b2: the threads that convert pieces of batch row k of a tile hold features 8 piece + e; summed in the order group
    // 0 batch rows 0, 1, (2), then group 1's, ...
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
    // benchmark comparisons of whole updates (tools/cluster_bench.sbatch, SPC_BENCH_VARIANT_FLAGS): the first kernel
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
    // one block per SM (a block needs nearly all of an SM's shared memory), each with at least one tile per group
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
