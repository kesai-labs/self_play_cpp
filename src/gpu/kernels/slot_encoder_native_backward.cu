// Native FP8 backward pass of the 256-wide slot encoders with RMSNorm: the second kernel for that case (the first is
// bwd::slot_encoder_backward_kernel in slot_encoder.cu, which every other shape and mode uses).
// spc_slot_encoder_backward_main picks this one where it exists (native_bwd::supported) unless
// SpcSlotEncoderWeights::kernel asks for the first.
//
// Design:
//   - Two independent groups of 4 warps per block (warp w of a group owns columns [64 w, 64 w + 64)), taking turns on
//     the FP8 tensor-core product (ping-pong) so one group's tensor-core product overlaps the other group's norm math.
//   - W2^T's codes stay in shared memory for the whole kernel (64 KiB, the first kernel's chunk layout).
//   - 1-row valid-slot packing: each group scans its contiguous range of batch rows, skipping every invalid slot
//     (s >= valid_count, which contributes identically zero to every gradient when grad_scale is finite), and packs
//     32 valid (batch_row, slot) pairs densely into each tile. The group's very first valid slot starts at tile offset
//     (first_b * S) % 8 so single-batch-row inputs retain their exact (row % 8) lane alignment (matching the first
//     kernel bit-for-bit on test_fp8 single-row checks).
//   - Asynchronous cp.async prefetch of the next packed tile's x, grad_pooled (bi=0..3), and argmax (bi=0..3) overlaps
//     GEMM3 + RMSNorm + W1 GEMM by reusing the 4 KiB sBuf region after Barrier B (when sA routing is complete).
//   - The first layer's weight gradient fuses grad_pre_norm computation with movmatrix + mma_16816 per (i, jj) block,
//     eliminating the 32-register grad_pre array.
#include "gpu/kernels/fp8_common.cuh"
#include "gpu/kernels/kernel_common.cuh"
#include "gpu/kernels/reduce.cuh"
#include "gpu/kernels/slot_encoder_common.cuh"

namespace native_bwd {

namespace {

constexpr int D = 256;                        // encoder width
constexpr int F_PAD = 16;                     // padded features of the first layer
constexpr int TILE_ROWS = 32;                 // valid slots per packed tile (two m16 blocks per warp)
constexpr int MT = TILE_ROWS / 16;            // m16 blocks of a tile (2)
constexpr int GROUPS = 2;                     // independent warp groups per block
constexpr int GROUP_WARPS = D / 64;           // warp w owns columns [64 w, 64 w + 64)
constexpr int GROUP_THREADS = 32 * GROUP_WARPS;
constexpr int THREADS = GROUPS * GROUP_THREADS;
constexpr int MIN_SLOTS = 16;
constexpr int MAX_SLOTS = 255;
constexpr int KCHUNK = 32;                    // features of W2^T per chunk (one m16n8k32 step)
constexpr int NCHUNK = D / KCHUNK;
constexpr int PIECES_PER_BATCH_ROW = D / 8;   // 16-byte pieces of a batch row's bf16 gradient
constexpr int SCAN_STEP = GROUP_THREADS;      // 128 batch rows scanned in parallel per refill
constexpr int QUEUE_CAP = SCAN_STEP + TILE_ROWS;  // up to 31 leftover + 128 new non-empty batch rows

// Metadata for one packed 32-row tile (shared memory, double-buffered per group).
struct alignas(16) TileMeta {
    int32_t b_row[TILE_ROWS];   // distinct batch rows touched by this tile (up to 32)
    uint8_t row_bi[TILE_ROWS];  // index into b_row for tile row r (0xFF = empty padding row)
    uint8_t row_s[TILE_ROWS];   // slot index 0..S-1 for tile row r
    uint8_t b_slo[TILE_ROWS];   // inclusive start slot of batch bi in this tile
    uint8_t b_shi[TILE_ROWS];   // exclusive end slot (clamped to valid_count) of batch bi in this tile
    int n_batches;              // number of distinct batch rows in this tile (1..32)
    int queue_pos;              // QueueState::q_pos behind this tile: what the refill decision of its tile reads
    int _pad[2];
};

// Per-group shared queue state. Thread 0 of the group (gtid == 0) is its only writer between two refills, while it
// builds the next tile's metadata (build_tile_meta), and its only reader there. The other threads read it in
// refill_batch_buf alone, which they enter together and where it is at rest until the first barrier.
//
// No thread may steer its control flow by a read of this state in the tile loop. The loop's refill decision did
// (`q_count - sState->q_pos < TILE_ROWS`) until 2026-12-02, in the same barrier interval in which thread 0 advances
// q_pos: at the one tile of a refill cycle whose successor takes the queue below TILE_ROWS, a warp that reached the
// decision after thread 0 had built that successor saw the advanced position and refilled alone. (In the hang whose
// block was read out it was the group's second warp, whose cp.async copies bring the later rows of a tile and with
// them, more often than the first warp's, a batch row that is new.) The named barrier of a group counts arrivals,
// whatever their place in the code, so from there on that warp ran out of step with its group, and the block never
// left the kernel: every rank of a training then waited in the next all-reduce (job 12344, README.md section 6.12).
// The decision reads TileMeta::queue_pos of the tile at work instead: written before the barrier that every thread
// passed to get here, and not written again before every thread has passed barrier A of this tile.
struct alignas(16) QueueState {
    int q_pos;     // index of current batch row in sBatchB / sBatchVC
    int cur_s;     // next slot to emit from sBatchB[q_pos]
    int r_pad;     // initial padding rows (only nonzero on tile 0)
    int _pad;
};

// Shared memory layout (bytes):
//   [W2_BYTES] W2^T codes, chunk-major [NCHUNK][D][KCHUNK], rows by w2_code_offset
//   [VECTOR_BYTES] gamma and b1 (float32)
//   [BLOCK_META_BYTES] sGroupTiles[GROUPS]
//   [GROUPS * GROUP_BYTES] per-group workspace:
//     sA [TILE_ROWS][D] (swizzled 16-byte units), sX [2][TILE_ROWS][F_PAD] bf16,
//     sBuf (4096 B: sCodesLo[4*D] | sArgmaxLo[4*D] | sStageGrad[4*2*D] overlaid with sCodesHi+sArgmaxHi),
//     sRed [2][GROUP_WARPS][TILE_ROWS] float32,
//     sBatchB[QUEUE_CAP] + sBatchVC[QUEUE_CAP] + sWarpCount[4] + QueueState,
//     sMeta [2] TileMeta.
constexpr int W2_BYTES = D * D;
constexpr int VECTOR_BYTES = 2 * D * 4;
constexpr int BLOCK_META_BYTES = 16;
constexpr int A_BYTES = TILE_ROWS * D;
constexpr int X_BYTES = TILE_ROWS * F_PAD * 2;
constexpr int BUF_BYTES = 4 * D + 4 * D + 4 * D * 2;  // 4096 B
constexpr int RED_BYTES = 2 * GROUP_WARPS * TILE_ROWS * 4;
constexpr int QUEUE_B_BYTES = QUEUE_CAP * 4;   // 640 B
constexpr int QUEUE_VC_BYTES = QUEUE_CAP;      // 160 B
constexpr int QUEUE_EXTRA_BYTES = 16 + (int) sizeof(QueueState);  // sWarpCount[4] + QueueState = 32 B
constexpr int QUEUE_BYTES = (QUEUE_B_BYTES + QUEUE_VC_BYTES + QUEUE_EXTRA_BYTES + 15) & ~15;
constexpr int META_BYTES = (int) ((sizeof(TileMeta) + 15) & ~15);
constexpr int GROUP_A = 0;
constexpr int GROUP_X = GROUP_A + A_BYTES;
constexpr int GROUP_BUF = GROUP_X + 2 * X_BYTES;
constexpr int GROUP_RED = GROUP_BUF + BUF_BYTES;
constexpr int GROUP_QUEUE = GROUP_RED + RED_BYTES;
constexpr int GROUP_META = GROUP_QUEUE + QUEUE_BYTES;
constexpr int GROUP_BYTES = GROUP_META + 2 * META_BYTES;
constexpr int SMEM_BYTES = W2_BYTES + VECTOR_BYTES + BLOCK_META_BYTES + GROUPS * GROUP_BYTES;
static_assert(GROUP_BYTES % 16 == 0, "16-byte alignment per group");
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
__device__ __forceinline__ uint32_t bytes_equal_mask(uint32_t a, uint32_t b) {
    const uint32_t x = a ^ b;
    const uint32_t not_zero = ((x & 0x7F7F7F7Fu) + 0x7F7F7F7Fu) | x;
    uint32_t mask;
    asm("prmt.b32 %0, %1, 0, 0xBA98;" : "=r"(mask) : "r"(~not_zero & 0x80808080u));
    return mask;
}
__device__ __forceinline__ float bf16_low(uint32_t pair) { return __uint_as_float(pair << 16); }
__device__ __forceinline__ float bf16_high(uint32_t pair) { return __uint_as_float(pair & 0xFFFF0000u); }

// Builds TileMeta for the next packed 32-row tile purely from shared-memory sBatchB / sBatchVC (called by gtid == 0),
// and leaves the queue position behind that tile in it (TileMeta::queue_pos, see QueueState).
__device__ __forceinline__ void build_tile_meta(TileMeta *meta, QueueState *state, const int32_t *sBatchB,
                                                const uint8_t *sBatchVC, int q_count, const SpcSlotInput &input, int S,
                                                bool not_finite) {
    int r = 0;
    const int pad = state->r_pad;
    state->r_pad = 0;
    for (; r < pad; r++) {
        meta->row_bi[r] = 0xFFu;
        meta->row_s[r] = 0u;
    }
    int q_pos = state->q_pos;
    int cur_s = state->cur_s;
    int n_batches = 0;
    while (r < TILE_ROWS && q_pos < q_count) {
        const int32_t b = sBatchB[q_pos];
        const int eff_vc = not_finite ? S : (int) sBatchVC[q_pos];
        const int vc = not_finite ? input_valid_count(input, b) : eff_vc;
        const int take = (eff_vc - cur_s) < (TILE_ROWS - r) ? (eff_vc - cur_s) : (TILE_ROWS - r);
        const uint8_t bi = (uint8_t) n_batches++;
        meta->b_row[bi] = b;
        meta->b_slo[bi] = (uint8_t) cur_s;
        const int shi = cur_s + take;
        meta->b_shi[bi] = (uint8_t) (shi < vc ? shi : vc);
        for (int k = 0; k < take; k++) {
            meta->row_bi[r + k] = bi;
            meta->row_s[r + k] = (uint8_t) (cur_s + k);
        }
        r += take;
        cur_s += take;
        if (cur_s >= eff_vc) {
            q_pos++;
            cur_s = 0;
        }
    }
    for (; r < TILE_ROWS; r++) {
        meta->row_bi[r] = 0xFFu;
        meta->row_s[r] = 0u;
    }
    meta->n_batches = n_batches;
    meta->queue_pos = q_pos;
    state->q_pos = q_pos;
    state->cur_s = cur_s;
}

// GRAD_FORMAT: the format of the pooled gradient's codes (SPC_FP8_E4M3 or SPC_FP8_E5M2).
template <int GRAD_FORMAT>
__global__ void __launch_bounds__(THREADS, 1)
backward_kernel(SpcSlotInput input, const uint16_t *__restrict__ w1, const float *__restrict__ b1,
                const float *__restrict__ gamma, const uint8_t *__restrict__ w2t_fp8,
                const int32_t *__restrict__ w2_fp8_shift, const uint32_t *__restrict__ grad_amax,
                const uint8_t *__restrict__ argmax, const uint16_t *__restrict__ grad_pooled, int64_t grad_row_stride,
                int batch_row_count, float *__restrict__ grad_w1_partial, float *__restrict__ grad_b2_partial,
                float *__restrict__ grad_gamma_partial, float *__restrict__ grad_b1_partial) {
    const int S = input.slot_count;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    unsigned char *sW2 = smem_raw;
    float *sGamma = (float *) (smem_raw + W2_BYTES);
    float *sB1 = sGamma + D;
    int *sGroupTiles = (int *) (smem_raw + W2_BYTES + VECTOR_BYTES);
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int group = tid / GROUP_THREADS;
    const int gtid = tid % GROUP_THREADS;   // thread in the group (0..127)
    const int wn = gtid / 32;               // the warp's 64 columns (0..3)
    const int g = lane >> 2, t = lane & 3;  // mma fragment coordinates
    unsigned char *group_smem = smem_raw + W2_BYTES + VECTOR_BYTES + BLOCK_META_BYTES + group * GROUP_BYTES;
    unsigned char *sA = group_smem + GROUP_A;
    unsigned char *sBuf = group_smem + GROUP_BUF;
    unsigned char *sCodesLo = sBuf;                 // [4][D] = 1024 B
    unsigned char *sArgmaxLo = sBuf + 4 * D;        // [4][D] = 1024 B
    unsigned char *sStageGrad = sBuf + 8 * D;       // [4][2*D] = 2048 B (async prefetched grad_pooled for bi=0..3)
    unsigned char *sCodesHi = sBuf + 8 * D;         // [4][D] = 1024 B (overlaid when n_batches > 4)
    unsigned char *sArgmaxHi = sBuf + 12 * D;       // [4][D] = 1024 B
    float *sRed = (float *) (group_smem + GROUP_RED);  // [2][GROUP_WARPS][TILE_ROWS]
    int32_t *sBatchB = (int32_t *) (group_smem + GROUP_QUEUE);
    uint8_t *sBatchVC = (uint8_t *) (sBatchB + QUEUE_CAP);
    int *sWarpCount = (int *) (group_smem + GROUP_QUEUE + QUEUE_B_BYTES + QUEUE_VC_BYTES);
    QueueState *sState = (QueueState *) (sWarpCount + 4);
    TileMeta *sMeta0 = (TileMeta *) (group_smem + GROUP_META);
    TileMeta *sMeta1 = (TileMeta *) (group_smem + GROUP_META + META_BYTES);

    // Block's contiguous share of batch rows, split evenly between the two groups.
    const int block_share = batch_row_count / gridDim.x, block_extra = batch_row_count % gridDim.x;
    const int block_b_begin = blockIdx.x * block_share + (blockIdx.x < block_extra ? blockIdx.x : block_extra);
    const int block_b_end = block_b_begin + block_share + (blockIdx.x < block_extra ? 1 : 0);
    const int block_b_mid = block_b_begin + (block_b_end - block_b_begin + 1) / 2;
    const int group_b_begin = group == 0 ? block_b_begin : block_b_mid;
    const int group_b_end = group == 0 ? block_b_mid : block_b_end;

    // ---- once per block: W2^T's codes and the vectors into shared memory
    for (int piece = tid; piece < W2_BYTES / 16; piece += THREADS) {
        const int chunk = piece / (D * 2), n = (piece / 2) % D, half = piece % 2;
        cp_async16(smem_u32(sW2 + chunk * D * KCHUNK + w2_code_offset(n, half)), w2t_fp8 + (int64_t) piece * 16);
    }
    cp_async_commit();
    for (int i = tid; i < D; i += THREADS) {
        sGamma[i] = gamma[i];
        sB1[i] = b1[i];
    }
    const uint32_t *w1_words = (const uint32_t *) w1;
    const Fp8TensorScale grad_scale = fp8_tensor_scale(*grad_amax, GRAD_FORMAT);
    const float product_scale = ldexpf(1.0f, grad_scale.shift + *w2_fp8_shift);

    // Count total valid slots and find first non-empty batch row in this group's range (overlapped with W2^T cp.async).
    {
        int local_valid = 0;
        int local_first = batch_row_count;
        if (grad_scale.not_finite || input.counts == nullptr) {
            if (gtid == 0 && group_b_begin < group_b_end) {
                local_valid = (group_b_end - group_b_begin) * S;
                local_first = group_b_begin;
            }
        } else {
            for (int b = group_b_begin + gtid; b < group_b_end; b += GROUP_THREADS) {
                const int vc = input_valid_count(input, b);
                if (vc > 0) {
                    local_valid += vc;
                    if (b < local_first) local_first = b;
                }
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            local_valid += __shfl_xor_sync(0xffffffffu, local_valid, off);
            const int other_first = __shfl_xor_sync(0xffffffffu, local_first, off);
            if (other_first < local_first) local_first = other_first;
        }
        if (lane == 0) {
            sWarpCount[wn] = local_valid;
            sBatchB[wn] = local_first;  // temporary scratch before queue fills
        }
        group_barrier(group);
        if (gtid == 0) {
            const int total_valid = sWarpCount[0] + sWarpCount[1] + sWarpCount[2] + sWarpCount[3];
            int first_b = sBatchB[0];
            #pragma unroll
            for (int w = 1; w < GROUP_WARPS; w++) {
                if (sBatchB[w] < first_b) first_b = sBatchB[w];
            }
            const int r_pad = total_valid > 0 ? (int) (((int64_t) first_b * S) & 7) : 0;
            sGroupTiles[group] = total_valid > 0 ? (r_pad + total_valid + TILE_ROWS - 1) / TILE_ROWS : 0;
            sState->q_pos = 0;
            sState->cur_s = 0;
            sState->r_pad = r_pad;
        }
        group_barrier(group);
    }

    // Parallel refill of this group's non-empty batch-row buffer (128 batch rows scanned per iteration).
    int scan_b = group_b_begin;
    int q_count = 0;
    auto refill_batch_buf = [&]() {
        const int cur_pos = sState->q_pos;
        const int leftover = q_count - cur_pos;
        int32_t saved_b = 0;
        uint8_t saved_vc = 0u;
        if (gtid < leftover) {
            saved_b = sBatchB[cur_pos + gtid];
            saved_vc = sBatchVC[cur_pos + gtid];
        }
        group_barrier(group);
        if (gtid < leftover) {
            sBatchB[gtid] = saved_b;
            sBatchVC[gtid] = saved_vc;
        }
        if (gtid == 0) sState->q_pos = 0;
        q_count = leftover;
        while (q_count < TILE_ROWS && scan_b < group_b_end) {
            const int b = scan_b + gtid;
            int vc = 0;
            if (b < group_b_end) {
                vc = (grad_scale.not_finite || input.counts == nullptr) ? S : input_valid_count(input, b);
            }
            const bool act = vc > 0;
            const uint32_t mask = __ballot_sync(0xffffffffu, act);
            const int w_cnt = __popc(mask);
            const int w_rank = __popc(mask & ((1u << lane) - 1u));
            if (lane == 0) sWarpCount[wn] = w_cnt;
            group_barrier(group);
            int w_base = 0;
            #pragma unroll
            for (int w = 0; w < GROUP_WARPS; w++) {
                if (w < wn) w_base += sWarpCount[w];
            }
            const int added = sWarpCount[0] + sWarpCount[1] + sWarpCount[2] + sWarpCount[3];
            if (act) {
                const int idx = q_count + w_base + w_rank;
                sBatchB[idx] = b;
                sBatchVC[idx] = (uint8_t) vc;
            }
            q_count += added;
            scan_b += SCAN_STEP;
            group_barrier(group);
        }
    };

    // Fill initial batch buffer and build tile 0's metadata before the single block-wide sync for W2^T.
    refill_batch_buf();
    if (gtid == 0 && q_count > 0) {
        build_tile_meta(sMeta0, sState, sBatchB, sBatchVC, q_count, input, S, grad_scale.not_finite);
    }
    cp_async_wait_all();
    __syncthreads();  // W2^T, vectors, sGroupTiles, and tile 0's TileMeta are in place

    const int my_tiles = sGroupTiles[group];
    const int other_tiles = sGroupTiles[1 - group];
    const int base_bi = gtid / PIECES_PER_BATCH_ROW;
    const int piece = gtid % PIECES_PER_BATCH_ROW;

    // Issue cp.async of x_tile, grad_pooled (bi=0..3), and argmax (bi=0..3) into shared memory.
    auto issue_tile_copies = [&](const TileMeta *meta, int dst_parity) {
        unsigned char *x_tile = group_smem + GROUP_X + dst_parity * X_BYTES;
        if (gtid < TILE_ROWS * 2) {
            const int r = gtid >> 1, half = gtid & 1;
            unsigned char *dst = x_tile + w2_code_offset(r, half);
            const uint8_t bi = meta->row_bi[r];
            if (bi != 0xFFu) {
                const uint32_t row = (uint32_t) ((int64_t) meta->b_row[bi] * S + (int64_t) meta->row_s[r]);
                cp_async16(smem_u32(dst), slot_input_pair(input, row, F_PAD) + half * 8);
            } else {
                *(uint4 *) dst = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (base_bi < meta->n_batches) {
            const int64_t batch_row = (int64_t) meta->b_row[base_bi];
            cp_async16(smem_u32(sStageGrad + (base_bi * D + piece * 8) * 2),
                       grad_pooled + batch_row * grad_row_stride + piece * 8);
            cp_async8(smem_u32(sArgmaxLo + base_bi * D + piece * 8), argmax + batch_row * D + piece * 8);
        }
        cp_async_commit();
    };

    if (my_tiles > 0) issue_tile_copies(sMeta0, 0);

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

    const uint32_t sA_base = smem_u32(sA);
    const uint32_t sW2_base = smem_u32(sW2);
    int parity = 0;
    for (int group_tile = 0; group_tile < my_tiles; group_tile++, parity ^= 1) {
        const TileMeta *meta = parity == 0 ? sMeta0 : sMeta1;
        TileMeta *next_meta = parity == 0 ? sMeta1 : sMeta0;
        const uint32_t x_base = smem_u32(group_smem + GROUP_X + parity * X_BYTES);

        // Helper to convert one batch row (raw grad_pooled + slots argmax) -> sCodes + acc_b2.
        auto convert_batch = [&](uint4 raw, uint2 slots, int slo, int shi, unsigned char *codes_dst) {
            const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
            uint32_t codes[4];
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
                if (slot_lo >= slo && slot_lo < shi) acc_b2[2 * q] += value_lo;
                if (slot_hi >= slo && slot_hi < shi) acc_b2[2 * q + 1] += value_hi;
            }
            *(uint2 *) codes_dst = make_uint2(codes[0] | (codes[1] << 16), codes[2] | (codes[3] << 16));
        };

        // Wait for this tile's prefetched x_tile, sStageGrad[0..3], and sArgmaxLo[0..3].
        cp_async_wait_all();

        const int n_batches = meta->n_batches;
        if (base_bi < n_batches) {
            const uint4 raw = *(const uint4 *) (sStageGrad + (base_bi * D + piece * 8) * 2);
            const uint2 slots = *(const uint2 *) (sArgmaxLo + base_bi * D + piece * 8);
            convert_batch(raw, slots, (int) meta->b_slo[base_bi], (int) meta->b_shi[base_bi],
                          sCodesLo + base_bi * D + piece * 8);
        }
        // If tile touches 5+ batch rows, overlay sCodesHi/sArgmaxHi over sStageGrad for bi=4..min(n_batches,8)-1.
        if (n_batches > 4) {
            group_barrier(group);
            const int bi = base_bi + 4;
            if (bi < n_batches) {
                const int64_t batch_row = (int64_t) meta->b_row[bi];
                const uint4 raw = *(const uint4 *) (grad_pooled + batch_row * grad_row_stride + piece * 8);
                const uint2 slots = *(const uint2 *) (argmax + batch_row * D + piece * 8);
                *(uint2 *) (sArgmaxHi + base_bi * D + piece * 8) = slots;
                convert_batch(raw, slots, (int) meta->b_slo[bi], (int) meta->b_shi[bi],
                              sCodesHi + base_bi * D + piece * 8);
            }
        }
        // Build next_meta purely from shared-memory sBatchB/sBatchVC (refill only once every ~50 tiles). The queue
        // position comes from this tile's metadata, never from sState, which thread 0 advances below (QueueState).
        if (group_tile + 1 < my_tiles) {
            if (q_count - meta->queue_pos < TILE_ROWS && scan_b < group_b_end) refill_batch_buf();
            if (gtid == 0) {
                build_tile_meta(next_meta, sState, sBatchB, sBatchVC, q_count, input, S, grad_scale.not_finite);
            }
        }
        group_barrier(group);  // A: sCodes, sArgmax, x_tile[parity], and next_meta are in place

        // ---- Route pooled gradient codes to the 32 packed tile rows.
        {
            const int unit = gtid & 15;
            const int k = gtid >> 4;  // 0..7 (== r & 7)
            #pragma unroll
            for (int q = 0; q < TILE_ROWS / 8; q++) {
                const int r = k + 8 * q;
                uint4 out = make_uint4(0u, 0u, 0u, 0u);
                const uint8_t bi = meta->row_bi[r];
                if (bi != 0xFFu) {
                    if (grad_scale.not_finite) {
                        out = make_uint4(0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
                    } else if (bi < 8) {
                        const unsigned char *c_base = bi < 4 ? sCodesLo + bi * D : sCodesHi + (bi - 4) * D;
                        const unsigned char *a_base = bi < 4 ? sArgmaxLo + bi * D : sArgmaxHi + (bi - 4) * D;
                        const uint4 codes = *(const uint4 *) (c_base + unit * 16);
                        const uint4 slots = *(const uint4 *) (a_base + unit * 16);
                        const uint32_t slot4 = (uint32_t) meta->row_s[r] * 0x01010101u;
                        out.x = codes.x & bytes_equal_mask(slots.x, slot4);
                        out.y = codes.y & bytes_equal_mask(slots.y, slot4);
                        out.z = codes.z & bytes_equal_mask(slots.z, slot4);
                        out.w = codes.w & bytes_equal_mask(slots.w, slot4);
                    }
                }
                *(uint4 *) (sA + r * D + ((unit ^ k) << 4)) = out;
            }
            // Ultra-rare fallback (< 0.01% of tiles): tile touches > 8 distinct batch rows -> process in passes of 4.
            if (n_batches > 8) {
                for (int b_base = 8; b_base < n_batches; b_base += 4) {
                    group_barrier(group);
                    const int bi = b_base + base_bi;
                    if (bi < n_batches) {
                        const int64_t batch_row = (int64_t) meta->b_row[bi];
                        const uint4 raw = *(const uint4 *) (grad_pooled + batch_row * grad_row_stride + piece * 8);
                        const uint2 slots = *(const uint2 *) (argmax + batch_row * D + piece * 8);
                        *(uint2 *) (sArgmaxLo + base_bi * D + piece * 8) = slots;
                        convert_batch(raw, slots, (int) meta->b_slo[bi], (int) meta->b_shi[bi],
                                      sCodesLo + base_bi * D + piece * 8);
                    }
                    group_barrier(group);
                    if (!grad_scale.not_finite) {
                        #pragma unroll
                        for (int q = 0; q < TILE_ROWS / 8; q++) {
                            const int r = k + 8 * q;
                            const uint8_t bi_r = meta->row_bi[r];
                            if (bi_r != 0xFFu && (int) bi_r >= b_base && (int) bi_r < b_base + 4) {
                                const int loc = (int) bi_r - b_base;
                                const uint4 codes = *(const uint4 *) (sCodesLo + loc * D + unit * 16);
                                const uint4 slots = *(const uint4 *) (sArgmaxLo + loc * D + unit * 16);
                                const uint32_t slot4 = (uint32_t) meta->row_s[r] * 0x01010101u;
                                uint4 out;
                                out.x = codes.x & bytes_equal_mask(slots.x, slot4);
                                out.y = codes.y & bytes_equal_mask(slots.y, slot4);
                                out.z = codes.z & bytes_equal_mask(slots.z, slot4);
                                out.w = codes.w & bytes_equal_mask(slots.w, slot4);
                                *(uint4 *) (sA + r * D + ((unit ^ k) << 4)) = out;
                            }
                        }
                    }
                }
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
            for (int j = 0; j < 8; j++) {
                const int n = 64 * wn + 8 * j + g;
                const uint32_t w1_0 = w1_words[n * (F_PAD / 2) + t];
                const uint32_t w1_1 = w1_words[n * (F_PAD / 2) + 4 + t];
                const float2 bias = *(const float2 *) &sB1[64 * wn + 8 * j + 2 * t];
                #pragma unroll
                for (int i = 0; i < MT; i++) {
                    float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    mma_16816(c, a[i], w1_0, w1_1);
                    #pragma unroll
                    for (int h = 0; h < 2; h++) {
                        pre[i][j][h] = pack_bf16x2(c[2 * h] + bias.x, c[2 * h + 1] + bias.y);
                        const float lo = bf16_low(pre[i][j][h]), hi = bf16_high(pre[i][j][h]);
                        row_part[i][h] += lo * lo + hi * hi;
                    }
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
        group_barrier(group);  // B: sA and row sums are in place; sCodes/sArgmax/sStageGrad are now free

        // Prefetch next tile's x_tile, grad_pooled (bi=0..3), and argmax (bi=0..3) overlapped behind GEMM3+RMSNorm+W1.
        if (group_tile + 1 < my_tiles) issue_tile_copies(next_meta, parity ^ 1);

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
            if (group == 0) {
                if (group_tile > 0 && group_tile - 1 < other_tiles) pair_barrier_wait(product_done_barrier(1));
            } else {
                if (group_tile < other_tiles) pair_barrier_wait(product_done_barrier(0));
            }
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
            if (group == 0) {
                if (group_tile < other_tiles) pair_barrier_arrive(product_done_barrier(0));
            } else {
                if (group_tile + 1 < other_tiles) pair_barrier_arrive(product_done_barrier(1));
            }
        }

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
        group_barrier(group);  // C: the second row sums are in place

        // ---- Fused grad_pre_norm + W1's gradient += grad_pre_norm^T @ x
        {
            const int m = lane >> 3, r = lane & 7;
            #pragma unroll
            for (int i = 0; i < MT; i++) {
                uint32_t b[4];  // features 0-7 (rows 0-7, 8-15 of block i), then features 8-15
                ldmatrix_x4_trans(b, x_base + w2_code_offset(16 * i + (m & 1) * 8 + r, m >> 1));
                float mean_gn[2];
                #pragma unroll
                for (int h = 0; h < 2; h++) {
                    float s = 0.0f;
                    #pragma unroll
                    for (int w = 0; w < GROUP_WARPS; w++) s += sRed[(GROUP_WARPS + w) * TILE_ROWS + 16 * i + 8 * h + g];
                    mean_gn[h] = s / (float) D;
                }
                #pragma unroll
                for (int jj = 0; jj < 4; jj++) {
                    uint32_t gp[2][2];
                    #pragma unroll
                    for (int dj = 0; dj < 2; dj++) {
                        const int j = 2 * jj + dj;
                        #pragma unroll
                        for (int h = 0; h < 2; h++) {
                            const float n0 = bf16_low(pre[i][j][h]) * rstd[i][h];
                            const float n1 = bf16_high(pre[i][j][h]) * rstd[i][h];
                            const float u0 = rstd[i][h] * (gnr[i][j][2 * h] - n0 * mean_gn[h]);
                            const float u1 = rstd[i][h] * (gnr[i][j][2 * h + 1] - n1 * mean_gn[h]);
                            gp[dj][h] = pack_bf16x2(u0, u1);
                            acc_b1[j][0] += bf16_low(gp[dj][h]);
                            acc_b1[j][1] += bf16_high(gp[dj][h]);
                        }
                    }
                    const uint32_t a[4] = {movmatrix_trans(gp[0][0]), movmatrix_trans(gp[1][0]),
                                           movmatrix_trans(gp[0][1]), movmatrix_trans(gp[1][1])};
                    mma_16816(acc_w1[jj][0], a, b[0], b[1]);
                    mma_16816(acc_w1[jj][1], a, b[2], b[3]);
                }
            }
        }
    }

    // ---- epilogue: the per-thread sums over the lanes and the groups, one partial per block, summed in the group
    // areas of shared memory (free now)
    __syncthreads();
    float *sSum = (float *) (smem_raw + W2_BYTES + VECTOR_BYTES + BLOCK_META_BYTES);
    float *sW1Sum = sSum;                  // [D][F_PAD]
    float *sB2Sum = sW1Sum + D * F_PAD;    // [D]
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
    // b2: 4 threads per group share each 8-feature piece (base_bi = 0..3)
    for (int i = tid; i < D; i += THREADS) sB2Sum[i] = 0.0f;
    __syncthreads();
    for (int source = 0; source < GROUPS * 4; source++) {
        if (group == source / 4 && base_bi == source % 4) {
            #pragma unroll
            for (int e = 0; e < 8; e++) sB2Sum[8 * piece + e] += acc_b2[e];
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
           weights.norm == SPC_ENCODER_NORM_RMS && input.slot_count >= MIN_SLOTS && input.slot_count <= MAX_SLOTS;
}

cudaError_t launch(cudaStream_t stream, const SpcSlotEncoderWeights &weights, const SpcSlotInput &input, int row_count,
                   const uint16_t *grad_pooled, int64_t grad_row_stride, const SpcSlotEncoderFp8Gradient &fp8_gradient,
                   const uint8_t *argmax, const SpcSlotEncoderScratch &scratch, int sm_count, int *block_count_out) {
    const int blocks_by_rows = (row_count + GROUPS - 1) / GROUPS;
    const int blocks = blocks_by_rows < sm_count ? blocks_by_rows : sm_count;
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
            fp8_gradient.amax_bits, argmax, grad_pooled, grad_row_stride, row_count, scratch.w1_partial, vec,      \
            vec + vec_stride, vec + 3 * vec_stride);                                                               \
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
