// Native FP8 forward pass of the 256-wide slot encoders with RMSNorm: the second kernel for that case (the first is
// fwd::slot_encoder_forward_kernel in slot_encoder.cu, which every other shape and mode uses).
// spc_slot_encoder_forward_with_mask picks this one where it exists (native_fwd::supported) unless
// SpcSlotEncoderWeights::kernel asks for the first.
//
// Why a second kernel: the first runs a block of 64 batch rows per launch block (16 warps, one block per SM) through
// the slots one at a time, with block-wide barriers around every phase and W2's codes streamed in eight chunks per
// slot (a barrier per chunk, and 64 KiB of L2 traffic per 64 rows and slot), so the tensor cores wait while the warps
// do the norm and the other way round (the same pattern Nsight Compute showed in the first backward kernel,
// PLAN.md 2026-11-23/24).
//
// What this kernel does instead:
//   - persistent blocks of GROUPS independent groups of 4 warps (warp w of a group owns the outputs [64 w, 64 w + 64));
//     a group owns 16 batch rows at a time (a work item) and walks their slots, one tile of 16 rows per slot, with
//     three named barriers of its own per tile, keeping the running maximum and its slot in registers;
//   - W2's codes stay in shared memory for the whole kernel (64 KiB);
//   - the second-layer products of the groups take turns (as in slot_encoder_native_backward.cu).
// The pre-norm values of a tile live in shared memory as in the first kernel, and the e4m3 codes of a row are written
// over the start of that row's pre-norm values once its 8 norm threads have read them (that is what lets three groups
// fit next to W2).
//
// Numbers: the first kernel's operations in its order: the first layer (one m16n8k16 product per 16 rows and 8
// outputs), the norm per row by 8 threads (the same columns per thread, the same sums and butterfly), the codes, the
// second layer's eight k32 steps, the scale and the bias, the running maximum and arg-max. Pooled values, arg-max slots
// and stored codes are the first kernel's bit for bit (tests/gpu/test_fp8.cpp compares them).
#include "gpu/kernels/fp8_common.cuh"
#include "gpu/kernels/kernel_common.cuh"
#include "gpu/kernels/slot_encoder_common.cuh"

namespace native_fwd {

namespace {

constexpr int D = 256;                        // encoder width
constexpr int F_PAD = 16;                     // padded features of the first layer
constexpr int ITEM_ROWS = 16;                 // batch rows of a work item (and rows of a tile: one m16 block)
constexpr int BLOCK_B = SPC_SLOT_INPUT_BLOCK_ROWS;  // the batch-row blocks of SpcSlotInput::x_by_block
static_assert(BLOCK_B % ITEM_ROWS == 0, "a work item is one part of an input block");
// SPC_NATIVE_FORWARD_GROUPS: independent warp groups per block (2: up to 255 registers per thread; 3: 168)
#ifndef SPC_NATIVE_FORWARD_GROUPS
#define SPC_NATIVE_FORWARD_GROUPS 3
#endif
constexpr int GROUPS = SPC_NATIVE_FORWARD_GROUPS;
static_assert(GROUPS == 2 || GROUPS == 3, "two or three groups");
constexpr int GROUP_WARPS = D / 64;
constexpr int GROUP_THREADS = 32 * GROUP_WARPS;
constexpr int THREADS = GROUPS * GROUP_THREADS;
constexpr int KCHUNK = 32;                    // inputs per k32 step of the second layer
constexpr int NCHUNK = D / KCHUNK;
constexpr int TPR = D / 32;                   // norm threads per row (32 columns each), as in the first kernel
static_assert(ITEM_ROWS * TPR == GROUP_THREADS, "one norm pass covers the tile");
constexpr int LDX = F_PAD + 8;                // bf16 per sX row (the first kernel's padding)
constexpr int LDA = D + 8;                    // bf16 per sAct row (the first kernel's padding: rows 528 bytes apart)
constexpr int ROW_BYTES = LDA * 2;

// Shared memory, in bytes: W2's codes (chunk-major [NCHUNK][D][KCHUNK], rows by w2_code_offset), gamma in the norm
// pass's order, b1 and b2 (float32); per group the tile's pre-norm values [ITEM_ROWS][LDA] bf16 (row r's codes over
// its first D bytes once normalized) and the x tiles, double buffered ([ITEM_ROWS][LDX] bf16).
constexpr int W2_BYTES = D * D;
constexpr int PARAM_BYTES = 3 * D * 4;
constexpr int ACT_BYTES = ITEM_ROWS * ROW_BYTES;
constexpr int X_BYTES = ITEM_ROWS * LDX * 2;
constexpr int GROUP_ACT = 0;
constexpr int GROUP_X = GROUP_ACT + ACT_BYTES;
constexpr int GROUP_BYTES = GROUP_X + 2 * X_BYTES;
constexpr int SMEM_BYTES = W2_BYTES + PARAM_BYTES + GROUPS * GROUP_BYTES;
static_assert(GROUP_BYTES % 16 == 0 && ROW_BYTES % 16 == 0, "16-byte copies and fragments stay aligned");
static_assert(SMEM_BYTES <= 101376, "within the 99 KiB of shared memory a block may have on sm_120");

__device__ __forceinline__ void group_barrier(int group) {
    asm volatile("bar.sync %0, %1;" ::"r"(group + 1), "n"(GROUP_THREADS) : "memory");
}
// The second-layer products take turns as in slot_encoder_native_backward.cu, in the order (group 0, tile 0), (1, 0),
// ..., (0, 1), (1, 1), ...: group g > 0 starts the product of its k-th tile when group g - 1's k-th is done, group 0
// its k-th when the k - 1-th of the last group that has one is done. The groups get whole work items of S tiles, so a
// later group may have S tiles fewer than group 0, or none (a rule that waited for the last group's k - 1-th tile
// deadlocked there). Each product follows the one before it, so a barrier never holds two arrivals at once.
// SPC_NATIVE_FORWARD_TURNS=0 turns that off (comparisons).
#ifndef SPC_NATIVE_FORWARD_TURNS
#define SPC_NATIVE_FORWARD_TURNS 1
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

// STORE: 0 nothing stored (inference), 2 the e4m3 codes of the normalized activations and the arg-max slots (the
// first kernel's STORE values).
template <int STORE>
__global__ void __launch_bounds__(THREADS, 1)
forward_kernel(SpcSlotInput input, const uint16_t *__restrict__ w1, const float *__restrict__ b1,
               const float *__restrict__ gamma, const uint8_t *__restrict__ w2_fp8,
               const int32_t *__restrict__ w2_fp8_shift, const float *__restrict__ b2,
               uint8_t *__restrict__ normed_codes_out, uint16_t *__restrict__ pooled_out, int64_t pooled_row_stride,
               uint8_t *__restrict__ argmax_out, int B, int relu_pooled, uint8_t *__restrict__ pooled_mask_out,
               int64_t pooled_mask_row_bytes, uint32_t *__restrict__ pooled_amax_out, SpcPooledCodes pooled_codes,
               int item_count) {
    static_assert(STORE == 0 || STORE == 2, "nothing or codes");
    const int S = input.slot_count;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    unsigned char *sW2 = smem_raw;
    float *sGamma = (float *) (smem_raw + W2_BYTES);  // the norm pass's order (below)
    float *sB1 = sGamma + D;
    float *sB2 = sB1 + D;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int group = tid / GROUP_THREADS;
    const int gtid = tid % GROUP_THREADS;
    const int wn = gtid / 32;
    const int g = lane >> 2, t = lane & 3;
    unsigned char *group_smem = smem_raw + W2_BYTES + PARAM_BYTES + group * GROUP_BYTES;
    uint16_t *sAct = (uint16_t *) (group_smem + GROUP_ACT);
    const uint32_t sAct_base = smem_u32(sAct);
    const uint32_t sW2_base = smem_u32(sW2);

    // the block's work items: an equal share, the first item_count % gridDim.x blocks one more; group g takes the
    // block's items g, g + GROUPS, ...
    const int share = item_count / (int) gridDim.x, extra = item_count % (int) gridDim.x;
    const int block_item_begin = (int) blockIdx.x * share + ((int) blockIdx.x < extra ? (int) blockIdx.x : extra);
    const int block_item_end = block_item_begin + share + ((int) blockIdx.x < extra ? 1 : 0);
    const int block_items = block_item_end - block_item_begin;
    const auto items_of_group = [&](int other) { return (block_items - other + GROUPS - 1) / GROUPS; };

    // ---- once per block: W2's codes, the vectors, W1's fragments
    for (int piece = tid; piece < W2_BYTES / 16; piece += THREADS) {
        const int chunk = piece / (D * 2), n = (piece / 2) % D, half = piece % 2;
        cp_async16(smem_u32(sW2 + chunk * D * KCHUNK + w2_code_offset(n, half)), w2_fp8 + (int64_t) piece * 16);
    }
    // gamma in the norm pass's order (the first kernel's): lane c of a row reads the four values e of half `half` of
    // its column group j (columns 8 (c + TPR j) + 4 half + e) at ((j * 2 + half) * TPR + c) * 4 + e
    for (int i = tid; i < D; i += THREADS) {
        const int column_group = i / 8, k = i % 8;
        sGamma[((column_group / TPR * 2 + k / 4) * TPR + column_group % TPR) * 4 + k % 4] = gamma[i];
        sB1[i] = b1[i];
        sB2[i] = b2[i];
    }
    // B fragments of x @ W1^T: n-tile j holds W1[64 wn + 8 j + g][2 t, +1] and [8 + 2 t, +1]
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
    // mode 2: the second layer's float32 sums are of codes; times 2^(normed's shift + W2's shift) they are mode 1's
    const float gemm2_scale = ldexpf(1.0f, SPC_FP8_NORMED_SHIFT + *w2_fp8_shift);
    const Fp8Scale normed_scale = fp8_scale(SPC_FP8_NORMED_SHIFT);

    // the x tile of (work item, slot): rows 16 (item % 4) .. + 16 of the slot's tile in the item's input block
    auto issue_x = [&](int item, int slot, int parity) {
        if (gtid < ITEM_ROWS * (F_PAD / 8)) {
            const int r = gtid / (F_PAD / 8), q = gtid % (F_PAD / 8);
            const uint16_t *src = input.x_by_block +
                                  (((int64_t) (item / (BLOCK_B / ITEM_ROWS)) * S + slot) * BLOCK_B +
                                   (item % (BLOCK_B / ITEM_ROWS)) * ITEM_ROWS + r) * F_PAD + q * 8;
            cp_async16(smem_u32(group_smem + GROUP_X + parity * X_BYTES + (r * LDX + q * 8) * 2), src);
        }
        cp_async_commit();
    };

    int item = block_item_begin + group;
    const int group_items = items_of_group(group);
    if (item < block_item_end) issue_x(item, 0, 0);
    cp_async_wait_all();
    __syncthreads();  // W2's codes, the vectors and every group's first x tile are in place

    // the turns (above): tiles per group, and the last group that has a tile number k
    const auto tiles_of_group = [&](int other) { return items_of_group(other) * S; };
    const auto last_group_with_tile = [&](int k) {
        int last = 0;
        #pragma unroll
        for (int other = 1; other < GROUPS; other++) last = tiles_of_group(other) > k ? other : last;
        return last;
    };
    int group_tile = 0;
    int parity = 0;
    uint32_t largest = 0u;  // bf16 bits of the largest |pooled| this thread stores (pooled_amax_out)
    // the stored pooled values' e4m3 codes at the predicted scale (SpcPooledCodes)
    const Fp8Scale codes_scale = pooled_codes.codes != nullptr ? fp8_scale(pooled_codes.shift[1]) : Fp8Scale{};
    // ... and their NVFP4 codes at the predicted tensor shift (SpcPooledCodes::nvfp4_codes)
    const int nvfp4_shift = pooled_codes.nvfp4_codes != nullptr ? pooled_codes.nvfp4_shift[1] : 0;
    const Fp8Scale nvfp4_scale = nvfp4_tensor_scale(nvfp4_shift);
    for (int item_number = 0; item_number < group_items; item_number++, item += GROUPS) {
        // the running maximum and its slot of this lane's outputs (rows g, g + 8; columns 64 wn + 8 j + 2 t, + 1)
        float rmax[8][4];
        uint32_t amax[8];
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            amax[j] = 0u;
            #pragma unroll
            for (int e = 0; e < 4; e++) rmax[j][e] = SPC_NEG_INF;
        }
        int my_counts[2];
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            const int b = item * ITEM_ROWS + g + 8 * h;
            my_counts[h] = b < B ? input_valid_count(input, b) : 0;
        }
        for (int slot = 0; slot < S; slot++, group_tile++, parity ^= 1) {
            const uint32_t x_base = smem_u32(group_smem + GROUP_X + parity * X_BYTES);
            cp_async_wait_all();
            group_barrier(group);  // X: this tile's x landed; every warp is done with the last tile's sAct and sX
            // the next tile's x (the next slot, or slot 0 of the next item) into the other buffer
            if (slot + 1 < S) issue_x(item, slot + 1, parity ^ 1);
            else if (item_number + 1 < group_items) issue_x(item + GROUPS, 0, parity ^ 1);

            // ---- the first layer: pre_norm = bf16(x @ W1^T + b1) -> sAct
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
                        *(uint32_t *) &sAct[(g + 8 * h) * LDA + col] = pack_bf16x2(c[2 * h] + bias.x, c[2 * h + 1] + bias.y);
                    }
                }
            }
            group_barrier(group);  // B1: the tile's pre-norm values are in place

            // ---- RMSNorm, then ReLU, rounded to e4m3 at the fixed scale (the first kernel's norm pass, mode 2):
            // relu(v * rsqrt(mean(v^2) + eps) * gamma); the codes go over the start of the row and to normed_out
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
                        const uint32_t low = f32x2_to_e4m3x2(n0 * normed_scale.into_format, n1 * normed_scale.into_format);
                        const uint32_t high = f32x2_to_e4m3x2(n2 * normed_scale.into_format, n3 * normed_scale.into_format);
                        codes[half] = low | (high << 16);
                    }
                    code_words[j] = make_uint2(codes[0], codes[1]);
                }
                __syncwarp();  // the row's 8 threads (in this warp) have read its values: the codes may go over them
                const int b = item * ITEM_ROWS + row;
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    const int col = 8 * (c + TPR * j);
                    *(uint2 *) ((unsigned char *) sAct + row * ROW_BYTES + col) = code_words[j];
                    if (STORE == 2 && b < B) *(uint2 *) &normed_codes_out[((int64_t) b * S + slot) * D + col] = code_words[j];
                }
            }
            group_barrier(group);  // B2: the tile's codes are in place

            if (SPC_NATIVE_FORWARD_TURNS) {
                if (group > 0) pair_barrier_wait(product_done_barrier(group - 1));
                else if (group_tile > 0) pair_barrier_wait(product_done_barrier(last_group_with_tile(group_tile - 1)));
            }
            // ---- the second layer: encoded = normed @ W2^T on the FP8 tensor cores; invalid slots onto -inf
            float acc[8][4];
            #pragma unroll
            for (int h = 0; h < 2; h++) {
                const float start = slot < my_counts[h] ? 0.0f : SPC_NEG_INF;
                #pragma unroll
                for (int j = 0; j < 8; j++) {
                    acc[j][h * 2] = start;
                    acc[j][h * 2 + 1] = start;
                }
            }
            #pragma unroll
            for (int chunk = 0; chunk < NCHUNK; chunk++) {
                uint32_t a[4];
                ldmatrix_x4(a, sAct_base + (lane & 15) * ROW_BYTES + chunk * KCHUNK + (lane >> 4) * 16);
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
            if (SPC_NATIVE_FORWARD_TURNS) {
                // the product that follows this one: (group + 1, same tile) if that group has it, else (0, next tile)
                const bool next_group_follows = group + 1 < GROUPS && group_tile < tiles_of_group(group + 1);
                if (next_group_follows || group_tile + 1 < tiles_of_group(0)) pair_barrier_arrive(product_done_barrier(group));
            }
            // ---- bias, running maximum; rounding is monotone, so the no-store path rounds once at the end
            #pragma unroll
            for (int j = 0; j < 8; j++) {
                const int col = 64 * wn + 8 * j + 2 * t;
                const float2 bias = *(const float2 *) &sB2[col];
                uint32_t a4 = amax[j];
                #pragma unroll
                for (int h = 0; h < 2; h++) {
                    #pragma unroll
                    for (int e = 0; e < 2; e++) {
                        // the code sums times 2^(shifts) are mode 1's sums exactly (a power of two)
                        float value = acc[j][h * 2 + e] * gemm2_scale + (e ? bias.y : bias.x);
                        float &m = rmax[j][h * 2 + e];
                        if (STORE) {
                            value = bf16_round(value);
                            const int shift = (h * 2 + e) * 8;
                            const uint32_t updated = (a4 & ~(0xFFu << shift)) | ((uint32_t) slot << shift);
                            a4 = value > m ? updated : a4;
                        }
                        m = fmaxf(m, value);
                    }
                }
                amax[j] = a4;
            }
        }
        // ---- the item's outputs: pooled = counts > 0 ? running max : 0, through a ReLU when relu_pooled is set (a
        // negative maximum becomes +0; the comparison leaves -0 and NaN as they are); arg-max slots; the mask; the
        // codes. As in the first kernel: one row h and 32 columns (four 8-column blocks) at a time, quad_transpose,
        // then each lane stores its block's 8 columns in one piece.
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            const int b = item * ITEM_ROWS + g + 8 * h;
            const bool any = my_counts[h] > 0;  // false for the rows past the batch end
            #pragma unroll
            for (int group = 0; group < 2; group++) {
                uint32_t pooled_pairs[4], argmax_pairs[4] = {0u, 0u, 0u, 0u};  // by block j: columns 2 t, 2 t + 1
                #pragma unroll
                for (int jj = 0; jj < 4; jj++) {
                    const int j = group * 4 + jj;
                    float p0 = any ? rmax[j][h * 2] : 0.0f;
                    float p1 = any ? rmax[j][h * 2 + 1] : 0.0f;
                    if (relu_pooled) {
                        p0 = p0 < 0.0f ? 0.0f : p0;
                        p1 = p1 < 0.0f ? 0.0f : p1;
                    }
                    pooled_pairs[jj] = pack_bf16x2(p0, p1);
                    if (STORE) {
                        const uint32_t a4 = amax[j];
                        argmax_pairs[jj] = ((a4 >> (h * 16)) & 0xFFu) | (((a4 >> (h * 16 + 8)) & 0xFFu) << 8);
                    }
                }
                uint32_t pooled_values[4], argmax_values[4];  // by column pair k of this lane's block
                quad_transpose(pooled_pairs, pooled_values);  // every lane, the rows past the batch end too
                if (STORE) quad_transpose(argmax_pairs, argmax_values);
                if (b >= B) continue;
                const int col = 64 * wn + 32 * group + 8 * t;  // this lane's 8 columns
                *(uint4 *) &pooled_out[(int64_t) b * pooled_row_stride + col] =
                    make_uint4(pooled_values[0], pooled_values[1], pooled_values[2], pooled_values[3]);
                uint32_t mask_byte = 0u;  // the first kernel's rule: above zero (NaN included)
                uint32_t code_pairs[4];
                #pragma unroll
                for (int k = 0; k < 4; k++) {
                    const float lo = bf16_bits_to_f32(pooled_values[k] & 0xFFFFu);
                    const float hi = bf16_bits_to_f32(pooled_values[k] >> 16);
                    largest = max(largest, max(pooled_values[k] & 0x7FFFu, (pooled_values[k] >> 16) & 0x7FFFu));
                    mask_byte |= (lo <= 0.0f ? 0u : 1u) << (2 * k) | (hi <= 0.0f ? 0u : 1u) << (2 * k + 1);
                    code_pairs[k] = f32x2_to_e4m3x2(lo * codes_scale.into_format, hi * codes_scale.into_format);
                }
                if (pooled_mask_out != nullptr) {
                    pooled_mask_out[(int64_t) b * pooled_mask_row_bytes + col / 8] = (uint8_t) mask_byte;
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
    }
    // the rule of spc_fp8_cast_bf16's amax pass (magnitude bits, a NaN above everything); every lane gets here
    if (pooled_amax_out != nullptr) {
        largest = __reduce_max_sync(0xffffffffu, largest);
        if (lane == 0 && largest != 0u) atomicMax(pooled_amax_out, largest);
    }
}

}  // namespace

bool supported(const SpcSlotEncoderWeights &weights, const SpcSlotInput &input, const void *normed_out) {
#if defined(SPC_ENCODER_FORWARD_FIRST_ONLY) && SPC_ENCODER_FORWARD_FIRST_ONLY
    // benchmark comparisons of whole updates (tools/cluster_bench.sbatch, SPC_BENCH_VARIANT_FLAGS): the first kernel
    if (weights.width > 0) return false;
#endif
    return weights.kernel == SPC_ENCODER_KERNELS_FASTEST && weights.width == D && weights.feature_pad == F_PAD &&
           weights.norm == SPC_ENCODER_NORM_RMS && weights.fp8_normed == 2 && weights.w2_fp8_chunked != nullptr &&
           weights.w2_fp8_shift != nullptr && (normed_out == nullptr || weights.normed_codes == 1) &&
           input.x_by_block != nullptr;
}

cudaError_t launch(cudaStream_t stream, const SpcSlotEncoderWeights &weights, const SpcSlotInput &input, int row_count,
                   uint16_t *pooled_out, int64_t pooled_row_stride, void *normed_out, uint8_t *argmax_out,
                   uint8_t *pooled_mask_out, int64_t pooled_mask_row_bytes, uint32_t *pooled_amax_out,
                   const SpcPooledCodes &pooled_codes, int sm_count) {
    const int item_count = (row_count + ITEM_ROWS - 1) / ITEM_ROWS;
    const int blocks_by_items = (item_count + GROUPS - 1) / GROUPS;
    const int blocks = blocks_by_items < sm_count ? blocks_by_items : sm_count;
    if (blocks <= 0) return cudaErrorInvalidValue;
#define SPC_NATIVE_FORWARD(STORE)                                                                                  \
    {                                                                                                              \
        static bool shared_memory_allowed = false;                                                                 \
        auto kernel = forward_kernel<STORE>;                                                                       \
        if (!shared_memory_allowed) {                                                                              \
            cudaError_t error = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES); \
            if (error != cudaSuccess) return error;                                                                \
            shared_memory_allowed = true;                                                                          \
        }                                                                                                          \
        kernel<<<blocks, THREADS, SMEM_BYTES, stream>>>(                                                           \
            input, weights.w1_padded, weights.b1, weights.gamma, weights.w2_fp8_chunked, weights.w2_fp8_shift,     \
            weights.b2, (uint8_t *) normed_out, pooled_out, pooled_row_stride, argmax_out, row_count,              \
            weights.relu_pooled, pooled_mask_out, pooled_mask_row_bytes, pooled_amax_out, pooled_codes, item_count); \
    }
    if (normed_out != nullptr) {
        SPC_NATIVE_FORWARD(2)
    } else {
        SPC_NATIVE_FORWARD(0)
    }
#undef SPC_NATIVE_FORWARD
    return cudaGetLastError();
}

}  // namespace native_fwd
