// Native FP8 products (gpu_api.h, "Native FP8"): a dense layer's weight and bias gradients from 8-bit operands on
// the FP8 tensor cores (mma.sync m16n8k32, float32 accumulators).
//
// The weight gradient sums over the rows: grad_weight[o][i] = sum_r grad_out[r][o] * in[r][i]. Both operands are
// stored row by row ([rows][width]), so along the summed dimension each is strided, while the 8-bit mma wants its
// operands packed along that dimension (4 consecutive values per register). The FP8 kernels of cuBLASLt and CUTLASS
// for sm_120 accept only operands stored that way ("TN"), which would mean writing transposed copies of both
// operands first. Here the tiles go to shared memory as they are stored, and the 8-bit transposing matrix load of
// sm_120a (ldmatrix .m16n16 .x2 .trans .b8) turns them into the mma's fragments on the way to the registers. The
// fragment layouts were measured on the GPU (PLAN.md, entries of 2026-11-23 from 19:45): for a tile stored with
// 16-byte rows along m (or n) at consecutive k, the x2 load over the 32 rows k .. k + 31 (lanes 0-15 give the
// addresses of the first 16 rows, lanes 16-31 those of the next 16) returns, per lane, exactly the registers
// a0 a1 a2 a3 of the m16 x k32 operand A whose 16 m are the tile's 16 bytes, and for B the registers b0 of two n8
// tiles (r0, r1) and b1 of both (r2, r3). The mma reads B as an aligned register pair (b0, b1), so grad_out (A) is
// stored as its rows are, and in (B) interleaved (in_tile_offset), which puts each n8 tile's pair side by side.
//
// Work split: blocks of 128 x 128 outputs (4 warps of 64 x 64, two blocks per SM), the rows in stages of 64 through
// a three-slot pipeline (48 KiB of shared memory and three mbarriers per block): grad_out's tile by TMA, in's by every
// thread's 8-byte cp.async pieces. A layer has only 64 to 72 such tiles, so the rows are also split into `splits`
// parts; each part writes its float32 sums to the workspace, and a second kernel adds the parts in order, applies the
// two scales and rounds to bf16. The bias gradient (sum over the rows of grad_out) comes from the same tiles: block
// column c of a part sums the grad_out rows of the stages s with s % columns == c, so the work is spread over all
// blocks; the reduction adds those sums in order too. Every addition has a fixed order: the result is reproducible,
// and at the same parts it is bit for bit that of the kernel's earlier forms (PLAN.md, entries of 2026-11-24 from
// 17:46): until 5fb450d 128 x 128 blocks of 8 warps of 64 x 32, all copies by cp.async, which lost to cuBLASLt on 2
// MOVs per mma to pair the B registers, the per-thread copies' address arithmetic, and the bias sums in one burst;
// in 1215406 256 x 128 blocks of 8 warps, one per SM, which the RTX 5090 prefers and the RTX PRO 6000 does not.
#include "gpu/kernels/fp8_common.cuh"

#include <cuda.h>
#include <cudaTypedefs.h>

#include <algorithm>
#include <type_traits>

namespace {

constexpr int BM = 128;  // outputs per block along out (m)
constexpr int BN = 128;  // along in (n)
constexpr int BK = 64;   // rows per pipeline stage
constexpr int STAGES = 3;
constexpr int THREADS = 128;  // 4 warps of 64 x 64 outputs: 2 along m x 2 along n
constexpr int A_TILE_BYTES = BK * BM;  // grad_out: one TMA box of 128 columns
constexpr int B_TILE_BYTES = BK * BN;  // in, interleaved (in_tile_offset)
constexpr int STAGE_BYTES = A_TILE_BYTES + B_TILE_BYTES;
constexpr int BARRIERS = STAGES * STAGE_BYTES;  // byte offset of the mbarriers full[STAGES] (grad_out tiles arrived)
constexpr int SMEM_BYTES = BARRIERS + STAGES * 8;
constexpr int MIN_ROWS_PER_SPLIT = 8 * BK;  // a part of fewer rows spends more on its sums than it saves
constexpr int BLOCKS_PER_SM = 2;
static_assert(STAGE_BYTES % 1024 == 0 && A_TILE_BYTES % 1024 == 0, "tiles at multiples of 1024 bytes (the swizzle's unit)");
static_assert(BLOCKS_PER_SM * (SMEM_BYTES + 1024) <= 102400, "within the shared memory of an SM (1 KiB per block reserved)");

// Byte offset of (row, column) in the grad_out tile (rows of 128 bytes). The eight 16-byte chunks of a row are
// permuted by the row's low three bits, so the 16 rows that one transposing load reads at the same column lie in
// different banks.
__device__ __forceinline__ uint32_t tile_offset(int row, int column) {
    return (uint32_t) (row * 128 + ((((column >> 4) ^ row) & 7) << 4) + (column & 15));
}

// Byte offset of the 8 bytes of row `row` at columns `column` .. + 7 (column a multiple of 8: one n8 tile of the mma)
// in the `in` tile. Per 32 rows (one k32 step) 16 lines of 256 bytes: line j holds, for each n8 tile t, the tile's 8
// bytes of row j and then those of row j + 16 (one 16-byte chunk; the chunks permuted by j's low three bits for the
// banks). The transposing load of the 16 lines of tile t then gives the tile's B registers b0 and b1 of the mma as
// its first two registers (k 0-15 from bytes 0-7, k 16-31 from bytes 8-15), next to each other with zero MOVs.
__device__ __forceinline__ uint32_t in_tile_offset(int row, int column) {
    const int line = row & 15, tile = column >> 3;
    return (uint32_t) ((row >> 5) * 4096 + line * 256 + ((tile ^ (line & 7)) << 4) + ((row >> 4) & 1) * 8);
}

// 8 bytes from global to shared memory, of which the first src_bytes (8 or 0) are read and the rest zeroed
__device__ __forceinline__ void cp_async8(uint32_t smem_addr, const void *src, uint32_t src_bytes) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;" ::"r"(smem_addr), "l"(src), "r"(src_bytes));
}

// mbarriers and TMA (the weight gradient's pipeline)
__device__ __forceinline__ void mbarrier_init(uint32_t barrier, uint32_t count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(barrier), "r"(count) : "memory");
}
__device__ __forceinline__ void mbarrier_expect_bytes(uint32_t barrier, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(barrier), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbarrier_arrive(uint32_t barrier) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(barrier) : "memory");
}
// Waits until the barrier's phase of the given parity has completed (phases alternate 0, 1, 0, ...), suspending the
// warp with a hardware timeout so sibling blocks on the SM keep full issue bandwidth instead of fighting a busy spin.
__device__ __forceinline__ void mbarrier_wait(uint32_t barrier, uint32_t parity) {
    uint32_t done = 0;
    do {
        asm volatile(
            "{\n"
            ".reg .pred p;\n"
            "mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, 10000000;\n"
            "selp.u32 %0, 1, 0, p;\n"
            "}\n"
            : "=r"(done)
            : "r"(barrier), "r"(parity)
            : "memory");
    } while (!done);
}
// The box of the tensor map at (inner coordinate x, outer y) into shared memory at dst; completes its bytes on the
// barrier. Elements past the tensor's ends arrive as zeros.
__device__ __forceinline__ void tma_load_2d(uint32_t dst, const CUtensorMap *map, int x, int y, uint32_t barrier) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                 ::"r"(dst), "l"(map), "r"(x), "r"(y), "r"(barrier)
                 : "memory");
}

__device__ __forceinline__ void ldmatrix_b8_x2_trans(uint32_t r[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m16n16.x2.trans.shared.b8 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}

// One block: outputs [m0, m0 + 128) x [n0, n0 + 128) over the rows of part blockIdx.z. grad_map: the TMA map of
// grad_out (encode_rows_map: boxes of 128 columns x BK rows, 128-byte swizzle); in: codes [rows][in_width]. partial:
// f32 [splits][out_width][in_width]; partial_bias: f32 [splits][column_count][out_width].
// MX (per-block scaling): grad_out and in by columns (blocks of 32 rows), their scales grad_scales
// [out_width][mx_scale_stride(rows)] and in_scales [in_width][...]: the tensor core applies them per k32 step (a part
// starts at a multiple of 64 rows, so a stage's two blocks share one 32-bit word of scales), the bias sums apply them
// per block, and the partial sums are final values.
template <int GRAD_FORMAT, bool MX>
__global__ void __launch_bounds__(THREADS, BLOCKS_PER_SM)
weight_gradient_kernel(const __grid_constant__ CUtensorMap grad_map, const uint8_t *__restrict__ grad_scales,
                       const uint8_t *__restrict__ in, const uint8_t *__restrict__ in_scales, int out_width,
                       int in_width, int rows, int rows_per_split, float *__restrict__ partial,
                       float *__restrict__ partial_bias) {
    extern __shared__ __align__(1024) uint8_t smem[];  // 1024: the unit of the 128-byte swizzle
    const int column = blockIdx.x, column_count = gridDim.x, split = blockIdx.z;
    const int n0 = column * BN, m0 = blockIdx.y * BM;
    const int row_begin = min(rows, split * rows_per_split);
    const int row_end = min(rows, row_begin + rows_per_split);
    const int stage_count = (row_end - row_begin + BK - 1) / BK;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int warp_m = warp >> 1, warp_n = warp & 1;  // the warp's 64 x 64 outputs: m0 + 64 warp_m, n0 + 64 warp_n

    // MX: the scale words of the outputs this thread supplies to the tensor core (A row lane / 4 + 8 (lane & 1) of each
    // m16 tile: an output m; B column lane / 4 of each n8 tile: an input n), for the stage's two row blocks; outputs
    // and inputs past the widths get the scale 1 (their codes are zero)
    const int scale_stride = MX ? mx_scale_stride(rows) : 0;
    uint32_t a_scale_words[4] = {0u, 0u, 0u, 0u}, b_scale_words[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    auto load_scale_words = [&](int stage, uint32_t (&a_words)[4], uint32_t (&b_words)[8]) {
        const int word = (row_begin / 32 + stage * 2) / 4 * 4;  // byte offset of the word in a column's scales
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int m = m0 + warp_m * 64 + i * 16 + (lane >> 2) + 8 * (lane & 1);
            a_words[i] = m < out_width ? *(const uint32_t *) (grad_scales + (int64_t) m * scale_stride + word) : 0x7F7F7F7Fu;
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int n = n0 + warp_n * 64 + j * 8 + (lane >> 2);
            b_words[j] = n < in_width ? *(const uint32_t *) (in_scales + (int64_t) n * scale_stride + word) : 0x7F7F7F7Fu;
        }
    };
    if constexpr (MX) {
        if (stage_count > 0) load_scale_words(0, a_scale_words, b_scale_words);
    }

    // grad_out by 2D TMA; in by 8-byte cp.async into in_tile_offset so ldmatrix_b8_x2_trans needs zero register moves
    // before every mma (critical at full-rate FP8 on RTX PRO 6000).
    const uint32_t tiles = smem_u32(smem), full = tiles + BARRIERS;
    const int b_piece = lane & 15, b_row = (lane >> 4) * 16 + 2 * warp;
    const bool b_inside = n0 + b_piece * 8 < in_width;
    const uint32_t b_offset0 = in_tile_offset(b_row, b_piece * 8), b_offset1 = in_tile_offset(b_row + 1, b_piece * 8);
    const uint32_t b_bytes = b_inside ? 8 : 0;
    const int64_t b_row1 = in_width, b_rows8 = (int64_t) 8 * in_width, b_rows32 = (int64_t) 32 * in_width;
    const uint8_t *b_next = in + (int64_t) (row_begin + b_row) * in_width + n0 + (b_inside ? b_piece * 8 : 0);
    int rows_left = row_end - row_begin;
    auto load_next_stage = [&](int stage, int slot) {
        const uint32_t a_tile = tiles + slot * STAGE_BYTES, b_tile = a_tile + A_TILE_BYTES;
        if (tid == 0) {
            const uint32_t barrier = full + 8 * slot;
            mbarrier_expect_bytes(barrier, A_TILE_BYTES);
            tma_load_2d(a_tile, &grad_map, m0, row_begin + stage * BK, barrier);
        }
        const uint8_t *b[8];
        b[0] = b_next;
        b[2] = b_next + b_rows8;
        b[4] = b_next + b_rows32;
        b[6] = b[4] + b_rows8;
        #pragma unroll
        for (int q = 1; q < 8; q += 2) b[q] = b[q - 1] + b_row1;
        if (rows_left >= BK) {
            #pragma unroll
            for (int q = 0; q < 8; ++q) {
                const uint32_t offset = ((q & 1) ? b_offset1 : b_offset0) + ((q >> 1) & 1) * 2048 + (q >> 2) * 4096;
                cp_async8(b_tile + offset, b[q], b_bytes);
            }
        } else {
            #pragma unroll
            for (int q = 0; q < 8; ++q) {
                const int row = b_row + (q & 1) + ((q >> 1) & 1) * 8 + (q >> 2) * 32;
                const uint32_t offset = ((q & 1) ? b_offset1 : b_offset0) + ((q >> 1) & 1) * 2048 + (q >> 2) * 4096;
                cp_async8(b_tile + offset, b[q], row < rows_left ? b_bytes : 0u);
            }
        }
        b_next += BK * (int64_t) in_width;
        rows_left -= BK;
    };

    // the transposing loads' addresses (k = 0) in a stage's tiles
    uint32_t a_fragment[4], b_fragment[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) a_fragment[i] = tile_offset(lane, warp_m * 64 + i * 16);
    #pragma unroll
    for (int pair = 0; pair < 4; ++pair) b_fragment[pair] = in_tile_offset(lane & 15, (warp_n * 8 + pair * 2 + (lane >> 4)) * 8);

    float acc[4][8][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            #pragma unroll
            for (int r = 0; r < 4; ++r) acc[i][j][r] = 0.0f;
    // bias: thread t sums column m0 + t over the stages this block column owns (stage % column_count == column; counted
    // down, as a division per stage cost about 15 instructions), rows 0-31 and 32-63 of a stage apart and the two
    // added at the end (the order of the kernel's earlier form, whose two threads per column took a half each)
    float bias_low = 0.0f, bias_high = 0.0f;
    int stages_to_bias = column;

    if (tid == 0) {
        #pragma unroll
        for (int slot = 0; slot < STAGES; ++slot) mbarrier_init(full + 8 * slot, 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    #pragma unroll
    for (int stage = 0; stage < STAGES - 1; ++stage) {
        if (stage < stage_count) load_next_stage(stage, stage);
        cp_async_commit();
    }
    int slot = 0, next_slot = STAGES - 1;  // the slots of this stage and of stage + STAGES - 1
    uint32_t phase = 0;                    // of this round of the slots
    for (int stage = 0; stage < stage_count; ++stage) {
        cp_async_wait<STAGES - 2>();  // this thread's in pieces of the stage
        __syncthreads();  // everyone's pieces are in shared memory, and every warp is done with the slot refilled next
        const int next = stage + STAGES - 1;
        if (next < stage_count) load_next_stage(next, next_slot);
        cp_async_commit();
        next_slot = next_slot == STAGES - 1 ? 0 : next_slot + 1;
        mbarrier_wait(full + 8 * slot, phase);  // the stage's grad_out tile

        const uint8_t *a_tile = smem + slot * STAGE_BYTES;
        const uint32_t a_tile_address = tiles + slot * STAGE_BYTES, b_tile_address = a_tile_address + A_TILE_BYTES;
        if (++slot == STAGES) {
            slot = 0;
            phase ^= 1u;
        }
        uint32_t a_words[4], b_words[8];  // MX: this stage's scale words; the next stage's are loaded meanwhile
        if constexpr (MX) {
            #pragma unroll
            for (int t = 0; t < 4; ++t) a_words[t] = a_scale_words[t];
            #pragma unroll
            for (int t = 0; t < 8; ++t) b_words[t] = b_scale_words[t];
            if (stage + 1 < stage_count) load_scale_words(stage + 1, a_scale_words, b_scale_words);
        }
        // a stage this block column owns for the bias adds column m0 + t's grad_out values of the stage, each k32 step's
        // 32 rows in order, 8 rows after each group of 8 mma (as one burst before the mma they stalled the tensor pipe:
        // every warp of the block did them at once)
        const bool bias_stage = stages_to_bias-- == 0;
        if (bias_stage) stages_to_bias = column_count - 1;
        const auto stage_products = [&](auto with_bias) {
            #pragma unroll
            for (int k = 0; k < BK; k += 32) {
                uint32_t a[4][4], b[8][2];
                #pragma unroll
                for (int i = 0; i < 4; ++i) ldmatrix_b8_x2_trans(a[i], a_tile_address + a_fragment[i] + k * 128);
                #pragma unroll
                for (int pair = 0; pair < 4; ++pair) {
                    uint32_t r[4];
                    ldmatrix_b8_x2_trans(r, b_tile_address + b_fragment[pair] + (k / 32) * 4096);
                    b[2 * pair][0] = r[0];
                    b[2 * pair][1] = r[1];
                    b[2 * pair + 1][0] = r[2];
                    b[2 * pair + 1][1] = r[3];
                }
                [[maybe_unused]] uint32_t a_scale[4], b_scale[8];  // MX only
                if constexpr (MX) {
                    // the byte of this k32 block (block row_begin / 32 + 2 stage + k / 32) moved to byte 0
                    const uint32_t selector = (uint32_t) ((row_begin / 32 + stage * 2 + k / 32) & 3);
                    #pragma unroll
                    for (int t = 0; t < 4; ++t) a_scale[t] = __byte_perm(a_words[t], 0u, selector);
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) b_scale[t] = __byte_perm(b_words[t], 0u, selector);
                }
                float block_sum = 0.0f;  // the bias: rows k .. k + 31 of the stage
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        if constexpr (MX) {
                            mma_mx_16832<GRAD_FORMAT>(acc[i][j], a[i], b[j][0], b[j][1], a_scale[i], b_scale[j]);
                        } else {
                            mma_fp8_16832<GRAD_FORMAT>(acc[i][j], a[i], b[j][0], b[j][1]);
                        }
                    }
                    if constexpr (decltype(with_bias)::value) {
                        #pragma unroll
                        for (int row = 0; row < 8; ++row) {
                            const uint32_t offset = tile_offset(k + i * 8 + row, tid);
                            block_sum += fp8_code_to_f32_by_f16<GRAD_FORMAT>(a_tile[offset]);
                        }
                    }
                }
                if constexpr (decltype(with_bias)::value) {
                    if constexpr (MX) {
                        // 32 rows are one block: its scale, 2^(byte - 127)
                        const int block = row_begin / 32 + stage * 2 + k / 32;
                        const int m = m0 + tid;
                        const int byte = m < out_width && block * 32 < row_end ? grad_scales[(int64_t) m * scale_stride + block] : 127;
                        block_sum *= __uint_as_float((uint32_t) byte << 23);
                    }
                    if (k == 0) bias_low += block_sum;
                    else bias_high += block_sum;
                }
            }
        };
        if (bias_stage) stage_products(std::true_type{});
        else stage_products(std::false_type{});
    }
    cp_async_wait<0>();

    float *out = partial + (int64_t) split * out_width * in_width;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int m = m0 + warp_m * 64 + i * 16 + (lane >> 2);  // m and m + 8 are both inside or both outside
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int n = n0 + warp_n * 64 + j * 8 + (lane & 3) * 2;
            if (m >= out_width || n >= in_width) continue;
            *(float2 *) (out + (int64_t) m * in_width + n) = make_float2(acc[i][j][0], acc[i][j][1]);
            *(float2 *) (out + (int64_t) (m + 8) * in_width + n) = make_float2(acc[i][j][2], acc[i][j][3]);
        }
    }
    if (m0 + tid < out_width) {
        partial_bias[((int64_t) split * column_count + column) * out_width + m0 + tid] = bias_low + bias_high;
    }
}

// grad_weight = bf16(2^(grad_shift + in_shift) * sum over the parts, in order); grad_bias likewise with 2^grad_shift
// over the parts and block columns (MX: no shifts, the sums are final). One thread per four outputs.
__global__ void weight_gradient_reduce_kernel(const float *__restrict__ partial, const float *__restrict__ partial_bias,
                                              int out_width, int in_width, int splits, int column_count,
                                              const int32_t *__restrict__ grad_shift,
                                              const int32_t *__restrict__ in_shift, uint16_t *__restrict__ grad_weight,
                                              uint16_t *__restrict__ grad_bias) {
    const int64_t count = (int64_t) out_width * in_width;
    const int64_t first = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) * 4;
    const bool shifted = grad_shift != nullptr;
    const float weight_scale = shifted ? ldexpf(1.0f, *grad_shift + *in_shift) : 1.0f;
    const float bias_scale = shifted ? ldexpf(1.0f, *grad_shift) : 1.0f;
    if (first < count) {
        float4 sum = *(const float4 *) (partial + first);
        for (int split = 1; split < splits; ++split) {
            const float4 part = *(const float4 *) (partial + split * count + first);
            sum.x += part.x;
            sum.y += part.y;
            sum.z += part.z;
            sum.w += part.w;
        }
        *(uint2 *) (grad_weight + first) = make_uint2(pack_bf16x2(sum.x * weight_scale, sum.y * weight_scale),
                                                      pack_bf16x2(sum.z * weight_scale, sum.w * weight_scale));
    }
    const int64_t bias_index = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (bias_index < out_width) {
        float sum = 0.0f;
        for (int split = 0; split < splits; ++split)
            for (int column = 0; column < column_count; ++column) {
                sum += partial_bias[((int64_t) split * column_count + column) * out_width + bias_index];
            }
        grad_bias[bias_index] = (uint16_t) f32_to_bf16_bits(sum * bias_scale);
    }
}

// cuTensorMapEncodeTiled through the runtime (no link against the driver library); null when the driver lacks it
PFN_cuTensorMapEncodeTiled_v12000 tensor_map_encoder() {
    static const PFN_cuTensorMapEncodeTiled_v12000 encoder = [] {
        void *function = nullptr;
        cudaDriverEntryPointQueryResult found = cudaDriverEntryPointSymbolNotFound;
        if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &function, 12000, cudaEnableDefault, &found) !=
                cudaSuccess ||
            found != cudaDriverEntryPointSuccess) {
            return (PFN_cuTensorMapEncodeTiled_v12000) nullptr;
        }
        return (PFN_cuTensorMapEncodeTiled_v12000) function;
    }();
    return encoder;
}

// The weight gradient's TMA map of a row-major [rows][width] byte matrix (width a multiple of 16, base 16-byte
// aligned): boxes of 128 columns x BK rows into tiles of 128-byte rows with the 128-byte swizzle (tile_offset), zeros
// past the ends. A matrix of no rows gets one (never read).
bool encode_rows_map(CUtensorMap *map, const uint8_t *base, int32_t width, int32_t rows) {
    const PFN_cuTensorMapEncodeTiled_v12000 encode = tensor_map_encoder();
    if (encode == nullptr) return false;
    const cuuint64_t dims[2] = {(cuuint64_t) width, (cuuint64_t) std::max(rows, 1)};
    const cuuint64_t strides[1] = {(cuuint64_t) width};
    const cuuint32_t box[2] = {128, BK};
    const cuuint32_t element_strides[2] = {1, 1};
    return encode(map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<uint8_t *>(base), dims, strides, box,
                  element_strides, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                  CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

// The forward / input-gradient TMA map of a row-major [rows][k_bytes] byte matrix (with optional row_stride_bytes):
// boxes of 64 bytes x box_rows into tiles of 64-byte rows with 64-byte swizzle (tn::tile_offset), zeros past the ends.
bool encode_tn_map(CUtensorMap *map, const uint8_t *base, int32_t k_bytes, int32_t rows, uint32_t box_rows,
                   int32_t row_stride_bytes = 0,
                   CUtensorMapL2promotion l2_promotion = CU_TENSOR_MAP_L2_PROMOTION_NONE) {
    const PFN_cuTensorMapEncodeTiled_v12000 encode = tensor_map_encoder();
    if (encode == nullptr) return false;
    const cuuint64_t dims[2] = {(cuuint64_t) k_bytes, (cuuint64_t) std::max(rows, 1)};
    const cuuint64_t strides[1] = {(cuuint64_t) (row_stride_bytes != 0 ? row_stride_bytes : k_bytes)};
    const cuuint32_t box[2] = {64u, box_rows};
    const cuuint32_t element_strides[2] = {1, 1};
    return encode(map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<uint8_t *>(base), dims, strides, box,
                  element_strides, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B, l2_promotion,
                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

// ---------------------------------------------------------------------------------------------------------------
// The forward product and the input gradient: out[r][n] = sum_k a[r][k] * b[n][k], both operands stored along the
// summed dimension k ("TN"), so the plain 16-bit ldmatrix (pairs of codes) gives the 8-bit fragments. The forward
// product reads the weight's codes ([out][in]), the input gradient the codes of its transposed copy ([in][out]).
// Blocks of 128 x 128 outputs (8 warps of 64 x 32), stages of 64 k through a 3-slot cp.async pipeline (32 KiB of
// tiles, two blocks per SM), tiles of 64-byte rows whose 16-byte chunks are permuted by bits 1-2 of the row.
namespace tn {

// SPC_TN_BLOCK_ROWS: rows per block, 128 (default) or 256. The forward product runs near the L2's bandwidth (Nsight
// Compute, job 7504: L2 throughput 92 %, L1 56 %, issue slots 28 %): every block reads its rows' tile of a and its
// outputs' tile of b from L2, so the traffic per layer is rows * k * n * (1 / BM + 1 / BN). Blocks of 256 x 128 cut it
// by a quarter, with the same warp tiles (16 warps of 64 x 32 in one block per SM), and were slower all the same (job
// 7519, PRO 6000, 393,216 rows: forward 5.65 against 5.16 ms, input gradient 5.36 against 4.49): two independent
// blocks of 8 warps per SM overlap each other's barriers and epilogues, one block of 16 does not. Nor did the traffic
// cut pay without those barriers (2026-11-24, job 7545): a persistent block of 256 x 128 whose warps met only on
// mbarriers per slot of a 4-slot ring (no __syncthreads, the next tile loading during the epilogue; bit for bit these
// products) took 4.62 / 4.67 ms against 4.57 / 4.53 with 16 warps of 64 x 32, and 5.88 / 5.88 with 8 warps of 64 x 64
// (2 warps per SM partition). So the L2's bandwidth is not what bounds these products; that kernel was removed.
#ifndef SPC_TN_BLOCK_ROWS
#define SPC_TN_BLOCK_ROWS 128
#endif
constexpr int BM = SPC_TN_BLOCK_ROWS;  // rows per block
static_assert(BM == 128 || BM == 256, "128 or 256 rows per block");
constexpr int BN = 128;  // outputs per block
constexpr int BK = 64;   // k per stage (bytes per tile row)
constexpr int STAGES = 3;
constexpr int WARPS_M = BM / 64;  // warps along the rows (64 each); 4 along the outputs (32 each)
constexpr int THREADS = 32 * WARPS_M * 4;
constexpr int A_TILE_BYTES = BM * BK;
constexpr int B_TILE_BYTES = BN * BK;
constexpr int STAGE_BYTES = A_TILE_BYTES + B_TILE_BYTES;
constexpr int SMEM_BYTES = STAGES * STAGE_BYTES;
constexpr int BLOCKS_PER_SM = BM == 128 ? 2 : 1;
static_assert(SMEM_BYTES * BLOCKS_PER_SM <= 101376, "within the shared memory of an SM");

// FORWARD_RELU: out = bf16(relu(sum * 2^(a_shift + b_shift) + bias[n])) with its ReLU mask; INPUT_GRADIENT: the sum
// where the input's ReLU mask bit is set, else 0; INPUT_GRADIENT_SUM: two such bf16 products added (below).
enum Epilogue { FORWARD_RELU, INPUT_GRADIENT, INPUT_GRADIENT_SUM };

// A_FORMAT of a product of two bf16 operands (spc_bf16_linear_backward_input_masked): the same tiles, since a bf16
// m16n8k16 fragment has the byte layout of an FP8 m16n8k32 one (16 rows of 32 bytes for A, 8 columns of 32 bytes
// for B), each 32-byte k step one mma_16816, the k steps in order; no scales (the sums are the products' sums).
constexpr int BF16_OPERANDS = 2;
// A_FORMAT of an NVFP4 product (gpu_api.h, "NVFP4"; fp8_common.cuh): the same tiles again, every byte two
// e2m1 values, so k_width bytes are 2 k_width values and each 32-byte k step one mma_nvfp4_16864 of 64 products.
// a_scales [rows][k_width / 8] and b_scales [n_width][k_width / 8]: a ue4m3 byte per 16 values of a row; a_shift and
// b_shift: the tensors' power-of-two scales (the epilogue's factor, as for FP8). MX is false for it.
constexpr int NVFP4_OPERANDS = 3;

// The output as FP8 codes instead of bf16 values (gpu_api.h, spc_fp8_linear_forward_relu_codes): the first launch
// writes them at a predicted scale, 2^shift[0] (the tensor's shift in the pass before), and keeps that prediction in
// shift[1]; the resolving launch (resolve = 1, after it) takes the scale of the output's largest magnitude, which the
// first launch reported in *amax_out, writes its shift to shift[0], and returns at once in every block when it is the
// predicted one; otherwise it computes the product again and writes the codes at that scale. The codes are then
// spc_fp8_cast_bf16_with_amax's codes of the bf16 output, bit for bit.
// slack (gpu_api.h, spc_fp8_linear_backward_input_masked_codes_slack): 0 is the rule above. With slack > 0 the
// resolving launch also keeps a predicted scale that is up to `slack` binades larger than the tensor's, and when it
// must write the codes again it takes the tensor's scale plus slack / 2 binades, so that the next passes' largest
// magnitudes may move by a binade either way without another product. The codes are then
// spc_fp8_cast_bf16_with_amax's codes for a largest magnitude that is up to 2^slack times the true one: other
// numbers than the emulation's.
// NVFP4 output (gpu_api.h, "NVFP4"; beside the FP8 codes or alone): the output's packed e2m1 codes with a scale byte
// per block of 16 of a row, at a predicted tensor shift in the same two launches: the first writes them at
// nvfp4_shift[0] (the shift of the pass before) and keeps that in nvfp4_shift[1]; the resolving launch keeps the
// prediction when it lies 0 to NVFP4_SHIFT_SLACK binades above the shift of the largest magnitude (fp8_common.cuh
// says why that costs nothing), and else writes the codes again at that shift plus one. A block returns at once only
// when both predictions hold; a launch that writes again writes both outputs. The values are those of
// spc_nvfp4_quantize_bf16_rows on the bf16 output wherever a block's scale is a normal ue4m3 number at both shifts.
// The rounding of the NVFP4 output is the epilogue's: FORWARD_RELU (activations) rounds to nearest, the input gradients
// round stochastically from nvfp4_seed (the offsets of spc_nvfp4_quantize_bf16_rows). It is fixed at compile time:
// as a run-time flag the forward product computed the stochastic codes too and dropped them, a third of its
// epilogue's instructions (Nsight Compute, 2026-11-25: 3,058 per warp and tile against 1,954 with a bf16 output).
// The product's time did not change with them gone (back to back, RTX 5090): the epilogue is not bound by its
// instruction count.
struct CodesOut {
    uint8_t *codes = nullptr;  // [rows][n_width], or NULL: no FP8 codes (bf16 in out, unless nvfp4_codes is set)
    int32_t *shift = nullptr;  // [2]
    int format = SPC_FP8_E4M3;
    int resolve = 0;
    int slack = 0;
    uint8_t *nvfp4_codes = nullptr;   // [rows][n_width / 2], or NULL
    uint8_t *nvfp4_scales = nullptr;  // [rows][n_width / 16]
    int32_t *nvfp4_shift = nullptr;   // [2]
    uint32_t nvfp4_seed = 0;  // input gradients only
};

// Byte offset of (row, column) in a tile of 64-byte rows: the four 16-byte chunks of a row are permuted by bits 1-2
// of the row, so the 8 rows one 8 x 16-byte ldmatrix matrix reads lie in 8 different groups of banks.
__device__ __forceinline__ uint32_t tile_offset(int row, int column) {
    return (uint32_t) (row * BK + ((((column >> 4) ^ (row >> 1)) & 3) << 4) + (column & 15));
}

// INPUT_GRADIENT_SUM (bf16 operands, spc_bf16_linear_backward_input_masked_sum): the second product of the sum.
// The first product's rounded bf16 values stay in registers (first_bf16) across a single continuous TMA pipeline
// covering both products, avoiding global staging traffic through first_out.
struct SecondProduct {
    const uint8_t *a = nullptr;  // [rows][k_width bytes]
    const uint8_t *b = nullptr;  // [n_width][k_width bytes]
    int k_width = 0;             // bytes
    uint16_t *first_out = nullptr;
    // bytes from one row of a to the next, for both products of the sum (their a operands may be columns of one wider
    // buffer); 0: each product's k_width, rows without gaps
    int a_row_bytes = 0;
};


// FORWARD_RELU: out = bf16(relu(sum * 2^(a_shift + b_shift) + bias[n])), out_mask its ReLU mask (bit n % 8 of byte
// n / 8 of row r: the stored value is above zero), *amax_out = max(*amax_out, largest |stored value| as bf16 bits).
// INPUT_GRADIENT: out = bf16(sum * 2^(a_shift + b_shift)) where bit n of row r of in_mask is set, else 0; amax as
// above. out_mask and amax_out may be NULL. Rows past row_count are neither read nor written.
// INPUT_GRADIENT_SUM (bf16 operands only): INPUT_GRADIENT of a and b (stored to second.first_out) and of second.a and
// second.b, then out = bf16(first + second) (spc_add_bf16's rounding); amax of that sum. The block computes the
// first product, stores it, and computes the second in the same registers; each of the two is INPUT_GRADIENT's.
// MX (per-block scaling, gpu_api.h): a_shift and b_shift are not read; a_scales [rows][mx_scale_stride(k_width)] and
// b_scales [n_width][mx_scale_stride(k_width)] give every row of a and of b a scale per k32 block, applied by the
// tensor core (mma_mx_16832). Each stage's two k32 blocks share one 32-bit word of scales (blocks 2 s and 2 s + 1
// lie in word s / 2); a thread loads the words of the rows it supplies one stage ahead.
constexpr int TMA_BARRIERS = STAGES * STAGE_BYTES;
constexpr int TMA_SMEM_BYTES = TMA_BARRIERS + STAGES * 8;
static_assert(TMA_SMEM_BYTES * BLOCKS_PER_SM <= 101376, "TMA TN kernel fits 2 blocks/SM on sm_120");

template <int A_FORMAT, int EPILOGUE, bool MX>
__global__ void __launch_bounds__(THREADS, BLOCKS_PER_SM)
linear_kernel(const __grid_constant__ CUtensorMap a_map, const __grid_constant__ CUtensorMap b_map,
              const __grid_constant__ CUtensorMap a2_map, const __grid_constant__ CUtensorMap b2_map,
              const int32_t *__restrict__ a_shift, const uint8_t *__restrict__ a_scales,
              const int32_t *__restrict__ b_shift, const uint8_t *__restrict__ b_scales,
              const uint16_t *__restrict__ bias, const uint8_t *__restrict__ in_mask, int k_width, int n_width,
              int row_count, uint16_t *__restrict__ out, uint8_t *__restrict__ out_mask, uint32_t *__restrict__ amax_out,
              CodesOut codes_out, SecondProduct second) {
    static_assert(EPILOGUE != INPUT_GRADIENT_SUM || (A_FORMAT == BF16_OPERANDS && !MX), "the sum is of bf16 products");
    extern __shared__ __align__(1024) uint8_t smem[];
    const int n0 = blockIdx.x * BN, m0 = blockIdx.y * BM;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int warp_m = warp >> 2, warp_n = warp & 3;
    const bool first_block = blockIdx.x == 0 && blockIdx.y == 0 && tid == 0;

    // codes: the scale they are written at (CodesOut above)
    Fp8TensorScale code_scale{};
    bool keep_codes = true;  // the resolving launch: the predicted scale of the FP8 codes holds (or there are none)
    if (codes_out.codes != nullptr) {
        if (codes_out.resolve) {
            code_scale = fp8_tensor_scale(*amax_out, codes_out.format);
            const int predicted = codes_out.shift[1];
            // the predicted scale stays when it is the tensor's, or (slack) up to slack binades larger
            keep_codes = !code_scale.not_finite && predicted >= code_scale.shift &&
                         predicted <= code_scale.shift + codes_out.slack;
            if (!keep_codes && codes_out.slack > 0 && !code_scale.not_finite && *amax_out != 0u) {
                const int centred = min(code_scale.shift + codes_out.slack / 2, FP8_SHIFT_MAX);
                code_scale = Fp8TensorScale{fp8_scale(centred), centred, false};
            }
            // kept: should the NVFP4 output make this launch write again, the FP8 codes come out as they are
            if (keep_codes) code_scale = Fp8TensorScale{fp8_scale(predicted), predicted, false};
            if (first_block) codes_out.shift[0] = code_scale.shift;
        } else {
            const int predicted = codes_out.shift[0];
            if (first_block) codes_out.shift[1] = predicted;
            code_scale = Fp8TensorScale{fp8_scale(predicted), predicted, false};
        }
    }
    // NVFP4 output: the tensor shift its codes are written at
    int nvfp4_out_shift = 0;
    bool keep_nvfp4 = true;
    if (codes_out.nvfp4_codes != nullptr) {
        if (codes_out.resolve) {
            nvfp4_out_shift = nvfp4_resolved_shift(*amax_out, codes_out.nvfp4_shift[1], keep_nvfp4);
            if (first_block) codes_out.nvfp4_shift[0] = nvfp4_out_shift;
        } else {
            nvfp4_out_shift = codes_out.nvfp4_shift[0];
            if (first_block) codes_out.nvfp4_shift[1] = nvfp4_out_shift;
        }
    }
    const bool as_codes = codes_out.codes != nullptr || codes_out.nvfp4_codes != nullptr;
    const bool resolving = as_codes && codes_out.resolve;
    if (resolving && keep_codes && keep_nvfp4) return;
    const bool nvfp4_out_not_finite = nvfp4_out_shift == SPC_NVFP4_SHIFT_NOT_FINITE;
    const Fp8Scale nvfp4_out_scale = nvfp4_tensor_scale(nvfp4_out_shift);

    // MX: the scale words of this thread's rows of a (one per m16 tile: row lane / 4 + 8 (lane & 1), the rows the
    // tensor core reads from lanes 0 and 1 of each quad) and of b (one per n8 tile: column lane / 4); rows past the
    // ends get the scale 1 (their codes are zero)
    const int scale_stride = MX ? mx_scale_stride(k_width) : 0;
    uint32_t a_scale_words[4] = {0u, 0u, 0u, 0u}, b_scale_words[4] = {0u, 0u, 0u, 0u};
    auto load_scale_words = [&](int stage, uint32_t (&a_words)[4], uint32_t (&b_words)[4]) {
        const int word = stage / 2 * 4;  // byte offset of the word in a row of scales
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int m = m0 + warp_m * 64 + i * 16 + (lane >> 2) + 8 * (lane & 1);
            a_words[i] = m < row_count ? *(const uint32_t *) (a_scales + (int64_t) m * scale_stride + word) : 0x7F7F7F7Fu;
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int n = n0 + warp_n * 32 + j * 8 + (lane >> 2);
            b_words[j] = n < n_width ? *(const uint32_t *) (b_scales + (int64_t) n * scale_stride + word) : 0x7F7F7F7Fu;
        }
    };
    if constexpr (MX) load_scale_words(0, a_scale_words, b_scale_words);
    // NVFP4: a stage (64 bytes, 128 values) has eight scale bytes per row, four per k step: one 64-bit word, the
    // first k step's bytes in its low half. The lanes and rows are those of the MX words above. A thread's eight
    // rows of scales start at addresses that are fixed for the block (launch_linear checks that they are multiples
    // of 8), so a stage costs eight loads and no address arithmetic beyond the stage's offset: computed per word,
    // that arithmetic was 30 % of the product's time (Nsight Compute, 2026-11-25: 347 instructions per stage
    // against 100 in the FP8 kernel). Rows past the ends take row 0's scales instead of unit ones: their codes are
    // zero, a product of zeros is zero at any scale, and their outputs are not stored.
    const uint8_t *a_scale_rows[4] = {nullptr, nullptr, nullptr, nullptr};
    const uint8_t *b_scale_rows[4] = {nullptr, nullptr, nullptr, nullptr};
    if constexpr (A_FORMAT == NVFP4_OPERANDS) {
        const int64_t scale_stride = k_width / 8;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int m = m0 + warp_m * 64 + i * 16 + (lane >> 2) + 8 * (lane & 1);
            a_scale_rows[i] = a_scales + (m < row_count ? m : 0) * scale_stride;
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int n = n0 + warp_n * 32 + j * 8 + (lane >> 2);
            b_scale_rows[j] = b_scales + (n < n_width ? n : 0) * scale_stride;
        }
    }
    uint64_t a_nvfp4_words[4] = {0u, 0u, 0u, 0u}, b_nvfp4_words[4] = {0u, 0u, 0u, 0u};
    auto load_nvfp4_words = [&](int stage, uint64_t (&a_words)[4], uint64_t (&b_words)[4]) {
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            a_words[t] = *(const uint64_t *) (a_scale_rows[t] + stage * 8);
            b_words[t] = *(const uint64_t *) (b_scale_rows[t] + stage * 8);
        }
    };
    if constexpr (A_FORMAT == NVFP4_OPERANDS) load_nvfp4_words(0, a_nvfp4_words, b_nvfp4_words);

    const uint32_t smem_base = smem_u32(smem);

    // Precomputed base ldmatrix byte offsets for k = 0; row += 16 adds 1024 bytes (swizzle period is 8 rows) and
    // k = 32 flips bit 5 (^ 32u) in tile_offset. Keeping scalar bases frees 4 registers vs [4]+[2] arrays.
    const uint32_t a_ldm0 = tile_offset(warp_m * 64 + (lane & 15), (lane >> 4) * 16);
    const uint32_t b_ldm0 =
        A_TILE_BYTES + tile_offset(warp_n * 32 + ((lane >> 3) >> 1) * 8 + (lane & 7), ((lane >> 3) & 1) * 16);

    float acc[4][4][4];
    uint32_t first_bf16[EPILOGUE == INPUT_GRADIENT_SUM ? 4 : 1][EPILOGUE == INPUT_GRADIENT_SUM ? 4 : 1][2];
    if constexpr (EPILOGUE == INPUT_GRADIENT_SUM) {
        // Unified continuous 3-slot TMA ring across both products: stages product 0's bf16 results in registers
        // (first_bf16, 32 regs/thread) instead of writing and re-reading [rows][n_width] through second.first_out,
        // and overlaps product 1's first stages with product 0's final stages with zero pipeline drain.
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                #pragma unroll
                for (int r = 0; r < 4; ++r) acc[i][j][r] = 0.0f;

        const int stages0 = k_width / BK;
        const int total_stages = stages0 + second.k_width / BK;
        const uint32_t full = smem_base + TMA_BARRIERS;
        if (tid == 0) {
            #pragma unroll
            for (int s = 0; s < STAGES; ++s) mbarrier_init(full + 8 * s, 1);
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
        __syncthreads();
        auto load_tma_sum = [&](int gstage, int slot) {
            if (tid == 0) {
                const uint32_t a_tile = smem_base + (uint32_t) slot * STAGE_BYTES;
                const uint32_t b_tile = a_tile + A_TILE_BYTES;
                const uint32_t barrier = full + 8 * slot;
                mbarrier_expect_bytes(barrier, A_TILE_BYTES + B_TILE_BYTES);
                const bool is_second = gstage >= stages0;
                const int x = (is_second ? gstage - stages0 : gstage) * BK;
                tma_load_2d(a_tile, is_second ? &a2_map : &a_map, x, m0, barrier);
                tma_load_2d(b_tile, is_second ? &b2_map : &b_map, x, n0, barrier);
            }
        };
        #pragma unroll
        for (int s = 0; s < STAGES - 1; ++s) {
            if (s < total_stages) load_tma_sum(s, s);
        }
        int cur_slot = 0, next_slot = STAGES - 1;
        uint32_t phase = 0;
        for (int gstage = 0; gstage < total_stages; ++gstage) {
            if (gstage == stages0) {
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        first_bf16[i][j][0] = pack_bf16x2(acc[i][j][0], acc[i][j][1]);
                        first_bf16[i][j][1] = pack_bf16x2(acc[i][j][2], acc[i][j][3]);
                        acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;
                    }
            }
            const int next = gstage + STAGES - 1;
            if (gstage > 0) __syncthreads();
            if (next < total_stages) load_tma_sum(next, next_slot);
            next_slot = next_slot == STAGES - 1 ? 0 : next_slot + 1;
            mbarrier_wait(full + 8 * cur_slot, phase);
            const uint32_t stage_base = smem_base + (uint32_t) cur_slot * STAGE_BYTES;
            if (++cur_slot == STAGES) {
                cur_slot = 0;
                phase ^= 1u;
            }
            #pragma unroll
            for (int k = 0; k < BK; k += 32) {
                const uint32_t k_flip = (uint32_t) k;
                const uint32_t a_base = stage_base + (a_ldm0 ^ k_flip);
                const uint32_t b_base = stage_base + (b_ldm0 ^ k_flip);
                uint32_t afrag[2][4], bfrag[4][2];
                ldmatrix_x4(afrag[0], a_base);
                #pragma unroll
                for (int pair = 0; pair < 2; ++pair) {
                    uint32_t r[4];
                    ldmatrix_x4(r, b_base + (uint32_t) (pair * 1024));
                    bfrag[2 * pair][0] = r[0];
                    bfrag[2 * pair][1] = r[1];
                    bfrag[2 * pair + 1][0] = r[2];
                    bfrag[2 * pair + 1][1] = r[3];
                }
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (i + 1 < 4) ldmatrix_x4(afrag[(i + 1) & 1], a_base + (uint32_t) ((i + 1) * 1024));
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) mma_16816(acc[i][j], afrag[i & 1], bfrag[j][0], bfrag[j][1]);
                }
            }
        }
    } else {
    // acc = the block's tile of the product of a_map and b_map via 2D TMA with 64-byte swizzle (3-slot mbarrier pipeline).
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                #pragma unroll
                for (int r = 0; r < 4; ++r) acc[i][j][r] = 0.0f;

        const int stage_count = k_width / BK;
        const uint32_t full = smem_base + TMA_BARRIERS;
        if (tid == 0) {
            #pragma unroll
            for (int s = 0; s < STAGES; ++s) mbarrier_init(full + 8 * s, 1);
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
        __syncthreads();
        auto load_tma = [&](int stage, int slot) {
            if (tid == 0) {
                const uint32_t a_tile = smem_base + (uint32_t) slot * STAGE_BYTES;
                const uint32_t b_tile = a_tile + A_TILE_BYTES;
                const uint32_t barrier = full + 8 * slot;
                mbarrier_expect_bytes(barrier, A_TILE_BYTES + B_TILE_BYTES);
                const int x = stage * BK;
                tma_load_2d(a_tile, &a_map, x, m0, barrier);
                tma_load_2d(b_tile, &b_map, x, n0, barrier);
            }
        };
        #pragma unroll
        for (int stage = 0; stage < STAGES - 1; ++stage) {
            if (stage < stage_count) load_tma(stage, stage);
        }
        int cur_slot = 0, next_slot = STAGES - 1;
        uint32_t phase = 0;
        for (int stage = 0; stage < stage_count; ++stage) {
            if (stage > 0) __syncthreads();
            const int next = stage + STAGES - 1;
            if (next < stage_count) load_tma(next, next_slot);
            next_slot = next_slot == STAGES - 1 ? 0 : next_slot + 1;
            mbarrier_wait(full + 8 * cur_slot, phase);
            const uint32_t stage_base = smem_base + (uint32_t) cur_slot * STAGE_BYTES;
            if (++cur_slot == STAGES) {
                cur_slot = 0;
                phase ^= 1u;
            }
            uint32_t a_words[4], b_words[4];  // MX: this stage's scale words; the next stage's are loaded meanwhile
            if constexpr (MX) {
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    a_words[t] = a_scale_words[t];
                    b_words[t] = b_scale_words[t];
                }
                if (stage + 1 < stage_count) load_scale_words(stage + 1, a_scale_words, b_scale_words);
            }
            uint64_t a_stage_words[4], b_stage_words[4];  // NVFP4: the same, both k steps of the stage in a word
            if constexpr (A_FORMAT == NVFP4_OPERANDS) {
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    a_stage_words[t] = a_nvfp4_words[t];
                    b_stage_words[t] = b_nvfp4_words[t];
                }
                // the last stage loads its own words again: no branch, and nothing read past a row's end
                load_nvfp4_words(min(stage + 1, stage_count - 1), a_nvfp4_words, b_nvfp4_words);
            }
            #pragma unroll
            for (int k = 0; k < BK; k += 32) {
                uint32_t afrag[4][4], bfrag[4][2];
                const uint32_t k_flip = (uint32_t) k;
                const uint32_t a_base = stage_base + (a_ldm0 ^ k_flip);
                const uint32_t b_base = stage_base + (b_ldm0 ^ k_flip);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    ldmatrix_x4(afrag[i], a_base + (uint32_t) (i * 1024));
                }
                #pragma unroll
                for (int pair = 0; pair < 2; ++pair) {
                    uint32_t r[4];
                    ldmatrix_x4(r, b_base + (uint32_t) (pair * 1024));
                    bfrag[2 * pair][0] = r[0];
                    bfrag[2 * pair][1] = r[1];
                    bfrag[2 * pair + 1][0] = r[2];
                    bfrag[2 * pair + 1][1] = r[3];
                }
                if constexpr (MX) {
                    // the byte of this k32 block (block 2 stage + k / 32 of the row) moved to byte 0
                    const uint32_t selector = (uint32_t) ((stage * 2 + k / 32) & 3);
                    uint32_t a_scale[4], b_scale[4];
                    #pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        a_scale[t] = __byte_perm(a_words[t], 0u, selector);
                        b_scale[t] = __byte_perm(b_words[t], 0u, selector);
                    }
                    #pragma unroll
                    for (int i = 0; i < 4; ++i)
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            mma_mx_16832<A_FORMAT>(acc[i][j], afrag[i], bfrag[j][0], bfrag[j][1], a_scale[i], b_scale[j]);
                        }
                } else if constexpr (A_FORMAT == NVFP4_OPERANDS) {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i)
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            // k is 0 or 32: the k step's four scale bytes are bits k to k + 31 of the stage's word
                            mma_nvfp4_16864(acc[i][j], afrag[i], bfrag[j][0], bfrag[j][1],
                                            (uint32_t) (a_stage_words[i] >> k), (uint32_t) (b_stage_words[j] >> k));
                        }
                } else if constexpr (A_FORMAT == BF16_OPERANDS) {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i)
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) mma_16816(acc[i][j], afrag[i], bfrag[j][0], bfrag[j][1]);
                } else {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i)
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) mma_fp8_16832<A_FORMAT>(acc[i][j], afrag[i], bfrag[j][0], bfrag[j][1]);
                }
            }
        }
    }

    // per tensor: the two shifts; MX: the tensor core applied the scales; bf16 operands: none
    float epilogue_scale = MX || A_FORMAT == BF16_OPERANDS ? 1.0f : ldexpf(1.0f, *a_shift + *b_shift);
    if constexpr (A_FORMAT == NVFP4_OPERANDS) {
        // an operand that is not finite (fp8_common.cuh, nvfp4_shift_of_amax_bits): every sum becomes NaN, as the
        // NaN codes of an FP8 operand make it
        if (*a_shift == SPC_NVFP4_SHIFT_NOT_FINITE || *b_shift == SPC_NVFP4_SHIFT_NOT_FINITE) {
            epilogue_scale = __uint_as_float(0x7FC00000u);
        }
    }
    const float scale = epilogue_scale;
    // a mask row is n_width bits rounded up to 128 (spc_relu_mask_row_bits)
    const int64_t mask_row_bytes = (int64_t) (n_width + 127) / 128 * 16;
    // INPUT_GRADIENT: the mask bits of the warp's 32 columns in each of this lane's 8 rows (i, h), one 32-bit word per
    // row (bit 8 j + c: column 8 j + c of the warp's), 0 past the ends; loaded together, ahead of their use
    const bool warp_columns_inside = n0 + warp_n * 32 < n_width;  // n_width % 64 == 0: all 32 or none
    auto load_mask_words = [&](const uint8_t *mask, uint32_t (&words)[8]) {
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            const int m = m0 + warp_m * 64 + (t >> 1) * 16 + (lane >> 2) + (t & 1) * 8;
            words[t] = m < row_count && warp_columns_inside
                           ? *(const uint32_t *) (mask + (int64_t) m * mask_row_bytes + (n0 + warp_n * 32) / 8)
                           : 0u;
        }
    };
    // INPUT_GRADIENT's two values of block j (columns 8 j + 2 (lane & 3) and the next) of a row from their sums: scaled
    // where the row's mask bits are set, else 0, rounded to bf16 in one word. (Sums by value: acc indexed through a
    // lambda that is called twice would have to live in memory.)
    auto masked_pair = [&](uint32_t mask_word, float lo_sum, float hi_sum, int j) -> uint32_t {
        const int bit = j * 8 + (lane & 3) * 2;
        const float lo = (mask_word >> bit) & 1u ? lo_sum * scale : 0.0f;
        const float hi = (mask_word >> (bit + 1)) & 1u ? hi_sum * scale : 0.0f;
        return pack_bf16x2(lo, hi);
    };

    // Epilogue: one row m of the warp's tile at a time (i, h): the four lanes of a quad hold columns 2 q and
    // 2 q + 1 of each of the four 8-column blocks j; after quad_transpose lane q holds all 8 columns of block q and
    // stores them in one piece: 8 codes, 8 bf16 values, one mask byte (combined to one 32-bit store per quad).
    const int quad = lane & 3;
    const int n_local = warp_n * 32 + quad * 8;
    const int n_lane = n0 + n_local;  // this lane's 8 columns after the transpose
    const bool columns_inside = warp_columns_inside;
    uint32_t mask_words[8];
    if constexpr (EPILOGUE != FORWARD_RELU) load_mask_words(in_mask, mask_words);
    float2 bias_pairs[4];  // FORWARD_RELU: the bias of columns j * 8 + 2 quad, + 1
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        bias_pairs[j] = make_float2(0.0f, 0.0f);
        if (EPILOGUE == FORWARD_RELU && columns_inside) {
            const uint32_t bits = *(const uint32_t *) (bias + n0 + warp_n * 32 + j * 8 + quad * 2);
            bias_pairs[j] = make_float2(bf16_bits_to_f32(bits & 0xFFFFu), bf16_bits_to_f32(bits >> 16));
        }
    }
    uint32_t largest = 0u;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int m_local = warp_m * 64 + i * 16 + (lane >> 2) + h * 8;
            const int m = m0 + m_local;
            uint32_t pairs[4], values[4];  // two bf16 values each: pairs by block j, values by column pair k
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if constexpr (EPILOGUE == FORWARD_RELU) {
                    pairs[j] = pack_bf16x2(fmaxf(acc[i][j][h * 2] * scale + bias_pairs[j].x, 0.0f),
                                           fmaxf(acc[i][j][h * 2 + 1] * scale + bias_pairs[j].y, 0.0f));
                } else if constexpr (EPILOGUE == INPUT_GRADIENT_SUM) {
                    const uint32_t mask_word = mask_words[i * 2 + h];
                    const int bit = j * 8 + (lane & 3) * 2;
                    const uint32_t f_pair = first_bf16[i][j][h];
                    const uint32_t s_pair = pack_bf16x2(acc[i][j][h * 2], acc[i][j][h * 2 + 1]);
                    const float lo = ((mask_word >> bit) & 1u)
                                         ? (bf16_bits_to_f32(f_pair & 0xFFFFu) + bf16_bits_to_f32(s_pair & 0xFFFFu))
                                         : 0.0f;
                    const float hi = ((mask_word >> (bit + 1)) & 1u)
                                         ? (bf16_bits_to_f32(f_pair >> 16) + bf16_bits_to_f32(s_pair >> 16))
                                         : 0.0f;
                    pairs[j] = pack_bf16x2(lo, hi);
                } else {
                    pairs[j] = masked_pair(mask_words[i * 2 + h], acc[i][j][h * 2], acc[i][j][h * 2 + 1], j);
                }
            }
            quad_transpose(pairs, values);  // all lanes, before any of them leaves the row
            uint32_t packed_mask_word = 0u;
            if (EPILOGUE == FORWARD_RELU && out_mask != nullptr && !resolving) {
                // Pack 4 consecutive mask bytes across the quad into one aligned 32-bit store (4x fewer stores/sectors).
                uint32_t mask_byte = 0u;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const uint32_t lo = values[k] & 0xFFFFu;
                    const uint32_t hi = values[k] >> 16;
                    mask_byte |= ((lo > 0u && lo < 0x8000u) || lo > 0xFF80u ? 1u : 0u) << (2 * k);
                    mask_byte |= ((hi > 0u && hi < 0x8000u) || hi > 0xFF80u ? 1u : 0u) << (2 * k + 1);
                }
                packed_mask_word = mask_byte;
                packed_mask_word |= __shfl_xor_sync(0xffffffffu, packed_mask_word, 1) << 8;
                packed_mask_word |= __shfl_xor_sync(0xffffffffu, packed_mask_word, 2) << 16;
            }
            if (m >= row_count || !columns_inside) continue;
            if (codes_out.codes != nullptr) {
                // the codes of the bf16 values (spc_fp8_cast_bf16_with_amax's rule); NaN codes for a tensor that is
                // not finite
                uint32_t code_pairs[4];
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float value_lo = bf16_bits_to_f32(values[k] & 0xFFFFu) * code_scale.scale.into_format;
                    const float value_hi = bf16_bits_to_f32(values[k] >> 16) * code_scale.scale.into_format;
                    code_pairs[k] = code_scale.not_finite         ? 0x7F7Fu
                                    : codes_out.format == SPC_FP8_E4M3 ? f32x2_to_e4m3x2(value_lo, value_hi)
                                                                       : f32x2_to_e5m2x2(value_lo, value_hi);
                }
                *(uint2 *) (codes_out.codes + (int64_t) m * n_width + n_lane) =
                    make_uint2(code_pairs[0] | (code_pairs[1] << 16), code_pairs[2] | (code_pairs[3] << 16));
            }
            if (codes_out.nvfp4_codes != nullptr) {
                // The NVFP4 codes of the bf16 values (spc_nvfp4_quantize_bf16_rows's rule at the shift above). The
                // lanes of a quad have their rows and columns inside together, so its four lanes are all here.
                constexpr bool stochastic = EPILOGUE != FORWARD_RELU;  // CodesOut: activations to nearest
                nvfp4_store_block_half(values, lane, m, n_lane, n_width, nvfp4_out_scale, nvfp4_out_not_finite, stochastic,
                                       codes_out.nvfp4_seed, codes_out.nvfp4_codes, codes_out.nvfp4_scales);
            }
            if (as_codes) {
                if (resolving) continue;  // the mask and the largest magnitude are the first launch's
            } else {
                *(uint4 *) (out + (int64_t) m * n_width + n_lane) = make_uint4(values[0], values[1], values[2], values[3]);
            }
            #pragma unroll
            for (int k = 0; k < 4; ++k) largest = max(largest, max(values[k] & 0x7FFFu, (values[k] >> 16) & 0x7FFFu));
            if (EPILOGUE == FORWARD_RELU && out_mask != nullptr && quad == 0) {
                *(uint32_t *) (out_mask + (int64_t) m * mask_row_bytes + (n0 + warp_n * 32) / 8) = packed_mask_word;
            }
        }
    }
    if (amax_out != nullptr && !resolving) {
        largest = __reduce_max_sync(0xffffffffu, largest);
        if (lane == 0 && largest != 0u) atomicMax(amax_out, largest);
    }
}

// Persistent 128x256 4-stage TMA kernel (16 warps = 512 threads, 1 block/SM, 96 KiB smem, zero __syncthreads() in
// the main loop) for FORWARD_RELU when n_width % 256 == 0: cuts A (402 MB) L2 traffic in half compared to 128x128,
// keeps n0 constant across all tiles owned by a block (so bias is loaded once and B slices stay hot per SM), and
// overlaps epilogue stores with the next tile's TMA prologue via warp-asynchronous full/empty mbarriers.
// Note: INPUT_GRADIENT stays on the 48 KiB 128x128 kernel so it can co-execute in the SM slots left free by
// weight_gradient_kernel (48 KiB) on the side stream.
constexpr int P_BM = 128;
constexpr int P_BN = 256;
constexpr int P_BK = 64;
constexpr int P_STAGES = 4;
constexpr int P_THREADS = 512;
constexpr int P_A_BYTES = P_BM * P_BK;
constexpr int P_B_BYTES = P_BN * P_BK;
constexpr int P_STAGE_BYTES = P_A_BYTES + P_B_BYTES;
constexpr int P_FULL_OFF = P_STAGES * P_STAGE_BYTES;
constexpr int P_EMPTY_OFF = P_FULL_OFF + P_STAGES * 8;
constexpr int P_SMEM_BYTES = P_EMPTY_OFF + P_STAGES * 8;
static_assert(P_SMEM_BYTES <= 101376, "128x256 4-stage TMA fits within 99 KiB dynamic smem on sm_120");

template <int A_FORMAT>
__global__ void __launch_bounds__(P_THREADS, 1)
linear_persistent_128x256_forward_kernel(const __grid_constant__ CUtensorMap a_map,
                                         const __grid_constant__ CUtensorMap b_map, const int32_t *__restrict__ a_shift,
                                         const int32_t *__restrict__ b_shift, const uint16_t *__restrict__ bias,
                                         int k_width, int n_width, int row_count, int grid_n, int m_stride,
                                         uint16_t *__restrict__ out, uint8_t *__restrict__ out_mask,
                                         uint32_t *__restrict__ amax_out, CodesOut codes_out) {
    static_assert(A_FORMAT == SPC_FP8_E4M3 || A_FORMAT == SPC_FP8_E5M2, "FP8 per-tensor forward kernel");
    extern __shared__ __align__(1024) uint8_t smem[];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int warp_m = warp >> 3, warp_n = warp & 7;  // 2 along M (64 each) x 8 along N (32 each)
    const bool first_block = blockIdx.x == 0 && tid == 0;

    Fp8TensorScale code_scale{};
    bool keep_codes = true;
    if (codes_out.codes != nullptr) {
        if (codes_out.resolve) {
            code_scale = fp8_tensor_scale(*amax_out, codes_out.format);
            const int predicted = codes_out.shift[1];
            keep_codes = !code_scale.not_finite && predicted >= code_scale.shift &&
                         predicted <= code_scale.shift + codes_out.slack;
            if (!keep_codes && codes_out.slack > 0 && !code_scale.not_finite && *amax_out != 0u) {
                const int centred = min(code_scale.shift + codes_out.slack / 2, FP8_SHIFT_MAX);
                code_scale = Fp8TensorScale{fp8_scale(centred), centred, false};
            }
            if (keep_codes) code_scale = Fp8TensorScale{fp8_scale(predicted), predicted, false};
            if (first_block) codes_out.shift[0] = code_scale.shift;
        } else {
            const int predicted = codes_out.shift[0];
            if (first_block) codes_out.shift[1] = predicted;
            code_scale = Fp8TensorScale{fp8_scale(predicted), predicted, false};
        }
    }
    int nvfp4_out_shift = 0;
    bool keep_nvfp4 = true;
    if (codes_out.nvfp4_codes != nullptr) {
        if (codes_out.resolve) {
            nvfp4_out_shift = nvfp4_resolved_shift(*amax_out, codes_out.nvfp4_shift[1], keep_nvfp4);
            if (first_block) codes_out.nvfp4_shift[0] = nvfp4_out_shift;
        } else {
            nvfp4_out_shift = codes_out.nvfp4_shift[0];
            if (first_block) codes_out.nvfp4_shift[1] = nvfp4_out_shift;
        }
    }
    const bool as_codes = codes_out.codes != nullptr || codes_out.nvfp4_codes != nullptr;
    const bool resolving = as_codes && codes_out.resolve;
    if (resolving && keep_codes && keep_nvfp4) return;
    const bool nvfp4_out_not_finite = nvfp4_out_shift == SPC_NVFP4_SHIFT_NOT_FINITE;
    const Fp8Scale nvfp4_out_scale = nvfp4_tensor_scale(nvfp4_out_shift);

    const uint32_t smem_base = smem_u32(smem);
    const uint32_t full = smem_base + P_FULL_OFF;
    const uint32_t empty = smem_base + P_EMPTY_OFF;
    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < P_STAGES; ++s) {
            mbarrier_init(full + 8 * s, 1);
            mbarrier_init(empty + 8 * s, 16);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();

    const uint32_t a_ldm0 = tile_offset(warp_m * 64 + (lane & 15), (lane >> 4) * 16);
    const uint32_t b_ldm0 =
        P_A_BYTES + tile_offset(warp_n * 32 + ((lane >> 3) >> 1) * 8 + (lane & 7), ((lane >> 3) & 1) * 16);

    const float scale = ldexpf(1.0f, *a_shift + *b_shift);
    const int64_t mask_row_bytes = (int64_t) (n_width + 127) / 128 * 16;
    const int n0 = ((int) blockIdx.x % grid_n) * P_BN;
    const int m0_start = ((int) blockIdx.x / grid_n) * P_BM;
    const int m0_step = m_stride * P_BM;
    const int stages_per_tile = k_width / P_BK;
    const int quad = lane & 3;
    const int n_lane = n0 + warp_n * 32 + quad * 8;

    float2 bias_pairs[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t bits = *(const uint32_t *) (bias + n0 + warp_n * 32 + j * 8 + quad * 2);
        bias_pairs[j] = make_float2(bf16_bits_to_f32(bits & 0xFFFFu), bf16_bits_to_f32(bits >> 16));
    }

    int prod_m0 = m0_start;
    int prod_s = 0;
    int prod_issued = 0;
    auto issue_next_tma = [&]() {
        if (prod_m0 >= row_count) return;
        const int slot = prod_issued & (P_STAGES - 1);
        if (prod_issued >= P_STAGES) {
            const uint32_t empty_phase = (uint32_t) (((prod_issued >> 2) ^ 1) & 1);
            mbarrier_wait(empty + 8 * slot, empty_phase);
        }
        const uint32_t a_tile = smem_base + (uint32_t) slot * P_STAGE_BYTES;
        const uint32_t b_tile = a_tile + P_A_BYTES;
        const uint32_t barrier = full + 8 * slot;
        mbarrier_expect_bytes(barrier, P_STAGE_BYTES);
        const int x = prod_s * P_BK;
        tma_load_2d(a_tile, &a_map, x, prod_m0, barrier);
        tma_load_2d(b_tile, &b_map, x, n0, barrier);
        ++prod_issued;
        if (++prod_s == stages_per_tile) {
            prod_s = 0;
            prod_m0 += m0_step;
        }
    };

    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < P_STAGES - 1; ++s) issue_next_tma();
    }

    int cons_slot = 0;
    uint32_t cons_full_phase = 0;
    uint32_t largest = 0u;

    for (int m0 = m0_start; m0 < row_count; m0 += m0_step) {
        float acc[4][4][4];
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                #pragma unroll
                for (int r = 0; r < 4; ++r) acc[i][j][r] = 0.0f;

        for (int stage = 0; stage < stages_per_tile; ++stage) {
            mbarrier_wait(full + 8 * cons_slot, cons_full_phase);
            const uint32_t stage_base = smem_base + (uint32_t) cons_slot * P_STAGE_BYTES;
            #pragma unroll
            for (int k = 0; k < P_BK; k += 32) {
                const uint32_t k_flip = (uint32_t) k;
                const uint32_t a_base = stage_base + (a_ldm0 ^ k_flip);
                const uint32_t b_base = stage_base + (b_ldm0 ^ k_flip);
                uint32_t afrag[4][4], bfrag[4][2];
                #pragma unroll
                for (int i = 0; i < 4; ++i) ldmatrix_x4(afrag[i], a_base + (uint32_t) (i * 1024));
                #pragma unroll
                for (int pair = 0; pair < 2; ++pair) {
                    uint32_t r[4];
                    ldmatrix_x4(r, b_base + (uint32_t) (pair * 1024));
                    bfrag[2 * pair][0] = r[0];
                    bfrag[2 * pair][1] = r[1];
                    bfrag[2 * pair + 1][0] = r[2];
                    bfrag[2 * pair + 1][1] = r[3];
                }
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        mma_fp8_16832<A_FORMAT>(acc[i][j], afrag[i], bfrag[j][0], bfrag[j][1]);
                    }
            }
            __syncwarp();
            if (lane == 0) mbarrier_arrive(empty + 8 * cons_slot);
            if (++cons_slot == P_STAGES) {
                cons_slot = 0;
                cons_full_phase ^= 1u;
            }
            if (tid == 0) issue_next_tma();
        }

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int m = m0 + warp_m * 64 + i * 16 + (lane >> 2) + h * 8;
                uint32_t pairs[4], values[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    pairs[j] = pack_bf16x2(fmaxf(acc[i][j][h * 2] * scale + bias_pairs[j].x, 0.0f),
                                           fmaxf(acc[i][j][h * 2 + 1] * scale + bias_pairs[j].y, 0.0f));
                }
                quad_transpose(pairs, values);
                uint32_t packed_mask_word = 0u;
                if (out_mask != nullptr && !resolving) {
                    uint32_t mask_byte = 0u;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const uint32_t lo = values[k] & 0xFFFFu;
                        const uint32_t hi = values[k] >> 16;
                        mask_byte |= ((lo > 0u && lo < 0x8000u) || lo > 0xFF80u ? 1u : 0u) << (2 * k);
                        mask_byte |= ((hi > 0u && hi < 0x8000u) || hi > 0xFF80u ? 1u : 0u) << (2 * k + 1);
                    }
                    packed_mask_word = mask_byte;
                    packed_mask_word |= __shfl_xor_sync(0xffffffffu, packed_mask_word, 1) << 8;
                    packed_mask_word |= __shfl_xor_sync(0xffffffffu, packed_mask_word, 2) << 16;
                }
                if (m >= row_count) continue;
                if (codes_out.codes != nullptr) {
                    uint32_t code_pairs[4];
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const float value_lo = bf16_bits_to_f32(values[k] & 0xFFFFu) * code_scale.scale.into_format;
                        const float value_hi = bf16_bits_to_f32(values[k] >> 16) * code_scale.scale.into_format;
                        code_pairs[k] = code_scale.not_finite              ? 0x7F7Fu
                                        : codes_out.format == SPC_FP8_E4M3 ? f32x2_to_e4m3x2(value_lo, value_hi)
                                                                           : f32x2_to_e5m2x2(value_lo, value_hi);
                    }
                    *(uint2 *) (codes_out.codes + (int64_t) m * n_width + n_lane) =
                        make_uint2(code_pairs[0] | (code_pairs[1] << 16), code_pairs[2] | (code_pairs[3] << 16));
                }
                if (codes_out.nvfp4_codes != nullptr) {
                    nvfp4_store_block_half(values, lane, m, n_lane, n_width, nvfp4_out_scale, nvfp4_out_not_finite,
                                           false, codes_out.nvfp4_seed, codes_out.nvfp4_codes, codes_out.nvfp4_scales);
                }
                if (as_codes) {
                    if (resolving) continue;
                } else {
                    *(uint4 *) (out + (int64_t) m * n_width + n_lane) =
                        make_uint4(values[0], values[1], values[2], values[3]);
                }
                #pragma unroll
                for (int k = 0; k < 4; ++k) largest = max(largest, max(values[k] & 0x7FFFu, (values[k] >> 16) & 0x7FFFu));
                if (out_mask != nullptr && quad == 0) {
                    *(uint32_t *) (out_mask + (int64_t) m * mask_row_bytes + (n0 + warp_n * 32) / 8) = packed_mask_word;
                }
            }
        }
    }
    if (amax_out != nullptr && !resolving) {
        largest = __reduce_max_sync(0xffffffffu, largest);
        if (lane == 0 && largest != 0u) atomicMax(amax_out, largest);
    }
}

int cached_device_sm_count() {
    static int counts[32] = {};
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) return 0;
    if (device >= 0 && device < 32 && counts[device] > 0) return counts[device];
    int sm_count = 0;
    if (cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device) != cudaSuccess) return 0;
    if (device >= 0 && device < 32) counts[device] = sm_count;
    return sm_count;
}

// MX: a_scales and b_scales given (per-block scaling), the shifts not read; else the reverse. codes_out.codes: the
// output as codes (CodesOut), out not written. a_format BF16_OPERANDS: both operands bf16, k_width counted in bytes
// (twice the summed width), no shifts or scales.
template <int EPILOGUE>
int launch_linear(cudaStream_t stream, const uint8_t *a, const int32_t *a_shift, const uint8_t *a_scales,
                  int32_t a_format, const uint8_t *b, const int32_t *b_shift, const uint8_t *b_scales,
                  const uint16_t *bias, const uint8_t *in_mask, int32_t k_width, int32_t n_width, int32_t row_count,
                  uint16_t *out, uint8_t *out_mask, uint32_t *amax_out, CodesOut codes_out = {},
                  SecondProduct second = {}) {
    if (a_format != SPC_FP8_E4M3 && a_format != SPC_FP8_E5M2 && a_format != BF16_OPERANDS && a_format != NVFP4_OPERANDS) {
        return (int) cudaErrorInvalidValue;
    }
    if (k_width <= 0 || n_width <= 0 || k_width % BK != 0 || n_width % 64 != 0 || row_count < 0) {
        return (int) cudaErrorInvalidValue;
    }
    const bool mx = a_scales != nullptr && a_format != NVFP4_OPERANDS;
    if (a_format == NVFP4_OPERANDS) {
        // block scales and tensor shifts of both operands; the forward product or the input gradient
        if (EPILOGUE == INPUT_GRADIENT_SUM || a_scales == nullptr || b_scales == nullptr || a_shift == nullptr ||
            b_shift == nullptr) {
            return (int) cudaErrorInvalidValue;
        }
        // the kernel reads a row's scale bytes of a stage as one 64-bit word (a row has k_width / 8 of them, a
        // multiple of 8 since k_width is one of BK)
        if ((uintptr_t) a_scales % 8 != 0 || (uintptr_t) b_scales % 8 != 0) return (int) cudaErrorInvalidValue;
    } else if (a_format == BF16_OPERANDS) {
        // bf16 operands: the input gradient alone or the sum of two (whose second product needs its operands)
        if (EPILOGUE == FORWARD_RELU || mx || b_scales != nullptr) return (int) cudaErrorInvalidValue;
        if (EPILOGUE == INPUT_GRADIENT_SUM && (second.a == nullptr || second.b == nullptr || second.first_out == nullptr ||
                                               second.k_width <= 0 || second.k_width % BK != 0)) {
            return (int) cudaErrorInvalidValue;
        }
    } else if (EPILOGUE == INPUT_GRADIENT_SUM) {
        return (int) cudaErrorInvalidValue;
    } else if (mx ? b_scales == nullptr : (a_shift == nullptr || b_shift == nullptr || b_scales != nullptr)) {
        return (int) cudaErrorInvalidValue;
    }
    if (codes_out.nvfp4_codes != nullptr &&
        (codes_out.nvfp4_scales == nullptr || codes_out.nvfp4_shift == nullptr || amax_out == nullptr)) {
        return (int) cudaErrorInvalidValue;
    }
    if (row_count == 0) return (int) cudaSuccess;
    const int32_t a_stride = EPILOGUE == INPUT_GRADIENT_SUM ? second.a_row_bytes : 0;
    if constexpr (EPILOGUE == FORWARD_RELU) {
        const bool use_128x256 =
            !mx && (a_format == SPC_FP8_E4M3 || a_format == SPC_FP8_E5M2) && (n_width % P_BN == 0) && row_count >= 256;
        if (use_128x256) {
            CUtensorMap a_map{}, b_map{};
            if (!encode_tn_map(&a_map, a, k_width, row_count, P_BM, 0, CU_TENSOR_MAP_L2_PROMOTION_L2_128B) ||
                !encode_tn_map(&b_map, b, k_width, n_width, P_BN, 0, CU_TENSOR_MAP_L2_PROMOTION_L2_128B)) {
                return (int) cudaErrorInvalidValue;
            }
            const int sm_count = cached_device_sm_count();
            const int grid_m = (row_count + P_BM - 1) / P_BM;
            const int grid_n = n_width / P_BN;
            const int max_m_waves = sm_count > 0 ? std::max(1, sm_count / grid_n) : grid_m;
            const int m_stride = std::min(grid_m, max_m_waves);
            const int num_blocks = m_stride * grid_n;
#define SPC_LAUNCH_PERSISTENT_FWD(FORMAT)                                                                          \
            {                                                                                                      \
                static bool smem_ok = false;                                                                       \
                auto kernel = linear_persistent_128x256_forward_kernel<FORMAT>;                                    \
                if (!smem_ok) {                                                                                    \
                    cudaError_t err = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,    \
                                                           P_SMEM_BYTES);                                          \
                    if (err != cudaSuccess) return (int) err;                                                      \
                    smem_ok = true;                                                                                \
                }                                                                                                  \
                kernel<<<num_blocks, P_THREADS, P_SMEM_BYTES, stream>>>(a_map, b_map, a_shift, b_shift, bias,      \
                                                                        k_width, n_width, row_count, grid_n,       \
                                                                        m_stride, out, out_mask, amax_out,         \
                                                                        codes_out);                                \
            }
            if (a_format == SPC_FP8_E5M2) {
                SPC_LAUNCH_PERSISTENT_FWD(SPC_FP8_E5M2)
            } else {
                SPC_LAUNCH_PERSISTENT_FWD(SPC_FP8_E4M3)
            }
#undef SPC_LAUNCH_PERSISTENT_FWD
            return (int) cudaGetLastError();
        }
    }
    CUtensorMap a_map{}, b_map{}, a2_map{}, b2_map{};
    if (!encode_tn_map(&a_map, a, k_width, row_count, BM, a_stride) || !encode_tn_map(&b_map, b, k_width, n_width, BN)) {
        return (int) cudaErrorInvalidValue;
    }
    if constexpr (EPILOGUE == INPUT_GRADIENT_SUM) {
        if (!encode_tn_map(&a2_map, second.a, second.k_width, row_count, BM, a_stride) ||
            !encode_tn_map(&b2_map, second.b, second.k_width, n_width, BN)) {
            return (int) cudaErrorInvalidValue;
        }
    }
    const dim3 grid((n_width + BN - 1) / BN, (row_count + BM - 1) / BM);
#define SPC_LAUNCH_LINEAR(FORMAT, MX)                                                                              \
    {                                                                                                              \
        static bool shared_memory_allowed = false;                                                                 \
        constexpr int smem_bytes = TMA_SMEM_BYTES;                                                                 \
        auto kernel = linear_kernel<FORMAT, EPILOGUE, MX>;                                                         \
        if (!shared_memory_allowed) {                                                                              \
            cudaError_t error = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes); \
            if (error != cudaSuccess) return (int) error;                                                          \
            shared_memory_allowed = true;                                                                          \
        }                                                                                                          \
        kernel<<<grid, THREADS, smem_bytes, stream>>>(a_map, b_map, a2_map, b2_map, a_shift, a_scales, b_shift,    \
                                                      b_scales, bias, in_mask, k_width, n_width, row_count, out,   \
                                                      out_mask, amax_out, codes_out, second);                      \
    }
    if constexpr (EPILOGUE == INPUT_GRADIENT_SUM) {
        SPC_LAUNCH_LINEAR(BF16_OPERANDS, false)
    } else {
        if constexpr (EPILOGUE == INPUT_GRADIENT) {
            if (a_format == BF16_OPERANDS) {
                SPC_LAUNCH_LINEAR(BF16_OPERANDS, false)
                return (int) cudaGetLastError();
            }
        }
        if (a_format == NVFP4_OPERANDS) {
            SPC_LAUNCH_LINEAR(NVFP4_OPERANDS, false)
        } else if (a_format == SPC_FP8_E5M2) {
            if (mx) SPC_LAUNCH_LINEAR(SPC_FP8_E5M2, true) else SPC_LAUNCH_LINEAR(SPC_FP8_E5M2, false)
        } else {
            if (mx) SPC_LAUNCH_LINEAR(SPC_FP8_E4M3, true) else SPC_LAUNCH_LINEAR(SPC_FP8_E4M3, false)
        }
    }
#undef SPC_LAUNCH_LINEAR
    return (int) cudaGetLastError();
}

}  // namespace tn

// Both entry points: shifts (per tensor) or scales (MX, per block), the other pair NULL.
int launch_weight_gradient(cudaStream_t stream, const uint8_t *grad_out, const int32_t *grad_out_shift,
                           const uint8_t *grad_scales, int32_t grad_out_format, const uint8_t *in,
                           const int32_t *in_shift, const uint8_t *in_scales, int32_t in_width, int32_t out_width,
                           int32_t rows, int32_t splits, float *workspace, uint16_t *grad_weight, uint16_t *grad_bias) {
    if (grad_out_format != SPC_FP8_E4M3 && grad_out_format != SPC_FP8_E5M2) return (int) cudaErrorInvalidValue;
    if (in_width <= 0 || out_width <= 0 || in_width % 64 != 0 || out_width % 64 != 0 || rows < 0 || splits < 1) {
        return (int) cudaErrorInvalidValue;
    }
    const bool mx = grad_scales != nullptr;
    if (mx ? in_scales == nullptr : (grad_out_shift == nullptr || in_shift == nullptr || in_scales != nullptr)) {
        return (int) cudaErrorInvalidValue;
    }
    CUtensorMap grad_map;
    if (!encode_rows_map(&grad_map, grad_out, out_width, rows)) return (int) cudaErrorInvalidValue;
    const int column_count = (in_width + BN - 1) / BN;
    const int rows_per_split = ((rows + splits - 1) / splits + BK - 1) / BK * BK;
    float *partial = workspace, *partial_bias = workspace + (int64_t) splits * out_width * in_width;
    const dim3 grid(column_count, (out_width + BM - 1) / BM, splits);
    const auto launch = [&](auto kernel, bool &smem_allowed) {
        if (!smem_allowed) {
            const cudaError_t error = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
            if (error != cudaSuccess) return error;
            smem_allowed = true;
        }
        kernel<<<grid, THREADS, SMEM_BYTES, stream>>>(grad_map, grad_scales, in, in_scales, out_width, in_width, rows,
                                                      rows_per_split, partial, partial_bias);
        return cudaGetLastError();
    };
    static bool allowed_e5m2_mx = false, allowed_e5m2 = false, allowed_e4m3_mx = false, allowed_e4m3 = false;
    cudaError_t error;
    if (grad_out_format == SPC_FP8_E5M2) {
        error = mx ? launch(weight_gradient_kernel<SPC_FP8_E5M2, true>, allowed_e5m2_mx)
                   : launch(weight_gradient_kernel<SPC_FP8_E5M2, false>, allowed_e5m2);
    } else {
        error = mx ? launch(weight_gradient_kernel<SPC_FP8_E4M3, true>, allowed_e4m3_mx)
                   : launch(weight_gradient_kernel<SPC_FP8_E4M3, false>, allowed_e4m3);
    }
    if (error != cudaSuccess) return (int) error;
    const int64_t threads_needed = std::max<int64_t>((int64_t) out_width * in_width / 4, out_width);
    const int reduce_threads = 256;
    const unsigned reduce_blocks = (unsigned) ((threads_needed + reduce_threads - 1) / reduce_threads);
    weight_gradient_reduce_kernel<<<reduce_blocks, reduce_threads, 0, stream>>>(
        partial, partial_bias, out_width, in_width, splits, column_count, grad_out_shift, in_shift, grad_weight,
        grad_bias);
    return (int) cudaGetLastError();
}

}  // namespace

extern "C" {

int spc_fp8_linear_forward_relu(spc_stream_t stream, const uint8_t *in, const int32_t *in_shift,
                                const uint8_t *weight, const int32_t *weight_shift, const uint16_t *bias,
                                int32_t in_width, int32_t out_width, int32_t row_count, uint16_t *out,
                                uint8_t *out_mask, uint32_t *amax_out) {
    if (in_shift == nullptr || weight_shift == nullptr) return (int) cudaErrorInvalidValue;
    return tn::launch_linear<tn::FORWARD_RELU>(stream, in, in_shift, nullptr, SPC_FP8_E4M3, weight, weight_shift,
                                               nullptr, bias, nullptr, in_width, out_width, row_count, out, out_mask,
                                               amax_out);
}

int spc_fp8_linear_backward_input_masked(spc_stream_t stream, const uint8_t *grad_out, const int32_t *grad_out_shift,
                                         int32_t grad_out_format, const uint8_t *weight_transposed,
                                         const int32_t *weight_shift, const uint8_t *input_relu_mask, int32_t in_width,
                                         int32_t out_width, int32_t row_count, uint16_t *grad_in, uint32_t *amax_out) {
    if (input_relu_mask == nullptr || grad_out_shift == nullptr || weight_shift == nullptr) return (int) cudaErrorInvalidValue;
    return tn::launch_linear<tn::INPUT_GRADIENT>(stream, grad_out, grad_out_shift, nullptr, grad_out_format,
                                                 weight_transposed, weight_shift, nullptr, nullptr, input_relu_mask,
                                                 out_width, in_width, row_count, grad_in, nullptr, amax_out);
}

int spc_bf16_linear_backward_input_masked(spc_stream_t stream, const uint16_t *grad_out,
                                          const uint16_t *weight_transposed, const uint8_t *input_relu_mask,
                                          int32_t in_width, int32_t out_width, int32_t row_count, uint16_t *grad_in,
                                          uint32_t *amax_out) {
    if (input_relu_mask == nullptr || out_width <= 0 || out_width % 32 != 0) return (int) cudaErrorInvalidValue;
    return tn::launch_linear<tn::INPUT_GRADIENT>(stream, (const uint8_t *) grad_out, nullptr, nullptr,
                                                 tn::BF16_OPERANDS, (const uint8_t *) weight_transposed, nullptr,
                                                 nullptr, nullptr, input_relu_mask, out_width * 2, in_width, row_count,
                                                 grad_in, nullptr, amax_out);
}

int spc_bf16_linear_backward_input_masked_sum(spc_stream_t stream, const uint16_t *grad_out_a,
                                              const uint16_t *weight_transposed_a, int32_t out_width_a,
                                              const uint16_t *grad_out_b, const uint16_t *weight_transposed_b,
                                              int32_t out_width_b, const uint8_t *input_relu_mask, int32_t in_width,
                                              int32_t row_count, uint16_t *first_scratch, uint16_t *grad_in,
                                              int32_t codes_format, uint8_t *codes_out, int32_t *codes_shift,
                                              uint32_t *amax_out) {
    return spc_bf16_linear_backward_input_masked_sum_strided(
        stream, grad_out_a, weight_transposed_a, out_width_a, grad_out_b, weight_transposed_b, out_width_b, 0,
        input_relu_mask, in_width, row_count, first_scratch, grad_in, codes_format, codes_out, codes_shift, amax_out);
}

int spc_bf16_linear_backward_input_masked_sum_strided(spc_stream_t stream, const uint16_t *grad_out_a,
                                                      const uint16_t *weight_transposed_a, int32_t out_width_a,
                                                      const uint16_t *grad_out_b, const uint16_t *weight_transposed_b,
                                                      int32_t out_width_b, int32_t grad_out_row_stride,
                                                      const uint8_t *input_relu_mask, int32_t in_width,
                                                      int32_t row_count, uint16_t *first_scratch, uint16_t *grad_in,
                                                      int32_t codes_format, uint8_t *codes_out, int32_t *codes_shift,
                                                      uint32_t *amax_out) {
    return spc_bf16_linear_backward_input_masked_sum_strided_slack(
        stream, grad_out_a, weight_transposed_a, out_width_a, grad_out_b, weight_transposed_b, out_width_b,
        grad_out_row_stride, input_relu_mask, in_width, row_count, first_scratch, grad_in, codes_format, codes_out,
        codes_shift, amax_out, 0);
}

}  // extern "C"

namespace {

// the NVFP4 copy of the sum's codes (spc_bf16_linear_backward_input_masked_sum_strided_slack_nvfp4), or none
struct SumNvfp4Out {
    uint8_t *codes = nullptr, *scales = nullptr;
    int32_t *shift = nullptr;
    uint32_t seed = 0;
};

int sum_strided_slack(spc_stream_t stream, const uint16_t *grad_out_a, const uint16_t *weight_transposed_a,
                      int32_t out_width_a, const uint16_t *grad_out_b, const uint16_t *weight_transposed_b,
                      int32_t out_width_b, int32_t grad_out_row_stride, const uint8_t *input_relu_mask, int32_t in_width,
                      int32_t row_count, uint16_t *first_scratch, uint16_t *grad_in, int32_t codes_format,
                      uint8_t *codes_out, int32_t *codes_shift, uint32_t *amax_out, int32_t scale_slack,
                      SumNvfp4Out nvfp4) {
    if (input_relu_mask == nullptr || first_scratch == nullptr || out_width_a <= 0 || out_width_a % 32 != 0 ||
        out_width_b <= 0 || out_width_b % 32 != 0 || scale_slack < 0 || scale_slack > SPC_FP8_SCALE_SLACK_MAX) {
        return (int) cudaErrorInvalidValue;
    }
    // a stride: both layers' gradient rows are read in 16-byte pieces, so it is a multiple of 8 values, and no row
    // is shorter than the wider layer
    if (grad_out_row_stride != 0 &&
        (grad_out_row_stride % 8 != 0 || grad_out_row_stride < out_width_a || grad_out_row_stride < out_width_b)) {
        return (int) cudaErrorInvalidValue;
    }
    const tn::SecondProduct second{.a = (const uint8_t *) grad_out_b, .b = (const uint8_t *) weight_transposed_b,
                                   .k_width = out_width_b * 2, .first_out = first_scratch,
                                   .a_row_bytes = grad_out_row_stride * 2};
    if (codes_out == nullptr) {
        if (grad_in == nullptr) return (int) cudaErrorInvalidValue;
        return tn::launch_linear<tn::INPUT_GRADIENT_SUM>(
            stream, (const uint8_t *) grad_out_a, nullptr, nullptr, tn::BF16_OPERANDS,
            (const uint8_t *) weight_transposed_a, nullptr, nullptr, nullptr, input_relu_mask, out_width_a * 2,
            in_width, row_count, grad_in, nullptr, amax_out, {}, second);
    }
    if (codes_shift == nullptr || amax_out == nullptr || (codes_format != SPC_FP8_E4M3 && codes_format != SPC_FP8_E5M2)) {
        return (int) cudaErrorInvalidValue;
    }
    for (int resolve = 0; resolve < 2; ++resolve) {
        const tn::CodesOut codes{.codes = codes_out, .shift = codes_shift, .format = codes_format, .resolve = resolve,
                                 .slack = scale_slack, .nvfp4_codes = nvfp4.codes, .nvfp4_scales = nvfp4.scales,
                                 .nvfp4_shift = nvfp4.shift, .nvfp4_seed = nvfp4.seed};
        const int error = tn::launch_linear<tn::INPUT_GRADIENT_SUM>(
            stream, (const uint8_t *) grad_out_a, nullptr, nullptr, tn::BF16_OPERANDS,
            (const uint8_t *) weight_transposed_a, nullptr, nullptr, nullptr, input_relu_mask, out_width_a * 2,
            in_width, row_count, nullptr, nullptr, amax_out, codes, second);
        if (error != (int) cudaSuccess) return error;
    }
    return (int) cudaSuccess;
}

}  // namespace

extern "C" {

int spc_bf16_linear_backward_input_masked_sum_strided_slack(spc_stream_t stream, const uint16_t *grad_out_a,
                                                            const uint16_t *weight_transposed_a, int32_t out_width_a,
                                                            const uint16_t *grad_out_b,
                                                            const uint16_t *weight_transposed_b, int32_t out_width_b,
                                                            int32_t grad_out_row_stride, const uint8_t *input_relu_mask,
                                                            int32_t in_width, int32_t row_count, uint16_t *first_scratch,
                                                            uint16_t *grad_in, int32_t codes_format, uint8_t *codes_out,
                                                            int32_t *codes_shift, uint32_t *amax_out,
                                                            int32_t scale_slack) {
    return sum_strided_slack(stream, grad_out_a, weight_transposed_a, out_width_a, grad_out_b, weight_transposed_b,
                             out_width_b, grad_out_row_stride, input_relu_mask, in_width, row_count, first_scratch, grad_in,
                             codes_format, codes_out, codes_shift, amax_out, scale_slack, SumNvfp4Out{});
}

int spc_bf16_linear_backward_input_masked_sum_strided_slack_nvfp4(
    spc_stream_t stream, const uint16_t *grad_out_a, const uint16_t *weight_transposed_a, int32_t out_width_a,
    const uint16_t *grad_out_b, const uint16_t *weight_transposed_b, int32_t out_width_b, int32_t grad_out_row_stride,
    const uint8_t *input_relu_mask, int32_t in_width, int32_t row_count, uint16_t *first_scratch, int32_t codes_format,
    uint8_t *codes_out, int32_t *codes_shift, uint32_t *amax_out, int32_t scale_slack, uint8_t *nvfp4_codes,
    uint8_t *nvfp4_scales, int32_t *nvfp4_shift, uint32_t nvfp4_seed) {
    if (codes_out == nullptr || nvfp4_codes == nullptr || nvfp4_scales == nullptr || nvfp4_shift == nullptr) {
        return (int) cudaErrorInvalidValue;
    }
    return sum_strided_slack(stream, grad_out_a, weight_transposed_a, out_width_a, grad_out_b, weight_transposed_b,
                             out_width_b, grad_out_row_stride, input_relu_mask, in_width, row_count, first_scratch, nullptr,
                             codes_format, codes_out, codes_shift, amax_out, scale_slack,
                             SumNvfp4Out{nvfp4_codes, nvfp4_scales, nvfp4_shift, nvfp4_seed});
}

int spc_fp8_linear_forward_relu_codes(spc_stream_t stream, const uint8_t *in, const int32_t *in_shift,
                                      const uint8_t *weight, const int32_t *weight_shift, const uint16_t *bias,
                                      int32_t in_width, int32_t out_width, int32_t row_count, uint8_t *codes_out,
                                      int32_t *codes_shift, uint8_t *out_mask, uint32_t *amax_out) {
    if (in_shift == nullptr || weight_shift == nullptr || codes_out == nullptr || codes_shift == nullptr ||
        amax_out == nullptr) {
        return (int) cudaErrorInvalidValue;
    }
    for (int resolve = 0; resolve < 2; ++resolve) {
        const tn::CodesOut codes{.codes = codes_out, .shift = codes_shift, .format = SPC_FP8_E4M3, .resolve = resolve};
        const int error = tn::launch_linear<tn::FORWARD_RELU>(stream, in, in_shift, nullptr, SPC_FP8_E4M3, weight,
                                                              weight_shift, nullptr, bias, nullptr, in_width, out_width,
                                                              row_count, nullptr, out_mask, amax_out, codes);
        if (error != (int) cudaSuccess) return error;
    }
    return (int) cudaSuccess;
}

int spc_fp8_linear_backward_input_masked_codes(spc_stream_t stream, const uint8_t *grad_out,
                                               const int32_t *grad_out_shift, int32_t grad_out_format,
                                               const uint8_t *weight_transposed, const int32_t *weight_shift,
                                               const uint8_t *input_relu_mask, int32_t in_width, int32_t out_width,
                                               int32_t row_count, int32_t codes_format, uint8_t *codes_out,
                                               int32_t *codes_shift, uint32_t *amax_out) {
    return spc_fp8_linear_backward_input_masked_codes_slack(
        stream, grad_out, grad_out_shift, grad_out_format, weight_transposed, weight_shift, input_relu_mask, in_width,
        out_width, row_count, codes_format, codes_out, codes_shift, amax_out, 0);
}

int spc_fp8_linear_backward_input_masked_codes_slack(spc_stream_t stream, const uint8_t *grad_out,
                                                     const int32_t *grad_out_shift, int32_t grad_out_format,
                                                     const uint8_t *weight_transposed, const int32_t *weight_shift,
                                                     const uint8_t *input_relu_mask, int32_t in_width,
                                                     int32_t out_width, int32_t row_count, int32_t codes_format,
                                                     uint8_t *codes_out, int32_t *codes_shift, uint32_t *amax_out,
                                                     int32_t scale_slack) {
    if (input_relu_mask == nullptr || grad_out_shift == nullptr || weight_shift == nullptr || codes_out == nullptr ||
        codes_shift == nullptr || amax_out == nullptr ||
        (codes_format != SPC_FP8_E4M3 && codes_format != SPC_FP8_E5M2) || scale_slack < 0 ||
        scale_slack > SPC_FP8_SCALE_SLACK_MAX) {
        return (int) cudaErrorInvalidValue;
    }
    for (int resolve = 0; resolve < 2; ++resolve) {
        const tn::CodesOut codes{.codes = codes_out, .shift = codes_shift, .format = codes_format, .resolve = resolve,
                                 .slack = scale_slack};
        const int error = tn::launch_linear<tn::INPUT_GRADIENT>(
            stream, grad_out, grad_out_shift, nullptr, grad_out_format, weight_transposed, weight_shift, nullptr,
            nullptr, input_relu_mask, out_width, in_width, row_count, nullptr, nullptr, amax_out, codes);
        if (error != (int) cudaSuccess) return error;
    }
    return (int) cudaSuccess;
}

// NVFP4 (gpu_api.h, "NVFP4"): spc_fp8_linear_forward_relu and spc_fp8_linear_backward_input_masked for operands of
// packed e2m1 codes, a ue4m3 scale byte per 16 values of a row and a power-of-two tensor scale each.
int spc_nvfp4_linear_forward_relu(spc_stream_t stream, const uint8_t *in, const int32_t *in_shift, const uint8_t *in_scales,
                                  const uint8_t *weight, const int32_t *weight_shift, const uint8_t *weight_scales,
                                  const uint16_t *bias, int32_t in_width, int32_t out_width, int32_t row_count,
                                  uint16_t *out, uint8_t *out_mask, uint32_t *amax_out) {
    if (in_width % 128 != 0) return (int) cudaErrorInvalidValue;
    return tn::launch_linear<tn::FORWARD_RELU>(stream, in, in_shift, in_scales, tn::NVFP4_OPERANDS, weight, weight_shift,
                                               weight_scales, bias, nullptr, in_width / 2, out_width, row_count, out,
                                               out_mask, amax_out);
}

int spc_nvfp4_linear_backward_input_masked(spc_stream_t stream, const uint8_t *grad_out, const int32_t *grad_out_shift,
                                           const uint8_t *grad_out_scales, const uint8_t *weight_transposed,
                                           const int32_t *weight_shift, const uint8_t *weight_transposed_scales,
                                           const uint8_t *input_relu_mask, int32_t in_width, int32_t out_width,
                                           int32_t row_count, uint16_t *grad_in, uint32_t *amax_out) {
    if (input_relu_mask == nullptr || out_width % 128 != 0) return (int) cudaErrorInvalidValue;
    return tn::launch_linear<tn::INPUT_GRADIENT>(stream, grad_out, grad_out_shift, grad_out_scales, tn::NVFP4_OPERANDS,
                                                 weight_transposed, weight_shift, weight_transposed_scales, nullptr,
                                                 input_relu_mask, out_width / 2, in_width, row_count, grad_in, nullptr,
                                                 amax_out);
}

// The two products with their output as NVFP4 codes (tn::CodesOut): two launches each, as the FP8 codes variants.
int spc_nvfp4_linear_forward_relu_codes(spc_stream_t stream, const uint8_t *in, const int32_t *in_shift,
                                        const uint8_t *in_scales, const uint8_t *weight, const int32_t *weight_shift,
                                        const uint8_t *weight_scales, const uint16_t *bias, int32_t in_width,
                                        int32_t out_width, int32_t row_count, uint8_t *fp8_codes, int32_t *fp8_shift,
                                        uint8_t *nvfp4_codes, uint8_t *nvfp4_scales, int32_t *nvfp4_shift,
                                        uint8_t *out_mask, uint32_t *amax_out) {
    if (in_width % 128 != 0 || nvfp4_codes == nullptr || nvfp4_scales == nullptr || nvfp4_shift == nullptr ||
        amax_out == nullptr || (fp8_codes != nullptr && fp8_shift == nullptr)) {
        return (int) cudaErrorInvalidValue;
    }
    for (int resolve = 0; resolve < 2; ++resolve) {
        const tn::CodesOut codes{.codes = fp8_codes, .shift = fp8_shift, .format = SPC_FP8_E4M3, .resolve = resolve,
                                 .nvfp4_codes = nvfp4_codes, .nvfp4_scales = nvfp4_scales, .nvfp4_shift = nvfp4_shift};
        const int error = tn::launch_linear<tn::FORWARD_RELU>(stream, in, in_shift, in_scales, tn::NVFP4_OPERANDS, weight,
                                                              weight_shift, weight_scales, bias, nullptr, in_width / 2,
                                                              out_width, row_count, nullptr, out_mask, amax_out, codes);
        if (error != (int) cudaSuccess) return error;
    }
    return (int) cudaSuccess;
}

int spc_nvfp4_linear_backward_input_masked_codes(spc_stream_t stream, const uint8_t *grad_out, const int32_t *grad_out_shift,
                                                 const uint8_t *grad_out_scales, const uint8_t *weight_transposed,
                                                 const int32_t *weight_shift, const uint8_t *weight_transposed_scales,
                                                 const uint8_t *input_relu_mask, int32_t in_width, int32_t out_width,
                                                 int32_t row_count, int32_t fp8_format, uint8_t *fp8_codes,
                                                 int32_t *fp8_shift, int32_t fp8_scale_slack, uint8_t *nvfp4_codes,
                                                 uint8_t *nvfp4_scales, int32_t *nvfp4_shift, uint32_t nvfp4_seed,
                                                 uint32_t *amax_out) {
    if (input_relu_mask == nullptr || out_width % 128 != 0 || nvfp4_codes == nullptr || nvfp4_scales == nullptr ||
        nvfp4_shift == nullptr || amax_out == nullptr || fp8_scale_slack < 0 || fp8_scale_slack > SPC_FP8_SCALE_SLACK_MAX ||
        (fp8_codes != nullptr && (fp8_shift == nullptr || (fp8_format != SPC_FP8_E4M3 && fp8_format != SPC_FP8_E5M2)))) {
        return (int) cudaErrorInvalidValue;
    }
    for (int resolve = 0; resolve < 2; ++resolve) {
        const tn::CodesOut codes{.codes = fp8_codes, .shift = fp8_shift, .format = fp8_format, .resolve = resolve,
                                 .slack = fp8_scale_slack, .nvfp4_codes = nvfp4_codes, .nvfp4_scales = nvfp4_scales,
                                 .nvfp4_shift = nvfp4_shift, .nvfp4_seed = nvfp4_seed};
        const int error = tn::launch_linear<tn::INPUT_GRADIENT>(
            stream, grad_out, grad_out_shift, grad_out_scales, tn::NVFP4_OPERANDS, weight_transposed, weight_shift,
            weight_transposed_scales, nullptr, input_relu_mask, out_width / 2, in_width, row_count, nullptr, nullptr,
            amax_out, codes);
        if (error != (int) cudaSuccess) return error;
    }
    return (int) cudaSuccess;
}

int spc_mx_linear_forward_relu(spc_stream_t stream, const uint8_t *in, const uint8_t *in_scales, const uint8_t *weight,
                               const uint8_t *weight_scales, const uint16_t *bias, int32_t in_width, int32_t out_width,
                               int32_t row_count, uint16_t *out, uint8_t *out_mask) {
    if (in_scales == nullptr || weight_scales == nullptr) return (int) cudaErrorInvalidValue;
    return tn::launch_linear<tn::FORWARD_RELU>(stream, in, nullptr, in_scales, SPC_FP8_E4M3, weight, nullptr,
                                               weight_scales, bias, nullptr, in_width, out_width, row_count, out, out_mask,
                                               nullptr);
}

int spc_mx_linear_backward_input_masked(spc_stream_t stream, const uint8_t *grad_out, const uint8_t *grad_out_scales,
                                        int32_t grad_out_format, const uint8_t *weight_transposed,
                                        const uint8_t *weight_transposed_scales, const uint8_t *input_relu_mask,
                                        int32_t in_width, int32_t out_width, int32_t row_count, uint16_t *grad_in) {
    if (input_relu_mask == nullptr || grad_out_scales == nullptr || weight_transposed_scales == nullptr) {
        return (int) cudaErrorInvalidValue;
    }
    return tn::launch_linear<tn::INPUT_GRADIENT>(stream, grad_out, nullptr, grad_out_scales, grad_out_format,
                                                 weight_transposed, nullptr, weight_transposed_scales, nullptr,
                                                 input_relu_mask, out_width, in_width, row_count, grad_in, nullptr,
                                                 nullptr);
}

// One wave of blocks: parts x tiles <= block slots. Whole waves (more parts, each shorter) make the kernel alone up to
// 5 % faster for the 1024-wide layers on an RTX PRO 6000, but the update slower, as training runs it beside the
// input gradient, whose blocks take the slots this one leaves (PLAN.md, entry of 2026-11-24 18:20).
int32_t spc_fp8_weight_gradient_splits(int32_t sm_count, int32_t out_width, int32_t in_width, int32_t rows) {
    const int tiles = std::max(1, ((out_width + BM - 1) / BM) * ((in_width + BN - 1) / BN));
    const int by_occupancy = std::max(1, BLOCKS_PER_SM * sm_count / tiles);
    const int by_rows = std::max(1, (rows + MIN_ROWS_PER_SPLIT - 1) / MIN_ROWS_PER_SPLIT);
    return std::min(by_occupancy, by_rows);
}

int64_t spc_fp8_weight_gradient_workspace_floats(int32_t out_width, int32_t in_width, int32_t splits) {
    return (int64_t) splits * out_width * in_width + (int64_t) splits * ((in_width + BN - 1) / BN) * out_width;
}

int spc_fp8_weight_gradient(spc_stream_t stream, const uint8_t *grad_out, const int32_t *grad_out_shift,
                            int32_t grad_out_format, const uint8_t *in, const int32_t *in_shift, int32_t in_width,
                            int32_t out_width, int32_t rows, int32_t splits, float *workspace, uint16_t *grad_weight,
                            uint16_t *grad_bias) {
    if (grad_out_shift == nullptr || in_shift == nullptr) return (int) cudaErrorInvalidValue;
    return launch_weight_gradient(stream, grad_out, grad_out_shift, nullptr, grad_out_format, in, in_shift, nullptr,
                                  in_width, out_width, rows, splits, workspace, grad_weight, grad_bias);
}

int spc_mx_weight_gradient(spc_stream_t stream, const uint8_t *grad_out, const uint8_t *grad_out_scales,
                           int32_t grad_out_format, const uint8_t *in, const uint8_t *in_scales, int32_t in_width,
                           int32_t out_width, int32_t rows, int32_t splits, float *workspace, uint16_t *grad_weight,
                           uint16_t *grad_bias) {
    if (grad_out_scales == nullptr || in_scales == nullptr) return (int) cudaErrorInvalidValue;
    return launch_weight_gradient(stream, grad_out, nullptr, grad_out_scales, grad_out_format, in, nullptr, in_scales,
                                  in_width, out_width, rows, splits, workspace, grad_weight, grad_bias);
}

}  // extern "C"
