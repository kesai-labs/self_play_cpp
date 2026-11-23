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
// tiles (r0, r1) and b1 of both (r2, r3).
//
// Work split: blocks of 128 x 128 outputs (8 warps of 64 x 32), the rows in stages of 64 through a three-slot
// cp.async pipeline (48 KiB of shared memory, two blocks per SM). A layer has only 64 to 72 such tiles, so the rows
// are also split into `splits` parts; each part writes its float32 sums to the workspace, and a second kernel adds
// the parts in order, applies the two scales and rounds to bf16. The bias gradient (sum over the rows of grad_out)
// comes from the same tiles: block column c of a part sums the grad_out rows of the stages s with s % columns == c,
// so the work is spread over all blocks; the reduction adds those sums in order too. Every addition has a fixed
// order: the result is reproducible.
#include "gpu/kernels/fp8_common.cuh"

#include <algorithm>

namespace {

constexpr int BM = 128;  // outputs per block along out (m)
constexpr int BN = 128;  // along in (n)
constexpr int BK = 64;   // rows per pipeline stage
constexpr int STAGES = 3;
constexpr int THREADS = 256;  // 8 warps: 2 along m (64 outputs each) x 4 along n (32 each)
constexpr int TILE_BYTES = BK * 128;
constexpr int STAGE_BYTES = 2 * TILE_BYTES;  // grad_out tile and in tile
constexpr int SMEM_BYTES = STAGES * STAGE_BYTES;
static_assert(SMEM_BYTES <= 48 * 1024, "within the default dynamic shared memory limit");
constexpr int MIN_ROWS_PER_SPLIT = 8 * BK;  // a part of fewer rows spends more on its sums than it saves
constexpr int BLOCKS_PER_SM = 2;

// Byte offset of (row, column) in a tile of 128-byte rows. The eight 16-byte chunks of a row are permuted by the
// row's low three bits, so the 16 rows that one transposing load reads at the same column lie in different banks.
__device__ __forceinline__ uint32_t tile_offset(int row, int column) {
    return (uint32_t) (row * 128 + ((((column >> 4) ^ row) & 7) << 4) + (column & 15));
}

// 16 bytes from global to shared memory, or 16 zero bytes when !valid (src is then not read)
__device__ __forceinline__ void cp_async16_or_zero(uint32_t smem_addr, const void *src, bool valid) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(smem_addr), "l"(src), "r"(valid ? 16 : 0));
}

__device__ __forceinline__ void ldmatrix_b8_x2_trans(uint32_t r[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m16n16.x2.trans.shared.b8 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}

// One block: outputs [m0, m0 + 128) x [n0, n0 + 128) over the rows of part blockIdx.z. partial: f32
// [splits][out_width][in_width]; partial_bias: f32 [splits][column_count][out_width].
template <int GRAD_FORMAT>
__global__ void __launch_bounds__(THREADS, BLOCKS_PER_SM)
weight_gradient_kernel(const uint8_t *__restrict__ grad_out, const uint8_t *__restrict__ in, int out_width,
                       int in_width, int rows, int rows_per_split, float *__restrict__ partial,
                       float *__restrict__ partial_bias) {
    extern __shared__ __align__(128) uint8_t smem[];
    const int column = blockIdx.x, column_count = gridDim.x, split = blockIdx.z;
    const int n0 = column * BN, m0 = blockIdx.y * BM;
    const int row_begin = min(rows, split * rows_per_split);
    const int row_end = min(rows, row_begin + rows_per_split);
    const int stage_count = (row_end - row_begin + BK - 1) / BK;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int warp_m = warp >> 2, warp_n = warp & 3;

    auto load_stage = [&](int stage, int slot) {
        uint8_t *grad_tile = smem + slot * STAGE_BYTES, *in_tile = grad_tile + TILE_BYTES;
        const int first_row = row_begin + stage * BK;
        #pragma unroll
        for (int q = tid; q < BK * 8; q += THREADS) {
            const int row = q >> 3, chunk = q & 7;
            const int global_row = first_row + row;
            // zeros past the last row and past the widths (multiples of 64: a 16-byte chunk is inside or outside)
            const bool grad_valid = global_row < row_end && m0 + chunk * 16 < out_width;
            const bool in_valid = global_row < row_end && n0 + chunk * 16 < in_width;
            const uint8_t *grad_src = grad_valid ? grad_out + (int64_t) global_row * out_width + m0 + chunk * 16 : grad_out;
            const uint8_t *in_src = in_valid ? in + (int64_t) global_row * in_width + n0 + chunk * 16 : in;
            cp_async16_or_zero(smem_u32(grad_tile + tile_offset(row, chunk * 16)), grad_src, grad_valid);
            cp_async16_or_zero(smem_u32(in_tile + tile_offset(row, chunk * 16)), in_src, in_valid);
        }
    };

    float acc[4][4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            #pragma unroll
            for (int r = 0; r < 4; ++r) acc[i][j][r] = 0.0f;
    // bias: thread t sums column m0 + (t % 128) over rows (t / 128) * 32 .. + 31 of the stages this block column owns
    float bias_sum = 0.0f;
    const int bias_column = tid & (BM - 1), bias_first_row = (tid >> 7) * (BK / 2);

    #pragma unroll
    for (int stage = 0; stage < STAGES - 1; ++stage) {
        if (stage < stage_count) load_stage(stage, stage);
        cp_async_commit();
    }
    for (int stage = 0; stage < stage_count; ++stage) {
        cp_async_wait<STAGES - 2>();
        __syncthreads();  // this stage is in shared memory, and every warp is done with the slot refilled next
        const int next = stage + STAGES - 1;
        if (next < stage_count) load_stage(next, next % STAGES);
        cp_async_commit();

        const uint8_t *grad_tile = smem + (stage % STAGES) * STAGE_BYTES, *in_tile = grad_tile + TILE_BYTES;
        if (stage % column_count == column) {
            #pragma unroll 8
            for (int row = 0; row < BK / 2; ++row) {
                bias_sum += fp8_code_to_f32<GRAD_FORMAT>(grad_tile[tile_offset(bias_first_row + row, bias_column)]);
            }
        }
        #pragma unroll
        for (int k = 0; k < BK; k += 32) {
            uint32_t a[4][4], b[4][2];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                ldmatrix_b8_x2_trans(a[i], smem_u32(grad_tile + tile_offset(k + lane, warp_m * 64 + i * 16)));
            }
            #pragma unroll
            for (int pair = 0; pair < 2; ++pair) {
                uint32_t r[4];
                ldmatrix_b8_x2_trans(r, smem_u32(in_tile + tile_offset(k + lane, warp_n * 32 + pair * 16)));
                b[2 * pair][0] = r[0];
                b[2 * pair + 1][0] = r[1];
                b[2 * pair][1] = r[2];
                b[2 * pair + 1][1] = r[3];
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j) mma_fp8_16832<GRAD_FORMAT>(acc[i][j], a[i], b[j][0], b[j][1]);
        }
    }
    cp_async_wait<0>();

    float *out = partial + (int64_t) split * out_width * in_width;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int m = m0 + warp_m * 64 + i * 16 + (lane >> 2);  // m and m + 8 are both inside or both outside
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int n = n0 + warp_n * 32 + j * 8 + (lane & 3) * 2;
            if (m >= out_width || n >= in_width) continue;
            *(float2 *) (out + (int64_t) m * in_width + n) = make_float2(acc[i][j][0], acc[i][j][1]);
            *(float2 *) (out + (int64_t) (m + 8) * in_width + n) = make_float2(acc[i][j][2], acc[i][j][3]);
        }
    }
    // the bias sums of the block: the two row halves added in order
    __syncthreads();
    float *halves = (float *) smem;
    halves[tid] = bias_sum;
    __syncthreads();
    if (tid < BM && m0 + tid < out_width) {
        partial_bias[((int64_t) split * column_count + column) * out_width + m0 + tid] = halves[tid] + halves[tid + BM];
    }
}

// grad_weight = bf16(2^(grad_shift + in_shift) * sum over the parts, in order); grad_bias likewise with 2^grad_shift
// over the parts and block columns. One thread per four outputs.
__global__ void weight_gradient_reduce_kernel(const float *__restrict__ partial, const float *__restrict__ partial_bias,
                                              int out_width, int in_width, int splits, int column_count,
                                              const int32_t *__restrict__ grad_shift,
                                              const int32_t *__restrict__ in_shift, uint16_t *__restrict__ grad_weight,
                                              uint16_t *__restrict__ grad_bias) {
    const int64_t count = (int64_t) out_width * in_width;
    const int64_t first = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) * 4;
    const float weight_scale = ldexpf(1.0f, *grad_shift + *in_shift);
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
        grad_bias[bias_index] = (uint16_t) f32_to_bf16_bits(sum * ldexpf(1.0f, *grad_shift));
    }
}

// ---------------------------------------------------------------------------------------------------------------
// The forward product and the input gradient: out[r][n] = sum_k a[r][k] * b[n][k], both operands stored along the
// summed dimension k ("TN"), so the plain 16-bit ldmatrix (pairs of codes) gives the 8-bit fragments. The forward
// product reads the weight's codes ([out][in]), the input gradient the codes of its transposed copy ([in][out]).
// Blocks of 128 x 128 outputs (8 warps of 64 x 32), stages of 64 k through a 3-slot cp.async pipeline (32 KiB of
// tiles, two blocks per SM), tiles of 64-byte rows whose 16-byte chunks are permuted by bits 1-2 of the row.
namespace tn {

constexpr int BM = 128;  // rows per block
constexpr int BN = 128;  // outputs per block
constexpr int BK = 64;   // k per stage (bytes per tile row)
constexpr int STAGES = 3;
constexpr int THREADS = 256;
constexpr int TILE_BYTES = BM * BK;  // = BN * BK
constexpr int STAGE_BYTES = 2 * TILE_BYTES;
constexpr int SMEM_BYTES = STAGES * STAGE_BYTES;
static_assert(SMEM_BYTES <= 48 * 1024, "within the default dynamic shared memory limit");

enum Epilogue { FORWARD_RELU, INPUT_GRADIENT };

// Byte offset of (row, column) in a tile of 64-byte rows: the four 16-byte chunks of a row are permuted by bits 1-2
// of the row, so the 8 rows one 8 x 16-byte ldmatrix matrix reads lie in 8 different groups of banks.
__device__ __forceinline__ uint32_t tile_offset(int row, int column) {
    return (uint32_t) (row * BK + ((((column >> 4) ^ (row >> 1)) & 3) << 4) + (column & 15));
}

// FORWARD_RELU: out = bf16(relu(sum * 2^(a_shift + b_shift) + bias[n])), out_mask its ReLU mask (bit n % 8 of byte
// n / 8 of row r: the stored value is above zero), *amax_out = max(*amax_out, largest |stored value| as bf16 bits).
// INPUT_GRADIENT: out = bf16(sum * 2^(a_shift + b_shift)) where bit n of row r of in_mask is set, else 0; amax as
// above. out_mask and amax_out may be NULL. Rows past row_count are neither read nor written.
template <int A_FORMAT, int EPILOGUE>
__global__ void __launch_bounds__(THREADS, 2)
linear_kernel(const uint8_t *__restrict__ a, const int32_t *__restrict__ a_shift, const uint8_t *__restrict__ b,
              const int32_t *__restrict__ b_shift, const uint16_t *__restrict__ bias,
              const uint8_t *__restrict__ in_mask, int k_width, int n_width, int row_count,
              uint16_t *__restrict__ out, uint8_t *__restrict__ out_mask, uint32_t *__restrict__ amax_out) {
    extern __shared__ __align__(128) uint8_t smem[];
    const int n0 = blockIdx.x * BN, m0 = blockIdx.y * BM;
    const int stage_count = k_width / BK;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int warp_m = warp >> 2, warp_n = warp & 3;

    auto load_stage = [&](int stage, int slot) {
        uint8_t *a_tile = smem + slot * STAGE_BYTES, *b_tile = a_tile + TILE_BYTES;
        const int k0 = stage * BK;
        #pragma unroll
        for (int q = tid; q < BM * (BK / 16); q += THREADS) {
            const int row = q >> 2, chunk = q & 3;
            const bool a_valid = m0 + row < row_count, b_valid = n0 + row < n_width;  // zeros past the ends
            const uint8_t *a_src = a_valid ? a + (int64_t) (m0 + row) * k_width + k0 + chunk * 16 : a;
            const uint8_t *b_src = b_valid ? b + (int64_t) (n0 + row) * k_width + k0 + chunk * 16 : b;
            cp_async16_or_zero(smem_u32(a_tile + tile_offset(row, chunk * 16)), a_src, a_valid);
            cp_async16_or_zero(smem_u32(b_tile + tile_offset(row, chunk * 16)), b_src, b_valid);
        }
    };

    float acc[4][4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            #pragma unroll
            for (int r = 0; r < 4; ++r) acc[i][j][r] = 0.0f;

    #pragma unroll
    for (int stage = 0; stage < STAGES - 1; ++stage) {
        if (stage < stage_count) load_stage(stage, stage);
        cp_async_commit();
    }
    for (int stage = 0; stage < stage_count; ++stage) {
        cp_async_wait<STAGES - 2>();
        __syncthreads();
        const int next = stage + STAGES - 1;
        if (next < stage_count) load_stage(next, next % STAGES);
        cp_async_commit();
        const uint8_t *a_tile = smem + (stage % STAGES) * STAGE_BYTES, *b_tile = a_tile + TILE_BYTES;
        #pragma unroll
        for (int k = 0; k < BK; k += 32) {
            uint32_t afrag[4][4], bfrag[4][2];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int row = warp_m * 64 + i * 16 + (lane & 15);
                ldmatrix_x4(afrag[i], smem_u32(a_tile + tile_offset(row, k + (lane >> 4) * 16)));
            }
            #pragma unroll
            for (int pair = 0; pair < 2; ++pair) {
                uint32_t r[4];
                const int matrix = lane >> 3;
                const int row = warp_n * 32 + pair * 16 + (matrix >> 1) * 8 + (lane & 7);
                ldmatrix_x4(r, smem_u32(b_tile + tile_offset(row, k + (matrix & 1) * 16)));
                bfrag[2 * pair][0] = r[0];
                bfrag[2 * pair][1] = r[1];
                bfrag[2 * pair + 1][0] = r[2];
                bfrag[2 * pair + 1][1] = r[3];
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j) mma_fp8_16832<A_FORMAT>(acc[i][j], afrag[i], bfrag[j][0], bfrag[j][1]);
        }
    }
    cp_async_wait<0>();

    const float scale = ldexpf(1.0f, *a_shift + *b_shift);
    // a mask row is n_width bits rounded up to 128 (spc_relu_mask_row_bits)
    const int64_t mask_row_bytes = (int64_t) (n_width + 127) / 128 * 16;
    uint32_t largest = 0u;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int n = n0 + warp_n * 32 + j * 8 + (lane & 3) * 2;
            float2 bias_pair = make_float2(0.0f, 0.0f);
            if constexpr (EPILOGUE == FORWARD_RELU) {
                if (n < n_width) {
                    const uint32_t bits = *(const uint32_t *) (bias + n);
                    bias_pair = make_float2(bf16_bits_to_f32(bits & 0xFFFFu), bf16_bits_to_f32(bits >> 16));
                }
            }
            // n_width is a multiple of 64: columns n and n + 1 are both inside or both past the end
            const bool column_inside = n < n_width;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int m = m0 + warp_m * 64 + i * 16 + (lane >> 2) + h * 8;
                float lo = acc[i][j][h * 2] * scale, hi = acc[i][j][h * 2 + 1] * scale;
                if constexpr (EPILOGUE == FORWARD_RELU) {
                    lo = fmaxf(lo + bias_pair.x, 0.0f);
                    hi = fmaxf(hi + bias_pair.y, 0.0f);
                } else {
                    // the mask bits of columns n and n + 1 (n is even: both in one byte); nothing past the ends
                    const uint32_t mask_byte =
                        m < row_count && column_inside ? in_mask[(int64_t) m * mask_row_bytes + n / 8] : 0u;
                    lo = (mask_byte >> (n % 8)) & 1u ? lo : 0.0f;
                    hi = (mask_byte >> (n % 8 + 1)) & 1u ? hi : 0.0f;
                }
                const uint32_t packed = pack_bf16x2(lo, hi);
                // the ReLU mask byte of columns [j * 8, j * 8 + 8) of the warp's 32 in row m: this lane has two bits,
                // the three lanes with the same row the others (the rule of spc_relu_mask_bf16: above zero)
                uint32_t mask_bits = 0u;
                if (EPILOGUE == FORWARD_RELU && out_mask != nullptr) {
                    mask_bits = ((bf16_bits_to_f32(packed & 0xFFFFu) <= 0.0f ? 0u : 1u) |
                                 (bf16_bits_to_f32(packed >> 16) <= 0.0f ? 0u : 2u))
                                << ((lane & 3) * 2);
                    mask_bits |= __shfl_xor_sync(0xffffffffu, mask_bits, 1);
                    mask_bits |= __shfl_xor_sync(0xffffffffu, mask_bits, 2);
                }
                if (m >= row_count || !column_inside) continue;
                *(uint32_t *) (out + (int64_t) m * n_width + n) = packed;
                largest = max(largest, max(packed & 0x7FFFu, (packed >> 16) & 0x7FFFu));
                if (EPILOGUE == FORWARD_RELU && out_mask != nullptr && (lane & 3) == 0) {
                    out_mask[(int64_t) m * mask_row_bytes + n / 8] = (uint8_t) mask_bits;
                }
            }
        }
    }
    if (amax_out != nullptr) {
        largest = __reduce_max_sync(0xffffffffu, largest);
        if (lane == 0 && largest != 0u) atomicMax(amax_out, largest);
    }
}

template <int EPILOGUE>
int launch_linear(cudaStream_t stream, const uint8_t *a, const int32_t *a_shift, int32_t a_format, const uint8_t *b,
                  const int32_t *b_shift, const uint16_t *bias, const uint8_t *in_mask, int32_t k_width,
                  int32_t n_width, int32_t row_count, uint16_t *out, uint8_t *out_mask, uint32_t *amax_out) {
    if (a_format != SPC_FP8_E4M3 && a_format != SPC_FP8_E5M2) return (int) cudaErrorInvalidValue;
    if (k_width <= 0 || n_width <= 0 || k_width % BK != 0 || n_width % 64 != 0 || row_count < 0) {
        return (int) cudaErrorInvalidValue;
    }
    if (row_count == 0) return (int) cudaSuccess;
    const dim3 grid((n_width + BN - 1) / BN, (row_count + BM - 1) / BM);
    if (a_format == SPC_FP8_E5M2) {
        linear_kernel<SPC_FP8_E5M2, EPILOGUE><<<grid, THREADS, SMEM_BYTES, stream>>>(
            a, a_shift, b, b_shift, bias, in_mask, k_width, n_width, row_count, out, out_mask, amax_out);
    } else {
        linear_kernel<SPC_FP8_E4M3, EPILOGUE><<<grid, THREADS, SMEM_BYTES, stream>>>(
            a, a_shift, b, b_shift, bias, in_mask, k_width, n_width, row_count, out, out_mask, amax_out);
    }
    return (int) cudaGetLastError();
}

}  // namespace tn

}  // namespace

extern "C" {

int spc_fp8_linear_forward_relu(spc_stream_t stream, const uint8_t *in, const int32_t *in_shift,
                                const uint8_t *weight, const int32_t *weight_shift, const uint16_t *bias,
                                int32_t in_width, int32_t out_width, int32_t row_count, uint16_t *out,
                                uint8_t *out_mask, uint32_t *amax_out) {
    return tn::launch_linear<tn::FORWARD_RELU>(stream, in, in_shift, SPC_FP8_E4M3, weight, weight_shift, bias, nullptr,
                                               in_width, out_width, row_count, out, out_mask, amax_out);
}

int spc_fp8_linear_backward_input_masked(spc_stream_t stream, const uint8_t *grad_out, const int32_t *grad_out_shift,
                                         int32_t grad_out_format, const uint8_t *weight_transposed,
                                         const int32_t *weight_shift, const uint8_t *input_relu_mask, int32_t in_width,
                                         int32_t out_width, int32_t row_count, uint16_t *grad_in, uint32_t *amax_out) {
    if (input_relu_mask == nullptr) return (int) cudaErrorInvalidValue;
    return tn::launch_linear<tn::INPUT_GRADIENT>(stream, grad_out, grad_out_shift, grad_out_format, weight_transposed,
                                                 weight_shift, nullptr, input_relu_mask, out_width, in_width, row_count,
                                                 grad_in, nullptr, amax_out);
}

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
    if (grad_out_format != SPC_FP8_E4M3 && grad_out_format != SPC_FP8_E5M2) return (int) cudaErrorInvalidValue;
    if (in_width <= 0 || out_width <= 0 || in_width % 64 != 0 || out_width % 64 != 0 || rows < 0 || splits < 1) {
        return (int) cudaErrorInvalidValue;
    }
    const int column_count = (in_width + BN - 1) / BN;
    const int rows_per_split = ((rows + splits - 1) / splits + BK - 1) / BK * BK;
    float *partial = workspace, *partial_bias = workspace + (int64_t) splits * out_width * in_width;
    const dim3 grid(column_count, (out_width + BM - 1) / BM, splits);
    if (grad_out_format == SPC_FP8_E5M2) {
        weight_gradient_kernel<SPC_FP8_E5M2><<<grid, THREADS, SMEM_BYTES, stream>>>(
            grad_out, in, out_width, in_width, rows, rows_per_split, partial, partial_bias);
    } else {
        weight_gradient_kernel<SPC_FP8_E4M3><<<grid, THREADS, SMEM_BYTES, stream>>>(
            grad_out, in, out_width, in_width, rows, rows_per_split, partial, partial_bias);
    }
    cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) return (int) error;
    const int64_t threads_needed = std::max<int64_t>((int64_t) out_width * in_width / 4, out_width);
    const int reduce_threads = 256;
    const unsigned reduce_blocks = (unsigned) ((threads_needed + reduce_threads - 1) / reduce_threads);
    weight_gradient_reduce_kernel<<<reduce_blocks, reduce_threads, 0, stream>>>(
        partial, partial_bias, out_width, in_width, splits, column_count, grad_out_shift, in_shift, grad_weight,
        grad_bias);
    return (int) cudaGetLastError();
}

}  // extern "C"
