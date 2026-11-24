// Per-block scaling (MXFP8; gpu_api.h, "Per-block scaling"): quantizing a bf16 matrix to FP8 codes in blocks of 32
// values with a power-of-two scale per block, by rows and by columns in one read.
//
// One warp quantizes a tile of 32 rows x 64 columns: lane l holds columns 2 l and 2 l + 1 of all 32 rows (one 32-bit
// load per row, 128 bytes per warp and row). A column's block of 32 rows is then in one lane (its largest magnitude
// is a loop), a row's block of 32 columns in 16 lanes (four shuffles). The codes go out as one 16-bit store per lane
// and row (64 bytes per warp and row); the scales as single bytes.
#include "gpu/kernels/fp8_common.cuh"

namespace {

constexpr int TILE_ROWS = 32, TILE_COLUMNS = 64, WARPS = 4;

// Two values of one block -> two codes in the low 16 bits, with the block's scale (NaN codes for a block that is not
// finite, whose scale byte is 127).
template <int FORMAT>
__device__ __forceinline__ uint32_t mx_codes(uint32_t bf16_pair, const Fp8TensorScale &scale) {
    if (scale.not_finite) return 0x7F7Fu;
    const float lo = bf16_bits_to_f32(bf16_pair & 0xFFFFu) * scale.scale.into_format;
    const float hi = bf16_bits_to_f32(bf16_pair >> 16) * scale.scale.into_format;
    return FORMAT == SPC_FP8_E4M3 ? f32x2_to_e4m3x2(lo, hi) : f32x2_to_e5m2x2(lo, hi);
}

template <int FORMAT>
__global__ void __launch_bounds__(32 * WARPS)
quantize_kernel(const uint16_t *__restrict__ values, int rows, int columns, int64_t row_stride,
                uint8_t *__restrict__ row_codes, uint8_t *__restrict__ row_scales, uint8_t *__restrict__ column_codes,
                uint8_t *__restrict__ column_scales) {
    const int lane = threadIdx.x, tile_column = blockIdx.x * WARPS + threadIdx.y;
    if (tile_column * TILE_COLUMNS >= columns) return;  // the whole warp: no shuffle below is left half done
    const int row0 = blockIdx.y * TILE_ROWS, column = tile_column * TILE_COLUMNS + 2 * lane;
    uint32_t pairs[TILE_ROWS];  // bf16 of (row0 + i, column) and (row0 + i, column + 1)
    #pragma unroll
    for (int i = 0; i < TILE_ROWS; ++i) {
        pairs[i] = row0 + i < rows ? *(const uint32_t *) (values + (int64_t) (row0 + i) * row_stride + column) : 0u;
    }
    if (row_codes != nullptr) {
        const int scale_stride = mx_scale_stride(columns);
        #pragma unroll
        for (int i = 0; i < TILE_ROWS; ++i) {
            // the largest magnitude of the row's block of 32 columns: 16 lanes (bf16 bits order magnitudes, a NaN
            // above an infinity above every number)
            uint32_t largest = max(pairs[i] & 0x7FFFu, (pairs[i] >> 16) & 0x7FFFu);
            #pragma unroll
            for (int offset = 1; offset < 16; offset <<= 1) largest = max(largest, __shfl_xor_sync(0xffffffffu, largest, offset));
            const Fp8TensorScale scale = fp8_tensor_scale(largest, FORMAT);
            const int row = row0 + i;
            if (row >= rows) continue;
            *(uint16_t *) (row_codes + (int64_t) row * columns + column) = (uint16_t) mx_codes<FORMAT>(pairs[i], scale);
            // the scale of row i is written by lane i % 16 of its half
            if ((lane & 15) == (i & 15)) {
                row_scales[(int64_t) row * scale_stride + tile_column * 2 + (lane >> 4)] = (uint8_t) mx_scale_byte(scale);
            }
        }
    }
    if (column_codes != nullptr) {
        uint32_t largest_lo = 0u, largest_hi = 0u;
        #pragma unroll
        for (int i = 0; i < TILE_ROWS; ++i) {
            largest_lo = max(largest_lo, pairs[i] & 0x7FFFu);
            largest_hi = max(largest_hi, (pairs[i] >> 16) & 0x7FFFu);
        }
        const Fp8TensorScale scale_lo = fp8_tensor_scale(largest_lo, FORMAT), scale_hi = fp8_tensor_scale(largest_hi, FORMAT);
        #pragma unroll
        for (int i = 0; i < TILE_ROWS; ++i) {
            if (row0 + i >= rows) break;
            const uint32_t lo = mx_codes<FORMAT>(pairs[i] & 0xFFFFu, scale_lo) & 0xFFu;
            const uint32_t hi = mx_codes<FORMAT>(pairs[i] >> 16, scale_hi) & 0xFFu;
            *(uint16_t *) (column_codes + (int64_t) (row0 + i) * columns + column) = (uint16_t) (lo | (hi << 8));
        }
        const int scale_stride = mx_scale_stride(rows);
        column_scales[(int64_t) column * scale_stride + blockIdx.y] = (uint8_t) mx_scale_byte(scale_lo);
        column_scales[(int64_t) (column + 1) * scale_stride + blockIdx.y] = (uint8_t) mx_scale_byte(scale_hi);
    }
}

// Rounds a bf16 matrix in place by rows: every block of 32 columns of a row to its block's scale (the values the
// codes of quantize_kernel stand for, as bf16). One warp per tile of 32 rows x 64 columns, as above.
template <int FORMAT>
__global__ void __launch_bounds__(32 * WARPS)
round_rows_kernel(uint16_t *__restrict__ values, int rows, int columns, int64_t row_stride) {
    const int lane = threadIdx.x, tile_column = blockIdx.x * WARPS + threadIdx.y;
    if (tile_column * TILE_COLUMNS >= columns) return;
    const int row0 = blockIdx.y * TILE_ROWS, column = tile_column * TILE_COLUMNS + 2 * lane;
    #pragma unroll 4
    for (int i = 0; i < TILE_ROWS; ++i) {
        const int row = row0 + i;
        uint32_t *pair = (uint32_t *) (values + (int64_t) (row < rows ? row : 0) * row_stride + column);
        const uint32_t bits = row < rows ? *pair : 0u;
        uint32_t largest = max(bits & 0x7FFFu, (bits >> 16) & 0x7FFFu);
        #pragma unroll
        for (int offset = 1; offset < 16; offset <<= 1) largest = max(largest, __shfl_xor_sync(0xffffffffu, largest, offset));
        const Fp8TensorScale scale = fp8_tensor_scale(largest, FORMAT);
        if (row >= rows || scale.not_finite || largest == 0u) continue;  // such blocks stay as they are
        float lo, hi;
        fp8x2_codes_and_values<FORMAT>(bf16_bits_to_f32(bits & 0xFFFFu), bf16_bits_to_f32(bits >> 16), scale.scale, lo, hi);
        *pair = pack_bf16x2(lo, hi);
    }
}

// out[(i / 32) * width + o][i % 32] = codes[o][i]: a row-major [width][width] matrix of codes in the encoder kernels'
// chunk-major layout (SpcSlotEncoderWeights::w2_fp8_chunked). One thread per byte.
__global__ void chunk_codes_kernel(const uint8_t *__restrict__ codes, int width, uint8_t *__restrict__ out) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= width * width) return;
    const int o = index / width, i = index % width;
    out[((int64_t) (i / 32) * width + o) * 32 + i % 32] = codes[index];
}

}  // namespace

extern "C" {

int32_t spc_mx_scale_stride(int32_t count) { return mx_scale_stride(count); }

int spc_mx_quantize_bf16(spc_stream_t stream, const uint16_t *values, int32_t rows, int32_t columns, int64_t row_stride,
                         int32_t format, uint8_t *row_codes, uint8_t *row_scales, uint8_t *column_codes,
                         uint8_t *column_scales) {
    if (format != SPC_FP8_E4M3 && format != SPC_FP8_E5M2) return (int) cudaErrorInvalidValue;
    if (columns <= 0 || columns % TILE_COLUMNS != 0 || row_stride < columns || row_stride % 8 != 0 ||
        ((uintptr_t) values & 15u) != 0 || (row_codes == nullptr) != (row_scales == nullptr) ||
        (column_codes == nullptr) != (column_scales == nullptr)) {
        return (int) cudaErrorInvalidValue;
    }
    if (rows <= 0 || (row_codes == nullptr && column_codes == nullptr)) return (int) cudaSuccess;
    const dim3 grid((unsigned) ((columns / TILE_COLUMNS + WARPS - 1) / WARPS), (unsigned) ((rows + TILE_ROWS - 1) / TILE_ROWS));
    const dim3 block(32, WARPS);
    if (format == SPC_FP8_E4M3) {
        quantize_kernel<SPC_FP8_E4M3><<<grid, block, 0, stream>>>(values, rows, columns, row_stride, row_codes,
                                                                    row_scales, column_codes, column_scales);
    } else {
        quantize_kernel<SPC_FP8_E5M2><<<grid, block, 0, stream>>>(values, rows, columns, row_stride, row_codes,
                                                                    row_scales, column_codes, column_scales);
    }
    return (int) cudaGetLastError();
}

int spc_mx_round_bf16_rows(spc_stream_t stream, uint16_t *values, int32_t rows, int32_t columns, int64_t row_stride,
                           int32_t format) {
    if (format != SPC_FP8_E4M3 && format != SPC_FP8_E5M2) return (int) cudaErrorInvalidValue;
    if (columns <= 0 || columns % TILE_COLUMNS != 0 || row_stride < columns || row_stride % 8 != 0 ||
        ((uintptr_t) values & 15u) != 0) {
        return (int) cudaErrorInvalidValue;
    }
    if (rows <= 0) return (int) cudaSuccess;
    const dim3 grid((unsigned) ((columns / TILE_COLUMNS + WARPS - 1) / WARPS), (unsigned) ((rows + TILE_ROWS - 1) / TILE_ROWS));
    const dim3 block(32, WARPS);
    if (format == SPC_FP8_E4M3) {
        round_rows_kernel<SPC_FP8_E4M3><<<grid, block, 0, stream>>>(values, rows, columns, row_stride);
    } else {
        round_rows_kernel<SPC_FP8_E5M2><<<grid, block, 0, stream>>>(values, rows, columns, row_stride);
    }
    return (int) cudaGetLastError();
}

int spc_fp8_chunk_codes(spc_stream_t stream, const uint8_t *codes, int32_t width, uint8_t *chunked) {
    if (width <= 0 || width % 32 != 0 || width > 4096) return (int) cudaErrorInvalidValue;
    const int count = width * width;
    chunk_codes_kernel<<<(unsigned) ((count + 255) / 256), 256, 0, stream>>>(codes, width, chunked);
    return (int) cudaGetLastError();
}

}  // extern "C"
