// NVFP4 quantization (gpu_api.h, "NVFP4"; fp8_common.cuh): bf16 matrices to packed e2m1 codes with a ue4m3 scale
// byte per block of 16 values, at the tensor's power-of-two scale.
//   rows     activations and gradients: blocks of 16 columns of a row (the dimension the forward product and the
//            input gradient sum over). One warp quantizes a tile of 32 rows x 64 columns: lane l holds columns 2 l
//            and 2 l + 1 (one 32-bit load per row, as mx.cu); a block is then 8 lanes (three shuffles for its largest
//            magnitude); the codes of a lane's two values are one byte, and four lanes' bytes go out as one word.
//            The same read can write the tensor's per-tensor FP8 codes (spc_fp8_cast_bf16_with_amax's, for a
//            product that stays FP8): two bytes per lane and row.
//   weight   a weight matrix in tiles of 16 x 16 values with one scale each, written twice: by rows for the forward
//            product and transposed for the input gradient, so both read the same rounded weight. One thread per tile.
#include "gpu/kernels/fp8_common.cuh"

#include <algorithm>

namespace {

constexpr int TILE_ROWS = 32, TILE_COLUMNS = 64, WARPS = 4;

// FP8_FORMAT: SPC_FP8_E4M3 or SPC_FP8_E5M2: also fp8_codes [rows][columns] and *fp8_shift_out, cast_kernel's codes
// and shift (fp8.cu) for the same largest magnitude; -1: none.
template <bool STOCHASTIC, int FP8_FORMAT>
__global__ void __launch_bounds__(32 * WARPS)
nvfp4_quantize_rows_kernel(const uint16_t *__restrict__ values, int rows, int columns, int64_t row_stride,
                           const uint32_t *__restrict__ amax_bits, uint32_t seed, uint8_t *__restrict__ codes,
                           uint8_t *__restrict__ scales, int32_t *__restrict__ shift_out, uint8_t *__restrict__ fp8_codes,
                           int32_t *__restrict__ fp8_shift_out, const int32_t *__restrict__ predicted) {
    const int lane = threadIdx.x, tile_column = blockIdx.x * WARPS + threadIdx.y;
    const uint32_t amax = *amax_bits;
    // predicted (or NULL): a shift at which the producers of the values already wrote these codes; when it holds
    // (nvfp4_resolved_shift), every block returns after the shift is written
    bool keep = false;
    const int shift = predicted != nullptr ? nvfp4_resolved_shift(amax, *predicted, keep) : nvfp4_shift_of_amax_bits(amax);
    const bool first_thread = blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.y == 0 && lane == 0;
    if (first_thread) *shift_out = shift;
    if (keep) return;
    const bool fp8_not_finite = amax >= 0x7F80u;
    float fp8_into_format = 1.0f;
    if constexpr (FP8_FORMAT >= 0) {
        const int fp8_shift = amax == 0u || fp8_not_finite ? 0 : fp8_shift_of_amax(amax, FP8_FORMAT);
        if (first_thread) *fp8_shift_out = fp8_shift;
        fp8_into_format = fp8_scale(fp8_shift).into_format;
    }
    if (tile_column * TILE_COLUMNS >= columns) return;  // the whole warp: no shuffle below is left half done
    const int row0 = blockIdx.y * TILE_ROWS, column = tile_column * TILE_COLUMNS + 2 * lane;
    const Fp8Scale tensor = nvfp4_tensor_scale(shift);
    #pragma unroll 4
    for (int i = 0; i < TILE_ROWS; ++i) {
        const int row = row0 + i;
        const uint32_t pair = row < rows ? *(const uint32_t *) (values + (int64_t) row * row_stride + column) : 0u;
        // the largest magnitude of the block of 16 columns: 8 lanes (bf16 bits order magnitudes, a NaN above an
        // infinity above every number)
        uint32_t largest = max(pair & 0x7FFFu, (pair >> 16) & 0x7FFFu);
        #pragma unroll
        for (int offset = 1; offset < 8; offset <<= 1) largest = max(largest, __shfl_xor_sync(0xffffffffu, largest, offset));
        const uint32_t scale_byte = nvfp4_block_scale_byte(bf16_bits_to_f32(largest), fp8_not_finite, tensor);
        const float into_block = nvfp4_into_block(scale_byte, tensor);
        const float lo = bf16_bits_to_f32(pair & 0xFFFFu) * into_block, hi = bf16_bits_to_f32(pair >> 16) * into_block;
        const uint32_t byte = STOCHASTIC ? f32x2_to_e2m1x2_stochastic(lo, hi, nvfp4_rounding_bits(row, column, seed))
                                         : f32x2_to_e2m1x2(lo, hi);
        // four lanes' bytes as one word, stored by the first of the four
        uint32_t word = byte;
        word |= __shfl_down_sync(0xffffffffu, byte, 1) << 8;
        word |= __shfl_down_sync(0xffffffffu, byte, 2) << 16;
        word |= __shfl_down_sync(0xffffffffu, byte, 3) << 24;
        if (row >= rows) continue;
        if ((lane & 3) == 0) *(uint32_t *) (codes + (int64_t) row * (columns / 2) + column / 2) = word;
        if ((lane & 7) == 0) scales[(int64_t) row * (columns / 16) + column / 16] = (uint8_t) scale_byte;
        if constexpr (FP8_FORMAT >= 0) {
            const float lo = bf16_bits_to_f32(pair & 0xFFFFu) * fp8_into_format, hi = bf16_bits_to_f32(pair >> 16) * fp8_into_format;
            const uint32_t fp8_pair = fp8_not_finite ? 0x7F7Fu : FP8_FORMAT == SPC_FP8_E4M3 ? f32x2_to_e4m3x2(lo, hi) : f32x2_to_e5m2x2(lo, hi);
            *(uint16_t *) (fp8_codes + (int64_t) row * columns + column) = (uint16_t) fp8_pair;
        }
    }
}

// The largest magnitude (bf16 bits) of count values into *amax_bits (zeroed by the caller's memset).
__global__ void nvfp4_amax_kernel(const uint16_t *__restrict__ values, int64_t count, uint32_t *__restrict__ amax_bits) {
    uint32_t largest = 0u;
    for (int64_t index = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; index < count; index += (int64_t) gridDim.x * blockDim.x) {
        largest = max(largest, (uint32_t) values[index] & 0x7FFFu);
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) largest = max(largest, __shfl_xor_sync(0xffffffffu, largest, offset));
    if ((threadIdx.x & 31) == 0) atomicMax(amax_bits, largest);
}

// One warp (32 lanes) per 16 x 16 weight tile (4 warps = 128 threads/block): each lane loads 8 consecutive bf16
// values (one coalesced 16-byte load), reduces the tile's amax across the warp, quantizes to 4 packed e2m1 bytes
// (one 32-bit store to codes), stages nibbles in tiny shared memory, and writes the transposed 32-bit word to
// codes_transposed. Eliminates the 256-byte per-thread local-memory array and scalar uncoalesced accesses.
constexpr int WEIGHT_TILE_WARPS = 4;
__global__ void __launch_bounds__(32 * WEIGHT_TILE_WARPS)
nvfp4_quantize_weight_kernel(const uint16_t *__restrict__ weight, int out_width, int in_width,
                             const uint32_t *__restrict__ amax_bits, uint8_t *__restrict__ codes,
                             uint8_t *__restrict__ scales, uint8_t *__restrict__ codes_transposed,
                             uint8_t *__restrict__ scales_transposed, int32_t *__restrict__ shift_out) {
    __shared__ uint8_t sNibbles[WEIGHT_TILE_WARPS][16][17];  // +1 padding avoids bank conflicts on column read
    const int warp = (int) threadIdx.y;
    const int lane = (int) threadIdx.x;
    const int tile = (int) blockIdx.x * WEIGHT_TILE_WARPS + warp;
    const int tiles_per_row = in_width / 16;
    const int total_tiles = (out_width / 16) * tiles_per_row;
    const int shift = nvfp4_shift_of_amax_bits(*amax_bits);
    if (blockIdx.x == 0 && warp == 0 && lane == 0) *shift_out = shift;
    if (tile >= total_tiles) return;

    const int row0 = (tile / tiles_per_row) * 16;
    const int col0 = (tile % tiles_per_row) * 16;
    const int r = lane >> 1;          // 0..15
    const int half = lane & 1;        // 0..1 -> columns 0..7 or 8..15
    const int c0 = half * 8;
    const uint4 raw = *(const uint4 *) (weight + (int64_t) (row0 + r) * in_width + col0 + c0);
    const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};

    uint32_t largest = 0u;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        largest = max(largest, max(words[k] & 0x7FFFu, (words[k] >> 16) & 0x7FFFu));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) largest = max(largest, __shfl_xor_sync(0xffffffffu, largest, off));

    const Fp8Scale tensor = nvfp4_tensor_scale(shift);
    const uint32_t scale_byte = nvfp4_block_scale_byte(bf16_bits_to_f32(largest), shift == SPC_NVFP4_SHIFT_NOT_FINITE, tensor);
    const float into_block = nvfp4_into_block(scale_byte, tensor);

    uint32_t row_packed = 0u;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float lo = bf16_bits_to_f32(words[k] & 0xFFFFu) * into_block;
        const float hi = bf16_bits_to_f32(words[k] >> 16) * into_block;
        const uint32_t byte = f32x2_to_e2m1x2(lo, hi);
        row_packed |= byte << (8 * k);
        sNibbles[warp][r][c0 + 2 * k] = (uint8_t) (byte & 15u);
        sNibbles[warp][r][c0 + 2 * k + 1] = (uint8_t) (byte >> 4);
    }
    *(uint32_t *) (codes + (int64_t) (row0 + r) * (in_width / 2) + (col0 + c0) / 2) = row_packed;
    if (half == 0) scales[(int64_t) (row0 + r) * (in_width / 16) + col0 / 16] = (uint8_t) scale_byte;
    __syncwarp();

    const int tc = lane >> 1;         // 0..15 (transposed row = col0 + tc)
    const int tr0 = half * 8;         // 0 or 8 (transposed col = row0 + tr0 .. +7)
    uint32_t col_packed = 0u;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint32_t n0 = sNibbles[warp][tr0 + 2 * k][tc];
        const uint32_t n1 = sNibbles[warp][tr0 + 2 * k + 1][tc];
        col_packed |= (n0 | (n1 << 4)) << (8 * k);
    }
    *(uint32_t *) (codes_transposed + (int64_t) (col0 + tc) * (out_width / 2) + (row0 + tr0) / 2) = col_packed;
    if (half == 0) scales_transposed[(int64_t) (col0 + tc) * (out_width / 16) + row0 / 16] = (uint8_t) scale_byte;
}

}  // namespace

extern "C" {

int32_t spc_nvfp4_shift_of_amax_bits(uint32_t amax_bits) { return nvfp4_shift_of_amax_bits(amax_bits); }

int spc_nvfp4_quantize_bf16_rows(spc_stream_t stream, const uint16_t *values, int32_t rows, int32_t columns,
                                 int64_t row_stride, const uint32_t *amax_bits, int32_t stochastic, uint32_t seed,
                                 uint8_t *codes, uint8_t *scales, int32_t *shift, int32_t fp8_format, uint8_t *fp8_codes,
                                 int32_t *fp8_shift) {
    if (columns <= 0 || columns % TILE_COLUMNS != 0 || row_stride < columns || row_stride % 8 != 0 ||
        ((uintptr_t) values & 15u) != 0 || amax_bits == nullptr || codes == nullptr || scales == nullptr || shift == nullptr) {
        return (int) cudaErrorInvalidValue;
    }
    if (fp8_codes != nullptr && (fp8_shift == nullptr || (fp8_format != SPC_FP8_E4M3 && fp8_format != SPC_FP8_E5M2))) {
        return (int) cudaErrorInvalidValue;
    }
    // rows <= 0 still writes the shifts (one block)
    const dim3 grid((unsigned) ((columns / TILE_COLUMNS + WARPS - 1) / WARPS), (unsigned) std::max(1, (rows + TILE_ROWS - 1) / TILE_ROWS));
    const dim3 block(32, WARPS);
    const int row_count = std::max(rows, 0);
#define SPC_LAUNCH_NVFP4_QUANTIZE(STOCHASTIC, FORMAT)                                                                  \
    nvfp4_quantize_rows_kernel<STOCHASTIC, FORMAT><<<grid, block, 0, stream>>>(values, row_count, columns, row_stride,    \
                                                                               amax_bits, seed, codes, scales, shift,     \
                                                                               fp8_codes, fp8_shift, nullptr)
    if (fp8_codes == nullptr) {
        if (stochastic) SPC_LAUNCH_NVFP4_QUANTIZE(true, -1); else SPC_LAUNCH_NVFP4_QUANTIZE(false, -1);
    } else if (fp8_format == SPC_FP8_E4M3) {
        if (stochastic) SPC_LAUNCH_NVFP4_QUANTIZE(true, SPC_FP8_E4M3); else SPC_LAUNCH_NVFP4_QUANTIZE(false, SPC_FP8_E4M3);
    } else {
        if (stochastic) SPC_LAUNCH_NVFP4_QUANTIZE(true, SPC_FP8_E5M2); else SPC_LAUNCH_NVFP4_QUANTIZE(false, SPC_FP8_E5M2);
    }
#undef SPC_LAUNCH_NVFP4_QUANTIZE
    return (int) cudaGetLastError();
}

int spc_nvfp4_resolve_codes_bf16(spc_stream_t stream, const uint16_t *values, int32_t rows, int32_t columns,
                                 int64_t row_stride, const uint32_t *amax_bits, uint8_t *codes, uint8_t *scales,
                                 int32_t *shift) {
    if (columns <= 0 || columns % TILE_COLUMNS != 0 || row_stride < columns || row_stride % 8 != 0 ||
        ((uintptr_t) values & 15u) != 0 || amax_bits == nullptr || codes == nullptr || scales == nullptr || shift == nullptr) {
        return (int) cudaErrorInvalidValue;
    }
    const dim3 grid((unsigned) ((columns / TILE_COLUMNS + WARPS - 1) / WARPS), (unsigned) std::max(1, (rows + TILE_ROWS - 1) / TILE_ROWS));
    nvfp4_quantize_rows_kernel<false, -1><<<grid, dim3(32, WARPS), 0, stream>>>(values, std::max(rows, 0), columns, row_stride,
                                                                                amax_bits, 0u, codes, scales, shift, nullptr,
                                                                                nullptr, shift + 1);
    return (int) cudaGetLastError();
}

int spc_nvfp4_amax_bf16(spc_stream_t stream, const uint16_t *values, int64_t count, uint32_t *amax_bits) {
    if (values == nullptr || amax_bits == nullptr || count < 0) return (int) cudaErrorInvalidValue;
    cudaError_t error = cudaMemsetAsync(amax_bits, 0, sizeof(uint32_t), stream);
    if (error != cudaSuccess) return (int) error;
    if (count == 0) return (int) cudaSuccess;
    const unsigned blocks = (unsigned) std::min<int64_t>((count + 255) / 256, 4096);
    nvfp4_amax_kernel<<<blocks, 256, 0, stream>>>(values, count, amax_bits);
    return (int) cudaGetLastError();
}

int spc_nvfp4_quantize_weight(spc_stream_t stream, const uint16_t *weight, int32_t out_width, int32_t in_width,
                              uint32_t *amax_scratch, uint8_t *codes, uint8_t *scales, uint8_t *codes_transposed,
                              uint8_t *scales_transposed, int32_t *shift) {
    if (out_width <= 0 || in_width <= 0 || out_width % 16 != 0 || in_width % 16 != 0 || weight == nullptr ||
        amax_scratch == nullptr || codes == nullptr || scales == nullptr || codes_transposed == nullptr ||
        scales_transposed == nullptr || shift == nullptr) {
        return (int) cudaErrorInvalidValue;
    }
    int error = spc_nvfp4_amax_bf16(stream, weight, (int64_t) out_width * in_width, amax_scratch);
    if (error != (int) cudaSuccess) return error;
    const int tiles = (out_width / 16) * (in_width / 16);
    const unsigned blocks = (unsigned) ((tiles + WEIGHT_TILE_WARPS - 1) / WEIGHT_TILE_WARPS);
    nvfp4_quantize_weight_kernel<<<blocks, dim3(32, WEIGHT_TILE_WARPS), 0, stream>>>(
        weight, out_width, in_width, amax_scratch, codes, scales, codes_transposed, scales_transposed, shift);
    return (int) cudaGetLastError();
}

}  // extern "C"
