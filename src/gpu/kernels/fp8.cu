// FP8 emulation: rounding a bf16 tensor in place to the values of an FP8 format at the tensor's own power-of-two
// scale (interface and rules in gpu_api.h, "FP8 emulation"; the device helpers are in fp8_common.cuh).
#include "gpu/kernels/fp8_common.cuh"

namespace {

constexpr int THREADS = 256;
constexpr int GROUP = 8;              // bf16 values of one 16-byte load
constexpr int GROUPS_PER_THREAD = 4;  // a thread owns 32 consecutive values, a warp 1024

unsigned grid_for(int64_t n) {
    const int64_t values_per_block = (int64_t) THREADS * GROUPS_PER_THREAD * GROUP;
    return (unsigned) ((n + values_per_block - 1) / values_per_block);
}

__device__ __forceinline__ int64_t first_value_of_thread() {
    return ((int64_t) blockIdx.x * THREADS + threadIdx.x) * (GROUPS_PER_THREAD * GROUP);
}

// *amax_bits = max(*amax_bits, the largest magnitude of values[0..n) as bf16 bits). The order of magnitudes is the
// order of their bit patterns, an infinity is above every number and a NaN above an infinity, so the result says
// whether the tensor has a value that is not finite (>= 0x7F80). A maximum does not depend on the order it is
// taken in: the result is reproducible.
__global__ void amax_kernel(const uint16_t *__restrict__ values, int64_t n, uint32_t *__restrict__ amax_bits) {
    const int64_t first = first_value_of_thread();
    uint32_t largest = 0u;
    #pragma unroll
    for (int group = 0; group < GROUPS_PER_THREAD; ++group) {
        const int64_t start = first + group * GROUP;
        if (start + GROUP <= n) {
            const uint4 raw = *(const uint4 *) (values + start);
            const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
            #pragma unroll
            for (int word = 0; word < 4; ++word) {
                largest = max(largest, words[word] & 0x7FFFu);
                largest = max(largest, (words[word] >> 16) & 0x7FFFu);
            }
        } else {
            for (int64_t index = start; index < n; ++index) largest = max(largest, (uint32_t) values[index] & 0x7FFFu);
        }
    }
    largest = __reduce_max_sync(0xffffffffu, largest);  // every thread of the warp gets here
    if ((threadIdx.x & 31) == 0 && largest != 0u) atomicMax(amax_bits, largest);
}

// values[i] = the format's value nearest to values[i] at the scale of *amax_bits (fp8_shift_of_amax). Nothing
// changes when the tensor is all zero or has a value that is not finite.
__global__ void round_kernel(uint16_t *__restrict__ values, int64_t n, const uint32_t *__restrict__ amax_bits,
                             int format) {
    const uint32_t amax = *amax_bits;
    if (amax == 0u || amax >= 0x7F80u) return;
    const Fp8Scale scale = fp8_scale(fp8_shift_of_amax(amax, format));
    const int64_t first = first_value_of_thread();
    #pragma unroll
    for (int group = 0; group < GROUPS_PER_THREAD; ++group) {
        const int64_t start = first + group * GROUP;
        if (start + GROUP <= n) {
            const uint4 raw = *(const uint4 *) (values + start);
            uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
            #pragma unroll
            for (int word = 0; word < 4; ++word) {
                words[word] = fp8_round_pack_bf16x2(bf16_bits_to_f32(words[word] & 0xFFFFu),
                                                    bf16_bits_to_f32(words[word] >> 16), scale, format);
            }
            *(uint4 *) (values + start) = make_uint4(words[0], words[1], words[2], words[3]);
        } else {
            for (int64_t index = start; index < n; ++index) {
                values[index] = (uint16_t) fp8_round_pack_bf16x2(bf16_bits_to_f32(values[index]), 0.0f, scale, format);
            }
        }
    }
}

// codes[i] = the format's code of values[i] * 2^-shift, at the scale of *amax_bits (the rounding of round_kernel
// without the way back), and *shift_out = shift. An all-zero tensor gets shift 0 and its zeros' codes; a tensor
// with an infinity or a NaN gets NaN codes throughout (0x7F in both formats) and shift 0.
// predicted (or NULL): a shift at which the producer of the values already wrote these codes; when it is the shift and
// the tensor is finite, every block returns after the shift is written.
__global__ void cast_kernel(const uint16_t *__restrict__ values, int64_t n, const uint32_t *__restrict__ amax_bits,
                            int format, uint8_t *__restrict__ codes, int32_t *__restrict__ shift_out,
                            const int32_t *__restrict__ predicted) {
    const uint32_t amax = *amax_bits;
    const bool not_finite = amax >= 0x7F80u;
    const int shift = amax == 0u || not_finite ? 0 : fp8_shift_of_amax(amax, format);
    if (blockIdx.x == 0 && threadIdx.x == 0) *shift_out = shift;
    if (predicted != nullptr && !not_finite && *predicted == shift) return;
    const float into_format = fp8_scale(shift).into_format;
    auto pair = [&](uint32_t word) -> uint32_t {  // two bf16 -> two codes in the low 16 bits
        if (not_finite) return 0x7F7Fu;
        const float lo = bf16_bits_to_f32(word & 0xFFFFu) * into_format, hi = bf16_bits_to_f32(word >> 16) * into_format;
        return format == SPC_FP8_E4M3 ? f32x2_to_e4m3x2(lo, hi) : f32x2_to_e5m2x2(lo, hi);
    };
    const int64_t first = first_value_of_thread();
    #pragma unroll
    for (int group = 0; group < GROUPS_PER_THREAD; ++group) {
        const int64_t start = first + group * GROUP;
        if (start + GROUP <= n) {
            const uint4 raw = *(const uint4 *) (values + start);
            const uint2 packed = make_uint2(pair(raw.x) | (pair(raw.y) << 16), pair(raw.z) | (pair(raw.w) << 16));
            *(uint2 *) (codes + start) = packed;
        } else {
            for (int64_t index = start; index < n; ++index) codes[index] = (uint8_t) pair(values[index]);
        }
    }
}

// round_kernel on the columns [0, columns) of `rows` rows of a matrix with row_stride: one thread per 8 values.
__global__ void round_columns_kernel(uint16_t *__restrict__ values, int64_t rows, int columns, int64_t row_stride,
                                     const uint32_t *__restrict__ amax_bits, int format) {
    const uint32_t amax = *amax_bits;
    if (amax == 0u || amax >= 0x7F80u) return;
    const Fp8Scale scale = fp8_scale(fp8_shift_of_amax(amax, format));
    const int groups_per_row = columns / GROUP;
    const int64_t group = (int64_t) blockIdx.x * THREADS + threadIdx.x;
    if (group >= rows * groups_per_row) return;
    uint16_t *start = values + (group / groups_per_row) * row_stride + (group % groups_per_row) * GROUP;
    const uint4 raw = *(const uint4 *) start;
    uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
    #pragma unroll
    for (int word = 0; word < 4; ++word) {
        words[word] = fp8_round_pack_bf16x2(bf16_bits_to_f32(words[word] & 0xFFFFu), bf16_bits_to_f32(words[word] >> 16),
                                            scale, format);
    }
    *(uint4 *) start = make_uint4(words[0], words[1], words[2], words[3]);
}

// out[c][n][k] = chunked[n / 32][c * 32 + k][n % 32]: an encoder's W2 codes from the forward kernel's chunk-major
// layout (inputs in chunks of 32) to the backward kernel's (outputs in chunks of 32). One thread per byte.
__global__ void transpose_chunked_kernel(const uint8_t *__restrict__ chunked, int width, uint8_t *__restrict__ out) {
    const int index = blockIdx.x * THREADS + threadIdx.x;
    if (index >= width * width) return;
    const int chunk = index / (width * 32), input = (index / 32) % width, k = index % 32;
    out[index] = chunked[((input >> 5) * width + chunk * 32 + k) * 32 + (input & 31)];
}

// out[c][r] = in[r][c] for a [rows][columns] byte matrix: 32 x 32 tiles through shared memory.
__global__ void transpose_bytes_kernel(const uint8_t *__restrict__ in, int rows, int columns, uint8_t *__restrict__ out) {
    __shared__ uint8_t tile[32][33];
    const int column0 = blockIdx.x * 32, row0 = blockIdx.y * 32;
    for (int r = threadIdx.y; r < 32; r += blockDim.y) {
        const int row = row0 + r, column = column0 + threadIdx.x;
        if (row < rows && column < columns) tile[r][threadIdx.x] = in[(int64_t) row * columns + column];
    }
    __syncthreads();
    for (int c = threadIdx.y; c < 32; c += blockDim.y) {
        const int column = column0 + c, row = row0 + threadIdx.x;
        if (row < rows && column < columns) out[(int64_t) column * rows + row] = tile[threadIdx.x][c];
    }
}

}  // namespace

extern "C" {

int spc_fp8_cast_bf16_with_amax(spc_stream_t stream, const uint16_t *values, int64_t n, int32_t format,
                                const uint32_t *amax_bits, uint8_t *codes, int32_t *shift) {
    if (format != SPC_FP8_E4M3 && format != SPC_FP8_E5M2) return (int) cudaErrorInvalidValue;
    if (n <= 0) return (int) cudaSuccess;
    cast_kernel<<<grid_for(n), THREADS, 0, stream>>>(values, n, amax_bits, format, codes, shift, nullptr);
    return (int) cudaGetLastError();
}

int spc_fp8_resolve_codes_bf16(spc_stream_t stream, const uint16_t *values, int64_t n, int32_t format,
                               const uint32_t *amax_bits, uint8_t *codes, int32_t *shift) {
    if (format != SPC_FP8_E4M3 && format != SPC_FP8_E5M2) return (int) cudaErrorInvalidValue;
    if (n <= 0) return (int) cudaSuccess;
    cast_kernel<<<grid_for(n), THREADS, 0, stream>>>(values, n, amax_bits, format, codes, shift, shift + 1);
    return (int) cudaGetLastError();
}

int spc_fp8_round_bf16_with_amax(spc_stream_t stream, uint16_t *values, int64_t n, int32_t format,
                                 const uint32_t *amax_bits) {
    if (format != SPC_FP8_E4M3 && format != SPC_FP8_E5M2) return (int) cudaErrorInvalidValue;
    if (n <= 0) return (int) cudaSuccess;
    round_kernel<<<grid_for(n), THREADS, 0, stream>>>(values, n, amax_bits, format);
    return (int) cudaGetLastError();
}

int spc_fp8_round_bf16_columns_with_amax(spc_stream_t stream, uint16_t *values, int64_t rows, int32_t columns,
                                         int64_t row_stride, int32_t format, const uint32_t *amax_bits) {
    if (format != SPC_FP8_E4M3 && format != SPC_FP8_E5M2) return (int) cudaErrorInvalidValue;
    if (columns <= 0 || columns % GROUP != 0 || row_stride % GROUP != 0 || row_stride < columns ||
        ((uintptr_t) values & 15u) != 0) {
        return (int) cudaErrorInvalidValue;
    }
    if (rows <= 0) return (int) cudaSuccess;
    const int64_t groups = rows * (columns / GROUP);
    round_columns_kernel<<<(unsigned) ((groups + THREADS - 1) / THREADS), THREADS, 0, stream>>>(values, rows, columns,
                                                                                               row_stride, amax_bits, format);
    return (int) cudaGetLastError();
}

int spc_fp8_transpose_codes(spc_stream_t stream, const uint8_t *codes, int32_t rows, int32_t columns,
                            uint8_t *transposed) {
    if (rows <= 0 || columns <= 0) return (int) cudaErrorInvalidValue;
    const dim3 grid((unsigned) ((columns + 31) / 32), (unsigned) ((rows + 31) / 32));
    transpose_bytes_kernel<<<grid, dim3(32, 8), 0, stream>>>(codes, rows, columns, transposed);
    return (int) cudaGetLastError();
}

int spc_fp8_transpose_chunked_codes(spc_stream_t stream, const uint8_t *chunked, int32_t width,
                                    uint8_t *transposed_chunked) {
    if (width <= 0 || width % 32 != 0 || width > 4096) return (int) cudaErrorInvalidValue;
    const int count = width * width;
    transpose_chunked_kernel<<<(unsigned) ((count + THREADS - 1) / THREADS), THREADS, 0, stream>>>(chunked, width,
                                                                                                   transposed_chunked);
    return (int) cudaGetLastError();
}

int spc_fp8_cast_bf16(spc_stream_t stream, const uint16_t *values, int64_t n, int32_t format, uint8_t *codes,
                      int32_t *shift, uint32_t *amax_scratch) {
    if (format != SPC_FP8_E4M3 && format != SPC_FP8_E5M2) return (int) cudaErrorInvalidValue;
    if (n <= 0) return (int) cudaSuccess;
    cudaError_t error = cudaMemsetAsync(amax_scratch, 0, sizeof(uint32_t), stream);
    if (error != cudaSuccess) return (int) error;
    amax_kernel<<<grid_for(n), THREADS, 0, stream>>>(values, n, amax_scratch);
    error = cudaGetLastError();
    if (error != cudaSuccess) return (int) error;
    cast_kernel<<<grid_for(n), THREADS, 0, stream>>>(values, n, amax_scratch, format, codes, shift, nullptr);
    return (int) cudaGetLastError();
}

int spc_fp8_round_bf16(spc_stream_t stream, uint16_t *values, int64_t n, int32_t format, uint32_t *amax_scratch) {
    if (format != SPC_FP8_E4M3 && format != SPC_FP8_E5M2) return (int) cudaErrorInvalidValue;
    if (n <= 0) return (int) cudaSuccess;
    cudaError_t error = cudaMemsetAsync(amax_scratch, 0, sizeof(uint32_t), stream);
    if (error != cudaSuccess) return (int) error;
    amax_kernel<<<grid_for(n), THREADS, 0, stream>>>(values, n, amax_scratch);
    error = cudaGetLastError();
    if (error != cudaSuccess) return (int) error;
    round_kernel<<<grid_for(n), THREADS, 0, stream>>>(values, n, amax_scratch, format);
    return (int) cudaGetLastError();
}

}  // extern "C"
