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

}  // namespace

extern "C" {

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
