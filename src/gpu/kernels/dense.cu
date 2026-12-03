// Element-wise kernels of the dense layers and the weight-layout conversions (interface in gpu_api.h).
//
// Numerics follow PyTorch's CUDA kernels for bfloat16 tensors: compute in float32, round once.
//   GELU forward   x * 0.5 * (1 + erf(x * sqrt(1/2)))                       (ActivationGeluKernel.cu, "none")
//   GELU backward  dy * (cdf + x * pdf), cdf = (1 + erf(x * sqrt(1/2))) * 0.5,
//                  pdf = exp(-0.5 * x * x) * (2/sqrt(pi) * sqrt(1/2) * 0.5)
#include "gpu/kernels/fp8_common.cuh"
#include "gpu/kernels/kernel_common.cuh"
#include "gpu/kernels/reduce.cuh"

namespace {

constexpr int THREADS = 256;

inline int grid_for(int64_t n) { return (int) ((n + THREADS - 1) / THREADS); }

inline bool is_aligned16_host(const void *pointer) { return ((uintptr_t) pointer & 15u) == 0; }

constexpr float SQRT_HALF = 0.70710678118654752440f;
constexpr float GELU_PDF_SCALE = (float) (1.12837916709551257390 * 0.70710678118654752440 * 0.5);

// Launches kernel(args..., n, stride) with 8 values per thread when every pointer is 16-byte aligned, else 1.
#define SPC_LAUNCH_VECTOR(kernel, n, aligned, ...)                                                        \
    do {                                                                                                  \
        const int stride = (aligned) ? VEC : 1;                                                           \
        if ((n) > 0) kernel<<<grid_for(((n) + stride - 1) / stride), THREADS, 0, stream>>>(__VA_ARGS__, n, stride); \
        return (int) cudaGetLastError();                                                                  \
    } while (0)

// Launches kernel(args..., n) with one thread per element.
#define SPC_LAUNCH_ELEMENTWISE(kernel, n, ...)                               \
    do {                                                                     \
        if ((n) > 0) kernel<<<grid_for(n), THREADS, 0, stream>>>(__VA_ARGS__, n); \
        return (int) cudaGetLastError();                                     \
    } while (0)

// The bf16 element-wise kernels below handle 8 values (one 16-byte load and store) per thread, like PyTorch's
// vectorized element-wise kernels; a scalar loop finishes a tail that is not a multiple of 8. They need 16-byte
// aligned buffers, which every device_alloc buffer is; the launch wrappers fall back to one value per thread for
// other pointers.
constexpr int VEC = 8;

__device__ __forceinline__ float gelu_f32(float x) { return x * 0.5f * (1.0f + erff(x * SQRT_HALF)); }

__device__ __forceinline__ float gelu_grad_f32(float dy, float x) {
    float cdf = (1.0f + erff(x * SQRT_HALF)) * 0.5f;
    float pdf = expf(-0.5f * x * x) * GELU_PDF_SCALE;
    return dy * (cdf + x * pdf);
}

// stride: values per thread, 8 (vector path) or 1
__global__ void gelu_bf16_kernel(const uint16_t *in, uint16_t *out, int64_t n, int stride) {
    int64_t first = ((int64_t) blockIdx.x * THREADS + threadIdx.x) * stride;
    if (first >= n) return;
    if (stride == VEC && first + VEC <= n) {
        uint4 raw = *(const uint4 *) (in + first);
        uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
        #pragma unroll
        for (int t = 0; t < 4; t++) {
            words[t] = pack_bf16x2(gelu_f32(bf16_bits_to_f32(words[t] & 0xFFFFu)), gelu_f32(bf16_bits_to_f32(words[t] >> 16)));
        }
        *(uint4 *) (out + first) = make_uint4(words[0], words[1], words[2], words[3]);
        return;
    }
    for (int64_t i = first; i < n && i < first + stride; i++) {
        out[i] = (uint16_t) f32_to_bf16_bits(gelu_f32(bf16_bits_to_f32(in[i])));
    }
}

__global__ void gelu_backward_bf16_kernel(const uint16_t *grad_out, const uint16_t *pre_activation,
                                          uint16_t *grad_in, int64_t n, int stride) {
    int64_t first = ((int64_t) blockIdx.x * THREADS + threadIdx.x) * stride;
    if (first >= n) return;
    if (stride == VEC && first + VEC <= n) {
        uint4 raw_grad = *(const uint4 *) (grad_out + first);
        uint4 raw_pre = *(const uint4 *) (pre_activation + first);
        uint32_t grad_words[4] = {raw_grad.x, raw_grad.y, raw_grad.z, raw_grad.w};
        uint32_t pre_words[4] = {raw_pre.x, raw_pre.y, raw_pre.z, raw_pre.w};
        #pragma unroll
        for (int t = 0; t < 4; t++) {
            float low = gelu_grad_f32(bf16_bits_to_f32(grad_words[t] & 0xFFFFu), bf16_bits_to_f32(pre_words[t] & 0xFFFFu));
            float high = gelu_grad_f32(bf16_bits_to_f32(grad_words[t] >> 16), bf16_bits_to_f32(pre_words[t] >> 16));
            grad_words[t] = pack_bf16x2(low, high);
        }
        *(uint4 *) (grad_in + first) = make_uint4(grad_words[0], grad_words[1], grad_words[2], grad_words[3]);
        return;
    }
    for (int64_t i = first; i < n && i < first + stride; i++) {
        grad_in[i] = (uint16_t) f32_to_bf16_bits(gelu_grad_f32(bf16_bits_to_f32(grad_out[i]), bf16_bits_to_f32(pre_activation[i])));
    }
}

// out_f32 = float(bf16(gelu(in))): the last GELU of the trunk and the cast in front of the float32 head in one
// pass. The value is rounded to bf16 exactly as when the two steps run separately.
__global__ void gelu_bf16_to_f32_kernel(const uint16_t *in, float *out, int64_t n, int stride) {
    int64_t first = ((int64_t) blockIdx.x * THREADS + threadIdx.x) * stride;
    if (first >= n) return;
    if (stride == VEC && first + VEC <= n) {
        uint4 raw = *(const uint4 *) (in + first);
        uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
        float values[VEC];
        #pragma unroll
        for (int t = 0; t < 4; t++) {
            values[t * 2] = bf16_round(gelu_f32(bf16_bits_to_f32(words[t] & 0xFFFFu)));
            values[t * 2 + 1] = bf16_round(gelu_f32(bf16_bits_to_f32(words[t] >> 16)));
        }
        *(float4 *) (out + first) = make_float4(values[0], values[1], values[2], values[3]);
        *(float4 *) (out + first + 4) = make_float4(values[4], values[5], values[6], values[7]);
        return;
    }
    for (int64_t i = first; i < n && i < first + stride; i++) out[i] = bf16_round(gelu_f32(bf16_bits_to_f32(in[i])));
}

// grad_in = bf16(bf16(grad_out_f32) * gelu'(pre_activation)): the cast of the head's float32 gradient back to bf16
// and the GELU backward of the last trunk layer in one pass, with both roundings of the separate steps.
__global__ void gelu_backward_from_f32_kernel(const float *grad_out, const uint16_t *pre_activation, uint16_t *grad_in,
                                              int64_t n, int stride) {
    int64_t first = ((int64_t) blockIdx.x * THREADS + threadIdx.x) * stride;
    if (first >= n) return;
    if (stride == VEC && first + VEC <= n) {
        float4 grad_low = *(const float4 *) (grad_out + first);
        float4 grad_high = *(const float4 *) (grad_out + first + 4);
        float grads[VEC] = {grad_low.x, grad_low.y, grad_low.z, grad_low.w, grad_high.x, grad_high.y, grad_high.z, grad_high.w};
        uint4 raw_pre = *(const uint4 *) (pre_activation + first);
        uint32_t pre_words[4] = {raw_pre.x, raw_pre.y, raw_pre.z, raw_pre.w};
        uint32_t out_words[4];
        #pragma unroll
        for (int t = 0; t < 4; t++) {
            float low = gelu_grad_f32(bf16_round(grads[t * 2]), bf16_bits_to_f32(pre_words[t] & 0xFFFFu));
            float high = gelu_grad_f32(bf16_round(grads[t * 2 + 1]), bf16_bits_to_f32(pre_words[t] >> 16));
            out_words[t] = pack_bf16x2(low, high);
        }
        *(uint4 *) (grad_in + first) = make_uint4(out_words[0], out_words[1], out_words[2], out_words[3]);
        return;
    }
    for (int64_t i = first; i < n && i < first + stride; i++) {
        grad_in[i] = (uint16_t) f32_to_bf16_bits(gelu_grad_f32(bf16_round(grad_out[i]), bf16_bits_to_f32(pre_activation[i])));
    }
}

__global__ void relu_backward_f32_kernel(float *grad, const float *activation, int64_t n) {
    int64_t i = (int64_t) blockIdx.x * THREADS + threadIdx.x;
    if (i < n) grad[i] = activation[i] > 0.0f ? grad[i] : 0.0f;
}

// ---- ReLU trunk: mask bits, the cast in front of the float32 head, and the way back from it (gpu_api.h).
// One thread handles one byte of a row's mask, that is 8 neighbouring columns of one row: one 16-byte load of bf16
// values when the row is laid out for that (vector), else value by value. This is the shape of the other
// element-wise kernels here (8 values per thread); with 32 values per thread the passes ran at 1.1 TB/s instead
// of 1.4 on an RTX PRO 6000. Threads of a block own neighbouring bytes, so a block reads and writes contiguous
// memory.
constexpr int MASK_BYTE_BITS = 8;

inline bool relu_mask_shape_ok(int64_t row_count, int32_t column_count, const void *mask) {
    return row_count > 0 && column_count > 0 && ((uintptr_t) mask & 3u) == 0;
}

// (row, mask byte of the row) of this thread
struct MaskByte {
    int64_t row;
    int first_column;
    int64_t index;  // of the byte in the mask
};
__device__ __forceinline__ MaskByte mask_byte_of_thread(int32_t bytes_per_row) {
    const int64_t index = (int64_t) blockIdx.x * THREADS + threadIdx.x;
    return MaskByte{index / bytes_per_row, (int) (index % bytes_per_row) * MASK_BYTE_BITS, index};
}

// out == nullptr: only the mask; mask_out == nullptr: only the cast
__global__ void relu_mask_cast_kernel(const uint16_t *activation, int64_t row_count, int32_t column_count,
                                      int32_t bytes_per_row, bool vector, float *out, uint8_t *mask_out) {
    const MaskByte at = mask_byte_of_thread(bytes_per_row);
    if (at.row >= row_count) return;
    const int64_t first = at.row * column_count + at.first_column;
    uint32_t bits = 0u;
    if (vector && at.first_column + MASK_BYTE_BITS <= column_count) {
        uint4 raw = *(const uint4 *) (activation + first);
        uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
        float values[MASK_BYTE_BITS];
        #pragma unroll
        for (int t = 0; t < 4; t++) {
            values[t * 2] = bf16_bits_to_f32(words[t] & 0xFFFFu);
            values[t * 2 + 1] = bf16_bits_to_f32(words[t] >> 16);
        }
        #pragma unroll
        for (int i = 0; i < MASK_BYTE_BITS; i++) bits |= values[i] <= 0.0f ? 0u : (1u << i);
        if (out != nullptr) {
            *(float4 *) (out + first) = make_float4(values[0], values[1], values[2], values[3]);
            *(float4 *) (out + first + 4) = make_float4(values[4], values[5], values[6], values[7]);
        }
    } else {
        // the row's last, partial byte, the padding bytes behind the row (no values, mask 0) or unaligned buffers
        for (int i = 0; i < MASK_BYTE_BITS && at.first_column + i < column_count; i++) {
            const float value = bf16_bits_to_f32(activation[first + i]);
            bits |= value <= 0.0f ? 0u : (1u << i);
            if (out != nullptr) out[first + i] = value;
        }
    }
    if (mask_out != nullptr) mask_out[at.index] = (uint8_t) bits;
}

// grad_in = mask bit ? bf16(grad_out) : +0
__global__ void relu_backward_from_f32_kernel(const float *grad_out, const uint8_t *mask, int64_t row_count,
                                              int32_t column_count, int32_t bytes_per_row, bool vector,
                                              uint16_t *grad_in) {
    const MaskByte at = mask_byte_of_thread(bytes_per_row);
    if (at.row >= row_count || at.first_column >= column_count) return;
    const int64_t first = at.row * column_count + at.first_column;
    const uint32_t bits = mask[at.index];
    if (vector && at.first_column + MASK_BYTE_BITS <= column_count) {
        float4 low = *(const float4 *) (grad_out + first);
        float4 high = *(const float4 *) (grad_out + first + 4);
        const float grads[MASK_BYTE_BITS] = {low.x, low.y, low.z, low.w, high.x, high.y, high.z, high.w};
        uint32_t words[4];
        #pragma unroll
        for (int t = 0; t < 4; t++) {
            const uint32_t pair = pack_bf16x2(grads[t * 2], grads[t * 2 + 1]);
            const uint32_t keep_low = (bits >> (t * 2)) & 1u ? 0x0000FFFFu : 0u;
            const uint32_t keep_high = (bits >> (t * 2 + 1)) & 1u ? 0xFFFF0000u : 0u;
            words[t] = pair & (keep_low | keep_high);
        }
        *(uint4 *) (grad_in + first) = make_uint4(words[0], words[1], words[2], words[3]);
        return;
    }
    for (int i = 0; i < MASK_BYTE_BITS && at.first_column + i < column_count; i++) {
        grad_in[first + i] = (bits >> i) & 1u ? (uint16_t) f32_to_bf16_bits(grad_out[first + i]) : (uint16_t) 0;
    }
}

__global__ void accumulate_bf16_kernel(const uint16_t *in, float *out, int64_t n, int stride) {
    int64_t first = ((int64_t) blockIdx.x * THREADS + threadIdx.x) * stride;
    if (first >= n) return;
    if (stride == VEC && first + VEC <= n) {
        uint4 raw = *(const uint4 *) (in + first);
        uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
        float4 low = *(float4 *) (out + first);
        float4 high = *(float4 *) (out + first + 4);
        low.x += bf16_bits_to_f32(words[0] & 0xFFFFu);
        low.y += bf16_bits_to_f32(words[0] >> 16);
        low.z += bf16_bits_to_f32(words[1] & 0xFFFFu);
        low.w += bf16_bits_to_f32(words[1] >> 16);
        high.x += bf16_bits_to_f32(words[2] & 0xFFFFu);
        high.y += bf16_bits_to_f32(words[2] >> 16);
        high.z += bf16_bits_to_f32(words[3] & 0xFFFFu);
        high.w += bf16_bits_to_f32(words[3] >> 16);
        *(float4 *) (out + first) = low;
        *(float4 *) (out + first + 4) = high;
        return;
    }
    for (int64_t i = first; i < n && i < first + stride; i++) out[i] += bf16_bits_to_f32(in[i]);
}

// out = bf16(a + b), the float32 sum of the two values rounded to nearest even: torch.add on two bf16 tensors, which
// is how autograd adds the gradients of a bf16 tensor that two consumers read (the shared backbone's output under
// the two heads). out may be a or b.
// add_bf16_kernel's sums, and *amax_out raised to the largest magnitude of the stored sums as bf16 bits (the rule of
// spc_fp8_cast_bf16's amax pass). Every thread reaches the warp's reduction.
__global__ void add_bf16_amax_kernel(const uint16_t *a, const uint16_t *b, uint16_t *out, uint32_t *amax_out, int64_t n,
                                     int stride) {
    const int64_t first = ((int64_t) blockIdx.x * THREADS + threadIdx.x) * stride;
    uint32_t largest = 0u;
    if (first < n && stride == VEC && first + VEC <= n) {
        const uint4 raw_a = *(const uint4 *) (a + first);
        const uint4 raw_b = *(const uint4 *) (b + first);
        const uint32_t words_a[4] = {raw_a.x, raw_a.y, raw_a.z, raw_a.w};
        const uint32_t words_b[4] = {raw_b.x, raw_b.y, raw_b.z, raw_b.w};
        uint32_t words[4];
        #pragma unroll
        for (int t = 0; t < 4; t++) {
            words[t] = pack_bf16x2(bf16_bits_to_f32(words_a[t] & 0xFFFFu) + bf16_bits_to_f32(words_b[t] & 0xFFFFu),
                                   bf16_bits_to_f32(words_a[t] >> 16) + bf16_bits_to_f32(words_b[t] >> 16));
            largest = max(largest, max(words[t] & 0x7FFFu, (words[t] >> 16) & 0x7FFFu));
        }
        *(uint4 *) (out + first) = make_uint4(words[0], words[1], words[2], words[3]);
    } else {
        for (int64_t i = first; i < n && i < first + stride; i++) {
            const uint32_t sum = f32_to_bf16_bits(bf16_bits_to_f32(a[i]) + bf16_bits_to_f32(b[i]));
            out[i] = (uint16_t) sum;
            largest = max(largest, sum & 0x7FFFu);
        }
    }
    largest = __reduce_max_sync(0xffffffffu, largest);
    if ((threadIdx.x & 31) == 0 && largest != 0u) atomicMax(amax_out, largest);
}

// add_bf16_amax_kernel with the sums written as FP8 codes instead of bf16 values (spc_add_bf16_to_codes): resolve 0
// writes them at the predicted scale 2^shift[0], keeps the prediction in shift[1] and raises *amax_out; resolve 1 takes
// the scale of *amax_out, writes its shift to shift[0], returns at once when it is the predicted one, and otherwise
// writes the codes again at that scale (the rule of fp8_gemm.cu's CodesOut).
__global__ void add_bf16_codes_kernel(const uint16_t *a, const uint16_t *b, int format, uint8_t *codes, int32_t *shift,
                                      int resolve, uint32_t *amax_out, int64_t n, int stride) {
    const bool first_thread = blockIdx.x == 0 && threadIdx.x == 0;
    Fp8TensorScale scale{};
    if (resolve) {
        scale = fp8_tensor_scale(*amax_out, format);
        if (first_thread) shift[0] = scale.shift;
        if (!scale.not_finite && scale.shift == shift[1]) return;  // the predicted scale
    } else {
        const int predicted = shift[0];
        if (first_thread) shift[1] = predicted;
        scale = Fp8TensorScale{fp8_scale(predicted), predicted, false};
    }
    // the codes of two bf16 sums (one word, lo in the low half): spc_fp8_cast_bf16_with_amax's rule
    const auto code_pair = [&](uint32_t sums) -> uint32_t {
        if (scale.not_finite) return 0x7F7Fu;
        const float lo = bf16_bits_to_f32(sums & 0xFFFFu) * scale.scale.into_format;
        const float hi = bf16_bits_to_f32(sums >> 16) * scale.scale.into_format;
        return format == SPC_FP8_E4M3 ? f32x2_to_e4m3x2(lo, hi) : f32x2_to_e5m2x2(lo, hi);
    };
    const int64_t first = ((int64_t) blockIdx.x * THREADS + threadIdx.x) * stride;
    uint32_t largest = 0u;
    if (first < n && stride == VEC && first + VEC <= n) {
        const uint4 raw_a = *(const uint4 *) (a + first);
        const uint4 raw_b = *(const uint4 *) (b + first);
        const uint32_t words_a[4] = {raw_a.x, raw_a.y, raw_a.z, raw_a.w};
        const uint32_t words_b[4] = {raw_b.x, raw_b.y, raw_b.z, raw_b.w};
        uint32_t pairs[4];
        #pragma unroll
        for (int t = 0; t < 4; t++) {
            const uint32_t sums = pack_bf16x2(bf16_bits_to_f32(words_a[t] & 0xFFFFu) + bf16_bits_to_f32(words_b[t] & 0xFFFFu),
                                              bf16_bits_to_f32(words_a[t] >> 16) + bf16_bits_to_f32(words_b[t] >> 16));
            largest = max(largest, max(sums & 0x7FFFu, (sums >> 16) & 0x7FFFu));
            pairs[t] = code_pair(sums);
        }
        *(uint2 *) (codes + first) = make_uint2(pairs[0] | (pairs[1] << 16), pairs[2] | (pairs[3] << 16));
    } else {
        for (int64_t i = first; i < n && i < first + stride; i++) {
            const uint32_t sum = f32_to_bf16_bits(bf16_bits_to_f32(a[i]) + bf16_bits_to_f32(b[i]));
            codes[i] = (uint8_t) code_pair(sum);
            largest = max(largest, sum & 0x7FFFu);
        }
    }
    if (resolve) return;
    largest = __reduce_max_sync(0xffffffffu, largest);
    if ((threadIdx.x & 31) == 0 && largest != 0u) atomicMax(amax_out, largest);
}

__global__ void add_bf16_kernel(const uint16_t *a, const uint16_t *b, uint16_t *out, int64_t n, int stride) {
    int64_t first = ((int64_t) blockIdx.x * THREADS + threadIdx.x) * stride;
    if (first >= n) return;
    if (stride == VEC && first + VEC <= n) {
        uint4 raw_a = *(const uint4 *) (a + first);
        uint4 raw_b = *(const uint4 *) (b + first);
        uint32_t words_a[4] = {raw_a.x, raw_a.y, raw_a.z, raw_a.w};
        uint32_t words_b[4] = {raw_b.x, raw_b.y, raw_b.z, raw_b.w};
        uint32_t words[4];
        #pragma unroll
        for (int t = 0; t < 4; t++) {
            words[t] = pack_bf16x2(bf16_bits_to_f32(words_a[t] & 0xFFFFu) + bf16_bits_to_f32(words_b[t] & 0xFFFFu),
                                   bf16_bits_to_f32(words_a[t] >> 16) + bf16_bits_to_f32(words_b[t] >> 16));
        }
        *(uint4 *) (out + first) = make_uint4(words[0], words[1], words[2], words[3]);
        return;
    }
    for (int64_t i = first; i < n && i < first + stride; i++) {
        out[i] = (uint16_t) f32_to_bf16_bits(bf16_bits_to_f32(a[i]) + bf16_bits_to_f32(b[i]));
    }
}

// ---- column sums: partial[row_chunk][c] = sum, in row order, of in[r][c] over the chunk's rows, then the fixed
// tree of launch_column_reduce over the chunks. Every step adds in a fixed order, so the result does not depend on
// scheduling.
constexpr int COLUMN_SUM_ROWS_PER_CHUNK = 256;

inline int64_t column_sum_chunk_count(int64_t row_count) {
    return (row_count + COLUMN_SUM_ROWS_PER_CHUNK - 1) / COLUMN_SUM_ROWS_PER_CHUNK;
}

__device__ __forceinline__ float load_as_f32(const uint16_t *in, int64_t index) { return bf16_bits_to_f32(in[index]); }
__device__ __forceinline__ float load_as_f32(const float *in, int64_t index) { return in[index]; }

// One-dimensional grid of chunk_count * blocks_per_chunk blocks, blocks_per_chunk = ceil(column_count / THREADS).
template <class Element>
__global__ void column_sum_partial_kernel(const Element *in, int64_t row_count, int32_t column_count,
                                          int blocks_per_chunk, float *partial) {
    const int64_t chunk = blockIdx.x / blocks_per_chunk;
    const int column = (int) (blockIdx.x % blocks_per_chunk) * THREADS + threadIdx.x;
    if (column >= column_count) return;
    const int64_t row_begin = chunk * COLUMN_SUM_ROWS_PER_CHUNK;
    int64_t row_end = row_begin + COLUMN_SUM_ROWS_PER_CHUNK;
    if (row_end > row_count) row_end = row_count;
    float sum = 0.0f;
    for (int64_t row = row_begin; row < row_end; row++) sum += load_as_f32(in, row * column_count + column);
    partial[chunk * column_count + column] = sum;
}

template <class Element>
int launch_column_sum(spc_stream_t stream, const Element *in, int64_t row_count, int32_t column_count,
                      float *partial_scratch, float *out, int32_t round_to_bf16) {
    if (row_count <= 0 || column_count <= 0) return (int) cudaErrorInvalidValue;
    const int64_t chunk_count = column_sum_chunk_count(row_count);
    const int blocks_per_chunk = (column_count + THREADS - 1) / THREADS;
    column_sum_partial_kernel<Element><<<(unsigned) (chunk_count * blocks_per_chunk), THREADS, 0, stream>>>(
        in, row_count, column_count, blocks_per_chunk, partial_scratch);
    cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) return (int) error;
    return (int) launch_column_reduce(stream, partial_scratch, chunk_count, column_count, column_count, column_count,
                                      column_count, out, round_to_bf16 != 0);
}

// ---- Weight gradient of a narrow layer (few outputs, a bf16 head's output layer):
// partial[chunk][o][i] = sum, in row order, of grad_out[r][o] * in[r][i] over the chunk's rows, in float32 (a
// product of two bf16 values is exact there), then the fixed tree of launch_column_reduce over the chunks, one
// rounding to bf16 at the end. A thread owns one input column i and all outputs o; the threads of a block own
// neighbouring columns, so a block's loads of one row of `in` are one contiguous range, and every thread of a block
// reads the same out_width gradient values of the row.
constexpr int NARROW_OUT_WIDTH_MAX = 16;

__global__ void narrow_weight_gradient_partial_kernel(const uint16_t *in, const uint16_t *grad_out, int64_t row_count,
                                                      int32_t in_width, int32_t out_width, int blocks_per_chunk,
                                                      float *partial) {
    const int64_t chunk = blockIdx.x / blocks_per_chunk;
    const int column = (int) (blockIdx.x % blocks_per_chunk) * THREADS + threadIdx.x;
    if (column >= in_width) return;
    const int64_t row_begin = chunk * COLUMN_SUM_ROWS_PER_CHUNK;
    int64_t row_end = row_begin + COLUMN_SUM_ROWS_PER_CHUNK;
    if (row_end > row_count) row_end = row_count;
    float sums[NARROW_OUT_WIDTH_MAX];
    for (int out = 0; out < out_width; out++) sums[out] = 0.0f;
    for (int64_t row = row_begin; row < row_end; row++) {
        const float input = bf16_bits_to_f32(in[row * in_width + column]);
        for (int out = 0; out < out_width; out++) sums[out] += bf16_bits_to_f32(grad_out[row * out_width + out]) * input;
    }
    float *chunk_partial = partial + chunk * ((int64_t) out_width * in_width);
    for (int out = 0; out < out_width; out++) chunk_partial[(int64_t) out * in_width + column] = sums[out];
}

// ---- The backward pass of a bf16 head's output layer in one pass over the rows (spc_head_output_backward_bf16).
// A block owns one chunk of COLUMN_SUM_ROWS_PER_CHUNK rows and up to HEAD_OUTPUT_THREADS column pairs; a thread owns
// one pair (columns 2p, 2p + 1) and walks down the chunk's rows in order, so its weight sums are
// narrow_weight_gradient_partial_kernel's and the bias sums (thread o of the chunk's first block) those of
// column_sum_partial_kernel. The chunk's loss gradients, rounded to bf16, sit in shared memory for every thread.
// Rows are loaded HEAD_OUTPUT_ROWS_AHEAD at a time, so that many loads per thread are in flight.
constexpr int HEAD_OUTPUT_THREADS = 128;
constexpr int HEAD_OUTPUT_ROWS_AHEAD = 8;

// The two bf16 values at in[0] and in[1] (only in[0] when !pair) as floats; vector: one 4-byte load.
__device__ __forceinline__ void load_bf16_pair(const uint16_t *in, bool vector, bool pair, float &first, float &second) {
    if (vector) {
        const uint32_t word = *(const uint32_t *) in;
        first = bf16_bits_to_f32(word & 0xFFFFu);
        second = bf16_bits_to_f32(word >> 16);
    } else {
        first = bf16_bits_to_f32(in[0]);
        second = pair ? bf16_bits_to_f32(in[1]) : 0.0f;
    }
}

template <int OUT_MAX>
__global__ void __launch_bounds__(HEAD_OUTPUT_THREADS)
    head_output_backward_kernel(const uint16_t *in, int64_t in_row_stride, const uint16_t *weight, const float *grad_out,
                                int64_t row_count, int32_t in_width, int32_t out_width, int blocks_per_chunk,
                                bool vector, float *weight_partial, float *bias_partial, uint16_t *grad_in,
                                int64_t grad_in_row_stride) {
    __shared__ float gradient[COLUMN_SUM_ROWS_PER_CHUNK][OUT_MAX];
    const int64_t chunk = blockIdx.x / blocks_per_chunk;
    const int column = ((int) (blockIdx.x % blocks_per_chunk) * (int) blockDim.x + (int) threadIdx.x) * 2;
    const bool active = column < in_width;  // threads past the last pair still take part in the barrier
    const bool pair = column + 1 < in_width;
    const int64_t row_begin = chunk * COLUMN_SUM_ROWS_PER_CHUNK;
    const int rows = (int) (row_count - row_begin < COLUMN_SUM_ROWS_PER_CHUNK ? row_count - row_begin
                                                                               : COLUMN_SUM_ROWS_PER_CHUNK);
    const uint16_t *in_rows = in + row_begin * in_row_stride + column;
    uint16_t *grad_in_rows = grad_in + row_begin * grad_in_row_stride + column;

    // the first rows' loads go out before the staging below
    float ahead[HEAD_OUTPUT_ROWS_AHEAD][2];
    #pragma unroll
    for (int u = 0; u < HEAD_OUTPUT_ROWS_AHEAD; u++) {
        ahead[u][0] = ahead[u][1] = 0.0f;
        if (active && u < rows) load_bf16_pair(in_rows + u * in_row_stride, vector, pair, ahead[u][0], ahead[u][1]);
    }
    // the chunk's loss gradients rounded to bf16 (spc_f32_to_bf16's rounding), and this thread's weight columns
    for (int i = (int) threadIdx.x; i < rows * out_width; i += (int) blockDim.x) {
        gradient[i / out_width][i % out_width] = bf16_round(grad_out[row_begin * out_width + i]);
    }
    float w[OUT_MAX][2];
    #pragma unroll
    for (int o = 0; o < OUT_MAX; o++) {
        w[o][0] = w[o][1] = 0.0f;
        if (active && o < out_width) load_bf16_pair(weight + (int64_t) o * in_width + column, vector, pair, w[o][0], w[o][1]);
    }
    __syncthreads();
    if (blockIdx.x % blocks_per_chunk == 0 && (int) threadIdx.x < out_width) {
        float sum = 0.0f;
        for (int row = 0; row < rows; row++) sum += gradient[row][threadIdx.x];
        bias_partial[chunk * out_width + threadIdx.x] = sum;
    }
    if (!active) return;

    float sums[OUT_MAX][2];
    #pragma unroll
    for (int o = 0; o < OUT_MAX; o++) sums[o][0] = sums[o][1] = 0.0f;
    for (int first_row = 0; first_row < rows; first_row += HEAD_OUTPUT_ROWS_AHEAD) {
        float values[HEAD_OUTPUT_ROWS_AHEAD][2];
        #pragma unroll
        for (int u = 0; u < HEAD_OUTPUT_ROWS_AHEAD; u++) {
            values[u][0] = ahead[u][0];
            values[u][1] = ahead[u][1];
        }
        // the next rows' loads go out before this group's arithmetic
        #pragma unroll
        for (int u = 0; u < HEAD_OUTPUT_ROWS_AHEAD; u++) {
            const int row = first_row + HEAD_OUTPUT_ROWS_AHEAD + u;
            if (row < rows) load_bf16_pair(in_rows + row * in_row_stride, vector, pair, ahead[u][0], ahead[u][1]);
        }
        #pragma unroll
        for (int u = 0; u < HEAD_OUTPUT_ROWS_AHEAD; u++) {
            const int row = first_row + u;
            if (row >= rows) break;
            float sum0 = 0.0f, sum1 = 0.0f;
            #pragma unroll
            for (int o = 0; o < OUT_MAX; o++) {
                if (o < out_width) {
                    const float g = gradient[row][o];
                    sums[o][0] = fmaf(g, values[u][0], sums[o][0]);
                    sums[o][1] = fmaf(g, values[u][1], sums[o][1]);
                    sum0 = fmaf(g, w[o][0], sum0);
                    sum1 = fmaf(g, w[o][1], sum1);
                }
            }
            // the ReLU's mask from its output: a value that is not <= 0 passes (spc_relu_mask_bf16's rule)
            const uint32_t low = values[u][0] <= 0.0f ? 0u : f32_to_bf16_bits(sum0);
            const uint32_t high = values[u][1] <= 0.0f ? 0u : f32_to_bf16_bits(sum1);
            uint16_t *destination = grad_in_rows + row * grad_in_row_stride;
            if (vector) {
                *(uint32_t *) destination = low | (high << 16);
            } else {
                destination[0] = (uint16_t) low;
                if (pair) destination[1] = (uint16_t) high;
            }
        }
    }
    float *chunk_partial = weight_partial + chunk * ((int64_t) out_width * in_width) + column;
    #pragma unroll
    for (int o = 0; o < OUT_MAX; o++) {
        if (o < out_width) {
            chunk_partial[(int64_t) o * in_width] = sums[o][0];
            if (pair) chunk_partial[(int64_t) o * in_width + 1] = sums[o][1];
        }
    }
}

// Vectorized 4-column-per-thread (8-byte coalesced uint2 loads/stores) head output backward kernel for exact compile-
// time output widths (1 for critic, 12 for actor) when pointers and strides are 8-byte aligned and in_width % 4 == 0:
// halves global memory instructions and shared-memory gradient reads while preserving exact row-order sums.
constexpr int HEAD_OUTPUT_VEC4_THREADS = 64;

__device__ __forceinline__ void load_bf16_quad(const uint16_t *in, float dst[4]) {
    const uint2 raw = *(const uint2 *) in;
    dst[0] = bf16_bits_to_f32(raw.x & 0xFFFFu);
    dst[1] = bf16_bits_to_f32(raw.x >> 16);
    dst[2] = bf16_bits_to_f32(raw.y & 0xFFFFu);
    dst[3] = bf16_bits_to_f32(raw.y >> 16);
}

template <int OUT_W, int ROWS_AHEAD>
__global__ void __launch_bounds__(HEAD_OUTPUT_VEC4_THREADS)
    head_output_backward_vec4_kernel(const uint16_t *__restrict__ in, int64_t in_row_stride,
                                     const uint16_t *__restrict__ weight, const float *__restrict__ grad_out,
                                     int64_t row_count, int32_t in_width, int blocks_per_chunk,
                                     float *__restrict__ weight_partial, float *__restrict__ bias_partial,
                                     uint16_t *__restrict__ grad_in, int64_t grad_in_row_stride) {
    __shared__ float gradient[COLUMN_SUM_ROWS_PER_CHUNK][OUT_W];
    const int64_t chunk = blockIdx.x / blocks_per_chunk;
    const int column = ((int) (blockIdx.x % blocks_per_chunk) * (int) blockDim.x + (int) threadIdx.x) * 4;
    const bool active = column < in_width;
    const int64_t row_begin = chunk * COLUMN_SUM_ROWS_PER_CHUNK;
    const int rows = (int) (row_count - row_begin < COLUMN_SUM_ROWS_PER_CHUNK ? row_count - row_begin
                                                                               : COLUMN_SUM_ROWS_PER_CHUNK);
    const uint16_t *in_rows = in + row_begin * in_row_stride + column;
    uint16_t *grad_in_rows = grad_in + row_begin * grad_in_row_stride + column;

    float ahead[ROWS_AHEAD][4];
    #pragma unroll
    for (int u = 0; u < ROWS_AHEAD; u++) {
        #pragma unroll
        for (int k = 0; k < 4; k++) ahead[u][k] = 0.0f;
        if (active && u < rows) load_bf16_quad(in_rows + u * in_row_stride, ahead[u]);
    }
    for (int i = (int) threadIdx.x; i < rows * OUT_W; i += (int) blockDim.x) {
        gradient[i / OUT_W][i % OUT_W] = bf16_round(grad_out[row_begin * OUT_W + i]);
    }
    float w[OUT_W][4];
    #pragma unroll
    for (int o = 0; o < OUT_W; o++) {
        #pragma unroll
        for (int k = 0; k < 4; k++) w[o][k] = 0.0f;
        if (active) load_bf16_quad(weight + (int64_t) o * in_width + column, w[o]);
    }
    __syncthreads();
    if (blockIdx.x % blocks_per_chunk == 0 && (int) threadIdx.x < OUT_W) {
        float sum = 0.0f;
        for (int row = 0; row < rows; row++) sum += gradient[row][threadIdx.x];
        bias_partial[chunk * OUT_W + threadIdx.x] = sum;
    }
    if (!active) return;

    float sums[OUT_W][4];
    #pragma unroll
    for (int o = 0; o < OUT_W; o++)
        #pragma unroll
        for (int k = 0; k < 4; k++) sums[o][k] = 0.0f;
    for (int first_row = 0; first_row < rows; first_row += ROWS_AHEAD) {
        float values[ROWS_AHEAD][4];
        #pragma unroll
        for (int u = 0; u < ROWS_AHEAD; u++)
            #pragma unroll
            for (int k = 0; k < 4; k++) values[u][k] = ahead[u][k];
        #pragma unroll
        for (int u = 0; u < ROWS_AHEAD; u++) {
            const int row = first_row + ROWS_AHEAD + u;
            if (row < rows) load_bf16_quad(in_rows + row * in_row_stride, ahead[u]);
        }
        #pragma unroll
        for (int u = 0; u < ROWS_AHEAD; u++) {
            const int row = first_row + u;
            if (row >= rows) break;
            float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int o = 0; o < OUT_W; o++) {
                const float g = gradient[row][o];
                #pragma unroll
                for (int k = 0; k < 4; k++) {
                    sums[o][k] = fmaf(g, values[u][k], sums[o][k]);
                    sum[k] = fmaf(g, w[o][k], sum[k]);
                }
            }
            const uint32_t b0 = values[u][0] <= 0.0f ? 0u : f32_to_bf16_bits(sum[0]);
            const uint32_t b1 = values[u][1] <= 0.0f ? 0u : f32_to_bf16_bits(sum[1]);
            const uint32_t b2 = values[u][2] <= 0.0f ? 0u : f32_to_bf16_bits(sum[2]);
            const uint32_t b3 = values[u][3] <= 0.0f ? 0u : f32_to_bf16_bits(sum[3]);
            *(uint2 *) (grad_in_rows + row * grad_in_row_stride) = make_uint2(b0 | (b1 << 16), b2 | (b3 << 16));
        }
    }
    float *chunk_partial = weight_partial + chunk * ((int64_t) OUT_W * in_width) + column;
    #pragma unroll
    for (int o = 0; o < OUT_W; o++) {
        *(float4 *) (chunk_partial + (int64_t) o * in_width) =
            make_float4(sums[o][0], sums[o][1], sums[o][2], sums[o][3]);
    }
}

// ---- GELU backward fused with the bias gradient of the layer in front of the GELU
//
// grad_in[r][c] = bf16(g * gelu'(pre[r][c])) with g = grad_out[r][c] (bf16) or bf16(grad_out[r][c]) (float32), and
// partial[chunk][c] = sum, in row order, of the rounded grad_in[r][c] over the chunk's rows: the values a separate
// column sum over grad_in would read, without the second pass over the memory. A thread owns 8 neighbouring
// columns (one 16-byte piece of a row) and walks down its chunk's rows; the threads of a block own neighbouring
// pieces, so a block's loads of one row are one contiguous range. column_count is a multiple of 8.

__device__ __forceinline__ void load_gradient_piece(const uint16_t *grad, float values[VEC]) {
    uint4 raw = *(const uint4 *) grad;
    uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
    #pragma unroll
    for (int t = 0; t < 4; t++) {
        values[t * 2] = bf16_bits_to_f32(words[t] & 0xFFFFu);
        values[t * 2 + 1] = bf16_bits_to_f32(words[t] >> 16);
    }
}
__device__ __forceinline__ void load_gradient_piece(const float *grad, float values[VEC]) {
    float4 low = *(const float4 *) grad;
    float4 high = *(const float4 *) (grad + 4);
    const float raw[VEC] = {low.x, low.y, low.z, low.w, high.x, high.y, high.z, high.w};
    #pragma unroll
    for (int i = 0; i < VEC; i++) values[i] = bf16_round(raw[i]);
}

template <class Gradient>
__global__ void gelu_backward_bias_kernel(const Gradient *grad_out, const uint16_t *pre_activation, uint16_t *grad_in,
                                          int64_t row_count, int32_t column_count, int blocks_per_chunk,
                                          float *partial) {
    const int64_t chunk = blockIdx.x / blocks_per_chunk;
    const int column = ((int) (blockIdx.x % blocks_per_chunk) * (int) blockDim.x + (int) threadIdx.x) * VEC;
    if (column >= column_count) return;
    const int64_t row_begin = chunk * COLUMN_SUM_ROWS_PER_CHUNK;
    int64_t row_end = row_begin + COLUMN_SUM_ROWS_PER_CHUNK;
    if (row_end > row_count) row_end = row_count;
    float sums[VEC];
    #pragma unroll
    for (int i = 0; i < VEC; i++) sums[i] = 0.0f;
    for (int64_t row = row_begin; row < row_end; row++) {
        const int64_t first = row * column_count + column;
        float grads[VEC];
        load_gradient_piece(grad_out + first, grads);
        uint4 raw_pre = *(const uint4 *) (pre_activation + first);
        uint32_t pre_words[4] = {raw_pre.x, raw_pre.y, raw_pre.z, raw_pre.w};
        uint32_t out_words[4];
        #pragma unroll
        for (int t = 0; t < 4; t++) {
            out_words[t] = pack_bf16x2(gelu_grad_f32(grads[t * 2], bf16_bits_to_f32(pre_words[t] & 0xFFFFu)),
                                       gelu_grad_f32(grads[t * 2 + 1], bf16_bits_to_f32(pre_words[t] >> 16)));
            sums[t * 2] += bf16_bits_to_f32(out_words[t] & 0xFFFFu);
            sums[t * 2 + 1] += bf16_bits_to_f32(out_words[t] >> 16);
        }
        *(uint4 *) (grad_in + first) = make_uint4(out_words[0], out_words[1], out_words[2], out_words[3]);
    }
    float *destination = partial + chunk * column_count + column;
    *(float4 *) destination = make_float4(sums[0], sums[1], sums[2], sums[3]);
    *(float4 *) (destination + 4) = make_float4(sums[4], sums[5], sums[6], sums[7]);
}

template <class Gradient>
int launch_gelu_backward_bias(spc_stream_t stream, const Gradient *grad_out, const uint16_t *pre_activation,
                              uint16_t *grad_in, int64_t row_count, int32_t column_count, float *partial_scratch,
                              float *column_sum_out) {
    if (row_count <= 0 || column_count <= 0 || column_count % VEC != 0 || !is_aligned16_host(grad_out) ||
        !is_aligned16_host(pre_activation) || !is_aligned16_host(grad_in) || !is_aligned16_host(partial_scratch)) {
        return (int) cudaErrorInvalidValue;
    }
    const int piece_count = column_count / VEC;
    const int threads = piece_count >= THREADS ? THREADS : (piece_count + 31) / 32 * 32;
    const int blocks_per_chunk = (piece_count + threads - 1) / threads;
    const int64_t chunk_count = column_sum_chunk_count(row_count);
    gelu_backward_bias_kernel<Gradient><<<(unsigned) (chunk_count * blocks_per_chunk), threads, 0, stream>>>(
        grad_out, pre_activation, grad_in, row_count, column_count, blocks_per_chunk, partial_scratch);
    cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) return (int) error;
    return (int) launch_column_reduce(stream, partial_scratch, chunk_count, column_count, column_count, column_count,
                                      column_count, column_sum_out, true);
}

// All working copies of one slot encoder in one launch: thread i handles element i of w2 and, where i is in
// range, of the padded w1 and of the two biases.
__global__ void refresh_slot_encoder_kernel(const float *w1, const float *b1, const float *w2, const float *b2,
                                            int32_t width, int32_t feature_count, int32_t feature_pad,
                                            uint16_t *w1_padded_out, float *b1_out, uint16_t *w2_out,
                                            uint16_t *w2_chunked_out, float *b2_out) {
    int64_t i = (int64_t) blockIdx.x * THREADS + threadIdx.x;
    if (i >= (int64_t) width * width) return;
    int out_index = (int) (i / width), in_index = (int) (i % width);
    uint16_t bits = (uint16_t) f32_to_bf16_bits(w2[i]);
    w2_out[i] = bits;
    w2_chunked_out[((int64_t) (in_index / 32) * width + out_index) * 32 + in_index % 32] = bits;
    if (i < (int64_t) width * feature_pad) {
        int64_t row = i / feature_pad;
        int feature = (int) (i % feature_pad);
        w1_padded_out[i] = feature < feature_count ? (uint16_t) f32_to_bf16_bits(w1[row * feature_count + feature]) : (uint16_t) 0;
    }
    if (i < width) {
        b1_out[i] = bf16_round(b1[i]);
        b2_out[i] = bf16_round(b2[i]);
    }
}

// out = bf16(in)
__global__ void f32_to_bf16_kernel(const float *in, uint16_t *out, int64_t n) {
    int64_t i = (int64_t) blockIdx.x * THREADS + threadIdx.x;
    if (i < n) out[i] = (uint16_t) f32_to_bf16_bits(in[i]);
}

// weight_out = bf16(weight), bias_out = bf16(bias) in one launch
__global__ void cast_linear_bf16_kernel(const float *weight, const float *bias, int64_t weight_count,
                                        int32_t bias_count, uint16_t *weight_out, uint16_t *bias_out) {
    int64_t i = (int64_t) blockIdx.x * THREADS + threadIdx.x;
    if (i < weight_count) weight_out[i] = (uint16_t) f32_to_bf16_bits(weight[i]);
    if (i < bias_count) bias_out[i] = (uint16_t) f32_to_bf16_bits(bias[i]);
}

// out[c][r] = bf16(in[r][c]), one thread per value (the loads coalesced): a weight's bf16 copy, transposed
__global__ void cast_bf16_transposed_kernel(const float *in, int32_t rows, int32_t columns, uint16_t *out) {
    const int64_t i = (int64_t) blockIdx.x * THREADS + threadIdx.x;
    if (i >= (int64_t) rows * columns) return;
    const int64_t row = i / columns, column = i % columns;
    out[column * rows + row] = (uint16_t) f32_to_bf16_bits(in[i]);
}

// A float32 value as the exact sum of three bf16 values: high = bf16(value), middle = bf16(value - high), low =
// value - high - middle. Both subtractions are exact (each remainder is at most half a step of the piece before it
// and a multiple of the value's last bit), and the last remainder has at most 8 significant bits, so it is a bf16
// value itself. The few values at the top of the range that round up to infinity take the largest bf16 value as
// their high piece instead (the remainder is then just as small). Exact for every finite value of magnitude at
// least 2^-103 (1e-31); below that the low piece is a bf16 subnormal or is rounded, an error below 2^-133. A value
// that is not finite goes to the high piece alone.
__global__ void split_f32_bf16x3_kernel(const float *values, uint16_t *high_out, uint16_t *middle_out,
                                        uint16_t *low_out, int64_t n) {
    int64_t i = (int64_t) blockIdx.x * THREADS + threadIdx.x;
    if (i >= n) return;
    const float value = values[i];
    float high = bf16_round(value);
    if (isfinite(value) && !isfinite(high)) high = copysignf(bf16_bits_to_f32(0x7F7Fu), value);
    float middle = 0.0f, low = 0.0f;
    if (isfinite(high)) {
        const float rest = value - high;
        middle = bf16_round(rest);
        low = rest - middle;
    }
    high_out[i] = (uint16_t) f32_to_bf16_bits(high);
    middle_out[i] = (uint16_t) f32_to_bf16_bits(middle);
    low_out[i] = (uint16_t) f32_to_bf16_bits(low);
}

// spc_gather_columns_bf16: one thread per value of out ([row_count][pad])
__global__ void gather_columns_bf16_kernel(const uint16_t *rows, const float *rows_f32, const int32_t *row_index,
                                           int64_t row_stride, int32_t column, int32_t count, int32_t pad,
                                           uint16_t *out, int64_t n) {
    int64_t i = (int64_t) blockIdx.x * THREADS + threadIdx.x;
    if (i >= n) return;
    const int64_t batch_row = i / pad;
    const int32_t c = (int32_t) (i % pad);
    float value = 0.0f;
    if (c < count) {
        const int64_t row = row_index != nullptr ? (int64_t) row_index[batch_row] : batch_row;
        const int64_t at = row * row_stride + column + c;
        value = rows_f32 != nullptr ? rows_f32[at] : f16_bits_to_f32(rows[at]);
    }
    out[i] = (uint16_t) f32_to_bf16_bits(value);
}

// spc_add_inputs_product_relu_bf16: one thread per hidden value ([row_count][width])
__global__ void add_inputs_product_relu_bf16_kernel(uint16_t *hidden, int64_t hidden_stride, int32_t width,
                                                    const uint16_t *inputs, const uint16_t *weight, int32_t pad,
                                                    int64_t n) {
    int64_t i = (int64_t) blockIdx.x * THREADS + threadIdx.x;
    if (i >= n) return;
    const int64_t row = i / width;
    const int32_t j = (int32_t) (i % width);
    const uint16_t *x = inputs + row * pad;
    const uint16_t *w = weight + (int64_t) j * pad;
    float sum = 0.0f;
    for (int32_t k = 0; k < pad; ++k) sum = fmaf(bf16_bits_to_f32(x[k]), bf16_bits_to_f32(w[k]), sum);
    uint16_t *value = hidden + row * hidden_stride + j;
    *value = (uint16_t) f32_to_bf16_bits(fmaxf(bf16_bits_to_f32(*value) + sum, 0.0f));
}

}  // namespace

extern "C" {

int spc_split_f32_bf16x3(spc_stream_t stream, const float *values, uint16_t *high_out, uint16_t *middle_out,
                         uint16_t *low_out, int64_t n) {
    if (n <= 0) return (int) cudaErrorInvalidValue;
    split_f32_bf16x3_kernel<<<grid_for(n), THREADS, 0, stream>>>(values, high_out, middle_out, low_out, n);
    return (int) cudaGetLastError();
}

int spc_refresh_slot_encoder_weights(spc_stream_t stream, const float *w1, const float *b1, const float *w2,
                                     const float *b2, int32_t width, int32_t feature_count, int32_t feature_pad,
                                     uint16_t *w1_padded_out, float *b1_out, uint16_t *w2_out,
                                     uint16_t *w2_chunked_out, float *b2_out) {
    if (width <= 0 || feature_pad > width) return (int) cudaErrorInvalidValue;
    refresh_slot_encoder_kernel<<<grid_for((int64_t) width * width), THREADS, 0, stream>>>(
        w1, b1, w2, b2, width, feature_count, feature_pad, w1_padded_out, b1_out, w2_out, w2_chunked_out, b2_out);
    return (int) cudaGetLastError();
}

int spc_cast_linear_bf16(spc_stream_t stream, const float *weight, const float *bias, int64_t weight_count,
                         int32_t bias_count, uint16_t *weight_out, uint16_t *bias_out) {
    if (weight_count < bias_count) return (int) cudaErrorInvalidValue;
    cast_linear_bf16_kernel<<<grid_for(weight_count), THREADS, 0, stream>>>(weight, bias, weight_count, bias_count,
                                                                            weight_out, bias_out);
    return (int) cudaGetLastError();
}

int spc_cast_bf16_transposed(spc_stream_t stream, const float *in, int32_t rows, int32_t columns, uint16_t *out) {
    if (rows <= 0 || columns <= 0) return (int) cudaErrorInvalidValue;
    cast_bf16_transposed_kernel<<<grid_for((int64_t) rows * columns), THREADS, 0, stream>>>(in, rows, columns, out);
    return (int) cudaGetLastError();
}

int spc_gelu_bf16(spc_stream_t stream, const uint16_t *in, uint16_t *out, int64_t n) {
    SPC_LAUNCH_VECTOR(gelu_bf16_kernel, n, is_aligned16_host(in) && is_aligned16_host(out), in, out);
}

int spc_gelu_backward_bf16(spc_stream_t stream, const uint16_t *grad_out, const uint16_t *pre_activation,
                           uint16_t *grad_in, int64_t n) {
    SPC_LAUNCH_VECTOR(gelu_backward_bf16_kernel, n,
                      is_aligned16_host(grad_out) && is_aligned16_host(pre_activation) && is_aligned16_host(grad_in),
                      grad_out, pre_activation, grad_in);
}

int spc_gelu_bf16_to_f32(spc_stream_t stream, const uint16_t *in, float *out, int64_t n) {
    SPC_LAUNCH_VECTOR(gelu_bf16_to_f32_kernel, n, is_aligned16_host(in) && is_aligned16_host(out), in, out);
}

int spc_gelu_backward_from_f32(spc_stream_t stream, const float *grad_out, const uint16_t *pre_activation,
                               uint16_t *grad_in, int64_t n) {
    SPC_LAUNCH_VECTOR(gelu_backward_from_f32_kernel, n,
                      is_aligned16_host(grad_out) && is_aligned16_host(pre_activation) && is_aligned16_host(grad_in),
                      grad_out, pre_activation, grad_in);
}

int spc_relu_backward_f32(spc_stream_t stream, float *grad, const float *activation, int64_t n) {
    SPC_LAUNCH_ELEMENTWISE(relu_backward_f32_kernel, n, grad, activation);
}

// Launches a kernel with one thread per mask byte of a [row_count][column_count] matrix.
#define SPC_LAUNCH_MASK_BYTES(kernel, ...)                                                                \
    do {                                                                                                  \
        const int32_t bytes_per_row = (int32_t) (spc_relu_mask_row_bits(column_count) / MASK_BYTE_BITS);   \
        kernel<<<grid_for(row_count * bytes_per_row), THREADS, 0, stream>>>(__VA_ARGS__);                 \
        return (int) cudaGetLastError();                                                                  \
    } while (0)

int spc_relu_mask_bf16(spc_stream_t stream, const uint16_t *activation, int64_t row_count, int32_t column_count,
                       uint8_t *mask_out) {
    if (!relu_mask_shape_ok(row_count, column_count, mask_out) || mask_out == nullptr) return (int) cudaErrorInvalidValue;
    const bool vector = column_count % 8 == 0 && is_aligned16_host(activation);
    SPC_LAUNCH_MASK_BYTES(relu_mask_cast_kernel, activation, row_count, column_count, bytes_per_row, vector,
                          (float *) nullptr, mask_out);
}

int spc_bf16_to_f32(spc_stream_t stream, const uint16_t *activation, int64_t row_count, int32_t column_count,
                    float *out, uint8_t *mask_out) {
    if (!relu_mask_shape_ok(row_count, column_count, mask_out) || out == nullptr) return (int) cudaErrorInvalidValue;
    const bool vector = column_count % 8 == 0 && is_aligned16_host(activation) && is_aligned16_host(out);
    SPC_LAUNCH_MASK_BYTES(relu_mask_cast_kernel, activation, row_count, column_count, bytes_per_row, vector, out,
                          mask_out);
}

int spc_relu_backward_from_f32(spc_stream_t stream, const float *grad_out, const uint8_t *mask, int64_t row_count,
                               int32_t column_count, uint16_t *grad_in) {
    if (!relu_mask_shape_ok(row_count, column_count, mask) || mask == nullptr) return (int) cudaErrorInvalidValue;
    const bool vector = column_count % 8 == 0 && is_aligned16_host(grad_out) && is_aligned16_host(grad_in);
    SPC_LAUNCH_MASK_BYTES(relu_backward_from_f32_kernel, grad_out, mask, row_count, column_count, bytes_per_row,
                          vector, grad_in);
}

int spc_f32_to_bf16(spc_stream_t stream, const float *in, uint16_t *out, int64_t n) {
    SPC_LAUNCH_ELEMENTWISE(f32_to_bf16_kernel, n, in, out);
}

int spc_accumulate_bf16(spc_stream_t stream, const uint16_t *in, float *out, int64_t n) {
    SPC_LAUNCH_VECTOR(accumulate_bf16_kernel, n, is_aligned16_host(in) && is_aligned16_host(out), in, out);
}

int spc_gather_columns_bf16(spc_stream_t stream, const uint16_t *rows, const float *rows_f32, const int32_t *row_index,
                            int64_t row_stride, int32_t column, int32_t count, int32_t pad, int64_t row_count,
                            uint16_t *out) {
    if (count < 0 || pad <= 0 || count > pad || (rows == nullptr && rows_f32 == nullptr) || out == nullptr ||
        row_count < 0) {
        return (int) cudaErrorInvalidValue;
    }
    SPC_LAUNCH_ELEMENTWISE(gather_columns_bf16_kernel, row_count * pad, rows, rows_f32, row_index, row_stride, column,
                           count, pad, out);
}

int spc_add_inputs_product_relu_bf16(spc_stream_t stream, uint16_t *hidden, int64_t hidden_stride, int32_t width,
                                     const uint16_t *inputs, const uint16_t *weight, int32_t pad, int64_t row_count) {
    if (width <= 0 || pad <= 0 || hidden_stride < width || hidden == nullptr || inputs == nullptr ||
        weight == nullptr || row_count < 0) {
        return (int) cudaErrorInvalidValue;
    }
    SPC_LAUNCH_ELEMENTWISE(add_inputs_product_relu_bf16_kernel, row_count * width, hidden, hidden_stride, width, inputs,
                           weight, pad);
}

int spc_add_bf16(spc_stream_t stream, const uint16_t *a, const uint16_t *b, uint16_t *out, int64_t n) {
    SPC_LAUNCH_VECTOR(add_bf16_kernel, n, is_aligned16_host(a) && is_aligned16_host(b) && is_aligned16_host(out), a, b,
                      out);
}

int spc_add_bf16_with_amax(spc_stream_t stream, const uint16_t *a, const uint16_t *b, uint16_t *out, int64_t n,
                           uint32_t *amax_out) {
    if (amax_out == nullptr) return (int) cudaErrorInvalidValue;
    SPC_LAUNCH_VECTOR(add_bf16_amax_kernel, n, is_aligned16_host(a) && is_aligned16_host(b) && is_aligned16_host(out),
                      a, b, out, amax_out);
}

int spc_add_bf16_to_codes(spc_stream_t stream, const uint16_t *a, const uint16_t *b, int64_t n, int32_t format,
                          uint8_t *codes, int32_t *shift, uint32_t *amax_out) {
    if (amax_out == nullptr || codes == nullptr || shift == nullptr || (format != SPC_FP8_E4M3 && format != SPC_FP8_E5M2)) {
        return (int) cudaErrorInvalidValue;
    }
    if (n <= 0) return (int) cudaSuccess;
    // 8 values per thread need 16-byte aligned sums and 8-byte aligned codes
    const int stride = is_aligned16_host(a) && is_aligned16_host(b) && ((uintptr_t) codes & 7u) == 0 ? VEC : 1;
    for (int resolve = 0; resolve < 2; ++resolve) {
        add_bf16_codes_kernel<<<grid_for((n + stride - 1) / stride), THREADS, 0, stream>>>(a, b, format, codes, shift,
                                                                                         resolve, amax_out, n, stride);
    }
    return (int) cudaGetLastError();
}

int64_t spc_column_sum_partial_rows(int64_t row_count) {
    const int64_t chunk_count = column_sum_chunk_count(row_count);
    return chunk_count + column_reduce_scratch_rows(chunk_count);
}

int spc_gelu_backward_bias_bf16(spc_stream_t stream, const uint16_t *grad_out, const uint16_t *pre_activation,
                                uint16_t *grad_in, int64_t row_count, int32_t column_count, float *partial_scratch,
                                float *column_sum_out) {
    return launch_gelu_backward_bias(stream, grad_out, pre_activation, grad_in, row_count, column_count,
                                     partial_scratch, column_sum_out);
}

int spc_gelu_backward_bias_from_f32(spc_stream_t stream, const float *grad_out, const uint16_t *pre_activation,
                                    uint16_t *grad_in, int64_t row_count, int32_t column_count,
                                    float *partial_scratch, float *column_sum_out) {
    return launch_gelu_backward_bias(stream, grad_out, pre_activation, grad_in, row_count, column_count,
                                     partial_scratch, column_sum_out);
}

int spc_narrow_weight_gradient_bf16(spc_stream_t stream, const uint16_t *in, const uint16_t *grad_out,
                                    int64_t row_count, int32_t in_width, int32_t out_width, float *partial_scratch,
                                    float *grad_weight) {
    if (row_count <= 0 || in_width <= 0 || out_width <= 0 || out_width > NARROW_OUT_WIDTH_MAX) {
        return (int) cudaErrorInvalidValue;
    }
    const int64_t chunk_count = column_sum_chunk_count(row_count);
    const int blocks_per_chunk = (in_width + THREADS - 1) / THREADS;
    const int weight_count = out_width * in_width;
    narrow_weight_gradient_partial_kernel<<<(unsigned) (chunk_count * blocks_per_chunk), THREADS, 0, stream>>>(
        in, grad_out, row_count, in_width, out_width, blocks_per_chunk, partial_scratch);
    cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) return (int) error;
    return (int) launch_column_reduce(stream, partial_scratch, chunk_count, weight_count, weight_count, weight_count,
                                      weight_count, grad_weight, true);
}

int spc_head_output_backward_bf16(spc_stream_t stream, const uint16_t *in, const uint16_t *weight,
                                  const float *grad_out, int64_t row_count, int32_t in_width, int32_t out_width,
                                  float *partial_scratch, float *grad_weight, float *grad_bias, uint16_t *grad_in) {
    return spc_head_output_backward_bf16_strided(stream, in, in_width, weight, grad_out, row_count, in_width, out_width,
                                                 partial_scratch, grad_weight, grad_bias, grad_in, in_width);
}

int spc_head_output_backward_bf16_strided(spc_stream_t stream, const uint16_t *in, int64_t in_row_stride,
                                          const uint16_t *weight, const float *grad_out, int64_t row_count,
                                          int32_t in_width, int32_t out_width, float *partial_scratch,
                                          float *grad_weight, float *grad_bias, uint16_t *grad_in,
                                          int64_t grad_in_row_stride) {
    if (row_count <= 0 || in_width <= 0 || out_width <= 0 || out_width > NARROW_OUT_WIDTH_MAX ||
        in_row_stride < in_width || grad_in_row_stride < in_width) {
        return (int) cudaErrorInvalidValue;
    }
    const int64_t chunk_count = column_sum_chunk_count(row_count);
    const int weight_count = out_width * in_width;
    const auto aligned4 = [](const void *pointer) { return ((uintptr_t) pointer & 3u) == 0; };
    const auto aligned8 = [](const void *pointer) { return ((uintptr_t) pointer & 7u) == 0; };
    float *weight_partial = partial_scratch;
    float *bias_partial = partial_scratch + spc_column_sum_partial_rows(row_count) * weight_count;
    const bool vec4_ok = (out_width == 1 || out_width == 12) && in_width % 4 == 0 && in_row_stride % 4 == 0 &&
                         grad_in_row_stride % 4 == 0 && aligned8(in) && aligned8(weight) && aligned8(grad_in) &&
                         ((uintptr_t) weight_partial & 15u) == 0;
    if (vec4_ok) {
        const int quad_count = in_width / 4;
        const int threads =
            quad_count >= HEAD_OUTPUT_VEC4_THREADS ? HEAD_OUTPUT_VEC4_THREADS : (quad_count + 31) / 32 * 32;
        const int blocks_per_chunk = (quad_count + threads - 1) / threads;
        const unsigned blocks = (unsigned) (chunk_count * blocks_per_chunk);
        if (out_width == 1) {
            head_output_backward_vec4_kernel<1, 8><<<blocks, threads, 0, stream>>>(
                in, in_row_stride, weight, grad_out, row_count, in_width, blocks_per_chunk, weight_partial,
                bias_partial, grad_in, grad_in_row_stride);
        } else {
            head_output_backward_vec4_kernel<12, 4><<<blocks, threads, 0, stream>>>(
                in, in_row_stride, weight, grad_out, row_count, in_width, blocks_per_chunk, weight_partial,
                bias_partial, grad_in, grad_in_row_stride);
        }
    } else {
        const int pair_count = (in_width + 1) / 2;
        const int threads = pair_count >= HEAD_OUTPUT_THREADS ? HEAD_OUTPUT_THREADS : (pair_count + 31) / 32 * 32;
        const int blocks_per_chunk = (pair_count + threads - 1) / threads;
        // one 4-byte load or store per column pair: every row's pairs must then start at a multiple of 4 bytes
        const bool vector = in_width % 2 == 0 && in_row_stride % 2 == 0 && grad_in_row_stride % 2 == 0 &&
                            aligned4(in) && aligned4(weight) && aligned4(grad_in);
        const unsigned blocks = (unsigned) (chunk_count * blocks_per_chunk);
        if (out_width == 1) {
            head_output_backward_kernel<1><<<blocks, threads, 0, stream>>>(
                in, in_row_stride, weight, grad_out, row_count, in_width, out_width, blocks_per_chunk, vector,
                weight_partial, bias_partial, grad_in, grad_in_row_stride);
        } else {
            head_output_backward_kernel<NARROW_OUT_WIDTH_MAX><<<blocks, threads, 0, stream>>>(
                in, in_row_stride, weight, grad_out, row_count, in_width, out_width, blocks_per_chunk, vector,
                weight_partial, bias_partial, grad_in, grad_in_row_stride);
        }
    }
    cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) return (int) error;
    const ColumnReduceSpec specs[2] = {
        {weight_partial, chunk_count, weight_count, weight_count, weight_count, weight_count, grad_weight, true},
        {bias_partial, chunk_count, out_width, out_width, out_width, out_width, grad_bias, true},
    };
    return (int) launch_column_reduce_batch(stream, specs, 2);
}

int spc_column_sum_bf16(spc_stream_t stream, const uint16_t *in, int64_t row_count, int32_t column_count,
                        float *partial_scratch, float *out, int32_t round_to_bf16) {
    return launch_column_sum(stream, in, row_count, column_count, partial_scratch, out, round_to_bf16);
}

int spc_column_sum_f32(spc_stream_t stream, const float *in, int64_t row_count, int32_t column_count,
                       float *partial_scratch, float *out) {
    return launch_column_sum(stream, in, row_count, column_count, partial_scratch, out, 0);
}

}  // extern "C"
