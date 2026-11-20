// Element-wise kernels of the dense layers and the weight-layout conversions (interface in gpu_api.h).
//
// Numerics follow PyTorch's CUDA kernels for bfloat16 tensors: compute in float32, round once.
//   GELU forward   x * 0.5 * (1 + erf(x * sqrt(1/2)))                       (ActivationGeluKernel.cu, "none")
//   GELU backward  dy * (cdf + x * pdf), cdf = (1 + erf(x * sqrt(1/2))) * 0.5,
//                  pdf = exp(-0.5 * x * x) * (2/sqrt(pi) * sqrt(1/2) * 0.5)
#include "gpu/kernels/kernel_common.cuh"

namespace {

constexpr int THREADS = 256;

inline int grid_for(int64_t n) { return (int) ((n + THREADS - 1) / THREADS); }

constexpr float SQRT_HALF = 0.70710678118654752440f;
constexpr float GELU_PDF_SCALE = (float) (1.12837916709551257390 * 0.70710678118654752440 * 0.5);

// Launches kernel(args..., n) with one thread per element.
#define SPC_LAUNCH_ELEMENTWISE(kernel, n, ...)                               \
    do {                                                                     \
        if ((n) > 0) kernel<<<grid_for(n), THREADS, 0, stream>>>(__VA_ARGS__, n); \
        return (int) cudaGetLastError();                                     \
    } while (0)

__global__ void gelu_bf16_kernel(const uint16_t *in, uint16_t *out, int64_t n) {
    int64_t i = (int64_t) blockIdx.x * THREADS + threadIdx.x;
    if (i >= n) return;
    float x = bf16_bits_to_f32(in[i]);
    out[i] = (uint16_t) f32_to_bf16_bits(x * 0.5f * (1.0f + erff(x * SQRT_HALF)));
}

__global__ void gelu_backward_bf16_kernel(const uint16_t *grad_out, const uint16_t *pre_activation,
                                          uint16_t *grad_in, int64_t n) {
    int64_t i = (int64_t) blockIdx.x * THREADS + threadIdx.x;
    if (i >= n) return;
    float x = bf16_bits_to_f32(pre_activation[i]);
    float dy = bf16_bits_to_f32(grad_out[i]);
    float cdf = (1.0f + erff(x * SQRT_HALF)) * 0.5f;
    float pdf = expf(-0.5f * x * x) * GELU_PDF_SCALE;
    grad_in[i] = (uint16_t) f32_to_bf16_bits(dy * (cdf + x * pdf));
}

template <class Element>
__global__ void fill_rows_kernel(const Element *row_values, int32_t column_count, Element *out, int64_t n) {
    int64_t i = (int64_t) blockIdx.x * THREADS + threadIdx.x;
    if (i >= n) return;
    out[i] = row_values[i % column_count];
}

__global__ void cast_bf16_to_f32_kernel(const uint16_t *in, float *out, int64_t n) {
    int64_t i = (int64_t) blockIdx.x * THREADS + threadIdx.x;
    if (i < n) out[i] = bf16_bits_to_f32(in[i]);
}

__global__ void cast_f32_to_bf16_kernel(const float *in, uint16_t *out, int64_t n) {
    int64_t i = (int64_t) blockIdx.x * THREADS + threadIdx.x;
    if (i < n) out[i] = (uint16_t) f32_to_bf16_bits(in[i]);
}

__global__ void round_f32_to_bf16_values_kernel(const float *in, float *out, int64_t n) {
    int64_t i = (int64_t) blockIdx.x * THREADS + threadIdx.x;
    if (i < n) out[i] = bf16_round(in[i]);
}

__global__ void relu_f32_kernel(float *values, int64_t n) {
    int64_t i = (int64_t) blockIdx.x * THREADS + threadIdx.x;
    if (i < n) values[i] = fmaxf(values[i], 0.0f);
}

__global__ void relu_backward_f32_kernel(float *grad, const float *activation, int64_t n) {
    int64_t i = (int64_t) blockIdx.x * THREADS + threadIdx.x;
    if (i < n) grad[i] = activation[i] > 0.0f ? grad[i] : 0.0f;
}

__global__ void accumulate_bf16_kernel(const uint16_t *in, float *out, int64_t n) {
    int64_t i = (int64_t) blockIdx.x * THREADS + threadIdx.x;
    if (i < n) out[i] += bf16_bits_to_f32(in[i]);
}

// ---- column sums: partial[row_chunk][c] = sum of in[r][c] over the chunk's rows, then a sequential reduction
// over the chunks. Both steps add in a fixed order, so the result does not depend on scheduling.
constexpr int COLUMN_SUM_ROWS_PER_CHUNK = 256;

__device__ __forceinline__ float load_as_f32(const uint16_t *in, int64_t index) { return bf16_bits_to_f32(in[index]); }
__device__ __forceinline__ float load_as_f32(const float *in, int64_t index) { return in[index]; }

template <class Element>
__global__ void column_sum_partial_kernel(const Element *in, int64_t row_count, int32_t column_count, float *partial) {
    int column = blockIdx.x * THREADS + threadIdx.x;
    if (column >= column_count) return;
    int64_t row_begin = (int64_t) blockIdx.y * COLUMN_SUM_ROWS_PER_CHUNK;
    int64_t row_end = row_begin + COLUMN_SUM_ROWS_PER_CHUNK;
    if (row_end > row_count) row_end = row_count;
    float sum = 0.0f;
    for (int64_t row = row_begin; row < row_end; row++) sum += load_as_f32(in, row * column_count + column);
    partial[(int64_t) blockIdx.y * column_count + column] = sum;
}

__global__ void column_sum_reduce_kernel(const float *partial, int64_t chunk_count, int32_t column_count, float *out,
                                         int32_t round_to_bf16) {
    int column = blockIdx.x * THREADS + threadIdx.x;
    if (column >= column_count) return;
    float sum = 0.0f;
    for (int64_t chunk = 0; chunk < chunk_count; chunk++) sum += partial[chunk * column_count + column];
    out[column] += round_to_bf16 ? bf16_round(sum) : sum;
}

template <class Element>
int launch_column_sum(spc_stream_t stream, const Element *in, int64_t row_count, int32_t column_count,
                      float *partial_scratch, float *out, int32_t round_to_bf16) {
    if (row_count <= 0 || column_count <= 0) return (int) cudaErrorInvalidValue;
    int64_t chunk_count = spc_column_sum_partial_rows(row_count);
    dim3 grid((column_count + THREADS - 1) / THREADS, (unsigned) chunk_count);
    column_sum_partial_kernel<Element><<<grid, THREADS, 0, stream>>>(in, row_count, column_count, partial_scratch);
    cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) return (int) error;
    column_sum_reduce_kernel<<<grid.x, THREADS, 0, stream>>>(partial_scratch, chunk_count, column_count, out,
                                                             round_to_bf16);
    return (int) cudaGetLastError();
}

__global__ void pad_w1_bf16_kernel(const float *w1, int32_t feature_count, int32_t feature_pad, uint16_t *out,
                                   int64_t n) {
    int64_t i = (int64_t) blockIdx.x * THREADS + threadIdx.x;
    if (i >= n) return;
    int64_t row = i / feature_pad;
    int feature = (int) (i % feature_pad);
    out[i] = feature < feature_count ? (uint16_t) f32_to_bf16_bits(w1[row * feature_count + feature]) : (uint16_t) 0;
}

// w2_out[n][k] = bf16(w2[n][k]); w2_chunked_out[k / 32][n][k % 32] = the same value
__global__ void layout_w2_bf16_kernel(const float *w2, int32_t width, uint16_t *w2_out, uint16_t *w2_chunked_out,
                                      int64_t n) {
    int64_t i = (int64_t) blockIdx.x * THREADS + threadIdx.x;
    if (i >= n) return;
    int out_index = (int) (i / width), in_index = (int) (i % width);
    uint16_t bits = (uint16_t) f32_to_bf16_bits(w2[i]);
    w2_out[i] = bits;
    w2_chunked_out[((int64_t) (in_index / 32) * width + out_index) * 32 + in_index % 32] = bits;
}

__global__ void gather_observation_rows_kernel(const uint16_t *rows, const int32_t *row_index, int32_t row_stride,
                                               uint16_t *rows_out, int64_t n) {
    int64_t i = (int64_t) blockIdx.x * THREADS + threadIdx.x;
    if (i >= n) return;
    int64_t row = i / row_stride;
    rows_out[i] = rows[(int64_t) row_index[row] * row_stride + i % row_stride];
}

__global__ void extract_slot_counts_kernel(const uint16_t *rows, int32_t row_stride, int32_t count_column,
                                           int32_t slot_count, int32_t *counts_out, int64_t n) {
    int64_t row = (int64_t) blockIdx.x * THREADS + threadIdx.x;
    if (row >= n) return;
    int count = (int) f16_bits_to_f32(rows[row * row_stride + count_column]);
    counts_out[row] = min(max(count, 0), slot_count);
}

}  // namespace

extern "C" {

int spc_gather_observation_rows(spc_stream_t stream, const uint16_t *rows, const int32_t *row_index,
                                int32_t row_count, int32_t row_stride, uint16_t *rows_out) {
    if (row_count <= 0 || row_stride <= 0) return (int) cudaErrorInvalidValue;
    int64_t n = (int64_t) row_count * row_stride;
    SPC_LAUNCH_ELEMENTWISE(gather_observation_rows_kernel, n, rows, row_index, row_stride, rows_out);
}

int spc_extract_slot_counts(spc_stream_t stream, const uint16_t *rows, int32_t row_count, int32_t row_stride,
                            int32_t count_column, int32_t slot_count, int32_t *counts_out) {
    int64_t n = row_count;
    SPC_LAUNCH_ELEMENTWISE(extract_slot_counts_kernel, n, rows, row_stride, count_column, slot_count, counts_out);
}

int spc_gelu_bf16(spc_stream_t stream, const uint16_t *in, uint16_t *out, int64_t n) {
    SPC_LAUNCH_ELEMENTWISE(gelu_bf16_kernel, n, in, out);
}

int spc_gelu_backward_bf16(spc_stream_t stream, const uint16_t *grad_out, const uint16_t *pre_activation,
                           uint16_t *grad_in, int64_t n) {
    SPC_LAUNCH_ELEMENTWISE(gelu_backward_bf16_kernel, n, grad_out, pre_activation, grad_in);
}

int spc_fill_rows_bf16(spc_stream_t stream, const uint16_t *row_values, int32_t column_count, uint16_t *out,
                       int64_t row_count) {
    int64_t n = row_count * column_count;
    SPC_LAUNCH_ELEMENTWISE(fill_rows_kernel<uint16_t>, n, row_values, column_count, out);
}

int spc_fill_rows_f32(spc_stream_t stream, const float *row_values, int32_t column_count, float *out,
                      int64_t row_count) {
    int64_t n = row_count * column_count;
    SPC_LAUNCH_ELEMENTWISE(fill_rows_kernel<float>, n, row_values, column_count, out);
}

int spc_cast_bf16_to_f32(spc_stream_t stream, const uint16_t *in, float *out, int64_t n) {
    SPC_LAUNCH_ELEMENTWISE(cast_bf16_to_f32_kernel, n, in, out);
}

int spc_cast_f32_to_bf16(spc_stream_t stream, const float *in, uint16_t *out, int64_t n) {
    SPC_LAUNCH_ELEMENTWISE(cast_f32_to_bf16_kernel, n, in, out);
}

int spc_round_f32_to_bf16_values(spc_stream_t stream, const float *in, float *out, int64_t n) {
    SPC_LAUNCH_ELEMENTWISE(round_f32_to_bf16_values_kernel, n, in, out);
}

int spc_relu_f32(spc_stream_t stream, float *values, int64_t n) { SPC_LAUNCH_ELEMENTWISE(relu_f32_kernel, n, values); }

int spc_relu_backward_f32(spc_stream_t stream, float *grad, const float *activation, int64_t n) {
    SPC_LAUNCH_ELEMENTWISE(relu_backward_f32_kernel, n, grad, activation);
}

int spc_accumulate_bf16(spc_stream_t stream, const uint16_t *in, float *out, int64_t n) {
    SPC_LAUNCH_ELEMENTWISE(accumulate_bf16_kernel, n, in, out);
}

int64_t spc_column_sum_partial_rows(int64_t row_count) {
    return (row_count + COLUMN_SUM_ROWS_PER_CHUNK - 1) / COLUMN_SUM_ROWS_PER_CHUNK;
}

int spc_column_sum_bf16(spc_stream_t stream, const uint16_t *in, int64_t row_count, int32_t column_count,
                        float *partial_scratch, float *out, int32_t round_to_bf16) {
    return launch_column_sum(stream, in, row_count, column_count, partial_scratch, out, round_to_bf16);
}

int spc_column_sum_f32(spc_stream_t stream, const float *in, int64_t row_count, int32_t column_count,
                       float *partial_scratch, float *out) {
    return launch_column_sum(stream, in, row_count, column_count, partial_scratch, out, 0);
}

int spc_pad_w1_bf16(spc_stream_t stream, const float *w1, int32_t width, int32_t feature_count, int32_t feature_pad,
                    uint16_t *w1_padded_out) {
    int64_t n = (int64_t) width * feature_pad;
    SPC_LAUNCH_ELEMENTWISE(pad_w1_bf16_kernel, n, w1, feature_count, feature_pad, w1_padded_out);
}

int spc_layout_w2_bf16(spc_stream_t stream, const float *w2, int32_t width, uint16_t *w2_out,
                       uint16_t *w2_chunked_out) {
    int64_t n = (int64_t) width * width;
    SPC_LAUNCH_ELEMENTWISE(layout_w2_bf16_kernel, n, w2, width, w2_out, w2_chunked_out);
}

}  // extern "C"
