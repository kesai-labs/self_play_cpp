// Gradient-norm clipping and AdamW (interface in gpu_api.h), computed as torch.nn.utils.clip_grad_norm_ and
// torch.optim.AdamW (foreach implementation) do. Each line of the update below is a separate PyTorch tensor
// operation. Three of them (lerp, addcmul, addcdiv) have the form a + s * b inside one PyTorch kernel, which nvcc
// compiles to a fused multiply-add; the kernel here uses fmaf in exactly those places and the round-to-nearest
// intrinsics (__fmul_rn, ...) everywhere else, so nothing else gets fused. With that the parameters after an
// update are bit-identical to PyTorch's (tests/ppo/test_ppo_update.cpp, measured on the released checkpoint).
// Muon's element-wise steps (momentum, normalisation, update; gpu/muon.hpp) follow torch.optim.Muon the same way
// (tests/gpu/test_muon.cpp).
#include "gpu/kernels/kernel_common.cuh"
#include "gpu/kernels/reduce.cuh"

namespace {

constexpr int THREADS = REDUCE_THREADS;

inline int grid_for(int64_t n) { return (int) ((n + THREADS - 1) / THREADS); }

__global__ void sum_squares_partial_kernel(const float *values, int64_t n, double *partial) {
    __shared__ double scratch[THREADS];
    int64_t i = (int64_t) blockIdx.x * THREADS + threadIdx.x;
    double total = block_tree_sum(i < n ? (double) values[i] * (double) values[i] : 0.0, scratch);
    if (threadIdx.x == 0) partial[blockIdx.x] = total;
}

// clip_grad_norm_'s factor: min(1, max_norm / (norm + 1e-6)) for norm = sqrt(*grad_sum_squares); 1 without clipping
__device__ __forceinline__ float clip_factor(const double *grad_sum_squares, float max_grad_norm) {
    if (max_grad_norm <= 0.0f) return 1.0f;
    float norm = (float) sqrt(*grad_sum_squares);
    return fminf(max_grad_norm / (norm + 1e-6f), 1.0f);
}

// torch.lerp(start, end, weight) as PyTorch's CUDA kernel computes it (ATen's lerp: the formula depends on |weight| <
// 0.5, and nvcc fuses each into one multiply-add)
__device__ __forceinline__ float torch_lerp(float start, float end, float weight) {
    return fabsf(weight) < 0.5f ? fmaf(weight, __fsub_rn(end, start), start)
                                : fmaf(-__fsub_rn(end, start), __fsub_rn(1.0f, weight), end);
}

__global__ void adamw_kernel(SpcAdamW step) {
    int64_t i = (int64_t) blockIdx.x * THREADS + threadIdx.x;
    if (i >= step.n) return;
    if (step.skip != nullptr && step.skip[i] != 0) return;
    float clip = clip_factor(step.grad_sum_squares, step.max_grad_norm);
    float grad = __fmul_rn(step.grads[i], clip);
    float param = __fmul_rn(step.params[i], step.decay_factor);
    // exp_avg.lerp_(grad, 1 - beta1): start + weight * (end - start) for weight < 0.5
    float first = step.first_moment[i];
    first = fmaf(step.one_minus_beta1, __fsub_rn(grad, first), first);
    // exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2): a + value * (b * c)
    float second = __fmul_rn(step.second_moment[i], step.beta2);
    second = fmaf(step.one_minus_beta2, __fmul_rn(grad, grad), second);
    // denom = (exp_avg_sq.sqrt() / bias_correction2_sqrt).add_(eps); param.addcdiv_(exp_avg, denom, value=-step_size)
    float denom = __fadd_rn(__fdiv_rn(__fsqrt_rn(second), step.bias_correction2_sqrt), step.eps);
    param = fmaf(-step.step_size, __fdiv_rn(first, denom), param);
    step.first_moment[i] = first;
    step.second_moment[i] = second;
    step.params[i] = param;
}

template <class Element>
__global__ void zero_kernel(Element *values, int64_t n) {
    int64_t i = (int64_t) blockIdx.x * THREADS + threadIdx.x;
    if (i < n) values[i] = Element(0);
}

// spc_muon_momentum: one value per thread, and the block's sum of the squared bf16 updates
__global__ void muon_momentum_kernel(SpcMuonMomentum step) {
    __shared__ double scratch[THREADS];
    int64_t i = (int64_t) blockIdx.x * THREADS + threadIdx.x;
    double square = 0.0;
    if (i < step.n) {
        float grad = __fmul_rn(step.grads[i], clip_factor(step.grad_sum_squares, step.max_grad_norm));
        float momentum = torch_lerp(step.momentum_buffer[i], grad, step.first_weight);
        step.momentum_buffer[i] = momentum;
        uint32_t bits = f32_to_bf16_bits(torch_lerp(grad, momentum, step.momentum));
        step.update_out[i] = (uint16_t) bits;
        double rounded = (double) bf16_bits_to_f32(bits);
        square = rounded * rounded;
    }
    double total = block_tree_sum(square, scratch);
    if (threadIdx.x == 0) step.partial_scratch[blockIdx.x] = total;
}

__global__ void muon_normalize_kernel(uint16_t *x, int64_t n, const double *sum_squares, float eps) {
    int64_t i = (int64_t) blockIdx.x * THREADS + threadIdx.x;
    if (i >= n) return;
    // norm() of a bf16 tensor is a bf16 value; clamp(min=eps) compares it with eps rounded to bf16 and keeps a NaN
    float norm = bf16_round((float) sqrt(*sum_squares));
    float floor = bf16_round(eps);
    float divisor = isnan(norm) ? norm : fmaxf(norm, floor);
    x[i] = (uint16_t) f32_to_bf16_bits(__fdiv_rn(bf16_bits_to_f32(x[i]), divisor));
}

__global__ void muon_apply_kernel(float *params, const uint16_t *orthogonalized, int64_t n, float decay_factor,
                                  float step_size) {
    int64_t i = (int64_t) blockIdx.x * THREADS + threadIdx.x;
    if (i >= n) return;
    float param = __fmul_rn(params[i], decay_factor);
    params[i] = fmaf(-step_size, bf16_bits_to_f32(orthogonalized[i]), param);
}

}  // namespace

extern "C" {

int spc_sum_squares(spc_stream_t stream, const float *values, int64_t n, double *partial_scratch, double *sum_out) {
    if (n <= 0) return (int) cudaErrorInvalidValue;
    int64_t block_count = (n + THREADS - 1) / THREADS;
    sum_squares_partial_kernel<<<(int) block_count, THREADS, 0, stream>>>(values, n, partial_scratch);
    cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) return (int) error;
    return (int) launch_reduce_partials(stream, partial_scratch, block_count, 1, sum_out, false);
}

int spc_adamw_step(spc_stream_t stream, const SpcAdamW *step) {
    if (step->n <= 0) return (int) cudaErrorInvalidValue;
    adamw_kernel<<<grid_for(step->n), THREADS, 0, stream>>>(*step);
    return (int) cudaGetLastError();
}

int spc_muon_momentum(spc_stream_t stream, const SpcMuonMomentum *step) {
    if (step->n <= 0) return (int) cudaErrorInvalidValue;
    const int64_t block_count = grid_for(step->n);
    muon_momentum_kernel<<<(int) block_count, THREADS, 0, stream>>>(*step);
    cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) return (int) error;
    return (int) launch_reduce_partials(stream, step->partial_scratch, block_count, 1, step->sum_squares_out, false);
}

int spc_muon_normalize(spc_stream_t stream, uint16_t *x, int64_t n, const double *sum_squares, float eps) {
    if (n <= 0) return (int) cudaErrorInvalidValue;
    muon_normalize_kernel<<<grid_for(n), THREADS, 0, stream>>>(x, n, sum_squares, eps);
    return (int) cudaGetLastError();
}

int spc_muon_apply(spc_stream_t stream, float *params, const uint16_t *orthogonalized, int64_t n, float decay_factor,
                   float step_size) {
    if (n <= 0) return (int) cudaErrorInvalidValue;
    muon_apply_kernel<<<grid_for(n), THREADS, 0, stream>>>(params, orthogonalized, n, decay_factor, step_size);
    return (int) cudaGetLastError();
}

int spc_zero_f32(spc_stream_t stream, float *values, int64_t n) {
    if (n > 0) zero_kernel<float><<<grid_for(n), THREADS, 0, stream>>>(values, n);
    return (int) cudaGetLastError();
}

int spc_zero_f64(spc_stream_t stream, double *values, int64_t n) {
    if (n > 0) zero_kernel<double><<<grid_for(n), THREADS, 0, stream>>>(values, n);
    return (int) cudaGetLastError();
}

}  // extern "C"
