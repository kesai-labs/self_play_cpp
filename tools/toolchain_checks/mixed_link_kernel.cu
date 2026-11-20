// Toolchain check 3, CUDA half: compiled by nvcc with GCC 15 as host compiler (C++20).
// It exposes one C function and uses no C++ standard library types: that is the boundary rule for all .cu files,
// because GCC 15 and GCC 16 objects end up in the same binary.
#include <cuda_runtime.h>

__global__ void scale_kernel(float *values, int value_count, float factor) {
    int value_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (value_idx < value_count) values[value_idx] *= factor;
}

// Multiplies host_values in place on the GPU. Returns 0 on success, otherwise the cudaError_t value.
extern "C" int toolchain_check_scale_on_gpu(float *host_values, int value_count, float factor) {
    const int threads_per_block = 256;
    const size_t byte_count = sizeof(float) * (size_t) value_count;
    float *device_values = nullptr;
    cudaError_t error = cudaMalloc(&device_values, byte_count);
    if (error != cudaSuccess) return (int) error;
    error = cudaMemcpy(device_values, host_values, byte_count, cudaMemcpyHostToDevice);
    if (error == cudaSuccess) {
        int block_count = (value_count + threads_per_block - 1) / threads_per_block;
        scale_kernel<<<block_count, threads_per_block>>>(device_values, value_count, factor);
        error = cudaGetLastError();
    }
    if (error == cudaSuccess) error = cudaMemcpy(host_values, device_values, byte_count, cudaMemcpyDeviceToHost);
    cudaFree(device_values);
    return (int) error;
}
