// Deterministic float64 reductions shared by the kernel files: a sum over rows is taken inside each block by a
// fixed binary tree (block_tree_sum), written as one partial per block, and the partials are then added in block
// order by a single thread (launch_reduce_partials). The result is the same on every run and for every scheduling.
#pragma once

#include "gpu/kernels/kernel_common.cuh"

constexpr int REDUCE_THREADS = 256;  // block size of every kernel that calls block_tree_sum

// Sums value over the threads of the block (inactive threads pass 0) and returns the total in thread 0.
// scratch: shared double [REDUCE_THREADS].
__device__ __forceinline__ double block_tree_sum(double value, double *scratch) {
    const int tid = threadIdx.x;
    scratch[tid] = value;
    __syncthreads();
    for (int stride = REDUCE_THREADS / 2; stride > 0; stride >>= 1) {
        if (tid < stride) scratch[tid] += scratch[tid + stride];
        __syncthreads();
    }
    double total = scratch[0];
    __syncthreads();
    return total;
}

// out[k] (+)= sum over blocks of partial[block * stat_count + k], added in block order; stat_count <= 32.
static __global__ void reduce_partials_f64_kernel(const double *partial, int64_t block_count, int stat_count,
                                                  double *out, bool accumulate) {
    int stat = threadIdx.x;
    if (stat >= stat_count) return;
    double sum = 0.0;
    for (int64_t block = 0; block < block_count; block++) sum += partial[block * stat_count + stat];
    out[stat] = accumulate ? out[stat] + sum : sum;
}

static inline cudaError_t launch_reduce_partials(cudaStream_t stream, const double *partial, int64_t block_count,
                                                 int stat_count, double *out, bool accumulate) {
    reduce_partials_f64_kernel<<<1, 32, 0, stream>>>(partial, block_count, stat_count, out, accumulate);
    return cudaGetLastError();
}
