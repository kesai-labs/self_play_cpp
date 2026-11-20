// Transition selection for the PPO update (interface in gpu_api.h): the valid transitions sorted by |advantage|
// for the advantage filter, and the random permutation of each PPO epoch. Built on Thrust's stable sorts, which
// make the result a pure function of the inputs.
#include "base/philox.h"
#include "gpu/kernels/kernel_common.cuh"

#include <thrust/copy.h>
#include <thrust/count.h>
#include <thrust/execution_policy.h>
#include <thrust/functional.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/sort.h>
#include <thrust/transform.h>

namespace {

struct IsNonZero {
    __host__ __device__ bool operator()(uint8_t value) const { return value != 0; }
};

struct AbsoluteAdvantage {
    const float *advantages;
    __host__ __device__ float operator()(int32_t transition) const { return fabsf(advantages[transition]); }
};

struct AtLeast {
    float threshold;
    __host__ __device__ bool operator()(float value) const { return value >= threshold; }
};

// A 64-bit sort key per element; equal keys are astronomically unlikely and the stable sort keeps them in order.
struct PermutationKey {
    uint64_t seed;
    uint64_t permutation_number;
    __host__ __device__ uint64_t operator()(int64_t element) const {
        PhiloxOutput random = philox4x32((uint32_t) seed, (uint32_t) (seed >> 32), (uint32_t) element,
                                         (uint32_t) permutation_number, (uint32_t) (permutation_number >> 32),
                                         PHILOX_STREAM_PERMUTATION);
        return ((uint64_t) random.v[0] << 32) | random.v[1];
    }
};

}  // namespace

extern "C" {

int spc_select_valid(spc_stream_t stream, const float *advantages, const uint8_t *masks, int64_t n,
                     int32_t sort_descending, int32_t *index_out, float *abs_advantage_out,
                     int64_t *valid_count_out) {
    if (n <= 0 || n > INT32_MAX) return (int) cudaErrorInvalidValue;
    try {
        auto policy = thrust::cuda::par.on(stream);
        thrust::counting_iterator<int32_t> first(0);
        int32_t *end = thrust::copy_if(policy, first, first + n, masks, index_out, IsNonZero{});
        int64_t valid_count = end - index_out;
        thrust::transform(policy, index_out, end, abs_advantage_out, AbsoluteAdvantage{advantages});
        if (sort_descending && valid_count > 1) {
            thrust::stable_sort_by_key(policy, abs_advantage_out, abs_advantage_out + valid_count, index_out,
                                       thrust::greater<float>());
        }
        *valid_count_out = valid_count;
    } catch (...) {
        return (int) cudaErrorUnknown;
    }
    return (int) cudaGetLastError();
}

int spc_count_at_least(spc_stream_t stream, const float *sorted_descending, int64_t n, float threshold,
                       int64_t *count_out) {
    if (n < 0) return (int) cudaErrorInvalidValue;
    try {
        // the array is sorted, but a count is as cheap as a search here and does not rely on the order
        *count_out = n == 0 ? 0
                            : thrust::count_if(thrust::cuda::par.on(stream), sorted_descending, sorted_descending + n,
                                               AtLeast{threshold});
    } catch (...) {
        return (int) cudaErrorUnknown;
    }
    return (int) cudaGetLastError();
}

int spc_random_permutation(spc_stream_t stream, const int32_t *index, int64_t n, uint64_t seed,
                           uint64_t permutation_number, uint64_t *key_scratch, int32_t *permutation_out) {
    if (n <= 0) return (int) cudaErrorInvalidValue;
    try {
        auto policy = thrust::cuda::par.on(stream);
        thrust::counting_iterator<int64_t> first(0);
        thrust::transform(policy, first, first + n, key_scratch, PermutationKey{seed, permutation_number});
        thrust::copy(policy, index, index + n, permutation_out);
        thrust::stable_sort_by_key(policy, key_scratch, key_scratch + n, permutation_out);
    } catch (...) {
        return (int) cudaErrorUnknown;
    }
    return (int) cudaGetLastError();
}

}  // extern "C"
