// Transition selection for the PPO update (interface in gpu_api.h): the valid transitions sorted by |advantage|
// for the advantage filter, and the random permutation of each PPO epoch. Built on Thrust's stable sorts, which
// make the result a pure function of the inputs.
#include "base/philox.h"
#include "gpu/kernels/kernel_common.cuh"

#include <mutex>
#include <thrust/copy.h>
#include <thrust/count.h>
#include <thrust/execution_policy.h>
#include <thrust/functional.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/sort.h>
#include <thrust/system/cuda/execution_policy.h>
#include <thrust/transform.h>

namespace {

// Lightweight stream-scoped caching allocator for Thrust temporary buffers so epoch selection and permutations
// never trigger device-synchronizing cudaMalloc / cudaFree calls after warm-up.
struct ThrustTempCache {
    struct Entry {
        void *ptr = nullptr;
        size_t capacity = 0;
        int device = -1;
        cudaStream_t stream = nullptr;
        bool in_use = false;
    };
    std::mutex mutex;
    Entry entries[16];

    ~ThrustTempCache() {
        for (Entry &e : entries) {
            if (e.ptr != nullptr) {
                cudaSetDevice(e.device);
                cudaFree(e.ptr);
                e.ptr = nullptr;
            }
        }
    }

    char *allocate(cudaStream_t stream, size_t bytes) {
        int device = 0;
        cudaGetDevice(&device);
        const size_t wanted = bytes == 0 ? 256 : ((bytes + 255) & ~size_t{255});
        std::lock_guard<std::mutex> lock(mutex);
        int best = -1, empty = -1;
        for (int i = 0; i < 16; ++i) {
            Entry &e = entries[i];
            if (e.in_use) continue;
            if (e.ptr == nullptr) {
                if (empty < 0) empty = i;
                continue;
            }
            if (e.device == device && e.stream == stream && e.capacity >= wanted) {
                if (best < 0 || e.capacity < entries[best].capacity) best = i;
            }
        }
        if (best >= 0) {
            entries[best].in_use = true;
            return static_cast<char *>(entries[best].ptr);
        }
        // Grow an existing free buffer on the same device/stream if available, otherwise take an empty slot.
        int slot = -1;
        for (int i = 0; i < 16; ++i) {
            if (!entries[i].in_use && entries[i].ptr != nullptr && entries[i].device == device &&
                entries[i].stream == stream) {
                slot = i;
                break;
            }
        }
        if (slot < 0) slot = empty;
        void *ptr = nullptr;
        if (cudaMalloc(&ptr, wanted) != cudaSuccess) throw std::bad_alloc();
        if (slot >= 0) {
            if (entries[slot].ptr != nullptr) {
                cudaStreamSynchronize(entries[slot].stream);
                cudaFree(entries[slot].ptr);
            }
            entries[slot] = Entry{ptr, wanted, device, stream, true};
        }
        return static_cast<char *>(ptr);
    }

    void deallocate(char *ptr) {
        if (ptr == nullptr) return;
        std::lock_guard<std::mutex> lock(mutex);
        for (Entry &e : entries) {
            if (e.ptr == ptr) {
                e.in_use = false;
                return;
            }
        }
        cudaFree(ptr);
    }
};

ThrustTempCache &thrust_temp_cache() {
    static ThrustTempCache cache;
    return cache;
}

struct StreamCachingAllocator {
    using value_type = char;
    cudaStream_t stream = nullptr;
    char *allocate(std::ptrdiff_t num_bytes) const {
        return thrust_temp_cache().allocate(stream, num_bytes > 0 ? (size_t) num_bytes : 0);
    }
    void deallocate(char *ptr, size_t) const { thrust_temp_cache().deallocate(ptr); }
};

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

struct InBatchTail {
    int32_t batch_rows;
    int32_t tail_first;
    __host__ __device__ bool operator()(int32_t transition) const { return transition % batch_rows >= tail_first; }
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
        StreamCachingAllocator alloc{stream};
        auto policy = thrust::cuda::par(alloc).on(stream);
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
        StreamCachingAllocator alloc{stream};
        // the array is sorted, but a count is as cheap as a search here and does not rely on the order
        *count_out = n == 0 ? 0
                            : thrust::count_if(thrust::cuda::par(alloc).on(stream), sorted_descending,
                                               sorted_descending + n, AtLeast{threshold});
    } catch (...) {
        return (int) cudaErrorUnknown;
    }
    return (int) cudaGetLastError();
}

int spc_count_batch_tail_rows(spc_stream_t stream, const int32_t *index, int64_t n, int32_t batch_rows,
                              int32_t tail_first, int64_t *count_out) {
    if (n < 0 || batch_rows <= 0 || tail_first < 0 || tail_first > batch_rows) return (int) cudaErrorInvalidValue;
    try {
        StreamCachingAllocator alloc{stream};
        *count_out = n == 0 ? 0
                            : thrust::count_if(thrust::cuda::par(alloc).on(stream), index, index + n,
                                               InBatchTail{batch_rows, tail_first});
    } catch (...) {
        return (int) cudaErrorUnknown;
    }
    return (int) cudaGetLastError();
}

int spc_random_permutation(spc_stream_t stream, const int32_t *index, int64_t n, uint64_t seed,
                           uint64_t permutation_number, uint64_t *key_scratch, int32_t *permutation_out) {
    if (n <= 0) return (int) cudaErrorInvalidValue;
    try {
        StreamCachingAllocator alloc{stream};
        auto policy = thrust::cuda::par(alloc).on(stream);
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
