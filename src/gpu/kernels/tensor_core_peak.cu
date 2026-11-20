// The tensor-core spin kernel behind the MFU denominator (interface in gpu_api.h). Unchanged from the reference's
// NVRTC source in PufferDrive/opengigaflow/tensor_core_peak.py, including its constants.
#include "gpu/kernels/kernel_common.cuh"

namespace {

constexpr int A_FRAGMENTS = 2;
constexpr int B_FRAGMENTS = 4;
constexpr int ACCUMULATORS = A_FRAGMENTS * B_FRAGMENTS;
constexpr int MMA_ROUNDS_PER_LAUNCH = 65536;
constexpr int THREADS_PER_WARP = 32;
constexpr int WARPS_PER_BLOCK = 4;
constexpr int BLOCKS_PER_SM = 4;
// one m16n8k16 mma: 16 x 8 outputs, 16 products each, 2 FLOPs per multiply-add
constexpr double FLOPS_PER_MMA = 2.0 * 16 * 8 * 16;

// two bf16 values in +-[0.25, 0.5): random sign and mantissa, fixed exponent, so the accumulators stay finite
__device__ __forceinline__ uint32_t random_bf16_pair(uint32_t &state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return 0x3E803E80u | (state & 0x807F807Fu);
}

__global__ void tensor_core_spin_kernel(int mma_rounds, float *__restrict__ sink) {
    uint32_t thread_idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t state = thread_idx * 2654435761u + 12345u;
    uint32_t a[A_FRAGMENTS][4];
    uint32_t b[B_FRAGMENTS][2];
    float c[ACCUMULATORS][4];
    for (int fragment_idx = 0; fragment_idx < A_FRAGMENTS; ++fragment_idx)
        for (int register_idx = 0; register_idx < 4; ++register_idx) a[fragment_idx][register_idx] = random_bf16_pair(state);
    for (int fragment_idx = 0; fragment_idx < B_FRAGMENTS; ++fragment_idx)
        for (int register_idx = 0; register_idx < 2; ++register_idx) b[fragment_idx][register_idx] = random_bf16_pair(state);
    for (int accumulator_idx = 0; accumulator_idx < ACCUMULATORS; ++accumulator_idx)
        for (int register_idx = 0; register_idx < 4; ++register_idx) c[accumulator_idx][register_idx] = 0.0f;
    // independent accumulators: no multiply waits for the result of the one before it
    for (int round = 0; round < mma_rounds; ++round)
        for (int accumulator_idx = 0; accumulator_idx < ACCUMULATORS; ++accumulator_idx) {
            const uint32_t *b_fragment = b[accumulator_idx % B_FRAGMENTS];
            mma_16816(c[accumulator_idx], a[accumulator_idx / B_FRAGMENTS], b_fragment[0], b_fragment[1]);
        }
    // the only store, after the loop: it keeps the multiplies live
    float total = 0.0f;
    for (int accumulator_idx = 0; accumulator_idx < ACCUMULATORS; ++accumulator_idx)
        for (int register_idx = 0; register_idx < 4; ++register_idx) total += c[accumulator_idx][register_idx];
    sink[thread_idx] = total;
}

}  // namespace

extern "C" {

int64_t spc_tensor_core_spin_sink_count(int32_t sm_count) {
    return (int64_t) BLOCKS_PER_SM * sm_count * WARPS_PER_BLOCK * THREADS_PER_WARP;
}

int spc_tensor_core_spin(spc_stream_t stream, int32_t sm_count, float *sink, int32_t launch_count) {
    int block_count = BLOCKS_PER_SM * sm_count;
    for (int launch = 0; launch < launch_count; ++launch) {
        tensor_core_spin_kernel<<<block_count, WARPS_PER_BLOCK * THREADS_PER_WARP, 0, stream>>>(MMA_ROUNDS_PER_LAUNCH,
                                                                                               sink);
        cudaError_t error = cudaGetLastError();
        if (error != cudaSuccess) return (int) error;
    }
    return (int) cudaSuccess;
}

double spc_tensor_core_spin_flops_per_launch(int32_t sm_count) {
    double mma_count = (double) BLOCKS_PER_SM * sm_count * WARPS_PER_BLOCK * MMA_ROUNDS_PER_LAUNCH * ACCUMULATORS;
    return FLOPS_PER_MMA * mma_count;
}

}  // extern "C"
