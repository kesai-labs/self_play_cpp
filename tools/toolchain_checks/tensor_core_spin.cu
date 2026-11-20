// Toolchain check 1: nvcc compiles inline-PTX tensor-core code offline and the result runs on this GPU.
// Same spin kernel as the reference's opengigaflow/tensor_core_peak.py: bf16 mma.sync on register-held fragments,
// no memory traffic in the loop. Prints the measured tensor-core peak; fails on any CUDA error.
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cuda_runtime.h>

#define A_FRAGMENTS 2
#define B_FRAGMENTS 4
#define ACCUMULATORS (A_FRAGMENTS * B_FRAGMENTS)

constexpr int MMA_ROUNDS_PER_LAUNCH = 65536;
constexpr int WARPS_PER_BLOCK = 4;
constexpr int THREADS_PER_WARP = 32;
constexpr int BLOCKS_PER_SM = 4;
constexpr int WARMUP_LAUNCH_COUNT = 2;
constexpr int CALIBRATION_LAUNCH_COUNT = 4;
constexpr double MEASURE_SECONDS = 1.0;
// one m16n8k16 mma: 16 x 8 outputs, 16 products each, 2 FLOPs per multiply-add
constexpr double FLOPS_PER_MMA = 2.0 * 16 * 8 * 16;

__device__ __forceinline__ void mma_16816(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// two bf16 values in +-[0.25, 0.5): random sign and mantissa, fixed exponent, so the accumulators stay finite
__device__ __forceinline__ uint32_t random_bf16_pair(uint32_t &state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return 0x3E803E80u | (state & 0x807F807Fu);
}

__global__ void tensor_core_spin(int mma_rounds, float *__restrict__ sink) {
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

static double spin_seconds(int block_count, float *sink, int launch_count) {
    cudaDeviceSynchronize();
    auto start_time = std::chrono::steady_clock::now();
    for (int launch_idx = 0; launch_idx < launch_count; ++launch_idx)
        tensor_core_spin<<<block_count, WARPS_PER_BLOCK * THREADS_PER_WARP>>>(MMA_ROUNDS_PER_LAUNCH, sink);
    cudaDeviceSynchronize();
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start_time).count();
}

int main() {
    cudaDeviceProp device_properties;
    if (cudaGetDeviceProperties(&device_properties, 0) != cudaSuccess) {
        std::fprintf(stderr, "tensor_core_spin: no CUDA device\n");
        return 1;
    }
    int block_count = BLOCKS_PER_SM * device_properties.multiProcessorCount;
    int thread_count = block_count * WARPS_PER_BLOCK * THREADS_PER_WARP;
    float *sink = nullptr;
    if (cudaMalloc(&sink, sizeof(float) * thread_count) != cudaSuccess) {
        std::fprintf(stderr, "tensor_core_spin: cudaMalloc failed\n");
        return 1;
    }
    spin_seconds(block_count, sink, WARMUP_LAUNCH_COUNT);
    double calibration_seconds = spin_seconds(block_count, sink, CALIBRATION_LAUNCH_COUNT);
    int launch_count = (int) (MEASURE_SECONDS * CALIBRATION_LAUNCH_COUNT / calibration_seconds);
    if (launch_count < CALIBRATION_LAUNCH_COUNT) launch_count = CALIBRATION_LAUNCH_COUNT;
    // one queued batch: the GPU never waits for the launching thread, whatever the CPU load
    double measured_seconds = spin_seconds(block_count, sink, launch_count);
    cudaError_t last_error = cudaGetLastError();
    cudaFree(sink);
    if (last_error != cudaSuccess) {
        std::fprintf(stderr, "tensor_core_spin: CUDA error %s\n", cudaGetErrorString(last_error));
        return 1;
    }
    double mma_count = (double) launch_count * block_count * WARPS_PER_BLOCK * MMA_ROUNDS_PER_LAUNCH * ACCUMULATORS;
    std::printf("tensor_core_spin: %s (compute capability %d.%d, %d SMs): bf16 tensor-core peak %.1f TFLOP/s\n",
                device_properties.name, device_properties.major, device_properties.minor,
                device_properties.multiProcessorCount, FLOPS_PER_MMA * mma_count / measured_seconds / 1e12);
    return 0;
}
