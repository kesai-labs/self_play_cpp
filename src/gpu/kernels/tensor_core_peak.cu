// The tensor-core spin kernels behind the MFU denominator (interface in gpu_api.h). The bf16 kernel is unchanged
// from the reference's NVRTC source in PufferDrive/opengigaflow/tensor_core_peak.py, including its constants. The
// FP8 kernel (not in the reference) is the same loop with the 8-bit product, m16n8k32 e4m3 x e4m3 with float32
// accumulators: the denominator for the products a run computes in FP8 (extensions.fp8_kernels: native). The FP4
// kernel is the loop again with the NVFP4 product (m16n8k64 e2m1 x e2m1, unit block scales): the denominator for the
// products of an NVFP4 trunk (extensions.fp8_scaling: nvfp4).
#include "gpu/kernels/fp8_common.cuh"

namespace {

constexpr int A_FRAGMENTS = 2;
constexpr int B_FRAGMENTS = 4;
constexpr int ACCUMULATORS = A_FRAGMENTS * B_FRAGMENTS;
constexpr int MMA_ROUNDS_PER_LAUNCH = 65536;
constexpr int THREADS_PER_WARP = 32;
constexpr int WARPS_PER_BLOCK = 4;
constexpr int BLOCKS_PER_SM = 4;

// one m16n8k16 (bf16), m16n8k32 (FP8) or m16n8k64 (FP4) mma: 16 x 8 outputs, k products each, 2 FLOPs per
// multiply-add
constexpr double flops_per_mma(int precision) {
    return 2.0 * 16 * 8 * (precision == SPC_TENSOR_CORE_FP4 ? 64 : precision == SPC_TENSOR_CORE_FP8 ? 32 : 16);
}

// One 32-bit word of values in +-[0.25, 0.5) with random sign and mantissa and a fixed exponent, so the
// accumulators stay finite: two bf16 (exponent 125), or four e4m3 (exponent field 5 of bias 7). FP4: eight e2m1 codes,
// any of them (magnitudes up to 6: the sums of a launch stay far below float32's largest).
template <int PRECISION>
__device__ __forceinline__ uint32_t random_word(uint32_t &state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    if constexpr (PRECISION == SPC_TENSOR_CORE_FP4) return state;
    if constexpr (PRECISION == SPC_TENSOR_CORE_FP8) return 0x28282828u | (state & 0x87878787u);
    return 0x3E803E80u | (state & 0x807F807Fu);
}

__device__ __forceinline__ void mma_e4m3_16832(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

template <int PRECISION>
__global__ void tensor_core_spin_kernel(int mma_rounds, float *__restrict__ sink) {
    uint32_t thread_idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t state = thread_idx * 2654435761u + 12345u;
    uint32_t a[A_FRAGMENTS][4];
    uint32_t b[B_FRAGMENTS][2];
    float c[ACCUMULATORS][4];
    for (int fragment_idx = 0; fragment_idx < A_FRAGMENTS; ++fragment_idx)
        for (int register_idx = 0; register_idx < 4; ++register_idx) a[fragment_idx][register_idx] = random_word<PRECISION>(state);
    for (int fragment_idx = 0; fragment_idx < B_FRAGMENTS; ++fragment_idx)
        for (int register_idx = 0; register_idx < 2; ++register_idx) b[fragment_idx][register_idx] = random_word<PRECISION>(state);
    for (int accumulator_idx = 0; accumulator_idx < ACCUMULATORS; ++accumulator_idx)
        for (int register_idx = 0; register_idx < 4; ++register_idx) c[accumulator_idx][register_idx] = 0.0f;
    // independent accumulators: no multiply waits for the result of the one before it
    for (int round = 0; round < mma_rounds; ++round)
        for (int accumulator_idx = 0; accumulator_idx < ACCUMULATORS; ++accumulator_idx) {
            const uint32_t *b_fragment = b[accumulator_idx % B_FRAGMENTS];
            if constexpr (PRECISION == SPC_TENSOR_CORE_FP4) {
                mma_nvfp4_16864(c[accumulator_idx], a[accumulator_idx / B_FRAGMENTS], b_fragment[0], b_fragment[1],
                                NVFP4_UNIT_SCALES, NVFP4_UNIT_SCALES);
            } else if constexpr (PRECISION == SPC_TENSOR_CORE_FP8) {
                mma_e4m3_16832(c[accumulator_idx], a[accumulator_idx / B_FRAGMENTS], b_fragment[0], b_fragment[1]);
            } else {
                mma_16816(c[accumulator_idx], a[accumulator_idx / B_FRAGMENTS], b_fragment[0], b_fragment[1]);
            }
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

int spc_tensor_core_spin(spc_stream_t stream, int32_t precision, int32_t sm_count, float *sink, int32_t launch_count) {
    if (precision != SPC_TENSOR_CORE_BF16 && precision != SPC_TENSOR_CORE_FP8 && precision != SPC_TENSOR_CORE_FP4) {
        return (int) cudaErrorInvalidValue;
    }
    int block_count = BLOCKS_PER_SM * sm_count;
    for (int launch = 0; launch < launch_count; ++launch) {
        if (precision == SPC_TENSOR_CORE_FP4) {
            tensor_core_spin_kernel<SPC_TENSOR_CORE_FP4>
                <<<block_count, WARPS_PER_BLOCK * THREADS_PER_WARP, 0, stream>>>(MMA_ROUNDS_PER_LAUNCH, sink);
        } else if (precision == SPC_TENSOR_CORE_FP8) {
            tensor_core_spin_kernel<SPC_TENSOR_CORE_FP8>
                <<<block_count, WARPS_PER_BLOCK * THREADS_PER_WARP, 0, stream>>>(MMA_ROUNDS_PER_LAUNCH, sink);
        } else {
            tensor_core_spin_kernel<SPC_TENSOR_CORE_BF16>
                <<<block_count, WARPS_PER_BLOCK * THREADS_PER_WARP, 0, stream>>>(MMA_ROUNDS_PER_LAUNCH, sink);
        }
        cudaError_t error = cudaGetLastError();
        if (error != cudaSuccess) return (int) error;
    }
    return (int) cudaSuccess;
}

double spc_tensor_core_spin_flops_per_launch(int32_t precision, int32_t sm_count) {
    double mma_count = (double) BLOCKS_PER_SM * sm_count * WARPS_PER_BLOCK * MMA_ROUNDS_PER_LAUNCH * ACCUMULATORS;
    return flops_per_mma(precision) * mma_count;
}

}  // extern "C"
