// Device-side helpers shared by the kernel files: tensor-core (mma) and asynchronous-copy PTX wrappers, bf16 and
// f16 conversions, and the accessors of SpcObsBlock and SpcSlotInput (gpu_api.h).
//
// The PTX helpers are taken unchanged from the reference's NVRTC source
// (PufferDrive/opengigaflow/ocean/cuda_slot_encoder.py, CUDA_MMA_HELPERS and CUDA_CP_ASYNC_HELPERS).
#pragma once

#include "gpu/gpu_api.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#define SPC_NEG_INF __int_as_float(0xff800000)

__device__ __forceinline__ uint32_t smem_u32(const void *p) { return (uint32_t) __cvta_generic_to_shared(p); }

// float32 -> bfloat16 bits, round to nearest even (the same instruction PyTorch's cast uses on the GPU)
__device__ __forceinline__ uint32_t f32_to_bf16_bits(float f) {
    uint16_t r;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(f));
    return r;
}
__device__ __forceinline__ float bf16_bits_to_f32(uint32_t b) { return __uint_as_float(b << 16); }
__device__ __forceinline__ float bf16_round(float f) { return bf16_bits_to_f32(f32_to_bf16_bits(f)); }
// two floats -> two bf16 in one 32-bit word, lo in the low half
__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
    uint32_t r;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}

// A 4 x 4 transpose of 32-bit words within each quad of lanes (lanes 4 t to 4 t + 3, quad = lane & 3): word j of lane q
// becomes word q of lane j. For epilogues of mma tiles: lane q holds columns 2 q and 2 q + 1 of each 8-column block j
// of a row, and afterwards all 8 columns of block q, which it stores in one piece (whole 32-byte sectors per quad
// instead of 2- or 4-byte pieces). Every lane of the warp must take part.
__device__ __forceinline__ void quad_transpose(const uint32_t in[4], uint32_t out[4]) {
    const int quad = threadIdx.x & 3;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        // round r: send the word meant for lane quad ^ r, receive that lane's word meant for this one
        const int partner = quad ^ r;
        const uint32_t send = partner == 0 ? in[0] : partner == 1 ? in[1] : partner == 2 ? in[2] : in[3];
        const uint32_t got = r == 0 ? send : __shfl_xor_sync(0xffffffffu, send, r);
        #pragma unroll
        for (int k = 0; k < 4; ++k) out[k] = partner == k ? got : out[k];
    }
}

// c += a (16x16 bf16, row-major fragment) * b (16x8 bf16, column-major fragment), f32 accumulation
__device__ __forceinline__ void mma_16816(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldmatrix_x4(uint32_t r[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}
__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t r[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}
__device__ __forceinline__ void cp_async16(uint32_t smem_addr, const void *gptr) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(smem_addr), "l"(gptr));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;" ::"n"(N));
}

// ---- observations (read once per batch, by the kernels that prepare the encoder inputs): f16 rows (rollouts) or
// f32 rows (the evaluation); Value is the row element type, uint16_t for f16 bits or float

__device__ __forceinline__ float f16_bits_to_f32(uint16_t bits) { return __half2float(__ushort_as_half(bits)); }
__device__ __forceinline__ float obs_value_to_f32(uint16_t f16_bits) { return f16_bits_to_f32(f16_bits); }
__device__ __forceinline__ float obs_value_to_f32(float value) { return value; }

// First value of the physical observation row behind logical batch row batch_row; rows is obs.rows or obs.rows_f32.
template <class Value>
__device__ __forceinline__ const Value *obs_row(const SpcObsBlock &obs, const Value *rows, int64_t batch_row) {
    int64_t physical_row = obs.row_index ? (int64_t) obs.row_index[batch_row] : batch_row;
    return rows + physical_row * obs.row_stride;
}

// Number of valid slots of this block in the observation row, in [0, slot_count]: the row's count column, clamped
// like the reference's count_observations[:, i].long().clamp_(0, capacity); every slot without a count column.
template <class Value>
__device__ __forceinline__ int obs_valid_count(const SpcObsBlock &obs, const Value *row) {
    if (obs.count_column < 0) return obs.slot_count;
    int count = (int) obs_value_to_f32(row[obs.count_column]);
    return min(max(count, 0), obs.slot_count);
}

// Feature `feature` of slot `slot`, after the one-hot expansion of traffic-control type and state.
template <class Value>
__device__ __forceinline__ float obs_feature(const SpcObsBlock &obs, const Value *row, int slot, int feature) {
    const Value *slot_values = row + obs.column_offset + slot * obs.raw_feature_count;
    int continuous_count = obs.one_hot_type_count > 0 ? obs.raw_feature_count - 2 : obs.raw_feature_count;
    if (feature < continuous_count) return obs_value_to_f32(slot_values[feature]);
    int one_hot_index = feature - continuous_count;
    if (one_hot_index < obs.one_hot_type_count) {
        return (int) obs_value_to_f32(slot_values[continuous_count]) == one_hot_index ? 1.0f : 0.0f;
    }
    one_hot_index -= obs.one_hot_type_count;
    return (int) obs_value_to_f32(slot_values[continuous_count + 1]) == one_hot_index ? 1.0f : 0.0f;
}

// ---- prepared encoder inputs (SpcSlotInput)

// Number of valid slots of batch row batch_row, in [0, slot_count].
__device__ __forceinline__ int input_valid_count(const SpcSlotInput &input, int64_t batch_row) {
    return input.counts != nullptr ? input.counts[batch_row] : input.slot_count;
}
