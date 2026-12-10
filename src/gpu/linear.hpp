// Matrix products of the dense layers on cuBLAS / cuBLASLt, for row-major activations and PyTorch-layout weights.
//
// Buffers are row-major [rows][width]; a weight is [out][in] as in a PyTorch state_dict. cuBLAS is column-major, so
// a row-major [r][c] buffer is passed as its c x r matrix: an activation matrix as "width x rows", a weight as
// "in x out". The calls and their options mirror what PyTorch does for the same operations, which is why the
// results can be bit-identical to the reference's (tests/policy/test_policy_parity.cpp):
//   forward with bias   torch.addmm(bias, input, weight.t()) -> cublasLtMatmul with the BIAS epilogue
//   backward products   torch.mm                             -> cublasGemmEx (bf16) / cublasSgemm (f32)
// bf16 products accumulate in float32 and round once to bf16; f32 products are plain float32 (no TF32).
// Functions that PyTorch has no counterpart for: linear_forward_relu_bf16x3, and the three of the ReLU trunk, which
// move an element-wise pass over the activations into the product (cuBLASLt epilogues): linear_forward_relu_bf16,
// linear_backward_input_drelu_bf16 and linear_backward_weight_bias_bf16. What tests/gpu/test_dense.cpp pins about
// them (measured 2026-11-21, CUDA 13.0.2, RTX 5090 and RTX PRO 6000, from 7 to 393,216 rows):
//   - the first two give the bits of the plain product followed by the element-wise step, at every trunk shape
//     tried and for a bf16 head's first layer (1024 -> 256). One exception: the input gradient of a bf16 head's
//     second layer (256 <- 12 logits), where a value is a sum of 12 terms and cuBLASLt uses another kernel than
//     cublasGemmEx: from 4,099 rows on about 3 values per million are one bf16 step apart, each of the two within
//     the rounding of the exact sum (none with 1 term, the value head)
//   - the third gives the bits of cublasGemmEx while cuBLASLt uses one pass over the rows; from about 16,000 rows it
//     splits the rows into 5 to 13 parts and adds them in float32, and is then closer to the exactly rounded product
//     than cublasGemmEx (at 393,216 rows exact in 96 to 97 % of the sampled values against 39 to 49 %)
//   - neither matrix product is for narrow layers: for a result of 12 or 1 columns (a bf16 head's output layer)
//     the third takes 5.5 ms at 196,608 rows on an RTX 5090, and cublasGemmEx (0.09 ms) adds partial sums in bf16
//     there (errors of up to fifteen bf16 steps on small entries). policy_backward runs that layer's whole
//     backward pass in the kernel spc_head_output_backward_bf16 (gpu_api.h) instead, the masked input gradient
//     too (DRELU below; tests/gpu/test_dense.cpp compares the two).
//   - the forward product of a narrow layer (12 logits) is not exactly rounded for every batch size: between 32
//     and 1,024 rows (RTX 5090; 7 rows and 2,048 and more are fine, 1 output is fine at every size) cuBLASLt
//     picks an algorithm that leaves only 52 to 72 % of the outputs exactly rounded, with errors of up to tens of
//     bf16 steps. PyTorch makes the same call and gets the same bits; restricting the reduction scheme does not
//     change it. Rollout batches (16,384 rows) and update chunks (393,216) are far above that window; a
//     configuration with rollout batches of a few hundred rows and bf16 heads would compute its logits that
//     coarsely (PLAN.md section 12). The masked input gradient of that layer (DRELU, 256 <- 12) is exactly rounded
//     at every size, where cublasGemmEx, PyTorch's call, is not (63 % between 512 and 1,024 rows).
// The plans of the last two allow only algorithms whose reduction over row groups is in float32 (the compute type):
// cuBLASLt's other two reduction schemes add the groups' results in bf16, and under the 32 MiB workspace limit of
// the other products the unrestricted heuristic picks one of those for a 393,216-row weight gradient on an RTX
// PRO 6000 (found by the review of 2026-11-21: the model hashes changed when the restriction came).
// cuBLASLt's own mask-writing epilogue (RELU_AUX_BIAS) and its bias gradient inside DRELU_BGRAD are not used: the
// first is wrong by several bf16 steps below about 500 rows, the second is off by one bf16 step in half of the sums.
#pragma once

#include "gpu/device.hpp"

#include <cstddef>
#include <cstdint>

namespace spc::gpu {

// The cuBLASLt plans a device keeps: one per product, shape and row count. A training with a fixed minibatch needs a
// few dozen. One whose minibatch is all kept rows of a rollout (one optimizer step per rollout, AGENTS.md section
// 12) meets new row counts every epoch: a full cache is emptied and plans are made again when they are needed, one
// heuristic query each. A plan made again for the same shape picks the same algorithm, so results keep their bits.
constexpr size_t LINEAR_MAX_PLANS = 256;
// The plans the device holds now (for tests).
size_t linear_plan_count(const Device &device);

// out[rows][out_width] = in[rows][in_width] @ weight^T + bias   (out is overwritten)
void linear_forward_bf16(Device &device, const uint16_t *weight, const uint16_t *bias, int in_width, int out_width,
                         const uint16_t *in, uint16_t *out, int rows);
// The same for an input whose rows lie in_row_stride values apart (in_width columns of a wider row-major buffer: one
// of the shared network's two heads' hidden values, which lie side by side); in_row_stride >= in_width.
void linear_forward_bf16_strided(Device &device, const uint16_t *weight, const uint16_t *bias, int in_width,
                                 int out_width, const uint16_t *in, int in_row_stride, uint16_t *out, int rows);
void linear_forward_f32(Device &device, const float *weight, const float *bias, int in_width, int out_width,
                        const float *in, float *out, int rows);
// out = max(in @ weight^T + bias, 0): the same call with the RELU_BIAS epilogue
void linear_forward_relu_f32(Device &device, const float *weight, const float *bias, int in_width, int out_width,
                             const float *in, float *out, int rows);
void linear_forward_relu_bf16(Device &device, const uint16_t *weight, const uint16_t *bias, int in_width, int out_width,
                              const uint16_t *in, uint16_t *out, int rows);
// The same product from a plan that refuses cuBLASLt's algorithms which add partial sums in bf16 (like the plans of
// the ReLU trunk's backward epilogues above). For shapes PyTorch never asks for, where the unrestricted heuristic
// picks such an algorithm: the shared network's two heads' first layers as one product (1024 -> 256 + 256) at
// 12,288 to 49,152 rows on an RTX PRO 6000, which includes the rollout's batches (2026-11-24, job 7772: 81 to 87 %
// of the outputs exactly rounded and errors of up to 47 times the rounding allowance, where a head's own product
// 1024 -> 256 is exact at every size).
void linear_forward_relu_bf16_f32_sums(Device &device, const uint16_t *weight, const uint16_t *bias, int in_width,
                                       int out_width, const uint16_t *in, uint16_t *out, int rows);

// out = max(in @ weight^T + bias, 0) in float32 for a float32 weight and an input whose values are bf16 values,
// on the tensor cores: weight_high/middle/low are the weight's three bf16 pieces (spc_split_f32_bf16x3, their sum
// is the weight exactly), and the three bf16 products are accumulated into the float32 result. A product of two
// bf16 values is exact in float32, so the result is the float32 dot product up to the order of the float32
// additions: it differs from linear_forward_relu_f32 (sgemm) like two BLAS libraries differ, about 1e-7 of the sum
// of the terms' magnitudes, and about half of the outputs are bit-identical. On an RTX PRO 6000 it takes 0.11 ms
// for 16,384 x 1024 -> 256 against 0.19 ms for sgemm, and 3.0 against 3.4 ms for 393,216 rows.
void linear_forward_relu_bf16x3(Device &device, const uint16_t *weight_high, const uint16_t *weight_middle,
                                const uint16_t *weight_low, const float *bias, int in_width, int out_width,
                                const uint16_t *in, float *out, int rows);

// grad_in[rows][in_width] = grad_out[rows][out_width] @ weight
void linear_backward_input_bf16(Device &device, const uint16_t *weight, int in_width, int out_width,
                                const uint16_t *grad_out, uint16_t *grad_in, int rows);
void linear_backward_input_f32(Device &device, const float *weight, int in_width, int out_width,
                               const float *grad_out, float *grad_in, int rows);
// grad_in = input_relu_mask bit ? grad_out @ weight : 0, the gradient in front of the ReLU that produced the layer's
// input. input_relu_mask: the ReLU mask of that input, a [rows][in_width] matrix (gpu_api.h, spc_relu_mask_bf16).
void linear_backward_input_drelu_bf16(Device &device, const uint16_t *weight, int in_width, int out_width,
                                      const uint16_t *grad_out, const uint8_t *input_relu_mask, uint16_t *grad_in,
                                      int rows);

// grad_weight[out_width][in_width] = grad_out^T @ in, rounded to bf16 (overwrites grad_weight)
void linear_backward_weight_bf16(Device &device, const uint16_t *in, int in_width, int out_width,
                                 const uint16_t *grad_out, uint16_t *grad_weight, int rows);
// The same for a grad_out whose rows lie grad_out_row_stride values apart (out_width columns of a wider row-major
// buffer); grad_out_row_stride >= out_width.
void linear_backward_weight_bf16_strided(Device &device, const uint16_t *in, int in_width, int out_width,
                                         const uint16_t *grad_out, int grad_out_row_stride, uint16_t *grad_weight,
                                         int rows);
// grad_weight as linear_backward_weight_bf16, and grad_bias[out_width] = bf16(sum over the rows of grad_out), the
// bias gradient, from the same call (both are overwritten). For many rows cuBLASLt splits them into groups and
// adds the groups' results in float32, in scratch memory of its own (128 MiB per device):
// linear_reserve_reduction_workspace allocates it, so that a caller can do that at start-up with its other
// buffers; without that call the first product allocates it.
void linear_reserve_reduction_workspace(Device &device);
void linear_backward_weight_bias_bf16(Device &device, const uint16_t *in, int in_width, int out_width,
                                      const uint16_t *grad_out, uint16_t *grad_weight, uint16_t *grad_bias, int rows);
// grad_weight[out_width][in_width] += grad_out^T @ in
void linear_backward_weight_f32(Device &device, const float *in, int in_width, int out_width,
                                const float *grad_out, float *grad_weight, int rows);

// A general product of column-major bf16 matrices, as torch.addmm(c, a, b, beta=beta, alpha=alpha) computes it on bf16
// tensors: d = alpha * op(a) @ op(b) + beta * c, accumulated and scaled in float32, rounded to bf16 once. op(a) is
// m x k, op(b) k x n, c and d m x n; every matrix is dense (its leading dimension is its stored row count). d may be c,
// not a or b; with beta 0, c is not read (pass d). Only algorithms that add partial products in float32, as for the
// ReLU trunk's epilogues. For Muon's Newton-Schulz iteration (gpu/muon.hpp).
void matmul_bf16(Device &device, bool transpose_a, bool transpose_b, int m, int n, int k, float alpha,
                 const uint16_t *a, const uint16_t *b, float beta, const uint16_t *c, uint16_t *d);
// Pre-builds the cached cuBLASLt plan for matmul_bf16 (so later calls can be captured in a CUDA graph) and returns
// the workspace bytes required by the chosen algorithm.
size_t matmul_bf16_prepare(Device &device, bool transpose_a, bool transpose_b, int m, int n, int k);
// Runs matmul_bf16 on an explicit stream and workspace (for concurrent multi-stream / CUDA-graph execution).
void matmul_bf16_on_stream(Device &device, cudaStream_t stream, void *workspace, size_t workspace_bytes,
                           bool transpose_a, bool transpose_b, int m, int n, int k, float alpha, const uint16_t *a,
                           const uint16_t *b, float beta, const uint16_t *c, uint16_t *d);

}  // namespace spc::gpu
