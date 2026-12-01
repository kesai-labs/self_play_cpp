// Muon on one weight matrix (the trainer's optimizer of the hidden layers' weights; ppo_update.hpp picks the matrices
// and runs AdamW on everything else). Keller Jordan et al. 2024 (kellerjordan.github.io/posts/muon),
// in the form of torch.optim.Muon (PyTorch 2.12, torch/optim/_muon.py) with nesterov=True:
//   g = clipped gradient                       (clip_grad_norm_ over the matrix's clipping group, as for AdamW)
//   m = lerp(m, g, 1 - momentum)               (the momentum buffer, an exponential mean)
//   u = lerp(g, m, momentum)                   (Nesterov)
//   X = bf16(u) / max(||bf16(u)||_F, 1e-7)     (in bf16; singular values at most 1)
//   X = a X + (b G + c G G) X, G = X X^T       (Newton-Schulz, a few steps of bf16 products with float32 sums; a matrix
//                                               with more rows than columns is iterated as its transpose)
//   W = W (1 - lr wd) - lr update_rms sqrt(max(rows, cols)) X
// The iteration pushes every singular value of X towards 1 while it keeps the singular vectors, so the step is the
// update's nearest semi-orthogonal matrix, of which every element has an RMS of 1 / sqrt(max(rows, cols)): the factor
// makes the step's RMS update_rms * lr per element whatever the shape. That is Moonshot's rule (arXiv 2502.16982,
// torch's adjust_lr_fn "match_rms_adamw" with update_rms 0.2), which lets Muon reuse AdamW's learning rate and weight
// decay. Element-wise arithmetic as torch's CUDA kernels compute it (gpu_api.h, spc_muon_*), the products as
// torch.addmm does (linear.hpp, matmul_bf16).
//
// Differences from torch.optim.Muon: the coefficients of the iteration are a parameter (the trainer uses PufferLib
// 5.0's schedule, NEWTON_SCHULZ_PUFFERLIB below), update_rms replaces the constant 0.2, the norm of the update is summed
// in float64 (torch: float32), and the products' float32 sums may be added in another order than PyTorch's cuBLAS calls
// add them (tests/gpu/test_muon.cpp measures how far that moves the result).
#pragma once

#include "gpu/device.hpp"

#include <array>
#include <cstdint>
#include <span>

namespace spc::gpu {

// One step of the Newton-Schulz iteration: X <- a X + (b G + c G G) X with G = X X^T. Each singular value s of X goes to
// a s + b s^3 + c s^5.
struct NewtonSchulzStep {
    double a = 0.0, b = 0.0, c = 0.0;
};

// torch.optim.Muon's default (Keller Jordan's coefficients, chosen for the largest slope at 0), five times. A singular
// value of the normalised input (at most 1) of at least 3e-3 ends between 0.68 and 1.20, one of at least 1e-2 between
// 0.68 and 1.13; the iteration does not converge to 1 (the steepest start costs that).
inline constexpr std::array<NewtonSchulzStep, 5> NEWTON_SCHULZ_TORCH = {{
    {3.4445, -4.7750, 2.0315},
    {3.4445, -4.7750, 2.0315},
    {3.4445, -4.7750, 2.0315},
    {3.4445, -4.7750, 2.0315},
    {3.4445, -4.7750, 2.0315},
}};

// PufferLib 5.0's schedule (src/algo.cu, ns_coeffs, at commit ea7f9893 of its 5.0 branch): a triple per step, the same
// cost. A singular value of at least 1e-2 ends between 0.978 and 1.032, one of at least 3e-3 between 0.978 and 1.145,
// inputs between 0.95 and 1.05 between 0.978 and 1.028; below 1e-3 both schedules leave about 490 times the input. The
// trainer's choice: much closer to orthogonal than torch's at the same cost. (DeepSeek-V4, arXiv 2606.19348, runs eight
// of torch's steps and two of (2, -1.5, 0.5), which end within about 0.1 % of 1, at twice the cost.)
inline constexpr std::array<NewtonSchulzStep, 5> NEWTON_SCHULZ_PUFFERLIB = {{
    {4.0848, -6.8946, 2.9270},
    {3.9505, -6.3029, 2.6377},
    {3.7418, -5.5913, 2.3037},
    {2.8769, -3.1427, 1.2046},
    {2.8366, -3.0525, 1.2012},
}};

// torch.optim.Muon's eps: the smallest divisor of the normalisation
inline constexpr float MUON_NORM_EPS = 1e-7f;

// Scratch of muon_step for matrices of at most max_element_count values whose shorter side is at most max_short_side.
struct MuonWorkspace {
    uint16_t *x[2] = {nullptr, nullptr};  // bf16 [max_element_count] each: the iterate and the next, [rows][cols]
    uint16_t *gram = nullptr;             // bf16 [max_short_side^2]: G
    uint16_t *polynomial = nullptr;       // bf16 [max_short_side^2]: b G + c G G
    double *partial_scratch = nullptr;    // f64 [spc_reduce_partial_count(max_element_count)]
    double *sum_squares = nullptr;        // f64 [1]: of the bf16 update, for the normalisation
    int64_t max_element_count = 0;
    int max_short_side = 0;
};
void muon_workspace_create(Device &device, MuonWorkspace &workspace, int64_t max_element_count, int max_short_side);

struct MuonStep {
    float *params = nullptr;                    // device f32 [rows][cols], PyTorch's layout
    const float *grads = nullptr;               // device f32 [rows][cols]
    float *momentum_buffer = nullptr;           // device f32 [rows][cols]
    const double *grad_sum_squares = nullptr;   // device f64 [1]: the squared norm of the gradient's clipping group
    int rows = 0, cols = 0;
    float max_grad_norm = 0.0f;                 // clip_grad_norm_'s max_norm; <= 0: no clipping
    double momentum = 0.95;
    double learning_rate = 0.0;
    double weight_decay = 0.0;
    double update_rms = 0.2;
    std::span<const NewtonSchulzStep> schedule;
};

// Enqueues one Muon step on the device's stream. Returns the workspace buffer that holds the orthogonalised update X
// (bf16 [rows][cols], before the factor), valid until the workspace's next use.
const uint16_t *muon_step(Device &device, MuonWorkspace &workspace, const MuonStep &step);

// The iteration alone: runs schedule on workspace.x[0] (bf16 [rows][cols], normalised) and returns the buffer that
// holds the result (x[0] or x[1]).
const uint16_t *muon_newton_schulz(Device &device, MuonWorkspace &workspace, int rows, int cols,
                                   std::span<const NewtonSchulzStep> schedule);

// Batched Muon across all hidden matrices: one fused launch each for momentum, norm reduction, normalization and
// apply, plus one captured multi-stream CUDA graph that runs all matrices' Newton-Schulz iterations concurrently.
struct MuonBatchMatrix {
    float *params = nullptr;
    const float *grads = nullptr;
    float *momentum_buffer = nullptr;
    const double *grad_sum_squares = nullptr;
    int rows = 0, cols = 0;
};

struct MuonBatchWorkspace {
    uint16_t *x[2] = {nullptr, nullptr};
    uint16_t *gram = nullptr;
    uint16_t *polynomial = nullptr;
    double *partial_scratch = nullptr;
    double *sum_squares = nullptr;
    SpcMuonBatchEntry *entries = nullptr;
    void *lt_workspace = nullptr;
    int32_t entry_count = 0;
    int32_t total_blocks = 0;
    cudaGraphExec_t graph_exec = nullptr;
};

void muon_batch_create(Device &device, MuonBatchWorkspace &workspace, std::span<const MuonBatchMatrix> matrices,
                       std::span<const NewtonSchulzStep> schedule);
void muon_batch_step(Device &device, const MuonBatchWorkspace &workspace, float max_grad_norm, double momentum,
                     double learning_rate, double weight_decay, double update_rms);

}  // namespace spc::gpu
