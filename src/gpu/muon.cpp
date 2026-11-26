#include "gpu/muon.hpp"

#include "gpu/linear.hpp"

#include <algorithm>
#include <cmath>

namespace spc::gpu {

void muon_workspace_create(Device &device, MuonWorkspace &workspace, int64_t max_element_count, int max_short_side) {
    SPC_CHECK(max_element_count >= 1 && max_short_side >= 1 && max_short_side <= max_element_count,
              "a Muon workspace for {} values with a shorter side of {}", max_element_count, max_short_side);
    workspace.max_element_count = max_element_count;
    workspace.max_short_side = max_short_side;
    for (uint16_t *&buffer : workspace.x) buffer = device_alloc<uint16_t>(device, max_element_count, "muon.iterate");
    const int64_t square = (int64_t) max_short_side * max_short_side;
    workspace.gram = device_alloc<uint16_t>(device, square, "muon.gram");
    workspace.polynomial = device_alloc<uint16_t>(device, square, "muon.polynomial");
    workspace.partial_scratch =
        device_alloc<double>(device, spc_reduce_partial_count(max_element_count), "muon.partial_scratch");
    workspace.sum_squares = device_alloc<double>(device, 1, "muon.sum_squares");
}

// The products in cuBLAS's column-major terms (linear.hpp): the row-major [rows][cols] iterate in a buffer is the
// cols x rows column-major matrix V = X^T. torch iterates the wide matrix: X itself when rows <= cols, else Y = X^T
// (cols x rows, so V is Y in row-major terms).
//   rows <= cols (short side r = rows, long side l = cols):
//     G^T = V^T V                     (r x r, k = l)
//     P^T = c G^T G^T + b G^T         (P = b G + c G G; r x r)
//     X'^T = V P^T + a V              (l x r: X' = a X + P X)
//   rows > cols (r = cols, l = rows), torch on Y:
//     G^T = V V^T                     (G = Y Y^T; r x r, k = l)
//     P^T as above
//     X'^T stored = P^T^T V + a V     (r x l: Y' = a Y + P Y, and X' = Y'^T is the same buffer read row-major)
// Every buffer then holds its matrix row-major, the result in the matrix's own layout.
const uint16_t *muon_newton_schulz(Device &device, MuonWorkspace &workspace, int rows, int cols,
                                   std::span<const NewtonSchulzStep> schedule) {
    SPC_CHECK(rows >= 1 && cols >= 1 && (int64_t) rows * cols <= workspace.max_element_count &&
                  std::min(rows, cols) <= workspace.max_short_side,
              "a {} x {} matrix in a Muon workspace for {} values and a shorter side of {}", rows, cols,
              workspace.max_element_count, workspace.max_short_side);
    const bool tall = rows > cols;
    const int r = tall ? cols : rows, l = tall ? rows : cols;
    int current = 0;
    for (const NewtonSchulzStep &step : schedule) {
        const uint16_t *x = workspace.x[current];
        uint16_t *next = workspace.x[1 - current];
        // torch.addmm takes its alpha and beta as float32 scalars here (bf16 tensors compute in float32)
        const float a = (float) step.a, b = (float) step.b, c = (float) step.c;
        if (tall) {
            matmul_bf16(device, false, true, r, r, l, 1.0f, x, x, 0.0f, workspace.gram, workspace.gram);
        } else {
            matmul_bf16(device, true, false, r, r, l, 1.0f, x, x, 0.0f, workspace.gram, workspace.gram);
        }
        matmul_bf16(device, false, false, r, r, r, c, workspace.gram, workspace.gram, b, workspace.gram,
                    workspace.polynomial);
        if (tall) {
            matmul_bf16(device, true, false, r, l, r, 1.0f, workspace.polynomial, x, a, x, next);
        } else {
            matmul_bf16(device, false, false, l, r, r, 1.0f, x, workspace.polynomial, a, x, next);
        }
        current = 1 - current;
    }
    return workspace.x[current];
}

const uint16_t *muon_step(Device &device, MuonWorkspace &workspace, const MuonStep &step) {
    SPC_CHECK(step.params != nullptr && step.grads != nullptr && step.momentum_buffer != nullptr &&
              step.grad_sum_squares != nullptr && !step.schedule.empty());
    const int64_t n = (int64_t) step.rows * step.cols;
    SPC_CHECK(step.rows >= 1 && step.cols >= 1 && n <= workspace.max_element_count);
    const cudaStream_t stream = device.stream;
    // Python's arithmetic: 1 - momentum and the factors in double, handed to float32 tensor operations
    SpcMuonMomentum momentum{
        .grads = step.grads,
        .momentum_buffer = step.momentum_buffer,
        .grad_sum_squares = step.grad_sum_squares,
        .update_out = workspace.x[0],
        .partial_scratch = workspace.partial_scratch,
        .sum_squares_out = workspace.sum_squares,
        .n = n,
        .max_grad_norm = step.max_grad_norm,
        .first_weight = (float) (1.0 - step.momentum),
        .momentum = (float) step.momentum,
    };
    SPC_CUDA(spc_muon_momentum(stream, &momentum));
    SPC_CUDA(spc_muon_normalize(stream, workspace.x[0], n, workspace.sum_squares, MUON_NORM_EPS));
    const uint16_t *orthogonalized = muon_newton_schulz(device, workspace, step.rows, step.cols, step.schedule);
    // torch: adjusted_ratio = 0.2 * sqrt(max(A, B)); adjusted_lr = lr * adjusted_ratio
    const double adjusted_ratio = step.update_rms * std::sqrt((double) std::max(step.rows, step.cols));
    const float step_size = (float) (step.learning_rate * adjusted_ratio);
    const float decay_factor = (float) (1.0 - step.learning_rate * step.weight_decay);
    SPC_CUDA(spc_muon_apply(stream, step.params, orthogonalized, n, decay_factor, step_size));
    return orthogonalized;
}

}  // namespace spc::gpu
