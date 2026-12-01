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

void muon_batch_create(Device &device, MuonBatchWorkspace &workspace, std::span<const MuonBatchMatrix> matrices,
                       std::span<const NewtonSchulzStep> schedule) {
    SPC_CHECK(!matrices.empty() && !schedule.empty());
    constexpr int kThreads = 256;
    const int count = (int) matrices.size();
    workspace.entry_count = count;

    // 256-byte alignment for each matrix slice so every GEMM operand meets cuBLASLt vector alignment.
    auto align_elems = [](int64_t elems) -> int64_t { return (elems + 127) & ~int64_t{127}; };
    std::vector<int64_t> x_offsets((size_t) count), gram_offsets((size_t) count), partial_offsets((size_t) count);
    std::vector<int32_t> block_offsets((size_t) count), block_counts((size_t) count);
    int64_t total_x = 0, total_gram = 0, total_partials = 0;
    int32_t total_blocks = 0;
    size_t max_lt_ws = 0;

    for (int i = 0; i < count; ++i) {
        const MuonBatchMatrix &m = matrices[(size_t) i];
        SPC_CHECK(m.rows >= 1 && m.cols >= 1 && m.params != nullptr && m.grads != nullptr &&
                  m.momentum_buffer != nullptr && m.grad_sum_squares != nullptr);
        const int64_t n = (int64_t) m.rows * m.cols;
        const bool tall = m.rows > m.cols;
        const int r = tall ? m.cols : m.rows, l = tall ? m.rows : m.cols;
        x_offsets[(size_t) i] = total_x;
        total_x += align_elems(n);
        gram_offsets[(size_t) i] = total_gram;
        total_gram += align_elems((int64_t) r * r);
        const int32_t blocks = (int32_t) ((n + kThreads - 1) / kThreads);
        block_offsets[(size_t) i] = total_blocks;
        block_counts[(size_t) i] = blocks;
        total_blocks += blocks;
        partial_offsets[(size_t) i] = total_partials;
        total_partials += blocks;

        // Pre-warm cuBLASLt plans before CUDA graph capture and find max workspace needed by any product.
        if (tall) {
            max_lt_ws = std::max(max_lt_ws, matmul_bf16_prepare(device, false, true, r, r, l));
            max_lt_ws = std::max(max_lt_ws, matmul_bf16_prepare(device, true, false, r, l, r));
        } else {
            max_lt_ws = std::max(max_lt_ws, matmul_bf16_prepare(device, true, false, r, r, l));
            max_lt_ws = std::max(max_lt_ws, matmul_bf16_prepare(device, false, false, l, r, r));
        }
        max_lt_ws = std::max(max_lt_ws, matmul_bf16_prepare(device, false, false, r, r, r));
    }

    workspace.total_blocks = total_blocks;
    workspace.x[0] = device_alloc<uint16_t>(device, (size_t) total_x, "muon_batch.x0");
    workspace.x[1] = device_alloc<uint16_t>(device, (size_t) total_x, "muon_batch.x1");
    workspace.gram = device_alloc<uint16_t>(device, (size_t) total_gram, "muon_batch.gram");
    workspace.polynomial = device_alloc<uint16_t>(device, (size_t) total_gram, "muon_batch.polynomial");
    workspace.partial_scratch = device_alloc<double>(device, (size_t) total_partials, "muon_batch.partial_scratch");
    workspace.sum_squares = device_alloc<double>(device, (size_t) count, "muon_batch.sum_squares");

    const int final_buf = (int) (schedule.size() & 1u);
    std::vector<SpcMuonBatchEntry> host_entries((size_t) count);
    for (int i = 0; i < count; ++i) {
        const MuonBatchMatrix &m = matrices[(size_t) i];
        host_entries[(size_t) i] = SpcMuonBatchEntry{
            .params = m.params,
            .grads = m.grads,
            .momentum_buffer = m.momentum_buffer,
            .grad_sum_squares = m.grad_sum_squares,
            .x_in = workspace.x[0] + x_offsets[(size_t) i],
            .x_out = workspace.x[final_buf] + x_offsets[(size_t) i],
            .partial_scratch = workspace.partial_scratch + partial_offsets[(size_t) i],
            .sum_squares = workspace.sum_squares + i,
            .sqrt_max_side = std::sqrt((double) std::max(m.rows, m.cols)),
            .n = (int64_t) m.rows * m.cols,
            .block_offset = block_offsets[(size_t) i],
            .block_count = block_counts[(size_t) i],
        };
    }
    workspace.entries = device_alloc<SpcMuonBatchEntry>(device, (size_t) count, "muon_batch.entries");
    device_upload(device, workspace.entries, host_entries);

    // Distribute matrices across up to 8 concurrent branches inside one CUDA graph (largest FLOPs first).
    const int num_streams = std::min(count, 8);
    const size_t ws_stride = (max_lt_ws + 255) & ~size_t{255};
    if (ws_stride > 0) {
        workspace.lt_workspace = device_alloc_bytes(device, (size_t) num_streams * ws_stride, "muon_batch.lt_workspace");
    }

    std::vector<int> order((size_t) count);
    for (int i = 0; i < count; ++i) order[(size_t) i] = i;
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        const auto cost = [&](int idx) -> int64_t {
            const int r = std::min(matrices[(size_t) idx].rows, matrices[(size_t) idx].cols);
            return (int64_t) matrices[(size_t) idx].rows * matrices[(size_t) idx].cols * r;
        };
        return cost(a) > cost(b);
    });
    std::vector<int64_t> stream_load((size_t) num_streams, 0);
    std::vector<std::vector<int>> stream_matrices((size_t) num_streams);
    for (int idx : order) {
        int best = 0;
        for (int s = 1; s < num_streams; ++s) {
            if (stream_load[(size_t) s] < stream_load[(size_t) best]) best = s;
        }
        stream_matrices[(size_t) best].push_back(idx);
        const int r = std::min(matrices[(size_t) idx].rows, matrices[(size_t) idx].cols);
        stream_load[(size_t) best] += (int64_t) matrices[(size_t) idx].rows * matrices[(size_t) idx].cols * r;
    }

    cudaStream_t root_stream = nullptr;
    SPC_CUDA(cudaStreamCreateWithFlags(&root_stream, cudaStreamNonBlocking));
    std::vector<cudaStream_t> branch_streams((size_t) num_streams, nullptr);
    std::vector<cudaEvent_t> join_events((size_t) num_streams, nullptr);
    cudaEvent_t fork_event = nullptr;
    SPC_CUDA(cudaEventCreateWithFlags(&fork_event, cudaEventDisableTiming));
    for (int s = 0; s < num_streams; ++s) {
        SPC_CUDA(cudaStreamCreateWithFlags(&branch_streams[(size_t) s], cudaStreamNonBlocking));
        SPC_CUDA(cudaEventCreateWithFlags(&join_events[(size_t) s], cudaEventDisableTiming));
    }

    SPC_CUDA(cudaStreamBeginCapture(root_stream, cudaStreamCaptureModeThreadLocal));
    SPC_CUDA(cudaEventRecord(fork_event, root_stream));
    for (int s = 0; s < num_streams; ++s) {
        SPC_CUDA(cudaStreamWaitEvent(branch_streams[(size_t) s], fork_event, 0));
        void *ws = ws_stride > 0 ? static_cast<uint8_t *>(workspace.lt_workspace) + (size_t) s * ws_stride : nullptr;
        for (int idx : stream_matrices[(size_t) s]) {
            const MuonBatchMatrix &m = matrices[(size_t) idx];
            const bool tall = m.rows > m.cols;
            const int r = tall ? m.cols : m.rows, l = tall ? m.rows : m.cols;
            uint16_t *gram = workspace.gram + gram_offsets[(size_t) idx];
            uint16_t *poly = workspace.polynomial + gram_offsets[(size_t) idx];
            int current = 0;
            for (const NewtonSchulzStep &step : schedule) {
                const uint16_t *x = workspace.x[current] + x_offsets[(size_t) idx];
                uint16_t *next = workspace.x[1 - current] + x_offsets[(size_t) idx];
                const float a = (float) step.a, b = (float) step.b, c = (float) step.c;
                if (tall) {
                    matmul_bf16_on_stream(device, branch_streams[(size_t) s], ws, ws_stride, false, true, r, r, l, 1.0f,
                                          x, x, 0.0f, gram, gram);
                } else {
                    matmul_bf16_on_stream(device, branch_streams[(size_t) s], ws, ws_stride, true, false, r, r, l, 1.0f,
                                          x, x, 0.0f, gram, gram);
                }
                matmul_bf16_on_stream(device, branch_streams[(size_t) s], ws, ws_stride, false, false, r, r, r, c, gram,
                                      gram, b, gram, poly);
                if (tall) {
                    matmul_bf16_on_stream(device, branch_streams[(size_t) s], ws, ws_stride, true, false, r, l, r, 1.0f,
                                          poly, x, a, x, next);
                } else {
                    matmul_bf16_on_stream(device, branch_streams[(size_t) s], ws, ws_stride, false, false, l, r, r, 1.0f,
                                          x, poly, a, x, next);
                }
                current = 1 - current;
            }
        }
        SPC_CUDA(cudaEventRecord(join_events[(size_t) s], branch_streams[(size_t) s]));
        SPC_CUDA(cudaStreamWaitEvent(root_stream, join_events[(size_t) s], 0));
    }
    cudaGraph_t graph = nullptr;
    SPC_CUDA(cudaStreamEndCapture(root_stream, &graph));
    SPC_CUDA(cudaGraphInstantiate(&workspace.graph_exec, graph, 0));
    SPC_CUDA(cudaGraphDestroy(graph));
    device_own_graph(device, workspace.graph_exec);

    SPC_CUDA(cudaEventDestroy(fork_event));
    for (int s = 0; s < num_streams; ++s) {
        SPC_CUDA(cudaEventDestroy(join_events[(size_t) s]));
        SPC_CUDA(cudaStreamDestroy(branch_streams[(size_t) s]));
    }
    SPC_CUDA(cudaStreamDestroy(root_stream));
}

void muon_batch_step(Device &device, const MuonBatchWorkspace &workspace, float max_grad_norm, double momentum,
                     double learning_rate, double weight_decay, double update_rms) {
    SPC_CHECK(workspace.graph_exec != nullptr && workspace.entry_count > 0);
    const cudaStream_t stream = device.stream;
    SPC_CUDA(spc_muon_momentum_batch(stream, workspace.entries, workspace.entry_count, workspace.total_blocks,
                                     max_grad_norm, (float) (1.0 - momentum), (float) momentum));
    SPC_CUDA(spc_muon_normalize_batch(stream, workspace.entries, workspace.entry_count, workspace.total_blocks,
                                      MUON_NORM_EPS));
    SPC_CUDA(cudaGraphLaunch(workspace.graph_exec, stream));
    const float decay_factor = (float) (1.0 - learning_rate * weight_decay);
    SPC_CUDA(spc_muon_apply_batch(stream, workspace.entries, workspace.entry_count, workspace.total_blocks,
                                  decay_factor, learning_rate, update_rms));
}

}  // namespace spc::gpu
