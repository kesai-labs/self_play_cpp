#include "gpu/linear.hpp"

#include "gpu/gpu_api.h"

#include <cublasLt.h>

namespace spc::gpu {

namespace {

constexpr float ONE = 1.0f;
constexpr float ZERO = 0.0f;

}  // namespace

// A cuBLASLt plan for one product C (m x n) = op(A) * op(B) [+ bias], column-major, one per distinct shape.
struct LtPlan {
    cudaDataType data_type;    // of A and B
    cudaDataType result_type;  // of C and of the bias
    cublasOperation_t op_a, op_b;
    int m, n, k;
    int b_ld;                     // leading dimension of the stored B (its rows when the columns are contiguous)
    bool f32_reduction;           // only algorithms that add partial products in float32 (or do not split at all)
    cublasLtEpilogue_t epilogue;  // CUBLASLT_EPILOGUE_DEFAULT, _BIAS, _RELU, _RELU_BIAS, _DRELU or _BGRADB
    cublasLtMatmulDesc_t operation;
    cublasLtMatrixLayout_t a_layout, b_layout, c_layout;
    cublasLtMatmulHeuristicResult_t heuristic;
    void *workspace;         // the scratch memory this plan's calls use: LtState::workspace or ::reduction_workspace
    size_t workspace_bytes;
};

struct LtState {
    cublasLtHandle_t handle = nullptr;
    void *workspace = nullptr;  // device, Device::lt_workspace_bytes
    // device, REDUCTION_WORKSPACE_BYTES, or null until linear_reserve_reduction_workspace: for the products whose
    // k dimension cuBLASLt splits into row groups that it reduces in float32 (the weight gradient with BGRADB)
    void *reduction_workspace = nullptr;
    std::vector<LtPlan> plans;
};

// Scratch memory for a float32 reduction over row groups: one float32 copy of C per group. cuBLASLt's first choice
// for the weight gradient of a 393,216-row chunk is 13 groups for the first trunk layer (1152 x 1024: 61 MB) and
// 20 for the others (1024 x 1024: 84 MB) on an RTX PRO 6000. With the 32 MiB that the other products get (PyTorch's
// limit, which keeps their algorithms PyTorch's) it would fall back to 6 or 7 groups, which is 0.9 ms slower per
// product, or, if allowed, to a reduction in bf16.
constexpr size_t REDUCTION_WORKSPACE_BYTES = (size_t) 128 << 20;

namespace {

LtState &lt_state(Device &device) {
    if (device.lt_state == nullptr) {
        LtState *state = new LtState;
        SPC_CUBLAS(cublasLtCreate(&state->handle));
        state->workspace = device_alloc_bytes(device, device.lt_workspace_bytes, "cublasLt workspace");
        device.lt_state = state;
    }
    return *device.lt_state;
}

// The descriptors are host objects that cuBLASLt reads when a product is enqueued (PyTorch destroys its own right
// after each call), so a plan can go while products made from it still run on the GPU.
void destroy_plan(LtPlan &plan) {
    cublasLtMatmulDescDestroy(plan.operation);
    cublasLtMatrixLayoutDestroy(plan.a_layout);
    cublasLtMatrixLayoutDestroy(plan.b_layout);
    cublasLtMatrixLayoutDestroy(plan.c_layout);
}

void *reduction_workspace(Device &device) {
    LtState &state = lt_state(device);
    if (state.reduction_workspace == nullptr) {
        state.reduction_workspace = device_alloc_bytes(device, REDUCTION_WORKSPACE_BYTES, "cublasLt reduction workspace");
    }
    return state.reduction_workspace;
}

// Epilogues with a bias pointer: the bias they add, or for BGRADB the buffer the bias gradient is written to.
bool epilogue_has_bias(cublasLtEpilogue_t epilogue) {
    return epilogue == CUBLASLT_EPILOGUE_BIAS || epilogue == CUBLASLT_EPILOGUE_RELU_BIAS ||
           epilogue == CUBLASLT_EPILOGUE_BGRADB;
}

// Epilogues that read a ReLU bit mask of C (gpu_api.h, spc_relu_mask_row_bits) through the aux pointer.
bool epilogue_reads_relu_mask(cublasLtEpilogue_t epilogue) { return epilogue == CUBLASLT_EPILOGUE_DRELU; }

// The epilogues of the ReLU trunk, which PyTorch has no counterpart for. Their algorithm is restricted to
// reductions in float32 (the compute type): when cuBLASLt splits the k dimension it may otherwise add the partial
// products in the output type (bf16), which two of its three reduction schemes do (INPLACE and OUTPUT_TYPE).
bool epilogue_needs_f32_reduction(cublasLtEpilogue_t epilogue) {
    return epilogue == CUBLASLT_EPILOGUE_DRELU || epilogue == CUBLASLT_EPILOGUE_BGRADB;
}

// b_ld: the leading dimension of the stored B, at least its row count (0: its row count). f32_reduction: refuse
// algorithms that add partial products in the output type (always so for the epilogues of
// epilogue_needs_f32_reduction).
const LtPlan &lt_plan(Device &device, cudaDataType data_type, cudaDataType result_type, cublasOperation_t op_a,
                      cublasOperation_t op_b, int m, int n, int k, cublasLtEpilogue_t epilogue, int b_ld,
                      bool f32_reduction) {
    LtState &state = lt_state(device);
    f32_reduction = f32_reduction || epilogue_needs_f32_reduction(epilogue);
    // stored (untransposed) shapes of A and B
    const int a_rows = op_a == CUBLAS_OP_N ? m : k, a_cols = op_a == CUBLAS_OP_N ? k : m;
    const int b_rows = op_b == CUBLAS_OP_N ? k : n, b_cols = op_b == CUBLAS_OP_N ? n : k;
    if (b_ld == 0) b_ld = b_rows;
    SPC_CHECK(b_ld >= b_rows, "leading dimension {} is below the {} rows of B", b_ld, b_rows);
    for (const LtPlan &plan : state.plans) {
        if (plan.data_type == data_type && plan.result_type == result_type && plan.op_a == op_a &&
            plan.op_b == op_b && plan.m == m && plan.n == n && plan.k == k && plan.b_ld == b_ld &&
            plan.f32_reduction == f32_reduction && plan.epilogue == epilogue) {
            return plan;
        }
    }
    LtPlan plan{};
    plan.data_type = data_type;
    plan.result_type = result_type;
    plan.op_a = op_a;
    plan.op_b = op_b;
    plan.m = m;
    plan.n = n;
    plan.k = k;
    plan.b_ld = b_ld;
    plan.f32_reduction = f32_reduction;
    plan.epilogue = epilogue;
    SPC_CUBLAS(cublasLtMatmulDescCreate(&plan.operation, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    SPC_CUBLAS(cublasLtMatmulDescSetAttribute(plan.operation, CUBLASLT_MATMUL_DESC_TRANSA, &op_a, sizeof op_a));
    SPC_CUBLAS(cublasLtMatmulDescSetAttribute(plan.operation, CUBLASLT_MATMUL_DESC_TRANSB, &op_b, sizeof op_b));
    if (epilogue != CUBLASLT_EPILOGUE_DEFAULT) {
        SPC_CUBLAS(cublasLtMatmulDescSetAttribute(plan.operation, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof epilogue));
    }
    if (epilogue_has_bias(epilogue)) {
        // the heuristic wants a bias pointer to be set; the real one is set before every call
        const void *no_bias = nullptr;
        SPC_CUBLAS(cublasLtMatmulDescSetAttribute(plan.operation, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &no_bias, sizeof no_bias));
    }
    if (epilogue_reads_relu_mask(epilogue)) {
        // likewise the mask pointer; the mask's leading dimension is in bits per column of C (m values)
        const void *no_mask = nullptr;
        const int64_t mask_row_bits = spc_relu_mask_row_bits(m);
        SPC_CUBLAS(cublasLtMatmulDescSetAttribute(plan.operation, CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_POINTER, &no_mask, sizeof no_mask));
        SPC_CUBLAS(cublasLtMatmulDescSetAttribute(plan.operation, CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_LD, &mask_row_bits, sizeof mask_row_bits));
    }
    SPC_CUBLAS(cublasLtMatrixLayoutCreate(&plan.a_layout, data_type, a_rows, a_cols, a_rows));
    SPC_CUBLAS(cublasLtMatrixLayoutCreate(&plan.b_layout, data_type, b_rows, b_cols, b_ld));
    SPC_CUBLAS(cublasLtMatrixLayoutCreate(&plan.c_layout, result_type, m, n, m));
    cublasLtMatmulPreference_t preference;
    SPC_CUBLAS(cublasLtMatmulPreferenceCreate(&preference));
    // the weight gradient (k = the chunk's rows, split into groups) gets the reduction workspace, everything else
    // the workspace of PyTorch's size
    const bool reduces_row_groups = epilogue == CUBLASLT_EPILOGUE_BGRADB;
    plan.workspace = reduces_row_groups ? reduction_workspace(device) : state.workspace;
    plan.workspace_bytes = reduces_row_groups ? REDUCTION_WORKSPACE_BYTES : device.lt_workspace_bytes;
    const size_t workspace_bytes = plan.workspace_bytes;
    SPC_CUBLAS(cublasLtMatmulPreferenceSetAttribute(preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                    &workspace_bytes, sizeof workspace_bytes));
    if (f32_reduction) {
        // the mask filters the split-K algorithms; an algorithm without a reduction (NONE) passes any mask
        const uint32_t allowed_schemes = CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
        SPC_CUBLAS(cublasLtMatmulPreferenceSetAttribute(preference, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,
                                                        &allowed_schemes, sizeof allowed_schemes));
    }
    int result_count = 0;
    SPC_CUBLAS(cublasLtMatmulAlgoGetHeuristic(state.handle, plan.operation, plan.a_layout, plan.b_layout, plan.c_layout,
                                              plan.c_layout, preference, 1, &plan.heuristic, &result_count));
    SPC_CHECK(result_count == 1, "cuBLASLt found no algorithm for a {} x {} x {} product", m, n, k);
    SPC_CHECK(plan.heuristic.workspaceSize <= workspace_bytes);
    if (f32_reduction) {
        uint32_t reduction_scheme = 0;
        size_t written = 0;
        SPC_CUBLAS(cublasLtMatmulAlgoConfigGetAttribute(&plan.heuristic.algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,
                                                        &reduction_scheme, sizeof reduction_scheme, &written));
        SPC_CHECK(reduction_scheme == CUBLASLT_REDUCTION_SCHEME_NONE ||
                      reduction_scheme == CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE,
                  "cuBLASLt chose reduction scheme {} (not a float32 reduction) for a {} x {} x {} product",
                  reduction_scheme, m, n, k);
    }
    SPC_CUBLAS(cublasLtMatmulPreferenceDestroy(preference));
    // A full cache is emptied (LINEAR_MAX_PLANS, linear.hpp). No reference into it outlives the call that asked for
    // the plan.
    if (state.plans.size() >= LINEAR_MAX_PLANS) {
        for (LtPlan &old_plan : state.plans) destroy_plan(old_plan);
        state.plans.clear();
    }
    state.plans.push_back(plan);
    return state.plans.back();
}

// C = epilogue(op(A) * op(B) + beta * C [+ bias]); bias (of C's type) must be given exactly when the epilogue has
// one (BGRADB writes to it), relu_mask exactly when the epilogue reads one. A and B have data_type, C has
// result_type.
void lt_matmul(Device &device, cudaDataType data_type, cudaDataType result_type, cublasOperation_t op_a,
               cublasOperation_t op_b, int m, int n, int k, const void *a, const void *b, void *c, const void *bias,
               float beta, cublasLtEpilogue_t epilogue, const void *relu_mask = nullptr, int b_ld = 0,
               bool f32_reduction = false) {
    SPC_CHECK((bias != nullptr) == epilogue_has_bias(epilogue));
    SPC_CHECK((relu_mask != nullptr) == epilogue_reads_relu_mask(epilogue));
    const LtPlan &plan = lt_plan(device, data_type, result_type, op_a, op_b, m, n, k, epilogue, b_ld, f32_reduction);
    LtState &state = *device.lt_state;
    if (bias != nullptr) {
        SPC_CUBLAS(cublasLtMatmulDescSetAttribute(plan.operation, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof bias));
    }
    if (relu_mask != nullptr) {
        SPC_CUBLAS(cublasLtMatmulDescSetAttribute(plan.operation, CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_POINTER, &relu_mask,
                                                  sizeof relu_mask));
    }
    SPC_CUBLAS(cublasLtMatmul(state.handle, plan.operation, &ONE, a, plan.a_layout, b, plan.b_layout, &beta, c,
                              plan.c_layout, c, plan.c_layout, &plan.heuristic.algo, plan.workspace,
                              plan.workspace_bytes, device.stream));
}

}  // namespace

size_t linear_plan_count(const Device &device) {
    return device.lt_state == nullptr ? 0 : device.lt_state->plans.size();
}

void lt_state_destroy(Device &device) {
    LtState *state = device.lt_state;
    if (state == nullptr) return;
    for (LtPlan &plan : state->plans) destroy_plan(plan);
    cublasLtDestroy(state->handle);
    delete state;
    device.lt_state = nullptr;
}

// Forward: C^T (out x rows) = W (stored in x out, transposed) * X^T (in x rows) + bias
void linear_forward_bf16(Device &device, const uint16_t *weight, const uint16_t *bias, int in_width, int out_width,
                         const uint16_t *in, uint16_t *out, int rows) {
    lt_matmul(device, CUDA_R_16BF, CUDA_R_16BF, CUBLAS_OP_T, CUBLAS_OP_N, out_width, rows, in_width, weight, in, out,
              bias, 0.0f, CUBLASLT_EPILOGUE_BIAS);
}

void linear_forward_bf16_strided(Device &device, const uint16_t *weight, const uint16_t *bias, int in_width,
                                 int out_width, const uint16_t *in, int in_row_stride, uint16_t *out, int rows) {
    SPC_CHECK(in_row_stride >= in_width, "row stride {} is below the width {}", in_row_stride, in_width);
    lt_matmul(device, CUDA_R_16BF, CUDA_R_16BF, CUBLAS_OP_T, CUBLAS_OP_N, out_width, rows, in_width, weight, in, out,
              bias, 0.0f, CUBLASLT_EPILOGUE_BIAS, nullptr, in_row_stride);
}

void linear_forward_relu_bf16(Device &device, const uint16_t *weight, const uint16_t *bias, int in_width, int out_width,
                              const uint16_t *in, uint16_t *out, int rows) {
    lt_matmul(device, CUDA_R_16BF, CUDA_R_16BF, CUBLAS_OP_T, CUBLAS_OP_N, out_width, rows, in_width, weight, in, out,
              bias, 0.0f, CUBLASLT_EPILOGUE_RELU_BIAS);
}

void linear_forward_relu_bf16_f32_sums(Device &device, const uint16_t *weight, const uint16_t *bias, int in_width,
                                       int out_width, const uint16_t *in, uint16_t *out, int rows) {
    lt_matmul(device, CUDA_R_16BF, CUDA_R_16BF, CUBLAS_OP_T, CUBLAS_OP_N, out_width, rows, in_width, weight, in, out,
              bias, 0.0f, CUBLASLT_EPILOGUE_RELU_BIAS, nullptr, 0, true);
}

void linear_forward_f32(Device &device, const float *weight, const float *bias, int in_width, int out_width,
                        const float *in, float *out, int rows) {
    lt_matmul(device, CUDA_R_32F, CUDA_R_32F, CUBLAS_OP_T, CUBLAS_OP_N, out_width, rows, in_width, weight, in, out,
              bias, 0.0f, CUBLASLT_EPILOGUE_BIAS);
}

void linear_forward_relu_f32(Device &device, const float *weight, const float *bias, int in_width, int out_width,
                             const float *in, float *out, int rows) {
    lt_matmul(device, CUDA_R_32F, CUDA_R_32F, CUBLAS_OP_T, CUBLAS_OP_N, out_width, rows, in_width, weight, in, out,
              bias, 0.0f, CUBLASLT_EPILOGUE_RELU_BIAS);
}

// Smallest piece first: out = low product + bias, += middle product, = relu(that + high product).
void linear_forward_relu_bf16x3(Device &device, const uint16_t *weight_high, const uint16_t *weight_middle,
                                const uint16_t *weight_low, const float *bias, int in_width, int out_width,
                                const uint16_t *in, float *out, int rows) {
    lt_matmul(device, CUDA_R_16BF, CUDA_R_32F, CUBLAS_OP_T, CUBLAS_OP_N, out_width, rows, in_width, weight_low, in, out,
              bias, 0.0f, CUBLASLT_EPILOGUE_BIAS);
    lt_matmul(device, CUDA_R_16BF, CUDA_R_32F, CUBLAS_OP_T, CUBLAS_OP_N, out_width, rows, in_width, weight_middle, in,
              out, nullptr, 1.0f, CUBLASLT_EPILOGUE_DEFAULT);
    lt_matmul(device, CUDA_R_16BF, CUDA_R_32F, CUBLAS_OP_T, CUBLAS_OP_N, out_width, rows, in_width, weight_high, in, out,
              nullptr, 1.0f, CUBLASLT_EPILOGUE_RELU);
}

// Input gradient: dX^T (in x rows) = W^T (stored in x out) * dZ^T (out x rows)
void linear_backward_input_bf16(Device &device, const uint16_t *weight, int in_width, int out_width,
                                const uint16_t *grad_out, uint16_t *grad_in, int rows) {
    SPC_CUBLAS(cublasGemmEx(device.cublas, CUBLAS_OP_N, CUBLAS_OP_N, in_width, rows, out_width, &ONE, weight,
                            CUDA_R_16BF, in_width, grad_out, CUDA_R_16BF, out_width, &ZERO, grad_in, CUDA_R_16BF,
                            in_width, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

// The same product through cuBLASLt with the DRELU epilogue, which zeroes the values whose mask bit is clear.
void linear_backward_input_drelu_bf16(Device &device, const uint16_t *weight, int in_width, int out_width,
                                      const uint16_t *grad_out, const uint8_t *input_relu_mask, uint16_t *grad_in,
                                      int rows) {
    lt_matmul(device, CUDA_R_16BF, CUDA_R_16BF, CUBLAS_OP_N, CUBLAS_OP_N, in_width, rows, out_width, weight, grad_out,
              grad_in, nullptr, 0.0f, CUBLASLT_EPILOGUE_DRELU, input_relu_mask);
}

void linear_backward_input_f32(Device &device, const float *weight, int in_width, int out_width,
                               const float *grad_out, float *grad_in, int rows) {
    SPC_CUBLAS(cublasSgemm(device.cublas, CUBLAS_OP_N, CUBLAS_OP_N, in_width, rows, out_width, &ONE, weight, in_width,
                           grad_out, out_width, &ZERO, grad_in, in_width));
}

// Weight gradient: dW^T (in x out) = X^T (in x rows) * dZ (rows x out, stored out x rows, transposed)
void linear_backward_weight_bf16(Device &device, const uint16_t *in, int in_width, int out_width,
                                 const uint16_t *grad_out, uint16_t *grad_weight, int rows) {
    linear_backward_weight_bf16_strided(device, in, in_width, out_width, grad_out, out_width, grad_weight, rows);
}

void linear_backward_weight_bf16_strided(Device &device, const uint16_t *in, int in_width, int out_width,
                                         const uint16_t *grad_out, int grad_out_row_stride, uint16_t *grad_weight,
                                         int rows) {
    SPC_CHECK(grad_out_row_stride >= out_width, "row stride {} is below the width {}", grad_out_row_stride, out_width);
    SPC_CUBLAS(cublasGemmEx(device.cublas, CUBLAS_OP_N, CUBLAS_OP_T, in_width, out_width, rows, &ONE, in, CUDA_R_16BF,
                            in_width, grad_out, CUDA_R_16BF, grad_out_row_stride, &ZERO, grad_weight, CUDA_R_16BF,
                            in_width, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

void linear_reserve_reduction_workspace(Device &device) { reduction_workspace(device); }

// The weight gradient through cuBLASLt with the BGRADB epilogue: the sums of B (grad_out) over the product's k
// dimension (the rows) land in the bias buffer.
void linear_backward_weight_bias_bf16(Device &device, const uint16_t *in, int in_width, int out_width,
                                      const uint16_t *grad_out, uint16_t *grad_weight, uint16_t *grad_bias, int rows) {
    lt_matmul(device, CUDA_R_16BF, CUDA_R_16BF, CUBLAS_OP_N, CUBLAS_OP_T, in_width, out_width, rows, in, grad_out,
              grad_weight, grad_bias, 0.0f, CUBLASLT_EPILOGUE_BGRADB);
}

void linear_backward_weight_f32(Device &device, const float *in, int in_width, int out_width, const float *grad_out,
                                float *grad_weight, int rows) {
    SPC_CUBLAS(cublasSgemm(device.cublas, CUBLAS_OP_N, CUBLAS_OP_T, in_width, out_width, rows, &ONE, in, in_width,
                           grad_out, out_width, &ONE, grad_weight, in_width));
}

void matmul_bf16(Device &device, bool transpose_a, bool transpose_b, int m, int n, int k, float alpha,
                 const uint16_t *a, const uint16_t *b, float beta, const uint16_t *c, uint16_t *d) {
    SPC_CHECK(m >= 1 && n >= 1 && k >= 1, "a {} x {} x {} product", m, n, k);
    SPC_CHECK(c != nullptr && d != nullptr && d != a && d != b);
    const cublasOperation_t op_a = transpose_a ? CUBLAS_OP_T : CUBLAS_OP_N;
    const cublasOperation_t op_b = transpose_b ? CUBLAS_OP_T : CUBLAS_OP_N;
    const LtPlan &plan = lt_plan(device, CUDA_R_16BF, CUDA_R_16BF, op_a, op_b, m, n, k, CUBLASLT_EPILOGUE_DEFAULT, 0, true);
    SPC_CUBLAS(cublasLtMatmul(device.lt_state->handle, plan.operation, &alpha, a, plan.a_layout, b, plan.b_layout, &beta,
                              c, plan.c_layout, d, plan.c_layout, &plan.heuristic.algo, plan.workspace,
                              plan.workspace_bytes, device.stream));
}

size_t matmul_bf16_prepare(Device &device, bool transpose_a, bool transpose_b, int m, int n, int k) {
    SPC_CHECK(m >= 1 && n >= 1 && k >= 1, "a {} x {} x {} product", m, n, k);
    const cublasOperation_t op_a = transpose_a ? CUBLAS_OP_T : CUBLAS_OP_N;
    const cublasOperation_t op_b = transpose_b ? CUBLAS_OP_T : CUBLAS_OP_N;
    const LtPlan &plan = lt_plan(device, CUDA_R_16BF, CUDA_R_16BF, op_a, op_b, m, n, k, CUBLASLT_EPILOGUE_DEFAULT, 0, true);
    return plan.heuristic.workspaceSize;
}

void matmul_bf16_on_stream(Device &device, cudaStream_t stream, void *workspace, size_t workspace_bytes,
                           bool transpose_a, bool transpose_b, int m, int n, int k, float alpha, const uint16_t *a,
                           const uint16_t *b, float beta, const uint16_t *c, uint16_t *d) {
    SPC_CHECK(m >= 1 && n >= 1 && k >= 1, "a {} x {} x {} product", m, n, k);
    SPC_CHECK(c != nullptr && d != nullptr && d != a && d != b);
    const cublasOperation_t op_a = transpose_a ? CUBLAS_OP_T : CUBLAS_OP_N;
    const cublasOperation_t op_b = transpose_b ? CUBLAS_OP_T : CUBLAS_OP_N;
    const LtPlan &plan = lt_plan(device, CUDA_R_16BF, CUDA_R_16BF, op_a, op_b, m, n, k, CUBLASLT_EPILOGUE_DEFAULT, 0, true);
    SPC_CHECK(plan.heuristic.workspaceSize <= workspace_bytes,
              "matmul_bf16_on_stream workspace {} < required {}", workspace_bytes, plan.heuristic.workspaceSize);
    SPC_CUBLAS(cublasLtMatmul(device.lt_state->handle, plan.operation, &alpha, a, plan.a_layout, b, plan.b_layout, &beta,
                              c, plan.c_layout, d, plan.c_layout, &plan.heuristic.algo, workspace, workspace_bytes,
                              stream));
}

}  // namespace spc::gpu
