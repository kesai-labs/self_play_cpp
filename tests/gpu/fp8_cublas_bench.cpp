// Times the native FP8 trunk products (src/gpu/kernels/fp8_gemm.cu) against cuBLASLt's FP8 products on the same
// operands, at the trunk's shapes: inputs 1152 (the six encoders' outputs) and 1024, outputs 1024. Not a test.
//
//   fp8_cublas_bench [rows ...]      default 393216 (the update minibatch) and 16384 (a rollout batch)
//   SPC_BENCH_CALLS=n                n timed calls per line and no warm-up (default 20 after 3); 1 for profiling
//   SPC_BENCH_ONLY=forward,input,weight   only these products (default all three)
//   SPC_BENCH_SPLITS=n               the weight gradient's splits (default spc_fp8_weight_gradient_splits)
//   SPC_BENCH_DUMP=dir               writes our weight and bias gradients to dir/weight_gradient_<in>_<out>_<rows>.bin
//                                    (bf16 bytes, weight then bias): `cmp` two kernel versions' files for equal bits
//
// Profiling on the dev PC (GPU counters are open to users there): toolchain/nsight-compute-2025.3.1.4/ncu.
//
// cuBLASLt is whichever libcublasLt.so.13 the loader finds first (the binary's runpath: the toolchain's 13.1). Run
//   LD_LIBRARY_PATH=toolchain/libcublas-13.10.0.20/lib build/release/tests/gpu/fp8_cublas_bench
// to measure cuBLAS 13.10 (CUDA 13.5), which takes FP8 operands in every layout on sm_120; 13.1 rejects the weight
// gradient's (PLAN.md, entry of 2026-11-24 14:45). On the cluster's RTX PRO 6000 nodes the binary built on the dev PC
// runs as it is, with LD_LIBRARY_PATH=/usr/local/cuda-13.4/lib64 (cuBLAS 13.8; job 7723, PLAN.md 2026-11-24 16:20).
//
// Products of one layer in -> out on `rows` rows, tensors row-major as the trunk stores them, with the cuBLAS layout
// (column-major) that computes the same matrix:
//   forward          out[r][o] = relu(2^(sx + sw) sum_i x[r][i] w[o][i] + bias[o])    TN: A = w, B = x, D [o][r]
//   input gradient   gin[r][i] = mask[r][i] ? 2^(sg + sw) sum_o g[r][o] w[o][i] : 0    NN: A = w, B = g, D [i][r]
//   weight gradient  gw[o][i] = 2^(sg + sx) sum_r g[r][o] x[r][i],                     NT: A = x, B = g, D [i][o]
//                    gb[o] = 2^sg sum_r g[r][o]
// x and w hold e4m3 codes, g e5m2 codes (the trunk's formats); the ReLU masks have the layout of spc_relu_mask_bf16,
// which is cuBLASLt's RELU_AUX / DRELU bit mask. Every line prints the mean time of one call and its rate. A line
// that cuBLAS rejects says so. "check" lines compare a cuBLAS result with ours (the same sums in another order).
#include "gpu/device.hpp"
#include "gpu/gpu_api.h"

#include <cublasLt.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <initializer_list>
#include <print>
#include <string>
#include <vector>

namespace {

constexpr int WARMUP_CALLS = 3;
constexpr int TIMED_CALLS = 20;
constexpr size_t LT_WORKSPACE_BYTES = size_t{256} << 20;

// Random codes of `format` with magnitudes in [2^-4, 2^4] or zero (no NaN or infinity), from a fixed seed.
std::vector<uint8_t> random_codes(size_t count, int32_t format, uint64_t seed) {
    std::vector<uint8_t> valid;
    for (int code = 0; code < 256; ++code) {
        const int magnitude = code & 0x7F;
        const int exponent = format == SPC_FP8_E4M3 ? magnitude >> 3 : magnitude >> 2;
        const int bias = format == SPC_FP8_E4M3 ? 7 : 15;
        const bool special = format == SPC_FP8_E4M3 ? magnitude == 0x7F : exponent == 31;
        if (!special && (magnitude == 0 || (exponent - bias >= -4 && exponent - bias < 4))) {
            valid.push_back(static_cast<uint8_t>(code));
        }
    }
    uint8_t table[256];
    for (int byte = 0; byte < 256; ++byte) table[byte] = valid[static_cast<size_t>(byte) % valid.size()];
    std::vector<uint8_t> codes(count);
    uint64_t state = seed * 0x9E3779B97F4A7C15ull + 1;
    for (size_t i = 0; i < count; i += 8) {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        for (size_t b = 0; b < 8 && i + b < count; ++b) codes[i + b] = table[(state >> (8 * b)) & 0xFF];
    }
    return codes;
}

std::vector<uint8_t> random_bytes(size_t count, uint64_t seed) {
    std::vector<uint8_t> bytes(count);
    uint64_t state = seed * 0xD1B54A32D192ED03ull + 7;
    for (size_t i = 0; i < count; ++i) {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        bytes[i] = static_cast<uint8_t>(state >> 24);
    }
    return bytes;
}

template <class Element>
Element *upload(const std::vector<Element> &host) {
    Element *device = nullptr;
    SPC_CUDA(cudaMalloc(&device, host.size() * sizeof(Element)));
    SPC_CUDA(cudaMemcpy(device, host.data(), host.size() * sizeof(Element), cudaMemcpyHostToDevice));
    return device;
}

void *device_bytes(size_t byte_count) {
    void *device = nullptr;
    SPC_CUDA(cudaMalloc(&device, byte_count));
    SPC_CUDA(cudaMemset(device, 0, byte_count));
    return device;
}

template <class Element>
std::vector<Element> download(const Element *device, size_t count) {
    std::vector<Element> host(count);
    SPC_CUDA(cudaMemcpy(host.data(), device, count * sizeof(Element), cudaMemcpyDeviceToHost));
    return host;
}

float bf16_value(uint16_t bits) { return std::bit_cast<float>(static_cast<uint32_t>(bits) << 16); }

// SPC_BENCH_CALLS=n: n timed calls and no warm-up (n = 1 under Nsight Compute: one launch of each product)
int timed_calls() {
    const char *text = std::getenv("SPC_BENCH_CALLS");
    return text != nullptr ? std::max(1, std::atoi(text)) : TIMED_CALLS;
}

// SPC_BENCH_ONLY: a comma-separated list of the products to time ("forward", "input", "weight"); unset: all
bool product_selected(const char *product) {
    const char *text = std::getenv("SPC_BENCH_ONLY");
    if (text == nullptr) return true;
    const std::string list = std::string(",") + text + ",";
    return list.find(std::string(",") + product + ",") != std::string::npos;
}

// SPC_BENCH_DUMP=dir: writes `bytes` to dir/name (nothing when unset)
void dump_bytes(const std::string &name, const std::vector<uint8_t> &bytes) {
    const char *dir = std::getenv("SPC_BENCH_DUMP");
    if (dir == nullptr) return;
    const std::string path = std::string(dir) + "/" + name;
    std::FILE *file = std::fopen(path.c_str(), "wb");
    if (file == nullptr || std::fwrite(bytes.data(), 1, bytes.size(), file) != bytes.size() || std::fclose(file) != 0) {
        std::println(stderr, "cannot write {}", path);
        std::exit(1);
    }
    std::println("  dumped {} ({} bytes)", path, bytes.size());
}

// Mean milliseconds of one call of `launch` (after WARMUP_CALLS), and prints the line.
template <class Launch>
double time_calls(cudaStream_t stream, const char *label, double flops, Launch &&launch) {
    const int calls = timed_calls();
    for (int call = 0; call < (calls == TIMED_CALLS ? WARMUP_CALLS : 0); ++call) launch();
    cudaEvent_t start, stop;
    SPC_CUDA(cudaEventCreate(&start));
    SPC_CUDA(cudaEventCreate(&stop));
    SPC_CUDA(cudaEventRecord(start, stream));
    for (int call = 0; call < calls; ++call) launch();
    SPC_CUDA(cudaEventRecord(stop, stream));
    SPC_CUDA(cudaEventSynchronize(stop));
    float total_ms = 0.0f;
    SPC_CUDA(cudaEventElapsedTime(&total_ms, start, stop));
    SPC_CUDA(cudaEventDestroy(start));
    SPC_CUDA(cudaEventDestroy(stop));
    const double ms = total_ms / calls;
    if (flops > 0.0) {
        std::println("  {:<62} {:8.3f} ms  {:6.1f} TFLOP/s", label, ms, flops / (ms * 1e-3) / 1e12);
    } else {
        std::println("  {:<62} {:8.3f} ms", label, ms);
    }
    return ms;
}

// One cuBLASLt product: D (m x n, column-major) = op(A) op(B) with FP8 operands, scales and an epilogue.
struct LtProduct {
    cublasLtMatmulDesc_t operation = nullptr;
    cublasLtMatrixLayout_t a_layout = nullptr, b_layout = nullptr, c_layout = nullptr, d_layout = nullptr;
    cublasLtMatmulHeuristicResult_t heuristic{};
    bool supported = false;
    std::string rejection;
};

struct LtSpec {
    cublasOperation_t trans_a, trans_b;
    int64_t m, n, k;
    cudaDataType_t a_type, b_type, c_type, d_type;
    cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_DEFAULT;
    const void *a_scale = nullptr, *b_scale = nullptr;
    const float *d_scale = nullptr;
    // cublasLtMatmulMatrixScale_t of a_scale and b_scale; 0: a float32 scalar each
    int32_t a_scale_mode = 0, b_scale_mode = 0;
    float *amax_d = nullptr;
    const void *bias = nullptr;  // BIAS / RELU_AUX_BIAS: bf16 [m]; BGRADB: the bias gradient's output, bf16 [n]
    void *aux = nullptr;         // RELU_AUX_BIAS: mask out; DRELU: mask in
    int64_t aux_ld = 0;
    bool reduce_in_float32_only = false;  // split-K only with float32 partial sums (deterministic, as linear.cpp)
};

LtProduct lt_product(cublasLtHandle_t handle, const LtSpec &spec) {
    LtProduct product;
    SPC_CUBLAS(cublasLtMatmulDescCreate(&product.operation, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    auto set = [&](cublasLtMatmulDescAttributes_t attribute, const auto &value) {
        SPC_CUBLAS(cublasLtMatmulDescSetAttribute(product.operation, attribute, &value, sizeof value));
    };
    set(CUBLASLT_MATMUL_DESC_TRANSA, spec.trans_a);
    set(CUBLASLT_MATMUL_DESC_TRANSB, spec.trans_b);
    set(CUBLASLT_MATMUL_DESC_EPILOGUE, spec.epilogue);
    if (spec.a_scale) set(CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, spec.a_scale);
    if (spec.b_scale) set(CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, spec.b_scale);
    if (spec.a_scale_mode != 0) set(CUBLASLT_MATMUL_DESC_A_SCALE_MODE, spec.a_scale_mode);
    if (spec.b_scale_mode != 0) set(CUBLASLT_MATMUL_DESC_B_SCALE_MODE, spec.b_scale_mode);
    if (spec.d_scale) set(CUBLASLT_MATMUL_DESC_D_SCALE_POINTER, spec.d_scale);
    if (spec.amax_d) set(CUBLASLT_MATMUL_DESC_AMAX_D_POINTER, spec.amax_d);
    if (spec.bias) {
        set(CUBLASLT_MATMUL_DESC_BIAS_POINTER, spec.bias);
        set(CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, CUDA_R_16BF);
    }
    if (spec.aux) {
        set(CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_POINTER, spec.aux);
        set(CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_LD, spec.aux_ld);
    }
    const bool a_t = spec.trans_a == CUBLAS_OP_T, b_t = spec.trans_b == CUBLAS_OP_T;
    SPC_CUBLAS(cublasLtMatrixLayoutCreate(&product.a_layout, spec.a_type, a_t ? spec.k : spec.m, a_t ? spec.m : spec.k,
                                          a_t ? spec.k : spec.m));
    SPC_CUBLAS(cublasLtMatrixLayoutCreate(&product.b_layout, spec.b_type, b_t ? spec.n : spec.k, b_t ? spec.k : spec.n,
                                          b_t ? spec.n : spec.k));
    SPC_CUBLAS(cublasLtMatrixLayoutCreate(&product.c_layout, spec.c_type, spec.m, spec.n, spec.m));
    SPC_CUBLAS(cublasLtMatrixLayoutCreate(&product.d_layout, spec.d_type, spec.m, spec.n, spec.m));
    cublasLtMatmulPreference_t preference;
    SPC_CUBLAS(cublasLtMatmulPreferenceCreate(&preference));
    const size_t workspace_bytes = LT_WORKSPACE_BYTES;
    SPC_CUBLAS(cublasLtMatmulPreferenceSetAttribute(preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                    &workspace_bytes, sizeof workspace_bytes));
    if (spec.reduce_in_float32_only) {
        const uint32_t schemes = CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
        SPC_CUBLAS(cublasLtMatmulPreferenceSetAttribute(preference, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,
                                                        &schemes, sizeof schemes));
    }
    int count = 0;
    const cublasStatus_t status =
        cublasLtMatmulAlgoGetHeuristic(handle, product.operation, product.a_layout, product.b_layout,
                                       product.c_layout, product.d_layout, preference, 1, &product.heuristic, &count);
    SPC_CUBLAS(cublasLtMatmulPreferenceDestroy(preference));
    product.supported = status == CUBLAS_STATUS_SUCCESS && count > 0;
    if (!product.supported) product.rejection = std::string("rejected: ") + cublasLtGetStatusName(status);
    return product;
}

void lt_destroy(LtProduct &product) {
    cublasLtMatrixLayoutDestroy(product.a_layout);
    cublasLtMatrixLayoutDestroy(product.b_layout);
    cublasLtMatrixLayoutDestroy(product.c_layout);
    cublasLtMatrixLayoutDestroy(product.d_layout);
    cublasLtMatmulDescDestroy(product.operation);
}

// Times a cuBLAS product (or prints why cuBLAS rejects it); returns its ms or -1.
double time_lt(cudaStream_t stream, cublasLtHandle_t handle, void *workspace, const char *label, double flops,
               const LtSpec &spec, const void *a, const void *b, const void *c, void *d) {
    LtProduct product = lt_product(handle, spec);
    double ms = -1.0;
    if (product.supported) {
        const float alpha = 1.0f, beta = 0.0f;
        ms = time_calls(stream, label, flops, [&] {
            SPC_CUBLAS(cublasLtMatmul(handle, product.operation, &alpha, a, product.a_layout, b, product.b_layout,
                                      &beta, c, product.c_layout, d, product.d_layout, &product.heuristic.algo,
                                      workspace, LT_WORKSPACE_BYTES, stream));
        });
    } else {
        std::println("  {:<62} {}", label, product.rejection);
    }
    lt_destroy(product);
    return ms;
}

// How far two bf16 tensors are apart: the fraction of differing values and the largest difference relative to the
// largest magnitude of `ours`.
void check_bf16(const char *label, const uint16_t *theirs_device, const uint16_t *ours_device, size_t count) {
    const std::vector<uint16_t> theirs = download(theirs_device, count), ours = download(ours_device, count);
    size_t differing = 0;
    double largest = 0.0, largest_difference = 0.0;
    for (size_t i = 0; i < count; ++i) {
        const double ours_value = bf16_value(ours[i]), theirs_value = bf16_value(theirs[i]);
        largest = std::max(largest, std::fabs(ours_value));
        largest_difference = std::max(largest_difference, std::fabs(ours_value - theirs_value));
        differing += theirs[i] != ours[i];
    }
    std::println("  check {:<56} {:.2f} % of values differ, largest difference {:.2e} of the largest value",
                 label, 100.0 * static_cast<double>(differing) / static_cast<double>(count),
                 largest > 0.0 ? largest_difference / largest : 0.0);
}

// Compares two ReLU masks (spc_relu_mask_bf16's layout) of a [rows][columns] output and says, for the differing
// bits, whether our output is zero there and which of the two sets the bit.
void check_mask(const char *label, const uint8_t *theirs_device, const uint8_t *ours_device,
                const uint16_t *ours_output_device, int32_t rows, int32_t columns) {
    const size_t row_bytes = static_cast<size_t>(spc_relu_mask_row_bits(columns) / 8);
    const size_t count = static_cast<size_t>(rows) * row_bytes;
    const std::vector<uint8_t> theirs = download(theirs_device, count), ours = download(ours_device, count);
    const std::vector<uint16_t> output = download(ours_output_device, static_cast<size_t>(rows) * columns);
    size_t differing = 0, at_zero = 0, set_by_them = 0;
    for (size_t byte = 0; byte < count; ++byte) {
        for (int bit = 0; bit < 8; ++bit) {
            const bool their_bit = (theirs[byte] >> bit) & 1, our_bit = (ours[byte] >> bit) & 1;
            if (their_bit == our_bit) continue;
            ++differing;
            set_by_them += their_bit;
            const size_t column = (byte % row_bytes) * 8 + static_cast<size_t>(bit);
            if (column < static_cast<size_t>(columns)) {
                at_zero += bf16_value(output[(byte / row_bytes) * static_cast<size_t>(columns) + column]) == 0.0f;
            }
        }
    }
    std::println("  check {:<56} {} of {} bits differ ({} where our output is 0, {} set by cuBLAS only)", label,
                 differing, count * 8, at_zero, set_by_them);
}

// ---- NVFP4 (scratch of 2026-11-25) --------------------------------------------------------------------------------
double e2m1_value(uint32_t code) {
    static const double magnitude[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
    return (code & 8u) ? -magnitude[code & 7u] : magnitude[code & 7u];
}
double ue4m3_value(uint32_t byte) {
    const int exponent = (byte >> 3) & 15, mantissa = byte & 7;
    return exponent == 0 ? std::ldexp(mantissa / 8.0, -6) : std::ldexp(1.0 + mantissa / 8.0, exponent - 7);
}
// Block scales between 0.5 and 2 (ue4m3 bytes), from a fixed seed.
std::vector<uint8_t> random_scale_bytes(size_t count, uint64_t seed) {
    static const uint8_t choices[5] = {0x30, 0x34, 0x38, 0x3C, 0x40};  // 0.5, 0.75, 1, 1.5, 2
    std::vector<uint8_t> bytes = random_bytes(count, seed);
    for (uint8_t &byte : bytes) byte = choices[byte % 5];
    return bytes;
}

// The naive NVFP4 products and quantizer of this scratch tree against the FP8 products above, and cuBLASLt's NVFP4
// product where it accepts one. The operands are random codes: packed e2m1 ([rows][width / 2] bytes), a ue4m3 block
// scale per 16 values, the tensor shifts of the FP8 section.
void bench_nvfp4(cudaStream_t stream, cublasLtHandle_t handle, void *workspace, int32_t rows, int32_t in_width,
                 int32_t out_width, const int32_t *x_shift, const int32_t *w_shift, const int32_t *g_shift,
                 const uint16_t *bias, const std::vector<uint16_t> &bias_host, const uint8_t *in_mask) {
    const size_t x_count = static_cast<size_t>(rows) * static_cast<size_t>(in_width);
    const size_t g_count = static_cast<size_t>(rows) * static_cast<size_t>(out_width);
    const size_t w_count = static_cast<size_t>(out_width) * static_cast<size_t>(in_width);
    const double product_flops = 2.0 * rows * static_cast<double>(in_width) * out_width;
    const std::vector<uint8_t> x4_host = random_bytes(x_count / 2, 11), w4_host = random_bytes(w_count / 2, 12);
    const std::vector<uint8_t> x4_scales_host = random_scale_bytes(x_count / 16, 15), w4_scales_host = random_scale_bytes(w_count / 16, 16);
    uint8_t *x4 = upload(x4_host), *w4 = upload(w4_host);
    uint8_t *x4_scales = upload(x4_scales_host), *w4_scales = upload(w4_scales_host);
    uint8_t *g4 = upload(random_bytes(g_count / 2, 13)), *g4_scales = upload(random_scale_bytes(g_count / 16, 17));
    // the weight's transposed copy ([in][out / 2]) is its own random tensor here: only the time is read
    uint8_t *wt4 = upload(random_bytes(w_count / 2, 14)), *wt4_scales = upload(random_scale_bytes(w_count / 16, 18));
    auto *out_bf16 = static_cast<uint16_t *>(device_bytes(g_count * 2));
    auto *out_mask = static_cast<uint8_t *>(device_bytes(static_cast<size_t>(spc_relu_mask_bytes(rows, out_width))));
    auto *gin_bf16 = static_cast<uint16_t *>(device_bytes(x_count * 2));
    auto *amax = static_cast<uint32_t *>(device_bytes(4));

    time_calls(stream, "ours   NVFP4 forward: bf16 + mask + amax (naive)", product_flops, [&] {
        SPC_CUDA(cudaMemsetAsync(amax, 0, 4, stream));
        SPC_CUDA(spc_nvfp4_linear_forward_relu(stream, x4, x_shift, x4_scales, w4, w_shift, w4_scales, bias, in_width,
                                               out_width, rows, out_bf16, out_mask, amax));
    });
    {
        // the first rows against the sums written out on the host: relu(2^(sx + sw) sum + bias), within one bf16 step
        const int32_t check_rows = std::min(rows, 48);
        const std::vector<uint16_t> out = download(out_bf16, static_cast<size_t>(check_rows) * out_width);
        const double tensor_scale = std::ldexp(1.0, download(x_shift, 1)[0] + download(w_shift, 1)[0]);
        size_t outside = 0, nonzero = 0;
        double worst = 0.0;
        for (int32_t r = 0; r < check_rows; ++r) {
            for (int32_t o = 0; o < out_width; ++o) {
                double sum = 0.0;
                for (int32_t k = 0; k < in_width; ++k) {
                    const uint32_t x_code = (x4_host[static_cast<size_t>(r) * (in_width / 2) + k / 2] >> (4 * (k & 1))) & 15u;
                    const uint32_t w_code = (w4_host[static_cast<size_t>(o) * (in_width / 2) + k / 2] >> (4 * (k & 1))) & 15u;
                    sum += e2m1_value(x_code) * ue4m3_value(x4_scales_host[static_cast<size_t>(r) * (in_width / 16) + k / 16]) *
                           e2m1_value(w_code) * ue4m3_value(w4_scales_host[static_cast<size_t>(o) * (in_width / 16) + k / 16]);
                }
                const double expected = std::max(0.0, sum * tensor_scale + bf16_value(bias_host[static_cast<size_t>(o)]));
                const double got = bf16_value(out[static_cast<size_t>(r) * out_width + o]);
                const double step = std::ldexp(1.0, std::ilogb(std::max(std::fabs(expected), 1e-30)) - 7);  // one bf16 step
                nonzero += got != 0.0;
                if (std::fabs(got - expected) > step) ++outside;
                worst = std::max(worst, std::fabs(got - expected) / step);
            }
        }
        std::println("  check {:<56} {} of {} values more than one bf16 step from the host's sums (worst {:.2f} steps; {} are not 0)",
                     "NVFP4 forward, first rows against the host", outside, static_cast<size_t>(check_rows) * out_width, worst, nonzero);
    }
    time_calls(stream, "ours   NVFP4 input gradient: bf16 + mask + amax (naive)", product_flops, [&] {
        SPC_CUDA(cudaMemsetAsync(amax, 0, 4, stream));
        SPC_CUDA(spc_nvfp4_linear_backward_input_masked(stream, g4, g_shift, g4_scales, wt4, w_shift, wt4_scales, in_mask,
                                                        in_width, out_width, rows, gin_bf16, amax));
    });

    // ---- the quantizer, on the forward product's bf16 output ([rows][out_width], about half zeros after the ReLU)
    {
        // the quantizer takes the tensor's largest magnitude as the product before reports it: here from a pass
        const int32_t sample_rows = std::min(rows, 256);
        const std::vector<uint16_t> sample = download(out_bf16, static_cast<size_t>(sample_rows) * out_width);
        SPC_CUDA(spc_nvfp4_amax_bf16(stream, out_bf16, static_cast<int64_t>(g_count), amax));
        auto *shift_word = static_cast<int32_t *>(device_bytes(4));
        auto *codes = static_cast<uint8_t *>(device_bytes(g_count / 2));
        auto *scales = static_cast<uint8_t *>(device_bytes(g_count / 16));
        auto *mx_codes = static_cast<uint8_t *>(device_bytes(g_count));
        auto *mx_scales = static_cast<uint8_t *>(device_bytes(static_cast<size_t>(rows) * spc_mx_scale_stride(out_width)));
        time_calls(stream, "pass   bf16 -> NVFP4 codes + block scales, nearest (naive)", 0.0, [&] {
            SPC_CUDA(spc_nvfp4_quantize_bf16_rows(stream, out_bf16, rows, out_width, out_width, amax, 0, 0u, codes, scales, shift_word, 0, nullptr, nullptr));
        });
        const int32_t shift = download(shift_word, 1)[0];
        {
            // the first rows: every value is the block's grid value nearest to it (grid: e2m1 * the block's scale)
            const std::vector<uint8_t> code_bytes = download(codes, static_cast<size_t>(sample_rows) * (out_width / 2));
            const std::vector<uint8_t> scale_bytes = download(scales, static_cast<size_t>(sample_rows) * (out_width / 16));
            size_t not_nearest = 0, saturated = 0;
            double error_sum = 0.0, value_sum = 0.0;
            for (int32_t r = 0; r < sample_rows; ++r) {
                for (int32_t c = 0; c < out_width; ++c) {
                    const double value = bf16_value(sample[static_cast<size_t>(r) * out_width + c]);
                    const double unit = ue4m3_value(scale_bytes[static_cast<size_t>(r) * (out_width / 16) + c / 16]) * std::ldexp(1.0, shift);
                    const uint32_t code = (code_bytes[static_cast<size_t>(r) * (out_width / 2) + c / 2] >> (4 * (c & 1))) & 15u;
                    const double stored = e2m1_value(code) * unit;
                    double best = 1e300;
                    for (uint32_t candidate = 0; candidate < 16; ++candidate) best = std::min(best, std::fabs(value - e2m1_value(candidate) * unit));
                    if (std::fabs(value - stored) > best * (1.0 + 1e-6) + 1e-30) ++not_nearest;
                    saturated += std::fabs(value) > 6.0 * unit;
                    error_sum += std::fabs(value - stored);
                    value_sum += std::fabs(value);
                }
            }
            std::println("  check {:<56} {} of {} values not the nearest grid value ({} beyond 6 units); mean |error| / mean |value| {:.4f}",
                         "NVFP4 quantizer, first rows against the host", not_nearest, static_cast<size_t>(sample_rows) * out_width,
                         saturated, value_sum > 0.0 ? error_sum / value_sum : 0.0);
        }
        time_calls(stream, "pass   bf16 -> NVFP4 codes + block scales, stochastic (naive)", 0.0, [&] {
            SPC_CUDA(spc_nvfp4_quantize_bf16_rows(stream, out_bf16, rows, out_width, out_width, amax, 1, 12345u, codes, scales, shift_word, 0, nullptr, nullptr));
        });
        time_calls(stream, "pass   bf16 -> NVFP4 stochastic + e5m2 codes in one read", 0.0, [&] {
            SPC_CUDA(spc_nvfp4_quantize_bf16_rows(stream, out_bf16, rows, out_width, out_width, amax, 1, 12345u, codes, scales, shift_word,
                                                  SPC_FP8_E5M2, mx_codes, shift_word + 0));
        });
        time_calls(stream, "pass   bf16 -> MXFP8 e4m3 codes + block scales (existing)", 0.0, [&] {
            SPC_CUDA(spc_mx_quantize_bf16(stream, out_bf16, rows, out_width, out_width, SPC_FP8_E4M3, mx_codes, mx_scales,
                                          nullptr, nullptr));
        });
        for (void *pointer : {static_cast<void *>(codes), static_cast<void *>(scales), static_cast<void *>(mx_codes),
                              static_cast<void *>(mx_scales), static_cast<void *>(shift_word)}) {
            SPC_CUDA(cudaFree(pointer));
        }
    }

    // ---- cuBLASLt's NVFP4 product: TN as its FP8 forward product, D [out][rows] bf16. Its scale tensors are tiles of
    // 128 x 4 bytes (cuBLAS documentation, "1D Block Scaling Factors Layout"); every byte is 1.0 here, so no layout
    // is needed for the time.
    {
        auto tile_bytes = [](int64_t outer, int64_t k) { return static_cast<size_t>((outer + 127) / 128 * ((k / 16 + 3) / 4) * 512); };
        const size_t a_scale_bytes = tile_bytes(out_width, in_width), b_scale_bytes = tile_bytes(rows, in_width);
        auto *a_scales = static_cast<uint8_t *>(device_bytes(a_scale_bytes));
        auto *b_scales = static_cast<uint8_t *>(device_bytes(b_scale_bytes));
        SPC_CUDA(cudaMemset(a_scales, 0x38, a_scale_bytes));
        SPC_CUDA(cudaMemset(b_scales, 0x38, b_scale_bytes));
        LtSpec forward{CUBLAS_OP_T, CUBLAS_OP_N, out_width, rows, in_width, CUDA_R_4F_E2M1, CUDA_R_4F_E2M1, CUDA_R_16BF,
                       CUDA_R_16BF};
        forward.a_scale = a_scales;
        forward.b_scale = b_scales;
        forward.a_scale_mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
        forward.b_scale_mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
        time_lt(stream, handle, workspace, "cuBLAS NVFP4 forward TN: bf16, no epilogue", product_flops, forward, w4, x4,
                out_bf16, out_bf16);
        LtSpec forward_relu = forward;
        forward_relu.epilogue = CUBLASLT_EPILOGUE_RELU_AUX_BIAS;
        forward_relu.bias = bias;
        forward_relu.aux = out_mask;
        forward_relu.aux_ld = spc_relu_mask_row_bits(out_width);
        time_lt(stream, handle, workspace, "cuBLAS NVFP4 forward TN: bf16 + bias + relu + mask", product_flops, forward_relu,
                w4, x4, out_bf16, out_bf16);
        // the weight gradient's shape: the sum runs over the rows (K = rows), [out] x [in] outputs. Operands [width][rows / 2].
        if (rows % 128 == 0) {
            const size_t ga_scale_bytes = tile_bytes(out_width, rows), gb_scale_bytes = tile_bytes(in_width, rows);
            auto *ga_scales = static_cast<uint8_t *>(device_bytes(ga_scale_bytes));
            auto *gb_scales = static_cast<uint8_t *>(device_bytes(gb_scale_bytes));
            SPC_CUDA(cudaMemset(ga_scales, 0x38, ga_scale_bytes));
            SPC_CUDA(cudaMemset(gb_scales, 0x38, gb_scale_bytes));
            auto *gw = static_cast<uint16_t *>(device_bytes(w_count * 2));
            LtSpec weight{CUBLAS_OP_T, CUBLAS_OP_N, out_width, in_width, rows, CUDA_R_4F_E2M1, CUDA_R_4F_E2M1, CUDA_R_16BF,
                          CUDA_R_16BF};
            weight.a_scale = ga_scales;
            weight.b_scale = gb_scales;
            weight.a_scale_mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
            weight.b_scale_mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
            weight.reduce_in_float32_only = true;
            time_lt(stream, handle, workspace, "cuBLAS NVFP4 weight gradient TN (K = rows): bf16", product_flops, weight, g4, x4,
                    gw, gw);
            LtSpec weight8{CUBLAS_OP_T, CUBLAS_OP_N, out_width, in_width, rows, CUDA_R_8F_E5M2, CUDA_R_8F_E4M3, CUDA_R_16BF,
                           CUDA_R_16BF};
            const float unit = 1.0f;
            const float *unit_scale = upload(std::vector<float>{unit});
            weight8.a_scale = unit_scale;
            weight8.b_scale = unit_scale;
            weight8.reduce_in_float32_only = true;
            // FP8 operands of the same shape need twice the bytes: fresh random codes
            uint8_t *g8 = upload(random_codes(g_count, SPC_FP8_E5M2, 21)), *x8 = upload(random_codes(x_count, SPC_FP8_E4M3, 22));
            time_lt(stream, handle, workspace, "cuBLAS FP8 weight gradient TN (K = rows): bf16", product_flops, weight8, g8, x8,
                    gw, gw);
            for (const void *pointer : std::initializer_list<const void *>{ga_scales, gb_scales, gw, unit_scale, g8, x8}) {
                SPC_CUDA(cudaFree(const_cast<void *>(pointer)));
            }
        }
        SPC_CUDA(cudaFree(a_scales));
        SPC_CUDA(cudaFree(b_scales));
    }
    SPC_CUDA(cudaStreamSynchronize(stream));
    for (const void *pointer : std::initializer_list<const void *>{x4, w4, x4_scales, w4_scales, g4, g4_scales, wt4, wt4_scales,
                                                                   out_bf16, out_mask, gin_bf16, amax}) {
        SPC_CUDA(cudaFree(const_cast<void *>(pointer)));
    }
}

void bench_layer(cudaStream_t stream, cublasLtHandle_t handle, void *workspace, int sm_count, int32_t rows,
                 int32_t in_width, int32_t out_width) {
    const size_t x_count = static_cast<size_t>(rows) * static_cast<size_t>(in_width);
    const size_t g_count = static_cast<size_t>(rows) * static_cast<size_t>(out_width);
    const size_t w_count = static_cast<size_t>(out_width) * static_cast<size_t>(in_width);
    const double product_flops = 2.0 * rows * static_cast<double>(in_width) * out_width;
    std::println("layer {} -> {}, {} rows", in_width, out_width, rows);

    // operands: codes, shifts (as our kernels read them) and the same scales as floats (as cuBLAS reads them)
    uint8_t *x = upload(random_codes(x_count, SPC_FP8_E4M3, 1));
    uint8_t *w = upload(random_codes(w_count, SPC_FP8_E4M3, 2));
    uint8_t *g = upload(random_codes(g_count, SPC_FP8_E5M2, 3));
    std::vector<uint16_t> bias_host(static_cast<size_t>(out_width));
    for (size_t o = 0; o < bias_host.size(); ++o) bias_host[o] = static_cast<uint16_t>(0x3C00 + (o % 64) * 3);
    uint16_t *bias = upload(bias_host);
    const int32_t x_shift_value = -3, w_shift_value = -7, g_shift_value = -12;
    const int32_t *x_shift = upload(std::vector<int32_t>{x_shift_value});
    const int32_t *w_shift = upload(std::vector<int32_t>{w_shift_value});
    const int32_t *g_shift = upload(std::vector<int32_t>{g_shift_value});
    const float *x_scale = upload(std::vector<float>{std::ldexp(1.0f, x_shift_value)});
    const float *w_scale = upload(std::vector<float>{std::ldexp(1.0f, w_shift_value)});
    const float *g_scale = upload(std::vector<float>{std::ldexp(1.0f, g_shift_value)});
    auto *w_transposed = static_cast<uint8_t *>(device_bytes(w_count));
    SPC_CUDA(spc_fp8_transpose_codes(stream, w, out_width, in_width, w_transposed));
    const size_t in_mask_bytes = static_cast<size_t>(spc_relu_mask_bytes(rows, in_width));
    const size_t out_mask_bytes = static_cast<size_t>(spc_relu_mask_bytes(rows, out_width));
    uint8_t *in_mask = upload(random_bytes(in_mask_bytes, 4));

    // outputs
    auto *out_bf16 = static_cast<uint16_t *>(device_bytes(g_count * 2));
    auto *out_bf16_lt = static_cast<uint16_t *>(device_bytes(g_count * 2));
    auto *out_codes = static_cast<uint8_t *>(device_bytes(g_count));
    auto *out_codes_lt = static_cast<uint8_t *>(device_bytes(g_count));
    auto *out_mask = static_cast<uint8_t *>(device_bytes(out_mask_bytes));
    auto *out_mask_lt = static_cast<uint8_t *>(device_bytes(out_mask_bytes));
    auto *gin_bf16 = static_cast<uint16_t *>(device_bytes(x_count * 2));
    auto *gin_bf16_lt = static_cast<uint16_t *>(device_bytes(x_count * 2));
    auto *gin_codes = static_cast<uint8_t *>(device_bytes(x_count));
    auto *gin_codes_lt = static_cast<uint8_t *>(device_bytes(x_count));
    auto *gw = static_cast<uint16_t *>(device_bytes(w_count * 2));
    auto *gw_lt = static_cast<uint16_t *>(device_bytes(w_count * 2));
    auto *gb = static_cast<uint16_t *>(device_bytes(static_cast<size_t>(out_width) * 2));
    auto *gb_lt = static_cast<uint16_t *>(device_bytes(static_cast<size_t>(out_width) * 2));
    auto *amax = static_cast<uint32_t *>(device_bytes(4));
    auto *amax_lt = static_cast<float *>(device_bytes(4));
    auto *codes_shift = static_cast<int32_t *>(device_bytes(8));
    auto *cast_shift = static_cast<int32_t *>(device_bytes(4));
    const char *splits_text = std::getenv("SPC_BENCH_SPLITS");
    const int32_t splits = splits_text != nullptr ? std::max(1, std::atoi(splits_text))
                                                  : spc_fp8_weight_gradient_splits(sm_count, out_width, in_width, rows);
    auto *gw_workspace = static_cast<float *>(
        device_bytes(static_cast<size_t>(spc_fp8_weight_gradient_workspace_floats(out_width, in_width, splits)) * 4));

    const float *out_scale_inverse = nullptr, *gin_scale_inverse = nullptr;  // cuBLAS's FP8 outputs

    // ---- forward
    if (product_selected("forward")) {
        time_calls(stream, "ours   forward: codes + mask + amax (hidden layers)", product_flops, [&] {
            SPC_CUDA(cudaMemsetAsync(amax, 0, 4, stream));
            SPC_CUDA(spc_fp8_linear_forward_relu_codes(stream, x, x_shift, w, w_shift, bias, in_width, out_width, rows,
                                                       out_codes, codes_shift, out_mask, amax));
        });
        time_calls(stream, "ours   forward: bf16 + mask + amax (last layer)", product_flops, [&] {
            SPC_CUDA(cudaMemsetAsync(amax, 0, 4, stream));
            SPC_CUDA(spc_fp8_linear_forward_relu(stream, x, x_shift, w, w_shift, bias, in_width, out_width, rows,
                                                 out_bf16, out_mask, amax));
        });
        LtSpec forward{CUBLAS_OP_T, CUBLAS_OP_N, out_width, rows, in_width, CUDA_R_8F_E4M3, CUDA_R_8F_E4M3, CUDA_R_16BF,
                       CUDA_R_16BF};
        forward.a_scale = w_scale;
        forward.b_scale = x_scale;
        time_lt(stream, handle, workspace, "cuBLAS forward TN: bf16, no epilogue", product_flops, forward, w, x,
                out_bf16_lt, out_bf16_lt);
        LtSpec forward_relu = forward;
        forward_relu.epilogue = CUBLASLT_EPILOGUE_RELU_AUX_BIAS;
        forward_relu.bias = bias;
        forward_relu.aux = out_mask_lt;
        forward_relu.aux_ld = spc_relu_mask_row_bits(out_width);
        if (time_lt(stream, handle, workspace, "cuBLAS forward TN: bf16 + bias + relu + mask", product_flops,
                    forward_relu, w, x, out_bf16_lt, out_bf16_lt) >= 0.0) {
            check_bf16("forward bf16, cuBLAS against ours", out_bf16_lt, out_bf16, g_count);
            check_mask("forward mask, cuBLAS against ours", out_mask_lt, out_mask, out_bf16, rows, out_width);
        }
        LtSpec forward_relu_amax = forward_relu;
        forward_relu_amax.amax_d = amax_lt;
        time_lt(stream, handle, workspace, "cuBLAS forward TN: bf16 + bias + relu + mask + amax", product_flops,
                forward_relu_amax, w, x, out_bf16_lt, out_bf16_lt);
        // FP8 out at the output's scale (the shift our codes kernel found): what replaces our codes kernel
        const int32_t out_shift_value = download(codes_shift, 1)[0];
        out_scale_inverse = upload(std::vector<float>{std::ldexp(1.0f, -out_shift_value)});
        LtSpec forward_codes = forward_relu;
        forward_codes.d_type = CUDA_R_8F_E4M3;
        forward_codes.d_scale = out_scale_inverse;
        forward_codes.amax_d = amax_lt;
        time_lt(stream, handle, workspace, "cuBLAS forward TN: e4m3 + bias + relu + mask + amax", product_flops,
                forward_codes, w, x, out_bf16_lt, out_codes_lt);
        time_calls(stream, "pass   bf16 -> e4m3 codes, amax known (cuBLAS bf16 path)", 0.0, [&] {
            SPC_CUDA(spc_fp8_cast_bf16_with_amax(stream, out_bf16, static_cast<int64_t>(g_count), SPC_FP8_E4M3, amax,
                                                 out_codes_lt, cast_shift));
        });
        time_calls(stream, "pass   bf16 -> e4m3 codes with its amax pass", 0.0, [&] {
            SPC_CUDA(spc_fp8_cast_bf16(stream, out_bf16, static_cast<int64_t>(g_count), SPC_FP8_E4M3, out_codes_lt,
                                       cast_shift, amax));
        });
    }

    // ---- input gradient
    if (product_selected("input")) {
        time_calls(stream, "ours   input gradient: codes + mask + amax (inner layers)", product_flops, [&] {
            SPC_CUDA(cudaMemsetAsync(amax, 0, 4, stream));
            SPC_CUDA(spc_fp8_linear_backward_input_masked_codes(stream, g, g_shift, SPC_FP8_E5M2, w_transposed, w_shift,
                                                                in_mask, in_width, out_width, rows, SPC_FP8_E5M2,
                                                                gin_codes, codes_shift, amax));
        });
        time_calls(stream, "ours   input gradient: bf16 + mask + amax", product_flops, [&] {
            SPC_CUDA(cudaMemsetAsync(amax, 0, 4, stream));
            SPC_CUDA(spc_fp8_linear_backward_input_masked(stream, g, g_shift, SPC_FP8_E5M2, w_transposed, w_shift,
                                                          in_mask, in_width, out_width, rows, gin_bf16, amax));
        });
        LtSpec input_gradient{CUBLAS_OP_N, CUBLAS_OP_N, in_width, rows, out_width, CUDA_R_8F_E4M3, CUDA_R_8F_E5M2,
                              CUDA_R_16BF, CUDA_R_16BF};
        input_gradient.a_scale = w_scale;
        input_gradient.b_scale = g_scale;
        time_lt(stream, handle, workspace, "cuBLAS input gradient NN: bf16, no epilogue", product_flops, input_gradient,
                w, g, gin_bf16_lt, gin_bf16_lt);
        LtSpec input_gradient_masked = input_gradient;
        input_gradient_masked.epilogue = CUBLASLT_EPILOGUE_DRELU;
        input_gradient_masked.aux = in_mask;
        input_gradient_masked.aux_ld = spc_relu_mask_row_bits(in_width);
        if (time_lt(stream, handle, workspace, "cuBLAS input gradient NN: bf16 + mask", product_flops,
                    input_gradient_masked, w, g, gin_bf16_lt, gin_bf16_lt) >= 0.0) {
            check_bf16("input gradient bf16, cuBLAS against ours", gin_bf16_lt, gin_bf16, x_count);
        }
        LtSpec input_gradient_masked_amax = input_gradient_masked;
        input_gradient_masked_amax.amax_d = amax_lt;
        time_lt(stream, handle, workspace, "cuBLAS input gradient NN: bf16 + mask + amax", product_flops,
                input_gradient_masked_amax, w, g, gin_bf16_lt, gin_bf16_lt);
        const int32_t gin_shift_value = download(codes_shift, 1)[0];
        gin_scale_inverse = upload(std::vector<float>{std::ldexp(1.0f, -gin_shift_value)});
        LtSpec input_gradient_codes = input_gradient_masked;
        input_gradient_codes.d_type = CUDA_R_8F_E5M2;
        input_gradient_codes.d_scale = gin_scale_inverse;
        input_gradient_codes.amax_d = amax_lt;
        time_lt(stream, handle, workspace, "cuBLAS input gradient NN: e5m2 + mask + amax", product_flops,
                input_gradient_codes, w, g, gin_bf16_lt, gin_codes_lt);
        time_calls(stream, "pass   bf16 -> e5m2 codes, amax known (cuBLAS bf16 path)", 0.0, [&] {
            SPC_CUDA(spc_fp8_cast_bf16_with_amax(stream, gin_bf16, static_cast<int64_t>(x_count), SPC_FP8_E5M2, amax,
                                                 gin_codes_lt, cast_shift));
        });
    }

    // ---- weight gradient
    if (product_selected("weight")) {
        time_calls(stream, "ours   weight gradient + bias gradient (fixed order)", product_flops, [&] {
            SPC_CUDA(spc_fp8_weight_gradient(stream, g, g_shift, SPC_FP8_E5M2, x, x_shift, in_width, out_width, rows,
                                             splits, gw_workspace, gw, gb));
        });
        const std::vector<uint16_t> gw_host = download(gw, w_count);
        const std::vector<uint16_t> gb_host = download(gb, static_cast<size_t>(out_width));
        std::vector<uint8_t> dumped(reinterpret_cast<const uint8_t *>(gw_host.data()),
                                    reinterpret_cast<const uint8_t *>(gw_host.data() + gw_host.size()));
        dumped.insert(dumped.end(), reinterpret_cast<const uint8_t *>(gb_host.data()),
                      reinterpret_cast<const uint8_t *>(gb_host.data() + gb_host.size()));
        dump_bytes(std::format("weight_gradient_{}_{}_{}.bin", in_width, out_width, rows), dumped);
        LtSpec weight_gradient{CUBLAS_OP_N, CUBLAS_OP_T, in_width, out_width, rows, CUDA_R_8F_E4M3, CUDA_R_8F_E5M2,
                               CUDA_R_16BF, CUDA_R_16BF};
        weight_gradient.a_scale = x_scale;
        weight_gradient.b_scale = g_scale;
        time_lt(stream, handle, workspace, "cuBLAS weight gradient NT: bf16, any reduction", product_flops,
                weight_gradient, x, g, gw_lt, gw_lt);
        LtSpec weight_gradient_float32 = weight_gradient;
        weight_gradient_float32.reduce_in_float32_only = true;
        if (time_lt(stream, handle, workspace, "cuBLAS weight gradient NT: bf16, float32 split sums", product_flops,
                    weight_gradient_float32, x, g, gw_lt, gw_lt) >= 0.0) {
            check_bf16("weight gradient, cuBLAS against ours", gw_lt, gw, w_count);
        }
        LtSpec weight_gradient_bias = weight_gradient_float32;
        weight_gradient_bias.epilogue = CUBLASLT_EPILOGUE_BGRADB;
        weight_gradient_bias.bias = gb_lt;
        if (time_lt(stream, handle, workspace, "cuBLAS weight gradient NT: bf16 + bias gradient, float32 sums",
                    product_flops, weight_gradient_bias, x, g, gw_lt, gw_lt) >= 0.0) {
            check_bf16("bias gradient, cuBLAS against ours", gb_lt, gb, static_cast<size_t>(out_width));
        }
    }

    if (product_selected("nvfp4")) {
        bench_nvfp4(stream, handle, workspace, rows, in_width, out_width, x_shift, w_shift, g_shift, bias, bias_host, in_mask);
    }
    SPC_CUDA(cudaStreamSynchronize(stream));
    for (const void *pointer :
         std::initializer_list<const void *>{x, w, g, bias, x_shift, w_shift, g_shift, x_scale, w_scale, g_scale,
                                             w_transposed, in_mask, out_bf16, out_bf16_lt, out_codes, out_codes_lt,
                                             out_mask, out_mask_lt, gin_bf16, gin_bf16_lt, gin_codes, gin_codes_lt, gw,
                                             gw_lt, gb, gb_lt, amax, amax_lt, codes_shift, cast_shift, gw_workspace,
                                             out_scale_inverse, gin_scale_inverse}) {
        SPC_CUDA(cudaFree(const_cast<void *>(pointer)));
    }
}

}  // namespace

int main(int argc, char **argv) {
    std::vector<int32_t> row_counts;
    for (int arg = 1; arg < argc; ++arg) row_counts.push_back(std::atoi(argv[arg]));
    if (row_counts.empty()) row_counts = {393216, 16384};
    cudaDeviceProp properties;
    SPC_CUDA(cudaGetDeviceProperties(&properties, 0));
    std::println("{} ({} SMs), cuBLASLt {}", properties.name, properties.multiProcessorCount, cublasLtGetVersion());
    cudaStream_t stream;
    SPC_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    cublasLtHandle_t handle;
    SPC_CUBLAS(cublasLtCreate(&handle));
    void *workspace = device_bytes(LT_WORKSPACE_BYTES);
    for (int32_t rows : row_counts) {
        for (auto [in_width, out_width] : {std::pair{1152, 1024}, std::pair{1024, 1024}}) {
            bench_layer(stream, handle, workspace, properties.multiProcessorCount, rows, in_width, out_width);
        }
    }
    SPC_CUDA(cudaFree(workspace));
    SPC_CUBLAS(cublasLtDestroy(handle));
    SPC_CUDA(cudaStreamDestroy(stream));
    return 0;
}
