// spc_bench fp8 [rows] [repeats]: the weight gradients of the trunk's three layers (1152 -> 1024, 1024 -> 1024 twice)
// in three ways, at the trainer's layouts and chunk size (393,216 rows by default):
//   bf16       the trainer's product today (linear_backward_weight_bias_bf16: cuBLASLt, BGRADB epilogue)
//   native     the FP8 kernel of this trainer (spc_fp8_weight_gradient: operands as stored, bias fused)
//   cuBLASLt   cuBLASLt's FP8 product, which takes only operands stored along the summed dimension: the time of
//              the product alone (its operands are the codes buffers read as if they were the transposed copies,
//              which does not change the time), plus the two passes that route needs and the native kernel does
//              not, from the measured memory bandwidth: writing the transposed copies (when fused into the casts,
//              as NVIDIA's Transformer Engine does) and summing the bias over the rows
// and, for both FP8 routes, the casts they need (spc_fp8_cast_bf16, against the emulation's rounding passes).
// The gate of the native FP8 plan (PLAN.md, entry of 2026-11-23 19:25): the native route must beat both the bf16
// product and the cuBLASLt route. A check compares the native result with the bf16 product of the emulated tensors.
#include "base/check.hpp"
#include "base/float_formats.hpp"
#include "gpu/device.hpp"
#include "gpu/linear.hpp"
#include "gpu/tensor_core_peak.hpp"

#include <cublasLt.h>

#include <algorithm>
#include <cstdlib>
#include <print>
#include <random>
#include <vector>

namespace spc {

namespace {

// bf16 values with random sign and mantissa and exponents in [center - spread, center + spread]
std::vector<uint16_t> random_bf16(size_t count, int exponent_center, int exponent_spread, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<uint16_t> bits(count);
    for (uint16_t &value : bits) {
        const uint32_t draw = rng();
        const int exponent = exponent_center - exponent_spread + (int) ((draw >> 8) % (uint32_t) (2 * exponent_spread + 1));
        value = (uint16_t) ((draw & 0x8000u) | (uint32_t) (exponent + 127) << 7 | (draw & 0x7Fu));
    }
    return bits;
}

// Median milliseconds of `repeats` runs of `work` on the device's stream (CUDA events around each run).
template <class Work>
double median_ms(gpu::Device &device, int repeats, Work work) {
    cudaEvent_t start, stop;
    SPC_CUDA(cudaEventCreate(&start));
    SPC_CUDA(cudaEventCreate(&stop));
    work();  // warm-up
    work();
    std::vector<double> times;
    for (int repeat = 0; repeat < repeats; ++repeat) {
        SPC_CUDA(cudaEventRecord(start, device.stream));
        work();
        SPC_CUDA(cudaEventRecord(stop, device.stream));
        SPC_CUDA(cudaEventSynchronize(stop));
        float ms = 0.0f;
        SPC_CUDA(cudaEventElapsedTime(&ms, start, stop));
        times.push_back(ms);
    }
    SPC_CUDA(cudaEventDestroy(start));
    SPC_CUDA(cudaEventDestroy(stop));
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

#define SPC_LT(call) SPC_CHECK((call) == CUBLAS_STATUS_SUCCESS, "{} failed", #call)

// cuBLASLt's FP8 weight gradient as the probe of 2026-11-23 15:18 ran it: D (in x out, column-major, i.e. [out][in])
// = A^T B with A = X^T stored ([in][rows], e4m3) and B = dZ^T stored ([out][rows], grad_type), float32 accumulation,
// bf16 result, no epilogue (cuBLASLt refuses BGRADB for FP8 on sm_120).
struct LtFp8Product {
    cublasLtHandle_t handle = nullptr;
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t a = nullptr, b = nullptr, d = nullptr;
    cublasLtMatmulHeuristicResult_t heuristic{};
    void *workspace = nullptr;
    size_t workspace_bytes = (size_t) 128 << 20;
};

LtFp8Product lt_fp8_product(gpu::Device &device, int rows, int out_width, int in_width, cudaDataType grad_type,
                            const float *a_scale, const float *b_scale) {
    LtFp8Product product;
    SPC_LT(cublasLtCreate(&product.handle));
    SPC_LT(cublasLtMatmulDescCreate(&product.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    const cublasOperation_t op_t = CUBLAS_OP_T, op_n = CUBLAS_OP_N;
    SPC_LT(cublasLtMatmulDescSetAttribute(product.desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof op_t));
    SPC_LT(cublasLtMatmulDescSetAttribute(product.desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof op_n));
    SPC_LT(cublasLtMatmulDescSetAttribute(product.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_scale, sizeof a_scale));
    SPC_LT(cublasLtMatmulDescSetAttribute(product.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_scale, sizeof b_scale));
    SPC_LT(cublasLtMatrixLayoutCreate(&product.a, CUDA_R_8F_E4M3, rows, in_width, rows));
    SPC_LT(cublasLtMatrixLayoutCreate(&product.b, grad_type, rows, out_width, rows));
    SPC_LT(cublasLtMatrixLayoutCreate(&product.d, CUDA_R_16BF, in_width, out_width, in_width));
    cublasLtMatmulPreference_t preference = nullptr;
    SPC_LT(cublasLtMatmulPreferenceCreate(&preference));
    SPC_LT(cublasLtMatmulPreferenceSetAttribute(preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                &product.workspace_bytes, sizeof product.workspace_bytes));
    int found = 0;
    SPC_LT(cublasLtMatmulAlgoGetHeuristic(product.handle, product.desc, product.a, product.b, product.d, product.d,
                                          preference, 1, &product.heuristic, &found));
    SPC_CHECK(found == 1, "cuBLASLt offers no algorithm for the FP8 weight gradient");
    SPC_LT(cublasLtMatmulPreferenceDestroy(preference));
    product.workspace = gpu::device_alloc_bytes(device, product.workspace_bytes, "bench.lt_workspace");
    return product;
}

void lt_fp8_run(gpu::Device &device, const LtFp8Product &product, const uint8_t *x_transposed,
                const uint8_t *grad_transposed, uint16_t *grad_weight) {
    const float one = 1.0f, zero = 0.0f;
    SPC_LT(cublasLtMatmul(product.handle, product.desc, &one, x_transposed, product.a, grad_transposed, product.b, &zero,
                          grad_weight, product.d, grad_weight, product.d, &product.heuristic.algo, product.workspace,
                          product.workspace_bytes, device.stream));
}

void lt_fp8_destroy(LtFp8Product &product) {
    cublasLtMatrixLayoutDestroy(product.a);
    cublasLtMatrixLayoutDestroy(product.b);
    cublasLtMatrixLayoutDestroy(product.d);
    cublasLtMatmulDescDestroy(product.desc);
    cublasLtDestroy(product.handle);
}

struct LayerTimes {
    double bf16 = 0.0, native = 0.0, lt_product = 0.0, lt_extra = 0.0, casts = 0.0, emulation_rounding = 0.0;
};

LayerTimes bench_layer(gpu::Device &device, int rows, int out_width, int in_width, int grad_format, int repeats,
                       double bytes_per_ms) {
    const size_t grad_count = (size_t) rows * out_width, in_count = (size_t) rows * in_width;
    const std::vector<uint16_t> grad_bits = random_bf16(grad_count, -12, 6, 11);
    const std::vector<uint16_t> in_bits = random_bf16(in_count, -1, 5, 12);
    uint16_t *grad = gpu::device_alloc<uint16_t>(device, grad_count, "bench.grad");
    uint16_t *in = gpu::device_alloc<uint16_t>(device, in_count, "bench.in");
    uint16_t *grad_emulated = gpu::device_alloc<uint16_t>(device, grad_count, "bench.grad_emulated");
    uint16_t *in_emulated = gpu::device_alloc<uint16_t>(device, in_count, "bench.in_emulated");
    uint8_t *grad_codes = gpu::device_alloc<uint8_t>(device, grad_count, "bench.grad_codes");
    uint8_t *in_codes = gpu::device_alloc<uint8_t>(device, in_count, "bench.in_codes");
    int32_t *shifts = gpu::device_alloc<int32_t>(device, 2, "bench.shifts");
    uint32_t *amax = gpu::device_alloc<uint32_t>(device, 1, "bench.amax");
    float *scales = gpu::device_alloc<float>(device, 2, "bench.scales");
    gpu::device_upload(device, grad, grad_bits);
    gpu::device_upload(device, in, in_bits);
    gpu::device_upload(device, grad_emulated, grad_bits);
    gpu::device_upload(device, in_emulated, in_bits);
    gpu::device_upload(device, scales, std::vector<float>{1.0f, 1.0f});
    SPC_CUDA(spc_fp8_round_bf16(device.stream, grad_emulated, (int64_t) grad_count, grad_format, amax));
    SPC_CUDA(spc_fp8_round_bf16(device.stream, in_emulated, (int64_t) in_count, SPC_FP8_E4M3, amax));
    uint16_t *weight_bf16 = gpu::device_alloc<uint16_t>(device, (size_t) out_width * in_width, "bench.weight_bf16");
    uint16_t *bias_bf16 = gpu::device_alloc<uint16_t>(device, out_width, "bench.bias_bf16");
    uint16_t *weight_native = gpu::device_alloc<uint16_t>(device, (size_t) out_width * in_width, "bench.weight_native");
    uint16_t *bias_native = gpu::device_alloc<uint16_t>(device, out_width, "bench.bias_native");
    const int splits = spc_fp8_weight_gradient_splits(device.sm_count, out_width, in_width, rows);
    float *workspace = gpu::device_alloc<float>(device, spc_fp8_weight_gradient_workspace_floats(out_width, in_width, splits),
                                                "bench.fp8_workspace");
    LayerTimes times;
    times.casts = median_ms(device, repeats, [&] {
        SPC_CUDA(spc_fp8_cast_bf16(device.stream, grad, (int64_t) grad_count, grad_format, grad_codes, shifts, amax));
        SPC_CUDA(spc_fp8_cast_bf16(device.stream, in, (int64_t) in_count, SPC_FP8_E4M3, in_codes, shifts + 1, amax));
    });
    times.emulation_rounding = median_ms(device, repeats, [&] {
        // the emulation's passes over the same tensors (idempotent: rounding rounded values changes nothing)
        SPC_CUDA(spc_fp8_round_bf16(device.stream, grad_emulated, (int64_t) grad_count, grad_format, amax));
        SPC_CUDA(spc_fp8_round_bf16(device.stream, in_emulated, (int64_t) in_count, SPC_FP8_E4M3, amax));
    });
    times.bf16 = median_ms(device, repeats, [&] {
        gpu::linear_backward_weight_bias_bf16(device, in_emulated, in_width, out_width, grad_emulated, weight_bf16,
                                              bias_bf16, rows);
    });
    times.native = median_ms(device, repeats, [&] {
        SPC_CUDA(spc_fp8_weight_gradient(device.stream, grad_codes, shifts, grad_format, in_codes, shifts + 1, in_width,
                                         out_width, rows, splits, workspace, weight_native, bias_native));
    });
    // the native result against the bf16 product of the emulated tensors (they differ in the order of float32 sums)
    const std::vector<uint16_t> native = gpu::device_download(device, weight_native, (size_t) out_width * in_width);
    const std::vector<uint16_t> emulated = gpu::device_download(device, weight_bf16, (size_t) out_width * in_width);
    size_t equal = 0;
    for (size_t index = 0; index < native.size(); ++index) equal += native[index] == emulated[index];

    LtFp8Product lt = lt_fp8_product(device, rows, out_width, in_width,
                                     grad_format == SPC_FP8_E4M3 ? CUDA_R_8F_E4M3 : CUDA_R_8F_E5M2, scales, scales + 1);
    times.lt_product = median_ms(device, repeats, [&] { lt_fp8_run(device, lt, in_codes, grad_codes, weight_native); });
    lt_fp8_destroy(lt);
    // the passes the cuBLASLt route adds: the transposed copies written next to the casts' output, and a read of the
    // gradient codes for the bias sums
    times.lt_extra = (double) (grad_count + in_count + grad_count) / bytes_per_ms;

    const double flops = 2.0 * rows * out_width * in_width;
    auto rate = [&](double ms) { return flops / (ms * 1e-3) / 1e12; };
    std::println("  {} -> {}, {} rows, gradient {}, {} splits: equal to the bf16 product of the emulated tensors in "
                 "{:.2f} % of the weights",
                 in_width, out_width, rows, grad_format == SPC_FP8_E4M3 ? "e4m3" : "e5m2", splits,
                 100.0 * (double) equal / (double) native.size());
    std::println("    bf16 product (the trainer's)     {:7.3f} ms  {:6.1f} TFLOP/s", times.bf16, rate(times.bf16));
    std::println("    native FP8 kernel               {:7.3f} ms  {:6.1f} TFLOP/s", times.native, rate(times.native));
    std::println("    cuBLASLt FP8 product alone       {:7.3f} ms  {:6.1f} TFLOP/s", times.lt_product, rate(times.lt_product));
    std::println("    cuBLASLt route: + transposed copies and bias pass (from the bandwidth) {:.3f} ms = {:.3f} ms",
                 times.lt_extra, times.lt_product + times.lt_extra);
    std::println("    casts of both operands (both FP8 routes) {:.3f} ms; the emulation's rounding of both {:.3f} ms",
                 times.casts, times.emulation_rounding);
    return times;
}

}  // namespace

int run_fp8_bench(int argc, char **argv) {
    const int rows = argc > 2 ? std::atoi(argv[2]) : 393216;
    const int repeats = argc > 3 ? std::atoi(argv[3]) : 20;
    gpu::Device device;
    gpu::device_open(device, 0);
    gpu::linear_reserve_reduction_workspace(device);
    const double bf16_peak = gpu::measure_tensor_core_peak_flops_per_second(device, gpu::TensorCorePrecision::bf16);
    const double fp8_peak = gpu::measure_tensor_core_peak_flops_per_second(device, gpu::TensorCorePrecision::fp8);
    // memory bandwidth: a device-to-device copy of 512 MiB (read + write)
    const size_t copy_bytes = (size_t) 512 << 20;
    void *from = gpu::device_alloc_bytes(device, copy_bytes, "bench.copy_from");
    void *to = gpu::device_alloc_bytes(device, copy_bytes, "bench.copy_to");
    const double copy_ms = median_ms(device, repeats, [&] {
        SPC_CUDA(cudaMemcpyAsync(to, from, copy_bytes, cudaMemcpyDeviceToDevice, device.stream));
    });
    const double bytes_per_ms = 2.0 * (double) copy_bytes / copy_ms;
    std::println("{}: tensor-core peak bf16 {:.1f}, FP8 {:.1f} TFLOP/s; memory {:.0f} GB/s (device copy)", device.name,
                 bf16_peak / 1e12, fp8_peak / 1e12, bytes_per_ms * 1e3 / 1e9);
    std::println("trunk weight gradients, {} rows, median of {}:", rows, repeats);
    double bf16 = 0.0, native = 0.0, lt = 0.0;
    struct Layer {
        int in_width, count;
    };
    for (Layer layer : {Layer{1152, 1}, Layer{1024, 2}}) {
        LayerTimes times = bench_layer(device, rows, 1024, layer.in_width, SPC_FP8_E5M2, repeats, bytes_per_ms);
        bf16 += layer.count * times.bf16;
        native += layer.count * times.native;
        lt += layer.count * (times.lt_product + times.lt_extra);
    }
    std::println("three trunk layers: bf16 {:.3f} ms, native FP8 {:.3f} ms ({:.2f} x), cuBLASLt route {:.3f} ms ({:.2f} x)",
                 bf16, native, bf16 / native, lt, bf16 / lt);
    gpu::device_close(device);
    return 0;
}

}  // namespace spc
