// Per-block scaling (gpu_api.h, "Per-block scaling": src/gpu/kernels/mx.cu) against the host reference
// src/gpu/reference/fp8_reference.cpp (mx_shift_of_block, fp8_round): every scale byte and every value bit for bit.
#include "base/float_formats.hpp"
#include "gpu/device.hpp"
#include "gpu/reference/fp8_reference.hpp"
#include "tests/harness/test_harness.hpp"

#include <cmath>
#include <random>

namespace {

using namespace spc;

struct DeviceFixture {
    gpu::Device device;
    DeviceFixture() { gpu::device_open(device, 0); }
    ~DeviceFixture() { gpu::device_close(device); }
};

const char *format_name(int format) { return format == SPC_FP8_E4M3 ? "e4m3" : "e5m2"; }

// A bf16 matrix [rows][stride] whose blocks have magnitudes far apart: the exponents of a value are drawn around a
// center that depends on its row block and column block, so a per-tensor scale would flush the small blocks; one
// block of 32 columns in row 5 is all zero, one row block of column 40 holds an infinity, one of column 77 a NaN.
std::vector<uint16_t> blocky_matrix(int rows, int columns, int stride, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<uint16_t> bits((size_t) rows * stride, 0x7FC0);  // the padding: a NaN that must not be read
    for (int row = 0; row < rows; ++row) {
        for (int column = 0; column < columns; ++column) {
            const uint32_t draw = rng();
            const int center = ((row / 32) * 7 + (column / 32) * 5) % 23 - 14;
            const int exponent = center + (int) ((draw >> 8) % 7) - 3;
            const uint32_t sign = draw & 0x8000u;
            bits[(size_t) row * stride + column] =
                (uint16_t) ((draw >> 24) % 16 == 0 ? sign : sign | (uint32_t) (exponent + 127) << 7 | (draw & 0x7Fu));
        }
    }
    for (int column = 32; column < 64 && column < columns; ++column) bits[(size_t) 5 * stride + column] = 0;
    if (columns > 40 && rows > 3) bits[(size_t) 3 * stride + 40] = 0x7F80;   // +infinity
    if (columns > 77 && rows > 40) bits[(size_t) 40 * stride + 77] = 0xFFC0;  // NaN
    return bits;
}

// The value of code at scale byte (NaN for a NaN code)
float decoded(uint8_t code, uint8_t scale_byte, int format) {
    return std::ldexp(reference::fp8_code_value(code, format), (int) scale_byte - 127);
}

bool same_value(float actual, float expected) {
    if (std::isnan(expected)) return std::isnan(actual);
    return std::bit_cast<uint32_t>(actual) == std::bit_cast<uint32_t>(expected);
}

}  // namespace

TEST_CASE(a_matrix_is_quantized_in_blocks_by_rows_and_by_columns) {
    DeviceFixture fixture;
    gpu::Device &device = fixture.device;
    struct Shape {
        int rows, columns, stride;
    };
    // a last block of rows that is not full, more column tiles than the warps of one block, a row stride beyond the
    // columns (a column range of a wider matrix)
    for (Shape shape : {Shape{70, 192, 200}, Shape{32, 64, 64}, Shape{300, 1152, 1152}}) {
        for (int format : {SPC_FP8_E4M3, SPC_FP8_E5M2}) {
            const int rows = shape.rows, columns = shape.columns, stride = shape.stride;
            const std::vector<uint16_t> bits = blocky_matrix(rows, columns, stride, (uint32_t) (rows * 31 + format));
            std::vector<float> values((size_t) rows * columns);
            for (int row = 0; row < rows; ++row)
                for (int column = 0; column < columns; ++column)
                    values[(size_t) row * columns + column] = bf16_bits_to_f32(bits[(size_t) row * stride + column]);
            const int row_scale_stride = spc_mx_scale_stride(columns), column_scale_stride = spc_mx_scale_stride(rows);
            CHECK_EQ(row_scale_stride % 4, 0);
            uint16_t *device_values = gpu::device_alloc<uint16_t>(device, bits.size(), "values");
            gpu::device_upload(device, device_values, bits);
            uint8_t *row_codes = gpu::device_alloc<uint8_t>(device, values.size(), "row_codes");
            uint8_t *row_scales = gpu::device_alloc<uint8_t>(device, (size_t) rows * row_scale_stride, "row_scales");
            uint8_t *column_codes = gpu::device_alloc<uint8_t>(device, values.size(), "column_codes");
            uint8_t *column_scales =
                gpu::device_alloc<uint8_t>(device, (size_t) columns * column_scale_stride, "column_scales");
            SPC_CUDA(spc_mx_quantize_bf16(device.stream, device_values, rows, columns, stride, format, row_codes,
                                          row_scales, column_codes, column_scales));
            const std::vector<uint8_t> by_rows = gpu::device_download(device, row_codes, values.size());
            const std::vector<uint8_t> row_scale_bytes = gpu::device_download(device, row_scales, (size_t) rows * row_scale_stride);
            const std::vector<uint8_t> by_columns = gpu::device_download(device, column_codes, values.size());
            const std::vector<uint8_t> column_scale_bytes =
                gpu::device_download(device, column_scales, (size_t) columns * column_scale_stride);

            size_t wrong_values = 0, wrong_scales = 0, rounded = 0;
            // by rows: blocks of 32 columns
            for (int row = 0; row < rows; ++row) {
                for (int block = 0; block < columns / 32; ++block) {
                    const float *start = &values[(size_t) row * columns + block * 32];
                    bool not_finite = false;
                    const int shift = reference::mx_shift_of_block(start, 32, 1, format, not_finite);
                    const uint8_t scale_byte = row_scale_bytes[(size_t) row * row_scale_stride + block];
                    wrong_scales += scale_byte != 127 + shift;
                    for (int index = 0; index < 32; ++index) {
                        const float expected = not_finite ? NAN : reference::fp8_round(start[index], format, shift);
                        const float actual = decoded(by_rows[(size_t) row * columns + block * 32 + index], scale_byte, format);
                        wrong_values += !same_value(actual, expected);
                        rounded += !same_value(actual, start[index]);
                    }
                }
            }
            // by columns: blocks of 32 rows (the rows past the end count as zeros)
            for (int column = 0; column < columns; ++column) {
                for (int block = 0; block * 32 < rows; ++block) {
                    std::vector<float> block_values(32, 0.0f);
                    for (int index = 0; index < 32 && block * 32 + index < rows; ++index) {
                        block_values[index] = values[(size_t) (block * 32 + index) * columns + column];
                    }
                    bool not_finite = false;
                    const int shift = reference::mx_shift_of_block(block_values.data(), 32, 1, format, not_finite);
                    const uint8_t scale_byte = column_scale_bytes[(size_t) column * column_scale_stride + block];
                    wrong_scales += scale_byte != 127 + shift;
                    for (int index = 0; index < 32 && block * 32 + index < rows; ++index) {
                        const float expected = not_finite ? NAN : reference::fp8_round(block_values[index], format, shift);
                        const float actual = decoded(by_columns[(size_t) (block * 32 + index) * columns + column], scale_byte, format);
                        wrong_values += !same_value(actual, expected);
                    }
                }
            }
            test::note(std::format("{} x {} (stride {}), {}: {} of {} values changed by the rounding", rows, columns,
                                   stride, format_name(format), rounded, values.size()));
            CHECK_EQ(wrong_scales, size_t{0});
            CHECK_EQ(wrong_values, size_t{0});
            CHECK(rounded * 4 >= values.size());  // the rounding does something

            // one layout alone writes only that layout
            uint8_t *row_only = gpu::device_alloc<uint8_t>(device, values.size(), "row_only");
            uint8_t *row_only_scales = gpu::device_alloc<uint8_t>(device, (size_t) rows * row_scale_stride, "row_only_scales");
            SPC_CUDA(spc_mx_quantize_bf16(device.stream, device_values, rows, columns, stride, format, row_only,
                                          row_only_scales, nullptr, nullptr));
            CHECK(gpu::device_download(device, row_only, values.size()) == by_rows);
        }
    }
    // refused: columns that are not a multiple of 64, a scale buffer without codes
    uint16_t *dummy = gpu::device_alloc<uint16_t>(device, 64 * 96, "dummy");
    uint8_t *codes = gpu::device_alloc<uint8_t>(device, 64 * 96, "codes");
    CHECK_EQ(spc_mx_quantize_bf16(device.stream, dummy, 64, 96, 96, SPC_FP8_E4M3, codes, codes, nullptr, nullptr),
             (int) cudaErrorInvalidValue);
    CHECK_EQ(spc_mx_quantize_bf16(device.stream, dummy, 64, 64, 64, SPC_FP8_E4M3, codes, nullptr, nullptr, nullptr),
             (int) cudaErrorInvalidValue);
}

namespace {

// A matrix quantized by rows on the device, and the values its codes stand for (decoded on the host).
struct MxRows {
    uint8_t *codes = nullptr, *scales = nullptr;
    std::vector<float> values;  // [rows][columns]
};

MxRows quantize_by_rows(gpu::Device &device, const std::vector<uint16_t> &bits, int rows, int columns, int format) {
    MxRows matrix;
    uint16_t *device_bits = gpu::device_alloc<uint16_t>(device, bits.size(), "mx_values");
    gpu::device_upload(device, device_bits, bits);
    const int stride = spc_mx_scale_stride(columns);
    matrix.codes = gpu::device_alloc<uint8_t>(device, bits.size(), "mx_codes");
    matrix.scales = gpu::device_alloc<uint8_t>(device, (size_t) rows * stride, "mx_scales");
    SPC_CUDA(spc_mx_quantize_bf16(device.stream, device_bits, rows, columns, columns, format, matrix.codes, matrix.scales,
                                  nullptr, nullptr));
    const std::vector<uint8_t> codes = gpu::device_download(device, matrix.codes, bits.size());
    const std::vector<uint8_t> scales = gpu::device_download(device, matrix.scales, (size_t) rows * stride);
    matrix.values.resize(bits.size());
    for (int row = 0; row < rows; ++row)
        for (int column = 0; column < columns; ++column) {
            matrix.values[(size_t) row * columns + column] =
                decoded(codes[(size_t) row * columns + column], scales[(size_t) row * stride + column / 32], format);
        }
    return matrix;
}

// true when |result - exact| is at most half a bf16 step of the result plus the error bound of float32 sums of `terms`
// terms ((terms - 1) * 2^-24 * the sum of their magnitudes, doubled for the tensor core's own order of additions)
bool close_to_exact(uint16_t result_bits, double exact, double sum_of_magnitudes, int terms) {
    const double result = (double) bf16_bits_to_f32(result_bits);
    int exponent = 0;
    std::frexp(result == 0.0 ? 1e-38 : result, &exponent);
    return std::fabs(result - exact) <= std::ldexp(1.0, exponent - 9) + sum_of_magnitudes * 2.0 * terms * 0x1p-24;
}

}  // namespace

// The block-scaled products (spc_mx_linear_*): every output is the exact sum of the decoded block values (a host sum in
// double), rounded once to bf16, within the float32 sums' error; the ReLU, the bias and the mask as in the per-tensor
// kernels. Widths that are and are not multiples of 128, rows past a block's end.
TEST_CASE(the_block_scaled_products_are_the_exact_sums_of_the_decoded_blocks) {
    DeviceFixture fixture;
    gpu::Device &device = fixture.device;
    struct Shape {
        int rows, in_width, out_width;
    };
    for (Shape shape : {Shape{150, 192, 128}, Shape{77, 1152, 1024}, Shape{64, 64, 64}}) {
        const int rows = shape.rows, in_width = shape.in_width, out_width = shape.out_width;
        const std::vector<uint16_t> x = blocky_matrix(rows, in_width, in_width, (uint32_t) (rows + in_width));
        std::vector<uint16_t> w = blocky_matrix(out_width, in_width, in_width, (uint32_t) (out_width * 3 + in_width));
        // finite operands for the products (the quantization test covers the rest)
        for (uint16_t &value : w) value = (value & 0x7F80u) == 0x7F80u ? 0x3F80 : value;
        std::vector<uint16_t> x_finite = x;
        for (uint16_t &value : x_finite) value = (value & 0x7F80u) == 0x7F80u ? 0x3F80 : value;
        std::vector<uint16_t> bias(out_width);
        for (int n = 0; n < out_width; ++n) bias[n] = f32_to_bf16_bits(0.01f * (float) (n % 7) - 0.03f);
        const MxRows in = quantize_by_rows(device, x_finite, rows, in_width, SPC_FP8_E4M3);
        const MxRows weight = quantize_by_rows(device, w, out_width, in_width, SPC_FP8_E4M3);
        uint16_t *bias_device = gpu::device_alloc<uint16_t>(device, bias.size(), "bias");
        gpu::device_upload(device, bias_device, bias);
        uint16_t *out = gpu::device_alloc<uint16_t>(device, (size_t) rows * out_width, "out");
        const size_t mask_bytes = (size_t) spc_relu_mask_bytes(rows, out_width);
        uint8_t *mask = gpu::device_alloc<uint8_t>(device, mask_bytes, "mask");
        SPC_CUDA(spc_mx_linear_forward_relu(device.stream, in.codes, in.scales, weight.codes, weight.scales, bias_device,
                                            in_width, out_width, rows, out, mask));
        const std::vector<uint16_t> result = gpu::device_download(device, out, (size_t) rows * out_width);
        const std::vector<uint8_t> mask_bits = gpu::device_download(device, mask, mask_bytes);
        const int64_t mask_row_bytes = spc_relu_mask_row_bits(out_width) / 8;
        size_t wrong = 0, wrong_mask = 0, positive = 0;
        for (int r = 0; r < rows; ++r) {
            for (int n = 0; n < out_width; ++n) {
                double exact = 0.0, magnitudes = 0.0;
                for (int k = 0; k < in_width; ++k) {
                    const double term = (double) in.values[(size_t) r * in_width + k] * weight.values[(size_t) n * in_width + k];
                    exact += term;
                    magnitudes += std::fabs(term);
                }
                exact = std::max(exact + (double) bf16_bits_to_f32(bias[n]), 0.0);
                const uint16_t got = result[(size_t) r * out_width + n];
                wrong += !close_to_exact(got, exact, magnitudes, in_width);
                const bool bit = (mask_bits[(size_t) r * mask_row_bytes + n / 8] >> (n % 8)) & 1u;
                wrong_mask += bit != (bf16_bits_to_f32(got) > 0.0f);
                positive += bit;
            }
        }
        test::note(std::format("forward {} x {} -> {}: {} outputs off, {} positive", rows, in_width, out_width, wrong,
                               positive));
        CHECK_EQ(wrong, size_t{0});
        CHECK_EQ(wrong_mask, size_t{0});
        CHECK(positive * 5 >= (size_t) rows * out_width);  // the ReLU leaves enough to compare

        // the input gradient: grad_out [rows][out] by rows (e5m2) times the transposed weight [in][out] by rows,
        // masked by a ReLU mask of the input
        for (int format : {SPC_FP8_E5M2, SPC_FP8_E4M3}) {
            std::vector<uint16_t> g = blocky_matrix(rows, out_width, out_width, (uint32_t) (rows * 5 + format));
            for (uint16_t &value : g) value = (value & 0x7F80u) == 0x7F80u ? 0x3F80 : value;
            std::vector<uint16_t> w_transposed((size_t) in_width * out_width);
            for (int n = 0; n < out_width; ++n)
                for (int k = 0; k < in_width; ++k) w_transposed[(size_t) k * out_width + n] = w[(size_t) n * in_width + k];
            const MxRows grad = quantize_by_rows(device, g, rows, out_width, format);
            const MxRows weight_t = quantize_by_rows(device, w_transposed, in_width, out_width, SPC_FP8_E4M3);
            const size_t in_mask_bytes = (size_t) spc_relu_mask_bytes(rows, in_width);
            const int64_t in_mask_row_bytes = spc_relu_mask_row_bits(in_width) / 8;
            std::vector<uint8_t> in_mask(in_mask_bytes);
            for (size_t index = 0; index < in_mask.size(); ++index) in_mask[index] = (uint8_t) (index * 37 + 11);
            uint8_t *in_mask_device = gpu::device_alloc<uint8_t>(device, in_mask.size(), "in_mask");
            gpu::device_upload(device, in_mask_device, in_mask);
            uint16_t *grad_in = gpu::device_alloc<uint16_t>(device, (size_t) rows * in_width, "grad_in");
            SPC_CUDA(spc_mx_linear_backward_input_masked(device.stream, grad.codes, grad.scales, format, weight_t.codes,
                                                         weight_t.scales, in_mask_device, in_width, out_width, rows,
                                                         grad_in));
            const std::vector<uint16_t> grad_result = gpu::device_download(device, grad_in, (size_t) rows * in_width);
            size_t wrong_gradients = 0;
            for (int r = 0; r < rows; ++r) {
                for (int k = 0; k < in_width; ++k) {
                    double exact = 0.0, magnitudes = 0.0;
                    for (int n = 0; n < out_width; ++n) {
                        const double term =
                            (double) grad.values[(size_t) r * out_width + n] * weight_t.values[(size_t) k * out_width + n];
                        exact += term;
                        magnitudes += std::fabs(term);
                    }
                    const bool kept = (in_mask[(size_t) r * in_mask_row_bytes + k / 8] >> (k % 8)) & 1u;
                    wrong_gradients += !close_to_exact(grad_result[(size_t) r * in_width + k], kept ? exact : 0.0,
                                                       kept ? magnitudes : 0.0, out_width);
                }
            }
            test::note(std::format("input gradient {} x {} -> {} ({}): {} values off", rows, out_width, in_width,
                                   format_name(format), wrong_gradients));
            CHECK_EQ(wrong_gradients, size_t{0});
        }
    }
}

// The block-scaled weight gradient (spc_mx_weight_gradient): grad_out and in by columns; every weight gradient and
// bias gradient is the exact sum of the decoded values (host, double), rounded once to bf16, within the float32
// sums' error. Row counts that leave a part or a block unfilled, several parts.
TEST_CASE(the_block_scaled_weight_gradient_is_the_exact_sum_of_the_decoded_blocks) {
    DeviceFixture fixture;
    gpu::Device &device = fixture.device;
    struct Shape {
        int rows, in_width, out_width, splits;
    };
    for (Shape shape : {Shape{1000, 192, 128, 3}, Shape{1500, 1152, 1024, 5}, Shape{64, 64, 64, 1}}) {
        for (int format : {SPC_FP8_E5M2, SPC_FP8_E4M3}) {
            const int rows = shape.rows, in_width = shape.in_width, out_width = shape.out_width;
            std::vector<uint16_t> g = blocky_matrix(rows, out_width, out_width, (uint32_t) (rows + format));
            std::vector<uint16_t> x = blocky_matrix(rows, in_width, in_width, (uint32_t) (rows * 7 + in_width));
            for (uint16_t &value : g) value = (value & 0x7F80u) == 0x7F80u ? 0x3F80 : value;
            for (uint16_t &value : x) value = (value & 0x7F80u) == 0x7F80u ? 0x3F80 : value;
            // both by columns, decoded on the host
            const auto by_columns = [&](const std::vector<uint16_t> &bits, int columns, int code_format,
                                        std::vector<float> &decoded_values, uint8_t *&codes, uint8_t *&scales) {
                uint16_t *device_bits = gpu::device_alloc<uint16_t>(device, bits.size(), "values");
                gpu::device_upload(device, device_bits, bits);
                const int stride = spc_mx_scale_stride(rows);
                codes = gpu::device_alloc<uint8_t>(device, bits.size(), "codes");
                scales = gpu::device_alloc<uint8_t>(device, (size_t) columns * stride, "scales");
                SPC_CUDA(spc_mx_quantize_bf16(device.stream, device_bits, rows, columns, columns, code_format, nullptr,
                                              nullptr, codes, scales));
                const std::vector<uint8_t> host_codes = gpu::device_download(device, codes, bits.size());
                const std::vector<uint8_t> host_scales = gpu::device_download(device, scales, (size_t) columns * stride);
                decoded_values.resize(bits.size());
                for (int r = 0; r < rows; ++r)
                    for (int c = 0; c < columns; ++c) {
                        decoded_values[(size_t) r * columns + c] = decoded(host_codes[(size_t) r * columns + c],
                                                                           host_scales[(size_t) c * stride + r / 32], code_format);
                    }
            };
            std::vector<float> g_values, x_values;
            uint8_t *g_codes = nullptr, *g_scales = nullptr, *x_codes = nullptr, *x_scales = nullptr;
            by_columns(g, out_width, format, g_values, g_codes, g_scales);
            by_columns(x, in_width, SPC_FP8_E4M3, x_values, x_codes, x_scales);
            const int splits = shape.splits;
            float *workspace = gpu::device_alloc<float>(
                device, (size_t) spc_fp8_weight_gradient_workspace_floats(out_width, in_width, splits), "workspace");
            uint16_t *grad_weight = gpu::device_alloc<uint16_t>(device, (size_t) out_width * in_width, "grad_weight");
            uint16_t *grad_bias = gpu::device_alloc<uint16_t>(device, (size_t) out_width, "grad_bias");
            SPC_CUDA(spc_mx_weight_gradient(device.stream, g_codes, g_scales, format, x_codes, x_scales, in_width,
                                            out_width, rows, splits, workspace, grad_weight, grad_bias));
            const std::vector<uint16_t> weights = gpu::device_download(device, grad_weight, (size_t) out_width * in_width);
            const std::vector<uint16_t> biases = gpu::device_download(device, grad_bias, (size_t) out_width);
            size_t wrong = 0, wrong_bias = 0;
            for (int o = 0; o < out_width; ++o) {
                double bias_exact = 0.0, bias_magnitudes = 0.0;
                for (int r = 0; r < rows; ++r) {
                    bias_exact += g_values[(size_t) r * out_width + o];
                    bias_magnitudes += std::fabs(g_values[(size_t) r * out_width + o]);
                }
                wrong_bias += !close_to_exact(biases[o], bias_exact, bias_magnitudes, rows);
                for (int i = 0; i < in_width; ++i) {
                    double exact = 0.0, magnitudes = 0.0;
                    for (int r = 0; r < rows; ++r) {
                        const double term = (double) g_values[(size_t) r * out_width + o] * x_values[(size_t) r * in_width + i];
                        exact += term;
                        magnitudes += std::fabs(term);
                    }
                    wrong += !close_to_exact(weights[(size_t) o * in_width + i], exact, magnitudes, rows);
                }
            }
            test::note(std::format("weight gradient over {} rows, {} -> {}, {} parts, {}: {} weights and {} biases off",
                                   rows, in_width, out_width, splits, format_name(format), wrong, wrong_bias));
            CHECK_EQ(wrong, size_t{0});
            CHECK_EQ(wrong_bias, size_t{0});
        }
    }
}

TEST_CASE(block_scales_keep_small_blocks_that_a_tensor_scale_flushes) {
    // one block of tiny values next to one of large values: at the tensor's scale (set by the large block) the tiny
    // ones fall below the format's smallest subnormal and become 0; with a scale per block they keep 3 to 4 bits
    std::vector<float> large(32, 0.0f), tiny(32, 0.0f);
    for (int index = 0; index < 32; ++index) {
        large[index] = 100.0f + (float) index;
        tiny[index] = 1e-4f * (1.0f + 0.03f * (float) index);
    }
    bool not_finite = false;
    const int tensor_shift = reference::fp8_shift_of_amax(131.0f, SPC_FP8_E4M3);
    const int tiny_shift = reference::mx_shift_of_block(tiny.data(), 32, 1, SPC_FP8_E4M3, not_finite);
    CHECK(!not_finite);
    size_t flushed = 0, kept = 0;
    for (float value : tiny) {
        flushed += reference::fp8_round(value, SPC_FP8_E4M3, tensor_shift) == 0.0f;
        kept += std::fabs(reference::fp8_round(value, SPC_FP8_E4M3, tiny_shift) - value) <= value / 16.0f;
    }
    CHECK_EQ(flushed, size_t{32});
    CHECK_EQ(kept, size_t{32});
}
