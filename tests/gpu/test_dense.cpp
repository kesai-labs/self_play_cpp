// Element-wise kernels and column sums of the dense layers (src/gpu/kernels/dense.cu, the column reduction of
// src/gpu/kernels/reduce.cuh) against host formulas, and their fused variants against the separate steps.
//
// What is exact and what is not:
//   - erf and exp differ between the GPU's and the host's math library in the last float32 bit. GELU values are
//     therefore compared to the host formula within one bfloat16 step plus a small absolute term: for negative
//     inputs 1 + erf(x / sqrt(2)) cancels down to a few float32 steps of 1, so the last bit of erf moves the
//     (tiny) result by a large factor. PyTorch's CUDA kernel uses the same formula and has the same tail; the
//     bit-exact comparison with PyTorch is in tests/policy/test_policy_parity.cpp;
//   - a fused kernel must equal the separate kernels it replaces bit for bit (same roundings, same order of
//     additions), and the 8-values-per-thread path must equal the one-value-per-thread path bit for bit;
//   - column sums add in a fixed order that differs from a plain host loop, so they are compared to a float64 sum
//     with a float32 rounding tolerance.
#include "base/float_formats.hpp"
#include "gpu/device.hpp"
#include "gpu/linear.hpp"
#include "tests/harness/test_harness.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <ctime>
#include <format>
#include <limits>
#include <random>
#include <tuple>

namespace {

using namespace spc;

constexpr float SQRT_HALF = 0.70710678118654752440f;

float host_gelu(float x) { return x * 0.5f * (1.0f + std::erf(x * SQRT_HALF)); }

float host_gelu_grad(float dy, float x) {
    const float pdf_scale = (float) (1.12837916709551257390 * 0.70710678118654752440 * 0.5);
    float cdf = (1.0f + std::erf(x * SQRT_HALF)) * 0.5f;
    float pdf = std::exp(-0.5f * x * x) * pdf_scale;
    return dy * (cdf + x * pdf);
}

// One bfloat16 step is at most 2^-7 of the value. The absolute terms cover the cancellation in 1 + erf: a few
// float32 steps of 1, times |x| / 2 (forward, inputs up to about 12) or times the incoming gradient (backward,
// gradients up to about 0.05).
constexpr test::Tolerance GELU_TOLERANCE{.abs = 2e-6, .rel = 1.0 / 128.0};
constexpr test::Tolerance GELU_GRADIENT_TOLERANCE{.abs = 2e-8, .rel = 1.0 / 128.0};

std::vector<uint16_t> random_bf16(size_t count, float scale, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal(0.0f, scale);
    std::vector<uint16_t> bits(count);
    if (count <= (size_t{1} << 24)) {
        for (uint16_t &value : bits) value = f32_to_bf16_bits(normal(rng));
        return bits;
    }
    // large arrays (the production batch size): draws from a table of normal values, which takes a tenth of the time
    std::vector<uint16_t> table(size_t{1} << 16);
    for (uint16_t &value : table) value = f32_to_bf16_bits(normal(rng));
    uint64_t state = 0x9E3779B97F4A7C15ull * (seed + 1);
    for (uint16_t &value : bits) {
        state = state * 6364136223846793005ull + 1442695040888963407ull;
        value = table[state >> 48];
    }
    return bits;
}

std::vector<float> random_f32(size_t count, float scale, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal(0.0f, scale);
    std::vector<float> values(count);
    for (float &value : values) value = normal(rng);
    return values;
}

std::vector<float> bf16_as_f32(const std::vector<uint16_t> &bits) {
    std::vector<float> values(bits.size());
    for (size_t i = 0; i < bits.size(); ++i) values[i] = bf16_bits_to_f32(bits[i]);
    return values;
}

// A device buffer of count elements whose first element sits `offset` elements into a 16-byte aligned allocation:
// offset 0 takes the kernels' 8-values-per-thread path, any other offset their one-value-per-thread path.
template <class Element>
Element *alloc_with_offset(gpu::Device &device, size_t count, size_t offset, const char *name) {
    return gpu::device_alloc<Element>(device, count + offset + 16, name) + offset;
}

struct DeviceFixture {
    gpu::Device device;
    DeviceFixture() { gpu::device_open(device, 0); }
    ~DeviceFixture() { gpu::device_close(device); }
};

// ---- GELU

TEST_CASE(gelu_forward_matches_the_host_formula_on_both_paths) {
    DeviceFixture fixture;
    gpu::Device &device = fixture.device;
    for (size_t count : {size_t{1}, size_t{7}, size_t{8}, size_t{1024 * 37 + 5}}) {
        std::vector<uint16_t> input = random_bf16(count, 2.5f, 11 + (uint32_t) count);
        std::vector<uint16_t> expected(count);
        for (size_t i = 0; i < count; ++i) expected[i] = f32_to_bf16_bits(host_gelu(bf16_bits_to_f32(input[i])));

        std::vector<std::vector<uint16_t>> results;
        for (size_t offset : {size_t{0}, size_t{1}}) {
            uint16_t *in = alloc_with_offset<uint16_t>(device, count, offset, "gelu.in");
            uint16_t *out = alloc_with_offset<uint16_t>(device, count, offset, "gelu.out");
            gpu::device_upload(device, in, input);
            SPC_CUDA(spc_gelu_bf16(device.stream, in, out, (int64_t) count));
            results.push_back(gpu::device_download(device, out, count));
            CHECK_ARRAY_NEAR(bf16_as_f32(results.back()), bf16_as_f32(expected), GELU_TOLERANCE);

            // fused with the cast to float32: the same bf16 values, widened
            float *out_f32 = alloc_with_offset<float>(device, count, offset, "gelu.out_f32");
            SPC_CUDA(spc_gelu_bf16_to_f32(device.stream, in, out_f32, (int64_t) count));
            CHECK_ARRAY_EQ(gpu::device_download(device, out_f32, count), bf16_as_f32(results.back()));

            // in place
            SPC_CUDA(spc_gelu_bf16(device.stream, in, in, (int64_t) count));
            CHECK_ARRAY_EQ(gpu::device_download(device, in, count), results.back());
        }
        CHECK_ARRAY_EQ(results[0], results[1]);
    }
}

TEST_CASE(gelu_backward_matches_the_host_formula_and_the_cast_variant_matches_two_steps) {
    DeviceFixture fixture;
    gpu::Device &device = fixture.device;
    for (size_t count : {size_t{1}, size_t{9}, size_t{1024 * 21 + 3}}) {
        std::vector<uint16_t> pre = random_bf16(count, 2.0f, 5 + (uint32_t) count);
        std::vector<float> grad_f32 = random_f32(count, 0.01f, 6 + (uint32_t) count);
        std::vector<uint16_t> grad_bf16(count), expected(count);
        for (size_t i = 0; i < count; ++i) {
            grad_bf16[i] = f32_to_bf16_bits(grad_f32[i]);
            expected[i] = f32_to_bf16_bits(host_gelu_grad(bf16_bits_to_f32(grad_bf16[i]), bf16_bits_to_f32(pre[i])));
        }
        std::vector<std::vector<uint16_t>> results;
        for (size_t offset : {size_t{0}, size_t{1}}) {
            uint16_t *pre_device = alloc_with_offset<uint16_t>(device, count, offset, "gelu_backward.pre");
            uint16_t *grad_device = alloc_with_offset<uint16_t>(device, count, offset, "gelu_backward.grad");
            uint16_t *out = alloc_with_offset<uint16_t>(device, count, offset, "gelu_backward.out");
            // float4 loads need 16-byte alignment in elements of 4 bytes: offset 1 misaligns this buffer too
            float *grad_f32_device = alloc_with_offset<float>(device, count, offset, "gelu_backward.grad_f32");
            gpu::device_upload(device, pre_device, pre);
            gpu::device_upload(device, grad_device, grad_bf16);
            gpu::device_upload(device, grad_f32_device, grad_f32);

            SPC_CUDA(spc_gelu_backward_bf16(device.stream, grad_device, pre_device, out, (int64_t) count));
            results.push_back(gpu::device_download(device, out, count));
            CHECK_ARRAY_NEAR(bf16_as_f32(results.back()), bf16_as_f32(expected), GELU_GRADIENT_TOLERANCE);

            // the head's float32 gradient: rounded to bf16 first, exactly as the two separate steps
            SPC_CUDA(spc_gelu_backward_from_f32(device.stream, grad_f32_device, pre_device, out, (int64_t) count));
            CHECK_ARRAY_EQ(gpu::device_download(device, out, count), results.back());

            // in place on the gradient
            SPC_CUDA(spc_gelu_backward_bf16(device.stream, grad_device, pre_device, grad_device, (int64_t) count));
            CHECK_ARRAY_EQ(gpu::device_download(device, grad_device, count), results.back());
        }
        CHECK_ARRAY_EQ(results[0], results[1]);
    }
}

// ---- column sums

struct ColumnSumCase {
    int64_t row_count;
    int column_count;
};

// Shapes that cover: one chunk, chunk borders (64 rows), one to three levels of the reduction (32 chunks per
// group), column counts below, at and above one block of threads, and columns that are no multiple of 8.
constexpr ColumnSumCase COLUMN_SUM_CASES[] = {
    {1, 1}, {63, 12}, {64, 8}, {65, 257}, {2049, 24}, {5000, 1024}, {70001, 40}, {4097, 2056},
};

std::vector<double> host_column_sums(const std::vector<float> &values, int64_t row_count, int column_count) {
    std::vector<double> sums((size_t) column_count, 0.0);
    for (int64_t row = 0; row < row_count; ++row) {
        for (int column = 0; column < column_count; ++column) sums[(size_t) column] += values[(size_t) (row * column_count + column)];
    }
    return sums;
}

// Bound of the float32 rounding error of a sum of row_count values of standard deviation 1 (a few float32
// epsilons of the sum of their magnitudes). A dropped chunk of rows changes a column sum by several units.
double sum_tolerance(int64_t row_count) { return 1e-5 + 4e-7 * (double) row_count; }

TEST_CASE(column_sums_match_a_float64_sum_and_accumulate_into_the_output) {
    DeviceFixture fixture;
    gpu::Device &device = fixture.device;
    for (const ColumnSumCase &test_case : COLUMN_SUM_CASES) {
        const size_t count = (size_t) (test_case.row_count * test_case.column_count);
        const size_t columns = (size_t) test_case.column_count;
        std::vector<uint16_t> input_bf16 = random_bf16(count, 1.0f, 3 + (uint32_t) count);
        std::vector<float> input_f32 = random_f32(count, 1.0f, 4 + (uint32_t) count);
        std::vector<float> initial = random_f32(columns, 1.0f, 9);
        float *scratch = gpu::device_alloc<float>(
            device, (size_t) spc_column_sum_partial_rows(test_case.row_count) * columns, "column_sum.scratch");
        float *out = gpu::device_alloc<float>(device, columns, "column_sum.out");
        const double tolerance = sum_tolerance(test_case.row_count);

        // float32 input
        float *in_f32 = gpu::device_alloc<float>(device, count, "column_sum.in_f32");
        gpu::device_upload(device, in_f32, input_f32);
        gpu::device_upload(device, out, initial);
        SPC_CUDA(spc_column_sum_f32(device.stream, in_f32, test_case.row_count, test_case.column_count, scratch, out));
        std::vector<float> sums_f32 = gpu::device_download(device, out, columns);
        std::vector<double> expected_f32 = host_column_sums(input_f32, test_case.row_count, test_case.column_count);
        for (size_t column = 0; column < columns; ++column) {
            CHECK_NEAR(sums_f32[column], expected_f32[column] + initial[column], tolerance);
        }
        // the same call again gives the same bits: the order of the additions is fixed
        gpu::device_upload(device, out, initial);
        SPC_CUDA(spc_column_sum_f32(device.stream, in_f32, test_case.row_count, test_case.column_count, scratch, out));
        CHECK_ARRAY_EQ(gpu::device_download(device, out, columns), sums_f32);

        // bf16 input, plain and rounded to bf16
        uint16_t *in_bf16 = gpu::device_alloc<uint16_t>(device, count, "column_sum.in_bf16");
        gpu::device_upload(device, in_bf16, input_bf16);
        std::vector<double> expected_bf16 =
            host_column_sums(bf16_as_f32(input_bf16), test_case.row_count, test_case.column_count);
        SPC_CUDA(spc_zero_f32(device.stream, out, (int64_t) columns));
        SPC_CUDA(spc_column_sum_bf16(device.stream, in_bf16, test_case.row_count, test_case.column_count, scratch, out, 0));
        std::vector<float> sums_bf16 = gpu::device_download(device, out, columns);
        for (size_t column = 0; column < columns; ++column) CHECK_NEAR(sums_bf16[column], expected_bf16[column], tolerance);

        SPC_CUDA(spc_zero_f32(device.stream, out, (int64_t) columns));
        SPC_CUDA(spc_column_sum_bf16(device.stream, in_bf16, test_case.row_count, test_case.column_count, scratch, out, 1));
        std::vector<float> rounded = gpu::device_download(device, out, columns);
        for (size_t column = 0; column < columns; ++column) {
            CHECK_EQ(rounded[column], round_to_bf16(sums_bf16[column]));  // one rounding of the float32 sum
        }
    }
}

TEST_CASE(gelu_backward_with_bias_sum_equals_the_two_separate_kernels) {
    DeviceFixture fixture;
    gpu::Device &device = fixture.device;
    // column counts are multiples of 8; 2056 columns need two blocks per chunk of rows
    for (const ColumnSumCase &test_case : {ColumnSumCase{1, 8}, ColumnSumCase{63, 24}, ColumnSumCase{64, 1024},
                                           ColumnSumCase{65, 1024}, ColumnSumCase{5000, 1024},
                                           ColumnSumCase{70001, 40}, ColumnSumCase{4097, 2056}}) {
        const size_t count = (size_t) (test_case.row_count * test_case.column_count);
        const size_t columns = (size_t) test_case.column_count;
        std::vector<uint16_t> pre = random_bf16(count, 2.0f, 21 + (uint32_t) count);
        std::vector<float> grad_f32 = random_f32(count, 0.01f, 22 + (uint32_t) count);
        std::vector<uint16_t> grad_bf16(count);
        for (size_t i = 0; i < count; ++i) grad_bf16[i] = f32_to_bf16_bits(grad_f32[i]);
        std::vector<float> initial = random_f32(columns, 0.01f, 23);

        uint16_t *pre_device = gpu::device_alloc<uint16_t>(device, count, "fused.pre");
        uint16_t *grad_device = gpu::device_alloc<uint16_t>(device, count, "fused.grad");
        float *grad_f32_device = gpu::device_alloc<float>(device, count, "fused.grad_f32");
        uint16_t *separate_out = gpu::device_alloc<uint16_t>(device, count, "fused.separate_out");
        uint16_t *fused_out = gpu::device_alloc<uint16_t>(device, count, "fused.fused_out");
        float *scratch = gpu::device_alloc<float>(
            device, (size_t) spc_column_sum_partial_rows(test_case.row_count) * columns, "fused.scratch");
        float *sums = gpu::device_alloc<float>(device, columns, "fused.sums");
        gpu::device_upload(device, pre_device, pre);
        gpu::device_upload(device, grad_device, grad_bf16);
        gpu::device_upload(device, grad_f32_device, grad_f32);

        // the two separate kernels
        gpu::device_upload(device, sums, initial);
        SPC_CUDA(spc_gelu_backward_bf16(device.stream, grad_device, pre_device, separate_out, (int64_t) count));
        SPC_CUDA(spc_column_sum_bf16(device.stream, separate_out, test_case.row_count, test_case.column_count, scratch, sums, 1));
        std::vector<uint16_t> expected_grad = gpu::device_download(device, separate_out, count);
        std::vector<float> expected_sums = gpu::device_download(device, sums, columns);

        // fused, from the float32 gradient (reads grad_f32, so it runs before the in-place call below)
        gpu::device_upload(device, sums, initial);
        SPC_CUDA(spc_gelu_backward_bias_from_f32(device.stream, grad_f32_device, pre_device, fused_out,
                                                 test_case.row_count, test_case.column_count, scratch, sums));
        CHECK_ARRAY_EQ(gpu::device_download(device, fused_out, count), expected_grad);
        CHECK_ARRAY_EQ(gpu::device_download(device, sums, columns), expected_sums);

        // fused, from the bf16 gradient, in place
        gpu::device_upload(device, sums, initial);
        SPC_CUDA(spc_gelu_backward_bias_bf16(device.stream, grad_device, pre_device, grad_device, test_case.row_count,
                                             test_case.column_count, scratch, sums));
        CHECK_ARRAY_EQ(gpu::device_download(device, grad_device, count), expected_grad);
        CHECK_ARRAY_EQ(gpu::device_download(device, sums, columns), expected_sums);
    }
}

TEST_CASE(gelu_backward_with_bias_sum_rejects_shapes_it_cannot_handle) {
    DeviceFixture fixture;
    gpu::Device &device = fixture.device;
    uint16_t *bf16 = gpu::device_alloc<uint16_t>(device, 4096, "reject.bf16");
    float *f32 = gpu::device_alloc<float>(device, 4096, "reject.f32");
    // a column count that is no multiple of 8, no rows, a misaligned buffer
    CHECK(spc_gelu_backward_bias_bf16(device.stream, bf16, bf16, bf16, 4, 12, f32, f32) != 0);
    CHECK(spc_gelu_backward_bias_bf16(device.stream, bf16, bf16, bf16, 0, 8, f32, f32) != 0);
    CHECK(spc_gelu_backward_bias_bf16(device.stream, bf16 + 1, bf16, bf16, 4, 8, f32, f32) != 0);
    CHECK(spc_gelu_backward_bias_from_f32(device.stream, f32 + 1, bf16, bf16, 4, 8, f32, f32) != 0);
    CHECK(spc_column_sum_f32(device.stream, f32, 0, 8, f32, f32) != 0);
}

// ---- small element-wise kernels

TEST_CASE(accumulate_bf16_and_relu_backward_match_the_host) {
    DeviceFixture fixture;
    gpu::Device &device = fixture.device;
    for (size_t count : {size_t{1}, size_t{15}, size_t{1024 * 9 + 6}}) {
        std::vector<uint16_t> addend = random_bf16(count, 1.0f, 31 + (uint32_t) count);
        std::vector<float> base = random_f32(count, 1.0f, 32 + (uint32_t) count);
        std::vector<float> expected_sum(count), expected_relu(count);
        std::vector<float> activation = random_f32(count, 1.0f, 33 + (uint32_t) count);
        for (size_t i = 0; i < count; ++i) {
            expected_sum[i] = base[i] + bf16_bits_to_f32(addend[i]);
            if (i % 5 == 0) activation[i] = 0.0f;  // the ReLU output is exactly zero where the unit was off
            expected_relu[i] = activation[i] > 0.0f ? base[i] : 0.0f;
        }
        for (size_t offset : {size_t{0}, size_t{1}}) {
            uint16_t *addend_device = alloc_with_offset<uint16_t>(device, count, offset, "accumulate.in");
            float *out = alloc_with_offset<float>(device, count, offset, "accumulate.out");
            gpu::device_upload(device, addend_device, addend);
            gpu::device_upload(device, out, base);
            SPC_CUDA(spc_accumulate_bf16(device.stream, addend_device, out, (int64_t) count));
            CHECK_ARRAY_EQ(gpu::device_download(device, out, count), expected_sum);
        }
        float *grad = gpu::device_alloc<float>(device, count, "relu.grad");
        float *activation_device = gpu::device_alloc<float>(device, count, "relu.activation");
        gpu::device_upload(device, grad, base);
        gpu::device_upload(device, activation_device, activation);
        SPC_CUDA(spc_relu_backward_f32(device.stream, grad, activation_device, (int64_t) count));
        CHECK_ARRAY_EQ(gpu::device_download(device, grad, count), expected_relu);
    }
}

// spc_add_bf16: the float32 sum of two bf16 values, rounded once to bf16 (torch.add on bf16 tensors). Random values of
// one magnitude and of magnitudes far apart (the sum then needs the rounding), exact cancellation, ties, zeros and
// infinities; aligned and unaligned buffers, a length that leaves a tail, and the sum written over its first operand.
TEST_CASE(add_bf16_is_the_rounded_float32_sum) {
    DeviceFixture fixture;
    gpu::Device &device = fixture.device;
    for (size_t count : {size_t{1}, size_t{15}, size_t{1024 * 9 + 6}}) {
        std::vector<uint16_t> a = random_bf16(count, 1.0f, 51 + (uint32_t) count);
        std::vector<uint16_t> b = random_bf16(count, 1.0f, 52 + (uint32_t) count);
        const std::vector<uint16_t> small = random_bf16(count, 1.0f / 4096.0f, 53 + (uint32_t) count);
        for (size_t i = 0; i < count; ++i) {
            if (i % 7 == 3) b[i] = small[i];                          // exponents far apart: an inexact bf16 sum
            if (i % 11 == 5) b[i] = (uint16_t) (a[i] ^ 0x8000u);       // b = -a: the sum is exactly zero
            if (i % 13 == 6) a[i] = 0x3F80, b[i] = 0x3B80;             // 1 + 2^-8: a tie, to the even neighbour (1)
            if (i % 13 == 7) a[i] = 0x3F81, b[i] = 0x3B80;             // (1 + 2^-7) + 2^-8: a tie, upwards to even
            if (i % 17 == 8) a[i] = 0x0000, b[i] = 0x8000;             // +0 + -0
            if (i % 19 == 9) a[i] = 0x7F80;                            // infinity
        }
        std::vector<uint16_t> expected(count);
        for (size_t i = 0; i < count; ++i) {
            expected[i] = (uint16_t) f32_to_bf16_bits(bf16_bits_to_f32(a[i]) + bf16_bits_to_f32(b[i]));
        }
        if (count > 20) {
            CHECK(expected[6] == 0x3F80 && expected[7] == 0x3F82);
        }
        for (size_t offset : {size_t{0}, size_t{1}}) {
            uint16_t *a_device = alloc_with_offset<uint16_t>(device, count, offset, "add.a");
            uint16_t *b_device = alloc_with_offset<uint16_t>(device, count, offset, "add.b");
            uint16_t *out = alloc_with_offset<uint16_t>(device, count, offset, "add.out");
            gpu::device_upload(device, a_device, a);
            gpu::device_upload(device, b_device, b);
            SPC_CUDA(spc_add_bf16(device.stream, a_device, b_device, out, (int64_t) count));
            CHECK_ARRAY_EQ(gpu::device_download(device, out, count), expected);
            // with the largest magnitude of the sums (bf16 bits, an infinity above every number): the same sums
            uint32_t expected_amax = 0;
            for (uint16_t value : expected) expected_amax = std::max<uint32_t>(expected_amax, value & 0x7FFFu);
            uint32_t *amax = gpu::device_alloc<uint32_t>(device, 1, "add.amax");
            gpu::device_upload(device, amax, std::vector<uint32_t>{0u});
            gpu::device_upload(device, out, std::vector<uint16_t>(count, 0));
            SPC_CUDA(spc_add_bf16_with_amax(device.stream, a_device, b_device, out, (int64_t) count, amax));
            CHECK_ARRAY_EQ(gpu::device_download(device, out, count), expected);
            CHECK_EQ(gpu::device_download(device, amax, 1)[0], expected_amax);
            // in place: the sum over its first operand
            SPC_CUDA(spc_add_bf16(device.stream, a_device, b_device, a_device, (int64_t) count));
            CHECK_ARRAY_EQ(gpu::device_download(device, a_device, count), expected);
        }
    }
}

// Value-head-only inputs (policy/policy.hpp): the gather of observation columns into a padded bf16 matrix, from
// f16 or f32 rows, with and without a row index, and the critic head's add-and-ReLU kernel, both exact against the
// host.
TEST_CASE(value_head_inputs_gather_and_their_product_match_the_host_bit_for_bit) {
    DeviceFixture fixture;
    gpu::Device &device = fixture.device;
    const int64_t stride = 37, rows = 1031;
    const int32_t column = 30, count = 7, pad = 8, width = 96;
    std::mt19937 rng(77);
    std::uniform_real_distribution<float> uniform(-2.0f, 2.0f);
    std::vector<float> rows_f32((size_t) (rows * stride));
    std::vector<uint16_t> rows_f16(rows_f32.size());
    for (size_t i = 0; i < rows_f32.size(); ++i) {
        rows_f16[i] = f32_to_f16_bits(uniform(rng));
        rows_f32[i] = uniform(rng);
    }
    std::vector<int32_t> row_index((size_t) rows);
    for (int64_t b = 0; b < rows; ++b) row_index[(size_t) b] = (int32_t) ((b * 389) % rows);
    uint16_t *f16_device = gpu::device_alloc<uint16_t>(device, rows_f16.size(), "gather.f16");
    float *f32_device = gpu::device_alloc<float>(device, rows_f32.size(), "gather.f32");
    int32_t *index_device = gpu::device_alloc<int32_t>(device, row_index.size(), "gather.index");
    uint16_t *gathered = gpu::device_alloc<uint16_t>(device, (size_t) (rows * pad), "gather.out");
    gpu::device_upload(device, f16_device, rows_f16);
    gpu::device_upload(device, f32_device, rows_f32);
    gpu::device_upload(device, index_device, row_index);
    for (const bool use_f32 : {false, true}) {
        for (const bool use_index : {false, true}) {
            std::vector<uint16_t> expected((size_t) (rows * pad), 0);
            for (int64_t b = 0; b < rows; ++b) {
                const int64_t row = use_index ? row_index[(size_t) b] : b;
                for (int32_t c = 0; c < count; ++c) {
                    const size_t at = (size_t) (row * stride + column + c);
                    const float value = use_f32 ? rows_f32[at] : f16_bits_to_f32(rows_f16[at]);
                    expected[(size_t) (b * pad + c)] = f32_to_bf16_bits(value);
                }
            }
            SPC_CUDA(spc_gather_columns_bf16(device.stream, use_f32 ? nullptr : f16_device, use_f32 ? f32_device : nullptr,
                                             use_index ? index_device : nullptr, stride, column, count, pad, rows,
                                             gathered));
            CHECK_ARRAY_EQ(gpu::device_download(device, gathered, (size_t) (rows * pad)), expected);
        }
    }

    // hidden = bf16(relu(hidden + sum_k inputs[k] * weight[j][k])), one fused multiply-add per k in k order
    const std::vector<uint16_t> inputs = gpu::device_download(device, gathered, (size_t) (rows * pad));
    const std::vector<uint16_t> weight = random_bf16((size_t) (width * pad), 1.0f, 78);
    const int64_t hidden_stride = width + 32;  // a head's columns of a wider buffer
    const std::vector<uint16_t> hidden = random_bf16((size_t) (rows * hidden_stride), 3.0f, 79);
    std::vector<uint16_t> expected = hidden;
    for (int64_t r = 0; r < rows; ++r) {
        for (int32_t j = 0; j < width; ++j) {
            float sum = 0.0f;
            for (int32_t k = 0; k < pad; ++k) {
                sum = std::fma(bf16_bits_to_f32(inputs[(size_t) (r * pad + k)]),
                               bf16_bits_to_f32(weight[(size_t) (j * pad + k)]), sum);
            }
            uint16_t &value = expected[(size_t) (r * hidden_stride + j)];
            value = f32_to_bf16_bits(std::max(bf16_bits_to_f32(value) + sum, 0.0f));
        }
    }
    uint16_t *hidden_device = gpu::device_alloc<uint16_t>(device, hidden.size(), "add_inputs.hidden");
    uint16_t *weight_device = gpu::device_alloc<uint16_t>(device, weight.size(), "add_inputs.weight");
    gpu::device_upload(device, hidden_device, hidden);
    gpu::device_upload(device, weight_device, weight);
    SPC_CUDA(spc_add_inputs_product_relu_bf16(device.stream, hidden_device, hidden_stride, width, gathered,
                                              weight_device, pad, rows));
    CHECK_ARRAY_EQ(gpu::device_download(device, hidden_device, hidden.size()), expected);
}

TEST_CASE(the_cast_to_bf16_rounds_to_nearest_even) {
    DeviceFixture fixture;
    gpu::Device &device = fixture.device;
    // random values, then the cases a rounding can get wrong: ties (the 8 bits behind the kept ones are 0x80), a
    // carry into the exponent, the largest values (rounding up to infinity), zeros, subnormals and infinities
    std::vector<float> values = random_f32(4099, 3.0f, 41);
    for (uint32_t bits : {0x3F808000u, 0x3F818000u, 0x3FFF8000u, 0x3FFFFFFFu, 0x7F7FFFFFu, 0x7F7F7FFFu, 0x00000000u,
                          0x80000000u, 0x00000001u, 0x00008000u, 0x00018000u, 0x7F800000u}) {
        float value;
        std::memcpy(&value, &bits, sizeof value);
        values.push_back(value);
        values.push_back(-value);
    }
    std::vector<uint16_t> expected(values.size());
    for (size_t i = 0; i < values.size(); ++i) expected[i] = f32_to_bf16_bits(values[i]);
    CHECK(expected[4099] == 0x3F80 && expected[4101] == 0x3F82);  // the two ties go to the even neighbour
    for (size_t offset : {size_t{0}, size_t{1}}) {
        float *in = alloc_with_offset<float>(device, values.size(), offset, "cast.in");
        uint16_t *out = alloc_with_offset<uint16_t>(device, values.size(), offset, "cast.out");
        gpu::device_upload(device, in, values);
        SPC_CUDA(spc_f32_to_bf16(device.stream, in, out, (int64_t) values.size()));
        CHECK_ARRAY_EQ(gpu::device_download(device, out, values.size()), expected);
    }
}

// ---- the float32 head on the tensor cores

TEST_CASE(the_three_bf16_pieces_of_a_float32_value_sum_to_it_exactly) {
    gpu::Device device;
    gpu::device_open(device, 0);
    // weights of every magnitude a network has, values with all 24 mantissa bits in use, exact bf16 values, the
    // smallest and largest normal numbers that still split exactly, both zeros, and values that are not finite
    std::vector<float> values = random_f32(200000, 0.05f, 3);
    std::mt19937 rng(8);
    for (int idx = 0; idx < 20000; ++idx) {
        const uint32_t mantissa = rng() & 0x7FFFFFu;
        const uint32_t exponent = 127u - 40u + rng() % 80u;
        values.push_back(f32_from_bits((rng() & 0x80000000u) | (exponent << 23) | mantissa));
        values.push_back(f32_from_bits((exponent << 23) | 0x7FFFFFu));
    }
    // ... and the top of the range, where the nearest bf16 value is infinity
    for (float special : {0.0f, -0.0f, 1.0f, -1.0f, 0.5f, 1.0f + 0x1p-23f, 1.0f - 0x1p-24f, 0x1.fffffep+100f, 1e-30f,
                          -1e-30f, 3.0f, 0x1.01p0f, 0x1.0101p0f, 0x1.010101p0f, 0x1.fffffep+127f, -0x1.fffffep+127f,
                          0x1.ffp+127f, 0x1.fe8p+127f, 0x1.fefffep+127f, -0x1.ff0002p+127f}) {
        values.push_back(special);
    }
    const size_t finite_count = values.size();
    values.push_back(std::numeric_limits<float>::infinity());
    values.push_back(-std::numeric_limits<float>::infinity());
    values.push_back(std::numeric_limits<float>::quiet_NaN());
    float *device_values = gpu::device_alloc<float>(device, values.size(), "values");
    uint16_t *pieces[3];
    for (uint16_t *&piece : pieces) piece = gpu::device_alloc<uint16_t>(device, values.size(), "piece");
    gpu::device_upload(device, device_values, values);
    SPC_CUDA(spc_split_f32_bf16x3(device.stream, device_values, pieces[0], pieces[1], pieces[2],
                                  (int64_t) values.size()));
    const std::vector<uint16_t> high = gpu::device_download(device, pieces[0], values.size());
    const std::vector<uint16_t> middle = gpu::device_download(device, pieces[1], values.size());
    const std::vector<uint16_t> low = gpu::device_download(device, pieces[2], values.size());
    size_t wrong_sum = 0, wrong_high = 0;
    for (size_t idx = 0; idx < finite_count; ++idx) {
        // float64 holds the three pieces and their sum without rounding
        const double sum = (double) bf16_bits_to_f32(high[idx]) + (double) bf16_bits_to_f32(middle[idx])
                           + (double) bf16_bits_to_f32(low[idx]);
        wrong_sum += sum != (double) values[idx];
        // the high piece is the nearest bf16 value, or the largest one where the nearest would be infinity
        const uint16_t nearest = f32_to_bf16_bits(values[idx]);
        const uint16_t expected_high =
            std::isinf(bf16_bits_to_f32(nearest)) ? (uint16_t) ((nearest & 0x8000u) | 0x7F7Fu) : nearest;
        wrong_high += high[idx] != expected_high;
    }
    CHECK_EQ(wrong_sum, size_t{0});
    CHECK_EQ(wrong_high, size_t{0});
    CHECK_EQ(high[finite_count + 0], f32_to_bf16_bits(std::numeric_limits<float>::infinity()));
    CHECK_EQ(high[finite_count + 1], f32_to_bf16_bits(-std::numeric_limits<float>::infinity()));
    CHECK(std::isnan(bf16_bits_to_f32(high[finite_count + 2])));
    for (size_t idx = finite_count; idx < values.size(); ++idx) {
        CHECK_EQ(middle[idx], uint16_t{0});
        CHECK_EQ(low[idx], uint16_t{0});
    }
    gpu::device_close(device);
}

TEST_CASE(the_three_product_layer_is_the_float32_layer_up_to_float32_rounding) {
    // relu(in @ W^T + bias) with a bf16-valued input: three bf16 tensor-core products of the weight's pieces
    // against one float32 product. Both add the same exact products in another order, so each stays within a few
    // float32 steps of the sum of the terms' magnitudes of the exact result (float64 here); a wrong piece, order
    // or epilogue would be off by 1e-3 of it or more. Sizes: the head's (1,024 -> 256) and an odd one.
    gpu::Device device;
    gpu::device_open(device, 0);
    struct Shape {
        int rows, in_width, out_width;
    };
    for (Shape shape : {Shape{700, 1024, 256}, Shape{16384, 1024, 256}, Shape{333, 96, 40}}) {
        const size_t rows = (size_t) shape.rows, in_width = (size_t) shape.in_width, out_width = (size_t) shape.out_width;
        const std::vector<uint16_t> input_bits = random_bf16(rows * in_width, 0.7f, 21);
        const std::vector<float> input = bf16_as_f32(input_bits);
        const std::vector<float> weight = random_f32(out_width * in_width, 0.04f, 22);
        const std::vector<float> bias = random_f32(out_width, 0.1f, 23);
        uint16_t *device_input_bits = gpu::device_alloc<uint16_t>(device, input_bits.size(), "input bf16");
        float *device_input = gpu::device_alloc<float>(device, input.size(), "input f32");
        float *device_weight = gpu::device_alloc<float>(device, weight.size(), "weight");
        float *device_bias = gpu::device_alloc<float>(device, bias.size(), "bias");
        uint16_t *pieces[3];
        for (uint16_t *&piece : pieces) piece = gpu::device_alloc<uint16_t>(device, weight.size(), "piece");
        float *device_exact = gpu::device_alloc<float>(device, rows * out_width, "float32 layer");
        float *device_split = gpu::device_alloc<float>(device, rows * out_width, "three-product layer");
        gpu::device_upload(device, device_input_bits, input_bits);
        gpu::device_upload(device, device_input, input);
        gpu::device_upload(device, device_weight, weight);
        gpu::device_upload(device, device_bias, bias);
        SPC_CUDA(spc_split_f32_bf16x3(device.stream, device_weight, pieces[0], pieces[1], pieces[2],
                                      (int64_t) weight.size()));
        gpu::linear_forward_relu_f32(device, device_weight, device_bias, shape.in_width, shape.out_width, device_input,
                                     device_exact, shape.rows);
        gpu::linear_forward_relu_bf16x3(device, pieces[0], pieces[1], pieces[2], device_bias, shape.in_width,
                                        shape.out_width, device_input_bits, device_split, shape.rows);
        const std::vector<float> exact = gpu::device_download(device, device_exact, rows * out_width);
        const std::vector<float> split = gpu::device_download(device, device_split, rows * out_width);
        double worst_exact = 0.0, worst_split = 0.0;
        size_t positive = 0, checked = 0;
        for (size_t row = 0; row < rows; row += std::max<size_t>(rows / 64, 1)) {  // 64 rows are enough for the host
            for (size_t out = 0; out < out_width; ++out) {
                double sum = bias[out], magnitude = std::fabs(bias[out]);
                for (size_t in = 0; in < in_width; ++in) {
                    const double term = (double) input[row * in_width + in] * (double) weight[out * in_width + in];
                    sum += term;
                    magnitude += std::fabs(term);
                }
                const double expected = std::max(sum, 0.0);
                worst_exact = std::max(worst_exact, std::fabs(exact[row * out_width + out] - expected) / magnitude);
                worst_split = std::max(worst_split, std::fabs(split[row * out_width + out] - expected) / magnitude);
                positive += expected > 0.0;
                ++checked;
            }
        }
        size_t identical = 0;
        for (size_t idx = 0; idx < exact.size(); ++idx) identical += f32_bits(exact[idx]) == f32_bits(split[idx]);
        test::note(std::format("{} x {} -> {}: error over the sum of magnitudes, float32 layer {:.2e}, three products "
                               "{:.2e}; {:.0f} % of the outputs bit-identical",
                               shape.rows, shape.in_width, shape.out_width, worst_exact, worst_split,
                               100.0 * (double) identical / (double) exact.size()));
        CHECK(worst_split <= 2e-6);
        CHECK(worst_exact <= 2e-6);
        CHECK(positive * 4 > checked && positive * 4 < checked * 3);  // ReLU cuts some outputs and not all
    }
    gpu::device_close(device);
}

// ---- ReLU trunk

// The ReLU mask of a [rows][columns] matrix in the layout of gpu_api.h, computed on the host.
std::vector<uint8_t> host_relu_mask(const std::vector<uint16_t> &activation, size_t rows, size_t columns) {
    const size_t row_bytes = (size_t) spc_relu_mask_row_bits((int64_t) columns) / 8;
    std::vector<uint8_t> mask(rows * row_bytes, 0);
    for (size_t row = 0; row < rows; ++row) {
        for (size_t column = 0; column < columns; ++column) {
            // PyTorch's rule for the ReLU's gradient: none where the output is <= 0 (so a NaN passes it on)
            if (!(bf16_bits_to_f32(activation[row * columns + column]) <= 0.0f)) {
                mask[row * row_bytes + column / 8] |= (uint8_t) (1u << (column % 8));
            }
        }
    }
    return mask;
}

bool mask_bit(const std::vector<uint8_t> &mask, size_t row, size_t column, size_t columns) {
    const size_t row_bytes = (size_t) spc_relu_mask_row_bits((int64_t) columns) / 8;
    return (mask[row * row_bytes + column / 8] >> (column % 8)) & 1u;
}

TEST_CASE(relu_mask_cast_and_masked_cast_match_the_host_on_both_paths) {
    DeviceFixture fixture;
    gpu::Device &device = fixture.device;
    struct Shape {
        size_t rows, columns;
    };
    // widths: whole mask words, a width with padding bits, one that ends inside a mask word, one that is not a
    // multiple of 8 (value-by-value path)
    for (Shape shape : {Shape{37, 1024}, Shape{5, 1152}, Shape{9, 64}, Shape{7, 40}, Shape{11, 100}, Shape{300, 384}}) {
        const size_t count = shape.rows * shape.columns;
        std::vector<uint16_t> activation = random_bf16(count, 1.0f, 61 + (uint32_t) count);
        // the values a comparison with zero can get wrong: both zeros, the smallest values, infinities, NaN
        const uint16_t specials[] = {0x0000, 0x8000, 0x0001, 0x8001, 0x7F80, 0xFF80, 0x7FC0, 0xFFC0, 0x0080};
        for (size_t i = 0; i < count; i += 3) activation[i] = specials[(i / 3) % std::size(specials)];
        const std::vector<float> gradient = random_f32(count, 0.02f, 62 + (uint32_t) count);
        const std::vector<uint8_t> expected_mask = host_relu_mask(activation, shape.rows, shape.columns);
        std::vector<uint16_t> expected_gradient(count);
        for (size_t row = 0; row < shape.rows; ++row) {
            for (size_t column = 0; column < shape.columns; ++column) {
                const size_t i = row * shape.columns + column;
                expected_gradient[i] = mask_bit(expected_mask, row, column, shape.columns) ? f32_to_bf16_bits(gradient[i]) : 0;
            }
        }
        const size_t mask_bytes = (size_t) spc_relu_mask_bytes((int64_t) shape.rows, (int64_t) shape.columns);
        REQUIRE(mask_bytes == expected_mask.size());
        for (size_t offset : {size_t{0}, size_t{1}}) {  // 16-byte aligned buffers, and buffers that are not
            uint16_t *device_activation = alloc_with_offset<uint16_t>(device, count, offset, "relu.activation");
            float *device_cast = alloc_with_offset<float>(device, count, offset, "relu.cast");
            float *device_gradient = alloc_with_offset<float>(device, count, offset, "relu.gradient");
            uint16_t *device_masked = alloc_with_offset<uint16_t>(device, count, offset, "relu.masked");
            uint8_t *mask_alone = gpu::device_alloc<uint8_t>(device, mask_bytes, "relu.mask_alone");
            uint8_t *mask_with_cast = gpu::device_alloc<uint8_t>(device, mask_bytes, "relu.mask_with_cast");
            gpu::device_upload(device, device_activation, activation);
            gpu::device_upload(device, device_gradient, gradient);
            // stale bits everywhere: the kernels must write every mask byte, the padding included
            gpu::device_upload(device, mask_alone, std::vector<uint8_t>(mask_bytes, 0xFF));
            gpu::device_upload(device, mask_with_cast, std::vector<uint8_t>(mask_bytes, 0xFF));
            SPC_CUDA(spc_relu_mask_bf16(device.stream, device_activation, (int64_t) shape.rows, (int32_t) shape.columns,
                                        mask_alone));
            SPC_CUDA(spc_bf16_to_f32(device.stream, device_activation, (int64_t) shape.rows, (int32_t) shape.columns,
                                     device_cast, mask_with_cast));
            CHECK_ARRAY_EQ(gpu::device_download(device, mask_alone, mask_bytes), expected_mask);
            CHECK_ARRAY_EQ(gpu::device_download(device, mask_with_cast, mask_bytes), expected_mask);
            const std::vector<float> cast = gpu::device_download(device, device_cast, count);
            size_t cast_differences = 0;
            for (size_t i = 0; i < count; ++i) cast_differences += f32_bits(cast[i]) != ((uint32_t) activation[i] << 16);
            CHECK_EQ(cast_differences, (size_t) 0);
            // the cast without a mask
            SPC_CUDA(spc_zero_f32(device.stream, device_cast, (int64_t) count));
            SPC_CUDA(spc_bf16_to_f32(device.stream, device_activation, (int64_t) shape.rows, (int32_t) shape.columns,
                                     device_cast, nullptr));
            const std::vector<float> cast_alone = gpu::device_download(device, device_cast, count);
            cast_differences = 0;
            for (size_t i = 0; i < count; ++i) cast_differences += f32_bits(cast_alone[i]) != ((uint32_t) activation[i] << 16);
            CHECK_EQ(cast_differences, (size_t) 0);
            SPC_CUDA(spc_relu_backward_from_f32(device.stream, device_gradient, mask_alone, (int64_t) shape.rows,
                                                (int32_t) shape.columns, device_masked));
            CHECK_ARRAY_EQ(gpu::device_download(device, device_masked, count), expected_gradient);
        }
    }
    // rejected: no rows, no mask where one is needed, a mask that is not 4-byte aligned
    uint16_t *values = gpu::device_alloc<uint16_t>(device, 1024, "relu.values");
    float *floats = gpu::device_alloc<float>(device, 1024, "relu.floats");
    uint8_t *mask = gpu::device_alloc<uint8_t>(device, 1024, "relu.mask");
    CHECK(spc_relu_mask_bf16(device.stream, values, 0, 64, mask) != 0);
    CHECK(spc_relu_mask_bf16(device.stream, values, 4, 64, nullptr) != 0);
    CHECK(spc_relu_mask_bf16(device.stream, values, 4, 64, mask + 1) != 0);
    CHECK(spc_bf16_to_f32(device.stream, values, 4, 64, nullptr, mask) != 0);
    CHECK(spc_relu_backward_from_f32(device.stream, floats, nullptr, 4, 64, values) != 0);
}

struct LayerShape {
    int rows, in_width, out_width;
};
// From a handful of rows (where cuBLASLt's heuristic picks other algorithms: its own mask-writing epilogue is
// wrong there) to rollout and training sizes, in the trunk's two layer shapes and the small test network's.
const LayerShape RELU_LAYER_SHAPES[] = {{7, 64, 64},       {96, 64, 64},       {96, 1152, 1024},   {130, 384, 64},
                                        {200, 1024, 1024}, {512, 1152, 1024},  {4099, 1024, 1024}, {16384, 1152, 1024},
                                        {40000, 1024, 1024}};
// The two layers of a bf16 head (policy.fp32_heads: false): 1024 -> 256 with the ReLU, then 256 -> 12 logits or
// 256 -> 1 value, and the small test network's 64 -> 12 and 64 -> 1. The products of the second layer are far from
// the trunk's shapes (an inner dimension of 12 or 1 for its input gradient, 12 or 1 output columns for its weight
// gradient), so cuBLASLt's choices for the trunk say nothing about them. Its weight gradient comes from a kernel of
// this module (spc_narrow_weight_gradient_bf16): cuBLASLt's product with the bias gradient is correct for these
// shapes too (measured with this file's checks on 2026-11-21) but about sixty times slower, see linear.hpp.
const LayerShape HEAD_FIRST_LAYER_SHAPES[] = {{7, 1024, 256}, {96, 1024, 256}, {4099, 1024, 256}, {16384, 1024, 256},
                                              {40000, 1024, 256}};
const LayerShape HEAD_SECOND_LAYER_SHAPES[] = {{7, 256, 12},     {7, 256, 1},      {96, 64, 12},    {96, 64, 1},
                                               {130, 256, 12},   {130, 256, 1},    {4099, 256, 12}, {4099, 256, 1},
                                               {16384, 256, 12}, {16384, 256, 1},  {40000, 256, 12}, {40000, 256, 1}};

// Error of a bf16 result against the exact sum of a product, over what is allowed: half a bf16 step of the larger
// of the two (the rounding) plus 4e-6 of the sum of the terms' magnitudes (what the float32 accumulation on the
// tensor cores may lose; the largest measured loss is about 1e-6 of it).
double bf16_error_over_allowed(uint16_t result_bits, double sum, double magnitude) {
    const double result = bf16_bits_to_f32(result_bits);
    const double largest = std::max({std::fabs(result), std::fabs(sum), 1e-30});
    const double half_step = std::ldexp(1.0, std::ilogb(largest) - 8);
    return std::fabs(result - sum) / (half_step + 4e-6 * magnitude);
}

void check_relu_epilogue(gpu::Device &device, LayerShape shape) {
    const size_t rows = (size_t) shape.rows, in_width = (size_t) shape.in_width, out_width = (size_t) shape.out_width;
    const std::vector<uint16_t> input = random_bf16(rows * in_width, 1.0f, 71);
    const std::vector<uint16_t> weight = random_bf16(out_width * in_width, 0.05f, 72);
    const std::vector<uint16_t> bias = random_bf16(out_width, 0.2f, 73);
    uint16_t *device_input = gpu::device_alloc<uint16_t>(device, input.size(), "relu.input");
    uint16_t *device_weight = gpu::device_alloc<uint16_t>(device, weight.size(), "relu.weight");
    uint16_t *device_bias = gpu::device_alloc<uint16_t>(device, bias.size(), "relu.bias");
    uint16_t *plain = gpu::device_alloc<uint16_t>(device, rows * out_width, "relu.plain");
    uint16_t *fused = gpu::device_alloc<uint16_t>(device, rows * out_width, "relu.fused");
    gpu::device_upload(device, device_input, input);
    gpu::device_upload(device, device_weight, weight);
    gpu::device_upload(device, device_bias, bias);
    gpu::linear_forward_bf16(device, device_weight, device_bias, shape.in_width, shape.out_width, device_input,
                             plain, shape.rows);
    gpu::linear_forward_relu_bf16(device, device_weight, device_bias, shape.in_width, shape.out_width, device_input,
                                  fused, shape.rows);
    std::vector<uint16_t> expected = gpu::device_download(device, plain, rows * out_width);
    size_t positive = 0;
    for (uint16_t &value : expected) {
        if (!(bf16_bits_to_f32(value) > 0.0f)) value = 0;
        positive += value != 0;
    }
    CHECK(positive * 4 > expected.size() && positive * 4 < expected.size() * 3);  // the ReLU cuts some and not all
    CHECK_ARRAY_EQ(gpu::device_download(device, fused, rows * out_width), expected);
}

// A layer's forward product against a float64 product of sampled outputs: within the rounding of the exact sum
// (plus the accumulation allowance), and nearly always the exactly rounded value. For the trunk's shapes the
// PyTorch parity tests say this (bit-identical logits); the two layers of a bf16 head have shapes nothing else
// checks, and cuBLASLt chooses its algorithm by shape.
// What was found (RTX 5090, 2026-11-21): the first layer (1024 -> 256) and a 1-output layer are exactly rounded at
// every size. The 12-logit layer is not between 32 and 1,024 rows: 52 to 72 % of the outputs exactly rounded,
// errors of up to tens of bf16 steps, in PyTorch as well (the same cuBLASLt call; the PyTorch parity tests at 96
// rows are bit-identical). From 2,048 rows on it is exact. So exactness is required where the trainer runs these
// products (expect_exact: rollout and update batch sizes), and below that only that the result is the product up
// to bf16-precision sums; the notes record what this GPU does.
// f32_sums: the product from the plan that refuses bf16 partial sums (linear_forward_relu_bf16_f32_sums; with ReLU).
void check_forward_against_float64(gpu::Device &device, LayerShape shape, bool relu, bool expect_exact,
                                   bool f32_sums = false) {
    const size_t rows = (size_t) shape.rows, in_width = (size_t) shape.in_width, out_width = (size_t) shape.out_width;
    const std::vector<uint16_t> input = random_bf16(rows * in_width, 1.0f, 101);
    const std::vector<uint16_t> weight = random_bf16(out_width * in_width, 0.05f, 102);
    const std::vector<uint16_t> bias = random_bf16(out_width, 0.2f, 103);
    uint16_t *device_input = gpu::device_alloc<uint16_t>(device, input.size(), "forward.input");
    uint16_t *device_weight = gpu::device_alloc<uint16_t>(device, weight.size(), "forward.weight");
    uint16_t *device_bias = gpu::device_alloc<uint16_t>(device, bias.size(), "forward.bias");
    uint16_t *device_out = gpu::device_alloc<uint16_t>(device, rows * out_width, "forward.out");
    gpu::device_upload(device, device_input, input);
    gpu::device_upload(device, device_weight, weight);
    gpu::device_upload(device, device_bias, bias);
    if (f32_sums) {
        REQUIRE(relu);
        gpu::linear_forward_relu_bf16_f32_sums(device, device_weight, device_bias, shape.in_width, shape.out_width,
                                               device_input, device_out, shape.rows);
    } else if (relu) {
        gpu::linear_forward_relu_bf16(device, device_weight, device_bias, shape.in_width, shape.out_width, device_input,
                                      device_out, shape.rows);
    } else {
        gpu::linear_forward_bf16(device, device_weight, device_bias, shape.in_width, shape.out_width, device_input,
                                 device_out, shape.rows);
    }
    const std::vector<uint16_t> out_host = gpu::device_download(device, device_out, rows * out_width);
    // about 500 rows spread over the batch (the first and the last among them), every output of a narrow layer
    const size_t row_stride = std::max<size_t>(rows / 500, 1);
    const size_t out_stride = out_width > 16 ? 29 : 1;
    size_t sampled = 0, exact = 0;
    double worst = 0.0, worst_over_magnitude = 0.0;
    auto check_row = [&](size_t row) {
        for (size_t out = 0; out < out_width; out += out_stride) {
            const double bias_value = bf16_bits_to_f32(bias[out]);
            double sum = bias_value, magnitude = std::fabs(bias_value);
            for (size_t in = 0; in < in_width; ++in) {
                const double term = (double) bf16_bits_to_f32(input[row * in_width + in]) *
                                    (double) bf16_bits_to_f32(weight[out * in_width + in]);
                sum += term;
                magnitude += std::fabs(term);
            }
            const double expected = relu ? std::max(sum, 0.0) : sum;
            const uint16_t result = out_host[row * out_width + out];
            ++sampled;
            // the two zeros are the same value
            exact += result == f32_to_bf16_bits((float) expected) || (expected == 0.0 && (result & 0x7FFFu) == 0);
            worst = std::max(worst, bf16_error_over_allowed(result, expected, magnitude));
            worst_over_magnitude =
                std::max(worst_over_magnitude, std::fabs(bf16_bits_to_f32(result) - expected) / magnitude);
        }
    };
    for (size_t row = 0; row < rows; row += row_stride) check_row(row);
    check_row(rows - 1);
    test::note(std::format("{} x {} -> {}{}{}: forward product exactly rounded in {} of {} sampled outputs, largest "
                           "error {:.2f} of the rounding allowance ({:.1e} of the sum of the terms' magnitudes){}",
                           shape.rows, shape.in_width, shape.out_width, relu ? " with ReLU" : "",
                           f32_sums ? " (float32 partial sums only)" : "", exact, sampled, worst, worst_over_magnitude,
                           expect_exact ? "" : "; exactness not required at this size"));
    if (expect_exact) {
        CHECK(worst <= 1.0);
        CHECK(exact * 100 >= sampled * 95);
    } else {
        CHECK(worst_over_magnitude <= 0.1);  // the product, up to sums in bf16 precision
    }
}

// From this many rows on the 12-logit product must be exactly rounded: the smallest rollout batch the trainer's
// automatic batching makes is far above it (16,384 rows), and so is an update chunk.
constexpr int NARROW_FORWARD_EXACT_FROM_ROWS = 4099;

TEST_CASE(the_forward_products_of_a_bf16_head_are_the_rounded_float64_products) {
    DeviceFixture fixture;
    for (LayerShape shape : HEAD_FIRST_LAYER_SHAPES) check_forward_against_float64(fixture.device, shape, true, true);
    for (LayerShape shape : HEAD_SECOND_LAYER_SHAPES) {
        const bool expect_exact = shape.out_width == 1 || shape.rows < 32 || shape.rows >= NARROW_FORWARD_EXACT_FROM_ROWS;
        check_forward_against_float64(fixture.device, shape, false, expect_exact);
    }
}

// One optimizer step per rollout puts all kept rows of a rollout into one minibatch, so the update's products meet a
// new row count every epoch and fill the plan cache (gpu/linear.hpp, LINEAR_MAX_PLANS). Until 2026-11-26 a full
// cache stopped the trainer after about 64 epochs; now it is emptied, and a plan made again gives the first one's bits.
TEST_CASE(a_full_plan_cache_is_emptied_and_a_plan_made_again_gives_the_same_bits) {
    DeviceFixture fixture;
    gpu::Device &device = fixture.device;
    const int in_width = 256, out_width = 64;
    const int max_rows = (int) gpu::LINEAR_MAX_PLANS + 64;
    const std::vector<uint16_t> input = random_bf16((size_t) max_rows * in_width, 1.0f, 301);
    const std::vector<uint16_t> weight = random_bf16((size_t) out_width * in_width, 0.05f, 302);
    const std::vector<uint16_t> bias = random_bf16(out_width, 0.2f, 303);
    uint16_t *device_input = gpu::device_alloc<uint16_t>(device, input.size(), "plan_cache.input");
    uint16_t *device_weight = gpu::device_alloc<uint16_t>(device, weight.size(), "plan_cache.weight");
    uint16_t *device_bias = gpu::device_alloc<uint16_t>(device, bias.size(), "plan_cache.bias");
    uint16_t *device_out = gpu::device_alloc<uint16_t>(device, (size_t) max_rows * out_width, "plan_cache.out");
    gpu::device_upload(device, device_input, input);
    gpu::device_upload(device, device_weight, weight);
    gpu::device_upload(device, device_bias, bias);
    auto product = [&](int rows) {
        gpu::linear_forward_bf16(device, device_weight, device_bias, in_width, out_width, device_input, device_out, rows);
        return gpu::device_download(device, device_out, (size_t) rows * out_width);
    };
    const std::vector<uint16_t> first_before = product(7);
    const std::vector<uint16_t> last_before = product(max_rows);
    // every row count from 1 to max_rows: more shapes than the cache holds
    size_t largest_count = 0;
    for (int rows = 1; rows <= max_rows; ++rows) {
        gpu::linear_forward_bf16(device, device_weight, device_bias, in_width, out_width, device_input, device_out, rows);
        largest_count = std::max(largest_count, gpu::linear_plan_count(device));
    }
    CHECK_EQ(largest_count, gpu::LINEAR_MAX_PLANS);
    CHECK(gpu::linear_plan_count(device) < (size_t) max_rows);  // emptied on the way
    // the plan of 7 rows went when the cache was emptied, the last one was made again after that
    CHECK(product(7) == first_before);
    CHECK(product(max_rows) == last_before);
}

TEST_CASE(the_relu_epilogue_gives_the_bits_of_the_product_followed_by_a_relu) {
    DeviceFixture fixture;
    for (LayerShape shape : RELU_LAYER_SHAPES) check_relu_epilogue(fixture.device, shape);
    for (LayerShape shape : HEAD_FIRST_LAYER_SHAPES) check_relu_epilogue(fixture.device, shape);
}

void check_drelu_epilogue(gpu::Device &device, LayerShape shape) {
    const size_t rows = (size_t) shape.rows, in_width = (size_t) shape.in_width, out_width = (size_t) shape.out_width;
    // the layer's input is a ReLU output: about half of it zero
    std::vector<uint16_t> input = random_bf16(rows * in_width, 1.0f, 81);
    for (uint16_t &value : input) {
        if (!(bf16_bits_to_f32(value) > 0.0f)) value = 0;
    }
    const std::vector<uint16_t> weight = random_bf16(out_width * in_width, 0.05f, 82);
    const std::vector<uint16_t> gradient = random_bf16(rows * out_width, 0.01f, 83);
    const std::vector<uint8_t> host_mask = host_relu_mask(input, rows, in_width);
    uint16_t *device_input = gpu::device_alloc<uint16_t>(device, input.size(), "drelu.input");
    uint16_t *device_weight = gpu::device_alloc<uint16_t>(device, weight.size(), "drelu.weight");
    uint16_t *device_gradient = gpu::device_alloc<uint16_t>(device, gradient.size(), "drelu.gradient");
    uint8_t *device_mask = gpu::device_alloc<uint8_t>(device, host_mask.size(), "drelu.mask");
    uint16_t *plain = gpu::device_alloc<uint16_t>(device, rows * in_width, "drelu.plain");
    uint16_t *fused = gpu::device_alloc<uint16_t>(device, rows * in_width, "drelu.fused");
    gpu::device_upload(device, device_input, input);
    gpu::device_upload(device, device_weight, weight);
    gpu::device_upload(device, device_gradient, gradient);
    SPC_CUDA(spc_relu_mask_bf16(device.stream, device_input, shape.rows, shape.in_width, device_mask));
    CHECK_ARRAY_EQ(gpu::device_download(device, device_mask, host_mask.size()), host_mask);
    gpu::linear_backward_input_bf16(device, device_weight, shape.in_width, shape.out_width, device_gradient, plain,
                                    shape.rows);
    gpu::linear_backward_input_drelu_bf16(device, device_weight, shape.in_width, shape.out_width, device_gradient,
                                          device_mask, fused, shape.rows);
    std::vector<uint16_t> expected = gpu::device_download(device, plain, rows * in_width);
    size_t kept = 0;
    for (size_t row = 0; row < rows; ++row) {
        for (size_t column = 0; column < in_width; ++column) {
            uint16_t &value = expected[row * in_width + column];
            // a masked value is +0; where the product itself is -0 the epilogue keeps that
            if (!mask_bit(host_mask, row, column, in_width)) value = 0;
            kept += mask_bit(host_mask, row, column, in_width);
        }
    }
    CHECK(kept * 4 > expected.size() && kept * 4 < expected.size() * 3);
    const std::vector<uint16_t> fused_host = gpu::device_download(device, fused, rows * in_width);
    if (shape.out_width > 16) {
        CHECK_ARRAY_EQ(fused_host, expected);
        return;
    }
    // A bf16 head's second layer: a value is the sum of only out_width terms (12 logits or 1 value), and cuBLASLt
    // runs that product with another kernel than cublasGemmEx. Both add the terms in float32, each in its own
    // order, so the few values whose exact sum lies next to a rounding boundary come out one bf16 step apart
    // (measured 2026-11-21 on an RTX 5090 for 12 terms: 3 values per million from 4,099 rows on, none below; none
    // for 1 term). So here: a value that differs is not a masked one, it is within the rounding of the exact
    // (float64) sum, and such values are rare.
    size_t differing = 0;
    for (size_t index = 0; index < expected.size(); ++index) {
        if (fused_host[index] == expected[index]) continue;
        ++differing;
        const size_t row = index / in_width, column = index % in_width;
        CHECK(mask_bit(host_mask, row, column, in_width));
        double sum = 0.0, magnitude = 0.0;
        for (size_t out = 0; out < out_width; ++out) {
            const double term = (double) bf16_bits_to_f32(gradient[row * out_width + out]) *
                                (double) bf16_bits_to_f32(weight[out * in_width + column]);
            sum += term;
            magnitude += std::fabs(term);
        }
        CHECK(bf16_error_over_allowed(fused_host[index], sum, magnitude) <= 1.0);
        CHECK(bf16_error_over_allowed(expected[index], sum, magnitude) <= 1.0);
    }
    if (differing > 0) {
        test::note(std::format("{} x {} <- {}: {} of {} values of the masked input gradient differ from cublasGemmEx "
                               "(one bf16 step, both within the rounding of the exact sum)",
                               shape.rows, shape.in_width, shape.out_width, differing, expected.size()));
    }
    CHECK(differing * 20000 <= expected.size());  // at most 50 per million
}

// The masked input gradient of a bf16 layer from the FP8 product kernel's tiles with bf16 operands
// (spc_bf16_linear_backward_input_masked, mma m16n8k16 over the summed dimension in order) against cuBLASLt's
// (linear_backward_input_drelu_bf16): the same bits. Measured on an RTX 5090 (2026-11-24) for these shapes: cuBLASLt
// adds the k steps of its tensor-core product in order too. The bits of the sum of two such products
// (spc_bf16_linear_backward_input_masked_sum, the shared network's heads) rest on this.
struct MaskedProductShape {
    int rows, in_width, out_width;
};
struct MaskedProductData {
    std::vector<uint16_t> weight_transposed;
    uint16_t *weight = nullptr, *weight_transposed_device = nullptr, *gradient = nullptr;
};
// A layer's bf16 weight [out][in] (and its transpose) and gradient [rows][out] on the device
MaskedProductData masked_product_data(gpu::Device &device, MaskedProductShape shape, uint32_t seed) {
    const size_t rows = (size_t) shape.rows, in_width = (size_t) shape.in_width, out_width = (size_t) shape.out_width;
    const std::vector<uint16_t> weight = random_bf16(out_width * in_width, 0.05f, seed);
    MaskedProductData data;
    data.weight_transposed.resize(weight.size());
    for (size_t out = 0; out < out_width; ++out) {
        for (size_t in = 0; in < in_width; ++in) data.weight_transposed[in * out_width + out] = weight[out * in_width + in];
    }
    const std::vector<uint16_t> gradient = random_bf16(rows * out_width, 0.01f, seed + 1);
    data.weight = gpu::device_alloc<uint16_t>(device, weight.size(), "masked.weight");
    data.weight_transposed_device = gpu::device_alloc<uint16_t>(device, weight.size(), "masked.weight_t");
    data.gradient = gpu::device_alloc<uint16_t>(device, gradient.size(), "masked.gradient");
    gpu::device_upload(device, data.weight, weight);
    gpu::device_upload(device, data.weight_transposed_device, data.weight_transposed);
    gpu::device_upload(device, data.gradient, gradient);
    return data;
}

// The ReLU mask of a random ReLU output [rows][in_width] (about half the bits set)
uint8_t *random_relu_mask(gpu::Device &device, int rows, int in_width, uint32_t seed) {
    std::vector<uint16_t> input = random_bf16((size_t) rows * (size_t) in_width, 1.0f, seed);
    for (uint16_t &value : input) {
        if (!(bf16_bits_to_f32(value) > 0.0f)) value = 0;
    }
    uint16_t *device_input = gpu::device_alloc<uint16_t>(device, input.size(), "masked.input");
    uint8_t *mask = gpu::device_alloc<uint8_t>(device, (size_t) spc_relu_mask_bytes(rows, in_width), "masked.mask");
    gpu::device_upload(device, device_input, input);
    SPC_CUDA(spc_relu_mask_bf16(device.stream, device_input, rows, in_width, mask));
    return mask;
}

void check_bf16_operand_product(gpu::Device &device, MaskedProductShape shape) {
    {
        const size_t count = (size_t) shape.rows * (size_t) shape.in_width;
        const MaskedProductData data = masked_product_data(device, shape, 122);
        uint8_t *mask = random_relu_mask(device, shape.rows, shape.in_width, 121);
        uint16_t *cublas_out = gpu::device_alloc<uint16_t>(device, count, "tn_bf16.cublas_out");
        uint16_t *tn_out = gpu::device_alloc<uint16_t>(device, count, "tn_bf16.tn_out");
        uint32_t *amax = gpu::device_alloc<uint32_t>(device, 1, "tn_bf16.amax");
        gpu::linear_backward_input_drelu_bf16(device, data.weight, shape.in_width, shape.out_width, data.gradient, mask,
                                              cublas_out, shape.rows);
        SPC_CUDA(cudaMemsetAsync(amax, 0, sizeof(uint32_t), device.stream));
        SPC_CUDA(spc_bf16_linear_backward_input_masked(device.stream, data.gradient, data.weight_transposed_device, mask,
                                                       shape.in_width, shape.out_width, shape.rows, tn_out, amax));
        const std::vector<uint16_t> expected = gpu::device_download(device, cublas_out, count);
        CHECK_ARRAY_EQ(gpu::device_download(device, tn_out, count), expected);
        uint32_t largest = 0;
        for (uint16_t value : expected) largest = std::max<uint32_t>(largest, value & 0x7FFFu);
        CHECK_EQ(gpu::device_download(device, amax, 1)[0], largest);
    }
}

TEST_CASE(the_bf16_operand_product_of_the_fp8_tiles_gives_cublaslts_bits) {
    DeviceFixture fixture;
    gpu::Device &device = fixture.device;
    // a bf16 head's first layer (1024 <- 256) at several batch sizes (the production size is in the case further
    // down), and the trunk's shapes
    const MaskedProductShape shapes[] = {{256, 1024, 256},   {4099, 1024, 256},   {16384, 1024, 256},
                                         {40000, 1024, 256}, {4099, 1024, 1024}, {16384, 1152, 1024}};
    for (MaskedProductShape shape : shapes) check_bf16_operand_product(device, shape);
    // rejected: no mask, a summed width that is not a multiple of 32, an output width that is not one of 64
    uint16_t *bits = gpu::device_alloc<uint16_t>(device, 1 << 16, "tn_bf16.bits");
    uint8_t *bytes = gpu::device_alloc<uint8_t>(device, 1 << 16, "tn_bf16.bytes");
    CHECK(spc_bf16_linear_backward_input_masked(device.stream, bits, bits, nullptr, 64, 64, 8, bits, nullptr) != 0);
    CHECK(spc_bf16_linear_backward_input_masked(device.stream, bits, bits, bytes, 64, 48, 8, bits, nullptr) != 0);
    CHECK(spc_bf16_linear_backward_input_masked(device.stream, bits, bits, bytes, 96, 64, 8, bits, nullptr) != 0);
}

// The shared network's two heads: the sum of their masked input gradients in one kernel
// (spc_bf16_linear_backward_input_masked_sum) against the steps it replaces: two cuBLASLt products, spc_add_bf16
// (bf16 output, its largest magnitude) or spc_add_bf16_to_codes (codes output, for each gradient format and for a
// right, a nearby and a far scale prediction): the same bits and the same shift.
TEST_CASE(the_masked_input_gradient_sum_of_two_bf16_layers_gives_the_separate_steps_bits) {
    DeviceFixture fixture;
    gpu::Device &device = fixture.device;
    struct SumShape {
        int rows, in_width, out_width_a, out_width_b;
    };
    // the production heads (1024 <- 256 twice) at several batch sizes, and two heads of different widths
    const SumShape shapes[] = {{256, 1024, 256, 256}, {4099, 1024, 256, 256}, {40000, 1024, 256, 256},
                               {4099, 1024, 256, 512}};
    for (SumShape shape : shapes) {
        const size_t count = (size_t) shape.rows * (size_t) shape.in_width;
        const MaskedProductData a = masked_product_data(device, {shape.rows, shape.in_width, shape.out_width_a}, 131);
        const MaskedProductData b = masked_product_data(device, {shape.rows, shape.in_width, shape.out_width_b}, 133);
        uint8_t *mask = random_relu_mask(device, shape.rows, shape.in_width, 135);
        uint16_t *product_a = gpu::device_alloc<uint16_t>(device, count, "sum.product_a");
        uint16_t *product_b = gpu::device_alloc<uint16_t>(device, count, "sum.product_b");
        uint16_t *expected_sum = gpu::device_alloc<uint16_t>(device, count, "sum.expected");
        uint16_t *scratch = gpu::device_alloc<uint16_t>(device, count, "sum.scratch");
        uint16_t *fused = gpu::device_alloc<uint16_t>(device, count, "sum.fused");
        uint8_t *expected_codes = gpu::device_alloc<uint8_t>(device, count, "sum.expected_codes");
        uint8_t *codes = gpu::device_alloc<uint8_t>(device, count, "sum.codes");
        int32_t *shift = gpu::device_alloc<int32_t>(device, 2, "sum.shift");
        uint32_t *amax = gpu::device_alloc<uint32_t>(device, 1, "sum.amax");
        gpu::linear_backward_input_drelu_bf16(device, a.weight, shape.in_width, shape.out_width_a, a.gradient, mask,
                                              product_a, shape.rows);
        gpu::linear_backward_input_drelu_bf16(device, b.weight, shape.in_width, shape.out_width_b, b.gradient, mask,
                                              product_b, shape.rows);
        SPC_CUDA(spc_add_bf16(device.stream, product_a, product_b, expected_sum, (int64_t) count));
        const std::vector<uint16_t> expected = gpu::device_download(device, expected_sum, count);
        uint32_t largest = 0;
        size_t nonzero = 0;
        for (uint16_t value : expected) {
            largest = std::max<uint32_t>(largest, value & 0x7FFFu);
            nonzero += (value & 0x7FFFu) != 0;
        }
        CHECK(nonzero * 4 > count && nonzero * 4 < count * 3);  // the mask cuts some and not all

        SPC_CUDA(cudaMemsetAsync(amax, 0, sizeof(uint32_t), device.stream));
        SPC_CUDA(spc_bf16_linear_backward_input_masked_sum(
            device.stream, a.gradient, a.weight_transposed_device, shape.out_width_a, b.gradient,
            b.weight_transposed_device, shape.out_width_b, mask, shape.in_width, shape.rows, scratch, fused, 0, nullptr,
            nullptr, amax));
        CHECK_ARRAY_EQ(gpu::device_download(device, fused, count), expected);
        CHECK_EQ(gpu::device_download(device, amax, 1)[0], largest);

        for (int32_t format : {SPC_FP8_E5M2, SPC_FP8_E4M3}) {
            // the steps it replaces, from a prediction of 0, give the right shift
            const std::vector<int32_t> zero_prediction = {0, 0};
            gpu::device_upload(device, shift, zero_prediction);
            SPC_CUDA(cudaMemsetAsync(amax, 0, sizeof(uint32_t), device.stream));
            SPC_CUDA(spc_add_bf16_to_codes(device.stream, product_a, product_b, (int64_t) count, format, expected_codes,
                                           shift, amax));
            const int32_t right = gpu::device_download(device, shift, 1)[0];
            const std::vector<uint8_t> expected_code_bytes = gpu::device_download(device, expected_codes, count);
            for (int32_t prediction : {right, right + 1, right - 1, right + 9}) {
                const std::vector<int32_t> predicted = {prediction, 0};
                gpu::device_upload(device, shift, predicted);
                SPC_CUDA(cudaMemsetAsync(amax, 0, sizeof(uint32_t), device.stream));
                SPC_CUDA(cudaMemsetAsync(codes, 0xAA, count, device.stream));
                SPC_CUDA(spc_bf16_linear_backward_input_masked_sum(
                    device.stream, a.gradient, a.weight_transposed_device, shape.out_width_a, b.gradient,
                    b.weight_transposed_device, shape.out_width_b, mask, shape.in_width, shape.rows, scratch, nullptr,
                    format, codes, shift, amax));
                CHECK_ARRAY_EQ(gpu::device_download(device, codes, count), expected_code_bytes);
                CHECK_EQ(gpu::device_download(device, shift, 1)[0], right);
                CHECK_EQ(gpu::device_download(device, amax, 1)[0], largest);
            }
        }
    }
    // rejected: no scratch, a summed width that is not a multiple of 32, codes without their shift, bf16 without out
    uint16_t *bits = gpu::device_alloc<uint16_t>(device, 1 << 16, "sum.bits");
    uint8_t *bytes = gpu::device_alloc<uint8_t>(device, 1 << 16, "sum.bytes");
    uint32_t *word = gpu::device_alloc<uint32_t>(device, 1, "sum.word");
    CHECK(spc_bf16_linear_backward_input_masked_sum(device.stream, bits, bits, 64, bits, bits, 64, bytes, 64, 8, nullptr,
                                                    bits, 0, nullptr, nullptr, nullptr) != 0);
    CHECK(spc_bf16_linear_backward_input_masked_sum(device.stream, bits, bits, 64, bits, bits, 48, bytes, 64, 8, bits,
                                                    bits, 0, nullptr, nullptr, nullptr) != 0);
    CHECK(spc_bf16_linear_backward_input_masked_sum(device.stream, bits, bits, 64, bits, bits, 64, bytes, 64, 8, bits,
                                                    nullptr, SPC_FP8_E5M2, bytes, nullptr, word) != 0);
    CHECK(spc_bf16_linear_backward_input_masked_sum(device.stream, bits, bits, 64, bits, bits, 64, bytes, 64, 8, bits,
                                                    nullptr, 0, nullptr, nullptr, nullptr) != 0);
}

TEST_CASE(the_drelu_epilogue_gives_the_bits_of_the_product_followed_by_the_mask) {
    DeviceFixture fixture;
    for (LayerShape shape : RELU_LAYER_SHAPES) check_drelu_epilogue(fixture.device, shape);
    for (LayerShape shape : HEAD_FIRST_LAYER_SHAPES) check_drelu_epilogue(fixture.device, shape);
    for (LayerShape shape : HEAD_SECOND_LAYER_SHAPES) check_drelu_epilogue(fixture.device, shape);
}

// grad_weight = grad_out^T @ in and grad_bias = column sums of grad_out, from one cuBLASLt call. While cuBLASLt
// makes one pass over the rows the weight gradient has the bits of cublasGemmEx. For many rows it splits them
// into parts and adds the parts in float32: then both are compared with a float64 product. A result may miss
// the exact sum by half a bf16 step (the rounding) plus what the float32 accumulation on the tensor cores loses.
// That loss grows with the number of rows and depends on the GPU (the algorithm follows its SM count). Measured
// share of exactly rounded values, cuBLASLt against cublasGemmEx (what the reference design and PyTorch use):
//                       RTX 5090          RTX PRO 6000
//   up to 4,099 rows    100 %, 100 %      100 %, 73 to 100 %
//   16,384 to 40,000    99 %, 49 to 57 %  100 %, 51 to 56 %
//   393,216 x 1152      97 %, 49 %        99 %, 58 %
//   393,216 x 1024      99 %, 39 %        99 %, 56 %
// (With the 32 MiB workspace of the other products cuBLASLt can use only 6 or 7 row groups at 393,216 rows, and
// the longer accumulations brought the PRO 6000 down to 86 % at 1024 x 1024; hence the workspace of 128 MiB.)
// The checks: an error of at most half a bf16 step plus 4e-6 of the sum of the terms' magnitudes (the largest
// measured accumulation loss is about 1e-6 of it), at least 80 % exactly rounded, and never less exact than
// cublasGemmEx. (linear.cpp refuses cuBLASLt algorithms that add the row groups in bf16.)
void check_weight_and_bias_gradient(gpu::Device &device, LayerShape shape) {
    const size_t rows = (size_t) shape.rows, in_width = (size_t) shape.in_width, out_width = (size_t) shape.out_width;
    const std::vector<uint16_t> input = random_bf16(rows * in_width, 1.0f, 91);
    const std::vector<uint16_t> gradient = random_bf16(rows * out_width, 0.01f, 92);
    uint16_t *device_input = gpu::device_alloc<uint16_t>(device, input.size(), "bgrad.input");
    uint16_t *device_gradient = gpu::device_alloc<uint16_t>(device, gradient.size(), "bgrad.gradient");
    uint16_t *plain = gpu::device_alloc<uint16_t>(device, out_width * in_width, "bgrad.plain");
    uint16_t *fused = gpu::device_alloc<uint16_t>(device, out_width * in_width, "bgrad.fused");
    uint16_t *bias_gradient = gpu::device_alloc<uint16_t>(device, out_width, "bgrad.bias");
    gpu::device_upload(device, device_input, input);
    gpu::device_upload(device, device_gradient, gradient);
    gpu::linear_backward_weight_bf16(device, device_input, shape.in_width, shape.out_width, device_gradient, plain,
                                     shape.rows);
    gpu::linear_backward_weight_bias_bf16(device, device_input, shape.in_width, shape.out_width, device_gradient,
                                          fused, bias_gradient, shape.rows);
    const std::vector<uint16_t> plain_host = gpu::device_download(device, plain, out_width * in_width);
    const std::vector<uint16_t> fused_host = gpu::device_download(device, fused, out_width * in_width);
    const std::vector<uint16_t> bias_host = gpu::device_download(device, bias_gradient, out_width);

    // the same call again gives the same bits
    gpu::linear_backward_weight_bias_bf16(device, device_input, shape.in_width, shape.out_width, device_gradient,
                                          fused, bias_gradient, shape.rows);
    CHECK_ARRAY_EQ(gpu::device_download(device, fused, out_width * in_width), fused_host);
    CHECK_ARRAY_EQ(gpu::device_download(device, bias_gradient, out_width), bias_host);

    size_t bias_exact = 0;
    double bias_worst = 0.0;
    for (size_t out = 0; out < out_width; ++out) {
        double sum = 0.0, magnitude = 0.0;
        for (size_t row = 0; row < rows; ++row) {
            const double term = bf16_bits_to_f32(gradient[row * out_width + out]);
            sum += term;
            magnitude += std::fabs(term);
        }
        bias_exact += bias_host[out] == f32_to_bf16_bits((float) sum);
        bias_worst = std::max(bias_worst, bf16_error_over_allowed(bias_host[out], sum, magnitude));
    }
    size_t sampled = 0, plain_exact = 0, fused_exact = 0;
    double fused_worst = 0.0;
    // a sample of a wide layer's weights; every output of a narrow one (a head's 12 or 1), and all of its weights
    // when that still gives fewer than a hundred samples
    const size_t out_stride = out_width > 58 ? 29 : 1;
    const size_t in_stride = ((out_width - 1) / out_stride + 1) * ((in_width - 1) / 31 + 1) >= 100 ? 31 : 1;
    for (size_t out = 0; out < out_width; out += out_stride) {
        for (size_t in = 0; in < in_width; in += in_stride) {
            double sum = 0.0, magnitude = 0.0;
            for (size_t row = 0; row < rows; ++row) {
                const double term = (double) bf16_bits_to_f32(gradient[row * out_width + out]) *
                                    (double) bf16_bits_to_f32(input[row * in_width + in]);
                sum += term;
                magnitude += std::fabs(term);
            }
            const uint16_t exact = f32_to_bf16_bits((float) sum);
            ++sampled;
            plain_exact += plain_host[out * in_width + in] == exact;
            fused_exact += fused_host[out * in_width + in] == exact;
            fused_worst = std::max(fused_worst, bf16_error_over_allowed(fused_host[out * in_width + in], sum, magnitude));
        }
    }
    size_t identical = 0;
    for (size_t i = 0; i < plain_host.size(); ++i) identical += plain_host[i] == fused_host[i];
    test::note(std::format("{} x {} -> {}: weight gradient {:.1f} % identical to cublasGemmEx; exactly rounded in "
                           "{} (cuBLASLt) and {} (cublasGemmEx) of {} samples; bias gradient exactly rounded in {} "
                           "of {}",
                           shape.rows, shape.in_width, shape.out_width,
                           100.0 * (double) identical / (double) plain_host.size(), fused_exact, plain_exact,
                           sampled, bias_exact, out_width));
    test::note(std::format("{} x {} -> {}: largest error over the allowed error: weight gradient {:.2f}, bias "
                           "gradient {:.2f}",
                           shape.rows, shape.in_width, shape.out_width, fused_worst, bias_worst));
    CHECK(fused_worst <= 1.0);
    CHECK(bias_worst <= 1.0);
    CHECK(fused_exact * 10 >= sampled * 8);
    // nine of ten bias sums exactly rounded; a layer with fewer than ten outputs may miss one (the bound above holds)
    CHECK(out_width - bias_exact <= std::max<size_t>(out_width / 10, 1));
    CHECK(fused_exact + std::max<size_t>(sampled / 50, 1) >= plain_exact);  // not less exact than what it replaces
}

TEST_CASE(the_weight_gradient_with_the_bias_gradient_matches_the_plain_product_and_a_float64_sum) {
    DeviceFixture fixture;
    for (LayerShape shape : RELU_LAYER_SHAPES) check_weight_and_bias_gradient(fixture.device, shape);
    for (LayerShape shape : HEAD_FIRST_LAYER_SHAPES) check_weight_and_bias_gradient(fixture.device, shape);
}

// The weight gradient of a bf16 head's output layer (spc_narrow_weight_gradient_bf16) against a float64 product of
// every weight: within the rounding of the exact sum, nearly always the exactly rounded value, added to what the
// output buffer held, and the same bits on every call. What it replaces is measured next to it: cublasGemmEx, the
// product PyTorch calls, adds partial sums in bf16 for these shapes (RTX 5090, 2026-11-21: off by up to 30 times
// the rounding allowance at 4,099 rows and 59 % of the values exactly rounded, where this kernel has 100 %).
void check_narrow_weight_gradient(gpu::Device &device, LayerShape shape) {
    const size_t rows = (size_t) shape.rows, in_width = (size_t) shape.in_width, out_width = (size_t) shape.out_width;
    const size_t weight_count = out_width * in_width;
    const std::vector<uint16_t> input = random_bf16(rows * in_width, 1.0f, 93);
    const std::vector<uint16_t> gradient = random_bf16(rows * out_width, 0.01f, 94);
    const std::vector<float> base = random_f32(weight_count, 1.0f, 95);
    uint16_t *device_input = gpu::device_alloc<uint16_t>(device, input.size(), "narrow.input");
    uint16_t *device_gradient = gpu::device_alloc<uint16_t>(device, gradient.size(), "narrow.gradient");
    uint16_t *plain = gpu::device_alloc<uint16_t>(device, weight_count, "narrow.plain");
    float *result = gpu::device_alloc<float>(device, weight_count, "narrow.result");
    float *scratch = gpu::device_alloc<float>(device, (size_t) spc_column_sum_partial_rows((int64_t) rows) * weight_count,
                                              "narrow.scratch");
    gpu::device_upload(device, device_input, input);
    gpu::device_upload(device, device_gradient, gradient);
    gpu::device_upload(device, result, base);
    SPC_CUDA(spc_narrow_weight_gradient_bf16(device.stream, device_input, device_gradient, shape.rows, shape.in_width,
                                             shape.out_width, scratch, result));
    const std::vector<float> first = gpu::device_download(device, result, weight_count);
    gpu::device_upload(device, result, base);
    SPC_CUDA(spc_narrow_weight_gradient_bf16(device.stream, device_input, device_gradient, shape.rows, shape.in_width,
                                             shape.out_width, scratch, result));
    CHECK_ARRAY_EQ(gpu::device_download(device, result, weight_count), first);
    gpu::linear_backward_weight_bf16(device, device_input, shape.in_width, shape.out_width, device_gradient, plain,
                                     shape.rows);
    const std::vector<uint16_t> plain_host = gpu::device_download(device, plain, weight_count);

    size_t exact = 0, plain_exact = 0, added_wrongly = 0;
    double worst = 0.0, plain_worst = 0.0;
    for (size_t out = 0; out < out_width; ++out) {
        for (size_t in = 0; in < in_width; ++in) {
            const size_t index = out * in_width + in;
            double sum = 0.0, magnitude = 0.0;
            for (size_t row = 0; row < rows; ++row) {
                const double term = (double) bf16_bits_to_f32(gradient[row * out_width + out]) *
                                    (double) bf16_bits_to_f32(input[row * in_width + in]);
                sum += term;
                magnitude += std::fabs(term);
            }
            // the kernel adds one bf16 value to the buffer: take it back out (exact when the two are close in size,
            // otherwise found by trying the neighbours of the difference)
            const uint16_t exact_bits = f32_to_bf16_bits((float) sum);
            const float expected_total = base[index] + bf16_bits_to_f32(exact_bits);
            const uint16_t added_bits = f32_to_bf16_bits(first[index] - base[index]);
            added_wrongly += base[index] + bf16_bits_to_f32(added_bits) != first[index];
            exact += first[index] == expected_total;
            worst = std::max(worst, bf16_error_over_allowed(added_bits, sum, magnitude));
            plain_exact += plain_host[index] == exact_bits;
            plain_worst = std::max(plain_worst, bf16_error_over_allowed(plain_host[index], sum, magnitude));
        }
    }
    test::note(std::format("{} x {} -> {}: narrow weight gradient exactly rounded in {} of {} values, largest error "
                           "{:.2f} of the rounding allowance; cublasGemmEx: {} values, {:.2f}",
                           shape.rows, shape.in_width, shape.out_width, exact, weight_count, worst, plain_exact,
                           plain_worst));
    CHECK_EQ(added_wrongly, (size_t) 0);
    CHECK(worst <= 1.0);
    CHECK(exact * 100 >= weight_count * 95);
}

TEST_CASE(the_narrow_weight_gradient_is_the_exactly_rounded_float64_product) {
    DeviceFixture fixture;
    for (LayerShape shape : HEAD_SECOND_LAYER_SHAPES) check_narrow_weight_gradient(fixture.device, shape);
    // rejected: no rows, no columns, more outputs than the kernel's sums
    gpu::Device &device = fixture.device;
    uint16_t *values = gpu::device_alloc<uint16_t>(device, 4096, "narrow.values");
    float *floats = gpu::device_alloc<float>(device, 4096, "narrow.floats");
    CHECK(spc_narrow_weight_gradient_bf16(device.stream, values, values, 0, 8, 2, floats, floats) != 0);
    CHECK(spc_narrow_weight_gradient_bf16(device.stream, values, values, 4, 0, 2, floats, floats) != 0);
    CHECK(spc_narrow_weight_gradient_bf16(device.stream, values, values, 4, 8, 17, floats, floats) != 0);
}

// The one-pass backward of a bf16 head's output layer (spc_head_output_backward_bf16) against what it replaces:
// the weight and bias gradients bit for bit those of spc_narrow_weight_gradient_bf16 and spc_column_sum_bf16 on
// the gradient cast by spc_f32_to_bf16 (both added to what the buffers held), the input gradient bit for bit a host
// loop of std::fma over the outputs in order with the ReLU's mask (sampled rows at the production size), the same
// bits from the vector path and the one-value path (a misaligned input), and against cuBLASLt's masked product
// (the path before, through spc_relu_mask_bf16): rare values one bf16 step apart, each within the rounding of the
// exact sum. Returns the number of input-gradient values that differ from cuBLASLt's.
size_t check_head_output_backward(gpu::Device &device, LayerShape shape) {
    const size_t rows = (size_t) shape.rows, in_width = (size_t) shape.in_width, out_width = (size_t) shape.out_width;
    const size_t weight_count = out_width * in_width;
    // the layer's input is a ReLU output: about half of it +0; some -0 and negative values check the mask's rule
    std::vector<uint16_t> input = random_bf16(rows * in_width, 1.0f, 111);
    for (size_t index = 0; index < input.size(); ++index) {
        if (bf16_bits_to_f32(input[index]) > 0.0f) continue;
        input[index] = index % 97 == 0 ? 0x8000u : index % 89 == 0 ? input[index] : 0u;
    }
    const std::vector<uint16_t> weight = random_bf16(weight_count, 0.05f, 112);
    const std::vector<float> gradient = random_f32(rows * out_width, 0.01f, 113);
    const std::vector<float> weight_base = random_f32(weight_count, 1.0f, 114);
    const std::vector<float> bias_base = random_f32(out_width, 1.0f, 115);
    const size_t scratch_floats = (size_t) spc_column_sum_partial_rows((int64_t) rows) * out_width * (in_width + 1);
    // the input once at a 16-byte aligned address and once two bytes behind one (the one-value path)
    uint16_t *device_input = gpu::device_alloc<uint16_t>(device, input.size(), "head_output.input");
    uint16_t *misaligned_input = alloc_with_offset<uint16_t>(device, input.size(), 1, "head_output.misaligned_input");
    uint16_t *device_weight = gpu::device_alloc<uint16_t>(device, weight.size(), "head_output.weight");
    float *device_gradient = gpu::device_alloc<float>(device, gradient.size(), "head_output.gradient");
    uint16_t *gradient_bf16 = gpu::device_alloc<uint16_t>(device, gradient.size(), "head_output.gradient_bf16");
    float *grad_weight = gpu::device_alloc<float>(device, weight_count, "head_output.grad_weight");
    float *grad_bias = gpu::device_alloc<float>(device, out_width, "head_output.grad_bias");
    uint16_t *grad_in = gpu::device_alloc<uint16_t>(device, rows * in_width, "head_output.grad_in");
    float *scratch = gpu::device_alloc<float>(device, scratch_floats, "head_output.scratch");
    uint8_t *mask = gpu::device_alloc<uint8_t>(device, (size_t) spc_relu_mask_bytes((int64_t) rows, (int64_t) in_width),
                                               "head_output.mask");
    uint16_t *cublas_grad_in = gpu::device_alloc<uint16_t>(device, rows * in_width, "head_output.cublas_grad_in");
    gpu::device_upload(device, device_input, input);
    gpu::device_upload(device, misaligned_input, input);
    gpu::device_upload(device, device_weight, weight);
    gpu::device_upload(device, device_gradient, gradient);

    auto run = [&](const uint16_t *layer_input) {
        gpu::device_upload(device, grad_weight, weight_base);
        gpu::device_upload(device, grad_bias, bias_base);
        SPC_CUDA(spc_head_output_backward_bf16(device.stream, layer_input, device_weight, device_gradient, shape.rows,
                                               shape.in_width, shape.out_width, scratch, grad_weight, grad_bias,
                                               grad_in));
        return std::tuple{gpu::device_download(device, grad_weight, weight_count),
                          gpu::device_download(device, grad_bias, out_width),
                          gpu::device_download(device, grad_in, rows * in_width)};
    };
    const auto [fused_weight, fused_bias, fused_grad_in] = run(device_input);
    {
        // the same bits again, and from the one-value path
        const auto [weight_again, bias_again, grad_in_again] = run(device_input);
        CHECK_ARRAY_EQ(weight_again, fused_weight);
        CHECK_ARRAY_EQ(bias_again, fused_bias);
        CHECK_ARRAY_EQ(grad_in_again, fused_grad_in);
        const auto [weight_scalar, bias_scalar, grad_in_scalar] = run(misaligned_input);
        CHECK_ARRAY_EQ(weight_scalar, fused_weight);
        CHECK_ARRAY_EQ(bias_scalar, fused_bias);
        CHECK_ARRAY_EQ(grad_in_scalar, fused_grad_in);
    }

    // the kernels it replaces
    SPC_CUDA(spc_f32_to_bf16(device.stream, device_gradient, gradient_bf16, (int64_t) gradient.size()));
    gpu::device_upload(device, grad_weight, weight_base);
    gpu::device_upload(device, grad_bias, bias_base);
    SPC_CUDA(spc_narrow_weight_gradient_bf16(device.stream, device_input, gradient_bf16, shape.rows, shape.in_width,
                                             shape.out_width, scratch, grad_weight));
    SPC_CUDA(spc_column_sum_bf16(device.stream, gradient_bf16, shape.rows, shape.out_width, scratch, grad_bias, 1));
    CHECK_ARRAY_EQ(fused_weight, gpu::device_download(device, grad_weight, weight_count));
    CHECK_ARRAY_EQ(fused_bias, gpu::device_download(device, grad_bias, out_width));
    SPC_CUDA(spc_relu_mask_bf16(device.stream, device_input, shape.rows, shape.in_width, mask));
    gpu::linear_backward_input_drelu_bf16(device, device_weight, shape.in_width, shape.out_width, gradient_bf16, mask,
                                          cublas_grad_in, shape.rows);
    const std::vector<uint16_t> cublas_host = gpu::device_download(device, cublas_grad_in, rows * in_width);

    // the input gradient on the host: every row up to 40,000 rows, about 50,000 rows spread over larger batches
    const size_t row_stride = std::max<size_t>(rows / 50000, 1);
    size_t checked = 0, kept = 0, wrong = 0;
    auto check_row = [&](size_t row) {
        for (size_t column = 0; column < in_width; ++column) {
            const float value = bf16_bits_to_f32(input[row * in_width + column]);
            float sum = 0.0f;
            for (size_t out = 0; out < out_width; ++out) {
                const float g = bf16_bits_to_f32(f32_to_bf16_bits(gradient[row * out_width + out]));
                sum = std::fma(g, bf16_bits_to_f32(weight[out * in_width + column]), sum);
            }
            const uint16_t expected = value <= 0.0f ? 0 : f32_to_bf16_bits(sum);
            ++checked;
            kept += !(value <= 0.0f);
            wrong += fused_grad_in[row * in_width + column] != expected;
        }
    };
    for (size_t row = 0; row < rows; row += row_stride) check_row(row);
    if ((rows - 1) % row_stride != 0) check_row(rows - 1);
    CHECK_EQ(wrong, (size_t) 0);
    CHECK(kept * 4 > checked && kept * 4 < checked * 3);

    // against cuBLASLt's masked product: a value that differs is a kept one, and both are within the rounding of
    // the exact (float64) sum
    size_t differing = 0;
    for (size_t index = 0; index < cublas_host.size(); ++index) {
        if (fused_grad_in[index] == cublas_host[index]) continue;
        ++differing;
        const size_t row = index / in_width, column = index % in_width;
        CHECK(!(bf16_bits_to_f32(input[index]) <= 0.0f));
        double sum = 0.0, magnitude = 0.0;
        for (size_t out = 0; out < out_width; ++out) {
            const double term = (double) bf16_bits_to_f32(f32_to_bf16_bits(gradient[row * out_width + out])) *
                                (double) bf16_bits_to_f32(weight[out * in_width + column]);
            sum += term;
            magnitude += std::fabs(term);
        }
        CHECK(bf16_error_over_allowed(fused_grad_in[index], sum, magnitude) <= 1.0);
        CHECK(bf16_error_over_allowed(cublas_host[index], sum, magnitude) <= 1.0);
    }
    CHECK(differing * 20000 <= cublas_host.size());  // at most 50 per million
    return differing;
}

TEST_CASE(the_head_output_backward_pass_gives_the_separate_kernels_bits) {
    DeviceFixture fixture;
    // a bf16 head's output layers and the small network's, then shapes for the kernel's edges: an odd width (the
    // one-value path and a lone last column), two blocks per chunk with a partly idle second one, 16 outputs, one
    // row, an exact chunk
    std::vector<LayerShape> shapes(std::begin(HEAD_SECOND_LAYER_SHAPES), std::end(HEAD_SECOND_LAYER_SHAPES));
    shapes.insert(shapes.end(), {{130, 63, 5}, {96, 300, 12}, {200, 256, 16}, {1, 256, 12}, {64, 256, 1}, {65, 2, 3}});
    size_t differing = 0, values = 0;
    for (LayerShape shape : shapes) {
        differing += check_head_output_backward(fixture.device, shape);
        values += (size_t) shape.rows * (size_t) shape.in_width;
    }
    test::note(std::format("{} of {} input-gradient values differ from cuBLASLt's masked product (one bf16 step, both "
                           "within the rounding of the exact sum)",
                           differing, values));
    gpu::Device &device = fixture.device;
    uint16_t *bits = gpu::device_alloc<uint16_t>(device, 4096, "head_output.bits");
    float *floats = gpu::device_alloc<float>(device, 4096, "head_output.floats");
    // rejected: no rows, no columns, no outputs, more outputs than the kernel's sums
    CHECK(spc_head_output_backward_bf16(device.stream, bits, bits, floats, 0, 8, 2, floats, floats, floats, bits) != 0);
    CHECK(spc_head_output_backward_bf16(device.stream, bits, bits, floats, 4, 0, 2, floats, floats, floats, bits) != 0);
    CHECK(spc_head_output_backward_bf16(device.stream, bits, bits, floats, 4, 8, 0, floats, floats, floats, bits) != 0);
    CHECK(spc_head_output_backward_bf16(device.stream, bits, bits, floats, 4, 8, 17, floats, floats, floats, bits) != 0);
}

// ---- The shared network's two heads side by side (src/policy/policy.cpp, shared_heads_side_by_side)
//
// Both heads' first layers are one product over the outputs of both (1024 -> 256 + 256), their weight and bias
// gradients one product, and the kernels around them read and write the heads' columns of rows that hold both heads'
// values. What must hold:
//   - the kernels with a row stride (the output layer's backward pass, the sum of the two masked input gradients) and
//     the output layer's product on strided rows give the bits they give on rows without gaps;
//   - the product over both heads' outputs is as exact as a head's own product (the float64 checks above, which the
//     test cases below run for the wider shapes; the forward product from the plan that keeps partial sums in
//     float32, because cuBLASLt's first choice for 1024 -> 512 does not at 12,288 to 49,152 rows on an RTX PRO 6000,
//     gpu/linear.hpp), and the two differ by no more than two such results may: cuBLASLt
//     picks its algorithm by shape, so a sum's terms may be added in another order, which moves a result by the
//     float32 accumulation's loss and then possibly across a rounding boundary. So the bound is one bf16 step of the
//     larger value plus twice the accumulation allowance of bf16_error_over_allowed (a sum that cancels to a value
//     far below its terms can differ by many of its own bf16 steps and still be the same sum to float32 accuracy:
//     the RTX 5090 gave up to 436 steps on 0.2 % of the weight gradient's values, all inside this bound). The notes
//     record how many values differ on this GPU.
const LayerShape HEADS_SIDE_BY_SIDE_SHAPES[] = {{1, 1024, 512},     {7, 1024, 512},     {96, 1024, 512},
                                                {4099, 1024, 512},  {12288, 1024, 512}, {16384, 1024, 512},
                                                {24576, 1024, 512}, {32768, 1024, 512}, {40000, 1024, 512},
                                                {49152, 1024, 512}};

// bf16 steps between two values: 0 for equal values (the two zeros are equal), 1 for neighbours
uint32_t bf16_steps_apart(uint16_t a, uint16_t b) {
    const int32_t a_signed = (a & 0x8000u) ? -(int32_t) (a & 0x7FFFu) : (int32_t) (a & 0x7FFFu);
    const int32_t b_signed = (b & 0x8000u) ? -(int32_t) (b & 0x7FFFu) : (int32_t) (b & 0x7FFFu);
    return (uint32_t) std::abs(a_signed - b_signed);
}

// Columns [first_column, first_column + width) of a row-major [rows][row_width] host array, rows without gaps
template <class Element>
std::vector<Element> columns_of(const std::vector<Element> &values, size_t rows, size_t row_width, size_t first_column,
                                size_t width) {
    std::vector<Element> columns(rows * width);
    for (size_t row = 0; row < rows; ++row) {
        std::copy_n(values.begin() + (ptrdiff_t) (row * row_width + first_column), width,
                    columns.begin() + (ptrdiff_t) (row * width));
    }
    return columns;
}

// |a - b| over what two results of one sum may differ by: one bf16 step of the larger plus 8e-6 of an upper bound of
// the sum of the terms' magnitudes (each result within half a step and 4e-6 of the magnitudes, as above).
double bf16_difference_over_allowed(uint16_t a, uint16_t b, double magnitude_bound) {
    const double first = bf16_bits_to_f32(a), second = bf16_bits_to_f32(b);
    const double largest = std::max({std::fabs(first), std::fabs(second), 1e-30});
    const double step = std::ldexp(1.0, std::ilogb(largest) - 7);
    return std::fabs(first - second) / (step + 8e-6 * magnitude_bound);
}

// Euclidean norms of the rows (by_rows) or of the columns of a row-major bf16 [rows][columns] array
std::vector<double> bf16_norms(const std::vector<uint16_t> &values, size_t rows, size_t columns, bool by_rows) {
    std::vector<double> squares(by_rows ? rows : columns, 0.0);
    for (size_t row = 0; row < rows; ++row) {
        for (size_t column = 0; column < columns; ++column) {
            const double value = bf16_bits_to_f32(values[row * columns + column]);
            squares[by_rows ? row : column] += value * value;
        }
    }
    for (double &square : squares) square = std::sqrt(square);
    return squares;
}

// The first layers' forward product (with bias and ReLU) and their weight and bias gradients over both heads'
// outputs against the two heads' own products of the same operands: every difference inside
// bf16_difference_over_allowed, with the product of the two operand vectors' norms as the bound of a sum's
// magnitudes (Cauchy-Schwarz). Returns {values, differing forward values, differing weight-gradient values}.
std::tuple<size_t, size_t, size_t> check_side_by_side_first_layers(gpu::Device &device, int rows, int in_width,
                                                                   int width_a, int width_b) {
    const size_t row_count = (size_t) rows, in = (size_t) in_width, both = (size_t) width_a + (size_t) width_b;
    const std::vector<uint16_t> input = random_bf16(row_count * in, 1.0f, 141);
    const std::vector<uint16_t> weight = random_bf16(both * in, 0.05f, 142);
    const std::vector<uint16_t> bias = random_bf16(both, 0.2f, 143);
    const std::vector<uint16_t> gradient = random_bf16(row_count * both, 0.01f, 144);
    uint16_t *device_input = gpu::device_alloc<uint16_t>(device, input.size(), "side.input");
    uint16_t *device_weight = gpu::device_alloc<uint16_t>(device, weight.size(), "side.weight");
    uint16_t *device_bias = gpu::device_alloc<uint16_t>(device, bias.size(), "side.bias");
    uint16_t *device_gradient = gpu::device_alloc<uint16_t>(device, gradient.size(), "side.gradient");
    uint16_t *head_gradient = gpu::device_alloc<uint16_t>(device, gradient.size(), "side.head_gradient");
    uint16_t *out_both = gpu::device_alloc<uint16_t>(device, row_count * both, "side.out_both");
    uint16_t *out_head = gpu::device_alloc<uint16_t>(device, row_count * both, "side.out_head");
    uint16_t *grad_weight_both = gpu::device_alloc<uint16_t>(device, both * in, "side.grad_weight_both");
    uint16_t *grad_weight_head = gpu::device_alloc<uint16_t>(device, both * in, "side.grad_weight_head");
    uint16_t *grad_bias_both = gpu::device_alloc<uint16_t>(device, both, "side.grad_bias_both");
    uint16_t *grad_bias_head = gpu::device_alloc<uint16_t>(device, both, "side.grad_bias_head");
    gpu::device_upload(device, device_input, input);
    gpu::device_upload(device, device_weight, weight);
    gpu::device_upload(device, device_bias, bias);
    gpu::device_upload(device, device_gradient, gradient);

    gpu::linear_forward_relu_bf16_f32_sums(device, device_weight, device_bias, in_width, (int) both, device_input,
                                           out_both, rows);
    gpu::linear_backward_weight_bias_bf16(device, device_input, in_width, (int) both, device_gradient, grad_weight_both,
                                          grad_bias_both, rows);
    const std::vector<uint16_t> out_both_host = gpu::device_download(device, out_both, row_count * both);
    const std::vector<uint16_t> grad_weight_both_host = gpu::device_download(device, grad_weight_both, both * in);
    const std::vector<uint16_t> grad_bias_both_host = gpu::device_download(device, grad_bias_both, both);

    const std::vector<double> input_row_norms = bf16_norms(input, row_count, in, true);
    const std::vector<double> input_column_norms = bf16_norms(input, row_count, in, false);
    const std::vector<double> weight_row_norms = bf16_norms(weight, both, in, true);
    const std::vector<double> gradient_column_norms = bf16_norms(gradient, row_count, both, false);
    size_t forward_differing = 0, weight_differing = 0, first_choice_differing = 0;
    uint32_t forward_steps = 0, weight_steps = 0, bias_steps = 0;
    double forward_worst = 0.0, weight_worst = 0.0, bias_worst = 0.0;
    for (int head = 0; head < 2; ++head) {
        const size_t first = head == 0 ? 0 : (size_t) width_a, width = head == 0 ? (size_t) width_a : (size_t) width_b;
        // The head's own products: its weight rows and bias, and its gradient columns without gaps. The forward
        // product from the plan with float32 partial sums too: cuBLASLt's first choice for a head's own 1024 -> 256
        // is not exactly rounded at 24,576 to 49,152 rows on an RTX PRO 6000 either (job 7776, 2026-11-24: 13 to
        // 18 % of the values off; exact at the rollout's 16,384 and the update's 393,216 rows), so it cannot be the
        // yardstick. How many of its values differ from the exact plan's is noted, not checked.
        gpu::linear_forward_relu_bf16(device, device_weight + first * in, device_bias + first, in_width, (int) width,
                                      device_input, out_head, rows);
        const std::vector<uint16_t> first_choice_host = gpu::device_download(device, out_head, row_count * width);
        gpu::linear_forward_relu_bf16_f32_sums(device, device_weight + first * in, device_bias + first, in_width,
                                               (int) width, device_input, out_head, rows);
        gpu::device_upload(device, head_gradient, columns_of(gradient, row_count, both, first, width));
        gpu::linear_backward_weight_bias_bf16(device, device_input, in_width, (int) width, head_gradient,
                                              grad_weight_head, grad_bias_head, rows);
        const std::vector<uint16_t> out_head_host = gpu::device_download(device, out_head, row_count * width);
        const std::vector<uint16_t> grad_weight_head_host = gpu::device_download(device, grad_weight_head, width * in);
        const std::vector<uint16_t> grad_bias_head_host = gpu::device_download(device, grad_bias_head, width);
        for (size_t index = 0; index < row_count * width; ++index) {
            first_choice_differing += bf16_steps_apart(first_choice_host[index], out_head_host[index]) != 0;
        }
        for (size_t row = 0; row < row_count; ++row) {
            for (size_t column = 0; column < width; ++column) {
                const uint16_t joint = out_both_host[row * both + first + column], own = out_head_host[row * width + column];
                if (bf16_steps_apart(joint, own) == 0) continue;
                ++forward_differing;
                forward_steps = std::max(forward_steps, bf16_steps_apart(joint, own));
                const double magnitude = std::fabs(bf16_bits_to_f32(bias[first + column])) +
                                         input_row_norms[row] * weight_row_norms[first + column];
                forward_worst = std::max(forward_worst, bf16_difference_over_allowed(joint, own, magnitude));
            }
        }
        for (size_t out = 0; out < width; ++out) {
            for (size_t column = 0; column < in; ++column) {
                const uint16_t joint = grad_weight_both_host[(first + out) * in + column];
                const uint16_t own = grad_weight_head_host[out * in + column];
                if (bf16_steps_apart(joint, own) == 0) continue;
                ++weight_differing;
                weight_steps = std::max(weight_steps, bf16_steps_apart(joint, own));
                const double magnitude = gradient_column_norms[first + out] * input_column_norms[column];
                weight_worst = std::max(weight_worst, bf16_difference_over_allowed(joint, own, magnitude));
            }
        }
        for (size_t column = 0; column < width; ++column) {
            const uint16_t joint = grad_bias_both_host[first + column], own = grad_bias_head_host[column];
            bias_steps = std::max(bias_steps, bf16_steps_apart(joint, own));
            // a bias gradient's terms: the gradient's column (the norm of ones is sqrt(rows))
            const double magnitude = gradient_column_norms[first + column] * std::sqrt((double) row_count);
            bias_worst = std::max(bias_worst, bf16_difference_over_allowed(joint, own, magnitude));
        }
    }
    test::note(std::format("{} x {} -> {} + {}: the product over both heads differs from the heads' own in {} of {} "
                           "forward values and {} of {} weight-gradient values (at most {} / {} bf16 steps, {:.2f} / "
                           "{:.2f} of the allowed difference; bias gradient {} steps, {:.2f}); cuBLASLt's first "
                           "choice for a head's own forward product differs from the exact plan's in {} values",
                           rows, in_width, width_a, width_b, forward_differing, row_count * both, weight_differing,
                           both * in, forward_steps, weight_steps, forward_worst, weight_worst, bias_steps, bias_worst,
                           first_choice_differing));
    CHECK(forward_worst <= 1.0);
    CHECK(weight_worst <= 1.0);
    CHECK(bias_worst <= 1.0);
    return {row_count * both, forward_differing, weight_differing};
}

TEST_CASE(the_products_over_two_heads_are_as_exact_as_a_heads_own_and_differ_from_them_by_rounding_only) {
    DeviceFixture fixture;
    for (LayerShape shape : HEADS_SIDE_BY_SIDE_SHAPES) {
        check_forward_against_float64(fixture.device, shape, true, true, true);
        check_weight_and_bias_gradient(fixture.device, shape);
        check_side_by_side_first_layers(fixture.device, shape.rows, shape.in_width, shape.out_width / 2,
                                        shape.out_width / 2);
    }
    check_side_by_side_first_layers(fixture.device, 4099, 1024, 256, 64);  // heads of different widths
}

// The kernels and the output layer's product on the heads' columns of [rows][both widths] buffers against the same
// calls on rows without gaps: the same bits.
struct StridedHeads {
    int rows, hidden, width_a, width_b;
};
void check_heads_kernels_on_strided_rows(gpu::Device &device, StridedHeads heads) {
    {
        const size_t rows = (size_t) heads.rows, both = (size_t) heads.width_a + (size_t) heads.width_b;
        // both heads' hidden values (ReLU outputs: half of them +0) side by side, and the same at an address two
        // bytes behind a 16-byte boundary (the output layer's one-value path)
        std::vector<uint16_t> hidden = random_bf16(rows * both, 1.0f, 151);
        for (uint16_t &value : hidden) {
            if (!(bf16_bits_to_f32(value) > 0.0f)) value = 0;
        }
        uint16_t *device_hidden = gpu::device_alloc<uint16_t>(device, hidden.size(), "strided.hidden");
        uint16_t *misaligned_hidden = alloc_with_offset<uint16_t>(device, hidden.size(), 1, "strided.misaligned_hidden");
        uint16_t *head_hidden = gpu::device_alloc<uint16_t>(device, hidden.size(), "strided.head_hidden");
        uint16_t *grad_hidden = gpu::device_alloc<uint16_t>(device, rows * both, "strided.grad_hidden");
        uint16_t *head_grad_hidden = gpu::device_alloc<uint16_t>(device, rows * both, "strided.head_grad_hidden");
        gpu::device_upload(device, device_hidden, hidden);
        gpu::device_upload(device, misaligned_hidden, hidden);
        SPC_CUDA(cudaMemsetAsync(grad_hidden, 0x5A, rows * both * sizeof(uint16_t), device.stream));
        std::vector<uint16_t> expected_grad_hidden(rows * both);
        for (int head = 0; head < 2; ++head) {
            const size_t first = head == 0 ? 0 : (size_t) heads.width_a;
            const int width = head == 0 ? heads.width_a : heads.width_b, out_width = head == 0 ? 12 : 1;
            const size_t weight_count = (size_t) out_width * (size_t) width;
            const std::vector<uint16_t> weight = random_bf16(weight_count, 0.05f, 152 + (uint32_t) head);
            const std::vector<uint16_t> bias = random_bf16((size_t) out_width, 0.2f, 154 + (uint32_t) head);
            const std::vector<float> gradient = random_f32(rows * (size_t) out_width, 0.01f, 156 + (uint32_t) head);
            const size_t scratch_floats =
                (size_t) spc_column_sum_partial_rows((int64_t) rows) * (size_t) out_width * ((size_t) width + 1);
            uint16_t *device_weight = gpu::device_alloc<uint16_t>(device, weight_count, "strided.weight");
            uint16_t *device_bias = gpu::device_alloc<uint16_t>(device, (size_t) out_width, "strided.bias");
            float *device_gradient = gpu::device_alloc<float>(device, gradient.size(), "strided.gradient");
            float *scratch = gpu::device_alloc<float>(device, scratch_floats, "strided.scratch");
            float *grad_weight = gpu::device_alloc<float>(device, weight_count, "strided.grad_weight");
            float *grad_bias = gpu::device_alloc<float>(device, (size_t) out_width, "strided.grad_bias");
            uint16_t *out = gpu::device_alloc<uint16_t>(device, rows * (size_t) out_width, "strided.out");
            gpu::device_upload(device, device_weight, weight);
            gpu::device_upload(device, device_bias, bias);
            gpu::device_upload(device, device_gradient, gradient);
            gpu::device_upload(device, head_hidden, columns_of(hidden, rows, both, first, (size_t) width));

            // the output layer's forward product
            gpu::linear_forward_bf16(device, device_weight, device_bias, width, out_width, head_hidden, out, heads.rows);
            const std::vector<uint16_t> expected_out = gpu::device_download(device, out, rows * (size_t) out_width);
            gpu::linear_forward_bf16_strided(device, device_weight, device_bias, width, out_width, device_hidden + first,
                                             (int) both, out, heads.rows);
            CHECK_ARRAY_EQ(gpu::device_download(device, out, rows * (size_t) out_width), expected_out);

            // the output layer's backward pass
            SPC_CUDA(cudaMemsetAsync(grad_weight, 0, weight_count * sizeof(float), device.stream));
            SPC_CUDA(cudaMemsetAsync(grad_bias, 0, (size_t) out_width * sizeof(float), device.stream));
            SPC_CUDA(spc_head_output_backward_bf16(device.stream, head_hidden, device_weight, device_gradient, heads.rows,
                                                   width, out_width, scratch, grad_weight, grad_bias, head_grad_hidden));
            const std::vector<float> expected_grad_weight = gpu::device_download(device, grad_weight, weight_count);
            const std::vector<float> expected_grad_bias = gpu::device_download(device, grad_bias, (size_t) out_width);
            const std::vector<uint16_t> expected_grad_in = gpu::device_download(device, head_grad_hidden, rows * (size_t) width);
            for (size_t row = 0; row < rows; ++row) {
                std::copy_n(expected_grad_in.begin() + (ptrdiff_t) (row * (size_t) width), (size_t) width,
                            expected_grad_hidden.begin() + (ptrdiff_t) (row * both + first));
            }
            for (const uint16_t *layer_input : {device_hidden, misaligned_hidden}) {
                SPC_CUDA(cudaMemsetAsync(grad_weight, 0, weight_count * sizeof(float), device.stream));
                SPC_CUDA(cudaMemsetAsync(grad_bias, 0, (size_t) out_width * sizeof(float), device.stream));
                SPC_CUDA(spc_head_output_backward_bf16_strided(device.stream, layer_input + first, (int64_t) both,
                                                               device_weight, device_gradient, heads.rows, width,
                                                               out_width, scratch, grad_weight, grad_bias,
                                                               grad_hidden + first, (int64_t) both));
                CHECK_ARRAY_EQ(gpu::device_download(device, grad_weight, weight_count), expected_grad_weight);
                CHECK_ARRAY_EQ(gpu::device_download(device, grad_bias, (size_t) out_width), expected_grad_bias);
            }
        }
        // each head's kernel wrote its columns of the hidden gradients and nothing else
        CHECK_ARRAY_EQ(gpu::device_download(device, grad_hidden, rows * both), expected_grad_hidden);

        // the sum of the two heads' masked input gradients: the hidden gradients side by side against two buffers
        const size_t count = rows * (size_t) heads.hidden;
        const MaskedProductData a = masked_product_data(device, {heads.rows, heads.hidden, heads.width_a}, 161);
        const MaskedProductData b = masked_product_data(device, {heads.rows, heads.hidden, heads.width_b}, 163);
        uint8_t *mask = random_relu_mask(device, heads.rows, heads.hidden, 165);
        const std::vector<uint16_t> gradient_a = gpu::device_download(device, a.gradient, rows * (size_t) heads.width_a);
        const std::vector<uint16_t> gradient_b = gpu::device_download(device, b.gradient, rows * (size_t) heads.width_b);
        std::vector<uint16_t> side_by_side(rows * both);
        for (size_t row = 0; row < rows; ++row) {
            std::copy_n(gradient_a.begin() + (ptrdiff_t) (row * (size_t) heads.width_a), (size_t) heads.width_a,
                        side_by_side.begin() + (ptrdiff_t) (row * both));
            std::copy_n(gradient_b.begin() + (ptrdiff_t) (row * (size_t) heads.width_b), (size_t) heads.width_b,
                        side_by_side.begin() + (ptrdiff_t) (row * both + (size_t) heads.width_a));
        }
        gpu::device_upload(device, grad_hidden, side_by_side);
        uint16_t *scratch = gpu::device_alloc<uint16_t>(device, count, "strided.sum_scratch");
        uint16_t *sum = gpu::device_alloc<uint16_t>(device, count, "strided.sum");
        uint8_t *codes = gpu::device_alloc<uint8_t>(device, count, "strided.codes");
        int32_t *shift = gpu::device_alloc<int32_t>(device, 2, "strided.shift");
        uint32_t *amax = gpu::device_alloc<uint32_t>(device, 1, "strided.amax");
        const std::vector<int32_t> zero_prediction = {0, 0};
        auto run = [&](bool strided, bool as_codes) {
            gpu::device_upload(device, shift, zero_prediction);
            SPC_CUDA(cudaMemsetAsync(amax, 0, sizeof(uint32_t), device.stream));
            const uint16_t *first_gradient = strided ? grad_hidden : a.gradient;
            const uint16_t *second_gradient = strided ? grad_hidden + heads.width_a : b.gradient;
            SPC_CUDA(spc_bf16_linear_backward_input_masked_sum_strided(
                device.stream, first_gradient, a.weight_transposed_device, heads.width_a, second_gradient,
                b.weight_transposed_device, heads.width_b, strided ? (int32_t) both : 0, mask, heads.hidden, heads.rows,
                scratch, as_codes ? nullptr : sum, as_codes ? SPC_FP8_E5M2 : 0, as_codes ? codes : nullptr,
                as_codes ? shift : nullptr, amax));
            return std::tuple{as_codes ? std::vector<uint16_t>{} : gpu::device_download(device, sum, count),
                              as_codes ? gpu::device_download(device, codes, count) : std::vector<uint8_t>{},
                              gpu::device_download(device, shift, 1)[0], gpu::device_download(device, amax, 1)[0]};
        };
        for (bool as_codes : {false, true}) {
            const auto expected = run(false, as_codes);
            const auto strided = run(true, as_codes);
            CHECK_ARRAY_EQ(std::get<0>(strided), std::get<0>(expected));
            CHECK_ARRAY_EQ(std::get<1>(strided), std::get<1>(expected));
            CHECK_EQ(std::get<2>(strided), std::get<2>(expected));
            CHECK_EQ(std::get<3>(strided), std::get<3>(expected));
        }
    }
}

TEST_CASE(the_heads_kernels_on_strided_rows_give_the_bits_of_rows_without_gaps) {
    DeviceFixture fixture;
    gpu::Device &device = fixture.device;
    for (StridedHeads heads : {StridedHeads{4099, 1024, 256, 256}, StridedHeads{130, 1024, 256, 64},
                               StridedHeads{16384, 1024, 256, 256}, StridedHeads{1, 1024, 256, 256}}) {
        check_heads_kernels_on_strided_rows(device, heads);
    }
    // rejected: strides below a width, and a stride of the sum that is not a multiple of 8 values
    uint16_t *bits = gpu::device_alloc<uint16_t>(device, 1 << 16, "strided.bits");
    float *floats = gpu::device_alloc<float>(device, 4096, "strided.floats");
    uint8_t *bytes = gpu::device_alloc<uint8_t>(device, 1 << 16, "strided.bytes");
    CHECK(spc_head_output_backward_bf16_strided(device.stream, bits, 7, bits, floats, 4, 8, 2, floats, floats, floats,
                                                bits, 8) != 0);
    CHECK(spc_head_output_backward_bf16_strided(device.stream, bits, 8, bits, floats, 4, 8, 2, floats, floats, floats,
                                                bits, 7) != 0);
    CHECK(spc_bf16_linear_backward_input_masked_sum_strided(device.stream, bits, bits, 64, bits, bits, 64, 100, bytes,
                                                            64, 8, bits, bits, 0, nullptr, nullptr, nullptr) != 0);
    CHECK(spc_bf16_linear_backward_input_masked_sum_strided(device.stream, bits, bits, 64, bits, bits, 64, 56, bytes,
                                                            64, 8, bits, bits, 0, nullptr, nullptr, nullptr) != 0);
}

TEST_CASE(the_relu_trunk_products_hold_at_the_production_batch_size) {
    // 393,216 rows, the update's chunk of a production run, for both trunk layer shapes: cuBLASLt chooses its
    // algorithm by shape (here it splits the rows of the weight gradient into 7 or 13 parts), so the small shapes
    // above do not speak for this one. Each check runs on a device of its own, to hold only its own buffers
    // (about 4 GiB); without that much free memory the case is skipped.
    size_t free_bytes = 0, total_bytes = 0;
    {
        DeviceFixture fixture;
        SPC_CUDA(cudaMemGetInfo(&free_bytes, &total_bytes));
    }
    if (free_bytes < (size_t{6} << 30)) {
        test::note(std::format("skipped: {:.1f} GiB of GPU memory are free, the case needs 6 GiB",
                               (double) free_bytes / (double) (size_t{1} << 30)));
        return;
    }
    // the trunk's two layer shapes, then the bf16 head's two layers (the second one for the actor and the critic);
    // the head's second layer has no ReLU behind it
    const LayerShape production_shapes[] = {{393216, 1152, 1024}, {393216, 1024, 1024}, {393216, 1024, 256},
                                            {393216, 256, 12},    {393216, 256, 1}};
    {
        // the shared network's two heads side by side: the product over both heads' first layers, forward and
        // weight gradient, against float64 and against the heads' own products
        const LayerShape both_heads{393216, 1024, 512};
        {
            DeviceFixture fixture;
            check_forward_against_float64(fixture.device, both_heads, true, true, true);
        }
        {
            DeviceFixture fixture;
            check_weight_and_bias_gradient(fixture.device, both_heads);
        }
        {
            DeviceFixture fixture;
            check_side_by_side_first_layers(fixture.device, both_heads.rows, both_heads.in_width, 256, 256);
        }
        DeviceFixture fixture;
        check_heads_kernels_on_strided_rows(fixture.device, {both_heads.rows, both_heads.in_width, 256, 256});
    }
    for (LayerShape shape : production_shapes) {
        if (shape.out_width >= 64) {
            DeviceFixture fixture;
            check_relu_epilogue(fixture.device, shape);
        }
        if (shape.in_width != 1152 && shape.out_width != 1024) {  // the two layers of a bf16 head
            DeviceFixture fixture;
            check_forward_against_float64(fixture.device, shape, shape.out_width >= 64, true);
        }
        {
            DeviceFixture fixture;
            check_drelu_epilogue(fixture.device, shape);
        }
        {
            DeviceFixture fixture;
            if (shape.out_width >= 64) {
                check_weight_and_bias_gradient(fixture.device, shape);
            } else {
                check_narrow_weight_gradient(fixture.device, shape);  // a head's output layer
            }
        }
        if (shape.out_width < 64) {  // a head's output layer: its one-pass backward
            DeviceFixture fixture;
            const size_t differing = check_head_output_backward(fixture.device, shape);
            test::note(std::format("{} x {} <- {}: {} input-gradient values differ from cuBLASLt's masked product",
                                   shape.rows, shape.in_width, shape.out_width, differing));
        }
    }
    // a bf16 head's first layer: its masked input gradient from the bf16-operand tiles (what the shared network's
    // two-head kernel computes for each head) against cuBLASLt's
    DeviceFixture fixture;
    check_bf16_operand_product(fixture.device, {393216, 1024, 256});
}

// ---- side stream

TEST_CASE(work_on_the_side_stream_is_ordered_by_fork_and_join) {
    DeviceFixture fixture;
    gpu::Device &device = fixture.device;
    const size_t count = 1024 * 1024;
    std::vector<uint16_t> input = random_bf16(count, 2.0f, 41);
    uint16_t *in = gpu::device_alloc<uint16_t>(device, count, "fork.in");
    uint16_t *main_out = gpu::device_alloc<uint16_t>(device, count, "fork.main_out");
    uint16_t *side_out = gpu::device_alloc<uint16_t>(device, count, "fork.side_out");
    uint16_t *joined_out = gpu::device_alloc<uint16_t>(device, count, "fork.joined_out");
    for (int repeat = 0; repeat < 20; ++repeat) {
        // the upload is queued on the main stream; the side stream must see it
        SPC_CUDA(cudaMemcpyAsync(in, input.data(), count * sizeof(uint16_t), cudaMemcpyHostToDevice, device.stream));
        cudaStream_t side = gpu::device_fork(device);
        CHECK(side != device.stream);
        SPC_CUDA(spc_gelu_bf16(side, in, side_out, (int64_t) count));
        SPC_CUDA(spc_gelu_bf16(device.stream, in, main_out, (int64_t) count));
        gpu::device_join(device);
        // queued on the main stream behind the join: it must see the side stream's result
        SPC_CUDA(spc_gelu_bf16(device.stream, side_out, joined_out, (int64_t) count));
        std::vector<uint16_t> main_result = gpu::device_download(device, main_out, count);
        CHECK_ARRAY_EQ(gpu::device_download(device, side_out, count), main_result);
        SPC_CUDA(spc_gelu_bf16(device.stream, main_out, main_out, (int64_t) count));
        CHECK_ARRAY_EQ(gpu::device_download(device, joined_out, count), gpu::device_download(device, main_out, count));
        SPC_CUDA(spc_zero_f32(device.stream, (float *) side_out, (int64_t) (count / 2)));
        for (uint16_t &value : input) value = (uint16_t) (value + 1);  // new data for the next round
    }
    // with a stage profile the fork stays on the main stream
    gpu::StageProfile profile;
    device.stage_profile = &profile;
    CHECK(gpu::device_fork(device) == device.stream);
    gpu::device_join(device);
    device.stage_profile = nullptr;
}

TEST_CASE(a_blocking_device_sleeps_while_it_waits_for_the_gpu) {
    // CPU time of this thread across a wait for about 0.3 s of GPU work: all of it when CUDA spins, almost none
    // when the context is set to blocking waits.
    auto thread_cpu_seconds = [] {
        timespec time{};
        clock_gettime(CLOCK_THREAD_CPUTIME_ID, &time);
        return (double) time.tv_sec + 1e-9 * (double) time.tv_nsec;
    };
    for (bool blocking : {true, false}) {
        gpu::Device device;
        gpu::device_open(device, 0, {.blocking_sync = blocking});
        const size_t count = size_t{1} << 26;
        uint16_t *values = gpu::device_alloc<uint16_t>(device, count, "blocking.values");
        SPC_CUDA(spc_gelu_bf16(device.stream, values, values, (int64_t) count));  // warm-up
        gpu::device_synchronize(device);
        const auto wall_start = std::chrono::steady_clock::now();
        const double cpu_start = thread_cpu_seconds();
        for (int repeat = 0; repeat < 600; ++repeat) SPC_CUDA(spc_gelu_bf16(device.stream, values, values, (int64_t) count));
        const double cpu_launched = thread_cpu_seconds();
        gpu::device_synchronize(device);
        const double cpu_waiting = thread_cpu_seconds() - cpu_launched;
        const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - wall_start).count();
        test::note(std::format("{} wait: {:.3f} s wall, {:.3f} s CPU to launch, {:.3f} s CPU while waiting",
                               blocking ? "blocking" : "default", wall, cpu_launched - cpu_start, cpu_waiting));
        REQUIRE(wall > 0.05);
        if (blocking) CHECK(cpu_waiting < 0.2 * wall);
        gpu::device_close(device);
    }
}

}  // namespace
