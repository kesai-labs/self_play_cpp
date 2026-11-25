// Native FP8 kernels (gpu_api.h, "Native FP8": src/gpu/kernels/fp8.cu spc_fp8_cast_bf16, src/gpu/kernels/fp8_gemm.cu)
// against the host reference and against the emulation they stand in for.
//
// What is exact and what is not:
//   - the cast: code_value(code) * 2^shift must be, bit for bit, what spc_fp8_round_bf16 leaves in the bf16 tensor
//     (same conversion instruction, same scale rule), for every element;
//   - the weight gradient: the kernel adds float32 in its own order (rows in stages, the parts in order), so against
//     the exact sum (double on the host) a result may differ by the float32 additions' error before its one rounding
//     to bf16; against the emulated product (cuBLASLt bf16 on the emulation's tensors, the trainer's call) the two
//     differ only in that order: nearly all results are bit-identical, the rest one bf16 step apart.
#include "base/float_formats.hpp"
#include "gpu/device.hpp"
#include "gpu/linear.hpp"
#include "gpu/reference/fp8_reference.hpp"
#include "tests/harness/test_harness.hpp"

#include <cmath>
#include <cstring>
#include <print>
#include <random>

namespace {

using namespace spc;

struct DeviceFixture {
    gpu::Device device;
    DeviceFixture() { gpu::device_open(device, 0); }
    ~DeviceFixture() { gpu::device_close(device); }
};

const char *format_name(int format) { return format == SPC_FP8_E4M3 ? "e4m3" : "e5m2"; }

// bf16 values (1 + m / 128) * 2^e with a random sign, e uniform in [center - spread, center + spread], and one value
// in sixteen a zero of either sign (as tests/gpu/test_fp8.cpp)
std::vector<uint16_t> random_bf16(size_t count, int exponent_center, int exponent_spread, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<uint16_t> bits(count);
    for (uint16_t &value : bits) {
        const uint32_t draw = rng();
        const int exponent = exponent_center - exponent_spread + (int) ((draw >> 8) % (uint32_t) (2 * exponent_spread + 1));
        const uint32_t sign = draw & 0x8000u;
        value = (uint16_t) ((draw >> 24) % 16 == 0 ? sign : sign | (uint32_t) (exponent + 127) << 7 | (draw & 0x7Fu));
    }
    return bits;
}

// A tensor on the device in both forms: the emulation's (rounded bf16) and the native one (codes and shift).
struct Fp8Tensor {
    uint16_t *emulated = nullptr;  // bf16, rounded in place by spc_fp8_round_bf16
    uint8_t *codes = nullptr;
    int32_t *shift = nullptr;
};

Fp8Tensor make_fp8_tensor(gpu::Device &device, const std::vector<uint16_t> &bits, int format, const char *name) {
    Fp8Tensor tensor;
    uint16_t *original = gpu::device_alloc<uint16_t>(device, bits.size(), name);
    tensor.emulated = gpu::device_alloc<uint16_t>(device, bits.size(), name);
    tensor.codes = gpu::device_alloc<uint8_t>(device, bits.size(), name);
    tensor.shift = gpu::device_alloc<int32_t>(device, 1, name);
    uint32_t *amax = gpu::device_alloc<uint32_t>(device, 1, name);
    gpu::device_upload(device, original, bits);
    gpu::device_upload(device, tensor.emulated, bits);
    SPC_CUDA(spc_fp8_round_bf16(device.stream, tensor.emulated, (int64_t) bits.size(), format, amax));
    SPC_CUDA(spc_fp8_cast_bf16(device.stream, original, (int64_t) bits.size(), format, tensor.codes, tensor.shift, amax));
    return tensor;
}

template <class Element>
std::vector<Element> download(gpu::Device &device, const Element *pointer, size_t count) {
    return gpu::device_download(device, pointer, count);
}

int32_t download_shift(gpu::Device &device, const int32_t *shift) { return download(device, shift, 1)[0]; }

// The float value of a bf16 result and of the exact sum, compared: true when |result - exact| is at most half a
// bf16 step of the exact value plus `slack`.
bool within_rounding(uint16_t result_bits, double exact, double slack) {
    const double result = (double) bf16_bits_to_f32(result_bits);
    int exponent = 0;
    std::frexp(exact == 0.0 ? 1e-38 : exact, &exponent);
    const double half_step = std::ldexp(1.0, exponent - 1 - 7) * 0.5;  // bf16: 8 significant bits
    return std::fabs(result - exact) <= half_step + slack;
}

}  // namespace

TEST_CASE(a_cast_gives_the_emulations_values_as_codes_and_a_shift) {
    DeviceFixture fixture;
    gpu::Device &device = fixture.device;
    for (int format : {SPC_FP8_E4M3, SPC_FP8_E5M2}) {
        for (size_t count : {size_t{1}, size_t{7}, size_t{8}, size_t{33}, size_t{4099}, size_t{65541}}) {
            const std::vector<uint16_t> bits = random_bf16(count, -3, 9, (uint32_t) (count * 7 + format));
            Fp8Tensor tensor = make_fp8_tensor(device, bits, format, "cast");
            const std::vector<uint16_t> emulated = download(device, tensor.emulated, count);
            const std::vector<uint8_t> codes = download(device, tensor.codes, count);
            const int32_t shift = download_shift(device, tensor.shift);
            float amax = 0.0f;
            for (uint16_t value : bits) amax = std::max(amax, std::fabs(bf16_bits_to_f32(value)));
            if (amax > 0.0f) CHECK_EQ(shift, reference::fp8_shift_of_amax(amax, format));
            size_t wrong = 0;
            for (size_t index = 0; index < count; ++index) {
                const float value = std::ldexp(reference::fp8_code_value(codes[index], format), shift);
                if (f32_to_bf16_bits(value) != emulated[index]) ++wrong;
            }
            if (wrong != 0) test::note(std::format("{} {} values: {} differ from the emulation", format_name(format), count, wrong));
            CHECK_EQ(wrong, size_t{0});
        }
    }
}

TEST_CASE(a_cast_of_zeros_or_of_a_tensor_that_is_not_finite) {
    DeviceFixture fixture;
    gpu::Device &device = fixture.device;
    for (int format : {SPC_FP8_E4M3, SPC_FP8_E5M2}) {
        // zeros keep their sign, the shift is 0
        const std::vector<uint16_t> zeros = {0x0000, 0x8000, 0x0000, 0x8000, 0x0000, 0x0000, 0x0000, 0x8000, 0x8000};
        Fp8Tensor zero = make_fp8_tensor(device, zeros, format, "zeros");
        const std::vector<uint8_t> zero_codes = download(device, zero.codes, zeros.size());
        CHECK_EQ(download_shift(device, zero.shift), 0);
        for (size_t index = 0; index < zeros.size(); ++index) CHECK_EQ((int) zero_codes[index], zeros[index] ? 0x80 : 0x00);
        // an infinity or a NaN anywhere: NaN codes throughout
        for (uint16_t bad : {uint16_t{0x7F80}, uint16_t{0xFF80}, uint16_t{0x7FC0}}) {
            std::vector<uint16_t> bits = random_bf16(1000, 0, 4, bad);
            bits[517] = bad;
            Fp8Tensor tensor = make_fp8_tensor(device, bits, format, "not_finite");
            const std::vector<uint8_t> codes = download(device, tensor.codes, bits.size());
            CHECK_EQ(download_shift(device, tensor.shift), 0);
            size_t not_nan = 0;
            for (uint8_t code : codes) not_nan += code != 0x7F;
            CHECK_EQ(not_nan, size_t{0});
        }
    }
    uint32_t *amax = gpu::device_alloc<uint32_t>(device, 1, "amax");
    CHECK_EQ(spc_fp8_cast_bf16(device.stream, nullptr, 8, 2, nullptr, nullptr, amax), (int) cudaErrorInvalidValue);
}

TEST_CASE(a_cast_with_a_known_amax_and_the_transposed_codes) {
    DeviceFixture fixture;
    gpu::Device &device = fixture.device;
    for (int format : {SPC_FP8_E4M3, SPC_FP8_E5M2}) {
        const std::vector<uint16_t> bits = random_bf16(5003, -2, 7, (uint32_t) format + 5);
        Fp8Tensor tensor = make_fp8_tensor(device, bits, format, "known_amax");
        // the largest magnitude as bf16 bits, as the products' epilogues report it
        uint32_t amax = 0;
        for (uint16_t value : bits) amax = std::max<uint32_t>(amax, value & 0x7FFFu);
        uint32_t *amax_device = gpu::device_alloc<uint32_t>(device, 1, "amax");
        gpu::device_upload(device, amax_device, std::vector<uint32_t>{amax});
        uint16_t *values = gpu::device_alloc<uint16_t>(device, bits.size(), "values");
        gpu::device_upload(device, values, bits);
        uint8_t *codes = gpu::device_alloc<uint8_t>(device, bits.size(), "codes");
        int32_t *shift = gpu::device_alloc<int32_t>(device, 1, "shift");
        SPC_CUDA(spc_fp8_cast_bf16_with_amax(device.stream, values, (int64_t) bits.size(), format, amax_device, codes, shift));
        CHECK(download(device, codes, bits.size()) == download(device, tensor.codes, bits.size()));
        CHECK_EQ(download_shift(device, shift), download_shift(device, tensor.shift));
    }
    // a 37 x 70 matrix of codes and its transpose
    std::vector<uint8_t> matrix(37 * 70);
    for (size_t index = 0; index < matrix.size(); ++index) matrix[index] = (uint8_t) (index * 7 + 3);
    uint8_t *codes = gpu::device_alloc<uint8_t>(device, matrix.size(), "matrix");
    uint8_t *transposed = gpu::device_alloc<uint8_t>(device, matrix.size(), "transposed");
    gpu::device_upload(device, codes, matrix);
    SPC_CUDA(spc_fp8_transpose_codes(device.stream, codes, 37, 70, transposed));
    const std::vector<uint8_t> result = download(device, transposed, matrix.size());
    size_t wrong = 0;
    for (int row = 0; row < 37; ++row)
        for (int column = 0; column < 70; ++column) wrong += result[(size_t) column * 37 + row] != matrix[(size_t) row * 70 + column];
    CHECK_EQ(wrong, size_t{0});
}

// An encoder's W2 codes, from the forward kernel's chunk-major layout ([D/32][D][32]: inputs in chunks) to the
// backward kernel's (outputs in chunks): every code lands where the definition in gpu_api.h puts it.
TEST_CASE(the_encoder_weight_codes_for_the_backward_kernel) {
    DeviceFixture fixture;
    gpu::Device &device = fixture.device;
    for (int width : {32, 64, 128, 256}) {
        std::vector<uint8_t> chunked((size_t) width * width);
        for (size_t index = 0; index < chunked.size(); ++index) chunked[index] = (uint8_t) (index * 13 + index / 251);
        uint8_t *source = gpu::device_alloc<uint8_t>(device, chunked.size(), "chunked");
        uint8_t *target = gpu::device_alloc<uint8_t>(device, chunked.size(), "transposed_chunked");
        gpu::device_upload(device, source, chunked);
        SPC_CUDA(spc_fp8_transpose_chunked_codes(device.stream, source, width, target));
        const std::vector<uint8_t> result = download(device, target, chunked.size());
        size_t wrong = 0;
        for (int output = 0; output < width; ++output) {
            for (int input = 0; input < width; ++input) {
                const uint8_t code = chunked[((size_t) (input / 32) * width + output) * 32 + input % 32];  // W2[output][input]
                wrong += result[((size_t) (output / 32) * width + input) * 32 + output % 32] != code;
            }
        }
        CHECK_EQ(wrong, size_t{0});
    }
    uint8_t *dummy = gpu::device_alloc<uint8_t>(device, 64 * 64, "dummy");
    CHECK_EQ(spc_fp8_transpose_chunked_codes(device.stream, dummy, 48, dummy), (int) cudaErrorInvalidValue);
}

// Rounding a column range of a matrix at a given tensor's scale: the values in the range are those of
// spc_fp8_round_bf16_with_amax on them, every other value keeps its bits; an amax that is zero or not finite
// rounds nothing.
TEST_CASE(rounding_a_column_range_at_a_tensors_scale) {
    DeviceFixture fixture;
    gpu::Device &device = fixture.device;
    const int rows = 301, stride = 1152, first = 1024, columns = 128;
    for (int format : {SPC_FP8_E4M3, SPC_FP8_E5M2}) {
        const std::vector<uint16_t> matrix = random_bf16((size_t) rows * stride, -4, 8, (uint32_t) format + 41);
        // the scale of the whole matrix, as the trunk's input gradient reports it
        uint32_t amax = 0;
        for (uint16_t value : matrix) amax = std::max<uint32_t>(amax, value & 0x7FFFu);
        // what the in-place rounding of just the range's values gives: a contiguous copy rounded with that amax
        std::vector<uint16_t> range((size_t) rows * columns);
        for (int row = 0; row < rows; ++row) {
            std::memcpy(&range[(size_t) row * columns], &matrix[(size_t) row * stride + first], columns * sizeof(uint16_t));
        }
        uint32_t *amax_device = gpu::device_alloc<uint32_t>(device, 1, "amax");
        uint16_t *range_device = gpu::device_alloc<uint16_t>(device, range.size(), "range");
        uint16_t *matrix_device = gpu::device_alloc<uint16_t>(device, matrix.size(), "matrix");
        for (uint32_t amax_value : {amax, 0u, 0x7F80u}) {
            gpu::device_upload(device, amax_device, std::vector<uint32_t>{amax_value});
            gpu::device_upload(device, range_device, range);
            gpu::device_upload(device, matrix_device, matrix);
            SPC_CUDA(spc_fp8_round_bf16_with_amax(device.stream, range_device, (int64_t) range.size(), format, amax_device));
            SPC_CUDA(spc_fp8_round_bf16_columns_with_amax(device.stream, matrix_device + first, rows, columns, stride, format,
                                                          amax_device));
            const std::vector<uint16_t> expected_range = download(device, range_device, range.size());
            const std::vector<uint16_t> result = download(device, matrix_device, matrix.size());
            size_t wrong = 0, rounded = 0;
            for (int row = 0; row < rows; ++row) {
                for (int column = 0; column < stride; ++column) {
                    const size_t index = (size_t) row * stride + column;
                    const bool inside = column >= first && column < first + columns;
                    const uint16_t expected = inside ? expected_range[(size_t) row * columns + column - first] : matrix[index];
                    wrong += result[index] != expected;
                    rounded += result[index] != matrix[index];
                }
            }
            CHECK_EQ(wrong, size_t{0});
            if (amax_value == amax) CHECK(rounded * 4 >= (size_t) rows * columns);  // the range's values do change
            if (amax_value != amax) CHECK_EQ(rounded, size_t{0});
        }
    }
    uint16_t *dummy = gpu::device_alloc<uint16_t>(device, 64, "dummy");
    uint32_t *amax_device = gpu::device_alloc<uint32_t>(device, 1, "amax");
    CHECK_EQ(spc_fp8_round_bf16_columns_with_amax(device.stream, dummy, 2, 12, 32, SPC_FP8_E4M3, amax_device),
             (int) cudaErrorInvalidValue);  // columns not a multiple of 8
}

// The forward product with its ReLU and the masked input gradient from FP8 operands (spc_fp8_linear_*), against the
// exact sums and against the emulation's calls (cuBLASLt bf16 on the emulation's tensors, RELU_BIAS and DRELU):
// results within the rounding of the exact value plus the float32 sums' error, nearly all bit-identical to the
// emulated product, the mask written from the stored values, the amax the largest stored magnitude.
TEST_CASE(the_fp8_forward_and_input_gradient_products_are_the_emulated_ones_up_to_order) {
    DeviceFixture fixture;
    gpu::Device &device = fixture.device;
    struct Shape {
        int rows, in_width, out_width, grad_format;
    };
    // widths: multiples of 64 (the trunk's 1152 and 1024, the tests' small networks 384 and 64); 64 and 192 leave the
    // last block of 128 outputs half empty, and their ReLU mask rows padded to 128 bits
    for (Shape shape : {Shape{1, 128, 128, SPC_FP8_E5M2}, Shape{100, 384, 256, SPC_FP8_E4M3},
                        Shape{300, 1152, 128, SPC_FP8_E5M2}, Shape{2048, 256, 384, SPC_FP8_E5M2},
                        Shape{77, 384, 64, SPC_FP8_E5M2}, Shape{150, 64, 64, SPC_FP8_E4M3}, Shape{260, 192, 192, SPC_FP8_E5M2}}) {
        const int rows = shape.rows, in_width = shape.in_width, out_width = shape.out_width;
        Fp8Tensor in = make_fp8_tensor(device, random_bf16((size_t) rows * in_width, -1, 5, (uint32_t) rows + 1), SPC_FP8_E4M3, "in");
        Fp8Tensor weight = make_fp8_tensor(device, random_bf16((size_t) out_width * in_width, -5, 3, (uint32_t) rows + 2),
                                           SPC_FP8_E4M3, "weight");
        Fp8Tensor grad = make_fp8_tensor(device, random_bf16((size_t) rows * out_width, -12, 6, (uint32_t) rows + 3),
                                         shape.grad_format, "grad");
        const std::vector<uint16_t> bias_bits = random_bf16(out_width, -4, 2, (uint32_t) rows + 4);
        uint16_t *bias = gpu::device_alloc<uint16_t>(device, out_width, "bias");
        gpu::device_upload(device, bias, bias_bits);
        uint8_t *weight_transposed = gpu::device_alloc<uint8_t>(device, (size_t) out_width * in_width, "weight_t");
        SPC_CUDA(spc_fp8_transpose_codes(device.stream, weight.codes, out_width, in_width, weight_transposed));
        // a random ReLU mask of the layer's input
        const int64_t mask_bytes = spc_relu_mask_bytes(rows, in_width);
        std::vector<uint8_t> input_mask((size_t) mask_bytes);
        std::mt19937 rng((uint32_t) rows + 5);
        for (uint8_t &byte : input_mask) byte = (uint8_t) rng();
        uint8_t *input_mask_device = gpu::device_alloc<uint8_t>(device, input_mask.size(), "input_mask");
        gpu::device_upload(device, input_mask_device, input_mask);

        // native
        uint16_t *out = gpu::device_alloc<uint16_t>(device, (size_t) rows * out_width, "out");
        uint8_t *out_mask = gpu::device_alloc<uint8_t>(device, (size_t) spc_relu_mask_bytes(rows, out_width), "out_mask");
        uint16_t *grad_in = gpu::device_alloc<uint16_t>(device, (size_t) rows * in_width, "grad_in");
        uint32_t *amax = gpu::device_alloc<uint32_t>(device, 2, "amax");
        SPC_CUDA(spc_fp8_linear_forward_relu(device.stream, in.codes, in.shift, weight.codes, weight.shift, bias, in_width,
                                             out_width, rows, out, out_mask, amax));
        SPC_CUDA(spc_fp8_linear_backward_input_masked(device.stream, grad.codes, grad.shift, shape.grad_format,
                                                      weight_transposed, weight.shift, input_mask_device, in_width,
                                                      out_width, rows, grad_in, amax + 1));
        // emulated
        uint16_t *out_emulated = gpu::device_alloc<uint16_t>(device, (size_t) rows * out_width, "out_emulated");
        uint16_t *grad_in_emulated = gpu::device_alloc<uint16_t>(device, (size_t) rows * in_width, "grad_in_emulated");
        gpu::linear_forward_relu_bf16(device, weight.emulated, bias, in_width, out_width, in.emulated, out_emulated, rows);
        gpu::linear_backward_input_drelu_bf16(device, weight.emulated, in_width, out_width, grad.emulated,
                                              input_mask_device, grad_in_emulated, rows);

        const std::vector<uint16_t> native_out = download(device, out, (size_t) rows * out_width);
        const std::vector<uint16_t> emulated_out = download(device, out_emulated, (size_t) rows * out_width);
        const std::vector<uint16_t> native_grad = download(device, grad_in, (size_t) rows * in_width);
        const std::vector<uint16_t> emulated_grad = download(device, grad_in_emulated, (size_t) rows * in_width);
        const std::vector<uint8_t> native_mask = download(device, out_mask, (size_t) spc_relu_mask_bytes(rows, out_width));
        const std::vector<uint32_t> amaxes = download(device, amax, 2);
        // exact sums from the values the emulated tensors hold
        const std::vector<uint16_t> in_values = download(device, in.emulated, (size_t) rows * in_width);
        const std::vector<uint16_t> weight_values = download(device, weight.emulated, (size_t) out_width * in_width);
        const std::vector<uint16_t> grad_values = download(device, grad.emulated, (size_t) rows * out_width);
        size_t out_outside = 0, out_equal = 0, grad_outside = 0, grad_equal = 0, mask_wrong = 0;
        uint32_t out_largest = 0, grad_largest = 0;
        for (int r = 0; r < rows; ++r) {
            for (int o = 0; o < out_width; ++o) {
                double sum = (double) bf16_bits_to_f32(bias_bits[o]), magnitude = std::fabs(sum);
                for (int i = 0; i < in_width; ++i) {
                    const double term = (double) bf16_bits_to_f32(in_values[(size_t) r * in_width + i]) *
                                        (double) bf16_bits_to_f32(weight_values[(size_t) o * in_width + i]);
                    sum += term;
                    magnitude += std::fabs(term);
                }
                const size_t index = (size_t) r * out_width + o;
                if (!within_rounding(native_out[index], std::max(sum, 0.0), magnitude * std::ldexp((double) in_width + 16.0, -24))) ++out_outside;
                out_equal += native_out[index] == emulated_out[index];
                const bool positive = bf16_bits_to_f32(native_out[index]) > 0.0f;
                const bool bit = (native_mask[(size_t) r * (spc_relu_mask_row_bits(out_width) / 8) + o / 8] >> (o % 8)) & 1u;
                mask_wrong += positive != bit;
                out_largest = std::max<uint32_t>(out_largest, native_out[index] & 0x7FFFu);
            }
            for (int i = 0; i < in_width; ++i) {
                double sum = 0.0, magnitude = 0.0;
                for (int o = 0; o < out_width; ++o) {
                    const double term = (double) bf16_bits_to_f32(grad_values[(size_t) r * out_width + o]) *
                                        (double) bf16_bits_to_f32(weight_values[(size_t) o * in_width + i]);
                    sum += term;
                    magnitude += std::fabs(term);
                }
                const bool kept = (input_mask[(size_t) r * (spc_relu_mask_row_bits(in_width) / 8) + i / 8] >> (i % 8)) & 1u;
                const size_t index = (size_t) r * in_width + i;
                if (!within_rounding(native_grad[index], kept ? sum : 0.0, magnitude * std::ldexp((double) out_width + 16.0, -24))) ++grad_outside;
                grad_equal += native_grad[index] == emulated_grad[index];
                grad_largest = std::max<uint32_t>(grad_largest, native_grad[index] & 0x7FFFu);
            }
        }
        const size_t out_count = (size_t) rows * out_width, grad_count = (size_t) rows * in_width;
        test::note(std::format("{} rows, {} -> {}: forward equal to the emulated product {:.2f} %, input gradient {:.2f} %",
                               rows, in_width, out_width, 100.0 * (double) out_equal / (double) out_count,
                               100.0 * (double) grad_equal / (double) grad_count));
        CHECK_EQ(out_outside, size_t{0});
        CHECK_EQ(grad_outside, size_t{0});
        CHECK_EQ(mask_wrong, size_t{0});
        CHECK((double) out_equal >= 0.9 * (double) out_count);
        CHECK((double) grad_equal >= 0.9 * (double) grad_count);
        CHECK_EQ(amaxes[0], out_largest);
        CHECK_EQ(amaxes[1], grad_largest);
    }
    // shapes the kernels do not take
    uint8_t *codes = gpu::device_alloc<uint8_t>(device, 1 << 16, "codes");
    int32_t *shift = gpu::device_alloc<int32_t>(device, 1, "shift");
    uint16_t *out = gpu::device_alloc<uint16_t>(device, 1 << 16, "out");
    CHECK_EQ(spc_fp8_linear_forward_relu(device.stream, codes, shift, codes, shift, out, 100, 128, 4, out, nullptr, nullptr),
             (int) cudaErrorInvalidValue);
    CHECK_EQ(spc_fp8_linear_forward_relu(device.stream, codes, shift, codes, shift, out, 128, 100, 4, out, nullptr, nullptr),
             (int) cudaErrorInvalidValue);
    CHECK_EQ(spc_fp8_linear_backward_input_masked(device.stream, codes, shift, SPC_FP8_E5M2, codes, shift, nullptr, 128,
                                                  128, 4, out, nullptr),
             (int) cudaErrorInvalidValue);
}

// The products that write their output as codes (spc_fp8_linear_forward_relu_codes, spc_fp8_linear_backward_input_
// masked_codes) and the gradient sum that does (spc_add_bf16_to_codes): codes and shift are what the bf16 product (or
// sum) followed by spc_fp8_cast_bf16_with_amax gives, bit for bit, whatever shift they were told to predict (the right
// one, one off either way, far off), and the ReLU mask and the largest magnitude are the bf16 product's.
TEST_CASE(products_that_write_codes_give_the_casts_codes_for_any_prediction) {
    DeviceFixture fixture;
    gpu::Device &device = fixture.device;
    struct Shape {
        int rows, in_width, out_width, grad_format;
    };
    for (Shape shape : {Shape{100, 384, 256, SPC_FP8_E5M2}, Shape{300, 1152, 128, SPC_FP8_E4M3}, Shape{77, 192, 192, SPC_FP8_E5M2}}) {
        const int rows = shape.rows, in_width = shape.in_width, out_width = shape.out_width;
        Fp8Tensor in = make_fp8_tensor(device, random_bf16((size_t) rows * in_width, -1, 5, (uint32_t) rows + 11), SPC_FP8_E4M3, "in");
        Fp8Tensor weight = make_fp8_tensor(device, random_bf16((size_t) out_width * in_width, -5, 3, (uint32_t) rows + 12),
                                           SPC_FP8_E4M3, "weight");
        Fp8Tensor grad = make_fp8_tensor(device, random_bf16((size_t) rows * out_width, -12, 6, (uint32_t) rows + 13),
                                         shape.grad_format, "grad");
        uint16_t *bias = gpu::device_alloc<uint16_t>(device, out_width, "bias");
        gpu::device_upload(device, bias, random_bf16(out_width, -4, 2, (uint32_t) rows + 14));
        uint8_t *weight_transposed = gpu::device_alloc<uint8_t>(device, (size_t) out_width * in_width, "weight_t");
        SPC_CUDA(spc_fp8_transpose_codes(device.stream, weight.codes, out_width, in_width, weight_transposed));
        std::vector<uint8_t> input_mask((size_t) spc_relu_mask_bytes(rows, in_width));
        std::mt19937 rng((uint32_t) rows + 15);
        for (uint8_t &byte : input_mask) byte = (uint8_t) rng();
        uint8_t *input_mask_device = gpu::device_alloc<uint8_t>(device, input_mask.size(), "input_mask");
        gpu::device_upload(device, input_mask_device, input_mask);
        const size_t out_count = (size_t) rows * out_width, grad_count = (size_t) rows * in_width;
        const size_t mask_count = (size_t) spc_relu_mask_bytes(rows, out_width);

        // the reference: the bf16 products, then the casts with the amax they reported
        uint16_t *out = gpu::device_alloc<uint16_t>(device, out_count, "out");
        uint16_t *grad_in = gpu::device_alloc<uint16_t>(device, grad_count, "grad_in");
        uint8_t *mask = gpu::device_alloc<uint8_t>(device, mask_count, "mask");
        uint32_t *amax = gpu::device_alloc<uint32_t>(device, 2, "amax");
        uint8_t *out_codes = gpu::device_alloc<uint8_t>(device, out_count, "out_codes");
        uint8_t *grad_codes = gpu::device_alloc<uint8_t>(device, grad_count, "grad_codes");
        int32_t *shifts = gpu::device_alloc<int32_t>(device, 2, "shifts");
        gpu::device_upload(device, amax, std::vector<uint32_t>(2, 0u));
        SPC_CUDA(spc_fp8_linear_forward_relu(device.stream, in.codes, in.shift, weight.codes, weight.shift, bias, in_width,
                                             out_width, rows, out, mask, amax));
        SPC_CUDA(spc_fp8_linear_backward_input_masked(device.stream, grad.codes, grad.shift, shape.grad_format,
                                                      weight_transposed, weight.shift, input_mask_device, in_width,
                                                      out_width, rows, grad_in, amax + 1));
        SPC_CUDA(spc_fp8_cast_bf16_with_amax(device.stream, out, (int64_t) out_count, SPC_FP8_E4M3, amax, out_codes, shifts));
        SPC_CUDA(spc_fp8_cast_bf16_with_amax(device.stream, grad_in, (int64_t) grad_count, shape.grad_format, amax + 1,
                                             grad_codes, shifts + 1));
        const std::vector<uint8_t> expected_out_codes = download(device, out_codes, out_count);
        const std::vector<uint8_t> expected_grad_codes = download(device, grad_codes, grad_count);
        const std::vector<uint8_t> expected_mask = download(device, mask, mask_count);
        const std::vector<uint32_t> expected_amax = download(device, amax, 2);
        const std::vector<int32_t> expected_shift = download(device, shifts, 2);

        // the products that write codes, told to predict the right shift, one off, far off
        int32_t *out_shift = gpu::device_alloc<int32_t>(device, 2, "out_shift");
        int32_t *grad_shift = gpu::device_alloc<int32_t>(device, 2, "grad_shift");
        for (int offset : {0, 1, -1, 40}) {
            gpu::device_upload(device, out_shift, std::vector<int32_t>{expected_shift[0] + offset, 12345});
            gpu::device_upload(device, grad_shift, std::vector<int32_t>{expected_shift[1] + offset, -12345});
            gpu::device_upload(device, amax, std::vector<uint32_t>(2, 0u));
            gpu::device_upload(device, out_codes, std::vector<uint8_t>(out_count, 0xAAu));
            gpu::device_upload(device, grad_codes, std::vector<uint8_t>(grad_count, 0xAAu));
            gpu::device_upload(device, mask, std::vector<uint8_t>(mask_count, 0u));  // (the rows' padding stays as it is)
            SPC_CUDA(spc_fp8_linear_forward_relu_codes(device.stream, in.codes, in.shift, weight.codes, weight.shift, bias,
                                                       in_width, out_width, rows, out_codes, out_shift, mask, amax));
            SPC_CUDA(spc_fp8_linear_backward_input_masked_codes(device.stream, grad.codes, grad.shift, shape.grad_format,
                                                                weight_transposed, weight.shift, input_mask_device,
                                                                in_width, out_width, rows, shape.grad_format, grad_codes,
                                                                grad_shift, amax + 1));
            CHECK_ARRAY_EQ(download(device, out_codes, out_count), expected_out_codes);
            CHECK_ARRAY_EQ(download(device, grad_codes, grad_count), expected_grad_codes);
            CHECK_ARRAY_EQ(download(device, mask, mask_count), expected_mask);
            CHECK_ARRAY_EQ(download(device, amax, 2), expected_amax);
            CHECK_EQ(download(device, out_shift, 1)[0], expected_shift[0]);
            CHECK_EQ(download(device, grad_shift, 1)[0], expected_shift[1]);
        }
    }

    // the sum of two bf16 gradients (an odd length: the tail of single values), both formats
    for (int format : {SPC_FP8_E5M2, SPC_FP8_E4M3}) {
        const size_t n = 4099;
        const std::vector<uint16_t> a_bits = random_bf16(n, -10, 6, 21), b_bits = random_bf16(n, -10, 6, 22);
        uint16_t *a = gpu::device_alloc<uint16_t>(device, n, "a"), *b = gpu::device_alloc<uint16_t>(device, n, "b");
        uint16_t *sum = gpu::device_alloc<uint16_t>(device, n, "sum");
        gpu::device_upload(device, a, a_bits);
        gpu::device_upload(device, b, b_bits);
        uint32_t *amax = gpu::device_alloc<uint32_t>(device, 1, "sum_amax");
        uint8_t *codes = gpu::device_alloc<uint8_t>(device, n, "sum_codes");
        int32_t *shift = gpu::device_alloc<int32_t>(device, 2, "sum_shift");
        gpu::device_upload(device, amax, std::vector<uint32_t>(1, 0u));
        SPC_CUDA(spc_add_bf16_with_amax(device.stream, a, b, sum, (int64_t) n, amax));
        SPC_CUDA(spc_fp8_cast_bf16_with_amax(device.stream, sum, (int64_t) n, format, amax, codes, shift));
        const std::vector<uint8_t> expected_codes = download(device, codes, n);
        const uint32_t expected_amax = download(device, amax, 1)[0];
        const int32_t expected_shift = download(device, shift, 1)[0];
        for (int offset : {0, 1, -1, 40}) {
            gpu::device_upload(device, shift, std::vector<int32_t>{expected_shift + offset, 777});
            gpu::device_upload(device, amax, std::vector<uint32_t>(1, 0u));
            gpu::device_upload(device, codes, std::vector<uint8_t>(n, 0xAAu));
            SPC_CUDA(spc_add_bf16_to_codes(device.stream, a, b, (int64_t) n, format, codes, shift, amax));
            CHECK_ARRAY_EQ(download(device, codes, n), expected_codes);
            CHECK_EQ(download(device, amax, 1)[0], expected_amax);
            CHECK_EQ(download(device, shift, 1)[0], expected_shift);
        }
    }
}

// The weight and bias gradients of a dense layer from FP8 operands, at the trainer's layouts ([rows][width] row by
// row, weight [out][in]), for both gradient formats, with rows that do not fill the last stage, several splits and
// one split, against the exact sums and against the emulated product.
TEST_CASE(gradient_products_with_scale_slack_keep_a_scale_that_is_large_enough) {
    // extensions.fp8_scaling: tensor_sticky (gpu_api.h, spc_fp8_linear_backward_input_masked_codes_slack). For every
    // prediction the shift that comes back is the prediction when it lies 0 to slack binades above the tensor's own
    // shift, else the tensor's shift plus slack / 2, and the codes are the cast's codes of the bf16 product at that
    // shift (the cast is given a largest magnitude that asks for exactly that shift).
    DeviceFixture fixture;
    gpu::Device &device = fixture.device;
    const int rows = 100, in_width = 384, out_width = 256;
    const size_t grad_count = (size_t) rows * in_width;
    std::vector<uint8_t> input_mask((size_t) spc_relu_mask_bytes(rows, in_width));
    std::mt19937 rng(41);
    for (uint8_t &byte : input_mask) byte = (uint8_t) rng();
    uint8_t *input_mask_device = gpu::device_alloc<uint8_t>(device, input_mask.size(), "input_mask");
    gpu::device_upload(device, input_mask_device, input_mask);
    uint16_t *grad_in = gpu::device_alloc<uint16_t>(device, grad_count, "grad_in");
    uint16_t *scratch = gpu::device_alloc<uint16_t>(device, grad_count, "scratch");
    uint8_t *expected_codes_device = gpu::device_alloc<uint8_t>(device, grad_count, "expected_codes");
    uint8_t *codes = gpu::device_alloc<uint8_t>(device, grad_count, "codes");
    uint32_t *amax = gpu::device_alloc<uint32_t>(device, 1, "amax");
    uint32_t *asked_amax = gpu::device_alloc<uint32_t>(device, 1, "asked_amax");
    int32_t *shift = gpu::device_alloc<int32_t>(device, 2, "shift");
    int32_t *cast_shift = gpu::device_alloc<int32_t>(device, 1, "cast_shift");
    int kept = 0, recentred = 0;
    for (int format : {SPC_FP8_E5M2, SPC_FP8_E4M3}) {
        // the FP8 product (the trunk's inner gradients) and the sum of two bf16 products (the heads' gradient of the
        // trunk's output), each with its bf16 reference
        Fp8Tensor weight = make_fp8_tensor(device, random_bf16((size_t) out_width * in_width, -5, 3, 42), SPC_FP8_E4M3, "weight");
        Fp8Tensor grad = make_fp8_tensor(device, random_bf16((size_t) rows * out_width, -12, 6, 43), format, "grad");
        uint8_t *weight_transposed = gpu::device_alloc<uint8_t>(device, (size_t) out_width * in_width, "weight_t");
        SPC_CUDA(spc_fp8_transpose_codes(device.stream, weight.codes, out_width, in_width, weight_transposed));
        uint16_t *grad_a = gpu::device_alloc<uint16_t>(device, (size_t) rows * 64, "grad_a");
        uint16_t *grad_b = gpu::device_alloc<uint16_t>(device, (size_t) rows * 96, "grad_b");
        uint16_t *weight_a = gpu::device_alloc<uint16_t>(device, (size_t) in_width * 64, "weight_a");
        uint16_t *weight_b = gpu::device_alloc<uint16_t>(device, (size_t) in_width * 96, "weight_b");
        gpu::device_upload(device, grad_a, random_bf16((size_t) rows * 64, -9, 5, 44));
        gpu::device_upload(device, grad_b, random_bf16((size_t) rows * 96, -10, 5, 45));
        gpu::device_upload(device, weight_a, random_bf16((size_t) in_width * 64, -4, 3, 46));
        gpu::device_upload(device, weight_b, random_bf16((size_t) in_width * 96, -4, 3, 47));
        for (bool sum : {false, true}) {
            auto product = [&](uint16_t *bf16_out, uint8_t *codes_out, int32_t *codes_shift, int slack) {
                if (!sum) {
                    if (codes_out == nullptr) {
                        return spc_fp8_linear_backward_input_masked(device.stream, grad.codes, grad.shift, format,
                                                                    weight_transposed, weight.shift, input_mask_device,
                                                                    in_width, out_width, rows, bf16_out, amax);
                    }
                    return spc_fp8_linear_backward_input_masked_codes_slack(
                        device.stream, grad.codes, grad.shift, format, weight_transposed, weight.shift, input_mask_device,
                        in_width, out_width, rows, format, codes_out, codes_shift, amax, slack);
                }
                return spc_bf16_linear_backward_input_masked_sum_strided_slack(
                    device.stream, grad_a, weight_a, 64, grad_b, weight_b, 96, 0, input_mask_device, in_width, rows,
                    scratch, bf16_out, codes_out == nullptr ? 0 : format, codes_out, codes_shift,
                    amax, slack);
            };
            gpu::device_upload(device, amax, std::vector<uint32_t>{0u});
            SPC_CUDA(product(grad_in, nullptr, nullptr, 0));
            const uint32_t true_amax = download(device, amax, 1)[0];
            SPC_CUDA(spc_fp8_cast_bf16_with_amax(device.stream, grad_in, (int64_t) grad_count, format, amax,
                                                 expected_codes_device, cast_shift));
            const int own_shift = download(device, cast_shift, 1)[0];
            for (int slack : {0, 2, 4}) {
                for (int offset : {-40, -3, -1, 0, 1, 2, 3, 4, 5, 40}) {
                    const int predicted = own_shift + offset;
                    const bool keeps = offset >= 0 && offset <= slack;
                    const int asked_shift = keeps ? predicted : own_shift + slack / 2;
                    // the cast at the asked shift: the largest magnitude 1.75 * 2^(top + shift) is the largest value of
                    // the format at that shift, so the cast's rule gives exactly that shift
                    const int top = format == SPC_FP8_E4M3 ? 8 : 15;
                    gpu::device_upload(device, asked_amax,
                                       std::vector<uint32_t>{(uint32_t) (top + asked_shift + 127) << 7 | 0x60u});
                    SPC_CUDA(spc_fp8_cast_bf16_with_amax(device.stream, grad_in, (int64_t) grad_count, format, asked_amax,
                                                         expected_codes_device, cast_shift));
                    REQUIRE(download(device, cast_shift, 1)[0] == asked_shift);
                    const std::vector<uint8_t> expected_codes = download(device, expected_codes_device, grad_count);
                    gpu::device_upload(device, shift, std::vector<int32_t>{predicted, 777});
                    gpu::device_upload(device, amax, std::vector<uint32_t>{0u});
                    gpu::device_upload(device, codes, std::vector<uint8_t>(grad_count, 0xAAu));
                    SPC_CUDA(product(nullptr, codes, shift, slack));
                    CHECK_EQ(download(device, shift, 1)[0], asked_shift);
                    CHECK_EQ(download(device, amax, 1)[0], true_amax);
                    CHECK_ARRAY_EQ(download(device, codes, grad_count), expected_codes);
                    ++(keeps ? kept : recentred);
                }
            }
            // a slack outside 0 .. SPC_FP8_SCALE_SLACK_MAX is refused
            CHECK(product(nullptr, codes, shift, -1) == (int) cudaErrorInvalidValue);
            CHECK(product(nullptr, codes, shift, SPC_FP8_SCALE_SLACK_MAX + 1) == (int) cudaErrorInvalidValue);
        }
    }
    std::println("scale slack: {} predictions kept, {} written again", kept, recentred);
    CHECK(kept > 0);
    CHECK(recentred > 0);
}

TEST_CASE(the_fp8_weight_gradient_is_the_exact_sum_rounded_once_and_the_emulated_product_up_to_order) {
    DeviceFixture fixture;
    gpu::Device &device = fixture.device;
    gpu::linear_reserve_reduction_workspace(device);
    struct Shape {
        int rows, out_width, in_width, grad_format, splits;  // splits 0: spc_fp8_weight_gradient_splits
    };
    const Shape shapes[] = {
        {1, 128, 128, SPC_FP8_E5M2, 0},      {7, 128, 256, SPC_FP8_E4M3, 0},   {300, 256, 128, SPC_FP8_E5M2, 0},
        {2500, 128, 384, SPC_FP8_E5M2, 3},   {2500, 128, 384, SPC_FP8_E5M2, 1}, {9000, 256, 128, SPC_FP8_E4M3, 0},
        {40000, 128, 128, SPC_FP8_E5M2, 0},
        // widths that leave the last block half empty (the tests' small networks: 64 outputs, 384 inputs)
        {1000, 64, 384, SPC_FP8_E5M2, 0},    {500, 192, 64, SPC_FP8_E4M3, 2},   {300, 64, 64, SPC_FP8_E5M2, 0},
    };
    double worst_slack_ratio = 0.0;
    for (const Shape &shape : shapes) {
        const int rows = shape.rows, out_width = shape.out_width, in_width = shape.in_width;
        // gradient-like and activation-like magnitudes
        const std::vector<uint16_t> grad_bits = random_bf16((size_t) rows * out_width, -12, 6, (uint32_t) rows * 3 + 1);
        const std::vector<uint16_t> in_bits = random_bf16((size_t) rows * in_width, -1, 5, (uint32_t) rows * 5 + 2);
        Fp8Tensor grad = make_fp8_tensor(device, grad_bits, shape.grad_format, "grad");
        Fp8Tensor in = make_fp8_tensor(device, in_bits, SPC_FP8_E4M3, "in");
        const int splits = shape.splits > 0 ? shape.splits
                                            : spc_fp8_weight_gradient_splits(device.sm_count, out_width, in_width, rows);
        float *workspace = gpu::device_alloc<float>(
            device, spc_fp8_weight_gradient_workspace_floats(out_width, in_width, splits), "workspace");
        uint16_t *native_weight = gpu::device_alloc<uint16_t>(device, (size_t) out_width * in_width, "native_weight");
        uint16_t *native_bias = gpu::device_alloc<uint16_t>(device, out_width, "native_bias");
        uint16_t *emulated_weight = gpu::device_alloc<uint16_t>(device, (size_t) out_width * in_width, "emulated_weight");
        uint16_t *emulated_bias = gpu::device_alloc<uint16_t>(device, out_width, "emulated_bias");
        SPC_CUDA(spc_fp8_weight_gradient(device.stream, grad.codes, grad.shift, shape.grad_format, in.codes, in.shift,
                                         in_width, out_width, rows, splits, workspace, native_weight, native_bias));
        gpu::linear_backward_weight_bias_bf16(device, in.emulated, in_width, out_width, grad.emulated, emulated_weight,
                                              emulated_bias, rows);
        const std::vector<uint16_t> native = download(device, native_weight, (size_t) out_width * in_width);
        const std::vector<uint16_t> native_b = download(device, native_bias, out_width);
        const std::vector<uint16_t> emulated = download(device, emulated_weight, (size_t) out_width * in_width);
        const std::vector<uint16_t> emulated_b = download(device, emulated_bias, out_width);
        // the same call again: the same bits
        SPC_CUDA(spc_fp8_weight_gradient(device.stream, grad.codes, grad.shift, shape.grad_format, in.codes, in.shift,
                                         in_width, out_width, rows, splits, workspace, native_weight, native_bias));
        CHECK(download(device, native_weight, (size_t) out_width * in_width) == native);
        CHECK(download(device, native_bias, out_width) == native_b);

        // the exact sums from the codes (double holds every product of two FP8 values exactly)
        const std::vector<uint8_t> grad_codes = download(device, grad.codes, grad_bits.size());
        const std::vector<uint8_t> in_codes = download(device, in.codes, in_bits.size());
        const int grad_shift = download_shift(device, grad.shift), in_shift = download_shift(device, in.shift);
        std::vector<double> grad_values(grad_codes.size()), in_values(in_codes.size());
        for (size_t index = 0; index < grad_codes.size(); ++index) {
            grad_values[index] = std::ldexp((double) reference::fp8_code_value(grad_codes[index], shape.grad_format), grad_shift);
        }
        for (size_t index = 0; index < in_codes.size(); ++index) {
            in_values[index] = std::ldexp((double) reference::fp8_code_value(in_codes[index], SPC_FP8_E4M3), in_shift);
        }
        size_t outside = 0, exact_native = 0, same_as_emulated = 0, emulated_outside = 0;
        for (int o = 0; o < out_width; ++o) {
            for (int i = 0; i < in_width; ++i) {
                double sum = 0.0, magnitude = 0.0;
                for (int r = 0; r < rows; ++r) {
                    const double term = grad_values[(size_t) r * out_width + o] * in_values[(size_t) r * in_width + i];
                    sum += term;
                    magnitude += std::fabs(term);
                }
                // float32 additions: at most about (rows) * 2^-24 of the terms' magnitudes in all
                const double slack = magnitude * std::ldexp((double) rows + 16.0, -24);
                const size_t index = (size_t) o * in_width + i;
                if (!within_rounding(native[index], sum, slack)) ++outside;
                if (!within_rounding(emulated[index], sum, slack)) ++emulated_outside;
                exact_native += native[index] == f32_to_bf16_bits((float) sum);
                same_as_emulated += native[index] == emulated[index];
                if (magnitude > 0.0) {
                    const double result = (double) bf16_bits_to_f32(native[index]);
                    worst_slack_ratio = std::max(worst_slack_ratio, std::fabs(result - sum) / magnitude);
                }
            }
        }
        size_t bias_outside = 0;
        for (int o = 0; o < out_width; ++o) {
            double sum = 0.0, magnitude = 0.0;
            for (int r = 0; r < rows; ++r) {
                sum += grad_values[(size_t) r * out_width + o];
                magnitude += std::fabs(grad_values[(size_t) r * out_width + o]);
            }
            if (!within_rounding(native_b[o], sum, magnitude * std::ldexp((double) rows + 16.0, -24))) ++bias_outside;
        }
        const size_t total = (size_t) out_width * in_width;
        test::note(std::format("{} rows, {} x {}, {}, {} splits: exactly rounded {:.2f} %, equal to the emulated product "
                               "{:.2f} % (bias: {} of {} outside)",
                               rows, out_width, in_width, format_name(shape.grad_format), splits,
                               100.0 * (double) exact_native / (double) total,
                               100.0 * (double) same_as_emulated / (double) total, bias_outside, out_width));
        CHECK_EQ(outside, size_t{0});
        CHECK_EQ(emulated_outside, size_t{0});  // the emulated product obeys the same bound
        CHECK_EQ(bias_outside, size_t{0});
        CHECK((double) same_as_emulated >= 0.9 * (double) total);
    }
    test::note(std::format("largest |result - exact| / sum of |terms|: {:.3g}", worst_slack_ratio));

    // zero rows: zero gradients
    {
        uint8_t *codes = gpu::device_alloc<uint8_t>(device, 16, "codes");
        int32_t *shift = gpu::device_alloc<int32_t>(device, 1, "shift");
        SPC_CUDA(cudaMemsetAsync(shift, 0, sizeof(int32_t), device.stream));
        float *workspace = gpu::device_alloc<float>(device, spc_fp8_weight_gradient_workspace_floats(128, 128, 1), "ws");
        uint16_t *weight = gpu::device_alloc<uint16_t>(device, 128 * 128, "weight");
        uint16_t *bias = gpu::device_alloc<uint16_t>(device, 128, "bias");
        SPC_CUDA(spc_fp8_weight_gradient(device.stream, codes, shift, SPC_FP8_E5M2, codes, shift, 128, 128, 0, 1, workspace,
                                         weight, bias));
        const std::vector<uint16_t> zeros = download(device, weight, 128 * 128);
        CHECK(std::all_of(zeros.begin(), zeros.end(), [](uint16_t bits) { return bits == 0; }));
        // shapes the kernel does not take
        CHECK_EQ(spc_fp8_weight_gradient(device.stream, codes, shift, SPC_FP8_E5M2, codes, shift, 100, 128, 8, 1, workspace,
                                         weight, bias),
                 (int) cudaErrorInvalidValue);
        CHECK_EQ(spc_fp8_weight_gradient(device.stream, codes, shift, 7, codes, shift, 128, 128, 8, 1, workspace, weight, bias),
                 (int) cudaErrorInvalidValue);
    }
}
