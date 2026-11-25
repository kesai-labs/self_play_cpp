// NVFP4 (gpu_api.h, "NVFP4": src/gpu/kernels/fp4.cu and the NVFP4 operand format of src/gpu/kernels/fp8_gemm.cu)
// against the rules written out on the host: every scale byte and every code of the quantizers, and the products'
// sums of the decoded operands.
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

template <class Element>
std::vector<Element> download(const gpu::Device &device, const Element *pointer, size_t count) {
    std::vector<Element> host(count);
    gpu::device_download_bytes(device, host.data(), pointer, count * sizeof(Element));
    return host;
}
template <class Element>
Element *upload(gpu::Device &device, const std::vector<Element> &host, const char *name) {
    Element *pointer = gpu::device_alloc<Element>(device, host.size(), name);
    gpu::device_upload(device, pointer, std::span<const Element>(host));
    return pointer;
}

// ---- the format on the host
constexpr double E2M1_MAGNITUDES[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
double e2m1_value(uint32_t code) { return (code & 8u) ? -E2M1_MAGNITUDES[code & 7u] : E2M1_MAGNITUDES[code & 7u]; }
// ue4m3: e4m3 without the sign; 0x7F is NaN
double ue4m3_value(uint32_t byte) {
    if (byte == 0x7Fu) return std::nan("");
    const int exponent = (byte >> 3) & 15, mantissa = byte & 7;
    return exponent == 0 ? std::ldexp(mantissa / 8.0, -6) : std::ldexp(1.0 + mantissa / 8.0, exponent - 7);
}
// The ue4m3 byte nearest to a value that is not negative (ties to the even code, saturating at 448 = 0x7E)
uint32_t ue4m3_nearest(double value) {
    uint32_t best = 0;
    for (uint32_t byte = 0; byte < 0x7Fu; ++byte) {
        const double distance = std::fabs(ue4m3_value(byte) - value), best_distance = std::fabs(ue4m3_value(best) - value);
        if (distance < best_distance || (distance == best_distance && (byte & 1u) == 0u && (best & 1u) != 0u)) best = byte;
    }
    return best;
}
// The e2m1 code nearest to a number (ties to the code with mantissa bit 0, saturating at 6)
uint32_t e2m1_nearest(double value) {
    const double magnitude = std::fabs(value);
    uint32_t best = 0;
    for (uint32_t code = 0; code < 8; ++code) {
        const double distance = std::fabs(E2M1_MAGNITUDES[code] - magnitude), best_distance = std::fabs(E2M1_MAGNITUDES[best] - magnitude);
        if (distance < best_distance || (distance == best_distance && (code & 1u) == 0u && (best & 1u) != 0u)) best = code;
    }
    return best | (value < 0.0 ? 8u : 0u);
}
uint32_t nibble(const std::vector<uint8_t> &codes, size_t row, size_t row_bytes, size_t column) {
    return (codes[row * row_bytes + column / 2] >> (4 * (column & 1))) & 15u;
}
uint32_t amax_bits_of(const std::vector<uint16_t> &bits, int rows, int columns, int stride) {
    uint32_t largest = 0;
    for (int row = 0; row < rows; ++row)
        for (int column = 0; column < columns; ++column) largest = std::max(largest, (uint32_t) bits[(size_t) row * stride + column] & 0x7FFFu);
    return largest;
}

// A bf16 matrix [rows][stride] with magnitudes spread over many binades between blocks and a few inside one, signs
// mixed, about a sixteenth zeros, one all-zero block in row 5; the padding is NaN and must not be read.
std::vector<uint16_t> spread_matrix(int rows, int columns, int stride, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<uint16_t> bits((size_t) rows * stride, 0x7FC0);
    for (int row = 0; row < rows; ++row) {
        for (int column = 0; column < columns; ++column) {
            const uint32_t draw = rng();
            const int center = ((row / 16) * 7 + (column / 16) * 5) % 13 - 8;
            const int exponent = center + (int) ((draw >> 8) % 5) - 2;
            const uint32_t sign = draw & 0x8000u;
            bits[(size_t) row * stride + column] =
                (uint16_t) ((draw >> 24) % 16 == 0 ? sign : sign | (uint32_t) (exponent + 127) << 7 | (draw & 0x7Fu));
        }
    }
    for (int column = 16; column < 32 && column < columns && rows > 5; ++column) bits[(size_t) 5 * stride + column] = 0;
    return bits;
}

}  // namespace

TEST_CASE(the_tensor_shift_puts_the_largest_block_scale_under_448) {
    for (int exponent = -40; exponent <= 40; ++exponent) {
        for (uint32_t mantissa : {0u, 1u, 0x40u, 0x7Fu}) {
            const uint32_t bits = (uint32_t) (exponent + 127) << 7 | mantissa;
            const int shift = spc_nvfp4_shift_of_amax_bits(bits);
            CHECK_EQ(shift, exponent - 10);
            const double largest_scale = bf16_bits_to_f32((uint16_t) bits) / 6.0 * std::ldexp(1.0, -shift);
            CHECK(largest_scale >= 170.0);
            CHECK(largest_scale < 342.0);
        }
    }
    CHECK_EQ(spc_nvfp4_shift_of_amax_bits(0u), 0);                                             // all zero
    CHECK_EQ(spc_nvfp4_shift_of_amax_bits(0x7F80u), (int32_t) SPC_NVFP4_SHIFT_NOT_FINITE);  // an infinity
    CHECK_EQ(spc_nvfp4_shift_of_amax_bits(0x7FC0u), (int32_t) SPC_NVFP4_SHIFT_NOT_FINITE);  // a NaN
}

// Rounding to nearest: the scale byte of every block is the ue4m3 value nearest to its largest magnitude / 6 at the
// tensor's scale, and every code the e2m1 value nearest to its value in the block's units. With fp8 codes asked for,
// those are spc_fp8_cast_bf16_with_amax's.
TEST_CASE(a_matrix_is_quantized_by_rows_to_the_nearest_values_of_its_blocks) {
    DeviceFixture fixture;
    gpu::Device &device = fixture.device;
    struct Shape {
        int rows, columns, stride;
    };
    for (Shape shape : {Shape{70, 192, 200}, Shape{32, 64, 64}, Shape{300, 1152, 1152}}) {
        const int rows = shape.rows, columns = shape.columns, stride = shape.stride;
        const std::vector<uint16_t> bits = spread_matrix(rows, columns, stride, (uint32_t) (rows * 31 + columns));
        uint16_t *values = upload(device, bits, "values");
        const uint32_t amax = amax_bits_of(bits, rows, columns, stride);
        uint32_t *amax_word = upload(device, std::vector<uint32_t>{0u}, "amax");
        // the amax pass over the matrix's columns: row by row (the stride's padding is not part of it)
        uint32_t *row_amax = upload(device, std::vector<uint32_t>{0u}, "row_amax");
        uint32_t device_amax = 0;
        for (int row = 0; row < rows; ++row) {
            SPC_CUDA(spc_nvfp4_amax_bf16(device.stream, values + (size_t) row * stride, columns, row_amax));
            device_amax = std::max(device_amax, download(device, row_amax, 1)[0]);
        }
        CHECK_EQ(device_amax, amax);
        gpu::device_upload(device, amax_word, std::span<const uint32_t>(std::vector<uint32_t>{amax}));
        uint8_t *codes = gpu::device_alloc<uint8_t>(device, (size_t) rows * columns / 2, "codes");
        uint8_t *scales = gpu::device_alloc<uint8_t>(device, (size_t) rows * columns / 16, "scales");
        int32_t *shift_word = gpu::device_alloc<int32_t>(device, 1, "shift");
        for (int fp8_format : {-1, (int) SPC_FP8_E4M3, (int) SPC_FP8_E5M2}) {
            uint8_t *fp8_codes = gpu::device_alloc<uint8_t>(device, (size_t) rows * columns, "fp8_codes");
            uint8_t *cast_codes = gpu::device_alloc<uint8_t>(device, (size_t) rows * columns, "cast_codes");
            int32_t *fp8_shift = gpu::device_alloc<int32_t>(device, 2, "fp8_shift");
            int32_t *cast_shift = gpu::device_alloc<int32_t>(device, 2, "cast_shift");
            SPC_CUDA(spc_nvfp4_quantize_bf16_rows(device.stream, values, rows, columns, stride, amax_word, 0, 0u, codes, scales,
                                                  shift_word, fp8_format < 0 ? 0 : fp8_format, fp8_format < 0 ? nullptr : fp8_codes,
                                                  fp8_shift));
            const int shift = download(device, shift_word, 1)[0];
            CHECK_EQ(shift, spc_nvfp4_shift_of_amax_bits(amax));
            const std::vector<uint8_t> code_bytes = download(device, codes, (size_t) rows * columns / 2);
            const std::vector<uint8_t> scale_bytes = download(device, scales, (size_t) rows * columns / 16);
            size_t wrong_scales = 0, wrong_codes = 0;
            for (int row = 0; row < rows; ++row) {
                for (int block = 0; block < columns / 16; ++block) {
                    double block_amax = 0.0;
                    for (int c = 0; c < 16; ++c) block_amax = std::max(block_amax, (double) std::fabs(bf16_bits_to_f32(bits[(size_t) row * stride + block * 16 + c])));
                    // the kernel computes amax / 6 * 2^-shift in float32
                    const float scaled = bf16_bits_to_f32(f32_to_bf16_bits((float) block_amax)) * (1.0f / 6.0f) * std::ldexp(1.0f, -shift);
                    const uint32_t expected_scale = ue4m3_nearest(scaled);
                    const uint32_t scale = scale_bytes[(size_t) row * (columns / 16) + block];
                    if (scale != expected_scale) ++wrong_scales;
                    const float unit = (float) ue4m3_value(scale) * std::ldexp(1.0f, shift);
                    const float into_block = unit > 0.0f ? 1.0f / unit : 0.0f;
                    for (int c = 0; c < 16; ++c) {
                        const float value = bf16_bits_to_f32(bits[(size_t) row * stride + block * 16 + c]);
                        const uint32_t expected = e2m1_nearest((double) (value * into_block));
                        const uint32_t code = nibble(code_bytes, (size_t) row, (size_t) columns / 2, (size_t) block * 16 + c);
                        // a zero keeps its sign bit only if the value is negative: -0 and +0 are the same value
                        if (e2m1_value(code) != e2m1_value(expected)) ++wrong_codes;
                    }
                }
            }
            test::note(std::format("{} x {} (stride {}), fp8 format {}: {} wrong scales, {} wrong codes", rows, columns, stride,
                                   fp8_format, wrong_scales, wrong_codes));
            CHECK_EQ(wrong_scales, (size_t) 0);
            CHECK_EQ(wrong_codes, (size_t) 0);
            if (fp8_format >= 0 && stride == columns) {
                // the FP8 codes of the same read are the cast's, with its shift
                SPC_CUDA(spc_fp8_cast_bf16_with_amax(device.stream, values, (int64_t) rows * columns, fp8_format, amax_word,
                                                     cast_codes, cast_shift));
                CHECK(download(device, fp8_codes, (size_t) rows * columns) == download(device, cast_codes, (size_t) rows * columns));
                CHECK_EQ(download(device, fp8_shift, 1)[0], download(device, cast_shift, 1)[0]);
            }
        }
    }
}

// Stochastic rounding: every code is one of the two neighbours of its value, the same seed gives the same codes,
// another seed others, and the rounding is unbiased: the mean of the stored values is the mean of the values (where
// rounding to nearest would be off by a visible amount for values that all sit a third of the way between two codes).
TEST_CASE(stochastic_rounding_picks_a_neighbour_and_keeps_the_mean) {
    DeviceFixture fixture;
    gpu::Device &device = fixture.device;
    const int rows = 512, columns = 256;
    // every block: one value 6 (the block's largest: scale = 1 unit at a tensor amax of 6) and values at 1.166 and
    // 2.333 (a third of the way from 1 to 1.5 and from 2 to 3)
    std::vector<uint16_t> bits((size_t) rows * columns);
    for (int row = 0; row < rows; ++row)
        for (int column = 0; column < columns; ++column) {
            const float value = column % 16 == 0 ? 6.0f : column % 2 == 0 ? 1.1640625f : -2.34375f;
            bits[(size_t) row * columns + column] = f32_to_bf16_bits(value);
        }
    uint16_t *values = upload(device, bits, "values");
    uint32_t *amax_word = upload(device, std::vector<uint32_t>{amax_bits_of(bits, rows, columns, columns)}, "amax");
    int32_t *shift_word = gpu::device_alloc<int32_t>(device, 1, "shift");
    std::vector<std::vector<uint8_t>> code_sets;
    std::vector<uint8_t> scale_bytes;
    for (uint32_t seed : {7u, 7u, 8u}) {
        uint8_t *codes = gpu::device_alloc<uint8_t>(device, (size_t) rows * columns / 2, "codes");
        uint8_t *scales = gpu::device_alloc<uint8_t>(device, (size_t) rows * columns / 16, "scales");
        SPC_CUDA(spc_nvfp4_quantize_bf16_rows(device.stream, values, rows, columns, columns, amax_word, 1, seed, codes, scales,
                                              shift_word, 0, nullptr, nullptr));
        code_sets.push_back(download(device, codes, (size_t) rows * columns / 2));
        scale_bytes = download(device, scales, (size_t) rows * columns / 16);
    }
    CHECK(code_sets[0] == code_sets[1]);
    CHECK(code_sets[0] != code_sets[2]);
    const int shift = download(device, shift_word, 1)[0];
    double sum_values = 0.0, sum_stored = 0.0, sum_nearest = 0.0;
    size_t not_a_neighbour = 0, up = 0, count = 0;
    for (int row = 0; row < rows; ++row) {
        for (int column = 0; column < columns; ++column) {
            const double unit = ue4m3_value(scale_bytes[(size_t) row * (columns / 16) + column / 16]) * std::ldexp(1.0, shift);
            const double value = bf16_bits_to_f32(bits[(size_t) row * columns + column]);
            const double stored = e2m1_value(nibble(code_sets[0], (size_t) row, (size_t) columns / 2, (size_t) column)) * unit;
            double below = -1e300, above = 1e300;  // the grid values around the value
            for (uint32_t code = 0; code < 16; ++code) {
                const double grid = e2m1_value(code) * unit;
                if (grid <= value) below = std::max(below, grid);
                if (grid >= value) above = std::min(above, grid);
            }
            if (stored != below && stored != above) ++not_a_neighbour;
            if (column % 16 != 0) {
                sum_values += std::fabs(value);
                sum_stored += std::fabs(stored);
                sum_nearest += std::fabs(e2m1_value(e2m1_nearest(value / unit)) * unit);
                up += std::fabs(stored) > std::fabs(value);
                ++count;
            }
        }
    }
    CHECK_EQ(not_a_neighbour, (size_t) 0);
    test::note(std::format("mean |value| {:.5f}, stochastic {:.5f}, nearest {:.5f}; {:.4f} of the values rounded up (a third expected)",
                           sum_values / (double) count, sum_stored / (double) count, sum_nearest / (double) count,
                           (double) up / (double) count));
    CHECK(std::fabs(sum_stored - sum_values) / sum_values < 0.004);   // 122,880 values: the mean within 0.4 %
    CHECK(std::fabs(sum_nearest - sum_values) / sum_values > 0.05);   // nearest: 1.166 -> 1 and 2.333 -> 2
    CHECK(std::fabs((double) up / (double) count - 1.0 / 3.0) < 0.01);
}

// A weight in tiles of 16 x 16: one scale per tile from the tile's largest magnitude, the codes by rows and
// transposed stand for the same values, and those are the nearest of the tile's grid.
TEST_CASE(a_weight_is_quantized_in_tiles_and_both_layouts_hold_the_same_values) {
    DeviceFixture fixture;
    gpu::Device &device = fixture.device;
    for (auto [out_width, in_width] : {std::pair{128, 384}, std::pair{1024, 1152}}) {
        const std::vector<uint16_t> bits = spread_matrix(out_width, in_width, in_width, (uint32_t) (out_width + in_width));
        uint16_t *weight = upload(device, bits, "weight");
        uint32_t *amax_scratch = gpu::device_alloc<uint32_t>(device, 1, "amax");
        uint8_t *codes = gpu::device_alloc<uint8_t>(device, (size_t) out_width * in_width / 2, "codes");
        uint8_t *scales = gpu::device_alloc<uint8_t>(device, (size_t) out_width * in_width / 16, "scales");
        uint8_t *codes_t = gpu::device_alloc<uint8_t>(device, (size_t) out_width * in_width / 2, "codes_t");
        uint8_t *scales_t = gpu::device_alloc<uint8_t>(device, (size_t) out_width * in_width / 16, "scales_t");
        int32_t *shift_word = gpu::device_alloc<int32_t>(device, 1, "shift");
        SPC_CUDA(spc_nvfp4_quantize_weight(device.stream, weight, out_width, in_width, amax_scratch, codes, scales, codes_t,
                                           scales_t, shift_word));
        const uint32_t amax = amax_bits_of(bits, out_width, in_width, in_width);
        CHECK_EQ(download(device, amax_scratch, 1)[0], amax);
        const int shift = download(device, shift_word, 1)[0];
        CHECK_EQ(shift, spc_nvfp4_shift_of_amax_bits(amax));
        const std::vector<uint8_t> code_bytes = download(device, codes, (size_t) out_width * in_width / 2);
        const std::vector<uint8_t> scale_bytes = download(device, scales, (size_t) out_width * in_width / 16);
        const std::vector<uint8_t> code_bytes_t = download(device, codes_t, (size_t) out_width * in_width / 2);
        const std::vector<uint8_t> scale_bytes_t = download(device, scales_t, (size_t) out_width * in_width / 16);
        size_t wrong_scales = 0, wrong_codes = 0, layouts_differ = 0;
        for (int row0 = 0; row0 < out_width; row0 += 16) {
            for (int column0 = 0; column0 < in_width; column0 += 16) {
                double tile_amax = 0.0;
                for (int r = 0; r < 16; ++r)
                    for (int c = 0; c < 16; ++c) tile_amax = std::max(tile_amax, (double) std::fabs(bf16_bits_to_f32(bits[(size_t) (row0 + r) * in_width + column0 + c])));
                const float scaled = (float) tile_amax * (1.0f / 6.0f) * std::ldexp(1.0f, -shift);
                const uint32_t expected_scale = ue4m3_nearest(scaled);
                const float unit = (float) ue4m3_value(expected_scale) * std::ldexp(1.0f, shift);
                const float into_block = unit > 0.0f ? 1.0f / unit : 0.0f;
                for (int r = 0; r < 16; ++r) {
                    if (scale_bytes[(size_t) (row0 + r) * (in_width / 16) + column0 / 16] != expected_scale) ++wrong_scales;
                    for (int c = 0; c < 16; ++c) {
                        if (scale_bytes_t[(size_t) (column0 + c) * (out_width / 16) + row0 / 16] != expected_scale) ++wrong_scales;
                        const uint32_t code = nibble(code_bytes, (size_t) (row0 + r), (size_t) in_width / 2, (size_t) column0 + c);
                        const uint32_t code_t = nibble(code_bytes_t, (size_t) (column0 + c), (size_t) out_width / 2, (size_t) row0 + r);
                        if (code != code_t) ++layouts_differ;
                        const float value = bf16_bits_to_f32(bits[(size_t) (row0 + r) * in_width + column0 + c]);
                        if (e2m1_value(code) != e2m1_value(e2m1_nearest((double) (value * into_block)))) ++wrong_codes;
                    }
                }
            }
        }
        CHECK_EQ(wrong_scales, (size_t) 0);
        CHECK_EQ(wrong_codes, (size_t) 0);
        CHECK_EQ(layouts_differ, (size_t) 0);
    }
}

// The forward product and the input gradient on NVFP4 operands: out[r][n] = sum_k a[r][k] b[n][k] with every factor
// decoded as e2m1 * its block's scale, times the two tensor scales, then the epilogue (bias and ReLU with its mask,
// or the input's ReLU mask): within one bf16 step of the sum written out on the host (the tensor cores add the
// float32 terms in their own order), and the largest magnitude the kernel reports is that of its output.
TEST_CASE(the_nvfp4_products_are_the_sums_of_the_decoded_operands) {
    DeviceFixture fixture;
    gpu::Device &device = fixture.device;
    struct Shape {
        int rows, k_width, n_width;
    };
    // rows that do not fill a block of 128; a k of three stages and one of nine; n of one block and of nine
    for (Shape shape : {Shape{100, 384, 128}, Shape{300, 1152, 1152}, Shape{129, 128, 384}}) {
        const int rows = shape.rows, k_width = shape.k_width, n_width = shape.n_width;
        std::mt19937 rng((uint32_t) (rows + k_width));
        static const uint8_t scale_choices[6] = {0x30, 0x34, 0x38, 0x3C, 0x40, 0x23};  // 0.5, 0.75, 1, 1.5, 2, and 2^-3 * 1.375
        auto random_codes = [&](size_t bytes) {
            std::vector<uint8_t> codes(bytes);
            for (uint8_t &byte : codes) byte = (uint8_t) rng();
            return codes;
        };
        auto random_scales = [&](size_t bytes) {
            std::vector<uint8_t> scales(bytes);
            for (uint8_t &byte : scales) byte = scale_choices[rng() % 6];
            return scales;
        };
        const std::vector<uint8_t> a_codes = random_codes((size_t) rows * k_width / 2), b_codes = random_codes((size_t) n_width * k_width / 2);
        const std::vector<uint8_t> a_scales = random_scales((size_t) rows * k_width / 16), b_scales = random_scales((size_t) n_width * k_width / 16);
        std::vector<uint16_t> bias(n_width);
        for (int n = 0; n < n_width; ++n) bias[n] = f32_to_bf16_bits(((int) (rng() % 64) - 32) * 0.25f);
        const int64_t mask_row_bytes = spc_relu_mask_row_bits(n_width) / 8;
        std::vector<uint8_t> in_mask((size_t) spc_relu_mask_bytes(rows, n_width));
        for (uint8_t &byte : in_mask) byte = (uint8_t) rng();
        const int a_shift = -2, b_shift = -5;
        uint8_t *a = upload(device, a_codes, "a"), *b = upload(device, b_codes, "b");
        uint8_t *sa = upload(device, a_scales, "sa"), *sb = upload(device, b_scales, "sb");
        int32_t *a_shift_word = upload(device, std::vector<int32_t>{a_shift}, "a_shift");
        int32_t *b_shift_word = upload(device, std::vector<int32_t>{b_shift}, "b_shift");
        uint16_t *device_bias = upload(device, bias, "bias");
        uint8_t *device_in_mask = upload(device, in_mask, "in_mask");
        uint16_t *out = gpu::device_alloc<uint16_t>(device, (size_t) rows * n_width, "out");
        uint8_t *out_mask = gpu::device_alloc<uint8_t>(device, (size_t) spc_relu_mask_bytes(rows, n_width), "out_mask");
        uint32_t *amax = upload(device, std::vector<uint32_t>{0u}, "amax");
        // the sums on the host
        std::vector<double> sums((size_t) rows * n_width);
        std::vector<double> a_values((size_t) rows * k_width), b_values((size_t) n_width * k_width);
        for (int r = 0; r < rows; ++r)
            for (int k = 0; k < k_width; ++k)
                a_values[(size_t) r * k_width + k] = e2m1_value(nibble(a_codes, (size_t) r, (size_t) k_width / 2, (size_t) k)) *
                                                     ue4m3_value(a_scales[(size_t) r * (k_width / 16) + k / 16]);
        for (int n = 0; n < n_width; ++n)
            for (int k = 0; k < k_width; ++k)
                b_values[(size_t) n * k_width + k] = e2m1_value(nibble(b_codes, (size_t) n, (size_t) k_width / 2, (size_t) k)) *
                                                     ue4m3_value(b_scales[(size_t) n * (k_width / 16) + k / 16]);
        for (int r = 0; r < rows; ++r)
            for (int n = 0; n < n_width; ++n) {
                double sum = 0.0;
                for (int k = 0; k < k_width; ++k) sum += a_values[(size_t) r * k_width + k] * b_values[(size_t) n * k_width + k];
                sums[(size_t) r * n_width + n] = sum * std::ldexp(1.0, a_shift + b_shift);
            }
        auto steps_away = [](float got, double expected) {
            const double step = std::ldexp(1.0, std::ilogb(std::max(std::fabs(expected), 1e-30)) - 7);  // one bf16 step
            return std::fabs((double) got - expected) / step;
        };
        // forward: relu(sum + bias), its mask, its largest magnitude
        SPC_CUDA(spc_nvfp4_linear_forward_relu(device.stream, a, a_shift_word, sa, b, b_shift_word, sb, device_bias, k_width, n_width,
                                               rows, out, out_mask, amax));
        {
            const std::vector<uint16_t> got = download(device, out, (size_t) rows * n_width);
            const std::vector<uint8_t> mask = download(device, out_mask, (size_t) spc_relu_mask_bytes(rows, n_width));
            size_t outside = 0, wrong_mask = 0;
            uint32_t largest = 0;
            for (int r = 0; r < rows; ++r)
                for (int n = 0; n < n_width; ++n) {
                    const double expected = std::max(0.0, sums[(size_t) r * n_width + n] + bf16_bits_to_f32(bias[n]));
                    const float value = bf16_bits_to_f32(got[(size_t) r * n_width + n]);
                    if (steps_away(value, expected) > 1.0) ++outside;
                    const bool bit = (mask[(size_t) r * mask_row_bytes + n / 8] >> (n % 8)) & 1u;
                    if (bit != (value > 0.0f)) ++wrong_mask;
                    largest = std::max(largest, (uint32_t) got[(size_t) r * n_width + n] & 0x7FFFu);
                }
            test::note(std::format("forward {} x {} -> {}: {} values off", rows, k_width, n_width, outside));
            CHECK_EQ(outside, (size_t) 0);
            CHECK_EQ(wrong_mask, (size_t) 0);
            CHECK_EQ(download(device, amax, 1)[0], largest);
        }
        // input gradient: the sum where the mask bit is set, else 0 (its summed width is the forward's k)
        gpu::device_upload(device, amax, std::span<const uint32_t>(std::vector<uint32_t>{0u}));
        SPC_CUDA(spc_nvfp4_linear_backward_input_masked(device.stream, a, a_shift_word, sa, b, b_shift_word, sb, device_in_mask,
                                                        n_width, k_width, rows, out, amax));
        {
            const std::vector<uint16_t> got = download(device, out, (size_t) rows * n_width);
            size_t outside = 0;
            uint32_t largest = 0;
            for (int r = 0; r < rows; ++r)
                for (int n = 0; n < n_width; ++n) {
                    const bool kept = (in_mask[(size_t) r * mask_row_bytes + n / 8] >> (n % 8)) & 1u;
                    const double expected = kept ? sums[(size_t) r * n_width + n] : 0.0;
                    if (steps_away(bf16_bits_to_f32(got[(size_t) r * n_width + n]), expected) > 1.0) ++outside;
                    largest = std::max(largest, (uint32_t) got[(size_t) r * n_width + n] & 0x7FFFu);
                }
            test::note(std::format("input gradient {} x {} -> {}: {} values off", rows, k_width, n_width, outside));
            CHECK_EQ(outside, (size_t) 0);
            CHECK_EQ(download(device, amax, 1)[0], largest);
        }
    }
}

// The products that write their output as codes themselves (spc_nvfp4_linear_forward_relu_codes,
// spc_nvfp4_linear_backward_input_masked_codes, the heads' sum with its NVFP4 copy): against the same product with a
// bf16 output followed by the passes they replace. The NVFP4 values are the quantizer's (the tensor shift is the
// predicted one, 0 to 2 binades above the quantizer's, which changes the scale bytes and not the values), the FP8
// codes are the cast's at the shift the kernel reports, and a second call, whose predictions hold, writes the same.
namespace {

// The values an NVFP4 tensor stands for ([rows][columns]) from its codes, block scales and shift
std::vector<double> nvfp4_values(const std::vector<uint8_t> &codes, const std::vector<uint8_t> &scales, int shift, int rows,
                                 int columns) {
    std::vector<double> values((size_t) rows * columns);
    for (int row = 0; row < rows; ++row)
        for (int column = 0; column < columns; ++column)
            values[(size_t) row * columns + column] =
                e2m1_value(nibble(codes, (size_t) row, (size_t) columns / 2, (size_t) column)) *
                ue4m3_value(scales[(size_t) row * (columns / 16) + column / 16]) * std::ldexp(1.0, shift);
    return values;
}

// How many values of a stochastically rounded NVFP4 tensor are not one of the two grid values around their bf16 value
size_t not_neighbours(const std::vector<uint16_t> &bits, const std::vector<uint8_t> &codes, const std::vector<uint8_t> &scales,
                      int shift, int rows, int columns) {
    size_t count = 0;
    for (int row = 0; row < rows; ++row)
        for (int column = 0; column < columns; ++column) {
            const double unit = ue4m3_value(scales[(size_t) row * (columns / 16) + column / 16]) * std::ldexp(1.0, shift);
            const double value = bf16_bits_to_f32(bits[(size_t) row * columns + column]);
            const double stored = e2m1_value(nibble(codes, (size_t) row, (size_t) columns / 2, (size_t) column)) * unit;
            double below = -1e300, above = 1e300;
            for (uint32_t code = 0; code < 16; ++code) {
                const double grid = e2m1_value(code) * unit;
                if (grid <= value) below = std::max(below, grid);
                if (grid >= value) above = std::min(above, grid);
            }
            // beyond the block's largest grid value (a scale rounded down): the largest one
            if (below == -1e300) below = above;
            if (above == 1e300) above = below;
            if (stored != below && stored != above) ++count;
        }
    return count;
}

}  // namespace

TEST_CASE(the_products_that_write_nvfp4_codes_write_what_the_passes_would) {
    DeviceFixture fixture;
    gpu::Device &device = fixture.device;
    struct Shape {
        int rows, k_width, n_width;
    };
    for (Shape shape : {Shape{200, 384, 256}, Shape{300, 1152, 1024}}) {
        const int rows = shape.rows, k_width = shape.k_width, n_width = shape.n_width;
        std::mt19937 rng((uint32_t) (rows * 7 + n_width));
        static const uint8_t scale_choices[5] = {0x30, 0x34, 0x38, 0x3C, 0x40};
        auto random_bytes = [&](size_t bytes, bool scales) {
            std::vector<uint8_t> out(bytes);
            for (uint8_t &byte : out) byte = scales ? scale_choices[rng() % 5] : (uint8_t) rng();
            return out;
        };
        uint8_t *a = upload(device, random_bytes((size_t) rows * k_width / 2, false), "a");
        uint8_t *sa = upload(device, random_bytes((size_t) rows * k_width / 16, true), "sa");
        uint8_t *b = upload(device, random_bytes((size_t) n_width * k_width / 2, false), "b");
        uint8_t *sb = upload(device, random_bytes((size_t) n_width * k_width / 16, true), "sb");
        int32_t *a_shift = upload(device, std::vector<int32_t>{-3}, "a_shift"), *b_shift = upload(device, std::vector<int32_t>{-6}, "b_shift");
        std::vector<uint16_t> bias_host(n_width);
        for (int n = 0; n < n_width; ++n) bias_host[n] = f32_to_bf16_bits(((int) (rng() % 64) - 32) * 0.125f);
        uint16_t *bias = upload(device, bias_host, "bias");
        std::vector<uint8_t> in_mask_host((size_t) spc_relu_mask_bytes(rows, n_width));
        for (uint8_t &byte : in_mask_host) byte = (uint8_t) rng();
        uint8_t *in_mask = upload(device, in_mask_host, "in_mask");
        const size_t count = (size_t) rows * n_width, mask_bytes = (size_t) spc_relu_mask_bytes(rows, n_width);
        uint16_t *out = gpu::device_alloc<uint16_t>(device, count, "out");
        uint8_t *mask_reference = gpu::device_alloc<uint8_t>(device, mask_bytes, "mask_reference");
        uint8_t *mask = gpu::device_alloc<uint8_t>(device, mask_bytes, "mask");
        uint32_t *amax_reference = upload(device, std::vector<uint32_t>{0u}, "amax_reference");
        uint32_t *amax = upload(device, std::vector<uint32_t>{0u}, "amax");
        uint8_t *reference_codes = gpu::device_alloc<uint8_t>(device, count / 2, "reference_codes");
        uint8_t *reference_scales = gpu::device_alloc<uint8_t>(device, count / 16, "reference_scales");
        int32_t *reference_shift = gpu::device_alloc<int32_t>(device, 1, "reference_shift");
        uint8_t *reference_fp8 = gpu::device_alloc<uint8_t>(device, count, "reference_fp8");
        int32_t *reference_fp8_shift = gpu::device_alloc<int32_t>(device, 2, "reference_fp8_shift");
        uint8_t *codes = gpu::device_alloc<uint8_t>(device, count / 2, "codes");
        uint8_t *scales = gpu::device_alloc<uint8_t>(device, count / 16, "scales");
        uint8_t *fp8_codes = gpu::device_alloc<uint8_t>(device, count, "fp8_codes");
        const auto zero = [&](uint32_t *word) { gpu::device_upload(device, word, std::span<const uint32_t>(std::vector<uint32_t>{0u})); };

        // ---- forward: nearest, e4m3 codes beside
        SPC_CUDA(spc_nvfp4_linear_forward_relu(device.stream, a, a_shift, sa, b, b_shift, sb, bias, k_width, n_width, rows, out,
                                               mask_reference, amax_reference));
        SPC_CUDA(spc_nvfp4_quantize_bf16_rows(device.stream, out, rows, n_width, n_width, amax_reference, 0, 0u, reference_codes,
                                              reference_scales, reference_shift, SPC_FP8_E4M3, reference_fp8, reference_fp8_shift));
        const int quantizer_shift = download(device, reference_shift, 1)[0];
        const std::vector<double> expected = nvfp4_values(download(device, reference_codes, count / 2),
                                                          download(device, reference_scales, count / 16), quantizer_shift, rows, n_width);
        int32_t *nvfp4_shift = upload(device, std::vector<int32_t>{0, 0}, "nvfp4_shift");
        int32_t *fp8_shift = upload(device, std::vector<int32_t>{0, 0}, "fp8_shift");
        for (int pass = 0; pass < 2; ++pass) {  // the predictions: 0 (resolved), then the kept shifts
            zero(amax);
            SPC_CUDA(spc_nvfp4_linear_forward_relu_codes(device.stream, a, a_shift, sa, b, b_shift, sb, bias, k_width, n_width, rows,
                                                         fp8_codes, fp8_shift, codes, scales, nvfp4_shift, mask, amax));
            const int shift = download(device, nvfp4_shift, 1)[0];
            CHECK(shift >= quantizer_shift);
            CHECK(shift <= quantizer_shift + 2);
            CHECK(nvfp4_values(download(device, codes, count / 2), download(device, scales, count / 16), shift, rows, n_width) == expected);
            CHECK(download(device, fp8_codes, count) == download(device, reference_fp8, count));
            CHECK_EQ(download(device, fp8_shift, 1)[0], download(device, reference_fp8_shift, 1)[0]);
            CHECK(download(device, mask, mask_bytes) == download(device, mask_reference, mask_bytes));
            CHECK_EQ(download(device, amax, 1)[0], download(device, amax_reference, 1)[0]);
        }
        // without FP8 codes: the same NVFP4 output
        zero(amax);
        SPC_CUDA(spc_nvfp4_linear_forward_relu_codes(device.stream, a, a_shift, sa, b, b_shift, sb, bias, k_width, n_width, rows,
                                                     nullptr, nullptr, codes, scales, nvfp4_shift, mask, amax));
        CHECK(nvfp4_values(download(device, codes, count / 2), download(device, scales, count / 16), download(device, nvfp4_shift, 1)[0],
                           rows, n_width) == expected);

        // ---- input gradient (its summed width is the forward's k): stochastic, e5m2 codes with a slack of 2 beside
        zero(amax_reference);
        SPC_CUDA(spc_nvfp4_linear_backward_input_masked(device.stream, a, a_shift, sa, b, b_shift, sb, in_mask, n_width, k_width, rows,
                                                        out, amax_reference));
        const std::vector<uint16_t> gradient = download(device, out, count);
        const uint32_t gradient_amax = download(device, amax_reference, 1)[0];
        const int gradient_shift = spc_nvfp4_shift_of_amax_bits(gradient_amax);
        int32_t *gradient_nvfp4_shift = upload(device, std::vector<int32_t>{0, 0}, "gradient_nvfp4_shift");
        int32_t *gradient_fp8_shift = upload(device, std::vector<int32_t>{0, 0}, "gradient_fp8_shift");
        std::vector<std::vector<uint8_t>> code_sets;
        for (uint32_t seed : {5u, 5u, 6u}) {
            zero(amax);
            SPC_CUDA(spc_nvfp4_linear_backward_input_masked_codes(device.stream, a, a_shift, sa, b, b_shift, sb, in_mask, n_width,
                                                                  k_width, rows, SPC_FP8_E5M2, fp8_codes, gradient_fp8_shift, 2, codes,
                                                                  scales, gradient_nvfp4_shift, seed, amax));
            CHECK_EQ(download(device, amax, 1)[0], gradient_amax);
            const int shift = download(device, gradient_nvfp4_shift, 1)[0];
            CHECK(shift >= gradient_shift);
            CHECK(shift <= gradient_shift + 2);
            code_sets.push_back(download(device, codes, count / 2));
            CHECK_EQ(not_neighbours(gradient, code_sets.back(), download(device, scales, count / 16), shift, rows, n_width), (size_t) 0);
            // the e5m2 codes: the gradient rounded at the shift the kernel reports, which is 0 to 2 above the cast's
            const int fp8_shift_value = download(device, gradient_fp8_shift, 1)[0];
            const int cast_shift = reference::fp8_shift_of_amax(bf16_bits_to_f32((uint16_t) gradient_amax), SPC_FP8_E5M2);
            CHECK(fp8_shift_value >= cast_shift);
            CHECK(fp8_shift_value <= cast_shift + 2);
            const std::vector<uint8_t> fp8 = download(device, fp8_codes, count);
            size_t wrong = 0;
            for (size_t index = 0; index < count; ++index) {
                const float value = bf16_bits_to_f32(gradient[index]);
                const float stored = std::ldexp(reference::fp8_code_value(fp8[index], SPC_FP8_E5M2), fp8_shift_value);
                if (stored != reference::fp8_round(value, SPC_FP8_E5M2, fp8_shift_value)) ++wrong;
            }
            CHECK_EQ(wrong, (size_t) 0);
        }
        CHECK(code_sets[0] == code_sets[1]);
        CHECK(code_sets[0] != code_sets[2]);
    }
}

// The heads' gradient sum with its NVFP4 copy: the e5m2 codes are those of the kernel without the copy, and the NVFP4
// values are grid neighbours of the bf16 sum that the same kernel writes when asked for bf16.
TEST_CASE(the_heads_gradient_sum_writes_its_nvfp4_copy_beside_its_codes) {
    DeviceFixture fixture;
    gpu::Device &device = fixture.device;
    const int rows = 300, in_width = 256, out_a = 64, out_b = 96, stride = 160;
    std::mt19937 rng(99);
    auto random_bf16 = [&](size_t count, float magnitude) {
        std::vector<uint16_t> bits(count);
        for (uint16_t &value : bits) value = f32_to_bf16_bits(((int) (rng() % 2001) - 1000) * 0.001f * magnitude);
        return bits;
    };
    uint16_t *grad_out = upload(device, random_bf16((size_t) rows * stride, 0.01f), "grad_out");  // both heads side by side
    uint16_t *weight_a = upload(device, random_bf16((size_t) in_width * out_a, 1.0f), "weight_a");
    uint16_t *weight_b = upload(device, random_bf16((size_t) in_width * out_b, 1.0f), "weight_b");
    std::vector<uint8_t> mask_host((size_t) spc_relu_mask_bytes(rows, in_width));
    for (uint8_t &byte : mask_host) byte = (uint8_t) rng();
    uint8_t *mask = upload(device, mask_host, "mask");
    const size_t count = (size_t) rows * in_width;
    uint16_t *scratch = gpu::device_alloc<uint16_t>(device, count, "scratch");
    uint16_t *sum = gpu::device_alloc<uint16_t>(device, count, "sum");
    uint8_t *codes_reference = gpu::device_alloc<uint8_t>(device, count, "codes_reference");
    uint8_t *codes = gpu::device_alloc<uint8_t>(device, count, "codes");
    uint8_t *nvfp4_codes = gpu::device_alloc<uint8_t>(device, count / 2, "nvfp4_codes");
    uint8_t *nvfp4_scales = gpu::device_alloc<uint8_t>(device, count / 16, "nvfp4_scales");
    int32_t *shift_reference = upload(device, std::vector<int32_t>{0, 0}, "shift_reference");
    int32_t *shift = upload(device, std::vector<int32_t>{0, 0}, "shift");
    int32_t *nvfp4_shift = upload(device, std::vector<int32_t>{0, 0}, "nvfp4_shift");
    uint32_t *amax = upload(device, std::vector<uint32_t>{0u, 0u, 0u}, "amax");
    SPC_CUDA(spc_bf16_linear_backward_input_masked_sum_strided_slack(device.stream, grad_out, weight_a, out_a, grad_out + out_a,
                                                                     weight_b, out_b, stride, mask, in_width, rows, scratch, sum, 0,
                                                                     nullptr, nullptr, amax, 0));
    SPC_CUDA(spc_bf16_linear_backward_input_masked_sum_strided_slack(device.stream, grad_out, weight_a, out_a, grad_out + out_a,
                                                                     weight_b, out_b, stride, mask, in_width, rows, scratch, nullptr,
                                                                     SPC_FP8_E5M2, codes_reference, shift_reference, amax + 1, 2));
    SPC_CUDA(spc_bf16_linear_backward_input_masked_sum_strided_slack_nvfp4(
        device.stream, grad_out, weight_a, out_a, grad_out + out_a, weight_b, out_b, stride, mask, in_width, rows, scratch,
        SPC_FP8_E5M2, codes, shift, amax + 2, 2, nvfp4_codes, nvfp4_scales, nvfp4_shift, 77u));
    const std::vector<uint32_t> amax_host = download(device, amax, 3);
    CHECK_EQ(amax_host[1], amax_host[0]);
    CHECK_EQ(amax_host[2], amax_host[0]);
    CHECK(download(device, codes, count) == download(device, codes_reference, count));
    CHECK_EQ(download(device, shift, 1)[0], download(device, shift_reference, 1)[0]);
    const int own_shift = spc_nvfp4_shift_of_amax_bits(amax_host[0]), written_shift = download(device, nvfp4_shift, 1)[0];
    CHECK(written_shift >= own_shift);
    CHECK(written_shift <= own_shift + 2);
    CHECK_EQ(not_neighbours(download(device, sum, count), download(device, nvfp4_codes, count / 2),
                            download(device, nvfp4_scales, count / 16), written_shift, rows, in_width),
             (size_t) 0);
    // the NVFP4 copy needs the codes it goes beside
    CHECK(spc_bf16_linear_backward_input_masked_sum_strided_slack_nvfp4(
              device.stream, grad_out, weight_a, out_a, grad_out + out_a, weight_b, out_b, stride, mask, in_width, rows, scratch,
              SPC_FP8_E5M2, nullptr, shift, amax + 2, 2, nvfp4_codes, nvfp4_scales, nvfp4_shift, 77u) != 0);
}

// A tensor that holds an infinity or a NaN gets the shift SPC_NVFP4_SHIFT_NOT_FINITE with codes and scales of 0, and
// a product with it gives what the FP8 product gives for the same tensor, whose codes are then all NaN: the tensor
// does not turn into numbers. (A NaN scale byte alone would not do: the tensor cores multiply by it as by a number.)
TEST_CASE(a_tensor_that_is_not_finite_makes_its_products_what_the_fp8_products_make_of_it) {
    DeviceFixture fixture;
    gpu::Device &device = fixture.device;
    const int rows = 64, k_width = 128, n_width = 128;
    for (uint16_t special : {(uint16_t) 0x7F80, (uint16_t) 0xFFC0}) {  // +infinity, a NaN
        std::vector<uint16_t> bits((size_t) rows * k_width, f32_to_bf16_bits(1.0f));
        bits[(size_t) 3 * k_width + 20] = special;
        uint16_t *values = upload(device, bits, "values");
        uint32_t *amax_word = upload(device, std::vector<uint32_t>{amax_bits_of(bits, rows, k_width, k_width)}, "amax");
        uint8_t *codes = gpu::device_alloc<uint8_t>(device, (size_t) rows * k_width / 2, "codes");
        uint8_t *scales = gpu::device_alloc<uint8_t>(device, (size_t) rows * k_width / 16, "scales");
        int32_t *shift_word = gpu::device_alloc<int32_t>(device, 1, "shift");
        uint8_t *fp8_codes = gpu::device_alloc<uint8_t>(device, (size_t) rows * k_width, "fp8_codes");
        int32_t *fp8_shift = gpu::device_alloc<int32_t>(device, 2, "fp8_shift");
        SPC_CUDA(spc_nvfp4_quantize_bf16_rows(device.stream, values, rows, k_width, k_width, amax_word, 0, 0u, codes, scales,
                                              shift_word, SPC_FP8_E4M3, fp8_codes, fp8_shift));
        CHECK_EQ(download(device, shift_word, 1)[0], (int32_t) SPC_NVFP4_SHIFT_NOT_FINITE);
        CHECK_EQ(spc_nvfp4_shift_of_amax_bits(special & 0x7FFFu), (int32_t) SPC_NVFP4_SHIFT_NOT_FINITE);
        for (uint8_t byte : download(device, scales, (size_t) rows * k_width / 16)) CHECK_EQ(byte, 0);
        for (uint8_t byte : download(device, fp8_codes, (size_t) rows * k_width)) CHECK_EQ(byte, 0x7F);  // the cast's NaN codes
        // a weight of ones in both formats (e2m1 code 2 = 1.0 with unit block scales; e4m3 0x38 = 1.0)
        uint8_t *weight = upload(device, std::vector<uint8_t>((size_t) n_width * k_width / 2, 0x22), "weight");
        uint8_t *weight_scales = upload(device, std::vector<uint8_t>((size_t) n_width * k_width / 16, 0x38), "weight_scales");
        uint8_t *weight_fp8 = upload(device, std::vector<uint8_t>((size_t) n_width * k_width, 0x38), "weight_fp8");
        int32_t *weight_shift = upload(device, std::vector<int32_t>{0}, "weight_shift");
        uint16_t *bias = upload(device, std::vector<uint16_t>((size_t) n_width, f32_to_bf16_bits(0.5f)), "bias");
        uint16_t *out = gpu::device_alloc<uint16_t>(device, (size_t) rows * n_width, "out");
        uint16_t *out_fp8 = gpu::device_alloc<uint16_t>(device, (size_t) rows * n_width, "out_fp8");
        uint8_t *mask = gpu::device_alloc<uint8_t>(device, (size_t) spc_relu_mask_bytes(rows, n_width), "mask");
        uint8_t *mask_fp8 = gpu::device_alloc<uint8_t>(device, (size_t) spc_relu_mask_bytes(rows, n_width), "mask_fp8");
        uint32_t *amax = upload(device, std::vector<uint32_t>{0u, 0u}, "amax_out");
        SPC_CUDA(spc_nvfp4_linear_forward_relu(device.stream, codes, shift_word, scales, weight, weight_shift, weight_scales, bias,
                                               k_width, n_width, rows, out, mask, amax));
        SPC_CUDA(spc_fp8_linear_forward_relu(device.stream, fp8_codes, fp8_shift, weight_fp8, weight_shift, bias, k_width, n_width,
                                             rows, out_fp8, mask_fp8, amax + 1));
        CHECK(download(device, out, (size_t) rows * n_width) == download(device, out_fp8, (size_t) rows * n_width));
        CHECK(download(device, mask, (size_t) spc_relu_mask_bytes(rows, n_width)) ==
              download(device, mask_fp8, (size_t) spc_relu_mask_bytes(rows, n_width)));
        const std::vector<uint32_t> amax_out = download(device, amax, 2);
        CHECK_EQ(amax_out[0], amax_out[1]);
        test::note(std::format("special {:#06x}: the products' first output {:#06x}, reported amax {:#06x}", special,
                               download(device, out, 1)[0], amax_out[0]));
        // a weight that is not finite does the same (the weight quantizer's shift)
        uint16_t *weight_values = upload(device, std::vector<uint16_t>((size_t) n_width * k_width, special), "weight_values");
        uint32_t *weight_amax = gpu::device_alloc<uint32_t>(device, 1, "weight_amax");
        uint8_t *codes_t = gpu::device_alloc<uint8_t>(device, (size_t) n_width * k_width / 2, "codes_t");
        uint8_t *scales_t = gpu::device_alloc<uint8_t>(device, (size_t) n_width * k_width / 16, "scales_t");
        int32_t *bad_weight_shift = gpu::device_alloc<int32_t>(device, 1, "bad_weight_shift");
        SPC_CUDA(spc_nvfp4_quantize_weight(device.stream, weight_values, n_width, k_width, weight_amax, weight, weight_scales,
                                           codes_t, scales_t, bad_weight_shift));
        CHECK_EQ(download(device, bad_weight_shift, 1)[0], (int32_t) SPC_NVFP4_SHIFT_NOT_FINITE);
    }
}

TEST_CASE(the_nvfp4_entry_points_refuse_shapes_they_cannot_compute) {
    DeviceFixture fixture;
    gpu::Device &device = fixture.device;
    uint8_t *bytes = gpu::device_alloc<uint8_t>(device, 1 << 16, "bytes");
    uint16_t *words = gpu::device_alloc<uint16_t>(device, 1 << 16, "words");
    int32_t *shift = gpu::device_alloc<int32_t>(device, 2, "shift");
    uint32_t *amax = gpu::device_alloc<uint32_t>(device, 1, "amax");
    // a summed width that is no multiple of 128
    CHECK(spc_nvfp4_linear_forward_relu(device.stream, bytes, shift, bytes, bytes, shift, bytes, words, 192, 128, 16, words, nullptr,
                                        nullptr) != 0);
    CHECK(spc_nvfp4_linear_backward_input_masked(device.stream, bytes, shift, bytes, bytes, shift, bytes, bytes, 128, 64, 16, words,
                                                 nullptr) != 0);
    // missing scales or shifts
    CHECK(spc_nvfp4_linear_forward_relu(device.stream, bytes, shift, nullptr, bytes, shift, bytes, words, 128, 128, 16, words, nullptr,
                                        nullptr) != 0);
    CHECK(spc_nvfp4_linear_forward_relu(device.stream, bytes, nullptr, bytes, bytes, shift, bytes, words, 128, 128, 16, words, nullptr,
                                        nullptr) != 0);
    // scale bytes that do not start at a multiple of 8 (the kernel reads eight of a row as one word)
    CHECK(spc_nvfp4_linear_forward_relu(device.stream, bytes, shift, bytes + 4, bytes, shift, bytes, words, 128, 128, 16, words,
                                        nullptr, nullptr) != 0);
    CHECK(spc_nvfp4_linear_forward_relu(device.stream, bytes, shift, bytes, bytes, shift, bytes + 4, words, 128, 128, 16, words,
                                        nullptr, nullptr) != 0);
    CHECK(spc_nvfp4_linear_backward_input_masked(device.stream, bytes, shift, bytes + 4, bytes, shift, bytes, bytes, 128, 128, 16,
                                                 words, nullptr) != 0);
    // the quantizers: columns that are no multiple of 64, a missing output, widths that are no multiples of 16
    CHECK(spc_nvfp4_quantize_bf16_rows(device.stream, words, 4, 96, 96, amax, 0, 0u, bytes, bytes, shift, 0, nullptr, nullptr) != 0);
    CHECK(spc_nvfp4_quantize_bf16_rows(device.stream, words, 4, 64, 64, amax, 0, 0u, bytes, nullptr, shift, 0, nullptr, nullptr) != 0);
    CHECK(spc_nvfp4_quantize_bf16_rows(device.stream, words, 4, 64, 64, amax, 0, 0u, bytes, bytes, shift, 7, bytes, shift) != 0);
    CHECK(spc_nvfp4_quantize_weight(device.stream, words, 24, 64, amax, bytes, bytes, bytes, bytes, shift) != 0);
    // rows = 0: nothing to do, and the shift is still written
    CHECK(spc_nvfp4_quantize_bf16_rows(device.stream, words, 0, 64, 64, amax, 0, 0u, bytes, bytes, shift, 0, nullptr, nullptr) == 0);
    CHECK(spc_nvfp4_linear_forward_relu(device.stream, bytes, shift, bytes, bytes, shift, bytes, words, 128, 128, 0, words, nullptr,
                                        nullptr) == 0);
    SPC_CUDA(cudaStreamSynchronize(device.stream));
}
