// FP8 emulation (gpu_api.h, "FP8 emulation": src/gpu/kernels/fp8.cu, fp8_common.cuh and the forward encoder kernel
// with SpcSlotEncoderWeights::fp8_normed) against the host reference src/gpu/reference/fp8_reference.cpp.
//
// What is exact and what is not:
//   - the rounding of a tensor: the kernel uses the GPU's conversion instruction, the reference host arithmetic, and
//     both follow one rule (nearest value of the format at the tensor's power-of-two scale, ties to even), so the
//     results are compared bit for bit, at one scale for every bf16 value the format's range holds;
//   - the encoder's rounded activations: every stored value must be an e4m3 value at the fixed scale, and the pooled
//     output must be what the second layer gives for exactly those stored values (the kernel accumulates on tensor
//     cores, the host sequentially: a tolerance of two bf16 steps). Against the kernel without the option the
//     activations are compared by the rule "the e4m3 value of the bf16 value": the kernel rounds the float32 value
//     once, so a value near the middle of two e4m3 values may land on the other side (about 3 % do).
#include "base/float_formats.hpp"
#include "gpu/device.hpp"
#include "gpu/reference/fp8_reference.hpp"
#include "gpu/slot_encoder_layout.hpp"
#include "tests/harness/test_harness.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <print>
#include <random>
#include <string_view>
#include <thread>

namespace {

using namespace spc;

struct DeviceFixture {
    gpu::Device device;
    DeviceFixture() { gpu::device_open(device, 0); }
    ~DeviceFixture() { gpu::device_close(device); }
};

const char *format_name(int format) { return format == SPC_FP8_E4M3 ? "e4m3" : "e5m2"; }

// bf16 values (1 + m / 128) * 2^e with a random sign, e uniform in [center - spread, center + spread], and one value
// in sixteen a zero of either sign.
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

// What spc_fp8_round_bf16 should make of the tensor, by the host reference.
std::vector<uint16_t> host_rounded(const std::vector<uint16_t> &bits, int format) {
    std::vector<float> values(bits.size());
    for (size_t index = 0; index < bits.size(); ++index) values[index] = bf16_bits_to_f32(bits[index]);
    reference::fp8_round_tensor(values, format);
    std::vector<uint16_t> rounded(bits.size());
    for (size_t index = 0; index < bits.size(); ++index) {
        rounded[index] = f32_to_bf16_bits(values[index]);
        // an FP8 value at a power-of-two scale is a bf16 value: the conversion back must not round
        if (bf16_bits_to_f32(rounded[index]) != values[index] && !std::isnan(values[index])) rounded[index] = 0xFFFF;
    }
    return rounded;
}

std::vector<uint16_t> device_rounded(gpu::Device &device, const std::vector<uint16_t> &bits, int format) {
    uint16_t *values = gpu::device_alloc<uint16_t>(device, bits.size() + 8, "fp8.values");
    uint32_t *amax = gpu::device_alloc<uint32_t>(device, 1, "fp8.amax");
    gpu::device_upload(device, values, bits);
    SPC_CUDA(spc_fp8_round_bf16(device.stream, values, (int64_t) bits.size(), format, amax));
    // the kernel must not touch what lies behind the tensor (the allocation is zero-filled)
    std::vector<uint16_t> behind = gpu::device_download(device, values + bits.size(), 8);
    CHECK_ARRAY_EQ(behind, std::vector<uint16_t>(8, 0));
    return gpu::device_download(device, values, bits.size());
}

// ---- the rounding of a tensor

TEST_CASE(a_tensor_is_rounded_like_the_host_reference_at_every_size_and_range) {
    DeviceFixture fixture;
    gpu::Device &device = fixture.device;
    uint32_t seed = 100;
    for (int format : {SPC_FP8_E4M3, SPC_FP8_E5M2}) {
        // sizes around the kernel's pieces: 8 values per load, 32 per thread, 8192 per block
        for (size_t count : {size_t{1}, size_t{5}, size_t{8}, size_t{9}, size_t{31}, size_t{32}, size_t{33}, size_t{1000},
                             size_t{8191}, size_t{8192}, size_t{8193}, size_t{100003}, (size_t{1} << 20) + 5}) {
            // spread 0: one binade; 20 and 40: far more binades than e4m3 (15) and e5m2 (30) hold, so the small values
            // go through the subnormals to zero
            for (int spread : {0, 6, 20, 40}) {
                for (int center : {-30, 0, 9}) {
                    const std::vector<uint16_t> bits = random_bf16(count, center, spread, ++seed);
                    const std::vector<uint16_t> expected = host_rounded(bits, format);
                    const std::vector<uint16_t> actual = device_rounded(device, bits, format);
                    if (!CHECK_ARRAY_EQ(actual, expected)) {
                        test::note(std::format("format {}, {} values, exponents {} +- {}", format_name(format), count,
                                               center, spread));
                    }
                }
            }
        }
    }
}

TEST_CASE(every_bf16_value_of_the_formats_range_is_rounded_like_the_host_reference) {
    DeviceFixture fixture;
    gpu::Device &device = fixture.device;
    for (int format : {SPC_FP8_E4M3, SPC_FP8_E5M2}) {
        // The tensor's largest magnitude is the format's largest value, so the scale is 2^0, and the tensor holds every
        // bf16 value up to it, of both signs, the subnormals and both zeros included: every tie, every subnormal step.
        const float largest = format == SPC_FP8_E4M3 ? 448.0f : 57344.0f;
        std::vector<uint16_t> bits;
        for (uint32_t pattern = 0; pattern < 0x10000u; ++pattern) {
            const float value = bf16_bits_to_f32((uint16_t) pattern);
            if (std::isfinite(value) && std::fabs(value) <= largest) bits.push_back((uint16_t) pattern);
        }
        CHECK(bits.size() > 30000);
        const std::vector<uint16_t> expected = host_rounded(bits, format);
        const std::vector<uint16_t> actual = device_rounded(device, bits, format);
        if (!CHECK_ARRAY_EQ(actual, expected)) test::note(std::format("format {}", format_name(format)));
        // and the rule itself, on a few values whose result is known: ties go to the even mantissa, small values to
        // the subnormal steps, the smallest ones to zero with their sign
        const auto rounded = [&](float value) { return reference::fp8_round(value, format, 0); };
        if (format == SPC_FP8_E4M3) {
            CHECK_EQ(rounded(1.0625f), 1.0f);     // between 1 and 1.125: to the even mantissa 000
            CHECK_EQ(rounded(1.1875f), 1.25f);    // between 1.125 (001) and 1.25 (010)
            CHECK_EQ(rounded(-447.0f), -448.0f);
            CHECK_EQ(rounded(1000.0f), 448.0f);   // saturates
            CHECK_EQ(rounded(0x1.8p-9f), 0x1p-8f);  // 1.5 subnormal steps: a tie, to the even count 2
            CHECK_EQ(rounded(0x1p-10f), 0.0f);      // half a step: a tie, to the even count 0
            CHECK(std::signbit(rounded(-0x1p-11f)) && rounded(-0x1p-11f) == 0.0f);
        } else {
            CHECK_EQ(rounded(1.125f), 1.0f);      // between 1 and 1.25
            CHECK_EQ(rounded(1.375f), 1.5f);      // between 1.25 (01) and 1.5 (10)
            CHECK_EQ(rounded(1e9f), 57344.0f);
            CHECK_EQ(rounded(0x1.8p-16f), 0x1p-15f);
            CHECK_EQ(rounded(0x1p-17f), 0.0f);
        }
    }
}

TEST_CASE(the_scale_follows_the_largest_magnitude_and_special_tensors_stay_as_they_are) {
    DeviceFixture fixture;
    gpu::Device &device = fixture.device;
    for (int format : {SPC_FP8_E4M3, SPC_FP8_E5M2}) {
        // The largest magnitude decides the scale: around every power of two and around 1.75 times it (the top of the
        // format) the largest value itself must come out as its nearest 4- or 3-bit value, not saturated, and a
        // value 2^-20 times it must be gone (e4m3) or kept as a subnormal (e5m2).
        for (int exponent : {-100, -50, -9, -1, 0, 1, 8, 9, 15, 16, 40, 100}) {
            for (uint32_t mantissa : {0u, 1u, 0x5Fu, 0x60u, 0x61u, 0x7Fu}) {
                const uint16_t largest_bits = (uint16_t) ((uint32_t) (exponent + 127) << 7 | mantissa);
                const float largest = bf16_bits_to_f32(largest_bits);
                std::vector<uint16_t> bits = {f32_to_bf16_bits(largest * 0x1p-20f), largest_bits,
                                              f32_to_bf16_bits(-largest * 0.3f), 0, 0x8000};
                const std::vector<uint16_t> actual = device_rounded(device, bits, format);
                CHECK_ARRAY_EQ(actual, host_rounded(bits, format));
                const float rounded_largest = bf16_bits_to_f32(actual[1]);
                const float step = format == SPC_FP8_E4M3 ? 1.0f / 16.0f : 1.0f / 8.0f;  // half a mantissa step, relative
                CHECK(std::fabs(rounded_largest - largest) <= largest * step);
                const int shift = reference::fp8_shift_of_amax(largest, format);
                CHECK(reference::fp8_representable(rounded_largest, format, shift));
                // one scale lower would not hold the largest value (where the scale is not at its lower limit)
                if (shift > -100) {
                    CHECK(!reference::fp8_representable(rounded_largest, format, shift - 1) || rounded_largest < largest);
                }
            }
        }
        // rounding again changes nothing
        const std::vector<uint16_t> bits = random_bf16(50000, 0, 12, 7);
        const std::vector<uint16_t> once = device_rounded(device, bits, format);
        CHECK_ARRAY_EQ(device_rounded(device, once, format), once);
        CHECK(once != bits);
        // all zero, or with a value that is not finite: untouched
        std::vector<uint16_t> zeros(1000, 0);
        zeros[17] = 0x8000;
        CHECK_ARRAY_EQ(device_rounded(device, zeros, format), zeros);
        for (uint16_t special : {(uint16_t) 0x7F80, (uint16_t) 0xFF80, (uint16_t) 0x7FC0}) {  // +inf, -inf, NaN
            std::vector<uint16_t> with_special = random_bf16(5000, 0, 3, 8);
            with_special[4321] = special;
            CHECK_ARRAY_EQ(device_rounded(device, with_special, format), with_special);
        }
    }
    uint16_t *values = gpu::device_alloc<uint16_t>(device, 16, "fp8.values");
    uint32_t *amax = gpu::device_alloc<uint32_t>(device, 1, "fp8.amax");
    CHECK(spc_fp8_round_bf16(device.stream, values, 16, 2, amax) != 0);  // no such format
    CHECK_EQ(spc_fp8_round_bf16(device.stream, values, 0, SPC_FP8_E4M3, amax), 0);
}

// ---- the encoder's second-layer input

struct EncoderProblem {
    int width = 0, feature_count = 0, slot_count = 0, row_count = 0;
    bool rms_norm = false;
    std::vector<float> w1{}, b1{}, gamma{}, beta{}, w2{}, b2{};
    std::vector<uint16_t> observations{};  // f16 [rows][slots * features + 1], the last column the valid-slot count
    std::vector<int> valid_counts{};
};

EncoderProblem make_encoder_problem(int width, int slot_count, int row_count, bool rms_norm, uint32_t seed,
                                    int feature_count = 10) {
    EncoderProblem problem{.width = width, .feature_count = feature_count, .slot_count = slot_count, .row_count = row_count,
                           .rms_norm = rms_norm};
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    const auto fill = [&](std::vector<float> &values, size_t count, float scale, float offset) {
        values.resize(count);
        for (float &value : values) value = offset + scale * normal(rng);
    };
    const int features = problem.feature_count;
    fill(problem.w1, (size_t) width * features, std::sqrt(2.0f / (float) features), 0.0f);
    fill(problem.b1, width, 0.1f, 0.0f);
    fill(problem.gamma, width, 0.3f, 1.0f);
    fill(problem.beta, width, 0.2f, 0.0f);
    fill(problem.w2, (size_t) width * width, std::sqrt(2.0f / (float) width), 0.0f);
    fill(problem.b2, width, 0.1f, 0.0f);
    const int row_stride = slot_count * features + 1;
    problem.observations.resize((size_t) row_count * row_stride);
    problem.valid_counts.resize(row_count);
    for (int row = 0; row < row_count; ++row) {
        uint16_t *values = &problem.observations[(size_t) row * row_stride];
        // feature values over four orders of magnitude, so the normalized activations cover the e4m3 range's lower end
        for (int column = 0; column + 1 < row_stride; ++column) {
            values[column] = f32_to_f16_bits(normal(rng) * std::exp2f((float) (rng() % 14) - 10.0f));
        }
        problem.valid_counts[row] = row % 5 == 0 ? 0 : (int) (rng() % (uint32_t) (slot_count + 1));
        values[row_stride - 1] = f32_to_f16_bits((float) problem.valid_counts[row]);
    }
    return problem;
}

struct EncoderRun {
    std::vector<uint16_t> normed;        // bf16 [rows][slots][D]; with stored codes the bf16 values they stand for
    std::vector<uint8_t> normed_codes;   // the stored e4m3 codes (normed_codes runs; empty otherwise)
    std::vector<uint16_t> pooled;        // bf16 [rows][D]
    std::vector<uint8_t> argmax;         // [rows][D]
    std::vector<uint16_t> pooled_without_store;
    // the backward pass for a fixed pooled gradient (encoder_gradient): the gradients of w1, b1, gamma, beta, w2 and
    // b2, one after the other
    std::vector<float> grads;
    // with a gradient format (FP8 emulation of the gradients): the same with the gradient rounded in place at its
    // tensor's scale and the bf16 kernels (the emulation), and with the native kernels on the unrounded gradient
    std::vector<float> grads_emulated_fp8, grads_native_fp8;
    // the native backward pass with the first kernel (SPC_ENCODER_KERNELS_FIRST); grads_native_fp8 has the fastest,
    // which is the second kernel where it exists (slot_encoder_native_backward.cu)
    std::vector<float> grads_native_fp8_first;
    // native runs with stored codes: the forward pass with the first kernel (SPC_ENCODER_KERNELS_FIRST), and the ReLU
    // masks and largest pooled magnitudes of both kernels (spc_slot_encoder_forward_with_mask); pooled etc. above are
    // the fastest kernel's, the second one where it exists (slot_encoder_native_forward.cu)
    std::vector<uint16_t> pooled_first, pooled_without_store_first;
    std::vector<uint8_t> argmax_first, normed_codes_first, mask, mask_first;
    uint32_t pooled_amax = 0, pooled_amax_first = 0;
};

// The pooled gradient every run's backward pass gets: bf16 [rows][D], seeded by the problem's shape.
std::vector<uint16_t> encoder_gradient(const EncoderProblem &problem) {
    std::mt19937 rng((uint32_t) (problem.row_count * 1000 + problem.width));
    std::normal_distribution<float> normal(0.0f, 0.01f);
    std::vector<uint16_t> bits((size_t) problem.row_count * problem.width);
    for (uint16_t &value : bits) value = f32_to_bf16_bits(normal(rng));
    return bits;
}

// fp8_mode: SpcSlotEncoderWeights::fp8_normed (0 bf16, 1 emulated, 2 native). fp8_w2: the second layer's weight
// rounded to e4m3 as the policy's refresh does with the emulation, in both layouts (mode 2 always reads it so: its
// codes and scale). normed_codes (mode 2): the activations are stored as codes (SpcSlotEncoderWeights::normed_codes).
// gradient_format (mode 2, or -1): also the two backward passes of EncoderRun::grads_emulated_fp8 / _native_fp8.
EncoderRun run_encoder(gpu::Device &device, const EncoderProblem &problem, int fp8_mode, bool fp8_w2 = false,
                       bool normed_codes = false, int gradient_format = -1) {
    const int width = problem.width, rows = problem.row_count, slots = problem.slot_count;
    const gpu::SlotEncoderHostLayout layout = gpu::slot_encoder_host_layout(
        width, problem.feature_count, problem.w1.data(), problem.b1.data(), problem.w2.data(), problem.b2.data());
    const auto upload = [&]<class Element>(const std::vector<Element> &host, const char *name) {
        Element *pointer = gpu::device_alloc<Element>(device, host.size(), name);
        gpu::device_upload(device, pointer, host);
        return pointer;
    };
    uint16_t *w2_chunked = upload(layout.w2_chunked, "w2_chunked");
    uint16_t *w2 = upload(layout.w2, "w2");
    uint8_t *w2_fp8_chunked = gpu::device_alloc<uint8_t>(device, layout.w2_chunked.size(), "w2_fp8_chunked");
    uint8_t *w2t_fp8_chunked = gpu::device_alloc<uint8_t>(device, layout.w2_chunked.size(), "w2t_fp8_chunked");
    int32_t *w2_fp8_shift = gpu::device_alloc<int32_t>(device, 1, "w2_fp8_shift");
    uint32_t *amax = gpu::device_alloc<uint32_t>(device, 1, "amax");
    // the order of policy_refresh_weights: the codes from the unrounded weight (and the backward kernel's copy of
    // them), then the rounding of both bf16 layouts
    SPC_CUDA(spc_fp8_cast_bf16(device.stream, w2_chunked, (int64_t) layout.w2_chunked.size(), SPC_FP8_E4M3, w2_fp8_chunked,
                               w2_fp8_shift, amax));
    SPC_CUDA(spc_fp8_transpose_chunked_codes(device.stream, w2_fp8_chunked, width, w2t_fp8_chunked));
    if (fp8_w2 || fp8_mode == 2) {
        SPC_CUDA(spc_fp8_round_bf16(device.stream, w2_chunked, (int64_t) layout.w2_chunked.size(), SPC_FP8_E4M3, amax));
        SPC_CUDA(spc_fp8_round_bf16(device.stream, w2, (int64_t) layout.w2.size(), SPC_FP8_E4M3, amax));
    }
    const SpcSlotEncoderWeights weights{
        .width = width,
        .feature_pad = layout.feature_pad,
        .norm = problem.rms_norm ? SPC_ENCODER_NORM_RMS : SPC_ENCODER_NORM_LAYER,
        .relu_pooled = 1,
        .w1_padded = upload(layout.w1_padded, "w1_padded"),
        .b1 = upload(layout.b1, "b1"),
        .gamma = upload(problem.gamma, "gamma"),
        .beta = problem.rms_norm ? nullptr : upload(problem.beta, "beta"),
        .w2 = w2,
        .w2_chunked = w2_chunked,
        .b2 = upload(layout.b2, "b2"),
        .fp8_normed = fp8_mode,
        .w2_fp8_chunked = w2_fp8_chunked,
        .w2_fp8_shift = w2_fp8_shift,
        .w2t_fp8_chunked = w2t_fp8_chunked,
        .normed_codes = normed_codes ? 1 : 0,
        .w2_mx_scales = nullptr,
        .w2t_mx_scales = nullptr,
        .kernel = SPC_ENCODER_KERNELS_FASTEST,
    };
    const int row_stride = slots * problem.feature_count + 1;
    const SpcObsBlock obs{
        .rows = upload(problem.observations, "observations"),
        .rows_f32 = nullptr,
        .row_index = nullptr,
        .row_stride = row_stride,
        .column_offset = 0,
        .slot_count = slots,
        .raw_feature_count = problem.feature_count,
        .feature_count = problem.feature_count,
        .one_hot_type_count = 0,
        .one_hot_state_count = 0,
        .count_column = row_stride - 1,
    };
    uint16_t *x_by_block = gpu::device_alloc<uint16_t>(
        device, (size_t) spc_slot_input_block_rows(rows) * slots * layout.feature_pad, "x_by_block");
    int32_t *counts = gpu::device_alloc<int32_t>(device, rows, "counts");
    SPC_CUDA(spc_slot_encoder_prepare_input(device.stream, &obs, rows, layout.feature_pad, x_by_block, counts));
    const SpcSlotInput input{
        .x_by_block = x_by_block,
        .counts = counts,
        .slot_count = slots,
        .feature_count = problem.feature_count,
        .feature_pad = layout.feature_pad,
    };
    const size_t normed_count = (size_t) rows * slots * width;
    uint16_t *pooled = gpu::device_alloc<uint16_t>(device, (size_t) rows * width, "pooled");
    uint16_t *pooled_without_store = gpu::device_alloc<uint16_t>(device, (size_t) rows * width, "pooled_without_store");
    uint8_t *normed = gpu::device_alloc<uint8_t>(device, normed_count * (normed_codes ? 1 : 2), "normed");
    uint8_t *argmax = gpu::device_alloc<uint8_t>(device, (size_t) rows * width, "argmax");
    SPC_CUDA(spc_slot_encoder_forward(device.stream, &weights, &input, rows, pooled, width, normed, argmax));
    SPC_CUDA(spc_slot_encoder_forward(device.stream, &weights, &input, rows, pooled_without_store, width, nullptr, nullptr));
    EncoderRun run;
    run.pooled = gpu::device_download(device, pooled, (size_t) rows * width);
    run.argmax = gpu::device_download(device, argmax, (size_t) rows * width);
    run.pooled_without_store = gpu::device_download(device, pooled_without_store, (size_t) rows * width);
    if (normed_codes) {
        // codes are stored by the native kernel only: refused with the emulation, before anything is written
        SpcSlotEncoderWeights emulated = weights;
        emulated.fp8_normed = 1;
        CHECK_EQ(spc_slot_encoder_forward(device.stream, &emulated, &input, rows, pooled, width, normed, argmax),
                 (int) cudaErrorInvalidValue);
        run.normed_codes = gpu::device_download(device, normed, normed_count);
        run.normed.resize(normed_count);
        for (size_t index = 0; index < normed_count; ++index) {
            run.normed[index] = f32_to_bf16_bits(
                std::ldexp(reference::fp8_code_value(run.normed_codes[index], SPC_FP8_E4M3), SPC_FP8_NORMED_SHIFT));
        }
    } else {
        run.normed = gpu::device_download(device, reinterpret_cast<const uint16_t *>(normed), normed_count);
    }
    if (fp8_mode == 2 && normed_codes) {
        SpcSlotEncoderWeights first = weights;
        first.kernel = SPC_ENCODER_KERNELS_FIRST;
        uint16_t *pooled_first = gpu::device_alloc<uint16_t>(device, (size_t) rows * width, "pooled_first");
        uint16_t *pooled_without_store_first = gpu::device_alloc<uint16_t>(device, (size_t) rows * width, "pooled_ws_first");
        uint8_t *normed_first = gpu::device_alloc<uint8_t>(device, normed_count, "normed_first");
        uint8_t *argmax_first = gpu::device_alloc<uint8_t>(device, (size_t) rows * width, "argmax_first");
        SPC_CUDA(spc_slot_encoder_forward(device.stream, &first, &input, rows, pooled_first, width, normed_first, argmax_first));
        SPC_CUDA(spc_slot_encoder_forward(device.stream, &first, &input, rows, pooled_without_store_first, width, nullptr,
                                          nullptr));
        run.pooled_first = gpu::device_download(device, pooled_first, (size_t) rows * width);
        run.pooled_without_store_first = gpu::device_download(device, pooled_without_store_first, (size_t) rows * width);
        run.normed_codes_first = gpu::device_download(device, normed_first, normed_count);
        run.argmax_first = gpu::device_download(device, argmax_first, (size_t) rows * width);
        // the ReLU mask and the largest pooled magnitude, both kernels (into scratch outputs)
        const int64_t mask_row_bytes = width / 8;
        uint8_t *mask = gpu::device_alloc<uint8_t>(device, (size_t) rows * mask_row_bytes, "mask");
        uint32_t *pooled_amax = gpu::device_alloc<uint32_t>(device, 1, "pooled_amax");
        const size_t pooled_count = (size_t) rows * width;
        uint8_t *codes = gpu::device_alloc<uint8_t>(device, pooled_count, "pooled_codes");
        uint8_t *cast_codes = gpu::device_alloc<uint8_t>(device, pooled_count, "pooled_cast_codes");
        int32_t *shifts = gpu::device_alloc<int32_t>(device, 3, "pooled_shifts");  // a pair, and the cast's
        for (int kernel : {SPC_ENCODER_KERNELS_FASTEST, SPC_ENCODER_KERNELS_FIRST}) {
            SpcSlotEncoderWeights with_kernel = weights;
            with_kernel.kernel = kernel;
            gpu::device_upload(device, pooled_amax, std::vector<uint32_t>(1, 0u));
            SPC_CUDA(spc_slot_encoder_forward_with_mask(device.stream, &with_kernel, &input, rows, pooled_first, width,
                                                        normed_first, argmax_first, mask, mask_row_bytes, pooled_amax,
                                                        nullptr));
            const bool fastest = kernel == SPC_ENCODER_KERNELS_FASTEST;
            (fastest ? run.mask : run.mask_first) = gpu::device_download(device, mask, (size_t) rows * mask_row_bytes);
            (fastest ? run.pooled_amax : run.pooled_amax_first) = gpu::device_download(device, pooled_amax, 1)[0];
            // the pooled values' codes written by the kernel at a predicted scale (SpcPooledCodes) and resolved
            // (spc_fp8_resolve_codes_bf16): the cast's codes of the pooled values for a right prediction (then the
            // kernel's own codes) and for wrong ones (then the cast's), and the right shift
            SPC_CUDA(spc_fp8_cast_bf16_with_amax(device.stream, pooled_first, (int64_t) pooled_count, SPC_FP8_E4M3,
                                                 pooled_amax, cast_codes, shifts + 2));
            const std::vector<uint8_t> expected_codes = gpu::device_download(device, cast_codes, pooled_count);
            const int32_t right = gpu::device_download(device, shifts + 2, 1)[0];
            for (int32_t prediction : {right, right + 1, right - 5}) {
                gpu::device_upload(device, shifts, std::vector<int32_t>{777, prediction});
                gpu::device_upload(device, pooled_amax, std::vector<uint32_t>(1, 0u));
                gpu::device_upload(device, codes, std::vector<uint8_t>(pooled_count, 0xAAu));
                const SpcPooledCodes pooled_codes{codes, width, shifts, nullptr, nullptr, nullptr};
                SPC_CUDA(spc_slot_encoder_forward_with_mask(device.stream, &with_kernel, &input, rows, pooled_first,
                                                            width, normed_first, argmax_first, mask, mask_row_bytes,
                                                            pooled_amax, &pooled_codes));
                SPC_CUDA(spc_fp8_resolve_codes_bf16(device.stream, pooled_first, (int64_t) pooled_count, SPC_FP8_E4M3,
                                                    pooled_amax, codes, shifts));
                CHECK_ARRAY_EQ(gpu::device_download(device, codes, pooled_count), expected_codes);
                CHECK_EQ(gpu::device_download(device, shifts, 1)[0], right);
            }
            // The same with the pooled values' NVFP4 codes beside the FP8 codes, and alone (SpcPooledCodes::nvfp4_codes;
            // widths of 64 values and more: the quantizer's tiles): after the resolving pass they stand for the values
            // of spc_nvfp4_quantize_bf16_rows on the pooled values, for a right prediction (the kernel's own codes), one
            // that is a binade or two too large (kept: other scale bytes, the same values) and wrong ones (the pass's).
            if (width % 64 == 0) {
                uint8_t *nvfp4_codes = gpu::device_alloc<uint8_t>(device, pooled_count / 2, "pooled_nvfp4_codes");
                uint8_t *nvfp4_scales = gpu::device_alloc<uint8_t>(device, pooled_count / 16, "pooled_nvfp4_scales");
                uint8_t *quantizer_codes = gpu::device_alloc<uint8_t>(device, pooled_count / 2, "quantizer_codes");
                uint8_t *quantizer_scales = gpu::device_alloc<uint8_t>(device, pooled_count / 16, "quantizer_scales");
                int32_t *nvfp4_shifts = gpu::device_alloc<int32_t>(device, 3, "pooled_nvfp4_shifts");
                SPC_CUDA(spc_nvfp4_quantize_bf16_rows(device.stream, pooled_first, rows, width, width, pooled_amax, 0, 0u,
                                                      quantizer_codes, quantizer_scales, nvfp4_shifts + 2, 0, nullptr, nullptr));
                const int32_t own = gpu::device_download(device, nvfp4_shifts + 2, 1)[0];
                // the value every code stands for, as a float: e2m1 times its block's ue4m3 scale times 2^shift
                const auto values_of = [&](const uint8_t *device_codes, const uint8_t *device_scales, int32_t shift) {
                    const std::vector<uint8_t> code_bytes = gpu::device_download(device, device_codes, pooled_count / 2);
                    const std::vector<uint8_t> scale_bytes = gpu::device_download(device, device_scales, pooled_count / 16);
                    static const float magnitudes[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
                    std::vector<float> values(pooled_count);
                    for (size_t index = 0; index < pooled_count; ++index) {
                        const uint32_t code = (code_bytes[index / 2] >> (4 * (index & 1))) & 15u;
                        const uint32_t scale = scale_bytes[index / 16];
                        const int exponent = (scale >> 3) & 15, mantissa = scale & 7;
                        const float unit = exponent == 0 ? std::ldexp(mantissa / 8.0f, -6) : std::ldexp(1.0f + mantissa / 8.0f, exponent - 7);
                        values[index] = std::ldexp(magnitudes[code & 7u] * unit, shift);
                    }
                    return values;
                };
                const std::vector<float> expected_values = values_of(quantizer_codes, quantizer_scales, own);
                for (bool with_fp8_codes : {true, false}) {
                    for (int32_t prediction : {own, own + 1, own + 2, own + 3, own - 4}) {
                        gpu::device_upload(device, nvfp4_shifts, std::vector<int32_t>{777, prediction});
                        gpu::device_upload(device, shifts, std::vector<int32_t>{777, right});
                        gpu::device_upload(device, pooled_amax, std::vector<uint32_t>(1, 0u));
                        gpu::device_upload(device, nvfp4_codes, std::vector<uint8_t>(pooled_count / 2, 0xAAu));
                        const SpcPooledCodes pooled_codes{with_fp8_codes ? codes : nullptr, width, shifts, nvfp4_codes, nvfp4_scales,
                                                          nvfp4_shifts};
                        SPC_CUDA(spc_slot_encoder_forward_with_mask(device.stream, &with_kernel, &input, rows, pooled_first,
                                                                    width, normed_first, argmax_first, mask, mask_row_bytes,
                                                                    pooled_amax, &pooled_codes));
                        SPC_CUDA(spc_nvfp4_resolve_codes_bf16(device.stream, pooled_first, rows, width, width, pooled_amax,
                                                              nvfp4_codes, nvfp4_scales, nvfp4_shifts));
                        const int32_t resolved = gpu::device_download(device, nvfp4_shifts, 1)[0];
                        const bool kept = prediction >= own && prediction <= own + 2;
                        CHECK_EQ(resolved, kept ? prediction : own + 1);
                        CHECK_ARRAY_EQ(values_of(nvfp4_codes, nvfp4_scales, resolved), expected_values);
                        if (with_fp8_codes) {
                            SPC_CUDA(spc_fp8_resolve_codes_bf16(device.stream, pooled_first, (int64_t) pooled_count, SPC_FP8_E4M3,
                                                                pooled_amax, codes, shifts));
                            CHECK_ARRAY_EQ(gpu::device_download(device, codes, pooled_count), expected_codes);
                        }
                    }
                }
            }
        }
    }

    // the backward pass for the fixed pooled gradient: every gradient, the second layer's from the stored activations
    const SpcSlotEncoderScratchSizes sizes = spc_slot_encoder_backward_scratch_sizes(rows, slots, device.sm_count);
    const SpcSlotEncoderScratch scratch{
        .w1_partial = gpu::device_alloc<float>(device, (size_t) sizes.block_capacity * width * layout.feature_pad, "w1_partial"),
        .vec_partial = gpu::device_alloc<float>(device, (size_t) 4 * sizes.block_capacity * width, "vec_partial"),
        .w2_partial = gpu::device_alloc<float>(device, (size_t) sizes.w2_block_capacity * width * width, "w2_partial"),
        .block_capacity = sizes.block_capacity,
        .w2_block_capacity = sizes.w2_block_capacity,
    };
    const size_t w1_count = (size_t) width * problem.feature_count, w2_count = (size_t) width * width;
    const size_t grad_count = w1_count + 4 * (size_t) width + w2_count;
    float *grads = gpu::device_alloc<float>(device, grad_count, "grads");
    const SpcSlotEncoderGrads grad_buffers{
        .w1 = grads,
        .b1 = grads + w1_count,
        .gamma = grads + w1_count + width,
        .beta = grads + w1_count + 2 * width,
        .w2 = grads + w1_count + 3 * width,
        .b2 = grads + w1_count + 3 * width + w2_count,
    };
    const auto backward = [&](const uint16_t *gradient, const SpcSlotEncoderFp8Gradient *fp8_gradient,
                              int kernel = SPC_ENCODER_KERNELS_FASTEST) {
        gpu::device_upload(device, grads, std::vector<float>(grad_count, 0.0f));  // the call adds to the buffers
        SpcSlotEncoderWeights with_kernel = weights;
        with_kernel.kernel = kernel;
        SPC_CUDA(spc_slot_encoder_backward(device.stream, &with_kernel, &input, rows, gradient, width, fp8_gradient,
                                           normed, argmax, &scratch, device.sm_count, &grad_buffers));
        return gpu::device_download(device, grads, grad_count);
    };
    const std::vector<uint16_t> gradient = encoder_gradient(problem);
    const uint16_t *grad_pooled = upload(gradient, "grad_pooled");
    run.grads = backward(grad_pooled, nullptr);
    if (gradient_format >= 0) {
        // the emulation rounds the tensor in place (and leaves its largest magnitude in grad_amax); the native kernels
        // get the unrounded tensor and that largest magnitude
        uint16_t *rounded = upload(gradient, "rounded_gradient");
        uint32_t *grad_amax = gpu::device_alloc<uint32_t>(device, 1, "grad_amax");
        SPC_CUDA(spc_fp8_round_bf16(device.stream, rounded, (int64_t) gradient.size(), gradient_format, grad_amax));
        run.grads_emulated_fp8 = backward(rounded, nullptr);
        const SpcSlotEncoderFp8Gradient fp8_gradient{.format = gradient_format, .amax_bits = grad_amax, .block_scaling = 0};
        run.grads_native_fp8 = backward(grad_pooled, &fp8_gradient);
        run.grads_native_fp8_first = backward(grad_pooled, &fp8_gradient, SPC_ENCODER_KERNELS_FIRST);
    }
    return run;
}

// relu(max over the valid slots of bf16(normed @ W2^T + b2)) for the given stored activations, summed sequentially.
std::vector<float> host_pooled(const EncoderProblem &problem, const std::vector<uint16_t> &normed) {
    const int width = problem.width, slots = problem.slot_count;
    std::vector<float> w2(problem.w2.size()), b2(width);
    for (size_t index = 0; index < w2.size(); ++index) w2[index] = round_to_bf16(problem.w2[index]);
    for (int out = 0; out < width; ++out) b2[out] = round_to_bf16(problem.b2[out]);
    std::vector<float> pooled((size_t) problem.row_count * width, 0.0f);
    std::vector<float> activation(width);
    for (int row = 0; row < problem.row_count; ++row) {
        for (int out = 0; out < width; ++out) {
            if (problem.valid_counts[row] > 0) pooled[(size_t) row * width + out] = -std::numeric_limits<float>::infinity();
        }
        for (int slot = 0; slot < problem.valid_counts[row]; ++slot) {
            for (int in = 0; in < width; ++in) {
                activation[in] = bf16_bits_to_f32(normed[((size_t) row * slots + slot) * width + in]);
            }
            for (int out = 0; out < width; ++out) {
                float sum = 0.0f;
                for (int in = 0; in < width; ++in) sum += activation[in] * w2[(size_t) out * width + in];
                float &best = pooled[(size_t) row * width + out];
                best = std::max(best, round_to_bf16(sum + b2[out]));
            }
        }
        for (int out = 0; out < width; ++out) {
            float &value = pooled[(size_t) row * width + out];
            if (value < 0.0f) value = 0.0f;
        }
    }
    return pooled;
}

TEST_CASE(the_encoder_rounds_its_second_layer_input_to_e4m3_and_multiplies_what_it_stores) {
    DeviceFixture fixture;
    gpu::Device &device = fixture.device;
    uint32_t seed = 40;
    for (int width : {64, 128, 256}) {
        for (bool rms_norm : {false, true}) {
            // 150 rows: two full blocks of 64 and a part of a third
            const EncoderProblem problem = make_encoder_problem(width, 6, 150, rms_norm, ++seed);
            const EncoderRun bf16 = run_encoder(device, problem, 0);
            const EncoderRun fp8 = run_encoder(device, problem, 1);
            // the kernel without stored activations gives the same pooled values bit for bit, with the option too
            CHECK_ARRAY_EQ(bf16.pooled_without_store, bf16.pooled);
            CHECK_ARRAY_EQ(fp8.pooled_without_store, fp8.pooled);

            // every stored activation is an e4m3 value at the fixed scale, and it is the e4m3 value of the kernel's
            // bf16 activation, or (a float32 value near the middle of two e4m3 values) its neighbour
            size_t not_representable = 0, positive = 0, like_the_rounded_bf16 = 0, too_far = 0, changed = 0, below_normal = 0;
            for (size_t index = 0; index < fp8.normed.size(); ++index) {
                const float value = bf16_bits_to_f32(fp8.normed[index]);
                const float plain = bf16_bits_to_f32(bf16.normed[index]);
                if (!reference::fp8_representable(value, SPC_FP8_E4M3, SPC_FP8_NORMED_SHIFT)) ++not_representable;
                if (plain == 0.0f) {
                    CHECK(fp8.normed[index] == bf16.normed[index]);  // what the ReLU cut stays zero
                    continue;
                }
                ++positive;
                if (value == reference::fp8_round(plain, SPC_FP8_E4M3, SPC_FP8_NORMED_SHIFT)) ++like_the_rounded_bf16;
                // half an e4m3 step is at most 1/16 of the value (2^-13 for the subnormals), half a bf16 step 1/256
                if (std::fabs(value - plain) > std::fabs(plain) * (1.0f / 16.0f + 1.0f / 128.0f) + 0x1p-13f) ++too_far;
                if (fp8.normed[index] != bf16.normed[index]) ++changed;
                if (plain > 0.0f && plain < 0x1p-9f) ++below_normal;
            }
            CHECK_EQ(not_representable, size_t{0});
            CHECK_EQ(too_far, size_t{0});
            // A float32 value within half a bf16 step of the middle of two e4m3 values (one value in sixteen) is
            // rounded to bf16 onto that middle, and from there to the even neighbour, which is the other one half of
            // the time: about 3 % of the positive values differ. None would if the kernel rounded the bf16 value.
            CHECK(like_the_rounded_bf16 * 1000 >= positive * 950);
            CHECK(like_the_rounded_bf16 * 1000 <= positive * 985);
            CHECK(changed * 10 >= positive * 8);  // the option does something: bf16 has 16 times the values
            CHECK(below_normal > 0);                  // the problem reaches the format's subnormals

            // the second layer multiplied exactly the stored activations
            const std::vector<float> expected_pooled = host_pooled(problem, fp8.normed);
            std::vector<float> actual_pooled(fp8.pooled.size());
            for (size_t index = 0; index < actual_pooled.size(); ++index) actual_pooled[index] = bf16_bits_to_f32(fp8.pooled[index]);
            CHECK_ARRAY_NEAR(actual_pooled, expected_pooled, (test::Tolerance{.abs = 1e-4, .rel = 1.0 / 64.0}));
            // ... which the bf16 activations do not give: the pooled values of the two runs differ
            CHECK(fp8.pooled != bf16.pooled);
            test::note(std::format("width {}, {}: {} of {} positive activations changed, {} equal the e4m3 value of the "
                                   "bf16 activation, {} below the smallest normal value",
                                   width, rms_norm ? "RMSNorm" : "LayerNorm", changed, positive, like_the_rounded_bf16,
                                   below_normal));
        }
    }
}

// Native FP8 (fp8_normed 2): the second-layer product on the FP8 tensor cores from the e4m3 codes of the values the
// emulation multiplies (normed at the fixed scale, W2 rounded at its tensor's scale). The stored activations must be
// the emulation's bit for bit, as bf16 values or as their codes (normed_codes); the pooled values may differ only by
// the order of the float32 sums (one m16n8k32 product where the emulation does two m16n8k16). The backward pass
// from stored codes gives the emulation's gradients bit for bit.
TEST_CASE(the_native_encoder_forward_multiplies_the_emulations_values_on_the_fp8_tensor_cores) {
    DeviceFixture fixture;
    gpu::Device &device = fixture.device;
    uint32_t seed = 70;
    struct Shape {
        int width, feature_count;
    };
    for (Shape shape : {Shape{64, 10}, Shape{64, 20}, Shape{128, 10}, Shape{128, 20}, Shape{256, 10}}) {
        for (bool rms_norm : {false, true}) {
            const EncoderProblem problem = make_encoder_problem(shape.width, 6, 150, rms_norm, ++seed, shape.feature_count);
            const EncoderRun emulated = run_encoder(device, problem, 1, true);
            const EncoderRun native = run_encoder(device, problem, 2, true);
            const EncoderRun native_codes = run_encoder(device, problem, 2, true, true);
            CHECK_ARRAY_EQ(native.normed, emulated.normed);
            CHECK_ARRAY_EQ(native.pooled_without_store, native.pooled);
            // stored as codes: the same values, the same forward results, the emulation's gradients bit for bit
            CHECK_ARRAY_EQ(native_codes.normed, emulated.normed);
            CHECK_ARRAY_EQ(native_codes.pooled, native.pooled);
            CHECK_ARRAY_EQ(native_codes.argmax, native.argmax);
            CHECK_ARRAY_EQ(native_codes.pooled_without_store, native.pooled);
            // (the gradients of the emulation itself may go to other slots where an arg-max differs, see below)
            CHECK_ARRAY_EQ(native_codes.grads, native.grads);
            size_t nonzero_gradients = 0;
            for (float value : native.grads) nonzero_gradients += value != 0.0f;
            CHECK(nonzero_gradients * 2 >= native.grads.size());  // the comparison has something to compare
            std::vector<float> native_pooled(native.pooled.size()), emulated_pooled(emulated.pooled.size());
            size_t equal = 0, argmax_equal = 0;
            for (size_t index = 0; index < native.pooled.size(); ++index) {
                native_pooled[index] = bf16_bits_to_f32(native.pooled[index]);
                emulated_pooled[index] = bf16_bits_to_f32(emulated.pooled[index]);
                equal += native.pooled[index] == emulated.pooled[index];
                argmax_equal += native.argmax[index] == emulated.argmax[index];
            }
            CHECK_ARRAY_NEAR(native_pooled, emulated_pooled, (test::Tolerance{.abs = 1e-4, .rel = 1.0 / 128.0}));
            CHECK(equal * 10 >= native.pooled.size() * 9);
            CHECK(argmax_equal * 10 >= native.argmax.size() * 9);
            // ... and the emulation with the unrounded W2 is another function: the rounding of W2 matters
            CHECK(run_encoder(device, problem, 1, false).pooled != emulated.pooled);
            test::note(std::format("width {}, {} features, {}: pooled values equal to the emulation's {:.2f} %, arg-max "
                                   "slots {:.2f} %",
                                   shape.width, shape.feature_count, rms_norm ? "RMSNorm" : "LayerNorm",
                                   100.0 * (double) equal / (double) native.pooled.size(),
                                   100.0 * (double) argmax_equal / (double) native.argmax.size()));
        }
    }
}

// The native backward pass (SpcSlotEncoderFp8Gradient): the pooled gradient rounded at load and the input-gradient
// product on the FP8 tensor cores give, for the same forward pass, the gradients the emulation gives (the gradient
// rounded in place at the tensor's scale, then the bf16 kernels), bit for bit, in both gradient formats.
TEST_CASE(the_native_encoder_backward_gives_the_emulations_gradients_bit_for_bit) {
    DeviceFixture fixture;
    gpu::Device &device = fixture.device;
    uint32_t seed = 90;
    struct Shape {
        int width, feature_count;
    };
    for (Shape shape : {Shape{64, 10}, Shape{64, 20}, Shape{128, 10}, Shape{128, 20}, Shape{256, 10}}) {
        for (bool rms_norm : {false, true}) {
            const EncoderProblem problem = make_encoder_problem(shape.width, 6, 150, rms_norm, ++seed, shape.feature_count);
            for (int format : {SPC_FP8_E5M2, SPC_FP8_E4M3}) {
                const EncoderRun run = run_encoder(device, problem, 2, true, true, format);
                CHECK_ARRAY_EQ(run.grads_native_fp8, run.grads_emulated_fp8);
                CHECK(run.grads_emulated_fp8 != run.grads);  // the rounding of the gradient changes the result
                size_t nonzero = 0;
                for (float value : run.grads_native_fp8) nonzero += value != 0.0f;
                CHECK(nonzero * 2 >= run.grads_native_fp8.size());
            }
        }
    }
}

// The second native forward kernel (slot_encoder_native_forward.cu: width 256, RMSNorm, native FP8 with codes or nothing
// stored) against the first (SpcSlotEncoderWeights::kernel = SPC_ENCODER_KERNELS_FIRST): the same operations in the
// same order, so the pooled values (with and without stored activations), the arg-max slots, the stored codes, the
// ReLU mask and the largest pooled magnitude are the same bits. Slot counts from 1 up, batch rows that are not a
// multiple of the kernel's 16 (and blocks whose groups get different numbers of work items, or none), a fifth of the
// batch rows without valid slots.
TEST_CASE(the_second_native_encoder_forward_kernel_gives_the_first_kernels_results_bit_for_bit) {
    DeviceFixture fixture;
    gpu::Device &device = fixture.device;
    uint32_t seed = 130;
    for (int slots : {1, 6, 20, 35}) {
        for (int rows : {150, 1000}) {
            const EncoderProblem problem = make_encoder_problem(256, slots, rows, true, ++seed, 10);
            const EncoderRun run = run_encoder(device, problem, 2, true, true);
            CHECK_ARRAY_EQ(run.pooled, run.pooled_first);
            CHECK_ARRAY_EQ(run.pooled_without_store, run.pooled_without_store_first);
            CHECK_ARRAY_EQ(run.argmax, run.argmax_first);
            CHECK_ARRAY_EQ(run.normed_codes, run.normed_codes_first);
            CHECK_ARRAY_EQ(run.mask, run.mask_first);
            CHECK_EQ(run.pooled_amax, run.pooled_amax_first);
            size_t nonzero = 0;
            for (uint16_t value : run.pooled) nonzero += (value & 0x7FFFu) != 0u;
            // the comparison compares something (with one slot 60 % of the batch rows have none valid)
            CHECK(nonzero * 8 >= run.pooled.size());
        }
    }
}

// Sets every batch row's valid-slot count, and the observation column that holds it.
void set_valid_counts(EncoderProblem &problem, const std::vector<int> &counts) {
    const int row_stride = problem.slot_count * problem.feature_count + 1;
    for (int row = 0; row < problem.row_count; ++row) {
        problem.valid_counts[row] = counts[row];
        problem.observations[(size_t) row * row_stride + row_stride - 1] = f32_to_f16_bits((float) counts[row]);
    }
}

// The second native backward kernel (slot_encoder_native_backward.cu: width 256, RMSNorm, 16 slots or more) against the
// first (SpcSlotEncoderWeights::kernel = SPC_ENCODER_KERNELS_FIRST) on the same forward pass. Their per-value
// steps are the same; they sum the weight gradients in other orders.
//   (1) A single batch row with valid slots, whose rows lie within 8 rows of one tile: every gradient sum then has
//       the same terms in an arrangement where the order cannot change the result, so both kernels give the same
//       bits. This checks the routing of the pooled gradient, the products, the norm and the first layer's gradient
//       value by value.
//   (2) Dense problems: the weight gradients agree to float32 rounding (the ones rounded to bf16 within one bf16
//       step, nearly all of them equal), and the second layer's, which the shared W2 kernel computes, is the same.
TEST_CASE(the_second_native_encoder_backward_kernel_agrees_with_the_first) {
    DeviceFixture fixture;
    gpu::Device &device = fixture.device;
    uint32_t seed = 110;
    const int width = 256, features = 10;
    const size_t w1_count = (size_t) width * features, w2_count = (size_t) width * width;
    // the parts of EncoderRun::grads
    struct Part {
        const char *name;
        size_t begin, count;
        bool bf16;  // rounded to bf16 by the reduction
    };
    const Part parts[] = {
        {"w1", 0, w1_count, true},
        {"b1", w1_count, (size_t) width, true},
        {"gamma", w1_count + width, (size_t) width, false},
        {"b2", w1_count + 3 * (size_t) width + w2_count, (size_t) width, true},
    };
    const size_t w2_begin = w1_count + 3 * (size_t) width;
    for (int slots : {16, 20, 35}) {
        for (int pick : {0, 1}) {
            // (1) five valid slots of one batch row, at most 3 rows into a tile of 32: the first batch row, or one
            // further on whose tile has an odd index
            EncoderProblem problem = make_encoder_problem(width, slots, 200, true, ++seed, features);
            int batch_row = 0;
            if (pick == 1) {
                batch_row = 100;
                while ((batch_row * slots) % 32 > 3 || (batch_row * slots / 32) % 2 == 0) ++batch_row;
            }
            std::vector<int> counts(problem.row_count, 0);
            counts[batch_row] = 5;
            set_valid_counts(problem, counts);
            for (int format : {SPC_FP8_E5M2, SPC_FP8_E4M3}) {
                const EncoderRun run = run_encoder(device, problem, 2, true, true, format);
                CHECK_ARRAY_EQ(run.grads_native_fp8, run.grads_native_fp8_first);
                size_t nonzero_b1 = 0;
                for (size_t index = 0; index < (size_t) width; ++index) nonzero_b1 += run.grads_native_fp8[w1_count + index] != 0.0f;
                CHECK(nonzero_b1 * 10 >= (size_t) width * 9);  // the comparison compares something
            }
        }
        for (int rows : {150, 1000}) {
            // (2) the problem's random valid counts (a fifth of the batch rows without any)
            const EncoderProblem problem = make_encoder_problem(width, slots, rows, true, ++seed, features);
            for (int format : {SPC_FP8_E5M2, SPC_FP8_E4M3}) {
                const EncoderRun run = run_encoder(device, problem, 2, true, true, format);
                const std::vector<float> &second = run.grads_native_fp8, &first = run.grads_native_fp8_first;
                CHECK(std::equal(second.begin() + (std::ptrdiff_t) w2_begin,
                                 second.begin() + (std::ptrdiff_t) (w2_begin + w2_count), first.begin() + (std::ptrdiff_t) w2_begin));
                for (const Part &part : parts) {
                    const std::vector<float> a(second.begin() + (std::ptrdiff_t) part.begin,
                                               second.begin() + (std::ptrdiff_t) (part.begin + part.count));
                    const std::vector<float> b(first.begin() + (std::ptrdiff_t) part.begin,
                                               first.begin() + (std::ptrdiff_t) (part.begin + part.count));
                    double largest = 0.0;
                    size_t equal = 0;
                    for (size_t index = 0; index < b.size(); ++index) {
                        largest = std::max(largest, (double) std::fabs(b[index]));
                        equal += a[index] == b[index];
                    }
                    CHECK(largest > 0.0);
                    // float32 sums of a few thousand terms in two orders: far below 1e-4 of the largest sum; a bf16
                    // rounding may then go the other way (one step, 2^-8 of the value)
                    CHECK_ARRAY_NEAR(a, b, (test::Tolerance{.abs = 1e-4 * largest, .rel = part.bf16 ? 1.0 / 128.0 : 1e-5}));
                    if (part.bf16) CHECK(equal * 100 >= b.size() * 95);
                    test::note(std::format("{} slots, {} rows, {}: {} equal in {:.2f} % of the values", slots, rows,
                                           format == SPC_FP8_E5M2 ? "e5m2" : "e4m3", part.name,
                                           100.0 * (double) equal / (double) b.size()));
                }
            }
        }
    }
}

// ---- per-block scaling (fp8_normed 3)

// A host value of codes by rows or columns with their scale bytes.
float block_value(uint8_t code, uint8_t scale_byte) {
    return std::ldexp(reference::fp8_code_value(code, SPC_FP8_E4M3), (int) scale_byte - 127);
}

struct MxEncoderRun {
    std::vector<uint16_t> pooled;          // bf16 [rows][D]
    std::vector<uint8_t> argmax;           // [rows][D]
    std::vector<float> normed;             // the stored codes' values [rows][slots][D]
    std::vector<uint8_t> normed_scales;    // [rows * slots][stride]
    std::vector<float> w2_rows;            // W2 [out][in] by rows (blocks of inputs): what the forward multiplies
    std::vector<float> grads_block, grads_bf16;  // the backward passes (EncoderRun::grads' order), see run_encoder_mx
};

// The encoder with per-block scaling: W2 quantized both ways as policy_refresh_weights does, the forward pass with
// stored codes and block scales, then two backward passes for the gradient rounded by rows (spc_mx_round_bf16_rows):
// grads_block with the block-scaled kernels, grads_bf16 with the bf16 kernels on the same block values (W2 = its
// values by columns, normed = the stored codes' values as bf16).
MxEncoderRun run_encoder_mx(gpu::Device &device, const EncoderProblem &problem, int gradient_format) {
    const int width = problem.width, rows = problem.row_count, slots = problem.slot_count;
    const gpu::SlotEncoderHostLayout layout = gpu::slot_encoder_host_layout(
        width, problem.feature_count, problem.w1.data(), problem.b1.data(), problem.w2.data(), problem.b2.data());
    const auto upload = [&]<class Element>(const std::vector<Element> &host, const char *name) {
        Element *pointer = gpu::device_alloc<Element>(device, host.size(), name);
        gpu::device_upload(device, pointer, host);
        return pointer;
    };
    const int stride = spc_mx_scale_stride(width);
    const size_t weight_count = (size_t) width * width;
    uint16_t *w2 = upload(layout.w2, "w2");
    uint8_t *row_codes = gpu::device_alloc<uint8_t>(device, weight_count, "w2_row_codes");
    uint8_t *column_codes = gpu::device_alloc<uint8_t>(device, weight_count, "w2_column_codes");
    uint8_t *w2_mx_scales = gpu::device_alloc<uint8_t>(device, (size_t) width * stride, "w2_mx_scales");
    uint8_t *w2t_mx_scales = gpu::device_alloc<uint8_t>(device, (size_t) width * stride, "w2t_mx_scales");
    uint8_t *w2_fp8_chunked = gpu::device_alloc<uint8_t>(device, weight_count, "w2_fp8_chunked");
    uint8_t *column_chunked = gpu::device_alloc<uint8_t>(device, weight_count, "w2_column_chunked");
    uint8_t *w2t_fp8_chunked = gpu::device_alloc<uint8_t>(device, weight_count, "w2t_fp8_chunked");
    SPC_CUDA(spc_mx_quantize_bf16(device.stream, w2, width, width, width, SPC_FP8_E4M3, row_codes, w2_mx_scales,
                                  column_codes, w2t_mx_scales));
    SPC_CUDA(spc_fp8_chunk_codes(device.stream, row_codes, width, w2_fp8_chunked));
    SPC_CUDA(spc_fp8_chunk_codes(device.stream, column_codes, width, column_chunked));
    SPC_CUDA(spc_fp8_transpose_chunked_codes(device.stream, column_chunked, width, w2t_fp8_chunked));
    MxEncoderRun run;
    // W2's values both ways (the column scales are by input: [in][stride], block = out / 32)
    const std::vector<uint8_t> host_rows = gpu::device_download(device, row_codes, weight_count);
    const std::vector<uint8_t> host_columns = gpu::device_download(device, column_codes, weight_count);
    const std::vector<uint8_t> row_scales = gpu::device_download(device, w2_mx_scales, (size_t) width * stride);
    const std::vector<uint8_t> column_scales = gpu::device_download(device, w2t_mx_scales, (size_t) width * stride);
    run.w2_rows.resize(weight_count);
    std::vector<uint16_t> w2_columns_bf16(weight_count);
    for (int o = 0; o < width; ++o)
        for (int i = 0; i < width; ++i) {
            const size_t index = (size_t) o * width + i;
            run.w2_rows[index] = block_value(host_rows[index], row_scales[(size_t) o * stride + i / 32]);
            w2_columns_bf16[index] = f32_to_bf16_bits(block_value(host_columns[index], column_scales[(size_t) i * stride + o / 32]));
        }
    SpcSlotEncoderWeights weights{
        .width = width,
        .feature_pad = layout.feature_pad,
        .norm = problem.rms_norm ? SPC_ENCODER_NORM_RMS : SPC_ENCODER_NORM_LAYER,
        .relu_pooled = 1,
        .w1_padded = upload(layout.w1_padded, "w1_padded"),
        .b1 = upload(layout.b1, "b1"),
        .gamma = upload(problem.gamma, "gamma"),
        .beta = problem.rms_norm ? nullptr : upload(problem.beta, "beta"),
        .w2 = upload(w2_columns_bf16, "w2_columns"),  // the bf16 backward multiplies W2's values by columns
        .w2_chunked = upload(layout.w2_chunked, "w2_chunked"),
        .b2 = upload(layout.b2, "b2"),
        .fp8_normed = 3,
        .w2_fp8_chunked = w2_fp8_chunked,
        .w2_fp8_shift = nullptr,
        .w2t_fp8_chunked = w2t_fp8_chunked,
        .normed_codes = 2,
        .w2_mx_scales = w2_mx_scales,
        .w2t_mx_scales = w2t_mx_scales,
        .kernel = SPC_ENCODER_KERNELS_FASTEST,
    };
    const int row_stride = slots * problem.feature_count + 1;
    const SpcObsBlock obs{
        .rows = upload(problem.observations, "observations"),
        .rows_f32 = nullptr,
        .row_index = nullptr,
        .row_stride = row_stride,
        .column_offset = 0,
        .slot_count = slots,
        .raw_feature_count = problem.feature_count,
        .feature_count = problem.feature_count,
        .one_hot_type_count = 0,
        .one_hot_state_count = 0,
        .count_column = row_stride - 1,
    };
    uint16_t *x_by_block = gpu::device_alloc<uint16_t>(
        device, (size_t) spc_slot_input_block_rows(rows) * slots * layout.feature_pad, "x_by_block");
    int32_t *counts = gpu::device_alloc<int32_t>(device, rows, "counts");
    SPC_CUDA(spc_slot_encoder_prepare_input(device.stream, &obs, rows, layout.feature_pad, x_by_block, counts));
    const SpcSlotInput input{
        .x_by_block = x_by_block,
        .counts = counts,
        .slot_count = slots,
        .feature_count = problem.feature_count,
        .feature_pad = layout.feature_pad,
    };
    const size_t normed_count = (size_t) rows * slots * width;
    uint16_t *pooled = gpu::device_alloc<uint16_t>(device, (size_t) rows * width, "pooled");
    uint16_t *pooled_without_store = gpu::device_alloc<uint16_t>(device, (size_t) rows * width, "pooled_without_store");
    uint8_t *normed = gpu::device_alloc<uint8_t>(device, normed_count + (size_t) rows * slots * stride, "normed");
    uint8_t *argmax = gpu::device_alloc<uint8_t>(device, (size_t) rows * width, "argmax");
    SPC_CUDA(spc_slot_encoder_forward(device.stream, &weights, &input, rows, pooled, width, normed, argmax));
    SPC_CUDA(spc_slot_encoder_forward(device.stream, &weights, &input, rows, pooled_without_store, width, nullptr, nullptr));
    run.pooled = gpu::device_download(device, pooled, (size_t) rows * width);
    CHECK(gpu::device_download(device, pooled_without_store, (size_t) rows * width) == run.pooled);
    run.argmax = gpu::device_download(device, argmax, (size_t) rows * width);
    const std::vector<uint8_t> stored = gpu::device_download(device, normed, normed_count + (size_t) rows * slots * stride);
    run.normed_scales.assign(stored.begin() + (ptrdiff_t) normed_count, stored.end());
    run.normed.resize(normed_count);
    std::vector<uint16_t> normed_bf16(normed_count);
    for (size_t index = 0; index < normed_count; ++index) {
        const size_t row = index / width;
        run.normed[index] = block_value(stored[index], run.normed_scales[row * stride + (index % width) / 32]);
        normed_bf16[index] = f32_to_bf16_bits(run.normed[index]);
    }

    // the backward passes: the gradient rounded by rows, then the block-scaled kernels and the bf16 ones
    const SpcSlotEncoderScratchSizes sizes = spc_slot_encoder_backward_scratch_sizes(rows, slots, device.sm_count);
    const SpcSlotEncoderScratch scratch{
        .w1_partial = gpu::device_alloc<float>(device, (size_t) sizes.block_capacity * width * layout.feature_pad, "w1_partial"),
        .vec_partial = gpu::device_alloc<float>(device, (size_t) 4 * sizes.block_capacity * width, "vec_partial"),
        .w2_partial = gpu::device_alloc<float>(device, (size_t) sizes.w2_block_capacity * width * width, "w2_partial"),
        .block_capacity = sizes.block_capacity,
        .w2_block_capacity = sizes.w2_block_capacity,
    };
    const size_t w1_count = (size_t) width * problem.feature_count;
    const size_t grad_count = w1_count + 4 * (size_t) width + weight_count;
    float *grads = gpu::device_alloc<float>(device, grad_count, "grads");
    const SpcSlotEncoderGrads grad_buffers{
        .w1 = grads,
        .b1 = grads + w1_count,
        .gamma = grads + w1_count + width,
        .beta = grads + w1_count + 2 * width,
        .w2 = grads + w1_count + 3 * width,
        .b2 = grads + w1_count + 3 * width + weight_count,
    };
    uint16_t *gradient = upload(encoder_gradient(problem), "grad_pooled");
    SPC_CUDA(spc_mx_round_bf16_rows(device.stream, gradient, rows, width, width, gradient_format));
    const auto backward = [&](const SpcSlotEncoderWeights &with, const SpcSlotEncoderFp8Gradient *fp8_gradient,
                              const void *stored_normed) {
        gpu::device_upload(device, grads, std::vector<float>(grad_count, 0.0f));
        SPC_CUDA(spc_slot_encoder_backward(device.stream, &with, &input, rows, gradient, width, fp8_gradient, stored_normed,
                                           argmax, &scratch, device.sm_count, &grad_buffers));
        return gpu::device_download(device, grads, grad_count);
    };
    const SpcSlotEncoderFp8Gradient block_gradient{.format = gradient_format, .amax_bits = nullptr, .block_scaling = 1};
    run.grads_block = backward(weights, &block_gradient, normed);
    SpcSlotEncoderWeights plain = weights;
    plain.fp8_normed = 0;
    plain.normed_codes = 0;
    run.grads_bf16 = backward(plain, nullptr, upload(normed_bf16, "normed_bf16"));
    return run;
}

// Per-block scaling in the encoder (fp8_normed 3, normed_codes 2, SpcSlotEncoderFp8Gradient::block_scaling):
//   - every stored block is the rule applied to the block: its largest code sits in the format's top binade (the
//     block scale is the smallest that holds the block's float32 values), and the pooled outputs are relu(max over
//     the slots of the stored values times W2's values by rows), a host sum, within the float32 sums' error;
//   - the block-scaled backward pass gives what the bf16 kernels give on the same block values: the second layer's
//     weight gradient bit for bit (the W2 kernel decodes the same numbers), the others up to the order of GEMM3's
//     float32 sums.
TEST_CASE(the_block_scaled_encoder_multiplies_its_block_values) {
    DeviceFixture fixture;
    gpu::Device &device = fixture.device;
    uint32_t seed = 110;
    struct Shape {
        int width, feature_count;
    };
    for (Shape shape : {Shape{64, 10}, Shape{128, 20}, Shape{256, 10}}) {
        for (bool rms_norm : {false, true}) {
            const EncoderProblem problem = make_encoder_problem(shape.width, 6, 150, rms_norm, ++seed, shape.feature_count);
            for (int format : {SPC_FP8_E5M2, SPC_FP8_E4M3}) {
                const MxEncoderRun run = run_encoder_mx(device, problem, format);
                const int width = problem.width, stride = spc_mx_scale_stride(width);
                // a block's largest value is in [448, 896) * 2^-9 * 2^shift... i.e. its largest code has the format's top
                // exponent or the block saturates: the scale is the smallest that holds the block
                size_t blocks = 0, too_coarse = 0;
                for (size_t row = 0; row < run.normed.size() / width; ++row) {
                    for (int block = 0; block < width / 32; ++block) {
                        float largest = 0.0f;
                        for (int index = 0; index < 32; ++index) largest = std::max(largest, run.normed[row * width + block * 32 + index]);
                        if (largest == 0.0f) continue;
                        ++blocks;
                        const int shift = (int) run.normed_scales[row * stride + block] - 127;
                        too_coarse += largest < std::ldexp(224.0f, shift);  // half of 448: a smaller scale would hold it
                    }
                }
                CHECK(blocks > 0);
                CHECK_EQ(too_coarse, size_t{0});
                // the pooled outputs: the second layer on exactly the stored values and W2's row values
                std::vector<float> expected((size_t) problem.row_count * width, 0.0f);
                for (int r = 0; r < problem.row_count; ++r) {
                    for (int o = 0; o < width; ++o) {
                        float best = -std::numeric_limits<float>::infinity();
                        for (int s = 0; s < problem.valid_counts[r]; ++s) {
                            double sum = 0.0;
                            for (int i = 0; i < width; ++i) {
                                sum += (double) run.normed[((size_t) r * problem.slot_count + s) * width + i] *
                                       run.w2_rows[(size_t) o * width + i];
                            }
                            best = std::max(best, round_to_bf16((float) sum + round_to_bf16(problem.b2[o])));
                        }
                        expected[(size_t) r * width + o] = problem.valid_counts[r] > 0 ? std::max(best, 0.0f) : 0.0f;
                    }
                }
                std::vector<float> actual(run.pooled.size());
                for (size_t index = 0; index < actual.size(); ++index) actual[index] = bf16_bits_to_f32(run.pooled[index]);
                CHECK_ARRAY_NEAR(actual, expected, (test::Tolerance{.abs = 1e-4, .rel = 1.0 / 64.0}));
                // the backward pass against the bf16 kernels on the same values
                const size_t w2_first = (size_t) width * problem.feature_count + 4 * (size_t) width;
                const size_t w2_count = (size_t) width * width;
                size_t w2_equal = 0, equal = 0;
                double dot = 0.0, norm_block = 0.0, norm_bf16 = 0.0;
                for (size_t index = 0; index < run.grads_block.size(); ++index) {
                    const bool same = std::bit_cast<uint32_t>(run.grads_block[index]) == std::bit_cast<uint32_t>(run.grads_bf16[index]);
                    equal += same;
                    if (index >= w2_first && index < w2_first + w2_count) w2_equal += same;
                    dot += (double) run.grads_block[index] * run.grads_bf16[index];
                    norm_block += (double) run.grads_block[index] * run.grads_block[index];
                    norm_bf16 += (double) run.grads_bf16[index] * run.grads_bf16[index];
                }
                const double cosine = dot / std::sqrt(norm_block * norm_bf16);
                test::note(std::format("width {}, {}, {}: {} blocks; gradients equal to the bf16 kernels' {:.2f} % "
                                       "(second layer's weights {} of {}), cosine {:.9f}",
                                       width, rms_norm ? "RMSNorm" : "LayerNorm", format_name(format), blocks,
                                       100.0 * (double) equal / (double) run.grads_block.size(), w2_equal, w2_count, cosine));
                CHECK_EQ(w2_equal, w2_count);
                CHECK(cosine >= 0.99999);
                CHECK(equal * 10 >= run.grads_block.size() * 8);
            }
        }
    }
}

// The second native backward kernel packs the valid slots of its batch rows into tiles from a queue of batch rows
// that every warp group refills as it goes (slot_encoder_native_backward.cu, refill_batch_buf). The comparison above
// gives a group a handful of batch rows, which never reaches a refill. Here every group gets several hundred, with
// valid-slot counts that move the queue in its different ways: rows about as full as the lanes' (a refill every
// hundred tiles or so, at most three batch rows per tile), rows with one to three valid slots between empty ones
// (more than eight batch rows per tile, a refill every few tiles), and long runs of empty rows (refills that scan
// several times before they find a row). The first kernel is the reference, as above.
//
// The fault this follows (2026-12-02, QueueState in the kernel's file) was a race in the refill decision: it needs a
// warp that arrives late at one tile of a refill cycle, which a test cannot force, and it never showed on the
// development machine in 17,000 launches of this kind. What a test can hold on to: every path the decision takes
// gives the first kernel's gradients, and repeated launches end and give the same bits. A warp group out of step
// with its barriers leaves the kernel running for good: a launch that has not ended after a minute fails the test
// and ends the process, because nothing else stops such a kernel.
TEST_CASE(the_second_native_encoder_backward_kernel_refills_its_row_queue) {
    DeviceFixture fixture;
    gpu::Device &device = fixture.device;
    const int width = 256, features = 10, slots = 16;
    const int rows_per_group = 600;
    const int rows = device.sm_count * 2 * rows_per_group + 37;  // the kernel has one block of two groups per SM
    EncoderProblem problem = make_encoder_problem(width, slots, rows, true, 2026, features);
    const gpu::SlotEncoderHostLayout layout = gpu::slot_encoder_host_layout(
        width, features, problem.w1.data(), problem.b1.data(), problem.w2.data(), problem.b2.data());
    const auto upload = [&]<class Element>(const std::vector<Element> &host, const char *name) {
        Element *pointer = gpu::device_alloc<Element>(device, host.size(), name);
        gpu::device_upload(device, pointer, host);
        return pointer;
    };
    // the weights as run_encoder prepares them for the native kernels (the order of policy_refresh_weights)
    uint16_t *w2_chunked = upload(layout.w2_chunked, "w2_chunked");
    uint16_t *w2 = upload(layout.w2, "w2");
    uint8_t *w2_fp8_chunked = gpu::device_alloc<uint8_t>(device, layout.w2_chunked.size(), "w2_fp8_chunked");
    uint8_t *w2t_fp8_chunked = gpu::device_alloc<uint8_t>(device, layout.w2_chunked.size(), "w2t_fp8_chunked");
    int32_t *w2_fp8_shift = gpu::device_alloc<int32_t>(device, 1, "w2_fp8_shift");
    uint32_t *amax = gpu::device_alloc<uint32_t>(device, 1, "amax");
    SPC_CUDA(spc_fp8_cast_bf16(device.stream, w2_chunked, (int64_t) layout.w2_chunked.size(), SPC_FP8_E4M3,
                               w2_fp8_chunked, w2_fp8_shift, amax));
    SPC_CUDA(spc_fp8_transpose_chunked_codes(device.stream, w2_fp8_chunked, width, w2t_fp8_chunked));
    SPC_CUDA(spc_fp8_round_bf16(device.stream, w2_chunked, (int64_t) layout.w2_chunked.size(), SPC_FP8_E4M3, amax));
    SPC_CUDA(spc_fp8_round_bf16(device.stream, w2, (int64_t) layout.w2.size(), SPC_FP8_E4M3, amax));
    SpcSlotEncoderWeights weights{
        .width = width,
        .feature_pad = layout.feature_pad,
        .norm = SPC_ENCODER_NORM_RMS,
        .relu_pooled = 1,
        .w1_padded = upload(layout.w1_padded, "w1_padded"),
        .b1 = upload(layout.b1, "b1"),
        .gamma = upload(problem.gamma, "gamma"),
        .beta = nullptr,
        .w2 = w2,
        .w2_chunked = w2_chunked,
        .b2 = upload(layout.b2, "b2"),
        .fp8_normed = 2,
        .w2_fp8_chunked = w2_fp8_chunked,
        .w2_fp8_shift = w2_fp8_shift,
        .w2t_fp8_chunked = w2t_fp8_chunked,
        .normed_codes = 1,
        .w2_mx_scales = nullptr,
        .w2t_mx_scales = nullptr,
        .kernel = SPC_ENCODER_KERNELS_FASTEST,
    };
    const int row_stride = slots * features + 1;
    uint16_t *observations = gpu::device_alloc<uint16_t>(device, problem.observations.size(), "observations");
    const SpcObsBlock obs{
        .rows = observations,
        .rows_f32 = nullptr,
        .row_index = nullptr,
        .row_stride = row_stride,
        .column_offset = 0,
        .slot_count = slots,
        .raw_feature_count = features,
        .feature_count = features,
        .one_hot_type_count = 0,
        .one_hot_state_count = 0,
        .count_column = row_stride - 1,
    };
    uint16_t *x_by_block = gpu::device_alloc<uint16_t>(
        device, (size_t) spc_slot_input_block_rows(rows) * slots * layout.feature_pad, "x_by_block");
    int32_t *counts = gpu::device_alloc<int32_t>(device, rows, "counts");
    const SpcSlotInput input{
        .x_by_block = x_by_block,
        .counts = counts,
        .slot_count = slots,
        .feature_count = features,
        .feature_pad = layout.feature_pad,
    };
    // the forward pass's outputs that the backward pass reads: the arg-max slots (and, unused here, the codes)
    uint16_t *pooled = gpu::device_alloc<uint16_t>(device, (size_t) rows * width, "pooled");
    uint8_t *normed = gpu::device_alloc<uint8_t>(device, (size_t) rows * slots * width, "normed");
    uint8_t *argmax = gpu::device_alloc<uint8_t>(device, (size_t) rows * width, "argmax");
    const std::vector<uint16_t> gradient = encoder_gradient(problem);
    const uint16_t *grad_pooled = upload(gradient, "grad_pooled");
    uint16_t *rounded = upload(gradient, "rounded_gradient");
    uint32_t *grad_amax = gpu::device_alloc<uint32_t>(device, 1, "grad_amax");
    SPC_CUDA(spc_fp8_round_bf16(device.stream, rounded, (int64_t) gradient.size(), SPC_FP8_E5M2, grad_amax));
    const SpcSlotEncoderFp8Gradient fp8_gradient{.format = SPC_FP8_E5M2, .amax_bits = grad_amax, .block_scaling = 0};
    const SpcSlotEncoderScratchSizes sizes = spc_slot_encoder_backward_scratch_sizes(rows, slots, device.sm_count);
    const SpcSlotEncoderScratch scratch{
        .w1_partial = gpu::device_alloc<float>(device, (size_t) sizes.block_capacity * width * layout.feature_pad,
                                               "w1_partial"),
        .vec_partial = gpu::device_alloc<float>(device, (size_t) 4 * sizes.block_capacity * width, "vec_partial"),
        .w2_partial = gpu::device_alloc<float>(device, 16, "w2_partial"),  // the second layer's kernel does not run
        .block_capacity = sizes.block_capacity,
        .w2_block_capacity = sizes.w2_block_capacity,
    };
    // the gradients of w1, b1, gamma and b2 (the main kernel's; w2's come from a kernel of their own)
    const size_t w1_count = (size_t) width * features, grad_count = w1_count + 3 * (size_t) width;
    float *grads = gpu::device_alloc<float>(device, grad_count, "grads");
    const SpcSlotEncoderGrads grad_buffers{
        .w1 = grads,
        .b1 = grads + w1_count,
        .gamma = grads + w1_count + width,
        .beta = nullptr,
        .w2 = nullptr,
        .b2 = grads + w1_count + 2 * width,
    };
    const auto main_gradients = [&](int kernel) {
        gpu::device_upload(device, grads, std::vector<float>(grad_count, 0.0f));  // the reduction adds to the buffers
        weights.kernel = kernel;
        int32_t blocks = 0;
        SPC_CUDA(spc_slot_encoder_backward_main(device.stream, &weights, &input, rows, grad_pooled, width,
                                                &fp8_gradient, argmax, &scratch, device.sm_count, &blocks));
        const auto launched = std::chrono::steady_clock::now();
        while (cudaStreamQuery(device.stream) == cudaErrorNotReady) {
            if (std::chrono::steady_clock::now() - launched > std::chrono::seconds(60)) {
                std::println(stderr, "the encoder's backward kernel ({} blocks, kernel option {}) has not ended after "
                                     "60 s: a warp group is out of step with its barriers",
                             blocks, kernel);
                std::fflush(stderr);
                std::_Exit(3);
            }
            std::this_thread::sleep_for(std::chrono::microseconds(200));
        }
        SPC_CUDA(spc_slot_encoder_backward_reduce(device.stream, &weights, &input, &scratch, blocks, 0, &grad_buffers));
        return gpu::device_download(device, grads, grad_count);
    };
    struct Part {
        const char *name;
        size_t begin, count;
        bool bf16;  // rounded to bf16 by the reduction
    };
    const Part parts[] = {
        {"w1", 0, w1_count, true},
        {"b1", w1_count, (size_t) width, true},
        {"gamma", w1_count + width, (size_t) width, false},
        {"b2", w1_count + 2 * (size_t) width, (size_t) width, true},
    };
    std::mt19937 rng(7);
    std::vector<int> valid(rows);
    for (const char *pattern : {"full rows", "few valid slots", "runs of empty rows"}) {
        const std::string_view name = pattern;
        for (int row = 0; row < rows; ++row) {
            const uint32_t draw = rng();
            if (name == "full rows") {
                valid[row] = slots / 2 + (int) (draw % (uint32_t) (slots / 2 + 1));
            } else if (name == "few valid slots") {
                valid[row] = draw % 5u < 3u ? 0 : 1 + (int) ((draw >> 8) % 3u);
            } else {
                valid[row] = row % 340 < 300 ? 0 : (int) (draw % (uint32_t) (slots + 1));
            }
        }
        set_valid_counts(problem, valid);
        gpu::device_upload(device, observations, problem.observations);
        SPC_CUDA(spc_slot_encoder_prepare_input(device.stream, &obs, rows, layout.feature_pad, x_by_block, counts));
        weights.kernel = SPC_ENCODER_KERNELS_FASTEST;
        SPC_CUDA(spc_slot_encoder_forward(device.stream, &weights, &input, rows, pooled, width, normed, argmax));
        const std::vector<float> second = main_gradients(SPC_ENCODER_KERNELS_FASTEST);
        const std::vector<float> first = main_gradients(SPC_ENCODER_KERNELS_FIRST);
        for (const Part &part : parts) {
            const std::vector<float> a(second.begin() + (std::ptrdiff_t) part.begin,
                                       second.begin() + (std::ptrdiff_t) (part.begin + part.count));
            const std::vector<float> b(first.begin() + (std::ptrdiff_t) part.begin,
                                       first.begin() + (std::ptrdiff_t) (part.begin + part.count));
            double largest = 0.0;
            size_t equal = 0;
            for (size_t index = 0; index < b.size(); ++index) {
                largest = std::max(largest, (double) std::fabs(b[index]));
                equal += a[index] == b[index];
            }
            CHECK(largest > 0.0);
            // float32 sums in two orders, as in the comparison above
            CHECK_ARRAY_NEAR(a, b, (test::Tolerance{.abs = 1e-4 * largest, .rel = part.bf16 ? 1.0 / 128.0 : 1e-5}));
            test::note(std::format("{}, {} rows: {} equal in {:.2f} % of the values", pattern, rows, part.name,
                                   100.0 * (double) equal / (double) b.size()));
        }
        // every launch ends, with the same bits
        for (int launch = 0; launch < 25; ++launch) CHECK_ARRAY_EQ(main_gradients(SPC_ENCODER_KERNELS_FASTEST), second);
    }
}

}  // namespace
