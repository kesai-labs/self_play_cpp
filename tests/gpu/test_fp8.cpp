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
#include <cmath>
#include <limits>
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
    uint16_t *x_by_row = gpu::device_alloc<uint16_t>(device, (size_t) rows * slots * layout.feature_pad, "x_by_row");
    int32_t *counts = gpu::device_alloc<int32_t>(device, rows, "counts");
    SPC_CUDA(spc_slot_encoder_prepare_input(device.stream, &obs, rows, layout.feature_pad, x_by_block, x_by_row, counts));
    const SpcSlotInput input{
        .x_by_block = x_by_block,
        .x_by_row = x_by_row,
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
    const auto backward = [&](const uint16_t *gradient, const SpcSlotEncoderFp8Gradient *fp8_gradient) {
        gpu::device_upload(device, grads, std::vector<float>(grad_count, 0.0f));  // the call adds to the buffers
        SPC_CUDA(spc_slot_encoder_backward(device.stream, &weights, &input, rows, gradient, width, fp8_gradient, normed,
                                           argmax, &scratch, device.sm_count, &grad_buffers));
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
        const SpcSlotEncoderFp8Gradient fp8_gradient{.format = gradient_format, .amax_bits = grad_amax};
        run.grads_native_fp8 = backward(grad_pooled, &fp8_gradient);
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

}  // namespace
