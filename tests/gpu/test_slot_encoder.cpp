// Fused slot encoder kernels (src/gpu/kernels/slot_encoder.cu) against the plain C++ reference
// (src/gpu/reference/slot_encoder_reference.cpp) on random inputs and on the edge cases of the batch layout.
//
// The kernels accumulate on tensor cores, the reference sequentially in float32, so values are compared with a
// tolerance (in bfloat16 steps for rounded outputs); the two kernel paths (with and without stored activations)
// must agree bit for bit. The options of the second network design (RMSNorm, ReLU on the pooled output) run the
// same problems; the pooled ReLU must change nothing but the sign-negative pooled values.
#include "base/float_formats.hpp"
#include "gpu/device.hpp"
#include "gpu/reference/slot_encoder_reference.hpp"
#include "gpu/slot_encoder_layout.hpp"
#include "tests/harness/test_harness.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <random>
#include <string_view>

namespace {

using namespace spc;

// Shape of one test problem. The observation row is laid out as: [padding_before] [slots x raw features] [count]
struct Problem {
    int width;               // D
    int raw_feature_count;   // columns per slot in the observation
    int slot_count;          // S
    int row_count;           // batch rows
    bool one_hot;            // last two raw columns are type (4 classes) and state (5 classes) indices
    bool has_count_column;   // false: every slot is valid (ego / context style)
    bool gather;             // batch rows are a permuted subset of more physical rows
    uint32_t seed;
    bool rms_norm = false;     // SPC_ENCODER_NORM_RMS
    bool relu_pooled = false;  // SpcSlotEncoderWeights::relu_pooled
    // Second-layer weights and pooled gradients with a mean of their own. The gradient that reaches the norm then
    // has a large mean over a row's features instead of one that cancels to a few percent, and that mean is what
    // the two norms treat differently: LayerNorm's backward formula subtracts it, RMSNorm's does not. A kernel with
    // the other norm's formula is off by the size of the gradient itself on such a problem.
    bool gradient_with_mean = false;
};

struct ProblemData {
    Problem problem;
    int feature_count;                 // after one-hot expansion
    int row_stride;                    // observation values per physical row
    int physical_row_count;
    std::vector<uint16_t> observations;  // f16 [physical rows][row_stride]
    std::vector<int32_t> row_index;      // [row_count] (identity unless gather)
    std::vector<float> inputs;           // [row_count][S][F] expanded values the encoder sees
    std::vector<int> valid_counts;       // [row_count]
    reference::SlotEncoderParams params;
    std::vector<float> grad_pooled;      // [row_count][D] bf16-representable
    SpcObsBlock obs_block;
};

constexpr int COLUMNS_BEFORE_BLOCK = 5;
constexpr int ONE_HOT_TYPE_COUNT = 4;
constexpr int ONE_HOT_STATE_COUNT = 5;

ProblemData make_problem(const Problem &problem) {
    ProblemData data;
    data.problem = problem;
    std::mt19937 rng(problem.seed);
    std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
    std::normal_distribution<float> normal(0.0f, 1.0f);

    const int width = problem.width;
    const int raw = problem.raw_feature_count;
    const int slots = problem.slot_count;
    data.feature_count = problem.one_hot ? raw - 2 + ONE_HOT_TYPE_COUNT + ONE_HOT_STATE_COUNT : raw;
    const int features = data.feature_count;
    const int count_column = COLUMNS_BEFORE_BLOCK + slots * raw;
    data.row_stride = count_column + 1 + 3;  // a few unrelated columns after the count
    data.physical_row_count = problem.gather ? problem.row_count * 2 + 3 : problem.row_count;

    data.observations.resize((size_t) data.physical_row_count * data.row_stride);
    std::vector<int> physical_counts(data.physical_row_count);
    for (int row = 0; row < data.physical_row_count; ++row) {
        uint16_t *values = &data.observations[(size_t) row * data.row_stride];
        for (int column = 0; column < data.row_stride; ++column) values[column] = f32_to_f16_bits(uniform(rng));
        if (problem.one_hot) {
            for (int slot = 0; slot < slots; ++slot) {
                uint16_t *slot_values = values + COLUMNS_BEFORE_BLOCK + slot * raw;
                slot_values[raw - 2] = f32_to_f16_bits((float) (rng() % ONE_HOT_TYPE_COUNT));
                slot_values[raw - 1] = f32_to_f16_bits((float) (rng() % ONE_HOT_STATE_COUNT));
            }
        }
        // counts cover 0, the full slot count and, like the simulator, anything between; a few rows carry values
        // outside [0, S] to exercise the clamp
        int count = (int) (rng() % (uint32_t) (slots + 1));
        if (row % 7 == 3) count = 0;
        if (row % 7 == 5) count = slots;
        float stored_count = (float) count;
        if (row % 11 == 6) stored_count = (float) (slots + 4);
        if (row % 11 == 9) stored_count = -2.0f;
        values[count_column] = f32_to_f16_bits(stored_count);
        physical_counts[row] = std::clamp((int) stored_count, 0, slots);
    }

    data.row_index.resize(problem.row_count);
    for (int row = 0; row < problem.row_count; ++row) data.row_index[row] = row;
    if (problem.gather) {
        std::vector<int32_t> all_rows(data.physical_row_count);
        for (int row = 0; row < data.physical_row_count; ++row) all_rows[row] = row;
        std::shuffle(all_rows.begin(), all_rows.end(), rng);
        std::copy_n(all_rows.begin(), problem.row_count, data.row_index.begin());
    }

    data.inputs.resize((size_t) problem.row_count * slots * features);
    data.valid_counts.resize(problem.row_count);
    for (int row = 0; row < problem.row_count; ++row) {
        const uint16_t *values = &data.observations[(size_t) data.row_index[row] * data.row_stride];
        data.valid_counts[row] = problem.has_count_column ? physical_counts[data.row_index[row]] : slots;
        for (int slot = 0; slot < slots; ++slot) {
            const uint16_t *slot_values = values + COLUMNS_BEFORE_BLOCK + slot * raw;
            float *input = &data.inputs[((size_t) row * slots + slot) * features];
            int continuous = problem.one_hot ? raw - 2 : raw;
            for (int feature = 0; feature < continuous; ++feature) input[feature] = f16_bits_to_f32(slot_values[feature]);
            if (problem.one_hot) {
                int type = (int) f16_bits_to_f32(slot_values[raw - 2]);
                int state = (int) f16_bits_to_f32(slot_values[raw - 1]);
                for (int index = 0; index < ONE_HOT_TYPE_COUNT; ++index) input[continuous + index] = index == type ? 1.0f : 0.0f;
                for (int index = 0; index < ONE_HOT_STATE_COUNT; ++index) {
                    input[continuous + ONE_HOT_TYPE_COUNT + index] = index == state ? 1.0f : 0.0f;
                }
            }
        }
    }

    reference::SlotEncoderParams &params = data.params;
    params.width = width;
    params.feature_count = features;
    params.rms_norm = problem.rms_norm;
    params.relu_pooled = problem.relu_pooled;
    auto fill = [&](std::vector<float> &values, size_t count, float scale, float offset) {
        values.resize(count);
        for (float &value : values) value = offset + scale * normal(rng);
    };
    fill(params.w1, (size_t) width * features, std::sqrt(2.0f / (float) features), 0.0f);
    fill(params.b1, width, 0.1f, 0.0f);
    fill(params.gamma, width, 0.2f, 1.0f);
    fill(params.beta, width, 0.2f, 0.0f);
    const float w2_scale = std::sqrt(2.0f / (float) width);
    fill(params.w2, (size_t) width * width, w2_scale, problem.gradient_with_mean ? 0.5f * w2_scale : 0.0f);
    fill(params.b2, width, 0.1f, 0.0f);

    data.grad_pooled.resize((size_t) problem.row_count * width);
    const float grad_mean = problem.gradient_with_mean ? 1.0f : 0.0f;
    for (float &value : data.grad_pooled) value = round_to_bf16(0.01f * (grad_mean + normal(rng)));

    data.obs_block = SpcObsBlock{
        .rows = nullptr,
        .rows_f32 = nullptr,
        .row_index = nullptr,
        .row_stride = data.row_stride,
        .column_offset = COLUMNS_BEFORE_BLOCK,
        .slot_count = slots,
        .raw_feature_count = raw,
        .feature_count = features,
        .one_hot_type_count = problem.one_hot ? ONE_HOT_TYPE_COUNT : 0,
        .one_hot_state_count = problem.one_hot ? ONE_HOT_STATE_COUNT : 0,
        .count_column = problem.has_count_column ? count_column : -1,
    };
    return data;
}

// Everything one problem needs on the device.
struct DeviceProblem {
    SpcSlotEncoderWeights weights{};
    SpcObsBlock obs{};       // where the block lies in the uploaded observation rows
    SpcSlotInput input{};    // the block as spc_slot_encoder_prepare_input decoded it
    uint16_t *x_by_block = nullptr;
    int32_t *input_counts = nullptr;
    SpcSlotEncoderScratch scratch{};
    SpcSlotEncoderGrads grads{};
    uint16_t *pooled = nullptr;           // bf16 [rows][pooled_row_stride]
    uint16_t *pooled_no_store = nullptr;
    uint16_t *normed = nullptr;           // bf16 [rows * S][D]
    uint8_t *argmax = nullptr;            // [rows][D]
    uint16_t *grad_pooled = nullptr;      // bf16 [rows][pooled_row_stride]
    int64_t pooled_row_stride = 0;
    int pooled_column_offset = 0;
};

// The pooled matrix is wider than D, as in the trainer where encoders write into the concatenated features.
constexpr int POOLED_COLUMNS_BEFORE = 128;
constexpr int POOLED_COLUMNS_AFTER = 64;

DeviceProblem upload_problem(gpu::Device &device, const ProblemData &data) {
    const reference::SlotEncoderParams &params = data.params;
    const int width = params.width;
    const int rows = data.problem.row_count;
    const int slots = data.problem.slot_count;
    gpu::SlotEncoderHostLayout layout = gpu::slot_encoder_host_layout(
        width, params.feature_count, params.w1.data(), params.b1.data(), params.w2.data(), params.b2.data());

    DeviceProblem on_device;
    auto upload = [&]<class Element>(const std::vector<Element> &host, const char *name) {
        Element *pointer = gpu::device_alloc<Element>(device, host.size(), name);
        gpu::device_upload(device, pointer, host);
        return pointer;
    };
    on_device.weights = SpcSlotEncoderWeights{
        .width = width,
        .feature_pad = layout.feature_pad,
        .norm = params.rms_norm ? SPC_ENCODER_NORM_RMS : SPC_ENCODER_NORM_LAYER,
        .relu_pooled = params.relu_pooled ? 1 : 0,
        .w1_padded = upload(layout.w1_padded, "w1_padded"),
        .b1 = upload(layout.b1, "b1"),
        .gamma = upload(params.gamma, "gamma"),
        .beta = params.rms_norm ? nullptr : upload(params.beta, "beta"),  // an RMSNorm has no beta to read
        .w2 = upload(layout.w2, "w2"),
        .w2_chunked = upload(layout.w2_chunked, "w2_chunked"),
        .b2 = upload(layout.b2, "b2"),
        .fp8_normed = 0,  // tests/gpu/test_fp8.cpp tests the option
        .w2_fp8_chunked = nullptr,
        .w2_fp8_shift = nullptr,
        .w2t_fp8_chunked = nullptr,
        .normed_codes = 0,  // tests/gpu/test_fp8.cpp tests the option
        .w2_mx_scales = nullptr,
        .w2t_mx_scales = nullptr,
        .kernel = SPC_ENCODER_KERNELS_FASTEST,
    };
    on_device.obs = data.obs_block;
    on_device.obs.rows = upload(data.observations, "observations");
    on_device.obs.row_index = data.problem.gather ? upload(data.row_index, "row_index") : nullptr;
    on_device.x_by_block = gpu::device_alloc<uint16_t>(
        device, (size_t) spc_slot_input_block_rows(rows) * slots * layout.feature_pad, "x_by_block");
    if (data.obs_block.count_column >= 0) on_device.input_counts = gpu::device_alloc<int32_t>(device, rows, "input_counts");
    SPC_CUDA(spc_slot_encoder_prepare_input(device.stream, &on_device.obs, rows, layout.feature_pad,
                                            on_device.x_by_block, on_device.input_counts));
    on_device.input = SpcSlotInput{
        .x_by_block = on_device.x_by_block,
        .counts = on_device.input_counts,
        .slot_count = slots,
        .feature_count = params.feature_count,
        .feature_pad = layout.feature_pad,
    };

    on_device.pooled_row_stride = POOLED_COLUMNS_BEFORE + width + POOLED_COLUMNS_AFTER;
    on_device.pooled_column_offset = POOLED_COLUMNS_BEFORE;
    size_t pooled_count = (size_t) rows * on_device.pooled_row_stride;
    on_device.pooled = gpu::device_alloc<uint16_t>(device, pooled_count, "pooled");
    on_device.pooled_no_store = gpu::device_alloc<uint16_t>(device, pooled_count, "pooled_no_store");
    on_device.normed = gpu::device_alloc<uint16_t>(device, (size_t) rows * slots * width, "normed");
    on_device.argmax = gpu::device_alloc<uint8_t>(device, (size_t) rows * width, "argmax");

    // the gradient is uploaded by run_problem, which masks it first when the pooled output goes through a ReLU
    on_device.grad_pooled = gpu::device_alloc<uint16_t>(device, pooled_count, "grad_pooled");

    SpcSlotEncoderScratchSizes sizes = spc_slot_encoder_backward_scratch_sizes(rows, slots, device.sm_count);
    on_device.scratch = SpcSlotEncoderScratch{
        .w1_partial = gpu::device_alloc<float>(device, (size_t) sizes.block_capacity * width * layout.feature_pad, "w1_partial"),
        .vec_partial = gpu::device_alloc<float>(device, (size_t) 4 * sizes.block_capacity * width, "vec_partial"),
        .w2_partial = gpu::device_alloc<float>(device, (size_t) sizes.w2_block_capacity * width * width, "w2_partial"),
        .block_capacity = sizes.block_capacity,
        .w2_block_capacity = sizes.w2_block_capacity,
    };
    on_device.grads = SpcSlotEncoderGrads{
        .w1 = gpu::device_alloc<float>(device, params.w1.size(), "grad_w1"),
        .b1 = gpu::device_alloc<float>(device, width, "grad_b1"),
        .gamma = gpu::device_alloc<float>(device, width, "grad_gamma"),
        .beta = gpu::device_alloc<float>(device, width, "grad_beta"),
        .w2 = gpu::device_alloc<float>(device, params.w2.size(), "grad_w2"),
        .b2 = gpu::device_alloc<float>(device, width, "grad_b2"),
    };
    return on_device;
}

// Extracts the [rows][D] block from the wide pooled matrix.
std::vector<uint16_t> pooled_block(const std::vector<uint16_t> &wide, int rows, int width, int64_t row_stride) {
    std::vector<uint16_t> block((size_t) rows * width);
    for (int row = 0; row < rows; ++row) {
        std::copy_n(&wide[(size_t) row * row_stride + POOLED_COLUMNS_BEFORE], width, &block[(size_t) row * width]);
    }
    return block;
}

// Largest |actual - expected| relative to the largest |expected| of the tensor: gradients are sums of many rounded
// terms, so individual small elements differ more than the tensor as a whole.
double max_error_relative_to_peak(const std::vector<float> &actual, const std::vector<float> &expected) {
    double peak = 0.0, worst = 0.0;
    for (size_t index = 0; index < expected.size(); ++index) {
        peak = std::max(peak, (double) std::abs(expected[index]));
        worst = std::max(worst, (double) std::abs(actual[index] - expected[index]));
    }
    return peak > 0.0 ? worst / peak : worst;
}

void run_problem(const Problem &problem, const char *label) {
    ProblemData data = make_problem(problem);
    const int width = problem.width;
    const int rows = problem.row_count;
    const int slots = problem.slot_count;

    reference::SlotEncoderActivations expected;
    reference::slot_encoder_forward(data.params, data.inputs, data.valid_counts, rows, slots, expected);
    reference::SlotEncoderParams expected_grads = data.params;
    for (std::vector<float> *tensor : {&expected_grads.w1, &expected_grads.b1, &expected_grads.gamma,
                                       &expected_grads.beta, &expected_grads.w2, &expected_grads.b2}) {
        std::fill(tensor->begin(), tensor->end(), 0.0f);
    }

    gpu::Device device;
    gpu::device_open(device, 0);
    DeviceProblem on_device = upload_problem(device, data);
    uint16_t *pooled_out = on_device.pooled + on_device.pooled_column_offset;
    uint16_t *pooled_no_store_out = on_device.pooled_no_store + on_device.pooled_column_offset;
    SPC_CUDA(spc_slot_encoder_forward(device.stream, &on_device.weights, &on_device.input, rows, pooled_out,
                                      on_device.pooled_row_stride, on_device.normed, on_device.argmax));
    SPC_CUDA(spc_slot_encoder_forward(device.stream, &on_device.weights, &on_device.input, rows, pooled_no_store_out,
                                      on_device.pooled_row_stride, nullptr, nullptr));
    size_t pooled_count = (size_t) rows * on_device.pooled_row_stride;
    std::vector<uint16_t> pooled_wide = gpu::device_download(device, on_device.pooled, pooled_count);
    std::vector<uint16_t> pooled_no_store_wide = gpu::device_download(device, on_device.pooled_no_store, pooled_count);
    std::vector<uint16_t> normed = gpu::device_download(device, on_device.normed, (size_t) rows * slots * width);
    std::vector<uint8_t> argmax = gpu::device_download(device, on_device.argmax, (size_t) rows * width);

    // the two kernel paths agree bit for bit, and neither writes outside its column block
    CHECK_ARRAY_EQ(pooled_wide, pooled_no_store_wide);

    // The ReLU on the pooled output changes only that output: every value that is negative without it is +0 with
    // it, all others and the stored activations keep their bits.
    if (problem.relu_pooled) {
        SpcSlotEncoderWeights without_relu = on_device.weights;
        without_relu.relu_pooled = 0;
        uint16_t *pooled_plain = gpu::device_alloc<uint16_t>(device, pooled_count, "pooled_plain");
        uint16_t *normed_plain = gpu::device_alloc<uint16_t>(device, (size_t) rows * slots * width, "normed_plain");
        uint8_t *argmax_plain = gpu::device_alloc<uint8_t>(device, (size_t) rows * width, "argmax_plain");
        SPC_CUDA(spc_slot_encoder_forward(device.stream, &without_relu, &on_device.input, rows,
                                          pooled_plain + on_device.pooled_column_offset, on_device.pooled_row_stride,
                                          normed_plain, argmax_plain));
        std::vector<uint16_t> expected_relu = gpu::device_download(device, pooled_plain, pooled_count);
        size_t negative = 0;
        for (uint16_t &bits : expected_relu) {
            if (bf16_bits_to_f32(bits) < 0.0f) {
                bits = 0;
                ++negative;
            }
        }
        CHECK(negative > 0);  // the problem has something to cut
        CHECK_ARRAY_EQ(pooled_wide, expected_relu);
        CHECK_ARRAY_EQ(gpu::device_download(device, normed_plain, normed.size()), normed);
        CHECK_ARRAY_EQ(gpu::device_download(device, argmax_plain, argmax.size()), argmax);

        // The kernel can also write the ReLU mask of its output: the bytes of its own columns in a mask of the
        // whole (wider) matrix, in the layout and by the rule of spc_relu_mask_bf16, and nothing else. Both kernel
        // variants (with and without stored activations), which must still give the same pooled output.
        const size_t mask_row_bytes = (size_t) spc_relu_mask_row_bits(on_device.pooled_row_stride) / 8;
        const size_t mask_bytes = (size_t) rows * mask_row_bytes;
        const size_t first_byte = (size_t) on_device.pooled_column_offset / 8, byte_count = (size_t) width / 8;
        std::vector<uint8_t> expected_mask(mask_bytes, 0xA5);  // stale bytes: only the encoder's columns may change
        for (int row = 0; row < rows; ++row) {
            for (size_t byte = 0; byte < byte_count; ++byte) {
                uint8_t bits = 0;
                for (int bit = 0; bit < 8; ++bit) {
                    const uint16_t value = pooled_wide[(size_t) row * on_device.pooled_row_stride +
                                                       (size_t) on_device.pooled_column_offset + byte * 8 + (size_t) bit];
                    if (!(bf16_bits_to_f32(value) <= 0.0f)) bits |= (uint8_t) (1u << bit);
                }
                expected_mask[(size_t) row * mask_row_bytes + first_byte + byte] = bits;
            }
        }
        uint8_t *mask = gpu::device_alloc<uint8_t>(device, mask_bytes, "pooled_mask");
        uint16_t *pooled_with_mask = gpu::device_alloc<uint16_t>(device, pooled_count, "pooled_with_mask");
        // the largest magnitude of the encoder's stored values as bf16 bits (the amax a native FP8 trunk casts with)
        uint32_t expected_amax = 0;
        for (int row = 0; row < rows; ++row) {
            for (int column = 0; column < width; ++column) {
                const uint16_t value = pooled_wide[(size_t) row * on_device.pooled_row_stride +
                                                   (size_t) on_device.pooled_column_offset + (size_t) column];
                expected_amax = std::max<uint32_t>(expected_amax, value & 0x7FFFu);
            }
        }
        uint32_t *amax = gpu::device_alloc<uint32_t>(device, 1, "pooled_amax");
        for (bool store : {true, false}) {
            gpu::device_upload(device, mask, std::vector<uint8_t>(mask_bytes, 0xA5));
            gpu::device_upload(device, amax, std::vector<uint32_t>{store ? 0u : expected_amax - 1});  // raised, never lowered
            SPC_CUDA(spc_zero_f32(device.stream, (float *) pooled_with_mask, (int64_t) (pooled_count / 2)));
            SPC_CUDA(spc_slot_encoder_forward_with_mask(
                device.stream, &on_device.weights, &on_device.input, rows,
                pooled_with_mask + on_device.pooled_column_offset, on_device.pooled_row_stride,
                store ? normed_plain : nullptr, store ? argmax_plain : nullptr, mask + first_byte,
                (int64_t) mask_row_bytes, amax, nullptr));
            CHECK_ARRAY_EQ(gpu::device_download(device, mask, mask_bytes), expected_mask);
            CHECK_ARRAY_EQ(gpu::device_download(device, pooled_with_mask, pooled_count), pooled_wide);
            CHECK_EQ(gpu::device_download(device, amax, 1)[0], expected_amax);
        }
        // the same mask from the pass over the stored matrix
        uint8_t *mask_from_pass = gpu::device_alloc<uint8_t>(device, mask_bytes, "pooled_mask_from_pass");
        SPC_CUDA(spc_relu_mask_bf16(device.stream, on_device.pooled, rows, (int32_t) on_device.pooled_row_stride,
                                    mask_from_pass));
        const std::vector<uint8_t> from_pass = gpu::device_download(device, mask_from_pass, mask_bytes);
        size_t differing_mask_bytes = 0;
        for (int row = 0; row < rows; ++row) {
            for (size_t byte = 0; byte < byte_count; ++byte) {
                const size_t at = (size_t) row * mask_row_bytes + first_byte + byte;
                differing_mask_bytes += from_pass[at] != expected_mask[at];
            }
        }
        CHECK_EQ(differing_mask_bytes, (size_t) 0);
        // refused: a mask for an encoder without the pooled ReLU, and mask rows shorter than the encoder is wide
        CHECK(spc_slot_encoder_forward_with_mask(device.stream, &without_relu, &on_device.input, rows,
                                                 pooled_with_mask + on_device.pooled_column_offset,
                                                 on_device.pooled_row_stride, nullptr, nullptr, mask,
                                                 (int64_t) mask_row_bytes, nullptr, nullptr) != 0);
        CHECK(spc_slot_encoder_forward_with_mask(device.stream, &on_device.weights, &on_device.input, rows,
                                                 pooled_with_mask + on_device.pooled_column_offset,
                                                 on_device.pooled_row_stride, nullptr, nullptr, mask,
                                                 (int64_t) byte_count - 1, nullptr, nullptr) != 0);
    }

    // The prepared input is the block as the reference's encoder sees it: the expanded features of every slot,
    // rounded to bf16 and zero in the padding columns, in blocks of 64 rows, slot by slot, zero rows behind the last
    // row (the backward kernels gather their row order from it); and the clamped valid-slot counts. All of it also
    // through row_index.
    {
        const int feature_pad = on_device.weights.feature_pad;
        const int features = data.feature_count;
        const size_t block_rows = SPC_SLOT_INPUT_BLOCK_ROWS;
        const size_t padded_rows = (size_t) spc_slot_input_block_rows(rows);
        std::vector<uint16_t> by_block =
            gpu::device_download(device, on_device.x_by_block, padded_rows * slots * feature_pad);
        std::vector<uint16_t> expected_by_block(by_block.size(), 0);
        for (size_t row = 0; row < (size_t) rows; ++row) {
            for (size_t slot = 0; slot < (size_t) slots; ++slot) {
                const size_t by_block_at = (((row / block_rows) * slots + slot) * block_rows + row % block_rows) * feature_pad;
                for (int feature = 0; feature < features; ++feature) {
                    expected_by_block[by_block_at + feature] =
                        f32_to_bf16_bits(data.inputs[(row * slots + slot) * features + feature]);
                }
            }
        }
        CHECK_ARRAY_EQ(by_block, expected_by_block);
        if (problem.has_count_column) {
            CHECK_ARRAY_EQ(gpu::device_download(device, on_device.input_counts, rows),
                           std::vector<int32_t>(data.valid_counts.begin(), data.valid_counts.end()));
        } else {
            CHECK(on_device.input_counts == nullptr);
        }
    }
    bool outside_untouched = true;
    for (int row = 0; row < rows; ++row) {
        const uint16_t *wide_row = &pooled_wide[(size_t) row * on_device.pooled_row_stride];
        for (int column = 0; column < on_device.pooled_row_stride; ++column) {
            bool inside = column >= POOLED_COLUMNS_BEFORE && column < POOLED_COLUMNS_BEFORE + width;
            if (!inside && wide_row[column] != 0) outside_untouched = false;
        }
    }
    CHECK(outside_untouched);

    std::vector<uint16_t> pooled = pooled_block(pooled_wide, rows, width, on_device.pooled_row_stride);
    // Tolerances: a bfloat16 step is up to 0.8 % of the value. The first layer sums few terms and matches almost
    // exactly; the second layer sums up to 256 products, where tensor-core and sequential float32 accumulation
    // differ by a step or two. Values near zero come from cancellation, hence the absolute part.
    std::vector<float> pooled_values(pooled.size()), normed_values(normed.size());
    for (size_t index = 0; index < pooled.size(); ++index) pooled_values[index] = bf16_bits_to_f32(pooled[index]);
    for (size_t index = 0; index < normed.size(); ++index) normed_values[index] = bf16_bits_to_f32(normed[index]);
    CHECK_ARRAY_NEAR(normed_values, expected.normed, (test::Tolerance{.abs = 1e-3, .rel = 1e-2}));
    CHECK_ARRAY_NEAR(pooled_values, expected.pooled, (test::Tolerance{.abs = 4e-3, .rel = 2e-2}));

    // rows without valid slots pool to exactly zero
    bool empty_rows_are_zero = true;
    for (int row = 0; row < rows; ++row) {
        if (data.valid_counts[row] != 0) continue;
        for (int out = 0; out < width; ++out) {
            if (pooled[(size_t) row * width + out] != 0) empty_rows_are_zero = false;
        }
    }
    CHECK(empty_rows_are_zero);

    // The arg-max may legitimately differ from the reference where two slots are within rounding of each other,
    // so the backward comparison uses the kernel's own activations as the reference's forward state.
    size_t argmax_mismatches = 0;
    for (size_t index = 0; index < argmax.size(); ++index) argmax_mismatches += argmax[index] != expected.argmax[index];
    CHECK(argmax_mismatches * 50 <= argmax.size());  // at most 2 % near-ties
    reference::SlotEncoderActivations kernel_state;
    kernel_state.argmax = argmax;
    kernel_state.normed.resize(normed.size());
    for (size_t index = 0; index < normed.size(); ++index) kernel_state.normed[index] = bf16_bits_to_f32(normed[index]);
    // With the pooled ReLU the backward pass gets the gradient of the value in front of it: the caller's part is
    // the mask (the trainer's first trunk product applies it), here on the host with the kernel's own output.
    std::vector<float> grad_pooled = data.grad_pooled;
    if (problem.relu_pooled) {
        for (size_t index = 0; index < grad_pooled.size(); ++index) {
            if (!(pooled_values[index] > 0.0f)) grad_pooled[index] = 0.0f;
        }
    }
    std::vector<uint16_t> grad_pooled_wide(pooled_count, f32_to_bf16_bits(123.0f));  // poison outside the block
    for (int row = 0; row < rows; ++row) {
        for (int out = 0; out < width; ++out) {
            grad_pooled_wide[(size_t) row * on_device.pooled_row_stride + POOLED_COLUMNS_BEFORE + out] =
                f32_to_bf16_bits(grad_pooled[(size_t) row * width + out]);
        }
    }
    gpu::device_upload(device, on_device.grad_pooled, grad_pooled_wide);
    reference::slot_encoder_backward(data.params, data.inputs, data.valid_counts, rows, slots, kernel_state,
                                     grad_pooled, expected_grads);

    SPC_CUDA(spc_slot_encoder_backward(device.stream, &on_device.weights, &on_device.input, rows,
                                       on_device.grad_pooled + on_device.pooled_column_offset,
                                       on_device.pooled_row_stride, nullptr, on_device.normed, on_device.argmax,
                                       &on_device.scratch, device.sm_count, &on_device.grads));
    struct GradCheck {
        const char *name;
        const float *device_pointer;
        const std::vector<float> *expected;
        double tolerance;  // relative to the tensor's largest element
    };
    const GradCheck grad_checks[] = {
        {"w1", on_device.grads.w1, &expected_grads.w1, 0.02},     {"b1", on_device.grads.b1, &expected_grads.b1, 0.02},
        {"gamma", on_device.grads.gamma, &expected_grads.gamma, 0.02}, {"beta", on_device.grads.beta, &expected_grads.beta, 0.02},
        {"w2", on_device.grads.w2, &expected_grads.w2, 0.02},     {"b2", on_device.grads.b2, &expected_grads.b2, 0.02},
    };
    for (const GradCheck &check : grad_checks) {
        // an RMSNorm has no beta: the kernels leave that buffer alone (zero from the allocation), as the reference
        // leaves its sum
        std::vector<float> actual = gpu::device_download(device, check.device_pointer, check.expected->size());
        if (problem.rms_norm && std::string_view(check.name) == "beta") {
            CHECK(std::all_of(actual.begin(), actual.end(), [](float value) { return value == 0.0f; }));
        }
        double error = max_error_relative_to_peak(actual, *check.expected);
        if (error > check.tolerance) {
            test::note(std::format("{}: grad {} differs by {:.4f} of its peak", label, check.name, error));
        }
        CHECK(error <= check.tolerance);
    }
    // a second backward call adds to the buffers instead of overwriting them
    SPC_CUDA(spc_slot_encoder_backward(device.stream, &on_device.weights, &on_device.input, rows,
                                       on_device.grad_pooled + on_device.pooled_column_offset,
                                       on_device.pooled_row_stride, nullptr, on_device.normed, on_device.argmax,
                                       &on_device.scratch, device.sm_count, &on_device.grads));
    std::vector<float> once = *grad_checks[4].expected;
    std::vector<float> twice = gpu::device_download(device, on_device.grads.w2, once.size());
    for (float &value : once) value *= 2.0f;
    CHECK(max_error_relative_to_peak(twice, once) <= 0.02);
    gpu::device_close(device);
}

}  // namespace

TEST_CASE(lane_like_block_matches_the_reference) {
    run_problem({.width = 256, .raw_feature_count = 10, .slot_count = 35, .row_count = 200, .one_hot = false,
                 .has_count_column = true, .gather = false, .seed = 1}, "lane");
}

TEST_CASE(boundary_and_partner_like_blocks_match_the_reference) {
    run_problem({.width = 256, .raw_feature_count = 6, .slot_count = 30, .row_count = 129, .one_hot = false,
                 .has_count_column = true, .gather = false, .seed = 2}, "boundary");
    run_problem({.width = 256, .raw_feature_count = 11, .slot_count = 20, .row_count = 64, .one_hot = false,
                 .has_count_column = true, .gather = false, .seed = 3}, "partner");
}

TEST_CASE(traffic_control_block_expands_type_and_state_to_one_hot) {
    run_problem({.width = 128, .raw_feature_count = 8, .slot_count = 4, .row_count = 150, .one_hot = true,
                 .has_count_column = true, .gather = false, .seed = 4}, "traffic control");
}

TEST_CASE(single_slot_blocks_without_count_column_match_the_reference) {
    // the ego and context encoders: one slot, always valid; 27 features need the 32-wide feature tile
    run_problem({.width = 128, .raw_feature_count = 11, .slot_count = 1, .row_count = 100, .one_hot = false,
                 .has_count_column = false, .gather = false, .seed = 5}, "ego");
    run_problem({.width = 128, .raw_feature_count = 27, .slot_count = 1, .row_count = 100, .one_hot = false,
                 .has_count_column = false, .gather = false, .seed = 6}, "context");
}

TEST_CASE(row_gather_reads_the_indexed_rows) {
    run_problem({.width = 256, .raw_feature_count = 10, .slot_count = 35, .row_count = 97, .one_hot = false,
                 .has_count_column = true, .gather = true, .seed = 7}, "lane gather");
    run_problem({.width = 128, .raw_feature_count = 8, .slot_count = 4, .row_count = 70, .one_hot = true,
                 .has_count_column = true, .gather = true, .seed = 8}, "traffic control gather");
}

TEST_CASE(batch_sizes_around_the_tile_boundaries) {
    for (int row_count : {1, 2, 63, 64, 65, 127, 128, 1000}) {
        run_problem({.width = 256, .raw_feature_count = 11, .slot_count = 20, .row_count = row_count,
                     .one_hot = false, .has_count_column = true, .gather = row_count % 2 == 1,
                     .seed = 100u + (uint32_t) row_count}, "tile boundary");
    }
}

TEST_CASE(narrow_encoders_and_both_feature_tiles) {
    run_problem({.width = 64, .raw_feature_count = 9, .slot_count = 7, .row_count = 90, .one_hot = false,
                 .has_count_column = true, .gather = false, .seed = 20}, "64 wide, 16 tile");
    run_problem({.width = 64, .raw_feature_count = 30, .slot_count = 3, .row_count = 90, .one_hot = false,
                 .has_count_column = true, .gather = true, .seed = 21}, "64 wide, 32 tile");
    run_problem({.width = 128, .raw_feature_count = 16, .slot_count = 12, .row_count = 90, .one_hot = false,
                 .has_count_column = true, .gather = false, .seed = 22}, "128 wide, 16 features");
}

TEST_CASE(rms_norm_blocks_match_the_reference) {
    // every kernel shape (width / feature tile) and block kind once more with RMSNorm
    run_problem({.width = 256, .raw_feature_count = 10, .slot_count = 35, .row_count = 200, .one_hot = false,
                 .has_count_column = true, .gather = false, .seed = 31, .rms_norm = true}, "lane, RMSNorm");
    run_problem({.width = 256, .raw_feature_count = 11, .slot_count = 20, .row_count = 65, .one_hot = false,
                 .has_count_column = true, .gather = true, .seed = 32, .rms_norm = true}, "partner, RMSNorm");
    run_problem({.width = 128, .raw_feature_count = 8, .slot_count = 4, .row_count = 150, .one_hot = true,
                 .has_count_column = true, .gather = false, .seed = 33, .rms_norm = true}, "traffic control, RMSNorm");
    run_problem({.width = 128, .raw_feature_count = 11, .slot_count = 1, .row_count = 100, .one_hot = false,
                 .has_count_column = false, .gather = false, .seed = 34, .rms_norm = true}, "ego, RMSNorm");
    run_problem({.width = 128, .raw_feature_count = 27, .slot_count = 1, .row_count = 100, .one_hot = false,
                 .has_count_column = false, .gather = false, .seed = 35, .rms_norm = true}, "context, RMSNorm");
    run_problem({.width = 64, .raw_feature_count = 9, .slot_count = 7, .row_count = 90, .one_hot = false,
                 .has_count_column = true, .gather = false, .seed = 36, .rms_norm = true}, "64 wide, 16 tile, RMSNorm");
    run_problem({.width = 64, .raw_feature_count = 30, .slot_count = 3, .row_count = 90, .one_hot = false,
                 .has_count_column = true, .gather = true, .seed = 37, .rms_norm = true}, "64 wide, 32 tile, RMSNorm");
    for (int row_count : {1, 63, 64, 65, 1000}) {
        run_problem({.width = 256, .raw_feature_count = 6, .slot_count = 30, .row_count = row_count, .one_hot = false,
                     .has_count_column = true, .gather = false, .seed = 300u + (uint32_t) row_count, .rms_norm = true},
                    "tile boundary, RMSNorm");
    }
}

TEST_CASE(gradients_with_a_mean_separate_the_two_norms_backward_formulas) {
    // see Problem::gradient_with_mean; both norms, the widths with the most and the fewest threads per row
    for (bool rms_norm : {false, true}) {
        run_problem({.width = 256, .raw_feature_count = 10, .slot_count = 35, .row_count = 130, .one_hot = false,
                     .has_count_column = true, .gather = false, .seed = 61, .rms_norm = rms_norm,
                     .gradient_with_mean = true}, rms_norm ? "lane, RMSNorm, gradient with a mean" : "lane, gradient with a mean");
        run_problem({.width = 128, .raw_feature_count = 27, .slot_count = 1, .row_count = 100, .one_hot = false,
                     .has_count_column = false, .gather = false, .seed = 62, .rms_norm = rms_norm,
                     .gradient_with_mean = true}, rms_norm ? "context, RMSNorm, gradient with a mean" : "context, gradient with a mean");
        run_problem({.width = 64, .raw_feature_count = 9, .slot_count = 7, .row_count = 90, .one_hot = false,
                     .has_count_column = true, .gather = false, .seed = 63, .rms_norm = rms_norm,
                     .gradient_with_mean = true}, rms_norm ? "64 wide, RMSNorm, gradient with a mean" : "64 wide, gradient with a mean");
    }
}

TEST_CASE(a_relu_on_the_pooled_output_cuts_the_negative_values_and_nothing_else) {
    run_problem({.width = 256, .raw_feature_count = 10, .slot_count = 35, .row_count = 200, .one_hot = false,
                 .has_count_column = true, .gather = false, .seed = 41, .relu_pooled = true}, "lane, pooled ReLU");
    run_problem({.width = 128, .raw_feature_count = 27, .slot_count = 1, .row_count = 100, .one_hot = false,
                 .has_count_column = false, .gather = false, .seed = 42, .relu_pooled = true}, "context, pooled ReLU");
    // the second network design: both options
    run_problem({.width = 256, .raw_feature_count = 11, .slot_count = 20, .row_count = 129, .one_hot = false,
                 .has_count_column = true, .gather = true, .seed = 43, .rms_norm = true, .relu_pooled = true},
                "partner, RMSNorm and pooled ReLU");
    run_problem({.width = 64, .raw_feature_count = 30, .slot_count = 3, .row_count = 90, .one_hot = false,
                 .has_count_column = true, .gather = false, .seed = 44, .rms_norm = true, .relu_pooled = true},
                "64 wide, RMSNorm and pooled ReLU");
}

TEST_CASE(the_rms_norm_backward_formula_is_the_derivative_of_its_forward_formula) {
    // The kernels and the plain reference compute the same two formulas (in float32, with bf16 roundings):
    //   forward   y_i = relu(n_i * gamma_i),  n_i = x_i * r,  r = rsqrt(mean(x^2) + eps)
    //   backward  with g_i = dL/dy_i where y_i > 0, else 0:   dL/dgamma_i = g_i * n_i
    //             dL/dx_i = r * (gs_i - n_i * mean(gs * n)),   gs_i = g_i * gamma_i
    // Here they are written once more in float64 without roundings and the backward one is compared with central
    // differences of the forward one, for the kernels' widths. (For LayerNorm the reference's kernels and PyTorch
    // played that role; an RMSNorm exists in neither.)
    constexpr double eps = 1e-5;
    std::mt19937 rng(99);
    std::normal_distribution<double> normal(0.0, 1.0);
    for (int width : {64, 128, 256}) {
        std::vector<double> x(width), gamma(width), weight(width);
        for (int i = 0; i < width; ++i) {
            x[i] = 0.7 * normal(rng);
            gamma[i] = 1.0 + 0.3 * normal(rng);
            weight[i] = normal(rng);  // L = sum of weight_i * y_i, so dL/dy_i = weight_i
        }
        auto loss = [&](const std::vector<double> &inputs, const std::vector<double> &gammas) {
            double mean_square = 0.0;
            for (double value : inputs) mean_square += value * value;
            const double r = 1.0 / std::sqrt(mean_square / width + eps);
            double total = 0.0;
            for (int i = 0; i < width; ++i) total += weight[i] * std::max(inputs[i] * r * gammas[i], 0.0);
            return total;
        };
        double mean_square = 0.0;
        for (double value : x) mean_square += value * value;
        const double r = 1.0 / std::sqrt(mean_square / width + eps);
        std::vector<double> normalized(width), grad_scaled(width), grad_gamma(width), grad_x(width);
        double mean_grad_normalized = 0.0;
        for (int i = 0; i < width; ++i) {
            normalized[i] = x[i] * r;
            const double g = normalized[i] * gamma[i] > 0.0 ? weight[i] : 0.0;
            grad_gamma[i] = g * normalized[i];
            grad_scaled[i] = g * gamma[i];
            mean_grad_normalized += grad_scaled[i] * normalized[i];
        }
        mean_grad_normalized /= width;
        for (int i = 0; i < width; ++i) grad_x[i] = r * (grad_scaled[i] - normalized[i] * mean_grad_normalized);

        const double step = 1e-6;
        double worst_x = 0.0, worst_gamma = 0.0, peak_x = 0.0, peak_gamma = 0.0;
        for (int i = 0; i < width; ++i) {
            // an input whose output sits at the ReLU's kink has no derivative; none of these random ones does
            REQUIRE(std::abs(normalized[i] * gamma[i]) > 1e-4);
            std::vector<double> plus = x, minus = x;
            plus[i] += step;
            minus[i] -= step;
            const double numeric_x = (loss(plus, gamma) - loss(minus, gamma)) / (2.0 * step);
            plus = gamma;
            minus = gamma;
            plus[i] += step;
            minus[i] -= step;
            const double numeric_gamma = (loss(x, plus) - loss(x, minus)) / (2.0 * step);
            worst_x = std::max(worst_x, std::abs(numeric_x - grad_x[i]));
            worst_gamma = std::max(worst_gamma, std::abs(numeric_gamma - grad_gamma[i]));
            peak_x = std::max(peak_x, std::abs(grad_x[i]));
            peak_gamma = std::max(peak_gamma, std::abs(grad_gamma[i]));
        }
        CHECK(worst_x <= 1e-7 * peak_x);
        CHECK(worst_gamma <= 1e-7 * peak_gamma);
        // the term a LayerNorm formula would have on top (the mean of gs) is not small: leaving it in would show
        double mean_grad = 0.0;
        for (double value : grad_scaled) mean_grad += value;
        mean_grad /= width;
        CHECK(std::abs(r * mean_grad) > 1e-3 * peak_x);
    }
}

TEST_CASE(the_norms_differ_and_an_unknown_norm_is_rejected) {
    // the same weights and inputs give other outputs with the other norm (a kernel that ignored the option would
    // pass every comparison with its own reference)
    ProblemData data = make_problem({.width = 128, .raw_feature_count = 11, .slot_count = 5, .row_count = 70,
                                     .one_hot = false, .has_count_column = true, .gather = false, .seed = 51});
    gpu::Device device;
    gpu::device_open(device, 0);
    DeviceProblem on_device = upload_problem(device, data);
    const size_t pooled_count = (size_t) data.problem.row_count * on_device.pooled_row_stride;
    std::vector<uint16_t> pooled[2];
    for (int norm : {SPC_ENCODER_NORM_LAYER, SPC_ENCODER_NORM_RMS}) {
        on_device.weights.norm = norm;
        SPC_CUDA(spc_slot_encoder_forward(device.stream, &on_device.weights, &on_device.input, data.problem.row_count,
                                          on_device.pooled + on_device.pooled_column_offset,
                                          on_device.pooled_row_stride, nullptr, nullptr));
        pooled[norm] = gpu::device_download(device, on_device.pooled, pooled_count);
    }
    size_t differing = 0;
    for (size_t index = 0; index < pooled_count; ++index) differing += pooled[0][index] != pooled[1][index];
    CHECK(differing * 2 > (size_t) data.problem.row_count * 128);  // most of the block's values

    on_device.weights.norm = 2;
    int32_t blocks = 0;
    CHECK(spc_slot_encoder_forward(device.stream, &on_device.weights, &on_device.input, data.problem.row_count,
                                   on_device.pooled + on_device.pooled_column_offset, on_device.pooled_row_stride,
                                   nullptr, nullptr) != 0);
    CHECK(spc_slot_encoder_backward_main(device.stream, &on_device.weights, &on_device.input, data.problem.row_count,
                                         on_device.grad_pooled + on_device.pooled_column_offset,
                                         on_device.pooled_row_stride, nullptr, on_device.argmax,
                                         &on_device.scratch, device.sm_count, &blocks) != 0);
    gpu::device_close(device);
}

TEST_CASE(invalid_shapes_are_rejected_before_launch) {
    gpu::Device device;
    gpu::device_open(device, 0);
    SpcSlotEncoderWeights weights{};
    weights.width = 512;
    weights.feature_pad = 16;
    uint16_t dummy = 0;
    alignas(16) uint16_t x[64 * 4 * 16] = {};
    SpcSlotInput input{.x_by_block = x, .counts = nullptr, .slot_count = 4, .feature_count = 8, .feature_pad = 16};
    CHECK(spc_slot_encoder_forward(device.stream, &weights, &input, 16, &dummy, 512, nullptr, nullptr) != 0);
    weights.width = 256;
    input.feature_count = 20;  // wider than the feature tile
    CHECK(spc_slot_encoder_forward(device.stream, &weights, &input, 16, &dummy, 256, nullptr, nullptr) != 0);
    input.feature_count = 8;
    input.slot_count = 300;    // the arg-max slot is stored in one byte
    CHECK(spc_slot_encoder_forward(device.stream, &weights, &input, 16, &dummy, 256, nullptr, nullptr) != 0);
    input.slot_count = 4;
    input.feature_pad = 32;      // prepared for another tile width than the encoder's
    CHECK(spc_slot_encoder_forward(device.stream, &weights, &input, 16, &dummy, 256, nullptr, nullptr) != 0);
    input.feature_pad = 16;
    input.x_by_block = nullptr;  // no prepared input
    CHECK(spc_slot_encoder_forward(device.stream, &weights, &input, 16, &dummy, 256, nullptr, nullptr) != 0);

    // the preparation rejects what it cannot decode: an unsupported tile width, a block wider than the tile, a
    // missing counts array for a block with a count column, and an output that is not 16-byte aligned
    SpcObsBlock obs{};
    obs.slot_count = 4;
    obs.raw_feature_count = obs.feature_count = 8;
    obs.count_column = -1;
    CHECK(spc_slot_encoder_prepare_input(device.stream, &obs, 16, 24, x, nullptr) != 0);
    obs.feature_count = 20;
    CHECK(spc_slot_encoder_prepare_input(device.stream, &obs, 16, 16, x, nullptr) != 0);
    obs.feature_count = 8;
    obs.count_column = 3;
    CHECK(spc_slot_encoder_prepare_input(device.stream, &obs, 16, 16, x, nullptr) != 0);
    obs.count_column = -1;
    CHECK(spc_slot_encoder_prepare_input(device.stream, &obs, 16, 16, x + 1, nullptr) != 0);
    CHECK(!gpu::slot_encoder_shape_supported(256, 17));
    CHECK(gpu::slot_encoder_shape_supported(128, 27));
    gpu::device_close(device);
}

// float32 observation rows (the evaluation's input, SpcObsBlock::rows_f32): every value is rounded to bf16 once,
// straight from float32, as the reference's encoders round their float32 input. Values f16 cannot hold (tiny,
// huge, more than 11 significant bits) decode to bf16(value); counts and one-hot indices are truncated as there;
// and rows whose values f16 represents exactly decode to the same bytes as the f16 rows.
TEST_CASE(float32_rows_decode_each_value_to_bf16_once) {
    gpu::Device device;
    gpu::device_open(device, 0);
    constexpr int slots = 3, raw = 6, before = 2, rows = 70;  // one-hot block: 4 continuous + type + state
    constexpr int features = raw - 2 + ONE_HOT_TYPE_COUNT + ONE_HOT_STATE_COUNT, feature_pad = 16;
    constexpr int count_column = before + slots * raw, row_stride = count_column + 2;
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
    std::vector<float> rows_f32((size_t) rows * row_stride);
    std::vector<uint16_t> rows_f16(rows_f32.size());
    const float special[] = {1.0e-7f, -3.0e-6f, 70000.0f, -1.0e9f, 1.00390625f, 0.33333334f, 5.9604645e-8f};
    for (int row = 0; row < rows; ++row) {
        float *values = &rows_f32[(size_t) row * row_stride];
        for (int column = 0; column < row_stride; ++column) {
            const float value = uniform(rng);
            values[column] = row < rows / 2 ? f16_bits_to_f32(f32_to_f16_bits(value))
                                            : value * std::ldexp(1.0f, (int) (rng() % 20) - 10);
        }
        if (row >= rows / 2 && row % 5 == 1) values[before + 1] = special[(row / 5) % std::size(special)];
        for (int slot = 0; slot < slots; ++slot) {
            values[before + slot * raw + raw - 2] = (float) (rng() % ONE_HOT_TYPE_COUNT) + (row % 3 == 0 ? 0.75f : 0.0f);
            values[before + slot * raw + raw - 1] = (float) (rng() % ONE_HOT_STATE_COUNT);
        }
        values[count_column] = row % 4 == 0 ? 2.9f : row % 4 == 1 ? -0.5f : (float) (rng() % (slots + 3));
        for (int column = 0; column < row_stride; ++column) {
            rows_f16[(size_t) row * row_stride + column] = f32_to_f16_bits(values[column]);
        }
    }
    float *device_f32 = gpu::device_alloc<float>(device, rows_f32.size(), "rows_f32");
    uint16_t *device_f16 = gpu::device_alloc<uint16_t>(device, rows_f16.size(), "rows_f16");
    gpu::device_upload(device, device_f32, rows_f32);
    gpu::device_upload(device, device_f16, rows_f16);
    const size_t padded = (size_t) spc_slot_input_block_rows(rows) * slots * feature_pad;
    uint16_t *by_block = gpu::device_alloc<uint16_t>(device, padded, "by_block");
    int32_t *counts = gpu::device_alloc<int32_t>(device, rows, "counts");
    // the prepared values of the first row_count rows, row after row ([row][slot][feature_pad])
    const auto prepared_by_row = [&](int row_count) {
        const std::vector<uint16_t> blocks = gpu::device_download(device, by_block, padded);
        const size_t block_rows = SPC_SLOT_INPUT_BLOCK_ROWS;
        std::vector<uint16_t> values((size_t) row_count * slots * feature_pad);
        for (size_t row = 0; row < (size_t) row_count; ++row) {
            for (size_t slot = 0; slot < (size_t) slots; ++slot) {
                const size_t from = (((row / block_rows) * slots + slot) * block_rows + row % block_rows) * feature_pad;
                std::copy_n(&blocks[from], feature_pad, &values[(row * slots + slot) * feature_pad]);
            }
        }
        return values;
    };
    SpcObsBlock obs{.rows = nullptr, .rows_f32 = device_f32, .row_index = nullptr, .row_stride = row_stride,
                    .column_offset = before, .slot_count = slots, .raw_feature_count = raw,
                    .feature_count = features, .one_hot_type_count = ONE_HOT_TYPE_COUNT,
                    .one_hot_state_count = ONE_HOT_STATE_COUNT, .count_column = count_column};
    SPC_CUDA(spc_slot_encoder_prepare_input(device.stream, &obs, rows, feature_pad, by_block, counts));
    std::vector<uint16_t> expected_by_row((size_t) rows * slots * feature_pad, 0);
    std::vector<int32_t> expected_counts(rows);
    for (int row = 0; row < rows; ++row) {
        const float *values = &rows_f32[(size_t) row * row_stride];
        expected_counts[row] = std::clamp((int) values[count_column], 0, slots);
        for (int slot = 0; slot < slots; ++slot) {
            const float *slot_values = values + before + slot * raw;
            uint16_t *out = &expected_by_row[((size_t) row * slots + slot) * feature_pad];
            for (int feature = 0; feature < raw - 2; ++feature) out[feature] = f32_to_bf16_bits(slot_values[feature]);
            const int type = (int) slot_values[raw - 2], state = (int) slot_values[raw - 1];
            for (int index = 0; index < ONE_HOT_TYPE_COUNT; ++index) {
                out[raw - 2 + index] = f32_to_bf16_bits(index == type ? 1.0f : 0.0f);
            }
            for (int index = 0; index < ONE_HOT_STATE_COUNT; ++index) {
                out[raw - 2 + ONE_HOT_TYPE_COUNT + index] = f32_to_bf16_bits(index == state ? 1.0f : 0.0f);
            }
        }
    }
    CHECK_ARRAY_EQ(prepared_by_row(rows), expected_by_row);
    CHECK_ARRAY_EQ(gpu::device_download(device, counts, (size_t) rows), expected_counts);

    // the first half holds f16 values only: there the f32 and the f16 rows give the same prepared input
    const int f16_rows = rows / 2;
    const std::vector<uint16_t> from_f32 = prepared_by_row(f16_rows);
    obs.rows = device_f16;
    obs.rows_f32 = nullptr;
    SPC_CUDA(spc_slot_encoder_prepare_input(device.stream, &obs, f16_rows, feature_pad, by_block, counts));
    CHECK_ARRAY_EQ(prepared_by_row(f16_rows), from_f32);
    // no rows at all is refused
    obs.rows = nullptr;
    CHECK(spc_slot_encoder_prepare_input(device.stream, &obs, rows, feature_pad, by_block, counts) != 0);
    gpu::device_close(device);
}

// spc_slot_encoder_prepare_inputs (every encoder of the policy's observation rows in one pass) against
// spc_slot_encoder_prepare_input for each encoder: the same bits in x_by_block (including the zero rows up to the
// forward block) and the counts. The policy's six blocks in its 824-column rows (feature pads 16 and 32, one-hot
// traffic controls, counts out of range), f16 and float32 rows, with and without a row index (repeats included),
// row counts around the one-pass kernel's 16 rows and the forward blocks' 64; then rows of 823 values (not whole
// 16-byte pieces: one pass per encoder) and refused arguments.
TEST_CASE(all_encoders_prepared_in_one_pass_give_each_encoders_own_preparation) {
    gpu::Device device;
    gpu::device_open(device, 0);
    struct Block {
        int column, slots, raw, type_count, state_count, count_column, feature_pad;
    };
    // ego, context, partner, lane, boundary, traffic control (policy_shape's default layout)
    const Block blocks[] = {{0, 1, 11, 0, 0, -1, 16},      {11, 1, 27, 0, 0, -1, 32},     {38, 20, 11, 0, 0, 820, 16},
                            {258, 35, 10, 0, 0, 821, 16},  {608, 30, 6, 0, 0, 822, 16},   {788, 4, 8, 4, 5, 823, 16}};
    constexpr int encoder_count = (int) std::size(blocks);
    constexpr int max_rows = 4099, physical_rows = 3000;
    std::mt19937 rng(11);
    std::uniform_real_distribution<float> uniform(-2.0f, 2.0f);
    auto make_rows = [&](int row_stride) {
        std::vector<float> values((size_t) physical_rows * row_stride);
        for (float &value : values) value = uniform(rng);
        for (int row = 0; row < physical_rows; ++row) {
            float *row_values = &values[(size_t) row * row_stride];
            for (const Block &block : blocks) {
                if (block.type_count > 0) {
                    for (int slot = 0; slot < block.slots; ++slot) {
                        float *slot_values = row_values + block.column + slot * block.raw;
                        slot_values[block.raw - 2] = (float) (rng() % (block.type_count + 1));   // one past: no one-hot
                        slot_values[block.raw - 1] = (float) (rng() % block.state_count) + 0.5f;
                    }
                }
                if (block.count_column >= 0 && block.count_column < row_stride) {
                    row_values[block.count_column] = (float) ((int) (rng() % (block.slots + 8)) - 3) + 0.25f;
                }
            }
        }
        return values;
    };
    for (const int row_stride : {824, 823}) {
        const std::vector<float> values = make_rows(row_stride);
        std::vector<uint16_t> values_f16(values.size());
        for (size_t i = 0; i < values.size(); ++i) values_f16[i] = f32_to_f16_bits(values[i]);
        float *rows_f32 = gpu::device_alloc<float>(device, values.size(), "rows_f32");
        uint16_t *rows_f16 = gpu::device_alloc<uint16_t>(device, values_f16.size(), "rows_f16");
        gpu::device_upload(device, rows_f32, values);
        gpu::device_upload(device, rows_f16, values_f16);
        std::vector<int32_t> index(max_rows);
        for (int32_t &row : index) row = (int32_t) (rng() % physical_rows);
        int32_t *row_index = gpu::device_alloc<int32_t>(device, index.size(), "row_index");
        gpu::device_upload(device, row_index, index);
        std::array<uint16_t *, encoder_count> one_pass{}, own{};
        std::array<int32_t *, encoder_count> one_pass_counts{}, own_counts{};
        std::array<size_t, encoder_count> x_count{};
        for (int e = 0; e < encoder_count; ++e) {
            x_count[e] = (size_t) spc_slot_input_block_rows(max_rows) * blocks[e].slots * blocks[e].feature_pad;
            one_pass[e] = gpu::device_alloc<uint16_t>(device, x_count[e], "one_pass");
            own[e] = gpu::device_alloc<uint16_t>(device, x_count[e], "own");
            const bool counted = blocks[e].count_column >= 0 && blocks[e].count_column < row_stride;
            one_pass_counts[e] = counted ? gpu::device_alloc<int32_t>(device, max_rows, "one_pass_counts") : nullptr;
            own_counts[e] = counted ? gpu::device_alloc<int32_t>(device, max_rows, "own_counts") : nullptr;
        }
        for (const bool f32 : {false, true}) {
            for (const bool indexed : {false, true}) {
                for (const int rows : {1, 15, 16, 17, 64, 65, 1000, max_rows}) {
                    if (!indexed && rows > physical_rows) continue;
                    std::array<SpcObsBlock, encoder_count> obs{};
                    std::array<int32_t, encoder_count> feature_pad{};
                    for (int e = 0; e < encoder_count; ++e) {
                        const Block &block = blocks[e];
                        const bool counted = own_counts[e] != nullptr;
                        obs[e] = SpcObsBlock{.rows = f32 ? nullptr : rows_f16, .rows_f32 = f32 ? rows_f32 : nullptr,
                                             .row_index = indexed ? row_index : nullptr, .row_stride = row_stride,
                                             .column_offset = block.column, .slot_count = block.slots,
                                             .raw_feature_count = block.raw,
                                             .feature_count = block.type_count > 0
                                                                  ? block.raw - 2 + block.type_count + block.state_count
                                                                  : block.raw,
                                             .one_hot_type_count = block.type_count,
                                             .one_hot_state_count = block.state_count,
                                             .count_column = counted ? block.count_column : -1};
                        feature_pad[e] = block.feature_pad;
                        // stale values must not survive: both outputs start as different garbage
                        SPC_CUDA(cudaMemsetAsync(one_pass[e], 0x5A, x_count[e] * 2, device.stream));
                        SPC_CUDA(cudaMemsetAsync(own[e], 0xA5, x_count[e] * 2, device.stream));
                        SPC_CUDA(spc_slot_encoder_prepare_input(device.stream, &obs[e], rows, feature_pad[e], own[e],
                                                                own_counts[e]));
                    }
                    SPC_CUDA(spc_slot_encoder_prepare_inputs(device.stream, obs.data(), encoder_count, rows,
                                                             feature_pad.data(), one_pass.data(),
                                                             one_pass_counts.data()));
                    for (int e = 0; e < encoder_count; ++e) {
                        const size_t prepared =
                            (size_t) spc_slot_input_block_rows(rows) * blocks[e].slots * blocks[e].feature_pad;
                        CHECK_ARRAY_EQ(gpu::device_download(device, one_pass[e], prepared),
                                       gpu::device_download(device, own[e], prepared));
                        if (own_counts[e] != nullptr) {
                            CHECK_ARRAY_EQ(gpu::device_download(device, one_pass_counts[e], (size_t) rows),
                                           gpu::device_download(device, own_counts[e], (size_t) rows));
                        }
                    }
                }
            }
        }
        if (row_stride == 824) {
            // refused: no encoders, too many, encoders of different rows, an argument spc_slot_encoder_prepare_input
            // refuses
            std::array<SpcObsBlock, SPC_PREPARE_MAX_ENCODERS + 1> obs{};
            std::array<int32_t, SPC_PREPARE_MAX_ENCODERS + 1> feature_pad{};
            std::array<uint16_t *, SPC_PREPARE_MAX_ENCODERS + 1> x{};
            std::array<int32_t *, SPC_PREPARE_MAX_ENCODERS + 1> counts{};
            for (size_t e = 0; e < obs.size(); ++e) {
                obs[e] = SpcObsBlock{.rows = rows_f16, .rows_f32 = nullptr, .row_index = nullptr, .row_stride = 824,
                                     .column_offset = 0, .slot_count = 1, .raw_feature_count = 11, .feature_count = 11,
                                     .one_hot_type_count = 0, .one_hot_state_count = 0, .count_column = -1};
                feature_pad[e] = 16;
                x[e] = one_pass[0];
            }
            CHECK(spc_slot_encoder_prepare_inputs(device.stream, obs.data(), 2, 16, feature_pad.data(), x.data(),
                                                  counts.data()) == 0);
            CHECK(spc_slot_encoder_prepare_inputs(device.stream, obs.data(), 0, 16, feature_pad.data(), x.data(),
                                                  counts.data()) != 0);
            CHECK(spc_slot_encoder_prepare_inputs(device.stream, obs.data(), SPC_PREPARE_MAX_ENCODERS + 1, 16,
                                                  feature_pad.data(), x.data(), counts.data()) != 0);
            obs[1].row_index = row_index;
            CHECK(spc_slot_encoder_prepare_inputs(device.stream, obs.data(), 2, 16, feature_pad.data(), x.data(),
                                                  counts.data()) != 0);
            obs[1].row_index = nullptr;
            feature_pad[1] = 24;
            CHECK(spc_slot_encoder_prepare_inputs(device.stream, obs.data(), 2, 16, feature_pad.data(), x.data(),
                                                  counts.data()) != 0);
        }
    }
    gpu::device_close(device);
}
