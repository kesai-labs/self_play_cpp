// Fused slot encoder kernels (src/gpu/kernels/slot_encoder.cu) against the plain C++ reference
// (src/gpu/reference/slot_encoder_reference.cpp) on random inputs and on the edge cases of the batch layout.
//
// The kernels accumulate on tensor cores, the reference sequentially in float32, so values are compared with a
// tolerance (in bfloat16 steps for rounded outputs); the two kernel paths (with and without stored activations)
// must agree bit for bit.
#include "base/float_formats.hpp"
#include "gpu/device.hpp"
#include "gpu/reference/slot_encoder_reference.hpp"
#include "gpu/slot_encoder_layout.hpp"
#include "tests/harness/test_harness.hpp"

#include <algorithm>
#include <random>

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
    auto fill = [&](std::vector<float> &values, size_t count, float scale, float offset) {
        values.resize(count);
        for (float &value : values) value = offset + scale * normal(rng);
    };
    fill(params.w1, (size_t) width * features, std::sqrt(2.0f / (float) features), 0.0f);
    fill(params.b1, width, 0.1f, 0.0f);
    fill(params.gamma, width, 0.2f, 1.0f);
    fill(params.beta, width, 0.2f, 0.0f);
    fill(params.w2, (size_t) width * width, std::sqrt(2.0f / (float) width), 0.0f);
    fill(params.b2, width, 0.1f, 0.0f);

    data.grad_pooled.resize((size_t) problem.row_count * width);
    for (float &value : data.grad_pooled) value = round_to_bf16(0.01f * normal(rng));

    data.obs_block = SpcObsBlock{
        .rows = nullptr,
        .row_index = nullptr,
        .counts = nullptr,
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
    SpcObsBlock obs{};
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
        .w1_padded = upload(layout.w1_padded, "w1_padded"),
        .b1 = upload(layout.b1, "b1"),
        .gamma = upload(params.gamma, "gamma"),
        .beta = upload(params.beta, "beta"),
        .w2 = upload(layout.w2, "w2"),
        .w2_chunked = upload(layout.w2_chunked, "w2_chunked"),
        .b2 = upload(layout.b2, "b2"),
    };
    on_device.obs = data.obs_block;
    on_device.obs.rows = upload(data.observations, "observations");
    on_device.obs.row_index = data.problem.gather ? upload(data.row_index, "row_index") : nullptr;

    on_device.pooled_row_stride = POOLED_COLUMNS_BEFORE + width + POOLED_COLUMNS_AFTER;
    on_device.pooled_column_offset = POOLED_COLUMNS_BEFORE;
    size_t pooled_count = (size_t) rows * on_device.pooled_row_stride;
    on_device.pooled = gpu::device_alloc<uint16_t>(device, pooled_count, "pooled");
    on_device.pooled_no_store = gpu::device_alloc<uint16_t>(device, pooled_count, "pooled_no_store");
    on_device.normed = gpu::device_alloc<uint16_t>(device, (size_t) rows * slots * width, "normed");
    on_device.argmax = gpu::device_alloc<uint8_t>(device, (size_t) rows * width, "argmax");

    std::vector<uint16_t> grad_pooled_wide(pooled_count, f32_to_bf16_bits(123.0f));  // poison outside the block
    for (int row = 0; row < rows; ++row) {
        for (int out = 0; out < width; ++out) {
            grad_pooled_wide[(size_t) row * on_device.pooled_row_stride + POOLED_COLUMNS_BEFORE + out] =
                f32_to_bf16_bits(data.grad_pooled[(size_t) row * width + out]);
        }
    }
    on_device.grad_pooled = upload(grad_pooled_wide, "grad_pooled");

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
    SPC_CUDA(spc_slot_encoder_forward(device.stream, &on_device.weights, &on_device.obs, rows, pooled_out,
                                      on_device.pooled_row_stride, on_device.normed, on_device.argmax));
    SPC_CUDA(spc_slot_encoder_forward(device.stream, &on_device.weights, &on_device.obs, rows, pooled_no_store_out,
                                      on_device.pooled_row_stride, nullptr, nullptr));
    size_t pooled_count = (size_t) rows * on_device.pooled_row_stride;
    std::vector<uint16_t> pooled_wide = gpu::device_download(device, on_device.pooled, pooled_count);
    std::vector<uint16_t> pooled_no_store_wide = gpu::device_download(device, on_device.pooled_no_store, pooled_count);
    std::vector<uint16_t> normed = gpu::device_download(device, on_device.normed, (size_t) rows * slots * width);
    std::vector<uint8_t> argmax = gpu::device_download(device, on_device.argmax, (size_t) rows * width);

    // the two kernel paths agree bit for bit, and neither writes outside its column block
    CHECK_ARRAY_EQ(pooled_wide, pooled_no_store_wide);

    // The update's path: rows gathered into contiguous memory and counts taken from an extracted array give the
    // same bits as following row_index and reading the count column inside the kernel.
    {
        uint16_t *gathered = gpu::device_alloc<uint16_t>(device, (size_t) rows * data.row_stride, "gathered");
        if (problem.gather) {
            SPC_CUDA(spc_gather_observation_rows(device.stream, on_device.obs.rows, on_device.obs.row_index, rows,
                                                 data.row_stride, gathered));
        } else {
            SPC_CUDA(cudaMemcpyAsync(gathered, on_device.obs.rows, (size_t) rows * data.row_stride * sizeof(uint16_t),
                                     cudaMemcpyDeviceToDevice, device.stream));
        }
        SpcObsBlock contiguous = on_device.obs;
        contiguous.rows = gathered;
        contiguous.row_index = nullptr;
        if (problem.has_count_column) {
            int32_t *counts = gpu::device_alloc<int32_t>(device, rows, "counts");
            SPC_CUDA(spc_extract_slot_counts(device.stream, gathered, rows, data.row_stride, contiguous.count_column,
                                             slots, counts));
            contiguous.counts = counts;
            CHECK_ARRAY_EQ(gpu::device_download(device, counts, rows),
                           std::vector<int32_t>(data.valid_counts.begin(), data.valid_counts.end()));
        }
        uint16_t *pooled_contiguous = gpu::device_alloc<uint16_t>(device, pooled_count, "pooled_contiguous");
        SPC_CUDA(spc_slot_encoder_forward(device.stream, &on_device.weights, &contiguous, rows,
                                          pooled_contiguous + on_device.pooled_column_offset,
                                          on_device.pooled_row_stride, nullptr, nullptr));
        CHECK_ARRAY_EQ(gpu::device_download(device, pooled_contiguous, pooled_count), pooled_wide);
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
    reference::slot_encoder_backward(data.params, data.inputs, data.valid_counts, rows, slots, kernel_state,
                                     data.grad_pooled, expected_grads);

    SPC_CUDA(spc_slot_encoder_backward(device.stream, &on_device.weights, &on_device.obs, rows,
                                       on_device.grad_pooled + on_device.pooled_column_offset,
                                       on_device.pooled_row_stride, on_device.normed, on_device.argmax,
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
        std::vector<float> actual = gpu::device_download(device, check.device_pointer, check.expected->size());
        double error = max_error_relative_to_peak(actual, *check.expected);
        if (error > check.tolerance) {
            test::note(std::format("{}: grad {} differs by {:.4f} of its peak", label, check.name, error));
        }
        CHECK(error <= check.tolerance);
    }
    // a second backward call adds to the buffers instead of overwriting them
    SPC_CUDA(spc_slot_encoder_backward(device.stream, &on_device.weights, &on_device.obs, rows,
                                       on_device.grad_pooled + on_device.pooled_column_offset,
                                       on_device.pooled_row_stride, on_device.normed, on_device.argmax,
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

TEST_CASE(invalid_shapes_are_rejected_before_launch) {
    gpu::Device device;
    gpu::device_open(device, 0);
    SpcSlotEncoderWeights weights{};
    weights.width = 512;
    weights.feature_pad = 16;
    SpcObsBlock obs{};
    obs.slot_count = 4;
    obs.feature_count = 8;
    uint16_t dummy = 0;
    CHECK(spc_slot_encoder_forward(device.stream, &weights, &obs, 16, &dummy, 512, nullptr, nullptr) != 0);
    weights.width = 256;
    obs.feature_count = 20;  // wider than the feature tile
    CHECK(spc_slot_encoder_forward(device.stream, &weights, &obs, 16, &dummy, 256, nullptr, nullptr) != 0);
    obs.feature_count = 8;
    obs.slot_count = 300;    // the arg-max slot is stored in one byte
    CHECK(spc_slot_encoder_forward(device.stream, &weights, &obs, 16, &dummy, 256, nullptr, nullptr) != 0);
    CHECK(!gpu::slot_encoder_shape_supported(256, 17));
    CHECK(gpu::slot_encoder_shape_supported(128, 27));
    gpu::device_close(device);
}
