// The policy's forward and backward passes against PyTorch (golden files from tools/export_policy_goldens.py).
//
// Measured on 2026-11-20 (RTX 5090, CUDA 13.0.2, reference torch 2.12.0+cu130), released checkpoint, 512 rows:
//   forward    logits and values bit-identical to PyTorch for every row
//   backward   trunk and head weights, slot encoder weights and all bf16 biases bit-identical; float32 sums
//              (LayerNorm weights, head biases) equal to 5e-7 of the tensor's peak (reduction order)
//   exception  the weights of the ego and context encoders: about 60 % of the elements bit-identical, the rest one
//              bfloat16 step apart (up to 0.7 % of the peak). The reference runs these two encoders as dense
//              PyTorch layers, whose weight gradient is a cuBLAS bf16 product with few rows (m = 11 or 27), and
//              cuBLAS does not round that shape exactly (checked against a float64 product: 29 % of the elements
//              exact). This trainer runs them through the fused kernels, which accumulate in float32 and round
//              once.
// The tolerances below encode exactly that, so a change in any kernel shows up here.
#include "base/float_formats.hpp"
#include "policy/policy_io.hpp"
#include "tests/policy/golden_file.hpp"

#include <cmath>
#include <cstdlib>

namespace {

using namespace spc;

struct Fixture {
    golden::GoldenFile golden_file;
    gpu::Device device;
    Policy policy;
    int row_count = 0;
    uint16_t *observations = nullptr;  // device f16 [rows][row_float_count]
};

void open_fixture(Fixture &fixture, const char *golden_path) {
    fixture.golden_file = golden::open(golden_path);
    gpu::device_open(fixture.device, 0);
    PolicyShape shape = golden::policy_shape(fixture.golden_file);
    policy_create(fixture.device, fixture.policy, shape);
    auto params = policy_params_from_file(fixture.policy.layout, fixture.golden_file.file, "param/");
    if (!params) test::note(params.error());
    REQUIRE(params.has_value());
    policy_upload_params(fixture.device, fixture.policy, *params);

    std::vector<uint16_t> observations = golden::tensor<uint16_t>(fixture.golden_file, "obs", "F16");
    fixture.row_count = golden::metadata_int(fixture.golden_file, "row_count");
    REQUIRE(observations.size() == (size_t) fixture.row_count * shape.observation.row_float_count);
    fixture.observations = gpu::device_alloc<uint16_t>(fixture.device, observations.size(), "observations");
    gpu::device_upload(fixture.device, fixture.observations, observations);
}

struct ErrorStats {
    double max_abs = 0.0;
    double peak = 0.0;          // largest |expected|
    double cosine = 1.0;
    double exact_fraction = 0.0;  // share of elements with identical bits
    double relative_to_peak() const { return peak > 0.0 ? max_abs / peak : max_abs; }
};

ErrorStats error_stats(const std::vector<float> &actual, const std::vector<float> &expected) {
    ErrorStats stats;
    double dot = 0.0, actual_norm = 0.0, expected_norm = 0.0;
    size_t exact_count = 0;
    for (size_t index = 0; index < expected.size(); ++index) {
        exact_count += f32_bits(actual[index]) == f32_bits(expected[index]);
        stats.max_abs = std::max(stats.max_abs, (double) std::abs(actual[index] - expected[index]));
        stats.peak = std::max(stats.peak, (double) std::abs(expected[index]));
        dot += (double) actual[index] * expected[index];
        actual_norm += (double) actual[index] * actual[index];
        expected_norm += (double) expected[index] * expected[index];
    }
    if (actual_norm > 0.0 && expected_norm > 0.0) stats.cosine = dot / std::sqrt(actual_norm * expected_norm);
    stats.exact_fraction = expected.empty() ? 1.0 : (double) exact_count / (double) expected.size();
    return stats;
}

void check_forward(const char *golden_path) {
    Fixture fixture;
    open_fixture(fixture, golden_path);
    const PolicyShape &shape = fixture.policy.shape;
    const int rows = fixture.row_count;

    InferenceWorkspace inference;
    inference_workspace_create(fixture.device, inference, shape, rows);
    policy_forward_inference(fixture.device, fixture.policy, inference, fixture.observations, nullptr, rows);
    std::vector<float> logits = gpu::device_download(fixture.device, inference.logits, (size_t) rows * shape.sizes.action_count);
    std::vector<float> values = gpu::device_download(fixture.device, inference.values, rows);

    std::vector<float> expected_logits = golden::f32(fixture.golden_file, "infer/logits");
    std::vector<float> expected_values = golden::f32(fixture.golden_file, "infer/values");
    ErrorStats logits_stats = error_stats(logits, expected_logits);
    ErrorStats values_stats = error_stats(values, expected_values);
    test::note(std::format("{}: logits max abs error {:.3e} (peak {:.3f}, {:.1f} % bit-identical), values max abs "
                           "error {:.3e} (peak {:.3f}, {:.1f} % bit-identical)",
                           golden_path, logits_stats.max_abs, logits_stats.peak, 100.0 * logits_stats.exact_fraction,
                           values_stats.max_abs, values_stats.peak, 100.0 * values_stats.exact_fraction));
    // One differing bfloat16 rounding somewhere upstream moves an output by a few thousandths of its scale.
    CHECK(logits_stats.max_abs <= 2e-3 * logits_stats.peak + 2e-3);
    CHECK(values_stats.max_abs <= 2e-3 * values_stats.peak + 2e-3);
    CHECK(logits_stats.exact_fraction >= 0.97);
    CHECK(values_stats.exact_fraction >= 0.97);

    // PyTorch itself: the path with stored activations gives the same outputs as the inference path
    CHECK_ARRAY_EQ(golden::f32(fixture.golden_file, "train/logits"), expected_logits);
    CHECK_ARRAY_EQ(golden::f32(fixture.golden_file, "train/values"), expected_values);

    // and so does ours, bit for bit, for both networks
    TrainWorkspace train;
    train_workspace_create(fixture.device, train, shape, rows);
    policy_prepare_chunk(fixture.device, fixture.policy, train, fixture.observations, nullptr, rows);
    policy_forward_train(fixture.device, fixture.policy, Network::actor, train, rows);
    CHECK_ARRAY_EQ(gpu::device_download(fixture.device, train.head_out, logits.size()), logits);
    policy_forward_train(fixture.device, fixture.policy, Network::critic, train, rows);
    CHECK_ARRAY_EQ(gpu::device_download(fixture.device, train.head_out, values.size()), values);

    // A gathered subset of rows gives the same rows of output. Not bit for bit: cuBLAS picks its float32 summation
    // order by matrix shape, so the head's output for a row depends on the batch size in the last bits.
    std::vector<int32_t> row_index;
    for (int row = rows - 1; row >= 0; row -= 3) row_index.push_back(row);
    int32_t *device_row_index = gpu::device_alloc<int32_t>(fixture.device, row_index.size(), "row_index");
    gpu::device_upload(fixture.device, device_row_index, row_index);
    policy_forward_inference(fixture.device, fixture.policy, inference, fixture.observations, device_row_index,
                             (int) row_index.size());
    std::vector<float> gathered_values = gpu::device_download(fixture.device, inference.values, row_index.size());
    std::vector<float> expected_gathered;
    for (int32_t row : row_index) expected_gathered.push_back(values[row]);
    CHECK_ARRAY_NEAR(gathered_values, expected_gathered, (test::Tolerance{.abs = 1e-5, .rel = 1e-5}));
    // the training path gathers the same rows into its chunk
    policy_prepare_chunk(fixture.device, fixture.policy, train, fixture.observations, device_row_index,
                         (int) row_index.size());
    policy_forward_train(fixture.device, fixture.policy, Network::critic, train, (int) row_index.size());
    CHECK_ARRAY_EQ(gpu::device_download(fixture.device, train.head_out, row_index.size()), gathered_values);
    gpu::device_close(fixture.device);
}

// forward_is_bit_identical: the released checkpoint's forward pass has no differing rounding on the golden rows,
// so its gradients can be held to the tight tolerance. The small random network has one row whose value differs by
// a bfloat16 step in the ego/context encoders, which moves every gradient of the critic a little.
void check_backward(const char *golden_path, bool forward_is_bit_identical) {
    Fixture fixture;
    open_fixture(fixture, golden_path);
    const PolicyShape &shape = fixture.policy.shape;
    const int rows = fixture.row_count;
    TrainWorkspace train;
    train_workspace_create(fixture.device, train, shape, rows);

    std::vector<float> grad_logits = golden::f32(fixture.golden_file, "ppo/grad_logits");
    std::vector<float> grad_values = golden::f32(fixture.golden_file, "ppo/grad_values");
    policy_prepare_chunk(fixture.device, fixture.policy, train, fixture.observations, nullptr, rows);
    policy_forward_train(fixture.device, fixture.policy, Network::actor, train, rows);
    gpu::device_upload(fixture.device, train.grad_head_out, grad_logits);
    policy_backward(fixture.device, fixture.policy, Network::actor, train, rows);
    policy_forward_train(fixture.device, fixture.policy, Network::critic, train, rows);
    gpu::device_upload(fixture.device, train.grad_head_out, grad_values);
    policy_backward(fixture.device, fixture.policy, Network::critic, train, rows);

    std::vector<float> grads = gpu::device_download(fixture.device, fixture.policy.grads, fixture.policy.layout.total_count);
    double worst_relative = 0.0, worst_cosine = 1.0;
    std::string worst_relative_name, worst_cosine_name;
    for (const ParamTensor &tensor : fixture.policy.layout.tensors) {
        std::vector<float> expected = golden::f32(fixture.golden_file, "grad/" + tensor.name);
        REQUIRE((int64_t) expected.size() == tensor.element_count);
        std::vector<float> actual(grads.begin() + tensor.offset, grads.begin() + tensor.offset + tensor.element_count);
        ErrorStats stats = error_stats(actual, expected);
        // see the file comment: the dense-in-PyTorch encoders' weights are the one place with bf16-step differences
        bool dense_in_reference = (tensor.name.contains(".ego_encoder.") || tensor.name.contains(".context_encoder.")) &&
                                  (tensor.name.ends_with(".0.weight") || tensor.name.ends_with(".3.weight"));
        bool tight = forward_is_bit_identical && !dense_in_reference;
        double peak_tolerance = tight ? 1e-3 : 1e-2;
        double min_cosine = tight ? 0.9999999 : 0.99999;
        if (stats.relative_to_peak() > worst_relative) {
            worst_relative = stats.relative_to_peak();
            worst_relative_name = tensor.name;
        }
        if (stats.cosine < worst_cosine) {
            worst_cosine = stats.cosine;
            worst_cosine_name = tensor.name;
        }
        if (getenv("SPC_TEST_VERBOSE") != nullptr || stats.relative_to_peak() > peak_tolerance || stats.cosine < min_cosine) {
            test::note(std::format("{:<48} error {:.2e} of peak {:.3e}, cosine {:.7f}, {:5.1f} % bit-identical",
                                   tensor.name, stats.relative_to_peak(), stats.peak, stats.cosine,
                                   100.0 * stats.exact_fraction));
        }
        CHECK(stats.relative_to_peak() <= peak_tolerance);
        CHECK(stats.cosine >= min_cosine);
    }
    test::note(std::format("{}: worst gradient error {:.4f} of peak ({}), worst cosine {:.6f} ({})", golden_path,
                           worst_relative, worst_relative_name, worst_cosine, worst_cosine_name));
    gpu::device_close(fixture.device);
}

}  // namespace

TEST_CASE(parameter_layout_matches_the_state_dict_of_the_released_checkpoint) {
    golden::GoldenFile golden_file = golden::open(golden::FULL_PATH);
    PolicyShape shape = golden::policy_shape(golden_file);
    ParamLayout layout = param_layout(shape);
    CHECK_EQ(shape.concat_width, 1152);
    CHECK_EQ(layout.tensors.size(), (size_t) 92);
    CHECK_EQ(layout.total_count, (int64_t) 7616013);
    CHECK(policy_params_from_file(layout, golden_file.file, "param/").has_value());
    // every parameter tensor of the file is one of ours
    size_t file_param_count = 0;
    for (const TensorEntry &entry : golden_file.file.tensors) file_param_count += entry.name.starts_with("param/");
    CHECK_EQ(file_param_count, layout.tensors.size());

    PolicyFlops flops = policy_matmul_flops_per_transition(shape);
    CHECK_EQ(flops.forward, 37656064.0);
}

TEST_CASE(forward_matches_pytorch_small_network) { check_forward(golden::SMALL_PATH); }
TEST_CASE(forward_matches_pytorch_released_checkpoint) { check_forward(golden::FULL_PATH); }
TEST_CASE(backward_matches_pytorch_small_network) { check_backward(golden::SMALL_PATH, false); }
TEST_CASE(backward_matches_pytorch_released_checkpoint) { check_backward(golden::FULL_PATH, true); }
