// The policy's forward and backward passes against the small networks of tests/golden/policy/. The committed outputs
// are PyTorch's (tools/export_policy_goldens.py, removed 2026-11-25; git history), so the measurements below are
// against PyTorch. Golden update mode (SPC_UPDATE_GOLDENS=1, tools/regenerate_goldens.sh): open_fixture first writes a
// file's forward outputs and the gradients of one backward pass from its loss gradients (write_outputs_once); the files
// then pin this code's earlier results. The same checks at the production sizes read 420 MB of files outside git
// (tests/golden_large/) and went on 2026-11-25; the production shapes of the products are tested against host
// references in tests/gpu, the production layout in test_policy_init.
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
//
// On another GPU model than the one the golden file was computed on, cuBLAS and the kernels' block partitioning
// (which follows the SM count) add in a different order. Measured on an RTX PRO 6000 Blackwell against the RTX 5090
// goldens: outputs differ in the last float32 bits (logits 8e-6 at a peak of 109), bf16-rounded gradients are 82 to
// 97 % bit-identical and at most one bf16 step apart. The bit-identity requirements therefore apply only on the
// golden's GPU model; elsewhere the loose tolerances do.
#include "base/float_formats.hpp"
#include "policy/policy_io.hpp"
#include "tests/policy/golden_file.hpp"
#include "tests/policy/shared_network_twin.hpp"

#include <cmath>
#include <cstdlib>
#include <set>
#include <string>

namespace {

using namespace spc;

struct Fixture {
    golden::GoldenFile golden_file;
    gpu::Device device;
    Policy policy;
    bool same_gpu_model_as_golden = false;
    int row_count = 0;
    uint16_t *observations = nullptr;  // device f16 [rows][row_float_count]
};

// fp32_heads: the heads' precision instead of the golden file's (the parameters are the same tensors either way)
void load_fixture(Fixture &fixture, const char *golden_path, const bool *fp32_heads = nullptr) {
    fixture.golden_file = golden::open(golden_path);
    gpu::device_open(fixture.device, 0);
    fixture.same_gpu_model_as_golden = fixture.device.name == golden::gpu_name(fixture.golden_file);
    if (!fixture.same_gpu_model_as_golden) {
        test::note(std::format("this GPU is a {}, the golden file was computed on a {}: bit-identity is not required",
                               fixture.device.name, golden::gpu_name(fixture.golden_file)));
    }
    PolicyShape shape = golden::policy_shape(fixture.golden_file);
    if (fp32_heads != nullptr && shape.design.fp32_heads != *fp32_heads) {
        PolicyDesign design = shape.design;
        design.fp32_heads = *fp32_heads;
        shape = policy_shape(shape.observation, shape.sizes, design);
    }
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

// Golden update mode: a golden file's outputs from this code, once per file and process. The forward outputs (infer/*;
// train/* the same, the training path gives them bit for bit; the encoders' outputs in front of the trunk's activation,
// behind it for a ReLU trunk, where this code keeps no other copy and the checks compare behind it) and the gradients of
// one backward pass of each network from the file's loss gradients (grad/*). test_ppo_update afterwards replaces
// policy_small's gradient by its minibatch's (CTest DEPENDS).
void write_outputs_once(const char *golden_path) {
    static std::set<std::string> written;
    if (!written.insert(golden_path).second) return;
    Fixture fixture;
    load_fixture(fixture, golden_path);
    const PolicyShape &shape = fixture.policy.shape;
    const int rows = fixture.row_count;
    std::vector<golden::TensorBytes> outputs;
    InferenceWorkspace inference;
    inference_workspace_create(fixture.device, inference, shape, rows);
    policy_forward_inference(fixture.device, fixture.policy, inference, fixture.observations, nullptr, rows);
    const std::vector<float> logits =
        gpu::device_download(fixture.device, inference.logits, (size_t) rows * shape.sizes.action_count);
    const std::vector<float> values = gpu::device_download(fixture.device, inference.values, rows);
    for (const char *name : {"infer/logits", "train/logits"}) outputs.push_back(golden::f32_output(name, logits));
    for (const char *name : {"infer/values", "train/values"}) outputs.push_back(golden::f32_output(name, values));

    TrainWorkspace train;
    train_workspace_create(fixture.device, train, shape, rows);
    policy_prepare_chunk(fixture.device, fixture.policy, train, fixture.observations, nullptr, rows);
    const std::vector<float> grad_logits = golden::f32(fixture.golden_file, "ppo/grad_logits");
    const std::vector<float> grad_values = golden::f32(fixture.golden_file, "ppo/grad_values");
    const size_t concat_count = (size_t) rows * shape.concat_width;
    const auto concat_output = [&](const char *name, uint16_t *device_concat) {
        if (fixture.golden_file.file.find(name) == nullptr) return;  // policy_small holds none
        std::vector<float> concat;
        for (uint16_t bits : gpu::device_download(fixture.device, device_concat, concat_count)) {
            concat.push_back(bf16_bits_to_f32(bits));
        }
        outputs.push_back(golden::f32_output(name, concat));
    };
    if (shape.design.shared_network) {
        policy_forward_train_shared(fixture.device, fixture.policy, train, rows);
        concat_output("train/actor_concat", train.trunk_in[0]);
        gpu::device_upload(fixture.device, train.grad_head_out, grad_logits);
        gpu::device_upload(fixture.device, train.critic_grad_head_out, grad_values);
        policy_backward_shared(fixture.device, fixture.policy, train, rows);
    } else {
        const bool relu = shape.design.trunk_activation == TrunkActivation::relu;
        for (Network network : {Network::actor, Network::critic}) {
            const bool actor = network == Network::actor;
            policy_forward_train(fixture.device, fixture.policy, network, train, rows);
            concat_output(actor ? "train/actor_concat" : "train/critic_concat", relu ? train.trunk_in[0] : train.concat);
            gpu::device_upload(fixture.device, train.grad_head_out, actor ? grad_logits : grad_values);
            policy_backward(fixture.device, fixture.policy, network, train, rows);
        }
    }
    const std::vector<float> grads =
        gpu::device_download(fixture.device, fixture.policy.grads, fixture.policy.layout.total_count);
    for (const ParamTensor &tensor : fixture.policy.layout.tensors) {
        outputs.push_back(golden::f32_output(
            "grad/" + tensor.name,
            std::vector<float>(grads.begin() + tensor.offset, grads.begin() + tensor.offset + tensor.element_count)));
    }
    golden::write_outputs(golden_path, outputs, fixture.device.name);
    gpu::device_close(fixture.device);
}

// A golden file's fixture; in the golden update mode the file's outputs are written first.
void open_fixture(Fixture &fixture, const char *golden_path, const bool *fp32_heads = nullptr) {
    if (test::updating_goldens()) write_outputs_once(golden_path);
    load_fixture(fixture, golden_path, fp32_heads);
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
    double logits_bound = 2e-3 * logits_stats.peak + 2e-3;
    double values_bound = 2e-3 * values_stats.peak + 2e-3;
    if (!shape.design.fp32_heads && !fixture.same_gpu_model_as_golden) {
        // With bf16 heads an output is itself a bf16 value, and cuBLASLt's product for the logits is not exactly
        // rounded at a golden file's row count (PLAN.md section 12, item 9): which of the values it rounds the
        // other way depends on the GPU model. Such an output lies one bf16 step from the golden's, at most 2^-7 of
        // its magnitude. Seen on the RTX PRO 6000 against the RTX 5090's file (2026-11-22, job 6939): 25 % of the
        // logits one step off (3.9e-3 at a peak of 0.645), every value bit-identical.
        logits_bound += logits_stats.peak / 128.0;
        values_bound += values_stats.peak / 128.0;
    }
    CHECK(logits_stats.max_abs <= logits_bound);
    CHECK(values_stats.max_abs <= values_bound);
    if (fixture.same_gpu_model_as_golden) {
        CHECK(logits_stats.exact_fraction >= 0.97);
        CHECK(values_stats.exact_fraction >= 0.97);
    }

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
// loose_peak_tolerance, loose_min_cosine: the bounds where the tight ones do not apply (the defaults are what one
// differing bf16 step in the forward pass costs; a golden file whose PyTorch gradients are themselves less exact
// names its own).
void check_backward(const char *golden_path, bool forward_is_bit_identical, double loose_peak_tolerance = 1e-2,
                    double loose_min_cosine = 0.99999) {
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
        bool tight = forward_is_bit_identical && !dense_in_reference && fixture.same_gpu_model_as_golden;
        double peak_tolerance = tight ? 1e-3 : loose_peak_tolerance;
        double min_cosine = tight ? 0.9999999 : loose_min_cosine;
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

// ---- the second network design (ReLU trunk, RMSNorm encoders) and its parts
//
// How close which golden file can be matched (measured 2026-11-21 on the goldens' RTX 5090):
//   - small_relu: the reference's own ReLU trunk with its fused slot encoder, held to the same tolerances as the
//     small GELU file (check_forward, check_backward): logits bit-identical for every row, values for all rows but
//     the one that differs in the ego/context encoders, all trunk gradients of the actor bit-identical.
//   - the files whose reference encoders are PyTorch modules (an RMSNorm exists only there). PyTorch's modules and
//     the reference's fused kernels are themselves that far apart: cuBLAS does not round the products of the few
//     input features exactly. The two files with the reference's own LayerNorm model show by how much, for kernels
//     that match the fused path bit for bit, and the RMSNorm files are as close:
//                      encoder outputs: identical / within one bf16 step   gradients: worst cosine, worst error
//       small_dense    92.0 % / 97.6 %                                     0.9852, 24 % of the tensor's peak
//       full_dense     93.6 % / 97.2 %                                     0.9969, 19 %
//       small_rms      92.1 % / 97.7 %                                     0.9909, 19 %
//       small_design2  93.0 % / 98.3 %                                     0.9936, 15 %
//       full_design2   95.5 % / 98.2 %                                     0.9958, 11 %
//     The gradients are sums over the rows of terms with both signs (random advantages), which multiplies the
//     relative size of those one-step differences by about ten; that is the whole distance, not a property of any
//     tensor. A wrong forward formula would leave a few percent of the encoder outputs identical instead of 90.
//     The backward formula of the RMSNorm is also checked as a derivative (tests/gpu/test_slot_encoder.cpp).
//   small_dense and small_rms existed only for these measurements and went on 2026-11-26 with their test cases (the
//   full_* files on 2026-11-25). After a regeneration the remaining files hold this code's outputs, and these
//   tolerances are loose bounds around exact equality.
struct DesignStats {
    ErrorStats logits, values;
    double concat_exact_fraction = 1.0;   // encoder outputs with identical bits (worse of the two networks)
    double concat_one_step_fraction = 1.0;  // ... identical or one bf16 step apart
    double concat_worst_relative = 0.0;   // largest |difference| over the largest |expected| of the matrix
    double worst_gradient_error = 0.0;    // over all parameter tensors: max |difference| / largest |expected|
    double worst_gradient_cosine = 1.0;
    std::string worst_gradient_name, worst_cosine_name;
};

DesignStats measure_design(const char *golden_path) {
    Fixture fixture;
    open_fixture(fixture, golden_path);
    const PolicyShape &shape = fixture.policy.shape;
    const int rows = fixture.row_count;
    const bool relu = shape.design.trunk_activation == TrunkActivation::relu;
    DesignStats stats;

    InferenceWorkspace inference;
    inference_workspace_create(fixture.device, inference, shape, rows);
    policy_forward_inference(fixture.device, fixture.policy, inference, fixture.observations, nullptr, rows);
    const std::vector<float> logits =
        gpu::device_download(fixture.device, inference.logits, (size_t) rows * shape.sizes.action_count);
    const std::vector<float> values = gpu::device_download(fixture.device, inference.values, rows);
    stats.logits = error_stats(logits, golden::f32(fixture.golden_file, "infer/logits"));
    stats.values = error_stats(values, golden::f32(fixture.golden_file, "infer/values"));

    TrainWorkspace train;
    train_workspace_create(fixture.device, train, shape, rows);
    policy_prepare_chunk(fixture.device, fixture.policy, train, fixture.observations, nullptr, rows);
    const std::vector<float> grad_logits = golden::f32(fixture.golden_file, "ppo/grad_logits");
    const std::vector<float> grad_values = golden::f32(fixture.golden_file, "ppo/grad_values");
    for (Network network : {Network::actor, Network::critic}) {
        const bool actor = network == Network::actor;
        policy_forward_train(fixture.device, fixture.policy, network, train, rows);
        // the training path gives the inference path's outputs bit for bit, in every design
        CHECK_ARRAY_EQ(gpu::device_download(fixture.device, train.head_out, actor ? logits.size() : values.size()),
                       actor ? logits : values);

        // The encoders' outputs against PyTorch's, as bf16 bit patterns. PyTorch's are the values in front of the
        // trunk's first activation; with a ReLU trunk ours went through that ReLU already.
        const size_t concat_count = (size_t) rows * shape.concat_width;
        const std::vector<uint16_t> ours =
            gpu::device_download(fixture.device, relu ? train.trunk_in[0] : train.concat, concat_count);
        const std::vector<float> theirs =
            golden::f32(fixture.golden_file, actor ? "train/actor_concat" : "train/critic_concat");
        REQUIRE(theirs.size() == concat_count);
        size_t exact = 0, within_one_step = 0;
        double worst = 0.0, peak = 0.0;
        for (size_t index = 0; index < concat_count; ++index) {
            const float expected_value = relu ? std::max(theirs[index], 0.0f) : theirs[index];
            const uint16_t expected_bits = f32_to_bf16_bits(expected_value);
            REQUIRE(bf16_bits_to_f32(expected_bits) == expected_value);  // PyTorch's values are bf16 values
            // bf16 bit patterns of one sign are ordered like the magnitudes, so their difference counts steps; the
            // two zeros count as equal
            const bool both_zero = (ours[index] & 0x7FFFu) == 0 && (expected_bits & 0x7FFFu) == 0;
            const bool same_sign = ((ours[index] ^ expected_bits) & 0x8000u) == 0;
            const int steps = both_zero ? 0 : same_sign ? std::abs((int) ours[index] - (int) expected_bits) : 1000;
            exact += steps == 0;
            within_one_step += steps <= 1;
            worst = std::max(worst, (double) std::abs(bf16_bits_to_f32(ours[index]) - expected_value));
            peak = std::max(peak, (double) std::abs(expected_value));
        }
        stats.concat_exact_fraction = std::min(stats.concat_exact_fraction, (double) exact / (double) concat_count);
        stats.concat_one_step_fraction =
            std::min(stats.concat_one_step_fraction, (double) within_one_step / (double) concat_count);
        stats.concat_worst_relative = std::max(stats.concat_worst_relative, worst / peak);

        gpu::device_upload(fixture.device, train.grad_head_out, actor ? grad_logits : grad_values);
        policy_backward(fixture.device, fixture.policy, network, train, rows);
    }

    const std::vector<float> grads =
        gpu::device_download(fixture.device, fixture.policy.grads, fixture.policy.layout.total_count);
    for (const ParamTensor &tensor : fixture.policy.layout.tensors) {
        const std::vector<float> expected = golden::f32(fixture.golden_file, "grad/" + tensor.name);
        REQUIRE((int64_t) expected.size() == tensor.element_count);
        const std::vector<float> actual(grads.begin() + tensor.offset, grads.begin() + tensor.offset + tensor.element_count);
        const ErrorStats tensor_stats = error_stats(actual, expected);
        if (getenv("SPC_TEST_VERBOSE") != nullptr) {
            test::note(std::format("{:<48} error {:.2e} of peak {:.3e}, cosine {:.7f}, {:5.1f} % bit-identical",
                                   tensor.name, tensor_stats.relative_to_peak(), tensor_stats.peak, tensor_stats.cosine,
                                   100.0 * tensor_stats.exact_fraction));
        }
        if (tensor_stats.relative_to_peak() > stats.worst_gradient_error) {
            stats.worst_gradient_error = tensor_stats.relative_to_peak();
            stats.worst_gradient_name = tensor.name;
        }
        if (tensor_stats.cosine < stats.worst_gradient_cosine) {
            stats.worst_gradient_cosine = tensor_stats.cosine;
            stats.worst_cosine_name = tensor.name;
        }
    }
    // every parameter gradient of the golden file is one of ours (an RMSNorm file has no norm biases)
    size_t golden_gradient_count = 0;
    for (const TensorEntry &entry : fixture.golden_file.file.tensors) golden_gradient_count += entry.name.starts_with("grad/");
    CHECK_EQ(golden_gradient_count, fixture.policy.layout.tensors.size());

    test::note(std::format(
        "{}: logits error {:.2e} of peak {:.2f} ({:.1f} % bit-identical), values error {:.2e} of peak {:.2f} ({:.1f} % "
        "bit-identical); encoder outputs {:.2f} % bit-identical, {:.3f} % within one bf16 step, worst {:.2e} of the "
        "peak; gradients: worst error {:.2e} of the peak ({}), worst cosine {:.7f} ({})",
        golden_path, stats.logits.max_abs, stats.logits.peak, 100.0 * stats.logits.exact_fraction, stats.values.max_abs,
        stats.values.peak, 100.0 * stats.values.exact_fraction, 100.0 * stats.concat_exact_fraction,
        100.0 * stats.concat_one_step_fraction, stats.concat_worst_relative, stats.worst_gradient_error,
        stats.worst_gradient_name, stats.worst_gradient_cosine, stats.worst_cosine_name));
    gpu::device_close(fixture.device);
    return stats;
}

}  // namespace

// The tolerances for a golden file computed with PyTorch-module encoders (see above).
void check_design_against_module_encoders(const char *golden_path) {
    const DesignStats stats = measure_design(golden_path);
    CHECK(stats.logits.max_abs <= 2e-2 * stats.logits.peak + 2e-3);
    CHECK(stats.values.max_abs <= 2e-2 * stats.values.peak + 2e-3);
    CHECK(stats.concat_exact_fraction >= 0.88);
    CHECK(stats.concat_one_step_fraction >= 0.95);
    CHECK(stats.concat_worst_relative <= 2e-2);
    CHECK(stats.worst_gradient_cosine >= 0.98);
    CHECK(stats.worst_gradient_error <= 0.35);
}

TEST_CASE(a_relu_trunk_matches_the_reference_with_its_relu_backbone) {
    check_forward(golden::SMALL_RELU_PATH);
    check_backward(golden::SMALL_RELU_PATH, false);
    const DesignStats stats = measure_design(golden::SMALL_RELU_PATH);
    CHECK(stats.concat_one_step_fraction >= 0.999);
    CHECK(stats.concat_exact_fraction >= 0.99);
}

TEST_CASE(the_second_design_matches_pytorch_small_network) {
    check_design_against_module_encoders(golden::SMALL_DESIGN2_PATH);
}


// ---- bf16 heads (policy.fp32_heads: false) on top of the second design

namespace {

bool all_bf16_values(const std::vector<float> &values) {
    for (float value : values) {
        if (bf16_bits_to_f32(f32_to_bf16_bits(value)) != value) return false;
    }
    return true;
}

// Against PyTorch with policy.fp32_heads=false: the tolerances of the second design's file (the encoders there are
// PyTorch modules, see above), and what the bf16 heads add: logits and values are bf16 values.
void check_bf16_heads_against_pytorch(const char *golden_path) {
    {
        Fixture fixture;
        open_fixture(fixture, golden_path);
        const PolicyShape &shape = fixture.policy.shape;
        CHECK(!shape.design.fp32_heads);
        CHECK(all_bf16_values(golden::f32(fixture.golden_file, "infer/logits")));  // PyTorch's are
        InferenceWorkspace inference;
        inference_workspace_create(fixture.device, inference, shape, fixture.row_count);
        CHECK(inference.head_in == nullptr && inference.head_hidden == nullptr);
        policy_forward_inference(fixture.device, fixture.policy, inference, fixture.observations, nullptr,
                                 fixture.row_count);
        CHECK(all_bf16_values(gpu::device_download(fixture.device, inference.logits,
                                                   (size_t) fixture.row_count * shape.sizes.action_count)));
        CHECK(all_bf16_values(gpu::device_download(fixture.device, inference.values, fixture.row_count)));
        gpu::device_close(fixture.device);
    }
    check_design_against_module_encoders(golden_path);
}

struct PolicyRun {
    std::vector<float> logits, values, grads;
    ParamLayout layout;
};

// Both passes of both networks on a golden file's parameters, observations and loss gradients, with the given head
// precision.
PolicyRun run_policy(const char *golden_path, bool fp32_heads) {
    Fixture fixture;
    open_fixture(fixture, golden_path, &fp32_heads);
    const PolicyShape &shape = fixture.policy.shape;
    const int rows = fixture.row_count;
    PolicyRun run;
    run.layout = fixture.policy.layout;
    TrainWorkspace train;
    train_workspace_create(fixture.device, train, shape, rows);
    CHECK((train.head_in != nullptr) == fp32_heads);
    CHECK((train.head_hidden_bf16 != nullptr) == !fp32_heads);
    policy_prepare_chunk(fixture.device, fixture.policy, train, fixture.observations, nullptr, rows);
    for (Network network : {Network::actor, Network::critic}) {
        const bool actor = network == Network::actor;
        policy_forward_train(fixture.device, fixture.policy, network, train, rows);
        (actor ? run.logits : run.values) =
            gpu::device_download(fixture.device, train.head_out, (size_t) rows * (actor ? shape.sizes.action_count : 1));
        gpu::device_upload(fixture.device, train.grad_head_out,
                           golden::f32(fixture.golden_file, actor ? "ppo/grad_logits" : "ppo/grad_values"));
        policy_backward(fixture.device, fixture.policy, network, train, rows);
    }
    run.grads = gpu::device_download(fixture.device, fixture.policy.grads, fixture.policy.layout.total_count);
    gpu::device_close(fixture.device);
    return run;
}

// bf16 heads against float32 heads on the same parameters, observations and loss gradients. Encoders and trunk are
// the same code with the same inputs, so everything in front of the head is bit-identical, and the two runs differ
// only by what bf16 heads mean: the head's weights, its hidden activation, its output and the loss gradient are
// rounded to bf16 (each a relative 2^-9 at most). A head that used a wrong bias, mask, weight or layout would be
// far outside these bounds; measured values are in the notes.
void compare_head_precisions(const PolicyRun &float32_run, const PolicyRun &bf16_run, const char *label,
                             double output_tolerance, double min_gradient_cosine) {
    CHECK(all_bf16_values(bf16_run.logits));
    CHECK(all_bf16_values(bf16_run.values));
    CHECK(!all_bf16_values(float32_run.logits));
    const ErrorStats logits = error_stats(bf16_run.logits, float32_run.logits);
    const ErrorStats values = error_stats(bf16_run.values, float32_run.values);
    CHECK(logits.relative_to_peak() <= output_tolerance);
    CHECK(values.relative_to_peak() <= output_tolerance);
    CHECK(logits.cosine >= 0.9999);
    CHECK(values.cosine >= 0.9999);

    double worst_cosine = 1.0, worst_error = 0.0;
    std::string worst_cosine_name, worst_error_name;
    for (const ParamTensor &tensor : float32_run.layout.tensors) {
        const auto slice = [&](const std::vector<float> &grads) {
            return std::vector<float>(grads.begin() + tensor.offset, grads.begin() + tensor.offset + tensor.element_count);
        };
        const ErrorStats stats = error_stats(slice(bf16_run.grads), slice(float32_run.grads));
        CHECK(stats.peak > 0.0);  // every tensor gets a gradient
        if (getenv("SPC_TEST_VERBOSE") != nullptr) {
            test::note(std::format("{:<48} error {:.2e} of peak {:.3e}, cosine {:.7f}", tensor.name,
                                   stats.relative_to_peak(), stats.peak, stats.cosine));
        }
        if (stats.cosine < worst_cosine) {
            worst_cosine = stats.cosine;
            worst_cosine_name = tensor.name;
        }
        if (stats.relative_to_peak() > worst_error) {
            worst_error = stats.relative_to_peak();
            worst_error_name = tensor.name;
        }
    }
    test::note(std::format("{}: bf16 against float32 heads: logits differ by {:.2e} of the peak (cosine {:.7f}), values "
                           "by {:.2e} (cosine {:.7f}); gradients: worst cosine {:.7f} ({}), worst error {:.2e} of the "
                           "peak ({})",
                           label, logits.relative_to_peak(), logits.cosine, values.relative_to_peak(),
                           values.cosine, worst_cosine, worst_cosine_name, worst_error, worst_error_name));
    CHECK(worst_cosine >= min_gradient_cosine);
}

void check_bf16_heads_against_float32_heads(const char *golden_path, double output_tolerance,
                                            double min_gradient_cosine) {
    compare_head_precisions(run_policy(golden_path, true), run_policy(golden_path, false), golden_path,
                            output_tolerance, min_gradient_cosine);
}

}  // namespace

// The reference's own ReLU trunk and fused encoders with bf16 heads: the tolerances of the float32-head file of that
// network (check_forward, check_backward), which a missing or an extra rounding in the head does not pass on the
// golden's GPU model, and for the head's tensors a count of bit-identical gradient values.
// pytorch_input_gradient_is_exact: whether cublasGemmEx, which PyTorch calls for the gradient that leaves the
// output layer (grad @ W2), rounds exactly for this file's head width and row count. It does for the 64-wide heads
// at 96 rows. For a 512-wide head at 32 to 256 rows it leaves 63 % of the values exactly rounded (measured against
// float64 sums on an RTX 5090; this trainer's product for it, cuBLASLt with the DRELU epilogue, is exactly rounded
// at every size, tests/gpu/test_dense.cpp), and then every gradient in front of the actor's output layer differs
// from PyTorch's by that much: the bounds below are the measured distance with a margin.
void check_bf16_heads_against_the_reference_with_fused_encoders(const char *golden_path,
                                                                bool pytorch_input_gradient_is_exact) {
    check_forward(golden_path);
    if (pytorch_input_gradient_is_exact) {
        check_backward(golden_path, false);
    } else {
        check_backward(golden_path, false, 3e-2, 0.9999);  // measured: 1.2e-2 of the peak, cosine 0.99997
    }

    Fixture fixture;
    open_fixture(fixture, golden_path);
    const PolicyShape &shape = fixture.policy.shape;
    CHECK(!shape.design.fp32_heads);
    CHECK(shape.design.encoder_norm == EncoderNorm::layer_norm);
    const int rows = fixture.row_count;
    TrainWorkspace train;
    train_workspace_create(fixture.device, train, shape, rows);
    policy_prepare_chunk(fixture.device, fixture.policy, train, fixture.observations, nullptr, rows);
    for (Network network : {Network::actor, Network::critic}) {
        const bool actor = network == Network::actor;
        policy_forward_train(fixture.device, fixture.policy, network, train, rows);
        gpu::device_upload(fixture.device, train.grad_head_out,
                           golden::f32(fixture.golden_file, actor ? "ppo/grad_logits" : "ppo/grad_values"));
        policy_backward(fixture.device, fixture.policy, network, train, rows);
    }
    const std::vector<float> grads =
        gpu::device_download(fixture.device, fixture.policy.grads, fixture.policy.layout.total_count);
    for (const ParamTensor &tensor : fixture.policy.layout.tensors) {
        if (!tensor.name.contains("_head.")) continue;
        const std::vector<float> expected = golden::f32(fixture.golden_file, "grad/" + tensor.name);
        const std::vector<float> actual(grads.begin() + tensor.offset, grads.begin() + tensor.offset + tensor.element_count);
        const ErrorStats stats = error_stats(actual, expected);
        test::note(std::format("{:<24} {:5.1f} % bit-identical, error {:.2e} of the peak, cosine {:.8f}", tensor.name,
                               100.0 * stats.exact_fraction, stats.relative_to_peak(), stats.cosine));
        CHECK(all_bf16_values(actual));  // every head gradient is one rounding to bf16 of a sum
        // The actor's forward pass is bit-identical to PyTorch's on these rows, so its head gradients are sums of the
        // same terms: equal up to the order of the float32 additions. (The critic differs in one row's value, which
        // moves every gradient of its head a little; check_backward bounds that.)
        const bool behind_the_input_gradient = tensor.name.starts_with("actor_head.0.");
        if (tensor.name.starts_with("actor_head.") && fixture.same_gpu_model_as_golden &&
            (pytorch_input_gradient_is_exact || !behind_the_input_gradient)) {
            CHECK(stats.exact_fraction >= 0.95);
        }
    }
    gpu::device_close(fixture.device);
}

TEST_CASE(bf16_heads_match_the_reference_with_its_fused_encoders) {
    check_bf16_heads_against_the_reference_with_fused_encoders(golden::SMALL_RELU_BF16_HEADS_PATH, true);
}

TEST_CASE(bf16_heads_of_unequal_widths_match_the_reference) {
    // An actor head of 512 units, wider than the concatenated encoder outputs (384) and the trunk (64), and a critic
    // head of 32, narrower than a 128-bit row of a ReLU mask: the buffers sized by the widest head, and the
    // per-network strides and mask layouts.
    golden::GoldenFile golden_file = golden::open(golden::SMALL_RELU_BF16_HEADS_UNEQUAL_PATH);
    const PolicyShape shape = golden::policy_shape(golden_file);
    CHECK_EQ(shape.sizes.actor_head_width, 512);
    CHECK_EQ(shape.sizes.critic_head_width, 32);
    CHECK(shape.sizes.actor_head_width > shape.concat_width && shape.concat_width > shape.sizes.hidden_width);
    check_bf16_heads_against_the_reference_with_fused_encoders(golden::SMALL_RELU_BF16_HEADS_UNEQUAL_PATH, false);
}

TEST_CASE(bf16_heads_match_pytorch_small_network) {
    check_bf16_heads_against_pytorch(golden::SMALL_DESIGN2_BF16_HEADS_PATH);
}

TEST_CASE(bf16_heads_differ_from_float32_heads_by_their_rounding_only) {
    check_bf16_heads_against_float32_heads(golden::SMALL_DESIGN2_PATH, 2e-2, 0.999);
}

// ---- shared network (PolicyDesign::shared_network)

// A shared network against this trainer's two networks with one backbone's weights in both (the twin of
// tests/policy/shared_network_twin.hpp, which says why the two must agree and how):
//   - logits and values of the shared passes (inference and training) are the twin's, bit for bit;
//   - the heads' gradients are the twin's head gradients, bit for bit;
//   - the backbone's gradient is the sum of the twin's two backbone gradients up to rounding.
// Uses the parameters, observations and loss gradients of a golden file of the two-network design. Measured on an RTX
// 5090 (2026-11-22) for the three files below: the backbone's tensors differ by at most 8.1e-3 of a tensor's peak,
// cosine at least 0.99997.
void check_shared_network_against_two_networks(const char *golden_path, double backbone_peak_tolerance,
                                                double backbone_cosine) {
    Fixture two;
    open_fixture(two, golden_path);
    const PolicyShape two_shape = two.policy.shape;
    const ParamLayout &two_layout = two.policy.layout;
    REQUIRE(!two_shape.design.shared_network);
    REQUIRE(!two_shape.design.fp32_heads);
    const int rows = two.row_count;
    const int action_count = two_shape.sizes.action_count;

    auto golden_params = policy_params_from_file(two_layout, two.golden_file.file, "param/");
    REQUIRE(golden_params.has_value());
    const std::vector<float> two_params = shared_twin::twin_params(two_layout, *golden_params);
    policy_upload_params(two.device, two.policy, two_params);
    Policy shared;
    policy_create(two.device, shared, shared_twin::shared_shape(two_shape));
    const PolicyShape &shape = shared.shape;
    const ParamLayout &layout = shared.layout;
    CHECK_EQ(layout.total_count, two_layout.total_count - shared_twin::backbone_count(two_layout));
    policy_upload_params(two.device, shared, shared_twin::shared_params(layout, two_layout, two_params));

    // ---- inference: all rows in order, and a gathered subset in another order
    std::vector<int32_t> row_index;
    for (int row = rows - 1; row >= 0; row -= 3) row_index.push_back(row);
    int32_t *row_index_device = gpu::device_alloc<int32_t>(two.device, row_index.size(), "row_index");
    gpu::device_upload(two.device, row_index_device, row_index);
    InferenceWorkspace two_inference, inference;
    inference_workspace_create(two.device, two_inference, two_shape, rows);
    inference_workspace_create(two.device, inference, shape, rows);
    for (bool gathered : {false, true}) {
        const int32_t *index = gathered ? row_index_device : nullptr;
        const int count = gathered ? (int) row_index.size() : rows;
        policy_forward_inference(two.device, two.policy, two_inference, two.observations, index, count);
        policy_forward_inference(two.device, shared, inference, two.observations, index, count);
        CHECK_ARRAY_EQ(gpu::device_download(two.device, inference.logits, (size_t) count * action_count),
                       gpu::device_download(two.device, two_inference.logits, (size_t) count * action_count));
        CHECK_ARRAY_EQ(gpu::device_download(two.device, inference.values, count),
                       gpu::device_download(two.device, two_inference.values, count));
    }

    // ---- training passes on all rows, with the golden file's loss gradients
    const std::vector<float> grad_logits = golden::f32(two.golden_file, "ppo/grad_logits");
    const std::vector<float> grad_values = golden::f32(two.golden_file, "ppo/grad_values");
    TrainWorkspace two_train, train;
    train_workspace_create(two.device, two_train, two_shape, rows);
    train_workspace_create(two.device, train, shape, rows);
    policy_prepare_chunk(two.device, two.policy, two_train, two.observations, nullptr, rows);
    std::vector<float> two_logits, two_values;
    for (Network network : {Network::actor, Network::critic}) {
        const bool actor = network == Network::actor;
        policy_forward_train(two.device, two.policy, network, two_train, rows);
        (actor ? two_logits : two_values) =
            gpu::device_download(two.device, two_train.head_out, (size_t) rows * (actor ? action_count : 1));
        gpu::device_upload(two.device, two_train.grad_head_out, actor ? grad_logits : grad_values);
        policy_backward(two.device, two.policy, network, two_train, rows);
    }
    policy_prepare_chunk(two.device, shared, train, two.observations, nullptr, rows);
    policy_forward_train_shared(two.device, shared, train, rows);
    CHECK_ARRAY_EQ(gpu::device_download(two.device, train.head_out, (size_t) rows * action_count), two_logits);
    CHECK_ARRAY_EQ(gpu::device_download(two.device, train.critic_head_out, rows), two_values);
    gpu::device_upload(two.device, train.grad_head_out, grad_logits);
    gpu::device_upload(two.device, train.critic_grad_head_out, grad_values);
    policy_backward_shared(two.device, shared, train, rows);

    const std::vector<float> two_grads = gpu::device_download(two.device, two.policy.grads, two_layout.total_count);
    const std::vector<float> grads = gpu::device_download(two.device, shared.grads, layout.total_count);
    double worst_peak_error = 0.0, worst_cosine = 1.0;
    for (const ParamTensor &tensor : layout.tensors) {
        const std::vector<float> actual = shared_twin::tensor_values(grads, tensor);
        const std::vector<float> expected = shared_twin::expected_gradient(tensor, two_layout, two_grads);
        if (tensor.name.contains("_head.")) {
            CHECK_ARRAY_EQ(actual, expected);
            continue;
        }
        const ErrorStats stats = error_stats(actual, expected);
        CHECK(stats.peak > 0.0);  // both losses reach every backbone tensor
        CHECK(stats.relative_to_peak() <= backbone_peak_tolerance);
        CHECK(stats.cosine >= backbone_cosine);
        worst_peak_error = std::max(worst_peak_error, stats.relative_to_peak());
        worst_cosine = std::min(worst_cosine, stats.cosine);
    }
    test::note(std::format("{}: shared backbone gradient against the sum of two networks': worst error {:.2e} of a "
                           "tensor's peak, worst cosine {:.8f}",
                           golden_path, worst_peak_error, worst_cosine));

    // The passes add to policy.grads: a second backward pass doubles every gradient exactly (float32 x + x).
    // This pass also reports where the trunk's and the heads' gradients are final (GradientsFinal, for the update's
    // overlapped sum over the ranks): once, for the range from the first trunk tensor to the end of the buffer,
    // whose values at that point are already the pass's results, while the encoders' in front of it are not yet.
    struct FinalRange {
        gpu::Device *device = nullptr;
        Policy *policy = nullptr;
        int calls = 0;
        int64_t begin = -1, end = -1;
        std::vector<float> grads_then;
    } final_range;
    final_range.device = &two.device;
    final_range.policy = &shared;
    const GradientsFinal gradients_final{
        .call =
            [](void *context, int64_t begin, int64_t end) {
                FinalRange &range = *static_cast<FinalRange *>(context);
                ++range.calls;
                range.begin = begin;
                range.end = end;
                range.grads_then = gpu::device_download(*range.device, range.policy->grads, range.policy->layout.total_count);
            },
        .context = &final_range,
    };
    policy_backward_shared(two.device, shared, train, rows, gradients_final);
    std::vector<float> doubled = grads;
    for (float &value : doubled) value += value;
    const std::vector<float> grads_after = gpu::device_download(two.device, shared.grads, layout.total_count);
    CHECK_ARRAY_EQ(grads_after, doubled);
    CHECK_EQ(final_range.calls, 1);
    CHECK_EQ(final_range.begin, shared_twin::tensor_named(layout, "actor_backbone.backbone.1.weight").offset);
    CHECK_EQ(final_range.end, layout.total_count);
    REQUIRE(final_range.grads_then.size() == grads_after.size() && final_range.begin > 0);
    CHECK(std::equal(grads_after.begin() + final_range.begin, grads_after.end(),
                     final_range.grads_then.begin() + final_range.begin));
    // the encoders' gradients were still those of the first pass then (their backward pass comes last)
    CHECK(std::equal(grads.begin(), grads.begin() + final_range.begin, final_range.grads_then.begin()));
    CHECK(!std::equal(grads_after.begin(), grads_after.begin() + final_range.begin, final_range.grads_then.begin()));
    gpu::device_close(two.device);
}

// A shared network against PyTorch: a golden file of the exporter's shared modes. Inference and training outputs,
// the encoders' output and every parameter gradient of one backward pass with the file's loss gradients.
struct SharedNetworkStats {
    bool same_gpu_model_as_golden = false;
    ErrorStats logits, values;            // inference outputs against PyTorch's
    double concat_exact_fraction = 0.0;   // encoder outputs: share of bf16 values identical to PyTorch's
    double concat_one_step_fraction = 0.0;
    double worst_head_error = 0.0, worst_backbone_error = 0.0;      // of a tensor's peak
    double least_head_cosine = 1.0, least_backbone_cosine = 1.0;
    double least_head_exact_fraction = 1.0, least_backbone_exact_fraction = 1.0;
    std::string worst_head_name, worst_backbone_name;
};

SharedNetworkStats measure_shared_network_against_pytorch(const char *golden_path) {
    Fixture fixture;
    open_fixture(fixture, golden_path);
    const PolicyShape &shape = fixture.policy.shape;
    const ParamLayout &layout = fixture.policy.layout;
    REQUIRE(shape.design.shared_network);
    const int rows = fixture.row_count;
    const int action_count = shape.sizes.action_count;
    SharedNetworkStats stats;
    stats.same_gpu_model_as_golden = fixture.same_gpu_model_as_golden;
    // the file has the tensors of the shared layout and no other parameter (no "critic_backbone.*")
    size_t param_tensor_count = 0;
    for (const auto &tensor : fixture.golden_file.file.tensors) param_tensor_count += tensor.name.starts_with("param/");
    CHECK_EQ(param_tensor_count, layout.tensors.size());

    InferenceWorkspace inference;
    inference_workspace_create(fixture.device, inference, shape, rows);
    policy_forward_inference(fixture.device, fixture.policy, inference, fixture.observations, nullptr, rows);
    const std::vector<float> logits = gpu::device_download(fixture.device, inference.logits, (size_t) rows * action_count);
    const std::vector<float> values = gpu::device_download(fixture.device, inference.values, rows);
    stats.logits = error_stats(logits, golden::f32(fixture.golden_file, "infer/logits"));
    stats.values = error_stats(values, golden::f32(fixture.golden_file, "infer/values"));
    // PyTorch itself: its path with stored activations gives its inference path's outputs
    CHECK_ARRAY_EQ(golden::f32(fixture.golden_file, "train/logits"), golden::f32(fixture.golden_file, "infer/logits"));
    CHECK_ARRAY_EQ(golden::f32(fixture.golden_file, "train/values"), golden::f32(fixture.golden_file, "infer/values"));

    TrainWorkspace train;
    train_workspace_create(fixture.device, train, shape, rows);
    policy_prepare_chunk(fixture.device, fixture.policy, train, fixture.observations, nullptr, rows);
    policy_forward_train_shared(fixture.device, fixture.policy, train, rows);
    // the training path gives the inference path's outputs bit for bit
    CHECK_ARRAY_EQ(gpu::device_download(fixture.device, train.head_out, logits.size()), logits);
    CHECK_ARRAY_EQ(gpu::device_download(fixture.device, train.critic_head_out, values.size()), values);

    // The shared encoders' output against PyTorch's, as bf16 bit patterns. PyTorch's are the values in front of the
    // trunk's first ReLU; ours went through that ReLU already.
    const size_t concat_count = (size_t) rows * shape.concat_width;
    const std::vector<uint16_t> ours = gpu::device_download(fixture.device, train.trunk_in[0], concat_count);
    const std::vector<float> theirs = golden::f32(fixture.golden_file, "train/actor_concat");
    REQUIRE(theirs.size() == concat_count);
    size_t exact = 0, within_one_step = 0;
    for (size_t index = 0; index < concat_count; ++index) {
        const float expected_value = std::max(theirs[index], 0.0f);
        const uint16_t expected_bits = f32_to_bf16_bits(expected_value);
        REQUIRE(bf16_bits_to_f32(expected_bits) == expected_value);  // PyTorch's values are bf16 values
        const bool both_zero = (ours[index] & 0x7FFFu) == 0 && (expected_bits & 0x7FFFu) == 0;
        const bool same_sign = ((ours[index] ^ expected_bits) & 0x8000u) == 0;
        const int steps = both_zero ? 0 : same_sign ? std::abs((int) ours[index] - (int) expected_bits) : 1000;
        exact += steps == 0;
        within_one_step += steps <= 1;
    }
    stats.concat_exact_fraction = (double) exact / (double) concat_count;
    stats.concat_one_step_fraction = (double) within_one_step / (double) concat_count;

    gpu::device_upload(fixture.device, train.grad_head_out, golden::f32(fixture.golden_file, "ppo/grad_logits"));
    gpu::device_upload(fixture.device, train.critic_grad_head_out, golden::f32(fixture.golden_file, "ppo/grad_values"));
    policy_backward_shared(fixture.device, fixture.policy, train, rows);
    const std::vector<float> grads = gpu::device_download(fixture.device, fixture.policy.grads, layout.total_count);
    for (const ParamTensor &tensor : layout.tensors) {
        const std::vector<float> expected = golden::f32(fixture.golden_file, "grad/" + tensor.name);
        REQUIRE((int64_t) expected.size() == tensor.element_count);
        const ErrorStats tensor_stats = error_stats(shared_twin::tensor_values(grads, tensor), expected);
        if (getenv("SPC_TEST_VERBOSE") != nullptr) {
            test::note(std::format("{:<48} error {:.2e} of peak {:.3e}, cosine {:.7f}, {:5.1f} % bit-identical",
                                   tensor.name, tensor_stats.relative_to_peak(), tensor_stats.peak, tensor_stats.cosine,
                                   100.0 * tensor_stats.exact_fraction));
        }
        CHECK(tensor_stats.peak > 0.0);
        const bool head = tensor.name.contains("_head.");
        double &worst = head ? stats.worst_head_error : stats.worst_backbone_error;
        if (tensor_stats.relative_to_peak() >= worst) {
            worst = tensor_stats.relative_to_peak();
            (head ? stats.worst_head_name : stats.worst_backbone_name) = tensor.name;
        }
        double &cosine = head ? stats.least_head_cosine : stats.least_backbone_cosine;
        cosine = std::min(cosine, tensor_stats.cosine);
        double &exact_fraction = head ? stats.least_head_exact_fraction : stats.least_backbone_exact_fraction;
        exact_fraction = std::min(exact_fraction, tensor_stats.exact_fraction);
    }
    test::note(std::format(
        "{}: logits error {:.2e} of peak {:.2f} ({:.1f} % bit-identical), values {:.2e} of {:.2f} ({:.1f} %); encoder "
        "outputs {:.2f} % bit-identical, {:.2f} % within one bf16 step; head gradients: worst error {:.2e} of a "
        "tensor's peak ({}), least cosine {:.7f}, least bit-identical share {:.1f} %; backbone gradients: {:.2e} ({}), "
        "{:.7f}, {:.1f} %",
        golden_path, stats.logits.relative_to_peak(), stats.logits.peak, 100.0 * stats.logits.exact_fraction,
        stats.values.relative_to_peak(), stats.values.peak, 100.0 * stats.values.exact_fraction,
        100.0 * stats.concat_exact_fraction, 100.0 * stats.concat_one_step_fraction, stats.worst_head_error,
        stats.worst_head_name, stats.least_head_cosine, 100.0 * stats.least_head_exact_fraction,
        stats.worst_backbone_error, stats.worst_backbone_name, stats.least_backbone_cosine,
        100.0 * stats.least_backbone_exact_fraction));
    gpu::device_close(fixture.device);
    return stats;
}

// The reference's own ReLU trunk, fused encoders and bf16 heads, made shared: nothing between the two computations
// differs but the code. Measured on an RTX 5090 (2026-11-22): logits, values and encoder outputs bit-identical; every
// head gradient bit-identical; in the backbone every tensor bit-identical except the LayerNorm weights and biases
// (float32 sums, 1e-7 of the peak) and the first-layer weights of the ego and context encoders, which the reference
// computes as dense cuBLAS products (59 % bit-identical, 5.9e-3 of the peak; the file comment explains it). This pins
// the shared pass's rounding points: the bf16 sum of the two heads' gradients, then one pass through the backbone.
TEST_CASE(a_shared_network_matches_the_reference_with_its_fused_encoders) {
    const SharedNetworkStats stats = measure_shared_network_against_pytorch(golden::SMALL_RELU_BF16_HEADS_SHARED_PATH);
    // on another GPU model an output can lie one bf16 step from the golden's (check_forward explains it)
    const double other_model_step = stats.same_gpu_model_as_golden ? 0.0 : 1.0 / 128.0;
    CHECK(stats.logits.max_abs <= (2e-3 + other_model_step) * stats.logits.peak + 2e-3);
    CHECK(stats.values.max_abs <= (2e-3 + other_model_step) * stats.values.peak + 2e-3);
    CHECK(stats.concat_one_step_fraction >= 0.999);
    CHECK(stats.worst_head_error <= 3e-2);
    CHECK(stats.least_head_cosine >= 0.9999);
    CHECK(stats.worst_backbone_error <= 3e-2);
    CHECK(stats.least_backbone_cosine >= 0.9999);
    if (stats.same_gpu_model_as_golden) {
        CHECK(stats.logits.exact_fraction >= 0.97);
        CHECK(stats.values.exact_fraction >= 0.97);
        CHECK(stats.concat_exact_fraction >= 0.999);
        CHECK(stats.least_head_exact_fraction >= 0.95);
        CHECK(stats.worst_backbone_error <= 1e-2);
        CHECK(stats.least_backbone_cosine >= 0.99999);
    }
}

// The second design with bf16 heads, shared, at the small and at the production sizes. PyTorch's encoders are modules
// there (it has no fused RMSNorm kernel), so the yardstick is how far this trainer's fused encoders are from PyTorch's
// modules in the design with two networks (check_design_against_module_encoders, same bounds). Measured on an RTX
// 5090 (2026-11-22), small | production: logits 8.3e-3 | 9.2e-3 of the peak, values 1.1e-2 | 1.5e-2; encoder outputs
// 93.0 | 95.9 % bit-identical; gradients at most 0.154 | 0.103 of a tensor's peak, cosine at least 0.9950 | 0.9959.
// The design with two networks on the same rows: gradients 0.149 | 0.099, cosine 0.9936 | 0.9958.
void check_shared_network_against_module_encoders(const char *golden_path) {
    const SharedNetworkStats stats = measure_shared_network_against_pytorch(golden_path);
    CHECK(stats.logits.max_abs <= 2e-2 * stats.logits.peak + 2e-3);
    CHECK(stats.values.max_abs <= 2e-2 * stats.values.peak + 2e-3);
    CHECK(stats.concat_exact_fraction >= 0.88);
    CHECK(stats.concat_one_step_fraction >= 0.95);
    CHECK(std::min(stats.least_head_cosine, stats.least_backbone_cosine) >= 0.98);
    CHECK(std::max(stats.worst_head_error, stats.worst_backbone_error) <= 0.35);
}

TEST_CASE(a_shared_network_matches_pytorch_small_network) {
    check_shared_network_against_module_encoders(golden::SMALL_DESIGN2_BF16_HEADS_SHARED_PATH);
}

TEST_CASE(a_shared_network_computes_what_two_networks_with_one_backbone_compute) {
    check_shared_network_against_two_networks(golden::SMALL_RELU_BF16_HEADS_PATH, 2e-2, 0.9999);
}

TEST_CASE(a_shared_network_with_heads_of_unequal_widths) {
    check_shared_network_against_two_networks(golden::SMALL_RELU_BF16_HEADS_UNEQUAL_PATH, 2e-2, 0.9999);
}

TEST_CASE(a_shared_network_with_rms_norm_encoders) {
    check_shared_network_against_two_networks(golden::SMALL_DESIGN2_BF16_HEADS_PATH, 2e-2, 0.9999);
}

TEST_CASE(forward_matches_pytorch_small_network) { check_forward(golden::SMALL_PATH); }
TEST_CASE(backward_matches_pytorch_small_network) { check_backward(golden::SMALL_PATH, false); }
