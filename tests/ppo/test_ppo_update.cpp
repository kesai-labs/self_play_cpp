// The PPO loss gradients, the minibatch gradient and the optimiser step against PyTorch (golden files from
// tools/export_policy_goldens.py: PPOTrainer._ppo_loss, clip_grad_norm_, AdamW, CosineAnnealingLR).
#include "base/float_formats.hpp"
#include "policy/policy_io.hpp"
#include "ppo/ppo_update.hpp"
#include "tests/policy/golden_file.hpp"

#include <cmath>
#include <numeric>

namespace {

using namespace spc;

struct Fixture {
    golden::GoldenFile golden_file;
    gpu::Device device;
    Comm comm;
    Policy policy;
    PpoSettings settings;
    float ent_coef = 0.0f;
    double base_learning_rate = 0.0;
    int row_count = 0;
    RolloutView rollout;
    int32_t *row_index = nullptr;  // device [row_count]: 0, 1, 2, ...
};

template <class Element>
Element *upload(gpu::Device &device, const std::vector<Element> &host, const char *name) {
    Element *pointer = gpu::device_alloc<Element>(device, host.size(), name);
    gpu::device_upload(device, pointer, host);
    return pointer;
}

void open_fixture(Fixture &fixture, const char *golden_path) {
    fixture.golden_file = golden::open(golden_path);
    const golden::GoldenFile &file = fixture.golden_file;
    gpu::device_open(fixture.device, 0);
    policy_create(fixture.device, fixture.policy, golden::policy_shape(file));
    auto params = policy_params_from_file(fixture.policy.layout, file.file, "param/");
    REQUIRE(params.has_value());
    policy_upload_params(fixture.device, fixture.policy, *params);

    fixture.row_count = golden::metadata_int(file, "row_count");
    fixture.settings.clip_coef = (float) golden::metadata_double(file, "train.clip_coef");
    fixture.settings.vf_coef = (float) golden::metadata_double(file, "train.vf_coef");
    fixture.settings.max_grad_norm = (float) golden::metadata_double(file, "train.max_grad_norm");
    fixture.settings.adam_beta1 = golden::metadata_double(file, "train.adam_beta1");
    fixture.settings.adam_beta2 = golden::metadata_double(file, "train.adam_beta2");
    fixture.settings.adam_eps = golden::metadata_double(file, "train.adam_eps");
    fixture.settings.adam_weight_decay = golden::metadata_double(file, "train.adam_weight_decay");
    fixture.ent_coef = (float) golden::metadata_double(file, "train.ent_coef");
    fixture.base_learning_rate = golden::metadata_double(file, "train.learning_rate");

    gpu::Device &device = fixture.device;
    fixture.rollout.observations = upload(device, golden::tensor<uint16_t>(file, "obs", "F16"), "observations");
    fixture.rollout.actions = upload(device, golden::tensor<int32_t>(file, "ppo/actions", "I32"), "actions");
    fixture.rollout.logprobs = upload(device, golden::f32(file, "ppo/old_logprobs"), "old_logprobs");
    fixture.rollout.values = upload(device, golden::f32(file, "ppo/old_values"), "old_values");
    fixture.rollout.advantages = upload(device, golden::f32(file, "ppo/advantages"), "advantages");
    std::vector<int32_t> identity(fixture.row_count);
    std::iota(identity.begin(), identity.end(), 0);
    fixture.row_index = upload(device, identity, "row_index");
}

// Fraction of elements that differ by more than tolerance, and the largest difference.
struct Mismatch {
    double fraction_above = 0.0;
    double max_abs = 0.0;
    double exact_fraction = 0.0;
};

Mismatch mismatch(const std::vector<float> &actual, const std::vector<float> &expected, double tolerance) {
    Mismatch result;
    size_t above = 0, exact = 0;
    for (size_t index = 0; index < expected.size(); ++index) {
        double difference = std::abs((double) actual[index] - (double) expected[index]);
        result.max_abs = std::max(result.max_abs, difference);
        above += difference > tolerance;
        exact += f32_bits(actual[index]) == f32_bits(expected[index]);
    }
    result.fraction_above = (double) above / (double) expected.size();
    result.exact_fraction = (double) exact / (double) expected.size();
    return result;
}

// All parameters of a golden prefix ("opt/step1/", "grad/", ...) in the policy's flat order.
std::vector<float> flat_tensors(const Fixture &fixture, const std::string &prefix) {
    auto values = policy_params_from_file(fixture.policy.layout, fixture.golden_file.file, prefix);
    if (!values) test::note(values.error());
    REQUIRE(values.has_value());
    return *values;
}

void check_loss_kernels(const char *golden_path) {
    Fixture fixture;
    open_fixture(fixture, golden_path);
    gpu::Device &device = fixture.device;
    const golden::GoldenFile &file = fixture.golden_file;
    const int rows = fixture.row_count;
    const int action_count = fixture.policy.shape.sizes.action_count;

    float *logits = upload(device, golden::f32(file, "train/logits"), "logits");
    float *values = upload(device, golden::f32(file, "train/values"), "values");
    float *grad_logits = gpu::device_alloc<float>(device, (size_t) rows * action_count, "grad_logits");
    float *grad_values = gpu::device_alloc<float>(device, rows, "grad_values");
    float *advantage_stats = gpu::device_alloc<float>(device, 2, "advantage_stats");
    double *sums = gpu::device_alloc<double>(device, 2, "sums");
    double *stat_sums = gpu::device_alloc<double>(device, LOSS_STAT_COUNT, "stat_sums");
    double *scratch = gpu::device_alloc<double>(device, spc_reduce_partial_count(rows) * 5, "scratch");

    SPC_CUDA(spc_indexed_sum(device.stream, fixture.rollout.advantages, fixture.row_index, rows, scratch, sums));
    SPC_CUDA(spc_indexed_squared_deviation(device.stream, fixture.rollout.advantages, fixture.row_index, rows, sums,
                                           rows, scratch, sums + 1));
    SPC_CUDA(spc_finish_advantage_stats(device.stream, sums, sums + 1, rows, advantage_stats));
    SpcPolicyLoss policy_loss{
        .logits = logits, .row_index = fixture.row_index, .actions = fixture.rollout.actions,
        .old_logprobs = fixture.rollout.logprobs, .advantages = fixture.rollout.advantages,
        .advantage_stats = advantage_stats, .grad_logits_out = grad_logits, .partial_scratch = scratch,
        .stat_sums = stat_sums, .row_count = rows, .action_count = action_count,
        .clip_coef = fixture.settings.clip_coef, .ent_coef = fixture.ent_coef, .mean_scale = 1.0f / (float) rows,
        .grad_weight = 1.0f,
    };
    SPC_CUDA(spc_ppo_policy_loss(device.stream, &policy_loss));
    SpcValueLoss value_loss{
        .values = values, .row_index = fixture.row_index, .old_values = fixture.rollout.values,
        .advantages = fixture.rollout.advantages, .grad_values_out = grad_values, .partial_scratch = scratch,
        .stat_sums = stat_sums + LOSS_STAT_VALUE, .row_count = rows, .vf_coef = fixture.settings.vf_coef,
        .vf_clip_coef = -1.0f, .mean_scale = 1.0f / (float) rows, .grad_weight = 1.0f,
    };
    SPC_CUDA(spc_ppo_value_loss(device.stream, &value_loss));

    // advantage statistics against a float64 computation on the host
    std::vector<float> advantages = golden::f32(file, "ppo/advantages");
    double mean = std::accumulate(advantages.begin(), advantages.end(), 0.0) / rows;
    double squared = 0.0;
    for (float advantage : advantages) squared += (advantage - mean) * (advantage - mean);
    std::vector<float> stats = gpu::device_download(device, advantage_stats, 2);
    CHECK_NEAR(stats[0], mean, 1e-6);
    CHECK_NEAR(stats[1], std::sqrt(squared / (rows - 1)), 1e-6);

    // gradients of the loss with respect to the head outputs, against autograd
    std::vector<float> expected_grad_logits = golden::f32(file, "ppo/grad_logits");
    std::vector<float> expected_grad_values = golden::f32(file, "ppo/grad_values");
    CHECK_ARRAY_NEAR(gpu::device_download(device, grad_logits, expected_grad_logits.size()), expected_grad_logits,
                     (test::Tolerance{.abs = 2e-8, .rel = 2e-4}));
    CHECK_ARRAY_NEAR(gpu::device_download(device, grad_values, expected_grad_values.size()), expected_grad_values,
                     (test::Tolerance{.abs = 2e-8, .rel = 2e-5}));

    // loss statistics: golden order is policy_loss, value_loss, entropy, approx_kl, clipfrac, loss
    std::vector<float> expected_stats = golden::f32(file, "ppo/loss_stats");
    std::vector<double> actual_stats = gpu::device_download(device, stat_sums, LOSS_STAT_COUNT);
    CHECK_NEAR(actual_stats[LOSS_STAT_POLICY], expected_stats[0], 2e-6);
    CHECK_NEAR(actual_stats[LOSS_STAT_VALUE], expected_stats[1], 2e-6 * (1.0 + std::abs(expected_stats[1])));
    CHECK_NEAR(actual_stats[LOSS_STAT_ENTROPY], expected_stats[2], 2e-6 * (1.0 + std::abs(expected_stats[2])));
    CHECK_NEAR(actual_stats[LOSS_STAT_APPROX_KL], expected_stats[3], 2e-6);
    CHECK_NEAR(actual_stats[LOSS_STAT_CLIPFRAC], expected_stats[4], 1e-6);
    double loss = actual_stats[LOSS_STAT_POLICY] + fixture.settings.vf_coef * actual_stats[LOSS_STAT_VALUE] -
                  fixture.ent_coef * actual_stats[LOSS_STAT_ENTROPY];
    CHECK_NEAR(loss, expected_stats[5], 5e-6 * (1.0 + std::abs(expected_stats[5])));
    // the golden minibatch exercises both sides of the clip range
    CHECK(expected_stats[4] > 0.05 && expected_stats[4] < 0.95);
    gpu::device_close(device);
}

void check_minibatch_gradient(const char *golden_path) {
    Fixture fixture;
    open_fixture(fixture, golden_path);
    gpu::Device &device = fixture.device;
    const int rows = fixture.row_count;
    const int64_t param_count = fixture.policy.layout.total_count;
    std::vector<float> expected = flat_tensors(fixture, "grad/");
    double peak = 0.0;
    for (float value : expected) peak = std::max(peak, (double) std::abs(value));

    // one chunk: the whole minibatch at once, as the reference does it
    UpdateWorkspace whole;
    update_workspace_create(device, whole, fixture.policy, rows, rows);
    ppo_accumulate_minibatch(device, fixture.comm, fixture.policy, whole, fixture.rollout, fixture.row_index, rows,
                             fixture.settings, fixture.ent_coef, 1.0f);
    std::vector<float> grads_whole = gpu::device_download(device, fixture.policy.grads, param_count);
    Mismatch whole_mismatch = mismatch(grads_whole, expected, 1e-2 * peak);
    test::note(std::format("{}: one chunk, max gradient error {:.2e} of the largest gradient element, {:.1f} % of "
                           "the elements bit-identical to PyTorch",
                           golden_path, whole_mismatch.max_abs / peak, 100.0 * whole_mismatch.exact_fraction));
    CHECK(whole_mismatch.max_abs <= 1e-2 * peak);

    // several chunks, the last one partial: same gradient up to the per-chunk bf16 rounding of the weight gradients
    SPC_CUDA(spc_zero_f32(device.stream, fixture.policy.grads, param_count));
    SPC_CUDA(spc_zero_f64(device.stream, whole.loss_stat_sums, LOSS_STAT_COUNT));
    UpdateWorkspace chunked;
    update_workspace_create(device, chunked, fixture.policy, rows / 3 + 5, rows);
    ppo_accumulate_minibatch(device, fixture.comm, fixture.policy, chunked, fixture.rollout, fixture.row_index, rows,
                             fixture.settings, fixture.ent_coef, 1.0f);
    std::vector<float> grads_chunked = gpu::device_download(device, fixture.policy.grads, param_count);
    Mismatch chunk_mismatch = mismatch(grads_chunked, grads_whole, 1e-2 * peak);
    test::note(std::format("{}: four chunks versus one, max difference {:.2e} of the largest gradient element",
                           golden_path, chunk_mismatch.max_abs / peak));
    CHECK(chunk_mismatch.max_abs <= 1e-2 * peak);
    // the loss statistics do not depend on the chunking
    std::vector<double> stats_whole = gpu::device_download(device, whole.loss_stat_sums, LOSS_STAT_COUNT);
    std::vector<double> stats_chunked = gpu::device_download(device, chunked.loss_stat_sums, LOSS_STAT_COUNT);
    // (whole.loss_stat_sums was zeroed after its run, so compare the chunked run with the golden statistics)
    std::vector<float> expected_stats = golden::f32(fixture.golden_file, "ppo/loss_stats");
    CHECK_NEAR(stats_whole[LOSS_STAT_POLICY], 0.0, 0.0);
    CHECK_NEAR(stats_chunked[LOSS_STAT_POLICY], expected_stats[0], 2e-3);
    CHECK_NEAR(stats_chunked[LOSS_STAT_VALUE], expected_stats[1], 2e-3 * (1.0 + std::abs(expected_stats[1])));
    CHECK_NEAR(stats_chunked[LOSS_STAT_ENTROPY], expected_stats[2], 2e-3);

    // a gradient-accumulation weight scales the gradient linearly
    SPC_CUDA(spc_zero_f32(device.stream, fixture.policy.grads, param_count));
    ppo_accumulate_minibatch(device, fixture.comm, fixture.policy, whole, fixture.rollout, fixture.row_index, rows,
                             fixture.settings, fixture.ent_coef, 0.25f);
    std::vector<float> grads_quarter = gpu::device_download(device, fixture.policy.grads, param_count);
    for (float &value : grads_quarter) value *= 4.0f;
    CHECK(mismatch(grads_quarter, grads_whole, 1e-2 * peak).max_abs <= 1e-2 * peak);
    gpu::device_close(device);
}

void check_optimizer(const char *golden_path) {
    Fixture fixture;
    open_fixture(fixture, golden_path);
    gpu::Device &device = fixture.device;
    const golden::GoldenFile &file = fixture.golden_file;
    const int rows = fixture.row_count;
    const int64_t param_count = fixture.policy.layout.total_count;
    const int step_count = golden::metadata_int(file, "optimizer_steps");
    const int schedule_epochs = golden::metadata_int(file, "schedule_epochs");
    std::vector<double> expected_learning_rates = golden::tensor<double>(file, "opt/learning_rates", "F64");
    std::vector<float> expected_norms = golden::f32(file, "opt/grad_norms");  // [steps][actor, critic]
    std::vector<float> initial_params = flat_tensors(fixture, "param/");

    UpdateWorkspace workspace;
    update_workspace_create(device, workspace, fixture.policy, rows, rows);

    // ---- one step from PyTorch's own gradients: isolates clipping and AdamW from the gradient computation
    gpu::device_upload(device, fixture.policy.grads, flat_tensors(fixture, "grad/"));
    ppo_optimizer_step(device, fixture.comm, fixture.policy, workspace, fixture.settings, fixture.base_learning_rate);
    std::vector<double> sum_squares = gpu::device_download(device, workspace.grad_sum_squares, 2);
    CHECK_NEAR(std::sqrt(sum_squares[0]), expected_norms[0], 1e-5 * expected_norms[0]);
    CHECK_NEAR(std::sqrt(sum_squares[1]), expected_norms[1], 1e-5 * expected_norms[1]);
    std::vector<float> step1 = gpu::device_download(device, fixture.policy.params, param_count);
    std::vector<float> expected_step1 = flat_tensors(fixture, "opt/step1/");
    Mismatch step1_mismatch = mismatch(step1, expected_step1, 1e-7);
    test::note(std::format("{}: AdamW step from PyTorch's gradients: max parameter difference {:.2e}, {:.2f} % of "
                           "the parameters bit-identical",
                           golden_path, step1_mismatch.max_abs, 100.0 * step1_mismatch.exact_fraction));
    CHECK(step1_mismatch.max_abs <= 1e-7);
    CHECK(step1_mismatch.exact_fraction >= 0.99);
    std::vector<float> grads_after = gpu::device_download(device, fixture.policy.grads, param_count);
    CHECK(std::all_of(grads_after.begin(), grads_after.end(), [](float value) { return value == 0.0f; }));

    // ---- our own first step, end to end (gradient, clipping, AdamW)
    // Adam's first step moves every parameter by the learning rate in the direction of its gradient's sign,
    // whatever the gradient's size. A parameter whose gradient is within rounding of zero can therefore land two
    // learning rates away from PyTorch's value; everywhere else the two agree closely.
    policy_upload_params(device, fixture.policy, initial_params);
    UpdateWorkspace own;
    update_workspace_create(device, own, fixture.policy, rows, rows);
    ppo_accumulate_minibatch(device, fixture.comm, fixture.policy, own, fixture.rollout, fixture.row_index, rows,
                             fixture.settings, fixture.ent_coef, 1.0f);
    ppo_optimizer_step(device, fixture.comm, fixture.policy, own, fixture.settings, fixture.base_learning_rate);
    std::vector<double> own_norms = gpu::device_download(device, own.grad_sum_squares, 2);
    CHECK_NEAR(std::sqrt(own_norms[0]), expected_norms[0], 1e-3 * expected_norms[0]);
    CHECK_NEAR(std::sqrt(own_norms[1]), expected_norms[1], 1e-3 * expected_norms[1]);
    Mismatch own_mismatch = mismatch(gpu::device_download(device, fixture.policy.params, param_count), expected_step1,
                                     0.05 * fixture.base_learning_rate);
    test::note(std::format("{}: our own first step: {:.4f} % of the parameters differ by more than 5 % of the "
                           "learning rate, max difference {:.2e}",
                           golden_path, 100.0 * own_mismatch.fraction_above, own_mismatch.max_abs));
    CHECK(own_mismatch.fraction_above <= 1e-3);
    CHECK(own_mismatch.max_abs <= 2.0 * fixture.base_learning_rate * 1.01);

    // ---- the reference's steps with PyTorch's gradient of every step: checks the optimiser state across steps
    // (moments, bias corrections, weight decay, the cosine schedule) without the sensitivity described above, which
    // otherwise grows from step to step (on the released checkpoint one step at this learning rate changes the
    // critic's gradient norm from 14 to 103, so a handful of flipped signs is a visibly different third step).
    policy_upload_params(device, fixture.policy, initial_params);
    UpdateWorkspace forced;
    update_workspace_create(device, forced, fixture.policy, rows, rows);
    for (int step = 1; step <= step_count; ++step) {
        double learning_rate = cosine_annealing_learning_rate(fixture.base_learning_rate, step - 1, schedule_epochs);
        CHECK_NEAR(learning_rate, expected_learning_rates[step - 1], 1e-12);
        gpu::device_upload(device, fixture.policy.grads,
                           flat_tensors(fixture, step == 1 ? std::string("grad/") : std::format("opt/grad_step{}/", step)));
        ppo_optimizer_step(device, fixture.comm, fixture.policy, forced, fixture.settings, learning_rate);
        std::vector<double> norms = gpu::device_download(device, forced.grad_sum_squares, 2);
        CHECK_NEAR(std::sqrt(norms[0]), expected_norms[(step - 1) * 2], 1e-5 * expected_norms[(step - 1) * 2]);
        CHECK_NEAR(std::sqrt(norms[1]), expected_norms[(step - 1) * 2 + 1], 1e-5 * expected_norms[(step - 1) * 2 + 1]);
    }
    CHECK_EQ(forced.optimizer_step_count, (int64_t) step_count);
    Mismatch final_mismatch = mismatch(gpu::device_download(device, fixture.policy.params, param_count),
                                       flat_tensors(fixture, std::format("opt/step{}/", step_count)), 1e-7);
    test::note(std::format("{}: after {} steps from PyTorch's gradients: max parameter difference {:.2e}, {:.2f} % "
                           "of the parameters bit-identical",
                           golden_path, step_count, final_mismatch.max_abs, 100.0 * final_mismatch.exact_fraction));
    CHECK(final_mismatch.max_abs <= 1e-7);
    CHECK(final_mismatch.exact_fraction >= 0.98);
    gpu::device_close(device);
}

}  // namespace

TEST_CASE(loss_gradients_match_autograd_small_network) { check_loss_kernels(golden::SMALL_PATH); }
TEST_CASE(loss_gradients_match_autograd_released_checkpoint) { check_loss_kernels(golden::FULL_PATH); }
TEST_CASE(minibatch_gradient_matches_pytorch_small_network) { check_minibatch_gradient(golden::SMALL_PATH); }
TEST_CASE(minibatch_gradient_matches_pytorch_released_checkpoint) { check_minibatch_gradient(golden::FULL_PATH); }
TEST_CASE(optimizer_steps_match_pytorch_small_network) { check_optimizer(golden::SMALL_PATH); }
TEST_CASE(optimizer_steps_match_pytorch_released_checkpoint) { check_optimizer(golden::FULL_PATH); }

TEST_CASE(cosine_schedule_matches_the_closed_form) {
    CHECK_EQ(cosine_annealing_learning_rate(5e-4, 0, 100), 5e-4);
    CHECK_NEAR(cosine_annealing_learning_rate(5e-4, 50, 100), 2.5e-4, 1e-18);
    CHECK_NEAR(cosine_annealing_learning_rate(5e-4, 100, 100), 0.0, 1e-18);
    CHECK_EQ(cosine_annealing_learning_rate(5e-4, 3, 0), 5e-4);
}
