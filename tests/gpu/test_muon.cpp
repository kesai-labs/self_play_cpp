// Muon (gpu/muon.hpp): the element-wise kernels against their host reference bit for bit, the Newton-Schulz iteration
// against the host reference (sums in double) and against the property its schedule promises at the production shapes,
// whole steps against torch.optim.Muon (tests/golden/gpu/muon_torch.safetensors, tools/make_muon_golden.py), and the
// AdamW kernel's skip mask that leaves Muon's matrices to it.
#include "base/float_formats.hpp"
#include "gpu/device.hpp"
#include "gpu/muon.hpp"
#include "gpu/reference/muon_reference.hpp"
#include "io/safetensors.hpp"
#include "tests/harness/test_harness.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <format>
#include <random>
#include <span>
#include <string>
#include <vector>

namespace {

using namespace spc;

constexpr const char *TORCH_GOLDEN_PATH = SPC_REPO_ROOT "/tests/golden/gpu/muon_torch.safetensors";

template <class Element>
Element *upload(gpu::Device &device, const std::vector<Element> &host, const char *name) {
    Element *pointer = gpu::device_alloc<Element>(device, host.size(), name);
    gpu::device_upload(device, pointer, host);
    return pointer;
}

std::vector<float> random_values(size_t count, float scale, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal(0.0f, scale);
    std::vector<float> values(count);
    for (float &value : values) value = normal(rng);
    return values;
}

std::vector<float> bf16_values(const std::vector<uint16_t> &bits) {
    std::vector<float> values(bits.size());
    for (size_t i = 0; i < bits.size(); ++i) values[i] = bf16_bits_to_f32(bits[i]);
    return values;
}

// ||actual - expected||_F / ||expected||_F
double relative_error(const std::vector<float> &actual, const std::vector<float> &expected) {
    double difference = 0.0, norm = 0.0;
    for (size_t i = 0; i < expected.size(); ++i) {
        difference += ((double) actual[i] - expected[i]) * ((double) actual[i] - expected[i]);
        norm += (double) expected[i] * expected[i];
    }
    return std::sqrt(difference / norm);
}

double exact_fraction(const std::vector<uint16_t> &actual, const std::vector<uint16_t> &expected) {
    size_t equal = 0;
    for (size_t i = 0; i < expected.size(); ++i) equal += actual[i] == expected[i];
    return (double) equal / (double) expected.size();
}

// A well-conditioned [rows][cols] input of the iteration, already normalised as spc_muon_normalize leaves it: the
// identity in the shorter dimension plus noise, so that every singular value lies within a factor of 4 of the others.
std::vector<uint16_t> conditioned_input(int rows, int cols, uint32_t seed) {
    const int short_side = std::min(rows, cols), long_side = std::max(rows, cols);
    std::vector<float> values = random_values((size_t) rows * cols, 0.3f / std::sqrt((float) long_side), seed);
    for (int i = 0; i < short_side; ++i) values[(size_t) i * cols + i] += 1.0f;
    std::vector<uint16_t> bits(values.size());
    for (size_t i = 0; i < values.size(); ++i) bits[i] = f32_to_bf16_bits(values[i]);
    reference::muon_normalize(bits, gpu::MUON_NORM_EPS);
    return bits;
}

// sqrt(sum over the singular values s of (s^2 - 1)^2 / short side) = ||X X^T - I||_F / sqrt(short side) for the
// wide orientation: how far a bf16 matrix is from semi-orthogonal, on average over its singular values.
double rms_orthogonality_deviation(const std::vector<uint16_t> &bits, int rows, int cols) {
    const bool tall = rows > cols;
    const int r = tall ? cols : rows, l = tall ? rows : cols;
    std::vector<double> x((size_t) r * l);
    for (int row = 0; row < rows; ++row) {
        for (int col = 0; col < cols; ++col) {
            x[tall ? (size_t) col * l + row : (size_t) row * l + col] = bf16_bits_to_f32(bits[(size_t) row * cols + col]);
        }
    }
    double sum = 0.0;
    for (int i = 0; i < r; ++i) {
        for (int j = 0; j < r; ++j) {
            double dot = 0.0;
            for (int k = 0; k < l; ++k) dot += x[(size_t) i * l + k] * x[(size_t) j * l + k];
            const double deviation = dot - (i == j ? 1.0 : 0.0);
            sum += deviation * deviation;
        }
    }
    return std::sqrt(sum / r);
}

// The GPU iteration of a bf16 [rows][cols] matrix.
std::vector<uint16_t> gpu_newton_schulz(gpu::Device &device, const std::vector<uint16_t> &input, int rows, int cols,
                                        std::span<const gpu::NewtonSchulzStep> schedule) {
    gpu::MuonWorkspace workspace;
    gpu::muon_workspace_create(device, workspace, (int64_t) rows * cols, std::min(rows, cols));
    gpu::device_upload(device, workspace.x[0], input);
    const uint16_t *result = gpu::muon_newton_schulz(device, workspace, rows, cols, schedule);
    return gpu::device_download(device, result, input.size());
}

struct TorchGolden {
    SafetensorsFile file;

    std::string metadata(const std::string &key) const {
        for (const auto &[name, value] : file.metadata) {
            if (name == key) return value;
        }
        test::note(std::format("metadata '{}' is missing in {}", key, TORCH_GOLDEN_PATH));
        REQUIRE(false);
        return {};
    }

    template <class Element>
    std::vector<Element> tensor(const std::string &name, const char *dtype) const {
        const TensorEntry *entry = file.find(name);
        if (entry == nullptr) test::note(std::format("tensor '{}' is missing in {}", name, TORCH_GOLDEN_PATH));
        REQUIRE(entry != nullptr);
        std::span<const Element> values = tensor_entry_as_span<Element>(*entry, dtype);
        return {values.begin(), values.end()};
    }
};

TorchGolden open_torch_golden() {
    auto file = safetensors_read(TORCH_GOLDEN_PATH);
    if (!file) test::note(std::format("{} (written by tools/make_muon_golden.py)", file.error()));
    REQUIRE(file.has_value());
    return TorchGolden{std::move(*file)};
}

}  // namespace

// The coefficient tables, checked through what they promise for a single singular value: a typo in a coefficient moves
// these bands.
TEST_CASE(newton_schulz_schedules_put_singular_values_into_their_bands) {
    auto band = [](std::span<const gpu::NewtonSchulzStep> schedule, double low_input) {
        double low = INFINITY, high = -INFINITY;
        for (int i = 0; i <= 10000; ++i) {
            double x = low_input + (1.0 - low_input) * i / 10000.0;
            for (const gpu::NewtonSchulzStep &step : schedule) x = step.a * x + step.b * x * x * x + step.c * std::pow(x, 5);
            low = std::min(low, x);
            high = std::max(high, x);
        }
        return std::pair{low, high};
    };
    auto [pufferlib_low, pufferlib_high] = band(gpu::NEWTON_SCHULZ_PUFFERLIB, 1e-2);
    CHECK(pufferlib_low > 0.975 && pufferlib_high < 1.035);
    auto [torch_low, torch_high] = band(gpu::NEWTON_SCHULZ_TORCH, 1e-2);
    CHECK(torch_low > 0.67 && torch_low < 0.70 && torch_high > 1.12 && torch_high < 1.15);
    test::note(std::format("singular values from [0.01, 1] after five steps: PufferLib's schedule [{:.3f}, {:.3f}], "
                           "torch's [{:.3f}, {:.3f}]",
                           pufferlib_low, pufferlib_high, torch_low, torch_high));
}

TEST_CASE(momentum_and_normalisation_kernels_match_the_host_reference_bit_for_bit) {
    gpu::Device device;
    gpu::device_open(device, 0);
    const int64_t n = 70001;  // not a multiple of the block size
    const std::vector<float> grads = random_values(n, 1e-3f, 1);
    const std::vector<float> initial_momentum = random_values(n, 5e-4f, 2);
    // a gradient norm of 2 clipped to 0.5, and no clipping
    for (float max_grad_norm : {0.5f, 0.0f}) {
        for (double momentum : {0.95, 0.3}) {  // both of torch's lerp formulas in both lerps
            const std::vector<double> sum_squares{4.0};
            const double *device_sum_squares = upload(device, sum_squares, "sum_squares");
            float *device_momentum = upload(device, initial_momentum, "momentum");
            uint16_t *device_update = gpu::device_alloc<uint16_t>(device, n, "update");
            double *partial = gpu::device_alloc<double>(device, spc_reduce_partial_count(n), "partial");
            double *update_sum_squares = gpu::device_alloc<double>(device, 1, "update_sum_squares");
            SpcMuonMomentum step{
                .grads = upload(device, grads, "grads"),
                .momentum_buffer = device_momentum,
                .grad_sum_squares = device_sum_squares,
                .update_out = device_update,
                .partial_scratch = partial,
                .sum_squares_out = update_sum_squares,
                .n = n,
                .max_grad_norm = max_grad_norm,
                .first_weight = (float) (1.0 - momentum),
                .momentum = (float) momentum,
            };
            SPC_CUDA(spc_muon_momentum(device.stream, &step));
            const std::vector<float> momentum_after = gpu::device_download(device, device_momentum, n);
            const std::vector<uint16_t> update = gpu::device_download(device, device_update, n);
            const double gpu_sum = gpu::device_download(device, update_sum_squares, 1)[0];

            std::vector<float> expected_momentum = initial_momentum;
            const float clip = max_grad_norm > 0.0f ? std::min(max_grad_norm / (2.0f + 1e-6f), 1.0f) : 1.0f;
            const std::vector<uint16_t> expected_update = reference::muon_momentum(grads, expected_momentum, clip, momentum);
            CHECK_ARRAY_EQ(momentum_after, expected_momentum);
            CHECK_ARRAY_EQ(update, expected_update);
            double host_sum = 0.0;
            for (float value : bf16_values(expected_update)) host_sum += (double) value * value;
            CHECK_NEAR(gpu_sum, host_sum, 1e-12 * host_sum);

            // the normalisation from the same sum: the same bits
            SPC_CUDA(spc_muon_normalize(device.stream, device_update, n, update_sum_squares, gpu::MUON_NORM_EPS));
            std::vector<uint16_t> expected_normalised = expected_update;
            reference::muon_normalize(expected_normalised, gpu::MUON_NORM_EPS);
            CHECK_ARRAY_EQ(gpu::device_download(device, device_update, n), expected_normalised);
        }
    }
    // an all-zero update divides by eps instead of by 0
    std::vector<uint16_t> zeros(64, 0);
    uint16_t *device_zeros = upload(device, zeros, "zeros");
    double *zero_sum = upload(device, std::vector<double>{0.0}, "zero_sum");
    SPC_CUDA(spc_muon_normalize(device.stream, device_zeros, 64, zero_sum, gpu::MUON_NORM_EPS));
    CHECK_ARRAY_EQ(gpu::device_download(device, device_zeros, 64), zeros);
    gpu::device_close(device);
}

// The GPU's iteration (bf16 products with float32 sums in cuBLASLt's order) against the host's (sums in double): at
// small, rectangular and production shapes, wide and tall, with both schedules.
TEST_CASE(newton_schulz_on_the_gpu_follows_the_host_reference) {
    gpu::Device device;
    gpu::device_open(device, 0);
    struct Shape {
        int rows, cols;
    };
    double worst = 0.0;
    for (Shape shape : {Shape{24, 40}, Shape{40, 16}, Shape{128, 128}, Shape{256, 256}, Shape{256, 1024},
                        Shape{300, 64}}) {
        for (bool pufferlib : {true, false}) {
            std::span<const gpu::NewtonSchulzStep> schedule = pufferlib
                                                                  ? std::span<const gpu::NewtonSchulzStep>(gpu::NEWTON_SCHULZ_PUFFERLIB)
                                                                  : std::span<const gpu::NewtonSchulzStep>(gpu::NEWTON_SCHULZ_TORCH);
            // a raw update (spread singular values), normalised
            std::vector<uint16_t> input((size_t) shape.rows * shape.cols);
            const std::vector<float> values = random_values(input.size(), 1.0f, 10 + shape.rows);
            for (size_t i = 0; i < input.size(); ++i) input[i] = f32_to_bf16_bits(values[i]);
            reference::muon_normalize(input, gpu::MUON_NORM_EPS);
            const std::vector<uint16_t> gpu_result = gpu_newton_schulz(device, input, shape.rows, shape.cols, schedule);
            const std::vector<uint16_t> host_result =
                reference::muon_newton_schulz(input, shape.rows, shape.cols, schedule);
            const double error = relative_error(bf16_values(gpu_result), bf16_values(host_result));
            test::note(std::format("{} x {}, {} schedule: GPU against host {:.2e} (relative Frobenius), {:.1f} % of the "
                                   "values bit-identical",
                                   shape.rows, shape.cols, pufferlib ? "PufferLib's" : "torch's", error,
                                   100.0 * exact_fraction(gpu_result, host_result)));
            CHECK(error <= 1e-2);
            worst = std::max(worst, error);
        }
    }
    test::note(std::format("worst relative Frobenius difference of the GPU's iteration from the host's: {:.2e}", worst));
    gpu::device_close(device);
}

// The iteration at the trainer's matrix shapes (the trunk, an encoder's second layer, a head's first layer, and their
// transposes): with PufferLib's schedule a well-conditioned update ends nearly semi-orthogonal, with torch's further
// from it (its singular values end between 0.68 and 1.13).
TEST_CASE(newton_schulz_makes_production_shapes_nearly_orthogonal) {
    gpu::Device device;
    gpu::device_open(device, 0);
    struct Shape {
        int rows, cols;
    };
    for (Shape shape : {Shape{1024, 1152}, Shape{1024, 1024}, Shape{256, 1024}, Shape{1024, 256}, Shape{256, 256},
                        Shape{128, 128}}) {
        const std::vector<uint16_t> input = conditioned_input(shape.rows, shape.cols, 100 + shape.cols);
        const double input_deviation = rms_orthogonality_deviation(input, shape.rows, shape.cols);
        const double pufferlib = rms_orthogonality_deviation(
            gpu_newton_schulz(device, input, shape.rows, shape.cols, gpu::NEWTON_SCHULZ_PUFFERLIB), shape.rows, shape.cols);
        const double torch = rms_orthogonality_deviation(
            gpu_newton_schulz(device, input, shape.rows, shape.cols, gpu::NEWTON_SCHULZ_TORCH), shape.rows, shape.cols);
        test::note(std::format("{} x {}: RMS of s^2 - 1 over the singular values: input {:.3f}, after PufferLib's "
                               "schedule {:.4f}, after torch's {:.4f}",
                               shape.rows, shape.cols, input_deviation, pufferlib, torch));
        CHECK(input_deviation > 0.9);  // the normalised input is far from orthogonal
        CHECK(pufferlib <= 0.07);      // its singular values end in [0.978, 1.032]: |s^2 - 1| <= 0.065
        CHECK(torch > 2.0 * pufferlib);
    }
    gpu::device_close(device);
}

// Three steps of gpu::muon_step with torch's coefficients against torch.optim.Muon's (PyTorch 2.12 on an RTX 5090).
TEST_CASE(muon_steps_match_torch_optim_muon) {
    const TorchGolden golden = open_torch_golden();
    const int step_count = std::stoi(golden.metadata("steps"));
    const double learning_rate = std::stod(golden.metadata("learning_rate"));
    const double weight_decay = std::stod(golden.metadata("weight_decay"));
    const double momentum = std::stod(golden.metadata("momentum"));
    REQUIRE(golden.metadata("ns_coefficients") == "3.4445,-4.775,2.0315" && golden.metadata("ns_steps") == "5");
    REQUIRE(golden.metadata("adjust_lr_fn") == "match_rms_adamw");
    gpu::Device device;
    gpu::device_open(device, 0);
    for (const char *case_name : {"wide", "tall", "square"}) {
        const std::string prefix = std::string(case_name) + "/";
        const TensorEntry *entry = golden.file.find(prefix + "param_initial");
        REQUIRE(entry != nullptr && entry->shape.size() == 2);
        const int rows = (int) entry->shape[0], cols = (int) entry->shape[1];
        const int64_t n = (int64_t) rows * cols;
        std::vector<float> params = golden.tensor<float>(prefix + "param_initial", "F32");
        float *device_params = upload(device, params, "params");
        float *device_grads = gpu::device_alloc<float>(device, n, "grads");
        float *device_momentum = gpu::device_alloc<float>(device, n, "momentum");
        double *no_norm = upload(device, std::vector<double>{0.0}, "norm");
        gpu::MuonWorkspace workspace;
        gpu::muon_workspace_create(device, workspace, n, std::min(rows, cols));
        for (int step = 1; step <= step_count; ++step) {
            const std::vector<float> grads = golden.tensor<float>(std::format("{}grad_step{}", prefix, step), "F32");
            gpu::device_upload(device, device_grads, grads);
            const std::vector<float> params_before = gpu::device_download(device, device_params, n);
            const gpu::MuonStep muon{
                .params = device_params,
                .grads = device_grads,
                .momentum_buffer = device_momentum,
                .grad_sum_squares = no_norm,
                .rows = rows,
                .cols = cols,
                .max_grad_norm = 0.0f,
                .momentum = momentum,
                .learning_rate = learning_rate,
                .weight_decay = weight_decay,
                .update_rms = 0.2,
                .schedule = gpu::NEWTON_SCHULZ_TORCH,
            };
            const uint16_t *orthogonalized = gpu::muon_step(device, workspace, muon);
            // the momentum buffer: the same float32 operations as torch's lerp kernels
            CHECK_ARRAY_EQ(gpu::device_download(device, device_momentum, n),
                           golden.tensor<float>(std::format("{}momentum_step{}", prefix, step), "F32"));
            if (step == 1) {
                // the orthogonalised update: bf16 products whose float32 sums may be added in another order
                const std::vector<uint16_t> ours = gpu::device_download(device, orthogonalized, n);
                const std::vector<uint16_t> theirs = golden.tensor<uint16_t>(prefix + "orthogonalized_step1", "BF16");
                const double error = relative_error(bf16_values(ours), bf16_values(theirs));
                test::note(std::format("{}: orthogonalised update against torch's {:.2e} (relative Frobenius), {:.1f} % "
                                       "of the values bit-identical",
                                       case_name, error, 100.0 * exact_fraction(ours, theirs)));
                CHECK(error <= 1e-2);
                // the iteration's input is torch's Nesterov update rounded to bf16: the host reference from torch's
                // float32 update gives the same orthogonalised update as the GPU
                const std::vector<float> torch_update = golden.tensor<float>(prefix + "update_step1", "F32");
                std::vector<uint16_t> input(n);
                for (int64_t i = 0; i < n; ++i) input[i] = f32_to_bf16_bits(torch_update[i]);
                reference::muon_normalize(input, gpu::MUON_NORM_EPS);
                const std::vector<uint16_t> host = reference::muon_newton_schulz(input, rows, cols, gpu::NEWTON_SCHULZ_TORCH);
                CHECK(relative_error(bf16_values(ours), bf16_values(host)) <= 1e-2);
            }
            // the weights: the step from the previous weights against torch's
            const std::vector<float> ours = gpu::device_download(device, device_params, n);
            const std::vector<float> theirs = golden.tensor<float>(std::format("{}param_step{}", prefix, step), "F32");
            std::vector<float> our_change(n), their_change(n);
            for (int64_t i = 0; i < n; ++i) {
                our_change[i] = ours[i] - params_before[i];
                their_change[i] = theirs[i] - params_before[i];
            }
            const double error = relative_error(our_change, their_change);
            test::note(std::format("{} step {}: weight change against torch's {:.2e} (relative Frobenius)", case_name,
                                   step, error));
            CHECK(error <= 1e-2);
            // continue from torch's weights, so that every step is compared from the same start
            gpu::device_upload(device, device_params, theirs);
        }
    }
    gpu::device_close(device);
}

// A whole step at the trainer's settings (PufferLib's schedule, clipping, update_rms 0.4) against the host reference,
// and the step's size: an RMS of update_rms times the learning rate per element.
TEST_CASE(a_muon_step_matches_the_host_reference_and_has_the_requested_rms) {
    gpu::Device device;
    gpu::device_open(device, 0);
    struct Shape {
        int rows, cols;
    };
    for (Shape shape : {Shape{256, 1024}, Shape{300, 64}}) {
        const int64_t n = (int64_t) shape.rows * shape.cols;
        std::vector<float> params = random_values(n, 0.1f, 20);
        const std::vector<float> grads = random_values(n, 1e-4f, 21);
        std::vector<float> momentum_buffer = random_values(n, 5e-5f, 22);
        float *device_params = upload(device, params, "params");
        float *device_momentum = upload(device, momentum_buffer, "momentum");
        const double sum_squares = 9.0;  // a norm of 3, clipped to 0.5
        gpu::MuonWorkspace workspace;
        gpu::muon_workspace_create(device, workspace, n, std::min(shape.rows, shape.cols));
        const gpu::MuonStep muon{
            .params = device_params,
            .grads = upload(device, grads, "grads"),
            .momentum_buffer = device_momentum,
            .grad_sum_squares = upload(device, std::vector<double>{sum_squares}, "sum_squares"),
            .rows = shape.rows,
            .cols = shape.cols,
            .max_grad_norm = 0.5f,
            .momentum = 0.95,
            .learning_rate = 5e-4,
            .weight_decay = 0.01,
            .update_rms = 0.4,
            .schedule = gpu::NEWTON_SCHULZ_PUFFERLIB,
        };
        gpu::muon_step(device, workspace, muon);
        const std::vector<float> initial_params = params;
        const std::vector<uint16_t> host_update =
            reference::muon_step(params, grads, momentum_buffer, std::min(0.5f / (3.0f + 1e-6f), 1.0f), muon);
        CHECK_ARRAY_EQ(gpu::device_download(device, device_momentum, n), momentum_buffer);
        const std::vector<float> gpu_params = gpu::device_download(device, device_params, n);
        std::vector<float> gpu_change(n), host_change(n);
        double change_squares = 0.0;
        const float decay = (float) (1.0 - muon.learning_rate * muon.weight_decay);
        for (int64_t i = 0; i < n; ++i) {
            gpu_change[i] = gpu_params[i] - initial_params[i];
            host_change[i] = params[i] - initial_params[i];
            const double step = (double) gpu_params[i] - (double) (initial_params[i] * decay);
            change_squares += step * step;
        }
        const double error = relative_error(gpu_change, host_change);
        const double rms = std::sqrt(change_squares / (double) n) / muon.learning_rate;
        test::note(std::format("{} x {}: step against the host reference {:.2e} (relative Frobenius); its RMS per "
                               "element {:.4f} learning rates (update_rms {})",
                               shape.rows, shape.cols, error, rms, muon.update_rms));
        CHECK(error <= 1e-2);
        CHECK(std::abs(rms - muon.update_rms) <= 0.04 * muon.update_rms);
        CHECK(!host_update.empty());
    }
    gpu::device_close(device);
}

// The AdamW kernel's skip mask: marked elements keep their parameter and moments, the others get the bits of a run
// without a mask.
TEST_CASE(adamw_leaves_the_elements_of_muon_matrices_alone) {
    gpu::Device device;
    gpu::device_open(device, 0);
    const int64_t n = 5000;
    const std::vector<float> params = random_values(n, 0.1f, 30), grads = random_values(n, 1e-3f, 31);
    const std::vector<float> first = random_values(n, 1e-4f, 32);
    std::vector<float> second = random_values(n, 1e-7f, 33);
    for (float &value : second) value = std::abs(value);
    std::vector<uint8_t> skip(n, 0);
    for (int64_t i = 1000; i < 2500; ++i) skip[i] = 1;
    const double *norm = upload(device, std::vector<double>{1.0}, "norm");
    const uint8_t *device_skip = upload(device, skip, "skip");
    std::vector<std::vector<float>> results;
    for (bool with_skip : {false, true}) {
        SpcAdamW step{
            .params = upload(device, params, "params"),
            .grads = upload(device, grads, "grads"),
            .first_moment = upload(device, first, "first"),
            .second_moment = upload(device, second, "second"),
            .grad_sum_squares = norm,
            .n = n,
            .max_grad_norm = 0.5f,
            .decay_factor = 1.0f - 5e-4f * 0.01f,
            .one_minus_beta1 = 0.1f,
            .beta2 = 0.999f,
            .one_minus_beta2 = 0.001f,
            .step_size = 5e-4f,
            .bias_correction2_sqrt = 1.0f,
            .eps = 1e-8f,
            .skip = with_skip ? device_skip : nullptr,
        };
        SPC_CUDA(spc_adamw_step(device.stream, &step));
        for (const float *buffer : {step.params, step.first_moment, step.second_moment}) {
            results.push_back(gpu::device_download(device, buffer, n));
        }
    }
    const std::vector<float> *initial[3] = {&params, &first, &second};
    for (int buffer = 0; buffer < 3; ++buffer) {
        const std::vector<float> &plain = results[buffer], &masked = results[3 + buffer];
        int64_t wrong = 0;
        for (int64_t i = 0; i < n; ++i) {
            const float expected = skip[i] ? (*initial[buffer])[i] : plain[i];
            wrong += std::memcmp(&masked[i], &expected, sizeof(float)) != 0;
        }
        CHECK_EQ(wrong, int64_t{0});
    }
    gpu::device_close(device);
}

// Batched CUDA-graphed Muon (muon_batch_create / muon_batch_step) against sequential muon_step across wide, tall, and
// square shapes over multiple steps with varying learning rates and gradient norms: every parameter and momentum
// element must match bit for bit.
TEST_CASE(muon_batch_step_matches_sequential_muon_step_bit_for_bit) {
    gpu::Device device;
    gpu::device_open(device, 0);
    struct Shape {
        int rows, cols;
    };
    const std::vector<Shape> shapes = {
        {1024, 1152}, {1024, 1024}, {256, 1024}, {256, 256}, {128, 128}, {300, 64},
    };
    int64_t max_n = 0;
    int max_short = 0;
    struct MatrixBuffers {
        int rows = 0, cols = 0;
        int64_t n = 0;
        float *seq_params = nullptr, *seq_momentum = nullptr;
        float *batch_params = nullptr, *batch_momentum = nullptr;
        float *grads = nullptr;
    };
    std::vector<MatrixBuffers> bufs(shapes.size());
    std::vector<gpu::MuonBatchMatrix> batch_matrices(shapes.size());
    double *grad_sum_squares = upload(device, std::vector<double>{4.0}, "grad_sum_squares");
    for (size_t i = 0; i < shapes.size(); ++i) {
        const int rows = shapes[i].rows, cols = shapes[i].cols;
        const int64_t n = (int64_t) rows * cols;
        max_n = std::max(max_n, n);
        max_short = std::max(max_short, std::min(rows, cols));
        const std::vector<float> init_p = random_values(n, 0.1f, (uint32_t) (50 + i * 3));
        const std::vector<float> init_m = random_values(n, 5e-5f, (uint32_t) (51 + i * 3));
        bufs[i] = MatrixBuffers{
            .rows = rows,
            .cols = cols,
            .n = n,
            .seq_params = upload(device, init_p, "seq_params"),
            .seq_momentum = upload(device, init_m, "seq_momentum"),
            .batch_params = upload(device, init_p, "batch_params"),
            .batch_momentum = upload(device, init_m, "batch_momentum"),
            .grads = gpu::device_alloc<float>(device, n, "grads"),
        };
        batch_matrices[i] = gpu::MuonBatchMatrix{
            .params = bufs[i].batch_params,
            .grads = bufs[i].grads,
            .momentum_buffer = bufs[i].batch_momentum,
            .grad_sum_squares = grad_sum_squares,
            .rows = rows,
            .cols = cols,
        };
    }
    gpu::MuonWorkspace seq_ws;
    gpu::muon_workspace_create(device, seq_ws, max_n, max_short);
    gpu::MuonBatchWorkspace batch_ws;
    gpu::muon_batch_create(device, batch_ws, batch_matrices, gpu::NEWTON_SCHULZ_PUFFERLIB);

    for (int step = 0; step < 2; ++step) {
        const double lr = step == 0 ? 5e-4 : 2.5e-4;
        const double norm_sq = step == 0 ? 9.0 : 0.16;  // clipped on step 0, unclipped on step 1
        gpu::device_upload(device, grad_sum_squares, std::vector<double>{norm_sq});
        for (size_t i = 0; i < bufs.size(); ++i) {
            gpu::device_upload(device, bufs[i].grads,
                               random_values(bufs[i].n, 1e-3f, (uint32_t) (200 + step * 32 + i)));
        }
        for (const MatrixBuffers &m : bufs) {
            const gpu::MuonStep ms{
                .params = m.seq_params,
                .grads = m.grads,
                .momentum_buffer = m.seq_momentum,
                .grad_sum_squares = grad_sum_squares,
                .rows = m.rows,
                .cols = m.cols,
                .max_grad_norm = 0.5f,
                .momentum = 0.95,
                .learning_rate = lr,
                .weight_decay = 0.01,
                .update_rms = 0.4,
                .schedule = gpu::NEWTON_SCHULZ_PUFFERLIB,
            };
            gpu::muon_step(device, seq_ws, ms);
        }
        gpu::muon_batch_step(device, batch_ws, 0.5f, 0.95, lr, 0.01, 0.4);
        for (const MatrixBuffers &m : bufs) {
            CHECK_ARRAY_EQ(gpu::device_download(device, m.batch_momentum, m.n),
                           gpu::device_download(device, m.seq_momentum, m.n));
            CHECK_ARRAY_EQ(gpu::device_download(device, m.batch_params, m.n),
                           gpu::device_download(device, m.seq_params, m.n));
        }
    }
    gpu::device_close(device);
}
