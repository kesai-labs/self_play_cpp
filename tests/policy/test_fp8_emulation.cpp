// The FP8 emulation of the policy's passes (policy/policy.hpp, "FP8 emulation") on the parameters, observation rows
// and loss gradients of the parity tests' golden files: the shared second design with bf16 heads at the small and at
// the production sizes, and the second design with two networks.
//
// There is no PyTorch counterpart to compare with (the reference has no FP8 path), so the tests pin what the
// emulation is defined to be:
//   - the operands of the backbone's products are FP8 values where the file comment says so, and only there: the
//     weights' working copies, every trunk layer's input and the encoders' stored second-layer input are, the trunk's
//     output and the first-layer weights are not;
//   - the kernels' own rounding is tested bit for bit in tests/gpu/test_fp8.cpp; here the trunk inputs are checked
//     against the host's rounding of the values of the pass without the emulation, layer by layer as far as the
//     inputs of a layer are still the same;
//   - the rollout's pass and the training pass give the same outputs bit for bit;
//   - "forward" and "all" differ in the gradients only, and "disabled" after "all" is the pass without it, bit
//     for bit;
//   - outputs and gradients stay near the bf16 ones. The bounds are loose on purpose: they say that a rounding went
//     to the right tensor at the right scale (a wrong scale, a rounded head input or a gradient rounded twice is far
//     outside), not how well a network trains with it. Measured values are in the notes.
#include "base/float_formats.hpp"
#include "gpu/reference/fp8_reference.hpp"
#include "policy/policy_io.hpp"
#include "tests/policy/golden_file.hpp"

#include <algorithm>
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
    policy_create(fixture.device, fixture.policy, golden::policy_shape(fixture.golden_file));
    auto params = policy_params_from_file(fixture.policy.layout, fixture.golden_file.file, "param/");
    if (!params) test::note(params.error());
    REQUIRE(params.has_value());
    policy_upload_params(fixture.device, fixture.policy, *params);
    std::vector<uint16_t> observations = golden::tensor<uint16_t>(fixture.golden_file, "obs", "F16");
    fixture.row_count = golden::metadata_int(fixture.golden_file, "row_count");
    REQUIRE(observations.size() == (size_t) fixture.row_count * fixture.policy.shape.observation.row_float_count);
    fixture.observations = gpu::device_alloc<uint16_t>(fixture.device, observations.size(), "observations");
    gpu::device_upload(fixture.device, fixture.observations, observations);
}

// What both passes of a policy leave behind, with one setting of the emulation.
struct Passes {
    std::vector<float> logits, values;                      // the training pass
    std::vector<float> inference_logits, inference_values;  // the rollout's pass
    std::vector<float> grads;                               // [layout.total_count]
    // of the network with the actor's backbone (the shared one): the trunk's stored activations
    // [layers + 1][rows * width], the encoders' stored second-layer inputs, and the weights' working copies
    std::vector<std::vector<uint16_t>> trunk_in, normed, trunk_weight, encoder_w2, encoder_w2_chunked, encoder_w1;
    std::vector<int32_t> normed_codes;  // per encoder: whether the workspace held normed as codes (decoded above)
    // native FP8 trunk: the values the codes of every layer's input stand for, as bf16 (empty otherwise)
    std::vector<std::vector<uint16_t>> trunk_in_code_values;
    // what the backward pass leaves in its two gradient buffers (three trunk layers): the gradient of the first
    // layer's output [rows][hidden] and the gradient of the encoders' pooled values [rows][concat]
    std::vector<uint16_t> grad_first_layer_output, grad_pooled;
};

// nvfp4_stream: the training workspace's stream of stochastic roundings (TrainWorkspace::nvfp4_stream)
Passes run_passes(Fixture &fixture, const Fp8Options &options, int row_count, uint32_t nvfp4_stream = 0) {
    gpu::Device &device = fixture.device;
    Policy &policy = fixture.policy;
    const PolicyShape &shape = policy.shape;
    const int layer_count = shape.sizes.backbone_layer_count;
    const size_t rows = (size_t) row_count;
    policy_set_fp8(device, policy, options);
    SPC_CUDA(spc_zero_f32(device.stream, policy.grads, policy.layout.total_count));
    Passes passes;

    InferenceWorkspace inference;
    inference_workspace_create(device, inference, shape, row_count);
    policy_forward_inference(device, policy, inference, fixture.observations, nullptr, row_count);
    passes.inference_logits = gpu::device_download(device, inference.logits, rows * shape.sizes.action_count);
    passes.inference_values = gpu::device_download(device, inference.values, rows);
    // again on the same workspace: a native trunk's kernels then write their codes at the right predicted scales (the
    // first call's predictions were wrong and resolved), and the outputs are the same
    policy_forward_inference(device, policy, inference, fixture.observations, nullptr, row_count);
    CHECK(gpu::device_download(device, inference.logits, rows * shape.sizes.action_count) == passes.inference_logits);
    CHECK(gpu::device_download(device, inference.values, rows) == passes.inference_values);

    TrainWorkspace train;
    train_workspace_create(device, train, shape, row_count, options);
    train.nvfp4_stream = nvfp4_stream;
    policy_prepare_chunk(device, policy, train, fixture.observations, nullptr, row_count);
    // the golden loss gradients are for all rows of the file: the first row_count of them
    const auto loss_gradient = [&](const char *name, size_t columns) {
        std::vector<float> gradient = golden::f32(fixture.golden_file, name);
        gradient.resize(rows * columns);
        return gradient;
    };
    const auto download_actor_backbone = [&]() {
        for (int layer = 0; layer <= layer_count; ++layer) {
            const size_t width = layer == 0 ? shape.concat_width : shape.sizes.hidden_width;
            passes.trunk_in.push_back(gpu::device_download(device, train.trunk_in[layer], rows * width));
        }
        for (size_t encoder_idx = 0; encoder_idx < shape.encoders.size(); ++encoder_idx) {
            const EncoderShape &encoder = shape.encoders[encoder_idx];
            const size_t count = rows * encoder.obs.slot_count * encoder.width;
            passes.normed_codes.push_back(train.normed_codes[encoder_idx]);
            if (train.normed_codes[encoder_idx] == 0) {
                passes.normed.push_back(
                    gpu::device_download(device, reinterpret_cast<const uint16_t *>(train.normed[encoder_idx]), count));
                continue;
            }
            // e4m3 codes (native FP8): the bf16 values they stand for, at the fixed scale or (normed_codes 2, per-block
            // scaling) at the scales stored behind the codes
            const bool block = train.normed_codes[encoder_idx] == 2;
            const size_t stride = (size_t) spc_mx_scale_stride(encoder.width);
            const size_t scale_count = block ? rows * encoder.obs.slot_count * stride : 0;
            const std::vector<uint8_t> stored = gpu::device_download(device, train.normed[encoder_idx], count + scale_count);
            std::vector<uint16_t> values(count);
            for (size_t index = 0; index < count; ++index) {
                const int shift = block ? (int) stored[count + index / encoder.width * stride + index % encoder.width / 32] - 127
                                        : SPC_FP8_NORMED_SHIFT;
                values[index] = f32_to_bf16_bits(std::ldexp(reference::fp8_code_value(stored[index], SPC_FP8_E4M3), shift));
            }
            passes.normed.push_back(std::move(values));
        }
        if (!train.trunk_in_codes.empty()) {
            // per tensor: one shift per layer (the first of a pair); per block (trunk_in_scales): a scale per row and
            // block of 32 columns
            const bool block = !train.trunk_in_scales.empty();
            const std::vector<int32_t> shifts = gpu::device_download(device, train.trunk_in_shifts, 2 * (size_t) layer_count);
            for (int layer = 0; layer < layer_count; ++layer) {
                const size_t width = layer == 0 ? shape.concat_width : shape.sizes.hidden_width;
                const size_t stride = (size_t) spc_mx_scale_stride((int) width);
                const std::vector<uint8_t> codes = gpu::device_download(device, train.trunk_in_codes[layer], rows * width);
                const std::vector<uint8_t> scales =
                    block ? gpu::device_download(device, train.trunk_in_scales[layer], rows * stride) : std::vector<uint8_t>();
                std::vector<uint16_t> values(codes.size());
                for (size_t index = 0; index < codes.size(); ++index) {
                    const int shift = block ? (int) scales[index / width * stride + index % width / 32] - 127 : shifts[2 * layer];
                    values[index] = f32_to_bf16_bits(std::ldexp(reference::fp8_code_value(codes[index], SPC_FP8_E4M3), shift));
                }
                passes.trunk_in_code_values.push_back(std::move(values));
            }
        }
    };
    if (shape.design.shared_network) {
        policy_forward_train_shared(device, policy, train, row_count);
        passes.logits = gpu::device_download(device, train.head_out, rows * shape.sizes.action_count);
        passes.values = gpu::device_download(device, train.critic_head_out, rows);
        download_actor_backbone();
        gpu::device_upload(device, train.grad_head_out, loss_gradient("ppo/grad_logits", shape.sizes.action_count));
        gpu::device_upload(device, train.critic_grad_head_out, loss_gradient("ppo/grad_values", 1));
        policy_backward_shared(device, policy, train, row_count);
    } else {
        for (Network network : {Network::actor, Network::critic}) {
            const bool actor = network == Network::actor;
            const size_t columns = actor ? shape.sizes.action_count : 1;
            policy_forward_train(device, policy, network, train, row_count);
            (actor ? passes.logits : passes.values) = gpu::device_download(device, train.head_out, rows * columns);
            if (actor) download_actor_backbone();
            gpu::device_upload(device, train.grad_head_out,
                               loss_gradient(actor ? "ppo/grad_logits" : "ppo/grad_values", columns));
            policy_backward(device, policy, network, train, row_count);
        }
    }
    passes.grads = gpu::device_download(device, policy.grads, policy.layout.total_count);
    if (layer_count == 3) {
        // trunk_backward_relu swaps its two buffers once per layer (the last network's pass, when there are two)
        passes.grad_first_layer_output = gpu::device_download(device, train.grad_a, rows * shape.sizes.hidden_width);
        passes.grad_pooled = gpu::device_download(device, train.grad_b, rows * shape.concat_width);
    }

    const NetworkWeights &weights = policy.weights[(int) Network::actor];
    for (int layer = 0; layer < layer_count; ++layer) {
        const size_t in_width = layer == 0 ? shape.concat_width : shape.sizes.hidden_width;
        passes.trunk_weight.push_back(
            gpu::device_download(device, weights.trunk_weight[layer], (size_t) shape.sizes.hidden_width * in_width));
    }
    for (size_t encoder_idx = 0; encoder_idx < shape.encoders.size(); ++encoder_idx) {
        const size_t width = shape.encoders[encoder_idx].width;
        const NetworkWeights::EncoderBuffers &buffers = weights.encoder_buffers[encoder_idx];
        passes.encoder_w2.push_back(gpu::device_download(device, buffers.w2, width * width));
        passes.encoder_w2_chunked.push_back(gpu::device_download(device, buffers.w2_chunked, width * width));
        passes.encoder_w1.push_back(
            gpu::device_download(device, buffers.w1_padded, width * shape.encoders[encoder_idx].feature_pad));
    }
    return passes;
}

std::vector<float> as_f32(const std::vector<uint16_t> &bits) {
    std::vector<float> values(bits.size());
    for (size_t index = 0; index < bits.size(); ++index) values[index] = bf16_bits_to_f32(bits[index]);
    return values;
}

// The share of a bf16 tensor's values that are values of the format at the scale of the tensor's largest magnitude
// (1 for a tensor that spc_fp8_round_bf16 rounded: its largest value may have moved to the scale below, where every
// value of the scale above still is one).
double fp8_share(const std::vector<uint16_t> &bits, int format) {
    const std::vector<float> values = as_f32(bits);
    float amax = 0.0f;
    for (float value : values) amax = std::max(amax, std::fabs(value));
    if (amax == 0.0f) return 1.0;
    const int shift = reference::fp8_shift_of_amax(amax, format);
    size_t count = 0;
    for (float value : values) count += reference::fp8_representable(value, format, shift);
    return (double) count / (double) values.size();
}

double fp8_share_at(const std::vector<uint16_t> &bits, int shift) {
    size_t count = 0;
    for (uint16_t value : bits) count += reference::fp8_representable(bf16_bits_to_f32(value), SPC_FP8_E4M3, shift);
    return (double) count / (double) bits.size();
}

std::vector<uint16_t> host_rounded(const std::vector<uint16_t> &bits, int format) {
    std::vector<float> values = as_f32(bits);
    reference::fp8_round_tensor(values, format);
    std::vector<uint16_t> rounded(bits.size());
    for (size_t index = 0; index < bits.size(); ++index) rounded[index] = f32_to_bf16_bits(values[index]);
    return rounded;
}

// What rounding a tensor of the pass without the emulation would do to it: how much of it lies where the format
// has run out of bits. For the notes; the tests do not depend on it.
std::string rounding_statistics(const std::vector<uint16_t> &bits, int format) {
    const std::vector<float> values = as_f32(bits);
    float amax = 0.0f;
    for (float value : values) amax = std::max(amax, std::fabs(value));
    if (amax == 0.0f) return "all zero";
    const int shift = reference::fp8_shift_of_amax(amax, format);
    const double smallest_normal = std::ldexp(1.0, shift + (format == SPC_FP8_E4M3 ? -6 : -14));
    size_t nonzero = 0, below_normal = 0, to_zero = 0;
    double error_squares = 0.0, squares = 0.0, below_normal_squares = 0.0;
    std::vector<float> magnitudes;
    for (float value : values) {
        if (value == 0.0f) continue;
        ++nonzero;
        magnitudes.push_back(std::fabs(value));
        const float rounded = reference::fp8_round(value, format, shift);
        const bool small = std::fabs(value) < smallest_normal;
        below_normal += small;
        to_zero += rounded == 0.0f;
        error_squares += ((double) rounded - value) * ((double) rounded - value);
        squares += (double) value * value;
        if (small) below_normal_squares += (double) value * value;
    }
    std::nth_element(magnitudes.begin(), magnitudes.begin() + magnitudes.size() / 2, magnitudes.end());
    return std::format("largest {:.3g}, median of the non-zero {:.3g} (2^{:.1f} of the largest), {:.1f} % non-zero; of "
                       "those {:.2f} % below the smallest normal value {:.3g} (they hold {:.2e} of the squared norm), "
                       "{:.2f} % become zero; rounding error {:.2f} % of the norm",
                       amax, magnitudes[magnitudes.size() / 2], std::log2(magnitudes[magnitudes.size() / 2] / amax),
                       100.0 * (double) nonzero / (double) values.size(), 100.0 * (double) below_normal / (double) nonzero,
                       smallest_normal, below_normal_squares / squares, 100.0 * (double) to_zero / (double) nonzero,
                       100.0 * std::sqrt(error_squares / squares));
}

struct Closeness {
    double cosine = 1.0;
    double relative_to_peak = 0.0;  // largest |a - b| over the largest |b|
};

Closeness closeness(const float *actual, const float *expected, size_t count) {
    double dot = 0.0, actual_norm = 0.0, expected_norm = 0.0, max_abs = 0.0, peak = 0.0;
    for (size_t index = 0; index < count; ++index) {
        dot += (double) actual[index] * expected[index];
        actual_norm += (double) actual[index] * actual[index];
        expected_norm += (double) expected[index] * expected[index];
        max_abs = std::max(max_abs, (double) std::fabs(actual[index] - expected[index]));
        peak = std::max(peak, (double) std::fabs(expected[index]));
    }
    Closeness result;
    if (actual_norm > 0.0 && expected_norm > 0.0) result.cosine = dot / std::sqrt(actual_norm * expected_norm);
    result.relative_to_peak = peak > 0.0 ? max_abs / peak : max_abs;
    return result;
}

Closeness closeness(const std::vector<float> &actual, const std::vector<float> &expected) {
    REQUIRE(actual.size() == expected.size());
    return closeness(actual.data(), expected.data(), expected.size());
}

// The least cosine between two gradients over the parameter tensors whose name passes the filter, with its tensor.
struct LeastCosine {
    double cosine = 1.0;
    std::string name;
};

template <class Filter>
LeastCosine least_gradient_cosine(const ParamLayout &layout, const std::vector<float> &actual,
                                  const std::vector<float> &expected, Filter &&filter) {
    LeastCosine least;
    for (const ParamTensor &tensor : layout.tensors) {
        if (!filter(tensor.name)) continue;
        const Closeness one = closeness(actual.data() + tensor.offset, expected.data() + tensor.offset, tensor.element_count);
        if (one.cosine < least.cosine) least = LeastCosine{one.cosine, tensor.name};
    }
    return least;
}

struct Bounds {
    double output_cosine;            // logits and values of a pass with the emulation against bf16
    double backbone_gradient_cosine; // least over the backbone's tensors, "forward" and "all" with e4m3 gradients
    double e5m2_gradient_cosine;     // the same with e5m2 gradients (2 mantissa bits)
};

void check_emulation(const char *golden_path, const Bounds &bounds) {
    Fixture fixture;
    open_fixture(fixture, golden_path);
    const PolicyShape &shape = fixture.policy.shape;
    const ParamLayout &layout = fixture.policy.layout;
    const int rows = fixture.row_count;
    const int layer_count = shape.sizes.backbone_layer_count;
    CHECK(fixture.policy.fp8.emulation == Fp8Emulation::disabled);  // a created policy computes as before the option

    const Passes plain = run_passes(fixture, Fp8Options{}, rows);
    const Passes forward = run_passes(fixture, Fp8Options{.emulation = Fp8Emulation::forward}, rows);
    const Passes all_e4m3 =
        run_passes(fixture, Fp8Options{.emulation = Fp8Emulation::all, .gradient_format = SPC_FP8_E4M3}, rows);
    const Passes all_e5m2 =
        run_passes(fixture, Fp8Options{.emulation = Fp8Emulation::all, .gradient_format = SPC_FP8_E5M2}, rows);
    const Passes all_again =
        run_passes(fixture, Fp8Options{.emulation = Fp8Emulation::all, .gradient_format = SPC_FP8_E5M2}, rows);
    const Passes plain_again = run_passes(fixture, Fp8Options{}, rows);

    // ---- switching it off restores the pass without it, and a pass is reproducible
    CHECK_ARRAY_EQ(plain_again.logits, plain.logits);
    CHECK_ARRAY_EQ(plain_again.values, plain.values);
    CHECK_ARRAY_EQ(plain_again.grads, plain.grads);
    CHECK_ARRAY_EQ(plain_again.trunk_weight[0], plain.trunk_weight[0]);
    CHECK_ARRAY_EQ(all_again.logits, all_e5m2.logits);
    CHECK_ARRAY_EQ(all_again.grads, all_e5m2.grads);

    // ---- the rollout's pass and the training pass are one function
    for (const Passes *passes : {&plain, &forward, &all_e4m3, &all_e5m2}) {
        CHECK_ARRAY_EQ(passes->inference_logits, passes->logits);
        CHECK_ARRAY_EQ(passes->inference_values, passes->values);
    }

    // ---- "forward" and "all" share the forward pass and differ in the gradients; so do the two gradient formats
    CHECK_ARRAY_EQ(all_e4m3.logits, forward.logits);
    CHECK_ARRAY_EQ(all_e5m2.logits, forward.logits);
    CHECK_ARRAY_EQ(all_e5m2.values, forward.values);
    CHECK(forward.logits != plain.logits);
    CHECK(forward.grads != plain.grads);
    CHECK(all_e4m3.grads != forward.grads);
    CHECK(all_e5m2.grads != all_e4m3.grads);

    // ---- what is an FP8 value and what is not
    for (int layer = 0; layer < layer_count; ++layer) {
        CHECK_EQ(fp8_share(forward.trunk_in[layer], SPC_FP8_E4M3), 1.0);
        CHECK_EQ(fp8_share(forward.trunk_weight[layer], SPC_FP8_E4M3), 1.0);
        CHECK(fp8_share(plain.trunk_weight[layer], SPC_FP8_E4M3) < 0.2);  // bf16 has 16 times the values
        // the weights are the host's rounding of the bf16 working copies
        CHECK_ARRAY_EQ(forward.trunk_weight[layer], host_rounded(plain.trunk_weight[layer], SPC_FP8_E4M3));
    }
    // The first layer's input is the encoders' output, which the emulation changes (their second layer reads rounded
    // weights and activations), so it is not the rounding of the plain pass's. It is a rounding of something: every
    // value an e4m3 value, and about as sparse as the plain one (the ReLU's zeros stay zeros).
    CHECK(fp8_share(plain.trunk_in[0], SPC_FP8_E4M3) < 0.7);
    // the trunk's output is no product's operand in the backbone: the heads read it as bf16
    CHECK(fp8_share(forward.trunk_in[layer_count], SPC_FP8_E4M3) < 0.7);
    for (size_t encoder_idx = 0; encoder_idx < shape.encoders.size(); ++encoder_idx) {
        CHECK_EQ(fp8_share_at(forward.normed[encoder_idx], SPC_FP8_NORMED_SHIFT), 1.0);
        CHECK(fp8_share_at(plain.normed[encoder_idx], SPC_FP8_NORMED_SHIFT) < 0.8);  // half are the ReLU's zeros
        CHECK_EQ(fp8_share(forward.encoder_w2[encoder_idx], SPC_FP8_E4M3), 1.0);
        CHECK_ARRAY_EQ(forward.encoder_w2[encoder_idx], host_rounded(plain.encoder_w2[encoder_idx], SPC_FP8_E4M3));
        CHECK_ARRAY_EQ(forward.encoder_w2_chunked[encoder_idx],
                       host_rounded(plain.encoder_w2_chunked[encoder_idx], SPC_FP8_E4M3));
        CHECK_ARRAY_EQ(forward.encoder_w1[encoder_idx], plain.encoder_w1[encoder_idx]);  // the first layer stays bf16
    }

    // the gradients the trunk hands on: rounded with "all" only, and in the format that was asked for (an e4m3 value
    // with an odd third mantissa bit is no e5m2 value, so about half of the e4m3 gradients are none)
    if (layer_count == 3) {
        for (const std::vector<uint16_t> Passes::*gradient : {&Passes::grad_first_layer_output, &Passes::grad_pooled}) {
            CHECK_EQ(fp8_share(all_e4m3.*gradient, SPC_FP8_E4M3), 1.0);
            CHECK_EQ(fp8_share(all_e5m2.*gradient, SPC_FP8_E5M2), 1.0);
            CHECK(fp8_share(all_e4m3.*gradient, SPC_FP8_E5M2) < 0.9);
            CHECK(fp8_share(forward.*gradient, SPC_FP8_E4M3) < 0.9);
            CHECK(fp8_share(plain.*gradient, SPC_FP8_E4M3) < 0.9);
        }
    }

    // ---- outputs and gradients against bf16
    const Closeness logits = closeness(forward.logits, plain.logits);
    const Closeness values = closeness(forward.values, plain.values);
    CHECK(logits.cosine >= bounds.output_cosine);
    CHECK(values.cosine >= bounds.output_cosine);
    const auto backbone = [](const std::string &name) { return !name.contains("_head."); };
    const auto heads = [](const std::string &name) { return name.contains("_head."); };
    const LeastCosine forward_backbone = least_gradient_cosine(layout, forward.grads, plain.grads, backbone);
    const LeastCosine e4m3_backbone = least_gradient_cosine(layout, all_e4m3.grads, plain.grads, backbone);
    const LeastCosine e5m2_backbone = least_gradient_cosine(layout, all_e5m2.grads, plain.grads, backbone);
    const LeastCosine forward_heads = least_gradient_cosine(layout, forward.grads, plain.grads, heads);
    const LeastCosine e5m2_heads = least_gradient_cosine(layout, all_e5m2.grads, plain.grads, heads);
    CHECK(forward_backbone.cosine >= bounds.backbone_gradient_cosine);
    CHECK(e4m3_backbone.cosine >= bounds.backbone_gradient_cosine);
    CHECK(e5m2_backbone.cosine >= bounds.e5m2_gradient_cosine);
    // The heads compute in bf16 in every mode and their loss gradients are the same in all runs: their gradients
    // differ from the plain ones only through the trunk's output, and not at all between "forward" and "all".
    CHECK(forward_heads.cosine >= bounds.backbone_gradient_cosine);
    for (const ParamTensor &tensor : layout.tensors) {
        if (!heads(tensor.name)) continue;
        const auto slice = [&](const std::vector<float> &grads) {
            return std::vector<float>(grads.begin() + tensor.offset, grads.begin() + tensor.offset + tensor.element_count);
        };
        CHECK_ARRAY_EQ(slice(all_e5m2.grads), slice(forward.grads));
    }
    test::note(std::format(
        "{} ({} rows): logits cosine {:.5f} (largest difference {:.3f} of the peak), values {:.5f} ({:.3f}); least "
        "gradient cosine against bf16 over the backbone's tensors: forward {:.4f} ({}), all with e4m3 gradients {:.4f} "
        "({}), with e5m2 gradients {:.4f} ({}); over the heads' tensors: forward {:.4f} ({}), all {:.4f}",
        golden_path, rows, logits.cosine, logits.relative_to_peak, values.cosine, values.relative_to_peak,
        forward_backbone.cosine, forward_backbone.name, e4m3_backbone.cosine, e4m3_backbone.name, e5m2_backbone.cosine,
        e5m2_backbone.name, forward_heads.cosine, forward_heads.name, e5m2_heads.cosine));

    if (getenv("SPC_TEST_VERBOSE") != nullptr) {
        for (int layer = 0; layer < layer_count; ++layer) {
            test::note(std::format("input of trunk layer {} as e4m3: {}", layer,
                                   rounding_statistics(plain.trunk_in[layer], SPC_FP8_E4M3)));
            test::note(std::format("weights of trunk layer {} as e4m3: {}", layer,
                                   rounding_statistics(plain.trunk_weight[layer], SPC_FP8_E4M3)));
        }
        for (int format : {SPC_FP8_E4M3, SPC_FP8_E5M2}) {
            test::note(std::format("gradient of the first trunk layer's output as {}: {}", fp8_format_name(format),
                                   rounding_statistics(plain.grad_first_layer_output, format)));
            test::note(std::format("gradient of the pooled values as {}: {}", fp8_format_name(format),
                                   rounding_statistics(plain.grad_pooled, format)));
        }
    }

    // ---- a row's result in a pass of fewer rows: the scale of a tensor follows the rows of the pass, which moves
    // where small values lose bits and nothing else. Few values are that small, but a rounding is a step function:
    // a last-bit change of an activation that sits at the middle of two e4m3 values moves it by a whole e4m3 step
    // in the next layer, so the outputs agree closely and not bit for bit (measured at the production sizes: 68 %
    // of the logits bit-identical, the largest difference 0.6 % of the peak; the small networks: all identical).
    const int fewer_rows = rows / 2 + 3;
    const Passes fewer = run_passes(fixture, Fp8Options{.emulation = Fp8Emulation::all}, fewer_rows);
    std::vector<float> logits_of_those_rows(all_e5m2.logits.begin(),
                                            all_e5m2.logits.begin() + (size_t) fewer_rows * shape.sizes.action_count);
    const Closeness row_dependence = closeness(fewer.logits, logits_of_those_rows);
    size_t same_bits = 0;
    for (size_t index = 0; index < fewer.logits.size(); ++index) same_bits += fewer.logits[index] == logits_of_those_rows[index];
    CHECK(row_dependence.relative_to_peak <= 0.02);
    test::note(std::format("{}: logits of the first {} rows alone against the same rows in the pass of {}: {:.1f} % "
                           "bit-identical, largest difference {:.2e} of the peak",
                           golden_path, fewer_rows, rows, 100.0 * (double) same_bits / (double) fewer.logits.size(),
                           row_dependence.relative_to_peak));
    gpu::device_close(fixture.device);
}

// Measured on an RTX 5090 (2026-11-23), cosines against the pass without the emulation; "gradient" is the least over
// the backbone's parameter tensors with forward | all and e4m3 gradients | all and e5m2 gradients:
//   small shared network (96 rows)        logits 0.9963, values 0.9981, gradient 0.845 | 0.832 | 0.843 (the norm weight
//                                         of the 64-wide traffic control encoder), heads 0.970
//   production sizes, shared (512 rows)   logits 0.9958, values 0.9857, gradient 0.921 | 0.920 | 0.916, heads 0.982
//   small network, two backbones          logits 0.9973, values 0.9947, gradient 0.864 | 0.865 | 0.857, heads 0.975
// A rounding to e4m3 moves a tensor by 2.6 % of its norm and one to e5m2 by 5.3 % (SPC_TEST_VERBOSE=1 prints it per
// tensor with the share of values below the formats' range, which is 0.01 % for the activations and 0.15 % for the
// gradients as e4m3 on these files); the gradients of small tensors are the noisiest.
TEST_CASE(fp8_emulation_of_the_shared_second_design_small_network) {
    check_emulation(golden::SMALL_DESIGN2_BF16_HEADS_SHARED_PATH,
                    Bounds{.output_cosine = 0.98, .backbone_gradient_cosine = 0.75, .e5m2_gradient_cosine = 0.75});
}

TEST_CASE(fp8_emulation_of_the_shared_second_design_at_the_production_sizes) {
    check_emulation(golden::FULL_DESIGN2_BF16_HEADS_SHARED_PATH,
                    Bounds{.output_cosine = 0.97, .backbone_gradient_cosine = 0.85, .e5m2_gradient_cosine = 0.85});
}

TEST_CASE(fp8_emulation_of_the_second_design_with_two_networks) {
    check_emulation(golden::SMALL_DESIGN2_BF16_HEADS_PATH,
                    Bounds{.output_cosine = 0.98, .backbone_gradient_cosine = 0.75, .e5m2_gradient_cosine = 0.75});
}

// Native FP8 (Fp8Options::native, gpu_api.h "Native FP8"): the products that run on the FP8 tensor cores compute the
// emulation's numbers. With "forward" that is the encoders' second-layer product of the forward pass, whose kernel
// gives the emulation's bits (tests/gpu/test_fp8.cpp): both passes, every stored activation and every gradient are
// the emulation's, bit for bit. With "all" the trunk is native too: its forward and input-gradient products give the
// emulated bits (tests/gpu/test_fp8_native.cpp), so the outputs, the trunk's output and the codes of every layer's
// input are the emulation's bit for bit (layer 0's bf16 input stays unrounded; the later inputs exist only as codes,
// written by the products at a predicted scale and corrected: every workspace here is new, so the predictions start
// wrong, and tests/gpu/test_fp8_native.cpp checks the right ones); the weight gradients add their float32
// sums in another order, so nearly all gradients are bit-identical and the rest one bf16 step apart. Shared or not;
// the production-size file (gitignored) is used when it is there.
TEST_CASE(native_fp8_gives_the_emulations_passes_bit_for_bit) {
    std::vector<const char *> paths = {golden::SMALL_DESIGN2_BF16_HEADS_SHARED_PATH, golden::SMALL_DESIGN2_BF16_HEADS_PATH};
    if (std::FILE *file = std::fopen(golden::FULL_DESIGN2_BF16_HEADS_SHARED_PATH, "rb")) {
        std::fclose(file);
        paths.push_back(golden::FULL_DESIGN2_BF16_HEADS_SHARED_PATH);
    }
    for (const char *path : paths) {
        Fixture fixture;
        open_fixture(fixture, path);
        const int rows = fixture.row_count;
        for (Fp8Emulation mode : {Fp8Emulation::forward, Fp8Emulation::all}) {
            const Passes emulated = run_passes(fixture, Fp8Options{.emulation = mode}, rows);
            const Passes native = run_passes(fixture, Fp8Options{.emulation = mode, .native = true}, rows);
            for (const SpcSlotEncoderWeights &encoder : fixture.policy.weights[(int) Network::actor].encoders) {
                CHECK_EQ(encoder.fp8_normed, 2);
            }
            // native: the encoders store codes, except those whose weight gradient is a plain cuBLAS product of bf16
            // values (one slot, always valid); the emulation stores bf16 values
            for (size_t encoder_idx = 0; encoder_idx < fixture.policy.shape.encoders.size(); ++encoder_idx) {
                const EncoderShape &encoder = fixture.policy.shape.encoders[encoder_idx];
                const bool dense = encoder.obs.slot_count == 1 && encoder.obs.count_column < 0;
                CHECK_EQ(native.normed_codes[encoder_idx], dense ? 0 : 1);
                CHECK_EQ(emulated.normed_codes[encoder_idx], 0);
            }
            CHECK(native.logits == emulated.logits);
            CHECK(native.values == emulated.values);
            CHECK(native.inference_logits == emulated.inference_logits);
            CHECK(native.inference_values == emulated.inference_values);
            CHECK(native.normed == emulated.normed);
            CHECK(native.encoder_w2 == emulated.encoder_w2);
            CHECK(native.trunk_in.back() == emulated.trunk_in.back());  // the trunk's output, which the heads read
            if (mode == Fp8Emulation::forward) {
                CHECK(native.trunk_in_code_values.empty());
                CHECK(native.trunk_in == emulated.trunk_in);
                CHECK(native.grads == emulated.grads);
                test::note(std::format("{}, forward: {} rows, native equal to emulated", path, rows));
                continue;
            }
            REQUIRE(native.trunk_in_code_values.size() + 1 == emulated.trunk_in.size());
            for (size_t layer = 0; layer + 1 < emulated.trunk_in.size(); ++layer) {
                CHECK(native.trunk_in_code_values[layer] == emulated.trunk_in[layer]);
            }
            CHECK(native.trunk_in[0] != emulated.trunk_in[0]);  // layer 0's bf16 input stays unrounded
            size_t equal = 0;
            for (size_t index = 0; index < native.grads.size(); ++index) equal += native.grads[index] == emulated.grads[index];
            const Closeness grads = closeness(native.grads, emulated.grads);
            test::note(std::format("{}, all: {} rows, native trunk: gradients bit-identical {:.3f} %, cosine {:.9f}, largest "
                                   "difference {:.2e} of the peak",
                                   path, rows, 100.0 * (double) equal / (double) native.grads.size(), grads.cosine,
                                   grads.relative_to_peak));
            CHECK((double) equal >= 0.97 * (double) native.grads.size());
            CHECK(grads.cosine >= 0.99999);
            CHECK(grads.relative_to_peak <= 0.01);
        }
        gpu::device_close(fixture.device);
    }
}

// Per-block scaling (Fp8Options::block_scaling, gpu_api.h "Per-block scaling"): other numbers than the emulation's,
// so the check is closeness to bf16, against the per-tensor recipe's: outputs and the least gradient cosine over the
// backbone's tensors, on the small files and at the production sizes (when that file is there). Also: the pass is
// reproducible, the rollout's pass is the training pass, the encoders store codes with block scales (ego and context
// bf16 values), and every layer's input codes decode to values within a block step of the bf16 input.
TEST_CASE(per_block_fp8_scaling_stays_close_to_bf16) {
    std::vector<const char *> paths = {golden::SMALL_DESIGN2_BF16_HEADS_SHARED_PATH, golden::SMALL_DESIGN2_BF16_HEADS_PATH};
    if (std::FILE *file = std::fopen(golden::FULL_DESIGN2_BF16_HEADS_SHARED_PATH, "rb")) {
        std::fclose(file);
        paths.push_back(golden::FULL_DESIGN2_BF16_HEADS_SHARED_PATH);
    }
    const auto backbone = [](const std::string &name) { return !name.contains("_head."); };
    for (const char *path : paths) {
        Fixture fixture;
        open_fixture(fixture, path);
        const int rows = fixture.row_count;
        const Fp8Options tensor_options{.emulation = Fp8Emulation::all, .native = true};
        const Fp8Options block_options{.emulation = Fp8Emulation::all, .native = true, .block_scaling = true};
        const Passes plain = run_passes(fixture, Fp8Options{}, rows);
        const Passes tensor = run_passes(fixture, tensor_options, rows);
        const Passes block = run_passes(fixture, block_options, rows);
        const Passes block_again = run_passes(fixture, block_options, rows);
        for (const SpcSlotEncoderWeights &encoder : fixture.policy.weights[(int) Network::actor].encoders) {
            CHECK_EQ(encoder.fp8_normed, 3);
        }
        for (size_t encoder_idx = 0; encoder_idx < fixture.policy.shape.encoders.size(); ++encoder_idx) {
            const EncoderShape &encoder = fixture.policy.shape.encoders[encoder_idx];
            const bool dense = encoder.obs.slot_count == 1 && encoder.obs.count_column < 0;
            CHECK_EQ(block.normed_codes[encoder_idx], dense ? 0 : 2);
        }
        CHECK(block_again.logits == block.logits);
        CHECK(block_again.grads == block.grads);
        CHECK(block.inference_logits == block.logits);
        CHECK(block.inference_values == block.values);
        // every layer's input: its codes stand for values within the rounding of the bf16 input at its block's scale
        // (half a step: 1/16 of the value for the normal values, 2^(shift - 10) for the subnormal ones), and they
        // differ from the per-tensor codes where a block's scale is finer than the tensor's (small values, which a
        // tensor scale leaves with fewer bits or flushes; rare: e4m3 has 15 binades of normal values, and rounding a
        // normal value keeps 4 significant bits at any scale, so the two recipes agree on everything else)
        size_t differing_from_tensor = 0, inputs = 0;
        for (size_t layer = 0; layer < block.trunk_in_code_values.size(); ++layer) {
            const std::vector<uint16_t> &input = block.trunk_in[layer];
            const size_t width = layer == 0 ? fixture.policy.shape.concat_width : fixture.policy.shape.sizes.hidden_width;
            size_t too_far = 0;
            for (size_t start = 0; start < input.size(); start += 32) {
                float amax = 0.0f;
                for (size_t index = start; index < start + 32; ++index) amax = std::max(amax, std::fabs(bf16_bits_to_f32(input[index])));
                const int shift = amax > 0.0f ? reference::fp8_shift_of_amax(amax, SPC_FP8_E4M3) : 0;
                for (size_t index = start; index < start + 32; ++index) {
                    const float value = bf16_bits_to_f32(input[index]);
                    const float coded = bf16_bits_to_f32(block.trunk_in_code_values[layer][index]);
                    too_far += std::fabs(coded - value) > std::max(std::fabs(value) / 16.0f, std::ldexp(1.0f, shift - 10));
                }
            }
            CHECK_EQ(too_far, size_t{0});
            CHECK(width % 32 == 0);
            if (layer < tensor.trunk_in_code_values.size()) {
                for (size_t index = 0; index < input.size(); ++index) {
                    differing_from_tensor += block.trunk_in_code_values[layer][index] != tensor.trunk_in_code_values[layer][index];
                }
            }
            inputs += input.size();
        }
        const Closeness tensor_logits = closeness(tensor.logits, plain.logits), block_logits = closeness(block.logits, plain.logits);
        const Closeness tensor_values = closeness(tensor.values, plain.values), block_values = closeness(block.values, plain.values);
        const LeastCosine tensor_gradients = least_gradient_cosine(fixture.policy.layout, tensor.grads, plain.grads, backbone);
        const LeastCosine block_gradients = least_gradient_cosine(fixture.policy.layout, block.grads, plain.grads, backbone);
        test::note(std::format("{} ({} rows), against bf16: logits cosine per tensor {:.5f}, per block {:.5f}; values {:.5f}, "
                               "{:.5f}; least backbone gradient cosine {:.4f} ({}), {:.4f} ({}); trunk input codes that "
                               "differ between the recipes: {} of {}",
                               path, rows, tensor_logits.cosine, block_logits.cosine, tensor_values.cosine,
                               block_values.cosine, tensor_gradients.cosine, tensor_gradients.name, block_gradients.cosine,
                               block_gradients.name, differing_from_tensor, inputs));
        CHECK(block_logits.cosine >= 0.97);
        CHECK(block_values.cosine >= 0.97);
        CHECK(block_gradients.cosine >= 0.75);
        gpu::device_close(fixture.device);
    }
}

// The NVFP4 trunk (Fp8Options::nvfp4_trunk, gpu_api.h "NVFP4"): other numbers than the emulation's, so the check is
// closeness to bf16, next to the per-tensor FP8 recipe's: the outputs and the least gradient cosine over the
// backbone's tensors. Also: the pass is reproducible (the stochastic rounding of the gradients is a hash of position
// and pass count), and the rollout's pass computes what the training pass computes (see below). On the files whose
// widths the NVFP4 products take (multiples of 128): the production sizes when that file is there.
TEST_CASE(the_nvfp4_trunk_stays_close_to_bf16) {
    std::vector<const char *> paths = {golden::SMALL_DESIGN2_BF16_HEADS_SHARED_PATH};
    if (std::FILE *file = std::fopen(golden::FULL_DESIGN2_BF16_HEADS_SHARED_PATH, "rb")) {
        std::fclose(file);
        paths.push_back(golden::FULL_DESIGN2_BF16_HEADS_SHARED_PATH);
    }
    const auto backbone = [](const std::string &name) { return !name.contains("_head."); };
    const auto trunk = [](const std::string &name) { return name.contains("backbone.") && !name.contains("encoder"); };
    int files_checked = 0;
    for (const char *path : paths) {
        Fixture fixture;
        open_fixture(fixture, path);
        const PolicyShape &shape = fixture.policy.shape;
        if (shape.sizes.hidden_width % 128 != 0 || shape.concat_width % 128 != 0) {
            test::note(std::format("{}: hidden {} and concatenated width {} are not both multiples of 128: skipped", path,
                                   shape.sizes.hidden_width, shape.concat_width));
            gpu::device_close(fixture.device);
            continue;
        }
        ++files_checked;
        const int rows = fixture.row_count;
        const Fp8Options tensor_options{.emulation = Fp8Emulation::all, .native = true};
        const Fp8Options nvfp4_options{.emulation = Fp8Emulation::all, .native = true, .nvfp4_trunk = true};
        const Passes plain = run_passes(fixture, Fp8Options{}, rows);
        const Passes tensor = run_passes(fixture, tensor_options, rows);
        const Passes nvfp4 = run_passes(fixture, nvfp4_options, rows);
        const Passes nvfp4_again = run_passes(fixture, nvfp4_options, rows);
        CHECK(nvfp4_again.logits == nvfp4.logits);
        CHECK(nvfp4_again.values == nvfp4.values);
        CHECK(nvfp4_again.grads == nvfp4.grads);
        // another stream of stochastic roundings (what another rank has): the forward pass rounds to nearest and is
        // the same, the gradients are other numbers, as close to bf16 as the first stream's (checked below)
        const Passes nvfp4_other_stream = run_passes(fixture, nvfp4_options, rows, 0x51ED270Bu);
        CHECK(nvfp4_other_stream.logits == nvfp4.logits);
        CHECK(nvfp4_other_stream.values == nvfp4.values);
        CHECK(nvfp4_other_stream.grads != nvfp4.grads);
        // The rollout's pass computes what the training pass computes, up to the blocks whose scale leaves ue4m3's
        // normal range: the training pass's kernels write an operand at the tensor shift of the pass before (0 to 2
        // binades above the one of its largest magnitude), the rollout's pass quantizes at that one, and the two give
        // the same values wherever a block's scale is a normal number at both.
        const Closeness inference_logits = closeness(nvfp4.inference_logits, nvfp4.logits);
        const Closeness inference_values = closeness(nvfp4.inference_values, nvfp4.values);
        test::note(std::format("{}: rollout pass against training pass: logits cosine {:.7f} (largest difference {:.2e} of the "
                               "largest logit), values {:.7f}", path, inference_logits.cosine, inference_logits.relative_to_peak,
                               inference_values.cosine));
        CHECK(inference_logits.cosine >= 0.9999);
        CHECK(inference_values.cosine >= 0.9999);
        CHECK(nvfp4.logits != tensor.logits);  // other numbers than the per-tensor FP8 recipe's
        size_t not_finite = 0;
        for (float value : nvfp4.grads) not_finite += !std::isfinite(value);
        CHECK_EQ(not_finite, size_t{0});
        const Closeness tensor_logits = closeness(tensor.logits, plain.logits), nvfp4_logits = closeness(nvfp4.logits, plain.logits);
        const Closeness tensor_values = closeness(tensor.values, plain.values), nvfp4_values = closeness(nvfp4.values, plain.values);
        const LeastCosine tensor_gradients = least_gradient_cosine(fixture.policy.layout, tensor.grads, plain.grads, backbone);
        const LeastCosine nvfp4_gradients = least_gradient_cosine(fixture.policy.layout, nvfp4.grads, plain.grads, backbone);
        const LeastCosine tensor_trunk = least_gradient_cosine(fixture.policy.layout, tensor.grads, plain.grads, trunk);
        const LeastCosine nvfp4_trunk = least_gradient_cosine(fixture.policy.layout, nvfp4.grads, plain.grads, trunk);
        const Closeness all_gradients = closeness(nvfp4.grads, plain.grads), tensor_all_gradients = closeness(tensor.grads, plain.grads);
        test::note(std::format("{} ({} rows), against bf16: logits cosine FP8 {:.5f}, NVFP4 {:.5f}; values {:.5f}, {:.5f}; "
                               "whole gradient cosine {:.4f}, {:.4f}; least backbone gradient cosine {:.4f} ({}), {:.4f} ({}); "
                               "least trunk gradient cosine {:.4f} ({}), {:.4f} ({})",
                               path, rows, tensor_logits.cosine, nvfp4_logits.cosine, tensor_values.cosine, nvfp4_values.cosine,
                               tensor_all_gradients.cosine, all_gradients.cosine, tensor_gradients.cosine, tensor_gradients.name,
                               nvfp4_gradients.cosine, nvfp4_gradients.name, tensor_trunk.cosine, tensor_trunk.name,
                               nvfp4_trunk.cosine, nvfp4_trunk.name));
        // measured at the production sizes (2026-11-25): 0.961, 0.878 and 0.918, where the per-tensor FP8 recipe has
        // 0.996, 0.986 and 0.981: the noise of one mantissa bit, far from what a wiring error would give
        CHECK(nvfp4_logits.cosine >= 0.93);
        CHECK(nvfp4_values.cosine >= 0.80);
        CHECK(all_gradients.cosine >= 0.85);
        CHECK(closeness(nvfp4_other_stream.grads, plain.grads).cosine >= 0.85);
        gpu::device_close(fixture.device);
    }
    if (files_checked == 0) test::note("no golden file with widths the NVFP4 trunk takes: nothing checked");
}

TEST_CASE(the_emulation_refuses_designs_it_is_not_implemented_for_only_when_switched_on) {
    // the reference's design (GELU trunk, float32 heads): disabled is fine, anything else is refused by the config
    // (tests/config) before a policy is built; policy_set_fp8 itself aborts, which a test cannot catch, so this
    // checks the one thing it can: disabled on such a policy is accepted and leaves the encoders' flags clear
    Fixture fixture;
    open_fixture(fixture, golden::SMALL_PATH);
    policy_set_fp8(fixture.device, fixture.policy, Fp8Options{});
    for (const NetworkWeights &weights : fixture.policy.weights) {
        for (const SpcSlotEncoderWeights &encoder : weights.encoders) CHECK_EQ(encoder.fp8_normed, 0);
    }
    CHECK_EQ(std::string(fp8_emulation_name(Fp8Emulation::disabled)), "disabled");
    CHECK_EQ(std::string(fp8_emulation_name(Fp8Emulation::forward)), "forward");
    CHECK_EQ(std::string(fp8_emulation_name(Fp8Emulation::all)), "all");
    CHECK_EQ(std::string(fp8_format_name(SPC_FP8_E4M3)), "e4m3");
    CHECK_EQ(std::string(fp8_format_name(SPC_FP8_E5M2)), "e5m2");
    gpu::device_close(fixture.device);
}

}  // namespace
