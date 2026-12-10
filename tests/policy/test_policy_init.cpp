// Initial parameters: orthogonality and gains as in the reference's layer_init, biases and LayerNorm values.
#include "base/float_formats.hpp"
#include "policy/policy_init.hpp"
#include "tests/harness/test_harness.hpp"

#include <cmath>

namespace {

using namespace spc;

// Largest deviation of M M^T (rows <= columns) or M^T M (rows > columns) from gain^2 * identity.
double orthogonality_error(const std::vector<float> &matrix, int rows, int columns, double gain) {
    bool wide = rows <= columns;
    int count = wide ? rows : columns, length = wide ? columns : rows;
    double worst = 0.0;
    for (int first = 0; first < count; ++first) {
        for (int second = first; second < count; ++second) {
            double dot = 0.0;
            for (int index = 0; index < length; ++index) {
                double a = wide ? matrix[(size_t) first * columns + index] : matrix[(size_t) index * columns + first];
                double b = wide ? matrix[(size_t) second * columns + index] : matrix[(size_t) index * columns + second];
                dot += a * b;
            }
            worst = std::max(worst, std::abs(dot - (first == second ? gain * gain : 0.0)));
        }
    }
    return worst;
}

}  // namespace

TEST_CASE(orthogonal_matrices_are_orthonormal_times_gain) {
    for (auto [rows, columns] : {std::pair{128, 11}, std::pair{12, 256}, std::pair{64, 64}, std::pair{1, 256}, std::pair{256, 300}}) {
        std::vector<float> matrix = orthogonal_matrix(rows, columns, 1.4142135623730951, 7, 3);
        CHECK(orthogonality_error(matrix, rows, columns, 1.4142135623730951) < 1e-5);
    }
    // the seed and the draw stream select the matrix
    CHECK(orthogonal_matrix(8, 8, 1.0, 7, 3) == orthogonal_matrix(8, 8, 1.0, 7, 3));
    CHECK(orthogonal_matrix(8, 8, 1.0, 7, 3) != orthogonal_matrix(8, 8, 1.0, 8, 3));
    CHECK(orthogonal_matrix(8, 8, 1.0, 7, 3) != orthogonal_matrix(8, 8, 1.0, 7, 4));
}

TEST_CASE(orthogonal_entries_look_gaussian) {
    // an orthogonal matrix from a Gaussian has entries with mean 0 and variance 1 / max(rows, columns)
    const int rows = 256, columns = 300;
    std::vector<float> matrix = orthogonal_matrix(rows, columns, 1.0, 1234, 0);
    double sum = 0.0, sum_squares = 0.0;
    for (float value : matrix) {
        sum += value;
        sum_squares += (double) value * value;
    }
    double count = (double) matrix.size();
    CHECK_NEAR(sum / count, 0.0, 5.0 / std::sqrt(count * columns));
    CHECK_NEAR(sum_squares / count, 1.0 / columns, 0.02 / columns);
}

TEST_CASE(policy_init_follows_the_reference_layer_init) {
    PolicySizes sizes;
    sizes.ego_width = sizes.partner_width = sizes.lane_width = sizes.boundary_width = 64;
    sizes.traffic_control_width = sizes.context_width = 64;
    sizes.hidden_width = 64;
    sizes.actor_head_width = sizes.critic_head_width = 64;
    PolicyShape shape = policy_shape(PolicyObservationLayout{}, sizes);
    ParamLayout layout = param_layout(shape);
    std::vector<float> params = policy_init_params(layout, 42);
    REQUIRE((int64_t) params.size() == layout.total_count);
    int weight_count = 0;
    for (const ParamTensor &tensor : layout.tensors) {
        const float *values = &params[tensor.offset];
        std::vector<float> copy(values, values + tensor.element_count);
        if (tensor.shape.size() == 2) {
            double gain = tensor.name == "actor_head.2.weight" ? 0.01 : tensor.name == "critic_head.2.weight" ? 1.0 : std::sqrt(2.0);
            double error = orthogonality_error(copy, (int) tensor.shape[0], (int) tensor.shape[1], gain);
            if (error >= 1e-5) test::note(std::format("{}: orthogonality error {:.2e}", tensor.name, error));
            CHECK(error < 1e-5);
            ++weight_count;
        } else if (tensor.name.ends_with(".1.weight")) {
            CHECK(std::all_of(copy.begin(), copy.end(), [](float value) { return value == 1.0f; }));
        } else {
            CHECK(std::all_of(copy.begin(), copy.end(), [](float value) { return value == 0.0f; }));
        }
    }
    CHECK_EQ(weight_count, 2 * (6 * 2 + 3) + 4);
    // the actor and the critic get different weights, and another seed gives another policy
    const NetworkParamOffsets &actor = layout.networks[0], &critic = layout.networks[1];
    CHECK(!std::equal(params.begin() + actor.trunk_weight[1], params.begin() + actor.trunk_weight[1] + 4096,
                      params.begin() + critic.trunk_weight[1]));
    CHECK(policy_init_params(layout, 42) == params);
    CHECK(policy_init_params(layout, 43) != params);
}

TEST_CASE(a_seed_gives_every_network_design_the_same_matrices) {
    // An RMSNorm has no bias tensor, which shifts the later tensors' positions in the layout. The matrices are drawn
    // from the stream of their position in the reference design's layout, so an ablation of the designs starts from
    // the same weights.
    PolicySizes sizes;
    sizes.ego_width = sizes.partner_width = sizes.lane_width = sizes.boundary_width = 64;
    sizes.traffic_control_width = sizes.context_width = 64;
    sizes.hidden_width = sizes.actor_head_width = sizes.critic_head_width = 64;
    const ParamLayout reference = param_layout(policy_shape(PolicyObservationLayout{}, sizes));
    const std::vector<float> reference_params = policy_init_params(reference, 42);
    for (PolicyDesign design : {PolicyDesign{TrunkActivation::relu, EncoderNorm::layer_norm},
                                PolicyDesign{TrunkActivation::gelu, EncoderNorm::rms_norm},
                                PolicyDesign{TrunkActivation::relu, EncoderNorm::rms_norm}}) {
        const ParamLayout layout = param_layout(policy_shape(PolicyObservationLayout{}, sizes, design));
        const std::vector<float> params = policy_init_params(layout, 42);
        size_t compared = 0;
        for (const ParamTensor &tensor : layout.tensors) {
            const ParamTensor *same = nullptr;
            for (const ParamTensor &candidate : reference.tensors) {
                if (candidate.name == tensor.name) same = &candidate;
            }
            REQUIRE(same != nullptr);  // every tensor of a design exists in the reference design
            REQUIRE(same->element_count == tensor.element_count);
            std::vector<float> ours(params.begin() + tensor.offset, params.begin() + tensor.offset + tensor.element_count);
            std::vector<float> theirs(reference_params.begin() + same->offset,
                                      reference_params.begin() + same->offset + same->element_count);
            CHECK(ours == theirs);
            ++compared;
        }
        CHECK_EQ(compared, layout.tensors.size());
        const bool rms = design.encoder_norm == EncoderNorm::rms_norm;
        CHECK_EQ(layout.tensors.size(), reference.tensors.size() - (rms ? 12 : 0));
    }
}

// A shared network (PolicyDesign::shared_network): the layout holds the backbone once and no "critic_backbone.*"
// tensor, the critic's backbone offsets are the actor's, the two gradient clipping groups are the backbone with the
// actor head and the critic head alone, a seed gives every tensor the values it has in the design with two
// backbones, and the FLOP count has the backbone once.
TEST_CASE(a_shared_network_has_one_backbone) {
    PolicySizes sizes;
    sizes.ego_width = sizes.partner_width = sizes.lane_width = sizes.boundary_width = 64;
    sizes.traffic_control_width = sizes.context_width = 64;
    sizes.hidden_width = 128;
    sizes.actor_head_width = 64;
    sizes.critic_head_width = 32;
    for (EncoderNorm norm : {EncoderNorm::layer_norm, EncoderNorm::rms_norm}) {
        const PolicyDesign two_design{TrunkActivation::relu, norm, false, false};
        const PolicyDesign shared_design{TrunkActivation::relu, norm, false, true};
        const PolicyShape two_shape = policy_shape(PolicyObservationLayout{}, sizes, two_design);
        const PolicyShape shared_shape = policy_shape(PolicyObservationLayout{}, sizes, shared_design);
        const ParamLayout two = param_layout(two_shape);
        const ParamLayout layout = param_layout(shared_shape);
        CHECK(layout.design.shared_network);

        // the tensors of the design with two backbones without the critic's backbone, in the same order
        std::vector<std::string> expected_names, names;
        int64_t backbone_count = 0, critic_head_count = 0;
        for (const ParamTensor &tensor : two.tensors) {
            if (tensor.name.starts_with("critic_backbone.")) {
                backbone_count += tensor.element_count;
            } else {
                expected_names.push_back(tensor.name);
            }
            if (tensor.name.starts_with("critic_head.")) critic_head_count += tensor.element_count;
        }
        for (const ParamTensor &tensor : layout.tensors) names.push_back(tensor.name);
        CHECK(names == expected_names);
        CHECK_EQ(layout.total_count, two.total_count - backbone_count);
        int64_t next_offset = 0;
        for (const ParamTensor &tensor : layout.tensors) {
            CHECK_EQ(tensor.offset, next_offset);  // contiguous, no gap where the critic's backbone would be
            next_offset += tensor.element_count;
        }

        // the critic's backbone is the actor's; its own range is its head, right behind the actor's range
        const NetworkParamOffsets &actor = layout.networks[(int) Network::actor];
        const NetworkParamOffsets &critic = layout.networks[(int) Network::critic];
        CHECK(critic.trunk_weight == actor.trunk_weight);
        CHECK(critic.trunk_bias == actor.trunk_bias);
        REQUIRE(critic.encoders.size() == actor.encoders.size());
        for (size_t encoder = 0; encoder < actor.encoders.size(); ++encoder) {
            CHECK_EQ(critic.encoders[encoder].w1, actor.encoders[encoder].w1);
            CHECK_EQ(critic.encoders[encoder].b1, actor.encoders[encoder].b1);
            CHECK_EQ(critic.encoders[encoder].gamma, actor.encoders[encoder].gamma);
            CHECK_EQ(critic.encoders[encoder].beta, actor.encoders[encoder].beta);
            CHECK_EQ(critic.encoders[encoder].w2, actor.encoders[encoder].w2);
            CHECK_EQ(critic.encoders[encoder].b2, actor.encoders[encoder].b2);
        }
        CHECK_EQ(actor.begin, 0);
        CHECK_EQ(actor.end, layout.total_count - critic_head_count);
        CHECK_EQ(critic.begin, actor.end);
        CHECK_EQ(critic.end, layout.total_count);
        CHECK_EQ(critic.head_w1, critic.begin);
        CHECK(critic.head_w1 != actor.head_w1);

        // the same seed, the same values in every tensor
        const std::vector<float> two_params = policy_init_params(two, 42);
        const std::vector<float> params = policy_init_params(layout, 42);
        for (const ParamTensor &tensor : layout.tensors) {
            const ParamTensor *same = nullptr;
            for (const ParamTensor &candidate : two.tensors) {
                if (candidate.name == tensor.name) same = &candidate;
            }
            REQUIRE(same != nullptr);
            REQUIRE(same->element_count == tensor.element_count);
            std::vector<float> ours(params.begin() + tensor.offset, params.begin() + tensor.offset + tensor.element_count);
            std::vector<float> theirs(two_params.begin() + same->offset,
                                      two_params.begin() + same->offset + same->element_count);
            CHECK(ours == theirs);
        }

        // FLOPs: two networks are 2 backbones + heads, a shared one is 1 backbone + heads (a head layer counts 2
        // FLOPs per weight forward and three times that with its two gradients)
        const double heads_forward =
            2.0 * (sizes.hidden_width * sizes.actor_head_width + sizes.actor_head_width * sizes.action_count +
                   sizes.hidden_width * sizes.critic_head_width + sizes.critic_head_width * 1);
        const PolicyFlops two_flops = policy_matmul_flops_per_transition(two_shape);
        const PolicyFlops flops = policy_matmul_flops_per_transition(shared_shape);
        CHECK_EQ(flops.forward, (two_flops.forward + heads_forward) / 2.0);
        CHECK_EQ(flops.forward_and_backward, (two_flops.forward_and_backward + 3.0 * heads_forward) / 2.0);
    }
    // the sizes of the full runs: true irreducible model FLOPs (1-winner max-pool backward on encoder W2)
    const PolicyShape full = policy_shape(PolicyObservationLayout{}, PolicySizes{},
                                          PolicyDesign{TrunkActivation::relu, EncoderNorm::rms_norm, false, true});
    CHECK_EQ(param_layout(full).total_count, 4070925);
    CHECK_EQ(policy_matmul_flops_per_transition(full).forward, 19355648.0);
    CHECK_EQ(policy_matmul_flops_per_transition(full).forward_and_backward, 35965440.0);

    // The FP8 share that MFU counts against the FP8 peak: native forward = the encoders' second-layer products of the
    // forward pass (2 S D^2 per encoder); native all = those, the encoders' second-layer 1-winner input gradients
    // (2 D^2 each), the second-layer weight gradients that the FP8 tensor-core kernel computes (2 D^2 each: widths
    // 128/256 with at most 24 slots and a count column, here partner and traffic control), and all three products of
    // every trunk layer. The other second-layer weight gradients count against the bf16 peak: ego's and context's are
    // a bf16 cuBLAS product (one slot that is always valid), lane's and boundary's a sparse sum on the CUDA cores (35
    // and 30 slots). The heads stay bf16; per-block scaling keeps W2 weight gradients non-FP8; emulation alone has no
    // FP8 products.
    auto w2_gradient_on_fp8_tensor_cores = [](const EncoderShape &encoder) {
        const bool one_slot_always_valid = encoder.obs.slot_count == 1 && encoder.obs.count_column < 0;
        return (encoder.width == 128 || encoder.width == 256) && encoder.obs.slot_count <= 24 && !one_slot_always_valid;
    };
    double encoder_second_layers = 0.0, encoder_second_1winner = 0.0, encoder_w2_fp8 = 0.0, trunk = 0.0;
    for (const EncoderShape &encoder : full.encoders) {
        encoder_second_layers += 2.0 * encoder.obs.slot_count * encoder.width * encoder.width;
        encoder_second_1winner += 2.0 * encoder.width * encoder.width;
        if (w2_gradient_on_fp8_tensor_cores(encoder)) encoder_w2_fp8 += 2.0 * encoder.width * encoder.width;
    }
    for (int layer = 0; layer < full.sizes.backbone_layer_count; ++layer) {
        trunk += 2.0 * (layer == 0 ? full.concat_width : full.sizes.hidden_width) * full.sizes.hidden_width;
    }
    CHECK_EQ(encoder_second_layers, 11337728.0);
    CHECK_EQ(encoder_second_1winner, 491520.0);
    CHECK_EQ(encoder_w2_fp8, 163840.0);  // partner 2 * 256^2 and traffic control 2 * 128^2
    CHECK_EQ(trunk, 6553600.0);
    const PolicyFlops emulated = policy_matmul_flops_per_transition(full, Fp8Options{.emulation = Fp8Emulation::all});
    CHECK_EQ(emulated.forward_fp8, 0.0);
    CHECK_EQ(emulated.forward_and_backward_fp8, 0.0);
    const PolicyFlops native_forward =
        policy_matmul_flops_per_transition(full, Fp8Options{.emulation = Fp8Emulation::forward, .native = true});
    CHECK_EQ(native_forward.forward_fp8, encoder_second_layers);
    CHECK_EQ(native_forward.forward_and_backward_fp8, encoder_second_layers);
    const PolicyFlops native_all =
        policy_matmul_flops_per_transition(full, Fp8Options{.emulation = Fp8Emulation::all, .native = true});
    CHECK_EQ(native_all.forward_fp8, encoder_second_layers + trunk);
    CHECK_EQ(native_all.forward_and_backward_fp8,
             encoder_second_layers + encoder_second_1winner + encoder_w2_fp8 + 3.0 * trunk);
    CHECK_EQ(native_all.forward_and_backward, 35965440.0);  // the total does not change
    CHECK_EQ(native_all.forward_fp4, 0.0);
    CHECK_EQ(native_all.forward_and_backward_fp4, 0.0);
    const PolicyFlops native_mx = policy_matmul_flops_per_transition(
        full, Fp8Options{.emulation = Fp8Emulation::all, .native = true, .block_scaling = true});
    CHECK_EQ(native_mx.forward_fp8, encoder_second_layers + trunk);
    CHECK_EQ(native_mx.forward_and_backward_fp8, encoder_second_layers + encoder_second_1winner + 3.0 * trunk);
    // An NVFP4 trunk: its forward products and input gradients are FP4 products, counted against the FP4 peak; its
    // weight gradients and the encoders' products stay FP8.
    const PolicyFlops nvfp4 = policy_matmul_flops_per_transition(
        full, Fp8Options{.emulation = Fp8Emulation::all, .native = true, .nvfp4_trunk = true});
    CHECK_EQ(nvfp4.forward_fp4, trunk);
    CHECK_EQ(nvfp4.forward_and_backward_fp4, 2.0 * trunk);
    CHECK_EQ(nvfp4.forward_fp8, encoder_second_layers);
    CHECK_EQ(nvfp4.forward_and_backward_fp8, encoder_second_layers + encoder_second_1winner + encoder_w2_fp8 + trunk);
    CHECK_EQ(nvfp4.forward_and_backward, 35965440.0);

    // Observed valid-slot statistics discount padded invalid slots and empty rows.
    const int64_t stride = full.observation.row_float_count;
    std::vector<uint16_t> obs(3 * (size_t) stride, 0);
    // row 0: lane=-2 (clamped 0), boundary=15, partner=10, tc=99 (clamped 4)
    // row 1: lane=10, boundary=15, partner=0, tc=0
    // row 2 (unused via row_index): all max
    auto set_counts = [&](int64_t row, float lane, float boundary, float partner, float tc) {
        obs[(size_t) (row * stride + full.encoders[1].obs.count_column)] = f32_to_f16_bits(lane);
        obs[(size_t) (row * stride + full.encoders[2].obs.count_column)] = f32_to_f16_bits(boundary);
        obs[(size_t) (row * stride + full.encoders[3].obs.count_column)] = f32_to_f16_bits(partner);
        obs[(size_t) (row * stride + full.encoders[4].obs.count_column)] = f32_to_f16_bits(tc);
    };
    set_counts(0, -2.0f, 15.0f, 10.0f, 99.0f);
    set_counts(1, 10.0f, 15.0f, 0.0f, 0.0f);
    set_counts(2, 35.0f, 30.0f, 20.0f, 4.0f);
    const int32_t subset[2] = {0, 1};
    PolicySlotStats stats_a, stats_b;
    policy_accumulate_slot_stats(full, obs.data(), subset, 1, stats_a);
    policy_accumulate_slot_stats(full, obs.data(), subset + 1, 1, stats_b);
    policy_add_slot_stats(stats_a, stats_b);
    CHECK_EQ(stats_a.row_count, 2);
    CHECK_EQ(stats_a.valid_slot_sum[0], 2.0);
    CHECK_EQ(stats_a.nonempty_row_sum[0], 2.0);
    CHECK_EQ(stats_a.valid_slot_sum[1], 10.0);
    CHECK_EQ(stats_a.nonempty_row_sum[1], 1.0);
    CHECK_EQ(stats_a.valid_slot_sum[2], 30.0);
    CHECK_EQ(stats_a.nonempty_row_sum[2], 2.0);
    CHECK_EQ(stats_a.valid_slot_sum[3], 10.0);
    CHECK_EQ(stats_a.nonempty_row_sum[3], 1.0);
    CHECK_EQ(stats_a.valid_slot_sum[4], 4.0);
    CHECK_EQ(stats_a.nonempty_row_sum[4], 1.0);
    CHECK_EQ(stats_a.valid_slot_sum[5], 2.0);
    CHECK_EQ(stats_a.nonempty_row_sum[5], 2.0);

    const PolicyFlops observed =
        policy_matmul_flops_per_transition(full, Fp8Options{.emulation = Fp8Emulation::all, .native = true}, &stats_a);
    const double mean_slots[6] = {1.0, 5.0, 15.0, 5.0, 2.0, 1.0};
    const double nonempty[6] = {1.0, 0.5, 1.0, 0.5, 0.5, 1.0};
    double obs_enc1 = 0.0, obs_enc2_fwd = 0.0, obs_enc2_bwd = 0.0, obs_enc2_w2_fp8 = 0.0;
    for (size_t e = 0; e < full.encoders.size(); ++e) {
        obs_enc1 += 2.0 * mean_slots[e] * full.encoders[e].obs.feature_count * full.encoders[e].width;
        obs_enc2_fwd += 2.0 * mean_slots[e] * full.encoders[e].width * full.encoders[e].width;
        const double bwd_1w = 2.0 * nonempty[e] * full.encoders[e].width * full.encoders[e].width;
        obs_enc2_bwd += bwd_1w;
        if (w2_gradient_on_fp8_tensor_cores(full.encoders[e])) obs_enc2_w2_fp8 += bwd_1w;
    }
    // partner's and traffic control's rows are half empty here, ego's and context's never: the number tells them apart
    CHECK_EQ(obs_enc2_w2_fp8, 0.5 * 2.0 * 256 * 256 + 0.5 * 2.0 * 128 * 128);
    const double heads_fwd = 2.0 * (full.sizes.hidden_width * full.sizes.actor_head_width +
                                    full.sizes.actor_head_width * full.sizes.action_count +
                                    full.sizes.hidden_width * full.sizes.critic_head_width +
                                    full.sizes.critic_head_width * 1);
    CHECK_EQ(observed.forward, obs_enc1 + obs_enc2_fwd + trunk + heads_fwd);
    CHECK_EQ(observed.forward_fp8, obs_enc2_fwd + trunk);
    CHECK_EQ(observed.forward_and_backward,
             2.0 * obs_enc1 + obs_enc2_fwd + 2.0 * obs_enc2_bwd + 3.0 * trunk + 3.0 * heads_fwd);
    CHECK_EQ(observed.forward_and_backward_fp8, obs_enc2_fwd + obs_enc2_bwd + obs_enc2_w2_fp8 + 3.0 * trunk);
}

// The counting rule of PolicyFlops (policy.hpp), written out again here: 2 FLOPs per weight and row; an encoder layer
// runs once per slot; actor and critic each own a backbone; in the backward pass every layer pays for its weight
// gradient, and every layer behind an encoder's first one also for an input gradient; an encoder's second layer pays
// for those two gradients once per row instead of once per slot, since the max over the slots passes each output
// channel's gradient to one slot.
// Until commit 249b514 the rule was the reference's (test_policy_flops_count_every_slot_and_skip_observation_gradients
// in its tests/unit_tests/test_model_flop_utilization.py), which counts those two gradients once per slot as well:
// an MFU of the reference, or of a run before that commit, compares with this count's after the conversion of
// AGENTS.md, section 1.1.
TEST_CASE(flop_count_follows_the_rule_of_required_products) {
    struct ExpectedFlops {
        double forward, forward_and_backward;
        double reference_forward_and_backward;  // by the reference's rule
    };
    auto matmul_flops = [](double in_features, double out_features) { return 2.0 * in_features * out_features; };
    auto expected_flops = [&](const PolicyObservationLayout &observation, const PolicySizes &sizes) {
        const double traffic_control_features = observation.traffic_control_feature_count - 2 +
                                                observation.traffic_control_type_count +
                                                observation.traffic_control_state_count;
        struct Encoder {
            double slots, features, width;
        };
        const Encoder encoders[] = {
            {1.0, (double) observation.ego_feature_count, (double) sizes.ego_width},
            {(double) observation.lane_slot_count, (double) observation.lane_feature_count, (double) sizes.lane_width},
            {(double) observation.boundary_slot_count, (double) observation.boundary_feature_count, (double) sizes.boundary_width},
            {(double) observation.partner_slot_count, (double) observation.partner_feature_count, (double) sizes.partner_width},
            {(double) observation.traffic_control_slot_count, traffic_control_features, (double) sizes.traffic_control_width},
            {1.0, (double) observation.context_feature_count, (double) sizes.context_width},
        };
        double first_encoder_layers = 0.0, second_encoder_layers = 0.0, second_encoder_1winner = 0.0,
               concat_width = 0.0;
        for (const Encoder &encoder : encoders) {
            first_encoder_layers += encoder.slots * matmul_flops(encoder.features, encoder.width);
            second_encoder_layers += encoder.slots * matmul_flops(encoder.width, encoder.width);
            second_encoder_1winner += matmul_flops(encoder.width, encoder.width);
            concat_width += encoder.width;
        }
        double backbone_layers = 0.0;
        for (int layer = 0; layer < sizes.backbone_layer_count; ++layer) {
            backbone_layers += matmul_flops(layer == 0 ? concat_width : sizes.hidden_width, sizes.hidden_width);
        }
        const double heads = matmul_flops(sizes.hidden_width, sizes.actor_head_width) +
                             matmul_flops(sizes.actor_head_width, sizes.action_count) +
                             matmul_flops(sizes.hidden_width, sizes.critic_head_width) +
                             matmul_flops(sizes.critic_head_width, 1);
        const double forward = 2.0 * (first_encoder_layers + second_encoder_layers + backbone_layers) + heads;
        const double backward =
            2.0 * (first_encoder_layers + 2.0 * (second_encoder_1winner + backbone_layers)) + 2.0 * heads;
        const double reference_backward =
            2.0 * (first_encoder_layers + 2.0 * (second_encoder_layers + backbone_layers)) + 2.0 * heads;
        return ExpectedFlops{.forward = forward,
                             .forward_and_backward = forward + backward,
                             .reference_forward_and_backward = forward + reference_backward};
    };

    // the production policy
    PolicyFlops production = policy_matmul_flops_per_transition(policy_shape(PolicyObservationLayout{}, PolicySizes{}));
    ExpectedFlops expected = expected_flops(PolicyObservationLayout{}, PolicySizes{});
    CHECK_EQ(production.forward, expected.forward);
    CHECK_EQ(production.forward_and_backward, expected.forward_and_backward);
    CHECK_EQ(production.forward, 37656064.0);
    CHECK_EQ(production.forward_and_backward, 68765184.0);
    CHECK_EQ(expected.reference_forward_and_backward, 112150016.0);  // what the reference's trainer counts

    // another shape: fewer slots, mixed widths, one backbone layer
    PolicyObservationLayout observation;
    observation.partner_slot_count = 2;
    observation.lane_slot_count = 3;
    observation.boundary_slot_count = 5;
    observation.traffic_control_slot_count = 1;
    observation.row_float_count = observation.ego_feature_count + observation.context_feature_count +
                                  observation.partner_slot_count * observation.partner_feature_count +
                                  observation.lane_slot_count * observation.lane_feature_count +
                                  observation.boundary_slot_count * observation.boundary_feature_count +
                                  observation.traffic_control_slot_count * observation.traffic_control_feature_count +
                                  observation.valid_count_feature_count;
    PolicySizes sizes;
    sizes.ego_width = 64;
    sizes.partner_width = 128;
    sizes.lane_width = 256;
    sizes.boundary_width = 64;
    sizes.traffic_control_width = 64;
    sizes.context_width = 128;
    sizes.hidden_width = 96;
    sizes.backbone_layer_count = 1;
    sizes.actor_head_width = 40;
    sizes.critic_head_width = 24;
    PolicyFlops small = policy_matmul_flops_per_transition(policy_shape(observation, sizes));
    ExpectedFlops small_expected = expected_flops(observation, sizes);
    CHECK_EQ(small.forward, small_expected.forward);
    CHECK_EQ(small.forward_and_backward, small_expected.forward_and_backward);
}
