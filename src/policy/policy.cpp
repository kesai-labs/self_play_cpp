#include "policy/policy.hpp"

#include "base/float_formats.hpp"
#include "gpu/linear.hpp"
#include "gpu/slot_encoder_layout.hpp"

#include <algorithm>

namespace spc {

namespace {

int network_index(Network network) { return (int) network; }

const char *network_prefix(Network network) { return network == Network::actor ? "actor" : "critic"; }

int head_width(const PolicyShape &shape, Network network) {
    return network == Network::actor ? shape.sizes.actor_head_width : shape.sizes.critic_head_width;
}

int head_output_width(const PolicyShape &shape, Network network) {
    return network == Network::actor ? shape.sizes.action_count : 1;
}

int trunk_input_width(const PolicyShape &shape, int layer) {
    return layer == 0 ? shape.concat_width : shape.sizes.hidden_width;
}

bool relu_trunk(const PolicyShape &shape) { return shape.design.trunk_activation == TrunkActivation::relu; }
bool rms_norm(const PolicyShape &shape) { return shape.design.encoder_norm == EncoderNorm::rms_norm; }
bool fp32_heads(const PolicyShape &shape) { return shape.design.fp32_heads; }
bool shared_network(const PolicyShape &shape) { return shape.design.shared_network; }
bool has_critic_inputs(const PolicyShape &shape) { return shape.observation.critic_feature_count > 0; }
bool fp8_on(const Policy &policy) { return policy.fp8.emulation != Fp8Emulation::disabled; }

// FP8 emulation: values[0..n) become the format's values at the tensor's own power-of-two scale (gpu_api.h).
void fp8_round(gpu::Device &device, uint16_t *values, int64_t n, int format, uint32_t *amax_scratch) {
    SPC_CUDA(spc_fp8_round_bf16(device.stream, values, n, format, amax_scratch));
}

// Whether the network has encoders and a trunk of its own: the actor always, the critic unless the network is shared.
bool has_own_backbone(const PolicyShape &shape, Network network) {
    return network == Network::actor || !shared_network(shape);
}

// An encoder whose one slot is always valid: its second layer's weight gradient is a plain product of the pooled
// gradient and the stored activations (cuBLAS, encoders_backward), which reads them as bf16 values.
bool dense_second_layer_gradient(const EncoderShape &encoder) {
    return encoder.obs.slot_count == 1 && encoder.obs.count_column < 0;
}

// Whether the encoder stores its second layer's inputs as e4m3 codes (SpcSlotEncoderWeights::normed_codes): with
// native FP8, unless the plain product above reads them.
bool encoder_stores_codes(const EncoderShape &encoder, const Fp8Options &fp8) {
    return fp8.native && fp8.emulation != Fp8Emulation::disabled && !dense_second_layer_gradient(encoder);
}

int widest_head_width(const PolicyShape &shape) {
    return std::max(shape.sizes.actor_head_width, shape.sizes.critic_head_width);
}
int widest_head_output_width(const PolicyShape &shape) { return std::max(shape.sizes.action_count, 1); }

// Widest bf16 activation row: of the trunk, and with bf16 heads also of the heads.
int widest_feature_row(const PolicyShape &shape) {
    int widest = std::max(shape.concat_width, shape.sizes.hidden_width);
    if (!fp32_heads(shape)) widest = std::max({widest, widest_head_width(shape), widest_head_output_width(shape)});
    return widest;
}

// Whether the shared network's two bf16 heads compute side by side: their first layers are one product of the
// trunk's output (actor_head_width + critic_head_width outputs: the critic's weight rows lie behind the actor's in one
// buffer, and each row of the hidden values holds the actor's and then the critic's), their first layers' weight and
// bias gradients one product, and the gradient of the trunk's output one kernel
// (spc_bf16_linear_backward_input_masked_sum_strided, policy_backward_shared). Each of the three reads the trunk's
// output or writes its gradient once instead of twice. When the widths suit that kernel's tiles and both heads'
// hidden gradients fit side by side into one gradient buffer. The heads then also keep transposed bf16 copies of
// their first layers' weights (NetworkWeights::head_w1_transposed).
// Numbers (user, 2026-11-24: "this is just numerics change"): every product is still a float32 sum rounded once to
// bf16, but cuBLASLt picks its algorithm by shape, so the product over both heads' outputs can add a sum's terms in
// another order than a head's own product did (tests/gpu/test_dense.cpp counts the values that differ).
// Value-head-only inputs (policy.hpp file comment) keep the heads apart: the critic's first layer adds their product
// in front of its ReLU, which the fused product of both heads cannot.
bool shared_heads_side_by_side(const PolicyShape &shape) {
    const int actor = shape.sizes.actor_head_width, critic = shape.sizes.critic_head_width;
    return shared_network(shape) && !fp32_heads(shape) && shape.sizes.hidden_width % 64 == 0 && actor % 32 == 0 &&
           critic % 32 == 0 && actor + critic <= widest_feature_row(shape) && !has_critic_inputs(shape);
}

// The value head's own inputs of a batch of rows (policy.hpp, "Value-head-only inputs") as bf16 [rows][pad]
void critic_inputs_prepare(gpu::Device &device, const PolicyShape &shape, uint16_t *critic_inputs,
                           const uint16_t *observation_rows, const float *rows_f32, const int32_t *row_index,
                           int row_count) {
    if (!has_critic_inputs(shape)) return;
    SPC_CUDA(spc_gather_columns_bf16(device.stream, observation_rows, rows_f32, row_index,
                                     shape.observation.row_float_count, shape.critic_input_column,
                                     shape.observation.critic_feature_count, shape.critic_input_pad, row_count,
                                     critic_inputs));
}

void encoder_inputs_create(gpu::Device &device, EncoderInputs &inputs, const PolicyShape &shape, size_t rows,
                           const std::string &name_prefix) {
    for (const EncoderShape &encoder : shape.encoders) {
        const std::string name = name_prefix + encoder.name + ".";
        const size_t values_per_row = (size_t) encoder.obs.slot_count * (size_t) encoder.feature_pad;
        inputs.x_by_block.push_back(gpu::device_alloc<uint16_t>(
            device, (size_t) spc_slot_input_block_rows((int64_t) rows) * values_per_row, name + "x_by_block"));
        inputs.counts.push_back(encoder.obs.count_column >= 0 ? gpu::device_alloc<int32_t>(device, rows, name + "counts")
                                                              : nullptr);
    }
}

// Decodes every encoder's block of the rows (row b is observation_rows[row_index ? row_index[b] : b]): f16 rows, or
// f32 rows when rows_f32 is set. When slot_stats_device is non-null, also accumulates observed valid-slot counts on GPU.
void encoder_inputs_prepare(gpu::Device &device, const PolicyShape &shape, EncoderInputs &inputs,
                            const uint16_t *observation_rows, const float *rows_f32, const int32_t *row_index,
                            int row_count, uint64_t *slot_stats_device = nullptr) {
    // every encoder in one pass over the rows (spc_slot_encoder_prepare_inputs_stats)
    const int count = (int) shape.encoders.size();
    SPC_CHECK(count <= SPC_PREPARE_MAX_ENCODERS, "{} encoders, the preparation takes at most {}", count,
              SPC_PREPARE_MAX_ENCODERS);
    std::array<SpcObsBlock, SPC_PREPARE_MAX_ENCODERS> obs{};
    std::array<int32_t, SPC_PREPARE_MAX_ENCODERS> feature_pad{};
    for (int encoder_idx = 0; encoder_idx < count; ++encoder_idx) {
        const EncoderShape &encoder = shape.encoders[encoder_idx];
        obs[encoder_idx] = encoder.obs;
        obs[encoder_idx].rows = observation_rows;
        obs[encoder_idx].rows_f32 = rows_f32;
        obs[encoder_idx].row_index = row_index;
        obs[encoder_idx].row_stride = shape.observation.row_float_count;
        feature_pad[encoder_idx] = encoder.feature_pad;
    }
    SPC_CUDA(spc_slot_encoder_prepare_inputs_stats(device.stream, obs.data(), count, row_count, feature_pad.data(),
                                                   inputs.x_by_block.data(), inputs.counts.data(), slot_stats_device));
}

SpcSlotInput encoder_input(const EncoderShape &encoder, const EncoderInputs &inputs, size_t encoder_idx) {
    return SpcSlotInput{
        .x_by_block = inputs.x_by_block[encoder_idx],
        .counts = inputs.counts[encoder_idx],
        .slot_count = encoder.obs.slot_count,
        .feature_count = encoder.obs.feature_count,
        .feature_pad = encoder.feature_pad,
    };
}

// The float32 head shared by both passes: head_hidden = relu(head_in @ W1^T + b1), out = head_hidden @ W2^T + b2
void head_forward(gpu::Device &device, const Policy &policy, Network network, const float *head_in,
                  float *head_hidden, float *out, int rows) {
    const PolicyShape &shape = policy.shape;
    const NetworkParamOffsets &offsets = policy.layout.networks[network_index(network)];
    const int hidden = shape.sizes.hidden_width;
    const int width = head_width(shape, network);
    const int out_width = head_output_width(shape, network);
    gpu::linear_forward_relu_f32(device, policy.params + offsets.head_w1, policy.params + offsets.head_b1, hidden,
                                 width, head_in, head_hidden, rows);
    gpu::linear_forward_f32(device, policy.params + offsets.head_w2, policy.params + offsets.head_b2, width, out_width,
                            head_hidden, out, rows);
}

// A bf16 head's first layer, relu(head_in @ W1^T + b1): one product with the fused ReLU; for the critic with
// value-head-only inputs (policy.hpp file comment; critic_inputs [rows][critic_input_pad]) the product without it,
// then the inputs' product and the ReLU in one kernel. head_hidden's rows are head width values apart.
void head_first_layer_bf16(gpu::Device &device, const Policy &policy, Network network, const uint16_t *head_in,
                           const uint16_t *critic_inputs, uint16_t *head_hidden, int rows) {
    const PolicyShape &shape = policy.shape;
    const NetworkWeights &weights = policy.weights[network_index(network)];
    const int width = head_width(shape, network);
    if (weights.head_wc == nullptr) {
        gpu::linear_forward_relu_bf16(device, weights.head_w1, weights.head_b1, shape.sizes.hidden_width, width, head_in,
                                      head_hidden, rows);
        return;
    }
    SPC_CHECK(critic_inputs != nullptr, "the critic head needs its value-head-only inputs");
    gpu::linear_forward_bf16(device, weights.head_w1, weights.head_b1, shape.sizes.hidden_width, width, head_in,
                             head_hidden, rows);
    SPC_CUDA(spc_add_inputs_product_relu_bf16(device.stream, head_hidden, width, width, critic_inputs, weights.head_wc,
                                              shape.critic_input_pad, rows));
}

// The bf16 head (PolicyDesign::fp32_heads == false), shared by both passes: the same two layers as two bf16
// products, each rounded once, as torch.addmm computes them under bf16 autocast. head_in is the trunk's bf16 output;
// out may be head_in's buffer (the second product no longer reads it). critic_inputs: head_first_layer_bf16.
void head_forward_bf16(gpu::Device &device, const Policy &policy, Network network, const uint16_t *head_in,
                       uint16_t *head_hidden, uint16_t *out, int rows, const uint16_t *critic_inputs) {
    const PolicyShape &shape = policy.shape;
    const NetworkWeights &weights = policy.weights[network_index(network)];
    const int width = head_width(shape, network);
    head_first_layer_bf16(device, policy, network, head_in, critic_inputs, head_hidden, rows);
    gpu::linear_forward_bf16(device, weights.head_w2, weights.head_b2, width, head_output_width(shape, network),
                             head_hidden, out, rows);
}

}  // namespace

PolicyShape policy_shape(const PolicyObservationLayout &observation, const PolicySizes &sizes,
                         const PolicyDesign &design) {
    PolicyShape shape;
    shape.observation = observation;
    shape.sizes = sizes;
    shape.design = design;
    SPC_CHECK(design.fp32_heads || design.trunk_activation == TrunkActivation::relu,
              "bf16 heads (policy.fp32_heads: false) are implemented for the ReLU trunk only");
    // the output layers' backward passes are spc_head_output_backward_bf16 (gpu_api.h)
    SPC_CHECK(design.fp32_heads || sizes.action_count <= 16, "bf16 heads support at most 16 actions, got {}",
              sizes.action_count);
    SPC_CHECK(!design.shared_network || (!design.fp32_heads && design.trunk_activation == TrunkActivation::relu),
              "a shared network (extensions.shared_network: true) is implemented for the ReLU trunk with bf16 heads "
              "only (policy.backbone_activation: relu, policy.fp32_heads: false)");

    const int ego_column = 0;
    const int context_column = ego_column + observation.ego_feature_count;
    const int partner_column = context_column + observation.context_feature_count;
    const int lane_column = partner_column + observation.partner_slot_count * observation.partner_feature_count;
    const int boundary_column = lane_column + observation.lane_slot_count * observation.lane_feature_count;
    const int traffic_column = boundary_column + observation.boundary_slot_count * observation.boundary_feature_count;
    const int count_column =
        traffic_column + observation.traffic_control_slot_count * observation.traffic_control_feature_count;
    const int critic_column = count_column + observation.valid_count_feature_count;
    SPC_CHECK(observation.critic_feature_count >= 0, "{} value-head-only columns", observation.critic_feature_count);
    SPC_CHECK(critic_column + observation.critic_feature_count == observation.row_float_count,
              "observation blocks end at column {} but a row has {} values",
              critic_column + observation.critic_feature_count, observation.row_float_count);
    SPC_CHECK(observation.valid_count_feature_count == 4, "expected four valid-count columns");
    SPC_CHECK(observation.critic_feature_count == 0 || design.shared_network,
              "value-head-only inputs (env.reward_mode: carl, env.human_pose_reward) are implemented for the shared "
              "network only (extensions.shared_network: true)");
    shape.critic_input_column = critic_column;
    shape.critic_input_pad = (observation.critic_feature_count + 7) / 8 * 8;

    auto add_encoder = [&](const char *name, int width, int column, int slot_count, int raw_feature_count,
                           int one_hot_type_count, int one_hot_state_count, int count_column_or_minus_one) {
        if (slot_count == 0 || raw_feature_count == 0) return;  // the reference builds no encoder for an empty block
        EncoderShape encoder;
        encoder.name = name;
        encoder.width = width;
        int feature_count =
            one_hot_type_count > 0 ? raw_feature_count - 2 + one_hot_type_count + one_hot_state_count : raw_feature_count;
        SPC_CHECK(gpu::slot_encoder_shape_supported(width, feature_count),
                  "{}: no fused kernel for width {} with {} features", name, width, feature_count);
        SPC_CHECK(slot_count <= 255, "{}: {} slots, the arg-max slot is stored in one byte", name, slot_count);
        encoder.feature_pad = gpu::slot_encoder_feature_pad(feature_count);
        encoder.forward_stage_name = std::string("forward ") + name;
        encoder.backward_stage_name = std::string("backward ") + name;
        encoder.backward_w2_stage_name = encoder.backward_stage_name + " w2";
        encoder.backward_reduce_stage_name = encoder.backward_stage_name + " reduce";
        encoder.concat_offset = shape.concat_width;
        encoder.obs = SpcObsBlock{
            .rows = nullptr,
            .rows_f32 = nullptr,
            .row_index = nullptr,
            .row_stride = observation.row_float_count,
            .column_offset = column,
            .slot_count = slot_count,
            .raw_feature_count = raw_feature_count,
            .feature_count = feature_count,
            .one_hot_type_count = one_hot_type_count,
            .one_hot_state_count = one_hot_state_count,
            .count_column = count_column_or_minus_one,
        };
        shape.concat_width += width;
        shape.encoders.push_back(std::move(encoder));
    };
    // concatenation order of DriveBackbone.forward; valid-count columns are lane, boundary, partner, traffic control
    add_encoder("ego_encoder", sizes.ego_width, ego_column, 1, observation.ego_feature_count, 0, 0, -1);
    add_encoder("lane_encoder", sizes.lane_width, lane_column, observation.lane_slot_count,
                observation.lane_feature_count, 0, 0, count_column + 0);
    add_encoder("boundary_encoder", sizes.boundary_width, boundary_column, observation.boundary_slot_count,
                observation.boundary_feature_count, 0, 0, count_column + 1);
    add_encoder("partner_encoder", sizes.partner_width, partner_column, observation.partner_slot_count,
                observation.partner_feature_count, 0, 0, count_column + 2);
    add_encoder("traffic_control_encoder", sizes.traffic_control_width, traffic_column,
                observation.traffic_control_slot_count, observation.traffic_control_feature_count,
                observation.traffic_control_type_count, observation.traffic_control_state_count, count_column + 3);
    add_encoder("context_encoder", sizes.context_width, context_column, 1, observation.context_feature_count, 0, 0, -1);

    SPC_CHECK(sizes.backbone_layer_count >= 1, "the backbone needs at least one layer");
    // every encoder's columns start on a byte of the concatenated features' ReLU mask (widths are multiples of 64)
    for (const EncoderShape &encoder : shape.encoders) {
        SPC_CHECK(encoder.concat_offset % 8 == 0 && encoder.width % 8 == 0, "{}: columns {} to {} do not start and end on a multiple of 8",
                  encoder.name, encoder.concat_offset, encoder.concat_offset + encoder.width);
    }
    // The trunk gradient is handed to the encoders in 16-byte pieces, and its rows must stay 4-byte aligned.
    SPC_CHECK(shape.concat_width % 8 == 0, "concatenated width {} must be a multiple of 8", shape.concat_width);
    return shape;
}

const char *trunk_activation_name(TrunkActivation activation) {
    return activation == TrunkActivation::relu ? "relu" : "gelu";
}

const char *encoder_norm_name(EncoderNorm norm) { return norm == EncoderNorm::rms_norm ? "rms_norm" : "layer_norm"; }

const char *head_precision_name(bool fp32_heads) { return fp32_heads ? "float32" : "bfloat16"; }

const char *shared_network_name(bool shared_network) { return shared_network ? "true" : "false"; }

bool fp8_native_trunk(const Fp8Options &fp8) { return fp8.native && fp8.emulation == Fp8Emulation::all; }

namespace {
// Per-block scaling (Fp8Options::block_scaling): every native product reads its operands by blocks; only with a native
// trunk (policy_set_fp8 refuses it otherwise).
bool fp8_block_scaling(const Fp8Options &fp8) { return fp8.block_scaling && fp8_native_trunk(fp8); }
// NVFP4 trunk (Fp8Options::nvfp4_trunk): the trunk's forward products and input gradients read NVFP4 operands; only
// with a native trunk (policy_set_fp8 refuses it otherwise).
bool fp8_nvfp4_trunk(const Fp8Options &fp8) { return fp8.nvfp4_trunk && fp8_native_trunk(fp8); }
}  // namespace

const char *fp8_emulation_name(Fp8Emulation emulation) {
    return emulation == Fp8Emulation::disabled ? "disabled" : emulation == Fp8Emulation::forward ? "forward" : "all";
}

const char *fp8_format_name(int format) { return format == SPC_FP8_E4M3 ? "e4m3" : "e5m2"; }

ParamLayout param_layout(const PolicyShape &shape) {
    ParamLayout layout;
    layout.design = shape.design;
    auto add = [&](std::string name, std::vector<int64_t> tensor_shape) {
        int64_t element_count = 1;
        for (int64_t extent : tensor_shape) element_count *= extent;
        int64_t offset = layout.total_count;
        layout.tensors.push_back({std::move(name), std::move(tensor_shape), offset, element_count});
        layout.total_count += element_count;
        return offset;
    };
    for (Network network : {Network::actor, Network::critic}) {
        NetworkParamOffsets &offsets = layout.networks[network_index(network)];
        offsets.begin = layout.total_count;
        std::string backbone = std::string(network_prefix(network)) + "_backbone.";
        if (!has_own_backbone(shape, network)) {
            // shared network: the critic's backbone is the actor's, the same tensors; its own range is its head
            const NetworkParamOffsets &actor = layout.networks[network_index(Network::actor)];
            offsets.encoders = actor.encoders;
            offsets.trunk_weight = actor.trunk_weight;
            offsets.trunk_bias = actor.trunk_bias;
        }
        for (const EncoderShape &encoder : shape.encoders) {
            if (!has_own_backbone(shape, network)) break;
            std::string prefix = backbone + encoder.name + ".";
            int64_t width = encoder.width, features = encoder.obs.feature_count;
            EncoderParamOffsets encoder_offsets;
            encoder_offsets.w1 = add(prefix + "0.weight", {width, features});
            encoder_offsets.b1 = add(prefix + "0.bias", {width});
            encoder_offsets.gamma = add(prefix + "1.weight", {width});
            if (!rms_norm(shape)) encoder_offsets.beta = add(prefix + "1.bias", {width});  // nn.RMSNorm has no bias
            encoder_offsets.w2 = add(prefix + "3.weight", {width, width});
            encoder_offsets.b2 = add(prefix + "3.bias", {width});
            offsets.encoders.push_back(encoder_offsets);
        }
        for (int layer = 0; layer < shape.sizes.backbone_layer_count && has_own_backbone(shape, network); ++layer) {
            // nn.Sequential(act, linear, act, linear, ..., act): the linear layers sit at the odd indices
            std::string prefix = backbone + "backbone." + std::to_string(2 * layer + 1) + ".";
            offsets.trunk_weight.push_back(
                add(prefix + "weight", {shape.sizes.hidden_width, trunk_input_width(shape, layer)}));
            offsets.trunk_bias.push_back(add(prefix + "bias", {shape.sizes.hidden_width}));
        }
        std::string head = std::string(network_prefix(network)) + "_head.";
        int64_t width = head_width(shape, network), out_width = head_output_width(shape, network);
        offsets.head_w1 = add(head + "0.weight", {width, shape.sizes.hidden_width});
        offsets.head_b1 = add(head + "0.bias", {width});
        offsets.head_w2 = add(head + "2.weight", {out_width, width});
        offsets.head_b2 = add(head + "2.bias", {out_width});
        if (network == Network::critic && has_critic_inputs(shape)) {
            // ours: the weight of the value head's own inputs in its first layer (policy.hpp file comment)
            offsets.head_wc = add(head + "value_inputs.weight", {width, shape.critic_input_pad});
        }
        offsets.end = layout.total_count;
    }
    return layout;
}

std::vector<HiddenMatrix> policy_hidden_matrices(const ParamLayout &layout) {
    std::vector<int64_t> offsets;
    for (Network network : {Network::actor, Network::critic}) {
        const NetworkParamOffsets &own = layout.networks[network_index(network)];
        // a shared network's critic entry repeats the actor's backbone offsets: those tensors are listed once
        if (network == Network::actor || !layout.design.shared_network) {
            for (const EncoderParamOffsets &encoder : own.encoders) offsets.push_back(encoder.w2);
            for (int64_t weight : own.trunk_weight) offsets.push_back(weight);
        }
        offsets.push_back(own.head_w1);
    }
    std::vector<HiddenMatrix> matrices;
    for (const ParamTensor &tensor : layout.tensors) {
        if (std::find(offsets.begin(), offsets.end(), tensor.offset) == offsets.end()) continue;
        SPC_CHECK(tensor.shape.size() == 2, "{} is not a matrix", tensor.name);
        matrices.push_back({tensor.name, tensor.offset, (int) tensor.shape[0], (int) tensor.shape[1]});
    }
    SPC_CHECK(matrices.size() == offsets.size(), "{} hidden matrices found for {} offsets", matrices.size(),
              offsets.size());
    return matrices;
}

void policy_accumulate_slot_stats(const PolicyShape &shape, const uint16_t *observations, const int32_t *row_index,
                                  int64_t row_count, PolicySlotStats &stats) {
    if (observations == nullptr || row_count <= 0) return;
    const size_t encoder_count = std::min<size_t>(shape.encoders.size(), SPC_PREPARE_MAX_ENCODERS);
    const int64_t stride = shape.observation.row_float_count;
    for (size_t e = 0; e < encoder_count; ++e) {
        const SpcObsBlock &obs = shape.encoders[e].obs;
        if (obs.count_column < 0) {
            stats.valid_slot_sum[e] += (double) row_count * (double) obs.slot_count;
            stats.nonempty_row_sum[e] += (double) row_count;
            continue;
        }
        int64_t valid_sum = 0, nonempty = 0;
        const int max_slots = obs.slot_count;
        const int col = obs.count_column;
        for (int64_t i = 0; i < row_count; ++i) {
            const int64_t r = row_index != nullptr ? (int64_t) row_index[i] : i;
            const int c = std::min(std::max((int) f16_bits_to_f32(observations[r * stride + col]), 0), max_slots);
            valid_sum += c;
            nonempty += c > 0 ? 1 : 0;
        }
        stats.valid_slot_sum[e] += (double) valid_sum;
        stats.nonempty_row_sum[e] += (double) nonempty;
    }
    stats.row_count += row_count;
}

void policy_add_slot_stats(PolicySlotStats &dst, const PolicySlotStats &src) {
    if (src.row_count <= 0) return;
    for (size_t e = 0; e < SPC_PREPARE_MAX_ENCODERS; ++e) {
        dst.valid_slot_sum[e] += src.valid_slot_sum[e];
        dst.nonempty_row_sum[e] += src.nonempty_row_sum[e];
    }
    dst.row_count += src.row_count;
}

PolicyFlops policy_matmul_flops_per_transition(const PolicyShape &shape, const Fp8Options &fp8,
                                               const PolicySlotStats *slot_stats) {
    constexpr double FLOPS_PER_MULTIPLY_ADD = 2.0;
    PolicyFlops flops;
    // native FP8: the encoders' second-layer product in the forward pass (SpcSlotEncoderWeights::fp8_normed 2); with
    // fp8_native_trunk also the trunk's three products, the encoders' second-layer input gradient, and (for non-MX
    // widths 128/256 with slot_count <= 24) the packed FP8 tensor-core W2 weight-gradient kernel.
    const bool native_encoder_forward = fp8.native && fp8.emulation != Fp8Emulation::disabled;
    const bool native_trunk = fp8_native_trunk(fp8) && relu_trunk(shape);
    const bool use_stats = slot_stats != nullptr && slot_stats->row_count > 0;
    // nvfp4: the layer's forward product and input gradient are FP4 products (its weight gradient stays FP8).
    // backward_rows: when >= 0, overrides rows_per_transition for both backward products (input gradient and weight
    // gradient). Used for max-pooled encoder W2, where max-pooling routes each output channel's gradient to at most
    // 1 winning slot per non-empty row, so both dNormed = dY @ W2 and dW2 = dY^T @ normed have only 2 * D * D
    // nonzero FLOPs per non-empty row regardless of slot count.
    auto add_layer = [&](double rows_per_transition, double in_width, double out_width, bool reads_observations,
                         bool fp8_forward, bool fp8_input_gradient = false, bool fp8_weight_gradient = false,
                         bool nvfp4 = false, double backward_rows = -1.0) {
        const double layer_flops = FLOPS_PER_MULTIPLY_ADD * rows_per_transition * in_width * out_width;
        const double bwd_rows = backward_rows >= 0.0 ? backward_rows : rows_per_transition;
        const double bwd_flops = FLOPS_PER_MULTIPLY_ADD * bwd_rows * in_width * out_width;
        // observations need no gradient, so an encoder's first layer only computes its weight gradient
        const double weight_gradient_flops = bwd_flops;
        const double input_gradient_flops = reads_observations ? 0.0 : bwd_flops;
        flops.forward += layer_flops;
        flops.forward_and_backward += layer_flops + weight_gradient_flops + input_gradient_flops;
        if (fp8_forward) {
            (nvfp4 ? flops.forward_fp4 : flops.forward_fp8) += layer_flops;
            (nvfp4 ? flops.forward_and_backward_fp4 : flops.forward_and_backward_fp8) += layer_flops;
        }
        if (fp8_input_gradient) (nvfp4 ? flops.forward_and_backward_fp4 : flops.forward_and_backward_fp8) += input_gradient_flops;
        if (fp8_weight_gradient) flops.forward_and_backward_fp8 += weight_gradient_flops;
    };
    for (Network network : {Network::actor, Network::critic}) {
        // a shared network runs its backbone once for both heads
        for (size_t e = 0; e < shape.encoders.size(); ++e) {
            if (!has_own_backbone(shape, network)) break;
            const EncoderShape &encoder = shape.encoders[e];
            const double active_slots =
                use_stats && e < SPC_PREPARE_MAX_ENCODERS
                    ? slot_stats->valid_slot_sum[e] / (double) slot_stats->row_count
                    : (double) encoder.obs.slot_count;
            const double w2_grad_rows =
                use_stats && e < SPC_PREPARE_MAX_ENCODERS
                    ? slot_stats->nonempty_row_sum[e] / (double) slot_stats->row_count
                    : 1.0;
            // The second layer's weight gradient is an FP8 tensor-core product only where that kernel runs (launch_w2 in
            // gpu/kernels/slot_encoder.cu: stored codes, widths 128 and 256, at most 24 slots). An encoder whose one
            // slot is always valid takes a bf16 cuBLAS product instead (encoders_backward), and wider slot counts a
            // sparse sum on the CUDA cores: those count against the bf16 peak.
            const bool native_w2_grad = native_trunk && !fp8.block_scaling && !dense_second_layer_gradient(encoder) &&
                                        (encoder.width == 128 || encoder.width == 256) &&
                                        encoder.obs.slot_count <= 24;
            add_layer(active_slots, encoder.obs.feature_count, encoder.width, true, false);
            add_layer(active_slots, encoder.width, encoder.width, false, native_encoder_forward, native_trunk,
                      native_w2_grad, false, w2_grad_rows);
        }
        for (int layer = 0; layer < shape.sizes.backbone_layer_count && has_own_backbone(shape, network); ++layer) {
            add_layer(1.0, trunk_input_width(shape, layer), shape.sizes.hidden_width, false, native_trunk, native_trunk,
                      native_trunk, native_trunk && fp8_nvfp4_trunk(fp8));
        }
        add_layer(1.0, shape.sizes.hidden_width, head_width(shape, network), false, false);
        add_layer(1.0, head_width(shape, network), head_output_width(shape, network), false, false);
        if (network == Network::critic && has_critic_inputs(shape)) {
            // the value-head-only inputs' product (read from the observation: no input gradient), padded as computed
            add_layer(1.0, shape.critic_input_pad, head_width(shape, network), true, false);
        }
    }
    return flops;
}

void policy_create(gpu::Device &device, Policy &policy, const PolicyShape &shape) {
    policy.shape = shape;
    policy.layout = param_layout(shape);
    policy.params = gpu::device_alloc<float>(device, policy.layout.total_count, "policy.params");
    policy.grads = gpu::device_alloc<float>(device, policy.layout.total_count, "policy.grads");
    policy.fp8_amax = gpu::device_alloc<uint32_t>(device, 1, "policy.fp8_amax");
    // per-block scaling: room for the widest weight's codes, twice (policy_refresh_weights)
    size_t widest_weight = 0;
    for (const EncoderShape &encoder : shape.encoders) widest_weight = std::max(widest_weight, (size_t) encoder.width * encoder.width);
    for (int layer = 0; layer < shape.sizes.backbone_layer_count; ++layer) {
        widest_weight = std::max(widest_weight, (size_t) shape.sizes.hidden_width * trunk_input_width(shape, layer));
    }
    for (uint8_t *&scratch : policy.mx_scratch) scratch = gpu::device_alloc<uint8_t>(device, widest_weight, "policy.mx_scratch");
    for (Network network : {Network::actor, Network::critic}) {
        NetworkWeights &weights = policy.weights[network_index(network)];
        const NetworkParamOffsets &offsets = policy.layout.networks[network_index(network)];
        std::string prefix = std::string("policy.") + network_prefix(network) + ".";
        const bool own_backbone = has_own_backbone(shape, network);
        for (size_t encoder_idx = 0; encoder_idx < shape.encoders.size() && own_backbone; ++encoder_idx) {
            const EncoderShape &encoder = shape.encoders[encoder_idx];
            const size_t width = encoder.width;
            std::string name = prefix + encoder.name + ".";
            NetworkWeights::EncoderBuffers buffers{
                .w1_padded = gpu::device_alloc<uint16_t>(device, width * encoder.feature_pad, name + "w1_padded"),
                .w2 = gpu::device_alloc<uint16_t>(device, width * width, name + "w2"),
                .w2_chunked = gpu::device_alloc<uint16_t>(device, width * width, name + "w2_chunked"),
                .b1 = gpu::device_alloc<float>(device, width, name + "b1"),
                .b2 = gpu::device_alloc<float>(device, width, name + "b2"),
                .w2_fp8_chunked = gpu::device_alloc<uint8_t>(device, width * width, name + "w2_fp8_chunked"),
                .w2_fp8_shift = gpu::device_alloc<int32_t>(device, 1, name + "w2_fp8_shift"),
                .w2t_fp8_chunked = gpu::device_alloc<uint8_t>(device, width * width, name + "w2t_fp8_chunked"),
                .w2_mx_scales = gpu::device_alloc<uint8_t>(device, width * spc_mx_scale_stride((int) width), name + "w2_mx_scales"),
                .w2t_mx_scales = gpu::device_alloc<uint8_t>(device, width * spc_mx_scale_stride((int) width), name + "w2t_mx_scales"),
            };
            weights.encoder_buffers.push_back(buffers);
            weights.encoders.push_back(SpcSlotEncoderWeights{
                .width = encoder.width,
                .feature_pad = encoder.feature_pad,
                .norm = rms_norm(shape) ? SPC_ENCODER_NORM_RMS : SPC_ENCODER_NORM_LAYER,
                .relu_pooled = relu_trunk(shape) ? 1 : 0,  // the trunk's first ReLU, see policy_forward_train
                .w1_padded = buffers.w1_padded,
                .b1 = buffers.b1,
                .gamma = policy.params + offsets.encoders[encoder_idx].gamma,  // the norm stays float32
                .beta = rms_norm(shape) ? nullptr : policy.params + offsets.encoders[encoder_idx].beta,
                .w2 = buffers.w2,
                .w2_chunked = buffers.w2_chunked,
                .b2 = buffers.b2,
                .fp8_normed = 0,  // policy_set_fp8 turns it on
                .w2_fp8_chunked = buffers.w2_fp8_chunked,
                .w2_fp8_shift = buffers.w2_fp8_shift,
                .w2t_fp8_chunked = buffers.w2t_fp8_chunked,
                .normed_codes = 0,  // likewise
                .w2_mx_scales = buffers.w2_mx_scales,
                .w2t_mx_scales = buffers.w2t_mx_scales,
                .kernel = SPC_ENCODER_KERNELS_FASTEST,
            });
        }
        for (int layer = 0; layer < shape.sizes.backbone_layer_count && own_backbone; ++layer) {
            size_t weight_count = (size_t) shape.sizes.hidden_width * trunk_input_width(shape, layer);
            std::string name = prefix + "trunk" + std::to_string(layer) + ".";
            weights.trunk_weight.push_back(gpu::device_alloc<uint16_t>(device, weight_count, name + "weight"));
            weights.trunk_bias.push_back(gpu::device_alloc<uint16_t>(device, shape.sizes.hidden_width, name + "bias"));
            weights.trunk_weight_codes.push_back(gpu::device_alloc<uint8_t>(device, weight_count, name + "weight_codes"));
            weights.trunk_weight_codes_transposed.push_back(
                gpu::device_alloc<uint8_t>(device, weight_count, name + "weight_codes_transposed"));
            weights.trunk_weight_shift.push_back(gpu::device_alloc<int32_t>(device, 1, name + "weight_shift"));
            const int in_width = trunk_input_width(shape, layer), hidden = shape.sizes.hidden_width;
            weights.trunk_weight_scales.push_back(
                gpu::device_alloc<uint8_t>(device, (size_t) hidden * spc_mx_scale_stride(in_width), name + "weight_scales"));
            weights.trunk_weight_transposed_scales.push_back(gpu::device_alloc<uint8_t>(
                device, (size_t) in_width * spc_mx_scale_stride(hidden), name + "weight_transposed_scales"));
            // NVFP4 trunk (small: 9/16 of a byte per weight for both layouts)
            weights.trunk_weight_nvfp4_codes.push_back(gpu::device_alloc<uint8_t>(device, weight_count / 2, name + "weight_nvfp4_codes"));
            weights.trunk_weight_nvfp4_scales.push_back(gpu::device_alloc<uint8_t>(device, weight_count / 16, name + "weight_nvfp4_scales"));
            weights.trunk_weight_nvfp4_codes_transposed.push_back(
                gpu::device_alloc<uint8_t>(device, weight_count / 2, name + "weight_nvfp4_codes_transposed"));
            weights.trunk_weight_nvfp4_scales_transposed.push_back(
                gpu::device_alloc<uint8_t>(device, weight_count / 16, name + "weight_nvfp4_scales_transposed"));
            weights.trunk_weight_nvfp4_shift.push_back(gpu::device_alloc<int32_t>(device, 1, name + "weight_nvfp4_shift"));
        }
        const size_t width = head_width(shape, network);
        const size_t head_weight_count = width * shape.sizes.hidden_width;
        if (fp32_heads(shape)) {
            const char *piece_names[3] = {"high", "middle", "low"};
            for (size_t piece = 0; piece < 3; ++piece) {
                weights.head_w1_pieces[piece] =
                    gpu::device_alloc<uint16_t>(device, head_weight_count, prefix + "head.w1_" + piece_names[piece]);
            }
        } else {
            const size_t out_width = head_output_width(shape, network);
            if (shared_heads_side_by_side(shape)) {
                // one weight and one bias buffer for both heads' first layers (the actor's rows, then the critic's):
                // the operands of the product that computes both
                if (network == Network::actor) {
                    const size_t both = (size_t) shape.sizes.actor_head_width + shape.sizes.critic_head_width;
                    weights.head_w1 =
                        gpu::device_alloc<uint16_t>(device, both * shape.sizes.hidden_width, "policy.heads.w1");
                    weights.head_b1 = gpu::device_alloc<uint16_t>(device, both, "policy.heads.b1");
                } else {
                    const NetworkWeights &actor = policy.weights[network_index(Network::actor)];
                    weights.head_w1 = actor.head_w1 + (size_t) shape.sizes.actor_head_width * shape.sizes.hidden_width;
                    weights.head_b1 = actor.head_b1 + shape.sizes.actor_head_width;
                }
                weights.head_w1_transposed =
                    gpu::device_alloc<uint16_t>(device, head_weight_count, prefix + "head.w1_transposed");
            } else {
                weights.head_w1 = gpu::device_alloc<uint16_t>(device, head_weight_count, prefix + "head.w1");
                weights.head_b1 = gpu::device_alloc<uint16_t>(device, width, prefix + "head.b1");
            }
            weights.head_w2 = gpu::device_alloc<uint16_t>(device, out_width * width, prefix + "head.w2");
            weights.head_b2 = gpu::device_alloc<uint16_t>(device, out_width, prefix + "head.b2");
            if (offsets.head_wc >= 0) {
                weights.head_wc =
                    gpu::device_alloc<uint16_t>(device, width * (size_t) shape.critic_input_pad, prefix + "head.wc");
            }
        }
    }
    // Precompute the shared-network inference side-stream encoder partition once (largest work first).
    {
        std::vector<size_t> order(shape.encoders.size());
        for (size_t e = 0; e < order.size(); ++e) order[e] = e;
        const auto work = [&](size_t e) { return (int64_t) shape.encoders[e].obs.slot_count * shape.encoders[e].width; };
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return work(a) > work(b); });
        int64_t main_work = 0, side_work = 0;
        policy.inference_side_encoders = 0u;
        for (size_t e : order) {
            if (side_work < main_work) {
                policy.inference_side_encoders |= 1u << e;
                side_work += work(e);
            } else {
                main_work += work(e);
            }
        }
    }
}

void policy_refresh_weights(gpu::Device &device, Policy &policy) {
    const PolicyShape &shape = policy.shape;
    for (Network network : {Network::actor, Network::critic}) {
        NetworkWeights &weights = policy.weights[network_index(network)];
        const NetworkParamOffsets &offsets = policy.layout.networks[network_index(network)];
        const bool own_backbone = has_own_backbone(shape, network);  // a shared backbone is refreshed once, as the actor's
        for (size_t encoder_idx = 0; encoder_idx < shape.encoders.size() && own_backbone; ++encoder_idx) {
            const EncoderShape &encoder = shape.encoders[encoder_idx];
            const EncoderParamOffsets &encoder_offsets = offsets.encoders[encoder_idx];
            const NetworkWeights::EncoderBuffers &buffers = weights.encoder_buffers[encoder_idx];
            SPC_CUDA(spc_refresh_slot_encoder_weights(
                device.stream, policy.params + encoder_offsets.w1, policy.params + encoder_offsets.b1,
                policy.params + encoder_offsets.w2, policy.params + encoder_offsets.b2, encoder.width,
                encoder.obs.feature_count, encoder.feature_pad, buffers.w1_padded, buffers.b1, buffers.w2,
                buffers.w2_chunked, buffers.b2));
            if (fp8_block_scaling(policy.fp8)) {
                // per-block scaling: W2 [out][in] by rows (blocks of inputs: the forward kernel's chunks) and by
                // columns (blocks of outputs: the backward kernel's chunks), from the unrounded bf16 weights; the bf16
                // copies are not read
                uint8_t *row_codes = policy.mx_scratch[0], *column_codes = policy.mx_scratch[1];
                SPC_CUDA(spc_mx_quantize_bf16(device.stream, buffers.w2, encoder.width, encoder.width, encoder.width,
                                              SPC_FP8_E4M3, row_codes, buffers.w2_mx_scales, column_codes,
                                              buffers.w2t_mx_scales));
                SPC_CUDA(spc_fp8_chunk_codes(device.stream, row_codes, encoder.width, buffers.w2_fp8_chunked));
                SPC_CUDA(spc_fp8_chunk_codes(device.stream, column_codes, encoder.width, row_codes));
                SPC_CUDA(spc_fp8_transpose_chunked_codes(device.stream, row_codes, encoder.width, buffers.w2t_fp8_chunked));
            } else if (fp8_on(policy)) {
                // the second layer's weights in both layouts: the same values, so the same scale and the same result
                const int64_t weight_count = (int64_t) encoder.width * encoder.width;
                if (policy.fp8.native) {
                    // the codes the forward kernel multiplies, from the unrounded weights: the scale and rounding
                    // of the rounding below, so code value * 2^shift is the rounded weight
                    SPC_CUDA(spc_fp8_cast_bf16(device.stream, buffers.w2_chunked, weight_count, SPC_FP8_E4M3,
                                               buffers.w2_fp8_chunked, buffers.w2_fp8_shift, policy.fp8_amax));
                }
                if (fp8_native_trunk(policy.fp8)) {
                    // ... and those of the backward kernel, which multiplies the gradients natively too
                    SPC_CUDA(spc_fp8_transpose_chunked_codes(device.stream, buffers.w2_fp8_chunked, encoder.width,
                                                             buffers.w2t_fp8_chunked));
                }
                // policy.fp8_amax then holds the largest magnitude of the unrounded weights (the cast's first pass, or
                // the first rounding's), which is what each rounding's own first pass would find again
                if (policy.fp8.native) {
                    // w2_chunked is unused in native mode (w2_fp8_chunked is read); keep w2 rounded for parity tests
                    SPC_CUDA(spc_fp8_round_bf16_with_amax(device.stream, buffers.w2, weight_count, SPC_FP8_E4M3,
                                                          policy.fp8_amax));
                } else {
                    fp8_round(device, buffers.w2, weight_count, SPC_FP8_E4M3, policy.fp8_amax);
                    SPC_CUDA(spc_fp8_round_bf16_with_amax(device.stream, buffers.w2_chunked, weight_count, SPC_FP8_E4M3,
                                                          policy.fp8_amax));
                }
            }
        }
        for (int layer = 0; layer < shape.sizes.backbone_layer_count && own_backbone; ++layer) {
            int64_t weight_count = (int64_t) shape.sizes.hidden_width * trunk_input_width(shape, layer);
            SPC_CUDA(spc_cast_linear_bf16(device.stream, policy.params + offsets.trunk_weight[layer],
                                          policy.params + offsets.trunk_bias[layer], weight_count,
                                          shape.sizes.hidden_width, weights.trunk_weight[layer],
                                          weights.trunk_bias[layer]));
            if (fp8_block_scaling(policy.fp8)) {
                // per-block scaling: the weight by rows (the forward product sums over its inputs) and by columns,
                // transposed (the input gradient sums over its outputs), from the unrounded bf16 copy
                const int in_width = trunk_input_width(shape, layer), hidden = shape.sizes.hidden_width;
                SPC_CUDA(spc_mx_quantize_bf16(device.stream, weights.trunk_weight[layer], hidden, in_width, in_width,
                                              SPC_FP8_E4M3, weights.trunk_weight_codes[layer],
                                              weights.trunk_weight_scales[layer], policy.mx_scratch[0],
                                              weights.trunk_weight_transposed_scales[layer]));
                SPC_CUDA(spc_fp8_transpose_codes(device.stream, policy.mx_scratch[0], hidden, in_width,
                                                 weights.trunk_weight_codes_transposed[layer]));
            } else if (fp8_on(policy)) {
                if (fp8_native_trunk(policy.fp8)) {
                    // the codes of the products, from the unrounded copy: the rounding's scale (see the encoders')
                    const int in_width = trunk_input_width(shape, layer);
                    if (fp8_nvfp4_trunk(policy.fp8)) {
                        // NVFP4 trunk: the operands of its forward product and input gradient, from the same copy
                        SPC_CUDA(spc_nvfp4_quantize_weight(
                            device.stream, weights.trunk_weight[layer], shape.sizes.hidden_width, in_width, policy.fp8_amax,
                            weights.trunk_weight_nvfp4_codes[layer], weights.trunk_weight_nvfp4_scales[layer],
                            weights.trunk_weight_nvfp4_codes_transposed[layer],
                            weights.trunk_weight_nvfp4_scales_transposed[layer], weights.trunk_weight_nvfp4_shift[layer]));
                    }
                    SPC_CUDA(spc_fp8_cast_bf16(device.stream, weights.trunk_weight[layer], weight_count, SPC_FP8_E4M3,
                                               weights.trunk_weight_codes[layer], weights.trunk_weight_shift[layer],
                                               policy.fp8_amax));
                    SPC_CUDA(spc_fp8_transpose_codes(device.stream, weights.trunk_weight_codes[layer],
                                                     shape.sizes.hidden_width, in_width,
                                                     weights.trunk_weight_codes_transposed[layer]));
                } else {
                    fp8_round(device, weights.trunk_weight[layer], weight_count, SPC_FP8_E4M3, policy.fp8_amax);
                }
            }
        }
        const int width = head_width(shape, network);
        if (fp32_heads(shape)) {
            SPC_CUDA(spc_split_f32_bf16x3(device.stream, policy.params + offsets.head_w1, weights.head_w1_pieces[0],
                                          weights.head_w1_pieces[1], weights.head_w1_pieces[2],
                                          (int64_t) width * shape.sizes.hidden_width));
        } else {
            const int out_width = head_output_width(shape, network);
            SPC_CUDA(spc_cast_linear_bf16(device.stream, policy.params + offsets.head_w1, policy.params + offsets.head_b1,
                                          (int64_t) width * shape.sizes.hidden_width, width, weights.head_w1,
                                          weights.head_b1));
            if (weights.head_w1_transposed != nullptr) {
                SPC_CUDA(spc_cast_bf16_transposed(device.stream, policy.params + offsets.head_w1, width,
                                                  shape.sizes.hidden_width, weights.head_w1_transposed));
            }
            SPC_CUDA(spc_cast_linear_bf16(device.stream, policy.params + offsets.head_w2, policy.params + offsets.head_b2,
                                          (int64_t) out_width * width, out_width, weights.head_w2, weights.head_b2));
            if (offsets.head_wc >= 0) {
                SPC_CUDA(spc_f32_to_bf16(device.stream, policy.params + offsets.head_wc, weights.head_wc,
                                         (int64_t) width * shape.critic_input_pad));
            }
        }
    }
}

void policy_set_fp8(gpu::Device &device, Policy &policy, const Fp8Options &options) {
    const PolicyShape &shape = policy.shape;
    SPC_CHECK(options.emulation == Fp8Emulation::disabled || (relu_trunk(shape) && !fp32_heads(shape)),
              "the FP8 emulation is implemented for the ReLU trunk with bf16 heads only");
    SPC_CHECK(options.gradient_format == SPC_FP8_E4M3 || options.gradient_format == SPC_FP8_E5M2,
              "gradient format {} is not an FP8 format", options.gradient_format);
    SPC_CHECK(!options.native || options.emulation != Fp8Emulation::disabled,
              "native FP8 products compute the emulation's numbers: they need an emulation mode");
    SPC_CHECK(!options.block_scaling || (options.native && options.emulation == Fp8Emulation::all),
              "per-block FP8 scaling is implemented for native products with the emulation mode all only");
    SPC_CHECK(!options.nvfp4_trunk || (options.native && options.emulation == Fp8Emulation::all && !options.block_scaling),
              "the NVFP4 trunk is implemented for native products with the emulation mode all and per-tensor FP8 scales only");
    SPC_CHECK(!options.nvfp4_trunk ||
                  (shared_network(shape) && shape.sizes.hidden_width % 128 == 0 && shape.concat_width % 128 == 0),
              "the NVFP4 trunk is implemented for a shared network whose hidden width ({}) and concatenated encoder width "
              "({}) are multiples of 128", shape.sizes.hidden_width, shape.concat_width);
    if (options.nvfp4_trunk) {
        // the encoders write layer 0's NVFP4 operand (SpcPooledCodes::nvfp4_codes): a block of 16 values with its scale
        // byte must lie in one encoder's columns
        for (const EncoderShape &encoder : shape.encoders) {
            SPC_CHECK(encoder.concat_offset % 16 == 0 && encoder.width % 16 == 0,
                      "the NVFP4 trunk needs encoder widths that are multiples of 16: {} has the columns {} to {}", encoder.name,
                      encoder.concat_offset, encoder.concat_offset + encoder.width);
        }
    }
    policy.fp8 = options;
    const bool block = fp8_block_scaling(options);
    for (NetworkWeights &weights : policy.weights) {
        for (size_t encoder_idx = 0; encoder_idx < weights.encoders.size(); ++encoder_idx) {
            SpcSlotEncoderWeights &encoder = weights.encoders[encoder_idx];
            encoder.fp8_normed = !fp8_on(policy) ? 0 : block ? 3 : options.native ? 2 : 1;
            encoder.normed_codes = !encoder_stores_codes(shape.encoders[encoder_idx], options) ? 0 : block ? 2 : 1;
        }
    }
    policy_refresh_weights(device, policy);
}

void policy_prime_training(gpu::Device &device, const Policy &policy) {
    if (!fp8_native_trunk(policy.fp8) || !relu_trunk(policy.shape)) return;
    // The weight gradient of one tile of zeros in a layer as wide as the kernel's tile (zero gradients). The kernel
    // of the policy's own mode: the gradient format and per-tensor or per-block scales select its instantiation.
    constexpr int32_t width = 128, rows = 64, splits = 1;
    const size_t code_bytes = (size_t) rows * width;
    uint8_t *codes = gpu::device_alloc<uint8_t>(device, 2 * code_bytes, "training prime.codes");
    float *scratch = gpu::device_alloc<float>(
        device, (size_t) spc_fp8_weight_gradient_workspace_floats(width, width, splits), "training prime.scratch");
    uint16_t *gradients = gpu::device_alloc<uint16_t>(device, (size_t) width * width + width, "training prime.gradients");
    if (fp8_block_scaling(policy.fp8)) {
        const size_t scale_bytes = (size_t) width * spc_mx_scale_stride(rows);
        uint8_t *scales = gpu::device_alloc<uint8_t>(device, 2 * scale_bytes, "training prime.scales");
        SPC_CUDA(spc_mx_weight_gradient(device.stream, codes, scales, policy.fp8.gradient_format, codes + code_bytes,
                                        scales + scale_bytes, width, width, rows, splits, scratch, gradients,
                                        gradients + (size_t) width * width));
    } else {
        int32_t *shifts = gpu::device_alloc<int32_t>(device, 2, "training prime.shifts");
        SPC_CUDA(spc_fp8_weight_gradient(device.stream, codes, shifts, policy.fp8.gradient_format, codes + code_bytes,
                                         shifts + 1, width, width, rows, splits, scratch, gradients,
                                         gradients + (size_t) width * width));
    }
    gpu::device_synchronize(device);
}

void policy_upload_params(gpu::Device &device, Policy &policy, const std::vector<float> &host_params) {
    SPC_CHECK((int64_t) host_params.size() == policy.layout.total_count, "got {} parameters, the policy has {}",
              host_params.size(), policy.layout.total_count);
    gpu::device_upload(device, policy.params, host_params);
    policy_refresh_weights(device, policy);
}

// ---- inference

void inference_workspace_create(gpu::Device &device, InferenceWorkspace &workspace, const PolicyShape &shape,
                                int row_capacity) {
    const size_t rows = row_capacity;
    workspace.row_capacity = row_capacity;
    encoder_inputs_create(device, workspace.inputs, shape, rows, "inference.");
    workspace.features_a = gpu::device_alloc<uint16_t>(device, rows * widest_feature_row(shape), "inference.features_a");
    workspace.features_b = gpu::device_alloc<uint16_t>(device, rows * widest_feature_row(shape), "inference.features_b");
    workspace.features_critic =
        gpu::device_alloc<uint16_t>(device, rows * widest_feature_row(shape), "inference.features_critic");
    if (fp32_heads(shape)) {
        workspace.head_in = gpu::device_alloc<float>(device, rows * shape.sizes.hidden_width, "inference.head_in");
        workspace.head_hidden =
            gpu::device_alloc<float>(device, rows * widest_head_width(shape), "inference.head_hidden");
    }
    workspace.logits = gpu::device_alloc<float>(device, rows * shape.sizes.action_count, "inference.logits");
    workspace.values = gpu::device_alloc<float>(device, rows, "inference.values");
    if (has_critic_inputs(shape)) {
        workspace.critic_inputs =
            gpu::device_alloc<uint16_t>(device, rows * shape.critic_input_pad, "inference.critic_inputs");
    }
    workspace.fp8_amax = gpu::device_alloc<uint32_t>(device, 1, "inference.fp8_amax");
    if (relu_trunk(shape)) {
        // native FP8 trunk (small: a rollout batch of codes)
        size_t widest_input = 0;
        for (int layer = 0; layer < shape.sizes.backbone_layer_count; ++layer) {
            widest_input = std::max(widest_input, (size_t) trunk_input_width(shape, layer));
        }
        workspace.trunk_codes = gpu::device_alloc<uint8_t>(device, rows * widest_input, "inference.trunk_codes");
        workspace.trunk_codes_next = gpu::device_alloc<uint8_t>(device, rows * widest_input, "inference.trunk_codes_next");
        workspace.critic_codes = gpu::device_alloc<uint8_t>(device, rows * widest_input, "inference.critic_codes");
        const size_t shift_count = 2 * 2 * (size_t) shape.sizes.backbone_layer_count;
        workspace.trunk_shifts = gpu::device_alloc<int32_t>(device, shift_count, "inference.trunk_shifts");
        SPC_CUDA(cudaMemsetAsync(workspace.trunk_shifts, 0, sizeof(int32_t) * shift_count, device.stream));
        workspace.trunk_amax = gpu::device_alloc<uint32_t>(device, 2, "inference.trunk_amax");
        workspace.encoder_amax = gpu::device_alloc<uint32_t>(device, 2, "inference.encoder_amax");
        workspace.trunk_scales = gpu::device_alloc<uint8_t>(device, rows * (size_t) spc_mx_scale_stride((int) widest_input),
                                                            "inference.trunk_scales");
        // NVFP4 trunk (small as well)
        for (int buffer = 0; buffer < 2; ++buffer) {
            workspace.nvfp4_codes[buffer] = gpu::device_alloc<uint8_t>(device, rows * widest_input / 2, "inference.nvfp4_codes");
            workspace.nvfp4_scales[buffer] = gpu::device_alloc<uint8_t>(device, rows * widest_input / 16, "inference.nvfp4_scales");
        }
        const size_t nvfp4_shift_count = 2 * (size_t) shape.sizes.backbone_layer_count;
        workspace.nvfp4_shifts = gpu::device_alloc<int32_t>(device, nvfp4_shift_count, "inference.nvfp4_shifts");
        SPC_CUDA(cudaMemsetAsync(workspace.nvfp4_shifts, 0, sizeof(int32_t) * nvfp4_shift_count, device.stream));
    }
    workspace.slot_stats_device =
        gpu::device_alloc<uint64_t>(device, 2 * SPC_PREPARE_MAX_ENCODERS + 1, "inference.slot_stats");
    SPC_CUDA(cudaMemsetAsync(workspace.slot_stats_device, 0, sizeof(uint64_t) * (2 * SPC_PREPARE_MAX_ENCODERS + 1),
                             device.stream));
}

void inference_slot_stats_reset(gpu::Device &device, InferenceWorkspace &workspace) {
    if (workspace.slot_stats_device == nullptr) return;
    SPC_CUDA(cudaMemsetAsync(workspace.slot_stats_device, 0, sizeof(uint64_t) * (2 * SPC_PREPARE_MAX_ENCODERS + 1),
                             device.stream));
}

void inference_slot_stats_collect(gpu::Device &device, InferenceWorkspace &workspace, PolicySlotStats &stats) {
    if (workspace.slot_stats_device == nullptr) return;
    constexpr size_t COUNT = 2 * SPC_PREPARE_MAX_ENCODERS + 1;
    std::vector<uint64_t> host = gpu::device_download(device, workspace.slot_stats_device, COUNT);
    const int64_t rows = (int64_t) host[2 * SPC_PREPARE_MAX_ENCODERS];
    if (rows <= 0) return;
    for (size_t e = 0; e < SPC_PREPARE_MAX_ENCODERS; ++e) {
        stats.valid_slot_sum[e] += (double) host[2 * e];
        stats.nonempty_row_sum[e] += (double) host[2 * e + 1];
    }
    stats.row_count += rows;
}

namespace {

// One ReLU trunk layer of the rollout's pass, current [rows][in] -> next [rows][hidden], computed as the training pass
// computes it (backbone_forward_train): with the FP8 emulation the input is rounded in place; with a native FP8 trunk
// the layer's input is codes: layer 0's written by the network's encoders at the predicted scale and resolved here at
// the scale of the largest magnitude they reported (workspace.encoder_amax), the later ones written by the product
// before at their predicted scale (spc_fp8_linear_forward_relu_codes); only the last layer writes bf16 (next), for
// the heads. The codes are the casts' codes either way.
uint8_t *inference_layer_codes(InferenceWorkspace &workspace, Network network, int layer) {
    if (layer == 0) return network == Network::actor ? workspace.trunk_codes : workspace.critic_codes;
    return layer % 2 == 1 ? workspace.trunk_codes_next : workspace.trunk_codes;
}
int32_t *inference_layer_shift(const PolicyShape &shape, InferenceWorkspace &workspace, Network network, int layer) {
    return workspace.trunk_shifts + 2 * ((int64_t) network_index(network) * shape.sizes.backbone_layer_count + layer);
}

void inference_relu_trunk_layer(gpu::Device &device, const Policy &policy, Network network, InferenceWorkspace &workspace,
                                int layer, uint16_t *current, uint16_t *next, int row_count) {
    const PolicyShape &shape = policy.shape;
    const NetworkWeights &weights = policy.weights[network_index(network)];
    const int in_width = trunk_input_width(shape, layer), hidden = shape.sizes.hidden_width;
    const int64_t count = (int64_t) row_count * in_width;
    if (fp8_block_scaling(policy.fp8)) {
        // per-block scaling: the input by rows (the forward product sums over it), then the block-scaled product
        SPC_CUDA(spc_mx_quantize_bf16(device.stream, current, row_count, in_width, in_width, SPC_FP8_E4M3,
                                      workspace.trunk_codes, workspace.trunk_scales, nullptr, nullptr));
        SPC_CUDA(spc_mx_linear_forward_relu(device.stream, workspace.trunk_codes, workspace.trunk_scales,
                                            weights.trunk_weight_codes[layer], weights.trunk_weight_scales[layer],
                                            weights.trunk_bias[layer], in_width, hidden, row_count, next, nullptr));
        return;
    }
    if (fp8_nvfp4_trunk(policy.fp8)) {
        // NVFP4 trunk, as the training pass computes it (backbone_forward_train): layer 0's NVFP4 codes come from the
        // encoder kernels at their shift of the call before, and a resolving pass writes them again only when the
        // largest magnitude the encoders reported says otherwise; every
        // product writes the next layer's input as NVFP4 codes itself (at its shift of the call before, written again
        // only when its largest magnitude says otherwise), the last one the trunk's bf16 output (next) for the heads.
        // No FP8 codes: those are the weight gradients' operands. A shared network only (policy_set_fp8), so one
        // network's layers use the buffers.
        uint8_t *in_codes = workspace.nvfp4_codes[layer & 1], *in_scales = workspace.nvfp4_scales[layer & 1];
        int32_t *in_shift = workspace.nvfp4_shifts + 2 * layer;
        if (layer == 0) {
            SPC_CUDA(spc_nvfp4_resolve_codes_bf16(device.stream, current, row_count, in_width, in_width,
                                                  workspace.encoder_amax + network_index(network), in_codes, in_scales,
                                                  in_shift));
        }
        if (layer + 1 < shape.sizes.backbone_layer_count) {
            uint32_t *amax_out = workspace.trunk_amax + ((layer + 1) & 1);
            SPC_CUDA(cudaMemsetAsync(amax_out, 0, sizeof(uint32_t), device.stream));
            SPC_CUDA(spc_nvfp4_linear_forward_relu_codes(
                device.stream, in_codes, in_shift, in_scales, weights.trunk_weight_nvfp4_codes[layer],
                weights.trunk_weight_nvfp4_shift[layer], weights.trunk_weight_nvfp4_scales[layer], weights.trunk_bias[layer],
                in_width, hidden, row_count, nullptr, nullptr, workspace.nvfp4_codes[(layer + 1) & 1],
                workspace.nvfp4_scales[(layer + 1) & 1], workspace.nvfp4_shifts + 2 * (layer + 1), nullptr, amax_out));
        } else {
            SPC_CUDA(spc_nvfp4_linear_forward_relu(
                device.stream, in_codes, in_shift, in_scales, weights.trunk_weight_nvfp4_codes[layer],
                weights.trunk_weight_nvfp4_shift[layer], weights.trunk_weight_nvfp4_scales[layer], weights.trunk_bias[layer],
                in_width, hidden, row_count, next, nullptr, nullptr));
        }
        return;
    }
    if (fp8_native_trunk(policy.fp8)) {
        uint8_t *in_codes = inference_layer_codes(workspace, network, layer);
        int32_t *in_shift = inference_layer_shift(shape, workspace, network, layer);
        if (layer == 0) {
            SPC_CUDA(spc_fp8_resolve_codes_bf16(device.stream, current, count, SPC_FP8_E4M3,
                                                workspace.encoder_amax + network_index(network), in_codes, in_shift));
        }
        if (layer + 1 == shape.sizes.backbone_layer_count) {
            SPC_CUDA(spc_fp8_linear_forward_relu(device.stream, in_codes, in_shift, weights.trunk_weight_codes[layer],
                                                 weights.trunk_weight_shift[layer], weights.trunk_bias[layer], in_width,
                                                 hidden, row_count, next, nullptr, nullptr));
        } else {
            uint32_t *amax_out = workspace.trunk_amax + ((layer + 1) & 1);
            SPC_CUDA(cudaMemsetAsync(amax_out, 0, sizeof(uint32_t), device.stream));
            SPC_CUDA(spc_fp8_linear_forward_relu_codes(
                device.stream, in_codes, in_shift, weights.trunk_weight_codes[layer], weights.trunk_weight_shift[layer],
                weights.trunk_bias[layer], in_width, hidden, row_count, inference_layer_codes(workspace, network, layer + 1),
                inference_layer_shift(shape, workspace, network, layer + 1), nullptr, amax_out));
        }
        return;
    }
    if (fp8_on(policy)) fp8_round(device, current, count, SPC_FP8_E4M3, workspace.fp8_amax);
    gpu::linear_forward_relu_bf16(device, weights.trunk_weight[layer], weights.trunk_bias[layer], in_width, hidden,
                                  current, next, row_count);
}

// policy_forward_inference from f16 rows (observation_rows) or f32 rows (rows_f32, when set).
void forward_inference(gpu::Device &device, const Policy &policy, InferenceWorkspace &workspace,
                       const uint16_t *observation_rows, const float *rows_f32, const int32_t *row_index,
                       int row_count) {
    const PolicyShape &shape = policy.shape;
    SPC_CHECK(row_count >= 1 && row_count <= workspace.row_capacity, "row_count {} exceeds the workspace capacity {}",
              row_count, workspace.row_capacity);
    const int hidden = shape.sizes.hidden_width;
    // a native FP8 trunk casts layer 0's input with the largest magnitude the network's encoders report
    const bool native_trunk = relu_trunk(shape) && fp8_native_trunk(policy.fp8) && !fp8_block_scaling(policy.fp8);
    // NVFP4 trunk: the encoders write layer 0's NVFP4 codes (and no FP8 codes: no weight gradient reads them here)
    const bool nvfp4_trunk = native_trunk && fp8_nvfp4_trunk(policy.fp8);
    // a network's largest-magnitude word and layer 0's shift prediction, set before its encoders run
    const auto prepare_encoders = [&](Network network, cudaStream_t stream) {
        if (!native_trunk) return;
        uint32_t *amax = workspace.encoder_amax + network_index(network);
        int32_t *shift = inference_layer_shift(shape, workspace, network, 0);
        SPC_CUDA(cudaMemsetAsync(amax, 0, sizeof(uint32_t), stream));
        // layer 0's codes come from the encoders at the scale of the call before (the prediction, shift[1])
        SPC_CUDA(cudaMemcpyAsync(shift + 1, shift, sizeof(int32_t), cudaMemcpyDeviceToDevice, stream));
        if (nvfp4_trunk) {
            SPC_CUDA(cudaMemcpyAsync(workspace.nvfp4_shifts + 1, workspace.nvfp4_shifts, sizeof(int32_t),
                                     cudaMemcpyDeviceToDevice, stream));
        }
    };
    // the encoders of `network` whose bit in `selected` is set (bit e: encoder e), on `stream`
    const auto launch_encoders = [&](Network network, cudaStream_t stream, uint16_t *concat, uint32_t selected) {
        const NetworkWeights &weights = policy.weights[network_index(network)];
        uint32_t *amax = native_trunk ? workspace.encoder_amax + network_index(network) : nullptr;
        int32_t *shift = native_trunk ? inference_layer_shift(shape, workspace, network, 0) : nullptr;
        for (size_t encoder_idx = 0; encoder_idx < shape.encoders.size(); ++encoder_idx) {
            if (((selected >> encoder_idx) & 1u) == 0) continue;
            const EncoderShape &encoder = shape.encoders[encoder_idx];
            SpcSlotInput input = encoder_input(encoder, workspace.inputs, encoder_idx);
            const SpcPooledCodes codes{
                native_trunk && !nvfp4_trunk ? inference_layer_codes(workspace, network, 0) + encoder.concat_offset : nullptr,
                shape.concat_width, shift, nvfp4_trunk ? workspace.nvfp4_codes[0] + encoder.concat_offset / 2 : nullptr,
                nvfp4_trunk ? workspace.nvfp4_scales[0] + encoder.concat_offset / 16 : nullptr, workspace.nvfp4_shifts};
            SPC_CUDA(spc_slot_encoder_forward_with_mask(stream, &weights.encoders[encoder_idx], &input, row_count,
                                                        concat + encoder.concat_offset, shape.concat_width, nullptr,
                                                        nullptr, nullptr, 0, amax, native_trunk ? &codes : nullptr));
        }
    };
    // The encoder kernels of the two networks are independent, so the critic's run on the side stream while the
    // main stream runs the actor's: a rollout batch seldom fills a whole number of waves of 64-row blocks, and the
    // blocks of one kernel then use the SMs the other leaves idle (16,384 rows on 188 SMs: three waves for both
    // networks instead of two each).
    // both networks read the same decoded inputs: prepared on the main stream, in front of the fork
    device_stage(device, "inference inputs");
    encoder_inputs_prepare(device, shape, workspace.inputs, observation_rows, rows_f32, row_index, row_count,
                           workspace.slot_stats_device);
    critic_inputs_prepare(device, shape, workspace.critic_inputs, observation_rows, rows_f32, row_index, row_count);
    device_stage(device, "inference encoders");
    const uint32_t all_encoders = (uint32_t) ((1ull << shape.encoders.size()) - 1);
    if (shared_network(shape)) {
        // One backbone pass (ReLU trunk: the encoder kernels apply the first ReLU, the products the others), then
        // both bf16 heads on its output. A head's two layers go through features_b and features_critic, so that the
        // trunk's output (in features_a or features_b after the swaps) is still there for the second head.
        // The encoders run on two streams, split by their work (slots x width, the larger first onto the stream with
        // less): each kernel's last wave leaves SMs idle that the other stream's kernels take. They write disjoint
        // columns and raise one amax word atomically.
        prepare_encoders(Network::actor, device.stream);
        const uint32_t side_encoders = policy.inference_side_encoders;
        launch_encoders(Network::actor, gpu::device_fork(device), workspace.features_a, side_encoders);
        launch_encoders(Network::actor, device.stream, workspace.features_a, all_encoders & ~side_encoders);
        gpu::device_join(device);
        uint16_t *current = workspace.features_a;  // [rows][concat], then [rows][hidden]
        uint16_t *next = workspace.features_b;
        device_stage(device, "inference trunk");
        for (int layer = 0; layer < shape.sizes.backbone_layer_count; ++layer) {
            inference_relu_trunk_layer(device, policy, Network::actor, workspace, layer, current, next, row_count);
            std::swap(current, next);
        }
        device_stage(device, "inference head");
        if (shared_heads_side_by_side(shape)) {
            // both heads' first layers in one product (the training pass's, policy_forward_train_shared): next holds
            // each row's actor and critic hidden values side by side, and each output layer reads its columns
            const int both = shape.sizes.actor_head_width + shape.sizes.critic_head_width;
            const NetworkWeights &actor = policy.weights[network_index(Network::actor)];
            gpu::linear_forward_relu_bf16_f32_sums(device, actor.head_w1, actor.head_b1, shape.sizes.hidden_width, both,
                                                   current, next, row_count);
            for (Network network : {Network::actor, Network::critic}) {
                const NetworkWeights &weights = policy.weights[network_index(network)];
                const int first_column = network == Network::actor ? 0 : shape.sizes.actor_head_width;
                float *out = network == Network::actor ? workspace.logits : workspace.values;
                gpu::linear_forward_bf16_strided(device, weights.head_w2, weights.head_b2, head_width(shape, network),
                                                 head_output_width(shape, network), next + first_column, both,
                                                 workspace.features_critic, row_count);
                SPC_CUDA(spc_bf16_to_f32(device.stream, workspace.features_critic, row_count,
                                         head_output_width(shape, network), out, nullptr));
            }
            device_stage(device, "other");
            return;
        }
        for (Network network : {Network::actor, Network::critic}) {
            float *out = network == Network::actor ? workspace.logits : workspace.values;
            head_forward_bf16(device, policy, network, current, next, workspace.features_critic, row_count,
                              workspace.critic_inputs);
            SPC_CUDA(spc_bf16_to_f32(device.stream, workspace.features_critic, row_count,
                                     head_output_width(shape, network), out, nullptr));
        }
        device_stage(device, "other");
        return;
    }
    prepare_encoders(Network::critic, device.stream);
    prepare_encoders(Network::actor, device.stream);
    launch_encoders(Network::critic, gpu::device_fork(device), workspace.features_critic, all_encoders);
    launch_encoders(Network::actor, device.stream, workspace.features_a, all_encoders);
    for (Network network : {Network::actor, Network::critic}) {
        const NetworkWeights &weights = policy.weights[network_index(network)];
        uint16_t *current = workspace.features_a;  // [rows][concat], then [rows][hidden]
        uint16_t *next = workspace.features_b;
        if (network == Network::critic) {
            // the actor's trunk is queued in front of this point, so its buffers are free again
            gpu::device_join(device);
            current = workspace.features_critic;
            next = workspace.features_a;
        }
        device_stage(device, "inference trunk");
        if (relu_trunk(shape)) {
            // The encoder kernels applied the first ReLU, the products apply the others; the float32 head needs a
            // cast of the last output.
            for (int layer = 0; layer < shape.sizes.backbone_layer_count; ++layer) {
                inference_relu_trunk_layer(device, policy, network, workspace, layer, current, next, row_count);
                std::swap(current, next);
            }
            if (fp32_heads(shape) && !policy.inference_head_on_tensor_cores) {
                SPC_CUDA(spc_bf16_to_f32(device.stream, current, row_count, hidden, workspace.head_in, nullptr));
            }
        } else {
            SPC_CUDA(spc_gelu_bf16(device.stream, current, current, (int64_t) row_count * shape.concat_width));
            for (int layer = 0; layer < shape.sizes.backbone_layer_count; ++layer) {
                gpu::linear_forward_bf16(device, weights.trunk_weight[layer], weights.trunk_bias[layer],
                                         trunk_input_width(shape, layer), hidden, current, next, row_count);
                if (layer + 1 < shape.sizes.backbone_layer_count || policy.inference_head_on_tensor_cores) {
                    SPC_CUDA(spc_gelu_bf16(device.stream, next, next, (int64_t) row_count * hidden));
                } else {
                    // the last GELU and the cast in front of the float32 head, in one pass
                    SPC_CUDA(spc_gelu_bf16_to_f32(device.stream, next, workspace.head_in, (int64_t) row_count * hidden));
                }
                std::swap(current, next);
            }
        }
        device_stage(device, "inference head");
        float *out = network == Network::actor ? workspace.logits : workspace.values;
        if (!fp32_heads(shape)) {
            // bf16 heads: both layers in the trunk's two buffers (the output over the trunk's output, which nothing
            // reads any more), then the cast of the logits or values
            head_forward_bf16(device, policy, network, current, next, current, row_count, nullptr);
            SPC_CUDA(spc_bf16_to_f32(device.stream, current, row_count, head_output_width(shape, network), out, nullptr));
        } else if (policy.inference_head_on_tensor_cores) {
            // the head's first layer reads the trunk's bf16 output directly (current, after the last swap)
            const NetworkParamOffsets &offsets = policy.layout.networks[network_index(network)];
            const int width = head_width(shape, network);
            gpu::linear_forward_relu_bf16x3(device, weights.head_w1_pieces[0], weights.head_w1_pieces[1],
                                            weights.head_w1_pieces[2], policy.params + offsets.head_b1, hidden, width,
                                            current, workspace.head_hidden, row_count);
            gpu::linear_forward_f32(device, policy.params + offsets.head_w2, policy.params + offsets.head_b2, width,
                                    head_output_width(shape, network), workspace.head_hidden, out, row_count);
        } else {
            head_forward(device, policy, network, workspace.head_in, workspace.head_hidden, out, row_count);
        }
    }
    device_stage(device, "other");
}

}  // namespace

void policy_forward_inference(gpu::Device &device, const Policy &policy, InferenceWorkspace &workspace,
                              const uint16_t *observation_rows, const int32_t *row_index, int row_count) {
    SPC_CHECK(observation_rows != nullptr, "policy_forward_inference needs observation rows");
    forward_inference(device, policy, workspace, observation_rows, nullptr, row_index, row_count);
}

void policy_forward_inference_f32(gpu::Device &device, const Policy &policy, InferenceWorkspace &workspace,
                                  const float *observation_rows, const int32_t *row_index, int row_count) {
    SPC_CHECK(observation_rows != nullptr, "policy_forward_inference_f32 needs observation rows");
    forward_inference(device, policy, workspace, nullptr, observation_rows, row_index, row_count);
}

// ---- training

int64_t train_workspace_bytes_per_row(const PolicyShape &shape, const Fp8Options &fp8) {
    const int64_t hidden = shape.sizes.hidden_width;
    const int64_t head = widest_head_width(shape);
    const int64_t out = widest_head_output_width(shape);
    int64_t bytes = 2 * (int64_t) shape.critic_input_pad;  // the value-head-only inputs (bf16)
    const bool block = fp8_block_scaling(fp8) && relu_trunk(shape);
    if (fp8_native_trunk(fp8) && relu_trunk(shape)) {
        for (int layer = 0; layer < shape.sizes.backbone_layer_count; ++layer) bytes += trunk_input_width(shape, layer);
        bytes += hidden;                                               // the codes of the inputs and of a gradient
        if (!block) bytes += hidden;                                   // ... and of the next gradient
        if (fp8_nvfp4_trunk(fp8)) {
            // NVFP4 trunk: two operands (one read, one written): half a byte per value and a scale byte per 16 each
            int64_t widest = hidden;
            for (int layer = 0; layer < shape.sizes.backbone_layer_count; ++layer) widest = std::max<int64_t>(widest, trunk_input_width(shape, layer));
            bytes += 2 * (widest / 2 + widest / 16);
        }
        if (block) {
            // per-block scaling: their scales by rows, a copy by columns and its scales (width / 32 per row)
            for (int layer = 0; layer <= shape.sizes.backbone_layer_count; ++layer) {
                const int64_t width = layer < shape.sizes.backbone_layer_count ? trunk_input_width(shape, layer) : hidden;
                bytes += spc_mx_scale_stride((int) width) + width + width / 32;  // (the last: the gradient's)
            }
        }
    }
    for (const EncoderShape &encoder : shape.encoders) {
        const int64_t normed_value_bytes = encoder_stores_codes(encoder, fp8) ? 1 : 2;
        bytes += (int64_t) encoder.obs.slot_count * encoder.feature_pad * 2;            // the prepared input
        bytes += (int64_t) encoder.obs.slot_count * encoder.width * normed_value_bytes;  // normed
        if (block && encoder_stores_codes(encoder, fp8)) {
            bytes += (int64_t) encoder.obs.slot_count * spc_mx_scale_stride(encoder.width);  // normed's block scales
        }
        bytes += encoder.width;                                                         // argmax
        if (encoder.obs.count_column >= 0) bytes += 4;                                  // counts
    }
    if (relu_trunk(shape)) {
        for (int layer = 0; layer <= shape.sizes.backbone_layer_count; ++layer) {
            const int64_t width = layer < shape.sizes.backbone_layer_count ? trunk_input_width(shape, layer) : hidden;
            bytes += width * 2 + spc_relu_mask_row_bits(width) / 8;    // trunk_in, trunk_mask
        }
    } else {
        bytes += shape.concat_width * 2;                               // concat
        for (int layer = 0; layer < shape.sizes.backbone_layer_count; ++layer) {
            bytes += trunk_input_width(shape, layer) * 2 + hidden * 2; // trunk_in, trunk_pre
        }
    }
    bytes += out * 4 * 2;                                              // head_out, grad_head_out
    if (fp32_heads(shape)) {
        bytes += (hidden + head) * 4 * 2;                              // the head's other activations and gradients
    } else {
        bytes += head * 2;                                             // head_hidden_bf16
        bytes += out * 2;                                              // head_out_bf16
    }
    bytes += widest_feature_row(shape) * 2 * 2;                        // grad_a, grad_b
    if (shared_network(shape)) {
        const int64_t critic_head = shape.sizes.critic_head_width;
        bytes += 4 * 2;                                                // critic_head_out, critic_grad_head_out
        bytes += critic_head * 2;                                      // critic_head_hidden_bf16
        bytes += 2;                                                    // critic_head_out_bf16
        bytes += widest_feature_row(shape) * 2;                        // grad_c
    }

    // Scratch whose size grows with the rows: the bias gradients' partial sums and the encoder kernels' per-block
    // partial sums (train_workspace_create sizes them with the same two functions). Taken at a large row count,
    // where the sizes are proportional to the rows, and rounded up.
    const int64_t reference_rows = int64_t{1} << 20;
    int64_t max_encoder_width = 0, max_feature_pad = 0, max_slot_count = 0;
    for (const EncoderShape &encoder : shape.encoders) {
        max_encoder_width = std::max<int64_t>(max_encoder_width, encoder.width);
        max_feature_pad = std::max<int64_t>(max_feature_pad, encoder.feature_pad);
        max_slot_count = std::max<int64_t>(max_slot_count, encoder.obs.slot_count);
    }
    const int64_t widest_column_sum =
        fp32_heads(shape) ? std::max({hidden, head, out}) : std::max(hidden, (head + 1) * out);
    const int64_t column_sum_bytes =
        spc_column_sum_partial_rows(reference_rows) * widest_column_sum * (int64_t) sizeof(float);
    // the block counts at this row count do not depend on the SM count (it only sets a floor for small chunks)
    const SpcSlotEncoderScratchSizes sizes =
        spc_slot_encoder_backward_scratch_sizes((int32_t) reference_rows, (int32_t) max_slot_count, 1);
    const int64_t encoder_partial_bytes =
        (int64_t) sizes.block_capacity * max_encoder_width * (max_feature_pad + 4) * (int64_t) sizeof(float);
    bytes += (column_sum_bytes + encoder_partial_bytes + reference_rows - 1) / reference_rows;
    return bytes;
}

void train_workspace_create(gpu::Device &device, TrainWorkspace &workspace, const PolicyShape &shape,
                            int row_capacity, const Fp8Options &fp8) {
    const size_t rows = row_capacity;
    const size_t hidden = shape.sizes.hidden_width;
    const size_t head = widest_head_width(shape);
    const size_t out = widest_head_output_width(shape);
    workspace.row_capacity = row_capacity;
    encoder_inputs_create(device, workspace.inputs, shape, rows, "train.");
    if (has_critic_inputs(shape)) {
        workspace.critic_inputs = gpu::device_alloc<uint16_t>(device, rows * shape.critic_input_pad, "train.critic_inputs");
    }
    int max_encoder_width = 0, max_feature_pad = 0, max_slot_count = 0;
    const bool block = fp8_block_scaling(fp8) && relu_trunk(shape);
    for (const EncoderShape &encoder : shape.encoders) {
        std::string name = "train." + encoder.name + ".";
        const bool codes = encoder_stores_codes(encoder, fp8);
        // bf16 values, codes, or codes followed by their block scales (SpcSlotEncoderWeights::normed_codes)
        const size_t value_bytes = codes ? 1 : 2;
        const size_t scale_bytes = codes && block ? (size_t) spc_mx_scale_stride(encoder.width) : 0;
        workspace.normed.push_back(gpu::device_alloc<uint8_t>(
            device, rows * encoder.obs.slot_count * (encoder.width * value_bytes + scale_bytes), name + "normed"));
        workspace.normed_codes.push_back(!codes ? 0 : block ? 2 : 1);
        workspace.argmax.push_back(gpu::device_alloc<uint8_t>(device, rows * encoder.width, name + "argmax"));
        max_encoder_width = std::max(max_encoder_width, encoder.width);
        max_feature_pad = std::max(max_feature_pad, encoder.feature_pad);
        max_slot_count = std::max(max_slot_count, encoder.obs.slot_count);
    }
    if (relu_trunk(shape)) {
        for (int layer = 0; layer <= shape.sizes.backbone_layer_count; ++layer) {
            const size_t width = layer < shape.sizes.backbone_layer_count ? (size_t) trunk_input_width(shape, layer) : hidden;
            std::string name = "train.trunk" + std::to_string(layer) + ".";
            workspace.trunk_in.push_back(gpu::device_alloc<uint16_t>(device, rows * width, name + "in"));
            workspace.trunk_mask.push_back(gpu::device_alloc<uint8_t>(
                device, (size_t) spc_relu_mask_bytes((int64_t) rows, (int64_t) width), name + "mask"));
        }
        // (side-by-side heads: the bias gradients of both heads' first layers come out of one product)
        workspace.grad_bias = gpu::device_alloc<uint16_t>(
            device, std::max({hidden, head, out, (size_t) shape.sizes.actor_head_width + shape.sizes.critic_head_width}),
            "train.grad_bias");
        gpu::linear_reserve_reduction_workspace(device);  // of the weight-gradient products, see gpu/linear.hpp
        if (fp8_native_trunk(fp8)) {
            const int layer_count = shape.sizes.backbone_layer_count;
            int widest_input = 0;
            for (int layer = 0; layer < layer_count; ++layer) {
                const int width = trunk_input_width(shape, layer);
                widest_input = std::max(widest_input, width);
                workspace.trunk_in_codes.push_back(gpu::device_alloc<uint8_t>(
                    device, rows * (size_t) width, "train.trunk" + std::to_string(layer) + ".in_codes"));
            }
            workspace.trunk_in_shifts = gpu::device_alloc<int32_t>(device, 2 * (size_t) layer_count, "train.trunk_in_shifts");
            workspace.trunk_in_amax = gpu::device_alloc<uint32_t>(device, (size_t) layer_count, "train.trunk_in_amax");
            workspace.grad_codes = gpu::device_alloc<uint8_t>(device, rows * hidden, "train.grad_codes");
            if (!block) workspace.grad_codes_next = gpu::device_alloc<uint8_t>(device, rows * hidden, "train.grad_codes_next");
            if (fp8_nvfp4_trunk(fp8)) {
                const size_t widest = std::max((size_t) widest_input, (size_t) hidden);
                for (int buffer = 0; buffer < 2; ++buffer) {
                    workspace.nvfp4_codes[buffer] = gpu::device_alloc<uint8_t>(device, rows * widest / 2, "train.nvfp4_codes");
                    workspace.nvfp4_scales[buffer] = gpu::device_alloc<uint8_t>(device, rows * widest / 16, "train.nvfp4_scales");
                }
                workspace.nvfp4_in_shifts = gpu::device_alloc<int32_t>(device, 2 * (size_t) layer_count, "train.nvfp4_in_shifts");
                workspace.nvfp4_grad_shifts = gpu::device_alloc<int32_t>(device, 2 * (size_t) layer_count, "train.nvfp4_grad_shifts");
                // the first pass's predictions (any shift is resolved)
                SPC_CUDA(cudaMemsetAsync(workspace.nvfp4_in_shifts, 0, sizeof(int32_t) * 2 * (size_t) layer_count, device.stream));
                SPC_CUDA(cudaMemsetAsync(workspace.nvfp4_grad_shifts, 0, sizeof(int32_t) * 2 * (size_t) layer_count, device.stream));
            }
            workspace.grad_shifts = gpu::device_alloc<int32_t>(device, 2 * (size_t) layer_count, "train.grad_shifts");
            workspace.grad_amax = gpu::device_alloc<uint32_t>(device, 2, "train.grad_amax");
            // the most parts any layer's weight gradient takes at this capacity, and room for them at the widest input
            int splits = 1;
            for (int layer = 0; layer < layer_count; ++layer) {
                splits = std::max(splits, (int) spc_fp8_weight_gradient_splits(device.sm_count, (int) hidden,
                                                                               trunk_input_width(shape, layer), row_capacity));
            }
            workspace.weight_gradient_splits = splits;
            workspace.weight_gradient_partials = gpu::device_alloc<float>(
                device, (size_t) spc_fp8_weight_gradient_workspace_floats((int) hidden, widest_input, splits),
                "train.weight_gradient_partials");
            if (block) {
                const size_t column_scale_rows = (size_t) spc_mx_scale_stride(row_capacity);
                for (int layer = 0; layer < layer_count; ++layer) {
                    const size_t width = (size_t) trunk_input_width(shape, layer);
                    const std::string name = "train.trunk" + std::to_string(layer) + ".";
                    workspace.trunk_in_scales.push_back(gpu::device_alloc<uint8_t>(
                        device, rows * (size_t) spc_mx_scale_stride((int) width), name + "in_scales"));
                    workspace.trunk_in_column_codes.push_back(gpu::device_alloc<uint8_t>(device, rows * width, name + "in_column_codes"));
                    workspace.trunk_in_column_scales.push_back(
                        gpu::device_alloc<uint8_t>(device, width * column_scale_rows, name + "in_column_scales"));
                }
                workspace.grad_scales =
                    gpu::device_alloc<uint8_t>(device, rows * (size_t) spc_mx_scale_stride((int) hidden), "train.grad_scales");
                workspace.grad_column_codes = gpu::device_alloc<uint8_t>(device, rows * hidden, "train.grad_column_codes");
                workspace.grad_column_scales =
                    gpu::device_alloc<uint8_t>(device, hidden * column_scale_rows, "train.grad_column_scales");
            }
        }
    } else {
        workspace.concat = gpu::device_alloc<uint16_t>(device, rows * shape.concat_width, "train.concat");
        for (int layer = 0; layer < shape.sizes.backbone_layer_count; ++layer) {
            std::string name = "train.trunk" + std::to_string(layer) + ".";
            workspace.trunk_in.push_back(
                gpu::device_alloc<uint16_t>(device, rows * trunk_input_width(shape, layer), name + "in"));
            workspace.trunk_pre.push_back(gpu::device_alloc<uint16_t>(device, rows * hidden, name + "pre"));
        }
    }
    workspace.head_out = gpu::device_alloc<float>(device, rows * out, "train.head_out");
    workspace.grad_head_out = gpu::device_alloc<float>(device, rows * out, "train.grad_head_out");
    if (fp32_heads(shape)) {
        workspace.head_in = gpu::device_alloc<float>(device, rows * hidden, "train.head_in");
        workspace.head_hidden = gpu::device_alloc<float>(device, rows * head, "train.head_hidden");
        workspace.grad_head_hidden = gpu::device_alloc<float>(device, rows * head, "train.grad_head_hidden");
        workspace.grad_head_in = gpu::device_alloc<float>(device, rows * hidden, "train.grad_head_in");
    } else {
        // side by side: one buffer for both heads' hidden values, [rows][actor head width + critic head width]
        const size_t hidden_row =
            shared_heads_side_by_side(shape) ? (size_t) shape.sizes.actor_head_width + shape.sizes.critic_head_width : head;
        workspace.head_hidden_bf16 = gpu::device_alloc<uint16_t>(device, rows * hidden_row, "train.head_hidden_bf16");
        workspace.head_out_bf16 = gpu::device_alloc<uint16_t>(device, rows * out, "train.head_out_bf16");
    }
    workspace.grad_a = gpu::device_alloc<uint16_t>(device, rows * widest_feature_row(shape), "train.grad_a");
    workspace.grad_b = gpu::device_alloc<uint16_t>(device, rows * widest_feature_row(shape), "train.grad_b");
    if (shared_network(shape)) {
        // the critic head's own buffers (the fields without the prefix are the actor head's), and a third gradient
        // buffer for its gradient of the trunk's output
        const size_t critic_head = shape.sizes.critic_head_width;
        workspace.critic_head_out = gpu::device_alloc<float>(device, rows, "train.critic_head_out");
        workspace.critic_grad_head_out = gpu::device_alloc<float>(device, rows, "train.critic_grad_head_out");
        workspace.critic_head_hidden_bf16 =
            shared_heads_side_by_side(shape)
                ? workspace.head_hidden_bf16 + shape.sizes.actor_head_width  // the critic's columns of each row
                : gpu::device_alloc<uint16_t>(device, rows * critic_head, "train.critic_head_hidden_bf16");
        workspace.critic_head_out_bf16 = gpu::device_alloc<uint16_t>(device, rows, "train.critic_head_out_bf16");
        workspace.grad_c = gpu::device_alloc<uint16_t>(device, rows * widest_feature_row(shape), "train.grad_c");
    }
    // one weight gradient at a time: a trunk layer's [hidden][in], or an encoder's second layer [D][D]
    size_t grad_weight_count = hidden * widest_feature_row(shape);
    for (const EncoderShape &encoder : shape.encoders) {
        grad_weight_count = std::max(grad_weight_count, (size_t) encoder.width * encoder.width);
    }
    workspace.grad_weight = gpu::device_alloc<uint16_t>(device, grad_weight_count, "train.grad_weight");
    // the widest row of float32 partial sums: a bias gradient, or with bf16 heads an output layer's weight and bias
    // gradients (spc_head_output_backward_bf16)
    size_t widest_column_sum = std::max({hidden, head, out});
    if (!fp32_heads(shape)) widest_column_sum = std::max(widest_column_sum, (head + 1) * out);
    workspace.column_sum_scratch = gpu::device_alloc<float>(
        device, (size_t) spc_column_sum_partial_rows(row_capacity) * widest_column_sum, "train.column_sum_scratch");

    // One scratch serves every encoder: the backward calls run one after the other on the stream.
    SpcSlotEncoderScratchSizes sizes =
        spc_slot_encoder_backward_scratch_sizes(row_capacity, max_slot_count, device.sm_count);
    const size_t width = max_encoder_width;
    workspace.encoder_scratch = SpcSlotEncoderScratch{
        .w1_partial = gpu::device_alloc<float>(device, (size_t) sizes.block_capacity * width * max_feature_pad,
                                               "train.encoder_scratch.w1_partial"),
        .vec_partial = gpu::device_alloc<float>(device, (size_t) 4 * sizes.block_capacity * width,
                                                "train.encoder_scratch.vec_partial"),
        .w2_partial = gpu::device_alloc<float>(device, (size_t) sizes.w2_block_capacity * width * width,
                                               "train.encoder_scratch.w2_partial"),
        .block_capacity = sizes.block_capacity,
        .w2_block_capacity = sizes.w2_block_capacity,
    };
    workspace.fp8_amax = gpu::device_alloc<uint32_t>(device, 1, "train.fp8_amax");
}

void policy_prepare_chunk(gpu::Device &device, const Policy &policy, TrainWorkspace &workspace,
                          const uint16_t *observation_rows, const int32_t *row_index, int row_count) {
    const PolicyShape &shape = policy.shape;
    SPC_CHECK(row_count >= 1 && row_count <= workspace.row_capacity, "row_count {} exceeds the workspace capacity {}",
              row_count, workspace.row_capacity);
    device_stage(device, "prepare encoder inputs");
    encoder_inputs_prepare(device, shape, workspace.inputs, observation_rows, nullptr, row_index, row_count);
    critic_inputs_prepare(device, shape, workspace.critic_inputs, observation_rows, nullptr, row_index, row_count);
    device_stage(device, "other");
}

namespace {

// One head's buffers in a training workspace with bf16 heads: TrainWorkspace's fields without a prefix, or with a
// shared network the critic head's (critic_*).
struct HeadBuffersBf16 {
    float *out;                // f32 [rows][outputs], read by the loss
    const float *grad_out;     // f32 [rows][outputs], written by the loss
    uint16_t *hidden;          // bf16 [rows][head width], after ReLU (also its mask: a value > 0 passed the ReLU);
                               // with side-by-side heads the head's columns of [rows][both head widths]
    uint16_t *out_bf16;        // bf16 [rows][outputs]
};

HeadBuffersBf16 head_buffers_bf16(const TrainWorkspace &workspace, bool critic_of_shared_network) {
    if (critic_of_shared_network) {
        return {workspace.critic_head_out, workspace.critic_grad_head_out, workspace.critic_head_hidden_bf16,
                workspace.critic_head_out_bf16};
    }
    return {workspace.head_out, workspace.grad_head_out, workspace.head_hidden_bf16, workspace.head_out_bf16};
}

// The shared network's two bf16 heads side by side in the training pass (shared_heads_side_by_side): both first
// layers as one product of the trunk's output, which is read once (805 MB at 393,216 rows; two products read it
// twice), then each head's output layer on its columns of the hidden values and the casts for the loss.
void heads_forward_train_side_by_side(gpu::Device &device, const Policy &policy, const uint16_t *trunk_out,
                                      const TrainWorkspace &workspace, int row_count) {
    const PolicyShape &shape = policy.shape;
    const int both = shape.sizes.actor_head_width + shape.sizes.critic_head_width;
    const NetworkWeights &actor = policy.weights[network_index(Network::actor)];
    device_stage(device, "forward head");
    // (the plan that keeps cuBLASLt's partial sums in float32: gpu/linear.hpp says at which sizes its first choice
    // for this shape does not)
    gpu::linear_forward_relu_bf16_f32_sums(device, actor.head_w1, actor.head_b1, shape.sizes.hidden_width, both,
                                           trunk_out, workspace.head_hidden_bf16, row_count);
    for (Network network : {Network::actor, Network::critic}) {
        const NetworkWeights &weights = policy.weights[network_index(network)];
        const HeadBuffersBf16 head = head_buffers_bf16(workspace, network == Network::critic);
        const int out_width = head_output_width(shape, network);
        device_stage(device, "forward head output layer");
        gpu::linear_forward_bf16_strided(device, weights.head_w2, weights.head_b2, head_width(shape, network), out_width,
                                         head.hidden, both, head.out_bf16, row_count);
        device_stage(device, "forward head cast");
        SPC_CUDA(spc_bf16_to_f32(device.stream, head.out_bf16, row_count, out_width, head.out, nullptr));
    }
}

// The bf16 head of one network in the training pass: it reads the trunk's bf16 output; the loss reads the output
// as float32 (the reference's logits.float() and value.float()). The backward pass takes the hidden layer's ReLU
// mask from its stored output (spc_head_output_backward_bf16). critic_inputs: head_first_layer_bf16.
void head_forward_train_bf16(gpu::Device &device, const Policy &policy, Network network, const uint16_t *trunk_out,
                             const HeadBuffersBf16 &head, int row_count, const uint16_t *critic_inputs) {
    const PolicyShape &shape = policy.shape;
    const NetworkWeights &weights = policy.weights[network_index(network)];
    const int width = head_width(shape, network);
    // head_forward_bf16's two products, each a stage of its own
    device_stage(device, "forward head");
    head_first_layer_bf16(device, policy, network, trunk_out, critic_inputs, head.hidden, row_count);
    device_stage(device, "forward head output layer");
    gpu::linear_forward_bf16(device, weights.head_w2, weights.head_b2, width, head_output_width(shape, network),
                             head.hidden, head.out_bf16, row_count);
    device_stage(device, "forward head cast");
    SPC_CUDA(spc_bf16_to_f32(device.stream, head.out_bf16, row_count, head_output_width(shape, network), head.out,
                             nullptr));
}

// Encoders and trunk of one network on the prepared chunk, up to the input of its head: with float32 heads
// workspace.head_in, with bf16 heads workspace.trunk_in[layer count] and its ReLU mask.
void backbone_forward_train(gpu::Device &device, const Policy &policy, Network network, TrainWorkspace &workspace,
                            int row_count) {
    const PolicyShape &shape = policy.shape;
    const NetworkWeights &weights = policy.weights[network_index(network)];
    const int hidden = shape.sizes.hidden_width;
    const int layer_count = shape.sizes.backbone_layer_count;

    // With a ReLU trunk the encoder kernels write relu(pooled) (SpcSlotEncoderWeights::relu_pooled), which is the
    // first trunk layer's input, and its ReLU mask (each encoder the bytes of its own columns; the mask's padding
    // bits stay zero from the allocation). With a GELU trunk they write the value in front of the first GELU.
    uint16_t *encoder_out = relu_trunk(shape) ? workspace.trunk_in[0] : workspace.concat;
    uint8_t *encoder_mask = relu_trunk(shape) ? workspace.trunk_mask[0] : nullptr;
    const int64_t encoder_mask_row_bytes = spc_relu_mask_row_bits(shape.concat_width) / 8;
    // Native FP8 trunk: every layer reports the largest magnitude of the next one's input, the encoders that of
    // layer 0's (all of them into the same word), so each input becomes codes in one pass
    const bool native_trunk = relu_trunk(shape) && fp8_native_trunk(policy.fp8);
    const bool block = native_trunk && fp8_block_scaling(policy.fp8);
    SPC_CHECK(!block || !workspace.trunk_in_scales.empty(), "the workspace was made without per-block FP8 scaling");
    if (native_trunk && !block) {
        SPC_CUDA(cudaMemsetAsync(workspace.trunk_in_amax, 0, sizeof(uint32_t) * (size_t) layer_count, device.stream));
        // layer 0's input codes come from the encoder kernels, at the scale of the pass before: that shift is the
        // prediction (trunk_in_shifts[1]) which the resolving cast below checks
        SPC_CUDA(cudaMemcpyAsync(workspace.trunk_in_shifts + 1, workspace.trunk_in_shifts, sizeof(int32_t),
                                 cudaMemcpyDeviceToDevice, device.stream));
        // NVFP4 trunk: the same for layer 0's NVFP4 codes, which the encoder kernels write beside them
        if (fp8_nvfp4_trunk(policy.fp8)) {
            SPC_CUDA(cudaMemcpyAsync(workspace.nvfp4_in_shifts + 1, workspace.nvfp4_in_shifts, sizeof(int32_t),
                                     cudaMemcpyDeviceToDevice, device.stream));
        }
    }
    constexpr const char *normed_formats[] = {"as bf16", "as codes", "as codes with block scales"};
    for (size_t encoder_idx = 0; encoder_idx < shape.encoders.size(); ++encoder_idx) {
        const EncoderShape &encoder = shape.encoders[encoder_idx];
        SPC_CHECK(weights.encoders[encoder_idx].normed_codes == workspace.normed_codes[encoder_idx],
                  "encoder {} stores its activations {}, the workspace was made for them {}: make it with the policy's "
                  "FP8 options", encoder.name, normed_formats[weights.encoders[encoder_idx].normed_codes],
                  normed_formats[workspace.normed_codes[encoder_idx]]);
        device_stage(device, encoder.forward_stage_name.c_str());
        SpcSlotInput input = encoder_input(encoder, workspace.inputs, encoder_idx);
        const bool nvfp4_codes = native_trunk && fp8_nvfp4_trunk(policy.fp8);
        const SpcPooledCodes pooled_codes{native_trunk && !block ? workspace.trunk_in_codes[0] + encoder.concat_offset : nullptr,
                                          shape.concat_width, workspace.trunk_in_shifts,
                                          nvfp4_codes ? workspace.nvfp4_codes[0] + encoder.concat_offset / 2 : nullptr,
                                          nvfp4_codes ? workspace.nvfp4_scales[0] + encoder.concat_offset / 16 : nullptr,
                                          workspace.nvfp4_in_shifts};
        SPC_CUDA(spc_slot_encoder_forward_with_mask(
            device.stream, &weights.encoders[encoder_idx], &input, row_count, encoder_out + encoder.concat_offset,
            shape.concat_width, workspace.normed[encoder_idx], workspace.argmax[encoder_idx],
            encoder_mask != nullptr ? encoder_mask + encoder.concat_offset / 8 : nullptr, encoder_mask_row_bytes,
            native_trunk && !block ? workspace.trunk_in_amax : nullptr,
            pooled_codes.codes != nullptr ? &pooled_codes : nullptr));
    }
    if (block) {
        // Per-block scaling: a layer's input becomes codes by rows (for the forward product, which sums over the
        // input) and by columns (for the weight gradient, which sums over the rows) in one pass; the product writes
        // the next input as bf16 and its ReLU mask (the last one: what the heads read). Quantizing in the products'
        // epilogues instead would save the bf16 store and this pass (PLAN.md, 2026-11-23 21:25).
        for (int layer = 0; layer < layer_count; ++layer) {
            const int in_width = trunk_input_width(shape, layer);
            device_stage(device, "forward trunk fp8 cast");
            SPC_CUDA(spc_mx_quantize_bf16(device.stream, workspace.trunk_in[layer], row_count, in_width, in_width,
                                          SPC_FP8_E4M3, workspace.trunk_in_codes[layer], workspace.trunk_in_scales[layer],
                                          workspace.trunk_in_column_codes[layer], workspace.trunk_in_column_scales[layer]));
            device_stage(device, "forward trunk gemm");
            SPC_CUDA(spc_mx_linear_forward_relu(device.stream, workspace.trunk_in_codes[layer], workspace.trunk_in_scales[layer],
                                                weights.trunk_weight_codes[layer], weights.trunk_weight_scales[layer],
                                                weights.trunk_bias[layer], in_width, hidden, row_count,
                                                workspace.trunk_in[layer + 1], workspace.trunk_mask[layer + 1]));
        }
    } else if (native_trunk && fp8_nvfp4_trunk(policy.fp8)) {
        // NVFP4 trunk (Fp8Options::nvfp4_trunk). A layer's input is two operands: NVFP4 codes with block scales for
        // the forward product, rounded to nearest even, and e4m3 codes for the layer's weight gradient, an FP8 product
        // as in the native FP8 trunk. Layer 0's two operands come from the encoder kernels, at their scales of the
        // pass before, and two resolving passes that write them again only when the largest magnitude the encoders
        // reported says otherwise (spc_fp8_resolve_codes_bf16, spc_nvfp4_resolve_codes_bf16). Every product writes the next
        // layer's two operands itself (spc_nvfp4_linear_forward_relu_codes: at their scales of the pass before,
        // written again only when the output's largest magnitude says otherwise; no bf16 copy, no pass) with the
        // ReLU mask; the last one writes the trunk's bf16 output for the heads. The two NVFP4 buffers alternate.
        SPC_CHECK(workspace.nvfp4_codes[0] != nullptr, "the workspace was made without the NVFP4 trunk");
        for (int layer = 0; layer < layer_count; ++layer) {
            const int in_width = trunk_input_width(shape, layer);
            uint8_t *in_codes = workspace.nvfp4_codes[layer & 1], *in_scales = workspace.nvfp4_scales[layer & 1];
            int32_t *in_shift = workspace.nvfp4_in_shifts + 2 * layer;
            if (layer == 0) {
                device_stage(device, "forward trunk fp8 cast");
                SPC_CUDA(spc_fp8_resolve_codes_bf16(device.stream, workspace.trunk_in[0], (int64_t) row_count * in_width,
                                                    SPC_FP8_E4M3, workspace.trunk_in_amax, workspace.trunk_in_codes[0],
                                                    workspace.trunk_in_shifts));
                SPC_CUDA(spc_nvfp4_resolve_codes_bf16(device.stream, workspace.trunk_in[0], row_count, in_width, in_width,
                                                      workspace.trunk_in_amax, in_codes, in_scales, in_shift));
            }
            device_stage(device, "forward trunk gemm");
            if (layer + 1 < layer_count) {
                SPC_CUDA(spc_nvfp4_linear_forward_relu_codes(
                    device.stream, in_codes, in_shift, in_scales, weights.trunk_weight_nvfp4_codes[layer],
                    weights.trunk_weight_nvfp4_shift[layer], weights.trunk_weight_nvfp4_scales[layer],
                    weights.trunk_bias[layer], in_width, hidden, row_count, workspace.trunk_in_codes[layer + 1],
                    workspace.trunk_in_shifts + 2 * (layer + 1), workspace.nvfp4_codes[(layer + 1) & 1],
                    workspace.nvfp4_scales[(layer + 1) & 1], workspace.nvfp4_in_shifts + 2 * (layer + 1),
                    workspace.trunk_mask[layer + 1], workspace.trunk_in_amax + layer + 1));
            } else {
                SPC_CUDA(spc_nvfp4_linear_forward_relu(
                    device.stream, in_codes, in_shift, in_scales, weights.trunk_weight_nvfp4_codes[layer],
                    weights.trunk_weight_nvfp4_shift[layer], weights.trunk_weight_nvfp4_scales[layer],
                    weights.trunk_bias[layer], in_width, hidden, row_count, workspace.trunk_in[layer + 1],
                    workspace.trunk_mask[layer + 1], nullptr));
            }
        }
    } else if (native_trunk) {
        // Native FP8 trunk: layer 0's input codes (e4m3) come from the encoder kernels at the predicted scale (the
        // shift of the pass before, SpcPooledCodes), and a cast at the scale of the largest magnitude they reported
        // runs only when that shift differs (spc_fp8_resolve_codes_bf16); every product writes its ReLU mask and the next
        // layer's input straight as codes (spc_fp8_linear_forward_relu_codes: at the scale that input had in the
        // previous pass, written again only when its largest magnitude says otherwise; no bf16 copy, no cast pass),
        // the last one the trunk's bf16 output for the heads. The codes hold the emulation's rounded values; layer 0's
        // bf16 input stays unrounded, and the weight gradients read the codes.
        for (int layer = 0; layer < layer_count; ++layer) {
            const int in_width = trunk_input_width(shape, layer);
            int32_t *in_shift = workspace.trunk_in_shifts + 2 * layer;
            if (layer == 0) {
                device_stage(device, "forward trunk fp8 cast");
                SPC_CUDA(spc_fp8_resolve_codes_bf16(device.stream, workspace.trunk_in[0], (int64_t) row_count * in_width,
                                                    SPC_FP8_E4M3, workspace.trunk_in_amax, workspace.trunk_in_codes[0],
                                                    in_shift));
            }
            device_stage(device, "forward trunk gemm");
            if (layer + 1 < layer_count) {
                SPC_CUDA(spc_fp8_linear_forward_relu_codes(
                    device.stream, workspace.trunk_in_codes[layer], in_shift, weights.trunk_weight_codes[layer],
                    weights.trunk_weight_shift[layer], weights.trunk_bias[layer], in_width, hidden, row_count,
                    workspace.trunk_in_codes[layer + 1], workspace.trunk_in_shifts + 2 * (layer + 1),
                    workspace.trunk_mask[layer + 1], workspace.trunk_in_amax + layer + 1));
            } else {
                SPC_CUDA(spc_fp8_linear_forward_relu(
                    device.stream, workspace.trunk_in_codes[layer], in_shift, weights.trunk_weight_codes[layer],
                    weights.trunk_weight_shift[layer], weights.trunk_bias[layer], in_width, hidden, row_count,
                    workspace.trunk_in[layer + 1], workspace.trunk_mask[layer + 1], nullptr));
            }
        }
    } else if (relu_trunk(shape)) {
        // Every ReLU is part of a product (RELU_BIAS epilogue). What the backward pass needs of an activation is
        // its mask. The encoder kernels wrote the first one; a hidden layer's takes one pass that reads the
        // activation and writes one bit per value; the last one comes out of the cast in front of the float32 head
        // (with bf16 heads there is no such cast, and it takes a pass like a hidden layer's).
        for (int layer = 0; layer < layer_count; ++layer) {
            const int in_width = trunk_input_width(shape, layer);
            if (layer > 0) {
                device_stage(device, "forward trunk relu mask");
                SPC_CUDA(spc_relu_mask_bf16(device.stream, workspace.trunk_in[layer], row_count, in_width,
                                            workspace.trunk_mask[layer]));
            }
            if (fp8_on(policy)) {
                // FP8 emulation: the layer's input becomes its e4m3 values, for this product and for the layer's
                // weight gradient later. Its mask is written (it is the mask of the unrounded activation: the
                // backward pass treats the rounding as the identity). The trunk's output, which the heads read, is
                // no layer's input and stays bf16.
                device_stage(device, "forward trunk fp8 round");
                fp8_round(device, workspace.trunk_in[layer], (int64_t) row_count * in_width, SPC_FP8_E4M3,
                          workspace.fp8_amax);
            }
            device_stage(device, "forward trunk gemm");
            gpu::linear_forward_relu_bf16(device, weights.trunk_weight[layer], weights.trunk_bias[layer], in_width,
                                          hidden, workspace.trunk_in[layer], workspace.trunk_in[layer + 1], row_count);
        }
        if (fp32_heads(shape)) {
            device_stage(device, "forward trunk cast");
            SPC_CUDA(spc_bf16_to_f32(device.stream, workspace.trunk_in[layer_count], row_count, hidden,
                                     workspace.head_in, workspace.trunk_mask[layer_count]));
        } else {
            device_stage(device, "forward trunk relu mask");
            SPC_CUDA(spc_relu_mask_bf16(device.stream, workspace.trunk_in[layer_count], row_count, hidden,
                                        workspace.trunk_mask[layer_count]));
        }
    } else {
        device_stage(device, "forward trunk gelu");
        SPC_CUDA(spc_gelu_bf16(device.stream, workspace.concat, workspace.trunk_in[0],
                               (int64_t) row_count * shape.concat_width));
        for (int layer = 0; layer < layer_count; ++layer) {
            uint16_t *pre = workspace.trunk_pre[layer];
            device_stage(device, "forward trunk gemm");
            gpu::linear_forward_bf16(device, weights.trunk_weight[layer], weights.trunk_bias[layer],
                                     trunk_input_width(shape, layer), hidden, workspace.trunk_in[layer], pre, row_count);
            device_stage(device, "forward trunk gelu");
            if (layer + 1 < layer_count) {
                SPC_CUDA(spc_gelu_bf16(device.stream, pre, workspace.trunk_in[layer + 1], (int64_t) row_count * hidden));
            } else {
                // the last GELU and the cast in front of the float32 head, in one pass
                SPC_CUDA(spc_gelu_bf16_to_f32(device.stream, pre, workspace.head_in, (int64_t) row_count * hidden));
            }
        }
    }
}

}  // namespace

void policy_forward_train(gpu::Device &device, const Policy &policy, Network network, TrainWorkspace &workspace,
                          int row_count) {
    const PolicyShape &shape = policy.shape;
    SPC_CHECK(row_count >= 1 && row_count <= workspace.row_capacity, "row_count {} exceeds the workspace capacity {}",
              row_count, workspace.row_capacity);
    SPC_CHECK(!shared_network(shape), "a shared network runs through policy_forward_train_shared");
    backbone_forward_train(device, policy, network, workspace, row_count);
    if (fp32_heads(shape)) {
        device_stage(device, "forward head");
        head_forward(device, policy, network, workspace.head_in, workspace.head_hidden, workspace.head_out, row_count);
    } else {
        head_forward_train_bf16(device, policy, network, workspace.trunk_in[shape.sizes.backbone_layer_count],
                                head_buffers_bf16(workspace, false), row_count, nullptr);
    }
    device_stage(device, "other");
}

void policy_forward_train_shared(gpu::Device &device, const Policy &policy, TrainWorkspace &workspace, int row_count) {
    const PolicyShape &shape = policy.shape;
    SPC_CHECK(row_count >= 1 && row_count <= workspace.row_capacity, "row_count {} exceeds the workspace capacity {}",
              row_count, workspace.row_capacity);
    SPC_CHECK(shared_network(shape), "policy_forward_train_shared needs a shared network");
    // the backbone once (its tensors are the actor's), then both heads on the trunk's output
    backbone_forward_train(device, policy, Network::actor, workspace, row_count);
    const uint16_t *trunk_out = workspace.trunk_in[shape.sizes.backbone_layer_count];
    if (shared_heads_side_by_side(shape)) {
        heads_forward_train_side_by_side(device, policy, trunk_out, workspace, row_count);
    } else {
        head_forward_train_bf16(device, policy, Network::actor, trunk_out, head_buffers_bf16(workspace, false), row_count,
                                nullptr);
        head_forward_train_bf16(device, policy, Network::critic, trunk_out, head_buffers_bf16(workspace, true), row_count,
                                workspace.critic_inputs);
    }
    device_stage(device, "other");
}

namespace {

// The backward pass of one bf16 head (PolicyDesign::fp32_heads == false). Reads the head's loss gradient
// (head.grad_out, float32), adds the head's parameter gradients to policy.grads and writes the gradient in front of
// the trunk's last ReLU to grad_trunk_out; grad_hidden ([rows][head width]) gets the gradient in front of the head's
// ReLU. (A shared network whose heads lie side by side runs these steps for both heads at once,
// policy_backward_shared.)
void head_backward_bf16(gpu::Device &device, Policy &policy, Network network, TrainWorkspace &workspace,
                        const HeadBuffersBf16 &head, uint16_t *grad_hidden, uint16_t *grad_trunk_out, int row_count) {
    const PolicyShape &shape = policy.shape;
    const NetworkWeights &weights = policy.weights[network_index(network)];
    const NetworkParamOffsets &offsets = policy.layout.networks[network_index(network)];
    const int hidden = shape.sizes.hidden_width;
    const int width = head_width(shape, network);
    const int out_width = head_output_width(shape, network);
    const int layer_count = shape.sizes.backbone_layer_count;
    float *grads = policy.grads;
    float *scratch = workspace.column_sum_scratch;
    // ---- head (bfloat16): the two layers like two trunk layers. The loss gradient is rounded to bf16 (the
    // gradient of the cast behind the head); a layer's input gradient is masked by the ReLU in front of
    // that input inside the product (DRELU): the head's own ReLU for the output layer, the trunk's last
    // ReLU for the first layer. grad_hidden holds the gradient in front of the head's ReLU, grad_trunk_out then the one
    // in front of the trunk's last ReLU, as with float32 heads.
    // Weight and bias gradients: the first layer's come from one product (BGRADB), like a trunk layer's.
    // The output layer's do not: its weight gradient has only 12 or 1 columns, and for that shape
    // cuBLASLt's BGRADB product takes 5.5 ms per network at 196,608 rows on an RTX 5090 (11 ms of a
    // 127 ms update step; about 23 ms of 192 ms at 393,216 rows on an RTX PRO 6000), and cublasGemmEx,
    // which PyTorch calls, adds partial sums in bf16 (tests/gpu/test_dense.cpp: off by up to fifteen bf16
    // steps on small entries). The output layer's whole backward pass is one kernel instead
    // (spc_head_output_backward_bf16): one read of its input (the head's hidden values, which also give
    // the ReLU's mask), the cast of the loss gradient, both gradients as plain float32 sums over the rows
    // rounded once (the bits of the narrow weight-gradient kernel and the column sum it replaces), and the
    // masked input gradient (3.2 ms of separate passes for both heads on an RTX PRO 6000, job 7508).
    device_stage(device, "backward head output layer");
    SPC_CUDA(spc_head_output_backward_bf16(device.stream, head.hidden, weights.head_w2, head.grad_out, row_count,
                                           width, out_width, scratch, grads + offsets.head_w2,
                                           grads + offsets.head_b2, grad_hidden));
    device_stage(device, "backward head weight gemm");
    gpu::linear_backward_weight_bias_bf16(device, workspace.trunk_in[layer_count], hidden, width, grad_hidden,
                                          workspace.grad_weight, workspace.grad_bias, row_count);
    SPC_CUDA(spc_accumulate_bf16(device.stream, workspace.grad_weight, grads + offsets.head_w1,
                                 (int64_t) width * hidden));
    SPC_CUDA(spc_accumulate_bf16(device.stream, workspace.grad_bias, grads + offsets.head_b1, width));
    if (offsets.head_wc >= 0) {
        // the weight of the value-head-only inputs: the same product with the inputs in place of the trunk's output
        // (the bias gradient it writes again is head_b1's, added above)
        gpu::linear_backward_weight_bias_bf16(device, workspace.critic_inputs, shape.critic_input_pad, width,
                                              grad_hidden, workspace.grad_weight, workspace.grad_bias, row_count);
        SPC_CUDA(spc_accumulate_bf16(device.stream, workspace.grad_weight, grads + offsets.head_wc,
                                     (int64_t) width * shape.critic_input_pad));
    }
    device_stage(device, "backward head input gemm");
    gpu::linear_backward_input_drelu_bf16(device, weights.head_w1, hidden, width, grad_hidden,
                                          workspace.trunk_mask[layer_count], grad_trunk_out, row_count);
}

// NVFP4 trunk: the seed of the next stochastic rounding of a gradient (TrainWorkspace::nvfp4_pass): another one for
// every tensor of every pass, in the workspace's own stream (TrainWorkspace::nvfp4_stream: the kernels mix the seed
// with row and column, so seeds that differ in any bit give unrelated offsets); the same sequence in every run of a
// workspace with that stream.
uint32_t nvfp4_rounding_seed(TrainWorkspace &workspace) {
    return (0x9E3779B9u * ++workspace.nvfp4_pass) ^ workspace.nvfp4_stream;
}

// The backward pass of a ReLU trunk. grad holds the gradient in front of the trunk's last ReLU; grad_next is scratch
// of the same size. Adds the trunk's parameter gradients (network's offsets) to policy.grads and returns the buffer
// that then holds the gradient of the encoders' pooled values. grad_amax (or NULL): the largest magnitude of grad as
// bf16 bits, when the kernel that wrote it reported one (native FP8 trunk: its cast then needs no pass of its own).
// top_gradient_as_codes (native FP8 trunk, per tensor): the kernel before wrote that gradient as codes into
// workspace.grad_codes with its shift pair at workspace.grad_shifts + 2 (layers - 1) (spc_add_bf16_to_codes), and
// grad is not read.
uint16_t *trunk_backward_relu(gpu::Device &device, Policy &policy, Network network, TrainWorkspace &workspace,
                              uint16_t *grad, uint16_t *grad_next, int row_count, const uint32_t *grad_amax = nullptr,
                              bool top_gradient_as_codes = false) {
    const PolicyShape &shape = policy.shape;
    const NetworkWeights &weights = policy.weights[network_index(network)];
    const NetworkParamOffsets &offsets = policy.layout.networks[network_index(network)];
    const int hidden = shape.sizes.hidden_width;
    const int layer_count = shape.sizes.backbone_layer_count;
    float *grads = policy.grads;
    const bool fp8_gradients = policy.fp8.emulation == Fp8Emulation::all;
    if (fp8_block_scaling(policy.fp8)) {
        // Per-block scaling: a layer's output gradient becomes codes by rows (for the input gradient, which sums over
        // the layer's outputs) and by columns (for the weight gradient, which sums over the rows) in one pass; the
        // weight gradient pairs them with the input's copy by columns from the forward pass, the input gradient with
        // the transposed weight by rows. The gradient of the encoders' pooled values is then rounded by rows in
        // place: the encoder kernels read it as bf16 and take the blocks' scales from its values.
        const int format = policy.fp8.gradient_format;
        for (int layer = layer_count - 1; layer >= 0; --layer) {
            const int in_width = trunk_input_width(shape, layer);
            device_stage(device, "backward trunk fp8 cast");
            SPC_CUDA(spc_mx_quantize_bf16(device.stream, grad, row_count, hidden, hidden, format, workspace.grad_codes,
                                          workspace.grad_scales, workspace.grad_column_codes, workspace.grad_column_scales));
            device_stage(device, "backward trunk weight gemm");
            const int splits = std::min(workspace.weight_gradient_splits,
                                        (int) spc_fp8_weight_gradient_splits(device.sm_count, hidden, in_width, row_count));
            SPC_CUDA(spc_mx_weight_gradient(device.stream, workspace.grad_column_codes, workspace.grad_column_scales, format,
                                            workspace.trunk_in_column_codes[layer], workspace.trunk_in_column_scales[layer],
                                            in_width, hidden, row_count, splits, workspace.weight_gradient_partials,
                                            workspace.grad_weight, workspace.grad_bias));
            SPC_CUDA(spc_accumulate_bf16(device.stream, workspace.grad_weight, grads + offsets.trunk_weight[layer],
                                         (int64_t) hidden * in_width));
            SPC_CUDA(spc_accumulate_bf16(device.stream, workspace.grad_bias, grads + offsets.trunk_bias[layer], hidden));
            device_stage(device, "backward trunk input gemm");
            SPC_CUDA(spc_mx_linear_backward_input_masked(device.stream, workspace.grad_codes, workspace.grad_scales, format,
                                                         weights.trunk_weight_codes_transposed[layer],
                                                         weights.trunk_weight_transposed_scales[layer],
                                                         workspace.trunk_mask[layer], in_width, hidden, row_count, grad_next));
            std::swap(grad, grad_next);
        }
        device_stage(device, "backward trunk fp8 round");
        SPC_CUDA(spc_mx_round_bf16_rows(device.stream, grad, row_count, shape.concat_width, shape.concat_width, format));
        return grad;
    }
    if (fp8_nvfp4_trunk(policy.fp8)) {
        // NVFP4 trunk (Fp8Options::nvfp4_trunk). A layer's output gradient is two operands, written by the kernel
        // that computes it (the top one's by the heads' kernel, top_gradient_as_codes; a lower one's by the input
        // gradient above): e5m2 codes for the weight gradient (the native FP8 trunk's product, with the e4m3 codes of
        // the layer's input from the forward pass; at a scale that may stay) and NVFP4 codes with block scales,
        // rounded stochastically, for the input gradient, which reads the transposed copy of the forward product's
        // rounded weight. Layer 0's input gradient is written as bf16 for the encoders. The weight gradient runs on
        // the side stream meanwhile, as in the native FP8 trunk; the code buffers and the amax slots alternate.
        SPC_CHECK(workspace.nvfp4_codes[0] != nullptr, "the workspace was made without the NVFP4 trunk");
        SPC_CHECK(top_gradient_as_codes, "the NVFP4 trunk takes its top gradient as codes from the heads' kernel");
        const int format = policy.fp8.gradient_format;
        uint8_t *grad_codes = workspace.grad_codes, *grad_codes_next = workspace.grad_codes_next;
        int buffer = 0;  // the NVFP4 buffer with the gradient this layer reads (the top one: the heads' kernel wrote 0)
        for (int layer = layer_count - 1; layer >= 0; --layer) {
            const int in_width = trunk_input_width(shape, layer);
            int32_t *grad_shift = workspace.grad_shifts + 2 * layer;
            int32_t *nvfp4_shift = workspace.nvfp4_grad_shifts + 2 * layer;
            uint32_t *amax_out = workspace.grad_amax + ((layer + 1) & 1);
            const cudaStream_t side = gpu::device_fork(device);
            device_stage(device, "backward trunk weight gemm");
            const int splits = std::min(workspace.weight_gradient_splits,
                                        (int) spc_fp8_weight_gradient_splits(device.sm_count, hidden, in_width, row_count));
            SPC_CUDA(spc_fp8_weight_gradient(side, grad_codes, grad_shift, format, workspace.trunk_in_codes[layer],
                                             workspace.trunk_in_shifts + 2 * layer, in_width, hidden, row_count, splits,
                                             workspace.weight_gradient_partials, workspace.grad_weight, workspace.grad_bias));
            SPC_CUDA(spc_accumulate_bf16(side, workspace.grad_weight, grads + offsets.trunk_weight[layer],
                                         (int64_t) hidden * in_width));
            SPC_CUDA(spc_accumulate_bf16(side, workspace.grad_bias, grads + offsets.trunk_bias[layer], hidden));
            device_stage(device, "backward trunk input gemm");
            SPC_CUDA(cudaMemsetAsync(amax_out, 0, sizeof(uint32_t), device.stream));
            if (layer > 0) {
                SPC_CUDA(spc_nvfp4_linear_backward_input_masked_codes(
                    device.stream, workspace.nvfp4_codes[buffer], nvfp4_shift, workspace.nvfp4_scales[buffer],
                    weights.trunk_weight_nvfp4_codes_transposed[layer], weights.trunk_weight_nvfp4_shift[layer],
                    weights.trunk_weight_nvfp4_scales_transposed[layer], workspace.trunk_mask[layer], in_width, hidden,
                    row_count, format, grad_codes_next, workspace.grad_shifts + 2 * (layer - 1), FP8_STICKY_GRADIENT_SLACK,
                    workspace.nvfp4_codes[1 - buffer], workspace.nvfp4_scales[1 - buffer],
                    workspace.nvfp4_grad_shifts + 2 * (layer - 1), nvfp4_rounding_seed(workspace), amax_out));
                std::swap(grad_codes, grad_codes_next);
                buffer = 1 - buffer;
            } else {
                SPC_CUDA(spc_nvfp4_linear_backward_input_masked(
                    device.stream, workspace.nvfp4_codes[buffer], nvfp4_shift, workspace.nvfp4_scales[buffer],
                    weights.trunk_weight_nvfp4_codes_transposed[layer], weights.trunk_weight_nvfp4_shift[layer],
                    weights.trunk_weight_nvfp4_scales_transposed[layer], workspace.trunk_mask[layer], in_width, hidden,
                    row_count, grad_next, amax_out));
            }
            gpu::device_join(device);
        }
        // as below: the gradient of the encoders' pooled values stays unrounded, its largest magnitude is in slot 1
        // (layer 0's input gradient reported it there), and the encoders' backward kernels round it as they load it
        return grad_next;
    }
    if (fp8_native_trunk(policy.fp8)) {
        // Native FP8 trunk: the top layer's output gradient becomes codes in one pass (at the scale of the largest
        // magnitude the heads' kernel reported, or from a pass of its own), unless that kernel wrote them already
        // (top_gradient_as_codes); the weight gradient reads those codes and the layer input's from the forward pass,
        // and the masked input gradient writes the next layer's gradient straight as codes
        // (spc_fp8_linear_backward_input_masked_codes: at its scale of the previous pass, written again only when its
        // largest magnitude says otherwise), layer 0's as bf16 for the encoders. The two code buffers and the two
        // amax slots alternate.
        const int format = policy.fp8.gradient_format;
        uint8_t *grad_codes = workspace.grad_codes, *grad_codes_next = workspace.grad_codes_next;
        for (int layer = layer_count - 1; layer >= 0; --layer) {
            const int in_width = trunk_input_width(shape, layer);
            int32_t *grad_shift = workspace.grad_shifts + 2 * layer;
            uint32_t *amax_out = workspace.grad_amax + ((layer + 1) & 1);
            if (layer == layer_count - 1 && !top_gradient_as_codes) {
                device_stage(device, "backward trunk fp8 cast");
                const int64_t count = (int64_t) row_count * hidden;
                if (grad_amax == nullptr) {
                    SPC_CUDA(spc_fp8_cast_bf16(device.stream, grad, count, format, grad_codes, grad_shift, workspace.fp8_amax));
                } else {
                    SPC_CUDA(spc_fp8_cast_bf16_with_amax(device.stream, grad, count, format, grad_amax, grad_codes, grad_shift));
                }
            }
            // The weight gradient on the side stream and the input gradient on the main one, at the same time: the
            // weight gradient is one wave of long blocks (parts x tiles: 320 blocks for a 1024-wide layer, 360 for
            // layer 0 of 1152, against 376 block slots on an RTX PRO 6000), and the input gradient's blocks take the
            // slots it leaves. Both only read this layer's gradient codes; the next layer's input gradient writes into
            // the buffer the weight gradient reads and its weight gradient reuses the scratch, so the main stream
            // waits for the side one at the end of the layer (device_join). The same kernels: the same bits.
            const cudaStream_t side = gpu::device_fork(device);
            device_stage(device, "backward trunk weight gemm");
            const int splits = std::min(workspace.weight_gradient_splits,
                                        (int) spc_fp8_weight_gradient_splits(device.sm_count, hidden, in_width, row_count));
            SPC_CUDA(spc_fp8_weight_gradient(side, grad_codes, grad_shift, format, workspace.trunk_in_codes[layer],
                                             workspace.trunk_in_shifts + 2 * layer, in_width, hidden, row_count, splits,
                                             workspace.weight_gradient_partials, workspace.grad_weight, workspace.grad_bias));
            SPC_CUDA(spc_accumulate_bf16(side, workspace.grad_weight, grads + offsets.trunk_weight[layer],
                                         (int64_t) hidden * in_width));
            SPC_CUDA(spc_accumulate_bf16(side, workspace.grad_bias, grads + offsets.trunk_bias[layer], hidden));
            device_stage(device, "backward trunk input gemm");
            SPC_CUDA(cudaMemsetAsync(amax_out, 0, sizeof(uint32_t), device.stream));
            if (layer > 0) {
                SPC_CUDA(spc_fp8_linear_backward_input_masked_codes_slack(
                    device.stream, grad_codes, grad_shift, format, weights.trunk_weight_codes_transposed[layer],
                    weights.trunk_weight_shift[layer], workspace.trunk_mask[layer], in_width, hidden, row_count, format,
                    grad_codes_next, workspace.grad_shifts + 2 * (layer - 1), amax_out,
                    policy.fp8.sticky_gradient_scale ? FP8_STICKY_GRADIENT_SLACK : 0));
                std::swap(grad_codes, grad_codes_next);
            } else {
                SPC_CUDA(spc_fp8_linear_backward_input_masked(device.stream, grad_codes, grad_shift, format,
                                                              weights.trunk_weight_codes_transposed[layer],
                                                              weights.trunk_weight_shift[layer], workspace.trunk_mask[layer],
                                                              in_width, hidden, row_count, grad_next, amax_out));
            }
            gpu::device_join(device);
        }
        // The gradient of the encoders' pooled values stays unrounded: its largest magnitude is known (layer 0's
        // input gradient reported it into slot 1), and the encoders' backward kernels round it as they load it
        // (encoders_backward, SpcSlotEncoderFp8Gradient).
        return grad_next;
    }
    for (int layer = layer_count - 1; layer >= 0; --layer) {
        const int in_width = trunk_input_width(shape, layer);
        if (fp8_gradients) {
            // FP8 emulation: the layer's output gradient becomes its FP8 values for the two products that read it
            // (the bias gradient, a sum of it inside the first product, is then the sum of the rounded values)
            device_stage(device, "backward trunk fp8 round");
            fp8_round(device, grad, (int64_t) row_count * hidden, policy.fp8.gradient_format, workspace.fp8_amax);
        }
        // the weight gradient's product also sums grad over the rows: the bias gradient (BGRADB epilogue)
        device_stage(device, "backward trunk weight gemm");
        gpu::linear_backward_weight_bias_bf16(device, workspace.trunk_in[layer], in_width, hidden, grad,
                                              workspace.grad_weight, workspace.grad_bias, row_count);
        SPC_CUDA(spc_accumulate_bf16(device.stream, workspace.grad_weight, grads + offsets.trunk_weight[layer],
                                     (int64_t) hidden * in_width));
        SPC_CUDA(spc_accumulate_bf16(device.stream, workspace.grad_bias, grads + offsets.trunk_bias[layer], hidden));
        // The input gradient, masked where the layer's input (a ReLU output) was not positive: the gradient in
        // front of that ReLU (DRELU epilogue). For layer 0 that is the ReLU the encoder kernels applied, and
        // the result is the gradient of the encoders' pooled values.
        device_stage(device, "backward trunk input gemm");
        gpu::linear_backward_input_drelu_bf16(device, weights.trunk_weight[layer], in_width, hidden, grad,
                                              workspace.trunk_mask[layer], grad_next, row_count);
        std::swap(grad, grad_next);
    }
    if (fp8_gradients) {
        // the gradient of the encoders' pooled values: an operand of their second layer's backward products
        device_stage(device, "backward trunk fp8 round");
        fp8_round(device, grad, (int64_t) row_count * shape.concat_width, policy.fp8.gradient_format, workspace.fp8_amax);
    }
    return grad;
}

// The backward pass of the six encoders from the gradient of their pooled values ([rows][concat], bf16). With a
// native FP8 trunk that gradient is unrounded (trunk_backward_relu): the encoder kernels round it at load at the
// scale of the largest magnitude in workspace.grad_amax[1], and the encoders whose weight gradient is a cuBLAS
// product get their columns rounded in place first.
void encoders_backward(gpu::Device &device, Policy &policy, Network network, TrainWorkspace &workspace,
                       uint16_t *grad, int row_count) {
    const PolicyShape &shape = policy.shape;
    const NetworkWeights &weights = policy.weights[network_index(network)];
    const NetworkParamOffsets &offsets = policy.layout.networks[network_index(network)];
    float *grads = policy.grads;
    const bool native_gradient = relu_trunk(shape) && fp8_native_trunk(policy.fp8);
    const SpcSlotEncoderFp8Gradient fp8_gradient{
        .format = policy.fp8.gradient_format,
        .amax_bits = workspace.grad_amax != nullptr ? workspace.grad_amax + 1 : nullptr,
        .block_scaling = policy.fp8.block_scaling ? 1 : 0,
    };
    const SpcSlotEncoderFp8Gradient *gradient_rounding = native_gradient ? &fp8_gradient : nullptr;
    for (size_t encoder_idx = 0; encoder_idx < shape.encoders.size(); ++encoder_idx) {
        const EncoderShape &encoder = shape.encoders[encoder_idx];
        const EncoderParamOffsets &encoder_offsets = offsets.encoders[encoder_idx];
        SpcSlotInput input = encoder_input(encoder, workspace.inputs, encoder_idx);
        SpcSlotEncoderGrads encoder_grads{
            .w1 = grads + encoder_offsets.w1,
            .b1 = grads + encoder_offsets.b1,
            .gamma = grads + encoder_offsets.gamma,
            .beta = rms_norm(shape) ? nullptr : grads + encoder_offsets.beta,
            .w2 = grads + encoder_offsets.w2,
            .b2 = grads + encoder_offsets.b2,
        };
        const SpcSlotEncoderWeights &encoder_weights = weights.encoders[encoder_idx];
        uint16_t *grad_pooled = grad + encoder.concat_offset;
        int32_t block_count = 0, row_block_count = 0;
        device_stage(device, encoder.backward_stage_name.c_str());
        if (native_gradient && !policy.fp8.block_scaling && dense_second_layer_gradient(encoder)) {
            // cuBLAS reads these columns as they are: rounded in place, as the emulation's pass would have (the
            // kernels below round them again at load, which changes nothing)
            SPC_CUDA(spc_fp8_round_bf16_columns_with_amax(device.stream, grad_pooled, row_count, encoder.width,
                                                          shape.concat_width, fp8_gradient.format,
                                                          fp8_gradient.amax_bits));
        }
        SPC_CUDA(spc_slot_encoder_backward_main(device.stream, &encoder_weights, &input, row_count, grad_pooled,
                                                shape.concat_width, gradient_rounding, workspace.argmax[encoder_idx],
                                                &workspace.encoder_scratch, device.sm_count, &block_count));
        device_stage(device, encoder.backward_w2_stage_name.c_str());
        if (dense_second_layer_gradient(encoder)) {
            // One slot that is always valid wins the max-pool for every feature, so the second layer's weight
            // gradient is the plain product grad_pooled^T @ normed. cuBLAS computes it the way the reference does
            // for its dense ego and context encoders, at a tenth of the sparse W2 kernel's time. Such an encoder
            // stores bf16 values (encoder_stores_codes).
            const int width = encoder.width;
            SPC_CHECK(workspace.normed_codes[encoder_idx] == 0, "encoder {} stored codes", encoder.name);
            const uint16_t *normed = reinterpret_cast<const uint16_t *>(workspace.normed[encoder_idx]);
            gpu::linear_backward_weight_bf16_strided(device, normed, width, width, grad_pooled, shape.concat_width,
                                                     workspace.grad_weight, row_count);
            SPC_CUDA(spc_accumulate_bf16(device.stream, workspace.grad_weight, encoder_grads.w2,
                                         (int64_t) width * width));
        } else {
            SPC_CUDA(spc_slot_encoder_backward_w2(device.stream, &encoder_weights, &input, row_count, grad_pooled,
                                                  shape.concat_width, gradient_rounding, workspace.normed[encoder_idx],
                                                  workspace.argmax[encoder_idx], &workspace.encoder_scratch,
                                                  device.sm_count, &row_block_count));
        }
        device_stage(device, encoder.backward_reduce_stage_name.c_str());
        SPC_CUDA(spc_slot_encoder_backward_reduce(device.stream, &encoder_weights, &input, &workspace.encoder_scratch,
                                                  block_count, row_block_count, &encoder_grads));
    }
}

}  // namespace

void policy_backward(gpu::Device &device, Policy &policy, Network network, TrainWorkspace &workspace, int row_count) {
    const PolicyShape &shape = policy.shape;
    SPC_CHECK(row_count >= 1 && row_count <= workspace.row_capacity, "row_count {} exceeds the workspace capacity {}",
              row_count, workspace.row_capacity);
    SPC_CHECK(!shared_network(shape), "a shared network runs through policy_backward_shared");
    const NetworkWeights &weights = policy.weights[network_index(network)];
    const NetworkParamOffsets &offsets = policy.layout.networks[network_index(network)];
    const int hidden = shape.sizes.hidden_width;
    const int width = head_width(shape, network);
    const int out_width = head_output_width(shape, network);
    const int layer_count = shape.sizes.backbone_layer_count;
    float *grads = policy.grads;
    float *scratch = workspace.column_sum_scratch;

    // ---- head (float32): out = hidden @ W2^T + b2, hidden = relu(in @ W1^T + b1)
    if (fp32_heads(shape)) {
        device_stage(device, "backward head");
        gpu::linear_backward_weight_f32(device, workspace.head_hidden, width, out_width, workspace.grad_head_out,
                                   grads + offsets.head_w2, row_count);
        SPC_CUDA(spc_column_sum_f32(device.stream, workspace.grad_head_out, row_count, out_width, scratch,
                                    grads + offsets.head_b2));
        gpu::linear_backward_input_f32(device, policy.params + offsets.head_w2, width, out_width,
                                       workspace.grad_head_out, workspace.grad_head_hidden, row_count);
        SPC_CUDA(spc_relu_backward_f32(device.stream, workspace.grad_head_hidden, workspace.head_hidden,
                                       (int64_t) row_count * width));
        gpu::linear_backward_weight_f32(device, workspace.head_in, hidden, width, workspace.grad_head_hidden,
                                   grads + offsets.head_w1, row_count);
        SPC_CUDA(spc_column_sum_f32(device.stream, workspace.grad_head_hidden, row_count, width, scratch,
                                    grads + offsets.head_b1));
        gpu::linear_backward_input_f32(device, policy.params + offsets.head_w1, hidden, width,
                                       workspace.grad_head_hidden, workspace.grad_head_in, row_count);
    }

    // ---- trunk (bfloat16). The cast to float32 in front of the head rounds its gradient back to bf16.
    uint16_t *grad = workspace.grad_a;  // gradient of the current layer's output, then of its pre-activation
    uint16_t *grad_next = workspace.grad_b;
    if (relu_trunk(shape)) {
        if (fp32_heads(shape)) {
            // grad = the gradient in front of the last ReLU: the head's gradient where the trunk's output was positive
            device_stage(device, "backward trunk cast");
            SPC_CUDA(spc_relu_backward_from_f32(device.stream, workspace.grad_head_in,
                                                workspace.trunk_mask[layer_count], row_count, hidden, grad));
        } else {
            // the head's two layers like two trunk layers (head_backward_bf16): grad_next is its scratch, grad then
            // holds the gradient in front of the trunk's last ReLU, as with float32 heads
            head_backward_bf16(device, policy, network, workspace, head_buffers_bf16(workspace, false), grad_next, grad,
                               row_count);
        }
        grad = trunk_backward_relu(device, policy, network, workspace, grad, grad_next, row_count);
    } else {
        const bool fused_bias_sum = hidden % 8 == 0;
        for (int layer = layer_count - 1; layer >= 0; --layer) {
            const int in_width = trunk_input_width(shape, layer);
            // The GELU backward gives the gradient of the layer's pre-activation; its column sums are the bias
            // gradient. One pass does both when the width allows 16-byte pieces. The last layer's pass also casts the
            // head's float32 gradient to bf16.
            float *bias_grad = grads + offsets.trunk_bias[layer];
            device_stage(device, "backward trunk gelu");
            if (fused_bias_sum) {
                if (layer == layer_count - 1) {
                    SPC_CUDA(spc_gelu_backward_bias_from_f32(device.stream, workspace.grad_head_in,
                                                             workspace.trunk_pre[layer], grad, row_count, hidden, scratch,
                                                             bias_grad));
                } else {
                    SPC_CUDA(spc_gelu_backward_bias_bf16(device.stream, grad, workspace.trunk_pre[layer], grad, row_count,
                                                         hidden, scratch, bias_grad));
                }
            } else {
                if (layer == layer_count - 1) {
                    SPC_CUDA(spc_gelu_backward_from_f32(device.stream, workspace.grad_head_in, workspace.trunk_pre[layer],
                                                        grad, (int64_t) row_count * hidden));
                } else {
                    SPC_CUDA(spc_gelu_backward_bf16(device.stream, grad, workspace.trunk_pre[layer], grad,
                                                    (int64_t) row_count * hidden));
                }
                device_stage(device, "backward trunk bias sum");
                SPC_CUDA(spc_column_sum_bf16(device.stream, grad, row_count, hidden, scratch, bias_grad, 1));
            }
            device_stage(device, "backward trunk weight gemm");
            gpu::linear_backward_weight_bf16(device, workspace.trunk_in[layer], in_width, hidden, grad, workspace.grad_weight,
                                        row_count);
            SPC_CUDA(spc_accumulate_bf16(device.stream, workspace.grad_weight, grads + offsets.trunk_weight[layer],
                                         (int64_t) hidden * in_width));
            device_stage(device, "backward trunk input gemm");
            gpu::linear_backward_input_bf16(device, weights.trunk_weight[layer], in_width, hidden, grad, grad_next, row_count);
            std::swap(grad, grad_next);
        }
        // grad is now the gradient of gelu(concat); go through that GELU to get the gradient of the encoder outputs
        device_stage(device, "backward trunk gelu");
        SPC_CUDA(spc_gelu_backward_bf16(device.stream, grad, workspace.concat, grad,
                                        (int64_t) row_count * shape.concat_width));
    }

    encoders_backward(device, policy, network, workspace, grad, row_count);
    device_stage(device, "other");
}

void policy_backward_shared(gpu::Device &device, Policy &policy, TrainWorkspace &workspace, int row_count,
                            const GradientsFinal &gradients_final) {
    const PolicyShape &shape = policy.shape;
    SPC_CHECK(row_count >= 1 && row_count <= workspace.row_capacity, "row_count {} exceeds the workspace capacity {}",
              row_count, workspace.row_capacity);
    SPC_CHECK(shared_network(shape), "policy_backward_shared needs a shared network");
    // The trunk's output is one bf16 tensor with two consumers, so autograd adds the two heads' bf16 gradients
    // (torch.add: the float32 sum rounded to bf16) and the ReLU's backward then masks the sum; the heads' products
    // have masked each gradient already, which gives the same values.
    const int64_t count = (int64_t) row_count * shape.sizes.hidden_width;
    const int layer_count = shape.sizes.backbone_layer_count;
    // native FP8 trunk (per tensor): the sum goes straight into the top layer's gradient codes (at its scale of the
    // previous pass, written again only when the sum's largest magnitude says otherwise); no bf16 sum, no cast pass
    const bool sum_as_codes = relu_trunk(shape) && fp8_native_trunk(policy.fp8) && !fp8_block_scaling(policy.fp8);
    // NVFP4 trunk: the kernel that writes the sum's codes writes its NVFP4 codes beside them (the two operands of the
    // trunk's backward pass)
    const bool nvfp4_trunk = sum_as_codes && fp8_nvfp4_trunk(policy.fp8);
    SPC_CHECK(!nvfp4_trunk || shared_heads_side_by_side(shape), "the NVFP4 trunk is implemented for side-by-side heads");
    if (sum_as_codes) SPC_CUDA(cudaMemsetAsync(workspace.fp8_amax, 0, sizeof(uint32_t), device.stream));
    if (shared_heads_side_by_side(shape)) {
        // Both heads' gradients in front of their ReLUs side by side in grad_b ([rows][both head widths]: the
        // actor's columns, then the critic's), written by the output layers' kernels (head_backward_bf16 says why
        // those are kernels of their own). Then the first layers: their weight and bias gradients from one product
        // over both heads' columns (it reads the trunk's output once; rows 0 .. actor width - 1 of the result are
        // the actor's), and one kernel that computes both heads' masked products for the gradient of the trunk's
        // output, rounds each to bf16 and adds them (spc_bf16_linear_backward_input_masked_sum_strided: the bits of
        // two cuBLASLt products and spc_add_bf16, with one write of the result instead of two products' writes and
        // the sum's pass; grad_c holds the actor's product meanwhile).
        const int actor_width = head_width(shape, Network::actor), critic_width = head_width(shape, Network::critic);
        const int both = actor_width + critic_width, hidden = shape.sizes.hidden_width;
        const NetworkWeights &actor = policy.weights[network_index(Network::actor)];
        const NetworkWeights &critic = policy.weights[network_index(Network::critic)];
        uint16_t *actor_grad_hidden = workspace.grad_b;
        uint16_t *critic_grad_hidden = workspace.grad_b + actor_width;
        float *grads = policy.grads;
        for (Network network : {Network::actor, Network::critic}) {
            const NetworkWeights &weights = policy.weights[network_index(network)];
            const NetworkParamOffsets &offsets = policy.layout.networks[network_index(network)];
            const HeadBuffersBf16 head = head_buffers_bf16(workspace, network == Network::critic);
            device_stage(device, "backward head output layer");
            SPC_CUDA(spc_head_output_backward_bf16_strided(
                device.stream, head.hidden, both, weights.head_w2, head.grad_out, row_count, head_width(shape, network),
                head_output_width(shape, network), workspace.column_sum_scratch, grads + offsets.head_w2,
                grads + offsets.head_b2, network == Network::actor ? actor_grad_hidden : critic_grad_hidden, both));
        }
        device_stage(device, "backward head weight gemm");
        gpu::linear_backward_weight_bias_bf16(device, workspace.trunk_in[layer_count], hidden, both, workspace.grad_b,
                                              workspace.grad_weight, workspace.grad_bias, row_count);
        for (Network network : {Network::actor, Network::critic}) {
            const NetworkParamOffsets &offsets = policy.layout.networks[network_index(network)];
            const int first_row = network == Network::actor ? 0 : actor_width;
            const int width = head_width(shape, network);
            SPC_CUDA(spc_accumulate_bf16(device.stream, workspace.grad_weight + (int64_t) first_row * hidden,
                                         grads + offsets.head_w1, (int64_t) width * hidden));
            SPC_CUDA(spc_accumulate_bf16(device.stream, workspace.grad_bias + first_row, grads + offsets.head_b1, width));
        }
        device_stage(device, "backward head input gemm");
        if (nvfp4_trunk) {
            // the trunk's top gradient as its two operands: e5m2 codes at a scale that may stay (the weight gradient's)
            // and NVFP4 codes in buffer 0, rounded stochastically (the input gradient's)
            SPC_CUDA(spc_bf16_linear_backward_input_masked_sum_strided_slack_nvfp4(
                device.stream, actor_grad_hidden, actor.head_w1_transposed, actor_width, critic_grad_hidden,
                critic.head_w1_transposed, critic_width, both, workspace.trunk_mask[layer_count], hidden, row_count,
                workspace.grad_c, policy.fp8.gradient_format, workspace.grad_codes,
                workspace.grad_shifts + 2 * (layer_count - 1), workspace.fp8_amax, FP8_STICKY_GRADIENT_SLACK,
                workspace.nvfp4_codes[0], workspace.nvfp4_scales[0], workspace.nvfp4_grad_shifts + 2 * (layer_count - 1),
                nvfp4_rounding_seed(workspace)));
        } else {
            SPC_CUDA(spc_bf16_linear_backward_input_masked_sum_strided_slack(
                device.stream, actor_grad_hidden, actor.head_w1_transposed, actor_width, critic_grad_hidden,
                critic.head_w1_transposed, critic_width, both, workspace.trunk_mask[layer_count], hidden,
                row_count, workspace.grad_c, sum_as_codes ? nullptr : workspace.grad_a,
                sum_as_codes ? policy.fp8.gradient_format : 0, sum_as_codes ? workspace.grad_codes : nullptr,
                sum_as_codes ? workspace.grad_shifts + 2 * (layer_count - 1) : nullptr,
                sum_as_codes ? workspace.fp8_amax : nullptr,
                sum_as_codes && policy.fp8.sticky_gradient_scale ? FP8_STICKY_GRADIENT_SLACK : 0));
        }
    } else {
        // the actor's gradient of the trunk's output into grad_a, the critic's into grad_c (grad_b is the scratch of
        // both), then their sum
        head_backward_bf16(device, policy, Network::actor, workspace, head_buffers_bf16(workspace, false),
                           workspace.grad_b, workspace.grad_a, row_count);
        head_backward_bf16(device, policy, Network::critic, workspace, head_buffers_bf16(workspace, true),
                           workspace.grad_b, workspace.grad_c, row_count);
        device_stage(device, "backward trunk output sum");
        if (sum_as_codes) {
            SPC_CUDA(spc_add_bf16_to_codes(device.stream, workspace.grad_a, workspace.grad_c, count,
                                           policy.fp8.gradient_format, workspace.grad_codes,
                                           workspace.grad_shifts + 2 * (layer_count - 1), workspace.fp8_amax));
        } else {
            SPC_CUDA(spc_add_bf16(device.stream, workspace.grad_a, workspace.grad_c, workspace.grad_a, count));
        }
    }
    // one backward pass through the backbone, whose tensors are the actor's
    uint16_t *grad = trunk_backward_relu(device, policy, Network::actor, workspace, workspace.grad_a, workspace.grad_b,
                                         row_count, nullptr, sum_as_codes);
    if (gradients_final.call != nullptr) {
        // The heads' and the trunk's gradients are complete on the stream (trunk_backward_relu joins its side stream
        // at the end of every layer) and the encoders' pass touches only the encoders' tensors, which lie in front
        // of the trunk's in the parameter buffer (param_layout: encoders, trunk, actor head, critic head).
        const ParamLayout &layout = policy.layout;
        const NetworkParamOffsets &actor = layout.networks[network_index(Network::actor)];
        const int64_t trunk_begin = actor.trunk_weight.front();
        for (const EncoderParamOffsets &encoder : actor.encoders) SPC_CHECK(encoder.b2 < trunk_begin);
        SPC_CHECK(actor.head_w1 > trunk_begin && layout.networks[network_index(Network::critic)].end == layout.total_count);
        gradients_final.call(gradients_final.context, trunk_begin, layout.total_count);
    }
    encoders_backward(device, policy, Network::actor, workspace, grad, row_count);
    device_stage(device, "other");
}

}  // namespace spc
