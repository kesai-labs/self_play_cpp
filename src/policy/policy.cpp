#include "policy/policy.hpp"

#include "gpu/slot_encoder_layout.hpp"

#include <algorithm>

namespace spc {

namespace {

constexpr float ONE = 1.0f;
constexpr float ZERO = 0.0f;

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

// Widest bf16 activation row of the trunk.
int widest_feature_row(const PolicyShape &shape) { return std::max(shape.concat_width, shape.sizes.hidden_width); }

// ---- matrix products. Buffers are row-major [rows][width]; weights are PyTorch (out, in) row-major.
// cuBLAS is column-major, so a row-major [r][c] buffer is its c x r matrix: an activation matrix is passed as
// "width x rows" and a weight as "in x out".

// out[rows][out_width] += in[rows][in_width] @ weight^T     (out holds the bias beforehand)
void linear_forward_bf16(const gpu::Device &device, const uint16_t *weight, int in_width, int out_width,
                         const uint16_t *in, uint16_t *out, int rows) {
    SPC_CUBLAS(cublasGemmEx(device.cublas, CUBLAS_OP_T, CUBLAS_OP_N, out_width, rows, in_width, &ONE, weight,
                            CUDA_R_16BF, in_width, in, CUDA_R_16BF, in_width, &ONE, out, CUDA_R_16BF, out_width,
                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

void linear_forward_f32(const gpu::Device &device, const float *weight, int in_width, int out_width, const float *in,
                        float *out, int rows) {
    SPC_CUBLAS(cublasSgemm(device.cublas, CUBLAS_OP_T, CUBLAS_OP_N, out_width, rows, in_width, &ONE, weight, in_width,
                           in, in_width, &ONE, out, out_width));
}

// grad_in[rows][in_width] = grad_out[rows][out_width] @ weight
void linear_backward_input_bf16(const gpu::Device &device, const uint16_t *weight, int in_width, int out_width,
                                const uint16_t *grad_out, uint16_t *grad_in, int rows) {
    SPC_CUBLAS(cublasGemmEx(device.cublas, CUBLAS_OP_N, CUBLAS_OP_N, in_width, rows, out_width, &ONE, weight,
                            CUDA_R_16BF, in_width, grad_out, CUDA_R_16BF, out_width, &ZERO, grad_in, CUDA_R_16BF,
                            in_width, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

void linear_backward_input_f32(const gpu::Device &device, const float *weight, int in_width, int out_width,
                               const float *grad_out, float *grad_in, int rows) {
    SPC_CUBLAS(cublasSgemm(device.cublas, CUBLAS_OP_N, CUBLAS_OP_N, in_width, rows, out_width, &ONE, weight, in_width,
                           grad_out, out_width, &ZERO, grad_in, in_width));
}

// grad_weight[out_width][in_width] = grad_out^T @ in, rounded to bf16 (overwrites grad_weight)
void linear_backward_weight_bf16(const gpu::Device &device, const uint16_t *in, int in_width, int out_width,
                                 const uint16_t *grad_out, uint16_t *grad_weight, int rows) {
    SPC_CUBLAS(cublasGemmEx(device.cublas, CUBLAS_OP_N, CUBLAS_OP_T, in_width, out_width, rows, &ONE, in, CUDA_R_16BF,
                            in_width, grad_out, CUDA_R_16BF, out_width, &ZERO, grad_weight, CUDA_R_16BF, in_width,
                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

// grad_weight[out_width][in_width] += grad_out^T @ in
void linear_backward_weight_f32(const gpu::Device &device, const float *in, int in_width, int out_width,
                                const float *grad_out, float *grad_weight, int rows) {
    SPC_CUBLAS(cublasSgemm(device.cublas, CUBLAS_OP_N, CUBLAS_OP_T, in_width, out_width, rows, &ONE, in, in_width,
                           grad_out, out_width, &ONE, grad_weight, in_width));
}

SpcObsBlock obs_block_for_call(const EncoderShape &encoder, const PolicyShape &shape, const uint16_t *observation_rows,
                               const int32_t *row_index) {
    SpcObsBlock obs = encoder.obs;
    obs.rows = observation_rows;
    obs.row_index = row_index;
    obs.row_stride = shape.observation.row_float_count;
    return obs;
}

// The encoder's input inside the chunk that policy_prepare_chunk gathered.
SpcObsBlock obs_block_of_chunk(const EncoderShape &encoder, const PolicyShape &shape, const TrainWorkspace &workspace,
                               size_t encoder_idx) {
    SpcObsBlock obs = obs_block_for_call(encoder, shape, workspace.observations, nullptr);
    obs.counts = workspace.counts[encoder_idx];
    return obs;
}

// The float32 head shared by both passes: head_hidden = relu(head_in @ W1^T + b1), out = head_hidden @ W2^T + b2
void head_forward(const gpu::Device &device, const Policy &policy, Network network, const float *head_in,
                  float *head_hidden, float *out, int rows) {
    const PolicyShape &shape = policy.shape;
    const NetworkParamOffsets &offsets = policy.layout.networks[network_index(network)];
    const int hidden = shape.sizes.hidden_width;
    const int width = head_width(shape, network);
    const int out_width = head_output_width(shape, network);
    SPC_CUDA(spc_fill_rows_f32(device.stream, policy.params + offsets.head_b1, width, head_hidden, rows));
    linear_forward_f32(device, policy.params + offsets.head_w1, hidden, width, head_in, head_hidden, rows);
    SPC_CUDA(spc_relu_f32(device.stream, head_hidden, (int64_t) rows * width));
    SPC_CUDA(spc_fill_rows_f32(device.stream, policy.params + offsets.head_b2, out_width, out, rows));
    linear_forward_f32(device, policy.params + offsets.head_w2, width, out_width, head_hidden, out, rows);
}

}  // namespace

PolicyShape policy_shape(const PolicyObservationLayout &observation, const PolicySizes &sizes) {
    PolicyShape shape;
    shape.observation = observation;
    shape.sizes = sizes;

    const int ego_column = 0;
    const int context_column = ego_column + observation.ego_feature_count;
    const int partner_column = context_column + observation.context_feature_count;
    const int lane_column = partner_column + observation.partner_slot_count * observation.partner_feature_count;
    const int boundary_column = lane_column + observation.lane_slot_count * observation.lane_feature_count;
    const int traffic_column = boundary_column + observation.boundary_slot_count * observation.boundary_feature_count;
    const int count_column =
        traffic_column + observation.traffic_control_slot_count * observation.traffic_control_feature_count;
    SPC_CHECK(count_column + observation.valid_count_feature_count == observation.row_float_count,
              "observation blocks end at column {} but a row has {} values",
              count_column + observation.valid_count_feature_count, observation.row_float_count);
    SPC_CHECK(observation.valid_count_feature_count == 4, "expected four valid-count columns");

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
        encoder.concat_offset = shape.concat_width;
        encoder.obs = SpcObsBlock{
            .rows = nullptr,
            .row_index = nullptr,
            .counts = nullptr,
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
    // The trunk gradient is handed to the encoders in 16-byte pieces, and its rows must stay 4-byte aligned.
    SPC_CHECK(shape.concat_width % 8 == 0, "concatenated width {} must be a multiple of 8", shape.concat_width);
    return shape;
}

ParamLayout param_layout(const PolicyShape &shape) {
    ParamLayout layout;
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
        for (const EncoderShape &encoder : shape.encoders) {
            std::string prefix = backbone + encoder.name + ".";
            int64_t width = encoder.width, features = encoder.obs.feature_count;
            EncoderParamOffsets encoder_offsets;
            encoder_offsets.w1 = add(prefix + "0.weight", {width, features});
            encoder_offsets.b1 = add(prefix + "0.bias", {width});
            encoder_offsets.gamma = add(prefix + "1.weight", {width});
            encoder_offsets.beta = add(prefix + "1.bias", {width});
            encoder_offsets.w2 = add(prefix + "3.weight", {width, width});
            encoder_offsets.b2 = add(prefix + "3.bias", {width});
            offsets.encoders.push_back(encoder_offsets);
        }
        for (int layer = 0; layer < shape.sizes.backbone_layer_count; ++layer) {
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
        offsets.end = layout.total_count;
    }
    return layout;
}

PolicyFlops policy_matmul_flops_per_transition(const PolicyShape &shape) {
    constexpr double FLOPS_PER_MULTIPLY_ADD = 2.0;
    PolicyFlops flops;
    auto add_layer = [&](double rows_per_transition, double in_width, double out_width, bool reads_observations) {
        double layer_flops = FLOPS_PER_MULTIPLY_ADD * rows_per_transition * in_width * out_width;
        double weight_gradient_flops = layer_flops;
        // observations need no gradient, so an encoder's first layer only computes its weight gradient
        double input_gradient_flops = reads_observations ? 0.0 : layer_flops;
        flops.forward += layer_flops;
        flops.forward_and_backward += layer_flops + weight_gradient_flops + input_gradient_flops;
    };
    for (Network network : {Network::actor, Network::critic}) {
        for (const EncoderShape &encoder : shape.encoders) {
            // the reference counts the ego and context encoders as one row, like every non-slot layer
            double rows = encoder.obs.slot_count;
            add_layer(rows, encoder.obs.feature_count, encoder.width, true);
            add_layer(rows, encoder.width, encoder.width, false);
        }
        for (int layer = 0; layer < shape.sizes.backbone_layer_count; ++layer) {
            add_layer(1.0, trunk_input_width(shape, layer), shape.sizes.hidden_width, false);
        }
        add_layer(1.0, shape.sizes.hidden_width, head_width(shape, network), false);
        add_layer(1.0, head_width(shape, network), head_output_width(shape, network), false);
    }
    return flops;
}

void policy_create(gpu::Device &device, Policy &policy, const PolicyShape &shape) {
    policy.shape = shape;
    policy.layout = param_layout(shape);
    policy.params = gpu::device_alloc<float>(device, policy.layout.total_count, "policy.params");
    policy.grads = gpu::device_alloc<float>(device, policy.layout.total_count, "policy.grads");
    for (Network network : {Network::actor, Network::critic}) {
        NetworkWeights &weights = policy.weights[network_index(network)];
        const NetworkParamOffsets &offsets = policy.layout.networks[network_index(network)];
        std::string prefix = std::string("policy.") + network_prefix(network) + ".";
        for (size_t encoder_idx = 0; encoder_idx < shape.encoders.size(); ++encoder_idx) {
            const EncoderShape &encoder = shape.encoders[encoder_idx];
            const size_t width = encoder.width;
            std::string name = prefix + encoder.name + ".";
            NetworkWeights::EncoderBuffers buffers{
                .w1_padded = gpu::device_alloc<uint16_t>(device, width * encoder.feature_pad, name + "w1_padded"),
                .w2 = gpu::device_alloc<uint16_t>(device, width * width, name + "w2"),
                .w2_chunked = gpu::device_alloc<uint16_t>(device, width * width, name + "w2_chunked"),
                .b1 = gpu::device_alloc<float>(device, width, name + "b1"),
                .b2 = gpu::device_alloc<float>(device, width, name + "b2"),
            };
            weights.encoder_buffers.push_back(buffers);
            weights.encoders.push_back(SpcSlotEncoderWeights{
                .width = encoder.width,
                .feature_pad = encoder.feature_pad,
                .w1_padded = buffers.w1_padded,
                .b1 = buffers.b1,
                .gamma = policy.params + offsets.encoders[encoder_idx].gamma,  // LayerNorm stays float32
                .beta = policy.params + offsets.encoders[encoder_idx].beta,
                .w2 = buffers.w2,
                .w2_chunked = buffers.w2_chunked,
                .b2 = buffers.b2,
            });
        }
        for (int layer = 0; layer < shape.sizes.backbone_layer_count; ++layer) {
            size_t weight_count = (size_t) shape.sizes.hidden_width * trunk_input_width(shape, layer);
            std::string name = prefix + "trunk" + std::to_string(layer) + ".";
            weights.trunk_weight.push_back(gpu::device_alloc<uint16_t>(device, weight_count, name + "weight"));
            weights.trunk_bias.push_back(gpu::device_alloc<uint16_t>(device, shape.sizes.hidden_width, name + "bias"));
        }
    }
}

void policy_refresh_weights(gpu::Device &device, Policy &policy) {
    const PolicyShape &shape = policy.shape;
    for (Network network : {Network::actor, Network::critic}) {
        NetworkWeights &weights = policy.weights[network_index(network)];
        const NetworkParamOffsets &offsets = policy.layout.networks[network_index(network)];
        for (size_t encoder_idx = 0; encoder_idx < shape.encoders.size(); ++encoder_idx) {
            const EncoderShape &encoder = shape.encoders[encoder_idx];
            const EncoderParamOffsets &encoder_offsets = offsets.encoders[encoder_idx];
            const NetworkWeights::EncoderBuffers &buffers = weights.encoder_buffers[encoder_idx];
            SPC_CUDA(spc_pad_w1_bf16(device.stream, policy.params + encoder_offsets.w1, encoder.width,
                                     encoder.obs.feature_count, encoder.feature_pad, buffers.w1_padded));
            SPC_CUDA(spc_round_f32_to_bf16_values(device.stream, policy.params + encoder_offsets.b1, buffers.b1,
                                                  encoder.width));
            SPC_CUDA(spc_layout_w2_bf16(device.stream, policy.params + encoder_offsets.w2, encoder.width, buffers.w2,
                                        buffers.w2_chunked));
            SPC_CUDA(spc_round_f32_to_bf16_values(device.stream, policy.params + encoder_offsets.b2, buffers.b2,
                                                  encoder.width));
        }
        for (int layer = 0; layer < shape.sizes.backbone_layer_count; ++layer) {
            int64_t weight_count = (int64_t) shape.sizes.hidden_width * trunk_input_width(shape, layer);
            SPC_CUDA(spc_cast_f32_to_bf16(device.stream, policy.params + offsets.trunk_weight[layer],
                                          weights.trunk_weight[layer], weight_count));
            SPC_CUDA(spc_cast_f32_to_bf16(device.stream, policy.params + offsets.trunk_bias[layer],
                                          weights.trunk_bias[layer], shape.sizes.hidden_width));
        }
    }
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
    workspace.features_a = gpu::device_alloc<uint16_t>(device, rows * widest_feature_row(shape), "inference.features_a");
    workspace.features_b = gpu::device_alloc<uint16_t>(device, rows * widest_feature_row(shape), "inference.features_b");
    workspace.head_in = gpu::device_alloc<float>(device, rows * shape.sizes.hidden_width, "inference.head_in");
    workspace.head_hidden = gpu::device_alloc<float>(
        device, rows * std::max(shape.sizes.actor_head_width, shape.sizes.critic_head_width), "inference.head_hidden");
    workspace.logits = gpu::device_alloc<float>(device, rows * shape.sizes.action_count, "inference.logits");
    workspace.values = gpu::device_alloc<float>(device, rows, "inference.values");
}

void policy_forward_inference(gpu::Device &device, const Policy &policy, InferenceWorkspace &workspace,
                              const uint16_t *observation_rows, const int32_t *row_index, int row_count) {
    const PolicyShape &shape = policy.shape;
    SPC_CHECK(row_count >= 1 && row_count <= workspace.row_capacity, "row_count {} exceeds the workspace capacity {}",
              row_count, workspace.row_capacity);
    const int hidden = shape.sizes.hidden_width;
    for (Network network : {Network::actor, Network::critic}) {
        const NetworkWeights &weights = policy.weights[network_index(network)];
        uint16_t *current = workspace.features_a;  // [rows][concat], then [rows][hidden]
        uint16_t *next = workspace.features_b;
        for (size_t encoder_idx = 0; encoder_idx < shape.encoders.size(); ++encoder_idx) {
            const EncoderShape &encoder = shape.encoders[encoder_idx];
            SpcObsBlock obs = obs_block_for_call(encoder, shape, observation_rows, row_index);
            SPC_CUDA(spc_slot_encoder_forward(device.stream, &weights.encoders[encoder_idx], &obs, row_count,
                                              current + encoder.concat_offset, shape.concat_width, nullptr, nullptr));
        }
        SPC_CUDA(spc_gelu_bf16(device.stream, current, current, (int64_t) row_count * shape.concat_width));
        for (int layer = 0; layer < shape.sizes.backbone_layer_count; ++layer) {
            SPC_CUDA(spc_fill_rows_bf16(device.stream, weights.trunk_bias[layer], hidden, next, row_count));
            linear_forward_bf16(device, weights.trunk_weight[layer], trunk_input_width(shape, layer), hidden, current,
                                next, row_count);
            SPC_CUDA(spc_gelu_bf16(device.stream, next, next, (int64_t) row_count * hidden));
            std::swap(current, next);
        }
        SPC_CUDA(spc_cast_bf16_to_f32(device.stream, current, workspace.head_in, (int64_t) row_count * hidden));
        float *out = network == Network::actor ? workspace.logits : workspace.values;
        head_forward(device, policy, network, workspace.head_in, workspace.head_hidden, out, row_count);
    }
}

// ---- training

int64_t train_workspace_bytes_per_row(const PolicyShape &shape) {
    const int64_t hidden = shape.sizes.hidden_width;
    const int64_t head = std::max(shape.sizes.actor_head_width, shape.sizes.critic_head_width);
    const int64_t out = std::max(shape.sizes.action_count, 1);
    int64_t bytes = (int64_t) shape.observation.row_float_count * 2;  // the gathered observation rows
    for (const EncoderShape &encoder : shape.encoders) {
        bytes += (int64_t) encoder.obs.slot_count * encoder.width * 2 + encoder.width;  // normed, argmax
        if (encoder.obs.count_column >= 0) bytes += 4;                                  // counts
    }
    bytes += shape.concat_width * 2;                                   // concat
    for (int layer = 0; layer < shape.sizes.backbone_layer_count; ++layer) {
        bytes += trunk_input_width(shape, layer) * 2 + hidden * 2;     // trunk_in, trunk_pre
    }
    bytes += hidden * 2;                                               // trunk_out
    bytes += (hidden + head + out) * 4 * 2;                            // head activations and their gradients
    bytes += widest_feature_row(shape) * 2 * 2;                        // grad_a, grad_b
    return bytes;
}

void train_workspace_create(gpu::Device &device, TrainWorkspace &workspace, const PolicyShape &shape,
                            int row_capacity) {
    const size_t rows = row_capacity;
    const size_t hidden = shape.sizes.hidden_width;
    const size_t head = std::max(shape.sizes.actor_head_width, shape.sizes.critic_head_width);
    const size_t out = std::max(shape.sizes.action_count, 1);
    workspace.row_capacity = row_capacity;
    workspace.observations =
        gpu::device_alloc<uint16_t>(device, rows * shape.observation.row_float_count, "train.observations");
    int max_encoder_width = 0, max_feature_pad = 0, max_slot_count = 0;
    for (const EncoderShape &encoder : shape.encoders) {
        std::string name = "train." + encoder.name + ".";
        workspace.counts.push_back(encoder.obs.count_column >= 0
                                       ? gpu::device_alloc<int32_t>(device, rows, name + "counts")
                                       : nullptr);
        workspace.normed.push_back(gpu::device_alloc<uint16_t>(
            device, rows * encoder.obs.slot_count * encoder.width, name + "normed"));
        workspace.argmax.push_back(gpu::device_alloc<uint8_t>(device, rows * encoder.width, name + "argmax"));
        max_encoder_width = std::max(max_encoder_width, encoder.width);
        max_feature_pad = std::max(max_feature_pad, encoder.feature_pad);
        max_slot_count = std::max(max_slot_count, encoder.obs.slot_count);
    }
    workspace.concat = gpu::device_alloc<uint16_t>(device, rows * shape.concat_width, "train.concat");
    for (int layer = 0; layer < shape.sizes.backbone_layer_count; ++layer) {
        std::string name = "train.trunk" + std::to_string(layer) + ".";
        workspace.trunk_in.push_back(
            gpu::device_alloc<uint16_t>(device, rows * trunk_input_width(shape, layer), name + "in"));
        workspace.trunk_pre.push_back(gpu::device_alloc<uint16_t>(device, rows * hidden, name + "pre"));
    }
    workspace.trunk_out = gpu::device_alloc<uint16_t>(device, rows * hidden, "train.trunk_out");
    workspace.head_in = gpu::device_alloc<float>(device, rows * hidden, "train.head_in");
    workspace.head_hidden = gpu::device_alloc<float>(device, rows * head, "train.head_hidden");
    workspace.head_out = gpu::device_alloc<float>(device, rows * out, "train.head_out");
    workspace.grad_head_out = gpu::device_alloc<float>(device, rows * out, "train.grad_head_out");
    workspace.grad_head_hidden = gpu::device_alloc<float>(device, rows * head, "train.grad_head_hidden");
    workspace.grad_head_in = gpu::device_alloc<float>(device, rows * hidden, "train.grad_head_in");
    workspace.grad_a = gpu::device_alloc<uint16_t>(device, rows * widest_feature_row(shape), "train.grad_a");
    workspace.grad_b = gpu::device_alloc<uint16_t>(device, rows * widest_feature_row(shape), "train.grad_b");
    workspace.grad_weight = gpu::device_alloc<uint16_t>(device, hidden * widest_feature_row(shape), "train.grad_weight");
    size_t widest_column_sum = std::max({hidden, head, out});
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
}

void policy_prepare_chunk(gpu::Device &device, const Policy &policy, TrainWorkspace &workspace,
                          const uint16_t *observation_rows, const int32_t *row_index, int row_count) {
    const PolicyShape &shape = policy.shape;
    SPC_CHECK(row_count >= 1 && row_count <= workspace.row_capacity, "row_count {} exceeds the workspace capacity {}",
              row_count, workspace.row_capacity);
    const int row_floats = shape.observation.row_float_count;
    device_stage(device, "gather observations");
    if (row_index != nullptr) {
        SPC_CUDA(spc_gather_observation_rows(device.stream, observation_rows, row_index, row_count, row_floats,
                                             workspace.observations));
    } else {
        SPC_CUDA(cudaMemcpyAsync(workspace.observations, observation_rows,
                                 (size_t) row_count * row_floats * sizeof(uint16_t), cudaMemcpyDeviceToDevice,
                                 device.stream));
    }
    for (size_t encoder_idx = 0; encoder_idx < shape.encoders.size(); ++encoder_idx) {
        const SpcObsBlock &block = shape.encoders[encoder_idx].obs;
        if (workspace.counts[encoder_idx] == nullptr) continue;
        SPC_CUDA(spc_extract_slot_counts(device.stream, workspace.observations, row_count, row_floats,
                                         block.count_column, block.slot_count, workspace.counts[encoder_idx]));
    }
    device_stage(device, "other");
}

void policy_forward_train(gpu::Device &device, const Policy &policy, Network network, TrainWorkspace &workspace,
                          int row_count) {
    const PolicyShape &shape = policy.shape;
    SPC_CHECK(row_count >= 1 && row_count <= workspace.row_capacity, "row_count {} exceeds the workspace capacity {}",
              row_count, workspace.row_capacity);
    const NetworkWeights &weights = policy.weights[network_index(network)];
    const int hidden = shape.sizes.hidden_width;
    const int layer_count = shape.sizes.backbone_layer_count;

    for (size_t encoder_idx = 0; encoder_idx < shape.encoders.size(); ++encoder_idx) {
        const EncoderShape &encoder = shape.encoders[encoder_idx];
        device_stage(device, encoder.forward_stage_name.c_str());
        SpcObsBlock obs = obs_block_of_chunk(encoder, shape, workspace, encoder_idx);
        SPC_CUDA(spc_slot_encoder_forward(device.stream, &weights.encoders[encoder_idx], &obs, row_count,
                                          workspace.concat + encoder.concat_offset, shape.concat_width,
                                          workspace.normed[encoder_idx], workspace.argmax[encoder_idx]));
    }
    device_stage(device, "forward trunk gelu");
    SPC_CUDA(spc_gelu_bf16(device.stream, workspace.concat, workspace.trunk_in[0],
                           (int64_t) row_count * shape.concat_width));
    for (int layer = 0; layer < layer_count; ++layer) {
        uint16_t *pre = workspace.trunk_pre[layer];
        device_stage(device, "forward trunk bias fill");
        SPC_CUDA(spc_fill_rows_bf16(device.stream, weights.trunk_bias[layer], hidden, pre, row_count));
        device_stage(device, "forward trunk gemm");
        linear_forward_bf16(device, weights.trunk_weight[layer], trunk_input_width(shape, layer), hidden,
                            workspace.trunk_in[layer], pre, row_count);
        uint16_t *activated = layer + 1 < layer_count ? workspace.trunk_in[layer + 1] : workspace.trunk_out;
        device_stage(device, "forward trunk gelu");
        SPC_CUDA(spc_gelu_bf16(device.stream, pre, activated, (int64_t) row_count * hidden));
    }
    device_stage(device, "forward head");
    SPC_CUDA(spc_cast_bf16_to_f32(device.stream, workspace.trunk_out, workspace.head_in, (int64_t) row_count * hidden));
    head_forward(device, policy, network, workspace.head_in, workspace.head_hidden, workspace.head_out, row_count);
    device_stage(device, "other");
}

void policy_backward(gpu::Device &device, Policy &policy, Network network, TrainWorkspace &workspace, int row_count) {
    const PolicyShape &shape = policy.shape;
    SPC_CHECK(row_count >= 1 && row_count <= workspace.row_capacity, "row_count {} exceeds the workspace capacity {}",
              row_count, workspace.row_capacity);
    const NetworkWeights &weights = policy.weights[network_index(network)];
    const NetworkParamOffsets &offsets = policy.layout.networks[network_index(network)];
    const int hidden = shape.sizes.hidden_width;
    const int width = head_width(shape, network);
    const int out_width = head_output_width(shape, network);
    const int layer_count = shape.sizes.backbone_layer_count;
    float *grads = policy.grads;
    float *scratch = workspace.column_sum_scratch;

    // ---- head (float32): out = hidden @ W2^T + b2, hidden = relu(in @ W1^T + b1)
    device_stage(device, "backward head");
    linear_backward_weight_f32(device, workspace.head_hidden, width, out_width, workspace.grad_head_out,
                               grads + offsets.head_w2, row_count);
    SPC_CUDA(spc_column_sum_f32(device.stream, workspace.grad_head_out, row_count, out_width, scratch,
                                grads + offsets.head_b2));
    linear_backward_input_f32(device, policy.params + offsets.head_w2, width, out_width, workspace.grad_head_out,
                              workspace.grad_head_hidden, row_count);
    SPC_CUDA(spc_relu_backward_f32(device.stream, workspace.grad_head_hidden, workspace.head_hidden,
                                   (int64_t) row_count * width));
    linear_backward_weight_f32(device, workspace.head_in, hidden, width, workspace.grad_head_hidden,
                               grads + offsets.head_w1, row_count);
    SPC_CUDA(spc_column_sum_f32(device.stream, workspace.grad_head_hidden, row_count, width, scratch,
                                grads + offsets.head_b1));
    linear_backward_input_f32(device, policy.params + offsets.head_w1, hidden, width, workspace.grad_head_hidden,
                              workspace.grad_head_in, row_count);

    // ---- trunk (bfloat16). The cast to float32 in front of the head rounds its gradient back to bf16.
    uint16_t *grad = workspace.grad_a;  // gradient of the current layer's output, then of its pre-activation
    uint16_t *grad_next = workspace.grad_b;
    SPC_CUDA(spc_cast_f32_to_bf16(device.stream, workspace.grad_head_in, grad, (int64_t) row_count * hidden));
    for (int layer = layer_count - 1; layer >= 0; --layer) {
        const int in_width = trunk_input_width(shape, layer);
        device_stage(device, "backward trunk gelu");
        SPC_CUDA(spc_gelu_backward_bf16(device.stream, grad, workspace.trunk_pre[layer], grad,
                                        (int64_t) row_count * hidden));
        device_stage(device, "backward trunk weight gemm");
        linear_backward_weight_bf16(device, workspace.trunk_in[layer], in_width, hidden, grad, workspace.grad_weight,
                                    row_count);
        SPC_CUDA(spc_accumulate_bf16(device.stream, workspace.grad_weight, grads + offsets.trunk_weight[layer],
                                     (int64_t) hidden * in_width));
        device_stage(device, "backward trunk bias sum");
        SPC_CUDA(spc_column_sum_bf16(device.stream, grad, row_count, hidden, scratch,
                                     grads + offsets.trunk_bias[layer], 1));
        device_stage(device, "backward trunk input gemm");
        linear_backward_input_bf16(device, weights.trunk_weight[layer], in_width, hidden, grad, grad_next, row_count);
        std::swap(grad, grad_next);
    }
    // grad is now the gradient of gelu(concat); go through that GELU to get the gradient of the encoder outputs
    device_stage(device, "backward trunk gelu");
    SPC_CUDA(spc_gelu_backward_bf16(device.stream, grad, workspace.concat, grad,
                                    (int64_t) row_count * shape.concat_width));

    for (size_t encoder_idx = 0; encoder_idx < shape.encoders.size(); ++encoder_idx) {
        const EncoderShape &encoder = shape.encoders[encoder_idx];
        const EncoderParamOffsets &encoder_offsets = offsets.encoders[encoder_idx];
        SpcObsBlock obs = obs_block_of_chunk(encoder, shape, workspace, encoder_idx);
        SpcSlotEncoderGrads encoder_grads{
            .w1 = grads + encoder_offsets.w1,
            .b1 = grads + encoder_offsets.b1,
            .gamma = grads + encoder_offsets.gamma,
            .beta = grads + encoder_offsets.beta,
            .w2 = grads + encoder_offsets.w2,
            .b2 = grads + encoder_offsets.b2,
        };
        device_stage(device, encoder.backward_stage_name.c_str());
        SPC_CUDA(spc_slot_encoder_backward(device.stream, &weights.encoders[encoder_idx], &obs, row_count,
                                           grad + encoder.concat_offset, shape.concat_width,
                                           workspace.normed[encoder_idx], workspace.argmax[encoder_idx],
                                           &workspace.encoder_scratch, device.sm_count, &encoder_grads));
    }
    device_stage(device, "other");
}

}  // namespace spc
