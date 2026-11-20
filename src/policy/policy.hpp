// The Drive policy on the GPU: parameter layout, working copies of the weights, and the forward and backward
// passes of the actor and the critic network. Port of PufferDrive/opengigaflow/ocean/torch.py (Drive,
// DriveBackbone) with the numerics of its bf16-autocast path and the fused slot encoder kernels.
//
// One network (the actor and the critic have the same shape and separate weights):
//   observation row (f16) -> six encoders, each Linear -> LayerNorm -> ReLU -> Linear, slot encoders max-pooled over
//   their valid slots -> concatenation [ego, lane, boundary, partner, traffic control, context]
//   -> GELU -> (Linear -> GELU) x backbone_layer_count          bfloat16, f32 accumulation
//   -> cast to f32 -> Linear -> ReLU -> Linear                  float32 head: action logits or the value
//
// Rounding points (they mirror PyTorch autocast, so results can be compared with the reference tightly):
//   every bf16 activation is one rounding of a float32 result; LayerNorm computes in float32; gradients of bf16
//   tensors are bf16; gradients of bf16 weights are rounded to bf16 per backward call and then added to the
//   float32 gradient buffer.
//
// The ego and the context encoder run through the same fused kernels as the slot encoders, as one always-valid
// slot. The reference runs these two as dense PyTorch layers; the math is the same, the accumulation order of the
// two small matrix products differs.
#pragma once

#include "gpu/device.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace spc {

// Where the pieces of an observation row are (column order: ego, context, partners, lanes, boundaries, traffic
// controls, valid counts in the order lane, boundary, partner, traffic control). Same fields as the env module's
// ObservationLayout.
struct PolicyObservationLayout {
    int ego_feature_count = 11;
    int context_feature_count = 27;
    int partner_slot_count = 20, partner_feature_count = 11;
    int lane_slot_count = 35, lane_feature_count = 10;
    int boundary_slot_count = 30, boundary_feature_count = 6;
    int traffic_control_slot_count = 4, traffic_control_feature_count = 8;
    int traffic_control_type_count = 4, traffic_control_state_count = 5;
    int valid_count_feature_count = 4;
    int row_float_count = 824;
};

// Network sizes (the policy section of the config).
struct PolicySizes {
    int ego_width = 128, partner_width = 256, lane_width = 256, boundary_width = 256;
    int traffic_control_width = 128, context_width = 128;
    int hidden_width = 1024;
    int backbone_layer_count = 3;
    int actor_head_width = 256, critic_head_width = 256;
    int action_count = 12;
};

struct EncoderShape {
    std::string name;     // state_dict module name: "ego_encoder", "lane_encoder", ...
    int width = 0;        // D
    int feature_pad = 0;  // padded input features of the fused kernels
    int concat_offset = 0;  // first column of this encoder's output in the concatenated features
    std::string forward_stage_name, backward_stage_name;  // labels for gpu::device_stage profiling
    SpcObsBlock obs{};    // columns of this encoder's input; rows, row_index and row_stride are set per call
};

struct PolicyShape {
    PolicyObservationLayout observation;
    PolicySizes sizes;
    std::vector<EncoderShape> encoders;  // concatenation order
    int concat_width = 0;                // 1152 with the default config
};
PolicyShape policy_shape(const PolicyObservationLayout &observation, const PolicySizes &sizes);

enum class Network { actor = 0, critic = 1 };

// ---- parameters

// One named tensor of the PyTorch state_dict, as a range of the flat parameter buffer.
struct ParamTensor {
    std::string name;            // "actor_backbone.lane_encoder.0.weight", ...
    std::vector<int64_t> shape;  // PyTorch shape
    int64_t offset = 0;          // first element in the flat buffer
    int64_t element_count = 0;
};

struct EncoderParamOffsets {
    int64_t w1 = 0, b1 = 0, gamma = 0, beta = 0, w2 = 0, b2 = 0;
};

struct NetworkParamOffsets {
    std::vector<EncoderParamOffsets> encoders;  // same order as PolicyShape::encoders
    std::vector<int64_t> trunk_weight;          // [backbone_layer_count], each [hidden][in]
    std::vector<int64_t> trunk_bias;
    int64_t head_w1 = 0, head_b1 = 0, head_w2 = 0, head_b2 = 0;
    int64_t begin = 0, end = 0;                 // this network's contiguous range (gradient clipping group)
};

struct ParamLayout {
    std::vector<ParamTensor> tensors;   // flat-buffer order: all actor tensors, then all critic tensors
    std::array<NetworkParamOffsets, 2> networks;  // indexed by Network
    int64_t total_count = 0;
};
ParamLayout param_layout(const PolicyShape &shape);

// Matmul FLOPs of one observation row through actor and critic: forward, and forward + backward. Same counting
// rule as Drive.matmul_flops_per_transition in the reference (2 FLOPs per weight per slot row; an encoder's first
// layer has no input gradient), so MFU values are comparable.
struct PolicyFlops {
    double forward = 0.0;
    double forward_and_backward = 0.0;
};
PolicyFlops policy_matmul_flops_per_transition(const PolicyShape &shape);

// ---- device state

// Working copies of one network's weights in the formats the kernels and cuBLAS read.
struct NetworkWeights {
    std::vector<SpcSlotEncoderWeights> encoders;
    std::vector<uint16_t *> trunk_weight;  // bf16 [hidden][in], PyTorch (out, in) layout
    std::vector<uint16_t *> trunk_bias;    // bf16 [hidden]
    // slot encoder buffers that are written by policy_refresh_weights (the pointers above are const views)
    struct EncoderBuffers {
        uint16_t *w1_padded, *w2, *w2_chunked;
        float *b1, *b2;
    };
    std::vector<EncoderBuffers> encoder_buffers;
};

struct Policy {
    PolicyShape shape;
    ParamLayout layout;
    float *params = nullptr;  // device f32 [layout.total_count], the master weights
    float *grads = nullptr;   // device f32 [layout.total_count], accumulated by policy_backward
    std::array<NetworkWeights, 2> weights;  // indexed by Network
};

// Allocates the parameter buffers (zero-filled) and the working copies.
void policy_create(gpu::Device &device, Policy &policy, const PolicyShape &shape);
// Copies host parameters (flat-buffer order) to the device and refreshes the working copies.
void policy_upload_params(gpu::Device &device, Policy &policy, const std::vector<float> &host_params);
// Recomputes the working copies from the master weights; call after every change of policy.params.
void policy_refresh_weights(gpu::Device &device, Policy &policy);

// ---- inference (rollouts): no stored activations

struct InferenceWorkspace {
    int row_capacity = 0;
    uint16_t *features_a = nullptr;  // bf16 [rows][max(concat, hidden)]
    uint16_t *features_b = nullptr;
    float *head_in = nullptr;        // f32 [rows][hidden]
    float *head_hidden = nullptr;    // f32 [rows][head width]
    float *logits = nullptr;         // f32 [rows][action_count]  (output of the actor)
    float *values = nullptr;         // f32 [rows]                (output of the critic)
};
void inference_workspace_create(gpu::Device &device, InferenceWorkspace &workspace, const PolicyShape &shape,
                                int row_capacity);
// Runs both networks on row_count observation rows (row b is observation_rows[row_index ? row_index[b] : b]) and
// leaves the logits and values in the workspace.
void policy_forward_inference(gpu::Device &device, const Policy &policy, InferenceWorkspace &workspace,
                              const uint16_t *observation_rows, const int32_t *row_index, int row_count);

// ---- training: one network at a time, activations kept for the backward pass

struct TrainWorkspace {
    int row_capacity = 0;
    uint16_t *observations = nullptr;  // f16 [rows][row_float_count]: this chunk's observation rows, contiguous
    std::vector<int32_t *> counts;     // per encoder: [rows] valid-slot counts; null for the always-valid encoders
    std::vector<uint16_t *> normed;  // per encoder: bf16 [rows * slots][D]
    std::vector<uint8_t *> argmax;   // per encoder: [rows][D]
    uint16_t *concat = nullptr;             // bf16 [rows][concat], the encoder outputs before the first GELU
    std::vector<uint16_t *> trunk_in;       // per layer: bf16 [rows][in], the layer's input (after GELU)
    std::vector<uint16_t *> trunk_pre;      // per layer: bf16 [rows][hidden], before GELU
    uint16_t *trunk_out = nullptr;          // bf16 [rows][hidden], after the last GELU
    float *head_in = nullptr;               // f32 [rows][hidden]
    float *head_hidden = nullptr;           // f32 [rows][head width], after ReLU
    float *head_out = nullptr;              // f32 [rows][action_count] (actor) or [rows][1] (critic)
    float *grad_head_out = nullptr;         // f32, same shape as head_out: the loss gradient, set by the caller
    float *grad_head_hidden = nullptr;      // f32 [rows][head width]
    float *grad_head_in = nullptr;          // f32 [rows][hidden]
    uint16_t *grad_a = nullptr;             // bf16 [rows][max(concat, hidden)]
    uint16_t *grad_b = nullptr;
    uint16_t *grad_weight = nullptr;        // bf16 [hidden][max(concat, hidden)]: one layer's weight gradient
    float *column_sum_scratch = nullptr;    // f32 scratch of the bias gradients
    SpcSlotEncoderScratch encoder_scratch{};
};
void train_workspace_create(gpu::Device &device, TrainWorkspace &workspace, const PolicyShape &shape,
                            int row_capacity);
// Bytes of device memory a TrainWorkspace needs per row (to size row_capacity from free memory).
int64_t train_workspace_bytes_per_row(const PolicyShape &shape);

// Copies the chunk's observation rows (row b is observation_rows[row_index ? row_index[b] : b]) into the workspace
// and extracts their valid-slot counts. The forward and backward passes of both networks then read sequential
// memory; following row_index inside the kernels costs the backward pass about a third of its speed.
void policy_prepare_chunk(gpu::Device &device, const Policy &policy, TrainWorkspace &workspace,
                          const uint16_t *observation_rows, const int32_t *row_index, int row_count);
// Forward pass of one network on the prepared chunk; leaves the head output in workspace.head_out.
void policy_forward_train(gpu::Device &device, const Policy &policy, Network network, TrainWorkspace &workspace,
                          int row_count);
// Backward pass for the preceding policy_forward_train call of the same network. Reads workspace.grad_head_out
// and adds this network's parameter gradients to policy.grads.
void policy_backward(gpu::Device &device, Policy &policy, Network network, TrainWorkspace &workspace, int row_count);

}  // namespace spc
