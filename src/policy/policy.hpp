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
//
// The second network design (PolicyDesign; the user's ablation of 2026-11-21, built because it is faster on the
// GPU: on an RTX PRO 6000 an update step takes 187.9 ms instead of 214.0 ms and a rollout's forward pass 4.53 ms
// instead of 5.03 ms; the ReLU trunk alone gives 202.9 ms, RMSNorm alone 199.5 ms). Whether it trains as well is
// what its ablation run is for. Its two parts can be chosen separately:
//   trunk_activation relu   ReLU instead of GELU in the trunk (the reference's policy.backbone_activation: relu).
//                           The activation then costs no pass over the activations: the first ReLU is the last
//                           store of the encoder kernels, the others are epilogues of the matrix products, and the
//                           backward pass masks inside the input-gradient products, which read ReLU bit masks
//                           (one bit per value). The encoder kernels write the first mask, the cast in front of
//                           the float32 head the last; a hidden layer's takes one pass over its activation.
//   encoder_norm rms_norm   torch.nn.RMSNorm(width, eps 1e-5) instead of nn.LayerNorm in the encoders: no mean,
//                           no bias (the parameter "<encoder>.1.bias" does not exist). Not in the reference.
//
// bf16 heads (PolicyDesign::fp32_heads == false, the reference's policy.fp32_heads: false; the user's ablation of
// 2026-11-21 for the highest SPS and MFU, on top of the second design). The head is then two more bf16 products
// behind the trunk, as PyTorch computes it under autocast:
//   -> Linear -> ReLU -> Linear in bfloat16 -> cast to f32       logits or the value, rounded to bf16
// and the loss gradient of the head's output is rounded to bf16 on its way back. No float32 product and no cast of
// the trunk's output is left. Implemented for the ReLU trunk only: the head's ReLU and the trunk's last ReLU run
// inside the products like the trunk's other ReLUs (policy_forward_train, policy_backward). On an RTX PRO 6000 an
// update step of the second design then takes 169.8 ms instead of 188.3 ms (MFU 55.6 %) and a rollout's forward
// pass of 32,768 rows 4.22 ms instead of 4.54 ms.
//
// Shared network (PolicyDesign::shared_network, extensions.shared_network; the user's ablation of 2026-11-22). The
// reference had it as policy.shared_network until its commit cda8d310 removed the option (read
// pufferlib/ocean/torch.py at 73ffdcbb): the critic has no backbone of its own, both heads read the output of the
// actor's backbone:
//   observation row -> six encoders -> trunk (one copy)  -> actor head  -> action logits
//                                                        -> critic head -> the value
// One backbone pass per transition instead of two, in the rollout and in the update: 51.4 % of the matmul FLOPs
// with the default sizes. The parameters are the tensors "actor_backbone.*", "actor_head.*" and "critic_head.*";
// there is no "critic_backbone.*" (in PyTorch's state_dict those keys exist and hold the same tensors). In the
// backward pass each head gives a bf16 gradient of the trunk's output; the two are added in bf16, as autograd adds
// the gradients of a tensor with two consumers, and one backward pass runs through the backbone. The gradient
// clipping groups are the backbone with the actor head, and the critic head alone, as the reference's trainer
// formed them by name ("critic" in the parameter's name). Implemented for the ReLU trunk with bf16 heads only
// (policy_shape checks it), with either encoder norm.
//
// Value-head-only inputs (PolicyObservationLayout::critic_feature_count; ours, for env.reward_mode carl, after CaRL's
// value measurements, arXiv 2504.17838 appendix B.3, and for env.human_pose_reward): a few observation columns behind
// the valid counts that only the critic head reads, the state of the reward that the actor must not see
// (sim/drive/drive.h write_carl_critic_obs, write_human_pose_critic_obs). The critic head's first layer then computes
// relu(trunk_out @ W1^T + b1 + inputs @ Wc^T):
// the product with W1 and the bias as before (without the fused ReLU), then one kernel adds the inputs' product with
// Wc ("critic_head.value_inputs.weight", [head width][critic_input_pad], zero at the start) and applies the ReLU
// (spc_add_inputs_product_relu_bf16). The backward pass adds Wc's gradient, the product of the head's hidden
// gradient and the inputs; the inputs get none. Implemented for the shared network, whose heads then compute one
// after the other instead of side by side (shared_heads_side_by_side), which reads the trunk's output once more.
//
// FP8 emulation (Policy::fp8, extensions.fp8_emulation; the user's experiment of 2026-11-23, PLAN.md section 10):
// what the passes would compute if the backbone's matrix products read 8-bit float operands, on the bf16 products
// that exist (gpu_api.h, "FP8 emulation", says why that gives the same bits). The operands of these products are
// rounded to FP8 values at power-of-two scales; everything else is as without it:
//   weights      the trunk's weights and the encoders' second-layer weights, e4m3, when the working copies are
//                refreshed (the master weights stay float32); scale from the tensor's largest magnitude
//   activations  every trunk layer's input (the first is the encoders' pooled output), e4m3, in place once its
//                ReLU mask is written; scale from the largest magnitude of the rows of the pass. The encoders'
//                second-layer input inside the forward kernel, e4m3 at a fixed scale
//                (SpcSlotEncoderWeights::fp8_normed)
//   gradients    with Fp8Emulation::all: every trunk layer's output gradient and the gradient of the encoders'
//                pooled values, in place in front of the products that read them, in Fp8Options::gradient_format
// Not rounded: the encoders' first layer (its inputs are raw observations), the norms, the two heads (the trunk's
// output, which they read, stays bf16), biases, weight gradients, the optimizer. The backward pass treats a rounding
// as the identity. The rollout's forward pass rounds like the training pass, so the policy that collected the data
// and the policy of the update are one function; a row's result depends on the other rows of its pass only
// through the scale, which moves where small values lose bits, not how the others are rounded.
// Implemented for the ReLU trunk with bf16 heads (policy_set_fp8 checks it), shared or not, either encoder norm.
#pragma once

#include "gpu/device.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace spc {

// Where the pieces of an observation row are (column order: ego, context, partners, lanes, boundaries, traffic
// controls, valid counts in the order lane, boundary, partner, traffic control, and the value head's own columns).
// Same fields as the env module's ObservationLayout.
struct PolicyObservationLayout {
    int ego_feature_count = 11;
    int context_feature_count = 27;
    int partner_slot_count = 20, partner_feature_count = 11;
    int lane_slot_count = 35, lane_feature_count = 10;
    int boundary_slot_count = 30, boundary_feature_count = 6;
    int traffic_control_slot_count = 4, traffic_control_feature_count = 8;
    int traffic_control_type_count = 4, traffic_control_state_count = 5;
    int valid_count_feature_count = 4;
    // the value head's own inputs at the end of the row (env.reward_mode carl: the CaRL reward's state;
    // env.human_pose_reward: the logged human's pose; neither for the actor to see; file comment, "Value-head-only
    // inputs"); 0: none
    int critic_feature_count = 0;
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

// The choices that make a network design (see the file comment). The default is the reference's released design.
enum class TrunkActivation { gelu, relu };
enum class EncoderNorm { layer_norm, rms_norm };
struct PolicyDesign {
    TrunkActivation trunk_activation = TrunkActivation::gelu;
    EncoderNorm encoder_norm = EncoderNorm::layer_norm;
    // false: the heads compute in bfloat16 like the trunk (file comment, "bf16 heads"). The parameters are the same
    // tensors either way. Needs trunk_activation relu (policy_shape checks it).
    bool fp32_heads = true;
    // true: one backbone for actor and critic (file comment, "Shared network"). Needs trunk_activation relu and
    // fp32_heads false (policy_shape checks it).
    bool shared_network = false;
};

// FP8 emulation (file comment). Not part of PolicyDesign: it changes what the passes compute, not which tensors the
// policy has, and a model trained with it loads without it.
enum class Fp8Emulation {
    disabled,  // bf16 products, as in the reference
    forward,   // weights and activations are rounded to e4m3; gradients stay bf16
    all,       // gradients too
};
struct Fp8Options {
    Fp8Emulation emulation = Fp8Emulation::disabled;
    int gradient_format = SPC_FP8_E5M2;  // SPC_FP8_E4M3 or SPC_FP8_E5M2 (gpu_api.h); read with Fp8Emulation::all
    // Native FP8 (extensions.fp8_kernels: native; gpu_api.h, "Native FP8"): the products that have an FP8 kernel
    // run on the FP8 tensor cores with the same numbers, the others stay emulated. Needs an emulation mode. So far:
    // the encoders' second-layer product in the forward kernel (SpcSlotEncoderWeights::fp8_normed 2), and with
    // Fp8Emulation::all the trunk's three products (fp8_native_trunk): the layers' inputs and the gradients are
    // then kept as FP8 codes beside their bf16 tensors instead of being rounded in place.
    bool native = false;
    // Per-block scaling (extensions.fp8_scaling: block; gpu_api.h, "Per-block scaling"): every native product reads
    // its operands in blocks of 32 values along the summed dimension, each block with its own scale (MXFP8), instead of
    // one scale per tensor. Other numbers than the emulation's. Needs native with Fp8Emulation::all.
    bool block_scaling = false;
    // Gradient scales that may stay (extensions.fp8_scaling: tensor_sticky; gpu_api.h,
    // spc_fp8_linear_backward_input_masked_codes_slack): the trunk's inner gradients and the gradient of its output
    // keep the scale of the pass before while it is at most two binades larger than their largest magnitude asks
    // for, instead of computing their product again whenever that magnitude crosses a power of two. Per-tensor
    // scales otherwise. Other numbers than the emulation's. Read by the native trunk's backward pass only (native
    // with Fp8Emulation::all); the trainer sets it there by default (ppo/policy_config.hpp, trainer_fp8_options).
    bool sticky_gradient_scale = false;
    // NVFP4 trunk (extensions.fp8_scaling: nvfp4; gpu_api.h, "NVFP4"): the trunk's forward products and input
    // gradients read 4-bit operands: e2m1 values with a ue4m3 scale per block of 16 along the summed dimension and a
    // power-of-two scale per tensor. Activations and weights are rounded to nearest even, the weights in tiles of
    // 16 x 16 so that both products read the same rounded weight; the gradients are rounded stochastically (NVIDIA's
    // recipe, arXiv 2509.25149). The weight gradients stay FP8 products of the e4m3 inputs and e5m2 gradients (the
    // kernels that write a tensor's NVFP4 codes write its FP8 codes beside them, the gradients' at a scale that may
    // stay, as with sticky_gradient_scale), and the encoders and the heads compute as without it.
    // Other numbers than the emulation's. Needs native with Fp8Emulation::all, a shared network, and a hidden width
    // and a concatenated encoder width that are multiples of 128 (the products' k steps are 64 values).
    bool nvfp4_trunk = false;
};
// scale_slack of the gradient products with sticky_gradient_scale: a kept scale is 0 to 2 binades above the tensor's,
// a new one 1 above
inline constexpr int FP8_STICKY_GRADIENT_SLACK = 2;
// The trunk's products run natively: native with Fp8Emulation::all. ("forward" keeps an emulated trunk: its backward
// pass reads the rounded inputs as bf16, which the native forward pass does not write.)
bool fp8_native_trunk(const Fp8Options &fp8);
const char *fp8_emulation_name(Fp8Emulation emulation);  // "disabled" / "forward" / "all"
const char *fp8_format_name(int format);                 // "e4m3" / "e5m2"

struct EncoderShape {
    std::string name;     // state_dict module name: "ego_encoder", "lane_encoder", ...
    int width = 0;        // D
    int feature_pad = 0;  // padded input features of the fused kernels
    int concat_offset = 0;  // first column of this encoder's output in the concatenated features
    // labels for gpu::device_stage profiling; the backward pass has three phases (main kernel, second-layer weight
    // gradient kernel, reduction of the per-block partial sums)
    std::string forward_stage_name, backward_stage_name, backward_w2_stage_name, backward_reduce_stage_name;
    SpcObsBlock obs{};    // columns of this encoder's input; rows, row_index and row_stride are set per call
};

struct PolicyShape {
    PolicyObservationLayout observation;
    PolicySizes sizes;
    PolicyDesign design;
    std::vector<EncoderShape> encoders;  // concatenation order
    int concat_width = 0;                // 1152 with the default config
    // the value head's own inputs (observation.critic_feature_count): their first column, and the width of their bf16
    // copy, padded with zeros to a multiple of 8 for the tensor cores (0 without them)
    int critic_input_column = 0;
    int critic_input_pad = 0;
};
PolicyShape policy_shape(const PolicyObservationLayout &observation, const PolicySizes &sizes,
                         const PolicyDesign &design = {});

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
    int64_t w1 = 0, b1 = 0, gamma = 0, w2 = 0, b2 = 0;
    int64_t beta = -1;  // -1 with EncoderNorm::rms_norm, which has no bias
};

struct NetworkParamOffsets {
    std::vector<EncoderParamOffsets> encoders;  // same order as PolicyShape::encoders
    std::vector<int64_t> trunk_weight;          // [backbone_layer_count], each [hidden][in]
    std::vector<int64_t> trunk_bias;
    int64_t head_w1 = 0, head_b1 = 0, head_w2 = 0, head_b2 = 0;
    // the critic head's weight of the value head's own inputs, [head width][critic_input_pad] (its padding columns
    // stay 0); -1 for the actor and without such inputs
    int64_t head_wc = -1;
    // This network's contiguous range, its gradient clipping group. With a shared network the critic's encoder and
    // trunk offsets are the actor's (the same tensors), the actor's range is the backbone and the actor head, and
    // the critic's range is the critic head.
    int64_t begin = 0, end = 0;
};

struct ParamLayout {
    // flat-buffer order: all actor tensors, then all critic tensors (with a shared network: the backbone, the actor
    // head, the critic head)
    std::vector<ParamTensor> tensors;
    std::array<NetworkParamOffsets, 2> networks;  // indexed by Network
    int64_t total_count = 0;
    PolicyDesign design;  // the design these parameters belong to (checkpoints record it and check it on loading)
};
ParamLayout param_layout(const PolicyShape &shape);

// The weight matrices of the hidden layers: the layers that map the network's own activations to activations, the
// encoders' second layers, the trunk's layers and the heads' first layers. Not among them: the encoders' first layers
// (they read the observations), the heads' output layers (the logits, the value), biases and the norms' weights. These
// are the matrices Muon steps (ppo/ppo_update.hpp; the trainer's optimizer), as frontier LLM trainings keep their
// embedding, output layer and vectors on AdamW. In flat-buffer order; a shared network's backbone once.
struct HiddenMatrix {
    std::string name;    // its tensor's state_dict name
    int64_t offset = 0;  // first element in the flat buffer
    int rows = 0, cols = 0;  // PyTorch's shape [out][in]
};
std::vector<HiddenMatrix> policy_hidden_matrices(const ParamLayout &layout);

// Names of the design choices as checkpoints and golden files store them: "gelu" / "relu", "layer_norm" / "rms_norm",
// "float32" / "bfloat16", "true" / "false".
const char *trunk_activation_name(TrunkActivation activation);
const char *encoder_norm_name(EncoderNorm norm);
const char *head_precision_name(bool fp32_heads);
const char *shared_network_name(bool shared_network);  // "true" / "false"

// Matmul FLOPs of one observation row through actor and critic: forward, and forward + backward. This is the MFU's
// numerator (trainer_flop_window, ppo/trainer.hpp): the products the model's architecture requires, 2 FLOPs per
// multiply-add, which is how MFU is defined (Chowdhery et al. 2022, arXiv 2204.02311, section 4.1: the theoretical
// maximum "only accounts for the required operations to compute the forward+backward passes"). The user confirmed
// this count on 2026-12-04 (AGENTS.md, section 11). The reference counts every slot, and both gradients behind the
// max over the slots as dense products (opengigaflow/ocean/torch.py, matmul_flops_per_transition): 57.66 M FLOPs per
// trained transition of the full runs' network where this count has 35.97 M. The rule:
//   - A dense layer counts its product forward, and backward a weight gradient and an input gradient of the same
//     size (the paper's 6N). An encoder's first layer reads the observation: no input gradient.
//   - An encoder's layers run once per valid slot: with slot_stats each encoder's observed mean number of valid
//     slots, without it every slot.
//   - An encoder's second layer feeds the max over the slots, which passes each output channel's gradient to the one
//     slot that won it: at most D of a row's slot_count * D gradient values are not zero, whatever the data. So its
//     input gradient and its weight gradient are 2 * D * D FLOPs each per row that has a valid slot (slot_stats:
//     the observed share of such rows), not 2 * slot_count * D * D. A kernel that multiplies the zeros too (the
//     input gradient's dense product over every slot) gets no FLOPs for them.
//   - forward_fp8 / forward_and_backward_fp8 (and *_fp4 for NVFP4 trunks) are the parts that run as FP8 / FP4
//     tensor-core products and count against that format's peak; everything else counts against the bf16 peak.
//     policy_matmul_flops_per_transition (policy.cpp) names each product's kernel.
struct PolicyFlops {
    double forward = 0.0;
    double forward_and_backward = 0.0;
    double forward_fp8 = 0.0;
    double forward_and_backward_fp8 = 0.0;
    // the parts that an NVFP4 trunk computes with FP4 products (its forward products and input gradients): not in the
    // FP8 parts, and counted against the FP4 peak
    double forward_fp4 = 0.0;
    double forward_and_backward_fp4 = 0.0;
};
// Per-encoder valid-slot sums accumulated over host float16 observations for exact MFU accounting.
struct PolicySlotStats {
    std::array<double, SPC_PREPARE_MAX_ENCODERS> valid_slot_sum{};
    std::array<double, SPC_PREPARE_MAX_ENCODERS> nonempty_row_sum{};
    int64_t row_count = 0;
};
void policy_accumulate_slot_stats(const PolicyShape &shape, const uint16_t *observations, const int32_t *row_index,
                                  int64_t row_count, PolicySlotStats &stats);
void policy_add_slot_stats(PolicySlotStats &dst, const PolicySlotStats &src);
// fp8: the options the policy runs with (Policy::fp8); slot_stats: optional observed valid-slot counts.
PolicyFlops policy_matmul_flops_per_transition(const PolicyShape &shape, const Fp8Options &fp8 = {},
                                               const PolicySlotStats *slot_stats = nullptr);

// ---- device state

// Working copies of one network's weights in the formats the kernels and cuBLAS read. With a shared network the
// critic's entry holds its head only (encoders and trunk stay empty: both heads read the actor's backbone).
struct NetworkWeights {
    std::vector<SpcSlotEncoderWeights> encoders;
    std::vector<uint16_t *> trunk_weight;  // bf16 [hidden][in], PyTorch (out, in) layout
    std::vector<uint16_t *> trunk_bias;    // bf16 [hidden]
    // native FP8 trunk (fp8_native_trunk): each layer's weight as e4m3 codes in its layout ([hidden][in]) and
    // transposed ([in][hidden], for the input gradient), and their shift; cast at every refresh from the unrounded
    // working copy, so code value * 2^shift is the emulation's rounded weight
    std::vector<uint8_t *> trunk_weight_codes, trunk_weight_codes_transposed;
    std::vector<int32_t *> trunk_weight_shift;
    // per-block scaling (Fp8Options::block_scaling): the codes above by blocks, with these scales (gpu_api.h, "Per-block
    // scaling"): the weight [hidden][in] by rows [hidden][stride(in)], its transposed copy by rows [in][stride(hidden)]
    std::vector<uint8_t *> trunk_weight_scales, trunk_weight_transposed_scales;
    // NVFP4 trunk (Fp8Options::nvfp4_trunk): each layer's weight as packed e2m1 codes in tiles of 16 x 16 with one
    // scale each, by rows ([hidden][in / 2], scales [hidden][in / 16]) and transposed ([in][hidden / 2], scales
    // [in][hidden / 16]), and the tensor's shift; written at every refresh from the unrounded working copy
    // (spc_nvfp4_quantize_weight), so both products read the same rounded weight
    std::vector<uint8_t *> trunk_weight_nvfp4_codes, trunk_weight_nvfp4_scales;
    std::vector<uint8_t *> trunk_weight_nvfp4_codes_transposed, trunk_weight_nvfp4_scales_transposed;
    std::vector<int32_t *> trunk_weight_nvfp4_shift;
    // The head's first weight as three bf16 pieces whose sum is the float32 weight (high, middle, low; each
    // [head width][hidden]), for Policy::inference_head_on_tensor_cores. Null with bf16 heads.
    std::array<uint16_t *, 3> head_w1_pieces = {nullptr, nullptr, nullptr};
    // bf16 copies of the head's weights and biases, PyTorch (out, in) layout, for PolicyDesign::fp32_heads == false
    // (null otherwise): head_w1 [head width][hidden], head_b1 [head width], head_w2 [outputs][head width],
    // head_b2 [outputs]. Shared network whose heads compute side by side (policy.cpp shared_heads_side_by_side): the
    // critic's head_w1 and head_b1 lie right behind the actor's in the actor's buffers, so the actor's pointers are
    // also the weight [actor + critic head width][hidden] and the bias of the one product that computes both heads'
    // first layers.
    uint16_t *head_w1 = nullptr, *head_b1 = nullptr, *head_w2 = nullptr, *head_b2 = nullptr;
    // shared network whose heads compute side by side (null otherwise): head_w1 transposed, [hidden][head width],
    // for the kernel that gives both heads' gradient of the trunk's output
    uint16_t *head_w1_transposed = nullptr;
    // bf16 copy of NetworkParamOffsets::head_wc (null where that is -1)
    uint16_t *head_wc = nullptr;
    // slot encoder buffers that are written by policy_refresh_weights (the pointers above are const views)
    struct EncoderBuffers {
        uint16_t *w1_padded, *w2, *w2_chunked;
        float *b1, *b2;
        uint8_t *w2_fp8_chunked;  // native FP8: w2_chunked's e4m3 codes, cast at every refresh
        int32_t *w2_fp8_shift;    // [1], their scale
        uint8_t *w2t_fp8_chunked; // native FP8 gradients (fp8_native_trunk): the same codes for the backward kernel
        // per-block scaling: the block scales of the two code copies (SpcSlotEncoderWeights::w2_mx_scales and
        // w2t_mx_scales, [D][stride(D)])
        uint8_t *w2_mx_scales, *w2t_mx_scales;
    };
    std::vector<EncoderBuffers> encoder_buffers;
};

struct Policy {
    PolicyShape shape;
    ParamLayout layout;
    float *params = nullptr;  // device f32 [layout.total_count], the master weights
    float *grads = nullptr;   // device f32 [layout.total_count], accumulated by policy_backward
    std::array<NetworkWeights, 2> weights;  // indexed by Network
    // policy_forward_inference computes the first layer of the float32 heads as three bf16 tensor-core products
    // (gpu/linear.hpp linear_forward_relu_bf16x3) instead of one float32 product. The trunk's output is bf16 and
    // the float32 weight is split exactly, so logits and values are the same up to the order of float32
    // additions (about 1e-6 relative), no longer bit-identical to PyTorch's. false (the default of this struct,
    // which the PyTorch parity tests use): the float32 product, as in the reference and in policy_forward_train.
    // The trainer sets it from runtime.inference_head_on_tensor_cores. Without effect with bf16 heads, which are
    // tensor-core products anyway.
    bool inference_head_on_tensor_cores = false;
    // FP8 emulation (file comment); set by policy_set_fp8 only, which also tells the encoder kernels and rounds the
    // working copies.
    Fp8Options fp8;
    uint32_t *fp8_amax = nullptr;  // device u32 [1]: scratch of spc_fp8_round_bf16 for the weights
    // per-block scaling: two scratch buffers of codes for the weights' refresh (the widest weight's bytes each)
    uint8_t *mx_scratch[2] = {nullptr, nullptr};
    // precomputed bitmask of encoders dispatched to the side stream during shared-network inference
    uint32_t inference_side_encoders = 0u;
};

// Allocates the parameter buffers (zero-filled) and the working copies.
void policy_create(gpu::Device &device, Policy &policy, const PolicyShape &shape);
// Copies host parameters (flat-buffer order) to the device and refreshes the working copies.
void policy_upload_params(gpu::Device &device, Policy &policy, const std::vector<float> &host_params);
// Recomputes the working copies from the master weights; call after every change of policy.params.
void policy_refresh_weights(gpu::Device &device, Policy &policy);
// Switches the FP8 emulation of a created policy (file comment, "FP8 emulation") and refreshes the working copies.
// Anything but Fp8Emulation::disabled needs the ReLU trunk and bf16 heads.
void policy_set_fp8(gpu::Device &device, Policy &policy, const Fp8Options &options);
// Launches once, on a few rows of zeros, every kernel of training whose first launch makes the driver take device
// memory that the process then keeps. Today that is one kernel: the native trunk's weight gradient
// (spc_fp8_weight_gradient, the only kernel that reads its tiles through a tensor map). Its first launch takes
// 4.03 GiB on an RTX PRO 6000, whatever the row count; the forward and input-gradient kernels, the tensor-core peak
// measurement and eager module loading take nothing like it (measured 2026-11-25, AGENTS.md section 6.8). Does
// nothing without a native FP8 trunk. The trainer calls it before it sizes its update chunks from the free device
// memory (trainer.cpp, choose_chunk_rows): that memory is then gone from what it measures, and the first update
// takes none. Before, a chunk that had just fit ran out of memory in the first update.
void policy_prime_training(gpu::Device &device, const Policy &policy);

// ---- inference (rollouts): no stored activations

// The encoders' inputs for one batch of rows, decoded from the observation rows once and read by the encoder
// kernels of both networks (SpcSlotInput in gpu_api.h).
struct EncoderInputs {
    std::vector<uint16_t *> x_by_block;  // per encoder: bf16 [rows / 64][slots][64][feature_pad]
    std::vector<int32_t *> counts;       // per encoder: [rows] valid-slot counts; null for the always-valid encoders
};

struct InferenceWorkspace {
    int row_capacity = 0;
    EncoderInputs inputs;
    uint16_t *features_a = nullptr;  // bf16 [rows][max(concat, hidden)]; with bf16 heads also the heads' activations
    uint16_t *features_b = nullptr;
    // the same shape: the critic's encoder outputs, written while the actor runs; with a shared network the heads'
    // bf16 outputs (the trunk's output must outlive the first head)
    uint16_t *features_critic = nullptr;
    float *head_in = nullptr;        // f32 [rows][hidden]; null with bf16 heads
    float *head_hidden = nullptr;    // f32 [rows][head width]; null with bf16 heads
    float *logits = nullptr;         // f32 [rows][action_count]  (output of the actor)
    float *values = nullptr;         // f32 [rows]                (output of the critic)
    // bf16 [rows][critic_input_pad]: the value head's own inputs of the rows (null without them)
    uint16_t *critic_inputs = nullptr;
    uint32_t *fp8_amax = nullptr;    // u32 [1]: scratch of spc_fp8_round_bf16 (FP8 emulation)
    // NVFP4 trunk (Fp8Options::nvfp4_trunk): the layers' inputs as packed e2m1 codes ([rows][widest / 2]) with their
    // block scales ([rows][widest / 16]), two buffers that alternate from layer to layer (layer 0's from a pass over
    // the encoders' output, a later one's written by the product before), and the inputs' shift pairs ([0] the
    // tensor shift, kept as the next call's prediction, [1] scratch)
    uint8_t *nvfp4_codes[2] = {nullptr, nullptr}, *nvfp4_scales[2] = {nullptr, nullptr};
    int32_t *nvfp4_shifts = nullptr;  // i32 [layers][2]
    // native FP8 trunk: the e4m3 codes of the layer inputs ([rows][widest trunk input] each): the actor's layer 0 (from
    // its encoders) and every even layer in trunk_codes, odd layers in trunk_codes_next, the critic's layer 0 in
    // critic_codes (its encoders run beside the actor's trunk); the inputs' shift pairs, kept from call to call as
    // the predictions of the kernels that write the codes (trunk_shifts: i32 [2 networks][layers][2], by Network);
    // two amax slots (the next layer's input's, reported by the product before it)
    uint8_t *trunk_codes = nullptr;
    uint8_t *trunk_codes_next = nullptr;
    uint8_t *critic_codes = nullptr;
    int32_t *trunk_shifts = nullptr;
    uint32_t *trunk_amax = nullptr;  // u32 [2]
    uint32_t *encoder_amax = nullptr;  // u32 [2]: the largest magnitude of each network's encoder outputs (by Network)
    uint8_t *trunk_scales = nullptr;   // per-block scaling: trunk_codes' scales by rows [rows][stride(widest input)]
    // GPU-side observed slot-stat accumulators for zero-overhead true MFU ([2 * SPC_PREPARE_MAX_ENCODERS + 1] u64)
    uint64_t *slot_stats_device = nullptr;
};
void inference_workspace_create(gpu::Device &device, InferenceWorkspace &workspace, const PolicyShape &shape,
                                int row_capacity);
// Resets / reads back the workspace's GPU-accumulated observed valid-slot stats (once per rollout, off the hot path).
void inference_slot_stats_reset(gpu::Device &device, InferenceWorkspace &workspace);
void inference_slot_stats_collect(gpu::Device &device, InferenceWorkspace &workspace, PolicySlotStats &stats);
// Runs both networks on row_count observation rows (row b is observation_rows[row_index ? row_index[b] : b]) and
// leaves the logits and values in the workspace. A shared network runs its backbone once and both heads on it.
void policy_forward_inference(gpu::Device &device, const Policy &policy, InferenceWorkspace &workspace,
                              const uint16_t *observation_rows, const int32_t *row_index, int row_count);
// The same on float32 observation rows (device, [rows][row_float_count]), as the reference's evaluation feeds its
// policy: every value is rounded to bf16 once, where the f16 path rounds the f16 value (the rollouts' transport).
// For values that f16 represents exactly both give the same bits.
void policy_forward_inference_f32(gpu::Device &device, const Policy &policy, InferenceWorkspace &workspace,
                                  const float *observation_rows, const int32_t *row_index, int row_count);

// ---- training: one network at a time, activations kept for the backward pass

struct TrainWorkspace {
    int row_capacity = 0;
    EncoderInputs inputs;            // this chunk's encoder inputs
    // bf16 [rows][critic_input_pad]: this chunk's value-head-only inputs (null without them; policy_prepare_chunk)
    uint16_t *critic_inputs = nullptr;
    // per encoder: the second layer's inputs [rows * slots][D], as bf16 values, or (normed_codes[encoder] 1: native
    // FP8, SpcSlotEncoderWeights::normed_codes) as their e4m3 codes, one byte each. The format is fixed when the
    // workspace is made (from the FP8 options); the policy's encoders must have the same (backbone_forward_train).
    std::vector<uint8_t *> normed;
    std::vector<int32_t> normed_codes;
    std::vector<uint8_t *> argmax;   // per encoder: [rows][D]
    // The trunk's stored activations. With a GELU trunk the backward pass needs every value in front of a GELU:
    //   concat [rows][concat], trunk_in[layer] [rows][in] (the layer's input, after GELU), trunk_pre[layer]
    //   [rows][hidden] (its output before GELU)
    // With a ReLU trunk it needs only which values were positive:
    //   trunk_in[layer] for layer 0 .. layer count (the last one is the trunk's output; entry 0 is the encoders'
    //   output after the fused ReLU), trunk_mask[layer] = the ReLU mask of trunk_in[layer] (gpu_api.h,
    //   spc_relu_mask_bytes); concat and trunk_pre stay empty.
    uint16_t *concat = nullptr;
    std::vector<uint16_t *> trunk_in;
    std::vector<uint16_t *> trunk_pre;
    std::vector<uint8_t *> trunk_mask;
    // The head. What the caller reads and writes is float32 in both precisions: head_out and grad_head_out.
    float *head_out = nullptr;              // f32 [rows][action_count] (actor) or [rows][1] (critic)
    float *grad_head_out = nullptr;         // f32, same shape as head_out: the loss gradient, set by the caller
    // float32 heads (PolicyDesign::fp32_heads; null otherwise):
    float *head_in = nullptr;               // f32 [rows][hidden]: the trunk's output (bf16 values)
    float *head_hidden = nullptr;           // f32 [rows][head width], after ReLU
    float *grad_head_hidden = nullptr;      // f32 [rows][head width]
    float *grad_head_in = nullptr;          // f32 [rows][hidden]
    // bf16 heads (null otherwise). The head reads trunk_in[layer count], the trunk's output, directly.
    // head_hidden_bf16: bf16 [rows][head width], after ReLU (the backward's ReLU mask too). Shared network whose
    // heads compute side by side (policy.cpp shared_heads_side_by_side): [rows][actor + critic head width], each
    // row the actor's hidden values and then the critic's, and critic_head_hidden_bf16 points at the critic's
    // columns of row 0 (rows actor + critic head width values apart, no buffer of its own).
    uint16_t *head_hidden_bf16 = nullptr;
    uint16_t *head_out_bf16 = nullptr;      // bf16 [rows][outputs]; head_out is its cast
    // Shared network (PolicyDesign::shared_network; null otherwise): the critic head's buffers. The fields above are
    // then the actor head's, and both heads read trunk_in[layer count].
    float *critic_head_out = nullptr;              // f32 [rows][1]: the values
    float *critic_grad_head_out = nullptr;         // f32 [rows][1]: the value loss gradient, set by the caller
    uint16_t *critic_head_hidden_bf16 = nullptr;   // bf16 [rows][critic head width], after ReLU (see head_hidden_bf16)
    uint16_t *critic_head_out_bf16 = nullptr;      // bf16 [rows][1]
    uint16_t *grad_c = nullptr;                    // bf16, like grad_a: the critic head's gradient of the trunk's output
    uint16_t *grad_a = nullptr;             // bf16 [rows][widest bf16 activation row]: max(concat, hidden), with bf16
    uint16_t *grad_b = nullptr;             // heads also the head widths
    uint16_t *grad_weight = nullptr;        // bf16: one weight gradient at a time, a trunk or head layer's [out][in]
                                            // or an encoder's second layer [D][D]
    uint16_t *grad_bias = nullptr;          // bf16 [max(hidden, both head widths, outputs)]: one bias gradient at a
                                            // time, or both heads' first layers' (ReLU trunk)
    float *column_sum_scratch = nullptr;    // f32 scratch of the bias gradients
    SpcSlotEncoderScratch encoder_scratch{};
    uint32_t *fp8_amax = nullptr;           // u32 [1]: scratch of spc_fp8_round_bf16 (FP8 emulation)
    // native FP8 trunk (fp8_native_trunk of the options the workspace was made for; empty or null otherwise): the
    // e4m3 codes of every layer's input ([rows][in]) with their shifts and the amax the kernel before reports (for
    // layer 0 the encoders), the codes of the gradient a layer's two backward products read ([rows][hidden], two
    // buffers: each input gradient writes the next one's codes) with their shifts and two amax slots (each input
    // gradient reports the next one's), and the weight gradient's partial sums (spc_fp8_weight_gradient). The shifts
    // are pairs: [0] the tensor's shift, kept from pass to pass as the prediction of the products that write codes
    // (spc_fp8_linear_forward_relu_codes), [1] their scratch.
    std::vector<uint8_t *> trunk_in_codes;
    int32_t *trunk_in_shifts = nullptr;     // i32 [layers][2]
    uint32_t *trunk_in_amax = nullptr;      // u32 [layers]
    uint8_t *grad_codes = nullptr;
    uint8_t *grad_codes_next = nullptr;
    int32_t *grad_shifts = nullptr;         // i32 [layers][2]: of the gradient of each layer's output
    uint32_t *grad_amax = nullptr;          // u32 [2]
    float *weight_gradient_partials = nullptr;
    int weight_gradient_splits = 0;
    // per-block scaling (Fp8Options::block_scaling; null otherwise): the scales of trunk_in_codes and grad_codes (by
    // rows: [rows][stride(width)]), and a second copy of each by columns (codes [rows][width], scales
    // [width][stride(rows)]) for the weight gradients, which sum over the rows
    std::vector<uint8_t *> trunk_in_scales, trunk_in_column_codes, trunk_in_column_scales;
    uint8_t *grad_scales = nullptr, *grad_column_codes = nullptr, *grad_column_scales = nullptr;
    // NVFP4 trunk (Fp8Options::nvfp4_trunk; null otherwise): the operands its forward products and input gradients
    // read, written by the kernels before them: two buffers of packed e2m1 codes ([rows][widest / 2]) and of block
    // scales ([rows][widest / 16]) that alternate from layer to layer (a product reads one and writes the other; the
    // backward pass reuses them), and the tensors' shift pairs, [0] the shift, kept from pass to pass as the
    // prediction of the kernel that writes the codes, [1] its scratch: of every layer's input and of the gradient of
    // every layer's output. nvfp4_pass counts the stochastic roundings: the seed of the next one. nvfp4_stream
    // (set by the owner after train_workspace_create; the trainer: from the rank's seed) is the workspace's own
    // stream of them: two workspaces that round with the same offsets make errors that are correlated (with one
    // uniform number for two values the errors' covariance is min(f1, f2) (1 - max(f1, f2)) grid steps squared for
    // the values' fractions f1, f2 of a step, a correlation of 0.5 over evenly spread fractions), so the mean of the
    // ranks' gradients would keep more of the rounding noise than independent roundings leave.
    uint8_t *nvfp4_codes[2] = {nullptr, nullptr}, *nvfp4_scales[2] = {nullptr, nullptr};
    int32_t *nvfp4_in_shifts = nullptr;    // i32 [layers][2]
    int32_t *nvfp4_grad_shifts = nullptr;  // i32 [layers][2]
    uint32_t nvfp4_pass = 0;
    uint32_t nvfp4_stream = 0;
};
// fp8: the options the policy runs with (Policy::fp8): with a native FP8 trunk the workspace holds its codes too, and
// with native FP8 the encoders store codes (TrainWorkspace::normed); with per-block scaling also the block scales.
void train_workspace_create(gpu::Device &device, TrainWorkspace &workspace, const PolicyShape &shape,
                            int row_capacity, const Fp8Options &fp8 = {});
// Bytes of device memory a TrainWorkspace needs per row (to size row_capacity from free memory), including the
// scratch that grows with the rows. Not included: the second-layer weight-gradient partials and the floors of the
// block counts, which depend on the GPU's SM count and not on the rows (about 0.1 GB on a 188-SM GPU).
int64_t train_workspace_bytes_per_row(const PolicyShape &shape, const Fp8Options &fp8 = {});

// Decodes the chunk's observation rows (row b is observation_rows[row_index ? row_index[b] : b]) into the encoder
// inputs of the workspace. The forward and backward passes of both networks then read those: sequential memory in
// 16-byte pieces instead of single values behind row_index.
void policy_prepare_chunk(gpu::Device &device, const Policy &policy, TrainWorkspace &workspace,
                          const uint16_t *observation_rows, const int32_t *row_index, int row_count);
// Forward pass of one network on the prepared chunk; leaves the head output in workspace.head_out.
void policy_forward_train(gpu::Device &device, const Policy &policy, Network network, TrainWorkspace &workspace,
                          int row_count);
// Backward pass for the preceding policy_forward_train call of the same network. Reads workspace.grad_head_out
// and adds this network's parameter gradients to policy.grads.
void policy_backward(gpu::Device &device, Policy &policy, Network network, TrainWorkspace &workspace, int row_count);

// The two passes of a shared network (PolicyDesign::shared_network; the two functions above refuse one, these refuse
// a policy without it). Forward: the backbone once on the prepared chunk, then both heads; leaves the logits in
// workspace.head_out and the values in workspace.critic_head_out. Backward: reads workspace.grad_head_out (the
// logits' gradient) and workspace.critic_grad_head_out (the values' gradient), adds both heads' parameter gradients
// and, from the bf16 sum of the heads' gradients of the trunk's output, the backbone's to policy.grads.
// gradients_final (optional): called once inside the backward pass, when everything queued on the device's stream so
// far leaves the gradients of policy.grads[begin, end) final for this pass and nothing after it in the pass reads or
// writes them. It is the range of the trunk and both heads (the encoders' tensors come first in the buffer and their
// backward pass, about two fifths of the pass's time, comes last), so a caller with several ranks can start that
// range's sum over the ranks there and let it travel while the encoders compute (ppo_update.cpp).
struct GradientsFinal {
    void (*call)(void *context, int64_t begin, int64_t end) = nullptr;
    void *context = nullptr;
};
void policy_forward_train_shared(gpu::Device &device, const Policy &policy, TrainWorkspace &workspace, int row_count);
void policy_backward_shared(gpu::Device &device, Policy &policy, TrainWorkspace &workspace, int row_count,
                            const GradientsFinal &gradients_final = {});

}  // namespace spc
