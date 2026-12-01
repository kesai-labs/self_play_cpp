#include "cosim/cosim_policy.hpp"

#include "ppo/checkpoint.hpp"
#include "ppo/policy_config.hpp"
#include "sim/sim_api.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <limits>

namespace spc {

namespace {

constexpr float kNormEps = 1e-5f;  // nn.LayerNorm and the trainer's nn.RMSNorm(width, eps=1e-5)

// Where one encoder reads its input in the observation row, and how its slots are counted.
struct EncoderInput {
    int first_column = 0;
    int slot_count = 1;        // 1 for the ego and the context encoder
    int feature_count = 0;     // columns per slot in the row
    int input_count = 0;       // the first layer's inputs (traffic controls: one-hot expanded)
    int count_column = -1;     // the valid-count column of a slot encoder, -1: always valid (ego, context)
    const char *pool_name = nullptr;  // pool_slot_counts' name of a slot encoder
    bool one_hot_traffic = false;
};

EncoderInput encoder_input(const PolicyObservationLayout &o, const std::string &name) {
    const int partner_first = o.ego_feature_count + o.context_feature_count;
    const int lane_first = partner_first + o.partner_slot_count * o.partner_feature_count;
    const int boundary_first = lane_first + o.lane_slot_count * o.lane_feature_count;
    const int traffic_first = boundary_first + o.boundary_slot_count * o.boundary_feature_count;
    const int count_first = traffic_first + o.traffic_control_slot_count * o.traffic_control_feature_count;
    if (name == "ego_encoder") return {0, 1, o.ego_feature_count, o.ego_feature_count, -1, nullptr, false};
    if (name == "context_encoder") {
        return {o.ego_feature_count, 1, o.context_feature_count, o.context_feature_count, -1, nullptr, false};
    }
    // valid counts: lane, boundary, partner, traffic control (DriveBackbone.forward)
    if (name == "lane_encoder") {
        return {lane_first, o.lane_slot_count, o.lane_feature_count, o.lane_feature_count, count_first, "pool_lane",
                false};
    }
    if (name == "boundary_encoder") {
        return {boundary_first, o.boundary_slot_count, o.boundary_feature_count, o.boundary_feature_count,
                count_first + 1, "pool_boundary", false};
    }
    if (name == "partner_encoder") {
        return {partner_first, o.partner_slot_count, o.partner_feature_count, o.partner_feature_count,
                count_first + 2, "pool_partner", false};
    }
    if (name == "traffic_control_encoder") {
        const int continuous = o.traffic_control_feature_count - 2;
        return {traffic_first, o.traffic_control_slot_count, o.traffic_control_feature_count,
                continuous + o.traffic_control_type_count + o.traffic_control_state_count, count_first + 3,
                "pool_traffic", true};
    }
    throw std::runtime_error(std::format("cosim policy: unknown encoder {}", name));
}

// y[out] = W[out][in] x[in] + b[out], PyTorch's nn.Linear layout.
void linear(const float *weight, const float *bias, const float *input, int in_count, int out_count, float *output) {
    for (int o = 0; o < out_count; ++o) {
        output[o] = cosim_dot_f32(weight + static_cast<int64_t>(o) * in_count, input, in_count) + bias[o];
    }
}

// nn.LayerNorm (biased variance) or nn.RMSNorm over one vector, in place; moments summed in double.
void norm_in_place(float *values, int width, const float *gamma, const float *beta, bool rms) {
    if (rms) {
        double square_sum = 0.0;
        for (int k = 0; k < width; ++k) square_sum += static_cast<double>(values[k]) * values[k];
        const float scale = static_cast<float>(1.0 / std::sqrt(square_sum / width + kNormEps));
        for (int k = 0; k < width; ++k) values[k] = values[k] * scale * gamma[k];
        return;
    }
    double sum = 0.0;
    for (int k = 0; k < width; ++k) sum += values[k];
    const double mean = sum / width;
    double square_sum = 0.0;
    for (int k = 0; k < width; ++k) {
        const double centered = values[k] - mean;
        square_sum += centered * centered;
    }
    const double inverse_std = 1.0 / std::sqrt(square_sum / width + kNormEps);
    for (int k = 0; k < width; ++k) {
        values[k] = static_cast<float>((values[k] - mean) * inverse_std) * gamma[k] + beta[k];
    }
}

void relu_in_place(float *values, int count) {
    for (int k = 0; k < count; ++k) values[k] = values[k] > 0.0f ? values[k] : 0.0f;
}

// nn.GELU(): 0.5 x (1 + erf(x / sqrt(2)))
void gelu_in_place(float *values, int count) {
    for (int k = 0; k < count; ++k) {
        const float x = values[k];
        values[k] = 0.5f * x * (1.0f + std::erf(x * 0.70710678118654752440f));
    }
}

// One slot's input vector of an encoder (traffic controls: continuous columns, then one-hot type and state).
void slot_input(const PolicyObservationLayout &o, const EncoderInput &in, std::span<const float> row, int slot,
                float *input) {
    const float *columns = row.data() + in.first_column + slot * in.feature_count;
    if (!in.one_hot_traffic) {
        std::copy(columns, columns + in.feature_count, input);
        return;
    }
    const int continuous = in.feature_count - 2;
    std::copy(columns, columns + continuous, input);
    std::fill(input + continuous, input + in.input_count, 0.0f);
    // F.one_hot(x.long()): the index is the value truncated toward zero; torch raises outside [0, classes)
    const auto type_index = static_cast<int64_t>(columns[continuous]);
    const auto state_index = static_cast<int64_t>(columns[continuous + 1]);
    if (type_index < 0 || type_index >= o.traffic_control_type_count || state_index < 0
        || state_index >= o.traffic_control_state_count) {
        throw std::runtime_error(std::format("cosim policy: traffic control type {} or state {} outside the one-hot "
                                             "classes", columns[continuous], columns[continuous + 1]));
    }
    input[continuous + type_index] = 1.0f;
    input[continuous + o.traffic_control_type_count + state_index] = 1.0f;
}

// One encoder of one network on the row: the pooled output into concat (width values), and the pool winners.
void run_encoder(const CosimPolicy &policy, const EncoderShape &encoder, const EncoderParamOffsets &offsets,
                 std::span<const float> row, float *concat, CosimPoolCounts *pool) {
    const PolicyObservationLayout &o = policy.shape.observation;
    const EncoderInput in = encoder_input(o, encoder.name);
    const int width = encoder.width;
    const float *p = policy.params.data();
    const bool rms = policy.shape.design.encoder_norm == EncoderNorm::rms_norm;
    int valid = in.slot_count;
    if (in.count_column >= 0) {
        // count_observations[:, i].long().clamp_(0, capacity)
        const auto count = static_cast<int64_t>(row[in.count_column]);
        valid = static_cast<int>(std::clamp<int64_t>(count, 0, in.slot_count));
    }
    const int computed = pool != nullptr ? in.slot_count : valid;
    std::vector<float> input(in.input_count), hidden(width), output(width);
    std::vector<float> pooled(width, -std::numeric_limits<float>::max());  // masked_fill with finfo.min
    std::vector<float> winner_value(width, 0.0f);
    std::vector<int> winner_slot(width, 0);
    for (int slot = 0; slot < computed; ++slot) {
        slot_input(o, in, row, slot, input.data());
        linear(p + offsets.w1, p + offsets.b1, input.data(), in.input_count, width, hidden.data());
        norm_in_place(hidden.data(), width, p + offsets.gamma, rms ? nullptr : p + offsets.beta, rms);
        relu_in_place(hidden.data(), width);
        linear(p + offsets.w2, p + offsets.b2, hidden.data(), width, width, output.data());
        for (int k = 0; k < width; ++k) {
            if (slot < valid && output[k] > pooled[k]) pooled[k] = output[k];
            if (slot == 0 || output[k] > winner_value[k]) {  // max(dim=1).indices: the first maximum
                winner_value[k] = output[k];
                winner_slot[k] = slot;
            }
        }
    }
    for (int k = 0; k < width; ++k) concat[encoder.concat_offset + k] = valid == 0 ? 0.0f : pooled[k];
    if (pool != nullptr) {
        pool->name = in.pool_name;
        pool->counts.assign(in.slot_count, 0);
        for (int k = 0; k < width; ++k) ++pool->counts[winner_slot[k]];
    }
}

// The backbone of one network: encoders, concatenation, (activation -> Linear) x layers, activation.
std::vector<float> run_backbone(const CosimPolicy &policy, const NetworkParamOffsets &net, std::span<const float> row,
                                std::vector<CosimPoolCounts> *pools) {
    const PolicyShape &shape = policy.shape;
    std::vector<float> features(shape.concat_width);
    for (size_t e = 0; e < shape.encoders.size(); ++e) {
        const EncoderShape &encoder = shape.encoders[e];
        const bool slot_encoder = encoder.name != "ego_encoder" && encoder.name != "context_encoder";
        CosimPoolCounts *pool = nullptr;
        if (pools != nullptr && slot_encoder) pool = &pools->emplace_back();
        run_encoder(policy, encoder, net.encoders[e], row, features.data(), pool);
    }
    const bool gelu = shape.design.trunk_activation == TrunkActivation::gelu;
    auto activate = [gelu](std::vector<float> &values) {
        if (gelu) {
            gelu_in_place(values.data(), static_cast<int>(values.size()));
        } else {
            relu_in_place(values.data(), static_cast<int>(values.size()));
        }
    };
    const float *p = policy.params.data();
    for (size_t layer = 0; layer < net.trunk_weight.size(); ++layer) {
        activate(features);
        std::vector<float> next(shape.sizes.hidden_width);
        linear(p + net.trunk_weight[layer], p + net.trunk_bias[layer], features.data(),
               static_cast<int>(features.size()), shape.sizes.hidden_width, next.data());
        features = std::move(next);
    }
    activate(features);
    return features;
}

// build_mlp_head with one hidden layer: Linear -> ReLU -> Linear. critic_inputs: the value head's own observation
// columns (env.reward_mode carl; policy/policy.hpp "Value-head-only inputs"), empty for the actor and without them:
// Wc [head_width][critic_input_pad] times them is added to the hidden layer before its ReLU (Wc's padding columns
// meet no input).
std::vector<float> run_head(const CosimPolicy &policy, const NetworkParamOffsets &net, const std::vector<float> &hidden,
                            int head_width, int output_count, std::span<const float> critic_inputs = {}) {
    const float *p = policy.params.data();
    std::vector<float> head(head_width), output(output_count);
    linear(p + net.head_w1, p + net.head_b1, hidden.data(), static_cast<int>(hidden.size()), head_width, head.data());
    if (!critic_inputs.empty()) {
        const int pad = policy.shape.critic_input_pad;
        for (int o = 0; o < head_width; ++o) {
            head[o] += cosim_dot_f32(p + net.head_wc + static_cast<int64_t>(o) * pad, critic_inputs.data(),
                                     static_cast<int>(critic_inputs.size()));
        }
    }
    relu_in_place(head.data(), head_width);
    linear(p + net.head_w2, p + net.head_b2, head.data(), head_width, output_count, output.data());
    return output;
}

}  // namespace

float cosim_dot_f32(const float *a, const float *b, int count) {
    float lanes[16] = {};
    int i = 0;
    for (; i + 16 <= count; i += 16) {
        for (int k = 0; k < 16; ++k) lanes[k] += a[i + k] * b[i + k];
    }
    for (int k = 0; i + k < count; ++k) lanes[k] += a[i + k] * b[i + k];
    for (int width = 8; width >= 1; width /= 2) {
        for (int k = 0; k < width; ++k) lanes[k] += lanes[k + width];
    }
    return lanes[0];
}

std::expected<CosimPolicy, std::string> cosim_policy_load(const TrainerConfig &run_config,
                                                          const ObservationLayout &observation,
                                                          const std::string &model_path) {
    const PolicyConfig &pc = run_config.policy;
    if (pc.action_type != ActionType::discrete) return std::unexpected("cosim policy: only discrete actions");
    if (pc.encoder_activation != Activation::relu || !pc.encoder_layer_norm) {
        return std::unexpected("cosim policy: the encoders must be Linear -> norm -> ReLU -> Linear "
                               "(policy.encoder_activation relu, policy.encoder_layer_norm true)");
    }
    if (pc.backbone_layer_norm || pc.actor_num_layers != 1 || pc.critic_num_layers != 1 || pc.actor_head_layer_norm
        || pc.critic_head_layer_norm) {
        return std::unexpected("cosim policy: no backbone norm and one hidden layer without norm per head "
                               "(the trainer's network)");
    }
    if (pc.backbone_activation != Activation::relu && pc.backbone_activation != Activation::gelu) {
        return std::unexpected("cosim policy: policy.backbone_activation must be relu or gelu");
    }
    CosimPolicy policy;
    try {
        policy.shape = trainer_policy_shape(run_config, observation);
        policy.layout = param_layout(policy.shape);
    } catch (const std::exception &error) {
        return std::unexpected(std::format("cosim policy: {}", error.what()));
    }
    auto params = checkpoint_load_model(model_path, policy.layout);
    if (!params) return std::unexpected(std::format("cosim policy: {}", params.error()));
    policy.params = std::move(*params);

    int long_count = 0, lat_count = 0;
    const float *jerk_long = sim_jerk_long_values(&long_count);
    const float *jerk_lat = sim_jerk_lat_values(&lat_count);
    policy.action_count = long_count * lat_count;
    if (policy.action_count != policy.shape.sizes.action_count) {
        return std::unexpected("cosim policy: the action table and the network's logits differ in size");
    }
    policy.action_table_physical.resize(static_cast<size_t>(policy.action_count) * 2);
    for (int k = 0; k < policy.action_count; ++k) {
        policy.action_table_physical[2 * k] = jerk_long[k / lat_count];
        policy.action_table_physical[2 * k + 1] = jerk_lat[k % lat_count];
    }
    policy.action_long_neg_scale = -jerk_long[0];
    policy.action_long_pos_scale = jerk_long[long_count - 1];
    policy.action_lat_scale = jerk_lat[lat_count - 1];
    return policy;
}

void cosim_policy_forward(const CosimPolicy &policy, std::span<const float> observation_row, bool with_pools,
                          CosimPolicyOutput &output) {
    if (static_cast<int>(observation_row.size()) != policy.shape.observation.row_float_count) {
        throw std::runtime_error(std::format("cosim policy: an observation row of {} values, the network reads {}",
                                             observation_row.size(), policy.shape.observation.row_float_count));
    }
    const ParamLayout &layout = policy.layout;
    const NetworkParamOffsets &actor = layout.networks[static_cast<int>(Network::actor)];
    const NetworkParamOffsets &critic = layout.networks[static_cast<int>(Network::critic)];
    output.pools.clear();
    const std::vector<float> actor_hidden =
        run_backbone(policy, actor, observation_row, with_pools ? &output.pools : nullptr);
    const std::vector<float> critic_hidden = policy.shape.design.shared_network
                                                 ? actor_hidden
                                                 : run_backbone(policy, critic, observation_row, nullptr);
    output.logits = run_head(policy, actor, actor_hidden, policy.shape.sizes.actor_head_width, policy.action_count);
    const std::span<const float> critic_inputs =
        critic.head_wc >= 0 ? observation_row.subspan(static_cast<size_t>(policy.shape.critic_input_column),
                                                      static_cast<size_t>(policy.shape.observation.critic_feature_count))
                            : std::span<const float>{};
    output.value = run_head(policy, critic, critic_hidden, policy.shape.sizes.critic_head_width, 1, critic_inputs)[0];

    // softmax, logsumexp and the entropy as torch computes them (max-shifted), in float32
    const int n = policy.action_count;
    float max_logit = output.logits[0];
    for (int k = 1; k < n; ++k) max_logit = std::max(max_logit, output.logits[k]);
    float exp_sum = 0.0f;
    std::vector<float> exps(n);
    for (int k = 0; k < n; ++k) {
        exps[k] = std::exp(output.logits[k] - max_logit);
        exp_sum += exps[k];
    }
    output.probs.resize(n);
    for (int k = 0; k < n; ++k) output.probs[k] = exps[k] / exp_sum;
    const float log_sum_exp = max_logit + std::log(exp_sum);
    float p_log_p = 0.0f;
    for (int k = 0; k < n; ++k) p_log_p += (output.logits[k] - log_sum_exp) * output.probs[k];
    output.entropy = -p_log_p;
    output.action_index = 0;
    for (int k = 1; k < n; ++k) {
        if (output.probs[k] > output.probs[output.action_index]) output.action_index = k;
    }
    // discrete_probs_to_continuous_mean: probs @ action_table_physical, normalised per sign, clamped to [-1, 1]
    float mean_long = 0.0f, mean_lat = 0.0f;
    for (int k = 0; k < n; ++k) {
        mean_long += output.probs[k] * policy.action_table_physical[2 * k];
        mean_lat += output.probs[k] * policy.action_table_physical[2 * k + 1];
    }
    const float long_norm = mean_long < 0.0f ? mean_long / policy.action_long_neg_scale
                                             : mean_long / policy.action_long_pos_scale;
    const float lat_norm = mean_lat / policy.action_lat_scale;
    output.action = {std::clamp(long_norm, -1.0f, 1.0f), std::clamp(lat_norm, -1.0f, 1.0f)};
}

CosimPolicyFunction cosim_policy_function(const CosimPolicy &policy) {
    return [&policy](std::span<const float> row, bool with_details) {
        CosimPolicyOutput output;
        cosim_policy_forward(policy, row, with_details, output);
        return CosimPolicyStep{output.action, output.action_index, output.value, output.entropy,
                               std::move(output.probs), std::move(output.pools)};
    };
}

}  // namespace spc
