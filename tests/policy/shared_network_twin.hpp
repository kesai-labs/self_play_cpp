// A shared network (PolicyDesign::shared_network) next to its "twin": the same sizes and design with two networks whose
// critic backbone holds a copy of the actor's weights. The twin's actor network is then the shared backbone with the
// actor head and its critic network the shared backbone with the critic head, so the two-network passes, which the
// parity tests tie to PyTorch, say what the shared passes must compute:
//   - logits and values, and with the same loss gradients every head gradient: bit for bit
//   - the backbone's gradient: the sum of the twin's two backbone gradients up to rounding (the shared pass adds the
//     heads' two bf16 gradients of the trunk's output and rounds once; the twin rounds each on its own way down)
// Used by tests/policy/test_policy_parity.cpp (the passes) and tests/ppo/test_ppo_update.cpp (the update around them).
#pragma once

#include "policy/policy.hpp"

#include <algorithm>
#include <string>
#include <vector>

namespace shared_twin {

inline const spc::ParamTensor &tensor_named(const spc::ParamLayout &layout, const std::string &name) {
    for (const spc::ParamTensor &tensor : layout.tensors) {
        if (tensor.name == name) return tensor;
    }
    SPC_CHECK(false, "the layout has no tensor {}", name);
    return layout.tensors.front();
}

inline std::vector<float> tensor_values(const std::vector<float> &flat, const spc::ParamTensor &tensor) {
    return {flat.begin() + tensor.offset, flat.begin() + tensor.offset + tensor.element_count};
}

// Parameters of one backbone in a layout with two networks: a network's range is its backbone, then its head.
inline int64_t backbone_count(const spc::ParamLayout &two_layout) {
    const spc::NetworkParamOffsets &actor = two_layout.networks[(int) spc::Network::actor];
    const spc::NetworkParamOffsets &critic = two_layout.networks[(int) spc::Network::critic];
    SPC_CHECK(!two_layout.design.shared_network && actor.head_w1 - actor.begin == critic.head_w1 - critic.begin);
    return actor.head_w1 - actor.begin;
}

// The twin's parameters: two_params with the critic's backbone overwritten by the actor's.
inline std::vector<float> twin_params(const spc::ParamLayout &two_layout, std::vector<float> two_params) {
    const spc::NetworkParamOffsets &actor = two_layout.networks[(int) spc::Network::actor];
    const spc::NetworkParamOffsets &critic = two_layout.networks[(int) spc::Network::critic];
    std::copy_n(two_params.begin() + actor.begin, backbone_count(two_layout), two_params.begin() + critic.begin);
    return two_params;
}

// The shape of the shared network with the sizes and design of a two-network shape.
inline spc::PolicyShape shared_shape(const spc::PolicyShape &two_shape) {
    spc::PolicyDesign design = two_shape.design;
    design.shared_network = true;
    return spc::policy_shape(two_shape.observation, two_shape.sizes, design);
}

// The shared network's parameters (its layout's order) taken by tensor name from a two-network layout's values.
inline std::vector<float> shared_params(const spc::ParamLayout &layout, const spc::ParamLayout &two_layout,
                                        const std::vector<float> &two_params) {
    SPC_CHECK(layout.design.shared_network);
    std::vector<float> params(layout.total_count);
    for (const spc::ParamTensor &tensor : layout.tensors) {
        const spc::ParamTensor &same = tensor_named(two_layout, tensor.name);
        SPC_CHECK(same.element_count == tensor.element_count);
        std::copy_n(two_params.begin() + same.offset, same.element_count, params.begin() + tensor.offset);
    }
    return params;
}

// What a shared network's gradient of `tensor` should be, from the twin's gradients: for a head tensor the twin's
// tensor of the same name; for a backbone tensor the sum of the twin's actor and critic backbone tensors.
inline std::vector<float> expected_gradient(const spc::ParamTensor &tensor, const spc::ParamLayout &two_layout,
                                            const std::vector<float> &two_grads) {
    std::vector<float> expected = tensor_values(two_grads, tensor_named(two_layout, tensor.name));
    if (tensor.name.contains("_head.")) return expected;
    const std::string actor_prefix = "actor_backbone.";
    SPC_CHECK(tensor.name.starts_with(actor_prefix));
    const std::vector<float> critic_part =
        tensor_values(two_grads, tensor_named(two_layout, "critic_backbone." + tensor.name.substr(actor_prefix.size())));
    for (size_t index = 0; index < expected.size(); ++index) expected[index] += critic_part[index];
    return expected;
}

}  // namespace shared_twin
