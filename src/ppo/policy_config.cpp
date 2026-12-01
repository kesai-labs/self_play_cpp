#include "ppo/policy_config.hpp"

namespace spc {

PolicyShape trainer_policy_shape(const TrainerConfig &config, const ObservationLayout &layout) {
    PolicyObservationLayout observation{
        .ego_feature_count = layout.ego_feature_count,
        .context_feature_count = layout.context_feature_count,
        .partner_slot_count = layout.partner_slot_count,
        .partner_feature_count = layout.partner_feature_count,
        .lane_slot_count = layout.lane_slot_count,
        .lane_feature_count = layout.lane_feature_count,
        .boundary_slot_count = layout.boundary_slot_count,
        .boundary_feature_count = layout.boundary_feature_count,
        .traffic_control_slot_count = layout.traffic_control_slot_count,
        .traffic_control_feature_count = layout.traffic_control_feature_count,
        .traffic_control_type_count = layout.traffic_control_type_count,
        .traffic_control_state_count = layout.traffic_control_state_count,
        .valid_count_feature_count = layout.valid_count_feature_count,
        .critic_feature_count = layout.critic_feature_count,
        .row_float_count = layout.row_float_count,
    };
    const PolicyConfig &policy = config.policy;
    PolicySizes sizes{
        .ego_width = policy.ego_input_size,
        .partner_width = policy.partner_input_size,
        .lane_width = policy.lane_input_size,
        .boundary_width = policy.boundary_input_size,
        .traffic_control_width = policy.traffic_control_input_size,
        .context_width = policy.context_input_size,
        .hidden_width = policy.backbone_hidden_size,
        .backbone_layer_count = policy.backbone_num_layers,
        .actor_head_width = policy.actor_hidden_size,
        .critic_head_width = policy.critic_hidden_size,
        .action_count = sim_discrete_action_count(),
    };
    PolicyDesign design{
        .trunk_activation = policy.backbone_activation == Activation::relu ? TrunkActivation::relu : TrunkActivation::gelu,
        .encoder_norm = config.extensions.encoder_norm == EncoderNormKind::rms_norm ? EncoderNorm::rms_norm
                                                                                    : EncoderNorm::layer_norm,
        .fp32_heads = policy.fp32_heads,
        .shared_network = config.extensions.shared_network,
    };
    return policy_shape(observation, sizes, design);
}

Fp8Options trainer_fp8_options(const TrainerConfig &config) {
    const ExtensionConfig &extensions = config.extensions;
    // The gradient products whose scale may stay exist with a native trunk only (policy.hpp, fp8_native_trunk), so
    // only there is extensions.fp8_scaling=tensor_sticky, the default, something else than tensor.
    const bool native_trunk = extensions.fp8_kernels == Fp8KernelsKind::native &&
                              extensions.fp8_emulation == Fp8EmulationKind::all;
    return Fp8Options{
        .emulation = extensions.fp8_emulation == Fp8EmulationKind::all       ? Fp8Emulation::all
                     : extensions.fp8_emulation == Fp8EmulationKind::forward ? Fp8Emulation::forward
                                                                             : Fp8Emulation::disabled,
        .gradient_format = extensions.fp8_gradient_format == Fp8GradientFormat::e4m3 ? SPC_FP8_E4M3 : SPC_FP8_E5M2,
        .native = extensions.fp8_kernels == Fp8KernelsKind::native,
        .block_scaling = extensions.fp8_scaling == Fp8ScalingKind::block,
        .sticky_gradient_scale = extensions.fp8_scaling == Fp8ScalingKind::tensor_sticky && native_trunk,
        .nvfp4_trunk = extensions.fp8_scaling == Fp8ScalingKind::nvfp4,
    };
}

}  // namespace spc
