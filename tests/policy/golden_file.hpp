// Access to the golden files written by tools/export_policy_goldens.py for the policy and PPO parity tests.
#pragma once

#include "io/safetensors.hpp"
#include "policy/policy.hpp"
#include "tests/harness/test_harness.hpp"

#include <charconv>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace golden {

inline const char *SMALL_PATH = SPC_REPO_ROOT "/tests/golden/policy/policy_small.safetensors";
inline const char *FULL_PATH = SPC_REPO_ROOT "/tests/golden_large/policy_full.safetensors";
// The design modes of the exporter (its file comment): the small network with a ReLU trunk, with the reference's
// encoders as PyTorch modules, with RMSNorm encoders, with both (the second design); at the production sizes the
// released checkpoint through the PyTorch modules and the second design.
inline const char *SMALL_RELU_PATH = SPC_REPO_ROOT "/tests/golden/policy/policy_small_relu.safetensors";
inline const char *SMALL_DENSE_PATH = SPC_REPO_ROOT "/tests/golden/policy/policy_small_dense.safetensors";
inline const char *SMALL_RMS_PATH = SPC_REPO_ROOT "/tests/golden/policy/policy_small_rms.safetensors";
inline const char *SMALL_DESIGN2_PATH = SPC_REPO_ROOT "/tests/golden/policy/policy_small_design2.safetensors";
inline const char *FULL_DENSE_PATH = SPC_REPO_ROOT "/tests/golden_large/policy_full_dense.safetensors";
inline const char *FULL_DESIGN2_PATH = SPC_REPO_ROOT "/tests/golden_large/policy_full_design2.safetensors";
// the reference's ReLU trunk and fused encoders with its policy.fp32_heads: false (bf16 heads): bit-level checks
inline const char *SMALL_RELU_BF16_HEADS_PATH =
    SPC_REPO_ROOT "/tests/golden/policy/policy_small_relu_bf16_heads.safetensors";
// the same with an actor head of 512 units and a critic head of 32
inline const char *SMALL_RELU_BF16_HEADS_UNEQUAL_PATH =
    SPC_REPO_ROOT "/tests/golden/policy/policy_small_relu_bf16_heads_unequal.safetensors";
// the second design with the reference's policy.fp32_heads: false (bf16 heads)
inline const char *SMALL_DESIGN2_BF16_HEADS_PATH =
    SPC_REPO_ROOT "/tests/golden/policy/policy_small_design2_bf16_heads.safetensors";
inline const char *FULL_DESIGN2_BF16_HEADS_PATH =
    SPC_REPO_ROOT "/tests/golden_large/policy_full_design2_bf16_heads.safetensors";
// The exporter's shared modes (extensions.shared_network: one backbone for actor and critic; the reference's policy
// with critic_backbone = actor_backbone and one backbone pass, as its code had the option before commit cda8d310):
// the reference's own fused encoders with a ReLU trunk and bf16 heads, and the second design with bf16 heads at the
// small and at the production sizes.
inline const char *SMALL_RELU_BF16_HEADS_SHARED_PATH =
    SPC_REPO_ROOT "/tests/golden/policy/policy_small_relu_bf16_heads_shared.safetensors";
inline const char *SMALL_DESIGN2_BF16_HEADS_SHARED_PATH =
    SPC_REPO_ROOT "/tests/golden/policy/policy_small_design2_bf16_heads_shared.safetensors";
inline const char *FULL_DESIGN2_BF16_HEADS_SHARED_PATH =
    SPC_REPO_ROOT "/tests/golden_large/policy_full_design2_bf16_heads_shared.safetensors";

struct GoldenFile {
    spc::SafetensorsFile file;
    std::string path;
};

// Opens a golden file; a missing or unreadable file fails the test with where the file comes from.
inline GoldenFile open(const char *path) {
    auto file = spc::safetensors_read(path);
    if (!file) {
        test::note(std::format("{}\n    the policy goldens are fixed data: tests/golden/policy/ is in git, tests/golden_large/ "
                               "is not (copy it from the dev PC or the cluster project folder; its exporter, "
                               "tools/export_policy_goldens.py, went on 2026-11-25)",
                               file.error()));
    }
    REQUIRE(file.has_value());
    return GoldenFile{std::move(*file), path};
}

template <class Element>
std::vector<Element> tensor(const GoldenFile &golden, const std::string &name, const char *expected_dtype) {
    const spc::TensorEntry *entry = golden.file.find(name);
    if (entry == nullptr) test::note(std::format("golden tensor '{}' is missing in {}", name, golden.path));
    REQUIRE(entry != nullptr);
    REQUIRE(entry->dtype == expected_dtype);
    std::vector<Element> values(entry->byte_count / sizeof(Element));
    std::memcpy(values.data(), entry->data, entry->byte_count);
    return values;
}

inline std::vector<float> f32(const GoldenFile &golden, const std::string &name) { return tensor<float>(golden, name, "F32"); }

inline std::string metadata(const GoldenFile &golden, const std::string &key) {
    for (const auto &[metadata_key, value] : golden.file.metadata) {
        if (metadata_key == key) return value;
    }
    test::note(std::format("golden metadata '{}' is missing in {}", key, golden.path));
    REQUIRE(false);
    return {};
}

// The GPU model the golden values were computed on. Files exported before the exporter recorded it came from the
// development machine's RTX 5090.
inline std::string gpu_name(const GoldenFile &golden) {
    for (const auto &[metadata_key, value] : golden.file.metadata) {
        if (metadata_key == "gpu_name") return value;
    }
    return "NVIDIA GeForce RTX 5090";
}

inline int metadata_int(const GoldenFile &golden, const std::string &key) {
    std::string text = metadata(golden, key);
    int value = 0;
    auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    REQUIRE(error == std::errc{});
    return value;
}

inline double metadata_double(const GoldenFile &golden, const std::string &key) {
    std::string text = metadata(golden, key);
    double value = 0.0;
    auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    REQUIRE(error == std::errc{});
    return value;
}

// The network the golden file was exported for.
inline spc::PolicyShape policy_shape(const GoldenFile &golden) {
    spc::PolicyObservationLayout observation;
    observation.ego_feature_count = metadata_int(golden, "obs.ego_features");
    observation.context_feature_count = metadata_int(golden, "obs.context_features");
    observation.partner_slot_count = metadata_int(golden, "obs.partner_slots");
    observation.partner_feature_count = metadata_int(golden, "obs.partner_features");
    observation.lane_slot_count = metadata_int(golden, "obs.lane_slots");
    observation.lane_feature_count = metadata_int(golden, "obs.lane_features");
    observation.boundary_slot_count = metadata_int(golden, "obs.boundary_slots");
    observation.boundary_feature_count = metadata_int(golden, "obs.boundary_features");
    observation.traffic_control_slot_count = metadata_int(golden, "obs.traffic_control_slots");
    observation.traffic_control_feature_count = metadata_int(golden, "obs.traffic_control_features");
    observation.row_float_count = metadata_int(golden, "obs.row_floats");
    spc::PolicySizes sizes;
    sizes.ego_width = metadata_int(golden, "policy.ego_input_size");
    sizes.partner_width = metadata_int(golden, "policy.partner_input_size");
    sizes.lane_width = metadata_int(golden, "policy.lane_input_size");
    sizes.boundary_width = metadata_int(golden, "policy.boundary_input_size");
    sizes.traffic_control_width = metadata_int(golden, "policy.traffic_control_input_size");
    sizes.context_width = metadata_int(golden, "policy.context_input_size");
    sizes.hidden_width = metadata_int(golden, "policy.backbone_hidden_size");
    sizes.backbone_layer_count = metadata_int(golden, "policy.backbone_num_layers");
    sizes.actor_head_width = metadata_int(golden, "policy.actor_hidden_size");
    sizes.critic_head_width = metadata_int(golden, "policy.critic_hidden_size");
    // The design: the reference's own keys for the trunk activation and the heads' precision, and for the norm a key
    // that only the exporter's RMSNorm modes write.
    spc::PolicyDesign design;
    if (metadata(golden, "policy.backbone_activation") == "relu") design.trunk_activation = spc::TrunkActivation::relu;
    design.fp32_heads = metadata(golden, "policy.fp32_heads") == "True";
    for (const auto &[metadata_key, value] : golden.file.metadata) {
        if (metadata_key == "extensions.encoder_norm" && value == "rms_norm") design.encoder_norm = spc::EncoderNorm::rms_norm;
        // written by the exporter's shared modes ("true") and, since they exist, by all others ("false")
        if (metadata_key == "extensions.shared_network" && value == "true") design.shared_network = true;
    }
    return spc::policy_shape(observation, sizes, design);
}

}  // namespace golden
