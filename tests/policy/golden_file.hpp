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

struct GoldenFile {
    spc::SafetensorsFile file;
    std::string path;
};

// Opens a golden file; a missing or unreadable file fails the test with the command that regenerates it.
inline GoldenFile open(const char *path) {
    auto file = spc::safetensors_read(path);
    if (!file) {
        test::note(std::format("{}\n    regenerate with: cd <reference checkout> && .venv/bin/python "
                               "{}/tools/export_policy_goldens.py small|full",
                               file.error(), SPC_REPO_ROOT));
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
    return spc::policy_shape(observation, sizes);
}

}  // namespace golden
