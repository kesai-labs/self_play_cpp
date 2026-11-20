#include "policy/policy_io.hpp"

#include <algorithm>
#include <cstring>
#include <format>

namespace spc {

std::expected<std::vector<float>, std::string> policy_params_from_file(const ParamLayout &layout,
                                                                      const SafetensorsFile &file,
                                                                      const std::string &name_prefix) {
    std::vector<float> host_params(layout.total_count);
    for (const ParamTensor &tensor : layout.tensors) {
        std::string name = name_prefix + tensor.name;
        const TensorEntry *entry = file.find(name);
        if (entry == nullptr) return std::unexpected(std::format("tensor '{}' is missing", name));
        if (entry->dtype != "F32") {
            return std::unexpected(std::format("tensor '{}' has dtype {}, expected F32", name, entry->dtype));
        }
        if (entry->shape != tensor.shape) {
            return std::unexpected(std::format("tensor '{}' has shape {}, expected {}", name, entry->shape, tensor.shape));
        }
        std::memcpy(&host_params[tensor.offset], entry->data, entry->byte_count);
    }
    return host_params;
}

std::vector<TensorEntry> policy_param_entries(const ParamLayout &layout, const std::vector<float> &host_params) {
    SPC_CHECK((int64_t) host_params.size() == layout.total_count);
    // state_dict order groups by module: both backbones first, then both heads
    auto group = [](const std::string &name) {
        if (name.starts_with("actor_backbone.")) return 0;
        if (name.starts_with("critic_backbone.")) return 1;
        if (name.starts_with("actor_head.")) return 2;
        return 3;
    };
    std::vector<const ParamTensor *> ordered;
    for (const ParamTensor &tensor : layout.tensors) ordered.push_back(&tensor);
    std::stable_sort(ordered.begin(), ordered.end(), [&](const ParamTensor *left, const ParamTensor *right) {
        return group(left->name) < group(right->name);
    });
    std::vector<TensorEntry> entries;
    for (const ParamTensor *tensor : ordered) {
        entries.push_back(TensorEntry{
            .name = tensor->name,
            .dtype = "F32",
            .shape = tensor->shape,
            .data = &host_params[tensor->offset],
            .byte_count = (size_t) tensor->element_count * sizeof(float),
        });
    }
    return entries;
}

}  // namespace spc
