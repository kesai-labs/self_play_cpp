// Policy parameters <-> safetensors files with the PyTorch state_dict key names, so Python loads a checkpoint with
// safetensors' load_file and load_state_dict, and this trainer loads checkpoints converted from the reference's.
#pragma once

#include "io/safetensors.hpp"
#include "policy/policy.hpp"

#include <expected>
#include <string>
#include <vector>

namespace spc {

// Collects the layout's tensors from `file` into one host vector in flat-buffer order. Tensor names in the file are
// name_prefix + state_dict key. Every tensor must exist as F32 with the layout's shape; tensors of the file that
// the layout does not name are ignored (golden files carry other data next to the parameters).
std::expected<std::vector<float>, std::string> policy_params_from_file(const ParamLayout &layout,
                                                                      const SafetensorsFile &file,
                                                                      const std::string &name_prefix);

// Tensor entries (state_dict key names, PyTorch state_dict order) that view host_params, for safetensors_write.
// PyTorch order: actor_backbone, critic_backbone, actor_head, critic_head.
std::vector<TensorEntry> policy_param_entries(const ParamLayout &layout, const std::vector<float> &host_params);

}  // namespace spc
