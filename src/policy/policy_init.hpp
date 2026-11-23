// Initial parameters of a new policy, as the reference initialises them (pytorch.py layer_init, torch.py
// build_mlp_head): every Linear weight orthogonal with gain sqrt(2), except the last layer of the actor head
// (gain 0.01) and of the critic head (gain 1); biases 0; LayerNorm weight 1 and bias 0 (RMSNorm: weight 1).
//
// The random numbers come from Philox keyed by the seed, so a seed gives the same parameters on every machine.
// They are not the numbers torch.manual_seed(seed) would give: only the distribution matches the reference.
#pragma once

#include "policy/policy.hpp"

#include <cstdint>
#include <vector>

namespace spc {

// Parameters in flat-buffer order (ParamLayout).
std::vector<float> policy_init_params(const ParamLayout &layout, uint64_t seed);

// A [rows][columns] matrix (row-major) with orthonormal rows (rows <= columns) or orthonormal columns
// (rows > columns), times gain: torch.nn.init.orthogonal_ for a matrix. draw_stream selects independent random
// numbers for different matrices of the same seed.
std::vector<float> orthogonal_matrix(int rows, int columns, double gain, uint64_t seed, uint32_t draw_stream);

}  // namespace spc
