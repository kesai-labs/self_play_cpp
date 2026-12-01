// The policy of a run on the CPU in float32, for the co-simulations: what the reference's co-sims run (PufferDrive
// opengigaflow/ocean/cosim/carla/shadow_ego.py loads ocean/torch.py Drive on the CPU without autocast, then
// _policy_actions: Drive.forward_eval, pytorch.py sample_logits with action_selection "mean" on a continuous env;
// cosim/obs_replay.py policy_outputs: the softmax and DriveBackbone.pool_slot_counts).
//
// One observation row (float32, the simulator's column order) ->
//   six encoders, each Linear -> LayerNorm or RMSNorm (eps 1e-5) -> ReLU -> Linear; the four slot encoders run on
//   every slot and take the maximum over the valid ones (zero when there is none); traffic controls get their type
//   and state columns one-hot encoded first
//   -> concatenation [ego, lane, boundary, partner, traffic control, context]
//   -> (activation -> Linear) x backbone_num_layers -> activation      (GELU, exact erf form, or ReLU)
//   -> Linear -> ReLU -> Linear                                         actor head: logits; critic head: the value
// A run of env.reward_mode carl has the value head's own columns at the end of the row (policy/policy.hpp
// "Value-head-only inputs"): the critic head adds Wc times them before its ReLU; the actor never reads them.
// The actor and the critic have a backbone each, or share the actor's (extensions.shared_network). Every value is
// float32, bf16-head designs included: the reference's co-sims run the heads in float32 on the CPU too.
//
// Numerics: every product is summed in float32 in a fixed order (16 partial sums, then pairwise: see
// cosim_dot_f32), so results are deterministic and do not depend on vectorisation; PyTorch's CPU kernels sum in
// another order, so outputs agree with the reference's up to float32 rounding (tests/cosim/test_cosim_policy.cpp,
// against PyTorch's outputs in tests/golden/cosim/policy_<run>.safetensors), not bit for bit.
//
// Only what this repository's trainer builds is accepted (discrete actions, ReLU encoders with a norm, one hidden
// layer per head without norms, no backbone norm); anything else is refused when the run is loaded.
#pragma once

#include "config/trainer_config.hpp"
#include "env/env_config.hpp"
#include "policy/policy.hpp"

#include <array>
#include <cstdint>
#include <expected>
#include <functional>
#include <span>
#include <string>
#include <vector>

namespace spc {

struct CosimPolicy {
    PolicyShape shape;                 // the trainer's shape of this run's network for the co-sim's observation layout
    ParamLayout layout;
    std::vector<float> params;         // flat parameters in layout order, from the run's model file
    int action_count = 0;              // discrete classes (12)
    // torch.py Drive.action_table_physical: class k = (JERK_LONG[k / lat count], JERK_LAT[k % lat count]) in m/s^3,
    // as float32; and the scales of discrete_probs_to_continuous_mean
    std::vector<float> action_table_physical;  // [action_count][2]
    float action_long_neg_scale = 0.0f;        // -JERK_LONG[0]
    float action_long_pos_scale = 0.0f;        // JERK_LONG[last]
    float action_lat_scale = 0.0f;             // JERK_LAT[last]
};

// One slot encoder's pool winners: for every slot, how many of the encoder's output features took their maximum
// there (DriveBackbone.pool_slot_counts: the argmax over all slots, valid or not, first maximum on ties).
struct CosimPoolCounts {
    std::string name;             // "pool_lane", "pool_boundary", "pool_partner", "pool_traffic"
    std::vector<int16_t> counts;  // [slots]
};

struct CosimPolicyOutput {
    std::vector<float> logits;    // [action_count]
    float value = 0.0f;
    std::vector<float> probs;     // torch.softmax(logits)
    float entropy = 0.0f;         // sample_logits' entropy of the categorical distribution
    int action_index = 0;         // argmax of the probabilities (first maximum): the nominal discrete action
    std::array<float, 2> action{};  // the probability-weighted mean action (long, lat), each in [-1, 1]
    std::vector<CosimPoolCounts> pools;  // with pools requested: lane, boundary, partner, traffic (encoders present)
};

// The run's policy for an observation layout: run_config is the run's settings (config_full.yaml or config.yaml,
// extensions applied), model_path the trainer's model file (safetensors; a file recording another design is refused).
std::expected<CosimPolicy, std::string> cosim_policy_load(const TrainerConfig &run_config,
                                                          const ObservationLayout &observation,
                                                          const std::string &model_path);

// One observation row through actor and critic. with_pools: also the pool winners (they need the slot encoders'
// outputs on every slot; without them the invalid slots are skipped, which gives the same pooled values).
void cosim_policy_forward(const CosimPolicy &policy, std::span<const float> observation_row, bool with_pools,
                          CosimPolicyOutput &output);

// Sum of a[i] * b[i] in float32: element i goes to partial sum i % 16, the 16 partial sums are then added pairwise
// (k + 8, k + 4, k + 2, k + 1). The same bits whether or not the compiler vectorises it.
float cosim_dot_f32(const float *a, const float *b, int count);

// What a co-sim's policy gives for one observation row: the shadow envs' policy hook (the CARLA shadow ego and the
// nuPlan planner). The servers' is the run's network (cosim_policy_function); tests put the reference's recorded
// outputs in its place, so everything around the network can be compared bit for bit.
struct CosimPolicyStep {
    std::array<float, 2> action{};  // the continuous action the shadow env executes
    int action_index = -1;          // the discrete class behind it (the replay's action_index)
    float value = 0.0f, entropy = 0.0f;
    std::vector<float> probs;
    std::vector<CosimPoolCounts> pools;
};
// with_details: the replay wants value, entropy, probabilities and pool winners too.
using CosimPolicyFunction = std::function<CosimPolicyStep(std::span<const float> observation_row, bool with_details)>;
// The run's network as the hook (sample_logits' mean action); policy must outlive the function.
CosimPolicyFunction cosim_policy_function(const CosimPolicy &policy);

}  // namespace spc
