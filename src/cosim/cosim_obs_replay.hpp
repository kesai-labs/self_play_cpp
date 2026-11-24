// The co-sims' observation replay: the port of PufferDrive opengigaflow/ocean/cosim/obs_replay.py (ObsReplayCapture)
// for a shadow env's one policy agent. Every planning step: the simulator's frame (before the step), the observation
// row the policy saw (clipped to +-100), the action the shadow env executes and the policy's outputs. Written once as
// <stem>.replay.zlib (and <stem>.html, the viewer page) with only the road elements within 250 m of the ego's path
// (whole-city bins), in the reference's bytes (src/eval/eval_replay.hpp writes them).
//
// Used by the CARLA shadow ego (cosim_shadow.hpp, no ghost) and the nuPlan planner (nuplan_planner.hpp, the logged
// ego as the ghost).
#pragma once

#include "cosim/cosim_policy.hpp"
#include "eval/eval_replay.hpp"
#include "sim/sim_api.h"

#include <array>
#include <expected>
#include <span>
#include <string>
#include <vector>

namespace spc {

struct CosimObsReplay {
    EvalReplayCapture env;     // the simulator's frames of sub-environment 0
    EvalReplayPolicy policy;   // the policy's per-frame outputs
    int max_steps = 0;         // frames kept at most (obs_html_max_steps)
};

// ObsReplayCapture.__init__: the scenario of the shadow env's sub-environment 0 and the frame capacities.
CosimObsReplay cosim_obs_replay_begin(const SimVecEnv *vec, int num_goals, int max_steps);

// capture: one frame; nothing once max_steps frames are held.
void cosim_obs_replay_capture(CosimObsReplay &replay, const SimVecEnv *vec, std::span<const float> observation_row,
                              const std::array<float, 2> &action, const CosimPolicyStep &step);

// write: <stem>.replay.zlib, and <stem>.html with render_html; returns the last path written. obs_dim: the
// observation row's float count. ghost: the logged trajectory, row k = frame k's [x, y, heading, length, width] in
// the bin frame (frames past its end stay zero); nullptr: no explicit ghost.
std::expected<std::string, std::string> cosim_obs_replay_write(const CosimObsReplay &replay,
                                                               const SimEnvConfig &env_config, int obs_dim,
                                                               const std::string &stem, bool render_html,
                                                               const std::vector<std::array<float, 5>> *ghost);

}  // namespace spc
