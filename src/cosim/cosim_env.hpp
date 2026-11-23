// The shadow env's settings: the port of PufferDrive opengigaflow/ocean/cosim/arch.py (shadow_env_kwargs,
// CLEAN_EVAL_OVERRIDES, COSIM_EVAL_OVERRIDES) with the CARLA shadow ego's own keys (carla/shadow_ego.py
// _load_policy_and_env, cosim_max_speed_mps, cosim_obs_slots_partners_n).
//
// Precedence, as there: the run's env settings < CLEAN_EVAL_OVERRIDES (the benchmark's clean-eval profile: no
// dropout, no noise, the eval rewards) < COSIM_EVAL_OVERRIDES (eval semantics without eval batching) < the co-sim's
// structural keys (one map, one policy agent and max_agents_per_env - 1 partner slots, external goals, the CARLA
// tick as dt, no resampling, no termination, every infraction ignored, the speed cap and the partner slots of the
// co-sim's settings).
#pragma once

#include "config/trainer_config.hpp"
#include "sim/sim_api.h"

#include <expected>
#include <optional>
#include <string>

namespace spc {

// shadow_ego.py: the episode cap (about 1.4 h at the 0.05 s CARLA tick; it sizes the light state buffers) and
// arch.py's margin so that the shadow env never reaches its own truncation while CARLA runs on.
inline constexpr int kCosimMaxPolicySteps = 100000;
inline constexpr int kCosimScenarioLengthMarginSteps = 2;

struct CosimCarlaSettings {
    std::string town_bin;                       // the town's map file (map_dir; num_maps 1)
    double tick_dt = 0.05;                      // CARLA's fixed_delta_seconds: the shadow env's dt
    std::optional<double> max_speed_mps;        // COSIM_MAX_SPEED_MPS; nullopt: the run's own cap
    std::optional<int> obs_slots_partners_n;    // COSIM_OBS_SLOTS_PARTNERS_N; nullopt: the run's
};

struct CosimEnvSetup {
    SimEnvConfig env;          // Drive(**arch): the run's settings with the overrides above
    SimCosimSettings cosim;    // cosim_partner_slots = max_agents_per_env - 1, cosim_eval_semantics = 1
    int agent_slots = 0;       // ShadowEgo.num_agents: max_agents_per_env, the ego and the partner slots
};

// run: the run's settings (TrainerConfig loaded from its config_full.yaml or config.yaml). Refuses a speed cap
// outside the run's trained C_vel range [base / scale, base * scale] (cosim_max_speed_mps) and a partner slot count
// below 1, with the reference's messages.
std::expected<CosimEnvSetup, std::string> cosim_carla_env_setup(const TrainerConfig &run,
                                                                const CosimCarlaSettings &settings);

}  // namespace spc
