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
#include <utility>
#include <vector>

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

// nuPlan's planner (eval/opengigaflow/ocean/cosim/nuplan/planner.py, the reference's _resolve_arch): the ego's
// acceleration cap is nuPlan's comfort bound with a margin (nuPlan Savitzky-Golay-smooths the reported acceleration
// and overshoots a hard cap by about 0.5 %); it becomes the shadow env's C_acc.
inline constexpr double kNuplanComfortMaxLonAccelMps2 = 2.40;  // ego_lon_acceleration_statistics.yaml max_lon_accel
inline constexpr double kNuplanComfortAccelMargin = 0.96;      // COMFORT_ACCEL_MARGIN
inline constexpr double kNuplanEgoAccelCapMps2 = kNuplanComfortAccelMargin * kNuplanComfortMaxLonAccelMps2;

struct CosimNuplanSettings {
    std::string city_bin;  // the city's map file (map_dir; num_maps 1)
    double dt = 0.0;       // the scenario's database_interval: one shadow env step per planning iteration
    int iterations = 0;    // scenario.get_number_of_iterations(): scenario_length = iterations + the margin
    int num_agents = 64;   // the planner's num_agents: the ego and num_agents - 1 partner slots
    // the planner's env_overrides (Drive keys as YAML scalars, in its order), applied after the clean-eval profile
    std::vector<std::pair<std::string, std::string>> env_overrides;
};

// The shadow env of one nuPlan scenario: the run's settings < CLEAN_EVAL_OVERRIDES < COSIM_EVAL_OVERRIDES < the
// planner's env_overrides < its structural keys (one map, one policy agent, num_agents - 1 partner slots, external
// goals that clear only below goal_speed, the scenario's dt and length, no resampling, no termination, collisions,
// off-road and red lights ignored), with C_acc = kNuplanEgoAccelCapMps2 / ACCEL_LONG_LIMIT[1].
std::expected<CosimEnvSetup, std::string> cosim_nuplan_env_setup(const TrainerConfig &run,
                                                                 const CosimNuplanSettings &settings);

}  // namespace spc
