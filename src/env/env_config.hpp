// Everything the env module derives from the `env:` config section (sim/sim_env_config.h) before it creates workers:
//   observation_layout   drive.py num_obs and the column blocks of one observation row (via sim_api.h)
//   env_config_error     config_schema.py DriveEnvConfig constraints + env cross-field rules, then the Drive
//                        constructor and binding checks (sim_validate_env_config)
//   list_map_files       drive.py map_files + config_schema.py _validate_map_resources
//   cache_domain_map_files  drive.py cache_domain_map_files
// Failures that depend on files or workers are reported as EnvError (std::runtime_error) so callers can clean up.
#pragma once

#include "sim/sim_api.h"

#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace spc {

// A failure of the env module that is not a programming error: bad config, missing or corrupt map, failed worker.
struct EnvError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// One agent's observation row, float32; blocks in this column order: ego, context, partners, lanes, boundaries,
// traffic controls, valid counts (lane, boundary, partner, traffic control), the value head's own columns
// (env.reward_mode carl). Mirrors SimObservationLayout.
struct ObservationLayout {
    int ego_feature_count;              // 11
    int reward_coefficient_count;       // 18 with reward_conditioning, else 0
    int goal_feature_count;             // num_goals * 3
    int context_feature_count;          // reward_coefficient_count + goal_feature_count: 27 by default
    int partner_slot_count, partner_feature_count;                   // 20, 11
    int lane_slot_count, lane_feature_count;                         // 35 kept slots, 10
    int boundary_slot_count, boundary_feature_count;                 // 30 kept slots, 6
    int traffic_control_slot_count, traffic_control_feature_count;   // 4, 8 (last two columns: type and state index)
    int traffic_control_type_count, traffic_control_state_count;     // 4, 5
    int valid_count_feature_count;                                   // 4
    int critic_feature_count;                                        // carl mode: 9; human_pose_reward: 1 or 7 more
    int row_float_count;                                             // 824 by default
};
ObservationLayout observation_layout(const SimEnvConfig &env_config);

// Empty when the config is valid, else the first violated rule ("Invalid OpenGigaFlow configuration at env.<key>:
// ..." for schema rules, the reference's ValueError text for constructor rules). Training mode: eval_mode is 0.
std::string env_config_error(const SimEnvConfig &env_config);

// A resource path (a map folder or file, spc_eval's benchmark file): absolute and empty paths stay; relative ones
// resolve against $SPC_RESOURCE_ROOT when it is set and non-empty, else against this repository's root (SPC_REPO_ROOT,
// where maps/ and src/eval/benchmark.yaml are), whatever the working directory. A program copied elsewhere (the
// cluster's experiments/<run>/programs/spc_train) still names its source tree; the cluster scripts set
// SPC_RESOURCE_ROOT to the checkout they run from.
std::string resolve_resource_path(const std::string &path);

// env.map_dir as a path (resolve_resource_path).
std::string resolve_map_dir(const SimEnvConfig &env_config);

// runtime.resource_root for this process: a non-empty root becomes $SPC_RESOURCE_ROOT (and so what resolve_map_dir
// and spc_eval's benchmark file resolve against, in place of a value from the environment); an empty one changes
// nothing. spc_train and spc_eval call it once, before they validate the env section.
void set_resource_root(const std::string &resource_root);

// The sorted .bin files of the resolved map_dir (or the one .bin file it names), validated like
// _validate_map_resources: at least one map, num_maps <= available, and num_maps == available unless
// allow_map_subset. Throws EnvError.
std::vector<std::string> list_map_files(const SimEnvConfig &env_config);

// [start, end) fraction of the maps that one L3 cache domain's workers train on (vector.py cache_domain_shares).
struct CacheDomainShare {
    double start;
    double end;
};

// drive.py cache_domain_map_files: the share of map_files taken in golden-ratio spread order, returned sorted.
std::vector<std::string> cache_domain_map_files(std::span<const std::string> map_files, CacheDomainShare share);

}  // namespace spc
