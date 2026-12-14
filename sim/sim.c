/* The simulator translation unit: the simulator's sources (sim/drive/, the reference's) plus the port of the
 * reference's C binding layer behind sim/sim_api.h. Reference line numbers below are for PufferDrive at commit
 * c36636c5.
 *
 * Built by the toolchain's gcc 16 (the system gcc 15 until 2026-11-24) with the reference's floating-point flags
 * (-O3 -fwrapv -ffp-contract=off): bit-identical trajectories depend on them. See sim/CMakeLists.txt.
 */
#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* fminf and fmaxf of sim/drive become inline functions that give libm's results (see the header). */
#include "sim/inline_math.h"

/* Exactly one translation unit may include the simulator: its headers define non-static functions and have no
 * include guards. sim/drive is a system include directory, so the reference's own warnings stay out of ours. */
#include <drive.h>

/* The fast paths: their shared state (CPU check, switch to the reference, per-map side table, per-sub-environment
 * context), the AVX-512 observation functions and the fast step functions. Each replaces a function that the build
 * tree's copy of sim/drive/drive.h (<drive.h>) renames to <name>_reference (sim/CMakeLists.txt,
 * sim/override_drive_header.cmake) and runs that one whenever its context is not set up (sim_enter below). */
#include "sim/fast_map.h"
#include "sim/tape_frame.h" /* a tape sub-environment's replayed agents as the two below read them */
#include "sim/fast_observations.h"
#include "sim/fast_step.h"

#include "sim/sim_api.h"

/* ---- The config enums must keep the simulator's values (constants.h) ---- */
_Static_assert(SIM_SIMULATION_MODE_GIGAFLOW == SIMULATION_MODE_GIGAFLOW, "simulation_mode");
_Static_assert(SIM_SIMULATION_MODE_REPLAY == SIMULATION_MODE_REPLAY, "simulation_mode");
_Static_assert(SIM_INFRACTION_BEHAVIOR_IGNORE == INFRACTION_BEHAVIOR_IGNORE, "infraction behavior");
_Static_assert(SIM_INFRACTION_BEHAVIOR_STOP == INFRACTION_BEHAVIOR_STOP, "infraction behavior");
_Static_assert(SIM_CONTROL_MODE_CONTROL_VEHICLES == CONTROL_MODE_VEHICLES, "control_mode");
_Static_assert(SIM_CONTROL_MODE_CONTROL_SDC_ONLY == CONTROL_MODE_SDC_ONLY, "control_mode");
_Static_assert(SIM_CONTROLLER_STATIC == CONTROLLER_STATIC, "controller");
_Static_assert(SIM_CONTROLLER_POLICY == CONTROLLER_POLICY, "controller");
_Static_assert(SIM_CONTROLLER_REPLAY == CONTROLLER_REPLAY, "controller");
_Static_assert(SIM_CONTROLLER_IDM == CONTROLLER_IDM, "controller");
_Static_assert(SIM_CONTROLLER_PDM == CONTROLLER_PDM, "controller");
_Static_assert(SIM_NON_VEHICLE_CONTROLLER_STATIC == CONTROLLER_STATIC, "non_vehicle_controller");
_Static_assert(SIM_NON_VEHICLE_CONTROLLER_POLICY == CONTROLLER_POLICY, "non_vehicle_controller");
_Static_assert(SIM_NON_VEHICLE_CONTROLLER_REPLAY == CONTROLLER_REPLAY, "non_vehicle_controller");
_Static_assert(SIM_NON_VEHICLE_CONTROLLER_IDM == CONTROLLER_IDM, "non_vehicle_controller");
_Static_assert(SIM_NON_VEHICLE_CONTROLLER_PDM == CONTROLLER_PDM, "non_vehicle_controller");
_Static_assert(SIM_INIT_MODE_CREATE_ALL_VALID == INIT_MODE_CREATE_ALL_VALID, "init_mode");
_Static_assert(SIM_INIT_MODE_CREATE_CONTROLLABLE_TYPES == INIT_MODE_CREATE_CONTROLLABLE_TYPES, "init_mode");
_Static_assert(SIM_GOAL_REGEN_MODE_FINITE == GOAL_REGEN_FINITE, "goal_regen_mode");
_Static_assert(SIM_GOAL_REGEN_MODE_ROLLING == GOAL_REGEN_ROLLING, "goal_regen_mode");
_Static_assert(SIM_GOAL_SOURCE_ROUTE == GOAL_SOURCE_ROUTE, "goal_source");
_Static_assert(SIM_GOAL_SOURCE_MAP == GOAL_SOURCE_MAP, "goal_source");
_Static_assert(SIM_GOAL_SOURCE_GT == GOAL_SOURCE_GT, "goal_source");
_Static_assert(SIM_GOAL_SOURCE_EXTERNAL == GOAL_SOURCE_EXTERNAL, "goal_source");
_Static_assert(SIM_GOAL_SOURCE_GT_MAP == GOAL_SOURCE_GT_MAP, "goal_source");
_Static_assert(SIM_REWARD_MODE_GIGAFLOW == REWARD_MODE_GIGAFLOW, "reward_mode");
_Static_assert(SIM_REWARD_MODE_CARL == REWARD_MODE_CARL, "reward_mode");
_Static_assert(SIM_HUMAN_POSE_CRITIC_INPUTS_NONE == HUMAN_POSE_CRITIC_INPUTS_NONE, "human_pose_critic_inputs");
_Static_assert(SIM_HUMAN_POSE_CRITIC_INPUTS_FLAG == HUMAN_POSE_CRITIC_INPUTS_FLAG, "human_pose_critic_inputs");
_Static_assert(SIM_HUMAN_POSE_CRITIC_INPUTS_POSE == HUMAN_POSE_CRITIC_INPUTS_POSE, "human_pose_critic_inputs");
/* C and C++ must lay SimEnvConfig out identically: every enum field is int-sized in both languages. */
_Static_assert(sizeof(SimSimulationMode) == sizeof(int), "enum size");
_Static_assert(sizeof(SimRewardMode) == sizeof(int), "enum size");
_Static_assert(sizeof(SimNonVehicleController) == sizeof(int), "enum size");
/* vec_log and my_log treat Log as an array of floats. */
_Static_assert(sizeof(Log) % sizeof(float) == 0, "Log must hold only floats");

/* Values of Drive constructor keys the YAML does not set (drive.py:28-155 defaults, training). */
#define SIM_TRAINING_EVAL_MODE 0
#define SIM_TRAINING_NUM_EVAL_SCENARIOS 16 /* drive.py num_eval_scenarios; my_shared reads it for eval_training_render */
#define SIM_CONDITIONING_ACCEL_SCALE 1.0   /* drive.py conditioning_accel_scale */
#define SIM_USE_EXACT_EPISODE_SEED 0 /* eval_mode and eval_scenario_seeds only */
/* cosim_partner_slots, cosim_eval_semantics and conditioning_accel_scale (drive.py defaults) of every environment but
 * a co-sim's; the limits behind them at the reference's values */
static const SimCosimSettings SIM_NO_COSIM = {0, 0, SIM_CONDITIONING_ACCEL_SCALE, 0.0, 0.0, 0.0, 0.0};
/* env.brake_limit_random_max_mps2 is above -ACCEL_LONG_LIMIT[0] and at most this (twice what a car's tyres give) */
#define SIM_BRAKE_LIMIT_RANDOM_MAX_CEILING_MPS2 20.0
/* env.accel_scale_random_max is above C_acc's reference top (REWARD_BOUNDS) and at most this: 4 x 2.5 m/s^2 = 10 m/s^2,
   about what a car's tyres give */
#define SIM_ACCEL_SCALE_RANDOM_MAX_CEILING 4.0
/* The car's options (sim/README.md "The car's options"). Each key is above the value that the evaluations without a
 * co-simulation use, so that this value lies in the trained range, and at most the ceiling */
#define SIM_STEER_LIMIT_EVAL_RAD 0.55 /* MAX_STEERING_ANGLE_RAD, the decimal and not the float's double */
#define SIM_REAR_AXLE_EVAL_RATIO 0.28 /* REAR_AXLE_RATIO_EVAL, likewise */
#define SIM_STEER_LIMIT_RANDOM_MAX_CEILING_RAD 1.2         /* nuPlan's car steers by 1.05 rad */
#define SIM_LATERAL_LIMIT_RANDOM_MAX_CEILING_MPS2 12.0     /* more than a road car's tyres give */
#define SIM_SWERVE_JERK_CEILING_MPS3 40.0                  /* 12 m/s^2 in one step of 0.3 s */
#define SIM_REAR_AXLE_RANDOM_MAX_CEILING_RATIO 0.5         /* the rear bumper */
#define SIM_UNDERSTEER_RANDOM_MAX_CEILING_S2PM2 0.01       /* half the turn at 10 m/s */
#define SIM_LAG_RANDOM_MAX_CEILING_S 1.0                   /* three steps of 0.3 s */
#define SIM_STEER_OFFSET_RANDOM_MAX_CEILING_RAD 0.3        /* 17 degrees */
/* Seeds must survive the binding's non-negative int64 conversion (binding.c:19-36). */
#define SIM_SEED_LIMIT (UINT64_C(1) << 63)

/* Serialises every access to the global map cache of map_data.h (g_map_cache): init, c_close, preload, release. */
static pthread_mutex_t g_sim_map_cache_mutex = PTHREAD_MUTEX_INITIALIZER;

__attribute__((format(printf, 3, 4))) static int sim_fail(char *error, size_t error_capacity, const char *format,
                                                          ...) {
    if (error != NULL && error_capacity > 0) {
        va_list args;
        va_start(args, format);
        vsnprintf(error, error_capacity, format, args);
        va_end(args);
    }
    return -1;
}

/* ---- Derived values: drive.py Drive.__init__ (drive.py:156-447), in Python's double arithmetic ---- */

typedef struct SimDerivedConfig {
    double max_speed_mps;       /* drive.py:158: base_max_speed_mps when max_speed_mps is null */
    int obs_slots_lane_kept;    /* drive.py:362 compute_effective_road_obs_count */
    int obs_slots_boundary_kept;
    int non_vehicle_controller; /* drive.py:434-438: "auto" resolved */
} SimDerivedConfig;

/* drive.py:15-16: int(max_count * (1.0 - float(dropout))), truncating toward zero. */
static int sim_effective_road_obs_count(int max_count, double dropout) {
    return (int) ((double) max_count * (1.0 - dropout));
}

static void sim_derive_config(const SimEnvConfig *config, SimDerivedConfig *derived) {
    derived->max_speed_mps = config->max_speed_mps.has_value ? config->max_speed_mps.value : config->base_max_speed_mps;
    derived->obs_slots_lane_kept = sim_effective_road_obs_count(config->obs_slots_lane_n, config->obs_dropout_lane);
    derived->obs_slots_boundary_kept
        = sim_effective_road_obs_count(config->obs_slots_boundary_n, config->obs_dropout_boundary);
    if (config->non_vehicle_controller == SIM_NON_VEHICLE_CONTROLLER_AUTO) {
        int follows_route = config->non_sdc_controller == SIM_CONTROLLER_IDM
            || config->non_sdc_controller == SIM_CONTROLLER_PDM;
        derived->non_vehicle_controller = follows_route ? CONTROLLER_REPLAY : (int) config->non_sdc_controller;
    } else {
        derived->non_vehicle_controller = (int) config->non_vehicle_controller;
    }
}

int sim_scripted_pedestrian_slots(const SimEnvConfig *config, int agents_in_env) {
    if (!(config->scripted_pedestrian_ratio > 0.0)) {
        return 0; /* drive.py:638: ratio <= 0.0 */
    }
    /* Python's round(x, 6) rounds the exact binary value correctly to 6 decimals and parses it back; glibc's
     * printf and strtod are correctly rounded too, so this reproduces it bit for bit. */
    char text[64];
    snprintf(text, sizeof text, "%.6f", config->scripted_pedestrian_ratio * (double) agents_in_env);
    return (int) ceil(strtod(text, NULL));
}

/* ---- Observation layout and action tables ---- */

/* A key that is null is 0 in Drive: off */
static float sim_optional_f32(const SimOptionalDouble *key) {
    return key->has_value ? (float) key->value : 0.0f;
}

void sim_observation_layout(const SimEnvConfig *config, SimObservationLayout *layout) {
    SimDerivedConfig derived;
    sim_derive_config(config, &derived);
    layout->ego_feature_count = EGO_FEATURES + (config->obs_measured_motion ? MEASURED_MOTION_OBS_FEATURES : 0);
    layout->reward_coefficient_count = !config->reward_conditioning ? 0
        : NUM_REWARD_COEFS + (config->brake_limit_random_max_mps2.has_value ? BRAKE_LIMIT_OBS_FEATURES : 0)
            + (config->steer_limit_random_max_rad.has_value ? STEER_LIMIT_OBS_FEATURES : 0)
            + (config->lateral_limit_random_max_mps2.has_value ? LATERAL_LIMIT_OBS_FEATURES : 0);
    layout->goal_feature_count = config->num_goals * GOAL_FEATURES;
    layout->context_feature_count = layout->reward_coefficient_count + layout->goal_feature_count;
    layout->partner_slot_count = config->obs_slots_partners_n;
    layout->partner_feature_count = PARTNER_ROW_FEATURES;
    layout->lane_slot_count = derived.obs_slots_lane_kept;
    layout->lane_feature_count = LANE_ROW_FEATURES;
    layout->boundary_slot_count = derived.obs_slots_boundary_kept;
    layout->boundary_feature_count = BOUNDARY_FEATURES;
    layout->traffic_control_slot_count = config->obs_slots_traffic_controls_n;
    layout->traffic_control_feature_count
        = TRAFFIC_CONTROL_FEATURES + (config->obs_traffic_light_yellow_remaining ? TRAFFIC_CONTROL_YELLOW_REMAINING_FEATURES : 0);
    layout->traffic_control_type_count = NUM_TRAFFIC_CONTROL_TYPES;
    layout->traffic_control_state_count = NUM_TRAFFIC_CONTROL_STATES;
    layout->valid_count_feature_count = OBS_VALID_COUNT_FEATURES;
    layout->critic_feature_count = config->reward_mode == SIM_REWARD_MODE_CARL ? CARL_CRITIC_FEATURES : 0;
    if (config->human_pose_reward > 0.0) {
        layout->critic_feature_count
            += config->human_pose_critic_inputs == SIM_HUMAN_POSE_CRITIC_INPUTS_POSE   ? HUMAN_POSE_CRITIC_POSE_FEATURES
            : config->human_pose_critic_inputs == SIM_HUMAN_POSE_CRITIC_INPUTS_FLAG ? HUMAN_POSE_CRITIC_FLAG_FEATURES
                                                                                    : 0;
    }
    layout->row_float_count = layout->ego_feature_count + layout->context_feature_count
        + layout->partner_slot_count * layout->partner_feature_count
        + layout->lane_slot_count * layout->lane_feature_count
        + layout->boundary_slot_count * layout->boundary_feature_count
        + layout->traffic_control_slot_count * layout->traffic_control_feature_count + layout->valid_count_feature_count
        + layout->critic_feature_count;

    /* The simulator's own size formula (drive.h compute_observation_size) must agree: it sizes what c_step writes. */
    Drive probe;
    memset(&probe, 0, sizeof probe);
    probe.obs_slots_partners_n = config->obs_slots_partners_n;
    probe.obs_slots_lane_kept = derived.obs_slots_lane_kept;
    probe.obs_slots_boundary_kept = derived.obs_slots_boundary_kept;
    probe.obs_slots_traffic_controls_n = config->obs_slots_traffic_controls_n;
    probe.obs_traffic_light_yellow_remaining = (int) config->obs_traffic_light_yellow_remaining;
    probe.reward_conditioning = (int) config->reward_conditioning;
    probe.brake_limit_random_max_mps2 = sim_optional_f32(&config->brake_limit_random_max_mps2);
    probe.steer_limit_random_max_rad = sim_optional_f32(&config->steer_limit_random_max_rad);
    probe.lateral_limit_random_max_mps2 = sim_optional_f32(&config->lateral_limit_random_max_mps2);
    probe.obs_measured_motion = (int) config->obs_measured_motion;
    probe.num_goals = config->num_goals;
    probe.reward_mode = (int) config->reward_mode;
    probe.human_pose_reward = (float) config->human_pose_reward;
    probe.human_pose_critic_inputs = (int) config->human_pose_critic_inputs;
    if (compute_observation_size(&probe) != layout->row_float_count) {
        fprintf(stderr, "sim_observation_layout: row size %d differs from compute_observation_size %d\n",
                layout->row_float_count, compute_observation_size(&probe));
        abort();
    }
}

int sim_action_float_count(void) {
    return 2;
}

const float *sim_jerk_long_values(int *count) {
    *count = NUM_JERK_LONG_ACTIONS;
    return JERK_LONG;
}

const float *sim_jerk_lat_values(int *count) {
    *count = NUM_JERK_LAT_ACTIONS;
    return JERK_LAT;
}

_Static_assert(NUM_JERK_LONG_ACTIONS * NUM_JERK_LAT_ACTIONS + NUM_SWERVE_ACTIONS == SIM_DISCRETE_ACTIONS_MAX,
               "SIM_DISCRETE_ACTIONS_MAX");

int sim_discrete_action_count(const SimEnvConfig *config) {
    return NUM_JERK_LONG_ACTIONS * NUM_JERK_LAT_ACTIONS + (config->swerve_jerk_mps3.has_value ? NUM_SWERVE_ACTIONS : 0);
}

float sim_jerk_lat_scale(const SimEnvConfig *config) {
    return config->swerve_jerk_mps3.has_value ? (float) config->swerve_jerk_mps3.value
                                              : JERK_LAT[NUM_JERK_LAT_ACTIONS - 1];
}

void sim_discrete_action_jerks(const SimEnvConfig *config, float *jerks) {
    const int product = NUM_JERK_LONG_ACTIONS * NUM_JERK_LAT_ACTIONS;
    for (int class_idx = 0; class_idx < product; class_idx++) {
        jerks[2 * class_idx] = JERK_LONG[class_idx / NUM_JERK_LAT_ACTIONS];
        jerks[2 * class_idx + 1] = JERK_LAT[class_idx % NUM_JERK_LAT_ACTIONS];
    }
    for (int class_idx = product; class_idx < sim_discrete_action_count(config); class_idx++) {
        const int swerve_idx = class_idx - product;
        jerks[2 * class_idx] = SWERVE_JERK_LONG[swerve_idx / 2];
        jerks[2 * class_idx + 1] = swerve_idx % 2 == 0 ? -sim_jerk_lat_scale(config) : sim_jerk_lat_scale(config);
    }
}

void sim_discrete_action_table(const SimEnvConfig *config, float *table) {
    const float long_negative_scale = -JERK_LONG[0];
    const float long_positive_scale = JERK_LONG[NUM_JERK_LONG_ACTIONS - 1];
    const float lat_scale = sim_jerk_lat_scale(config);
    sim_discrete_action_jerks(config, table);
    for (int class_idx = 0; class_idx < sim_discrete_action_count(config); class_idx++) {
        float jerk_long = table[2 * class_idx];
        table[2 * class_idx] = jerk_long < 0.0f ? jerk_long / long_negative_scale : jerk_long / long_positive_scale;
        table[2 * class_idx + 1] /= lat_scale;
    }
}

/* ---- Validation ---- */

static int sim_enum_in_range(int value, int first, int last) {
    return value >= first && value <= last;
}

int sim_validate_env_config(const SimEnvConfig *config, char *error, size_t error_capacity) {
    const SimEnvConfig *c = config;
    SimDerivedConfig derived;
    sim_derive_config(c, &derived);

    /* Enum values (drive.py's dict lookups would raise KeyError on unknown option strings). */
    if (!sim_enum_in_range((int) c->simulation_mode, SIM_SIMULATION_MODE_GIGAFLOW, SIM_SIMULATION_MODE_REPLAY)
        || !sim_enum_in_range((int) c->collision_behavior, SIM_INFRACTION_BEHAVIOR_IGNORE, SIM_INFRACTION_BEHAVIOR_STOP)
        || !sim_enum_in_range((int) c->offroad_behavior, SIM_INFRACTION_BEHAVIOR_IGNORE, SIM_INFRACTION_BEHAVIOR_STOP)
        || !sim_enum_in_range((int) c->traffic_light_behavior, SIM_INFRACTION_BEHAVIOR_IGNORE,
                              SIM_INFRACTION_BEHAVIOR_STOP)
        || !sim_enum_in_range((int) c->stop_sign_behavior, SIM_INFRACTION_BEHAVIOR_IGNORE, SIM_INFRACTION_BEHAVIOR_STOP)
        || !sim_enum_in_range((int) c->control_mode, SIM_CONTROL_MODE_CONTROL_VEHICLES,
                              SIM_CONTROL_MODE_CONTROL_SDC_ONLY)
        || !sim_enum_in_range((int) c->sdc_controller, SIM_CONTROLLER_STATIC, SIM_CONTROLLER_PDM)
        || !sim_enum_in_range((int) c->non_sdc_controller, SIM_CONTROLLER_STATIC, SIM_CONTROLLER_PDM)
        || !sim_enum_in_range((int) c->non_vehicle_controller, SIM_NON_VEHICLE_CONTROLLER_AUTO,
                              SIM_NON_VEHICLE_CONTROLLER_PDM)
        || !sim_enum_in_range((int) c->init_mode, SIM_INIT_MODE_CREATE_ALL_VALID,
                              SIM_INIT_MODE_CREATE_CONTROLLABLE_TYPES)
        || !sim_enum_in_range((int) c->goal_regen_mode, SIM_GOAL_REGEN_MODE_FINITE, SIM_GOAL_REGEN_MODE_ROLLING)
        || !sim_enum_in_range((int) c->goal_source, SIM_GOAL_SOURCE_ROUTE, SIM_GOAL_SOURCE_GT_MAP)
        || !sim_enum_in_range((int) c->reward_mode, SIM_REWARD_MODE_GIGAFLOW, SIM_REWARD_MODE_CARL)) {
        return sim_fail(error, error_capacity, "an enum option of the env config holds an unknown value");
    }
    if (memchr(c->map_dir, '\0', SIM_PATH_CAPACITY) == NULL) {
        return sim_fail(error, error_capacity, "map_dir is not NUL-terminated within SIM_PATH_CAPACITY");
    }

    /* drive.py Drive.__init__ (drive.py:156-447), double arithmetic, in its order. */
    if (!(0.0 <= c->spawn_lateral_offset_max_frac && c->spawn_lateral_offset_max_frac <= 1.0)) {
        return sim_fail(error, error_capacity, "spawn_lateral_offset_max_frac must be in [0, 1], got %g",
                        c->spawn_lateral_offset_max_frac);
    }
    if (!(0.0 <= c->spawn_heading_max_deg && c->spawn_heading_max_deg <= 180.0)) {
        return sim_fail(error, error_capacity, "spawn_heading_max_deg must be in [0, 180], got %g",
                        c->spawn_heading_max_deg);
    }
    if (c->pose_noise_xy_m < 0.0 || c->pose_noise_yaw_deg < 0.0) {
        return sim_fail(error, error_capacity, "pose noise must be >= 0, got xy %g, yaw %g", c->pose_noise_xy_m,
                        c->pose_noise_yaw_deg);
    }
    if (!(0.0 <= c->speed_limit_random_prob && c->speed_limit_random_prob <= 1.0)) {
        return sim_fail(error, error_capacity, "speed_limit_random_prob must be in [0, 1], got %g",
                        c->speed_limit_random_prob);
    }
    if (!isfinite(c->speed_limit_random_delta_mps) || c->speed_limit_random_delta_mps < 0.0) {
        return sim_fail(error, error_capacity, "speed_limit_random_delta_mps must be finite and >= 0, got %g",
                        c->speed_limit_random_delta_mps);
    }
    if (!(0.0 < c->speed_limit_random_min_mps && c->speed_limit_random_min_mps <= c->speed_limit_random_max_mps
          && c->speed_limit_random_max_mps < INFINITY)) {
        return sim_fail(error, error_capacity,
                        "speed_limit_random_min_mps/max_mps must satisfy 0 < min <= max, got %g / %g",
                        c->speed_limit_random_min_mps, c->speed_limit_random_max_mps);
    }
    if (!isfinite(c->conditioning_speed_scale) || c->conditioning_speed_scale < 1.0) {
        return sim_fail(error, error_capacity, "conditioning_speed_scale must be finite and >= 1, got %g",
                        c->conditioning_speed_scale);
    }
    if (!(0.0 < c->traffic_light_green_min_s && c->traffic_light_green_min_s <= 10.0)
        || !(0.0 < c->traffic_light_yellow_min_s && c->traffic_light_yellow_min_s <= c->traffic_light_yellow_max_s
             && c->traffic_light_yellow_max_s < INFINITY)) {
        return sim_fail(error, error_capacity,
                        "traffic light cycle: need 0 < traffic_light_green_min_s <= 10 and 0 < yellow_min <= "
                        "yellow_max. Got: %g, %g, %g",
                        c->traffic_light_green_min_s, c->traffic_light_yellow_min_s, c->traffic_light_yellow_max_s);
    }
    if (c->replay_expert_agents != 0 && c->replay_expert_agents != 1) {
        return sim_fail(error, error_capacity, "replay_expert_agents must be 0 or 1. Got: %d", c->replay_expert_agents);
    }
    if (c->preload_map_cache && !c->use_map_cache) {
        return sim_fail(error, error_capacity, "preload_map_cache requires use_map_cache to be true");
    }
    if (!isfinite(c->scripted_pedestrian_ratio) || c->scripted_pedestrian_ratio < 0.0) {
        return sim_fail(error, error_capacity, "scripted_pedestrian_ratio must be finite and >= 0. Got: %g",
                        c->scripted_pedestrian_ratio);
    }
    if (c->scripted_pedestrian_ratio > 0.0 && c->simulation_mode != SIM_SIMULATION_MODE_GIGAFLOW) {
        return sim_fail(error, error_capacity,
                        "scripted_pedestrian_ratio > 0 needs gigaflow simulation_mode without cosim_partner_slots");
    }
    if (c->goal_source == SIM_GOAL_SOURCE_EXTERNAL && c->simulation_mode != SIM_SIMULATION_MODE_GIGAFLOW) {
        return sim_fail(error, error_capacity,
                        "goal_source 'external' is only supported in gigaflow simulation_mode (co-sim)");
    }
    if (!(0.0 < c->pdm_horizon_s && c->pdm_horizon_s < INFINITY)) {
        return sim_fail(error, error_capacity, "pdm_horizon_s must be finite and > 0. Got: %g", c->pdm_horizon_s);
    }
    if ((c->sdc_controller == SIM_CONTROLLER_PDM || c->non_sdc_controller == SIM_CONTROLLER_PDM)
        && c->simulation_mode == SIM_SIMULATION_MODE_GIGAFLOW && c->goal_source != SIM_GOAL_SOURCE_ROUTE) {
        return sim_fail(error, error_capacity,
                        "the pdm controller follows the agent's route: gigaflow needs goal_source 'route'");
    }
    if (!isfinite(c->obs_norm_speed_mps) || c->obs_norm_speed_mps <= 0.0) {
        return sim_fail(error, error_capacity, "obs_norm_speed_mps must be finite and > 0. Got: %g",
                        c->obs_norm_speed_mps);
    }
    if (!isfinite(c->red_light_train_front_margin_m) || c->red_light_train_front_margin_m < 0.0) {
        return sim_fail(error, error_capacity, "red_light_train_front_margin_m must be finite and >= 0. Got: %g",
                        c->red_light_train_front_margin_m);
    }
    if (!isfinite(c->obs_partner_split_length_m) || c->obs_partner_split_length_m < 0.0) {
        return sim_fail(error, error_capacity, "obs_partner_split_length_m must be finite and >= 0. Got: %g",
                        c->obs_partner_split_length_m);
    }
    if (!(0.0 <= c->obs_lane_width_clip_min_m && c->obs_lane_width_clip_min_m < INFINITY)
        || !(0.0 <= c->obs_lane_width_clip_max_m && c->obs_lane_width_clip_max_m < INFINITY)
        || (c->obs_lane_width_clip_max_m > 0.0 && c->obs_lane_width_clip_min_m > c->obs_lane_width_clip_max_m)) {
        return sim_fail(error, error_capacity,
                        "obs_lane_width_clip_min_m/max_m must be finite, >= 0 and min <= max (max 0 disables), got "
                        "%g / %g",
                        c->obs_lane_width_clip_min_m, c->obs_lane_width_clip_max_m);
    }
    if (c->eval_standstill_jerk_deadband_mps3 < 0.0) {
        return sim_fail(error, error_capacity, "eval_standstill_jerk_deadband_mps3 must be >= 0. Got: %g",
                        c->eval_standstill_jerk_deadband_mps3);
    }
    if (!(0.0 <= c->obs_dropout_lane && c->obs_dropout_lane <= 1.0 && 0.0 <= c->obs_dropout_boundary
          && c->obs_dropout_boundary <= 1.0)) {
        return sim_fail(error, error_capacity, "obs_dropout_lane and obs_dropout_boundary must be within [0, 1]");
    }
    if (c->obs_slots_lane_n < 0 || c->obs_slots_boundary_n < 0) {
        return sim_fail(error, error_capacity, "obs_slots_lane_n and obs_slots_boundary_n must be >= 0");
    }

    /* binding.c my_shared (binding.c:253-268). */
    if (c->min_agents_per_env <= 0 || c->max_agents_per_env <= 0) {
        return sim_fail(error, error_capacity, "min_agents_per_env and max_agents_per_env must be > 0");
    }
    if (c->min_agents_per_env > c->max_agents_per_env) {
        return sim_fail(error, error_capacity, "min_agents_per_env must be <= max_agents_per_env");
    }
    if (c->simulation_mode == SIM_SIMULATION_MODE_GIGAFLOW && c->num_agents < c->min_agents_per_env) {
        return sim_fail(error, error_capacity, "num_agents must be >= min_agents_per_env");
    }
    if (c->eval_training_render && c->num_agents < c->max_agents_per_env) {
        return sim_fail(error, error_capacity, "eval_training_render requires num_agents >= max_agents_per_env");
    }

    /* binding.c my_init (binding.c:483-681): the same values after the float conversions the binding applies. */
    float green_min_s = (float) c->traffic_light_green_min_s;
    float yellow_min_s = (float) c->traffic_light_yellow_min_s;
    float yellow_max_s = (float) c->traffic_light_yellow_max_s;
    if (!(green_min_s > 0.0f) || green_min_s > TL_DEFAULT_GREEN_DURATION || !(yellow_min_s > 0.0f)
        || !(yellow_max_s >= yellow_min_s) || !isfinite(yellow_max_s)) {
        return sim_fail(error, error_capacity,
                        "traffic light cycle: need 0 < green_min <= 10 and 0 < yellow_min <= yellow_max");
    }
    float goal_heading_max_deg = (float) c->goal_heading_max_deg;
    if (goal_heading_max_deg < 0.0f || goal_heading_max_deg > 180.0f) {
        return sim_fail(error, error_capacity, "goal_heading_max_deg must be in [0, 180]. Got: %d",
                        (int) goal_heading_max_deg);
    }
    if (!(c->turn_gate_share >= 0.0 && c->turn_gate_share <= 1.0)) {
        return sim_fail(error, error_capacity, "turn_gate_share must be in [0, 1]");
    }
    if (!(c->turn_gate_radius_max >= REWARD_BOUNDS[REWARD_COEF_GOAL_RADIUS].min_val
          && c->turn_gate_radius_max <= REWARD_BOUNDS[REWARD_COEF_GOAL_RADIUS].max_val)) {
        return sim_fail(error, error_capacity, "turn_gate_radius_max must be in [%g, %g]",
                        (double) REWARD_BOUNDS[REWARD_COEF_GOAL_RADIUS].min_val,
                        (double) REWARD_BOUNDS[REWARD_COEF_GOAL_RADIUS].max_val);
    }
    if (c->turn_gate_share > 0.0 && c->num_goals < 2) {
        return sim_fail(error, error_capacity, "turn_gate_share needs num_goals >= 2: a gate and the goal behind it");
    }
    if (c->num_goals < 1 || c->num_goals > MAX_GOALS) {
        return sim_fail(error, error_capacity, "num_goals must be in [1, %d]. Got: %d", MAX_GOALS, c->num_goals);
    }
    if (c->parking_goal_share.has_value && !(c->parking_goal_share.value >= 0.0 && c->parking_goal_share.value <= 1.0)) {
        return sim_fail(error, error_capacity, "parking_goal_share must be null or in [0, 1]");
    }
    if (c->brake_limit_random_max_mps2.has_value
        && !(c->brake_limit_random_max_mps2.value > (double) -ACCEL_LONG_LIMIT[0]
             && c->brake_limit_random_max_mps2.value <= SIM_BRAKE_LIMIT_RANDOM_MAX_CEILING_MPS2)) {
        return sim_fail(error, error_capacity, "brake_limit_random_max_mps2 must be null or above %g and at most %g",
                        (double) -ACCEL_LONG_LIMIT[0], SIM_BRAKE_LIMIT_RANDOM_MAX_CEILING_MPS2);
    }
    if (c->accel_scale_random_max.has_value
        && !(c->accel_scale_random_max.value > (double) REWARD_BOUNDS[REWARD_COEF_ACC].max_val
             && c->accel_scale_random_max.value <= SIM_ACCEL_SCALE_RANDOM_MAX_CEILING)) {
        return sim_fail(error, error_capacity, "accel_scale_random_max must be null or above %g and at most %g",
                        (double) REWARD_BOUNDS[REWARD_COEF_ACC].max_val, SIM_ACCEL_SCALE_RANDOM_MAX_CEILING);
    }
    /* the car's options (ours): above the first value, at most the second */
    const struct {
        const char *name;
        const SimOptionalDouble *key;
        double above, at_most;
    } car_options[] = {
        {"steer_limit_random_max_rad", &c->steer_limit_random_max_rad, SIM_STEER_LIMIT_EVAL_RAD,
         SIM_STEER_LIMIT_RANDOM_MAX_CEILING_RAD},
        {"lateral_limit_random_max_mps2", &c->lateral_limit_random_max_mps2, (double) ACCEL_LAT_LIMIT[1],
         SIM_LATERAL_LIMIT_RANDOM_MAX_CEILING_MPS2},
        {"swerve_jerk_mps3", &c->swerve_jerk_mps3, (double) JERK_LAT[NUM_JERK_LAT_ACTIONS - 1],
         SIM_SWERVE_JERK_CEILING_MPS3},
        {"rear_axle_random_max_ratio", &c->rear_axle_random_max_ratio, SIM_REAR_AXLE_EVAL_RATIO,
         SIM_REAR_AXLE_RANDOM_MAX_CEILING_RATIO},
        {"understeer_random_max_s2pm2", &c->understeer_random_max_s2pm2, 0.0, SIM_UNDERSTEER_RANDOM_MAX_CEILING_S2PM2},
        {"steer_lag_random_max_s", &c->steer_lag_random_max_s, 0.0, SIM_LAG_RANDOM_MAX_CEILING_S},
        {"accel_lag_random_max_s", &c->accel_lag_random_max_s, 0.0, SIM_LAG_RANDOM_MAX_CEILING_S},
        {"steer_offset_random_max_rad", &c->steer_offset_random_max_rad, 0.0, SIM_STEER_OFFSET_RANDOM_MAX_CEILING_RAD},
    };
    for (size_t i = 0; i < sizeof car_options / sizeof car_options[0]; i++) {
        if (car_options[i].key->has_value
            && !(car_options[i].key->value > car_options[i].above && car_options[i].key->value <= car_options[i].at_most)) {
            return sim_fail(error, error_capacity, "%s must be null or above %g and at most %g", car_options[i].name,
                            car_options[i].above, car_options[i].at_most);
        }
    }
    if (c->grip_circle && !c->brake_limit_random_max_mps2.has_value) {
        return sim_fail(error, error_capacity,
                        "grip_circle needs brake_limit_random_max_mps2: the circle's radius is the car's strongest braking");
    }
    if (!(c->wreck_clear_share >= 0.0 && c->wreck_clear_share <= 1.0)) {
        return sim_fail(error, error_capacity, "wreck_clear_share must be in [0, 1]");
    }
    float max_speed_mps = (float) derived.max_speed_mps;
    if (!(max_speed_mps > 0.0f) || !isfinite(max_speed_mps)) {
        return sim_fail(error, error_capacity, "max_speed_mps must be a positive finite float");
    }
    float speed_limit_random_prob = (float) c->speed_limit_random_prob;
    float speed_limit_random_delta_mps = (float) c->speed_limit_random_delta_mps;
    float speed_limit_random_min_mps = (float) c->speed_limit_random_min_mps;
    float speed_limit_random_max_mps = (float) c->speed_limit_random_max_mps;
    if (!(speed_limit_random_prob >= 0.0f && speed_limit_random_prob <= 1.0f)) {
        return sim_fail(error, error_capacity, "speed_limit_random_prob must be in [0, 1]");
    }
    if (!(speed_limit_random_delta_mps >= 0.0f) || !isfinite(speed_limit_random_delta_mps)) {
        return sim_fail(error, error_capacity, "speed_limit_random_delta_mps must be finite and >= 0");
    }
    if (!(speed_limit_random_min_mps > 0.0f && speed_limit_random_min_mps <= speed_limit_random_max_mps)
        || !isfinite(speed_limit_random_max_mps)) {
        return sim_fail(error, error_capacity, "speed limit clip must satisfy 0 < min <= max (finite)");
    }
    float conditioning_speed_scale = (float) c->conditioning_speed_scale;
    if (!(conditioning_speed_scale >= 1.0f) || !isfinite(conditioning_speed_scale)) {
        return sim_fail(error, error_capacity, "conditioning_speed_scale must be finite and >= 1");
    }
    if (c->stagger_first_episode
        && (c->init_step_min_horizon < 1 || c->init_step + c->init_step_min_horizon > c->scenario_length)) {
        return sim_fail(error, error_capacity,
                        "stagger_first_episode needs 1 <= init_step_min_horizon <= scenario_length - init_step");
    }
    float pdm_horizon_s = (float) c->pdm_horizon_s;
    if (!(pdm_horizon_s > 0.0f) || !isfinite(pdm_horizon_s)) {
        return sim_fail(error, error_capacity, "pdm_horizon_s must be a positive finite float");
    }
    float red_light_train_front_margin_m = (float) c->red_light_train_front_margin_m;
    if (!(red_light_train_front_margin_m >= 0.0f) || !isfinite(red_light_train_front_margin_m)) {
        return sim_fail(error, error_capacity, "red_light_train_front_margin_m must be finite and >= 0");
    }
    float obs_partner_split_length_m = (float) c->obs_partner_split_length_m;
    if (!(obs_partner_split_length_m >= 0.0f) || !isfinite(obs_partner_split_length_m)) {
        return sim_fail(error, error_capacity, "obs_partner_split_length_m must be finite and >= 0");
    }
    float lane_width_clip_min_m = (float) c->obs_lane_width_clip_min_m;
    float lane_width_clip_max_m = (float) c->obs_lane_width_clip_max_m;
    if (!(lane_width_clip_min_m >= 0.0f) || !isfinite(lane_width_clip_min_m) || !(lane_width_clip_max_m >= 0.0f)
        || !isfinite(lane_width_clip_max_m)
        || (lane_width_clip_max_m > 0.0f && lane_width_clip_min_m > lane_width_clip_max_m)) {
        return sim_fail(error, error_capacity, "obs_lane_width_clip_min_m/max_m must be finite, >= 0 and min <= max");
    }
    float partner_blindness_prob = (float) c->partner_blindness_prob;
    float partner_blindness_prob_min = (float) c->partner_blindness_prob_min;
    if (!(partner_blindness_prob_min >= 0.0f && partner_blindness_prob_min <= partner_blindness_prob)) {
        return sim_fail(error, error_capacity, "partner_blindness_prob_min must be within [0, partner_blindness_prob]");
    }
    /* CaRL mode (ours): a strength above 1 would turn a factor negative */
    const struct {
        const char *name;
        double value;
    } carl_strengths[] = {
        {"carl_lane_center_strength", c->carl_lane_center_strength},
        {"carl_wrong_way_strength", c->carl_wrong_way_strength},
        {"carl_overspeed_strength", c->carl_overspeed_strength},
        {"carl_reverse_strength", c->carl_reverse_strength},
        {"carl_comfort_strength", c->carl_comfort_strength},
    };
    for (size_t k = 0; k < sizeof carl_strengths / sizeof carl_strengths[0]; k++) {
        if (!(carl_strengths[k].value >= 0.0 && carl_strengths[k].value <= 1.0)) {
            return sim_fail(error, error_capacity, "%s must be within [0, 1], got %g", carl_strengths[k].name,
                            carl_strengths[k].value);
        }
    }
    if (!(c->carl_terminal_penalty >= 0.0) || !isfinite(c->carl_terminal_penalty)) {
        return sim_fail(error, error_capacity, "carl_terminal_penalty must be finite and >= 0");
    }
    if (!(c->carl_velocity_reward >= 0.0) || !isfinite(c->carl_velocity_reward)) {
        return sim_fail(error, error_capacity, "carl_velocity_reward must be finite and >= 0");
    }
    if (!(c->carl_share_length_m >= 0.0) || !isfinite(c->carl_share_length_m)) {
        return sim_fail(error, error_capacity, "carl_share_length_m must be finite and >= 0");
    }
    if (!(c->human_pose_reward >= 0.0) || !isfinite(c->human_pose_reward)) {
        return sim_fail(error, error_capacity, "human_pose_reward must be finite and >= 0");
    }
    if (!(c->human_pose_reward_radius_m > 0.0) || !isfinite(c->human_pose_reward_radius_m)
        || !(c->human_pose_reward_along_radius_m > 0.0) || !isfinite(c->human_pose_reward_along_radius_m)) {
        return sim_fail(error, error_capacity,
                        "human_pose_reward_radius_m and human_pose_reward_along_radius_m must be finite and > 0");
    }
    if (c->human_pose_critic_inputs != SIM_HUMAN_POSE_CRITIC_INPUTS_NONE
        && c->human_pose_critic_inputs != SIM_HUMAN_POSE_CRITIC_INPUTS_FLAG
        && c->human_pose_critic_inputs != SIM_HUMAN_POSE_CRITIC_INPUTS_POSE) {
        return sim_fail(error, error_capacity, "human_pose_critic_inputs must be none, flag or pose");
    }
    return 0;
}

/* ---- One sub-environment: binding.c my_init (binding.c:483-692) ---- */

/* my_reseed (binding.c:38-43). */
static void sim_reseed(Drive *env, uint64_t seed) {
    env->init_seed = seed;
    rng_seed(&env->seed_stream_rng, seed);
    env->timestep = -1; /* defeats c_reset's timestep==0 fast path so the new stream regenerates the episode */
}

/* Fills env from the config like my_init does from drive.py's kwargs: every field of my_init except the map's name,
 * and nothing that reads a map. eval_mode: the Drive constructor's eval_mode (0 training, 1 benchmark evaluation).
 * sim_init_drive runs init() on the result; a tape environment (sim/replay_tape.h) takes its maps and scenarios from a
 * store instead. */
static int sim_fill_drive_config(Drive *env, const SimEnvConfig *c, const SimCosimSettings *cosim, int eval_mode,
                                 int use_exact_episode_seed, int max_agents, uint64_t seed, char *error,
                                 size_t error_capacity) {
    if (sim_validate_env_config(c, error, error_capacity) != 0) {
        return -1;
    }
    if (seed >= SIM_SEED_LIMIT) {
        return sim_fail(error, error_capacity, "seed must be a non-negative 63-bit integer");
    }
    SimDerivedConfig derived;
    sim_derive_config(c, &derived);

    env->reward_goal = (float) c->reward_goal;
    env->reward_collision = (float) c->reward_collision;
    env->reward_offroad = (float) c->reward_offroad;
    env->reward_comfort = (float) c->reward_comfort;
    env->reward_lane_align = (float) c->reward_lane_align;
    env->reward_vel_align = (float) c->reward_vel_align;
    env->reward_lane_center = (float) c->reward_lane_center;
    env->reward_center_bias = (float) c->reward_center_bias;
    env->reward_velocity = (float) c->reward_velocity;
    env->reward_reverse = (float) c->reward_reverse;
    env->reward_stop_line = (float) c->reward_stop_line;
    env->reward_timestep = (float) c->reward_timestep;
    env->reward_overspeed = (float) c->reward_overspeed;
    env->reward_mode = (int) c->reward_mode;
    env->carl_strength[CARL_LANE_CENTER] = (float) c->carl_lane_center_strength;
    env->carl_strength[CARL_WRONG_WAY] = (float) c->carl_wrong_way_strength;
    env->carl_strength[CARL_OVERSPEED] = (float) c->carl_overspeed_strength;
    env->carl_strength[CARL_REVERSE] = (float) c->carl_reverse_strength;
    env->carl_comfort_strength = (float) c->carl_comfort_strength;
    env->carl_terminal_penalty = (float) c->carl_terminal_penalty;
    env->carl_gigaflow_penalties = (int) c->carl_gigaflow_penalties;
    env->carl_velocity_reward = (float) c->carl_velocity_reward;
    env->carl_share_length_m = (float) c->carl_share_length_m;
    env->human_pose_reward = (float) c->human_pose_reward;
    env->human_pose_reward_radius_m = (float) c->human_pose_reward_radius_m;
    env->human_pose_reward_along_radius_m = (float) c->human_pose_reward_along_radius_m;
    env->human_pose_critic_inputs = (int) c->human_pose_critic_inputs;
    env->collision_behavior = (int) c->collision_behavior;
    env->offroad_behavior = (int) c->offroad_behavior;
    env->disable_red_light_infractions = (int) c->disable_red_light_infractions;
    env->disable_stop_sign_infractions = (int) c->disable_stop_sign_infractions;
    env->traffic_light_green_min_s = (float) c->traffic_light_green_min_s;
    env->traffic_light_yellow_min_s = (float) c->traffic_light_yellow_min_s;
    env->traffic_light_yellow_max_s = (float) c->traffic_light_yellow_max_s;
    env->traffic_light_behavior = (int) c->traffic_light_behavior;
    env->stop_sign_behavior = (int) c->stop_sign_behavior;
    env->use_map_cache = (int) c->use_map_cache;
    env->use_neighbor_cache = (int) c->use_neighbor_cache;
    sim_reseed(env, seed);
    env->use_exact_episode_seed = use_exact_episode_seed;
    env->goal_radius = (float) c->goal_radius;
    env->min_goal_spacing = (float) c->min_goal_spacing;
    env->max_goal_spacing = (float) c->max_goal_spacing;
    env->goal_heading_max_deg = (float) c->goal_heading_max_deg;
    env->turn_gate_share = (float) c->turn_gate_share;
    env->turn_gate_radius_max = (float) c->turn_gate_radius_max;
    env->num_goals = c->num_goals;
    env->goal_regen_mode = (int) c->goal_regen_mode;
    env->goal_source = (int) c->goal_source;
    env->obs_slots_boundary_n = c->obs_slots_boundary_n;
    env->obs_slots_lane_n = c->obs_slots_lane_n;
    env->obs_slots_partners_n = c->obs_slots_partners_n;
    env->obs_slots_traffic_controls_n = c->obs_slots_traffic_controls_n;
    env->obs_traffic_light_yellow_remaining = (int) c->obs_traffic_light_yellow_remaining;
    env->traffic_lights_enabled = (int) c->traffic_lights_enabled;
    env->stop_signs_enabled = (int) c->stop_signs_enabled;
    env->obs_lane_stride = c->obs_lane_stride;
    env->obs_boundary_stride = c->obs_boundary_stride;
    env->obs_stride_merge_segments = (int) c->obs_stride_merge_segments;
    env->dt = (float) c->dt;
    env->base_max_speed_mps = (float) c->base_max_speed_mps;
    env->max_speed_mps = (float) derived.max_speed_mps;
    env->spawn_lateral_offset_max_frac = (float) c->spawn_lateral_offset_max_frac;
    env->spawn_heading_max_deg = (float) c->spawn_heading_max_deg;
    env->pose_noise_xy_m = (float) c->pose_noise_xy_m;
    /* binding.c:561, float arithmetic evaluated left to right */
    env->pose_noise_yaw_rad = (float) c->pose_noise_yaw_deg * (float) M_PI / 180.0f;
    env->speed_limit_random_prob = (float) c->speed_limit_random_prob;
    env->speed_limit_random_delta_mps = (float) c->speed_limit_random_delta_mps;
    env->speed_limit_random_min_mps = (float) c->speed_limit_random_min_mps;
    env->speed_limit_random_max_mps = (float) c->speed_limit_random_max_mps;
    env->goal_speed = (float) c->goal_speed;
    env->conditioning_accel_scale = (float) cosim->conditioning_accel_scale;
    env->conditioning_speed_scale = (float) c->conditioning_speed_scale;
    env->brake_limit_random_max_mps2
        = c->brake_limit_random_max_mps2.has_value ? (float) c->brake_limit_random_max_mps2.value : 0.0f;
    env->brake_limit_eval_mps2 = cosim->brake_limit_mps2 > 0.0 ? (float) cosim->brake_limit_mps2 : -ACCEL_LONG_LIMIT[0];
    env->accel_scale_random_max = c->accel_scale_random_max.has_value ? (float) c->accel_scale_random_max.value : 0.0f;
    env->steer_limit_random_max_rad = sim_optional_f32(&c->steer_limit_random_max_rad);
    env->steer_limit_eval_rad = cosim->steer_limit_rad > 0.0 ? (float) cosim->steer_limit_rad : MAX_STEERING_ANGLE_RAD;
    env->lateral_limit_random_max_mps2 = sim_optional_f32(&c->lateral_limit_random_max_mps2);
    env->lateral_limit_eval_mps2
        = cosim->lateral_limit_mps2 > 0.0 ? (float) cosim->lateral_limit_mps2 : ACCEL_LAT_LIMIT[1];
    env->swerve_jerk_mps3 = sim_optional_f32(&c->swerve_jerk_mps3);
    env->grip_circle = (int) c->grip_circle;
    env->rear_axle_random_max_ratio = sim_optional_f32(&c->rear_axle_random_max_ratio);
    env->understeer_random_max_s2pm2 = sim_optional_f32(&c->understeer_random_max_s2pm2);
    env->understeer_eval_s2pm2 = (float) cosim->understeer_s2pm2;
    env->steer_lag_random_max_s = sim_optional_f32(&c->steer_lag_random_max_s);
    env->accel_lag_random_max_s = sim_optional_f32(&c->accel_lag_random_max_s);
    env->steer_offset_random_max_rad = sim_optional_f32(&c->steer_offset_random_max_rad);
    env->obs_measured_motion = (int) c->obs_measured_motion;
    env->wreck_clear_share = (float) c->wreck_clear_share;
    env->goal_reach_requires_speed = (int) c->goal_reach_requires_speed;
    env->parking_goals = (int) c->parking_goal_share.has_value;
    env->parking_goal_share = (float) c->parking_goal_share.value;
    env->scenario_length = c->scenario_length;
    env->termination_mode = (int) c->termination_mode;
    env->inactive_agent_threshold = (float) c->inactive_agent_threshold;
    env->num_controllable_agents = max_agents;
    env->num_max_agents = c->max_agents_per_env;
    env->cosim_partner_slots = cosim->partner_slots;
    env->cosim_eval_semantics = cosim->eval_semantics;
    env->scripted_pedestrian_slots = sim_scripted_pedestrian_slots(c, max_agents);
    env->init_step = c->init_step;
    env->init_step_min_horizon = c->init_step_min_horizon;
    env->stagger_first_episode = (int) c->stagger_first_episode;
    env->init_mode = (int) c->init_mode;
    env->control_mode = (int) c->control_mode;
    env->sdc_controller = (int) c->sdc_controller;
    env->non_sdc_controller = (int) c->non_sdc_controller;
    env->non_vehicle_controller = derived.non_vehicle_controller;
    env->pdm_horizon_seconds = (float) c->pdm_horizon_s;
    env->replay_expert_agents = c->replay_expert_agents;
    env->simulation_mode = (int) c->simulation_mode;
    env->reward_conditioning = (int) c->reward_conditioning;
    env->reward_randomization = (int) c->reward_randomization;
    env->compute_eval_metrics = (int) c->compute_eval_metrics;
    env->eval_mode = eval_mode;
    env->obs_norm_speed_mps = (float) c->obs_norm_speed_mps;
    env->eval_training_render = (int) c->eval_training_render;
    env->obs_norm_goal_offset_m = (float) c->obs_norm_goal_offset_m;
    env->obs_norm_xy_offset_m = (float) c->obs_norm_xy_offset_m;
    env->obs_norm_veh_length_m = (float) c->obs_norm_veh_length_m;
    env->obs_norm_veh_width_m = (float) c->obs_norm_veh_width_m;
    env->obs_norm_road_seg_length_m = (float) c->obs_norm_road_seg_length_m;
    env->obs_norm_road_seg_width_m = (float) c->obs_norm_road_seg_width_m;
    env->obs_norm_z_m = (float) c->obs_norm_z_m;
    env->eval_perceived_size_margin_m = (float) c->eval_perceived_size_margin_m;
    env->red_light_train_front_margin_m = (float) c->red_light_train_front_margin_m;
    env->obs_partner_split_length_m = (float) c->obs_partner_split_length_m;
    env->obs_lane_width_clip_min_m = (float) c->obs_lane_width_clip_min_m;
    env->obs_lane_width_clip_max_m = (float) c->obs_lane_width_clip_max_m;
    env->eval_standstill_jerk_deadband_mps3 = (float) c->eval_standstill_jerk_deadband_mps3;
    env->obs_range_traffic_control_m = (float) c->obs_range_traffic_control_m;
    env->obs_range_partner_m = (float) c->obs_range_partner_m;
    env->obs_range_road_front_m = (float) c->obs_range_road_front_m;
    env->obs_range_road_behind_m = (float) c->obs_range_road_behind_m;
    env->obs_range_road_side_m = (float) c->obs_range_road_side_m;
    env->obs_slots_lane_kept = derived.obs_slots_lane_kept;
    env->obs_slots_boundary_kept = derived.obs_slots_boundary_kept;
    env->partner_blindness_prob = (float) c->partner_blindness_prob;
    env->partner_blindness_prob_min = (float) c->partner_blindness_prob_min;
    env->partner_blindness_trigger_prob = (float) c->partner_blindness_trigger_prob;
    env->partner_blindness_duration = (int) ceilf((float) c->partner_blindness_duration_seconds / env->dt);
    env->phantom_braking_prob = (float) c->phantom_braking_prob;
    env->phantom_braking_trigger_prob = (float) c->phantom_braking_trigger_prob;
    env->phantom_braking_duration = (int) ceilf((float) c->phantom_braking_duration_seconds / env->dt);
    return 0;
}

/* Fills env from the config and the map's name like my_init, then runs init(). The caller holds
 * g_sim_map_cache_mutex. On failure the env still needs c_close (as env_init does). */
static int sim_init_drive(Drive *env, const SimEnvConfig *c, const SimCosimSettings *cosim, int eval_mode,
                          int use_exact_episode_seed, const char *map_file, int max_agents, uint64_t seed, char *error,
                          size_t error_capacity) {
    if (sim_fill_drive_config(env, c, cosim, eval_mode, use_exact_episode_seed, max_agents, seed, error,
                              error_capacity)
        != 0) {
        return -1;
    }
    env->map_name = strdup(map_file);
    if (env->map_name == NULL) {
        return sim_fail(error, error_capacity, "strdup failed for the map path");
    }
    if (init(env) != 0) {
        return sim_fail(error, error_capacity, "failed to initialise the env for map %s (reason on stderr)", map_file);
    }
    /* forces c_reset's full path, so a logged episode_seed replays the same whichever reset made the episode */
    env->timestep = -1;
    return 0;
}

/* ---- Map cache: binding.c map_cache_preload_py / map_cache_release_py (binding.c:399-481) ---- */

static int sim_map_cache_config(const SimEnvConfig *c, int map_count, Drive *config, char *error,
                                size_t error_capacity) {
    if (map_count <= 0) {
        return sim_fail(error, error_capacity, "map_files must contain between 1 and INT_MAX paths");
    }
    memset(config, 0, sizeof *config);
    config->use_neighbor_cache = (int) c->use_neighbor_cache;
    config->obs_lane_stride = c->obs_lane_stride;
    config->obs_boundary_stride = c->obs_boundary_stride;
    config->obs_stride_merge_segments = (int) c->obs_stride_merge_segments;
    config->obs_range_road_front_m = (float) c->obs_range_road_front_m;
    config->obs_range_road_behind_m = (float) c->obs_range_road_behind_m;
    config->obs_range_road_side_m = (float) c->obs_range_road_side_m;
    if (config->obs_lane_stride < 1 || config->obs_boundary_stride < 1 || !isfinite(config->obs_range_road_front_m)
        || !isfinite(config->obs_range_road_behind_m) || !isfinite(config->obs_range_road_side_m)
        || config->obs_range_road_front_m < 0.0f || config->obs_range_road_behind_m < 0.0f
        || config->obs_range_road_side_m < 0.0f) {
        return sim_fail(error, error_capacity, "invalid map cache configuration");
    }
    return 0;
}

int sim_map_cache_preload(const SimEnvConfig *config, const char *const *map_paths, int map_count, char *error,
                          size_t error_capacity) {
    Drive cache_config;
    if (sim_map_cache_config(config, map_count, &cache_config, error, error_capacity) != 0) {
        return -1;
    }
    pthread_mutex_lock(&g_sim_map_cache_mutex);
    int cached = preload_map_cache(&cache_config, (const char **) map_paths, map_count);
    pthread_mutex_unlock(&g_sim_map_cache_mutex);
    if (cached < 0) {
        return sim_fail(error, error_capacity, "map_cache_preload failed to load or build a map binary");
    }
    return cached;
}

int sim_map_cache_release(const SimEnvConfig *config, const char *const *map_paths, int map_count, char *error,
                          size_t error_capacity) {
    Drive cache_config;
    if (sim_map_cache_config(config, map_count, &cache_config, error, error_capacity) != 0) {
        return -1;
    }
    pthread_mutex_lock(&g_sim_map_cache_mutex);
    int released = release_preloaded_map_cache(&cache_config, (const char **) map_paths, map_count);
    pthread_mutex_unlock(&g_sim_map_cache_mutex);
    if (released != 0) {
        return sim_fail(error, error_capacity, "map_cache_release failed: preload configuration drifted");
    }
    return 0;
}

int sim_map_cache_live_count(void) {
    pthread_mutex_lock(&g_sim_map_cache_mutex);
    int live = 0;
    for (int i = 0; i < g_map_cache_count; i++) {
        if (g_map_cache[i] != NULL) {
            live++;
        }
    }
    pthread_mutex_unlock(&g_sim_map_cache_mutex);
    return live;
}

/* ---- Partition: binding.c my_shared (binding.c:206-397), eval_mode 0 ---- */

/* binding.c:197-204 free_probe_env. */
static void sim_free_probe_env(Drive *env) {
    free_loaded_map_data(env);
    free(env->active_agent_indices);
    free(env->static_agent_indices);
    free(env->expert_static_agent_indices);
    free(env);
}

/* Replay-mode draws without a single controllable agent before sim_partition_plan gives up; the reference loops
 * forever on such a map set. */
#define SIM_REPLAY_EMPTY_DRAW_LIMIT 100000

static int sim_partition_plan_locked(const SimEnvConfig *c, const char *const *map_paths, int num_maps,
                                     uint64_t seed, int capacity, int *agent_offsets, int *map_ids, int *env_count_out,
                                     int *maps_consumed_out, char *error, size_t error_capacity) {
    const int eval_mode = SIM_TRAINING_EVAL_MODE;
    const int num_agents = c->num_agents;
    const int min_agents_per_env = c->min_agents_per_env;
    const int max_agents_per_env = c->max_agents_per_env;
    const int eval_training_render = (int) c->eval_training_render;
    const int eval_target_count = SIM_TRAINING_NUM_EVAL_SCENARIOS;
    if (num_maps <= 0) {
        return sim_fail(error, error_capacity, "num_maps must be > 0");
    }
    if (seed >= SIM_SEED_LIMIT) {
        return sim_fail(error, error_capacity, "seed must be a non-negative 63-bit integer");
    }
    if (min_agents_per_env <= 0 || max_agents_per_env <= 0) {
        return sim_fail(error, error_capacity, "min_agents_per_env and max_agents_per_env must be > 0");
    }
    if (min_agents_per_env > max_agents_per_env) {
        return sim_fail(error, error_capacity, "min_agents_per_env must be <= max_agents_per_env");
    }
    if (c->simulation_mode == SIM_SIMULATION_MODE_GIGAFLOW && num_agents < min_agents_per_env) {
        return sim_fail(error, error_capacity, "num_agents must be >= min_agents_per_env");
    }
    if (eval_training_render && num_agents < max_agents_per_env) {
        return sim_fail(error, error_capacity, "eval_training_render requires num_agents >= max_agents_per_env");
    }
    if (capacity < num_agents) {
        return sim_fail(error, error_capacity, "partition capacity %d is below num_agents %d", capacity, num_agents);
    }

    Rng shared_rng;
    rng_seed(&shared_rng, seed);

    if (c->simulation_mode == SIM_SIMULATION_MODE_GIGAFLOW) {
        int environment_limit = eval_mode || eval_training_render ? eval_target_count : num_agents;
        /* agent_counts reuses map_ids as scratch: both have one entry per sub-env, written in the same order. */
        int *agent_counts = map_ids;
        int remaining = num_agents;
        int env_count = 0;
        while (remaining > 0 && env_count < environment_limit) {
            int count;
            if (eval_training_render) {
                count = min_agents_per_env + rng_below(&shared_rng, max_agents_per_env - min_agents_per_env + 1);
            } else if (remaining <= max_agents_per_env) {
                count = remaining;
            } else {
                /* leaves at least min_agents_per_env agents for the envs that follow */
                int count_max = remaining - min_agents_per_env < max_agents_per_env ? remaining - min_agents_per_env
                                                                                    : max_agents_per_env;
                count = count_max <= min_agents_per_env
                    ? min_agents_per_env
                    : min_agents_per_env + rng_below(&shared_rng, count_max - min_agents_per_env + 1);
            }
            if (count > remaining) {
                break;
            }
            agent_counts[env_count++] = count;
            remaining -= count;
        }
        int offset = 0;
        for (int i = 0; i < env_count; i++) {
            int count = agent_counts[i];
            map_ids[i] = rng_below(&shared_rng, num_maps); /* eval_mode 0: maps are sampled */
            agent_offsets[i] = offset;
            offset += count;
        }
        agent_offsets[env_count] = offset;
        *env_count_out = env_count;
        *maps_consumed_out = env_count;
        return 0;
    }

    int total_agent_count = 0;
    int env_count = 0;
    int max_envs = num_agents;
    int maps_consumed = 0;
    int draws_since_progress = 0;
    while (total_agent_count < num_agents && env_count < max_envs) {
        int map_id = rng_below(&shared_rng, num_maps);
        const char *map_file = map_paths[map_id];

        Drive *env = (Drive *) calloc(1, sizeof(Drive));
        if (env == NULL) {
            return sim_fail(error, error_capacity, "out of memory probing map %s", map_file);
        }
        env->init_mode = (int) c->init_mode;
        env->control_mode = (int) c->control_mode;
        env->replay_expert_agents = c->replay_expert_agents;
        env->simulation_mode = (int) c->simulation_mode;
        env->init_step = c->init_step;
        env->goal_source = (int) c->goal_source;
        env->goal_radius = (float) c->goal_radius;
        env->num_max_agents = max_agents_per_env;
        env->eval_mode = eval_mode;
        if (load_map_binary(map_file, env) != 0) {
            sim_free_probe_env(env);
            return sim_fail(error, error_capacity, "Failed to load map binary: %s", map_file);
        }
        if (init_grid_map(env) != 0) {
            sim_free_probe_env(env);
            return sim_fail(error, error_capacity, "Failed to build grid map for map: %s", map_file);
        }
        set_active_agents(env);
        int active_agent_count = env->active_agent_count;
        sim_free_probe_env(env);

        maps_consumed++;
        if (active_agent_count == 0) {
            if (++draws_since_progress >= SIM_REPLAY_EMPTY_DRAW_LIMIT) {
                return sim_fail(error, error_capacity, "replay partition: %d map draws without controllable agents",
                                draws_since_progress);
            }
            continue;
        }
        draws_since_progress = 0;
        map_ids[env_count] = map_id;
        agent_offsets[env_count] = total_agent_count;
        total_agent_count += active_agent_count;
        env_count++;
    }
    if (total_agent_count >= num_agents) {
        total_agent_count = num_agents;
    }
    agent_offsets[env_count] = total_agent_count;
    *env_count_out = env_count;
    *maps_consumed_out = maps_consumed;
    return 0;
}

int sim_partition_plan(const SimEnvConfig *config, const char *const *map_paths, int num_maps, uint64_t seed,
                       int capacity, int *agent_offsets, int *map_ids, int *env_count, int *maps_consumed,
                       char *error, size_t error_capacity) {
    pthread_mutex_lock(&g_sim_map_cache_mutex);
    int status = sim_partition_plan_locked(config, map_paths, num_maps, seed, capacity, agent_offsets, map_ids,
                                           env_count, maps_consumed, error, error_capacity);
    pthread_mutex_unlock(&g_sim_map_cache_mutex);
    return status;
}

/* ---- Eval partition: binding.c my_shared (binding.c:206-317) with eval_mode 1, gigaflow ---- */

/* What eval mode needs that this port does not have (sim_api.h, "Eval mode"). */
static int sim_check_eval_mode_supported(const SimEnvConfig *c, char *error, size_t error_capacity) {
    if (c->simulation_mode != SIM_SIMULATION_MODE_GIGAFLOW) {
        return sim_fail(error, error_capacity, "eval mode is ported for simulation_mode gigaflow only");
    }
    if (c->eval_training_render) {
        return sim_fail(error, error_capacity, "eval mode with eval_training_render is not ported");
    }
    return 0;
}

int sim_partition_plan_eval(const SimEnvConfig *c, int num_maps, uint64_t seed, int starting_map_counter,
                            const int *map_indices, int map_index_count, int num_eval_scenarios, int capacity,
                            int *agent_offsets, int *map_ids, int *env_count_out, int *maps_consumed_out, char *error,
                            size_t error_capacity) {
    const int num_agents = c->num_agents;
    const int min_agents_per_env = c->min_agents_per_env;
    const int max_agents_per_env = c->max_agents_per_env;
    if (sim_check_eval_mode_supported(c, error, error_capacity) != 0) {
        return -1;
    }
    if (num_maps <= 0) {
        return sim_fail(error, error_capacity, "num_maps must be > 0");
    }
    if (seed >= SIM_SEED_LIMIT) {
        return sim_fail(error, error_capacity, "seed must be a non-negative 63-bit integer");
    }
    /* my_shared's checks, in its order */
    if (min_agents_per_env <= 0 || max_agents_per_env <= 0) {
        return sim_fail(error, error_capacity, "min_agents_per_env and max_agents_per_env must be > 0");
    }
    if (min_agents_per_env > max_agents_per_env) {
        return sim_fail(error, error_capacity, "min_agents_per_env must be <= max_agents_per_env");
    }
    if (num_agents < min_agents_per_env) {
        return sim_fail(error, error_capacity, "num_agents must be >= min_agents_per_env");
    }
    if (starting_map_counter < 0 || num_eval_scenarios < 1) {
        return sim_fail(error, error_capacity, "an eval batch needs starting_map_counter >= 0 (got %d) and at least one "
                        "scenario (got %d)", starting_map_counter, num_eval_scenarios);
    }
    if (max_agents_per_env > num_agents) {
        return sim_fail(error, error_capacity, "num_agents %d holds no scenario of max_agents_per_env %d agents",
                        num_agents, max_agents_per_env);
    }
    if (capacity < num_agents) {
        return sim_fail(error, error_capacity, "partition capacity %d is below num_agents %d", capacity, num_agents);
    }
    /* binding.c:235-252: eval_map_indices bound the batch and must name maps of the set */
    int target_count = num_eval_scenarios;
    if (map_indices != NULL) {
        for (int i = 0; i < map_index_count; i++) {
            if (map_indices[i] < 0 || map_indices[i] >= num_maps) {
                return sim_fail(error, error_capacity, "eval_map_indices[%d]=%d out of range [0, %d)", i, map_indices[i],
                                num_maps);
            }
        }
        target_count = map_index_count < target_count ? map_index_count : target_count;
    }
    /* binding.c:274-299: eval_mode without eval_training_render gives every scenario max_agents_per_env agents and
     * stops at the first that does not fit; the maps follow the scenario counter (or the given indices). */
    int remaining = num_agents;
    int env_count = 0;
    while (remaining > 0 && env_count < target_count) {
        if (max_agents_per_env > remaining) {
            break;
        }
        agent_offsets[env_count] = num_agents - remaining;
        map_ids[env_count] = map_indices != NULL ? map_indices[env_count]
                                                 : (int) (((int64_t) starting_map_counter + env_count) % num_maps);
        remaining -= max_agents_per_env;
        env_count++;
    }
    agent_offsets[env_count] = num_agents - remaining;
    *env_count_out = env_count;
    *maps_consumed_out = env_count; /* binding.c:316: gigaflow returns env_count twice */
    return 0;
}

/* ---- Sub-environment vector: env_binding.h env_init, vectorize, vec_* ---- */

typedef struct SimTapeVec SimTapeVec; /* sim/replay_tape.h */

struct SimVecEnv {
    int env_count;
    Drive **envs;               /* [env_count], each calloc'ed, owned (tape: entries of SimTapeVec.drives) */
    SimFastEnv *fast;           /* [env_count]: each sub-environment's fast-path context (sim/fast_map.h); a tape
                                   SimVecEnv has one, fast[0], for all of them (sim_fast_context) */
    int reference_observations; /* sim_vec_env_use_reference_observations */
    int *first_rows;            /* [env_count]: agent_offsets[i], the sub-environment's first row of the buffers */
    int row_floats;             /* layout.row_float_count */
    int shares_observations;    /* sim_vec_env_share_observations succeeded */
    uint16_t *float16_rows;     /* sim_vec_env_publish_float16: [rows][row_floats] IEEE half, or NULL */
    SimTapeVec *tape;           /* NULL, or what makes this a SimVecEnv of tape environments (sim/replay_tape.h) */
};

/* ---- Side tables of the fast paths (sim/fast_map.h): one per map, shared by its sub-environments ---- */

typedef struct SimFastMapEntry {
    const GridMap *grid; /* the map's grid: the same pointer for every sub-environment on a cached map */
    SimFastMap *map;
    int users;
} SimFastMapEntry;
static SimFastMapEntry *g_sim_fast_maps;
static int g_sim_fast_map_count;
static int g_sim_fast_map_capacity;

/* The side table of env's map, built by the first sub-environment on the map; NULL when it cannot be built (the fast
 * paths that need one then run the reference's functions). The caller holds g_sim_map_cache_mutex. */
static const SimFastMap *sim_fast_map_acquire(const Drive *env) {
    for (int i = 0; i < g_sim_fast_map_count; i++) {
        if (g_sim_fast_maps[i].grid == env->grid_map) {
            g_sim_fast_maps[i].users++;
            return g_sim_fast_maps[i].map;
        }
    }
    SimFastMap *map = sim_fast_map_build(env);
    if (map == NULL) {
        return NULL;
    }
    if (g_sim_fast_map_count == g_sim_fast_map_capacity) {
        int capacity = g_sim_fast_map_capacity > 0 ? 2 * g_sim_fast_map_capacity : 16;
        SimFastMapEntry *grown = (SimFastMapEntry *) realloc(g_sim_fast_maps, (size_t) capacity * sizeof *grown);
        if (grown == NULL) {
            sim_fast_map_free(map);
            return NULL;
        }
        g_sim_fast_maps = grown;
        g_sim_fast_map_capacity = capacity;
    }
    g_sim_fast_maps[g_sim_fast_map_count++] = (SimFastMapEntry) {env->grid_map, map, 1};
    return map;
}

/* Drops one user of map; the last one frees it, before c_close can free the map's own data and malloc hand its address
 * to another map. The caller holds g_sim_map_cache_mutex. */
static void sim_fast_map_release(const SimFastMap *map) {
    if (map == NULL) {
        return;
    }
    for (int i = 0; i < g_sim_fast_map_count; i++) {
        if (g_sim_fast_maps[i].map == map) {
            if (--g_sim_fast_maps[i].users == 0) {
                sim_fast_map_free(g_sim_fast_maps[i].map);
                g_sim_fast_maps[i] = g_sim_fast_maps[--g_sim_fast_map_count];
            }
            return;
        }
    }
}

/* ---- Tape environments: log-replay sub-environments on a scenario store (sim_api.h) ---- */
#include "sim/replay_tape.h"

/* The fast-path context of sub-environment env_idx. */
static SimFastEnv *sim_fast_context(const SimVecEnv *vec, int env_idx) {
    return &vec->fast[vec->tape != NULL ? 0 : env_idx];
}

/* Every call into the simulator for vec->envs[env_idx] runs between these two: the fast paths run only for the
 * sub-environment of the calling thread's context (sim_fast_env_for). */
static void sim_enter(const SimVecEnv *vec, int env_idx) {
    t_sim_reference_observations = vec->reference_observations;
    if (vec->tape != NULL) {
        sim_tape_point_context(vec, env_idx);
    }
    t_sim_fast_env = sim_fast_context(vec, env_idx);
}

static void sim_leave(void) {
    t_sim_fast_env = NULL;
}

/* c_close + free under the cache mutex (c_close may release shared map geometry). */
static void sim_close_drive(Drive *env) {
    pthread_mutex_lock(&g_sim_map_cache_mutex);
    c_close(env);
    pthread_mutex_unlock(&g_sim_map_cache_mutex);
    free(env);
}

static SimVecEnv *sim_vec_env_create_mode(const SimEnvConfig *config, const SimCosimSettings *cosim, int eval_mode,
                                          int use_exact_episode_seed, const char *const *map_paths, int env_count,
                                          const int *agent_offsets, const int *map_ids, const uint64_t *env_seeds,
                                          SimAgentBuffers buffers, char *error, size_t error_capacity) {
    if (env_count <= 0) {
        sim_fail(error, error_capacity, "a worker needs at least one sub-environment, got %d", env_count);
        return NULL;
    }
    SimObservationLayout layout;
    sim_observation_layout(config, &layout);
    SimVecEnv *vec = (SimVecEnv *) calloc(1, sizeof(SimVecEnv));
    Drive **envs = (Drive **) calloc((size_t) env_count, sizeof(Drive *));
    SimFastEnv *fast = (SimFastEnv *) calloc((size_t) env_count, sizeof(SimFastEnv));
    int *first_rows = (int *) calloc((size_t) env_count, sizeof(int));
    if (vec == NULL || envs == NULL || fast == NULL || first_rows == NULL) {
        free(vec);
        free(envs);
        free(fast);
        free(first_rows);
        sim_fail(error, error_capacity, "out of memory allocating %d sub-environments", env_count);
        return NULL;
    }
    vec->envs = envs;
    vec->fast = fast;
    vec->first_rows = first_rows;
    vec->row_floats = layout.row_float_count;
    for (int env_idx = 0; env_idx < env_count; env_idx++) {
        int agent_start = agent_offsets[env_idx];
        int agent_end = agent_offsets[env_idx + 1];
        Drive *env = (Drive *) calloc(1, sizeof(Drive));
        if (env == NULL || agent_start < 0 || agent_end <= agent_start || agent_end > config->num_agents) {
            free(env);
            sim_vec_env_destroy(vec);
            sim_fail(error, error_capacity, "sub-environment %d: invalid agent rows [%d, %d) or out of memory",
                     env_idx, agent_start, agent_end);
            return NULL;
        }
        first_rows[env_idx] = agent_start;
        /* env_binding.h:89-94: the sub-env's slice of the worker's buffers */
        /* NULL: the caller shares a scratch (sim_vec_env_share_observations) before the first reset */
        env->observations = buffers.observations == NULL
                                ? NULL
                                : buffers.observations + (size_t) agent_start * (size_t) layout.row_float_count;
        env->actions = buffers.actions + (size_t) agent_start * 2;
        env->rewards = buffers.rewards + agent_start;
        env->terminals = buffers.terminals + agent_start;
        env->truncations = buffers.truncations + agent_start;
        env->masks = buffers.masks + agent_start;
        pthread_mutex_lock(&g_sim_map_cache_mutex);
        int status = sim_init_drive(env, config, cosim, eval_mode, use_exact_episode_seed,
                                    map_paths[map_ids[env_idx]], agent_end - agent_start, env_seeds[env_idx], error,
                                    error_capacity);
        if (status != 0) {
            c_close(env); /* as env_init does after a failed my_init */
        } else if (env->active_agent_count > agent_end - agent_start) {
            /* Replay mode only: my_shared caps the last sub-env's rows at num_agents, and the reference then writes
             * past them. Gigaflow sub-envs always have exactly their rows. */
            status = sim_fail(error, error_capacity, "sub-environment %d on map %s has %d agents for %d rows", env_idx,
                              map_paths[map_ids[env_idx]], env->active_agent_count, agent_end - agent_start);
            c_close(env);
        }
        if (status == 0) {
            fast[env_idx].env = env;
            fast[env_idx].map = sim_fast_map_acquire(env);
        }
        pthread_mutex_unlock(&g_sim_map_cache_mutex);
        if (status != 0) {
            free(env);
            sim_vec_env_destroy(vec);
            return NULL;
        }
        envs[env_idx] = env;
        vec->env_count = env_idx + 1;
    }
    return vec;
}

SimVecEnv *sim_vec_env_create(const SimEnvConfig *config, const char *const *map_paths, int env_count,
                              const int *agent_offsets, const int *map_ids, const uint64_t *env_seeds,
                              SimAgentBuffers buffers, char *error, size_t error_capacity) {
    return sim_vec_env_create_mode(config, &SIM_NO_COSIM, SIM_TRAINING_EVAL_MODE, SIM_USE_EXACT_EPISODE_SEED,
                                   map_paths, env_count, agent_offsets, map_ids, env_seeds, buffers, error,
                                   error_capacity);
}

SimVecEnv *sim_vec_env_create_cosim(const SimEnvConfig *config, const SimCosimSettings *cosim,
                                    const char *const *map_paths, int env_count, const int *agent_offsets,
                                    const int *map_ids, const uint64_t *env_seeds, SimAgentBuffers buffers, char *error,
                                    size_t error_capacity) {
    /* drive.py:282-294 */
    if (cosim->partner_slots < 0) {
        sim_fail(error, error_capacity, "cosim_partner_slots must be >= 0. Got: %d", cosim->partner_slots);
        return NULL;
    }
    if (cosim->partner_slots > 0 && config->simulation_mode != SIM_SIMULATION_MODE_GIGAFLOW) {
        sim_fail(error, error_capacity, "cosim_partner_slots is only supported in gigaflow simulation_mode");
        return NULL;
    }
    if (config->scripted_pedestrian_ratio > 0.0 && cosim->partner_slots > 0) {
        sim_fail(error, error_capacity,
                 "scripted_pedestrian_ratio > 0 needs gigaflow simulation_mode without cosim_partner_slots");
        return NULL;
    }
    if (cosim->eval_semantics != 0 && cosim->eval_semantics != 1) {
        sim_fail(error, error_capacity, "cosim_eval_semantics must be 0 or 1. Got: %d", cosim->eval_semantics);
        return NULL;
    }
    /* drive.py:189-194, with the bounds as the binding exports them (float -> double) */
    const double acc_min = (double) REWARD_BOUNDS[REWARD_COEF_ACC].min_val;
    /* ours: a run trained with env.accel_scale_random_max was trained up to that value */
    const double acc_max = config->accel_scale_random_max.has_value ? config->accel_scale_random_max.value
                                                                     : (double) REWARD_BOUNDS[REWARD_COEF_ACC].max_val;
    if (!(acc_min <= cosim->conditioning_accel_scale && cosim->conditioning_accel_scale <= acc_max)) {
        sim_fail(error, error_capacity,
                 "conditioning_accel_scale must be within the trained C_acc range [%.17g, %.17g]. Got: %.17g", acc_min,
                 acc_max, cosim->conditioning_accel_scale);
        return NULL;
    }
    /* ours: the car's limits that training draws and tells, and the understeer that it draws and hides */
    const struct {
        const char *name, *key_name;
        double limit, trained_min;
        const SimOptionalDouble *key;
    } limits[] = {
        {"brake_limit_mps2", "brake_limit_random_max_mps2", cosim->brake_limit_mps2, (double) -ACCEL_LONG_LIMIT[0],
         &config->brake_limit_random_max_mps2},
        {"steer_limit_rad", "steer_limit_random_max_rad", cosim->steer_limit_rad, (double) STEER_LIMIT_RANDOM_MIN_RAD,
         &config->steer_limit_random_max_rad},
        {"lateral_limit_mps2", "lateral_limit_random_max_mps2", cosim->lateral_limit_mps2, (double) ACCEL_LAT_LIMIT[1],
         &config->lateral_limit_random_max_mps2},
        {"understeer_s2pm2", "understeer_random_max_s2pm2", cosim->understeer_s2pm2, 0.0,
         &config->understeer_random_max_s2pm2},
    };
    for (size_t i = 0; i < sizeof limits / sizeof limits[0]; i++) {
        if (limits[i].limit == 0.0) {
            continue;
        }
        if (!limits[i].key->has_value) {
            sim_fail(error, error_capacity, "%s needs a run trained with env.%s. Got: %.17g", limits[i].name,
                     limits[i].key_name, limits[i].limit);
            return NULL;
        }
        if (!(limits[i].trained_min <= limits[i].limit && limits[i].limit <= limits[i].key->value)) {
            sim_fail(error, error_capacity, "%s must be within the trained range [%.17g, %.17g]. Got: %.17g",
                     limits[i].name, limits[i].trained_min, limits[i].key->value, limits[i].limit);
            return NULL;
        }
    }
    return sim_vec_env_create_mode(config, cosim, SIM_TRAINING_EVAL_MODE, SIM_USE_EXACT_EPISODE_SEED, map_paths,
                                   env_count, agent_offsets, map_ids, env_seeds, buffers, error, error_capacity);
}

SimVecEnv *sim_vec_env_create_eval(const SimEnvConfig *config, const char *const *map_paths, int env_count,
                                   const int *agent_offsets, const int *map_ids, const uint64_t *env_seeds,
                                   int use_exact_episode_seed, SimAgentBuffers buffers, char *error,
                                   size_t error_capacity) {
    if (sim_check_eval_mode_supported(config, error, error_capacity) != 0) {
        return NULL;
    }
    return sim_vec_env_create_mode(config, &SIM_NO_COSIM, 1, use_exact_episode_seed != 0, map_paths, env_count,
                                   agent_offsets, map_ids, env_seeds, buffers, error, error_capacity);
}

int sim_vec_env_count(const SimVecEnv *vec) {
    return vec->env_count;
}

void sim_vec_env_reseed(SimVecEnv *vec, const uint64_t *seeds) {
    if (vec->tape != NULL) {
        sim_tape_reseed(vec, seeds);
        return;
    }
    for (int i = 0; i < vec->env_count; i++) {
        sim_reseed(vec->envs[i], seeds[i]);
    }
}

int sim_fast_observations_available(void) {
    return g_sim_avx512_available;
}

void sim_vec_env_use_reference_observations(SimVecEnv *vec, int enabled) {
    vec->reference_observations = enabled != 0;
}

void sim_vec_env_set_red_light_rule(SimVecEnv *vec, int rule) {
    if (rule != SIM_RED_LIGHT_RULE_LINES && rule != SIM_RED_LIGHT_RULE_LANES) {
        fprintf(stderr, "sim_vec_env_set_red_light_rule: unknown rule %d\n", rule);
        abort();
    }
    int contexts = vec->tape != NULL ? 1 : vec->env_count; /* a tape SimVecEnv has one context (sim_fast_context) */
    for (int i = 0; i < contexts; i++) {
        vec->fast[i].red_light_rule = rule;
    }
}

int sim_vec_env_red_light_rule(const SimVecEnv *vec) {
    return vec->fast[0].red_light_rule;
}

int sim_vec_env_fast_paths_active(const SimVecEnv *vec) {
    if (!g_sim_avx512_available || vec->reference_observations) {
        return 0;
    }
    if (vec->tape != NULL) {
        return sim_tape_fast_maps_complete(vec);
    }
    for (int i = 0; i < vec->env_count; i++) {
        if (vec->fast[i].map == NULL) {
            return 0;
        }
    }
    return 1;
}

float sim_test_fminf(float x, float y) {
    return sim_fminf(x, y);
}

float sim_test_average_nearest_z(int reference, const float *dist, const float *z, int count) {
    if (!reference && g_sim_avx512_available) {
        return sim_average_nearest_z(dist, z, count);
    }
    /* drive.h update_agent_z from its qsort on */
    DepthPoint neighbors[count];
    for (int i = 0; i < count; i++) {
        neighbors[i] = (DepthPoint) {0.0f, dist[i], z[i]};
    }
    qsort(neighbors, count, sizeof(DepthPoint), compare_depthpoint);
    int check_count = (count < Z_NUM_PT_AVG) ? count : Z_NUM_PT_AVG;
    float sum_z = 0.0f;
    for (int i = 0; i < check_count; i++) {
        sum_z += neighbors[i].z;
    }
    return sum_z / check_count;
}

int sim_test_subsample_road_rows(
    int reference,
    uint64_t seed,
    int *lane_order,
    int lanes_found,
    int lanes_kept,
    int *edge_order,
    int edges_found,
    int edges_kept,
    uint64_t state_after[4]) {
    Rng rng;
    rng_seed(&rng, seed);
    for (int k = 0; k < lanes_found; k++) {
        lane_order[k] = k;
    }
    for (int k = 0; k < edges_found; k++) {
        edge_order[k] = k;
    }
    int redraws = 0;
    if (reference || !g_sim_avx512_available) {
        subsample_road_observation_rows(&rng, lane_order, lanes_found, lanes_kept);
        subsample_road_observation_rows(&rng, edge_order, edges_found, edges_kept);
    } else {
        int redraws_before = t_sim_subsample_redraws;
        sim_subsample_two_road_kinds(&rng, lane_order, lanes_found, lanes_kept, edge_order, edges_found, edges_kept);
        redraws = t_sim_subsample_redraws - redraws_before;
    }
    memcpy(state_after, rng.s, sizeof rng.s);
    return redraws;
}

void sim_test_agent_state(const SimVecEnv *vec, int env_idx, int agent_idx, SimTestAgentState *state) {
    const Agent *agent = &vec->envs[env_idx]->agents[agent_idx];
    if (vec->tape != NULL) {
        agent = sim_tape_test_agent(vec, env_idx, agent_idx);
    }
    state->x = agent->sim_x;
    state->y = agent->sim_y;
    state->z = agent->sim_z;
    state->heading = agent->sim_heading;
    state->cos_heading = agent->cos_heading;
    state->sin_heading = agent->sin_heading;
    state->vx = agent->sim_vx;
    state->vy = agent->sim_vy;
    state->speed = agent->sim_speed;
    state->speed_signed = agent->sim_speed_signed;
    state->length = agent->sim_length;
    state->width = agent->sim_width;
    state->height = agent->sim_height;
    state->radius = agent->radius;
    state->prev_x = agent->prev_x;
    state->prev_y = agent->prev_y;
    state->prev_cos_heading = agent->prev_cos_heading;
    state->prev_sin_heading = agent->prev_sin_heading;
    state->seconds_stopped = agent->seconds_stopped;
    state->valid = agent->sim_valid;
    state->type = agent->type;
    state->id = agent->id;
}

int sim_test_tape_partner_count(const SimVecEnv *vec, int env_idx) {
    return vec->tape != NULL ? (int) vec->tape->envs[env_idx].partner_count : 0;
}

int sim_test_tape_grid_cells(const struct SimTapeMaps *maps, int map) {
    const GridMap *grid = maps->maps[map].shared->grid_map;
    return grid->grid_cols * grid->grid_rows;
}

int sim_test_tape_road_list(const struct SimTapeMaps *maps, int map, int cell, const uint16_t **list, int *lane_count) {
    const SimTapeMap *entry = &maps->maps[map];
    int count = 0;
    *lane_count = 0;
    if (entry->neighbor_cells == NULL) {
        const GridMap *grid = entry->shared->grid_map;
        *list = grid->neighbor_cache_pool_idx[cell];
        *lane_count = grid->neighbor_cache_lane_count[cell];
        return grid->neighbor_cache_count[cell];
    }
    Drive view;
    sim_tape_map_view(&view, entry->shared);
    *list = sim_neighbor_cell_list(entry->neighbor_cells, &view, cell, lane_count, &count);
    return count;
}

_Static_assert(SIM_TEST_GOAL_CAPACITY == MAX_GOALS, "SimTestAgentGoals holds every goal slot");

void sim_test_agent_goals(const SimVecEnv *vec, int env_idx, int agent_idx, SimTestAgentGoals *goals) {
    const Agent *agent = &vec->envs[env_idx]->agents[agent_idx];
    if (vec->tape != NULL) {
        agent = sim_tape_test_agent(vec, env_idx, agent_idx);
    }
    memset(goals, 0, sizeof *goals);
    goals->goal_count = agent->goal_count;
    goals->current_goal_idx = agent->current_goal_idx;
    goals->turn_gate_slots = agent->turn_gate_radius_m > 0.0f ? agent->turn_gate_slots : 0u;
    for (int slot = 0; slot < MAX_GOALS; slot++) {
        goals->x[slot] = agent->list_goal_x[slot];
        goals->y[slot] = agent->list_goal_y[slot];
        goals->z[slot] = agent->list_goal_z[slot];
        goals->lane[slot] = agent->list_goal_lane[slot];
    }
}

static int sim_test_control_state(const TrafficControlElement *tc, int timestep) {
    return (timestep >= 0 && timestep < tc->state_size && tc->states != NULL) ? tc->states[timestep] : -1;
}

int sim_test_traffic_controls(const SimVecEnv *vec, int env_idx, SimTestTrafficControl *controls, int capacity) {
    const Drive *env = vec->envs[env_idx];
    for (int i = 0; i < env->num_traffic_elements && i < capacity; i++) {
        const TrafficControlElement *tc = &env->traffic_elements[i];
        SimTestTrafficControl *out = &controls[i];
        memset(out, 0, sizeof *out);
        out->type = tc->type;
        out->state = sim_test_control_state(tc, env->timestep);
        out->previous_state = sim_test_control_state(tc, env->timestep - 1);
        out->junction_id = tc->junction_id;
        out->controlled_lane_count = tc->num_controlled_lanes;
        for (int k = 0; k < tc->num_controlled_lanes && k < SIM_TEST_CONTROLLED_LANE_CAPACITY; k++) {
            int lane = tc->controlled_lanes[k];
            out->controlled_lanes[k] = lane;
            out->controlled_lane_start_m[k] = -1.0f;
            out->controlled_lane_end_m[k] = -1.0f;
            if (lane >= 0 && lane < env->num_road_elements && env->road_elements[lane].segment_size > 0) {
                const RoadMapElement *element = &env->road_elements[lane];
                out->controlled_lane_start_m[k] = sim_distance_to_stop_line_m(tc, element->x[0], element->y[0]);
                out->controlled_lane_end_m[k] = sim_distance_to_stop_line_m(tc, element->x[element->segment_size - 1],
                                                                            element->y[element->segment_size - 1]);
            }
        }
        memcpy(out->stop_line, tc->stop_line, sizeof out->stop_line);
        out->heading = tc->heading;
    }
    return env->num_traffic_elements;
}

_Static_assert(SIM_TEST_RED_LIGHT_LINE_CAPACITY == RED_LIGHT_LINE_CAPACITY, "SimTestAgentLights holds every line");

void sim_test_agent_lights(const SimVecEnv *vec, int env_idx, int agent_idx, SimTestAgentLights *lights) {
    const Agent *agent = &vec->envs[env_idx]->agents[agent_idx];
    if (vec->tape != NULL) {
        agent = sim_tape_test_agent(vec, env_idx, agent_idx);
    }
    memset(lights, 0, sizeof *lights);
    lights->red_light_latched_idx = agent->red_light_latched_idx;
    lights->current_lane_idx = agent->current_lane_idx;
    lights->timestep = vec->envs[env_idx]->timestep;
    lights->route_length = agent->route != NULL ? agent->route_length : 0;
    lights->red_light_violation = agent->metrics_array[RED_LIGHT_IDX] > 0.0f;
    lights->stopped = agent->stopped != 0;
    if (agent->red_light_latched_idx == SIM_RED_LIGHT_LATCH_LINES) {
        for (int k = 0; k < RED_LIGHT_LINE_CAPACITY; k++) {
            if (agent->red_light_lines[k] != 0) {
                lights->red_light_lines[lights->red_light_line_count++] = agent->red_light_lines[k];
            }
        }
    }
    for (int k = 0; k < lights->route_length && k < SIM_TEST_ROUTE_CAPACITY; k++) {
        lights->route[k] = agent->route[k];
    }
}

int sim_test_check_red_light(SimVecEnv *vec, int env_idx, int agent_idx) {
    Drive *env = vec->envs[env_idx];
    const Agent *agent = &env->agents[agent_idx];
    if (vec->tape != NULL || agent->stopped || agent->removed || agent->sim_x == INVALID_POSITION
        || !env->traffic_lights_enabled || !env->obs_slots_traffic_controls_n) {
        return 0;
    }
    sim_enter(vec, env_idx);
    int violation = check_red_light_violation(env, agent_idx) ? 1 : 0;
    sim_leave();
    return violation;
}

void sim_test_red_light_relation(const SimVecEnv *vec, int env_idx, int agent_idx, int light_idx,
                                 SimTestRedLightRelation *relation) {
    const Drive *env = vec->envs[env_idx];
    const Agent *agent = &env->agents[agent_idx];
    if (vec->tape != NULL) {
        agent = sim_tape_test_agent(vec, env_idx, agent_idx);
    }
    memset(relation, 0, sizeof *relation);
    if (light_idx < 0 || light_idx >= env->num_traffic_elements) {
        return;
    }
    TrafficControlElement *tc = &env->traffic_elements[light_idx];
    StopLineFrame frame;
    if (!compute_stop_line_frame(tc, &frame)) {
        return;
    }
    float dx = agent->sim_x - frame.mid_x;
    float dy = agent->sim_y - frame.mid_y;
    float dz = agent->sim_z - (tc->stop_line[2] + tc->stop_line[5]) * 0.5f;
    relation->near = dx * dx + dy * dy <= RED_LIGHT_TRIGGER_DIST_SQ && fabsf(dz) <= Z_BUFFER;
    relation->along_m = dx * frame.along_x + dy * frame.along_y;
    relation->past = relation->along_m > 0.0f;
    relation->lateral_m = fabsf(dx * frame.along_y - dy * frame.along_x);
    relation->half_length_m = frame.half_len;
    relation->heading_diff = compute_heading_diff(agent->sim_heading, tc->heading);
    SimRedLightRelation lanes = sim_red_light_relation(env, agent, tc, &frame, agent->current_lane_idx);
    relation->on = lanes.on;
    relation->fits = lanes.fits;
    relation->approach = lanes.approach;
}

float sim_test_fmaxf(float x, float y) {
    return sim_fmaxf(x, y);
}

int sim_test_select_nearest_partners(float *dist_sq, float *dz, int *index, int count, int to_write, int version) {
    if (version == 2) {
        return select_nearest_partners_sorted_avx512(dist_sq, dz, index, count, to_write);
    }
    if (version == 1) {
        select_nearest_partners_avx512(dist_sq, dz, index, count, to_write);
    } else {
        select_nearest_partners_reference(dist_sq, dz, index, count, to_write);
    }
    return 1;
}

void sim_vec_env_reset(SimVecEnv *vec, const uint64_t *seeds) {
    if (seeds != NULL) {
        sim_vec_env_reseed(vec, seeds);
    }
    for (int i = 0; i < vec->env_count; i++) {
        sim_vec_env_reset_one(vec, i);
    }
}

void sim_vec_env_step(SimVecEnv *vec) {
    for (int i = 0; i < vec->env_count; i++) {
        sim_vec_env_step_one(vec, i);
    }
}

int sim_vec_env_share_observations(SimVecEnv *vec, float *scratch, int scratch_rows, char *error,
                                   size_t error_capacity) {
    for (int i = 0; i < vec->env_count; i++) {
        const Drive *env = vec->envs[i];
        if (env->eval_mode) {
            return sim_fail(error, error_capacity,
                            "sub-environment %d is in eval mode, where a finished episode keeps its last observation",
                            i);
        }
        if (env->active_agent_count > scratch_rows) {
            return sim_fail(error, error_capacity, "sub-environment %d has %d agents, the observation scratch %d rows",
                            i, env->active_agent_count, scratch_rows);
        }
    }
    for (int i = 0; i < vec->env_count; i++) {
        vec->envs[i]->observations = scratch;
    }
    vec->shares_observations = 1;
    return 0;
}

int sim_vec_env_publish_float16(SimVecEnv *vec, uint16_t *rows, char *error, size_t error_capacity) {
    if (!vec->shares_observations) {
        return sim_fail(error, error_capacity,
                        "float16 rows need the shared observation scratch first (sim_vec_env_share_observations)");
    }
    if (!g_sim_avx512_available) {
        return sim_fail(error, error_capacity, "float16 rows need a CPU with AVX-512 (F, BW, DQ, VL)");
    }
    vec->float16_rows = rows;
    return 0;
}

/* Float16 transport, before c_step or c_reset of sub-environment env_idx: where its rows go, and nothing written yet. */
static void sim_publish_begin(SimVecEnv *vec, int env_idx) {
    SimFastEnv *fast = sim_fast_context(vec, env_idx);
    fast->observations_written = SIM_OBSERVATIONS_NOT_WRITTEN;
    fast->observations_float16 = vec->float16_rows == NULL
                                     ? NULL
                                     : vec->float16_rows + (size_t) vec->first_rows[env_idx] * (size_t) vec->row_floats;
}

/* Float16 transport, after the call: rows the reference's compute_observations left in the scratch as float32 are
 * converted here; the fast one wrote them as IEEE half already. A step or reset that computed no observations would
 * leave another sub-environment's rows in the scratch: in training mode there is none (c_step and c_reset end in
 * compute_observations on every path), so that is a broken invariant and stops the program. */
SIM_AVX512 static void sim_publish_end(SimVecEnv *vec, int env_idx) {
    if (vec->float16_rows == NULL) {
        return;
    }
    SimFastEnv *fast = sim_fast_context(vec, env_idx);
    const Drive *env = vec->envs[env_idx];
    if (fast->observations_written == SIM_OBSERVATIONS_FLOAT32) {
        for (int row = 0; row < env->active_agent_count; row++) {
            /* a row is copied to the row buffer first: the scratch's last row has no padding to read whole vectors */
            const float *source = env->observations + (size_t) row * (size_t) vec->row_floats;
            uint16_t *destination = fast->observations_float16 + (size_t) row * (size_t) vec->row_floats;
            int done = 0;
            while (done < vec->row_floats) {
                int piece = vec->row_floats - done < SIM_ROW_BUFFER_FLOATS ? vec->row_floats - done
                                                                           : SIM_ROW_BUFFER_FLOATS;
                memcpy(t_sim_row_buffer, source + done, (size_t) piece * sizeof(float));
                sim_stream_row_float16(t_sim_row_buffer, destination + done, piece);
                done += piece;
            }
        }
        _mm_sfence();
    } else if (fast->observations_written != SIM_OBSERVATIONS_FLOAT16) {
        fprintf(stderr, "sim: sub-environment %d computed no observations in a step or reset with float16 rows\n",
                env_idx);
        abort();
    }
    fast->observations_float16 = NULL;
}

int sim_vec_env_agent_count(const SimVecEnv *vec, int env_idx) {
    return vec->envs[env_idx]->active_agent_count;
}

void sim_vec_env_reset_one(SimVecEnv *vec, int env_idx) {
    sim_publish_begin(vec, env_idx);
    sim_enter(vec, env_idx);
    if (vec->tape != NULL) {
        sim_tape_reset_one(vec, env_idx);
    } else {
        c_reset(vec->envs[env_idx]);
    }
    sim_leave();
    sim_publish_end(vec, env_idx);
}

void sim_vec_env_step_one(SimVecEnv *vec, int env_idx) {
    sim_publish_begin(vec, env_idx);
    sim_enter(vec, env_idx);
    if (vec->tape != NULL) {
        sim_tape_step_one(vec, env_idx);
    } else {
        c_step(vec->envs[env_idx]);
    }
    sim_leave();
    sim_publish_end(vec, env_idx);
}

void sim_vec_env_destroy(SimVecEnv *vec) {
    if (vec == NULL) {
        return;
    }
    if (vec->tape != NULL) {
        sim_tape_destroy(vec);
        return;
    }
    for (int i = 0; i < vec->env_count; i++) {
        /* the side table goes first: c_close may free the map it copies */
        pthread_mutex_lock(&g_sim_map_cache_mutex);
        sim_fast_map_release(vec->fast[i].map);
        pthread_mutex_unlock(&g_sim_map_cache_mutex);
        sim_fast_env_free_scratch(&vec->fast[i]);
        sim_close_drive(vec->envs[i]);
    }
    free(vec->envs);
    free(vec->fast);
    free(vec->first_rows);
    free(vec);
}

/* my_log keys (binding.c:741-789), insertion order; the eval-only keys come last. */
static const char *const SIM_LOG_KEY_NAMES[SIM_LOG_KEY_CAPACITY] = {
    "n",
    "pedestrian_collision_rate",
    "pedestrian_crossings",
    "pedestrian_bystanders",
    "offroad_rate",
    "episode_length",
    "collision_rate",
    "episode_return",
    "red_light_violation_rate",
    "stop_sign_violation_rate",
    "comfort_violation_count",
    "velocity_progress_sum",
    "num_goals_reached",
    "lane_center_rate",
    "dnf_rate",
    "score",
    "avg_speed_per_agent",
    "avg_distance_per_infraction",
    "total_distance_travelled_sum",
    "total_infraction_count",
    "reward_components/collision",
    "reward_components/offroad",
    "reward_components/red_light",
    "reward_components/stop_sign",
    "reward_components/goal",
    "reward_components/lane_align",
    "reward_components/lane_center",
    "reward_components/comfort",
    "reward_components/velocity",
    "reward_components/timestep",
    "reward_components/reverse",
    "reward_components/overspeed",
    "at_fault_collision_rate",
    "driving_direction_score",
    "speed_limit_compliance",
    "making_progress_rate",
    "progress_ratio",
    "comfort_score",
    "multi_lane_time",
    "multi_lane_score",
    /* reward_mode carl only (ours; sim_api.h) */
    "carl/lane_center_share",
    "carl/wrong_way_share",
    "carl/overspeed_share",
    "carl/reverse_share",
    /* human_pose_reward only (ours; sim_api.h) */
    "reward_components/human_pose",
    "human_pose_share",
};
#define SIM_LOG_TRAINING_KEY_COUNT 32
#define SIM_LOG_EVAL_KEY_COUNT 40
#define SIM_LOG_CARL_KEY_COUNT (SIM_LOG_EVAL_KEY_COUNT + CARL_STATE_PENALTIES)
_Static_assert(SIM_LOG_CARL_KEY_COUNT + 2 == SIM_LOG_KEY_CAPACITY, "the log keys' capacity");

int sim_log_key_count(int compute_eval_metrics) {
    return compute_eval_metrics ? SIM_LOG_EVAL_KEY_COUNT : SIM_LOG_TRAINING_KEY_COUNT;
}

const char *sim_log_key_name(int key_idx) {
    if (key_idx < 0 || key_idx >= SIM_LOG_KEY_CAPACITY) {
        return NULL;
    }
    return SIM_LOG_KEY_NAMES[key_idx];
}

/* my_log (binding.c:741-789) with the dict replaced by values[] in key order. */
static void sim_my_log(SimLogValues *values, const Drive *env, const Log *log, float n) {
    float total_distance_travelled = log->total_distance_travelled * n;
    float total_infractions = roundf(log->total_infractions * n);
    float avg_distance_per_infraction = total_distance_travelled / fmaxf(1.0f, total_infractions);
    float *out = values->values;
    int k = 0;
    out[k++] = n;
    out[k++] = log->pedestrian_collision_rate;
    out[k++] = log->pedestrian_crossings;
    out[k++] = log->pedestrian_bystanders;
    out[k++] = log->offroad_rate;
    out[k++] = log->episode_length;
    out[k++] = log->collision_rate;
    out[k++] = log->episode_return;
    out[k++] = log->red_light_violation_rate;
    out[k++] = log->stop_sign_violation_rate;
    out[k++] = log->comfort_violation_count;
    out[k++] = log->velocity_progress_sum;
    out[k++] = log->num_goals_reached;
    out[k++] = log->lane_center_rate;
    out[k++] = log->dnf_rate;
    out[k++] = log->score;
    out[k++] = log->avg_speed_per_agent;
    out[k++] = avg_distance_per_infraction;
    out[k++] = total_distance_travelled;
    out[k++] = total_infractions;
    out[k++] = log->reward_collision;
    out[k++] = log->reward_offroad;
    out[k++] = log->reward_red_light;
    out[k++] = log->reward_stop_sign;
    out[k++] = log->reward_goal;
    out[k++] = log->reward_lane_align;
    out[k++] = log->reward_lane_center;
    out[k++] = log->reward_comfort;
    out[k++] = log->reward_velocity;
    out[k++] = log->reward_timestep;
    out[k++] = log->reward_reverse;
    out[k++] = log->reward_overspeed;
    if (env->compute_eval_metrics) {
        out[k++] = log->at_fault_collision_rate;
        out[k++] = log->driving_direction_score;
        out[k++] = log->speed_limit_compliance;
        out[k++] = log->making_progress_rate;
        out[k++] = log->progress_ratio;
        out[k++] = log->comfort_score;
        out[k++] = log->multi_lane_time;
        out[k++] = log->multi_lane_score;
    }
    if (env->reward_mode == REWARD_MODE_CARL) {
        while (k < SIM_LOG_EVAL_KEY_COUNT) {
            out[k++] = NAN; /* an eval-only key without compute_eval_metrics: no metric */
        }
        for (int penalty = 0; penalty < CARL_STATE_PENALTIES; penalty++) {
            out[k++] = log->carl_share[penalty];
        }
    }
    if (env->human_pose_reward > 0.0f) {
        while (k < SIM_LOG_CARL_KEY_COUNT) {
            out[k++] = NAN; /* a key of another option: no metric */
        }
        /* only a replay environment has logged poses: no metric in self-play, where both would read 0 */
        const int replay = env->simulation_mode == SIMULATION_MODE_REPLAY;
        out[k++] = replay ? log->reward_human_pose : NAN;
        out[k++] = replay ? log->human_pose_share : NAN;
    }
    values->count = k;
}

/* vec_log (env_binding.h:268-312). */
int sim_vec_env_log(SimVecEnv *vec, float min_agent_episodes, SimLogValues *values) {
    const int num_keys = (int) (sizeof(Log) / sizeof(float));
    Log aggregate = {0};
    float *aggregate_fields = (float *) &aggregate;
    for (int i = 0; i < vec->env_count; i++) {
        const float *env_fields = (const float *) &vec->envs[i]->log;
        for (int j = 0; j < num_keys; j++) {
            aggregate_fields[j] += env_fields[j];
        }
    }
    if (aggregate.n < min_agent_episodes) {
        return 0;
    }
    for (int i = 0; i < vec->env_count; i++) {
        float *env_fields = (float *) &vec->envs[i]->log;
        for (int j = 0; j < num_keys; j++) {
            env_fields[j] = 0.0f;
        }
    }
    float n = aggregate.n;
    for (int i = 0; i < num_keys; i++) {
        aggregate_fields[i] /= n;
    }
    sim_my_log(values, vec->envs[0], &aggregate, n);
    return 1;
}

/* vec_per_episode_log (env_binding.h:198-234) with my_episode_to_dict (binding.c:694-739). */
int sim_vec_env_episode_logs(const SimVecEnv *vec, SimEpisodeLog *logs, int capacity) {
    if (capacity < vec->env_count) {
        return -1;
    }
    const int num_log_fields = (int) (sizeof(Log) / sizeof(float));
    int count = 0;
    for (int i = 0; i < vec->env_count; i++) {
        const Drive *env = vec->envs[i];
        if (env->log.n <= 0.0f) {
            continue;
        }
        SimEpisodeLog *out = &logs[count++];
        float n = env->log.n;
        Log normalized = env->log;
        float *normalized_fields = (float *) &normalized;
        for (int field_idx = 0; field_idx < num_log_fields; field_idx++) {
            normalized_fields[field_idx] /= n;
        }
        sim_my_log(&out->values, env, &normalized, n);
        out->active_agent_count = (float) env->active_agent_count;
        out->episode_timestep = (float) env->timestep;
        out->seed = env->log_episode_seed;
        out->map_path = env->map_name != NULL && env->map_name[0] != '\0' ? env->map_name : NULL;
        _Static_assert(sizeof out->scenario_id == sizeof env->scenario_id, "scenario_id capacity");
        memcpy(out->scenario_id, env->scenario_id, sizeof out->scenario_id);
        out->scenario_id[SIM_SCENARIO_ID_CAPACITY - 1] = '\0';
        out->env_slot = i;
    }
    return count;
}

/* ---- Replay capture: binding.c my_get (binding.c:98-197) and env_binding.h vec_get_obs_html_frame (env_binding.h:334-476) */

#define SIM_STATE_TRAJECTORY_LEN_LIMIT 10000 /* binding.c:46 */
#define SIM_STATE_SEGMENT_LEN_LIMIT 100000   /* binding.c:47 */

void sim_replay_field_counts(SimReplayFieldCounts *counts) {
    counts->agent_f32 = AGENT_F32_FIELDS;
    counts->agent_i32 = AGENT_I32_FIELDS;
    counts->metrics_f32 = METRICS_F32_FIELDS;
    counts->traffic_i16 = TRAFFIC_I16_FIELDS;
    counts->goal_xy = GOAL_XY_FIELDS;
    counts->reward_f32 = REWARD_F32_FIELDS;
    counts->reward_coefs = NUM_REWARD_COEFS;
    counts->agent_f32_goal_radius_idx = AGENT_F32_GOAL_RADIUS_IDX;
}

void sim_replay_feature_counts(SimReplayFeatureCounts *counts) {
    counts->ego = EGO_FEATURES;
    counts->reward_coefs = NUM_REWARD_COEFS;
    counts->partner = PARTNER_FEATURES;
    counts->partner_relative_velocity = PARTNER_RELATIVE_VELOCITY_FEATURES;
    counts->lane = LANE_FEATURES;
    counts->lane_speed_limit = LANE_SPEED_LIMIT_FEATURES;
    counts->boundary = BOUNDARY_FEATURES;
    counts->traffic_control = TRAFFIC_CONTROL_FEATURES;
    counts->traffic_control_yellow_remaining = TRAFFIC_CONTROL_YELLOW_REMAINING_FEATURES;
    counts->goal = GOAL_FEATURES;
}

void sim_vec_env_replay_scenario(const SimVecEnv *vec, int env_idx, SimReplayScenario *scenario) {
    const Drive *env = vec->envs[env_idx];
    scenario->map_name = env->map_name;
    scenario->scenario_id = env->scenario_id[0] != '\0' ? env->scenario_id : NULL;
    scenario->num_total_agents = env->agents != NULL && env->num_total_agents > 0 ? env->num_total_agents : 0;
    scenario->active_agent_count = env->active_agent_count;
    scenario->active_agent_indices = env->active_agent_indices;
    scenario->num_road_elements = env->road_elements != NULL && env->num_road_elements > 0 ? env->num_road_elements : 0;
    scenario->num_traffic_elements =
        env->traffic_elements != NULL && env->num_traffic_elements > 0 ? env->num_traffic_elements : 0;
}

void sim_vec_env_replay_agent(const SimVecEnv *vec, int env_idx, int agent_idx, SimReplayAgent *out) {
    const Agent *agent = &vec->envs[env_idx]->agents[agent_idx];
    int trajectory_size = agent->trajectory_size;
    trajectory_size = trajectory_size > 0 && trajectory_size < SIM_STATE_TRAJECTORY_LEN_LIMIT ? trajectory_size : 0;
    out->mark_as_expert = agent->mark_as_expert;
    out->sim_length = agent->sim_length;
    out->sim_width = agent->sim_width;
    out->trajectory_size = trajectory_size;
    out->log_x = agent->log_trajectory_x;
    out->log_y = agent->log_trajectory_y;
    out->log_heading = agent->log_heading;
    out->log_valid = agent->log_valid;
}

void sim_vec_env_replay_road(const SimVecEnv *vec, int env_idx, int road_idx, SimReplayRoad *out) {
    const RoadMapElement *road = &vec->envs[env_idx]->road_elements[road_idx];
    int point_count = road->segment_size;
    out->type = road->type;
    out->point_count = point_count > 0 && point_count < SIM_STATE_SEGMENT_LEN_LIMIT ? point_count : 0;
    out->x = road->x;
    out->y = road->y;
    out->z = road->z;
}

void sim_vec_env_replay_traffic(const SimVecEnv *vec, int env_idx, int traffic_idx, SimReplayTraffic *out) {
    const TrafficControlElement *traffic = &vec->envs[env_idx]->traffic_elements[traffic_idx];
    out->type = traffic->type;
    memcpy(out->stop_line, traffic->stop_line, sizeof out->stop_line);
}

void sim_vec_env_replay_frame(const SimVecEnv *vec, int env_idx, int agent_capacity, int traffic_capacity,
                              int goal_slots, float *agent_f32, int32_t *agent_i32, float *metrics_f32,
                              int16_t *traffic_i16, float *goals_f32, float *rewards_f32, float *coefs_f32) {
    const int goal_fields = goal_slots * GOAL_XY_FIELDS;
    memset(agent_f32, 0, sizeof(float) * (size_t) agent_capacity * AGENT_F32_FIELDS);
    memset(agent_i32, 0, sizeof(int32_t) * (size_t) agent_capacity * AGENT_I32_FIELDS);
    memset(metrics_f32, 0, sizeof(float) * (size_t) agent_capacity * METRICS_F32_FIELDS);
    memset(traffic_i16, 0, sizeof(int16_t) * (size_t) traffic_capacity * TRAFFIC_I16_FIELDS);
    memset(goals_f32, 0, sizeof(float) * (size_t) agent_capacity * (size_t) goal_fields);
    memset(rewards_f32, 0, sizeof(float) * (size_t) agent_capacity * REWARD_F32_FIELDS);
    memset(coefs_f32, 0, sizeof(float) * (size_t) agent_capacity * NUM_REWARD_COEFS);
    const Drive *drive = vec->envs[env_idx];
    const int agent_count = drive->num_total_agents < agent_capacity ? drive->num_total_agents : agent_capacity;
    const int traffic_count =
        drive->num_traffic_elements < traffic_capacity ? drive->num_traffic_elements : traffic_capacity;
    for (int i = 0; i < agent_count; i++) {
        const Agent *a = &drive->agents[i];
        float *f32 = agent_f32 + (size_t) i * AGENT_F32_FIELDS;
        int32_t *i32 = agent_i32 + (size_t) i * AGENT_I32_FIELDS;
        f32[0] = a->sim_x;
        f32[1] = a->sim_y;
        f32[2] = a->sim_z;
        f32[3] = a->sim_heading;
        f32[4] = a->sim_length;
        f32[5] = a->sim_width;
        f32[6] = a->sim_speed;
        f32[7] = a->steering_angle;
        f32[8] = a->accel_long;
        f32[9] = a->accel_lat;
        f32[10] = a->jerk_long;
        f32[11] = a->jerk_lat;
        f32[AGENT_F32_GOAL_RADIUS_IDX] = a->reward_coefs[REWARD_COEF_GOAL_RADIUS];
        i32[0] = i;
        i32[1] = a->type;
        i32[2] = a->sim_valid;
        i32[3] = a->active_agent;
        i32[4] = a->stopped;
        i32[5] = a->removed;
        i32[6] = a->current_lane_idx;
        i32[7] = -1;
        i32[8] = a->partner_blindness_counter > 0;
        i32[9] = a->phantom_braking_counter > 0;
        memcpy(metrics_f32 + (size_t) i * METRICS_F32_FIELDS, a->metrics_array, sizeof(float) * NUM_METRICS);
        memcpy(coefs_f32 + (size_t) i * NUM_REWARD_COEFS, a->reward_coefs, sizeof(float) * NUM_REWARD_COEFS);
    }
    for (int j = 0; j < drive->active_agent_count; j++) {
        const int agent_idx = drive->active_agent_indices[j];
        if (agent_idx >= agent_count) {
            continue;
        }
        agent_i32[(size_t) agent_idx * AGENT_I32_FIELDS + 7] = j;
        const Agent *active = &drive->agents[agent_idx];
        const int goal_count = active->goal_count < goal_slots ? active->goal_count : goal_slots;
        float *goals = goals_f32 + (size_t) agent_idx * (size_t) goal_fields;
        for (int goal_idx = active->current_goal_idx; goal_idx < goal_count; goal_idx++) {
            goals[goal_idx * GOAL_XY_FIELDS] = active->list_goal_x[goal_idx];
            goals[goal_idx * GOAL_XY_FIELDS + 1] = active->list_goal_y[goal_idx];
        }
        if (!drive->compute_eval_metrics || !drive->logs || j >= drive->logs_capacity) {
            continue;
        }
        const Log *log = &drive->logs[j];
        float *rewards = rewards_f32 + (size_t) agent_idx * REWARD_F32_FIELDS;
        rewards[REWARD_F32_EPISODE_RETURN_IDX] = log->episode_return;
        rewards[REWARD_F32_COLLISION_IDX] = log->reward_collision;
        rewards[REWARD_F32_OFFROAD_IDX] = log->reward_offroad;
        rewards[REWARD_F32_RED_LIGHT_IDX] = log->reward_red_light;
        rewards[REWARD_F32_STOP_SIGN_IDX] = log->reward_stop_sign;
        rewards[REWARD_F32_GOAL_IDX] = log->reward_goal;
        rewards[REWARD_F32_LANE_ALIGN_IDX] = log->reward_lane_align;
        rewards[REWARD_F32_LANE_CENTER_IDX] = log->reward_lane_center;
        rewards[REWARD_F32_COMFORT_IDX] = log->reward_comfort;
        rewards[REWARD_F32_VELOCITY_IDX] = log->reward_velocity;
        rewards[REWARD_F32_TIMESTEP_IDX] = log->reward_timestep;
        rewards[REWARD_F32_REVERSE_IDX] = log->reward_reverse;
        rewards[REWARD_F32_OVERSPEED_IDX] = log->reward_overspeed;
    }
    for (int i = 0; i < traffic_count; i++) {
        const TrafficControlElement *t = &drive->traffic_elements[i];
        int16_t *row = traffic_i16 + (size_t) i * TRAFFIC_I16_FIELDS;
        row[0] = 1;
        row[1] = (int16_t) t->type;
        if (t->states && drive->timestep >= 0 && drive->timestep < t->state_size) {
            row[2] = (int16_t) t->states[drive->timestep];
        }
    }
}

/* ---- Log-replay store: the file, mapped and checked (sim_api.h sim_replay_store_*) ---- */
#include "sim/replay_store.h"

/* ---- Log-replay store: the simulator's arithmetic for its packer (sim_api.h) ---- */

_Static_assert(UNKNOWN == 0, "sim/replay_store_format.h documents agent type 0 as unknown");

/* An agent that reads `track`'s arrays as its log. */
static void sim_replay_agent_from_log(Agent *agent, const SimReplayTrackLog *track, int index, int frame_count) {
    memset(agent, 0, sizeof *agent);
    agent->id = index;
    agent->type = track->type;
    agent->trajectory_size = frame_count;
    agent->log_trajectory_x = track->x;
    agent->log_trajectory_y = track->y;
    agent->log_trajectory_z = track->z;
    agent->log_heading = track->heading;
    agent->log_velocity_x = track->vx;
    agent->log_velocity_y = track->vy;
    agent->log_length = track->length;
    agent->log_width = track->width;
    agent->log_height = track->height;
    agent->log_valid = track->valid;
}

int sim_replay_remove_bad_trajectory(SimReplayTrackLog *tracks, int track_count, int frame_count, int scenario_length,
                                     int *removed_track, SimReplayStartMotion *start_motion, char *error,
                                     size_t error_capacity) {
    *removed_track = -1;
    if (track_count < 1 || frame_count < 1 || scenario_length < 0) {
        return sim_fail(error, error_capacity, "a scenario needs an agent, a frame and scenario_length >= 0");
    }
    Agent *agents = (Agent *) calloc((size_t) track_count, sizeof(Agent));
    int *indices = (int *) malloc((size_t) track_count * sizeof(int));
    unsigned char *valid_before = (unsigned char *) malloc((size_t) track_count);
    if (agents == NULL || indices == NULL || valid_before == NULL) {
        free(agents);
        free(indices);
        free(valid_before);
        return sim_fail(error, error_capacity, "out of memory for %d agents", track_count);
    }
    for (int i = 0; i < track_count; i++) {
        sim_replay_agent_from_log(&agents[i], &tracks[i], i, frame_count);
        agents[i].active_agent = i == 0;
        agents[i].mark_as_expert = i != 0;
        agents[i].controller = i == 0 ? CONTROLLER_POLICY : CONTROLLER_REPLAY;
        indices[i] = i;
        valid_before[i] = tracks[i].valid[0] == 1;
    }
    /* The state set_active_agents leaves in control_sdc_only: agent 0 active, every other one a replayed expert. Only
     * what remove_bad_trajectories and the functions it calls read is set (set_start_position, move_expert and
     * collision_check; no map, no random numbers with reward_randomization off). */
    Drive env;
    memset(&env, 0, sizeof env);
    env.simulation_mode = SIMULATION_MODE_REPLAY;
    env.control_mode = CONTROL_MODE_SDC_ONLY;
    env.scenario_length = scenario_length;
    env.log_dt = 1.0f; /* init_dynamics_state_from_log divides by it; what it computes is not read here */
    env.agents = agents;
    env.num_total_agents = track_count;
    env.num_agents = track_count;
    env.active_agent_count = 1;
    env.active_agent_indices = indices;
    env.static_agent_count = track_count - 1;
    env.static_agent_indices = indices + 1;
    env.expert_static_agent_count = track_count - 1;
    env.expert_static_agent_indices = indices + 1;
    remove_bad_trajectories(&env);
    for (int i = 0; i < track_count; i++) {
        if (i > 0 && valid_before[i] && tracks[i].valid[0] != 1) {
            *removed_track = i;
        }
        start_motion[i].vx = agents[i].sim_vx;
        start_motion[i].vy = agents[i].sim_vy;
        start_motion[i].speed_signed = agents[i].sim_speed_signed;
    }
    free(agents);
    free(indices);
    free(valid_before);
    return 0;
}

void sim_replay_track_state(const SimReplayTrackLog *track, int frame_count, const SimReplayStartMotion *start_motion,
                            SimReplayTrackState *state) {
    Agent agent;
    sim_replay_agent_from_log(&agent, track, 0, frame_count);
    Drive env;
    memset(&env, 0, sizeof env);
    env.control_mode = CONTROL_MODE_SDC_ONLY; /* move_expert takes the sizes from the log, as log replay does */
    env.agents = &agent;
    int stopped_steps = 0;
    for (int t = 0; t < frame_count; t++) {
        if (t == 0) {
            /* set_start_position for a replayed agent */
            if (track->valid[0] != 1) {
                invalidate_agent(&agent);
            } else if (track->type == UNKNOWN) {
                /* it leaves an agent of type unknown the motion it has: remove_bad_trajectories' in a first episode */
                load_pose_from_log(&agent, 0);
                agent.sim_vx = start_motion->vx;
                agent.sim_vy = start_motion->vy;
                agent.sim_speed = fabsf(start_motion->speed_signed); /* update_agent_speed: copysignf(speed, ..) */
                agent.sim_speed_signed = start_motion->speed_signed;
            } else {
                load_pose_from_log(&agent, 0);
                clear_agent_motion(&agent);
            }
        } else {
            env.timestep = t;
            move_expert(&env, 0);
            /* c_step's seconds_stopped rule */
            stopped_steps = agent.sim_speed < AGENT_STOPPED_SPEED_THRESHOLD ? stopped_steps + 1 : 0;
        }
        int valid = agent.sim_x != INVALID_POSITION;
        state->cos_heading[t] = valid ? agent.cos_heading : 0.0f;
        state->sin_heading[t] = valid ? agent.sin_heading : 0.0f;
        state->radius[t] = valid ? agent.radius : 0.0f;
        state->speed_signed[t] = valid ? agent.sim_speed_signed : 0.0f;
        state->vx[t] = valid ? agent.sim_vx : 0.0f;
        state->vy[t] = valid ? agent.sim_vy : 0.0f;
        /* collision_check's other_disp */
        state->disp[t]
            = valid ? compute_euclidean_distance(agent.sim_x, agent.sim_y, agent.prev_x, agent.prev_y) : 0.0f;
        state->stopped_steps[t] = (uint16_t) (stopped_steps > UINT16_MAX ? UINT16_MAX : stopped_steps);
    }
}

float sim_replay_invalid_position(void) {
    return INVALID_POSITION;
}

uint64_t sim_replay_trig_fingerprint(void) {
    uint64_t hash = UINT64_C(14695981039346656037); /* FNV-1a 64 */
    uint32_t state = UINT32_C(0x9E3779B9);
    for (int i = 0; i < 65536; i++) {
        state = state * UINT32_C(1664525) + UINT32_C(1013904223);
        /* headings in [-3.5, 3.5): the logs' are in [-pi, pi] */
        float heading = ((float) (state >> 8) / 16777216.0f * 2.0f - 1.0f) * 3.5f;
        float values[2] = {cosf(heading), sinf(heading)};
        unsigned char bytes[sizeof values];
        memcpy(bytes, values, sizeof values);
        for (size_t b = 0; b < sizeof bytes; b++) {
            hash ^= bytes[b];
            hash *= UINT64_C(1099511628211);
        }
    }
    return hash;
}

/* ---- Co-simulation (env_binding.h vec_set_agent_states ... vec_get_agent_goal_progress; one sub-environment) ---- */

_Static_assert(SIM_COSIM_METRIC_COUNT == NUM_METRICS, "metrics_array length");

static Drive *sim_cosim_env(const SimVecEnv *vec) {
    return vec->envs[0];
}

int sim_cosim_set_agent_states(SimVecEnv *vec, int count, const int *idx, const float *x, const float *y,
                               const float *z, const float *heading, const float *vx, const float *vy,
                               const float *yaw_rate, const float *accel_long, const float *seconds_stopped,
                               const float *steering, char *error, size_t error_capacity) {
    sim_enter(vec, 0);
    int status = c_set_agent_states(sim_cosim_env(vec), count, idx, x, y, z, heading, vx, vy, yaw_rate, accel_long,
                                    seconds_stopped, steering);
    sim_leave();
    if (status != 0) {
        return sim_fail(error, error_capacity,
                        "vec_set_agent_states: agent index out of range, non-finite state, negative seconds_stopped "
                        "or non-finite steering");
    }
    return 0;
}

int sim_cosim_set_agent_measured_motion(SimVecEnv *vec, int count, const int *idx, const float *yaw_rate,
                                        const float *accel_long, char *error, size_t error_capacity) {
    sim_enter(vec, 0);
    int status = c_set_agent_measured_motion(sim_cosim_env(vec), count, idx, yaw_rate, accel_long);
    sim_leave();
    if (status != 0) {
        return sim_fail(error, error_capacity,
                        "set_agent_measured_motion: agent index out of range or a non-finite yaw rate or acceleration");
    }
    return 0;
}

int sim_cosim_set_agent_sizes(SimVecEnv *vec, int count, const int *idx, const float *length, const float *width,
                              char *error, size_t error_capacity) {
    sim_enter(vec, 0);
    int status = c_set_agent_sizes(sim_cosim_env(vec), count, idx, length, width);
    sim_leave();
    if (status != 0) {
        return sim_fail(error, error_capacity,
                        "vec_set_agent_sizes: agent index out of range or non-positive size");
    }
    return 0;
}

void sim_cosim_recompute_observations(SimVecEnv *vec) {
    for (int i = 0; i < vec->env_count; i++) {
        sim_enter(vec, i);
        compute_observations(vec->envs[i]);
        sim_leave();
    }
}

int sim_cosim_traffic_element_count(const SimVecEnv *vec) {
    return sim_cosim_env(vec)->num_traffic_elements;
}

int sim_cosim_set_traffic_light_states(SimVecEnv *vec, const int *states, const float *yellow_remaining_s,
                                       char *error, size_t error_capacity) {
    sim_enter(vec, 0);
    int status = c_set_traffic_light_states(sim_cosim_env(vec), states, yellow_remaining_s);
    sim_leave();
    if (status != 0) {
        return sim_fail(error, error_capacity,
                        "vec_set_traffic_light_states: timestep outside the light state buffer, invalid state, or "
                        "yellow_remaining_s missing, non-finite, negative or above traffic_light_yellow_max_s");
    }
    return 0;
}

int sim_cosim_set_stop_signs(SimVecEnv *vec, int count, const float *lines, const float *headings,
                             int *element_count, char *error, size_t error_capacity) {
    Drive *env = sim_cosim_env(vec);
    sim_enter(vec, 0);
    int status = c_set_stop_signs(env, count, lines, headings);
    sim_leave();
    if (status != 0) {
        return sim_fail(error, error_capacity, "vec_set_stop_signs: non-finite value or zero-length stop line");
    }
    *element_count = env->num_traffic_elements;
    return 0;
}

int sim_cosim_set_traffic_light_lines(SimVecEnv *vec, int count, const int *indices, const float *lines,
                                      char *error, size_t error_capacity) {
    sim_enter(vec, 0);
    int status = c_set_traffic_light_lines(sim_cosim_env(vec), count, indices, lines);
    sim_leave();
    if (status != 0) {
        return sim_fail(error, error_capacity,
                        "vec_set_traffic_light_lines: index is not a traffic light, non-finite value or zero-length "
                        "line");
    }
    return 0;
}

int sim_cosim_set_agent_goals(SimVecEnv *vec, int agent_idx, int count, const float *gx, const float *gy,
                              const float *gz, const float *gdir_x, const float *gdir_y, char *error,
                              size_t error_capacity) {
    sim_enter(vec, 0);
    int status = c_set_agent_goals(sim_cosim_env(vec), agent_idx, count, gx, gy, gz, gdir_x, gdir_y);
    sim_leave();
    if (status != 0) {
        return sim_fail(error, error_capacity,
                        "vec_set_agent_goals: agent index out of range, waypoint count outside 1..%d, or non-finite "
                        "goal",
                        MAX_GOALS);
    }
    return 0;
}

int sim_cosim_set_agent_goal_lanes(SimVecEnv *vec, int agent_idx, int count, const int *lanes, char *error,
                                   size_t error_capacity) {
    Drive *env = sim_cosim_env(vec);
    if (agent_idx < 0 || agent_idx >= env->num_total_agents || count != env->agents[agent_idx].goal_count) {
        return sim_fail(error, error_capacity,
                        "set_agent_goal_lanes: agent index out of range or not one lane for each of the agent's goals");
    }
    for (int w = 0; w < count; w++) {
        if (lanes[w] != -1
            && (lanes[w] < 0 || lanes[w] >= env->num_road_elements
                || !is_drivable_road_lane(env->road_elements[lanes[w]].type))) {
            return sim_fail(error, error_capacity, "set_agent_goal_lanes: road element %d is no drivable lane", lanes[w]);
        }
    }
    for (int w = 0; w < count; w++) {
        if (lanes[w] != -1) {
            env->agents[agent_idx].list_goal_lane[w] = lanes[w];
        }
    }
    return 0;
}

int sim_cosim_set_agent_goal_radius(SimVecEnv *vec, int agent_idx, float radius_m, char *error, size_t error_capacity) {
    Drive *env = sim_cosim_env(vec);
    if (agent_idx < 0 || agent_idx >= env->num_total_agents) {
        return sim_fail(error, error_capacity, "set_agent_goal_radius: agent index out of range");
    }
    if (!(radius_m >= REWARD_BOUNDS[REWARD_COEF_GOAL_RADIUS].min_val
          && radius_m <= REWARD_BOUNDS[REWARD_COEF_GOAL_RADIUS].max_val)) {
        return sim_fail(error, error_capacity, "set_agent_goal_radius: %g m is outside the trained radii [%g, %g] m",
                        (double) radius_m, (double) REWARD_BOUNDS[REWARD_COEF_GOAL_RADIUS].min_val,
                        (double) REWARD_BOUNDS[REWARD_COEF_GOAL_RADIUS].max_val);
    }
    env->agents[agent_idx].reward_coefs[REWARD_COEF_GOAL_RADIUS] = radius_m;
    return 0;
}

int sim_cosim_agent_goal_progress(const SimVecEnv *vec, int agent_idx, int *current_goal_idx, int *goal_count,
                                  char *error, size_t error_capacity) {
    const Drive *env = sim_cosim_env(vec);
    if (agent_idx < 0 || agent_idx >= env->num_total_agents) {
        return sim_fail(error, error_capacity, "vec_get_agent_goal_progress: agent index out of range");
    }
    *current_goal_idx = env->agents[agent_idx].current_goal_idx;
    *goal_count = env->agents[agent_idx].goal_count;
    return 0;
}

int sim_cosim_active_agent_count(const SimVecEnv *vec) {
    return sim_cosim_env(vec)->active_agent_count;
}

void sim_cosim_active_agent_states(const SimVecEnv *vec, float *x, float *y, float *z, float *heading, int *id,
                                   float *length, float *width) {
    c_get_global_agent_state(sim_cosim_env(vec), 0, x, y, z, heading, id, length, width);
}

int sim_cosim_agent_metrics(const SimVecEnv *vec, int agent_idx, float *metrics, char *error, size_t error_capacity) {
    const Drive *env = sim_cosim_env(vec);
    if (agent_idx < 0 || agent_idx >= env->num_total_agents) {
        return sim_fail(error, error_capacity, "agent index %d out of range [0, %d)", agent_idx,
                        env->num_total_agents);
    }
    for (int m = 0; m < NUM_METRICS; m++) {
        metrics[m] = env->agents[agent_idx].metrics_array[m];
    }
    return 0;
}

int sim_cosim_total_agent_count(const SimVecEnv *vec) {
    return sim_cosim_env(vec)->num_total_agents;
}

void sim_cosim_constants(SimCosimConstants *constants) {
    constants->accel_long_norm = fabsf(ACCEL_LONG_LIMIT[0]);
    constants->steering_limit = STEERING_LIMIT;
    constants->agent_stopped_speed_threshold = AGENT_STOPPED_SPEED_THRESHOLD;
    constants->accel_long_max = ACCEL_LONG_LIMIT[1];
    constants->max_backward_speed = MAX_BACKWARD_SPEED;
    constants->accel_lat_norm = ACCEL_LAT_LIMIT[1];
    constants->goal_radius_min = REWARD_BOUNDS[REWARD_COEF_GOAL_RADIUS].min_val;
    constants->goal_radius_max = REWARD_BOUNDS[REWARD_COEF_GOAL_RADIUS].max_val;
    constants->accel_scale_min = REWARD_BOUNDS[REWARD_COEF_ACC].min_val;
    constants->accel_scale_max = REWARD_BOUNDS[REWARD_COEF_ACC].max_val;
    constants->stop_sign_trigger_half_depth_m = STOP_SIGN_TRIGGER_HALF_DEPTH_M;
    constants->steer_limit_random_min_rad = (double) STEER_LIMIT_RANDOM_MIN_RAD;
}
