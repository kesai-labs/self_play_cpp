/* C API of the simulator translation unit sim/sim.c (system gcc 15, reference flags). No Python, no C++ types.
 *
 * What it ports (reference: PufferDrive at sim/REFERENCE_COMMIT):
 *   - opengigaflow/ocean/drive/binding.c: my_shared (sub-env partition and map sampling), env_init + my_init
 *     (one sub-environment from the config), my_log, map_cache_preload / map_cache_release;
 *   - opengigaflow/ocean/env_binding.h: vectorize, vec_reset, vec_step, vec_log, vec_close;
 *   - the C-facing part of opengigaflow/ocean/drive/drive.py: string-to-enum mapping, derived kwargs
 *     (_env_init_kwargs, compute_effective_road_obs_count, _scripted_pedestrian_slots), constructor validation,
 *     observation sizes.
 * The stateful Python Drive object (numpy RNG, reset reseeding, resampling) lives in src/env/drive_worker.hpp and
 * the worker processes of vector.py in src/env/env_pool.hpp; both call this API.
 *
 * Thread safety (invariant enforced inside sim.c): every function that can touch the process-global map cache of
 * map_data.h (sim_map_cache_preload, sim_map_cache_release, sim_vec_env_create, sim_vec_env_destroy,
 * sim_partition_plan, sim_map_cache_live_count) takes one internal mutex, so they may be called from any thread.
 * sim_vec_env_reset, sim_vec_env_step and sim_vec_env_log take no lock: call them concurrently only on different
 * SimVecEnv handles. Shared map geometry is read-only after creation.
 *
 * Errors: a function that can fail writes a NUL-terminated message into error[0, error_capacity) and returns -1
 * (or NULL); error may be NULL when error_capacity is 0.
 */
#ifndef SPC_SIM_SIM_API_H
#define SPC_SIM_SIM_API_H

#include <stddef.h>
#include <stdint.h>

#include "sim/sim_env_config.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Enough for every message sim.c writes. */
#define SIM_ERROR_CAPACITY 1024

/* ---- Observation layout and action tables (constants.h; C++ must take them from here, never duplicate them) ---- */

/* One agent's observation row (drive.py num_obs, drive.h compute_observation_size), float32, column order:
 * ego, context (reward coefficients when reward_conditioning, then num_goals * goal features), partner slots,
 * lane slots, boundary slots, traffic-control slots, valid counts (lane, boundary, partner, traffic control). */
typedef struct SimObservationLayout {
    int ego_feature_count;                 /* EGO_FEATURES */
    int reward_coefficient_count;          /* NUM_REWARD_COEFS when reward_conditioning, else 0 */
    int goal_feature_count;                /* num_goals * GOAL_FEATURES */
    int context_feature_count;             /* reward_coefficient_count + goal_feature_count */
    int partner_slot_count;                /* obs_slots_partners_n */
    int partner_feature_count;             /* PARTNER_FEATURES + PARTNER_RELATIVE_VELOCITY_FEATURES */
    int lane_slot_count;                   /* obs_slots_lane_kept = int(obs_slots_lane_n * (1 - obs_dropout_lane)) */
    int lane_feature_count;                /* LANE_FEATURES + LANE_SPEED_LIMIT_FEATURES */
    int boundary_slot_count;               /* obs_slots_boundary_kept */
    int boundary_feature_count;            /* BOUNDARY_FEATURES */
    int traffic_control_slot_count;        /* obs_slots_traffic_controls_n */
    int traffic_control_feature_count;     /* TRAFFIC_CONTROL_FEATURES (+1 with obs_traffic_light_yellow_remaining);
                                              the last two columns are the type and state indices */
    int traffic_control_type_count;        /* NUM_TRAFFIC_CONTROL_TYPES */
    int traffic_control_state_count;       /* NUM_TRAFFIC_CONTROL_STATES */
    int valid_count_feature_count;         /* OBS_VALID_COUNT_FEATURES */
    int row_float_count;                   /* sum of all the above blocks */
} SimObservationLayout;

/* Pure function of the config; does not validate it. */
void sim_observation_layout(const SimEnvConfig *config, SimObservationLayout *layout);

/* Floats per agent action: (longitudinal, lateral), each in [-1, 1]. */
int sim_action_float_count(void);
/* JERK_LONG / JERK_LAT of constants.h in m/s^3; *count receives the table length. Static storage. */
const float *sim_jerk_long_values(int *count);
const float *sim_jerk_lat_values(int *count);
/* Discrete action classes: class k = long_idx * jerk_lat_count + lat_idx (the policy's decode order). */
int sim_discrete_action_count(void);
/* The policy's normalised action table (ocean/torch.py action_table), float32 math as torch does it:
 * long = jerk / -JERK_LONG[0] for negative jerk, jerk / JERK_LONG[last] otherwise; lat = jerk / JERK_LAT[last].
 * table: [sim_discrete_action_count()][2]. */
void sim_discrete_action_table(float *table);

/* ---- Validation and derived values ---- */

/* The checks drive.py's Drive constructor and binding.c (my_shared, my_init) apply before any map is read, in the
 * reference order; the first failure is reported. Also rejects enum values outside their enum. */
int sim_validate_env_config(const SimEnvConfig *config, char *error, size_t error_capacity);
/* drive.py _scripted_pedestrian_slots: int(ceil(round(scripted_pedestrian_ratio * agents_in_env, 6))). */
int sim_scripted_pedestrian_slots(const SimEnvConfig *config, int agents_in_env);

/* ---- Map cache (map_data.h preload_map_cache / release_preloaded_map_cache) ---- */

/* Builds and retains the geometry of map_paths[0, map_count) with the cache-relevant config keys; returns the
 * number of live cache entries, or -1. The geometry is identical to what sim_vec_env_create builds itself. */
int sim_map_cache_preload(const SimEnvConfig *config, const char *const *map_paths, int map_count, char *error,
                          size_t error_capacity);
/* Drops the references taken by one sim_map_cache_preload with the same arguments; frees unreferenced entries. */
int sim_map_cache_release(const SimEnvConfig *config, const char *const *map_paths, int map_count, char *error,
                          size_t error_capacity);
/* Live entries in the map cache (tests). */
int sim_map_cache_live_count(void);

/* ---- Sub-environment partition (binding.c my_shared, training mode: eval_mode 0) ---- */

/* Splits config->num_agents agents into sub-environments and samples one map per sub-environment with an RNG seeded
 * by seed (xoshiro256++, as my_shared). map_paths[0, num_maps) are the candidate maps (replay mode loads them to
 * count agents). capacity >= config->num_agents always suffices. Outputs: agent_offsets[0, env_count] (first agent
 * row of each sub-env, then the end), map_ids[0, env_count), env_count, maps_consumed. */
int sim_partition_plan(const SimEnvConfig *config, const char *const *map_paths, int num_maps, uint64_t seed,
                       int capacity, int *agent_offsets, int *map_ids, int *env_count, int *maps_consumed,
                       char *error, size_t error_capacity);

/* ---- One worker's sub-environments (env_init x env_count + vectorize) ---- */

/* Caller-owned buffers of one worker; rows = config->num_agents (one per agent, sub-environments in partition order).
 * Must outlive the SimVecEnv. The simulator writes observations, rewards, terminals, truncations and masks of the
 * rows its sub-environments cover, and reads actions. */
typedef struct SimAgentBuffers {
    float *observations;       /* [rows][layout.row_float_count]; NULL only when sim_vec_env_share_observations
                                * is called before the first reset or step */
    float *actions;            /* [rows][2], each in [-1, 1] */
    float *rewards;            /* [rows] */
    unsigned char *terminals;  /* [rows], 0 or 1 */
    unsigned char *truncations;/* [rows], 0 or 1 */
    unsigned char *masks;      /* [rows], 0 or 1 */
} SimAgentBuffers;

typedef struct SimVecEnv SimVecEnv;

/* Creates env_count sub-environments: sub-env i covers rows [agent_offsets[i], agent_offsets[i + 1]), plays map
 * map_paths[map_ids[i]] and is seeded with env_seeds[i] (each < 2^63). Like env_init, timestep is left at -1 so the
 * next reset regenerates the episode. NULL on failure (no sub-environment is left behind). */
SimVecEnv *sim_vec_env_create(const SimEnvConfig *config, const char *const *map_paths, int env_count,
                              const int *agent_offsets, const int *map_ids, const uint64_t *env_seeds,
                              SimAgentBuffers buffers, char *error, size_t error_capacity);
int sim_vec_env_count(const SimVecEnv *vec);
/* vec_reset: with seeds (one per sub-env, each < 2^63) every sub-env is reseeded first (my_reseed); NULL resets
 * without reseeding. Then c_reset on every sub-env. */
void sim_vec_env_reset(SimVecEnv *vec, const uint64_t *seeds);
/* vec_step: c_step on every sub-env (actions are read from the buffers). */
void sim_vec_env_step(SimVecEnv *vec);

/* ---- One sub-environment at a time (not in the reference)
 *
 * A worker's float32 observations are 3.4 MB per step at 1024 agents, far more than a core's cache holds, so
 * writing them to the per-row buffer and reading them back for the float16 transport moves every value through
 * main memory twice. On a node whose cores all simulate, memory traffic is what limits the simulator (measured on
 * a 2 x EPYC 9755 node: dropping the float16 pass alone gave 32 % more steps).
 *
 * sim_vec_env_share_observations makes every sub-environment write its observations to one scratch buffer, which
 * holds the rows of the largest sub-environment and so stays in the core's cache. This is exact because c_step
 * and c_reset rewrite all observation rows of their sub-environment (compute_observations clears and fills every
 * active agent's row) and the simulator never reads observations. The caller steps or resets one sub-environment
 * with the functions below and consumes its observations from the scratch before the next one runs:
 *     sim_vec_env_reseed(vec, seeds) + sim_vec_env_reset_one for every i   ==   sim_vec_env_reset(vec, seeds)
 *     sim_vec_env_step_one for every i, in order                           ==   sim_vec_env_step(vec)
 * Not available in eval mode, where a finished sub-environment keeps its last observation instead of rewriting it
 * (this build always simulates in training mode; the function checks it). Returns 0, or -1 with a message. */
int sim_vec_env_share_observations(SimVecEnv *vec, float *scratch, int scratch_rows, char *error,
                                   size_t error_capacity);
/* Rows that sub-environment env_idx writes: its active agents. */
int sim_vec_env_agent_count(const SimVecEnv *vec, int env_idx);
/* my_reseed on every sub-env: seeds[i] < 2^63. */
void sim_vec_env_reseed(SimVecEnv *vec, const uint64_t *seeds);
void sim_vec_env_reset_one(SimVecEnv *vec, int env_idx);
void sim_vec_env_step_one(SimVecEnv *vec, int env_idx);

/* ---- Observation functions (not in the reference)
 *
 * sim/fast_observations.h replaces the scans of the reference's partner and road observation code by exact
 * AVX-512 versions: the same values bit for bit, about a third of the simulator's time less on a loaded node. They
 * run on every CPU with AVX-512 F, BW, DQ, VL and BMI1/2; other CPUs run the reference's functions. */
/* 1 when this CPU runs the AVX-512 versions. */
int sim_fast_observations_available(void);
/* enabled != 0: this SimVecEnv computes its observations with the reference's functions from its next reset or
 * step on (creation computes none). For the test that compares the two and for measuring. */
void sim_vec_env_use_reference_observations(SimVecEnv *vec, int enabled);
/* Test hook: the selection of the nearest partners on caller data, as write_partner_obs runs it on the candidates
 * in range: the to_write (<= count) smallest of dist_sq[0, count) come to the front in ascending order, dz and
 * index move with them. version 0: the reference's selection sort. version 1: the same with vector minimum scans
 * (leaves the same arrays). version 2: the one-pass sorted buffer; returns 1 when it wrote the first to_write
 * entries (the entries behind them are then not the reference's), 0 when it found equal distances or to_write
 * above 32 and left the arrays untouched. Versions 1 and 2 need sim_fast_observations_available(), no NaN and no
 * -0 in dist_sq, and arrays of at least count + 16 entries (version 1 writes infinity behind the list). Returns 1
 * for versions 0 and 1. */
int sim_test_select_nearest_partners(float *dist_sq, float *dz, int *index, int count, int to_write, int version);

/* Log keys of my_log, in its insertion order; the eval-only keys come last and are present only when
 * compute_eval_metrics is set. */
#define SIM_LOG_KEY_CAPACITY 40
int sim_log_key_count(int compute_eval_metrics);
const char *sim_log_key_name(int key_idx);
/* Values of one my_log dict, as the float32 values the binding hands to Python: values[k] belongs to key k. */
typedef struct SimLogValues {
    int count; /* sim_log_key_count(compute_eval_metrics) */
    float values[SIM_LOG_KEY_CAPACITY];
} SimLogValues;
/* vec_log(vec, min_agent_episodes): sums the sub-env logs; when the summed episode count n reaches
 * min_agent_episodes, clears them, fills *values with the per-episode means of my_log and returns 1; otherwise
 * leaves them and returns 0. */
int sim_vec_env_log(SimVecEnv *vec, float min_agent_episodes, SimLogValues *values);
/* vec_close: c_close and free every sub-env. NULL is ignored. */
void sim_vec_env_destroy(SimVecEnv *vec);

#ifdef __cplusplus
}
#endif

#endif
