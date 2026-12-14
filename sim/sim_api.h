/* C API of the simulator translation unit sim/sim.c (toolchain gcc 16, reference flags). No Python, no C++ types.
 *
 * What it ports (reference: PufferDrive at commit c36636c5):
 *   - opengigaflow/ocean/drive/binding.c: my_shared (sub-env partition and map sampling), env_init + my_init
 *     (one sub-environment from the config), my_log, map_cache_preload / map_cache_release;
 *   - opengigaflow/ocean/env_binding.h: vectorize, vec_reset, vec_step, vec_log, vec_close, vec_per_episode_log;
 *   - the eval mode of my_shared and my_init for the self-play benchmarks (section "Eval mode");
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

#include "sim/replay_store_format.h"
#include "sim/sim_env_config.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Enough for every message sim.c writes. */
#define SIM_ERROR_CAPACITY 1024

/* ---- Observation layout and action tables (constants.h; C++ must take them from here, never duplicate them) ---- */

/* One agent's observation row (drive.py num_obs, drive.h compute_observation_size), float32, column order:
 * ego, context (reward coefficients when reward_conditioning, then num_goals * goal features), partner slots,
 * lane slots, boundary slots, traffic-control slots, valid counts (lane, boundary, partner, traffic control), and
 * the value head's own columns (not the reference's): reward_mode carl's (drive.h write_carl_critic_obs), then
 * human_pose_reward's (write_human_pose_critic_obs). */
typedef struct SimObservationLayout {
    int ego_feature_count;                 /* EGO_FEATURES, plus MEASURED_MOTION_OBS_FEATURES with obs_measured_motion */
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
    int critic_feature_count;              /* CARL_CRITIC_FEATURES in reward_mode carl, plus with human_pose_reward
                                              the columns human_pose_critic_inputs names (1 or 7); else 0: for the
                                              value head only, never the actor's input */
    int row_float_count;                   /* sum of all the above blocks */
} SimObservationLayout;

/* Pure function of the config; does not validate it. */
void sim_observation_layout(const SimEnvConfig *config, SimObservationLayout *layout);

/* Floats per agent action: (longitudinal, lateral), each in [-1, 1]. */
int sim_action_float_count(void);
/* JERK_LONG / JERK_LAT of constants.h in m/s^3; *count receives the table length. Static storage. */
const float *sim_jerk_long_values(int *count);
const float *sim_jerk_lat_values(int *count);
/* Discrete action classes: class k = long_idx * jerk_lat_count + lat_idx (the policy's decode order), and with
 * env.swerve_jerk_mps3 (ours) four more behind these 12: that lateral jerk to the right and to the left, while the
 * acceleration falls by 15 m/s^3 and while it is held. */
#define SIM_DISCRETE_ACTIONS_MAX 16
int sim_discrete_action_count(const SimEnvConfig *config);
/* Their jerks in m/s^3, jerks: [sim_discrete_action_count(config)][2] = (longitudinal, lateral). */
void sim_discrete_action_jerks(const SimEnvConfig *config, float *jerks);
/* The lateral jerk that an action's lateral value of 1 stands for, m/s^3: the largest of the classes'. */
float sim_jerk_lat_scale(const SimEnvConfig *config);
/* The policy's normalised action table (ocean/torch.py action_table), float32 math as torch does it:
 * long = jerk / -JERK_LONG[0] for negative jerk, jerk / JERK_LONG[last] otherwise; lat = jerk / sim_jerk_lat_scale.
 * table: [sim_discrete_action_count(config)][2]. */
void sim_discrete_action_table(const SimEnvConfig *config, float *table);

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
/* Float16 transport without a float32 pass over the scratch (after sim_vec_env_share_observations): from the next
 * reset or step on, every reset and step leaves its sub-environment's observation rows in rows as IEEE half
 * (VCVTPS2PH, round to nearest even), sub-environment i from row agent_offsets[i] on, [row][layout.row_float_count]:
 * the values a conversion of its float32 rows gives. The fast observation code (sim/fast_observations.h) builds one
 * agent's row at a time in a buffer of its own and converts it from the core's first-level cache with non-temporal
 * stores, so no float32 row reaches the scratch, which until 2026-11-24 took up to half of the core's second-level
 * cache per sub-environment and pushed the map data out of it; a sub-environment that runs the reference's functions
 * has its scratch rows converted after the call. Either way the scratch's contents are unspecified afterwards. rows
 * should be 16-byte aligned (any address works; aligned rows of a multiple of 8 values are written without being
 * read). Rows of a sub-environment beyond its active agents are never written. Needs AVX-512; returns 0, or -1 with a
 * message. */
int sim_vec_env_publish_float16(SimVecEnv *vec, uint16_t *rows, char *error, size_t error_capacity);

/* ---- Fast paths (not in the reference)
 *
 * sim/fast_observations.h replaces the scans of the reference's partner and road observation code by exact
 * AVX-512 versions, and sim/fast_step.h replaces c_step, collision_check, update_agent_z and find_lane_and_offroad by
 * versions that read compact copies of the same data (sim/fast_map.h): the same values bit for bit. They run on every
 * CPU with AVX-512 F, BW, DQ, VL, BMI1/2 and F16C; other CPUs run the reference's functions. */
/* 1 when this CPU runs the AVX-512 versions. */
int sim_fast_observations_available(void);
/* enabled != 0: this SimVecEnv runs the reference's functions in place of every fast path from its next reset or
 * step on (creation runs none); the name predates the fast paths outside the observations. For the tests that compare
 * the two and for measuring. */
void sim_vec_env_use_reference_observations(SimVecEnv *vec, int enabled);
/* The red-light check of the sub-environments outside the evaluation's semantics (not in the reference; sim/fast_step.h,
 * "Red lights by lane"). SIM_RED_LIGHT_RULE_LINES (the default) is the reference's: every light that is red, whose
 * stop line extended by 15 m beyond either end lies within the agent's footprint. SIM_RED_LIGHT_RULE_LANES keeps that
 * footprint test for every light and counts one when the agent drives on past its line, over it or beside it, along a
 * way that was red: at once when no other way is open to it, else by the way it takes through the junction. In self-play
 * an agent on a lane that only leads past the light, or on no lane, is held to the reference's check. Eval mode and the
 * co-simulation's semantics keep the reference's check whatever is set here. The rule by lane keeps in
 * Agent.red_light_latched_idx, besides -1 and the index of a light that counted, SIM_RED_LIGHT_LATCH_FRESH (not checked
 * since its reset) and SIM_RED_LIGHT_LATCH_LINES (Agent.red_light_lines holds the lights that are not decided yet, and
 * cleared ones whose lines are under the footprint). */
#define SIM_RED_LIGHT_RULE_LINES 0
#define SIM_RED_LIGHT_RULE_LANES 1
#define SIM_RED_LIGHT_LATCH_FRESH (-2)
#define SIM_RED_LIGHT_LATCH_LINES (-3)
void sim_vec_env_set_red_light_rule(SimVecEnv *vec, int rule);
int sim_vec_env_red_light_rule(const SimVecEnv *vec);
/* 1 when every fast path runs for this SimVecEnv: the CPU has AVX-512, it does not use the reference's functions, and
 * every sub-environment's map has its side table. For the tests that compare the fast paths with the reference's. */
int sim_vec_env_fast_paths_active(const SimVecEnv *vec);
/* Test hook: the selection of the nearest partners on caller data, as write_partner_obs runs it on the candidates
 * in range: the to_write (<= count) smallest of dist_sq[0, count) come to the front in ascending order, dz and
 * index move with them. version 0: the reference's selection sort. version 1: the same with vector minimum scans
 * (leaves the same arrays). version 2: the one-pass sorted buffer; returns 1 when it wrote the first to_write
 * entries (the entries behind them are then not the reference's), 0 when it found equal distances or to_write
 * above 32 and left the arrays untouched. Versions 1 and 2 need sim_fast_observations_available(), no NaN and no
 * -0 in dist_sq, and arrays of at least count + 16 entries (version 1 writes infinity behind the list). Returns 1
 * for versions 0 and 1. */
int sim_test_select_nearest_partners(float *dist_sq, float *dz, int *index, int count, int to_write, int version);
/* Test hooks: the inline fminf and fmaxf that the simulator unit uses in place of libm's (sim/inline_math.h); they
 * must return libm's bits for every pair of operands. */
float sim_test_fminf(float x, float y);
float sim_test_fmaxf(float x, float y);
/* Test hook: the end of the height update (drive.h update_agent_z from its qsort on) for `count` >= 1 neighbour
 * points with the distances dist and the heights z, in list order: the mean of the heights of the nearest ones in
 * the order of their distances. reference 0: sim/fast_step.h sim_average_nearest_z (places from vector compares for
 * up to 32 points without a NaN distance); reference 1: the reference's qsort and sum. Both arrays must be readable
 * for count entries. */
float sim_test_average_nearest_z(int reference, const float *dist, const float *z, int count);
/* Test hook: the road dropout's choice of rows for the lanes and the boundaries of one ego, on arrays that the call
 * first sets to 0 .. found - 1, with a generator seeded by `seed` (drive/rng.h rng_seed). reference 0: the fast
 * observations' sim_subsample_two_road_kinds (sim/fast_observations.h); reference 1: the reference's
 * subsample_road_observation_rows for the lanes and then for the boundaries. kept is what the reference passes: the
 * rows that stay, at most found. state_after gets the generator's state after the draws. Returns how often the fast
 * version had to make its draws one by one (0 for the reference, and without AVX-512, where the reference runs for
 * both). */
int sim_test_subsample_road_rows(int reference, uint64_t seed, int *lane_order, int lanes_found, int lanes_kept,
                                 int *edge_order, int edges_found, int edges_kept, uint64_t state_after[4]);
/* Test hook: what one agent of a sub-environment holds right now (drive.h Agent), for tests that compare the
 * replayed agents of the reference's replay mode with a tape of the scenario store. agent_idx is below the scenario's
 * num_total_agents (sim_vec_env_replay_scenario). In a tape SimVecEnv agent 0 is the sub-environment's ego and agent
 * k in 1 .. sim_test_tape_partner_count the k-th replayed agent of the frame the sub-environment is at, whose id is
 * its agent index in the scenario; ask for them before another sub-environment of the SimVecEnv is reset or stepped
 * (the sub-environments share the replayed agents' Agent structs). */
typedef struct SimTestAgentState {
    float x, y, z, heading, cos_heading, sin_heading, vx, vy, speed, speed_signed, length, width, height, radius;
    float prev_x, prev_y, prev_cos_heading, prev_sin_heading, seconds_stopped;
    int valid, type, id;
} SimTestAgentState;
void sim_test_agent_state(const SimVecEnv *vec, int env_idx, int agent_idx, SimTestAgentState *state);
/* Test hook: the replayed agents in the frame a tape sub-environment is at (0 for a SimVecEnv without tapes). */
int sim_test_tape_partner_count(const SimVecEnv *vec, int env_idx);
/* Test hooks: the grid cells of a tape map, and the road list of one of them as an ego's observation gets it: the list
 * built on demand, or with use_neighbor_cache the reference's cache entry. Returns the list's length and points *list
 * at it (NULL or unspecified when the length is 0); the first *lane_count entries are lanes. Any number of threads. */
struct SimTapeMaps;
int sim_test_tape_grid_cells(const struct SimTapeMaps *maps, int map);
int sim_test_tape_road_list(const struct SimTapeMaps *maps, int map, int cell, const uint16_t **list, int *lane_count);
/* Test and measurement hook: an agent's goals (agent_idx as for sim_test_agent_state). Slots current_goal_idx ..
 * goal_count - 1 hold the goals still ahead of it, in the order it is to reach them (a slot below current_goal_idx
 * may hold a reached goal, or nothing when the goals did not fill the window: zeros and lane -1); current_goal_idx ==
 * goal_count right after it reached the last one, which the step then replaces. */
#define SIM_TEST_GOAL_CAPACITY 20
typedef struct SimTestAgentGoals {
    int goal_count, current_goal_idx;
    float x[SIM_TEST_GOAL_CAPACITY], y[SIM_TEST_GOAL_CAPACITY], z[SIM_TEST_GOAL_CAPACITY];
    int lane[SIM_TEST_GOAL_CAPACITY];
} SimTestAgentGoals;
void sim_test_agent_goals(const SimVecEnv *vec, int env_idx, int agent_idx, SimTestAgentGoals *goals);
/* Measurement hook (tests/env/replay_audit.cpp, mode redlights): a sub-environment's traffic controls as its current
 * step reads them, at most capacity of them (the return value is their count), and an agent's red-light state.
 * state and previous_state are the control's states at the sub-environment's step and the step before
 * (TRAFFIC_CONTROL_STATE_*, -1 where it has none); stop_line and heading are the simulator's (stop_line in the
 * agents' frame, as SimTestAgentState). red_light_latched_idx is the index of the light whose red stop line the
 * agent's footprint lies on (drive.h check_red_light_footprint; -1: none): the step that sets it from -1 is a red-light
 * violation. current_lane_idx is the road element the agent was last matched to and route its route's lanes (the
 * first SIM_TEST_ROUTE_CAPACITY of route_length; a replayed ego's route is its logged path), both in controlled_lanes'
 * numbering. With the rule by lane the latch is a light only once that light counted; it may also be
 * SIM_RED_LIGHT_LATCH_FRESH or SIM_RED_LIGHT_LATCH_LINES, and then red_light_lines lists the agent's red_light_line_count
 * lights: index + 1 for a cleared one, -(index + 1) for an undecided one (sim/fast_step.h). red_light_violation:
 * the agent's last step counted a red-light violation, by its SimVecEnv's rule (drive.h metrics_array[RED_LIGHT_IDX];
 * a stopped agent's is from the step that stopped it); stopped: an infraction whose behavior is stop has stopped it
 * (it stands where it was for the rest of the episode). */
#define SIM_TEST_CONTROLLED_LANE_CAPACITY 16
typedef struct SimTestTrafficControl {
    int type, state, previous_state, junction_id, controlled_lane_count;
    int controlled_lanes[SIM_TEST_CONTROLLED_LANE_CAPACITY]; /* the first ones, up to the capacity */
    /* each controlled lane's first and last point's distance from the stop line, in m (-1: no such lane) */
    float controlled_lane_start_m[SIM_TEST_CONTROLLED_LANE_CAPACITY], controlled_lane_end_m[SIM_TEST_CONTROLLED_LANE_CAPACITY];
    float stop_line[6], heading;
} SimTestTrafficControl;
int sim_test_traffic_controls(const SimVecEnv *vec, int env_idx, SimTestTrafficControl *controls, int capacity);
#define SIM_TEST_ROUTE_CAPACITY 64
#define SIM_TEST_RED_LIGHT_LINE_CAPACITY 32
typedef struct SimTestAgentLights {
    int red_light_latched_idx, current_lane_idx, timestep, route_length, red_light_violation, stopped;
    int red_light_line_count, red_light_lines[SIM_TEST_RED_LIGHT_LINE_CAPACITY];
    int route[SIM_TEST_ROUTE_CAPACITY];
} SimTestAgentLights;
void sim_test_agent_lights(const SimVecEnv *vec, int env_idx, int agent_idx, SimTestAgentLights *lights);
/* Measurement hook (tests/env/replay_audit.cpp, mode selfplay_redlights), for a SimVecEnv whose config disables the
 * step's own red-light check (disable_red_light_infractions): after a step, runs the check of the SimVecEnv's rule for
 * one agent as the step would have (drive.h compute_metrics: the step's light states, the agent's latch, which it
 * updates), so that two SimVecEnvs that differ only in their rule drive alike and each keeps its rule's latches.
 * 1 when the check counts a violation; 0 for an agent the step does not check (stopped, removed, invalid, a map
 * without lights) and for a tape SimVecEnv. */
int sim_test_check_red_light(SimVecEnv *vec, int env_idx, int agent_idx);
/* Measurement hook (tests/env/replay_audit.cpp, mode selfplay_redlights): how an agent stands to traffic control
 * light_idx as the rule by lane sees it (sim/fast_step.h check_red_light_by_lane): near, its centre within the
 * reference's trigger distance of the stop line's middle and within Z_BUFFER of its height; past, its centre beyond
 * the line along the light's heading; on, its current lane is one of the light's movement lanes; approach, one of its
 * approach lanes; fits, it fits a movement lane (within 1.5 m and 20 degrees). along_m is the centre's signed distance
 * past the line, lateral_m its distance from the line's middle along the line, half_length_m half the line's length,
 * heading_diff the agent's heading minus the light's, wrapped to [-pi, pi] (the reference's check needs |heading_diff|
 * < pi / 2). All zero for no such control. */
typedef struct SimTestRedLightRelation {
    int near, past, on, fits, approach;
    float along_m, lateral_m, half_length_m, heading_diff;
} SimTestRedLightRelation;
void sim_test_red_light_relation(const SimVecEnv *vec, int env_idx, int agent_idx, int light_idx,
                                 SimTestRedLightRelation *relation);

/* Log keys of my_log, in its insertion order; the eval-only keys come next and are present only when
 * compute_eval_metrics is set. Ours, not the reference's: in reward_mode carl the four keys carl/<penalty>_share
 * come last (the mean over agents of the share of an agent's distance spent in that state penalty, weighted by
 * severity: drive.h carl_state_severities), and the eval-only keys before them are NaN without compute_eval_metrics
 * (keys are positional; a NaN value is no metric: env/env_metrics.cpp). With human_pose_reward two more keys come
 * behind those (the keys before them NaN where their option is off): reward_components/human_pose, the reward's sum
 * over an episode, and human_pose_share, the mean over an agent's steps of the share of the reward's maximum it earned
 * (1: always at the logged pose); both NaN outside replay mode, where no agent has a log. sim_log_key_count gives the
 * reference's counts; a carl-mode log has 44 values, one with human_pose_reward SIM_LOG_KEY_CAPACITY. */
#define SIM_LOG_KEY_CAPACITY 46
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

/* ---- Eval mode (drive.py with eval_mode 1: the benchmark evaluation of rl.py eval)
 *
 * Ported: the benchmark path in gigaflow simulation (self-play benchmarks), and its failure re-runs (eval_map_indices,
 * eval_scenario_seeds with use_exact_episode_seed) with the replay capture of the viewer's pages (my_get,
 * vec_get_obs_html_frame). Not ported: replay simulation in eval mode, eval_training_render. Each function refuses
 * what is not ported.
 *
 * In eval mode a sub-environment plays one episode of scenario_length steps and then freezes: its last c_step logs
 * the episode (add_log) and returns without new observations, and further steps do nothing. The caller reads the
 * episodes with sim_vec_env_episode_logs and replaces the sub-environments with the next batch of scenarios. */

/* binding.c my_shared with eval_mode 1, gigaflow (binding.c:206-317): the sub-environments of one eval batch. The batch
 * takes the scenarios starting_map_counter, starting_map_counter + 1, ..., at most num_eval_scenarios of them and as
 * many as fit into config->num_agents rows with config->max_agents_per_env agents each; scenario i plays map
 * (starting_map_counter + i) % num_maps, or with map_indices (a failure re-run's eval_map_indices, the pairs not yet
 * played; map_index_count of them, each in [0, num_maps)) map map_indices[i], and then at most map_index_count
 * scenarios. seed is checked like the reference's (below 2^63) but draws nothing, as there. Outputs as
 * sim_partition_plan; *maps_consumed = *env_count = the scenarios this batch takes. Fails when not even one scenario
 * fits into num_agents rows (the reference would then run a worker without sub-environments). */
int sim_partition_plan_eval(const SimEnvConfig *config, int num_maps, uint64_t seed, int starting_map_counter,
                            const int *map_indices, int map_index_count, int num_eval_scenarios, int capacity,
                            int *agent_offsets, int *map_ids, int *env_count, int *maps_consumed, char *error,
                            size_t error_capacity);

/* sim_vec_env_create with the Drive constructor's eval_mode 1 (drive.py _env_init_kwargs, binding.c my_init): eval
 * spawn sizes and margins, no training randomisation of traffic lights, episodes that freeze instead of restarting.
 * use_exact_episode_seed 1 (a failure re-run, drive.py with eval_scenario_seeds): every episode of sub-environment i is
 * the one with episode seed env_seeds[i] (the logged "seed" of an evaluated episode), instead of a draw from its seed
 * stream. Refuses the configurations that are not ported (see above). */
SimVecEnv *sim_vec_env_create_eval(const SimEnvConfig *config, const char *const *map_paths, int env_count,
                                   const int *agent_offsets, const int *map_ids, const uint64_t *env_seeds,
                                   int use_exact_episode_seed, SimAgentBuffers buffers, char *error,
                                   size_t error_capacity);

/* One finished eval episode of one sub-environment: env_binding.h vec_per_episode_log + binding.c my_episode_to_dict
 * (binding.c:694-739). Field names are the keys of the reference's dict. */
#define SIM_SCENARIO_ID_CAPACITY 128 /* Drive.scenario_id */
typedef struct SimEpisodeLog {
    SimLogValues values;      /* my_log of the sub-environment's log divided field by field by its n, with that n */
    float active_agent_count; /* "active_agent_count": (float) env->active_agent_count */
    float episode_timestep;   /* "episode_timestep": (float) env->timestep */
    uint64_t seed;            /* "seed": env->log_episode_seed, the episode's seed (below 2^63) */
    const char *map_path;     /* "map_name": the map file as given at creation (the reference's full path); NULL when
                                 empty (the reference then leaves the key out). Valid until the vector is destroyed. */
    char scenario_id[SIM_SCENARIO_ID_CAPACITY]; /* "scenario_id"; empty: the reference leaves the key out */
    int env_slot;             /* "env_slot": the sub-environment's index in the vector */
} SimEpisodeLog;
/* vec_per_episode_log: one entry per sub-environment whose log holds a finished episode (log.n > 0), in sub-environment
 * order; logs[0, capacity) with capacity >= sim_vec_env_count(vec). Returns the number written, or -1 when capacity is
 * too small. Does not clear the logs (the reference reads them once, right before it closes the sub-environments). */
int sim_vec_env_episode_logs(const SimVecEnv *vec, SimEpisodeLog *logs, int capacity);

/* ---- Replay capture (the pages of failed episodes: drive.py _initialize_replay_captures / _capture_replay_step)
 *
 * The static scenario of a sub-environment as binding.c my_get exports it, and its current frame as
 * env_binding.h vec_get_obs_html_frame writes it. Pointers point into the simulator's memory and stay valid until the
 * vector is destroyed (the static data does not change during an episode). */

/* Fields per row of the frame arrays (constants.h): AGENT_F32_FIELDS, AGENT_I32_FIELDS, METRICS_F32_FIELDS,
 * TRAFFIC_I16_FIELDS, GOAL_XY_FIELDS per goal slot, REWARD_F32_FIELDS, NUM_REWARD_COEFS; and the agent_f32 column
 * that holds the goal radius (AGENT_F32_GOAL_RADIUS_IDX). */
typedef struct SimReplayFieldCounts {
    int agent_f32, agent_i32, metrics_f32, traffic_i16, goal_xy, reward_f32, reward_coefs, agent_f32_goal_radius_idx;
} SimReplayFieldCounts;
void sim_replay_field_counts(SimReplayFieldCounts *counts);
/* Observation feature counts the viewer's metadata names (constants.h). */
typedef struct SimReplayFeatureCounts {
    int ego, reward_coefs, partner, partner_relative_velocity, lane, lane_speed_limit, boundary, traffic_control,
        traffic_control_yellow_remaining, goal;
} SimReplayFeatureCounts;
void sim_replay_feature_counts(SimReplayFeatureCounts *counts);

typedef struct SimReplayScenario {
    const char *map_name;              /* NULL when the sub-environment has none (my_get: None) */
    const char *scenario_id;           /* NULL when empty */
    int num_total_agents;              /* the agent list's length */
    int active_agent_count;
    const int *active_agent_indices;   /* [active_agent_count] */
    int num_road_elements;
    int num_traffic_elements;
} SimReplayScenario;
void sim_vec_env_replay_scenario(const SimVecEnv *vec, int env_idx, SimReplayScenario *scenario);
/* One agent of my_get's list (binding.c agent_state_list): its logged trajectory (empty unless 0 < size < 10,000, as
 * there), its size and whether it replays as an expert. */
typedef struct SimReplayAgent {
    int mark_as_expert;
    float sim_length, sim_width;
    int trajectory_size;
    const float *log_x, *log_y, *log_heading;
    const int *log_valid;
} SimReplayAgent;
void sim_vec_env_replay_agent(const SimVecEnv *vec, int env_idx, int agent_idx, SimReplayAgent *agent);
/* One road element (binding.c road_state_list): its id is its index; its points (none unless 0 < count < 100,000). */
typedef struct SimReplayRoad {
    int type;
    int point_count;
    const float *x, *y, *z;
} SimReplayRoad;
void sim_vec_env_replay_road(const SimVecEnv *vec, int env_idx, int road_idx, SimReplayRoad *road);
/* One traffic control (binding.c traffic_state_list). */
typedef struct SimReplayTraffic {
    int type;
    float stop_line[6];
} SimReplayTraffic;
void sim_vec_env_replay_traffic(const SimVecEnv *vec, int env_idx, int traffic_idx, SimReplayTraffic *traffic);
/* vec_get_obs_html_frame for one sub-environment: zero-fills the seven arrays, then writes its current frame:
 * agent_f32 [agent_capacity][agent_f32], agent_i32 [..][agent_i32], metrics_f32 [..][metrics_f32],
 * traffic_i16 [traffic_capacity][traffic_i16], goals_f32 [agent_capacity][goal_slots * goal_xy],
 * rewards_f32 [..][reward_f32], coefs_f32 [..][reward_coefs] (field counts of sim_replay_field_counts). Agents and
 * traffic controls beyond the capacities are left out, as there. */
void sim_vec_env_replay_frame(const SimVecEnv *vec, int env_idx, int agent_capacity, int traffic_capacity,
                              int goal_slots, float *agent_f32, int32_t *agent_i32, float *metrics_f32,
                              int16_t *traffic_i16, float *goals_f32, float *rewards_f32, float *coefs_f32);

/* ---- Log-replay store: the simulator's own arithmetic for its packer (src/replay, sim/replay_store_format.h) ----
 *
 * A tape of the store holds, per frame, the state the reference's replay shows for a replayed agent. The packer takes
 * every such number from here, so it is the reference's functions that compute it, in this translation unit and with
 * its floating-point flags. None of these touches the map cache or any other shared state. */

/* One agent's log as the scenario file has it: frame_count values per array (the caller's memory). */
typedef struct SimReplayTrackLog {
    int type; /* constants.h: 0 unknown, 1 vehicle, 2 pedestrian, 3 cyclist */
    float *x, *y, *z, *heading, *vx, *vy, *length, *width, *height;
    int *valid;
} SimReplayTrackLog;

/* The motion an agent has when remove_bad_trajectories returns: what its last move_expert of that pass over the log
 * left (the log's velocity at frame scenario_length - 1 for an agent that was valid in every frame before it; no
 * motion for one the pass found invalid at some frame, which it does not move again). It matters for agents of type
 * unknown: set_start_position gives them their pose and leaves their motion alone, so in an environment's first
 * episode such an agent shows this motion at frame 0. */
typedef struct SimReplayStartMotion {
    float vx, vy, speed_signed;
} SimReplayStartMotion;

/* drive.h remove_bad_trajectories on a scenario whose agent 0 is the policy's and every other agent replays its log
 * (control_sdc_only): the replayed agent that the logged ego first runs into within scenario_length steps, among the
 * agents that are valid without a gap from frame 0 on, gets its frame 0 made invalid (x and y INVALID_POSITION, valid
 * 0) in the caller's arrays. *removed_track is that agent's index, or -1 when there is none. start_motion
 * [track_count] receives every agent's motion after the pass. Returns 0, or -1 with a message (out of memory, counts
 * below 1). */
int sim_replay_remove_bad_trajectory(SimReplayTrackLog *tracks, int track_count, int frame_count, int scenario_length,
                                     int *removed_track, SimReplayStartMotion *start_motion, char *error,
                                     size_t error_capacity);

/* What a replayed agent shows at every frame of its log, in the first episode of an environment (the arrays hold
 * frame_count values; an invalid frame gets zeros): frame 0 as set_start_position leaves it at a reset
 * (load_pose_from_log and displacement 0; no motion, that is vx, vy and speed_signed 0, for a typed agent and
 * *start_motion, the agent's entry of sim_replay_remove_bad_trajectory, for one of type unknown), a later frame as
 * move_expert leaves it. `track` is the log after sim_replay_remove_bad_trajectory. cos_heading and sin_heading are
 * cosf and sinf of the logged heading, radius is update_agent_radius's, speed_signed update_agent_speed's (the speed
 * is its absolute value), disp collision_check's distance between the pose and the previous one (the pose itself when
 * the frame before was not valid). stopped_steps is the number of steps in a row, up to and including the frame, at
 * which c_step counts the agent as stopped (speed < AGENT_STOPPED_SPEED_THRESHOLD; an invalid agent has speed 0);
 * frame 0 counts none, as no step leads to it. */
typedef struct SimReplayTrackState {
    float *cos_heading, *sin_heading, *radius, *speed_signed, *vx, *vy, *disp;
    uint16_t *stopped_steps;
} SimReplayTrackState;
void sim_replay_track_state(const SimReplayTrackLog *track, int frame_count, const SimReplayStartMotion *start_motion,
                            SimReplayTrackState *state);

/* INVALID_POSITION (constants.h): where the simulator parks an invalid agent. A valid logged pose must not be near
 * it, or the observation and collision code would see the parked agents. */
float sim_replay_invalid_position(void);

/* A hash of this machine's cosf and sinf over 65,536 fixed arguments. A store records the packing machine's value:
 * its tapes hold cosf and sinf of every heading, and they are the simulator's bits only where libm agrees. */
uint64_t sim_replay_trig_fingerprint(void);

/* ---- Log-replay store: reading it (sim/replay_store.h) ----
 *
 * The store stays mapped read-only until it is closed; every pointer below points into the mapping. */
typedef struct SimReplayStore SimReplayStore;

/* Maps the file and checks its header and tables completely (not the tapes: sim_replay_store_check_tape). NULL with
 * a message on failure. */
SimReplayStore *sim_replay_store_open(const char *path, char *error, size_t error_capacity);
/* Maps every page of the store in the calling process, and reads from the file those the page cache does not hold,
 * so that nothing that reads the store afterwards takes a page fault (sim/replay_store.h: on CephFS every 4 KB page
 * faults on its own under a lock of the file). The memory is the file's page cache, shared by every process that
 * maps the store; the process's resident size grows by the store's size. Returns 0, or -1 with a message: the file
 * cannot be read to the end it had when it was opened, no memory, or a kernel before 5.14. */
int sim_replay_store_populate(const SimReplayStore *store, char *error, size_t error_capacity);
/* NULL is ignored. Nothing may still point into the store. */
void sim_replay_store_close(SimReplayStore *store);
const SimReplayStoreHeader *sim_replay_store_header(const SimReplayStore *store);
/* Indices are below the header's counts; no check. */
const SimReplayStoreMap *sim_replay_store_map(const SimReplayStore *store, int map);
const SimReplayStoreDataset *sim_replay_store_dataset(const SimReplayStore *store, int dataset);
const SimReplayStoreScenario *sim_replay_store_scenario(const SimReplayStore *store, int scenario);
const char *sim_replay_store_scenario_id(const SimReplayStore *store, int scenario);
const SimReplayTapeHeader *sim_replay_store_tape(const SimReplayStore *store, int scenario);
/* Checks one tape completely: every section and frame block inside the tape, route and controlled lanes roads of its
 * map, the ego valid and finite in every frame, each block's tracks ascending partners, each previous entry the same
 * track one frame earlier, finite numbers, and the header's count of typed partners in frame 0. Reads the whole
 * tape. Returns 0, or -1 with a message. */
int sim_replay_store_check_tape(const SimReplayStore *store, int scenario, char *error, size_t error_capacity);

/* ---- Tape environments: log-replay sub-environments on a scenario store (sim/replay_tape.h) ----
 *
 * A tape environment has one policy agent, the ego of a logged scenario, and replays every other agent from the
 * scenario's tape. Each reset takes another scenario of the store, and the episode is, bit for bit, the first episode
 * of a sub-environment that sim_vec_env_create makes for that scenario in replay mode with the scenario's seed
 * (except that the row of an ego that was removed at the end of its route, which has mask 0, lists no partner where
 * the reference lists the agents parked with it: sim/replay_tape.h, "The one difference").
 * The config: simulation_mode replay, control_mode control_sdc_only, sdc_controller policy, goal_source route,
 * init_step 0, scenario_length = the tapes' frames - 1, dt = the tapes' step, and speed_limit_random_prob,
 * partner_blindness_prob, phantom_braking_prob and scripted_pedestrian_ratio 0.
 * use_neighbor_cache changes no result. 1: every map is loaded with the reference's road lists of all its grid cells
 * (2026-12-07: 32 GB and over 6 minutes for NuRec's 1,739 scenes, against 5 GB and 7 s). 0, for a training: a cell's
 * list is built when an ego's observation first asks for it (sim/fast_map.h SimNeighborCell). */

/* The store's maps, loaded once per process and shared by its tape SimVecEnvs, which add road lists to them
 * (use_neighbor_cache 0; safe from any number of threads) and write nothing else. */
typedef struct SimTapeMaps SimTapeMaps;
/* Checks the config against the store (see above; also that cosf and sinf give the bits the store was packed with),
 * then loads every map of the store's table from map_dir (the folder "maps" next to the store) into the map cache,
 * each checked against the table's size, hash and road count. NULL with a message on failure. The store must stay
 * open until the maps are released. */
SimTapeMaps *sim_tape_maps_load(const SimEnvConfig *config, const SimReplayStore *store, const char *map_dir,
                                char *error, size_t error_capacity);
/* Unloads the maps. NULL is ignored. Returns 0, or -1 with a message while a tape SimVecEnv still uses them. */
int sim_tape_maps_release(SimTapeMaps *maps, char *error, size_t error_capacity);
int sim_tape_maps_count(const SimTapeMaps *maps);

typedef struct SimTapeOptions {
    /* [the store's dataset_count] weights (finite, >= 0, one above 0) of the datasets in the draw of an episode's
     * scenario: a dataset by weight, then one of its scenarios, each as likely as any other. NULL: the datasets'
     * scenario counts, that is every scenario of the store as likely as any other. */
    const double *dataset_weights;
    /* 0: a step reads the replayed agents from the tape where it can (sim/replay_tape.h, "The lean step"). 1: it
     * copies every replayed agent of the frame into an Agent struct first, as it does anyway where it cannot (the
     * reference's functions, the evaluation metrics). The results are the same; this is slower, and for tests. */
    int place_all_partners;
    /* 0: the reference's replay mode: an ego that has reached the goal at its route's end is given that goal again
     * (the route has no room for another), until less than goal_radius of the route is left. With
     * reward_randomization the radius within which a goal counts as reached is drawn from 2 to 12 m, so an ego that
     * stays inside it reaches the goal again at every step, each time with reward_goal. 1: reaching the goal at the
     * route's end ends the ego's episode, with the goal's reward: the ego is removed, as at the route's end
     * (sim/fast_step.h generate_new_goals_from_route). */
    int retire_at_route_end;
    /* 1: reaching the goal at the route's end ends the episode as its time limit does, whatever retire_at_route_end
     * says: a truncation, with the goal still in the last observation and without the goal's reward, so the critic's
     * value of that observation stands for the goal and what would follow it (sim/fast_step.h compute_rewards). An ego
     * that has no route left at its reset is removed there, as without the option. */
    int truncate_at_route_end;
    /* 0: an episode starts wherever its scenario's log does. 1: a reset that draws its scenario draws again while the
     * ego's logged start fails self-play's road-edge test of a spawn (its box, 10 % larger, crosses a road edge) or the
     * reset itself ends the episode (off the road, inside another agent, its route used up): sim/replay_tape.h
     * sim_tape_start_is_valid. A scenario named by sim_vec_env_tape_next is played as it is. */
    int valid_starts_only;
    /* 0: the ego's top speed is the drawn one (C_vel), also where its log is faster: the ego starts with the log's speed
     * and the first step cuts it to the top speed, in front of replayed agents that do not react. 1: the top speed is at
     * least 1.1 times the fastest speed of the log, as far as conditioning_speed_scale allows; a smaller draw is moved into
     * the range from there to the largest top speed, with no draw more (sim/replay_tape.h sim_tape_cover_log_speed). */
    int top_speed_covers_log;
    /* For measurements of a store (not a training): 1: the ego replays its own log, as a replayed agent does
     * (move_expert), and is scored as the policy's ego is (metrics, rewards, goals, its episode's log); the actions
     * are not read. What the logged drivers do in the simulator's terms: their infractions, their goals. */
    int ego_follows_log;
} SimTapeOptions;

/* A SimVecEnv of env_count tape environments, one row each (config->num_agents == env_count; the buffers as for
 * sim_vec_env_create). env_seeds [env_count] seed the generators that draw each episode's scenario and its seed.
 * options may be NULL (zeros). Every function for a SimVecEnv works on it, except the co-simulation and the viewer
 * functions. One thread at a time may use it, like any SimVecEnv; `maps` must outlive it. NULL with a message on
 * failure. */
SimVecEnv *sim_vec_env_create_tape(const SimEnvConfig *config, const SimReplayStore *store, SimTapeMaps *maps,
                                   const SimTapeOptions *options, int env_count, const uint64_t *env_seeds,
                                   SimAgentBuffers buffers, char *error, size_t error_capacity);
/* The next reset of sub-environment env_idx takes this scenario with this seed (below 2^63) instead of drawing
 * them: for tests and for checking a store against the reference. Returns 0, or -1 with a message. */
int sim_vec_env_tape_next(SimVecEnv *vec, int env_idx, int scenario, uint64_t seed, char *error,
                          size_t error_capacity);
/* The episode sub-environment env_idx is in. */
typedef struct SimTapeEpisode {
    int scenario;             /* its index in the store */
    uint64_t seed;            /* the seed a sub-environment of sim_vec_env_create gives the same episode with */
    int timestep;             /* the frame of the tape the sub-environment is at */
    int episode_end_timestep; /* the step that ends the episode by time */
} SimTapeEpisode;
/* Returns 0, or -1 for a SimVecEnv without tapes, an index out of range or a sub-environment before its first reset. */
int sim_vec_env_tape_episode(const SimVecEnv *vec, int env_idx, SimTapeEpisode *episode);
/* Counts since the SimVecEnv was created (zeros for one without tapes). */
typedef struct SimTapeStats {
    uint64_t episodes;             /* scenarios switched in */
    uint64_t steps;                /* steps simulated; the resets are not among them */
    uint64_t partner_steps;        /* replayed agents in the frames of those steps */
    uint64_t lean_steps;           /* those steps that read the replayed agents from the tape and made no Agent
                                      structs of them (sim/replay_tape.h, "The lean step") */
    uint64_t route_ends;           /* episodes a step ended at the route's end: the ego removed there (the reference,
                                      retire_at_route_end) or the episode truncated (truncate_at_route_end) */
    uint64_t rejected_starts;      /* scenarios drawn and not played, for valid_starts_only; not among the episodes */
} SimTapeStats;
void sim_vec_env_tape_stats(const SimVecEnv *vec, SimTapeStats *stats);

/* vec_close: c_close and free every sub-env. NULL is ignored. */
void sim_vec_env_destroy(SimVecEnv *vec);

/* ---- Co-simulation (env_binding.h's co-sim functions and drive.py's co-sim methods; src/cosim uses them) ---- */

/* The co-simulation keys of drive.py's constructor. They are not YAML keys (SimEnvConfig holds only those): every
 * other caller creates environments with drive.py's defaults, 0, 0 and 1.0. */
typedef struct SimCosimSettings {
    int partner_slots;  /* cosim_partner_slots: static agent slots another simulator moves (gigaflow only, >= 0) */
    int eval_semantics; /* cosim_eval_semantics: the eval-only obs/action tweaks without eval batching (0 or 1) */
    /* conditioning_accel_scale: the eval C_acc, every agent's C_acc coefficient when reward_randomization is off
     * (it scales the positive acceleration cap ACCEL_LONG_LIMIT[1] and is observed); 1.0 = training and the CARLA
     * co-sim, 0.9216 = nuPlan's planner; within the trained C_acc range (REWARD_BOUNDS) */
    double conditioning_accel_scale;
    /* brake_limit_mps2 (ours): every agent's strongest braking when reward_randomization is off, m/s^2, and what
     * the policy is told. 0: the reference's 5 (ACCEL_LONG_LIMIT), the only value without
     * env.brake_limit_random_max_mps2; with that key a value from 5 up to the key's (the trained range) */
    double brake_limit_mps2;
    /* steer_limit_rad and lateral_limit_mps2 (ours): the same for the largest steering angle (of the jerk model's car,
     * whose wheelbase is 0.6 of its length) and the largest lateral acceleration. 0: the reference's 0.55 rad and 4
     * m/s^2; with env.steer_limit_random_max_rad a value from 0.5 up to the key's, with
     * env.lateral_limit_random_max_mps2 one from 4 up to the key's */
    double steer_limit_rad;
    double lateral_limit_mps2;
    /* understeer_s2pm2 (ours): how the other simulator's car understeers behind the commands it gets, k in s^2/m^2: it
     * turns 1 / (1 + k v^2) as tightly as commanded. The policy is not told; the lateral limit, the grip circle and the
     * comfort thresholds count what the car has on the road, so a command may be 1 + k v^2 times as large. 0: the car
     * drives what is commanded, the only value without env.understeer_random_max_s2pm2; with that key a value up to the
     * key's */
    double understeer_s2pm2;
} SimCosimSettings;
/* sim_vec_env_create with co-sim settings (checked like drive.py:189-194 and 282-294). The simulator allocates the
 * partner slots when it creates a sub-environment (init -> set_active_agents), so they cannot be set afterwards. */
SimVecEnv *sim_vec_env_create_cosim(const SimEnvConfig *config, const SimCosimSettings *cosim,
                                    const char *const *map_paths, int env_count, const int *agent_offsets,
                                    const int *map_ids, const uint64_t *env_seeds, SimAgentBuffers buffers, char *error,
                                    size_t error_capacity);

/* ---- Co-simulation: the functions
 *
 * A co-sim shadow env is one sub-environment in gigaflow mode with SimEnvConfig.cosim_partner_slots > 0, one policy
 * agent (row 0) and goal_source external. Another simulator owns the world: before every step the co-sim writes
 * the states of the policy agent and of the partner slots, the light states and the goals, recomputes the
 * observations, runs the policy and steps once, which integrates the policy agent's action (the partner slots are
 * static and never move by themselves). Every function acts on sub-environment 0, like the binding's ("Co-sim runs a
 * single env"). Agent indices are the sub-environment's agent array (0 = the policy agent, 1.. = the partner slots).
 * Functions that can refuse their input return 0, or -1 with a message: where the binding raises ValueError. */

/* vec_set_agent_states (c_set_agent_states): world-frame states of agents idx[0, count); yaw_rate (rad/s) and
 * accel_long (m/s^2) come from the other simulator's physics. seconds_stopped / steering may be NULL: the agent
 * keeps its own value. */
int sim_cosim_set_agent_states(SimVecEnv *vec, int count, const int *idx, const float *x, const float *y,
                               const float *z, const float *heading, const float *vx, const float *vy,
                               const float *yaw_rate, const float *accel_long, const float *seconds_stopped,
                               const float *steering, char *error, size_t error_capacity);
/* Ours, for env.obs_measured_motion: what the cars of the other simulator really do, yaw rate (rad/s, positive to the
 * left) and longitudinal acceleration (m/s^2), where sim_cosim_set_agent_states got the commands. Called after it, which
 * sets both to what it was passed. */
int sim_cosim_set_agent_measured_motion(SimVecEnv *vec, int count, const int *idx, const float *yaw_rate,
                                        const float *accel_long, char *error, size_t error_capacity);
/* vec_set_agent_sizes (c_set_agent_sizes): bounding-box length and width (m), both > 0. */
int sim_cosim_set_agent_sizes(SimVecEnv *vec, int count, const int *idx, const float *length, const float *width,
                              char *error, size_t error_capacity);
/* vec_recompute_observations: compute_observations of the current state, without stepping (after the setters). */
void sim_cosim_recompute_observations(SimVecEnv *vec);
/* The sub-environment's traffic control elements (lights, stop signs, ...): the length of the state arrays. */
int sim_cosim_traffic_element_count(const SimVecEnv *vec);
/* vec_set_traffic_light_states (c_set_traffic_light_states): one state per traffic element (only the lights take
 * it); yellow_remaining_s (s, each in [0, traffic_light_yellow_max_s]) is required when the config has
 * obs_traffic_light_yellow_remaining, else it may be NULL. drive.py clips and checks it before (src/cosim). */
int sim_cosim_set_traffic_light_states(SimVecEnv *vec, const int *states, const float *yellow_remaining_s,
                                       char *error, size_t error_capacity);
/* vec_set_stop_signs (c_set_stop_signs): the map's stop signs are retired and these count world-frame stop lines
 * (lines [count][6]: x1, y1, z1, x2, y2, z2) crossed along headings [count] take their place. *element_count is the
 * new number of traffic elements. */
int sim_cosim_set_stop_signs(SimVecEnv *vec, int count, const float *lines, const float *headings,
                             int *element_count, char *error, size_t error_capacity);
/* vec_set_traffic_light_lines (c_set_traffic_light_lines): moves the stop lines of the traffic lights indices[0,
 * count) to world-frame lines [count][6]. */
int sim_cosim_set_traffic_light_lines(SimVecEnv *vec, int count, const int *indices, const float *lines,
                                      char *error, size_t error_capacity);
/* vec_set_agent_goals (c_set_agent_goals): count (1..MAX_GOALS) world-frame goals of one agent, each snapped to the
 * nearest lane along its direction (gdir_x, gdir_y; zero: by distance only); the agent heads for the first. */
int sim_cosim_set_agent_goals(SimVecEnv *vec, int agent_idx, int count, const float *gx, const float *gy,
                              const float *gz, const float *gdir_x, const float *gdir_y, char *error,
                              size_t error_capacity);
/* Ours: the lane that sim_cosim_set_agent_goals gives a goal at this place with this route direction, as a road element's
 * index; -1 when it finds none. Changes nothing. */
int sim_cosim_find_goal_lane(SimVecEnv *vec, float gx, float gy, float gdir_x, float gdir_y);
/* Ours: the lanes of the goals that sim_cosim_set_agent_goals gave the agent last, in place of the ones it found by
 * position (count: all of them; a road element's index, -1 keeps the goal's lane). The lane-distance columns of the
 * observation lead to the current goal's lane. Refuses an index that is no drivable lane. */
int sim_cosim_set_agent_goal_lanes(SimVecEnv *vec, int agent_idx, int count, const int *lanes, char *error,
                                   size_t error_capacity);
/* Ours: the distance at which the agent's goals count as reached from now on, m, which its observation shows as the
 * goal-radius coefficient; within [goal_radius_min, goal_radius_max] of SimCosimConstants. A reset draws it anew. */
int sim_cosim_set_agent_goal_radius(SimVecEnv *vec, int agent_idx, float radius_m, char *error, size_t error_capacity);
/* vec_get_agent_goal_progress: the goal an agent heads for and its goal count (equal: the window is consumed). */
int sim_cosim_agent_goal_progress(const SimVecEnv *vec, int agent_idx, int *current_goal_idx, int *goal_count,
                                  char *error, size_t error_capacity);
/* vec_get_global_agent_state without static agents: world-frame pose and size of the active agents ([active]:
 * here the policy agent only). */
int sim_cosim_active_agent_count(const SimVecEnv *vec);
void sim_cosim_active_agent_states(const SimVecEnv *vec, float *x, float *y, float *z, float *heading, int *id,
                                   float *length, float *width);
/* The metrics_array of one agent (vec_get's "metrics_array"): SIM_COSIM_METRIC_COUNT values, indices as in
 * constants.h (0 collision, 1 offroad, 2 red light, 3 stop sign, ...). */
#define SIM_COSIM_METRIC_COUNT 18
int sim_cosim_agent_metrics(const SimVecEnv *vec, int agent_idx, float *metrics, char *error, size_t error_capacity);
/* The sub-environment's num_total_agents: the policy agents and the partner slots. */
int sim_cosim_total_agent_count(const SimVecEnv *vec);
/* Constants of the simulator the co-sims read through the binding (env_binding.h, module constants), as the
 * binding exports them: the float constants of constants.h converted to double. */
typedef struct SimCosimConstants {
    double accel_long_norm;               /* ACCEL_LONG_NORM = fabsf(ACCEL_LONG_LIMIT[0]): obs[4] * it = m/s^2 */
    double steering_limit;                /* STEERING_LIMIT: obs[3] * it = the steering angle (rad) */
    double agent_stopped_speed_threshold; /* AGENT_STOPPED_SPEED_THRESHOLD (m/s) */
    double accel_long_max;                /* ACCEL_LONG_MAX = ACCEL_LONG_LIMIT[1]: the positive acceleration cap at C_acc 1 */
    double max_backward_speed;            /* MAX_BACKWARD_SPEED (m/s, negative): the reversing speed floor */
    double accel_lat_norm;                /* ACCEL_LAT_LIMIT[1]: obs[5] * it = the lateral acceleration (m/s^2); the
                                           * binding does not export it (alpasim-training's ACCEL_LAT_NORM = 4.0) */
    /* REWARD_BOUNDS[REWARD_COEF_GOAL_RADIUS]: the range training draws an agent's goal radius from, m (ours; the
     * binding does not export it) */
    double goal_radius_min;
    double goal_radius_max;
    /* REWARD_BOUNDS[REWARD_COEF_ACC]: the trained C_acc range, in which conditioning_accel_scale must lie (ours; the
     * binding does not export it) */
    double accel_scale_min;
    double accel_scale_max;
    /* STOP_SIGN_TRIGGER_HALF_DEPTH_M: a stop sign's zone reaches this far before and past its stop line along the
     * lane, and a standstill counts while the agent's box overlaps it (drive.h check_agent_in_stop_sign_box; ours,
     * the binding does not export it). The CARLA policy server places its stop lines by it (cosim_bridge.hpp
     * carla_stop_sign_lane_lines). */
    double stop_sign_trigger_half_depth_m;
    double steer_limit_random_min_rad; /* STEER_LIMIT_RANDOM_MIN_RAD: the low end of the drawn steering limits (ours) */
} SimCosimConstants;
void sim_cosim_constants(SimCosimConstants *constants);

#ifdef __cplusplus
}
#endif

#endif
