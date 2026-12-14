/* The `env:` section of the reference config (PufferDrive opengigaflow/config/opengigaflow.yaml at commit
 * c36636c5) as one plain struct, shared by the simulator translation unit (C) and the host code (C++).
 *
 * Rules (the C++ config system reflects over this struct, so keep them exact):
 *   - one field per YAML key, same name, same order as the YAML, YAML default in SIM_DEFAULT(...);
 *   - field types: bool, int, double (every YAML float), C enums below, char[SIM_PATH_CAPACITY] for free-text
 *     strings, SimOptionalDouble for keys whose YAML value may be null;
 *   - a string option is a C enum. Its enumerators are named SIM_<TYPE>_<OPTION>, where <TYPE> is the enum type
 *     name without the leading "Sim" in upper snake case (SimGoalRegenMode -> GOAL_REGEN_MODE) and <OPTION> is the
 *     YAML option text in upper case: SIM_CONTROL_MODE_CONTROL_SDC_ONLY <-> "control_sdc_only". Derive the prefix
 *     from the type name, not from the longest common prefix of the enumerators (control_mode and init_mode options
 *     share a word). Enumerator values equal the simulator's #defines; sim.c asserts that at compile time.
 *
 * Defaults exist only in C++ (default member initialisers); C code always receives a filled struct from C++. They are
 * the simulator's: a training starts from them with twelve keys of its own (src/config/trainer_config.hpp,
 * config_default_env: brake_limit_random_max_mps2, accel_scale_random_max, wreck_clear_share and nine of the car's options).
 * Floats are doubles so that values derived in Python (drive.py) can be derived bit-identically; the simulator
 * converts to float exactly where the reference binding does.
 * Keys of the reference Drive constructor that the YAML does not set (eval_mode, cosim_partner_slots, starting_map,
 * conditioning_accel_scale, ...) keep the training values of drive.py and are not configurable here (sim.c); the
 * co-simulation's two keys come with sim_vec_env_create_cosim (sim_api.h). Every field here is a YAML key (the config
 * module reflects over this struct).
 */
#ifndef SPC_SIM_SIM_ENV_CONFIG_H
#define SPC_SIM_SIM_ENV_CONFIG_H

#include <stdbool.h>

#ifdef __cplusplus
#define SIM_DEFAULT(...) = __VA_ARGS__
extern "C" {
#else
#define SIM_DEFAULT(...)
#endif

/* Capacity of string fields in bytes, including the terminating NUL. */
#define SIM_PATH_CAPACITY 4096

/* A YAML float that may be null: has_value false means null. */
typedef struct SimOptionalDouble {
    bool has_value;
    double value;
} SimOptionalDouble;

typedef enum SimSimulationMode {
    SIM_SIMULATION_MODE_GIGAFLOW = 0, /* self-play on map geometry; agents spawned by the simulator */
    SIM_SIMULATION_MODE_REPLAY = 1,   /* scenes and agents from the logged map data */
} SimSimulationMode;

typedef enum SimInfractionBehavior {
    SIM_INFRACTION_BEHAVIOR_IGNORE = 0,
    SIM_INFRACTION_BEHAVIOR_STOP = 1,
} SimInfractionBehavior;

typedef enum SimControlMode {
    SIM_CONTROL_MODE_CONTROL_VEHICLES = 0,
    SIM_CONTROL_MODE_CONTROL_SDC_ONLY = 1,
} SimControlMode;

typedef enum SimController {
    SIM_CONTROLLER_STATIC = 0,
    SIM_CONTROLLER_POLICY = 1,
    SIM_CONTROLLER_REPLAY = 2,
    SIM_CONTROLLER_IDM = 3,
    SIM_CONTROLLER_PDM = 4,
} SimController;

typedef enum SimNonVehicleController {
    SIM_NON_VEHICLE_CONTROLLER_AUTO = -1, /* resolved like drive.py: replay if non_sdc_controller is idm/pdm, else it */
    SIM_NON_VEHICLE_CONTROLLER_STATIC = 0,
    SIM_NON_VEHICLE_CONTROLLER_POLICY = 1,
    SIM_NON_VEHICLE_CONTROLLER_REPLAY = 2,
    SIM_NON_VEHICLE_CONTROLLER_IDM = 3,
    SIM_NON_VEHICLE_CONTROLLER_PDM = 4,
} SimNonVehicleController;

typedef enum SimInitMode {
    SIM_INIT_MODE_CREATE_ALL_VALID = 0,
    SIM_INIT_MODE_CREATE_CONTROLLABLE_TYPES = 1,
} SimInitMode;

typedef enum SimGoalRegenMode {
    SIM_GOAL_REGEN_MODE_FINITE = 0,
    SIM_GOAL_REGEN_MODE_ROLLING = 1,
} SimGoalRegenMode;

typedef enum SimGoalSource {
    SIM_GOAL_SOURCE_ROUTE = 0,
    SIM_GOAL_SOURCE_MAP = 1,
    SIM_GOAL_SOURCE_GT = 2,
    SIM_GOAL_SOURCE_EXTERNAL = 3,
    SIM_GOAL_SOURCE_GT_MAP = 4,
} SimGoalSource;

typedef enum SimRewardMode {
    SIM_REWARD_MODE_GIGAFLOW = 0, /* the reference's reward: the reward_* terms summed every step */
    SIM_REWARD_MODE_CARL = 1,     /* CaRL-style (sim/README.md "CaRL reward mode"): only goals pay, times the
                                     factors of the soft penalties of the ride to the goal */
} SimRewardMode;

/* Which of the value head's own columns go with human_pose_reward (sim/README.md "The human's pose in log replay") */
typedef enum SimHumanPoseCriticInputs {
    SIM_HUMAN_POSE_CRITIC_INPUTS_NONE = 0, /* none: the value head sees what the actor sees */
    SIM_HUMAN_POSE_CRITIC_INPUTS_FLAG = 1, /* one column: 1 in a log-replay row, 0 in a self-play row */
    SIM_HUMAN_POSE_CRITIC_INPUTS_POSE = 2, /* seven: the flag, the reward's share, the human's pose and speed
                                              relative to the ego */
} SimHumanPoseCriticInputs;

typedef struct SimEnvConfig {
    /* --- Simulation --- */
    SimSimulationMode simulation_mode SIM_DEFAULT(SIM_SIMULATION_MODE_GIGAFLOW); /* gigaflow or replay */
    int num_agents SIM_DEFAULT(1024);         /* agents per worker, split into sub-environments */
    int min_agents_per_env SIM_DEFAULT(1);    /* gigaflow: fewest agents in one sub-environment */
    int max_agents_per_env SIM_DEFAULT(150);  /* gigaflow: most agents in one sub-environment */
    double dt SIM_DEFAULT(0.3);               /* time between steps, s */
    double base_max_speed_mps SIM_DEFAULT(20.0); /* base forward speed cap, m/s */
    /* speed cap when reward_randomization is off (eval), m/s; null = base_max_speed_mps */
    SimOptionalDouble max_speed_mps SIM_DEFAULT({false, 0.0});
    /* training C_vel ~ 0.5 U(1/a, 1) + 0.5 U(1, a): speed cap = base_max_speed_mps * [1/a, a] */
    double conditioning_speed_scale SIM_DEFAULT(2.0);
    /* Ours, not the reference's (user, 2026-12-11; sim/README.md "The braking limit per agent"). null: the reference,
       every agent's strongest braking is 5 m/s^2 (ACCEL_LONG_LIMIT) and the policy is not told. A value above 5,
       at most 20, m/s^2: with reward_randomization an agent's strongest braking is drawn per episode from U(5, value)
       and the policy sees its own in one more column after the reward coefficients (-1 at 5, 1 at the value), so
       the network has one more input; without reward_randomization (evaluation) every agent's is 5, a co-simulation's
       what SimCosimSettings.brake_limit_mps2 says. The braking jerk stays the reference's. */
    SimOptionalDouble brake_limit_random_max_mps2 SIM_DEFAULT({false, 0.0});
    /* Ours, not the reference's (user, 2026-12-11; sim/README.md "The range of the acceleration limit"). null: the
       reference, C_acc (the factor on the positive acceleration cap ACCEL_LONG_LIMIT[1], 2.5 m/s^2) is drawn with
       reward_randomization from 0.5 U(1/1.5, 1) + 0.5 U(1, 1.5) and observed scaled over [0.666, 1.5]. A value above
       1.5, at most 4: the upper half of the draw is U(1, value), with the same draws from the generator, and the
       observation scales C_acc over [0.666, value] (the same columns, another model); a co-simulation may then name a
       C_acc up to the value (SimCosimSettings.conditioning_accel_scale). The jerk stays the reference's. */
    SimOptionalDouble accel_scale_random_max SIM_DEFAULT({false, 0.0});
    /* Ours, not the reference's (user, 2026-12-13; sim/README.md "The car's options"): what a car can do and how it
       answers, each off by default. Drawn per agent and episode with reward_randomization; the value without it (the
       evaluations) stands behind each, and a co-simulation can name its car's limits (SimCosimSettings).
       steer_limit_random_max_rad: the largest steering angle ~ U(0.5, value) in place of 0.55 rad, told in one column
       after the braking limit's (evaluation 0.55); above 0.55, at most 1.2 */
    SimOptionalDouble steer_limit_random_max_rad SIM_DEFAULT({false, 0.0});
    /* the largest lateral acceleration ~ U(4, value) m/s^2 in place of 4, told in one column behind that (evaluation
       4); above 4, at most 12 */
    SimOptionalDouble lateral_limit_random_max_mps2 SIM_DEFAULT({false, 0.0});
    /* four discrete actions more, a lateral jerk of this many m/s^3 to either side while the acceleration is held or
       falls by 15 m/s^3: the policy has 16 logits; above 4, at most 40. Off (null) by default in training too; kept only
       so existing 16-action checkpoints (k_0167_1000 to k_0169_2000) load, to be removed in the future */
    SimOptionalDouble swerve_jerk_mps3 SIM_DEFAULT({false, 0.0});
    /* true: braking, driving and cornering share the tyres' grip, a circle whose radius is the car's strongest braking
       (needs brake_limit_random_max_mps2; evaluation 8 m/s^2 at least); a demand beyond it is cut back along its own
       direction */
    bool grip_circle SIM_DEFAULT(false);
    /* the car turns about its rear axle, ~ U(0.25, value) of its length behind the box centre, in place of the centre;
       hidden (evaluation 0.28); above 0.28, at most 0.5 */
    SimOptionalDouble rear_axle_random_max_ratio SIM_DEFAULT({false, 0.0});
    /* understeer k ~ U(0, value) s^2/m^2: the car turns 1 / (1 + k v^2) as tightly as it steers; hidden (evaluation 0, or
       what a co-simulation's car does behind its commands, SimCosimSettings); above 0, at most 0.01 */
    SimOptionalDouble understeer_random_max_s2pm2 SIM_DEFAULT({false, 0.0});
    /* first-order lags of the steering and of the longitudinal acceleration, time constants ~ U(0, value) s; hidden
       (evaluation 0); above 0, at most 1 */
    SimOptionalDouble steer_lag_random_max_s SIM_DEFAULT({false, 0.0});
    SimOptionalDouble accel_lag_random_max_s SIM_DEFAULT({false, 0.0});
    /* once a minute on average the wheels stand off the commanded angle by U(-value, value) rad for 0.3 to 0.6 s, worth
       at most 3 m/s^2; hidden (evaluation never); above 0, at most 0.3 */
    SimOptionalDouble steer_offset_random_max_rad SIM_DEFAULT({false, 0.0});
    /* true: three columns behind the ego's for what the car really does beside what it commands: yaw rate,
       longitudinal and lateral acceleration. A co-simulation writes them (sim_cosim_set_agent_measured_motion) */
    bool obs_measured_motion SIM_DEFAULT(false);
    double spawn_lateral_offset_max_frac SIM_DEFAULT(1.0); /* spawn lateral offset, fraction of half the lane width */
    double spawn_heading_max_deg SIM_DEFAULT(30.0);        /* spawn heading offset, deg */
    double pose_noise_xy_m SIM_DEFAULT(0.025);             /* per-step position noise std, m; 0 disables */
    double pose_noise_yaw_deg SIM_DEFAULT(0.25);           /* per-step heading noise std, deg; 0 disables */
    double speed_limit_random_prob SIM_DEFAULT(1.0);       /* per-episode probability of shifting all zone limits */
    double speed_limit_random_delta_mps SIM_DEFAULT(9.72); /* zone limit shift range +-delta, m/s */
    double speed_limit_random_min_mps SIM_DEFAULT(1.39);   /* shifted limits are clipped to [min, max], m/s */
    double speed_limit_random_max_mps SIM_DEFAULT(36.11);
    SimInfractionBehavior collision_behavior SIM_DEFAULT(SIM_INFRACTION_BEHAVIOR_STOP);     /* ignore or stop */
    SimInfractionBehavior offroad_behavior SIM_DEFAULT(SIM_INFRACTION_BEHAVIOR_STOP);       /* ignore or stop */
    SimInfractionBehavior traffic_light_behavior SIM_DEFAULT(SIM_INFRACTION_BEHAVIOR_STOP); /* ignore or stop */
    SimInfractionBehavior stop_sign_behavior SIM_DEFAULT(SIM_INFRACTION_BEHAVIOR_STOP);     /* ignore or stop */
    /* Ours, not the reference's (user, 2026-12-13; sim/README.md "Wrecks that are cleared"). 0: the reference, an agent
       that one of the four behaviours above stopped stands where it is to the episode's end. Above 0, at most 1: this
       share of these wrecks is taken off the road once another agent has waited U(3, 20) s for it, within 10 m. In
       training's self-play alone: the evaluations, the co-simulations and log replay are unchanged. */
    double wreck_clear_share SIM_DEFAULT(0.0);
    bool traffic_lights_enabled SIM_DEFAULT(true); /* traffic lights observed and enforced */
    bool stop_signs_enabled SIM_DEFAULT(true);     /* stop signs observed and enforced */
    bool disable_red_light_infractions SIM_DEFAULT(false); /* skip red light violation detection */
    double red_light_train_front_margin_m SIM_DEFAULT(0.3); /* training-only red-light front-edge margin, m */
    bool disable_stop_sign_infractions SIM_DEFAULT(false); /* skip stop sign violation detection */
    double traffic_light_green_min_s SIM_DEFAULT(3.0);  /* training green ~ U(green_min, 10), s */
    double traffic_light_yellow_min_s SIM_DEFAULT(2.0); /* training yellow ~ U(yellow_min, yellow_max), s */
    double traffic_light_yellow_max_s SIM_DEFAULT(3.0);
    bool use_map_cache SIM_DEFAULT(true);      /* share static map geometry across sub-environments */
    bool preload_map_cache SIM_DEFAULT(true);  /* load all configured maps before the workers start */
    bool use_neighbor_cache SIM_DEFAULT(true); /* precompute neighbouring road entities for observations */
    int scenario_length SIM_DEFAULT(1200);     /* steps per episode */
    int resample_frequency SIM_DEFAULT(0);     /* steps between scenario resamples; 0 disables */
    bool termination_mode SIM_DEFAULT(true);   /* end the episode early when too many agents are inactive */
    double inactive_agent_threshold SIM_DEFAULT(0.4); /* inactive (stopped/removed) fraction that ends it */
    int init_step SIM_DEFAULT(0);              /* trajectory step agents start at on reset */
    int init_step_min_horizon SIM_DEFAULT(20); /* shortest first episode when stagger_first_episode is on, steps */
    bool stagger_first_episode SIM_DEFAULT(true); /* first episode after (re)creation ends at a random step */
    SimControlMode control_mode SIM_DEFAULT(SIM_CONTROL_MODE_CONTROL_VEHICLES);
    SimController sdc_controller SIM_DEFAULT(SIM_CONTROLLER_POLICY);     /* controller of agent 0 */
    SimController non_sdc_controller SIM_DEFAULT(SIM_CONTROLLER_POLICY); /* controller of the other vehicles */
    SimNonVehicleController non_vehicle_controller SIM_DEFAULT(SIM_NON_VEHICLE_CONTROLLER_AUTO);
    double pdm_horizon_s SIM_DEFAULT(4.0);      /* PDM rollout horizon, s */
    int replay_expert_agents SIM_DEFAULT(1);    /* 1: agents flagged mark_as_expert are log-replayed */
    SimInitMode init_mode SIM_DEFAULT(SIM_INIT_MODE_CREATE_ALL_VALID);
    bool compute_eval_metrics SIM_DEFAULT(false); /* compute evaluation-only metrics */
    bool eval_training_render SIM_DEFAULT(false); /* evaluate and render with the training distribution */
    /* --- Goal / Target --- */
    SimGoalRegenMode goal_regen_mode SIM_DEFAULT(SIM_GOAL_REGEN_MODE_FINITE); /* finite or rolling */
    SimGoalSource goal_source SIM_DEFAULT(SIM_GOAL_SOURCE_MAP);               /* route, map, gt, external, gt_map */
    double goal_radius SIM_DEFAULT(2.0);           /* distance at which a goal counts as reached, m */
    double goal_speed SIM_DEFAULT(3.0);            /* maximum speed at the final waypoint for the goal reward, m/s */
    bool goal_reach_requires_speed SIM_DEFAULT(true); /* final goal is consumed only below goal_speed */
    /* Ours, not the reference's (user, 2026-12-08; sim/README.md "Parking goals"). null: the reference's rule, the last goal of
       every set counts only at goal_speed or less. A share from 0 to 1: that share of the sets ends with a parking goal, which
       counts only for a car that stands; every other last goal counts at any speed. The policy sees which one it is in the
       goal-speed column, and the two keys above are not read. Log replay: extensions.log_replay_parking_goal_share. */
    SimOptionalDouble parking_goal_share SIM_DEFAULT({false, 0.0});
    int num_goals SIM_DEFAULT(3);                  /* target waypoints in the observation, including the goal */
    double min_goal_spacing SIM_DEFAULT(20.0);     /* waypoint spacing range, m */
    double max_goal_spacing SIM_DEFAULT(200.0);
    double goal_heading_max_deg SIM_DEFAULT(60.0); /* map goals: max lane heading change between waypoints, deg */
    /* Ours, not the reference's (sim/README.md "Turn gates"). 0: the reference's map goals. Above 0, at most 1: this share
       of the turns on the way to a map goal that one lane alone takes, while a lane beside it leads elsewhere, get a goal
       of their own at the end of that lane, the gate, which counts only within U(2, turn_gate_radius_max) m, so from no
       other lane. The policy sees the radius of its current goal, as ever. In training's self-play alone: the evaluations,
       the co-simulations (COSIM_GATE_GOAL_RADIUS_M is CARLA's) and log replay are unchanged. */
    double turn_gate_share SIM_DEFAULT(0.0);
    double turn_gate_radius_max SIM_DEFAULT(2.5); /* the widest gate, m; narrower than the lanes are apart (3.1 to 3.5) */
    /* --- Rewards --- */
    /* The trainer's extensions.truncation_value_max (src/config/trainer_config.hpp) is a number in units of these
       rewards, chosen for the defaults below: after a change to their size, to reward_mode or to how often a goal
       comes, choose it anew. */
    bool reward_conditioning SIM_DEFAULT(true);  /* reward coefficients are part of the observation */
    bool reward_randomization SIM_DEFAULT(true); /* reward coefficients are sampled per agent and episode */
    double reward_goal SIM_DEFAULT(1.0);
    double reward_collision SIM_DEFAULT(1.5);
    double reward_offroad SIM_DEFAULT(1.5);
    double reward_stop_line SIM_DEFAULT(1.0);
    double reward_comfort SIM_DEFAULT(0.05);
    double reward_lane_align SIM_DEFAULT(0.025);
    double reward_vel_align SIM_DEFAULT(1.0);
    double reward_lane_center SIM_DEFAULT(0.001);
    double reward_center_bias SIM_DEFAULT(0.0);
    double reward_velocity SIM_DEFAULT(0.0025);
    double reward_reverse SIM_DEFAULT(0.005);
    double reward_timestep SIM_DEFAULT(2.5e-05);
    double reward_overspeed SIM_DEFAULT(0.005);
    /* Ours, not the reference's (sim/README.md "CaRL reward mode"). carl: the reward_* keys above except reward_goal
       are not used (with carl_gigaflow_penalties and without reward_randomization reward_collision, reward_offroad
       and reward_stop_line are); the observation's reward coefficients are the carl_* strengths. */
    SimRewardMode reward_mode SIM_DEFAULT(SIM_REWARD_MODE_GIGAFLOW); /* gigaflow or carl */
    /* carl: each soft penalty's strength s, the goal reward's factor 1 - s * (share of the ride in violation); the
       maximum of the per-agent draw U(0, s) with reward_randomization, the strength itself without it (evaluation) */
    double carl_lane_center_strength SIM_DEFAULT(0.5);
    double carl_wrong_way_strength SIM_DEFAULT(0.5);
    double carl_overspeed_strength SIM_DEFAULT(0.5);
    double carl_reverse_strength SIM_DEFAULT(0.5);
    double carl_comfort_strength SIM_DEFAULT(0.5); /* factor 1 - s * (comfort parts violated in the ride) / 3 */
    double carl_terminal_penalty SIM_DEFAULT(0.0); /* carl: subtracted at a collision or a red-light violation */
    /* carl: GigaFlow's infraction penalties too, as compute_rewards_gigaflow charges them: collision (+ 0.1 per m/s),
       off-road, and red light and stop sign (stop line), drawn per agent from GigaFlow's ranges and observed */
    bool carl_gigaflow_penalties SIM_DEFAULT(false);
    double carl_velocity_reward SIM_DEFAULT(0.0);  /* carl: GigaFlow's velocity term times the ride's factor; 0 off */
    /* carl: wrong way and overspeed count their severity-weighted metres against this fixed length instead of the
       ride's distance (their share at most 1), so a metre costs the same on any ride: at 30 m and strength 0.9 a
       metre of full wrong-way driving costs 3 % of the goal (user, 2026-11-30); 0: the ride's distance */
    double carl_share_length_m SIM_DEFAULT(0.0);
    /* Ours, not the reference's (user, 2026-12-09; sim/README.md "The human's pose in log replay"). The reward per
       second of a log-replay ego at the pose its log has at the same step, 0: off. It falls linearly to 0 at
       human_pose_reward_radius_m across the human's heading and at human_pose_reward_along_radius_m along it, the
       distance being the mean over the four corners of the ego's box. Self-play has no such reward. The policy never
       sees the logged pose; with the reward on, the value head alone gets the columns human_pose_critic_inputs
       names, in self-play rows as zeros. A higher rate is no reason to raise extensions.truncation_value_max, unlike
       the rewards above: docs/training.md section 4.2 has what a probe measured at 10 to 1000 times 0.01. */
    double human_pose_reward SIM_DEFAULT(0.0);
    double human_pose_reward_radius_m SIM_DEFAULT(2.0);
    double human_pose_reward_along_radius_m SIM_DEFAULT(2.0);
    /* none, flag or pose */
    SimHumanPoseCriticInputs human_pose_critic_inputs SIM_DEFAULT(SIM_HUMAN_POSE_CRITIC_INPUTS_POSE);
    /* --- Map --- */
    /* directory of .bin maps (or one .bin file); relative paths resolve against $SPC_RESOURCE_ROOT, else this
       repository's root (src/env/env_config.hpp: resolve_resource_path); the default is maps/README.md's
       training set (the reference: opengigaflow/resources/carla_128_affine_aug, the same files) */
    char map_dir[SIM_PATH_CAPACITY] SIM_DEFAULT("maps/carla_128_affine_aug");
    int num_maps SIM_DEFAULT(128);           /* maps used from map_dir, in sorted file order */
    bool allow_map_subset SIM_DEFAULT(false); /* allow num_maps below the number of maps in map_dir */
    /* --- Observation slot counts --- */
    int obs_slots_lane_n SIM_DEFAULT(70);
    int obs_slots_boundary_n SIM_DEFAULT(50);
    int obs_slots_partners_n SIM_DEFAULT(20);
    int obs_slots_traffic_controls_n SIM_DEFAULT(4);
    /* traffic-control rows gain the remaining yellow time / traffic_light_yellow_max_s (clipped at 1) */
    bool obs_traffic_light_yellow_remaining SIM_DEFAULT(true);
    double obs_dropout_lane SIM_DEFAULT(0.5);     /* fraction of lane slots dropped from the observation */
    double obs_dropout_boundary SIM_DEFAULT(0.4); /* fraction of boundary slots dropped from the observation */
    int obs_lane_stride SIM_DEFAULT(2);           /* use every n-th lane segment */
    int obs_boundary_stride SIM_DEFAULT(1);       /* use every n-th boundary segment */
    bool obs_stride_merge_segments SIM_DEFAULT(true); /* strided-out segments merge into one chord */
    /* --- Observation normalization --- */
    double obs_norm_speed_mps SIM_DEFAULT(60.0);
    double obs_norm_goal_offset_m SIM_DEFAULT(600.0); /* num_goals * max_goal_spacing */
    double obs_norm_xy_offset_m SIM_DEFAULT(200.0);
    double obs_norm_veh_length_m SIM_DEFAULT(10.0);
    double obs_norm_veh_width_m SIM_DEFAULT(5.0);
    double obs_norm_road_seg_length_m SIM_DEFAULT(10.0);
    double obs_norm_road_seg_width_m SIM_DEFAULT(5.0);
    double obs_norm_z_m SIM_DEFAULT(10.0);
    /* --- Eval-only --- */
    double eval_perceived_size_margin_m SIM_DEFAULT(0.1);
    double obs_partner_split_length_m SIM_DEFAULT(0.0); /* partners longer than this are observed in pieces, m */
    double obs_lane_width_clip_min_m SIM_DEFAULT(0.0);  /* observed lane width clip, m; max 0 disables */
    double obs_lane_width_clip_max_m SIM_DEFAULT(0.0);
    double eval_standstill_jerk_deadband_mps3 SIM_DEFAULT(0.0); /* standstill |jerk| below this is zeroed, m/s^3 */
    /* --- Observation ranges (ego frame) --- */
    double obs_range_road_front_m SIM_DEFAULT(200.0);
    double obs_range_road_behind_m SIM_DEFAULT(60.0);
    double obs_range_road_side_m SIM_DEFAULT(50.0);
    double obs_range_partner_m SIM_DEFAULT(200.0);
    double obs_range_traffic_control_m SIM_DEFAULT(200.0);
    /* --- Robustness features --- */
    double partner_blindness_prob SIM_DEFAULT(0.05);     /* upper bound of the per-episode blind-agent rate */
    double partner_blindness_prob_min SIM_DEFAULT(0.05); /* lower bound of the per-episode blind-agent rate */
    double partner_blindness_trigger_prob SIM_DEFAULT(1.0); /* per-step trigger probability of a blind agent */
    double partner_blindness_duration_seconds SIM_DEFAULT(3.0);
    double phantom_braking_prob SIM_DEFAULT(0.1);           /* upper bound of the per-episode phantom-braker rate */
    double phantom_braking_trigger_prob SIM_DEFAULT(0.03);  /* per-step brake trigger probability of a braker */
    double phantom_braking_duration_seconds SIM_DEFAULT(3.0);
    double scripted_pedestrian_ratio SIM_DEFAULT(0.3); /* scripted pedestrian slots per agent of a sub-env */
} SimEnvConfig;

#ifdef __cplusplus
}
#endif

#endif
