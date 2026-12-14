#include "include/drive_fixture.h"
#include "include/test.h"

static int test_jerk_action_clipping(void) {
    srand(23);
    Drive env = drive_test_make_env(drive_carla_map(), SIMULATION_MODE_GIGAFLOW, 1, 0);
    Agent *agent = &env.agents[env.active_agent_indices[0]];
    agent->sim_speed_signed = env.base_max_speed_mps * 0.9f;
    agent->steering_angle = STEERING_LIMIT * 0.9f;
    ((float (*)[2]) env.actions)[0][0] = -10.0f; // large braking
    ((float (*)[2]) env.actions)[0][1] = -10.0f; // large steering
    move_dynamics(&env, 0, env.active_agent_indices[0]);
    EXPECT_TRUE(agent->accel_long >= ACCEL_LONG_LIMIT[0]);
    EXPECT_TRUE(agent->accel_lat <= ACCEL_LAT_LIMIT[1]);
    EXPECT_TRUE(agent->steering_angle <= STEERING_LIMIT);
    free_allocated(&env);
    return 0;
}

static int test_dynamics_stopped_agent_clears_motion(void) {
    Drive env = {0};
    Agent agent = drive_test_agent(5.0f, 3.0f, 0.5f);
    env.agents = &agent;
    env.dt = 0.1f;
    agent.stopped = 1;
    agent.sim_vx = 4.0f;
    update_agent_speed(&agent);
    agent.steering_angle = 0.3f;

    move_dynamics(&env, 0, 0);

    EXPECT_NEAR(agent.sim_vx, 0.0f, 1e-6f);
    EXPECT_NEAR(agent.sim_speed, 0.0f, 1e-6f);
    EXPECT_NEAR(agent.steering_angle, 0.0f, 1e-6f);
    return 0;
}

static int test_dynamics_removed_agent_invalidated(void) {
    Drive env = {0};
    Agent agent = drive_test_agent(5.0f, 3.0f, 0.5f);
    env.agents = &agent;
    env.dt = 0.1f;
    agent.removed = 1;

    move_dynamics(&env, 0, 0);

    EXPECT_EQ_INT(agent.sim_valid, 0);
    EXPECT_NEAR(agent.sim_x, INVALID_POSITION, 1e-3f);
    return 0;
}

// Braking to a standstill zeroes the acceleration but must report the driver's jerk
static int test_jerk_stop_reset_keeps_driver_jerk(void) {
    srand(29);
    Drive env = drive_test_make_env(drive_carla_map(), SIMULATION_MODE_GIGAFLOW, 1, 0);
    env.dt = 0.3f;
    Agent *agent = &env.agents[env.active_agent_indices[0]];
    agent->reward_coefs[REWARD_COEF_THROTTLE] = 1.0f;
    agent->reward_coefs[REWARD_COEF_STEER] = 1.0f;
    agent->reward_coefs[REWARD_COEF_ACC] = 1.0f;
    agent->reward_coefs[REWARD_COEF_SPEED] = 1.0f;
    float (*actions)[2] = (float (*)[2]) env.actions;
    const float stop_speed_mps = 0.3f;
    const float stop_accel_mps2 = -3.0f;
    const float jerk_actions[2] = {0.0f, JERK_LONG[1] / -JERK_LONG[0]}; // the second decodes to -4 m/s^3
    const float expected_jerk_mps3[2] = {0.0f, JERK_LONG[1]};
    const float jerk_tolerance_mps3[2] = {1e-6f, 1e-3f};
    for (int case_idx = 0; case_idx < 2; case_idx++) {
        agent->sim_vx = stop_speed_mps * agent->cos_heading;
        agent->sim_vy = stop_speed_mps * agent->sin_heading;
        update_agent_speed(agent);
        agent->accel_long = stop_accel_mps2;
        actions[0][0] = jerk_actions[case_idx];
        actions[0][1] = 0.0f;
        move_dynamics(&env, 0, env.active_agent_indices[0]);
        EXPECT_NEAR(agent->sim_speed, 0.0f, 1e-6f);
        EXPECT_NEAR(agent->accel_long, 0.0f, 1e-6f);
        EXPECT_NEAR(agent->jerk_long, expected_jerk_mps3[case_idx], jerk_tolerance_mps3[case_idx]);
    }
    free_allocated(&env);
    return 0;
}

// Full braking from 15 m/s for `steps` steps of 0.1 s with all dynamics coefficients at 1; the acceleration after
// each step goes to `accel_after` when it is not NULL
static void brake_fully(Drive *env, Agent *agent, int steps, float *accel_after) {
    float (*actions)[2] = (float (*)[2]) env->actions;
    agent->sim_vx = 15.0f * agent->cos_heading;
    agent->sim_vy = 15.0f * agent->sin_heading;
    update_agent_speed(agent);
    agent->accel_long = 0.0f;
    for (int step = 0; step < steps; step++) {
        actions[0][0] = -1.0f;
        actions[0][1] = 0.0f;
        move_dynamics(env, 0, env->active_agent_indices[0]);
        if (accel_after != NULL) {
            accel_after[step] = agent->accel_long;
        }
    }
}

// The braking limit per agent (ours, env.brake_limit_random_max_mps2). Off: the floor is the reference's constant,
// whatever the agent's field holds. On: the floor is the agent's own limit, reached with the reference's jerk; the
// limit is drawn within [5, the key] with reward_randomization and is brake_limit_eval_mps2 without it; a draw happens
// only while the key is set (the episode's random stream is the reference's without it).
static int test_brake_limit_per_agent(void) {
    srand(31);
    Drive env = drive_test_make_env(drive_carla_map(), SIMULATION_MODE_GIGAFLOW, 1, 0);
    env.dt = 0.1f;
    Agent *agent = &env.agents[env.active_agent_indices[0]];
    agent->reward_coefs[REWARD_COEF_THROTTLE] = 1.0f;
    agent->reward_coefs[REWARD_COEF_STEER] = 1.0f;
    agent->reward_coefs[REWARD_COEF_ACC] = 1.0f;
    agent->reward_coefs[REWARD_COEF_SPEED] = 1.0f;
    agent->is_phantom_braker = 0;
    float accel[10];

    EXPECT_TRUE(env.brake_limit_random_max_mps2 == 0.0f); // the fixture's env is the reference's
    agent->brake_limit_mps2 = 9.0f;                         // not read while the key is off
    brake_fully(&env, agent, 10, accel);
    EXPECT_NEAR(accel[0], JERK_LONG[0] * env.dt, 1e-6f);
    EXPECT_TRUE(accel[9] == ACCEL_LONG_LIMIT[0]);
    EXPECT_TRUE(accel_long_floor(&env, agent) == ACCEL_LONG_LIMIT[0]);

    env.brake_limit_random_max_mps2 = 11.0f;
    agent->brake_limit_mps2 = 8.0f;
    brake_fully(&env, agent, 10, accel);
    EXPECT_NEAR(accel[0], JERK_LONG[0] * env.dt, 1e-6f); // the same jerk: -1.5 m/s^2 after the first step
    EXPECT_NEAR(accel[3], 4.0f * JERK_LONG[0] * env.dt, 1e-5f); // -6: past the reference's floor
    EXPECT_TRUE(accel[9] == -8.0f);
    EXPECT_TRUE(agent->sim_speed > 5.0f); // still driving: the floor was not a standstill's reset

    // the draw: within the range with reward_randomization, and it moves the random stream by one draw per agent
    env.reward_randomization = 1;
    float lowest = 1e9f, highest = -1e9f;
    for (int draw = 0; draw < 2000; draw++) {
        draw_brake_limit(&env, agent);
        lowest = fminf(lowest, agent->brake_limit_mps2);
        highest = fmaxf(highest, agent->brake_limit_mps2);
    }
    EXPECT_TRUE(lowest >= -ACCEL_LONG_LIMIT[0] && lowest < 5.1f);
    EXPECT_TRUE(highest <= 11.0f && highest > 10.9f);
    // without reward_randomization: the evaluation's limit, no draw
    env.reward_randomization = 0;
    env.brake_limit_eval_mps2 = 7.0f;
    Rng before = env.rng_state;
    draw_brake_limit(&env, agent);
    EXPECT_TRUE(agent->brake_limit_mps2 == 7.0f);
    EXPECT_TRUE(memcmp(&before, &env.rng_state, sizeof before) == 0);
    // off: no draw and the field untouched
    env.reward_randomization = 1;
    env.brake_limit_random_max_mps2 = 0.0f;
    agent->brake_limit_mps2 = 123.0f;
    before = env.rng_state;
    draw_brake_limit(&env, agent);
    EXPECT_TRUE(agent->brake_limit_mps2 == 123.0f);
    EXPECT_TRUE(memcmp(&before, &env.rng_state, sizeof before) == 0);

    // the observation's column: -1 at the reference's limit, 1 at the key's value, linear between
    env.brake_limit_random_max_mps2 = 11.0f;
    agent->brake_limit_mps2 = 5.0f;
    EXPECT_NEAR(brake_limit_obs(&env, agent), -1.0f, 1e-6f);
    agent->brake_limit_mps2 = 11.0f;
    EXPECT_NEAR(brake_limit_obs(&env, agent), 1.0f, 1e-6f);
    agent->brake_limit_mps2 = 8.0f;
    EXPECT_NEAR(brake_limit_obs(&env, agent), 0.0f, 1e-6f);
    free_allocated(&env);
    return 0;
}

// The range of the acceleration limit (ours, env.accel_scale_random_max). Off: C_acc is the reference's mixed draw and
// its observation range REWARD_BOUNDS'. On: the upper half of the draw reaches the key while the lower half and the
// draws from the generator stay the reference's, the observation range's top is the key, and the jerk model, with the
// reference's jerk, accelerates up to 2.5 m/s^2 times the agent's C_acc.
static int test_accel_scale_range(void) {
    srand(37);
    Drive env = drive_test_make_env(drive_carla_map(), SIMULATION_MODE_GIGAFLOW, 1, 0);
    env.dt = 0.1f;
    Agent *agent = &env.agents[env.active_agent_indices[0]];
    const float reference_top = REWARD_BOUNDS[REWARD_COEF_ACC].max_val;
    float lo = 0.0f, hi = 0.0f;

    EXPECT_TRUE(env.accel_scale_random_max == 0.0f); // the fixture's env is the reference's
    reward_coef_bounds(&env, REWARD_COEF_ACC, &lo, &hi);
    EXPECT_TRUE(lo == REWARD_BOUNDS[REWARD_COEF_ACC].min_val && hi == reference_top);
    // off: the reference's draw, value for value and state for state
    Rng reference = env.rng_state;
    for (int draw = 0; draw < 200; draw++) {
        const float expected = sample_mixed_uniform(&reference, reference_top);
        EXPECT_TRUE(sample_accel_scale(&env) == expected);
    }
    EXPECT_TRUE(memcmp(&reference, &env.rng_state, sizeof reference) == 0);

    // on: the observation's range reaches the key, the other coefficients keep theirs
    env.accel_scale_random_max = 3.0f;
    reward_coef_bounds(&env, REWARD_COEF_ACC, &lo, &hi);
    EXPECT_TRUE(lo == REWARD_BOUNDS[REWARD_COEF_ACC].min_val && hi == 3.0f);
    reward_coef_bounds(&env, REWARD_COEF_THROTTLE, &lo, &hi);
    EXPECT_TRUE(lo == REWARD_BOUNDS[REWARD_COEF_THROTTLE].min_val && hi == REWARD_BOUNDS[REWARD_COEF_THROTTLE].max_val);
    // the draw: within [1/1.5, 3], half below 1 as before and the same values there, 37.5 % above the old top
    reference = env.rng_state;
    const int draws = 4000;
    float lowest = 1e9f, highest = -1e9f;
    int below_one = 0, above_reference_top = 0;
    for (int draw = 0; draw < draws; draw++) {
        const float reference_value = sample_mixed_uniform(&reference, reference_top);
        const float value = sample_accel_scale(&env);
        if (reference_value < 1.0f) {
            EXPECT_TRUE(value == reference_value);
        }
        lowest = fminf(lowest, value);
        highest = fmaxf(highest, value);
        below_one += value < 1.0f;
        above_reference_top += value > reference_top;
    }
    EXPECT_TRUE(memcmp(&reference, &env.rng_state, sizeof reference) == 0); // the same draws from the generator
    EXPECT_TRUE(lowest >= 1.0f / reference_top && lowest < 0.68f);
    EXPECT_TRUE(highest <= 3.0f && highest > 2.99f);
    EXPECT_TRUE(below_one > draws * 45 / 100 && below_one < draws * 55 / 100);
    EXPECT_TRUE(above_reference_top > draws * 33 / 100 && above_reference_top < draws * 42 / 100);

    // the dynamics: full throttle from 5 m/s with C_acc 3 reaches 7.5 m/s^2 with the reference's 4 m/s^3
    agent->reward_coefs[REWARD_COEF_THROTTLE] = 1.0f;
    agent->reward_coefs[REWARD_COEF_STEER] = 1.0f;
    agent->reward_coefs[REWARD_COEF_ACC] = 3.0f;
    agent->reward_coefs[REWARD_COEF_SPEED] = 2.0f;
    agent->is_phantom_braker = 0;
    agent->sim_vx = 5.0f * agent->cos_heading;
    agent->sim_vy = 5.0f * agent->sin_heading;
    update_agent_speed(agent);
    agent->accel_long = 0.0f;
    float (*actions)[2] = (float (*)[2]) env.actions;
    float accel[25];
    for (int step = 0; step < 25; step++) {
        actions[0][0] = 1.0f;
        actions[0][1] = 0.0f;
        move_dynamics(&env, 0, env.active_agent_indices[0]);
        accel[step] = agent->accel_long;
    }
    EXPECT_NEAR(accel[0], JERK_LONG[3] * env.dt, 1e-6f);        // 0.4 m/s^2 after the first step
    EXPECT_NEAR(accel[9], 10.0f * JERK_LONG[3] * env.dt, 1e-5f); // 4: past the reference's top of 3.75
    EXPECT_TRUE(accel[24] == ACCEL_LONG_LIMIT[1] * 3.0f);
    free_allocated(&env);
    return 0;
}

// A replay start (init_dynamics_state_from_log) has the log's acceleration within the limits that the car drives with
// (ours): its own braking limit with env.brake_limit_random_max_mps2, its own cap with env.accel_scale_random_max, so
// that its first step goes on from there. Without a key that end is the reference's constant, which leaves C_acc out.
static int test_replay_start_within_the_cars_limits(void) {
    srand(41);
    Drive env = drive_test_make_env(drive_carla_map(), SIMULATION_MODE_GIGAFLOW, 1, 0);
    env.dt = env.log_dt = 0.3f;
    env.obs_measured_motion = 1;
    Agent *agent = &env.agents[env.active_agent_indices[0]];
    const Agent spawned = *agent;
    const struct {
        float brake_key_mps2, accel_key, brake_limit_mps2, c_acc, log_accel_mps2, start_accel_mps2;
    } cases[] = {
        {0.0f, 0.0f, 9.0f, 2.0f, -7.0f, -5.0f}, // no key: the reference's, whatever the agent's fields hold
        {0.0f, 0.0f, 9.0f, 1.4f, 3.0f, 2.5f},
        {0.0f, 0.0f, 9.0f, 0.7f, 2.2f, 2.2f},
        {11.0f, 0.0f, 9.0f, 1.4f, -7.0f, -7.0f}, // the braking limit's key alone
        {11.0f, 0.0f, 6.0f, 1.4f, -7.0f, -6.0f},
        {11.0f, 0.0f, 9.0f, 1.4f, 3.0f, 2.5f},
        {0.0f, 3.0f, 9.0f, 2.0f, 4.0f, 4.0f}, // the cap's key alone
        {0.0f, 3.0f, 9.0f, 1.2f, 4.0f, 3.0f},
        {0.0f, 3.0f, 9.0f, 0.7f, 2.2f, 1.75f},
        {0.0f, 3.0f, 9.0f, 2.0f, -7.0f, -5.0f},
        {11.0f, 3.0f, 9.0f, 2.0f, -7.0f, -7.0f}, // both, as a training draws them
        {11.0f, 3.0f, 9.0f, 0.7f, 2.2f, 1.75f},
        {11.0f, 3.0f, 5.0f, 1.0f, -7.0f, -5.0f}, // both, with an evaluation's limits: the reference's constants
        {11.0f, 3.0f, 5.0f, 1.0f, 4.0f, 2.5f},
    };
    for (size_t i = 0; i < sizeof cases / sizeof cases[0]; i++) {
        env.brake_limit_random_max_mps2 = cases[i].brake_key_mps2;
        env.accel_scale_random_max = cases[i].accel_key;
        float log_heading[2] = {0.0f, 0.0f}, log_vy[2] = {0.0f, 0.0f};
        float log_vx[2] = {10.0f, 10.0f + cases[i].log_accel_mps2 * env.log_dt};
        int log_valid[2] = {1, 1};
        *agent = spawned;
        agent->trajectory_size = 2;
        agent->log_heading = log_heading;
        agent->log_velocity_x = log_vx;
        agent->log_velocity_y = log_vy;
        agent->log_valid = log_valid;
        agent->sim_heading = agent->sin_heading = agent->sim_vy = 0.0f;
        agent->cos_heading = 1.0f;
        agent->sim_vx = log_vx[0];
        update_agent_speed(agent);
        agent->is_phantom_braker = 0;
        agent->brake_limit_mps2 = cases[i].brake_limit_mps2;
        agent->reward_coefs[REWARD_COEF_THROTTLE] = agent->reward_coefs[REWARD_COEF_STEER] = 1.0f;
        agent->reward_coefs[REWARD_COEF_SPEED] = 2.0f;
        agent->reward_coefs[REWARD_COEF_ACC] = cases[i].c_acc;

        init_dynamics_state_from_log(&env, agent);
        EXPECT_NEAR(agent->accel_long, cases[i].start_accel_mps2, 1e-4f);
        EXPECT_TRUE(agent->real_accel_long_mps2 == agent->accel_long);
        // the policy sees it, as the command and as the measured motion
        float obs[EGO_FEATURES + MEASURED_MOTION_OBS_FEATURES] = {0};
        EXPECT_EQ_INT(write_ego_obs(&env, agent, obs, 0), EGO_FEATURES + MEASURED_MOTION_OBS_FEATURES);
        EXPECT_NEAR(obs[4], cases[i].start_accel_mps2 / 5.0f, 1e-4f);
        EXPECT_NEAR(obs[EGO_FEATURES + 1], cases[i].start_accel_mps2 / 5.0f, 1e-4f);
        if (cases[i].accel_key > 0.0f) { // within the car's limits: a step that holds the acceleration cuts nothing off
            const float start = agent->accel_long;
            float (*actions)[2] = (float (*)[2]) env.actions;
            actions[0][0] = actions[0][1] = 0.0f;
            move_dynamics(&env, 0, env.active_agent_indices[0]);
            EXPECT_TRUE(agent->accel_long == start);
        }
    }
    *agent = spawned; // the log's arrays are this function's
    free_allocated(&env);
    return 0;
}

int main(void) {
    int failures = 0;
    RUN_TEST(test_jerk_action_clipping);
    RUN_TEST(test_dynamics_stopped_agent_clears_motion);
    RUN_TEST(test_dynamics_removed_agent_invalidated);
    RUN_TEST(test_jerk_stop_reset_keeps_driver_jerk);
    RUN_TEST(test_brake_limit_per_agent);
    RUN_TEST(test_accel_scale_range);
    RUN_TEST(test_replay_start_within_the_cars_limits);
    return test_summary(failures);
}
