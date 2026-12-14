#include "include/drive_fixture.h"
#include "include/test.h"

// The car's options (ours; sim/README.md "The car's options"): what a car can do (steering limit, lateral limit, swerve
// jerk, grip circle) and how it answers (rear axle, understeer, lags, steering offset), with the measured motion.

// One agent of 4.5 x 2 m on Town01 with every coefficient of the dynamics at 1, standing
static Drive make_car_env(float dt) {
    Drive env = drive_test_make_env(drive_carla_map(), SIMULATION_MODE_GIGAFLOW, 1, 0);
    env.dt = dt;
    Agent *car = &env.agents[env.active_agent_indices[0]];
    car->sim_length = 4.5f;
    car->sim_width = 2.0f;
    car->wheelbase = WHEELBASE_LENGTH_RATIO * car->sim_length;
    update_agent_radius(car);
    car->reward_coefs[REWARD_COEF_THROTTLE] = 1.0f;
    car->reward_coefs[REWARD_COEF_STEER] = 1.0f;
    car->reward_coefs[REWARD_COEF_ACC] = 1.0f;
    car->reward_coefs[REWARD_COEF_SPEED] = 2.0f;
    car->is_phantom_braker = 0;
    return env;
}

static Agent *car_of(Drive *env) {
    return &env->agents[env->active_agent_indices[0]];
}

static void set_speed(Agent *car, float speed_mps) {
    car->sim_vx = speed_mps * car->cos_heading;
    car->sim_vy = speed_mps * car->sin_heading;
    update_agent_speed(car);
}

static void drive(Drive *env, float jerk_long, float jerk_lat) {
    float (*actions)[2] = (float (*)[2]) env->actions;
    actions[0][0] = jerk_long < 0.0f ? jerk_long / -JERK_LONG[0] : jerk_long / JERK_LONG[3];
    actions[0][1] = jerk_lat / (env->swerve_jerk_mps3 > 0.0f ? env->swerve_jerk_mps3 : JERK_LAT[2]);
    move_dynamics(env, 0, env->active_agent_indices[0]);
}

static void set_all_options(Drive *env) {
    env->brake_limit_random_max_mps2 = 11.0f;
    env->steer_limit_random_max_rad = 0.85f;
    env->lateral_limit_random_max_mps2 = 8.0f;
    env->swerve_jerk_mps3 = 15.0f;
    env->grip_circle = 1;
    env->rear_axle_random_max_ratio = 0.34f;
    env->understeer_random_max_s2pm2 = 0.002f;
    env->steer_lag_random_max_s = 0.3f;
    env->accel_lag_random_max_s = 0.3f;
    env->steer_offset_random_max_rad = 0.07f;
    env->obs_measured_motion = 1;
}

// The pose and motion that the reference's step computes, equal bit for bit
static bool same_motion(const Agent *a, const Agent *b) {
    return a->sim_x == b->sim_x && a->sim_y == b->sim_y && a->sim_heading == b->sim_heading && a->sim_vx == b->sim_vx
        && a->sim_vy == b->sim_vy && a->accel_long == b->accel_long && a->accel_lat == b->accel_lat
        && a->jerk_long == b->jerk_long && a->jerk_lat == b->jerk_lat && a->steering_angle == b->steering_angle;
}

// Without the keys nothing is drawn, whatever the agent's fields hold is not read, and the layout has no new column
static int test_without_the_keys_the_car_is_the_references(void) {
    srand(51);
    Drive env = make_car_env(0.3f);
    env.reward_randomization = 1;
    env.reward_conditioning = 1;
    EXPECT_EQ_INT(coefficient_obs_count(&env), NUM_REWARD_COEFS);
    EXPECT_EQ_INT(ego_obs_count(&env), EGO_FEATURES);
    Agent *car = car_of(&env);
    const Agent start = *car;
    Agent motion[2];
    const Rng before = env.rng_state;
    for (int variant = 0; variant < 2; variant++) {
        *car = start;
        if (variant == 1) {
            car->steer_limit_rad = 0.1f;
            car->lateral_limit_mps2 = 0.1f;
            car->rear_axle_ratio = 0.4f;
            car->understeer_s2pm2 = 0.5f;
            car->steer_lag_s = car->accel_lag_s = 2.0f;
            car->steer_offset_rad = 0.5f;
            car->steer_offset_steps = 1000;
        }
        set_speed(car, 6.0f);
        draw_car(&env, car);
        for (int step = 0; step < 40; step++) {
            drive(&env, JERK_LONG[(step / 7) % 4], JERK_LAT[(step / 3) % 3]);
        }
        motion[variant] = *car;
    }
    EXPECT_TRUE(same_motion(&motion[0], &motion[1]));
    EXPECT_TRUE(memcmp(&before, &env.rng_state, sizeof before) == 0);
    free_allocated(&env);
    return 0;
}

// Every key draws once per agent and episode, within its range; without reward_randomization the evaluation's values
// hold and nothing is drawn
static int test_draws(void) {
    srand(52);
    Drive env = make_car_env(0.3f);
    set_all_options(&env);
    env.reward_randomization = 1;
    Agent *car = car_of(&env);
    float lowest[6], highest[6];
    const float from[6] = {0.5f, 4.0f, 0.25f, 0.0f, 0.0f, 0.0f};
    const float to[6] = {0.85f, 8.0f, 0.34f, 0.002f, 0.3f, 0.3f};
    for (int k = 0; k < 6; k++) {
        lowest[k] = 1e9f;
        highest[k] = -1e9f;
    }
    const int draws = 4000;
    Rng expected = env.rng_state;
    for (int draw = 0; draw < draws; draw++) {
        draw_car(&env, car);
        const float drawn[6] = {car->steer_limit_rad, car->lateral_limit_mps2, car->rear_axle_ratio,
                                car->understeer_s2pm2, car->steer_lag_s, car->accel_lag_s};
        for (int k = 0; k < 6; k++) {
            EXPECT_TRUE(drawn[k] == sample_uniform(&expected, from[k], to[k]));
            lowest[k] = fminf(lowest[k], drawn[k]);
            highest[k] = fmaxf(highest[k], drawn[k]);
        }
    }
    EXPECT_TRUE(memcmp(&expected, &env.rng_state, sizeof expected) == 0);
    for (int k = 0; k < 6; k++) {
        const float range = to[k] - from[k];
        EXPECT_TRUE(lowest[k] >= from[k] && lowest[k] < from[k] + 0.01f * range);
        EXPECT_TRUE(highest[k] <= to[k] && highest[k] > to[k] - 0.01f * range);
    }

    env.reward_randomization = 0;
    env.steer_limit_eval_rad = 0.7f;
    env.lateral_limit_eval_mps2 = 7.0f;
    draw_car(&env, car);
    EXPECT_TRUE(memcmp(&expected, &env.rng_state, sizeof expected) == 0);
    EXPECT_TRUE(car->steer_limit_rad == 0.7f && car->lateral_limit_mps2 == 7.0f);
    EXPECT_TRUE(car->rear_axle_ratio == REAR_AXLE_RATIO_EVAL && car->understeer_s2pm2 == 0.0f);
    EXPECT_TRUE(car->steer_lag_s == 0.0f && car->accel_lag_s == 0.0f);
    env.understeer_eval_s2pm2 = 0.0012f; // a co-simulation's car that understeers
    draw_car(&env, car);
    EXPECT_TRUE(memcmp(&expected, &env.rng_state, sizeof expected) == 0);
    EXPECT_TRUE(car->understeer_s2pm2 == 0.0012f);
    free_allocated(&env);
    return 0;
}

// An evaluation's car (no understeer, no lag, no offset) with every hidden option on but the rear axle drives the
// reference's path, bit for bit
static int test_a_car_that_answers_at_once_drives_the_references_path(void) {
    srand(53);
    Drive env = make_car_env(0.3f);
    Agent *car = car_of(&env);
    set_speed(car, 4.0f);
    const Agent start = *car;
    Agent motion[2];
    for (int variant = 0; variant < 2; variant++) {
        if (variant == 1) {
            env.understeer_random_max_s2pm2 = 0.002f;
            env.steer_lag_random_max_s = 0.3f;
            env.accel_lag_random_max_s = 0.3f;
            env.steer_offset_random_max_rad = 0.07f;
            env.obs_measured_motion = 1;
        }
        *car = start;
        draw_car(&env, car); // without reward_randomization: zeros
        for (int step = 0; step < 60; step++) {
            drive(&env, JERK_LONG[(step / 5) % 4], JERK_LAT[(step / 4) % 3]);
        }
        motion[variant] = *car;
    }
    EXPECT_TRUE(same_motion(&motion[0], &motion[1]));
    // what it really does is then what it commands
    EXPECT_TRUE(motion[1].real_accel_long_mps2 == motion[1].accel_long);
    EXPECT_NEAR(motion[1].sim_speed_signed * motion[1].real_yaw_rate_radps, motion[1].accel_lat, 1e-4f);
    free_allocated(&env);
    return 0;
}

// The rear axle of a car with the option drives exactly where the box centre of the reference's car drives that starts
// there, forwards and backwards; the stored velocity lies along the heading, and the centre swings out on the front side
static int test_the_car_turns_about_its_rear_axle(void) {
    srand(54);
    for (int direction = 1; direction >= -1; direction -= 2) {
        Drive env = make_car_env(0.3f);
        Agent *car = car_of(&env);
        const Agent start = *car;
        const float ratio = 0.3f, to_center_m = ratio * start.sim_length;
        float reference[25][4];
        set_speed(car, direction * 1.5f);
        for (int step = 0; step < 25; step++) {
            drive(&env, 0.0f, step < 6 ? JERK_LAT[2] : 0.0f);
            const float pose[4] = {car->sim_x, car->sim_y, car->sim_heading, car->sim_speed_signed};
            memcpy(reference[step], pose, sizeof pose);
        }
        EXPECT_TRUE(fabsf(compute_heading_diff(reference[24][2], start.sim_heading)) > 0.5f); // it did turn

        env.rear_axle_random_max_ratio = 0.34f;
        *car = start;
        car->rear_axle_ratio = ratio;
        car->sim_x = start.sim_x + to_center_m * start.cos_heading;
        car->sim_y = start.sim_y + to_center_m * start.sin_heading;
        set_speed(car, direction * 1.5f);
        for (int step = 0; step < 25; step++) {
            drive(&env, 0.0f, step < 6 ? JERK_LAT[2] : 0.0f);
            EXPECT_NEAR(car->sim_x - to_center_m * car->cos_heading, reference[step][0], 2e-3f);
            EXPECT_NEAR(car->sim_y - to_center_m * car->sin_heading, reference[step][1], 2e-3f);
            EXPECT_TRUE(car->sim_heading == reference[step][2] && car->sim_speed_signed == reference[step][3]);
            EXPECT_NEAR(car->sim_vx * car->sin_heading - car->sim_vy * car->cos_heading, 0.0f, 1e-5f);
        }
        free_allocated(&env);
    }
    return 0;
}

// Full lock at walking pace: the wheels stop at the car's own limit, the reference's without the key; a co-simulation's
// car may stand at it
static int test_steer_limit(void) {
    srand(55);
    Drive env = make_car_env(0.3f);
    Agent *car = car_of(&env);
    const Agent start = *car;
    const float limits[3] = {MAX_STEERING_ANGLE_RAD, 0.5f, 0.83f};
    for (int variant = 0; variant < 3; variant++) {
        env.steer_limit_random_max_rad = variant == 0 ? 0.0f : 0.85f;
        *car = start;
        car->steer_limit_rad = limits[variant];
        set_speed(car, 2.0f);
        for (int step = 0; step < 20; step++) {
            drive(&env, 0.0f, JERK_LAT[2]);
        }
        EXPECT_TRUE(car->steering_angle == limits[variant]);
        EXPECT_NEAR(car->accel_lat, 4.0f * tanf(limits[variant]) / car->wheelbase, 1e-5f);
    }
    const int idx = env.active_agent_indices[0];
    const float zero = 0.0f, speed = 3.0f, steering = 0.83f;
    EXPECT_EQ_INT(c_set_agent_states(&env, 1, &idx, &zero, &zero, &zero, &zero, &speed, &zero, &zero, &zero, NULL, &steering), 0);
    EXPECT_TRUE(car->steering_angle == 0.83f);
    env.steer_limit_random_max_rad = 0.0f;
    EXPECT_EQ_INT(c_set_agent_states(&env, 1, &idx, &zero, &zero, &zero, &zero, &speed, &zero, &zero, &zero, NULL, &steering), 0);
    EXPECT_TRUE(car->steering_angle == STEERING_LIMIT);
    free_allocated(&env);
    return 0;
}

// The lateral acceleration reaches the car's own limit, with the reference's jerk or the swerve's
static int test_lateral_limit_and_swerve(void) {
    srand(56);
    Drive env = make_car_env(0.1f);
    Agent *car = car_of(&env);
    const Agent start = *car;
    env.lateral_limit_random_max_mps2 = 8.0f;
    const float jerks[2] = {JERK_LAT[2], 15.0f};
    for (int variant = 0; variant < 2; variant++) {
        env.swerve_jerk_mps3 = variant == 0 ? 0.0f : 15.0f;
        *car = start;
        car->lateral_limit_mps2 = 6.5f;
        set_speed(car, 15.0f);
        drive(&env, 0.0f, jerks[variant]);
        EXPECT_NEAR(car->accel_lat, jerks[variant] * env.dt, 1e-4f);
        for (int step = 0; step < 20; step++) {
            drive(&env, 0.0f, jerks[variant]);
        }
        EXPECT_NEAR(car->accel_lat, 6.5f, 1e-4f);
    }
    // with the swerve's scale the reference's jerk is a smaller action, the same motion
    *car = start;
    car->lateral_limit_mps2 = 6.5f;
    set_speed(car, 15.0f);
    drive(&env, 0.0f, JERK_LAT[0]);
    EXPECT_NEAR(car->accel_lat, JERK_LAT[0] * env.dt, 1e-4f);
    free_allocated(&env);
    return 0;
}

// Braking and cornering share the car's strongest braking: never more than it together, all of it in either alone
static int test_grip_circle(void) {
    srand(57);
    Drive env = make_car_env(0.1f);
    Agent *car = car_of(&env);
    env.brake_limit_random_max_mps2 = 11.0f;
    env.lateral_limit_random_max_mps2 = 8.0f;
    env.swerve_jerk_mps3 = 15.0f;
    env.grip_circle = 1;
    env.reward_randomization = 1; // training
    const Agent start = *car;

    car->brake_limit_mps2 = 7.0f;
    car->lateral_limit_mps2 = 8.0f;
    set_speed(car, 25.0f);
    for (int step = 0; step < 10; step++) {
        drive(&env, JERK_LONG[0], 0.0f);
    }
    EXPECT_NEAR(car->accel_long, -7.0f, 1e-5f); // straight: the whole grip

    *car = start;
    car->brake_limit_mps2 = 7.0f;
    car->lateral_limit_mps2 = 8.0f;
    set_speed(car, 25.0f);
    for (int step = 0; step < 10; step++) {
        drive(&env, 0.0f, 15.0f);
    }
    EXPECT_NEAR(car->accel_lat, 7.0f, 1e-3f); // the corner: the grip is less than the car's lateral limit
    float previous_long = car->accel_long;
    for (int step = 0; step < 8; step++) {
        drive(&env, JERK_LONG[0], 15.0f);
        const float total = sqrtf(car->accel_long * car->accel_long + car->accel_lat * car->accel_lat);
        EXPECT_TRUE(total < 7.0f + 1e-2f);
        EXPECT_TRUE(car->accel_long < previous_long); // braking takes its share ...
        EXPECT_TRUE(car->accel_lat > 3.0f);           // ... and leaves the corner one
        previous_long = car->accel_long;
    }
    // the cut keeps the demand's direction
    float accel_long = -6.0f, accel_lat = 8.0f;
    cut_to_grip(&env, car, &accel_long, &accel_lat);
    EXPECT_NEAR(accel_long, -4.2f, 1e-5f);
    EXPECT_NEAR(accel_lat, 5.6f, 1e-5f);
    accel_long = -4.0f;
    accel_lat = 5.0f;
    cut_to_grip(&env, car, &accel_long, &accel_lat);
    EXPECT_TRUE(accel_long == -4.0f && accel_lat == 5.0f);

    // an evaluation: the car told the reference's 5 m/s^2 of braking does at once what the reference's can, and a circle
    // beyond a dry road's stays the car's own
    env.reward_randomization = 0;
    car->brake_limit_mps2 = 5.0f;
    accel_long = -5.0f;
    accel_lat = 4.0f;
    cut_to_grip(&env, car, &accel_long, &accel_lat);
    EXPECT_TRUE(accel_long == -5.0f && accel_lat == 4.0f);
    car->brake_limit_mps2 = 7.0f; // CARLA's car, told 7 and 7
    accel_long = -7.0f;
    accel_lat = 7.0f;
    cut_to_grip(&env, car, &accel_long, &accel_lat);
    EXPECT_NEAR(accel_long, -GRIP_EVAL_MPS2 / sqrtf(2.0f), 1e-5f);
    EXPECT_NEAR(accel_lat, GRIP_EVAL_MPS2 / sqrtf(2.0f), 1e-5f);
    car->brake_limit_mps2 = 10.0f;
    accel_long = -10.0f;
    accel_lat = 0.0f;
    cut_to_grip(&env, car, &accel_long, &accel_lat);
    EXPECT_TRUE(accel_long == -10.0f);
    free_allocated(&env);
    return 0;
}

// The lags' closed forms against 30,000 Euler steps
static int test_lags_are_solved_exactly(void) {
    const float lags[4] = {0.02f, 0.1f, 0.3f, 1.0f};
    const double dt = 0.3;
    const int substeps = 30000;
    for (int lag_idx = 0; lag_idx < 4; lag_idx++) {
        const double tau = lags[lag_idx];
        for (int ramp = 0; ramp < 2; ramp++) {
            const double from = -1.5, to = 2.5, initial = 0.7;
            double answer = initial, sum = 0.0;
            for (int k = 0; k < substeps; k++) {
                const double command = ramp ? from + (to - from) * (k + 0.5) / substeps : to;
                const double next = answer + (command - answer) / tau * dt / substeps;
                sum += 0.5 * (answer + next);
                answer = next;
            }
            float end = (float) initial;
            const float mean = ramp ? lag_behind_ramp(&end, (float) from, (float) to, lags[lag_idx], (float) dt)
                                    : lag_behind_constant(&end, (float) to, lags[lag_idx], (float) dt);
            EXPECT_NEAR(mean, (float) (sum / substeps), 2e-4f);
            EXPECT_NEAR(end, (float) answer, 2e-4f);
        }
    }
    // without a lag: the trapezoid of the reference and the command itself
    float end = 5.0f;
    EXPECT_TRUE(lag_behind_ramp(&end, 1.0f, 2.0f, 0.0f, 0.3f) == 1.5f && end == 2.0f);
    EXPECT_TRUE(lag_behind_constant(&end, 3.0f, 0.0f, 0.3f) == 3.0f && end == 3.0f);
    return 0;
}

// In the step: a car with a lag of 0.3 s reaches a commanded acceleration late and stops without rolling on, and its
// wheels follow the steering; the commands stay the reference's
static int test_lags_in_the_step(void) {
    srand(58);
    Drive env = make_car_env(0.3f);
    env.accel_lag_random_max_s = env.steer_lag_random_max_s = 0.3f;
    Agent *car = car_of(&env);
    car->accel_lag_s = car->steer_lag_s = 0.3f;
    set_speed(car, 10.0f);
    const float heading = car->sim_heading;
    drive(&env, 4.0f, 4.0f);
    EXPECT_NEAR(car->accel_long, 1.2f, 1e-5f);
    // the path of the step has the curvature of the wheels' mean angle, exp(-1) of the command
    EXPECT_NEAR(
        compute_heading_diff(car->sim_heading, heading),
        0.5f * (10.0f + car->sim_speed) * 0.3f * tanf(expf(-1.0f) * car->steering_angle) / car->wheelbase,
        1e-6f);
    // a ramp of 4 m/s^3 behind a lag of one step: 1.2 - 1.2 + 1.2 exp(-1)
    EXPECT_NEAR(car->real_accel_long_mps2, 1.2f * expf(-1.0f), 1e-5f);
    EXPECT_NEAR(car->wheel_angle_rad, car->steering_angle * (1.0f - expf(-1.0f)), 1e-6f);
    EXPECT_TRUE(car->sim_speed < 10.0f + 0.5f * 1.2f * 0.3f);
    for (int step = 0; step < 12; step++) {
        drive(&env, 0.0f, 0.0f);
    }
    EXPECT_NEAR(car->real_accel_long_mps2, car->accel_long, 1e-3f); // it has caught up
    EXPECT_NEAR(car->wheel_angle_rad, car->steering_angle, 1e-3f);
    int steps = 0;
    while (car->sim_speed_signed > 0.0f && steps < 100) {
        drive(&env, JERK_LONG[0], 0.0f);
        steps++;
    }
    EXPECT_TRUE(steps < 100 && car->sim_speed_signed == 0.0f);
    EXPECT_TRUE(car->accel_long == 0.0f && car->real_accel_long_mps2 == 0.0f);
    // at its top speed the car no longer accelerates, though it still asks for it
    car->reward_coefs[REWARD_COEF_SPEED] = 0.5f;
    for (int step = 0; step < 40; step++) {
        drive(&env, JERK_LONG[3], 0.0f);
    }
    EXPECT_NEAR(car->sim_speed, 0.5f * env.base_max_speed_mps, 1e-5f);
    EXPECT_TRUE(car->accel_long == ACCEL_LONG_LIMIT[1] && car->real_accel_long_mps2 == 0.0f);
    free_allocated(&env);
    return 0;
}

// Log replay starts in the middle of a drive: an understeering car steers for more than the log's path takes, so that it
// drives that path, here a circle of 25 m radius at 10 m/s
static int test_a_replay_start_drives_the_logs_path(void) {
    srand(62);
    Drive env = make_car_env(0.1f);
    env.log_dt = 0.1f;
    env.understeer_random_max_s2pm2 = 0.002f;
    env.obs_measured_motion = 1;
    Agent *car = car_of(&env);
    enum { LOG_STEPS = 12 };
    float log_x[LOG_STEPS], log_y[LOG_STEPS], log_heading[LOG_STEPS], log_vx[LOG_STEPS], log_vy[LOG_STEPS];
    int log_valid[LOG_STEPS];
    const float speed = 10.0f, yaw_rate = 0.4f, radius = speed / yaw_rate;
    for (int t = 0; t < LOG_STEPS; t++) {
        log_heading[t] = 0.1f * t * yaw_rate;
        log_x[t] = car->sim_x + radius * sinf(log_heading[t]);
        log_y[t] = car->sim_y + radius * (1.0f - cosf(log_heading[t]));
        log_vx[t] = speed * cosf(log_heading[t]);
        log_vy[t] = speed * sinf(log_heading[t]);
        log_valid[t] = 1;
    }
    Agent spawned = *car;
    car->trajectory_size = LOG_STEPS;
    car->log_heading = log_heading;
    car->log_velocity_x = log_vx;
    car->log_velocity_y = log_vy;
    car->log_valid = log_valid;
    car->sim_heading = 0.0f;
    car->cos_heading = 1.0f;
    car->sin_heading = 0.0f;
    set_speed(car, speed);
    car->understeer_s2pm2 = 0.002f;
    env.init_step = 0;
    init_dynamics_state_from_log(&env, car);
    EXPECT_NEAR(car->accel_lat, speed * yaw_rate * 1.2f, 1e-3f);
    EXPECT_NEAR(car->real_yaw_rate_radps, yaw_rate, 1e-3f);
    EXPECT_TRUE(car->wheel_angle_rad == car->steering_angle);
    car->accel_long = car->real_accel_long_mps2 = 0.0f; // the log's chord is a little slower than its circle
    for (int t = 1; t < LOG_STEPS; t++) {
        drive(&env, 0.0f, 0.0f);
        EXPECT_NEAR(car->sim_x, log_x[t], 0.02f);
        EXPECT_NEAR(car->sim_y, log_y[t], 0.02f);
        EXPECT_NEAR(car->sim_heading, log_heading[t], 2e-3f);
    }
    *car = spawned; // the log's arrays are this function's
    free_allocated(&env);
    return 0;
}

// A steady turn of an understeering car: the yaw rate is 1 / (1 + k v^2) of its steering's, the command stays what the
// nominal car would do, and the observation shows both
static int test_understeer_and_the_measured_motion(void) {
    srand(59);
    Drive env = make_car_env(0.3f);
    env.understeer_random_max_s2pm2 = 0.002f;
    env.obs_measured_motion = 1;
    Agent *car = car_of(&env);
    car->understeer_s2pm2 = 0.00122f; // AlpaSim's car: 0.00348 rad per m/s^2 over a wheelbase of 2.85 m
    set_speed(car, 20.0f);
    drive(&env, 0.0f, 4.0f);
    for (int step = 0; step < 5; step++) {
        drive(&env, 0.0f, 0.0f);
    }
    const float heading = car->sim_heading;
    drive(&env, 0.0f, 0.0f);
    const float yaw_rate = compute_heading_diff(car->sim_heading, heading) / env.dt;
    const float commanded_yaw_rate = 20.0f * tanf(car->steering_angle) / car->wheelbase;
    EXPECT_NEAR(commanded_yaw_rate, 1.2f / 20.0f, 1e-4f);
    EXPECT_NEAR(yaw_rate / commanded_yaw_rate, 1.0f / (1.0f + 0.00122f * 400.0f), 1e-3f);
    EXPECT_NEAR(car->real_yaw_rate_radps, yaw_rate, 1e-5f);
    EXPECT_NEAR(car->accel_lat, 1.2f, 1e-4f);

    EXPECT_EQ_INT(ego_obs_count(&env), EGO_FEATURES + 3);
    env.obs_norm_speed_mps = env.obs_norm_veh_length_m = env.obs_norm_veh_width_m = 1.0f;
    float obs[EGO_FEATURES + MEASURED_MOTION_OBS_FEATURES];
    EXPECT_EQ_INT(write_ego_obs(&env, car, obs, 0), EGO_FEATURES + 3);
    EXPECT_NEAR(obs[5], 0.3f, 1e-4f); // the command, 1.2 of 4 m/s^2
    EXPECT_NEAR(obs[EGO_FEATURES], yaw_rate, 1e-5f);
    EXPECT_NEAR(obs[EGO_FEATURES + 1], 0.0f, 1e-6f);
    EXPECT_NEAR(obs[EGO_FEATURES + 2], 20.0f * yaw_rate / 4.0f, 1e-4f);

    // a co-simulation writes what its car does; the commands stay what it passed before
    const int idx = env.active_agent_indices[0];
    const float x = 0.0f, speed = 10.0f, command_yaw = 0.2f, command_accel = 1.5f, steering = 0.1f;
    const float measured_yaw = 0.15f, measured_accel = -0.5f;
    EXPECT_EQ_INT(c_set_agent_states(&env, 1, &idx, &x, &x, &x, &x, &speed, &x, &command_yaw, &command_accel, NULL, &steering), 0);
    EXPECT_TRUE(car->real_yaw_rate_radps == command_yaw && car->real_accel_long_mps2 == command_accel);
    EXPECT_EQ_INT(c_set_agent_measured_motion(&env, 1, &idx, &measured_yaw, &measured_accel), 0);
    write_ego_obs(&env, car, obs, 0);
    EXPECT_NEAR(obs[4], 0.3f, 1e-6f);
    EXPECT_NEAR(obs[EGO_FEATURES], 0.15f, 1e-6f);
    EXPECT_NEAR(obs[EGO_FEATURES + 1], -0.1f, 1e-6f);
    EXPECT_NEAR(obs[EGO_FEATURES + 2], 10.0f * 0.15f / 4.0f, 1e-6f);
    const int outside = env.num_total_agents;
    const float not_finite = NAN;
    EXPECT_EQ_INT(c_set_agent_measured_motion(&env, 1, &outside, &measured_yaw, &measured_accel), -1);
    EXPECT_EQ_INT(c_set_agent_measured_motion(&env, 1, &idx, &not_finite, &measured_accel), -1);
    free_allocated(&env);
    return 0;
}

// The lateral limit and the comfort thresholds are the car's real lateral acceleration and jerk: an understeering car may
// ask for more, up to the same 4 m/s^2 on the road
static int test_an_understeering_car_reaches_its_lateral_limit(void) {
    srand(63);
    Drive env = make_car_env(0.3f);
    env.understeer_random_max_s2pm2 = 0.002f;
    env.obs_measured_motion = 1;
    Agent *car = car_of(&env);
    const Agent start = *car;
    const int agent_idx = env.active_agent_indices[0];
    car->understeer_s2pm2 = 0.002f; // at 25 m/s the car turns by 1 / 2.25 of its steering
    set_speed(car, 25.0f);
    for (int step = 0; step < 30; step++) {
        drive(&env, 0.0f, JERK_LAT[2]);
    }
    EXPECT_NEAR(car->accel_lat, 9.0f, 1e-3f);
    EXPECT_NEAR(car->sim_speed * car->real_yaw_rate_radps, 4.0f, 1e-3f);
    EXPECT_NEAR(lateral_command_limit_mps2(&env, car), 9.0f, 1e-4f);

    // comfort: 6 m/s^2 of command are 2.7 on the road, 7 are 3.1; a jerk of 11 is 4.9, one of 12 is 5.3
    const float accel_lat[4] = {6.0f, 7.0f, 0.0f, 0.0f};
    const float jerk_lat[4] = {0.0f, 0.0f, 11.0f, 12.0f};
    const int violations[4] = {0, 1, 0, 1};
    const int carl_parts[4] = {0, 2, 0, 4};
    car->sim_x = start.sim_x; // back on the map
    car->sim_y = start.sim_y;
    copy_pose_to_prev(car);
    for (int k = 0; k < 4; k++) {
        car->accel_long = car->jerk_long = 0.0f;
        car->accel_lat = accel_lat[k];
        car->jerk_lat = jerk_lat[k];
        compute_metrics(&env, agent_idx, 0);
        EXPECT_EQ_INT((int) car->metrics_array[COMFORT_VIOLATION_IDX], violations[k]);
        EXPECT_EQ_INT(carl_comfort_parts(&env, car), carl_parts[k]);
    }

    // the grip circle takes the part on the road too: 9 of command are 4, with 3 of braking 5
    env.brake_limit_random_max_mps2 = 11.0f;
    env.reward_randomization = 1;
    car->brake_limit_mps2 = 5.0f;
    float accel_long = -3.0f, command_lat = 9.0f;
    cut_to_grip(&env, car, &accel_long, &command_lat);
    EXPECT_NEAR(accel_long, -3.0f, 1e-5f);
    EXPECT_NEAR(command_lat, 9.0f, 1e-5f);
    accel_long = -6.0f;
    command_lat = 18.0f;
    cut_to_grip(&env, car, &accel_long, &command_lat);
    EXPECT_NEAR(accel_long, -3.0f, 1e-5f);
    EXPECT_NEAR(command_lat, 9.0f, 1e-5f);
    env.brake_limit_random_max_mps2 = 0.0f;

    // a car without understeer keeps its limit, and without the key the agent's understeer is not read
    *car = start;
    set_speed(car, 25.0f);
    car->understeer_s2pm2 = 0.0f;
    EXPECT_TRUE(lateral_command_limit_mps2(&env, car) == ACCEL_LAT_LIMIT[1]);
    env.understeer_random_max_s2pm2 = 0.0f;
    car->understeer_s2pm2 = 0.002f;
    EXPECT_TRUE(lateral_command_limit_mps2(&env, car) == ACCEL_LAT_LIMIT[1]);
    free_allocated(&env);
    return 0;
}

// A co-simulation's car (cosim_eval_semantics, no reward_randomization) has at most the told limit on the road, whatever
// the training drew: one that drives what is commanded (nuPlan's, CARLA's behind its pedal map, AlpaSim's with corrected
// commands) may ask for the limit itself at any speed, one that understeers for what its own understeer takes. The limit,
// the grip circle and the comfort thresholds count the same lateral acceleration
static int test_a_cosims_car_keeps_to_the_told_limit_on_the_road(void) {
    srand(64);
    Drive env = make_car_env(0.1f);
    set_all_options(&env);
    env.reward_randomization = 0;
    env.cosim_eval_semantics = 1;
    env.brake_limit_eval_mps2 = 5.0f;
    env.steer_limit_eval_rad = 0.83f;
    env.lateral_limit_eval_mps2 = 4.0f;
    Agent *car = car_of(&env);
    const Agent start = *car;
    const int agent_idx = env.active_agent_indices[0];
    const float understeer[2] = {0.0f, 0.00122f}; // AlpaSim's car with the commands as they are
    const float speeds[4] = {5.0f, 15.0f, 21.0f, 30.0f};
    for (int k = 0; k < 2; k++) {
        env.understeer_eval_s2pm2 = understeer[k];
        for (int s = 0; s < 4; s++) {
            *car = start;
            generate_reward_coefs(&env, car);
            car->reward_coefs[REWARD_COEF_SPEED] = 2.0f;
            set_speed(car, speeds[s]);
            const float divisor = 1.0f + understeer[k] * speeds[s] * speeds[s];
            for (int step = 0; step < 80; step++) {
                drive(&env, 0.0f, 15.0f); // the policy asks for more and more
            }
            EXPECT_NEAR(car->sim_speed, speeds[s], 1e-3f);
            EXPECT_NEAR(car->accel_lat, 4.0f * divisor, 1e-3f);
            EXPECT_NEAR(car->sim_speed * car->real_yaw_rate_radps, 4.0f, 2e-3f);
            // the circle of 8 m/s^2 leaves 5 of braking beside the 4 on the road, as it does for the reference's car
            float accel_long = -5.0f, command_lat = 4.0f * divisor;
            cut_to_grip(&env, car, &accel_long, &command_lat);
            EXPECT_TRUE(accel_long == -5.0f && command_lat == 4.0f * divisor);
            // and comfort's 3 m/s^2 are the road's
            car->sim_x = start.sim_x; // back on the map
            car->sim_y = start.sim_y;
            copy_pose_to_prev(car);
            car->accel_long = car->jerk_long = car->jerk_lat = 0.0f;
            for (int over = 0; over < 2; over++) {
                car->accel_lat = (over ? 3.1f : 2.9f) * divisor;
                compute_metrics(&env, agent_idx, 0);
                EXPECT_EQ_INT((int) car->metrics_array[COMFORT_VIOLATION_IDX], over);
            }
        }
    }
    free_allocated(&env);
    return 0;
}

// The offset of the wheels: once a minute, 0.3 to 0.6 s long, within the key's angle and worth 3 m/s^2 at most; never
// without reward_randomization
static int test_steer_offset(void) {
    srand(60);
    Drive env = make_car_env(0.3f);
    env.steer_offset_random_max_rad = 0.07f;
    env.reward_randomization = 1;
    Agent *car = car_of(&env);
    const int steps = 400000;
    int starts = 0, active = 0, previous_steps = 0;
    int durations[4] = {0};
    float largest = 0.0f;
    for (int step = 0; step < steps; step++) {
        advance_steer_offset(&env, car);
        if (car->steer_offset_steps > 0) {
            active++;
            largest = fmaxf(largest, fabsf(car->steer_offset_rad));
            if (previous_steps <= 1) { // a new one starts once the one before has run out
                starts++;
                EXPECT_TRUE(car->steer_offset_steps <= 2);
                durations[car->steer_offset_steps]++;
            }
        }
        previous_steps = car->steer_offset_steps;
    }
    // once in 60 s: 2,000 in 400,000 steps of 0.3 s, with a standard deviation of 45
    EXPECT_TRUE(starts > 1700 && starts < 2300);
    EXPECT_TRUE(durations[1] > starts * 40 / 100 && durations[2] > starts * 40 / 100);
    EXPECT_EQ_INT(active, durations[1] + 2 * durations[2]);
    EXPECT_TRUE(largest <= 0.07f && largest > 0.069f);

    // its worth: 0.06 rad turn a standing steering by tan(0.06) / wheelbase at 5 m/s and by 3 m/s^2 at 20 m/s
    car->steer_offset_rad = 0.06f;
    car->steer_offset_steps = 1;
    EXPECT_NEAR(real_curvature(&env, car, 0.0f, 5.0f), tanf(0.06f) / car->wheelbase, 1e-6f);
    EXPECT_NEAR(400.0f * real_curvature(&env, car, 0.0f, 20.0f), 3.0f, 1e-3f);
    car->steer_offset_steps = 0;
    EXPECT_TRUE(real_curvature(&env, car, 0.0f, 5.0f) == 0.0f);

    env.reward_randomization = 0;
    const Rng before = env.rng_state;
    for (int step = 0; step < 1000; step++) {
        advance_steer_offset(&env, car);
        EXPECT_EQ_INT(car->steer_offset_steps, 0);
    }
    EXPECT_TRUE(memcmp(&before, &env.rng_state, sizeof before) == 0);
    free_allocated(&env);
    return 0;
}

// The told limits: a column each behind the reward coefficients, in the order braking, steering, lateral, -1 at the low
// end of the draw and 1 at the key
static int test_limit_columns(void) {
    srand(61);
    Drive env = make_car_env(0.3f);
    env.reward_conditioning = 1;
    Agent *car = car_of(&env);
    car->brake_limit_mps2 = 8.0f;
    car->steer_limit_rad = 0.85f;
    car->lateral_limit_mps2 = 4.0f;
    float obs[NUM_REWARD_COEFS + 3 + MAX_GOALS * GOAL_FEATURES];
    env.steer_limit_random_max_rad = 0.85f;
    EXPECT_EQ_INT(coefficient_obs_count(&env), NUM_REWARD_COEFS + 1);
    write_reward_target_obs(&env, car, obs, 0);
    EXPECT_NEAR(obs[NUM_REWARD_COEFS], 1.0f, 1e-6f);
    env.brake_limit_random_max_mps2 = 11.0f;
    env.lateral_limit_random_max_mps2 = 8.0f;
    EXPECT_EQ_INT(coefficient_obs_count(&env), NUM_REWARD_COEFS + 3);
    write_reward_target_obs(&env, car, obs, 0);
    EXPECT_NEAR(obs[NUM_REWARD_COEFS], 0.0f, 1e-6f);
    EXPECT_NEAR(obs[NUM_REWARD_COEFS + 1], 1.0f, 1e-6f);
    EXPECT_NEAR(obs[NUM_REWARD_COEFS + 2], -1.0f, 1e-6f);
    free_allocated(&env);
    return 0;
}

int main(void) {
    int failures = 0;
    RUN_TEST(test_without_the_keys_the_car_is_the_references);
    RUN_TEST(test_draws);
    RUN_TEST(test_a_car_that_answers_at_once_drives_the_references_path);
    RUN_TEST(test_the_car_turns_about_its_rear_axle);
    RUN_TEST(test_steer_limit);
    RUN_TEST(test_lateral_limit_and_swerve);
    RUN_TEST(test_grip_circle);
    RUN_TEST(test_lags_are_solved_exactly);
    RUN_TEST(test_lags_in_the_step);
    RUN_TEST(test_a_replay_start_drives_the_logs_path);
    RUN_TEST(test_understeer_and_the_measured_motion);
    RUN_TEST(test_an_understeering_car_reaches_its_lateral_limit);
    RUN_TEST(test_a_cosims_car_keeps_to_the_told_limit_on_the_road);
    RUN_TEST(test_steer_offset);
    RUN_TEST(test_limit_columns);
    return test_summary(failures);
}
