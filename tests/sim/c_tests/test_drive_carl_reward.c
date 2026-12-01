// The CaRL reward mode (reward_mode carl; ours, not the reference's: sim/README.md "CaRL reward mode"): the goal
// reward times the factor of the ride's soft penalties, the ride's state as the value head's own observation columns,
// the strengths as reward coefficients, and the per-episode violation shares.
#include "include/drive_fixture.h"
#include "include/test.h"

// One agent with a lane of width 3.5 m and limit 20 m/s, CaRL mode, strengths 0.5 / 0.4 / 0.3 / 0.2 / 0.5
// (lane centre, wrong way, overspeed, reverse, comfort), reward_goal 2.
static void init_carl_env(Drive *env, Agent *agent, Log *log, int *active, float *reward, float *lane_limits) {
    memset(env, 0, sizeof(*env));
    memset(log, 0, sizeof(*log));
    *agent = drive_test_agent(0.0f, 0.0f, 0.0f);
    active[0] = 0;
    reward[0] = 0.0f;
    lane_limits[0] = 20.0f;
    lane_limits[1] = 20.0f;
    env->agents = agent;
    env->active_agent_indices = active;
    env->logs = log;
    env->rewards = reward;
    env->lane_speed_limit_mps = lane_limits;
    env->active_agent_count = 1;
    env->dt = 0.1f;
    env->reward_goal = 2.0f;
    env->reward_mode = REWARD_MODE_CARL;
    env->simulation_mode = SIMULATION_MODE_GIGAFLOW;
    env->num_goals = 3;
    agent->goal_count = 3;
    agent->current_goal_idx = 1;
    agent->lane_width_m = 3.5f;
    agent->reward_coefs[REWARD_COEF_LANE_CENTER] = 0.5f;
    agent->reward_coefs[REWARD_COEF_LANE_ALIGN] = 0.4f;
    agent->reward_coefs[REWARD_COEF_OVERSPEED] = 0.3f;
    agent->reward_coefs[REWARD_COEF_REVERSE] = 0.2f;
    agent->reward_coefs[REWARD_COEF_COMFORT] = 0.5f;
    agent->reward_coefs[REWARD_COEF_GOAL_SPEED] = 3.0f;
}

// One step of the agent: speed (signed), cosine to the lane, lateral offset; metrics cleared as compute_metrics does
static float carl_step(Drive *env, Agent *agent, float speed_signed, float cos_theta, float lane_offset_m) {
    env->rewards[0] = 0.0f;
    for (int i = 0; i < NUM_METRICS; i++) agent->metrics_array[i] = 0.0f;
    agent->sim_speed_signed = speed_signed;
    agent->sim_speed = fabsf(speed_signed);
    agent->metrics_array[LANE_ANGLE_IDX] = cos_theta;
    agent->metrics_array[LANE_DIST_IDX] = lane_offset_m;
    compute_rewards(env, 0);
    return env->rewards[0];
}

static int test_carl_observation_size(void) {
    Drive env = {0};
    env.num_goals = 3;
    env.obs_slots_partners_n = 2;
    env.obs_slots_lane_kept = 5;
    env.obs_slots_boundary_kept = 7;
    env.obs_slots_traffic_controls_n = 4;
    int gigaflow = compute_observation_size(&env);
    env.reward_mode = REWARD_MODE_CARL;
    EXPECT_EQ_INT(compute_observation_size(&env), gigaflow + CARL_CRITIC_FEATURES);
    return 0;
}

// Only the goal pays, by the ride's severity-weighted shares and its comfort parts; the ride starts again after it.
static int test_carl_goal_pays_the_ride_factor(void) {
    Drive env;
    Agent agent;
    Log log;
    int active[1];
    float reward[1];
    float lane_limits[2];
    init_carl_env(&env, &agent, &log, active, reward, lane_limits);

    // 1 m clean
    EXPECT_NEAR(carl_step(&env, &agent, 10.0f, 1.0f, 0.0f), 0.0f, 0.0f);
    // 1 m half way from the grace distance to the marking (span 1.75 - 0.5), with a longitudinal comfort violation
    agent.accel_long = 4.0f;
    EXPECT_NEAR(carl_step(&env, &agent, 10.0f, 1.0f, 0.5f + 0.625f), 0.0f, 0.0f);
    agent.accel_long = 0.0f;
    // 1 m at half the full overspeed (limit 20 - 1.115 m/s)
    lane_limits[1] = 10.0f - 0.5f * CARL_OVERSPEED_FULL_MPS;
    EXPECT_NEAR(carl_step(&env, &agent, 10.0f, 1.0f, 0.0f), 0.0f, 0.0f);
    lane_limits[1] = 20.0f;
    // 1 m against the lane at cos -0.6 (no lane-centre penalty off the lane's direction)
    EXPECT_NEAR(carl_step(&env, &agent, 10.0f, -0.6f, 3.0f), 0.0f, 0.0f);
    // 0.2 m reversing
    EXPECT_NEAR(carl_step(&env, &agent, -2.0f, 1.0f, 0.0f), 0.0f, 0.0f);
    EXPECT_NEAR(agent.ride_distance_m, 4.2f, 1e-5f);
    EXPECT_NEAR(agent.ride_violation_m[CARL_LANE_CENTER], 0.5f, 1e-5f);
    EXPECT_NEAR(agent.ride_violation_m[CARL_WRONG_WAY], 0.6f, 1e-5f);
    EXPECT_NEAR(agent.ride_violation_m[CARL_OVERSPEED], 0.5f, 1e-4f);
    EXPECT_NEAR(agent.ride_violation_m[CARL_REVERSE], 0.2f, 1e-5f);
    EXPECT_EQ_INT(agent.ride_comfort_parts, 1);

    // the goal, after another clean metre
    for (int i = 0; i < NUM_METRICS; i++) agent.metrics_array[i] = 0.0f;
    env.rewards[0] = 0.0f;
    agent.sim_speed_signed = 10.0f;
    agent.sim_speed = 10.0f;
    agent.metrics_array[LANE_ANGLE_IDX] = 1.0f;
    agent.metrics_array[REACHED_GOAL_IDX] = 1.0f;
    compute_rewards(&env, 0);
    const float distance = 5.2f;
    const float expected = 2.0f * (1.0f - 0.5f * 0.5f / distance) * (1.0f - 0.4f * 0.6f / distance)
        * (1.0f - 0.3f * 0.5f / distance) * (1.0f - 0.2f * 0.2f / distance) * (1.0f - 0.5f / 3.0f);
    EXPECT_NEAR(env.rewards[0], expected, 1e-4f);
    EXPECT_NEAR(log.reward_goal, expected, 1e-4f);
    EXPECT_NEAR(log.episode_return, expected, 1e-4f);
    EXPECT_NEAR(agent.ride_distance_m, 0.0f, 0.0f);
    EXPECT_EQ_INT(agent.ride_comfort_parts, 0);
    // the episode keeps the distances for its shares
    EXPECT_NEAR(log.carl_distance, 5.2f, 1e-5f);
    EXPECT_NEAR(log.carl_share[CARL_WRONG_WAY], 0.6f, 1e-5f);
    return 0;
}

// The worst ride still pays the product of (1 - strength); a clean one pays all of reward_goal.
static int test_carl_factor_bounds(void) {
    Drive env;
    Agent agent;
    Log log;
    int active[1];
    float reward[1];
    float lane_limits[2];
    init_carl_env(&env, &agent, &log, active, reward, lane_limits);
    agent.ride_distance_m = 10.0f;
    for (int k = 0; k < CARL_STATE_PENALTIES; k++) agent.ride_violation_m[k] = 10.0f;
    agent.ride_comfort_parts = 7;
    EXPECT_NEAR(carl_ride_factor(&env, &agent), 0.5f * 0.6f * 0.7f * 0.8f * 0.5f, 1e-6f);
    reset_carl_ride(&agent);
    EXPECT_NEAR(carl_ride_factor(&env, &agent), 1.0f, 0.0f);
    return 0;
}

// Hard infractions log as in GigaFlow mode; carl_terminal_penalty only at a collision or a red light. Without
// carl_gigaflow_penalties the coefficients of GigaFlow's penalties are not read.
static int test_carl_terminal_penalty(void) {
    Drive env;
    Agent agent;
    Log log;
    int active[1];
    float reward[1];
    float lane_limits[2];
    Agent partner = drive_test_agent(5.0f, 0.0f, 0.0f);
    Agent agents[2];
    const int metric[4] = {COLLISION_IDX, OFFROAD_IDX, RED_LIGHT_IDX, STOP_SIGN_IDX};
    const float expected[4] = {-0.25f, 0.0f, -0.25f, 0.0f};
    for (int c = 0; c < 4; c++) {
        init_carl_env(&env, &agent, &log, active, reward, lane_limits);
        agents[0] = agent;
        agents[1] = partner;
        agents[0].first_collision_partner_idx = 1;
        agents[0].reward_coefs[REWARD_COEF_COLLISION] = 2.0f;
        agents[0].reward_coefs[REWARD_COEF_OFFROAD] = 1.5f;
        agents[0].reward_coefs[REWARD_COEF_STOP_LINE] = 0.5f;
        env.agents = agents;
        env.carl_terminal_penalty = 0.25f;
        agents[0].metrics_array[metric[c]] = 1.0f;
        compute_rewards(&env, 0);
        EXPECT_NEAR(env.rewards[0], expected[c], 1e-6f);
    }
    EXPECT_NEAR(log.stop_sign_violation_rate, 1.0f, 0.0f);
    return 0;
}

// carl_gigaflow_penalties: compute_rewards_gigaflow's penalty at each of the four hard infractions (at a collision
// 0.1 more per m/s of speed), added to carl_terminal_penalty at a collision or a red light, and logged in the
// infraction's reward component.
static int test_carl_gigaflow_penalties(void) {
    Drive env;
    Agent agent;
    Log log;
    int active[1];
    float reward[1];
    float lane_limits[2];
    Agent partner = drive_test_agent(5.0f, 0.0f, 0.0f);
    Agent agents[2];
    const int metric[4] = {COLLISION_IDX, OFFROAD_IDX, RED_LIGHT_IDX, STOP_SIGN_IDX};
    const float expected[4] = {-(0.25f + (2.0f + 0.1f * 8.0f)), -1.5f, -(0.25f + 0.5f), -0.5f};
    for (int c = 0; c < 4; c++) {
        init_carl_env(&env, &agent, &log, active, reward, lane_limits);
        agents[0] = agent;
        agents[1] = partner;
        agents[0].first_collision_partner_idx = 1;
        agents[0].sim_speed = 8.0f;
        agents[0].sim_speed_signed = 8.0f;
        agents[0].reward_coefs[REWARD_COEF_COLLISION] = 2.0f;
        agents[0].reward_coefs[REWARD_COEF_OFFROAD] = 1.5f;
        agents[0].reward_coefs[REWARD_COEF_STOP_LINE] = 0.5f;
        env.agents = agents;
        env.carl_terminal_penalty = 0.25f;
        env.carl_gigaflow_penalties = 1;
        agents[0].metrics_array[metric[c]] = 1.0f;
        compute_rewards(&env, 0);
        EXPECT_NEAR(env.rewards[0], expected[c], 1e-6f);
        const float logged[4] = {log.reward_collision, log.reward_offroad, log.reward_red_light, log.reward_stop_sign};
        EXPECT_NEAR(logged[c], expected[c], 1e-6f);
        EXPECT_NEAR(log.episode_return, expected[c], 1e-6f);
    }
    return 0;
}

// The last waypoint of a set reached too fast pays nothing, and the ride starts again.
static int test_carl_final_goal_too_fast(void) {
    Drive env;
    Agent agent;
    Log log;
    int active[1];
    float reward[1];
    float lane_limits[2];
    init_carl_env(&env, &agent, &log, active, reward, lane_limits);
    agent.current_goal_idx = agent.goal_count;
    agent.metrics_array[REACHED_GOAL_IDX] = 1.0f;
    agent.sim_speed = 10.0f;
    agent.sim_speed_signed = 10.0f;
    agent.metrics_array[LANE_ANGLE_IDX] = 1.0f;
    compute_rewards(&env, 0);
    EXPECT_NEAR(env.rewards[0], 0.0f, 0.0f);
    EXPECT_NEAR(agent.ride_distance_m, 0.0f, 0.0f);
    return 0;
}

// The optional velocity term: GigaFlow's, times the ride's factor; nothing when standing or when off.
static int test_carl_velocity_term(void) {
    Drive env;
    Agent agent;
    Log log;
    int active[1];
    float reward[1];
    float lane_limits[2];
    init_carl_env(&env, &agent, &log, active, reward, lane_limits);
    EXPECT_NEAR(carl_step(&env, &agent, 10.0f, 1.0f, 0.0f), 0.0f, 0.0f);  // off: coefficient 0
    agent.reward_coefs[REWARD_COEF_VELOCITY] = 0.0025f;
    agent.ride_comfort_parts = 1;  // factor 1 - 0.5 / 3
    for (int i = 0; i < NUM_METRICS; i++) agent.metrics_array[i] = 0.0f;
    env.rewards[0] = 0.0f;
    agent.metrics_array[LANE_ANGLE_IDX] = 1.0f;
    agent.metrics_array[VELOCITY_PROGRESS_IDX] = 1.0f;
    compute_rewards(&env, 0);
    EXPECT_NEAR(env.rewards[0], 0.0025f * 0.1f * (1.0f - 0.5f / 3.0f), 1e-8f);
    EXPECT_NEAR(carl_step(&env, &agent, 0.0f, 1.0f, 0.0f), 0.0f, 0.0f);  // standing: no velocity progress
    return 0;
}

// The value head's columns hold the ride's state; GigaFlow mode writes none.
static int test_carl_critic_obs(void) {
    Drive env;
    Agent agent;
    Log log;
    int active[1];
    float reward[1];
    float lane_limits[2];
    float obs[CARL_CRITIC_FEATURES + 1];
    init_carl_env(&env, &agent, &log, active, reward, lane_limits);
    agent.ride_distance_m = 50.0f;
    agent.ride_violation_m[CARL_LANE_CENTER] = 5.0f;
    agent.ride_violation_m[CARL_WRONG_WAY] = 10.0f;
    agent.ride_violation_m[CARL_OVERSPEED] = 25.0f;
    agent.ride_violation_m[CARL_REVERSE] = 50.0f;
    agent.ride_comfort_parts = 4;
    EXPECT_EQ_INT(write_carl_critic_obs(&env, &agent, obs, 1), 1 + CARL_CRITIC_FEATURES);
    EXPECT_NEAR(obs[1], 0.5f, 0.0f);
    EXPECT_NEAR(obs[2], 0.1f, 1e-7f);
    EXPECT_NEAR(obs[3], 0.2f, 1e-7f);
    EXPECT_NEAR(obs[4], 0.5f, 1e-7f);
    EXPECT_NEAR(obs[5], 1.0f, 0.0f);
    EXPECT_NEAR(obs[6], 0.0f, 0.0f);
    EXPECT_NEAR(obs[7], 0.0f, 0.0f);
    EXPECT_NEAR(obs[8], 1.0f, 0.0f);
    EXPECT_NEAR(obs[9], carl_ride_factor(&env, &agent), 0.0f);
    agent.ride_distance_m = 1e6f;
    write_carl_critic_obs(&env, &agent, obs, 0);
    EXPECT_NEAR(obs[0], CARL_RIDE_DISTANCE_INPUT_MAX, 0.0f);
    env.reward_mode = REWARD_MODE_GIGAFLOW;
    EXPECT_EQ_INT(write_carl_critic_obs(&env, &agent, obs, 3), 3);
    return 0;
}

// carl_share_length_m: wrong way and overspeed count their metres against the fixed length (at most 1) on any ride,
// lane centre and reverse against the ride's distance as before; the value head's columns hold the same shares, and
// the episode's logged shares stay shares of the distance. The user's example (2026-11-30): a metre of full
// wrong-way driving at strength 0.9 costs 0.9 / 30 = 3 % of the goal, and the factor never falls below 1 - 0.9.
static int test_carl_share_length(void) {
    Drive env;
    Agent agent;
    Log log;
    int active[1];
    float reward[1];
    float lane_limits[2];
    float obs[CARL_CRITIC_FEATURES];
    init_carl_env(&env, &agent, &log, active, reward, lane_limits);
    agent.reward_coefs[REWARD_COEF_LANE_ALIGN] = 0.9f;
    agent.ride_distance_m = 100.0f;
    agent.ride_violation_m[CARL_WRONG_WAY] = 1.0f;
    EXPECT_NEAR(carl_ride_factor(&env, &agent), 1.0f - 0.9f / 100.0f, 1e-6f);  // 0: over the ride's distance
    env.carl_share_length_m = 30.0f;
    EXPECT_NEAR(carl_ride_factor(&env, &agent), 1.0f - 0.9f / 30.0f, 1e-6f);
    agent.ride_distance_m = 5.0f;  // the same metre on a short ride costs the same
    EXPECT_NEAR(carl_ride_share(&env, &agent, CARL_WRONG_WAY), 1.0f / 30.0f, 1e-7f);
    agent.ride_distance_m = 100.0f;
    agent.ride_violation_m[CARL_WRONG_WAY] = 45.0f;
    EXPECT_NEAR(carl_ride_share(&env, &agent, CARL_WRONG_WAY), 1.0f, 0.0f);
    EXPECT_NEAR(carl_ride_factor(&env, &agent), 1.0f - 0.9f, 1e-6f);

    // overspeed (strength 0.3) counts over the fixed length too, lane centre (0.5) and reverse (0.2) over the ride
    agent.ride_violation_m[CARL_WRONG_WAY] = 0.0f;
    agent.ride_violation_m[CARL_OVERSPEED] = 15.0f;
    agent.ride_violation_m[CARL_LANE_CENTER] = 10.0f;
    agent.ride_violation_m[CARL_REVERSE] = 20.0f;
    EXPECT_NEAR(carl_ride_share(&env, &agent, CARL_OVERSPEED), 0.5f, 1e-7f);
    EXPECT_NEAR(carl_ride_share(&env, &agent, CARL_LANE_CENTER), 0.1f, 1e-7f);
    EXPECT_NEAR(carl_ride_share(&env, &agent, CARL_REVERSE), 0.2f, 1e-7f);
    const float factor = (1.0f - 0.5f * 0.1f) * (1.0f - 0.3f * 0.5f) * (1.0f - 0.2f * 0.2f);
    EXPECT_NEAR(carl_ride_factor(&env, &agent), factor, 1e-6f);
    EXPECT_EQ_INT(write_carl_critic_obs(&env, &agent, obs, 0), CARL_CRITIC_FEATURES);
    EXPECT_NEAR(obs[1 + CARL_LANE_CENTER], 0.1f, 1e-7f);
    EXPECT_NEAR(obs[1 + CARL_WRONG_WAY], 0.0f, 0.0f);
    EXPECT_NEAR(obs[1 + CARL_OVERSPEED], 0.5f, 1e-7f);
    EXPECT_NEAR(obs[1 + CARL_REVERSE], 0.2f, 1e-7f);
    EXPECT_NEAR(obs[CARL_CRITIC_FEATURES - 1], factor, 1e-6f);

    // a ride through compute_rewards: 1 m clean, 1 m against the lane (cos -1), the goal after another clean metre;
    // over the ride's 3 m the goal would pay 2 x (1 - 0.9 / 3)
    reset_carl_ride(&agent);
    EXPECT_NEAR(carl_step(&env, &agent, 10.0f, 1.0f, 0.0f), 0.0f, 0.0f);
    EXPECT_NEAR(carl_step(&env, &agent, 10.0f, -1.0f, 0.0f), 0.0f, 0.0f);
    for (int i = 0; i < NUM_METRICS; i++) agent.metrics_array[i] = 0.0f;
    env.rewards[0] = 0.0f;
    agent.metrics_array[LANE_ANGLE_IDX] = 1.0f;
    agent.metrics_array[REACHED_GOAL_IDX] = 1.0f;
    compute_rewards(&env, 0);
    EXPECT_NEAR(env.rewards[0], 2.0f * (1.0f - 0.9f / 30.0f), 1e-5f);
    EXPECT_NEAR(log.carl_distance, 3.0f, 1e-5f);
    EXPECT_NEAR(log.carl_share[CARL_WRONG_WAY], 1.0f, 1e-5f);
    return 0;
}

// The strengths are reward coefficients: drawn from [0, strength] with reward_randomization, the strengths without
// it; GigaFlow's other terms' coefficients are 0; the observation maps [0, strength] to [-1, 1].
static int test_carl_reward_coefs(void) {
    Drive env = {0};
    Agent agent = {0};
    env.reward_mode = REWARD_MODE_CARL;
    env.reward_randomization = 1;
    env.reward_conditioning = 1;
    env.carl_strength[CARL_LANE_CENTER] = 0.5f;
    env.carl_strength[CARL_WRONG_WAY] = 0.4f;
    env.carl_strength[CARL_OVERSPEED] = 0.3f;
    env.carl_strength[CARL_REVERSE] = 0.2f;
    env.carl_comfort_strength = 0.1f;
    env.carl_velocity_reward = 0.0025f;
    env.goal_speed = 3.0f;
    env.conditioning_speed_scale = 1.5f;
    env.max_speed_mps = 20.0f;
    env.base_max_speed_mps = 20.0f;
    rng_seed(&env.rng_state, 7);
    for (int draw = 0; draw < 200; draw++) {
        generate_reward_coefs(&env, &agent);
        for (int k = 0; k < CARL_STATE_PENALTIES; k++) {
            float strength = agent.reward_coefs[CARL_STATE_COEF[k]];
            EXPECT_TRUE(strength >= 0.0f && strength <= env.carl_strength[k]);
        }
        EXPECT_TRUE(agent.reward_coefs[REWARD_COEF_COMFORT] >= 0.0f && agent.reward_coefs[REWARD_COEF_COMFORT] <= 0.1f);
        EXPECT_NEAR(agent.reward_coefs[REWARD_COEF_COLLISION], 0.0f, 0.0f);
        EXPECT_NEAR(agent.reward_coefs[REWARD_COEF_OFFROAD], 0.0f, 0.0f);
        EXPECT_NEAR(agent.reward_coefs[REWARD_COEF_STOP_LINE], 0.0f, 0.0f);
        EXPECT_NEAR(agent.reward_coefs[REWARD_COEF_VEL_ALIGN], 0.0f, 0.0f);
        EXPECT_NEAR(agent.reward_coefs[REWARD_COEF_TIMESTEP], 0.0f, 0.0f);
        EXPECT_NEAR(agent.reward_coefs[REWARD_COEF_VELOCITY], 0.0025f, 0.0f);
        EXPECT_NEAR(agent.reward_coefs[REWARD_COEF_GOAL_SPEED], 3.0f, 0.0f);
    }
    env.reward_randomization = 0;
    generate_reward_coefs(&env, &agent);
    for (int k = 0; k < CARL_STATE_PENALTIES; k++) {
        EXPECT_NEAR(agent.reward_coefs[CARL_STATE_COEF[k]], env.carl_strength[k], 0.0f);
    }
    EXPECT_NEAR(agent.reward_coefs[REWARD_COEF_COMFORT], 0.1f, 0.0f);

    // the observation: a strength at its maximum reads +1, half of it 0
    float obs[NUM_REWARD_COEFS + 64];
    agent.reward_coefs[REWARD_COEF_OVERSPEED] = 0.15f;
    write_reward_target_obs(&env, &agent, obs, 0);
    EXPECT_NEAR(obs[REWARD_COEF_LANE_CENTER], 1.0f, 1e-6f);
    EXPECT_NEAR(obs[REWARD_COEF_OVERSPEED], 0.0f, 1e-6f);
    EXPECT_NEAR(obs[REWARD_COEF_COMFORT], 1.0f, 1e-6f);
    return 0;
}

// carl_gigaflow_penalties keeps GigaFlow's collision, off-road and stop-line coefficients: its draws over
// REWARD_BOUNDS with reward_randomization, from the same random stream as without the switch (every other
// coefficient equal, the generator in the same state), and the reward_* values without it (evaluation); the
// observation maps them over GigaFlow's ranges as in GigaFlow mode.
static int test_carl_gigaflow_penalty_coefs(void) {
    static const int penalty_coefs[3] = {REWARD_COEF_COLLISION, REWARD_COEF_OFFROAD, REWARD_COEF_STOP_LINE};
    Drive env = {0};
    env.reward_mode = REWARD_MODE_CARL;
    env.reward_randomization = 1;
    env.reward_conditioning = 1;
    for (int k = 0; k < CARL_STATE_PENALTIES; k++) env.carl_strength[k] = 0.9f;
    env.carl_comfort_strength = 0.5f;
    env.goal_speed = 3.0f;
    env.conditioning_speed_scale = 1.5f;
    env.max_speed_mps = 20.0f;
    env.base_max_speed_mps = 20.0f;
    float low[3] = {1e9f, 1e9f, 1e9f};
    float high[3] = {-1e9f, -1e9f, -1e9f};
    for (int draw = 0; draw < 400; draw++) {
        Agent off = {0};
        Agent on = {0};
        rng_seed(&env.rng_state, 1000 + (uint64_t) draw);
        env.carl_gigaflow_penalties = 0;
        generate_reward_coefs(&env, &off);
        Rng after_off = env.rng_state;
        rng_seed(&env.rng_state, 1000 + (uint64_t) draw);
        env.carl_gigaflow_penalties = 1;
        generate_reward_coefs(&env, &on);
        EXPECT_TRUE(memcmp(&after_off, &env.rng_state, sizeof(Rng)) == 0);
        for (int c = 0; c < NUM_REWARD_COEFS; c++) {
            int p = c == REWARD_COEF_COLLISION ? 0 : c == REWARD_COEF_OFFROAD ? 1 : c == REWARD_COEF_STOP_LINE ? 2 : -1;
            if (p < 0) {
                EXPECT_NEAR(on.reward_coefs[c], off.reward_coefs[c], 0.0f);
                continue;
            }
            EXPECT_NEAR(off.reward_coefs[c], 0.0f, 0.0f);
            EXPECT_TRUE(on.reward_coefs[c] >= REWARD_BOUNDS[c].min_val && on.reward_coefs[c] <= REWARD_BOUNDS[c].max_val);
            low[p] = fminf(low[p], on.reward_coefs[c]);
            high[p] = fmaxf(high[p], on.reward_coefs[c]);
        }
    }
    // the draws cover their ranges (seeded, so fixed; uniform draws would miss the outer 2 % of a side with
    // probability 0.98^400 = 3e-4)
    for (int p = 0; p < 3; p++) {
        const RewardBound bound = REWARD_BOUNDS[penalty_coefs[p]];
        EXPECT_TRUE(low[p] < bound.min_val + 0.02f * (bound.max_val - bound.min_val));
        EXPECT_TRUE(high[p] > bound.max_val - 0.02f * (bound.max_val - bound.min_val));
    }

    // evaluation: the configured values, which the observation shows over GigaFlow's ranges
    Agent agent = {0};
    env.reward_randomization = 0;
    env.reward_collision = 3.0f;
    env.reward_offroad = 1.5f;
    env.reward_stop_line = 1.0f;
    generate_reward_coefs(&env, &agent);
    EXPECT_NEAR(agent.reward_coefs[REWARD_COEF_COLLISION], 3.0f, 0.0f);
    EXPECT_NEAR(agent.reward_coefs[REWARD_COEF_OFFROAD], 1.5f, 0.0f);
    EXPECT_NEAR(agent.reward_coefs[REWARD_COEF_STOP_LINE], 1.0f, 0.0f);
    float obs[NUM_REWARD_COEFS + 64];
    write_reward_target_obs(&env, &agent, obs, 0);
    EXPECT_NEAR(obs[REWARD_COEF_COLLISION], 1.0f, 1e-6f);
    EXPECT_NEAR(obs[REWARD_COEF_OFFROAD], 0.0f, 1e-6f);
    EXPECT_NEAR(obs[REWARD_COEF_STOP_LINE], 1.0f, 1e-6f);
    env.carl_gigaflow_penalties = 0;
    generate_reward_coefs(&env, &agent);
    write_reward_target_obs(&env, &agent, obs, 0);
    EXPECT_NEAR(obs[REWARD_COEF_COLLISION], -1.0f, 1e-6f);
    EXPECT_NEAR(obs[REWARD_COEF_STOP_LINE], -1.0f, 1e-6f);
    return 0;
}

// The episode's share per state penalty: the mean over agents of each agent's share of its distance.
static int test_carl_episode_shares(void) {
    Drive env = {0};
    Agent agents[2] = {drive_test_agent(0.0f, 0.0f, 0.0f), drive_test_agent(10.0f, 0.0f, 0.0f)};
    Log logs[2];
    int active[2] = {0, 1};
    memset(logs, 0, sizeof logs);
    env.reward_mode = REWARD_MODE_CARL;
    env.agents = agents;
    env.active_agent_indices = active;
    env.logs = logs;
    env.active_agent_count = 2;
    env.timestep = 10;
    env.dt = 0.1f;
    logs[0].carl_distance = 10.0f;
    logs[0].carl_share[CARL_OVERSPEED] = 5.0f;
    logs[1].carl_distance = 0.0f;  // never moved: no share
    logs[1].carl_share[CARL_OVERSPEED] = 0.0f;
    add_log(&env);
    EXPECT_NEAR(env.log.n, 2.0f, 0.0f);
    EXPECT_NEAR(env.log.carl_share[CARL_OVERSPEED], 0.5f, 1e-6f);
    EXPECT_NEAR(env.log.carl_share[CARL_LANE_CENTER], 0.0f, 0.0f);
    return 0;
}

// A real map stepped in CaRL mode: rows carry the value head's columns, rewards are goal payouts (>= 0 with no
// terminal penalty), and every factor stays in [0, 1].
static int test_carl_env_steps(void) {
    srand(5);
    Drive env = drive_test_env_config(drive_carla_map(), SIMULATION_MODE_GIGAFLOW, 8, 0);
    env.reward_mode = REWARD_MODE_CARL;
    env.carl_strength[CARL_LANE_CENTER] = 0.5f;
    env.carl_strength[CARL_WRONG_WAY] = 0.5f;
    env.carl_strength[CARL_OVERSPEED] = 0.5f;
    env.carl_strength[CARL_REVERSE] = 0.5f;
    env.carl_comfort_strength = 0.5f;
    allocate(&env);
    c_reset(&env);
    const int obs_per_agent = compute_observation_size(&env);
    for (int step = 0; step < 60; step++) {
        for (int i = 0; i < env.active_agent_count; i++) {
            env.actions[2 * i] = (step % 7 < 4) ? 1.0f : -1.0f;
            env.actions[2 * i + 1] = (step % 5 == 0) ? 0.5f : 0.0f;
        }
        c_step(&env);
        for (int i = 0; i < env.active_agent_count; i++) {
            EXPECT_TRUE(env.rewards[i] >= 0.0f);
            const float *critic = &env.observations[i * obs_per_agent + obs_per_agent - CARL_CRITIC_FEATURES];
            EXPECT_TRUE(critic[0] >= 0.0f && critic[0] <= CARL_RIDE_DISTANCE_INPUT_MAX);
            for (int k = 1; k < CARL_CRITIC_FEATURES; k++) EXPECT_TRUE(critic[k] >= 0.0f && critic[k] <= 1.0f);
        }
    }
    free_allocated(&env);
    return 0;
}

int main(void) {
    int failures = 0;
    RUN_TEST(test_carl_observation_size);
    RUN_TEST(test_carl_goal_pays_the_ride_factor);
    RUN_TEST(test_carl_factor_bounds);
    RUN_TEST(test_carl_terminal_penalty);
    RUN_TEST(test_carl_gigaflow_penalties);
    RUN_TEST(test_carl_final_goal_too_fast);
    RUN_TEST(test_carl_velocity_term);
    RUN_TEST(test_carl_critic_obs);
    RUN_TEST(test_carl_share_length);
    RUN_TEST(test_carl_reward_coefs);
    RUN_TEST(test_carl_gigaflow_penalty_coefs);
    RUN_TEST(test_carl_episode_shares);
    RUN_TEST(test_carl_env_steps);
    return test_summary(failures);
}
