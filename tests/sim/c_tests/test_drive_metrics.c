#include "include/drive_fixture.h"
#include "include/test.h"

// Town03 stop sign 43: eastbound stop line at x 101.6 m, y in [-68.3, -64.9] m, controlling lane 117.
static const char *TOWN03_MAP = SPC_REPO_ROOT "/maps/carla/opendrive__Town03.bin";
static const float TOWN03_STOP_SIGN_LANE_Y = -66.6f;
static const float TOWN03_STOP_SIGN_LANE_Z = -0.77f;
static const int TOWN03_STOP_SIGN_IDX = 43;

static void drive_test_drive_east(Agent *agent, float prev_x, float x, float speed) {
    agent->sim_x = prev_x;
    agent->sim_y = TOWN03_STOP_SIGN_LANE_Y;
    agent->sim_z = TOWN03_STOP_SIGN_LANE_Z;
    agent->sim_heading = 0.0f;
    agent->cos_heading = 1.0f;
    agent->sin_heading = 0.0f;
    copy_pose_to_prev(agent);
    agent->sim_x = x;
    agent->sim_speed = speed;
    agent->sim_speed_signed = speed;
}

static int test_metric_offroad_outside_grid(void) {
    srand(5);
    Drive env = drive_test_make_env(drive_carla_map(), SIMULATION_MODE_GIGAFLOW, 2, 0);
    int agent_idx = env.active_agent_indices[0];
    Agent *agent = &env.agents[agent_idx];
    agent->sim_x = env.grid_map->top_left_x - 1000.0f;
    agent->sim_y = env.grid_map->top_left_y + 1000.0f;
    copy_pose_to_prev(agent);

    compute_metrics(&env, agent_idx, 0);

    EXPECT_NEAR(agent->metrics_array[OFFROAD_IDX], 1.0f, 1e-5f);
    EXPECT_NEAR(agent->metrics_array[COLLISION_IDX], 0.0f, 1e-5f);
    EXPECT_NEAR(agent->metrics_array[RED_LIGHT_IDX], 0.0f, 1e-5f);

    free_allocated(&env);
    return 0;
}

static int test_metric_overspeed_flag_fires_above_the_lane_limit(void) {
    srand(5);
    Drive env = drive_test_make_env(drive_carla_map(), SIMULATION_MODE_GIGAFLOW, 2, 0);
    int agent_idx = env.active_agent_indices[0];
    Agent *agent = &env.agents[agent_idx];
    compute_metrics(&env, agent_idx, 0);
    float limit = agent->current_lane_idx != -1 ? env.lane_speed_limit_mps[agent->current_lane_idx]
                                                : UNKNOWN_LANE_SPEED_LIMIT_MPS;
    agent->sim_speed = limit + 1.0f;
    compute_metrics(&env, agent_idx, 0);
    EXPECT_NEAR(agent->metrics_array[SPEED_LIMIT_IDX], 1.0f, 1e-6f);

    agent->sim_speed = limit - 0.5f;
    compute_metrics(&env, agent_idx, 0);
    EXPECT_NEAR(agent->metrics_array[SPEED_LIMIT_IDX], 0.0f, 1e-6f);
    free_allocated(&env);
    return 0;
}

static int test_metric_invalid_position_resets(void) {
    Drive env = {0};
    Agent agent = drive_test_agent(0.0f, 0.0f, 0.0f);
    Log log = {0};
    env.agents = &agent;
    env.logs = &log;
    agent.sim_x = INVALID_POSITION;
    agent.metrics_array[COLLISION_IDX] = 1.0f;
    agent.metrics_array[OFFROAD_IDX] = 1.0f;

    compute_metrics(&env, 0, 0);

    EXPECT_NEAR(agent.metrics_array[COLLISION_IDX], 0.0f, 1e-6f);
    EXPECT_NEAR(agent.metrics_array[OFFROAD_IDX], 0.0f, 1e-6f);
    EXPECT_NEAR(agent.metrics_array[RED_LIGHT_IDX], 0.0f, 1e-6f);
    return 0;
}

static int test_metric_on_road_lane_alignment(void) {
    srand(7);
    Drive env = drive_test_make_env(drive_carla_map(), SIMULATION_MODE_GIGAFLOW, 1, 0);
    int agent_idx = env.active_agent_indices[0];
    Agent *agent = &env.agents[agent_idx];

    compute_metrics(&env, agent_idx, 0);

    EXPECT_TRUE(agent->current_lane_idx != -1);
    EXPECT_TRUE(agent->metrics_array[LANE_ANGLE_IDX] >= -1.0f && agent->metrics_array[LANE_ANGLE_IDX] <= 1.0f);
    EXPECT_NEAR(agent->metrics_array[OFFROAD_IDX], 0.0f, 1e-5f);

    free_allocated(&env);
    return 0;
}

static void place_agent_on_goal(Agent *agent, int goal_idx, float goal_speed, float sim_speed) {
    agent->current_goal_idx = goal_idx;
    agent->list_goal_x[goal_idx] = agent->sim_x;
    agent->list_goal_y[goal_idx] = agent->sim_y;
    agent->list_goal_z[goal_idx] = agent->sim_z;
    agent->current_goal_x = agent->sim_x;
    agent->current_goal_y = agent->sim_y;
    agent->current_goal_z = agent->sim_z;
    agent->reward_coefs[REWARD_COEF_GOAL_RADIUS] = 5.0f;
    agent->reward_coefs[REWARD_COEF_GOAL_SPEED] = goal_speed;
    agent->sim_speed = sim_speed;
    copy_pose_to_prev(agent);
}

static int test_metric_final_goal_requires_speed(void) {
    srand(11);
    Drive env = drive_test_make_env(drive_carla_map(), SIMULATION_MODE_GIGAFLOW, 1, 0);
    int agent_idx = env.active_agent_indices[0];
    Agent *agent = &env.agents[agent_idx];
    EXPECT_TRUE(agent->goal_count >= 2);
    int final_idx = agent->goal_count - 1;

    // Paper semantics: final goal is not consumed while faster than goal speed.
    env.goal_reach_requires_speed = 1;
    place_agent_on_goal(agent, final_idx, 3.0f, 10.0f);
    compute_metrics(&env, agent_idx, 0);
    EXPECT_NEAR(agent->metrics_array[REACHED_GOAL_IDX], 0.0f, 1e-6f);
    EXPECT_EQ_INT(agent->current_goal_idx, final_idx);

    // Below goal speed the same final goal is consumed.
    place_agent_on_goal(agent, final_idx, 3.0f, 1.0f);
    compute_metrics(&env, agent_idx, 0);
    EXPECT_NEAR(agent->metrics_array[REACHED_GOAL_IDX], 1.0f, 1e-6f);
    EXPECT_EQ_INT(agent->current_goal_idx, agent->goal_count);

    // Intermediate waypoints are consumed at any speed.
    place_agent_on_goal(agent, 0, 3.0f, 10.0f);
    compute_metrics(&env, agent_idx, 0);
    EXPECT_NEAR(agent->metrics_array[REACHED_GOAL_IDX], 1.0f, 1e-6f);
    EXPECT_EQ_INT(agent->current_goal_idx, 1);

    // Legacy semantics: final goal is consumed on entry regardless of speed.
    env.goal_reach_requires_speed = 0;
    place_agent_on_goal(agent, final_idx, 3.0f, 10.0f);
    compute_metrics(&env, agent_idx, 0);
    EXPECT_NEAR(agent->metrics_array[REACHED_GOAL_IDX], 1.0f, 1e-6f);
    EXPECT_EQ_INT(agent->current_goal_idx, agent->goal_count);

    free_allocated(&env);
    return 0;
}

// Parking goals: the last goal of a set counts at any speed, or, as a parking goal, only for a standing agent. Neither goal_speed
// nor goal_reach_requires_speed is read, and the goals before the last one count at any speed as ever.
static int test_metric_parking_goals(void) {
    srand(11);
    Drive env = drive_test_make_env(drive_carla_map(), SIMULATION_MODE_GIGAFLOW, 1, 0);
    int agent_idx = env.active_agent_indices[0];
    Agent *agent = &env.agents[agent_idx];
    EXPECT_TRUE(agent->goal_count >= 2);
    int final_idx = agent->goal_count - 1;
    const struct {
        int goal_idx;
        float goal_speed, sim_speed;
        int reached;
    } cases[] = {
        {final_idx, 20.0f, 35.0f, 1}, {final_idx, 20.0f, 0.0f, 1},  {final_idx, 0.0f, 35.0f, 0}, {final_idx, 0.0f, 0.2f, 0},
        {final_idx, 0.0f, 0.19f, 1},  {final_idx, 0.0f, 0.0f, 1},   {0, 0.0f, 35.0f, 1},         {0, 20.0f, 35.0f, 1},
    };
    env.parking_goals = 1;
    for (int requires_speed = 0; requires_speed < 2; requires_speed++) {
        env.goal_reach_requires_speed = requires_speed;
        for (size_t c = 0; c < sizeof(cases) / sizeof(cases[0]); c++) {
            place_agent_on_goal(agent, cases[c].goal_idx, cases[c].goal_speed, cases[c].sim_speed);
            compute_metrics(&env, agent_idx, 0);
            EXPECT_NEAR(agent->metrics_array[REACHED_GOAL_IDX], (float) cases[c].reached, 1e-6f);
            EXPECT_EQ_INT(agent->current_goal_idx, cases[c].goal_idx + cases[c].reached);
        }
    }
    free_allocated(&env);
    return 0;
}

static void overlap_agent_with(Drive *env, int agent_idx, int target_idx) {
    Agent *agent = &env->agents[agent_idx];
    Agent *target = &env->agents[target_idx];
    agent->sim_x = target->sim_x;
    agent->sim_y = target->sim_y;
    agent->sim_z = target->sim_z;
    agent->sim_heading = target->sim_heading;
    agent->cos_heading = target->cos_heading;
    agent->sin_heading = target->sin_heading;
    copy_pose_to_prev(agent);
}

static int test_metric_stop_sign_infraction_can_be_disabled(void) {
    for (int disabled = 0; disabled < 2; disabled++) {
        srand(5);
        Drive env = drive_test_make_env(TOWN03_MAP, SIMULATION_MODE_GIGAFLOW, 1, 0);
        env.stop_signs_enabled = 1;
        env.stop_sign_behavior = INFRACTION_BEHAVIOR_STOP;
        env.disable_stop_sign_infractions = disabled;
        int agent_idx = env.active_agent_indices[0];
        Agent *agent = &env.agents[agent_idx];

        drive_test_drive_east(agent, 96.0f, 96.8f, 8.0f);
        compute_metrics(&env, agent_idx, 0);
        EXPECT_EQ_INT(agent->stop_sign_target_idx, TOWN03_STOP_SIGN_IDX);

        drive_test_drive_east(agent, 101.2f, 102.0f, 8.0f);
        compute_metrics(&env, agent_idx, 0);
        EXPECT_NEAR(agent->metrics_array[OFFROAD_IDX], 0.0f, 1e-6f);
        EXPECT_NEAR(agent->metrics_array[COLLISION_IDX], 0.0f, 1e-6f);
        EXPECT_NEAR(agent->metrics_array[STOP_SIGN_IDX], disabled ? 0.0f : 1.0f, 1e-6f);
        EXPECT_EQ_INT(agent->stopped, disabled ? 0 : 1);
        // the state machine still ran: the run sign is parked in last_failed either way
        EXPECT_EQ_INT(agent->stop_sign_last_failed_idx, TOWN03_STOP_SIGN_IDX);
        EXPECT_EQ_INT(agent->stop_sign_target_idx, -1);
        free_allocated(&env);
    }
    return 0;
}

static int test_metric_mutual_collision_counts_one_infraction(void) {
    srand(13);
    Drive env = drive_test_make_env(drive_carla_map(), SIMULATION_MODE_GIGAFLOW, 2, 0);
    EXPECT_EQ_INT(env.active_agent_count, 2);
    int first_idx = env.active_agent_indices[0];
    int second_idx = env.active_agent_indices[1];
    overlap_agent_with(&env, second_idx, first_idx);

    for (int slot = 0; slot < env.active_agent_count; slot++) {
        compute_metrics(&env, env.active_agent_indices[slot], slot);
        compute_rewards(&env, slot);
    }
    EXPECT_EQ_INT(env.agents[first_idx].first_collision_partner_idx, second_idx);
    EXPECT_EQ_INT(env.agents[second_idx].first_collision_partner_idx, first_idx);

    add_log(&env);
    EXPECT_NEAR(env.log.collision_rate, 2.0f, 1e-6f);
    EXPECT_NEAR(env.log.total_infractions, 1.0f, 1e-6f);

    free_allocated(&env);
    return 0;
}

static int test_metric_non_mutual_collision_counts_per_agent(void) {
    srand(13);
    Drive env = drive_test_make_env(drive_carla_map(), SIMULATION_MODE_GIGAFLOW, 3, 0);
    EXPECT_EQ_INT(env.active_agent_count, 3);
    int first_idx = env.active_agent_indices[0];
    int second_idx = env.active_agent_indices[1];
    int third_idx = env.active_agent_indices[2];
    overlap_agent_with(&env, second_idx, first_idx);
    // Second agent already collided with the third earlier this episode.
    env.agents[second_idx].first_collision_partner_idx = third_idx;

    for (int slot = 0; slot < env.active_agent_count; slot++) {
        compute_metrics(&env, env.active_agent_indices[slot], slot);
        compute_rewards(&env, slot);
    }
    EXPECT_EQ_INT(env.agents[first_idx].first_collision_partner_idx, second_idx);
    EXPECT_EQ_INT(env.agents[second_idx].first_collision_partner_idx, third_idx);

    add_log(&env);
    EXPECT_NEAR(env.log.collision_rate, 2.0f, 1e-6f);
    EXPECT_NEAR(env.log.total_infractions, 2.0f, 1e-6f);

    free_allocated(&env);
    return 0;
}

// The comfort parts of a step (bit 0 the longitudinal acceleration, 1 the lateral one, 2 the jerk) as the reference counts
// them and with env.comfort_ignores_gas (ours): then a positive longitudinal acceleration is no part, and nothing else
// changes. compute_metrics' count, the CaRL reward mode's bits and GigaFlow's penalty agree on it.
static int test_metric_comfort_ignores_gas(void) {
    srand(13);
    Drive env = drive_test_make_env(drive_carla_map(), SIMULATION_MODE_GIGAFLOW, 1, 0);
    int agent_idx = env.active_agent_indices[0];
    Agent *agent = &env.agents[agent_idx];
    EXPECT_EQ_INT(env.comfort_ignores_gas, 0);
    const struct {
        float accel_long, accel_lat, jerk_long, jerk_lat;
        int reference, gas_ignored;
    } cases[] = {
        {0.0f, 0.0f, 0.0f, 0.0f, 0, 0},    {3.0f, 3.0f, 5.0f, -5.0f, 0, 0},    {-3.0f, -3.0f, -5.0f, 5.0f, 0, 0},
        {3.1f, 0.0f, 4.0f, 0.0f, 1, 0},    {7.5f, 0.0f, 5.0f, 0.0f, 1, 0},     {-3.1f, 0.0f, 0.0f, 0.0f, 1, 1},
        {-11.0f, 0.0f, 0.0f, 0.0f, 1, 1},  {0.0f, 3.1f, 0.0f, 0.0f, 2, 2},     {2.4f, -3.1f, 0.0f, 0.0f, 2, 2},
        {4.0f, 3.1f, 0.0f, 0.0f, 3, 2},    {-4.0f, 3.1f, 0.0f, 0.0f, 3, 3},    {0.0f, 0.0f, 5.1f, 0.0f, 4, 4},
        {4.5f, 0.0f, -15.0f, 0.0f, 5, 4},  {-4.5f, 0.0f, -15.0f, 0.0f, 5, 5},  {6.0f, -4.0f, 0.0f, 5.1f, 7, 6},
        {-6.0f, -4.0f, 0.0f, 5.1f, 7, 7},
    };
    agent->reward_coefs[REWARD_COEF_COMFORT] = 0.5f;
    for (size_t c = 0; c < sizeof(cases) / sizeof(cases[0]); c++) {
        float reward[2];
        for (int ignored = 0; ignored < 2; ignored++) {
            const int parts = ignored ? cases[c].gas_ignored : cases[c].reference;
            env.comfort_ignores_gas = ignored;
            agent->accel_long = cases[c].accel_long;
            agent->accel_lat = cases[c].accel_lat;
            agent->jerk_long = cases[c].jerk_long;
            agent->jerk_lat = cases[c].jerk_lat;
            compute_metrics(&env, agent_idx, 0);
            EXPECT_EQ_INT((int) agent->metrics_array[COMFORT_VIOLATION_IDX], __builtin_popcount((unsigned) parts));
            EXPECT_EQ_INT(carl_comfort_parts(&env, agent), parts);
            env.rewards[0] = 0.0f;
            compute_rewards(&env, 0);
            reward[ignored] = env.rewards[0];
        }
        const int excused = cases[c].reference != cases[c].gas_ignored;
        EXPECT_NEAR(reward[1] - reward[0], excused ? 0.5f : 0.0f, 1e-6f);
    }
    free_allocated(&env);
    return 0;
}

int main(void) {
    int failures = 0;
    RUN_TEST(test_metric_comfort_ignores_gas);
    RUN_TEST(test_metric_offroad_outside_grid);
    RUN_TEST(test_metric_overspeed_flag_fires_above_the_lane_limit);
    RUN_TEST(test_metric_invalid_position_resets);
    RUN_TEST(test_metric_on_road_lane_alignment);
    RUN_TEST(test_metric_final_goal_requires_speed);
    RUN_TEST(test_metric_parking_goals);
    RUN_TEST(test_metric_stop_sign_infraction_can_be_disabled);
    RUN_TEST(test_metric_mutual_collision_counts_one_infraction);
    RUN_TEST(test_metric_non_mutual_collision_counts_per_agent);
    return test_summary(failures);
}
