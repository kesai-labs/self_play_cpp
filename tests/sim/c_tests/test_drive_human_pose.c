// The human's pose in log replay (human_pose_reward; ours, not the reference's: sim/README.md "The human's pose in
// log replay"): the share of the reward by the four corners' distance in radii, the logged pose in the agent's frame,
// the value head's own observation columns, the reward per second on top of either reward mode, and the episode's
// log.
#include "include/drive_fixture.h"
#include "include/test.h"

#define LOG_FRAMES 4

// One replay agent (box 4 m x 2 m) at the origin with a log of LOG_FRAMES frames: the human stands at the origin with
// heading 0 in every frame until a test moves it. human_pose_reward 0.02 per second, both radii 2 m, dt 0.3 s.
typedef struct {
    Drive env;
    Agent agent;
    Log log;
    int active[1];
    float reward[1];
    float lane_limits[2];
    float log_x[LOG_FRAMES];
    float log_y[LOG_FRAMES];
    float log_heading[LOG_FRAMES];
    float log_vx[LOG_FRAMES];
    float log_vy[LOG_FRAMES];
    int log_valid[LOG_FRAMES];
} HumanPoseFixture;

static void init_human_pose_fixture(HumanPoseFixture *f) {
    memset(f, 0, sizeof(*f));
    f->agent = drive_test_agent(0.0f, 0.0f, 0.0f);
    for (int t = 0; t < LOG_FRAMES; t++) f->log_valid[t] = 1;
    f->agent.trajectory_size = LOG_FRAMES;
    f->agent.log_trajectory_x = f->log_x;
    f->agent.log_trajectory_y = f->log_y;
    f->agent.log_heading = f->log_heading;
    f->agent.log_velocity_x = f->log_vx;
    f->agent.log_velocity_y = f->log_vy;
    f->agent.log_valid = f->log_valid;
    f->agent.lane_width_m = 3.5f;
    f->lane_limits[0] = 20.0f;
    f->lane_limits[1] = 20.0f;
    f->env.agents = &f->agent;
    f->env.active_agent_indices = f->active;
    f->env.logs = &f->log;
    f->env.rewards = f->reward;
    f->env.lane_speed_limit_mps = f->lane_limits;
    f->env.active_agent_count = 1;
    f->env.dt = 0.3f;
    f->env.num_goals = 3;
    f->env.reward_mode = REWARD_MODE_GIGAFLOW;
    f->env.simulation_mode = SIMULATION_MODE_REPLAY;
    f->env.human_pose_reward = 0.02f;
    f->env.human_pose_reward_radius_m = 2.0f;
    f->env.human_pose_reward_along_radius_m = 2.0f;
    f->env.human_pose_critic_inputs = HUMAN_POSE_CRITIC_INPUTS_POSE;
}

static void place_agent(Agent *agent, float x, float y, float heading) {
    agent->sim_x = x;
    agent->sim_y = y;
    agent->sim_heading = heading;
    agent->cos_heading = cosf(heading);
    agent->sin_heading = sinf(heading);
}

static float share_at(HumanPoseFixture *f, float x, float y, float heading) {
    HumanPose human;
    place_agent(&f->agent, x, y, heading);
    human_pose_relation(&f->env, &f->agent, &human);
    return human.share;
}

// The columns exist only with the reward on, and only the ones human_pose_critic_inputs names; CaRL's stay in front.
static int test_human_pose_observation_size(void) {
    Drive env = {0};
    env.num_goals = 3;
    env.obs_slots_partners_n = 2;
    env.obs_slots_lane_kept = 5;
    env.obs_slots_boundary_kept = 7;
    env.obs_slots_traffic_controls_n = 4;
    const int plain = compute_observation_size(&env);
    env.human_pose_critic_inputs = HUMAN_POSE_CRITIC_INPUTS_POSE;
    EXPECT_EQ_INT(compute_observation_size(&env), plain);  // reward off: no column, whatever the inputs say
    EXPECT_EQ_INT(critic_feature_count(&env), 0);
    env.human_pose_reward = 0.0025f;
    EXPECT_EQ_INT(compute_observation_size(&env), plain + HUMAN_POSE_CRITIC_POSE_FEATURES);
    EXPECT_EQ_INT(critic_feature_count(&env), 7);
    env.human_pose_critic_inputs = HUMAN_POSE_CRITIC_INPUTS_FLAG;
    EXPECT_EQ_INT(compute_observation_size(&env), plain + HUMAN_POSE_CRITIC_FLAG_FEATURES);
    EXPECT_EQ_INT(critic_feature_count(&env), 1);
    env.human_pose_critic_inputs = HUMAN_POSE_CRITIC_INPUTS_NONE;
    EXPECT_EQ_INT(compute_observation_size(&env), plain);
    EXPECT_EQ_INT(critic_feature_count(&env), 0);
    env.human_pose_critic_inputs = HUMAN_POSE_CRITIC_INPUTS_POSE;
    env.reward_mode = REWARD_MODE_CARL;
    EXPECT_EQ_INT(critic_feature_count(&env), CARL_CRITIC_FEATURES + HUMAN_POSE_CRITIC_POSE_FEATURES);
    EXPECT_EQ_INT(
        compute_observation_size(&env), plain + CARL_CRITIC_FEATURES + HUMAN_POSE_CRITIC_POSE_FEATURES);
    return 0;
}

// Equal headings: the corners' mean distance is the centres' distance, so the share is the user's cone: 1 at the
// logged pose, linear to 0 at the radius, 0 beyond it.
static int test_human_pose_share_is_a_cone(void) {
    HumanPoseFixture f;
    init_human_pose_fixture(&f);
    EXPECT_NEAR(share_at(&f, 0.0f, 0.0f, 0.0f), 1.0f, 0.0f);
    EXPECT_NEAR(share_at(&f, 0.5f, 0.0f, 0.0f), 0.75f, 1e-6f);
    EXPECT_NEAR(share_at(&f, 0.0f, -1.0f, 0.0f), 0.5f, 1e-6f);
    EXPECT_NEAR(share_at(&f, 1.2f, 1.6f, 0.0f), 0.0f, 1e-6f);  // 2 m away: the radius
    EXPECT_NEAR(share_at(&f, 1.2f, -0.9f, 0.0f), 0.25f, 1e-6f);  // 1.5 m away
    EXPECT_NEAR(share_at(&f, 3.0f, 0.0f, 0.0f), 0.0f, 0.0f);
    EXPECT_NEAR(share_at(&f, -40.0f, 25.0f, 0.0f), 0.0f, 0.0f);

    // the human somewhere else, both turned the same way: still the centres' distance
    f.log_x[0] = 100.0f;
    f.log_y[0] = -50.0f;
    f.log_heading[0] = 2.0f;
    EXPECT_NEAR(share_at(&f, 100.0f, -50.0f, 2.0f), 1.0f, 1e-6f);
    EXPECT_NEAR(share_at(&f, 100.6f, -50.8f, 2.0f), 0.5f, 1e-4f);

    // the frame of the step counts: frame 2 has the human 1 m further along x
    f.log_x[2] = 101.0f;
    f.log_y[2] = -50.0f;
    f.log_heading[2] = 2.0f;
    f.env.timestep = 2;
    EXPECT_NEAR(share_at(&f, 100.0f, -50.0f, 2.0f), 0.5f, 1e-4f);
    return 0;
}

// The two radii are measured in the human's frame: along its heading and across it.
static int test_human_pose_share_radii(void) {
    HumanPoseFixture f;
    init_human_pose_fixture(&f);
    f.env.human_pose_reward_along_radius_m = 10.0f;
    EXPECT_NEAR(share_at(&f, 1.0f, 0.0f, 0.0f), 0.9f, 1e-6f);  // 1 m ahead of the human
    EXPECT_NEAR(share_at(&f, -5.0f, 0.0f, 0.0f), 0.5f, 1e-6f);  // 5 m behind
    EXPECT_NEAR(share_at(&f, 0.0f, 1.0f, 0.0f), 0.5f, 1e-6f);  // 1 m beside
    EXPECT_NEAR(share_at(&f, 6.0f, 1.6f, 0.0f), 0.0f, 1e-6f);  // on the ellipse: (6/10)^2 + (1.6/2)^2 = 1
    EXPECT_NEAR(share_at(&f, 3.0f, 0.8f, 0.0f), 0.5f, 1e-6f);  // halfway to it

    // the human heads along +y: now y is along and x is across
    f.log_heading[0] = 0.5f * (float) M_PI;
    EXPECT_NEAR(share_at(&f, 0.0f, 1.0f, 0.5f * (float) M_PI), 0.9f, 1e-6f);
    EXPECT_NEAR(share_at(&f, 1.0f, 0.0f, 0.5f * (float) M_PI), 0.5f, 1e-6f);
    EXPECT_NEAR(share_at(&f, -1.6f, -6.0f, 0.5f * (float) M_PI), 0.0f, 1e-6f);
    return 0;
}

// A turned box moves its corners, so the heading counts without an angle in the formula: each corner of the 4 m x 2 m
// box is sqrt(5) m from the centre and moves 2 sin(turn / 2) sqrt(5) m.
static int test_human_pose_share_turned(void) {
    HumanPoseFixture f;
    init_human_pose_fixture(&f);
    const float corner_m = sqrtf(5.0f);
    EXPECT_NEAR(share_at(&f, 0.0f, 0.0f, 0.1f), 1.0f - 2.0f * sinf(0.05f) * corner_m / 2.0f, 1e-6f);
    EXPECT_NEAR(share_at(&f, 0.0f, 0.0f, -0.1f), 1.0f - 2.0f * sinf(0.05f) * corner_m / 2.0f, 1e-6f);
    EXPECT_NEAR(share_at(&f, 0.0f, 0.0f, 0.5f * (float) M_PI), 0.0f, 0.0f);  // sqrt(10) m per corner, beyond 2 m
    f.env.human_pose_reward_radius_m = 5.0f;
    f.env.human_pose_reward_along_radius_m = 5.0f;
    EXPECT_NEAR(share_at(&f, 0.0f, 0.0f, 0.5f * (float) M_PI), 1.0f - sqrtf(10.0f) / 5.0f, 1e-6f);
    EXPECT_NEAR(share_at(&f, 0.0f, 0.0f, (float) M_PI), 1.0f - 2.0f * corner_m / 5.0f, 1e-6f);

    // turned and shifted: the corners by hand. Agent at (1, 0.5) turned by 90 degrees, human at the origin: the
    // corners (2, 1), (2, -1), (-2, -1), (-2, 1) of the box are at (0, 2.5), (2, 2.5), (2, -1.5), (0, -1.5).
    const float by_hand = 0.25f
        * (hypotf(0.0f - 2.0f, 2.5f - 1.0f) + hypotf(2.0f - 2.0f, 2.5f + 1.0f) + hypotf(2.0f + 2.0f, -1.5f + 1.0f)
            + hypotf(0.0f + 2.0f, -1.5f - 1.0f));
    EXPECT_NEAR(share_at(&f, 1.0f, 0.5f, 0.5f * (float) M_PI), 1.0f - by_hand / 5.0f, 1e-6f);

    // a longer box turns its corners further
    f.agent.sim_length = 12.0f;
    f.agent.sim_width = 2.5f;
    const float bus_corner_m = hypotf(6.0f, 1.25f);
    EXPECT_NEAR(share_at(&f, 0.0f, 0.0f, 0.2f), 1.0f - 2.0f * sinf(0.1f) * bus_corner_m / 5.0f, 1e-6f);
    return 0;
}

// What the value head is told: the human's centre in the agent's frame, the headings' difference, the speeds'.
static int test_human_pose_in_the_agents_frame(void) {
    HumanPoseFixture f;
    HumanPose human;
    init_human_pose_fixture(&f);
    f.log_x[0] = 3.0f;
    f.log_y[0] = 1.0f;
    f.log_heading[0] = 0.5f;
    f.log_vx[0] = 3.0f;
    f.log_vy[0] = -4.0f;
    place_agent(&f.agent, 0.0f, 0.0f, 0.0f);
    f.agent.sim_speed_signed = 2.0f;
    human_pose_relation(&f.env, &f.agent, &human);
    EXPECT_EQ_INT(human.valid, 1);
    EXPECT_NEAR(human.ahead_m, 3.0f, 1e-6f);
    EXPECT_NEAR(human.left_m, 1.0f, 1e-6f);
    EXPECT_NEAR(human.sin_heading, sinf(0.5f), 1e-6f);
    EXPECT_NEAR(human.cos_heading, cosf(0.5f), 1e-6f);
    EXPECT_NEAR(human.speed_gain_mps, 3.0f, 1e-6f);

    // the agent heads along +y: the human at (3, 1) is 1 m ahead and 3 m to the right
    place_agent(&f.agent, 0.0f, 0.0f, 0.5f * (float) M_PI);
    f.agent.sim_speed_signed = -1.0f;  // reversing: the human's speed is unsigned
    human_pose_relation(&f.env, &f.agent, &human);
    EXPECT_NEAR(human.ahead_m, 1.0f, 1e-6f);
    EXPECT_NEAR(human.left_m, -3.0f, 1e-6f);
    EXPECT_NEAR(human.sin_heading, sinf(0.5f - 0.5f * (float) M_PI), 1e-6f);
    EXPECT_NEAR(human.cos_heading, cosf(0.5f - 0.5f * (float) M_PI), 1e-6f);
    EXPECT_NEAR(human.speed_gain_mps, 6.0f, 1e-6f);
    return 0;
}

// No logged pose at this step: self-play, an agent without a log, a step behind the log's end, a frame the log marks
// invalid. Then nothing is paid and the value head's columns are 0.
static int test_human_pose_without_a_logged_pose(void) {
    HumanPoseFixture f;
    HumanPose human;
    float obs[HUMAN_POSE_CRITIC_POSE_FEATURES];
    init_human_pose_fixture(&f);
    human_pose_relation(&f.env, &f.agent, &human);
    EXPECT_EQ_INT(human.valid, 1);
    EXPECT_NEAR(human.share, 1.0f, 0.0f);

    for (int reason = 0; reason < 5; reason++) {
        init_human_pose_fixture(&f);
        if (reason == 0) f.env.simulation_mode = SIMULATION_MODE_GIGAFLOW;
        if (reason == 1) f.agent.log_trajectory_x = NULL;
        if (reason == 2) f.env.timestep = LOG_FRAMES;
        if (reason == 3) f.log_valid[0] = 0;
        if (reason == 4) f.env.timestep = -1;
        human_pose_relation(&f.env, &f.agent, &human);
        EXPECT_EQ_INT(human.valid, 0);
        EXPECT_NEAR(human.share, 0.0f, 0.0f);
        EXPECT_NEAR(human.cos_heading, 0.0f, 0.0f);
        for (int k = 0; k < HUMAN_POSE_CRITIC_POSE_FEATURES; k++) obs[k] = 7.0f;
        EXPECT_EQ_INT(write_human_pose_critic_obs(&f.env, &f.agent, obs, 0), HUMAN_POSE_CRITIC_POSE_FEATURES);
        for (int k = 0; k < HUMAN_POSE_CRITIC_POSE_FEATURES; k++) EXPECT_NEAR(obs[k], 0.0f, 0.0f);
        compute_reward_human_pose(&f.env, 0, &f.agent, &f.log);
        EXPECT_NEAR(f.reward[0], 0.0f, 0.0f);
        EXPECT_NEAR(f.log.reward_human_pose, 0.0f, 0.0f);
        EXPECT_NEAR(f.log.human_pose_share, 0.0f, 0.0f);
    }

    // the last frame of the log still counts
    init_human_pose_fixture(&f);
    f.env.timestep = LOG_FRAMES - 1;
    human_pose_relation(&f.env, &f.agent, &human);
    EXPECT_EQ_INT(human.valid, 1);
    return 0;
}

// The value head's columns: the flag, the share, the offsets and the speeds' difference squashed into (-1, 1), sine
// and cosine; `flag` writes the flag only, `none` and a reward of 0 write nothing.
static int test_human_pose_critic_obs(void) {
    HumanPoseFixture f;
    float obs[HUMAN_POSE_CRITIC_POSE_FEATURES + 2];
    init_human_pose_fixture(&f);
    f.log_x[0] = 1.0f;
    f.log_y[0] = -15.0f;
    f.log_heading[0] = -0.2f;
    f.log_vx[0] = 0.0f;
    f.log_vy[0] = 0.0f;
    place_agent(&f.agent, 0.0f, 0.0f, 0.0f);
    f.agent.sim_speed_signed = 5.0f;
    for (int k = 0; k < HUMAN_POSE_CRITIC_POSE_FEATURES + 2; k++) obs[k] = 7.0f;
    EXPECT_EQ_INT(write_human_pose_critic_obs(&f.env, &f.agent, obs, 1), 1 + HUMAN_POSE_CRITIC_POSE_FEATURES);
    EXPECT_NEAR(obs[0], 7.0f, 0.0f);
    EXPECT_NEAR(obs[1], 1.0f, 0.0f);
    EXPECT_NEAR(obs[2], 0.0f, 0.0f);  // 15 m away: no share
    EXPECT_NEAR(obs[3], 1.0f / 6.0f, 1e-6f);  // 1 m ahead: 1 / (1 + 5)
    EXPECT_NEAR(obs[4], -0.75f, 1e-6f);  // 15 m to the right: -15 / (15 + 5)
    EXPECT_NEAR(obs[5], sinf(-0.2f), 1e-6f);
    EXPECT_NEAR(obs[6], cosf(-0.2f), 1e-6f);
    EXPECT_NEAR(obs[7], -0.5f, 1e-6f);  // the human stands, the agent drives 5 m/s: -5 / (5 + 5)
    EXPECT_NEAR(obs[8], 7.0f, 0.0f);

    // at the logged pose
    f.log_x[0] = 0.0f;
    f.log_y[0] = 0.0f;
    f.log_heading[0] = 0.0f;
    f.log_vx[0] = 5.0f;
    EXPECT_EQ_INT(write_human_pose_critic_obs(&f.env, &f.agent, obs, 0), HUMAN_POSE_CRITIC_POSE_FEATURES);
    EXPECT_NEAR(obs[0], 1.0f, 0.0f);
    EXPECT_NEAR(obs[1], 1.0f, 0.0f);
    EXPECT_NEAR(obs[2], 0.0f, 0.0f);
    EXPECT_NEAR(obs[3], 0.0f, 0.0f);
    EXPECT_NEAR(obs[4], 0.0f, 0.0f);
    EXPECT_NEAR(obs[5], 1.0f, 0.0f);
    EXPECT_NEAR(obs[6], 0.0f, 0.0f);

    // far away the squashed columns stay inside (-1, 1)
    f.log_x[0] = -4000.0f;
    f.log_y[0] = 9000.0f;
    f.log_vx[0] = 60.0f;
    write_human_pose_critic_obs(&f.env, &f.agent, obs, 0);
    EXPECT_TRUE(obs[2] > -1.0f && obs[2] < -0.99f);
    EXPECT_TRUE(obs[3] < 1.0f && obs[3] > 0.99f);
    EXPECT_TRUE(obs[6] < 1.0f && obs[6] > 0.9f);

    for (int k = 0; k < HUMAN_POSE_CRITIC_POSE_FEATURES + 2; k++) obs[k] = 7.0f;
    f.env.human_pose_critic_inputs = HUMAN_POSE_CRITIC_INPUTS_FLAG;
    EXPECT_EQ_INT(write_human_pose_critic_obs(&f.env, &f.agent, obs, 0), 1);
    EXPECT_NEAR(obs[0], 1.0f, 0.0f);
    EXPECT_NEAR(obs[1], 7.0f, 0.0f);
    f.env.simulation_mode = SIMULATION_MODE_GIGAFLOW;
    EXPECT_EQ_INT(write_human_pose_critic_obs(&f.env, &f.agent, obs, 0), 1);
    EXPECT_NEAR(obs[0], 0.0f, 0.0f);
    f.env.simulation_mode = SIMULATION_MODE_REPLAY;

    obs[0] = 7.0f;
    f.env.human_pose_critic_inputs = HUMAN_POSE_CRITIC_INPUTS_NONE;
    EXPECT_EQ_INT(write_human_pose_critic_obs(&f.env, &f.agent, obs, 0), 0);
    f.env.human_pose_critic_inputs = HUMAN_POSE_CRITIC_INPUTS_POSE;
    f.env.human_pose_reward = 0.0f;
    EXPECT_EQ_INT(write_human_pose_critic_obs(&f.env, &f.agent, obs, 3), 3);
    EXPECT_NEAR(obs[0], 7.0f, 0.0f);
    return 0;
}

// One step of the agent through compute_rewards: metrics cleared as compute_metrics does, driving 5 m/s in its lane
static float reward_of_step(HumanPoseFixture *f) {
    f->reward[0] = 0.0f;
    for (int i = 0; i < NUM_METRICS; i++) f->agent.metrics_array[i] = 0.0f;
    f->agent.sim_speed_signed = 5.0f;
    f->agent.sim_speed = 5.0f;
    f->agent.metrics_array[LANE_ANGLE_IDX] = 1.0f;
    compute_rewards(&f->env, 0);
    return f->reward[0];
}

// human_pose_reward x dt x share on top of the reward mode's own terms, in both modes; logged as its own component
// and as the sum of the shares. With the option at 0 the step's reward is the reward mode's alone.
static int test_human_pose_reward_per_second(void) {
    for (int mode = 0; mode < 2; mode++) {
        HumanPoseFixture f;
        init_human_pose_fixture(&f);
        f.env.reward_mode = mode == 0 ? REWARD_MODE_GIGAFLOW : REWARD_MODE_CARL;
        f.env.reward_goal = 1.0f;
        f.agent.goal_count = 3;
        f.agent.current_goal_idx = 1;
        f.agent.reward_coefs[REWARD_COEF_VELOCITY] = 0.0025f;
        f.agent.reward_coefs[REWARD_COEF_LANE_CENTER] = 0.0038f;
        f.agent.reward_coefs[REWARD_COEF_GOAL_SPEED] = 3.0f;

        f.env.human_pose_reward = 0.0f;
        place_agent(&f.agent, 0.0f, 0.5f, 0.0f);
        const float without = reward_of_step(&f);
        EXPECT_NEAR(f.log.reward_human_pose, 0.0f, 0.0f);
        EXPECT_NEAR(f.log.human_pose_share, 0.0f, 0.0f);

        init_human_pose_fixture(&f);
        f.env.reward_mode = mode == 0 ? REWARD_MODE_GIGAFLOW : REWARD_MODE_CARL;
        f.env.reward_goal = 1.0f;
        f.agent.goal_count = 3;
        f.agent.current_goal_idx = 1;
        f.agent.reward_coefs[REWARD_COEF_VELOCITY] = 0.0025f;
        f.agent.reward_coefs[REWARD_COEF_LANE_CENTER] = 0.0038f;
        f.agent.reward_coefs[REWARD_COEF_GOAL_SPEED] = 3.0f;
        place_agent(&f.agent, 0.0f, 0.5f, 0.0f);  // 0.5 m beside the human: share 0.75
        const float with = reward_of_step(&f);
        EXPECT_NEAR(with - without, 0.02f * 0.3f * 0.75f, 1e-8f);
        EXPECT_NEAR(f.log.reward_human_pose, 0.02f * 0.3f * 0.75f, 1e-9f);
        EXPECT_NEAR(f.log.human_pose_share, 0.75f, 1e-6f);
        EXPECT_NEAR(f.log.episode_return, with, 1e-8f);

        // a second step at the logged pose pays the whole rate for dt; a third one outside the radius pays nothing
        f.env.timestep = 1;
        place_agent(&f.agent, 0.0f, 0.0f, 0.0f);
        EXPECT_NEAR(reward_of_step(&f) - without, 0.02f * 0.3f, 1e-8f);
        f.env.timestep = 2;
        place_agent(&f.agent, 0.0f, 2.5f, 0.0f);
        EXPECT_NEAR(reward_of_step(&f) - without, 0.0f, 1e-8f);
        EXPECT_NEAR(f.log.reward_human_pose, 0.02f * 0.3f * 1.75f, 1e-8f);
        EXPECT_NEAR(f.log.human_pose_share, 1.75f, 1e-6f);

        // self-play: the same agent and option, no logged pose to pay for
        f.env.simulation_mode = SIMULATION_MODE_GIGAFLOW;
        place_agent(&f.agent, 0.0f, 0.0f, 0.0f);
        EXPECT_NEAR(reward_of_step(&f) - without, 0.0f, 1e-8f);
        EXPECT_NEAR(f.log.reward_human_pose, 0.02f * 0.3f * 1.75f, 1e-8f);
    }
    return 0;
}

// The episode's log: the reward's sum over the agents, and the mean over an agent's steps of its share.
static int test_human_pose_episode_log(void) {
    Drive env = {0};
    Agent agents[2] = {drive_test_agent(0.0f, 0.0f, 0.0f), drive_test_agent(10.0f, 0.0f, 0.0f)};
    Log logs[2];
    int active[2] = {0, 1};
    memset(logs, 0, sizeof logs);
    env.agents = agents;
    env.active_agent_indices = active;
    env.logs = logs;
    env.active_agent_count = 2;
    env.timestep = 10;
    env.dt = 0.3f;
    env.human_pose_reward = 0.02f;
    logs[0].reward_human_pose = 0.03f;
    logs[0].human_pose_share = 5.0f;  // 10 steps with a mean share of 0.5
    logs[1].reward_human_pose = 0.012f;
    logs[1].human_pose_share = 2.0f;
    add_log(&env);
    EXPECT_NEAR(env.log.n, 2.0f, 0.0f);
    EXPECT_NEAR(env.log.reward_human_pose, 0.042f, 1e-7f);
    EXPECT_NEAR(env.log.human_pose_share, 0.7f, 1e-6f);
    return 0;
}

int main(void) {
    int failures = 0;
    RUN_TEST(test_human_pose_observation_size);
    RUN_TEST(test_human_pose_share_is_a_cone);
    RUN_TEST(test_human_pose_share_radii);
    RUN_TEST(test_human_pose_share_turned);
    RUN_TEST(test_human_pose_in_the_agents_frame);
    RUN_TEST(test_human_pose_without_a_logged_pose);
    RUN_TEST(test_human_pose_critic_obs);
    RUN_TEST(test_human_pose_reward_per_second);
    RUN_TEST(test_human_pose_episode_log);
    return test_summary(failures);
}
