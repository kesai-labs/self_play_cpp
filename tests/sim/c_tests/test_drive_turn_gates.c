#include "include/drive_fixture.h"
#include "include/test.h"

// Turn gates (ours, env.turn_gate_share; sim/README.md "Turn gates"): a goal at the end of a lane that alone takes the
// turn on the way to a map goal, with a radius narrower than the lanes are apart.
static Drive make_gate_env(const char *town, float share, int agents) {
    static char path[512];
    snprintf(path, sizeof path, "%s/maps/carla/opendrive__%s.bin", SPC_REPO_ROOT, town);
    Drive env = drive_test_env_config(path, SIMULATION_MODE_GIGAFLOW, agents, 0);
    env.goal_source = GOAL_SOURCE_MAP;
    env.min_goal_spacing = 20.0f; // a training's
    env.max_goal_spacing = 200.0f;
    env.goal_heading_max_deg = 60.0f;
    env.turn_gate_share = share;
    env.turn_gate_radius_max = 2.5f;
    env.reward_randomization = 1; // the agents' own radii are drawn from 2 to 12 m
    allocate(&env);
    c_reset(&env);
    return env;
}

static Agent *agent_of(Drive *env, int i) {
    return &env->agents[env->active_agent_indices[i]];
}

static int is_gate(const Agent *agent, int slot) {
    return (agent->turn_gate_slots >> slot) & 1u;
}

// turn_needs_its_lane by looking at every lane of the map instead of the grid cells around the lane's end
static bool needs_its_lane_by_all_lanes(const Drive *env, int lane_idx, int exit_idx) {
    const RoadMapElement *lane = &env->road_elements[lane_idx], *exit = &env->road_elements[exit_idx];
    int e = lane->segment_size - 1, x = exit->segment_size - 1;
    float h = lane->headings[e - 1], out = exit->headings[x - 1];
    if (fabsf(normalize_heading(out - exit->headings[0])) < 0.5236f) {
        return false;
    }
    int beside_count = 0;
    for (int i = 0; i < env->num_road_elements; i++) {
        const RoadMapElement *other = &env->road_elements[i];
        if (i == lane_idx || !is_drivable_road_lane(other->type) || other->segment_size < 2) {
            continue;
        }
        int o = other->segment_size - 1;
        float dx = other->x[o] - lane->x[e], dy = other->y[o] - lane->y[e];
        float across = fabsf(cosf(h) * dy - sinf(h) * dx);
        if (hypotf(dx, dy) > 5.0f || across < 2.0f || fabsf(other->z[o] - lane->z[e]) > Z_BUFFER
            || fabsf(normalize_heading(other->headings[o - 1] - h)) > 0.5f) {
            continue;
        }
        beside_count++;
        for (int k = 0; k < other->num_exits; k++) {
            if (other->exit_lanes[k] < 0) {
                continue;
            }
            const RoadMapElement *way = &env->road_elements[other->exit_lanes[k]];
            int w = way->segment_size - 1;
            if (hypotf(way->x[w] - exit->x[x], way->y[w] - exit->y[x]) < 6.0f
                && fabsf(normalize_heading(way->headings[w - 1] - out)) < 0.6f) {
                return false;
            }
        }
    }
    return beside_count > 0;
}

// Every lane and exit of two towns with several lanes a direction, and Town01, whose roads have one
static int test_a_turn_needs_its_lane_when_the_lane_beside_leads_elsewhere(void) {
    const char *towns[] = {"Town03", "Town05", "Town01"};
    for (int t = 0; t < 3; t++) {
        Drive env = make_gate_env(towns[t], 0.0f, 1);
        int turns = 0, needing = 0;
        for (int i = 0; i < env.num_road_elements; i++) {
            const RoadMapElement *lane = &env.road_elements[i];
            if (!is_drivable_road_lane(lane->type)) {
                continue;
            }
            for (int k = 0; k < lane->num_exits; k++) {
                if (lane->exit_lanes[k] < 0) {
                    continue;
                }
                const RoadMapElement *exit = &env.road_elements[lane->exit_lanes[k]];
                turns += fabsf(normalize_heading(exit->headings[exit->segment_size - 2] - exit->headings[0])) >= 0.5236f;
                bool needs = turn_needs_its_lane(&env, i, lane->exit_lanes[k]);
                EXPECT_EQ_INT(needs, needs_its_lane_by_all_lanes(&env, i, lane->exit_lanes[k]));
                needing += needs;
            }
        }
        EXPECT_TRUE(turns > 30);
        EXPECT_TRUE(t == 2 ? needing == 0 : needing > 20);
        free_allocated(&env);
    }
    return 0;
}

// The walk with its lanes recorded is the reference's: the same draws, the same place
static int test_the_recorded_walk_is_the_references_walk(void) {
    Drive env = make_gate_env("Town05", 0.0f, 1);
    int compared = 0;
    for (int trial = 0; trial < 2000; trial++) {
        int start_lane = -1;
        while (start_lane < 0 || !is_drivable_road_lane(env.road_elements[start_lane].type)) {
            start_lane = rng_below(&env.rng_state, env.num_road_elements);
        }
        float start_s = sample_uniform(&env.rng_state, 0.0f, env.road_elements[start_lane].length);
        float distance = sample_uniform(&env.rng_state, 20.0f, 200.0f);
        const Rng before = env.rng_state;
        float x = 0.0f, y = 0.0f, z = 0.0f, s = 0.0f, heading = 0.0f;
        int lane = -1, cursor = -1;
        bool landed = route_point_at_distance(
            &env, NULL, 0, start_lane, start_s, distance, &x, &y, &z, &lane, &cursor, &s, &heading);
        const Rng after = env.rng_state;
        env.rng_state = before;
        int path[MAX_ROUTE_LENGTH];
        int path_length = random_walk_path(&env, start_lane, start_s, distance, path);
        EXPECT_EQ_INT(path_length > 0, landed);
        EXPECT_TRUE(memcmp(&after, &env.rng_state, sizeof after) == 0);
        if (!landed) {
            continue;
        }
        EXPECT_EQ_INT(path[path_length - 1], lane);
        float path_x, path_y, path_z, path_s, path_heading;
        int path_lane, path_cursor;
        EXPECT_TRUE(route_point_at_distance(
            &env, path, path_length, 0, start_s, distance, &path_x, &path_y, &path_z, &path_lane, &path_cursor, &path_s,
            &path_heading));
        EXPECT_TRUE(path_x == x && path_y == y && path_z == z && path_s == s && path_heading == heading);
        compared++;
    }
    EXPECT_TRUE(compared > 1500);
    free_allocated(&env);
    return 0;
}

// Whether goal_lane is reached from lane through the exit that needs it, within a goal's spacing
static bool turn_leads_on(Drive *env, int lane_idx, int goal_lane, int hops) {
    int open[4096], open_count = 0, seen_count = 0;
    static int seen[4096];
    for (int k = 0; k < env->road_elements[lane_idx].num_exits; k++) {
        int exit = env->road_elements[lane_idx].exit_lanes[k];
        if (exit >= 0 && turn_needs_its_lane(env, lane_idx, exit)) {
            open[open_count++] = exit;
        }
    }
    for (int hop = 0; hop < hops && open_count > 0; hop++) {
        int next_count = 0;
        static int next[4096];
        for (int i = 0; i < open_count; i++) {
            if (open[i] == goal_lane) {
                return true;
            }
            bool known = false;
            for (int j = 0; j < seen_count; j++) {
                known |= seen[j] == open[i];
            }
            if (known || seen_count >= 4096) {
                continue;
            }
            seen[seen_count++] = open[i];
            for (int k = 0; k < env->road_elements[open[i]].num_exits && next_count < 4096; k++) {
                if (env->road_elements[open[i]].exit_lanes[k] >= 0) {
                    next[next_count++] = env->road_elements[open[i]].exit_lanes[k];
                }
            }
        }
        memcpy(open, next, next_count * sizeof(int));
        open_count = next_count;
    }
    return false;
}

static int test_a_set_has_gates_in_front_of_the_turns_that_need_their_lane(void) {
    Drive env = make_gate_env("Town05", 1.0f, 1);
    Agent *agent = agent_of(&env, 0);
    agent->own_goal_radius_m = 7.0f;
    int sets = 0, goals = 0, gates = 0;
    for (int trial = 0; trial < 4000; trial++) {
        if (!generate_new_goals_from_map(&env, agent)) {
            continue;
        }
        sets++;
        goals += agent->goal_count;
        EXPECT_TRUE(agent->goal_count >= 1 && agent->goal_count <= env.num_goals);
        EXPECT_TRUE(agent->turn_gate_radius_m >= 2.0f && agent->turn_gate_radius_m <= 2.5f);
        EXPECT_FALSE(is_gate(agent, agent->goal_count - 1)); // the last goal of a set has rules of its own
        for (int slot = 0; slot < agent->goal_count; slot++) {
            EXPECT_TRUE(is_drivable_road_lane(env.road_elements[agent->list_goal_lane[slot]].type));
            if (!is_gate(agent, slot)) {
                continue;
            }
            gates++;
            const RoadMapElement *lane = &env.road_elements[agent->list_goal_lane[slot]];
            EXPECT_TRUE(agent->list_goal_x[slot] == lane->x[lane->segment_size - 1]);
            EXPECT_TRUE(agent->list_goal_y[slot] == lane->y[lane->segment_size - 1]);
            EXPECT_TRUE(agent->list_goal_z[slot] == lane->z[lane->segment_size - 1]);
            EXPECT_TRUE(turn_leads_on(&env, agent->list_goal_lane[slot], agent->list_goal_lane[slot + 1], MAX_ROUTE_LENGTH));
        }
        // the coefficient, which the goal check and the observation read, is the current goal's radius
        for (int slot = 0; slot < agent->goal_count; slot++) {
            set_current_goal(agent, slot);
            EXPECT_TRUE(agent->reward_coefs[REWARD_COEF_GOAL_RADIUS] == (is_gate(agent, slot) ? agent->turn_gate_radius_m : 7.0f));
        }
    }
    EXPECT_TRUE(sets > 3500);
    EXPECT_TRUE(gates > sets / 5 && gates < goals / 2);
    // an agent whose own radius is narrower than the gate's keeps its own
    agent->own_goal_radius_m = 2.0f;
    agent->turn_gate_slots = 1u;
    agent->turn_gate_radius_m = 2.4f;
    set_current_goal(agent, 0);
    EXPECT_TRUE(agent->reward_coefs[REWARD_COEF_GOAL_RADIUS] == 2.0f);
    free_allocated(&env);
    return 0;
}

// Half the share, half the gates; without the setting and in an evaluation the goals and the draws are the reference's
static int test_the_share_counts_and_nothing_changes_without_it_or_in_an_evaluation(void) {
    int gates[2] = {0, 0};
    const float shares[2] = {0.5f, 1.0f};
    for (int s = 0; s < 2; s++) {
        Drive env = make_gate_env("Town05", shares[s], 1);
        Agent *agent = agent_of(&env, 0);
        env.goal_heading_max_deg = 0.0f; // every walk is taken at once: the turns met do not depend on the share
        for (int trial = 0; trial < 20000; trial++) {
            if (generate_new_goals_from_map(&env, agent)) {
                gates[s] += is_gate(agent, 0); // the first goal's walk always has room for a gate
            }
        }
        free_allocated(&env);
    }
    EXPECT_TRUE(gates[1] > 2000);
    EXPECT_NEAR((float) gates[0] / (float) gates[1], 0.5f, 0.06f);

    Drive reference = make_gate_env("Town05", 0.0f, 1);
    Drive evaluation = make_gate_env("Town05", 0.0f, 1);
    evaluation.rng_state = reference.rng_state;
    evaluation.turn_gate_share = 1.0f;
    evaluation.eval_mode = 1;
    Agent *a = agent_of(&reference, 0), *b = agent_of(&evaluation, 0);
    for (int trial = 0; trial < 500; trial++) {
        EXPECT_EQ_INT(generate_new_goals_from_map(&reference, a), generate_new_goals_from_map(&evaluation, b));
        EXPECT_TRUE(memcmp(a->list_goal_x, b->list_goal_x, sizeof a->list_goal_x) == 0);
        EXPECT_TRUE(memcmp(a->list_goal_lane, b->list_goal_lane, sizeof a->list_goal_lane) == 0);
        EXPECT_TRUE(b->turn_gate_radius_m == 0.0f && b->turn_gate_slots == 0u);
    }
    EXPECT_TRUE(memcmp(&reference.rng_state, &evaluation.rng_state, sizeof(Rng)) == 0);
    free_allocated(&reference);
    free_allocated(&evaluation);
    return 0;
}

// self-play makes an episode's first goals before it draws the radius
static int test_a_new_episode_starts_with_the_radius_of_its_first_goal(void) {
    Drive env = make_gate_env("Town05", 1.0f, 24);
    int gated = 0, others = 0;
    for (int episode = 0; episode < 12; episode++) {
        env.timestep = 5;
        c_reset(&env);
        for (int i = 0; i < env.active_agent_count; i++) {
            const Agent *agent = agent_of(&env, i);
            if (agent->removed) {
                continue;
            }
            float radius = agent->reward_coefs[REWARD_COEF_GOAL_RADIUS];
            if (is_gate(agent, agent->current_goal_idx)) {
                EXPECT_TRUE(radius == fminf(agent->turn_gate_radius_m, agent->own_goal_radius_m));
                EXPECT_TRUE(radius <= 2.5f);
                gated++;
            } else {
                EXPECT_TRUE(radius == agent->own_goal_radius_m);
                others++;
            }
        }
    }
    EXPECT_TRUE(gated > 20 && others > 100);
    free_allocated(&env);
    return 0;
}

// An agent with a gate as its first goal, placed relative to the gate along and across the gate's lane
static void drive_past(Drive *env, Agent *agent, float from_m, float to_m, float left_m, int backwards) {
    const RoadMapElement *lane = &env->road_elements[agent->list_goal_lane[agent->current_goal_idx]];
    float h = lane->headings[lane->segment_size - 2];
    float gx = agent->current_goal_x, gy = agent->current_goal_y;
    agent->sim_x = gx + from_m * cosf(h) - left_m * sinf(h);
    agent->sim_y = gy + from_m * sinf(h) + left_m * cosf(h);
    agent->sim_z = agent->current_goal_z;
    agent->sim_heading = backwards ? h + (float) M_PI : h;
    agent->cos_heading = cosf(agent->sim_heading);
    agent->sin_heading = sinf(agent->sim_heading);
    copy_pose_to_prev(agent);
    agent->sim_x = gx + to_m * cosf(h) - left_m * sinf(h);
    agent->sim_y = gy + to_m * sinf(h) + left_m * cosf(h);
    compute_metrics(env, env->active_agent_indices[0], 0);
}

static int test_a_gate_is_reached_from_its_lane_and_skipped_from_the_lane_beside(void) {
    Drive env = make_gate_env("Town05", 1.0f, 1);
    env.offroad_behavior = INFRACTION_BEHAVIOR_IGNORE;
    env.traffic_light_behavior = INFRACTION_BEHAVIOR_IGNORE;
    env.traffic_lights_enabled = 0;
    env.stop_signs_enabled = 0;
    Agent *agent = agent_of(&env, 0);
    agent->own_goal_radius_m = 9.0f;
    int tried = 0;
    for (int trial = 0; trial < 3000 && tried < 60; trial++) {
        if (!generate_new_goals_from_map(&env, agent) || !is_gate(agent, 0) || is_gate(agent, 1)) {
            continue;
        }
        const Agent fresh = *agent;
        const float radius = agent->turn_gate_radius_m;
        EXPECT_TRUE(agent->reward_coefs[REWARD_COEF_GOAL_RADIUS] == radius);
        // in its lane, 0.4 m off its middle: reached, and the next goal has the agent's own radius again
        drive_past(&env, agent, -3.5f, -1.5f, 0.4f, 0);
        if (agent->metrics_array[OFFROAD_IDX] > 0.0f) {
            continue; // compute_metrics stops at an infraction, before the goals
        }
        tried++;
        EXPECT_TRUE(agent->metrics_array[REACHED_GOAL_IDX] == 1.0f);
        EXPECT_EQ_INT(agent->current_goal_idx, 1);
        EXPECT_TRUE(agent->reward_coefs[REWARD_COEF_GOAL_RADIUS] == 9.0f);
        // a lane to the side, either side: neither reached nor passed before the gate, skipped without a reward behind it.
        // A road edge there ends compute_metrics before the goals, as in training
        for (int side = -1; side <= 1; side += 2) {
            *agent = fresh;
            drive_past(&env, agent, -3.0f, 0.5f, 3.4f * (float) side, 0);
            if (agent->metrics_array[OFFROAD_IDX] > 0.0f) {
                continue;
            }
            EXPECT_TRUE(agent->metrics_array[REACHED_GOAL_IDX] == 0.0f);
            EXPECT_EQ_INT(agent->current_goal_idx, 0);
            drive_past(&env, agent, radius - 0.5f, radius + 0.5f, 3.4f * (float) side, 0);
            if (agent->metrics_array[OFFROAD_IDX] > 0.0f) {
                continue;
            }
            EXPECT_TRUE(agent->metrics_array[REACHED_GOAL_IDX] == 0.0f);
            EXPECT_EQ_INT(agent->current_goal_idx, 1);
            EXPECT_TRUE(agent->reward_coefs[REWARD_COEF_GOAL_RADIUS] == 9.0f);
            EXPECT_TRUE(agent->current_goal_x == fresh.list_goal_x[1]);
        }
        // oncoming, or already far behind it when the set is made: it stays the goal
        *agent = fresh;
        drive_past(&env, agent, radius + 0.5f, radius - 0.5f, 3.4f, 1);
        EXPECT_EQ_INT(agent->current_goal_idx, 0);
        *agent = fresh;
        drive_past(&env, agent, 20.0f, 22.0f, 0.0f, 0);
        EXPECT_EQ_INT(agent->current_goal_idx, 0);
        *agent = fresh;
    }
    EXPECT_TRUE(tried >= 60);
    free_allocated(&env);
    return 0;
}

int main(void) {
    int failures = 0;
    RUN_TEST(test_a_turn_needs_its_lane_when_the_lane_beside_leads_elsewhere);
    RUN_TEST(test_the_recorded_walk_is_the_references_walk);
    RUN_TEST(test_a_set_has_gates_in_front_of_the_turns_that_need_their_lane);
    RUN_TEST(test_the_share_counts_and_nothing_changes_without_it_or_in_an_evaluation);
    RUN_TEST(test_a_new_episode_starts_with_the_radius_of_its_first_goal);
    RUN_TEST(test_a_gate_is_reached_from_its_lane_and_skipped_from_the_lane_beside);
    return test_summary(failures);
}
