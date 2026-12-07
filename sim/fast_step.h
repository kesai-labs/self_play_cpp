/* Fast versions of six functions of the simulator's step (not in the reference): c_step, collision_check,
 * check_red_light_violation, update_stop_sign_state, update_agent_z and find_lane_and_offroad. Each gives the
 * reference's results bit for bit, and each runs the reference's function (<name>_reference, renamed by
 * sim/override_drive_header.cmake) when the calling thread's context is not set up for the sub-environment
 * (sim_fast_env_for, sim/fast_map.h).
 *
 * Included by sim.c after sim/fast_observations.h.
 *
 * Why (profile with every core simulating, 2026-11-24, PLAN.md section 10; 2026-12-03): find_lane_and_offroad was
 * 20.5 % of a step, update_agent_z 8.7 %, collision_check 6.5 %, and check_red_light_footprint plus update_stop_sign_state
 * ~4.4 % (with compute_stop_line_frame calling cosf/sinf per stop sign for every active agent). All wait for scattered
 * memory or repeat per-step work across every active agent.
 *
 * What changes, and why the results stay the same:
 *   - c_step is the reference's, statement by statement, with two additions before compute_metrics: the seconds_stopped
 *     update is fused into collision_check's snapshot pass so each 800-byte Agent struct is read once instead of twice,
 *     and sim_take_traffic_snapshot gathers active red traffic lights (at env->timestep) and precomputes StopLineFrame
 *     for valid stop signs once per step. Nothing between the snapshots and the end of the metrics loop changes those
 *     agent poses or env->traffic_elements (assumption 2).
 *   - collision_check: the reference's pair pre-test (radius sum plus margin plus both steps against the distance of
 *     the centres) 16 agents at a time with the same operations in the same order (this unit is compiled with
 *     -ffp-contract=off, so a vector lane gives the bits of the scalar instruction), then the reference's box test
 *     for the agents that pass it, in the reference's order; the first hit is returned, as in the reference.
 *   - check_red_light_violation and update_stop_sign_state: 16-wide distance and height pre-filters (_CMP_NGT_UQ /
 *     _CMP_NGE_UQ, matching the reference's NaN-preserving continues) over the step's active red lights and valid
 *     stop-sign frames, then the reference's scalar heading and stop-line crossing / OBB tests in ascending element
 *     order.
 *   - update_agent_z: the reference's points (the entities of the same 3 x 3 cells in the same order, capped at the
 *     same count) from the side table's copies of their coordinates. The reference computes a depth point for every
 *     point within Z_BUFFER and then uses only the current lane's if there are any; here only the points it uses get
 *     one. They are sorted by glibc's qsort with the reference's comparator from 3 points up, so the order among
 *     equal distances is the reference's; 2 points are ordered with the comparator directly, as any sort orders two.
 *   - find_lane_and_offroad and its helpers: the reference's statements on the side table's copies of the element
 *     header and the points. Since 2026-11-24 (evening) the road edges of the window are tested 16 at a time
 *     (sim_first_crossing_edge) and the first crossed one found before the lanes in front of it are scored, and a
 *     lane's segment distances are computed 16 at a time (sim_scan_lane_segment_range_avx512); both say why the
 *     results are the reference's.
 *
 * Assumptions about sim/drive's sources (re-check them whenever sim/drive changes):
 *   1. drive.h c_step, collision_check, check_red_light_violation (with check_red_light_footprint),
 *      update_stop_sign_state (with find_stop_sign_standstill and find_stop_sign_target), update_agent_z with
 *      get_neighbors_entities, and find_lane_and_offroad with lane_segment_distance_sq, scan_lane_segment_range,
 *      find_closest_lane_segment, road_edge_segment_crosses_agent, the first test of check_segment_crosses_moving_box
 *      (with project_point_to_local) and crosses_road_edge_in_window are what is transcribed below.
 *   2. Within c_step's metrics loop no agent's sim_x, sim_y, prev_x, prev_y, radius, removed or sim_valid changes,
 *      nor do env->timestep or env->traffic_elements change: compute_metrics changes its own agent's metrics, lane,
 *      goals, red-light/stop-sign latches, logs and `stopped` (the infraction behaviours are IGNORE and STOP),
 *      compute_rewards rewards and logs; and c_step reaches collision_check, check_red_light_violation and
 *      update_stop_sign_state only through compute_metrics.
 *   3. Road element points and the grid do not change after a map is loaded (the side table is a copy).
 *
 * Tape sub-environments (sim/replay_tape.h, "The lean step"): when the thread's context has a tape frame
 * (SimFastEnv.tape_frame), the replayed agents are the frame's arrays and not Agent structs, and c_step takes no
 * snapshot: collision_check reads the frame (collision_check_tape_avx512), and the two traffic checks read the lists
 * the scenario's traffic controls were put into once (sim_step_traffic_lists).
 */

/* ---- collision_check -------------------------------------------------------------------------------------------- */

/* Updates every agent's seconds_stopped (as c_step does) and takes collision_check's view of every agent in one pass
 * over env->num_agents: active agents, then static ones. On a failed allocation seconds_stopped is still updated, the
 * snapshot stays not ready, and collision_check runs the reference's. */
static void sim_update_stopped_and_collision_snapshot(Drive *env, SimCollisionSnapshot *snapshot) {
    snapshot->ready = 0;
    int count = env->num_agents;
    if (count < 0 || !sim_collision_snapshot_reserve(snapshot, count)) {
        for (int j = 0; j < count; j++) {
            int agent_idx = (j < env->active_agent_count) ? env->active_agent_indices[j]
                                                          : env->static_agent_indices[j - env->active_agent_count];
            Agent *agent = &env->agents[agent_idx];
            if (agent->sim_speed < AGENT_STOPPED_SPEED_THRESHOLD) {
                agent->seconds_stopped += env->dt;
            } else {
                agent->seconds_stopped = 0.0f;
            }
        }
        return;
    }
    for (int i = 0; i < count; i++) {
        int index = (i < env->active_agent_count) ? env->active_agent_indices[i]
                                                  : env->static_agent_indices[i - env->active_agent_count];
        Agent *agent = &env->agents[index];
        if (agent->sim_speed < AGENT_STOPPED_SPEED_THRESHOLD) {
            agent->seconds_stopped += env->dt;
        } else {
            agent->seconds_stopped = 0.0f;
        }
        snapshot->x[i] = agent->sim_x;
        snapshot->y[i] = agent->sim_y;
        snapshot->radius[i] = agent->radius;
        snapshot->disp[i] = compute_euclidean_distance(agent->sim_x, agent->sim_y, agent->prev_x, agent->prev_y);
        snapshot->index[i] = index;
        snapshot->valid[i] = !(agent->sim_x == INVALID_POSITION || agent->removed || agent->sim_valid != 1);
    }
    for (int i = count; i < (count + 15) / 16 * 16; i++) {
        snapshot->x[i] = 0.0f;
        snapshot->y[i] = 0.0f;
        snapshot->radius[i] = 0.0f;
        snapshot->disp[i] = 0.0f;
        snapshot->index[i] = -1;
        snapshot->valid[i] = 0;
    }
    snapshot->count = count;
    snapshot->ready = 1;
}

/* drive.h collision_check over the snapshot: the same pre-test for 16 agents at a time, then the reference's box test
 * for those that pass, in order. */
SIM_AVX512 static int collision_check_avx512(Drive *env, int agent_idx, const SimCollisionSnapshot *snapshot) {
    Agent *agent = &env->agents[agent_idx];
    if (agent->sim_x == INVALID_POSITION || agent->removed) {
        return -1;
    }
    float ego_disp = compute_euclidean_distance(agent->sim_x, agent->sim_y, agent->prev_x, agent->prev_y);
    const __m512 ego_x = _mm512_set1_ps(agent->sim_x);
    const __m512 ego_y = _mm512_set1_ps(agent->sim_y);
    const __m512 ego_radius = _mm512_set1_ps(agent->radius);
    const __m512 margin = _mm512_set1_ps(COLLISION_PAIR_MARGIN_M);
    const __m512 ego_step = _mm512_set1_ps(ego_disp);
    const __m512i self = _mm512_set1_epi32(agent_idx);
    const __m512i zero = _mm512_setzero_si512();
    for (int j = 0; j < snapshot->count; j += 16) {
        /* threshold = agent->radius + other_agent->radius + COLLISION_PAIR_MARGIN_M + ego_disp + other_disp, added
         * left to right as C does */
        __m512 threshold = _mm512_add_ps(ego_radius, _mm512_load_ps(snapshot->radius + j));
        threshold = _mm512_add_ps(threshold, margin);
        threshold = _mm512_add_ps(threshold, ego_step);
        threshold = _mm512_add_ps(threshold, _mm512_load_ps(snapshot->disp + j));
        __m512 ddx = _mm512_sub_ps(_mm512_load_ps(snapshot->x + j), ego_x);
        __m512 ddy = _mm512_sub_ps(_mm512_load_ps(snapshot->y + j), ego_y);
        __m512 dist_sq = _mm512_add_ps(_mm512_mul_ps(ddx, ddx), _mm512_mul_ps(ddy, ddy));
        /* the reference skips the pair when ddx * ddx + ddy * ddy > threshold * threshold (false for a NaN) */
        __mmask16 near = _mm512_cmp_ps_mask(dist_sq, _mm512_mul_ps(threshold, threshold), _CMP_NGT_UQ);
        __m512i index = _mm512_load_si512(snapshot->index + j);
        __mmask16 considered = _mm512_cmpneq_epi32_mask(_mm512_load_si512(snapshot->valid + j), zero)
                               & _mm512_cmpneq_epi32_mask(index, self);
        unsigned int candidates = (unsigned int) (near & considered);
        while (candidates != 0) {
            int lane = __builtin_ctz(candidates);
            candidates &= candidates - 1;
            int other_idx = snapshot->index[j + lane];
            if (check_moving_obb_collision(agent, &env->agents[other_idx], ego_disp, snapshot->disp[j + lane])) {
                return other_idx;
            }
        }
    }
    return -1;
}

/* The step's collision does not count, and its episode ends with the step through the reference's time limit: c_step
 * compares the limit after its metrics loop; a reset is at timestep 0, and its episode ends with the first step. */
static void sim_end_episode_blameless(Drive *env, SimFastEnv *context) {
    env->episode_end_timestep = env->timestep > 0 ? env->timestep : 1;
    context->blameless_collision = 1;
}

/* at_fault_collisions_only (tape environments, sim/replay_tape.h; not in the reference): a collision counts only when
 * the agent is at fault by the reference's own rule, is_at_fault_collision (nuPlan's: the agent moves, and the other
 * one stands, or is hit by the agent's front, or the agent is outside its lane; not when the other one comes from
 * behind). `hit` is the agent collision_check found. Returns the first agent, in collision_check's order, that the
 * agent overlaps and is at fault for. When it overlaps only agents it is not at fault for, returns -1, so the step
 * has no collision (no metric, no penalty, no stop), and ends the episode at this step through the reference's time
 * limit: a truncation, whose last observation the value bootstrap reads like any time limit's.
 *
 * The agents that do not count are hidden from the reference's collision_check one by one (it skips an agent whose
 * sim_valid is not 1) so that it finds the next one; they are valid again when this returns. The agent's own state
 * is what compute_metrics has set by then (the lane association before the collision check), as for the reference's
 * at-fault metric. */
static int sim_at_fault_collision(Drive *env, int agent_idx, int hit, SimFastEnv *context) {
    enum { SIM_COLLISION_HIDDEN = -2 };
    int hidden = 0;
    while (hit != -1 && !is_at_fault_collision(env, agent_idx, hit)) {
        env->agents[hit].sim_valid = SIM_COLLISION_HIDDEN;
        hidden++;
        hit = collision_check_reference(env, agent_idx);
    }
    if (hidden == 0) {
        return hit;
    }
    for (int i = 0; i < env->num_agents; i++) {
        int index = (i < env->active_agent_count) ? env->active_agent_indices[i]
                                                  : env->static_agent_indices[i - env->active_agent_count];
        if (env->agents[index].sim_valid == SIM_COLLISION_HIDDEN) {
            env->agents[index].sim_valid = 1;
        }
    }
    if (hit == -1) {
        sim_end_episode_blameless(env, context);
    }
    return hit;
}

/* collision_check for a tape sub-environment whose replayed agents are the context's tape frame (sim/tape_frame.h).
 * The reference's loop runs over the policy agents and then the replayed ones: the sub-environment's one policy
 * agent is the agent itself, which the loop skips, and the replayed agents are the frame's entries in their order,
 * each valid (sim_valid 1, never removed) unless its x is INVALID_POSITION. The pre-test is collision_check_avx512's
 * on the frame's own arrays: x, y, the radius, and the distance to the previous pose (disp), which
 * sim_replay_store_check_tape holds to compute_euclidean_distance of the two poses the entry is made an Agent with.
 * An entry that passes becomes that Agent (sim_tape_frame_agent) for the reference's box test, and the first hit is
 * returned as its index in env->agents.
 * at_fault_collisions_only (sim_at_fault_collision above says what it means): the first hit the agent is at fault
 * for is returned; the entries it only overlaps are passed over as that function hides them, and when no other is
 * left the episode ends as there. */
SIM_AVX512 static int collision_check_tape_avx512(Drive *env, int agent_idx, SimFastEnv *fast) {
    const SimTapeFrame *frame = fast->tape_frame;
    Agent *agent = &env->agents[agent_idx];
    if (agent->sim_x == INVALID_POSITION || agent->removed) {
        return -1;
    }
    float ego_disp = compute_euclidean_distance(agent->sim_x, agent->sim_y, agent->prev_x, agent->prev_y);
    const __m512 ego_x = _mm512_set1_ps(agent->sim_x);
    const __m512 ego_y = _mm512_set1_ps(agent->sim_y);
    const __m512 ego_radius = _mm512_set1_ps(agent->radius);
    const __m512 margin = _mm512_set1_ps(COLLISION_PAIR_MARGIN_M);
    const __m512 ego_step = _mm512_set1_ps(ego_disp);
    const __m512 invalid_x = _mm512_set1_ps(INVALID_POSITION);
    int overlapped = 0; /* at_fault_collisions_only: the agent overlaps one it is not at fault for */
    for (uint32_t j = 0; j < frame->count; j += 16) {
        uint32_t remaining = frame->count - j;
        __mmask16 in_frame = remaining >= 16 ? (__mmask16) 0xFFFF : (__mmask16) ((1u << remaining) - 1u);
        __m512 other_x = _mm512_loadu_ps(frame->x + j);
        /* threshold = agent->radius + other_agent->radius + COLLISION_PAIR_MARGIN_M + ego_disp + other_disp, added
         * left to right as C does */
        __m512 threshold = _mm512_add_ps(ego_radius, _mm512_loadu_ps(frame->radius + j));
        threshold = _mm512_add_ps(threshold, margin);
        threshold = _mm512_add_ps(threshold, ego_step);
        threshold = _mm512_add_ps(threshold, _mm512_loadu_ps(frame->disp + j));
        __m512 ddx = _mm512_sub_ps(other_x, ego_x);
        __m512 ddy = _mm512_sub_ps(_mm512_loadu_ps(frame->y + j), ego_y);
        __m512 dist_sq = _mm512_add_ps(_mm512_mul_ps(ddx, ddx), _mm512_mul_ps(ddy, ddy));
        /* the reference skips the pair when ddx * ddx + ddy * ddy > threshold * threshold (false for a NaN) */
        __mmask16 near = _mm512_cmp_ps_mask(dist_sq, _mm512_mul_ps(threshold, threshold), _CMP_NGT_UQ);
        __mmask16 valid = _mm512_cmp_ps_mask(other_x, invalid_x, _CMP_NEQ_UQ);
        unsigned int candidates = (unsigned int) (in_frame & valid & near);
        while (candidates != 0) {
            uint32_t entry = j + (uint32_t) __builtin_ctz(candidates);
            candidates &= candidates - 1;
            Agent *other = &frame->entries[entry];
            sim_tape_frame_agent(frame, entry, other);
            if (!check_moving_obb_collision(agent, other, ego_disp, frame->disp[entry])) {
                continue;
            }
            int other_idx = frame->first_entry + (int) entry;
            if (!fast->at_fault_collisions_only || is_at_fault_collision(env, agent_idx, other_idx)) {
                return other_idx;
            }
            overlapped = 1;
        }
    }
    if (overlapped) {
        sim_end_episode_blameless(env, fast);
    }
    return -1;
}

static int collision_check(Drive *env, int agent_idx) {
    SimFastEnv *fast = sim_fast_env_for(env);
    if (fast != NULL && fast->tape_frame != NULL) {
        return collision_check_tape_avx512(env, agent_idx, fast);
    }
    int hit = (fast != NULL && fast->collision.ready) ? collision_check_avx512(env, agent_idx, &fast->collision)
                                                      : collision_check_reference(env, agent_idx);
    /* the flag is the sub-environment's whichever functions run, so it is read from the thread's context itself */
    SimFastEnv *context = t_sim_fast_env;
    if (hit != -1 && context != NULL && context->env == env && context->at_fault_collisions_only) {
        return sim_at_fault_collision(env, agent_idx, hit, context);
    }
    return hit;
}

/* ---- check_red_light_violation & update_stop_sign_state --------------------------------------------------------- */

/* A traffic light shows red at env->timestep. */
static inline bool sim_traffic_light_is_red(const Drive *env, const TrafficControlElement *tc) {
    return env->timestep >= 0 && env->timestep < tc->state_size
        && tc->states[env->timestep] == TRAFFIC_CONTROL_STATE_RED;
}

/* Gathers active red lights (at env->timestep) and precomputes StopLineFrame for valid stop signs once per c_step.
 * red_any_state: the lists of a scenario, which stay while its traffic controls do (a tape sub-environment's,
 * sim/replay_tape.h): every traffic light goes into the red list, in the same order, and
 * check_red_light_violation_avx512 asks for its state; the stop signs' entries do not depend on the step. Such lists
 * get no more room than the scenario's own lights and signs need: every sub-environment keeps its own. */
static void sim_take_traffic_snapshot(Drive *env, SimTrafficSnapshot *traffic, int red_any_state) {
    traffic->ready = 0;
    bool want_red = env->traffic_lights_enabled && env->obs_slots_traffic_controls_n && !env->disable_red_light_infractions;
    bool want_ss = env->stop_signs_enabled && env->obs_slots_traffic_controls_n;
    if (!want_red && !want_ss) {
        return;
    }
    int n = env->num_traffic_elements;
    int red_needed = want_red ? n : 0;
    int ss_needed = want_ss ? n : 0;
    if (red_any_state) {
        red_needed = 0;
        ss_needed = 0;
        for (int i = 0; i < n; i++) {
            red_needed += want_red && env->traffic_elements[i].type == TRAFFIC_CONTROL_TYPE_TRAFFIC_LIGHT;
            ss_needed += want_ss && env->traffic_elements[i].type == TRAFFIC_CONTROL_TYPE_STOP_SIGN;
        }
    }
    if (n < 0 || !sim_traffic_snapshot_reserve(traffic, red_needed, ss_needed)) {
        return;
    }
    int red_count = 0;
    int ss_count = 0;
    for (int i = 0; i < n; i++) {
        TrafficControlElement *tc = &env->traffic_elements[i];
        if (want_red && tc->type == TRAFFIC_CONTROL_TYPE_TRAFFIC_LIGHT
            && (red_any_state || sim_traffic_light_is_red(env, tc))) {
            int k = red_count++;
            traffic->red_mid_x[k] = (tc->stop_line[0] + tc->stop_line[3]) * 0.5f;
            traffic->red_mid_y[k] = (tc->stop_line[1] + tc->stop_line[4]) * 0.5f;
            traffic->red_mid_z[k] = (tc->stop_line[2] + tc->stop_line[5]) * 0.5f;
            traffic->red_index[k] = i;
        } else if (want_ss && tc->type == TRAFFIC_CONTROL_TYPE_STOP_SIGN) {
            StopLineFrame frame;
            if (compute_stop_line_frame(tc, &frame)) {
                int k = ss_count++;
                traffic->ss_mid_x[k] = frame.mid_x;
                traffic->ss_mid_y[k] = frame.mid_y;
                traffic->ss_mid_z[k] = (tc->stop_line[2] + tc->stop_line[5]) * 0.5f;
                traffic->ss_heading[k] = tc->heading;
                traffic->ss_frame[k] = frame;
                traffic->ss_index[k] = i;
            }
        }
    }
    for (int k = red_count; k < (red_count + 15) / 16 * 16; k++) {
        traffic->red_mid_x[k] = 0.0f;
        traffic->red_mid_y[k] = 0.0f;
        traffic->red_mid_z[k] = 0.0f;
        traffic->red_index[k] = -1;
    }
    for (int k = ss_count; k < (ss_count + 15) / 16 * 16; k++) {
        traffic->ss_mid_x[k] = 0.0f;
        traffic->ss_mid_y[k] = 0.0f;
        traffic->ss_mid_z[k] = 0.0f;
        traffic->ss_heading[k] = 0.0f;
        traffic->ss_index[k] = -1;
    }
    traffic->red_count = red_count;
    traffic->ss_count = ss_count;
    traffic->red_any_state = red_any_state; /* here: reserving room clears the whole snapshot */
    traffic->ready = 1;
}

/* The traffic lists of the step: a tape sub-environment's scenario lists when it is stepped lean, else the snapshot
 * c_step took; NULL when there is none (the reference's functions then run). */
static inline const SimTrafficSnapshot *sim_step_traffic_lists(const SimFastEnv *fast) {
    if (fast == NULL) {
        return NULL;
    }
    const SimTrafficSnapshot *lists = fast->tape_frame != NULL ? fast->tape_frame->traffic : &fast->traffic;
    return lists != NULL && lists->ready ? lists : NULL;
}

/* The footprint that drive.h check_red_light_footprint tests against a stop line: the segment from
 * RED_LIGHT_TAIL_CLEARANCE_M behind the agent's rear to its front, in training a margin further. */
typedef struct SimRedLightFootprint {
    float front_x, front_y, rear_x, rear_y;
} SimRedLightFootprint;

static inline SimRedLightFootprint sim_red_light_footprint(const Drive *env, const Agent *agent) {
    bool eval_semantics = (env->eval_mode && !env->eval_training_render) || env->cosim_eval_semantics;
    float front_offset_m = 0.5f * agent->sim_length + (eval_semantics ? 0.0f : env->red_light_train_front_margin_m);
    float rear_offset_m = 0.5f * agent->sim_length + RED_LIGHT_TAIL_CLEARANCE_M;
    SimRedLightFootprint footprint;
    footprint.front_x = agent->sim_x + front_offset_m * agent->cos_heading;
    footprint.front_y = agent->sim_y + front_offset_m * agent->sin_heading;
    footprint.rear_x = agent->sim_x - rear_offset_m * agent->cos_heading;
    footprint.rear_y = agent->sim_y - rear_offset_m * agent->sin_heading;
    return footprint;
}

static inline bool sim_footprint_on_line(const SimRedLightFootprint *footprint, TrafficControlElement *tc) {
    return segment_crosses_stop_line(tc, footprint->rear_x, footprint->rear_y, footprint->front_x, footprint->front_y);
}

/* The heading and crossing tests of check_red_light_footprint, for a red light within its distance and height. */
static inline bool sim_red_line_under(const Agent *agent, const SimRedLightFootprint *footprint,
                                      TrafficControlElement *tc) {
    return !(fabsf(compute_heading_diff(agent->sim_heading, tc->heading)) >= RED_LIGHT_ENTER_HEADING_THRESHOLD)
        && sim_footprint_on_line(footprint, tc);
}

/* The first light of traffic->red_* from entry *position on that is red and passes the distance, height, heading and
 * crossing tests of drive.h check_red_light_footprint(..., include_yellow = false); *position moves past it. -1: none.
 * The tests change nothing, and the list is in element order, so from entry 0 it is the light the reference takes.
 * With a list of every light (red_any_state) the state is tested behind the distance and height tests instead of in
 * front of them, which finds the same lights. */
SIM_AVX512 static int sim_next_red_line(const Drive *env, const Agent *agent, const SimRedLightFootprint *footprint,
                                        const SimTrafficSnapshot *traffic, int *position) {
    const __m512 agent_x = _mm512_set1_ps(agent->sim_x);
    const __m512 agent_y = _mm512_set1_ps(agent->sim_y);
    const __m512 agent_z = _mm512_set1_ps(agent->sim_z);
    const __m512 trigger_dist_sq = _mm512_set1_ps(RED_LIGHT_TRIGGER_DIST_SQ);
    const __m512 z_buffer = _mm512_set1_ps(Z_BUFFER);
    for (int j = *position / 16 * 16; j < traffic->red_count; j += 16) {
        int remaining = traffic->red_count - j;
        __mmask16 in_list = remaining >= 16 ? (__mmask16) 0xFFFF : (__mmask16) ((1u << remaining) - 1u);
        if (*position > j) {
            in_list &= (__mmask16) (0xFFFFu << (*position - j)); /* the entries before it have been given */
        }
        __m512 dx = _mm512_sub_ps(agent_x, _mm512_load_ps(traffic->red_mid_x + j));
        __m512 dy = _mm512_sub_ps(agent_y, _mm512_load_ps(traffic->red_mid_y + j));
        __m512 dist_sq = _mm512_add_ps(_mm512_mul_ps(dx, dx), _mm512_mul_ps(dy, dy));
        __mmask16 near_xy = _mm512_cmp_ps_mask(dist_sq, trigger_dist_sq, _CMP_NGT_UQ);
        __mmask16 near_z = _mm512_cmp_ps_mask(
            _mm512_abs_ps(_mm512_sub_ps(agent_z, _mm512_load_ps(traffic->red_mid_z + j))), z_buffer, _CMP_NGT_UQ);
        unsigned int candidates = (unsigned int) (in_list & near_xy & near_z);
        while (candidates != 0) {
            int lane = __builtin_ctz(candidates);
            candidates &= candidates - 1;
            int idx = traffic->red_index[j + lane];
            TrafficControlElement *tc = &env->traffic_elements[idx];
            if (traffic->red_any_state && !sim_traffic_light_is_red(env, tc)) {
                continue;
            }
            if (sim_red_line_under(agent, footprint, tc)) {
                *position = j + lane + 1;
                return idx;
            }
        }
    }
    *position = traffic->red_count;
    return -1;
}

/* The same without lists, over the sub-environment's traffic controls: *position counts those. */
static int sim_next_red_line_unlisted(const Drive *env, const Agent *agent, const SimRedLightFootprint *footprint,
                                      int *position) {
    while (*position < env->num_traffic_elements) {
        int idx = (*position)++;
        TrafficControlElement *tc = &env->traffic_elements[idx];
        if (tc->type != TRAFFIC_CONTROL_TYPE_TRAFFIC_LIGHT || !sim_traffic_light_is_red(env, tc)) {
            continue;
        }
        float dx = agent->sim_x - (tc->stop_line[0] + tc->stop_line[3]) * 0.5f;
        float dy = agent->sim_y - (tc->stop_line[1] + tc->stop_line[4]) * 0.5f;
        float dz = agent->sim_z - (tc->stop_line[2] + tc->stop_line[5]) * 0.5f;
        if (!(dx * dx + dy * dy > RED_LIGHT_TRIGGER_DIST_SQ) && !(fabsf(dz) > Z_BUFFER)
            && sim_red_line_under(agent, footprint, tc)) {
            return idx;
        }
    }
    return -1;
}

/* drive.h check_red_light_footprint(..., include_yellow = false) over traffic->red_*. */
static bool check_red_light_violation_avx512(Drive *env, int agent_idx, const SimTrafficSnapshot *traffic) {
    Agent *agent = &env->agents[agent_idx];
    bool was_latched = agent->red_light_latched_idx != -1;
    if (!was_latched && traffic->red_count == 0) {
        return false;
    }
    SimRedLightFootprint footprint = sim_red_light_footprint(env, agent);
    if (was_latched) {
        if (sim_footprint_on_line(&footprint, &env->traffic_elements[agent->red_light_latched_idx])) {
            return false;
        }
        agent->red_light_latched_idx = -1;
    }
    int position = 0;
    int light = sim_next_red_line(env, agent, &footprint, traffic, &position);
    if (light == -1) {
        return false;
    }
    agent->red_light_latched_idx = light;
    return !was_latched;
}

/* The reference's check, the fast form where the step has its lists. */
static bool check_red_light_violation_lines(Drive *env, int agent_idx) {
    const SimTrafficSnapshot *lists = sim_step_traffic_lists(sim_fast_env_for(env));
    if (lists != NULL) {
        return check_red_light_violation_avx512(env, agent_idx, lists);
    }
    return check_red_light_violation_reference(env, agent_idx);
}

/* ---- Red lights by lane (SimFastEnv.red_light_rule == SIM_RED_LIGHT_RULE_LANES; not in the reference) -------------
 * The reference's check (check_red_light_footprint) counts every red light whose stop line, extended by 15 m beyond
 * either end (RED_LIGHT_LATERAL_EXTENSION_M), lies within the agent's footprint while the agent heads within 90
 * degrees of the light. On CARLA's maps a light stands for a whole approach: it controls the approach's lanes and the
 * connectors after them, and its line spans the approach, so the light under the footprint is the agent's. Where a
 * light stands for one movement (nuPlan as the converter writes it: a light per lane connector, its line at the
 * connector's start, several on one line), the extension and the shared lines count the lights of the neighbouring
 * lanes and those of the agent's own lane's other movements: of the logged drivers' 27 violations in 200 scenes of the
 * nuPlan train split, 26 were such or the agent standing at its line (README.md section 12, "Red lights in the logged
 * scenes").
 * By lane, the footprint test is the reference's, but it finds every red light whose line is under the footprint, not
 * the first in the list: the lines of an approach lie in a row, each extended over the others' lanes, so the first one
 * is as likely the neighbouring lane's. Each light is judged on its own, when its line comes under the footprint, and
 * counts only for an agent whose movement it governs (sim_red_light_line_verdict):
 *   - off the lanes (current_lane_idx -1), as in the reference: no line can be driven around;
 *   - on one of the light's approach lanes (a controlled lane that ends at most SIM_RED_LIGHT_APPROACH_END_M past the
 *     line, along the light's heading; CARLA's lights control theirs): at once, as in the reference;
 *   - on one of its movement lanes (a controlled lane that reaches further, or a lane after an approach lane; nuPlan's
 *     connectors start at the line, and lines built from nuPlan's stop polygons lie a few metres before the lanes'
 *     ends), or on a lane all of whose successors are: at once, unless the agent fits a sibling movement that no red
 *     light governs (sim_red_light_siblings: the other lanes after the lanes that lead into the light's movement
 *     lanes, a connector on green or one without a light; right past a line they overlap the light's);
 *   - on a lane of which only some successors are the light's (another light's movement, or one without a light):
 *     the movement the agent takes decides;
 *   - on any other lane (the neighbouring lane's light, the 15 m beyond its line's ends): not at all, unless the agent
 *     fits one of the light's movement lanes, and then its movement decides.
 * The movement decides (sim_red_light_pending_verdict) past the line, by fit (sim_agent_fits_lane), not by the lane
 * association, which in a junction may name a crossing movement's lane: the light counts once the agent fits one of
 * its movement lanes, or a sibling that a red light governs, and no sibling that none does; it does not count once the
 * agent fits only such a sibling, or once it backs off the line; an agent leaving the reference's trigger distance of
 * the line undecided is judged by its lane.
 * What the rule remembers (Agent.red_light_lines, while red_light_latched_idx is SIM_RED_LIGHT_LATCH_LINES): the lights
 * judged not to count, until the footprint is off their lines, and the undecided ones, until their movement decides.
 * A light that finds no free entry is judged again at the next step. Once a light counts, red_light_latched_idx holds
 * it as the reference's latch does: nothing else counts until the footprint has left its line (a counted agent stops).
 * SIM_RED_LIGHT_LATCH_FRESH (reset_agent_state below) marks an agent that has not been checked since its reset: its
 * first check judges nothing, the lines under the footprint then are kept as judged.
 * The first version of the rule (k_0126_3000, 2026-12-06) counted an agent's entry into a red light's movement lane
 * past the line instead: in CARLA's junctions the lane association moves agents onto crossing movements' lanes, and it
 * counted those, while an agent's front over the line counted nothing. The second (k_0127_1000, k_0128_1000,
 * 2026-12-07) judged only the first light in the list whose line came under the footprint and no other until that line
 * was left: agents drove over their own red line while the neighbouring lane's light, earlier in the list, was judged
 * not to be theirs (README.md section 12). */
/* SIM_RED_LIGHT_LATCH_FRESH and SIM_RED_LIGHT_LATCH_LINES: sim_api.h */
#define SIM_RED_LIGHT_APPROACH_END_M 3.0f
#define SIM_RED_LIGHT_LANE_CAPACITY 64

/* The distance from (x, y) to a stop line's segment, in m (tests/env/replay_audit.cpp's statistics). */
static float sim_distance_to_stop_line_m(const TrafficControlElement *tc, float x, float y) {
    float line_dx = tc->stop_line[3] - tc->stop_line[0];
    float line_dy = tc->stop_line[4] - tc->stop_line[1];
    float length_sq = line_dx * line_dx + line_dy * line_dy;
    float t = length_sq > 0.0f ? ((x - tc->stop_line[0]) * line_dx + (y - tc->stop_line[1]) * line_dy) / length_sq : 0.0f;
    t = fminf(fmaxf(t, 0.0f), 1.0f);
    float dx = x - (tc->stop_line[0] + t * line_dx);
    float dy = y - (tc->stop_line[1] + t * line_dy);
    return sqrtf(dx * dx + dy * dy);
}

/* The agent fits a lane: its centre within SIM_RED_LIGHT_FIT_M of the lane's centreline and its heading within
 * SIM_RED_LIGHT_FIT_HEADING_RAD of the nearest segment's. Right past a line a light's movement lanes overlap (they
 * start at one point), and the lane association (find_lane_and_offroad) may name another movement's than the one the
 * agent follows: as long as the agent fits a movement lane of a light that is not red, nothing counts yet. */
#define SIM_RED_LIGHT_FIT_M 1.5f
#define SIM_RED_LIGHT_FIT_HEADING_RAD 0.35f /* 20 degrees */
static bool sim_agent_fits_lane(const Drive *env, const Agent *agent, int lane) {
    const RoadMapElement *element = &env->road_elements[lane];
    float best_sq = SIM_RED_LIGHT_FIT_M * SIM_RED_LIGHT_FIT_M;
    int best_segment = -1;
    for (int i = 0; i + 1 < element->segment_size; i++) {
        float ax = element->x[i], ay = element->y[i];
        float bx = element->x[i + 1] - ax, by = element->y[i + 1] - ay;
        float length_sq = bx * bx + by * by;
        float t = length_sq > 0.0f ? ((agent->sim_x - ax) * bx + (agent->sim_y - ay) * by) / length_sq : 0.0f;
        t = fminf(fmaxf(t, 0.0f), 1.0f);
        float dx = agent->sim_x - (ax + t * bx), dy = agent->sim_y - (ay + t * by);
        float distance_sq = dx * dx + dy * dy;
        if (distance_sq <= best_sq) {
            best_sq = distance_sq;
            best_segment = i;
        }
    }
    return best_segment >= 0
        && fabsf(compute_heading_diff(agent->sim_heading, element->headings[best_segment])) <= SIM_RED_LIGHT_FIT_HEADING_RAD;
}

/* A light's lanes as the rule reads them (frame: its stop line): approach, its controlled lanes that end at most
 * SIM_RED_LIGHT_APPROACH_END_M past the line along its heading; movement, its controlled lanes that reach further and
 * the lanes after its approach lanes. At most SIM_RED_LIGHT_LANE_CAPACITY of each. */
typedef struct SimRedLightLanes {
    int approach[SIM_RED_LIGHT_LANE_CAPACITY], movement[SIM_RED_LIGHT_LANE_CAPACITY];
    int approach_count, movement_count;
} SimRedLightLanes;

static bool sim_lane_exists(const Drive *env, int lane, int min_points) {
    return lane >= 0 && lane < env->num_road_elements && env->road_elements[lane].segment_size >= min_points;
}

static void sim_red_light_lanes(const Drive *env, const TrafficControlElement *tc, const StopLineFrame *frame,
                                SimRedLightLanes *lanes) {
    lanes->approach_count = 0;
    lanes->movement_count = 0;
    for (int k = 0; k < tc->num_controlled_lanes; k++) {
        int controlled = tc->controlled_lanes[k];
        if (!sim_lane_exists(env, controlled, 1)) {
            continue;
        }
        const RoadMapElement *element = &env->road_elements[controlled];
        int last = element->segment_size - 1;
        float last_past_line_m = (element->x[last] - frame->mid_x) * frame->along_x
            + (element->y[last] - frame->mid_y) * frame->along_y;
        if (last_past_line_m > SIM_RED_LIGHT_APPROACH_END_M) {
            if (sim_lane_exists(env, controlled, 2) && lanes->movement_count < SIM_RED_LIGHT_LANE_CAPACITY) {
                lanes->movement[lanes->movement_count++] = controlled;
            }
            continue;
        }
        if (lanes->approach_count < SIM_RED_LIGHT_LANE_CAPACITY) {
            lanes->approach[lanes->approach_count++] = controlled;
        }
        for (int m = 0; m < element->num_exits; m++) {
            int exit = element->exit_lanes[m];
            if (sim_lane_exists(env, exit, 2) && lanes->movement_count < SIM_RED_LIGHT_LANE_CAPACITY) {
                lanes->movement[lanes->movement_count++] = exit;
            }
        }
    }
}

static bool sim_lane_listed(const int *lanes, int count, int lane) {
    for (int k = 0; k < count; k++) {
        if (lanes[k] == lane) {
            return true;
        }
    }
    return false;
}

static bool sim_agent_fits_any(const Drive *env, const Agent *agent, const int *lanes, int count) {
    for (int k = 0; k < count; k++) {
        if (sim_agent_fits_lane(env, agent, lanes[k])) {
            return true;
        }
    }
    return false;
}

/* How the agent's lane stands to light tc (the measurement hook sim_test_red_light_relation): one of its movement
 * lanes (on) or approach lanes (approach), and whether the agent fits one of its movement lanes (fits). */
typedef struct SimRedLightRelation {
    bool on, fits, approach;
} SimRedLightRelation;

static SimRedLightRelation sim_red_light_relation(const Drive *env, const Agent *agent, const TrafficControlElement *tc,
                                                  const StopLineFrame *frame, int lane) {
    SimRedLightLanes lanes;
    sim_red_light_lanes(env, tc, frame, &lanes);
    SimRedLightRelation relation;
    relation.on = sim_lane_listed(lanes.movement, lanes.movement_count, lane);
    relation.approach = sim_lane_listed(lanes.approach, lanes.approach_count, lane);
    relation.fits = sim_agent_fits_any(env, agent, lanes.movement, lanes.movement_count);
    return relation;
}

/* The movements an agent at a light's line could take instead of the light's: the other lanes after the lanes that
 * lead into the light's movement lanes (nuPlan's connectors from one approach lane, each with a light of its own or
 * none; on CARLA's maps there are none). At most SIM_RED_LIGHT_LANE_CAPACITY; returns their count. */
static int sim_red_light_siblings(const Drive *env, const SimRedLightLanes *lanes, int *siblings) {
    int count = 0;
    for (int k = 0; k < lanes->movement_count; k++) {
        const RoadMapElement *movement = &env->road_elements[lanes->movement[k]];
        for (int e = 0; e < movement->num_entries; e++) {
            int entry = movement->entry_lanes[e];
            if (!sim_lane_exists(env, entry, 1)) {
                continue;
            }
            const RoadMapElement *element = &env->road_elements[entry];
            for (int m = 0; m < element->num_exits; m++) {
                int exit = element->exit_lanes[m];
                if (sim_lane_exists(env, exit, 2) && !sim_lane_listed(lanes->movement, lanes->movement_count, exit)
                    && !sim_lane_listed(siblings, count, exit) && count < SIM_RED_LIGHT_LANE_CAPACITY) {
                    siblings[count++] = exit;
                }
            }
        }
    }
    return count;
}

/* A red traffic light governs lane: lane is one of its movement lanes. */
static bool sim_lane_has_red_light(Drive *env, int lane) {
    for (int i = 0; i < env->num_traffic_elements; i++) {
        TrafficControlElement *tc = &env->traffic_elements[i];
        StopLineFrame frame;
        if (tc->type != TRAFFIC_CONTROL_TYPE_TRAFFIC_LIGHT || !sim_traffic_light_is_red(env, tc)
            || !compute_stop_line_frame(tc, &frame)) {
            continue;
        }
        SimRedLightLanes lanes;
        sim_red_light_lanes(env, tc, &frame, &lanes);
        if (sim_lane_listed(lanes.movement, lanes.movement_count, lane)) {
            return true;
        }
    }
    return false;
}

/* The agent fits a sibling movement (above) that a red light governs (red true) or that none does (red false: a
 * movement on green or yellow, or one without a light). */
static bool sim_agent_fits_sibling(Drive *env, const Agent *agent, const int *siblings, int count, bool red) {
    for (int k = 0; k < count; k++) {
        if (sim_agent_fits_lane(env, agent, siblings[k]) && sim_lane_has_red_light(env, siblings[k]) == red) {
            return true;
        }
    }
    return false;
}

/* Red light `light`, whose line has just come under the footprint of an agent on a lane: 1 it counts, 0 it is not the
 * agent's, -1 the agent's movement decides (the rule's list above). */
static int sim_red_light_line_verdict(Drive *env, const Agent *agent, int light) {
    TrafficControlElement *tc = &env->traffic_elements[light];
    StopLineFrame frame;
    if (!compute_stop_line_frame(tc, &frame)) {
        return 1; /* the footprint test needs the frame: not reached */
    }
    SimRedLightLanes lanes;
    sim_red_light_lanes(env, tc, &frame, &lanes);
    int lane = agent->current_lane_idx;
    if (sim_lane_listed(lanes.approach, lanes.approach_count, lane)) {
        return 1;
    }
    bool into = sim_lane_listed(lanes.movement, lanes.movement_count, lane), elsewhere = false;
    if (!into && sim_lane_exists(env, lane, 1)) {
        const RoadMapElement *element = &env->road_elements[lane];
        for (int m = 0; m < element->num_exits; m++) {
            int exit = element->exit_lanes[m];
            if (!sim_lane_exists(env, exit, 2)) {
                continue;
            }
            if (sim_lane_listed(lanes.movement, lanes.movement_count, exit)) {
                into = true;
            } else {
                elsewhere = true;
            }
        }
    }
    if (!into) {
        return sim_agent_fits_any(env, agent, lanes.movement, lanes.movement_count) ? -1 : 0;
    }
    if (elsewhere) {
        return -1;
    }
    int siblings[SIM_RED_LIGHT_LANE_CAPACITY];
    int sibling_count = sim_red_light_siblings(env, &lanes, siblings);
    return sim_agent_fits_sibling(env, agent, siblings, sibling_count, false) ? -1 : 1;
}

/* The movement of an agent that crossed red light `light`'s line on a lane that did not decide: 1 the light counts,
 * 0 it does not, -1 not known yet (the rule's list above). */
static int sim_red_light_pending_verdict(Drive *env, const Agent *agent, const SimRedLightFootprint *footprint,
                                         int light) {
    TrafficControlElement *tc = &env->traffic_elements[light];
    StopLineFrame frame;
    if (!compute_stop_line_frame(tc, &frame)) {
        return 0;
    }
    SimRedLightLanes lanes;
    sim_red_light_lanes(env, tc, &frame, &lanes);
    int lane = agent->current_lane_idx;
    float dx = agent->sim_x - frame.mid_x;
    float dy = agent->sim_y - frame.mid_y;
    float dz = agent->sim_z - (tc->stop_line[2] + tc->stop_line[5]) * 0.5f;
    if (dx * dx + dy * dy > RED_LIGHT_TRIGGER_DIST_SQ || fabsf(dz) > Z_BUFFER) {
        return sim_lane_listed(lanes.movement, lanes.movement_count, lane) ? 1 : 0; /* left the light's area undecided */
    }
    if (dx * frame.along_x + dy * frame.along_y <= 0.0f) {
        return sim_footprint_on_line(footprint, tc) ? -1 : 0; /* at the line still, or backed off it */
    }
    if (lane == -1) {
        return 1; /* past a red line it crossed, off the lanes */
    }
    /* the light's movement, or another red light's from the same lanes, against one that is not red or has no light */
    int siblings[SIM_RED_LIGHT_LANE_CAPACITY];
    int sibling_count = sim_red_light_siblings(env, &lanes, siblings);
    bool on_red = sim_agent_fits_any(env, agent, lanes.movement, lanes.movement_count)
        || sim_agent_fits_sibling(env, agent, siblings, sibling_count, true);
    bool on_other = sim_agent_fits_sibling(env, agent, siblings, sibling_count, false);
    if (on_red != on_other) {
        return on_red ? 1 : 0;
    }
    return -1; /* both (the movements overlap right past the line) or neither yet */
}

/* The entry of Agent.red_light_lines that holds light, judged or undecided; for light -1 a free one. -1: none. */
static int sim_red_light_entry(const short *lines, int light) {
    for (int k = 0; k < RED_LIGHT_LINE_CAPACITY; k++) {
        if (lines[k] == light + 1 || lines[k] == -(light + 1)) {
            return k;
        }
    }
    return -1;
}

static bool check_red_light_by_lane(Drive *env, int agent_idx) {
    Agent *agent = &env->agents[agent_idx];
    const SimTrafficSnapshot *lists = sim_step_traffic_lists(sim_fast_env_for(env));
    int latched = agent->red_light_latched_idx;
    if (latched == -1 && lists != NULL && lists->red_count == 0) {
        return false;
    }
    SimRedLightFootprint footprint = sim_red_light_footprint(env, agent);
    if (latched >= 0 && sim_footprint_on_line(&footprint, &env->traffic_elements[latched])) {
        return false; /* the light that counted: one violation per stay on its line, as in the reference */
    }
    bool holds_lines = latched == SIM_RED_LIGHT_LATCH_LINES;
    /* nothing is judged at the first check after a reset, nor as the footprint leaves the line of a light that counted
     * (the reference: an overlapping red line takes over the latch without a second violation) */
    bool judges = latched == -1 || holds_lines;
    short lines[RED_LIGHT_LINE_CAPACITY] = {0};
    if (holds_lines) {
        memcpy(lines, agent->red_light_lines, sizeof lines);
        for (int k = 0; k < RED_LIGHT_LINE_CAPACITY; k++) {
            if (lines[k] >= 0) {
                continue;
            }
            int light = -lines[k] - 1;
            int verdict = sim_red_light_pending_verdict(env, agent, &footprint, light);
            if (verdict > 0) {
                agent->red_light_latched_idx = light;
                return true;
            }
            if (verdict == 0) {
                lines[k] = (short) (light + 1);
            }
        }
    }
    /* every red line under the footprint: one the agent does not hold yet has just come under it */
    unsigned int under = 0; /* bit k: the line of entry k */
    for (int position = 0;;) {
        int light = lists != NULL ? sim_next_red_line(env, agent, &footprint, lists, &position)
                                  : sim_next_red_line_unlisted(env, agent, &footprint, &position);
        if (light == -1) {
            break;
        }
        int entry = sim_red_light_entry(lines, light);
        if (entry == -1) {
            int verdict = 0;
            if (judges) {
                /* off the lanes: the reference's verdict */
                verdict = agent->current_lane_idx == -1 ? 1 : sim_red_light_line_verdict(env, agent, light);
            }
            if (verdict > 0) {
                agent->red_light_latched_idx = light;
                return true;
            }
            entry = light < INT16_MAX ? sim_red_light_entry(lines, -1) : -1;
            if (entry == -1) {
                continue; /* no room for it: judged again at the next step */
            }
            lines[entry] = (short) (verdict < 0 ? -(light + 1) : light + 1);
        }
        under |= 1u << entry;
    }
    if (!holds_lines && under == 0) {
        agent->red_light_latched_idx = -1;
        return false;
    }
    bool holds = false;
    for (int k = 0; k < RED_LIGHT_LINE_CAPACITY; k++) {
        if (lines[k] > 0 && (under & (1u << k)) == 0) {
            lines[k] = 0; /* judged, and the footprint is off its line */
        }
        holds |= lines[k] != 0;
    }
    if (holds) {
        memcpy(agent->red_light_lines, lines, sizeof lines);
    }
    agent->red_light_latched_idx = holds ? SIM_RED_LIGHT_LATCH_LINES : -1;
    return false;
}

static bool check_red_light_violation(Drive *env, int agent_idx) {
    const SimFastEnv *context = t_sim_fast_env;
    bool eval_semantics = (env->eval_mode && !env->eval_training_render) || env->cosim_eval_semantics;
    if (context != NULL && context->env == env && context->red_light_rule == SIM_RED_LIGHT_RULE_LANES
        && !eval_semantics) {
        return check_red_light_by_lane(env, agent_idx);
    }
    return check_red_light_violation_lines(env, agent_idx);
}

/* drive.h reset_agent_state, and with the rule by lane the latch's fresh mark (above). An agent is reset inside a
 * call for its sub-environment, so the thread's context is its own. */
static void reset_agent_state(Agent *agent) {
    reset_agent_state_reference(agent);
    const SimFastEnv *context = t_sim_fast_env;
    if (context != NULL && context->red_light_rule == SIM_RED_LIGHT_RULE_LANES) {
        agent->red_light_latched_idx = SIM_RED_LIGHT_LATCH_FRESH;
    }
}

/* drive.h find_stop_sign_standstill over traffic->ss_* */
SIM_AVX512 static SIM_FORCE_INLINE int find_stop_sign_standstill_avx512(
    Agent *agent,
    const SimTrafficSnapshot *traffic) {
    if (agent->sim_speed >= STOP_SIGN_STOP_SPEED_MPS || traffic->ss_count == 0) {
        return -1;
    }
    const __m512 agent_x = _mm512_set1_ps(agent->sim_x);
    const __m512 agent_y = _mm512_set1_ps(agent->sim_y);
    const __m512 agent_z = _mm512_set1_ps(agent->sim_z);
    const __m512 prox_dist_sq = _mm512_set1_ps(STOP_SIGN_PROXIMITY_DIST_SQ);
    const __m512 z_buffer = _mm512_set1_ps(Z_BUFFER);
    for (int j = 0; j < traffic->ss_count; j += 16) {
        int remaining = traffic->ss_count - j;
        __mmask16 in_list = remaining >= 16 ? (__mmask16) 0xFFFF : (__mmask16) ((1u << remaining) - 1u);
        __m512 dx = _mm512_sub_ps(agent_x, _mm512_load_ps(traffic->ss_mid_x + j));
        __m512 dy = _mm512_sub_ps(agent_y, _mm512_load_ps(traffic->ss_mid_y + j));
        __m512 dist_sq = _mm512_add_ps(_mm512_mul_ps(dx, dx), _mm512_mul_ps(dy, dy));
        __mmask16 near_xy = _mm512_cmp_ps_mask(dist_sq, prox_dist_sq, _CMP_NGT_UQ);
        __mmask16 near_z = _mm512_cmp_ps_mask(
            _mm512_abs_ps(_mm512_sub_ps(agent_z, _mm512_load_ps(traffic->ss_mid_z + j))), z_buffer, _CMP_NGT_UQ);
        unsigned int candidates = (unsigned int) (in_list & near_xy & near_z);
        while (candidates != 0) {
            int lane = __builtin_ctz(candidates);
            candidates &= candidates - 1;
            StopLineFrame frame = traffic->ss_frame[j + lane];
            if (check_agent_in_stop_sign_box(agent, &frame)) {
                return traffic->ss_index[j + lane];
            }
        }
    }
    return -1;
}

/* drive.h find_stop_sign_target over traffic->ss_*; *target_slot_out receives the snapshot slot (>= 0) when found. */
SIM_AVX512 static SIM_FORCE_INLINE int find_stop_sign_target_avx512(
    Agent *agent,
    const SimTrafficSnapshot *traffic,
    int *target_slot_out) {
    *target_slot_out = -1;
    if (agent->sim_speed_signed < -STOP_SIGN_REVERSING_SPEED_MPS || traffic->ss_count == 0) {
        return -1;
    }
    int target_idx = -1;
    float target_dist_sq = STOP_SIGN_PROXIMITY_DIST_SQ;
    const __m512 agent_x = _mm512_set1_ps(agent->sim_x);
    const __m512 agent_y = _mm512_set1_ps(agent->sim_y);
    const __m512 agent_z = _mm512_set1_ps(agent->sim_z);
    const __m512 z_buffer = _mm512_set1_ps(Z_BUFFER);
    const __m512i last_failed = _mm512_set1_epi32(agent->stop_sign_last_failed_idx);
    for (int j = 0; j < traffic->ss_count; j += 16) {
        int remaining = traffic->ss_count - j;
        __mmask16 in_list = remaining >= 16 ? (__mmask16) 0xFFFF : (__mmask16) ((1u << remaining) - 1u);
        __mmask16 not_failed = _mm512_cmpneq_epi32_mask(_mm512_load_si512(traffic->ss_index + j), last_failed);
        __mmask16 near_z = _mm512_cmp_ps_mask(
            _mm512_abs_ps(_mm512_sub_ps(agent_z, _mm512_load_ps(traffic->ss_mid_z + j))), z_buffer, _CMP_NGT_UQ);
        __m512 dx_v = _mm512_sub_ps(agent_x, _mm512_load_ps(traffic->ss_mid_x + j));
        __m512 dy_v = _mm512_sub_ps(agent_y, _mm512_load_ps(traffic->ss_mid_y + j));
        __m512 dist_sq_v = _mm512_add_ps(_mm512_mul_ps(dx_v, dx_v), _mm512_mul_ps(dy_v, dy_v));
        __mmask16 closer = _mm512_cmp_ps_mask(dist_sq_v, _mm512_set1_ps(target_dist_sq), _CMP_NGE_UQ);
        unsigned int candidates = (unsigned int) (in_list & not_failed & near_z & closer);
        while (candidates != 0) {
            int lane = __builtin_ctz(candidates);
            candidates &= candidates - 1;
            int k = j + lane;
            const StopLineFrame *frame = &traffic->ss_frame[k];
            float dx = agent->sim_x - frame->mid_x;
            float dy = agent->sim_y - frame->mid_y;
            float dist_sq = dx * dx + dy * dy;
            if (dist_sq >= target_dist_sq) {
                continue;
            }
            if (fabsf(compute_heading_diff(agent->sim_heading, traffic->ss_heading[k]))
                > STOP_SIGN_APPROACH_HEADING_THRESHOLD) {
                continue;
            }
            float along = dx * frame->along_x + dy * frame->along_y;
            float across = dx * frame->along_y - dy * frame->along_x;
            if (along > STOP_SIGN_AFFECTED_BOX_SCALE * STOP_SIGN_TRIGGER_HALF_DEPTH_M
                || fabsf(across) > STOP_SIGN_AFFECTED_BOX_SCALE * frame->half_len) {
                continue;
            }
            target_idx = traffic->ss_index[k];
            target_dist_sq = dist_sq;
            *target_slot_out = k;
        }
    }
    return target_idx;
}

SIM_AVX512 static bool update_stop_sign_state_avx512(Drive *env, int agent_idx, const SimTrafficSnapshot *traffic) {
    Agent *agent = &env->agents[agent_idx];
    if (traffic->ss_count == 0 && agent->stop_sign_last_failed_idx < 0 && agent->stop_sign_standstill_idx < 0
        && agent->stop_sign_target_idx < 0) {
        return false;
    }
    StopLineFrame frame = {0};
    if (agent->stop_sign_last_failed_idx >= 0
        && stop_sign_beyond_proximity(env, agent, agent->stop_sign_last_failed_idx)) {
        agent->stop_sign_last_failed_idx = -1;
    }
    if (agent->stop_sign_standstill_idx >= 0
        && stop_sign_beyond_proximity(env, agent, agent->stop_sign_standstill_idx)) {
        agent->stop_sign_standstill_idx = -1;
    }
    if (agent->stop_sign_target_idx >= 0 && stop_sign_beyond_proximity(env, agent, agent->stop_sign_target_idx)) {
        agent->stop_sign_target_idx = -1;
        agent->stop_sign_stop_completed = 0;
    }
    int target_slot = -1;
    if (agent->stop_sign_target_idx < 0 || !agent->stop_sign_stop_completed) {
        int standstill_idx = find_stop_sign_standstill_avx512(agent, traffic);
        if (standstill_idx >= 0) {
            agent->stop_sign_standstill_idx = standstill_idx;
        }
        int found_slot = -1;
        int target_idx = find_stop_sign_target_avx512(agent, traffic, &found_slot);
        if (target_idx >= 0) {
            target_slot = found_slot;
            if (target_idx != agent->stop_sign_target_idx) {
                agent->stop_sign_target_idx = target_idx;
                agent->stop_sign_stop_completed = target_idx == agent->stop_sign_standstill_idx;
            }
        }
        if (agent->stop_sign_target_idx < 0) {
            return false;
        }
    }
    if (target_slot >= 0) {
        frame = traffic->ss_frame[target_slot];
    } else {
        compute_stop_line_frame(&env->traffic_elements[agent->stop_sign_target_idx], &frame);
    }
    if (!agent->stop_sign_stop_completed && agent->sim_speed < STOP_SIGN_STOP_SPEED_MPS
        && check_agent_in_stop_sign_box(agent, &frame)) {
        agent->stop_sign_stop_completed = 1;
    }
    if (agent->stop_sign_stop_completed) {
        return false;
    }
    float abs_lateral_m;
    if (!segment_crosses_stop_line_frame(
            &frame,
            agent->prev_x,
            agent->prev_y,
            agent->sim_x,
            agent->sim_y,
            &abs_lateral_m)
        || abs_lateral_m > frame.half_len + STOP_SIGN_LATERAL_EXTENSION_M) {
        return false;
    }
    agent->stop_sign_last_failed_idx = agent->stop_sign_target_idx;
    agent->stop_sign_target_idx = -1;
    return true;
}

static bool update_stop_sign_state(Drive *env, int agent_idx) {
    const SimTrafficSnapshot *lists = sim_step_traffic_lists(sim_fast_env_for(env));
    if (lists != NULL) {
        return update_stop_sign_state_avx512(env, agent_idx, lists);
    }
    return update_stop_sign_state_reference(env, agent_idx);
}

/* ---- update_agent_z --------------------------------------------------------------------------------------------- */

/* The end of drive.h update_agent_z for the neighbours it found: their distances and heights in list order (count of
 * them, at least 1; both arrays readable up to the next multiple of 16 entries). The reference sorts the neighbours
 * by distance with qsort and averages the heights of the first Z_NUM_PT_AVG in that order, so the order decides the
 * float sum. glibc's qsort is a merge sort here (stable), and for distances without a NaN a stable sort's result is
 * given by each element's place: the number of smaller distances plus the number of equal ones in front of it. Up
 * to 32 neighbours get their places from vector compares (16 distances per compare) and their heights are stored at
 * those places; that replaces the sort's calls of the comparison function through a pointer, which mispredicted
 * about ten branches per agent and step (perf, 2026-11-25). More neighbours, or a NaN among the distances (the
 * comparison function calls it equal to everything, and what a merge sort makes of that is its own business), go
 * through qsort as in the reference. tests/env/test_fast_observations.cpp compares the two on lists with ties, NaN
 * and every length; it would fail with a C library whose qsort were not stable. */
SIM_AVX512 static float sim_average_nearest_z(const float *dist, const float *z, int count) {
    enum { VECTOR_SORT_MAX = 32 };
    int check_count = (count < Z_NUM_PT_AVG) ? count : Z_NUM_PT_AVG;
    float sorted_z[VECTOR_SORT_MAX];
    int sorted = 0;
    if (count <= VECTOR_SORT_MAX) {
        __mmask16 in_low = count >= 16 ? (__mmask16) 0xFFFF : (__mmask16) ((1u << count) - 1u);
        __mmask16 in_high = count > 16 ? (__mmask16) ((1u << (count - 16)) - 1u) : (__mmask16) 0;
        __m512 low = _mm512_maskz_loadu_ps(in_low, dist);
        __m512 high = _mm512_maskz_loadu_ps(in_high, dist + 16);
        __mmask16 unordered = _mm512_mask_cmp_ps_mask(in_low, low, low, _CMP_UNORD_Q)
                              | _mm512_mask_cmp_ps_mask(in_high, high, high, _CMP_UNORD_Q);
        if (unordered == 0) {
            for (int i = 0; i < count; i++) {
                __m512 own = _mm512_set1_ps(dist[i]);
                unsigned int smaller = (unsigned int) _mm512_mask_cmp_ps_mask(in_low, low, own, _CMP_LT_OQ)
                                       | ((unsigned int) _mm512_mask_cmp_ps_mask(in_high, high, own, _CMP_LT_OQ) << 16);
                unsigned int equal = (unsigned int) _mm512_mask_cmp_ps_mask(in_low, low, own, _CMP_EQ_OQ)
                                     | ((unsigned int) _mm512_mask_cmp_ps_mask(in_high, high, own, _CMP_EQ_OQ) << 16);
                unsigned int in_front = i >= 32 ? 0xFFFFFFFFu : (1u << i) - 1u;
                int place = __builtin_popcount(smaller) + __builtin_popcount(equal & in_front);
                sorted_z[place] = z[i];
            }
            sorted = 1;
        }
    }
    float sum_z = 0.0f;
    if (sorted) {
        for (int i = 0; i < check_count; i++) {
            sum_z += sorted_z[i];
        }
    } else {
        /* reference, unchanged (the comparison reads only euclidean_dis, the sum only z) */
        DepthPoint neighbors[count];
        for (int i = 0; i < count; i++) {
            neighbors[i] = (DepthPoint) {0.0f, dist[i], z[i]};
        }
        qsort(neighbors, count, sizeof(DepthPoint), compare_depthpoint);
        for (int i = 0; i < check_count; i++) {
            sum_z += neighbors[i].z;
        }
    }
    return sum_z / check_count;
}

/* drive.h update_agent_z on the side table's blocks of points (sim/fast_map.h grid_blocks): the entities of the
 * 3 x 3 cells in the reference's list order (get_neighbors_entities: at most MAX_LISTED), 16 points at a time.
 * The reference keeps the points within Z_BUFFER of the agent's height twice, all of them and those of the agent's
 * current lane, and uses the lane's when there are any; here both lists are written by compressing each vector's
 * kept lanes behind the list (the lanes stay in order). Each lane computes the reference's dz, dx, dy and
 * sqrtf(dx * dx + dy * dy + dz * dz) with the same operations in the same order (a vector square root is the scalar
 * one's result), and fabsf(dz) < Z_BUFFER is false for a NaN in both forms. The scalar loop had two data-dependent
 * branches per point. */
SIM_AVX512 static void update_agent_z_fast(Drive *env, Agent *agent, const SimFastMap *map) {
    static const int z_offsets[Z_QUERY_CELL_COUNT][2]
        = {{-1, -1}, {0, -1}, {1, -1}, {-1, 0}, {0, 0}, {1, 0}, {-1, 1}, {0, 1}, {1, 1}};
    enum { MAX_LISTED = MAX_ENTITIES_PER_CELL * Z_QUERY_CELL_COUNT };
    int index = get_grid_index(env, agent->sim_x, agent->sim_y);
    if (index == -1) {
        return;
    }
    const GridMap *grid = env->grid_map;
    int cell_x = index % grid->grid_cols;
    int cell_y = index / grid->grid_cols;
    /* distance and height of the kept points: all of them, and the current lane's; 16 spare entries, because whole
     * vectors are stored */
    float all_dist[MAX_LISTED + 16];
    float all_z[MAX_LISTED + 16];
    float lane_dist[MAX_LISTED + 16];
    float lane_z[MAX_LISTED + 16];
    int all_count = 0;
    int lane_count = 0;
    int listed = 0;
    const __m512 agent_x = _mm512_set1_ps(agent->sim_x);
    const __m512 agent_y = _mm512_set1_ps(agent->sim_y);
    const __m512 agent_z = _mm512_set1_ps(agent->sim_z);
    const __m512 z_buffer = _mm512_set1_ps(Z_BUFFER);
    const __m512i current_lane = _mm512_set1_epi32(agent->current_lane_idx);
    for (int i = 0; i < Z_QUERY_CELL_COUNT; i++) {
        int nx = cell_x + z_offsets[i][0];
        int ny = cell_y + z_offsets[i][1];
        if (nx < 0 || nx >= grid->grid_cols || ny < 0 || ny >= grid->grid_rows) {
            continue;
        }
        int neighbor_idx = ny * grid->grid_cols + nx;
        int count = grid->cell_entities_count[neighbor_idx];
        int free_entries = MAX_LISTED - listed;
        int take = count < free_entries ? count : free_entries; /* the reference's list holds at most MAX_LISTED */
        if (take <= 0) {
            continue;
        }
        listed += take;
        /* the cell's block of the side table: its points' x, y, z and entity indices, `count` of each */
        const float *block = map->grid_blocks + 4 * (size_t) (grid->cells[neighbor_idx] - grid->entity_pool);
        for (int j = 0; j < take; j += 16) {
            int remaining = take - j;
            __mmask16 in_list = remaining >= 16 ? (__mmask16) 0xFFFF : (__mmask16) ((1u << remaining) - 1u);
            __m512 point_z = _mm512_loadu_ps(block + 2 * count + j);
            __m512 dz = _mm512_sub_ps(agent_z, point_z);
            __mmask16 within = _mm512_mask_cmp_ps_mask(in_list, _mm512_abs_ps(dz), z_buffer, _CMP_LT_OQ);
            __m512 dx = _mm512_sub_ps(agent_x, _mm512_loadu_ps(block + j));
            __m512 dy = _mm512_sub_ps(agent_y, _mm512_loadu_ps(block + count + j));
            __m512 dist = _mm512_sqrt_ps(
                _mm512_add_ps(_mm512_add_ps(_mm512_mul_ps(dx, dx), _mm512_mul_ps(dy, dy)), _mm512_mul_ps(dz, dz)));
            __mmask16 on_lane = within & _mm512_cmpeq_epi32_mask(
                                             _mm512_loadu_si512((const void *) (block + 3 * count + j)), current_lane);
            _mm512_storeu_ps(all_dist + all_count, _mm512_maskz_compress_ps(within, dist));
            _mm512_storeu_ps(all_z + all_count, _mm512_maskz_compress_ps(within, point_z));
            all_count += __builtin_popcount(within);
            _mm512_storeu_ps(lane_dist + lane_count, _mm512_maskz_compress_ps(on_lane, dist));
            _mm512_storeu_ps(lane_z + lane_count, _mm512_maskz_compress_ps(on_lane, point_z));
            lane_count += __builtin_popcount(on_lane);
        }
    }
    if (listed <= 0) {
        return;
    }
    /* the reference's neighbours: the current lane's points if it has any within Z_BUFFER, else all of them */
    int neighbor_count = lane_count > 0 ? lane_count : all_count;
    if (neighbor_count <= 0) {
        return;
    }
    agent->sim_z = lane_count > 0 ? sim_average_nearest_z(lane_dist, lane_z, neighbor_count)
                                  : sim_average_nearest_z(all_dist, all_z, neighbor_count);
}

static void update_agent_z(Drive *env, Agent *agent) {
    SimFastEnv *fast = sim_fast_env_for(env);
    if (fast == NULL || fast->map == NULL) {
        update_agent_z_reference(env, agent);
        return;
    }
    update_agent_z_fast(env, agent, fast->map);
}

/* ---- find_lane_and_offroad -------------------------------------------------------------------------------------- */

/* drive.h scan_lane_segment_range, 16 segments at a time: lane_segment_distance_sq for the segments first .. last of the
 * element whose point 0 is x[0], y[0], z[0] (the side table's point arrays, readable 32 entries past the element), then
 * the reference's choice, the first segment with the smallest distance among those within Z_BUFFER of the agent's height.
 * A lane lists 3 to 4 segments per window on average and a full scan has about 13 (counted 2026-11-24), so this is
 * usually one vector step in place of a loop with a division and three hard-to-predict branches per segment.
 * Each lane computes what the scalar function computes for its segment, with the same operations in the same order
 * (no FMA in this unit), and the ordered comparisons choose the result as the function's ifs do, also for a NaN. A
 * segment whose distance is a NaN is never chosen (the reference's `dist_sq < *min_dist_sq` is false for it). */
SIM_AVX512 static SIM_FORCE_INLINE void sim_scan_lane_segment_range_avx512(
    const float *x,
    const float *y,
    const float *z,
    const Agent *agent,
    int seg_first,
    int seg_last,
    int *closest_seg_idx,
    float *min_dist_sq,
    float *closest_cross) {
    int best_idx = 0;
    float best_dist_sq = 1e18f;
    float best_cross = 0.0f;
    const __m512 agent_x = _mm512_set1_ps(agent->sim_x);
    const __m512 agent_y = _mm512_set1_ps(agent->sim_y);
    const __m512 agent_z = _mm512_set1_ps(agent->sim_z);
    const __m512 z_buffer = _mm512_set1_ps(Z_BUFFER);
    const __m512 infinity_v = _mm512_set1_ps(INFINITY);
    for (int seg = seg_first; seg <= seg_last; seg += 16) {
        int remaining = seg_last - seg + 1;
        __mmask16 in_range = remaining >= 16 ? (__mmask16) 0xFFFF : (__mmask16) ((1u << remaining) - 1u);
        /* scan_lane_segment_range: fabsf(points[seg].z - agent->sim_z) > Z_BUFFER skips the segment */
        __mmask16 near_z = in_range & _mm512_cmp_ps_mask(
                                          _mm512_abs_ps(_mm512_sub_ps(_mm512_loadu_ps(z + seg), agent_z)), z_buffer,
                                          _CMP_NGT_UQ);
        if (near_z == 0) {
            continue;
        }
        __m512 start_x = _mm512_loadu_ps(x + seg);
        __m512 start_y = _mm512_loadu_ps(y + seg);
        __m512 end_x = _mm512_loadu_ps(x + seg + 1);
        __m512 end_y = _mm512_loadu_ps(y + seg + 1);
        __m512 seg_dx = _mm512_sub_ps(end_x, start_x);
        __m512 seg_dy = _mm512_sub_ps(end_y, start_y);
        __m512 seg_length_sq = _mm512_add_ps(_mm512_mul_ps(seg_dx, seg_dx), _mm512_mul_ps(seg_dy, seg_dy));
        __m512 to_agent_x = _mm512_sub_ps(agent_x, start_x);
        __m512 to_agent_y = _mm512_sub_ps(agent_y, start_y);
        __m512 cross = _mm512_sub_ps(_mm512_mul_ps(seg_dx, to_agent_y), _mm512_mul_ps(seg_dy, to_agent_x));
        __m512 from_start_sq
            = _mm512_add_ps(_mm512_mul_ps(to_agent_x, to_agent_x), _mm512_mul_ps(to_agent_y, to_agent_y));
        __m512 t = _mm512_div_ps(
            _mm512_add_ps(_mm512_mul_ps(to_agent_x, seg_dx), _mm512_mul_ps(to_agent_y, seg_dy)), seg_length_sq);
        __m512 dxe = _mm512_sub_ps(agent_x, end_x);
        __m512 dye = _mm512_sub_ps(agent_y, end_y);
        __m512 from_end_sq = _mm512_add_ps(_mm512_mul_ps(dxe, dxe), _mm512_mul_ps(dye, dye));
        __m512 on_segment_sq = _mm512_div_ps(_mm512_mul_ps(cross, cross), seg_length_sq);
        /* seg_length_sq <= 1e-6f or t <= 0: the start point; t >= 1: the end point; else the foot of the perpendicular */
        __mmask16 at_start = _mm512_cmp_ps_mask(seg_length_sq, _mm512_set1_ps(1e-6f), _CMP_LE_OQ)
                             | _mm512_cmp_ps_mask(t, _mm512_setzero_ps(), _CMP_LE_OQ);
        __mmask16 at_end = _mm512_cmp_ps_mask(t, _mm512_set1_ps(1.0f), _CMP_GE_OQ);
        __m512 dist_sq = _mm512_mask_mov_ps(_mm512_mask_mov_ps(on_segment_sq, at_end, from_end_sq), at_start,
                                            from_start_sq);
        /* the first segment of the vector with its smallest distance; segments out of range, skipped, or with a
         * NaN distance never win */
        __mmask16 candidates = near_z & _mm512_cmp_ps_mask(dist_sq, dist_sq, _CMP_ORD_Q);
        __m512 considered = _mm512_mask_mov_ps(infinity_v, candidates, dist_sq);
        float vector_min = _mm512_reduce_min_ps(considered);
        if (vector_min < best_dist_sq) {
            __mmask16 holds_min = candidates & _mm512_cmp_ps_mask(considered, _mm512_set1_ps(vector_min), _CMP_EQ_OQ);
            int lane = __builtin_ctz((unsigned int) holds_min);
            float cross_values[16];
            _mm512_storeu_ps(cross_values, cross);
            best_dist_sq = vector_min;
            best_idx = seg + lane;
            best_cross = cross_values[lane];
        }
    }
    *closest_seg_idx = best_idx;
    *min_dist_sq = best_dist_sq;
    *closest_cross = best_cross;
}

/* drive.h find_closest_lane_segment on the side table's element and points (x, y, z: the element's points in the side
 * table's three arrays) */
SIM_AVX512 static SIM_FORCE_INLINE bool sim_find_closest_lane_segment(
    const SimRoadElement *element,
    const float *x,
    const float *y,
    const float *z,
    const Agent *agent,
    const LaneQueryEntry *entry,
    float window_margin_m,
    float max_distance_m,
    int *closest_seg_idx,
    float *min_dist_sq,
    float *closest_cross) {
    sim_scan_lane_segment_range_avx512(
        x,
        y,
        z,
        agent,
        entry->seg_first,
        entry->seg_last,
        closest_seg_idx,
        min_dist_sq,
        closest_cross);
    float unlisted_reach_m = window_margin_m - element->max_segment_half_length_m - LANE_SCAN_GUARD_MARGIN_M;
    float listed_dist_m = *min_dist_sq < 1e18f ? sqrtf(*min_dist_sq) : 1e9f;
    if (listed_dist_m < unlisted_reach_m) {
        return true;
    }
    if (unlisted_reach_m > max_distance_m && listed_dist_m > max_distance_m) {
        return false;
    }
    sim_scan_lane_segment_range_avx512(
        x, y, z, agent, 0, element->segment_size - 2, closest_seg_idx, min_dist_sq, closest_cross);
    return true;
}

/* drive.h road_edge_segment_crosses_agent on the side table's points */
static bool sim_road_edge_segment_crosses_agent(const SimRoadPoint *points, int geometry_idx, Agent *agent) {
    if (fabsf(points[geometry_idx].z - agent->sim_z) > Z_BUFFER) {
        return false;
    }
    return check_segment_crosses_moving_box(
        points[geometry_idx].x,
        points[geometry_idx].y,
        points[geometry_idx + 1].x,
        points[geometry_idx + 1].y,
        agent);
}

/* The first entry of a cell's lane query list whose road-edge segment the agent's sweep crosses
 * (road_edge_segment_crosses_agent), or entry_count: where the reference's loops over the list stop. first_query is
 * the list's position in grid->lane_query_pool (and in map->query_edge).
 *
 * The reference tests one segment at a time: its height against the agent's, then check_segment_crosses_moving_box,
 * which first projects the segment's two end points into the agent's previous and current frame and returns false
 * when all four lie beyond one face of its box. Nearly every segment of a window ends there (the window is 25 m wide,
 * the box a car). Here that part runs for 16 entries at a time, with the reference's operations in its order (see
 * the file comment), and only the segments it does not rule out get the reference's function, in list order. The
 * vector minimum and maximum differ from fminf and fmaxf only for a NaN and in the sign of a zero; a zero's sign
 * does not change a comparison, and an entry with a NaN among its eight coordinates is not ruled out here, so the
 * reference's function decides it. */
SIM_AVX512 static SIM_FORCE_INLINE int sim_first_crossing_edge(
    const SimFastMap *map,
    const LaneQueryEntry *entries,
    int first_query,
    int entry_count,
    Agent *agent) {
    const uint32_t *query_edge = map->query_edge + first_query;
    float half_length = agent->sim_length / 2.0f, half_width = agent->sim_width / 2.0f;
    const __m512 prev_x = _mm512_set1_ps(agent->prev_x);
    const __m512 prev_y = _mm512_set1_ps(agent->prev_y);
    const __m512 prev_cos = _mm512_set1_ps(agent->prev_cos_heading);
    const __m512 prev_sin = _mm512_set1_ps(agent->prev_sin_heading);
    const __m512 cur_x = _mm512_set1_ps(agent->sim_x);
    const __m512 cur_y = _mm512_set1_ps(agent->sim_y);
    const __m512 cur_cos = _mm512_set1_ps(agent->cos_heading);
    const __m512 cur_sin = _mm512_set1_ps(agent->sin_heading);
    const __m512 agent_z = _mm512_set1_ps(agent->sim_z);
    const __m512 z_buffer = _mm512_set1_ps(Z_BUFFER);
    const __m512 half_length_v = _mm512_set1_ps(half_length);
    const __m512 half_width_v = _mm512_set1_ps(half_width);
    const __m512 minus_half_length = _mm512_set1_ps(-half_length);
    const __m512 minus_half_width = _mm512_set1_ps(-half_width);
    const __m512 sign_bit = _mm512_set1_ps(-0.0f);
    const __m512i not_an_edge = _mm512_set1_epi32((int) SIM_QUERY_NOT_AN_EDGE);
    const __m512i one = _mm512_set1_epi32(1);
    /* floats 0, 2, .. 14 of the first operand, then of the second: the x of 16 (x, y) pairs; the odd ones: the y */
    const __m512i even_floats = _mm512_set_epi32(30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);
    const __m512i odd_floats = _mm512_set_epi32(31, 29, 27, 25, 23, 21, 19, 17, 15, 13, 11, 9, 7, 5, 3, 1);
    for (int base = 0; base < entry_count; base += 16) {
        int remaining = entry_count - base;
        __mmask16 in_list = remaining >= 16 ? (__mmask16) 0xFFFF : (__mmask16) ((1u << remaining) - 1u);
        __m512i point = _mm512_maskz_loadu_epi32(in_list, query_edge + base);
        __mmask16 edges = in_list & _mm512_cmpneq_epi32_mask(point, not_an_edge);
        if (edges == 0) {
            continue;
        }
        /* road_edge_segment_crosses_agent: fabsf(points[seg].z - agent->sim_z) > Z_BUFFER rules the segment out */
        __m512 z = _mm512_mask_i32gather_ps(_mm512_setzero_ps(), edges, point, map->edge_z, 4);
        __mmask16 near_z
            = edges & _mm512_cmp_ps_mask(_mm512_abs_ps(_mm512_sub_ps(z, agent_z)), z_buffer, _CMP_NGT_UQ);
        if (near_z == 0) {
            continue;
        }
        /* the end points a = point seg and b = point seg + 1: x and y as one 64-bit gather element each */
        __m512i next_point = _mm512_add_epi32(point, one);
        __m512 a_low = _mm512_castsi512_ps(_mm512_mask_i32gather_epi64(
            _mm512_setzero_si512(), (__mmask8) near_z, _mm512_castsi512_si256(point), map->edge_xy, 8));
        __m512 a_high = _mm512_castsi512_ps(_mm512_mask_i32gather_epi64(
            _mm512_setzero_si512(), (__mmask8) (near_z >> 8), _mm512_extracti64x4_epi64(point, 1), map->edge_xy, 8));
        __m512 b_low = _mm512_castsi512_ps(_mm512_mask_i32gather_epi64(
            _mm512_setzero_si512(), (__mmask8) near_z, _mm512_castsi512_si256(next_point), map->edge_xy, 8));
        __m512 b_high = _mm512_castsi512_ps(_mm512_mask_i32gather_epi64(
            _mm512_setzero_si512(), (__mmask8) (near_z >> 8), _mm512_extracti64x4_epi64(next_point, 1), map->edge_xy,
            8));
        __m512 ax = _mm512_permutex2var_ps(a_low, even_floats, a_high);
        __m512 ay = _mm512_permutex2var_ps(a_low, odd_floats, a_high);
        __m512 bx = _mm512_permutex2var_ps(b_low, even_floats, b_high);
        __m512 by = _mm512_permutex2var_ps(b_low, odd_floats, b_high);
        /* project_point_to_local: dx = x - centre_x, dy = y - centre_y; local_x = dx * cos + dy * sin;
         * local_y = -dx * sin + dy * cos */
#define SIM_PROJECT(px, py, centre_x, centre_y, cos_v, sin_v, out_x, out_y)                                          \
    do {                                                                                                               \
        __m512 dx_ = _mm512_sub_ps(px, centre_x);                                                                      \
        __m512 dy_ = _mm512_sub_ps(py, centre_y);                                                                      \
        out_x = _mm512_add_ps(_mm512_mul_ps(dx_, cos_v), _mm512_mul_ps(dy_, sin_v));                                   \
        out_y = _mm512_add_ps(_mm512_mul_ps(_mm512_xor_ps(dx_, sign_bit), sin_v), _mm512_mul_ps(dy_, cos_v));          \
    } while (0)
        __m512 a_prev_x, a_prev_y, b_prev_x, b_prev_y, a_cur_x, a_cur_y, b_cur_x, b_cur_y;
        SIM_PROJECT(ax, ay, prev_x, prev_y, prev_cos, prev_sin, a_prev_x, a_prev_y);
        SIM_PROJECT(bx, by, prev_x, prev_y, prev_cos, prev_sin, b_prev_x, b_prev_y);
        SIM_PROJECT(ax, ay, cur_x, cur_y, cur_cos, cur_sin, a_cur_x, a_cur_y);
        SIM_PROJECT(bx, by, cur_x, cur_y, cur_cos, cur_sin, b_cur_x, b_cur_y);
#undef SIM_PROJECT
        /* "all four endpoint positions beyond one face of the box" */
        __m512 min_x = _mm512_min_ps(_mm512_min_ps(a_prev_x, b_prev_x), _mm512_min_ps(a_cur_x, b_cur_x));
        __m512 max_x = _mm512_max_ps(_mm512_max_ps(a_prev_x, b_prev_x), _mm512_max_ps(a_cur_x, b_cur_x));
        __m512 min_y = _mm512_min_ps(_mm512_min_ps(a_prev_y, b_prev_y), _mm512_min_ps(a_cur_y, b_cur_y));
        __m512 max_y = _mm512_max_ps(_mm512_max_ps(a_prev_y, b_prev_y), _mm512_max_ps(a_cur_y, b_cur_y));
        __mmask16 ruled_out = _mm512_cmp_ps_mask(min_x, half_length_v, _CMP_GT_OQ)
                              | _mm512_cmp_ps_mask(max_x, minus_half_length, _CMP_LT_OQ)
                              | _mm512_cmp_ps_mask(min_y, half_width_v, _CMP_GT_OQ)
                              | _mm512_cmp_ps_mask(max_y, minus_half_width, _CMP_LT_OQ);
        __mmask16 has_nan = _mm512_cmp_ps_mask(a_prev_x, b_prev_x, _CMP_UNORD_Q)
                            | _mm512_cmp_ps_mask(a_cur_x, b_cur_x, _CMP_UNORD_Q)
                            | _mm512_cmp_ps_mask(a_prev_y, b_prev_y, _CMP_UNORD_Q)
                            | _mm512_cmp_ps_mask(a_cur_y, b_cur_y, _CMP_UNORD_Q);
        unsigned int open = (unsigned int) (near_z & ((__mmask16) ~ruled_out | has_nan));
        while (open != 0) {
            int i = base + __builtin_ctz(open);
            open &= open - 1;
            const SimRoadElement *element = &map->elements[entries[i].entity_idx];
            if (sim_road_edge_segment_crosses_agent(&map->points[element->first_point], entries[i].seg_first, agent)) {
                return i;
            }
        }
    }
    return entry_count;
}

/* The same, one entry at a time, for a map without the edge tables: the reference's loop. */
static int sim_first_crossing_edge_scalar(
    const SimFastMap *map,
    const LaneQueryEntry *entries,
    int entry_count,
    Agent *agent) {
    for (int i = 0; i < entry_count; i++) {
        const SimRoadElement *element = &map->elements[entries[i].entity_idx];
        if (is_road_edge(element->type)
            && sim_road_edge_segment_crosses_agent(&map->points[element->first_point], entries[i].seg_first, agent)) {
            return i;
        }
    }
    return entry_count;
}

/* (SIM_AVX512 on this and the next two functions: they inline SIM_FORCE_INLINE helpers, which a function without
 * the target attribute cannot when the unit is built for the baseline x86-64, SPC_SIM_ARCH_FLAGS empty. They run only
 * with a fast-path context, which exists only on a CPU with AVX-512: sim_fast_env_for.) */
SIM_AVX512 static inline int sim_first_crossing(
    const SimFastMap *map,
    const GridMap *grid,
    int cell_idx,
    Agent *agent) {
    int first_query = grid->lane_query_offset[cell_idx];
    int entry_count = grid->lane_query_offset[cell_idx + 1] - first_query;
    const LaneQueryEntry *entries = &grid->lane_query_pool[first_query];
    return map->query_edge != NULL ? sim_first_crossing_edge(map, entries, first_query, entry_count, agent)
                                   : sim_first_crossing_edge_scalar(map, entries, entry_count, agent);
}

/* drive.h crosses_road_edge_in_window on the side table */
SIM_AVX512 static bool sim_crosses_road_edge_in_window(Drive *env, const SimFastMap *map, Agent *agent, int cell_idx) {
    GridMap *grid = env->grid_map;
    int entry_count = grid->lane_query_offset[cell_idx + 1] - grid->lane_query_offset[cell_idx];
    return sim_first_crossing(map, grid, cell_idx, agent) < entry_count;
}

/* drive.h find_lane_and_offroad on the side table, statement by statement */
SIM_AVX512 static void find_lane_and_offroad_fast(
    Drive *env,
    const SimFastMap *map,
    Agent *agent,
    int cell_idx,
    bool *is_offroad_out,
    int *lane_idx_out,
    int *lane_seg_idx_out,
    float *signed_lane_distance_out,
    float *lane_heading_out) {
    bool is_offroad = false;

    float best_score = 1e9f;
    int lane_idx = -1;
    int lane_seg_idx = 0;
    float signed_lane_distance = 0.0f, lane_heading = 0.0f;

    GridMap *grid = env->grid_map;
    const LaneQueryEntry *entries = NULL;
    int entry_count = 0;
    float window_margin_m = 0.0f;
    if (grid->window_entity_count[cell_idx] <= 0) {
        is_offroad = true;
    } else {
        entries = &grid->lane_query_pool[grid->lane_query_offset[cell_idx]];
        entry_count = grid->lane_query_offset[cell_idx + 1] - grid->lane_query_offset[cell_idx];
        window_margin_m = road_query_window_margin_m(env, agent);
    }

    float max_distance_threshold = 3.0f * agent->sim_width;

    /* The reference walks the window's candidates in grid order: a road edge is tested for the off-road crossing and
     * ends the walk when it is crossed, a drivable lane is scored for the association. The edges' tests do not depend
     * on the lanes, so the first crossed edge is found first (16 entries at a time) and the lanes in front of it are
     * scored afterwards: the same lanes in the same order. */
    int lanes_end = entry_count;
    if (entry_count > 0) {
        lanes_end = sim_first_crossing(map, grid, cell_idx, agent);
        is_offroad = lanes_end < entry_count;
    }
    for (int i = 0; i < lanes_end; i++) {
        const LaneQueryEntry *entry = &entries[i];
        int entity_idx = entry->entity_idx;
        const SimRoadElement *element = &map->elements[entity_idx];
        const SimRoadPoint *points = &map->points[element->first_point];

        if (is_road_edge(element->type)) {
            continue;
        }

        int closest_seg_idx;
        float min_dist_sq, closest_cross;
        if (!sim_find_closest_lane_segment(
                element,
                &map->point_x[element->first_point],
                &map->point_y[element->first_point],
                &map->point_z[element->first_point],
                agent,
                entry,
                window_margin_m,
                max_distance_threshold,
                &closest_seg_idx,
                &min_dist_sq,
                &closest_cross)) {
            continue;
        }
        float abs_dist = sqrtf(min_dist_sq);
        if (abs_dist > max_distance_threshold) {
            continue;
        }
        float signed_dist = (closest_cross >= 0.0f) ? -abs_dist : abs_dist; // left of the lane is negative

        // Multi-segment lane heading (more weight on center segment)
        float avg_lane_heading = 0.0f;
        float total_weight = 0.0f;
        int seg_start = (closest_seg_idx > 0) ? (closest_seg_idx - 1) : closest_seg_idx;
        int seg_end
            = (closest_seg_idx < element->segment_size - 2) ? (closest_seg_idx + 1) : (element->segment_size - 2);
        for (int seg_idx = seg_start; seg_idx <= seg_end; seg_idx++) {
            float seg_heading = points[seg_idx].heading;
            float weight = (seg_idx == closest_seg_idx) ? 2.0f : 1.0f;
            if (total_weight == 0.0f) {
                avg_lane_heading = seg_heading;
            } else {
                float angle_diff = compute_heading_diff(seg_heading, avg_lane_heading);
                avg_lane_heading += weight * angle_diff / (total_weight + weight);
            }
            total_weight += weight;
        }

        float heading_diff = compute_heading_diff(agent->sim_heading, avg_lane_heading);
        float heading_penalty = fabsf(heading_diff) / M_PI;
        float distance_penalty = abs_dist / LANE_DISTANCE_NORMALIZATION;
        float score
            = LANE_SELECTION_DISTANCE_WEIGHT * distance_penalty + LANE_SELECTION_HEADING_WEIGHT * heading_penalty;
        if (agent->current_lane_idx != entity_idx && agent->current_lane_idx != -1) {
            score += LANE_SWITCH_THRESHOLD;
        }

        if (score < best_score) {
            best_score = score;
            lane_idx = entity_idx;
            lane_seg_idx = closest_seg_idx;
            signed_lane_distance = signed_dist;
            lane_heading = avg_lane_heading;
        }
    }

    // A step longer than the window margin sweeps road edges that only the previous cell's window lists
    float step_m = compute_euclidean_distance(agent->prev_x, agent->prev_y, agent->sim_x, agent->sim_y);
    if (!is_offroad && step_m + agent->radius > window_margin_m) {
        int prev_cell_idx = get_grid_index(env, agent->prev_x, agent->prev_y);
        is_offroad = prev_cell_idx != -1 && prev_cell_idx != cell_idx
            && sim_crosses_road_edge_in_window(env, map, agent, prev_cell_idx);
    }

    *is_offroad_out = is_offroad;
    *lane_idx_out = lane_idx;
    *lane_seg_idx_out = lane_seg_idx;
    *signed_lane_distance_out = signed_lane_distance;
    *lane_heading_out = lane_heading;
}

static void find_lane_and_offroad(
    Drive *env,
    Agent *agent,
    int cell_idx,
    bool *is_offroad_out,
    int *lane_idx_out,
    int *lane_seg_idx_out,
    float *signed_lane_distance_out,
    float *lane_heading_out) {
    SimFastEnv *fast = sim_fast_env_for(env);
    if (fast == NULL || fast->map == NULL) {
        find_lane_and_offroad_reference(
            env,
            agent,
            cell_idx,
            is_offroad_out,
            lane_idx_out,
            lane_seg_idx_out,
            signed_lane_distance_out,
            lane_heading_out);
        return;
    }
    find_lane_and_offroad_fast(
        env,
        fast->map,
        agent,
        cell_idx,
        is_offroad_out,
        lane_idx_out,
        lane_seg_idx_out,
        signed_lane_distance_out,
        lane_heading_out);
}

/* ---- generate_new_goals_from_route ------------------------------------------------------------------------------ */

/* The agent has just reached the goal at its route's end. c_step regenerates an agent's goals only after it has reached
 * the last one, with that step's REACHED_GOAL_IDX set; a reset clears the agent's metrics before it makes the first
 * goals. In replay mode the goals of a route that has no room for all of them end with the route's end itself, the
 * last vertex of its last lane (the reference's generate_new_goals_from_route); a goal that the walk along the route
 * placed there is the same point. */
static bool sim_reached_route_end_goal(const Drive *env, const Agent *agent) {
    if (agent->metrics_array[REACHED_GOAL_IDX] == 0.0f || agent->goal_count < 1
        || agent->current_goal_idx != agent->goal_count || agent->route == NULL || agent->route_length < 1) {
        return false;
    }
    const int last_lane_idx = agent->route[agent->route_length - 1];
    const RoadMapElement *last_lane = &env->road_elements[last_lane_idx];
    const int last_vertex_idx = last_lane->segment_size - 1;
    const int goal_idx = agent->goal_count - 1;
    return agent->list_goal_lane[goal_idx] == last_lane_idx
        && agent->list_goal_x[goal_idx] == last_lane->x[last_vertex_idx]
        && agent->list_goal_y[goal_idx] == last_lane->y[last_vertex_idx];
}

/* The reference's, and with retire_at_route_end (tape environments, sim/replay_tape.h; not in the reference) the end
 * of the ego's episode once it has reached the goal at its route's end: false makes c_step remove it with mask 0 and
 * a terminal, as the reference removes an ego at the route's end. The reference removes it only once less than
 * goal_radius of the route is left and else gives it the same goal again, which a goal radius drawn above goal_radius
 * (reward_randomization: 2 to 12 m) lets it reach again at every step, each time with reward_goal. The flag is the
 * sub-environment's whichever functions run, so it is read from the thread's context itself. */
static bool generate_new_goals_from_route(Drive *env, Agent *agent) {
    const SimFastEnv *context = t_sim_fast_env;
    if (context != NULL && context->env == env && context->retire_at_route_end
        && sim_reached_route_end_goal(env, agent)) {
        invalidate_agent(agent);
        agent->removed = 1;
        return false;
    }
    return generate_new_goals_from_route_reference(env, agent);
}

/* ---- c_step ----------------------------------------------------------------------------------------------------- */

/* drive.h c_step, statement by statement, plus the collision snapshot around the metrics loop */
void c_step(Drive *env) {
    SimFastEnv *fast = sim_fast_env_for(env);
    if (fast == NULL) {
        c_step_reference(env);
        return;
    }
    memset(env->rewards, 0, env->active_agent_count * sizeof(float));
    memset(env->terminals, 0, env->active_agent_count * sizeof(unsigned char));
    memset(env->truncations, 0, env->active_agent_count * sizeof(unsigned char));
    // eval scores a scenario once: the env holds after its episode so it is not replayed within the window
    if (env->eval_episode_done) {
        return;
    }
    if (env->autoreset_pending) {
        c_reset(env);
        return;
    }

    env->timestep++;

    for (int i = 0; i < env->expert_static_agent_count; i++) {
        move_expert(env, env->expert_static_agent_indices[i]);
    }
    move_scripted_pedestrians(env);
    for (int i = 0; i < env->active_agent_count; i++) {
        env->logs[i].episode_length += 1;
        int agent_idx = env->active_agent_indices[i];
        Agent *agent = &env->agents[agent_idx];
        if (agent->controller == CONTROLLER_POLICY) {
            move_dynamics(env, i, agent_idx);
            if (!agent->stopped && !agent->removed && (env->pose_noise_xy_m > 0.0f || env->pose_noise_yaw_rad > 0.0f)
                && (!env->eval_mode || env->eval_training_render)) {
                apply_pose_noise(env, agent);
            }
        } else if (agent->controller == CONTROLLER_IDM) {
            move_idm(env, agent_idx);
        } else if (agent->controller == CONTROLLER_PDM) {
            move_pdm(env, agent_idx);
        } else if (agent->controller == CONTROLLER_REPLAY && env->simulation_mode == SIMULATION_MODE_REPLAY) {
            move_expert(env, agent_idx);
        }
    }

    if (fast->tape_frame != NULL) {
        /* A tape sub-environment's replayed agents are the tape's frame (sim/replay_tape.h, "The lean step"): its
         * arrays are what the collision snapshot would hold, the scenario's traffic lists what the traffic snapshot
         * would, and a replayed agent's seconds_stopped is computed where it is read (sim_tape_frame_seconds_stopped).
         * What is left of the reference's loop over every agent are the policy agents. */
        for (int i = 0; i < env->active_agent_count; i++) {
            Agent *agent = &env->agents[env->active_agent_indices[i]];
            if (agent->sim_speed < AGENT_STOPPED_SPEED_THRESHOLD) {
                agent->seconds_stopped += env->dt;
            } else {
                agent->seconds_stopped = 0.0f;
            }
        }
    } else {
        // every agent, not only policy ones: partners' seconds_stopped is observed (fused with the collision snapshot)
        sim_update_stopped_and_collision_snapshot(env, &fast->collision);
        sim_take_traffic_snapshot(env, &fast->traffic, 0);
    }
    for (int i = 0; i < env->active_agent_count; i++) {
        int agent_idx = env->active_agent_indices[i];
        if (env->agents[agent_idx].stopped || env->agents[agent_idx].removed) {
            continue;
        }
        compute_metrics(env, agent_idx, i);
        compute_rewards(env, i);
    }
    fast->collision.ready = 0;
    fast->traffic.ready = 0;

    // Masks describe the next action's eligibility; terminal rewards belong to the previous action.
    update_rollout_masks(env);
    int inactive_count = 0;
    for (int i = 0; i < env->active_agent_count; i++) {
        Agent *agent = &env->agents[env->active_agent_indices[i]];
        if (agent->stopped || agent->removed) {
            env->terminals[i] = 1;
            inactive_count++;
        }
    }
    bool early_reset = env->termination_mode == 1
        && (float) inactive_count / (float) env->active_agent_count > env->inactive_agent_threshold;
    if (env->timestep == env->episode_end_timestep || early_reset) {
        for (int i = 0; i < env->active_agent_count; i++) {
            env->truncations[i] = 1;
        }
        add_log(env);
        if (env->eval_mode) {
            env->eval_episode_done = 1;
            return;
        }
        // Expose the terminal state for the value bootstrap; the next c_step resets without applying its action.
        compute_observations(env);
        memset(env->masks, 0, env->active_agent_count * sizeof(unsigned char));
        env->autoreset_pending = 1;
        return;
    }

    for (int i = 0; i < env->active_agent_count; i++) {
        int agent_idx = env->active_agent_indices[i];
        Agent *agent = &env->agents[agent_idx];
        // stopped and removed agents skipped compute_metrics above, so their goal flag is from an earlier step
        if (agent->stopped || agent->removed || agent->metrics_array[REACHED_GOAL_IDX] == 0.0f) {
            continue;
        }
        if (env->goal_source == GOAL_SOURCE_GT || env->goal_source == GOAL_SOURCE_GT_MAP
            || env->goal_source == GOAL_SOURCE_EXTERNAL) {
            // the goal index stays saturated: the next window comes from the log or c_set_agent_goals
            continue;
        }
        // full regen: rolling when its walk dead-ends, finite once the goal set is used up
        bool regen = (env->goal_regen_mode == GOAL_REGEN_ROLLING) ? !roll_goals(env, agent)
                                                                  : agent->current_goal_idx == agent->goal_count;
        if (!regen) {
            continue;
        }
        // a failed regen would leave an empty goal window and freeze the agent, so it is removed
        bool regen_ok = (env->goal_source == GOAL_SOURCE_MAP) ? generate_new_goals_from_map(env, agent)
                                                              : generate_new_goals_from_route(env, agent);
        if (!regen_ok) {
            invalidate_agent(agent);
            agent->removed = 1;
            env->masks[i] = 0;
            env->terminals[i] = 1;
        }
    }

    // observations describe the goals the next action is taken for
    compute_observations(env);
}
