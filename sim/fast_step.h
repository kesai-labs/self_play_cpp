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
 *
 * By lane, the footprint test is the reference's, but every red light it finds is kept, and what counts is driving on
 * past the lines along a way that was red. The words:
 *   - a light's movement lanes: the lanes past its line that it governs (a controlled lane that reaches further than
 *     SIM_RED_LIGHT_APPROACH_END_M past the line along the light's heading, and the lanes after its approach lanes, the
 *     controlled ones that end before; CARLA's lights control theirs, nuPlan's only connectors);
 *   - the ways on from a lane: the lanes past the line that it leads to (sim_ways_past_line), each governed by a light
 *     or by none;
 *   - a closed way: a movement lane of a light whose line the agent's centre passed while it was red. Every other way
 *     is open: on green or yellow, without a known state, or without a light.
 * 1. A red line comes under the footprint (sim_red_line_met). In self-play, whose lights are programmed, the light counts
 *    at once, as in the reference, for an agent off the lanes (current_lane_idx -1), on one of the light's approach
 *    lanes, or on a lane whose ways on are all the light's. Every other light is undecided: the agent's own when its lane
 *    has other ways on, a neighbouring lane's, one beside whose line the agent drives. In log replay every light is: the
 *    logged drivers stop with their front on the line and roll over it before the light changes.
 * 2. The agent's centre passes an undecided light's line, on it or beside it. A light that is not red then
 *    (sim_red_when_passed) is cleared. The others close their movement lanes, and the light counts at once when no way on
 *    is left open (sim_no_way_open): from the lane the agent was on at the line, or, if that leads nowhere past it (the
 *    oncoming lane), from the whole row of lines.
 * 3. Past the line, with a way open, the way the agent takes decides (sim_red_way_taken): the light counts when the
 *    agent drives on along one of its movement lanes, farther from every open way: from SIM_RED_LIGHT_TAKEN_M past the
 *    line on when it clearly does, and at the latest when it passes that lane's end, up to 15 m beside it, where the
 *    nearer way decides. So nothing is gained by passing beside a line, by changing from an open way to a red one inside
 *    the junction, or by driving between the lanes. A light whose movement lane's end the agent passes on an open way,
 *    or which it leaves far behind, is cleared.
 * A light that is first red under the footprint when the centre is already past the line is cleared, unless step 1
 * counts it. The first check after a reset (SIM_RED_LIGHT_LATCH_FRESH, reset_agent_state below) counts nothing: a
 * line under the footprint is then undecided when the centre is before it, so that driving on from there counts in step
 * 2, and cleared when the agent starts past it.
 * What the rule remembers, while red_light_latched_idx is SIM_RED_LIGHT_LATCH_LINES: Agent.red_light_lines (the lights,
 * cleared ones while their lines are under the footprint), red_light_lanes (the lane the agent was on at each line) and
 * red_light_passed (the lights of step 3). The most seen at once are 6 of RED_LIGHT_LINE_CAPACITY (32); an undecided
 * light without a free entry would go uncounted. Once a light counts, red_light_latched_idx holds it as the reference's
 * latch does: nothing else counts until the footprint has left its line (a counted agent stops).
 *
 * Earlier versions (README.md section 12). The first (k_0126_3000) counted an agent's entry into a red light's movement
 * lane by the lane association, which in CARLA's junctions names crossing movements' lanes. The second (k_0127_1000,
 * k_0128_1000) judged only the first light in the list whose line came under the footprint, once, at the line; its
 * policy drove over its own red line behind a neighbouring lane's light, around the lines' ends and between the
 * connectors. */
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

static bool sim_lane_exists(const Drive *env, int lane, int min_points) {
    return lane >= 0 && lane < env->num_road_elements && env->road_elements[lane].segment_size >= min_points;
}

static bool sim_lane_listed(const int *lanes, int count, int lane) {
    for (int k = 0; k < count; k++) {
        if (lanes[k] == lane) {
            return true;
        }
    }
    return false;
}

/* Appends lane to a list of SIM_RED_LIGHT_LANE_CAPACITY entries unless it is in it; returns the new count. */
static int sim_lane_add(int *lanes, int count, int lane) {
    if (count < SIM_RED_LIGHT_LANE_CAPACITY && !sim_lane_listed(lanes, count, lane)) {
        lanes[count++] = lane;
    }
    return count;
}

/* The agent's distance from a lane's centreline, over the segments whose heading is within max_heading_rad of the
 * agent's; INFINITY without one. */
static float sim_lane_distance_m(const Drive *env, const Agent *agent, int lane, float max_heading_rad) {
    const RoadMapElement *element = &env->road_elements[lane];
    float best_sq = INFINITY;
    for (int i = 0; i + 1 < element->segment_size; i++) {
        float ax = element->x[i], ay = element->y[i];
        float bx = element->x[i + 1] - ax, by = element->y[i + 1] - ay;
        float length_sq = bx * bx + by * by;
        float t = length_sq > 0.0f ? ((agent->sim_x - ax) * bx + (agent->sim_y - ay) * by) / length_sq : 0.0f;
        t = fminf(fmaxf(t, 0.0f), 1.0f);
        float dx = agent->sim_x - (ax + t * bx), dy = agent->sim_y - (ay + t * by);
        float distance_sq = dx * dx + dy * dy;
        if (distance_sq < best_sq
            && fabsf(compute_heading_diff(agent->sim_heading, element->headings[i])) <= max_heading_rad) {
            best_sq = distance_sq;
        }
    }
    return sqrtf(best_sq);
}

/* The agent fits a lane: its centre is within SIM_RED_LIGHT_FIT_M of it, heading within SIM_RED_LIGHT_FIT_HEADING_RAD. */
#define SIM_RED_LIGHT_FIT_M 1.5f
#define SIM_RED_LIGHT_FIT_HEADING_RAD 0.35f /* 20 degrees */
static bool sim_agent_fits_lane(const Drive *env, const Agent *agent, int lane) {
    return sim_lane_distance_m(env, agent, lane, SIM_RED_LIGHT_FIT_HEADING_RAD) <= SIM_RED_LIGHT_FIT_M;
}

/* How far past a stop line (x, y) lies, along the light's heading, in m; negative before it. */
static inline float sim_past_line_m(const StopLineFrame *frame, float x, float y) {
    return (x - frame->mid_x) * frame->along_x + (y - frame->mid_y) * frame->along_y;
}

static float sim_lane_end_past_line_m(const Drive *env, const StopLineFrame *frame, int lane) {
    const RoadMapElement *element = &env->road_elements[lane];
    return sim_past_line_m(frame, element->x[element->segment_size - 1], element->y[element->segment_size - 1]);
}

/* A light's lanes as the rule reads them (frame: its stop line): approach, its controlled lanes that end at most
 * SIM_RED_LIGHT_APPROACH_END_M past the line along its heading; movement, its controlled lanes that reach further and
 * the lanes after its approach lanes. At most SIM_RED_LIGHT_LANE_CAPACITY of each. */
typedef struct SimRedLightLanes {
    int approach[SIM_RED_LIGHT_LANE_CAPACITY], movement[SIM_RED_LIGHT_LANE_CAPACITY];
    int approach_count, movement_count;
} SimRedLightLanes;

static void sim_red_light_lanes(const Drive *env, const TrafficControlElement *tc, const StopLineFrame *frame,
                                SimRedLightLanes *lanes) {
    lanes->approach_count = 0;
    lanes->movement_count = 0;
    for (int k = 0; k < tc->num_controlled_lanes; k++) {
        int controlled = tc->controlled_lanes[k];
        if (!sim_lane_exists(env, controlled, 1)) {
            continue;
        }
        if (sim_lane_end_past_line_m(env, frame, controlled) > SIM_RED_LIGHT_APPROACH_END_M) {
            if (sim_lane_exists(env, controlled, 2)) {
                lanes->movement_count = sim_lane_add(lanes->movement, lanes->movement_count, controlled);
            }
            continue;
        }
        lanes->approach_count = sim_lane_add(lanes->approach, lanes->approach_count, controlled);
        const RoadMapElement *element = &env->road_elements[controlled];
        for (int m = 0; m < element->num_exits; m++) {
            if (sim_lane_exists(env, element->exit_lanes[m], 2)) {
                lanes->movement_count = sim_lane_add(lanes->movement, lanes->movement_count, element->exit_lanes[m]);
            }
        }
    }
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
    relation.fits = false;
    for (int k = 0; k < lanes.movement_count; k++) {
        relation.fits |= sim_agent_fits_lane(env, agent, lanes.movement[k]);
    }
    return relation;
}

/* Appends to ways the lanes past a light's line that lane leads to, each once, and returns their count: lane itself when
 * it reaches past the line (as a movement lane does), else the lanes after it, through at most `depth` short lanes in a
 * row that end around the line (nuPlan's stubs before a junction). A lane that ends farther before the line, along the
 * light's heading, leads nowhere past it: the oncoming lane, whose end lies behind the agent. */
#define SIM_RED_LIGHT_STUB_M 10.0f
static int sim_ways_past_line(const Drive *env, const StopLineFrame *frame, int lane, int depth, int *ways, int count) {
    if (!sim_lane_exists(env, lane, 1)) {
        return count;
    }
    float end_m = sim_lane_end_past_line_m(env, frame, lane);
    if (end_m > SIM_RED_LIGHT_APPROACH_END_M) {
        return sim_lane_exists(env, lane, 2) ? sim_lane_add(ways, count, lane) : count;
    }
    if (end_m < -SIM_RED_LIGHT_STUB_M || depth == 0) {
        return count;
    }
    const RoadMapElement *element = &env->road_elements[lane];
    for (int m = 0; m < element->num_exits; m++) {
        count = sim_ways_past_line(env, frame, element->exit_lanes[m], depth - 1, ways, count);
    }
    return count;
}

/* The ways on past the line for an agent that was on `lane` there. From a lane that reaches past the line also the other
 * ways on from the lanes before it: they start together, and the lane association may have named the wrong one. */
static int sim_ways_on(const Drive *env, const StopLineFrame *frame, int lane, int *ways) {
    int count = sim_ways_past_line(env, frame, lane, 4, ways, 0);
    if (count == 1 && ways[0] == lane) {
        const RoadMapElement *element = &env->road_elements[lane];
        for (int e = 0; e < element->num_entries; e++) {
            int entry = element->entry_lanes[e];
            if (sim_lane_exists(env, entry, 1)
                && sim_lane_end_past_line_m(env, frame, entry) <= SIM_RED_LIGHT_APPROACH_END_M) {
                count = sim_ways_past_line(env, frame, entry, 1, ways, count);
            }
        }
    }
    return count;
}

/* The ways on past the row of lines that light tc's belongs to: the movement lanes of every traffic light, whatever it
 * shows, that heads within 45 degrees of tc and whose line lies within SIM_RED_LIGHT_ROW_M of tc's along that heading
 * and 30 m beside it. nuPlan's lights without a known state (its stop polygons) control the lanes before the
 * junction, so they bring in the connectors that have no light of their own. */
#define SIM_RED_LIGHT_ROW_M 6.0f
static int sim_row_ways(Drive *env, const TrafficControlElement *tc, const StopLineFrame *frame, int *ways) {
    int count = 0;
    for (int i = 0; i < env->num_traffic_elements; i++) {
        TrafficControlElement *other = &env->traffic_elements[i];
        StopLineFrame other_frame;
        if (other->type != TRAFFIC_CONTROL_TYPE_TRAFFIC_LIGHT
            || fabsf(compute_heading_diff(other->heading, tc->heading)) > 0.25f * (float) M_PI
            || !compute_stop_line_frame(other, &other_frame)
            || fabsf(sim_past_line_m(frame, other_frame.mid_x, other_frame.mid_y)) > SIM_RED_LIGHT_ROW_M) {
            continue;
        }
        float lateral_m = fabsf((other_frame.mid_x - frame->mid_x) * frame->along_y
                                - (other_frame.mid_y - frame->mid_y) * frame->along_x);
        if (lateral_m > frame->half_len + other_frame.half_len + 30.0f) {
            continue;
        }
        SimRedLightLanes lanes;
        sim_red_light_lanes(env, other, &other_frame, &lanes);
        for (int k = 0; k < lanes.movement_count; k++) {
            count = sim_lane_add(ways, count, lanes.movement[k]);
        }
    }
    return count;
}

/* What the rule holds for an agent during its check: Agent.red_light_lines, red_light_lanes and red_light_passed. */
typedef struct SimRedLightEntries {
    short lines[RED_LIGHT_LINE_CAPACITY], lanes[RED_LIGHT_LINE_CAPACITY];
    unsigned int passed;
} SimRedLightEntries;

/* The entry that holds light, cleared or not; for light -1 a free one. -1: none. */
static int sim_red_light_entry(const SimRedLightEntries *entries, int light) {
    for (int k = 0; k < RED_LIGHT_LINE_CAPACITY; k++) {
        if (entries->lines[k] == light + 1 || entries->lines[k] == -(light + 1)) {
            return k;
        }
    }
    return -1;
}

static inline void sim_clear_red_light(SimRedLightEntries *entries, int k) {
    entries->lines[k] = (short) abs(entries->lines[k]); /* released once the footprint is off its line */
    entries->passed &= ~(1u << k);
}

/* A way is closed: a movement lane of a light whose line the agent passed on red. */
static bool sim_way_closed(Drive *env, const SimRedLightEntries *entries, int way) {
    for (int k = 0; k < RED_LIGHT_LINE_CAPACITY; k++) {
        if ((entries->passed & (1u << k)) == 0) {
            continue;
        }
        TrafficControlElement *tc = &env->traffic_elements[-entries->lines[k] - 1];
        StopLineFrame frame;
        SimRedLightLanes lanes;
        if (compute_stop_line_frame(tc, &frame)) {
            sim_red_light_lanes(env, tc, &frame, &lanes);
            if (sim_lane_listed(lanes.movement, lanes.movement_count, way)) {
                return true;
            }
        }
    }
    return false;
}

/* Step 1: red light tc's line has just come under the agent's footprint. 1 it counts, 0 it is cleared, -1 undecided.
 * fresh: the first check after a reset. */
static int sim_red_line_met(Drive *env, const Agent *agent, TrafficControlElement *tc, bool fresh) {
    StopLineFrame frame;
    if (!compute_stop_line_frame(tc, &frame)) {
        return 0; /* the footprint test needs the frame: not reached */
    }
    int undecided = sim_past_line_m(&frame, agent->prev_x, agent->prev_y) > 0.0f ? 0 : -1;
    if (fresh || env->simulation_mode == SIMULATION_MODE_REPLAY) {
        return undecided;
    }
    int lane = agent->current_lane_idx;
    SimRedLightLanes lanes;
    sim_red_light_lanes(env, tc, &frame, &lanes);
    if (lane == -1 || sim_lane_listed(lanes.approach, lanes.approach_count, lane)) {
        return 1;
    }
    int ways[SIM_RED_LIGHT_LANE_CAPACITY];
    int way_count = sim_ways_past_line(env, &frame, lane, 4, ways, 0);
    for (int k = 0; k < way_count; k++) {
        if (!sim_lane_listed(lanes.movement, lanes.movement_count, ways[k])) {
            return undecided;
        }
    }
    return way_count > 0 ? 1 : undecided;
}

/* Step 2: traffic light tc is red as the agent's centre passes its line. A recorded light (log replay) goes from green to
 * red without yellow, shows short reds that are noise, and its times are off by up to a second: the logged drivers pass
 * the line that long before its red ends. So it has to have been without green for SIM_RED_LIGHT_AFTER_GREEN_S, in place
 * of the yellow, and to stay red for another SIM_RED_LIGHT_BEFORE_END_S. */
#define SIM_RED_LIGHT_AFTER_GREEN_S 2.0f
#define SIM_RED_LIGHT_BEFORE_END_S 1.0f
static bool sim_red_when_passed(const Drive *env, const TrafficControlElement *tc) {
    if (!sim_traffic_light_is_red(env, tc)) {
        return false;
    }
    if (env->simulation_mode != SIMULATION_MODE_REPLAY) {
        return true;
    }
    int first = env->timestep - (int) lroundf(SIM_RED_LIGHT_AFTER_GREEN_S / env->dt);
    int last = env->timestep + (int) lroundf(SIM_RED_LIGHT_BEFORE_END_S / env->dt);
    for (int t = first > 0 ? first : 0; t <= last && t < tc->state_size; t++) {
        if (t < env->timestep ? tc->states[t] == TRAFFIC_CONTROL_STATE_GREEN : tc->states[t] != TRAFFIC_CONTROL_STATE_RED) {
            return false;
        }
    }
    return true;
}

/* Step 2, after every undecided light was asked whether the agent's centre passed its line on red: entry k's was passed
 * in this check. No way on is open any more, so the light counts. */
static bool sim_no_way_open(Drive *env, const SimRedLightEntries *entries, int k) {
    TrafficControlElement *tc = &env->traffic_elements[-entries->lines[k] - 1];
    StopLineFrame frame;
    if (!compute_stop_line_frame(tc, &frame)) {
        return false;
    }
    int ways[SIM_RED_LIGHT_LANE_CAPACITY];
    int count = sim_ways_on(env, &frame, entries->lanes[k], ways);
    if (count == 0) {
        count = sim_row_ways(env, tc, &frame, ways);
    }
    for (int w = 0; w < count; w++) {
        if (!sim_way_closed(env, entries, ways[w])) {
            return false;
        }
    }
    return count > 0;
}

/* The agent's distance from way or the lanes after it that begin at most reach_m past its end (`depth` in a row: maps
 * split a lane into short pieces), over the segments within 45 degrees of its heading. Not counted from the way's start:
 * a connector from another approach can begin 60 m before the line and lead into the same lane as a red one. */
static float sim_way_distance_m(const Drive *env, const Agent *agent, int way, float reach_m, int depth) {
    float distance_m = sim_lane_distance_m(env, agent, way, 0.25f * (float) M_PI);
    const RoadMapElement *element = &env->road_elements[way];
    for (int m = 0; m < element->num_exits && reach_m >= 0.0f && depth > 0; m++) {
        int next = element->exit_lanes[m];
        if (sim_lane_exists(env, next, 2)) {
            float after_next_m = reach_m - env->road_elements[next].length;
            distance_m = fminf(distance_m, sim_way_distance_m(env, agent, next, after_next_m, depth - 1));
        }
    }
    return distance_m;
}

/* The agent's centre passes the end of way in this step, along its heading there (the agent's within 60 degrees of it)
 * and at most RED_LIGHT_LATERAL_EXTENSION_M beside it, as far as a stop line reaches beyond its ends. */
static bool sim_passes_way_end(const Drive *env, const Agent *agent, int way, float *beside_m) {
    const RoadMapElement *element = &env->road_elements[way];
    int last = element->segment_size - 1;
    float heading = element->headings[last - 1];
    float along_x = cosf(heading), along_y = sinf(heading);
    float now_m = (agent->sim_x - element->x[last]) * along_x + (agent->sim_y - element->y[last]) * along_y;
    float before_m = (agent->prev_x - element->x[last]) * along_x + (agent->prev_y - element->y[last]) * along_y;
    *beside_m = fabsf((agent->sim_x - element->x[last]) * along_y - (agent->sim_y - element->y[last]) * along_x);
    return before_m < 0.0f && now_m >= 0.0f && *beside_m <= RED_LIGHT_LATERAL_EXTENSION_M
        && fabsf(compute_heading_diff(agent->sim_heading, heading)) <= (float) M_PI / 3.0f;
}

/* Step 3: entry k's line was passed on red while a way on was open. 1 the agent took one of the light's movement lanes,
 * 0 an open way, or it is far off, -1 not known yet. */
#define SIM_RED_LIGHT_TAKEN_M 10.0f
static int sim_red_way_taken(Drive *env, const Agent *agent, const SimRedLightEntries *entries, int k) {
    TrafficControlElement *tc = &env->traffic_elements[-entries->lines[k] - 1];
    StopLineFrame frame;
    if (!compute_stop_line_frame(tc, &frame)) {
        return 0;
    }
    SimRedLightLanes lanes;
    sim_red_light_lanes(env, tc, &frame, &lanes);
    bool well_past = sim_past_line_m(&frame, agent->sim_x, agent->sim_y) >= SIM_RED_LIGHT_TAKEN_M;
    bool at_end = false;
    float red_m = INFINITY, longest_m = 0.0f;
    for (int m = 0; m < lanes.movement_count; m++) {
        int way = lanes.movement[m];
        const RoadMapElement *element = &env->road_elements[way];
        float beside_m;
        longest_m = fmaxf(longest_m, element->length);
        if (sim_passes_way_end(env, agent, way, &beside_m)) {
            at_end = true;
            red_m = fminf(red_m, beside_m);
        } else if (well_past
                   && (agent->current_lane_idx == way
                       || sim_lane_listed(element->exit_lanes, element->num_exits, agent->current_lane_idx))) {
            red_m = fminf(red_m, sim_way_distance_m(env, agent, way, 0.0f, 1));
        }
    }
    float far_m = longest_m + 30.0f;
    if (at_end || red_m <= 1.75f) { /* half a lane's width */
        int ways[SIM_RED_LIGHT_LANE_CAPACITY];
        float open_m = INFINITY;
        for (int from = 0; from < 2; from++) {
            int count = from == 0 ? sim_ways_on(env, &frame, entries->lanes[k], ways) : sim_row_ways(env, tc, &frame, ways);
            for (int w = 0; w < count; w++) {
                if (!sim_way_closed(env, entries, ways[w])) {
                    open_m = fminf(open_m, sim_way_distance_m(env, agent, ways[w], far_m, 8));
                }
            }
        }
        if (open_m > red_m + (at_end ? 0.5f : 2.0f)) {
            return 1;
        }
        if (at_end) {
            return 0;
        }
    }
    float dx = agent->sim_x - frame.mid_x, dy = agent->sim_y - frame.mid_y;
    return dx * dx + dy * dy > far_m * far_m ? 0 : -1;
}

static bool check_red_light_by_lane(Drive *env, int agent_idx) {
    Agent *agent = &env->agents[agent_idx];
    const SimTrafficSnapshot *lists = sim_step_traffic_lists(sim_fast_env_for(env));
    int latched = agent->red_light_latched_idx;
    if (latched == -1 && lists != NULL && lists->red_count == 0) {
        return false;
    }
    SimRedLightFootprint footprint = sim_red_light_footprint(env, agent);
    /* A footprint can jump over a line in a step of 0.3 s, a car's of 5.2 m from 78 km/h on, the shortest agents' from 25;
     * the reference misses those. So it reaches back to where the last one ended, as far ahead of the agent's centre as
     * this one does. */
    float moved_m = compute_euclidean_distance(agent->sim_x, agent->sim_y, agent->prev_x, agent->prev_y);
    float front_m = compute_euclidean_distance(footprint.front_x, footprint.front_y, agent->sim_x, agent->sim_y);
    float rear_m = compute_euclidean_distance(footprint.rear_x, footprint.rear_y, agent->sim_x, agent->sim_y);
    if (moved_m > front_m + rear_m) {
        footprint.rear_x = agent->sim_x - (moved_m - front_m) * agent->cos_heading;
        footprint.rear_y = agent->sim_y - (moved_m - front_m) * agent->sin_heading;
    }
    if (latched >= 0 && sim_footprint_on_line(&footprint, &env->traffic_elements[latched])) {
        return false; /* the light that counted: one violation per stay on its line, as in the reference */
    }
    int position = 0;
    int light = lists != NULL ? sim_next_red_line(env, agent, &footprint, lists, &position)
                              : sim_next_red_line_unlisted(env, agent, &footprint, &position);
    bool holds_lines = latched == SIM_RED_LIGHT_LATCH_LINES;
    if (light == -1 && !holds_lines) {
        agent->red_light_latched_idx = -1;
        return false;
    }
    SimRedLightEntries entries;
    memset(&entries, 0, sizeof entries);
    if (holds_lines) {
        memcpy(entries.lines, agent->red_light_lines, sizeof entries.lines);
        memcpy(entries.lanes, agent->red_light_lanes, sizeof entries.lanes);
        entries.passed = agent->red_light_passed;
    }
    /* 1. every red line under the footprint: one without an entry has just come under it. As the footprint leaves the
     * line of a light that counted, the others are cleared (the reference: an overlapping red line takes over the latch
     * without a second violation). */
    unsigned int under = 0; /* bit k: the line of entry k */
    while (light != -1) {
        int k = sim_red_light_entry(&entries, light);
        if (k == -1) {
            int verdict = latched >= 0 ? 0
                                       : sim_red_line_met(env, agent, &env->traffic_elements[light],
                                                          latched == SIM_RED_LIGHT_LATCH_FRESH);
            if (verdict > 0) {
                agent->red_light_latched_idx = light;
                return true;
            }
            k = light < INT16_MAX ? sim_red_light_entry(&entries, -1) : -1;
            if (k != -1) { /* else no room for it: asked again at the next step */
                entries.lines[k] = (short) (verdict < 0 ? -(light + 1) : light + 1);
                entries.lanes[k] = (short) (agent->current_lane_idx <= INT16_MAX ? agent->current_lane_idx : -1);
                entries.passed &= ~(1u << k);
            }
        }
        if (k != -1) {
            under |= 1u << k;
        }
        light = lists != NULL ? sim_next_red_line(env, agent, &footprint, lists, &position)
                              : sim_next_red_line_unlisted(env, agent, &footprint, &position);
    }
    /* 2. the undecided lights whose lines the agent's centre passes, or backs away from */
    unsigned int just_passed = 0;
    for (int k = 0; k < RED_LIGHT_LINE_CAPACITY; k++) {
        if (entries.lines[k] >= 0) {
            continue;
        }
        TrafficControlElement *tc = &env->traffic_elements[-entries.lines[k] - 1];
        StopLineFrame frame;
        bool past = compute_stop_line_frame(tc, &frame) && sim_past_line_m(&frame, agent->sim_x, agent->sim_y) > 0.0f;
        if (!past) {
            entries.passed &= ~(1u << k);
            if (!sim_footprint_on_line(&footprint, tc)) {
                sim_clear_red_light(&entries, k);
            }
        } else if ((entries.passed & (1u << k)) == 0) {
            if (sim_red_when_passed(env, tc)) {
                entries.passed |= 1u << k;
                just_passed |= 1u << k;
            } else {
                sim_clear_red_light(&entries, k);
            }
        }
    }
    /* 3. where the agent drives on */
    for (int k = 0; k < RED_LIGHT_LINE_CAPACITY; k++) {
        if ((entries.passed & (1u << k)) == 0) {
            continue;
        }
        int verdict = (just_passed & (1u << k)) != 0 && sim_no_way_open(env, &entries, k)
                          ? 1
                          : sim_red_way_taken(env, agent, &entries, k);
        if (verdict > 0) {
            agent->red_light_latched_idx = -entries.lines[k] - 1;
            return true;
        }
        if (verdict == 0) {
            sim_clear_red_light(&entries, k);
        }
    }
    bool holds = false;
    for (int k = 0; k < RED_LIGHT_LINE_CAPACITY; k++) {
        if (entries.lines[k] > 0 && (under & (1u << k)) == 0) {
            entries.lines[k] = 0; /* cleared, and the footprint is off its line */
        }
        holds |= entries.lines[k] != 0;
    }
    if (holds) {
        memcpy(agent->red_light_lines, entries.lines, sizeof entries.lines);
        memcpy(agent->red_light_lanes, entries.lanes, sizeof entries.lanes);
        agent->red_light_passed = entries.passed;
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

/* ---- The goal at a route's end: generate_new_goals_from_route and compute_rewards -------------------------------- */

/* The agent has just reached the goal at its route's end: asked between a step's compute_metrics, which sets
 * REACHED_GOAL_IDX, and the regeneration of the goals, which c_step makes only after the last one; a reset clears the
 * agent's metrics before it makes the first goals. In replay mode the goals of a route that has no room for all of them
 * end with the route's end itself, the last vertex of its last lane (the reference's generate_new_goals_from_route); a
 * goal that the walk along the route placed there is the same point. */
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

/* The reference's at a reset, and in a step the reference's with two options of the tape environments
 * (sim/replay_tape.h; not in the reference). The reference removes an ego that has reached its last goal (false: c_step
 * gives it mask 0 and a terminal) only once less than goal_radius of its route is left, and else gives it the goal at
 * the route's end again, which a goal radius drawn above goal_radius (reward_randomization: 2 to 12 m) lets it reach
 * again at every step, each time with reward_goal.
 *   retire_at_route_end: reaching the goal at the route's end removes the ego.
 *   truncate_at_route_end, which next_scenario_at_route_end sets too: no ego is removed. Reaching that goal has ended the
 *     episode already (compute_rewards below).
 *     What is left is the last goal of a full set that lies within goal_radius of the route's end: the ego gets the
 *     route's end as its next goal (no remaining length is below a negative radius), usually to reach it in the next
 *     step.
 * The options are the sub-environment's whichever functions run, so they are read from the thread's context itself. */
static bool generate_new_goals_from_route(Drive *env, Agent *agent) {
    SimFastEnv *context = t_sim_fast_env;
    if (context == NULL || context->env != env || agent->metrics_array[REACHED_GOAL_IDX] == 0.0f) {
        return generate_new_goals_from_route_reference(env, agent);
    }
    bool placed;
    if (context->truncate_at_route_end) {
        const float goal_radius = env->goal_radius;
        env->goal_radius = -1.0f;
        placed = generate_new_goals_from_route_reference(env, agent);
        env->goal_radius = goal_radius;
    } else if (context->retire_at_route_end && sim_reached_route_end_goal(env, agent)) {
        invalidate_agent(agent);
        agent->removed = 1;
        placed = false;
    } else {
        placed = generate_new_goals_from_route_reference(env, agent);
    }
    if (!placed) {
        context->route_end = 1;
    }
    return placed;
}

/* The reference's, and with truncate_at_route_end (tape environments; not in the reference) the end of the episode at
 * the step in which the ego reaches the goal at its route's end, through the time limit, which c_step compares after its
 * metrics loop: a truncation, so the critic's value of the last observation stands for what would follow. c_step calls
 * this right after compute_metrics, whose last statement is the goal check. The goal is taken back first: the last
 * observation still shows it, and the step has no reward_goal for it. The value of that observation holds the goal's
 * reward and the goals after it, as the critic knows them from every other last goal. Paying the goal as well would
 * count it twice, and with the observation before it nearly the same, the value would grow by a goal at every update.
 * Without this option the ego's episode ends there with a terminal, reward_goal and nothing after it; policies trained
 * so avoid that goal and wait for the log's end, which pays the critic's value (README.md section 12, "The ego that
 * avoids its last goal"). An infraction in the same step comes first: compute_metrics returns before the goal check.
 * With next_scenario_at_route_end the goal is not taken back: the step has its reward, and sim_tape_step_one resets the
 * sub-environment in the same step, so the last observation is another scenario's first, and its value stands for what
 * follows the goal. A real reward then says that the goal is worth reaching, where the unpaid one leaves that to what the
 * critic knows from self-play. */
static void compute_rewards(Drive *env, int i) {
    SimFastEnv *context = t_sim_fast_env;
    if (context != NULL && context->truncate_at_route_end && context->env == env) {
        Agent *agent = &env->agents[env->active_agent_indices[i]];
        if (sim_reached_route_end_goal(env, agent)) {
            if (!context->next_scenario_at_route_end) {
                restore_goal_reached_at_reset(agent, &env->logs[i]);
            }
            env->episode_end_timestep = env->timestep;
            context->route_end = 1;
        }
    }
    compute_rewards_reference(env, i);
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
