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
        /* c_step compares the time limit after its metrics loop; a reset is at timestep 0, and its episode ends
         * with the first step */
        env->episode_end_timestep = env->timestep > 0 ? env->timestep : 1;
        context->blameless_collision = 1;
    }
    return hit;
}

static int collision_check(Drive *env, int agent_idx) {
    SimFastEnv *fast = sim_fast_env_for(env);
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

/* Gathers active red lights (at env->timestep) and precomputes StopLineFrame for valid stop signs once per c_step. */
static void sim_take_traffic_snapshot(Drive *env, SimTrafficSnapshot *traffic) {
    traffic->ready = 0;
    bool want_red = env->traffic_lights_enabled && env->obs_slots_traffic_controls_n && !env->disable_red_light_infractions;
    bool want_ss = env->stop_signs_enabled && env->obs_slots_traffic_controls_n;
    if (!want_red && !want_ss) {
        return;
    }
    int n = env->num_traffic_elements;
    if (n < 0 || !sim_traffic_snapshot_reserve(traffic, want_red ? n : 0, want_ss ? n : 0)) {
        return;
    }
    int red_count = 0;
    int ss_count = 0;
    for (int i = 0; i < n; i++) {
        TrafficControlElement *tc = &env->traffic_elements[i];
        if (want_red && tc->type == TRAFFIC_CONTROL_TYPE_TRAFFIC_LIGHT && env->timestep >= 0
            && env->timestep < tc->state_size && tc->states[env->timestep] == TRAFFIC_CONTROL_STATE_RED) {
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
    traffic->ready = 1;
}

/* drive.h check_red_light_footprint(..., include_yellow = false) over traffic->red_* */
SIM_AVX512 static bool check_red_light_violation_avx512(Drive *env, int agent_idx, const SimTrafficSnapshot *traffic) {
    Agent *agent = &env->agents[agent_idx];
    bool was_latched = agent->red_light_latched_idx != -1;
    if (!was_latched && traffic->red_count == 0) {
        return false;
    }
    bool eval_semantics = (env->eval_mode && !env->eval_training_render) || env->cosim_eval_semantics;
    float front_offset_m = 0.5f * agent->sim_length + (eval_semantics ? 0.0f : env->red_light_train_front_margin_m);
    float rear_offset_m = 0.5f * agent->sim_length + RED_LIGHT_TAIL_CLEARANCE_M;
    float front_x = agent->sim_x + front_offset_m * agent->cos_heading;
    float front_y = agent->sim_y + front_offset_m * agent->sin_heading;
    float rear_x = agent->sim_x - rear_offset_m * agent->cos_heading;
    float rear_y = agent->sim_y - rear_offset_m * agent->sin_heading;
    if (was_latched) {
        TrafficControlElement *latched_light = &env->traffic_elements[agent->red_light_latched_idx];
        if (segment_crosses_stop_line(latched_light, rear_x, rear_y, front_x, front_y)) {
            return false;
        }
        agent->red_light_latched_idx = -1;
        if (traffic->red_count == 0) {
            return false;
        }
    }
    const __m512 agent_x = _mm512_set1_ps(agent->sim_x);
    const __m512 agent_y = _mm512_set1_ps(agent->sim_y);
    const __m512 agent_z = _mm512_set1_ps(agent->sim_z);
    const __m512 trigger_dist_sq = _mm512_set1_ps(RED_LIGHT_TRIGGER_DIST_SQ);
    const __m512 z_buffer = _mm512_set1_ps(Z_BUFFER);
    for (int j = 0; j < traffic->red_count; j += 16) {
        int remaining = traffic->red_count - j;
        __mmask16 in_list = remaining >= 16 ? (__mmask16) 0xFFFF : (__mmask16) ((1u << remaining) - 1u);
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
            if (fabsf(compute_heading_diff(agent->sim_heading, tc->heading)) >= RED_LIGHT_ENTER_HEADING_THRESHOLD) {
                continue;
            }
            if (!segment_crosses_stop_line(tc, rear_x, rear_y, front_x, front_y)) {
                continue;
            }
            agent->red_light_latched_idx = idx;
            return !was_latched;
        }
    }
    return false;
}

static bool check_red_light_violation(Drive *env, int agent_idx) {
    SimFastEnv *fast = sim_fast_env_for(env);
    if (fast != NULL && fast->traffic.ready) {
        return check_red_light_violation_avx512(env, agent_idx, &fast->traffic);
    }
    return check_red_light_violation_reference(env, agent_idx);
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
    SimFastEnv *fast = sim_fast_env_for(env);
    if (fast != NULL && fast->traffic.ready) {
        return update_stop_sign_state_avx512(env, agent_idx, &fast->traffic);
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

    // every agent, not only policy ones: partners' seconds_stopped is observed (fused with the collision snapshot)
    sim_update_stopped_and_collision_snapshot(env, &fast->collision);
    sim_take_traffic_snapshot(env, &fast->traffic);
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
