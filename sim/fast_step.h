/* Fast versions of four functions of the simulator's step (not in the reference): c_step, collision_check,
 * update_agent_z and find_lane_and_offroad. Each gives the reference's results bit for bit, and each runs the
 * reference's function (<name>_reference, renamed by sim/override_drive_header.cmake) when the calling thread's
 * context is not set up for the sub-environment (sim_fast_env_for, sim/fast_map.h).
 *
 * Included by sim.c after sim/fast_observations.h.
 *
 * Why (profile with every core simulating, 2026-11-24, PLAN.md section 10): find_lane_and_offroad was 20.5 % of a
 * step, update_agent_z 8.7 %, collision_check 6.5 %, and all three wait for scattered memory: a lane's points come
 * from four arrays behind a 112-byte element header, a grid point's coordinates through its road element, and
 * collision_check reads the fields of every other agent (118 on average) from 800-byte Agent structs, with a square
 * root of the other agent's step per pair.
 *
 * What changes, and why the results stay the same:
 *   - c_step is the reference's, statement by statement, with one addition: after the agents moved and before
 *     compute_metrics runs, it takes collision_check's view of every agent once (position, radius, step length,
 *     whether the check considers it). Nothing between the snapshot and the end of the metrics loop changes those
 *     fields (assumption 2).
 *   - collision_check: the reference's pair pre-test (radius sum plus margin plus both steps against the distance of
 *     the centres) 16 agents at a time with the same operations in the same order (this unit is compiled with
 *     -ffp-contract=off, so a vector lane gives the bits of the scalar instruction), then the reference's box test
 *     for the agents that pass it, in the reference's order; the first hit is returned, as in the reference.
 *   - update_agent_z: the reference's points (the entities of the same 3 x 3 cells in the same order, capped at the
 *     same count) from the side table's copies of their coordinates. The reference computes a depth point for every
 *     point within Z_BUFFER and then uses only the current lane's if there are any; here only the points it uses get
 *     one. They are sorted by glibc's qsort with the reference's comparator from 3 points up, so the order among
 *     equal distances is the reference's; 2 points are ordered with the comparator directly, as any sort orders two.
 *   - find_lane_and_offroad and its helpers: the reference's statements on the side table's copies of the element
 *     header and the points (x, y, z, heading side by side).
 *
 * Assumptions about the verbatim sources (re-check them when sim/drive changes; the drift check forces a look):
 *   1. drive.h c_step, collision_check, update_agent_z with get_neighbors_entities, and find_lane_and_offroad with
 *      lane_segment_distance_sq, scan_lane_segment_range, find_closest_lane_segment, road_edge_segment_crosses_agent
 *      and crosses_road_edge_in_window are what is transcribed below.
 *   2. Within c_step's metrics loop no agent's sim_x, sim_y, prev_x, prev_y, radius, removed or sim_valid changes:
 *      compute_metrics changes its own agent's metrics, lane, goals, logs and `stopped` (the infraction behaviours
 *      are IGNORE and STOP), compute_rewards rewards and logs; and c_step reaches collision_check only through
 *      compute_metrics.
 *   3. Road element points and the grid do not change after a map is loaded (the side table is a copy).
 */

/* ---- collision_check -------------------------------------------------------------------------------------------- */

/* collision_check's view of every agent of env, in its loop's order: active agents, then static ones. On a failed
 * allocation the snapshot stays not ready and collision_check runs the reference's. */
static void sim_take_collision_snapshot(Drive *env, SimCollisionSnapshot *snapshot) {
    snapshot->ready = 0;
    int count = env->num_agents;
    if (count < 0 || !sim_collision_snapshot_reserve(snapshot, count)) {
        return;
    }
    for (int i = 0; i < count; i++) {
        int index = (i < env->active_agent_count) ? env->active_agent_indices[i]
                                                  : env->static_agent_indices[i - env->active_agent_count];
        const Agent *agent = &env->agents[index];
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

static int collision_check(Drive *env, int agent_idx) {
    SimFastEnv *fast = sim_fast_env_for(env);
    if (fast != NULL && fast->collision.ready) {
        return collision_check_avx512(env, agent_idx, &fast->collision);
    }
    return collision_check_reference(env, agent_idx);
}

/* ---- update_agent_z --------------------------------------------------------------------------------------------- */

static void update_agent_z_fast(Drive *env, Agent *agent, const SimFastMap *map) {
    static const int z_offsets[Z_QUERY_CELL_COUNT][2]
        = {{-1, -1}, {0, -1}, {1, -1}, {-1, 0}, {0, 0}, {1, 0}, {-1, 1}, {0, 1}, {1, 1}};
    enum { MAX_LISTED = MAX_ENTITIES_PER_CELL * Z_QUERY_CELL_COUNT };
    /* get_neighbors_entities: the entities of the 3 x 3 cells in this order, at most MAX_LISTED */
    int index = get_grid_index(env, agent->sim_x, agent->sim_y);
    if (index == -1) {
        return;
    }
    const GridMap *grid = env->grid_map;
    int cell_x = index % grid->grid_cols;
    int cell_y = index / grid->grid_cols;
    int listed = 0;
    int within[MAX_LISTED]; /* grid point indices within Z_BUFFER of the agent, in list order */
    int within_count = 0;
    int lane_count = 0; /* of them on the agent's current lane */
    for (int i = 0; i < Z_QUERY_CELL_COUNT; i++) {
        int nx = cell_x + z_offsets[i][0];
        int ny = cell_y + z_offsets[i][1];
        if (nx < 0 || nx >= grid->grid_cols || ny < 0 || ny >= grid->grid_rows) {
            continue;
        }
        int neighbor_idx = ny * grid->grid_cols + nx;
        int count = grid->cell_entities_count[neighbor_idx];
        if (count <= 0) {
            continue;
        }
        int first = (int) (grid->cells[neighbor_idx] - grid->entity_pool);
        for (int j = 0; j < count && listed < MAX_LISTED; j++) {
            listed++;
            const SimGridPoint *point = &map->grid_points[first + j];
            float dz = agent->sim_z - point->z;
            if (!(fabsf(dz) < Z_BUFFER)) {
                continue;
            }
            within[within_count++] = first + j;
            lane_count += point->entity_idx == agent->current_lane_idx;
        }
    }
    if (listed <= 0) {
        return;
    }
    /* the reference's neighbours: the current lane's points if it has any within Z_BUFFER, else all of them */
    DepthPoint neighbors[MAX_LISTED];
    int neighbor_count = 0;
    for (int k = 0; k < within_count; k++) {
        const SimGridPoint *point = &map->grid_points[within[k]];
        if (lane_count > 0 && point->entity_idx != agent->current_lane_idx) {
            continue;
        }
        float dz = agent->sim_z - point->z;
        float dx = agent->sim_x - point->x;
        float dy = agent->sim_y - point->y;
        DepthPoint depth_point = {fabsf(dz), sqrtf(dx * dx + dy * dy + dz * dz), point->z};
        neighbors[neighbor_count++] = depth_point;
    }
    if (neighbor_count <= 0) {
        return;
    }
    if (neighbor_count >= 3) {
        qsort(neighbors, neighbor_count, sizeof(DepthPoint), compare_depthpoint);
    } else if (neighbor_count == 2 && compare_depthpoint(&neighbors[0], &neighbors[1]) > 0) {
        DepthPoint swap = neighbors[0];
        neighbors[0] = neighbors[1];
        neighbors[1] = swap;
    }
    int check_count = (neighbor_count < Z_NUM_PT_AVG) ? neighbor_count : Z_NUM_PT_AVG;
    float sum_z = 0.0f;
    for (int i = 0; i < check_count; i++) {
        sum_z += neighbors[i].z;
    }
    agent->sim_z = sum_z / check_count;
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

/* drive.h lane_segment_distance_sq on the side table's points */
static inline float sim_lane_segment_distance_sq(
    const SimRoadPoint *points,
    int seg_idx,
    float agent_x,
    float agent_y,
    float *cross_out) {
    float seg_start_x = points[seg_idx].x;
    float seg_start_y = points[seg_idx].y;
    float seg_end_x = points[seg_idx + 1].x;
    float seg_end_y = points[seg_idx + 1].y;
    float seg_dx = seg_end_x - seg_start_x;
    float seg_dy = seg_end_y - seg_start_y;
    float seg_length_sq = seg_dx * seg_dx + seg_dy * seg_dy;
    float to_agent_x = agent_x - seg_start_x;
    float to_agent_y = agent_y - seg_start_y;
    float cross = seg_dx * to_agent_y - seg_dy * to_agent_x;
    *cross_out = cross;
    if (seg_length_sq <= 1e-6f) {
        return to_agent_x * to_agent_x + to_agent_y * to_agent_y;
    }
    float t = (to_agent_x * seg_dx + to_agent_y * seg_dy) / seg_length_sq;
    if (t <= 0.0f) {
        return to_agent_x * to_agent_x + to_agent_y * to_agent_y;
    }
    if (t >= 1.0f) {
        float dxe = agent_x - seg_end_x;
        float dye = agent_y - seg_end_y;
        return dxe * dxe + dye * dye;
    }
    return (cross * cross) / seg_length_sq;
}

/* drive.h scan_lane_segment_range on the side table's points */
static void sim_scan_lane_segment_range(
    const SimRoadPoint *points,
    const Agent *agent,
    int seg_first,
    int seg_last,
    int *closest_seg_idx,
    float *min_dist_sq,
    float *closest_cross) {
    *closest_seg_idx = 0;
    *min_dist_sq = 1e18f;
    *closest_cross = 0.0f;
    for (int seg_idx = seg_first; seg_idx <= seg_last; seg_idx++) {
        if (fabsf(points[seg_idx].z - agent->sim_z) > Z_BUFFER) {
            continue;
        }
        float cross;
        float dist_sq = sim_lane_segment_distance_sq(points, seg_idx, agent->sim_x, agent->sim_y, &cross);
        if (dist_sq < *min_dist_sq) {
            *min_dist_sq = dist_sq;
            *closest_seg_idx = seg_idx;
            *closest_cross = cross;
        }
    }
}

/* drive.h find_closest_lane_segment on the side table's element and points */
static bool sim_find_closest_lane_segment(
    const SimRoadElement *element,
    const SimRoadPoint *points,
    const Agent *agent,
    const LaneQueryEntry *entry,
    float window_margin_m,
    float max_distance_m,
    int *closest_seg_idx,
    float *min_dist_sq,
    float *closest_cross) {
    sim_scan_lane_segment_range(
        points,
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
    sim_scan_lane_segment_range(
        points,
        agent,
        0,
        element->segment_size - 2,
        closest_seg_idx,
        min_dist_sq,
        closest_cross);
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

/* drive.h crosses_road_edge_in_window on the side table */
static bool sim_crosses_road_edge_in_window(Drive *env, const SimFastMap *map, Agent *agent, int cell_idx) {
    GridMap *grid = env->grid_map;
    const LaneQueryEntry *entries = &grid->lane_query_pool[grid->lane_query_offset[cell_idx]];
    int entry_count = grid->lane_query_offset[cell_idx + 1] - grid->lane_query_offset[cell_idx];
    for (int i = 0; i < entry_count; i++) {
        const SimRoadElement *element = &map->elements[entries[i].entity_idx];
        if (is_road_edge(element->type)
            && sim_road_edge_segment_crosses_agent(&map->points[element->first_point], entries[i].seg_first, agent)) {
            return true;
        }
    }
    return false;
}

/* drive.h find_lane_and_offroad on the side table, statement by statement */
static void find_lane_and_offroad_fast(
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

    // Window candidates in grid order: road edges (offroad crossing) and drivable lanes (association)
    for (int i = 0; i < entry_count; i++) {
        const LaneQueryEntry *entry = &entries[i];
        int entity_idx = entry->entity_idx;
        const SimRoadElement *element = &map->elements[entity_idx];
        const SimRoadPoint *points = &map->points[element->first_point];

        if (is_road_edge(element->type)) {
            is_offroad = sim_road_edge_segment_crosses_agent(points, entry->seg_first, agent);
            if (is_offroad) {
                break;
            }
            continue;
        }

        int closest_seg_idx;
        float min_dist_sq, closest_cross;
        if (!sim_find_closest_lane_segment(
                element,
                points,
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

    // every agent, not only policy ones: partners' seconds_stopped is observed
    for (int j = 0; j < env->num_agents; j++) {
        int agent_idx = (j < env->active_agent_count) ? env->active_agent_indices[j]
                                                      : env->static_agent_indices[j - env->active_agent_count];
        Agent *agent = &env->agents[agent_idx];
        if (agent->sim_speed < AGENT_STOPPED_SPEED_THRESHOLD) {
            agent->seconds_stopped += env->dt;
        } else {
            agent->seconds_stopped = 0.0f;
        }
    }

    sim_take_collision_snapshot(env, &fast->collision); /* not in the reference: see the file comment */
    for (int i = 0; i < env->active_agent_count; i++) {
        int agent_idx = env->active_agent_indices[i];
        if (env->agents[agent_idx].stopped || env->agents[agent_idx].removed) {
            continue;
        }
        compute_metrics(env, agent_idx, i);
        compute_rewards(env, i);
    }
    fast->collision.ready = 0; /* not in the reference */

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
