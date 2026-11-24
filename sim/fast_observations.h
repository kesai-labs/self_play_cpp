/* Exact AVX-512 versions of the simulator's observation code (not in the reference).
 *
 * Included by sim.c after <drive.h> and sim/fast_map.h. <drive.h> is the build tree's copy of the verbatim
 * sim/drive/drive.h with the definitions of compute_observations and write_road_obs_kind renamed to *_reference
 * (sim/CMakeLists.txt, sim/override_drive_header.cmake). This file defines the two names again: each runs the version
 * below or the reference's function. Every caller inside drive.h (c_step, c_reset, write_road_obs) reaches them.
 *
 * Why: with all cores of a node simulating, building observations is 60 % of the simulator's time (perf on a
 * 2 x EPYC 9755 node, 2026-11-21; 53.5 % on the dev PC on 2026-11-24 after the first version of this file): the road
 * rows 38 %, the partner rows 22 %, the traffic-control rows 4 %. All spend most of it in scans over candidates with
 * a hard-to-predict branch per candidate (about 65 road segments are kept per agent out of a few hundred in its
 * cell's neighbourhood, about 17 partners out of every agent of the sub-environment, 4 traffic controls out of every
 * one on the map) and in fetching the candidates' data from scattered memory.
 *
 * What changes, and why the result is bit-identical to the reference:
 *   - The scans. They compute, 16 candidates at a time, which candidates the reference's own tests keep,
 *     with the same IEEE operations in the same order (subtract, multiply, add, compare; no FMA: this translation
 *     unit is compiled with -ffp-contract=off, and nothing here may be compiled without it). A vector lane of
 *     these operations gives the bits the scalar instruction gives.
 *   - The data they read: the road segments from the side table's copy of segment_pool, whose records carry a lane
 *     row's lane and lane-graph index in place of a flag the rows do not read (sim/fast_map.h SimRoadSegment), the
 *     other agents' partner-row fields and the traffic controls' stop-line midpoints from arrays filled once per
 *     compute_observations call with the same values (the midpoints with the reference's own expression).
 *   - Everything that writes an observation value is the reference's code, statement by statement, on the
 *     candidates the scans kept. The road rows take the projected midpoint (rel_x, rel_y) from the scan's
 *     vectors instead of projecting it again, and a lane row its lane and lane-graph index from the side table:
 *     the same operations on the same values.
 *   - The partner selection (the 20 nearest of the candidates in range) keeps the nearest in a sorted buffer in
 *     one pass. Without equal distances that is what the reference's selection sort leaves; with equal distances
 *     (which decide the order by the sort's swaps) each minimum is found with a vector scan and the reference's
 *     swap is done. The traffic-control selection is the reference's loop.
 *   - Road dropout: the reference writes a row for every candidate found and then copies a random subset to the
 *     observation; here the subset is chosen first, with the same draws, and only its rows are written
 *     (write_road_obs_kind_avx512 says why that is the same).
 *   - The random draws (partner blindness, road dropout) happen at the same points with the same arguments, so
 *     the simulator's state evolves identically.
 * tests/env/test_fast_observations.cpp steps two workers with the same seeds, one with the fast paths and one with
 * the reference's functions, and compares every observation, reward and flag bit for bit; the trace tests against
 * the Python reference run with the fast paths.
 *
 * Assumptions about the verbatim sources (re-check them when sim/drive changes; the drift check forces a look):
 *   1. map_data.h add_entity_to_grid: entity_pool[i].pool_idx == i, so a cached neighbour index is also the
 *      index into segment_pool and the side table. Checked when the side table is built (sim_fast_map_build): a map
 *      that breaks it gets no side table, so its observations are the reference's functions'.
 *   2. drive.h compute_observations, write_partner_obs, write_road_obs_kind, write_road_obs_rows,
 *      lane_graph_distance_to_goal_m and write_traffic_control_obs are what is transcribed below;
 *      subsample_road_observation_rows draws depend only on its two counts.
 *   3. neighbor_cursor_next with pool_indices != NULL returns the candidates in list order without filtering.
 *   4. compute_observations changes no agent's partner-row fields and no traffic element (it changes the ego's
 *      partner_blindness_counter and the random state only).
 *
 * Not finite values: a NaN or infinite position keeps both versions equal except possibly for the sign bit of a
 * NaN in the result (the compiler may arrange a negation differently in the two copies of an expression); the
 * road scan cannot see one (see there), the partner selection hands lists with a NaN distance to the reference's
 * loop, and the rows are the reference's statements.
 *
 * The versions below run when the CPU has AVX-512 F, BW, DQ, VL and BMI1/2 (every machine of this project), the
 * calling SimVecEnv did not ask for the reference (sim_vec_env_use_reference_observations), sim.c set up the calling
 * thread's context for the sub-environment and its map has a side table (sim_fast_env_for); the road rows also need
 * the neighbour cache (use_neighbor_cache, the YAML default). Otherwise the reference's functions run.
 */
/* SIM_AVX512, the CPU check, the switch to the reference, the side table and the context (sim_fast_env_for) come
 * from sim/fast_map.h, which sim.c includes first. */

_Static_assert(sizeof(RoadObservationSegment) == 32, "the road scan gathers segments with a stride of 32 bytes");
_Static_assert(offsetof(RoadObservationSegment, mid_x_m) == 0 && offsetof(RoadObservationSegment, mid_y_m) == 4,
               "the road scan gathers mid_x_m and mid_y_m as one 64-bit element");
_Static_assert(sizeof(GridMapEntity) == 16, "GridMapEntity layout");

/* ---- Partner rows: drive.h write_partner_obs with a vector scan and a vector selection ---------------------- */

static inline void swap_partner_candidates(float *dist_sq, float *dz, int *index, int a, int b) {
    float tmp_dist_sq = dist_sq[a];
    float tmp_dz = dz[a];
    int tmp_index = index[a];
    dist_sq[a] = dist_sq[b];
    dz[a] = dz[b];
    index[a] = index[b];
    dist_sq[b] = tmp_dist_sq;
    dz[b] = tmp_dz;
    index[b] = tmp_index;
}

/* The reference's partial selection sort of the nearest partners (write_partner_obs), unchanged but on three
 * arrays instead of an array of structs: for every output position k < to_write, the first candidate at or after
 * k with the smallest distance is swapped to k. */
static void select_nearest_partners_reference(float *dist_sq, float *dz, int *index, int count, int to_write) {
    for (int k = 0; k < to_write; k++) {
        int nearest_idx = k;
        float nearest_dist_sq = dist_sq[k];
        for (int j = k + 1; j < count; j++) {
            if (dist_sq[j] < nearest_dist_sq) {
                nearest_dist_sq = dist_sq[j];
                nearest_idx = j;
            }
        }
        if (nearest_idx != k) {
            swap_partner_candidates(dist_sq, dz, index, k, nearest_idx);
        }
    }
}

/* The same selection with a vector scan for the minimum. With partners in range of 200 m the reference's scalar
 * scan runs over most agents of the sub-environment for each of the 20 positions and was 8 % of the simulator's
 * time. The vector scan remembers, per lane, the first vector in which the lane's minimum occurred; the smallest
 * index among the lanes that hold the overall minimum is the first candidate with that distance, which is what
 * the reference's strict < keeps. The swaps are the reference's, so equal distances come out in its order.
 * Needs: no NaN in dist_sq[0, count) (comparisons are then not a total order; the caller uses the reference's
 * loop), no -0 (so equal values are equal bits; distances are sums of squares), and the arrays readable and
 * writable up to the next multiple of 16 entries after count. */
SIM_AVX512 static void select_nearest_partners_avx512(float *dist_sq, float *dz, int *index, int count, int to_write) {
    const __m512 infinity_v = _mm512_set1_ps(INFINITY);
    const __m512i lane_ids = _mm512_set_epi32(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);
    const __m512i count_v = _mm512_set1_epi32(count);
    /* whole vectors are read: entries behind the list must not win */
    for (int j = count; j < ((count + 15) & ~15); j++) {
        dist_sq[j] = INFINITY;
    }
    for (int k = 0; k < to_write; k++) {
        int first_vector = k >> 4;
        /* lanes in front of k do not take part */
        __m512 best = _mm512_mask_mov_ps(
            _mm512_loadu_ps(dist_sq + first_vector * 16), (__mmask16) ((1u << (k & 15)) - 1u), infinity_v);
        __m512i best_vector = _mm512_set1_epi32(first_vector);
        for (int vector = first_vector + 1; vector * 16 < count; vector++) {
            __m512 values = _mm512_loadu_ps(dist_sq + vector * 16);
            __mmask16 smaller = _mm512_cmp_ps_mask(values, best, _CMP_LT_OQ);
            best = _mm512_mask_mov_ps(best, smaller, values);
            best_vector = _mm512_mask_mov_epi32(best_vector, smaller, _mm512_set1_epi32(vector));
        }
        __m512i first_index = _mm512_add_epi32(_mm512_slli_epi32(best_vector, 4), lane_ids);
        /* lanes that hold the minimum and a real candidate at or after k (a lane in front of k or behind the list
         * can only tie when the minimum itself is infinity) */
        __mmask16 holds_minimum = _mm512_cmp_ps_mask(best, _mm512_set1_ps(_mm512_reduce_min_ps(best)), _CMP_EQ_OQ)
                                  & _mm512_cmpge_epi32_mask(first_index, _mm512_set1_epi32(k))
                                  & _mm512_cmplt_epi32_mask(first_index, count_v);
        int nearest_idx = _mm512_mask_reduce_min_epi32(holds_minimum, first_index);
        if (nearest_idx != k) {
            swap_partner_candidates(dist_sq, dz, index, k, nearest_idx);
        }
    }
}

/* The same selection in one pass over the candidates, for lists without equal distances among the to_write nearest
 * (and none equal to the last of them): then the reference's selection sort leaves, at positions 0 .. to_write-1,
 * simply the to_write smallest in ascending order, whatever its swaps did. They are collected in a sorted buffer of
 * 32 register lanes (keys_low, keys_high; origin_* hold each key's position in the list): a candidate below the
 * current to_write-th smallest is inserted where it belongs, everything behind it moves up one lane.
 * Returns 1 and writes the three arrays' first to_write entries (the rest keeps the list in its original order,
 * which nothing reads), or returns 0 and leaves the arrays untouched when it found equal distances or to_write
 * is above 32: the caller then runs select_nearest_partners_avx512, which reproduces the reference's order among
 * equals. Needs what that function needs (no NaN, no -0, 16 spare entries).
 * On a loaded node this pass takes a third of the time of the 20 minimum scans it replaces. */
SIM_AVX512 static int select_nearest_partners_sorted_avx512(
    float *dist_sq, float *dz, int *index, int count, int to_write) {
    if (to_write > 32) {
        return 0;
    }
    if (to_write <= 0) {
        return 1;
    }
    __m512 keys_low = _mm512_set1_ps(INFINITY);
    __m512 keys_high = _mm512_set1_ps(INFINITY);
    __m512i origin_low = _mm512_setzero_si512();
    __m512i origin_high = _mm512_setzero_si512();
    float sorted_keys[32];
    int sorted_origin[32];
    /* an upper bound of the to_write-th smallest distance so far; candidates at or above it cannot be among the
     * to_write smallest (an equal one is a tie, which the check at the end finds) */
    float threshold = INFINITY;
    for (int base = 0; base < count; base += 16) {
        int remaining = count - base;
        __mmask16 in_list = remaining >= 16 ? (__mmask16) 0xFFFF : (__mmask16) ((1u << remaining) - 1u);
        unsigned int candidates
            = in_list & _mm512_cmp_ps_mask(_mm512_loadu_ps(dist_sq + base), _mm512_set1_ps(threshold), _CMP_LT_OQ);
        if (candidates == 0) {
            continue;
        }
        while (candidates != 0) {
            int position = base + __builtin_ctz(candidates);
            candidates &= candidates - 1;
            const __m512 key = _mm512_set1_ps(dist_sq[position]);
            const __m512i origin = _mm512_set1_epi32(position);
            /* the buffer is ascending, so the lanes that stay in place are its first p lanes */
            __mmask16 stay_low = _mm512_cmp_ps_mask(keys_low, key, _CMP_LE_OQ);
            __mmask16 stay_high = _mm512_cmp_ps_mask(keys_high, key, _CMP_LE_OQ);
            /* lane p takes the candidate: the first lane that does not stay (none when all 32 stay) */
            __mmask16 insert_low = (__mmask16) (stay_low ^ (((unsigned int) stay_low << 1) | 1u));
            __mmask16 insert_high = (__mmask16) (stay_high ^ (((unsigned int) stay_high << 1) | (stay_low >> 15)));
            /* every lane behind p takes its lower neighbour; the high half's lane 0 takes the low half's lane 15 */
            __m512 moved_high = _mm512_castsi512_ps(
                _mm512_alignr_epi32(_mm512_castps_si512(keys_high), _mm512_castps_si512(keys_low), 15));
            __m512 moved_low = _mm512_castsi512_ps(
                _mm512_alignr_epi32(_mm512_castps_si512(keys_low), _mm512_castps_si512(keys_low), 15));
            __m512i moved_origin_high = _mm512_alignr_epi32(origin_high, origin_low, 15);
            __m512i moved_origin_low = _mm512_alignr_epi32(origin_low, origin_low, 15);
            keys_high = _mm512_mask_mov_ps(_mm512_mask_mov_ps(moved_high, stay_high, keys_high), insert_high, key);
            keys_low = _mm512_mask_mov_ps(_mm512_mask_mov_ps(moved_low, stay_low, keys_low), insert_low, key);
            origin_high = _mm512_mask_mov_epi32(
                _mm512_mask_mov_epi32(moved_origin_high, stay_high, origin_high), insert_high, origin);
            origin_low
                = _mm512_mask_mov_epi32(_mm512_mask_mov_epi32(moved_origin_low, stay_low, origin_low), insert_low, origin);
        }
        _mm512_storeu_ps(sorted_keys, keys_low);
        _mm512_storeu_ps(sorted_keys + 16, keys_high);
        threshold = sorted_keys[to_write - 1];
    }
    _mm512_storeu_ps(sorted_keys, keys_low);
    _mm512_storeu_ps(sorted_keys + 16, keys_high);
    _mm512_storeu_si512(sorted_origin, origin_low);
    _mm512_storeu_si512(sorted_origin + 16, origin_high);
    /* Equal distances among the kept ones, or a candidate outside them that equals the last kept one: the order
     * then depends on the reference's swaps. An infinite last key is a lane no candidate reached (candidates
     * must be below the threshold, which starts at infinity): infinite distances also go the other way. */
    if (!(sorted_keys[to_write - 1] < INFINITY)) {
        return 0;
    }
    for (int k = 1; k < to_write; k++) {
        if (sorted_keys[k] == sorted_keys[k - 1]) {
            return 0;
        }
    }
    const __m512 last_kept = _mm512_set1_ps(sorted_keys[to_write - 1]);
    int at_most_last = 0;
    for (int base = 0; base < count; base += 16) {
        int remaining = count - base;
        __mmask16 in_list = remaining >= 16 ? (__mmask16) 0xFFFF : (__mmask16) ((1u << remaining) - 1u);
        at_most_last += __builtin_popcount(
            in_list & _mm512_cmp_ps_mask(_mm512_loadu_ps(dist_sq + base), last_kept, _CMP_LE_OQ));
    }
    if (at_most_last != to_write) {
        return 0;
    }
    float kept_dz[32];
    int kept_index[32];
    for (int k = 0; k < to_write; k++) {
        kept_dz[k] = dz[sorted_origin[k]];
        kept_index[k] = index[sorted_origin[k]];
    }
    for (int k = 0; k < to_write; k++) {
        dist_sq[k] = sorted_keys[k];
        dz[k] = kept_dz[k];
        index[k] = kept_index[k];
    }
    return 1;
}

/* The fields of another agent that a partner row reads (drive.h write_partner_obs), copied once per
 * compute_observations call: 40 bytes in place of the 800-byte Agent. Named as the Agent fields, so the row
 * statements below read as the reference's. */
typedef struct SimPartnerRow {
    float sim_x;
    float sim_y;
    float sim_vx;
    float sim_vy;
    float cos_heading;
    float sin_heading;
    float sim_length;
    float sim_width;
    float sim_speed_signed;
    float seconds_stopped;
} SimPartnerRow;

/* scan_x/y/z/index: position and agent index of every agent of the sub-environment in the reference's scan order
 * (compute_observations: active agents, then static ones), readable up to the next multiple of 16 entries;
 * partner_rows: their row fields in the same order. */
SIM_AVX512 static int write_partner_obs_avx512(
    Drive *env,
    Agent *ego,
    int ego_agent_idx,
    const float *scan_x,
    const float *scan_y,
    const float *scan_z,
    const int *scan_index,
    const SimPartnerRow *partner_rows,
    float *obs,
    int obs_idx,
    int *partner_count) {
    /* reference, unchanged: the blindness counter and its random draw */
    if (ego->partner_blindness_counter > 0) {
        ego->partner_blindness_counter--;
    }
    if (ego->partner_blindness_counter == 0 && ego->is_blind_partner && env->partner_blindness_trigger_prob > 0.0f
        && rng_uniform_f32(&env->rng_state) < env->partner_blindness_trigger_prob) {
        ego->partner_blindness_counter = env->partner_blindness_duration;
    }
    if (ego->partner_blindness_counter > 0) {
        *partner_count = 0;
        return obs_idx + env->obs_slots_partners_n * PARTNER_ROW_FEATURES;
    }

    /* The reference's nearby_agents array as three arrays; the third holds scan positions where the reference keeps
     * agent indices (the selection only moves it along, and partner_rows is in scan order). 16 spare entries: the
     * scan stores whole vectors. */
    int nearby_capacity = env->num_agents + 16;
    float nearby_dist_sq[nearby_capacity];
    float nearby_dz[nearby_capacity];
    int nearby_position[nearby_capacity];
    int nearby_count = 0;
    float range_sq = env->obs_range_partner_m * env->obs_range_partner_m;
    /* Vector form of the reference's branchless append: candidate j is kept when it is not the ego and
     * !(dist_sq > range_sq), with dist_sq = dx * dx + dy * dy + dz * dz summed left to right. Kept candidates
     * stay in scan order (compress). */
    const __m512 ego_x = _mm512_set1_ps(ego->sim_x);
    const __m512 ego_y = _mm512_set1_ps(ego->sim_y);
    const __m512 ego_z = _mm512_set1_ps(ego->sim_z);
    const __m512 range_sq_v = _mm512_set1_ps(range_sq);
    const __m512i ego_index_v = _mm512_set1_epi32(ego_agent_idx);
    const __m512i lane_ids = _mm512_set_epi32(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);
    __mmask16 kept_nan = 0; /* a kept candidate with a NaN distance: the selection below then runs in scalar */
    for (int j = 0; j < env->num_agents; j += 16) {
        int remaining = env->num_agents - j;
        __mmask16 in_list = remaining >= 16 ? (__mmask16) 0xFFFF : (__mmask16) ((1u << remaining) - 1u);
        __m512i index = _mm512_loadu_si512(scan_index + j);
        __m512 dx = _mm512_sub_ps(_mm512_loadu_ps(scan_x + j), ego_x);
        __m512 dy = _mm512_sub_ps(_mm512_loadu_ps(scan_y + j), ego_y);
        __m512 dz = _mm512_sub_ps(_mm512_loadu_ps(scan_z + j), ego_z);
        __m512 dist_sq
            = _mm512_add_ps(_mm512_add_ps(_mm512_mul_ps(dx, dx), _mm512_mul_ps(dy, dy)), _mm512_mul_ps(dz, dz));
        __mmask16 keep = in_list & _mm512_cmpneq_epi32_mask(index, ego_index_v)
                         & _mm512_cmp_ps_mask(dist_sq, range_sq_v, _CMP_NGT_UQ);
        _mm512_storeu_ps(nearby_dist_sq + nearby_count, _mm512_maskz_compress_ps(keep, dist_sq));
        _mm512_storeu_ps(nearby_dz + nearby_count, _mm512_maskz_compress_ps(keep, dz));
        __m512i position = _mm512_add_epi32(_mm512_set1_epi32(j), lane_ids);
        _mm512_storeu_si512(nearby_position + nearby_count, _mm512_maskz_compress_epi32(keep, position));
        nearby_count += __builtin_popcount(keep);
        kept_nan |= keep & _mm512_cmp_ps_mask(dist_sq, dist_sq, _CMP_UNORD_Q);
    }

    int partners_written = 0;
    int partners_to_write = (nearby_count < env->obs_slots_partners_n) ? nearby_count : env->obs_slots_partners_n;
    if (kept_nan != 0) {
        select_nearest_partners_reference(nearby_dist_sq, nearby_dz, nearby_position, nearby_count, partners_to_write);
    } else if (!select_nearest_partners_sorted_avx512(
                   nearby_dist_sq, nearby_dz, nearby_position, nearby_count, partners_to_write)) {
        select_nearest_partners_avx512(nearby_dist_sq, nearby_dz, nearby_position, nearby_count, partners_to_write);
    }

    /* reference, unchanged but for where the other agent's fields come from: the rows */
    for (int j = 0; j < partners_to_write && partners_written < env->obs_slots_partners_n; j++) {
        const SimPartnerRow *other = &partner_rows[nearby_position[j]];
        float rel_x, rel_y, rel_heading_x, rel_heading_y, rel_vx, rel_vy;
        project_point_to_ego_frame(ego, other->sim_x, other->sim_y, &rel_x, &rel_y);
        project_point_to_local(
            other->sim_vx,
            other->sim_vy,
            ego->sim_vx,
            ego->sim_vy,
            ego->cos_heading,
            ego->sin_heading,
            &rel_vx,
            &rel_vy);
        project_vector_to_ego_frame(ego, other->cos_heading, other->sin_heading, &rel_heading_x, &rel_heading_y);
        // float count: agent lengths are not range-checked at load, an int cast could overflow
        float piece_count = 1.0f;
        if (env->obs_partner_split_length_m > 0.0f && other->sim_length > env->obs_partner_split_length_m) {
            piece_count = ceilf(other->sim_length / env->obs_partner_split_length_m);
        }
        float piece_length_m = other->sim_length / piece_count;
        float rear_piece_offset_m = 0.5f * (piece_length_m - other->sim_length);
        int row_start = obs_idx;
        obs[obs_idx++] = (rel_x + rear_piece_offset_m * rel_heading_x) / env->obs_norm_xy_offset_m;
        obs[obs_idx++] = (rel_y + rear_piece_offset_m * rel_heading_y) / env->obs_norm_xy_offset_m;
        obs[obs_idx++] = nearby_dz[j] / env->obs_norm_z_m;
        obs[obs_idx++] = piece_length_m / env->obs_norm_veh_length_m;
        obs[obs_idx++] = other->sim_width / env->obs_norm_veh_width_m;
        obs[obs_idx++] = rel_heading_x;
        obs[obs_idx++] = rel_heading_y;
        obs[obs_idx++] = other->sim_speed_signed / env->obs_norm_speed_mps;
        obs[obs_idx++] = fminf(1.0f, other->seconds_stopped / MAX_STOPPED_SECONDS);
        obs[obs_idx++] = rel_vx / env->obs_norm_speed_mps;
        obs[obs_idx++] = rel_vy / env->obs_norm_speed_mps;
        partners_written++;
        for (int piece_idx = 1; (float) piece_idx < piece_count && partners_written < env->obs_slots_partners_n;
             piece_idx++) {
            float piece_offset_m = rear_piece_offset_m + (float) piece_idx * piece_length_m;
            memcpy(&obs[obs_idx], &obs[row_start], PARTNER_ROW_FEATURES * sizeof(float));
            obs[obs_idx] = (rel_x + piece_offset_m * rel_heading_x) / env->obs_norm_xy_offset_m;
            obs[obs_idx + 1] = (rel_y + piece_offset_m * rel_heading_y) / env->obs_norm_xy_offset_m;
            obs_idx += PARTNER_ROW_FEATURES;
            partners_written++;
        }
    }

    *partner_count = partners_written;
    return obs_idx + (env->obs_slots_partners_n - partners_written) * PARTNER_ROW_FEATURES;
}

/* ---- Traffic-control rows: drive.h write_traffic_control_obs with a vector scan -------------------------------- */

/* mid_x/y/z: the stop line's midpoint of every traffic element, computed as the reference computes it;
 * considered: 1 for the types the reference does not skip. Both readable up to the next multiple of 16 entries.
 * Built from env->traffic_elements at the start of each compute_observations call, because co-simulation changes the
 * traffic elements of a running sub-environment. */
SIM_AVX512 static int write_traffic_control_obs_avx512(
    Drive *env,
    Agent *ego,
    float *obs,
    int obs_idx,
    int *traffic_control_count,
    const float *mid_x,
    const float *mid_y,
    const float *mid_z,
    const int *considered) {
    /* the reference's visible_controls as two arrays; 16 spare entries: the scan stores whole vectors */
    int visible_capacity = env->num_traffic_elements + 16;
    int visible_idx[visible_capacity];
    float visible_dist_sq[visible_capacity];
    int visible_count = 0;
    /* the reference's tests in vector form: dist_sq = dx * dx + dy * dy + dz * dz left to right, skipped when
     * dist_sq > range * range (false for a NaN) */
    const __m512 ego_x = _mm512_set1_ps(ego->sim_x);
    const __m512 ego_y = _mm512_set1_ps(ego->sim_y);
    const __m512 ego_z = _mm512_set1_ps(ego->sim_z);
    const __m512 range_sq = _mm512_set1_ps(env->obs_range_traffic_control_m * env->obs_range_traffic_control_m);
    const __m512i lane_ids = _mm512_set_epi32(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);
    const __m512i zero = _mm512_setzero_si512();
    for (int j = 0; j < env->num_traffic_elements; j += 16) {
        int remaining = env->num_traffic_elements - j;
        __mmask16 in_list = remaining >= 16 ? (__mmask16) 0xFFFF : (__mmask16) ((1u << remaining) - 1u);
        __m512 dx = _mm512_sub_ps(_mm512_loadu_ps(mid_x + j), ego_x);
        __m512 dy = _mm512_sub_ps(_mm512_loadu_ps(mid_y + j), ego_y);
        __m512 dz = _mm512_sub_ps(_mm512_loadu_ps(mid_z + j), ego_z);
        __m512 dist_sq
            = _mm512_add_ps(_mm512_add_ps(_mm512_mul_ps(dx, dx), _mm512_mul_ps(dy, dy)), _mm512_mul_ps(dz, dz));
        __mmask16 keep = in_list & _mm512_cmpneq_epi32_mask(_mm512_loadu_si512(considered + j), zero)
                         & _mm512_cmp_ps_mask(dist_sq, range_sq, _CMP_NGT_UQ);
        _mm512_storeu_si512(visible_idx + visible_count,
                            _mm512_maskz_compress_epi32(keep, _mm512_add_epi32(_mm512_set1_epi32(j), lane_ids)));
        _mm512_storeu_ps(visible_dist_sq + visible_count, _mm512_maskz_compress_ps(keep, dist_sq));
        visible_count += __builtin_popcount(keep);
    }

    /* reference, unchanged but for the two arrays: the selection and the rows */
    int controls_to_observe
        = (visible_count < env->obs_slots_traffic_controls_n) ? visible_count : env->obs_slots_traffic_controls_n;
    for (int k = 0; k < controls_to_observe; k++) {
        int nearest_idx = k;
        float nearest_dist_sq = visible_dist_sq[k];
        for (int j = k + 1; j < visible_count; j++) {
            if (visible_dist_sq[j] < nearest_dist_sq) {
                nearest_dist_sq = visible_dist_sq[j];
                nearest_idx = j;
            }
        }
        if (nearest_idx != k) {
            int temp_idx = visible_idx[k];
            float temp_dist_sq = visible_dist_sq[k];
            visible_idx[k] = visible_idx[nearest_idx];
            visible_dist_sq[k] = visible_dist_sq[nearest_idx];
            visible_idx[nearest_idx] = temp_idx;
            visible_dist_sq[nearest_idx] = temp_dist_sq;
        }
    }

    int yellow_scan_steps = (int) ceilf(env->traffic_light_yellow_max_s / env->dt);
    int controls_written = 0;
    for (int j = 0; j < controls_to_observe && controls_written < env->obs_slots_traffic_controls_n; j++) {
        TrafficControlElement *tc = &env->traffic_elements[visible_idx[j]];
        float rel_x1, rel_y1, rel_x2, rel_y2;
        project_point_to_ego_frame(ego, tc->stop_line[0], tc->stop_line[1], &rel_x1, &rel_y1);
        project_point_to_ego_frame(ego, tc->stop_line[3], tc->stop_line[4], &rel_x2, &rel_y2);
        float rel_z = (tc->stop_line[2] + tc->stop_line[5]) * 0.5f - ego->sim_z;
        int light_state = TRAFFIC_CONTROL_STATE_UNKNOWN;
        if (tc->type == TRAFFIC_CONTROL_TYPE_TRAFFIC_LIGHT) {
            light_state = (env->timestep >= 0 && env->timestep < tc->state_size) ? tc->states[env->timestep]
                                                                                 : TRAFFIC_CONTROL_STATE_OFF;
        } else if (tc->type == TRAFFIC_CONTROL_TYPE_STOP_SIGN && visible_idx[j] == ego->stop_sign_target_idx) {
            // the ego's own stop sign reads red until it stood still in the trigger box, then green
            light_state = ego->stop_sign_stop_completed ? TRAFFIC_CONTROL_STATE_GREEN : TRAFFIC_CONTROL_STATE_RED;
        }

        obs[obs_idx++] = rel_x1 / env->obs_norm_xy_offset_m;
        obs[obs_idx++] = rel_y1 / env->obs_norm_xy_offset_m;
        obs[obs_idx++] = rel_x2 / env->obs_norm_xy_offset_m;
        obs[obs_idx++] = rel_y2 / env->obs_norm_xy_offset_m;
        obs[obs_idx++] = rel_z / env->obs_norm_z_m;
        if (env->obs_traffic_light_yellow_remaining) {
            float yellow_remaining_s = light_state == TRAFFIC_CONTROL_STATE_YELLOW
                ? yellow_remaining_steps(tc, env->timestep, yellow_scan_steps) * env->dt
                : 0.0f;
            obs[obs_idx++]
                = fminf(yellow_remaining_s, env->traffic_light_yellow_max_s) / env->traffic_light_yellow_max_s;
        }
        obs[obs_idx++] = tc->type;
        obs[obs_idx++] = light_state;
        controls_written++;
    }

    *traffic_control_count = controls_written;
    return obs_idx + (env->obs_slots_traffic_controls_n - controls_written) * traffic_control_feature_count(env);
}

/* ---- drive.h compute_observations with the partner scan list as arrays -------------------------------------- */

SIM_AVX512 static void compute_observations_avx512(Drive *env) {
    int obs_per_agent = compute_observation_size(env);
    memset(env->observations, 0, obs_per_agent * env->active_agent_count * sizeof(float));
    /* The reference's partner_scan (x, y, z, agent index per agent) as four arrays, padded to whole vectors; the
     * scan masks the padding by position, its values only have to be readable. */
    int scan_capacity = (env->num_agents + 15) / 16 * 16 + 16;
    float scan_x[scan_capacity];
    float scan_y[scan_capacity];
    float scan_z[scan_capacity];
    int scan_index[scan_capacity];
    SimPartnerRow partner_rows[scan_capacity];
    for (int j = 0; j < env->num_agents; j++) {
        int index = (j < env->active_agent_count) ? env->active_agent_indices[j]
                                                  : env->static_agent_indices[j - env->active_agent_count];
        Agent *agent = &env->agents[index];
        scan_x[j] = agent->sim_x;
        scan_y[j] = agent->sim_y;
        scan_z[j] = agent->sim_z;
        scan_index[j] = index;
        partner_rows[j] = (SimPartnerRow) {agent->sim_x, agent->sim_y, agent->sim_vx, agent->sim_vy,
                                           agent->cos_heading, agent->sin_heading, agent->sim_length, agent->sim_width,
                                           agent->sim_speed_signed, agent->seconds_stopped};
    }
    for (int j = env->num_agents; j < scan_capacity; j++) {
        scan_x[j] = 0.0f;
        scan_y[j] = 0.0f;
        scan_z[j] = 0.0f;
        scan_index[j] = -1;
    }
    /* The traffic elements' stop-line midpoints as write_traffic_control_obs computes them, and whether it considers
     * their type at all, padded to whole vectors. */
    int tc_capacity = (env->num_traffic_elements + 15) / 16 * 16 + 16;
    float tc_mid_x[tc_capacity];
    float tc_mid_y[tc_capacity];
    float tc_mid_z[tc_capacity];
    int tc_considered[tc_capacity];
    for (int j = 0; j < tc_capacity; j++) {
        tc_mid_x[j] = 0.0f;
        tc_mid_y[j] = 0.0f;
        tc_mid_z[j] = 0.0f;
        tc_considered[j] = 0;
    }
    for (int j = 0; j < env->num_traffic_elements; j++) {
        TrafficControlElement *tc = &env->traffic_elements[j];
        tc_considered[j] = !(tc->type == TRAFFIC_CONTROL_TYPE_NONE
                             || (tc->type == TRAFFIC_CONTROL_TYPE_TRAFFIC_LIGHT && !env->traffic_lights_enabled)
                             || (tc->type == TRAFFIC_CONTROL_TYPE_STOP_SIGN && !env->stop_signs_enabled)
                             || tc->type == TRAFFIC_CONTROL_TYPE_YIELD_SIGN);
        tc_mid_x[j] = (tc->stop_line[0] + tc->stop_line[3]) * 0.5f;
        tc_mid_y[j] = (tc->stop_line[1] + tc->stop_line[4]) * 0.5f;
        tc_mid_z[j] = (tc->stop_line[2] + tc->stop_line[5]) * 0.5f;
    }
    /* reference, unchanged except for the partner and traffic-control calls */
    for (int i = 0; i < env->active_agent_count; i++) {
        float *obs = &env->observations[i * obs_per_agent];
        int agent_idx = env->active_agent_indices[i];
        Agent *ego = &env->agents[agent_idx];
        int partner_count = 0;
        int lane_count = 0;
        int boundary_count = 0;
        int traffic_control_count = 0;
        int obs_idx = write_ego_obs(env, ego, obs, 0);
        obs_idx = write_reward_target_obs(env, ego, obs, obs_idx);
        obs_idx = write_partner_obs_avx512(
            env, ego, agent_idx, scan_x, scan_y, scan_z, scan_index, partner_rows, obs, obs_idx, &partner_count);
        obs_idx = write_road_obs(env, ego, obs, obs_idx, &lane_count, &boundary_count);
        obs_idx = write_traffic_control_obs_avx512(
            env, ego, obs, obs_idx, &traffic_control_count, tc_mid_x, tc_mid_y, tc_mid_z, tc_considered);
        obs[obs_idx++] = (float) lane_count;
        obs[obs_idx++] = (float) boundary_count;
        obs[obs_idx++] = (float) partner_count;
        obs[obs_idx++] = (float) traffic_control_count;
        assert(obs_idx == obs_per_agent);
    }
}

static void compute_observations(Drive *env) {
    SimFastEnv *fast = sim_fast_env_for(env);
    if (fast != NULL && fast->map != NULL) {
        compute_observations_avx512(env);
    } else {
        compute_observations_reference(env);
    }
}

/* ---- Road rows: drive.h write_road_obs_kind and write_road_obs_rows -------------------------------------------- */

/* The road segments the reference's loop would write rows for, in its order: index in segment_pool and
 * entity_pool, and midpoint in the ego frame. Each array has 16 entries more than the slot count, because the scan
 * stores whole vectors. */
typedef struct SimRoadCandidates {
    int *pool_index;
    float *rel_x;
    float *rel_y;
} SimRoadCandidates;

/* The scan of write_road_obs_rows without the row writes, for a cursor over cached neighbour indices
 * (pool_indices != NULL): the first slot_cap candidates of the list, in list order, that pass the reference's
 * range tests. Returns their number and leaves the cursor where the reference leaves it.
 * Candidate c of the list is segment segment_pool[pool_indices[c]] (assumption 1 in the file comment). The
 * midpoint's projection and the three tests are the reference's operations in vector form (see the file comment),
 * and the projected midpoints that the rows need are taken from the same vectors. */
SIM_AVX512 static int collect_road_candidates_avx512(
    const SimFastMap *map,
    Drive *env,
    const Agent *ego,
    NeighborCursor *neighbor_cursor,
    int slot_cap,
    SimRoadCandidates kept) {
    const uint16_t *pool_indices = neighbor_cursor->pool_indices;
    const int candidate_count = neighbor_cursor->count;
    const int first_candidate = neighbor_cursor->pos;
    if (slot_cap <= 0) {
        /* the reference's loop fetches one candidate before it tests the cap */
        if (first_candidate < candidate_count) {
            neighbor_cursor->pos = first_candidate + 1;
        }
        return 0;
    }

    const __m512 ego_x = _mm512_set1_ps(ego->sim_x);
    const __m512 ego_y = _mm512_set1_ps(ego->sim_y);
    const __m512 cos_heading = _mm512_set1_ps(ego->cos_heading);
    const __m512 sin_heading = _mm512_set1_ps(ego->sin_heading);
    const __m512 behind_limit = _mm512_set1_ps(-env->obs_range_road_behind_m);
    const __m512 front_limit = _mm512_set1_ps(env->obs_range_road_front_m);
    const __m512 side_limit = _mm512_set1_ps(env->obs_range_road_side_m);
    /* floats 0, 2, .. 14 of the first operand, then of the second (indices 16 and up): the x of 16 (x, y) pairs */
    const __m512i even_floats = _mm512_set_epi32(30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);
    const __m512i odd_floats = _mm512_set_epi32(31, 29, 27, 25, 23, 21, 19, 17, 15, 13, 11, 9, 7, 5, 3, 1);
    int rows_found = 0;
    int last_candidate_kept = -1;
    for (int chunk_start = first_candidate; chunk_start < candidate_count && rows_found < slot_cap;
         chunk_start += 16) {
        int remaining = candidate_count - chunk_start;
        __mmask16 in_list = remaining >= 16 ? (__mmask16) 0xFFFF : (__mmask16) ((1u << remaining) - 1u);
        /* A segment record's midpoint is its first 8 bytes (x, y), so one 64-bit gather element fetches both: two
         * gathers of 8 elements for the 16 candidates instead of two of 16, then x and y are separated again. Byte
         * offset of record i is 32 * i: gather index 4 * i with scale 8. The records are the side table's
         * (sim/fast_map.h SimRoadSegment), whose cache line the row of a kept candidate reads again. */
        __m512i pool_index = _mm512_cvtepu16_epi32(_mm256_maskz_loadu_epi16(in_list, pool_indices + chunk_start));
        __m512i gather_index = _mm512_slli_epi32(pool_index, 2);
        __m512 xy_low = _mm512_castsi512_ps(_mm512_mask_i32gather_epi64(
            _mm512_setzero_si512(), (__mmask8) in_list, _mm512_castsi512_si256(gather_index), map->segments, 8));
        __m512 xy_high = _mm512_castsi512_ps(_mm512_mask_i32gather_epi64(
            _mm512_setzero_si512(), (__mmask8) (in_list >> 8), _mm512_extracti64x4_epi64(gather_index, 1),
            map->segments, 8));
        __m512 mid_x = _mm512_permutex2var_ps(xy_low, even_floats, xy_high);
        __m512 mid_y = _mm512_permutex2var_ps(xy_low, odd_floats, xy_high);
        /* project_point_to_ego_frame: local_x = dx * cos + dy * sin, local_y = -dx * sin + dy * cos. The second is
         * computed as dy * cos - dx * sin, which is the same value bit for bit for every input that is not a NaN
         * and is what gcc makes of the reference's expression; a NaN would only differ in its sign bit, and none
         * can get here (map points are checked to be finite when a map is loaded, and an ego with a position
         * that is not finite has no grid cell and so no cached list: its cursor goes to the reference's
         * function). */
        __m512 dx = _mm512_sub_ps(mid_x, ego_x);
        __m512 dy = _mm512_sub_ps(mid_y, ego_y);
        __m512 local_x = _mm512_add_ps(_mm512_mul_ps(dx, cos_heading), _mm512_mul_ps(dy, sin_heading));
        __m512 local_y = _mm512_sub_ps(_mm512_mul_ps(dy, cos_heading), _mm512_mul_ps(dx, sin_heading));
        /* the reference's tests: rel_x < -behind || rel_x > front, fabsf(rel_y) > side (false for NaN) */
        __mmask16 rejected = _mm512_cmp_ps_mask(local_x, behind_limit, _CMP_LT_OQ)
                             | _mm512_cmp_ps_mask(local_x, front_limit, _CMP_GT_OQ)
                             | _mm512_cmp_ps_mask(_mm512_abs_ps(local_y), side_limit, _CMP_GT_OQ);
        unsigned int passing = in_list & (unsigned int) ~rejected & 0xFFFFu;
        if (passing == 0) {
            continue;
        }
        /* only as many as there are free slots, the first ones in list order */
        int free_slots = slot_cap - rows_found;
        int passing_count = __builtin_popcount(passing);
        if (passing_count > free_slots) {
            passing = _pdep_u32((1u << free_slots) - 1u, passing);
            passing_count = free_slots;
        }
        _mm512_storeu_si512(kept.pool_index + rows_found, _mm512_maskz_compress_epi32((__mmask16) passing, pool_index));
        _mm512_storeu_ps(kept.rel_x + rows_found, _mm512_maskz_compress_ps((__mmask16) passing, local_x));
        _mm512_storeu_ps(kept.rel_y + rows_found, _mm512_maskz_compress_ps((__mmask16) passing, local_y));
        rows_found += passing_count;
        last_candidate_kept = chunk_start + 31 - __builtin_clz(passing);
    }
    /* The cursor ends where the reference leaves it: at the list's end, or one candidate past the one that filled
     * the last row (its loop fetches the next candidate before it tests the cap). */
    if (rows_found >= slot_cap) {
        int next_position = last_candidate_kept + 2;
        neighbor_cursor->pos = next_position < candidate_count ? next_position : candidate_count;
    } else {
        neighbor_cursor->pos = candidate_count;
    }
    return rows_found;
}

/* drive.h lane_graph_distance_to_goal_m after its two index lookups, whose result the side table holds
 * (SimRoadSegment.lane_graph_idx_plus - 1: -1 where the reference returns -1 before reading a distance). */
static inline float sim_lane_graph_distance_to_goal_m(const Drive *env, int lane_graph_idx, int goal_graph_idx) {
    if (lane_graph_idx < 0) {
        return -1.0f;
    }
    float distance_m = env->lane_graph.distances[goal_graph_idx * env->lane_graph.n_lanes + lane_graph_idx];
    return (isfinite(distance_m) && distance_m >= 0.0f) ? distance_m : INFINITY;
}

/* One row of write_road_obs_rows for kept candidate k: the reference's statements after its range tests. */
static inline void write_road_row(
    const SimFastMap *map,
    Drive *env,
    const Agent *ego,
    int is_lane,
    SimRoadCandidates kept,
    int k,
    float width_clip_min_m,
    float width_clip_max_m,
    int goal_graph_idx,
    float ego_dist_to_goal_m,
    float *row) {
    const int pool_index = kept.pool_index[k];
    const SimRoadSegment *segment = &map->segments[pool_index]; /* segment_pool's values, see sim/fast_map.h */
    float rel_x = kept.rel_x[k];
    float rel_y = kept.rel_y[k];
    float rel_z = segment->mid_z_m - ego->sim_z;

    float rel_seg_dir_x, rel_seg_dir_y;
    project_vector_to_ego_frame(ego, segment->direction_x, segment->direction_y, &rel_seg_dir_x, &rel_seg_dir_y);

    row[0] = rel_x / env->obs_norm_xy_offset_m;
    row[1] = rel_y / env->obs_norm_xy_offset_m;
    row[2] = rel_z / env->obs_norm_z_m;
    row[3] = segment->half_length_m / env->obs_norm_road_seg_length_m;
    row[4] = rel_seg_dir_x;
    row[5] = rel_seg_dir_y;
    // Goal-distance features: absolute and relative to ego's lane->goal distance.
    if (is_lane) {
        /* entity_pool[pool_index].entity_idx and its lane-graph index from the side table's record, which checks
         * assumption 1 when it is built */
        int entity_idx = segment->entity_idx;
        int lane_graph_idx = (int) segment->lane_graph_idx_plus - 1;
        row[6] = clip(segment->width_m, width_clip_min_m, width_clip_max_m) / env->obs_norm_road_seg_width_m;
        float lane_dist_m
            = goal_graph_idx >= 0 ? sim_lane_graph_distance_to_goal_m(env, lane_graph_idx, goal_graph_idx) : -1.0f;
        write_lane_goal_distance_obs(lane_dist_m, ego_dist_to_goal_m, &row[7]);
        row[LANE_FEATURES] = env->lane_speed_limit_mps[entity_idx] / env->obs_norm_speed_mps;
    }
}

/* write_road_obs_kind for a cursor over cached neighbour indices. The reference writes a row for every candidate
 * it finds (up to slot_count) and, with road dropout, then copies a random kept_slot_count of them to the
 * observation. A row depends only on its candidate and the ego, and the random choice only on the two counts, so
 * this version finds the candidates, makes the same choice with the same draws, and writes only the chosen rows:
 * with the YAML defaults 65 rows per agent instead of 120. */
SIM_AVX512 static int write_road_obs_kind_avx512(
    const SimFastMap *map,
    Drive *env,
    Agent *ego,
    NeighborCursor *neighbor_cursor,
    float *dest,
    int slot_count,
    int kept_slot_count,
    int goal_graph_idx,
    float ego_dist_to_goal_m) {
    int is_lane = neighbor_cursor->obs_kind == OBS_ENTITY_LANE;
    int row_features = is_lane ? LANE_ROW_FEATURES : BOUNDARY_FEATURES;
    float width_clip_min_m = env->obs_lane_width_clip_max_m > 0.0f ? env->obs_lane_width_clip_min_m : 0.0f;
    float width_clip_max_m = env->obs_lane_width_clip_max_m > 0.0f ? env->obs_lane_width_clip_max_m : INFINITY;

    int kept_capacity = (slot_count > 0 ? slot_count : 0) + 16;
    int kept_pool_index[kept_capacity];
    float kept_rel_x[kept_capacity];
    float kept_rel_y[kept_capacity];
    SimRoadCandidates kept = {kept_pool_index, kept_rel_x, kept_rel_y};
    int rows_found = collect_road_candidates_avx512(map, env, ego, neighbor_cursor, slot_count, kept);
    if (!env->road_dropout_enabled) {
        for (int k = 0; k < rows_found; k++) {
            write_road_row(
                map,
                env,
                ego,
                is_lane,
                kept,
                k,
                width_clip_min_m,
                width_clip_max_m,
                goal_graph_idx,
                ego_dist_to_goal_m,
                &dest[k * row_features]);
        }
        return rows_found;
    }
    /* reference, unchanged: the choice of the rows that stay */
    int rows_kept = (rows_found < kept_slot_count) ? rows_found : kept_slot_count;
    int row_order[slot_count > 0 ? slot_count : 1];
    for (int k = 0; k < rows_found; k++) {
        row_order[k] = k;
    }
    subsample_road_observation_rows(&env->rng_state, row_order, rows_found, rows_kept);
    for (int k = 0; k < rows_kept; k++) {
        write_road_row(
            map,
            env,
            ego,
            is_lane,
            kept,
            row_order[k],
            width_clip_min_m,
            width_clip_max_m,
            goal_graph_idx,
            ego_dist_to_goal_m,
            &dest[k * row_features]);
    }
    return rows_kept;
}

static int write_road_obs_kind(
    Drive *env,
    Agent *ego,
    NeighborCursor *neighbor_cursor,
    float *dest,
    int slot_count,
    int kept_slot_count,
    int goal_graph_idx,
    float ego_dist_to_goal_m) {
    SimFastEnv *fast = sim_fast_env_for(env);
    if (fast != NULL && fast->map != NULL && neighbor_cursor->pool_indices != NULL) {
        return write_road_obs_kind_avx512(
            fast->map,
            env,
            ego,
            neighbor_cursor,
            dest,
            slot_count,
            kept_slot_count,
            goal_graph_idx,
            ego_dist_to_goal_m);
    }
    return write_road_obs_kind_reference(
        env, ego, neighbor_cursor, dest, slot_count, kept_slot_count, goal_graph_idx, ego_dist_to_goal_m);
}
