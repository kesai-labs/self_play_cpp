/* Exact AVX-512 versions of the simulator's observation code (not in the reference).
 *
 * Included by sim.c after <drive.h>, sim/fast_map.h and sim/tape_frame.h. <drive.h> is the build tree's copy of
 * sim/drive/drive.h with the definition of compute_observations renamed to compute_observations_reference
 * (sim/CMakeLists.txt, sim/override_drive_header.cmake). This file defines the name again: it runs the version
 * below or the reference's function. Every caller inside drive.h (c_step, c_reset) reaches it.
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
 *   - The data they read: the road scan the segments' midpoints from the side table's 8-byte copies, the road rows
 *     the side table's copy of segment_pool, whose records carry a lane row's lane and lane-graph index in place of
 *     a flag the rows do not read (sim/fast_map.h SimSegmentMidpoint, SimRoadSegment), the other agents' partner-row
 *     fields and the traffic controls' stop-line midpoints from arrays filled once per compute_observations call
 *     with the same values (the midpoints with the reference's own expression).
 *   - Everything that writes an observation value is the reference's code, statement by statement, on the
 *     candidates the scans kept; the road rows run those statements for 16 rows at a time (write_road_rows_avx512
 *     says why each lane gives the scalar statement's bits). They take the projected midpoint (rel_x, rel_y) from
 *     the scan's vectors instead of projecting it again, and a lane row its lane and lane-graph index from the side
 *     table: the same operations on the same values.
 *   - The road observation's order of work (select_road_obs_avx512, write_selected_road_obs_avx512): both kinds
 *     are scanned and thinned by the road dropout, then the traffic-control rows are written, then both kinds'
 *     rows. The draws stay in the reference's order (lanes, then boundaries; neither the rows nor the traffic
 *     controls draw anything, and none of the three reads what another writes).
 *   - A partner row's nine divisions and its fminf run 16 values at a time over the block of rows, after the
 *     reference's statements have stored the dividends (sim_divide_rows). With partner splitting on, the
 *     reference's row loop runs.
 *   - Float16 transport: an agent's row is built in a buffer of its own and converted from there
 *     (compute_observations_avx512, sim.c sim_vec_env_publish_float16); the values are the conversion of the
 *     float32 row the reference writes.
 *   - The partner selection (the 20 nearest of the candidates in range) keeps the nearest in a sorted buffer in
 *     one pass. Without equal distances that is what the reference's selection sort leaves; with equal distances
 *     (which decide the order by the sort's swaps) each minimum is found with a vector scan and the reference's
 *     swap is done. The traffic-control selection is the reference's loop.
 *   - Road dropout: the reference writes a row for every candidate found and then copies a random subset to the
 *     observation; here the subset is chosen first, with the same draws, and only its rows are written
 *     (select_two_road_kinds_avx512 says why that is the same). The draws come from a transcription of
 *     subsample_road_observation_rows and rng_below for both kinds (sim_subsample_two_road_kinds) that leaves out
 *     the division of every draw and makes the draws from the generator's outputs 8 at a time: the same outputs
 *     consumed, the same values drawn.
 *   - The random draws (partner blindness, road dropout) happen at the same points with the same arguments, so
 *     the simulator's state evolves identically.
 * tests/env/test_fast_observations.cpp steps two workers with the same seeds, one with the fast paths and one with
 * the reference's functions, and compares every observation, reward and flag bit for bit; the trace tests against
 * the Python reference run with the fast paths. An ego without a neighbour list gets the reference's
 * write_road_obs, which reaches the reference's write_road_obs_kind (until 2026-11-25 that name was overridden here
 * too, for a per-kind fast path that the two-step road observation left without a caller).
 *
 * Assumptions about sim/drive's sources (re-check them whenever sim/drive changes):
 *   1. map_data.h add_entity_to_grid: entity_pool[i].pool_idx == i, so a cached neighbour index is also the
 *      index into segment_pool and the side table. Checked when the side table is built (sim_fast_map_build): a map
 *      that breaks it gets no side table, so its observations are the reference's functions'.
 *   2. drive.h compute_observations, write_partner_obs, write_road_obs, write_road_obs_kind, write_road_obs_rows,
 *      lane_graph_distance_to_goal_m, write_lane_goal_distance_obs, clip, write_traffic_control_obs,
 *      subsample_road_observation_rows and drive/rng.h rng_below are what is transcribed below;
 *      subsample_road_observation_rows draws depend only on its two counts, and write_road_obs_kind's rows draw
 *      nothing.
 *   3. neighbor_cursor_next with pool_indices != NULL returns the candidates in list order without filtering.
 *   4. compute_observations changes no agent's partner-row fields and no traffic element (it changes the ego's
 *      partner_blindness_counter and the random state only).
 *
 * Tape sub-environments (sim/replay_tape.h, "The lean step"): when the thread's context has a tape frame, the other
 * agents of the partner scan are the frame's arrays in place of Agent structs (SimPartnerScan), and what the lists
 * above are filled with once per compute_observations call comes filled, because it stays the same for the scenario
 * (the traffic controls' midpoints) or for the worker (the rows' divisors, the reward coefficients' bounds).
 *
 * Not finite values: a NaN or infinite position keeps both versions equal except possibly for the sign bit of a
 * NaN in the result (the compiler may arrange a negation differently in the two copies of an expression); the
 * road scan cannot see one (see there), the partner selection hands lists with a NaN distance to the reference's
 * loop, and the rows are the reference's statements.
 *
 * The versions below run when the CPU has AVX-512 F, BW, DQ, VL and BMI1/2 (every machine of this project), the
 * calling SimVecEnv did not ask for the reference (sim_vec_env_use_reference_observations), sim.c set up the calling
 * thread's context for the sub-environment and its map has a side table (sim_fast_env_for); the road rows also need
 * neighbour lists: the reference's cache (use_neighbor_cache, the YAML default), or those a tape map gets on demand
 * (sim/fast_map.h SimNeighborCell). Otherwise the reference's functions run.
 */
/* SIM_AVX512, the CPU check, the switch to the reference, the side table and the context (sim_fast_env_for) come
 * from sim/fast_map.h, which sim.c includes first. */

_Static_assert(sizeof(SimSegmentMidpoint) == 8 && offsetof(SimSegmentMidpoint, x) == 0
                   && offsetof(SimSegmentMidpoint, y) == 4,
               "the road scan gathers a midpoint's x and y as one 64-bit element");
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
/* Sorts one 16-lane vector of keys and origin indices into ascending key order using a 10-stage symmetric bitonic
 * network; equal keys neither swap nor duplicate origins because _CMP_LT_OQ is false on both lanes of a tied pair. */
#define SIM_SORT16_STEP(k, o, perm, upper_mask)                                                                       \
    do {                                                                                                              \
        __m512 kp_ = _mm512_permutexvar_ps((perm), (k));                                                              \
        __m512i op_ = _mm512_permutexvar_epi32((perm), (o));                                                          \
        __mmask16 swap_ = _mm512_cmp_ps_mask(                                                                         \
            _mm512_mask_mov_ps(kp_, (upper_mask), (k)), _mm512_mask_mov_ps((k), (upper_mask), kp_), _CMP_LT_OQ);      \
        (k) = _mm512_mask_mov_ps((k), swap_, kp_);                                                                    \
        (o) = _mm512_mask_mov_epi32((o), swap_, op_);                                                                 \
    } while (0)

SIM_AVX512 static SIM_FORCE_INLINE void sim_sort16_keys_origins(__m512 *k_io, __m512i *o_io) {
    const __m512i p_s1 = _mm512_set_epi32(14, 15, 12, 13, 10, 11, 8, 9, 6, 7, 4, 5, 2, 3, 0, 1);
    const __m512i p_m2 = _mm512_set_epi32(12, 13, 14, 15, 8, 9, 10, 11, 4, 5, 6, 7, 0, 1, 2, 3);
    const __m512i p_m4 = _mm512_set_epi32(8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7);
    const __m512i p_s2 = _mm512_set_epi32(13, 12, 15, 14, 9, 8, 11, 10, 5, 4, 7, 6, 1, 0, 3, 2);
    const __m512i p_m8 = _mm512_set_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    const __m512i p_s4 = _mm512_set_epi32(11, 10, 9, 8, 15, 14, 13, 12, 3, 2, 1, 0, 7, 6, 5, 4);
    __m512 k = *k_io;
    __m512i o = *o_io;
    SIM_SORT16_STEP(k, o, p_s1, (__mmask16) 0xAAAA);
    SIM_SORT16_STEP(k, o, p_m2, (__mmask16) 0xCCCC);
    SIM_SORT16_STEP(k, o, p_s1, (__mmask16) 0xAAAA);
    SIM_SORT16_STEP(k, o, p_m4, (__mmask16) 0xF0F0);
    SIM_SORT16_STEP(k, o, p_s2, (__mmask16) 0xCCCC);
    SIM_SORT16_STEP(k, o, p_s1, (__mmask16) 0xAAAA);
    SIM_SORT16_STEP(k, o, p_m8, (__mmask16) 0xFF00);
    SIM_SORT16_STEP(k, o, p_s4, (__mmask16) 0xF0F0);
    SIM_SORT16_STEP(k, o, p_s2, (__mmask16) 0xCCCC);
    SIM_SORT16_STEP(k, o, p_s1, (__mmask16) 0xAAAA);
    *k_io = k;
    *o_io = o;
}

/* Bitonic merge of a 16-lane bitonic sequence into ascending order (the last 4 steps of sim_sort16_keys_origins). */
SIM_AVX512 static SIM_FORCE_INLINE void sim_bitonic_merge16_asc(__m512 *k_io, __m512i *o_io) {
    const __m512i p_s8 = _mm512_set_epi32(7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8);
    const __m512i p_s4 = _mm512_set_epi32(11, 10, 9, 8, 15, 14, 13, 12, 3, 2, 1, 0, 7, 6, 5, 4);
    const __m512i p_s2 = _mm512_set_epi32(13, 12, 15, 14, 9, 8, 11, 10, 5, 4, 7, 6, 1, 0, 3, 2);
    const __m512i p_s1 = _mm512_set_epi32(14, 15, 12, 13, 10, 11, 8, 9, 6, 7, 4, 5, 2, 3, 0, 1);
    __m512 k = *k_io;
    __m512i o = *o_io;
    SIM_SORT16_STEP(k, o, p_s8, (__mmask16) 0xFF00);
    SIM_SORT16_STEP(k, o, p_s4, (__mmask16) 0xF0F0);
    SIM_SORT16_STEP(k, o, p_s2, (__mmask16) 0xCCCC);
    SIM_SORT16_STEP(k, o, p_s1, (__mmask16) 0xAAAA);
    *k_io = k;
    *o_io = o;
}
#undef SIM_SORT16_STEP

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
    /* When to_write < 32, lane `to_write` holds the (to_write + 1)-th smallest distance seen so far: keeping
     * candidates strictly below it preserves all `to_write` smallest elements and also admits any second copy of a
     * boundary tie into lane `to_write`, so a single adjacent-equality check on sorted_keys[0 .. to_write] detects
     * both internal and boundary ties without rescanning dist_sq[0 .. count). */
    const int watch_lane = to_write < 32 ? to_write : 31;
    const __m512i watch_idx = _mm512_set1_epi32(watch_lane & 15);
    int start_base = 0;
    if (count >= 32) {
        keys_low = _mm512_loadu_ps(dist_sq);
        origin_low = _mm512_set_epi32(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);
        __m512 b_k = _mm512_loadu_ps(dist_sq + 16);
        __m512i b_o = _mm512_set_epi32(31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17, 16);
        sim_sort16_keys_origins(&keys_low, &origin_low);
        sim_sort16_keys_origins(&b_k, &b_o);
        const __m512i rev = _mm512_set_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
        __m512 b_rev_k = _mm512_permutexvar_ps(rev, b_k);
        __m512i b_rev_o = _mm512_permutexvar_epi32(rev, b_o);
        __mmask16 swap = _mm512_cmp_ps_mask(b_rev_k, keys_low, _CMP_LT_OQ);
        keys_high = _mm512_mask_mov_ps(b_rev_k, swap, keys_low);
        origin_high = _mm512_mask_mov_epi32(b_rev_o, swap, origin_low);
        keys_low = _mm512_mask_mov_ps(keys_low, swap, b_rev_k);
        origin_low = _mm512_mask_mov_epi32(origin_low, swap, b_rev_o);
        sim_bitonic_merge16_asc(&keys_low, &origin_low);
        sim_bitonic_merge16_asc(&keys_high, &origin_high);
        start_base = 32;
    } else if (count >= 16) {
        keys_low = _mm512_loadu_ps(dist_sq);
        origin_low = _mm512_set_epi32(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);
        sim_sort16_keys_origins(&keys_low, &origin_low);
        start_base = 16;
    }
    float threshold = start_base > 0
                          ? _mm512_cvtss_f32(_mm512_permutexvar_ps(watch_idx, watch_lane < 16 ? keys_low : keys_high))
                          : INFINITY;
    for (int base = start_base; base < count; base += 16) {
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
            const float d = dist_sq[position];
            if (!(d < threshold)) {
                continue;
            }
            const __m512 key = _mm512_set1_ps(d);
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
            threshold = _mm512_cvtss_f32(
                _mm512_permutexvar_ps(watch_idx, watch_lane < 16 ? keys_low : keys_high));
        }
    }
    float sorted_keys[32];
    int sorted_origin[32];
    _mm512_storeu_ps(sorted_keys, keys_low);
    _mm512_storeu_ps(sorted_keys + 16, keys_high);
    /* Equal distances among the kept ones, or a candidate outside them that equals the last kept one: the order
     * then depends on the reference's swaps. An infinite last key is a lane no candidate reached (candidates
     * must be below the threshold, which starts at infinity): infinite distances also go the other way. */
    if (!(sorted_keys[to_write - 1] < INFINITY)) {
        return 0;
    }
    const int tie_limit = to_write < 32 ? to_write + 1 : to_write;
    for (int k = 1; k < tie_limit; k++) {
        if (sorted_keys[k] == sorted_keys[k - 1]) {
            return 0;
        }
    }
    if (to_write == 32) {
        const __m512 last_kept = _mm512_set1_ps(sorted_keys[31]);
        int at_most_last = 0;
        for (int base = 0; base < count; base += 16) {
            int remaining = count - base;
            __mmask16 in_list = remaining >= 16 ? (__mmask16) 0xFFFF : (__mmask16) ((1u << remaining) - 1u);
            at_most_last += __builtin_popcount(
                in_list & _mm512_cmp_ps_mask(_mm512_loadu_ps(dist_sq + base), last_kept, _CMP_LE_OQ));
        }
        if (at_most_last != 32) {
            return 0;
        }
    }
    _mm512_storeu_si512(sorted_origin, origin_low);
    _mm512_storeu_si512(sorted_origin + 16, origin_high);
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

/* ---- Rows whose divisions run 16 values at a time ---------------------------------------------------------------
 *
 * The reference divides nearly every value of a partner row by a normalisation constant, one scalar division per
 * value: 150 of an agent's 260 scalar divisions per step (perf, 2026-11-24). write_partner_obs_avx512 writes a
 * row's dividends first (the reference's operations in the reference's order, without the last division) and divides
 * the whole block of rows afterwards, 16 values per instruction. A division gives the same bits alone or in a vector.
 * Worth 0.8 % of a loaded simulator. (The same for the four traffic-control rows was slower: their 28 values are
 * loaded as vectors right behind the scalar stores that wrote them, and such a load waits for the stores to leave
 * the store buffer.)
 *
 * sim_fill_row_divisors: divisors[v] = feature_divisor[v % feature_count] for the value_capacity (a multiple of 16)
 * values of a block of rows. A feature the reference stores as it is has the divisor 1.0f: x / 1.0f is x for every x
 * that an arithmetic result or an int converted to float can be.
 * sim_divide_rows: rows[v] /= divisors[v] for v < value_count; where bit v % 16 of capped[v / 16] is set (capped may
 * be NULL) the quotient q then becomes fminf(1.0f, q). Values behind value_count are not written. */
static void sim_fill_row_divisors(
    const float *feature_divisor,
    int feature_count,
    float *divisors,
    int value_capacity) {
    for (int v = 0; v < value_capacity; v++) {
        divisors[v] = feature_divisor[v % feature_count];
    }
}

SIM_AVX512 static inline void sim_divide_rows(
    float *rows,
    const float *divisors,
    const uint16_t *capped,
    int value_count) {
    const __m512 one = _mm512_set1_ps(1.0f);
    for (int first = 0; first < value_count; first += 16) {
        int remaining = value_count - first;
        __mmask16 in_rows = remaining >= 16 ? (__mmask16) 0xFFFF : (__mmask16) ((1u << remaining) - 1u);
        __m512 quotient
            = _mm512_div_ps(_mm512_maskz_loadu_ps(in_rows, rows + first), _mm512_loadu_ps(divisors + first));
        if (capped != NULL) {
            /* fminf(1.0f, q) is q where q < 1, else 1, and 1 for a NaN (sim/inline_math.h): min_ps(q, 1) */
            quotient = _mm512_mask_min_ps(quotient, capped[first / 16], quotient, one);
        }
        _mm512_mask_storeu_ps(rows + first, in_rows, quotient);
    }
}

/* The divisors of a block of partner rows (drive.h write_partner_obs), and which of its values go through
 * fminf(1.0f, .): capped has one entry per 16 values. */
static void sim_partner_row_divisors(const Drive *env, float *divisors, uint16_t *capped, int value_capacity) {
    _Static_assert(PARTNER_ROW_FEATURES == 11, "the eleven features of drive.h write_partner_obs, in its order");
    enum { SECONDS_STOPPED_FEATURE = 8 };
    const float feature_divisor[PARTNER_ROW_FEATURES] = {
        env->obs_norm_xy_offset_m, env->obs_norm_xy_offset_m, env->obs_norm_z_m, env->obs_norm_veh_length_m,
        env->obs_norm_veh_width_m, 1.0f,                      1.0f,              env->obs_norm_speed_mps,
        MAX_STOPPED_SECONDS,       env->obs_norm_speed_mps,   env->obs_norm_speed_mps};
    sim_fill_row_divisors(feature_divisor, PARTNER_ROW_FEATURES, divisors, value_capacity);
    for (int v = 0; v < value_capacity; v += 16) {
        capped[v / 16] = 0;
    }
    for (int v = SECONDS_STOPPED_FEATURE; v < value_capacity; v += PARTNER_ROW_FEATURES) {
        capped[v / 16] |= (uint16_t) (1u << (v % 16));
    }
}

/* The other agents of write_partner_obs_avx512's scan.
 * From Agent structs: x/y/z/index are position and agent index of every agent of the sub-environment in the
 * reference's scan order (compute_observations: active agents, then static ones), rows their row fields in the same
 * order; the scan skips the ego's own entry.
 * From a tape frame (sim/tape_frame.h): x/y/z are the frame's arrays, so the entries are the replayed agents alone,
 * in the reference's order without the sub-environment's one policy agent, which is the ego the scan would skip;
 * index and rows are NULL, and the entries that get a row take their fields from the frame.
 * x, y and z are readable up to the next multiple of 16 entries. */
typedef struct SimPartnerScan {
    int count;
    const float *x;
    const float *y;
    const float *z;
    const int *index;
    const SimPartnerRow *rows;
    const SimTapeFrame *tape;
} SimPartnerScan;

/* Replayed agent j of a tape frame as a partner row reads it: the fields sim_tape_frame_agent gives its Agent. */
static inline SimPartnerRow sim_tape_frame_partner_row(const SimTapeFrame *frame, uint32_t j) {
    return (SimPartnerRow) {frame->x[j], frame->y[j], frame->vx[j], frame->vy[j], frame->cos_heading[j],
                            frame->sin_heading[j], frame->length[j], frame->width[j], frame->speed_signed[j],
                            sim_tape_frame_seconds_stopped(frame, j)};
}

SIM_AVX512 static int write_partner_obs_avx512(
    Drive *env,
    Agent *ego,
    int ego_agent_idx,
    const SimPartnerScan *scan,
    const float *row_divisors,
    const uint16_t *row_capped,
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
    int nearby_capacity = scan->count + 16;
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
    for (int j = 0; j < scan->count; j += 16) {
        int remaining = scan->count - j;
        __mmask16 in_list = remaining >= 16 ? (__mmask16) 0xFFFF : (__mmask16) ((1u << remaining) - 1u);
        __m512 dx = _mm512_sub_ps(_mm512_loadu_ps(scan->x + j), ego_x);
        __m512 dy = _mm512_sub_ps(_mm512_loadu_ps(scan->y + j), ego_y);
        __m512 dz = _mm512_sub_ps(_mm512_loadu_ps(scan->z + j), ego_z);
        __m512 dist_sq
            = _mm512_add_ps(_mm512_add_ps(_mm512_mul_ps(dx, dx), _mm512_mul_ps(dy, dy)), _mm512_mul_ps(dz, dz));
        __mmask16 keep = in_list & _mm512_cmp_ps_mask(dist_sq, range_sq_v, _CMP_NGT_UQ);
        if (scan->index != NULL) {
            keep &= _mm512_cmpneq_epi32_mask(_mm512_loadu_si512(scan->index + j), ego_index_v);
        }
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

    /* the row fields of the partners that get a row: from the scan's own rows, or from the tape's frame */
    const SimPartnerRow *partner_rows = scan->rows;
    SimPartnerRow frame_rows[partner_rows == NULL && partners_to_write > 0 ? partners_to_write : 1];
    if (partner_rows == NULL) {
        for (int j = 0; j < partners_to_write; j++) {
            frame_rows[j] = sim_tape_frame_partner_row(scan->tape, (uint32_t) nearby_position[j]);
            nearby_position[j] = j;
        }
        partner_rows = frame_rows;
    }

    if (!(env->obs_partner_split_length_m > 0.0f)) {
        /* No partner is split into pieces (the reference's piece_count is 1.0f for every one), so partner j has
         * exactly row j. The reference's row statements with their nine divisions and the fminf left out: each row
         * gets its dividends, and sim_divide_rows finishes all rows ("Rows whose divisions run 16 values at a
         * time" above). */
        float *rows = &obs[obs_idx];
        for (int j = 0; j < partners_to_write; j++) {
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
            float piece_count = 1.0f;
            float piece_length_m = other->sim_length / piece_count;
            float rear_piece_offset_m = 0.5f * (piece_length_m - other->sim_length);
            float *row = rows + j * PARTNER_ROW_FEATURES;
            row[0] = rel_x + rear_piece_offset_m * rel_heading_x; /* / obs_norm_xy_offset_m */
            row[1] = rel_y + rear_piece_offset_m * rel_heading_y; /* / obs_norm_xy_offset_m */
            row[2] = nearby_dz[j];                                /* / obs_norm_z_m */
            row[3] = piece_length_m;                              /* / obs_norm_veh_length_m */
            row[4] = other->sim_width;                            /* / obs_norm_veh_width_m */
            row[5] = rel_heading_x;
            row[6] = rel_heading_y;
            row[7] = other->sim_speed_signed;                     /* / obs_norm_speed_mps */
            row[8] = other->seconds_stopped;                      /* fminf(1.0f, . / MAX_STOPPED_SECONDS) */
            row[9] = rel_vx;                                      /* / obs_norm_speed_mps */
            row[10] = rel_vy;                                     /* / obs_norm_speed_mps */
        }
        sim_divide_rows(rows, row_divisors, row_capped, partners_to_write * PARTNER_ROW_FEATURES);
        *partner_count = partners_to_write;
        return obs_idx + env->obs_slots_partners_n * PARTNER_ROW_FEATURES;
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

/* The traffic elements' stop-line midpoints as write_traffic_control_obs computes them, and whether it considers
 * their type at all: `capacity` entries each, at least env->num_traffic_elements rounded up to whole vectors, the
 * entries behind the elements zero. */
static void sim_traffic_control_scan_arrays(const Drive *env, float *mid_x, float *mid_y, float *mid_z,
                                            int *considered, int capacity) {
    for (int j = 0; j < capacity; j++) {
        mid_x[j] = 0.0f;
        mid_y[j] = 0.0f;
        mid_z[j] = 0.0f;
        considered[j] = 0;
    }
    for (int j = 0; j < env->num_traffic_elements; j++) {
        const TrafficControlElement *tc = &env->traffic_elements[j];
        considered[j] = !(tc->type == TRAFFIC_CONTROL_TYPE_NONE
                          || (tc->type == TRAFFIC_CONTROL_TYPE_TRAFFIC_LIGHT && !env->traffic_lights_enabled)
                          || (tc->type == TRAFFIC_CONTROL_TYPE_STOP_SIGN && !env->stop_signs_enabled)
                          || tc->type == TRAFFIC_CONTROL_TYPE_YIELD_SIGN);
        mid_x[j] = (tc->stop_line[0] + tc->stop_line[3]) * 0.5f;
        mid_y[j] = (tc->stop_line[1] + tc->stop_line[4]) * 0.5f;
        mid_z[j] = (tc->stop_line[2] + tc->stop_line[5]) * 0.5f;
    }
}

/* mid_x/y/z: the stop line's midpoint of every traffic element, computed as the reference computes it;
 * considered: 1 for the types the reference does not skip. Both readable up to the next multiple of 16 entries
 * (sim_traffic_control_scan_arrays). Built from env->traffic_elements at the start of each compute_observations
 * call, because co-simulation changes the traffic elements of a running sub-environment; a tape sub-environment's
 * are built once per scenario (sim/replay_tape.h). */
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

/* Float16 transport (SimFastEnv.observations_float16): one agent's observation row is built here, in the core's
 * first-level cache, and converted from here. Rows longer than this take the float32 path. Whole vectors of 16 are
 * read, so the buffer has one vector of padding. */
enum { SIM_ROW_BUFFER_FLOATS = 2048 };
static _Thread_local float t_sim_row_buffer[SIM_ROW_BUFFER_FLOATS + 16] __attribute__((aligned(64)));

/* count float32 values as IEEE half to destination (VCVTPS2PH, round to nearest even: what
 * spc::convert_float32_to_float16_streaming stores for the same values). Non-temporal stores of 16 bytes, so a row of
 * a multiple of 8 values at a 16-byte aligned address is written without reading its cache lines; the values in front
 * of the first 16-byte boundary and behind the last one go by ordinary stores. source must be readable up to the next
 * multiple of 16 values. The caller issues the sfence. */
SIM_AVX512 static inline void sim_stream_row_float16(const float *source, uint16_t *destination, int count) {
    enum { ROUNDING = _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC };
    int index = 0;
    int misaligned_bytes = (int) ((uintptr_t) destination & 15u);
    if (misaligned_bytes != 0) {
        int head = (16 - misaligned_bytes) / (int) sizeof(uint16_t);
        if (head > count) {
            head = count;
        }
        __mmask16 mask = (__mmask16) ((1u << head) - 1u);
        _mm256_mask_storeu_epi16(destination, mask, _mm512_cvtps_ph(_mm512_maskz_loadu_ps(mask, source), ROUNDING));
        index = head;
    }
    for (; index + 16 <= count; index += 16) {
        __m256i halves = _mm512_cvtps_ph(_mm512_loadu_ps(source + index), ROUNDING);
        _mm_stream_si128((__m128i *) (destination + index), _mm256_castsi256_si128(halves));
        _mm_stream_si128((__m128i *) (destination + index + 8), _mm256_extracti128_si256(halves, 1));
    }
    if (index + 8 <= count) {
        _mm_stream_si128((__m128i *) (destination + index), _mm256_cvtps_ph(_mm256_loadu_ps(source + index), ROUNDING));
        index += 8;
    }
    if (index < count) {
        __mmask16 mask = (__mmask16) ((1u << (count - index)) - 1u);
        _mm256_mask_storeu_epi16(
            destination + index, mask, _mm512_cvtps_ph(_mm512_maskz_loadu_ps(mask, source + index), ROUNDING));
    }
}

/* The chosen road candidates of one ego between their selection and their rows (select_road_obs_avx512 and
 * write_selected_road_obs_avx512 below): segment_pool index and midpoint in the ego frame, in row order. The caller
 * owns the arrays: obs_slots_lane_n + 16 and obs_slots_boundary_n + 16 entries. */
typedef struct SimRoadSelection {
    int *lane_pool_index;
    float *lane_rel_x;
    float *lane_rel_y;
    int *edge_pool_index;
    float *edge_rel_x;
    float *edge_rel_y;
    int lanes; /* rows written or to write: the observation's valid counts */
    int edges;
    int written_by_reference; /* the ego has no cached neighbour list: write_road_obs wrote its rows already */
} SimRoadSelection;

SIM_AVX512 static void select_road_obs_avx512(
    const SimFastMap *map,
    SimNeighborCell *neighbor_cells,
    Drive *env,
    Agent *ego,
    float *obs,
    int obs_idx,
    SimRoadSelection *selection);
SIM_AVX512 static void write_selected_road_obs_avx512(
    const SimFastMap *map,
    Drive *env,
    Agent *ego,
    float *obs,
    int obs_idx,
    const SimRoadSelection *selection);

/* Prefetches for the road observation of an agent that comes two (stage 0) and one (stage 1) agents later: the cell's
 * entries in the neighbour cache's three per-cell arrays, then, once those have arrived, the head of its two lists
 * (the scan reads about 140 lane and 60 boundary entries from their starts). The lists are 35 MB per map and the
 * agents' cells are spread over it, so an agent's lists come from the third-level cache or from memory, and the scan
 * stood still for them. A prefetch changes no value. cells: the lists on demand of a tape map (SimFastEnv), or NULL;
 * a list that is not built yet gets no prefetch. */
static inline void sim_prefetch_road_lists(const Drive *env, const SimNeighborCell *cells, const Agent *agent,
                                           int stage) {
    if (cells == NULL && !env->use_neighbor_cache) {
        return;
    }
    int grid_idx = get_grid_index((Drive *) env, agent->sim_x, agent->sim_y);
    if (grid_idx < 0) {
        return;
    }
    const uint16_t *list;
    int lane_count;
    if (cells != NULL) {
        if (stage == 0) {
            __builtin_prefetch(&cells[grid_idx]);
            return;
        }
        list = __atomic_load_n(&cells[grid_idx].pool_indices, __ATOMIC_ACQUIRE);
        lane_count = __atomic_load_n(&cells[grid_idx].lane_count, __ATOMIC_RELAXED);
    } else {
        const GridMap *grid = env->grid_map;
        if (grid->neighbor_cache_pool_idx == NULL || grid->neighbor_cache_lane_count == NULL) {
            return;
        }
        if (stage == 0) {
            __builtin_prefetch(&grid->neighbor_cache_pool_idx[grid_idx]);
            __builtin_prefetch(&grid->neighbor_cache_lane_count[grid_idx]);
            return;
        }
        list = grid->neighbor_cache_pool_idx[grid_idx];
        lane_count = grid->neighbor_cache_lane_count[grid_idx];
    }
    if (list == NULL) {
        return;
    }
    const uint16_t *boundaries = list + lane_count;
    for (int line = 0; line < 5; line++) {
        __builtin_prefetch((const char *) list + 64 * line);
    }
    for (int line = 0; line < 3; line++) {
        __builtin_prefetch((const char *) boundaries + 64 * line);
    }
}

/* drive.h write_reward_target_obs with the reward-coefficient bounds precomputed once per compute_observations call and
 * normalised 16 lanes at a time. Notice _mm512_max_ps(_mm512_min_ps(norm, 1.0f), 0.0f) matches
 * fmaxf(0.0f, fminf(1.0f, norm)) bit-for-bit across all IEEE-754 floats, including -0.0f (-> +0.0f) and NaN (-> 1.0f). */
static void sim_reward_coef_bounds_arrays(const Drive *env, float *coef_lo, float *coef_denom, int capacity) {
    for (int c = 0; c < capacity; c++) {
        coef_lo[c] = 0.0f;
        coef_denom[c] = 1.0f;
    }
    if (!env->reward_conditioning) {
        return;
    }
    for (int coef_idx = 0; coef_idx < NUM_REWARD_COEFS; coef_idx++) {
        float lo, hi;
        reward_coef_bounds(env, coef_idx, &lo, &hi);
        if (coef_idx == REWARD_COEF_SPEED) {
            lo = 1.0f / env->conditioning_speed_scale;
            hi = env->conditioning_speed_scale;
        }
        coef_lo[coef_idx] = lo;
        coef_denom[coef_idx] = (hi - lo) + 1e-8f;
    }
}

SIM_AVX512 static SIM_FORCE_INLINE int write_reward_target_obs_avx512(
    Drive *env,
    Agent *ego,
    const float *coef_lo,
    const float *coef_denom,
    float *obs,
    int obs_idx) {
    if (env->reward_conditioning) {
        const __m512 zero = _mm512_setzero_ps();
        const __m512 one = _mm512_set1_ps(1.0f);
        const __m512 two = _mm512_set1_ps(2.0f);
        for (int c = 0; c < NUM_REWARD_COEFS; c += 16) {
            int remaining = NUM_REWARD_COEFS - c;
            __mmask16 mask = remaining >= 16 ? (__mmask16) 0xFFFF : (__mmask16) ((1u << remaining) - 1u);
            __m512 coef = _mm512_maskz_loadu_ps(mask, ego->reward_coefs + c);
            __m512 lo = _mm512_loadu_ps(coef_lo + c);
            __m512 denom = _mm512_loadu_ps(coef_denom + c);
            __m512 norm = _mm512_div_ps(_mm512_sub_ps(coef, lo), denom);
            __m512 clamped = _mm512_max_ps(_mm512_min_ps(norm, one), zero);
            __m512 out = _mm512_sub_ps(_mm512_mul_ps(two, clamped), one);
            _mm512_mask_storeu_ps(obs + obs_idx + c, mask, out);
        }
        obs_idx += NUM_REWARD_COEFS;
        if (env->brake_limit_random_max_mps2 > 0.0f) {
            obs[obs_idx++] = brake_limit_obs(env, ego); /* drive.h write_reward_target_obs's column, the same call */
        }
    }
    for (int goal_idx = 0; goal_idx < env->num_goals; goal_idx++) {
        if (goal_idx < ego->current_goal_idx || goal_idx >= ego->goal_count) {
            obs_idx += GOAL_FEATURES;
            continue;
        }
        float rel_goal_x, rel_goal_y;
        project_point_to_ego_frame(ego, ego->list_goal_x[goal_idx], ego->list_goal_y[goal_idx], &rel_goal_x, &rel_goal_y);
        float goal_distance_m = sqrtf(rel_goal_x * rel_goal_x + rel_goal_y * rel_goal_y);
        float goal_normalization_m = fmaxf(env->obs_norm_goal_offset_m, goal_distance_m);
        obs[obs_idx++] = rel_goal_x / goal_normalization_m;
        obs[obs_idx++] = rel_goal_y / goal_normalization_m;
        obs[obs_idx++] = (ego->list_goal_z[goal_idx] - ego->sim_z) / env->obs_norm_z_m;
    }
    return obs_idx;
}

/* The entries of the partner rows' divisors (sim_partner_row_divisors) and of the reward coefficients' bounds
 * (sim_reward_coef_bounds_arrays) that compute_observations_avx512 reads. */
enum { SIM_COEF_CAPACITY = (NUM_REWARD_COEFS + 15) / 16 * 16 };
static inline int sim_partner_value_capacity(const Drive *env) {
    return ((env->obs_slots_partners_n > 0 ? env->obs_slots_partners_n : 0) * PARTNER_ROW_FEATURES + 15) / 16 * 16 + 16;
}

/* half_rows: NULL (the rows go to env->observations as float32, as in the reference), or where they go as IEEE half:
 * each agent's row is then built in t_sim_row_buffer and converted from there, and env->observations is not written.
 * The values are the same: the half rows are the conversion of the float32 rows the other mode writes.
 * tape: NULL, or the frame of a tape sub-environment whose replayed agents are no Agent structs (sim/tape_frame.h):
 * the partner scan then reads the frame, and the arrays this function otherwise fills from the Drive at every call
 * come with it, filled by the same functions (sim/replay_tape.h says when).
 * neighbor_cells: SimFastEnv.neighbor_cells. */
SIM_AVX512 static void compute_observations_avx512(Drive *env, const SimFastMap *map, SimNeighborCell *neighbor_cells,
                                                   uint16_t *half_rows, const SimTapeFrame *tape) {
    int obs_per_agent = compute_observation_size(env);
    if (half_rows == NULL) {
        memset(env->observations, 0, obs_per_agent * env->active_agent_count * sizeof(float));
    }
    /* The reference's partner_scan (x, y, z, agent index per agent) as four arrays, padded to whole vectors; the
     * scan masks the padding by position, its values only have to be readable. */
    int scan_capacity = tape != NULL ? 1 : (env->num_agents + 15) / 16 * 16 + 16;
    float scan_x[scan_capacity];
    float scan_y[scan_capacity];
    float scan_z[scan_capacity];
    int scan_index[scan_capacity];
    SimPartnerRow partner_rows[scan_capacity];
    SimPartnerScan partner_scan;
    if (tape != NULL) {
        partner_scan = (SimPartnerScan) {(int) tape->count, tape->x, tape->y, tape->z, NULL, NULL, tape};
    } else {
        for (int j = 0; j < env->num_agents; j++) {
            int index = (j < env->active_agent_count) ? env->active_agent_indices[j]
                                                      : env->static_agent_indices[j - env->active_agent_count];
            Agent *agent = &env->agents[index];
            scan_x[j] = agent->sim_x;
            scan_y[j] = agent->sim_y;
            scan_z[j] = agent->sim_z;
            scan_index[j] = index;
            partner_rows[j] = (SimPartnerRow) {agent->sim_x, agent->sim_y, agent->sim_vx, agent->sim_vy,
                                               agent->cos_heading, agent->sin_heading, agent->sim_length,
                                               agent->sim_width, agent->sim_speed_signed, agent->seconds_stopped};
        }
        for (int j = env->num_agents; j < scan_capacity; j++) {
            scan_x[j] = 0.0f;
            scan_y[j] = 0.0f;
            scan_z[j] = 0.0f;
            scan_index[j] = -1;
        }
        partner_scan = (SimPartnerScan) {env->num_agents, scan_x, scan_y, scan_z, scan_index, partner_rows, NULL};
    }
    /* the divisors of the partner rows' values (write_partner_obs_avx512) and the reward coefficients' bounds */
    int partner_value_capacity = tape != NULL ? 16 : sim_partner_value_capacity(env);
    float own_row_divisors[partner_value_capacity];
    uint16_t own_row_capped[partner_value_capacity / 16];
    float own_coef_lo[SIM_COEF_CAPACITY];
    float own_coef_denom[SIM_COEF_CAPACITY];
    /* The traffic elements' stop-line midpoints as write_traffic_control_obs computes them, and whether it considers
     * their type at all, padded to whole vectors. */
    int tc_capacity = tape != NULL ? 1 : (env->num_traffic_elements + 15) / 16 * 16 + 16;
    float own_tc_mid_x[tc_capacity];
    float own_tc_mid_y[tc_capacity];
    float own_tc_mid_z[tc_capacity];
    int own_tc_considered[tc_capacity];
    if (tape == NULL) {
        sim_partner_row_divisors(env, own_row_divisors, own_row_capped, partner_value_capacity);
        sim_reward_coef_bounds_arrays(env, own_coef_lo, own_coef_denom, SIM_COEF_CAPACITY);
        sim_traffic_control_scan_arrays(env, own_tc_mid_x, own_tc_mid_y, own_tc_mid_z, own_tc_considered, tc_capacity);
    }
    const float *partner_row_divisors = tape != NULL ? tape->partner_row_divisors : own_row_divisors;
    const uint16_t *partner_row_capped = tape != NULL ? tape->partner_row_capped : own_row_capped;
    const float *coef_lo = tape != NULL ? tape->coef_lo : own_coef_lo;
    const float *coef_denom = tape != NULL ? tape->coef_denom : own_coef_denom;
    const float *tc_mid_x = tape != NULL ? tape->tc_mid_x : own_tc_mid_x;
    const float *tc_mid_y = tape != NULL ? tape->tc_mid_y : own_tc_mid_y;
    const float *tc_mid_z = tape != NULL ? tape->tc_mid_z : own_tc_mid_z;
    const int *tc_considered = tape != NULL ? tape->tc_considered : own_tc_considered;
    /* where an ego's chosen road candidates wait between their selection and their rows */
    int lane_selection_capacity = (env->obs_slots_lane_n > 0 ? env->obs_slots_lane_n : 0) + 16;
    int edge_selection_capacity = (env->obs_slots_boundary_n > 0 ? env->obs_slots_boundary_n : 0) + 16;
    int lane_pool_index[lane_selection_capacity];
    float lane_rel_x[lane_selection_capacity];
    float lane_rel_y[lane_selection_capacity];
    int edge_pool_index[edge_selection_capacity];
    float edge_rel_x[edge_selection_capacity];
    float edge_rel_y[edge_selection_capacity];
    SimRoadSelection road_selection
        = {lane_pool_index, lane_rel_x, lane_rel_y, edge_pool_index, edge_rel_x, edge_rel_y, 0, 0, 0};
    const int tc_features = traffic_control_feature_count(env);
    const int goal_floats = env->num_goals > 0 ? env->num_goals * GOAL_FEATURES : 0;
    /* reference, unchanged except for the partner, road and traffic-control calls; with half_rows only the unfilled
     * padding tails of each block are zeroed instead of clearing the whole 3.3 KB row upfront */
    for (int i = 0; i < env->active_agent_count; i++) {
        float *obs = half_rows == NULL ? &env->observations[i * obs_per_agent] : t_sim_row_buffer;
        int agent_idx = env->active_agent_indices[i];
        Agent *ego = &env->agents[agent_idx];
        /* (a tape sub-environment has one agent: sim_tape_prefetch_ahead does this between sub-environments) */
        if (i + 2 < env->active_agent_count) {
            sim_prefetch_road_lists(env, NULL, &env->agents[env->active_agent_indices[i + 2]], 0);
        }
        if (i + 1 < env->active_agent_count) {
            sim_prefetch_road_lists(env, NULL, &env->agents[env->active_agent_indices[i + 1]], 1);
        }
        int partner_count = 0;
        int lane_count = 0;
        int boundary_count = 0;
        int traffic_control_count = 0;
        int obs_idx = write_ego_obs(env, ego, obs, 0);
        if (half_rows != NULL && goal_floats > 0) {
            int goal_start = obs_idx + coefficient_obs_count(env);
            memset(obs + goal_start, 0, (size_t) goal_floats * sizeof(float));
        }
        obs_idx = write_reward_target_obs_avx512(env, ego, coef_lo, coef_denom, obs, obs_idx);
        int partner_obs_idx = obs_idx;
        obs_idx = write_partner_obs_avx512(
            env, ego, agent_idx, &partner_scan, partner_row_divisors, partner_row_capped, obs, obs_idx,
            &partner_count);
        if (half_rows != NULL && partner_count < env->obs_slots_partners_n) {
            int written_end = partner_obs_idx + partner_count * PARTNER_ROW_FEATURES;
            memset(obs + written_end, 0, (size_t) (obs_idx - written_end) * sizeof(float));
        }
        /* the road rows in two steps around the traffic-control rows (select_road_obs_avx512) */
        int road_obs_idx = obs_idx;
        select_road_obs_avx512(map, neighbor_cells, env, ego, obs, road_obs_idx, &road_selection);
        obs_idx = road_obs_idx + env->obs_slots_lane_kept * LANE_ROW_FEATURES
                  + env->obs_slots_boundary_kept * BOUNDARY_FEATURES;
        int tc_obs_idx = obs_idx;
        obs_idx = write_traffic_control_obs_avx512(
            env, ego, obs, obs_idx, &traffic_control_count, tc_mid_x, tc_mid_y, tc_mid_z, tc_considered);
        if (half_rows != NULL && traffic_control_count < env->obs_slots_traffic_controls_n) {
            int written_end = tc_obs_idx + traffic_control_count * tc_features;
            memset(obs + written_end, 0, (size_t) (obs_idx - written_end) * sizeof(float));
        }
        write_selected_road_obs_avx512(map, env, ego, obs, road_obs_idx, &road_selection);
        if (half_rows != NULL && !road_selection.written_by_reference) {
            if (road_selection.lanes < env->obs_slots_lane_kept) {
                memset(obs + road_obs_idx + road_selection.lanes * LANE_ROW_FEATURES, 0,
                       (size_t) ((env->obs_slots_lane_kept - road_selection.lanes) * LANE_ROW_FEATURES) * sizeof(float));
            }
            if (road_selection.edges < env->obs_slots_boundary_kept) {
                int boundary_obs_idx = road_obs_idx + env->obs_slots_lane_kept * LANE_ROW_FEATURES;
                memset(obs + boundary_obs_idx + road_selection.edges * BOUNDARY_FEATURES, 0,
                       (size_t) ((env->obs_slots_boundary_kept - road_selection.edges) * BOUNDARY_FEATURES)
                           * sizeof(float));
            }
        }
        lane_count = road_selection.lanes;
        boundary_count = road_selection.edges;
        obs[obs_idx++] = (float) lane_count;
        obs[obs_idx++] = (float) boundary_count;
        obs[obs_idx++] = (float) partner_count;
        obs[obs_idx++] = (float) traffic_control_count;
        obs_idx = write_carl_critic_obs(env, ego, obs, obs_idx);
        obs_idx = write_human_pose_critic_obs(env, ego, obs, obs_idx);
        assert(obs_idx == obs_per_agent);
        if (half_rows != NULL) {
            sim_stream_row_float16(obs, half_rows + (size_t) i * (size_t) obs_per_agent, obs_per_agent);
        }
    }
    if (half_rows != NULL) {
        _mm_sfence();
    }
}

static void compute_observations(Drive *env) {
    SimFastEnv *fast = sim_fast_env_for(env);
    /* sim.c's context of this sub-environment, also when the fast paths are off for it: it records what was written */
    SimFastEnv *context = (t_sim_fast_env != NULL && t_sim_fast_env->env == env) ? t_sim_fast_env : NULL;
    if (fast != NULL && fast->map != NULL) {
        uint16_t *half_rows
            = compute_observation_size(env) <= SIM_ROW_BUFFER_FLOATS ? fast->observations_float16 : NULL;
        compute_observations_avx512(env, fast->map, fast->neighbor_cells, half_rows, fast->tape_frame);
        fast->observations_written = half_rows != NULL ? SIM_OBSERVATIONS_FLOAT16 : SIM_OBSERVATIONS_FLOAT32;
    } else {
        compute_observations_reference(env);
        if (context != NULL) {
            context->observations_written = SIM_OBSERVATIONS_FLOAT32;
        }
    }
}

/* ---- Road rows: drive.h write_road_obs_kind and write_road_obs_rows -------------------------------------------- */

/* The scan of write_road_obs_rows without the row writes, for a cursor over cached neighbour indices
 * (pool_indices != NULL): the first slot_cap candidates of the list, in list order, that pass the reference's
 * range tests. Returns their number and leaves the cursor where the reference leaves it.
 * Candidate c of the list is segment segment_pool[pool_indices[c]] (assumption 1 in the file comment). The
 * midpoint's projection and the three tests are the reference's operations in vector form (see the file comment),
 * and the projected midpoints that the rows need are taken from the same vectors. */
SIM_AVX512 static SIM_FORCE_INLINE int collect_road_candidates_avx512(
    const SimFastMap *map,
    Drive *env,
    const Agent *ego,
    NeighborCursor *neighbor_cursor,
    int slot_cap,
    int *kept_pool_index,
    float *kept_rel_x,
    float *kept_rel_y) {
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
        /* A midpoint is 8 bytes (x, y), so one 64-bit gather element fetches both: two gathers of 8 elements for the
         * 16 candidates instead of two of 16 (which take twice as long on Zen 5), then x and y are separated again.
         * They come from the side table's midpoint array (sim/fast_map.h SimSegmentMidpoint: the values of
         * segment_pool's records, 8 bytes each instead of 32, so that a map's midpoints stay in the cache). */
        __m512i pool_index = _mm512_cvtepu16_epi32(_mm256_maskz_loadu_epi16(in_list, pool_indices + chunk_start));
        __m512 xy_low = _mm512_castsi512_ps(_mm512_mask_i32gather_epi64(
            _mm512_setzero_si512(), (__mmask8) in_list, _mm512_castsi512_si256(pool_index), map->midpoints, 8));
        __m512 xy_high = _mm512_castsi512_ps(_mm512_mask_i32gather_epi64(
            _mm512_setzero_si512(), (__mmask8) (in_list >> 8), _mm512_extracti64x4_epi64(pool_index, 1),
            map->midpoints, 8));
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
        _mm512_storeu_si512(kept_pool_index + rows_found, _mm512_maskz_compress_epi32((__mmask16) passing, pool_index));
        _mm512_storeu_ps(kept_rel_x + rows_found, _mm512_maskz_compress_ps((__mmask16) passing, local_x));
        _mm512_storeu_ps(kept_rel_y + rows_found, _mm512_maskz_compress_ps((__mmask16) passing, local_y));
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

/* ---- Road rows, 16 at a time ----------------------------------------------------------------------------------
 *
 * The reference writes one row per kept candidate with scalar code: four to eight divisions by the observation norms,
 * a projection, and for a lane two lookups (its distance to the goal in the lane graph, its speed limit). With 65 rows
 * per agent that was a third of the road observation's time. Below the same statements run for 16 rows at a time: a
 * vector lane computes what the scalar statement computes (IEEE operations in the reference's order, no FMA in this
 * unit; vdivps is the correctly rounded division that divss is), every `if` and `?:` of the reference becomes a mask
 * from an ordered comparison (false for a NaN, as in C) that selects between the same values, and a value the
 * reference would not compute for a row (the distance of a lane without a graph entry, a quotient of an unreachable
 * lane) is computed and then not selected. The rows' records are fetched by gathers, 16 loads in flight at a time
 * instead of one row waiting for its record. */

SIM_AVX512 static inline void sim_store_vec16_clamped(float *dest, int offset, int total_floats, __m512 values) {
    int remaining = total_floats - offset;
    if (remaining >= 16) {
        _mm512_storeu_ps(dest + offset, values);
    } else if (remaining > 0) {
        _mm512_mask_storeu_ps(dest + offset, (__mmask16) ((1u << remaining) - 1u), values);
    }
}

/* Stores count (<= 16) rows of `width` floats (6 or 10) to dest: row r is columns[0][r], columns[1][r], ...
 * Transposed completely in ZMM registers (8 rows at a time = 48 floats = 3 ZMMs for width 6, or 80 floats = 5 ZMMs
 * for width 10) and written as full 64-byte vectors (masked on the tail so nothing is written past count * width),
 * avoiding stack spills and narrow-store-to-wide-load forwarding stalls in sim_stream_row_float16. */
SIM_AVX512 static inline void sim_store_road_rows(float *dest, int count, int width, const __m512 *columns) {
    __m512 quad[8];
    __m512 pair[2];
    {
        __m512 t0 = _mm512_unpacklo_ps(columns[0], columns[1]);
        __m512 t1 = _mm512_unpackhi_ps(columns[0], columns[1]);
        __m512 t2 = _mm512_unpacklo_ps(columns[2], columns[3]);
        __m512 t3 = _mm512_unpackhi_ps(columns[2], columns[3]);
        quad[0] = _mm512_shuffle_ps(t0, t2, 0x44);
        quad[1] = _mm512_shuffle_ps(t0, t2, 0xEE);
        quad[2] = _mm512_shuffle_ps(t1, t3, 0x44);
        quad[3] = _mm512_shuffle_ps(t1, t3, 0xEE);
    }
    if (width == 6) {
        pair[0] = _mm512_unpacklo_ps(columns[4], columns[5]);
        pair[1] = _mm512_unpackhi_ps(columns[4], columns[5]);
    } else {
        __m512 t0 = _mm512_unpacklo_ps(columns[4], columns[5]);
        __m512 t1 = _mm512_unpackhi_ps(columns[4], columns[5]);
        __m512 t2 = _mm512_unpacklo_ps(columns[6], columns[7]);
        __m512 t3 = _mm512_unpackhi_ps(columns[6], columns[7]);
        quad[4] = _mm512_shuffle_ps(t0, t2, 0x44);
        quad[5] = _mm512_shuffle_ps(t0, t2, 0xEE);
        quad[6] = _mm512_shuffle_ps(t1, t3, 0x44);
        quad[7] = _mm512_shuffle_ps(t1, t3, 0xEE);
        pair[0] = _mm512_unpacklo_ps(columns[8], columns[9]);
        pair[1] = _mm512_unpackhi_ps(columns[8], columns[9]);
    }
    const int total_floats = count * width;
    if (width == 6) {
        const __m512i idx0 = _mm512_setr_epi32(0, 1, 2, 3, 16, 17, 4, 5, 6, 7, 18, 19, 8, 9, 10, 11);
        const __m512i idx1 = _mm512_setr_epi32(24, 25, 0, 1, 2, 3, 26, 27, 8, 9, 10, 11, 20, 21, 12, 13);
        const __m512i idx2 = _mm512_setr_epi32(6, 7, 22, 23, 8, 9, 10, 11, 28, 29, 12, 13, 14, 15, 30, 31);
        for (int half = 0; half < 2 && half * 8 < count; half++) {
            __m512 t01 = half == 0 ? _mm512_shuffle_f32x4(quad[0], quad[1], _MM_SHUFFLE(1, 0, 1, 0))
                                   : _mm512_shuffle_f32x4(quad[0], quad[1], _MM_SHUFFLE(3, 2, 3, 2));
            __m512 t23 = half == 0 ? _mm512_shuffle_f32x4(quad[2], quad[3], _MM_SHUFFLE(1, 0, 1, 0))
                                   : _mm512_shuffle_f32x4(quad[2], quad[3], _MM_SHUFFLE(3, 2, 3, 2));
            __m512 p = half == 0 ? _mm512_shuffle_f32x4(pair[0], pair[1], _MM_SHUFFLE(1, 0, 1, 0))
                                 : _mm512_shuffle_f32x4(pair[0], pair[1], _MM_SHUFFLE(3, 2, 3, 2));
            __m512 a0 = _mm512_shuffle_f32x4(t01, t23, _MM_SHUFFLE(2, 0, 2, 0));
            __m512 b0 = _mm512_shuffle_f32x4(t01, t23, _MM_SHUFFLE(3, 1, 3, 1));
            __m512 ab = _mm512_shuffle_f32x4(a0, b0, _MM_SHUFFLE(1, 0, 3, 3));
            const int base = half * 48;
            sim_store_vec16_clamped(dest, base, total_floats, _mm512_permutex2var_ps(a0, idx0, p));
            sim_store_vec16_clamped(dest, base + 16, total_floats, _mm512_permutex2var_ps(ab, idx1, p));
            sim_store_vec16_clamped(dest, base + 32, total_floats, _mm512_permutex2var_ps(b0, idx2, p));
        }
    } else {
        const __m512i idx0a = _mm512_setr_epi32(0, 1, 2, 3, 16, 17, 18, 19, 0, 0, 4, 5, 6, 7, 20, 21);
        const __m512i idx0b = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 10, 11, 12, 13, 14, 15);
        const __m512i idx1a = _mm512_setr_epi32(22, 23, 0, 0, 8, 9, 10, 11, 24, 25, 26, 27, 0, 0, 12, 13);
        const __m512i idx1b = _mm512_setr_epi32(0, 1, 18, 19, 4, 5, 6, 7, 8, 9, 10, 11, 24, 25, 14, 15);
        const __m512i idx2 = _mm512_setr_epi32(2, 3, 4, 5, 6, 7, 26, 27, 8, 9, 10, 11, 12, 13, 14, 15);
        const __m512i idx3a = _mm512_setr_epi32(0, 0, 4, 5, 6, 7, 20, 21, 22, 23, 0, 0, 8, 9, 10, 11);
        const __m512i idx3b = _mm512_setr_epi32(20, 21, 2, 3, 4, 5, 6, 7, 8, 9, 22, 23, 12, 13, 14, 15);
        const __m512i idx4a = _mm512_setr_epi32(24, 25, 26, 27, 0, 0, 12, 13, 14, 15, 28, 29, 30, 31, 0, 0);
        const __m512i idx4b = _mm512_setr_epi32(0, 1, 2, 3, 28, 29, 6, 7, 8, 9, 10, 11, 12, 13, 30, 31);
        for (int half = 0; half < 2 && half * 8 < count; half++) {
            __m512 t01_0 = half == 0 ? _mm512_shuffle_f32x4(quad[0], quad[1], _MM_SHUFFLE(1, 0, 1, 0))
                                     : _mm512_shuffle_f32x4(quad[0], quad[1], _MM_SHUFFLE(3, 2, 3, 2));
            __m512 t23_0 = half == 0 ? _mm512_shuffle_f32x4(quad[2], quad[3], _MM_SHUFFLE(1, 0, 1, 0))
                                     : _mm512_shuffle_f32x4(quad[2], quad[3], _MM_SHUFFLE(3, 2, 3, 2));
            __m512 t01_1 = half == 0 ? _mm512_shuffle_f32x4(quad[4], quad[5], _MM_SHUFFLE(1, 0, 1, 0))
                                     : _mm512_shuffle_f32x4(quad[4], quad[5], _MM_SHUFFLE(3, 2, 3, 2));
            __m512 t23_1 = half == 0 ? _mm512_shuffle_f32x4(quad[6], quad[7], _MM_SHUFFLE(1, 0, 1, 0))
                                     : _mm512_shuffle_f32x4(quad[6], quad[7], _MM_SHUFFLE(3, 2, 3, 2));
            __m512 p = half == 0 ? _mm512_shuffle_f32x4(pair[0], pair[1], _MM_SHUFFLE(1, 0, 1, 0))
                                 : _mm512_shuffle_f32x4(pair[0], pair[1], _MM_SHUFFLE(3, 2, 3, 2));
            __m512 a0 = _mm512_shuffle_f32x4(t01_0, t23_0, _MM_SHUFFLE(2, 0, 2, 0));
            __m512 b0 = _mm512_shuffle_f32x4(t01_0, t23_0, _MM_SHUFFLE(3, 1, 3, 1));
            __m512 a1 = _mm512_shuffle_f32x4(t01_1, t23_1, _MM_SHUFFLE(2, 0, 2, 0));
            __m512 b1 = _mm512_shuffle_f32x4(t01_1, t23_1, _MM_SHUFFLE(3, 1, 3, 1));
            __m512 r34 = _mm512_shuffle_f32x4(_mm512_shuffle_f32x4(a0, a1, _MM_SHUFFLE(3, 3, 3, 3)),
                                              _mm512_shuffle_f32x4(b0, b1, _MM_SHUFFLE(0, 0, 0, 0)),
                                              _MM_SHUFFLE(2, 0, 2, 0));
            const int base = half * 80;
            sim_store_vec16_clamped(
                dest, base, total_floats, _mm512_permutex2var_ps(_mm512_permutex2var_ps(a0, idx0a, a1), idx0b, p));
            sim_store_vec16_clamped(
                dest, base + 16, total_floats, _mm512_permutex2var_ps(_mm512_permutex2var_ps(a0, idx1a, a1), idx1b, p));
            sim_store_vec16_clamped(dest, base + 32, total_floats, _mm512_permutex2var_ps(r34, idx2, p));
            sim_store_vec16_clamped(
                dest, base + 48, total_floats, _mm512_permutex2var_ps(_mm512_permutex2var_ps(b0, idx3a, b1), idx3b, p));
            sim_store_vec16_clamped(
                dest, base + 64, total_floats, _mm512_permutex2var_ps(_mm512_permutex2var_ps(b0, idx4a, b1), idx4b, p));
        }
    }
}

/* drive.h clip(value, min, max) = value < min ? min : (value > max ? max : value) */
SIM_AVX512 static inline __m512 sim_clip_ps(__m512 value, __m512 min, __m512 max) {
    __mmask16 below = _mm512_cmp_ps_mask(value, min, _CMP_LT_OQ);
    __mmask16 above = _mm512_cmp_ps_mask(value, max, _CMP_GT_OQ);
    return _mm512_mask_mov_ps(_mm512_mask_mov_ps(value, above, max), below, min);
}

/* The rows of write_road_obs_rows for count selected candidates (their indices in segment_pool and their midpoints
 * in the ego frame, in the order of the rows; the three arrays readable up to the next multiple of 16 entries, the
 * indices there valid ones): the reference's statements after its range tests, see above. */
SIM_AVX512 static void write_road_rows_avx512(
    const SimFastMap *map,
    Drive *env,
    const Agent *ego,
    int is_lane,
    const int *pool_index,
    const float *rel_x,
    const float *rel_y,
    int count,
    float width_clip_min_m,
    float width_clip_max_m,
    int goal_graph_idx,
    float ego_dist_to_goal_m,
    float *dest) {
    const __m512 norm_xy = _mm512_set1_ps(env->obs_norm_xy_offset_m);
    const __m512 norm_z = _mm512_set1_ps(env->obs_norm_z_m);
    const __m512 norm_length = _mm512_set1_ps(env->obs_norm_road_seg_length_m);
    const __m512 ego_z = _mm512_set1_ps(ego->sim_z);
    const __m512 cos_heading = _mm512_set1_ps(ego->cos_heading);
    const __m512 sin_heading = _mm512_set1_ps(ego->sin_heading);
    const __m512 sign_bit = _mm512_set1_ps(-0.0f);
    const __m512 infinity_v = _mm512_set1_ps(INFINITY);
    const __m512 zero = _mm512_setzero_ps();
    const __m512 one = _mm512_set1_ps(1.0f);
    const __m512 minus_one = _mm512_set1_ps(-1.0f);
    /* floats 0, 2, .. 14 of the first operand, then of the second: the first float of 16 pairs; the odd ones: the second */
    const __m512i even_floats = _mm512_set_epi32(30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);
    const __m512i odd_floats = _mm512_set_epi32(31, 29, 27, 25, 23, 21, 19, 17, 15, 13, 11, 9, 7, 5, 3, 1);
    /* a record is 32 bytes: (mid_x, mid_y) (mid_z, half_length) (direction_x, direction_y) (width, entity and lane
     * graph index), each pair one 64-bit gather element at 32 * index + 8, + 16, + 24 */
    const char *records = (const char *) map->segments;
    int width = is_lane ? LANE_ROW_FEATURES : BOUNDARY_FEATURES;
    for (int first = 0; first < count; first += 16) {
        int rows = count - first < 16 ? count - first : 16;
        __m512i index = _mm512_loadu_si512(pool_index + first);
        __m256i offset_low = _mm256_slli_epi32(_mm512_castsi512_si256(index), 2);
        __m256i offset_high = _mm256_slli_epi32(_mm512_extracti64x4_epi64(index, 1), 2);
#define SIM_GATHER_PAIRS(byte_offset, first_out, second_out)                                                          \
    do {                                                                                                               \
        __m512 low_ = _mm512_castsi512_ps(_mm512_i32gather_epi64(offset_low, records + (byte_offset), 8));            \
        __m512 high_ = _mm512_castsi512_ps(_mm512_i32gather_epi64(offset_high, records + (byte_offset), 8));          \
        first_out = _mm512_permutex2var_ps(low_, even_floats, high_);                                                  \
        second_out = _mm512_permutex2var_ps(low_, odd_floats, high_);                                                  \
    } while (0)
        __m512 mid_z, half_length, direction_x, direction_y;
        SIM_GATHER_PAIRS(8, mid_z, half_length);
        SIM_GATHER_PAIRS(16, direction_x, direction_y);
        __m512 columns[10] = {zero, zero, zero, zero, zero, zero, zero, zero, zero, zero};
        /* row[0] = rel_x / norm_xy; row[1] = rel_y / norm_xy; row[2] = (mid_z - ego->sim_z) / norm_z;
         * row[3] = half_length / norm_length; row[4], row[5] = project_vector_to_ego_frame(direction) */
        columns[0] = _mm512_div_ps(_mm512_loadu_ps(rel_x + first), norm_xy);
        columns[1] = _mm512_div_ps(_mm512_loadu_ps(rel_y + first), norm_xy);
        columns[2] = _mm512_div_ps(_mm512_sub_ps(mid_z, ego_z), norm_z);
        columns[3] = _mm512_div_ps(half_length, norm_length);
        columns[4] = _mm512_add_ps(_mm512_mul_ps(direction_x, cos_heading), _mm512_mul_ps(direction_y, sin_heading));
        columns[5] = _mm512_add_ps(
            _mm512_mul_ps(_mm512_xor_ps(direction_x, sign_bit), sin_heading), _mm512_mul_ps(direction_y, cos_heading));
        if (is_lane) {
            __m512 lane_width, ids_as_float;
            SIM_GATHER_PAIRS(24, lane_width, ids_as_float);
            __m512i ids = _mm512_castps_si512(ids_as_float);
            __m512i entity_idx = _mm512_and_si512(ids, _mm512_set1_epi32(0xFFFF));
            __m512i lane_graph_idx = _mm512_sub_epi32(_mm512_srli_epi32(ids, 16), _mm512_set1_epi32(1));
            /* row[6] = clip(width_m, clip_min, clip_max) / norm_width */
            columns[6] = _mm512_div_ps(
                sim_clip_ps(lane_width, _mm512_set1_ps(width_clip_min_m), _mm512_set1_ps(width_clip_max_m)),
                _mm512_set1_ps(env->obs_norm_road_seg_width_m));
            /* lane_dist_m = goal_graph_idx >= 0 ? lane_graph_distance_to_goal_m(...) : -1: -1 without a graph index,
             * else the matrix entry when it is finite and not negative, else infinity */
            __m512 lane_dist = minus_one;
            if (goal_graph_idx >= 0) {
                __mmask16 in_graph = _mm512_cmpge_epi32_mask(lane_graph_idx, _mm512_setzero_si512());
                const float *goal_row = env->lane_graph.distances + (size_t) goal_graph_idx * (size_t) env->lane_graph.n_lanes;
                __m512 distance = _mm512_mask_i32gather_ps(zero, in_graph, lane_graph_idx, goal_row, 4);
                __mmask16 usable = _mm512_cmp_ps_mask(_mm512_abs_ps(distance), infinity_v, _CMP_LT_OQ)
                                   & _mm512_cmp_ps_mask(distance, zero, _CMP_GE_OQ);
                lane_dist = _mm512_mask_mov_ps(minus_one, in_graph, _mm512_mask_mov_ps(infinity_v, usable, distance));
            }
            /* write_lane_goal_distance_obs(lane_dist_m, ego_dist_to_goal_m, &row[7]) */
            const __m512 distance_norm = _mm512_set1_ps(LANE_GRAPH_DISTANCE_NORM_M);
            __mmask16 no_lane_dist = _mm512_cmp_ps_mask(lane_dist, zero, _CMP_LT_OQ);
            __mmask16 lane_reachable = _mm512_cmp_ps_mask(_mm512_abs_ps(lane_dist), infinity_v, _CMP_LT_OQ);
            __m512 absolute = _mm512_mask_mov_ps(one, lane_reachable,
                                                 sim_clip_ps(_mm512_div_ps(lane_dist, distance_norm), zero, one));
            columns[7] = _mm512_mask_mov_ps(absolute, no_lane_dist, zero);
            __m512 relative = zero;
            if (!(ego_dist_to_goal_m < 0.0f)) {
                bool ego_reachable = isfinite(ego_dist_to_goal_m);
                if (ego_reachable) {
                    /* reachable lane: the clipped difference; unreachable lane: 1 */
                    relative = _mm512_mask_mov_ps(
                        one, lane_reachable,
                        sim_clip_ps(
                            _mm512_div_ps(_mm512_sub_ps(lane_dist, _mm512_set1_ps(ego_dist_to_goal_m)), distance_norm),
                            minus_one, one));
                } else {
                    /* reachable lane: -1; neither reachable: stays 0 */
                    relative = _mm512_mask_mov_ps(zero, lane_reachable, minus_one);
                }
            }
            columns[8] = _mm512_mask_mov_ps(relative, no_lane_dist, zero);
            /* row[LANE_FEATURES] = lane_speed_limit_mps[entity_idx] / norm_speed */
            columns[9] = _mm512_div_ps(
                _mm512_i32gather_ps(entity_idx, env->lane_speed_limit_mps, 4), _mm512_set1_ps(env->obs_norm_speed_mps));
        }
#undef SIM_GATHER_PAIRS
        sim_store_road_rows(dest + first * width, rows, width, columns);
    }
}

/* drive/rng.h rng_below without its division: Lemire's method accepts a draw whose low word is at least
 * reject_below = (2^32 - range) % range. reject_below is below range, so a low word of at least range is accepted
 * without computing it (all draws but about range in 2^32). The same draws are consumed and the same values returned.
 * The division was 65 times per agent and step in the road dropout below: about 4 % of a loaded simulator's time
 * (perf, 2026-11-24). */
static inline int sim_rng_below(Rng *rng, int upper_exclusive) {
    uint32_t range = (uint32_t) upper_exclusive;
    while (1) {
        uint64_t m = (uint64_t) (uint32_t) (rng_next(rng) >> 32) * (uint64_t) range;
        uint32_t low = (uint32_t) m;
        if (low >= range || low >= (uint32_t) (0u - range) % range) {
            return (int) (m >> 32);
        }
    }
}

/* drive.h subsample_road_observation_rows for the lanes and then for the boundaries of one ego: the reference's
 * draws in the reference's order (all of the lanes' before the first of the boundaries'), then each kind's swaps in
 * its order on its own array of 0 .. found - 1, so both arrays end as two calls of the reference's function leave
 * them (kept is what the reference passes: the rows that stay, at most found). What is done differently:
 *   - The generator works on a copy of its state that is written back at the end: in the caller's struct every draw
 *     read the four words the draw before had just stored, a chain through memory of about 9 cycles per draw (65
 *     draws per agent and step); in registers it is the generator's own 3 to 4.
 *   - All draws are made before the first swap, so a swap's addresses are known long before it runs.
 *   - The draws are made from the generator's outputs 8 at a time (see inside).
 *   - The two kinds' swaps take turns. A swap reads two entries of its array and writes them back, and the next swap
 *     of the same array may read what this one wrote; the two arrays are independent.
 * Measured together with the selection of both kinds in one function: 2 % of a loaded simulator (dev PC,
 * 2026-11-25). tests/env/test_fast_observations.cpp compares it with the reference's function. */
/* how often this thread's sim_subsample_two_road_kinds made its draws one by one (sim.c's test hook reads it) */
static _Thread_local int t_sim_subsample_redraws;

SIM_AVX512 static void sim_subsample_two_road_kinds(
    Rng *rng_state,
    int *lane_order,
    int lanes_found,
    int lanes_kept,
    int *edge_order,
    int edges_found,
    int edges_kept) {
    /* the reference returns without a draw when nothing has to go (found <= kept) or nothing may stay */
    int lane_steps = (lanes_found <= lanes_kept || lanes_kept <= 0) ? 0 : lanes_kept;
    int edge_steps = (edges_found <= edges_kept || edges_kept <= 0) ? 0 : edges_kept;
    if (lane_steps + edge_steps == 0) {
        return;
    }
    int lane_swap[lane_steps + 8];
    int edge_swap[edge_steps + 8];
    /* The draws. sim_rng_below takes one output of the generator per draw unless the low word of its product is
     * below the range (about one draw in 10^8 at these ranges). So the generator's outputs are produced first, one
     * per draw, and turned into the draws 8 at a time; if any low word is below its range, the draws are made again
     * one by one from the saved state, as sim_rng_below makes them (it may take further outputs then). */
    int draw_count = lane_steps + edge_steps;
    uint64_t outputs[draw_count + 8];
    Rng rng = *rng_state;
    for (int draw = 0; draw < draw_count; draw++) {
        outputs[draw] = rng_next(&rng);
    }
    const __m512i low_word = _mm512_set1_epi64(0xFFFFFFFFll);
    const __m512i lane_ids = _mm512_set_epi64(7, 6, 5, 4, 3, 2, 1, 0);
    __mmask8 below_range = 0;
    for (int kind = 0; kind < 2; kind++) {
        int steps = kind == 0 ? lane_steps : edge_steps;
        int found = kind == 0 ? lanes_found : edges_found;
        int *swap_with = kind == 0 ? lane_swap : edge_swap;
        const uint64_t *kind_outputs = kind == 0 ? outputs : outputs + lane_steps;
        for (int first = 0; first < steps; first += 8) {
            int remaining = steps - first;
            __mmask8 in_steps = remaining >= 8 ? (__mmask8) 0xFF : (__mmask8) ((1u << remaining) - 1u);
            __m512i sample_idx = _mm512_add_epi64(_mm512_set1_epi64(first), lane_ids);
            /* range = collected_count - sample_idx; m = (output >> 32) * range, both factors below 2^32 */
            __m512i range = _mm512_sub_epi64(_mm512_set1_epi64(found), sample_idx);
            __m512i product = _mm512_mul_epu32(
                _mm512_srli_epi64(_mm512_maskz_loadu_epi64(in_steps, kind_outputs + first), 32), range);
            below_range |= _mm512_mask_cmplt_epu64_mask(in_steps, _mm512_and_si512(product, low_word), range);
            /* swap_with = sample_idx + (m >> 32) */
            _mm256_storeu_si256((__m256i *) (swap_with + first),
                                _mm512_cvtepi64_epi32(_mm512_add_epi64(sample_idx, _mm512_srli_epi64(product, 32))));
        }
    }
    if (__builtin_expect(below_range != 0, 0)) {
        t_sim_subsample_redraws++;
        rng = *rng_state;
        for (int sample_idx = 0; sample_idx < lane_steps; sample_idx++) {
            lane_swap[sample_idx] = sample_idx + sim_rng_below(&rng, lanes_found - sample_idx);
        }
        for (int sample_idx = 0; sample_idx < edge_steps; sample_idx++) {
            edge_swap[sample_idx] = sample_idx + sim_rng_below(&rng, edges_found - sample_idx);
        }
    }
    *rng_state = rng;
    int both_steps = lane_steps < edge_steps ? lane_steps : edge_steps;
    for (int sample_idx = 0; sample_idx < both_steps; sample_idx++) {
        int lane_swap_idx = lane_swap[sample_idx];
        int edge_swap_idx = edge_swap[sample_idx];
        int lane_sampled_row = lane_order[sample_idx];
        int edge_sampled_row = edge_order[sample_idx];
        lane_order[sample_idx] = lane_order[lane_swap_idx];
        edge_order[sample_idx] = edge_order[edge_swap_idx];
        lane_order[lane_swap_idx] = lane_sampled_row;
        edge_order[edge_swap_idx] = edge_sampled_row;
    }
    for (int sample_idx = both_steps; sample_idx < lane_steps; sample_idx++) {
        int swap_idx = lane_swap[sample_idx];
        int sampled_row = lane_order[sample_idx];
        lane_order[sample_idx] = lane_order[swap_idx];
        lane_order[swap_idx] = sampled_row;
    }
    for (int sample_idx = both_steps; sample_idx < edge_steps; sample_idx++) {
        int swap_idx = edge_swap[sample_idx];
        int sampled_row = edge_order[sample_idx];
        edge_order[sample_idx] = edge_order[swap_idx];
        edge_order[swap_idx] = sampled_row;
    }
}

/* The road candidates whose rows are written for one ego, lanes and boundaries: index in segment_pool and midpoint in
 * the ego frame, in the order of their rows (SimRoadSelection; behind each count the arrays hold a valid index and
 * zeros up to the next multiple of 16, because the rows are computed 16 at a time).
 * The reference (write_road_obs_kind) writes a row for every candidate it finds, up to obs_slots_*_n, and with road
 * dropout then copies a random obs_slots_*_kept of them to the observation. A row depends only on its candidate and
 * the ego, and the random choice only on the two counts, so the candidates are found first, the same choice is made
 * with the same draws, and only the chosen rows are written: with the YAML defaults 65 rows per agent instead of
 * 120. Both kinds' lists are scanned before the first draw (a scan draws nothing, so the lanes' draws still come
 * before the boundaries'), which lets sim_subsample_two_road_kinds choose for both at once. The chosen rows'
 * records are prefetched: the scan read only their midpoints. */
SIM_AVX512 static void select_two_road_kinds_avx512(
    const SimFastMap *map,
    Drive *env,
    const Agent *ego,
    NeighborCursor *lane_cursor,
    NeighborCursor *edge_cursor,
    SimRoadSelection *selection) {
    int lane_slots = env->obs_slots_lane_n;
    int edge_slots = env->obs_slots_boundary_n;
    int lanes;
    int edges;
    if (!env->road_dropout_enabled) {
        lanes = collect_road_candidates_avx512(
            map, env, ego, lane_cursor, lane_slots, selection->lane_pool_index, selection->lane_rel_x,
            selection->lane_rel_y);
        edges = collect_road_candidates_avx512(
            map, env, ego, edge_cursor, edge_slots, selection->edge_pool_index, selection->edge_rel_x,
            selection->edge_rel_y);
    } else {
        int lane_capacity = (lane_slots > 0 ? lane_slots : 0) + 16;
        int edge_capacity = (edge_slots > 0 ? edge_slots : 0) + 16;
        int lane_kept_pool_index[lane_capacity];
        float lane_kept_rel_x[lane_capacity];
        float lane_kept_rel_y[lane_capacity];
        int edge_kept_pool_index[edge_capacity];
        float edge_kept_rel_x[edge_capacity];
        float edge_kept_rel_y[edge_capacity];
        int lanes_found = collect_road_candidates_avx512(
            map, env, ego, lane_cursor, lane_slots, lane_kept_pool_index, lane_kept_rel_x, lane_kept_rel_y);
        int edges_found = collect_road_candidates_avx512(
            map, env, ego, edge_cursor, edge_slots, edge_kept_pool_index, edge_kept_rel_x, edge_kept_rel_y);
        /* reference, unchanged: the choice of the rows that stay */
        lanes = (lanes_found < env->obs_slots_lane_kept) ? lanes_found : env->obs_slots_lane_kept;
        edges = (edges_found < env->obs_slots_boundary_kept) ? edges_found : env->obs_slots_boundary_kept;
        int lane_order[lane_capacity];
        int edge_order[edge_capacity];
        for (int k = 0; k < lanes_found; k++) {
            lane_order[k] = k;
        }
        for (int k = 0; k < edges_found; k++) {
            edge_order[k] = k;
        }
        sim_subsample_two_road_kinds(
            &env->rng_state, lane_order, lanes_found, lanes, edge_order, edges_found, edges);
        for (int k = 0; k < lanes; k++) {
            selection->lane_pool_index[k] = lane_kept_pool_index[lane_order[k]];
            selection->lane_rel_x[k] = lane_kept_rel_x[lane_order[k]];
            selection->lane_rel_y[k] = lane_kept_rel_y[lane_order[k]];
        }
        for (int k = 0; k < edges; k++) {
            selection->edge_pool_index[k] = edge_kept_pool_index[edge_order[k]];
            selection->edge_rel_x[k] = edge_kept_rel_x[edge_order[k]];
            selection->edge_rel_y[k] = edge_kept_rel_y[edge_order[k]];
        }
    }
    /* whole vectors of 16 behind the rows, and the chosen records on their way */
    for (int k = lanes; k < ((lanes + 15) & ~15); k++) {
        selection->lane_pool_index[k] = 0;
        selection->lane_rel_x[k] = 0.0f;
        selection->lane_rel_y[k] = 0.0f;
    }
    for (int k = edges; k < ((edges + 15) & ~15); k++) {
        selection->edge_pool_index[k] = 0;
        selection->edge_rel_x[k] = 0.0f;
        selection->edge_rel_y[k] = 0.0f;
    }
    for (int k = 0; k < lanes; k++) {
        __builtin_prefetch(&map->segments[selection->lane_pool_index[k]]);
    }
    for (int k = 0; k < edges; k++) {
        __builtin_prefetch(&map->segments[selection->edge_pool_index[k]]);
    }
    selection->lanes = lanes;
    selection->edges = edges;
}

/* drive.h write_road_obs in two steps, for compute_observations_avx512. The first selects both kinds' rows with the
 * reference's draws (select_two_road_kinds_avx512) and prefetches their records; the second writes the rows. The
 * rows draw nothing and change nothing that another part of the observation reads, so the caller may write the
 * traffic-control rows (which draw nothing either) between the two: the records arrive in that time instead of the
 * row functions waiting for the data the selection just named. An ego whose cell has no neighbour list (neither the
 * cache nor lists on demand, the ego is outside the grid, or nothing is in the cell's window) gets the reference's
 * function in the first step, rows and all. */
SIM_AVX512 static void select_road_obs_avx512(
    const SimFastMap *map,
    SimNeighborCell *neighbor_cells,
    Drive *env,
    Agent *ego,
    float *obs,
    int obs_idx,
    SimRoadSelection *selection) {
    NeighborCursor lane_cursor = {.obs_kind = OBS_ENTITY_LANE};
    NeighborCursor edge_cursor = {.obs_kind = OBS_ENTITY_EDGE};
    if (neighbor_cells != NULL) {
        /* neighbor_cursor_begin on the list built on demand, which is the one the cache would hold */
        int grid_idx = get_grid_index(env, ego->sim_x, ego->sim_y);
        int lane_count = 0;
        int count = 0;
        const uint16_t *list
            = grid_idx < 0 ? NULL : sim_neighbor_cell_list(neighbor_cells, env, grid_idx, &lane_count, &count);
        if (list != NULL && count > 0) {
            lane_cursor.pool_indices = list;
            lane_cursor.count = lane_count;
            edge_cursor.pool_indices = list + lane_count;
            edge_cursor.count = count - lane_count;
        }
    } else if (env->use_neighbor_cache) {
        lane_cursor = neighbor_cursor_begin(env, ego->sim_x, ego->sim_y, OBS_ENTITY_LANE, 0);
        edge_cursor = neighbor_cursor_begin(env, ego->sim_x, ego->sim_y, OBS_ENTITY_EDGE, 0);
    }
    if (lane_cursor.pool_indices == NULL || edge_cursor.pool_indices == NULL) {
        if (obs == t_sim_row_buffer) {
            memset(obs + obs_idx, 0,
                   (size_t) (env->obs_slots_lane_kept * LANE_ROW_FEATURES
                             + env->obs_slots_boundary_kept * BOUNDARY_FEATURES)
                       * sizeof(float));
        }
        write_road_obs(env, ego, obs, obs_idx, &selection->lanes, &selection->edges);
        selection->written_by_reference = 1;
        return;
    }
    selection->written_by_reference = 0;
    select_two_road_kinds_avx512(map, env, ego, &lane_cursor, &edge_cursor, selection);
}

SIM_AVX512 static void write_selected_road_obs_avx512(
    const SimFastMap *map,
    Drive *env,
    Agent *ego,
    float *obs,
    int obs_idx,
    const SimRoadSelection *selection) {
    if (selection->written_by_reference) {
        return;
    }
    /* reference (write_road_obs), unchanged: the goal's distances and where the boundaries' rows start */
    int goal_graph_idx = -1;
    if (env->lane_graph.lane_to_graph_idx != NULL && ego->current_goal_idx < ego->goal_count) {
        int goal_lane = ego->list_goal_lane[ego->current_goal_idx];
        if (goal_lane >= 0) {
            goal_graph_idx = env->lane_graph.lane_to_graph_idx[goal_lane];
        }
    }
    float ego_dist_to_goal_m = -1.0f; // <0 = no valid reference -> relative column stays 0
    if (goal_graph_idx >= 0) {
        ego_dist_to_goal_m = lane_graph_distance_to_goal_m(env, ego->current_lane_idx, goal_graph_idx);
    }
    int boundary_obs_idx = obs_idx + env->obs_slots_lane_kept * LANE_ROW_FEATURES;
    float width_clip_min_m = env->obs_lane_width_clip_max_m > 0.0f ? env->obs_lane_width_clip_min_m : 0.0f;
    float width_clip_max_m = env->obs_lane_width_clip_max_m > 0.0f ? env->obs_lane_width_clip_max_m : INFINITY;
    write_road_rows_avx512(
        map, env, ego, 1, selection->lane_pool_index, selection->lane_rel_x, selection->lane_rel_y, selection->lanes,
        width_clip_min_m, width_clip_max_m, goal_graph_idx, ego_dist_to_goal_m, &obs[obs_idx]);
    write_road_rows_avx512(
        map, env, ego, 0, selection->edge_pool_index, selection->edge_rel_x, selection->edge_rel_y, selection->edges,
        width_clip_min_m, width_clip_max_m, goal_graph_idx, ego_dist_to_goal_m, &obs[boundary_obs_idx]);
}
