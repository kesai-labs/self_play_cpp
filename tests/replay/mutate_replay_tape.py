#!/usr/bin/env python3
# Mutation checks of the tape environment: sim/replay_tape.h, the frame view of sim/tape_frame.h, and what the fast
# paths do for a tape sub-environment (sim/fast_step.h: the at-fault code, the lean collision check, the scenario's
# traffic lists; sim/fast_observations.h: the partner scan and rows from a frame, the road lists on demand, which
# sim/fast_map.h builds).
#
# Every entry of MUTATIONS changes one place of that code. tests/replay/test_replay_tape must then fail, crash or
# not end: a mutation the test survives is a gap of the test, unless the entry says why nothing can see the change
# (an equivalent mutation; its line stays in the code because it leaves the state the reference has). Run this
# after a change of that code or of the test, and add a mutation for what a change adds.
#
#   python3 tests/replay/mutate_replay_tape.py [--jobs N] [--list] [name...]        from the checkout's root
#
# The checkout is never mutated. The script copies it to experiments/scratch/replay_mutations/tree (rsync, without
# build/, toolchain/, experiments/, .git/ and the wandb key, which is never copied; the toolchain is linked), builds there
# and changes only the copy.
# The copy does not take the checkout's file times: a file there is as old as its content in the copy, so whatever
# a run brings or restores is newer than every object built before it (with the checkout's times the file a run
# restored last would look older than the object of its last mutation, and the next run would test that object).
# The copy's first build takes a few minutes, a mutation about 20 s. Builds hold the checkout's build lock
# (tools/with_build_lock.sh). On the dev PC cap it like every heavier run:
#   systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 tests/replay/mutate_replay_tape.py
# SPC_REPLAY_NUPLAN_DATA is not needed (with it every run also plays the real scenarios, which takes longer).
#
# Exit status 0: every mutation was caught, or is a listed equivalent that survived. Everything else is reported
# and gives 1:
#   SURVIVED      close the gap in the test (or, if nothing can see the change, give the entry its reason);
#   NOT APPLIED   the entry's text is not in the code exactly once any more: rewrite it for the new code;
#   BUILD FAILED  warnings are errors: write the mutation so that nothing becomes unused;
#   CAUGHT, but listed as equivalent: the reason no longer holds, drop it.
# Status 2: the copy could not be made or built, or the unmutated test fails there.
import argparse
import glob
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
COPY = os.path.join(ROOT, 'experiments', 'scratch', 'replay_mutations', 'tree')
TEST = 'build/release/tests/replay/test_replay_tape'
TIME_LIMIT_S = 90  # the unmutated test takes about 10 s

T = 'sim/replay_tape.h'
V = 'sim/tape_frame.h'
F = 'sim/fast_step.h'
O = 'sim/fast_observations.h'
M = 'sim/fast_map.h'
LINK = '    sim_tape_link_collision_partner(tv, te, ego);\n'

# (name, file, the text that occurs exactly once, its replacement, None or why nothing can see the change)
MUTATIONS = [
    # ---- the config and what a tape worker is created with --------------------------------------------------------
    ('simulation_mode_not_checked', T,
     'if (c->simulation_mode != SIM_SIMULATION_MODE_REPLAY || c->control_mode != SIM_CONTROL_MODE_CONTROL_SDC_ONLY',
     'if (c->control_mode != SIM_CONTROL_MODE_CONTROL_SDC_ONLY', None),
    ('control_mode_not_checked', T,
     'if (c->simulation_mode != SIM_SIMULATION_MODE_REPLAY || c->control_mode != SIM_CONTROL_MODE_CONTROL_SDC_ONLY',
     'if (c->simulation_mode != SIM_SIMULATION_MODE_REPLAY', None),
    ('sdc_controller_not_checked', T,
     '        || c->sdc_controller != SIM_CONTROLLER_POLICY) {', '        ) {', None),
    ('goal_source_not_checked', T,
     'if (c->goal_source != SIM_GOAL_SOURCE_ROUTE) {', 'if (0 && c->goal_source != SIM_GOAL_SOURCE_ROUTE) {', None),
    ('init_step_not_checked', T, 'if (c->init_step != 0) {', 'if (0 && c->init_step != 0) {', None),
    ('neighbor_cache_not_compared', T, 'cache_config.use_neighbor_cache != loaded->use_neighbor_cache', '0', None),
    ('large_grid_accepted', T, 'if (grid->total_entities > UINT16_MAX) {',
     'if (0 && grid->total_entities > UINT16_MAX) {', None),
    ('no_neighbor_scratch', T, '        env->obs_neighbor_scratch = tv->neighbor_scratch;\n', '', None),
    ('speed_limit_random_not_checked', T,
     'if (c->speed_limit_random_prob != 0.0) {', 'if (0 && c->speed_limit_random_prob != 0.0) {', None),
    ('partner_blindness_not_checked', T,
     'if (c->partner_blindness_prob != 0.0 || c->phantom_braking_prob != 0.0',
     'if (c->phantom_braking_prob != 0.0', None),
    ('phantom_braking_not_checked', T,
     'if (c->partner_blindness_prob != 0.0 || c->phantom_braking_prob != 0.0',
     'if (c->partner_blindness_prob != 0.0', None),
    ('scripted_pedestrians_not_checked', T,
     ' || c->scripted_pedestrian_ratio != 0.0) {', ') {',
     'sim_validate_env_config, called first, refuses a ratio below 0 and, outside gigaflow mode, one above 0: the '
     'line states what a tape environment needs and never decides'),
    ('frame_count_not_checked', T,
     '        || (int64_t) c->scenario_length + 1 != (int64_t) header->max_frame_count) {', '        ) {', None),
    ('trig_fingerprint_not_checked', T,
     'if (header->trig_fingerprint != sim_replay_trig_fingerprint()) {',
     'if (0 && header->trig_fingerprint != sim_replay_trig_fingerprint()) {', None),
    ('log_dt_tolerance_wide', T,
     'if (!(fabs(log_dt - config->dt) <= 0.01 * config->dt)) {',
     'if (!(fabs(log_dt - config->dt) <= 10.0 * config->dt)) {', None),
    ('map_hash_not_checked', T,
     'if (bytes != entry->file_bytes || hash != entry->file_hash) {', 'if (bytes != entry->file_bytes) {', None),
    ('maps_release_ignores_users', T, '    if (users != 0) {\n', '    if (0 && users != 0) {\n', None),
    ('users_not_released_at_destroy', T,
     '            __atomic_sub_fetch(&tv->maps->users, 1, __ATOMIC_SEQ_CST);\n', '            (void) tv->maps;\n',
     None),
    ('maps_of_another_store_accepted', T,
     '    if (maps->store != store) {\n', '    if (0 && maps->store != store) {\n', None),
    ('other_lane_stride_accepted', T, 'cache_config.obs_lane_stride != loaded->obs_lane_stride', '0', None),
    ('other_boundary_stride_accepted', T,
     'cache_config.obs_boundary_stride != loaded->obs_boundary_stride', '0', None),
    ('other_merge_setting_accepted', T,
     'cache_config.obs_stride_merge_segments != loaded->obs_stride_merge_segments', '0', None),
    ('other_road_range_front_accepted', T,
     'cache_config.obs_range_road_front_m != loaded->obs_range_road_front_m', '0', None),
    ('other_road_range_behind_accepted', T,
     'cache_config.obs_range_road_behind_m != loaded->obs_range_road_behind_m', '0', None),
    ('other_road_range_side_accepted', T,
     'cache_config.obs_range_road_side_m != loaded->obs_range_road_side_m', '0', None),
    ('env_count_not_checked', T,
     'if (env_count <= 0 || env_count != config->num_agents) {', 'if (env_count <= 0) {', None),
    ('weights_not_validated', T,
     'if (!isfinite(weight) || weight < 0.0) {', 'if (0 && (!isfinite(weight) || weight < 0.0)) {', None),
    ('zero_weights_accepted', T,
     'if (!(total > 0.0) || !isfinite(total)) {', 'if (0 && (!(total > 0.0) || !isfinite(total))) {', None),
    ('tape_next_seed_not_checked', T,
     '    if (seed >= SIM_SEED_LIMIT) {\n', '    if (0 && seed >= SIM_SEED_LIMIT) {\n', None),
    ('tape_next_scenario_not_checked', T,
     ' || scenario < 0 || (uint32_t) scenario >= header->scenario_count) {', ' || scenario < 0) {', None),
    ('at_fault_flag_dropped', T,
     'vec->fast[0].at_fault_collisions_only = options != NULL && options->at_fault_collisions_only != 0;',
     'vec->fast[0].at_fault_collisions_only = 0 * (options != NULL && options->at_fault_collisions_only != 0);',
     None),
    ('road_dropout_never_enabled', T,
     '        env->road_dropout_enabled = (env->obs_slots_lane_kept < env->obs_slots_lane_n)\n'
     '            || (env->obs_slots_boundary_kept < env->obs_slots_boundary_n);\n', '', None),
    ('partners_created_invalid', T, '        partner->sim_valid = 1;\n', '', None),
    ('partner_controller_not_replay', T, '        partner->controller = CONTROLLER_REPLAY;\n', '',
     'an agent\'s controller is read by init (set_active_agents) and by the step\'s loop over the active agents; a '
     'partner is in neither'),
    ('partner_not_marked_expert', T, '        partner->mark_as_expert = 1;\n', '',
     'mark_as_expert is read by init (should_control_agent, set_active_agents) and by the viewer\'s functions, none '
     'of which sees a tape environment\'s partners'),
    ('seconds_by_multiplication', T,
     'tv->seconds[k] = tv->seconds[k - 1] + (float) config->dt;', 'tv->seconds[k] = (float) k * (float) config->dt;',
     None),

    # ---- the draw of scenarios -------------------------------------------------------------------------------------
    ('scenario_rng_not_reseeded', T,
     '        rng_seed(&vec->tape->envs[i].scenario_rng, seeds[i]);\n', '        (void) seeds;\n', None),
    ('draw_always_first_dataset', T,
     'while (dataset_idx + 1 < tv->dataset_count && u >= tv->dataset_cumulative[dataset_idx]) {',
     'while (dataset_idx + 1 < tv->dataset_count && u >= 2.0 + tv->dataset_cumulative[dataset_idx]) {', None),
    ('scenario_drawn_from_all', T,
     '*scenario = dataset->first_scenario + (uint32_t) rng_below(&te->scenario_rng, (int) dataset->scenario_count);',
     '*scenario = (uint32_t) rng_below(&te->scenario_rng, (int) sim_replay_store_header(tv->store)->scenario_count)'
     ' + 0u * dataset->first_scenario;', None),
    ('seed_keeps_64_bits', T,
     '*seed = rng_next(&te->scenario_rng) >> 1;', '*seed = rng_next(&te->scenario_rng) >> 2;', None),
    ('datasets_equally_likely_without_weights', T,
     ': (double) sim_replay_store_dataset(tv->store, (int) d)->scenario_count;',
     ': 1.0 + 0.0 * (double) sim_replay_store_dataset(tv->store, (int) d)->scenario_count;', None),

    # ---- the switch to another scenario ---------------------------------------------------------------------------
    ('fast_map_not_switched', T, '    vec->fast[0].map = map->fast;\n', '', None),
    ('context_map_not_pointed', T, '    fast->map = vec->tape->envs[env_idx].fast_map;\n', '', None),
    ('episodes_not_counted', T, '    tv->stats.episodes++;\n', '', None),
    ('road_elements_of_first_map', T,
     'env->road_elements = map->shared->road_elements;',
     'env->road_elements = tv->maps->maps[0].shared->road_elements;', None),
    ('grid_map_of_first_map', T,
     'env->grid_map = map->shared->grid_map;', 'env->grid_map = tv->maps->maps[0].shared->grid_map;', None),
    # ---- the road lists on demand (sim/fast_map.h SimNeighborCell) ------------------------------------------------
    ('road_lists_of_first_map', T, 'te->neighbor_cells = map->neighbor_cells;',
     'te->neighbor_cells = tv->maps->maps[0].neighbor_cells;', None),
    ('switch_keeps_road_lists', T, '    vec->fast[0].neighbor_cells = map->neighbor_cells;\n', '', None),
    ('context_keeps_road_lists', T,
     '    fast->neighbor_cells = vec->tape->envs[env_idx].neighbor_cells;\n', '', None),
    ('road_list_without_lane_count', M,
     '    __atomic_store_n(&cell->lane_count, lane_count, __ATOMIC_RELAXED);\n', '', None),
    ('road_list_filled_before_counted', M, 'collect_neighbor_pool_indices(env, grid_idx, list, &lane_count);',
     'lane_count = 0, collect_neighbor_pool_indices(env, grid_idx, list, &lane_count);', None),
    ('road_list_replaced_by_second_thread', M, '    uint16_t *published = NULL;\n',
     '    uint16_t *published = __atomic_load_n(&cell->pool_indices, __ATOMIC_ACQUIRE);\n', None),
    ('edge_list_with_lane_length', O, 'edge_cursor.count = count - lane_count;', 'edge_cursor.count = count;', None),
    ('edge_list_from_the_start', O, 'edge_cursor.pool_indices = list + lane_count;', 'edge_cursor.pool_indices = list;',
     None),
    ('neighbor_offsets_of_first_map', T,
     'env->neighbor_offsets = map->shared->neighbor_offsets;',
     'env->neighbor_offsets = tv->maps->maps[0].shared->neighbor_offsets;',
     'the table is the spiral of cell offsets of the vision range (init_neighbor_offsets), which the road '
     'observation ranges of the config set: every map of a tape SimVecEnv has the same contents'),
    ('lane_graph_of_first_map', T,
     'env->lane_graph = map->shared->lane_graph;', 'env->lane_graph = tv->maps->maps[0].shared->lane_graph;', None),
    ('speed_limits_of_first_map', T,
     'env->lane_speed_limit_mps = map->lane_speed_limit_mps;',
     'env->lane_speed_limit_mps = tv->maps->maps[0].lane_speed_limit_mps;', None),
    ('switch_keeps_old_traffic', T, '    sim_tape_point_traffic(te, env);\n', '    (void) sim_tape_point_traffic;\n',
     None),
    ('traffic_states_of_first_control', T,
     '(int *) (uintptr_t) (base + from->states_offset)', '(int *) (uintptr_t) (base + table[0].states_offset)', None),
    ('controlled_lanes_of_first_control', T,
     '(int *) (uintptr_t) (base + from->controlled_offset)', '(int *) (uintptr_t) (base + table[0].controlled_offset)',
     'a control\'s lanes are read by the IDM controller only (sim/drive/idm.h), which no agent of a tape environment '
     'has'),
    ('stop_line_not_copied', T, '        memcpy(to->stop_line, from->stop_line, sizeof to->stop_line);\n', '', None),
    ('traffic_count_of_the_tape_before', T,
     '    env->num_traffic_elements = (int) tape->traffic_count;\n',
     '    if (env->num_traffic_elements == 0) { env->num_traffic_elements = (int) tape->traffic_count; }\n', None),
    ('scenario_id_not_copied', T,
     '    memcpy(env->scenario_id, sim_replay_store_scenario_id(tv->store, (int) scenario), '
     'sizeof env->scenario_id);\n', '', None),
    ('dataset_name_not_copied', T,
     '    memcpy(env->dataset_name, sim_replay_store_dataset(tv->store, (int) dataset)->name, '
     'sizeof env->dataset_name);\n', '    (void) dataset;\n',
     'nothing in the simulator reads Drive.dataset_name after the loader'),
    ('log_length_not_set', T, '    env->log_length = (int) tape->frame_count;\n', '',
     'nothing in the simulator reads Drive.log_length after the loader'),
    ('log_dt_is_the_step', T, 'env->log_dt = tape->log_dt;', 'env->log_dt = env->dt;', None),
    ('ego_type_is_vehicle', T, 'ego->type = tape->ego_type;', 'ego->type = VEHICLE;',
     'the store\'s check refuses a tape whose ego is not a vehicle (sim_replay_store_check_tape)'),
    ('ego_trajectory_size_one', T,
     'ego->trajectory_size = (int) tape->frame_count;', 'ego->trajectory_size = 1 + 0 * (int) tape->frame_count;',
     None),
    ('ego_log_arrays_shifted', T, 'ego->log_velocity_y = log + 5 * frames;', 'ego->log_velocity_y = log + 4 * frames;',
     None),
    ('route_one_lane_short', T,
     'ego->route_length = (int) tape->route_length;',
     'ego->route_length = (int) tape->route_length - (tape->route_length > 1 ? 1 : 0);', None),
    ('gt_goal_not_set', T, 'ego->gt_goal_x = tape->gt_goal[0];', 'ego->gt_goal_x = 0.0f * tape->gt_goal[0];',
     'read only for goals from the log (generate_new_goals_from_log), which sim_tape_check_config refuses'),
    ('ego_not_invalidated_at_the_switch', T,
     '    invalidate_agent(ego);\n    env->static_agent_count = 0;', '    env->static_agent_count = 0;',
     'set_start_position writes the ego\'s pose and motion before anything reads them (the ego is valid in every '
     'frame, which the store\'s check requires)'),
    ('collision_track_survives_the_switch', T,
     '    te->collision_track = SIM_REPLAY_NO_TRACK;\n    te->blameless_collision = 0;\n',
     '    te->blameless_collision = 0;\n',
     'the reset that follows every switch ends with sim_tape_note_collision_partner, which writes the track: the '
     'spare entry, the one case that keeps it, is only linked before a step'),
    ('init_seed_not_set', T, '    env->init_seed = seed;\n', '',
     'begin_episode_rng reads it only for an unseeded stream or with exact episode seeds; the switch seeds the '
     'stream in the line after it, and a tape environment has no exact episode seeds'),
    ('no_seed_stream_draw_at_switch', T,
     '    rng_seed(&env->seed_stream_rng, seed);\n    begin_episode_rng(env);\n',
     '    rng_seed(&env->seed_stream_rng, seed);\n', None),
    ('no_init_draws', T,
     'if (env->first_reset_pending && env->stagger_first_episode && !env->eval_mode) {\n        sim_tape_init_draws',
     'if (0) {\n        sim_tape_init_draws', None),
    ('init_draws_without_removed_track', T,
     '= tape->removed_track != SIM_REPLAY_NO_TRACK && te->track_types[tape->removed_track] != UNKNOWN ? 1u : 0u;',
     '= 0u;', None),

    # ---- the reset --------------------------------------------------------------------------------------------------
    ('reset_does_not_clear_autoreset', T, '    env->autoreset_pending = 0;\n', '', None),
    ('every_episode_staggered', T, '        env->first_reset_pending = 0;\n', '', None),
    ('stagger_ignored', T,
     'env->episode_end_timestep -= rng_below(&env->rng_state, offset_range + 1);',
     '(void) rng_below(&env->rng_state, offset_range + 1);', None),
    ('no_episode_seed_draw_at_reset', T,
     '    begin_episode_rng(env);\n    /* sample_zone_speed_limits', '    /* sample_zone_speed_limits', None),
    ('no_partner_reward_draws_at_reset', T,
     '    sim_tape_burn_reward_draws(env, te->tape->reset_draw_count);\n'
     '    sim_tape_enter_frame(vec, env_idx, 0, 0);',
     '    sim_tape_enter_frame(vec, env_idx, 0, 0);', None),
    ('reset_phase_is_before_step', T,
     'const SimTapePhase phase = !stepping ? SIM_TAPE_AT_RESET : lean',
     'const SimTapePhase phase = !stepping ? SIM_TAPE_BEFORE_STEP : lean',
     'in frame 0 no agent has stood for a step (a block that says so is refused), and the two phases differ in the '
     'seconds of such agents only'),
    ('reset_phase_is_stepped', T,
     'const SimTapePhase phase = !stepping ? SIM_TAPE_AT_RESET : lean',
     'const SimTapePhase phase = !stepping ? SIM_TAPE_STEPPED : lean', None),
    ('reset_keeps_the_old_log', T, '        env->logs[x] = (Log) {0};\n', '', None),
    ('no_erratic_flags_at_reset', T, '        sample_erratic_flags(env, agent);\n', '',
     'with partner_blindness_prob and phantom_braking_prob 0, which sim_tape_check_config demands, it draws '
     'nothing and writes the zeros the ego has'),
    ('no_dynamics_from_log_at_reset', T,
     '        if (agent->sim_valid == 1) {\n            init_dynamics_state_from_log(env, agent);\n        }\n', '',
     None),
    ('no_goal_restore_at_reset', T, '        restore_goal_reached_at_reset(agent, &env->logs[x]);\n', '', None),
    ('no_masks_at_reset', T, '    update_rollout_masks(env);\n    compute_observations(env);\n',
     '    compute_observations(env);\n', None),
    ('no_observation_at_reset', T, '    update_rollout_masks(env);\n    compute_observations(env);\n',
     '    update_rollout_masks(env);\n', None),
    ('reset_step_keeps_the_old_reward', T,
     '        memset(env->rewards, 0, env->active_agent_count * sizeof(float));\n        memset(env->terminals',
     '        memset(env->terminals', None),
    ('reset_step_keeps_the_old_row', T,
     '        memset(env->truncations, 0, env->active_agent_count * sizeof(unsigned char));\n'
     '        sim_tape_reset_one(vec, env_idx, 0);',
     '        sim_tape_reset_one(vec, env_idx, 0);', None),

    # ---- the replayed agents of a frame: what an entry is as an Agent (sim/tape_frame.h) --------------------------
    ('num_agents_without_partners', T,
     '    env->num_agents = env->active_agent_count + (int) view->count;\n    if (lean) {',
     '    env->num_agents = env->active_agent_count;\n    if (lean) {', None),
    ('partner_id_is_slot', V, 'agent->id = frame->track[j];', 'agent->id = (int) j;', None),
    ('partner_type_is_vehicle', V,
     'agent->type = frame->track_types[frame->track[j]];', 'agent->type = VEHICLE;', None),
    ('partner_z_zero', V, 'agent->sim_z = frame->z[j];', 'agent->sim_z = 0.0f * frame->z[j];', None),
    ('partner_heading_zero', V,
     'agent->sim_heading = frame->heading[j];', 'agent->sim_heading = 0.0f * frame->heading[j];', None),
    ('partner_sin_zero', V,
     'agent->sin_heading = frame->sin_heading[j];', 'agent->sin_heading = 0.0f * frame->sin_heading[j];', None),
    ('partner_velocity_swapped', V,
     'agent->sim_vx = frame->vx[j];', 'agent->sim_vx = frame->vy[j] + 0.0f * frame->vx[j];', None),
    ('partner_vy_zero', V, 'agent->sim_vy = frame->vy[j];', 'agent->sim_vy = 0.0f * frame->vy[j];', None),
    ('partner_speed_keeps_sign', V,
     'agent->sim_speed = fabsf(frame->speed_signed[j]);', 'agent->sim_speed = frame->speed_signed[j];', None),
    ('partner_signed_speed_loses_sign', V,
     'agent->sim_speed_signed = frame->speed_signed[j];',
     'agent->sim_speed_signed = fabsf(frame->speed_signed[j]);', None),
    ('partner_width_from_length', V,
     'agent->sim_width = frame->width[j];', 'agent->sim_width = frame->length[j] + 0.0f * frame->width[j];', None),
    ('partner_height_from_width', V,
     'agent->sim_height = frame->height[j];', 'agent->sim_height = frame->width[j] + 0.0f * frame->height[j];',
     None),
    ('partner_radius_from_length', V,
     'agent->radius = frame->radius[j];', 'agent->radius = frame->length[j] + 0.0f * frame->radius[j];', None),
    ('new_partner_previous_pose_zero', V,
     '        agent->prev_x = frame->x[j];\n', '        agent->prev_x = 0.0f * frame->x[j];\n', None),
    ('previous_pose_is_own_pose', V,
     'agent->prev_x = frame->before_x[from];', 'agent->prev_x = frame->x[j] + 0.0f * frame->before_x[from];', None),
    ('previous_heading_is_own_heading', V,
     'agent->prev_cos_heading = frame->before_cos[from];',
     'agent->prev_cos_heading = frame->cos_heading[j] + 0.0f * frame->before_cos[from];', None),
    ('seconds_stopped_not_one_step_back', V,
     'const float before = frame->seconds[stopped > 0 ? stopped - 1 : stopped];',
     'const float before = frame->seconds[stopped];', None),
    ('stepped_seconds_without_the_step', V, '? before + frame->dt : 0.0f;', '? before : 0.0f;', None),
    ('frame_dt_zero', T, 'tv->frame.dt = any->dt;', 'tv->frame.dt = 0.0f * any->dt;', None),
    ('frame_entries_shifted', T,
     'tv->frame.entries = tv->agents + env_count;', 'tv->frame.entries = tv->agents + env_count + 1;', None),
    ('frame_first_entry_shifted', T,
     'tv->frame.first_entry = env_count;', 'tv->frame.first_entry = env_count + 1;', None),

    # ---- when a step is lean, and what a lean frame hands to the fast paths (sim/replay_tape.h) -------------------
    ('lean_despite_place_all', T,
     'const int lean = !tv->place_all_partners && sim_fast_env_for(env) == fast',
     'const int lean = sim_fast_env_for(env) == fast', None),
    ('lean_with_the_reference_functions', T,
     '!tv->place_all_partners && sim_fast_env_for(env) == fast && fast->map != NULL',
     '!tv->place_all_partners && fast->map != NULL', None),
    ('lean_without_a_side_table', T,
     'sim_fast_env_for(env) == fast && fast->map != NULL\n', 'sim_fast_env_for(env) == fast\n',
     'a map is without its side table only when building it failed for lack of memory (without AVX-512 there is no '
     'fast context either, and the condition before this one says no)'),
    ('lean_with_evaluation_metrics', T, '\n        && !env->compute_eval_metrics;', ';',
     'compute_agent_ttc, the one function of the evaluation metrics that reads every agent, writes only the ego\'s '
     'metrics_array[TTC_IDX] and [DISTANCE_TO_COLLISION_IDX], and nothing reads those in a tape environment '
     '(sim_cosim_agent_metrics is not for a tape SimVecEnv); the condition keeps them the reference\'s'),
    ('lean_phase_is_before_step', T,
     '!stepping ? SIM_TAPE_AT_RESET : lean ? SIM_TAPE_STEPPED : SIM_TAPE_BEFORE_STEP;',
     '!stepping ? SIM_TAPE_AT_RESET : SIM_TAPE_BEFORE_STEP;', None),
    ('placed_phase_is_stepped', T,
     '!stepping ? SIM_TAPE_AT_RESET : lean ? SIM_TAPE_STEPPED : SIM_TAPE_BEFORE_STEP;',
     '!stepping ? SIM_TAPE_AT_RESET : SIM_TAPE_STEPPED;', None),
    ('lean_frame_not_handed_over', T, '        fast->tape_frame = view;\n        return;\n', '        return;\n',
     None),
    ('placed_frame_keeps_a_lean_view', T,
     '    fast->tape_frame = NULL;\n    for (uint32_t j = 0; j < view->count; j++) {',
     '    for (uint32_t j = 0; j < view->count; j++) {',
     'sim_tape_leave_frame cleared it after the reset or step before; the line is there for a SimVecEnv whose '
     'frames are lean on one map and not on another'),
    ('frame_not_left_after_a_step', T, '    c_step(env);\n    sim_tape_leave_frame(vec);\n', '    c_step(env);\n',
     'the next reset or step enters its own frame, which sets or clears the context\'s view, before anything reads '
     'it; the line keeps a view from outliving the turn it describes'),
    ('traffic_lists_of_the_first_sub_environment', T,
     '        view->traffic = &te->traffic_lists;\n', '        view->traffic = &tv->envs[0].traffic_lists;\n',
     None),
    ('traffic_scan_of_the_first_sub_environment', T,
     '        view->tc_mid_x = te->scan_mid_x;\n', '        view->tc_mid_x = tv->envs[0].scan_mid_x;\n', None),
    ('scenario_lists_of_the_scenario_before', T,
     '    sim_take_traffic_snapshot(env, &te->traffic_lists, 1);\n',
     '    if (!te->traffic_lists.ready) {\n        sim_take_traffic_snapshot(env, &te->traffic_lists, 1);\n    }\n',
     None),
    ('traffic_scan_of_a_scenario_before', T,
     '        te->scan_capacity = scan_capacity;\n    }\n'
     '    sim_traffic_control_scan_arrays(env, te->scan_mid_x, te->scan_mid_y, te->scan_mid_z, te->scan_considered,\n'
     '                                    (int) te->scan_capacity);\n',
     '        te->scan_capacity = scan_capacity;\n'
     '        sim_traffic_control_scan_arrays(env, te->scan_mid_x, te->scan_mid_y, te->scan_mid_z,\n'
     '                                        te->scan_considered, (int) te->scan_capacity);\n    }\n', None),
    ('lean_row_divisor_doubled', T,
     '    sim_partner_row_divisors(any, tv->partner_row_divisors, tv->partner_row_capped, value_capacity);\n',
     '    sim_partner_row_divisors(any, tv->partner_row_divisors, tv->partner_row_capped, value_capacity);\n'
     '    tv->partner_row_divisors[0] *= 2.0f;\n', None),
    ('lean_rows_without_the_seconds_cap', T,
     '    sim_partner_row_divisors(any, tv->partner_row_divisors, tv->partner_row_capped, value_capacity);\n',
     '    sim_partner_row_divisors(any, tv->partner_row_divisors, tv->partner_row_capped, value_capacity);\n'
     '    tv->partner_row_capped[0] = 0;\n',
     'the cap is fminf(1.0f, seconds_stopped / MAX_STOPPED_SECONDS) of the nearest partner, and a replayed agent has '
     'stood at most as long as its tape has steps (66 of 0.3 s, 19.8 s: the stores are packed from logs of 20 s), '
     'below MAX_STOPPED_SECONDS (60 s), so no store of such logs gives a row the cap changes; it keeps longer logs '
     'the reference\'s'),
    ('lean_coef_bound_doubled', T,
     '    sim_reward_coef_bounds_arrays(any, tv->coef_lo, tv->coef_denom, SIM_COEF_CAPACITY);\n',
     '    sim_reward_coef_bounds_arrays(any, tv->coef_lo, tv->coef_denom, SIM_COEF_CAPACITY);\n'
     '    tv->coef_denom[0] *= 2.0f;\n', None),

    # ---- the lean step in the fast paths (sim/fast_step.h, sim/fast_observations.h) --------------------------------
    ('lean_collision_check_not_used', F,
     '    if (fast != NULL && fast->tape_frame != NULL) {\n'
     '        return collision_check_tape_avx512(env, agent_idx, fast);\n    }\n',
     '    (void) collision_check_tape_avx512;\n', None),
    ('lean_collision_without_the_other_radius', F,
     '__m512 threshold = _mm512_add_ps(ego_radius, _mm512_loadu_ps(frame->radius + j));',
     '__m512 threshold = ego_radius;', None),
    ('lean_collision_without_the_other_displacement', F,
     '        threshold = _mm512_add_ps(threshold, _mm512_loadu_ps(frame->disp + j));\n', '', None),
    ('lean_collision_y_from_x', F,
     '__m512 ddy = _mm512_sub_ps(_mm512_loadu_ps(frame->y + j), ego_y);',
     '__m512 ddy = _mm512_sub_ps(_mm512_loadu_ps(frame->x + j), ego_y);', None),
    ('lean_collision_reads_the_padding', F,
     'unsigned int candidates = (unsigned int) (in_frame & valid & near);',
     'unsigned int candidates = (unsigned int) (valid & near);\n        (void) in_frame;', None),
    ('lean_collision_box_test_without_the_displacement', F,
     'if (!check_moving_obb_collision(agent, other, ego_disp, frame->disp[entry])) {',
     'if (!check_moving_obb_collision(agent, other, ego_disp, 0.0f * frame->disp[entry])) {', None),
    ('lean_collision_reports_the_first_entry', F,
     'int other_idx = frame->first_entry + (int) entry;', 'int other_idx = frame->first_entry + 0 * (int) entry;',
     None),
    ('lean_at_fault_without_the_flag', F,
     'if (!fast->at_fault_collisions_only || is_at_fault_collision(env, agent_idx, other_idx)) {',
     'if (1 || is_at_fault_collision(env, agent_idx, other_idx)) {', None),
    ('lean_at_fault_judgement_inverted', F,
     'if (!fast->at_fault_collisions_only || is_at_fault_collision(env, agent_idx, other_idx)) {',
     'if (!fast->at_fault_collisions_only || !is_at_fault_collision(env, agent_idx, other_idx)) {', None),
    ('lean_first_overlap_decides', F,
     '            overlapped = 1;\n', '            overlapped = 1;\n            candidates = 0;\n'
     '            j = frame->count;\n', None),
    ('lean_blameless_does_not_end_the_episode', F,
     '    if (overlapped) {\n        sim_end_episode_blameless(env, fast);\n    }\n', '    (void) overlapped;\n',
     None),
    ('lean_ego_seconds_stopped_not_counted', F,
     '            Agent *agent = &env->agents[env->active_agent_indices[i]];\n'
     '            if (agent->sim_speed < AGENT_STOPPED_SPEED_THRESHOLD) {\n'
     '                agent->seconds_stopped += env->dt;\n',
     '            Agent *agent = &env->agents[env->active_agent_indices[i]];\n'
     '            if (agent->sim_speed < AGENT_STOPPED_SPEED_THRESHOLD) {\n'
     '                agent->seconds_stopped += 0.0f * env->dt;\n', None),
    ('lean_ego_seconds_stopped_not_cleared', F,
     '            } else {\n                agent->seconds_stopped = 0.0f;\n            }\n        }\n    } else {\n'
     '        // every agent, not only policy ones',
     '            }\n        }\n    } else {\n        // every agent, not only policy ones', None),
    ('scenario_lists_hold_the_lights_red_at_the_switch', F,
     '            && (red_any_state || sim_traffic_light_is_red(env, tc))) {',
     '            && (red_any_state < 0 || sim_traffic_light_is_red(env, tc))) {', None),
    ('scenario_lists_flag_lost', F,
     'traffic->red_any_state = red_any_state; /* here', 'traffic->red_any_state = 0 * red_any_state; /* here', None),
    ('scenario_lists_every_light_red', F,
     'if (traffic->red_any_state && !sim_traffic_light_is_red(env, tc)) {',
     'if (0 && traffic->red_any_state && !sim_traffic_light_is_red(env, tc)) {', None),
    ('lean_observation_without_the_frame', O,
     'compute_observations_avx512(env, fast->map, fast->neighbor_cells, half_rows, fast->tape_frame);',
     'compute_observations_avx512(env, fast->map, fast->neighbor_cells, half_rows, NULL);', None),
    ('lean_scan_one_agent_short', O,
     'partner_scan = (SimPartnerScan) {(int) tape->count, tape->x, tape->y, tape->z, NULL, NULL, tape};',
     'partner_scan = (SimPartnerScan) {(int) tape->count - (tape->count > 0 ? 1 : 0), tape->x, tape->y, tape->z,\n'
     '                                         NULL, NULL, tape};', None),
    ('lean_scan_z_from_y', O,
     'partner_scan = (SimPartnerScan) {(int) tape->count, tape->x, tape->y, tape->z, NULL, NULL, tape};',
     'partner_scan = (SimPartnerScan) {(int) tape->count, tape->x, tape->y, tape->y, NULL, NULL, tape};', None),
    ('lean_rows_of_the_scan_position', O,
     'frame_rows[j] = sim_tape_frame_partner_row(scan->tape, (uint32_t) nearby_position[j]);',
     'frame_rows[j] = sim_tape_frame_partner_row(scan->tape, (uint32_t) j + 0u * (uint32_t) nearby_position[j]);',
     None),
    ('lean_row_x_from_y', O,
     'return (SimPartnerRow) {frame->x[j], frame->y[j], frame->vx[j],',
     'return (SimPartnerRow) {frame->y[j], frame->y[j], frame->vx[j],', None),
    ('lean_row_velocity_swapped', O,
     'frame->vx[j], frame->vy[j], frame->cos_heading[j],', 'frame->vy[j], frame->vx[j], frame->cos_heading[j],',
     None),
    ('lean_row_sin_from_cos', O,
     '                            frame->sin_heading[j], frame->length[j], frame->width[j], frame->speed_signed[j],',
     '                            frame->cos_heading[j], frame->length[j], frame->width[j], frame->speed_signed[j],',
     None),
    ('lean_row_width_from_length', O,
     'frame->sin_heading[j], frame->length[j], frame->width[j], frame->speed_signed[j],',
     'frame->sin_heading[j], frame->length[j], frame->length[j], frame->speed_signed[j],', None),
    ('lean_row_speed_loses_sign', O,
     'frame->sin_heading[j], frame->length[j], frame->width[j], frame->speed_signed[j],',
     'frame->sin_heading[j], frame->length[j], frame->width[j], fabsf(frame->speed_signed[j]),', None),
    ('lean_row_without_seconds_stopped', O,
     '                            sim_tape_frame_seconds_stopped(frame, j)};',
     '                            0.0f * sim_tape_frame_seconds_stopped(frame, j)};', None),
    ('lean_traffic_scan_x_from_y', O,
     'const float *tc_mid_x = tape != NULL ? tape->tc_mid_x : own_tc_mid_x;',
     'const float *tc_mid_x = tape != NULL ? tape->tc_mid_y : own_tc_mid_x;', None),
    ('lean_traffic_scan_considers_none', O,
     'const int *tc_considered = tape != NULL ? tape->tc_considered : own_tc_considered;',
     'const int *tc_considered = tape != NULL ? (const int *) tape->tc_mid_z + 0 * tape->tc_considered[0]\n'
     '                                            : own_tc_considered;', None),

    # ---- the step and the ego's collision partner -------------------------------------------------------------------
    ('steps_not_counted', T, '    tv->stats.steps++;\n', '', None),
    ('partner_steps_not_counted', T,
     'tv->stats.partner_steps += te->partner_count;', 'tv->stats.partner_steps += 1;', None),
    ('collision_partner_forgotten', T, LINK, LINK + '    ego->first_collision_partner_idx = -1;\n', None),
    ('collision_partner_not_linked', T, LINK, '    (void) sim_tape_link_collision_partner;\n', None),
    ('lean_steps_not_counted', T, '    tv->stats.lean_steps += (uint64_t) te->lean;\n', '', None),
    ('collision_partner_entry_without_type', T,
     '    tv->agents[tv->env_count + (int) entry].type = te->track_types[te->collision_track];\n',
     '    tv->agents[tv->env_count + (int) entry].type = 0;\n', None),

    # ---- at_fault_collisions_only ---------------------------------------------------------------------------------
    ('at_fault_without_the_flag', F,
     'context->env == env && context->at_fault_collisions_only) {', 'context->env == env) {', None),
    ('at_fault_judgement_inverted', F,
     'while (hit != -1 && !is_at_fault_collision(env, agent_idx, hit)) {',
     'while (hit != -1 && is_at_fault_collision(env, agent_idx, hit)) {', None),
    ('first_hit_decides', F,
     '        hit = collision_check_reference(env, agent_idx);\n    }\n    if (hidden == 0) {',
     '        hit = -1;\n    }\n    if (hidden == 0) {', None),
    ('hidden_agents_not_restored', F,
     '            env->agents[index].sim_valid = 1;\n', '            (void) index;\n', None),
    ('blameless_does_not_end_the_episode', F,
     '    env->episode_end_timestep = env->timestep > 0 ? env->timestep : 1;\n    context->blameless_collision = 1;\n',
     '    (void) env;\n    context->blameless_collision = 1;\n', None),
    ('placed_blameless_does_not_end_the_episode', F,
     '    if (hit == -1) {\n        sim_end_episode_blameless(env, context);\n    }\n', '    (void) context;\n', None),
    ('blameless_at_reset_ends_at_once', F,
     'env->episode_end_timestep = env->timestep > 0 ? env->timestep : 1;',
     'env->episode_end_timestep = env->timestep;', None),
    ('blameless_not_reported', F, '    context->blameless_collision = 1;\n', '    (void) context;\n', None),
    ('stale_blameless_flag', T, '        context->blameless_collision = 0;\n', '', None),
    ('blameless_counted_per_step', T, '        if (!te->blameless_collision) {\n', '        if (1) {\n', None),
    # ---- retire_at_route_end, truncate_at_route_end and next_scenario_at_route_end ------------------------------------
    ('route_end_options_at_a_reset', F,
     'context->env != env || agent->metrics_array[REACHED_GOAL_IDX] == 0.0f) {', 'context->env != env) {', None),
    ('last_goal_before_the_route_end_removes', F, '        env->goal_radius = -1.0f;\n', '', None),
    ('goal_radius_not_restored', F, '        env->goal_radius = goal_radius;\n', '        (void) goal_radius;\n', None),
    ('route_end_removal_not_counted', F, '    if (!placed) {\n        context->route_end = 1;\n    }\n', '', None),
    ('route_end_truncation_pays_the_goal', F,
     '                restore_goal_reached_at_reset(agent, &env->logs[i]);\n', '', None),
    ('paid_goal_taken_back', F, '            if (!context->next_scenario_at_route_end) {\n', '            if (1) {\n', None),
    ('route_end_does_not_truncate', F, '            env->episode_end_timestep = env->timestep;\n', '', None),
    ('route_end_truncation_not_counted', F, '            context->route_end = 1;\n', '            (void) context;\n', None),
    ('stale_route_end_flag', T, '        vec->fast[0].route_end = 0;\n', '', None),
    ('truncation_option_ignored', T,
     '    vec->fast[0].truncate_at_route_end = options != NULL && options->truncate_at_route_end != 0;\n', '', None),
    ('next_scenario_option_ignored', T, '        vec->fast[0].next_scenario_at_route_end = 1;\n', '', None),
    ('next_scenario_option_alone_does_not_truncate', T, '        vec->fast[0].truncate_at_route_end = 1;\n', '', None),
    ('paid_ego_waits_for_the_next_step', T, '            sim_tape_reset_one(vec, env_idx, 1);\n', '', None),
    ('paid_ego_goes_on_from_a_dead_start', T, '            sim_tape_reset_one(vec, env_idx, 1);\n',
     '            sim_tape_reset_one(vec, env_idx, 0);\n', None),
    ('unpaid_ego_goes_on_too', T, '        if (vec->fast[0].next_scenario_at_route_end) {\n', '        if (1) {\n', None),
    # ---- valid_starts_only -------------------------------------------------------------------------------------------
    ('valid_starts_never_asked_for', T, '(tv->valid_starts_only || valid_start) && !tv->envs[env_idx].has_next;',
     'valid_start && !tv->envs[env_idx].has_next;', None),
    ('named_scenario_drawn_again', T, '(tv->valid_starts_only || valid_start) && !tv->envs[env_idx].has_next;',
     'tv->valid_starts_only || valid_start;', None),
    ('stopped_start_is_valid', T, 'return !ego->stopped && !ego->removed', 'return !ego->removed', None),
    ('removed_start_is_valid', T, 'return !ego->stopped && !ego->removed', 'return !ego->stopped', None),
    ('excused_start_is_valid', T, ' && !vec->fast[0].blameless_collision\n', '\n', None),
    ('start_beside_the_edge_is_valid', T, '&& !check_spawn_offroad(vec->envs[env_idx], ego, 0.0f);',
     '&& vec->envs[env_idx] != NULL;', None),
    ('rejected_start_counted_as_episode', T, '        tv->stats.episodes--;\n', '', None),
    ('rejected_start_not_counted', T, '        tv->stats.rejected_starts++;\n', '', None),
    ('rejected_start_s_excuse_kept', T, '        vec->fast[0].blameless_collision = 0;\n', '', None),
    ('second_draw_not_staggered', T, '        env->first_reset_pending = first_reset_pending;',
     '        (void) first_reset_pending;', None),
]


def toolchain_environment():
    cmake_dirs = sorted(glob.glob(os.path.join(ROOT, 'toolchain', 'cmake-*', 'bin')))
    if not cmake_dirs:
        sys.exit('no toolchain/cmake-*/bin in the checkout (tools/setup_toolchain.sh)')
    environment = dict(os.environ)
    environment['PATH'] = cmake_dirs[-1] + os.pathsep + environment['PATH']
    return environment


def locked(command, environment):
    """Runs a shell command in the copy while holding the checkout's build lock; (ok, the output's tail)."""
    result = subprocess.run(['tools/with_build_lock.sh', 'bash', '-c', f'cd "$0" && {command}', COPY], cwd=ROOT,
                            env=environment, capture_output=True, text=True)
    return result.returncode == 0, (result.stdout + result.stderr)[-1500:]


def run_test():
    """('passed' | what went wrong, the failed test cases)."""
    try:
        result = subprocess.run([TEST], cwd=COPY, capture_output=True, text=True, errors='replace',
                                timeout=TIME_LIMIT_S)
    except subprocess.TimeoutExpired:
        return f'did not end in {TIME_LIMIT_S} s', []
    lines = (result.stdout + result.stderr).splitlines()
    failed = [line[7:] for line in lines if line.startswith('[FAIL] ')]
    summary = next((line for line in reversed(lines) if re.match(r'\d+ test cases, \d+ failed', line)), None)
    if summary is None:
        return f'crashed (status {result.returncode})', failed
    if re.match(r'\d+ test cases, 0 failed', summary):
        return 'passed', []
    return summary, failed


def main():
    parser = argparse.ArgumentParser(description='Mutation checks of the tape environment (see the file comment).')
    parser.add_argument('names', nargs='*', help='the mutations to run (default: all)')
    parser.add_argument('--jobs', type=int, default=6, help='build jobs (default 6)')
    parser.add_argument('--list', action='store_true', help='print the mutations and exit')
    arguments = parser.parse_args()
    by_name = {entry[0]: entry for entry in MUTATIONS}
    if len(by_name) != len(MUTATIONS):
        sys.exit('two mutations share a name')
    if arguments.list:
        for name, path, _, _, reason in MUTATIONS:
            print(f'{name}  ({path}){"  equivalent: " + reason if reason else ""}')
        return 0
    unknown = [name for name in arguments.names if name not in by_name]
    if unknown:
        sys.exit(f'unknown mutations: {", ".join(unknown)} (--list prints them)')
    names = arguments.names or [entry[0] for entry in MUTATIONS]

    environment = toolchain_environment()
    os.makedirs(COPY, exist_ok=True)
    # by content and without the checkout's times (the file comment says why)
    copied = subprocess.run(['rsync', '-a', '--no-times', '--checksum', '--delete', '--exclude', '/build',
                             '--exclude', '/toolchain', '--exclude', '/experiments', '--exclude', '/.git',
                             '--exclude', '/.wandb_key',
                             ROOT + '/', COPY + '/'])
    if copied.returncode != 0:
        print('the copy of the checkout failed', flush=True)
        return 2
    link = os.path.join(COPY, 'toolchain')
    if not os.path.islink(link):
        os.symlink(os.path.join(ROOT, 'toolchain'), link)
    build = f'cmake --build --preset release -j {arguments.jobs} --target test_replay_tape 2>&1'
    if not os.path.exists(os.path.join(COPY, 'build', 'release', 'build.ninja')):
        print('configuring the copy (first use)', flush=True)
        ok, output = locked('cmake --preset release 2>&1', environment)
        if not ok:
            print(f'the copy does not configure:\n{output}', flush=True)
            return 2
    ok, output = locked(build, environment)
    if not ok:
        print(f'the unmutated copy does not build:\n{output}', flush=True)
        return 2
    state, failed = run_test()
    if state != 'passed':
        print(f'the unmutated test fails in the copy: {state}; {", ".join(failed)}', flush=True)
        return 2
    print(f'the unmutated test passes; {len(names)} mutations', flush=True)

    counts = {'caught': 0, 'equivalent': 0, 'unexpected': 0}
    for name in names:
        _, relative_path, old, new, reason = by_name[name]
        path = os.path.join(COPY, relative_path)
        with open(path) as file:
            original = file.read()
        if original.count(old) != 1:
            counts['unexpected'] += 1
            print(f'{name}: NOT APPLIED, its text occurs {original.count(old)} times in {relative_path}', flush=True)
            continue
        with open(path, 'w') as file:
            file.write(original.replace(old, new))
        try:
            ok, output = locked(build, environment)
            if not ok:
                counts['unexpected'] += 1
                print(f'{name}: BUILD FAILED\n{output[-800:]}', flush=True)
                continue
            state, failed = run_test()
        finally:
            # the restored file is newer than the mutated object, so the next build compiles it again (the next
            # run's too: its copy leaves a file with the checkout's content alone)
            with open(path, 'w') as file:
                file.write(original)
        detail = state + ('; ' + ', '.join(failed) if failed else '')
        if state == 'passed' and reason:
            counts['equivalent'] += 1
            print(f'{name}: survived, as an equivalent does ({reason})', flush=True)
        elif state == 'passed':
            counts['unexpected'] += 1
            print(f'{name}: SURVIVED', flush=True)
        elif reason:
            counts['unexpected'] += 1
            print(f'{name}: CAUGHT, but listed as equivalent ({reason}): {detail}', flush=True)
        else:
            counts['caught'] += 1
            print(f'{name}: caught: {detail}', flush=True)
    print(f'{len(names)} mutations: {counts["caught"]} caught, {counts["equivalent"]} equivalent and survived, '
          f'{counts["unexpected"]} to look at', flush=True)
    return 0 if counts['unexpected'] == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
