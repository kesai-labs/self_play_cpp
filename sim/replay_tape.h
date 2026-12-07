/* Tape environments of log-replay training (not in the reference; README.md section 12, src/replay/README.md;
 * sim_api.h sim_tape_maps_* and sim_vec_env_*tape*).
 *
 * A tape environment is a sub-environment with one policy-controlled vehicle, the ego, in which every other agent
 * replays a logged scenario: the reference's replay mode with control_sdc_only, without its loader. The scenario is a
 * tape of the scenario store (sim/replay_store_format.h), the map one of the store's maps, which stay loaded
 * (SimTapeMaps), and a reset points the sub-environment at another tape. What an episode shows is, bit for bit, the
 * first episode of a reference environment created on that scenario with the same seed
 * (tests/replay/test_replay_tape.cpp compares observations, rewards, terminals, truncations, masks and logs), with
 * one exception in rows that nothing trains on: the partner slots of a removed ego (below, "The one difference").
 *
 * Included by sim.c after what it uses (sim_fill_drive_config, sim_map_cache_config, struct SimVecEnv,
 * sim_fast_map_acquire, sim/tape_frame.h) and before the SimVecEnv functions, which hand a tape SimVecEnv's calls to
 * this file (SimVecEnv.tape). The co-simulation and viewer functions of sim_api.h are not for a tape SimVecEnv.
 *
 * How it works:
 *  - Every sub-environment has its own Drive, filled from the config as sim_init_drive fills one, without init():
 *    the map's geometry, the traffic controls and the ego's log and route are pointed at the store at every switch
 *    (sim_tape_switch), which also seeds the sub-environment as a new environment is seeded.
 *  - The agents of all sub-environments of one SimVecEnv are one array (SimTapeVec.agents): entry i is
 *    sub-environment i's ego and stays where it is; the entries behind the egos are the partners of the
 *    sub-environment that is being reset or stepped, entry j the j-th replayed agent of its frame's block, whose
 *    order is the reference's agent order without the agents that are not valid in the frame. Before a step the
 *    frame view is pointed at the next frame (sim_tape_enter_frame, sim/tape_frame.h), and the reference's own
 *    c_step (or its fast version) runs with no replayed agent left to move (expert_static_agent_count 0).
 *  - The lean step, which is how a training steps: the replayed agents are not copied into their entries at all.
 *    The fast paths read them from the frame's arrays through the thread's context (SimFastEnv.tape_frame): the
 *    pre-test of collision_check, the partner scan of the observation and the rows of the partners it keeps. An
 *    entry is filled (sim_tape_frame_agent) only for a replayed agent that passes the collision pre-test, for the
 *    reference's box test and what follows a hit. With 70 replayed agents in a frame that is 4 KB of the tape read
 *    per step in place of 57 KB of Agent structs written and read again, which did not fit the first-level cache
 *    (2026-12-04: a replay row cost 2.3 to 2.7 self-play rows, src/replay/README.md). The traffic controls are the
 *    same for a whole scenario, so what the fast step and the fast observation gather from them at every step is
 *    gathered at the switch (sim_tape_point_traffic), and what they compute from the config alone when the worker
 *    is created.
 *    A step is lean when the fast paths run for the sub-environment (sim_fast_env_for) with a side table of its
 *    map and the config does not ask for the evaluation metrics, whose compute_agent_ttc reads every agent. Else,
 *    and with SimTapeOptions.place_all_partners, every replayed agent of the frame is copied into its entry before
 *    the step, and the simulator's functions read them there.
 *  - A reset is c_reset's replay path, transcribed (sim_tape_reset): c_reset itself would recompute the map's speed
 *    limits, which here are one read-only array per map, and re-pose the replayed agents from logs they do not have.
 *  - A SimVecEnv is stepped by one thread, so its sub-environments share one fast-path context (SimVecEnv.fast[0])
 *    and with it the step's snapshots, which stay in the core's cache.
 *  - The road lists. With use_neighbor_cache 0, which is how a training runs (src/env/tape_worker.cpp
 *    tape_env_config), the maps are loaded without the reference's neighbour cache, and the fast observation takes an
 *    ego's list from its map's cells, where it is built at the first visit (sim/fast_map.h SimNeighborCell says why).
 *    Where the reference's functions run instead, they take their way without the cache, through a scratch list that
 *    the SimVecEnv's sub-environments share. With use_neighbor_cache 1 the maps are loaded with the cache. The
 *    observations are the same in all of these.
 *
 * Why the results are the reference's:
 *  1. An agent that is not valid in a frame is parked at INVALID_POSITION with sim_valid 0 (invalidate_agent). The
 *     reference's loops over all agents skip it: collision_check and its snapshot by sim_valid and the position, the
 *     observation's partner scan by its range test (the packer drops a scenario with a valid pose near
 *     INVALID_POSITION; the ego must be in the scene for this, see "The one difference"), compute_agent_ttc by the
 *     position. Their results depend on the order of the remaining agents, which is kept, and on agent indices only
 *     through the ego's first_collision_partner_idx (3).
 *  2. What a valid replayed agent holds at a frame is in the frame's block, computed by the reference's own functions
 *     when the store was packed (sim_replay_track_state), cosf and sinf included: sim_tape_maps_load refuses a store
 *     packed where they give other bits. seconds_stopped is c_step's own sum: the partners are placed with the value
 *     of the step before, and c_step adds dt or clears it as it does for every agent.
 *  3. first_collision_partner_idx is an index into the agents, and a partner's entry changes from frame to frame.
 *     The sub-environment keeps the partner's track and points the index at the track's entry of the current frame
 *     before each step, or at a spare entry when the track is not in the frame, and gives that entry the track's
 *     type (the type is all the reference reads through the index: the pedestrian-collision log of
 *     compute_rewards).
 *  6. The lean step. What reads a replayed agent in a step or reset with the fast paths and without the evaluation
 *     metrics: the collision snapshot and collision_check with its box test, is_at_fault_collision for the agent
 *     collision_check returned, compute_rewards (the type behind first_collision_partner_idx), the observation's
 *     partner scan and rows, and c_step's update of every agent's seconds_stopped, which only the rows read. Each
 *     has its lean form: collision_check_tape_avx512 (sim/fast_step.h) runs the pre-test on the frame's arrays and
 *     fills the entry of an agent that passes it, so the box test, the at-fault rule and the index it returns see
 *     the Agent the copy would have made; the type is set as (3) says; the scan reads the frame's positions and the
 *     rows take their fields from the frame, seconds_stopped as c_step's update leaves it
 *     (sim_tape_frame_seconds_stopped). The ego is the only policy agent, so leaving it out of both scans is the
 *     reference's skipping of the agent itself. The traffic lists and the observation's arrays hold what the
 *     per-step versions compute, by the same functions.
 *  4. The random streams: a switch seeds as my_reseed and init do, so the first reset draws the second episode seed
 *     of the stream, as a new environment's does. set_start_position draws reward coefficients for the ego and then
 *     for every typed replayed agent that is valid at frame 0; the tape's header has their number and the reset
 *     makes the draws (sim_tape_burn_reward_draws). The stagger of a sub-environment's very first episode is drawn
 *     from the state init leaves, so the first switch also makes init's draws (sim_tape_init_draws).
 *  5. A new environment's init leaves nothing else that its first reset does not overwrite: c_reset re-poses the
 *     ego from its log and resets its metrics, state, coefficients, dynamics and goals.
 *
 * The one difference: an ego that comes to the end of its route is removed (generate_new_goals_from_route retires it
 * once less than goal_radius of the route is left) and is parked at INVALID_POSITION itself. There the reference's
 * partner scan finds the replayed agents that are not in the frame, parked at the same position, and its
 * observation lists up to obs_slots_partners_n of them as partners at distance zero. A tape environment has only the
 * agents of the frame: the row of a removed ego lists no partner (zeros in the partner slots and in their count).
 * Nothing trains on such a row: it has mask 0, which keeps it out of the loss and makes the transition into it a
 * terminal one for the advantages (src/gpu/kernels/ppo.cu advantages_kernel), and every step of a removed ego has a
 * terminal, so the row is never a truncation's bootstrap either (rollout step: truncation && !terminal). The test
 * holds both to it (compare_row) and compares everything else in those rows.
 *
 * Assumptions about sim/drive (re-check them whenever it changes; the tests fail when they break):
 *   - c_reset's replay path (drive.h, from `env->autoreset_pending = 0` to its end, without the timestep == 0
 *     shortcut and without sample_zone_speed_limits) is what sim_tape_reset transcribes, and init's draws from
 *     rng_state are what sim_tape_init_draws makes (begin_episode_rng, remove_bad_trajectories' and init's
 *     set_start_position, generate_new_goals_from_route).
 *   - c_step reads replayed agents only through env->agents and the two index lists, and moves them only through
 *     expert_static_agent_indices; with the fast paths and without the evaluation metrics it reads them only where
 *     "Why the results are the reference's" (6) lists (drive.h: collision_check, is_at_fault_collision,
 *     compute_rewards_gigaflow and compute_rewards_carl, write_partner_obs, c_step; is_shared_policy_collision
 *     reads a replayed agent's first_collision_partner_idx, which is the entry's own -1).
 *   - Nothing in a step or reset of replay mode writes the ego's log or route, the traffic controls, the road
 *     elements or lane_speed_limit_mps (they are the store's read-only mapping and the maps' shared data).
 *   - sample_zone_speed_limits without randomization depends on the map only.
 */

/* ---- The store's maps, resident ---------------------------------------------------------------------------- */

typedef struct SimTapeMap {
    char *path;                   /* <map folder>/<file>: the map cache's key, and Drive.map_name of its tapes */
    struct SharedMapData *shared; /* the map cache's entry; sim_tape_maps_load holds one reference to it */
    const SimFastMap *fast;       /* the fast paths' side table (one user held), or NULL when it cannot be built */
    float *lane_speed_limit_mps;  /* [road elements]: sample_zone_speed_limits without randomization */
    /* [neighbor_cell_count], one per grid cell: the road lists on demand (sim/fast_map.h), the one part of a map that
     * the tape SimVecEnvs write. NULL with use_neighbor_cache. */
    SimNeighborCell *neighbor_cells;
    int neighbor_cell_count;
} SimTapeMap;

struct SimTapeMaps {
    const SimReplayStore *store;
    Drive cache_config; /* the config keys the cached geometry depends on (sim_map_cache_config) */
    int count;
    SimTapeMap *maps;
    int max_grid_entities; /* the largest GridMap.total_entities of the maps */
    int users;             /* tape SimVecEnvs alive (atomic) */
};

/* The checks of a config for tape environments: the reference's own, the mode this file transcribes, and what the
 * store was packed for. */
static int sim_tape_check_config(const SimEnvConfig *c, const SimReplayStoreHeader *header, char *error,
                                 size_t error_capacity) {
    if (sim_validate_env_config(c, error, error_capacity) != 0) {
        return -1;
    }
    if (c->simulation_mode != SIM_SIMULATION_MODE_REPLAY || c->control_mode != SIM_CONTROL_MODE_CONTROL_SDC_ONLY
        || c->sdc_controller != SIM_CONTROLLER_POLICY) {
        return sim_fail(error, error_capacity, "a tape environment needs simulation_mode replay, control_mode "
                                               "control_sdc_only and sdc_controller policy");
    }
    if (c->goal_source != SIM_GOAL_SOURCE_ROUTE) {
        return sim_fail(error, error_capacity, "a tape environment needs goal_source route");
    }
    if (c->init_step != 0) {
        return sim_fail(error, error_capacity, "a tape environment starts at frame 0: init_step must be 0, got %d",
                        c->init_step);
    }
    if (c->speed_limit_random_prob != 0.0) {
        return sim_fail(error, error_capacity, "a tape environment shares one map's speed limits among its "
                                               "sub-environments: speed_limit_random_prob must be 0");
    }
    if (c->partner_blindness_prob != 0.0 || c->phantom_braking_prob != 0.0 || c->scripted_pedestrian_ratio != 0.0) {
        return sim_fail(error, error_capacity, "a tape environment has one policy agent: partner_blindness_prob, "
                                               "phantom_braking_prob and scripted_pedestrian_ratio must be 0");
    }
    if (header->min_frame_count != header->max_frame_count
        || (int64_t) c->scenario_length + 1 != (int64_t) header->max_frame_count) {
        return sim_fail(error, error_capacity, "the store's tapes have %u to %u frames and are packed for episodes of "
                                               "one frame less; scenario_length is %d",
                        header->min_frame_count, header->max_frame_count, c->scenario_length);
    }
    return 0;
}

/* FNV-1a 64 and the size of a file (SimReplayStoreMap.file_hash, file_bytes). 0, or -1 when it cannot be read. */
static int sim_tape_file_hash(const char *path, uint64_t *hash_out, uint64_t *bytes_out) {
    FILE *file = fopen(path, "rb");
    if (file == NULL) {
        return -1;
    }
    uint64_t hash = UINT64_C(14695981039346656037);
    uint64_t bytes = 0;
    unsigned char buffer[1 << 16];
    size_t got;
    while ((got = fread(buffer, 1, sizeof buffer, file)) > 0) {
        for (size_t i = 0; i < got; i++) {
            hash ^= buffer[i];
            hash *= UINT64_C(1099511628211);
        }
        bytes += got;
    }
    int failed = ferror(file);
    fclose(file);
    if (failed) {
        return -1;
    }
    *hash_out = hash;
    *bytes_out = bytes;
    return 0;
}

/* The fields of a Drive that the map functions read (sim_fast_map_build, sample_zone_speed_limits), from a cache
 * entry. */
static void sim_tape_map_view(Drive *view, const struct SharedMapData *shared) {
    memset(view, 0, sizeof *view);
    view->road_elements = shared->road_elements;
    view->num_road_elements = shared->num_road_elements;
    view->grid_map = shared->grid_map;
    view->neighbor_offsets = shared->neighbor_offsets;
    view->lane_graph = shared->lane_graph;
}

/* Loads map `index` of the store into the map cache and fills maps->maps[index]. The caller holds
 * g_sim_map_cache_mutex. */
static int sim_tape_map_load(SimTapeMaps *maps, int index, const char *map_dir, char *error, size_t error_capacity) {
    const SimReplayStoreMap *entry = sim_replay_store_map(maps->store, index);
    SimTapeMap *map = &maps->maps[index];
    size_t path_bytes = strlen(map_dir) + 1 + strlen(entry->file) + 1;
    map->path = (char *) malloc(path_bytes);
    if (map->path == NULL) {
        return sim_fail(error, error_capacity, "out of memory for the path of map %s", entry->file);
    }
    snprintf(map->path, path_bytes, "%s/%s", map_dir, entry->file);
    uint64_t hash = 0;
    uint64_t bytes = 0;
    if (sim_tape_file_hash(map->path, &hash, &bytes) != 0) {
        return sim_fail(error, error_capacity, "the store's map %s cannot be read", map->path);
    }
    if (bytes != entry->file_bytes || hash != entry->file_hash) {
        return sim_fail(error, error_capacity, "%s is not the map file the store was packed with (size or hash "
                                               "differ)",
                        map->path);
    }
    const char *paths[1] = {map->path};
    if (preload_map_cache(&maps->cache_config, paths, 1) < 0) {
        return sim_fail(error, error_capacity, "the store's map %s cannot be loaded (reason on stderr)", map->path);
    }
    Drive probe = maps->cache_config;
    probe.map_name = map->path;
    map->shared = map_cache_lookup(&probe);
    if (map->shared == NULL) {
        release_preloaded_map_cache(&maps->cache_config, paths, 1);
        return sim_fail(error, error_capacity, "the map cache lost %s", map->path);
    }
    if ((uint32_t) map->shared->num_road_elements != entry->road_count) {
        return sim_fail(error, error_capacity, "%s has %d road elements, the store's table says %u", map->path,
                        map->shared->num_road_elements, entry->road_count);
    }
    const GridMap *grid = map->shared->grid_map;
    if (grid->total_entities > maps->max_grid_entities) {
        maps->max_grid_entities = grid->total_entities;
    }
    if (!maps->cache_config.use_neighbor_cache) {
        /* cache_neighbor_offsets' own limit */
        if (grid->total_entities > UINT16_MAX) {
            return sim_fail(error, error_capacity, "%s has %d road segments in its grid; the road lists hold 16-bit "
                                                   "indices",
                            map->path, grid->total_entities);
        }
        map->neighbor_cell_count = grid->grid_cols * grid->grid_rows;
        map->neighbor_cells = (SimNeighborCell *) calloc((size_t) map->neighbor_cell_count, sizeof(SimNeighborCell));
        if (map->neighbor_cells == NULL) {
            return sim_fail(error, error_capacity, "out of memory for the %d grid cells of map %s",
                            map->neighbor_cell_count, map->path);
        }
    }
    Drive view;
    sim_tape_map_view(&view, map->shared);
    map->fast = sim_fast_map_acquire(&view);
    map->lane_speed_limit_mps = (float *) malloc((size_t) map->shared->num_road_elements * sizeof(float));
    if (map->lane_speed_limit_mps == NULL) {
        return sim_fail(error, error_capacity, "out of memory for the speed limits of map %s", map->path);
    }
    /* init's sample_zone_speed_limits; with speed_limit_random_prob 0 it reads the road elements only */
    view.lane_speed_limit_mps = map->lane_speed_limit_mps;
    sample_zone_speed_limits(&view);
    return 0;
}

/* Frees what sim_tape_map_load took for one map (also after it failed halfway). The caller holds
 * g_sim_map_cache_mutex. */
static void sim_tape_map_unload(SimTapeMaps *maps, SimTapeMap *map) {
    sim_fast_map_release(map->fast);
    if (map->shared != NULL) {
        const char *paths[1] = {map->path};
        release_preloaded_map_cache(&maps->cache_config, paths, 1);
    }
    sim_neighbor_cells_free(map->neighbor_cells, map->neighbor_cell_count);
    free(map->lane_speed_limit_mps);
    free(map->path);
    memset(map, 0, sizeof *map);
}

int sim_tape_maps_release(SimTapeMaps *maps, char *error, size_t error_capacity) {
    if (maps == NULL) {
        return 0;
    }
    int users = __atomic_load_n(&maps->users, __ATOMIC_SEQ_CST);
    if (users != 0) {
        return sim_fail(error, error_capacity, "%d tape SimVecEnvs still use the maps", users);
    }
    pthread_mutex_lock(&g_sim_map_cache_mutex);
    for (int i = 0; i < maps->count; i++) {
        sim_tape_map_unload(maps, &maps->maps[i]);
    }
    pthread_mutex_unlock(&g_sim_map_cache_mutex);
    free(maps->maps);
    free(maps);
    return 0;
}

SimTapeMaps *sim_tape_maps_load(const SimEnvConfig *config, const SimReplayStore *store, const char *map_dir,
                                char *error, size_t error_capacity) {
    const SimReplayStoreHeader *header = sim_replay_store_header(store);
    if (sim_tape_check_config(config, header, error, error_capacity) != 0) {
        return NULL;
    }
    if (header->trig_fingerprint != sim_replay_trig_fingerprint()) {
        sim_fail(error, error_capacity, "the store was packed where cosf and sinf give other bits than here (pack "
                                        "where you train)");
        return NULL;
    }
    /* a step of the config must be a frame of every tape: the replayed agents move one frame per step */
    for (uint32_t i = 0; i < header->scenario_count; i++) {
        double log_dt = (double) sim_replay_store_tape(store, (int) i)->log_dt;
        if (!(fabs(log_dt - config->dt) <= 0.01 * config->dt)) {
            sim_fail(error, error_capacity, "scenario %u (%s) has %g s between two frames, the config steps %g s", i,
                     sim_replay_store_scenario_id(store, (int) i), log_dt, config->dt);
            return NULL;
        }
    }
    SimTapeMaps *maps = (SimTapeMaps *) calloc(1, sizeof(SimTapeMaps));
    SimTapeMap *entries = (SimTapeMap *) calloc(header->map_count, sizeof(SimTapeMap));
    if (maps == NULL || entries == NULL
        || sim_map_cache_config(config, 1, maps == NULL ? &(Drive) {0} : &maps->cache_config, error, error_capacity)
               != 0) {
        if (maps == NULL || entries == NULL) {
            sim_fail(error, error_capacity, "out of memory for %u maps", header->map_count);
        }
        free(maps);
        free(entries);
        return NULL;
    }
    maps->store = store;
    maps->maps = entries;
    pthread_mutex_lock(&g_sim_map_cache_mutex);
    int status = 0;
    for (uint32_t i = 0; i < header->map_count && status == 0; i++) {
        maps->count = (int) i + 1;
        status = sim_tape_map_load(maps, (int) i, map_dir, error, error_capacity);
    }
    pthread_mutex_unlock(&g_sim_map_cache_mutex);
    if (status != 0) {
        sim_tape_maps_release(maps, NULL, 0);
        return NULL;
    }
    return maps;
}

int sim_tape_maps_count(const SimTapeMaps *maps) {
    return maps->count;
}

/* ---- The sub-environments ---------------------------------------------------------------------------------- */

typedef struct SimTapeEnv {
    const SimReplayTapeHeader *tape;  /* the scenario being played; NULL before the first reset */
    const SimReplayTapeFrame *frames; /* the tape's frame table */
    const unsigned char *track_types; /* the tape's agent types by track */
    const uint16_t *partner_tracks;   /* the tracks of the frame the sub-environment is at: its block's */
    uint32_t partner_count;
    uint32_t frame;                   /* the frame the sub-environment is at */
    SimTapePhase phase;               /* of the replayed agents' seconds_stopped (sim/tape_frame.h) */
    int lean;                         /* the frame's replayed agents were not copied into their entries */
    uint32_t scenario;
    uint64_t seed;                    /* the seed the scenario was switched in with (Drive.init_seed) */
    uint32_t collision_track;         /* the ego's first collision partner of the episode, or SIM_REPLAY_NO_TRACK */
    int blameless_collision;          /* at_fault_collisions_only excused a collision in this episode */
    int has_next;                     /* sim_vec_env_tape_next: the next reset takes next_scenario and next_seed */
    uint32_t next_scenario;
    uint64_t next_seed;
    const SimFastMap *fast_map;       /* the tape's map's side table */
    SimNeighborCell *neighbor_cells;  /* the tape's map's road lists on demand, or NULL (SimTapeMap) */
    Rng scenario_rng;                 /* draws each episode's scenario and seed */
    TrafficControlElement *traffic;   /* [traffic_capacity]: the scenario's traffic controls, pointing into the tape */
    uint32_t traffic_capacity;
    /* The lean step: the scenario's traffic lights and stop signs as the fast step reads them
     * (sim_take_traffic_snapshot with red_any_state), and its traffic controls as the observation's scan does
     * (sim_traffic_control_scan_arrays; scan_capacity entries each, in one allocation). */
    SimTrafficSnapshot traffic_lists;
    float *scan_mid_x;
    float *scan_mid_y;
    float *scan_mid_z;
    int *scan_considered;
    uint32_t scan_capacity;
    Log log;                          /* Drive.logs: the ego's log of the episode */
} SimTapeEnv;

struct SimTapeVec {
    const SimReplayStore *store;
    SimTapeMaps *maps;
    int env_count;
    int partner_capacity;       /* the store's max_partner_count + 1: the partners of one frame and the spare entry */
    Agent *agents;              /* [env_count + partner_capacity]: the egos, then the partners of the sub-environment
                                   being reset or stepped */
    int *indices;               /* [env_count + partner_capacity]: 0, 1, 2, ...; the index lists point into it */
    float *seconds;             /* [max_frame_count + 1]: seconds_stopped after k stopped steps, dt added k times */
    /* Drive.obs_neighbor_scratch of every sub-environment without use_neighbor_cache, [the maps' max_grid_entities]:
     * what the reference's road observation fills and reads in one call. Else NULL. */
    GridMapEntity *neighbor_scratch;
    SimTapeFrame frame;         /* the frame of the sub-environment being reset or stepped (sim_tape_enter_frame) */
    int place_all_partners;     /* SimTapeOptions: no lean step */
    int ego_follows_log;        /* SimTapeOptions: the ego replays its log (measurements) */
    int valid_starts_only;      /* SimTapeOptions: a reset draws again while the ego's start is no valid one */
    /* The lean step: what the fast observation computes from the config alone (sim/fast_observations.h). */
    float *partner_row_divisors;  /* [sim_partner_value_capacity] */
    uint16_t *partner_row_capped; /* [sim_partner_value_capacity / 16] */
    float *coef_lo;               /* [SIM_COEF_CAPACITY] */
    float *coef_denom;            /* [SIM_COEF_CAPACITY] */
    Drive *drives;              /* [env_count]: SimVecEnv.envs[i] = &drives[i] */
    SimTapeEnv *envs;           /* [env_count] */
    uint32_t dataset_count;
    double *dataset_cumulative; /* [dataset_count]: the share of the draws up to and including each dataset */
    SimTapeStats stats;
};

/* The sub-environment's context for sim_enter: the SimVecEnv's one, pointed at it. */
static void sim_tape_point_context(const SimVecEnv *vec, int env_idx) {
    SimFastEnv *fast = &vec->fast[0];
    fast->env = vec->envs[env_idx];
    fast->map = vec->tape->envs[env_idx].fast_map;
    fast->neighbor_cells = vec->tape->envs[env_idx].neighbor_cells;
}

static int sim_tape_fast_maps_complete(const SimVecEnv *vec) {
    const SimTapeMaps *maps = vec->tape->maps;
    for (int i = 0; i < maps->count; i++) {
        if (maps->maps[i].fast == NULL) {
            return 0;
        }
    }
    return 1;
}

/* The scenario and the seed of a sub-environment's next episode: a dataset by weight, one of its scenarios, and the
 * seed a new environment on it is created with. */
static void sim_tape_draw(const SimTapeVec *tv, SimTapeEnv *te, uint32_t *scenario, uint64_t *seed) {
    double u = (double) (rng_next(&te->scenario_rng) >> 11) * 0x1.0p-53; /* [0, 1) */
    uint32_t dataset_idx = 0;
    while (dataset_idx + 1 < tv->dataset_count && u >= tv->dataset_cumulative[dataset_idx]) {
        dataset_idx++;
    }
    const SimReplayStoreDataset *dataset = sim_replay_store_dataset(tv->store, (int) dataset_idx);
    *scenario = dataset->first_scenario + (uint32_t) rng_below(&te->scenario_rng, (int) dataset->scenario_count);
    *seed = rng_next(&te->scenario_rng) >> 1; /* 63 bits, as every seed of the simulator */
}

/* generate_reward_coefs for `count` agents nobody reads: the draws set_start_position makes for the typed replayed
 * agents that are valid at frame 0 (it draws only with reward_randomization). */
static void sim_tape_burn_reward_draws(Drive *env, uint32_t count) {
    if (!env->reward_randomization) {
        return;
    }
    Agent unused;
    for (uint32_t i = 0; i < count; i++) {
        generate_reward_coefs(env, &unused);
    }
}

/* Sub-environment env_idx is at the tape's `frame` from here on: by a reset (stepping 0, frame 0) or by the step
 * that is about to run. Points the SimVecEnv's frame view at it and gives the simulator the frame's replayed agents:
 * lean, through the thread's context (the fast paths read the view), or as Agent structs in the entries behind the
 * egos, which every function can read. The file comment says when a step is lean. */
static void sim_tape_enter_frame(SimVecEnv *vec, int env_idx, uint32_t frame, int stepping) {
    SimTapeVec *tv = vec->tape;
    SimTapeEnv *te = &tv->envs[env_idx];
    Drive *env = vec->envs[env_idx];
    SimFastEnv *fast = &vec->fast[0];
    SimTapeFrame *view = &tv->frame;
    const int lean = !tv->place_all_partners && sim_fast_env_for(env) == fast && fast->map != NULL
        && !env->compute_eval_metrics;
    /* a copy made before a step still gets c_step's update of seconds_stopped; the lean step has no copy to update */
    const SimTapePhase phase = !stepping ? SIM_TAPE_AT_RESET : lean ? SIM_TAPE_STEPPED : SIM_TAPE_BEFORE_STEP;
    sim_tape_frame_point(view, te->tape, te->frames, te->track_types, frame, phase);
    if (view->count >= (uint32_t) tv->partner_capacity) {
        sim_tape_abort("scenario %u frame %u has %u partners, the store's header says at most %d", te->scenario, frame,
                       view->count, tv->partner_capacity - 1);
    }
    te->partner_count = view->count;
    te->partner_tracks = view->track;
    te->frame = frame;
    te->phase = phase;
    te->lean = lean;
    env->static_agent_count = (int) view->count;
    env->num_agents = env->active_agent_count + (int) view->count;
    if (lean) {
        view->traffic = &te->traffic_lists;
        view->tc_mid_x = te->scan_mid_x;
        view->tc_mid_y = te->scan_mid_y;
        view->tc_mid_z = te->scan_mid_z;
        view->tc_considered = te->scan_considered;
        fast->tape_frame = view;
        return;
    }
    fast->tape_frame = NULL;
    for (uint32_t j = 0; j < view->count; j++) {
        sim_tape_frame_agent(view, j, &view->entries[j]);
    }
}

/* The reset or step of a sub-environment is over: no later call into the simulator reads its frame. */
static void sim_tape_leave_frame(SimVecEnv *vec) {
    vec->fast[0].tape_frame = NULL;
}

/* Before a step: the ego's first_collision_partner_idx at the entry its partner has in the frame just entered, or at
 * the spare entry behind the frame's when the partner is not in it. The entry gets what the reference reads of that
 * agent through the index, its type: in a lean step nothing else has filled it. */
static void sim_tape_link_collision_partner(const SimTapeVec *tv, const SimTapeEnv *te, Agent *ego) {
    if (te->collision_track == SIM_REPLAY_NO_TRACK) {
        ego->first_collision_partner_idx = -1;
        return;
    }
    uint32_t entry = 0;
    while (entry < te->partner_count && te->partner_tracks[entry] != te->collision_track) {
        entry++;
    }
    tv->agents[tv->env_count + (int) entry].type = te->track_types[te->collision_track];
    ego->first_collision_partner_idx = tv->env_count + (int) entry;
}

/* After a step or reset: the track behind the ego's first_collision_partner_idx. */
static void sim_tape_note_collision_partner(const SimTapeVec *tv, SimTapeEnv *te, const Agent *ego) {
    int entry = ego->first_collision_partner_idx - tv->env_count;
    if (ego->first_collision_partner_idx < 0) {
        te->collision_track = SIM_REPLAY_NO_TRACK;
    } else if (entry >= 0 && (uint32_t) entry < te->partner_count) {
        te->collision_track = te->partner_tracks[entry];
    }
    /* else the spare entry: the track stays */
}

/* The scenario's traffic controls as load_traffic_record and load_traffic_phase_section leave them, with the states
 * and the controlled lanes in the tape. (Only the IDM controller reads a control's lanes, sim/drive/idm.h, and no
 * agent of a tape environment has it: they are pointed at because the reference's controls have them.) */
static void sim_tape_point_traffic(SimTapeEnv *te, Drive *env) {
    const SimReplayTapeHeader *tape = te->tape;
    const unsigned char *base = (const unsigned char *) tape;
    if (tape->traffic_count > te->traffic_capacity) {
        uint32_t capacity = (tape->traffic_count + 15u) / 16u * 16u;
        TrafficControlElement *grown
            = (TrafficControlElement *) realloc(te->traffic, (size_t) capacity * sizeof(TrafficControlElement));
        if (grown == NULL) {
            sim_tape_abort("out of memory for %u traffic controls", tape->traffic_count);
        }
        te->traffic = grown;
        te->traffic_capacity = capacity;
    }
    const SimReplayTapeTraffic *table = (const SimReplayTapeTraffic *) (base + tape->traffic_offset);
    for (uint32_t k = 0; k < tape->traffic_count; k++) {
        const SimReplayTapeTraffic *from = &table[k];
        TrafficControlElement *to = &te->traffic[k];
        to->type = from->type;
        to->state_size = (int) from->state_count;
        to->states = from->state_count > 0 ? (int *) (uintptr_t) (base + from->states_offset) : NULL;
        memcpy(to->stop_line, from->stop_line, sizeof to->stop_line);
        to->heading = from->heading;
        to->num_controlled_lanes = (int) from->controlled_count;
        to->controlled_lanes
            = from->controlled_count > 0 ? (int *) (uintptr_t) (base + from->controlled_offset) : NULL;
        to->junction_id = from->junction_id;
    }
    env->traffic_elements = te->traffic;
    env->num_traffic_elements = (int) tape->traffic_count;

    /* The lean step: what the fast step and the fast observation gather from the traffic controls at every step, here
     * once for the scenario, by their own functions. (Without room for the lists they stay not ready, and the
     * reference's functions run.) */
    sim_take_traffic_snapshot(env, &te->traffic_lists, 1);
    const uint32_t scan_capacity = sim_replay_padded(tape->traffic_count) + 16u;
    if (scan_capacity > te->scan_capacity) {
        free(te->scan_mid_x);
        te->scan_mid_x = (float *) sim_alloc_lines((size_t) scan_capacity * (3 * sizeof(float) + sizeof(int)));
        if (te->scan_mid_x == NULL) {
            sim_tape_abort("out of memory for %u traffic controls", tape->traffic_count);
        }
        te->scan_mid_y = te->scan_mid_x + scan_capacity;
        te->scan_mid_z = te->scan_mid_y + scan_capacity;
        te->scan_considered = (int *) (te->scan_mid_z + scan_capacity);
        te->scan_capacity = scan_capacity;
    }
    sim_traffic_control_scan_arrays(env, te->scan_mid_x, te->scan_mid_y, te->scan_mid_z, te->scan_considered,
                                    (int) te->scan_capacity);
}

/* What init draws from rng_state after its begin_episode_rng, in a replay environment with goals from the route: the
 * state the stagger of the first episode is drawn from (c_reset). The ego is the only agent in the lists. */
static void sim_tape_init_draws(Drive *env, const SimTapeEnv *te, Agent *ego) {
    const SimReplayTapeHeader *tape = te->tape;
    /* remove_bad_trajectories' set_start_position: the ego, then the typed replayed agents valid at frame 0, among
     * them the one it is about to take out of frame 0 */
    uint32_t removed_draws
        = tape->removed_track != SIM_REPLAY_NO_TRACK && te->track_types[tape->removed_track] != UNKNOWN ? 1u : 0u;
    set_start_position(env);
    sim_tape_burn_reward_draws(env, tape->reset_draw_count + removed_draws);
    /* init's own set_start_position, after the removal */
    set_start_position(env);
    sim_tape_burn_reward_draws(env, tape->reset_draw_count);
    generate_new_goals_from_route(env, ego);
}

/* Points sub-environment env_idx at its next scenario: the state a new environment on that scenario has when
 * sim_init_drive returns, as far as its first reset and episode read it. */
static void sim_tape_switch(SimVecEnv *vec, int env_idx) {
    SimTapeVec *tv = vec->tape;
    SimTapeEnv *te = &tv->envs[env_idx];
    Drive *env = vec->envs[env_idx];
    uint32_t scenario;
    uint64_t seed;
    if (te->has_next) {
        scenario = te->next_scenario;
        seed = te->next_seed;
        te->has_next = 0;
    } else {
        sim_tape_draw(tv, te, &scenario, &seed);
    }
    const SimReplayTapeHeader *tape = sim_replay_store_tape(tv->store, (int) scenario);
    const unsigned char *base = (const unsigned char *) tape;
    if (tape->scenario != scenario || tape->frame_count != (uint32_t) env->scenario_length + 1u
        || tape->map >= (uint32_t) tv->maps->count || tape->track_count < 1) {
        sim_tape_abort("scenario %u's tape is not its scenario (run spc_replay_pack check on the store)", scenario);
    }
    const SimTapeMap *map = &tv->maps->maps[tape->map];
    te->tape = tape;
    te->frames = (const SimReplayTapeFrame *) (base + tape->frames_offset);
    te->track_types = base + tape->track_types_offset;
    te->partner_tracks = NULL;
    te->partner_count = 0;
    te->scenario = scenario;
    te->seed = seed;
    te->collision_track = SIM_REPLAY_NO_TRACK;
    te->blameless_collision = 0;
    te->fast_map = map->fast;
    te->neighbor_cells = map->neighbor_cells;
    vec->fast[0].map = map->fast;
    vec->fast[0].neighbor_cells = map->neighbor_cells;
    tv->stats.episodes++;

    /* load_map_binary and init: the map, borrowed like a cache hit, and the scenario's own data */
    env->map_name = map->path;
    env->road_elements = map->shared->road_elements;
    env->num_road_elements = map->shared->num_road_elements;
    env->grid_map = map->shared->grid_map;
    env->neighbor_offsets = map->shared->neighbor_offsets;
    env->lane_graph = map->shared->lane_graph;
    env->lane_speed_limit_mps = map->lane_speed_limit_mps;
    sim_tape_point_traffic(te, env);
    memcpy(env->scenario_id, sim_replay_store_scenario_id(tv->store, (int) scenario), sizeof env->scenario_id);
    const uint32_t dataset = sim_replay_store_scenario(tv->store, (int) scenario)->dataset;
    memcpy(env->dataset_name, sim_replay_store_dataset(tv->store, (int) dataset)->name, sizeof env->dataset_name);
    env->log_length = (int) tape->frame_count;
    env->log_dt = tape->log_dt;

    /* agent 0 as load_agent_record and set_active_agents leave it: the logs and the route are the tape's. It is a
     * vehicle, valid in every frame (sim_replay_store_check_tape refuses a tape with another ego). */
    Agent *ego = &tv->agents[env_idx];
    const size_t frames = tape->frame_count;
    float *log = (float *) (uintptr_t) (base + tape->ego_log_offset);
    memset(ego, 0, sizeof *ego);
    ego->id = 0;
    ego->type = tape->ego_type;
    ego->trajectory_size = (int) tape->frame_count;
    ego->log_trajectory_x = log;
    ego->log_trajectory_y = log + frames;
    ego->log_trajectory_z = log + 2 * frames;
    ego->log_heading = log + 3 * frames;
    ego->log_velocity_x = log + 4 * frames;
    ego->log_velocity_y = log + 5 * frames;
    ego->log_length = log + 6 * frames;
    ego->log_width = log + 7 * frames;
    ego->log_height = log + 8 * frames;
    ego->log_valid = (int *) (log + SIM_REPLAY_EGO_FLOAT_ARRAYS * frames);
    ego->route_length = (int) tape->route_length;
    ego->route = (int *) (uintptr_t) (base + tape->route_offset);
    ego->gt_goal_x = tape->gt_goal[0];
    ego->gt_goal_y = tape->gt_goal[1];
    ego->gt_goal_z = tape->gt_goal[2];
    ego->mark_as_expert = tape->ego_mark_as_expert;
    ego->active_agent = 1;
    /* ego_follows_log: c_step moves an active agent with the replay controller by its log (move_expert) and scores it
     * as any active agent, as the reference does for an ego with sdc_controller replay */
    ego->controller = tv->ego_follows_log ? CONTROLLER_REPLAY : env->sdc_controller;
    invalidate_agent(ego);
    env->static_agent_count = 0;
    env->num_agents = env->active_agent_count;

    /* my_reseed with the scenario's seed, then init's begin_episode_rng: the reset draws the stream's second seed */
    env->init_seed = seed;
    rng_seed(&env->seed_stream_rng, seed);
    begin_episode_rng(env);
    if (env->first_reset_pending && env->stagger_first_episode && !env->eval_mode) {
        sim_tape_init_draws(env, te, ego);
    }
}

/* c_reset in replay mode for a sub-environment that was just switched (see the file comment). */
static void sim_tape_reset(SimVecEnv *vec, int env_idx) {
    SimTapeVec *tv = vec->tape;
    SimTapeEnv *te = &tv->envs[env_idx];
    Drive *env = vec->envs[env_idx];
    env->autoreset_pending = 0;
    env->episode_end_timestep = env->scenario_length;
    if (env->first_reset_pending) {
        env->first_reset_pending = 0;
        // first episode after creation ends early so sub-envs do not run their episodes in lockstep
        if (env->stagger_first_episode && !env->eval_mode) {
            int offset_range = env->scenario_length - env->init_step - env->init_step_min_horizon;
            env->episode_end_timestep -= rng_below(&env->rng_state, offset_range + 1);
        }
    }
    env->timestep = env->init_step;

    begin_episode_rng(env);
    /* sample_zone_speed_limits: the map's limits are in place (sim_tape_map_load) */

    /* set_start_position: the ego, then the reference's draws for the replayed agents, then the agents themselves */
    env->static_agent_count = 0;
    env->num_agents = env->active_agent_count;
    set_start_position(env);
    sim_tape_burn_reward_draws(env, te->tape->reset_draw_count);
    sim_tape_enter_frame(vec, env_idx, 0, 0);
    for (int x = 0; x < env->active_agent_count; x++) {
        env->logs[x] = (Log) {0};
        int agent_idx = env->active_agent_indices[x];
        Agent *agent = &env->agents[agent_idx];

        reset_agent_metrics(env, agent_idx);
        reset_agent_state(agent);
        sample_erratic_flags(env, agent);
        generate_reward_coefs(env, agent);
        if (agent->sim_valid == 1) {
            init_dynamics_state_from_log(env, agent);
        }

        if (env->goal_source == GOAL_SOURCE_GT || env->goal_source == GOAL_SOURCE_GT_MAP) {
            generate_new_goals_from_log(env, agent);
        } else {
            generate_new_goals_from_route(env, agent);
        }
        compute_metrics(env, agent_idx, x);
        restore_goal_reached_at_reset(agent, &env->logs[x]);
    }
    update_rollout_masks(env);
    compute_observations(env);
    sim_tape_note_collision_partner(tv, te, &tv->agents[env_idx]);
}

/* at_fault_collisions_only: collision_check (sim/fast_step.h) says when it excused a collision. */
static void sim_tape_count_blameless(SimVecEnv *vec, SimTapeEnv *te) {
    SimFastEnv *context = &vec->fast[0];
    if (context->blameless_collision) {
        context->blameless_collision = 0;
        if (!te->blameless_collision) {
            te->blameless_collision = 1;
            vec->tape->stats.blameless_collisions++;
        }
    }
}

/* valid_starts_only, right after a reset: the ego starts alive and on the road. A log starts where the recorded car
 * was, by the map's road edges sometimes off the road: a car parked at the kerb whose box reaches a few centimetres
 * over it. The reference tests the logged vehicles it gives to a policy (replay_spawn_fit_for_control) but not the ego
 * of control_sdc_only. Not valid is
 *   - a start that ends the episode: the reset's compute_metrics stopped the ego (off the road, inside another agent;
 *     its first row has mask 0 and the next step is its last), excused a collision (at_fault_collisions_only, which
 *     ends the episode with its first step), or generate_new_goals_from_route removed it (its route is used up);
 *   - a box that crosses a road edge once it is SPAWN_OFFROAD_SCALE_FACTOR larger: spawn_agent's test in a training.
 *     Nearer to an edge the pose noise (env.pose_noise_xy_m, 2.5 cm a step) puts the ego off the road by itself.
 * spawn_agent's other tests (1.5 m to every other agent, no red or yellow stop line under the footprint) are not asked
 * for: logged cars stand closer than that in a queue, and at the line. */
static int sim_tape_start_is_valid(const SimVecEnv *vec, int env_idx) {
    Agent *ego = &vec->tape->agents[env_idx];
    return !ego->stopped && !ego->removed && !vec->fast[0].blameless_collision
        && !check_spawn_offroad(vec->envs[env_idx], ego, 0.0f);
}

/* Draws in a row without a valid start after which a reset gives up: in the nuPlan train split and in NuRec's train
 * scenes it needs a second draw for a few resets in a hundred. */
#define SIM_TAPE_MAX_START_DRAWS 1000

/* sim_vec_env_reset_one for a tape sub-environment, between sim_enter and sim_leave: another scenario, then its
 * reset. valid_start: a scenario that is drawn has a valid start, also without valid_starts_only. */
static void sim_tape_reset_one(SimVecEnv *vec, int env_idx, int valid_start) {
    SimTapeVec *tv = vec->tape;
    Drive *env = vec->envs[env_idx];
    const int draw_again = (tv->valid_starts_only || valid_start) && !tv->envs[env_idx].has_next;
    const int first_reset_pending = env->first_reset_pending;
    sim_tape_switch(vec, env_idx);
    sim_tape_reset(vec, env_idx);
    for (int draws = 1; draw_again && !sim_tape_start_is_valid(vec, env_idx); draws++) {
        if (draws == SIM_TAPE_MAX_START_DRAWS) {
            sim_tape_abort("%d scenarios drawn in a row start off the road, in another agent or at their route's end "
                           "(the last one: scenario %u)",
                           draws, tv->envs[env_idx].scenario);
        }
        tv->stats.episodes--;
        tv->stats.rejected_starts++;
        vec->fast[0].blameless_collision = 0;
        env->first_reset_pending = first_reset_pending; /* the first episode played is the staggered one */
        sim_tape_switch(vec, env_idx);
        sim_tape_reset(vec, env_idx);
    }
    sim_tape_leave_frame(vec);
    sim_tape_count_blameless(vec, &tv->envs[env_idx]);
}

/* Prefetches for the sub-environments that sim_vec_env_step steps after the current one. A sub-environment's step
 * reads what no other sub-environment of the worker reads: its Drive, its ego, the block of its next frame (new
 * memory at every step: a worker's sub-environments walk through 5 MB of tape per pass) and the road lists of its
 * ego's grid cell. A self-play sub-environment spreads those over its many agents, and the fast observation
 * prefetches the road lists from one agent to the next (sim_prefetch_road_lists); a tape sub-environment has one
 * agent, so the same is done here from one sub-environment to the next, in three stages, each of which reads only
 * what the stage before fetched:
 *   3 ahead: the sub-environment's own structs;
 *   2 ahead: its next frame's entry of the tape's frame table, and the entry of its grid cell's road lists;
 *   1 ahead: the block's arrays that the collision pre-test, the partner scan and the partner rows read (the first
 *            twelve float arrays and stopped_steps, sim/replay_store_format.h), the scenario's traffic arrays, and
 *            the heads of the cell's road lists.
 * The cell is the one the ego is in before its move, which is the cell of its next observation unless it crosses
 * into another. A prefetch changes no value; a sub-environment that is about to be reset gets none. */
static inline void sim_tape_prefetch_lines(const void *start, size_t bytes) {
    for (size_t offset = 0; offset < bytes; offset += 64) {
        __builtin_prefetch((const char *) start + offset);
    }
}

static void sim_tape_prefetch_ahead(const SimVecEnv *vec, int env_idx) {
    const SimTapeVec *tv = vec->tape;
    if (env_idx + 3 < vec->env_count) {
        sim_tape_prefetch_lines(&tv->drives[env_idx + 3], sizeof(Drive));
        sim_tape_prefetch_lines(&tv->agents[env_idx + 3], sizeof(Agent));
        sim_tape_prefetch_lines(&tv->envs[env_idx + 3], sizeof(SimTapeEnv));
    }
    if (env_idx + 2 < vec->env_count) {
        const Drive *env = &tv->drives[env_idx + 2];
        const SimTapeEnv *te = &tv->envs[env_idx + 2];
        if (te->tape != NULL && !env->autoreset_pending && env->timestep >= 0
            && (uint32_t) env->timestep + 1u < te->tape->frame_count) {
            __builtin_prefetch(&te->frames[env->timestep + 1]);
            sim_prefetch_road_lists(env, te->neighbor_cells, &tv->agents[env_idx + 2], 0);
        }
    }
    if (env_idx + 1 < vec->env_count) {
        const Drive *env = &tv->drives[env_idx + 1];
        const SimTapeEnv *te = &tv->envs[env_idx + 1];
        if (te->tape != NULL && !env->autoreset_pending && env->timestep >= 0
            && (uint32_t) env->timestep + 1u < te->tape->frame_count) {
            const SimReplayTapeFrame *frame = &te->frames[env->timestep + 1];
            if (frame->count > 0) {
                const void *block = (const unsigned char *) te->tape + frame->block_offset;
                const size_t array_bytes = (size_t) sim_replay_padded(frame->count) * sizeof(float);
                _Static_assert(SIM_REPLAY_WIDTH == 11 && SIM_REPLAY_HEIGHT == 12 && SIM_REPLAY_HEADING == 13,
                               "the arrays a lean step reads of every frame are the block's first twelve");
                sim_tape_prefetch_lines(block, 12 * array_bytes);
                sim_tape_prefetch_lines(sim_replay_block_indices(block, frame->count, SIM_REPLAY_STOPPED_STEPS),
                                        array_bytes / 2);
            }
            sim_tape_prefetch_lines(te->scan_mid_x, (size_t) te->scan_capacity * (3 * sizeof(float) + sizeof(int)));
            sim_prefetch_road_lists(env, te->neighbor_cells, &tv->agents[env_idx + 1], 1);
        }
    }
}

/* sim_vec_env_step_one for a tape sub-environment, between sim_enter and sim_leave. */
static void sim_tape_step_one(SimVecEnv *vec, int env_idx) {
    SimTapeVec *tv = vec->tape;
    SimTapeEnv *te = &tv->envs[env_idx];
    Drive *env = vec->envs[env_idx];
    if (te->tape == NULL) {
        sim_tape_abort("sub-environment %d is stepped before its first reset", env_idx);
    }
    sim_tape_prefetch_ahead(vec, env_idx);
    if (env->autoreset_pending) {
        /* c_step's first statements, then the reset it would run: here on another scenario */
        memset(env->rewards, 0, env->active_agent_count * sizeof(float));
        memset(env->terminals, 0, env->active_agent_count * sizeof(unsigned char));
        memset(env->truncations, 0, env->active_agent_count * sizeof(unsigned char));
        sim_tape_reset_one(vec, env_idx, 0);
        return;
    }
    uint32_t next = (uint32_t) (env->timestep + 1);
    if (env->timestep < 0 || next >= te->tape->frame_count) {
        sim_tape_abort("sub-environment %d steps to frame %u of a tape with %u", env_idx, next,
                       te->tape->frame_count);
    }
    Agent *ego = &tv->agents[env_idx];
    /* the replayed agents' move_expert, then the reference's step for the ego */
    sim_tape_enter_frame(vec, env_idx, next, 1);
    sim_tape_link_collision_partner(tv, te, ego);
    tv->stats.steps++;
    tv->stats.partner_steps += te->partner_count;
    tv->stats.lean_steps += (uint64_t) te->lean;
    c_step(env);
    sim_tape_leave_frame(vec);
    sim_tape_note_collision_partner(tv, te, ego);
    sim_tape_count_blameless(vec, te);
    if (vec->fast[0].route_end) {
        vec->fast[0].route_end = 0;
        tv->stats.route_ends++;
        if (vec->fast[0].next_scenario_at_route_end) {
            /* The ego goes on in another scenario at once: the reward and the truncation stay the step's, the row and
             * its mask are the new episode's first. The critic's value of that row is what the trainer adds to the
             * reward, so the start has to be one the ego can drive from. */
            sim_tape_reset_one(vec, env_idx, 1);
        }
    }
}

/* sim_test_agent_state: agent 0 is the sub-environment's ego, agent k >= 1 entry k - 1 of the frame it is at. The
 * entries are this sub-environment's only until another one of the SimVecEnv is reset or stepped; after a lean step
 * or reset the entry is filled here, from the sub-environment's own frame, as a step fills the entry of an agent it
 * reads as one. */
static const Agent *sim_tape_test_agent(const SimVecEnv *vec, int env_idx, int agent_idx) {
    const SimTapeVec *tv = vec->tape;
    const SimTapeEnv *te = &tv->envs[env_idx];
    if (agent_idx <= 0) {
        return &tv->agents[env_idx];
    }
    if ((uint32_t) agent_idx > te->partner_count) {
        sim_tape_abort("sub-environment %d has %u partners in its frame, agent %d was asked for", env_idx,
                       te->partner_count, agent_idx);
    }
    Agent *entry = &tv->agents[tv->env_count + agent_idx - 1];
    if (te->lean) {
        SimTapeFrame view = tv->frame; /* the worker's part of the view; the frame's part is pointed next */
        sim_tape_frame_point(&view, te->tape, te->frames, te->track_types, te->frame, te->phase);
        sim_tape_frame_agent(&view, (uint32_t) agent_idx - 1, entry);
    }
    return entry;
}

/* sim_vec_env_reseed: the generators that draw the scenarios; a scenario brings its own seed for the simulator. */
static void sim_tape_reseed(SimVecEnv *vec, const uint64_t *seeds) {
    for (int i = 0; i < vec->env_count; i++) {
        rng_seed(&vec->tape->envs[i].scenario_rng, seeds[i]);
    }
}

/* Frees a tape SimVecEnv's own memory (sim_vec_env_destroy; also a half-built one). */
static void sim_tape_destroy(SimVecEnv *vec) {
    SimTapeVec *tv = vec->tape;
    if (tv != NULL) {
        if (tv->envs != NULL) {
            for (int i = 0; i < tv->env_count; i++) {
                free(tv->envs[i].traffic);
                sim_traffic_snapshot_free(&tv->envs[i].traffic_lists);
                free(tv->envs[i].scan_mid_x);
            }
        }
        if (tv->maps != NULL) {
            __atomic_sub_fetch(&tv->maps->users, 1, __ATOMIC_SEQ_CST);
        }
        free(tv->agents);
        free(tv->indices);
        free(tv->seconds);
        free(tv->neighbor_scratch);
        free(tv->partner_row_divisors);
        free(tv->partner_row_capped);
        free(tv->coef_lo);
        free(tv->coef_denom);
        free(tv->drives);
        free(tv->envs);
        free(tv->dataset_cumulative);
        free(tv);
    }
    if (vec->fast != NULL) {
        sim_fast_env_free_scratch(&vec->fast[0]);
    }
    free(vec->envs);
    free(vec->fast);
    free(vec->first_rows);
    free(vec);
}

/* The draw's shares of the datasets from the caller's weights (NULL: every scenario is as likely as any other). */
static int sim_tape_dataset_shares(SimTapeVec *tv, const double *weights, char *error, size_t error_capacity) {
    const SimReplayStoreHeader *header = sim_replay_store_header(tv->store);
    tv->dataset_count = header->dataset_count;
    tv->dataset_cumulative = (double *) calloc(header->dataset_count, sizeof(double));
    if (tv->dataset_cumulative == NULL) {
        return sim_fail(error, error_capacity, "out of memory for %u datasets", header->dataset_count);
    }
    double total = 0.0;
    for (uint32_t d = 0; d < header->dataset_count; d++) {
        double weight = weights != NULL ? weights[d]
                                        : (double) sim_replay_store_dataset(tv->store, (int) d)->scenario_count;
        if (!isfinite(weight) || weight < 0.0) {
            return sim_fail(error, error_capacity, "the weight of dataset %u (%s) is %g; it must be finite and >= 0",
                            d, sim_replay_store_dataset(tv->store, (int) d)->name, weight);
        }
        total += weight;
        tv->dataset_cumulative[d] = total;
    }
    if (!(total > 0.0) || !isfinite(total)) {
        return sim_fail(error, error_capacity, "the datasets' weights sum to %g; one must be above 0", total);
    }
    /* shares; from the last dataset with a weight on they are 1, so a draw below 1 never lands behind it */
    for (uint32_t d = 0; d < header->dataset_count; d++) {
        tv->dataset_cumulative[d] = tv->dataset_cumulative[d] >= total ? 1.0 : tv->dataset_cumulative[d] / total;
    }
    return 0;
}

SimVecEnv *sim_vec_env_create_tape(const SimEnvConfig *config, const SimReplayStore *store, SimTapeMaps *maps,
                                   const SimTapeOptions *options, int env_count, const uint64_t *env_seeds,
                                   SimAgentBuffers buffers, char *error, size_t error_capacity) {
    const SimReplayStoreHeader *header = sim_replay_store_header(store);
    if (maps->store != store) {
        sim_fail(error, error_capacity, "the maps were loaded for another store");
        return NULL;
    }
    if (sim_tape_check_config(config, header, error, error_capacity) != 0) {
        return NULL;
    }
    Drive cache_config;
    if (sim_map_cache_config(config, 1, &cache_config, error, error_capacity) != 0) {
        return NULL;
    }
    const Drive *loaded = &maps->cache_config;
    if (cache_config.use_neighbor_cache != loaded->use_neighbor_cache) {
        sim_fail(error, error_capacity, "the maps were loaded with use_neighbor_cache %d, this config has %d",
                 loaded->use_neighbor_cache, cache_config.use_neighbor_cache);
        return NULL;
    }
    /* the keys of the cached geometry */
    if (cache_config.obs_lane_stride != loaded->obs_lane_stride
        || cache_config.obs_boundary_stride != loaded->obs_boundary_stride
        || cache_config.obs_stride_merge_segments != loaded->obs_stride_merge_segments
        || cache_config.obs_range_road_front_m != loaded->obs_range_road_front_m
        || cache_config.obs_range_road_behind_m != loaded->obs_range_road_behind_m
        || cache_config.obs_range_road_side_m != loaded->obs_range_road_side_m) {
        sim_fail(error, error_capacity, "the maps were loaded with other road observation ranges or strides than "
                                        "this config has");
        return NULL;
    }
    if (env_count <= 0 || env_count != config->num_agents) {
        sim_fail(error, error_capacity, "a tape worker has one sub-environment per row: %d sub-environments for "
                                        "num_agents %d",
                 env_count, config->num_agents);
        return NULL;
    }
    SimObservationLayout layout;
    sim_observation_layout(config, &layout);
    SimVecEnv *vec = (SimVecEnv *) calloc(1, sizeof(SimVecEnv));
    SimTapeVec *tv = (SimTapeVec *) calloc(1, sizeof(SimTapeVec));
    if (vec == NULL || tv == NULL) {
        free(vec);
        free(tv);
        sim_fail(error, error_capacity, "out of memory for a tape worker");
        return NULL;
    }
    vec->tape = tv;
    tv->store = store;
    tv->env_count = env_count;
    tv->partner_capacity = (int) header->max_partner_count + 1;
    const size_t agent_count = (size_t) env_count + (size_t) tv->partner_capacity;
    vec->envs = (Drive **) calloc((size_t) env_count, sizeof(Drive *));
    vec->fast = (SimFastEnv *) calloc(1, sizeof(SimFastEnv));
    vec->first_rows = (int *) calloc((size_t) env_count, sizeof(int));
    vec->row_floats = layout.row_float_count;
    tv->agents = (Agent *) calloc(agent_count, sizeof(Agent));
    tv->indices = (int *) malloc(agent_count * sizeof(int));
    tv->seconds = (float *) malloc(((size_t) header->max_frame_count + 1) * sizeof(float));
    tv->drives = (Drive *) calloc((size_t) env_count, sizeof(Drive));
    tv->envs = (SimTapeEnv *) calloc((size_t) env_count, sizeof(SimTapeEnv));
    if (!config->use_neighbor_cache) {
        tv->neighbor_scratch = (GridMapEntity *) malloc(((size_t) maps->max_grid_entities + 1) * sizeof(GridMapEntity));
    }
    if (vec->envs == NULL || vec->fast == NULL || vec->first_rows == NULL || tv->agents == NULL || tv->indices == NULL
        || tv->seconds == NULL || tv->drives == NULL || tv->envs == NULL
        || (!config->use_neighbor_cache && tv->neighbor_scratch == NULL)) {
        sim_tape_destroy(vec);
        sim_fail(error, error_capacity, "out of memory for %d tape sub-environments", env_count);
        return NULL;
    }
    if (sim_tape_dataset_shares(tv, options != NULL ? options->dataset_weights : NULL, error, error_capacity) != 0) {
        sim_tape_destroy(vec);
        return NULL;
    }
    vec->fast[0].at_fault_collisions_only = options != NULL && options->at_fault_collisions_only != 0;
    vec->fast[0].retire_at_route_end = options != NULL && options->retire_at_route_end != 0;
    vec->fast[0].truncate_at_route_end = options != NULL && options->truncate_at_route_end != 0;
    if (options != NULL && options->next_scenario_at_route_end != 0) {
        vec->fast[0].next_scenario_at_route_end = 1;
        vec->fast[0].truncate_at_route_end = 1;
    }
    tv->place_all_partners = options != NULL && options->place_all_partners != 0;
    tv->ego_follows_log = options != NULL && options->ego_follows_log != 0;
    tv->valid_starts_only = options != NULL && options->valid_starts_only != 0;
    for (size_t i = 0; i < agent_count; i++) {
        tv->indices[i] = (int) i;
    }
    /* what a replayed agent holds besides its frame's state (set_active_agents, move_expert, reset_agent_state) */
    for (int i = env_count; i < (int) agent_count; i++) {
        Agent *partner = &tv->agents[i];
        partner->sim_valid = 1;
        partner->mark_as_expert = 1;
        partner->controller = CONTROLLER_REPLAY;
        partner->first_collision_partner_idx = -1;
    }
    /* c_step's seconds_stopped: dt added once per stopped step */
    tv->seconds[0] = 0.0f;
    for (uint32_t k = 1; k <= header->max_frame_count; k++) {
        tv->seconds[k] = tv->seconds[k - 1] + (float) config->dt;
    }
    for (int env_idx = 0; env_idx < env_count; env_idx++) {
        Drive *env = &tv->drives[env_idx];
        SimTapeEnv *te = &tv->envs[env_idx];
        vec->envs[env_idx] = env;
        vec->first_rows[env_idx] = env_idx;
        env->observations = buffers.observations == NULL
                                ? NULL
                                : buffers.observations + (size_t) env_idx * (size_t) layout.row_float_count;
        env->actions = buffers.actions + (size_t) env_idx * 2;
        env->rewards = buffers.rewards + env_idx;
        env->terminals = buffers.terminals + env_idx;
        env->truncations = buffers.truncations + env_idx;
        env->masks = buffers.masks + env_idx;
        if (sim_fill_drive_config(env, config, &SIM_NO_COSIM, SIM_TRAINING_EVAL_MODE, SIM_USE_EXACT_EPISODE_SEED, 1,
                                  env_seeds[env_idx], error, error_capacity)
            != 0) {
            sim_tape_destroy(vec);
            return NULL;
        }
        /* init and set_active_agents for one policy agent whose partners come and go with the frames */
        env->first_reset_pending = 1;
        env->road_dropout_enabled = (env->obs_slots_lane_kept < env->obs_slots_lane_n)
            || (env->obs_slots_boundary_kept < env->obs_slots_boundary_n);
        env->agents = tv->agents;
        env->active_agent_indices = &tv->indices[env_idx];
        env->active_agent_count = 1;
        env->static_agent_indices = &tv->indices[env_count];
        env->static_agent_count = 0;
        env->expert_static_agent_indices = NULL;
        env->expert_static_agent_count = 0;
        env->num_agents = 1;
        env->num_total_agents = 0; /* nothing may walk the shared agent array as one scenario's agents */
        env->logs = &te->log;
        env->logs_capacity = 1;
        env->obs_neighbor_scratch = tv->neighbor_scratch;
        rng_seed(&te->scenario_rng, env_seeds[env_idx]);
        te->collision_track = SIM_REPLAY_NO_TRACK;
        vec->env_count = env_idx + 1;
    }
    /* The frame view's part that is the worker's, and for the lean step what the fast observation computes from the
     * config alone, which every sub-environment was filled with. */
    const Drive *any = &tv->drives[0];
    const int value_capacity = sim_partner_value_capacity(any);
    tv->partner_row_divisors = (float *) sim_alloc_lines((size_t) value_capacity * sizeof(float));
    tv->partner_row_capped = (uint16_t *) sim_alloc_lines((size_t) (value_capacity / 16) * sizeof(uint16_t));
    tv->coef_lo = (float *) sim_alloc_lines(SIM_COEF_CAPACITY * sizeof(float));
    tv->coef_denom = (float *) sim_alloc_lines(SIM_COEF_CAPACITY * sizeof(float));
    if (tv->partner_row_divisors == NULL || tv->partner_row_capped == NULL || tv->coef_lo == NULL
        || tv->coef_denom == NULL) {
        sim_tape_destroy(vec);
        sim_fail(error, error_capacity, "out of memory for a tape worker's observation constants");
        return NULL;
    }
    sim_partner_row_divisors(any, tv->partner_row_divisors, tv->partner_row_capped, value_capacity);
    sim_reward_coef_bounds_arrays(any, tv->coef_lo, tv->coef_denom, SIM_COEF_CAPACITY);
    tv->frame.entries = tv->agents + env_count;
    tv->frame.first_entry = env_count;
    tv->frame.seconds = tv->seconds;
    tv->frame.dt = any->dt;
    tv->frame.partner_row_divisors = tv->partner_row_divisors;
    tv->frame.partner_row_capped = tv->partner_row_capped;
    tv->frame.coef_lo = tv->coef_lo;
    tv->frame.coef_denom = tv->coef_denom;
    tv->maps = maps;
    __atomic_add_fetch(&maps->users, 1, __ATOMIC_SEQ_CST);
    return vec;
}

int sim_vec_env_tape_next(SimVecEnv *vec, int env_idx, int scenario, uint64_t seed, char *error,
                          size_t error_capacity) {
    if (vec->tape == NULL) {
        return sim_fail(error, error_capacity, "not a tape SimVecEnv");
    }
    const SimReplayStoreHeader *header = sim_replay_store_header(vec->tape->store);
    if (env_idx < 0 || env_idx >= vec->env_count || scenario < 0 || (uint32_t) scenario >= header->scenario_count) {
        return sim_fail(error, error_capacity, "sub-environment %d of %d, scenario %d of %u", env_idx, vec->env_count,
                        scenario, header->scenario_count);
    }
    if (seed >= SIM_SEED_LIMIT) {
        return sim_fail(error, error_capacity, "seed must be a non-negative 63-bit integer");
    }
    SimTapeEnv *te = &vec->tape->envs[env_idx];
    te->has_next = 1;
    te->next_scenario = (uint32_t) scenario;
    te->next_seed = seed;
    return 0;
}

int sim_vec_env_tape_episode(const SimVecEnv *vec, int env_idx, SimTapeEpisode *episode) {
    if (vec->tape == NULL || env_idx < 0 || env_idx >= vec->env_count || vec->tape->envs[env_idx].tape == NULL) {
        return -1;
    }
    const SimTapeEnv *te = &vec->tape->envs[env_idx];
    const Drive *env = vec->envs[env_idx];
    episode->scenario = (int) te->scenario;
    episode->seed = te->seed;
    episode->timestep = env->timestep;
    episode->episode_end_timestep = env->episode_end_timestep;
    return 0;
}

void sim_vec_env_tape_stats(const SimVecEnv *vec, SimTapeStats *stats) {
    if (vec->tape == NULL) {
        memset(stats, 0, sizeof *stats);
        return;
    }
    *stats = vec->tape->stats;
}
