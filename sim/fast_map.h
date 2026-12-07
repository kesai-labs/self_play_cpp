/* Shared state of the simulator's fast paths (not in the reference): the CPU check, the switch back to the reference's
 * functions, a per-map side table that holds the road data the step reads in compact arrays, and the
 * per-sub-environment context and scratch that sim.c hands to the fast functions.
 *
 * Included by sim.c right after <drive.h> and before sim/fast_observations.h and sim/fast_step.h, which use it.
 *
 * Exactness: the side table holds copies of the reference's own values, nothing computed differently, and every fast
 * function runs the reference's function instead when the calling thread's context is not the sub-environment it is
 * called for (sim_fast_env_for). So a call from a path sim.c did not set up (map loading, co-sim setters without a
 * context, tests) is always the reference's.
 *
 * Lifetime: sim.c builds a map's side table when the first sub-environment on that map is created and frees it when
 * the last one is destroyed, under g_sim_map_cache_mutex (sim_fast_map_acquire, sim_fast_map_release). The road data
 * it copies does not change after a map is loaded. Traffic controls are not in it: co-simulation moves stop lines and
 * replaces the traffic elements of a running sub-environment (c_set_stop_signs, c_set_traffic_light_lines).
 */
#include <immintrin.h>
#include <stdlib.h>
#include <string.h>

#include "sim/sim_api.h" /* SIM_RED_LIGHT_RULE_* of SimFastEnv.red_light_rule */

#define SIM_AVX512 __attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,bmi,bmi2,f16c")))
/* For the few fast-path helpers that gcc 16 leaves as calls although their callers' loops hold every argument in
 * registers (the road candidate scan, the lane segment scan, the road-edge test): inlining them was worth 1 % of a
 * loaded simulator by itself and 2 % with the road selection of both kinds in one function (dev PC, 2026-11-25;
 * forcing others inline, the partner selection or the road rows, lost about 1 %). Written behind `static`. */
#define SIM_FORCE_INLINE inline __attribute__((always_inline))

/* Set by sim.c on entry to every function that can reach a fast path: 1 = the calling SimVecEnv wants the reference's
 * functions (sim_vec_env_use_reference_observations; the name predates the fast paths outside the observations). */
static _Thread_local int t_sim_reference_observations;
/* 1 when this CPU has what the AVX-512 versions need; set once before main. */
static int g_sim_avx512_available;

__attribute__((constructor)) static void sim_detect_avx512(void) {
    __builtin_cpu_init();
    g_sim_avx512_available = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw")
                             && __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("avx512vl")
                             && __builtin_cpu_supports("bmi") && __builtin_cpu_supports("bmi2")
                             && __builtin_cpu_supports("f16c");
}

/* 64-byte aligned memory of at least bytes (rounded up to whole cache lines), or NULL. */
static void *sim_alloc_lines(size_t bytes) {
    size_t rounded = (bytes + 63) / 64 * 64;
    return aligned_alloc(64, rounded > 0 ? rounded : 64);
}

/* ---- Per-map side table -------------------------------------------------------------------------------------- */

/* One point of a road element (find_lane_and_offroad): x[i], y[i], z[i], headings[i] side by side, so a segment's two
 * end points and its height and heading share a cache line instead of coming from four arrays. */
typedef struct SimRoadPoint {
    float x;
    float y;
    float z;
    float heading;
} SimRoadPoint;

/* The fields of a RoadMapElement (112 bytes) that the lane search reads. */
typedef struct SimRoadElement {
    int type;
    int segment_size;
    int first_point; /* index of point 0 in SimFastMap.points */
    float max_segment_half_length_m;
} SimRoadElement;

/* A grid entity's observation segment for the road rows: segment_pool[i] with its `observed` flag (which the rows do
 * not read) replaced by the lane the rows look up, so the scan's gather and the row's reads share one cache line and a
 * lane row needs no lookups in entity_pool and lane_to_graph_idx. */
typedef struct SimRoadSegment {
    float mid_x_m;
    float mid_y_m;
    float mid_z_m;
    float half_length_m;
    float direction_x;
    float direction_y;
    float width_m;
    uint16_t entity_idx;          /* entity_pool[i].entity_idx */
    uint16_t lane_graph_idx_plus; /* lane_to_graph_idx[entity_idx] + 1; 0: none (lane_graph_distance_to_goal_m's -1) */
} SimRoadSegment;
_Static_assert(sizeof(SimRoadSegment) == sizeof(RoadObservationSegment), "a segment record stays 32 bytes");

/* A grid entity's observation midpoint alone, for the road scan: 8 bytes per entity, so a whole map's midpoints are
 * about 40 KB and stay in the core's first two cache levels, where the 32-byte records (160 KB per map) did not: the
 * scan's gathers were 36 % of a loaded simulator's second-level cache misses (perf, 2026-11-24). The scan tests about
 * 200 candidates per agent and keeps 65; only those rows read the records. */
typedef struct SimSegmentMidpoint {
    float x;
    float y;
} SimSegmentMidpoint;

#define SIM_QUERY_NOT_AN_EDGE 0xFFFFFFFFu

typedef struct SimFastMap {
    const GridMap *grid;           /* the map this table copies (its identity in sim.c's registry) */
    int entity_count;              /* grid->total_entities */
    /* The grid entities' road points (update_agent_z): road_elements[entity_idx].{x,y,z}[geometry_idx] and
     * entity_idx of every entity_pool entry, one block per grid cell. A cell's `count` entities are neighbours in
     * the pool (entity_pool[first .. first + count)), and its block is the 4 * count values at 4 * first: all x,
     * then all y, all z, and the entity indices (int bits). So a cell's points are one or two cache lines, as with
     * a record per point, and each of the four is a run that the height update loads 16 at a time
     * (sim/fast_step.h). 16 spare values (zeros) follow the last block. */
    float *grid_blocks;            /* [4 * entity_count + 16] */
    SimRoadSegment *segments;      /* [entity_count], pool order */
    SimSegmentMidpoint *midpoints; /* [entity_count], pool order: segments[i].mid_x_m, mid_y_m */
    /* The road-edge segments of the lane query lists (find_lane_and_offroad), for testing 16 at a time: every point
     * of every road-edge element, numbered element after element, so that segment s of element r is points
     * edge_first[r] + s and + 1; and for every entry of grid->lane_query_pool its segment's number, or
     * SIM_QUERY_NOT_AN_EDGE for a lane entry. NULL when a map breaks the layout (the reference's loop runs then). */
    int edge_point_count;
    SimSegmentMidpoint *edge_xy;   /* [edge_point_count + 1]: x, y of the point (one spare entry) */
    float *edge_z;                 /* [edge_point_count + 1] */
    int query_count;               /* grid->lane_query_offset[cell count] */
    uint32_t *query_edge;          /* [query_count + 16] */
    int element_count;             /* num_road_elements */
    SimRoadElement *elements;      /* [element_count] */
    SimRoadPoint *points;          /* [sum of segment_size] */
    /* the points' x, y and z again as three arrays, each with 32 spare entries: the lane search computes the distance
     * to 16 consecutive segments of a lane at a time and loads whole vectors (sim/fast_step.h) */
    float *point_x;
    float *point_y;
    float *point_z;
} SimFastMap;

static void sim_fast_map_free(SimFastMap *map) {
    if (map == NULL) {
        return;
    }
    free(map->grid_blocks);
    free(map->segments);
    free(map->midpoints);
    free(map->edge_xy);
    free(map->edge_z);
    free(map->query_edge);
    free(map->elements);
    free(map->points);
    free(map->point_x);
    free(map->point_y);
    free(map->point_z);
    free(map);
}

/* The road-edge tables of the lane query lists. On any surprise (no lists, an entry outside its element, no memory)
 * they stay NULL and find_lane_and_offroad runs the reference's loop. */
static void sim_fast_map_build_edges(SimFastMap *map) {
    const GridMap *grid = map->grid;
    if (grid->lane_query_pool == NULL || grid->lane_query_offset == NULL || grid->grid_cols <= 0
        || grid->grid_rows <= 0) {
        return;
    }
    long long cell_count = (long long) grid->grid_cols * grid->grid_rows;
    int query_count = grid->lane_query_offset[cell_count];
    int *edge_first = (int *) malloc((size_t) (map->element_count > 0 ? map->element_count : 1) * sizeof(int));
    if (query_count < 0 || edge_first == NULL) {
        free(edge_first);
        return;
    }
    long long edge_points = 0;
    for (int r = 0; r < map->element_count; r++) {
        const SimRoadElement *element = &map->elements[r];
        edge_first[r] = -1;
        if (is_road_edge(element->type) && element->segment_size > 0) {
            edge_first[r] = (int) edge_points;
            edge_points += element->segment_size;
        }
        if (edge_points >= INT32_MAX - 16) {
            free(edge_first);
            return;
        }
    }
    SimSegmentMidpoint *edge_xy
        = (SimSegmentMidpoint *) sim_alloc_lines((size_t) (edge_points + 1) * sizeof(SimSegmentMidpoint));
    float *edge_z = (float *) sim_alloc_lines((size_t) (edge_points + 1) * sizeof(float));
    uint32_t *query_edge = (uint32_t *) sim_alloc_lines(((size_t) query_count + 16) * sizeof(uint32_t));
    int usable = edge_xy != NULL && edge_z != NULL && query_edge != NULL;
    if (usable) {
        for (int r = 0; r < map->element_count; r++) {
            if (edge_first[r] < 0) {
                continue;
            }
            const SimRoadPoint *points = &map->points[map->elements[r].first_point];
            for (int p = 0; p < map->elements[r].segment_size; p++) {
                edge_xy[edge_first[r] + p] = (SimSegmentMidpoint) {points[p].x, points[p].y};
                edge_z[edge_first[r] + p] = points[p].z;
            }
        }
        edge_xy[edge_points] = (SimSegmentMidpoint) {0.0f, 0.0f};
        edge_z[edge_points] = 0.0f;
        for (int q = 0; q < query_count + 16; q++) {
            query_edge[q] = SIM_QUERY_NOT_AN_EDGE;
        }
        for (int q = 0; q < query_count && usable; q++) {
            const LaneQueryEntry *entry = &grid->lane_query_pool[q];
            if (entry->entity_idx < 0 || entry->entity_idx >= map->element_count) {
                usable = 0;
            } else if (is_road_edge(map->elements[entry->entity_idx].type)) {
                /* the reference reads points seg_first and seg_first + 1 of the element */
                if (entry->seg_first < 0 || entry->seg_first + 1 >= map->elements[entry->entity_idx].segment_size) {
                    usable = 0;
                } else {
                    query_edge[q] = (uint32_t) (edge_first[entry->entity_idx] + entry->seg_first);
                }
            }
        }
    }
    free(edge_first);
    if (!usable) {
        free(edge_xy);
        free(edge_z);
        free(query_edge);
        return;
    }
    map->edge_point_count = (int) edge_points;
    map->edge_xy = edge_xy;
    map->edge_z = edge_z;
    map->query_count = query_count;
    map->query_edge = query_edge;
}

/* The side table of env's map, or NULL when memory runs out or the map breaks an assumption the fast paths rely on
 * (then they stay off for it). */
static SimFastMap *sim_fast_map_build(const Drive *env) {
    const GridMap *grid = env->grid_map;
    if (grid == NULL || grid->total_entities < 0 || env->num_road_elements < 0) {
        return NULL;
    }
    SimFastMap *map = (SimFastMap *) calloc(1, sizeof(SimFastMap));
    if (map == NULL) {
        return NULL;
    }
    map->grid = grid;
    map->entity_count = grid->total_entities;
    map->element_count = env->num_road_elements;
    long long point_count = 0;
    for (int r = 0; r < env->num_road_elements; r++) {
        point_count += env->road_elements[r].segment_size > 0 ? env->road_elements[r].segment_size : 0;
    }
    if (point_count > INT32_MAX) {
        sim_fast_map_free(map);
        return NULL;
    }
    size_t entities = (size_t) map->entity_count;
    map->grid_blocks = (float *) sim_alloc_lines((4 * entities + 16) * sizeof(float));
    map->segments = (SimRoadSegment *) sim_alloc_lines(entities * sizeof(SimRoadSegment));
    map->midpoints = (SimSegmentMidpoint *) sim_alloc_lines(entities * sizeof(SimSegmentMidpoint));
    map->elements = (SimRoadElement *) sim_alloc_lines((size_t) map->element_count * sizeof(SimRoadElement));
    map->points = (SimRoadPoint *) sim_alloc_lines((size_t) point_count * sizeof(SimRoadPoint));
    map->point_x = (float *) sim_alloc_lines(((size_t) point_count + 32) * sizeof(float));
    map->point_y = (float *) sim_alloc_lines(((size_t) point_count + 32) * sizeof(float));
    map->point_z = (float *) sim_alloc_lines(((size_t) point_count + 32) * sizeof(float));
    if (map->grid_blocks == NULL || map->segments == NULL || map->midpoints == NULL || map->elements == NULL
        || map->points == NULL || map->point_x == NULL || map->point_y == NULL || map->point_z == NULL) {
        sim_fast_map_free(map);
        return NULL;
    }
    int next_point = 0;
    for (int r = 0; r < env->num_road_elements; r++) {
        const RoadMapElement *road = &env->road_elements[r];
        int size = road->segment_size > 0 ? road->segment_size : 0;
        map->elements[r]
            = (SimRoadElement) {road->type, road->segment_size, next_point, road->max_segment_half_length_m};
        for (int p = 0; p < size; p++) {
            map->points[next_point + p] = (SimRoadPoint) {road->x[p], road->y[p], road->z[p], road->headings[p]};
            map->point_x[next_point + p] = road->x[p];
            map->point_y[next_point + p] = road->y[p];
            map->point_z[next_point + p] = road->z[p];
        }
        next_point += size;
    }
    for (int p = 0; p < 32; p++) {
        map->point_x[next_point + p] = 0.0f;
        map->point_y[next_point + p] = 0.0f;
        map->point_z[next_point + p] = 0.0f;
    }
    const struct LaneGraph *graph = &env->lane_graph;
    for (int i = 0; i < map->entity_count; i++) {
        const GridMapEntity *entity = &grid->entity_pool[i];
        /* fast_observations.h assumption 1: a cached neighbour index is also the index into segment_pool; the
         * records hold entity indices as 16 bits */
        if (entity->pool_idx != i || entity->entity_idx < 0 || entity->entity_idx >= env->num_road_elements
            || entity->entity_idx > UINT16_MAX) {
            sim_fast_map_free(map);
            return NULL;
        }
        const RoadMapElement *road = &env->road_elements[entity->entity_idx];
        int g = entity->geometry_idx;
        if (g < 0 || g >= road->segment_size) {
            sim_fast_map_free(map);
            return NULL;
        }
        /* lane_graph_distance_to_goal_m's lookups up to the distance itself */
        int lane_graph_idx = -1;
        if (graph->lane_to_graph_idx != NULL) {
            int value = graph->lane_to_graph_idx[entity->entity_idx];
            lane_graph_idx = value >= 0 ? value : -1;
        }
        if (lane_graph_idx >= UINT16_MAX) {
            sim_fast_map_free(map);
            return NULL;
        }
        const RoadObservationSegment *segment = &grid->segment_pool[i];
        map->segments[i] = (SimRoadSegment) {segment->mid_x_m, segment->mid_y_m, segment->mid_z_m,
                                             segment->half_length_m, segment->direction_x, segment->direction_y,
                                             segment->width_m, (uint16_t) entity->entity_idx,
                                             (uint16_t) (lane_graph_idx + 1)};
        map->midpoints[i] = (SimSegmentMidpoint) {segment->mid_x_m, segment->mid_y_m};
    }
    /* grid_blocks: the cells' entities must lie in the pool cell after cell (map_data.h init_grid_map lays them out
     * so); every entity's indices were checked above */
    long long cell_count = (long long) grid->grid_cols * (long long) grid->grid_rows;
    long long next_entity = 0;
    for (long long cell = 0; cell < cell_count; cell++) {
        int count = grid->cell_entities_count[cell];
        if (count <= 0) {
            continue;
        }
        long long first = grid->cells[cell] - grid->entity_pool;
        if (first != next_entity || count > map->entity_count - first) {
            sim_fast_map_free(map);
            return NULL;
        }
        float *block = map->grid_blocks + 4 * first;
        for (int k = 0; k < count; k++) {
            const GridMapEntity *entity = &grid->entity_pool[first + k];
            const RoadMapElement *road = &env->road_elements[entity->entity_idx];
            int g = entity->geometry_idx;
            int entity_idx = entity->entity_idx;
            block[k] = road->x[g];
            block[count + k] = road->y[g];
            block[2 * count + k] = road->z[g];
            memcpy(&block[3 * count + k], &entity_idx, sizeof entity_idx);
        }
        next_entity = first + count;
    }
    if (next_entity != map->entity_count) {
        sim_fast_map_free(map);
        return NULL;
    }
    for (int p = 0; p < 16; p++) {
        map->grid_blocks[4 * (size_t) map->entity_count + p] = 0.0f;
    }
    sim_fast_map_build_edges(map);
    return map;
}

/* ---- Road lists on demand: a map without the neighbour cache ------------------------------------------------- */

/* The reference's neighbour cache (use_neighbor_cache, map_data.h cache_neighbor_offsets) holds a list for every grid
 * cell: the pool indices of the observed road entities in the cell's window, nearest cells first, lanes before road
 * edges. Over all cells of a map that is tens of megabytes and nearly all of the time the map takes to load. Self-play
 * spreads its agents over its few maps and needs most of it. A tape environment's ego drives along its scenario's
 * route, and a scenario store has a map per NuRec scene: the maps of 1,739 scenes took 32 GB per rank and over 6
 * minutes to load, without the lists 5 GB and 7 s (2026-12-07). So a tape map is loaded without the cache
 * (sim/replay_tape.h), and a cell's list is built when an observation first asks for it, by the reference's own
 * function: the same list, and with it the same observation. It stays until the map is unloaded.
 *
 * The threads of all tape workers share a map's cells. A list is complete before its pointer is published (release)
 * and is read after the pointer was seen (acquire); when two threads build the same cell's list at once, the second
 * drops its copy. The counts depend on the map alone, so both threads store the same values. */
typedef struct SimNeighborCell {
    uint16_t *pool_indices; /* owned: lane_count lanes, then the road edges; NULL until the list is built */
    int lane_count;
    int count;
} SimNeighborCell;
_Static_assert(sizeof(SimNeighborCell) == 16, "calloc's alignment keeps an entry in one cache line");

/* Frees a map's cells (calloc'ed, one per grid cell) and their lists. No thread may use them any more. */
static void sim_neighbor_cells_free(SimNeighborCell *cells, int cell_count) {
    if (cells == NULL) {
        return;
    }
    for (int i = 0; i < cell_count; i++) {
        free(cells[i].pool_indices);
    }
    free(cells);
}

/* Builds and publishes a cell's list. NULL when memory runs out. */
__attribute__((noinline, cold)) static const uint16_t *sim_neighbor_cell_build(
    SimNeighborCell *cell,
    Drive *env,
    int grid_idx) {
    /* cache_neighbor_offsets' two calls for one cell: count, then fill */
    int lane_count = 0;
    int count = collect_neighbor_pool_indices(env, grid_idx, NULL, &lane_count);
    uint16_t *list = (uint16_t *) malloc((size_t) (count > 0 ? count : 1) * sizeof(uint16_t));
    if (list == NULL) {
        return NULL;
    }
    collect_neighbor_pool_indices(env, grid_idx, list, &lane_count);
    __atomic_store_n(&cell->lane_count, lane_count, __ATOMIC_RELAXED);
    __atomic_store_n(&cell->count, count, __ATOMIC_RELAXED);
    uint16_t *published = NULL;
    if (!__atomic_compare_exchange_n(&cell->pool_indices, &published, list, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
        free(list);
        return published;
    }
    return list;
}

/* The list of grid cell grid_idx of env's map, built by the first call. NULL when memory runs out. */
static inline const uint16_t *sim_neighbor_cell_list(
    SimNeighborCell *cells,
    Drive *env,
    int grid_idx,
    int *lane_count,
    int *count) {
    SimNeighborCell *cell = &cells[grid_idx];
    const uint16_t *list = __atomic_load_n(&cell->pool_indices, __ATOMIC_ACQUIRE);
    if (__builtin_expect(list == NULL, 0)) {
        list = sim_neighbor_cell_build(cell, env, grid_idx);
        if (list == NULL) {
            return NULL;
        }
    }
    *lane_count = __atomic_load_n(&cell->lane_count, __ATOMIC_RELAXED);
    *count = __atomic_load_n(&cell->count, __ATOMIC_RELAXED);
    return list;
}

/* ---- Per-sub-environment context and scratch ----------------------------------------------------------------- */

/* collision_check's view of every agent of the sub-environment, in its loop's order, taken by the fast c_step after
 * the agents moved and before compute_metrics runs (sim/fast_step.h). Padded with invalid entries to whole vectors. */
typedef struct SimCollisionSnapshot {
    int ready; /* 1 from the snapshot to the end of c_step's metrics loop */
    int count;
    int capacity;
    float *x;
    float *y;
    float *radius;
    float *disp; /* compute_euclidean_distance(sim_x, sim_y, prev_x, prev_y), as collision_check computes it */
    int *index;  /* agent index */
    int *valid;  /* 1: sim_x != INVALID_POSITION, not removed, sim_valid == 1 */
} SimCollisionSnapshot;

/* Active red traffic lights (at env->timestep) and valid stop-sign frames of the sub-environment, taken once per
 * c_step before compute_metrics runs (sim/fast_step.h). Padded to whole vectors of 16. */
typedef struct SimTrafficSnapshot {
    int ready;
    /* 0: red_* list the traffic lights that are red at the step's timestep. 1: every traffic light, whatever it
     * shows, in a list taken once per scenario (sim/replay_tape.h); check_red_light_violation_avx512 then asks a
     * light that passes its distance tests for its state. */
    int red_any_state;
    int red_count;
    int red_capacity;
    float *red_mid_x;
    float *red_mid_y;
    float *red_mid_z;
    int *red_index;
    int ss_count;
    int ss_capacity;
    float *ss_mid_x;
    float *ss_mid_y;
    float *ss_mid_z;
    float *ss_heading;
    StopLineFrame *ss_frame;
    int *ss_index;
} SimTrafficSnapshot;

/* What the last compute_observations call of a sub-environment left, for float16 transport (sim.c
 * sim_vec_env_publish_float16): sim.c clears it before a step or reset and reads it afterwards. */
enum {
    SIM_OBSERVATIONS_NOT_WRITTEN = 0,
    SIM_OBSERVATIONS_FLOAT32 = 1, /* float32 rows in env->observations */
    SIM_OBSERVATIONS_FLOAT16 = 2  /* IEEE half rows at observations_float16; env->observations untouched */
};

typedef struct SimTapeFrame SimTapeFrame; /* sim/tape_frame.h */

typedef struct SimFastEnv {
    const Drive *env;
    const SimFastMap *map; /* NULL: no side table for this map; the functions that need one run the reference's */
    /* The road lists of a tape map that was loaded without the neighbour cache, built on demand (SimNeighborCell; one
     * per grid cell of env's map). NULL: the road observation reads the reference's cache (use_neighbor_cache) or runs
     * the reference's function. */
    SimNeighborCell *neighbor_cells;
    SimCollisionSnapshot collision;
    SimTrafficSnapshot traffic;
    /* A tape sub-environment that is reset or stepped without Agent structs for its replayed agents
     * (sim/replay_tape.h, "The lean step"): the frame the fast paths read them from, and with it the scenario's
     * traffic lists and the observation's constants. NULL in every other call. */
    const SimTapeFrame *tape_frame;
    /* Float16 transport: where this sub-environment's observation rows go as IEEE half, or NULL (sim.c sets it around
     * each step and reset). The fast compute_observations then converts each agent's row while it is in the core's
     * first-level cache and writes no float32 row at all. */
    uint16_t *observations_float16;
    int observations_written; /* SIM_OBSERVATIONS_* */
    /* Tape environments (sim/replay_tape.h; none of the six is a fast path, all hold without AVX-512): a collision
     * counts only when the sub-environment's agent is at fault (collision_check in sim/fast_step.h), whether a step or
     * reset since the flag was last cleared ended its episode over a collision that did not count, whether reaching
     * the goal at its route's end removes the ego or ends its episode as the time limit does (sim/fast_step.h, "The
     * goal at a route's end"), whether that end pays the goal and the ego goes on in another scenario (which sets
     * truncate_at_route_end too), and whether a step since the flag was last cleared ended its episode there. */
    int at_fault_collisions_only;
    int blameless_collision;
    int retire_at_route_end;
    int truncate_at_route_end;
    int next_scenario_at_route_end;
    int route_end;
    /* Which red-light check counts outside the evaluation's semantics (sim_vec_env_set_red_light_rule; sim/fast_step.h,
     * "Red lights by lane"; not in the reference): SIM_RED_LIGHT_RULE_LINES, the reference's, or
     * SIM_RED_LIGHT_RULE_LANES. Not a fast path: it holds whichever functions run. */
    int red_light_rule;
} SimFastEnv;

/* The sub-environment the calling thread is in, set by sim.c around each call into the simulator. */
static _Thread_local SimFastEnv *t_sim_fast_env;

/* The context for env when the fast paths may run for it, else NULL. */
static inline SimFastEnv *sim_fast_env_for(const Drive *env) {
    SimFastEnv *fast = t_sim_fast_env;
    if (fast == NULL || fast->env != env || !g_sim_avx512_available || t_sim_reference_observations) {
        return NULL;
    }
    return fast;
}

static void sim_collision_snapshot_free(SimCollisionSnapshot *snapshot) {
    free(snapshot->x);
    free(snapshot->y);
    free(snapshot->radius);
    free(snapshot->disp);
    free(snapshot->index);
    free(snapshot->valid);
    memset(snapshot, 0, sizeof *snapshot);
}

/* Room for count entries plus padding to whole vectors of 16; 0 when memory runs out (the snapshot is then empty). */
static int sim_collision_snapshot_reserve(SimCollisionSnapshot *snapshot, int count) {
    int capacity = (count + 15) / 16 * 16;
    if (capacity < 16) {
        capacity = 16;
    }
    if (capacity <= snapshot->capacity) {
        return 1;
    }
    sim_collision_snapshot_free(snapshot);
    size_t floats = (size_t) capacity * sizeof(float);
    snapshot->x = (float *) sim_alloc_lines(floats);
    snapshot->y = (float *) sim_alloc_lines(floats);
    snapshot->radius = (float *) sim_alloc_lines(floats);
    snapshot->disp = (float *) sim_alloc_lines(floats);
    snapshot->index = (int *) sim_alloc_lines((size_t) capacity * sizeof(int));
    snapshot->valid = (int *) sim_alloc_lines((size_t) capacity * sizeof(int));
    if (snapshot->x == NULL || snapshot->y == NULL || snapshot->radius == NULL || snapshot->disp == NULL
        || snapshot->index == NULL || snapshot->valid == NULL) {
        sim_collision_snapshot_free(snapshot);
        return 0;
    }
    snapshot->capacity = capacity;
    return 1;
}

static void sim_traffic_snapshot_free(SimTrafficSnapshot *traffic) {
    free(traffic->red_mid_x);
    free(traffic->red_mid_y);
    free(traffic->red_mid_z);
    free(traffic->red_index);
    free(traffic->ss_mid_x);
    free(traffic->ss_mid_y);
    free(traffic->ss_mid_z);
    free(traffic->ss_heading);
    free(traffic->ss_frame);
    free(traffic->ss_index);
    memset(traffic, 0, sizeof *traffic);
}

static int sim_traffic_snapshot_reserve(SimTrafficSnapshot *traffic, int red_needed, int ss_needed) {
    int red_cap = (red_needed + 15) / 16 * 16;
    if (red_cap < 16) {
        red_cap = 16;
    }
    int ss_cap = (ss_needed + 15) / 16 * 16;
    if (ss_cap < 16) {
        ss_cap = 16;
    }
    if (red_cap <= traffic->red_capacity && ss_cap <= traffic->ss_capacity) {
        return 1;
    }
    sim_traffic_snapshot_free(traffic);
    size_t red_floats = (size_t) red_cap * sizeof(float);
    size_t ss_floats = (size_t) ss_cap * sizeof(float);
    traffic->red_mid_x = (float *) sim_alloc_lines(red_floats);
    traffic->red_mid_y = (float *) sim_alloc_lines(red_floats);
    traffic->red_mid_z = (float *) sim_alloc_lines(red_floats);
    traffic->red_index = (int *) sim_alloc_lines((size_t) red_cap * sizeof(int));
    traffic->ss_mid_x = (float *) sim_alloc_lines(ss_floats);
    traffic->ss_mid_y = (float *) sim_alloc_lines(ss_floats);
    traffic->ss_mid_z = (float *) sim_alloc_lines(ss_floats);
    traffic->ss_heading = (float *) sim_alloc_lines(ss_floats);
    traffic->ss_frame = (StopLineFrame *) sim_alloc_lines((size_t) ss_cap * sizeof(StopLineFrame));
    traffic->ss_index = (int *) sim_alloc_lines((size_t) ss_cap * sizeof(int));
    if (traffic->red_mid_x == NULL || traffic->red_mid_y == NULL || traffic->red_mid_z == NULL
        || traffic->red_index == NULL || traffic->ss_mid_x == NULL || traffic->ss_mid_y == NULL
        || traffic->ss_mid_z == NULL || traffic->ss_heading == NULL || traffic->ss_frame == NULL
        || traffic->ss_index == NULL) {
        sim_traffic_snapshot_free(traffic);
        return 0;
    }
    traffic->red_capacity = red_cap;
    traffic->ss_capacity = ss_cap;
    return 1;
}

static void sim_fast_env_free_scratch(SimFastEnv *fast) {
    sim_collision_snapshot_free(&fast->collision);
    sim_traffic_snapshot_free(&fast->traffic);
}
