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

#define SIM_AVX512 __attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,bmi,bmi2")))

/* Set by sim.c on entry to every function that can reach a fast path: 1 = the calling SimVecEnv wants the reference's
 * functions (sim_vec_env_use_reference_observations; the name predates the fast paths outside the observations). */
static _Thread_local int t_sim_reference_observations;
/* 1 when this CPU has what the AVX-512 versions need; set once before main. */
static int g_sim_avx512_available;

__attribute__((constructor)) static void sim_detect_avx512(void) {
    __builtin_cpu_init();
    g_sim_avx512_available = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw")
                             && __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("avx512vl")
                             && __builtin_cpu_supports("bmi") && __builtin_cpu_supports("bmi2");
}

/* 64-byte aligned memory of at least bytes (rounded up to whole cache lines), or NULL. */
static void *sim_alloc_lines(size_t bytes) {
    size_t rounded = (bytes + 63) / 64 * 64;
    return aligned_alloc(64, rounded > 0 ? rounded : 64);
}

/* ---- Per-map side table -------------------------------------------------------------------------------------- */

/* A grid entity's road point (update_agent_z): road_elements[entity_idx].{x,y,z}[geometry_idx]. */
typedef struct SimGridPoint {
    float x;
    float y;
    float z;
    int entity_idx;
} SimGridPoint;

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

typedef struct SimFastMap {
    const GridMap *grid;           /* the map this table copies (its identity in sim.c's registry) */
    int entity_count;              /* grid->total_entities */
    SimGridPoint *grid_points;     /* [entity_count], entity_pool order */
    SimRoadSegment *segments;      /* [entity_count], pool order */
    int element_count;             /* num_road_elements */
    SimRoadElement *elements;      /* [element_count] */
    SimRoadPoint *points;          /* [sum of segment_size] */
} SimFastMap;

static void sim_fast_map_free(SimFastMap *map) {
    if (map == NULL) {
        return;
    }
    free(map->grid_points);
    free(map->segments);
    free(map->elements);
    free(map->points);
    free(map);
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
    map->grid_points = (SimGridPoint *) sim_alloc_lines(entities * sizeof(SimGridPoint));
    map->segments = (SimRoadSegment *) sim_alloc_lines(entities * sizeof(SimRoadSegment));
    map->elements = (SimRoadElement *) sim_alloc_lines((size_t) map->element_count * sizeof(SimRoadElement));
    map->points = (SimRoadPoint *) sim_alloc_lines((size_t) point_count * sizeof(SimRoadPoint));
    if (map->grid_points == NULL || map->segments == NULL || map->elements == NULL || map->points == NULL) {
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
        }
        next_point += size;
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
        map->grid_points[i] = (SimGridPoint) {road->x[g], road->y[g], road->z[g], entity->entity_idx};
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
    }
    return map;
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

typedef struct SimFastEnv {
    const Drive *env;
    const SimFastMap *map; /* NULL: no side table for this map; the functions that need one run the reference's */
    SimCollisionSnapshot collision;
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

static void sim_fast_env_free_scratch(SimFastEnv *fast) {
    sim_collision_snapshot_free(&fast->collision);
}
