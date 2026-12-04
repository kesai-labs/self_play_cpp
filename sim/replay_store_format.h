/* The scenario store of log-replay training: the layout of the file.
 *
 * One file holds every logged scenario as a "tape": what a sub-environment with one policy-controlled vehicle (the
 * ego, track 0) and replayed partners needs of the scenario, laid out so that a step reads one contiguous block. The
 * packer (src/replay/replay_store.hpp, the program spc_replay_pack) writes the file; the simulator maps it read-only
 * and points its tape environments into it (sim/replay_tape.h). Nothing in the file is a pointer: every reference is
 * a byte offset, from the file's start in the tables and from the tape's start inside a tape.
 *
 * Little-endian, floats as IEEE binary32. Every table and every tape starts at a multiple of SIM_REPLAY_ALIGN bytes,
 * and so does every frame block inside a tape.
 *
 *   header      SimReplayStoreHeader, which says where the tables are
 *   tapes       one after another, in the order of the scenario table
 *   maps        SimReplayStoreMap[map_count]: the map files the tapes' road indices refer to, in the folder "maps"
 *               next to the store
 *   datasets    SimReplayStoreDataset[dataset_count]: a contiguous range of scenarios each (the draw of a scenario
 *               picks a dataset by weight, then a scenario of it)
 *   scenarios   SimReplayStoreScenario[scenario_count]: where each tape is
 *   ids         char[scenario_count][SIM_REPLAY_ID_BYTES]: the scenarios' ids, NUL-padded
 * (The tables follow the tapes because the writer learns their sizes last; a reader goes by the header's offsets.)
 *
 * A tape:
 *   SimReplayTapeHeader
 *   ego log     9 float arrays of frame_count values (x, y, z, heading, vx, vy, length, width, height), then
 *               int32 valid[frame_count]: the ego's log as the scenario file has it, which the simulator's own
 *               functions read through Agent.log_*
 *   route       int32[route_length]: the ego's route as road indices of the tape's map
 *   track types uint8[track_count] (constants.h: 0 unknown, 1 vehicle, 2 pedestrian, 3 cyclist), entry 0 the ego's
 *   frames      SimReplayTapeFrame[frame_count]: where each frame's block is and how many partners it holds
 *   traffic     SimReplayTapeTraffic[traffic_count], then their int32 states and int32 controlled lanes
 *   blocks      per frame the partners that are valid in it, in ascending track order, as arrays of
 *               sim_replay_padded(count) entries each (the entries past count are zero, and SIM_REPLAY_NO_SLOT in
 *               the two index arrays): SIM_REPLAY_FLOAT_ARRAYS float arrays in the order of SimReplayFloatArray,
 *               then uint16 track[], uint16 previous[], uint16 stopped_steps[]
 *
 * What a frame's block holds is the state the reference's replay shows for these agents at that frame, so that a
 * tape environment copies and never computes:
 *   - frame 0 is the state after the reset of a new environment: the log's pose and size, no displacement, and no
 *     motion (vx, vy and speed_signed are 0, as set_start_position's clear_agent_motion leaves a replayed agent). An
 *     agent of type unknown is the exception the reference makes: set_start_position leaves its motion alone, so it
 *     shows what remove_bad_trajectories' pass over the log left (the log's velocity at the second to last frame,
 *     or none when the agent was invalid at some frame of the pass);
 *   - a later frame is the state after move_expert: the log's pose, size and velocity, cosf and sinf of the heading,
 *     the radius of update_agent_radius, the signed speed of update_agent_speed (the speed is its absolute value),
 *     and the distance to the previous pose (disp), which is the same track's pose one frame earlier when it was
 *     valid then (previous[] is its entry in that frame's block) and the pose itself otherwise (SIM_REPLAY_NO_SLOT);
 *   - stopped_steps[] counts the steps in a row, up to and including this frame, at which the reference's c_step
 *     found the agent's speed below AGENT_STOPPED_SPEED_THRESHOLD (an invalid agent has speed 0, so its frames
 *     count): the agent's seconds_stopped is dt added that many times to 0.
 * The packer takes every derived number from the simulator's own arithmetic (sim_api.h sim_replay_track_state) and
 * applies the reference's remove_bad_trajectories to the logs before anything else
 * (sim_replay_remove_bad_trajectory), for episodes of frame_count - 1 steps (scenario_length), so a tape matches the
 * first episode of a reference environment on the same scenario bit for bit.
 */
#ifndef SPC_SIM_REPLAY_STORE_FORMAT_H
#define SPC_SIM_REPLAY_STORE_FORMAT_H

#include <stdint.h>

#define SIM_REPLAY_STORE_MAGIC "SPCTAPE1" /* 8 bytes, no terminator in the file */
#define SIM_REPLAY_STORE_VERSION 1u
#define SIM_REPLAY_ALIGN 64u
#define SIM_REPLAY_ID_BYTES 128      /* Drive.scenario_id */
#define SIM_REPLAY_NAME_BYTES 32     /* Drive.dataset_name */
#define SIM_REPLAY_MAP_FILE_BYTES 200
#define SIM_REPLAY_NO_SLOT 0xFFFFu   /* previous[]: the track was not valid one frame earlier; padding of track[] */
#define SIM_REPLAY_NO_TRACK 0xFFFFFFFFu
/* Limits of the 16-bit fields. */
#define SIM_REPLAY_MAX_TRACKS 65535u
#define SIM_REPLAY_MAX_FRAMES 65535u

/* The float arrays of a frame block, in file order. The first four are what a scan over all partners reads (the
 * collision pre-test and the observation's range test), so they sit together. */
typedef enum SimReplayFloatArray {
    SIM_REPLAY_X = 0,
    SIM_REPLAY_Y,
    SIM_REPLAY_RADIUS,
    SIM_REPLAY_DISP,
    SIM_REPLAY_Z,
    SIM_REPLAY_COS,
    SIM_REPLAY_SIN,
    SIM_REPLAY_VX,
    SIM_REPLAY_VY,
    SIM_REPLAY_SPEED_SIGNED,
    SIM_REPLAY_LENGTH,
    SIM_REPLAY_WIDTH,
    SIM_REPLAY_HEIGHT,
    SIM_REPLAY_HEADING,
    SIM_REPLAY_FLOAT_ARRAYS
} SimReplayFloatArray;

/* The uint16 arrays of a frame block, after the float arrays, in file order. */
typedef enum SimReplayIndexArray {
    SIM_REPLAY_TRACK = 0,     /* the partner's track: its agent index in the scenario file (1 .. track_count - 1) */
    SIM_REPLAY_PREVIOUS,      /* its entry in the previous frame's block, or SIM_REPLAY_NO_SLOT */
    SIM_REPLAY_STOPPED_STEPS, /* see the file comment */
    SIM_REPLAY_INDEX_ARRAYS
} SimReplayIndexArray;

/* The ego log's float arrays, in file order (map_data.h load_agent_record); int32 valid[] follows them. */
#define SIM_REPLAY_EGO_FLOAT_ARRAYS 9

typedef struct SimReplayStoreHeader {
    char magic[8];
    uint32_t version;
    uint32_t header_bytes; /* sizeof(SimReplayStoreHeader) */
    uint64_t file_bytes;   /* the whole file: a short copy is refused */
    uint32_t map_count;
    uint32_t dataset_count;
    uint32_t scenario_count;
    uint32_t frame_stride; /* source frames per tape frame (3: 10 Hz logs as 0.3 s steps); information */
    uint64_t maps_offset;
    uint64_t datasets_offset;
    uint64_t scenarios_offset;
    uint64_t ids_offset;
    uint64_t tapes_offset;
    /* the largest values over all tapes: what a worker sizes its scratch with */
    uint32_t max_frame_count;
    uint32_t min_frame_count;
    uint32_t max_partner_count; /* partners in one frame */
    uint32_t max_track_count;
    uint32_t max_traffic_count;
    uint32_t max_route_length;
    /* sim_replay_trig_fingerprint() of the machine that packed: the blocks hold its cosf and sinf */
    uint64_t trig_fingerprint;
    uint64_t partner_frame_count; /* entries of all frame blocks; information */
    uint8_t reserved[136];
} SimReplayStoreHeader;

typedef struct SimReplayStoreMap {
    char file[SIM_REPLAY_MAP_FILE_BYTES]; /* file name inside the store's map folder, NUL-terminated */
    uint64_t file_bytes;
    uint64_t file_hash;     /* FNV-1a 64 of the file's bytes */
    uint32_t road_count;    /* route and controlled-lane indices of its tapes are below this */
    uint32_t scenario_count; /* tapes on this map; information */
    uint8_t reserved[32];
} SimReplayStoreMap;

typedef struct SimReplayStoreDataset {
    char name[SIM_REPLAY_NAME_BYTES]; /* NUL-terminated */
    uint32_t first_scenario;
    uint32_t scenario_count; /* > 0 */
    uint8_t reserved[24];
} SimReplayStoreDataset;

typedef struct SimReplayStoreScenario {
    uint64_t tape_offset; /* from the file's start */
    uint32_t tape_bytes;
    uint32_t map;
    uint32_t dataset;
    uint32_t frame_count;
    uint32_t track_count;
    uint32_t partner_frame_count; /* entries of its frame blocks; information */
} SimReplayStoreScenario;

typedef struct SimReplayTapeHeader {
    uint32_t tape_bytes;
    uint32_t scenario; /* its index in the store */
    uint32_t map;
    uint32_t frame_count;   /* T >= 2 */
    uint32_t track_count;   /* agents of the scenario, the ego included */
    uint32_t traffic_count;
    uint32_t route_length;  /* > 0 */
    /* Partners valid at frame 0 whose type is not unknown: at a reset the reference's set_start_position calls
     * generate_reward_coefs once for each, which draws from the episode's random stream. */
    uint32_t reset_draw_count;
    /* The track whose frame 0 the reference's remove_bad_trajectories made invalid (a replayed agent the logged ego
     * runs into), or SIM_REPLAY_NO_TRACK; the blocks already leave it out of frame 0. A tape environment needs it
     * for the random draws of a new environment's init, which sees that agent in frame 0 once (sim/replay_tape.h
     * sim_tape_init_draws). */
    uint32_t removed_track;
    float log_dt;      /* seconds between two tape frames, as the scenario file's metadata has it after subsampling */
    float gt_goal[3];  /* the ego's Agent.gt_goal_* */
    int32_t ego_type;           /* VEHICLE: the packer drops a scenario with another ego */
    int32_t ego_mark_as_expert; /* the scenario file's value */
    uint32_t ego_log_offset;
    uint32_t route_offset;
    uint32_t track_types_offset;
    uint32_t frames_offset;
    uint32_t traffic_offset;
    uint8_t reserved[48];
} SimReplayTapeHeader;

typedef struct SimReplayTapeFrame {
    uint32_t block_offset; /* from the tape's start, a multiple of SIM_REPLAY_ALIGN; 0 when count is 0 */
    uint32_t count;        /* partners valid in this frame */
} SimReplayTapeFrame;

typedef struct SimReplayTapeTraffic {
    int32_t type;          /* constants.h TRAFFIC_CONTROL_TYPE_* */
    float stop_line[6];
    float heading;
    int32_t junction_id;   /* -1: none */
    uint32_t state_count;  /* 0, or the tape's frame_count */
    uint32_t states_offset; /* int32[state_count], from the tape's start; 0 when state_count is 0 */
    uint32_t controlled_count;
    uint32_t controlled_offset; /* int32[controlled_count]: road indices of the tape's map; 0 when the count is 0 */
    uint8_t reserved[12];
} SimReplayTapeTraffic;

#ifdef __cplusplus
#define SIM_REPLAY_STATIC_ASSERT(condition, message) static_assert(condition, message)
#else
#define SIM_REPLAY_STATIC_ASSERT(condition, message) _Static_assert(condition, message)
#endif
SIM_REPLAY_STATIC_ASSERT(sizeof(SimReplayStoreHeader) == 256, "SimReplayStoreHeader layout");
SIM_REPLAY_STATIC_ASSERT(sizeof(SimReplayStoreMap) == 256, "SimReplayStoreMap layout");
SIM_REPLAY_STATIC_ASSERT(sizeof(SimReplayStoreDataset) == 64, "SimReplayStoreDataset layout");
SIM_REPLAY_STATIC_ASSERT(sizeof(SimReplayStoreScenario) == 32, "SimReplayStoreScenario layout");
SIM_REPLAY_STATIC_ASSERT(sizeof(SimReplayTapeHeader) == 128, "SimReplayTapeHeader layout");
SIM_REPLAY_STATIC_ASSERT(sizeof(SimReplayTapeFrame) == 8, "SimReplayTapeFrame layout");
SIM_REPLAY_STATIC_ASSERT(sizeof(SimReplayTapeTraffic) == 64, "SimReplayTapeTraffic layout");

/* Entries of each array of a frame block with `count` partners: whole 16-entry vectors, so a float array is a
 * multiple of 64 bytes and starts aligned. */
static inline uint32_t sim_replay_padded(uint32_t count) {
    return (count + 15u) / 16u * 16u;
}

/* Bytes of a frame block with `count` partners, rounded up to SIM_REPLAY_ALIGN; 0 for an empty frame. */
static inline uint32_t sim_replay_block_bytes(uint32_t count) {
    uint32_t padded = sim_replay_padded(count);
    uint32_t bytes = padded * (SIM_REPLAY_FLOAT_ARRAYS * 4u + SIM_REPLAY_INDEX_ARRAYS * 2u);
    return (bytes + SIM_REPLAY_ALIGN - 1u) / SIM_REPLAY_ALIGN * SIM_REPLAY_ALIGN;
}

/* One float array of a frame block. */
static inline const float *sim_replay_block_floats(const void *block, uint32_t count, SimReplayFloatArray array) {
    return (const float *) block + (uint64_t) array * sim_replay_padded(count);
}

/* One uint16 array of a frame block. */
static inline const uint16_t *sim_replay_block_indices(const void *block, uint32_t count, SimReplayIndexArray array) {
    const uint16_t *first = (const uint16_t *) ((const float *) block
                                                + (uint64_t) SIM_REPLAY_FLOAT_ARRAYS * sim_replay_padded(count));
    return first + (uint64_t) array * sim_replay_padded(count);
}

#endif
