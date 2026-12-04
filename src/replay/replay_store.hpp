// The scenario store of log-replay training (sim/replay_store_format.h has the file's layout): from scenario files
// to tapes, and the store's writer.
//
// The way of a scenario into the store:
//   1. scenario_bin_read                the scenario file, at the log's rate (10 Hz)
//   2. replay_join_city (nuPlan only)   the scenario laid over its city map: nuPlan's scenario files are crops of a
//                                       city around the ego's path, recentred, with the source's lane ids; the tape's
//                                       map is the whole city, so agents and stop lines move into the city's frame
//                                       and lane ids become the city file's road indices. A NuRec scene is its own
//                                       map and needs no join.
//   3. replay_subsample                 every stride-th frame, the first frame_count of them; this is also the
//                                       scenario the reference's replay loads when a test or the verification
//                                       compares a tape environment to it (the "oracle" file)
//   4. replay_make_tape                 the reference's remove_bad_trajectories, then the tape's bytes
//   5. ReplayStoreWriter                tapes appended in dataset order, the tables after them
//
// The simulator reads the store (sim_api.h sim_replay_store_open); this module only writes it. Every number in a
// frame block that is derived from the log comes from the simulator's own functions (sim_replay_track_state), so no
// formula of the simulator is repeated here.
//
// A scenario that cannot become a tape is dropped with a reason (ReplayDrop), never repaired: the packer counts the
// reasons and its report lists them.
#pragma once

#include "io/file_util.hpp"
#include "replay/scenario_bin.hpp"
#include "sim/replay_store_format.h"

#include <array>
#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace spc {

struct ReplayTapeOptions {
    int stride = 3;        // log frames per tape frame: 10 Hz logs become 0.3 s steps
    int frame_count = 67;  // frames of a tape: a 20 s log is frames 0, 3, ..., 198 and an episode of 66 steps
};

// Why a scenario was left out.
enum class ReplayDrop : int {
    unreadable,        // the file is missing or is no scenario file
    not_reindexed,     // NuRec: an element's id is not its index, so the simulator cannot load the scene's map
    no_agents,         // the file has no agent
    ego_route,         // agent 0 has no route, or a route lane is no lane of the map
    too_short,         // fewer log frames than frame_count tape frames need
    frame_count,       // agents (or a traffic control's states) of different lengths
    valid_flag,        // a valid flag other than 0 and 1
    ego_invalid,       // agent 0 is not valid in every frame of the tape
    ego_type,          // agent 0 is not a vehicle
    not_finite,        // a number of a valid frame, a stop line or the goal is NaN or infinite
    invalid_position,  // a valid pose near INVALID_POSITION, where the simulator parks invalid agents
    traffic_lane,      // a traffic control's lane is no lane of the map
    too_many_tracks,   // more agents than a frame block's 16-bit track index holds
    city_not_found,    // nuPlan: no city has the route's lanes where the scenario puts them
    simulator,         // the simulator's helper failed (out of memory)
    count
};
const char *replay_drop_name(ReplayDrop reason);

struct ReplayDropped {
    ReplayDrop reason = ReplayDrop::count;
    std::string detail;
};

// A nuPlan city map as the simulator loads it, with what joins a scenario to it.
struct ReplayCityMap {
    std::string file_name;           // of the reindexed map file
    ScenarioBin map;                 // the reindexed map file: a road's id is its index
    std::array<double, 2> centroid;  // the city's centre in nuPlan's world frame (the converter's metadata.jsonl)
    // source lane id -> road index, lanes only (other elements' source ids are per file and join nothing)
    std::unordered_map<int, int> lane_index;
};

// Loads a city: the map file the simulator loads (`map_path`, reindexed) and the same conversion with the source's
// lane ids (`source_ids_path`, 123Drive --no_reindex). The two must hold the same roads in the same order.
[[nodiscard]] std::expected<ReplayCityMap, std::string> replay_load_city(const std::string &map_path,
                                                                         const std::string &source_ids_path,
                                                                         std::array<double, 2> centroid);

// A nuPlan scenario (123Drive --no_reindex --emit_metadata: source lane ids, coordinates relative to `centroid`)
// laid over its city: the result has the scenario's agents and traffic controls, moved by (centroid - city centroid)
// in x and y (computed in double, rounded once), agent ids and traffic ids equal to their index, the ego's route and
// the controlled lanes as road indices of the city, and no roads, objects or lane graph. Other agents' routes are
// dropped (only the ego's is used). *city_index is the city, found as the one that holds every lane of the ego's
// route by id with the lane's first point within a millimetre of where the scenario puts it.
[[nodiscard]] std::expected<ScenarioBin, ReplayDropped> replay_join_city(const ScenarioBin &scenario,
                                                                         std::array<double, 2> centroid,
                                                                         std::span<const ReplayCityMap> cities,
                                                                         int *city_index);

// Steps 3's result: the scenario with every stride-th log frame, cut to frame_count frames (agents, traffic states,
// log_length, log_dt); everything else unchanged. Drops a scenario whose log is too short or whose agents differ in
// length.
[[nodiscard]] std::expected<ScenarioBin, ReplayDropped> replay_subsample(const ScenarioBin &scenario,
                                                                         const ReplayTapeOptions &options);

// The map file's roads joined with a scenario laid over it (replay_join_city's result after replay_subsample): the
// file the reference's replay loads for that scenario. The map's own agents, traffic controls and objects are left
// out; its roads, lane graph and tail sections stay.
ScenarioBin replay_compose_oracle(const ScenarioBin &map, const ScenarioBin &scenario);

// The map alone: roads, lane graph and the lane tails of a scenario file, without agents, traffic controls and
// objects (log_length 0, log_dt 0). What the store's map folder holds for a NuRec scene.
ScenarioBin replay_map_only(const ScenarioBin &scenario);

// One scenario ready for the store.
struct ReplayTape {
    std::string id;
    std::string bytes;  // SimReplayTapeHeader and what follows; the writer sets its scenario and map
    uint32_t frame_count = 0;
    uint32_t track_count = 0;
    uint32_t partner_frame_count = 0;  // entries of all frame blocks
    uint32_t max_partner_count = 0;    // most partners in one frame
    uint32_t traffic_count = 0;
    uint32_t route_length = 0;
    int removed_track = -1;            // remove_bad_trajectories' agent, -1: none
};

// The tape of a subsampled scenario (replay_subsample's result; its roads are not read). road_is_lane has one entry
// per road of the tape's map, nonzero for a lane: route and controlled lanes must be lanes of it.
[[nodiscard]] std::expected<ReplayTape, ReplayDropped> replay_make_tape(const ScenarioBin &scenario,
                                                                        std::span<const unsigned char> road_is_lane);

// road_is_lane of a map file.
std::vector<unsigned char> replay_road_is_lane(const ScenarioBin &map);

// FNV-1a 64 of a file's bytes (SimReplayStoreMap.file_hash).
uint64_t replay_file_hash(std::string_view bytes);

// Writes a store: header, the tapes one after another, then the tables. The file appears under its name only when
// replay_store_finish succeeds.
struct ReplayStoreWriter {
    AtomicFileWriter file;
    uint64_t offset = 0;  // bytes written so far
    std::vector<SimReplayStoreMap> maps;
    std::vector<SimReplayStoreDataset> datasets;
    std::vector<SimReplayStoreScenario> scenarios;
    std::string ids;      // SIM_REPLAY_ID_BYTES per scenario
    SimReplayStoreHeader header{};
};

[[nodiscard]] std::expected<ReplayStoreWriter, std::string> replay_store_begin(const std::string &path,
                                                                               const ReplayTapeOptions &options);
// Registers a map file of the store's map folder; returns its index.
[[nodiscard]] std::expected<uint32_t, std::string> replay_store_add_map(ReplayStoreWriter &writer,
                                                                        const std::string &file_name,
                                                                        std::string_view file_bytes,
                                                                        uint32_t road_count);
// The tapes added from now on belong to this dataset. A dataset that ends without a tape is an error at finish.
[[nodiscard]] std::expected<void, std::string> replay_store_begin_dataset(ReplayStoreWriter &writer,
                                                                          std::string_view name);
[[nodiscard]] std::expected<void, std::string> replay_store_add_tape(ReplayStoreWriter &writer, ReplayTape &tape,
                                                                     uint32_t map);
[[nodiscard]] std::expected<void, std::string> replay_store_finish(ReplayStoreWriter &writer);

}  // namespace spc
