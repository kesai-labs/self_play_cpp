// The simulator's scenario and map file (.bin) as plain C++ data: a complete reader and a writer.
//
// The simulator loads these files itself (sim/drive/map_data.h load_map_sections). This module exists for the code
// that has to look into them or make new ones: the packer of the log-replay store (replay_pack.hpp) and the tests
// that hand the reference's loader a changed scenario. Reading a file and writing it back gives the file's bytes
// (tests/replay/test_scenario_bin.cpp checks it on every fixture).
//
// Layout (little-endian, 4-byte ints and floats), in file order:
//   header      number of agents, roads, traffic controls, objects
//   agents      id, type, frame count T; x, y, z, heading, vx, vy, length, width, height (T floats each); valid
//               (T ints); route (count, lane ids); route_gt_length; gt_goal x, y, z; mark_as_expert
//   roads       id, type, point count S; x, y, z, heading (S floats each). Lanes (type 0..9) add: entry lanes
//               (count, ids), exit lanes (count, ids), speed_limit, length, cum_lengths (S floats)
//   traffic     id, type, stop_line (6 floats), heading, state count, states, controlled lanes (count, ids)
//   objects     id, type, frame count T, then T * 40 bytes that the simulator skips
//   lane graph  lane count n, lane ids (n), distances (n * n floats, [from][to])
//   metadata    scenario_id (128 bytes), dataset_name (32 bytes), log_length, log_dt, objects_of_interest (count,
//               ids), tracks_to_predict (count, ids)
//   tails       optional and in this order, each needs the ones before it: "TLPHASE1" (junction_id and phase_idx
//               per traffic control), "LANEWID1" (S widths per lane), "SPDZONE1" (speed zone per lane)
//
// Unlike the simulator's loader this reader does not require an element's id to be its index: 123Drive's
// --no_reindex output keeps the source's ids (nuPlan lane ids), which is what the packer joins scenarios to a city
// map by. scenario_bin_is_reindexed tells the two apart.
#pragma once

#include <array>
#include <expected>
#include <string>
#include <string_view>
#include <vector>

namespace spc {

inline constexpr int kScenarioIdBytes = 128;    // Drive.scenario_id
inline constexpr int kDatasetNameBytes = 32;    // Drive.dataset_name
inline constexpr int kTrajectoryStepBytes = 40; // map_data.h TRAJECTORY_STEP_BYTES: 9 floats and the valid flag

// BinAgent.type (sim/drive/constants.h UNKNOWN and VEHICLE; 2 is a pedestrian, 3 a cyclist).
inline constexpr int kAgentTypeUnknown = 0;
inline constexpr int kAgentTypeVehicle = 1;

// datatypes.h is_road_lane: these road types carry the lane record and the lane tails.
inline bool scenario_bin_is_lane_type(int type) { return type >= 0 && type <= 9; }

struct BinAgent {
    int id = 0;
    int type = kAgentTypeUnknown;
    // one value per log frame, all of the same length
    std::vector<float> x, y, z, heading, vx, vy, length, width, height;
    std::vector<int> valid;
    std::vector<int> route;  // lane ids, in driving order; empty: the agent has no route
    int route_gt_length = 0; // stored in the file, unused by the simulator
    std::array<float, 3> gt_goal{};
    int mark_as_expert = 0;
    bool operator==(const BinAgent &) const = default;
};

struct BinRoad {
    int id = 0;
    int type = 0;
    std::vector<float> x, y, z, heading;  // the polyline, all of the same length
    // lanes only (scenario_bin_is_lane_type)
    std::vector<int> entry_lanes, exit_lanes;
    float speed_limit = 0.0f;
    float length = 0.0f;
    std::vector<float> cum_lengths;  // one per point
    std::vector<float> widths;       // "LANEWID1": one per point; empty when the file has no such section
    int speed_zone = -1;             // "SPDZONE1"; -1 when the file has no such section or the lane has no zone
    bool operator==(const BinRoad &) const = default;
};

struct BinTraffic {
    int id = 0;
    int type = 0;                       // constants.h TRAFFIC_CONTROL_TYPE_*: 1 traffic light, 2 stop sign, 3 yield
    std::array<float, 6> stop_line{};   // x1, y1, z1, x2, y2, z2
    float heading = 0.0f;
    std::vector<int> states;            // one per log frame (constants.h TRAFFIC_CONTROL_STATE_*); may be empty
    std::vector<int> controlled_lanes;  // lane ids
    int junction_id = -1;               // "TLPHASE1"; -1 when the file has no such section
    int phase_idx = -1;
    bool operator==(const BinTraffic &) const = default;
};

struct BinObject {
    int id = 0;
    int type = 0;
    int frame_count = 0;
    std::string trajectory;  // frame_count * kTrajectoryStepBytes bytes, as in the file
    bool operator==(const BinObject &) const = default;
};

struct ScenarioBin {
    std::vector<BinAgent> agents;
    std::vector<BinRoad> roads;
    std::vector<BinTraffic> traffic;
    std::vector<BinObject> objects;
    std::vector<int> lane_graph_ids;          // n lane ids
    std::vector<float> lane_graph_distances;  // n * n, [from][to]
    std::array<char, kScenarioIdBytes> scenario_id{};
    std::array<char, kDatasetNameBytes> dataset_name{};
    int log_length = 0;
    float log_dt = 0.0f;
    std::vector<int> objects_of_interest;
    std::vector<int> tracks_to_predict;
    bool has_traffic_phase_section = false;
    bool has_lane_width_section = false;
    bool has_speed_zone_section = false;
    // Value equality of every field (floats by ==: a NaN differs from itself); for tests.
    bool operator==(const ScenarioBin &) const = default;
};

// scenario_id and dataset_name up to their first NUL.
std::string scenario_bin_id(const ScenarioBin &bin);
std::string scenario_bin_dataset(const ScenarioBin &bin);

// The file's content. Errors name the byte offset and what was being read.
[[nodiscard]] std::expected<ScenarioBin, std::string> scenario_bin_parse(std::string_view bytes);
// read_file + scenario_bin_parse; the error starts with the path.
[[nodiscard]] std::expected<ScenarioBin, std::string> scenario_bin_read(const std::string &path);

// The file for this content. Fails when the content has no file form: arrays of one element that differ in length,
// a lane record on a road that is no lane, a tail section without the ones before it.
[[nodiscard]] std::expected<std::string, std::string> scenario_bin_serialize(const ScenarioBin &bin);
// scenario_bin_serialize into a file, written whole (a temporary file renamed over the path).
[[nodiscard]] std::expected<void, std::string> scenario_bin_write(const std::string &path, const ScenarioBin &bin);

// True when every agent's, road's and traffic control's id is its index, which the simulator's loader requires.
bool scenario_bin_is_reindexed(const ScenarioBin &bin);

// The scenario with every stride-th log frame: frames 0, stride, 2 * stride, ... of every agent and of every
// traffic control's states, log_dt times stride (in float, as a reader of the result computes with it) and
// log_length divided by stride, rounded up. Roads, routes, objects and everything else are unchanged. stride >= 1.
ScenarioBin scenario_bin_subsample(const ScenarioBin &bin, int stride);

}  // namespace spc
