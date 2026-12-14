// A town's map file as the co-sim's frame calibration and light mapping read it: the port of the part of PufferDrive
// data_utils/mirror_map_bin.py read_bin that carla_bridge.py uses (roads: id, type, points; traffic controls: type,
// stop line, heading, controlled lanes), and the logged agents that alpasim-training's bin_io.read_bin gives the
// AlpaSim teacher. The simulator loads the same file on its own (map_data.h); these are the
// file's float32 values as read_bin returns them.
#pragma once

#include <array>
#include <expected>
#include <string>
#include <vector>

namespace spc {

struct TownRoad {
    int id = 0;
    int type = 0;                // 0..9: lanes (mirror_map_bin._is_lane); others are edges and lines
    std::vector<float> x, y, z;  // the polyline, S points
    std::vector<int> exits{};    // lanes only: the road ids of the lanes it leads into
};

struct TownTrafficControl {
    int type = 0;                         // 1 traffic light, 2 stop sign, ... (constants.h TRAFFIC_CONTROL_TYPE_*)
    std::array<float, 6> stop_line{};     // x1, y1, z1, x2, y2, z2
    float heading = 0.0f;                 // travel direction across the line (rad)
    std::vector<int> controlled_lanes;    // road ids
};

// One logged agent (read_bin's agents[i]): its float columns and valid flags, one value per log step, and its route.
struct TownAgent {
    int type = 0;                                        // 1 vehicle, 2 pedestrian, 3 cyclist (0: unknown)
    std::vector<float> x, y, z, h, vx, vy, len, wid, hgt;  // z: the box bottom; h: heading (rad)
    std::vector<int> valid;
    std::vector<int> route;  // road ids of the agent's route lanes
};

struct TownMap {
    std::vector<TownAgent> agents;               // index = agent id; read only with with_agents
    std::vector<TownRoad> roads;                 // index = road id
    std::vector<TownTrafficControl> traffic;     // index = element id
};

// Reads the header, the logged agents (skipped unless with_agents: the AlpaSim driver's goals and ghost read the
// ego's log), the roads and the traffic controls; the rest of the file is not read. Every record's id must be its
// index (read_bin asserts that).
std::expected<TownMap, std::string> town_map_read(const std::string &path, bool with_agents = false);

}  // namespace spc
