#include "cosim/cosim_town.hpp"

#include <cstdint>
#include <cstring>
#include <format>
#include <fstream>
#include <iterator>

namespace spc {

namespace {

// Little-endian reads with a bounds check (struct.unpack("<...") in read_bin).
struct Reader {
    const std::vector<char> &bytes;
    size_t offset = 0;
    std::string error;

    bool take(void *out, size_t count) {
        if (!error.empty()) return false;
        if (count > bytes.size() - offset) {
            error = std::format("the file ends at byte {} inside a record", bytes.size());
            return false;
        }
        std::memcpy(out, bytes.data() + offset, count);
        offset += count;
        return true;
    }
    int32_t i32() {
        int32_t value = 0;
        take(&value, sizeof value);
        return value;
    }
    float f32() {
        float value = 0.0f;
        take(&value, sizeof value);
        return value;
    }
    std::vector<float> f32_array(int32_t count) {
        if (count < 0) {
            if (error.empty()) error = std::format("negative array length {}", count);
            return {};
        }
        std::vector<float> values(static_cast<size_t>(count));
        take(values.data(), values.size() * sizeof(float));
        return values;
    }
    std::vector<int> i32_list() {  // _read_i_list: a count, then the values
        const int32_t count = i32();
        if (count < 0) {
            if (error.empty()) error = std::format("negative list length {}", count);
            return {};
        }
        std::vector<int> values(static_cast<size_t>(count));
        take(values.data(), values.size() * sizeof(int));
        return values;
    }
    void skip(int64_t count) {
        if (count < 0 || static_cast<uint64_t>(count) > bytes.size() - offset) {
            if (error.empty()) error = std::format("the file ends inside a record at byte {}", offset);
            return;
        }
        offset += static_cast<size_t>(count);
    }
};

constexpr int kAgentFloatColumns = 9;  // AGENT_FLOAT_COLUMNS: x, y, z, h, vx, vy, len, wid, hgt

}  // namespace

std::expected<TownMap, std::string> town_map_read(const std::string &path, bool with_agents) {
    std::ifstream file(path, std::ios::binary);
    if (!file) return std::unexpected(std::format("{}: cannot open the map file", path));
    const std::vector<char> bytes((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    Reader reader{bytes, 0, {}};
    const int32_t agent_count = reader.i32();
    const int32_t road_count = reader.i32();
    const int32_t traffic_count = reader.i32();
    reader.i32();  // objects: not read
    if (agent_count < 0 || road_count < 0 || traffic_count < 0) {
        return std::unexpected(std::format("{}: negative record counts in the header", path));
    }
    TownMap map;
    if (with_agents) map.agents.resize(static_cast<size_t>(agent_count));
    for (int32_t i = 0; i < agent_count && reader.error.empty(); ++i) {
        const int32_t agent_id = reader.i32();
        const int32_t type = reader.i32();
        if (agent_id != i) return std::unexpected(std::format("{}: agent id {} != idx {}", path, agent_id, i));
        const int32_t steps = reader.i32();
        if (!with_agents) {
            reader.skip(static_cast<int64_t>(steps) * (kAgentFloatColumns + 1) * 4);  // the float columns and valid
            reader.skip(static_cast<int64_t>(reader.i32()) * 4);                     // route
            reader.skip(4 + 3 * 4 + 4);  // route_gt_len, goal, mark_as_expert
            continue;
        }
        TownAgent &agent = map.agents[static_cast<size_t>(i)];
        agent.type = type;
        for (std::vector<float> *column : {&agent.x, &agent.y, &agent.z, &agent.h, &agent.vx, &agent.vy, &agent.len,
                                           &agent.wid, &agent.hgt}) {
            *column = reader.f32_array(steps);
        }
        agent.valid.resize(agent.x.size());
        reader.take(agent.valid.data(), agent.valid.size() * sizeof(int));
        agent.route = reader.i32_list();
        reader.skip(4 + 3 * 4 + 4);  // route_gt_len, goal, mark_as_expert
    }
    map.roads.resize(static_cast<size_t>(road_count));
    for (int32_t i = 0; i < road_count && reader.error.empty(); ++i) {
        TownRoad &road = map.roads[static_cast<size_t>(i)];
        road.id = reader.i32();
        road.type = reader.i32();
        if (road.id != i) return std::unexpected(std::format("{}: road id {} != idx {}", path, road.id, i));
        const int32_t points = reader.i32();
        road.x = reader.f32_array(points);
        road.y = reader.f32_array(points);
        road.z = reader.f32_array(points);
        reader.f32_array(points);  // headings
        if (0 <= road.type && road.type <= 9) {
            reader.i32_list();  // entry lanes
            reader.i32_list();  // exit lanes
            reader.f32();       // speed limit
            reader.f32();       // length
            reader.f32_array(points);  // cumulative lengths
        }
    }
    map.traffic.resize(static_cast<size_t>(traffic_count));
    for (int32_t i = 0; i < traffic_count && reader.error.empty(); ++i) {
        TownTrafficControl &traffic = map.traffic[static_cast<size_t>(i)];
        const int32_t traffic_id = reader.i32();
        traffic.type = reader.i32();
        if (traffic_id != i) return std::unexpected(std::format("{}: traffic id {} != idx {}", path, traffic_id, i));
        for (float &value : traffic.stop_line) value = reader.f32();
        traffic.heading = reader.f32();
        reader.i32_list();  // states
        traffic.controlled_lanes = reader.i32_list();
    }
    if (!reader.error.empty()) return std::unexpected(std::format("{}: {}", path, reader.error));
    return map;
}

}  // namespace spc
