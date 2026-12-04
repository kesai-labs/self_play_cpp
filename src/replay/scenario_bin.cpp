// Reader and writer of the simulator's .bin files; see scenario_bin.hpp for the layout.
#include "replay/scenario_bin.hpp"

#include "io/file_util.hpp"

#include <bit>
#include <cstdint>
#include <cstring>
#include <format>
#include <limits>

namespace spc {

static_assert(std::endian::native == std::endian::little, "the .bin format is little-endian and read with memcpy");
static_assert(sizeof(int) == 4 && sizeof(float) == 4, "the .bin format has 4-byte ints and floats");

namespace {

constexpr std::string_view kTrafficPhaseTag = "TLPHASE1";
constexpr std::string_view kLaneWidthTag = "LANEWID1";
constexpr std::string_view kSpeedZoneTag = "SPDZONE1";
constexpr size_t kTagBytes = 8;

// ---- reading

// A read position in the file's bytes. The first failed read sets `error` and every later read does nothing, so a
// caller checks once after a group of reads.
struct Reader {
    std::string_view bytes;
    size_t position = 0;
    std::string error;

    bool failed() const { return !error.empty(); }
    size_t remaining() const { return bytes.size() - position; }
    void fail(const std::string &what) {
        if (error.empty()) error = std::format("offset {}: {}", position, what);
    }
};

void read_raw(Reader &reader, void *destination, size_t size, const char *what) {
    if (reader.failed()) return;
    if (size > reader.remaining()) {
        reader.fail(std::format("the file ends inside {} ({} bytes needed, {} left)", what, size, reader.remaining()));
        return;
    }
    std::memcpy(destination, reader.bytes.data() + reader.position, size);
    reader.position += size;
}

int read_int(Reader &reader, const char *what) {
    int value = 0;
    read_raw(reader, &value, sizeof value, what);
    return value;
}

float read_float(Reader &reader, const char *what) {
    float value = 0.0f;
    read_raw(reader, &value, sizeof value, what);
    return value;
}

// `count` 4-byte values; a count that is negative or larger than the rest of the file fails.
template <class Value>
void read_array(Reader &reader, std::vector<Value> &values, long long count, const char *what) {
    if (reader.failed()) return;
    if (count < 0 || static_cast<unsigned long long>(count) > reader.remaining() / sizeof(Value)) {
        reader.fail(std::format("{}: {} values do not fit the rest of the file ({} bytes)", what, count,
                                reader.remaining()));
        return;
    }
    values.resize(static_cast<size_t>(count));
    read_raw(reader, values.data(), static_cast<size_t>(count) * sizeof(Value), what);
}

// A count followed by that many ints; a count <= 0 is an empty array (map_data.h read_counted_int_array).
void read_counted_ints(Reader &reader, std::vector<int> &values, const char *what) {
    const int count = read_int(reader, what);
    values.clear();
    if (count > 0) read_array(reader, values, count, what);
}

void read_agent(Reader &reader, BinAgent &agent) {
    agent.id = read_int(reader, "an agent's id");
    agent.type = read_int(reader, "an agent's type");
    const int frames = read_int(reader, "an agent's frame count");
    std::vector<float> *const columns[] = {&agent.x,  &agent.y,      &agent.z,     &agent.heading, &agent.vx,
                                           &agent.vy, &agent.length, &agent.width, &agent.height};
    for (std::vector<float> *column : columns) read_array(reader, *column, frames, "an agent's trajectory");
    read_array(reader, agent.valid, frames, "an agent's valid flags");
    read_counted_ints(reader, agent.route, "an agent's route");
    agent.route_gt_length = read_int(reader, "an agent's route_gt_length");
    for (float &value : agent.gt_goal) value = read_float(reader, "an agent's gt_goal");
    agent.mark_as_expert = read_int(reader, "an agent's mark_as_expert");
}

void read_road(Reader &reader, BinRoad &road) {
    road.id = read_int(reader, "a road's id");
    road.type = read_int(reader, "a road's type");
    const int points = read_int(reader, "a road's point count");
    std::vector<float> *const columns[] = {&road.x, &road.y, &road.z, &road.heading};
    for (std::vector<float> *column : columns) read_array(reader, *column, points, "a road's points");
    if (!scenario_bin_is_lane_type(road.type)) return;
    read_counted_ints(reader, road.entry_lanes, "a lane's entry lanes");
    read_counted_ints(reader, road.exit_lanes, "a lane's exit lanes");
    road.speed_limit = read_float(reader, "a lane's speed_limit");
    road.length = read_float(reader, "a lane's length");
    read_array(reader, road.cum_lengths, points, "a lane's cum_lengths");
}

void read_traffic(Reader &reader, BinTraffic &traffic) {
    traffic.id = read_int(reader, "a traffic control's id");
    traffic.type = read_int(reader, "a traffic control's type");
    for (float &value : traffic.stop_line) value = read_float(reader, "a traffic control's stop line");
    traffic.heading = read_float(reader, "a traffic control's heading");
    const int states = read_int(reader, "a traffic control's state count");
    read_array(reader, traffic.states, states, "a traffic control's states");
    read_counted_ints(reader, traffic.controlled_lanes, "a traffic control's controlled lanes");
}

void read_object(Reader &reader, BinObject &object) {
    object.id = read_int(reader, "an object's id");
    object.type = read_int(reader, "an object's type");
    object.frame_count = read_int(reader, "an object's frame count");
    if (reader.failed()) return;
    if (object.frame_count < 0
        || static_cast<unsigned long long>(object.frame_count) > reader.remaining() / kTrajectoryStepBytes) {
        reader.fail(std::format("an object's trajectory of {} frames does not fit the rest of the file",
                                object.frame_count));
        return;
    }
    object.trajectory.resize(static_cast<size_t>(object.frame_count) * kTrajectoryStepBytes);
    read_raw(reader, object.trajectory.data(), object.trajectory.size(), "an object's trajectory");
}

// The next tail section's tag: true when it is `tag`, false at the end of the file; anything else fails.
bool read_tail_tag(Reader &reader, std::string_view tag) {
    if (reader.failed() || reader.remaining() == 0) return false;
    char found[kTagBytes] = {};
    read_raw(reader, found, kTagBytes, "a tail section's tag");
    if (reader.failed()) return false;
    if (std::string_view(found, kTagBytes) != tag) {
        reader.position -= kTagBytes;
        reader.fail(std::format("expected the end of the file or the section {}", tag));
        return false;
    }
    return true;
}

// A header count: non-negative, and no larger than the 4-byte ids the rest of the file could hold.
size_t header_count(Reader &reader, int count, const char *what) {
    if (reader.failed()) return 0;
    if (count < 0 || static_cast<size_t>(count) > reader.remaining() / sizeof(int)) {
        reader.fail(std::format("the header's {} count {} does not fit the file", what, count));
        return 0;
    }
    return static_cast<size_t>(count);
}

// ---- writing

void write_raw(std::string &out, const void *source, size_t size) {
    out.append(static_cast<const char *>(source), size);
}

void write_int(std::string &out, int value) { write_raw(out, &value, sizeof value); }
void write_float(std::string &out, float value) { write_raw(out, &value, sizeof value); }

template <class Value>
void write_array(std::string &out, const std::vector<Value> &values) {
    write_raw(out, values.data(), values.size() * sizeof(Value));
}

void write_counted_ints(std::string &out, const std::vector<int> &values) {
    write_int(out, static_cast<int>(values.size()));
    write_array(out, values);
}

std::string up_to_nul(const char *text, size_t capacity) {
    return std::string(text, strnlen(text, capacity));
}

}  // namespace

std::string scenario_bin_id(const ScenarioBin &bin) {
    return up_to_nul(bin.scenario_id.data(), bin.scenario_id.size());
}

std::string scenario_bin_dataset(const ScenarioBin &bin) {
    return up_to_nul(bin.dataset_name.data(), bin.dataset_name.size());
}

std::expected<ScenarioBin, std::string> scenario_bin_parse(std::string_view bytes) {
    Reader reader;
    reader.bytes = bytes;
    ScenarioBin bin;
    const int agent_count = read_int(reader, "the header");
    const int road_count = read_int(reader, "the header");
    const int traffic_count = read_int(reader, "the header");
    const int object_count = read_int(reader, "the header");
    bin.agents.resize(header_count(reader, agent_count, "agent"));
    bin.roads.resize(header_count(reader, road_count, "road"));
    bin.traffic.resize(header_count(reader, traffic_count, "traffic control"));
    bin.objects.resize(header_count(reader, object_count, "object"));
    for (BinAgent &agent : bin.agents) read_agent(reader, agent);
    for (BinRoad &road : bin.roads) read_road(reader, road);
    for (BinTraffic &traffic : bin.traffic) read_traffic(reader, traffic);
    for (BinObject &object : bin.objects) read_object(reader, object);

    const int lane_count = read_int(reader, "the lane graph's lane count");
    if (lane_count > 0) {
        read_array(reader, bin.lane_graph_ids, lane_count, "the lane graph's lane ids");
        read_array(reader, bin.lane_graph_distances, static_cast<long long>(lane_count) * lane_count,
                   "the lane graph's distances");
    }
    read_raw(reader, bin.scenario_id.data(), bin.scenario_id.size(), "scenario_id");
    read_raw(reader, bin.dataset_name.data(), bin.dataset_name.size(), "dataset_name");
    bin.log_length = read_int(reader, "log_length");
    bin.log_dt = read_float(reader, "log_dt");
    read_counted_ints(reader, bin.objects_of_interest, "objects_of_interest");
    read_counted_ints(reader, bin.tracks_to_predict, "tracks_to_predict");

    bin.has_traffic_phase_section = read_tail_tag(reader, kTrafficPhaseTag);
    if (bin.has_traffic_phase_section) {
        for (BinTraffic &traffic : bin.traffic) {
            traffic.junction_id = read_int(reader, "a traffic control's junction_id");
            traffic.phase_idx = read_int(reader, "a traffic control's phase_idx");
        }
    }
    bin.has_lane_width_section = read_tail_tag(reader, kLaneWidthTag);
    if (bin.has_lane_width_section) {
        for (BinRoad &road : bin.roads) {
            if (scenario_bin_is_lane_type(road.type)) {
                read_array(reader, road.widths, static_cast<long long>(road.x.size()), "a lane's widths");
            }
        }
    }
    bin.has_speed_zone_section = read_tail_tag(reader, kSpeedZoneTag);
    if (bin.has_speed_zone_section) {
        for (BinRoad &road : bin.roads) {
            if (scenario_bin_is_lane_type(road.type)) road.speed_zone = read_int(reader, "a lane's speed zone");
        }
    }
    if (!reader.failed() && reader.remaining() != 0) {
        reader.fail(std::format("{} bytes after the last section", reader.remaining()));
    }
    if (reader.failed()) return std::unexpected(reader.error);
    return bin;
}

std::expected<ScenarioBin, std::string> scenario_bin_read(const std::string &path) {
    const std::expected<std::string, std::string> bytes = read_file(path);
    if (!bytes) return std::unexpected(bytes.error());
    std::expected<ScenarioBin, std::string> bin = scenario_bin_parse(*bytes);
    if (!bin) return std::unexpected(std::format("{}: {}", path, bin.error()));
    return bin;
}

std::expected<std::string, std::string> scenario_bin_serialize(const ScenarioBin &bin) {
    constexpr size_t kIntMax = static_cast<size_t>(std::numeric_limits<int>::max());
    if (bin.agents.size() > kIntMax || bin.roads.size() > kIntMax || bin.traffic.size() > kIntMax
        || bin.objects.size() > kIntMax) {
        return std::unexpected("more elements of one kind than an int counts");
    }
    if (bin.has_lane_width_section && !bin.has_traffic_phase_section) {
        return std::unexpected("the lane-width section needs the traffic-phase section before it");
    }
    if (bin.has_speed_zone_section && !bin.has_lane_width_section) {
        return std::unexpected("the speed-zone section needs the lane-width section before it");
    }
    std::string out;
    write_int(out, static_cast<int>(bin.agents.size()));
    write_int(out, static_cast<int>(bin.roads.size()));
    write_int(out, static_cast<int>(bin.traffic.size()));
    write_int(out, static_cast<int>(bin.objects.size()));
    for (size_t index = 0; index < bin.agents.size(); ++index) {
        const BinAgent &agent = bin.agents[index];
        const size_t frames = agent.x.size();
        const std::vector<float> *const columns[] = {&agent.x,  &agent.y,      &agent.z,     &agent.heading, &agent.vx,
                                                     &agent.vy, &agent.length, &agent.width, &agent.height};
        for (const std::vector<float> *column : columns) {
            if (column->size() != frames) {
                return std::unexpected(std::format("agent {}: trajectory arrays differ in length", index));
            }
        }
        if (agent.valid.size() != frames) {
            return std::unexpected(
                std::format("agent {}: {} valid flags for {} frames", index, agent.valid.size(), frames));
        }
        write_int(out, agent.id);
        write_int(out, agent.type);
        write_int(out, static_cast<int>(frames));
        for (const std::vector<float> *column : columns) write_array(out, *column);
        write_array(out, agent.valid);
        write_counted_ints(out, agent.route);
        write_int(out, agent.route_gt_length);
        for (float value : agent.gt_goal) write_float(out, value);
        write_int(out, agent.mark_as_expert);
    }
    for (size_t index = 0; index < bin.roads.size(); ++index) {
        const BinRoad &road = bin.roads[index];
        const size_t points = road.x.size();
        const bool is_lane = scenario_bin_is_lane_type(road.type);
        if (road.y.size() != points || road.z.size() != points || road.heading.size() != points) {
            return std::unexpected(std::format("road {}: point arrays differ in length", index));
        }
        if (is_lane && road.cum_lengths.size() != points) {
            return std::unexpected(
                std::format("road {}: {} cum_lengths for {} points", index, road.cum_lengths.size(), points));
        }
        if (!is_lane && (!road.entry_lanes.empty() || !road.exit_lanes.empty() || !road.cum_lengths.empty()
                         || !road.widths.empty() || road.speed_zone != -1)) {
            return std::unexpected(std::format("road {} of type {} is no lane but has lane data", index, road.type));
        }
        if (is_lane && bin.has_lane_width_section && road.widths.size() != points) {
            return std::unexpected(std::format("road {}: {} widths for {} points", index, road.widths.size(), points));
        }
        if (is_lane && !bin.has_lane_width_section && !road.widths.empty()) {
            return std::unexpected(std::format("road {} has widths but the file has no lane-width section", index));
        }
        if (is_lane && !bin.has_speed_zone_section && road.speed_zone != -1) {
            return std::unexpected(
                std::format("road {} has a speed zone but the file has no speed-zone section", index));
        }
        write_int(out, road.id);
        write_int(out, road.type);
        write_int(out, static_cast<int>(points));
        write_array(out, road.x);
        write_array(out, road.y);
        write_array(out, road.z);
        write_array(out, road.heading);
        if (!is_lane) continue;
        write_counted_ints(out, road.entry_lanes);
        write_counted_ints(out, road.exit_lanes);
        write_float(out, road.speed_limit);
        write_float(out, road.length);
        write_array(out, road.cum_lengths);
    }
    for (size_t index = 0; index < bin.traffic.size(); ++index) {
        const BinTraffic &traffic = bin.traffic[index];
        if (!bin.has_traffic_phase_section && (traffic.junction_id != -1 || traffic.phase_idx != -1)) {
            return std::unexpected(
                std::format("traffic control {} has a junction but the file has no traffic-phase section", index));
        }
        write_int(out, traffic.id);
        write_int(out, traffic.type);
        for (float value : traffic.stop_line) write_float(out, value);
        write_float(out, traffic.heading);
        write_counted_ints(out, traffic.states);
        write_counted_ints(out, traffic.controlled_lanes);
    }
    for (size_t index = 0; index < bin.objects.size(); ++index) {
        const BinObject &object = bin.objects[index];
        if (object.frame_count < 0
            || object.trajectory.size() != static_cast<size_t>(object.frame_count) * kTrajectoryStepBytes) {
            return std::unexpected(std::format("object {}: {} trajectory bytes for {} frames", index,
                                               object.trajectory.size(), object.frame_count));
        }
        write_int(out, object.id);
        write_int(out, object.type);
        write_int(out, object.frame_count);
        out.append(object.trajectory);
    }
    const size_t lanes = bin.lane_graph_ids.size();
    if (bin.lane_graph_distances.size() != lanes * lanes) {
        return std::unexpected(
            std::format("the lane graph has {} lanes and {} distances", lanes, bin.lane_graph_distances.size()));
    }
    write_int(out, static_cast<int>(lanes));
    write_array(out, bin.lane_graph_ids);
    write_array(out, bin.lane_graph_distances);
    write_raw(out, bin.scenario_id.data(), bin.scenario_id.size());
    write_raw(out, bin.dataset_name.data(), bin.dataset_name.size());
    write_int(out, bin.log_length);
    write_float(out, bin.log_dt);
    write_counted_ints(out, bin.objects_of_interest);
    write_counted_ints(out, bin.tracks_to_predict);
    if (bin.has_traffic_phase_section) {
        out.append(kTrafficPhaseTag);
        for (const BinTraffic &traffic : bin.traffic) {
            write_int(out, traffic.junction_id);
            write_int(out, traffic.phase_idx);
        }
    }
    if (bin.has_lane_width_section) {
        out.append(kLaneWidthTag);
        for (const BinRoad &road : bin.roads) {
            if (scenario_bin_is_lane_type(road.type)) write_array(out, road.widths);
        }
    }
    if (bin.has_speed_zone_section) {
        out.append(kSpeedZoneTag);
        for (const BinRoad &road : bin.roads) {
            if (scenario_bin_is_lane_type(road.type)) write_int(out, road.speed_zone);
        }
    }
    return out;
}

std::expected<void, std::string> scenario_bin_write(const std::string &path, const ScenarioBin &bin) {
    const std::expected<std::string, std::string> bytes = scenario_bin_serialize(bin);
    if (!bytes) return std::unexpected(std::format("{}: {}", path, bytes.error()));
    std::expected<AtomicFileWriter, std::string> writer = atomic_file_begin(path);
    if (!writer) return std::unexpected(writer.error());
    if (auto written = write_all(writer->file_descriptor, bytes->data(), bytes->size(), path); !written) {
        atomic_file_abort(*writer);
        return std::unexpected(written.error());
    }
    return atomic_file_commit(*writer);
}

bool scenario_bin_is_reindexed(const ScenarioBin &bin) {
    for (size_t index = 0; index < bin.agents.size(); ++index) {
        if (bin.agents[index].id != static_cast<int>(index)) return false;
    }
    for (size_t index = 0; index < bin.roads.size(); ++index) {
        if (bin.roads[index].id != static_cast<int>(index)) return false;
    }
    for (size_t index = 0; index < bin.traffic.size(); ++index) {
        if (bin.traffic[index].id != static_cast<int>(index)) return false;
    }
    return true;
}

namespace {

template <class Value>
void keep_every(std::vector<Value> &values, size_t stride) {
    size_t kept = 0;
    for (size_t frame = 0; frame < values.size(); frame += stride) values[kept++] = values[frame];
    values.resize(kept);
}

}  // namespace

ScenarioBin scenario_bin_subsample(const ScenarioBin &bin, int stride) {
    ScenarioBin result = bin;
    if (stride <= 1) return result;
    const size_t step = static_cast<size_t>(stride);
    for (BinAgent &agent : result.agents) {
        std::vector<float> *const columns[] = {&agent.x,  &agent.y,      &agent.z,     &agent.heading, &agent.vx,
                                               &agent.vy, &agent.length, &agent.width, &agent.height};
        for (std::vector<float> *column : columns) keep_every(*column, step);
        keep_every(agent.valid, step);
    }
    for (BinTraffic &traffic : result.traffic) keep_every(traffic.states, step);
    result.log_length = bin.log_length > 0 ? (bin.log_length + stride - 1) / stride : bin.log_length;
    result.log_dt = bin.log_dt * static_cast<float>(stride);
    return result;
}

}  // namespace spc
