#include "replay/replay_store.hpp"

#include "sim/sim_api.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <format>
#include <unistd.h>

namespace spc {

namespace {

std::unexpected<ReplayDropped> dropped(ReplayDrop reason, std::string detail) {
    return std::unexpected(ReplayDropped{reason, std::move(detail)});
}

bool all_finite(std::initializer_list<float> values) {
    for (float value : values) {
        if (!std::isfinite(value)) return false;
    }
    return true;
}

// The float columns of an agent's log, in the file's order (and the tape's ego log's).
std::array<const std::vector<float> *, SIM_REPLAY_EGO_FLOAT_ARRAYS> float_columns(const BinAgent &agent) {
    return {&agent.x, &agent.y, &agent.z, &agent.heading, &agent.vx, &agent.vy, &agent.length, &agent.width,
            &agent.height};
}
std::array<std::vector<float> *, SIM_REPLAY_EGO_FLOAT_ARRAYS> float_columns(BinAgent &agent) {
    return {&agent.x, &agent.y, &agent.z, &agent.heading, &agent.vx, &agent.vy, &agent.length, &agent.width,
            &agent.height};
}

uint64_t align_up(uint64_t value, uint64_t alignment) {
    return (value + alignment - 1) / alignment * alignment;
}

template <class Value>
void put(std::string &bytes, uint64_t offset, const Value *values, size_t count) {
    if (count == 0) return;  // an empty vector's data() may be null
    std::memcpy(bytes.data() + offset, values, count * sizeof(Value));
}

bool is_lane_of(std::span<const unsigned char> road_is_lane, int road) {
    return road >= 0 && static_cast<size_t>(road) < road_is_lane.size() && road_is_lane[static_cast<size_t>(road)];
}

}  // namespace

const char *replay_drop_name(ReplayDrop reason) {
    switch (reason) {
        case ReplayDrop::unreadable: return "unreadable";
        case ReplayDrop::not_reindexed: return "not_reindexed";
        case ReplayDrop::no_agents: return "no_agents";
        case ReplayDrop::ego_route: return "ego_route";
        case ReplayDrop::too_short: return "too_short";
        case ReplayDrop::frame_count: return "frame_count";
        case ReplayDrop::valid_flag: return "valid_flag";
        case ReplayDrop::ego_invalid: return "ego_invalid";
        case ReplayDrop::ego_type: return "ego_type";
        case ReplayDrop::not_finite: return "not_finite";
        case ReplayDrop::invalid_position: return "invalid_position";
        case ReplayDrop::traffic_lane: return "traffic_lane";
        case ReplayDrop::too_many_tracks: return "too_many_tracks";
        case ReplayDrop::city_not_found: return "city_not_found";
        case ReplayDrop::simulator: return "simulator";
        case ReplayDrop::count: break;
    }
    return "unknown";
}

std::expected<ReplayCityMap, std::string> replay_load_city(const std::string &map_path,
                                                           const std::string &source_ids_path,
                                                           std::array<double, 2> centroid) {
    std::expected<ScenarioBin, std::string> map = scenario_bin_read(map_path);
    if (!map) return std::unexpected(map.error());
    std::expected<ScenarioBin, std::string> source = scenario_bin_read(source_ids_path);
    if (!source) return std::unexpected(source.error());
    if (!scenario_bin_is_reindexed(*map)) {
        return std::unexpected(map_path + ": an element's id is not its index (the simulator cannot load it)");
    }
    if (map->roads.size() != source->roads.size()) {
        return std::unexpected(std::format("{} has {} roads, {} has {}", map_path, map->roads.size(), source_ids_path,
                                           source->roads.size()));
    }
    ReplayCityMap city;
    city.file_name = std::filesystem::path(map_path).filename().string();
    city.centroid = centroid;
    for (size_t index = 0; index < map->roads.size(); ++index) {
        const BinRoad &road = map->roads[index];
        const BinRoad &with_source_id = source->roads[index];
        if (road.type != with_source_id.type || road.x != with_source_id.x || road.y != with_source_id.y
            || road.z != with_source_id.z || road.heading != with_source_id.heading) {
            return std::unexpected(
                std::format("road {} of {} is not road {} of {}", index, map_path, index, source_ids_path));
        }
        if (!scenario_bin_is_lane_type(road.type)) continue;
        if (!city.lane_index.emplace(with_source_id.id, static_cast<int>(index)).second) {
            return std::unexpected(
                std::format("{}: two lanes have the source id {}", source_ids_path, with_source_id.id));
        }
    }
    city.map = std::move(*map);
    return city;
}

std::expected<ScenarioBin, ReplayDropped> replay_join_city(const ScenarioBin &scenario, std::array<double, 2> centroid,
                                                           std::span<const ReplayCityMap> cities, int *city_index) {
    *city_index = -1;
    if (scenario.agents.empty()) return dropped(ReplayDrop::no_agents, "the file has no agent");
    const BinAgent &ego = scenario.agents[0];
    if (ego.route.empty()) return dropped(ReplayDrop::ego_route, "the ego has no route");

    // The scenario's own copy of each route lane, to compare its place with the city's.
    std::vector<const BinRoad *> route_roads(ego.route.size(), nullptr);
    for (const BinRoad &road : scenario.roads) {
        if (!scenario_bin_is_lane_type(road.type) || road.x.empty()) continue;
        for (size_t step = 0; step < ego.route.size(); ++step) {
            if (ego.route[step] == road.id) route_roads[step] = &road;
        }
    }

    constexpr double tolerance_m = 1e-3;
    int found = -1;
    std::string why = "no city has every lane of the route";
    for (size_t candidate = 0; candidate < cities.size(); ++candidate) {
        const ReplayCityMap &city = cities[candidate];
        const double shift_x = centroid[0] - city.centroid[0];
        const double shift_y = centroid[1] - city.centroid[1];
        bool has_all = true;
        int confirmed = 0;
        for (size_t step = 0; step < ego.route.size() && has_all; ++step) {
            const auto entry = city.lane_index.find(ego.route[step]);
            if (entry == city.lane_index.end()) {
                has_all = false;
                break;
            }
            if (route_roads[step] == nullptr) continue;
            const BinRoad &in_city = city.map.roads[static_cast<size_t>(entry->second)];
            const double x = static_cast<double>(route_roads[step]->x[0]) + shift_x;
            const double y = static_cast<double>(route_roads[step]->y[0]) + shift_y;
            if (in_city.x.empty() || !(std::abs(x - static_cast<double>(in_city.x[0])) <= tolerance_m)
                || !(std::abs(y - static_cast<double>(in_city.y[0])) <= tolerance_m)) {
                has_all = false;
                why = std::format("lane {} is not where {} has it", ego.route[step], city.file_name);
                break;
            }
            ++confirmed;
        }
        if (!has_all) continue;
        if (confirmed == 0) {
            why = "the scenario holds no lane of its route to place it by";
            continue;
        }
        if (found >= 0) {
            return dropped(ReplayDrop::city_not_found,
                           std::format("the route fits {} and {}", cities[static_cast<size_t>(found)].file_name,
                                       city.file_name));
        }
        found = static_cast<int>(candidate);
    }
    if (found < 0) return dropped(ReplayDrop::city_not_found, why);

    const ReplayCityMap &city = cities[static_cast<size_t>(found)];
    const double shift_x = centroid[0] - city.centroid[0];
    const double shift_y = centroid[1] - city.centroid[1];
    const auto moved_x = [shift_x](float x) { return static_cast<float>(static_cast<double>(x) + shift_x); };
    const auto moved_y = [shift_y](float y) { return static_cast<float>(static_cast<double>(y) + shift_y); };

    ScenarioBin joined;
    joined.scenario_id = scenario.scenario_id;
    joined.dataset_name = scenario.dataset_name;
    joined.log_length = scenario.log_length;
    joined.log_dt = scenario.log_dt;
    joined.has_traffic_phase_section = scenario.has_traffic_phase_section;
    joined.agents = scenario.agents;
    for (size_t index = 0; index < joined.agents.size(); ++index) {
        BinAgent &agent = joined.agents[index];
        agent.id = static_cast<int>(index);
        const size_t frames = std::min({agent.x.size(), agent.y.size(), agent.valid.size()});
        for (size_t frame = 0; frame < frames; ++frame) {
            if (agent.valid[frame] == 0) continue;  // an invalid frame's numbers are not a pose
            agent.x[frame] = moved_x(agent.x[frame]);
            agent.y[frame] = moved_y(agent.y[frame]);
        }
        agent.gt_goal[0] = moved_x(agent.gt_goal[0]);
        agent.gt_goal[1] = moved_y(agent.gt_goal[1]);
        if (index != 0) {
            agent.route.clear();  // source lane ids; only the ego's route is used
            agent.route_gt_length = 0;
        }
    }
    for (int &lane : joined.agents[0].route) lane = city.lane_index.at(lane);
    joined.traffic = scenario.traffic;
    for (size_t index = 0; index < joined.traffic.size(); ++index) {
        BinTraffic &traffic = joined.traffic[index];
        traffic.id = static_cast<int>(index);
        traffic.stop_line[0] = moved_x(traffic.stop_line[0]);
        traffic.stop_line[1] = moved_y(traffic.stop_line[1]);
        traffic.stop_line[3] = moved_x(traffic.stop_line[3]);
        traffic.stop_line[4] = moved_y(traffic.stop_line[4]);
        for (int &lane : traffic.controlled_lanes) {
            const auto entry = city.lane_index.find(lane);
            if (entry == city.lane_index.end()) {
                return dropped(ReplayDrop::traffic_lane, std::format("traffic control {} controls lane {}, which {} "
                                                                     "does not have",
                                                                     index, lane, city.file_name));
            }
            lane = entry->second;
        }
    }
    *city_index = found;
    return joined;
}

std::expected<ScenarioBin, ReplayDropped> replay_subsample(const ScenarioBin &scenario,
                                                           const ReplayTapeOptions &options) {
    if (scenario.agents.empty()) return dropped(ReplayDrop::no_agents, "the file has no agent");
    const size_t log_frames = scenario.agents[0].x.size();
    for (size_t index = 0; index < scenario.agents.size(); ++index) {
        const BinAgent &agent = scenario.agents[index];
        for (const std::vector<float> *column : float_columns(agent)) {
            if (column->size() != log_frames) {
                return dropped(ReplayDrop::frame_count,
                               std::format("agent {} has {} frames, agent 0 has {}", index, column->size(),
                                           log_frames));
            }
        }
        if (agent.valid.size() != log_frames) {
            return dropped(ReplayDrop::frame_count,
                           std::format("agent {} has {} valid flags for {} frames", index, agent.valid.size(),
                                       log_frames));
        }
    }
    for (size_t index = 0; index < scenario.traffic.size(); ++index) {
        const size_t states = scenario.traffic[index].states.size();
        if (states != 0 && states != log_frames) {
            return dropped(ReplayDrop::frame_count,
                           std::format("traffic control {} has {} states for {} frames", index, states, log_frames));
        }
    }
    const size_t tape_frames = static_cast<size_t>(options.frame_count);
    const size_t needed = (tape_frames - 1) * static_cast<size_t>(options.stride) + 1;
    if (log_frames < needed) {
        return dropped(ReplayDrop::too_short, std::format("{} log frames, {} tape frames at stride {} need {}",
                                                          log_frames, tape_frames, options.stride, needed));
    }
    ScenarioBin result = scenario_bin_subsample(scenario, options.stride);
    for (BinAgent &agent : result.agents) {
        for (std::vector<float> *column : float_columns(agent)) column->resize(tape_frames);
        agent.valid.resize(tape_frames);
    }
    for (BinTraffic &traffic : result.traffic) {
        if (!traffic.states.empty()) traffic.states.resize(tape_frames);
    }
    result.log_length = options.frame_count;
    return result;
}

ScenarioBin replay_compose_oracle(const ScenarioBin &map, const ScenarioBin &scenario) {
    ScenarioBin oracle = map;
    oracle.agents = scenario.agents;
    oracle.traffic = scenario.traffic;
    oracle.objects.clear();
    oracle.scenario_id = scenario.scenario_id;
    oracle.dataset_name = scenario.dataset_name;
    oracle.log_length = scenario.log_length;
    oracle.log_dt = scenario.log_dt;
    oracle.objects_of_interest.clear();
    oracle.tracks_to_predict.clear();
    // a tail section needs the ones before it
    oracle.has_traffic_phase_section = scenario.has_traffic_phase_section || map.has_traffic_phase_section
                                       || map.has_lane_width_section || map.has_speed_zone_section;
    return oracle;
}

ScenarioBin replay_map_only(const ScenarioBin &scenario) {
    ScenarioBin map = scenario;
    map.agents.clear();
    map.traffic.clear();
    map.objects.clear();
    map.objects_of_interest.clear();
    map.tracks_to_predict.clear();
    map.log_length = 0;
    map.log_dt = 0.0f;
    return map;
}

std::vector<unsigned char> replay_road_is_lane(const ScenarioBin &map) {
    std::vector<unsigned char> is_lane(map.roads.size());
    for (size_t index = 0; index < map.roads.size(); ++index) {
        is_lane[index] = scenario_bin_is_lane_type(map.roads[index].type) ? 1 : 0;
    }
    return is_lane;
}

uint64_t replay_file_hash(std::string_view bytes) {
    uint64_t hash = UINT64_C(14695981039346656037);
    for (const char byte : bytes) {
        hash ^= static_cast<unsigned char>(byte);
        hash *= UINT64_C(1099511628211);
    }
    return hash;
}

std::expected<ReplayTape, ReplayDropped> replay_make_tape(const ScenarioBin &scenario,
                                                          std::span<const unsigned char> road_is_lane) {
    if (scenario.agents.empty()) return dropped(ReplayDrop::no_agents, "the file has no agent");
    const size_t track_count = scenario.agents.size();
    if (track_count > SIM_REPLAY_MAX_TRACKS) {
        return dropped(ReplayDrop::too_many_tracks, std::format("{} agents", track_count));
    }
    const size_t frames = scenario.agents[0].x.size();
    if (frames < 2 || frames > SIM_REPLAY_MAX_FRAMES) {
        return dropped(ReplayDrop::too_short, std::format("a tape needs 2 to {} frames, got {}",
                                                          SIM_REPLAY_MAX_FRAMES, frames));
    }
    // Where the simulator parks invalid agents; a valid pose in that corner of the plane could meet them.
    const float parked = sim_replay_invalid_position();
    for (size_t index = 0; index < track_count; ++index) {
        const BinAgent &agent = scenario.agents[index];
        for (const std::vector<float> *column : float_columns(agent)) {
            if (column->size() != frames) {
                return dropped(ReplayDrop::frame_count,
                               std::format("agent {} has {} frames, agent 0 has {}", index, column->size(), frames));
            }
        }
        if (agent.valid.size() != frames) {
            return dropped(ReplayDrop::frame_count, std::format("agent {} has {} valid flags", index,
                                                                agent.valid.size()));
        }
        for (size_t frame = 0; frame < frames; ++frame) {
            if (agent.valid[frame] == 0) continue;
            if (agent.valid[frame] != 1) {
                return dropped(ReplayDrop::valid_flag,
                               std::format("agent {} frame {} has the valid flag {}", index, frame,
                                           agent.valid[frame]));
            }
            if (!all_finite({agent.x[frame], agent.y[frame], agent.z[frame], agent.heading[frame], agent.vx[frame],
                             agent.vy[frame], agent.length[frame], agent.width[frame], agent.height[frame]})) {
                return dropped(ReplayDrop::not_finite, std::format("agent {} frame {}", index, frame));
            }
            if (agent.x[frame] < 0.5f * parked && agent.y[frame] < 0.5f * parked) {
                return dropped(ReplayDrop::invalid_position,
                               std::format("agent {} frame {} is at ({}, {})", index, frame, agent.x[frame],
                                           agent.y[frame]));
            }
        }
    }
    const BinAgent &ego = scenario.agents[0];
    if (ego.route.empty()) return dropped(ReplayDrop::ego_route, "the ego has no route");
    for (const int lane : ego.route) {
        if (!is_lane_of(road_is_lane, lane)) {
            return dropped(ReplayDrop::ego_route, std::format("route lane {} is no lane of the map", lane));
        }
    }
    for (size_t frame = 0; frame < frames; ++frame) {
        if (ego.valid[frame] != 1) {
            return dropped(ReplayDrop::ego_invalid, std::format("the ego is not valid in frame {}", frame));
        }
    }
    // The policy drives a vehicle, and every converted scenario's ego is one. The reference treats other types
    // differently where a tape environment has no test: an agent of type unknown keeps its motion at a reset.
    if (ego.type != kAgentTypeVehicle) {
        return dropped(ReplayDrop::ego_type, std::format("the ego has type {}, not {} (vehicle)", ego.type,
                                                         kAgentTypeVehicle));
    }
    if (!all_finite({ego.gt_goal[0], ego.gt_goal[1], ego.gt_goal[2]})) {
        return dropped(ReplayDrop::not_finite, "the ego's goal");
    }
    for (size_t index = 0; index < scenario.traffic.size(); ++index) {
        const BinTraffic &traffic = scenario.traffic[index];
        if (!traffic.states.empty() && traffic.states.size() != frames) {
            return dropped(ReplayDrop::frame_count,
                           std::format("traffic control {} has {} states for {} frames", index, traffic.states.size(),
                                       frames));
        }
        if (!all_finite({traffic.stop_line[0], traffic.stop_line[1], traffic.stop_line[2], traffic.stop_line[3],
                         traffic.stop_line[4], traffic.stop_line[5], traffic.heading})) {
            return dropped(ReplayDrop::not_finite, std::format("traffic control {}", index));
        }
        for (const int lane : traffic.controlled_lanes) {
            if (!is_lane_of(road_is_lane, lane)) {
                return dropped(ReplayDrop::traffic_lane,
                               std::format("traffic control {} controls {}, no lane of the map", index, lane));
            }
        }
    }

    // The reference's remove_bad_trajectories, on a copy of the logs (it writes into frame 0 of the agent it removes).
    std::vector<BinAgent> agents = scenario.agents;
    std::vector<SimReplayTrackLog> logs(track_count);
    for (size_t index = 0; index < track_count; ++index) {
        BinAgent &agent = agents[index];
        logs[index] = SimReplayTrackLog{agent.type,
                                        agent.x.data(),
                                        agent.y.data(),
                                        agent.z.data(),
                                        agent.heading.data(),
                                        agent.vx.data(),
                                        agent.vy.data(),
                                        agent.length.data(),
                                        agent.width.data(),
                                        agent.height.data(),
                                        agent.valid.data()};
    }
    int removed_track = -1;
    std::vector<SimReplayStartMotion> start_motion(track_count);
    char error[SIM_ERROR_CAPACITY] = {};
    if (sim_replay_remove_bad_trajectory(logs.data(), static_cast<int>(track_count), static_cast<int>(frames),
                                         static_cast<int>(frames) - 1, &removed_track, start_motion.data(), error,
                                         sizeof error)
        != 0) {
        return dropped(ReplayDrop::simulator, error);
    }

    // Partners per frame, and each partner's entry in its frames' blocks: ascending track order.
    std::vector<uint32_t> counts(frames, 0);
    for (size_t index = 1; index < track_count; ++index) {
        for (size_t frame = 0; frame < frames; ++frame) counts[frame] += agents[index].valid[frame] == 1;
    }

    ReplayTape tape;
    tape.id = scenario_bin_id(scenario);
    tape.frame_count = static_cast<uint32_t>(frames);
    tape.track_count = static_cast<uint32_t>(track_count);
    tape.traffic_count = static_cast<uint32_t>(scenario.traffic.size());
    tape.route_length = static_cast<uint32_t>(ego.route.size());
    tape.removed_track = removed_track;

    // Layout.
    SimReplayTapeHeader header{};
    uint64_t offset = sizeof(SimReplayTapeHeader);
    header.ego_log_offset = static_cast<uint32_t>(offset);
    offset += frames * (SIM_REPLAY_EGO_FLOAT_ARRAYS * sizeof(float) + sizeof(int32_t));
    header.route_offset = static_cast<uint32_t>(offset);
    offset += ego.route.size() * sizeof(int32_t);
    header.track_types_offset = static_cast<uint32_t>(offset);
    offset = align_up(offset + track_count, 8);
    header.frames_offset = static_cast<uint32_t>(offset);
    offset += frames * sizeof(SimReplayTapeFrame);
    header.traffic_offset = static_cast<uint32_t>(offset);
    offset += scenario.traffic.size() * sizeof(SimReplayTapeTraffic);
    std::vector<SimReplayTapeTraffic> traffic_table(scenario.traffic.size());
    for (size_t index = 0; index < scenario.traffic.size(); ++index) {
        const BinTraffic &source = scenario.traffic[index];
        SimReplayTapeTraffic &entry = traffic_table[index];
        entry.type = source.type;
        std::copy(source.stop_line.begin(), source.stop_line.end(), entry.stop_line);
        entry.heading = source.heading;
        entry.junction_id = source.junction_id;
        entry.state_count = static_cast<uint32_t>(source.states.size());
        entry.states_offset = source.states.empty() ? 0 : static_cast<uint32_t>(offset);
        offset += source.states.size() * sizeof(int32_t);
        entry.controlled_count = static_cast<uint32_t>(source.controlled_lanes.size());
        entry.controlled_offset = source.controlled_lanes.empty() ? 0 : static_cast<uint32_t>(offset);
        offset += source.controlled_lanes.size() * sizeof(int32_t);
    }
    std::vector<SimReplayTapeFrame> frame_table(frames);
    for (size_t frame = 0; frame < frames; ++frame) {
        frame_table[frame].count = counts[frame];
        if (counts[frame] == 0) continue;
        offset = align_up(offset, SIM_REPLAY_ALIGN);
        frame_table[frame].block_offset = static_cast<uint32_t>(offset);
        offset += sim_replay_block_bytes(counts[frame]);
        tape.partner_frame_count += counts[frame];
        tape.max_partner_count = std::max(tape.max_partner_count, counts[frame]);
    }
    offset = align_up(offset, SIM_REPLAY_ALIGN);
    if (offset > UINT32_MAX) {
        return dropped(ReplayDrop::too_many_tracks, std::format("the tape would have {} bytes", offset));
    }

    header.tape_bytes = static_cast<uint32_t>(offset);
    header.frame_count = tape.frame_count;
    header.track_count = tape.track_count;
    header.traffic_count = tape.traffic_count;
    header.route_length = tape.route_length;
    header.removed_track = removed_track < 0 ? SIM_REPLAY_NO_TRACK : static_cast<uint32_t>(removed_track);
    header.log_dt = scenario.log_dt;
    std::copy(ego.gt_goal.begin(), ego.gt_goal.end(), header.gt_goal);
    header.ego_type = ego.type;
    header.ego_mark_as_expert = ego.mark_as_expert;
    for (size_t index = 1; index < track_count; ++index) {
        header.reset_draw_count += agents[index].valid[0] == 1 && agents[index].type != kAgentTypeUnknown;
    }

    tape.bytes.assign(offset, '\0');
    put(tape.bytes, 0, &header, 1);
    uint64_t ego_offset = header.ego_log_offset;
    for (const std::vector<float> *column : float_columns(ego)) {
        put(tape.bytes, ego_offset, column->data(), frames);
        ego_offset += frames * sizeof(float);
    }
    put(tape.bytes, ego_offset, ego.valid.data(), frames);
    put(tape.bytes, header.route_offset, ego.route.data(), ego.route.size());
    for (size_t index = 0; index < track_count; ++index) {
        const int type = agents[index].type;
        tape.bytes[header.track_types_offset + index] = static_cast<char>(type < 0 || type > 255 ? 0 : type);
    }
    put(tape.bytes, header.frames_offset, frame_table.data(), frames);
    put(tape.bytes, header.traffic_offset, traffic_table.data(), traffic_table.size());
    for (size_t index = 0; index < scenario.traffic.size(); ++index) {
        const BinTraffic &source = scenario.traffic[index];
        put(tape.bytes, traffic_table[index].states_offset, source.states.data(), source.states.size());
        put(tape.bytes, traffic_table[index].controlled_offset, source.controlled_lanes.data(),
            source.controlled_lanes.size());
    }

    // The blocks. A block's index arrays start out as "no entry".
    for (size_t frame = 0; frame < frames; ++frame) {
        if (counts[frame] == 0) continue;
        const uint32_t padded = sim_replay_padded(counts[frame]);
        char *block = tape.bytes.data() + frame_table[frame].block_offset;
        uint16_t *indices = reinterpret_cast<uint16_t *>(
            block + static_cast<size_t>(SIM_REPLAY_FLOAT_ARRAYS) * padded * sizeof(float));
        std::fill(indices + static_cast<size_t>(SIM_REPLAY_TRACK) * padded,
                  indices + static_cast<size_t>(SIM_REPLAY_PREVIOUS + 1) * padded,
                  static_cast<uint16_t>(SIM_REPLAY_NO_SLOT));
    }
    std::vector<uint32_t> filled(frames, 0);
    std::vector<float> cos_heading(frames), sin_heading(frames), radius(frames), speed_signed(frames), vx(frames),
        vy(frames), disp(frames);
    std::vector<uint16_t> stopped_steps(frames);
    SimReplayTrackState state{cos_heading.data(), sin_heading.data(), radius.data(), speed_signed.data(),
                              vx.data(),          vy.data(),          disp.data(),   stopped_steps.data()};
    for (size_t index = 1; index < track_count; ++index) {
        const BinAgent &agent = agents[index];
        sim_replay_track_state(&logs[index], static_cast<int>(frames), &start_motion[index], &state);
        uint32_t previous_slot = SIM_REPLAY_NO_SLOT;
        for (size_t frame = 0; frame < frames; ++frame) {
            if (agent.valid[frame] != 1) {
                previous_slot = SIM_REPLAY_NO_SLOT;
                continue;
            }
            const uint32_t slot = filled[frame]++;
            const uint32_t padded = sim_replay_padded(counts[frame]);
            char *block = tape.bytes.data() + frame_table[frame].block_offset;
            float *floats = reinterpret_cast<float *>(block);
            const auto set = [&](SimReplayFloatArray array, float value) {
                floats[static_cast<size_t>(array) * padded + slot] = value;
            };
            set(SIM_REPLAY_X, agent.x[frame]);
            set(SIM_REPLAY_Y, agent.y[frame]);
            set(SIM_REPLAY_RADIUS, radius[frame]);
            set(SIM_REPLAY_DISP, disp[frame]);
            set(SIM_REPLAY_Z, agent.z[frame]);
            set(SIM_REPLAY_COS, cos_heading[frame]);
            set(SIM_REPLAY_SIN, sin_heading[frame]);
            set(SIM_REPLAY_VX, vx[frame]);
            set(SIM_REPLAY_VY, vy[frame]);
            set(SIM_REPLAY_SPEED_SIGNED, speed_signed[frame]);
            set(SIM_REPLAY_LENGTH, agent.length[frame]);
            set(SIM_REPLAY_WIDTH, agent.width[frame]);
            set(SIM_REPLAY_HEIGHT, agent.height[frame]);
            set(SIM_REPLAY_HEADING, agent.heading[frame]);
            uint16_t *indices = reinterpret_cast<uint16_t *>(
                block + static_cast<size_t>(SIM_REPLAY_FLOAT_ARRAYS) * padded * sizeof(float));
            indices[static_cast<size_t>(SIM_REPLAY_TRACK) * padded + slot] = static_cast<uint16_t>(index);
            indices[static_cast<size_t>(SIM_REPLAY_PREVIOUS) * padded + slot] = static_cast<uint16_t>(previous_slot);
            indices[static_cast<size_t>(SIM_REPLAY_STOPPED_STEPS) * padded + slot] = stopped_steps[frame];
            previous_slot = slot;
        }
    }
    return tape;
}

// ---- the store's writer ----

namespace {

std::expected<void, std::string> append(ReplayStoreWriter &writer, const void *data, size_t size) {
    std::expected<void, std::string> written
        = write_all(writer.file.file_descriptor, data, size, writer.file.temporary_path);
    if (!written) return written;
    writer.offset += size;
    return {};
}

// Zero bytes up to the next multiple of SIM_REPLAY_ALIGN.
std::expected<void, std::string> pad(ReplayStoreWriter &writer) {
    static const char zeros[SIM_REPLAY_ALIGN] = {};
    const uint64_t aligned = align_up(writer.offset, SIM_REPLAY_ALIGN);
    if (aligned == writer.offset) return {};
    return append(writer, zeros, aligned - writer.offset);
}

template <class Entry>
std::expected<uint64_t, std::string> append_table(ReplayStoreWriter &writer, const std::vector<Entry> &entries) {
    if (std::expected<void, std::string> padded = pad(writer); !padded) return std::unexpected(padded.error());
    const uint64_t at = writer.offset;
    if (std::expected<void, std::string> written = append(writer, entries.data(), entries.size() * sizeof(Entry));
        !written) {
        return std::unexpected(written.error());
    }
    return at;
}

}  // namespace

std::expected<ReplayStoreWriter, std::string> replay_store_begin(const std::string &path,
                                                                 const ReplayTapeOptions &options) {
    std::expected<AtomicFileWriter, std::string> file = atomic_file_begin(path);
    if (!file) return std::unexpected(file.error());
    ReplayStoreWriter writer;
    writer.file = std::move(*file);
    std::memcpy(writer.header.magic, SIM_REPLAY_STORE_MAGIC, sizeof writer.header.magic);
    writer.header.version = SIM_REPLAY_STORE_VERSION;
    writer.header.header_bytes = sizeof(SimReplayStoreHeader);
    writer.header.frame_stride = static_cast<uint32_t>(options.stride);
    writer.header.min_frame_count = UINT32_MAX;
    writer.header.trig_fingerprint = sim_replay_trig_fingerprint();
    // the header's place; replay_store_finish writes the real one
    const SimReplayStoreHeader placeholder{};
    if (std::expected<void, std::string> written = append(writer, &placeholder, sizeof placeholder); !written) {
        return std::unexpected(written.error());
    }
    writer.header.tapes_offset = writer.offset;
    return writer;
}

std::expected<uint32_t, std::string> replay_store_add_map(ReplayStoreWriter &writer, const std::string &file_name,
                                                          std::string_view file_bytes, uint32_t road_count) {
    if (file_name.empty() || file_name.size() >= SIM_REPLAY_MAP_FILE_BYTES
        || file_name.find('/') != std::string::npos) {
        return std::unexpected(std::format("map file name \"{}\" must be a plain name of 1 to {} characters",
                                           file_name, SIM_REPLAY_MAP_FILE_BYTES - 1));
    }
    for (const SimReplayStoreMap &map : writer.maps) {
        if (file_name == map.file) return std::unexpected("two maps of the store are named " + file_name);
    }
    SimReplayStoreMap map{};
    std::memcpy(map.file, file_name.data(), file_name.size());
    map.file_bytes = file_bytes.size();
    map.file_hash = replay_file_hash(file_bytes);
    map.road_count = road_count;
    writer.maps.push_back(map);
    return static_cast<uint32_t>(writer.maps.size() - 1);
}

std::expected<void, std::string> replay_store_begin_dataset(ReplayStoreWriter &writer, std::string_view name) {
    if (name.empty() || name.size() >= SIM_REPLAY_NAME_BYTES) {
        return std::unexpected(std::format("dataset name \"{}\" must have 1 to {} characters", name,
                                           SIM_REPLAY_NAME_BYTES - 1));
    }
    for (const SimReplayStoreDataset &dataset : writer.datasets) {
        if (name == dataset.name) return std::unexpected(std::format("two datasets are named {}", name));
    }
    SimReplayStoreDataset dataset{};
    std::memcpy(dataset.name, name.data(), name.size());
    dataset.first_scenario = static_cast<uint32_t>(writer.scenarios.size());
    writer.datasets.push_back(dataset);
    return {};
}

std::expected<void, std::string> replay_store_add_tape(ReplayStoreWriter &writer, ReplayTape &tape, uint32_t map) {
    if (writer.datasets.empty()) return std::unexpected("a tape needs a dataset (replay_store_begin_dataset)");
    if (map >= writer.maps.size()) return std::unexpected(std::format("tape {}: no map {}", tape.id, map));
    if (tape.id.empty() || tape.id.size() >= SIM_REPLAY_ID_BYTES) {
        return std::unexpected(std::format("scenario id \"{}\" must have 1 to {} characters", tape.id,
                                           SIM_REPLAY_ID_BYTES - 1));
    }
    if (tape.bytes.size() < sizeof(SimReplayTapeHeader) || tape.bytes.size() % SIM_REPLAY_ALIGN != 0
        || tape.bytes.size() > UINT32_MAX) {
        return std::unexpected(std::format("tape {}: {} bytes is no tape", tape.id, tape.bytes.size()));
    }
    if (writer.scenarios.size() >= UINT32_MAX) return std::unexpected("too many scenarios for a store");
    SimReplayTapeHeader header;
    std::memcpy(&header, tape.bytes.data(), sizeof header);
    header.scenario = static_cast<uint32_t>(writer.scenarios.size());
    header.map = map;
    std::memcpy(tape.bytes.data(), &header, sizeof header);

    SimReplayStoreScenario scenario{};
    scenario.tape_offset = writer.offset;
    scenario.tape_bytes = static_cast<uint32_t>(tape.bytes.size());
    scenario.map = map;
    scenario.dataset = static_cast<uint32_t>(writer.datasets.size() - 1);
    scenario.frame_count = tape.frame_count;
    scenario.track_count = tape.track_count;
    scenario.partner_frame_count = tape.partner_frame_count;
    if (std::expected<void, std::string> written = append(writer, tape.bytes.data(), tape.bytes.size()); !written) {
        return written;
    }
    writer.scenarios.push_back(scenario);
    writer.ids.append(tape.id);
    writer.ids.append(SIM_REPLAY_ID_BYTES - tape.id.size(), '\0');
    writer.datasets.back().scenario_count += 1;
    writer.maps[map].scenario_count += 1;
    SimReplayStoreHeader &totals = writer.header;
    totals.max_frame_count = std::max(totals.max_frame_count, tape.frame_count);
    totals.min_frame_count = std::min(totals.min_frame_count, tape.frame_count);
    totals.max_partner_count = std::max(totals.max_partner_count, tape.max_partner_count);
    totals.max_track_count = std::max(totals.max_track_count, tape.track_count);
    totals.max_traffic_count = std::max(totals.max_traffic_count, tape.traffic_count);
    totals.max_route_length = std::max(totals.max_route_length, tape.route_length);
    totals.partner_frame_count += tape.partner_frame_count;
    return {};
}

std::expected<void, std::string> replay_store_finish(ReplayStoreWriter &writer) {
    if (writer.scenarios.empty()) return std::unexpected("a store needs at least one scenario");
    for (const SimReplayStoreDataset &dataset : writer.datasets) {
        if (dataset.scenario_count == 0) {
            return std::unexpected(std::format("dataset {} has no scenario", dataset.name));
        }
    }
    SimReplayStoreHeader &header = writer.header;
    header.map_count = static_cast<uint32_t>(writer.maps.size());
    header.dataset_count = static_cast<uint32_t>(writer.datasets.size());
    header.scenario_count = static_cast<uint32_t>(writer.scenarios.size());
    std::expected<uint64_t, std::string> at = append_table(writer, writer.maps);
    if (!at) return std::unexpected(at.error());
    header.maps_offset = *at;
    at = append_table(writer, writer.datasets);
    if (!at) return std::unexpected(at.error());
    header.datasets_offset = *at;
    at = append_table(writer, writer.scenarios);
    if (!at) return std::unexpected(at.error());
    header.scenarios_offset = *at;
    if (std::expected<void, std::string> padded = pad(writer); !padded) return padded;
    header.ids_offset = writer.offset;
    if (std::expected<void, std::string> written = append(writer, writer.ids.data(), writer.ids.size()); !written) {
        return written;
    }
    if (std::expected<void, std::string> padded = pad(writer); !padded) return padded;
    header.file_bytes = writer.offset;
    const char *bytes = reinterpret_cast<const char *>(&header);
    size_t done = 0;
    while (done < sizeof header) {
        const ssize_t count = ::pwrite(writer.file.file_descriptor, bytes + done, sizeof header - done,
                                       static_cast<off_t>(done));
        if (count < 0) {
            if (errno == EINTR) continue;
            return std::unexpected("writing the header of " + writer.file.temporary_path + " failed: "
                                   + errno_message(errno));
        }
        done += static_cast<size_t>(count);
    }
    return atomic_file_commit(writer.file);
}

}  // namespace spc
