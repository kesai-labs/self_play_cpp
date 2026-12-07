// Shared by the tests of the scenario store, of its packer and of the tape environments: reading a store, a frame's
// block, the comparison of a tape with the reference's replay of the same scenario, stores packed from the fixtures
// (with the files the reference loads for the same scenarios), a synthetic scenario, a nuPlan-like scenario cut
// from a city map, and the real converted nuPlan scenarios of a machine that has them (SPC_REPLAY_NUPLAN_DATA).
#pragma once

#include "io/json.hpp"
#include "replay/replay_pack.hpp"
#include "replay/replay_store.hpp"
#include "tests/replay/replay_test_util.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <format>
#include <fstream>
#include <sys/resource.h>
#include <unistd.h>
#include <utility>

namespace replay_test {

inline constexpr float kInvalidPosition = -10000.0f;  // constants.h INVALID_POSITION

inline bool same_bits(float left, float right) { return std::memcmp(&left, &right, sizeof left) == 0; }

inline bool contains(const std::string &text, std::string_view part) { return text.find(part) != std::string::npos; }

inline std::string file_bytes(const std::string &path) {
    std::expected<std::string, std::string> bytes = spc::read_file(path);
    if (!bytes) test::note(bytes.error());
    REQUIRE(bytes.has_value());
    return std::move(*bytes);
}

inline void write_bytes(const std::string &path, std::string_view bytes) {
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    file.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    file.close();
    REQUIRE(file.good());
}

struct Store {
    SimReplayStore *handle = nullptr;
    explicit Store(const std::string &path) {
        char error[SIM_ERROR_CAPACITY] = {};
        handle = sim_replay_store_open(path.c_str(), error, sizeof error);
        if (handle == nullptr) test::note(error);
        REQUIRE(handle != nullptr);
    }
    Store(const Store &) = delete;
    Store &operator=(const Store &) = delete;
    ~Store() { sim_replay_store_close(handle); }
};

// The page faults the calling thread takes while it reads one byte of every page of bytes[0, size). Never inlined, so
// that every call runs the same code (faults_reading_every_page).
[[gnu::noinline]] inline uint64_t faults_reading_pages(const volatile unsigned char *bytes, size_t size) {
    const size_t page_bytes = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    rusage before{}, after{};
    REQUIRE(getrusage(RUSAGE_THREAD, &before) == 0);
    unsigned sum = 0;
    for (size_t offset = 0; offset < size; offset += page_bytes) sum += bytes[offset];
    REQUIRE(getrusage(RUSAGE_THREAD, &after) == 0);
    (void) sum;
    return static_cast<uint64_t>((after.ru_minflt - before.ru_minflt) + (after.ru_majflt - before.ru_majflt));
}

// The page faults the calling thread takes while it reads one byte of every page of the store's mapping: none
// when every page is mapped in this process (sim_replay_store_populate). The count runs over one byte of the stack first:
// a program on CephFS has the pages of its code mapped one by one, each at its first use, and those of the count itself
// would be taken for the store's (2 in every run of test_tape_worker on the cluster, 2026-12-07).
inline uint64_t faults_reading_every_page(const SimReplayStore *store) {
    const SimReplayStoreHeader *header = sim_replay_store_header(store);
    const unsigned char on_the_stack = 0;
    (void) faults_reading_pages(&on_the_stack, 1);
    return faults_reading_pages(reinterpret_cast<const volatile unsigned char *>(header), header->file_bytes);
}

// The message with which a file is refused as a store; empty when it opens.
inline std::string open_error(const std::string &path) {
    char error[SIM_ERROR_CAPACITY] = {};
    SimReplayStore *store = sim_replay_store_open(path.c_str(), error, sizeof error);
    if (store != nullptr) {
        sim_replay_store_close(store);
        return "";
    }
    return error;
}

inline spc::ScenarioBin subsampled(const spc::ScenarioBin &scenario) {
    std::expected<spc::ScenarioBin, spc::ReplayDropped> result
        = spc::replay_subsample(scenario, spc::ReplayTapeOptions{});
    if (!result) test::note(result.error().detail);
    REQUIRE(result.has_value());
    return std::move(*result);
}

inline void check_tape(const SimReplayStore *store, int scenario) {
    char error[SIM_ERROR_CAPACITY] = {};
    const int status = sim_replay_store_check_tape(store, scenario, error, sizeof error);
    if (status != 0) test::note(error);
    CHECK_EQ(status, 0);
}

// One frame of a tape.
struct Block {
    uint32_t count = 0;
    const void *data = nullptr;
    float value(SimReplayFloatArray array, uint32_t entry) const {
        return sim_replay_block_floats(data, count, array)[entry];
    }
    uint16_t index(SimReplayIndexArray array, uint32_t entry) const {
        return sim_replay_block_indices(data, count, array)[entry];
    }
};

inline Block block_of(const SimReplayTapeHeader *tape, uint32_t frame) {
    const unsigned char *base = reinterpret_cast<const unsigned char *>(tape);
    const SimReplayTapeFrame *frames = reinterpret_cast<const SimReplayTapeFrame *>(base + tape->frames_offset);
    return Block{frames[frame].count, base + frames[frame].block_offset};
}

// Steps the reference's replay through the scenario and compares, at every frame, each replayed agent's state with
// the tape: the partners of a frame are the reference's valid replayed agents, in agent order, with its numbers.
// Returns how many agents of type unknown the reference showed with motion at frame 0 (bits other than +0 in vx, vy
// or speed_signed): what the reference's pass over the log left them, which a tape must hold too.
inline int check_tape_against_reference(const SimReplayStore *store, int scenario, const std::string &oracle_path) {
    const SimReplayTapeHeader *tape = sim_replay_store_tape(store, scenario);
    const int frames = static_cast<int>(tape->frame_count);
    SimEnvConfig config = undisturbed_config(1, 0.3, frames - 1);
    Buffers buffers(config);
    SimVecEnv *vec = create_reference_replay(config, {oracle_path}, {4242}, buffers);
    SimReplayScenario reference;
    sim_vec_env_replay_scenario(vec, 0, &reference);
    REQUIRE(reference.num_total_agents == static_cast<int>(tape->track_count));
    // seconds_stopped after k stopped steps: dt added k times, as c_step does
    std::vector<float> seconds(static_cast<size_t>(frames) + 1, 0.0f);
    for (size_t k = 1; k < seconds.size(); ++k) seconds[k] = seconds[k - 1] + static_cast<float>(config.dt);

    int mismatches = 0;
    int unknown_with_motion = 0;
    const auto mismatch = [&](int frame, int agent, const char *what) {
        if (mismatches++ >= 5) return;
        test::note(std::format("scenario {} frame {} agent {}: {}", scenario, frame, agent, what));
    };
    sim_vec_env_reset(vec, nullptr);
    Block previous_block;
    for (int frame = 0; frame < frames; ++frame) {
        if (frame > 0) {
            std::fill(buffers.actions.begin(), buffers.actions.end(), 0.0f);
            sim_vec_env_step(vec);
        }
        const Block block = block_of(tape, static_cast<uint32_t>(frame));
        uint32_t entry = 0;
        for (int agent = 1; agent < reference.num_total_agents; ++agent) {
            SimTestAgentState state;
            sim_test_agent_state(vec, 0, agent, &state);
            const bool present = state.valid == 1 && state.x != kInvalidPosition;
            const bool on_tape = entry < block.count && block.index(SIM_REPLAY_TRACK, entry) == agent;
            if (present != on_tape) {
                mismatch(frame, agent, present ? "valid in the reference, not on the tape" : "only on the tape");
                if (on_tape) ++entry;
                continue;
            }
            if (!present) continue;
            const auto equal = [&](SimReplayFloatArray array, float expected, const char *what) {
                if (!same_bits(block.value(array, entry), expected)) mismatch(frame, agent, what);
            };
            equal(SIM_REPLAY_X, state.x, "x");
            equal(SIM_REPLAY_Y, state.y, "y");
            equal(SIM_REPLAY_Z, state.z, "z");
            equal(SIM_REPLAY_HEADING, state.heading, "heading");
            equal(SIM_REPLAY_COS, state.cos_heading, "cos");
            equal(SIM_REPLAY_SIN, state.sin_heading, "sin");
            equal(SIM_REPLAY_LENGTH, state.length, "length");
            equal(SIM_REPLAY_WIDTH, state.width, "width");
            equal(SIM_REPLAY_HEIGHT, state.height, "height");
            equal(SIM_REPLAY_RADIUS, state.radius, "radius");
            const bool at_rest = same_bits(state.vx, 0.0f) && same_bits(state.vy, 0.0f)
                                 && same_bits(state.speed_signed, 0.0f);
            if (frame == 0 && state.type != 0 && !at_rest) mismatch(frame, agent, "a typed agent starts with motion");
            unknown_with_motion += frame == 0 && state.type == 0 && !at_rest;
            equal(SIM_REPLAY_VX, state.vx, "vx");
            equal(SIM_REPLAY_VY, state.vy, "vy");
            equal(SIM_REPLAY_SPEED_SIGNED, state.speed_signed, "speed_signed");
            if (!same_bits(std::fabs(block.value(SIM_REPLAY_SPEED_SIGNED, entry)), state.speed)) {
                mismatch(frame, agent, "speed");
            }
            // the previous pose, and collision_check's displacement from it
            const uint16_t previous = block.index(SIM_REPLAY_PREVIOUS, entry);
            const bool has_previous = previous != SIM_REPLAY_NO_SLOT;
            if (has_previous && (frame == 0 || previous >= previous_block.count)) {
                mismatch(frame, agent, "previous entry out of range");
            } else {
                const Block &from = has_previous ? previous_block : block;
                const uint32_t at = has_previous ? previous : entry;
                if (!same_bits(from.value(SIM_REPLAY_X, at), state.prev_x)
                    || !same_bits(from.value(SIM_REPLAY_Y, at), state.prev_y)
                    || !same_bits(from.value(SIM_REPLAY_COS, at), state.prev_cos_heading)
                    || !same_bits(from.value(SIM_REPLAY_SIN, at), state.prev_sin_heading)) {
                    mismatch(frame, agent, "previous pose");
                }
            }
            const float dx = state.prev_x - state.x;
            const float dy = state.prev_y - state.y;
            equal(SIM_REPLAY_DISP, std::sqrt(dx * dx + dy * dy), "disp");
            const uint16_t stopped_steps = block.index(SIM_REPLAY_STOPPED_STEPS, entry);
            if (stopped_steps > frame || !same_bits(seconds[stopped_steps], state.seconds_stopped)) {
                mismatch(frame, agent, "seconds_stopped");
            }
            ++entry;
        }
        if (entry != block.count) mismatch(frame, -1, "the tape has partners the reference has not");
        previous_block = block;
    }
    CHECK_EQ(mismatches, 0);
    sim_vec_env_destroy(vec);
    return unknown_with_motion;
}

// ---- Stores of the fixtures ----

// One scenario for a store: subsampled, with its route and controlled lanes as road indices of maps[map].
struct Item {
    spc::ScenarioBin scenario;
    size_t map = 0;
    std::string dataset;
};

// A packed store in a scratch directory, with what the comparisons need.
struct Packed {
    std::string directory;
    std::string store_path;
    std::vector<spc::ScenarioBin> oracles;       // per scenario: the file the reference's replay loads
    std::vector<std::string> oracle_paths;
    std::vector<int> removed_tracks;        // per scenario: remove_bad_trajectories' agent, -1 none
};

inline Packed pack(const std::string &name, const std::vector<spc::ScenarioBin> &maps,
                   const std::vector<std::string> &map_names, const std::vector<Item> &items) {
    Packed packed;
    packed.directory = fresh_directory(name);
    packed.store_path = packed.directory + "/store.bin";
    std::filesystem::create_directories(packed.directory + "/maps");
    std::expected<spc::ReplayStoreWriter, std::string> writer
        = spc::replay_store_begin(packed.store_path, spc::ReplayTapeOptions{});
    if (!writer) test::note(writer.error());
    REQUIRE(writer.has_value());
    std::vector<std::vector<unsigned char>> road_is_lane;
    for (size_t index = 0; index < maps.size(); ++index) {
        const std::string path = packed.directory + "/maps/" + map_names[index];
        write_bin(path, maps[index]);
        std::expected<uint32_t, std::string> added = spc::replay_store_add_map(
            *writer, map_names[index], file_bytes(path), static_cast<uint32_t>(maps[index].roads.size()));
        if (!added) test::note(added.error());
        REQUIRE(added.has_value());
        REQUIRE(*added == index);
        road_is_lane.push_back(spc::replay_road_is_lane(maps[index]));
    }
    std::string dataset;
    for (size_t index = 0; index < items.size(); ++index) {
        const Item &item = items[index];
        if (item.dataset != dataset) {
            dataset = item.dataset;
            REQUIRE(spc::replay_store_begin_dataset(*writer, dataset).has_value());
        }
        std::expected<spc::ReplayTape, spc::ReplayDropped> tape
            = spc::replay_make_tape(item.scenario, road_is_lane[item.map]);
        if (!tape) test::note(std::string(spc::replay_drop_name(tape.error().reason)) + ": " + tape.error().detail);
        REQUIRE(tape.has_value());
        packed.removed_tracks.push_back(tape->removed_track);
        std::expected<void, std::string> added
            = spc::replay_store_add_tape(*writer, *tape, static_cast<uint32_t>(item.map));
        if (!added) test::note(added.error());
        REQUIRE(added.has_value());
        packed.oracles.push_back(spc::replay_compose_oracle(maps[item.map], item.scenario));
        packed.oracle_paths.push_back(std::format("{}/oracle_{}.bin", packed.directory, index));
        write_bin(packed.oracle_paths.back(), packed.oracles.back());
    }
    std::expected<void, std::string> finished = spc::replay_store_finish(*writer);
    if (!finished) test::note(finished.error());
    REQUIRE(finished.has_value());
    return packed;
}

// The four NuRec scenes as a store: each scene is its own map.
inline Packed pack_nurec_scenes(const std::string &name) {
    std::vector<spc::ScenarioBin> maps;
    std::vector<std::string> map_names;
    std::vector<Item> items;
    for (const std::string &path : nurec_scene_paths()) {
        const spc::ScenarioBin scene = read_bin(path);
        maps.push_back(spc::replay_map_only(scene));
        map_names.push_back(std::filesystem::path(path).filename().string());
        items.push_back(Item{subsampled(scene), items.size(), "nurec"});
    }
    REQUIRE(items.size() == 4u);
    return pack(name, maps, map_names, items);
}

// A scenario of two lanes and three agents on a map of its own, at the log's rate: 201 frames of 0.1 s. The ego
// drives along x at 2 m/s; partner 1 (a vehicle) stands 100 m ahead and is valid throughout; partner 2 (a
// pedestrian) is valid in frames 30 to 149 only.
inline spc::ScenarioBin small_scenario() {
    spc::ScenarioBin bin;
    for (int index = 0; index < 2; ++index) {
        spc::BinRoad lane;
        lane.id = index;
        lane.type = 2;
        for (int point = 0; point < 40; ++point) {
            lane.x.push_back(static_cast<float>(index * 195 + point * 5));
            lane.y.push_back(0.0f);
            lane.z.push_back(0.0f);
            lane.heading.push_back(0.0f);
            lane.cum_lengths.push_back(static_cast<float>(point * 5));
            lane.widths.push_back(3.5f);
        }
        lane.speed_limit = 13.0f;
        lane.length = 195.0f;
        if (index == 0) lane.exit_lanes = {1};
        if (index == 1) lane.entry_lanes = {0};
        bin.roads.push_back(lane);
    }
    for (int side = 0; side < 2; ++side) {
        spc::BinRoad edge;
        edge.id = 2 + side;
        edge.type = 21;
        for (int point = 0; point < 80; ++point) {
            edge.x.push_back(static_cast<float>(point * 5));
            edge.y.push_back(side == 0 ? -4.0f : 4.0f);
            edge.z.push_back(0.0f);
            edge.heading.push_back(0.0f);
        }
        bin.roads.push_back(edge);
    }
    const int frames = 201;
    for (int index = 0; index < 3; ++index) {
        spc::BinAgent agent;
        agent.id = index;
        agent.type = index == 2 ? 2 : 1;
        for (int frame = 0; frame < frames; ++frame) {
            const bool valid = index != 2 || (frame >= 30 && frame < 150);
            const float time = 0.1f * static_cast<float>(frame);
            float x = 10.0f + 2.0f * time, y = 0.0f, vx = 2.0f;
            if (index == 1) x = 110.0f, vx = 0.0f;
            if (index == 2) x = 60.0f, y = 2.5f - 0.05f * static_cast<float>(frame - 30), vx = 0.0f;
            agent.x.push_back(valid ? x : 0.0f);
            agent.y.push_back(valid ? y : 0.0f);
            agent.z.push_back(0.0f);
            agent.heading.push_back(valid && index == 2 ? -1.5f : 0.0f);
            agent.vx.push_back(valid ? vx : 0.0f);
            agent.vy.push_back(valid && index == 2 ? -0.5f : 0.0f);
            agent.length.push_back(valid ? (index == 2 ? 0.8f : 4.5f) : 0.0f);
            agent.width.push_back(valid ? (index == 2 ? 0.8f : 2.0f) : 0.0f);
            agent.height.push_back(valid ? 1.7f : 0.0f);
            agent.valid.push_back(valid ? 1 : 0);
        }
        if (index == 0) agent.route = {0, 1};
        agent.gt_goal = {50.0f, 0.0f, 0.0f};
        bin.agents.push_back(agent);
    }
    spc::BinTraffic light;
    light.id = 0;
    light.type = 1;
    light.stop_line = {190.0f, -2.0f, 0.0f, 190.0f, 2.0f, 0.0f};
    light.heading = 0.0f;
    for (int frame = 0; frame < frames; ++frame) light.states.push_back(frame < 100 ? 1 : 3);
    light.controlled_lanes = {1};
    bin.traffic.push_back(light);
    bin.lane_graph_ids = {0, 1};
    bin.lane_graph_distances = {0.0f, 195.0f, -1.0f, 0.0f};
    const std::string id = "small-scenario", dataset = "synthetic";
    std::copy(id.begin(), id.end(), bin.scenario_id.begin());
    std::copy(dataset.begin(), dataset.end(), bin.dataset_name.begin());
    bin.log_length = frames;
    bin.log_dt = 0.1f;
    bin.has_traffic_phase_section = true;
    bin.has_lane_width_section = true;
    return bin;
}

// An agent that keeps `gap` metres between its front and the logged ego's rear (negative: it is inside the ego),
// driving at the ego's speed.
inline spc::BinAgent follower_of(const spc::BinAgent &ego, int id, int type, float gap_before, float gap_after,
                                 size_t change_frame) {
    spc::BinAgent follower = ego;
    follower.id = id;
    follower.type = type;
    follower.route.clear();
    for (size_t frame = 0; frame < follower.x.size(); ++frame) {
        const float gap = frame < change_frame ? gap_before : gap_after;
        follower.x[frame] = ego.x[frame] - 0.5f * ego.length[frame] - 0.5f * follower.length[frame] - gap;
    }
    return follower;
}

// The step (of 0.3 s) at which the rear-end scenarios' follower reaches the ego.
inline constexpr int kRearEndStep = 20;

// The small scenario with a vehicle 2 m behind the ego that is 1 m inside it from kRearEndStep on: an ego that keeps
// its logged speed is hit from behind, a collision it is not at fault for. With `pedestrian`, a pedestrian stands
// where the ego's front is at that step.
inline spc::ScenarioBin rear_end_scenario(bool pedestrian) {
    spc::ScenarioBin scenario = small_scenario();
    const spc::BinAgent ego = scenario.agents[0];
    scenario.agents.resize(1);
    scenario.agents.push_back(follower_of(ego, 1, 1, 2.0f, -1.0f, 3 * kRearEndStep));
    if (pedestrian) {
        spc::BinAgent walker = ego;
        walker.id = 2;
        walker.type = 2;
        walker.route.clear();
        // the ego's front is at 10 + 0.6 * step + 2.25: 23.65 one step before, 24.25 at the step
        walker.x.assign(walker.x.size(), 24.35f);
        walker.vx.assign(walker.vx.size(), 0.0f);
        walker.length.assign(walker.length.size(), 0.8f);
        walker.width.assign(walker.width.size(), 0.8f);
        scenario.agents.push_back(walker);
    }
    return scenario;
}

// The small scenario with an ego that stands, in every frame, `metres` before the end of the only lane of its route
// (x = 195), so that an ego keeping its logged speed stays there. The route's end is its only goal (no goal fits the
// 20 m of the smallest spacing). With more than goal_radius (2 m) of the route left the reference never retires the
// ego; with drawn reward coefficients the goal's radius (U(2, 12) m) reaches it in most episodes, and then the
// reference gives it that goal again at every step (sim/README.md, "retire_at_route_end"). The light is green all the
// time, as in test_replay_tape.cpp's goal-at-reset scenario: the ego stands at the light's stop line (x = 190).
inline spc::ScenarioBin stands_before_route_end_scenario(float metres) {
    spc::ScenarioBin scenario = small_scenario();
    spc::BinAgent &ego = scenario.agents[0];
    ego.route = {0};
    std::fill(ego.x.begin(), ego.x.end(), 195.0f - metres);
    std::fill(ego.vx.begin(), ego.vx.end(), 0.0f);
    std::vector<int> &light = scenario.traffic[0].states;
    std::fill(light.begin(), light.end(), 3);
    return scenario;
}

// ---- An intersection for the red-light rules (sim/fast_step.h, "Red lights by lane") ----

// What the logged ego of intersection_scenario does.
enum class IntersectionEgo {
    straight,  // along the approach lane, through the straight connector, at 8 m/s
    left,      // along the approach lane, through the left connector, at 8 m/s
    stops,     // drives in at 8 m/s and brakes evenly to stand with its front 1 m past the stop line (its centre 1.25 m
               // before it); a scene that starts with the ego over a red line is no episode at all in the reference
    inside,    // starts on the straight connector, 10 m past the line, at 8 m/s
    cuts_left,  // along the approach lane, then left on an arc of 8 m radius from the line, at 8 m/s: it crosses the
                // neighbouring lanes' connector 6 at (106.6, 3.5) heading 56 degrees, 1.74 m inside the left
                // connector, where the lane association names lane 6 (sim/fast_step.h, "Red lights by lane")
    cuts_early,  // left at 8 m/s on the left connector's arc moved back by 5.9 m, so from before the line: past the line
                 // it is never within 1.5 m and 20 degrees of a connector and always within 6 m of a lane (beyond that
                 // an agent is off the lanes)
    joins_neighbour,   // straight at 8 m/s, and past the line, from x = 101 to 112, over to the neighbouring lanes
    beyond_neighbour,  // the same 2 m further to the left, so that it is never within half a lane's width of them
    around,            // straight at 8 m/s, but over to the neighbouring lanes from x = 78 to 90 and back from 104 to 116
    starts_over,       // stands with its front 1 m past the line (its centre 1.25 m before it) for 3 s, then straight on
    drifts,  // straight at 8 m/s, but 1.6 m to the left from x = 95 to 99.6 and back on the straight connector's
             // centreline from x = 106: at the line it is on lane 0 and, with the neighbouring lanes at y = 3, within
             // 1.5 m of theirs, past it no more
};

inline bool turns_left(IntersectionEgo kind) {
    return kind == IntersectionEgo::left || kind == IntersectionEgo::cuts_left || kind == IntersectionEgo::cuts_early;
}

// A lane of intersection_scenario: points every `step` metres along `point(s)`, s from 0 to `length`.
template <class Point>
spc::BinRoad intersection_lane(int id, float length, float step, Point point) {
    spc::BinRoad lane;
    lane.id = id;
    lane.type = 2;
    const int count = static_cast<int>(std::lround(length / step)) + 1;
    for (int k = 0; k < count; ++k) {
        const float s = length * static_cast<float>(k) / static_cast<float>(count - 1);
        const std::array<float, 3> p = point(s);  // x, y, heading
        lane.x.push_back(p[0]);
        lane.y.push_back(p[1]);
        lane.z.push_back(0.0f);
        lane.heading.push_back(p[2]);
        lane.cum_lengths.push_back(s);
        lane.widths.push_back(3.5f);
    }
    lane.speed_limit = 13.0f;
    lane.length = length;
    return lane;
}

// An intersection on a map of its own: the approach lane 0 (x 0 to 100 m, y 0) ends at a stop line at x = 100 and
// splits into the straight connector 1 (to x 130) and the left connector 2 (a quarter circle of 15 m radius, to
// (115, 15)); lanes 3 and 4 follow them. Lights 0 and 1 share that line (y -1.75 to 1.75): the straight one
// controls connector 1, the left one connector 2, as the nuPlan converter makes a light per lane connector. The
// neighbouring lanes 5 to 7 (y 3.5) have light 2, its line from y 1.75 to 5.25, which the reference's 15 m beyond
// either end extends over lane 0. A box of road edges far around everything. The lights keep the given states
// (sim/drive/constants.h TRAFFIC_CONTROL_STATE_*: 1 red, 3 green) over all 201 frames of 0.1 s.
struct IntersectionOptions {           // what is otherwise than described above
    bool approach_light = false;       // light 0 controls the approach lane and both connectors, as CARLA's lights do
    bool only_straight = false;        // lane 0 leads into connector 1 only
    int neighbour_lights_first = 0;    // so many copies of the neighbouring lane's light before the others, none after
    float neighbour_line_x = 100.0f;   // where that light's line lies
    float neighbour_split_x = 100.0f;  // where lane 5 ends and connector 6 begins
    float neighbour_y = 3.5f;          // the neighbouring lanes' y, and the middle of their light's line
    int left_red_from_frame = 201;     // light 1 is red from this frame of 0.1 s on
    int straight_changes_at_frame = 201;  // light 0 shows straight_then from this frame on
    int straight_then = 1;
    bool neighbour_oncoming = false;   // the neighbouring lanes lead the other way (7, 6, 5) and have no light
    bool neighbour_merges = false;     // connector 1 and light 0's line begin at x = 40 already, as a way through from
                                       // another approach does, and connector 6 leads to its end, into lane 3
    float speed = 8.0f;                // the ego's, in m/s
};
inline spc::ScenarioBin intersection_scenario(IntersectionEgo kind, int straight_state, int left_state,
                                              int neighbour_state, const IntersectionOptions &options = {}) {
    constexpr float radius = 15.0f, cut_radius = 8.0f, pi = 3.14159265f;
    const float speed = options.speed;
    spc::ScenarioBin bin;
    const auto along_x = [](float x0, float y) {
        return [x0, y](float s) { return std::array<float, 3>{x0 + s, y, 0.0f}; };
    };
    const auto arc = [&](float s) {
        const float angle = s / radius;
        return std::array<float, 3>{100.0f + radius * std::sin(angle), radius - radius * std::cos(angle), angle};
    };
    bin.roads.push_back(intersection_lane(0, 100.0f, 5.0f, along_x(0.0f, 0.0f)));
    bin.roads.push_back(intersection_lane(1, 30.0f, 5.0f, along_x(100.0f, 0.0f)));
    bin.roads.push_back(intersection_lane(2, 0.5f * pi * radius, 2.5f, arc));
    bin.roads.push_back(intersection_lane(3, 100.0f, 5.0f, along_x(130.0f, 0.0f)));
    bin.roads.push_back(intersection_lane(4, 100.0f, 5.0f, [&](float s) {
        return std::array<float, 3>{100.0f + radius, radius + s, 0.5f * pi};
    }));
    const float neighbour_y = options.neighbour_y, split_x = options.neighbour_split_x;
    bin.roads.push_back(intersection_lane(5, split_x, 5.0f, along_x(0.0f, neighbour_y)));
    bin.roads.push_back(intersection_lane(6, 130.0f - split_x, 5.0f, along_x(split_x, neighbour_y)));
    bin.roads.push_back(intersection_lane(7, 100.0f, 5.0f, along_x(130.0f, neighbour_y)));
    bin.roads[0].exit_lanes = {1, 2};
    bin.roads[1].entry_lanes = {0};
    bin.roads[1].exit_lanes = {3};
    bin.roads[2].entry_lanes = {0};
    if (options.neighbour_oncoming) {
        const auto against_x = [&](float x0) {
            return [x0, neighbour_y](float s) { return std::array<float, 3>{x0 - s, neighbour_y, pi}; };
        };
        bin.roads[5] = intersection_lane(5, split_x, 5.0f, against_x(split_x));
        bin.roads[6] = intersection_lane(6, 130.0f - split_x, 5.0f, against_x(130.0f));
        bin.roads[7] = intersection_lane(7, 100.0f, 5.0f, against_x(230.0f));
    }
    if (options.only_straight || options.neighbour_merges) {
        bin.roads[0].exit_lanes = {1};
        bin.roads[2].entry_lanes.clear();
    }
    bin.roads[2].exit_lanes = {4};
    bin.roads[3].entry_lanes = {1};
    bin.roads[4].entry_lanes = {2};
    const size_t from = options.neighbour_oncoming ? 7 : 5, to = options.neighbour_oncoming ? 5 : 7;
    bin.roads[from].exit_lanes = {6};
    bin.roads[6].entry_lanes = {static_cast<int>(from)};
    bin.roads[6].exit_lanes = {static_cast<int>(to)};
    bin.roads[to].entry_lanes = {6};
    if (options.neighbour_merges) {
        bin.roads[0] = intersection_lane(0, 40.0f, 5.0f, along_x(0.0f, 0.0f));
        bin.roads[0].exit_lanes = {1};
        bin.roads[1] = intersection_lane(1, 90.0f, 5.0f, along_x(40.0f, 0.0f));
        bin.roads[1].entry_lanes = {0};
        bin.roads[1].exit_lanes = {3};
        const float length = std::hypot(30.0f, neighbour_y), heading = std::atan2(-neighbour_y, 30.0f);
        bin.roads[6] = intersection_lane(6, length, 5.0f, [&](float s) {
            return std::array<float, 3>{100.0f + s * std::cos(heading), neighbour_y + s * std::sin(heading), heading};
        });
        bin.roads[6].entry_lanes = {5};
        bin.roads[6].exit_lanes = {3};
        bin.roads[3].entry_lanes = {1, 6};
        bin.roads[7].entry_lanes.clear();
    }
    const std::array<std::array<float, 4>, 4> edges = {{{-10.0f, -6.0f, 240.0f, -6.0f}, {-10.0f, 130.0f, 240.0f, 130.0f},
                                                        {-10.0f, -6.0f, -10.0f, 130.0f}, {240.0f, -6.0f, 240.0f, 130.0f}}};
    for (size_t index = 0; index < edges.size(); ++index) {
        spc::BinRoad edge;
        edge.id = static_cast<int>(8 + index);
        edge.type = 21;
        const auto &[x0, y0, x1, y1] = edges[index];
        const float heading = std::atan2(y1 - y0, x1 - x0);
        for (int point = 0; point <= 50; ++point) {
            const float t = static_cast<float>(point) / 50.0f;
            edge.x.push_back(x0 + t * (x1 - x0));
            edge.y.push_back(y0 + t * (y1 - y0));
            edge.z.push_back(0.0f);
            edge.heading.push_back(heading);
        }
        bin.roads.push_back(edge);
    }
    const int frames = 201;
    // the ego: where it is at time t
    constexpr float stop_x = 98.75f;
    const float deceleration = speed * speed / (2.0f * (stop_x - 70.0f));
    const auto ego_at = [&](float t) {
        if (kind == IntersectionEgo::stops) {
            const float braking = std::min(t, speed / deceleration);
            return std::array<float, 3>{70.0f + speed * braking - 0.5f * deceleration * braking * braking, 0.0f, 0.0f};
        }
        float s = (kind == IntersectionEgo::inside ? 110.0f : 70.0f) + speed * t;  // along its path from x = 0
        const auto ramp = [&](float from_x, float to_x) { return std::clamp((s - from_x) / (to_x - from_x), 0.0f, 1.0f); };
        if (kind == IntersectionEgo::joins_neighbour || kind == IntersectionEgo::beyond_neighbour) {
            const float side = options.neighbour_y + (kind == IntersectionEgo::beyond_neighbour ? 2.0f : 0.0f);
            return std::array<float, 3>{s, side * ramp(101.0f, 112.0f), 0.0f};
        }
        if (kind == IntersectionEgo::around) {
            return std::array<float, 3>{s, options.neighbour_y * (ramp(78.0f, 90.0f) - ramp(104.0f, 116.0f)), 0.0f};
        }
        if (kind == IntersectionEgo::starts_over) {
            return std::array<float, 3>{stop_x + speed * std::max(t - 3.0f, 0.0f), 0.0f, 0.0f};
        }
        if (kind == IntersectionEgo::drifts) {
            const float out = std::clamp((s - 85.0f) / 10.0f, 0.0f, 1.0f), back = std::clamp((s - 99.6f) / 6.4f, 0.0f, 1.0f);
            return std::array<float, 3>{s, 1.6f * (out - back), 0.0f};
        }
        const bool turns = turns_left(kind);
        const float turn_x = kind == IntersectionEgo::cuts_early ? 94.1f : 100.0f;
        if (!turns || s <= turn_x) return std::array<float, 3>{s, 0.0f, 0.0f};
        s -= turn_x;
        const float r = kind == IntersectionEgo::cuts_left ? cut_radius : radius;
        if (s <= 0.5f * pi * r) {
            const float angle = s / r;
            return std::array<float, 3>{turn_x + r * std::sin(angle), r - r * std::cos(angle), angle};
        }
        return std::array<float, 3>{turn_x + r, r + s - 0.5f * pi * r, 0.5f * pi};
    };
    spc::BinAgent ego, parked;
    ego.id = 0;
    parked.id = 1;
    ego.type = parked.type = 1;
    for (int frame = 0; frame < frames; ++frame) {
        const float t = 0.1f * static_cast<float>(frame);
        const std::array<float, 3> p = ego_at(t);
        const float moving = kind == IntersectionEgo::stops         ? std::max(speed - deceleration * t, 0.0f)
                             : kind == IntersectionEgo::starts_over && t < 3.0f ? 0.0f
                                                                                : speed;
        ego.x.push_back(p[0]);
        ego.y.push_back(p[1]);
        ego.heading.push_back(p[2]);
        ego.vx.push_back(moving * std::cos(p[2]));
        ego.vy.push_back(moving * std::sin(p[2]));
        parked.x.push_back(225.0f);
        parked.y.push_back(3.5f);
        parked.heading.push_back(0.0f);
        parked.vx.push_back(0.0f);
        parked.vy.push_back(0.0f);
        for (spc::BinAgent *agent : {&ego, &parked}) {
            agent->z.push_back(0.0f);
            agent->length.push_back(4.5f);
            agent->width.push_back(2.0f);
            agent->height.push_back(1.7f);
            agent->valid.push_back(1);
        }
    }
    ego.route = turns_left(kind)                                              ? std::vector<int>{0, 2, 4}
                : kind == IntersectionEgo::inside || options.neighbour_merges ? std::vector<int>{1, 3}
                                                                              : std::vector<int>{0, 1, 3};
    ego.gt_goal = {230.0f, 0.0f, 0.0f};
    parked.gt_goal = {225.0f, 3.5f, 0.0f};
    bin.agents = {ego, parked};
    const auto light = [&](int id, float x, float y, int state, int lane) {
        spc::BinTraffic traffic;
        traffic.id = id;
        traffic.type = 1;
        traffic.stop_line = {x, y - 1.75f, 0.0f, x, y + 1.75f, 0.0f};
        traffic.heading = 0.0f;
        traffic.states.assign(static_cast<size_t>(frames), state);
        traffic.controlled_lanes = {lane};
        return traffic;
    };
    bin.traffic = {light(0, options.neighbour_merges ? 40.0f : 100.0f, 0.0f, straight_state, 1),
                   light(1, 100.0f, 0.0f, left_state, 2)};
    if (options.approach_light) bin.traffic[0].controlled_lanes = {0, 1, 2};
    std::fill(bin.traffic[1].states.begin() + options.left_red_from_frame, bin.traffic[1].states.end(), 1);
    std::fill(bin.traffic[0].states.begin() + options.straight_changes_at_frame, bin.traffic[0].states.end(),
              options.straight_then);
    const int neighbour_lights = options.neighbour_oncoming ? 0 : std::max(options.neighbour_lights_first, 1);
    for (int copy = 0; copy < neighbour_lights; ++copy) {
        const spc::BinTraffic neighbour = light(2 + copy, options.neighbour_line_x, neighbour_y, neighbour_state, 6);
        bin.traffic.insert(options.neighbour_lights_first > 0 ? bin.traffic.begin() : bin.traffic.end(), neighbour);
    }
    // the lane graph: from lane f (row) to goal lane g, the length of the lanes from f up to g, -1 when g is not ahead
    bin.lane_graph_ids = {0, 1, 2, 3, 4, 5, 6, 7};
    std::array<std::vector<int>, 8> ahead = {{{1, 2, 3, 4}, {3}, {4}, {}, {}, {6, 7}, {7}, {}}};
    if (options.neighbour_oncoming || options.neighbour_merges) ahead[5] = ahead[6] = {};  // nobody is routed there
    bin.lane_graph_distances.assign(64, -1.0f);
    for (int lane = 0; lane < 8; ++lane) {
        bin.lane_graph_distances[static_cast<size_t>(lane * 8 + lane)] = 0.0f;
        for (int goal : ahead[static_cast<size_t>(lane)]) {
            float distance = bin.roads[static_cast<size_t>(lane)].length;
            if (goal == 3 || goal == 4) distance += lane == 0 ? bin.roads[goal == 3 ? 1u : 2u].length : 0.0f;
            if (goal == 7 && lane == 5) distance += bin.roads[6].length;
            bin.lane_graph_distances[static_cast<size_t>(lane * 8 + goal)] = distance;
        }
    }
    const std::string id = "intersection", dataset = "synthetic";
    std::copy(id.begin(), id.end(), bin.scenario_id.begin());
    std::copy(dataset.begin(), dataset.end(), bin.dataset_name.begin());
    bin.log_length = frames;
    bin.log_dt = 0.1f;
    bin.has_traffic_phase_section = true;
    bin.has_lane_width_section = true;
    return bin;
}

// The store that the tests above the simulator train on (the tape workers, the env pool's replay workers, the
// trainer's log-replay option): the four NuRec scenes, each on its own map (dataset "nurec"), then the small scenario
// and the rear-end scenario on one map of their own (dataset "synthetic"). Every tape has 67 frames of 0.3 s.
inline Packed pack_training_store(const std::string &name) {
    std::vector<spc::ScenarioBin> maps;
    std::vector<std::string> map_names;
    std::vector<Item> items;
    for (const std::string &path : nurec_scene_paths()) {
        const spc::ScenarioBin scene = read_bin(path);
        maps.push_back(spc::replay_map_only(scene));
        map_names.push_back(std::filesystem::path(path).filename().string());
        items.push_back(Item{subsampled(scene), items.size(), "nurec"});
    }
    REQUIRE(items.size() == 4u);
    maps.push_back(spc::replay_map_only(small_scenario()));
    map_names.push_back("small.bin");
    items.push_back(Item{subsampled(small_scenario()), 4, "synthetic"});
    spc::ScenarioBin rear_end = rear_end_scenario(false);
    const std::string id = "rear-end";
    rear_end.scenario_id.fill('\0');
    std::copy(id.begin(), id.end(), rear_end.scenario_id.begin());
    items.push_back(Item{subsampled(rear_end), 4, "synthetic"});
    return pack(name, maps, map_names, items);
}

// ---- A nuPlan-like scenario, cut from a city map ----

// The source's id of the city's road `road_index`, as these tests make them up: not indices, with gaps.
inline int nuplan_source_id(size_t road_index) { return 500000 + 3 * static_cast<int>(road_index); }

// The city map with the source's lane ids, as 123Drive --no_reindex writes it.
inline spc::ScenarioBin nuplan_city_with_source_ids(const spc::ScenarioBin &city) {
    spc::ScenarioBin with_source_ids = city;
    for (size_t index = 0; index < city.roads.size(); ++index) {
        if (spc::scenario_bin_is_lane_type(city.roads[index].type)) {
            with_source_ids.roads[index].id = nuplan_source_id(index);
        }
    }
    return with_source_ids;
}

// A nuPlan scenario as the converter writes it with --no_reindex --emit_metadata: a crop of its city, recentred, with
// the source's lane ids.
struct NuplanLike {
    spc::ScenarioBin crop;               // the scenario file
    std::array<double, 2> centroid{};    // the crop's origin in the source's world frame (metadata.jsonl)
    std::vector<int> route;              // the ego's route as road indices of the city: three lanes
    std::vector<spc::BinAgent> in_city;  // the crop's agents in the city's frame
    double shift_x = 0.0, shift_y = 0.0; // centroid - city centroid: what the join adds to the crop's x and y
};

// Cut from `city` around the variant-th lane that has an exit with an exit: the roads within 250 m of the lane's
// start, four agents (the ego and a second vehicle driving along the lane, a pedestrian that is valid in log frames
// 40 to 179 only, a standing object of type unknown beside the lane) and a traffic light on the route's second lane.
// 201 frames of 0.099996 s. Each variant has another origin.
inline NuplanLike make_nuplan_like(const spc::ScenarioBin &city, std::array<double, 2> city_centroid, int variant,
                                   const std::string &id) {
    NuplanLike made;
    int skip = variant;
    for (size_t index = 0; index < city.roads.size() && made.route.empty(); ++index) {
        const spc::BinRoad &first = city.roads[index];
        if (!spc::scenario_bin_is_lane_type(first.type) || first.x.size() < 8 || first.exit_lanes.empty()) continue;
        const spc::BinRoad &second = city.roads[static_cast<size_t>(first.exit_lanes[0])];
        if (second.exit_lanes.empty() || second.x.size() < 2) continue;
        if (skip-- > 0) continue;
        made.route = {static_cast<int>(index), first.exit_lanes[0], second.exit_lanes[0]};
    }
    REQUIRE(made.route.size() == 3u);
    const spc::BinRoad &start = city.roads[static_cast<size_t>(made.route[0])];

    // The crop's origin is elsewhere, so its numbers are the city's minus the shift.
    made.centroid = {city_centroid[0] + 361.5756866791 + 17.25 * variant,
                     city_centroid[1] + 430.8259912133 - 9.5 * variant};
    made.shift_x = made.centroid[0] - city_centroid[0];
    made.shift_y = made.centroid[1] - city_centroid[1];
    const auto to_crop_x = [&](float x) { return static_cast<float>(static_cast<double>(x) - made.shift_x); };
    const auto to_crop_y = [&](float y) { return static_cast<float>(static_cast<double>(y) - made.shift_y); };
    spc::ScenarioBin &crop = made.crop;
    for (size_t index = 0; index < city.roads.size(); ++index) {
        const spc::BinRoad &road = city.roads[index];
        if (road.x.empty() || std::hypot(road.x[0] - start.x[0], road.y[0] - start.y[0]) > 250.0f) continue;
        spc::BinRoad copy = road;
        copy.id = spc::scenario_bin_is_lane_type(road.type) ? nuplan_source_id(index)
                                                            : static_cast<int>(crop.roads.size());
        for (float &x : copy.x) x = to_crop_x(x);
        for (float &y : copy.y) y = to_crop_y(y);
        crop.roads.push_back(std::move(copy));
    }
    const int frames = 201;
    const float lane_heading = start.heading[0];
    for (int index = 0; index < 4; ++index) {
        spc::BinAgent agent;
        agent.id = 10 + 7 * index;  // not indices, with gaps
        agent.type = index == 3 ? 0 : index == 2 ? 2 : 1;
        for (int frame = 0; frame < frames; ++frame) {
            const bool valid = index != 2 || (frame >= 40 && frame < 180);
            const float along = (index == 1 ? 9.0f : 0.0f) + (index < 2 ? 0.3f * static_cast<float>(frame) : 5.0f);
            const float aside = index == 2 ? 4.0f - 0.02f * static_cast<float>(frame) : index == 3 ? -6.0f : 0.0f;
            const float x = start.x[0] + along * std::cos(lane_heading) - aside * std::sin(lane_heading);
            const float y = start.y[0] + along * std::sin(lane_heading) + aside * std::cos(lane_heading);
            agent.x.push_back(valid ? x : 0.0f);
            agent.y.push_back(valid ? y : 0.0f);
            agent.z.push_back(0.0f);
            agent.heading.push_back(valid ? lane_heading : 0.0f);
            agent.vx.push_back(valid && index < 2 ? 3.0f * std::cos(lane_heading) : 0.0f);
            agent.vy.push_back(valid && index < 2 ? 3.0f * std::sin(lane_heading) : 0.0f);
            agent.length.push_back(valid ? (index < 2 ? 4.6f : 0.7f) : 0.0f);
            agent.width.push_back(valid ? (index < 2 ? 2.0f : 0.7f) : 0.0f);
            agent.height.push_back(valid ? 1.6f : 0.0f);
            agent.valid.push_back(valid ? 1 : 0);
        }
        agent.gt_goal = {start.x[0], start.y[0], 0.0f};
        if (index == 0) agent.route = made.route;
        if (index == 1) agent.route = {made.route[0]};  // other agents have routes too; they are not used
        made.in_city.push_back(agent);
        for (int &lane : agent.route) lane = nuplan_source_id(static_cast<size_t>(lane));
        for (int frame = 0; frame < frames; ++frame) {
            if (agent.valid[static_cast<size_t>(frame)] == 0) continue;
            agent.x[static_cast<size_t>(frame)] = to_crop_x(agent.x[static_cast<size_t>(frame)]);
            agent.y[static_cast<size_t>(frame)] = to_crop_y(agent.y[static_cast<size_t>(frame)]);
        }
        agent.gt_goal[0] = to_crop_x(agent.gt_goal[0]);
        agent.gt_goal[1] = to_crop_y(agent.gt_goal[1]);
        crop.agents.push_back(agent);
    }
    const spc::BinRoad &second_lane = city.roads[static_cast<size_t>(made.route[1])];
    spc::BinTraffic light;
    light.id = nuplan_source_id(static_cast<size_t>(made.route[1]));
    light.type = 1;
    light.stop_line = {to_crop_x(second_lane.x[0] - 1.0f), to_crop_y(second_lane.y[0] - 1.0f), 0.0f,
                       to_crop_x(second_lane.x[0] + 1.0f), to_crop_y(second_lane.y[0] + 1.0f), 0.0f};
    light.heading = second_lane.heading[0];
    for (int frame = 0; frame < frames; ++frame) light.states.push_back(frame % 90 < 45 ? 1 : 3);
    light.controlled_lanes = {nuplan_source_id(static_cast<size_t>(made.route[1]))};
    crop.traffic.push_back(light);
    const std::string dataset = "nuplan";
    REQUIRE(id.size() < crop.scenario_id.size());
    std::copy(id.begin(), id.end(), crop.scenario_id.begin());
    std::copy(dataset.begin(), dataset.end(), crop.dataset_name.begin());
    crop.log_length = frames;
    crop.log_dt = 0.099996f;
    // the roads carry the city file's optional sections (lane widths, speed zones)
    crop.has_traffic_phase_section = city.has_traffic_phase_section;
    crop.has_lane_width_section = city.has_lane_width_section;
    crop.has_speed_zone_section = city.has_speed_zone_section;
    return made;
}

inline constexpr std::array<double, 2> kPittsburghCentroid = {588256.1498798388, 4475280.170847303};

// The Pittsburgh city map as the packer loads a city: the map file and its conversion with the source's lane ids,
// written into `directory`.
inline spc::ReplayCityMap load_pittsburgh_city(const std::string &directory, const spc::ScenarioBin &city) {
    const std::string city_path = directory + "/nuplan__us-pa-pittsburgh-hazelwood.bin";
    const std::string source_path = directory + "/nuplan__us-pa-pittsburgh-hazelwood.source_ids.bin";
    write_bin(city_path, city);
    write_bin(source_path, nuplan_city_with_source_ids(city));
    std::expected<spc::ReplayCityMap, std::string> loaded
        = spc::replay_load_city(city_path, source_path, kPittsburghCentroid);
    if (!loaded) test::note(loaded.error());
    REQUIRE(loaded.has_value());
    return std::move(*loaded);
}

// A nuPlan-like scenario laid over its city as the packer does it: at the log's rate, in the city's frame, with the
// city file's road indices.
inline spc::ScenarioBin joined_to_city(const NuplanLike &scenario, const spc::ReplayCityMap &city) {
    int index = -1;
    const std::span<const spc::ReplayCityMap> cities(&city, 1);
    std::expected<spc::ScenarioBin, spc::ReplayDropped> joined
        = spc::replay_join_city(scenario.crop, scenario.centroid, cities, &index);
    if (!joined) test::note(joined.error().detail);
    REQUIRE(joined.has_value());
    return std::move(*joined);
}

// ---- Real converted nuPlan scenarios ----

// SPC_REPLAY_NUPLAN_DATA: a folder of real converted nuPlan scenarios with train_sample/ (scenario files and their
// metadata.jsonl), city/ and city_source_ids/ (on the cluster: experiments/log_replay_data/nuplan). Empty when the
// variable is not set; the repository holds no nuPlan scenario.
inline std::string real_nuplan_data() {
    const char *data = std::getenv("SPC_REPLAY_NUPLAN_DATA");
    return data == nullptr ? std::string() : std::string(data);
}

// The packer's options for that folder alone.
inline spc::ReplayPackOptions real_nuplan_options(const std::string &data, const std::string &output_dir) {
    spc::ReplayPackOptions options;
    options.output_dir = output_dir;
    options.nuplan_dir = data + "/train_sample";
    options.nuplan_city_dir = data + "/city";
    options.nuplan_city_source_ids_dir = data + "/city_source_ids";
    options.threads = 8;
    return options;
}

// The files of a converter's metadata.jsonl with their centroids, sorted by file name.
inline std::vector<std::pair<std::string, std::array<double, 2>>> metadata_entries(const std::string &path) {
    std::vector<std::pair<std::string, std::array<double, 2>>> entries;
    const std::string text = file_bytes(path);
    for (size_t begin = 0; begin < text.size();) {
        const size_t end = std::min(text.find('\n', begin), text.size());
        const std::string_view line(text.data() + begin, end - begin);
        begin = end + 1;
        if (line.empty()) continue;
        const std::expected<spc::JsonValue, spc::JsonParseError> value = spc::json_parse(line);
        REQUIRE(value.has_value());
        const spc::JsonValue *file = spc::json_find(*value, "bin_path");
        const spc::JsonValue *centroid = spc::json_find(*value, "centroid");
        REQUIRE(file != nullptr && centroid != nullptr && centroid->array_items.size() >= 2u);
        const auto axis = [&](size_t index) {
            const spc::JsonValue &number = centroid->array_items[index];
            return number.kind == spc::JsonKind::integer ? static_cast<double>(number.integer_value)
                                                         : number.number_value;
        };
        entries.emplace_back(file->string_value, std::array<double, 2>{axis(0), axis(1)});
    }
    std::sort(entries.begin(), entries.end());
    return entries;
}

// Every scenario of options.nuplan_dir that packs, in the order of a store packed from that folder alone:
// function(scenario, city, city_map, frames) gets the scenario's index in the store, the index of its city among the
// cities sorted by file name, the city's map as the simulator loads it, and the scenario laid over the city and
// subsampled. replay_compose_oracle(city_map, frames) is the file the reference loads for it. Returns their number.
template <class Function>
int for_each_real_nuplan_scenario(const spc::ReplayPackOptions &options, Function &&function) {
    std::vector<spc::ReplayCityMap> cities;
    for (const auto &[file, centroid] : metadata_entries(options.nuplan_city_dir + "/metadata.jsonl")) {
        std::expected<spc::ReplayCityMap, std::string> city = spc::replay_load_city(
            options.nuplan_city_dir + "/" + file, options.nuplan_city_source_ids_dir + "/" + file, centroid);
        if (!city) test::note(city.error());
        REQUIRE(city.has_value());
        cities.push_back(std::move(*city));
    }
    int scenario = 0;
    for (const auto &[file, centroid] : metadata_entries(options.nuplan_dir + "/metadata.jsonl")) {
        const std::expected<spc::ScenarioBin, std::string> source
            = spc::scenario_bin_read(options.nuplan_dir + "/" + file);
        if (!source) continue;
        int city = -1;
        const std::expected<spc::ScenarioBin, spc::ReplayDropped> joined
            = spc::replay_join_city(*source, centroid, cities, &city);
        if (!joined) continue;
        const std::expected<spc::ScenarioBin, spc::ReplayDropped> frames
            = spc::replay_subsample(*joined, spc::ReplayTapeOptions{});
        if (!frames) continue;
        const spc::ScenarioBin &city_map = cities[static_cast<size_t>(city)].map;
        if (!spc::replay_make_tape(*frames, spc::replay_road_is_lane(city_map)).has_value()) continue;
        function(scenario, city, city_map, *frames);
        ++scenario;
    }
    return scenario;
}

}  // namespace replay_test
