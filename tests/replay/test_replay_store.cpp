// The scenario store of log-replay training (src/replay/replay_store.hpp writes it, sim/replay_store.h reads it):
//   - the four recorded NuRec scenes pack into a store that opens, passes the tape check and holds the logs;
//   - at every frame a tape's partners are, bit for bit, what the reference's replay holds for the replayed agents
//     of the same scenario (pose, trigonometry, radius, velocity, previous pose, seconds_stopped), on NuRec scenes,
//     on a scenario whose logged ego runs into a partner (remove_bad_trajectories) and on a nuPlan-like scenario
//     joined to a city map;
//   - the nuPlan join finds the city by the route's lanes and moves the scenario into the city's frame;
//   - scenarios that cannot become tapes are dropped with their reason, and damaged stores and tapes are refused;
//   - sim_replay_store_populate maps every page of a store, and says so when the file cannot be read to its end.
#include "tests/replay/replay_store_test_util.hpp"

#include <cstddef>
#include <filesystem>
#include <limits>

namespace {

using replay_test::Block;
using replay_test::block_of;
using replay_test::check_tape;
using replay_test::check_tape_against_reference;
using replay_test::contains;
using replay_test::faults_reading_every_page;
using replay_test::file_bytes;
using replay_test::Item;
using replay_test::kInvalidPosition;
using replay_test::open_error;
using replay_test::pack;
using replay_test::pack_nurec_scenes;
using replay_test::Packed;
using replay_test::same_bits;
using replay_test::small_scenario;
using replay_test::Store;
using replay_test::subsampled;
using replay_test::write_bytes;
using spc::ReplayDrop;
using spc::ReplayTapeOptions;
using spc::ScenarioBin;

constexpr float kStoppedSpeed = 0.2f;  // constants.h AGENT_STOPPED_SPEED_THRESHOLD

ReplayDrop drop_reason(const ScenarioBin &scenario, const ScenarioBin &map) {
    std::expected<ScenarioBin, spc::ReplayDropped> cut = spc::replay_subsample(scenario, ReplayTapeOptions{});
    if (!cut) return cut.error().reason;
    const std::vector<unsigned char> road_is_lane = spc::replay_road_is_lane(map);
    std::expected<spc::ReplayTape, spc::ReplayDropped> tape = spc::replay_make_tape(*cut, road_is_lane);
    return tape ? ReplayDrop::count : tape.error().reason;
}

}  // namespace

TEST_CASE(nurec_scenes_pack_into_a_store_that_opens_and_passes_the_check) {
    const Packed packed = pack_nurec_scenes("nurec_store");
    const Store store(packed.store_path);
    const SimReplayStoreHeader *header = sim_replay_store_header(store.handle);
    CHECK_EQ(header->scenario_count, 4u);
    CHECK_EQ(header->map_count, 4u);
    CHECK_EQ(header->dataset_count, 1u);
    CHECK_EQ(header->frame_stride, 3u);
    CHECK_EQ(header->min_frame_count, 67u);
    CHECK_EQ(header->max_frame_count, 67u);
    CHECK_EQ(header->file_bytes, std::filesystem::file_size(packed.store_path));
    CHECK_EQ(header->trig_fingerprint, sim_replay_trig_fingerprint());
    const SimReplayStoreDataset *dataset = sim_replay_store_dataset(store.handle, 0);
    CHECK_EQ(std::string(dataset->name), "nurec");
    CHECK_EQ(dataset->first_scenario, 0u);
    CHECK_EQ(dataset->scenario_count, 4u);
    uint64_t partner_frames = 0;
    uint32_t max_partners = 0, max_tracks = 0;
    for (int scenario = 0; scenario < 4; ++scenario) {
        const ScenarioBin &oracle = packed.oracles[static_cast<size_t>(scenario)];
        CHECK_EQ(std::string(sim_replay_store_scenario_id(store.handle, scenario)), spc::scenario_bin_id(oracle));
        const SimReplayStoreScenario *entry = sim_replay_store_scenario(store.handle, scenario);
        CHECK_EQ(entry->map, static_cast<uint32_t>(scenario));
        CHECK_EQ(entry->dataset, 0u);
        CHECK_EQ(entry->frame_count, 67u);
        CHECK_EQ(entry->track_count, static_cast<uint32_t>(oracle.agents.size()));
        const SimReplayStoreMap *map = sim_replay_store_map(store.handle, scenario);
        const std::string map_bytes = file_bytes(packed.directory + "/maps/" + map->file);
        CHECK_EQ(map->file_bytes, map_bytes.size());
        CHECK_EQ(map->file_hash, spc::replay_file_hash(map_bytes));
        CHECK_EQ(map->road_count, static_cast<uint32_t>(oracle.roads.size()));
        CHECK_EQ(map->scenario_count, 1u);
        check_tape(store.handle, scenario);
        partner_frames += entry->partner_frame_count;
        max_tracks = std::max(max_tracks, entry->track_count);
        const SimReplayTapeHeader *tape = sim_replay_store_tape(store.handle, scenario);
        for (uint32_t frame = 0; frame < tape->frame_count; ++frame) {
            max_partners = std::max(max_partners, block_of(tape, frame).count);
        }
    }
    CHECK_EQ(header->partner_frame_count, partner_frames);
    CHECK_EQ(header->max_partner_count, max_partners);
    CHECK_EQ(header->max_track_count, max_tracks);
    // the map files are maps: the simulator's loader reads them, and they hold no agent
    for (int scenario = 0; scenario < 4; ++scenario) {
        const std::string path
            = packed.directory + "/maps/" + sim_replay_store_map(store.handle, scenario)->file;
        const ScenarioBin map = replay_test::read_bin(path);
        CHECK(map.agents.empty());
        CHECK(map.traffic.empty());
        CHECK(map.roads == packed.oracles[static_cast<size_t>(scenario)].roads);
    }
}

// What is not a partner's state: the ego's log, the route, the types, the traffic controls, and the blocks' form.
TEST_CASE(a_tape_holds_the_scenario_s_log) {
    const Packed packed = pack_nurec_scenes("nurec_log");
    const Store store(packed.store_path);
    for (int scenario = 0; scenario < 4; ++scenario) {
        const ScenarioBin &oracle = packed.oracles[static_cast<size_t>(scenario)];
        const SimReplayTapeHeader *tape = sim_replay_store_tape(store.handle, scenario);
        const unsigned char *base = reinterpret_cast<const unsigned char *>(tape);
        const size_t frames = tape->frame_count;
        const spc::BinAgent &ego = oracle.agents[0];
        REQUIRE(frames == 67u);
        CHECK_EQ(tape->track_count, static_cast<uint32_t>(oracle.agents.size()));
        CHECK(same_bits(tape->log_dt, oracle.log_dt));
        CHECK_EQ(tape->ego_type, ego.type);
        CHECK_EQ(tape->ego_mark_as_expert, ego.mark_as_expert);
        for (size_t axis = 0; axis < 3; ++axis) CHECK(same_bits(tape->gt_goal[axis], ego.gt_goal[axis]));
        CHECK_EQ(tape->removed_track, SIM_REPLAY_NO_TRACK);  // none of the four scenes has such an agent
        CHECK_EQ(packed.removed_tracks[static_cast<size_t>(scenario)], -1);

        const float *log = reinterpret_cast<const float *>(base + tape->ego_log_offset);
        const std::vector<float> *columns[] = {&ego.x,  &ego.y,      &ego.z,     &ego.heading, &ego.vx,
                                               &ego.vy, &ego.length, &ego.width, &ego.height};
        for (size_t column = 0; column < 9; ++column) {
            CHECK_ARRAY_EQ(std::span<const float>(log + column * frames, frames), *columns[column]);
        }
        CHECK_ARRAY_EQ(std::span<const int>(reinterpret_cast<const int *>(log + 9 * frames), frames), ego.valid);
        REQUIRE(tape->route_length == ego.route.size());
        CHECK_ARRAY_EQ(std::span<const int>(reinterpret_cast<const int *>(base + tape->route_offset), ego.route.size()),
                       ego.route);
        uint32_t typed_at_start = 0;
        for (size_t track = 0; track < oracle.agents.size(); ++track) {
            CHECK_EQ(static_cast<int>(base[tape->track_types_offset + track]), oracle.agents[track].type);
            typed_at_start += track > 0 && oracle.agents[track].valid[0] == 1 && oracle.agents[track].type != 0;
        }
        CHECK_EQ(tape->reset_draw_count, typed_at_start);

        REQUIRE(tape->traffic_count == oracle.traffic.size());
        const SimReplayTapeTraffic *traffic
            = reinterpret_cast<const SimReplayTapeTraffic *>(base + tape->traffic_offset);
        for (size_t index = 0; index < oracle.traffic.size(); ++index) {
            const spc::BinTraffic &source = oracle.traffic[index];
            CHECK_EQ(traffic[index].type, source.type);
            CHECK_ARRAY_EQ(std::span<const float>(traffic[index].stop_line, 6), source.stop_line);
            CHECK(same_bits(traffic[index].heading, source.heading));
            CHECK_EQ(traffic[index].junction_id, source.junction_id);
            REQUIRE(traffic[index].state_count == source.states.size());
            REQUIRE(traffic[index].controlled_count == source.controlled_lanes.size());
            if (!source.states.empty()) {
                CHECK_ARRAY_EQ(std::span<const int>(reinterpret_cast<const int *>(base + traffic[index].states_offset),
                                                    source.states.size()),
                               source.states);
            }
            if (!source.controlled_lanes.empty()) {
                CHECK_ARRAY_EQ(
                    std::span<const int>(reinterpret_cast<const int *>(base + traffic[index].controlled_offset),
                                         source.controlled_lanes.size()),
                    source.controlled_lanes);
            }
        }

        // The blocks: the valid partners in agent order with the log's numbers, entries behind them empty.
        int wrong = 0;
        for (size_t frame = 0; frame < frames; ++frame) {
            const Block block = block_of(tape, static_cast<uint32_t>(frame));
            uint32_t entry = 0;
            for (size_t track = 1; track < oracle.agents.size(); ++track) {
                const spc::BinAgent &agent = oracle.agents[track];
                if (agent.valid[frame] != 1) continue;
                if (entry >= block.count) {
                    ++wrong;
                    break;
                }
                wrong += block.index(SIM_REPLAY_TRACK, entry) != track;
                wrong += !same_bits(block.value(SIM_REPLAY_X, entry), agent.x[frame]);
                wrong += !same_bits(block.value(SIM_REPLAY_Y, entry), agent.y[frame]);
                wrong += !same_bits(block.value(SIM_REPLAY_Z, entry), agent.z[frame]);
                wrong += !same_bits(block.value(SIM_REPLAY_HEADING, entry), agent.heading[frame]);
                wrong += !same_bits(block.value(SIM_REPLAY_LENGTH, entry), agent.length[frame]);
                wrong += !same_bits(block.value(SIM_REPLAY_WIDTH, entry), agent.width[frame]);
                wrong += !same_bits(block.value(SIM_REPLAY_HEIGHT, entry), agent.height[frame]);
                // frame 0 is the state after a reset: no motion (an agent of type unknown keeps the motion it has,
                // which the comparison with the reference covers)
                if (frame > 0 || agent.type != 0) {
                    wrong += !same_bits(block.value(SIM_REPLAY_VX, entry), frame == 0 ? 0.0f : agent.vx[frame]);
                    wrong += !same_bits(block.value(SIM_REPLAY_VY, entry), frame == 0 ? 0.0f : agent.vy[frame]);
                }
                const bool had_previous = frame > 0 && agent.valid[frame - 1] == 1;
                wrong += (block.index(SIM_REPLAY_PREVIOUS, entry) != SIM_REPLAY_NO_SLOT) != had_previous;
                ++entry;
            }
            wrong += entry != block.count;
            for (uint32_t padding = block.count; padding < sim_replay_padded(block.count); ++padding) {
                for (int array = 0; array < SIM_REPLAY_FLOAT_ARRAYS; ++array) {
                    wrong += !same_bits(block.value(static_cast<SimReplayFloatArray>(array), padding), 0.0f);
                }
                wrong += block.index(SIM_REPLAY_TRACK, padding) != SIM_REPLAY_NO_SLOT;
                wrong += block.index(SIM_REPLAY_PREVIOUS, padding) != SIM_REPLAY_NO_SLOT;
                wrong += block.index(SIM_REPLAY_STOPPED_STEPS, padding) != 0;
            }
        }
        CHECK_EQ(wrong, 0);
    }
}

TEST_CASE(a_tape_s_partners_are_the_reference_s_replayed_agents) {
    const Packed packed = pack_nurec_scenes("nurec_reference");
    const Store store(packed.store_path);
    int unknown_with_motion = 0;
    for (int scenario = 0; scenario < 4; ++scenario) {
        unknown_with_motion
            += check_tape_against_reference(store.handle, scenario, packed.oracle_paths[static_cast<size_t>(scenario)]);
    }
    test::note(std::format("agents of type unknown that the reference shows with motion at frame 0: {}",
                           unknown_with_motion));
}

// seconds_stopped, the previous pose across a gap, an agent that appears and disappears, and agents of type
// unknown, on a scenario built for them.
TEST_CASE(stopped_steps_gaps_and_unknown_agents_match_the_reference) {
    ScenarioBin scenario = small_scenario();
    // partner 1 stands for the first 6 s, drives for 4 s and stands again: its count of stopped steps restarts
    spc::BinAgent &stander = scenario.agents[1];
    for (size_t frame = 60; frame < 100; ++frame) {
        stander.vx[frame] = 1.0f;
        stander.x[frame] = 110.0f + 0.1f * static_cast<float>(frame - 60);
    }
    for (size_t frame = 100; frame < stander.x.size(); ++frame) stander.x[frame] = 114.0f;
    // Agents of type unknown: the reference's reset gives them their pose and leaves their motion alone, so at frame 0
    // they show what its pass over the log (remove_bad_trajectories) left.
    //   3: valid in every frame and moving ever faster: the velocity of the pass's last frame
    //   4: moving, gone after log frame 99: none, the pass found it invalid
    //   5: moving, away in log frames 60 to 119 and back: none either, the pass does not move it again
    //   6: standing with a heading in the third quadrant: update_agent_speed's signed speed of a standing agent is -0
    for (int index = 3; index < 7; ++index) {
        spc::BinAgent unknown = scenario.agents[1];
        unknown.id = index;
        unknown.type = 0;
        for (size_t frame = 0; frame < unknown.x.size(); ++frame) {
            const bool valid = index == 3 || index == 6 || (index == 4 && frame < 100)
                               || (index == 5 && (frame < 60 || frame >= 120));
            const float moved = index == 6 ? 0.0f : 0.01f * static_cast<float>(frame);
            unknown.x[frame] = valid ? 130.0f + 10.0f * static_cast<float>(index) : 0.0f;
            unknown.y[frame] = valid ? (index % 2 == 0 ? -3.0f - moved : 3.0f + moved) : 0.0f;
            unknown.heading[frame] = valid && index >= 5 ? -2.5f : 0.0f;
            unknown.vx[frame] = valid && index == 5 ? -0.2f : 0.0f;
            unknown.vy[frame] = !valid || index == 6 ? 0.0f : index % 2 == 0 ? -0.1f : 0.1f;
            if (index == 3) unknown.vy[frame] = 0.05f + 0.0005f * static_cast<float>(frame);  // at most 0.15 m/s
            unknown.length[frame] = valid ? 1.0f : 0.0f;
            unknown.width[frame] = valid ? 1.0f : 0.0f;
            unknown.height[frame] = valid ? 1.7f : 0.0f;
            unknown.valid[frame] = valid ? 1 : 0;
        }
        scenario.agents.push_back(unknown);
    }
    const ScenarioBin map = spc::replay_map_only(scenario);
    const Packed packed = pack("small", {map}, {"small.bin"}, {Item{subsampled(scenario), 0, "synthetic"}});
    const Store store(packed.store_path);
    check_tape(store.handle, 0);
    const int unknown_with_motion = check_tape_against_reference(store.handle, 0, packed.oracle_paths[0]);
    CHECK_EQ(unknown_with_motion, 2);  // agents 3 and 6

    const SimReplayTapeHeader *tape = sim_replay_store_tape(store.handle, 0);
    CHECK_EQ(tape->reset_draw_count, 1u);  // partner 1; the pedestrian is not there yet, the unknown ones draw none
    // frame 0: the stander and the four agents of type unknown
    const Block start = block_of(tape, 0);
    REQUIRE(start.count == 5u);
    // agent 3: the velocity of the pass's last frame, tape frame 65 (log frame 195), not of the tape's last
    const float left_vy = 0.05f + 0.0005f * 195.0f;
    const float expected_vy[5] = {0.0f, left_vy, 0.0f, 0.0f, 0.0f};
    const float expected_speed[5] = {0.0f, std::sqrt(0.0f * 0.0f + left_vy * left_vy), 0.0f, 0.0f, -0.0f};
    for (uint32_t entry = 0; entry < 5; ++entry) {
        CHECK_EQ(start.index(SIM_REPLAY_TRACK, entry), entry == 0 ? 1 : static_cast<int>(entry) + 2);
        CHECK(same_bits(start.value(SIM_REPLAY_VX, entry), 0.0f));
        CHECK(same_bits(start.value(SIM_REPLAY_VY, entry), expected_vy[entry]));
        CHECK(same_bits(start.value(SIM_REPLAY_SPEED_SIGNED, entry), expected_speed[entry]));
    }
    // the pedestrian is in tape frames 10 to 49 (log frames 30 to 147), agent 4 in frames 0 to 33, agent 5 in
    // frames 0 to 19 and from 40 on
    for (uint32_t frame = 0; frame < tape->frame_count; ++frame) {
        const Block block = block_of(tape, frame);
        const bool pedestrian_there = frame >= 10 && frame < 50;
        const uint32_t others = 2u + (frame < 34 ? 1u : 0u) + (frame < 20 || frame >= 40 ? 1u : 0u);
        REQUIRE(block.count == (pedestrian_there ? 2u : 1u) + others);
        const uint32_t stander_entry = 0;
        CHECK_EQ(block.index(SIM_REPLAY_TRACK, stander_entry), 1);
        // log frames 3 .. 57 stand (19 steps), 60 .. 99 drive, 102 .. stand again
        const uint32_t expected = frame == 0 ? 0u : frame < 20 ? frame : frame < 34 ? 0u : frame - 33;
        CHECK_EQ(block.index(SIM_REPLAY_STOPPED_STEPS, stander_entry), expected);
        if (pedestrian_there) {
            CHECK_EQ(block.index(SIM_REPLAY_TRACK, 1), 2);
            CHECK_EQ(block.index(SIM_REPLAY_PREVIOUS, 1) == SIM_REPLAY_NO_SLOT, frame == 10);
            // invalid until now, and an invalid agent counts as stopped: its speed of 0.5 m/s then ends the count
            CHECK_EQ(block.index(SIM_REPLAY_STOPPED_STEPS, 1), 0);
        }
    }
    CHECK(kStoppedSpeed > 0.1f);  // agent 3's 0.1 m/s counts as stopped
    CHECK_EQ(block_of(tape, 66).index(SIM_REPLAY_TRACK, 1), 3);
    CHECK_EQ(block_of(tape, 66).index(SIM_REPLAY_STOPPED_STEPS, 1), 66);
}

// A replayed agent that the logged ego runs into is not in frame 0 (remove_bad_trajectories), and from frame 1 on
// it is, without a previous pose.
TEST_CASE(a_partner_the_logged_ego_hits_is_left_out_of_frame_0) {
    ScenarioBin scenario = small_scenario();
    // partner 1 stands on the ego's path: the ego's log reaches x = 30 at frame 100
    spc::BinAgent &obstacle = scenario.agents[1];
    for (size_t frame = 0; frame < obstacle.x.size(); ++frame) obstacle.x[frame] = 32.0f;
    const ScenarioBin map = spc::replay_map_only(scenario);
    const Packed packed = pack("bad_trajectory", {map}, {"small.bin"}, {Item{subsampled(scenario), 0, "synthetic"}});
    CHECK_EQ(packed.removed_tracks[0], 1);
    const Store store(packed.store_path);
    check_tape(store.handle, 0);
    const SimReplayTapeHeader *tape = sim_replay_store_tape(store.handle, 0);
    CHECK_EQ(tape->removed_track, 1u);
    CHECK_EQ(tape->reset_draw_count, 0u);
    CHECK_EQ(block_of(tape, 0).count, 0u);
    const Block second = block_of(tape, 1);
    REQUIRE(second.count == 1u);
    CHECK_EQ(second.index(SIM_REPLAY_TRACK, 0), 1);
    CHECK_EQ(second.index(SIM_REPLAY_PREVIOUS, 0), SIM_REPLAY_NO_SLOT);
    CHECK_EQ(second.value(SIM_REPLAY_DISP, 0), 0.0f);
    CHECK_EQ(block_of(tape, 2).index(SIM_REPLAY_PREVIOUS, 0), 0);
    // the oracle file holds the log as it is: the reference takes the agent out itself
    CHECK_EQ(packed.oracles[0].agents[1].valid[0], 1);
    check_tape_against_reference(store.handle, 0, packed.oracle_paths[0]);
}

TEST_CASE(scenarios_that_cannot_become_tapes_are_dropped_with_their_reason) {
    const ScenarioBin good = small_scenario();
    const ScenarioBin map = spc::replay_map_only(good);
    CHECK(drop_reason(good, map) == ReplayDrop::count);  // it packs

    ScenarioBin bad = good;
    bad.agents.clear();
    CHECK(drop_reason(bad, map) == ReplayDrop::no_agents);
    bad = good;
    bad.agents[0].route.clear();
    CHECK(drop_reason(bad, map) == ReplayDrop::ego_route);
    bad = good;
    bad.agents[0].route = {0, 2};  // road 2 is a road edge
    CHECK(drop_reason(bad, map) == ReplayDrop::ego_route);
    bad = good;
    bad.agents[0].route = {0, 4};  // the map has four roads
    CHECK(drop_reason(bad, map) == ReplayDrop::ego_route);
    bad = good;
    for (spc::BinAgent &agent : bad.agents) {
        for (std::vector<float> *column : {&agent.x, &agent.y, &agent.z, &agent.heading, &agent.vx, &agent.vy,
                                           &agent.length, &agent.width, &agent.height}) {
            column->resize(198);
        }
        agent.valid.resize(198);
    }
    bad.traffic[0].states.resize(198);
    CHECK(drop_reason(bad, map) == ReplayDrop::too_short);  // 67 frames at stride 3 need 199
    bad = good;
    bad.agents[2].valid.pop_back();
    for (std::vector<float> *column : {&bad.agents[2].x, &bad.agents[2].y, &bad.agents[2].z, &bad.agents[2].heading,
                                       &bad.agents[2].vx, &bad.agents[2].vy, &bad.agents[2].length,
                                       &bad.agents[2].width, &bad.agents[2].height}) {
        column->pop_back();
    }
    CHECK(drop_reason(bad, map) == ReplayDrop::frame_count);
    bad = good;
    bad.traffic[0].states.resize(100);
    CHECK(drop_reason(bad, map) == ReplayDrop::frame_count);
    bad = good;
    bad.agents[1].valid[6] = 2;
    CHECK(drop_reason(bad, map) == ReplayDrop::valid_flag);
    bad = good;
    bad.agents[1].valid[7] = 2;  // not a frame of the tape
    CHECK(drop_reason(bad, map) == ReplayDrop::count);
    bad = good;
    bad.agents[0].valid[9] = 0;
    CHECK(drop_reason(bad, map) == ReplayDrop::ego_invalid);
    for (const int type : {0, 2, 3}) {  // unknown, pedestrian, cyclist: the ego is a vehicle
        bad = good;
        bad.agents[0].type = type;
        CHECK(drop_reason(bad, map) == ReplayDrop::ego_type);
    }
    bad = good;
    bad.agents[1].vy[12] = std::numeric_limits<float>::quiet_NaN();
    CHECK(drop_reason(bad, map) == ReplayDrop::not_finite);
    bad = good;
    bad.agents[2].x[0] = std::numeric_limits<float>::infinity();  // an invalid frame's numbers are not read
    CHECK(drop_reason(bad, map) == ReplayDrop::count);
    bad = good;
    bad.traffic[0].stop_line[4] = std::numeric_limits<float>::infinity();
    CHECK(drop_reason(bad, map) == ReplayDrop::not_finite);
    bad = good;
    bad.agents[1].x[30] = -9000.0f;
    bad.agents[1].y[30] = -9500.0f;
    CHECK(drop_reason(bad, map) == ReplayDrop::invalid_position);
    bad = good;
    bad.agents[1].x[30] = -9000.0f;  // far from the corner where invalid agents are parked
    CHECK(drop_reason(bad, map) == ReplayDrop::count);
    bad = good;
    bad.traffic[0].controlled_lanes = {3};
    CHECK(drop_reason(bad, map) == ReplayDrop::traffic_lane);
    for (int reason = 0; reason < static_cast<int>(ReplayDrop::count); ++reason) {
        CHECK(std::string(spc::replay_drop_name(static_cast<ReplayDrop>(reason))) != "unknown");
    }
}

// A nuPlan scenario is a crop of its city around the ego, recentred, with the source's lane ids. Built here from the
// Pittsburgh city map: the join must find the city, put every agent back where the city has it and turn lane ids
// into the city file's road indices; the tape then matches the reference on the city map.
TEST_CASE(a_nuplan_scenario_joins_its_city) {
    const std::string directory = replay_test::fresh_directory("nuplan_join");
    const ScenarioBin city = replay_test::read_bin(replay_test::pittsburgh_map_path());
    const ScenarioBin with_source_ids = replay_test::nuplan_city_with_source_ids(city);
    const std::string city_path = directory + "/nuplan__us-pa-pittsburgh-hazelwood.bin";
    const std::string source_path = directory + "/source_ids.bin";
    replay_test::write_bin(city_path, city);
    replay_test::write_bin(source_path, with_source_ids);
    const std::array<double, 2> city_centroid = {588256.1498798388, 4475280.170847303};
    std::expected<spc::ReplayCityMap, std::string> loaded
        = spc::replay_load_city(city_path, source_path, city_centroid);
    if (!loaded) test::note(loaded.error());
    REQUIRE(loaded.has_value());
    std::vector<spc::ReplayCityMap> cities;
    // a second city with other lanes in front of it: the join must pick by the lanes, not by position
    spc::ReplayCityMap other = *loaded;
    other.file_name = "other-city.bin";
    other.lane_index.clear();
    for (const auto &[id, index] : loaded->lane_index) other.lane_index.emplace(id + 1, index);
    cities.push_back(std::move(other));
    cities.push_back(std::move(*loaded));

    const replay_test::NuplanLike made = replay_test::make_nuplan_like(city, city_centroid, 0, "nuplan-like");
    const ScenarioBin &crop = made.crop;
    const std::vector<int> &route = made.route;
    const std::vector<spc::BinAgent> &in_city = made.in_city;
    const std::array<double, 2> centroid = made.centroid;
    const double shift_x = made.shift_x, shift_y = made.shift_y;
    const spc::BinRoad &second_lane = city.roads[static_cast<size_t>(route[1])];

    int city_index = -1;
    std::expected<ScenarioBin, spc::ReplayDropped> joined = spc::replay_join_city(crop, centroid, cities, &city_index);
    if (!joined) test::note(joined.error().detail);
    REQUIRE(joined.has_value());
    CHECK_EQ(city_index, 1);
    CHECK(joined->roads.empty());
    REQUIRE(joined->agents.size() == 4u);
    CHECK_ARRAY_EQ(joined->agents[0].route, route);
    CHECK(joined->agents[1].route.empty());
    float worst = 0.0f;
    int not_moved_once = 0, invalid_frames_changed = 0;
    for (size_t index = 0; index < 4; ++index) {
        const spc::BinAgent &agent = joined->agents[index];
        const spc::BinAgent &expected = in_city[index];
        CHECK_EQ(agent.id, static_cast<int>(index));
        CHECK_EQ(agent.type, expected.type);
        CHECK_ARRAY_EQ(agent.valid, expected.valid);
        CHECK_ARRAY_EQ(agent.heading, expected.heading);
        CHECK_ARRAY_EQ(agent.vx, expected.vx);
        for (size_t frame = 0; frame < agent.x.size(); ++frame) {
            if (agent.valid[frame] == 0) {
                invalid_frames_changed += agent.x[frame] != 0.0f || agent.y[frame] != 0.0f;
                continue;
            }
            // moved in double and rounded once
            const float moved_x = static_cast<float>(static_cast<double>(crop.agents[index].x[frame]) + shift_x);
            const float moved_y = static_cast<float>(static_cast<double>(crop.agents[index].y[frame]) + shift_y);
            not_moved_once += !same_bits(agent.x[frame], moved_x) || !same_bits(agent.y[frame], moved_y);
            worst = std::max({worst, std::fabs(agent.x[frame] - expected.x[frame]),
                              std::fabs(agent.y[frame] - expected.y[frame])});
        }
    }
    CHECK_EQ(not_moved_once, 0);
    CHECK_EQ(invalid_frames_changed, 0);  // an invalid frame's numbers are left as they are
    CHECK(worst < 1e-3f);  // back where the city has them, within the rounding of two float conversions
    test::note(std::format("largest distance of a joined pose from its place in the city: {} m", worst));
    REQUIRE(joined->traffic.size() == 1u);
    CHECK_EQ(joined->traffic[0].id, 0);
    CHECK_ARRAY_EQ(joined->traffic[0].controlled_lanes, std::vector<int>{route[1]});
    CHECK_NEAR(joined->traffic[0].stop_line[0], second_lane.x[0] - 1.0f, 1e-3);
    CHECK_NEAR(joined->traffic[0].stop_line[4], second_lane.y[0] + 1.0f, 1e-3);
    CHECK_EQ(joined->traffic[0].stop_line[2], 0.0f);

    // into a store, and against the reference on the city map
    const Packed packed = pack("nuplan_store", {city}, {"nuplan__us-pa-pittsburgh-hazelwood.bin"},
                               {Item{subsampled(*joined), 0, "nuplan"}});
    const Store store(packed.store_path);
    check_tape(store.handle, 0);
    CHECK_EQ(sim_replay_store_map(store.handle, 0)->road_count, static_cast<uint32_t>(city.roads.size()));
    CHECK_EQ(sim_replay_store_tape(store.handle, 0)->log_dt, 0.099996f * 3.0f);
    check_tape_against_reference(store.handle, 0, packed.oracle_paths[0]);

    // what does not join
    const auto join_error = [&](const ScenarioBin &scenario, std::array<double, 2> centre) {
        int index = -1;
        std::expected<ScenarioBin, spc::ReplayDropped> result = spc::replay_join_city(scenario, centre, cities, &index);
        CHECK_EQ(index, result ? 1 : -1);
        return result ? ReplayDrop::count : result.error().reason;
    };
    CHECK(join_error(crop, centroid) == ReplayDrop::count);
    CHECK(join_error(crop, {centroid[0] + 2.0, centroid[1]}) == ReplayDrop::city_not_found);  // lanes elsewhere
    ScenarioBin bad = crop;
    bad.agents[0].route.push_back(12345);
    CHECK(join_error(bad, centroid) == ReplayDrop::city_not_found);
    bad = crop;
    bad.agents[0].route.clear();
    CHECK(join_error(bad, centroid) == ReplayDrop::ego_route);
    bad = crop;
    bad.traffic[0].controlled_lanes = {12345};
    CHECK(join_error(bad, centroid) == ReplayDrop::traffic_lane);
    bad = crop;
    bad.roads.clear();  // nothing to place the scenario by
    CHECK(join_error(bad, centroid) == ReplayDrop::city_not_found);
    bad = crop;
    bad.agents.clear();
    CHECK(join_error(bad, centroid) == ReplayDrop::no_agents);

    // a city whose two conversions differ is refused
    ScenarioBin moved_city = with_source_ids;
    moved_city.roads[5].x[0] += 1.0f;
    replay_test::write_bin(directory + "/moved.bin", moved_city);
    CHECK(!spc::replay_load_city(city_path, directory + "/moved.bin", city_centroid).has_value());
    CHECK(!spc::replay_load_city(source_path, source_path, city_centroid).has_value());  // ids are not indices
}

TEST_CASE(a_damaged_store_is_refused) {
    const Packed packed = pack_nurec_scenes("nurec_damaged");
    const std::string good = file_bytes(packed.store_path);
    const std::string path = packed.directory + "/damaged.bin";
    SimReplayStoreHeader header;
    std::memcpy(&header, good.data(), sizeof header);
    const auto with_header = [&](const SimReplayStoreHeader &changed) {
        std::string bytes = good;
        std::memcpy(bytes.data(), &changed, sizeof changed);
        write_bytes(path, bytes);
        return open_error(path);
    };
    CHECK_EQ(open_error(packed.store_path), "");
    CHECK(contains(open_error(packed.directory + "/none.bin"), "opening the scenario store"));
    write_bytes(path, std::string_view(good).substr(0, 100));
    CHECK(contains(open_error(path), "less than a header"));
    write_bytes(path, std::string_view(good).substr(0, good.size() - 64));
    CHECK(contains(open_error(path), "partial copy"));
    write_bytes(path, good + std::string(64, '\0'));
    CHECK(contains(open_error(path), "partial copy"));
    SimReplayStoreHeader changed = header;
    changed.magic[0] = 'X';
    CHECK(contains(with_header(changed), "not a scenario store"));
    changed = header;
    changed.version = 2;
    CHECK(contains(with_header(changed), "version 2"));
    changed = header;
    changed.scenarios_offset += 4;
    CHECK(contains(with_header(changed), "not aligned"));
    changed = header;
    changed.ids_offset = header.file_bytes;
    CHECK(contains(with_header(changed), "outside the file"));
    changed = header;
    changed.maps_offset = UINT64_MAX - 63;
    CHECK(contains(with_header(changed), "outside the file"));
    changed = header;
    changed.scenario_count = 0;
    CHECK(contains(with_header(changed), "must be > 0"));
    changed = header;
    changed.scenario_count = 3;
    CHECK(contains(with_header(changed), "the datasets hold 4 scenarios, the store 3"));
    changed = header;
    changed.max_frame_count = 66;
    CHECK(contains(with_header(changed), "maxima are impossible"));

    // the tables' entries
    const auto with_bytes = [&](uint64_t offset, const void *value, size_t size) {
        std::string bytes = good;
        std::memcpy(bytes.data() + offset, value, size);
        write_bytes(path, bytes);
        return open_error(path);
    };
    SimReplayStoreScenario scenario;
    const uint64_t second_scenario = header.scenarios_offset + sizeof scenario;
    std::memcpy(&scenario, good.data() + second_scenario, sizeof scenario);
    SimReplayStoreScenario bad_scenario = scenario;
    bad_scenario.tape_offset = header.file_bytes - 64;
    CHECK(contains(with_bytes(second_scenario, &bad_scenario, sizeof bad_scenario),
                   "scenario 1: its tape lies outside"));
    bad_scenario = scenario;
    bad_scenario.map = 4;
    CHECK(contains(with_bytes(second_scenario, &bad_scenario, sizeof bad_scenario), "scenario 1 names map 4"));
    bad_scenario = scenario;
    bad_scenario.frame_count = 68;
    CHECK(contains(with_bytes(second_scenario, &bad_scenario, sizeof bad_scenario), "outside the store's range"));
    const char slash = '/';
    CHECK(contains(with_bytes(header.maps_offset + 3, &slash, 1), "no plain file name"));
    const char nothing = '\0';
    CHECK(contains(with_bytes(header.ids_offset + SIM_REPLAY_ID_BYTES, &nothing, 1), "scenario 1 has no id"));
    CHECK(contains(with_bytes(header.datasets_offset, &nothing, 1), "dataset 0 of the store has no name"));

    // A tape that the tables do not show to be damaged: the tape check finds it. The tape is the first with a frame
    // of two partners or more whose first partner was there one frame earlier.
    int target = -1;
    uint32_t target_frame = 0;
    {
        const Store store(packed.store_path);
        for (int index = 0; index < 4 && target < 0; ++index) {
            const SimReplayTapeHeader *candidate = sim_replay_store_tape(store.handle, index);
            for (uint32_t frame = 1; frame < candidate->frame_count && target < 0; ++frame) {
                const Block block = block_of(candidate, frame);
                if (block.count >= 2 && block.index(SIM_REPLAY_PREVIOUS, 0) != SIM_REPLAY_NO_SLOT) {
                    target = index;
                    target_frame = frame;
                }
            }
        }
    }
    REQUIRE(target >= 0);
    std::memcpy(&scenario, good.data() + header.scenarios_offset + static_cast<size_t>(target) * sizeof scenario,
                sizeof scenario);
    const auto tape_error = [&](uint64_t offset, const void *value, size_t size) {
        std::string bytes = good;
        std::memcpy(bytes.data() + offset, value, size);
        write_bytes(path, bytes);
        const Store store(path);
        char error[SIM_ERROR_CAPACITY] = {};
        const int status = sim_replay_store_check_tape(store.handle, target, error, sizeof error);
        CHECK_EQ(status, error[0] == '\0' ? 0 : -1);
        return std::string(error);
    };
    SimReplayTapeHeader tape;
    std::memcpy(&tape, good.data() + scenario.tape_offset, sizeof tape);
    const uint32_t zero = 0;
    CHECK_EQ(tape_error(scenario.tape_offset + offsetof(SimReplayTapeHeader, reserved), &zero, sizeof zero), "");
    const auto header_error = [&](size_t field_offset, uint32_t field_value) {
        return tape_error(scenario.tape_offset + field_offset, &field_value, sizeof field_value);
    };
    CHECK(contains(header_error(offsetof(SimReplayTapeHeader, scenario), tape.scenario + 1),
                   "not the scenario table's entry"));
    CHECK(contains(header_error(offsetof(SimReplayTapeHeader, frames_offset), tape.tape_bytes),
                   "a section lies outside the tape"));
    CHECK(contains(header_error(offsetof(SimReplayTapeHeader, route_length), 0), "a route of 0"));
    CHECK(contains(header_error(offsetof(SimReplayTapeHeader, ego_type), 0), "a tape's ego is a vehicle"));
    const int32_t no_road = static_cast<int32_t>(
        sim_replay_store_map(Store(packed.store_path).handle, static_cast<int>(tape.map))->road_count);
    CHECK(contains(tape_error(scenario.tape_offset + tape.route_offset, &no_road, sizeof no_road),
                   "is no road of map"));
    const int32_t invalid = 0;
    CHECK(contains(tape_error(scenario.tape_offset + tape.ego_log_offset + 67 * 9 * 4 + 5 * 4, &invalid,
                              sizeof invalid),
                   "the ego is not valid in frame 5"));
    const float not_a_number = std::numeric_limits<float>::quiet_NaN();
    CHECK(contains(tape_error(scenario.tape_offset + tape.ego_log_offset + 67 * 4 + 7 * 4, &not_a_number,
                              sizeof not_a_number),
                   "the ego's log holds a number that is not finite in frame 7"));
    CHECK(contains(header_error(offsetof(SimReplayTapeHeader, reset_draw_count), tape.reset_draw_count + 1),
                   "typed partners in frame 0"));
    // a frame's block
    SimReplayTapeFrame frame_entry;
    const uint64_t frame_entry_offset
        = scenario.tape_offset + tape.frames_offset + target_frame * sizeof frame_entry;
    std::memcpy(&frame_entry, good.data() + frame_entry_offset, sizeof frame_entry);
    const uint64_t padded = sim_replay_padded(frame_entry.count);
    const uint64_t block = scenario.tape_offset + frame_entry.block_offset;
    const uint64_t track_array = block + padded * SIM_REPLAY_FLOAT_ARRAYS * sizeof(float);
    const uint64_t previous_array = track_array + padded * sizeof(uint16_t);
    const uint64_t stopped_array = previous_array + padded * sizeof(uint16_t);
    uint16_t entry = 0;
    CHECK(contains(tape_error(track_array, &entry, sizeof entry), "not ascending partners"));  // track 0 is the ego
    std::memcpy(&entry, good.data() + track_array, sizeof entry);  // the first's track again
    CHECK(contains(tape_error(track_array + sizeof entry, &entry, sizeof entry), "not ascending partners"));
    entry = static_cast<uint16_t>(tape.track_count);
    CHECK(contains(tape_error(track_array + sizeof entry, &entry, sizeof entry), "not ascending partners"));
    std::memcpy(&entry, good.data() + previous_array, sizeof entry);
    REQUIRE(entry != SIM_REPLAY_NO_SLOT);
    entry = static_cast<uint16_t>(entry + 1);
    CHECK(contains(tape_error(previous_array, &entry, sizeof entry), "names a previous entry that is not its track"));
    entry = static_cast<uint16_t>(target_frame + 1);
    CHECK(contains(tape_error(stopped_array, &entry, sizeof entry),
                   std::format("stood for {} steps", target_frame + 1)));
    CHECK(contains(tape_error(block + sizeof(float), &not_a_number, sizeof not_a_number), "not finite"));
    // The displacement, which a lean step tests collisions with, is the distance to the previous pose: of a partner
    // that was there one frame earlier (the target frame's first) and of one that was not (the first partner of the
    // tape's first frame with partners: zero).
    const uint64_t displacement_array = block + padded * SIM_REPLAY_DISP * sizeof(float);
    float displacement;
    std::memcpy(&displacement, good.data() + displacement_array, sizeof displacement);
    displacement += 0.5f;
    CHECK(contains(tape_error(displacement_array, &displacement, sizeof displacement),
                   std::format("frame {} entry 0's displacement is not the distance to its previous pose",
                               target_frame)));
    SimReplayTapeFrame first_frame{};
    uint32_t first_with_partners = 0;
    for (; first_with_partners < target_frame; ++first_with_partners) {
        std::memcpy(&first_frame,
                    good.data() + scenario.tape_offset + tape.frames_offset + first_with_partners * sizeof first_frame,
                    sizeof first_frame);
        if (first_frame.count > 0) break;
    }
    REQUIRE(first_with_partners < target_frame);  // the target frame's first partner was there one frame earlier
    const uint64_t first_displacement_array = scenario.tape_offset + first_frame.block_offset
                                              + sim_replay_padded(first_frame.count) * SIM_REPLAY_DISP * sizeof(float);
    std::memcpy(&displacement, good.data() + first_displacement_array, sizeof displacement);
    CHECK_EQ(displacement, 0.0f);
    displacement = 0.5f;
    CHECK(contains(tape_error(first_displacement_array, &displacement, sizeof displacement),
                   std::format("frame {} entry 0's displacement is not the distance to its previous pose",
                               first_with_partners)));
    SimReplayTapeFrame bad_frame = frame_entry;
    bad_frame.block_offset = tape.tape_bytes - 64;
    if (sim_replay_block_bytes(frame_entry.count) > 64) {
        CHECK(contains(tape_error(frame_entry_offset, &bad_frame, sizeof bad_frame), "lies outside the tape"));
    }
    bad_frame = frame_entry;
    bad_frame.block_offset += 4;
    CHECK(contains(tape_error(frame_entry_offset, &bad_frame, sizeof bad_frame), "lies outside the tape"));
    bad_frame = frame_entry;
    bad_frame.count = tape.track_count;
    CHECK(contains(tape_error(frame_entry_offset, &bad_frame, sizeof bad_frame), "lies outside the tape"));
    char error[SIM_ERROR_CAPACITY] = {};
    const Store store(packed.store_path);
    CHECK_EQ(sim_replay_store_check_tape(store.handle, 4, error, sizeof error), -1);
    CHECK(contains(error, "no scenario 4"));
}

TEST_CASE(populating_a_store_maps_every_page) {
    const Packed packed = pack_nurec_scenes("nurec_populate");
    const size_t page_bytes = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    {
        // What the call is for: a mapping as sim_replay_store_open leaves it takes page faults where it is read first
        // (the open read the header and the tables; a fault maps at most the 16 pages around it).
        const Store lazy(packed.store_path);
        REQUIRE(sim_replay_store_header(lazy.handle)->file_bytes > 64 * page_bytes);
        const uint64_t faults = faults_reading_every_page(lazy.handle);
        test::note(std::format("a store of {} bytes that was not populated: {} page faults while every page is read",
                               sim_replay_store_header(lazy.handle)->file_bytes, faults));
        CHECK(faults > 0u);
    }
    const Store store(packed.store_path);
    char error[SIM_ERROR_CAPACITY] = {};
    const int populated = sim_replay_store_populate(store.handle, error, sizeof error);
    if (populated != 0) test::note(error);
    REQUIRE(populated == 0);
    CHECK_EQ(faults_reading_every_page(store.handle), 0u);
    // a second call finds every page mapped, and the store is the one it was
    CHECK_EQ(sim_replay_store_populate(store.handle, error, sizeof error), 0);
    CHECK_EQ(faults_reading_every_page(store.handle), 0u);
    for (int scenario = 0; scenario < 4; ++scenario) check_tape(store.handle, scenario);
}

TEST_CASE(a_store_that_lost_its_end_cannot_be_populated) {
    const Packed packed = pack_nurec_scenes("nurec_cut_short");
    const std::string path = packed.directory + "/cut_short.bin";
    write_bytes(path, file_bytes(packed.store_path));
    const Store store(path);
    const size_t page_bytes = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    const uint64_t file_bytes_before = sim_replay_store_header(store.handle)->file_bytes;
    REQUIRE(file_bytes_before > 8 * page_bytes);
    // The file is cut to its first four pages while it is mapped (a copy that is still being written, a file
    // replaced in place): a read behind them would be a SIGBUS in the middle of a rollout. The call reports it.
    std::filesystem::resize_file(path, 4 * page_bytes);
    char error[SIM_ERROR_CAPACITY] = {};
    CHECK_EQ(sim_replay_store_populate(store.handle, error, sizeof error), -1);
    CHECK(contains(error, std::format("mapping the pages of the scenario store failed in the bytes from 0 of {}: the "
                                      "file cannot be read there",
                                      file_bytes_before)));
}

TEST_CASE(the_writer_refuses_what_is_no_store) {
    const std::string directory = replay_test::fresh_directory("writer");
    const ScenarioBin scenario = small_scenario();
    const ScenarioBin map = spc::replay_map_only(scenario);
    const std::vector<unsigned char> road_is_lane = spc::replay_road_is_lane(map);
    CHECK_ARRAY_EQ(road_is_lane, std::vector<unsigned char>({1, 1, 0, 0}));
    spc::ReplayTape tape = *spc::replay_make_tape(subsampled(scenario), road_is_lane);

    std::expected<spc::ReplayStoreWriter, std::string> writer
        = spc::replay_store_begin(directory + "/store.bin", ReplayTapeOptions{});
    REQUIRE(writer.has_value());
    CHECK(!spc::replay_store_finish(*writer).has_value());  // no scenario
    CHECK(!std::filesystem::exists(directory + "/store.bin"));

    writer = spc::replay_store_begin(directory + "/store.bin", ReplayTapeOptions{});
    REQUIRE(writer.has_value());
    CHECK(!spc::replay_store_add_map(*writer, "", "bytes", 4).has_value());
    CHECK(!spc::replay_store_add_map(*writer, "folder/map.bin", "bytes", 4).has_value());
    CHECK(!spc::replay_store_add_map(*writer, std::string(200, 'm'), "bytes", 4).has_value());
    REQUIRE(spc::replay_store_add_map(*writer, "map.bin", "bytes", 4).has_value());
    CHECK(!spc::replay_store_add_map(*writer, "map.bin", "bytes", 4).has_value());
    CHECK(!spc::replay_store_add_tape(*writer, tape, 0).has_value());  // no dataset yet
    CHECK(!spc::replay_store_begin_dataset(*writer, "").has_value());
    CHECK(!spc::replay_store_begin_dataset(*writer, std::string(32, 'd')).has_value());
    REQUIRE(spc::replay_store_begin_dataset(*writer, "first").has_value());
    CHECK(!spc::replay_store_begin_dataset(*writer, "first").has_value());
    CHECK(!spc::replay_store_add_tape(*writer, tape, 1).has_value());  // no such map
    spc::ReplayTape nameless = tape;
    nameless.id.clear();
    CHECK(!spc::replay_store_add_tape(*writer, nameless, 0).has_value());
    spc::ReplayTape cut = tape;
    cut.bytes.resize(cut.bytes.size() - 1);
    CHECK(!spc::replay_store_add_tape(*writer, cut, 0).has_value());
    REQUIRE(spc::replay_store_add_tape(*writer, tape, 0).has_value());
    REQUIRE(spc::replay_store_begin_dataset(*writer, "second").has_value());
    std::expected<void, std::string> finished = spc::replay_store_finish(*writer);
    REQUIRE(!finished.has_value());
    CHECK(contains(finished.error(), "dataset second has no scenario"));
    CHECK(!std::filesystem::exists(directory + "/store.bin"));

    // two datasets, three tapes
    writer = spc::replay_store_begin(directory + "/store.bin", ReplayTapeOptions{});
    REQUIRE(writer.has_value());
    REQUIRE(spc::replay_store_add_map(*writer, "map.bin", "bytes", 4).has_value());
    REQUIRE(spc::replay_store_begin_dataset(*writer, "first").has_value());
    REQUIRE(spc::replay_store_add_tape(*writer, tape, 0).has_value());
    REQUIRE(spc::replay_store_begin_dataset(*writer, "second").has_value());
    REQUIRE(spc::replay_store_add_tape(*writer, tape, 0).has_value());
    REQUIRE(spc::replay_store_add_tape(*writer, tape, 0).has_value());
    REQUIRE(spc::replay_store_finish(*writer).has_value());
    const Store store(directory + "/store.bin");
    CHECK_EQ(sim_replay_store_header(store.handle)->scenario_count, 3u);
    CHECK_EQ(sim_replay_store_dataset(store.handle, 1)->first_scenario, 1u);
    CHECK_EQ(sim_replay_store_dataset(store.handle, 1)->scenario_count, 2u);
    CHECK_EQ(sim_replay_store_map(store.handle, 0)->scenario_count, 3u);
    for (int index = 0; index < 3; ++index) {
        CHECK_EQ(sim_replay_store_scenario(store.handle, index)->dataset, index == 0 ? 0u : 1u);
        CHECK_EQ(sim_replay_store_tape(store.handle, index)->scenario, static_cast<uint32_t>(index));
        check_tape(store.handle, index);
    }
}

// The headings' cosf and sinf are in the tapes, so the machine that packs and the machine that trains must agree
// on them. The fingerprint is a pure function of libm.
TEST_CASE(the_trig_fingerprint_is_stable) {
    CHECK_EQ(sim_replay_trig_fingerprint(), sim_replay_trig_fingerprint());
    CHECK(sim_replay_trig_fingerprint() != 0u);
    CHECK_EQ(sim_replay_invalid_position(), kInvalidPosition);
}
