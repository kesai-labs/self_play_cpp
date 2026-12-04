// src/replay/scenario_bin: reading a .bin and writing it back gives the file's bytes on every kind of file in the
// repository; the simulator's loader sees the same agents, roads and traffic controls as the reader; a subsampled
// scenario written by this module loads in the simulator; damaged files and content without a file form are refused
// with a message.
#include "replay/scenario_bin.hpp"
#include "tests/replay/replay_test_util.hpp"

#include <cstring>
#include <limits>

namespace {

using spc::ScenarioBin;

constexpr float kInvalidPosition = -10000.0f;  // constants.h INVALID_POSITION

std::string file_bytes(const std::string &path) {
    std::expected<std::string, std::string> bytes = spc::read_file(path);
    if (!bytes) test::note(bytes.error());
    REQUIRE(bytes.has_value());
    return std::move(*bytes);
}

std::string serialized(const ScenarioBin &bin) {
    std::expected<std::string, std::string> bytes = spc::scenario_bin_serialize(bin);
    if (!bytes) test::note(bytes.error());
    REQUIRE(bytes.has_value());
    return std::move(*bytes);
}

std::string parse_error(std::string_view bytes) {
    std::expected<ScenarioBin, std::string> bin = spc::scenario_bin_parse(bytes);
    return bin ? std::string() : bin.error();
}

std::string serialize_error(const ScenarioBin &bin) {
    std::expected<std::string, std::string> bytes = spc::scenario_bin_serialize(bin);
    return bytes ? std::string() : bytes.error();
}

bool contains(const std::string &text, const std::string &part) {
    return text.find(part) != std::string::npos;
}

void set_text(auto &field, const char *text) {
    field.fill('\0');
    std::memcpy(field.data(), text, std::strlen(text));
}

// A small scenario with every kind of record and all three tail sections: two agents of three frames (the first
// with a route), two lanes and a road edge, one traffic light with three states, one object, a 2 x 2 lane graph.
// Ids are not indices, as in the converter's --no_reindex output.
ScenarioBin synthetic_scenario() {
    ScenarioBin bin;
    for (int index = 0; index < 2; ++index) {
        spc::BinAgent agent;
        agent.id = 700 + index;
        agent.type = 1 + index;
        for (int frame = 0; frame < 3; ++frame) {
            const float base = static_cast<float>(100 * index + 10 * frame);
            agent.x.push_back(base + 1.0f);
            agent.y.push_back(base + 2.0f);
            agent.z.push_back(base + 3.0f);
            agent.heading.push_back(base + 4.0f);
            agent.vx.push_back(base + 5.0f);
            agent.vy.push_back(base + 6.0f);
            agent.length.push_back(base + 7.0f);
            agent.width.push_back(base + 8.0f);
            agent.height.push_back(base + 9.0f);
            agent.valid.push_back(frame == 1 ? 0 : 1);
        }
        if (index == 0) agent.route = {41, 42};
        agent.route_gt_length = 2 - index;
        agent.gt_goal = {1.5f, 2.5f, 3.5f};
        agent.mark_as_expert = index;
        bin.agents.push_back(agent);
    }
    for (int index = 0; index < 3; ++index) {
        spc::BinRoad road;
        road.id = 41 + index;
        road.type = index < 2 ? 2 : 21;  // two lanes, one road edge
        const int points = 2 + index;
        for (int point = 0; point < points; ++point) {
            const float base = static_cast<float>(1000 * index + point);
            road.x.push_back(base + 0.25f);
            road.y.push_back(base + 0.5f);
            road.z.push_back(base + 0.75f);
            road.heading.push_back(base + 0.125f);
            if (index < 2) {
                road.cum_lengths.push_back(base);
                road.widths.push_back(3.5f + static_cast<float>(point));
            }
        }
        if (index == 0) road.exit_lanes = {42};
        if (index == 1) road.entry_lanes = {41};
        if (index < 2) {
            road.speed_limit = 13.5f + static_cast<float>(index);
            road.length = 20.0f + static_cast<float>(index);
            road.speed_zone = index == 0 ? 3 : -1;
        }
        bin.roads.push_back(road);
    }
    spc::BinTraffic traffic;
    traffic.id = 900;
    traffic.type = 1;
    traffic.stop_line = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    traffic.heading = 0.5f;
    traffic.states = {1, 3, 2};
    traffic.controlled_lanes = {42};
    traffic.junction_id = 5;
    traffic.phase_idx = 1;
    bin.traffic.push_back(traffic);
    spc::BinObject object;
    object.id = 800;
    object.type = 4;
    object.frame_count = 2;
    object.trajectory.assign(2 * spc::kTrajectoryStepBytes, 'o');
    bin.objects.push_back(object);
    bin.lane_graph_ids = {41, 42};
    bin.lane_graph_distances = {0.0f, 20.0f, -1.0f, 0.0f};
    set_text(bin.scenario_id, "synthetic-scenario");
    set_text(bin.dataset_name, "synthetic");
    bin.log_length = 3;
    bin.log_dt = 0.1f;
    bin.objects_of_interest = {701};
    bin.tracks_to_predict = {700, 701};
    bin.has_traffic_phase_section = true;
    bin.has_lane_width_section = true;
    bin.has_speed_zone_section = true;
    return bin;
}

// The synthetic scenario without its last `sections_dropped` tail sections.
ScenarioBin without_tails(ScenarioBin bin, int sections_dropped) {
    if (sections_dropped >= 1) {
        bin.has_speed_zone_section = false;
        for (spc::BinRoad &road : bin.roads) road.speed_zone = -1;
    }
    if (sections_dropped >= 2) {
        bin.has_lane_width_section = false;
        for (spc::BinRoad &road : bin.roads) road.widths.clear();
    }
    if (sections_dropped >= 3) {
        bin.has_traffic_phase_section = false;
        for (spc::BinTraffic &traffic : bin.traffic) traffic.junction_id = traffic.phase_idx = -1;
    }
    return bin;
}

std::vector<std::string> repository_fixtures() {
    std::vector<std::string> paths = replay_test::nurec_scene_paths();
    paths.push_back(replay_test::pittsburgh_map_path());
    for (const char *town : {"opendrive__Town01.bin", "opendrive__Town04.bin", "opendrive__Town10HD.bin"}) {
        paths.push_back(replay_test::carla_map_path(town));
    }
    // two of the augmented training maps, the first and the last in sorted order
    std::vector<std::string> augmented;
    const std::string directory = std::string(SPC_REPO_ROOT) + "/maps/carla_128_affine_aug";
    for (const auto &entry : std::filesystem::directory_iterator(directory)) {
        if (entry.path().extension() == ".bin") augmented.push_back(entry.path().string());
    }
    std::sort(augmented.begin(), augmented.end());
    REQUIRE(augmented.size() >= 2);
    paths.push_back(augmented.front());
    paths.push_back(augmented.back());
    return paths;
}

}  // namespace

TEST_CASE(reading_and_writing_gives_the_files_bytes) {
    const std::vector<std::string> paths = repository_fixtures();
    CHECK_EQ(replay_test::nurec_scene_paths().size(), 4u);
    for (const std::string &path : paths) {
        const std::string bytes = file_bytes(path);
        std::expected<ScenarioBin, std::string> bin = spc::scenario_bin_parse(bytes);
        if (!bin) test::note(path + ": " + bin.error());
        REQUIRE(bin.has_value());
        const std::string written = serialized(*bin);
        if (!CHECK(written == bytes)) test::note(path + ": the written bytes differ from the file");
        // the loader's requirement holds for every file the simulator uses
        CHECK(spc::scenario_bin_is_reindexed(*bin));
    }
}

TEST_CASE(synthetic_scenario_round_trips) {
    const ScenarioBin bin = synthetic_scenario();
    const std::string bytes = serialized(bin);
    std::expected<ScenarioBin, std::string> parsed = spc::scenario_bin_parse(bytes);
    if (!parsed) test::note(parsed.error());
    REQUIRE(parsed.has_value());
    CHECK(*parsed == bin);
    CHECK(serialized(*parsed) == bytes);
    CHECK_EQ(spc::scenario_bin_id(*parsed), "synthetic-scenario");
    CHECK_EQ(spc::scenario_bin_dataset(*parsed), "synthetic");
    CHECK(!spc::scenario_bin_is_reindexed(*parsed));

    // through a file
    const std::string path = replay_test::fresh_directory("round_trip") + "/scenario.bin";
    replay_test::write_bin(path, bin);
    CHECK(file_bytes(path) == bytes);
    CHECK(replay_test::read_bin(path) == bin);
    std::expected<ScenarioBin, std::string> missing = spc::scenario_bin_read(path + ".missing");
    REQUIRE(!missing.has_value());
    CHECK(contains(missing.error(), path + ".missing"));

    // ids that are indices
    ScenarioBin reindexed = bin;
    for (size_t index = 0; index < reindexed.agents.size(); ++index) reindexed.agents[index].id = (int) index;
    for (size_t index = 0; index < reindexed.roads.size(); ++index) reindexed.roads[index].id = (int) index;
    CHECK(!spc::scenario_bin_is_reindexed(reindexed));  // the traffic control's id is still 900
    reindexed.traffic[0].id = 0;
    CHECK(spc::scenario_bin_is_reindexed(reindexed));
}

// The tail sections are optional from the back: a file may end after the metadata or after any section.
TEST_CASE(tail_sections_are_optional_in_order) {
    const ScenarioBin all = synthetic_scenario();
    const std::string all_bytes = serialized(all);
    size_t previous_size = all_bytes.size();
    for (int dropped = 1; dropped <= 3; ++dropped) {
        const ScenarioBin fewer = without_tails(all, dropped);
        const std::string bytes = serialized(fewer);
        CHECK(bytes.size() < previous_size);
        previous_size = bytes.size();
        CHECK(std::string_view(all_bytes).starts_with(bytes));
        std::expected<ScenarioBin, std::string> parsed = spc::scenario_bin_parse(bytes);
        REQUIRE(parsed.has_value());
        CHECK(*parsed == fewer);
        CHECK_EQ(parsed->has_traffic_phase_section, dropped < 3);
        CHECK_EQ(parsed->has_lane_width_section, dropped < 2);
        CHECK_EQ(parsed->has_speed_zone_section, false);
    }
}

// Every proper prefix of a file is refused, except the three that are files themselves (the ends of the metadata
// and of the first two tail sections); nothing is read past the end.
TEST_CASE(truncated_files_are_refused) {
    const ScenarioBin all = synthetic_scenario();
    const std::string bytes = serialized(all);
    std::vector<size_t> complete_sizes;
    for (int dropped = 1; dropped <= 3; ++dropped) {
        complete_sizes.push_back(serialized(without_tails(all, dropped)).size());
    }
    int refused = 0;
    for (size_t size = 0; size < bytes.size(); ++size) {
        // an exact-size copy, so the address sanitizer sees a read past the prefix
        const std::string prefix = bytes.substr(0, size);
        const std::string error = parse_error(prefix);
        const bool is_complete = std::find(complete_sizes.begin(), complete_sizes.end(), size) != complete_sizes.end();
        if (is_complete) {
            CHECK_EQ(error, "");
        } else {
            if (!CHECK(!error.empty())) test::note(std::format("a prefix of {} bytes was accepted", size));
            ++refused;
        }
    }
    CHECK_EQ(refused, static_cast<int>(bytes.size()) - 3);
    CHECK(contains(parse_error(bytes.substr(0, 10)), "offset 8"));
    // bytes behind a complete file
    CHECK(contains(parse_error(bytes + "x"), "1 bytes after the last section"));
    const std::string no_tails = serialized(without_tails(all, 3));
    CHECK(contains(parse_error(no_tails + "LANEWID1"), "expected the end of the file or the section TLPHASE1"));
    CHECK(contains(parse_error(no_tails + "TLPH"), "the file ends inside a tail section's tag"));
}

TEST_CASE(impossible_counts_are_refused_without_allocating) {
    const std::string bytes = serialized(synthetic_scenario());
    auto with_int_at = [&](size_t offset, int value) {
        std::string changed = bytes;
        std::memcpy(changed.data() + offset, &value, sizeof value);
        return changed;
    };
    const int huge = std::numeric_limits<int>::max();
    // the header's four counts
    for (size_t offset = 0; offset < 16; offset += 4) {
        CHECK(contains(parse_error(with_int_at(offset, huge)), "does not fit the file"));
        CHECK(contains(parse_error(with_int_at(offset, -1)), "does not fit the file"));
    }
    // the first agent's frame count (after the header, its id and its type)
    CHECK(contains(parse_error(with_int_at(24, huge)), "do not fit the rest of the file"));
    CHECK(contains(parse_error(with_int_at(24, -1)), "do not fit the rest of the file"));
    // one frame more than the file holds shifts every later read: refused somewhere, never accepted
    CHECK(!parse_error(with_int_at(24, 4)).empty());
}

TEST_CASE(content_without_a_file_form_is_refused) {
    const ScenarioBin good = synthetic_scenario();
    CHECK_EQ(serialize_error(good), "");
    {
        ScenarioBin bin = good;
        bin.agents[1].vy.pop_back();
        CHECK(contains(serialize_error(bin), "agent 1: trajectory arrays differ in length"));
    }
    {
        ScenarioBin bin = good;
        bin.agents[0].valid.push_back(1);
        CHECK(contains(serialize_error(bin), "agent 0: 4 valid flags for 3 frames"));
    }
    {
        ScenarioBin bin = good;
        bin.roads[0].z.push_back(0.0f);
        CHECK(contains(serialize_error(bin), "road 0: point arrays differ in length"));
    }
    {
        ScenarioBin bin = good;
        bin.roads[1].cum_lengths.clear();
        CHECK(contains(serialize_error(bin), "road 1: 0 cum_lengths for 3 points"));
    }
    {
        ScenarioBin bin = good;
        bin.roads[2].exit_lanes = {41};
        CHECK(contains(serialize_error(bin), "road 2 of type 21 is no lane but has lane data"));
    }
    {
        ScenarioBin bin = good;
        bin.roads[0].widths.pop_back();
        CHECK(contains(serialize_error(bin), "road 0: 1 widths for 2 points"));
    }
    {
        ScenarioBin bin = good;
        bin.has_speed_zone_section = false;  // road 0 still names zone 3
        CHECK(contains(serialize_error(bin), "road 0 has a speed zone but the file has no speed-zone section"));
    }
    {
        ScenarioBin bin = without_tails(good, 1);
        bin.has_lane_width_section = false;  // the lanes still have widths
        CHECK(contains(serialize_error(bin), "road 0 has widths but the file has no lane-width section"));
    }
    {
        ScenarioBin bin = without_tails(good, 2);
        bin.has_traffic_phase_section = false;  // the light still names a junction
        CHECK(contains(serialize_error(bin), "traffic control 0 has a junction"));
    }
    {
        ScenarioBin bin = without_tails(good, 3);
        bin.has_lane_width_section = true;
        CHECK(contains(serialize_error(bin), "the lane-width section needs the traffic-phase section"));
        bin = without_tails(good, 2);
        bin.has_speed_zone_section = true;
        CHECK(contains(serialize_error(bin), "the speed-zone section needs the lane-width section"));
    }
    {
        ScenarioBin bin = good;
        bin.objects[0].frame_count = 3;
        CHECK(contains(serialize_error(bin), "object 0: 80 trajectory bytes for 3 frames"));
    }
    {
        ScenarioBin bin = good;
        bin.lane_graph_distances.pop_back();
        CHECK(contains(serialize_error(bin), "the lane graph has 2 lanes and 3 distances"));
    }
    // a refused write leaves no file
    ScenarioBin bad = good;
    bad.agents[0].x.clear();
    const std::string path = replay_test::fresh_directory("refused_write") + "/scenario.bin";
    std::expected<void, std::string> written = spc::scenario_bin_write(path, bad);
    REQUIRE(!written.has_value());
    CHECK(contains(written.error(), path));
    CHECK(!std::filesystem::exists(path));
}

TEST_CASE(subsampling_keeps_every_stride_th_frame) {
    const ScenarioBin bin = synthetic_scenario();
    CHECK(spc::scenario_bin_subsample(bin, 1) == bin);
    const ScenarioBin half = spc::scenario_bin_subsample(bin, 2);  // frames 0 and 2 of 3
    for (size_t index = 0; index < bin.agents.size(); ++index) {
        const spc::BinAgent &from = bin.agents[index];
        const spc::BinAgent &to = half.agents[index];
        CHECK_ARRAY_EQ(to.x, (std::vector<float>{from.x[0], from.x[2]}));
        CHECK_ARRAY_EQ(to.y, (std::vector<float>{from.y[0], from.y[2]}));
        CHECK_ARRAY_EQ(to.z, (std::vector<float>{from.z[0], from.z[2]}));
        CHECK_ARRAY_EQ(to.heading, (std::vector<float>{from.heading[0], from.heading[2]}));
        CHECK_ARRAY_EQ(to.vx, (std::vector<float>{from.vx[0], from.vx[2]}));
        CHECK_ARRAY_EQ(to.vy, (std::vector<float>{from.vy[0], from.vy[2]}));
        CHECK_ARRAY_EQ(to.length, (std::vector<float>{from.length[0], from.length[2]}));
        CHECK_ARRAY_EQ(to.width, (std::vector<float>{from.width[0], from.width[2]}));
        CHECK_ARRAY_EQ(to.height, (std::vector<float>{from.height[0], from.height[2]}));
        CHECK_ARRAY_EQ(to.valid, (std::vector<int>{from.valid[0], from.valid[2]}));
        CHECK(to.route == from.route);
        CHECK_EQ(to.mark_as_expert, from.mark_as_expert);
    }
    CHECK_ARRAY_EQ(half.traffic[0].states, (std::vector<int>{1, 2}));
    CHECK_EQ(half.log_length, 2);
    CHECK_EQ(half.log_dt, 0.1f * 2.0f);
    // everything else is unchanged
    ScenarioBin expected = bin;
    expected.agents = half.agents;
    expected.traffic[0].states = half.traffic[0].states;
    expected.log_length = half.log_length;
    expected.log_dt = half.log_dt;
    CHECK(half == expected);

    // 201 frames at 10 Hz become 67 at the simulator's 0.3 s: frames 0, 3, ..., 198, and 0.3f exactly
    const ScenarioBin scene = replay_test::read_bin(replay_test::nurec_scene_paths()[0]);
    const ScenarioBin third = spc::scenario_bin_subsample(scene, 3);
    REQUIRE(!scene.agents.empty());
    CHECK_EQ(scene.agents[0].x.size(), 201u);
    CHECK_EQ(scene.log_dt, 0.1f);
    CHECK_EQ(third.log_dt, 0.3f);
    for (size_t index = 0; index < scene.agents.size(); ++index) {
        REQUIRE(third.agents[index].x.size() == 67u);
        REQUIRE(third.agents[index].valid.size() == 67u);
        for (size_t frame = 0; frame < 67; ++frame) {
            CHECK_EQ(third.agents[index].x[frame], scene.agents[index].x[3 * frame]);
            CHECK_EQ(third.agents[index].vy[frame], scene.agents[index].vy[3 * frame]);
            CHECK_EQ(third.agents[index].valid[frame], scene.agents[index].valid[3 * frame]);
        }
    }
}

// The simulator's loader and this reader agree on what a file holds: the agents' logs, sizes and expert flags, the
// roads' types and points, the scenario id. The simulator's bad-trajectory pass may have taken an agent out at frame
// 0 (remove_bad_trajectories: x and y at INVALID_POSITION, valid 0); nothing else differs.
void check_simulator_agrees(const std::string &path, const ScenarioBin &bin, double dt) {
    REQUIRE(!bin.agents.empty());
    const int frames = static_cast<int>(bin.agents[0].x.size());
    SimEnvConfig config = replay_test::single_ego_replay_config(1, dt, frames - 1);
    replay_test::Buffers buffers(config);
    SimVecEnv *vec = replay_test::create_reference_replay(config, {path}, {7}, buffers);
    SimReplayScenario scenario;
    sim_vec_env_replay_scenario(vec, 0, &scenario);
    CHECK_EQ(scenario.num_total_agents, static_cast<int>(bin.agents.size()));
    CHECK_EQ(scenario.num_road_elements, static_cast<int>(bin.roads.size()));
    CHECK_EQ(scenario.num_traffic_elements, static_cast<int>(bin.traffic.size()));
    CHECK_EQ(scenario.active_agent_count, 1);
    REQUIRE(scenario.active_agent_indices != nullptr);
    CHECK_EQ(scenario.active_agent_indices[0], 0);
    CHECK_EQ(std::string(scenario.scenario_id != nullptr ? scenario.scenario_id : ""), spc::scenario_bin_id(bin));
    int removed_at_start = 0;
    for (int index = 0; index < scenario.num_total_agents; ++index) {
        const spc::BinAgent &expected = bin.agents[static_cast<size_t>(index)];
        SimReplayAgent agent;
        sim_vec_env_replay_agent(vec, 0, index, &agent);
        REQUIRE(agent.trajectory_size == frames);
        // control_sdc_only replays every agent but the ego, whatever the file's flag says (set_active_agents)
        CHECK_EQ(agent.mark_as_expert, index == 0 ? expected.mark_as_expert : 1);
        const size_t count = static_cast<size_t>(frames);
        std::vector<float> x(agent.log_x, agent.log_x + count), y(agent.log_y, agent.log_y + count);
        std::vector<int> valid(agent.log_valid, agent.log_valid + count);
        if (x[0] == kInvalidPosition && expected.x[0] != kInvalidPosition) {
            ++removed_at_start;
            CHECK(index != 0);
            CHECK_EQ(y[0], kInvalidPosition);
            CHECK_EQ(valid[0], 0);
            x[0] = expected.x[0];
            y[0] = expected.y[0];
            valid[0] = expected.valid[0];
        }
        CHECK_ARRAY_EQ(x, expected.x);
        CHECK_ARRAY_EQ(y, expected.y);
        CHECK_ARRAY_EQ(valid, expected.valid);
        CHECK_ARRAY_EQ(std::vector<float>(agent.log_heading, agent.log_heading + count), expected.heading);
    }
    test::note(std::format("{}: {} agents, {} taken out at frame 0 by the bad-trajectory pass", path,
                           scenario.num_total_agents, removed_at_start));
    for (int index = 0; index < scenario.num_road_elements; ++index) {
        const spc::BinRoad &expected = bin.roads[static_cast<size_t>(index)];
        SimReplayRoad road;
        sim_vec_env_replay_road(vec, 0, index, &road);
        CHECK_EQ(road.type, expected.type);
        REQUIRE(road.point_count == static_cast<int>(expected.x.size()));
        const size_t count = expected.x.size();
        CHECK_ARRAY_EQ(std::vector<float>(road.x, road.x + count), expected.x);
        CHECK_ARRAY_EQ(std::vector<float>(road.y, road.y + count), expected.y);
        CHECK_ARRAY_EQ(std::vector<float>(road.z, road.z + count), expected.z);
    }
    for (int index = 0; index < scenario.num_traffic_elements; ++index) {
        const spc::BinTraffic &expected = bin.traffic[static_cast<size_t>(index)];
        SimReplayTraffic traffic;
        sim_vec_env_replay_traffic(vec, 0, index, &traffic);
        CHECK_EQ(traffic.type, expected.type);
        CHECK_ARRAY_EQ(std::vector<float>(traffic.stop_line, traffic.stop_line + 6),
                       std::vector<float>(expected.stop_line.begin(), expected.stop_line.end()));
    }
    sim_vec_env_destroy(vec);
}

TEST_CASE(the_simulator_loads_what_the_reader_reads) {
    for (const std::string &path : replay_test::nurec_scene_paths()) {
        check_simulator_agrees(path, replay_test::read_bin(path), 0.1);
    }
}

// A scenario this module wrote loads in the simulator: every third frame, stepped at 0.3 s. The simulator refuses a
// replay scenario whose log_dt is not positive, which shows that it reads log_dt where the writer puts it.
TEST_CASE(a_written_subsampled_scenario_loads_in_the_simulator) {
    const std::string directory = replay_test::fresh_directory("subsampled");
    for (const std::string &path : replay_test::nurec_scene_paths()) {
        const ScenarioBin third = spc::scenario_bin_subsample(replay_test::read_bin(path), 3);
        const std::string written = directory + "/" + std::filesystem::path(path).filename().string();
        replay_test::write_bin(written, third);
        check_simulator_agrees(written, third, 0.3);
    }
    ScenarioBin without_rate =
        spc::scenario_bin_subsample(replay_test::read_bin(replay_test::nurec_scene_paths()[0]), 3);
    without_rate.log_dt = 0.0f;
    const std::string written = directory + "/log_dt_zero.bin";
    replay_test::write_bin(written, without_rate);
    SimEnvConfig config = replay_test::single_ego_replay_config(1, 0.3, 66);
    replay_test::Buffers buffers(config);
    const char *paths[] = {written.c_str()};
    const int offsets[] = {0, 1}, map_ids[] = {0};
    const uint64_t seeds[] = {7};
    char error[SIM_ERROR_CAPACITY] = {};
    SimVecEnv *vec = sim_vec_env_create(&config, paths, 1, offsets, map_ids, seeds, buffers.view, error, sizeof error);
    CHECK(vec == nullptr);
    if (vec != nullptr) sim_vec_env_destroy(vec);
    CHECK(contains(error, "failed to initialise the env"));
}
