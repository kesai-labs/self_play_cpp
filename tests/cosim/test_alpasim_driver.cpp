// The AlpaSim driver (src/cosim/alpasim_driver.hpp) against alpasim-training's teacher on real NuRec scenes
// (tests/golden/alpasim/, tools/export_alpasim_goldens.py): the reference's TeacherDriver drove four scenes closed loop
// through a stand-in AlpaSim with the reference evaluation's settings (gt_time:5 goals of radius 2 m, VRU pad 0.8 m,
// partner split 7 m, init_step 17, an observation replay), and the export recorded every tick's input with what the
// teacher computed. With the reference's policy outputs in the network's place, everything is the reference's bit for
// bit: per tick the steering angle and acceleration it returns, the env action, the states, sizes and goal windows it
// writes into the shadow env, the slots it gives the actors, the observation row the policy is given, the goal
// window's position; once the time goals; at the end the replay file (header and every chunk, the logged ego as the
// ghost). One scene gets more actors than the bin has slots (the nearest are kept, departed actors' slots reused).
#include "cosim/alpasim_driver.hpp"
#include "tests/cosim/alpasim_golden.hpp"
#include "tests/harness/test_harness.hpp"

#include <zlib.h>

#include <algorithm>
#include <bit>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#ifndef SPC_TEST_OUTPUT_DIR
#error "SPC_TEST_OUTPUT_DIR must name a scratch folder for this test"
#endif

namespace {

using namespace alpasim_golden;

const std::string kOutput = SPC_TEST_OUTPUT_DIR;

void check_replay(const std::string &path, const Expected &expected, const std::string &bin_path) {
    std::ifstream file(path, std::ios::binary);
    REQUIRE(file.good());
    const std::string compressed((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    uLongf size = 64u << 20;
    std::vector<unsigned char> raw(size);
    REQUIRE(uncompress(raw.data(), &size, reinterpret_cast<const Bytef *>(compressed.data()), compressed.size()) == Z_OK);
    raw.resize(size);
    uint32_t header_length = 0;
    std::memcpy(&header_length, raw.data(), 4);
    std::string header(reinterpret_cast<const char *>(raw.data()) + 4, header_length);
    for (size_t at; (at = header.find(bin_path)) != std::string::npos;) header.replace(at, bin_path.size(), kSceneBinPlaceholder);
    CHECK_EQ(header, expected.replay_header);
    const size_t data_start = 4 + header_length + ((4 - (4 + header_length) % 4) % 4);
    CHECK_EQ(raw.size() - data_start, expected.replay_data);
    auto parsed = spc::json_parse(std::string(reinterpret_cast<const char *>(raw.data()) + 4, header_length));
    REQUIRE(parsed.has_value());
    const spc::JsonValue *chunks = spc::json_find(*parsed, "chunks");
    REQUIRE(chunks != nullptr);
    for (const auto &[name, bytes, crc] : expected.replay_chunks) {
        const spc::JsonValue *meta = spc::json_find(*chunks, name);
        REQUIRE(meta != nullptr);
        const size_t offset = static_cast<size_t>(spc::json_find(*meta, "offset")->integer_value);
        const size_t nbytes = static_cast<size_t>(spc::json_find(*meta, "nbytes")->integer_value);
        CHECK_EQ(nbytes, bytes);
        const std::string actual = crc_hex(raw.data() + data_start + offset, nbytes);
        if (actual != crc) test::note(std::format("replay chunk {} differs", name));
        CHECK_EQ(actual, crc);
    }
}

}  // namespace

TEST_CASE(the_driver_reproduces_the_reference_teacher_on_real_scenes) {
    const spc::TrainerConfig run = golden_run();
    auto manifest = spc::alpasim_manifest_read(kGolden);
    REQUIRE(manifest.has_value());
    auto mode = spc::alpasim_goal_mode_parse("gt_time:5");
    REQUIRE(mode.has_value());
    const auto scenes = golden_scenes();
    REQUIRE(scenes.size() == 4);
    int scenes_over_capacity = 0, goal_pushes = 0;
    for (const auto &[scene_id, bin_name] : scenes) {
        test::note(scene_id);
        const Expected expected = load_expected(scene_id);
        const std::string replay_dir = kOutput + "/" + scene_id;
        fs::remove_all(replay_dir);
        fs::create_directories(replay_dir);
        const spc::AlpasimDriverSettings settings{.goal_mode = *mode,
                                                  .goal_radius = 2.0,
                                                  .init_step = 17,
                                                  .vru_size_pad_m = 0.8,
                                                  .partner_split_length_m = 7.0,
                                                  .obs_replay_dir = replay_dir};
        auto recorded = std::make_shared<RecordedPolicy>();
        recorded->expected = &expected;
        const std::string bin_path = kGolden + "/" + bin_name;
        auto driver = spc::AlpasimDriver::create(
            run, bin_path, manifest->at(bin_name), settings,
            [recorded](std::span<const float> row, bool details) { return (*recorded)(row, details); });
        if (!driver) test::note(driver.error());
        REQUIRE(driver.has_value());
        (*driver)->log_writes(true);
        // scene <id> bin <file> slots <n> init_step <k> num_goals <g>
        REQUIRE(expected.scene_line.size() == 10);
        CHECK_EQ((*driver)->slot_count(), std::atoi(expected.scene_line[5].c_str()));
        CHECK_EQ((*driver)->num_goals(), std::atoi(expected.scene_line[9].c_str()));
        REQUIRE((*driver)->goal_window() != nullptr);
        const auto &goals = (*driver)->goal_window()->goals();
        REQUIRE(goals.size() == expected.goals.size());
        for (size_t k = 0; k < goals.size(); ++k) CHECK(std::memcmp(goals[k].data(), expected.goals[k].data(), 20) == 0);

        const std::vector<std::string> inputs = gzip_lines(kGolden + "/" + scene_id + ".inputs.jsonl.gz");
        REQUIRE(inputs.size() == expected.ticks.size());
        int first_failing_tick = -1;
        for (size_t k = 0; k < inputs.size(); ++k) {
            const spc::AlpasimTick tick = tick_from_json(inputs[k]);
            const auto &line = expected.ticks[k];
            auto command = (*driver)->step(tick);
            if (!command) test::note(std::format("tick {}: {}", k, command.error()));
            REQUIRE(command.has_value());
            const spc::AlpasimWriteLog &writes = (*driver)->last_writes();
            const spc::RouteGoalWindow *window = (*driver)->goal_window();
            std::vector<int32_t> slot_values;
            for (const auto &[id, slot] : (*driver)->slots()) slot_values.push_back(slot);
            std::sort(slot_values.begin(), slot_values.end());
            const bool same = std::bit_cast<uint64_t>(command->steering_rad) == std::bit_cast<uint64_t>(hex_double(line[5])) &&
                              std::bit_cast<uint64_t>(command->accel_mps2) == std::bit_cast<uint64_t>(hex_double(line[7])) &&
                              std::to_string(window->window_start()) == line[14] &&
                              std::to_string(window->current_index()) == line[15] && writes.states == line[17] &&
                              writes.sizes == line[19] && writes.goals == line[21] &&
                              crc_hex(slot_values.data(), slot_values.size() * sizeof(int32_t)) == line[25];
            if (!same && first_failing_tick < 0) {
                first_failing_tick = static_cast<int>(k);
                test::note(std::format("tick {}: steering {:a} accel {:a} window {} {} states {} sizes {} goals {} "
                                       "| expected {}", k, command->steering_rad, command->accel_mps2,
                                       window->window_start(), window->current_index(), writes.states, writes.sizes,
                                       writes.goals, line[5] + " " + line[7] + " window " + line[14] + " " + line[15] +
                                       " states " + line[17] + " sizes " + line[19] + " goals " + line[21]));
            }
            scenes_over_capacity += std::atoi(line[27].c_str()) > (*driver)->slot_count() - 1;
            goal_pushes += line[21] != "-";
        }
        CHECK_EQ(first_failing_tick, -1);
        CHECK_EQ(recorded->row_mismatches, 0);
        if (recorded->row_mismatches != 0) test::note(std::format("first observation row differing: tick {}", recorded->first_mismatch));
        auto written = (*driver)->close();
        if (!written) test::note(written.error());
        REQUIRE(written.has_value());
        CHECK_EQ(*written, replay_dir + "/" + scene_id + ".html");
        check_replay(replay_dir + "/" + scene_id + ".replay.zlib", expected, bin_path);
    }
    CHECK(scenes_over_capacity > 0);  // the parked extras: more actors than slots
    CHECK(goal_pushes > 4);           // the windows move along the time goals
}

TEST_CASE(the_driver_refuses_what_the_teacher_refuses) {
    const spc::TrainerConfig run = golden_run();
    auto manifest = spc::alpasim_manifest_read(kGolden);
    REQUIRE(manifest.has_value());
    const auto &[bin_name, row] = *manifest->begin();
    const std::string bin_path = kGolden + "/" + bin_name;
    auto never = [](std::span<const float>, bool) { return spc::CosimPolicyStep{}; };
    spc::AlpasimDriverSettings settings;
    settings.vru_size_pad_m = -0.1;
    auto refused = spc::AlpasimDriver::create(run, bin_path, row, settings, never);
    REQUIRE(!refused.has_value());
    CHECK(refused.error().find("vru_size_pad_m must be >= 0") != std::string::npos);
    settings.vru_size_pad_m = 0.0;
    settings.obs_replay_dir = kOutput + "/refused";
    spc::AlpasimSceneRow untimed = row;
    untimed.rig_t0_us.reset();
    refused = spc::AlpasimDriver::create(run, bin_path, untimed, settings, never);
    REQUIRE(!refused.has_value());
    CHECK(refused.error().find("manifest has no rig_t0_us") != std::string::npos);
    // two actors with one id in one tick
    settings.obs_replay_dir.clear();
    auto driver = spc::AlpasimDriver::create(run, bin_path, row, settings, never);
    REQUIRE(driver.has_value());
    spc::AlpasimTick tick;
    tick.time_now_us = 1'000'000;
    tick.ego.position = {row.centroid[0], row.centroid[1], row.centroid[2]};
    tick.actors = {{"a", row.centroid[0] + 5.0, row.centroid[1], row.centroid[2], 0.0, 4.5, 1.9, 1.6, "automobile"},
                   {"a", row.centroid[0] + 9.0, row.centroid[1], row.centroid[2], 0.0, 4.5, 1.9, 1.6, "automobile"}};
    auto stepped = (*driver)->step(tick);
    REQUIRE(!stepped.has_value());
    CHECK(stepped.error().find("duplicate actor_id") != std::string::npos);
}
