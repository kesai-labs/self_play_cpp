// The AlpaSim driver (src/cosim/alpasim_driver.hpp) against the goldens of real NuRec scenes (tests/golden/alpasim/;
// the committed ones are alpasim-training's teacher's, recorded by tools/export_alpasim_goldens.py until 2026-11-25, git
// history; in the golden update mode the first test case writes <scene>.expected.txt): the reference's TeacherDriver
// drove four scenes closed loop
// through a stand-in AlpaSim with the reference evaluation's settings (gt_time:5 goals of radius 2 m, VRU pad 0.8 m,
// partner split 7 m, init_step 17, an observation replay), and the export recorded every tick's input with what the
// teacher computed. With the reference's policy outputs in the network's place, everything is the reference's bit for
// bit: per tick the steering angle and acceleration it returns, the env action, the states, sizes and goal windows it
// writes into the shadow env, the slots it gives the actors, the observation row the policy is given, the goal
// window's position; once the time goals; at the end the replay file (header and every chunk, the logged ego as the
// ghost). One scene gets more actors than the bin has slots (the nearest are kept, departed actors' slots reused).
#include "cosim/alpasim_driver.hpp"
#include "tests/cosim/alpasim_golden.hpp"
#include "tests/env/golden_text.hpp"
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

// What one run of a scene with the recorded policy outputs makes: the lines of <scene>.expected.txt in the golden's
// order (every number as Python wrote it: float.hex() for a double, a float32's bits as eight hex digits; the replay
// header's scene bin as ${SCENE_BIN}), the page close() wrote, and two counts the test checks the scenes with.
struct SceneRun {
    std::vector<std::string> lines;
    std::string page;
    int ticks_over_capacity = 0;  // ticks with more actors than the bin has partner slots
    int goal_pushes = 0;          // ticks that wrote goals into the shadow env
};

SceneRun run_scene(const spc::TrainerConfig &run, const spc::AlpasimSceneRow &row, const spc::AlpasimGoalMode &mode,
                   const std::string &scene_id, const std::string &bin_name, const std::string &replay_dir) {
    const Expected inputs = load_expected(scene_id);  // the recorded policy outputs
    fs::remove_all(replay_dir);
    fs::create_directories(replay_dir);
    const spc::AlpasimDriverSettings settings{.goal_mode = mode,
                                              .goal_radius = 2.0,
                                              .init_step = 17,
                                              .vru_size_pad_m = 0.8,
                                              .partner_split_length_m = 7.0,
                                              .obs_replay_dir = replay_dir};
    auto recorded = std::make_shared<RecordedPolicy>();
    recorded->expected = &inputs;
    const std::string bin_path = kGolden + "/" + bin_name;
    auto driver = spc::AlpasimDriver::create(
        run, bin_path, row, settings,
        [recorded](std::span<const float> policy_row, bool details) { return (*recorded)(policy_row, details); });
    if (!driver) test::note(driver.error());
    REQUIRE(driver.has_value());
    (*driver)->log_writes(true);
    auto hex = [](double value) { return golden::python_float_hex(value); };
    auto bits = [](float value) { return std::format("{:08x}", std::bit_cast<uint32_t>(value)); };
    SceneRun done;
    done.lines.push_back(std::format("scene {} bin {} slots {} init_step {} num_goals {}", scene_id, bin_name,
                                     (*driver)->slot_count(), settings.init_step, (*driver)->num_goals()));
    REQUIRE((*driver)->goal_window() != nullptr);
    const auto &goals = (*driver)->goal_window()->goals();
    for (size_t k = 0; k < goals.size(); ++k) {
        done.lines.push_back(std::format("goal {} {} {} {} {} {}", k, bits(goals[k][0]), bits(goals[k][1]),
                                         bits(goals[k][2]), bits(goals[k][3]), bits(goals[k][4])));
    }
    const std::vector<std::string> tick_inputs = gzip_lines(kGolden + "/" + scene_id + ".inputs.jsonl.gz");
    const auto actions = tensor<float>(inputs.tensors, "action", "F32");
    const auto action_index = tensor<int32_t>(inputs.tensors, "action_index", "I32");
    for (size_t k = 0; k < tick_inputs.size(); ++k) {
        const spc::AlpasimTick tick = tick_from_json(tick_inputs[k]);
        auto command = (*driver)->step(tick);
        if (!command) test::note(std::format("tick {}: {}", k, command.error()));
        REQUIRE(command.has_value());
        REQUIRE(recorded->row_crcs.size() == k + 1);  // one policy row per tick
        const spc::AlpasimWriteLog &writes = (*driver)->last_writes();
        const spc::RouteGoalWindow *window = (*driver)->goal_window();
        std::vector<int32_t> slot_values;
        for (const auto &[id, slot] : (*driver)->slots()) slot_values.push_back(slot);
        std::sort(slot_values.begin(), slot_values.end());
        // the action, its index and the actor count are the tick's inputs, as the reference's export lists them
        done.lines.push_back(std::format(
            "tick {} time {} steering {} accel {} action {} {} index {} window {} {} states {} sizes {} goals {} obs {} "
            "slots {} actors {}",
            k, tick.time_now_us, hex(command->steering_rad), hex(command->accel_mps2), bits(actions[2 * k]),
            bits(actions[2 * k + 1]), action_index[k], window->window_start(), window->current_index(), writes.states,
            writes.sizes, writes.goals, recorded->row_crcs.back(),
            crc_hex(slot_values.data(), slot_values.size() * sizeof(int32_t)), tick.actors.size()));
        done.ticks_over_capacity += static_cast<int>(tick.actors.size()) > (*driver)->slot_count() - 1;
        done.goal_pushes += writes.goals != "-";
    }
    auto written = (*driver)->close();
    if (!written) test::note(written.error());
    REQUIRE(written.has_value());
    done.page = *written;
    // the replay file: its data size, its header and every chunk the header lists
    std::ifstream file(replay_dir + "/" + scene_id + ".replay.zlib", std::ios::binary);
    REQUIRE(file.good());
    const std::string compressed((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    uLongf size = 64u << 20;
    std::vector<unsigned char> raw(size);
    REQUIRE(uncompress(raw.data(), &size, reinterpret_cast<const Bytef *>(compressed.data()), compressed.size()) == Z_OK);
    raw.resize(size);
    uint32_t header_length = 0;
    std::memcpy(&header_length, raw.data(), 4);
    const std::string raw_header(reinterpret_cast<const char *>(raw.data()) + 4, header_length);
    std::string header = raw_header;
    for (size_t at; (at = header.find(bin_path)) != std::string::npos;) header.replace(at, bin_path.size(), kSceneBinPlaceholder);
    const size_t data_start = 4 + header_length + ((4 - (4 + header_length) % 4) % 4);
    done.lines.push_back(std::format("replay_data {}", raw.size() - data_start));
    done.lines.push_back("replay_header " + header);
    auto parsed = spc::json_parse(raw_header);
    REQUIRE(parsed.has_value());
    const spc::JsonValue *chunks = spc::json_find(*parsed, "chunks");
    REQUIRE(chunks != nullptr);
    for (const spc::JsonMember &chunk : chunks->object_members) {
        const size_t offset = static_cast<size_t>(spc::json_find(chunk.value, "offset")->integer_value);
        const size_t nbytes = static_cast<size_t>(spc::json_find(chunk.value, "nbytes")->integer_value);
        REQUIRE(data_start + offset + nbytes <= raw.size());
        done.lines.push_back(std::format("replay_chunk {} {} {}", chunk.key, nbytes, crc_hex(raw.data() + data_start + offset, nbytes)));
    }
    return done;
}

std::vector<std::string> file_lines(const std::string &path) {
    std::ifstream file(path);
    REQUIRE(file.good());
    std::vector<std::string> lines;
    for (std::string line; std::getline(file, line);) lines.push_back(line);
    return lines;
}

}  // namespace

// Golden update mode (SPC_UPDATE_GOLDENS=1, tools/regenerate_goldens.sh): each scene's expected.txt is written first
// from such a run.
TEST_CASE(the_driver_reproduces_the_reference_teacher_on_real_scenes) {
    const spc::TrainerConfig run = golden_run();
    auto manifest = spc::alpasim_manifest_read(kGolden);
    REQUIRE(manifest.has_value());
    auto mode = spc::alpasim_goal_mode_parse("gt_time:5");
    REQUIRE(mode.has_value());
    const auto scenes = golden_scenes();
    REQUIRE(scenes.size() == 4);
    int ticks_over_capacity = 0, goal_pushes = 0;
    for (const auto &[scene_id, bin_name] : scenes) {
        test::note(scene_id);
        const std::string golden_path = kGolden + "/" + scene_id + ".expected.txt";
        if (test::updating_goldens()) {
            std::string text;
            for (const std::string &line : run_scene(run, manifest->at(bin_name), *mode, scene_id, bin_name,
                                                     kOutput + "/" + scene_id + "_update").lines) {
                text += line + "\n";
            }
            test::write_golden_file(golden_path, text);
        }
        const std::string replay_dir = kOutput + "/" + scene_id;
        const SceneRun done = run_scene(run, manifest->at(bin_name), *mode, scene_id, bin_name, replay_dir);
        const std::vector<std::string> wanted = file_lines(golden_path);
        CHECK_EQ(done.lines.size(), wanted.size());
        int differing = 0;
        for (size_t k = 0; k < std::min(done.lines.size(), wanted.size()); ++k) {
            if (done.lines[k] == wanted[k]) continue;
            if (++differing <= 5) test::note(std::format("line {}\n  want {}\n  got  {}", k + 1, wanted[k], done.lines[k]));
        }
        CHECK_EQ(differing, 0);
        CHECK_EQ(done.page, replay_dir + "/" + scene_id + ".html");
        ticks_over_capacity += done.ticks_over_capacity;
        goal_pushes += done.goal_pushes;
    }
    CHECK(ticks_over_capacity > 0);  // the parked extras: more actors than slots
    CHECK(goal_pushes > 4);          // the windows move along the time goals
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
