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
//
// Goal mode alpasim_route (the teacher of alpasim-training 2469b83, tests/golden/alpasim_route/): the reference's
// TeacherDriver replayed over what AlpaSim's runtime sent the driver in four real rollouts of the evaluation of the
// released seed 2000 weights (tools/make_alpasim_route_goldens.py), with that evaluation's bins and settings. With
// the reference's policy outputs in the network's place, per tick the command, the three goals from AlpaSim's route,
// every state, size and goal write, the slots and the observation row are the reference's bit for bit, and so is the
// replay file. The one exception is the handover's fit over the ego's poses (<scene>.takeover.txt, which no test
// writes): numpy's least squares and this code's agree to numpy's rounding (alpasim_bridge.hpp), and every float32
// the fit leads to is the reference's (the first tick's states).
#include "cosim/alpasim_driver.hpp"
#include "tests/cosim/alpasim_golden.hpp"
#include "tests/env/golden_text.hpp"
#include "tests/harness/test_harness.hpp"

#include <zlib.h>

#include <algorithm>
#include <bit>
#include <cmath>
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
    std::string takeover;  // goal mode alpasim_route: the line of <scene>.takeover.txt
    std::string page;
    int ticks_over_capacity = 0;  // ticks with more actors than the bin has partner slots
    int goal_pushes = 0;          // ticks that wrote goals into the shadow env
};

// The replay file close() wrote, as the goldens list it: its data size, its header (the scene bin's path as
// ${SCENE_BIN}) and every chunk the header lists.
std::vector<std::string> replay_file_lines(const std::string &replay_dir, const std::string &scene_id,
                                           const std::string &bin_path) {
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
    std::vector<std::string> lines;
    lines.push_back(std::format("replay_data {}", raw.size() - data_start));
    lines.push_back("replay_header " + header);
    auto parsed = spc::json_parse(raw_header);
    REQUIRE(parsed.has_value());
    const spc::JsonValue *chunks = spc::json_find(*parsed, "chunks");
    REQUIRE(chunks != nullptr);
    for (const spc::JsonMember &chunk : chunks->object_members) {
        const size_t offset = static_cast<size_t>(spc::json_find(chunk.value, "offset")->integer_value);
        const size_t nbytes = static_cast<size_t>(spc::json_find(chunk.value, "nbytes")->integer_value);
        REQUIRE(data_start + offset + nbytes <= raw.size());
        lines.push_back(std::format("replay_chunk {} {} {}", chunk.key, nbytes, crc_hex(raw.data() + data_start + offset, nbytes)));
    }
    return lines;
}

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
    for (std::string &line : replay_file_lines(replay_dir, scene_id, bin_path)) done.lines.push_back(std::move(line));
    return done;
}

// A scene of tests/golden/alpasim_route/ through the driver in goal mode alpasim_route, the reference's policy
// outputs in the network's place: the lines of <scene>.expected.txt in the golden's order (per drive the command,
// the route's finite waypoints and the three goals in AlpaSim's scene-local frame, the writes, the observation row,
// the slots, the actor and pose counts; then the replay file) and the line of <scene>.takeover.txt (the handover's
// fit over the first drive's poses and the integrator state from it).
SceneRun run_route_scene(const spc::TrainerConfig &run, const spc::AlpasimSceneRow &row, const std::string &scene_id,
                         const std::string &bin_name, const std::string &replay_dir) {
    const Expected inputs = load_expected(scene_id, kGoldenRoute);  // the recorded policy outputs
    fs::remove_all(replay_dir);
    fs::create_directories(replay_dir);
    const spc::AlpasimDriverSettings settings = route_driver_settings(replay_dir);
    auto recorded = std::make_shared<RecordedPolicy>();
    recorded->expected = &inputs;
    recorded->obs_token = kRouteObsToken;
    const std::string bin_path = kGoldenRoute + "/" + bin_name;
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
    REQUIRE((*driver)->goal_window() == nullptr);  // no goals of the bin: AlpaSim's route gives them
    REQUIRE(!(*driver)->takeover().has_value());
    const std::vector<spc::AlpasimTick> ticks = ticks_of_trace(load_trace(scene_id));
    const auto actions = tensor<float>(inputs.tensors, "action", "F32");
    const auto action_index = tensor<int32_t>(inputs.tensors, "action_index", "I32");
    REQUIRE(ticks.size() == action_index.size());
    for (size_t k = 0; k < ticks.size(); ++k) {
        const spc::AlpasimTick &tick = ticks[k];
        auto command = (*driver)->step(tick);
        if (!command) test::note(std::format("tick {}: {}", k, command.error()));
        REQUIRE(command.has_value());
        REQUIRE(recorded->row_crcs.size() == k + 1);  // one policy row per tick
        if (k == 0) {
            REQUIRE((*driver)->takeover().has_value());
            const spc::AlpasimTakeover &takeover = *(*driver)->takeover();
            done.takeover = std::format(
                "takeover poses {} speed {} lateral_speed {} yaw_rate {} accel_long {} state {} {} {}", takeover.poses,
                hex(takeover.motion.forward_speed), hex(takeover.motion.lateral_speed), hex(takeover.motion.yaw_rate),
                hex(takeover.motion.accel_long), hex(takeover.state.accel_long), hex(takeover.state.accel_lat),
                hex(takeover.state.steering));
        }
        const spc::AlpasimWriteLog &writes = (*driver)->last_writes();
        std::vector<int32_t> slot_values;
        for (const auto &[id, slot] : (*driver)->slots()) slot_values.push_back(slot);
        std::sort(slot_values.begin(), slot_values.end());
        const auto finite_waypoints = std::count_if(tick.route_xy.begin(), tick.route_xy.end(), [](const auto &w) {
            return std::isfinite(w[0]) && std::isfinite(w[1]);
        });
        REQUIRE((*driver)->route_goal_points().has_value());
        const spc::AlpasimGoalPoints &goals = *(*driver)->route_goal_points();
        done.lines.push_back(std::format(
            "tick {} time {} steering {} accel {} action {} {} index {} route {} {} {} {} {} {} {} states {} sizes {} "
            "goals {} obs {} slots {} actors {} poses {}",
            k, tick.time_now_us, hex(command->steering_rad), hex(command->accel_mps2), bits(actions[2 * k]),
            bits(actions[2 * k + 1]), action_index[k], finite_waypoints, hex(goals[0][0]), hex(goals[0][1]),
            hex(goals[1][0]), hex(goals[1][1]), hex(goals[2][0]), hex(goals[2][1]), writes.states, writes.sizes,
            writes.goals, recorded->row_crcs.back(), crc_hex(slot_values.data(), slot_values.size() * sizeof(int32_t)),
            tick.actors.size(), tick.poses.size()));
        done.ticks_over_capacity += static_cast<int>(tick.actors.size()) > (*driver)->slot_count() - 1;
        done.goal_pushes += writes.goals != "-";
    }
    CHECK_EQ(recorded->row_mismatches, 0);
    auto written = (*driver)->close();
    if (!written) test::note(written.error());
    REQUIRE(written.has_value());
    done.page = *written;
    for (std::string &line : replay_file_lines(replay_dir, scene_id, bin_path)) done.lines.push_back(std::move(line));
    return done;
}

// The takeover line's seven numbers (the fitted motion and the integrator state from it) of two versions of the
// line: the largest difference, relative to the larger magnitude or to 1 (speeds in m/s, accelerations in m/s^2 and
// angles in rad of order one).
double takeover_difference(const std::vector<std::string> &want, const std::vector<std::string> &got) {
    REQUIRE(want.size() == 15 && got.size() == 15);
    double worst = 0.0;
    for (size_t token = 0; token < want.size(); ++token) {
        const bool number = token == 4 || token == 6 || token == 8 || token == 10 || token >= 12;
        if (!number) {
            REQUIRE(want[token] == got[token]);  // the words and the pose count
            continue;
        }
        const double a = hex_double(want[token]), b = hex_double(got[token]);
        worst = std::max(worst, std::fabs(a - b) / std::max({1.0, std::fabs(a), std::fabs(b)}));
    }
    return worst;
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

// The same for goal mode alpasim_route: every line of <scene>.expected.txt is the reference's text. The handover's
// seven numbers come from a least-squares fit, which numpy and this code round differently: they are compared as
// numbers with the reference's (<scene>.takeover.txt; measured on these scenes: at most 1.9e-13 apart), and the
// first tick's states, the float32 values the fit leads to, are the reference's bits.
TEST_CASE(the_driver_reproduces_the_route_teacher_on_real_rollouts) {
    const spc::TrainerConfig run = golden_run();
    auto manifest = spc::alpasim_manifest_read(kGoldenRoute);
    REQUIRE(manifest.has_value());
    const auto scenes = golden_scenes(kGoldenRoute);
    REQUIRE(scenes.size() == 4);
    int ticks = 0, goal_writes = 0;
    double worst_takeover = 0.0;
    for (const auto &[scene_id, bin_name] : scenes) {
        test::note(scene_id);
        const std::string golden_path = kGoldenRoute + "/" + scene_id + ".expected.txt";
        if (test::updating_goldens()) {
            std::string text;
            for (const std::string &line : run_route_scene(run, manifest->at(bin_name), scene_id, bin_name,
                                                           kOutput + "/route_" + scene_id + "_update").lines) {
                text += line + "\n";
            }
            test::write_golden_file(golden_path, text);
        }
        const std::string replay_dir = kOutput + "/route_" + scene_id;
        const SceneRun done = run_route_scene(run, manifest->at(bin_name), scene_id, bin_name, replay_dir);
        const std::vector<std::string> wanted = file_lines(golden_path);
        CHECK_EQ(done.lines.size(), wanted.size());
        int differing = 0, scene_ticks = 0;
        for (size_t k = 0; k < std::min(done.lines.size(), wanted.size()); ++k) {
            scene_ticks += wanted[k].starts_with("tick ");
            if (done.lines[k] == wanted[k]) continue;
            if (++differing <= 5) test::note(std::format("line {}\n  want {}\n  got  {}", k + 1, wanted[k], done.lines[k]));
        }
        CHECK_EQ(differing, 0);
        const std::vector<std::string> reference_takeover = file_lines(kGoldenRoute + "/" + scene_id + ".takeover.txt");
        REQUIRE(reference_takeover.size() == 1);
        const double difference = takeover_difference(tokens_of(reference_takeover[0]), tokens_of(done.takeover));
        test::note(std::format("takeover: largest difference from the reference's fit {:.3e}", difference));
        worst_takeover = std::max(worst_takeover, difference);
        CHECK_EQ(done.page, replay_dir + "/" + scene_id + ".html");
        CHECK_EQ(done.goal_pushes, scene_ticks);  // three goals written at every drive
        ticks += scene_ticks;
        goal_writes += done.goal_pushes;
    }
    CHECK(ticks > 700);  // four whole rollouts (181 or 182 drives each)
    CHECK_EQ(goal_writes, ticks);
    CHECK(worst_takeover < 1e-12);
}

// The car's options (ours, sim/README.md) on a real rollout, with a policy that brakes and steers: the policy is told the
// steering limit of AlpaSim's car, a speed along the car's heading, and beside its own commands the yaw rate that AlpaSim
// sends and the change of the speed between two drives.
TEST_CASE(a_run_with_the_cars_options_is_told_what_alpasims_car_does) {
    spc::TrainerConfig run = golden_run();
    run.env.steer_limit_random_max_rad = {true, 0.85};
    run.env.rear_axle_random_max_ratio = {true, 0.34};
    run.env.obs_measured_motion = true;
    auto manifest = spc::alpasim_manifest_read(kGoldenRoute);
    REQUIRE(manifest.has_value());
    const auto scenes = golden_scenes(kGoldenRoute);
    const auto &[scene_id, bin_name] = scenes.front();
    const spc::AlpasimSceneRow &row = manifest->at(bin_name);
    const std::vector<spc::AlpasimTick> ticks = ticks_of_trace(load_trace(scene_id));
    auto rows = std::make_shared<std::vector<std::vector<float>>>();
    auto driver = spc::AlpasimDriver::create(run, kGoldenRoute + "/" + bin_name, row, route_driver_settings(""),
                                             [rows](std::span<const float> policy_row, bool) {
                                                 rows->emplace_back(policy_row.begin(), policy_row.end());
                                                 return spc::CosimPolicyStep{.action = {-0.1f, 0.5f}, .action_index = 0, .probs = {}, .pools = {}};
                                             });
    if (!driver) test::note(driver.error());
    REQUIRE(driver.has_value());
    const spc::ObservationLayout layout = spc::observation_layout(run.env);
    const auto ego_columns = static_cast<size_t>(layout.ego_feature_count);
    REQUIRE(ego_columns == 14);
    double largest_accel = 0.0, largest_yaw_rate = 0.0;
    for (size_t k = 0; k < 120; ++k) {
        REQUIRE((*driver)->step(ticks[k]).has_value());
        const std::vector<float> &seen = rows->back();
        const spc::AlpasimEgoObservation &ego = ticks[k].ego;
        const double speed = ego.velocity_xy_rig[0] - ego.yaw_rate * row.rig_to_aabb[1];
        REQUIRE(ego.velocity_xy_rig[0] > 0.0);  // this ego never stands
        CHECK(std::fabs(seen[0] * run.env.obs_norm_speed_mps - speed) < 1e-4);
        CHECK(std::fabs(seen[ego_columns - 3] - ego.yaw_rate) < 1e-6);
        const double accel = k == 0 ? (*driver)->takeover()->motion.accel_long
                                    : (ego.velocity_xy_rig[0] - ticks[k - 1].ego.velocity_xy_rig[0]) / 0.1;
        CHECK(std::fabs(seen[ego_columns - 2] * 5.0 - accel) < 2e-5);
        CHECK(std::fabs(seen[ego_columns - 1] * 4.0 - speed * ego.yaw_rate) < 1e-4);
        largest_accel = std::max(largest_accel, std::fabs(accel));
        largest_yaw_rate = std::max(largest_yaw_rate, std::fabs(ego.yaw_rate));
    }
    CHECK(largest_accel > 0.1 && largest_yaw_rate > 0.01);  // the drive is no straight cruise
    const double limit = std::atan(std::tan(0.667) / 2.85 * 0.6 * row.ego_dims[0]);
    CHECK(std::fabs(rows->front()[ego_columns + 18] - (2.0 * (limit - 0.5) / 0.35 - 1.0)) < 1e-5);
}

TEST_CASE(the_route_teacher_refuses_what_the_reference_refuses) {
    const spc::TrainerConfig run = golden_run();
    auto manifest = spc::alpasim_manifest_read(kGoldenRoute);
    REQUIRE(manifest.has_value());
    const auto scenes = golden_scenes(kGoldenRoute);
    const auto &[scene_id, bin_name] = scenes.front();
    const std::vector<spc::AlpasimTick> ticks = ticks_of_trace(load_trace(scene_id));
    auto never = [](std::span<const float>, bool) { return spc::CosimPolicyStep{}; };
    auto fresh_driver = [&] {
        auto driver = spc::AlpasimDriver::create(run, kGoldenRoute + "/" + bin_name, manifest->at(bin_name),
                                                 route_driver_settings(""), never);
        if (!driver) test::note(driver.error());
        REQUIRE(driver.has_value());
        return std::move(*driver);
    };
    {  // a first drive with fewer than three poses in the last 0.5 s: no motion to continue
        spc::AlpasimTick tick = ticks[0];
        tick.poses.erase(tick.poses.begin(), tick.poses.end() - 2);
        auto stepped = fresh_driver()->step(tick);
        REQUIRE(!stepped.has_value());
        CHECK(stepped.error().find("need at least 3 poses in the last 0.5 s, got 2") != std::string::npos);
    }
    {  // a route of another time than the drive
        spc::AlpasimTick tick = ticks[0];
        tick.route_timestamp_us -= 100'000;
        auto stepped = fresh_driver()->step(tick);
        REQUIRE(!stepped.has_value());
        CHECK(stepped.error().find(std::format("route timestamp does not match the drive timestep: {} != {}",
                                               tick.route_timestamp_us, tick.time_now_us)) != std::string::npos);
    }
    {  // later drives need no pose history (one pose per drive), and a route without two finite waypoints keeps the
       // goals of the drive before
        auto driver = fresh_driver();
        REQUIRE(driver->step(ticks[0]).has_value());
        const spc::AlpasimGoalPoints before = *driver->route_goal_points();
        spc::AlpasimTick tick = ticks[1];
        REQUIRE(tick.poses.size() == 1);
        for (size_t k = 1; k < tick.route_xy.size(); ++k) tick.route_xy[k] = {std::nan(""), std::nan("")};
        REQUIRE(driver->step(tick).has_value());
        CHECK(*driver->route_goal_points() == before);
    }
}

// AlpaSim's vehicle model (controller/vehicle_model.py at b04a6ad), written again from its source: yaw, forward and sideways
// speed of the centre of gravity, yaw rate, steering angle, acceleration.
struct AlpasimCar {
    std::array<double, 6> state{};  // yaw, vx, vy, yaw rate, steering, acceleration
    static std::array<double, 6> change(const std::array<double, 6> &s, const spc::AlpasimCommand &command) {
        constexpr double l = 2.85, lr = 1.59, lf = l - lr, m = 2014.4, inertia = 3414.2, cf = 93534.5, cr = 176162.1, tau = 0.1;
        const double vx = s[1], vy = s[2], r = s[3], d = s[4];
        double dvy, dr;
        if (vx < 5.0) {
            dvy = 10.0 * (vx * d * lr / l - vy);
            dr = 10.0 * (vx * d / l - r);
        } else {
            dvy = -2 * (cf + cr) / (m * vx) * vy + (-vx - 2 * (lf * cf - lr * cr) / (m * vx)) * r + 2 * cf / m * d;
            dr = -2 * (lf * cf - lr * cr) / (inertia * vx) * vy - 2 * (lf * lf * cf + lr * lr * cr) / (inertia * vx) * r
                + 2 * lf * cf / inertia * d;
        }
        return {r, s[5], dvy, dr, (command.steering_rad - d) / tau, (command.accel_mps2 - s[5]) / tau};
    }
    void step(const spc::AlpasimCommand &command) {  // 0.1 s in ten midpoint steps
        for (int substep = 0; substep < 10; ++substep) {
            std::array<double, 6> middle = state;
            const std::array<double, 6> first = change(state, command);
            for (size_t i = 0; i < 6; ++i) middle[i] += 0.005 * first[i];
            const std::array<double, 6> second = change(middle, command);
            for (size_t i = 0; i < 6; ++i) state[i] += 0.01 * second[i];
            state[1] = std::max(0.0, state[1]);
        }
    }
};

// AlpaSim's car in a turn of 0.5 m/s^2 to 2.5 m/s^2 at a constant speed. With the policy's own steering angle it turns less
// than the policy's car, the more the faster; with the corrected command as much, and the driver's record of the lags is
// the model's state. A wanted acceleration is there after one step.
TEST_CASE(corrected_commands_make_alpasims_car_drive_what_the_policys_car_would) {
    for (const double speed : {3.0, 10.0, 20.0, 30.0}) {
        const double curvature = (speed < 25.0 ? 2.5 : 1.5) / (speed * speed) * (speed < 5.0 ? 0.2 : 1.0);
        const spc::AlpasimCommand wanted{.steering_rad = std::atan(2.85 * curvature), .accel_mps2 = 0.0};
        AlpasimCar plain{.state = {0.0, speed, 0.0, 0.0, 0.0, 0.0}}, corrected = plain;
        spc::AlpasimAppliedCommand applied = spc::alpasim_applied_at_handover(speed, 0.0);
        CHECK_EQ(applied.steering_rad, 0.0);
        for (int step = 0; step < 60; ++step) {
            plain.step(wanted);
            corrected.step(spc::alpasim_correct_command(wanted, corrected.state[1], applied));
            CHECK(std::fabs(applied.steering_rad - corrected.state[4]) < 1e-9);
            CHECK(std::fabs(applied.accel_mps2 - corrected.state[5]) < 1e-9);
        }
        const double wanted_rate = curvature * speed, plain_share = plain.state[3] / wanted_rate;
        CHECK(std::fabs(corrected.state[3] / wanted_rate - 1.0) < 0.005);
        CHECK(speed < 5.0 ? std::fabs(plain_share - 1.0) < 0.02 : plain_share < (speed < 15.0 ? 0.92 : speed < 25.0 ? 0.75 : 0.6));
        test::note(std::format("at {:.0f} m/s AlpaSim's car turns {:.2f} of what is wanted, with the correction {:.3f}", speed, plain_share,
                               corrected.state[3] / wanted_rate));
    }
    // the lags: a wanted steering angle and acceleration are reached within a step, as long as the limits allow
    AlpasimCar car{.state = {0.0, 4.0, 0.0, 0.0, 0.0, 0.0}};
    spc::AlpasimAppliedCommand applied;
    for (const spc::AlpasimCommand wanted : {spc::AlpasimCommand{0.1, 1.0}, spc::AlpasimCommand{-0.05, 2.0}, spc::AlpasimCommand{0.0, -1.0}}) {
        car.step(spc::alpasim_correct_command(wanted, car.state[1], applied));
        CHECK(std::fabs(car.state[4] - std::tan(wanted.steering_rad)) < 1e-9);
        CHECK(std::fabs(car.state[5] - wanted.accel_mps2) < 1e-9);
    }
    const spc::AlpasimCommand hard = spc::alpasim_correct_command({0.7, -8.0}, 4.0, applied);
    CHECK_EQ(hard.steering_rad, 0.78);
    CHECK_EQ(hard.accel_mps2, -8.0);
    // the handover: the steering AlpaSim's model takes from the ego's motion
    CHECK(std::fabs(spc::alpasim_applied_at_handover(10.0, 0.2).steering_rad - std::atan(0.2 / 10.0 * 2.85)) < 1e-12);
    CHECK_EQ(spc::alpasim_applied_at_handover(0.2, 0.2).steering_rad, 0.0);
}

// The told lateral limit holds on the road (ours, sim/README.md "The car's options"), with the corrected commands and with
// the commands as they are: the driver knows that AlpaSim's car does not understeer behind the first and does behind the
// second, and lets a run that was trained with understeering cars command just what 4 m/s^2 take. AlpaSim's vehicle model
// in closed loop with a policy that steers ever more to the left.
TEST_CASE(alpasims_car_corners_at_the_told_limit_with_and_without_the_correction) {
    spc::TrainerConfig run = golden_run();
    run.env.brake_limit_random_max_mps2 = {true, 11.0};
    run.env.lateral_limit_random_max_mps2 = {true, 8.0};
    run.env.grip_circle = true;
    run.env.rear_axle_random_max_ratio = {true, 0.34};
    run.env.understeer_random_max_s2pm2 = {true, 0.002};
    run.env.obs_measured_motion = true;
    auto manifest = spc::alpasim_manifest_read(kGolden);
    REQUIRE(manifest.has_value());
    const auto scenes = golden_scenes();
    const auto &[scene_id, bin_name] = scenes.front();
    auto mode = spc::alpasim_goal_mode_parse("gt_time:5");
    REQUIRE(mode.has_value());
    const spc::AlpasimTick first = tick_from_json(gzip_lines(kGolden + "/" + scene_id + ".inputs.jsonl.gz").front());
    for (const bool correct : {true, false}) {
        for (const double speed : {10.0, 21.0, 30.0}) {
            spc::AlpasimDriverSettings settings;
            settings.goal_mode = *mode;
            settings.init_step = 17;
            settings.correct_commands = correct;
            auto driver = spc::AlpasimDriver::create(
                run, kGolden + "/" + bin_name, manifest->at(bin_name), settings, [](std::span<const float>, bool) {
                    return spc::CosimPolicyStep{.action = {0.0f, 1.0f}, .action_index = 0, .probs = {}, .pools = {}};
                });
            if (!driver) test::note(driver.error());
            REQUIRE(driver.has_value());
            AlpasimCar car{.state = {0.0, speed, 0.0, 0.0, 0.0, 0.0}};
            spc::AlpasimTick tick = first;
            tick.actors.clear();
            double largest = 0.0, last = 0.0;
            for (int step = 0; step < 120; ++step) {
                const double yaw = car.state[0];
                tick.ego.quaternion_wxyz = {std::cos(0.5 * yaw), 0.0, 0.0, std::sin(0.5 * yaw)};
                tick.ego.velocity_xy_rig = {car.state[1], car.state[2] - 1.59 * car.state[3]};  // the rig: the rear axle
                tick.ego.yaw_rate = car.state[3];
                auto command = (*driver)->step(tick);
                if (!command) test::note(command.error());
                REQUIRE(command.has_value());
                car.step(*command);
                tick.time_now_us += 100'000;
                last = car.state[1] * car.state[3];
                largest = std::max(largest, last);
            }
            test::note(std::format("{} commands at {:.0f} m/s: AlpaSim's car corners at {:.3f} m/s^2, at most {:.3f}",
                                   correct ? "corrected" : "plain", car.state[1], last, largest));
            CHECK(std::fabs(last - 4.0) < 0.05);
            CHECK(largest < 4.2);
        }
    }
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
