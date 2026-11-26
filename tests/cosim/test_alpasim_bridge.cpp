// src/cosim/alpasim_bridge.hpp (the AlpaSim teacher's numerics) and the Python arithmetic it relies on
// (src/cosim/cosim_numeric.hpp): CPython's math.hypot and math.dist and numpy's float arange against what Python 3.12
// computed (tests/golden/alpasim/python_numeric.txt: fixed data from Python and numpy, recorded by
// tools/export_alpasim_goldens.py until 2026-11-25, git history; never written by this code), the rig conversion, the labels,
// the steering rescale, the goal mode, the scene manifest and the logged ego's ghost boxes. The whole driver against
// the reference teacher: test_alpasim_driver.cpp.
#include "cosim/alpasim_bridge.hpp"
#include "cosim/alpasim_driver.hpp"
#include "cosim/cosim_numeric.hpp"
#include "tests/env/crc32.hpp"
#include "tests/harness/test_harness.hpp"

#include <bit>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <numbers>
#include <sstream>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;

const std::string kGolden = std::string(SPC_REPO_ROOT) + "/tests/golden/alpasim";

double hex_double(const std::string &text) { return std::strtod(text.c_str(), nullptr); }

bool same_bits(double a, double b) {
    if (std::isnan(a) || std::isnan(b)) return std::isnan(a) && std::isnan(b);
    return std::bit_cast<uint64_t>(a) == std::bit_cast<uint64_t>(b);
}

std::vector<std::vector<std::string>> numeric_lines() {
    std::ifstream file(kGolden + "/python_numeric.txt");
    REQUIRE(file.good());
    std::vector<std::vector<std::string>> lines;
    for (std::string line; std::getline(file, line);) {
        std::stringstream stream(line);
        std::vector<std::string> tokens;
        for (std::string token; stream >> token;) tokens.push_back(token);
        if (!tokens.empty()) lines.push_back(std::move(tokens));
    }
    return lines;
}

}  // namespace

TEST_CASE(hypot_dist_and_arange_compute_pythons_bits) {
    int hypot_cases = 0, dist_cases = 0, arange_cases = 0, mismatches = 0;
    for (const std::vector<std::string> &line : numeric_lines()) {
        if (line[0] == "hypot") {
            ++hypot_cases;
            const double got = spc::py::hypot(hex_double(line[1]), hex_double(line[2]));
            if (!same_bits(got, hex_double(line[3]))) {
                if (mismatches++ < 5) test::note(std::format("hypot({}, {}) = {:a}, Python {}", line[1], line[2], got, line[3]));
            }
        } else if (line[0] == "dist") {
            ++dist_cases;
            const double got = spc::py::dist(hex_double(line[1]), hex_double(line[2]), hex_double(line[3]), hex_double(line[4]));
            if (!same_bits(got, hex_double(line[5]))) {
                if (mismatches++ < 5) test::note(std::format("dist {} {} {} {} = {:a}, Python {}", line[1], line[2], line[3], line[4], got, line[5]));
            }
        } else if (line[0] == "arange") {
            ++arange_cases;
            const std::vector<double> values = spc::py::arange(hex_double(line[1]), hex_double(line[2]), hex_double(line[3]));
            const std::string crc = std::format("{:08x}", golden::crc32_zlib(values.data(), values.size() * sizeof(double)));
            if (std::to_string(values.size()) != line[4] || crc != line[5]) {
                if (mismatches++ < 5) test::note(std::format("arange({}, {}, {}): {} values {}, numpy {} {}", line[1], line[2], line[3], values.size(), crc, line[4], line[5]));
            }
        }
    }
    CHECK(hypot_cases > 3000);
    CHECK(dist_cases >= 1000);
    CHECK(arange_cases > 400);
    CHECK_EQ(mismatches, 0);
}

TEST_CASE(quaternion_yaw_reads_the_heading_of_a_rotation) {
    for (const double yaw : {0.0, 0.3, -1.2, 3.0, -3.1}) {
        CHECK_NEAR(spc::alpasim_quaternion_yaw(std::cos(0.5 * yaw), 0.0, 0.0, std::sin(0.5 * yaw)), yaw, 1e-12);
    }
    // the formula as rig_conversion.py writes it, with pitch and roll in the quaternion
    const double w = 0.9, x = 0.05, y = -0.03, z = 0.43;
    CHECK(same_bits(spc::alpasim_quaternion_yaw(w, x, y, z), std::atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))));
}

TEST_CASE(the_rig_converter_puts_the_ego_at_its_box_centre_in_the_bin_frame) {
    spc::AlpasimRigConverter converter({10.0, 20.0, 1.0}, {1.5, 0.0, 0.9}, 1.8);
    spc::AlpasimEgoObservation ego;
    ego.position = {11.0, 22.0, 1.5};
    ego.velocity_xy_rig = {5.0, 0.0};
    spc::AlpasimEgoState state = converter.ego(ego, 0.7);
    CHECK_EQ(state.x, 11.0 + 1.5 - 10.0);
    CHECK_EQ(state.y, 22.0 - 20.0);
    CHECK_EQ(state.z, 1.5 + 0.9 - 1.0 - 0.9);
    CHECK_EQ(state.heading, 0.0);
    CHECK_EQ(state.vx, 5.0);
    CHECK_EQ(state.vy, 0.0);
    CHECK_EQ(state.accel_long, 0.7);
    CHECK(!state.steering.has_value());
    // a yaw rate moves the box centre ahead of the rig origin sideways: v + omega x r
    ego.yaw_rate = 0.2;
    state = converter.ego(ego, 0.0);
    CHECK_EQ(state.vy, 0.2 * 1.5);
    CHECK_EQ(state.yaw_rate, 0.2);
    // heading 90 degrees: the box centre lies 1.5 m along +y
    ego.quaternion_wxyz = {std::cos(std::numbers::pi / 4), 0.0, 0.0, std::sin(std::numbers::pi / 4)};
    ego.yaw_rate = 0.0;
    state = converter.ego(ego, 0.0);
    CHECK_NEAR(state.x, 1.0, 1e-12);
    CHECK_NEAR(state.y, 2.0 + 1.5, 1e-12);
    CHECK_NEAR(state.vy, 5.0, 1e-12);
}

TEST_CASE(the_rig_converter_differences_actor_positions_over_dt) {
    spc::AlpasimRigConverter converter({10.0, 20.0, 1.0}, {1.5, 0.0, 0.9}, 1.8);
    std::vector<spc::AlpasimActorObservation> tick = {{"car", 30.0, 25.0, 2.0, 0.5, 4.5, 1.9, 1.6, "automobile"}};
    std::vector<spc::AlpasimActorState> actors = converter.actors(tick, std::nullopt);
    REQUIRE(actors.size() == 1);
    CHECK_EQ(actors[0].x, 20.0);
    CHECK_EQ(actors[0].y, 5.0);
    CHECK_EQ(actors[0].z, 2.0 - 1.0 - 0.5 * 1.6);
    CHECK_EQ(actors[0].vx, 0.0);  // first sight: no velocity
    tick[0].x = 30.5;
    tick.push_back({"walker", 0.0, 0.0, 0.0, 0.0, 0.6, 0.6, 1.7, "person"});
    actors = converter.actors(tick, 0.1);
    REQUIRE(actors.size() == 2);
    CHECK_EQ(actors[0].vx, (30.5 - 30.0) / 0.1);
    CHECK_EQ(actors[0].vy, 0.0);
    CHECK_EQ(actors[1].vx, 0.0);  // the walker's first sight
    CHECK_EQ(actors[1].label, std::string("person"));
    actors = converter.actors(tick, std::nullopt);  // no dt: no velocity
    CHECK_EQ(actors[0].vx, 0.0);
}

TEST_CASE(vru_labels_are_people_and_two_wheeler_riders) {
    for (const char *label : {"person", "Pedestrian", "rider", "bicycle_rider", "CYCLIST", "bike", "motorcycle", "a person!"}) {
        CHECK(spc::alpasim_is_vru_label(label));
    }
    for (const char *label : {"automobile", "truck", "", "motorcyclist", "personal_car", "bus"}) {
        CHECK(!spc::alpasim_is_vru_label(label));
    }
}

TEST_CASE(steering_keeps_the_curvature_on_alpasims_wheelbase_and_clips) {
    CHECK_EQ(spc::alpasim_steering(0.0, 3.0), 0.0);
    const double wheelbase = 0.6 * 4.8;
    const double steering = 0.2;
    CHECK(same_bits(spc::alpasim_steering(steering, wheelbase),
                    std::atan(std::tan(steering) * spc::kAlpasimWheelbaseM / wheelbase)));
    CHECK_NEAR(std::tan(spc::alpasim_steering(steering, wheelbase)) / spc::kAlpasimWheelbaseM, std::tan(steering) / wheelbase, 1e-15);
    CHECK_EQ(spc::alpasim_steering(1.2, 2.0), spc::kAlpasimSteeringLimitRad);
    CHECK_EQ(spc::alpasim_steering(-1.2, 2.0), -spc::kAlpasimSteeringLimitRad);
}

TEST_CASE(goal_modes_parse_as_the_teacher_reads_them) {
    auto mode = spc::alpasim_goal_mode_parse("gt_time:5");
    REQUIRE(mode.has_value());
    CHECK(!mode->route);
    CHECK_EQ(*mode->time_spacing_s, 5.0);
    mode = spc::alpasim_goal_mode_parse("gt");
    REQUIRE(mode.has_value());
    CHECK(!mode->time_spacing_s.has_value());
    mode = spc::alpasim_goal_mode_parse("route");
    REQUIRE(mode.has_value());
    CHECK(mode->route);
    CHECK(!spc::alpasim_goal_mode_parse("map").has_value());
    CHECK(!spc::alpasim_goal_mode_parse("gt_time:").has_value());
    CHECK(!spc::alpasim_goal_mode_parse("gt_time:5s").has_value());
}

TEST_CASE(the_manifest_names_each_scene_and_its_bin_resolves) {
    auto rows = spc::alpasim_manifest_read(kGolden);
    if (!rows) test::note(rows.error());
    REQUIRE(rows.has_value());
    CHECK_EQ(rows->size(), size_t{4});
    for (const auto &[bin, row] : *rows) {
        CHECK(row.scene_id.starts_with("clipgt-"));
        CHECK(row.rig_t0_us.has_value());
        CHECK_EQ(row.dt, 0.1);
        CHECK(row.ego_dims[0] > 3.0);
        auto resolved = spc::alpasim_scene_bin(kGolden, row.scene_id);
        REQUIRE(resolved.has_value());
        CHECK_EQ(fs::path(*resolved).filename().string(), bin);
        auto without_prefix = spc::alpasim_scene_bin(kGolden, row.scene_id.substr(7));
        REQUIRE(without_prefix.has_value());
        CHECK_EQ(*without_prefix, *resolved);
    }
    CHECK(!spc::alpasim_scene_bin(kGolden, "clipgt-00000000-0000-0000-0000-000000000000").has_value());
    CHECK(!spc::alpasim_manifest_read(kGolden + "/run").has_value());
}

TEST_CASE(logged_ego_boxes_interpolate_between_valid_steps_and_hold_otherwise) {
    spc::TownAgent ego;
    ego.x = {0.0f, 1.0f, 2.0f, 3.0f, 4.0f};
    ego.y = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    ego.h = {0.0f, 0.1f, 0.2f, 3.1f, -3.1f};
    ego.valid = {1, 1, 0, 1, 1};
    const int64_t t0 = 1'000'000;
    const std::vector<int64_t> times = {t0 + 50'000, t0 + 150'000, t0 + 250'000, t0 + 350'000, t0 + 900'000};
    const std::vector<std::array<float, 5>> boxes = spc::alpasim_logged_ego_boxes(ego, t0, 0.1, 4.5, 1.9, times);
    REQUIRE(boxes.size() == times.size());
    CHECK_NEAR(boxes[0][0], 0.5f, 1e-6f);  // halfway between steps 0 and 1
    CHECK_NEAR(boxes[0][2], 0.05f, 1e-6f);
    CHECK_EQ(boxes[0][3], 4.5f);
    CHECK_EQ(boxes[0][4], 1.9f);
    CHECK_EQ(boxes[1][0], boxes[0][0]);  // step 2 invalid: the previous box repeats
    CHECK_EQ(boxes[2][0], boxes[0][0]);
    CHECK_NEAR(boxes[3][0], 3.5f, 1e-6f);  // 3.1 -> -3.1 rad: the short way round
    CHECK_NEAR(boxes[3][2], static_cast<float>(3.1 + 0.5 * std::remainder(-3.1 - 3.1, 2.0 * std::numbers::pi)), 1e-6f);
    CHECK_NEAR(boxes[4][0], 4.0f, 1e-6f);  // past the log: the last box
}
