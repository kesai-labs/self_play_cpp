// src/cosim/alpasim_bridge.hpp (the AlpaSim teacher's numerics) and the Python arithmetic it relies on
// (src/cosim/cosim_numeric.hpp): CPython's math.hypot and math.dist and numpy's float arange against what Python 3.12
// computed (tests/golden/alpasim/python_numeric.txt: fixed data from Python and numpy, recorded by
// tools/export_alpasim_goldens.py until 2026-11-25, git history; never written by this code), the rig conversion, the labels,
// the steering rescale, the goal mode, the scene manifest and the logged ego's ghost boxes. The route teacher's
// numerics (alpasim-training 2469b83: numpy's unwrap, the three goals from AlpaSim's route, the goal write, the fit
// of the ego's motion over its poses, the takeover state) against what the reference's own functions computed from
// fixed inputs (tests/golden/alpasim_route/python_numeric.txt, written by tools/make_alpasim_route_goldens.py; never
// by this code): bit for bit, except the fit, which numpy's least squares rounds (compared as numbers, also with the
// fit solved exactly). The whole driver against the reference teacher: test_alpasim_driver.cpp.
#include "cosim/alpasim_bridge.hpp"
#include "cosim/alpasim_driver.hpp"
#include "cosim/cosim_numeric.hpp"
#include "tests/env/crc32.hpp"
#include "tests/harness/test_harness.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <limits>
#include <map>
#include <numbers>
#include <span>
#include <sstream>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;

const std::string kGolden = std::string(SPC_REPO_ROOT) + "/tests/golden/alpasim";
const std::string kGoldenRoute = std::string(SPC_REPO_ROOT) + "/tests/golden/alpasim_route";

double hex_double(const std::string &text) { return std::strtod(text.c_str(), nullptr); }

bool same_bits(double a, double b) {
    if (std::isnan(a) || std::isnan(b)) return std::isnan(a) && std::isnan(b);
    return std::bit_cast<uint64_t>(a) == std::bit_cast<uint64_t>(b);
}

std::vector<std::vector<std::string>> numeric_lines(const std::string &golden_dir = kGolden) {
    std::ifstream file(golden_dir + "/python_numeric.txt");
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

float bits_float32(const std::string &bits) {
    return std::bit_cast<float>(static_cast<uint32_t>(std::strtoul(bits.c_str(), nullptr, 16)));
}

// How far two numbers are apart, relative to the larger magnitude or to 1.
double relative_difference(double a, double b) { return std::fabs(a - b) / std::max({1.0, std::fabs(a), std::fabs(b)}); }

// The poses of a "motion" line of the route numerics: <n> then per pose timestamp_us x y qw qx qy qz.
std::vector<spc::AlpasimPose> motion_poses(const std::vector<std::string> &line) {
    const size_t n = std::stoul(line[1]);
    REQUIRE(line.size() == 2 + 7 * n + 10);
    std::vector<spc::AlpasimPose> poses(n);
    for (size_t k = 0; k < n; ++k) {
        const size_t at = 2 + 7 * k;
        poses[k].timestamp_us = std::stoll(line[at]);
        poses[k].position = {hex_double(line[at + 1]), hex_double(line[at + 2]), 0.0};
        poses[k].quaternion_wxyz = {hex_double(line[at + 3]), hex_double(line[at + 4]), hex_double(line[at + 5]),
                                    hex_double(line[at + 6])};
    }
    return poses;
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
    CHECK(!mode->alpasim_route);
    CHECK_EQ(*mode->time_spacing_s, 5.0);
    CHECK_EQ(spc::alpasim_default_goal_radius(*mode), 6.0);
    mode = spc::alpasim_goal_mode_parse("gt");
    REQUIRE(mode.has_value());
    CHECK(!mode->time_spacing_s.has_value());
    CHECK(!mode->alpasim_route);
    mode = spc::alpasim_goal_mode_parse("route");
    REQUIRE(mode.has_value());
    CHECK(mode->route);
    CHECK(!mode->alpasim_route);
    CHECK_EQ(spc::alpasim_default_goal_radius(*mode), 6.0);
    // the teacher of alpasim-training 2469b83: goals from AlpaSim's route, of that teacher's radius
    mode = spc::alpasim_goal_mode_parse("alpasim_route");
    REQUIRE(mode.has_value());
    CHECK(mode->alpasim_route);
    CHECK(!mode->route);
    CHECK(!mode->time_spacing_s.has_value());
    CHECK_EQ(spc::alpasim_default_goal_radius(*mode), 2.0);
    auto refused = spc::alpasim_goal_mode_parse("map");
    REQUIRE(!refused.has_value());
    CHECK_EQ(refused.error(), std::string("goal_mode must be 'alpasim_route', 'gt', 'gt_time:<seconds>' or 'route'. Got: 'map'"));
    CHECK(!spc::alpasim_goal_mode_parse("gt_time:").has_value());
    CHECK(!spc::alpasim_goal_mode_parse("gt_time:5s").has_value());
    CHECK(!spc::alpasim_goal_mode_parse("alpasim_route:5").has_value());
}

TEST_CASE(unwrap_computes_numpys_bits) {
    int cases = 0, values_checked = 0, mismatches = 0;
    for (const std::vector<std::string> &line : numeric_lines(kGoldenRoute)) {
        if (line[0] != "unwrap") continue;
        ++cases;
        const size_t n = std::stoul(line[1]);
        REQUIRE(line.size() == 2 + 2 * n);
        std::vector<double> values(n);
        for (size_t k = 0; k < n; ++k) values[k] = hex_double(line[2 + k]);
        const std::vector<double> unwrapped = spc::py::unwrap(values);
        REQUIRE(unwrapped.size() == n);
        for (size_t k = 0; k < n; ++k) {
            ++values_checked;
            if (!same_bits(unwrapped[k], hex_double(line[2 + n + k])) && mismatches++ < 5) {
                test::note(std::format("unwrap case {} value {}: {:a}, numpy {}", cases, k, unwrapped[k], line[2 + n + k]));
            }
        }
    }
    CHECK_EQ(cases, 50);
    CHECK(values_checked > 600);
    CHECK_EQ(mismatches, 0);
    // what it is for: a heading that crosses +-pi stays continuous
    const std::vector<double> crossing = spc::py::unwrap(std::vector<double>{3.1, -3.1, -3.0});
    CHECK_NEAR(crossing[1], 2.0 * std::numbers::pi - 3.1, 1e-14);
    CHECK_NEAR(crossing[2], 2.0 * std::numbers::pi - 3.0, 1e-14);
}

TEST_CASE(route_goals_are_the_reference_teachers) {
    std::map<std::string, spc::AlpasimRouteGoals> sessions;  // a line's calls continue its object's
    int cases = 0, short_routes = 0, mismatches = 0;
    for (const std::vector<std::string> &line : numeric_lines(kGoldenRoute)) {
        if (line[0] != "route_goals") continue;
        ++cases;
        const size_t n = std::stoul(line[5]);
        REQUIRE(line.size() == 6 + 2 * n + 6);
        std::vector<std::array<double, 2>> waypoints(n);
        size_t finite = 0;
        for (size_t k = 0; k < n; ++k) {
            waypoints[k] = {hex_double(line[6 + 2 * k]), hex_double(line[7 + 2 * k])};
            finite += std::isfinite(waypoints[k][0]) && std::isfinite(waypoints[k][1]);
        }
        short_routes += finite < 2;
        const spc::AlpasimGoalPoints &goals =
            sessions[line[1]].update(waypoints, hex_double(line[2]), hex_double(line[3]), hex_double(line[4]));
        bool same = true;
        for (size_t k = 0; k < 6; ++k) same = same && same_bits(goals[k / 2][k % 2], hex_double(line[6 + 2 * n + k]));
        if (!same && mismatches++ < 5) {
            test::note(std::format("route_goals case {} (object {}, {} finite waypoints): {:a} {:a} {:a} {:a} {:a} {:a}", cases,
                                   line[1], finite, goals[0][0], goals[0][1], goals[1][0], goals[1][1], goals[2][0], goals[2][1]));
        }
    }
    CHECK_EQ(cases, 167);
    CHECK(short_routes >= 10);  // kept goals, and straight ahead at a first call
    CHECK_EQ(mismatches, 0);

    // what the goals are: the route's first and last point where they lie in the scene and a point 200 m beyond the
    // last on the line through both; without a route 800/19 m, 80 m and 280 m straight ahead
    spc::AlpasimRouteGoals goals;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const std::vector<std::array<double, 2>> no_route = {{nan, nan}, {50.0, nan}};
    spc::AlpasimGoalPoints points = goals.update(no_route, 10.0, 20.0, std::numbers::pi / 2);  // facing +y
    CHECK_NEAR(points[0][0], 10.0, 1e-12);
    CHECK_NEAR(points[0][1], 20.0 + 800.0 / 19.0, 1e-12);
    CHECK_NEAR(points[1][1], 20.0 + 80.0, 1e-12);
    CHECK_NEAR(points[2][1], 20.0 + 280.0, 1e-12);
    const std::vector<std::array<double, 2>> route = {{40.0, 0.0}, {60.0, nan}, {70.0, 0.0}, {nan, nan}};
    points = goals.update(route, 10.0, 20.0, 0.0);  // facing +x
    CHECK_EQ(points[0][0], 50.0);
    CHECK_EQ(points[0][1], 20.0);
    CHECK_EQ(points[1][0], 80.0);
    CHECK_EQ(points[2][0], 280.0);
    CHECK_EQ(points[2][1], 20.0);
    const spc::AlpasimGoalPoints kept = goals.update(no_route, 500.0, 500.0, 1.0);  // no route: the goals stay
    CHECK(kept == points);
}

TEST_CASE(the_goal_write_is_the_reference_shadow_scenes) {
    int cases = 0, mismatches = 0;
    for (const std::vector<std::string> &line : numeric_lines(kGoldenRoute)) {
        if (line[0] != "goal_write") continue;
        ++cases;
        REQUIRE(line.size() == 1 + 6 + 3 + 15);
        spc::AlpasimGoalPoints goals;
        for (size_t k = 0; k < 6; ++k) goals[k / 2][k % 2] = hex_double(line[1 + k]);
        const spc::AlpasimGoalWrite write =
            spc::alpasim_goal_write(goals, hex_double(line[7]), hex_double(line[8]), hex_double(line[9]));
        const std::array<float, 3> *arrays[5] = {&write.x, &write.y, &write.z, &write.dir_x, &write.dir_y};
        bool same = true;
        for (size_t k = 0; k < 15; ++k) {
            same = same && std::bit_cast<uint32_t>((*arrays[k / 3])[k % 3]) == std::bit_cast<uint32_t>(bits_float32(line[10 + k]));
        }
        if (!same && mismatches++ < 5) test::note(std::format("goal_write case {}", cases));
    }
    CHECK_EQ(cases, 43);
    CHECK_EQ(mismatches, 0);

    // what is written: each goal's unit direction from the ego (goal 0) or from the goal before it, the ego's height
    const spc::AlpasimGoalPoints ahead = {{{13.0, 4.0}, {13.0, 44.0}, {13.0, 44.0}}};
    const spc::AlpasimGoalWrite write = spc::alpasim_goal_write(ahead, 10.0, 0.0, 1.5);
    CHECK_EQ(write.x[0], 13.0f);
    CHECK_EQ(write.y[1], 44.0f);
    CHECK_EQ(write.z[2], 1.5f);
    CHECK_EQ(write.dir_x[0], 0.6f);
    CHECK_EQ(write.dir_y[0], 0.8f);
    CHECK_EQ(write.dir_x[1], 0.0f);
    CHECK_EQ(write.dir_y[1], 1.0f);
    CHECK_EQ(write.dir_x[2], 0.0f);  // a goal on the goal before it: no direction
    CHECK_EQ(write.dir_y[2], 0.0f);
}

TEST_CASE(the_motion_fit_meets_numpys_and_the_exact_one) {
    int cases = 0;
    double worst_numpy = 0.0, worst_exact = 0.0;
    for (const std::vector<std::string> &line : numeric_lines(kGoldenRoute)) {
        if (line[0] != "motion") continue;
        ++cases;
        const std::vector<spc::AlpasimPose> poses = motion_poses(line);
        const auto motion = spc::alpasim_motion_from_poses(poses);
        if (!motion) test::note(std::format("motion case {}: {}", cases, motion.error()));
        REQUIRE(motion.has_value());
        const size_t at = 2 + 7 * poses.size();
        REQUIRE(line[at] == "numpy" && line[at + 5] == "exact");
        const double got[4] = {motion->forward_speed, motion->lateral_speed, motion->yaw_rate, motion->accel_long};
        for (size_t k = 0; k < 4; ++k) {
            worst_numpy = std::max(worst_numpy, relative_difference(got[k], hex_double(line[at + 1 + k])));
            worst_exact = std::max(worst_exact, relative_difference(got[k], hex_double(line[at + 6 + k])));
        }
    }
    CHECK_EQ(cases, 49);
    test::note(std::format("largest difference from numpy's fit {:.3e}, from the exact fit {:.3e}", worst_numpy, worst_exact));
    CHECK(worst_exact < 1e-14);  // this code's parabolas are the exact ones to a few last bits (measured: 1.8e-15)
    CHECK(worst_numpy < 1e-11);  // numpy's least squares rounds more, with positions of some hundred metres (4.0e-12)

    // what the fit reads: 10 m/s along a heading of 90 degrees, braking at 2 m/s^2, turning at 0.1 rad/s
    std::vector<spc::AlpasimPose> poses;
    for (int k = -9; k <= 0; ++k) {
        const double t = 0.1 * k, yaw = std::numbers::pi / 2 + 0.1 * t;
        poses.push_back({.timestamp_us = 5'000'000 + 100'000 * k,
                         .position = {3.0, 7.0 + 10.0 * t - 1.0 * t * t, 0.0},
                         .quaternion_wxyz = {std::cos(0.5 * yaw), 0.0, 0.0, std::sin(0.5 * yaw)}});
    }
    auto motion = spc::alpasim_motion_from_poses(poses);
    REQUIRE(motion.has_value());
    CHECK_NEAR(motion->forward_speed, 10.0, 1e-11);
    CHECK_NEAR(motion->lateral_speed, 0.0, 1e-11);
    CHECK_NEAR(motion->yaw_rate, 0.1, 1e-11);
    CHECK_NEAR(motion->accel_long, -2.0, 1e-10);

    // refused: fewer than three poses in the last 0.5 s (the reference's error), or three at fewer than three times
    auto refused = spc::alpasim_motion_from_poses(std::span<const spc::AlpasimPose>(poses).last(2));
    REQUIRE(!refused.has_value());
    CHECK_EQ(refused.error(), std::string("need at least 3 poses in the last 0.5 s, got 2"));
    std::vector<spc::AlpasimPose> sparse = {poses[0], poses[1], poses[8], poses[9]};  // two of them 0.8 s back
    refused = spc::alpasim_motion_from_poses(sparse);
    REQUIRE(!refused.has_value());
    CHECK_EQ(refused.error(), std::string("need at least 3 poses in the last 0.5 s, got 2"));
    CHECK(!spc::alpasim_motion_from_poses({}).has_value());
    std::vector<spc::AlpasimPose> repeated = {poses[8], poses[8], poses[9], poses[9]};
    refused = spc::alpasim_motion_from_poses(repeated);
    REQUIRE(!refused.has_value());
    CHECK(refused.error().find("only 2 different times") != std::string::npos);
}

TEST_CASE(the_takeover_state_is_the_reference_integrators) {
    int cases = 0, mismatches = 0;
    for (const std::vector<std::string> &line : numeric_lines(kGoldenRoute)) {
        if (line[0] != "takeover_state") continue;
        ++cases;
        REQUIRE(line.size() == 8);
        const spc::AlpasimIntegratorState state = spc::alpasim_takeover_state(hex_double(line[1]), hex_double(line[2]),
                                                                              hex_double(line[3]), hex_double(line[4]));
        const bool same = same_bits(state.accel_long, hex_double(line[5])) && same_bits(state.accel_lat, hex_double(line[6])) &&
                          same_bits(state.steering, hex_double(line[7]));
        if (!same && mismatches++ < 5) {
            test::note(std::format("takeover_state case {}: {:a} {:a} {:a}, the reference {} {} {}", cases, state.accel_long,
                                   state.accel_lat, state.steering, line[5], line[6], line[7]));
        }
    }
    CHECK_EQ(cases, 70);
    CHECK_EQ(mismatches, 0);

    // what it is: the lateral acceleration v * yaw_rate and the steering angle of that curvature, within the limits
    spc::AlpasimIntegratorState state = spc::alpasim_takeover_state(10.0, 0.2, 1.0, 3.0);
    CHECK_EQ(state.accel_long, 1.0);
    CHECK_EQ(state.accel_lat, 2.0);
    CHECK_NEAR(state.steering, std::atan(0.06), 1e-15);
    state = spc::alpasim_takeover_state(30.0, 1.0, -9.0, 3.0);
    CHECK_EQ(state.accel_long, -5.0);
    CHECK_EQ(state.accel_lat, 4.0);
    state = spc::alpasim_takeover_state(0.5, 3.0, 9.0, 3.0);  // below 1 m/s the speed counts as 1 m/s
    CHECK_EQ(state.accel_long, 2.5);
    CHECK_EQ(state.accel_lat, 0.75);
    CHECK_EQ(state.steering, 0.55);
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
