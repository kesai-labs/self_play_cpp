// CARLA's frame on the bin (src/cosim/cosim_bridge.hpp) on a made-up town of two crossing lanes: the towns' offsets
// (the reference's and this port's Town13 with its height), the offset calibration's shift, its height test against
// the town's tz and its refusals, and the lights' lanes; and the stop signs' lines across their lanes
// (COSIM_STOP_SIGN_LANE_LINES, not in the reference) on plain numbers. The reference's numbers on a real route are
// test_cosim_shadow.cpp's goldens (Town01); that the lane searches' grid finds what the reference's scans find is
// test_cosim_segment_grid.cpp's.
#include "cosim/cosim_bridge.hpp"
#include "tests/harness/test_harness.hpp"

#include <array>
#include <cmath>
#include <optional>
#include <string>
#include <vector>

namespace {

constexpr double kLaneZ = 2.0;

// Lane 0 runs along +x through y = 0, lane 1 along +y through x = 0, both from -100 to 100 m in 5 m steps at height
// kLaneZ; element 0 is a light at the end of lane 0 and element 1 one at the end of lane 1. Road 2 is a road edge.
spc::TownMap crossing_town() {
    spc::TownMap town;
    town.roads.resize(3);
    for (int lane = 0; lane < 2; ++lane) {
        spc::TownRoad &road = town.roads[static_cast<size_t>(lane)];
        road.id = lane;
        road.type = 2;
        for (int k = -20; k <= 20; ++k) {
            road.x.push_back(lane == 0 ? 5.0f * static_cast<float>(k) : 0.0f);
            road.y.push_back(lane == 0 ? 0.0f : 5.0f * static_cast<float>(k));
            road.z.push_back(static_cast<float>(kLaneZ));
        }
    }
    town.roads[2].id = 2;
    town.roads[2].type = 21;
    town.roads[2].x = {-100.0f, 100.0f};
    town.roads[2].y = {40.0f, 40.0f};
    town.roads[2].z = {0.0f, 0.0f};
    town.traffic.resize(2);
    town.traffic[0] = {1, {95.0f, -2.0f, 2.0f, 95.0f, 2.0f, 2.0f}, 0.0f, {0}};
    town.traffic[1] = {1, {2.0f, 95.0f, 2.0f, -2.0f, 95.0f, 2.0f}, 1.5707964f, {1}};
    return town;
}

// The bin point (x, y, z) in CARLA's frame under a transform: what loc_to_bin and z_to_bin undo.
std::array<double, 3> to_carla(const spc::CarlaTransform &transform, double x, double y, double z) {
    return {x - transform.tx, transform.ty - y, z - transform.tz};
}

// CARLA's driving waypoints of the town under `truth`: on both lanes every 10 m, none within 10 m of the crossing
// (driving_waypoint_samples leaves junctions out), each with its lane's right vector.
std::vector<spc::CarlaDrivingWaypoint> crossing_waypoints(const spc::CarlaTransform &truth) {
    std::vector<spc::CarlaDrivingWaypoint> waypoints;
    for (int k = -9; k <= 9; ++k) {
        if (k == 0) continue;
        const auto on_lane_0 = to_carla(truth, 10.0 * k, 0.0, kLaneZ);
        waypoints.push_back({on_lane_0[0], on_lane_0[1], on_lane_0[2], 0.0, 1.0});
        const auto on_lane_1 = to_carla(truth, 0.0, 10.0 * k, kLaneZ);
        waypoints.push_back({on_lane_1[0], on_lane_1[1], on_lane_1[2], 1.0, 0.0});
    }
    return waypoints;
}

// One light with one stop waypoint whose walk back and walk ahead are the given bin points.
spc::CarlaLightGeometry light_with_probes(const spc::CarlaTransform &transform,
                                          const std::vector<std::array<double, 2>> &backward_bin,
                                          const std::vector<std::array<double, 3>> &forward_bin_and_yaw_deg) {
    spc::CarlaStopWaypoint stop{};
    for (const auto &probe : backward_bin) {
        const auto carla = to_carla(transform, probe[0], probe[1], 0.0);
        stop.backward.push_back(std::array<double, 2>{carla[0], carla[1]});
    }
    stop.backward.push_back(std::nullopt);  // a step CARLA's walk could not take
    for (const auto &probe : forward_bin_and_yaw_deg) {
        const auto carla = to_carla(transform, probe[0], probe[1], 0.0);
        stop.forward.push_back(std::array<double, 3>{carla[0], carla[1], probe[2]});
    }
    spc::CarlaLightGeometry light;
    light.stop_waypoints.push_back(stop);
    return light;
}

}  // namespace

TEST_CASE(the_towns_offsets_are_the_references_and_town13_carries_its_height) {
    const std::pair<const char *, std::array<double, 2>> reference[] = {
        {"Town01", {-204.34, 148.75}}, {"Town02", {-93.70, 213.06}}, {"Town03", {-43.56, -4.60}},
        {"Town04", {-13.73, -10.49}},  {"Town05", {49.04, 0.95}},    {"Town06", {-150.93, 111.40}},
        {"Town10HD", {8.13, 32.98}},
    };
    for (const auto &[town, offset] : reference) {
        const auto transform = spc::carla_town_offset(town);
        REQUIRE(transform.has_value());
        CHECK_EQ(transform->tx, offset[0]);
        CHECK_EQ(transform->ty, offset[1]);
        CHECK_EQ(transform->tz, 0.0);
    }
    const auto town13 = spc::carla_town_offset("Town13");
    REQUIRE(town13.has_value());
    CHECK_EQ(town13->tx, -1100.98);
    CHECK_EQ(town13->ty, 2642.11);
    CHECK_EQ(town13->tz, -164.79);
    // the first waypoint of Town13's validation route 0 (CARLA x 6090.4, y 4311.7, z 164.9) lies in the bin
    // (x -7112 to 5963, y -3892 to 6054, lane heights -21 to 28)
    const auto [x, y] = town13->loc_to_bin(6090.4, 4311.7);
    CHECK_NEAR(x, 4989.42, 1e-9);
    CHECK_NEAR(y, -1669.59, 1e-9);
    CHECK_NEAR(town13->z_to_bin(164.9), 0.11, 1e-9);
    for (const char *town : {"Town07", "Town12", "Town15", "town13", ""}) CHECK(!spc::carla_town_offset(town).has_value());
    CHECK_EQ(spc::carla_town_bin_path("Town13", "experiments/carla_large_maps"),
             std::string("experiments/carla_large_maps/opendrive__Town13.bin"));
}

TEST_CASE(the_calibration_moves_the_offset_onto_carlas_lanes) {
    const spc::TownMap town = crossing_town();
    const spc::CarlaTransform truth{30.0, -12.0, 0.0};
    const auto waypoints = crossing_waypoints(truth);
    // the table's offset is 0.4 m and 0.3 m off: every waypoint lies that far beside its lane
    const auto calibration =
        spc::carla_calibrate_town_offset(waypoints, {truth.tx + 0.4, truth.ty - 0.3, 0.0}, town, "crossing.bin");
    if (!calibration) test::note(calibration.error());
    REQUIRE(calibration.has_value());
    CHECK_NEAR(calibration->tx, truth.tx, 1e-9);
    CHECK_NEAR(calibration->ty, truth.ty, 1e-9);
    CHECK_NEAR(calibration->z_offset, 0.0, 1e-12);
    CHECK_NEAR(calibration->residual_before_m, 0.35, 1e-9);  // half the waypoints 0.3 m off, half 0.4 m: the median
    CHECK_NEAR(calibration->residual_after_m, 0.0, 1e-9);
}

TEST_CASE(the_height_test_is_against_the_towns_tz) {
    const spc::TownMap town = crossing_town();
    struct Case {
        double table_tz;      // the town's tz before the calibration
        double true_tz;       // where the bin really lies: bin z = CARLA z + true_tz
        const char *refusal;  // nullptr: accepted with z_offset = true_tz
    };
    const Case cases[] = {
        // the reference's towns: tz 0, up to 5 m of height difference
        {0.0, 0.0, nullptr},
        {0.0, 3.0, nullptr},
        {0.0, -5.0, nullptr},
        {0.0, 5.5, "crossing.bin: bin lane height is 5.50 m off this CARLA map (limit 5 m)"},
        {0.0, -164.79, "crossing.bin: bin lane height is -164.79 m off this CARLA map (limit 5 m)"},
        // Town13: the bin's origin lies 164.79 m up in CARLA
        {-164.79, -164.79, nullptr},
        {-164.79, -165.2, nullptr},
        {-164.79, -160.0, nullptr},
        {-164.79, -158.0, "crossing.bin: bin lane height is 6.79 m off this CARLA map (limit 5 m)"},
        {-164.79, 0.0, "crossing.bin: bin lane height is 164.79 m off this CARLA map (limit 5 m)"},
    };
    for (const Case &c : cases) {
        const auto waypoints = crossing_waypoints({30.0, -12.0, c.true_tz});
        const auto calibration =
            spc::carla_calibrate_town_offset(waypoints, {30.0, -12.0, c.table_tz}, town, "crossing.bin");
        if (c.refusal == nullptr) {
            if (!calibration) test::note(calibration.error());
            REQUIRE(calibration.has_value());
            CHECK_NEAR(calibration->z_offset, c.true_tz, 1e-9);
            CHECK_NEAR(calibration->tx, 30.0, 1e-9);
            CHECK_NEAR(calibration->ty, -12.0, 1e-9);
        } else {
            REQUIRE(!calibration.has_value());
            CHECK_EQ(calibration.error(), std::string(c.refusal));
        }
    }
}

TEST_CASE(a_bin_of_other_lanes_and_a_bin_without_lanes_are_refused) {
    spc::TownMap town = crossing_town();
    // CARLA's lanes lie 5 m beside the bin's: no waypoint within the 2 m a match needs, so no shift, and the residual stays
    const spc::CarlaTransform truth{30.0, -12.0, 0.0};
    std::vector<spc::CarlaDrivingWaypoint> waypoints;
    for (int k = 2; k <= 9; ++k) {
        const auto beside = to_carla(truth, 10.0 * k, 5.0, kLaneZ);
        waypoints.push_back({beside[0], beside[1], beside[2], 0.0, 1.0});
    }
    const auto other_lanes = spc::carla_calibrate_town_offset(waypoints, truth, town, "crossing.bin");
    REQUIRE(!other_lanes.has_value());
    CHECK_EQ(other_lanes.error(), std::string("crossing.bin: bin lanes do not match this CARLA map (median lane residual "
                                              "5.00 m after offset calibration)"));
    town.roads[0].type = 21;
    town.roads[1].type = 15;
    const auto no_lanes = spc::carla_calibrate_town_offset(waypoints, truth, town, "edges.bin");
    REQUIRE(!no_lanes.has_value());
    CHECK_EQ(no_lanes.error(), std::string("edges.bin: the bin has no lanes"));
}

TEST_CASE(a_light_controls_the_element_of_the_lane_its_stop_waypoint_walks_onto) {
    const spc::TownMap town = crossing_town();
    const spc::CarlaTransform transform{30.0, -12.0, 0.0};
    const std::vector<spc::CarlaLightGeometry> lights = {
        // walking back: the nearest lane within 12 m that an element controls
        light_with_probes(transform, {{95.0, 0.5}}, {}),                 // on lane 0
        light_with_probes(transform, {{50.0, 30.0}}, {}),                // 30 m from lane 0, 50 m from lane 1
        light_with_probes(transform, {{95.0, 11.9}}, {}),                // just within 12 m of lane 0
        light_with_probes(transform, {{95.0, 12.1}}, {}),                // just beyond
        light_with_probes(transform, {{3.0, 4.0}}, {}),                  // both lanes near: lane 1 is nearer
        light_with_probes(transform, {{50.0, 30.0}, {4.0, 60.0}}, {}),   // the second step back finds lane 1
        // walking ahead (only when the walk back found nothing): within 3 m and along the lane (bin heading
        // = -yaw; lane 1 runs along +y, heading 90 degrees)
        light_with_probes(transform, {{50.0, 30.0}}, {{1.0, 60.0, -90.0}}),
        light_with_probes(transform, {{50.0, 30.0}}, {{1.0, 60.0, 90.0}}),    // against the lane
        light_with_probes(transform, {{50.0, 30.0}}, {{3.5, 60.0, -90.0}}),   // beyond 3 m
        light_with_probes(transform, {{50.0, 30.0}}, {{1.0, 60.0, -45.0}}),   // 45 degrees off: cosine 0.71
        light_with_probes(transform, {{50.0, 30.0}}, {{1.0, 60.0, -15.0}}),   // 75 degrees off: cosine 0.26
        spc::CarlaLightGeometry{},                                            // a light without stop waypoints
    };
    const std::vector<std::vector<int>> expected = {{0}, {}, {0}, {}, {1}, {1}, {1}, {}, {}, {1}, {}, {}};
    const auto mapping = spc::carla_map_lights_to_bin(lights, transform, town);
    REQUIRE(mapping.size() == expected.size());
    for (size_t light = 0; light < expected.size(); ++light) {
        if (mapping[light] != expected[light]) test::note(std::format("light {}", light));
        CHECK_EQ(mapping[light], expected[light]);
    }
    // a town without lanes maps nothing
    spc::TownMap edges = town;
    edges.roads[0].type = 21;
    edges.roads[1].type = 21;
    for (const auto &elements : spc::carla_map_lights_to_bin(lights, transform, edges)) CHECK(elements.empty());
}

namespace {

// A stop sign as the agent describes one (stop_sign_geometry, CARLA frame): its trigger centre on the lane point
// (x, y, z) of a lane running along lane_yaw_deg, plus `center_offset` (CARLA frame), with the extent and actor yaw
// CARLA reports.
spc::CarlaStopSignGeometry stop_sign(int64_t id, double x, double y, double z, double lane_yaw_deg,
                                     std::array<double, 3> extent, double actor_yaw_deg, double lane_width,
                                     std::array<double, 3> center_offset = {0.0, 0.0, 0.0}) {
    spc::CarlaStopSignGeometry sign;
    sign.id = id;
    sign.center = {x + center_offset[0], y + center_offset[1], z + center_offset[2]};
    sign.extent = extent;
    sign.yaw_deg = actor_yaw_deg;
    sign.lane = {x, y, z, lane_yaw_deg};
    sign.lane_width = lane_width;
    return sign;
}

constexpr double kLeaderboardTwoEgoHalfLengthM = 2.445;  // vehicle.lincoln.mkz_2020, 4.89 m
constexpr double kZoneHalfDepthM = 1.7;                  // STOP_SIGN_TRIGGER_HALF_DEPTH_M (test_sim_api.cpp)

}  // namespace

TEST_CASE(a_stop_sign_line_spans_its_lane_where_the_leaderboard_counts_the_stop) {
    // Town13's sign 1006 (job 15028's dump; run in all four passes of routes 7 and 17 in job 14998): CARLA reports its
    // lane-aligned trigger box (1.5 m along, 0.69 across) as (0.107, 1.637) along the world's axes on a lane at 249
    // degrees, and the agent sends the actor's yaw. The reference's line is 0.214 m long.
    const spc::CarlaTransform transform{30.0, -12.0, 1.5};
    const spc::CarlaStopSignGeometry sign = stop_sign(3, 100.0, 40.0, 2.0, 249.0, {0.107, 1.637, 1.0}, -21.4, 2.75);
    const spc::CarlaStopSignLines reference = spc::carla_stop_sign_lines({sign}, transform);
    REQUIRE(reference.lines.size() == 6);
    CHECK_NEAR(std::hypot(reference.lines[3] - reference.lines[0], reference.lines[4] - reference.lines[1]), 0.214,
               5e-5);

    const auto lane_lines =
        spc::carla_stop_sign_lane_lines({sign}, transform, kLeaderboardTwoEgoHalfLengthM, kZoneHalfDepthM);
    REQUIRE(lane_lines.has_value());
    REQUIRE(lane_lines->lines.size() == 6 && lane_lines->headings.size() == 1);
    const std::vector<float> &line = lane_lines->lines;
    CHECK_NEAR(std::hypot(line[3] - line[0], line[4] - line[1]), 2.75, 5e-5);  // the lane's width
    CHECK_EQ(line[2], 3.5f);                                                     // the lane's height in the bin
    CHECK_EQ(line[5], 3.5f);
    CHECK_EQ(lane_lines->headings[0], static_cast<float>(spc::CarlaTransform::yaw_to_bin(249.0)));
    CHECK_EQ(lane_lines->headings[0], reference.headings[0]);
    // the line's middle: 0.295 m (1.7 + 2.445 - 4 + 0.15) ahead of the lane point along the bin heading, on the lane
    const double heading = lane_lines->headings[0];
    const auto lane_point = transform.loc_to_bin(100.0, 40.0);
    const double mid_x = 0.5 * (line[0] + line[3]) - lane_point.first;
    const double mid_y = 0.5 * (line[1] + line[4]) - lane_point.second;
    const double shift_m = 1.7 + 2.445 - 4.0 + 0.15;
    CHECK_NEAR(spc::carla_stop_sign_lane_line_shift_m(sign, kLeaderboardTwoEgoHalfLengthM, kZoneHalfDepthM), shift_m,
               1e-12);
    CHECK_NEAR(mid_x * std::cos(heading) + mid_y * std::sin(heading), shift_m, 1e-4);
    CHECK_NEAR(-mid_x * std::sin(heading) + mid_y * std::cos(heading), 0.0, 1e-4);
    // across the heading, the ends in the reference's order: the first end on the left of the travel direction
    const double line_dx = line[3] - line[0], line_dy = line[4] - line[1];
    CHECK_NEAR(line_dx * std::cos(heading) + line_dy * std::sin(heading), 0.0, 1e-4);
    const double ref_dx = reference.lines[3] - reference.lines[0], ref_dy = reference.lines[4] - reference.lines[1];
    CHECK(line_dx * ref_dx + line_dy * ref_dy > 0.0);
    // the earliest standstill the shadow env counts (the ego's box just reaching the zone, its centre 1.7 m + its half
    // length before the line) is 3.85 m before the lane point: 0.15 m inside RunningStopTest's 4 m
    CHECK_NEAR(shift_m - kZoneHalfDepthM - kLeaderboardTwoEgoHalfLengthM, -3.85, 1e-12);
}

TEST_CASE(a_stop_sign_lines_shift_reaches_back_to_the_leaderboards_4_m_around_the_trigger_centre) {
    // the 4 m are 3D, so a trigger centre off its lane point (Town07, Town10HD and 5 of Town05's signs: 1.5 to 1.7 m
    // below it) leaves less of them along the lane, and the line moves further
    const auto shift = [](const spc::CarlaStopSignGeometry &sign, double half_length) {
        return spc::carla_stop_sign_lane_line_shift_m(sign, half_length, kZoneHalfDepthM);
    };
    const double half = kLeaderboardTwoEgoHalfLengthM;
    CHECK_NEAR(shift(stop_sign(1, 0.0, 0.0, 0.0, 0.0, {1.7, 1.7, 0.86}, 0.0, 3.5, {0.0, 0.0, -1.5}), half),
               1.7 + half - std::sqrt(16.0 - 2.25) + 0.15, 1e-12);
    CHECK_NEAR(shift(stop_sign(1, 0.0, 0.0, 0.0, 90.0, {1.7, 1.7, 0.86}, 0.0, 3.5, {3.0, 0.0, 0.0}), half),
               1.7 + half - std::sqrt(7.0) + 0.15, 1e-12);
    // a centre 4 m or more from its lane point: the leaderboard counts no stop on the lane; the line moves the
    // whole earliest standstill past the lane point
    CHECK_NEAR(shift(stop_sign(1, 0.0, 0.0, 0.0, 0.0, {1.7, 1.7, 0.86}, 0.0, 3.5, {0.0, 5.0, 0.0}), half),
               1.7 + half + 0.15, 1e-12);
    // a car short enough to stand within the 4 m wherever the shadow env counts it: the line stays at the lane point
    CHECK_EQ(shift(stop_sign(1, 0.0, 0.0, 0.0, 0.0, {1.7, 1.7, 0.86}, 0.0, 3.5), 1.0), 0.0);
    // the line is centred on the lane point whatever the trigger centre's offset across the lane
    const spc::CarlaTransform transform{0.0, 0.0, 0.0};
    const spc::CarlaStopSignGeometry beside = stop_sign(2, 10.0, 5.0, 0.0, 0.0, {1.7, 1.7, 0.86}, 0.0, 3.5,
                                                        {0.0, 1.0, 0.0});
    const auto lines = spc::carla_stop_sign_lane_lines({beside}, transform, half, kZoneHalfDepthM);
    REQUIRE(lines.has_value());
    const double beside_shift = shift(beside, half);
    CHECK_NEAR(0.5 * (lines->lines[0] + lines->lines[3]), 10.0 + beside_shift, 1e-5);  // bin x = CARLA x
    CHECK_NEAR(0.5 * (lines->lines[1] + lines->lines[4]), -5.0, 1e-5);                 // bin y = -CARLA y
}

TEST_CASE(stop_sign_lines_across_the_lane_need_the_lanes_width) {
    const spc::CarlaTransform transform{0.0, 0.0, 0.0};
    const spc::CarlaStopSignGeometry sent = stop_sign(5, 10.0, 0.0, 0.0, 0.0, {1.5, 0.7, 1.0}, 90.0, 2.75);
    spc::CarlaStopSignGeometry without = sent;
    without.id = 7;
    without.lane_width = 0.0;  // an agent from before the setting sends none
    const auto refused =
        spc::carla_stop_sign_lane_lines({sent, without}, transform, kLeaderboardTwoEgoHalfLengthM, kZoneHalfDepthM);
    REQUIRE(!refused.has_value());
    CHECK_EQ(refused.error(), std::string("stop sign 7: the route message gives no lane width (an agent from before "
                                          "2026-12-11), which COSIM_STOP_SIGN_LANE_LINES=1 needs"));
    without.lane_width = std::nan("");
    CHECK(!spc::carla_stop_sign_lane_lines({without}, transform, kLeaderboardTwoEgoHalfLengthM, kZoneHalfDepthM)
               .has_value());
    CHECK(!spc::carla_stop_sign_lane_lines({sent}, transform, 0.0, kZoneHalfDepthM).has_value());
    CHECK(!spc::carla_stop_sign_lane_lines({sent}, transform, kLeaderboardTwoEgoHalfLengthM, 0.0).has_value());
    // no sign, no line; the reference's lines do not read the width
    const auto none = spc::carla_stop_sign_lane_lines({}, transform, kLeaderboardTwoEgoHalfLengthM, kZoneHalfDepthM);
    REQUIRE(none.has_value());
    CHECK(none->lines.empty() && none->headings.empty());
    CHECK_EQ(spc::carla_stop_sign_lines({sent}, transform).lines, spc::carla_stop_sign_lines({without}, transform).lines);
}
