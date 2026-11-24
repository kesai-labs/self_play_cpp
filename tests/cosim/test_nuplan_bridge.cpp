// The nuPlan planner's numeric readback (src/cosim/nuplan_bridge.hpp): the reference's own tests (PufferDrive
// eval/tests/unit_tests/test_nuplan_bridge_light_matching.py, test_nuplan_partner_slots.py,
// test_nuplan_bridge_partner_sizes.py, ported) plus the light states, the bin geometry, the origin cache and the
// registration. The planner goldens (test_nuplan_planner) check all of it again on real scenarios against the
// reference's bits.
#include "cosim/cosim_numeric.hpp"
#include "cosim/nuplan_bridge.hpp"
#include "tests/harness/test_harness.hpp"

#include <cmath>
#include <filesystem>
#include <format>
#include <fstream>
#include <numbers>
#include <string>
#include <vector>

#ifndef SPC_TEST_OUTPUT_DIR
#error "SPC_TEST_OUTPUT_DIR must name a scratch folder for this test"
#endif

namespace {

namespace fs = std::filesystem;

constexpr double kSouth = -std::numbers::pi / 2;

// test_nuplan_bridge_light_matching.py STOP_LINES, HEADINGS, TYPES
spc::NuplanBinGeometry matching_geometry() {
    spc::NuplanBinGeometry geometry;
    geometry.stop_lines = {
        {0.0, -1.0, 25.0, -1.0},  // 25 m line across a seven-lane southbound approach (y = -1), midpoint at x = 12.5
        {-5.0, 8.0, 1.0, 8.0},    // 6 m oncoming stop line 8 m away
        {-5.0, -3.0, -5.0, 3.0},  // cross-street light 5 m away
        {-1.0, 0.0, 3.0, 0.0},    // stop sign on top of the entry
    };
    geometry.stop_line_headings = {kSouth, std::numbers::pi / 2, 0.0, kSouth};
    geometry.traffic_types = {spc::kNuplanTrafficTypeLight, spc::kNuplanTrafficTypeLight, spc::kNuplanTrafficTypeLight, 2};
    for (const auto &line : geometry.stop_lines) {
        geometry.stop_line_centers.push_back({0.5 * (line[0] + line[2]), 0.5 * (line[1] + line[3])});
    }
    return geometry;
}

spc::NuplanConnectorMap match(const std::vector<spc::NuplanConnectorEntry> &entries,
                              double max_dist_m = spc::kNuplanLightMatchMaxDistM) {
    return spc::nuplan_match_connectors_to_stop_lines(entries, {}, matching_geometry(), max_dist_m);
}

void write_file(const fs::path &path, const std::string &text) {
    fs::create_directories(path.parent_path());
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    file << text;
}

fs::path scratch(const std::string &name) {
    const fs::path folder = fs::path(SPC_TEST_OUTPUT_DIR) / name;
    fs::remove_all(folder);
    fs::create_directories(folder);
    return folder;
}

}  // namespace

TEST_CASE(the_outer_lane_matches_the_wide_stop_line_by_segment_distance) {
    const auto mapping = match({{"outer", 1.5, 0.0, kSouth}, {"middle", 12.5, 0.0, kSouth}});
    CHECK_EQ(mapping.size(), size_t{2});
    CHECK_EQ(mapping.at("outer"), 0);
    CHECK_EQ(mapping.at("middle"), 0);
}

TEST_CASE(oncoming_cross_street_and_stop_sign_elements_are_never_candidates) {
    const auto near = match({{"c", -2.0, 4.0, kSouth}});  // elements 1 (oncoming) and 2 (cross) are nearer
    CHECK_EQ(near.size(), size_t{1});
    CHECK_EQ(near.at("c"), 0);
    CHECK(match({{"far", -2.0, 40.0, kSouth}}).empty());
}

TEST_CASE(a_skewed_stop_line_is_kept_within_the_heading_tolerance) {
    CHECK_EQ(match({{"c", 1.5, 0.0, kSouth - spc::py::radians(60.0)}}).size(), size_t{1});
    CHECK(match({{"c", 1.5, 0.0, kSouth - spc::py::radians(80.0)}}).empty());
}

TEST_CASE(the_maximum_distance_and_an_empty_map) {
    CHECK_EQ(match({{"c", 1.5, 14.0, kSouth}}).size(), size_t{1});
    CHECK(match({{"c", 1.5, 17.0, kSouth}}).empty());
    CHECK_EQ(match({{"c", 1.5, 17.0, kSouth}}, 19.0).size(), size_t{1});
    CHECK(spc::nuplan_match_connectors_to_stop_lines({{"c", 0.0, 0.0, 0.0}}, {}, spc::NuplanBinGeometry{}).empty());
}

TEST_CASE(the_point_to_segment_distance_clamps_to_the_endpoints) {
    const std::array<double, 4> segment{0.0, 0.0, 10.0, 0.0};
    CHECK_NEAR(spc::nuplan_point_to_segment_distance(5.0, 3.0, segment), 3.0, 1e-12);
    CHECK_NEAR(spc::nuplan_point_to_segment_distance(-4.0, 3.0, segment), 5.0, 1e-12);
    CHECK_NEAR(spc::nuplan_point_to_segment_distance(14.0, 3.0, segment), 5.0, 1e-12);
}

TEST_CASE(the_transform_moves_entries_into_the_bin_frame_before_matching) {
    const spc::NuplanTransform transform{1000.0, -2000.0};
    const auto mapping = spc::nuplan_match_connectors_to_stop_lines({{"c", 1001.5, -2000.0, kSouth}}, transform,
                                                                    matching_geometry());
    CHECK_EQ(mapping.size(), size_t{1});
    const auto [bx, by] = transform.loc_to_bin(1001.5, -2000.0);
    CHECK_EQ(bx, 1.5);
    CHECK_EQ(by, 0.0);
    CHECK_EQ(transform.bin_to_loc(bx, by).first, 1001.5);
}

TEST_CASE(partners_keep_the_devkit_order_until_the_slots_run_out) {
    const std::vector<float> x{30.0f, 5.0f, 20.0f}, y{0.0f, 0.0f, 0.0f};
    CHECK_EQ(spc::nuplan_nearest_partner_slots(x, y, 0.0, 0.0, 3), (std::vector<int>{0, 1, 2}));
    CHECK_EQ(spc::nuplan_nearest_partner_slots(x, y, 0.0, 0.0, 2), (std::vector<int>{1, 2}));
    // equal distances keep their order (a stable sort)
    const std::vector<float> tie_x{-3.0f, 3.0f, 1.0f}, tie_y{0.0f, 0.0f, 0.0f};
    CHECK_EQ(spc::nuplan_nearest_partner_slots(tie_x, tie_y, 0.0, 0.0, 2), (std::vector<int>{2, 0}));
}

TEST_CASE(the_pad_grows_pedestrian_and_bicycle_boxes_only_in_float32) {
    spc::NuplanPartnerRows rows;
    rows.type = {1, 2, 3, 2};  // vehicle, pedestrian, bicycle, pedestrian
    rows.length = {4.5f, 0.5f, 1.7f, 0.9f};
    rows.width = {1.9f, 0.6f, 0.5f, 0.7f};
    rows.x.assign(4, 0.0f);
    spc::nuplan_pad_vru_partner_sizes(rows, 0.8);
    CHECK_EQ(rows.length, (std::vector<float>{4.5f, 0.5f + 0.8f, 1.7f + 0.8f, 0.9f + 0.8f}));
    CHECK_EQ(rows.width, (std::vector<float>{1.9f, 0.6f + 0.8f, 0.5f + 0.8f, 0.7f + 0.8f}));
}

TEST_CASE(tracked_objects_become_float32_rows_in_the_bin_frame) {
    const spc::NuplanTrackedObject car{.token = "a", .type_name = "VEHICLE", .x = 664123.25, .y = 3997456.5,
                                       .heading = 1.25, .vx = 3.0, .vy = -0.5, .speed_mps = 0.0, .length = 4.6,
                                       .width = 2.0, .kept = true};
    const spc::NuplanTrackedObject cone{.token = "b", .type_name = "TRAFFIC_CONE", .x = 664100.0, .y = 3997400.0,
                                        .length = 0.5, .width = 0.5, .kept = true};
    const spc::NuplanTransform transform{664000.0, 3997000.0};
    const auto rows = spc::nuplan_partner_rows({&car, &cone}, transform);
    REQUIRE(rows.size() == 2);
    CHECK_EQ(rows.x[0], 123.25f);
    CHECK_EQ(rows.y[0], 456.5f);
    CHECK_EQ(rows.heading[0], 1.25f);
    CHECK_EQ(rows.vx[0], 3.0f);
    CHECK_EQ(rows.type, (std::vector<int32_t>{1, 1}));  // types other than pedestrian and bicycle are vehicles
    CHECK_EQ(rows.length[1], 0.5f);
    CHECK_EQ(spc::nuplan_agent_type("PEDESTRIAN"), 2);
    CHECK_EQ(spc::nuplan_agent_type("BICYCLE"), 3);
}

TEST_CASE(route_lights_take_their_connectors_state_others_the_most_restrictive) {
    // connectors a, b share element 0 (a on the route); c, d share element 1; e maps to 2; f is unmapped
    const spc::NuplanConnectorMap connectors{{"a", 0}, {"b", 0}, {"c", 1}, {"d", 1}, {"e", 2}};
    const std::vector<spc::NuplanLightStatus> statuses{
        {"b", spc::kNuplanLightStateRed},   {"a", spc::kNuplanLightStateGreen}, {"c", spc::kNuplanLightStateGreen},
        {"d", spc::kNuplanLightStateYellow}, {"f", spc::kNuplanLightStateRed},
    };
    const auto states = spc::nuplan_traffic_light_states(statuses, connectors, 4, {"a", "x"});
    CHECK_EQ(states, (std::vector<int32_t>{spc::kNuplanLightStateGreen, spc::kNuplanLightStateYellow,
                                           spc::kNuplanLightStateGreen, spc::kNuplanLightStateGreen}));
    // two route connectors on one element: the last one reported
    const auto last = spc::nuplan_traffic_light_states(
        {{"a", spc::kNuplanLightStateRed}, {"b", spc::kNuplanLightStateYellow}}, connectors, 3, {"a", "b"});
    CHECK_EQ(last[0], spc::kNuplanLightStateYellow);
    CHECK_EQ(*spc::nuplan_light_state_from_name("UNKNOWN"), spc::kNuplanLightStateGreen);
    CHECK_EQ(*spc::nuplan_light_state_from_name("RED"), spc::kNuplanLightStateRed);
    CHECK(!spc::nuplan_light_state_from_name("BLINKING"));
}

TEST_CASE(the_bin_geometry_and_lane_points_are_the_files_values_in_float64) {
    spc::TownMap map;
    map.roads.push_back({.id = 0, .type = 1, .x = {0.0f, 1.0f, 2.0f}, .y = {0.5f, 0.5f, 0.5f}, .z = {}});
    map.roads.push_back({.id = 1, .type = 15, .x = {9.0f}, .y = {9.0f}, .z = {}});  // an edge: not a lane
    map.traffic.push_back({.type = 1, .stop_line = {1.0f, 2.0f, 0.0f, 3.0f, 4.0f, 0.0f}, .heading = 0.25f,
                           .controlled_lanes = {}});
    const auto geometry = spc::nuplan_bin_geometry(map);
    REQUIRE(geometry.num_traffic() == 1);
    CHECK_EQ(geometry.stop_lines[0], (std::array<double, 4>{1.0, 2.0, 3.0, 4.0}));
    CHECK_EQ(geometry.stop_line_centers[0], (std::array<double, 2>{2.0, 3.0}));
    CHECK_EQ(geometry.stop_line_headings[0], 0.25);
    const auto lane_points = spc::nuplan_bin_lane_points(map);
    REQUIRE(lane_points.has_value());
    CHECK_EQ(lane_points->size(), size_t{3});
    // subsampled as numpy's linspace(0, n - 1, k).astype(int)
    const auto two = spc::nuplan_bin_lane_points(map, 2);
    REQUIRE(two.has_value());
    CHECK_EQ((*two)[1], (std::array<double, 2>{2.0, 0.5}));
    spc::TownMap no_lanes;
    no_lanes.roads.push_back({.id = 0, .type = 15, .x = {0.0f}, .y = {0.0f}, .z = {}});
    CHECK(!spc::nuplan_bin_lane_points(no_lanes));
}

TEST_CASE(the_cached_origin_is_used_only_for_the_same_bin) {
    const fs::path folder = scratch("origin_cache");
    const fs::path bin = folder / "bins" / "nuplan__city.bin";
    write_file(bin, "not a real bin");
    const std::string cache_dir = (folder / "cache").string();
    auto fingerprint = spc::nuplan_bin_fingerprint(bin.string());
    REQUIRE(fingerprint.has_value());
    CHECK_EQ(spc::nuplan_origin_sidecar_path(bin.string()), (folder / "bins" / "nuplan__city.origin.json").string());

    auto none = spc::nuplan_cached_origin(bin.string(), cache_dir);
    REQUIRE(none.has_value());
    CHECK(!none->has_value());
    // in the cache folder, with this bin's fingerprint
    write_file(fs::path(cache_dir) / "nuplan__city.origin.json",
               std::format(R"({{"origin": [664000.5, 3997000.25], "residual_m": 0.01, "source": "{}"}})", *fingerprint));
    auto cached = spc::nuplan_cached_origin(bin.string(), cache_dir);
    REQUIRE(cached.has_value() && cached->has_value());
    CHECK_EQ((*cached)->ox, 664000.5);
    CHECK_EQ((*cached)->oy, 3997000.25);
    // next to the bin it wins, even when it is stale (the reference then registers again)
    write_file(spc::nuplan_origin_sidecar_path(bin.string()), R"({"origin": [1.0, 2.0], "source": "0-0"})");
    auto stale = spc::nuplan_cached_origin(bin.string(), cache_dir);
    REQUIRE(stale.has_value());
    CHECK(!stale->has_value());
    // without a source (written before fingerprints existed) it is trusted; integers are numbers too
    write_file(spc::nuplan_origin_sidecar_path(bin.string()), R"({"origin": [7, 8.5]})");
    auto trusted = spc::nuplan_cached_origin(bin.string(), cache_dir);
    REQUIRE(trusted.has_value() && trusted->has_value());
    CHECK_EQ((*trusted)->ox, 7.0);
    CHECK_EQ((*trusted)->oy, 8.5);
}

TEST_CASE(the_registration_finds_the_translation_and_writes_the_sidecar) {
    // the bin: lanes along curves and a grid of stop lines; nuPlan: the same curves, densely sampled, shifted by the
    // origin, and the stop polygons' centroids shifted likewise (a few of them missing, two extra)
    const std::array<double, 2> origin{664123.75, 3997456.125};
    spc::TownMap map;
    std::vector<std::array<double, 2>> baseline;
    for (int lane = 0; lane < 12; ++lane) {
        spc::TownRoad road{.id = lane, .type = 1, .x = {}, .y = {}, .z = {}};
        for (int i = 0; i <= 200; ++i) {
            const double s = i * 1.0, offset = lane * 7.0;
            road.x.push_back(static_cast<float>(s + offset));
            road.y.push_back(static_cast<float>(offset + 5.0 * std::sin(0.05 * s + lane)));
        }
        for (size_t i = 0; i < road.x.size(); ++i) {
            baseline.push_back({static_cast<double>(road.x[i]) + origin[0], static_cast<double>(road.y[i]) + origin[1]});
        }
        map.roads.push_back(road);
    }
    std::vector<std::array<double, 2>> stop_centroids;
    for (int k = 0; k < 20; ++k) {
        const float x = static_cast<float>(10.0 * k + 3.0), y = static_cast<float>(4.0 * (k % 5));
        map.traffic.push_back({.type = 1, .stop_line = {x - 1.0f, y, 0.0f, x + 1.0f, y, 0.0f}, .heading = 0.0f,
                               .controlled_lanes = {}});
        if (k % 7 != 3) stop_centroids.push_back({static_cast<double>(x) + origin[0], static_cast<double>(y) + origin[1]});
    }
    stop_centroids.push_back({origin[0] + 500.0, origin[1] - 300.0});
    stop_centroids.push_back({origin[0] - 250.0, origin[1] + 80.0});
    const auto geometry = spc::nuplan_bin_geometry(map);

    const auto vote = spc::nuplan_coarse_translation_vote(geometry.stop_line_centers, stop_centroids);
    REQUIRE(vote.has_value());
    CHECK_NEAR((*vote)[0], origin[0], 2.5);
    CHECK_NEAR((*vote)[1], origin[1], 2.5);

    // the ICP alone, with the reference's bits (its fit_translation on these points, Python 3.9 of the carl_nuplan
    // env): from 2.5 m off it settles one point spacing along the lanes, as point-to-point ICP does (the coarse
    // vote's start avoids that); from 0.5 m off the correspondences are exact and so is the translation
    const auto lane_points = spc::nuplan_bin_lane_points(map);
    REQUIRE(lane_points.has_value());
    const auto slid = spc::nuplan_fit_translation(*lane_points, baseline,
                                                  std::array<double, 2>{origin[0] + 1.5, origin[1] - 2.0});
    REQUIRE(slid.has_value());
    CHECK_EQ(slid->translation[0], 0x1.444797db22d0ep+19);
    CHECK_EQ(slid->translation[1], 0x1.e7f880fdf3ff8p+21);
    CHECK_EQ(slid->median_residual_m, 0x1.68f61f1b6715dp-3);
    const auto fit = spc::nuplan_fit_translation(*lane_points, baseline,
                                                 std::array<double, 2>{origin[0] + 0.3, origin[1] - 0.4});
    REQUIRE(fit.has_value());
    CHECK_EQ(fit->translation[0], origin[0]);
    CHECK_EQ(fit->translation[1], origin[1]);
    CHECK_EQ(fit->median_residual_m, 0.0);

    const fs::path folder = scratch("registration");
    const fs::path bin = folder / "bins" / "nuplan__synthetic.bin";
    write_file(bin, "bin bytes");
    const std::string cache_dir = (folder / "cache").string();
    auto registered = spc::nuplan_register_origin(bin.string(), cache_dir, map, geometry, stop_centroids, baseline);
    REQUIRE(registered.has_value());
    CHECK_NEAR(registered->ox, origin[0], 1e-6);
    CHECK_NEAR(registered->oy, origin[1], 1e-6);
    // the sidecar next to the bin now names this bin
    auto cached = spc::nuplan_cached_origin(bin.string(), cache_dir);
    REQUIRE(cached.has_value() && cached->has_value());
    CHECK_EQ((*cached)->ox, registered->ox);
    CHECK_EQ((*cached)->oy, registered->oy);

    // a map whose lanes are not the bin's (points on a 25 m grid: every fit leaves metres) is refused
    std::vector<std::array<double, 2>> elsewhere;
    for (int i = -10; i < 30; ++i) {
        for (int j = -10; j < 30; ++j) elsewhere.push_back({origin[0] + 25.0 * i, origin[1] + 25.0 * j});
    }
    CHECK(!spc::nuplan_register_origin(bin.string(), cache_dir, map, geometry, stop_centroids, elsewhere));
    CHECK(!spc::nuplan_coarse_translation_vote({{0.0, 0.0}}, stop_centroids));
    CHECK(!spc::nuplan_fit_translation({{0.0, 0.0}}, baseline, std::nullopt));
}
