// The lane-segment grid of the CARLA co-sim's route start (src/cosim/cosim_segment_grid.hpp): every query through
// the grid must give what the reference's scan over all segments gives, the same segment and the same float64 bits,
// on the towns' maps and on made-up segments with exact ties, points on cell borders, points far outside, cells of
// several sizes and the inputs for which there is no grid.
#include "cosim/cosim_segment_grid.hpp"
#include "cosim/cosim_town.hpp"
#include "tests/harness/test_harness.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <format>
#include <limits>
#include <string>
#include <vector>

namespace {

using spc::LaneSegment;
using spc::NearestSegment;
using spc::SegmentGrid;

// splitmix64: the same numbers on every platform
struct Random {
    uint64_t state;
    uint64_t next() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    double uniform(double low, double high) {
        return low + (high - low) * (static_cast<double>(next() >> 11) * 0x1.0p-53);
    }
    // a float32 value, as a bin's coordinates are
    double coordinate(double low, double high) { return static_cast<double>(static_cast<float>(uniform(low, high))); }
};

// A town's lane segments as cosim_bridge.cpp builds them: the lanes' (types 0..9) consecutive points.
std::vector<LaneSegment> town_segments(const std::string &town) {
    auto map = spc::town_map_read(std::format("maps/carla/opendrive__{}.bin", town));
    if (!map) test::note(map.error());
    REQUIRE(map.has_value());
    std::vector<LaneSegment> segments;
    for (const spc::TownRoad &road : map->roads) {
        if (road.type < 0 || road.type > 9) continue;
        for (size_t k = 0; k + 1 < road.x.size(); ++k) {
            segments.push_back(spc::lane_segment(road.x[k], road.y[k], road.x[k + 1], road.y[k + 1]));
        }
    }
    return segments;
}

bool same_bits(const NearestSegment &a, const NearestSegment &b) {
    return a.index == b.index && std::memcmp(&a.foot, &b.foot, sizeof a.foot) == 0;
}

// The segments a scan keeps for a radius: all with distance <= radius_m, ascending.
std::vector<uint32_t> within_by_scan(const std::vector<LaneSegment> &segments, double x, double y, double radius_m) {
    std::vector<uint32_t> kept;
    for (size_t s = 0; s < segments.size(); ++s) {
        if (spc::segment_foot(segments[s], x, y).dist <= radius_m) kept.push_back(static_cast<uint32_t>(s));
    }
    return kept;
}
std::vector<uint32_t> within_by_grid(const std::vector<LaneSegment> &segments, const SegmentGrid &grid, double x,
                                     double y, double radius_m, size_t *candidates = nullptr) {
    std::vector<uint32_t> near, kept;
    spc::segments_near(grid, segments.size(), x, y, radius_m, near);
    if (candidates != nullptr) *candidates += near.size();
    bool ascending = true;  // and without repeats
    for (size_t k = 0; k + 1 < near.size(); ++k) ascending = ascending && near[k] < near[k + 1];
    CHECK(ascending);
    for (const uint32_t s : near) {
        if (spc::segment_foot(segments[s], x, y).dist <= radius_m) kept.push_back(s);
    }
    return kept;
}

struct Point {
    double x, y;
};

// Compares both queries at every point; returns how many points differed (the first few are noted).
int count_differences(const std::vector<LaneSegment> &segments, const SegmentGrid &grid,
                      const std::vector<Point> &points, const std::vector<double> &radii) {
    int differences = 0;
    for (const Point &point : points) {
        const NearestSegment by_scan = spc::nearest_segment_scan(segments, point.x, point.y);
        const NearestSegment by_grid = spc::nearest_segment(segments, grid, point.x, point.y);
        bool same = same_bits(by_scan, by_grid);
        for (const double radius : radii) {
            same = same && within_by_scan(segments, point.x, point.y, radius)
                               == within_by_grid(segments, grid, point.x, point.y, radius);
        }
        if (!same && ++differences <= 5) {
            test::note(std::format("point ({}, {}): scan segment {} at {}, grid segment {} at {}", point.x, point.y,
                                   by_scan.index, by_scan.foot.dist, by_grid.index, by_grid.foot.dist));
        }
    }
    return differences;
}

// Made-up lanes with what makes the search hard: chains that share end points, exact copies of earlier segments
// (ties), segments of length zero, one 5 km diagonal.
std::vector<LaneSegment> made_up_segments(Random &random, int chains) {
    std::vector<LaneSegment> segments;
    for (int chain = 0; chain < chains; ++chain) {
        double x = random.coordinate(-400.0, 400.0), y = random.coordinate(-300.0, 300.0);
        const int links = 1 + static_cast<int>(random.next() % 12);
        for (int link = 0; link < links; ++link) {
            const double length = random.next() % 9 == 0 ? 0.0 : random.uniform(0.2, 45.0);
            const double direction = random.uniform(0.0, 6.283185307179586);
            const double next_x = static_cast<double>(static_cast<float>(x + length * std::cos(direction)));
            const double next_y = static_cast<double>(static_cast<float>(y + length * std::sin(direction)));
            segments.push_back(spc::lane_segment(x, y, next_x, next_y));
            x = next_x, y = next_y;
        }
        if (chain % 5 == 4) segments.push_back(segments[random.next() % segments.size()]);  // an exact copy: a tie
    }
    segments.push_back(spc::lane_segment(-2500.0, -1500.0, 2000.0, 700.0));
    return segments;
}

std::vector<Point> made_up_points(Random &random, const std::vector<LaneSegment> &segments, const SegmentGrid &grid) {
    std::vector<Point> points;
    for (int k = 0; k < 400; ++k) points.push_back({random.uniform(-450.0, 450.0), random.uniform(-350.0, 350.0)});
    for (int k = 0; k < 150; ++k) {  // on segment end points and beside them: distance zero, shared by neighbours
        const LaneSegment &segment = segments[random.next() % segments.size()];
        points.push_back({segment.sx, segment.sy});
        points.push_back({segment.ex + random.uniform(-0.5, 0.5), segment.ey + random.uniform(-0.5, 0.5)});
        points.push_back({0.5 * (segment.sx + segment.ex), 0.5 * (segment.sy + segment.ey)});
    }
    if (grid.cols > 0) {  // on the cells' borders and corners, inside the grid and outside of it
        for (int k = 0; k < 120; ++k) {
            const int column = static_cast<int>(random.next() % static_cast<uint64_t>(grid.cols + 6)) - 3;
            const int row = static_cast<int>(random.next() % static_cast<uint64_t>(grid.rows + 6)) - 3;
            points.push_back({grid.origin_x + column * grid.cell_m, grid.origin_y + row * grid.cell_m});
            points.push_back({grid.origin_x + column * grid.cell_m, random.uniform(-350.0, 350.0)});
        }
    }
    for (int k = 0; k < 40; ++k) points.push_back({random.uniform(-9000.0, 9000.0), random.uniform(-9000.0, 9000.0)});
    points.push_back({-2500.0, -1500.0});
    points.push_back({123456.0, -98765.0});
    return points;
}

}  // namespace

TEST_CASE(the_grid_finds_the_scans_segments_on_every_town) {
    for (const char *town : {"Town01", "Town02", "Town03", "Town04", "Town05", "Town06", "Town07", "Town10HD"}) {
        const std::vector<LaneSegment> segments = town_segments(town);
        REQUIRE(segments.size() > 100);
        const SegmentGrid grid = spc::segment_grid_build(segments);
        CHECK(grid.cols > 1);
        CHECK_EQ(grid.cell_m, spc::kSegmentGridCellM);
        Random random{0x13 + segments.size()};
        std::vector<Point> points;
        // where the calibration asks: on the lanes and up to some metres off them (a town offset before its
        // calibration), and where it never should: anywhere in and around the town
        const size_t stride = segments.size() / 600 + 1;
        for (size_t s = 0; s < segments.size(); s += stride) {
            points.push_back({segments[s].sx, segments[s].sy});
            points.push_back({segments[s].sx + random.uniform(-2.0, 2.0), segments[s].sy + random.uniform(-2.0, 2.0)});
            points.push_back({segments[s].ex + random.uniform(-25.0, 25.0), segments[s].ey + random.uniform(-25.0, 25.0)});
        }
        const double width = grid.cols * grid.cell_m, height = grid.rows * grid.cell_m;
        for (int k = 0; k < 300; ++k) {
            points.push_back({grid.origin_x + random.uniform(-0.5, 1.5) * width,
                              grid.origin_y + random.uniform(-0.5, 1.5) * height});
        }
        points.push_back({grid.origin_x - 40000.0, grid.origin_y + 70000.0});
        // the light mapping's radii (12 m behind the stop line, 3 m ahead of it) and a wide one
        const int differences = count_differences(segments, grid, points, {3.0, 12.0, 150.0});
        if (differences != 0) test::note(std::format("{}: {} of {} points differ", town, differences, points.size()));
        CHECK_EQ(differences, 0);
    }
}

TEST_CASE(the_grid_spares_most_of_a_towns_segments) {
    // what it is for: a query reads a few cells, not the town (Town13: 127,700 segments at every waypoint)
    const std::vector<LaneSegment> segments = town_segments("Town04");
    const SegmentGrid grid = spc::segment_grid_build(segments);
    size_t candidates = 0, queries = 0;
    for (size_t s = 0; s < segments.size(); s += 50) {
        within_by_grid(segments, grid, segments[s].sx, segments[s].sy, 12.0, &candidates);
        ++queries;
    }
    CHECK(candidates < queries * segments.size() / 10);
    // a cell lists the segments that touch it and no others: the whole grid holds a few entries per segment
    CHECK(grid.cell_segments.size() < 6 * segments.size());
    CHECK_EQ(grid.cell_first.size(), static_cast<size_t>(grid.cols) * static_cast<size_t>(grid.rows) + 1);
    CHECK_EQ(static_cast<size_t>(grid.cell_first.back()), grid.cell_segments.size());
}

TEST_CASE(ties_cell_borders_and_far_points_give_the_scans_answer_for_every_cell_size) {
    Random random{2026};
    const std::vector<LaneSegment> segments = made_up_segments(random, 220);
    for (const double cell_m : {1.0, 3.5, 20.0, 64.0, 1000.0}) {
        const SegmentGrid grid = spc::segment_grid_build(segments, cell_m);
        REQUIRE(grid.cols > 0);
        CHECK(grid.cell_m >= cell_m);  // doubled where the extent has more than kSegmentGridMaxCells cells
        for (size_t cell = 0; cell + 1 < grid.cell_first.size(); ++cell) {
            for (uint32_t k = grid.cell_first[cell]; k + 1 < grid.cell_first[cell + 1]; ++k) {
                REQUIRE(grid.cell_segments[k] < grid.cell_segments[k + 1]);
            }
        }
        const std::vector<Point> points = made_up_points(random, segments, grid);
        const int differences = count_differences(segments, grid, points, {0.0, 0.5, 3.0, 12.0, 80.0});
        if (differences != 0) test::note(std::format("cell {} m: {} of {} points differ", cell_m, differences, points.size()));
        CHECK_EQ(differences, 0);
    }
}

TEST_CASE(a_copy_of_a_segment_never_wins_over_the_first_one) {
    // np.argmin's first minimum: of segments at the same distance the lowest index, whatever cell is read first
    std::vector<LaneSegment> segments;
    for (int copy = 0; copy < 3; ++copy) {
        segments.push_back(spc::lane_segment(90.0, 55.0, 130.0, 55.0));  // 0, 2, 4: through several cells
        segments.push_back(spc::lane_segment(10.0, 10.0, 12.0, 10.0));   // 1, 3, 5
    }
    const SegmentGrid grid = spc::segment_grid_build(segments);
    REQUIRE(grid.cols > 1);
    for (const double x : {85.0, 99.9, 100.0, 110.0, 120.0, 129.0, 140.0}) {
        for (const double y : {40.0, 55.0, 59.9, 60.0, 77.0}) {
            CHECK_EQ(spc::nearest_segment(segments, grid, x, y).index, size_t{0});
        }
    }
    CHECK_EQ(spc::nearest_segment(segments, grid, 11.0, 12.0).index, size_t{1});
    CHECK_EQ(within_by_grid(segments, grid, 11.0, 12.0, 2.0), (std::vector<uint32_t>{1, 3, 5}));
}

TEST_CASE(a_long_segment_is_listed_along_its_line_not_across_its_bounding_box) {
    std::vector<LaneSegment> segments{spc::lane_segment(0.0, 0.0, 3000.0, 2000.0), spc::lane_segment(5.0, 5.0, 6.0, 6.0)};
    const SegmentGrid grid = spc::segment_grid_build(segments);
    REQUIRE(grid.cols == 151);
    REQUIRE(grid.rows == 101);
    CHECK(grid.cell_segments.size() < 3 * 151 + 10);  // the box has 15,251 cells
    Random random{7};
    std::vector<Point> points;
    for (int k = 0; k < 500; ++k) points.push_back({random.uniform(-200.0, 3200.0), random.uniform(-200.0, 2200.0)});
    CHECK_EQ(count_differences(segments, grid, points, {12.0, 300.0}), 0);
}

TEST_CASE(without_a_grid_the_queries_are_the_scan) {
    const double nan = std::numeric_limits<double>::quiet_NaN(), inf = std::numeric_limits<double>::infinity();
    CHECK_EQ(spc::segment_grid_build({}).cols, 0);
    std::vector<LaneSegment> segments{spc::lane_segment(0.0, 0.0, 10.0, 0.0), spc::lane_segment(0.0, 5.0, 10.0, 5.0),
                                      spc::lane_segment(30.0, 5.0, 40.0, 5.0)};
    CHECK(spc::segment_grid_build(segments).cols > 0);
    CHECK_EQ(spc::segment_grid_build(segments, 0.5).cols, 0);  // cells below kSegmentGridMinCellM
    CHECK_EQ(spc::segment_grid_build(segments, nan).cols, 0);

    // a segment the grid's argument does not cover: no grid, and the scan's answer (a NaN distance of segment 0 stays
    // np.argmin's answer; a NaN segment further back never wins)
    for (const double bad : {nan, inf, -inf, 2.0e6}) {
        for (const size_t at : {size_t{0}, size_t{2}}) {
            std::vector<LaneSegment> with_bad = segments;
            with_bad[at] = spc::lane_segment(0.0, bad, 10.0, 0.0);
            const SegmentGrid none = spc::segment_grid_build(with_bad);
            CHECK_EQ(none.cols, 0);
            CHECK(same_bits(spc::nearest_segment(with_bad, none, 3.0, 4.0), spc::nearest_segment_scan(with_bad, 3.0, 4.0)));
            CHECK_EQ(within_by_grid(with_bad, none, 3.0, 4.0, 2.0), within_by_scan(with_bad, 3.0, 4.0, 2.0));
        }
    }
    std::vector<LaneSegment> first_is_nan = segments;
    first_is_nan[0] = spc::lane_segment(nan, 0.0, 10.0, 0.0);
    CHECK_EQ(spc::nearest_segment(first_is_nan, spc::segment_grid_build(first_is_nan), 3.0, 4.0).index, size_t{0});

    // a point it does not cover, with a grid
    const SegmentGrid grid = spc::segment_grid_build(segments);
    for (const double bad : {nan, inf, -inf, 2.0e6, -2.0e6}) {
        for (const Point point : {Point{bad, 1.0}, Point{1.0, bad}, Point{bad, bad}}) {
            CHECK(same_bits(spc::nearest_segment(segments, grid, point.x, point.y),
                            spc::nearest_segment_scan(segments, point.x, point.y)));
            std::vector<uint32_t> near;
            spc::segments_near(grid, segments.size(), point.x, point.y, 2.0, near);
            CHECK_EQ(near, (std::vector<uint32_t>{0, 1, 2}));
            CHECK_EQ(within_by_grid(segments, grid, point.x, point.y, 2.0), within_by_scan(segments, point.x, point.y, 2.0));
        }
    }
    // and a radius it does not cover: every segment, for the caller's own distance test
    for (const double radius : {nan, inf, -1.0, 2.0e6}) {
        std::vector<uint32_t> near{7, 7, 7};
        spc::segments_near(grid, segments.size(), 3.0, 4.0, radius, near);
        CHECK_EQ(near, (std::vector<uint32_t>{0, 1, 2}));
        CHECK_EQ(within_by_grid(segments, grid, 3.0, 4.0, radius), within_by_scan(segments, 3.0, 4.0, radius));
    }
    // a point far from every segment of the grid: nothing near, the nearest still found
    std::vector<uint32_t> near{7};
    spc::segments_near(grid, segments.size(), 5000.0, -5000.0, 12.0, near);
    CHECK(near.empty());
    CHECK(same_bits(spc::nearest_segment(segments, grid, 5000.0, -5000.0),
                    spc::nearest_segment_scan(segments, 5000.0, -5000.0)));
}

TEST_CASE(the_foot_of_a_point_is_the_references_arithmetic) {
    // clip(((x - sx) dx + (y - sy) dy) / max(|d|^2, 1e-9), 0, 1), start + t d, np.hypot
    const LaneSegment segment = spc::lane_segment(1.0, 2.0, 5.0, 2.0);
    CHECK_EQ(segment.length_sq, 16.0);
    const spc::SegmentFoot inside = spc::segment_foot(segment, 2.0, 5.0);
    CHECK_EQ(inside.t, 0.25);
    CHECK_EQ(inside.x, 2.0);
    CHECK_EQ(inside.y, 2.0);
    CHECK_EQ(inside.dist, 3.0);
    CHECK_EQ(spc::segment_foot(segment, -2.0, 6.0).t, 0.0);
    CHECK_EQ(spc::segment_foot(segment, -2.0, 6.0).dist, 5.0);
    CHECK_EQ(spc::segment_foot(segment, 8.0, -2.0).t, 1.0);
    CHECK_EQ(spc::segment_foot(segment, 8.0, -2.0).dist, 5.0);
    const LaneSegment point = spc::lane_segment(3.0, 3.0, 3.0, 3.0);  // length zero: the start
    CHECK_EQ(point.length_sq, 1e-9);
    CHECK_EQ(spc::segment_foot(point, 6.0, 7.0).t, 0.0);
    CHECK_EQ(spc::segment_foot(point, 6.0, 7.0).dist, 5.0);
}
