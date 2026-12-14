// What the dense route says about a CARLA route's goals (src/cosim/cosim_route_lanes.hpp, ours): the lane each goal
// belongs to and the turn gates, on a hand-made junction and on a stretch of a longest6 route through Town05.
#include "cosim/cosim_route_lanes.hpp"
#include "tests/harness/test_harness.hpp"

#include <array>
#include <cmath>
#include <numbers>
#include <string>
#include <vector>

namespace {

using Point = std::array<double, 2>;

// points from a to b, step_m apart, both ends included
std::vector<Point> straight(Point a, Point b, double step_m = 1.0) {
    const double length = std::hypot(b[0] - a[0], b[1] - a[1]);
    const int steps = std::max(1, static_cast<int>(std::lround(length / step_m)));
    std::vector<Point> points;
    for (int k = 0; k <= steps; ++k) {
        const double t = static_cast<double>(k) / steps;
        points.push_back({a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])});
    }
    return points;
}

// a quarter circle from a, driving along +x there, to the right (down) or the left
std::vector<Point> quarter(Point a, double radius_m, bool right) {
    const double sign = right ? -1.0 : 1.0;
    std::vector<Point> points;
    for (int k = 0; k <= 12; ++k) {
        const double angle = std::numbers::pi / 2.0 * k / 12.0;
        points.push_back({a[0] + radius_m * std::sin(angle), a[1] + sign * radius_m * (1.0 - std::cos(angle))});
    }
    return points;
}

int add_lane(spc::TownMap &town, const std::vector<Point> &points, std::vector<int> exits = {}) {
    spc::TownRoad road;
    road.id = static_cast<int>(town.roads.size());
    road.type = 2;
    for (const Point &p : points) {
        road.x.push_back(static_cast<float>(p[0]));
        road.y.push_back(static_cast<float>(p[1]));
        road.z.push_back(0.0f);
    }
    road.exits = std::move(exits);
    town.roads.push_back(std::move(road));
    return town.roads.back().id;
}

// A road along +x with the route's lane at y = 0 and, 3.5 m to its left, another one, up to a junction at x = 100. The
// route turns right into a road that leads down. From the route's lane one can also go straight on, from the left lane
// only straight on, or, with dual_turn, also turn right into the second lane of the road down.
struct Junction {
    spc::TownMap town;
    int right = -1, left = -1, turn = -1, straight_on = -1, down = -1, on_right = -1, left_straight_on = -1;
    std::vector<Point> route;
};

Junction junction(bool with_left_lane, bool dual_turn) {
    Junction j;
    j.down = add_lane(j.town, straight({112.0, -12.0}, {112.0, -120.0}));
    j.on_right = add_lane(j.town, straight({125.0, 0.0}, {240.0, 0.0}));
    j.turn = add_lane(j.town, quarter({100.0, 0.0}, 12.0, true), {j.down});
    j.straight_on = add_lane(j.town, straight({100.0, 0.0}, {125.0, 0.0}), {j.on_right});
    if (with_left_lane) {
        const int on_left = add_lane(j.town, straight({125.0, 3.5}, {240.0, 3.5}));
        j.left_straight_on = add_lane(j.town, straight({100.0, 3.5}, {125.0, 3.5}), {on_left});
        std::vector<int> exits{j.left_straight_on};
        if (dual_turn) {
            const int down_second = add_lane(j.town, straight({115.5, -12.0}, {115.5, -120.0}));
            exits.push_back(add_lane(j.town, quarter({100.0, 3.5}, 15.5, true), {down_second}));
        }
        j.left = add_lane(j.town, straight({0.0, 3.5}, {100.0, 3.5}), exits);
    }
    j.right = add_lane(j.town, straight({0.0, 0.0}, {100.0, 0.0}), {j.straight_on, j.turn});
    // the leaderboard's route: each stretch with both its ends, the second start a rounding error beside the first end
    for (const Point &p : straight({0.0, 0.0}, {100.0, 0.0})) j.route.push_back(p);
    j.route.push_back({100.0, 0.0005});
    for (const Point &p : quarter({100.0, 0.0}, 12.0, true)) j.route.push_back(p);
    j.route.push_back({112.0005, -12.0});
    for (const Point &p : straight({112.0, -12.0}, {112.0, -120.0})) j.route.push_back(p);
    return j;
}

std::vector<spc::RouteGoal> goals_at(const std::vector<Point> &points) {
    std::vector<spc::RouteGoal> goals;
    for (const Point &p : points) goals.push_back({static_cast<float>(p[0]), static_cast<float>(p[1]), 0.0f, 0.0f, 0.0f});
    return goals;
}

const std::vector<Point> kGoals{{40.0, 0.0}, {100.0, 0.0}, {112.0, -12.0}, {112.0, -70.0}, {112.0, -120.0}};

std::vector<int> stretch_lanes(const std::vector<Point> &route, const spc::TownMap &town) {
    std::vector<int> lanes;
    double before_m = 0.0;
    for (const spc::RouteStretch &stretch : spc::route_stretches(spc::route_path(route), town)) {
        CHECK(stretch.from_m >= before_m && stretch.to_m >= stretch.from_m);
        before_m = stretch.to_m;
        lanes.push_back(stretch.lane);
    }
    return lanes;
}

}  // namespace

TEST_CASE(coinciding_route_points_are_one_place_with_a_direction) {
    const Junction j = junction(true, false);
    const spc::RoutePath path = spc::route_path(j.route);
    REQUIRE(path.xy.size() == path.arc_m.size());
    for (size_t k = 1; k < path.arc_m.size(); ++k) CHECK(path.arc_m[k] - path.arc_m[k - 1] >= 0.05);
    CHECK_NEAR(path.arc_m.back(), 100.0 + 12.0 * std::numbers::pi / 2.0 + 108.0, 0.05);
    const std::vector<double> arcs = spc::route_goal_arcs(path, goals_at(kGoals));
    REQUIRE(arcs.size() == kGoals.size());
    CHECK_NEAR(arcs[0], 40.0, 1e-6);
    CHECK_NEAR(arcs[1], 100.0, 1e-3);
    CHECK_NEAR(arcs[2], 118.84, 0.02);
    CHECK_NEAR(arcs[4], path.arc_m.back(), 1e-3);
    // what the goals' own direction is at the entry: the step between the two points there, which says nothing
    const auto same = [](double x, double y) { return std::pair<double, double>{x, y}; };
    std::vector<std::array<double, 3>> dense, targets{{100.0, 0.0005, 0.0}};
    for (const Point &p : j.route) dense.push_back({p[0], p[1], 0.0});
    const auto goals = spc::route_goals_from_target_points(targets, dense, same, {0.0, 0.0}, 1.0);
    CHECK(std::hypot(goals[0][3], goals[0][4]) < 0.01);
    CHECK(std::abs(goals[0][4]) > std::abs(goals[0][3]));  // across the lane it lies on
}

TEST_CASE(the_route_is_followed_along_the_lanes_it_drives_on) {
    const Junction j = junction(true, false);
    // at the entry two lanes begin, and for four metres the route is as near to the one that goes straight on
    CHECK(stretch_lanes(j.route, j.town) == (std::vector<int>{j.right, j.turn, j.down}));
    const spc::RoutePath path = spc::route_path(j.route);
    const std::vector<spc::RouteStretch> stretches = spc::route_stretches(path, j.town);
    const double turn_m = 12.0 * std::numbers::pi / 2.0;
    const double from_m[] = {0.0, 100.0, 100.0 + turn_m}, to_m[] = {100.0, 100.0 + turn_m, 208.0 + turn_m};
    for (size_t k = 0; k < stretches.size(); ++k) {
        CHECK_NEAR(stretches[k].from_m, from_m[k], 0.3);
        CHECK_NEAR(stretches[k].to_m, to_m[k], 0.3);
    }
    CHECK(stretch_lanes(straight({0.0, 0.0}, {240.0, 0.0}), j.town) == (std::vector<int>{j.right, j.straight_on, j.on_right}));
    // the turn's exit goes unnamed, as at some of Town13's junctions: the lane the route stays on is found by its place
    Junction unnamed = junction(true, false);
    unnamed.town.roads[static_cast<size_t>(unnamed.right)].exits = {unnamed.straight_on};
    CHECK(stretch_lanes(unnamed.route, unnamed.town) == (std::vector<int>{unnamed.right, unnamed.turn, unnamed.down}));
    // the other way round, against the lanes, the route is on none
    std::vector<Point> back(j.route.rbegin(), j.route.rend());
    CHECK(stretch_lanes(back, j.town).empty());
}

TEST_CASE(a_route_that_leaves_its_lane_is_on_none_until_it_reaches_the_next) {
    // from the right lane to the left one between 40 and 50 m, as a lane change of the leaderboard's routes: a jump
    const Junction j = junction(true, false);
    std::vector<Point> route = straight({0.0, 0.0}, {40.0, 0.0});
    for (const Point &p : straight({50.0, 3.5}, {140.0, 3.5})) route.push_back(p);
    const std::vector<spc::RouteStretch> stretches = spc::route_stretches(spc::route_path(route), j.town);
    REQUIRE(stretches.size() >= 2);
    CHECK_EQ(stretches[0].lane, j.right);
    CHECK(stretches[0].to_m >= 40.0 && stretches[0].to_m < 43.0);
    CHECK_EQ(stretches[1].lane, j.left);
    CHECK(stretches[1].from_m > 47.0 && stretches[1].from_m < 52.0);
    CHECK_EQ(stretches[2].lane, j.left_straight_on);
}

TEST_CASE(lanes_shorter_than_a_step_are_passed_through) {
    // a road that the map cuts into pieces of 0.1 and 2 m in front of the junction, as Town03 and Town13 do
    spc::TownMap town;
    const int end = add_lane(town, straight({52.1, 0.0}, {120.0, 0.0}));
    const int aside = add_lane(town, quarter({52.1, 0.0}, 20.0, false));
    const int two_metres = add_lane(town, straight({50.1, 0.0}, {52.1, 0.0}), {aside, end});
    const int tenth = add_lane(town, {{50.0, 0.0}, {50.1, 0.0}}, {two_metres});
    const int start = add_lane(town, straight({0.0, 0.0}, {50.0, 0.0}), {tenth});
    CHECK(stretch_lanes(straight({0.0, 0.0}, {120.0, 0.0}), town) == (std::vector<int>{start, tenth, two_metres, end}));
}

TEST_CASE(a_goal_keeps_the_lane_found_for_it_where_the_route_drives_on_it) {
    const Junction j = junction(true, false);
    const auto lanes_for = [&](const std::vector<int> &found) {
        const spc::RoutePath path = spc::route_path(j.route);
        return spc::route_goal_lanes(spc::route_stretches(path, j.town), spc::route_goal_arcs(path, goals_at(kGoals)), found);
    };
    // at the entry the lane that ends there and the one that turns are both the route's, at the exit the turn and the road down
    CHECK(lanes_for({j.right, j.right, j.turn, j.down, j.down}) == (std::vector<int>{j.right, j.right, j.turn, j.down, j.down}));
    CHECK(lanes_for({j.right, j.turn, j.down, j.down, j.down}) == (std::vector<int>{j.right, j.turn, j.down, j.down, j.down}));
    // one that only begins at the entry too, the lane beside, one far off, and none: the lane the route goes on along
    CHECK(lanes_for({j.left, j.straight_on, j.straight_on, j.right, -1}) == (std::vector<int>{j.right, j.turn, j.down, j.down, j.down}));
    CHECK(lanes_for({-1, -1, -1, -1, -1}) == (std::vector<int>{j.right, j.turn, j.down, j.down, j.down}));
}

TEST_CASE(a_goal_where_the_route_changes_lanes_keeps_its_lane) {
    // three lanes side by side; the route goes over two of them at once, with a goal on the one in the middle
    spc::TownMap town;
    const int a = add_lane(town, straight({0.0, 0.0}, {200.0, 0.0})), b = add_lane(town, straight({0.0, 3.5}, {200.0, 3.5})),
              c = add_lane(town, straight({0.0, 7.0}, {200.0, 7.0}));
    std::vector<Point> route = straight({0.0, 0.0}, {60.0, 0.0});
    route.push_back({66.0, 3.5});
    for (const Point &p : straight({72.0, 7.0}, {200.0, 7.0})) route.push_back(p);
    const spc::RoutePath path = spc::route_path(route);
    const std::vector<spc::RouteStretch> stretches = spc::route_stretches(path, town);
    const std::vector<double> arcs = spc::route_goal_arcs(path, goals_at({{30.0, 0.0}, {66.0, 3.5}, {66.0, 3.5}, {150.0, 7.0}}));
    CHECK(spc::route_goal_lanes(stretches, arcs, std::vector<int>{a, b, -1, b}) == (std::vector<int>{a, b, c, c}));
    // off every lane for longer than a change of lanes takes: nothing is known, and the found lane stays
    const std::vector<spc::RouteStretch> far_on{{.lane = c, .from_m = 100.0, .to_m = 200.0}};
    CHECK(spc::route_goal_lanes(far_on, std::vector<double>{65.0, 65.0, 75.0}, std::vector<int>{b, -1, -1})
          == (std::vector<int>{b, -1, c}));
    CHECK(spc::route_goal_lanes({}, std::vector<double>{65.0, 65.0}, std::vector<int>{b, -1}) == (std::vector<int>{b, -1}));
}

TEST_CASE(a_turn_gate_is_where_the_route_leaves_the_lane_beside_it) {
    const auto gates_of = [](const Junction &j) {
        const spc::RoutePath path = spc::route_path(j.route);
        return spc::route_goal_gates(path, spc::route_goal_arcs(path, goals_at(kGoals)), j.town);
    };
    const std::vector<spc::RouteGateDirection> none(5, {0.0, 0.0});
    const std::vector<spc::RouteGateDirection> gates = gates_of(junction(true, false));
    REQUIRE(gates.size() == 5);
    for (size_t g = 0; g < 5; ++g) CHECK((gates[g] != none[g]) == (g == 1));
    CHECK_NEAR(gates[1][0], 1.0, 0.02);  // the approach runs along +x; the turn's first two metres bend a little
    CHECK_NEAR(std::hypot(gates[1][0], gates[1][1]), 1.0, 1e-12);
    CHECK(gates_of(junction(false, false)) == none);  // one lane: nothing to choose
    CHECK(gates_of(junction(true, true)) == none);    // the lane beside takes the turn as well
}

TEST_CASE(a_route_that_changes_lanes_in_front_of_the_junction_has_its_gate) {
    // the left lane up to 8 m before the junction, then over to the right one, as routes of longest6 do
    Junction j = junction(true, false);
    std::vector<Point> route;
    for (const Point &p : straight({0.0, 3.5}, {92.0, 3.5})) route.push_back(p);
    for (const Point &p : straight({97.0, 0.0}, {100.0, 0.0})) route.push_back(p);
    for (size_t k = 101; k < j.route.size(); ++k) route.push_back(j.route[k]);
    const spc::RoutePath path = spc::route_path(route);
    const std::vector<double> arcs = spc::route_goal_arcs(path, goals_at({{40.0, 3.5}, {92.0, 3.5}, {100.0, 0.0}, {112.0, -70.0}}));
    const std::vector<int> none(4, -1);
    CHECK(spc::route_goal_lanes(spc::route_stretches(path, j.town), arcs, none) == (std::vector<int>{j.left, j.left, j.turn, j.down}));
    const std::vector<spc::RouteGateDirection> gates = spc::route_goal_gates(path, arcs, j.town);
    CHECK_NEAR(gates[2][0], 1.0, 0.02);  // the approach's direction, not the lane change's
    CHECK(gates[0] == (spc::RouteGateDirection{0.0, 0.0}) && gates[3] == (spc::RouteGateDirection{0.0, 0.0}));
}

TEST_CASE(a_route_that_goes_straight_on_beside_a_parallel_lane_has_no_gate) {
    Junction j = junction(true, false);
    std::vector<Point> route = straight({0.0, 0.0}, {240.0, 0.0});
    const spc::RoutePath path = spc::route_path(route);
    const std::vector<double> arcs = spc::route_goal_arcs(path, goals_at({{40.0, 0.0}, {100.0, 0.0}, {125.0, 0.0}, {240.0, 0.0}}));
    CHECK(spc::route_goal_gates(path, arcs, j.town) == std::vector<spc::RouteGateDirection>(4, {0.0, 0.0}));
    // nor has one that changes to the lane beside it on the way: the lane it leaves is the same road's
    route = straight({0.0, 0.0}, {130.0, 0.0});
    for (const Point &p : straight({136.0, 3.5}, {240.0, 3.5})) route.push_back(p);
    const spc::RoutePath over = spc::route_path(route);
    CHECK(spc::route_goal_gates(over, spc::route_goal_arcs(over, goals_at({{125.0, 0.0}, {130.0, 0.0}})), j.town)
          == std::vector<spc::RouteGateDirection>(2, {0.0, 0.0}));
}

TEST_CASE(a_goal_on_a_road_that_is_driven_twice_is_found_on_its_own_pass) {
    // along +x, round a block and along the same road again
    std::vector<Point> route = straight({0.0, 0.0}, {100.0, 0.0});
    for (const Point &p : straight({100.0, 1.0}, {100.0, 60.0})) route.push_back(p);
    for (const Point &p : straight({99.0, 60.0}, {0.0, 60.0})) route.push_back(p);
    for (const Point &p : straight({0.0, 59.0}, {0.0, 1.0})) route.push_back(p);
    for (const Point &p : straight({0.0, 0.0}, {100.0, 0.0})) route.push_back(p);
    const spc::RoutePath path = spc::route_path(route);
    const std::vector<double> arcs = spc::route_goal_arcs(path, goals_at({{50.0, 0.0}, {0.0, 30.0}, {50.0, 0.0}}));
    CHECK_NEAR(arcs[0], 50.0, 1e-6);
    CHECK_NEAR(arcs[1], 290.0, 1e-6);
    CHECK_NEAR(arcs[2], 370.0, 1e-6);
}

TEST_CASE(a_route_without_a_length_has_neither_lanes_nor_gates) {
    const Junction j = junction(true, false);
    const spc::RoutePath path = spc::route_path({{10.0, 0.0}, {10.0, 0.0}});
    const std::vector<double> arcs = spc::route_goal_arcs(path, goals_at({{10.0, 0.0}}));
    CHECK(arcs == std::vector<double>{0.0});
    CHECK(spc::route_stretches(path, j.town).empty());
    CHECK(spc::route_stretches(spc::route_path({}), j.town).empty());
    CHECK(spc::route_goal_gates(path, arcs, j.town) == (std::vector<spc::RouteGateDirection>{{0.0, 0.0}}));
    CHECK(spc::route_goal_arcs(spc::route_path({}), goals_at({{10.0, 0.0}})).empty());
}

TEST_CASE(a_towns_lanes_are_read_with_their_exits) {
    auto town = spc::town_map_read(std::string(SPC_REPO_ROOT) + "/maps/carla/opendrive__Town05.bin");
    REQUIRE(town.has_value());
    int lanes = 0, with_several = 0;
    for (const spc::TownRoad &road : town->roads) {
        if (road.type < 0 || road.type > 9) {
            CHECK(road.exits.empty());
            continue;
        }
        ++lanes;
        with_several += road.exits.size() > 1;
        for (int exit : road.exits) {
            if (exit < 0) continue;
            REQUIRE(exit < static_cast<int>(town->roads.size()));
            // an exit begins where its lane ends
            const spc::TownRoad &next = town->roads[static_cast<size_t>(exit)];
            CHECK(std::hypot(next.x.front() - road.x.back(), next.y.front() - road.y.back()) < 0.5);
        }
    }
    CHECK_EQ(lanes, 580);
    CHECK_EQ(with_several, 117);
}
