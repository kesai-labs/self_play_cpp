#include "cosim/cosim_route_lanes.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>

namespace spc {

namespace {

constexpr double kSamePointM = 0.05;  // two route points closer than this are one place
// Where past a goal the route's lane is asked for, the best place first: far enough that the lanes which begin in one
// point have parted, and before the next junction in all but a few places. The far ones are for goals where the route
// changes lanes, several at a time on longest6.
constexpr double kGoalLaneAheadM[] = {5.0, 4.0, 6.0, 3.0, 7.0, 2.0, 8.0, 1.0, 0.0, 10.0, 13.0, 17.0, 22.0, 30.0};
constexpr double kOnLaneMaxDistanceM = 0.8;  // the route's points lie on lane centre lines (Town13: within 0.13 m)
constexpr double kOnLaneMaxAngleRad = 0.5;
constexpr double kBesideMinM = 2.0, kBesideMaxM = 5.0;  // a lane beside: its centre line at this distance
constexpr double kBesideMaxAngleRad = 0.5;
// the direction at a goal is the one the route goes on in over this distance: up to the goal it may be changing lanes
constexpr double kGateDirectionM = 2.0;
constexpr double kGateAheadM = 40.0;     // past the goal: far enough to tell a turn and a fork from a parallel lane
constexpr double kGateMinAheadM = 15.0;  // with less of the route left there is nothing to leave
// A way along another lane stays with the route when it ends beside it, or, where the route changes lanes meanwhile, on
// another lane of the same road: as parallel as lanes are and at most four lanes away. Compared with the route's nearest
// point within the window around where the route is after the same distance.
constexpr double kWithRouteM = 6.0, kWithRouteRad = 0.6;
constexpr double kSameRoadM = 14.0, kSameRoadRad = 0.1;
constexpr double kWithRouteWindowM = 15.0;
constexpr size_t kMaxWays = 64;

struct PathPoint {
    double x = 0.0, y = 0.0, heading = 0.0;
};

double angle_between(double a, double b) { return std::abs(std::remainder(a - b, 2.0 * std::numbers::pi)); }

std::array<double, 2> position_at(const RoutePath &path, double arc_m) {
    const double arc = std::clamp(arc_m, 0.0, path.arc_m.back());
    const size_t next = std::clamp<size_t>(
        static_cast<size_t>(std::upper_bound(path.arc_m.begin(), path.arc_m.end(), arc) - path.arc_m.begin()), 1,
        path.arc_m.size() - 1);
    const double t = (arc - path.arc_m[next - 1]) / (path.arc_m[next] - path.arc_m[next - 1]);
    return {path.xy[next - 1][0] + t * (path.xy[next][0] - path.xy[next - 1][0]),
            path.xy[next - 1][1] + t * (path.xy[next][1] - path.xy[next - 1][1])};
}

// the place and the direction of the route there, between the two given distances from it
PathPoint path_point(const RoutePath &path, double arc_m, double from_m = -1.0, double to_m = 1.0) {
    const double arc = std::clamp(arc_m, 0.0, path.arc_m.back());
    const auto at = position_at(path, arc);
    const auto from = position_at(path, arc + from_m), to = position_at(path, arc + to_m);
    return {at[0], at[1], std::atan2(to[1] - from[1], to[0] - from[0])};
}

bool is_lane(const TownRoad &road) { return 0 <= road.type && road.type <= 9 && road.x.size() >= 2; }

// a lane's point nearest to a place
struct LaneSpot {
    int lane = -1;
    double distance_m = std::numeric_limits<double>::infinity();
    double along_m = 0.0;    // the lane's arc length there
    double lateral_m = 0.0;  // of the spot from the place, across the direction asked with
    double angle_rad = 0.0;  // the lane's direction there against the one asked with
};

LaneSpot nearest_spot(const TownRoad &road, const PathPoint &place) {
    LaneSpot best;
    best.lane = road.id;
    double along = 0.0;
    for (size_t p = 0; p + 1 < road.x.size(); ++p) {
        const double ax = road.x[p], ay = road.y[p], dx = road.x[p + 1] - ax, dy = road.y[p + 1] - ay;
        const double length = std::hypot(dx, dy);
        if (!(length > 0.0)) continue;
        const double t = std::clamp(((place.x - ax) * dx + (place.y - ay) * dy) / (length * length), 0.0, 1.0);
        const double off_x = ax + t * dx - place.x, off_y = ay + t * dy - place.y;
        const double distance = std::hypot(off_x, off_y);
        if (distance < best.distance_m) {
            best.distance_m = distance;
            best.along_m = along + t * length;
            best.lateral_m = std::abs(-std::sin(place.heading) * off_x + std::cos(place.heading) * off_y);
            best.angle_rad = angle_between(std::atan2(dy, dx), place.heading);
        }
        along += length;
    }
    return best;
}

// every lane whose centre line comes within radius_m of the place
std::vector<LaneSpot> lanes_near(const TownMap &town, const PathPoint &place, double radius_m) {
    std::vector<LaneSpot> spots;
    for (const TownRoad &road : town.roads) {
        if (!is_lane(road)) continue;
        const auto [x_low, x_high] = std::minmax_element(road.x.begin(), road.x.end());
        const auto [y_low, y_high] = std::minmax_element(road.y.begin(), road.y.end());
        if (place.x < *x_low - radius_m || place.x > *x_high + radius_m || place.y < *y_low - radius_m
            || place.y > *y_high + radius_m) {
            continue;
        }
        const LaneSpot spot = nearest_spot(road, place);
        if (spot.distance_m <= radius_m) spots.push_back(spot);
    }
    return spots;
}

int lane_under(const TownMap &town, const PathPoint &place) {
    LaneSpot best;
    for (const LaneSpot &spot : lanes_near(town, place, kOnLaneMaxDistanceM)) {
        if (spot.angle_rad <= kOnLaneMaxAngleRad && spot.distance_m < best.distance_m) best = spot;
    }
    return best.lane;
}

double lane_length(const TownRoad &road) {
    double length = 0.0;
    for (size_t p = 0; p + 1 < road.x.size(); ++p) {
        length += std::hypot(static_cast<double>(road.x[p + 1]) - road.x[p], static_cast<double>(road.y[p + 1]) - road.y[p]);
    }
    return length;
}

PathPoint lane_point(const TownRoad &road, double along_m) {
    double left = along_m;
    for (size_t p = 0; p + 1 < road.x.size(); ++p) {
        const double dx = static_cast<double>(road.x[p + 1]) - road.x[p], dy = static_cast<double>(road.y[p + 1]) - road.y[p];
        const double length = std::hypot(dx, dy);
        if (length > 0.0 && (left <= length || p + 2 == road.x.size())) {
            const double t = std::min(left / length, 1.0);
            return {road.x[p] + t * dx, road.y[p] + t * dy, std::atan2(dy, dx)};
        }
        left -= length;
    }
    return {road.x.back(), road.y.back(), 0.0};
}

// Where every way of distance_m leads that starts at along_m on a lane and goes on through the lanes' exits. A way that
// runs out of lanes before is none: whoever is on it has left the route's road.
std::vector<PathPoint> ways_along(const TownMap &town, int lane, double along_m, double distance_m) {
    struct Stretch {
        int lane;
        double along_m, left_m;
    };
    std::vector<PathPoint> ends;
    std::vector<Stretch> open{{lane, along_m, distance_m}};
    while (!open.empty() && ends.size() < kMaxWays) {
        const Stretch at = open.back();
        open.pop_back();
        const TownRoad &road = town.roads[static_cast<size_t>(at.lane)];
        const double room_m = lane_length(road) - at.along_m;
        if (at.left_m <= room_m) {
            ends.push_back(lane_point(road, at.along_m + at.left_m));
            continue;
        }
        for (int exit : road.exits) {
            if (exit >= 0 && exit < static_cast<int>(town.roads.size()) && is_lane(town.roads[static_cast<size_t>(exit)])) {
                open.push_back({exit, 0.0, at.left_m - room_m});
            }
        }
    }
    return ends;
}

bool stays_with_route(const RoutePath &path, double arc_m, const PathPoint &way_end) {
    double nearest_m = std::numeric_limits<double>::infinity(), angle_rad = 0.0;
    for (double offset = -kWithRouteWindowM; offset <= kWithRouteWindowM; offset += 1.0) {
        const PathPoint at = path_point(path, arc_m + offset);
        const double distance_m = std::hypot(at.x - way_end.x, at.y - way_end.y);
        if (distance_m < nearest_m) {
            nearest_m = distance_m;
            angle_rad = angle_between(way_end.heading, at.heading);
        }
    }
    return (nearest_m < kWithRouteM && angle_rad < kWithRouteRad) || (nearest_m < kSameRoadM && angle_rad < kSameRoadRad);
}

bool is_gate(const RoutePath &path, double goal_arc_m, const TownMap &town) {
    const double ahead_m = std::min(kGateAheadM, path.arc_m.back() - goal_arc_m);
    if (ahead_m < kGateMinAheadM) return false;
    const PathPoint place = path_point(path, goal_arc_m, 0.0, kGateDirectionM);
    bool has_lane_beside = false;
    for (const LaneSpot &spot : lanes_near(town, place, kBesideMaxM)) {
        // lateral_m: a lane that begins ahead of the place or ends behind it is not beside it. A lane that ends beside it is
        // the lane beside of a junction's approach, and the connectors that begin there are the ways on from it.
        if (spot.angle_rad > kBesideMaxAngleRad || spot.distance_m < kBesideMinM || spot.lateral_m < kBesideMinM) continue;
        has_lane_beside = true;
        for (const PathPoint &end : ways_along(town, spot.lane, spot.along_m, ahead_m)) {
            if (stays_with_route(path, goal_arc_m + ahead_m, end)) return false;
        }
    }
    return has_lane_beside;
}

}  // namespace

RoutePath route_path(const std::vector<std::array<double, 2>> &dense_route_bin_xy) {
    RoutePath path;
    for (const auto &point : dense_route_bin_xy) {
        if (path.xy.empty()) {
            path.xy.push_back(point);
            path.arc_m.push_back(0.0);
            continue;
        }
        const double step_m = std::hypot(point[0] - path.xy.back()[0], point[1] - path.xy.back()[1]);
        if (step_m < kSamePointM) continue;
        path.xy.push_back(point);
        path.arc_m.push_back(path.arc_m.back() + step_m);
    }
    return path;
}

std::vector<double> route_goal_arcs(const RoutePath &path, std::span<const RouteGoal> goals) {
    std::vector<double> arcs;
    if (path.xy.empty()) return arcs;
    size_t from = 0;
    for (const RouteGoal &goal : goals) {
        size_t nearest = from;
        double nearest_m = std::numeric_limits<double>::infinity();
        for (size_t k = from; k < path.xy.size(); ++k) {
            const double distance_m = std::hypot(path.xy[k][0] - goal[0], path.xy[k][1] - goal[1]);
            if (distance_m < nearest_m) {
                nearest = k;
                nearest_m = distance_m;
            }
            // the target points are points of the route: the first that fits is this pass, a later one another pass
            if (distance_m < 2.0 * kSamePointM) break;
        }
        arcs.push_back(path.arc_m[nearest]);
        from = nearest;
    }
    return arcs;
}

std::vector<int> route_goal_lanes(const RoutePath &path, std::span<const double> goal_arcs_m, const TownMap &town) {
    if (path.xy.size() < 2) return std::vector<int>(goal_arcs_m.size(), -1);
    std::vector<int> lanes;
    for (double arc_m : goal_arcs_m) {
        int lane = -1;
        for (double ahead_m : kGoalLaneAheadM) {
            lane = lane_under(town, path_point(path, arc_m + ahead_m));
            if (lane >= 0) break;
        }
        lanes.push_back(lane);
    }
    return lanes;
}

std::vector<RouteGateDirection> route_goal_gates(const RoutePath &path, std::span<const double> goal_arcs_m,
                                                 const TownMap &town) {
    std::vector<RouteGateDirection> gates(goal_arcs_m.size(), RouteGateDirection{0.0, 0.0});
    if (path.xy.size() < 2) return gates;
    for (size_t g = 0; g < gates.size(); ++g) {
        if (!is_gate(path, goal_arcs_m[g], town)) continue;
        // the direction the route goes on in, which at a junction's entry is the approach's: is_gate's
        const double heading = path_point(path, goal_arcs_m[g], 0.0, kGateDirectionM).heading;
        gates[g] = {std::cos(heading), std::sin(heading)};
    }
    return gates;
}

}  // namespace spc
