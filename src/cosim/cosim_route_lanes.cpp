#include "cosim/cosim_route_lanes.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>

namespace spc {

namespace {

constexpr double kSamePointM = 0.05;  // two route points closer than this are one place
constexpr double kOnLaneMaxDistanceM = 0.8;  // the route's points lie on lane centre lines (Town13: within 0.13 m)
constexpr double kOnLaneMaxAngleRad = 0.5;
constexpr double kFollowStepM = 1.0;   // the route and a lane are compared at places this far apart
constexpr double kFollowLookM = 60.0;  // lanes that begin together are told apart within this distance
constexpr double kMinStretchM = 1.0;   // a lane the route only touches or crosses is none it drives on
constexpr double kUnjoinedByM = 2.0;   // by this much longer must a lane fit that the map does not join to the one before
constexpr double kAtGoalM = 2.0;       // a stretch that ends this near to a goal, or begins so, is one at the goal
constexpr double kNextLaneMaxM = 30.0;  // a goal may lie where the route changes lanes, over several at once on longest6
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

// How far the route drives along a lane, from a place that both pass on, and where on the route that ends
struct Followed {
    double distance_m = 0.0;
    double arc_m = 0.0;
    bool to_lane_end = false;
};

Followed follow_lane(const RoutePath &path, double arc_m, const TownRoad &road, double along_m, double at_most_m) {
    const double room_m = lane_length(road) - along_m, route_left_m = path.arc_m.back() - arc_m;
    Followed followed{.distance_m = 0.0, .arc_m = arc_m, .to_lane_end = false};
    for (double ahead_m = 0.0;; ahead_m += kFollowStepM) {
        const double on_lane_m = std::min(ahead_m, room_m);
        const PathPoint place = lane_point(road, along_m + on_lane_m);
        // the route's place beside it: the two lengths drift apart by a little, so it is looked for around the last one
        const double expected_m = followed.arc_m + (on_lane_m - followed.distance_m);
        double nearest_m = std::numeric_limits<double>::infinity(), nearest_arc_m = expected_m;
        for (double offset = -kFollowStepM; offset <= kFollowStepM; offset += 0.25 * kFollowStepM) {
            const auto at = position_at(path, expected_m + offset);
            const double distance_m = std::hypot(at[0] - place.x, at[1] - place.y);
            if (distance_m < nearest_m) {
                nearest_m = distance_m;
                nearest_arc_m = std::clamp(expected_m + offset, 0.0, path.arc_m.back());
            }
        }
        if (nearest_m > kOnLaneMaxDistanceM) return followed;
        followed = {.distance_m = on_lane_m, .arc_m = std::max(nearest_arc_m, followed.arc_m), .to_lane_end = ahead_m >= room_m};
        if (followed.to_lane_end || on_lane_m >= at_most_m || on_lane_m >= route_left_m + kFollowStepM) return followed;
    }
}

// The same along a lane and on through its exits, the way the route stays on the longest; at most at_most_m
double follow_way(const RoutePath &path, double arc_m, const TownMap &town, int lane, double along_m, double at_most_m) {
    const Followed here = follow_lane(path, arc_m, town.roads[static_cast<size_t>(lane)], along_m, at_most_m);
    if (!here.to_lane_end || here.distance_m >= at_most_m) return here.distance_m;
    double on_m = 0.0;
    for (int exit : town.roads[static_cast<size_t>(lane)].exits) {
        if (exit < 0 || exit >= static_cast<int>(town.roads.size()) || !is_lane(town.roads[static_cast<size_t>(exit)])) continue;
        on_m = std::max(on_m, follow_way(path, here.arc_m, town, exit, 0.0, at_most_m - std::max(here.distance_m, kMinStretchM)));
    }
    return here.distance_m + on_m;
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

std::vector<RouteStretch> route_stretches(const RoutePath &path, const TownMap &town) {
    std::vector<RouteStretch> stretches;
    if (path.xy.size() < 2) return stretches;
    struct Candidate {
        int lane = -1;
        double along_m = 0.0, followed_m = kMinStretchM;
    };
    double arc_m = 0.0;
    bool at_lane_end = false;  // of the last stretch's lane, with the route still on it: it goes on through an exit
    while (arc_m < path.arc_m.back() - kMinStretchM) {
        const auto consider = [&](Candidate &best, int lane, double along_m) {
            const double followed_m = follow_way(path, arc_m, town, lane, along_m, kFollowLookM);
            if (followed_m > best.followed_m) best = {lane, along_m, followed_m};
        };
        Candidate through_exit, by_place;
        if (at_lane_end) {
            for (int exit : town.roads[static_cast<size_t>(stretches.back().lane)].exits) {
                if (exit >= 0 && exit < static_cast<int>(town.roads.size()) && is_lane(town.roads[static_cast<size_t>(exit)])) {
                    consider(through_exit, exit, 0.0);
                }
            }
        }
        if (through_exit.followed_m + kUnjoinedByM < kFollowLookM) {
            // the route's start, a change of lanes, its end, or two lanes that the map does not join (Town13 has such turns:
            // the exit it does name leaves the route within metres)
            const PathPoint place = path_point(path, arc_m, 0.0, 2.0 * kFollowStepM);
            for (const LaneSpot &spot : lanes_near(town, place, kOnLaneMaxDistanceM)) {
                const bool ends_here = lane_length(town.roads[static_cast<size_t>(spot.lane)]) - spot.along_m < kMinStretchM;
                if (spot.angle_rad <= kOnLaneMaxAngleRad && !ends_here) consider(by_place, spot.lane, spot.along_m);
            }
        }
        const bool by_exit = through_exit.lane >= 0 && by_place.followed_m <= through_exit.followed_m + kUnjoinedByM;
        const Candidate &chosen = by_exit ? through_exit : by_place;
        if (chosen.lane < 0) {
            at_lane_end = false;
            arc_m += kFollowStepM;
            continue;
        }
        const Followed followed = follow_lane(path, arc_m, town.roads[static_cast<size_t>(chosen.lane)], chosen.along_m,
                                              std::numeric_limits<double>::infinity());
        stretches.push_back({.lane = chosen.lane, .from_m = arc_m, .to_m = followed.arc_m});
        at_lane_end = followed.to_lane_end;
        // a lane of no length to speak of, or one left at once: the next place, never the same one again
        arc_m = at_lane_end ? std::max(followed.arc_m, arc_m) : std::max(followed.arc_m, arc_m + kFollowStepM);
        if (at_lane_end && followed.arc_m <= stretches.back().from_m) arc_m += 0.25 * kFollowStepM;
    }
    return stretches;
}

std::vector<int> route_goal_lanes(std::span<const RouteStretch> stretches, std::span<const double> goal_arcs_m,
                                  std::span<const int> found_lanes) {
    std::vector<int> lanes(found_lanes.begin(), found_lanes.end());
    for (size_t g = 0; g < lanes.size(); ++g) {
        const double arc_m = goal_arcs_m[g];
        bool is_the_routes = false;
        int at_goal = -1;  // the last of the lanes that the route is on at the goal: the one it goes on along
        int next = -1;     // the lane it comes to after the goal
        for (const RouteStretch &stretch : stretches) {
            if (stretch.to_m < arc_m - kAtGoalM) continue;
            if (stretch.from_m > arc_m + kAtGoalM) {
                if (stretch.from_m <= arc_m + kNextLaneMaxM) next = stretch.lane;
                break;
            }
            at_goal = stretch.lane;
            is_the_routes |= stretch.lane == lanes[g];
        }
        if (is_the_routes) continue;
        if (at_goal >= 0) lanes[g] = at_goal;
        else if (lanes[g] < 0) lanes[g] = next;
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
