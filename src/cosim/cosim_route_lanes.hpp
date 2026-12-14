// What a CARLA route's dense plan says about its goals (ours, not in the reference; README.md "Goal lanes and turn
// gates"): the lane each goal belongs to, and which goals are turn gates, where the route leaves the lane beside it.
// Everything is in the bin frame. The map is the town's lanes as cosim_town.hpp reads them; a lane id is its road id.
#pragma once

#include "cosim/cosim_goals.hpp"
#include "cosim/cosim_town.hpp"

#include <array>
#include <span>
#include <vector>

namespace spc {

// The dense route with its arc length. The leaderboard's route holds the end of one stretch and the start of the next at
// the same place, which is where its junctions begin: such a pair is one point here, so every step has a direction.
struct RoutePath {
    std::vector<std::array<double, 2>> xy;
    std::vector<double> arc_m;  // [point]: metres along the route; arc_m[0] = 0
};
RoutePath route_path(const std::vector<std::array<double, 2>> &dense_route_bin_xy);

// The arc length of each goal: the route's point nearest to it, not before the goal before it (a route may pass a place
// twice). Empty path: an empty list.
std::vector<double> route_goal_arcs(const RoutePath &path, std::span<const RouteGoal> goals);

// The lanes the route drives on, in its order, each with the stretch of the route that lies on it: the route is followed
// along a lane to the lane's end and on along the lane that it stays on the longest from there, through that one's exits
// too, or to where it leaves the lane for another one. Between two stretches there is none while it changes lanes, or
// where the map has no lane under it.
struct RouteStretch {
    int lane = -1;
    double from_m = 0.0, to_m = 0.0;  // arc lengths of the route
};
std::vector<RouteStretch> route_stretches(const RoutePath &path, const TownMap &town);

// The lane of each goal, given the one the simulator finds for it by its place (-1: none). That one is replaced only where
// the route is on another lane at the goal, and by that one: around a junction the place does not tell, because several
// lanes begin and end in one point. A found lane that the route drives on up to the goal, or from there on, stays; where
// one ends and another begins the goal gets the one the route goes on along. Where the route changes lanes at the goal it
// is on none, so the found one stays, and a goal without one gets the lane the route comes to within 30 m (else -1).
std::vector<int> route_goal_lanes(std::span<const RouteStretch> stretches, std::span<const double> goal_arcs_m,
                                  std::span<const int> found_lanes);

// Whether each goal is a turn gate: at the goal a lane of the route's direction runs beside the route's, and no way on
// along any such lane stays with the route. There the lane decides whether the route can be followed. A turn that the
// lane beside takes as well is none, nor is one without a lane beside it. Each gate gets the route's direction in front of
// it (RouteGoalWindow::set_turn_gates), a goal that is none {0, 0}.
std::vector<RouteGateDirection> route_goal_gates(const RoutePath &path, std::span<const double> goal_arcs_m,
                                                 const TownMap &town);

}  // namespace spc
