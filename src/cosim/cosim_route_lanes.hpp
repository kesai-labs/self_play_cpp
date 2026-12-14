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

// The lane the route drives on just past each goal, -1 where it is on none. At a junction's entry that is the route's own
// connector, behind it the lane the route leaves on. Asking the map at the goal itself names another lane there: several
// lanes begin and end in that point.
std::vector<int> route_goal_lanes(const RoutePath &path, std::span<const double> goal_arcs_m, const TownMap &town);

// Whether each goal is a turn gate: at the goal a lane of the route's direction runs beside the route's, and no way on
// along any such lane stays with the route. There the lane decides whether the route can be followed. A turn that the
// lane beside takes as well is none, nor is one without a lane beside it. Each gate gets the route's direction in front of
// it (RouteGoalWindow::set_turn_gates), a goal that is none {0, 0}.
std::vector<RouteGateDirection> route_goal_gates(const RoutePath &path, std::span<const double> goal_arcs_m,
                                                 const TownMap &town);

}  // namespace spc
