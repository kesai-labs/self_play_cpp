// Route goals of a co-sim ego and the yellow countdown: the port of PufferDrive opengigaflow/ocean/cosim/goals.py
// (RouteGoalWindow, route_goals_from_target_points) and light_timing.py (YellowCountdown).
#pragma once

#include "sim/sim_api.h"

#include <array>
#include <cstdint>
#include <expected>
#include <functional>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace spc {

// One route goal in the bin frame: x, y, z and the local route direction (dir_x, dir_y), float32 as goals.py keeps
// them (ROUTE_GOAL_COLUMNS).
using RouteGoal = std::array<float, 5>;

// route_goals_from_target_points: the leaderboard's target points (CARLA frame, x y z) as bin-frame goals with the
// dense route's direction at the nearest dense point; leading goals within skip_radius of the ego's start (bin frame)
// are dropped (not the last). to_bin: the transform's loc_to_bin; target z must already be in the bin frame.
std::vector<RouteGoal> route_goals_from_target_points(
    const std::vector<std::array<double, 3>> &target_points, const std::vector<std::array<double, 3>> &dense_route,
    const std::function<std::pair<double, double>(double, double)> &to_bin, std::pair<double, double> start_xy_bin,
    double skip_radius);

// route_goals_from_xy: goal points (bin frame) as route goals at goals_z (empty: z 0), dir = previous goal -> goal,
// the first one's from origin_xy (the ego; without it zero, and the simulator snaps that goal by distance alone, the
// wrong branch at junctions). float64 differences, then float32.
std::vector<RouteGoal> route_goals_from_xy(const std::vector<std::array<double, 2>> &goals_xy,
                                           std::optional<std::array<double, 2>> origin_xy,
                                           std::span<const double> goals_z = {});

// A route goal as a turn gate (ours, cosim_route_lanes.hpp): the direction of the route's lane in front of it, a unit
// vector; {0, 0} for a goal that is none.
using RouteGateDirection = std::array<double, 2>;

// RouteGoalWindow: keeps the next num_goals route goals in the shadow env's goal slots of one agent.
class RouteGoalWindow {
  public:
    // sliding: refill to num_goals goals ahead after every consumed goal (the CARLA co-sims), instead of once the
    // window is exhausted. num_goals and goal_radius are the env's.
    RouteGoalWindow(std::vector<RouteGoal> goals, int num_goals, double goal_radius, bool sliding, int agent_idx = 0);

    // Ours (cosim_route_lanes.hpp), for a window that has pushed nothing yet, one value for each route goal:
    // the lane of each, in place of the one the simulator finds at its position (-1 keeps that one);
    void set_goal_lanes(std::vector<int> lanes);
    // the turn gates among them, which count as reached at gate_radius_m, the others at goal_radius. sync tells the
    // simulator the current goal's radius, which is what the policy is shown; without gates it keeps the one it has. A gate
    // that the ego passes on another lane, up to 8 m beside it, is skipped once its radius lies behind the ego, whatever
    // way the ego takes from there: a goal that stays behind makes these policies back up or turn round.
    void set_turn_gates(std::vector<RouteGateDirection> directions, double gate_radius_m);
    bool is_turn_gate(int goal) const {
        return !gate_directions_.empty() && gate_directions_[static_cast<size_t>(goal)] != RouteGateDirection{0.0, 0.0};
    }
    double goal_radius(int goal) const { return is_turn_gate(goal) ? gate_radius_m_ : goal_radius_; }

    // sync: pushes the next window when the current one is exhausted (sliding: when a goal was consumed) or the ego
    // has passed its current goal along the route; off the route (more than 8 m away) it keeps the window. Returns
    // true when it pushed. Errors come from the simulator's setters. It is next_window_start with the agent's goal
    // progress read from the simulator, then the push of window() and window_pushed().
    std::expected<bool, std::string> sync(SimVecEnv *vec, double ego_x, double ego_y);

    // sync's decision without the simulator (tests drive it with a progress of their own): the window start to push
    // for the agent's goal progress (its current goal index in the window and the window's goal count) and the ego's
    // position, nullopt to keep the window; 0 before the first push. Sets current_index like sync.
    std::optional<int> next_window_start(int current_goal_idx, int goal_count, double ego_x, double ego_y);
    // The goals of the window that starts at start (at most num_goals), and the state after the simulator took them.
    std::span<const RouteGoal> window(int start) const;
    void window_pushed(int start);

    // (arc length, lateral distance) of the ego on the goal polyline between two goal indices.
    std::pair<double, double> route_progress(double ego_x, double ego_y, int first_goal, int last_goal) const;

    const std::vector<int> &goal_lanes() const { return goal_lanes_; }  // empty without set_goal_lanes

    int current_index() const { return current_index_; }
    int window_start() const { return window_start_; }
    const std::vector<RouteGoal> &goals() const { return goals_; }

  private:
    std::expected<void, std::string> push(SimVecEnv *vec, int start);
    bool passed_turn_gate(int goal, double ego_x, double ego_y) const;

    std::vector<RouteGoal> goals_;
    std::vector<double> arc_length_;  // route progress of each goal (float32 sums, as goals.py computes them)
    std::vector<int> goal_lanes_;     // set_goal_lanes; empty: the simulator's
    std::vector<RouteGateDirection> gate_directions_;  // set_turn_gates; empty: no gates, the radius is never set
    double gate_radius_m_ = 0.0;
    int num_goals_;
    double goal_radius_;
    bool sliding_;
    int agent_idx_;
    int window_start_ = 0;
    int current_index_ = 0;  // route index of the goal the ego heads for
    bool pushed_ = false;
};

// YellowCountdown: the yellow left on lights without a phase timer, counted from first sight with the shortest
// trained yellow, at least min_remaining_s.
class YellowCountdown {
  public:
    YellowCountdown(double assumed_total_s, double min_remaining_s);
    // The lights yellow at now_s -> their remaining yellow; a light missing from a tick restarts its countdown.
    std::map<int64_t, double> tick(const std::vector<int64_t> &yellow_keys, double now_s);

  private:
    double assumed_total_s_;
    double min_remaining_s_;
    std::map<int64_t, double> onset_s_;
};

}  // namespace spc
