#include "cosim/cosim_goals.hpp"

#include "cosim/cosim_numeric.hpp"

#include <algorithm>
#include <cmath>
#include <format>
#include <stdexcept>

namespace spc {

namespace {

constexpr double kRouteMaxLateralM = 8.0;  // goals.py ROUTE_MAX_LATERAL_M: farther off the route no goal is skipped
// A turn gate is passed only this near behind it: a route may come to it later from elsewhere
constexpr double kGatePassedMaxM = 15.0;

}  // namespace

std::vector<RouteGoal> route_goals_from_target_points(
    const std::vector<std::array<double, 3>> &target_points, const std::vector<std::array<double, 3>> &dense_route,
    const std::function<std::pair<double, double>(double, double)> &to_bin, std::pair<double, double> start_xy_bin,
    double skip_radius) {
    if (target_points.empty() || dense_route.size() < 2) {
        throw std::invalid_argument(
            "route_goals_from_target_points needs target points and a dense route of >= 2 points");
    }
    std::vector<std::pair<double, double>> dense_bin;
    for (const auto &point : dense_route) dense_bin.push_back(to_bin(point[0], point[1]));
    std::vector<std::array<double, 5>> goals;
    for (const auto &[tx, ty, tz] : target_points) {
        size_t nearest = 0;
        double nearest_dist = 0.0;
        for (size_t k = 0; k < dense_route.size(); ++k) {
            const double dist = std::hypot(dense_route[k][0] - tx, dense_route[k][1] - ty);
            if (k == 0 || dist < nearest_dist) {
                nearest = k;
                nearest_dist = dist;
            }
        }
        const size_t k = std::max<size_t>(nearest, 1);
        const auto [bx, by] = to_bin(tx, ty);
        goals.push_back({bx, by, tz, dense_bin[k].first - dense_bin[k - 1].first,
                         dense_bin[k].second - dense_bin[k - 1].second});
    }
    size_t first = 0;
    while (first + 1 < goals.size()
           && std::hypot(goals[first][0] - start_xy_bin.first, goals[first][1] - start_xy_bin.second) < skip_radius) {
        ++first;
    }
    std::vector<RouteGoal> result;
    for (size_t g = first; g < goals.size(); ++g) {
        RouteGoal goal;
        for (size_t c = 0; c < 5; ++c) goal[c] = static_cast<float>(goals[g][c]);
        result.push_back(goal);
    }
    return result;
}

std::vector<RouteGoal> route_goals_from_xy(const std::vector<std::array<double, 2>> &goals_xy,
                                           std::optional<std::array<double, 2>> origin_xy,
                                           std::span<const double> goals_z) {
    if (!goals_z.empty() && goals_z.size() != goals_xy.size()) {
        throw std::invalid_argument("route_goals_from_xy: goals_z needs one value per goal");
    }
    std::vector<RouteGoal> goals;
    goals.reserve(goals_xy.size());
    for (size_t k = 0; k < goals_xy.size(); ++k) {
        // prev = vstack([origin_xy or xy[:1], xy[:-1]])
        const std::array<double, 2> &previous = k > 0 ? goals_xy[k - 1] : (origin_xy ? *origin_xy : goals_xy[0]);
        const auto &xy = goals_xy[k];
        const float z = goals_z.empty() ? 0.0f : static_cast<float>(goals_z[k]);
        goals.push_back({static_cast<float>(xy[0]), static_cast<float>(xy[1]), z,
                         static_cast<float>(xy[0] - previous[0]), static_cast<float>(xy[1] - previous[1])});
    }
    return goals;
}

RouteGoalWindow::RouteGoalWindow(std::vector<RouteGoal> goals, int num_goals, double goal_radius, bool sliding,
                                 int agent_idx)
    : goals_(std::move(goals)), num_goals_(num_goals), goal_radius_(goal_radius), sliding_(sliding),
      agent_idx_(agent_idx) {
    if (goals_.empty()) throw std::invalid_argument("RouteGoalWindow needs at least one route goal");
    // segment lengths in float32 (np.hypot of the float32 differences), summed in float32 (np.cumsum)
    arc_length_.push_back(0.0);
    float cumulative = 0.0f;
    for (size_t k = 1; k < goals_.size(); ++k) {
        const float dx = goals_[k][0] - goals_[k - 1][0];
        const float dy = goals_[k][1] - goals_[k - 1][1];
        const float length = std::hypot(dx, dy);
        cumulative = k == 1 ? length : cumulative + length;
        arc_length_.push_back(cumulative);
    }
}

void RouteGoalWindow::set_goal_lanes(std::vector<int> lanes) {
    if (pushed_ || lanes.size() != goals_.size()) {
        throw std::invalid_argument("RouteGoalWindow::set_goal_lanes: one lane for each goal, before the first push");
    }
    goal_lanes_ = std::move(lanes);
}

void RouteGoalWindow::set_turn_gates(std::vector<RouteGateDirection> directions, double gate_radius_m) {
    if (pushed_ || directions.size() != goals_.size()) {
        throw std::invalid_argument("RouteGoalWindow::set_turn_gates: one direction for each goal, before the first push");
    }
    gate_directions_ = std::move(directions);
    gate_radius_m_ = gate_radius_m;
}

bool RouteGoalWindow::passed_turn_gate(int goal, double ego_x, double ego_y) const {
    if (!is_turn_gate(goal)) return false;
    const RouteGateDirection &direction = gate_directions_[static_cast<size_t>(goal)];
    const double dx = ego_x - goals_[static_cast<size_t>(goal)][0], dy = ego_y - goals_[static_cast<size_t>(goal)][1];
    const double past = dx * direction[0] + dy * direction[1], aside = dy * direction[0] - dx * direction[1];
    return past > gate_radius_m_ && past < kGatePassedMaxM && std::abs(aside) <= kRouteMaxLateralM;
}

std::pair<double, double> RouteGoalWindow::route_progress(double ego_x, double ego_y, int first_goal,
                                                          int last_goal) const {
    const int last = std::min(last_goal, static_cast<int>(goals_.size()) - 1);
    if (last <= first_goal) {
        const auto &goal = goals_[static_cast<size_t>(first_goal)];
        return {arc_length_[static_cast<size_t>(first_goal)],
                std::hypot(static_cast<double>(goal[0]) - ego_x, static_cast<double>(goal[1]) - ego_y)};
    }
    int best = 0;
    double best_dist = 0.0, best_t = 0.0, best_length_sq = 0.0;
    for (int k = first_goal; k < last; ++k) {
        const double ax = goals_[static_cast<size_t>(k)][0], ay = goals_[static_cast<size_t>(k)][1];
        const double bx = goals_[static_cast<size_t>(k + 1)][0], by = goals_[static_cast<size_t>(k + 1)][1];
        const double dx = bx - ax, dy = by - ay;
        const double length_sq = std::max(dx * dx + dy * dy, 1e-9);
        const double t = py::clip(((ego_x - ax) * dx + (ego_y - ay) * dy) / length_sq, 0.0, 1.0);
        const double dist = std::hypot(ax + t * dx - ego_x, ay + t * dy - ego_y);
        if (k == first_goal || dist < best_dist) {
            best = k - first_goal;
            best_dist = dist;
            best_t = t;
            best_length_sq = length_sq;
        }
    }
    return {arc_length_[static_cast<size_t>(first_goal + best)] + best_t * std::sqrt(best_length_sq), best_dist};
}

std::expected<bool, std::string> RouteGoalWindow::sync(SimVecEnv *vec, double ego_x, double ego_y) {
    int current_goal_idx = 0, goal_count = 0;
    if (pushed_) {
        char error[SIM_ERROR_CAPACITY] = {};
        if (sim_cosim_agent_goal_progress(vec, agent_idx_, &current_goal_idx, &goal_count, error, sizeof error) != 0) {
            return std::unexpected(std::string(error));
        }
    }
    const std::optional<int> start = next_window_start(current_goal_idx, goal_count, ego_x, ego_y);
    if (start) {
        if (auto pushed = push(vec, *start); !pushed) return std::unexpected(pushed.error());
    }
    if (!gate_directions_.empty()) {
        char error[SIM_ERROR_CAPACITY] = {};
        if (sim_cosim_set_agent_goal_radius(vec, agent_idx_, static_cast<float>(goal_radius(current_index_)), error,
                                            sizeof error)
            != 0) {
            return std::unexpected(std::string(error));
        }
    }
    return start.has_value();
}

std::optional<int> RouteGoalWindow::next_window_start(int current_goal_idx, int goal_count, double ego_x,
                                                      double ego_y) {
    if (!pushed_) return 0;
    int next_start = 0;
    if (current_goal_idx >= goal_count) {
        next_start = window_start_ + goal_count;
    } else {
        current_index_ = window_start_ + current_goal_idx;
        const auto [progress, lateral] =
            route_progress(ego_x, ego_y, std::max(current_index_ - 1, 0), current_index_ + num_goals_);
        const bool passed =
            lateral <= kRouteMaxLateralM
            && progress > arc_length_[static_cast<size_t>(current_index_)] + goal_radius(current_index_);
        next_start = passed ? static_cast<int>(std::upper_bound(arc_length_.begin(), arc_length_.end(), progress)
                                               - arc_length_.begin())
                            : window_start_;
        if (sliding_ && !passed) next_start = current_index_;
        if (!passed && passed_turn_gate(current_index_, ego_x, ego_y)) next_start = current_index_ + 1;
    }
    // window still live, or route exhausted: the last window stays saturated
    if (next_start == window_start_ || next_start >= static_cast<int>(goals_.size())) return std::nullopt;
    return next_start;
}

std::span<const RouteGoal> RouteGoalWindow::window(int start) const {
    const int count = std::min(num_goals_, static_cast<int>(goals_.size()) - start);
    return std::span<const RouteGoal>(goals_.data() + start, static_cast<size_t>(count));
}

void RouteGoalWindow::window_pushed(int start) {
    window_start_ = start;
    current_index_ = start;
    pushed_ = true;
}

std::expected<void, std::string> RouteGoalWindow::push(SimVecEnv *vec, int start) {
    std::vector<float> gx, gy, gz, gdx, gdy;
    for (const RouteGoal &goal : window(start)) {
        gx.push_back(goal[0]);
        gy.push_back(goal[1]);
        gz.push_back(goal[2]);
        gdx.push_back(goal[3]);
        gdy.push_back(goal[4]);
    }
    char error[SIM_ERROR_CAPACITY] = {};
    if (sim_cosim_set_agent_goals(vec, agent_idx_, static_cast<int>(gx.size()), gx.data(), gy.data(), gz.data(),
                                  gdx.data(), gdy.data(), error, sizeof error)
        != 0) {
        return std::unexpected(std::string(error));
    }
    if (!goal_lanes_.empty()
        && sim_cosim_set_agent_goal_lanes(vec, agent_idx_, static_cast<int>(gx.size()), goal_lanes_.data() + start, error,
                                          sizeof error)
               != 0) {
        return std::unexpected(std::string(error));
    }
    window_pushed(start);
    return {};
}

YellowCountdown::YellowCountdown(double assumed_total_s, double min_remaining_s)
    : assumed_total_s_(assumed_total_s), min_remaining_s_(min_remaining_s) {
    if (!(assumed_total_s > 0.0) || !(min_remaining_s > 0.0)) {
        throw std::invalid_argument(std::format("YellowCountdown needs positive durations. Got: {}, {}",
                                                assumed_total_s, min_remaining_s));
    }
}

std::map<int64_t, double> YellowCountdown::tick(const std::vector<int64_t> &yellow_keys, double now_s) {
    std::map<int64_t, double> onset;
    for (int64_t key : yellow_keys) {
        auto previous = onset_s_.find(key);
        onset[key] = previous == onset_s_.end() ? now_s : previous->second;
    }
    onset_s_ = std::move(onset);
    std::map<int64_t, double> remaining;
    for (const auto &[key, onset_s] : onset_s_) {
        remaining[key] = std::max(assumed_total_s_ - (now_s - onset_s), min_remaining_s_);
    }
    return remaining;
}

}  // namespace spc
