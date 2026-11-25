#include "cosim/alpasim_bridge.hpp"

#include "cosim/cosim_numeric.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <set>

namespace spc {

namespace {

// np.argmin: the first minimum, or the first NaN when there is one (numpy propagates NaN as the minimum).
size_t numpy_argmin(std::span<const double> values) {
    size_t best = 0;
    for (size_t i = 0; i < values.size(); ++i) {
        if (std::isnan(values[i])) return i;
        if (values[i] < values[best]) best = i;
    }
    return best;
}

// Python's sequence index: a negative index counts from the end.
size_t python_index(int64_t index, size_t size) {
    return static_cast<size_t>(index < 0 ? index + static_cast<int64_t>(size) : index);
}

constexpr double kSnapRadiusM = 6.0;           // _snap_to_lane: best_d2 starts at 6.0 ** 2
constexpr double kSnapMaxCrossSin = 0.7071;    // within 45 degrees of the heading
constexpr double kTimeGoalMinSpacingM = 20.0;  // _time_goals: goals at least 20 m apart
constexpr double kRouteGoalMinSpacingM = 20.0, kRouteGoalMaxSpacingM = 200.0;
constexpr double kRouteTangentHalfSpanM = 1.0;  // ROUTE_TANGENT_HALF_SPAN_M
constexpr double kRouteGoalsAheadStepM = 30.0;  // _route_goals_ahead: a route point every 30 m of arc
constexpr double kRouteGoalsAheadMarginM = 5.0;
constexpr int kLaneFreeway = 1, kLaneSurfaceStreet = 2;

}  // namespace

double alpasim_quaternion_yaw(double w, double x, double y, double z) {
    return std::atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z));
}

AlpasimRigConverter::AlpasimRigConverter(std::array<double, 3> centroid, std::array<double, 3> rig_to_aabb,
                                         double ego_height)
    : centroid_(centroid), rig_to_aabb_(rig_to_aabb), ego_height_(ego_height) {}

AlpasimEgoState AlpasimRigConverter::ego(const AlpasimEgoObservation &observation, double accel_long) const {
    const auto [cx, cy, cz] = centroid_;
    const auto [ox, oy, oz] = rig_to_aabb_;
    const auto &q = observation.quaternion_wxyz;
    const double yaw = alpasim_quaternion_yaw(q[0], q[1], q[2], q[3]);
    const double cos_yaw = std::cos(yaw), sin_yaw = std::sin(yaw);
    const double yaw_rate = observation.yaw_rate;
    const double vx_rig = observation.velocity_xy_rig[0] - yaw_rate * oy;
    const double vy_rig = observation.velocity_xy_rig[1] + yaw_rate * ox;
    const auto &p = observation.position;
    AlpasimEgoState state;
    state.x = p[0] + cos_yaw * ox - sin_yaw * oy - cx;
    state.y = p[1] + sin_yaw * ox + cos_yaw * oy - cy;
    state.z = p[2] + oz - cz - 0.5 * ego_height_;
    state.heading = yaw;
    state.vx = cos_yaw * vx_rig - sin_yaw * vy_rig;
    state.vy = sin_yaw * vx_rig + cos_yaw * vy_rig;
    state.yaw_rate = yaw_rate;
    state.accel_long = accel_long;
    return state;
}

std::vector<AlpasimActorState> AlpasimRigConverter::actors(std::span<const AlpasimActorObservation> observations,
                                                           std::optional<double> dt) {
    const auto [cx, cy, cz] = centroid_;
    std::vector<AlpasimActorState> actors;
    actors.reserve(observations.size());
    std::map<std::string, std::array<double, 2>> current;
    for (const AlpasimActorObservation &a : observations) {
        const auto before = previous_xy_.find(a.actor_id);
        double avx = 0.0, avy = 0.0;
        if (before != previous_xy_.end() && dt) {
            avx = (a.x - before->second[0]) / *dt;
            avy = (a.y - before->second[1]) / *dt;
        }
        current[a.actor_id] = {a.x, a.y};
        actors.push_back(AlpasimActorState{.actor_id = a.actor_id,
                                           .x = a.x - cx,
                                           .y = a.y - cy,
                                           .z = a.z - cz - 0.5 * a.height,
                                           .heading = a.yaw,
                                           .vx = avx,
                                           .vy = avy,
                                           .length = a.length,
                                           .width = a.width,
                                           .label = a.label});
    }
    previous_xy_ = std::move(current);
    return actors;
}

bool alpasim_is_vru_label(std::string_view label) {
    static const std::set<std::string, std::less<>> kVruTokens = {"person",  "pedestrian", "rider",     "cyclist",
                                                                  "bicycle", "bike",       "motorcycle"};
    std::string token;
    for (size_t i = 0; i <= label.size(); ++i) {
        const char c = i < label.size() ? label[i] : '\0';
        const char lower = (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
        if (lower >= 'a' && lower <= 'z') {
            token.push_back(lower);
            continue;
        }
        if (!token.empty() && kVruTokens.contains(token)) return true;
        token.clear();
    }
    return false;
}

double alpasim_steering(double steering, double wheelbase) {
    const double value = std::atan(std::tan(steering) * kAlpasimWheelbaseM / wheelbase);
    return std::max(-kAlpasimSteeringLimitRad, std::min(kAlpasimSteeringLimitRad, value));  // _clip
}

AlpasimRoute alpasim_route(const TownMap &bin) {
    AlpasimRoute route;
    if (bin.agents.empty()) return route;
    for (const int lane_id : bin.agents[0].route) {
        if (lane_id < 0 || static_cast<size_t>(lane_id) >= bin.roads.size()) continue;  // `if lane_id in lanes`
        const TownRoad &lane = bin.roads[static_cast<size_t>(lane_id)];
        for (size_t i = 0; i < lane.x.size(); ++i) route.points.push_back({lane.x[i], lane.y[i], lane.z[i]});
    }
    if (route.points.empty()) return route;
    route.arc.push_back(0.0);
    double cumulative = 0.0;
    for (size_t i = 1; i < route.points.size(); ++i) {
        // np.hypot of np.diff (libm's hypot), np.cumsum in order
        cumulative += std::hypot(route.points[i][0] - route.points[i - 1][0], route.points[i][1] - route.points[i - 1][1]);
        route.arc.push_back(cumulative);
    }
    return route;
}

std::optional<std::array<double, 3>> alpasim_snap_to_lane(const TownMap &bin, double x, double y, double heading) {
    std::optional<std::array<double, 3>> best;
    double best_d2 = kSnapRadiusM * kSnapRadiusM;
    const double hx = std::cos(heading), hy = std::sin(heading);
    std::vector<double> t, px, py, d2;
    for (const TownRoad &road : bin.roads) {
        if (road.type != kLaneFreeway && road.type != kLaneSurfaceStreet) continue;
        const size_t points = road.x.size();
        if (points < 2) continue;
        const size_t segments = points - 1;
        t.assign(segments, 0.0);
        px.assign(segments, 0.0);
        py.assign(segments, 0.0);
        d2.assign(segments, 0.0);
        bool any_aligned = false;
        for (size_t k = 0; k < segments; ++k) {
            const double x0 = road.x[k], y0 = road.y[k];
            const double dx = static_cast<double>(road.x[k + 1]) - x0, dy = static_cast<double>(road.y[k + 1]) - y0;
            const double length = std::hypot(dx, dy);
            const bool ok = length > 1e-3;
            const double norm = std::max(length, 1e-9);  // np.maximum (NaN stays NaN)
            const double ux = ok ? dx / norm : 0.0, uy = ok ? dy / norm : 0.0;
            const bool aligned = ok && std::fabs(hx * uy - hy * ux) <= kSnapMaxCrossSin && hx * ux + hy * uy >= 0.0;
            any_aligned = any_aligned || aligned;
            t[k] = py::clip(((x - x0) * dx + (y - y0) * dy) / std::max(length * length, 1e-9), 0.0, 1.0);
            px[k] = x0 + t[k] * dx;
            py[k] = y0 + t[k] * dy;
            d2[k] = aligned ? (px[k] - x) * (px[k] - x) + (py[k] - y) * (py[k] - y)
                            : std::numeric_limits<double>::infinity();
        }
        if (!any_aligned) continue;
        const size_t k = numpy_argmin(d2);
        if (d2[k] < best_d2) {
            best_d2 = d2[k];
            const double z0 = road.z[k], z1 = road.z[k + 1];
            best = std::array<double, 3>{px[k], py[k], z0 + t[k] * (z1 - z0)};
        }
    }
    return best;
}

std::vector<std::array<double, 5>> alpasim_time_goals(const TownMap &bin, int init_step, double spacing_s,
                                                      double control_dt, const AlpasimRoute &route) {
    std::vector<std::array<double, 5>> goals;
    if (bin.agents.empty()) return goals;
    const TownAgent &ego = bin.agents[0];
    const int steps = static_cast<int>(ego.x.size());
    const int step = std::max(1, static_cast<int>(std::nearbyint(spacing_s / control_dt)));  // round(): half to even
    const size_t origin_index = python_index(init_step, ego.x.size());
    const std::array<double, 2> origin = {ego.x[origin_index], ego.y[origin_index]};
    int last_valid = -1;
    for (int t = 0; t < steps; ++t) {
        if (ego.valid[static_cast<size_t>(t)]) last_valid = t;
    }
    if (last_valid < 0) last_valid = init_step;  // max(..., default=init_step)
    for (int t = init_step + step; t < last_valid + 1; t += step) {
        const size_t i = static_cast<size_t>(t);
        if (!ego.valid[i]) continue;
        const std::optional<std::array<double, 3>> snapped = alpasim_snap_to_lane(bin, ego.x[i], ego.y[i], ego.h[i]);
        const std::array<double, 2> previous = goals.empty() ? origin : std::array<double, 2>{goals.back()[0], goals.back()[1]};
        if (snapped && py::dist((*snapped)[0], (*snapped)[1], previous[0], previous[1]) >= kTimeGoalMinSpacingM) {
            const double h = ego.h[i];
            goals.push_back({(*snapped)[0], (*snapped)[1], (*snapped)[2], std::cos(h), std::sin(h)});
        }
    }
    if (route.points.size() >= 2) {
        const size_t last = python_index(last_valid, ego.x.size());
        const double speed = py::hypot(ego.vx[last], ego.vy[last]);
        const double spacing_m = std::min(kRouteGoalMaxSpacingM, std::max(kRouteGoalMinSpacingM, speed * spacing_s));
        const std::array<double, 2> anchor =
            goals.empty() ? origin : std::array<double, 2>{goals.back()[0], goals.back()[1]};
        std::vector<double> distance(route.points.size());
        for (size_t i = 0; i < route.points.size(); ++i) {
            distance[i] = std::hypot(route.points[i][0] - anchor[0], route.points[i][1] - anchor[1]);  // np.hypot
        }
        const size_t k = numpy_argmin(distance);
        std::array<std::vector<double>, 3> column;
        for (size_t c = 0; c < 3; ++c) {
            column[c].resize(route.points.size());
            for (size_t i = 0; i < route.points.size(); ++i) column[c][i] = route.points[i][c];
        }
        for (const double s : py::arange(route.arc[k] + spacing_m, route.arc.back(), spacing_m)) {
            const double x = py::interp(s, route.arc, column[0]);
            const double y = py::interp(s, route.arc, column[1]);
            const double z = py::interp(s, route.arc, column[2]);
            const double ahead_x = py::interp(s + kRouteTangentHalfSpanM, route.arc, column[0]);
            const double ahead_y = py::interp(s + kRouteTangentHalfSpanM, route.arc, column[1]);
            const double behind_x = py::interp(s + -kRouteTangentHalfSpanM, route.arc, column[0]);
            const double behind_y = py::interp(s + -kRouteTangentHalfSpanM, route.arc, column[1]);
            goals.push_back({x, y, z, ahead_x - behind_x, ahead_y - behind_y});
        }
    }
    return goals;
}

std::vector<std::array<double, 3>> alpasim_route_goals_ahead(const AlpasimRoute &route, double ego_x, double ego_y,
                                                             double goal_radius) {
    std::vector<std::array<double, 3>> goals;
    const size_t points = route.points.size();
    if (points < 2) return goals;
    std::vector<double> distance(points);
    for (size_t i = 0; i < points; ++i) distance[i] = std::hypot(route.points[i][0] - ego_x, route.points[i][1] - ego_y);
    const size_t nearest = numpy_argmin(distance);
    // np.unique(np.searchsorted(arc, np.arange(0, arc[-1], 30)).clip(0, n - 1)), then with n - 1 appended
    std::set<size_t> indices;
    for (const double s : py::arange(0.0, route.arc.back(), kRouteGoalsAheadStepM)) {
        const auto found = std::lower_bound(route.arc.begin(), route.arc.end(), s) - route.arc.begin();
        indices.insert(std::min(static_cast<size_t>(found), points - 1));
    }
    indices.insert(points - 1);
    const double threshold = route.arc[nearest] + goal_radius + kRouteGoalsAheadMarginM;
    for (const size_t i : indices) {
        if (route.arc[i] >= threshold) goals.push_back(route.points[i]);
    }
    return goals;
}

std::vector<std::array<float, 5>> alpasim_logged_ego_boxes(const TownAgent &ego, int64_t rig_t0_us, double bin_dt,
                                                           double length, double width,
                                                           std::span<const int64_t> capture_times_us) {
    std::vector<std::array<float, 5>> rows;
    rows.reserve(capture_times_us.size());
    const int64_t step_count = static_cast<int64_t>(ego.x.size());
    std::optional<std::array<double, 5>> last;
    for (const int64_t time_us : capture_times_us) {
        const double step = static_cast<double>(time_us - rig_t0_us) / (bin_dt * 1e6);
        const int64_t lo = std::min(static_cast<int64_t>(step), step_count - 2);  // int(): toward zero
        const double weight = std::min(step - static_cast<double>(lo), 1.0);
        const size_t i0 = python_index(lo, ego.x.size()), i1 = python_index(lo + 1, ego.x.size());
        if (ego.valid[i0] && ego.valid[i1]) {
            const double heading_delta = std::remainder(static_cast<double>(ego.h[i1]) - ego.h[i0], 2.0 * std::numbers::pi);
            last = std::array<double, 5>{static_cast<double>(ego.x[i0]) + weight * (static_cast<double>(ego.x[i1]) - ego.x[i0]),
                                         static_cast<double>(ego.y[i0]) + weight * (static_cast<double>(ego.y[i1]) - ego.y[i0]),
                                         static_cast<double>(ego.h[i0]) + weight * heading_delta, length, width};
        } else if (!last) {
            last = std::array<double, 5>{ego.x[i0], ego.y[i0], ego.h[i0], length, width};
        }
        rows.push_back({static_cast<float>((*last)[0]), static_cast<float>((*last)[1]), static_cast<float>((*last)[2]),
                        static_cast<float>((*last)[3]), static_cast<float>((*last)[4])});
    }
    return rows;
}

}  // namespace spc
