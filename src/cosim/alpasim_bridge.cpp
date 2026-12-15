#include "cosim/alpasim_bridge.hpp"

#include "cosim/cosim_numeric.hpp"

#include <algorithm>
#include <cmath>
#include <format>
#include <numbers>
#include <set>

namespace spc {

namespace {

// Python's sequence index: a negative index counts from the end.
size_t python_index(int64_t index, size_t size) {
    return static_cast<size_t>(index < 0 ? index + static_cast<int64_t>(size) : index);
}

// route_goals.py RouteGoals: where the goals of a session without a route lie ahead of the rig, and how far goal 2
// lies beyond goal 1.
constexpr double kRouteFirstPointM = 800.0 / 19.0, kRouteLastPointM = 80.0, kRouteBeyondM = 200.0;
// dynamics.py: motion_from_poses' window and the jerk integrator's limits (ACCEL_LONG_LIMIT, ACCEL_LAT_LIMIT, the
// steering angle's).
constexpr double kMotionWindowS = 0.5;
constexpr double kAccelLongMin = -5.0, kAccelLongMax = 2.5, kAccelLatLimit = 4.0, kTakeoverSteeringLimit = 0.55;

// dynamics.py _clip: max(low, min(high, value)) as Python evaluates it (a NaN value gives high).
double python_clip(double value, double low, double high) { return std::max(low, std::min(high, value)); }

// np.polyfit(t, values, 2) for three value series over the same times: the coefficients (of t^2, of t, the constant)
// of each least-squares parabola. A QR decomposition of the columns t^2, t, 1 by modified Gram-Schmidt, each series
// reduced against the orthonormal columns in turn, then the back substitution; all in long double (x87's 64-bit
// mantissa here), so the doubles returned are the exact solution's to a few 1e-18 of the data's scale. The times
// must hold at least three different values.
std::array<std::array<double, 3>, 3> quadratic_fits(std::span<const double> t,
                                                    const std::array<std::span<const double>, 3> &values) {
    const size_t rows = t.size();
    std::array<std::vector<long double>, 3> q;
    for (std::vector<long double> &column : q) column.resize(rows);
    for (size_t i = 0; i < rows; ++i) {
        const long double ti = t[i];
        q[0][i] = ti * ti;
        q[1][i] = ti;
        q[2][i] = 1.0L;
    }
    auto dot = [rows](const std::vector<long double> &a, const std::vector<long double> &b) {
        long double sum = 0.0L;
        for (size_t i = 0; i < rows; ++i) sum += a[i] * b[i];
        return sum;
    };
    long double r[3][3] = {};
    for (size_t j = 0; j < 3; ++j) {
        r[j][j] = std::sqrt(dot(q[j], q[j]));
        for (size_t i = 0; i < rows; ++i) q[j][i] /= r[j][j];
        for (size_t k = j + 1; k < 3; ++k) {
            r[j][k] = dot(q[j], q[k]);
            for (size_t i = 0; i < rows; ++i) q[k][i] -= r[j][k] * q[j][i];
        }
    }
    std::array<std::array<double, 3>, 3> fits{};
    for (size_t series = 0; series < 3; ++series) {
        std::vector<long double> rest(values[series].begin(), values[series].end());
        long double z[3] = {};
        for (size_t j = 0; j < 3; ++j) {
            z[j] = dot(q[j], rest);
            for (size_t i = 0; i < rows; ++i) rest[i] -= z[j] * q[j][i];
        }
        const long double c2 = z[2] / r[2][2];
        const long double c1 = (z[1] - r[1][2] * c2) / r[1][1];
        const long double c0 = (z[0] - r[0][1] * c1 - r[0][2] * c2) / r[0][0];
        fits[series] = {static_cast<double>(c0), static_cast<double>(c1), static_cast<double>(c2)};
    }
    return fits;
}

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

const AlpasimGoalPoints &AlpasimRouteGoals::update(std::span<const std::array<double, 2>> waypoints_rig, double rig_x,
                                                   double rig_y, double rig_yaw) {
    const double cos_yaw = std::cos(rig_yaw), sin_yaw = std::sin(rig_yaw);
    std::vector<std::array<double, 2>> route;  // the finite waypoints, scene-local
    route.reserve(waypoints_rig.size());
    for (const std::array<double, 2> &w : waypoints_rig) {
        if (!std::isfinite(w[0]) || !std::isfinite(w[1])) continue;
        route.push_back({rig_x + cos_yaw * w[0] - sin_yaw * w[1], rig_y + sin_yaw * w[0] + cos_yaw * w[1]});
    }
    if (route.size() < 2) {
        if (!last_) {
            last_.emplace();
            const double ahead[3] = {kRouteFirstPointM, kRouteLastPointM, kRouteLastPointM + kRouteBeyondM};
            for (size_t k = 0; k < 3; ++k) (*last_)[k] = {rig_x + ahead[k] * cos_yaw, rig_y + ahead[k] * sin_yaw};
        }
        return *last_;
    }
    const auto [ax, ay] = route.front();
    const auto [bx, by] = route.back();
    const double chord = py::hypot(bx - ax, by - ay);
    double dx = 0.0, dy = 0.0;
    if (chord > 1.0) {
        dx = (bx - ax) / chord;
        dy = (by - ay) / chord;
    } else {  // the direction of the route's last segment
        const auto [cx, cy] = route[route.size() - 2];
        const double length = std::max(py::hypot(bx - cx, by - cy), 1e-9);
        dx = (bx - cx) / length;
        dy = (by - cy) / length;
    }
    last_ = AlpasimGoalPoints{{{ax, ay}, {bx, by}, {bx + kRouteBeyondM * dx, by + kRouteBeyondM * dy}}};
    return *last_;
}

AlpasimGoalWrite alpasim_goal_write(const AlpasimGoalPoints &goals_bin, double ego_x, double ego_y, double ego_z) {
    AlpasimGoalWrite write;
    // goals = np.asarray(goals, np.float32); steps = np.diff(np.vstack([[[ego.x, ego.y]], goals]), axis=0), float64
    double previous_x = ego_x, previous_y = ego_y;
    for (size_t k = 0; k < 3; ++k) {
        write.x[k] = static_cast<float>(goals_bin[k][0]);
        write.y[k] = static_cast<float>(goals_bin[k][1]);
        write.z[k] = static_cast<float>(ego_z);
        const double step_x = static_cast<double>(write.x[k]) - previous_x;
        const double step_y = static_cast<double>(write.y[k]) - previous_y;
        // np.linalg.norm(steps, axis=1): sqrt of the sum of squares; np.maximum(norm, 1e-6)
        const double norm = std::sqrt(step_x * step_x + step_y * step_y);
        const double divisor = std::isnan(norm) || norm >= 1e-6 ? norm : 1e-6;
        write.dir_x[k] = static_cast<float>(step_x / divisor);
        write.dir_y[k] = static_cast<float>(step_y / divisor);
        previous_x = write.x[k];
        previous_y = write.y[k];
    }
    return write;
}

std::expected<AlpasimMotion, std::string> alpasim_motion_from_poses(std::span<const AlpasimPose> poses) {
    if (poses.empty()) return std::unexpected("no ego poses to fit the ego's motion to");
    // t = np.array([timestamps]) / 1e6; t = t - t[-1]; recent = t >= -0.5 - 1e-6
    std::vector<double> t(poses.size()), raw_yaw(poses.size());
    for (size_t i = 0; i < poses.size(); ++i) {
        t[i] = static_cast<double>(poses[i].timestamp_us) / 1e6;
        const auto &q = poses[i].quaternion_wxyz;
        raw_yaw[i] = alpasim_quaternion_yaw(q[0], q[1], q[2], q[3]);
    }
    const double latest = t.back();
    for (double &value : t) value = value - latest;
    const std::vector<double> yaw = py::unwrap(raw_yaw);  // over every pose, as the reference
    std::vector<double> recent_t, recent_x, recent_y, recent_yaw;
    for (size_t i = 0; i < poses.size(); ++i) {
        if (!(t[i] >= -kMotionWindowS - 1e-6)) continue;
        recent_t.push_back(t[i]);
        recent_x.push_back(poses[i].position[0]);
        recent_y.push_back(poses[i].position[1]);
        recent_yaw.push_back(yaw[i]);
    }
    if (recent_t.size() < 3) {
        return std::unexpected(std::format("need at least 3 poses in the last 0.5 s, got {}", recent_t.size()));
    }
    std::vector<double> distinct = recent_t;
    std::sort(distinct.begin(), distinct.end());
    const size_t distinct_times = static_cast<size_t>(std::unique(distinct.begin(), distinct.end()) - distinct.begin());
    if (distinct_times < 3) {
        return std::unexpected(std::format("the {} poses of the last 0.5 s have only {} different times: no parabola "
                                           "through them",
                                           recent_t.size(), distinct_times));
    }
    const auto [fit_x, fit_y, fit_yaw] = quadratic_fits(recent_t, {recent_x, recent_y, recent_yaw});
    const double cos_yaw = std::cos(yaw.back()), sin_yaw = std::sin(yaw.back());
    return AlpasimMotion{.forward_speed = fit_x[1] * cos_yaw + fit_y[1] * sin_yaw,
                         .lateral_speed = -fit_x[1] * sin_yaw + fit_y[1] * cos_yaw,
                         .yaw_rate = fit_yaw[1],
                         .accel_long = 2.0 * (fit_x[0] * cos_yaw + fit_y[0] * sin_yaw)};
}

AlpasimIntegratorState alpasim_takeover_state(double speed, double yaw_rate, double accel_long, double wheelbase) {
    const double speed_effective = std::max(std::fabs(speed), 1.0);
    const double accel_lat = python_clip(speed * speed * yaw_rate / speed_effective, -kAccelLatLimit, kAccelLatLimit);
    const double steering = python_clip(std::atan(accel_lat / (speed_effective * speed_effective) * wheelbase),
                                        -kTakeoverSteeringLimit, kTakeoverSteeringLimit);
    return AlpasimIntegratorState{.accel_long = python_clip(accel_long, kAccelLongMin, kAccelLongMax),
                                  .accel_lat = accel_lat,
                                  .steering = steering};
}

}  // namespace spc
