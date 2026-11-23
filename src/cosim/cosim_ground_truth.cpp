#include "cosim/cosim_ground_truth.hpp"

#include "cosim/cosim_numeric.hpp"

#include <algorithm>
#include <cmath>

namespace spc {

namespace {

// ground_truth.py constants (the Leaderboard 1.0 criteria they come from)
constexpr double kRedLightDistanceM = 15.0;           // RunningRedLightTest.DISTANCE_LIGHT
constexpr double kStopLineHalfWidthFraction = 0.4;    // of the lane width
constexpr double kTailCloseFraction = 0.8;
constexpr double kTailFarMarginM = 1.0;
constexpr double kStopSignSpeedThresholdMps = 0.1;    // RunningStopTest.SPEED_THRESHOLD
constexpr double kStopSignProximityM = 50.0;          // RunningStopTest.PROXIMITY_THRESHOLD
constexpr int kStopSignLookaheadSteps = 20;
constexpr double kStopSignLookaheadStepM = 1.0;
constexpr double kOutsideLaneAllowedDistanceM = 1.3;  // OutsideRouteLanesTest.ALLOWED_OUT_DISTANCE
constexpr double kWrongLaneMaxAngleDeg = 120.0;       // OutsideRouteLanesTest.MAX_ALLOWED_VEHICLE_ANGLE
enum { kStateX = 0, kStateY = 1, kStateYawDeg = 3, kStateVx = 4, kStateVy = 5, kStateVz = 6 };
enum { kLaneDrivingDistance, kLaneDrivingWidth, kLaneParkingDistance, kLaneParkingWidth, kLaneYawDeg, kLaneIsJunction };

using Point = std::array<double, 2>;

double orientation(const Point &p, const Point &q, const Point &r) {
    return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]);
}

bool on_segment(const Point &p, const Point &q, const Point &r) {
    return std::min(p[0], q[0]) <= r[0] && r[0] <= std::max(p[0], q[0]) && std::min(p[1], q[1]) <= r[1]
           && r[1] <= std::max(p[1], q[1]);
}

// segments_intersect: proper or touching intersection of a0-a1 and b0-b1
bool segments_intersect(const Point &a0, const Point &a1, const Point &b0, const Point &b1) {
    const double o1 = orientation(a0, a1, b0), o2 = orientation(a0, a1, b1);
    const double o3 = orientation(b0, b1, a0), o4 = orientation(b0, b1, a1);
    if ((o1 > 0) != (o2 > 0) && (o3 > 0) != (o4 > 0) && o1 != 0 && o2 != 0 && o3 != 0 && o4 != 0) return true;
    if (o1 == 0 && on_segment(a0, a1, b0)) return true;
    if (o2 == 0 && on_segment(a0, a1, b1)) return true;
    if (o3 == 0 && on_segment(b0, b1, a0)) return true;
    return o4 == 0 && on_segment(b0, b1, a1);
}

// RunningStopTest.point_inside_boundingbox: axis-aligned, the trigger volume's rotation ignored
bool point_inside_box(const Point &point, const Point &center, const Point &extent) {
    return std::fabs(point[0] - center[0]) < extent[0] && std::fabs(point[1] - center[1]) < extent[1];
}

}  // namespace

double carla_ego_speed(const CarlaActorState &state) {
    return std::sqrt(state[kStateVx] * state[kStateVx] + state[kStateVy] * state[kStateVy]
                     + state[kStateVz] * state[kStateVz]);
}

LeaderboardOneGroundTruth::LeaderboardOneGroundTruth(const std::vector<CarlaLightGeometry> &lights,
                                                     const std::vector<CarlaStopSignGeometry> &stop_signs,
                                                     double ego_extent_x)
    : ego_extent_x_(ego_extent_x) {
    for (const CarlaLightGeometry &light : lights) {
        LightLines entry{light.id, {light.trigger_x, light.trigger_y}, {}};
        for (const CarlaStopWaypoint &stop : light.stop_waypoints) {
            const double yaw = py::radians(stop.yaw_deg);
            const double half_width = kStopLineHalfWidthFraction * stop.lane_width;
            const Point across = {-std::sin(yaw) * half_width, std::cos(yaw) * half_width};
            entry.lines.push_back({{std::cos(yaw), std::sin(yaw)},
                                   {stop.x + across[0], stop.y + across[1]},
                                   {stop.x - across[0], stop.y - across[1]}});
        }
        // a dict keyed by id: a repeated id replaces the earlier lines in the earlier place
        auto existing = std::find_if(lights_.begin(), lights_.end(), [&](const LightLines &l) { return l.id == light.id; });
        if (existing != lights_.end()) {
            *existing = std::move(entry);
        } else {
            lights_.push_back(std::move(entry));
        }
    }
    for (const CarlaStopSignGeometry &sign : stop_signs) {
        stop_signs_.push_back({{sign.center[0], sign.center[1]}, {sign.extent[0], sign.extent[1]}});
    }
}

InfractionFlags LeaderboardOneGroundTruth::update(const CarlaActorState &ego,
                                                  const std::map<int64_t, std::string> &light_states,
                                                  const LeaderboardOneObservation &observation) {
    InfractionFlags flags;
    flags.collision = observation.collisions.empty() ? 0.0 : 1.0;
    flags.offroad = outside_lanes(ego, observation.lane) ? 1.0 : 0.0;
    flags.red_light = ran_red_light(ego, light_states) ? 1.0 : 0.0;
    flags.stop_sign = ran_stop_sign(ego, observation.lane) ? 1.0 : 0.0;
    return flags;
}

bool LeaderboardOneGroundTruth::ran_red_light(const CarlaActorState &ego,
                                              const std::map<int64_t, std::string> &light_states) {
    const double yaw = py::radians(ego[kStateYawDeg]);
    const Point forward = {std::cos(yaw), std::sin(yaw)};
    const double x = ego[kStateX], y = ego[kStateY];
    const Point tail_close = {x - kTailCloseFraction * ego_extent_x_ * forward[0],
                              y - kTailCloseFraction * ego_extent_x_ * forward[1]};
    const double tail_far_m = ego_extent_x_ + kTailFarMarginM;
    const Point tail_far = {x - tail_far_m * forward[0], y - tail_far_m * forward[1]};
    for (const LightLines &light : lights_) {
        auto state = light_states.find(light.id);
        if (state == light_states.end() || state->second != "Red" || light.id == last_red_light_id_) continue;
        if (std::hypot(light.trigger[0] - x, light.trigger[1] - y) > kRedLightDistanceM) continue;
        for (const StopLine &line : light.lines) {
            if (forward[0] * line.lane_forward[0] + forward[1] * line.lane_forward[1] <= 0.0) continue;
            if (segments_intersect(tail_close, tail_far, line.left, line.right)) {
                last_red_light_id_ = light.id;
                return true;
            }
        }
    }
    return false;
}

bool LeaderboardOneGroundTruth::affected_by_stop_sign(const CarlaActorState &ego, const StopSign &sign) const {
    const double x = ego[kStateX], y = ego[kStateY];
    if (std::hypot(sign.center[0] - x, sign.center[1] - y) > kStopSignProximityM) return false;
    const double yaw = py::radians(ego[kStateYawDeg]);
    for (int k = 0; k <= kStopSignLookaheadSteps; ++k) {
        const Point probe = {x + k * kStopSignLookaheadStepM * std::cos(yaw),
                             y + k * kStopSignLookaheadStepM * std::sin(yaw)};
        if (point_inside_box(probe, sign.center, sign.extent)) return true;
    }
    return false;
}

bool LeaderboardOneGroundTruth::ran_stop_sign(const CarlaActorState &ego, const std::array<double, 6> &lane) {
    if (!target_stop_sign_) {
        const double lane_yaw = py::radians(lane[kLaneYawDeg]);
        const double yaw = py::radians(ego[kStateYawDeg]);
        if (std::cos(yaw - lane_yaw) <= 0.0) return false;  // ignore all when going in a wrong lane
        for (const StopSign &sign : stop_signs_) {
            if (affected_by_stop_sign(ego, sign)) {
                target_stop_sign_ = sign;
                break;
            }
        }
        return false;
    }
    if (!stop_completed_ && carla_ego_speed(ego) < kStopSignSpeedThresholdMps) stop_completed_ = true;
    if (!affected_by_stop_ && point_inside_box({ego[kStateX], ego[kStateY]}, target_stop_sign_->center,
                                               target_stop_sign_->extent)) {
        affected_by_stop_ = true;
    }
    if (affected_by_stop_sign(ego, *target_stop_sign_)) return false;
    const bool ran = affected_by_stop_ && !stop_completed_;
    target_stop_sign_.reset();
    stop_completed_ = false;
    affected_by_stop_ = false;
    return ran;
}

bool LeaderboardOneGroundTruth::outside_lanes(const CarlaActorState &ego, const std::array<double, 6> &lane) {
    const double driving_distance = lane[kLaneDrivingDistance], parking_distance = lane[kLaneParkingDistance];
    double distance = driving_distance, lane_width = lane[kLaneDrivingWidth];
    if (parking_distance >= 0.0 && driving_distance >= parking_distance) {
        distance = parking_distance;
        lane_width = lane[kLaneParkingWidth];
    }
    const bool outside = distance > lane_width / 2.0 + kOutsideLaneAllowedDistanceM;
    if (lane[kLaneIsJunction] > 0.0) return outside;  // lanes and roads are too chaotic at junctions
    const double angle = py::mod(lane[kLaneYawDeg] - ego[kStateYawDeg], 360.0);
    const bool wrong_lane = kWrongLaneMaxAngleDeg <= angle && angle <= 360.0 - kWrongLaneMaxAngleDeg;
    return outside || wrong_lane;
}

}  // namespace spc
