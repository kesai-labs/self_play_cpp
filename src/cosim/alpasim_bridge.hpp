// The numerics of alpasim-training's AlpaSim teacher (packages/distill/src/alpagym_distill: teacher/rig_conversion.py,
// teacher/shadow_scene.py, teacher/driver.py, dynamics.py alpasim_steering), as functions of one AlpaSim tick and the
// scene's bin. alpasim_driver.hpp runs them around the shadow env.
//
// Frames: AlpaSim gives poses in the scene-local frame (the ego at its rig origin, actors at their box centres); the
// scene bin and its shadow env are that frame recentred by the scene's centroid (scene_manifest.jsonl), with z at the
// box bottom. Every value is computed in double in the reference's order (Python floats, numpy float64) and becomes
// float32 only where the reference hands it to the simulator; CPython's math.hypot and numpy's arange and interp have
// their own arithmetic (cosim_numeric.hpp), so the port computes the same bits.
#pragma once
#include "cosim/cosim_town.hpp"

#include <array>
#include <cstdint>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace spc {

// alpagym_runtime/types.py ActorObservation: one actor of a drive request (scene-local frame, box centre).
struct AlpasimActorObservation {
    std::string actor_id;
    double x = 0.0, y = 0.0, z = 0.0, yaw = 0.0;
    double length = 0.0, width = 0.0, height = 0.0;
    std::string label;  // AlpaSim's label ("automobile", "person", ...); may be empty
};

// What TeacherDriver.step reads of the ego: the last pose of the ego trajectory (rig origin) and the last dynamic
// state (rig frame).
struct AlpasimEgoObservation {
    std::array<double, 3> position{};
    std::array<double, 4> quaternion_wxyz{1.0, 0.0, 0.0, 0.0};
    std::array<double, 2> velocity_xy_rig{};  // linear_velocity x, y
    double yaw_rate = 0.0;                    // angular_velocity z
};

// states.py EgoState and ActorState, in the bin frame.
struct AlpasimEgoState {
    double x = 0.0, y = 0.0, z = 0.0, heading = 0.0, vx = 0.0, vy = 0.0, yaw_rate = 0.0, accel_long = 0.0;
    std::optional<double> steering;
};
struct AlpasimActorState {
    std::string actor_id;
    double x = 0.0, y = 0.0, z = 0.0, heading = 0.0, vx = 0.0, vy = 0.0, length = 0.0, width = 0.0;
    std::string label;
};

// rig_conversion.py quaternion_yaw: yaw about +z of a w/x/y/z quaternion.
double alpasim_quaternion_yaw(double w, double x, double y, double z);

// rig_conversion.py RigStateConverter: one session's conversion of AlpaSim's tick data into bin-frame states, with
// the actors' finite-difference velocities (their previous positions by actor id).
class AlpasimRigConverter {
  public:
    // centroid: the bin's recentring centroid; rig_to_aabb: the rig origin -> ego box centre translation (rig frame);
    // ego_height: the ego box's height (scene_manifest.jsonl).
    AlpasimRigConverter(std::array<double, 3> centroid, std::array<double, 3> rig_to_aabb, double ego_height);
    // The ego's box centre in the bin frame (z at the box bottom) with its velocity at the box centre.
    AlpasimEgoState ego(const AlpasimEgoObservation &observation, double accel_long) const;
    // One ActorState per observation, in input order; velocities from the previous call's positions over dt (zero
    // on an actor's first tick and when dt is nullopt, the session's first tick).
    std::vector<AlpasimActorState> actors(std::span<const AlpasimActorObservation> observations,
                                          std::optional<double> dt);

  private:
    std::array<double, 3> centroid_, rig_to_aabb_;
    double ego_height_;
    std::map<std::string, std::array<double, 2>> previous_xy_;
};

// shadow_scene.py is_vru_label: a label naming a person or a two-wheeler rider (tokens of letters, case-folded).
bool alpasim_is_vru_label(std::string_view label);

// dynamics.py: AlpaSim's vehicle model has one wheelbase for every ego; alpasim_steering rescales the shadow env's
// steering angle to the same turning curvature and clips it to AlpaSim's limit.
inline constexpr double kAlpasimWheelbaseM = 2.85;
inline constexpr double kAlpasimSteeringLimitRad = 0.667;
double alpasim_steering(double steering, double wheelbase);

// The ego's logged route as one polyline (bin frame, float64 of the bin's float32 points) and its arc length:
// ShadowScene's _route_polyline (the points of the ego's route lanes in route order) and _route_arc.
struct AlpasimRoute {
    std::vector<std::array<double, 3>> points;
    std::vector<double> arc;
};
AlpasimRoute alpasim_route(const TownMap &bin);

// shadow_scene.py _snap_to_lane: the nearest point on a freeway or surface-street lane centreline within 6 m, on a
// segment within 45 degrees of heading and not against it; nullopt when no lane qualifies.
std::optional<std::array<double, 3>> alpasim_snap_to_lane(const TownMap &bin, double x, double y, double heading);

// shadow_scene.py _time_goals: a goal every spacing_s of the logged ego drive after init_step, snapped to lane centres
// and at least 20 m apart, then along the route past the log at the log-end speed (20-200 m apart). Rows: x, y, z,
// dir_x, dir_y (bin frame, the local travel direction).
std::vector<std::array<double, 5>> alpasim_time_goals(const TownMap &bin, int init_step, double spacing_s,
                                                      double control_dt, const AlpasimRoute &route);

// shadow_scene.py _route_goals_ahead: route points every 30 m of arc (and the last point) at least goal_radius + 5 m
// ahead of the route point nearest the ego. Rows: x, y, z.
std::vector<std::array<double, 3>> alpasim_route_goals_ahead(const AlpasimRoute &route, double ego_x, double ego_y,
                                                             double goal_radius);

// driver.py _logged_ego_boxes: the logged ego box [x, y, heading, length, width] (bin frame) at each captured tick's
// time, interpolated between the bin's steps; next to an invalid step the previous box repeats, past the log the last.
std::vector<std::array<float, 5>> alpasim_logged_ego_boxes(const TownAgent &ego, int64_t rig_t0_us, double bin_dt,
                                                           double length, double width,
                                                           std::span<const int64_t> capture_times_us);

}  // namespace spc
