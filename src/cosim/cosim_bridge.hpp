// CARLA's frame and the bin frame, and CARLA's lights and stop signs on the bin: the port of the numeric part of
// PufferDrive opengigaflow/ocean/cosim/carla_bridge.py (the CARLA readouts themselves stay in the leaderboard agent,
// eval/cosim/carla_agent.py, which runs in CARLA's Python). Every function computes what the reference computes, in its
// precision: Python and numpy float64 where it uses them, float32 where it stores into float32 arrays.
//
// The bin frame is CARLA's with y mirrored and translated per town: bin_x = carla_x + tx, bin_y = -carla_y + ty,
// bin_z = carla_z + tz. TOWN_OFFSETS gives tx, ty (and for Town13, which is not in the reference, tz);
// calibrate_town_offset refines them against CARLA's lanes.
#pragma once

#include "cosim/cosim_town.hpp"

#include <array>
#include <cstdint>
#include <expected>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace spc {

// bin_path_for_town: <folder>/opendrive__<town>.bin
std::string carla_town_bin_path(const std::string &town, const std::string &town_bin_dir);

struct CarlaBinState {
    double x, y, z, heading, vx, vy, yaw_rate, accel_long;
};

struct CarlaTransform {
    double tx = 0.0, ty = 0.0, tz = 0.0;

    std::pair<double, double> loc_to_bin(double cx, double cy) const { return {cx + tx, -cy + ty}; }
    double z_to_bin(double cz) const { return cz + tz; }
    static double yaw_to_bin(double yaw_deg);
    // An actor state (CARLA frame, yaw in degrees, angular velocity in deg/s, world-frame acceleration) in the bin
    // frame; z = the bounding box's ground (z + box_z - box_extent_z).
    CarlaBinState state_to_bin(double x, double y, double z, double yaw_deg, double vx, double vy,
                               double angular_velocity_z_deg_s, double accel_x, double accel_y, double box_z,
                               double box_extent_z) const;
};

// carla_bridge.py TOWN_OFFSETS: the town's transform before the calibration (a town without an entry has none: the
// reference raises KeyError). The reference's towns (Town01 to Town06, Town10HD) have tz 0; Town13's entry is this
// port's and carries the height of its bin's origin.
std::optional<CarlaTransform> carla_town_offset(const std::string &town);

// One of CARLA's non-junction driving waypoints (driving_waypoint_samples): x, y, z and the right vector (x, y).
struct CarlaDrivingWaypoint {
    double x, y, z, right_x, right_y;
};

struct CarlaCalibration {
    double tx, ty;             // the refined offset
    double z_offset;           // bin z = CARLA z + z_offset
    double residual_before_m;  // median lane-normal residual before and after
    double residual_after_m;
};

// calibrate_town_offset: two least-squares passes of the translation over the lane-normal residuals of the
// waypoints against the bin's lanes (residuals above 2 m ignored), the z offset as the median height difference.
// Refuses a bin whose lanes do not match (residual above 1 m) or whose height is more than 5 m off transform.tz
// (the reference: off 0, which is its towns' tz), with the reference's messages. The least squares are solved
// through the 2 x 2 normal equations in long double; numpy's lstsq (LAPACK, SVD) can differ from that in the last
// bits of the offset, far below a float32 coordinate's step. A waypoint's nearest lane segment is found through a
// grid, which finds the reference's (cosim_segment_grid.hpp).
std::expected<CarlaCalibration, std::string> carla_calibrate_town_offset(
    const std::vector<CarlaDrivingWaypoint> &waypoints, const CarlaTransform &transform, const TownMap &town,
    const std::string &town_bin_name);

// One light as the agents describe it (light_geometry_from_carla, CARLA frame).
struct CarlaStopWaypoint {
    double x, y, yaw_deg, lane_width;
    std::vector<std::optional<std::array<double, 2>>> backward;  // x, y per LIGHT_PROBE_STEPS_M behind
    std::vector<std::optional<std::array<double, 3>>> forward;   // x, y, yaw_deg per non-zero step ahead
};
struct CarlaLightGeometry {
    int64_t id = 0;
    double x = 0.0, y = 0.0;                  // the pole
    double trigger_x = 0.0, trigger_y = 0.0;  // the trigger volume's centre
    std::vector<CarlaStopWaypoint> stop_waypoints;
};

// carla_bridge.LIGHT_PROBE_STEPS_M: the walk-back (all) and forward (all but 0) probe distances, which the server
// hands the Leaderboard 1.0 agent in its config message.
inline constexpr std::array<double, 5> kCarlaLightProbeStepsM = {0.0, 3.0, 6.0, 10.0, 15.0};

// map_lights_to_bin: for every light the bin traffic elements it controls (sorted), matched through the bin lane
// its stop waypoints walk back (or forward) onto; wrong-junction matches dropped (_drop_junction_outliers).
std::vector<std::vector<int>> carla_map_lights_to_bin(const std::vector<CarlaLightGeometry> &lights,
                                                      const CarlaTransform &transform, const TownMap &town);

// light_stop_line_overrides with route_xy: (element indices, lines [K][6] float32) of the bin light stop lines more
// than 1 m along the lane from their light's stop waypoints that the route (bin frame) crosses, moved onto the
// most upstream waypoint.
struct CarlaLineOverrides {
    std::vector<int32_t> indices;
    std::vector<float> lines;  // [K][6]
};
CarlaLineOverrides carla_light_stop_line_overrides(const std::vector<CarlaLightGeometry> &lights,
                                                   const std::vector<std::vector<int>> &mapping,
                                                   const CarlaTransform &transform, const TownMap &town,
                                                   const std::vector<std::array<double, 2>> &route_xy);

// route_crosses_stop_line: the polyline (bin frame) crosses the stop line, extended by 1 m at both ends, while
// running along heading (cosine >= 0.5).
bool carla_route_crosses_stop_line(const std::vector<std::array<double, 2>> &route_xy,
                                   const std::array<double, 6> &stop_line, double heading);

// One `traffic.stop` actor (stop_sign_geometry_from_carla, CARLA frame).
struct CarlaStopSignGeometry {
    int64_t id = 0;
    std::array<double, 3> center{}, extent{};
    double yaw_deg = 0.0;
    std::array<double, 4> lane{};  // x, y, z, yaw_deg of the driving-lane waypoint under the centre
    // the width of that driving lane there (m); 0: not sent (not in the reference's message; eval/cosim/carla_agent.py
    // sends it since 2026-12-11, for carla_stop_sign_lane_lines)
    double lane_width = 0.0;
};
// stop_sign_lines: the bin-frame lines (float32 [K][6]) and headings (float32 [K]) for set_stop_signs.
struct CarlaStopSignLines {
    std::vector<float> lines;
    std::vector<float> headings;
};
CarlaStopSignLines carla_stop_sign_lines(const std::vector<CarlaStopSignGeometry> &signs,
                                         const CarlaTransform &transform);

// Not in the reference (COSIM_STOP_SIGN_LANE_LINES, cosim_shadow.hpp): stop lines that span their lanes, as the
// training maps' do, placed where Leaderboard 2.0 counts the stop the shadow env counts.
// - The width. CARLA 0.9.15 reports the trigger volume of an OpenDRIVE stop sign as a box along the world's axes whose
//   extent is its lane-aligned box's half sizes (1.5 m along the lane, a quarter of the lane's width across) turned by
//   the lane's yaw, and the agent sends the sign actor's yaw, not the box's: carla_stop_sign_lines spans 0.02 to
//   3.4 m on Town13's 2.75 m lanes, by the road's direction. The shadow env makes a sign the ego's target only while
//   the ego's centre passes within 1.2 half lines of the line's middle: on the lines of 0.15 and 0.21 m of job 14998
//   it never did, so the policy was shown a stop sign of no state and drove through, 8 times in 8 (eval/cosim/
//   README.md, "Stop signs"). Here the line spans the lane's width, centred on the lane point under the trigger
//   centre, across the lane's heading at its height.
// - The place. RunningStopTest counts a standstill while the ego's lane point is within 4 m (3D) of the trigger
//   centre; the shadow env counts one while the ego's box overlaps the zone of the line +- zone_half_depth_m along
//   the lane, from the ego's centre zone_half_depth_m + its half length before the line on. Through the trigger
//   centre that earliest standstill lies 0.145 m outside the leaderboard's 4 m for its 4.89 m car (job 14998, route 16
//   seed 0: a standstill 4.00 m before the line, booked as a stop sign run). The line is moved forward along the lane
//   until that standstill lies kCarlaStopSignLaneLineMarginM inside: by carla_stop_sign_lane_line_shift_m.
inline constexpr double kCarlaStopSignProximityM = 4.0;  // RunningStopTest.PROXIMITY_THRESHOLD (Leaderboard 2.0)
inline constexpr double kCarlaStopSignLaneLineMarginM = 0.15;
// How far the sign's line is moved forward along its lane from the lane point under its trigger centre (>= 0):
// zone_half_depth_m + ego_half_length_m - sqrt(4^2 - d^2) + kCarlaStopSignLaneLineMarginM, where d is the trigger
// centre's 3D distance from that lane point (0 on Town13; 1.5 to 1.7 m at the signs of Town07, Town10HD and 5 of
// Town05's, whose trigger centres lie below the lane), so that sqrt(4^2 - d^2) is how far before the lane point the
// leaderboard's 4 m begin.
double carla_stop_sign_lane_line_shift_m(const CarlaStopSignGeometry &sign, double ego_half_length_m,
                                         double zone_half_depth_m);
// The lines and headings for set_stop_signs, as carla_stop_sign_lines gives them but for the width and the place; a
// sign without a lane width is refused (an agent from before the setting).
std::expected<CarlaStopSignLines, std::string> carla_stop_sign_lane_lines(
    const std::vector<CarlaStopSignGeometry> &signs, const CarlaTransform &transform, double ego_half_length_m,
    double zone_half_depth_m);

// carla.TrafficLightState name -> the simulator's light state (UNKNOWN 0, RED 1, YELLOW 2, GREEN 3, OFF 4)
inline constexpr int kCarlaLightYellow = 2;
inline constexpr int kCarlaLightOff = 4;
std::optional<int> carla_light_state(const std::string &name);
// carla_yellow_remaining_s: seconds a light stays yellow by its phase timer, nullopt when a scenario froze the
// timer (yellow time >= 1e6 s).
std::optional<double> carla_yellow_remaining_s(double elapsed_s, double yellow_time_s);

}  // namespace spc
