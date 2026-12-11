#include "cosim/cosim_bridge.hpp"

#include "cosim/cosim_numeric.hpp"
#include "cosim/cosim_segment_grid.hpp"

#include <algorithm>
#include <cmath>
#include <format>
#include <map>
#include <numbers>
#include <set>

namespace spc {

namespace {

// carla_bridge.py constants
constexpr double kCalibrationMaxResidualM = 1.0;   // OFFSET_CALIBRATION_MAX_RESIDUAL_M
constexpr double kCalibrationMatchMaxM = 2.0;      // OFFSET_CALIBRATION_MATCH_MAX_M
constexpr double kCalibrationMaxZOffsetM = 5.0;    // OFFSET_CALIBRATION_MAX_Z_OFFSET_M
constexpr double kLightLaneMatchMaxDistM = 12.0;   // LIGHT_LANE_MATCH_MAX_DIST_M
constexpr double kLightLaneForwardMatchMaxDistM = 3.0;
constexpr double kLightLaneAlignCosMin = 0.5;
constexpr double kLightStopLineToleranceM = 1.0;
constexpr double kRouteStopLineMarginM = 1.0;
constexpr double kRouteStopLineAlignCosMin = 0.5;
constexpr double kJunctionClusterM = 60.0;
constexpr double kOutlierSpreadMultiple = 2.0;
constexpr double kOutlierMinSpreadM = 5.0;
constexpr double kCarlaLightTimerFrozenS = 1.0e6;

bool is_lane(const TownRoad &road) { return 0 <= road.type && road.type <= 9; }

}  // namespace

std::optional<CarlaTransform> carla_town_offset(const std::string &town) {
    // Town01 to Town10HD: carla_bridge.py TOWN_OFFSETS (tx, ty; their bins' heights are CARLA's, tz 0).
    // Town13 (not in the reference; maps/README.md, "Town13"): the bin's origin is the mean of the town's lane
    // centre-line points, which the conversion printed as (1100.98, -2642.11, 164.79) in OpenDRIVE's frame (CARLA's
    // with y mirrored), so the town lies 165 m up in CARLA and around 0 in the bin.
    static const std::map<std::string, CarlaTransform> kTownOffsets = {
        {"Town01", {-204.34, 148.75, 0.0}}, {"Town02", {-93.70, 213.06, 0.0}}, {"Town03", {-43.56, -4.60, 0.0}},
        {"Town04", {-13.73, -10.49, 0.0}},  {"Town05", {49.04, 0.95, 0.0}},    {"Town06", {-150.93, 111.40, 0.0}},
        {"Town10HD", {8.13, 32.98, 0.0}},   {"Town13", {-1100.98, 2642.11, -164.79}},
    };
    auto found = kTownOffsets.find(town);
    if (found == kTownOffsets.end()) return std::nullopt;
    return found->second;
}

std::string carla_town_bin_path(const std::string &town, const std::string &town_bin_dir) {
    return std::format("{}/opendrive__{}.bin", town_bin_dir, town);
}

double CarlaTransform::yaw_to_bin(double yaw_deg) { return -py::radians(yaw_deg); }

CarlaBinState CarlaTransform::state_to_bin(double x, double y, double z, double yaw_deg, double vx, double vy,
                                           double angular_velocity_z_deg_s, double accel_x, double accel_y,
                                           double box_z, double box_extent_z) const {
    const auto [bx, by] = loc_to_bin(x, y);
    const double heading = yaw_to_bin(yaw_deg);
    const double yaw_rate = -py::radians(angular_velocity_z_deg_s);  // the mirrored y flips the rotation sense
    const double accel_long = accel_x * std::cos(heading) + (-accel_y) * std::sin(heading);
    const double ground_z = z + box_z - box_extent_z;
    return {bx, by, z_to_bin(ground_z), heading, vx, -vy, yaw_rate, accel_long};
}

std::expected<CarlaCalibration, std::string> carla_calibrate_town_offset(
    const std::vector<CarlaDrivingWaypoint> &waypoints, const CarlaTransform &transform, const TownMap &town,
    const std::string &town_bin_name) {
    std::vector<LaneSegment> segments;
    std::vector<double> z_start, z_end;
    for (const TownRoad &road : town.roads) {
        if (!is_lane(road) || road.x.size() < 2) continue;
        for (size_t k = 0; k + 1 < road.x.size(); ++k) {
            segments.push_back(lane_segment(road.x[k], road.y[k], road.x[k + 1], road.y[k + 1]));
            z_start.push_back(road.z[k]);
            z_end.push_back(road.z[k + 1]);
        }
    }
    if (segments.empty()) return std::unexpected(std::format("{}: the bin has no lanes", town_bin_name));
    const SegmentGrid grid = segment_grid_build(segments);  // the reference's search of all segments, found faster
    const size_t n = waypoints.size();
    std::vector<double> px(n), py_(n), n0(n), n1(n), waypoint_z(n);
    for (size_t i = 0; i < n; ++i) {
        std::tie(px[i], py_[i]) = transform.loc_to_bin(waypoints[i].x, waypoints[i].y);
        n0[i] = waypoints[i].right_x;
        n1[i] = -waypoints[i].right_y;  // y flips into the bin frame
        const double norm = std::max(std::hypot(n0[i], n1[i]), 1e-9);
        n0[i] /= norm;
        n1[i] /= norm;
        waypoint_z[i] = waypoints[i].z;
    }
    // normal_residuals(shift): the lane-normal residual of every waypoint and the height of its foot point
    std::vector<double> residuals(n), foot_z(n);
    auto normal_residuals = [&](double shift_x, double shift_y) {
        for (size_t i = 0; i < n; ++i) {
            const double cx = px[i] - shift_x, cy = py_[i] - shift_y;
            const NearestSegment nearest = nearest_segment(segments, grid, cx, cy);  // np.argmin: the first minimum
            const SegmentFoot &foot = nearest.foot;
            residuals[i] = (foot.x - cx) * n0[i] + (foot.y - cy) * n1[i];
            foot_z[i] = z_start[nearest.index] + foot.t * (z_end[nearest.index] - z_start[nearest.index]);
        }
    };
    auto median_abs_residual = [&] {
        std::vector<double> magnitudes(n);
        for (size_t i = 0; i < n; ++i) magnitudes[i] = std::fabs(residuals[i]);
        return py::median(std::move(magnitudes));
    };
    double shift_x = 0.0, shift_y = 0.0;  // bin lanes = CARLA lanes + shift
    normal_residuals(0.0, 0.0);
    const double residual_before = median_abs_residual();
    for (int pass = 0; pass < 2; ++pass) {
        normal_residuals(-shift_x, -shift_y);
        // residual_i = n_i . v -> (N^T N) v = N^T r over the matched waypoints
        long double a00 = 0, a01 = 0, a11 = 0, b0 = 0, b1 = 0;
        for (size_t i = 0; i < n; ++i) {
            if (!(std::fabs(residuals[i]) <= kCalibrationMatchMaxM)) continue;
            a00 += static_cast<long double>(n0[i]) * n0[i];
            a01 += static_cast<long double>(n0[i]) * n1[i];
            a11 += static_cast<long double>(n1[i]) * n1[i];
            b0 += static_cast<long double>(n0[i]) * residuals[i];
            b1 += static_cast<long double>(n1[i]) * residuals[i];
        }
        const long double determinant = a00 * a11 - a01 * a01;
        if (determinant != 0) {
            shift_x += static_cast<double>((a11 * b0 - a01 * b1) / determinant);
            shift_y += static_cast<double>((a00 * b1 - a01 * b0) / determinant);
        }
    }
    normal_residuals(-shift_x, -shift_y);
    const double residual_after = median_abs_residual();
    if (residual_after > kCalibrationMaxResidualM) {
        return std::unexpected(std::format("{}: bin lanes do not match this CARLA map (median lane residual {:.2f} m "
                                           "after offset calibration)",
                                           town_bin_name, residual_after));
    }
    std::vector<double> height_differences;
    for (size_t i = 0; i < n; ++i) {
        if (std::fabs(residuals[i]) <= kCalibrationMatchMaxM) height_differences.push_back(foot_z[i] - waypoint_z[i]);
    }
    const double z_offset = py::median(std::move(height_differences));
    // The reference tests z_offset itself: its towns' bins have CARLA's heights. Here it is tested against the
    // town's tz (0 for those towns, where z_offset - 0.0 is z_offset), so a bin with another height origin (Town13)
    // is still refused when its lanes lie more than 5 m from where the table puts them.
    const double z_error = z_offset - transform.tz;
    if (!std::isfinite(z_offset) || std::fabs(z_error) > kCalibrationMaxZOffsetM) {
        return std::unexpected(std::format("{}: bin lane height is {:.2f} m off this CARLA map (limit {} m)",
                                           town_bin_name, z_error, kCalibrationMaxZOffsetM));
    }
    return CarlaCalibration{transform.tx + shift_x, transform.ty + shift_y, z_offset, residual_before,
                            residual_after};
}

namespace {

// _cluster_by_proximity: single linkage of the keys whose points lie within radius_m; the partition (which root
// names a cluster does not matter to the caller).
std::vector<std::vector<int>> cluster_by_proximity(const std::map<int, std::pair<double, double>> &points,
                                                   const std::vector<int> &keys, double radius_m) {
    std::vector<size_t> parent(keys.size());
    for (size_t i = 0; i < keys.size(); ++i) parent[i] = i;
    auto find = [&](size_t k) {
        while (parent[k] != k) {
            parent[k] = parent[parent[k]];
            k = parent[k];
        }
        return k;
    };
    for (size_t i = 0; i < keys.size(); ++i) {
        for (size_t j = i + 1; j < keys.size(); ++j) {
            const auto &a = points.at(keys[i]);
            const auto &b = points.at(keys[j]);
            if (std::hypot(a.first - b.first, a.second - b.second) <= radius_m) {
                const size_t root_i = find(i), root_j = find(j);
                if (root_i != root_j) parent[root_i] = root_j;
            }
        }
    }
    std::map<size_t, std::vector<int>> by_root;
    std::vector<size_t> root_order;
    for (size_t i = 0; i < keys.size(); ++i) {
        const size_t root = find(i);
        if (!by_root.contains(root)) root_order.push_back(root);
        by_root[root].push_back(keys[i]);
    }
    std::vector<std::vector<int>> clusters;
    for (size_t root : root_order) clusters.push_back(by_root[root]);
    return clusters;
}

// _drop_junction_outliers: (light, element) pairs whose single-owner element's light stands far outside where the
// lights of the other elements of its junction (a stop-line cluster of at least three) stand.
std::set<std::pair<int, int>> junction_outliers(const std::vector<std::vector<int>> &mapping,
                                                const std::vector<CarlaLightGeometry> &lights,
                                                const CarlaTransform &transform,
                                                const std::vector<std::pair<double, double>> &stop_centers) {
    std::map<int, std::vector<int>> owners;
    for (size_t light = 0; light < mapping.size(); ++light) {
        for (int element : mapping[light]) owners[element].push_back(static_cast<int>(light));
    }
    std::map<int, int> single_owner;  // element -> its one light
    for (const auto &[element, light_list] : owners) {
        if (light_list.size() == 1) single_owner[element] = light_list[0];
    }
    if (single_owner.size() < 3) return {};
    std::vector<int> keys;
    std::map<int, std::pair<double, double>> centers;
    for (const auto &[element, light] : single_owner) {
        keys.push_back(element);  // sorted(element_light)
        centers[element] = stop_centers[static_cast<size_t>(element)];
    }
    std::set<std::pair<int, int>> drops;
    for (const std::vector<int> &elements : cluster_by_proximity(centers, keys, kJunctionClusterM)) {
        if (elements.size() < 3) continue;
        std::map<int, std::pair<double, double>> light_position;
        for (int element : elements) {
            const CarlaLightGeometry &light = lights[static_cast<size_t>(single_owner[element])];
            light_position[element] = transform.loc_to_bin(light.x, light.y);
        }
        for (int element : elements) {
            std::vector<std::pair<double, double>> others;
            for (int other : elements) {
                if (other != element) others.push_back(light_position[other]);
            }
            double sum_x = others[0].first, sum_y = others[0].second;  // others.mean(axis=0): summed in order
            for (size_t k = 1; k < others.size(); ++k) {
                sum_x += others[k].first;
                sum_y += others[k].second;
            }
            const double centroid_x = sum_x / static_cast<double>(others.size());
            const double centroid_y = sum_y / static_cast<double>(others.size());
            const auto &position = light_position[element];
            const double dist_to_centroid = std::hypot(position.first - centroid_x, position.second - centroid_y);
            double spread = 0.0;
            for (size_t a = 0; a < others.size(); ++a) {
                for (size_t b = a + 1; b < others.size(); ++b) {
                    spread = std::max(spread, std::hypot(others[a].first - others[b].first,
                                                         others[a].second - others[b].second));
                }
            }
            if (dist_to_centroid > kOutlierSpreadMultiple * std::max(spread, kOutlierMinSpreadM)) {
                drops.insert({single_owner[element], element});
            }
        }
    }
    return drops;
}

std::pair<double, double> stop_line_center(const TownTrafficControl &traffic) {
    const auto &line = traffic.stop_line;
    return {0.5 * (static_cast<double>(line[0]) + line[3]), 0.5 * (static_cast<double>(line[1]) + line[4])};
}

}  // namespace

std::vector<std::vector<int>> carla_map_lights_to_bin(const std::vector<CarlaLightGeometry> &lights,
                                                      const CarlaTransform &transform, const TownMap &town) {
    std::vector<LaneSegment> segments;
    std::vector<int> segment_lane;
    for (const TownRoad &road : town.roads) {
        if (!is_lane(road)) continue;
        for (size_t k = 0; k + 1 < road.x.size(); ++k) {
            segments.push_back(lane_segment(road.x[k], road.y[k], road.x[k + 1], road.y[k + 1]));
            segment_lane.push_back(road.id);
        }
    }
    std::map<int, std::vector<int>> element_of_lane;
    for (size_t element = 0; element < town.traffic.size(); ++element) {
        for (int lane : town.traffic[element].controlled_lanes) element_of_lane[lane].push_back(static_cast<int>(element));
    }
    // seg_dir: the unit direction of every segment
    std::vector<double> dir_x(segments.size()), dir_y(segments.size());
    for (size_t s = 0; s < segments.size(); ++s) {
        const double norm = std::max(std::hypot(segments[s].dx, segments[s].dy), 1e-9);
        dir_x[s] = segments[s].dx / norm;
        dir_y[s] = segments[s].dy / norm;
    }
    // The reference tests every segment of the town; `near` holds, in the same order, all that can pass its
    // distance test (cosim_segment_grid.hpp).
    const SegmentGrid grid = segment_grid_build(segments);
    std::vector<uint32_t> near;
    auto controlling_elements_near = [&](double px, double py, double max_dist_m,
                                         std::optional<double> heading) -> std::vector<int> {
        const double cos_heading = heading ? std::cos(*heading) : 0.0;
        const double sin_heading = heading ? std::sin(*heading) : 0.0;
        std::vector<std::pair<int, double>> lane_best;  // insertion order, as the reference's dict
        segments_near(grid, segments.size(), px, py, max_dist_m, near);
        for (const uint32_t s : near) {
            const double dist = segment_foot(segments[s], px, py).dist;
            bool candidate = dist <= max_dist_m;
            if (heading) candidate = candidate && dir_x[s] * cos_heading + dir_y[s] * sin_heading >= kLightLaneAlignCosMin;
            if (!candidate) continue;
            auto best = std::find_if(lane_best.begin(), lane_best.end(),
                                     [&](const auto &entry) { return entry.first == segment_lane[s]; });
            if (best == lane_best.end()) {
                lane_best.emplace_back(segment_lane[s], dist);
            } else if (dist < best->second) {
                best->second = dist;
            }
        }
        std::stable_sort(lane_best.begin(), lane_best.end(),
                         [](const auto &a, const auto &b) { return a.second < b.second; });
        for (const auto &[lane, dist] : lane_best) {
            auto controlling = element_of_lane.find(lane);
            if (controlling != element_of_lane.end() && !controlling->second.empty()) return controlling->second;
        }
        return {};
    };

    std::vector<std::vector<int>> mapping;
    for (const CarlaLightGeometry &light : lights) {
        std::set<int> elements;
        for (const CarlaStopWaypoint &stop : light.stop_waypoints) {
            if (segments.empty()) continue;
            std::vector<int> controlling;
            for (const auto &probe : stop.backward) {
                if (!probe) continue;
                const auto [bx, by] = transform.loc_to_bin((*probe)[0], (*probe)[1]);
                controlling = controlling_elements_near(bx, by, kLightLaneMatchMaxDistM, std::nullopt);
                if (!controlling.empty()) break;
            }
            if (controlling.empty()) {  // fallback: forward into the junction
                for (const auto &probe : stop.forward) {
                    if (!probe) continue;
                    const auto [bx, by] = transform.loc_to_bin((*probe)[0], (*probe)[1]);
                    const double heading = CarlaTransform::yaw_to_bin((*probe)[2]);
                    controlling = controlling_elements_near(bx, by, kLightLaneForwardMatchMaxDistM, heading);
                    if (!controlling.empty()) break;
                }
            }
            elements.insert(controlling.begin(), controlling.end());
        }
        mapping.emplace_back(elements.begin(), elements.end());
    }
    std::vector<std::pair<double, double>> stop_centers;
    for (const TownTrafficControl &traffic : town.traffic) stop_centers.push_back(stop_line_center(traffic));
    for (const auto &[light, element] : junction_outliers(mapping, lights, transform, stop_centers)) {
        std::vector<int> &elements = mapping[static_cast<size_t>(light)];
        elements.erase(std::find(elements.begin(), elements.end(), element));
    }
    return mapping;
}

bool carla_route_crosses_stop_line(const std::vector<std::array<double, 2>> &route_xy,
                                   const std::array<double, 6> &stop_line, double heading) {
    if (route_xy.size() < 2) return false;
    const double x1 = stop_line[0], y1 = stop_line[1], x2 = stop_line[3], y2 = stop_line[4];
    const double line_len = std::hypot(x2 - x1, y2 - y1);
    if (line_len <= 0.0) return false;
    const double ux = (x2 - x1) / line_len, uy = (y2 - y1) / line_len;
    const double ax = x1 - kRouteStopLineMarginM * ux, ay = y1 - kRouteStopLineMarginM * uy;
    const double bx = x2 + kRouteStopLineMarginM * ux, by = y2 + kRouteStopLineMarginM * uy;
    const double cos_heading = std::cos(heading), sin_heading = std::sin(heading);
    for (size_t k = 0; k + 1 < route_xy.size(); ++k) {
        const double px = route_xy[k][0], py = route_xy[k][1], qx = route_xy[k + 1][0], qy = route_xy[k + 1][1];
        const double dx = qx - px, dy = qy - py;
        const double seg_len = std::max(std::hypot(dx, dy), 1e-9);
        const double along = (dx * cos_heading + dy * sin_heading) / seg_len;
        const double line_side_p = (bx - ax) * (py - ay) - (by - ay) * (px - ax);
        const double line_side_q = (bx - ax) * (qy - ay) - (by - ay) * (qx - ax);
        const double seg_side_a = dx * (ay - py) - dy * (ax - px);
        const double seg_side_b = dx * (by - py) - dy * (bx - px);
        const bool crossing = ((line_side_p < 0.0) != (line_side_q < 0.0)) && ((seg_side_a < 0.0) != (seg_side_b < 0.0));
        if (crossing && along >= kRouteStopLineAlignCosMin) return true;
    }
    return false;
}

CarlaLineOverrides carla_light_stop_line_overrides(const std::vector<CarlaLightGeometry> &lights,
                                                   const std::vector<std::vector<int>> &mapping,
                                                   const CarlaTransform &transform, const TownMap &town,
                                                   const std::vector<std::array<double, 2>> &route_xy) {
    std::map<int, std::vector<double>> along_offsets;  // element -> offsets of its light's stop waypoints (sorted keys)
    for (size_t light_idx = 0; light_idx < lights.size(); ++light_idx) {
        const std::vector<int> &elements = mapping[light_idx];
        if (elements.empty()) continue;
        for (const CarlaStopWaypoint &stop : lights[light_idx].stop_waypoints) {
            const auto [wx, wy] = transform.loc_to_bin(stop.x, stop.y);
            int nearest = elements[0];
            double nearest_dist = 0.0;
            for (size_t e = 0; e < elements.size(); ++e) {  // min(elements, key=...): the first minimum
                const auto [mx, my] = stop_line_center(town.traffic[static_cast<size_t>(elements[e])]);
                const double dist = std::hypot(mx - wx, my - wy);
                if (e == 0 || dist < nearest_dist) {
                    nearest = elements[e];
                    nearest_dist = dist;
                }
            }
            const TownTrafficControl &traffic = town.traffic[static_cast<size_t>(nearest)];
            const auto [mx, my] = stop_line_center(traffic);
            const double heading = traffic.heading;
            along_offsets[nearest].push_back((wx - mx) * std::cos(heading) + (wy - my) * std::sin(heading));
        }
    }
    CarlaLineOverrides overrides;
    for (const auto &[element, offsets] : along_offsets) {
        const double shift_m = *std::min_element(offsets.begin(), offsets.end());
        if (std::fabs(shift_m) <= kLightStopLineToleranceM) continue;
        const TownTrafficControl &traffic = town.traffic[static_cast<size_t>(element)];
        const std::array<double, 6> line = {traffic.stop_line[0], traffic.stop_line[1], traffic.stop_line[2],
                                            traffic.stop_line[3], traffic.stop_line[4], traffic.stop_line[5]};
        const double heading = traffic.heading;
        if (!carla_route_crosses_stop_line(route_xy, line, heading)) continue;
        const double dx = shift_m * std::cos(heading), dy = shift_m * std::sin(heading);
        overrides.indices.push_back(element);
        for (double value : {line[0] + dx, line[1] + dy, line[2], line[3] + dx, line[4] + dy, line[5]}) {
            overrides.lines.push_back(static_cast<float>(value));
        }
    }
    return overrides;
}

CarlaStopSignLines carla_stop_sign_lines(const std::vector<CarlaStopSignGeometry> &signs,
                                         const CarlaTransform &transform) {
    const double along_lane_cos = std::cos(std::numbers::pi / 4.0);
    CarlaStopSignLines result;
    for (const CarlaStopSignGeometry &sign : signs) {
        const double lane_yaw = py::radians(sign.lane[3]);
        const double box_yaw = py::radians(sign.yaw_deg);
        const bool box_x_along_lane = std::fabs(std::cos(box_yaw - lane_yaw)) >= along_lane_cos;
        const double half_width = box_x_along_lane ? sign.extent[1] : sign.extent[0];
        const double across_x = -std::sin(lane_yaw), across_y = std::cos(lane_yaw);
        const auto left = transform.loc_to_bin(sign.center[0] - half_width * across_x,
                                               sign.center[1] - half_width * across_y);
        const auto right = transform.loc_to_bin(sign.center[0] + half_width * across_x,
                                                sign.center[1] + half_width * across_y);
        const double line_z = transform.z_to_bin(sign.lane[2]);
        for (double value : {left.first, left.second, line_z, right.first, right.second, line_z}) {
            result.lines.push_back(static_cast<float>(value));
        }
        result.headings.push_back(static_cast<float>(CarlaTransform::yaw_to_bin(sign.lane[3])));
    }
    return result;
}

double carla_stop_sign_lane_line_shift_m(const CarlaStopSignGeometry &sign, double ego_half_length_m,
                                         double zone_half_depth_m) {
    const double dx = sign.center[0] - sign.lane[0];
    const double dy = sign.center[1] - sign.lane[1];
    const double dz = sign.center[2] - sign.lane[2];
    // how far before the lane point the leaderboard's 4 m around the trigger centre begin, along the lane
    const double reach_m = std::sqrt(
        std::max(0.0, kCarlaStopSignProximityM * kCarlaStopSignProximityM - (dx * dx + dy * dy + dz * dz)));
    return std::max(0.0, zone_half_depth_m + ego_half_length_m - reach_m + kCarlaStopSignLaneLineMarginM);
}

std::expected<CarlaStopSignLines, std::string> carla_stop_sign_lane_lines(
    const std::vector<CarlaStopSignGeometry> &signs, const CarlaTransform &transform, double ego_half_length_m,
    double zone_half_depth_m) {
    if (!(std::isfinite(ego_half_length_m) && ego_half_length_m > 0.0 && std::isfinite(zone_half_depth_m)
          && zone_half_depth_m > 0.0)) {
        return std::unexpected(std::format("stop sign lines across the lane: the ego's half length ({}) and the stop "
                                           "zone's half depth ({}) must be positive metres",
                                           ego_half_length_m, zone_half_depth_m));
    }
    CarlaStopSignLines result;
    for (const CarlaStopSignGeometry &sign : signs) {
        if (!(std::isfinite(sign.lane_width) && sign.lane_width > 0.0)) {
            return std::unexpected(std::format("stop sign {}: the route message gives no lane width (an agent from "
                                               "before 2026-12-11), which COSIM_STOP_SIGN_LANE_LINES=1 needs",
                                               sign.id));
        }
        const double lane_yaw = py::radians(sign.lane[3]);
        const double along_x = std::cos(lane_yaw), along_y = std::sin(lane_yaw);
        const double across_x = -along_y, across_y = along_x;  // carla_stop_sign_lines' across, so the same end first
        const double shift_m = carla_stop_sign_lane_line_shift_m(sign, ego_half_length_m, zone_half_depth_m);
        const double mid_x = sign.lane[0] + shift_m * along_x, mid_y = sign.lane[1] + shift_m * along_y;
        const double half_width = 0.5 * sign.lane_width;
        const auto left = transform.loc_to_bin(mid_x - half_width * across_x, mid_y - half_width * across_y);
        const auto right = transform.loc_to_bin(mid_x + half_width * across_x, mid_y + half_width * across_y);
        const double line_z = transform.z_to_bin(sign.lane[2]);
        for (double value : {left.first, left.second, line_z, right.first, right.second, line_z}) {
            result.lines.push_back(static_cast<float>(value));
        }
        result.headings.push_back(static_cast<float>(CarlaTransform::yaw_to_bin(sign.lane[3])));
    }
    return result;
}

std::optional<int> carla_light_state(const std::string &name) {
    if (name == "Red") return 1;
    if (name == "Yellow") return kCarlaLightYellow;
    if (name == "Green") return 3;
    if (name == "Off") return kCarlaLightOff;
    if (name == "Unknown") return 0;
    return std::nullopt;
}

std::optional<double> carla_yellow_remaining_s(double elapsed_s, double yellow_time_s) {
    if (yellow_time_s >= kCarlaLightTimerFrozenS) return std::nullopt;
    return std::max(yellow_time_s - elapsed_s, 0.0);
}

}  // namespace spc
