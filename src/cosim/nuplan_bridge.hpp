// nuPlan <-> city-bin frame and the planner's numeric readback of nuPlan: the port of the numeric half of PufferDrive
// opengigaflow/ocean/cosim/nuplan_bridge.py. The other half queries nuPlan's map (route lanes, roadblock goals, the
// light connectors near the ego, static objects on lanes, the logged ego) and stays Python in the planner
// (eval/opengigaflow/ocean/cosim/nuplan/planner.py), which sends its results to spc_nuplan_server.
//
// A city bin (nuplan__<map>.bin, whole-city, no agents) stores no frame origin: the bin frame is nuPlan's map frame
// minus a translation, found once per city by registering the bin's stop lines and lane centrelines onto nuPlan's
// map (GPKG) and cached next to the bin (<bin>.origin.json, or in the planner's bin_cache_dir), keyed by the bin's
// size and modification time.
//
// Float64 throughout, in the reference's operation order (numpy's where it vectorises), so light matching, partner
// rows and light states have the reference's bits; the registration (a rare fallback: every city's origin is cached)
// agrees with numpy and scipy up to the order of float sums.
#pragma once

#include "cosim/cosim_town.hpp"

#include <array>
#include <cstdint>
#include <expected>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace spc {

inline constexpr int kNuplanTrafficTypeLight = 1;  // TRAFFIC_TYPE_LIGHT: the bins' traffic-element type of a light
// nuPlan TrafficLightStatusType -> light state; training never produces UNKNOWN, so unknown or unreported is GREEN
inline constexpr int kNuplanLightStateRed = 1;
inline constexpr int kNuplanLightStateYellow = 2;
inline constexpr int kNuplanLightStateGreen = 3;
inline constexpr double kNuplanLightMatchMaxDistM = 15.0;  // connector entries sit up to 14 m before/after the line
inline constexpr double kNuplanLightMatchMaxHeadingDiffDeg = 75.0;  // keeps skewed lines, rejects cross (90) and oncoming
inline constexpr double kNuplanRegistrationMaxResidualM = 0.5;      // planner.py _city_bin_origin

// NuPlanTransform: translation only, bin = nuPlan map - origin.
struct NuplanTransform {
    double ox = 0.0, oy = 0.0;
    std::pair<double, double> loc_to_bin(double x, double y) const { return {x - ox, y - oy}; }
    std::pair<double, double> bin_to_loc(double bx, double by) const { return {bx + ox, by + oy}; }
};

// read_bin_geometry: the bin's traffic elements in the bin frame, float64 from the file's float32.
struct NuplanBinGeometry {
    std::vector<std::array<double, 4>> stop_lines;          // x1, y1, x2, y2
    std::vector<std::array<double, 2>> stop_line_centers;   // 0.5 * (p1 + p2)
    std::vector<double> stop_line_headings;                 // rad
    std::vector<int32_t> traffic_types;
    int num_traffic() const { return static_cast<int>(stop_lines.size()); }
};
NuplanBinGeometry nuplan_bin_geometry(const TownMap &map);

// read_bin_lane_points: the vertices of the lanes (road types 0..9), float64, subsampled to max_points as numpy's
// linspace(0, n - 1, max_points).astype(int) picks them.
std::expected<std::vector<std::array<double, 2>>, std::string> nuplan_bin_lane_points(const TownMap &map,
                                                                                    size_t max_points = 200'000);

// --- the city bin's origin -------------------------------------------------------------------------------------

// The bin's fingerprint: f"{size:x}-{mtime_ns:x}" (files derived from a bin carry it, so a regenerated bin never
// reuses them).
std::expected<std::string, std::string> nuplan_bin_fingerprint(const std::string &bin_path);
// <bin without .bin>.origin.json next to the bin, and the same name in bin_cache_dir.
std::string nuplan_origin_sidecar_path(const std::string &bin_path);
std::string nuplan_origin_cache_path(const std::string &bin_path, const std::string &bin_cache_dir);
// The cached origin (the sidecar next to the bin, else the one in bin_cache_dir) when its "source" is the bin's
// fingerprint or absent (written before fingerprints existed); nullopt: the origin has to be registered.
std::expected<std::optional<NuplanTransform>, std::string> nuplan_cached_origin(const std::string &bin_path,
                                                                               const std::string &bin_cache_dir);

// coarse_translation_vote: every ref - src pair (each side subsampled to 3000) votes on a grid-m cell; the median of
// the differences within 1.5 cells of the winner's mean is a few-metre start for nuplan_fit_translation.
std::expected<std::array<double, 2>, std::string> nuplan_coarse_translation_vote(
    const std::vector<std::array<double, 2>> &src, const std::vector<std::array<double, 2>> &ref, double grid = 5.0);

struct NuplanTranslationFit {
    std::array<double, 2> translation{};
    double median_residual_m = 0.0;
};
// fit_translation: translation-only ICP of src + t onto ref (nearest neighbours; src subsampled to max_points).
std::expected<NuplanTranslationFit, std::string> nuplan_fit_translation(
    const std::vector<std::array<double, 2>> &src, const std::vector<std::array<double, 2>> &ref,
    std::optional<std::array<double, 2>> init, int iterations = 50, size_t max_points = 2000);

// _city_bin_origin's registration: the stop-line vote, then the ICP of the bin's lane points onto the GPKG baseline
// points; refuses a median residual above 0.5 m; writes the sidecar (next to the bin, else into bin_cache_dir; a
// folder that cannot be written is skipped) and prints the reference's line.
std::expected<NuplanTransform, std::string> nuplan_register_origin(
    const std::string &bin_path, const std::string &bin_cache_dir, const TownMap &map,
    const NuplanBinGeometry &geometry, const std::vector<std::array<double, 2>> &stop_polygon_centroids,
    const std::vector<std::array<double, 2>> &baseline_points);

// --- lights --------------------------------------------------------------------------------------------------

// A signalised lane connector's entry pose (its baseline's first point) in nuPlan's map frame.
struct NuplanConnectorEntry {
    std::string id;
    double x = 0.0, y = 0.0, heading = 0.0;
};
using NuplanConnectorMap = std::unordered_map<std::string, int>;  // lane connector id -> bin traffic element

// point_to_segment_distance: from (px, py) to the segment [x1, y1, x2, y2] (degenerate ones as length 3e-5 m).
double nuplan_point_to_segment_distance(double point_x, double point_y, const std::array<double, 4> &segment);

// match_connectors_to_stop_lines: each entry takes the nearest light stop line within max_dist_m facing its travel
// direction (within max_heading_diff_deg), measured to the line segment.
NuplanConnectorMap nuplan_match_connectors_to_stop_lines(const std::vector<NuplanConnectorEntry> &entries,
                                                         const NuplanTransform &transform,
                                                         const NuplanBinGeometry &geometry,
                                                         double max_dist_m = kNuplanLightMatchMaxDistM,
                                                         double max_heading_diff_deg = kNuplanLightMatchMaxHeadingDiffDeg);

// One entry of PlannerInput.traffic_light_data, in the devkit's order.
struct NuplanLightStatus {
    std::string lane_connector_id;
    int state = kNuplanLightStateGreen;  // from the status name: RED, YELLOW, GREEN, UNKNOWN (= GREEN)
};
std::expected<int, std::string> nuplan_light_state_from_name(std::string_view status_name);

// traffic_light_states: per bin element; connectors share stop-line elements, so a route element takes its route
// connector's status (the last one reported), any other the most restrictive reported one; unreported = GREEN.
std::vector<int32_t> nuplan_traffic_light_states(const std::vector<NuplanLightStatus> &statuses,
                                                 const NuplanConnectorMap &connector_map, int num_traffic,
                                                 const std::vector<std::string> &route_connector_ids);

// --- partners ------------------------------------------------------------------------------------------------

// One tracked object as the planner sends it (nuPlan's map frame, the devkit's order).
struct NuplanTrackedObject {
    std::string token;           // track_token
    std::string type_name;       // TrackedObjectType name: VEHICLE, PEDESTRIAN, BICYCLE, TRAFFIC_CONE, ...
    double x = 0.0, y = 0.0, heading = 0.0;
    double vx = 0.0, vy = 0.0;   // 0 for objects without a velocity
    double speed_mps = 0.0;      // math.hypot(vx, vy) as Python computed it (0 without a velocity)
    double length = 0.0, width = 0.0;
    bool kept = false;           // partner_tracked_objects kept it (moving types; static ones only on a lane)
};
// _NUPLAN_AGENT_TYPE.get(name, 1): 1 vehicle, 2 pedestrian, 3 bicycle.
int nuplan_agent_type(std::string_view type_name);

// tracked_objects_to_arrays: float32 rows in the bin frame.
struct NuplanPartnerRows {
    std::vector<float> x, y, heading, vx, vy, length, width;
    std::vector<int32_t> type;
    size_t size() const { return x.size(); }
};
NuplanPartnerRows nuplan_partner_rows(const std::vector<const NuplanTrackedObject *> &objects,
                                      const NuplanTransform &transform);
// pad_vru_partner_sizes: pedestrian and bicycle boxes grow by pad_m in length and width (float32 sums).
void nuplan_pad_vru_partner_sizes(NuplanPartnerRows &rows, double pad_m);
// nearest_partner_slots: the devkit's order when they fit, else the slots nearest to the ego (stable).
std::vector<int> nuplan_nearest_partner_slots(const std::vector<float> &x, const std::vector<float> &y, double ego_x,
                                              double ego_y, int slots);

}  // namespace spc
