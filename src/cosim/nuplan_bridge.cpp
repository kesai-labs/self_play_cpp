#include "cosim/nuplan_bridge.hpp"

#include "cosim/cosim_numeric.hpp"
#include "io/json.hpp"

#include <sys/stat.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <format>
#include <fstream>
#include <limits>
#include <numbers>
#include <print>
#include <sstream>
#include <unordered_set>

namespace spc {

namespace {

namespace fs = std::filesystem;

constexpr int kRouteRestrictivenessRed = 0;  // _LIGHT_RESTRICTIVENESS: lower is more restrictive

int light_restrictiveness(int state) {
    if (state == kNuplanLightStateRed) return kRouteRestrictivenessRed;
    if (state == kNuplanLightStateYellow) return 1;
    return 2;  // GREEN
}

// np.linspace(0, n - 1, count).astype(int): i * ((n - 1) / (count - 1)) truncated, the last one n - 1.
std::vector<size_t> linspace_indices(size_t n, size_t count) {
    std::vector<size_t> indices(count);
    const double step = static_cast<double>(n - 1) / static_cast<double>(count - 1);
    for (size_t i = 0; i < count; ++i) indices[i] = static_cast<size_t>(static_cast<double>(i) * step);
    indices[count - 1] = n - 1;
    return indices;
}

std::vector<std::array<double, 2>> subsampled(const std::vector<std::array<double, 2>> &points, size_t max_points) {
    if (points.size() <= max_points) return points;
    std::vector<std::array<double, 2>> out;
    out.reserve(max_points);
    for (size_t index : linspace_indices(points.size(), max_points)) out.push_back(points[index]);
    return out;
}

// The nearest neighbour of a query among fixed points (scipy's cKDTree.query with k = 1, Euclidean): a 2-d tree of
// median splits over a permutation of the points.
class NearestNeighbours {
  public:
    explicit NearestNeighbours(const std::vector<std::array<double, 2>> &points) : points_(points) {
        order_.resize(points_.size());
        for (size_t i = 0; i < order_.size(); ++i) order_[i] = static_cast<uint32_t>(i);
        build(0, order_.size(), 0);
    }
    // (index, distance) of the nearest point
    std::pair<size_t, double> query(double qx, double qy) const {
        size_t best = 0;
        double best_squared = std::numeric_limits<double>::infinity();
        search(qx, qy, 0, order_.size(), 0, best, best_squared);
        return {best, std::sqrt(best_squared)};
    }

  private:
    void build(size_t lo, size_t hi, int axis) {
        if (hi - lo <= 1) return;
        const size_t mid = lo + (hi - lo) / 2;
        std::nth_element(order_.begin() + static_cast<std::ptrdiff_t>(lo), order_.begin() + static_cast<std::ptrdiff_t>(mid),
                         order_.begin() + static_cast<std::ptrdiff_t>(hi),
                         [&](uint32_t a, uint32_t b) { return points_[a][axis] < points_[b][axis]; });
        build(lo, mid, 1 - axis);
        build(mid + 1, hi, 1 - axis);
    }
    void search(double qx, double qy, size_t lo, size_t hi, int axis, size_t &best, double &best_squared) const {
        if (lo >= hi) return;
        const size_t mid = lo + (hi - lo) / 2;
        const auto &point = points_[order_[mid]];
        const double dx = qx - point[0], dy = qy - point[1];
        const double squared = dx * dx + dy * dy;
        if (squared < best_squared) {
            best_squared = squared;
            best = order_[mid];
        }
        const double diff = axis == 0 ? dx : dy;
        const bool left_first = diff < 0.0;
        if (left_first) {
            search(qx, qy, lo, mid, 1 - axis, best, best_squared);
            if (diff * diff < best_squared) search(qx, qy, mid + 1, hi, 1 - axis, best, best_squared);
        } else {
            search(qx, qy, mid + 1, hi, 1 - axis, best, best_squared);
            if (diff * diff < best_squared) search(qx, qy, lo, mid, 1 - axis, best, best_squared);
        }
    }

    const std::vector<std::array<double, 2>> &points_;
    std::vector<uint32_t> order_;
};

std::optional<double> json_to_double(const JsonValue *value) {
    if (value == nullptr) return std::nullopt;
    if (value->kind == JsonKind::number) return value->number_value;
    if (value->kind == JsonKind::integer) return static_cast<double>(value->integer_value);
    return std::nullopt;
}

std::expected<std::string, std::string> read_text(const std::string &path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) return std::unexpected(std::format("cannot read {}", path));
    std::ostringstream text;
    text << file.rdbuf();
    return text.str();
}

}  // namespace

NuplanBinGeometry nuplan_bin_geometry(const TownMap &map) {
    NuplanBinGeometry geometry;
    for (const TownTrafficControl &traffic : map.traffic) {
        const std::array<double, 4> line{traffic.stop_line[0], traffic.stop_line[1], traffic.stop_line[3],
                                         traffic.stop_line[4]};
        geometry.stop_lines.push_back(line);
        geometry.stop_line_centers.push_back({0.5 * (line[0] + line[2]), 0.5 * (line[1] + line[3])});
        geometry.stop_line_headings.push_back(traffic.heading);
        geometry.traffic_types.push_back(traffic.type);
    }
    return geometry;
}

std::expected<std::vector<std::array<double, 2>>, std::string> nuplan_bin_lane_points(const TownMap &map,
                                                                                    size_t max_points) {
    std::vector<std::array<double, 2>> points;
    for (const TownRoad &road : map.roads) {
        if (road.type < 0 || road.type > 9) continue;
        for (size_t i = 0; i < road.x.size(); ++i) points.push_back({road.x[i], road.y[i]});
    }
    if (points.empty()) return std::unexpected("no lane elements to register against");
    return subsampled(points, max_points);
}

// --- origin ----------------------------------------------------------------------------------------------------

std::expected<std::string, std::string> nuplan_bin_fingerprint(const std::string &bin_path) {
    struct stat status{};
    if (::stat(bin_path.c_str(), &status) != 0) return std::unexpected(std::format("cannot stat {}", bin_path));
    const int64_t mtime_ns = static_cast<int64_t>(status.st_mtim.tv_sec) * 1'000'000'000 + status.st_mtim.tv_nsec;
    return std::format("{:x}-{:x}", static_cast<int64_t>(status.st_size), mtime_ns);
}

std::string nuplan_origin_sidecar_path(const std::string &bin_path) {
    return fs::path(bin_path).replace_extension(".origin.json").string();
}

std::string nuplan_origin_cache_path(const std::string &bin_path, const std::string &bin_cache_dir) {
    return (fs::path(bin_cache_dir) / fs::path(nuplan_origin_sidecar_path(bin_path)).filename()).string();
}

std::expected<std::optional<NuplanTransform>, std::string> nuplan_cached_origin(const std::string &bin_path,
                                                                               const std::string &bin_cache_dir) {
    auto fingerprint = nuplan_bin_fingerprint(bin_path);
    if (!fingerprint) return std::unexpected(fingerprint.error());
    const std::string sidecar = nuplan_origin_sidecar_path(bin_path);
    // the reference reads the sidecar next to the bin when it exists, the cache's only otherwise
    const std::string cache = fs::exists(sidecar) ? sidecar : nuplan_origin_cache_path(bin_path, bin_cache_dir);
    if (!fs::exists(cache)) return std::optional<NuplanTransform>{};
    auto text = read_text(cache);
    if (!text) return std::unexpected(text.error());
    auto parsed = json_parse(*text);
    if (!parsed) return std::unexpected(std::format("{}: {}", cache, json_format_parse_error(parsed.error())));
    const JsonValue *source = json_find(*parsed, "source");
    if (source != nullptr && !(source->kind == JsonKind::string && source->string_value == *fingerprint)) {
        return std::optional<NuplanTransform>{};
    }
    const JsonValue *origin = json_find(*parsed, "origin");
    if (origin == nullptr || origin->kind != JsonKind::array || origin->array_items.size() < 2) {
        return std::unexpected(std::format("{}: no origin [x, y]", cache));
    }
    const auto ox = json_to_double(&origin->array_items[0]), oy = json_to_double(&origin->array_items[1]);
    if (!ox || !oy) return std::unexpected(std::format("{}: origin is not two numbers", cache));
    return std::optional<NuplanTransform>{NuplanTransform{*ox, *oy}};
}

std::expected<std::array<double, 2>, std::string> nuplan_coarse_translation_vote(
    const std::vector<std::array<double, 2>> &src_points, const std::vector<std::array<double, 2>> &ref_points,
    double grid) {
    if (src_points.size() < 3 || ref_points.size() < 3) {
        return std::unexpected("coarse_translation_vote needs at least 3 landmarks per side");
    }
    const auto src = subsampled(src_points, 3000), ref = subsampled(ref_points, 3000);
    // d = (ref[None] - src[:, None]).reshape(-1, 2): row i * len(ref) + j is ref[j] - src[i]
    std::vector<std::array<double, 2>> d;
    std::vector<int64_t> hashed;
    d.reserve(src.size() * ref.size());
    hashed.reserve(src.size() * ref.size());
    for (const auto &s : src) {
        for (const auto &r : ref) {
            const std::array<double, 2> diff{r[0] - s[0], r[1] - s[1]};
            d.push_back(diff);
            // np.round: half to even, the default rounding mode's nearbyint
            const auto key_x = static_cast<int64_t>(std::nearbyint(diff[0] / grid));
            const auto key_y = static_cast<int64_t>(std::nearbyint(diff[1] / grid));
            hashed.push_back(key_x * 1'000'003 + key_y);
        }
    }
    // np.unique(..., return_counts=True)[counts.argmax()]: the most frequent hash, the smallest one on ties
    std::vector<int64_t> sorted = hashed;
    std::sort(sorted.begin(), sorted.end());
    int64_t winner = sorted[0];
    size_t winner_count = 0;
    for (size_t i = 0; i < sorted.size();) {
        size_t j = i;
        while (j < sorted.size() && sorted[j] == sorted[i]) ++j;
        if (j - i > winner_count) {
            winner_count = j - i;
            winner = sorted[i];
        }
        i = j;
    }
    // t0 = d[hashed == winner].mean(axis=0): numpy adds the rows in order
    std::array<double, 2> sum{0.0, 0.0};
    size_t count = 0;
    for (size_t i = 0; i < d.size(); ++i) {
        if (hashed[i] != winner) continue;
        sum[0] += d[i][0];
        sum[1] += d[i][1];
        ++count;
    }
    const std::array<double, 2> t0{sum[0] / static_cast<double>(count), sum[1] / static_cast<double>(count)};
    std::vector<double> near_x, near_y;
    for (const auto &diff : d) {
        if (std::hypot(diff[0] - t0[0], diff[1] - t0[1]) < 1.5 * grid) {
            near_x.push_back(diff[0]);
            near_y.push_back(diff[1]);
        }
    }
    return std::array<double, 2>{py::median(std::move(near_x)), py::median(std::move(near_y))};
}

std::expected<NuplanTranslationFit, std::string> nuplan_fit_translation(
    const std::vector<std::array<double, 2>> &src_points, const std::vector<std::array<double, 2>> &ref,
    std::optional<std::array<double, 2>> init, int iterations, size_t max_points) {
    if (src_points.size() < 2 || ref.size() < 2) {
        return std::unexpected("fit_translation needs at least 2 points in src and ref");
    }
    const auto src = subsampled(src_points, max_points);
    const NearestNeighbours nearest(ref);
    auto column_means = [](const std::vector<std::array<double, 2>> &points) {
        std::array<double, 2> sum{0.0, 0.0};
        for (const auto &point : points) {
            sum[0] += point[0];
            sum[1] += point[1];
        }
        return std::array<double, 2>{sum[0] / static_cast<double>(points.size()),
                                     sum[1] / static_cast<double>(points.size())};
    };
    std::array<double, 2> t{};
    if (init) {
        t = *init;
    } else {
        const auto ref_mean = column_means(ref), src_mean = column_means(src);
        t = {ref_mean[0] - src_mean[0], ref_mean[1] - src_mean[1]};
    }
    for (int iteration = 0; iteration < iterations; ++iteration) {
        std::array<double, 2> sum{0.0, 0.0};
        for (const auto &point : src) {
            const double moved_x = point[0] + t[0], moved_y = point[1] + t[1];
            const auto [index, distance] = nearest.query(moved_x, moved_y);
            sum[0] += ref[index][0] - moved_x;
            sum[1] += ref[index][1] - moved_y;
        }
        const std::array<double, 2> step{sum[0] / static_cast<double>(src.size()),
                                         sum[1] / static_cast<double>(src.size())};
        t = {t[0] + step[0], t[1] + step[1]};
        if (std::hypot(step[0], step[1]) < 1e-6) break;
    }
    std::vector<double> distances;
    distances.reserve(src.size());
    for (const auto &point : src) distances.push_back(nearest.query(point[0] + t[0], point[1] + t[1]).second);
    return NuplanTranslationFit{.translation = t, .median_residual_m = py::median(std::move(distances))};
}

std::expected<NuplanTransform, std::string> nuplan_register_origin(
    const std::string &bin_path, const std::string &bin_cache_dir, const TownMap &map,
    const NuplanBinGeometry &geometry, const std::vector<std::array<double, 2>> &stop_polygon_centroids,
    const std::vector<std::array<double, 2>> &baseline_points) {
    if (geometry.stop_line_centers.empty()) {
        return std::unexpected(std::format("{}: no traffic elements to register the origin with", bin_path));
    }
    auto fingerprint = nuplan_bin_fingerprint(bin_path);
    if (!fingerprint) return std::unexpected(fingerprint.error());
    auto init = nuplan_coarse_translation_vote(geometry.stop_line_centers, stop_polygon_centroids);
    if (!init) return std::unexpected(init.error());
    auto lane_points = nuplan_bin_lane_points(map);
    if (!lane_points) return std::unexpected(std::format("{}: {}", bin_path, lane_points.error()));
    auto fit = nuplan_fit_translation(*lane_points, baseline_points, *init);
    if (!fit) return std::unexpected(fit.error());
    const auto [t, residual] = *fit;
    if (residual > kNuplanRegistrationMaxResidualM) {
        return std::unexpected(std::format(
            "{}: lane-geometry registration residual {:.2f} m — bin does not match this city's GPKG map, refusing to "
            "guess the origin.",
            bin_path, residual));
    }
    JsonValue payload = json_object();
    JsonValue origin = json_array();
    json_array_append(origin, json_number(t[0]));
    json_array_append(origin, json_number(t[1]));
    json_object_set(payload, "origin", std::move(origin));
    json_object_set(payload, "residual_m", json_number(residual));
    json_object_set(payload, "source", json_string(*fingerprint));
    const std::string text = json_write(payload);
    for (const std::string &target :
         {nuplan_origin_sidecar_path(bin_path), nuplan_origin_cache_path(bin_path, bin_cache_dir)}) {
        std::error_code error;
        fs::create_directories(fs::path(target).parent_path(), error);
        if (error) continue;
        std::ofstream file(target, std::ios::binary | std::ios::trunc);
        if (!file) continue;
        file << text;
        file.close();
        if (file) break;
    }
    std::println("[opengigaflow_planner] registered {}: origin=({:.2f}, {:.2f}) resid={:.1f} cm",
                 fs::path(bin_path).filename().string(), t[0], t[1], residual * 100.0);
    std::fflush(stdout);
    return NuplanTransform{t[0], t[1]};
}

// --- lights ----------------------------------------------------------------------------------------------------

double nuplan_point_to_segment_distance(double point_x, double point_y, const std::array<double, 4> &segment) {
    const double ax = segment[0], ay = segment[1], dx = segment[2] - ax, dy = segment[3] - ay;
    const double length_sq = std::max(dx * dx + dy * dy, 1e-9);  // np.maximum
    const double t = py::clip(((point_x - ax) * dx + (point_y - ay) * dy) / length_sq, 0.0, 1.0);
    return std::hypot(ax + t * dx - point_x, ay + t * dy - point_y);
}

NuplanConnectorMap nuplan_match_connectors_to_stop_lines(const std::vector<NuplanConnectorEntry> &entries,
                                                         const NuplanTransform &transform,
                                                         const NuplanBinGeometry &geometry, double max_dist_m,
                                                         double max_heading_diff_deg) {
    // np.radians(75.0): x * (pi / 180), as math.radians
    const double max_heading_diff_rad = py::radians(max_heading_diff_deg);
    constexpr double kPi = std::numbers::pi;
    NuplanConnectorMap mapping;
    const int count = geometry.num_traffic();
    for (const NuplanConnectorEntry &entry : entries) {
        const auto [bx, by] = transform.loc_to_bin(entry.x, entry.y);
        int best = -1;
        double best_distance = std::numeric_limits<double>::infinity();
        for (int k = 0; k < count; ++k) {
            if (geometry.traffic_types[static_cast<size_t>(k)] != kNuplanTrafficTypeLight) continue;
            const double heading_diff = std::abs(
                py::mod(geometry.stop_line_headings[static_cast<size_t>(k)] - entry.heading + kPi, 2.0 * kPi) - kPi);
            if (!(heading_diff <= max_heading_diff_rad)) continue;
            const double distance = nuplan_point_to_segment_distance(bx, by, geometry.stop_lines[static_cast<size_t>(k)]);
            // dist.argmin(): the first smallest
            if (best < 0 || distance < best_distance) {
                best = k;
                best_distance = distance;
            }
        }
        if (best >= 0 && best_distance <= max_dist_m) mapping[entry.id] = best;
    }
    return mapping;
}

std::expected<int, std::string> nuplan_light_state_from_name(std::string_view status_name) {
    if (status_name == "RED") return kNuplanLightStateRed;
    if (status_name == "YELLOW") return kNuplanLightStateYellow;
    if (status_name == "GREEN" || status_name == "UNKNOWN") return kNuplanLightStateGreen;
    return std::unexpected(std::format("unknown traffic light status '{}'", status_name));
}

std::vector<int32_t> nuplan_traffic_light_states(const std::vector<NuplanLightStatus> &statuses,
                                                 const NuplanConnectorMap &connector_map, int num_traffic,
                                                 const std::vector<std::string> &route_connector_ids) {
    std::vector<int32_t> states(static_cast<size_t>(num_traffic), kNuplanLightStateGreen);
    const std::unordered_set<std::string> on_route(route_connector_ids.begin(), route_connector_ids.end());
    std::unordered_set<int> route_elements;
    for (const std::string &id : on_route) {
        if (auto found = connector_map.find(id); found != connector_map.end()) route_elements.insert(found->second);
    }
    for (const NuplanLightStatus &status : statuses) {
        auto found = connector_map.find(status.lane_connector_id);
        if (found == connector_map.end()) continue;
        const int element = found->second;
        int32_t &state = states[static_cast<size_t>(element)];
        if (on_route.contains(status.lane_connector_id)) {
            state = status.state;
        } else if (!route_elements.contains(element)
                   && light_restrictiveness(status.state) < light_restrictiveness(state)) {
            state = status.state;
        }
    }
    return states;
}

// --- partners --------------------------------------------------------------------------------------------------

int nuplan_agent_type(std::string_view type_name) {
    if (type_name == "PEDESTRIAN") return 2;
    if (type_name == "BICYCLE") return 3;
    return 1;  // VEHICLE and every other type
}

NuplanPartnerRows nuplan_partner_rows(const std::vector<const NuplanTrackedObject *> &objects,
                                      const NuplanTransform &transform) {
    NuplanPartnerRows rows;
    for (const NuplanTrackedObject *object : objects) {
        const auto [bx, by] = transform.loc_to_bin(object->x, object->y);
        rows.x.push_back(static_cast<float>(bx));
        rows.y.push_back(static_cast<float>(by));
        rows.heading.push_back(static_cast<float>(object->heading));
        rows.vx.push_back(static_cast<float>(object->vx));
        rows.vy.push_back(static_cast<float>(object->vy));
        rows.type.push_back(nuplan_agent_type(object->type_name));
        rows.length.push_back(static_cast<float>(object->length));
        rows.width.push_back(static_cast<float>(object->width));
    }
    return rows;
}

void nuplan_pad_vru_partner_sizes(NuplanPartnerRows &rows, double pad_m) {
    // float32 array + Python float: numpy adds in float32 with the pad rounded to float32
    const auto pad = static_cast<float>(pad_m);
    for (size_t i = 0; i < rows.size(); ++i) {
        if (rows.type[i] != 2 && rows.type[i] != 3) continue;
        rows.length[i] = rows.length[i] + pad;
        rows.width[i] = rows.width[i] + pad;
    }
}

std::vector<int> nuplan_nearest_partner_slots(const std::vector<float> &x, const std::vector<float> &y, double ego_x,
                                              double ego_y, int slots) {
    std::vector<int> order(x.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = static_cast<int>(i);
    if (static_cast<int>(x.size()) <= slots) return order;
    std::vector<double> distance_sq(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        const double dx = static_cast<double>(x[i]) - ego_x, dy = static_cast<double>(y[i]) - ego_y;
        distance_sq[i] = dx * dx + dy * dy;
    }
    std::stable_sort(order.begin(), order.end(),
                     [&](int a, int b) { return distance_sq[static_cast<size_t>(a)] < distance_sq[static_cast<size_t>(b)]; });
    order.resize(static_cast<size_t>(slots));
    return order;
}

}  // namespace spc
