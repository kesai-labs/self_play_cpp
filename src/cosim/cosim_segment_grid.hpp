// A town's lane segments and a grid over them, for the two lane searches of the CARLA co-sim's route start
// (cosim_bridge.cpp): the nearest segment of a point (calibrate_town_offset) and the segments within a radius of a
// point (map_lights_to_bin). The reference (carla_bridge.py) computes a point's distance to every lane segment of the
// town with numpy. That is fine for Town01 to Town10HD (a few thousand segments) and not for Town13: 127,700
// segments, CARLA's 80,000+ driving waypoints and four calibration passes are 4e10 distances at every route start.
//
// Not in the reference. The grid changes no result: each query returns exactly what the scan over all segments
// returns, the same segment and the same float64 values (tests/cosim/test_cosim_segment_grid.cpp compares them, ties
// and points outside the map included). Why it is exact:
//   - A segment is listed in every cell it touches (segment_grid_build lists a few more: slack below).
//   - The distance of a point and a segment is computed by one function for the scan and the grid (segment_foot), so
//     both see the same float64 values.
//   - nearest_segment looks at the cells around the point's cell ring by ring and stops once the best distance is
//     below what any segment outside the rings can have (ring * cell_m less the slack). Among equal distances the
//     lowest index wins, which is the scan's first minimum (np.argmin).
//   - segments_near returns, ascending, every segment listed in a cell that the point's square of side 2 * radius
//     (plus the slack) touches; the caller tests each one's distance as its scan does, in the scan's order.
// The slack (kSegmentGridSlackM, 1e-6 m) is far above the rounding of the cell and distance arithmetic for
// coordinates up to kSegmentGridMaxCoordinateM (1e6 m: float64 steps of 1e-10 m). Outside of what the argument covers
// (a non-finite or larger coordinate in a segment or in the point) there is no grid and the query is the scan.
#pragma once

#include "cosim/cosim_numeric.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace spc {

// One bin lane segment, in float64 (the bin's float32 values, as numpy holds read_bin's Python floats).
struct LaneSegment {
    double sx, sy, ex, ey;
    double dx, dy, length_sq;  // end - start, and max(|end - start|^2, 1e-9)
};
LaneSegment lane_segment(double sx, double sy, double ex, double ey);

// The nearest point of a segment to (x, y): t = clip(((x - sx) dx + (y - sy) dy) / length_sq, 0, 1), the point
// start + t (end - start) and its distance np.hypot(x - foot_x, y - foot_y).
struct SegmentFoot {
    double t, x, y, dist;
};
inline SegmentFoot segment_foot(const LaneSegment &segment, double x, double y) {
    const double t =
        py::clip(((x - segment.sx) * segment.dx + (y - segment.sy) * segment.dy) / segment.length_sq, 0.0, 1.0);
    const double foot_x = segment.sx + t * segment.dx, foot_y = segment.sy + t * segment.dy;
    return {t, foot_x, foot_y, std::hypot(x - foot_x, y - foot_y)};
}

inline constexpr double kSegmentGridCellM = 20.0;           // a few lane segments long: a query reads 9 cells or so
inline constexpr double kSegmentGridMinCellM = 1.0;         // smaller cells get no grid (the slack is sized for these)
inline constexpr double kSegmentGridSlackM = 1e-6;
inline constexpr double kSegmentGridMaxCoordinateM = 1e6;
inline constexpr double kSegmentGridMaxCells = 4e6;         // a larger extent gets larger cells (doubled until it fits)

struct SegmentGrid {
    double origin_x = 0.0, origin_y = 0.0;  // the corner of cell (0, 0): the segments' smallest x and y
    double cell_m = 0.0;
    int cols = 0, rows = 0;                 // 0: no grid, every query is the scan
    std::vector<uint32_t> cell_first;       // [cols * rows + 1]: cell c holds cell_segments[cell_first[c] .. cell_first[c + 1])
    std::vector<uint32_t> cell_segments;    // segment indices, ascending within a cell
};

// The grid of the segments, or no grid (cols 0) when there is no segment, one has a coordinate that is not finite or
// beyond kSegmentGridMaxCoordinateM, or cell_m is below kSegmentGridMinCellM.
SegmentGrid segment_grid_build(std::span<const LaneSegment> segments, double cell_m = kSegmentGridCellM);

struct NearestSegment {
    size_t index;
    SegmentFoot foot;
};
// The reference's search: the first segment with the smallest distance to (x, y) (np.argmin: a NaN distance of
// segment 0 stays). segments must not be empty.
NearestSegment nearest_segment_scan(std::span<const LaneSegment> segments, double x, double y);
// The same segment and foot through the grid (which must be the grid of these segments).
NearestSegment nearest_segment(std::span<const LaneSegment> segments, const SegmentGrid &grid, double x, double y);

// near: ascending, without repeats, every segment whose distance to (x, y) is at most radius_m, and others close by
// (all segments without a grid, and for a point or radius the grid's argument does not cover). A scan that keeps the
// segments with distance <= radius_m keeps the same ones whether it runs over all segments or over `near`.
void segments_near(const SegmentGrid &grid, size_t segment_count, double x, double y, double radius_m,
                   std::vector<uint32_t> &near);

}  // namespace spc
