#include "cosim/cosim_segment_grid.hpp"

#include <algorithm>
#include <numeric>

namespace spc {

namespace {

// Above sqrt(0.5): a segment that touches a cell passes within half the cell's diagonal of the cell's centre.
constexpr double kCellHalfDiagonal = 0.7072;

bool within_grid_range(double value) { return std::fabs(value) <= kSegmentGridMaxCoordinateM; }  // false for NaN

// The cell column (or row) of a coordinate, not clamped: a point outside the grid has an index outside of it.
// Coordinates and origin are within kSegmentGridMaxCoordinateM and cell_m is at least kSegmentGridMinCellM, so the
// value fits an int.
int cell_of(double coordinate, double origin, double cell_m) {
    return static_cast<int>(std::floor((coordinate - origin) / cell_m));
}

// Calls visit(cell) for every cell the segment touches (and a few more within the slack): the cells of its bounding
// box that it passes within half a diagonal of.
template <typename Visit>
void for_each_cell_of_segment(const SegmentGrid &grid, const LaneSegment &segment, Visit &&visit) {
    const double slack = kSegmentGridSlackM;
    const int x0 = std::max(cell_of(std::min(segment.sx, segment.ex) - slack, grid.origin_x, grid.cell_m), 0);
    const int x1 = std::min(cell_of(std::max(segment.sx, segment.ex) + slack, grid.origin_x, grid.cell_m), grid.cols - 1);
    const int y0 = std::max(cell_of(std::min(segment.sy, segment.ey) - slack, grid.origin_y, grid.cell_m), 0);
    const int y1 = std::min(cell_of(std::max(segment.sy, segment.ey) + slack, grid.origin_y, grid.cell_m), grid.rows - 1);
    const double reach = grid.cell_m * kCellHalfDiagonal + 2.0 * slack;
    for (int cell_y = y0; cell_y <= y1; ++cell_y) {
        for (int cell_x = x0; cell_x <= x1; ++cell_x) {
            const double centre_x = grid.origin_x + (cell_x + 0.5) * grid.cell_m;
            const double centre_y = grid.origin_y + (cell_y + 0.5) * grid.cell_m;
            if (segment_foot(segment, centre_x, centre_y).dist > reach) continue;
            visit(static_cast<size_t>(cell_y) * static_cast<size_t>(grid.cols) + static_cast<size_t>(cell_x));
        }
    }
}

}  // namespace

LaneSegment lane_segment(double sx, double sy, double ex, double ey) {
    LaneSegment segment{sx, sy, ex, ey, ex - sx, ey - sy, 0.0};
    segment.length_sq = std::max(segment.dx * segment.dx + segment.dy * segment.dy, 1e-9);
    return segment;
}

SegmentGrid segment_grid_build(std::span<const LaneSegment> segments, double cell_m) {
    SegmentGrid grid;
    if (segments.empty() || segments.size() > UINT32_MAX || !(cell_m >= kSegmentGridMinCellM)) return grid;
    double min_x = segments[0].sx, max_x = min_x, min_y = segments[0].sy, max_y = min_y;
    for (const LaneSegment &segment : segments) {
        for (double value : {segment.sx, segment.sy, segment.ex, segment.ey}) {
            if (!within_grid_range(value)) return grid;
        }
        min_x = std::min({min_x, segment.sx, segment.ex});
        max_x = std::max({max_x, segment.sx, segment.ex});
        min_y = std::min({min_y, segment.sy, segment.ey});
        max_y = std::max({max_y, segment.sy, segment.ey});
    }
    auto cells_along = [&](double extent) { return std::floor(extent / cell_m) + 1.0; };
    while (cells_along(max_x - min_x) * cells_along(max_y - min_y) > kSegmentGridMaxCells) cell_m *= 2.0;
    grid.origin_x = min_x;
    grid.origin_y = min_y;
    grid.cell_m = cell_m;
    grid.cols = static_cast<int>(cells_along(max_x - min_x));
    grid.rows = static_cast<int>(cells_along(max_y - min_y));
    const size_t cell_count = static_cast<size_t>(grid.cols) * static_cast<size_t>(grid.rows);
    // count, then fill: the segments go in ascending, so every cell's list is ascending
    std::vector<size_t> counts(cell_count, 0);
    size_t entries = 0;
    for (const LaneSegment &segment : segments) {
        for_each_cell_of_segment(grid, segment, [&](size_t cell) {
            ++counts[cell];
            ++entries;
        });
    }
    if (entries > UINT32_MAX) return SegmentGrid{};
    grid.cell_first.resize(cell_count + 1);
    uint32_t next = 0;
    for (size_t cell = 0; cell < cell_count; ++cell) {
        grid.cell_first[cell] = next;
        next += static_cast<uint32_t>(counts[cell]);
    }
    grid.cell_first[cell_count] = next;
    grid.cell_segments.resize(entries);
    std::vector<uint32_t> insert_at(grid.cell_first.begin(), grid.cell_first.end() - 1);
    for (size_t s = 0; s < segments.size(); ++s) {
        for_each_cell_of_segment(grid, segments[s],
                                 [&](size_t cell) { grid.cell_segments[insert_at[cell]++] = static_cast<uint32_t>(s); });
    }
    return grid;
}

NearestSegment nearest_segment_scan(std::span<const LaneSegment> segments, double x, double y) {
    NearestSegment nearest{0, SegmentFoot{0.0, 0.0, 0.0, 0.0}};
    for (size_t s = 0; s < segments.size(); ++s) {
        const SegmentFoot foot = segment_foot(segments[s], x, y);
        if (s == 0 || foot.dist < nearest.foot.dist) nearest = {s, foot};  // np.argmin: the first minimum
    }
    return nearest;
}

NearestSegment nearest_segment(std::span<const LaneSegment> segments, const SegmentGrid &grid, double x, double y) {
    if (grid.cols == 0 || !within_grid_range(x) || !within_grid_range(y)) return nearest_segment_scan(segments, x, y);
    const int cell_x = cell_of(x, grid.origin_x, grid.cell_m), cell_y = cell_of(y, grid.origin_y, grid.cell_m);
    // The rings are the cells at Chebyshev distance `ring` from the point's cell. first_ring is the first one that
    // holds a cell of the grid (0 for a point inside it), last_ring the one that holds the grid's farthest cell.
    const int first_ring = std::max({0, -cell_x, cell_x - (grid.cols - 1), -cell_y, cell_y - (grid.rows - 1)});
    const int last_ring = std::max({cell_x, grid.cols - 1 - cell_x, cell_y, grid.rows - 1 - cell_y});
    NearestSegment nearest{0, SegmentFoot{0.0, 0.0, 0.0, 0.0}};
    bool found = false;
    auto visit_cell = [&](int column, int row) {
        const size_t cell = static_cast<size_t>(row) * static_cast<size_t>(grid.cols) + static_cast<size_t>(column);
        for (uint32_t k = grid.cell_first[cell]; k < grid.cell_first[cell + 1]; ++k) {
            const size_t s = grid.cell_segments[k];
            const SegmentFoot foot = segment_foot(segments[s], x, y);
            // the scan's first minimum: the smallest distance, and of equal distances the lowest index
            if (!found || foot.dist < nearest.foot.dist || (foot.dist == nearest.foot.dist && s < nearest.index)) {
                nearest = {s, foot};
                found = true;
            }
        }
    };
    for (int ring = first_ring;; ++ring) {
        const int column_low = std::max(cell_x - ring, 0), column_high = std::min(cell_x + ring, grid.cols - 1);
        const int row_low = std::max(cell_y - ring + 1, 0), row_high = std::min(cell_y + ring - 1, grid.rows - 1);
        if (ring == 0) {
            visit_cell(cell_x, cell_y);  // first_ring 0: the point's cell is in the grid
        } else {
            for (int row : {cell_y - ring, cell_y + ring}) {  // the ring's two full rows
                if (row < 0 || row >= grid.rows) continue;
                for (int column = column_low; column <= column_high; ++column) visit_cell(column, row);
            }
            for (int column : {cell_x - ring, cell_x + ring}) {  // and its two columns between them
                if (column < 0 || column >= grid.cols) continue;
                for (int row = row_low; row <= row_high; ++row) visit_cell(column, row);
            }
        }
        if (ring >= last_ring) break;  // every cell of the grid was read
        // a segment in no cell up to this ring has no point within ring * cell_m of (x, y)
        if (found && nearest.foot.dist < ring * grid.cell_m - kSegmentGridSlackM) break;
    }
    if (!found) return nearest_segment_scan(segments, x, y);  // not reached: every segment is in a cell
    return nearest;
}

void segments_near(const SegmentGrid &grid, size_t segment_count, double x, double y, double radius_m,
                   std::vector<uint32_t> &near) {
    near.clear();
    if (grid.cols == 0 || !within_grid_range(x) || !within_grid_range(y)
        || !(0.0 <= radius_m && radius_m <= kSegmentGridMaxCoordinateM)) {
        near.resize(segment_count);
        std::iota(near.begin(), near.end(), uint32_t{0});
        return;
    }
    const double reach = radius_m + kSegmentGridSlackM;
    const int column_low = std::max(cell_of(x - reach, grid.origin_x, grid.cell_m), 0);
    const int column_high = std::min(cell_of(x + reach, grid.origin_x, grid.cell_m), grid.cols - 1);
    const int row_low = std::max(cell_of(y - reach, grid.origin_y, grid.cell_m), 0);
    const int row_high = std::min(cell_of(y + reach, grid.origin_y, grid.cell_m), grid.rows - 1);
    for (int row = row_low; row <= row_high; ++row) {
        for (int column = column_low; column <= column_high; ++column) {
            const size_t cell = static_cast<size_t>(row) * static_cast<size_t>(grid.cols) + static_cast<size_t>(column);
            near.insert(near.end(), grid.cell_segments.begin() + grid.cell_first[cell],
                        grid.cell_segments.begin() + grid.cell_first[cell + 1]);
        }
    }
    std::sort(near.begin(), near.end());
    near.erase(std::unique(near.begin(), near.end()), near.end());
}

}  // namespace spc
