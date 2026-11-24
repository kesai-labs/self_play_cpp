"""nuPlan's map read for the nuPlan planner (Hydra target opengigaflow.ocean.cosim.nuplan.planner): the lane-graph
route, the roadblock goals and the static objects on lanes; nuplan is imported lazily.

Adapted (eval/README.md): the reference's module also held the planner's numeric readback (the city-bin frame, the
bin's geometry and origin registration, the light matching, the partner rows and light states), which
spc_nuplan_server does now (src/cosim/nuplan_bridge.hpp, tested against the reference in tests/cosim); what is left
is the reference's code unchanged, the part that needs nuPlan's Python map API.
"""

import numpy as np

ROUTE_SEARCH_DEPTH_BLOCKS = 30  # PDM's Dijkstra window over route roadblocks


def route_lane_ids(map_api, route_roadblock_ids, start_x: float, start_y: float, start_heading: float):
    """[lane ids] of the PDM-style lane-graph route: Dijkstra from the on-route lane under the ego with the smallest
    heading error (never a crossing lane of the same junction) to the last route roadblock."""
    from nuplan.common.actor_state.state_representation import Point2D
    from carl_nuplan.planning.simulation.planner.pdm_planner.utils.graph_search.dijkstra import Dijkstra

    blocks = _route_blocks(map_api, dict.fromkeys(route_roadblock_ids))
    if not blocks:
        return []
    route_lanes = {lane.id: lane for block in blocks for lane in block.interior_edges}

    def _lane_pts(lane):
        return np.array([[p.x, p.y] for p in lane.baseline_path.discrete_path])

    def _heading_error(lane):
        path = lane.baseline_path.discrete_path
        pts = _lane_pts(lane)
        nearest = int(np.argmin(np.hypot(*(pts - (start_x, start_y)).T)))
        return abs((path[nearest].heading - start_heading + np.pi) % (2.0 * np.pi) - np.pi)

    def _distance(lane):
        return float(np.min(np.hypot(*(_lane_pts(lane) - (start_x, start_y)).T)))

    ego_point = Point2D(start_x, start_y)
    containing = sorted((lane for lane in route_lanes.values() if lane.contains_point(ego_point)), key=_heading_error)
    block_ids = [block.id for block in blocks]
    start_block_idx = block_ids.index(containing[0].get_roadblock_id()) if containing else 0
    # the ego's lane may not connect to the next route block (wrong lane for the turn): its siblings, nearest first
    siblings = sorted(
        (lane for lane in blocks[start_block_idx].interior_edges if lane not in containing), key=_distance
    )
    candidates = containing + siblings or sorted(route_lanes.values(), key=_distance)[:1]
    target_block = blocks[min(len(blocks) - 1, start_block_idx + ROUTE_SEARCH_DEPTH_BLOCKS - 1)]
    path = []
    for start_lane in candidates:
        candidate_path, found = Dijkstra(start_lane, list(route_lanes.keys())).search(target_block)
        if found:
            path = candidate_path
            break
        if len(candidate_path) > len(path):
            path = candidate_path
    return [str(lane.id) for lane in path]


def _route_blocks(map_api, route_roadblock_ids):
    """Route roadblock ids -> [roadblock or roadblock connector] with interior lanes, consecutive repeats merged."""
    from nuplan.common.maps.maps_datatypes import SemanticMapLayer

    blocks = []
    for rid in route_roadblock_ids:
        block = map_api.get_map_object(str(rid), SemanticMapLayer.ROADBLOCK) or map_api.get_map_object(
            str(rid), SemanticMapLayer.ROADBLOCK_CONNECTOR
        )
        if block is None or not block.interior_edges or (blocks and blocks[-1].id == block.id):
            continue
        blocks.append(block)
    return blocks


def roadblock_centroid_goals(
    map_api, route_roadblock_ids, start_x, start_y, start_heading, min_spacing: float, min_ahead_m: float
):
    """(N, 2) goals in nuPlan map coordinates: route roadblock centroids from the ego's (nearest) roadblock on, its own
    only when min_ahead_m ahead, off-polygon ones moved onto a lane baseline, ones closer than min_spacing thinned."""
    from shapely.geometry import Point

    blocks = _route_blocks(map_api, route_roadblock_ids)
    if not blocks:
        return np.zeros((0, 2))
    ego_point = Point(start_x, start_y)
    start_idx = int(np.argmin([block.polygon.distance(ego_point) for block in blocks]))
    heading_dir = np.array([np.cos(start_heading), np.sin(start_heading)])
    goals = []
    for block_idx in range(start_idx, len(blocks)):
        block = blocks[block_idx]
        centroid = block.polygon.centroid
        goal = np.array([centroid.x, centroid.y], dtype=np.float64)
        if not block.polygon.contains(centroid):
            lane_pts = np.concatenate(
                [[[p.x, p.y] for p in lane.baseline_path.discrete_path] for lane in block.interior_edges]
            )
            goal = lane_pts[int(np.argmin(np.hypot(*(lane_pts - goal).T)))].astype(np.float64)
        if block_idx == start_idx and (goal - (start_x, start_y)) @ heading_dir < min_ahead_m:
            continue
        if goals and np.hypot(*(goal - goals[-1])) < min_spacing:
            continue
        goals.append(goal)
    return np.array(goals, dtype=np.float64).reshape(-1, 2)


def extend_route_past_loop_cut(corrected_ids, raw_ids):
    """[str ids]: CaRL's route correction cuts a looping route for its Dijkstra; goals follow the whole route, so the
    logged remainder after the cut is appended again."""
    corrected = [str(rid) for rid in corrected_ids]
    raw = [str(rid) for rid in raw_ids]
    if not corrected or corrected[-1] not in raw:
        return corrected
    return corrected + raw[raw.index(corrected[-1]) + 1 :]


MOVING_PARTNER_TYPES = ("VEHICLE", "PEDESTRIAN", "BICYCLE")  # the only types the training bins turn into agents
STATIC_PARTNER_TYPES = ("TRAFFIC_CONE", "BARRIER", "CZONE_SIGN", "GENERIC_OBJECT")
# lane connectors match by centerline (lanes by polygon): reach every connector whose polygon can touch the box
STATIC_PARTNER_LANE_QUERY_RADIUS_M = 10.0


def lane_polygon_overlaps(lane, box) -> bool:
    try:
        polygon = lane.polygon
    except AssertionError:  # devkit: lane connector without a scaled-width polygon row, nothing to hit
        return False
    return bool(polygon.intersects(box))


def partner_tracked_objects(tracked_objects, map_api, static_on_lane: dict):
    """Objects the shadow env sees: moving agents, and static clutter only where its box overlaps a lane or lane
    connector polygon (not the whole drivable area); static_on_lane caches the test per track token."""
    from nuplan.common.actor_state.state_representation import Point2D
    from nuplan.common.maps.maps_datatypes import SemanticMapLayer

    lane_layers = [SemanticMapLayer.LANE, SemanticMapLayer.LANE_CONNECTOR]
    kept = []
    for obj in tracked_objects:
        type_name = obj.tracked_object_type.name
        if type_name in MOVING_PARTNER_TYPES:
            kept.append(obj)
            continue
        if type_name not in STATIC_PARTNER_TYPES:
            continue
        on_lane = static_on_lane.get(obj.track_token)
        if on_lane is None:
            box = obj.box.geometry
            proximal = map_api.get_proximal_map_objects(
                Point2D(obj.center.x, obj.center.y), STATIC_PARTNER_LANE_QUERY_RADIUS_M, lane_layers
            )
            on_lane = any(lane_polygon_overlaps(lane, box) for layer in lane_layers for lane in proximal[layer])
            static_on_lane[obj.track_token] = on_lane
        if on_lane:
            kept.append(obj)
    return kept
