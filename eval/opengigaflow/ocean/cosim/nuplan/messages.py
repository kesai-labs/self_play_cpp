"""What the nuPlan planner sends to spc_nuplan_server (not in the reference, whose planner did everything in one
process): nuPlan's objects read in nuPlan's own Python (its map API, its tracked objects, its light statuses) and put
into messages for the C++ server (src/cosim/nuplan_server.hpp), which holds the shadow env, the network and the
bicycle commands. The map queries are the reference's (nuplan_bridge.py, CaRL's route correction), unchanged.

lb1_protocol's framing (a 4-byte big-endian length, then UTF-8 JSON), one server per scenario:
  server -> client  {"type": "config"}
  client -> server  {"type": "setup", "settings": SETTINGS, "scenario": SCENARIO}
                    -> {"type": "setup_done", "goal_min_ahead_m": m, "registration_needed": bool}
  client -> server  {"type": "registration", "stop_polygon_centroids": [[x, y], ...], "baseline_points": [[x, y], ...]}
                    -> {"type": "registered"}                                   (only when registration_needed)
  client -> server  {"type": "init", "ego": EGO, "light_connectors": [[id, x, y, heading], ...],
                     "route_connector_ids": [id, ...], "goals": [[x, y], ...], "logged_ego": [[x, y, heading, length,
                     width], ...], "history": [[[token, speed], ...], ...]}
                    -> {"type": "ready"}
  client -> server  {"type": "step", "iteration": i, "ego": EGO, "objects": [OBJECT, ...], "lights": [[id, status], ...]}
                    -> {"type": "command", "accel": a, "steering_rate": r, "action": [long, lat]}
  client -> server  {"type": "finish"} -> {"type": "done"}
  any request       -> {"type": "error", "message": text}, and the server exits
EGO: [x, y, heading, rear-axle speed, rear-axle acceleration, yaw rate, tire steering angle, time_us] (the centre's
pose in nuPlan's map frame); OBJECT: [track token, type name, x, y, heading, vx, vy, speed, length, width, kept].
Every float is Python's, so JSON carries it exactly; the server does the reference's arithmetic on it.
"""

import math

import numpy as np

from opengigaflow.ocean.cosim import nuplan_bridge as nb

# the planner settings the server uses (OpenGigaFlowPlanner's constructor keys; the others stay here)
SERVER_SETTINGS = (
    "city_bin_dir",
    "bin_cache_dir",
    "num_agents",
    "sliding_goal_window",
    "startup_jerk_cap_seconds",
    "startup_accel_jerk_cap_mps3",
    "startup_brake_jerk_cap_mps3",
    "vru_size_pad_m",
    "bicycle_min_speed_mps",
    "bicycle_center_accel_cap",
    "bicycle_center_accel_cap_margin",
    "env_overrides",
    "obs_html_dir",
    "obs_html_max_steps",
    "obs_html_render",
)


def server_settings(
    city_bin_dir,
    bin_cache_dir,
    num_agents,
    sliding_goal_window,
    startup_jerk_cap_seconds,
    startup_accel_jerk_cap_mps3,
    startup_brake_jerk_cap_mps3,
    vru_size_pad_m,
    bicycle_min_speed_mps,
    bicycle_center_accel_cap,
    bicycle_center_accel_cap_margin,
    env_overrides,
    obs_html_dir,
    obs_html_max_steps,
    obs_html_render,
):
    """SETTINGS: the planner's constructor values the server uses, with absolute folders ("" for none)."""
    from pathlib import Path

    settings = {
        "city_bin_dir": str(Path(city_bin_dir).resolve()) if city_bin_dir else "",
        "bin_cache_dir": str(Path(bin_cache_dir).resolve()),
        "num_agents": int(num_agents),
        "sliding_goal_window": bool(sliding_goal_window),
        "startup_jerk_cap_seconds": float(startup_jerk_cap_seconds),
        "startup_accel_jerk_cap_mps3": float(startup_accel_jerk_cap_mps3),
        "startup_brake_jerk_cap_mps3": float(startup_brake_jerk_cap_mps3),
        "vru_size_pad_m": float(vru_size_pad_m),
        "bicycle_min_speed_mps": float(bicycle_min_speed_mps),
        "bicycle_center_accel_cap": bool(bicycle_center_accel_cap),
        "bicycle_center_accel_cap_margin": float(bicycle_center_accel_cap_margin),
        "env_overrides": dict(env_overrides or {}),
        "obs_html_dir": str(Path(obs_html_dir).resolve()) if obs_html_dir else "",
        "obs_html_max_steps": int(obs_html_max_steps),
        "obs_html_render": bool(obs_html_render),
    }
    assert tuple(settings) == SERVER_SETTINGS
    return settings


def ego_state_row(ego_state):
    """EGO: the planner's reads of an EgoState (planner.py _sync, _bicycle_action_trajectory)."""
    dcs = ego_state.dynamic_car_state
    return [
        float(ego_state.center.x),
        float(ego_state.center.y),
        float(ego_state.center.heading),
        float(dcs.rear_axle_velocity_2d.x),
        float(dcs.rear_axle_acceleration_2d.x),
        float(dcs.angular_velocity),
        float(ego_state.tire_steering_angle),
        int(ego_state.time_point.time_us),
    ]


def scenario_setup(scenario, map_api, ego_state):
    """SCENARIO: the city bin's name, the planning step and length, the ego's vehicle."""
    footprint = ego_state.car_footprint
    vehicle = footprint.vehicle_parameters
    return {
        "map_name": str(map_api.map_name).replace(".gpkg", ""),
        "token": str(scenario.token) if scenario is not None else "scenario",
        "database_interval": float(scenario.database_interval),
        "iterations": int(scenario.get_number_of_iterations()),
        "length_m": float(footprint.length),
        "width_m": float(footprint.width),
        "wheel_base_m": float(vehicle.wheel_base),
        "rear_axle_to_center_m": float(vehicle.rear_axle_to_center),
    }


def registration_message(map_api):
    """_city_bin_origin's landmarks of nuPlan's map: the stop polygons' centroids and the baseline paths' vertices."""
    import shapely

    stops = map_api._load_vector_map_layer("stop_polygons").geometry.centroid
    baselines = shapely.get_coordinates(map_api._load_vector_map_layer("baseline_paths").geometry.values)
    return {
        "type": "registration",
        "stop_polygon_centroids": np.stack([stops.x.to_numpy(), stops.y.to_numpy()], axis=1).tolist(),
        "baseline_points": np.asarray(baselines, np.float64).tolist(),
    }


def light_connector_entries(map_api, ex, ey, map_radius):
    """_match_traffic_lights' query: the entry pose of every signalised lane connector within map_radius."""
    from nuplan.common.actor_state.state_representation import Point2D
    from nuplan.common.maps.maps_datatypes import SemanticMapLayer

    objs = map_api.get_proximal_map_objects(Point2D(ex, ey), map_radius, [SemanticMapLayer.LANE_CONNECTOR])
    entries = {}
    for e in objs[SemanticMapLayer.LANE_CONNECTOR]:
        if e.has_traffic_lights():
            p0 = e.baseline_path.discrete_path[0]
            entries[str(e.id)] = (float(p0.x), float(p0.y), float(p0.heading))
    return [[cid, x, y, heading] for cid, (x, y, heading) in entries.items()]


def route_and_goals(initialization, ego_state, goal_spacing, goal_min_ahead_m):
    """_build's route: the lane-graph route through CaRL's corrected route roadblocks (it decides which connector
    shares a stop line) and the goals at the roadblocks' centroids (the mission goal for a degenerate route)."""
    from carl_nuplan.planning.simulation.planner.pdm_planner.utils.route_utils import (
        route_roadblock_correction_v2,
    )

    map_api = initialization.map_api
    ex, ey = float(ego_state.center.x), float(ego_state.center.y)
    heading = float(ego_state.center.heading)
    route_ids = route_roadblock_correction_v2(ego_state, map_api, list(initialization.route_roadblock_ids))
    route_connector_ids = nb.route_lane_ids(map_api, route_ids, ex, ey, heading)
    goals = nb.roadblock_centroid_goals(
        map_api,
        nb.extend_route_past_loop_cut(route_ids, initialization.route_roadblock_ids),
        ex,
        ey,
        heading,
        goal_spacing,
        goal_min_ahead_m,
    )
    if len(goals) == 0:
        goals = np.array([[initialization.mission_goal.x, initialization.mission_goal.y]])
    return [str(cid) for cid in route_connector_ids], np.asarray(goals, np.float64).tolist()


def logged_ego_rows(scenario):
    """logged_ego_boxes in nuPlan's map frame: the human-driven ego per iteration [x, y, heading, length, width]."""
    rows = []
    for i in range(scenario.get_number_of_iterations()):
        state = scenario.get_ego_state_at_iteration(i)
        footprint = state.car_footprint
        rows.append(
            [
                float(state.center.x),
                float(state.center.y),
                float(state.center.heading),
                float(footprint.length),
                float(footprint.width),
            ]
        )
    return rows


def tracked_speed(obj):
    """_advance_partner_stopped_s' speed: math.hypot of the velocity, 0 for an object without one."""
    velocity = getattr(obj, "velocity", None)
    return math.hypot(velocity.x, velocity.y) if velocity is not None else 0.0


def history_rows(history):
    """The history buffer's observations before the current one (the server counts the current one in its step)."""
    return [[[obj.track_token, tracked_speed(obj)] for obj in past.tracked_objects] for past in history.observations[:-1]]


def object_rows(tracked_objects, map_api, static_on_lane):
    """OBJECT rows in the devkit's order; kept: partner_tracked_objects keeps it (static_on_lane caches the lane
    test per track token, as the reference's planner does)."""
    objects = list(tracked_objects)
    kept = {id(obj) for obj in nb.partner_tracked_objects(objects, map_api, static_on_lane)}
    rows = []
    for obj in objects:
        velocity = getattr(obj, "velocity", None)
        rows.append(
            [
                obj.track_token,
                obj.tracked_object_type.name,
                float(obj.center.x),
                float(obj.center.y),
                float(obj.center.heading),
                float(velocity.x) if velocity is not None else 0.0,
                float(velocity.y) if velocity is not None else 0.0,
                tracked_speed(obj),
                float(obj.box.length),
                float(obj.box.width),
                id(obj) in kept,
            ]
        )
    return rows


def light_rows(traffic_light_data):
    return [[str(tl.lane_connector_id), tl.status.name] for tl in traffic_light_data]


def init_message(initialization, scenario, current_input, map_radius, goal_spacing, goal_min_ahead_m, with_logged_ego):
    ego_state = current_input.history.current_state[0]
    ex, ey = float(ego_state.center.x), float(ego_state.center.y)
    route_connector_ids, goals = route_and_goals(initialization, ego_state, goal_spacing, goal_min_ahead_m)
    return {
        "type": "init",
        "ego": ego_state_row(ego_state),
        "light_connectors": light_connector_entries(initialization.map_api, ex, ey, map_radius),
        "route_connector_ids": route_connector_ids,
        "goals": goals,
        "logged_ego": logged_ego_rows(scenario) if with_logged_ego else [],
        "history": history_rows(current_input.history),
    }


def step_message(current_input, map_api, static_on_lane):
    ego_state, detections = current_input.history.current_state
    return {
        "type": "step",
        "iteration": int(current_input.iteration.index),
        "ego": ego_state_row(ego_state),
        "objects": object_rows(detections.tracked_objects, map_api, static_on_lane),
        "lights": light_rows(current_input.traffic_light_data),
    }
