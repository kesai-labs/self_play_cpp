"""The nuPlan planner: a run of this repository's trainer drives nuPlan's closed-loop simulation through
spc_nuplan_server (src/cosim/README.md, section "nuPlan").

nuplan-devkit builds this class from Hydra (nuplan_config/: planner=opengigaflow_planner, target
nuplan_planner.OpenGigaFlowPlanner with this folder on PYTHONPATH) and calls it with its own Python objects, so the
class is Python: in its first planning call it starts one spc_nuplan_server per scenario (NUPLAN_SERVER_BINARY,
through server_link.py), reads nuPlan's map once (CaRL's route correction, the route's lanes, the roadblock goals,
the signalised connectors, the logged ego) and every call the ego, the tracked objects (static clutter only on lanes)
and the light statuses, and turns the server's command into CaRL's ActionTrajectory for nuPlan's kinematic bicycle
model behind CaRL's one_stage_controller. The server holds everything else: the shadow env on the city bin, the run's
network on the CPU, the bicycle commands and their tracking guard, the replay pages' capture. No torch and no
simulator binding in nuPlan's processes.

The settings are the reference planner's (nuplan_config/planner/opengigaflow_planner.yaml); spc_nuplan_server checks
them once per process (--check-settings) when the first planner is built, with the reference's messages.
checkpoint_path is the run's model file (final_model.safetensors). NUPLAN_RECORD_DIR=<dir> records every message and
reply of a scenario.

The messages (server_link.py's framing, one server per scenario):
  server -> client  {"type": "config"}
  client -> server  {"type": "setup", "settings": SETTINGS, "scenario": SCENARIO}
                    -> {"type": "setup_done", "goal_min_ahead_m": m, "registration_needed": bool}
  client -> server  {"type": "registration", "stop_polygon_centroids": [[x, y], ...], "baseline_points": [[x, y], ...]}
                    -> {"type": "registered"}                                   (only when registration_needed)
  client -> server  {"type": "init", "ego": EGO, "light_connectors": [[id, x, y, heading], ...],
                     "route_connector_ids": [id, ...], "goals": [[x, y], ...], "logged_ego": [[x, y, heading, length,
                     width], ...], "history": [[[token, speed], ...], ...]}
                    -> {"type": "ready"}
  client -> server  {"type": "step", "iteration": i, "ego": EGO, "objects": [OBJECT, ...],
                     "lights": [[id, status], ...]}
                    -> {"type": "command", "accel": a, "steering_rate": r, "action": [long, lat]}
  client -> server  {"type": "finish"} -> {"type": "done"}
  any request       -> {"type": "error", "message": text}, and the server exits
EGO: [x, y, heading, rear-axle speed, rear-axle acceleration, yaw rate, tire steering angle, time_us] (the centre's
pose in nuPlan's map frame); OBJECT: [track token, type name, x, y, heading, vx, vy, speed, length, width, kept].
Every float is Python's, so JSON carries it exactly; the server does the reference's arithmetic on it.

Not in the reference (eval/README.md), whose planner did everything in one process: its planner class, the messages
to the server, and the part of its nuplan_bridge.py that needs nuPlan's Python map API (unchanged), in one module.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
from pathlib import Path

import numpy as np
from carl_nuplan.planning.simulation.trajectory.action_trajectory import (
    ActionTrajectory,
)
from nuplan.planning.scenario_builder.abstract_scenario import AbstractScenario
from nuplan.planning.simulation.observation.observation_type import (
    DetectionsTracks,
    Observation,
)
from nuplan.planning.simulation.planner.abstract_planner import (
    AbstractPlanner,
    PlannerInitialization,
    PlannerInput,
)
from nuplan.planning.simulation.trajectory.abstract_trajectory import AbstractTrajectory
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
from server_link import (  # a sibling module (this folder is on PYTHONPATH)
    SERVER_ENV_DROPPED,
    PolicyServerLink,
)

SERVER_BINARY_VARIABLE = "NUPLAN_SERVER_BINARY"
RECORD_DIR_VARIABLE = "NUPLAN_RECORD_DIR"
LOG_EXCLUDED_STATE = ("_link",)  # the scenario's server, never pickled into the simulation log
_checked_settings = set()  # settings already checked by the server in this process (one planner per scenario)


def check_settings(settings):
    """spc_nuplan_server --check-settings: the reference planner's constructor checks, before any scenario runs."""
    key = json.dumps(settings, sort_keys=True)
    if key in _checked_settings:
        return
    binary = os.environ.get(SERVER_BINARY_VARIABLE, "")
    if not binary or not Path(binary).is_file():
        raise FileNotFoundError(
            f"{SERVER_BINARY_VARIABLE}={binary!r} names no program (spc_nuplan_server; the job scripts set it)"
        )
    env = {k: v for k, v in os.environ.items() if k not in SERVER_ENV_DROPPED}
    checked = subprocess.run(
        [str(Path(binary).resolve()), "--check-settings", key], env=env, capture_output=True, text=True, check=False
    )
    if checked.returncode != 0:
        raise ValueError((checked.stderr or checked.stdout).strip())
    _checked_settings.add(key)


class OpenGigaFlowPlanner(AbstractPlanner):
    """nuPlan planner driven by a run's policy in spc_nuplan_server; the ego plant is nuPlan's KinematicBicycleModel
    behind CaRL's one_stage_controller."""

    requires_scenario: bool = True

    def __init__(
        self,
        checkpoint_path: str,
        bin_cache_dir: str,
        city_bin_dir: str | None = None,
        scenario: AbstractScenario | None = None,
        device: str = "cpu",
        map_radius: float = 400.0,
        goal_spacing: float = 20.0,
        num_agents: int = 64,
        horizon_seconds: float = 8.0,
        sliding_goal_window: bool = True,
        startup_jerk_cap_seconds: float = 1.5,
        startup_accel_jerk_cap_mps3: float = 2.0,
        startup_brake_jerk_cap_mps3: float = 2.0,
        vru_size_pad_m: float = 0.8,
        bicycle_min_speed_mps: float = 0.0,
        bicycle_center_accel_cap: bool = True,
        bicycle_center_accel_cap_margin: float = 0.95,
        env_overrides: dict | None = None,
        obs_html_dir: str | None = None,
        obs_html_max_steps: int = 800,
        obs_html_render: bool = True,
    ):
        if device != "cpu":
            raise ValueError(f"device={device!r}: spc_nuplan_server runs the policy on the CPU")
        self._checkpoint_path = str(checkpoint_path)
        self._scenario = scenario
        self._map_radius = float(map_radius)
        self._goal_spacing = float(goal_spacing)
        self._horizon_seconds = float(horizon_seconds)
        self._settings = server_settings(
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
        )
        check_settings(self._settings)
        self._initialization: PlannerInitialization | None = None
        self._link: PolicyServerLink | None = None
        self._static_on_lane = {}  # static object track_token -> its box overlaps a lane polygon
        self._sampling: TrajectorySampling | None = None

    def initialize(self, initialization: PlannerInitialization) -> None:
        self._initialization = initialization

    def name(self) -> str:
        return self.__class__.__name__

    def observation_type(self) -> type[Observation]:
        return DetectionsTracks  # type: ignore

    def generate_planner_report(self, clear_stats: bool = True):
        # runners stay referenced until the whole process exits: end the scenario's server now
        report = super().generate_planner_report(clear_stats)
        self._close()
        return report

    def __getstate__(self):
        state = dict(self.__dict__)
        for name in LOG_EXCLUDED_STATE:
            state[name] = None
        return state

    def _request(self, message, expected_type):
        reply = self._link.request(message)
        if reply.get("type") == "error":
            raise RuntimeError(f"{self._link.name}: {reply.get('message')}")
        if reply.get("type") != expected_type:
            raise RuntimeError(f"{self._link.name}: expected {expected_type!r}, got {reply!r}")
        return reply

    def _start(self, current_input: PlannerInput) -> None:
        """The reference's _build: the server takes the scenario, then what nuPlan's map says about it."""
        ego_state = current_input.history.current_state[0]
        map_api = self._initialization.map_api
        scenario = scenario_setup(self._scenario, map_api, ego_state)
        self._link = PolicyServerLink(
            self._checkpoint_path,
            scenario["token"],
            "[opengigaflow_planner]",
            binary_variable=SERVER_BINARY_VARIABLE,
            tag_option="--scenario-tag",
            record_dir_variable=RECORD_DIR_VARIABLE,
        )
        setup = self._request({"type": "setup", "settings": self._settings, "scenario": scenario}, "setup_done")
        if setup["registration_needed"]:
            self._request(registration_message(map_api), "registered")
        init = init_message(
            self._initialization,
            self._scenario,
            current_input,
            self._map_radius,
            self._goal_spacing,
            float(setup["goal_min_ahead_m"]),
            with_logged_ego=bool(self._settings["obs_html_dir"]),
        )
        self._request(init, "ready")
        dt_s = scenario["database_interval"]
        self._sampling = TrajectorySampling(num_poses=round(self._horizon_seconds / dt_s), interval_length=dt_s)

    def _close(self) -> None:
        if self._link is None:
            return
        link, self._link = self._link, None
        try:
            link.request({"type": "finish"})
        finally:
            link.close()

    def _abort(self) -> None:
        """A failed call ends the scenario's server at once: nuPlan keeps a failed runner referenced for the rest of the
        worker's life, so its link would hold the server (and its city map) that long. Closing the socket ends it."""
        if self._link is not None:
            link, self._link = self._link, None
            link.close()

    def compute_planner_trajectory(self, current_input: PlannerInput) -> AbstractTrajectory:
        ego_state = current_input.history.current_state[0]
        try:
            if self._link is None:
                self._start(current_input)
            reply = self._request(
                step_message(current_input, self._initialization.map_api, self._static_on_lane), "command"
            )
        except BaseException:
            self._abort()
            raise
        return ActionTrajectory(
            float(reply["accel"]),
            float(reply["steering_rate"]),
            ego_state,
            raw_action=[float(a) for a in reply["action"]],
            trajectory_sampling=self._sampling,
        )


# ---- the messages to spc_nuplan_server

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
    route_connector_ids = route_lane_ids(map_api, route_ids, ex, ey, heading)
    goals = roadblock_centroid_goals(
        map_api,
        extend_route_past_loop_cut(route_ids, initialization.route_roadblock_ids),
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
    return [
        [[obj.track_token, tracked_speed(obj)] for obj in past.tracked_objects] for past in history.observations[:-1]
    ]


def object_rows(tracked_objects, map_api, static_on_lane):
    """OBJECT rows in the devkit's order; kept: partner_tracked_objects keeps it (static_on_lane caches the lane
    test per track token, as the reference's planner does)."""
    objects = list(tracked_objects)
    kept = {id(obj) for obj in partner_tracked_objects(objects, map_api, static_on_lane)}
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


# ---- nuPlan's map: the route, the goals, the static objects on lanes (the reference's nuplan_bridge.py)

ROUTE_SEARCH_DEPTH_BLOCKS = 30  # PDM's Dijkstra window over route roadblocks


def route_lane_ids(map_api, route_roadblock_ids, start_x: float, start_y: float, start_heading: float):
    """[lane ids] of the PDM-style lane-graph route: Dijkstra from the on-route lane under the ego with the smallest
    heading error (never a crossing lane of the same junction) to the last route roadblock."""
    from carl_nuplan.planning.simulation.planner.pdm_planner.utils.graph_search.dijkstra import (
        Dijkstra,
    )
    from nuplan.common.actor_state.state_representation import Point2D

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
