"""The policy as a CARLA leaderboard agent, for both leaderboards the evaluations run. COSIM_LEADERBOARD says which
(the job scripts set it):
  1  Leaderboard 1.0: carla_garage's leaderboard_evaluator_local.py, CARLA 0.9.10.1, Python 3.7
     (scripts/slurm/eval_longest6_v1.sh)
  2  Leaderboard 2.0: CaRL's original_leaderboard leaderboard_evaluator.py, CARLA 0.9.15, Python 3.10
     (scripts/slurm/eval_longest6_v2.sh)

  python <leaderboard_evaluator.py> --routes <routes.xml> --agent eval/cosim/carla_agent.py \
      --agent-config <run>/final_model.safetensors --checkpoint <result.json> --track MAP [...]

The CARLA side of the co-simulation only: per route it starts this repository's C++ policy server spc_cosim_server
(server_link.py; src/cosim/README.md) on the run's model file, sends it the route (the ego, the plan, CARLA's driving
waypoints, its lights and stop signs) and every tick a snapshot (the ego and its nearest actors, the light states),
and applies the controls the server answers. The leaderboards import this file as the agent; it needs CARLA's Python
API, numpy and the standard library only.

Environment variables (the server reads the shadow env's COSIM_* itself, src/cosim/README.md):
  COSIM_LEADERBOARD            required: 1 or 2
  SCENARIO_RUNNER_ROOT         required: the leaderboard's scenario_runner checkout (route scenarios silently fail
                               to load without it)
  COSIM_SERVER_BINARY          required: spc_cosim_server
  COSIM_TELEMETRY              set: CARLA's ground truth for the telemetry's carla_* columns, measured here: on
                               Leaderboard 1.0 the collisions and the ego's lane ("ground_truth"), on 2.0 CaRL's own
                               criteria ("carla_flags"; needs CARL_WORK_DIR, CaRL's checkout)
  COSIM_RECORD_DIR=/dir        every message and reply of a route (server_link.py)
  COSIM_DEBUG_CARLA_VIEW=/dir  a CARLA chase-camera mp4 per route

Not in the reference (eval/README.md): its two agents in one file (their messages: tests/cosim/test_carla_agent.py);
the CARLA readouts are the reference's carla_bridge.py functions, kept as they were.
"""

import math
import os
import re
import sys
from datetime import datetime
from pathlib import Path

import carla
import numpy as np
from leaderboard.autoagents import autonomous_agent
from server_link import (
    PolicyServerLink,  # a sibling module: the leaderboards put the agent's folder on sys.path
)
from srunner.scenariomanager.carla_data_provider import CarlaDataProvider

LEADERBOARD_VARIABLE = "COSIM_LEADERBOARD"
AGENT_CLASSES = {"1": "CosimAgentLeaderboard1", "2": "CosimAgentLeaderboard2"}

CARLA_VIEW_SENSOR_ID = "cosim_chase_cam"
CARLA_VIEW_WIDTH, CARLA_VIEW_HEIGHT, CARLA_VIEW_FOV = 960, 540, 90
# behind and above the ego, within the leaderboards' 3 m MAX_ALLOWED_RADIUS_SENSOR
CARLA_VIEW_TRANSFORM = {"x": -2.0, "y": 0.0, "z": 2.1, "roll": 0.0, "pitch": -15.0, "yaw": 0.0}
MP4_FOURCC = "mp4v"

# carla_bridge.py: the readouts' constants
OFFSET_CALIBRATION_SPACING_M = 10.0
TRIGGER_SAMPLE_SPAN_FRACTION = 0.9  # RunningRedLightTest.get_traffic_light_waypoints: avoids adjacent lanes
TRIGGER_SAMPLE_STEP_M = 1.0
JUNCTION_ADVANCE_STEP_M = 0.5
MAX_JUNCTION_ADVANCE_STEPS = 400  # 200 m: a trigger volume farther from its junction is a map error
NO_LIGHT_ID = -1
NO_PARKING_LANE = -1.0  # Leaderboard 1.0 ground truth: no parking lane near the ego
RED_LIGHT_CHECK_DISTANCE_M = 30.0  # Leaderboard 2.0 ground truth: CaRL RunRedLight's own distance_light default


def get_entry_point():
    agent_class = AGENT_CLASSES.get(os.environ.get(LEADERBOARD_VARIABLE, ""))
    if agent_class is None:
        raise RuntimeError(
            f"{LEADERBOARD_VARIABLE}={os.environ.get(LEADERBOARD_VARIABLE)!r}: set it to 1 (Leaderboard 1.0) or 2 "
            "(Leaderboard 2.0); the job scripts do"
        )
    return agent_class


# ---- CARLA readouts (the reference's carla_bridge.py)


def plan_xyz(plan):
    """[(carla.Transform, RoadOption)] -> [[x, y, z], ...] CARLA-frame positions."""
    return [[t.location.x, t.location.y, t.location.z] for t, _ in plan]


def actor_state_row(actor):
    """shadow_ego ACTOR_STATE of a live CARLA actor (CARLA frame)."""
    tf = actor.get_transform()
    v = actor.get_velocity()
    av = actor.get_angular_velocity()  # deg/s, world frame (CARLA's rotation convention)
    acc = actor.get_acceleration()  # m/s^2, world frame
    return [tf.location.x, tf.location.y, tf.location.z, tf.rotation.yaw, v.x, v.y, v.z, av.z, acc.x, acc.y]


def partner_row(actor):
    """shadow_ego PARTNER_ROW of a live CARLA vehicle or walker."""
    box = actor.bounding_box
    is_walker = 1.0 if "walker" in actor.type_id else 0.0
    is_two_wheeler = 1.0 if actor.attributes.get("number_of_wheels") == "2" else 0.0
    return actor_state_row(actor) + [
        box.location.z,
        box.extent.x,
        box.extent.y,
        box.extent.z,
        is_walker,
        is_two_wheeler,
        actor.id,
    ]


def driving_waypoint_samples(carla_map):
    """[[x, y, z, right_x, right_y], ...] of CARLA's non-junction driving waypoints."""
    rows = []
    for wp in carla_map.generate_waypoints(OFFSET_CALIBRATION_SPACING_M):
        if wp.is_junction or str(wp.lane_type) != "Driving":
            continue
        loc, right = wp.transform.location, wp.transform.get_right_vector()
        rows.append([loc.x, loc.y, loc.z, right.x, right.y])
    return rows


def light_stop_waypoints(light, carla_map):
    """One waypoint per lane the light's trigger volume spans, advanced to the junction entry: the line
    RunningRedLightTest scores (TrafficLight.get_stop_waypoints sits 10-14 m before it in Town01/02)."""
    base_transform = light.get_transform()
    trigger = light.trigger_volume
    lane_waypoints = []
    for x in np.arange(
        -TRIGGER_SAMPLE_SPAN_FRACTION * trigger.extent.x,
        TRIGGER_SAMPLE_SPAN_FRACTION * trigger.extent.x,
        TRIGGER_SAMPLE_STEP_M,
    ):
        wp = carla_map.get_waypoint(base_transform.transform(trigger.location + carla.Location(x=float(x))))
        if wp is None:  # CARLA 0.9.10 finds no waypoint off the road
            continue
        if not lane_waypoints or lane_waypoints[-1].road_id != wp.road_id or lane_waypoints[-1].lane_id != wp.lane_id:
            lane_waypoints.append(wp)
    stop_waypoints = []
    for wp in lane_waypoints:
        for _ in range(MAX_JUNCTION_ADVANCE_STEPS):
            if wp.is_junction:
                break
            ahead = wp.next(JUNCTION_ADVANCE_STEP_M)
            if not ahead or ahead[0].is_junction:
                break
            wp = ahead[0]
        stop_waypoints.append(wp)
    return stop_waypoints


def light_geometry(lights, carla_map, probe_steps_m):
    """CARLA-frame dicts per light {id, x, y, trigger_x, trigger_y, stop_waypoints: [{x, y, yaw_deg, lane_width,
    backward: [[x, y] per probe step behind], forward: [[x, y, yaw_deg] per non-zero step ahead]}]}; the probe steps
    come from the server's config."""
    geometry = []
    for light in lights:
        location = light.get_location()
        trigger = light.get_transform().transform(light.trigger_volume.location)
        stop_waypoints = []
        for wp in light_stop_waypoints(light, carla_map):
            backward, forward = [], []
            for step_m in probe_steps_m:
                probes = [wp] if step_m == 0.0 else wp.previous(step_m)
                backward.append(
                    None if not probes else [probes[0].transform.location.x, probes[0].transform.location.y]
                )
            for step_m in probe_steps_m[1:]:
                probes = wp.next(step_m) or []
                forward.append(
                    None
                    if not probes
                    else [
                        probes[0].transform.location.x,
                        probes[0].transform.location.y,
                        probes[0].transform.rotation.yaw,
                    ]
                )
            stop_waypoints.append(
                {
                    "x": wp.transform.location.x,
                    "y": wp.transform.location.y,
                    "yaw_deg": wp.transform.rotation.yaw,
                    "lane_width": wp.lane_width,
                    "backward": backward,
                    "forward": forward,
                }
            )
        geometry.append(
            {
                "id": light.id,
                "x": location.x,
                "y": location.y,
                "trigger_x": trigger.x,
                "trigger_y": trigger.y,
                "stop_waypoints": stop_waypoints,
            }
        )
    return geometry


def stop_sign_geometry(world, carla_map):
    """CARLA-frame dicts per `traffic.stop` actor on a driving lane {id, center, extent, yaw_deg of the trigger volume,
    lane: [x, y, z, yaw_deg] of the driving-lane waypoint under the centre}."""
    geometry = []
    for actor in world.get_actors().filter("traffic.stop"):
        actor_transform = actor.get_transform()
        trigger = actor.trigger_volume
        center = actor_transform.transform(trigger.location)
        waypoint = carla_map.get_waypoint(center, project_to_road=True, lane_type=carla.LaneType.Driving)
        if waypoint is None:
            continue
        forward = waypoint.transform.get_forward_vector()
        lane_location = waypoint.transform.location
        geometry.append(
            {
                "id": actor.id,
                "center": [center.x, center.y, center.z],
                "extent": [trigger.extent.x, trigger.extent.y, trigger.extent.z],
                "yaw_deg": actor_transform.rotation.yaw,
                "lane": [
                    lane_location.x,
                    lane_location.y,
                    lane_location.z,
                    math.degrees(math.atan2(forward.y, forward.x)),
                ],
            }
        )
    return geometry


class Mp4Writer:
    """Streams RGB uint8 frames to an mp4 via OpenCV."""

    def __init__(self, out_path, fps):
        self.out_path = str(out_path)
        self.fps = float(fps)
        self.writer = None

    def append_data(self, frame):
        import cv2

        frame = np.ascontiguousarray(frame)
        if self.writer is None:
            height, width = frame.shape[:2]
            self.writer = cv2.VideoWriter(self.out_path, cv2.VideoWriter_fourcc(*MP4_FOURCC), self.fps, (width, height))
            if not self.writer.isOpened():
                raise RuntimeError(f"Mp4Writer({self.out_path}): OpenCV could not open the video writer")
        self.writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))

    def close(self):
        if self.writer is not None:
            self.writer.release()
            self.writer = None


# ---- the agent


class CosimAgent(autonomous_agent.AutonomousAgent):
    """What both leaderboards' agents do; the subclasses add their leaderboard's telemetry ground truth."""

    log_prefix = "[carla_agent]"

    def setup(self, path_to_conf_file, route_index=None):
        if "SCENARIO_RUNNER_ROOT" not in os.environ:
            raise RuntimeError(
                "SCENARIO_RUNNER_ROOT is not set: export the leaderboard's scenario_runner checkout "
                "(without it route scenarios silently fail to load)"
            )
        self.track = autonomous_agent.Track.MAP
        tag = re.sub(r"[^\w.-]", "_", str(route_index)) if route_index else "route"
        # CaRL's route_index is the routes file's stem for the whole evaluator process: the time tells routes apart
        self.route_tag = f"{tag}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"  # noqa: DTZ005  (local time, as before)
        self.debug_carla_view_dir = os.environ.get("COSIM_DEBUG_CARLA_VIEW", None)
        self.telemetry = bool(os.environ.get("COSIM_TELEMETRY"))
        self.server = PolicyServerLink(str(Path(path_to_conf_file).resolve()), self.route_tag, self.log_prefix)
        self.partner_slots = int(self.server.config["partner_slots"])
        self.partner_max_abs_dz_m = float(self.server.config["partner_max_abs_dz_m"])
        self.light_probe_steps_m = [float(v) for v in self.server.config["light_probe_steps_m"]]
        # no dense plan reset here: Leaderboard 2.0 calls set_global_plan before setup (1.0 after)
        self.initialized = False
        self.carla_view_writer = None
        self._reset_ground_truth()

    def sensors(self):
        if not self.debug_carla_view_dir:
            return []
        return [
            {
                "type": "sensor.camera.rgb",
                "id": CARLA_VIEW_SENSOR_ID,
                "width": CARLA_VIEW_WIDTH,
                "height": CARLA_VIEW_HEIGHT,
                "fov": CARLA_VIEW_FOV,
                **CARLA_VIEW_TRANSFORM,
            }
        ]

    def set_global_plan(self, global_plan_gps, global_plan_world_coord):
        """The base classes keep target points (Leaderboard 1.0 only those, every 50 m; 2.0 the dense route too); the
        dense 1 m route gives the goals their direction. Leaderboard 1.0 calls this after setup, 2.0 before."""
        super().set_global_plan(global_plan_gps, global_plan_world_coord)
        self.dense_global_plan_world_coord = global_plan_world_coord

    def _init_on_first_step(self):
        """Deferred init: the ego and world only exist once the route runs."""
        self.vehicle = CarlaDataProvider.get_hero_actor()
        self.world = self.vehicle.get_world()
        self._prepare_world()
        self.cmap = self.world.get_map()
        town = CarlaDataProvider.get_map().name.split("/")[-1]
        self.tick_dt = float(self.world.get_settings().fixed_delta_seconds)  # 0.05 @ 20 Hz
        self.lights = list(self.world.get_actors().filter("traffic.traffic_light"))
        body = self.vehicle.bounding_box
        route = {
            "town": town,
            "tick_dt": self.tick_dt,
            "ego": {
                "extent": [body.extent.x, body.extent.y, body.extent.z],
                "box_z": body.location.z,
                "blueprint": self.vehicle.type_id,
                "state": actor_state_row(self.vehicle),
            },
            "sparse_plan": plan_xyz(self._global_plan_world_coord),
            "dense_plan": plan_xyz(self.dense_global_plan_world_coord),
            "driving_waypoints": driving_waypoint_samples(self.cmap),
            "lights": light_geometry(self.lights, self.cmap, self.light_probe_steps_m),
            "stop_signs": stop_sign_geometry(self.world, self.cmap),
        }
        route.update(self._route_ground_truth())
        reply = self.server.request({"type": "init", "route": route})
        if reply.get("type") != "ready":
            raise RuntimeError(f"{self.server.name} did not become ready: {reply!r}")
        if self.debug_carla_view_dir:
            Path(self.debug_carla_view_dir).mkdir(parents=True, exist_ok=True)
            out = str(Path(self.debug_carla_view_dir) / f"{self.route_tag}.mp4")
            self.carla_view_writer = Mp4Writer(out, fps=round(1.0 / self.tick_dt))
        if self.telemetry:
            self._start_ground_truth()
        print(
            "{} town={} tick_dt={:.3f} lights={} stop_signs={} target_points={} dense={}".format(
                self.log_prefix, town, self.tick_dt, len(self.lights), len(route["stop_signs"]),
                len(route["sparse_plan"]), len(route["dense_plan"]),
            ),
            flush=True,
        )
        self.initialized = True

    def _nearby_actors(self):
        ego_loc = self.vehicle.get_location()
        candidates = []
        for a in self.world.get_actors():
            if a.id == self.vehicle.id or not ("vehicle" in a.type_id or "walker.pedestrian" in a.type_id):
                continue
            loc = a.get_location()
            # scenario_runner parks pending scenario actors 50-500 m underground at the ego's own waypoint
            if abs(loc.z - ego_loc.z) > self.partner_max_abs_dz_m:
                continue
            candidates.append((loc.distance(ego_loc), a))
        candidates.sort(key=lambda item: item[0])
        return [a for _, a in candidates[: self.partner_slots]]

    def _snapshot(self):
        ego_light = self.vehicle.get_traffic_light()
        return {
            "ego": actor_state_row(self.vehicle),
            "ego_gear": self.vehicle.get_control().gear,
            "partners": [partner_row(a) for a in self._nearby_actors()],
            "light_states": [[lt.id, lt.get_state().name] for lt in self.lights],
            "light_timers": [[lt.id, lt.get_elapsed_time(), lt.get_yellow_time()] for lt in self.lights],
            "ego_light_id": NO_LIGHT_ID if ego_light is None else ego_light.id,
        }

    def run_step(self, input_data, timestamp, sensors=None):
        if not self.initialized:
            self._init_on_first_step()
            return carla.VehicleControl(steer=0.0, throttle=0.0, brake=1.0)
        if CARLA_VIEW_SENSOR_ID in input_data:
            _, bgra = input_data[CARLA_VIEW_SENSOR_ID]  # (H, W, 4) uint8, the leaderboards' CallBack format
            self.carla_view_writer.append_data(bgra[:, :, [2, 1, 0]])
        message = {"type": "tick", "snapshot": self._snapshot()}
        message.update(self._tick_ground_truth())
        steer, throttle, brake = self.server.request(message)["control"]  # shadow env <- CARLA, policy, one dt
        return carla.VehicleControl(steer=steer, throttle=throttle, brake=brake)

    def destroy(self, results=None):
        if not hasattr(self, "server"):
            return
        if self.initialized:
            reply = self.server.request({"type": "finish"})
            if reply.get("type") != "done":
                print(f"{self.log_prefix} unexpected finish reply {reply!r}", flush=True)
        self.server.close()
        if self.carla_view_writer is not None:
            self.carla_view_writer.close()
            print(f"{self.log_prefix} wrote CARLA chase-cam video for route {self.route_tag}", flush=True)
        self._stop_ground_truth()
        self.initialized = False

    # ---- what differs between the leaderboards: the subclasses'

    def _reset_ground_truth(self):
        raise NotImplementedError

    def _prepare_world(self):
        pass

    def _route_ground_truth(self):
        return {}

    def _start_ground_truth(self):
        raise NotImplementedError

    def _tick_ground_truth(self):
        raise NotImplementedError

    def _stop_ground_truth(self):
        raise NotImplementedError


class CosimAgentLeaderboard1(CosimAgent):
    """Leaderboard 1.0 (carla_garage, CARLA 0.9.10.1): the telemetry's ground truth is the server's own criteria
    (src/cosim/cosim_ground_truth.hpp) on what the agent measures: the collisions of a collision sensor and the
    ego's lane situation."""

    log_prefix = "[carla_agent_lb1]"

    def _reset_ground_truth(self):
        self._collision_sensor = None
        self._collision_events = []

    def _prepare_world(self):
        if not self.sensors():  # no camera anywhere: skip the server's spectator rendering
            settings = self.world.get_settings()
            settings.no_rendering_mode = True
            self.world.apply_settings(settings)

    def _route_ground_truth(self):
        return {"ground_truth": self.telemetry}

    def _start_ground_truth(self):
        blueprint = self.world.get_blueprint_library().find("sensor.other.collision")
        self._collision_sensor = self.world.spawn_actor(blueprint, carla.Transform(), attach_to=self.vehicle)
        self._collision_sensor.listen(self._on_collision)

    def _on_collision(self, event):
        self._collision_events.append(event.other_actor.type_id)

    def _tick_ground_truth(self):
        return {"ground_truth": self._ground_truth_observation() if self.telemetry else None}

    def _ground_truth_observation(self):
        """The server's ground-truth input of a tick: the collisions since the last tick and the ego's lane
        situation."""
        collisions, self._collision_events = self._collision_events, []
        location = self.vehicle.get_location()
        driving = self.cmap.get_waypoint(location, project_to_road=True, lane_type=carla.LaneType.Driving)
        parking = self.cmap.get_waypoint(location, project_to_road=True, lane_type=carla.LaneType.Parking)
        parking_distance = NO_PARKING_LANE if parking is None else location.distance(parking.transform.location)
        return {
            "collision": collisions,
            "lane": [
                location.distance(driving.transform.location),
                driving.lane_width,
                parking_distance,
                0.0 if parking is None else parking.lane_width,
                driving.transform.rotation.yaw,
                1.0 if driving.is_junction else 0.0,
            ],
        }

    def _stop_ground_truth(self):
        if self._collision_sensor is not None:
            self._collision_sensor.stop()
            self._collision_sensor.destroy()
            self._collision_sensor = None


class CosimAgentLeaderboard2(CosimAgent):
    """Leaderboard 2.0 (CaRL's original_leaderboard, CARLA 0.9.15): the telemetry's ground truth is CaRL's own
    criteria (CARL_WORK_DIR/team_code) on CARLA's actors, sent as flags per tick."""

    log_prefix = "[carla_agent_lb2]"

    def _reset_ground_truth(self):
        self._carla_collision = None  # set by _start_ground_truth
        self._carla_stop_sign = None

    def _start_ground_truth(self):
        """CaRL's criteria as CARLA ground truth for the carla_* telemetry columns; the red light reuses their
        stop-line geometry in _poll_carla_red_light."""
        if "CARL_WORK_DIR" not in os.environ:
            raise RuntimeError(
                "CARL_WORK_DIR is not set; required to import CaRL's reward.criteria detectors for COSIM_TELEMETRY"
            )
        team_code_dir = str(Path(os.environ["CARL_WORK_DIR"]) / "team_code")
        if team_code_dir not in sys.path:
            sys.path.insert(0, team_code_dir)
        from birds_eye_view.traffic_light import _get_traffic_light_waypoints
        from reward.criteria.collision import Collision
        from reward.criteria.outside_route_lanes import OutsideRouteLanesTest
        from reward.criteria.run_stop_sign2 import RunStopSign2

        self._carla_collision = Collision(self.vehicle, self.world)
        self._carla_collision_pending = False
        self._carla_offroad_test = OutsideRouteLanesTest(self.vehicle, self.cmap)
        self._carla_stop_sign = RunStopSign2(self.world, self.cmap)  # the training-side definition, on CARLA's actors
        self._ran_stop_sign_pending = False
        self._red_light_geometry = {}
        for lt in self.lights:
            tv_loc, stopline_wps, _stopline_vertices, long_line, _junction_paths = _get_traffic_light_waypoints(
                lt, self.cmap
            )
            self._red_light_geometry[lt.id] = (tv_loc, list(zip(stopline_wps, long_line)))
        self._last_red_light_id = None
        self._ran_red_light_pending = False

    def _tick_ground_truth(self):
        flags = None
        if self._carla_collision is not None:
            self._poll_carla_collision()
            self._poll_carla_red_light()  # filters single-tick get_traffic_light() noise
            self._poll_carla_stop_sign()
            flags = self._carla_infractions()
        return {"ground_truth": None, "carla_flags": flags}

    def _poll_carla_collision(self):
        elapsed = self.world.get_snapshot().timestamp.elapsed_seconds
        if self._carla_collision.tick(self.vehicle, elapsed) is not None:
            self._carla_collision_pending = True

    def _poll_carla_red_light(self):
        """RunRedLight's rear-bumper crossing of a red light's stop line."""
        import shapely.geometry

        ev_tra = self.vehicle.get_transform()
        ev_dir = ev_tra.get_forward_vector()
        ev_extent = self.vehicle.bounding_box.extent.x
        tail_close = ev_tra.transform(carla.Location(x=-0.8 * ev_extent))
        tail_far = ev_tra.transform(carla.Location(x=-ev_extent - 1.0))
        tail_line = shapely.geometry.LineString([(tail_close.x, tail_close.y), (tail_far.x, tail_far.y)])
        speed = self.vehicle.get_velocity().length()
        if speed <= 0.001:
            return
        for lt in self.lights:
            if lt.get_state() != carla.TrafficLightState.Red or lt.id == self._last_red_light_id:
                continue
            tv_loc, crossings = self._red_light_geometry[lt.id]
            if tv_loc.distance(ev_tra.location) > RED_LIGHT_CHECK_DISTANCE_M:
                continue
            for wp, (stop_left, stop_right) in crossings:
                wp_dir = wp.transform.get_forward_vector()
                if ev_dir.x * wp_dir.x + ev_dir.y * wp_dir.y + ev_dir.z * wp_dir.z <= 0:
                    continue  # this light's stop line doesn't face our lane
                stop_line = shapely.geometry.LineString([(stop_left.x, stop_left.y), (stop_right.x, stop_right.y)])
                if not tail_line.intersection(stop_line).is_empty:
                    self._last_red_light_id = lt.id
                    self._ran_red_light_pending = True
                    return

    def _poll_carla_stop_sign(self):
        """'Ran a stop sign' (RunStopSign2: the centre crossed the trigger volume's line without a standstill inside
        the volume first)."""
        info = self._carla_stop_sign.tick(self.vehicle)
        if info is not None and info["event"] == "run":
            self._ran_stop_sign_pending = True

    def _carla_infractions(self):
        """{'collision', 'offroad', 'red_light', 'stop_sign'} flags of the CARLA ego since the last call."""
        collision, self._carla_collision_pending = self._carla_collision_pending, False
        red_light, self._ran_red_light_pending = self._ran_red_light_pending, False
        stop_sign, self._ran_stop_sign_pending = self._ran_stop_sign_pending, False
        self._carla_offroad_test.update()
        offroad = self._carla_offroad_test.outside_lane_active or self._carla_offroad_test.wrong_lane_active
        return {
            "collision": float(collision),
            "offroad": float(offroad),
            "red_light": float(red_light),
            "stop_sign": float(stop_sign),
        }

    def _stop_ground_truth(self):
        if self._carla_collision is not None:
            self._carla_collision.clean()  # stop+destroy the spawned collision sensor actor
