"""A stand-in for CARLA, the three leaderboards, CaRL's criteria and OpenCV, to drive a CARLA agent without CARLA:
eval/cosim/carla_agent.py in tests/cosim/test_carla_agent.py. The two agents it replaced, driven here by
tools/export_carla_agent_goldens.py (removed 2026-11-25; git history), wrote the expected messages
(tests/golden/cosim/carla_agent_messages.json; test_carla_agent.py rewrites them in the golden update mode).

The world: a straight road along x (road 7, the junction road 8 from x = 100 to 130, road 9), lane 1 driving +x at
y = 1.75 and lane -1 driving -x at y = -1.75, a parking lane beside lane 1 from x = 90 to 100, a shoulder; three
traffic lights (one trigger volume across both lanes before the junction, one inside it, one far away), two stop
signs (one on the road, one off it), the ego driving lane 1 through the junction, seven vehicles and walkers (one
parked underground, as scenario_runner parks pending actors) and six static props with the sizes CARLA 0.9.15 has
for them (a food cart on lane 1 that reaches into the parking lane; a construction site's sign trailer, turned by 60
degrees and its box set off from its origin, reaching into lane -1; dirt on lane 1; a parked car's mesh at the
leaderboard's scale 0.9 in the parking lane; a cone underground; a prop with an empty box). A prop's bounding box is
reported as CARLA 0.9.15 reports it, which is not the prop's box once it is turned (Actor.bounding_box). Every tick moves the actors and steps the lights.
Leaderboard 2.0's CarlaDataProvider has CaRL's record of the vehicles with an open door, empty unless drive() is
given doors; Leaderboard 1.0's has none. drive() runs an agent module the way its leaderboard does (Leaderboard 1.0:
the constructor calls setup, then the route's plan; 2.0: the plan before setup) for the first step and `ticks` more,
then destroys it, and returns a JSON-able record: the link's arguments, every request with its reply, what each step
returned, and what the agent did to the world (settings, spawned sensors, CaRL detectors, the video).

Leaderboard 2.1 (drive(..., 2.1)) runs on World10, the same road as CARLA 1.0 has it: its Lincoln and its props, no
traffic.stop (the signs' actors are traffic.unknown) but the signs in the map's file, doors that can be asked for, and no
scenario_runner. Its constructor and plan are Leaderboard 2.0's; its setup gets the checkpoint alone, and its base class
does not keep the dense plan.
"""

import contextlib
import fnmatch
import importlib.util
import json
import math
import os
import sys
import types
from datetime import datetime
from enum import Enum
from pathlib import Path

import numpy as np

ROAD_END_X = 300.0
JUNCTION_X = (100.0, 130.0)
LANE_Y = {1: 1.75, -1: -1.75, 2: 5.0, 3: -4.5}  # driving +x, driving -x, parking, shoulder
LANE_WIDTH = {1: 3.5, -1: 3.5, 2: 2.5, 3: 1.0}
PARKING_X = (90.0, 100.0)  # beside the ego for its first ticks
PARKED_CAR_MESH = "/Game/Carla/Static/Car/4Wheeled/ParkedVehicles/FordCrown/SM_FordCrown_parked.SM_FordCrown_parked"
TICK_DT = 0.05
CHECKPOINT = "/runs/example/final_model.safetensors"
SERVER_CONFIG = {
    "type": "config", "partner_slots": 3, "partner_max_abs_dz_m": 10.0, "light_probe_steps_m": [0.0, 2.0, 5.0]
}
FIXED_NOW = datetime(2026, 11, 24, 17, 30, 15, 123456)  # noqa: DTZ001  (the agents take local time)
CAMERA_ID = "<camera>"  # sensor ids are the agent's own names: the record writes this for any camera's


# ---- carla


class Location:
    def __init__(self, x=0.0, y=0.0, z=0.0):
        self.x, self.y, self.z = float(x), float(y), float(z)

    def __add__(self, other):
        return Location(self.x + other.x, self.y + other.y, self.z + other.z)

    def distance(self, other):
        return math.sqrt((self.x - other.x) ** 2 + (self.y - other.y) ** 2 + (self.z - other.z) ** 2)


class Vector3D(Location):
    def length(self):
        return math.sqrt(self.x**2 + self.y**2 + self.z**2)


class Rotation:
    def __init__(self, pitch=0.0, yaw=0.0, roll=0.0):
        self.pitch, self.yaw, self.roll = float(pitch), float(yaw), float(roll)


class Transform:
    def __init__(self, location=None, rotation=None):
        self.location = location if location is not None else Location()
        self.rotation = rotation if rotation is not None else Rotation()

    def transform(self, local):
        """As CARLA's: the point given is changed in place (a bounding box's location with it, which is a reference
        into the box) and a copy of it returned."""
        yaw = math.radians(self.rotation.yaw)
        cos, sin = math.cos(yaw), math.sin(yaw)
        local.x, local.y, local.z = (
            self.location.x + cos * local.x - sin * local.y,
            self.location.y + sin * local.x + cos * local.y,
            self.location.z + local.z,
        )
        return Location(local.x, local.y, local.z)

    def get_forward_vector(self):
        yaw, pitch = math.radians(self.rotation.yaw), math.radians(self.rotation.pitch)
        return Vector3D(math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw), math.sin(pitch))

    def get_right_vector(self):
        yaw = math.radians(self.rotation.yaw)
        return Vector3D(-math.sin(yaw), math.cos(yaw), 0.0)


class LaneTypeValue:
    def __init__(self, name):
        self.name = name

    def __str__(self):
        return self.name


class LaneType:
    Driving = LaneTypeValue("Driving")
    Parking = LaneTypeValue("Parking")
    Shoulder = LaneTypeValue("Shoulder")


class TrafficLightState(Enum):
    Red = 0
    Yellow = 1
    Green = 2


class VehicleDoor(Enum):  # CARLA 0.9.13 and later
    FL = 0
    FR = 1
    RL = 2
    RR = 3
    All = 6


class VehicleControl:
    def __init__(self, steer=0.0, throttle=0.0, brake=0.0, reverse=False):
        self.steer, self.throttle, self.brake, self.reverse = steer, throttle, brake, reverse


class Waypoint:
    def __init__(self, x, lane_id, lane_type=LaneType.Driving):
        self.lane_id = lane_id
        self.lane_type = lane_type
        self.lane_width = LANE_WIDTH[lane_id]
        yaw = 180.0 if lane_id == -1 else 0.0
        self.transform = Transform(Location(x, LANE_Y[lane_id], 0.0), Rotation(yaw=yaw))
        self.is_junction = lane_type is LaneType.Driving and JUNCTION_X[0] <= x <= JUNCTION_X[1]
        self.road_id = 7 if x < JUNCTION_X[0] else 8 if x <= JUNCTION_X[1] else 9
        self.s = x

    def _moved(self, distance_m):
        x = self.transform.location.x + (-distance_m if self.lane_id == -1 else distance_m)
        if not 0.0 <= x <= ROAD_END_X:
            return []
        return [Waypoint(round(x, 6), self.lane_id, self.lane_type)]

    def next(self, distance_m):
        return self._moved(distance_m)

    def previous(self, distance_m):
        return self._moved(-distance_m)


class Map:
    name = "Carla/Maps/Town01"

    def generate_waypoints(self, spacing_m):
        waypoints = []
        for x in np.arange(0.0, ROAD_END_X, spacing_m):
            waypoints += [Waypoint(float(x), 1), Waypoint(float(x), -1)]
            if x % 50.0 == 0.0:
                waypoints.append(Waypoint(float(x), 3, LaneType.Shoulder))
        return waypoints

    def get_waypoint(self, location, project_to_road=True, lane_type=LaneType.Driving):
        x = min(max(location.x, 0.0), ROAD_END_X)
        if abs(location.y) > 40.0:  # nothing near: CARLA 0.9.10 answers None
            return None
        if str(lane_type) == "Parking":
            if not PARKING_X[0] <= x <= PARKING_X[1]:
                return None
            if not project_to_road and abs(location.y - LANE_Y[2]) > 0.5 * LANE_WIDTH[2]:
                return None  # only a point on the parking lane itself has a waypoint
            return Waypoint(x, 2, LaneType.Parking)
        lane_id = 1 if location.y >= 0.0 else -1
        if not project_to_road:  # only a point on the lane itself has a waypoint
            on_road = 0.0 <= location.x <= ROAD_END_X
            if not on_road or abs(location.y - LANE_Y[lane_id]) > 0.5 * LANE_WIDTH[lane_id]:
                return None
        return Waypoint(x, lane_id)


class Landmark:
    """A signal of the map's OpenDRIVE file as one road names it."""

    def __init__(self, signal_id, name, road_id, s, lanes):
        self.id, self.name, self.road_id, self.s, self.lanes = signal_id, name, road_id, s, lanes

    def get_lane_validities(self):
        return self.lanes


class Map10(Map):
    """With what CARLA 1.0 is asked for beside it: a stop sign of lane 1 at x = 60 and the word on the road before it; one
    that stands 2 m inside the junction and is named by two of its roads; and the slope of the road, uphill along +x."""

    name = "Carla/Maps/Town13"
    slope_deg = 2.0

    def __init__(self):
        self.landmarks = [
            Landmark("5001", "Sign_Stop", 7, 60.0, [(1, 1)]), Landmark("5009", "Stencil_STOP", 7, 58.0, [(1, 1)]),
            Landmark("5002", "Sign_Stop", 8, 102.0, [(-1, 1)]), Landmark("5002", "Sign_Stop", 8, 102.0, [(1, 1)]),
        ]

    def get_all_landmarks_of_type(self, landmark_type):
        return self.landmarks if landmark_type == "206" else []

    def get_waypoint_xodr(self, road_id, lane_id, s):
        waypoint = Waypoint(s, lane_id, LaneType.Shoulder if lane_id == 3 else LaneType.Driving)
        assert waypoint.road_id == road_id
        return waypoint

    def get_waypoint(self, location, project_to_road=True, lane_type=LaneType.Driving):
        waypoint = super().get_waypoint(location, project_to_road, lane_type)
        if waypoint is not None:
            waypoint.transform.rotation.pitch = -self.slope_deg if waypoint.lane_id == -1 else self.slope_deg
        return waypoint


class Settings:
    def __init__(self, no_rendering_mode):
        self.fixed_delta_seconds = TICK_DT
        self.no_rendering_mode = no_rendering_mode


class ActorList(list):
    def filter(self, pattern):
        return ActorList(a for a in self if fnmatch.fnmatch(a.type_id, pattern))


class BoundingBox:
    def __init__(self, extent, z, x=0.0, y=0.0, yaw=0.0):
        self.extent = Vector3D(*extent)
        self.location = Location(x, y, z)
        self.rotation = Rotation(yaw=yaw)

    def copy(self):
        extent, location = self.extent, self.location
        return BoundingBox((extent.x, extent.y, extent.z), location.z, location.x, location.y, self.rotation.yaw)


class TriggerVolume:
    def __init__(self, location, extent):
        self.location = Location(*location)
        self.extent = Vector3D(*extent)

    def copy(self):
        location, extent = self.location, self.extent
        return TriggerVolume((location.x, location.y, location.z), (extent.x, extent.y, extent.z))


class Actor:
    """An actor whose state is a function of the world's tick: x = x0 + speed * tick along its heading."""

    def __init__(
        self, world, actor_id, type_id, x0, y, z=0.0, yaw=0.0, speed=0.0, wheels=None, extent=(2.4, 1.0, 0.8),
        box_offset=(0.0, 0.0), attributes=None,
    ):
        self.world, self.id, self.type_id = world, actor_id, type_id
        self.x0, self.y, self.z, self.yaw, self.speed = x0, y, z, yaw, speed
        self.attributes = {} if wheels is None else {"number_of_wheels": str(wheels)}
        self.attributes.update(attributes or {})
        self._bounding_box = BoundingBox(extent, extent[2], box_offset[0], box_offset[1])

    @property
    def bounding_box(self):
        """As CARLA's: every reading is a box of its own, so what Transform.transform does to one stays in it. Of a
        static prop CARLA 0.9.15 does not report the prop's own box (the extent given here): the half sizes are that
        box's turned as a vector by the actor's yaw, and the box's rotation is the actor's yaw."""
        box = self._bounding_box.copy()
        if self.type_id.startswith("static.prop."):
            yaw_deg = self.get_transform().rotation.yaw
            cos, sin = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
            own_x, own_y = box.extent.x, box.extent.y
            box.extent.x, box.extent.y = abs(own_x * cos - own_y * sin), abs(own_x * sin + own_y * cos)
            box.rotation.yaw = yaw_deg
        return box

    @bounding_box.setter
    def bounding_box(self, box):
        self._bounding_box = box

    def _x(self):
        return self.x0 + self.speed * math.cos(math.radians(self.yaw)) * self.world.tick_count

    def get_location(self):
        return Location(self._x(), self.y + 0.01 * self.world.tick_count, self.z)

    def get_transform(self):
        return Transform(self.get_location(), Rotation(yaw=self.yaw + 0.5 * self.world.tick_count))

    def get_velocity(self):
        return Vector3D(self.speed, 0.1 * self.world.tick_count, 0.0)

    def get_angular_velocity(self):
        return Vector3D(0.0, 0.0, 0.25 * self.world.tick_count)

    def get_acceleration(self):
        return Vector3D(0.2, -0.05 * self.world.tick_count, 0.0)

    def get_world(self):
        return self.world

    def get_control(self):
        return types.SimpleNamespace(gear=1 + self.world.tick_count % 2)

    def get_traffic_light(self):
        x = self._x()
        return self.world.light_by_id[2001] if 85.0 <= x <= 100.0 else None

    def is_door_open(self, door):  # CARLA 1.0
        assert self.type_id.startswith("vehicle."), "only a carla.Vehicle has doors"
        return self.world.open_doors.get(self.id) == door.name


class TrafficLight(Actor):
    def __init__(self, world, actor_id, x, y, yaw, trigger_location, trigger_extent, phase):
        super().__init__(world, actor_id, "traffic.traffic_light", x, y, yaw=yaw)
        self._trigger_volume = TriggerVolume(trigger_location, trigger_extent)
        self.phase = phase

    @property
    def trigger_volume(self):
        return self._trigger_volume.copy()  # as CARLA's: every reading is a volume of its own

    def get_transform(self):
        return Transform(Location(self.x0, self.y, 0.0), Rotation(yaw=self.yaw))

    def get_location(self):
        return Location(self.x0, self.y, 0.0)

    def get_state(self):
        return (TrafficLightState.Green, TrafficLightState.Yellow, TrafficLightState.Red)[
            (self.world.tick_count + self.phase) // 2 % 3
        ]

    def get_elapsed_time(self):
        return 0.75 + TICK_DT * self.world.tick_count

    def get_yellow_time(self):
        return 3.0


class StopSign(Actor):
    def __init__(self, world, actor_id, x, y):
        super().__init__(world, actor_id, "traffic.stop", x, y, yaw=90.0)
        self._trigger_volume = TriggerVolume((1.0, 0.5, 0.0), (1.5, 2.0, 1.0))

    @property
    def trigger_volume(self):
        return self._trigger_volume.copy()  # as CARLA's: every reading is a volume of its own

    def get_transform(self):
        return Transform(Location(self.x0, self.y, 0.0), Rotation(yaw=self.yaw))


class CollisionSensor(Actor):
    def __init__(self, world, actor_id):
        super().__init__(world, actor_id, "sensor.other.collision", 0.0, 0.0)
        self.callback = None

    def listen(self, callback):
        self.callback = callback
        self.world.log.append(["collision sensor listens"])

    def stop(self):
        self.world.log.append(["collision sensor stop"])

    def destroy(self):
        self.world.log.append(["collision sensor destroy"])
        self.world.actors.remove(self)


class World:
    def __init__(self):
        self.tick_count = 0
        self.log = []
        self.no_rendering_mode = False
        self.map = Map()
        self.ego = Actor(self, 100, "vehicle.lincoln.mkz2017", 92.0, 1.75, speed=2.0, wheels=4, extent=(2.45, 1.06, 0.76))
        others = [
            Actor(self, 101, "vehicle.audi.a2", 110.0, 1.75, speed=30.0, wheels=4),
            Actor(self, 102, "vehicle.tesla.model3", 140.0, -1.75, yaw=180.0, speed=20.0, wheels=4),
            Actor(self, 103, "walker.pedestrian.0001", 95.0, 6.0, yaw=270.0, speed=1.2, extent=(0.3, 0.3, 0.9)),
            Actor(self, 104, "vehicle.bh.crossbike", 88.0, 3.0, speed=5.0, wheels=2, extent=(0.8, 0.4, 0.8)),
            Actor(self, 105, "vehicle.nissan.patrol", 94.0, 1.75, z=-120.0, wheels=4),  # parked underground
            Actor(self, 106, "vehicle.ford.mustang", 300.0, 1.75, speed=10.0, wheels=4),
            Actor(self, 107, "walker.pedestrian.0002", 60.0, -6.0, speed=1.0, extent=(0.3, 0.3, 0.9)),
            # the props' extents: their own boxes in CARLA 0.9.15 (the agent's STATIC_PROP_HALF_SIZES_M)
            Actor(self, 150, "static.prop.foodcart", 96.0, 3.0, extent=(1.142, 2.319, 1.787)),
            Actor(self, 151, "static.prop.trafficwarning", 99.0, -4.0, yaw=60.0, extent=(1.187, 1.435, 1.785),
                  box_offset=(0.4, -0.2)),
            Actor(self, 152, "static.prop.dirtdebris02", 97.0, 1.75, extent=(0.929, 0.757, 0.075)),
            # in the parking lane, against the direction of lane 1; the mesh at the leaderboard's scale: its box is
            # 0.9 times the mesh's (2.683, 0.973), the box's offset is reported as that of the mesh at scale 1
            Actor(self, 153, "static.prop.mesh", 98.0, 5.0, yaw=180.0, extent=(0.9 * 2.683, 0.9 * 0.973, 0.709),
                  box_offset=(0.185, 0.0), attributes={"mesh_path": PARKED_CAR_MESH, "scale": "0.9"}),
            Actor(self, 154, "static.prop.constructioncone", 93.0, 1.75, z=-200.0, extent=(0.172, 0.172, 0.293)),
            Actor(self, 155, "static.prop.warningconstruction", 95.0, 1.75, extent=(0.0, 0.0, 0.0)),
        ]
        self.lights = [
            TrafficLight(self, 2001, 95.0, 5.0, 90.0, (-4.5, 5.0, 0.0), (4.0, 1.0, 1.0), phase=0),  # red at ticks 4, 5
            TrafficLight(self, 2002, 118.0, -5.0, 0.0, (-2.0, 3.0, 0.0), (2.0, 1.0, 1.0), phase=0),
            TrafficLight(self, 2003, 250.0, 5.0, 90.0, (-4.5, 5.0, 0.0), (2.0, 1.0, 1.0), phase=2),
        ]
        self.light_by_id = {light.id: light for light in self.lights}
        stops = [StopSign(self, 3001, 60.0, 1.0), StopSign(self, 3002, 60.0, 80.0)]
        self.actors = [self.ego] + others + self.lights + stops

    def get_map(self):
        return self.map

    def get_actors(self):
        return ActorList(self.actors)

    def get_settings(self):
        return Settings(self.no_rendering_mode)

    def apply_settings(self, settings):
        self.no_rendering_mode = settings.no_rendering_mode
        self.log.append(["apply_settings", "no_rendering_mode", settings.no_rendering_mode])

    def get_blueprint_library(self):
        return types.SimpleNamespace(find=lambda name: types.SimpleNamespace(id=name))

    def spawn_actor(self, blueprint, transform, attach_to=None):
        sensor = CollisionSensor(self, 900)
        self.actors.append(sensor)
        self.log.append(["spawn_actor", blueprint.id, attach_to.id])
        return sensor

    def get_snapshot(self):
        return types.SimpleNamespace(timestamp=types.SimpleNamespace(elapsed_seconds=TICK_DT * self.tick_count))

    def collide(self, other_actor):
        for actor in self.actors:
            if isinstance(actor, CollisionSensor) and actor.callback is not None:
                actor.callback(types.SimpleNamespace(other_actor=other_actor))


PARKED_CAR_MESH_1_0 = "/Game/Carla/Static/Car/4Wheeled/FordCrown/Parked/SM_FordCrown02_Parked.SM_FordCrown02_Parked"


class World10(World):
    """World as CARLA 1.0 has it (the module's docstring). open_doors: {vehicle id: door name}."""

    def __init__(self, open_doors=None):
        super().__init__()
        self.map = Map10()
        self.open_doors = dict(open_doors or {})
        by_id = {actor.id: actor for actor in self.actors}
        self.ego.type_id = "vehicle.lincoln.mkz"
        self.ego.attributes["role_name"] = "hero"
        by_id[101].attributes["role_name"] = "scenario"
        # the own boxes of CARLA 1.0's props (the agent's STATIC_PROP_HALF_SIZES_1_0_M); a kiosk stands for the food cart
        by_id[150].type_id = "static.prop.kiosk_01"
        by_id[150].bounding_box = BoundingBox((0.813, 0.832, 1.644), 1.644)
        by_id[153].attributes["mesh_path"] = PARKED_CAR_MESH_1_0
        by_id[153].bounding_box = BoundingBox((0.9 * 2.678, 0.9 * 0.966, 0.709), 0.709, 0.185)
        by_id[154].bounding_box = BoundingBox((0.239, 0.239, 0.356), 0.356)
        for sign in (by_id[3001], by_id[3002]):
            sign.type_id = "traffic.unknown"


# ---- the leaderboards' agent base classes


class Track(Enum):
    SENSORS = "SENSORS"
    MAP = "MAP"


class Track2(Enum):
    SENSORS = "SENSORS"
    MAP = "MAP"
    SENSORS_QUALIFIER = "SENSORS_QUALIFIER"
    MAP_QUALIFIER = "MAP_QUALIFIER"


def downsample(route, every):
    ids = list(range(0, len(route), every))
    return ids if ids[-1] == len(route) - 1 else ids + [len(route) - 1]


class AutonomousAgent1:
    """carla_garage's Leaderboard 1.0 base: the constructor calls setup; the plan comes later, 50 m target points."""

    def __init__(self, path_to_conf_file, route_index=None):
        self.track = Track.SENSORS
        self._global_plan = None
        self._global_plan_world_coord = None
        self.setup(path_to_conf_file, route_index)

    def set_global_plan(self, global_plan_gps, global_plan_world_coord):
        ids = downsample(global_plan_world_coord, 50)
        self._global_plan_world_coord = [global_plan_world_coord[x] for x in ids]
        self._global_plan = [global_plan_gps[x] for x in ids]


class AutonomousAgent21:
    """Leaderboard 2.1's base: the plan before setup; 200 m target points."""

    def __init__(self, carla_host, carla_port, debug=False):
        self.track = Track2.SENSORS
        self._global_plan = None
        self._global_plan_world_coord = None

    def set_global_plan(self, global_plan_gps, global_plan_world_coord):
        ids = downsample(global_plan_world_coord, 200)
        self._global_plan_world_coord = [global_plan_world_coord[x] for x in ids]
        self._global_plan = [global_plan_gps[x] for x in ids]


class AutonomousAgent2(AutonomousAgent21):
    """CaRL's Leaderboard 2.0 base: the same, with the dense route kept."""

    def set_global_plan(self, global_plan_gps, global_plan_world_coord):
        self.dense_global_plan_world_coord = global_plan_world_coord
        super().set_global_plan(global_plan_gps, global_plan_world_coord)


# ---- the link to the policy server, CaRL's criteria, OpenCV


class Session:
    """What one drive() records."""

    def __init__(self, world):
        self.world = world
        self.link = None
        self.requests = []
        self.links = 0


SESSION = None


class FakeLink:
    def __init__(self, checkpoint, route_tag, log_prefix, *args, **kwargs):
        SESSION.link = {"checkpoint": checkpoint, "route_tag": route_tag, "options": [list(args), sorted(kwargs)]}
        SESSION.links += 1
        self.name = "spc_cosim_server"
        self.config = dict(SERVER_CONFIG)

    def request(self, message):
        message = json.loads(json.dumps(message))
        kind = message["type"]
        tick = len(SESSION.requests)
        reply = (
            {"type": "ready"} if kind == "init"
            else {
                "type": "control",
                "control": [0.01 * tick, 0.5 - 0.02 * tick, 0.03 * (tick % 3)],
                "reverse": tick % 4 == 3,
            } if kind == "tick"
            else {"type": "done"}
        )
        SESSION.requests.append({"message": message, "reply": reply})
        return reply

    def close(self):
        SESSION.world.log.append(["link closed"])


class CarlCollision:
    def __init__(self, vehicle, world):
        world.log.append(["carl Collision", vehicle.id])
        self.world = world

    def tick(self, vehicle, elapsed_seconds):
        return {"actor": 101} if self.world.tick_count == 3 else None

    def clean(self):
        self.world.log.append(["carl Collision clean"])


class CarlOutsideRouteLanes:
    def __init__(self, vehicle, carla_map):
        self.outside_lane_active = self.wrong_lane_active = False
        self.world = vehicle.get_world()

    def update(self):
        self.outside_lane_active = self.world.tick_count == 2
        self.wrong_lane_active = self.world.tick_count == 6


class CarlRunStopSign2:
    def __init__(self, world, carla_map):
        self.world = world

    def tick(self, vehicle):
        return {"event": "run"} if self.world.tick_count == 4 else {"event": "none"} if self.world.tick_count == 5 else None


def carl_traffic_light_waypoints(light, carla_map):
    """birds_eye_view.traffic_light._get_traffic_light_waypoints' shape: (trigger location, stop-line waypoints,
    vertices, the stop lines as (left, right) pairs, junction paths); the stop line at x = 99.5 across lane 1."""
    tv_loc = light.get_transform().transform(light.trigger_volume.location)
    wps = [Waypoint(99.5, 1)]
    long_line = [(Location(99.5, 0.0, 0.0), Location(99.5, 3.5, 0.0))]
    return tv_loc, wps, [], long_line, []


class VideoWriter:
    def __init__(self, path, fourcc, fps, size):
        self.record = {"file": Path(path).name, "fourcc": fourcc, "fps": fps, "size": list(size), "frames": 0}
        SESSION.world.log.append(["video open", self.record])

    def isOpened(self):  # OpenCV's name
        return True

    def write(self, frame):
        self.record["frames"] += 1

    def release(self):
        SESSION.world.log.append(["video release", dict(self.record)])


def stub_modules(world, leaderboard, open_doors=None, door_record=True):
    """The modules an agent imports, as stand-ins. open_doors: {vehicle id: door name} for the record of open doors
    that CaRL's Leaderboard 2.0 CarlaDataProvider keeps; door_record=False: a provider without that record. On
    Leaderboard 2.1 there is no srunner to import (None in sys.modules: ModuleNotFoundError)."""
    provider = types.SimpleNamespace(get_hero_actor=lambda: world.ego, get_map=lambda: world.map)
    if leaderboard == 2 and door_record:
        provider._vehicles_with_open_doors = {
            vehicle_id: VehicleDoor[name] for vehicle_id, name in (open_doors or {}).items()
        }
    base = {1: AutonomousAgent1, 2: AutonomousAgent2, 2.1: AutonomousAgent21}[leaderboard]
    track = Track if leaderboard == 1 else Track2
    carla = types.ModuleType("carla")
    for name in ("Location", "Vector3D", "Rotation", "Transform", "LaneType", "TrafficLightState", "VehicleControl"):
        setattr(carla, name, globals()[name])
    if leaderboard != 1:
        carla.VehicleDoor = VehicleDoor
    if leaderboard == 2.1:
        carla.Vehicle = Actor
    modules = {
        "carla": carla,
        "leaderboard": types.ModuleType("leaderboard"),
        "leaderboard.autoagents": types.ModuleType("leaderboard.autoagents"),
        "leaderboard.autoagents.autonomous_agent": types.ModuleType("leaderboard.autoagents.autonomous_agent"),
        "srunner": types.ModuleType("srunner"),
        "srunner.scenariomanager": types.ModuleType("srunner.scenariomanager"),
        "srunner.scenariomanager.carla_data_provider": types.ModuleType("srunner.scenariomanager.carla_data_provider"),
        "server_link": types.ModuleType("server_link"),  # eval/cosim/carla_agent.py's link
        "policy_server_link": types.ModuleType("policy_server_link"),  # the replaced agents' link
        "cv2": types.ModuleType("cv2"),
        "reward": types.ModuleType("reward"),
        "reward.criteria": types.ModuleType("reward.criteria"),
        "reward.criteria.collision": types.ModuleType("reward.criteria.collision"),
        "reward.criteria.outside_route_lanes": types.ModuleType("reward.criteria.outside_route_lanes"),
        "reward.criteria.run_stop_sign2": types.ModuleType("reward.criteria.run_stop_sign2"),
        "birds_eye_view": types.ModuleType("birds_eye_view"),
        "birds_eye_view.traffic_light": types.ModuleType("birds_eye_view.traffic_light"),
    }
    if leaderboard == 2.1:
        for name in [name for name in modules if name.split(".")[0] == "srunner"]:
            modules[name] = None
        simulation_data = types.ModuleType("leaderboard.scenariomanager.simulation_data")
        simulation_data.SimulationData = types.SimpleNamespace(get_world=lambda: world)
        modules["leaderboard.scenariomanager"] = types.ModuleType("leaderboard.scenariomanager")
        modules["leaderboard.scenariomanager.simulation_data"] = simulation_data
    else:
        modules["srunner.scenariomanager.carla_data_provider"].CarlaDataProvider = provider
    modules["leaderboard.autoagents.autonomous_agent"].AutonomousAgent = base
    modules["leaderboard.autoagents.autonomous_agent"].Track = track
    modules["leaderboard.autoagents"].autonomous_agent = modules["leaderboard.autoagents.autonomous_agent"]
    modules["server_link"].PolicyServerLink = FakeLink
    modules["policy_server_link"].PolicyServerLink = FakeLink
    modules["cv2"].VideoWriter = VideoWriter
    modules["cv2"].VideoWriter_fourcc = lambda *chars: "".join(chars)
    modules["cv2"].cvtColor = lambda frame, code: frame
    modules["cv2"].COLOR_RGB2BGR = 4
    modules["reward.criteria.collision"].Collision = CarlCollision
    modules["reward.criteria.outside_route_lanes"].OutsideRouteLanesTest = CarlOutsideRouteLanes
    modules["reward.criteria.run_stop_sign2"].RunStopSign2 = CarlRunStopSign2
    modules["birds_eye_view.traffic_light"]._get_traffic_light_waypoints = carl_traffic_light_waypoints
    return modules


@contextlib.contextmanager
def patched(modules, environment):
    saved_modules = {name: sys.modules.get(name) for name in modules}
    saved_environment = dict(os.environ)
    saved_path = list(sys.path)
    sys.modules.update(modules)
    for name in (
        "COSIM_TELEMETRY", "COSIM_DEBUG_CARLA_VIEW", "CARL_WORK_DIR", "COSIM_LEADERBOARD", "COSIM_STATIC_PROPS",
        "COSIM_OPEN_DOORS", "COSIM_PARKED_CARS", "COSIM_PARKED_HORIZON_S",
        "COSIM_ACCEL_LIMIT_MPS2", "SCENARIO_RUNNER_ROOT",
    ):
        os.environ.pop(name, None)
    os.environ.update(environment)
    try:
        yield
    finally:
        for name, module in saved_modules.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module
        os.environ.clear()
        os.environ.update(saved_environment)
        sys.path[:] = saved_path


def dense_route():
    """The leaderboard's dense route: lane 1 every metre from x = 92 to 250 (carla.Transform, RoadOption)."""
    return [(Transform(Location(float(x), 1.75, 0.0), Rotation(yaw=0.0)), "LANEFOLLOW") for x in range(92, 251)]


def drive(
    agent_path, leaderboard, telemetry=False, camera_dir=None, ticks=7, environment=None, open_doors=None,
    door_record=True, prepare_world=None,
):
    """Runs the agent file at agent_path as its leaderboard would (see the module's docstring); returns the record.
    open_doors and door_record: stub_modules; prepare_world(world) changes the world before the agent sees it."""
    global SESSION
    world = World10(open_doors) if leaderboard == 2.1 else World()
    if prepare_world is not None:
        prepare_world(world)
    SESSION = Session(world)
    env = {} if leaderboard == 2.1 else {"SCENARIO_RUNNER_ROOT": "/scenario_runner"}
    if telemetry:
        env["COSIM_TELEMETRY"] = "1"
        if leaderboard != 2.1:
            env["CARL_WORK_DIR"] = "/carl"
    if camera_dir is not None:
        env["COSIM_DEBUG_CARLA_VIEW"] = str(camera_dir)
    env.update(environment or {})
    controls = []
    with patched(stub_modules(world, leaderboard, open_doors, door_record), env):
        spec = importlib.util.spec_from_file_location("carla_agent_under_test", str(agent_path))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.datetime = type("FixedDatetime", (datetime,), {"now": classmethod(lambda cls, tz=None: FIXED_NOW)})
        agent_class = getattr(module, module.get_entry_point())
        route = dense_route()
        gps = [({"lat": 0.0, "lon": 0.001 * i, "z": 0.0}, option) for i, (_, option) in enumerate(route)]
        if leaderboard == 1:
            agent = agent_class(CHECKPOINT, 3)
            agent.set_global_plan(gps, route)
        else:
            agent = agent_class("localhost", 2000, False)
            agent.set_global_plan(gps, route)
            agent.setup(CHECKPOINT, *([] if leaderboard == 2.1 else ["RouteScenario_7 rep 0"]))
        sensors = [dict(sensor, id=CAMERA_ID) for sensor in agent.sensors()]
        sensor_ids = [sensor["id"] for sensor in agent.sensors()]
        for step in range(ticks + 1):
            if step == 3:
                world.collide(world.actors[1])
                world.collide(world.actors[3])
            frame = np.zeros((2, 3, 4), np.uint8)
            input_data = {sensor_id: (step, frame) for sensor_id in sensor_ids}
            control = agent.run_step(input_data, step * TICK_DT)
            controls.append([control.steer, control.throttle, control.brake, control.reverse])
            world.tick_count += 1
        agent.destroy()
    return json.loads(json.dumps({
        "link": SESSION.link,
        "links": SESSION.links,
        "sensors": sensors,
        "requests": SESSION.requests,
        "controls": controls,
        "world": world.log,
    }))


CASES = (  # (name, leaderboard, telemetry, camera): every case of the golden file
    ("leaderboard1", 1, False, False),
    ("leaderboard1_telemetry_camera", 1, True, True),
    ("leaderboard2", 2, False, False),
    ("leaderboard2_telemetry_camera", 2, True, True),
    ("leaderboard21", 2.1, False, False),
    ("leaderboard21_telemetry_camera", 2.1, True, True),
)
