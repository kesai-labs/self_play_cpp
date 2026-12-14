"""The policy as a CARLA leaderboard agent, for the three leaderboards the evaluations run. COSIM_LEADERBOARD says which
(the job scripts set it):
  1  Leaderboard 1.0: carla_garage's leaderboard_evaluator_local.py, CARLA 0.9.10.1, Python 3.7
     (scripts/slurm/eval_longest6_v1.sh)
  2  Leaderboard 2.0: CaRL's original_leaderboard leaderboard_evaluator.py, CARLA 0.9.15, Python 3.10
     (scripts/slurm/eval_longest6_v2.sh)
  2.1  Leaderboard 2.1: the benchmarking repository's leaderboard_evaluator.py, CARLA 1.0, Python 3.12
     (scripts/slurm/eval_longest6_v2.sh with BENCHMARK=town13_1_0)

  python <leaderboard_evaluator.py> --routes <routes.xml> --agent eval/cosim/carla_agent.py \
      --agent-config <run>/final_model.safetensors --checkpoint <result.json> --track MAP [...]

The CARLA side of the co-simulation only: per route it starts this repository's C++ policy server spc_cosim_server
(server_link.py; src/cosim/README.md) on the run's model file, sends it the route (the ego, the plan, CARLA's driving
waypoints, its lights and stop signs) and every tick a snapshot (the ego and its nearest actors, the light states),
and applies the controls the server answers. The leaderboards import this file as the agent; it needs CARLA's Python
API, numpy and the standard library only.

Environment variables (the server reads the shadow env's COSIM_* itself, src/cosim/README.md):
  COSIM_LEADERBOARD            required: 1, 2 or 2.1
  SCENARIO_RUNNER_ROOT         required but on Leaderboard 2.1, which has no scenario_runner: the leaderboard's
                               scenario_runner checkout (route scenarios silently fail to load without it)
  COSIM_SERVER_BINARY          required: spc_cosim_server
  COSIM_STATIC_PROPS           1: the static props on a driving lane (a construction site's warning sign and cones, a
                               barrier, a container; without dirt debris) go to the policy as standing partners.
                               Default 0: vehicles and walkers only, as in the reference (eval/README.md, "CARLA
                               Town13 validation")
  COSIM_PARKED_CARS            1: the static props on a parking lane (the parked cars Leaderboard 2.0 puts along a
                               route of Town12 and Town13, static.prop.mesh; without dirt debris) go to the policy
                               as standing partners: the policy's maps hold a parking lane as road, so what stands
                               there stands on its road. Default 0 (eval/README.md, "CARLA Town13 validation")
  COSIM_PARKED_HORIZON_S       seconds: a parked vehicle goes to the policy only when the ego could be at it within
                               this time, from its speed and with its strongest acceleration (_parked_reach_m).
                               Parked is what stands and touches no driving lane (_is_parked), whatever CARLA calls
                               it. Unset or empty (default): at any distance (eval/README.md, "Parked vehicles out of
                               the ego's reach are not sent")
  COSIM_OPEN_DOORS             Leaderboards 2.0 and 2.1. 1 (default): the open door of a vehicle (the scenario
                               VehicleOpensDoorTwoWays opens one of a parked car beside the ego's lane) goes to the
                               policy as a standing partner of its own beside the vehicle, with CaRL's box of a door.
                               0: the vehicle's own box only, as in the reference (eval/README.md, "CARLA Town13
                               validation")
  COSIM_TELEMETRY              set: CARLA's ground truth for the telemetry's carla_* columns, measured here: on
                               Leaderboards 1.0 and 2.1 the collisions and the ego's lane ("ground_truth"), on 2.0
                               CaRL's own criteria ("carla_flags"; needs CARL_WORK_DIR, CaRL's checkout)
  COSIM_RECORD_DIR=/dir        every message and reply of a route (server_link.py)
  COSIM_DEBUG_CARLA_VIEW=/dir  a CARLA chase-camera mp4 per route

Not in the reference (eval/README.md): its two agents in one file (their messages: tests/cosim/test_carla_agent.py),
COSIM_STATIC_PROPS, COSIM_PARKED_CARS, COSIM_PARKED_HORIZON_S and COSIM_OPEN_DOORS; the CARLA readouts are the
reference's carla_bridge.py functions, kept as they were.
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

LEADERBOARD_VARIABLE = "COSIM_LEADERBOARD"
LEADERBOARD_2_1 = "2.1"
if os.environ.get(LEADERBOARD_VARIABLE) != LEADERBOARD_2_1:  # it has its scenarios inside and no scenario_runner
    from srunner.scenariomanager.carla_data_provider import CarlaDataProvider

STATIC_PROPS_VARIABLE = "COSIM_STATIC_PROPS"
PARKED_CARS_VARIABLE = "COSIM_PARKED_CARS"
STATIC_PROP_TYPE = "static.prop."
# CaRL's observation leaves dirt out too (bev_observation.py: "the car can drive over it"); ControlLoss puts three
# patches of it into the ego's lane
STATIC_PROP_SKIPPED_TYPE = "dirtdebris"
STATIC_PROP_LANE_CACHE_MOVE_M = 0.1  # a prop that moved farther than this is tested against the lanes again
# CARLA 0.9.15 reports the bounding box of a prop that is turned wrongly: its half sizes are those of the prop's own
# box turned as a vector by the actor's yaw, (|L cos - W sin|, |L sin + W cos|), and the box's rotation is the
# actor's yaw once more. That is the prop's box only at yaw 0 and 180; at 90 the sizes are swapped, at 45 a cone has
# no length and a parked car is 2.2 m long and 4.7 m wide. (Measured; it is what a box made from two opposite
# corners of the turned box gives. world.get_level_bbs returns the right box, without the actor.) The box's centre
# and height are right. So a prop's own half sizes along its x and y axis are kept here, as CARLA reports them at
# yaw 0 (measured 2026-12-11 by spawning each at yaw 0 and reading actor.bounding_box.extent; README.md here,
# "Static props"): every prop that scenario_runner's scenarios and the leaderboard's route files (blocker_model)
# spawn, but dirt
STATIC_PROP_HALF_SIZES_M = {
    "static.prop.trafficwarning": (1.187, 1.435),  # a construction site's sign trailer
    "static.prop.constructioncone": (0.172, 0.172),
    "static.prop.warningconstruction": (0.653, 0.528),
    "static.prop.warningaccident": (0.653, 0.528),
    "static.prop.streetbarrier": (0.607, 0.186),
    "static.prop.chainbarrier": (0.747, 0.119),
    "static.prop.vendingmachine": (0.436, 0.551),
    "static.prop.container": (0.966, 0.506),
    "static.prop.advertisement": (0.775, 0.143),
    "static.prop.busstoplb": (0.947, 1.938),
    "static.prop.foodcart": (1.142, 2.319),
    "static.prop.haybalelb": (0.624, 0.597),
}
# CARLA 1.0's, measured the same way on 2026-12-14 (experiments/scratch/carla_1_0_port/car_static_probe.py; it reports a
# turned prop's box as wrongly as 0.9.15): the props that Leaderboard 2.1's scenarios and its Town13 routes spawn, some
# in place of one of 0.9.15's that 1.0 does not have (actor_factory.py: busstop for busstoplb, haybale for haybalelb,
# kiosk_01 for foodcart), and three more of 0.9.15's list
STATIC_PROP_HALF_SIZES_1_0_M = {
    "static.prop.trafficwarning": (1.187, 1.435),
    "static.prop.constructioncone": (0.239, 0.239),
    "static.prop.warningconstruction": (0.653, 0.528),
    "static.prop.warningaccident": (0.653, 0.528),
    "static.prop.streetbarrier": (0.607, 0.186),
    "static.prop.chainbarrier": (0.842, 0.122),
    "static.prop.vendingmachine": (0.436, 0.551),
    "static.prop.container": (2.700, 0.826),
    "static.prop.dumpster": (1.129, 0.582),
    "static.prop.advertisement": (0.775, 0.143),
    "static.prop.busstop": (0.947, 1.938),
    "static.prop.kiosk_01": (0.813, 0.832),
    "static.prop.haybale": (0.624, 0.597),
}
# the leaderboard's parked cars (route_scenario.py, spawn_parked_vehicles): static.prop.mesh with one of these eight
# meshes of ParkedVehicles/, by the mesh's name; the half sizes at scale 1 (the leaderboard spawns them at 0.9, the
# actor's attribute). A mesh's front is the actor's +x, so a parked car's heading is the actor's yaw
STATIC_PROP_MESH_TYPE = "static.prop.mesh"
PARKED_MESH_HALF_SIZES_M = {
    "SM_TeslaM3_parked": (2.396, 1.082),
    "SM_LincolnParked": (2.446, 1.115),
    "SM_Mini2021_parked": (2.276, 1.093),
    "SM_NissanPatrol2021_parked": (2.783, 1.218),
    "SM_MercedesCCC_Parked": (2.337, 1.001),
    "SM_FordCrown_parked": (2.683, 0.973),
    "SM_ChargerParked": (2.504, 1.049),
    "SM_VolkswagenT2_2021_Parked": (2.221, 0.939),
}
PARKED_MESH_HALF_SIZES_1_0_M = {  # Leaderboard 2.1's eight, of CARLA 1.0's vehicles
    "SM_TeslaM3_parked": (2.396, 1.082),
    "SM_LincolnMKZ_Parked": (2.446, 1.113),
    "SM_MiniCooper_Parked": (2.277, 1.130),
    "SM_NissanPatrol_Parked": (2.796, 1.206),
    "SM_MercedesCCC_Parked": (2.337, 1.006),
    "SM_FordCrown02_Parked": (2.678, 0.966),
    "SM_DodgeCharger_Parked": (2.503, 1.048),
    "SM_VolkswagenT2_Parked": (2.221, 0.939),
}
PARKED_HORIZON_VARIABLE = "COSIM_PARKED_HORIZON_S"
PARKED_MAX_SPEED_MPS = 0.1  # a vehicle slower than this stands
PARKED_CACHE_TURN_DEG = 1.0  # a vehicle that turned by more is tested against the lanes again
ACCEL_LIMIT_VARIABLE = "COSIM_ACCEL_LIMIT_MPS2"  # the policy server's: the ego's strongest acceleration
DEFAULT_ACCEL_LIMIT_MPS2 = 2.5  # the server's without it
OPEN_DOORS_VARIABLE = "COSIM_OPEN_DOORS"
# CARLA 0.9.15 has no query for a door's state (1.0 has one). CaRL's scenario_runner therefore keeps, in its
# CarlaDataProvider, which door its scenarios opened: {vehicle id: carla.VehicleDoor}, written by the behaviour
# OpenVehicleDoor and never taken back (the scenario destroys the vehicle at its end)
OPEN_DOOR_REGISTRY = "_vehicles_with_open_doors"
# CaRL's box of an open door (team_code/birds_eye_view/bev_observation.py, BoxType.DOOR: "Guess value for where the
# door should roughly be"), in the frame of the vehicle's bounding box: its centre 0.7 m before (a front door) or
# behind (a rear door) the box's centre and 1.8 m to the door's side, 0.4 m along the vehicle and 2.0 m across it.
# Not measured against CARLA's doors; what the logs give is in eval/README.md, "CARLA Town13 validation"
OPEN_DOOR_CENTER_ALONG_M = 0.7
OPEN_DOOR_CENTER_ACROSS_M = 1.8
OPEN_DOOR_EXTENT_ALONG_M = 0.2  # half sizes, as CARLA's extents
OPEN_DOOR_EXTENT_ACROSS_M = 1.0
OPEN_DOOR_SIDES = {  # carla.VehicleDoor name -> the door's place (ahead, to the right) as signs; CARLA's y is right
    "FL": (1.0, -1.0),
    "FR": (1.0, 1.0),
    "RL": (-1.0, -1.0),
    "RR": (-1.0, 1.0),
}
# what a row of a tick's partners is made from (CosimAgent._nearby_partner_rows)
PARTNER_KIND_ACTOR, PARTNER_KIND_PROP, PARTNER_KIND_DOOR = "actor", "prop", "door"
AGENT_CLASSES = {
    "1": "CosimAgentLeaderboard1", "2": "CosimAgentLeaderboard2", LEADERBOARD_2_1: "CosimAgentLeaderboard21",
}

EGO_ROLE_NAME = "hero"  # the leaderboards' name for the ego vehicle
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
# RunningRedLightTest.update of both leaderboards: a light is looked at only while the ego's centre is within
# DISTANCE_LIGHT of its trigger volume's centre, the crossing segment ends 1 m behind the ego's rear end, and the
# scored line reaches 0.6 lane widths to each side of its waypoint
RED_LIGHT_SCORED_RADIUS_M = 15.0
RED_LIGHT_TAIL_BEHIND_M = 1.0
RED_LIGHT_LINE_HALF_LANE_WIDTHS = 0.6
# CARLA's trigger volume of a stop sign of the OpenDRIVE file (StopSignComponent.cpp): 1.5 m to each side along the lane
# and a quarter of the lane's width across it, its centre 3 m before the sign; a sign that stands in the junction has it
# before the end of the lane that leads there
STOP_SIGN_LANDMARK_TYPE = "206"
STOP_SIGN_PAINT_NAME = "Stencil_STOP"  # the word on the road, a signal of the same type beside the sign
STOP_TRIGGER_BEFORE_SIGN_M = 3.0
STOP_TRIGGER_HALF_LENGTH_M, STOP_TRIGGER_HALF_HEIGHT_M = 1.5, 1.0
STOP_SIGN_STEP_M, MAX_STOP_SIGN_STEPS = 0.01, 6000  # back along a junction's lane to the lane before it: 60 m
NO_LIGHT_ID = -1
NO_PARKING_LANE = -1.0  # Leaderboard 1.0 ground truth: no parking lane near the ego
RED_LIGHT_CHECK_DISTANCE_M = 30.0  # Leaderboard 2.0 ground truth: CaRL RunRedLight's own distance_light default


def get_entry_point():
    agent_class = AGENT_CLASSES.get(os.environ.get(LEADERBOARD_VARIABLE, ""))
    if agent_class is None:
        raise RuntimeError(
            f"{LEADERBOARD_VARIABLE}={os.environ.get(LEADERBOARD_VARIABLE)!r}: set it to 1 (Leaderboard 1.0), 2 "
            "(Leaderboard 2.0) or 2.1 (Leaderboard 2.1); the job scripts do"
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


def static_prop_half_sizes(actor, prop_half_sizes_m, mesh_half_sizes_m):
    """The half sizes of a prop's own box along its x and y axis (the leaderboard's prop_half_sizes_m, and
    mesh_half_sizes_m times the mesh's scale); None for a prop that was not measured."""
    if actor.type_id != STATIC_PROP_MESH_TYPE:
        return prop_half_sizes_m.get(actor.type_id)
    half_sizes = mesh_half_sizes_m.get(actor.attributes.get("mesh_path", "").rsplit(".", 1)[-1])
    if half_sizes is None:
        return None
    scale = float(actor.attributes.get("scale", "1"))
    return half_sizes[0] * scale, half_sizes[1] * scale


def static_prop_box(actor, prop_half_sizes_m, mesh_half_sizes_m):
    """(centre, yaw_deg, half length, half width, half height) of a prop's box in the world; None for an actor
    without a box (CARLA 0.9.10 has boxes for vehicles and walkers only) or with an empty one. The half sizes are
    the prop's own and the yaw the actor's (STATIC_PROP_HALF_SIZES_M: what CARLA reports of a turned prop is not its
    box); the centre and the height are CARLA's, the centre's offset times the scale of a mesh (CARLA reports the
    offset of the mesh at scale 1). The policy reads a partner's heading, length and width, and every vehicle it was
    trained with is longer than wide: a box whose long side lies across the actor's x axis (a sign trailer, a food
    cart) is the same rectangle with the long side as its length and the yaw turned by 90 degrees. A prop that was
    not measured is refused: its box is not known."""
    box = getattr(actor, "bounding_box", None)
    if box is None or (box.extent.x <= 0.0 and box.extent.y <= 0.0):
        return None
    half_sizes = static_prop_half_sizes(actor, prop_half_sizes_m, mesh_half_sizes_m)
    if half_sizes is None:
        raise RuntimeError(
            f"static prop {actor.type_id} (actor {actor.id}, mesh {actor.attributes.get('mesh_path')!r}): its own box "
            f"is not in STATIC_PROP_HALF_SIZES_M or PARKED_MESH_HALF_SIZES_M (on CARLA 1.0 those named "
            f"_1_0_M), and CARLA reports the box of a turned "
            f"prop wrongly; spawn one at yaw 0, read actor.bounding_box.extent and add it"
        )
    half_length, half_width = half_sizes
    tf = actor.get_transform()
    yaw_deg = tf.rotation.yaw
    if half_width > half_length:
        half_length, half_width = half_width, half_length
        yaw_deg += 90.0
    yaw_deg = (yaw_deg + 180.0) % 360.0 - 180.0
    scale = float(actor.attributes.get("scale", "1")) if actor.type_id == STATIC_PROP_MESH_TYPE else 1.0
    offset = carla.Location(x=box.location.x * scale, y=box.location.y * scale, z=box.location.z * scale)
    return tf.transform(offset), yaw_deg, half_length, half_width, box.extent.z


def box_on_lane(center, yaw_deg, half_length, half_width, carla_map, lane_type):
    """True when the box's centre or one of its corners lies on a lane of the carla.LaneType."""
    yaw = math.radians(yaw_deg)
    cos, sin = math.cos(yaw), math.sin(yaw)
    for along, across in ((0.0, 0.0), (1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)):
        dx, dy = along * half_length, across * half_width
        point = carla.Location(x=center.x + cos * dx - sin * dy, y=center.y + sin * dx + cos * dy, z=center.z)
        if carla_map.get_waypoint(point, project_to_road=False, lane_type=lane_type) is not None:
            return True
    return False


def static_prop_row(actor, center, yaw_deg, half_length, half_width, half_height):
    """shadow_ego PARTNER_ROW of a static prop: its box (static_prop_box) as a partner that is neither walker nor
    two-wheeler (the server reads the ground under a partner as z + box z - extent z)."""
    v = actor.get_velocity()
    av = actor.get_angular_velocity()
    acc = actor.get_acceleration()
    state = [center.x, center.y, center.z, yaw_deg, v.x, v.y, v.z, av.z, acc.x, acc.y]
    return state + [0.0, half_length, half_width, half_height, 0.0, 0.0, actor.id]


def open_door_center(actor, door_name):
    """The world location of the centre of CaRL's box of a vehicle's open door, at the height of the vehicle's own
    origin; door_name is the carla.VehicleDoor's name."""
    if door_name not in OPEN_DOOR_SIDES:
        raise RuntimeError(
            f"vehicle {actor.id} ({actor.type_id}): the open door {door_name!r} has no box; known doors: "
            f"{', '.join(sorted(OPEN_DOOR_SIDES))}"
        )
    ahead, right = OPEN_DOOR_SIDES[door_name]
    box = actor.bounding_box
    return actor.get_transform().transform(
        carla.Location(
            x=box.location.x + ahead * OPEN_DOOR_CENTER_ALONG_M,
            y=box.location.y + right * OPEN_DOOR_CENTER_ACROSS_M,
            z=0.0,
        )
    )


def open_door_row(actor, door_name):
    """shadow_ego PARTNER_ROW of a vehicle's open door: CaRL's box of it as a partner of its own, neither walker nor
    two-wheeler, with the vehicle's heading, motion, height and ground. Its id is the vehicle's, negative: no CARLA
    actor has it, and the server keeps a partner's standing time by id."""
    center = open_door_center(actor, door_name)
    state = [center.x, center.y, center.z] + actor_state_row(actor)[3:]  # the vehicle's yaw and motion
    box = actor.bounding_box
    return state + [box.location.z, OPEN_DOOR_EXTENT_ALONG_M, OPEN_DOOR_EXTENT_ACROSS_M, box.extent.z, 0.0, 0.0, -actor.id]


def road_slope(transform, carla_map):
    """The sine of the road's slope in the direction a vehicle points, positive uphill: of the driving lane under it. The
    vehicle's own pitch is its body's on the suspension (CARLA 1.0's Lincoln stands 0.25 degrees nose down, and more
    when it brakes)."""
    lane = carla_map.get_waypoint(transform.location).transform.get_forward_vector()
    yaw = math.radians(transform.rotation.yaw)
    return lane.z * (lane.x * math.cos(yaw) + lane.y * math.sin(yaw)) / math.hypot(lane.x, lane.y)


def driving_waypoint_samples(carla_map):
    """[[x, y, z, right_x, right_y], ...] of CARLA's non-junction driving waypoints."""
    rows = []
    for wp in carla_map.generate_waypoints(OFFSET_CALIBRATION_SPACING_M):
        if wp.is_junction or str(wp.lane_type) != "Driving":
            continue
        loc, right = wp.transform.location, wp.transform.get_right_vector()
        rows.append([loc.x, loc.y, loc.z, right.x, right.y])
    return rows


def light_stop_waypoints(light, carla_map, ego_half_length_m):
    """One waypoint per lane the light's trigger volume spans, advanced to the junction entry: the line
    RunningRedLightTest scores (TrafficLight.get_stop_waypoints sits 10-14 m before it in Town01/02).

    A waypoint the test can never score is left out: one farther from the trigger volume's centre than the ego's
    centre may be (RED_LIGHT_SCORED_RADIUS_M) plus the reach of its tail and of the scored line. Town13 has 50 of
    them at 1,370: the trigger volume reaches over a lane that leaves the junction, and that lane's waypoint advances
    to the next junction (71 m and more away) or the 200 m of MAX_JUNCTION_ADVANCE_STEPS. The server would tie the
    light to the other junction's light there and move its own stop line by that distance."""
    base_transform = light.get_transform()
    trigger = light.trigger_volume
    # CARLA's Transform.transform changes the point it is given: a volume of its own, not `trigger`'s location
    centre = base_transform.transform(light.trigger_volume.location)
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
        reach_m = (
            RED_LIGHT_SCORED_RADIUS_M
            + ego_half_length_m
            + RED_LIGHT_TAIL_BEHIND_M
            + RED_LIGHT_LINE_HALF_LANE_WIDTHS * wp.lane_width
        )
        location = wp.transform.location
        if math.hypot(location.x - centre.x, location.y - centre.y) <= reach_m:
            stop_waypoints.append(wp)
    return stop_waypoints


def light_geometry(lights, carla_map, probe_steps_m, ego_half_length_m):
    """CARLA-frame dicts per light {id, x, y, trigger_x, trigger_y, stop_waypoints: [{x, y, yaw_deg, lane_width,
    backward: [[x, y] per probe step behind], forward: [[x, y, yaw_deg] per non-zero step ahead]}]}; the probe steps
    come from the server's config, and the stop waypoints are those the leaderboard can score with this ego
    (light_stop_waypoints)."""
    geometry = []
    for light in lights:
        location = light.get_location()
        trigger = light.get_transform().transform(light.trigger_volume.location)
        stop_waypoints = []
        for wp in light_stop_waypoints(light, carla_map, ego_half_length_m):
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
    lane: [x, y, z, yaw_deg] of the driving-lane waypoint under the centre, lane_width: that lane's width there}.
    lane_width is not in the reference's message: the policy server's COSIM_STOP_SIGN_LANE_LINES draws the line
    across the lane with it, because CARLA 0.9.15 reports an OpenDRIVE stop sign's trigger volume as a box along the
    world's axes whose extent is turned by the road's direction (src/cosim/cosim_bridge.hpp)."""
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
                "lane_width": waypoint.lane_width,
            }
        )
    return geometry


def lane_before_junction(waypoint):
    """The way back from a waypoint to the end of the lane that leads into its junction (m), 0 for one outside of any;
    None where several lanes lead there, or none."""
    if not waypoint.is_junction:
        return 0.0
    for step in range(1, MAX_STOP_SIGN_STEPS + 1):
        lanes = waypoint.previous(step * STOP_SIGN_STEP_M)
        if len(lanes) != 1:
            return None
        if not lanes[0].is_junction:
            return step * STOP_SIGN_STEP_M
    return None


def map_stop_sign_geometry(carla_map):
    """stop_sign_geometry's dicts for the stop signs of the map's OpenDRIVE file, worked out from the file: one per lane
    that a sign stands at, with the trigger volume CARLA 0.9.15 makes for it (STOP_TRIGGER_*). CARLA 1.0 gives its
    actors of these signs the type traffic.unknown and one default trigger volume each, up to 12 m from the place. On
    Town13 these are the 1,065 signs, each within 0.011 m of 0.9.15's (2026-12-14,
    experiments/scratch/carla_1_0_port/stop_sign_rule2.py)."""
    signs = [
        mark for mark in carla_map.get_all_landmarks_of_type(STOP_SIGN_LANDMARK_TYPE)
        if mark.name != STOP_SIGN_PAINT_NAME
    ]
    geometry, placed = {}, set()
    for mark in signs:  # every road of a junction names its sign again: the lanes before it are the same
        for first, last in mark.get_lane_validities():
            for lane_id in range(min(first, last), max(first, last) + 1):
                at_sign = None if lane_id == 0 else carla_map.get_waypoint_xodr(mark.road_id, lane_id, mark.s)
                if at_sign is None or at_sign.lane_type != carla.LaneType.Driving:
                    continue
                out_of_junction_m = lane_before_junction(at_sign)
                if out_of_junction_m is None:
                    continue
                lanes = at_sign.previous(out_of_junction_m + STOP_TRIGGER_BEFORE_SIGN_M)
                if len(lanes) != 1:
                    continue
                lane = lanes[0]
                placed.add(mark.id)
                location, forward = lane.transform.location, lane.transform.get_forward_vector()
                yaw_deg = math.degrees(math.atan2(forward.y, forward.x))
                geometry.setdefault(
                    (lane.road_id, lane.lane_id, round(lane.s)),
                    {
                        "id": int(mark.id),
                        "center": [location.x, location.y, location.z],
                        "extent": [STOP_TRIGGER_HALF_LENGTH_M, 0.25 * lane.lane_width, STOP_TRIGGER_HALF_HEIGHT_M],
                        "yaw_deg": yaw_deg,
                        "lane": [location.x, location.y, location.z, yaw_deg],
                        "lane_width": lane.lane_width,
                    },
                )
    unplaced = sorted({mark.id for mark in signs} - placed)
    if unplaced:
        raise RuntimeError(f"stop signs without a lane that leads to them: {unplaced}")
    return list(geometry.values())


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
    """What all leaderboards' agents do; the subclasses add their leaderboard's telemetry ground truth, and what the
    leaderboard's own Python and its CARLA have differently."""

    log_prefix = "[carla_agent]"
    has_scenario_runner = True
    doors_can_open = False  # whether this leaderboard's scenarios open vehicle doors (COSIM_OPEN_DOORS)
    prop_half_sizes_m = STATIC_PROP_HALF_SIZES_M  # of its CARLA's props and parked cars
    mesh_half_sizes_m = PARKED_MESH_HALF_SIZES_M

    def setup(self, path_to_conf_file, route_index=None):
        if self.has_scenario_runner and "SCENARIO_RUNNER_ROOT" not in os.environ:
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
        static_props = os.environ.get(STATIC_PROPS_VARIABLE, "0")
        if static_props not in ("0", "1"):
            raise RuntimeError(f"{STATIC_PROPS_VARIABLE}={static_props!r}: set it to 1 (props on a lane are sent) or 0")
        self.static_props = static_props == "1"
        parked_cars = os.environ.get(PARKED_CARS_VARIABLE, "0")
        if parked_cars not in ("0", "1"):
            raise RuntimeError(
                f"{PARKED_CARS_VARIABLE}={parked_cars!r}: set it to 1 (props on a parking lane are sent) or 0"
            )
        self.parked_cars = parked_cars == "1"
        self._static_prop_on_lane = {}  # actor id -> (x, y of the test, on a lane whose props are sent)
        parked_horizon = os.environ.get(PARKED_HORIZON_VARIABLE, "")
        self.parked_horizon_s = None  # parked vehicles are sent at any distance
        if parked_horizon:
            try:
                self.parked_horizon_s = float(parked_horizon)
            except ValueError:
                self.parked_horizon_s = math.nan
            if not (math.isfinite(self.parked_horizon_s) and self.parked_horizon_s > 0.0):
                raise RuntimeError(f"{PARKED_HORIZON_VARIABLE}={parked_horizon!r}: set it to a positive number of seconds")
        self.accel_limit_mps2 = float(os.environ.get(ACCEL_LIMIT_VARIABLE) or DEFAULT_ACCEL_LIMIT_MPS2)
        self._off_driving_lanes = {}  # actor id -> (x, y, yaw of the test, its box touches no driving lane)
        open_doors = os.environ.get(OPEN_DOORS_VARIABLE, "1")
        if open_doors not in ("0", "1"):
            raise RuntimeError(f"{OPEN_DOORS_VARIABLE}={open_doors!r}: set it to 1 (open doors are sent) or 0")
        self.open_doors = open_doors == "1" and self.doors_can_open
        if self.open_doors:
            self._check_open_doors_are_known()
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
        self.vehicle = self._ego_vehicle()
        self.world = self.vehicle.get_world()
        self._prepare_world()
        self.cmap = self.world.get_map()
        town = self.cmap.name.split("/")[-1]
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
            "lights": light_geometry(self.lights, self.cmap, self.light_probe_steps_m, body.extent.x),
            "stop_signs": self._stop_signs(),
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

    def _nearby_partner_rows(self):
        """PARTNER_ROWs of the vehicles and walkers nearest to the ego; among them, each by its own distance, the
        open doors of vehicles (COSIM_OPEN_DOORS, on unless 0), with COSIM_STATIC_PROPS=1 the static props on a
        driving lane and with COSIM_PARKED_CARS=1 those on a parking lane; at most the server's partner slots. With
        COSIM_PARKED_HORIZON_S a parked vehicle out of the ego's reach is left out; one with an open door is none, since
        somebody is at it."""
        ego_loc = self.vehicle.get_location()
        open_doors = {}  # vehicle id -> name of its open door
        candidates = []  # (distance to the ego, PARTNER_KIND_*, actor)
        for a in self.world.get_actors():
            if a.id == self.vehicle.id:
                continue
            is_prop = (self.static_props or self.parked_cars) and a.type_id.startswith(STATIC_PROP_TYPE)
            if not (is_prop or "vehicle" in a.type_id or "walker.pedestrian" in a.type_id):
                continue
            if is_prop and STATIC_PROP_SKIPPED_TYPE in a.type_id:
                continue
            loc = a.get_location()
            # scenario_runner parks pending scenario actors 50-500 m underground at the ego's own waypoint
            if abs(loc.z - ego_loc.z) > self.partner_max_abs_dz_m:
                continue
            candidates.append((loc.distance(ego_loc), PARTNER_KIND_PROP if is_prop else PARTNER_KIND_ACTOR, a))
            door_name = self._open_door_name(a) if self.open_doors and "vehicle" in a.type_id else None
            if door_name is not None:
                open_doors[a.id] = door_name
                door_distance = open_door_center(a, door_name).distance(ego_loc)
                candidates.append((door_distance, PARTNER_KIND_DOOR, a))
        candidates.sort(key=lambda item: item[0])
        parked_reach_m = self._parked_reach_m()
        rows = []
        for distance, kind, a in candidates:
            if len(rows) == self.partner_slots:
                break
            if distance > parked_reach_m and a.id not in open_doors and self._is_parked(a, kind):
                continue
            if kind == PARTNER_KIND_ACTOR:
                rows.append(partner_row(a))
            elif kind == PARTNER_KIND_DOOR:
                rows.append(open_door_row(a, open_doors[a.id]))
            else:
                row = self._static_prop_row(a)
                if row is not None:
                    rows.append(row)
        return rows

    def _parked_reach_m(self):
        """How far the ego could get within COSIM_PARKED_HORIZON_S; any distance without it."""
        if self.parked_horizon_s is None:
            return math.inf
        v = self.vehicle.get_velocity()
        return (math.hypot(v.x, v.y) + 0.5 * self.accel_limit_mps2 * self.parked_horizon_s) * self.parked_horizon_s

    def _is_parked(self, actor, kind):
        """Whether a vehicle, or a prop that is sent as one, stands with its whole box beside the driving lanes: on a
        parking lane, a shoulder or off the road. Nobody who keeps to the lanes meets it. A walker never is. The lane test
        is kept per actor until it moves or turns."""
        if "walker.pedestrian" in actor.type_id:
            return False
        v = actor.get_velocity()
        if math.hypot(v.x, v.y) > PARKED_MAX_SPEED_MPS:
            return False
        if kind == PARTNER_KIND_PROP:
            box = static_prop_box(actor, self.prop_half_sizes_m, self.mesh_half_sizes_m)
            if box is None:
                return False
            center, yaw_deg, half_length, half_width, _ = box
        else:
            tf, extent = actor.get_transform(), actor.bounding_box.extent
            center, yaw_deg = tf.transform(actor.bounding_box.location), tf.rotation.yaw
            half_length, half_width = extent.x, extent.y
        cached = self._off_driving_lanes.get(actor.id)
        moved = cached is None or math.hypot(center.x - cached[0], center.y - cached[1]) > STATIC_PROP_LANE_CACHE_MOVE_M
        if moved or abs(yaw_deg - cached[2]) > PARKED_CACHE_TURN_DEG:
            on_lane = box_on_lane(center, yaw_deg, half_length, half_width, self.cmap, carla.LaneType.Driving)
            cached = (center.x, center.y, yaw_deg, not on_lane)
            self._off_driving_lanes[actor.id] = cached
        return cached[3]

    def _static_prop_row(self, actor):
        """The prop's PARTNER_ROW, or None for a prop without a box and a prop off the lanes whose props are sent
        (COSIM_STATIC_PROPS: driving lanes, COSIM_PARKED_CARS: parking lanes). The lane test is kept per actor until the
        prop moves (a scenario lifts its props from underground into place, and a prop that was hit rolls away)."""
        box = static_prop_box(actor, self.prop_half_sizes_m, self.mesh_half_sizes_m)
        if box is None:
            return None
        center, yaw_deg, half_length, half_width, half_height = box
        cached = self._static_prop_on_lane.get(actor.id)
        if cached is None or math.hypot(center.x - cached[0], center.y - cached[1]) > STATIC_PROP_LANE_CACHE_MOVE_M:
            lane_types = []
            if self.static_props:
                lane_types.append(carla.LaneType.Driving)
            if self.parked_cars:
                lane_types.append(carla.LaneType.Parking)
            on_lane = any(
                box_on_lane(center, yaw_deg, half_length, half_width, self.cmap, kind) for kind in lane_types
            )
            cached = (center.x, center.y, on_lane)
            self._static_prop_on_lane[actor.id] = cached
        return static_prop_row(actor, center, yaw_deg, half_length, half_width, half_height) if cached[2] else None

    def _snapshot(self):
        ego_light = self.vehicle.get_traffic_light()
        return {
            "ego": actor_state_row(self.vehicle),
            "ego_gear": self.vehicle.get_control().gear,
            "partners": self._nearby_partner_rows(),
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
        reply = self.server.request(message)  # shadow env <- CARLA, policy, one dt
        steer, throttle, brake = reply["control"]
        # reverse: only ever true with COSIM_PEDAL_REVERSE=1 (the server's setting). The leaderboards pass it on to the
        # car (they reset manual_gear_shift only), and CARLA then reports gear -1 in the next snapshot's ego_gear
        return carla.VehicleControl(steer=steer, throttle=throttle, brake=brake, reverse=bool(reply["reverse"]))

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

    def _ego_vehicle(self):
        return CarlaDataProvider.get_hero_actor()

    def _stop_signs(self):
        return stop_sign_geometry(self.world, self.cmap)

    def _check_open_doors_are_known(self):
        """Raises where an open door could not be told (only called where doors_can_open)."""
        raise NotImplementedError

    def _open_door_name(self, vehicle):
        """The name of the vehicle's open door, a carla.VehicleDoor's (FL, FR, RL, RR), or None."""
        raise NotImplementedError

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


class CosimAgentServerCriteria(CosimAgent):
    """The telemetry's ground truth is the server's own criteria (src/cosim/cosim_ground_truth.hpp) on what the agent
    measures: the collisions of a collision sensor and the ego's lane situation."""

    def _reset_ground_truth(self):
        self._collision_sensor = None
        self._collision_events = []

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


class CosimAgentLeaderboard1(CosimAgentServerCriteria):
    """Leaderboard 1.0 (carla_garage, CARLA 0.9.10.1)."""

    log_prefix = "[carla_agent_lb1]"
    doors_can_open = False  # CARLA 0.9.10.1 has no doors that open, and carla_garage's scenario_runner no record

    def _prepare_world(self):
        if not self.sensors():  # no camera anywhere: skip the server's spectator rendering
            settings = self.world.get_settings()
            settings.no_rendering_mode = True
            self.world.apply_settings(settings)


class CosimAgentLeaderboard21(CosimAgentServerCriteria):
    """Leaderboard 2.1 (the benchmarking repository, CARLA 1.0): no scenario_runner, CARLA itself knows which doors are
    open, the stop signs come from the map's file (CARLA 1.0 has no traffic.stop on Town13, and the leaderboard, which
    looks for that type, scores none there), and the props are CARLA 1.0's."""

    log_prefix = "[carla_agent_lb21]"
    has_scenario_runner = False
    doors_can_open = True  # the scenario VehicleOpensDoorTwoWays
    prop_half_sizes_m = STATIC_PROP_HALF_SIZES_1_0_M
    mesh_half_sizes_m = PARKED_MESH_HALF_SIZES_1_0_M

    def _ego_vehicle(self):
        from leaderboard.scenariomanager.simulation_data import SimulationData

        egos = [a for a in SimulationData.get_world().get_actors() if a.attributes.get("role_name") == EGO_ROLE_NAME]
        if len(egos) != 1:
            raise RuntimeError(f"{len(egos)} actors with the role name {EGO_ROLE_NAME!r}, not one")
        return egos[0]

    def _stop_signs(self):
        return map_stop_sign_geometry(self.cmap)

    def _snapshot(self):
        snapshot = super()._snapshot()
        # the server's pedal map for CARLA 1.0's car takes the road's pull out of the throttle and the brake
        snapshot["ego_road_slope"] = road_slope(self.vehicle.get_transform(), self.cmap)
        return snapshot

    def _check_open_doors_are_known(self):
        if not hasattr(carla.Vehicle, "is_door_open"):
            raise RuntimeError(f"{OPEN_DOORS_VARIABLE}=1: this CARLA's client has no Vehicle.is_door_open (1.0 has)")

    def _open_door_name(self, vehicle):
        for name in OPEN_DOOR_SIDES:
            if vehicle.is_door_open(getattr(carla.VehicleDoor, name)):
                return name
        return None


class CosimAgentLeaderboard2(CosimAgent):
    """Leaderboard 2.0 (CaRL's original_leaderboard, CARLA 0.9.15): the telemetry's ground truth is CaRL's own
    criteria (CARL_WORK_DIR/team_code) on CARLA's actors, sent as flags per tick."""

    log_prefix = "[carla_agent_lb2]"
    doors_can_open = True  # the scenario VehicleOpensDoorTwoWays

    def _check_open_doors_are_known(self):
        if not isinstance(getattr(CarlaDataProvider, OPEN_DOOR_REGISTRY, None), dict):
            raise RuntimeError(
                f"{OPEN_DOORS_VARIABLE}=1: the CarlaDataProvider of this scenario_runner has no {OPEN_DOOR_REGISTRY} "
                "(CaRL's records there which doors its scenarios opened; CARLA 0.9.15 itself cannot be asked). Set "
                f"{OPEN_DOORS_VARIABLE}=0 to drive without the doors"
            )

    def _open_door_name(self, vehicle):
        door = getattr(CarlaDataProvider, OPEN_DOOR_REGISTRY).get(vehicle.id)  # an entry outlives its vehicle
        return None if door is None else door.name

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
