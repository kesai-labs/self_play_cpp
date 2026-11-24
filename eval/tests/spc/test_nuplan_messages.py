"""opengigaflow/ocean/cosim/nuplan/messages.py: what the nuPlan planner sends spc_nuplan_server.

Every value is read from nuPlan's objects as the reference's planner read it (planner.py and nuplan_bridge.py at
eval/REFERENCE_COMMIT), as Python floats so that JSON carries them exactly; the objects here are stand-ins with the
devkit's attributes. The real objects and the real server: tests/cosim/test_nuplan_planner.cpp, whose goldens hold
these messages as the thin planner computed them during a run of the reference's planner in nuPlan.
"""

import json
import math
from enum import Enum
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("nuplan")  # the partner filter imports nuPlan's datatypes
from shapely.geometry import box

from opengigaflow.ocean.cosim.nuplan import messages


class FakeType(Enum):
    VEHICLE = 0
    PEDESTRIAN = 1
    TRAFFIC_CONE = 3
    EGO = 7


class FakeStatus(Enum):
    RED = 0
    GREEN = 2


def _ego_state(x=100.0, y=200.0, heading=0.5, time_us=1_000_000):
    vehicle = SimpleNamespace(wheel_base=3.089, rear_axle_to_center=1.461)
    return SimpleNamespace(
        center=SimpleNamespace(x=x, y=y, heading=heading),
        dynamic_car_state=SimpleNamespace(
            rear_axle_velocity_2d=SimpleNamespace(x=4.25),
            rear_axle_acceleration_2d=SimpleNamespace(x=-0.75),
            angular_velocity=0.125,
        ),
        tire_steering_angle=0.0625,
        time_point=SimpleNamespace(time_us=time_us),
        car_footprint=SimpleNamespace(length=5.176, width=2.297, vehicle_parameters=vehicle),
    )


def _obj(type_name, token, x, y=0.0, velocity=(3.0, 4.0)):
    geometry = box(x - 0.2, y - 0.2, x + 0.2, y + 0.2)
    obj = SimpleNamespace(
        tracked_object_type=FakeType[type_name],
        track_token=token,
        center=SimpleNamespace(x=x, y=y, heading=0.25),
        box=SimpleNamespace(length=0.4, width=0.4, geometry=geometry),
    )
    if velocity is not None:
        obj.velocity = SimpleNamespace(x=velocity[0], y=velocity[1])
    return obj


class LaneMap:
    """One lane polygon around x in [-10, 0]; nuPlan's proximity query semantics for lanes."""

    def __init__(self):
        self.lane = SimpleNamespace(polygon=box(-10.0, -2.0, 0.0, 2.0))
        self.queries = 0

    def get_proximal_map_objects(self, point, radius, layers):
        self.queries += 1
        patch = box(point.x - radius, point.y - radius, point.x + radius, point.y + radius)
        return {layer: ([self.lane] if layer.name == "LANE" and self.lane.polygon.intersects(patch) else [])
                for layer in layers}


def test_the_settings_are_the_servers_keys_with_absolute_folders(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    settings = messages.server_settings("bins", "cache", 64.0, 1, "1.5", 2, 2, 0.8, 0, 1, 0.95, None, None, 800, 0)
    assert tuple(settings) == messages.SERVER_SETTINGS
    assert settings["city_bin_dir"] == str(tmp_path / "bins") and settings["bin_cache_dir"] == str(tmp_path / "cache")
    assert settings["obs_html_dir"] == "" and settings["env_overrides"] == {}
    assert settings["num_agents"] == 64 and settings["sliding_goal_window"] is True
    assert settings["startup_jerk_cap_seconds"] == 1.5 and settings["obs_html_render"] is False
    assert json.loads(json.dumps(settings)) == settings


def test_the_ego_row_is_the_planners_reads_of_an_ego_state():
    row = messages.ego_state_row(_ego_state())
    assert row == [100.0, 200.0, 0.5, 4.25, -0.75, 0.125, 0.0625, 1_000_000]
    assert isinstance(row[-1], int)


def test_the_scenario_names_the_city_bin_and_the_vehicle():
    scenario = SimpleNamespace(token="abc", database_interval=0.1, get_number_of_iterations=lambda: 150)
    setup = messages.scenario_setup(scenario, SimpleNamespace(map_name="us-pa-pittsburgh-hazelwood.gpkg"), _ego_state())
    assert setup == {
        "map_name": "us-pa-pittsburgh-hazelwood",
        "token": "abc",
        "database_interval": 0.1,
        "iterations": 150,
        "length_m": 5.176,
        "width_m": 2.297,
        "wheel_base_m": 3.089,
        "rear_axle_to_center_m": 1.461,
    }


def test_objects_keep_the_devkit_order_and_say_which_the_shadow_env_takes():
    lane_map = LaneMap()
    static_on_lane = {}
    objects = [
        _obj("VEHICLE", "v", 50.0),
        _obj("TRAFFIC_CONE", "on_lane", -5.0, velocity=None),
        _obj("TRAFFIC_CONE", "off_road", 20.0, velocity=None),
        _obj("PEDESTRIAN", "p", 60.0, velocity=(0.0, 0.1)),
        _obj("EGO", "other", 70.0),  # a type the partner filter never keeps
    ]
    rows = messages.object_rows(objects, lane_map, static_on_lane)
    assert [row[0] for row in rows] == ["v", "on_lane", "off_road", "p", "other"]
    assert [row[-1] for row in rows] == [True, True, False, True, False]
    assert rows[0] == ["v", "VEHICLE", 50.0, 0.0, 0.25, 3.0, 4.0, 5.0, 0.4, 0.4, True]
    assert rows[1][5:8] == [0.0, 0.0, 0.0]  # no velocity: zeros, as the reference's planner read it
    assert rows[3][7] == math.hypot(0.0, 0.1)
    # the lane test of a static track is cached per token, as the reference's planner cached it
    queries = lane_map.queries
    messages.object_rows(objects, lane_map, static_on_lane)
    assert lane_map.queries == queries and static_on_lane == {"on_lane": True, "off_road": False}


def test_the_history_leaves_out_the_current_observation():
    history = SimpleNamespace(observations=[
        SimpleNamespace(tracked_objects=[_obj("VEHICLE", "a", 1.0)]),
        SimpleNamespace(tracked_objects=[_obj("VEHICLE", "a", 2.0), _obj("TRAFFIC_CONE", "c", 3.0, velocity=None)]),
        SimpleNamespace(tracked_objects=[_obj("VEHICLE", "now", 4.0)]),
    ])
    assert messages.history_rows(history) == [[["a", 5.0]], [["a", 5.0], ["c", 0.0]]]


def test_lights_and_logged_ego():
    lights = [SimpleNamespace(lane_connector_id=18359, status=FakeStatus.RED),
              SimpleNamespace(lane_connector_id="7", status=FakeStatus.GREEN)]
    assert messages.light_rows(lights) == [["18359", "RED"], ["7", "GREEN"]]
    scenario = SimpleNamespace(get_number_of_iterations=lambda: 2,
                               get_ego_state_at_iteration=lambda i: _ego_state(x=100.0 + i))
    assert messages.logged_ego_rows(scenario) == [[100.0, 200.0, 0.5, 5.176, 2.297], [101.0, 200.0, 0.5, 5.176, 2.297]]


def test_a_step_message_holds_the_current_state():
    current_input = SimpleNamespace(
        iteration=SimpleNamespace(index=7),
        history=SimpleNamespace(current_state=(_ego_state(), SimpleNamespace(tracked_objects=[_obj("VEHICLE", "v", 50.0)]))),
        traffic_light_data=[SimpleNamespace(lane_connector_id=1, status=FakeStatus.GREEN)],
    )
    step = messages.step_message(current_input, LaneMap(), {})
    assert step["type"] == "step" and step["iteration"] == 7
    assert step["ego"][0] == 100.0 and step["objects"][0][0] == "v" and step["lights"] == [["1", "GREEN"]]
    assert json.loads(json.dumps(step)) == step


def test_the_protocol_is_written_out_in_the_module():
    text = Path(messages.__file__).read_text()
    for kind in ("config", "setup", "setup_done", "registration", "registered", "init", "ready", "step", "command",
                 "finish", "done", "error"):
        assert f'"{kind}"' in text, kind
