"""eval/cosim/nuplan_planner.py, nuPlan's planner: what it sends spc_nuplan_server, its server's lifecycle and
failures, nuPlan's map queries, its pickled state.

Moved here with the file on 2026-11-24 from tests/spc/test_nuplan_messages.py, tests/spc/test_nuplan_planner_link.py
and the reference's tests/unit_tests/test_nuplan_bridge_goals.py, test_nuplan_partner_filter.py and
test_nuplan_planner_log_state.py. Every value is read from nuPlan's objects as the reference's planner read it, as
Python floats so that JSON carries them exactly; the objects are stand-ins with the devkit's attributes (the real
objects and the real server: tests/cosim/test_nuplan_planner.cpp, whose goldens hold these messages as the planner
computed them during a run of the reference's planner in nuPlan). The server is a stand-in too (a Python script
speaking server_link's framing, named by NUPLAN_SERVER_BINARY), except for the settings check of the real
spc_nuplan_server when CTest names it (SPC_NUPLAN_SERVER). CaRL is not in the reference's venv: its ActionTrajectory
is a stand-in here unless carl_nuplan can be imported.
"""

import importlib
import importlib.util
import json
import math
import os
import pickle
import stat
import sys
import types
from enum import Enum
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("nuplan")  # the planner's base classes, the partner filter's datatypes
from shapely.geometry import LineString, box

CARL_MODULES = (
    "carl_nuplan",
    "carl_nuplan.planning",
    "carl_nuplan.planning.simulation",
    "carl_nuplan.planning.simulation.trajectory",
    "carl_nuplan.planning.simulation.trajectory.action_trajectory",
)


class StandInActionTrajectory:
    def __init__(self, acceleration, steering_rate, ego_state, raw_action=(), store=None, trajectory_sampling=None):
        self.acceleration, self.steering_rate, self.ego_state = acceleration, steering_rate, ego_state
        self.raw_action, self.trajectory_sampling = list(raw_action), trajectory_sampling


@pytest.fixture
def nuplan_planner(monkeypatch):
    """eval/cosim/nuplan_planner.py imported afresh, with CaRL's ActionTrajectory a stand-in when CaRL is missing."""
    if importlib.util.find_spec("carl_nuplan") is None:
        for name in CARL_MODULES:
            monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
        sys.modules[CARL_MODULES[-1]].ActionTrajectory = StandInActionTrajectory
    monkeypatch.delitem(sys.modules, "nuplan_planner", raising=False)
    module = importlib.import_module("nuplan_planner")
    yield module
    sys.modules.pop("nuplan_planner", None)


# ---- the messages (from tests/spc/test_nuplan_messages.py)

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


def test_the_settings_are_the_servers_keys_with_absolute_folders(nuplan_planner, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    settings = nuplan_planner.server_settings("bins", "cache", 64.0, 1, "1.5", 2, 2, 0.8, 0, 1, 0.95, None, None, 800, 0)
    assert tuple(settings) == nuplan_planner.SERVER_SETTINGS
    assert settings["city_bin_dir"] == str(tmp_path / "bins") and settings["bin_cache_dir"] == str(tmp_path / "cache")
    assert settings["obs_html_dir"] == "" and settings["env_overrides"] == {}
    assert settings["num_agents"] == 64 and settings["sliding_goal_window"] is True
    assert settings["startup_jerk_cap_seconds"] == 1.5 and settings["obs_html_render"] is False
    assert json.loads(json.dumps(settings)) == settings


def test_the_ego_row_is_the_planners_reads_of_an_ego_state(nuplan_planner):
    row = nuplan_planner.ego_state_row(_ego_state())
    assert row == [100.0, 200.0, 0.5, 4.25, -0.75, 0.125, 0.0625, 1_000_000]
    assert isinstance(row[-1], int)


def test_the_scenario_names_the_city_bin_and_the_vehicle(nuplan_planner):
    scenario = SimpleNamespace(token="abc", database_interval=0.1, get_number_of_iterations=lambda: 150)
    setup = nuplan_planner.scenario_setup(scenario, SimpleNamespace(map_name="us-pa-pittsburgh-hazelwood.gpkg"), _ego_state())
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


def test_objects_keep_the_devkit_order_and_say_which_the_shadow_env_takes(nuplan_planner):
    lane_map = LaneMap()
    static_on_lane = {}
    objects = [
        _obj("VEHICLE", "v", 50.0),
        _obj("TRAFFIC_CONE", "on_lane", -5.0, velocity=None),
        _obj("TRAFFIC_CONE", "off_road", 20.0, velocity=None),
        _obj("PEDESTRIAN", "p", 60.0, velocity=(0.0, 0.1)),
        _obj("EGO", "other", 70.0),  # a type the partner filter never keeps
    ]
    rows = nuplan_planner.object_rows(objects, lane_map, static_on_lane)
    assert [row[0] for row in rows] == ["v", "on_lane", "off_road", "p", "other"]
    assert [row[-1] for row in rows] == [True, True, False, True, False]
    assert rows[0] == ["v", "VEHICLE", 50.0, 0.0, 0.25, 3.0, 4.0, 5.0, 0.4, 0.4, True]
    assert rows[1][5:8] == [0.0, 0.0, 0.0]  # no velocity: zeros, as the reference's planner read it
    assert rows[3][7] == math.hypot(0.0, 0.1)
    # the lane test of a static track is cached per token, as the reference's planner cached it
    queries = lane_map.queries
    nuplan_planner.object_rows(objects, lane_map, static_on_lane)
    assert lane_map.queries == queries and static_on_lane == {"on_lane": True, "off_road": False}


def test_the_history_leaves_out_the_current_observation(nuplan_planner):
    history = SimpleNamespace(observations=[
        SimpleNamespace(tracked_objects=[_obj("VEHICLE", "a", 1.0)]),
        SimpleNamespace(tracked_objects=[_obj("VEHICLE", "a", 2.0), _obj("TRAFFIC_CONE", "c", 3.0, velocity=None)]),
        SimpleNamespace(tracked_objects=[_obj("VEHICLE", "now", 4.0)]),
    ])
    assert nuplan_planner.history_rows(history) == [[["a", 5.0]], [["a", 5.0], ["c", 0.0]]]


def test_lights_and_logged_ego(nuplan_planner):
    lights = [SimpleNamespace(lane_connector_id=18359, status=FakeStatus.RED),
              SimpleNamespace(lane_connector_id="7", status=FakeStatus.GREEN)]
    assert nuplan_planner.light_rows(lights) == [["18359", "RED"], ["7", "GREEN"]]
    scenario = SimpleNamespace(get_number_of_iterations=lambda: 2,
                               get_ego_state_at_iteration=lambda i: _ego_state(x=100.0 + i))
    assert nuplan_planner.logged_ego_rows(scenario) == [[100.0, 200.0, 0.5, 5.176, 2.297], [101.0, 200.0, 0.5, 5.176, 2.297]]


def test_a_step_message_holds_the_current_state(nuplan_planner):
    current_input = SimpleNamespace(
        iteration=SimpleNamespace(index=7),
        history=SimpleNamespace(current_state=(_ego_state(), SimpleNamespace(tracked_objects=[_obj("VEHICLE", "v", 50.0)]))),
        traffic_light_data=[SimpleNamespace(lane_connector_id=1, status=FakeStatus.GREEN)],
    )
    step = nuplan_planner.step_message(current_input, LaneMap(), {})
    assert step["type"] == "step" and step["iteration"] == 7
    assert step["ego"][0] == 100.0 and step["objects"][0][0] == "v" and step["lights"] == [["1", "GREEN"]]
    assert json.loads(json.dumps(step)) == step


def test_the_protocol_is_written_out_in_the_module(nuplan_planner):
    text = Path(nuplan_planner.__file__).read_text()
    for kind in ("config", "setup", "setup_done", "registration", "registered", "init", "ready", "step", "command",
                 "finish", "done", "error"):
        assert f'"{kind}"' in text, kind


# ---- the server's lifecycle and failures (from tests/spc/test_nuplan_planner_link.py)

FAKE_SERVER = r'''
import json, os, socket, struct, sys

def send(sock, message):
    payload = json.dumps(message).encode()
    sock.sendall(struct.pack("!I", len(payload)) + payload)

def receive(sock):
    header = b""
    while len(header) < 4:
        chunk = sock.recv(4 - len(header))
        if not chunk:
            return None
        header += chunk
    (length,) = struct.unpack("!I", header)
    payload = b""
    while len(payload) < length:
        payload += sock.recv(length - len(payload))
    return json.loads(payload)

log = os.environ["FAKE_SERVER_LOG"]
arguments = sys.argv[1:]
if arguments[0] == "--check-settings":
    with open(log + ".settings", "a") as out:
        out.write(arguments[1] + "\n")
    if os.environ.get("FAKE_SETTINGS_ERROR"):
        sys.stderr.write(os.environ["FAKE_SETTINGS_ERROR"] + "\n")
        sys.exit(1)
    sys.exit(0)
options = dict(zip(arguments[::2], arguments[1::2]))
with open(log + ".pid", "w") as out:
    out.write(str(os.getpid()))
sock = socket.socket(fileno=int(options["--socket-fd"]))
send(sock, {"type": "config"})
while True:
    message = receive(sock)
    if message is None:
        with open(log, "a") as out:
            out.write("closed\n")
        break
    with open(log, "a") as out:
        out.write(message["type"] + " " + options["--scenario-tag"] + " " + options["--checkpoint"] + "\n")
    kind = message["type"]
    if kind == "setup":
        send(sock, {"type": "setup_done", "goal_min_ahead_m": 15.0,
                    "registration_needed": os.environ.get("FAKE_REGISTRATION") == "1"})
    elif kind == "registration":
        send(sock, {"type": "registered"})
    elif kind == "init":
        send(sock, {"type": "ready", "goal_min_ahead_m_seen": message["goal_min_ahead_m"]})
    elif kind == "step":
        if str(message["iteration"]) == os.environ.get("FAKE_FAIL_AT_STEP"):
            send(sock, {"type": "error", "message": "the stand-in fails here"})
            break
        send(sock, {"type": "command", "accel": 0.5, "steering_rate": -0.25, "action": [0.125, -0.375]})
    elif kind == "finish":
        send(sock, {"type": "done"})
        break
'''


@pytest.fixture
def planner_module(nuplan_planner, monkeypatch, tmp_path):
    module = nuplan_planner
    server = tmp_path / "fake_spc_nuplan_server"
    server.write_text(f"#!{sys.executable}\n" + FAKE_SERVER)
    server.chmod(server.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("NUPLAN_SERVER_BINARY", str(server))
    monkeypatch.setenv("FAKE_SERVER_LOG", str(tmp_path / "server.log"))
    for name in ("FAKE_REGISTRATION", "FAKE_FAIL_AT_STEP", "FAKE_SETTINGS_ERROR", "NUPLAN_RECORD_DIR"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(module, "_checked_settings", set())
    # small messages in place of the map queries (tested above)
    monkeypatch.setattr(module, "init_message",
                        lambda *args, **kwargs: {"type": "init", "goal_min_ahead_m": args[5]})
    monkeypatch.setattr(module, "step_message",
                        lambda current_input, map_api, cache: {"type": "step", "iteration": current_input.iteration.index})
    monkeypatch.setattr(module, "registration_message", lambda map_api: {"type": "registration"})
    return module


def _link_ego_state():
    vehicle = SimpleNamespace(wheel_base=3.089, rear_axle_to_center=1.461)
    return SimpleNamespace(car_footprint=SimpleNamespace(length=5.176, width=2.297, vehicle_parameters=vehicle))


class StandInScenario:
    """The scenario attributes the planner reads; a class, so that the planner pickles (nuPlan pickles it)."""

    token = "tok"
    database_interval = 0.1

    def get_number_of_iterations(self):
        return 150


def _planner(module, tmp_path, **kwargs):
    scenario = StandInScenario()
    planner = module.OpenGigaFlowPlanner(
        checkpoint_path="/runs/x/final_model.safetensors", bin_cache_dir=str(tmp_path / "cache"),
        city_bin_dir=str(tmp_path / "bins"), scenario=scenario, **kwargs,
    )
    planner.initialize(SimpleNamespace(map_api=SimpleNamespace(map_name="us-pa-pittsburgh-hazelwood")))
    return planner


def _input(iteration):
    return SimpleNamespace(iteration=SimpleNamespace(index=iteration),
                           history=SimpleNamespace(current_state=(_link_ego_state(), None)), traffic_light_data=[])


def _log(tmp_path):
    return (tmp_path / "server.log").read_text().splitlines()


def test_a_scenario_starts_its_server_and_ends_it(planner_module, tmp_path):
    planner = _planner(planner_module, tmp_path)
    checked = (tmp_path / "server.log.settings").read_text().splitlines()
    assert len(checked) == 1 and json.loads(checked[0]) == planner._settings
    _planner(planner_module, tmp_path)  # the same settings again: checked once per process
    assert len((tmp_path / "server.log.settings").read_text().splitlines()) == 1

    first = planner.compute_planner_trajectory(_input(0))
    second = planner.compute_planner_trajectory(_input(1))
    for trajectory in (first, second):
        assert (trajectory.acceleration, trajectory.steering_rate, trajectory.raw_action) == (0.5, -0.25, [0.125, -0.375])
    assert first.trajectory_sampling.num_poses == 80 and first.trajectory_sampling.interval_length == 0.1
    planner.generate_planner_report()
    assert planner._link is None
    assert [line.split()[0] for line in _log(tmp_path)] == ["setup", "init", "step", "step", "finish"]
    assert _log(tmp_path)[0].split()[1:] == ["tok", "/runs/x/final_model.safetensors"]


def test_a_city_bin_without_an_origin_gets_the_registration(planner_module, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_REGISTRATION", "1")
    planner = _planner(planner_module, tmp_path)
    planner.compute_planner_trajectory(_input(0))
    planner.generate_planner_report()
    assert [line.split()[0] for line in _log(tmp_path)] == ["setup", "registration", "init", "step", "finish"]


def test_an_error_answer_ends_the_server_at_once(planner_module, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_FAIL_AT_STEP", "1")
    planner = _planner(planner_module, tmp_path)
    planner.compute_planner_trajectory(_input(0))
    with pytest.raises(RuntimeError, match="the stand-in fails here"):
        planner.compute_planner_trajectory(_input(1))
    assert planner._link is None
    pid = int((tmp_path / "server.log.pid").read_text())
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)  # the link waited for the server's exit


def test_a_failed_call_closes_the_socket_so_the_server_ends(planner_module, tmp_path, monkeypatch):
    planner = _planner(planner_module, tmp_path)
    planner.compute_planner_trajectory(_input(0))

    def broken(*args):
        raise KeyError("a map query failed")

    monkeypatch.setattr(planner_module, "step_message", broken)
    with pytest.raises(KeyError):
        planner.compute_planner_trajectory(_input(1))
    assert planner._link is None
    assert _log(tmp_path)[-1] == "closed"


def test_the_pickled_planner_carries_no_server(planner_module, tmp_path):
    planner = _planner(planner_module, tmp_path)
    planner.compute_planner_trajectory(_input(0))
    restored = pickle.loads(pickle.dumps(planner))
    assert restored._link is None and planner._link is not None
    assert restored._settings == planner._settings
    planner.generate_planner_report()


def test_settings_the_server_refuses_fail_the_planner_before_any_scenario(planner_module, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_SETTINGS_ERROR", "bicycle_min_speed_mps must be within [-2.0, 0], got 0.5")
    with pytest.raises(ValueError, match=r"bicycle_min_speed_mps must be within \[-2.0, 0\], got 0.5"):
        _planner(planner_module, tmp_path, bicycle_min_speed_mps=0.5)
    with pytest.raises(ValueError, match="runs the policy on the CPU"):
        _planner(planner_module, tmp_path, device="cuda")
    monkeypatch.delenv("NUPLAN_SERVER_BINARY")
    monkeypatch.delenv("FAKE_SETTINGS_ERROR")
    with pytest.raises(FileNotFoundError, match="NUPLAN_SERVER_BINARY"):
        _planner(planner_module, tmp_path, vru_size_pad_m=0.5)


@pytest.mark.skipif(not os.environ.get("SPC_NUPLAN_SERVER"), reason="SPC_NUPLAN_SERVER (set by CTest) names no program")
def test_the_real_server_checks_the_planners_default_settings(planner_module, tmp_path, monkeypatch):
    monkeypatch.setenv("NUPLAN_SERVER_BINARY", os.environ["SPC_NUPLAN_SERVER"])
    _planner(planner_module, tmp_path)
    with pytest.raises(ValueError, match="bicycle_center_accel_cap_margin must be in"):
        _planner(planner_module, tmp_path, bicycle_center_accel_cap_margin=1.5)
    assert Path(os.environ["SPC_NUPLAN_SERVER"]).name == "spc_nuplan_server"


# ---- nuPlan's map: route goals (from the reference's tests/unit_tests/test_nuplan_bridge_goals.py)


class _BlockMap:
    """Route blocks along x: A [0,40] (ego inside), B [40,60], C [60,70], D an L-bend whose centroid is off-polygon."""

    def __init__(self):
        from shapely.geometry import Polygon

        def block(polygon, lane_xy):
            path = [SimpleNamespace(x=x, y=y) for x, y in lane_xy]
            return SimpleNamespace(
                polygon=polygon, interior_edges=[SimpleNamespace(baseline_path=SimpleNamespace(discrete_path=path))]
            )

        self.blocks = {
            "A": block(Polygon([(0, 0), (40, 0), (40, 4), (0, 4)]), [(0, 2), (40, 2)]),
            "B": block(Polygon([(40, 0), (60, 0), (60, 4), (40, 4)]), [(40, 2), (60, 2)]),
            "C": block(Polygon([(60, 0), (70, 0), (70, 4), (60, 4)]), [(60, 2), (70, 2)]),
            "D": block(
                Polygon([(70, 0), (110, 0), (110, 4), (74, 4), (74, 40), (70, 40)]),
                [(72, 2), (108, 2), (72, 20), (72, 38)],
            ),
        }

    def get_map_object(self, block_id, layer):
        block = self.blocks.get(block_id)
        if block is not None:
            block.id = block_id
        return block


def test_roadblock_centroid_goals_skip_behind_thin_and_snap_off_polygon_centroids(nuplan_planner):
    map_api = _BlockMap()
    goals = nuplan_planner.roadblock_centroid_goals(
        map_api, ["A", "B", "C", "D"], 30.0, 2.0, 0.0, min_spacing=20.0, min_ahead_m=15.0
    )
    centroid_d = map_api.blocks["D"].polygon.centroid
    assert not map_api.blocks["D"].polygon.contains(centroid_d)
    lane_d = np.array([(72, 2), (108, 2), (72, 20), (72, 38)], dtype=np.float64)
    snapped_d = lane_d[np.argmin(np.hypot(lane_d[:, 0] - centroid_d.x, lane_d[:, 1] - centroid_d.y))]
    # A's centroid (20, 2) is behind the ego, C's (65, 2) is 15 m past B's (50, 2): both dropped
    np.testing.assert_allclose(goals, [[50.0, 2.0], snapped_d])


def test_roadblock_centroid_goals_follow_the_route_through_turns(nuplan_planner):
    """Only the ego block's centroid is heading-gated: a route turning back after B keeps its goals, a loop revisits."""
    map_api = _BlockMap()
    goals = nuplan_planner.roadblock_centroid_goals(
        map_api, ["A", "B", "A", "B"], 30.0, 2.0, 0.0, min_spacing=10.0, min_ahead_m=15.0
    )
    np.testing.assert_allclose(goals, [[50.0, 2.0], [20.0, 2.0], [50.0, 2.0]])


def test_roadblock_centroid_goals_start_at_the_nearest_block_and_empty_without_blocks(nuplan_planner):
    goals = nuplan_planner.roadblock_centroid_goals(_BlockMap(), ["A", "B", "C"], 45.0, 9.0, 0.0, min_spacing=10.0, min_ahead_m=2.0)
    np.testing.assert_allclose(goals, [[50.0, 2.0], [65.0, 2.0]])  # ego beside B: A is never visited
    assert nuplan_planner.roadblock_centroid_goals(
        _BlockMap(), ["nope"], 0.0, 0.0, 0.0, min_spacing=20.0, min_ahead_m=15.0
    ).shape == (0, 2)


def test_extend_route_past_loop_cut_appends_the_logged_remainder(nuplan_planner):
    assert nuplan_planner.extend_route_past_loop_cut(["1", "2", "3"], ["1", "2", "3", "4", "2", "5"]) == [
        "1",
        "2",
        "3",
        "4",
        "2",
        "5",
    ]
    assert nuplan_planner.extend_route_past_loop_cut(["9", "1", "2"], ["1", "2", "3"]) == [
        "9",
        "1",
        "2",
        "3",
    ]  # prepended start fix
    assert nuplan_planner.extend_route_past_loop_cut(["1", "2"], ["1", "2"]) == ["1", "2"]
    assert nuplan_planner.extend_route_past_loop_cut([], ["1"]) == []


# ---- nuPlan's map: the static objects on lanes (the reference's tests/unit_tests/test_nuplan_partner_filter.py)


class FilterType(Enum):
    VEHICLE = 0
    PEDESTRIAN = 1
    BICYCLE = 2
    TRAFFIC_CONE = 3
    BARRIER = 4
    GENERIC_OBJECT = 6
    EGO = 7


def _filter_obj(type_name, token, x=0.0, y=0.0, length=0.4, width=0.4):
    """Axis-aligned box: length along x, width along y."""
    geometry = box(x - length / 2, y - width / 2, x + length / 2, y + width / 2)
    return SimpleNamespace(
        tracked_object_type=FilterType[type_name],
        track_token=token,
        center=SimpleNamespace(x=x, y=y),
        box=SimpleNamespace(length=length, width=width, geometry=geometry),
    )


class ConnectorWithoutPolygon:
    """Devkit lane connector whose scaled-width polygon row is missing: .polygon asserts."""

    def __init__(self, centerline):
        self.centerline = centerline

    @property
    def polygon(self):
        raise AssertionError("Could not find the desired key")


class ProximityMap:
    """Devkit proximity semantics: the square query patch meets lane polygons but lane-connector centerlines."""

    def __init__(self, lane_polygons, connectors=()):
        self.lanes = [SimpleNamespace(polygon=p) for p in lane_polygons]
        self.connectors = [
            c if isinstance(c, ConnectorWithoutPolygon) else SimpleNamespace(polygon=c[0], centerline=c[1])
            for c in connectors
        ]
        self.queries = 0

    def get_proximal_map_objects(self, point, radius, layers):
        self.queries += 1
        patch = box(point.x - radius, point.y - radius, point.x + radius, point.y + radius)
        result = {}
        for layer in layers:
            if layer.name == "LANE":
                result[layer] = [lane for lane in self.lanes if lane.polygon.intersects(patch)]
            else:
                result[layer] = [c for c in self.connectors if c.centerline.intersects(patch)]
        return result


LANE = box(-10.0, -2.0, 0.0, 2.0)  # right lane edge at x = 0
CONNECTOR = box(19.0, -1.0, 21.0, 1.0)
CONNECTOR_CENTERLINE = LineString([(19.0, 0.0), (21.0, 0.0)])


def test_moving_agents_kept_static_off_road_dropped(nuplan_planner):
    objs = [
        _filter_obj("VEHICLE", "v1", 50.0),
        _filter_obj("PEDESTRIAN", "p1", 60.0),
        _filter_obj("BICYCLE", "b1", 70.0),
        _filter_obj("TRAFFIC_CONE", "c_on_lane", -5.0),
        _filter_obj("GENERIC_OBJECT", "g_protruding", 1.0, length=2.3, width=1.7),  # center 1 m off the lane, box reaches in
        _filter_obj("TRAFFIC_CONE", "c_off", 1.0),
        _filter_obj("BARRIER", "bar_end_reaches", 1.9, length=4.0, width=0.5),  # only the far end overlaps the lane
        _filter_obj("GENERIC_OBJECT", "g_on_connector", 20.0),
        _filter_obj("EGO", "ego", 0.0),
    ]
    map_api = ProximityMap([LANE], [(CONNECTOR, CONNECTOR_CENTERLINE)])
    cache = {}
    kept = nuplan_planner.partner_tracked_objects(objs, map_api, cache)
    assert [o.track_token for o in kept] == [
        "v1",
        "p1",
        "b1",
        "c_on_lane",
        "g_protruding",
        "bar_end_reaches",
        "g_on_connector",
    ]
    assert cache == {
        "c_on_lane": True,
        "g_protruding": True,
        "c_off": False,
        "bar_end_reaches": True,
        "g_on_connector": True,
    }
    assert map_api.queries == 5


def test_static_verdict_is_cached_per_track(nuplan_planner):
    objs = [_filter_obj("TRAFFIC_CONE", "c1", -1.0), _filter_obj("GENERIC_OBJECT", "g1", 9.0)]
    map_api = ProximityMap([LANE])
    cache = {}
    nuplan_planner.partner_tracked_objects(objs, map_api, cache)
    nuplan_planner.partner_tracked_objects(objs, map_api, cache)
    assert map_api.queries == 2
    assert [o.track_token for o in nuplan_planner.partner_tracked_objects(objs, map_api, cache)] == ["c1"]


def test_static_inside_a_connector_away_from_its_centerline_is_kept(nuplan_planner):
    """A 0.3 m patch around a cone 0.8 m off the centerline never reached the connector (run 390 regression)."""
    objs = [_filter_obj("TRAFFIC_CONE", "c_edge", 20.0, 0.8), _filter_obj("TRAFFIC_CONE", "c_outside", 20.0, 1.5)]
    kept = nuplan_planner.partner_tracked_objects(objs, ProximityMap([], [(CONNECTOR, CONNECTOR_CENTERLINE)]), {})
    assert [o.track_token for o in kept] == ["c_edge"]


def test_connector_without_polygon_row_is_skipped(nuplan_planner):
    objs = [_filter_obj("TRAFFIC_CONE", "c1", 30.0)]
    map_api = ProximityMap([], [ConnectorWithoutPolygon(LineString([(29.0, 0.0), (31.0, 0.0)]))])
    assert nuplan_planner.partner_tracked_objects(objs, map_api, {}) == []


# ---- the pickled state (from the reference's tests/unit_tests/test_nuplan_planner_log_state.py)

WEIGHT_BYTES = 1 << 20


def test_pickled_planner_drops_its_runtime_state(nuplan_planner):
    planner = nuplan_planner.OpenGigaFlowPlanner.__new__(nuplan_planner.OpenGigaFlowPlanner)
    planner.__dict__.update({"_checkpoint_path": "model.pt", "_arch": {"num_agents": 2}})
    planner.__dict__.update({name: {"weights": bytes(WEIGHT_BYTES)} for name in nuplan_planner.LOG_EXCLUDED_STATE})
    pickled = pickle.dumps(planner)
    assert len(pickled) < WEIGHT_BYTES
    restored = pickle.loads(pickled)
    assert all(getattr(restored, name) is None for name in nuplan_planner.LOG_EXCLUDED_STATE)
    assert restored._checkpoint_path == "model.pt" and restored._arch == {"num_agents": 2}
    assert all(getattr(planner, name) is not None for name in nuplan_planner.LOG_EXCLUDED_STATE)
