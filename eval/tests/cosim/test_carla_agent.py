"""eval/cosim/carla_agent.py, the agent of both CARLA leaderboards, without CARLA.

The agent merged the two agents eval/opengigaflow/ocean/cosim/carla/{lb1/,}leaderboard_agent.py (2026-11-24). On the
stand-in world of carla_stub.py, driven the way each leaderboard drives an agent, it must do exactly what those did
(tests/golden/cosim/carla_agent_messages.json; the file was first written by tools/export_carla_agent_goldens.py
from commit 5fb450d, removed 2026-11-25; in the golden update mode, SPC_UPDATE_GOLDENS=1 and
tools/regenerate_goldens.sh, each case writes its entry from what this agent does): the same
route and tick messages to the server, the same controls back to the leaderboard, the same changes to the world
(rendering switched off, the collision sensor, CaRL's detectors, the chase-camera video), in four cases: each
leaderboard plain, and with telemetry and the camera. Plus: the leaderboard must be named, and the agent and its link
import nothing beyond CARLA's API, numpy and the standard library, in Python 3.7's grammar (carla_garage's env).

Not in the replaced agents: COSIM_STATIC_PROPS=1 adds the static props on a driving lane to a tick's partners, and on
Leaderboard 2.0 the open door of a vehicle is a partner of its own unless COSIM_OPEN_DOORS=0. And one difference in
the golden cases themselves (2026-12-10, written by the golden update mode): the route message leaves out the stop
waypoints the leaderboard cannot score, 3 of the stand-in world's 5 (light_stop_waypoints).
"""

import ast
import json
import math
import os
import subprocess
from pathlib import Path

import carla_stub
import pytest

EVAL_ROOT = Path(__file__).resolve().parents[2]
COSIM_DIR = EVAL_ROOT / "cosim"
AGENT = COSIM_DIR / "carla_agent.py"
GOLDEN = EVAL_ROOT.parent / "tests" / "golden" / "cosim" / "carla_agent_messages.json"
GARAGE_PYTHON = Path.home() / "miniconda3" / "envs" / "garage" / "bin" / "python"  # carla_garage's Python 3.7
# what the agent and the link may import: CARLA's and the leaderboards' modules, numpy, the standard library, the link;
# lazily OpenCV (the chase camera), shapely and CaRL's criteria (Leaderboard 2.0 telemetry)
ALLOWED_IMPORTS = {
    "carla", "numpy", "leaderboard.autoagents", "srunner.scenariomanager.carla_data_provider", "server_link", "cv2",
    "shapely.geometry", "reward.criteria.collision", "reward.criteria.outside_route_lanes",
    "reward.criteria.run_stop_sign2", "birds_eye_view.traffic_light",
    "json", "math", "os", "re", "socket", "struct", "subprocess", "sys", "datetime", "pathlib",
}


CASE_KEYS = ("controls", "link", "links", "requests", "sensors", "world")


def golden_cases():
    return json.loads(GOLDEN.read_text())["cases"]


def write_golden_case(name, record):
    """Golden update mode: the case's entry of the golden file anew from the record, the other cases as they are."""
    data = json.loads(GOLDEN.read_text())
    data["cases"][name] = {key: record[key] for key in CASE_KEYS}
    data.pop("commit", None)  # the reference's agents' commit; the entries are this agent's now
    data["written_by"] = "eval/tests/cosim/test_carla_agent.py in its golden update mode (tools/regenerate_goldens.sh)"
    GOLDEN.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")


@pytest.mark.parametrize("name, leaderboard, telemetry, camera", carla_stub.CASES)
def test_the_agent_does_what_the_replaced_agents_did(tmp_path, name, leaderboard, telemetry, camera):
    if leaderboard == 2 and telemetry:  # the red-light check (_poll_carla_red_light); CARLA's env has shapely, the
        pytest.importorskip("shapely.geometry")  # cluster's .venv not (job 7807)
    camera_dir = tmp_path / "carla_view" if camera else None
    record = carla_stub.drive(AGENT, leaderboard, telemetry, camera_dir, environment={"COSIM_LEADERBOARD": str(leaderboard)})
    if os.environ.get("SPC_UPDATE_GOLDENS") == "1":
        write_golden_case(name, record)
    expected = golden_cases()[name]
    for key in ("link", "links", "sensors", "controls", "world"):
        assert record[key] == expected[key], key
    assert len(record["requests"]) == len(expected["requests"])
    for index, (sent, golden) in enumerate(zip(record["requests"], expected["requests"])):
        assert sent == golden, f"request {index} ({golden['message']['type']})"
    if camera:
        assert (tmp_path / "carla_view").is_dir()


def test_every_case_of_the_golden_is_driven():
    assert sorted(golden_cases()) == sorted(name for name, *_ in carla_stub.CASES)


@pytest.mark.parametrize("value", [None, "", "3", "2.0"])
def test_the_leaderboard_must_be_named(tmp_path, value):
    environment = {} if value is None else {"COSIM_LEADERBOARD": value}
    with pytest.raises(RuntimeError, match="COSIM_LEADERBOARD"):
        carla_stub.drive(AGENT, 2, environment=environment)


def tick_partners(leaderboard, static_props, ticks=2, parked_cars=None):
    """Per tick message the partner rows by actor id, in the order sent."""
    environment = {"COSIM_LEADERBOARD": str(leaderboard)}
    if static_props is not None:
        environment["COSIM_STATIC_PROPS"] = static_props
    if parked_cars is not None:
        environment["COSIM_PARKED_CARS"] = parked_cars
    record = carla_stub.drive(AGENT, leaderboard, ticks=ticks, environment=environment)
    ticks_sent = [r["message"] for r in record["requests"] if r["message"]["type"] == "tick"]
    assert len(ticks_sent) == ticks
    return [[(int(row[-1]), row) for row in message["snapshot"]["partners"]] for message in ticks_sent]


@pytest.mark.parametrize("leaderboard", [1, 2])
@pytest.mark.parametrize("static_props", [None, "0"])
def test_static_props_are_not_sent_unless_asked_for(leaderboard, static_props):
    for partners in tick_partners(leaderboard, static_props):
        assert [actor_id for actor_id, _ in partners] == [104, 103, 102]  # the stub server's three slots, nearest first


@pytest.mark.parametrize("leaderboard", [1, 2])
def test_static_props_on_a_driving_lane_are_sent_as_standing_partners(leaderboard, monkeypatch):
    """Of the stub's six props: the cone on lane 1 and the warning sign that reaches into lane -1 are sent, each as
    its bounding box (centre, yaw and extent in the world), neither walker nor two-wheeler; the dirt, the parked
    car's mesh in the parking lane, the cone underground and the prop with an empty box are not. The props take
    their place among the nearest actors."""
    monkeypatch.setitem(carla_stub.SERVER_CONFIG, "partner_slots", 12)
    # by the distance of the actors' own places to the ego, which is at x = 94 and then at 96: the cone (x = 96) is
    # 2.4 m and then 1.3 m away, the cyclist (x = 93, then 98) 1.6 m and then 2.4 m, the sign (x = 99, y = -4) 7.6 m
    # and then 6.5 m, the oncoming car (x = 120, then 100) 26 m and then 5.3 m
    nearest_first = ([104, 150, 103, 151, 102, 107, 101, 106], [150, 104, 103, 102, 151, 107, 101, 106])
    for tick, partners in enumerate(tick_partners(leaderboard, "1"), start=1):
        rows = dict(partners)
        assert [actor_id for actor_id, _ in partners] == nearest_first[tick - 1]
        drift_y, turn_deg = 0.01 * tick, 0.5 * tick  # the stub moves every actor a little each tick
        cone = rows[150]
        assert cone[:4] == pytest.approx([96.0, 3.0 + drift_y, 0.8, turn_deg])
        assert cone[4:10] == pytest.approx([0.0, 0.1 * tick, 0.0, 0.25 * tick, 0.2, -0.05 * tick])
        assert cone[10:] == pytest.approx([0.0, 2.4, 1.0, 0.8, 0.0, 0.0, 150.0])
        sign = rows[151]
        yaw = math.radians(60.0 + turn_deg)
        center_x = 99.0 + math.cos(yaw) * 0.4 - math.sin(yaw) * -0.2
        center_y = -4.0 + drift_y + math.sin(yaw) * 0.4 + math.cos(yaw) * -0.2
        assert sign[:4] == pytest.approx([center_x, center_y, 1.1, 60.0 + turn_deg + 15.0])
        assert sign[10:] == pytest.approx([0.0, 1.2, 0.5, 1.1, 0.0, 0.0, 151.0])


def test_the_nearest_actors_fill_the_slots_with_static_props_among_them():
    partners = tick_partners(2, "1")[0]  # the stub server's three slots
    assert [actor_id for actor_id, _ in partners] == [104, 150, 103]


@pytest.mark.parametrize("value", ["", "2", "true"])
def test_the_static_props_setting_must_be_0_or_1(value):
    with pytest.raises(RuntimeError, match="COSIM_STATIC_PROPS"):
        carla_stub.drive(AGENT, 2, environment={"COSIM_LEADERBOARD": "2", "COSIM_STATIC_PROPS": value})


@pytest.mark.parametrize("leaderboard", [1, 2])
@pytest.mark.parametrize("parked_cars", [None, "0"])
def test_props_in_a_parking_lane_are_not_sent_unless_asked_for(leaderboard, parked_cars, monkeypatch):
    """Neither by default nor with COSIM_STATIC_PROPS=1, whose props are those on a driving lane."""
    monkeypatch.setitem(carla_stub.SERVER_CONFIG, "partner_slots", 12)
    for static_props in (None, "1"):
        for partners in tick_partners(leaderboard, static_props, parked_cars=parked_cars):
            assert PARKED_CAR not in [actor_id for actor_id, _ in partners]


@pytest.mark.parametrize("leaderboard", [1, 2])
def test_static_props_on_a_parking_lane_are_sent_as_standing_partners(leaderboard, monkeypatch):
    """COSIM_PARKED_CARS=1 alone: of the stub's six props the parked car's mesh in the parking lane is sent as its
    bounding box, and the cone of lane 1, whose box reaches 0.25 m into the parking lane beside it; the warning sign
    on lane -1 is not (COSIM_STATIC_PROPS sends that one), nor the dirt, the cone underground and the prop with an
    empty box. They take their place among the nearest actors."""
    monkeypatch.setitem(carla_stub.SERVER_CONFIG, "partner_slots", 12)
    # the parked car (x = 98, y = 5) is 5.2 m and then 3.8 m from the ego at x = 94 and then 96; the walker (x = 95,
    # y = 6) 4.4 m both times, the cyclist 1.6 m and then 2.4 m, the cone 2.4 m and then 1.3 m
    nearest_first = ([104, 150, 103, PARKED_CAR, 102, 107, 101, 106], [150, 104, PARKED_CAR, 103, 102, 107, 101, 106])
    for tick, partners in enumerate(tick_partners(leaderboard, None, parked_cars="1"), start=1):
        rows = dict(partners)
        assert [actor_id for actor_id, _ in partners] == nearest_first[tick - 1]
        drift_y, turn_deg = 0.01 * tick, 0.5 * tick  # the stub moves every actor a little each tick
        parked = rows[PARKED_CAR]
        assert parked[:4] == pytest.approx([98.0, 5.0 + drift_y, 0.8, turn_deg])
        assert parked[4:10] == pytest.approx([0.0, 0.1 * tick, 0.0, 0.25 * tick, 0.2, -0.05 * tick])
        assert parked[10:] == pytest.approx([0.0, 2.4, 1.0, 0.8, 0.0, 0.0, float(PARKED_CAR)])


def test_both_prop_settings_send_the_props_of_driving_and_parking_lanes(monkeypatch):
    monkeypatch.setitem(carla_stub.SERVER_CONFIG, "partner_slots", 12)
    for partners in tick_partners(2, "1", parked_cars="1"):
        sent = {actor_id for actor_id, _ in partners}
        assert {150, 151, PARKED_CAR} <= sent
        assert not {152, 154, 155} & sent  # the dirt, the cone underground, the prop with an empty box


@pytest.mark.parametrize("value", ["", "2", "true"])
def test_the_parked_cars_setting_must_be_0_or_1(value):
    with pytest.raises(RuntimeError, match="COSIM_PARKED_CARS"):
        carla_stub.drive(AGENT, 2, environment={"COSIM_LEADERBOARD": "2", "COSIM_PARKED_CARS": value})


PARKED_CAR = 153  # the stub's static.prop.mesh in the parking lane beside lane 1
DOOR_VEHICLE = 102  # the stub's oncoming car: at x = 140 - 20 tick, y = -1.75 + 0.01 tick, yaw 180 + 0.5 tick degrees
DOOR_BOX_OFFSET = (0.3, -0.1)  # the car's bounding box centre in its own frame, for the door tests


def offset_door_vehicle_box(world):
    vehicle = next(actor for actor in world.actors if actor.id == DOOR_VEHICLE)
    vehicle.bounding_box = carla_stub.BoundingBox((2.4, 1.0, 0.8), 0.8, *DOOR_BOX_OFFSET)


def door_tick_partners(open_doors, leaderboard=2, slots=12, setting=None, monkeypatch=None, **drive_arguments):
    """As tick_partners, with CaRL's record of open doors {vehicle id: door name} and the car's box set off."""
    if monkeypatch is not None:
        monkeypatch.setitem(carla_stub.SERVER_CONFIG, "partner_slots", slots)
    environment = {"COSIM_LEADERBOARD": str(leaderboard)}
    if setting is not None:
        environment["COSIM_OPEN_DOORS"] = setting
    record = carla_stub.drive(
        AGENT, leaderboard, ticks=2, environment=environment, open_doors=open_doors,
        prepare_world=offset_door_vehicle_box, **drive_arguments
    )
    ticks_sent = [r["message"] for r in record["requests"] if r["message"]["type"] == "tick"]
    assert len(ticks_sent) == 2
    return [[(int(row[-1]), row) for row in message["snapshot"]["partners"]] for message in ticks_sent]


@pytest.mark.parametrize("door, ahead, right", [("FL", 1, -1), ("FR", 1, 1), ("RL", -1, -1), ("RR", -1, 1)])
def test_an_open_door_is_sent_as_a_partner_beside_its_vehicle(monkeypatch, door, ahead, right):
    """The door's row: CaRL's box (0.4 m along the vehicle, 2.0 m across it; its centre 0.7 m before or behind the
    centre of the vehicle's bounding box and 1.8 m to the door's side, CARLA's y pointing right), with the vehicle's
    heading, motion, box height and ground, neither walker nor two-wheeler, under the vehicle's id, negative. Every
    other row is what it is without the door."""
    without = door_tick_partners({}, monkeypatch=monkeypatch)
    for tick, partners in enumerate(door_tick_partners({DOOR_VEHICLE: door}, monkeypatch=monkeypatch), start=1):
        rows = dict(partners)
        assert sorted(rows) == sorted(dict(without[tick - 1]).keys() | {-DOOR_VEHICLE})
        assert [row for actor_id, row in partners if actor_id != -DOOR_VEHICLE] == [row for _, row in without[tick - 1]]
        car_x, car_y, yaw_deg = 140.0 - 20.0 * tick, -1.75 + 0.01 * tick, 180.0 + 0.5 * tick
        yaw = math.radians(yaw_deg)
        along, across = DOOR_BOX_OFFSET[0] + ahead * 0.7, DOOR_BOX_OFFSET[1] + right * 1.8
        center_x = car_x + math.cos(yaw) * along - math.sin(yaw) * across
        center_y = car_y + math.sin(yaw) * along + math.cos(yaw) * across
        door_row = rows[-DOOR_VEHICLE]
        assert door_row[:4] == pytest.approx([center_x, center_y, 0.0, yaw_deg])
        assert door_row[4:10] == rows[DOOR_VEHICLE][4:10] == pytest.approx([20.0, 0.1 * tick, 0.0, 0.25 * tick, 0.2, -0.05 * tick])
        assert door_row[10:] == pytest.approx([0.8, 0.2, 1.0, 0.8, 0.0, 0.0, -DOOR_VEHICLE])


def test_an_open_door_takes_its_place_among_the_nearest_partners(monkeypatch):
    """By the distance of the door's own centre to the ego (at x = 94, then 96, in lane 1): the front left door of
    the oncoming car (at x = 120, then 100, in lane -1) reaches over the centre line, 25.0 m and then 3.4 m away,
    its car 26.2 m and then 5.3 m, the walker 4.4 m both times."""
    partners = door_tick_partners({DOOR_VEHICLE: "FL"}, monkeypatch=monkeypatch)
    assert [actor_id for actor_id, _ in partners[0]] == [104, 103, -102, 102, 107, 101, 106]
    assert [actor_id for actor_id, _ in partners[1]] == [104, -102, 103, 102, 107, 101, 106]
    in_three_slots = door_tick_partners({DOOR_VEHICLE: "FL"}, slots=3, monkeypatch=monkeypatch)
    assert [actor_id for actor_id, _ in in_three_slots[0]] == [104, 103, -102]
    assert [actor_id for actor_id, _ in in_three_slots[1]] == [104, -102, 103]


def test_open_doors_are_not_sent_with_the_setting_0(monkeypatch):
    without = door_tick_partners({}, monkeypatch=monkeypatch)
    assert door_tick_partners({DOOR_VEHICLE: "FL"}, setting="0", monkeypatch=monkeypatch) == without
    assert door_tick_partners({DOOR_VEHICLE: "FL"}, setting="1", monkeypatch=monkeypatch) != without


def test_only_the_doors_of_vehicles_that_are_sent_are_sent(monkeypatch):
    """The record keeps a door after its scenario has destroyed the vehicle (here id 999, no actor), and a vehicle
    parked underground (105) is not a partner: neither door is sent."""
    without = door_tick_partners({}, monkeypatch=monkeypatch)
    assert door_tick_partners({999: "FL", 105: "FR"}, monkeypatch=monkeypatch) == without


@pytest.mark.parametrize("setting", [None, "1"])
def test_leaderboard_1_has_no_doors_that_open(setting):
    """CARLA 0.9.10.1 cannot open a door and carla_garage's CarlaDataProvider keeps no record: the setting does
    nothing there."""
    for partners in door_tick_partners({DOOR_VEHICLE: "FL"}, leaderboard=1, slots=3, setting=setting):
        assert [actor_id for actor_id, _ in partners] == [104, 103, 102]


def test_leaderboard_2_needs_the_record_of_open_doors():
    """A scenario_runner without CaRL's record cannot say which door is open: refused at the start, unless the
    doors are switched off."""
    with pytest.raises(RuntimeError, match="_vehicles_with_open_doors"):
        door_tick_partners({}, door_record=False)
    for partners in door_tick_partners({}, setting="0", door_record=False):
        assert [actor_id for actor_id, _ in partners] == [104, 103, 102]


@pytest.mark.parametrize("value", ["", "2", "true"])
def test_the_open_doors_setting_must_be_0_or_1(value):
    with pytest.raises(RuntimeError, match="COSIM_OPEN_DOORS"):
        carla_stub.drive(AGENT, 2, environment={"COSIM_LEADERBOARD": "2", "COSIM_OPEN_DOORS": value})


def test_an_open_door_without_a_box_is_refused():
    """The leaderboard opens one front door (VehicleOpensDoorTwoWays); carla.VehicleDoor.All has no single box."""
    with pytest.raises(RuntimeError, match="open door 'All' has no box"):
        door_tick_partners({DOOR_VEHICLE: "All"})


def route_light_stop_points(leaderboard, prepare_world=None):
    """Per light id the (x, y) of the stop waypoints the route message names."""
    record = carla_stub.drive(
        AGENT, leaderboard, ticks=1, environment={"COSIM_LEADERBOARD": str(leaderboard)}, prepare_world=prepare_world
    )
    route = record["requests"][0]["message"]["route"]
    return {light["id"]: [(wp["x"], wp["y"]) for wp in light["stop_waypoints"]] for light in route["lights"]}


@pytest.mark.parametrize("leaderboard", [1, 2])
def test_a_stop_waypoint_the_leaderboard_cannot_score_is_not_sent(leaderboard):
    """The stub's light 2001 has its trigger volume (centre x = 90) across both lanes before the junction: lane 1's
    waypoint advances to the junction entry at x = 99.5, lane -1 leaves the junction and its waypoint advances to the
    road's end at x = 0, 90 m from the trigger, where the leaderboard never looks at this light. Light 2003's trigger
    volume (x = 245) lies behind the junction: lane 1's waypoint ends at the road's end (55 m), lane -1's at the
    junction's far side (114.5 m). Light 2002's waypoint stands in the junction, 1.8 m from its trigger."""
    stop_points = route_light_stop_points(leaderboard)
    assert stop_points == {2001: [(99.5, 1.75)], 2002: [(114.2, -1.75)], 2003: []}


@pytest.mark.parametrize("centre_x, sent", [(79.0, True), (78.5, False)])
def test_a_stop_waypoint_is_sent_up_to_the_reach_of_the_red_light_test(centre_x, sent):
    """The reach from the trigger volume's centre: 15 m (the ego's centre) + 2.45 m (the stub ego's half length)
    + 1 m (the tail behind it) + 0.6 x 3.5 m (the scored line's half width) = 20.55 m. A light on lane 1 alone whose
    waypoint advances to x = 99.5 is sent with its trigger 20.5 m before that and not with it 21 m before."""

    def add_light(world):
        light = carla_stub.TrafficLight(
            world, 2004, centre_x + 5.0, 6.25, 90.0, (-4.5, 5.0, 0.0), (0.5, 1.0, 1.0), phase=1
        )
        world.lights.append(light)
        world.light_by_id[light.id] = light
        world.actors.append(light)

    stop_points = route_light_stop_points(2, add_light)
    assert stop_points[2004] == ([(99.5, 1.75)] if sent else [])
    assert stop_points[2001] == [(99.5, 1.75)]


def test_the_agent_and_its_link_import_only_carla_numpy_and_the_standard_library():
    for path in (AGENT, COSIM_DIR / "server_link.py"):
        tree = ast.parse(path.read_text(), filename=str(path), feature_version=(3, 7))
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported |= {alias.name for alias in node.names}
            elif isinstance(node, ast.ImportFrom):
                assert node.level == 0, f"{path.name}: relative import (the leaderboards load the file alone)"
                imported.add(node.module)
        assert imported <= ALLOWED_IMPORTS, f"{path.name}: {sorted(imported - ALLOWED_IMPORTS)}"


@pytest.mark.skipif(not GARAGE_PYTHON.is_file(), reason=f"no carla_garage env at {GARAGE_PYTHON}")
def test_the_agent_and_its_link_compile_in_carla_garages_python(tmp_path):
    for path in (AGENT, COSIM_DIR / "server_link.py"):
        subprocess.run(
            [str(GARAGE_PYTHON), "-c", "import sys, py_compile; py_compile.compile(sys.argv[1], cfile=sys.argv[2], doraise=True)",
             str(path), str(tmp_path / (path.name + "c"))],
            check=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"),
        )
