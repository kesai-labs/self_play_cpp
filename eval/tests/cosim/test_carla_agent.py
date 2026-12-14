"""eval/cosim/carla_agent.py, the agent of the three CARLA leaderboards, without CARLA.

The agent merged the two agents eval/opengigaflow/ocean/cosim/carla/{lb1/,}leaderboard_agent.py (2026-11-24). On the
stand-in world of carla_stub.py, driven the way each leaderboard drives an agent, it must do exactly what those did
(tests/golden/cosim/carla_agent_messages.json; the file was first written by tools/export_carla_agent_goldens.py
from commit 5fb450d, removed 2026-11-25; in the golden update mode, SPC_UPDATE_GOLDENS=1 and
tools/regenerate_goldens.sh, each case writes its entry from what this agent does): the same
route and tick messages to the server, the same controls back to the leaderboard, the same changes to the world
(rendering switched off, the collision sensor, CaRL's detectors, the chase-camera video), in four cases: each
leaderboard plain, and with telemetry and the camera. Plus: the leaderboard must be named, and the agent and its link
import nothing beyond CARLA's API, numpy and the standard library, in Python 3.7's grammar (carla_garage's env).

Not in the replaced agents: COSIM_STATIC_PROPS=1 adds the static props on a driving lane to a tick's partners,
COSIM_PARKED_CARS=1 those on a parking lane, COSIM_PARKED_HORIZON_S leaves out parked vehicles that the ego cannot soon be
at, and on Leaderboard 2.0 the open door of a vehicle is a partner of its own unless COSIM_OPEN_DOORS=0. And one difference in
the golden cases themselves (2026-12-10, written by the golden update mode): the route message leaves out the stop
waypoints the leaderboard cannot score, 3 of the stand-in world's 5 (light_stop_waypoints).

Leaderboard 2.1 (CARLA 1.0; not in the reference) runs on the stub's World10: its two golden cases are this agent's own,
and the cases at the end hold what is different there.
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
    "leaderboard.scenariomanager.simulation_data",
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


@pytest.mark.parametrize("leaderboard", [1, 2, 2.1])
def test_the_servers_reverse_flag_reaches_the_cars_control(leaderboard):
    """COSIM_PEDAL_REVERSE: the server's reply names carla.VehicleControl.reverse in every tick, and the agent hands
    it to the leaderboard with the pedals (the stand-in server sets it on every fourth request)."""
    record = carla_stub.drive(AGENT, leaderboard, ticks=9, environment={"COSIM_LEADERBOARD": str(leaderboard)})
    replies = [r["reply"] for r in record["requests"] if r["message"]["type"] == "tick"]
    assert len(replies) == 9 and {reply["reverse"] for reply in replies} == {True, False}
    assert record["controls"][0] == [0.0, 0.0, 1.0, False]  # the tick that starts the server: the brake
    for reply, control in zip(replies, record["controls"][1:]):
        assert control == reply["control"] + [reply["reverse"]]


def test_a_reply_without_the_reverse_flag_is_refused(monkeypatch):
    """A server from before the reverse gear sends none: the agent must not drive with it as if it never backed up."""
    request = carla_stub.FakeLink.request

    def old_server_request(self, message):
        reply = request(self, message)
        reply.pop("reverse", None)
        return reply

    monkeypatch.setattr(carla_stub.FakeLink, "request", old_server_request)
    with pytest.raises(KeyError, match="reverse"):
        carla_stub.drive(AGENT, 2, ticks=2, environment={"COSIM_LEADERBOARD": "2"})


def test_every_case_of_the_golden_is_driven():
    assert sorted(golden_cases()) == sorted(name for name, *_ in carla_stub.CASES)


@pytest.mark.parametrize("value", [None, "", "3", "2.0", "21"])
def test_the_leaderboard_must_be_named(tmp_path, value):
    environment = {} if value is None else {"COSIM_LEADERBOARD": value}
    with pytest.raises(RuntimeError, match="COSIM_LEADERBOARD"):
        carla_stub.drive(AGENT, 2, environment=environment)


def tick_partners(leaderboard, static_props, ticks=2, parked_cars=None, prepare_world=None):
    """Per tick message the partner rows by actor id, in the order sent."""
    environment = {"COSIM_LEADERBOARD": str(leaderboard)}
    if static_props is not None:
        environment["COSIM_STATIC_PROPS"] = static_props
    if parked_cars is not None:
        environment["COSIM_PARKED_CARS"] = parked_cars
    record = carla_stub.drive(AGENT, leaderboard, ticks=ticks, environment=environment, prepare_world=prepare_world)
    ticks_sent = [r["message"] for r in record["requests"] if r["message"]["type"] == "tick"]
    assert len(ticks_sent) == ticks
    return [[(int(row[-1]), row) for row in message["snapshot"]["partners"]] for message in ticks_sent]


@pytest.mark.parametrize("leaderboard", [1, 2, 2.1])
@pytest.mark.parametrize("static_props", [None, "0"])
def test_static_props_are_not_sent_unless_asked_for(leaderboard, static_props):
    for partners in tick_partners(leaderboard, static_props):
        assert [actor_id for actor_id, _ in partners] == [104, 103, 102]  # the stub server's three slots, nearest first


@pytest.mark.parametrize("leaderboard", [1, 2])
def test_static_props_on_a_driving_lane_are_sent_as_standing_partners(leaderboard, monkeypatch):
    """Of the stub's six props: the food cart on lane 1 and the sign trailer that reaches into lane -1 are sent,
    neither walker nor two-wheeler; the dirt, the parked car's mesh in the parking lane, the cone underground and
    the prop with an empty box are not. The props take their place among the nearest actors. A row is the prop's own
    box, not what CARLA reports of a turned prop (the stub's bounding_box, as CARLA 0.9.15: of the sign trailer at 60
    degrees half sizes of 0.65 and 1.75 m and a rotation of 60 degrees more): the centre CARLA gives, the half sizes
    the agent keeps per prop, the actor's yaw; both props are longer across their x axis than along it, so the long
    side is the row's length and its yaw the actor's plus 90 degrees."""
    monkeypatch.setitem(carla_stub.SERVER_CONFIG, "partner_slots", 12)
    # by the distance of the actors' own places to the ego, which is at x = 94 and then at 96: the cart (x = 96) is
    # 2.4 m and then 1.3 m away, the cyclist (x = 93, then 98) 1.6 m and then 2.4 m, the sign (x = 99, y = -4) 7.6 m
    # and then 6.5 m, the oncoming car (x = 120, then 100) 26 m and then 5.3 m
    nearest_first = ([104, 150, 103, 151, 102, 107, 101, 106], [150, 104, 103, 102, 151, 107, 101, 106])
    for tick, partners in enumerate(tick_partners(leaderboard, "1"), start=1):
        rows = dict(partners)
        assert [actor_id for actor_id, _ in partners] == nearest_first[tick - 1]
        drift_y, turn_deg = 0.01 * tick, 0.5 * tick  # the stub moves every actor a little each tick
        cart = rows[150]
        assert cart[:4] == pytest.approx([96.0, 3.0 + drift_y, 1.787, turn_deg + 90.0])
        assert cart[4:10] == pytest.approx([0.0, 0.1 * tick, 0.0, 0.25 * tick, 0.2, -0.05 * tick])
        assert cart[10:] == pytest.approx([0.0, 2.319, 1.142, 1.787, 0.0, 0.0, 150.0])
        sign = rows[151]
        yaw = math.radians(60.0 + turn_deg)
        center_x = 99.0 + math.cos(yaw) * 0.4 - math.sin(yaw) * -0.2
        center_y = -4.0 + drift_y + math.sin(yaw) * 0.4 + math.cos(yaw) * -0.2
        assert sign[:4] == pytest.approx([center_x, center_y, 1.785, 60.0 + turn_deg + 90.0])
        assert sign[10:] == pytest.approx([0.0, 1.435, 1.187, 1.785, 0.0, 0.0, 151.0])


def test_the_nearest_actors_fill_the_slots_with_static_props_among_them():
    partners = tick_partners(2, "1")[0]  # the stub server's three slots
    assert [actor_id for actor_id, _ in partners] == [104, 150, 103]


@pytest.mark.parametrize("value", ["", "2", "true"])
def test_the_static_props_setting_must_be_0_or_1(value):
    with pytest.raises(RuntimeError, match="COSIM_STATIC_PROPS"):
        carla_stub.drive(AGENT, 2, environment={"COSIM_LEADERBOARD": "2", "COSIM_STATIC_PROPS": value})


@pytest.mark.parametrize("leaderboard", [1, 2, 2.1])
@pytest.mark.parametrize("parked_cars", [None, "0"])
def test_props_in_a_parking_lane_are_not_sent_unless_asked_for(leaderboard, parked_cars, monkeypatch):
    """Neither by default nor with COSIM_STATIC_PROPS=1, whose props are those on a driving lane."""
    monkeypatch.setitem(carla_stub.SERVER_CONFIG, "partner_slots", 12)
    for static_props in (None, "1"):
        for partners in tick_partners(leaderboard, static_props, parked_cars=parked_cars):
            assert PARKED_CAR not in [actor_id for actor_id, _ in partners]


@pytest.mark.parametrize("leaderboard", [1, 2])
def test_static_props_on_a_parking_lane_are_sent_as_standing_partners(leaderboard, monkeypatch):
    """COSIM_PARKED_CARS=1 alone: of the stub's six props the parked car's mesh in the parking lane is sent, and
    the food cart of lane 1, whose box reaches 1.6 m into the parking lane beside it; the sign trailer on lane -1 is
    not (COSIM_STATIC_PROPS sends that one), nor the dirt, the cone underground and the prop with an empty box. They
    take their place among the nearest actors. The parked car's row is the car: the mesh's half sizes times the
    actor's scale (0.9, the leaderboard's), the actor's yaw as its heading (the mesh's front is the actor's +x; here
    180 degrees, against lane 1) kept within -180 to 180, and the centre at the scale's share of the offset CARLA
    reports."""
    monkeypatch.setitem(carla_stub.SERVER_CONFIG, "partner_slots", 12)
    # the parked car (x = 98, y = 5) is 5.2 m and then 3.8 m from the ego at x = 94 and then 96; the walker (x = 95,
    # y = 6) 4.4 m both times, the cyclist 1.6 m and then 2.4 m, the cart 2.4 m and then 1.3 m
    nearest_first = ([104, 150, 103, PARKED_CAR, 102, 107, 101, 106], [150, 104, PARKED_CAR, 103, 102, 107, 101, 106])
    for tick, partners in enumerate(tick_partners(leaderboard, None, parked_cars="1"), start=1):
        rows = dict(partners)
        assert [actor_id for actor_id, _ in partners] == nearest_first[tick - 1]
        drift_y, turn_deg = 0.01 * tick, 0.5 * tick  # the stub moves every actor a little each tick
        parked = rows[PARKED_CAR]
        yaw = math.radians(180.0 + turn_deg)
        center = [98.0 + math.cos(yaw) * 0.9 * 0.185, 5.0 + drift_y + math.sin(yaw) * 0.9 * 0.185, 0.9 * 0.709]
        assert parked[:4] == pytest.approx(center + [turn_deg - 180.0])
        assert parked[4:10] == pytest.approx([0.0, 0.1 * tick, 0.0, 0.25 * tick, 0.2, -0.05 * tick])
        assert parked[10:] == pytest.approx([0.0, 0.9 * 2.683, 0.9 * 0.973, 0.709, 0.0, 0.0, float(PARKED_CAR)])


@pytest.mark.parametrize("yaw_deg", [0.0, 44.5, 75.0, 90.0, -160.0])
def test_a_turned_prop_is_sent_as_its_own_box(monkeypatch, yaw_deg):
    """What CARLA 0.9.15 reports of a turned prop is not its box: of the parked car at 45 degrees half sizes of 1.1
    and 2.3 m (its own: 2.41 and 0.88), of a cone at 45 degrees no length at all. The rows are the props' own half
    sizes at the actors' yaw, whatever the yaw."""
    monkeypatch.setitem(carla_stub.SERVER_CONFIG, "partner_slots", 12)
    CONE = 154

    def turn_the_props(world):
        by_id = {actor.id: actor for actor in world.actors}
        by_id[PARKED_CAR].yaw = yaw_deg
        by_id[CONE].yaw, by_id[CONE].z = yaw_deg, 0.0  # out of the ground, onto lane 1
        reported = by_id[PARKED_CAR].bounding_box.extent
        if yaw_deg == 44.5:
            assert (reported.x, reported.y) == pytest.approx((1.108, 2.317), abs=2e-3)
        if yaw_deg in (0.0, -160.0, 90.0):
            own = (0.9 * 2.683, 0.9 * 0.973)
            assert ((reported.x, reported.y) == pytest.approx(own)) == (yaw_deg == 0.0)

    ticks = tick_partners(2, "1", parked_cars="1", prepare_world=turn_the_props)
    for tick, partners in enumerate(ticks, start=1):
        rows = dict(partners)
        heading = (yaw_deg + 0.5 * tick + 180.0) % 360.0 - 180.0
        assert rows[PARKED_CAR][3] == pytest.approx(heading)
        assert rows[PARKED_CAR][10:] == pytest.approx([0.0, 0.9 * 2.683, 0.9 * 0.973, 0.709, 0.0, 0.0, float(PARKED_CAR)])
        assert rows[CONE][3] == pytest.approx(heading)
        assert rows[CONE][10:] == pytest.approx([0.0, 0.172, 0.172, 0.293, 0.0, 0.0, float(CONE)])


@pytest.mark.parametrize("type_id, attributes", [
    ("static.prop.bench01", {}),
    ("static.prop.mesh", {"mesh_path": "/Game/Carla/Static/Other/SM_Crate.SM_Crate", "scale": "1.0"}),
])
def test_a_prop_whose_own_box_was_not_measured_is_refused(type_id, attributes):
    """CARLA's report of such a prop cannot be trusted and the agent has no size for it."""

    def swap_the_cart(world):
        cart = next(actor for actor in world.actors if actor.id == 150)
        cart.type_id, cart.attributes = type_id, attributes

    with pytest.raises(RuntimeError, match="not in STATIC_PROP_HALF_SIZES_M or PARKED_MESH_HALF_SIZES_M"):
        tick_partners(2, "1", prepare_world=swap_the_cart)


def test_the_measured_props_are_those_the_leaderboard_spawns():
    """Every static prop that scenario_runner's scenarios and the leaderboard's route files name (but dirt, which
    is never sent), and the eight meshes of the leaderboard's parked cars."""
    names = {
        name: value for name, value in ast_assignments(AGENT).items()
        if name in ("STATIC_PROP_HALF_SIZES_M", "PARKED_MESH_HALF_SIZES_M")
    }
    assert set(names["STATIC_PROP_HALF_SIZES_M"]) == {
        "static.prop." + name for name in (
            "trafficwarning", "constructioncone", "warningconstruction", "warningaccident", "streetbarrier",
            "chainbarrier", "vendingmachine", "container", "advertisement", "busstoplb", "foodcart", "haybalelb",
        )
    }
    assert set(names["PARKED_MESH_HALF_SIZES_M"]) == {
        "SM_TeslaM3_parked", "SM_LincolnParked", "SM_Mini2021_parked", "SM_NissanPatrol2021_parked",
        "SM_MercedesCCC_Parked", "SM_FordCrown_parked", "SM_ChargerParked", "SM_VolkswagenT2_2021_Parked",
    }
    for half_sizes in list(names["STATIC_PROP_HALF_SIZES_M"].values()) + list(names["PARKED_MESH_HALF_SIZES_M"].values()):
        assert len(half_sizes) == 2 and all(0.1 < half_size < 3.0 for half_size in half_sizes)


def ast_assignments(path):
    """{name: value} of a module's top-level assignments of literals."""
    values = {}
    for node in ast.parse(Path(path).read_text()).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                values[node.targets[0].id] = ast.literal_eval(node.value)
            except ValueError:
                pass
    return values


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


@pytest.mark.parametrize("leaderboard", [2, 2.1])
@pytest.mark.parametrize("door, ahead, right", [("FL", 1, -1), ("FR", 1, 1), ("RL", -1, -1), ("RR", -1, 1)])
def test_an_open_door_is_sent_as_a_partner_beside_its_vehicle(monkeypatch, door, ahead, right, leaderboard):
    """The door's row: CaRL's box (0.4 m along the vehicle, 2.0 m across it; its centre 0.7 m before or behind the
    centre of the vehicle's bounding box and 1.8 m to the door's side, CARLA's y pointing right), with the vehicle's
    heading, motion, box height and ground, neither walker nor two-wheeler, under the vehicle's id, negative. Every
    other row is what it is without the door."""
    without = door_tick_partners({}, leaderboard, monkeypatch=monkeypatch)
    for tick, partners in enumerate(door_tick_partners({DOOR_VEHICLE: door}, leaderboard, monkeypatch=monkeypatch), start=1):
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


@pytest.mark.parametrize("leaderboard", [2, 2.1])
def test_open_doors_are_not_sent_with_the_setting_0(monkeypatch, leaderboard):
    without = door_tick_partners({}, leaderboard, monkeypatch=monkeypatch)
    assert door_tick_partners({DOOR_VEHICLE: "FL"}, leaderboard, setting="0", monkeypatch=monkeypatch) == without
    assert door_tick_partners({DOOR_VEHICLE: "FL"}, leaderboard, setting="1", monkeypatch=monkeypatch) != without


@pytest.mark.parametrize("leaderboard", [2, 2.1])
def test_only_the_doors_of_vehicles_that_are_sent_are_sent(monkeypatch, leaderboard):
    """The record keeps a door after its scenario has destroyed the vehicle (here id 999, no actor), and a vehicle
    parked underground (105) is not a partner: neither door is sent."""
    without = door_tick_partners({}, leaderboard, monkeypatch=monkeypatch)
    assert door_tick_partners({999: "FL", 105: "FR"}, leaderboard, monkeypatch=monkeypatch) == without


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


def parked_tick_partners(
    monkeypatch, horizon, ego_speed=1.0, ticks=2, open_doors=None, prepare=None, accel_limit=None, leaderboard=2
):
    """Per tick {actor id: row} with COSIM_PARKED_HORIZON_S and both prop settings, for an ego that comes from x = 92, in a
    world where the parked car's mesh stands at x = 98, 6 and then 5 m from an ego at 1 m/s, and these at x = 132 to 135:
    STANDING["off"], a car beside the road; "touching", one whose box reaches 0.3 m into lane 1; "in lane", one in lane 1;
    "walker", beside the road. The stub's other actors move."""
    monkeypatch.setitem(carla_stub.SERVER_CONFIG, "partner_slots", 20)

    def stand(actor):
        actor.get_velocity = lambda: carla_stub.Vector3D(0.0, 0.0, 0.0)

    def prepare_world(world):
        for actor_id, type_id, y in STANDING.values():
            world.actors.append(carla_stub.Actor(world, actor_id, type_id, 132.0 + actor_id % 10, y, wheels=4))
            stand(world.actors[-1])
        stand(next(actor for actor in world.actors if actor.id == PARKED_CAR))
        world.ego.speed = ego_speed
        if prepare is not None:
            prepare(world)

    environment = {"COSIM_LEADERBOARD": str(leaderboard), "COSIM_STATIC_PROPS": "1", "COSIM_PARKED_CARS": "1"}
    if horizon is not None:
        environment["COSIM_PARKED_HORIZON_S"] = horizon
    if accel_limit is not None:
        environment["COSIM_ACCEL_LIMIT_MPS2"] = accel_limit
    record = carla_stub.drive(
        AGENT, leaderboard, ticks=ticks, environment=environment, open_doors=open_doors, prepare_world=prepare_world
    )
    sent = [r["message"]["snapshot"]["partners"] for r in record["requests"] if r["message"]["type"] == "tick"]
    assert len(sent) == ticks
    return [{int(row[-1]): row for row in partners} for partners in sent]


STANDING = {  # name -> (actor id, type, y): lane 1 reaches from y = 0 to 3.5
    "off": (170, "vehicle.seat.leon", 6.0), "touching": (171, "vehicle.seat.leon", 4.2),
    "in lane": (172, "vehicle.seat.leon", 1.75), "walker": (173, "walker.pedestrian.0003", 8.0),
}


@pytest.mark.parametrize("horizon", [None, ""])
def test_parked_vehicles_are_sent_at_any_distance_unless_a_horizon_is_set(monkeypatch, horizon):
    for partners in parked_tick_partners(monkeypatch, horizon):
        assert {PARKED_CAR} | {actor_id for actor_id, *_ in STANDING.values()} <= set(partners)


def test_a_parked_vehicle_is_sent_when_the_ego_could_soon_be_at_it_and_everything_else_always(monkeypatch):
    """COSIM_PARKED_HORIZON_S: a vehicle, or a prop that is sent as one, that stands and touches no driving lane goes to the
    server only within what the ego covers in that time, at 1 m/s and then 2.5 m/s^2 faster every second: 14 m in 3 s,
    2 m in 1 s, 51 m in 6 s. One that stands in a lane or reaches into it, one that moves, and a walker always go, and their
    rows are what they are without the setting."""
    everything = parked_tick_partners(monkeypatch, None)
    for horizon, hidden in (("3", {170}), ("1", {170, PARKED_CAR}), ("6", set())):
        for tick, partners in enumerate(parked_tick_partners(monkeypatch, horizon)):
            assert set(everything[tick]) - set(partners) == hidden
            assert all(everything[tick][actor_id] == row for actor_id, row in partners.items())


def test_the_reach_grows_with_the_ego_s_speed_and_its_strongest_acceleration(monkeypatch):
    """In 2 s the ego covers 25 m from 10 m/s, at x = 102 and with the car 30 m ahead, and 35 m from 15 m/s, at x = 107 and
    with the car 25 m ahead; in 5 s 36 m from 1 m/s, or 52 m with the 3.75 m/s^2 that the server can be told."""
    for speed, sent in ((10.0, False), (15.0, True)):
        partners = parked_tick_partners(monkeypatch, "2", ego_speed=speed, ticks=1)[0]
        assert (170 in partners) == sent
        assert PARKED_CAR in partners  # just passed, 5 and 10 m away
    assert 170 not in parked_tick_partners(monkeypatch, "5", ticks=1)[0]
    assert 170 not in parked_tick_partners(monkeypatch, "5", ticks=1, accel_limit="")[0]
    assert 170 in parked_tick_partners(monkeypatch, "5", ticks=1, accel_limit="3.75")[0]


def test_a_vehicle_with_an_open_door_is_not_parked(monkeypatch):
    partners = parked_tick_partners(monkeypatch, "3", open_doors={170: "FL"})
    assert all({170, -170} <= set(rows) for rows in partners)


def test_a_parked_vehicle_that_drives_off_or_is_moved_is_looked_at_again(monkeypatch):
    """The lane test is kept while the vehicle stands where it stood and as it stood."""

    def prepare(world):
        by_id = {actor.id: actor for actor in world.actors}
        starts, moved, turned = by_id[170], by_id[171], by_id[172]
        starts.get_velocity = lambda: carla_stub.Vector3D(0.5 if world.tick_count >= 2 else 0.0, 0.0, 0.0)  # in its place
        here, there = carla_stub.Location(140.0, 1.75, 0.0), carla_stub.Location(140.0, 6.0, 0.0)
        moved.get_location = lambda: there if world.tick_count >= 2 else here  # out of the lane
        # 4.8 x 2.0 m, its centre 2.3 m from the lane's edge: across the road it reaches into the lane
        turned.get_transform = lambda: carla_stub.Transform(
            carla_stub.Location(142.0, 5.8, 0.0), carla_stub.Rotation(yaw=90.0 if world.tick_count >= 2 else 0.0)
        )

    first, second = parked_tick_partners(monkeypatch, "3", prepare=prepare)
    assert {170, 171, 172} & set(first) == {171}
    assert {170, 171, 172} & set(second) == {170, 172}


def test_dirt_out_of_the_ego_s_reach_has_no_box_to_ask_for(monkeypatch):
    """The dirt on lane 1 (152) is never sent, and its box was not measured: the parked test must not ask for it."""
    for partners in parked_tick_partners(monkeypatch, "0.5", ego_speed=0.0):
        assert 152 not in partners


@pytest.mark.parametrize("value", ["0", "-3", "nan", "inf", "3 s"])
def test_the_parked_horizon_must_be_a_positive_number(monkeypatch, value):
    with pytest.raises(RuntimeError, match="COSIM_PARKED_HORIZON_S"):
        parked_tick_partners(monkeypatch, value)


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


@pytest.mark.parametrize("leaderboard", [1, 2, 2.1])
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


# ---- Leaderboard 2.1 on CARLA 1.0


def messages_2_1(prepare_world=None, telemetry=False, ticks=2, environment=None):
    """(the route of the init message, the tick messages) of the agent on the stub's World10."""
    record = carla_stub.drive(
        AGENT, 2.1, telemetry, ticks=ticks, environment={"COSIM_LEADERBOARD": "2.1", **(environment or {})},
        prepare_world=prepare_world,
    )
    messages = [request["message"] for request in record["requests"]]
    return messages[0]["route"], [message for message in messages if message["type"] == "tick"]


def test_leaderboard_2_1_names_its_car_town_and_the_whole_route():
    """The ego is the actor with the role name hero, and the dense route is the plan the leaderboard gives (its base
    class keeps the target points only)."""
    route, _ = messages_2_1()
    assert route["town"] == "Town13"
    assert route["ego"]["blueprint"] == "vehicle.lincoln.mkz"
    assert len(route["dense_plan"]) == len(carla_stub.dense_route()) > len(route["sparse_plan"])


@pytest.mark.parametrize("egos", [0, 2])
def test_leaderboard_2_1_needs_one_ego(egos):
    def name_the_egos(world):
        world.ego.attributes["role_name"] = "hero" if egos else "someone"
        if egos == 2:
            world.actors[1].attributes["role_name"] = "hero"

    with pytest.raises(RuntimeError, match=f"{egos} actors with the role name 'hero'"):
        messages_2_1(name_the_egos)


def test_leaderboard_2_1_takes_the_stop_signs_from_the_maps_file():
    """CARLA 1.0 has no traffic.stop actor for them. One trigger volume per lane that a sign stands at, as CARLA 0.9.15
    makes it: its centre 3 m before the sign along the lane, 1.5 m to each side along it and a quarter of its width
    across. The sign at x = 60 of lane 1 has it at 57; the one 2 m inside the junction (from x = 100) before the
    junction, at 97, once, although two roads name it, and one for each lane it stands at: lane -1 comes from the
    junction's other side (x = 130), so there it lies at 133. The word on the road at x = 58 is no sign."""
    route, _ = messages_2_1()
    signs = {(sign["id"], round(sign["center"][0], 1)): sign for sign in route["stop_signs"]}
    assert sorted(signs) == [(5001, 57.0), (5002, 97.0), (5002, 133.0)] and len(route["stop_signs"]) == 3
    for (_, x), yaw_deg, y in zip(sorted(signs), (0.0, 0.0, 180.0), (1.75, 1.75, -1.75)):
        sign = signs[next(key for key in signs if key[1] == x)]
        assert sign["center"] == sign["lane"][:3] == pytest.approx([x, y, 0.0], abs=0.011)
        assert sign["extent"] == pytest.approx([1.5, 0.25 * 3.5, 1.0])
        assert sign["yaw_deg"] == sign["lane"][3] == pytest.approx(yaw_deg)
        assert sign["lane_width"] == 3.5


def test_leaderboard_2_1_refuses_a_stop_sign_it_cannot_place():
    """A sign for which no lane is found must not go missing: the policy would drive through it."""

    def put_a_sign_at_the_shoulder(world):
        world.map.landmarks.append(carla_stub.Landmark("5003", "Sign_Stop", 7, 20.0, [(3, 3)]))

    with pytest.raises(RuntimeError, match="stop signs without a lane that leads to them: .*5003"):
        messages_2_1(put_a_sign_at_the_shoulder)


def test_leaderboard_2_1_sends_the_roads_slope_along_the_egos_way():
    """The stub's road leads uphill by 2 degrees along +x, the ego drives there (its yaw turns by 0.5 degrees a tick).
    Turned round, it looks downhill. Its own pitch does not matter: the slope is the lane's."""
    _, ticks = messages_2_1(ticks=3)
    for tick, message in enumerate(ticks, start=1):
        assert message["snapshot"]["ego_road_slope"] == pytest.approx(
            math.sin(math.radians(2.0)) * math.cos(math.radians(0.5 * tick))
        )

    def turn_round(world):
        world.ego.yaw, world.ego.speed = 180.0, 0.0

    _, ticks = messages_2_1(turn_round, ticks=1)
    assert ticks[0]["snapshot"]["ego_road_slope"] == pytest.approx(-math.sin(math.radians(2.0)) * math.cos(math.radians(0.5)))


def test_the_other_leaderboards_send_no_slope():
    for leaderboard in (1, 2):
        record = carla_stub.drive(AGENT, leaderboard, ticks=1, environment={"COSIM_LEADERBOARD": str(leaderboard)})
        assert "ego_road_slope" not in record["requests"][1]["message"]["snapshot"]


def test_leaderboard_2_1_sends_carla_1_0s_props(monkeypatch):
    """Their own boxes in CARLA 1.0, which reports a turned one as wrongly as 0.9.15: the kiosk (longer across than
    along: turned by 90 degrees), the sign trailer, the parked car at the leaderboard's scale."""
    monkeypatch.setitem(carla_stub.SERVER_CONFIG, "partner_slots", 12)
    for tick, partners in enumerate(tick_partners(2.1, "1", parked_cars="1"), start=1):
        rows = dict(partners)
        turn_deg = 0.5 * tick
        assert rows[150][3] == pytest.approx(turn_deg + 90.0)
        assert rows[150][10:] == pytest.approx([0.0, 0.832, 0.813, 1.644, 0.0, 0.0, 150.0])
        assert rows[151][10:] == pytest.approx([0.0, 1.435, 1.187, 1.785, 0.0, 0.0, 151.0])
        assert rows[PARKED_CAR][3] == pytest.approx(turn_deg - 180.0)
        assert rows[PARKED_CAR][10:] == pytest.approx([0.0, 0.9 * 2.678, 0.9 * 0.966, 0.709, 0.0, 0.0, float(PARKED_CAR)])
        assert not {152, 154, 155} & set(rows)  # the dirt, the cone underground, the prop with an empty box


def test_a_prop_of_0_9_15_is_refused_on_carla_1_0():
    """The same type can have another size there (a cone 0.24 m for 0.17), so one leaderboard never uses the other's."""

    def old_food_cart(world):
        next(actor for actor in world.actors if actor.id == 150).type_id = "static.prop.foodcart"

    with pytest.raises(RuntimeError, match="static.prop.foodcart .*_1_0_M"):
        tick_partners(2.1, "1", prepare_world=old_food_cart)


def test_the_parked_horizon_holds_on_carla_1_0(monkeypatch):
    """COSIM_PARKED_HORIZON_S asks for the box of a parked car too, CARLA 1.0's here."""
    everything = parked_tick_partners(monkeypatch, None, leaderboard=2.1)
    for tick, partners in enumerate(parked_tick_partners(monkeypatch, "1", leaderboard=2.1)):
        assert set(everything[tick]) - set(partners) == {170, PARKED_CAR}
        assert all(everything[tick][actor_id] == row for actor_id, row in partners.items())


def test_the_props_measured_in_carla_1_0_are_those_leaderboard_2_1_spawns():
    """Every static prop that its scenarios and its Town13 routes spawn on CARLA 1.0, after the replacements of its
    actor_factory.py (but dirt, which is never sent), with three more of 0.9.15's list; and its eight parked cars."""
    values = ast_assignments(AGENT)
    assert set(values["STATIC_PROP_HALF_SIZES_1_0_M"]) == {
        "static.prop." + name for name in (
            "trafficwarning", "constructioncone", "warningconstruction", "warningaccident", "vendingmachine", "dumpster",
            "advertisement", "busstop", "kiosk_01", "haybale", "streetbarrier", "chainbarrier", "container",
        )
    }
    assert set(values["PARKED_MESH_HALF_SIZES_1_0_M"]) == {
        "SM_TeslaM3_parked", "SM_LincolnMKZ_Parked", "SM_MiniCooper_Parked", "SM_NissanPatrol_Parked",
        "SM_MercedesCCC_Parked", "SM_FordCrown02_Parked", "SM_DodgeCharger_Parked", "SM_VolkswagenT2_Parked",
    }
    for name in ("STATIC_PROP_HALF_SIZES_1_0_M", "PARKED_MESH_HALF_SIZES_1_0_M"):
        for half_sizes in values[name].values():
            assert len(half_sizes) == 2 and all(0.1 < half_size < 3.0 for half_size in half_sizes)


def test_leaderboard_2_1s_telemetry_is_judged_by_the_server():
    """The collisions since the last tick and the ego's lane, as on Leaderboard 1.0: nothing of CaRL is imported (the
    stub gives no CARL_WORK_DIR), and rendering is left alone."""
    record = carla_stub.drive(AGENT, 2.1, True, ticks=4, environment={"COSIM_LEADERBOARD": "2.1"})
    messages = [request["message"] for request in record["requests"]]
    assert messages[0]["route"]["ground_truth"] is True
    observations = [message["ground_truth"] for message in messages if message["type"] == "tick"]
    assert [observation["collision"] for observation in observations] == [
        [], [], ["vehicle.audi.a2", "walker.pedestrian.0001"], [],
    ]
    assert all(len(observation["lane"]) == 6 for observation in observations)
    assert all("carla_flags" not in message for message in messages)
    kinds = [entry[0] for entry in record["world"]]
    assert "spawn_actor" in kinds and "collision sensor destroy" in kinds
    assert "apply_settings" not in kinds and not any(kind.startswith("carl ") for kind in kinds)
