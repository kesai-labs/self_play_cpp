"""opengigaflow/ocean/cosim/nuplan/planner.py, the thin planner: its server's lifecycle and its failures.

The server is a stand-in (a Python script speaking lb1_protocol's framing, named by NUPLAN_SERVER_BINARY) that
records what it is sent and answers as spc_nuplan_server does; the planner's messages themselves are messages.py's
(test_nuplan_messages.py) and replaced here by small ones. Checked: the settings are checked once per process before
any scenario, a scenario starts its server in the first planning call and sends setup, [registration], init, then a
step per call and finish at the end; a command becomes CaRL's ActionTrajectory; an error answer or a failed call ends
the server at once (nuPlan keeps failed runners referenced); the pickled planner carries no server.
CaRL is not in the reference's venv: its ActionTrajectory is a stand-in here unless carl_nuplan can be imported.
"""

import importlib
import importlib.util
import json
import os
import pickle
import stat
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("nuplan")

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


class StandInActionTrajectory:
    def __init__(self, acceleration, steering_rate, ego_state, raw_action=(), store=None, trajectory_sampling=None):
        self.acceleration, self.steering_rate, self.ego_state = acceleration, steering_rate, ego_state
        self.raw_action, self.trajectory_sampling = list(raw_action), trajectory_sampling


@pytest.fixture
def planner_module(monkeypatch, tmp_path):
    if importlib.util.find_spec("carl_nuplan") is None:
        names = ["carl_nuplan", "carl_nuplan.planning", "carl_nuplan.planning.simulation",
                 "carl_nuplan.planning.simulation.trajectory", "carl_nuplan.planning.simulation.trajectory.action_trajectory"]
        for name in names:
            monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
        sys.modules[names[-1]].ActionTrajectory = StandInActionTrajectory
    monkeypatch.delitem(sys.modules, "opengigaflow.ocean.cosim.nuplan.planner", raising=False)
    module = importlib.import_module("opengigaflow.ocean.cosim.nuplan.planner")
    server = tmp_path / "fake_spc_nuplan_server"
    server.write_text(f"#!{sys.executable}\n" + FAKE_SERVER)
    server.chmod(server.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("NUPLAN_SERVER_BINARY", str(server))
    monkeypatch.setenv("FAKE_SERVER_LOG", str(tmp_path / "server.log"))
    for name in ("FAKE_REGISTRATION", "FAKE_FAIL_AT_STEP", "FAKE_SETTINGS_ERROR", "NUPLAN_RECORD_DIR"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(module, "_checked_settings", set())
    # small messages in place of the map queries (messages.py has its own test)
    monkeypatch.setattr(module.messages, "init_message",
                        lambda *args, **kwargs: {"type": "init", "goal_min_ahead_m": args[5]})
    monkeypatch.setattr(module.messages, "step_message",
                        lambda current_input, map_api, cache: {"type": "step", "iteration": current_input.iteration.index})
    monkeypatch.setattr(module.messages, "registration_message", lambda map_api: {"type": "registration"})
    return module


def _ego_state():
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
                           history=SimpleNamespace(current_state=(_ego_state(), None)), traffic_light_data=[])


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

    monkeypatch.setattr(planner_module.messages, "step_message", broken)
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
