"""The leaderboard agents' side of the CARLA co-simulation as this repository changed it: both agents start a policy
server per route through carla/lb1/policy_server_link.py, which runs this repository's C++ spc_cosim_server
(COSIM_SERVER_BINARY; the reference's policy_server.py is no longer in eval/), and import nothing of opengigaflow.

The golden route of the C++ tests (tests/golden/cosim/lb1_stream.jsonl, tools/export_cosim_goldens.py) also runs
through the link into the real spc_cosim_server when CTest names it (SPC_COSIM_SERVER): its pedals must be the
reference server's up to the rounding of the CPU network (src/cosim/README.md)."""

import ast
import json
import os
import stat
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest


EVAL_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = EVAL_ROOT.parent
CARLA_DIR = EVAL_ROOT / "opengigaflow" / "ocean" / "cosim" / "carla"
LB1_DIR = CARLA_DIR / "lb1"
GOLDEN_DIR = REPO_ROOT / "tests" / "golden" / "cosim"
sys.path.insert(0, str(LB1_DIR))
import lb1_protocol  # noqa: E402
import policy_server_link  # noqa: E402

REFERENCE_PACKAGES = ("opengigaflow", "data_utils", "torch")


def imported_modules(path, feature_version):
    tree = ast.parse(path.read_text(), filename=str(path), feature_version=feature_version)
    names = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.append(node.module)
    return names


@pytest.mark.parametrize(
    "path, feature_version",
    [
        (LB1_DIR / "policy_server_link.py", (3, 7)),  # the Leaderboard 1.0 agent's garage env is Python 3.7
        (LB1_DIR / "leaderboard_agent.py", (3, 7)),
        (CARLA_DIR / "leaderboard_agent.py", (3, 10)),  # CaRL's carl env
    ],
)
def test_the_agents_import_nothing_of_opengigaflow(path, feature_version):
    names = imported_modules(path, feature_version)
    assert not [name for name in names if name.split(".")[0] in REFERENCE_PACKAGES], names


FAKE_SERVER = """\
#!{python}
# a stand-in policy server: records its command line and environment, then speaks lb1_protocol
import json, os, socket, sys
sys.path.insert(0, {lb1_dir!r})
import lb1_protocol
arguments = sys.argv[1:]
values = dict(zip(arguments[::2], arguments[1::2]))
with open({record!r}, "w") as record:
    json.dump({{"argv": arguments, "ld_library_path": os.environ.get("LD_LIBRARY_PATH"),
               "pythonpath": os.environ.get("PYTHONPATH"), "cwd": os.getcwd()}}, record)
sock = socket.socket(fileno=int(values["--socket-fd"]))
lb1_protocol.send_message(sock, {{"type": "config", "partner_slots": 3, "partner_max_abs_dz_m": 20.0,
                                  "light_probe_steps_m": [0.0, 3.0]}})
while True:
    message = lb1_protocol.recv_message(sock)
    if message is None:
        break
    if message["type"] == "finish":
        lb1_protocol.send_message(sock, {{"type": "done"}})
        break
    lb1_protocol.send_message(sock, {{"type": "control", "control": [0.1, 0.2, 0.0]}})
"""


def test_the_link_starts_the_cpp_server_and_records_the_route(tmp_path, monkeypatch):
    record = tmp_path / "server_call.json"
    server = tmp_path / "spc_cosim_server"
    server.write_text(FAKE_SERVER.format(python=sys.executable, lb1_dir=str(LB1_DIR), record=str(record)))
    server.chmod(server.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("COSIM_SERVER_BINARY", str(server))
    monkeypatch.setenv("COSIM_RECORD_DIR", str(tmp_path / "recorded"))
    monkeypatch.setenv("LD_LIBRARY_PATH", "/conda/env/lib")  # the agents' environments: the server must not see it
    link = policy_server_link.PolicyServerLink("/runs/x/final_model.safetensors", "route_07", "[test]")
    assert link.name == "spc_cosim_server"
    assert link.config["partner_slots"] == 3
    assert link.request({"type": "tick", "snapshot": {}})["control"] == [0.1, 0.2, 0.0]
    assert link.request({"type": "finish"}) == {"type": "done"}
    link.close()
    call = json.loads(record.read_text())
    assert call["argv"][0::2] == ["--checkpoint", "--socket-fd", "--route-tag"]
    assert call["argv"][1] == "/runs/x/final_model.safetensors" and call["argv"][5] == "route_07"
    assert call["ld_library_path"] is None and call["pythonpath"] is None
    assert call["cwd"] == str(EVAL_ROOT)
    messages = [json.loads(line) for line in (tmp_path / "recorded" / "route_07.messages.jsonl").read_text().splitlines()]
    replies = [json.loads(line) for line in (tmp_path / "recorded" / "route_07.replies.jsonl").read_text().splitlines()]
    assert [m["type"] for m in messages] == ["tick", "finish"]
    assert [r["type"] for r in replies] == ["config", "control", "done"]


def test_the_link_needs_the_server_program(tmp_path, monkeypatch):
    monkeypatch.delenv("COSIM_SERVER_BINARY", raising=False)
    monkeypatch.setenv("COSIM_SERVER_PYTHON", str(tmp_path / "python"))  # the removed reference server's setting
    with pytest.raises(FileNotFoundError, match="COSIM_SERVER_BINARY"):
        policy_server_link.PolicyServerLink("/runs/x/final_model.pt", "route", "[test]")
    monkeypatch.setenv("COSIM_SERVER_BINARY", str(tmp_path / "missing" / "spc_cosim_server"))
    with pytest.raises(FileNotFoundError, match="COSIM_SERVER_BINARY"):
        policy_server_link.PolicyServerLink("/runs/x/final_model.safetensors", "route", "[test]")


@pytest.mark.skipif(not os.environ.get("SPC_COSIM_SERVER"), reason="SPC_COSIM_SERVER (set by CTest) names no program")
def test_the_cpp_server_drives_the_golden_route_like_the_reference(tmp_path, monkeypatch):
    for name in [k for k in os.environ if k.startswith("COSIM_")]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("COSIM_SERVER_BINARY", os.environ["SPC_COSIM_SERVER"])
    monkeypatch.setenv("COSIM_TOWN_BIN_DIR", str(EVAL_ROOT / "opengigaflow" / "resources" / "carla"))
    monkeypatch.setenv("COSIM_TELEMETRY", str(tmp_path / "telemetry"))
    expected = {}
    for line in (GOLDEN_DIR / "lb1_expected.txt").read_text().splitlines():
        tokens = line.split()
        if tokens and tokens[0] == "tick":
            expected[int(tokens[1])] = [float.fromhex(value) for value in tokens[5:8]]
    messages = [json.loads(line) for line in (GOLDEN_DIR / "lb1_stream.jsonl").read_text().splitlines()]
    link = policy_server_link.PolicyServerLink(
        str(GOLDEN_DIR / "run_reference" / "final_model.safetensors"), "route_golden", "[test]"
    )
    try:
        assert link.request(messages[0]) == {"type": "ready"}
        largest = 0.0
        for tick, message in enumerate(messages[1:-1]):
            control = link.request(message)["control"]
            largest = max(largest, max(abs(a - b) for a, b in zip(control, expected[tick])))
        assert link.request(messages[-1]) == {"type": "done"}
    finally:
        link.close()
    assert link.process.returncode == 0
    assert largest < 1e-4, f"pedals differ from the reference's by up to {largest}"
    assert (tmp_path / "telemetry" / "route_golden.csv").is_file()
