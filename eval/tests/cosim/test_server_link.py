"""eval/cosim/server_link.py: the framing of the messages, and the C++ server as the link starts and talks to it.

From the reference's tests/unit_tests/test_lb1_protocol.py (its framing, lb1_protocol.py) and this repository's
tests/spc/test_cosim_client.py (the agents' link), both moved here with the files on 2026-11-24. The link starts the
program COSIM_SERVER_BINARY names, in eval/, without the clients' library and Python paths, on an inherited socket,
and records a route when asked; a stand-in server (a Python script speaking the framing) checks that. The golden
route of the C++ tests (tests/golden/cosim/lb1_stream.jsonl, tools/export_cosim_goldens.py) also runs through the
link into the real spc_cosim_server when CTest names it (SPC_COSIM_SERVER): its pedals must be the reference
server's up to the rounding of the CPU network (src/cosim/README.md).
"""

import json
import os
import socket
import stat
import sys
import threading
from pathlib import Path

import pytest
import server_link

EVAL_ROOT = Path(__file__).resolve().parents[2]
GOLDEN_DIR = EVAL_ROOT.parent / "tests" / "golden" / "cosim"
LARGE_PAYLOAD_FLOATS = 300_000  # a 5-route-km dense plan plus every Town04 driving waypoint


def test_round_trip_preserves_nested_message():
    client, server = socket.socketpair()
    message = {
        "type": "tick",
        "snapshot": {"ego": [1.5, -2.0, 0.0], "partners": [], "light_states": [[7, "Red"]]},
        "x": None,
    }
    server_link.send_message(client, message)
    assert server_link.recv_message(server) == message
    client.close()
    server.close()


def test_large_message_arrives_whole_over_chunked_reads():
    client, server = socket.socketpair()
    payload = {
        "type": "init",
        "route": {"dense_plan": [[float(k), 0.5 * k, 0.0] for k in range(LARGE_PAYLOAD_FLOATS // 3)]},
    }
    sender = threading.Thread(target=server_link.send_message, args=(client, payload))
    sender.start()
    received = server_link.recv_message(server)
    sender.join()
    assert received == payload
    client.close()
    server.close()


def test_closed_peer_reads_as_none_and_a_cut_message_as_an_error():
    client, server = socket.socketpair()
    client.close()
    assert server_link.recv_message(server) is None
    server.close()
    client, server = socket.socketpair()
    client.sendall(server_link.HEADER.pack(100) + b'{"type"')
    client.close()
    with pytest.raises(ConnectionError, match="inside a message"):
        server_link.recv_message(server)
    server.close()


FAKE_SERVER = """\
#!{python}
# a stand-in policy server: records its command line and environment, then speaks server_link's framing
import json, os, socket, sys
sys.path.insert(0, {cosim_dir!r})
import server_link
arguments = sys.argv[1:]
values = dict(zip(arguments[::2], arguments[1::2]))
with open({record!r}, "w") as record:
    json.dump({{"argv": arguments, "ld_library_path": os.environ.get("LD_LIBRARY_PATH"),
               "pythonpath": os.environ.get("PYTHONPATH"), "cwd": os.getcwd()}}, record)
sock = socket.socket(fileno=int(values["--socket-fd"]))
server_link.send_message(sock, {{"type": "config", "partner_slots": 3, "partner_max_abs_dz_m": 20.0,
                                 "light_probe_steps_m": [0.0, 3.0]}})
while True:
    message = server_link.recv_message(sock)
    if message is None:
        break
    if message["type"] == "finish":
        server_link.send_message(sock, {{"type": "done"}})
        break
    server_link.send_message(sock, {{"type": "control", "control": [0.1, 0.2, 0.0]}})
"""


def test_the_link_starts_the_server_and_records_the_route(tmp_path, monkeypatch):
    record = tmp_path / "server_call.json"
    server = tmp_path / "spc_cosim_server"
    server.write_text(FAKE_SERVER.format(python=sys.executable, cosim_dir=str(EVAL_ROOT / "cosim"), record=str(record)))
    server.chmod(server.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("COSIM_SERVER_BINARY", str(server))
    monkeypatch.setenv("COSIM_RECORD_DIR", str(tmp_path / "recorded"))
    monkeypatch.setenv("LD_LIBRARY_PATH", "/conda/env/lib")  # the agents' environments: the server must not see it
    link = server_link.PolicyServerLink("/runs/x/final_model.safetensors", "route_07", "[test]")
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
    with pytest.raises(FileNotFoundError, match="COSIM_SERVER_BINARY"):
        server_link.PolicyServerLink("/runs/x/final_model.safetensors", "route", "[test]")
    monkeypatch.setenv("COSIM_SERVER_BINARY", str(tmp_path / "missing" / "spc_cosim_server"))
    with pytest.raises(FileNotFoundError, match="COSIM_SERVER_BINARY"):
        server_link.PolicyServerLink("/runs/x/final_model.safetensors", "route", "[test]")


@pytest.mark.skipif(not os.environ.get("SPC_COSIM_SERVER"), reason="SPC_COSIM_SERVER (set by CTest) names no program")
def test_the_cpp_server_drives_the_golden_route_like_the_reference(tmp_path, monkeypatch):
    for name in [k for k in os.environ if k.startswith("COSIM_")]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("COSIM_SERVER_BINARY", os.environ["SPC_COSIM_SERVER"])
    monkeypatch.setenv("COSIM_TOWN_BIN_DIR", str(EVAL_ROOT.parent / "maps" / "carla"))  # the repository's maps/
    monkeypatch.setenv("COSIM_TELEMETRY", str(tmp_path / "telemetry"))
    expected = {}
    for line in (GOLDEN_DIR / "lb1_expected.txt").read_text().splitlines():
        tokens = line.split()
        if tokens and tokens[0] == "tick":
            expected[int(tokens[1])] = [float.fromhex(value) for value in tokens[5:8]]
    messages = [json.loads(line) for line in (GOLDEN_DIR / "lb1_stream.jsonl").read_text().splitlines()]
    link = server_link.PolicyServerLink(str(GOLDEN_DIR / "run_reference" / "final_model.safetensors"), "route_golden", "[test]")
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
