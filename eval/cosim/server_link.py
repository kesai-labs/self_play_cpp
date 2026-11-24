"""The C++ policy server of a co-simulation as a child process, and the messages to it: one spc_cosim_server per CARLA
route (started by carla_agent.py) or one spc_nuplan_server per nuPlan scenario (started by nuplan_planner.py), on an
inherited socket, one reply per request. Python 3.7 and the standard library only: the Leaderboard 1.0 agent runs in
carla_garage's Python 3.7, the Leaderboard 2.0 agent in CaRL's 3.10, the nuPlan planner in nuPlan's 3.9.

Framing: a 4-byte big-endian length, then the message as UTF-8 JSON. CARLA's messages (src/cosim/cosim_server.hpp):
  server -> client  {"type": "config", "partner_slots", "partner_max_abs_dz_m", "light_probe_steps_m"}
  client -> server  {"type": "init", "route": {...}}                                         -> {"type": "ready"}
  client -> server  {"type": "tick", "snapshot": {...}, "ground_truth": {...} or null[, "carla_flags": {...} or null]}
                                                            -> {"type": "control", "control": [steer, throttle, brake]}
  client -> server  {"type": "finish"}                                                       -> {"type": "done"}
nuPlan's: nuplan_planner.py.

The server is the program an environment variable names (COSIM_SERVER_BINARY, NUPLAN_SERVER_BINARY), started in eval/
with the run's model file (final_model.safetensors) as checkpoint. A recording variable
(COSIM_RECORD_DIR, NUPLAN_RECORD_DIR) =/dir writes every message to the server and every reply, one JSON per line,
into <dir>/<tag>.messages.jsonl and .replies.jsonl (tools/replay_cosim_messages.py replays a recorded CARLA route
into either server). Large: up to about 50 kB per CARLA tick in dense traffic.

Not in the reference, whose policy servers were Python (eval/README.md): its lb1_protocol.py (the framing) and the
link of its Leaderboard 1.0 agent, in one module.
"""

import json
import os
import socket
import struct
import subprocess
from pathlib import Path

SERVER_CWD = Path(__file__).resolve().parents[1]  # eval/: where the link started the servers before 2026-11-24 too
HEADER = struct.Struct("!I")
MAX_MESSAGE_BYTES = 256 * 1024 * 1024
RECV_CHUNK_BYTES = 1 << 20
SERVER_ENV_DROPPED = ("LD_LIBRARY_PATH", "PYTHONPATH", "PYTHONHOME")  # the clients' env libs/paths break the server
PROTOCOL_TIMEOUT_S = 600.0  # one reply per tick; the leaderboards' own agent watchdog is --timeout (600 s)
SERVER_EXIT_TIMEOUT_S = 60.0


def send_message(sock, message):
    payload = json.dumps(message, separators=(",", ":")).encode("utf-8")
    if len(payload) > MAX_MESSAGE_BYTES:
        raise ValueError(f"message of {len(payload)} bytes exceeds MAX_MESSAGE_BYTES")
    sock.sendall(HEADER.pack(len(payload)) + payload)


def recv_message(sock):
    """The next message, or None once the peer closed the connection between messages."""
    header = _recv_exact(sock, HEADER.size)
    if header is None:
        return None
    (length,) = HEADER.unpack(header)
    if length > MAX_MESSAGE_BYTES:
        raise ValueError(f"incoming message of {length} bytes exceeds MAX_MESSAGE_BYTES")
    payload = _recv_exact(sock, length)
    if payload is None:
        raise ConnectionError("peer closed the connection inside a message")
    return json.loads(payload.decode("utf-8"))


def _recv_exact(sock, byte_count):
    chunks = []
    remaining = byte_count
    while remaining > 0:  # every pass consumes >= 1 byte or returns
        chunk = sock.recv(min(remaining, RECV_CHUNK_BYTES))
        if not chunk:
            if chunks:
                raise ConnectionError("peer closed the connection inside a message")
            return None
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


class PolicyServerLink:
    """The policy server as a child process, one request/reply per message."""

    def __init__(
        self,
        checkpoint,
        route_tag,
        log_prefix,
        binary_variable="COSIM_SERVER_BINARY",
        tag_option="--route-tag",
        record_dir_variable="COSIM_RECORD_DIR",
    ):
        """binary_variable names the environment variable that holds the server program (CARLA: spc_cosim_server;
        nuPlan: NUPLAN_SERVER_BINARY, spc_nuplan_server), tag_option its option for the route or scenario tag,
        record_dir_variable the variable of the recording folder."""
        self.log_prefix = log_prefix
        binary = os.environ.get(binary_variable, "")
        if not binary or not Path(binary).is_file():
            raise FileNotFoundError(
                f"{binary_variable}={binary!r} names no program (the job scripts set it)"
            )
        self.name = Path(binary).name
        self.sock, child_sock = socket.socketpair()
        self.sock.settimeout(PROTOCOL_TIMEOUT_S)
        env = {k: v for k, v in os.environ.items() if k not in SERVER_ENV_DROPPED}
        command = [str(Path(binary).resolve()), "--checkpoint", checkpoint]  # the server starts in SERVER_CWD
        command += ["--socket-fd", str(child_sock.fileno()), tag_option, route_tag]
        self.process = subprocess.Popen(command, cwd=str(SERVER_CWD), env=env, pass_fds=(child_sock.fileno(),))
        child_sock.close()
        self.messages_file = self.replies_file = None
        record_dir = os.environ.get(record_dir_variable, "")
        if record_dir:
            Path(record_dir).mkdir(parents=True, exist_ok=True)
            # open for the link's life, closed in close()
            self.messages_file = open(str(Path(record_dir) / (route_tag + ".messages.jsonl")), "w")  # noqa: SIM115
            self.replies_file = open(str(Path(record_dir) / (route_tag + ".replies.jsonl")), "w")  # noqa: SIM115
        self.config = self._receive()
        if self.config.get("type") != "config":
            raise RuntimeError(f"{self.name} handshake failed: {self.config!r}")

    def _receive(self):
        try:
            message = recv_message(self.sock)
        except (ConnectionError, socket.timeout) as error:  # noqa: UP041  (alias of TimeoutError only from 3.10)
            raise RuntimeError(f"{self.name} connection lost ({error}, exit code {self.process.poll()!r})")
        if message is None:
            raise RuntimeError(f"{self.name} exited (code {self.process.poll()!r}) without replying")
        if self.replies_file is not None:
            self.replies_file.write(json.dumps(message, separators=(",", ":")) + "\n")
        return message

    def request(self, message):
        if self.messages_file is not None:
            self.messages_file.write(json.dumps(message, separators=(",", ":")) + "\n")
        send_message(self.sock, message)
        return self._receive()

    def close(self):
        self.sock.close()
        for record in (self.messages_file, self.replies_file):
            if record is not None:
                record.close()
        try:
            self.process.wait(timeout=SERVER_EXIT_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            self.process.kill()
            print(f"{self.log_prefix} {self.name} did not exit; killed", flush=True)
