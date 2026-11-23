"""The policy server of a leaderboard agent as a child process (not in the reference, which had this class inside
lb1/leaderboard_agent.py and ran the Leaderboard 2.0 agent's shadow env in the agent's own process): one server per
route, lb1_protocol on an inherited socket, one request/reply per message. Python 3.7 and the standard library only:
the Leaderboard 1.0 agent (garage env, Python 3.7) and the Leaderboard 2.0 agent (carl env, Python 3.10) both use it.

The server is this repository's C++ program spc_cosim_server (src/cosim/README.md) when COSIM_SERVER_BINARY names it,
with the run's model file (final_model.safetensors) as checkpoint; otherwise the reference's policy_server.py in the
OpenGigaFlow venv (COSIM_SERVER_PYTHON, default <repo>/.venv/bin/python) with its .pt file, for comparison runs.

COSIM_RECORD_DIR=/dir writes every message to the server and every reply, one JSON per line, into
<dir>/<route tag>.messages.jsonl and .replies.jsonl: a recorded route can be replayed into either server offline
(tools/replay_cosim_messages.py). Large: up to about 50 kB per tick in dense traffic.
"""

import json
import os
import socket
import subprocess
from pathlib import Path

try:
    from . import lb1_protocol  # imported as lb1.policy_server_link
except ImportError:
    import lb1_protocol  # a sibling module of the Leaderboard 1.0 agent


REPO_ROOT = Path(__file__).resolve().parents[5]
POLICY_SERVER = Path(__file__).resolve().with_name("policy_server.py")
DEFAULT_SERVER_PYTHON = REPO_ROOT / ".venv" / "bin" / "python"
SERVER_ENV_DROPPED = ("LD_LIBRARY_PATH", "PYTHONPATH", "PYTHONHOME")  # the agents' env libs/paths break the server
PROTOCOL_TIMEOUT_S = 600.0  # one reply per tick; the evaluator's own agent watchdog is --timeout (600 s)
SERVER_EXIT_TIMEOUT_S = 60.0


class PolicyServerLink:
    """The policy server as a child process, one request/reply per message."""

    def __init__(self, checkpoint, route_tag, log_prefix):
        self.log_prefix = log_prefix
        self.sock, child_sock = socket.socketpair()
        self.sock.settimeout(PROTOCOL_TIMEOUT_S)
        env = {k: v for k, v in os.environ.items() if k not in SERVER_ENV_DROPPED}
        binary = os.environ.get("COSIM_SERVER_BINARY", "")
        if binary:
            if not Path(binary).is_file():
                raise FileNotFoundError("COSIM_SERVER_BINARY={} does not exist (spc_cosim_server)".format(binary))
            command = [str(Path(binary).resolve())]  # the server starts in REPO_ROOT
            self.name = "spc_cosim_server"
        else:
            python = os.environ.get("COSIM_SERVER_PYTHON", str(DEFAULT_SERVER_PYTHON))
            if not Path(python).is_file():
                raise FileNotFoundError(
                    "COSIM_SERVER_PYTHON={} does not exist (the OpenGigaFlow venv python)".format(python)
                )
            command = [python, str(POLICY_SERVER)]
            env["PYTHONPATH"] = str(REPO_ROOT)
            env["PYTHONUNBUFFERED"] = "1"  # the server shares the evaluator's log file
            self.name = "policy_server.py"
        command += ["--checkpoint", checkpoint, "--socket-fd", str(child_sock.fileno()), "--route-tag", route_tag]
        self.process = subprocess.Popen(command, cwd=str(REPO_ROOT), env=env, pass_fds=(child_sock.fileno(),))
        child_sock.close()
        self.messages_file = self.replies_file = None
        record_dir = os.environ.get("COSIM_RECORD_DIR", "")
        if record_dir:
            Path(record_dir).mkdir(parents=True, exist_ok=True)
            self.messages_file = open(str(Path(record_dir) / (route_tag + ".messages.jsonl")), "w")
            self.replies_file = open(str(Path(record_dir) / (route_tag + ".replies.jsonl")), "w")
        self.config = self._receive()
        if self.config.get("type") != "config":
            raise RuntimeError("{} handshake failed: {!r}".format(self.name, self.config))

    def _receive(self):
        try:
            message = lb1_protocol.recv_message(self.sock)
        except (ConnectionError, socket.timeout) as error:  # noqa: UP041  (alias of TimeoutError only from 3.10)
            raise RuntimeError("{} connection lost ({}, exit code {!r})".format(self.name, error, self.process.poll()))
        if message is None:
            raise RuntimeError("{} exited (code {!r}) without replying".format(self.name, self.process.poll()))
        if self.replies_file is not None:
            self.replies_file.write(json.dumps(message, separators=(",", ":")) + "\n")
        return message

    def request(self, message):
        if self.messages_file is not None:
            self.messages_file.write(json.dumps(message, separators=(",", ":")) + "\n")
        lb1_protocol.send_message(self.sock, message)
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
            print("{} {} did not exit; killed".format(self.log_prefix, self.name), flush=True)
