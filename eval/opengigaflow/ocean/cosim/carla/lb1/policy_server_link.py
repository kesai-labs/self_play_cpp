"""The policy server of a leaderboard agent as a child process (not in the reference, which had this class inside
lb1/leaderboard_agent.py and ran the Leaderboard 2.0 agent's shadow env in the agent's own process): one server per
route, lb1_protocol on an inherited socket, one request/reply per message. Python 3.7 and the standard library only:
the Leaderboard 1.0 agent (garage env, Python 3.7) and the Leaderboard 2.0 agent (carl env, Python 3.10) both use it,
and so does nuPlan's planner (nuplan/planner.py: spc_nuplan_server, one per scenario, through its own variables).

The server is the program COSIM_SERVER_BINARY names: this repository's C++ spc_cosim_server (src/cosim/README.md), with
the run's model file (final_model.safetensors) as checkpoint. The reference's policy_server.py, which this link ran
otherwise up to 2026-11-24, is no longer in eval/ (tools/replay_cosim_messages.py --python still runs it, through this
link, from the reference checkout).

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
SERVER_ENV_DROPPED = ("LD_LIBRARY_PATH", "PYTHONPATH", "PYTHONHOME")  # the agents' env libs/paths break the server
PROTOCOL_TIMEOUT_S = 600.0  # one reply per tick; the evaluator's own agent watchdog is --timeout (600 s)
SERVER_EXIT_TIMEOUT_S = 60.0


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
        """binary_variable names the environment variable that holds the server program (CARLA: spc_cosim_server,
        nuPlan: NUPLAN_SERVER_BINARY, spc_nuplan_server), tag_option its option for the route or scenario tag,
        record_dir_variable the variable of the recording folder."""
        self.log_prefix = log_prefix
        binary = os.environ.get(binary_variable, "")
        if not binary or not Path(binary).is_file():
            raise FileNotFoundError(
                "{}={!r} names no program (the job scripts set it)".format(binary_variable, binary)
            )
        self.name = Path(binary).name
        self.sock, child_sock = socket.socketpair()
        self.sock.settimeout(PROTOCOL_TIMEOUT_S)
        env = {k: v for k, v in os.environ.items() if k not in SERVER_ENV_DROPPED}
        command = [str(Path(binary).resolve()), "--checkpoint", checkpoint]  # the server starts in REPO_ROOT
        command += ["--socket-fd", str(child_sock.fileno()), tag_option, route_tag]
        self.process = subprocess.Popen(command, cwd=str(REPO_ROOT), env=env, pass_fds=(child_sock.fileno(),))
        child_sock.close()
        self.messages_file = self.replies_file = None
        record_dir = os.environ.get(record_dir_variable, "")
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
