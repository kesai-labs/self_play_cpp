"""Replays a CARLA route's recorded policy-server messages into a policy server and compares its replies with the
recorded ones: the offline check of the C++ server (spc_cosim_server) against the reference's (policy_server.py) on
routes that CARLA really drove.

A leaderboard agent records a route with COSIM_RECORD_DIR=<dir> (eval/opengigaflow/ocean/cosim/carla/lb1/
policy_server_link.py): <tag>.messages.jsonl (init, every tick, finish) and <tag>.replies.jsonl (config, ready, every
control, done). Replay them with the same COSIM_* settings as the recorded run (its run_info.txt lists them):

    python tools/replay_cosim_messages.py <dir>/<tag>.messages.jsonl --checkpoint <run>/final_model.safetensors \\
        --server build/release/src/app/spc_cosim_server
    PYTHONDONTWRITEBYTECODE=1 python tools/replay_cosim_messages.py <dir>/<tag>.messages.jsonl \\
        --checkpoint <run>/final_model.pt --python <reference checkout>/.venv/bin/python [--reference <checkout>]

--python runs the reference's policy_server.py, which eval/ no longer holds: from a temporary copy of eval/ with the
reference's server files put back from the reference checkout (tools/reference_cosim.py; the simulator binding as
eval/ has it built for that Python), started through the agents' link like spc_cosim_server. Its model file is the
run's .pt file (tools/convert_checkpoint.py to-pt, next to the run's config.yaml and config_full.yaml).

Prints the largest difference of steer, throttle and brake and the ticks beyond --tolerance (as bursts of consecutive
ticks with the largest difference of each); exit code 1 if there are
any. Standard library only (any Python 3.7+); writes nothing but what the server writes (COSIM_TELEMETRY, ...) and,
with --python, the temporary copy, which it removes at the end.
"""

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "eval" / "opengigaflow" / "ocean" / "cosim" / "carla" / "lb1"))
sys.path.insert(0, str(REPO_ROOT / "tools"))
import reference_cosim  # noqa: E402  (tools/reference_cosim.py: the reference's server from the reference checkout)
from policy_server_link import PolicyServerLink  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("messages", help="<tag>.messages.jsonl of a recorded route")
    parser.add_argument("--checkpoint", required=True, help="the model file the server loads")
    server = parser.add_mutually_exclusive_group(required=True)
    server.add_argument("--server", help="spc_cosim_server")
    server.add_argument("--python", help="a Python that runs the reference's policy_server.py (its .venv's)")
    parser.add_argument(
        "--reference",
        default=str(reference_cosim.DEFAULT_REFERENCE_ROOT),
        help="--python: the reference checkout the server's files are read from (default: %(default)s)",
    )
    parser.add_argument("--replies", help="the recorded replies (default: <tag>.replies.jsonl next to the messages)")
    parser.add_argument("--tolerance", type=float, default=1e-4, help="largest pedal difference that counts as equal")
    parser.add_argument("--route-tag", default="replayed", help="the server's file stem for its outputs")
    args = parser.parse_args()

    messages_path = Path(args.messages)
    replies_path = Path(args.replies) if args.replies else messages_path.with_name(
        messages_path.name.replace(".messages.jsonl", ".replies.jsonl")
    )
    recorded = [json.loads(line) for line in replies_path.read_text().splitlines() if line]
    recorded_controls = [reply["control"] for reply in recorded if reply.get("type") == "control"]
    os.environ.pop("COSIM_RECORD_DIR", None)
    work_dir = None
    if args.server:
        os.environ["COSIM_SERVER_BINARY"] = args.server
    else:
        work_dir = Path(tempfile.mkdtemp(prefix="replay_reference_server_")).resolve()
        try:
            tree = reference_cosim.materialize(args.reference, work_dir / "eval")
            server_path = work_dir / "reference_policy_server"
            os.environ["COSIM_SERVER_BINARY"] = str(reference_cosim.write_server_wrapper(tree, args.python, server_path))
        except BaseException:
            shutil.rmtree(str(work_dir))
            raise
    try:
        replay(args, messages_path, recorded_controls)
    finally:
        if work_dir is not None:
            shutil.rmtree(str(work_dir))


def replay(args, messages_path, recorded_controls):
    """Sends the recorded messages to the server COSIM_SERVER_BINARY names and compares its controls; exits 1 when a
    tick differs by more than args.tolerance."""
    link = PolicyServerLink(str(Path(args.checkpoint).resolve()), args.route_tag, "[replay]")
    largest = [0.0, 0.0, 0.0]
    beyond = []
    bursts = []  # [first tick, last tick, largest difference] of each run of consecutive ticks beyond the tolerance
    tick = 0
    try:
        with open(messages_path) as messages_file:  # a Leaderboard 1.0 route records hundreds of MB: one line at a time
            messages = (json.loads(line) for line in messages_file if line.strip())
            for message in messages:
                reply = link.request(message)
                if message.get("type") != "tick":
                    continue
                if tick >= len(recorded_controls):
                    sys.exit(f"the recording has {len(recorded_controls)} controls, the messages more ticks")
                differences = [abs(a - b) for a, b in zip(reply["control"], recorded_controls[tick])]
                largest = [max(a, b) for a, b in zip(largest, differences)]
                if max(differences) > args.tolerance:
                    beyond.append(tick)
                    if bursts and bursts[-1][1] == tick - 1:
                        bursts[-1][1] = tick
                        bursts[-1][2] = max(bursts[-1][2], max(differences))
                    else:
                        bursts.append([tick, tick, max(differences)])
                tick += 1
    finally:
        link.close()
    print(
        f"{messages_path.name}: {tick} ticks through {link.name}; largest difference steer {largest[0]:.3g}, "
        f"throttle {largest[1]:.3g}, brake {largest[2]:.3g}; {len(beyond)} ticks beyond {args.tolerance}"
    )
    if bursts:
        print(f"  in {len(bursts)} bursts of consecutive ticks, the longest {max(b[1] - b[0] + 1 for b in bursts)} ticks "
              "(first tick-last tick: largest pedal difference):")
        print("  " + ", ".join(f"{first}-{last}: {worst:.2g}" for first, last, worst in bursts))
    sys.exit(1 if beyond else 0)


if __name__ == "__main__":
    main()
