"""Replays a CARLA route's recorded policy-server messages into the C++ policy server (spc_cosim_server) and compares
its replies with the recorded ones: the offline check of the server on routes that CARLA really drove.

The leaderboard agent records a route with COSIM_RECORD_DIR=<dir> (eval/cosim/server_link.py):
<tag>.messages.jsonl (init, every tick, finish) and <tag>.replies.jsonl (config, ready, every
control, done). Replay them with the same COSIM_* settings as the recorded run (its run_info.txt lists them):

    python tools/replay_cosim_messages.py <dir>/<tag>.messages.jsonl --checkpoint <run>/final_model.safetensors \\
        --server build/release/src/app/spc_cosim_server

(Until 2026-11-25 a --python option replayed into the reference's Python server too; it went with eval/opengigaflow.
No recorded route exists any more: the cluster's were deleted on 2026-11-25, so record a new one first.)

Prints the largest difference of steer, throttle and brake and the ticks beyond --tolerance (as bursts of consecutive
ticks with the largest difference of each); exit code 1 if there are
any. Standard library only (any Python 3.7+); writes nothing but what the server writes (COSIM_TELEMETRY, ...).
"""

import argparse
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "eval" / "cosim"))
from server_link import PolicyServerLink  # noqa: E402  (eval/cosim/server_link.py: the agent's link)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("messages", help="<tag>.messages.jsonl of a recorded route")
    parser.add_argument("--checkpoint", required=True, help="the model file the server loads")
    parser.add_argument("--server", required=True, help="spc_cosim_server")
    parser.add_argument("--replies", help="the recorded replies (default: <tag>.replies.jsonl next to the messages)")
    parser.add_argument("--tolerance", type=float, default=1e-4, help="largest pedal difference that counts as equal")
    parser.add_argument("--route-tag", default="replayed", help="the server's file stem for its outputs")
    args = parser.parse_args()

    messages_path = Path(args.messages)
    replies_path = Path(args.replies) if args.replies else messages_path.with_name(
        messages_path.name.replace(".messages.jsonl", ".replies.jsonl")
    )
    recorded = [json.loads(line) for line in replies_path.read_text().splitlines() if line]
    recorded_controls = [control_of(reply) for reply in recorded if reply.get("type") == "control"]
    os.environ.pop("COSIM_RECORD_DIR", None)
    os.environ["COSIM_SERVER_BINARY"] = args.server
    replay(args, messages_path, recorded_controls)


def control_of(reply):
    """[steer, throttle, brake, reverse] of a control reply; a recording from before the reverse gear has no "reverse"
    and never backed up."""
    return list(reply["control"]) + [float(bool(reply.get("reverse", False)))]


def replay(args, messages_path, recorded_controls):
    """Sends the recorded messages to the server COSIM_SERVER_BINARY names and compares its controls; exits 1 when a
    tick differs by more than args.tolerance."""
    link = PolicyServerLink(str(Path(args.checkpoint).resolve()), args.route_tag, "[replay]")
    largest = [0.0, 0.0, 0.0, 0.0]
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
                differences = [abs(a - b) for a, b in zip(control_of(reply), recorded_controls[tick])]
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
        f"throttle {largest[1]:.3g}, brake {largest[2]:.3g}, reverse {largest[3]:.3g}; "
        f"{len(beyond)} ticks beyond {args.tolerance}"
    )
    if bursts:
        print(f"  in {len(bursts)} bursts of consecutive ticks, the longest {max(b[1] - b[0] + 1 for b in bursts)} ticks "
              "(first tick-last tick: largest pedal difference):")
        print("  " + ", ".join(f"{first}-{last}: {worst:.2g}" for first, last, worst in bursts))
    sys.exit(1 if beyond else 0)


if __name__ == "__main__":
    main()
