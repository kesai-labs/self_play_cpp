"""Golden of eval/cosim/carla_agent.py (eval/tests/cosim/test_carla_agent.py): what the two CARLA leaderboard agents it
replaced did on the stand-in world of eval/tests/cosim/carla_stub.py.

eval/opengigaflow/ocean/cosim/carla/lb1/leaderboard_agent.py (Leaderboard 1.0) and carla/leaderboard_agent.py
(Leaderboard 2.0) were merged into eval/cosim/carla_agent.py on 2026-11-24; this reads them from this repository's
commit 5fb450d (git show, no change to the working tree), drives each through carla_stub.CASES (each leaderboard
plain, and with telemetry and the chase camera) and writes tests/golden/cosim/carla_agent_messages.json: per case the
record carla_stub.drive returns (the link's arguments, every request with its reply, the controls, what the agent did
to the world). Python 3.8 or later with numpy and shapely (the reference venv):

    cd /home/jaeger/ordnung/internal/self_play_cpp && PYTHONDONTWRITEBYTECODE=1 \\
        /home/jaeger/ordnung/internal/PufferDrive/.venv/bin/python -B tools/export_carla_agent_goldens.py
"""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "eval" / "tests" / "cosim"))
import carla_stub  # noqa: E402  (eval/tests/cosim/carla_stub.py)

GOLDEN = REPO_ROOT / "tests" / "golden" / "cosim" / "carla_agent_messages.json"
REPLACED_AGENTS = {  # leaderboard -> the agent file at the commit below
    1: "eval/opengigaflow/ocean/cosim/carla/lb1/leaderboard_agent.py",
    2: "eval/opengigaflow/ocean/cosim/carla/leaderboard_agent.py",
}
DEFAULT_COMMIT = "5fb450d"


def agent_source(commit, path):
    result = subprocess.run(["git", "-C", str(REPO_ROOT), "show", f"{commit}:{path}"], capture_output=True, check=False)
    if result.returncode != 0:
        raise SystemExit(f"git show {commit}:{path} failed: {result.stderr.decode(errors='replace').strip()}")
    return result.stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--commit", default=DEFAULT_COMMIT, help="the commit holding the replaced agents")
    args = parser.parse_args()
    records = {}
    with tempfile.TemporaryDirectory(prefix="carla_agent_goldens_") as work:
        work = Path(work)
        for leaderboard, path in REPLACED_AGENTS.items():
            (work / f"agent{leaderboard}.py").write_bytes(agent_source(args.commit, path))
        for name, leaderboard, telemetry, camera in carla_stub.CASES:
            camera_dir = work / "carla_view" if camera else None
            records[name] = carla_stub.drive(work / f"agent{leaderboard}.py", leaderboard, telemetry, camera_dir)
            print(f"{name}: {len(records[name]['requests'])} requests")
    GOLDEN.write_text(json.dumps({"commit": args.commit, "cases": records}, indent=1, sort_keys=True) + "\n")
    print(f"wrote {GOLDEN} ({GOLDEN.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
