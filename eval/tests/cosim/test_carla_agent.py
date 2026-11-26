"""eval/cosim/carla_agent.py, the agent of both CARLA leaderboards, without CARLA.

The agent merged the two agents eval/opengigaflow/ocean/cosim/carla/{lb1/,}leaderboard_agent.py (2026-11-24). On the
stand-in world of carla_stub.py, driven the way each leaderboard drives an agent, it must do exactly what those did
(tests/golden/cosim/carla_agent_messages.json; the committed file was written by tools/export_carla_agent_goldens.py
from commit 5fb450d, removed 2026-11-25; in the golden update mode, SPC_UPDATE_GOLDENS=1 and
tools/regenerate_goldens.sh, each case writes its entry from what this agent does): the same
route and tick messages to the server, the same controls back to the leaderboard, the same changes to the world
(rendering switched off, the collision sensor, CaRL's detectors, the chase-camera video), in four cases: each
leaderboard plain, and with telemetry and the camera. Plus: the leaderboard must be named, and the agent and its link
import nothing beyond CARLA's API, numpy and the standard library, in Python 3.7's grammar (carla_garage's env).
"""

import ast
import json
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


def test_every_case_of_the_golden_is_driven():
    assert sorted(golden_cases()) == sorted(name for name, *_ in carla_stub.CASES)


@pytest.mark.parametrize("value", [None, "", "3", "2.0"])
def test_the_leaderboard_must_be_named(tmp_path, value):
    environment = {} if value is None else {"COSIM_LEADERBOARD": value}
    with pytest.raises(RuntimeError, match="COSIM_LEADERBOARD"):
        carla_stub.drive(AGENT, 2, environment=environment)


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
