"""scripts/slurm/eval_longest6_v2.sh: dynamic route queue, warm CARLA server reuse per worker, crash restart, and STAGE_DIR."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

EVAL_ROOT = Path(__file__).resolve().parents[2]

NOT_INHERITED = {
    "PD", "SLURM_SUBMIT_DIR", "SLURM_JOB_ID", "RUN_DIR", "PY", "CARLA_ROOT", "CARL_WORK_DIR", "SPC_COSIM_SERVER",
    "SPC_COSIM_PAGES", "ROUTES", "SCENARIOS", "SEEDS", "REPETITIONS", "ROUTE_SUBSET", "WORKERS", "NUM_GPUS",
    "STAGGER_S", "MAX_ATTEMPTS", "PORT_BASE", "LOGGING", "CARLA_VIEW", "OBS_HTML", "REPORT", "TIDY", "WANDB_REPORT",
    "STAGE_DIR", "COSIM_TOWN_BIN_DIR", "JOB_ENV_PRINTED_FOR", "BENCHMARK", "DROP_SCENARIOS",
}

ROUTES_XML = """<routes>
  <route id="0" town="Town12">
    <waypoints>
      <position x="0.0" y="0.0" z="0.0"/>
      <position x="100.0" y="0.0" z="0.0"/>
    </waypoints>
  </route>
  <route id="1" town="Town12">
    <waypoints>
      <position x="0.0" y="0.0" z="0.0"/>
      <position x="500.0" y="0.0" z="0.0"/>
    </waypoints>
  </route>
</routes>
"""

# Leaderboard 2.0's validation routes (BENCHMARK=town13_val), three here, of different lengths so that the
# longest-first order is unambiguous: route 1 (500 m), route 2 (300 m), route 0 (100 m). Routes 0 and 1 start with
# ParkingExit, as 8 of the 20 real ones do.
VALIDATION_ROUTES_XML = """<routes>
  <route id="0" town="Town13">
    <waypoints>
      <position x="0.0" y="0.0" z="0.0"/>
      <position x="100.0" y="0.0" z="0.0"/>
    </waypoints>
    <scenarios>
      <scenario name="ParkingExit_1" type="ParkingExit">
        <trigger_point x="0.0" y="0.0" z="0.0" yaw="0.0"/>
        <direction value="right"/>
      </scenario>
      <scenario name="ConstructionObstacle_1" type="ConstructionObstacle">
        <trigger_point x="50.0" y="0.0" z="0.0" yaw="0.0"/>
      </scenario>
    </scenarios>
  </route>
  <route id="1" town="Town13">
    <waypoints>
      <position x="0.0" y="0.0" z="0.0"/>
      <position x="500.0" y="0.0" z="0.0"/>
    </waypoints>
    <scenarios>
      <scenario name="ParkingExit_1" type="ParkingExit">
        <trigger_point x="0.0" y="0.0" z="0.0" yaw="0.0"/>
      </scenario>
    </scenarios>
  </route>
  <route id="2" town="Town13">
    <waypoints>
      <position x="0.0" y="0.0" z="0.0"/>
      <position x="300.0" y="0.0" z="0.0"/>
    </waypoints>
    <scenarios>
      <scenario name="Accident_1" type="Accident">
        <trigger_point x="100.0" y="0.0" z="0.0" yaw="0.0"/>
      </scenario>
    </scenarios>
  </route>
</routes>
"""


def make_executable(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(0o755)


@pytest.fixture
def carla_v2_job(tmp_path):
    checkout = tmp_path / "checkout"
    root = checkout / "eval"
    shutil.copytree(EVAL_ROOT / "scripts", root / "scripts")
    (root / "cosim").mkdir()
    (root / "cosim" / "carla_agent.py").write_text("def get_entry_point():\n    return 'CosimAgentLeaderboard2'\n")
    shutil.copy(EVAL_ROOT / "cosim" / "drop_route_scenarios.py", root / "cosim")  # the real one: DROP_SCENARIOS runs it
    (checkout / "maps" / "carla").mkdir(parents=True)
    (checkout / "maps" / "carla" / "opendrive__Town12.bin").write_bytes(b"town12")
    (checkout / "experiments" / "carla_large_maps").mkdir(parents=True)
    (checkout / "experiments" / "carla_large_maps" / "opendrive__Town13.bin").write_bytes(b"town13")

    records = tmp_path / "records"
    records.mkdir()
    server_starts = records / "server_starts.txt"
    evaluator_calls = records / "evaluator_calls.txt"

    carla_root = tmp_path / "CARLA_0.9.15"
    (carla_root / "PythonAPI" / "carla").mkdir(parents=True)
    (carla_root / "PythonAPI" / "carla" / "carla.py").write_text(
        "from pathlib import Path\n"
        f"READY_DIR = Path({str(records)!r})\n"
        "class _World:\n"
        "    def get_map(self): return 'Town12'\n"
        "class Client:\n"
        "    def __init__(self, host, port):\n"
        "        self.port = port\n"
        "    def set_timeout(self, t): pass\n"
        "    def get_world(self):\n"
        "        if not (READY_DIR / f'port_{self.port}.up').exists():\n"
        "            raise RuntimeError('not up')\n"
        "        return _World()\n"
    )
    make_executable(
        carla_root / "CarlaUE4.sh",
        "#!/bin/bash\n"
        "port=\n"
        'for arg in "$@"; do case "$arg" in -carla-rpc-port=*) port=${arg#-carla-rpc-port=} ;; esac; done\n'
        f'echo "START pid=$$ port=$port args=$*" >> "{server_starts}"\n'
        f'trap \'rm -f "{records}/port_$port.up"; exit 0\' TERM INT\n'
        f'echo $$ > "{records}/port_$port.up"\n'
        "sleep 300\n",
    )

    carl_work = tmp_path / "CaRL" / "CARLA"
    routes_path = carl_work / "custom_leaderboard" / "leaderboard" / "data" / "longest6.xml"
    routes_path.parent.mkdir(parents=True)
    routes_path.write_text(ROUTES_XML)
    validation_routes_path = carl_work / "original_leaderboard" / "leaderboard" / "data" / "routes_validation.xml"
    validation_routes_path.parent.mkdir(parents=True)
    validation_routes_path.write_text(VALIDATION_ROUTES_XML)

    evaluator = carl_work / "original_leaderboard" / "leaderboard" / "leaderboard" / "leaderboard_evaluator.py"
    evaluator.parent.mkdir(parents=True)
    evaluator.write_text(
        "import argparse, json, os\n"
        "from pathlib import Path\n"
        "ap = argparse.ArgumentParser()\n"
        "ap.add_argument('--routes')\n"
        "ap.add_argument('--routes-subset')\n"
        "ap.add_argument('--repetitions')\n"
        "ap.add_argument('--agent')\n"
        "ap.add_argument('--agent-config')\n"
        "ap.add_argument('--checkpoint')\n"
        "ap.add_argument('--track')\n"
        "ap.add_argument('--port', type=int)\n"
        "ap.add_argument('--traffic-manager-port', type=int)\n"
        "ap.add_argument('--traffic-manager-seed')\n"
        "args = ap.parse_args()\n"
        f"calls_file = Path({str(evaluator_calls)!r})\n"
        f"ready_file = Path({str(records)!r}) / f'port_{{args.port}}.up'\n"
        "server_pid = ready_file.read_text().strip() if ready_file.exists() else 'missing'\n"
        "town_dir = os.environ.get('COSIM_TOWN_BIN_DIR', '')\n"
        "town_files = ','.join(sorted(os.listdir(town_dir))) if town_dir and os.path.isdir(town_dir) else ''\n"
        "with open(calls_file, 'a') as f:\n"
        "    f.write(f\"{args.routes_subset}:{args.traffic_manager_seed}|port={args.port}|srv={server_pid}|\"\n"
        "            f\"ckpt={args.agent_config}|bin={os.environ.get('COSIM_SERVER_BINARY')}|\"\n"
        "            f\"towns={town_dir}|routes={args.routes}|town_files={town_files}\\n\")\n"
        f"fail_once = Path({str(records)!r}) / 'fail_once'\n"
        "status = 'Completed'\n"
        "if os.environ.get('CRASH_FIRST_ROUTE_1') == '1' and args.routes_subset == '1' and not fail_once.exists():\n"
        "    fail_once.write_text('1')\n"
        "    status = 'Failed - Simulation crashed'\n"
        "rec = {'route_id': f'RouteScenario_{args.routes_subset}', 'status': status,\n"
        "       'meta': {'duration_game': 20.0}, 'scores': {'score_composed': 85.0, 'score_route': 90.0, 'score_penalty': 0.944}}\n"
        "Path(args.checkpoint).write_text(json.dumps({'_checkpoint': {'records': [rec]}}))\n"
    )

    parser_script = carl_work / "tools" / "result_parser.py"
    parser_script.parent.mkdir(parents=True)
    parser_script.write_text(
        "import argparse\nfrom pathlib import Path\n"
        "ap = argparse.ArgumentParser(); ap.add_argument('--xml'); ap.add_argument('--results')\n"
        "args = ap.parse_args()\n"
        "(Path(args.results) / 'results.csv').write_text('metric,value\\ndriving_score,85.0\\n')\n"
    )

    bin_dir = tmp_path / "bin"
    make_executable(bin_dir / "nvidia-smi", "#!/bin/bash\necho 'GPU 0: stand-in'\necho 'GPU 1: stand-in'\n")
    server_bin = tmp_path / "spc_cosim_server"
    make_executable(server_bin, "#!/bin/bash\necho 'max_speed_mps 0'\n")

    run_dir = tmp_path / "runs" / "run1"
    run_dir.mkdir(parents=True)
    (run_dir / "final_model.safetensors").write_bytes(b"weights")
    (run_dir / "config.yaml").write_text("env: {}\n")

    return {
        "root": root, "checkout": checkout, "carla_root": carla_root, "carl_work": carl_work, "bin": bin_dir, "server_bin": server_bin,
        "run_dir": run_dir, "server_starts": server_starts, "evaluator_calls": evaluator_calls,
        "validation_routes": validation_routes_path,
    }


def run_v2(job, **overrides):
    env = {k: v for k, v in os.environ.items() if k not in NOT_INHERITED}
    env.update(
        PATH=f"{job['bin']}:{env.get('PATH', '/usr/bin:/bin')}",
        SLURM_JOB_ID="8888",
        RUN_DIR=str(job["run_dir"]),
        PY=sys.executable,
        CARLA_ROOT=str(job["carla_root"]),
        CARL_WORK_DIR=str(job["carl_work"]),
        SPC_COSIM_SERVER=str(job["server_bin"]),
        SEEDS="0 1",
        OBS_HTML="0",
        STAGGER_S="0",
        PYTHONDONTWRITEBYTECODE="1",
    )
    env.update({k: str(v) for k, v in overrides.items()})
    return subprocess.run(["bash", "scripts/slurm/eval_longest6_v2.sh"], cwd=job["root"], env=env,
                          capture_output=True, text=True, timeout=120, check=False)


def test_warm_server_reused_across_routes_and_longest_first_queue(carla_v2_job, tmp_path):
    """With 1 worker and 4 route runs (2 routes x 2 seeds), CarlaUE4.sh starts once, runs longest route 1 before 0,
    stages spc_cosim_server + checkpoint + town bins in STAGE_DIR, and cleans up STAGE_DIR and the warm server on exit."""
    stage_dir = tmp_path / "shm"
    stage_dir.mkdir()
    res = run_v2(carla_v2_job, WORKERS="1", STAGE_DIR=stage_dir)
    assert res.returncode == 0, res.stdout + res.stderr

    starts = carla_v2_job["server_starts"].read_text().splitlines()
    assert len(starts) == 1, starts  # 1 warm server booted for all 4 routes!

    calls = carla_v2_job["evaluator_calls"].read_text().splitlines()
    assert [c.split("|")[0] for c in calls] == ["1:0", "1:1", "0:0", "0:1"]  # route 1 (500 m) before route 0 (100 m)
    server_pids = {c.split("|")[2] for c in calls}
    assert len(server_pids) == 1 and "srv=missing" not in server_pids  # all 4 routes shared the same warm server PID
    for c in calls:
        assert f"ckpt={stage_dir}" in c and f"bin={stage_dir}" in c and f"towns={stage_dir}" in c

    assert list(stage_dir.iterdir()) == []  # STAGE_DIR cleaned up
    out_dirs = list((carla_v2_job["run_dir"] / "eval").glob("carla_longest6_v2_*_8888"))
    assert len(out_dirs) == 1
    out = out_dirs[0]
    assert (out / "results.csv").is_file()
    run_info = (out / "run_info.txt").read_text().splitlines()
    assert f"checkpoint {carla_v2_job['run_dir'] / 'final_model.safetensors'}" in run_info


def test_crashed_route_restarts_warm_server_for_retry(carla_v2_job):
    """When a route crashes, the worker stops its warm CARLA server and boots a fresh one on the retry GPU."""
    res = run_v2(carla_v2_job, WORKERS="1", SEEDS="0", CRASH_FIRST_ROUTE_1="1")
    assert res.returncode == 0, res.stdout + res.stderr

    starts = carla_v2_job["server_starts"].read_text().splitlines()
    assert len(starts) == 2, starts  # initial server + fresh restart after route 1's crash (then reused for route 0!)

    calls = carla_v2_job["evaluator_calls"].read_text().splitlines()
    assert [c.split("|")[0] for c in calls] == ["1:0", "1:0", "0:0"]
    srv_attempt1, srv_attempt2, srv_route0 = [c.split("|")[2] for c in calls]
    assert srv_attempt1 != srv_attempt2
    assert srv_attempt2 == srv_route0  # healthy retry server stayed warm for route 0!


def call_fields(call: str) -> dict:
    """The key=value fields of one evaluator call line (after the leading "<route>:<seed>")."""
    return dict(field.split("=", 1) for field in call.split("|")[1:])


def test_town13_val_runs_the_validation_routes_with_a_worker_per_route_run_and_the_large_town_maps(carla_v2_job, tmp_path):
    """BENCHMARK=town13_val takes Leaderboard 2.0's routes_validation.xml, gives each route run a worker of its own
    (3 routes x 2 seeds = 6 CARLA servers, WORKERS unset), stages experiments/carla_large_maps, and writes
    carla_town13_val_*."""
    stage_dir = tmp_path / "shm"
    stage_dir.mkdir()
    res = run_v2(carla_v2_job, BENCHMARK="town13_val", STAGE_DIR=stage_dir, SEEDS="0 1")
    assert res.returncode == 0, res.stdout + res.stderr

    eval_dir = carla_v2_job["run_dir"] / "eval"
    out_dirs = list(eval_dir.glob("carla_town13_val_*_8888"))
    assert len(out_dirs) == 1, list(eval_dir.iterdir())
    assert list(eval_dir.glob("carla_longest6_v2_*")) == []

    starts = carla_v2_job["server_starts"].read_text().splitlines()
    assert len(starts) == 6, starts  # one worker, so one CARLA server, per route run

    calls = carla_v2_job["evaluator_calls"].read_text().splitlines()
    assert sorted(c.split("|")[0] for c in calls) == ["0:0", "0:1", "1:0", "1:1", "2:0", "2:1"]
    for call in calls:
        fields = call_fields(call)
        assert fields["routes"].endswith("original_leaderboard/leaderboard/data/routes_validation.xml"), call
        assert fields["towns"].startswith(str(stage_dir)), call
        assert fields["town_files"] == "opendrive__Town13.bin", call  # the staged copy of experiments/carla_large_maps only
    assert list(stage_dir.iterdir()) == []  # STAGE_DIR cleaned up

    run_info = (out_dirs[0] / "run_info.txt").read_text().splitlines()
    assert "benchmark town13_val" in run_info
    assert f"routes {carla_v2_job['validation_routes']}" in run_info


def test_town13_val_without_stage_dir_names_the_large_town_maps_to_the_server(carla_v2_job):
    """Without STAGE_DIR and COSIM_TOWN_BIN_DIR, town13_val hands the server <checkout>/experiments/carla_large_maps
    (the server's own default is maps/carla), and the results folder's name has no _bins tag for that default."""
    res = run_v2(carla_v2_job, BENCHMARK="town13_val", SEEDS="0")
    assert res.returncode == 0, res.stdout + res.stderr

    calls = carla_v2_job["evaluator_calls"].read_text().splitlines()
    assert len(calls) == 3, calls
    for call in calls:
        assert call_fields(call)["towns"] == str(carla_v2_job["checkout"] / "experiments" / "carla_large_maps"), call
    out_dirs = list((carla_v2_job["run_dir"] / "eval").glob("carla_town13_val_*_8888"))
    assert len(out_dirs) == 1
    assert "_bins" not in out_dirs[0].name


def test_default_benchmark_is_longest6_with_the_server_choosing_its_town_maps(carla_v2_job):
    """Without BENCHMARK the job is longest6 as before: carla_longest6_v2_*, "benchmark longest6" in run_info.txt, and
    without STAGE_DIR and COSIM_TOWN_BIN_DIR the variable stays unset (the server's default maps/carla)."""
    res = run_v2(carla_v2_job, SEEDS="0")
    assert res.returncode == 0, res.stdout + res.stderr

    eval_dir = carla_v2_job["run_dir"] / "eval"
    out_dirs = list(eval_dir.glob("carla_longest6_v2_*_8888"))
    assert len(out_dirs) == 1, list(eval_dir.iterdir())
    assert list(eval_dir.glob("carla_town13_val_*")) == []
    assert "benchmark longest6" in (out_dirs[0] / "run_info.txt").read_text().splitlines()

    calls = carla_v2_job["evaluator_calls"].read_text().splitlines()
    assert len(calls) == 2, calls
    for call in calls:
        fields = call_fields(call)
        assert fields["towns"] == "", call
        assert fields["routes"].endswith("custom_leaderboard/leaderboard/data/longest6.xml"), call


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"BENCHMARK": "town12"}, "must be longest6 or town13_val"),
        ({"BENCHMARK": "town13_val", "SCENARIOS": "0"}, "has no routes without scenarios"),
    ],
)
def test_unknown_benchmark_and_town13_val_without_scenarios_are_refused(carla_v2_job, settings, message):
    """An unknown BENCHMARK, and town13_val with SCENARIOS=0 (it has no scenario-free routes), stop the job before
    it makes a results folder or starts a CARLA server."""
    res = run_v2(carla_v2_job, **settings)
    assert res.returncode != 0
    assert message in res.stdout + res.stderr
    assert list((carla_v2_job["run_dir"] / "eval").glob("carla_*")) == []
    assert not carla_v2_job["server_starts"].exists()


def test_town13_val_with_other_town_maps_tags_the_results_folder(carla_v2_job, tmp_path):
    """A COSIM_TOWN_BIN_DIR other than town13_val's default (experiments/carla_large_maps) adds _bins<folder name>
    to the results folder's name, and the server gets that folder."""
    other_bins = tmp_path / "other_bins"
    other_bins.mkdir()
    (other_bins / "opendrive__Town13.bin").write_bytes(b"town13 other")
    res = run_v2(carla_v2_job, BENCHMARK="town13_val", SEEDS="0", COSIM_TOWN_BIN_DIR=other_bins)
    assert res.returncode == 0, res.stdout + res.stderr

    out_dirs = list((carla_v2_job["run_dir"] / "eval").glob("carla_town13_val_*_8888"))
    assert len(out_dirs) == 1
    assert "_binsother_bins" in out_dirs[0].name
    for call in carla_v2_job["evaluator_calls"].read_text().splitlines():
        assert call_fields(call)["towns"] == str(other_bins), call


@pytest.mark.parametrize("town_maps", ["default", "given"])
def test_town13_val_without_its_town_map_stops_before_a_carla_server_starts(carla_v2_job, tmp_path, town_maps):
    """The Town13 map is too large for git, so a checkout can lack it: the job says which file is missing and where
    its recipe is, and makes no results folder and starts no CARLA server."""
    settings = {}
    if town_maps == "default":
        (carla_v2_job["checkout"] / "experiments" / "carla_large_maps" / "opendrive__Town13.bin").unlink()
        folder = carla_v2_job["checkout"] / "experiments" / "carla_large_maps"
    else:
        folder = tmp_path / "small_towns"
        folder.mkdir()
        (folder / "opendrive__Town01.bin").write_bytes(b"town01")
        settings["COSIM_TOWN_BIN_DIR"] = folder
    res = run_v2(carla_v2_job, BENCHMARK="town13_val", SEEDS="0", **settings)
    assert res.returncode != 0
    assert f"missing {folder}/opendrive__Town13.bin" in res.stdout + res.stderr
    assert "maps/README.md" in res.stdout + res.stderr
    assert list((carla_v2_job["run_dir"] / "eval").glob("carla_*")) == []
    assert not carla_v2_job["server_starts"].exists()


def route_scenario_types(routes_xml: Path) -> dict:
    """{route id: [its scenarios' types in order]} of a routes file."""
    import xml.etree.ElementTree as ET

    return {route.get("id"): [scenario.get("type") for scenario in route.iter("scenario")]
            for route in ET.parse(routes_xml).getroot().iter("route")}


@pytest.mark.parametrize(
    "drop, tag, left",
    [
        ("ParkingExit", "_noParkingExit", {"0": ["ConstructionObstacle"], "1": [], "2": ["Accident"]}),
        ("ParkingExit  Accident", "_noParkingExit-Accident", {"0": ["ConstructionObstacle"], "1": [], "2": []}),
    ],
)
def test_drop_scenarios_drives_the_routes_without_those_scenarios(carla_v2_job, drop, tag, left):
    """DROP_SCENARIOS writes the routes without the named scenario types into the results folder; the queue and every
    evaluator read that file, the folder's name and run_info.txt say so, and the file is still there after the tidy."""
    res = run_v2(carla_v2_job, BENCHMARK="town13_val", SEEDS="0", DROP_SCENARIOS=drop)
    assert res.returncode == 0, res.stdout + res.stderr

    out_dirs = list((carla_v2_job["run_dir"] / "eval").glob("carla_town13_val_*_8888"))
    assert len(out_dirs) == 1
    assert f"_seeds0{tag}_" in out_dirs[0].name
    driven = out_dirs[0] / "routes_driven.xml"
    assert route_scenario_types(driven) == left
    assert route_scenario_types(carla_v2_job["validation_routes"])["0"] == ["ParkingExit", "ConstructionObstacle"]  # untouched

    calls = carla_v2_job["evaluator_calls"].read_text().splitlines()
    assert sorted(c.split("|")[0] for c in calls) == ["0:0", "1:0", "2:0"]
    for call in calls:
        assert call_fields(call)["routes"] == str(driven), call

    run_info = (out_dirs[0] / "run_info.txt").read_text().splitlines()
    assert f"routes {carla_v2_job['validation_routes']}" in run_info
    assert "dropped_scenarios " + " ".join(drop.split()) in run_info


def test_without_drop_scenarios_the_evaluators_read_the_routes_file_itself(carla_v2_job):
    res = run_v2(carla_v2_job, BENCHMARK="town13_val", SEEDS="0")
    assert res.returncode == 0, res.stdout + res.stderr
    out_dirs = list((carla_v2_job["run_dir"] / "eval").glob("carla_town13_val_*_8888"))
    assert len(out_dirs) == 1
    assert "_no" not in out_dirs[0].name
    assert not (out_dirs[0] / "routes_driven.xml").exists()
    assert not any(line.startswith("dropped_scenarios") for line in (out_dirs[0] / "run_info.txt").read_text().splitlines())
    for call in carla_v2_job["evaluator_calls"].read_text().splitlines():
        assert call_fields(call)["routes"] == str(carla_v2_job["validation_routes"]), call


@pytest.mark.parametrize(
    "drop, message",
    [
        ("ParkingExit NoSuchScenario", "no scenario of type NoSuchScenario"),
        ("Parking/Exit", "must be scenario type names"),
    ],
)
def test_drop_scenarios_refuses_a_type_no_route_has_and_a_name_that_is_none(carla_v2_job, drop, message):
    """A misspelt type must not pass for a run without that scenario: no results folder is left, no server starts."""
    res = run_v2(carla_v2_job, BENCHMARK="town13_val", SEEDS="0", DROP_SCENARIOS=drop)
    assert res.returncode != 0
    assert message in res.stdout + res.stderr
    assert list((carla_v2_job["run_dir"] / "eval").glob("carla_*")) == []
    assert not carla_v2_job["server_starts"].exists()
