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
    "STAGE_DIR", "COSIM_TOWN_BIN_DIR", "JOB_ENV_PRINTED_FOR",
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
    (checkout / "maps" / "carla").mkdir(parents=True)
    (checkout / "maps" / "carla" / "opendrive__Town12.bin").write_bytes(b"town12")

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
        "with open(calls_file, 'a') as f:\n"
        "    f.write(f\"{args.routes_subset}:{args.traffic_manager_seed}|port={args.port}|srv={server_pid}|\"\n"
        "            f\"ckpt={args.agent_config}|bin={os.environ.get('COSIM_SERVER_BINARY')}|\"\n"
        "            f\"towns={os.environ.get('COSIM_TOWN_BIN_DIR', '')}\\n\")\n"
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
        "root": root, "carla_root": carla_root, "carl_work": carl_work, "bin": bin_dir, "server_bin": server_bin,
        "run_dir": run_dir, "server_starts": server_starts, "evaluator_calls": evaluator_calls,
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
