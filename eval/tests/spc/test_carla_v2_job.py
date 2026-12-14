"""scripts/slurm/eval_longest6_v2.sh: dynamic route queue, warm CARLA server reuse per worker, crash restart, and STAGE_DIR."""

import fcntl
import json
import os
import shutil
import socket
import subprocess
import sys
from pathlib import Path

import pytest

EVAL_ROOT = Path(__file__).resolve().parents[2]

NOT_INHERITED = {
    "PD", "SLURM_SUBMIT_DIR", "SLURM_JOB_ID", "RUN_DIR", "PY", "CARLA_ROOT", "CARL_WORK_DIR", "SPC_COSIM_SERVER",
    "SPC_COSIM_PAGES", "ROUTES", "SCENARIOS", "SEEDS", "REPETITIONS", "ROUTE_SUBSET", "WORKERS", "NUM_GPUS",
    "STAGGER_S", "MAX_ATTEMPTS", "PORT_BASE", "LOGGING", "CARLA_VIEW", "OBS_HTML", "REPORT", "TIDY", "WANDB_REPORT",
    "STAGE_DIR", "COSIM_TOWN_BIN_DIR", "JOB_ENV_PRINTED_FOR", "BENCHMARK", "COSIM_STATIC_PROPS",
    "PORT_LOCK_DIR", "BIND_FAILS", "COSIM_ZERO_PARTNER_STOPPED_TIME", "COSIM_OPEN_DOORS", "COSIM_PARKED_CARS",
    "COSIM_OBS_HTML_COMPACT", "COSIM_OBS_HTML_MAX_STEPS", "COSIM_OBS_HTML_MAX_PARTS", "COSIM_PEDAL_REVERSE",
    "COSIM_SLIP_FORWARD_ONLY", "COSIM_STOP_SIGN_LANE_LINES", "COSIM_BRAKE_LIMIT_MPS2", "COSIM_ACCEL_LIMIT_MPS2",
    "COSIM_GOAL_RADIUS_M", "COSIM_TWO_WHEELER_SIZE_PAD_M", "COSIM_STEER_LIMIT_RAD", "COSIM_LATERAL_LIMIT_MPS2",
    "COSIM_ROUTE_GOAL_LANES", "COSIM_GATE_GOAL_RADIUS_M", "COSIM_PARKED_HORIZON_S",
    "COSIM_VRU_SIZE_PAD_M",
    "COSIM_PERCEIVED_SIZE_MARGIN_M", "COSIM_STANDSTILL_JERK_DEADBAND_MPS3",
    "RESULT_FOLDER_FILE", "BENCHMARKING_DIR", "PARSER_PY", "COSIM_LEADERBOARD",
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
        # as CARLA when another process has its port: it says so, stays alive, and the port answers (from the other)
        '[ "${BIND_FAILS:-0}" = 1 ] && echo "Exception thrown: bind: Address already in use"\n'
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
        "ap.add_argument('--timeout')\n"
        "args = ap.parse_args()\n"
        f"calls_file = Path({str(evaluator_calls)!r})\n"
        f"ready_file = Path({str(records)!r}) / f'port_{{args.port}}.up'\n"
        "server_pid = ready_file.read_text().strip() if ready_file.exists() else 'missing'\n"
        "town_dir = os.environ.get('COSIM_TOWN_BIN_DIR', '')\n"
        "town_files = ','.join(sorted(os.listdir(town_dir))) if town_dir and os.path.isdir(town_dir) else ''\n"
        "with open(calls_file, 'a') as f:\n"
        "    f.write(f\"{args.routes_subset}:{args.traffic_manager_seed}|port={args.port}|srv={server_pid}|\"\n"
        "            f\"ckpt={args.agent_config}|bin={os.environ.get('COSIM_SERVER_BINARY')}|\"\n"
        "            f\"towns={town_dir}|routes={args.routes}|town_files={town_files}|\"\n"
        "            f\"cuda={os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')}|\"\n"
        "            f\"props={os.environ.get('COSIM_STATIC_PROPS', '<unset>')}|\"\n"
        "            f\"parked={os.environ.get('COSIM_PARKED_CARS', '<unset>')}|\"\n"
        "            f\"parked_horizon={os.environ.get('COSIM_PARKED_HORIZON_S', '<unset>')}|\"\n"
        "            f\"doors={os.environ.get('COSIM_OPEN_DOORS', '<unset>')}|\"\n"
        "            f\"reverse={os.environ.get('COSIM_PEDAL_REVERSE', '<unset>')}|\"\n"
        "            f\"slip={os.environ.get('COSIM_SLIP_FORWARD_ONLY', '<unset>')}|\"\n"
        "            f\"stop_lines={os.environ.get('COSIM_STOP_SIGN_LANE_LINES', '<unset>')}|\"\n"
        "            f\"brake={os.environ.get('COSIM_BRAKE_LIMIT_MPS2', '<unset>')}|\"\n"
        "            f\"steer={os.environ.get('COSIM_STEER_LIMIT_RAD', '<unset>')}|\"\n"
        "            f\"lateral={os.environ.get('COSIM_LATERAL_LIMIT_MPS2', '<unset>')}|\"\n"
        "            f\"accel={os.environ.get('COSIM_ACCEL_LIMIT_MPS2', '<unset>')}|\"\n"
        "            f\"radius={os.environ.get('COSIM_GOAL_RADIUS_M', '<unset>')}|\"\n"
        "            f\"goal_lanes={os.environ.get('COSIM_ROUTE_GOAL_LANES', '<unset>')}|\"\n"
        "            f\"gate={os.environ.get('COSIM_GATE_GOAL_RADIUS_M', '<unset>')}|\"\n"
        "            f\"two_wheeler_pad={os.environ.get('COSIM_TWO_WHEELER_SIZE_PAD_M', '<unset>')}|\"\n"
        "            f\"size_margin={os.environ.get('COSIM_PERCEIVED_SIZE_MARGIN_M', '<unset>')}|\"\n"
        "            f\"deadband={os.environ.get('COSIM_STANDSTILL_JERK_DEADBAND_MPS3', '<unset>')}|\"\n"
        "            f\"replay={os.environ.get('COSIM_OBS_HTML_COMPACT', '<unset>')},\"\n"
        "            f\"{os.environ.get('COSIM_OBS_HTML_MAX_STEPS', '<unset>')},\"\n"
        "            f\"{os.environ.get('COSIM_OBS_HTML_MAX_PARTS', '<unset>')}|\"\n"
        "            f\"zero_stopped={os.environ.get('COSIM_ZERO_PARTNER_STOPPED_TIME', '<unset>')}|\"\n"
        "            f\"leaderboard={os.environ.get('COSIM_LEADERBOARD', '<unset>')}|timeout={args.timeout}|\"\n"
        "            f\"evaluator={os.path.abspath(__file__)}|home={os.environ.get('HOME')}|\"\n"
        "            f\"pythonpath={os.environ.get('PYTHONPATH')}\\n\")\n"
        f"fail_once = Path({str(records)!r}) / 'fail_once'\n"
        "status = 'Completed'\n"
        # as both leaderboards once the agent is set up: no record of the route in progress
        "Path(args.checkpoint).write_text(json.dumps({'_checkpoint': {'records': []}}))\n"
        # as the real one when CARLA freezes: the client's time-out in its log, then a long wait per actor it destroys
        "if os.environ.get('FREEZE_FIRST_ROUTE_1') == '1' and args.routes_subset == '1' and not fail_once.exists():\n"
        "    import time\n"
        "    fail_once.write_text('1')\n"
        "    print('RuntimeError: time-out of 300000ms while waiting for the simulator, make sure the simulator is ready '\n"
        "          f'and connected to localhost:{args.port}', flush=True)\n"
        "    time.sleep(300)\n"
        "if os.environ.get('CRASH_FIRST_ROUTE_1') == '1' and args.routes_subset == '1' and not fail_once.exists():\n"
        "    fail_once.write_text('1')\n"
        "    status = 'Failed - Simulation crashed'\n"
        "if os.environ.get('CRASH_ROUTE_1') == '1' and args.routes_subset == '1':\n"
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
    # --print-settings of the real server: a setting's value from the environment, else the server's default
    make_executable(
        server_bin,
        "#!/bin/bash\necho 'max_speed_mps 0'\n"
        'echo "zero_partner_stopped_time ${COSIM_ZERO_PARTNER_STOPPED_TIME-1}"\n'
        'echo "pedal_reverse ${COSIM_PEDAL_REVERSE-0}"\n'
        'echo "slip_forward_only ${COSIM_SLIP_FORWARD_ONLY-0}"\n'
        'echo "stop_sign_lane_lines ${COSIM_STOP_SIGN_LANE_LINES-0}"\n'
        'echo "brake_limit_mps2 ${COSIM_BRAKE_LIMIT_MPS2-}"\n'
        'echo "steer_limit_rad ${COSIM_STEER_LIMIT_RAD-}"\n'
        'echo "lateral_limit_mps2 ${COSIM_LATERAL_LIMIT_MPS2-}"\n'
        'echo "accel_limit_mps2 ${COSIM_ACCEL_LIMIT_MPS2-}"\n'
        'echo "goal_radius_m ${COSIM_GOAL_RADIUS_M-10}"\n'
        'echo "route_goal_lanes ${COSIM_ROUTE_GOAL_LANES-0}"\n'
        'echo "gate_goal_radius_m ${COSIM_GATE_GOAL_RADIUS_M-}"\n'
        'echo "two_wheeler_size_pad_m ${COSIM_TWO_WHEELER_SIZE_PAD_M-0}"\n'
        'echo "perceived_size_margin_m ${COSIM_PERCEIVED_SIZE_MARGIN_M-0.2}"\n'
        'echo "standstill_jerk_deadband_mps3 ${COSIM_STANDSTILL_JERK_DEADBAND_MPS3-1.5}"\n',
    )

    port_locks = tmp_path / "port_locks"  # never the node's /dev/shm, where real jobs hold their port ranges
    port_locks.mkdir()
    run_dir = tmp_path / "runs" / "run1"
    run_dir.mkdir(parents=True)
    (run_dir / "final_model.safetensors").write_bytes(b"weights")
    (run_dir / "config.yaml").write_text("env: {}\n")

    return {
        "root": root, "checkout": checkout, "carla_root": carla_root, "carl_work": carl_work, "bin": bin_dir, "server_bin": server_bin,
        "run_dir": run_dir, "server_starts": server_starts, "evaluator_calls": evaluator_calls,
        "validation_routes": validation_routes_path, "port_locks": port_locks,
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
        PORT_LOCK_DIR=str(job["port_locks"]),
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


def test_a_frozen_carla_server_is_ended_and_the_route_driven_again(carla_v2_job):
    """A CARLA server that freezes stays alive and answers nothing, and the evaluator, after the client's time-out, waits
    for it again and again (jobs 15100 and 15113 stood so for an hour and more). The job ends the server at the first
    time-out in the evaluator's log and drives the route again on a fresh one, which stays for the next route."""
    res = run_v2(carla_v2_job, WORKERS="1", SEEDS="0", FREEZE_FIRST_ROUTE_1="1", FREEZE_POLL_S="0.2")  # run_v2: 120 s
    assert res.returncode == 0, res.stdout + res.stderr

    starts = carla_v2_job["server_starts"].read_text().splitlines()
    assert len(starts) == 2, starts
    calls = carla_v2_job["evaluator_calls"].read_text().splitlines()
    assert [c.split("|")[0] for c in calls] == ["1:0", "1:0", "0:0"]
    frozen, retry, route0 = [c.split("|")[2] for c in calls]
    assert frozen != retry
    assert retry == route0
    assert "[w0 gpu0 route1 s0] the CARLA server is frozen" in res.stdout
    assert "[w0] route 1 seed 0 attempt 1 failed" in res.stdout
    assert "2 route records of 2 route runs" in res.stdout


def call_fields(call: str) -> dict:
    """The key=value fields of one evaluator call line (after the leading "<route>:<seed>")."""
    return dict(field.split("=", 1) for field in call.split("|")[1:])


def hold_port_slots(job, *bases):
    """Holds the port ranges of `bases` as another CARLA job of the node does, until the returned files are closed."""
    held = []
    for base in bases:
        handle = open(job["port_locks"] / f"spc_carla_ports_{socket.gethostname().split('.')[0]}_{base}.lock", "w")
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        held.append(handle)
    return held


def evaluator_ports(job):
    return sorted({int(call_fields(c)["port"]) for c in job["evaluator_calls"].read_text().splitlines()})


def test_a_job_takes_the_first_port_range_no_other_job_of_the_node_holds(carla_v2_job):
    """longest6 v2 asks for part of a node (user, 2026-12-09), so another CARLA job may run beside it and start in
    the same second, before either's servers listen: the job takes a range by its lock file and passes over a held
    one. Up to 32 workers fit a slot: 12000, then 14000."""
    alone = run_v2(carla_v2_job, WORKERS="2")
    assert alone.returncode == 0, alone.stdout + alone.stderr
    assert evaluator_ports(carla_v2_job) == [12000, 12050]
    carla_v2_job["evaluator_calls"].unlink()
    held = hold_port_slots(carla_v2_job, 12000)
    beside = run_v2(carla_v2_job, WORKERS="2")
    for handle in held:
        handle.close()
    assert beside.returncode == 0, beside.stdout + beside.stderr
    assert "port base 12000: another CARLA job of this node holds it" in beside.stderr
    assert evaluator_ports(carla_v2_job) == [14000, 14050]
    assert "port base 14000: rpc 14000+50w" in beside.stdout
    # the first job's locks went with it: the next one gets 12000 again
    carla_v2_job["evaluator_calls"].unlink()
    again = run_v2(carla_v2_job, WORKERS="2")
    assert again.returncode == 0 and evaluator_ports(carla_v2_job) == [12000, 12050]


def test_a_job_of_more_than_32_workers_needs_two_slots_side_by_side(carla_v2_job):
    """64 workers from 12000 reach into the slot of 14000, so a job of more than 32 workers (town13_val: 64) takes
    both, and with one of them held it takes 22000 with 24000."""
    held = hold_port_slots(carla_v2_job, 14000)
    res = run_v2(carla_v2_job, BENCHMARK="town13_val", SEEDS="0")
    assert res.returncode == 0, res.stdout + res.stderr
    assert evaluator_ports(carla_v2_job) == [22000, 22050, 22100]
    # while a job of up to 32 workers still fits 12000 beside the held 14000
    carla_v2_job["evaluator_calls"].unlink()
    small = run_v2(carla_v2_job, WORKERS="2")
    assert small.returncode == 0 and evaluator_ports(carla_v2_job) == [12000, 12050]
    for handle in held:
        handle.close()


def test_a_node_whose_port_ranges_are_all_held_stops_the_job_before_a_carla_server_starts(carla_v2_job):
    held = hold_port_slots(carla_v2_job, 12000, 14000, 22000, 24000)
    res = run_v2(carla_v2_job, WORKERS="2")
    for handle in held:
        handle.close()
    assert res.returncode != 0 and "no free port range for 2 workers on this node" in res.stdout + res.stderr
    assert not carla_v2_job["server_starts"].exists()


def test_a_carla_server_that_could_not_bind_its_port_is_never_driven(carla_v2_job):
    """A CARLA server whose port another process holds stays alive, and the port answers, from the other process: two
    jobs that took one port range drove each other's servers (jobs 14747 and 14748). Such a server is not used: no
    evaluator starts, every attempt says why, and the job's table shows the route runs that are missing."""
    res = run_v2(carla_v2_job, WORKERS="1", SEEDS="0", MAX_ATTEMPTS="2", BIND_FAILS="1")
    assert not carla_v2_job["evaluator_calls"].exists()
    assert res.stdout.count("belongs to another process (bind: Address already in use)") == 4  # 2 routes x 2 attempts
    assert "0 route records of 2 route runs" in res.stdout


@pytest.mark.parametrize("how", ["the job has no GPU", "NUM_GPUS=0 is given"])
def test_a_job_without_a_gpu_drives_every_route_run_and_shows_the_evaluator_none(carla_v2_job, how):
    """The job computes on no GPU (CARLA under -nullrhi, the policy server and the agent on the CPU), so it runs in an
    allocation without one, or with NUM_GPUS=0 in one that has some: every route run is driven, and the evaluator's
    CUDA_VISIBLE_DEVICES is empty."""
    settings = {"NUM_GPUS": "0"}
    if how == "the job has no GPU":
        make_executable(carla_v2_job["bin"] / "nvidia-smi", "#!/bin/bash\necho 'No devices were found'\nexit 6\n")
        settings = {}
    res = run_v2(carla_v2_job, WORKERS="2", **settings)
    assert res.returncode == 0, res.stdout + res.stderr
    assert "4 route runs over 2 workers on 0 GPUs" in res.stdout
    calls = carla_v2_job["evaluator_calls"].read_text().splitlines()
    assert sorted(c.split("|")[0] for c in calls) == ["0:0", "0:1", "1:0", "1:1"]
    assert {call_fields(c)["cuda"] for c in calls} == {""}
    assert all("-nullrhi" in start for start in carla_v2_job["server_starts"].read_text().splitlines())
    (out_dir,) = (carla_v2_job["run_dir"] / "eval").glob("carla_longest6_v2_*_8888")
    assert "gpus 0\n" in (out_dir / "run_info.txt").read_text()


def test_with_gpus_each_evaluator_is_shown_the_gpu_of_its_worker(carla_v2_job):
    """With GPUs (two here) the workers share them round-robin and each evaluator sees its worker's alone."""
    res = run_v2(carla_v2_job, WORKERS="2")
    assert res.returncode == 0, res.stdout + res.stderr
    assert "4 route runs over 2 workers on 2 GPUs" in res.stdout
    shown = {call_fields(c)["cuda"] for c in carla_v2_job["evaluator_calls"].read_text().splitlines()}
    assert shown and shown <= {"0", "1"}


@pytest.mark.parametrize(
    "settings, message",
    [
        ({"NUM_GPUS": "9"}, "NUM_GPUS=9 must be 0..8"),
        ({"NUM_GPUS": "two"}, "NUM_GPUS=two must be 0..8"),
        ({"NUM_GPUS": "0", "CARLA_VIEW": "1"}, "CARLA_VIEW=1 renders on a GPU, and this job has none"),
    ],
)
def test_an_impossible_gpu_count_and_a_rendering_job_without_a_gpu_are_refused(carla_v2_job, settings, message):
    """NUM_GPUS is 0 to 8, and the chase camera of CARLA_VIEW=1 is the one thing that needs a GPU: both stop the job
    before a CARLA server starts."""
    res = run_v2(carla_v2_job, **settings)
    assert res.returncode != 0 and message in res.stdout + res.stderr, res.stdout + res.stderr
    assert not carla_v2_job["server_starts"].exists()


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
        ({"BENCHMARK": "town12"}, "must be longest6, town13_val or town13_1_0"),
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


# (benchmark, results folder, COSIM_STATIC_PROPS or COSIM_PARKED_CARS of the caller, the value the agent gets, the
# folder's tag): Town13 validation sends the props unless told not to, longest6 only when told to, and a folder is
# tagged when its run differs from its benchmark's default
PROP_SETTING_CASES = [
    ("town13_val", "carla_town13_val", None, "1", None),
    ("town13_val", "carla_town13_val", "1", "1", None),
    ("town13_val", "carla_town13_val", "0", "0", "_no{}_"),
    ("longest6", "carla_longest6_v2", None, "0", None),
    ("longest6", "carla_longest6_v2", "0", "0", None),
    ("longest6", "carla_longest6_v2", "1", "1", "_{}_"),
]


@pytest.mark.parametrize("benchmark, folder, setting, expected, tag", PROP_SETTING_CASES)
def test_static_props_reach_the_agent_and_name_the_results_folder(carla_v2_job, benchmark, folder, setting, expected, tag):
    """COSIM_STATIC_PROPS (the agent's option: static props on a driving lane as partners; on by default for Town13
    validation, off for longest6) reaches every evaluator as 0 or 1; run_info.txt has it, and a results folder of a
    run that differs from its benchmark's default says so in its name."""
    settings = {} if setting is None else {"COSIM_STATIC_PROPS": setting}
    res = run_v2(carla_v2_job, BENCHMARK=benchmark, SEEDS="0", **settings)
    assert res.returncode == 0, res.stdout + res.stderr
    out_dirs = list((carla_v2_job["run_dir"] / "eval").glob(f"{folder}_*_8888"))
    assert len(out_dirs) == 1
    if tag is None:
        assert "staticprops" not in out_dirs[0].name
    else:
        assert tag.format("staticprops") in out_dirs[0].name
    assert "parkedcars" not in out_dirs[0].name
    assert f"static_props {expected}" in (out_dirs[0] / "run_info.txt").read_text().splitlines()
    calls = carla_v2_job["evaluator_calls"].read_text().splitlines()
    assert calls
    for call in calls:
        assert call_fields(call)["props"] == expected, call


@pytest.mark.parametrize(
    "benchmark, setting, reaches_agent, in_run_info, tag",
    [
        ("town13_val", None, "0", "0", None),  # the benchmark's own default: the measured stopped time
        ("town13_val", "1", "1", "1", "_zerostopped1_"),
        ("town13_val", "0", "0", "0", "_zerostopped0_"),
        ("longest6", None, "<unset>", "1", None),  # the server's default, as before
        ("longest6", "0", "0", "0", "_zerostopped0_"),
    ],
)
def test_town13_val_reads_the_measured_stopped_time_of_other_vehicles_and_longest6_zeroes_it(
    carla_v2_job, benchmark, setting, reaches_agent, in_run_info, tag
):
    """COSIM_ZERO_PARTNER_STOPPED_TIME: town13_val hands the agent 0 when the caller set none (user, 2026-12-09:
    "turn it off for town 13 please."), longest6 leaves it to the server (1). A caller's value wins on both.
    run_info.txt has the value the server reads, and only a value the caller set names the results folder."""
    settings = {} if setting is None else {"COSIM_ZERO_PARTNER_STOPPED_TIME": setting}
    res = run_v2(carla_v2_job, BENCHMARK=benchmark, SEEDS="0", **settings)
    assert res.returncode == 0, res.stdout + res.stderr
    folder = "carla_town13_val" if benchmark == "town13_val" else "carla_longest6_v2"
    out_dirs = list((carla_v2_job["run_dir"] / "eval").glob(f"{folder}_*_8888"))
    assert len(out_dirs) == 1
    if tag is None:
        assert "_zerostopped" not in out_dirs[0].name
    else:
        assert tag in out_dirs[0].name
    assert f"zero_partner_stopped_time {in_run_info}" in (out_dirs[0] / "run_info.txt").read_text().splitlines()
    calls = carla_v2_job["evaluator_calls"].read_text().splitlines()
    assert len(calls) == (3 if benchmark == "town13_val" else 2)
    for call in calls:
        assert call_fields(call)["zero_stopped"] == reaches_agent, call


@pytest.mark.parametrize("benchmark, folder", [("town13_val", "carla_town13_val"), ("longest6", "carla_longest6_v2")])
@pytest.mark.parametrize("setting, tagged", [(None, False), ("1", False), ("0", True)])
def test_open_doors_reach_the_agent_and_a_run_without_them_names_its_results_folder(
    carla_v2_job, benchmark, folder, setting, tagged
):
    """COSIM_OPEN_DOORS (the agent's option: a vehicle's open door as a partner; on by default) reaches every
    evaluator as 1 or 0; run_info.txt has it, and a results folder of a run without the doors says so in its name."""
    settings = {} if setting is None else {"COSIM_OPEN_DOORS": setting}
    res = run_v2(carla_v2_job, BENCHMARK=benchmark, SEEDS="0", **settings)
    assert res.returncode == 0, res.stdout + res.stderr
    out_dirs = list((carla_v2_job["run_dir"] / "eval").glob(f"{folder}_*_8888"))
    assert len(out_dirs) == 1
    assert ("_nodoors_" in out_dirs[0].name) == tagged
    expected = "0" if tagged else "1"
    assert f"open_doors {expected}" in (out_dirs[0] / "run_info.txt").read_text().splitlines()
    calls = carla_v2_job["evaluator_calls"].read_text().splitlines()
    assert calls
    for call in calls:
        assert call_fields(call)["doors"] == expected, call


@pytest.mark.parametrize("benchmark", ["town13_val", "longest6"])
@pytest.mark.parametrize(
    "settings, reaches_server",
    [
        ({}, "50,100000,0"),  # one replay page per route: the 50 nearest partners, up to the server's limit of ticks
        ({"COSIM_OBS_HTML_MAX_STEPS": "5000"}, "50,5000,0"),  # a page per 5,000 ticks
        ({"COSIM_OBS_HTML_COMPACT": "0", "COSIM_OBS_HTML_MAX_STEPS": "20000", "COSIM_OBS_HTML_MAX_PARTS": "1"},
         "0,20000,1"),  # the reference's replay: every slot of a route's first 20,000 ticks
    ],
)
def test_a_routes_replay_is_one_page_of_the_nearest_partners_unless_the_caller_sets_otherwise(
    carla_v2_job, benchmark, settings, reaches_server
):
    """The policy server of every route run (the evaluator's child: it inherits the environment) reads
    COSIM_OBS_HTML_COMPACT, COSIM_OBS_HTML_MAX_STEPS and COSIM_OBS_HTML_MAX_PARTS as the job set them."""
    res = run_v2(carla_v2_job, BENCHMARK=benchmark, SEEDS="0", **settings)
    assert res.returncode == 0, res.stdout + res.stderr
    calls = carla_v2_job["evaluator_calls"].read_text().splitlines()
    assert calls
    for call in calls:
        assert call_fields(call)["replay"] == reaches_server, call


def test_an_open_doors_setting_that_is_neither_0_nor_1_is_refused(carla_v2_job):
    res = run_v2(carla_v2_job, BENCHMARK="town13_val", SEEDS="0", COSIM_OPEN_DOORS="yes")
    assert res.returncode != 0
    assert 'COSIM_OPEN_DOORS="yes" must be 0 or 1' in res.stdout + res.stderr
    assert list((carla_v2_job["run_dir"] / "eval").glob("carla_*")) == []
    assert not carla_v2_job["server_starts"].exists()


@pytest.mark.parametrize("benchmark, folder, setting, expected, tag", PROP_SETTING_CASES)
def test_parked_cars_reach_the_agent_and_name_the_results_folder(carla_v2_job, benchmark, folder, setting, expected, tag):
    """COSIM_PARKED_CARS (the agent's option: static props on a parking lane as partners; on by default for Town13
    validation, off for longest6) reaches every evaluator as 0 or 1; run_info.txt has it, and a results folder of a
    run that differs from its benchmark's default says so in its name. COSIM_STATIC_PROPS keeps its own default."""
    settings = {} if setting is None else {"COSIM_PARKED_CARS": setting}
    res = run_v2(carla_v2_job, BENCHMARK=benchmark, SEEDS="0", **settings)
    assert res.returncode == 0, res.stdout + res.stderr
    out_dirs = list((carla_v2_job["run_dir"] / "eval").glob(f"{folder}_*_8888"))
    assert len(out_dirs) == 1
    if tag is None:
        assert "parkedcars" not in out_dirs[0].name
    else:
        assert tag.format("parkedcars") in out_dirs[0].name
    assert "staticprops" not in out_dirs[0].name
    static_props = "1" if benchmark == "town13_val" else "0"
    run_info = (out_dirs[0] / "run_info.txt").read_text().splitlines()
    assert f"parked_cars {expected}" in run_info
    assert f"static_props {static_props}" in run_info
    calls = carla_v2_job["evaluator_calls"].read_text().splitlines()
    assert calls
    for call in calls:
        assert call_fields(call)["parked"] == expected, call
        assert call_fields(call)["props"] == static_props, call


def test_a_parked_cars_setting_that_is_neither_0_nor_1_is_refused(carla_v2_job):
    res = run_v2(carla_v2_job, BENCHMARK="town13_val", SEEDS="0", COSIM_PARKED_CARS="yes")
    assert res.returncode != 0
    assert 'COSIM_PARKED_CARS="yes" must be 0 or 1' in res.stdout + res.stderr
    assert list((carla_v2_job["run_dir"] / "eval").glob("carla_*")) == []
    assert not carla_v2_job["server_starts"].exists()


def test_a_static_props_setting_that_is_neither_0_nor_1_is_refused(carla_v2_job):
    res = run_v2(carla_v2_job, BENCHMARK="town13_val", SEEDS="0", COSIM_STATIC_PROPS="yes")
    assert res.returncode != 0
    assert 'COSIM_STATIC_PROPS="yes" must be 0 or 1' in res.stdout + res.stderr
    assert list((carla_v2_job["run_dir"] / "eval").glob("carla_*")) == []
    assert not carla_v2_job["server_starts"].exists()


def test_town13_val_drives_its_routes_file_as_it_is(carla_v2_job):
    """The evaluators read the benchmark's routes file itself, with every scenario: the job writes no routes file of
    its own, and a scenario-dropping setting of an earlier state of this job (DROP_SCENARIOS) changes nothing."""
    before = carla_v2_job["validation_routes"].read_bytes()
    res = run_v2(carla_v2_job, BENCHMARK="town13_val", SEEDS="0", DROP_SCENARIOS="ParkingExit",
                 ROUTES=carla_v2_job["validation_routes"])  # naming the benchmark's own file is no other file
    assert res.returncode == 0, res.stdout + res.stderr
    out_dirs = list((carla_v2_job["run_dir"] / "eval").glob("carla_town13_val_*_8888"))
    assert len(out_dirs) == 1
    assert out_dirs[0].name.startswith("carla_town13_val_seeds0_2"), out_dirs[0].name  # no tag but the seed's
    assert list(out_dirs[0].rglob("*.xml")) == []
    assert f"routes {carla_v2_job['validation_routes']}" in (out_dirs[0] / "run_info.txt").read_text().splitlines()
    calls = carla_v2_job["evaluator_calls"].read_text().splitlines()
    assert sorted(c.split("|")[0] for c in calls) == ["0:0", "1:0", "2:0"]
    for call in calls:
        assert call_fields(call)["routes"] == str(carla_v2_job["validation_routes"]), call
    assert carla_v2_job["validation_routes"].read_bytes() == before


def test_town13_val_refuses_another_routes_file(carla_v2_job, tmp_path):
    """A result named town13_val never comes from a changed routes file (user, 2026-12-09: "we definetly don't drop
    scenarios or hack the benchmark in any other way"): ROUTES with another file stops the job before a results
    folder or a CARLA server exists. longest6 keeps its ROUTES (the reference's setting)."""
    other = tmp_path / "routes_validation_without_parking_exit.xml"
    other.write_text(VALIDATION_ROUTES_XML.replace('type="ParkingExit"', 'type="Nothing"'))
    res = run_v2(carla_v2_job, BENCHMARK="town13_val", SEEDS="0", ROUTES=other)
    assert res.returncode != 0
    assert f"ROUTES={other}: BENCHMARK=town13_val drives {carla_v2_job['validation_routes']} as it is" in res.stdout + res.stderr
    assert list((carla_v2_job["run_dir"] / "eval").glob("carla_*")) == []
    assert not carla_v2_job["server_starts"].exists()

    res = run_v2(carla_v2_job, SEEDS="0", ROUTES=other)
    assert res.returncode == 0, res.stdout + res.stderr
    for call in carla_v2_job["evaluator_calls"].read_text().splitlines():
        assert call_fields(call)["routes"] == str(other), call


@pytest.mark.parametrize(
    "benchmark, folder, setting, expected, tag",
    [
        ("town13_val", "carla_town13_val", None, "1", None),  # the benchmark's own default: the ego may back up
        ("town13_val", "carla_town13_val", "1", "1", None),
        ("town13_val", "carla_town13_val", "0", "0", "_noreverse_"),
        ("longest6", "carla_longest6_v2", None, "0", None),  # as every longest6 result so far
        ("longest6", "carla_longest6_v2", "0", "0", None),
        ("longest6", "carla_longest6_v2", "1", "1", "_reverse_"),
    ],
)
def test_the_reverse_gear_is_on_for_town13_val_and_off_for_longest6(carla_v2_job, benchmark, folder, setting, expected, tag):
    """COSIM_PEDAL_REVERSE (the policy server's option: a standing ego that is asked to drive backwards does so; user,
    2026-12-11: "make it optional. turn it on by default for the Town 13 eval.") reaches every evaluator, and with it
    the server the agent starts, as 0 or 1. run_info.txt has the value the server reads, and a results folder of a run
    that differs from its benchmark's default says so in its name."""
    settings = {} if setting is None else {"COSIM_PEDAL_REVERSE": setting}
    res = run_v2(carla_v2_job, BENCHMARK=benchmark, SEEDS="0", **settings)
    assert res.returncode == 0, res.stdout + res.stderr
    out_dirs = list((carla_v2_job["run_dir"] / "eval").glob(f"{folder}_*_8888"))
    assert len(out_dirs) == 1
    if tag is None:
        assert "reverse" not in out_dirs[0].name
    else:
        assert tag in out_dirs[0].name
    assert f"pedal_reverse {expected}" in (out_dirs[0] / "run_info.txt").read_text().splitlines()
    calls = carla_v2_job["evaluator_calls"].read_text().splitlines()
    assert calls
    for call in calls:
        assert call_fields(call)["reverse"] == expected, call


@pytest.mark.parametrize(
    "benchmark, folder, setting, expected, tag",
    [
        ("town13_val", "carla_town13_val", None, "1", None),  # the benchmark's own default: no slip backwards
        ("town13_val", "carla_town13_val", "1", "1", None),
        ("town13_val", "carla_town13_val", "0", "0", "_slipalways_"),
        ("longest6", "carla_longest6_v2", None, "0", None),  # as every longest6 result so far
        ("longest6", "carla_longest6_v2", "0", "0", None),
        ("longest6", "carla_longest6_v2", "1", "1", "_slipforward_"),
    ],
)
def test_the_slip_is_forward_only_on_town13_val_and_at_every_speed_on_longest6(
    carla_v2_job, benchmark, folder, setting, expected, tag
):
    """COSIM_SLIP_FORWARD_ONLY (the policy server's option: the ego is told CARLA's yaw while it stands or backs up,
    the travel heading's slip only forwards; user, 2026-12-11, on the heading that turned against the steer while
    the ego backed up: "Can you fix it?") reaches every evaluator as 0 or 1, run_info.txt has the value the server
    reads, and a results folder of a run that differs from its benchmark's default says so in its name."""
    settings = {} if setting is None else {"COSIM_SLIP_FORWARD_ONLY": setting}
    res = run_v2(carla_v2_job, BENCHMARK=benchmark, SEEDS="0", **settings)
    assert res.returncode == 0, res.stdout + res.stderr
    out_dirs = list((carla_v2_job["run_dir"] / "eval").glob(f"{folder}_*_8888"))
    assert len(out_dirs) == 1
    if tag is None:
        assert "slip" not in out_dirs[0].name
    else:
        assert tag in out_dirs[0].name
    assert f"slip_forward_only {expected}" in (out_dirs[0] / "run_info.txt").read_text().splitlines()
    calls = carla_v2_job["evaluator_calls"].read_text().splitlines()
    assert calls
    for call in calls:
        assert call_fields(call)["slip"] == expected, call


@pytest.mark.parametrize(
    "benchmark, folder, setting, expected, tag",
    [
        ("town13_val", "carla_town13_val", None, "1", None),  # the default: lines across the lane
        ("town13_val", "carla_town13_val", "1", "1", None),
        ("town13_val", "carla_town13_val", "0", "0", "_stoplinestrigger_"),
        ("longest6", "carla_longest6_v2", None, "1", None),  # since 2026-12-12 as on town13_val
        ("longest6", "carla_longest6_v2", "0", "0", "_stoplinestrigger_"),
    ],
)
def test_stop_sign_lines_span_their_lanes_unless_the_caller_takes_the_trigger_volumes(
    carla_v2_job, benchmark, folder, setting, expected, tag
):
    """COSIM_STOP_SIGN_LANE_LINES (the policy server's option: a stop sign's line spans its lane where the leaderboard
    counts the stop; user, 2026-12-11: "In the town 13 evaluations the model still gets stop sign infractions. This is
    likely due to stop signs not being correctly put into the map of the policy. Fix it.", and 2026-12-12: "Also put the
    same values on longest6 than on Town 13.") reaches every evaluator as 0 or 1, run_info.txt has the value the server
    reads, and the results folder of a run with 0 says so in its name."""
    settings = {} if setting is None else {"COSIM_STOP_SIGN_LANE_LINES": setting}
    res = run_v2(carla_v2_job, BENCHMARK=benchmark, SEEDS="0", **settings)
    assert res.returncode == 0, res.stdout + res.stderr
    out_dirs = list((carla_v2_job["run_dir"] / "eval").glob(f"{folder}_*_8888"))
    assert len(out_dirs) == 1
    if tag is None:
        assert "stoplines" not in out_dirs[0].name
    else:
        assert tag in out_dirs[0].name
    assert f"stop_sign_lane_lines {expected}" in (out_dirs[0] / "run_info.txt").read_text().splitlines()
    calls = carla_v2_job["evaluator_calls"].read_text().splitlines()
    assert calls
    for call in calls:
        assert call_fields(call)["stop_lines"] == expected, call


def test_a_stop_line_setting_that_is_neither_0_nor_1_is_refused(carla_v2_job):
    res = run_v2(carla_v2_job, BENCHMARK="town13_val", SEEDS="0", COSIM_STOP_SIGN_LANE_LINES="yes")
    assert res.returncode != 0
    assert 'COSIM_STOP_SIGN_LANE_LINES="yes" must be 0 or 1' in res.stdout + res.stderr
    assert list((carla_v2_job["run_dir"] / "eval").glob("carla_*")) == []
    assert not carla_v2_job["server_starts"].exists()


@pytest.mark.parametrize(
    "benchmark, folder, setting, expected, tag",
    [
        ("town13_val", "carla_town13_val", None, "0", None),  # the default: the true box
        ("town13_val", "carla_town13_val", "", "0", None),  # empty text is unset
        ("town13_val", "carla_town13_val", "0.0", "0.0", None),
        ("town13_val", "carla_town13_val", "0.8", "0.8", "_twowheelerpad0.8_"),  # the reference's pad
        ("longest6", "carla_longest6_v2", None, "0", None),  # the true box on longest6 too
        ("longest6", "carla_longest6_v2", "0.8", "0.8", "_twowheelerpad0.8_"),
    ],
)
def test_a_two_wheeler_is_shown_its_true_box_on_every_benchmark_unless_the_caller_pads_it(
    carla_v2_job, benchmark, folder, setting, expected, tag
):
    """COSIM_TWO_WHEELER_SIZE_PAD_M (the policy server's option: a two-wheeler's box padded by its own value, 0 unless
    set, where the reference padded it as a walker; user, 2026-12-11: "lets make the smaller bicycles the default
    then") reaches every evaluator, and with it the server the agent starts, as 0 when the caller sets none.
    run_info.txt has the value the server reads, and a results folder of a run with a pad says so in its name."""
    settings = {} if setting is None else {"COSIM_TWO_WHEELER_SIZE_PAD_M": setting}
    res = run_v2(carla_v2_job, BENCHMARK=benchmark, SEEDS="0", **settings)
    assert res.returncode == 0, res.stdout + res.stderr
    out_dirs = list((carla_v2_job["run_dir"] / "eval").glob(f"{folder}_*_8888"))
    assert len(out_dirs) == 1
    if tag is None:
        assert "twowheelerpad" not in out_dirs[0].name
    else:
        assert tag in out_dirs[0].name
    assert f"two_wheeler_size_pad_m {expected}" in (out_dirs[0] / "run_info.txt").read_text().splitlines()
    calls = carla_v2_job["evaluator_calls"].read_text().splitlines()
    assert calls
    for call in calls:
        assert call_fields(call)["two_wheeler_pad"] == expected, call


@pytest.mark.parametrize("value", ["abc", "-1", "0,5", "1e1", "inf"])
def test_a_two_wheeler_pad_that_is_not_a_number_of_metres_is_refused(carla_v2_job, value):
    res = run_v2(carla_v2_job, BENCHMARK="town13_val", SEEDS="0", COSIM_TWO_WHEELER_SIZE_PAD_M=value)
    assert res.returncode != 0
    assert f'COSIM_TWO_WHEELER_SIZE_PAD_M="{value}" must be a number of metres >= 0' in res.stdout + res.stderr
    assert list((carla_v2_job["run_dir"] / "eval").glob("carla_*")) == []
    assert not carla_v2_job["server_starts"].exists()


@pytest.mark.parametrize(
    "name, field, run_info_key, reference, tag_word",
    [
        ("COSIM_PERCEIVED_SIZE_MARGIN_M", "size_margin", "perceived_size_margin_m", "0.2", "sizemargin"),
        ("COSIM_STANDSTILL_JERK_DEADBAND_MPS3", "deadband", "standstill_jerk_deadband_mps3", "1.5", "deadband"),
    ],
)
@pytest.mark.parametrize(
    "benchmark, folder, setting, expected, tagged",
    [
        ("town13_val", "carla_town13_val", None, "0", False),  # the benchmark's own default
        ("town13_val", "carla_town13_val", "", "0", False),  # empty text is unset
        ("town13_val", "carla_town13_val", "0", "0", False),
        ("town13_val", "carla_town13_val", "0.3", "0.3", True),
        ("longest6", "carla_longest6_v2", None, None, False),  # the server's, the reference's, as every result so far
        ("longest6", "carla_longest6_v2", "0", "0", True),
    ],
)
def test_the_ego_is_shown_its_true_box_and_no_standstill_deadband_on_town13_val_and_the_references_on_longest6(
    carla_v2_job, name, field, run_info_key, reference, tag_word, benchmark, folder, setting, expected, tagged
):
    """COSIM_PERCEIVED_SIZE_MARGIN_M and COSIM_STANDSTILL_JERK_DEADBAND_MPS3 (the policy server's options, the
    reference's 0.2 m and 1.5 m/s^3 unless set; user, 2026-12-11, on Town13: "I want to keep this setting as default
    for now"): town13_val hands every evaluator 0, longest6 leaves them unset. run_info.txt has the value the server
    reads, and a results folder of a run that differs from its benchmark's default says so in its name."""
    settings = {} if setting is None else {name: setting}
    res = run_v2(carla_v2_job, BENCHMARK=benchmark, SEEDS="0", **settings)
    assert res.returncode == 0, res.stdout + res.stderr
    out_dirs = list((carla_v2_job["run_dir"] / "eval").glob(f"{folder}_*_8888"))
    assert len(out_dirs) == 1
    if tagged:
        assert f"_{tag_word}{setting}_" in out_dirs[0].name
    else:
        assert tag_word not in out_dirs[0].name
    told = reference if expected is None else expected
    assert f"{run_info_key} {told}" in (out_dirs[0] / "run_info.txt").read_text().splitlines()
    calls = carla_v2_job["evaluator_calls"].read_text().splitlines()
    assert calls
    for call in calls:
        assert call_fields(call)[field] == ("<unset>" if expected is None else expected), call


@pytest.mark.parametrize("name, unit", [("COSIM_PERCEIVED_SIZE_MARGIN_M", "metres"),
                                        ("COSIM_STANDSTILL_JERK_DEADBAND_MPS3", "m/s^3")])
@pytest.mark.parametrize("value", ["abc", "-1", "0,5", "1e1", "inf"])
def test_a_size_margin_or_deadband_that_is_not_a_number_at_least_0_is_refused(carla_v2_job, name, unit, value):
    res = run_v2(carla_v2_job, BENCHMARK="town13_val", SEEDS="0", **{name: value})
    assert res.returncode != 0
    assert f'{name}="{value}" must be a number of {unit} >= 0' in res.stdout + res.stderr
    assert list((carla_v2_job["run_dir"] / "eval").glob("carla_*")) == []
    assert not carla_v2_job["server_starts"].exists()


def test_a_slip_setting_that_is_neither_0_nor_1_is_refused(carla_v2_job):
    res = run_v2(carla_v2_job, BENCHMARK="town13_val", SEEDS="0", COSIM_SLIP_FORWARD_ONLY="yes")
    assert res.returncode != 0
    assert 'COSIM_SLIP_FORWARD_ONLY="yes" must be 0 or 1' in res.stdout + res.stderr
    assert list((carla_v2_job["run_dir"] / "eval").glob("carla_*")) == []
    assert not carla_v2_job["server_starts"].exists()


def test_a_reverse_setting_that_is_neither_0_nor_1_is_refused(carla_v2_job):
    res = run_v2(carla_v2_job, BENCHMARK="town13_val", SEEDS="0", COSIM_PEDAL_REVERSE="yes")
    assert res.returncode != 0
    assert 'COSIM_PEDAL_REVERSE="yes" must be 0 or 1' in res.stdout + res.stderr
    assert list((carla_v2_job["run_dir"] / "eval").glob("carla_*")) == []
    assert not carla_v2_job["server_starts"].exists()


@pytest.mark.parametrize("benchmark, folder", [("town13_val", "carla_town13_val"), ("longest6", "carla_longest6_v2")])
@pytest.mark.parametrize(
    "setting, reaches_server, tag",
    [
        (None, "<unset>", None),  # this run has no limit in its settings: the reference's 5 m/s^2
        ("", "", None),  # empty text is unset
        ("7", "7", "_brake7_"),
        ("7.5", "7.5", "_brake7.5_"),
    ],
)
def test_a_braking_limit_reaches_the_server_and_names_the_results_folder(
    carla_v2_job, benchmark, folder, setting, reaches_server, tag
):
    """COSIM_BRAKE_LIMIT_MPS2 (the policy server's option, not in the reference: the ego's strongest braking that the
    policy is told, for a run trained with env.brake_limit_random_max_mps2) reaches every evaluator, and with it the
    server the agent starts, as the caller set it; unset stays unset. run_info.txt has the value the server reads
    (empty: the reference's 5 m/s^2), and a results folder of a run with a limit says so in its name."""
    settings = {} if setting is None else {"COSIM_BRAKE_LIMIT_MPS2": setting}
    res = run_v2(carla_v2_job, BENCHMARK=benchmark, SEEDS="0", **settings)
    assert res.returncode == 0, res.stdout + res.stderr
    out_dirs = list((carla_v2_job["run_dir"] / "eval").glob(f"{folder}_*_8888"))
    assert len(out_dirs) == 1
    if tag is None:
        assert "_brake" not in out_dirs[0].name
    else:
        assert tag in out_dirs[0].name
    in_run_info = setting or ""
    assert f"brake_limit_mps2 {in_run_info}" in (out_dirs[0] / "run_info.txt").read_text().splitlines()
    calls = carla_v2_job["evaluator_calls"].read_text().splitlines()
    assert calls
    for call in calls:
        assert call_fields(call)["brake"] == reaches_server, call


@pytest.mark.parametrize("benchmark, folder", [("town13_val", "carla_town13_val"), ("longest6", "carla_longest6_v2")])
@pytest.mark.parametrize(
    "trained, setting, reaches_server, tag",
    [
        ("11.0", None, "7", "_brake7_"),  # the trainer's default since 2026-12-13
        ("7.0", None, "7", "_brake7_"),
        ("11.0", "6", "6", "_brake6_"),  # the caller's value wins
        ("11.0", "", "", None),  # empty text: the reference's 5 m/s^2
        ("6.5", None, "<unset>", None),  # trained below 7: the server would refuse it
        ("null", None, "<unset>", None),  # a run from before the key was the default, or without it
    ],
)
def test_a_run_trained_with_a_braking_limit_is_told_the_carla_cars(
    carla_v2_job, benchmark, folder, trained, setting, reaches_server, tag
):
    """A run whose settings have env.brake_limit_random_max_mps2 of 7 or more is told 7 m/s^2, what CARLA 0.9.15's cars
    brake at, unless the caller names another limit."""
    (carla_v2_job["run_dir"] / "config_full.yaml").write_text(
        f"env:\n  num_agents: 1024\n  brake_limit_random_max_mps2: {trained}\n  accel_scale_random_max: 3.0\n"
    )
    settings = {} if setting is None else {"COSIM_BRAKE_LIMIT_MPS2": setting}
    res = run_v2(carla_v2_job, BENCHMARK=benchmark, SEEDS="0", **settings)
    assert res.returncode == 0, res.stdout + res.stderr
    out_dirs = list((carla_v2_job["run_dir"] / "eval").glob(f"{folder}_*_8888"))
    assert len(out_dirs) == 1
    assert (tag in out_dirs[0].name) if tag else ("_brake" not in out_dirs[0].name)
    told = reaches_server if tag else ""
    assert f"brake_limit_mps2 {told}" in (out_dirs[0] / "run_info.txt").read_text().splitlines()
    calls = carla_v2_job["evaluator_calls"].read_text().splitlines()
    assert calls and all(call_fields(call)["brake"] == reaches_server for call in calls), calls


@pytest.mark.parametrize("benchmark, folder", [("town13_val", "carla_town13_val"), ("longest6", "carla_longest6_v2")])
@pytest.mark.parametrize(
    "trained, settings, reaches_server, tag",
    [
        # the trainer's defaults since 2026-12-14
        (("11.0", "0.85", "8.0"), {}, ("7", "0.83", "7"), "_brake7_steer0.83_lateral7_"),
        (("11.0", "0.83", "7.0"), {}, ("7", "0.83", "7"), "_brake7_steer0.83_lateral7_"),
        # the caller's values win, also the empty text: the reference's limit
        (("11.0", "0.85", "8.0"), {"COSIM_STEER_LIMIT_RAD": "0.7"}, ("7", "0.7", "7"), "_brake7_steer0.7_lateral7_"),
        (("11.0", "0.85", "8.0"), {"COSIM_LATERAL_LIMIT_MPS2": ""}, ("7", "0.83", ""), "_brake7_steer0.83_2"),
        # trained below what the car can do: the server would refuse it; without a key there is no input for it
        (("11.0", "0.8", "6.5"), {}, ("7", "<unset>", "<unset>"), "_brake7_2"),
        (("11.0", "null", "null"), {}, ("7", "<unset>", "<unset>"), "_brake7_2"),
        (("null", "null", "null"), {}, ("<unset>", "<unset>", "<unset>"), None),
    ],
)
def test_a_run_trained_with_the_cars_limits_is_told_the_carla_cars(
    carla_v2_job, benchmark, folder, trained, settings, reaches_server, tag
):
    """A run whose settings draw the steering and the lateral limit up to 0.83 rad and 7 m/s^2 or beyond is told these, what
    the leaderboards' car can do, unless the caller names others; as the braking limit (the test above)."""
    (carla_v2_job["run_dir"] / "config_full.yaml").write_text(
        f"env:\n  num_agents: 1024\n  brake_limit_random_max_mps2: {trained[0]}\n  accel_scale_random_max: 3.0\n"
        f"  steer_limit_random_max_rad: {trained[1]}\n  lateral_limit_random_max_mps2: {trained[2]}\n"
    )
    res = run_v2(carla_v2_job, BENCHMARK=benchmark, SEEDS="0", **settings)
    assert res.returncode == 0, res.stdout + res.stderr
    out_dirs = list((carla_v2_job["run_dir"] / "eval").glob(f"{folder}_*_8888"))
    assert len(out_dirs) == 1
    assert (tag in out_dirs[0].name) if tag else not any(t in out_dirs[0].name for t in ("_brake", "_steer", "_lateral"))
    told = ["" if value == "<unset>" else value for value in reaches_server]
    run_info = (out_dirs[0] / "run_info.txt").read_text().splitlines()
    for line in (f"brake_limit_mps2 {told[0]}", f"steer_limit_rad {told[1]}", f"lateral_limit_mps2 {told[2]}"):
        assert line in run_info
    calls = carla_v2_job["evaluator_calls"].read_text().splitlines()
    assert calls
    for call in calls:
        assert tuple(call_fields(call)[name] for name in ("brake", "steer", "lateral")) == reaches_server, call


@pytest.mark.parametrize("benchmark, folder", [("town13_val", "carla_town13_val"), ("longest6", "carla_longest6_v2")])
def test_the_steering_and_lateral_limits_reach_the_server_and_name_the_results_folder(carla_v2_job, benchmark, folder):
    """COSIM_STEER_LIMIT_RAD and COSIM_LATERAL_LIMIT_MPS2 (ours, as the braking limit, for runs trained with
    env.steer_limit_random_max_rad and env.lateral_limit_random_max_mps2) reach every evaluator as the caller set them,
    run_info.txt has them, and the results folder says so in its name."""
    settings = {"COSIM_BRAKE_LIMIT_MPS2": "7", "COSIM_STEER_LIMIT_RAD": "0.83", "COSIM_LATERAL_LIMIT_MPS2": "7"}
    res = run_v2(carla_v2_job, BENCHMARK=benchmark, SEEDS="0", **settings)
    assert res.returncode == 0, res.stdout + res.stderr
    out_dirs = list((carla_v2_job["run_dir"] / "eval").glob(f"{folder}_*_8888"))
    assert len(out_dirs) == 1
    assert "_brake7_steer0.83_lateral7_" in out_dirs[0].name
    run_info = (out_dirs[0] / "run_info.txt").read_text().splitlines()
    assert "steer_limit_rad 0.83" in run_info and "lateral_limit_mps2 7" in run_info
    calls = carla_v2_job["evaluator_calls"].read_text().splitlines()
    assert calls
    for call in calls:
        assert call_fields(call)["steer"] == "0.83" and call_fields(call)["lateral"] == "7", call


@pytest.mark.parametrize("name, unit", [("COSIM_STEER_LIMIT_RAD", "rad"), ("COSIM_LATERAL_LIMIT_MPS2", "m/s^2")])
def test_a_steering_or_lateral_limit_that_is_not_a_positive_number_is_refused(carla_v2_job, name, unit):
    """As a braking limit: before a results folder or a CARLA server exists."""
    res = run_v2(carla_v2_job, BENCHMARK="town13_val", SEEDS="0", **{name: "0.0"})
    assert res.returncode != 0
    assert f'{name}="0.0" must be a positive number of {unit}' in res.stdout + res.stderr
    assert list((carla_v2_job["run_dir"] / "eval").glob("carla_*")) == []
    assert not carla_v2_job["server_starts"].exists()


@pytest.mark.parametrize("value", ["abc", "0", "0.0", "-1", "7,5", "1e1"])
def test_a_braking_limit_that_is_not_a_positive_number_is_refused(carla_v2_job, value):
    """A value that is not a positive decimal number stops the job before a results folder or a CARLA server exists
    (the policy server refuses a positive one outside the run's trained range itself, through --print-settings)."""
    res = run_v2(carla_v2_job, BENCHMARK="town13_val", SEEDS="0", COSIM_BRAKE_LIMIT_MPS2=value)
    assert res.returncode != 0
    assert f'COSIM_BRAKE_LIMIT_MPS2="{value}" must be a positive number of m/s^2' in res.stdout + res.stderr
    assert list((carla_v2_job["run_dir"] / "eval").glob("carla_*")) == []
    assert not carla_v2_job["server_starts"].exists()


@pytest.mark.parametrize(
    "benchmark, folder, setting, reaches_server, tag",
    [
        ("town13_val", "carla_town13_val", None, "2.6", None),  # the default
        ("town13_val", "carla_town13_val", "", "2.6", None),  # empty text is unset
        ("town13_val", "carla_town13_val", "2.6", "2.6", None),
        ("town13_val", "carla_town13_val", "2.5", "2.5", "_accel2.5_"),  # the reference's, as before 2026-12-12
        ("town13_val", "carla_town13_val", "3.75", "3.75", "_accel3.75_"),
        ("longest6", "carla_longest6_v2", None, "2.6", None),
        ("longest6", "carla_longest6_v2", "2.5", "2.5", "_accel2.5_"),
    ],
)
def test_an_acceleration_cap_reaches_the_server_and_names_the_results_folder(
    carla_v2_job, benchmark, folder, setting, reaches_server, tag
):
    """COSIM_ACCEL_LIMIT_MPS2 (the policy server's option, not in the reference: the ego's positive acceleration cap
    that the policy is told as C_acc) reaches every evaluator, and with it the server the agent starts, as 2.6 when the
    caller sets none (user, 2026-12-12: "Also make those the default values.", "Also put the same values on longest6 than
    on Town 13."). run_info.txt has the value the server reads, and the results folder of a run with another cap says so
    in its name, after the braking limit's tag."""
    settings = {} if setting is None else {"COSIM_ACCEL_LIMIT_MPS2": setting}
    res = run_v2(carla_v2_job, BENCHMARK=benchmark, SEEDS="0", **settings)
    assert res.returncode == 0, res.stdout + res.stderr
    out_dirs = list((carla_v2_job["run_dir"] / "eval").glob(f"{folder}_*_8888"))
    assert len(out_dirs) == 1
    if tag is None:
        assert "_accel" not in out_dirs[0].name
    else:
        assert tag in out_dirs[0].name
    assert f"accel_limit_mps2 {reaches_server}" in (out_dirs[0] / "run_info.txt").read_text().splitlines()
    calls = carla_v2_job["evaluator_calls"].read_text().splitlines()
    assert calls
    for call in calls:
        assert call_fields(call)["accel"] == reaches_server, call


def test_the_braking_limit_and_the_acceleration_cap_name_the_results_folder_together(carla_v2_job):
    res = run_v2(carla_v2_job, BENCHMARK="town13_val", SEEDS="0", COSIM_BRAKE_LIMIT_MPS2="7",
                 COSIM_ACCEL_LIMIT_MPS2="3.75")
    assert res.returncode == 0, res.stdout + res.stderr
    out_dirs = list((carla_v2_job["run_dir"] / "eval").glob("carla_town13_val_*_8888"))
    assert len(out_dirs) == 1
    assert out_dirs[0].name.startswith("carla_town13_val_seeds0_brake7_accel3.75_")


@pytest.mark.parametrize("value", ["abc", "0", "0.0", "-1", "3,75", "1e1"])
def test_an_acceleration_cap_that_is_not_a_positive_number_is_refused(carla_v2_job, value):
    """A value that is not a positive decimal number stops the job before a results folder or a CARLA server exists
    (the policy server refuses a positive one outside the trained C_acc range itself, through --print-settings)."""
    res = run_v2(carla_v2_job, BENCHMARK="town13_val", SEEDS="0", COSIM_ACCEL_LIMIT_MPS2=value)
    assert res.returncode != 0
    assert f'COSIM_ACCEL_LIMIT_MPS2="{value}" must be a positive number of m/s^2' in res.stdout + res.stderr
    assert list((carla_v2_job["run_dir"] / "eval").glob("carla_*")) == []
    assert not carla_v2_job["server_starts"].exists()


@pytest.mark.parametrize(
    "benchmark, folder, setting, reaches_server, tag",
    [
        ("town13_val", "carla_town13_val", None, "5", None),  # the default
        ("town13_val", "carla_town13_val", "", "5", None),  # empty text is unset
        ("town13_val", "carla_town13_val", "5", "5", None),
        ("town13_val", "carla_town13_val", "10", "10", "_goalradius10_"),  # the reference's, as before 2026-12-12
        ("town13_val", "carla_town13_val", "4.5", "4.5", "_goalradius4.5_"),
        ("longest6", "carla_longest6_v2", None, "5", None),
        ("longest6", "carla_longest6_v2", "10", "10", "_goalradius10_"),
    ],
)
def test_a_goal_radius_reaches_the_server_and_names_the_results_folder(
    carla_v2_job, benchmark, folder, setting, reaches_server, tag
):
    """COSIM_GOAL_RADIUS_M (the policy server's option, not in the reference: the distance at which a goal counts as
    reached, which the policy is told) reaches every evaluator, and with it the server the agent starts, as 5 when the
    caller sets none (user, 2026-12-12: "Also make those the default values.", "Also put the same values on longest6 than
    on Town 13."). run_info.txt has the radius driven with, and the results folder of a run with another radius says so
    in its name."""
    settings = {} if setting is None else {"COSIM_GOAL_RADIUS_M": setting}
    res = run_v2(carla_v2_job, BENCHMARK=benchmark, SEEDS="0", **settings)
    assert res.returncode == 0, res.stdout + res.stderr
    out_dirs = list((carla_v2_job["run_dir"] / "eval").glob(f"{folder}_*_8888"))
    assert len(out_dirs) == 1
    if tag is None:
        assert "_goalradius" not in out_dirs[0].name
    else:
        assert tag in out_dirs[0].name
    assert f"goal_radius_m {reaches_server}" in (out_dirs[0] / "run_info.txt").read_text().splitlines()
    calls = carla_v2_job["evaluator_calls"].read_text().splitlines()
    assert calls
    for call in calls:
        assert call_fields(call)["radius"] == reaches_server, call


GOALS_AND_PARKED = ("COSIM_ROUTE_GOAL_LANES", "COSIM_GATE_GOAL_RADIUS_M", "COSIM_PARKED_HORIZON_S")


@pytest.mark.parametrize(
    ("benchmark", "folder", "settings", "driven", "tag"),
    [  # driven: the goals' lanes, the gates' radius and the parked vehicles' horizon, None where there is none
        ("town13_val", "carla_town13_val", {}, ("1", "2", "3"), None),
        ("town13_val", "carla_town13_val", ("1", "2", "3"), ("1", "2", "3"), None),  # the default, named
        ("town13_val", "carla_town13_val", ("0", "", ""), ("0", None, None), "_noroutelanes_nogates_parkedall_2"),
        ("town13_val", "carla_town13_val", {"COSIM_GATE_GOAL_RADIUS_M": ""}, ("1", None, "3"), "_nogates_2"),
        ("town13_val", "carla_town13_val", {"COSIM_PARKED_HORIZON_S": ""}, ("1", "2", None), "_parkedall_2"),
        ("town13_val", "carla_town13_val", {"COSIM_ROUTE_GOAL_LANES": ""}, ("1", "2", "3"), None),
        ("town13_val", "carla_town13_val", ("1", "2.5", "4.5"), ("1", "2.5", "4.5"), "_gate2.5_parkedhorizon4.5_2"),
        ("longest6", "carla_longest6_v2", {}, ("0", None, None), None),
        ("longest6", "carla_longest6_v2", ("0", "", ""), ("0", None, None), None),
        ("longest6", "carla_longest6_v2", ("1", "2", "3"), ("1", "2", "3"), "_routelanes_gate2_parkedhorizon3_2"),
    ],
)
def test_the_goals_lanes_the_gates_and_the_parked_horizon_are_the_benchmarks_unless_set(
    carla_v2_job, benchmark, folder, settings, driven, tag
):
    """COSIM_ROUTE_GOAL_LANES and COSIM_GATE_GOAL_RADIUS_M (the policy server's: the lane a route goal belongs to, and the
    radius of the goals where the route leaves the lane beside it) and COSIM_PARKED_HORIZON_S (the agent's: how soon the ego
    could be at a parked vehicle for it to be sent), none of them the reference's. Town13 drives with all three (user, 2026-12-14:
    "Ok make it the default"), longest6 without. Empty text for one of the last two means none, and the results folder
    of a run that differs from its benchmark's default says so in its name."""
    if isinstance(settings, tuple):
        settings = dict(zip(GOALS_AND_PARKED, settings))
    res = run_v2(carla_v2_job, BENCHMARK=benchmark, SEEDS="0", **settings)
    assert res.returncode == 0, res.stdout + res.stderr
    out_dirs = list((carla_v2_job["run_dir"] / "eval").glob(f"{folder}_*_8888"))
    assert len(out_dirs) == 1
    if tag is None:
        assert not any(part in out_dirs[0].name for part in ("routelanes", "gate", "parked"))
    else:
        assert tag in out_dirs[0].name
    run_info = (out_dirs[0] / "run_info.txt").read_text().splitlines()
    assert f"route_goal_lanes {driven[0]}" in run_info
    assert f"gate_goal_radius_m {driven[1] or ''}" in run_info
    assert f"parked_horizon_s {driven[2] or ''}" in run_info
    calls = carla_v2_job["evaluator_calls"].read_text().splitlines()
    assert calls
    for call in calls:
        fields = call_fields(call)
        assert [fields[name] for name in ("goal_lanes", "gate", "parked_horizon")] == [v or "<unset>" for v in driven], call


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"COSIM_ROUTE_GOAL_LANES": "yes"}, 'COSIM_ROUTE_GOAL_LANES="yes" must be 0 or 1'),
        ({"COSIM_GATE_GOAL_RADIUS_M": "abc"}, 'COSIM_GATE_GOAL_RADIUS_M="abc" must be a positive number of metres'),
        ({"COSIM_GATE_GOAL_RADIUS_M": "0"}, 'COSIM_GATE_GOAL_RADIUS_M="0" must be a positive number of metres'),
        ({"COSIM_GATE_GOAL_RADIUS_M": "-2"}, 'COSIM_GATE_GOAL_RADIUS_M="-2" must be a positive number of metres'),
        ({"COSIM_PARKED_HORIZON_S": "soon"}, 'COSIM_PARKED_HORIZON_S="soon" must be a positive number of seconds'),
        ({"COSIM_PARKED_HORIZON_S": "0.0"}, 'COSIM_PARKED_HORIZON_S="0.0" must be a positive number of seconds'),
    ],
)
def test_a_malformed_goal_lane_gate_or_parked_setting_is_refused(carla_v2_job, settings, message):
    """It stops the job before a results folder or a CARLA server exists."""
    res = run_v2(carla_v2_job, BENCHMARK="town13_val", SEEDS="0", **settings)
    assert res.returncode != 0
    assert message in res.stdout + res.stderr
    assert list((carla_v2_job["run_dir"] / "eval").glob("carla_*")) == []
    assert not carla_v2_job["server_starts"].exists()


@pytest.mark.parametrize("value", ["abc", "0", "0.0", "-1", "4,5", "1e1"])
def test_a_goal_radius_that_is_not_a_positive_number_is_refused(carla_v2_job, value):
    """A value that is not a positive decimal number stops the job before a results folder or a CARLA server exists
    (the policy server refuses a positive one outside the trained [2, 12] m itself, through --print-settings)."""
    res = run_v2(carla_v2_job, BENCHMARK="town13_val", SEEDS="0", COSIM_GOAL_RADIUS_M=value)
    assert res.returncode != 0
    assert f'COSIM_GOAL_RADIUS_M="{value}" must be a positive number of metres' in res.stdout + res.stderr
    assert list((carla_v2_job["run_dir"] / "eval").glob("carla_*")) == []
    assert not carla_v2_job["server_starts"].exists()


@pytest.mark.parametrize("benchmark, folder", [("longest6", "carla_longest6_v2"), ("town13_val", "carla_town13_val")])
def test_the_job_names_its_results_folder_for_its_report(carla_v2_job, tmp_path, benchmark, folder):
    """Into the file of scripts/kesai/eval_then_report.sh, which reports that folder to wandb."""
    folder_file = tmp_path / "result_folder"
    res = run_v2(carla_v2_job, BENCHMARK=benchmark, SEEDS="0", ROUTE_SUBSET="0", RESULT_FOLDER_FILE=folder_file)
    assert res.returncode == 0, res.stdout + res.stderr
    (out,) = (carla_v2_job["run_dir"] / "eval").glob(f"{folder}_*_8888")
    assert folder_file.read_text() == f"{out.resolve()}\n" and (out / "results.csv").is_file()


# --- Town 13 1.0 (BENCHMARK=town13_1_0): the same job with CARLA 1.0, Leaderboard 2.1 and the benchmarking repository ---

# What an evaluator is told of the policy's side of the benchmark: the COSIM_* settings among evaluator_calls' fields
POLICY_FIELDS = (
    "props", "parked", "parked_horizon", "doors", "reverse", "slip", "stop_lines", "brake", "steer", "lateral", "accel", "radius",
    "goal_lanes", "gate", "two_wheeler_pad", "size_margin", "deadband", "replay", "zero_stopped",
)


@pytest.fixture
def carla_1_0_job(carla_v2_job, tmp_path):
    """carla_v2_job with what town13_1_0 takes from elsewhere: a CARLA 1.0 package, whose server is one program that
    ignores SIGTERM, a checkout of the benchmarking repository (evaluator, routes, scoring), and a second Python for
    CaRL's result parser. run_v2 gets them from `settings`."""
    records = carla_v2_job["server_starts"].parent
    carla_root = tmp_path / "CARLA_1.0"
    program = carla_root / "CarlaUnreal" / "Binaries" / "Linux" / "CarlaUnreal-Linux-Shipping"
    make_executable(
        program,
        "#!/bin/bash\ntrap '' TERM\n"
        '[ "$1" = CarlaUnreal ] || { echo "the first argument names the project: CarlaUnreal"; exit 3; }\n'
        'for arg in "$@"; do case "$arg" in -carla-rpc-port=*) port=${arg#-carla-rpc-port=} ;; esac; done\n'
        f'echo "START pid=$$ port=$port home=$HOME args=$*" >> "{carla_v2_job["server_starts"]}"\n'
        f'echo $$ > "{records}/port_$port.up"\n'
        "sleep 300\n",
    )
    # the wheel of CARLA 1.0 in its environment; here a client that takes only a living server's port for answered
    (carla_root / "PythonAPI" / "carla").mkdir(parents=True)
    (carla_root / "PythonAPI" / "carla" / "carla.py").write_text(
        "import os\nfrom pathlib import Path\n"
        "class _World:\n"
        "    def get_map(self): return 'Town13'\n"
        "class Client:\n"
        "    def __init__(self, host, port):\n"
        "        self.port = port\n"
        "    def set_timeout(self, t): pass\n"
        "    def get_world(self):\n"
        f"        os.kill(int((Path({str(records)!r}) / f'port_{{self.port}}.up').read_text()), 0)\n"
        "        return _World()\n"
    )
    benchmarking = tmp_path / "benchmarking"
    evaluator = benchmarking / "leaderboard" / "leaderboard_evaluator.py"
    evaluator.parent.mkdir(parents=True)
    of_leaderboard_2_0 = carla_v2_job["carl_work"] / "original_leaderboard/leaderboard/leaderboard/leaderboard_evaluator.py"
    evaluator.write_text(of_leaderboard_2_0.read_text())
    routes = benchmarking / "data" / "routes_validation.xml"
    routes.parent.mkdir()
    routes.write_text(VALIDATION_ROUTES_XML)
    score_calls, parser_calls = records / "score_calls.txt", records / "parser_calls.txt"
    score = benchmarking / "bench" / "common" / "score.py"
    score.parent.mkdir(parents=True)
    score.write_text(  # scores the seed s<n> with 10 + n by Leaderboard 2.1's rules and 5 + n by 2.0's
        "import argparse, json, os, sys\nfrom pathlib import Path\n"
        "ap = argparse.ArgumentParser()\n"
        "for name in ('--records', '--pattern', '--routes', '--planned', '--out'): ap.add_argument(name, required=True)\n"
        "args = ap.parse_args()\n"
        f"print(json.dumps(sys.argv[1:]), file=open({str(score_calls)!r}, 'a'))\n"
        "if os.environ.get('SCORE_FAILS') == '1': sys.exit('no score')\n"
        "planned = Path(args.planned).read_text().split()\n"
        "recorded = len(list(Path(args.records).rglob(args.pattern)))\n"
        "seed = int(Path(args.records).name[1:])\n"
        "Path(args.out).mkdir(parents=True)\n"
        "(Path(args.out) / 'results.json').write_text(json.dumps({'routes': len(planned), 'recorded': recorded,\n"
        "    'driving_score_lb21': 10.0 + seed, 'driving_score_lb20': 5.0 + seed, 'route_completion': 50.0}))\n"
    )
    parser_py = tmp_path / "envs" / "carl" / "bin" / "python"
    make_executable(parser_py, f'#!/bin/bash\necho "$1" >> "{parser_calls}"\nexec "{sys.executable}" "$@"\n')
    return dict(
        carla_v2_job, program=program, benchmarking=benchmarking, routes=routes, score_calls=score_calls, parser_calls=parser_calls,
        settings={"BENCHMARK": "town13_1_0", "CARLA_ROOT": carla_root, "BENCHMARKING_DIR": benchmarking, "PARSER_PY": parser_py},
    )


def town13_1_0_folder(job):
    (folder,) = (job["run_dir"] / "eval").glob("carla_town13_1_0_*_8888")
    return folder


def evaluator_calls(job):
    return [(line.split("|")[0], call_fields(line)) for line in job["evaluator_calls"].read_text().splitlines()]


def test_town13_1_0_is_carla_1_0_with_the_benchmarking_repositorys_evaluator_and_routes(carla_1_0_job, tmp_path):
    """Three routes with two seeds: six workers, each with CARLA 1.0's own program, and the benchmarking checkout's
    evaluator, called as bench/eval_agent.sh there does (--timeout 600), on its routes file, with our agent's part for
    Leaderboard 2.1 and our Town13 map. Nothing of CaRL's leaderboard is on the path."""
    job, stage_dir = carla_1_0_job, tmp_path / "shm"
    stage_dir.mkdir()
    res = run_v2(job, **job["settings"], STAGE_DIR=stage_dir)
    assert res.returncode == 0, res.stdout + res.stderr
    out = town13_1_0_folder(job)
    assert out.name.startswith("carla_town13_1_0_seeds0-1_2"), out.name
    assert list((job["run_dir"] / "eval").glob("carla_town13_val_*")) == []

    starts = job["server_starts"].read_text().splitlines()
    assert len(starts) == 6, starts
    for start in starts:
        assert " args=CarlaUnreal -corelimit=4 -RenderOffScreen -nullrhi -nosound -carla-rpc-port=" in start, start
    calls = evaluator_calls(job)
    assert sorted(unit for unit, _ in calls) == ["0:0", "0:1", "1:0", "1:1", "2:0", "2:1"]
    for _, fields in calls:
        assert fields["evaluator"] == str(job["benchmarking"] / "leaderboard" / "leaderboard_evaluator.py")
        assert fields["routes"] == str(job["routes"])
        assert fields["leaderboard"] == "2.1" and fields["timeout"] == "600"
        assert fields["towns"].startswith(str(stage_dir)) and fields["town_files"] == "opendrive__Town13.bin"
        path = fields["pythonpath"].split(":")
        assert path[0] == str(job["root"]) and str(job["benchmarking"]) in path
        assert not [folder for folder in path if "original_leaderboard" in folder], path
    assert list(stage_dir.iterdir()) == []

    run_info = (out / "run_info.txt").read_text().splitlines()
    assert "benchmark town13_1_0" in run_info and "leaderboard 2.1" in run_info
    assert f"routes {job['routes']}" in run_info
    assert any(line.startswith("benchmarking_git ") for line in run_info)
    assert (out / "results.csv").is_file()
    assert "6 route records of 6 route runs" in res.stdout


def test_the_other_benchmarks_keep_leaderboard_2_0(carla_v2_job):
    """The shared job hands longest6 and town13_val their evaluator without --timeout and the agent's part 2."""
    for benchmark in ("longest6", "town13_val"):
        res = run_v2(carla_v2_job, BENCHMARK=benchmark, SEEDS="0")
        assert res.returncode == 0, res.stdout + res.stderr
        for _, fields in evaluator_calls(carla_v2_job):
            assert fields["leaderboard"] == "2" and fields["timeout"] == "None"
            assert fields["evaluator"].endswith("CARLA/original_leaderboard/leaderboard/leaderboard/leaderboard_evaluator.py")
        carla_v2_job["evaluator_calls"].unlink()


def test_town13_1_0_tells_the_policy_what_town13_val_tells_it(carla_1_0_job):
    """The two Town13 benchmarks differ in the simulator and the leaderboard, not in our settings: every COSIM_* setting
    an evaluator gets is the same, whether the caller sets none or one."""
    job = carla_1_0_job
    for settings in ({}, {"COSIM_BRAKE_LIMIT_MPS2": "7", "COSIM_PARKED_CARS": "0"}):
        told = {}
        for benchmark in ("town13_val", "town13_1_0"):
            of_benchmark = job["settings"] if benchmark == "town13_1_0" else {"BENCHMARK": benchmark}
            res = run_v2(job, **of_benchmark, SEEDS="0", **settings)
            assert res.returncode == 0, res.stdout + res.stderr
            told[benchmark] = sorted((unit, [fields[name] for name in POLICY_FIELDS]) for unit, fields in evaluator_calls(job))
            job["evaluator_calls"].unlink()
        assert told["town13_1_0"] == told["town13_val"] and len(told["town13_1_0"]) == 3
        shutil.rmtree(job["run_dir"] / "eval")


def test_town13_1_0_starts_a_carla_server_for_every_route_run_and_leaves_none(carla_1_0_job):
    """The benchmark's protocol is a fresh server per route: one worker drives three route runs on three servers, one
    after the other, and the program, which ignores SIGTERM, is gone after each."""
    job = carla_1_0_job
    res = run_v2(job, **job["settings"], SEEDS="0", WORKERS="1")
    assert res.returncode == 0, res.stdout + res.stderr
    pids = [int(line.split("pid=")[1].split()[0]) for line in job["server_starts"].read_text().splitlines()]
    assert len(set(pids)) == 3
    assert [(unit, int(fields["srv"])) for unit, fields in evaluator_calls(job)] == list(zip(["1:0", "2:0", "0:0"], pids))
    for pid in pids:
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)


@pytest.mark.parametrize("attempts_set, attempts", [(None, 2), ("3", 3)])
def test_a_route_run_of_town13_1_0_has_two_attempts(carla_1_0_job, attempts_set, attempts):
    """bench/BENCHMARK.md: a route that ends without a record is driven once more on a new server; MAX_ATTEMPTS changes
    it. The other benchmarks keep their three."""
    job = carla_1_0_job
    settings = {} if attempts_set is None else {"MAX_ATTEMPTS": attempts_set}
    run_v2(job, **job["settings"], SEEDS="0", WORKERS="1", CRASH_ROUTE_1="1", **settings)
    assert [unit for unit, _ in evaluator_calls(job)] == ["1:0"] * attempts + ["2:0", "0:0"]
    assert len(job["server_starts"].read_text().splitlines()) == attempts + 2
    if attempts_set is None:
        job["evaluator_calls"].unlink()
        run_v2(job, BENCHMARK="town13_val", SEEDS="0", WORKERS="1", CRASH_ROUTE_1="1")
        assert [unit for unit, _ in evaluator_calls(job)] == ["1:0"] * 3 + ["2:0", "0:0"]


def test_every_worker_of_town13_1_0_has_a_home_for_carlas_map_cache(carla_1_0_job, tmp_path):
    """CARLA's client writes the map it is sent into $HOME/carlaCache, in place, and the server its settings under
    $HOME/.config: each worker has a home of its own for both, in the job's TMPDIR and removed at the end. The job itself
    and town13_val's workers keep HOME."""
    job, home, scratch = carla_1_0_job, tmp_path / "home", tmp_path / "node_tmp"
    home.mkdir()
    scratch.mkdir()
    res = run_v2(job, **job["settings"], SEEDS="0", HOME=home, TMPDIR=scratch)
    assert res.returncode == 0, res.stdout + res.stderr
    homes = {fields["port"]: fields["home"] for _, fields in evaluator_calls(job)}
    assert len(homes) == 3 and len(set(homes.values())) == 3
    assert all(Path(worker_home).parent.parent == scratch for worker_home in homes.values()), homes
    starts = [line.split() for line in job["server_starts"].read_text().splitlines()]
    assert {start[2]: start[3] for start in starts} == {f"port={port}": f"home={home}" for port, home in homes.items()}
    assert list(scratch.iterdir()) == [] and list(home.iterdir()) == []
    job["evaluator_calls"].unlink()
    res = run_v2(job, BENCHMARK="town13_val", SEEDS="0", HOME=home, TMPDIR=scratch)
    assert res.returncode == 0, res.stdout + res.stderr
    assert {fields["home"] for _, fields in evaluator_calls(job)} == {str(home)}


def test_town13_1_0_is_also_scored_by_the_benchmarks_own_script(carla_1_0_job):
    """CaRL's parser (its own Python, PARSER_PY) writes results.csv as for every CARLA benchmark; the benchmark's
    score.py then scores each seed's records by the rules of both leaderboards, and the job writes their mean."""
    job = carla_1_0_job
    res = run_v2(job, **job["settings"], ROUTE_SUBSET="2 0")
    assert res.returncode == 0, res.stdout + res.stderr
    out = town13_1_0_folder(job)
    assert job["parser_calls"].read_text().splitlines() == [str(job["carl_work"] / "tools" / "result_parser.py")]
    score_calls = [json.loads(line) for line in job["score_calls"].read_text().splitlines()]
    assert [call[call.index("--out") + 1].rsplit("/", 1)[1] for call in score_calls] == ["s0", "s1"]
    for call in score_calls:
        assert call[call.index("--routes") + 1] == str(job["routes"])
    for seed in (0, 1):
        scored = json.loads((out / "score" / f"s{seed}" / "results.json").read_text())
        assert scored["recorded"] == 2 and scored["routes"] == 2  # the planned routes: the two the job was given
    rows = [line.split(",") for line in (out / "score" / "over_seeds.csv").read_text().splitlines()]
    assert rows == [
        ["seed", "driving_score_lb21", "driving_score_lb20", "route_completion", "routes", "recorded"],
        ["0", "10.0", "5.0", "50.0", "2", "2"],
        ["1", "11.0", "6.0", "50.0", "2", "2"],
        ["mean", "10.5", "5.5", "50.0", "4", "4"],
    ]
    assert "mean over 2 seeds: DS 10.50 by Leaderboard 2.1's rules, 5.50 by 2.0's" in res.stdout
    assert "INCOMPLETE" not in res.stdout
    assert not (out / "planned_routes.txt").exists()


def test_the_report_of_town13_1_0_runs_in_the_parsers_python(carla_1_0_job):
    """REPORT=1's script needs pandas and matplotlib, which the environment of the new leaderboard does not have."""
    job = carla_1_0_job
    run_v2(job, **job["settings"], SEEDS="0", ROUTE_SUBSET="0", REPORT="1")
    assert job["parser_calls"].read_text().splitlines() == [
        str(job["carl_work"] / "tools" / "result_parser.py"), str(job["root"] / "scripts" / "eval" / "analyze_carla_cosim.py"),
    ]


def test_town13_1_0_says_when_the_score_misses_routes(carla_1_0_job):
    """A route that no attempt finished has no record in the benchmark (bench/common/route_plan.py), and a run with such
    a route is no result: its crashed record is neither scored nor counted, and the job says so. town13_val counts the
    partial score of such a record, as the reference does."""
    job = carla_1_0_job
    res = run_v2(job, **job["settings"], SEEDS="0", CRASH_ROUTE_1="1", TIDY="0")  # TIDY removes aggregate/
    out = town13_1_0_folder(job)
    assert sorted(path.name for path in (out / "aggregate" / "s0").iterdir()) == ["route_00.json", "route_02.json"]
    assert (out / "score" / "over_seeds.csv").read_text().splitlines()[-1] == "mean,10.0,5.0,50.0,3,2"
    assert "INCOMPLETE, 2 of 3 route runs have a record: not a result" in res.stdout
    assert "2 route records of 3 route runs" in res.stdout
    res = run_v2(job, BENCHMARK="town13_val", SEEDS="0", CRASH_ROUTE_1="1")
    assert "3 route records of 3 route runs" in res.stdout


def test_town13_1_0_keeps_its_results_when_the_benchmarks_script_fails(carla_1_0_job):
    job = carla_1_0_job
    res = run_v2(job, **job["settings"], SEEDS="0", SCORE_FAILS="1")
    assert res.returncode == 0, res.stdout + res.stderr
    assert "the benchmark's scoring of seed 0 failed" in res.stdout
    out = town13_1_0_folder(job)
    assert (out / "results.csv").is_file() and not (out / "score" / "over_seeds.csv").exists()


@pytest.mark.parametrize(
    "settings, message",
    [
        ({"SCENARIOS": "0"}, "BENCHMARK=town13_1_0 has no routes without scenarios"),
        ({"ROUTES": "{other_routes}"}, "BENCHMARK=town13_1_0 drives {routes} as it is, no other routes file"),
        ({"CARLA_VIEW": "1"}, "no chase camera on CARLA 1.0"),
        ({"BENCHMARKING_DIR": "/nonexistent"}, "missing /nonexistent/leaderboard/leaderboard_evaluator.py"),
        ({"CARLA_ROOT": "/nonexistent"}, "missing /nonexistent/CarlaUnreal/Binaries/Linux/CarlaUnreal-Linux-Shipping"),
        ({"PARSER_PY": "/nonexistent/python"}, "missing /nonexistent/python"),
    ],
)
def test_town13_1_0_refuses_what_it_cannot_or_must_not_drive(carla_1_0_job, settings, message):
    """Before a results folder or a CARLA server exists. The routes file is the benchmark's, as it is (user, 2026-12-09),
    and that of town13_val is another file here."""
    job = carla_1_0_job
    names = {"other_routes": job["validation_routes"], "routes": job["routes"]}
    settings = {name: value.format(**names) for name, value in settings.items()}
    res = run_v2(job, **{**job["settings"], "SEEDS": "0", **settings})
    assert res.returncode != 0
    assert message.format(**names) in res.stdout + res.stderr, res.stdout + res.stderr
    assert list((job["run_dir"] / "eval").glob("carla_*")) == []
    assert not job["server_starts"].exists()
