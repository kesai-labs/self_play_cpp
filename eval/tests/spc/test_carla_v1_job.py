"""scripts/slurm/eval_longest6_v1.sh: what the results folder's name says, and what a completed run is driven with.

The job runs for real in a stand-in checkout, with stand-ins for CARLA 0.9.10 (a server that only says it is up, and the
egg's client that asks it), for carla_garage (the evaluator writes a route record, the parser a results.csv), for
nvidia-smi and for spc_cosim_server, which prints the settings the real one prints. What is checked: every setting of the
server names the results folder; COMPLETE_RUN drives with every setting that the run's run_info.txt records, unless the
caller names another; and the job names its folder for its report, a new one and a completed one.
"""

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

EVAL_ROOT = Path(__file__).resolve().parents[2]
# the settings that spc_cosim_server --print-settings prints into run_info.txt, read where it prints them: one that is new
# there and that the job does not know fails the tests of the folder's name and of COMPLETE_RUN
SERVER_MAIN = EVAL_ROOT.parent / "src" / "app" / "cosim_server_main.cpp"
PRINTED_SETTINGS = [name.lower() for name in re.findall(r'\{"COSIM_([A-Z0-9_]+)",', SERVER_MAIN.read_text())]
STAMP = r"\d{8}_\d{6}"

SERVER_STAND_IN = """#!/bin/bash
for setting in @SETTINGS@; do
    variable=COSIM_${setting^^}
    echo "$setting ${!variable-the_servers_default}"
done
"""
CARLA_STAND_IN = """#!/bin/bash
for argument in "$@"; do case "$argument" in -carla-rpc-port=*) port=${argument#*=} ;; esac; done
touch "@RECORDS@/port_$port.up"
echo "$port" >> "@RECORDS@/server_starts.txt"
sleep 300
"""
CARLA_CLIENT_STAND_IN = """import os
class Client:
    def __init__(self, host, port): self.port = port
    def set_timeout(self, seconds): pass
    def get_world(self):
        if not os.path.exists("@RECORDS@/port_%d.up" % self.port): raise RuntimeError("not up")
        return self
    def get_map(self): return "Town01"
"""
EVALUATOR_STAND_IN = """import argparse, json, os
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--routes"); parser.add_argument("--checkpoint")
    arguments, _ = parser.parse_known_args()
    with open("@RECORDS@/evaluator_environment.json", "w") as record:
        json.dump({name: value for name, value in os.environ.items() if name.startswith("COSIM_")}, record)
    with open(arguments.checkpoint, "w") as record:
        json.dump(@RECORD@, record)
"""
PARSER_STAND_IN = """import argparse
parser = argparse.ArgumentParser()
parser.add_argument("--results")
arguments, _ = parser.parse_known_args()
open(arguments.results + "/results.csv", "w").write("Avg. driving score,85.0\\n")
"""
ROUTE_RECORD = {"_checkpoint": {"records": [{
    "route_id": "RouteScenario_0", "status": "Completed", "meta": {"duration_game": 20.0},
    "scores": {"score_composed": 85.0, "score_route": 90.0, "score_penalty": 0.944},
}]}}  # fmt: skip


def make_file(path, text, mode=0o644):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(mode)
    return path


@pytest.fixture
def job(tmp_path):
    root = tmp_path / "checkout" / "eval"
    shutil.copytree(EVAL_ROOT / "scripts", root / "scripts")
    make_file(root / "cosim" / "carla_agent.py", "")
    records = tmp_path / "records"
    records.mkdir()

    def fill(text):
        return text.replace("@RECORDS@", str(records)).replace("@RECORD@", repr(ROUTE_RECORD))

    carla = tmp_path / "CARLA_0.9.10"
    make_file(carla / "CarlaUE4.sh", fill(CARLA_STAND_IN), 0o755)
    make_file(carla / "PythonAPI/carla/dist/carla-0.9.10-py3.7-linux-x86_64.egg/carla.py", fill(CARLA_CLIENT_STAND_IN))
    garage = tmp_path / "carla_garage"
    data = garage / "leaderboard" / "data"
    for routes in (data / "longest6.xml", data / "longest6_split" / "longest_weathers_0.xml"):
        make_file(routes, '<routes><route id="0"><waypoint x="0" y="0"/><waypoint x="9" y="0"/></route></routes>')
    make_file(data / "scenarios" / "eval_scenarios.json", "{}")
    make_file(garage / "leaderboard" / "leaderboard" / "leaderboard_evaluator_local.py", fill(EVALUATOR_STAND_IN))
    make_file(garage / "tools" / "result_parser.py", PARSER_STAND_IN)
    make_file(tmp_path / "bin" / "nvidia-smi", "#!/bin/bash\necho 'GPU 0: stand-in'\n", 0o755)
    server = make_file(tmp_path / "spc_cosim_server", SERVER_STAND_IN.replace("@SETTINGS@", " ".join(PRINTED_SETTINGS)), 0o755)
    run_dir = tmp_path / "runs" / "a_run"
    make_file(run_dir / "final_model.safetensors", "model")
    return {"tmp": tmp_path, "root": root, "carla": carla, "garage": garage, "server": server, "run_dir": run_dir, "records": records}


def run_v1(job, **settings):
    """One route, seed 0, scores only. -> (the finished process, the folder the job named for its report)"""
    folder_file = job["tmp"] / "result_folder"
    inherited = ("PATH", "HOME", "LANG", "USER", "TMPDIR")  # no COSIM_* or other setting of the shell that runs the tests
    environment = {key: os.environ[key] for key in inherited if key in os.environ}
    environment.update(
        PATH=f"{job['tmp'] / 'bin'}:{environment['PATH']}", SLURM_JOB_ID="9999", RUN_DIR=str(job["run_dir"]),
        CARLA_ROOT=str(job["carla"]), GARAGE_WORK_DIR=str(job["garage"]), GARAGE_PY=sys.executable, SERVER_PY=sys.executable,
        SPC_COSIM_SERVER=str(job["server"]), SEEDS="0", STAGGER_S="0", LOGGING="0", OBS_HTML="0", TIDY="0",
        PYTHONDONTWRITEBYTECODE="1", RESULT_FOLDER_FILE=str(folder_file),
    )  # fmt: skip
    environment.update({name: str(value) for name, value in settings.items()})
    result = subprocess.run(["bash", "scripts/slurm/eval_longest6_v1.sh"], cwd=job["root"], env=environment,
                            capture_output=True, text=True, timeout=120, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    return result, Path(folder_file.read_text().rstrip("\n"))


LIMITS = {"COSIM_BRAKE_LIMIT_MPS2": "7", "COSIM_STEER_LIMIT_RAD": "0.83", "COSIM_LATERAL_LIMIT_MPS2": "7",
          "COSIM_ACCEL_LIMIT_MPS2": "2.6", "COSIM_GOAL_RADIUS_M": "5"}  # fmt: skip
GOALS = {"COSIM_ROUTE_GOAL_LANES": "1", "COSIM_GATE_GOAL_RADIUS_M": "2"}


@pytest.mark.parametrize(
    "settings, tag",
    [
        ({}, ""),  # no limit of its own, also not for a run trained with wider ones: the server's
        ({"COSIM_BRAKE_LIMIT_MPS2": "7"}, "_brake7"),
        ({"COSIM_GOAL_RADIUS_M": "5", "COSIM_ACCEL_LIMIT_MPS2": ""}, "_goalradius5"),  # empty text: unset
        ({"COSIM_ROUTE_GOAL_LANES": "0", "COSIM_GATE_GOAL_RADIUS_M": ""}, ""),  # the server's defaults, named
        # the order of eval_longest6_v2.sh's names
        ({"COSIM_PERCEIVED_SIZE_MARGIN_M": "0", **LIMITS, **GOALS},
         "_sizemargin0_brake7_steer0.83_lateral7_accel2.6_goalradius5_routelanes_gate2"),
    ],
)  # fmt: skip
def test_what_the_policy_is_told_of_its_car_and_its_goals_names_the_results_folder(job, settings, tag):
    """A folder without a tag is a standard evaluation. Until 2026-12-14 the five limits and the goals' two settings were
    missing from the name."""
    (job["run_dir"] / "config_full.yaml").write_text("env:\n  brake_limit_random_max_mps2: 11.0\n")
    _, folder = run_v1(job, **settings)
    assert folder.parent == (job["run_dir"] / "eval").resolve()
    assert re.fullmatch(rf"carla_longest6_v1_seeds0{re.escape(tag)}_{STAMP}_9999", folder.name), folder.name
    assert (folder / "aggregate" / "results.csv").is_file()
    # the agent, which starts the policy server of a route, has them too, and run_info.txt records them
    environment = json.loads((job["records"] / "evaluator_environment.json").read_text())
    run_info = (folder / "run_info.txt").read_text().splitlines()
    for name in (*LIMITS, *GOALS):
        assert environment.get(name, "") == settings.get(name, "")
        assert f"{name[len('COSIM_'):].lower()} {settings.get(name, 'the_servers_default')}" in run_info


# a value of each setting that is not the server's default (src/app/cosim_server_main.cpp): 3 for the numbers
OTHER_VALUES = {"zero_partner_stopped_time": "0", "pedal_yellow_margin": "0", "pedal_reverse": "1", "slip_forward_only": "1",
                "stop_sign_lane_lines": "1", "route_goal_lanes": "1", "town_bin_dir": "/other/maps"}  # fmt: skip


@pytest.mark.parametrize("setting", PRINTED_SETTINGS)
def test_every_setting_of_the_server_names_the_results_folder(job, setting):
    """scripts/kesai/report_run_evals.sh tells evaluations with different settings apart by their folders' names alone: one
    whose setting the name leaves out would be reported as the run's number."""
    _, folder = run_v1(job, **{f"COSIM_{setting.upper()}": OTHER_VALUES.get(setting, "3")})
    assert re.fullmatch(rf"carla_longest6_v1_seeds0_.+_{STAMP}_9999", folder.name), folder.name


def test_a_completed_run_is_driven_with_every_setting_it_recorded(job):
    """COMPLETE_RUN drives the route runs without a valid record as the run drove the rest. Until 2026-12-14 the ego's
    size margin and its standstill deadband were left out: the rest of such a run got the server's 0.2 m and 1.5 m/s^3.
    Here every record is there, so the job only says what it would drive with (the line "completion" of run_info.txt)."""
    assert len(PRINTED_SETTINGS) >= 17 and {"perceived_size_margin_m", "standstill_jerk_deadband_mps3"} < set(PRINTED_SETTINGS)
    recorded = {name: f"{index}.25" for index, name in enumerate(PRINTED_SETTINGS)}
    recorded["town_bin_dir"] = "/the/maps/of/the/run"
    folder = job["run_dir"] / "eval" / "carla_longest6_v1_seeds0_sizemargin0_20261212_100000_5000"
    run_info = make_file(
        folder / "run_info.txt",
        f"checkpoint {job['run_dir']}/final_model.safetensors\nscenarios {job['garage']}/eval_scenarios.json\nseeds 0\n"
        "repetitions 1\ndynamics_source carla_pedals\npolicy_server cpp\n"
        + "".join(f"{name} {value}\n" for name, value in recorded.items()),
    )
    make_file(folder / "routes" / "route_00_s0.result.json", json.dumps(ROUTE_RECORD))
    _, named = run_v1(job, COMPLETE_RUN=folder, COSIM_GOAL_RADIUS_M="3")
    assert named == folder.resolve()
    assert [path.name for path in folder.parent.iterdir()] == [folder.name]  # no folder of its own
    assert not (job["records"] / "server_starts.txt").exists()
    (completion,) = [line for line in run_info.read_text().splitlines() if line.startswith("completion ")]
    for name, value in (recorded | {"goal_radius_m": "3"}).items():  # what the caller names is the caller's
        assert f"; {name} {value};" in completion, (name, completion)
