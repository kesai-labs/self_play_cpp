"""scripts/slurm/eval_nuplan.sh: nuPlan's Val14 evaluation by nuplan-devkit's run_simulation.py with this repository's
planner.

The job runs for real in a stand-in checkout, with a stand-in for the nuPlan environment's Python: it answers the
job's import check, records the command line and the environment of run_simulation.py and the files it would read,
and writes a scenario table of as many rows as the test asks for. What is checked: the simulation gets the run's
model, the city bins, the challenge and the planner's server (NUPLAN_SERVER_BINARY); the three workers get their
worker count under the name each of them has (max_workers of this repository's forked pool, Ray's
threads_per_node, none for the sequential worker), and any other worker is refused before the simulation starts;
with STAGE_DIR the simulation reads copies of the split's listed databases, the maps, the city bins and the model
from a new folder there, which is gone at the end (read-only maps too), a part of a split and a split without a list
read their databases where they are, a listed database that is missing stops the job, and a whole split that comes
out with another number of scenarios than its list says fails it.
"""

import os
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

EVAL_ROOT = Path(__file__).resolve().parents[2]
NOT_INHERITED = {"PD", "SLURM_SUBMIT_DIR", "SLURM_CPUS_PER_TASK", "SLURM_CPUS_ON_NODE", "SLURM_JOB_ID", "RUN_DIR", "PY",
                 "NUPLAN_DEVKIT_ROOT", "CARL_DEVKIT_ROOT", "NUPLAN_DATA_ROOT", "NUPLAN_MAPS_ROOT", "NUPLAN_EXP_ROOT",
                 "NUPLAN_VAL_DB_DIR", "CITY_BIN_DIR", "CHALLENGES", "SPLIT", "THREADS_PER_NODE", "WORKER",
                 "LIMIT_TOTAL_SCENARIOS", "SCENARIO_TOKENS", "COSIM_OBS_HTML", "CALLBACKS", "TIDY", "WANDB_REPORT",
                 "EVAL_TAG", "EXTRA_HYDRA", "SPC_NUPLAN_SERVER", "SPC_COSIM_PAGES", "NUPLAN_SERVER_BINARY",
                 "JOB_ENV_PRINTED_FOR", "PYTHONPATH", "STAGE_DIR", "SIMULATED_SCENARIOS", "REGISTERED_ORIGIN",
                 "RESULT_FOLDER_FILE"}

# The nuPlan environment's Python: the import check's answer; for the simulation a record of its command line, of
# its environment and of the files under the places it is told to read, and a scenario table of SIMULATED_SCENARIOS rows
NUPLAN_PYTHON = """#!/bin/bash
case "${1:-}" in
    -c) echo "$PD/cosim/nuplan_planner.py"; echo "$PD/cosim/server_link.py"; exit 0 ;;
    */check_import_origin.py) exit 0 ;;
    */run_simulation.py)
        shift
        printf '%s\\n' "$@" > "$SIMULATION_RECORD"
        { echo "NUPLAN_SERVER_BINARY=${NUPLAN_SERVER_BINARY:-}"; echo "NUPLAN_MAPS_ROOT=${NUPLAN_MAPS_ROOT:-}"; } > "$SIMULATION_RECORD.env"
        for argument in "$@"; do
            case "$argument" in
                group=*) group=${argument#group=} ;;
                scenario_builder.data_root=*) databases=${argument#*=} ;;
                *.city_bin_dir=*) city_bins=${argument#*=} ;;
                *.checkpoint_path=*) model=${argument#*=} ;;
            esac
        done
        for place in "$databases" "$NUPLAN_MAPS_ROOT" "$city_bins" "$(dirname "$model")"; do
            (cd "$place" && find . -type f | sort | sed "s|^\\.|$place|")
        done > "$SIMULATION_RECORD.files"
        "$NUPLAN_SERVER_BINARY" --socket-fd 7 > "$SIMULATION_RECORD.server"
        [ -z "${REGISTERED_ORIGIN:-}" ] || echo "$REGISTERED_ORIGIN" > "$city_bins/nuplan__us-ma-boston.origin.json"
        if [ -n "${SIMULATED_SCENARIOS:-}" ]; then
            mkdir -p "$group/aggregator_metric"
            { echo "scenario,log_name,score"; for ((row = 0; row < SIMULATED_SCENARIOS; row++)); do echo "token_$row,a_log,1.0"; done; } \\
                > "$group/aggregator_metric/scenarios.csv"
        fi
        exit 0 ;;
esac
echo "unexpected Python step: $*" >&2
exit 9
"""


def make_executable(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


@pytest.fixture
def job(tmp_path):
    root = tmp_path / "checkout" / "eval"
    shutil.copytree(EVAL_ROOT / "scripts", root / "scripts")
    (root / "cosim").mkdir()
    python = tmp_path / "envs" / "carl_nuplan" / "bin" / "python"
    make_executable(python, NUPLAN_PYTHON)
    server = tmp_path / "programs" / "spc_nuplan_server"
    make_executable(server, '#!/bin/bash\necho "$0 $* LD_LIBRARY_PATH=${LD_LIBRARY_PATH-<unset>}"\n')
    # ldd's answer for the server: one library of the system, one of a toolchain (a link to its versioned file)
    toolchain = tmp_path / "toolchain" / "lib"
    toolchain.mkdir(parents=True)
    (toolchain / "libpolicy.so.13.1").write_bytes(b"library")
    (toolchain / "libpolicy.so.13").symlink_to("libpolicy.so.13.1")
    make_executable(
        tmp_path / "bin" / "ldd",
        f"""#!/bin/bash
echo "	linux-vdso.so.1 (0x00007ffd0a5f2000)"
echo "	libpolicy.so.13 => {toolchain}/libpolicy.so.13 (0x00007f0000000000)"
echo "	libc.so.6 => /usr/lib/x86_64-linux-gnu/libc.so.6 (0x00007f0000100000)"
echo "	libm.so.6 => /lib/x86_64-linux-gnu/libm.so.6 (0x00007f0000200000)"
""",
    )
    devkit = tmp_path / "nuplan-devkit"
    (devkit / "nuplan" / "planning" / "script").mkdir(parents=True)
    (devkit / "nuplan" / "planning" / "script" / "run_simulation.py").write_text("# stand-in\n")
    for name in ("carl", "data/maps/us-ma-boston/9.12", "data/nuplan-v1.1/splits/val", "city_bins"):
        (tmp_path / name).mkdir(parents=True, exist_ok=True)
    (tmp_path / "data" / "maps" / "nuplan-maps-v1.0.json").write_text("{}")
    (tmp_path / "data" / "maps" / "us-ma-boston" / "9.12" / "map.gpkg").write_bytes(b"map")
    for log in ("log_a", "log_b", "log_c"):
        (tmp_path / "data" / "nuplan-v1.1" / "splits" / "val" / f"{log}.db").write_bytes(log.encode())
    (tmp_path / "city_bins" / "nuplan__us-ma-boston.bin").write_bytes(b"bin")
    (tmp_path / "city_bins" / "nuplan__us-ma-boston.origin.json").write_text("{}")
    run_dir = tmp_path / "runs" / "a_run"
    run_dir.mkdir(parents=True)
    (run_dir / "final_model.safetensors").write_bytes(b"model")
    (run_dir / "config.yaml").write_text("run_name: a_run\n")
    (run_dir / "config_full.yaml").write_text("run_name: a_run\n")
    return {"root": root, "python": python, "server": server, "devkit": devkit, "tmp": tmp_path, "run_dir": run_dir,
            "record": tmp_path / "simulation.txt"}


def run_job(job, **settings):
    environment = {key: value for key, value in os.environ.items() if key not in NOT_INHERITED}
    environment.update(
        PATH=f"{job['tmp'] / 'bin'}:{environment.get('PATH', '/usr/bin:/bin')}",
        PD=str(job["root"]),
        RUN_DIR=str(job["run_dir"]),
        PY=str(job["python"]),
        NUPLAN_DEVKIT_ROOT=str(job["devkit"]),
        CARL_DEVKIT_ROOT=str(job["tmp"] / "carl"),
        NUPLAN_DATA_ROOT=str(job["tmp"] / "data"),
        CITY_BIN_DIR=str(job["tmp"] / "city_bins"),
        SPC_NUPLAN_SERVER=str(job["server"]),
        COSIM_OBS_HTML="0",  # no replay pages: the job then needs no spc_cosim_pages
        TIDY="0",
        SIMULATION_RECORD=str(job["record"]),
    )
    environment.update({key: str(value) for key, value in settings.items()})
    return subprocess.run(["bash", "scripts/slurm/eval_nuplan.sh"], cwd=job["root"], env=environment,
                          capture_output=True, text=True, check=False)


def simulation_arguments(job):
    return job["record"].read_text().splitlines()


def worker_arguments(job):
    return [argument for argument in simulation_arguments(job) if argument.startswith("worker")]


def test_the_simulation_gets_the_runs_model_the_city_bins_and_the_planners_server(job):
    result = run_job(job)
    assert result.returncode == 0, result.stdout + result.stderr
    arguments = simulation_arguments(job)
    planner = "planner.opengigaflow_planner"
    assert "+simulation=closed_loop_reactive_agents_opengigaflow" in arguments
    assert "scenario_filter=val14_split" in arguments and "planner=opengigaflow_planner" in arguments
    assert f"{planner}.checkpoint_path={job['run_dir']}/final_model.safetensors" in arguments
    assert f"{planner}.city_bin_dir={job['tmp']}/city_bins" in arguments
    assert f"scenario_builder.data_root={job['tmp']}/data/nuplan-v1.1/splits/val" in arguments
    (group,) = [argument for argument in arguments if argument.startswith("group=")]
    assert group.startswith(f"group={job['run_dir']}/eval/nuplan_val14_")
    assert f"NUPLAN_SERVER_BINARY={job['server']}" in Path(str(job["record"]) + ".env").read_text().splitlines()
    assert server_start(job) == f"{job['server']} --socket-fd 7 LD_LIBRARY_PATH=<unset>"
    assert "PASS  closed_loop_reactive_agents_opengigaflow" in result.stdout


def test_the_other_challenge_names_its_results_folder(job):
    result = run_job(job, CHALLENGES="closed_loop_nonreactive_agents_opengigaflow")
    assert result.returncode == 0, result.stdout + result.stderr
    arguments = simulation_arguments(job)
    assert "+simulation=closed_loop_nonreactive_agents_opengigaflow" in arguments
    (group,) = [argument for argument in arguments if argument.startswith("group=")]
    assert group.startswith(f"group={job['run_dir']}/eval/nuplan_val14_nonreactive_")


def test_the_job_names_its_results_folder_for_its_report(job):
    """Into the file of scripts/kesai/eval_then_report.sh, which reports that folder to wandb."""
    folder_file = job["tmp"] / "result_folder"
    result = run_job(job, RESULT_FOLDER_FILE=folder_file)
    assert result.returncode == 0, result.stdout + result.stderr
    assert folder_file.read_text() == f"{Path(simulation_argument(job, 'group')).resolve()}\n"


@pytest.mark.parametrize(
    ("settings", "expected"),
    [
        ({}, ["worker=forked_pool"]),
        ({"THREADS_PER_NODE": 480}, ["worker=forked_pool", "worker.max_workers=480"]),
        ({"WORKER": "ray_distributed"}, ["worker=ray_distributed"]),
        ({"WORKER": "ray_distributed", "THREADS_PER_NODE": 384},
         ["worker=ray_distributed", "worker.threads_per_node=384"]),
        ({"WORKER": "sequential", "THREADS_PER_NODE": 384}, ["worker=sequential"]),
    ],
)
def test_each_worker_gets_its_worker_count_under_its_own_name(job, settings, expected):
    result = run_job(job, **settings)
    assert result.returncode == 0, result.stdout + result.stderr
    assert worker_arguments(job) == expected


def test_an_unknown_worker_is_refused_before_the_simulation(job):
    result = run_job(job, WORKER="single_machine_thread_pool")
    assert result.returncode != 0
    assert "WORKER must be forked_pool, ray_distributed or sequential" in result.stdout
    assert not job["record"].exists()


def test_a_run_without_a_model_is_refused_before_the_simulation(job):
    (job["run_dir"] / "final_model.safetensors").unlink()
    result = run_job(job)
    assert result.returncode != 0 and "missing" in result.stdout
    assert not job["record"].exists()


# ---- STAGE_DIR: copies on the node of what the simulations read


def simulation_files(job):
    """The files under the places the simulation was told to read, as they were while it ran, sorted."""
    return sorted(Path(str(job["record"]) + ".files").read_text().split())


def server_start(job):
    """What the planner's server program says when the simulation starts it: its path, arguments and library path."""
    return Path(str(job["record"]) + ".server").read_text().strip()


def simulation_argument(job, key):
    (argument,) = [argument for argument in simulation_arguments(job) if argument.split("=", 1)[0].endswith(key)]
    return argument.split("=", 1)[1]


def write_split_list(job, text="scenarios 3\nlog_a\nlog_c\n", split="val14_split"):
    (job["root"] / "cosim" / f"nuplan_{split}_logs.txt").write_text(text)


def test_without_a_stage_folder_everything_is_read_where_it_is(job):
    write_split_list(job)
    result = run_job(job, SIMULATED_SCENARIOS=2)  # nor is the split's scenario count checked then
    assert result.returncode == 0, result.stdout + result.stderr
    assert simulation_argument(job, "scenario_builder.data_root") == f"{job['tmp']}/data/nuplan-v1.1/splits/val"
    assert simulation_argument(job, "city_bin_dir") == f"{job['tmp']}/city_bins"
    assert f"NUPLAN_MAPS_ROOT={job['tmp']}/data/maps" in Path(str(job["record"]) + ".env").read_text()


def test_the_simulation_reads_copies_in_a_new_folder_of_the_stage_dir_that_is_gone_at_the_end(job):
    write_split_list(job)
    stage = job["tmp"] / "node_memory"
    result = run_job(job, STAGE_DIR=stage, SIMULATED_SCENARIOS=3)
    assert result.returncode == 0, result.stdout + result.stderr
    staged = Path(simulation_argument(job, "scenario_builder.data_root")).parent
    assert staged.parent == stage and staged.name.startswith("spc_nuplan.")
    assert simulation_argument(job, "city_bin_dir") == f"{staged}/city_bins"
    assert simulation_argument(job, "checkpoint_path") == f"{staged}/run/final_model.safetensors"
    assert f"NUPLAN_MAPS_ROOT={staged}/maps" in Path(str(job["record"]) + ".env").read_text()
    assert simulation_files(job) == sorted([
        f"{staged}/databases/log_a.db", f"{staged}/databases/log_c.db",  # the listed ones only
        f"{staged}/maps/nuplan-maps-v1.0.json", f"{staged}/maps/us-ma-boston/9.12/map.gpkg",
        f"{staged}/city_bins/nuplan__us-ma-boston.bin", f"{staged}/city_bins/nuplan__us-ma-boston.origin.json",
        f"{staged}/run/config.yaml", f"{staged}/run/config_full.yaml", f"{staged}/run/final_model.safetensors",
    ])
    assert simulation_argument(job, "group").startswith(f"{job['run_dir']}/eval/")  # the results stay with the run
    # the planner's server: a launcher of its name starts the copy with the copied toolchain library on its path
    assert f"NUPLAN_SERVER_BINARY={staged}/programs/spc_nuplan_server" in Path(str(job["record"]) + ".env").read_text()
    assert server_start(job) == (
        f"{staged}/programs/copy/spc_nuplan_server --socket-fd 7 LD_LIBRARY_PATH={staged}/programs/lib"
    )
    assert list(stage.iterdir()) == []
    assert "PASS  closed_loop_reactive_agents_opengigaflow" in result.stdout and "FAIL" not in result.stdout


def test_copies_of_read_only_maps_are_gone_at_the_end_too(job):
    """kesai's maps are read-only, folders and files: copies that kept those modes could not be emptied at the end
    (job 13361, "Permission denied" for every file)."""
    write_split_list(job)
    maps = job["tmp"] / "data" / "maps"
    read_only = [maps, *maps.rglob("*")]
    for path in read_only:
        path.chmod(0o555 if path.is_dir() else 0o444)
    try:
        stage = job["tmp"] / "node_memory"
        result = run_job(job, STAGE_DIR=stage, SIMULATED_SCENARIOS=3)
    finally:
        for path in read_only:  # so that pytest can remove its folder
            path.chmod(0o755 if path.is_dir() else 0o644)
    assert result.returncode == 0, result.stdout + result.stderr
    assert list(stage.iterdir()) == []
    assert "cannot remove" not in result.stderr, result.stderr


def test_the_servers_libraries_outside_the_systems_folders_are_copied_under_their_names(job):
    """The loader looks for libpolicy.so.13: the copy has that name and the versioned file's bytes, and the
    system's libraries stay where they are."""
    record = job["tmp"] / "staged_libraries.txt"
    (job["tmp"] / "programs" / "spc_nuplan_server").write_text(
        '#!/bin/bash\nfor library in "$LD_LIBRARY_PATH"/*; do echo "$(basename "$library") $(cat "$library")"; done > '
        f'"{record}"\n'
    )
    result = run_job(job, STAGE_DIR=job["tmp"] / "node_memory")
    assert result.returncode == 0, result.stdout + result.stderr
    assert record.read_text().splitlines() == ["libpolicy.so.13 library"]


def test_a_listed_database_that_is_missing_stops_the_job_before_the_simulation(job):
    write_split_list(job, "scenarios 3\nlog_a\nlog_that_is_gone\n")
    stage = job["tmp"] / "node_memory"
    result = run_job(job, STAGE_DIR=stage, SIMULATED_SCENARIOS=3)
    assert result.returncode != 0 and "could not copy the databases" in result.stdout
    assert not job["record"].exists() and list(stage.iterdir()) == []


@pytest.mark.parametrize("simulated", [2, 4])
def test_a_whole_split_with_another_number_of_scenarios_than_its_list_says_fails_the_job(job, simulated):
    write_split_list(job)
    result = run_job(job, STAGE_DIR=job["tmp"] / "node_memory", SIMULATED_SCENARIOS=simulated)
    assert result.returncode != 0
    assert f"FAIL  {simulated} scenarios" in result.stdout and "val14_split has 3" in result.stdout


@pytest.mark.parametrize("subset", [{"LIMIT_TOTAL_SCENARIOS": 2}, {"SCENARIO_TOKENS": "[token_0]"}])
def test_a_part_of_a_split_reads_the_databases_where_they_are(job, subset):
    write_split_list(job)
    result = run_job(job, STAGE_DIR=job["tmp"] / "node_memory", SIMULATED_SCENARIOS=1, **subset)
    assert result.returncode == 0, result.stdout + result.stderr
    assert simulation_argument(job, "scenario_builder.data_root") == f"{job['tmp']}/data/nuplan-v1.1/splits/val"
    assert "/node_memory/spc_nuplan." in simulation_argument(job, "city_bin_dir")  # the rest is copied all the same


def test_a_split_without_a_list_reads_its_databases_where_they_are(job):
    write_split_list(job)
    result = run_job(job, STAGE_DIR=job["tmp"] / "node_memory", SPLIT="filter_pgh", SIMULATED_SCENARIOS=7)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "scenario_filter=filter_pgh" in simulation_arguments(job)
    assert simulation_argument(job, "scenario_builder.data_root") == f"{job['tmp']}/data/nuplan-v1.1/splits/val"
    assert "/node_memory/spc_nuplan." in simulation_argument(job, "checkpoint_path")


def test_an_origin_registered_for_a_copied_city_bin_goes_back_next_to_the_bin(job):
    """A server writes a bin's origin next to the bin when none is cached: next to the copy, which is removed."""
    kept = job["tmp"] / "city_bins" / "nuplan__us-ma-boston.origin.json"
    kept.unlink()
    result = run_job(job, STAGE_DIR=job["tmp"] / "node_memory", REGISTERED_ORIGIN='{"origin": [1.5, 2.5]}')
    assert result.returncode == 0, result.stdout + result.stderr
    assert kept.read_text() == '{"origin": [1.5, 2.5]}\n'
    assert sorted(path.name for path in kept.parent.iterdir()) == ["nuplan__us-ma-boston.bin", kept.name]
    # an origin that the job only read stays the file it was
    unchanged = kept.stat().st_mtime_ns
    assert run_job(job, STAGE_DIR=job["tmp"] / "node_memory").returncode == 0
    assert kept.stat().st_mtime_ns == unchanged


def test_a_list_without_its_scenario_count_is_refused(job):
    write_split_list(job, "log_a\nlog_c\n")
    result = run_job(job, STAGE_DIR=job["tmp"] / "node_memory")
    assert result.returncode != 0 and "must begin with the line 'scenarios <count>'" in result.stdout
    assert not job["record"].exists()


def test_the_list_of_val14_names_each_log_once_after_its_scenario_count():
    lines = (EVAL_ROOT / "cosim" / "nuplan_val14_split_logs.txt").read_text().splitlines()
    assert lines[0] == "scenarios 1118"  # CaRL's val14_split.yaml: 1,118 scenario tokens
    assert len(lines) == 329 and len(set(lines[1:])) == 328 and lines[1:] == sorted(lines[1:])
    assert all(line and " " not in line and not line.endswith(".db") for line in lines[1:])
