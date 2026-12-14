"""scripts/slurm/eval_selfplay_cpp.sh: the self-play benchmark by this repository's C++ evaluation (spc_eval).

The job is run for real, in a stand-in checkout, with stand-ins for srun (it records its command line and exits
with the codes it is given) and for the program (SPC_EVAL). What is checked: one MPI rank per GPU with the node's
CPUs split between them, the settings that reach spc_eval in the reference's key=value form (the replay pages of the
failed episodes by default, as the Python job, at most spc_eval's number per shard unless MAX_RENDERED_FAILURES names
another), a run without a model is refused before anything starts, a wandb report is refused (the site script
reports), an MPI start-up that timed out (exit code 75) is retried up to three times, and without SPC_EVAL the job
builds spc_eval through scripts/slurm/build_spc_program.sh (the build folder's lock, test_build_spc_program.py; a
stand-in for it here) and starts nothing when that fails.
"""

import os
import re
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

EVAL_ROOT = Path(__file__).resolve().parents[2]
SRUN_STAND_IN = """#!/bin/bash
echo "SRUN $*" >> "$SRUN_RECORD"
read -r -a codes <<< "${SRUN_EXIT_CODES:-0}"
calls=$(grep -c '^SRUN' "$SRUN_RECORD")
index=$((calls - 1))
[ "$index" -lt "${#codes[@]}" ] || index=$((${#codes[@]} - 1))
exit "${codes[$index]}"
"""
NOT_INHERITED = {"PD", "SLURM_SUBMIT_DIR", "SLURM_CPUS_PER_TASK", "SLURM_CPUS_ON_NODE", "RUN_DIR", "GPUS_PER_NODE",
                 "WORKERS_PER_GPU", "WORKERS_PER_BATCH", "BENCHMARK", "MAP_DIR", "TOTAL_SCENARIOS", "SCENARIO_LENGTH",
                 "EVAL_OUTPUT_DIR_NAME", "SPC_EVAL", "SRUN_EXIT_CODES", "JOB_ENV_PRINTED_FOR", "RENDER_FILTER",
                 "CAPTURE_OBSERVATIONS", "MAX_RENDERED_FAILURES", "WANDB_REPORT", "RESULT_FOLDER_FILE"}


def make_executable(path, text):
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


@pytest.fixture
def job(tmp_path):
    root = tmp_path / "checkout" / "eval"
    shutil.copytree(EVAL_ROOT / "scripts", root / "scripts")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    make_executable(bin_dir / "srun", SRUN_STAND_IN)
    program = tmp_path / "spc_eval"
    make_executable(program, "#!/bin/bash\nexit 0\n")
    run_dir = tmp_path / "runs" / "a_run"
    run_dir.mkdir(parents=True)
    (run_dir / "final_model.safetensors").write_bytes(b"model")
    return {"root": root, "bin": bin_dir, "program": program, "run_dir": run_dir, "record": tmp_path / "srun.log"}


def run_job(job, **settings):
    environment = {key: value for key, value in os.environ.items() if key not in NOT_INHERITED}
    environment.update(
        PATH=f"{job['bin']}:{environment.get('PATH', '/usr/bin:/bin')}",
        SLURM_CPUS_ON_NODE="480",
        SPC_EVAL=str(job["program"]),
        RUN_DIR=str(job["run_dir"]),
        SRUN_RECORD=str(job["record"]),
    )
    environment.update({name: str(value) for name, value in settings.items() if value is not None})
    for name, value in settings.items():
        if value is None:
            environment.pop(name, None)
    result = subprocess.run(
        ["bash", "scripts/slurm/eval_selfplay_cpp.sh"],
        cwd=job["root"],
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    calls = job["record"].read_text().splitlines() if job["record"].exists() else []
    return result, [call[len("SRUN ") :].split() for call in calls]


def split_stamp(call):
    """A call without its last setting, which gives the results folder its time stamp, and that stamp."""
    stamp = re.fullmatch(r"eval\.output_subdir=(\d{8}-\d{6})", call[-1])
    assert stamp, call
    return call[:-1], stamp[1]


def test_one_rank_per_gpu_and_the_settings_reach_spc_eval(job):
    result, calls = run_job(job)
    assert result.returncode == 0, result.stdout + result.stderr
    assert [split_stamp(call)[0] for call in calls] == [[
        "--mpi=pmix", "--cpu-bind=none", "--nodes=1", "-n", "8", "--cpus-per-task=60", "--gres=gpu:8",
        str(job["program"]), "selfplay",
        f"load_model_path={job['run_dir']}/final_model.safetensors",
        "vec.num_envs=60",
        "eval.render_filter=all_infractions", "eval.capture_observations=true",
        "eval.output_name=a_run",
    ]]


def test_every_optional_setting_reaches_spc_eval(job, tmp_path):
    maps = tmp_path / "maps"
    maps.mkdir()
    result, calls = run_job(
        job, GPUS_PER_NODE=2, BENCHMARK="selfplay_fast", WORKERS_PER_BATCH=30, TOTAL_SCENARIOS=800,
        SCENARIO_LENGTH=100, MAP_DIR=maps, EVAL_OUTPUT_DIR_NAME="eval_cpp", RENDER_FILTER="collision_rate",
        MAX_RENDERED_FAILURES=5, CAPTURE_OBSERVATIONS="false",
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert [split_stamp(call)[0] for call in calls] == [[
        "--mpi=pmix", "--cpu-bind=none", "--nodes=1", "-n", "2", "--cpus-per-task=240", "--gres=gpu:2",
        str(job["program"]), "selfplay_fast",
        f"load_model_path={job['run_dir']}/final_model.safetensors",
        "vec.num_envs=240", "vec.batch_size=30", "num_scenarios=800", f"env.map_dir={maps}",
        "env.scenario_length=100", "eval.output_dir_name=eval_cpp", "eval.render_filter=collision_rate",
        "eval.max_rendered_failures=5", "eval.capture_observations=false", "eval.output_name=a_run",
    ]]


def test_the_cap_on_pages_can_be_lifted(job):
    result, calls = run_job(job, MAX_RENDERED_FAILURES="null")
    assert result.returncode == 0, result.stdout + result.stderr
    assert len(calls) == 1
    assert "eval.max_rendered_failures=null" in calls[0]


def test_an_empty_render_filter_renders_no_pages(job):
    result, calls = run_job(job, RENDER_FILTER="")
    assert result.returncode == 0, result.stdout + result.stderr
    assert len(calls) == 1
    assert not any(argument.startswith("eval.render_filter=") for argument in calls[0])


def test_a_wandb_report_is_refused_before_anything_starts(job):
    result, calls = run_job(job, WANDB_REPORT=1)
    assert result.returncode != 0
    assert "REPORT_TO_WANDB" in result.stderr
    assert calls == []


def test_a_run_without_a_model_is_refused_before_anything_starts(job):
    (job["run_dir"] / "final_model.safetensors").unlink()
    result, calls = run_job(job)
    assert result.returncode != 0
    assert "missing model" in result.stderr
    assert calls == []


@pytest.mark.parametrize(
    "codes, expected_calls, expected_exit",
    [("0", 1, 0), ("3", 1, 3), ("75 75 0", 3, 0), ("75 75 75", 3, 75), ("75 4", 2, 4)],
)
def test_an_mpi_start_up_that_timed_out_is_retried(job, codes, expected_calls, expected_exit):
    result, calls = run_job(job, SRUN_EXIT_CODES=codes)
    assert result.returncode == expected_exit, result.stdout + result.stderr
    assert len(calls) == expected_calls


@pytest.mark.parametrize(
    "settings, folder",
    [
        ({}, "eval/selfplay_a_run"),
        ({"BENCHMARK": "selfplay_fast", "EVAL_OUTPUT_DIR_NAME": "eval_cpp"}, "eval_cpp/selfplay_fast_a_run"),
        ({"SRUN_EXIT_CODES": "75 0"}, "eval/selfplay_a_run"),  # the folder of the attempt that ran
    ],
)
def test_the_job_names_its_results_folder_for_its_report(job, tmp_path, settings, folder):
    """Into the file of scripts/kesai/eval_then_report.sh, which reports that folder to wandb. spc_eval makes the folder
    (src/app/eval_main.cpp: <run>/<eval.output_dir_name>/<benchmark>_<eval.output_name>/<eval.output_subdir>); the job
    knows its name because it gives the stamp."""
    folder_file = tmp_path / "result_folder"
    result, calls = run_job(job, RESULT_FOLDER_FILE=folder_file, **settings)
    assert result.returncode == 0, result.stdout + result.stderr
    assert folder_file.read_text() == f"{job['run_dir'].resolve()}/{folder}/{split_stamp(calls[-1])[1]}\n"


def test_without_a_program_the_job_needs_the_repositorys_toolchain(job):
    result, calls = run_job(job, SPC_EVAL=None)  # the stand-in checkout has no toolchain to build with
    assert result.returncode != 0
    assert "no toolchain" in result.stderr
    assert calls == []


def test_without_a_program_the_job_builds_spc_eval_through_build_spc_program(job):
    (job["root"].parent / "toolchain").mkdir()
    record = job["root"].parent / "builds.log"
    make_executable(
        job["root"] / "scripts" / "slurm" / "build_spc_program.sh",
        f'#!/bin/bash\necho "$*" >> "{record}"\necho "{job["program"]}"\n',
    )
    result, calls = run_job(job, SPC_EVAL=None)
    assert result.returncode == 0, result.stdout + result.stderr
    assert record.read_text() == "spc_eval\n"
    assert len(calls) == 1 and str(job["program"]) in calls[0]


def test_a_failed_build_starts_nothing(job):
    (job["root"].parent / "toolchain").mkdir()
    make_executable(job["root"] / "scripts" / "slurm" / "build_spc_program.sh", "#!/bin/bash\nexit 1\n")
    result, calls = run_job(job, SPC_EVAL=None)
    assert result.returncode != 0
    assert calls == []
