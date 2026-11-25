"""Reporting evaluation results to the wandb runs of this repository's trainer.

Two things are not in the reference: WANDB_PROJECT overrides the project a run's config.yaml names
(eval_wandb_report.py, and its C++ port `spc_wandb report`, tested in tests/wandb/test_wandb_report.cpp of the
repository), and scripts/kesai/report_run_evals.sh, which an evaluation job runs as its last step
(scripts/kesai/eval_then_report.sh): it brings the run up to date on wandb with the repository's `spc_wandb upload`
and reports the job's evaluation with `spc_wandb report`, under a lock, because the evaluation jobs of a run end
side by side. The script runs here in a stand-in checkout whose spc_wandb only records how it was called; no
request is made and no key exists.
"""

import fcntl
import os
import pwd
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import pytest

from opengigaflow.ocean.evaluation_utils import eval_wandb_report


EVAL_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = EVAL_ROOT.parent
REAL_HOME = pwd.getpwuid(os.getuid()).pw_dir
ON_KESAI = Path("/cephfs/data").is_dir() or REAL_HOME.startswith("/cephfs/")  # as cluster_env.sh decides it
SECRET = "wandb_v1_not_a_real_key_0123456789"
# The stand-in for the repository's spc_wandb, which uploads and reports: one line per call with its arguments and
# with what it found in its environment. It must get the key file's place and never the key itself in its
# environment unless the caller's environment held one (key=right: the key of the test). A report of FAILING_TYPE
# fails; an upload ends with UPLOADER_EXIT_CODE. `report` alone is the script's question whether the program can
# report: answered with the usage error of the real one, not recorded.
SPC_WANDB_STAND_IN = """#!/bin/bash
if [ "$1" = report ] && [ $# -eq 1 ]; then echo "spc_wandb: report needs an evaluation and its result file" >&2; exit 2; fi
key=unset
[ -n "${WANDB_API_KEY:-}" ] && key=set
[ -n "${WANDB_API_KEY:-}" ] && [ "${WANDB_API_KEY:-}" = "$EXPECTED_KEY" ] && key=right
echo "spc_wandb $* | entity=$WANDB_ENTITY server=$WANDB_BASE_URL key=$key key_file=${WANDB_API_KEY_FILE:-unset}" >> "$RECORD"
if [ "$1" = report ]; then
    case " $* " in *" $FAILING_TYPE "*) exit 1 ;; esac
    exit 0
fi
exit "${UPLOADER_EXIT_CODE:-0}"
"""
# A spc_wandb built before its report command existed (2026-11-23), as the checkouts of the runs trained until then
# have it: it uploads (recorded as "old spc_wandb"), and knows no report.
OLD_SPC_WANDB_STAND_IN = """#!/bin/bash
if [ "$1" = report ]; then echo "spc_wandb: unknown command 'report'" >&2; exit 2; fi
echo "old spc_wandb $*" >> "$RECORD"
exit 0
"""
# The stand-in for $VENV/bin/python, which the site environment (scripts/slurm/job_env.sh) wants to exist: the
# report needs no Python, so a call is recorded and fails.
PYTHON_STAND_IN = """#!/bin/bash
echo "python $*" >> "$RECORD"
exit 1
"""
# Settings of the shell that runs the tests must not reach the script. SLURM_SUBMIT_DIR: inside a Slurm job (the
# cluster's test job) the generic job environment takes it for the checkout, and it names the real one.
NOT_INHERITED = {
    "RUN_DIR", "PD", "VENV", "PROJECT_ROOT", "EXTERNAL_HOME", "FORCE", "CARLA_CACHE_SOURCE", "SLURM_SUBMIT_DIR",
    "WANDB_API_KEY", "WANDB_API_KEY_FILE", "WANDB_PROJECT", "WANDB_ENTITY", "WANDB_BASE_URL",
    "SPC_WANDB_BINARY", "UPLOADER_EXIT_CODE",
}  # fmt: skip


def test_the_project_of_a_run_comes_from_its_config(tmp_path, monkeypatch):
    monkeypatch.delenv("WANDB_PROJECT", raising=False)
    config = tmp_path / "config.yaml"
    config.write_text("run_name: cpp_k_scaled_0085_1000\nwandb: false\nwandb_project: opengigaflow\n")
    assert eval_wandb_report.load_run_identity(str(config)) == {
        "run_name": "cpp_k_scaled_0085_1000",
        "wandb_project": "opengigaflow",
    }


def test_wandb_project_names_the_project_of_a_run_that_was_uploaded_later(tmp_path, monkeypatch):
    config = tmp_path / "config.yaml"
    config.write_text("run_name: cpp_k_scaled_0085_1000\nwandb: false\nwandb_project: opengigaflow\n")
    monkeypatch.setenv("WANDB_PROJECT", "self_play_cpp")
    assert eval_wandb_report.load_run_identity(str(config)) == {
        "run_name": "cpp_k_scaled_0085_1000",
        "wandb_project": "self_play_cpp",
    }
    # an empty setting is no setting
    monkeypatch.setenv("WANDB_PROJECT", "  ")
    assert eval_wandb_report.load_run_identity(str(config))["wandb_project"] == "opengigaflow"
    # the config must still be a run's config
    config.write_text("wandb_project: opengigaflow\n")
    monkeypatch.setenv("WANDB_PROJECT", "self_play_cpp")
    with pytest.raises(eval_wandb_report.EvalReportError, match="missing a usable run_name"):
        eval_wandb_report.load_run_identity(str(config))


@pytest.fixture
def site(tmp_path):
    """A stand-in checkout with the real site scripts, a recording stand-in for spc_wandb (named by SPC_WANDB_BINARY
    unless a test says otherwise) and one for Python, and a run directory with evaluation results as the launchers
    leave them. On the cluster the project folder is fixed, so everything is made inside it there (the repository's
    build folder)."""
    tmp_path = tmp_path.resolve()
    if ON_KESAI:
        base = REPO_ROOT / "build" / "eval_tests_cache"
        base.mkdir(parents=True, exist_ok=True)
        project_part = Path(tempfile.mkdtemp(prefix="wandb_report_", dir=base)).resolve()
        project_root_setting = None
    else:
        project_part = tmp_path / "project"
        project_root_setting = project_part
    root = project_part / "checkout" / "eval"
    shutil.copytree(EVAL_ROOT / "scripts", root / "scripts")
    (root / "setup.py").write_text("")
    program = project_part / "bin" / "spc_wandb"
    put_program(program)
    venv = project_part / "venv"
    (venv / "bin").mkdir(parents=True)
    (venv / "bin" / "python").write_text(PYTHON_STAND_IN)
    (venv / "bin" / "python").chmod(0o755)
    key_file = project_part / "the_key"
    key_file.write_text(SECRET + "\n")
    key_file.chmod(0o600)
    run_dir = project_part / "runs" / "cpp_run"
    (run_dir / "eval").mkdir(parents=True)
    (run_dir / "config.yaml").write_text("run_name: cpp_run\nwandb: false\nwandb_project: opengigaflow\n")
    outside = tmp_path / "outside"
    outside.mkdir()
    yield {
        "root": root, "program": program, "venv": venv, "key_file": key_file, "run_dir": run_dir, "outside": outside,
        "record": project_part / "calls.txt", "project_root_setting": project_root_setting,
        "project_part": project_part,
    }  # fmt: skip
    if ON_KESAI:
        shutil.rmtree(project_part)


def put_program(path, text=SPC_WANDB_STAND_IN):
    """A stand-in for spc_wandb at `path` (OLD_SPC_WANDB_STAND_IN: one built before the report command)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(0o755)
    return path


def add_result(site, folder, result_file, run_info=None):
    result = site["run_dir"] / "eval" / folder / result_file
    result.parent.mkdir(parents=True, exist_ok=True)
    result.write_text("a result\n")
    if run_info is not None:
        (site["run_dir"] / "eval" / folder / "run_info.txt").write_text(run_info)
    return result


def add_all_results(site):
    """What six evaluation jobs leave behind, with the folder of a nuPlan job that was cut off (no overview.csv)."""
    (site["run_dir"] / "eval" / "nuplan_val14_20261122_001900_6824" / "simulation").mkdir(parents=True)
    return {
        "nuplan_reactive": add_result(site, "nuplan_val14_20261122_002343_6824", "overview.csv"),
        "nuplan_nonreactive": add_result(site, "nuplan_val14_nonreactive_20261122_004122_6825", "overview.csv"),
        "longest6_v2": add_result(site, "carla_longest6_v2_20261122_005726_6826", "results.csv", "seeds 0 1 2\nrepetitions 1\n"),
        "longest6_v1": add_result(site, "carla_longest6_v1_20261122_012205_6827", "aggregate/results.csv", "seeds 0 1 2\nrepetitions 1\n"),
        "selfplay": add_result(site, "selfplay_cpp_run/20261122_021500", "evaluation_summary.json"),
        "alpasim": add_result(site, "alpasim_20261122_030000_6829", "results.txt", "checkpoint x\nscenes 405\nn_scenes 0\n"),
    }  # fmt: skip


def add_metrics(site):
    """A metrics.jsonl in the run directory: a run of this repository's trainer, which is uploaded first."""
    (site["run_dir"] / "metrics.jsonl").write_text('{"step": 1, "wall_time": 1.0}\n')


def report_command(site, working_directory, arguments, settings):
    """(command, working directory, environment) of one call of the script."""
    environment = {key: value for key, value in os.environ.items() if key not in NOT_INHERITED}
    environment.update({
        "VENV": str(site["venv"]), "RECORD": str(site["record"]), "EXPECTED_KEY": SECRET, "FAILING_TYPE": "none",
        "WANDB_API_KEY_FILE": str(site["key_file"]), "RUN_DIR": str(site["run_dir"]),
        "CARLA_CACHE_SOURCE": str(site["outside"] / "no_carla_cache"), "SPC_WANDB_BINARY": str(site["program"]),
    })  # fmt: skip
    if site["project_root_setting"] is not None:
        environment["PROJECT_ROOT"] = str(site["project_root_setting"])
    environment.update({name: str(value) for name, value in settings.items()})
    for name in [name for name, value in settings.items() if value is None]:
        environment.pop(name)
    if working_directory is None:
        command, working_directory = ["bash", "scripts/kesai/report_run_evals.sh"], site["root"]
    else:
        command = ["bash", str(site["root"] / "scripts" / "kesai" / "report_run_evals.sh")]
    return [*command, *arguments], working_directory, environment


def run_report(site, working_directory=None, arguments=(), **settings):
    """Runs the script from the stand-in checkout's root, as its header says, or by its path from another folder;
    arguments: the evaluations to report (none: all); settings: environment variables (None: unset)."""
    command, working_directory, environment = report_command(site, working_directory, arguments, settings)
    return subprocess.run(command, cwd=working_directory, env=environment, capture_output=True, text=True)


def calls(site):
    return site["record"].read_text().splitlines() if site["record"].exists() else []


def test_every_finished_evaluation_is_reported_once(site):
    results = add_all_results(site)
    result = run_report(site)
    assert result.returncode == 0, result.stdout + result.stderr
    run_dir = site["run_dir"]
    # spc_wandb reads the key file itself: the key is in no environment
    environment = f"entity=bern_jaeger-ke-sai server=https://api.forge.coreweave.com key=unset key_file={site['key_file']}"
    report = "spc_wandb report"
    project = "--project self_play_cpp"
    assert calls(site) == [
        f"{report} nuplan_reactive {results['nuplan_reactive']} --run-dir {run_dir} {project} --expected-episode-count 1118 | {environment}",
        f"{report} nuplan_nonreactive {results['nuplan_nonreactive']} --run-dir {run_dir} {project} --expected-episode-count 1118 | {environment}",
        f"{report} longest6_v2 {results['longest6_v2']} --run-dir {run_dir} {project} --expected-episode-count 108 | {environment}",
        f"{report} longest6_v1 {results['longest6_v1']} --run-dir {run_dir} {project} --expected-episode-count 108 | {environment}",
        f"{report} selfplay {results['selfplay']} --run-dir {run_dir} {project} | {environment}",
        f"{report} alpasim {results['alpasim']} --run-dir {run_dir} {project} --expected-episode-count 405 | {environment}",
    ]  # fmt: skip
    # (no Python ran: its stand-in would have left a line)
    for result_file in results.values():
        marker = result_file.parent / ".reported_to_wandb"
        assert marker.read_text().startswith("bern_jaeger-ke-sai/self_play_cpp, ")
    # the key reached nothing: not the script's output, not a file
    assert SECRET not in result.stdout + result.stderr
    assert all(SECRET not in path.read_text(errors="ignore") for path in run_dir.rglob("*") if path.is_file())

    # a second call reports nothing; FORCE=1 reports everything again
    site["record"].unlink()
    again = run_report(site)
    assert again.returncode == 0 and calls(site) == []
    assert again.stdout.count("already reported") == 6
    forced = run_report(site, FORCE=1)
    assert forced.returncode == 0 and len(calls(site)) == 6


def test_the_checkout_is_the_scripts_own_whatever_job_calls_it(site):
    """A job that was submitted from another folder (the repository's root, one folder above this checkout) can
    call the script by its path: the folder the surrounding job was submitted from (which the generic job
    environment takes for the checkout) and a PD left over in the environment must not matter. The first such job
    failed with "is not the OpenGigaFlow checkout" (2026-11-22, job 6956)."""
    result_file = add_result(site, "nuplan_val14_20261122_002343_6824", "overview.csv")
    repository_root = site["root"].parent
    result = run_report(
        site, working_directory=site["outside"], SLURM_SUBMIT_DIR=repository_root, PD=site["outside"], SLURM_JOB_ID=6956
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert len(calls(site)) == 1 and f" nuplan_reactive {result_file} " in calls(site)[0]
    # the job's home is this checkout's; nothing was made anywhere else
    assert (site["root"] / "experiments" / "home").is_dir()
    assert not (repository_root / "experiments").exists() and list(site["outside"].iterdir()) == []


def test_only_what_has_a_result_is_reported_and_the_newest_of_it(site):
    # nuPlan reactive twice (the second job is the newer one), longest6 v2 with two seeds and two repetitions
    add_result(site, "nuplan_val14_20261122_002343_6824", "overview.csv")
    newer = add_result(site, "nuplan_val14_20261123_101500_6990", "overview.csv")
    (site["run_dir"] / "eval" / "nuplan_val14_20261124_000000_7000" / "simulation").mkdir(parents=True)  # cut off
    longest6 = add_result(site, "carla_longest6_v2_20261122_005726_6826", "results.csv", "seeds 0 1\nrepetitions 2\n")
    result = run_report(site)
    assert result.returncode == 0, result.stdout + result.stderr
    recorded = calls(site)
    assert len(recorded) == 2
    assert f"nuplan_reactive {newer} " in recorded[0]
    assert f"longest6_v2 {longest6} " in recorded[1] and "--expected-episode-count 144 " in recorded[1]
    for missing in ("nuplan_nonreactive", "longest6_v1", "selfplay"):
        assert f"{missing}: no finished result in" in result.stdout


def test_a_report_that_fails_is_not_marked_and_fails_the_script(site):
    results = add_all_results(site)
    result = run_report(site, FAILING_TYPE="longest6_v2")
    assert result.returncode == 1
    assert "longest6_v2: the report failed" in result.stdout
    assert "1 report(s) failed" in result.stderr
    assert not (results["longest6_v2"].parent / ".reported_to_wandb").exists()
    # the others went through, and the next call tries only the failed one
    assert (results["selfplay"].parent / ".reported_to_wandb").exists()
    site["record"].unlink()
    assert run_report(site).returncode == 0
    assert len(calls(site)) == 1 and " longest6_v2 " in calls(site)[0]


def test_a_longest6_result_without_its_run_info_is_not_reported(site):
    add_result(site, "carla_longest6_v1_20261122_012205_6827", "results.csv")
    result = run_report(site)
    assert result.returncode == 1
    assert "longest6_v1:" in result.stdout and "has no usable run_info.txt" in result.stdout
    assert calls(site) == []


def test_the_place_and_the_key_can_be_given(site):
    add_result(site, "nuplan_val14_20261122_002343_6824", "overview.csv")
    no_file = site["outside"] / "no_such_file"
    result = run_report(
        site, WANDB_PROJECT="another_project", WANDB_ENTITY="another-team", WANDB_BASE_URL="https://api.wandb.ai",
        WANDB_API_KEY=SECRET, WANDB_API_KEY_FILE=no_file,
    )  # fmt: skip
    assert result.returncode == 0, result.stdout + result.stderr
    assert " --project another_project " in calls(site)[0]
    # a key given in the environment reaches the program as it is
    assert calls(site)[0].endswith(f"| entity=another-team server=https://api.wandb.ai key=right key_file={no_file}")
    assert SECRET not in result.stdout + result.stderr


def test_without_a_key_nothing_is_reported(site):
    add_all_results(site)
    result = run_report(site, WANDB_API_KEY_FILE=site["outside"] / "no_such_file")
    assert result.returncode != 0
    assert "no wandb key" in result.stderr
    assert calls(site) == []


def test_a_run_directory_outside_the_project_folder_is_refused(site):
    foreign = site["outside"] / "foreign_run"
    (foreign / "eval" / "nuplan_val14_20261122_002343_6824").mkdir(parents=True)
    (foreign / "config.yaml").write_text("run_name: foreign_run\nwandb_project: p\n")
    (foreign / "eval" / "nuplan_val14_20261122_002343_6824" / "overview.csv").write_text("a result\n")
    result = run_report(site, RUN_DIR=foreign)
    assert result.returncode != 0
    assert "is outside the project folder" in result.stderr
    assert calls(site) == []
    # nothing was written there (the report would leave a marker and a lock file)
    assert sorted(path.name for path in foreign.rglob("*")) == ["config.yaml", "eval", "nuplan_val14_20261122_002343_6824", "overview.csv"]


def test_a_folder_that_is_no_run_directory_is_refused(site):
    (site["run_dir"] / "config.yaml").unlink()
    result = run_report(site)
    assert result.returncode != 0
    assert "has no config.yaml: not a run directory" in result.stderr
    assert calls(site) == []


# ---- the evaluations a job names: every evaluation job reports its own


def test_only_the_named_evaluations_are_reported(site):
    """An evaluation job reports its own result; the run's other evaluations are still running on other nodes."""
    results = add_all_results(site)
    result = run_report(site, arguments=["longest6_v2"])
    assert result.returncode == 0, result.stdout + result.stderr
    assert len(calls(site)) == 1 and f" longest6_v2 {results['longest6_v2']} " in calls(site)[0]
    assert (results["longest6_v2"].parent / ".reported_to_wandb").exists()
    for other in ("nuplan_reactive", "nuplan_nonreactive", "longest6_v1", "selfplay", "alpasim"):
        assert not (results[other].parent / ".reported_to_wandb").exists()
        assert f"{other}:" not in result.stdout  # not even looked for
    # several can be named; a later call without names reports what is left
    site["record"].unlink()
    assert run_report(site, arguments=["selfplay", "nuplan_reactive"]).returncode == 0
    assert [line.split()[2] for line in calls(site)] == ["nuplan_reactive", "selfplay"]
    site["record"].unlink()
    assert run_report(site).returncode == 0
    assert [line.split()[2] for line in calls(site)] == ["nuplan_nonreactive", "longest6_v1", "alpasim"]


def test_an_evaluation_the_script_does_not_know_is_refused(site):
    add_all_results(site)
    result = run_report(site, arguments=["selfplay", "longest6_v3"])
    assert result.returncode == 2
    assert "unknown evaluation 'longest6_v3'" in result.stderr
    assert calls(site) == []


def test_a_named_evaluation_without_a_result_is_said_and_is_no_failure(site):
    result = run_report(site, arguments=["nuplan_nonreactive"])
    assert result.returncode == 0, result.stdout + result.stderr
    assert "nuplan_nonreactive: no finished result in" in result.stdout
    assert calls(site) == []


# ---- one upload or report of a run at a time


def test_two_jobs_of_one_run_do_not_upload_or_report_at_the_same_time(site):
    """The evaluation jobs of a run end side by side on different nodes; the step waits for the run's lock."""
    add_all_results(site)
    add_metrics(site)
    command, working_directory, environment = report_command(site, None, ["selfplay"], {})
    with open(site["run_dir"] / ".wandb_report.lock", "w") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)  # another job of the run is in its report
        process = subprocess.Popen(command, cwd=working_directory, env=environment, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        time.sleep(1.5)
        assert process.poll() is None and calls(site) == []  # neither the upload nor a report has started
        fcntl.flock(lock_file, fcntl.LOCK_UN)
    stdout, stderr = process.communicate(timeout=60)
    assert process.returncode == 0, stdout + stderr
    assert len(calls(site)) == 2 and calls(site)[0].startswith("spc_wandb upload ") and calls(site)[1].startswith("spc_wandb report selfplay ")


# ---- the run is brought up to date on wandb before a result is reported into it


def test_the_run_is_uploaded_first_and_neither_step_gets_the_key(site):
    results = add_all_results(site)
    add_metrics(site)
    result = run_report(site, arguments=["nuplan_reactive"])
    assert result.returncode == 0, result.stdout + result.stderr
    recorded = calls(site)
    environment = f"entity=bern_jaeger-ke-sai server=https://api.forge.coreweave.com key=unset key_file={site['key_file']}"
    assert recorded == [
        f"spc_wandb upload {site['run_dir']} --project self_play_cpp | {environment}",
        f"spc_wandb report nuplan_reactive {results['nuplan_reactive']} --run-dir {site['run_dir']} --project self_play_cpp "
        f"--expected-episode-count 1118 | {environment}",
    ]
    assert SECRET not in result.stdout + result.stderr


def test_a_key_of_the_environment_reaches_the_program_as_it_is(site):
    add_all_results(site)
    add_metrics(site)
    result = run_report(
        site, arguments=["selfplay"], WANDB_API_KEY=SECRET, WANDB_API_KEY_FILE=site["outside"] / "no_such_file",
        WANDB_PROJECT="another_project",
    )  # fmt: skip
    assert result.returncode == 0, result.stdout + result.stderr
    assert calls(site)[0].startswith(f"spc_wandb upload {site['run_dir']} --project another_project | ")
    assert calls(site)[1].startswith("spc_wandb report selfplay ") and " --project another_project " in calls(site)[1]
    assert all(" key=right " in line for line in calls(site))
    assert SECRET not in result.stdout + result.stderr


def test_an_upload_that_fails_reports_nothing(site):
    results = add_all_results(site)
    add_metrics(site)
    result = run_report(site, UPLOADER_EXIT_CODE=3)
    assert result.returncode == 3  # the uploader's: 3 = the server could not be reached (src/wandb/README.md)
    assert "the upload of" in result.stderr and "failed (exit code 3): nothing is reported" in result.stderr
    assert len(calls(site)) == 1 and calls(site)[0].startswith("spc_wandb upload ")
    assert not any((result_file.parent / ".reported_to_wandb").exists() for result_file in results.values())


@pytest.mark.parametrize("place", ["the run's checkout", "this checkout's repository"])
def test_the_program_is_found_where_a_checkout_builds_it(site, place):
    """Without SPC_WANDB_BINARY: build/release/src/app/spc_wandb of the checkout the run lies in
    (<checkout>/runs/<run>), else of the repository this evaluation checkout belongs to."""
    add_result(site, "nuplan_val14_20261122_002343_6824", "overview.csv")
    add_metrics(site)
    base = site["run_dir"].parent.parent if place == "the run's checkout" else site["root"].parent
    program = put_program(base / "build" / "release" / "src" / "app" / "spc_wandb")
    result = run_report(site, SPC_WANDB_BINARY=None)
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"bringing the run up to date with {program}" in result.stdout
    assert calls(site)[0].startswith("spc_wandb upload ") and calls(site)[1].startswith("spc_wandb report ") and len(calls(site)) == 2


def test_the_runs_own_checkout_comes_before_this_repository(site):
    add_result(site, "nuplan_val14_20261122_002343_6824", "overview.csv")
    own = put_program(site["run_dir"].parent.parent / "build" / "release" / "src" / "app" / "spc_wandb")
    put_program(site["root"].parent / "build" / "release" / "src" / "app" / "spc_wandb")
    result = run_report(site, SPC_WANDB_BINARY=None)
    assert result.returncode == 0 and f"program {own}" in result.stdout


def test_without_a_program_nothing_is_reported(site):
    """Nothing but spc_wandb reports: without it the step fails (the evaluation job then shows as failed, and its
    result is reported by the next call that finds a program)."""
    results = add_all_results(site)
    result = run_report(site, SPC_WANDB_BINARY=None)
    assert result.returncode == 1
    assert "no spc_wandb program that can report" in result.stderr and "nothing can be reported" in result.stderr
    assert calls(site) == []
    assert not any((result_file.parent / ".reported_to_wandb").exists() for result_file in results.values())
    # a program that cannot report counts as none
    add_metrics(site)
    put_program(site["run_dir"].parent.parent / "build" / "release" / "src" / "app" / "spc_wandb", OLD_SPC_WANDB_STAND_IN)
    result = run_report(site, SPC_WANDB_BINARY=None)
    assert result.returncode == 1 and "no spc_wandb program that can report" in result.stderr
    assert calls(site) == []  # not even the upload


def test_a_program_built_before_the_report_command_is_passed_over(site):
    """The checkouts of the runs trained before 2026-11-23 hold a spc_wandb without the report command: the search
    goes on to this repository's program, which uploads and reports."""
    result_file = add_result(site, "nuplan_val14_20261122_002343_6824", "overview.csv")
    add_metrics(site)
    old = put_program(site["run_dir"].parent.parent / "build" / "release" / "src" / "app" / "spc_wandb", OLD_SPC_WANDB_STAND_IN)
    new = put_program(site["root"].parent / "build" / "release" / "src" / "app" / "spc_wandb")
    result = run_report(site, SPC_WANDB_BINARY=None)
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"wandb: {old} has no report command (built before 2026-11-23); looking further" in result.stdout
    assert f"bringing the run up to date with {new}" in result.stdout
    assert [line.split(" | ")[0] for line in calls(site)] == [
        f"spc_wandb upload {site['run_dir']} --project self_play_cpp",
        f"spc_wandb report nuplan_reactive {result_file} --run-dir {site['run_dir']} --project self_play_cpp --expected-episode-count 1118",
    ]


def test_a_named_program_without_the_report_command_is_an_error(site):
    results = add_all_results(site)
    old = put_program(site["project_part"] / "old" / "spc_wandb", OLD_SPC_WANDB_STAND_IN)
    result = run_report(site, SPC_WANDB_BINARY=old)
    assert result.returncode == 1
    assert f"{old} has no report command (built before 2026-11-23): name a newer build (SPC_WANDB_BINARY)" in result.stderr
    assert calls(site) == []
    assert not any((result_file.parent / ".reported_to_wandb").exists() for result_file in results.values())


def test_a_run_of_another_trainer_is_not_uploaded(site):
    """A run directory without metrics.jsonl (a copy of a reference run's checkpoint and config) has nothing the
    uploader could send; its page on wandb is expected to exist, and the result is reported into it."""
    add_result(site, "nuplan_val14_20261122_002343_6824", "overview.csv")
    result = run_report(site)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "has no metrics.jsonl" in result.stdout
    assert len(calls(site)) == 1 and calls(site)[0].startswith("spc_wandb report nuplan_reactive ")


def test_a_named_program_that_is_no_program_is_an_error(site):
    results = add_all_results(site)
    result = run_report(site, SPC_WANDB_BINARY=site["outside"] / "no_such_program")
    assert result.returncode == 1 and "is not a program" in result.stderr
    assert calls(site) == []
    assert not any((result_file.parent / ".reported_to_wandb").exists() for result_file in results.values())


def test_an_alpasim_subset_or_an_ablation_is_not_reported(site):
    """The reference reported only a complete AlpaSim evaluation with its default settings: a run of N_SCENES scenes
    (n_scenes in run_info.txt) is left out, a tagged ablation (alpasim_r6_...) is not the evaluation's result."""
    subset = add_result(site, "alpasim_20261122_030000_6829", "results.txt", "scenes 2\nn_scenes 2\n")
    add_result(site, "alpasim_r6_20261123_030000_6830", "results.txt", "scenes 405\nn_scenes 0\n")
    result = run_report(site, arguments=["alpasim"])
    assert result.returncode == 0, result.stdout + result.stderr
    assert calls(site) == []
    assert f"alpasim: {subset} is a subset of the scenes" in result.stdout
