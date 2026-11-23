"""Reporting evaluation results to the wandb runs of this repository's trainer.

Two things are not in the reference: WANDB_PROJECT overrides the project a run's config.yaml names
(eval_wandb_report.py), and scripts/kesai/report_run_evals.sh, which reports the finished evaluations of a run
after the fact. The script runs here in a stand-in checkout whose "Python" only records how it was called; no
request is made and no key exists.
"""

import os
import pwd
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

from opengigaflow.ocean.evaluation_utils import eval_wandb_report


EVAL_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = EVAL_ROOT.parent
REAL_HOME = pwd.getpwuid(os.getuid()).pw_dir
ON_KESAI = Path("/cephfs/data").is_dir() or REAL_HOME.startswith("/cephfs/")  # as cluster_env.sh decides it
SECRET = "wandb_v1_not_a_real_key_0123456789"
# The stand-in for $VENV/bin/python: one line per call with its arguments and with what it found in its environment.
PYTHON_STAND_IN = """#!/bin/bash
key=unset
[ -n "${WANDB_API_KEY:-}" ] && key=set
[ "${WANDB_API_KEY:-}" = "$EXPECTED_KEY" ] && key=right
echo "$* | project=$WANDB_PROJECT entity=$WANDB_ENTITY server=$WANDB_BASE_URL key=$key bytecode=${PYTHONDONTWRITEBYTECODE:-unset} pythonpath=${PYTHONPATH-unset}" >> "$RECORD"
case " $* " in *" $FAILING_TYPE "*) exit 1 ;; esac
exit 0
"""
# Settings of the shell that runs the tests must not reach the script. SLURM_SUBMIT_DIR: inside a Slurm job (the
# cluster's test job) the generic job environment takes it for the checkout, and it names the real one.
NOT_INHERITED = {
    "RUN_DIR", "PD", "VENV", "PROJECT_ROOT", "EXTERNAL_HOME", "FORCE", "CARLA_CACHE_SOURCE", "SLURM_SUBMIT_DIR",
    "WANDB_API_KEY", "WANDB_API_KEY_FILE", "WANDB_PROJECT", "WANDB_ENTITY", "WANDB_BASE_URL",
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
    """A stand-in checkout with the real site scripts and a recording stand-in for Python; a run directory with
    evaluation results as the launchers leave them. On the cluster the project folder is fixed, so everything is
    made inside it there (the repository's build folder)."""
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
        "root": root, "venv": venv, "key_file": key_file, "run_dir": run_dir, "outside": outside,
        "record": project_part / "calls.txt", "project_root_setting": project_root_setting,
    }  # fmt: skip
    if ON_KESAI:
        shutil.rmtree(project_part)


def add_result(site, folder, result_file, run_info=None):
    result = site["run_dir"] / "eval" / folder / result_file
    result.parent.mkdir(parents=True, exist_ok=True)
    result.write_text("a result\n")
    if run_info is not None:
        (site["run_dir"] / "eval" / folder / "run_info.txt").write_text(run_info)
    return result


def add_all_results(site):
    """What five evaluation jobs leave behind, with the folder of a nuPlan job that was cut off (no overview.csv)."""
    (site["run_dir"] / "eval" / "nuplan_val14_20261122_001900_6824" / "simulation").mkdir(parents=True)
    return {
        "nuplan_reactive": add_result(site, "nuplan_val14_20261122_002343_6824", "overview.csv"),
        "nuplan_nonreactive": add_result(site, "nuplan_val14_nonreactive_20261122_004122_6825", "overview.csv"),
        "longest6_v2": add_result(site, "carla_longest6_v2_20261122_005726_6826", "results.csv", "seeds 0 1 2\nrepetitions 1\n"),
        "longest6_v1": add_result(site, "carla_longest6_v1_20261122_012205_6827", "aggregate/results.csv", "seeds 0 1 2\nrepetitions 1\n"),
        "selfplay": add_result(site, "selfplay_cpp_run/20261122_021500", "evaluation_summary.json"),
    }  # fmt: skip


def run_report(site, working_directory=None, **settings):
    """Runs the script from the stand-in checkout's root, as its header says, or by its path from another folder."""
    environment = {key: value for key, value in os.environ.items() if key not in NOT_INHERITED}
    environment.update({
        "VENV": str(site["venv"]), "RECORD": str(site["record"]), "EXPECTED_KEY": SECRET, "FAILING_TYPE": "none",
        "WANDB_API_KEY_FILE": str(site["key_file"]), "RUN_DIR": str(site["run_dir"]),
        "CARLA_CACHE_SOURCE": str(site["outside"] / "no_carla_cache"),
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
    return subprocess.run(command, cwd=working_directory, env=environment, capture_output=True, text=True)


def calls(site):
    return site["record"].read_text().splitlines() if site["record"].exists() else []


def test_every_finished_evaluation_is_reported_once(site):
    results = add_all_results(site)
    result = run_report(site)
    assert result.returncode == 0, result.stdout + result.stderr
    run_dir = site["run_dir"]
    environment = (
        "project=self_play_cpp entity=bern_jaeger-ke-sai server=https://api.forge.coreweave.com key=right "
        "bytecode=1 pythonpath=unset"
    )
    report = "opengigaflow/ocean/evaluation_utils/eval_wandb_report.py"
    assert calls(site) == [
        f"{report} nuplan_reactive {results['nuplan_reactive']} --run-dir {run_dir} --expected-episode-count 1118 | {environment}",
        f"{report} nuplan_nonreactive {results['nuplan_nonreactive']} --run-dir {run_dir} --expected-episode-count 1118 | {environment}",
        f"{report} longest6_v2 {results['longest6_v2']} --run-dir {run_dir} --expected-episode-count 108 | {environment}",
        f"{report} longest6_v1 {results['longest6_v1']} --run-dir {run_dir} --expected-episode-count 108 | {environment}",
        f"{report} selfplay {results['selfplay']} --run-dir {run_dir} | {environment}",
    ]  # fmt: skip
    for result_file in results.values():
        marker = result_file.parent / ".reported_to_wandb"
        assert marker.read_text().startswith("bern_jaeger-ke-sai/self_play_cpp, ")
    # the key reached the report and nothing else: not the script's output, not a file
    assert SECRET not in result.stdout + result.stderr
    assert all(SECRET not in path.read_text(errors="ignore") for path in run_dir.rglob("*") if path.is_file())

    # a second call reports nothing; FORCE=1 reports everything again
    site["record"].unlink()
    again = run_report(site)
    assert again.returncode == 0 and calls(site) == []
    assert again.stdout.count("already reported") == 5
    forced = run_report(site, FORCE=1)
    assert forced.returncode == 0 and len(calls(site)) == 5


def test_the_checkout_is_the_scripts_own_whatever_job_calls_it(site):
    """tools/cluster_wandb_report.sbatch of the repository is submitted from the repository's root, one folder above
    this checkout, and calls the script by its path: the folder the surrounding job was submitted from (which the
    generic job environment takes for the checkout) and a PD left over in the environment must not matter. The
    first such job failed with "is not the OpenGigaFlow checkout" (2026-11-22, job 6956)."""
    result_file = add_result(site, "nuplan_val14_20261122_002343_6824", "overview.csv")
    repository_root = site["root"].parent
    result = run_report(
        site, working_directory=site["outside"], SLURM_SUBMIT_DIR=repository_root, PD=site["outside"], SLURM_JOB_ID=6956
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert len(calls(site)) == 1 and f" nuplan_reactive {result_file} " in calls(site)[0]
    # the job's home, where wandb's library keeps its files, is this checkout's; nothing was made anywhere else
    assert (site["root"] / "experiments" / "home" / "wandb").is_dir()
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
    result = run_report(
        site, WANDB_PROJECT="another_project", WANDB_ENTITY="another-team", WANDB_BASE_URL="https://api.wandb.ai",
        WANDB_API_KEY=SECRET, WANDB_API_KEY_FILE=site["outside"] / "no_such_file",
    )  # fmt: skip
    assert result.returncode == 0, result.stdout + result.stderr
    assert calls(site)[0].endswith(
        "| project=another_project entity=another-team server=https://api.wandb.ai key=right bytecode=1 pythonpath=unset"
    )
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
