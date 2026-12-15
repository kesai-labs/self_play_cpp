"""Reporting evaluation results to the wandb runs of this repository's trainer.

Not in the reference: scripts/kesai/report_run_evals.sh, which an evaluation job runs as its last step
(scripts/kesai/eval_then_report.sh): it brings the run up to date on wandb with the repository's `spc_wandb upload`
and reports the job's evaluation with `spc_wandb report`, under a lock, because the evaluation jobs of a run end
side by side. The script runs here in a stand-in checkout whose spc_wandb only records how it was called; no
request is made and no key exists. Which result is reported: the folder the job wrote, whatever else lies in the run's
eval/; a call by hand that names none gets the newest one only where the folders' names leave no choice.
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
# Settings of the shell that runs the tests must not reach the script. SLURM_SUBMIT_DIR: inside a Slurm job (the
# cluster's test job) the generic job environment takes it for the checkout, and it names the real one.
NOT_INHERITED = {
    "RUN_DIR", "PD", "PROJECT_ROOT", "EXTERNAL_HOME", "FORCE", "CARLA_CACHE_SOURCE", "SLURM_SUBMIT_DIR",
    "WANDB_API_KEY", "WANDB_API_KEY_FILE", "WANDB_PROJECT", "WANDB_ENTITY", "WANDB_BASE_URL",
    "SPC_WANDB_BINARY", "UPLOADER_EXIT_CODE", "REPORT_TO_WANDB", "RESULT_FOLDER_FILE", "WORKERS", "SLURM_MEM_PER_NODE",
    "SEEDS", "REPETITIONS", "SCENARIOS", "ROUTE_SUBSET",
}  # fmt: skip
WHOLE_BENCHMARK = "seeds 0 1 2\nrepetitions 1\n"  # run_info.txt of a CARLA evaluation whose number may be reported
# what a standard CARLA evaluation of a run with today's defaults has in its folder's name (eval_longest6_v2.sh)
TOLD_THE_CARLA_CAR = "brake7_steer0.83_lateral7"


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
    program = project_part / "bin" / "spc_wandb"
    put_program(program)
    key_file = project_part / "the_key"
    key_file.write_text(SECRET + "\n")
    key_file.chmod(0o600)
    run_dir = project_part / "runs" / "cpp_run"
    (run_dir / "eval").mkdir(parents=True)
    (run_dir / "config.yaml").write_text("run_name: cpp_run\nwandb: false\nwandb_project: opengigaflow\n")
    outside = tmp_path / "outside"
    outside.mkdir()
    yield {
        "root": root, "program": program, "key_file": key_file, "run_dir": run_dir, "outside": outside,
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
    """What eight evaluation jobs leave behind, with the folder of a nuPlan job that was cut off (no overview.csv)."""
    (site["run_dir"] / "eval" / "nuplan_val14_20261122_001900_6824" / "simulation").mkdir(parents=True)
    return {
        "nuplan_reactive": add_result(site, "nuplan_val14_20261122_002343_6824", "overview.csv"),
        "nuplan_nonreactive": add_result(site, "nuplan_val14_nonreactive_20261122_004122_6825", "overview.csv"),
        "longest6_v2": add_result(site, "carla_longest6_v2_20261122_005726_6826", "results.csv", WHOLE_BENCHMARK),
        "longest6_v1": add_result(site, "carla_longest6_v1_20261122_012205_6827", "aggregate/results.csv", WHOLE_BENCHMARK),
        "town13_val": add_result(site, "carla_town13_val_20261209_120000_7001", "results.csv", WHOLE_BENCHMARK),
        "town13_1_0": add_result(site, "carla_town13_1_0_20261214_120000_7002", "results.csv", WHOLE_BENCHMARK),
        "selfplay": add_result(site, "selfplay_cpp_run/20261122_021500", "evaluation_summary.json"),
        "alpasim": add_result(site, "alpasim_p441_corrected_20261122_030000_6829", "results.txt", "checkpoint x\nscenes 441\nn_scenes 0\n"),
    }  # fmt: skip


def add_metrics(site):
    """A metrics.jsonl in the run directory: a run of this repository's trainer, which is uploaded first."""
    (site["run_dir"] / "metrics.jsonl").write_text('{"step": 1, "wall_time": 1.0}\n')


def report_command(site, working_directory, arguments, settings):
    """(command, working directory, environment) of one call of the script."""
    environment = {key: value for key, value in os.environ.items() if key not in NOT_INHERITED}
    environment.update({
        "RECORD": str(site["record"]), "EXPECTED_KEY": SECRET, "FAILING_TYPE": "none",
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


def reported_results(site):
    """The result files of the reports so far, as paths in the run's eval/."""
    eval_dir = site["run_dir"] / "eval"
    return [str(Path(line.split()[3]).relative_to(eval_dir)) for line in calls(site) if line.startswith("spc_wandb report ")]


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
        f"{report} town13_val {results['town13_val']} --run-dir {run_dir} {project} --expected-episode-count 60 | {environment}",
        f"{report} town13_1_0 {results['town13_1_0']} --run-dir {run_dir} {project} --expected-episode-count 60 | {environment}",
        f"{report} selfplay {results['selfplay']} --run-dir {run_dir} {project} | {environment}",
        f"{report} alpasim {results['alpasim']} --run-dir {run_dir} {project} --expected-episode-count 441 | {environment}",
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
    assert again.stdout.count("already reported") == 8
    forced = run_report(site, FORCE=1)
    assert forced.returncode == 0 and len(calls(site)) == 8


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
    # nuPlan reactive and self-play twice (the second is the newer one), longest6 v2 twice with the same told limits
    add_result(site, "nuplan_val14_20261122_002343_6824", "overview.csv")
    newer = add_result(site, "nuplan_val14_20261123_101500_6990", "overview.csv")
    (site["run_dir"] / "eval" / "nuplan_val14_20261124_000000_7000" / "simulation").mkdir(parents=True)  # cut off
    add_result(site, "carla_longest6_v2_brake7_20261122_005726_6826", "results.csv", WHOLE_BENCHMARK)
    longest6 = add_result(site, "carla_longest6_v2_brake7_20261122_140000_6900", "aggregate/results.csv", WHOLE_BENCHMARK)
    add_result(site, "selfplay_cpp_run/20261122-021500", "evaluation_summary.json")
    selfplay = add_result(site, "selfplay_cpp_run/20261123-021500", "evaluation_summary.json")
    result = run_report(site)
    assert result.returncode == 0, result.stdout + result.stderr
    recorded = calls(site)
    assert len(recorded) == 3
    assert f"nuplan_reactive {newer} " in recorded[0]
    assert f"longest6_v2 {longest6} " in recorded[1] and "--expected-episode-count 108 " in recorded[1]
    assert f"selfplay {selfplay} " in recorded[2]
    for missing in ("nuplan_nonreactive", "longest6_v1", "town13_val", "town13_1_0", "alpasim"):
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
    for other in ("nuplan_reactive", "nuplan_nonreactive", "longest6_v1", "town13_val", "town13_1_0", "selfplay", "alpasim"):
        assert not (results[other].parent / ".reported_to_wandb").exists()
        assert f"{other}:" not in result.stdout  # not even looked for
    # several can be named; a later call without names reports what is left
    site["record"].unlink()
    assert run_report(site, arguments=["selfplay", "nuplan_reactive"]).returncode == 0
    assert [line.split()[2] for line in calls(site)] == ["nuplan_reactive", "selfplay"]
    site["record"].unlink()
    assert run_report(site).returncode == 0
    assert [line.split()[2] for line in calls(site)] == ["nuplan_nonreactive", "longest6_v1", "town13_val", "town13_1_0", "alpasim"]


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
    """Only a complete AlpaSim evaluation with our settings is reported: a run of N_SCENES scenes (n_scenes in
    run_info.txt) is left out; one without the corrected steering (alpasim_p441_2...), with another setting changed
    (alpasim_p441_r6_...) or of protocol 405 (alpasim_corrected_..., a run's number until 2026-12-14, and alpasim_2...,
    until 2026-12-08) is not the evaluation's result."""
    subset = add_result(site, "alpasim_p441_corrected_20261122_030000_6829", "results.txt", "scenes 2\nn_scenes 2\n")
    for other, scenes in (("alpasim_p441_20261123_030000_6830", 441), ("alpasim_p441_r6_corrected_20261123_030000_6831", 441),
                          ("alpasim_p441_corrected_headless_20261123_030000_6832", 441),
                          ("alpasim_corrected_20261123_030000_6833", 400), ("alpasim_20261123_030000_6834", 400)):
        add_result(site, other, "results.txt", f"scenes {scenes}\nn_scenes 0\n")
    result = run_report(site, arguments=["alpasim"])
    assert result.returncode == 0, result.stdout + result.stderr
    assert calls(site) == []
    assert f"alpasim: {subset} is a subset of the scenes" in result.stdout


# ---- which result is reported (until 2026-12-14: the folder whose name sorts last, of whatever date and settings)


def test_a_named_folder_is_reported_whatever_else_lies_in_eval(site):
    """Ablations before and after it in date and in name, and an evaluation with the same settings that started later
    (two jobs of one run side by side): the folder a call names is the one that is reported."""
    for other in (
        "carla_town13_val_20261214_090000_16000", f"carla_town13_val_sizemargin0.2_{TOLD_THE_CARLA_CAR}_20261214_100000_16001",
        f"carla_town13_val_{TOLD_THE_CARLA_CAR}_accel6.1_20261214_110000_16002",
        f"carla_town13_val_{TOLD_THE_CARLA_CAR}_goalradius10_20261216_110000_16200",
        f"carla_town13_val_{TOLD_THE_CARLA_CAR}_20261215_120019_16101",
    ):  # fmt: skip
        add_result(site, other, "results.csv", WHOLE_BENCHMARK)
    own = add_result(site, f"carla_town13_val_{TOLD_THE_CARLA_CAR}_20261215_120000_16100", "results.csv", WHOLE_BENCHMARK)
    # by its path, as a job names it
    result = run_report(site, arguments=[f"town13_val={own.parent}"])
    assert result.returncode == 0, result.stdout + result.stderr
    assert len(calls(site)) == 1 and f" town13_val {own} " in calls(site)[0] and "--expected-episode-count 60 " in calls(site)[0]
    assert (own.parent / ".reported_to_wandb").exists()
    # by its name in eval/, by a path through a link, and with another evaluation in the same call
    link = site["outside"] / "linked_run"
    link.symlink_to(site["run_dir"])
    selfplay = add_result(site, "selfplay_cpp_run/20261122-021500", "evaluation_summary.json")
    for folder in (own.parent.name, f"{link}/eval/{own.parent.name}/"):
        site["record"].unlink()
        arguments = ["selfplay=selfplay_cpp_run/20261122-021500", f"town13_val={folder}"]
        assert run_report(site, arguments=arguments, FORCE=1).returncode == 0
        assert [line.split()[3] for line in calls(site)] == [str(own), str(selfplay)]


@pytest.mark.parametrize(
    "named, message",
    [
        # the job's own folder without a result: the older finished one is not taken in its place
        ("town13_val=carla_town13_val_brake7_20261215_120000_16100", "has no finished result"),
        ("town13_val=carla_town13_val_brake7_20261215_999999_99999", "has no finished result"),  # no such folder
        ("town13_val=carla_town13_val_seeds0_brake7_20261214_100000_16001", "is not the whole benchmark"),
        ("longest6_v2=carla_town13_val_brake7_20261214_090000_16000", "is not a result of longest6_v2"),
        ("town13_val=../../another_run/eval/carla_town13_val_brake7_20261214_090000_16000", "is not a result of town13_val"),
        ("town13_val=", "is not a result of town13_val"),
        ("nuplan_nonreactive=nuplan_val14_nonreactive_margin0.2_20261214_100000_16002", "is not a result of nuplan_nonreactive"),
        ("alpasim=alpasim_p441_r6_corrected_20261214_100000_16003", "is not a result of alpasim"),
        ("alpasim=alpasim_corrected_20261214_100000_16006", "is not a result of alpasim"),  # protocol 405's
        ("alpasim=alpasim_p441_corrected_20261214_110000_16004", "is a subset of the scenes"),
        ("selfplay=selfplay_fast_cpp_run/20261214-100000", "is not a result of selfplay"),
    ],
)  # fmt: skip
def test_a_named_folder_that_cannot_be_reported_ends_the_call(site, named, message):
    """Before anything is uploaded or reported, also what else the call names."""
    add_metrics(site)
    add_result(site, "carla_town13_val_brake7_20261214_090000_16000", "results.csv", WHOLE_BENCHMARK)
    (site["run_dir"] / "eval" / "carla_town13_val_brake7_20261215_120000_16100" / "routes").mkdir(parents=True)
    add_result(site, "carla_town13_val_seeds0_brake7_20261214_100000_16001", "results.csv", "seeds 0\nrepetitions 1\n")
    another_run = site["run_dir"].parent / "another_run" / "eval" / "carla_town13_val_brake7_20261214_090000_16000"
    another_run.mkdir(parents=True)
    (another_run / "results.csv").write_text("a result\n")
    (another_run / "run_info.txt").write_text(WHOLE_BENCHMARK)
    add_result(site, "nuplan_val14_nonreactive_margin0.2_20261214_100000_16002", "overview.csv")
    add_result(site, "alpasim_p441_r6_corrected_20261214_100000_16003", "results.txt", "scenes 441\nn_scenes 0\n")
    add_result(site, "alpasim_corrected_20261214_100000_16006", "results.txt", "scenes 400\nn_scenes 0\n")
    add_result(site, "alpasim_p441_corrected_20261214_110000_16004", "results.txt", "scenes 2\nn_scenes 2\n")
    add_result(site, "selfplay_fast_cpp_run/20261214-100000", "evaluation_summary.json")
    add_result(site, "nuplan_val14_20261214_090000_16005", "overview.csv")
    result = run_report(site, arguments=["nuplan_reactive", named])
    assert result.returncode == 1, result.stdout + result.stderr
    assert message in result.stderr
    assert calls(site) == []


def test_an_evaluation_named_twice_is_refused(site):
    add_all_results(site)
    result = run_report(site, arguments=["town13_val", "town13_val=carla_town13_val_20261209_120000_7001"])
    assert result.returncode == 2 and "town13_val is named twice" in result.stderr
    assert calls(site) == []


def test_results_with_different_settings_are_listed_and_the_caller_chooses(site):
    """Which of them is the run's number the script cannot tell: the standard evaluation's name has tags too. Once one of
    them is on wandb the others may stay what they are, ablations, and the call has nothing left to do."""
    names = (
        f"carla_town13_val_{TOLD_THE_CARLA_CAR}_20261214_100000_16001",  # an older one of the same settings as the next
        f"carla_town13_val_{TOLD_THE_CARLA_CAR}_20261215_120000_16100",
        f"carla_town13_val_{TOLD_THE_CARLA_CAR}_accel6.1_20261214_110000_16002",
        "carla_town13_val_20261214_090000_16000",
    )  # fmt: skip
    for name in names:
        add_result(site, name, "results.csv", WHOLE_BENCHMARK)
    nuplan = add_result(site, "nuplan_val14_20261122_002343_6824", "overview.csv")
    result = run_report(site)
    assert result.returncode == 1 and "1 report(s) failed" in result.stderr
    assert "name the one to report, town13_val=<folder>:" in result.stdout
    listed = [line.strip() for line in result.stdout.splitlines() if line.startswith("    carla_")]
    assert listed == sorted(names[1:])  # the newest of each settings
    assert reported_results(site) == ["nuplan_val14_20261122_002343_6824/overview.csv"]  # what is clear is reported
    assert (nuplan.parent / ".reported_to_wandb").exists()

    site["record"].unlink()
    assert run_report(site, arguments=[f"town13_val={names[2]}"]).returncode == 0
    assert reported_results(site) == [f"{names[2]}/results.csv"]
    site["record"].unlink()
    left = run_report(site)
    assert left.returncode == 0, left.stdout + left.stderr
    assert calls(site) == []
    assert f"    {names[2]}  already reported (bern_jaeger-ke-sai/self_play_cpp, " in left.stdout
    # FORCE=1 reports again, but not a result nobody named
    forced = run_report(site, arguments=["town13_val"], FORCE=1)
    assert forced.returncode == 1 and calls(site) == []


@pytest.mark.parametrize(
    "run_info",
    [
        "seeds 0\nrepetitions 1\n",
        "seeds 3 4 5\nrepetitions 1\n",
        "seeds 0\nrepetitions 3\n",  # as many route runs as the benchmark has
        "seeds 0 1 2\nrepetitions 2\n",
        "routes /eval/cosim/longest6_no_scenarios.xml\nseeds 0 1 2\nrepetitions 1\n",  # eval_longest6_v2.sh, SCENARIOS=0
        "scenarios /data/scenarios/no_scenarios.json\nseeds 0 1 2\nrepetitions 1\n",  # eval_longest6_v1.sh, SCENARIOS=0
    ],
)
def test_a_part_of_a_carla_benchmark_is_never_a_runs_number(site, run_info):
    """The benchmark is every route with its scenarios, once for each of the seeds 0, 1 and 2. Until 2026-12-14 the
    count of route runs came from the folder's own seeds, so a one-seed try-out was a complete evaluation."""
    part = add_result(site, "carla_longest6_v2_part_20261215_120000_16100", "results.csv", run_info)
    alone = run_report(site, arguments=["longest6_v2"])
    assert alone.returncode == 0, alone.stdout + alone.stderr
    assert f"longest6_v2: {part} is not the whole benchmark" in alone.stdout
    assert "longest6_v2: no finished result in" in alone.stdout and calls(site) == []
    # beside the whole benchmark's result it leaves no question open
    whole = add_result(site, "carla_longest6_v2_20261214_100000_16000", "results.csv", WHOLE_BENCHMARK)
    both = run_report(site, arguments=["longest6_v2"])
    assert both.returncode == 0, both.stdout + both.stderr
    assert len(calls(site)) == 1 and f" longest6_v2 {whole} " in calls(site)[0]


def test_an_ablation_of_nuplan_is_not_its_result(site):
    """nuPlan's standard evaluations have no tag in their names, reactive and non-reactive."""
    for tagged in ("nuplan_val14_margin0.2_20261215_120000_16100", "nuplan_val14_nonreactive_margin0.2_20261215_120000_16100"):
        add_result(site, tagged, "overview.csv")
    result = run_report(site)
    assert result.returncode == 0 and calls(site) == []
    add_result(site, "nuplan_val14_20261214_100000_16000", "overview.csv")
    add_result(site, "nuplan_val14_nonreactive_20261214_100000_16001", "overview.csv")
    assert run_report(site).returncode == 0
    assert reported_results(site) == [
        "nuplan_val14_20261214_100000_16000/overview.csv", "nuplan_val14_nonreactive_20261214_100000_16001/overview.csv",
    ]  # fmt: skip


# A generic CARLA job as far as the report sees it: its folder, named after JOB_TAG and JOB_STAMP, with its result
# (NO_RESULT=1: a job whose parser failed, which ends with exit code 0 all the same)
CARLA_JOB_STAND_IN = """#!/bin/bash
source scripts/slurm/job_env.sh || exit 1
OUT=$RUN_DIR/eval/carla_town13_val${JOB_TAG:-}_${JOB_STAMP}_$SLURM_JOB_ID
mkdir -p "$OUT"
name_result_folder "$OUT"
printf 'seeds 0 1 2\\nrepetitions 1\\n' > "$OUT/run_info.txt"
[ "${NO_RESULT:-0}" = 1 ] || echo "a result" > "$OUT/results.csv"
echo "Done -> $OUT"
"""


def run_town13_job(site, job_id, stamp, **settings):
    """The site script of Town13 validation as a Slurm job runs it, with the report on and the real report script."""
    (site["root"] / "scripts" / "slurm" / "eval_longest6_v2.sh").write_text(CARLA_JOB_STAND_IN)
    _, working_directory, environment = report_command(
        site, None, [], {"REPORT_TO_WANDB": 1, "SLURM_JOB_ID": job_id, "JOB_STAMP": stamp, **settings}
    )
    command = ["bash", "scripts/kesai/8_eval_town13_val.sh"]
    return subprocess.run(command, cwd=working_directory, env=environment, capture_output=True, text=True)


def test_two_evaluations_of_a_run_each_report_their_own_result(site):
    """k_0161_1000's Town13 jobs of 2026-12-11: 15024 (told 7 m/s^2, so its folder is tagged _brake7) and 15025, which
    started later without the tag. 15025's report found 15024's folder, said "already reported" and ended with 0."""
    first = run_town13_job(site, 15024, "20261211_212634", JOB_TAG="_brake7")
    assert first.returncode == 0, first.stdout + first.stderr
    second = run_town13_job(site, 15025, "20261211_230228")
    assert second.returncode == 0, second.stdout + second.stderr
    assert "already reported" not in second.stdout
    assert reported_results(site) == [
        "carla_town13_val_brake7_20261211_212634_15024/results.csv", "carla_town13_val_20261211_230228_15025/results.csv",
    ]  # fmt: skip


def test_a_job_without_a_result_fails_and_reports_no_other(site):
    earlier = add_result(site, "carla_town13_val_20261211_212634_15024", "results.csv", WHOLE_BENCHMARK)
    result = run_town13_job(site, 15025, "20261211_230228", NO_RESULT=1)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "carla_town13_val_20261211_230228_15025 has no finished result" in result.stderr
    assert calls(site) == [] and not (earlier.parent / ".reported_to_wandb").exists()
