"""scripts/kesai: what the site scripts of this project enforce before a generic job (scripts/slurm) starts.

The rule they serve (CLAUDE.md, eval/README.md "On the cluster"): everything an evaluation writes stays in the
project folder, and what it uses outside of that folder is only read. The tests run the real site scripts in a
stand-in checkout whose generic jobs only report the settings that reached them.

On the cluster the project folder is fixed by scripts/kesai/cluster_env.sh and cannot be set, so the stand-in
checkout is made inside it there (under the repository's build folder) and "outside" is the test's temporary
folder; elsewhere both are in the temporary folder and PROJECT_ROOT names the stand-in project.
"""

import os
import pwd
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest


EVAL_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = EVAL_ROOT.parent
REAL_HOME = pwd.getpwuid(os.getuid()).pw_dir
ON_KESAI = Path("/cephfs/data").is_dir() or REAL_HOME.startswith("/cephfs/")  # as cluster_env.sh decides it
REPORTED_SETTINGS = (
    "RUN_DIR PY CITY_BIN_DIR NUPLAN_EXP_ROOT HOME EXTERNAL_HOME PROJECT_ROOT EVAL_TAG CHALLENGES STAGE_DIR "
    "GIT_CEILING_DIRECTORIES PYTHONDONTWRITEBYTECODE EVAL_OUTPUT_DIR_NAME "
    "ALPASIM_ROOT BINS USDZ_DIR SQSH_DIR FUSE_DIR CONTAINER_RUNTIME PROTOCOL USDZ_LINKS CORRECT_COMMANDS BENCHMARK "
    "PORT_LOCK_DIR WORKERS RESULT_FOLDER_FILE PARSER_PY CARLA_ROOT BENCHMARKING_DIR CARL_WORK_DIR"
)
GENERIC_JOB_STAND_IN = f"""#!/bin/bash
echo "REACHED $(basename "$0")"
for name in {REPORTED_SETTINGS}; do echo "SETTING $name=${{!name-<unset>}}"; done
# the folder of this job's results, as the real jobs name it (name_result_folder, job_env.sh)
[ -z "${{RESULT_FOLDER_FILE:-}}" ] || echo "${{RESULT_FOLDER-$RUN_DIR/eval/results_of_this_job}}" > "$RESULT_FOLDER_FILE"
exit "${{GENERIC_JOB_EXIT_CODE:-0}}"
"""
# The stand-in for scripts/kesai/report_run_evals.sh in the tests of eval_then_report.sh: one line per call.
REPORT_STAND_IN = """#!/bin/bash
echo "$* | RUN_DIR=$RUN_DIR" >> "$REPORT_RECORD"
exit "${REPORT_EXIT_CODE:-0}"
"""
# settings of the shell that runs the tests must not reach the scripts
NOT_INHERITED = set(REPORTED_SETTINGS.split()) | {"PD", "SLURM_SUBMIT_DIR", "COMPLETE_RUN", "CKPT", "SBATCH"}
NOT_INHERITED |= {"CARLA_CACHE_SOURCE", "AFTER_JOB", "EVALUATIONS"}
NOT_INHERITED |= {"REPORT_TO_WANDB", "REPORT_KIND", "GENERIC_JOB_EXIT_CODE", "REPORT_RECORD", "REPORT_EXIT_CODE", "WANDB_REPORT"}
NOT_INHERITED |= {"SELFPLAY_IMPLEMENTATION", "WORKERS_PER_BATCH", "SPC_EVAL"}
NOT_INHERITED |= {"SLURM_MEM_PER_NODE"}  # the tests may run inside a Slurm job
NOT_INHERITED |= {"RESULT_FOLDER_FILE", "RESULT_FOLDER", "SEEDS", "REPETITIONS", "SCENARIOS", "ROUTE_SUBSET"}
NOT_INHERITED -= {"HOME", "PYTHONDONTWRITEBYTECODE"}
SITE_SCRIPTS_WITH_A_RUN = (
    "2_eval_selfplay.sh",
    "3_eval_nuplan_reactive.sh",
    "4_eval_nuplan_nonreactive.sh",
    "5_eval_longest6_v1.sh",
    "6_eval_longest6_v2.sh",
    "7_eval_alpasim.sh",
    "8_eval_town13_val.sh",
    "9_eval_town13_1_0.sh",
)
# The evaluations of a run (scripts/kesai/default_evaluations.sh): no longest6 v1 (user, 2026-11-26), AlpaSim since
# 2026-11-29 (user: "when you run eval suites include alpasim"), the short ones first (inside a training job they run
# one after the other), nuPlan before every other (it copies the job's logs that exist when it ends), and CARLA's
# Town13 validation, the longest, last (user, 2026-12-09: "Make town 13 eval one that is automatically queued at the
# end of training (or executed in parallel)"), on CARLA 0.9.15 and on 1.0 until 1.0 replaces it (user, 2026-12-14).
DEFAULT_EVALUATIONS = (
    "3_eval_nuplan_reactive.sh",
    "4_eval_nuplan_nonreactive.sh",
    "2_eval_selfplay.sh",
    "6_eval_longest6_v2.sh",
    "7_eval_alpasim.sh",
    "8_eval_town13_val.sh",
    "9_eval_town13_1_0.sh",
)
# the name under which each site script's evaluation is reported to wandb (scripts/kesai/report_run_evals.sh)
REPORT_KINDS = {
    "2_eval_selfplay.sh": "selfplay",
    "3_eval_nuplan_reactive.sh": "nuplan_reactive",
    "4_eval_nuplan_nonreactive.sh": "nuplan_nonreactive",
    "5_eval_longest6_v1.sh": "longest6_v1",
    "6_eval_longest6_v2.sh": "longest6_v2",
    "7_eval_alpasim.sh": "alpasim",
    "8_eval_town13_val.sh": "town13_val",
    "9_eval_town13_1_0.sh": "town13_1_0",
}


@pytest.fixture
def site(tmp_path):
    """root: the stand-in checkout; inside: a folder of the project folder for runs; outside: a folder that is not
    in the project folder; project_root_setting: PROJECT_ROOT for the scripts, or None where it is fixed."""
    tmp_path = tmp_path.resolve()
    if ON_KESAI:
        base = REPO_ROOT / "build" / "eval_tests_cache"
        base.mkdir(parents=True, exist_ok=True)
        project_part = Path(tempfile.mkdtemp(prefix="site_scripts_", dir=base)).resolve()
        project_root_setting = None
    else:
        project_part = tmp_path / "project"
        project_root_setting = project_part
    root = project_part / "checkout" / "eval"
    shutil.copytree(EVAL_ROOT / "scripts", root / "scripts")
    for generic_job in (root / "scripts" / "slurm").glob("eval_*.sh"):
        generic_job.write_text(GENERIC_JOB_STAND_IN)
    inside = project_part / "runs"
    inside.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    yield {"root": root, "inside": inside, "outside": outside, "project_root_setting": project_root_setting}
    if ON_KESAI:
        shutil.rmtree(project_part)


def site_environment(site, settings):
    environment = {key: value for key, value in os.environ.items() if key not in NOT_INHERITED}
    # no CARLA cache to copy unless a test names one (the real home may hold one of 31 MB)
    environment["CARLA_CACHE_SOURCE"] = str(site["outside"] / "no_carla_cache")
    if site["project_root_setting"] is not None:
        environment["PROJECT_ROOT"] = str(site["project_root_setting"])
    environment.update({name: str(value) for name, value in settings.items()})
    return environment


def run_site_script(site, script, **settings):
    return subprocess.run(
        ["bash", f"scripts/kesai/{script}"],
        cwd=site["root"],
        env=site_environment(site, settings),
        capture_output=True,
        text=True,
    )


def reported(result):
    """The settings that reached the generic job."""
    assert result.returncode == 0 and "REACHED" in result.stdout, result.stdout + result.stderr
    lines = [line[len("SETTING ") :] for line in result.stdout.splitlines() if line.startswith("SETTING ")]
    return dict(line.split("=", 1) for line in lines)


def make_run(parent, name="a_run"):
    run_dir = parent / name
    run_dir.mkdir(parents=True)
    return run_dir


def own_city_bins(site):
    """City bins that lie in the project folder already, so that a nuPlan script has nothing to copy (without this
    setting it would look for the cluster's shared bins)."""
    bins = site["inside"] / "own_bins"
    bins.mkdir(exist_ok=True)
    (bins / "nuplan__a.bin").write_bytes(b"A")
    return {"CITY_BIN_DIR": bins}


def assert_refused(result, message):
    assert result.returncode != 0, result.stdout + result.stderr
    assert message in result.stderr, result.stdout + result.stderr
    assert "REACHED" not in result.stdout


@pytest.mark.parametrize("script", SITE_SCRIPTS_WITH_A_RUN)
def test_a_run_inside_the_project_folder_reaches_the_job(site, script):
    run_dir = make_run(site["inside"])
    # what the submitting shell could carry: none of it may decide where the job's home and the project folder are
    carried = {"EXTERNAL_HOME": site["outside"], "HOME": site["outside"]}
    settings = reported(run_site_script(site, script, RUN_DIR=run_dir, **carried, **own_city_bins(site)))
    assert settings["RUN_DIR"] == str(run_dir)
    assert settings["EXTERNAL_HOME"] == REAL_HOME
    assert settings["HOME"] == str(site["root"] / "experiments" / "home")
    assert Path(settings["HOME"]).is_dir()
    assert settings["PYTHONDONTWRITEBYTECODE"] == "1"
    assert settings["GIT_CEILING_DIRECTORIES"] == REAL_HOME
    if ON_KESAI:
        assert settings["PROJECT_ROOT"] == f"{REAL_HOME}/self_play_cpp"
    assert not any(site["outside"].iterdir())


@pytest.mark.parametrize("script", SITE_SCRIPTS_WITH_A_RUN)
def test_a_run_outside_the_project_folder_is_refused(site, script):
    result = run_site_script(site, script, RUN_DIR=make_run(site["outside"]), **own_city_bins(site))
    assert_refused(result, "is outside the project folder")


def test_a_link_that_leads_out_of_the_project_folder_is_refused(site):
    link = site["inside"] / "linked_run"
    link.symlink_to(make_run(site["outside"]))
    assert_refused(run_site_script(site, "2_eval_selfplay.sh", RUN_DIR=link), "is outside the project folder")
    # the same folder, named by a path that starts in the project folder
    dotted = site["inside"] / os.path.relpath(site["outside"] / "a_run", site["inside"])
    assert str(dotted).startswith(str(site["inside"])) and dotted.is_dir()
    assert_refused(run_site_script(site, "2_eval_selfplay.sh", RUN_DIR=dotted), "is outside the project folder")


def test_a_run_must_be_named(site):
    result = run_site_script(site, "2_eval_selfplay.sh")
    assert result.returncode != 0 and "set RUN_DIR" in result.stderr


@pytest.mark.skipif(ON_KESAI, reason="the project folder is fixed there")
def test_a_checkout_outside_the_project_folder_is_refused(site):
    result = run_site_script(site, "2_eval_selfplay.sh", RUN_DIR=make_run(site["inside"]), PROJECT_ROOT=site["inside"])
    assert_refused(result, "this checkout")


@pytest.mark.parametrize("folder_name", ["../elsewhere", "eval/again", "/absolute", ".."])
def test_the_results_folder_of_selfplay_is_a_plain_name(site, folder_name):
    result = run_site_script(
        site, "2_eval_selfplay.sh", RUN_DIR=make_run(site["inside"]), EVAL_OUTPUT_DIR_NAME=folder_name
    )
    assert_refused(result, "must be a folder name without a slash")


def test_a_named_results_folder_of_selfplay_reaches_the_job(site):
    result = run_site_script(
        site, "2_eval_selfplay.sh", RUN_DIR=make_run(site["inside"]), EVAL_OUTPUT_DIR_NAME="eval_again"
    )
    assert reported(result)["EVAL_OUTPUT_DIR_NAME"] == "eval_again"


def test_selfplay_runs_the_cpp_evaluation_and_refuses_the_removed_python_one(site):
    run_dir = make_run(site["inside"])
    default = run_site_script(site, "2_eval_selfplay.sh", RUN_DIR=run_dir)
    assert "REACHED eval_selfplay_cpp.sh" in default.stdout, default.stdout + default.stderr
    explicit = run_site_script(site, "2_eval_selfplay.sh", RUN_DIR=run_dir, SELFPLAY_IMPLEMENTATION="cpp")
    assert "REACHED eval_selfplay_cpp.sh" in explicit.stdout, explicit.stdout + explicit.stderr
    assert_refused(
        run_site_script(site, "2_eval_selfplay.sh", RUN_DIR=run_dir, SELFPLAY_IMPLEMENTATION="python"),
        "the Python self-play evaluation was removed",
    )


@pytest.mark.parametrize("setting", ["COMPLETE_RUN", "CKPT"])
def test_longest6_v1_checks_every_place_it_is_told_to_write_to(site, setting):
    """COMPLETE_RUN is a results folder the job completes in place; next to CKPT it writes the .pt file."""
    run_dir = make_run(site["inside"])
    outside_path = site["outside"] / "elsewhere" / "final_model.pt"
    result = run_site_script(site, "5_eval_longest6_v1.sh", RUN_DIR=run_dir, **{setting: outside_path})
    assert_refused(result, f"{setting} {outside_path} is outside the project folder")
    inside_path = run_dir / "models" / "model_000100.pt"
    reported(run_site_script(site, "5_eval_longest6_v1.sh", RUN_DIR=run_dir, **{setting: inside_path}))


@pytest.mark.parametrize(
    "script, environment_name",
    [
        ("3_eval_nuplan_reactive.sh", "carl_nuplan"),
        ("4_eval_nuplan_nonreactive.sh", "carl_nuplan"),
        ("6_eval_longest6_v2.sh", "carl"),
        ("8_eval_town13_val.sh", "carl"),
        ("9_eval_town13_1_0.sh", "carla1"),
    ],
)
def test_the_python_of_the_submitting_shell_is_not_used(site, script, environment_name):
    settings = {"RUN_DIR": make_run(site["inside"]), "PY": "/somewhere/else/bin/python", **own_city_bins(site)}
    result = run_site_script(site, script, **settings)
    assert reported(result)["PY"] == f"{REAL_HOME}/miniconda3/envs/{environment_name}/bin/python"


def test_the_nonreactive_script_is_the_reactive_one_with_the_other_challenge(site):
    run_dir = make_run(site["inside"])
    bins = own_city_bins(site)
    reactive = reported(run_site_script(site, "3_eval_nuplan_reactive.sh", RUN_DIR=run_dir, **bins))
    nonreactive = reported(run_site_script(site, "4_eval_nuplan_nonreactive.sh", RUN_DIR=run_dir, **bins))
    assert reactive.pop("CHALLENGES") == "<unset>"  # the generic job's default: the reactive challenge
    assert nonreactive.pop("CHALLENGES") == "closed_loop_nonreactive_agents_opengigaflow"
    assert reactive == nonreactive
    assert reactive["CITY_BIN_DIR"] == str(bins["CITY_BIN_DIR"])  # bins of the project folder are used where they are
    assert reactive["NUPLAN_EXP_ROOT"] == str(site["root"] / "experiments" / "nuplan_exp")


def test_nuplan_reads_from_the_jobs_memory_on_the_cluster_unless_told_otherwise(site):
    """The generic job copies what the simulations read into STAGE_DIR: on kesai the job's memory disk; the node's
    local SSD (the job's /tmp) and no copies at all can be named."""
    settings = {"RUN_DIR": make_run(site["inside"]), **own_city_bins(site)}
    expected_default = "/dev/shm" if ON_KESAI else ""
    for script in (
        "3_eval_nuplan_reactive.sh",
        "4_eval_nuplan_nonreactive.sh",
        "5_eval_longest6_v1.sh",
        "6_eval_longest6_v2.sh",
        "7_eval_alpasim.sh",
        "8_eval_town13_val.sh",
        "9_eval_town13_1_0.sh",
    ):
        assert reported(run_site_script(site, script, **settings))["STAGE_DIR"] == expected_default
        assert reported(run_site_script(site, script, STAGE_DIR="", **settings))["STAGE_DIR"] == ""
        assert reported(run_site_script(site, script, STAGE_DIR="/tmp", **settings))["STAGE_DIR"] == "/tmp"


@pytest.mark.parametrize("script", ["6_eval_longest6_v2.sh", "8_eval_town13_val.sh"])
def test_the_job_home_starts_with_the_carla_map_cache(site, script):
    """CARLA's clients write the cache's files in place: the workers of a first job must not fill it side by side."""
    run_dir = make_run(site["inside"])
    source = site["outside"] / "carlaCache"
    (source / "0.9.15" / "Carla" / "Maps" / "Nav").mkdir(parents=True)
    (source / "0.9.15" / "Carla" / "Maps" / "Nav" / "Town01.bin").write_bytes(b"navigation mesh")
    source_time = 1_700_000_000_000_000_000
    os.utime(source / "0.9.15" / "Carla" / "Maps" / "Nav" / "Town01.bin", ns=(source_time, source_time))

    result = run_site_script(site, script, RUN_DIR=run_dir, CARLA_CACHE_SOURCE=source)
    job_home = Path(reported(result)["HOME"])
    copied = job_home / "carlaCache" / "0.9.15" / "Carla" / "Maps" / "Nav" / "Town01.bin"
    assert copied.read_bytes() == b"navigation mesh" and copied.stat().st_mtime_ns == source_time
    assert "CARLA map cache copied" in result.stdout
    assert sorted(path.name for path in job_home.iterdir() if "carlaCache" in path.name) == ["carlaCache"]

    # the job home's cache is the jobs' own from then on: a later job neither copies again nor overwrites it
    copied.write_bytes(b"written by a client")
    (source / "0.9.15" / "Carla" / "Maps" / "Nav" / "Town02.bin").write_bytes(b"newer")
    result = run_site_script(site, script, RUN_DIR=run_dir, CARLA_CACHE_SOURCE=source)
    reported(result)
    assert "CARLA map cache copied" not in result.stdout
    assert copied.read_bytes() == b"written by a client" and not (copied.parent / "Town02.bin").exists()


@pytest.mark.parametrize("script", ["6_eval_longest6_v2.sh", "8_eval_town13_val.sh"])
def test_a_job_home_without_a_carla_cache_to_copy_stays_as_it_is(site, script):
    result = run_site_script(site, script, RUN_DIR=make_run(site["inside"]))
    assert not (Path(reported(result)["HOME"]) / "carlaCache").exists()


def sbatch_request(script):
    """The #SBATCH lines of a site script as {option: value} ("--mem=0" and "--mem 0" alike; a flag has value "")."""
    request = {}
    for line in (EVAL_ROOT / "scripts" / "kesai" / script).read_text().splitlines():
        if line.startswith("#SBATCH "):
            option, _, value = line[len("#SBATCH "):].split("#")[0].strip().replace("=", " ", 1).partition(" ")
            request[option] = value.strip()
    return request


def test_longest6_v2_asks_for_the_cpus_and_memory_it_uses_and_no_gpu():
    """As a job of its own longest6 v2 asks for what it uses (user, 2026-12-09: "update the longest6 eval script for
    future runs so that it only requests the ressources that it effectively uses", "*longest6 v2"): no GPU and not the
    whole node, 128 CPUs and 160 GB for its 32 workers (about 66 busy threads and 114 GiB at the peak, jobs 14742 and
    14744), and a time limit that lets Slurm fit it in before a larger job. longest6 v1 keeps its whole 8-GPU node
    (Town13 validation asks for what it uses since 2026-12-11: the next test)."""
    request = sbatch_request("6_eval_longest6_v2.sh")
    assert "--gres" not in request and "--exclusive" not in request
    assert request["--cpus-per-task"] == "128" and request["--mem"] == "160G" and request["--time"] == "2:00:00"
    assert request["--partition"] == "dev" and request["--nodes"] == "1" and request["--ntasks"] == "1"
    request = sbatch_request("5_eval_longest6_v1.sh")
    assert request["--gres"] == "gpu:8" and request["--exclusive"] == "" and request["--mem"] == "0"


@pytest.mark.parametrize("script", ["8_eval_town13_val.sh", "9_eval_town13_1_0.sh"])
def test_town13_asks_for_the_cpus_and_memory_it_uses_and_no_gpu(script):
    """As a job of its own Town13 validation asks for what it uses (user, 2026-12-11: "So update it for future
    training runs to only request the ressources they need"): no GPU and not the whole node, 160 CPUs and 480 GB for
    40 route runs at a time (job 14998 drove all 60 so in 50 min), and 4 hours at most. Town 13 1.0 asks for the same:
    a route run on CARLA 1.0 takes as much."""
    request = sbatch_request(script)
    assert "--gres" not in request and "--exclusive" not in request
    assert request["--cpus-per-task"] == "160" and request["--mem"] == "480G" and request["--time"] == "4:00:00"
    assert request["--partition"] == "dev" and request["--nodes"] == "1" and request["--ntasks"] == "1"


@pytest.mark.parametrize("script", ["8_eval_town13_val.sh", "9_eval_town13_1_0.sh"])
@pytest.mark.parametrize(
    "settings, workers",
    [
        ({"SLURM_MEM_PER_NODE": 491520}, "40"),  # --mem=480G, the site script's own request
        ({"SLURM_MEM_PER_NODE": 36864}, "3"),  # --mem=36G, as job 15015 ran with WORKERS=3
        ({"SLURM_MEM_PER_NODE": 959271}, "64"),  # a whole node's memory: a worker per route run
        ({"SLURM_MEM_PER_NODE": 8000}, "1"),  # less than one route run's: one at a time
        ({"SLURM_MEM_PER_NODE": 0}, "<unset>"),  # nothing to go by: the generic job's default
        ({}, "<unset>"),  # not under Slurm
        ({"SLURM_MEM_PER_NODE": 491520, "WORKERS": 7}, "7"),  # the caller's WORKERS wins
    ],
)
def test_town13_runs_one_route_run_per_12_gb_of_the_job(site, script, settings, workers):
    """How many route runs go at once follows the job's memory, about 12 GB each (job 14998: 40 in 480 GB), so a
    job given less memory than the site script asks for does not run out of it, and a whole node runs all 60."""
    result = run_site_script(site, script, RUN_DIR=make_run(site["inside"]), **settings)
    assert reported(result)["WORKERS"] == workers


@pytest.mark.parametrize("script", ["6_eval_longest6_v2.sh", "8_eval_town13_val.sh", "9_eval_town13_1_0.sh"])
def test_the_port_locks_of_the_carla_jobs_lie_in_one_folder_of_the_project(site, script):
    """The CARLA jobs of a node hold their port ranges by lock files (claim_port_base). On kesai every job has a
    /dev/shm and /tmp of its own, where two jobs would not see each other's lock (jobs 14747 and 14748 both took
    12000), so the site scripts name one folder of the project, whatever the environment says."""
    settings = reported(run_site_script(site, script, RUN_DIR=make_run(site["inside"]), PORT_LOCK_DIR="/dev/shm"))
    assert settings["PORT_LOCK_DIR"] == f"{settings['PROJECT_ROOT']}/experiments/scratch/carla_port_locks"


def test_town13_val_is_the_longest6_v2_job_with_the_town13_validation_benchmark(site):
    """8_eval_town13_val.sh drives the generic job of longest6 v2 with BENCHMARK=town13_val; 6_eval_longest6_v2.sh
    leaves BENCHMARK to the generic job's default (longest6)."""
    run_dir = make_run(site["inside"])
    town13_val = run_site_script(site, "8_eval_town13_val.sh", RUN_DIR=run_dir)
    assert "REACHED eval_longest6_v2.sh" in town13_val.stdout, town13_val.stdout + town13_val.stderr
    assert reported(town13_val)["BENCHMARK"] == "town13_val"
    assert reported(run_site_script(site, "6_eval_longest6_v2.sh", RUN_DIR=run_dir))["BENCHMARK"] == "<unset>"


def test_town13_1_0_is_the_same_job_with_carla_1_0_and_the_benchmarking_checkout(site):
    """9_eval_town13_1_0.sh drives the same generic job with BENCHMARK=town13_1_0. What it uses lies in the real home,
    whatever the submitting shell says of HOME: CARLA 1.0, the benchmarking repository, the environment carla1, and
    CaRL with its own environment for the result parser. The other settings are those of 8_eval_town13_val.sh."""
    run_dir = make_run(site["inside"])
    shell = {"HOME": site["outside"], "PARSER_PY": "/somewhere/else/bin/python"}
    result = run_site_script(site, "9_eval_town13_1_0.sh", RUN_DIR=run_dir, **shell)
    assert "REACHED eval_longest6_v2.sh" in result.stdout, result.stdout + result.stderr
    town13_1_0 = reported(result)
    town13_val = reported(run_site_script(site, "8_eval_town13_val.sh", RUN_DIR=run_dir, HOME=site["outside"]))
    for name, value, of_town13_val in (
        ("BENCHMARK", "town13_1_0", "town13_val"),
        ("PY", f"{REAL_HOME}/miniconda3/envs/carla1/bin/python", f"{REAL_HOME}/miniconda3/envs/carl/bin/python"),
        ("PARSER_PY", f"{REAL_HOME}/miniconda3/envs/carl/bin/python", "<unset>"),
        ("CARLA_ROOT", f"{REAL_HOME}/CARLA_1.0", f"{REAL_HOME}/CARLA_0.9.15"),
        ("BENCHMARKING_DIR", f"{REAL_HOME}/benchmarking", "<unset>"),
    ):
        assert town13_1_0.pop(name) == value and town13_val.pop(name) == of_town13_val, name
    assert town13_1_0["CARL_WORK_DIR"] == f"{REAL_HOME}/CaRL/CARLA"
    assert town13_1_0 == town13_val


def test_alpasim_reads_alpasim_the_scenes_and_the_tools_where_they_are(site):
    """AlpaSim's checkout and the fuse tools come from the real home, the images from shared data, and the scenes of
    protocol 441, the default since 2026-12-15, from the project folder's copy: its bins (built with stop marks) and its
    scenes (links into shared data, which every container on our cluster mounts). The generic job only reads them
    (alpasim-training is no longer used); enroot containers by default."""
    settings = reported(run_site_script(site, "7_eval_alpasim.sh", RUN_DIR=make_run(site["inside"]),
                                        EXTERNAL_HOME=site["outside"], HOME=site["outside"]))
    assert settings["ALPASIM_ROOT"] == f"{REAL_HOME}/alpasim"
    assert settings["FUSE_DIR"] == f"{REAL_HOME}/.cache/alpasim-fuse-tools"
    project = settings["PROJECT_ROOT"]
    assert settings["PROTOCOL"] == "441" and settings["USDZ_LINKS"] == "mounted"
    assert settings["BINS"] == f"{project}/experiments/alpasim_eval441/bins"
    assert settings["USDZ_DIR"] == f"{project}/experiments/alpasim_eval441/usdz"
    shared = "/cephfs/data" if ON_KESAI else ""
    assert settings["SQSH_DIR"] == f"{shared}/nurec/sqsh"
    assert settings["CONTAINER_RUNTIME"] == "enroot"
    assert not any(site["outside"].iterdir())


def test_alpasims_protocol_405_reads_its_scenes_from_shared_data(site):
    """The evaluation until 2026-12-14: its bins and its scenes in shared data, and the generic job's default for links
    (the scenes must be real files). Named places win over either protocol's."""
    run_dir = make_run(site["inside"])
    settings = reported(run_site_script(site, "7_eval_alpasim.sh", RUN_DIR=run_dir, PROTOCOL=405))
    shared = "/cephfs/data" if ON_KESAI else ""
    assert settings["PROTOCOL"] == "405" and settings["USDZ_LINKS"] == "<unset>"
    assert settings["BINS"] == f"{shared}/nurec/bins/eval405_130kmh_ndshoulders"
    assert settings["USDZ_DIR"] == f"{shared}/nurec/usdz"
    assert settings["SQSH_DIR"] == f"{shared}/nurec/sqsh" and settings["ALPASIM_ROOT"] == f"{REAL_HOME}/alpasim"
    for protocol in (405, 441):
        named = reported(run_site_script(site, "7_eval_alpasim.sh", RUN_DIR=run_dir, PROTOCOL=protocol,
                                         BINS="/some/bins", USDZ_DIR="/some/usdz", USDZ_LINKS="refuse"))
        assert (named["BINS"], named["USDZ_DIR"], named["USDZ_LINKS"]) == ("/some/bins", "/some/usdz", "refuse"), protocol


def test_our_alpasim_evaluation_corrects_the_steering(site):
    """On in our evaluations of either protocol (user, 2026-12-08), off by default in the generic job; off by name for
    the evaluation the released weights' protocol-441 numbers come from. A named value wins."""
    run_dir = make_run(site["inside"])
    for settings, expected in (({}, "1"), ({"PROTOCOL": 441}, "1"), ({"PROTOCOL": 405}, "1"), ({"CORRECT_COMMANDS": 0}, "0"),
                               ({"PROTOCOL": 405, "CORRECT_COMMANDS": 0}, "0")):
        result = run_site_script(site, "7_eval_alpasim.sh", RUN_DIR=run_dir, **settings)
        assert reported(result)["CORRECT_COMMANDS"] == expected, settings


def test_alpasim_reports_only_protocol_441_with_the_corrected_steering_to_wandb(site):
    """A run's AlpaSim number on wandb is protocol 441's with the corrected steering (since 2026-12-15; 405's before): a
    job of another protocol or without the correction that would report is refused before it starts; without the report
    it runs. The default reports (test_a_job_reports_its_own_evaluation_at_its_end_when_asked)."""
    run_dir = make_run(site["inside"])
    record = site["inside"] / "report_record.txt"
    for settings, message in (({"PROTOCOL": 405}, "PROTOCOL=405 CORRECT_COMMANDS=1"),
                              ({"PROTOCOL": 405, "CORRECT_COMMANDS": 0}, "PROTOCOL=405 CORRECT_COMMANDS=0"),
                              ({"CORRECT_COMMANDS": 0}, "PROTOCOL=441 CORRECT_COMMANDS=0")):
        result = run_site_script(site, "7_eval_alpasim.sh", RUN_DIR=run_dir, REPORT_TO_WANDB=1, REPORT_RECORD=record,
                                 **settings)
        assert_refused(result, f"{message} is not what a run's AlpaSim number on wandb means")
        assert not record.exists()
        reported(run_site_script(site, "7_eval_alpasim.sh", RUN_DIR=run_dir, REPORT_TO_WANDB=0, **settings))
        reported(run_site_script(site, "7_eval_alpasim.sh", RUN_DIR=run_dir, **settings))


def test_nuplan_reads_the_city_bins_from_a_copy_inside_the_project(site):
    """The planner writes a file next to a bin whose origin is not cached; the bins lie in shared data."""
    run_dir = make_run(site["inside"])
    source = site["outside"] / "city_bins"
    source.mkdir()
    (source / "nuplan__a.bin").write_bytes(b"A" * 100)
    (source / "nuplan__a.origin.json").write_text('{"origin": [1.0, 2.0]}')
    (source / "nuplan__b.bin").write_bytes(b"B" * 50)
    (source / "failures.jsonl").write_text("")
    bin_time = 1_700_000_000_123_456_789
    os.utime(source / "nuplan__a.bin", ns=(bin_time, bin_time))
    source_names = sorted(path.name for path in source.iterdir())

    settings = reported(run_site_script(site, "3_eval_nuplan_reactive.sh", RUN_DIR=run_dir, CITY_BIN_DIR=source))
    copy = site["root"] / "experiments" / "nuplan_city_bins" / "city_bins"
    assert settings["CITY_BIN_DIR"] == str(copy)
    assert settings["EVAL_TAG"] == "_binscity_bins"  # named after the folder that was given, as before
    assert sorted(path.name for path in copy.iterdir()) == ["nuplan__a.bin", "nuplan__a.origin.json", "nuplan__b.bin"]
    for name in ("nuplan__a.bin", "nuplan__a.origin.json", "nuplan__b.bin"):
        assert (copy / name).read_bytes() == (source / name).read_bytes()
    # size and time are what the planner tells a regenerated bin by
    assert (copy / "nuplan__a.bin").stat().st_mtime_ns == bin_time
    assert sorted(path.name for path in source.iterdir()) == source_names  # nothing was written next to the bins

    # the planner caches an origin in the copy; it stays while its bin stays
    planner_origin = copy / "nuplan__b.origin.json"
    planner_origin.write_text('{"origin": [3.0, 4.0], "source": "32-0"}')
    unchanged_bin_inode = (copy / "nuplan__a.bin").stat().st_ino
    reported(run_site_script(site, "3_eval_nuplan_reactive.sh", RUN_DIR=run_dir, CITY_BIN_DIR=source))
    assert planner_origin.exists()
    assert (copy / "nuplan__a.bin").stat().st_ino == unchanged_bin_inode  # not copied again

    # a regenerated bin replaces its copy and the origin of the old one; a bin that is gone leaves the copy
    (source / "nuplan__b.bin").write_bytes(b"C" * 50)
    (source / "nuplan__a.bin").unlink()
    (source / "nuplan__a.origin.json").unlink()
    reported(run_site_script(site, "3_eval_nuplan_reactive.sh", RUN_DIR=run_dir, CITY_BIN_DIR=source))
    assert sorted(path.name for path in copy.iterdir()) == ["nuplan__b.bin"]
    assert (copy / "nuplan__b.bin").read_bytes() == b"C" * 50


def test_a_bin_folder_without_bins_is_refused(site):
    empty = site["outside"] / "no_bins"
    empty.mkdir()
    result = run_site_script(site, "3_eval_nuplan_reactive.sh", RUN_DIR=make_run(site["inside"]), CITY_BIN_DIR=empty)
    assert_refused(result, "no city bins")


# ---- scripts/kesai/eval_then_report.sh: the report to wandb is the last step of the evaluation job


def put_report_stand_in(site):
    """Replaces the stand-in checkout's report script by one that records its calls. -> the record's path."""
    (site["root"] / "scripts" / "kesai" / "report_run_evals.sh").write_text(REPORT_STAND_IN)
    return site["inside"] / "report_calls.txt"


def report_calls(record):
    return record.read_text().splitlines() if record.exists() else []


def report_call(script, run_dir):
    """The report of a site script's job, as the stand-in records it: its evaluation with the folder the job named."""
    return f"{REPORT_KINDS[script]}={run_dir}/eval/results_of_this_job | RUN_DIR={run_dir}"


@pytest.mark.parametrize("script", SITE_SCRIPTS_WITH_A_RUN)
def test_a_job_reports_its_own_evaluation_at_its_end_when_asked(site, script):
    run_dir = make_run(site["inside"])
    record = put_report_stand_in(site)
    result = run_site_script(
        site, script, RUN_DIR=run_dir, REPORT_TO_WANDB=1, REPORT_RECORD=record, **own_city_bins(site)
    )
    assert result.returncode == 0, result.stdout + result.stderr
    # one report, for this job's evaluation alone (the run's other evaluations report themselves), after the job, and
    # of the folder the job wrote: nothing is looked for in the run's eval/
    assert report_calls(record) == [report_call(script, run_dir)]
    assert result.stdout.index("REACHED") < result.stdout.index(f"reporting {REPORT_KINDS[script]} to wandb")
    # the generic job's own report, which wants the key in the job's environment, stays off
    assert "WANDB_REPORT=1" not in result.stdout
    # the file the folder's name came in is gone
    folder_file = Path(reported(result)["RESULT_FOLDER_FILE"])
    assert folder_file.is_absolute() and not folder_file.exists()


@pytest.mark.parametrize("script", SITE_SCRIPTS_WITH_A_RUN)
@pytest.mark.parametrize("setting", [{}, {"REPORT_TO_WANDB": 0}])
def test_a_job_does_not_report_unless_asked(site, script, setting):
    """A job submitted by hand (a try-out on part of a node, fewer scenarios) leaves the run's wandb page alone."""
    run_dir = make_run(site["inside"])
    record = put_report_stand_in(site)
    result = run_site_script(site, script, RUN_DIR=run_dir, REPORT_RECORD=record, RESULT_FOLDER_FILE=site["inside"] / "not_ours",
                             **setting, **own_city_bins(site))
    assert reported(result)["RESULT_FOLDER_FILE"] == "<unset>"  # nothing asks the job for its folder, whatever the shell had
    assert report_calls(record) == []


@pytest.mark.parametrize("script", SITE_SCRIPTS_WITH_A_RUN)
def test_a_failed_evaluation_is_not_reported_and_fails_the_job(site, script):
    run_dir = make_run(site["inside"])
    record = put_report_stand_in(site)
    result = run_site_script(
        site, script, RUN_DIR=run_dir, REPORT_TO_WANDB=1, REPORT_RECORD=record, GENERIC_JOB_EXIT_CODE=3,
        **own_city_bins(site),
    )  # fmt: skip
    assert result.returncode == 3 and "REACHED" in result.stdout, result.stdout + result.stderr
    assert "nothing is reported to wandb" in result.stdout
    assert report_calls(record) == []
    # and without the report switched on the job's exit code is the evaluation's as well
    plain = run_site_script(site, script, RUN_DIR=run_dir, GENERIC_JOB_EXIT_CODE=4, **own_city_bins(site))
    assert plain.returncode == 4


def test_a_report_that_fails_fails_the_job_whose_evaluation_went_through(site):
    run_dir = make_run(site["inside"])
    record = put_report_stand_in(site)
    result = run_site_script(
        site, "2_eval_selfplay.sh", RUN_DIR=run_dir, REPORT_TO_WANDB=1, REPORT_RECORD=record, REPORT_EXIT_CODE=5
    )
    assert result.returncode == 5 and "REACHED" in result.stdout, result.stdout + result.stderr
    assert report_calls(record) == [report_call("2_eval_selfplay.sh", run_dir)]
    assert "the report ended with exit code 5" in result.stdout


def test_an_evaluation_that_names_no_result_folder_is_not_reported_and_fails_the_job(site):
    """Nothing is looked for in its place: that would report another evaluation's result as this one's."""
    run_dir = make_run(site["inside"])
    record = put_report_stand_in(site)
    result = run_site_script(
        site, "8_eval_town13_val.sh", RUN_DIR=run_dir, REPORT_TO_WANDB=1, REPORT_RECORD=record, RESULT_FOLDER=""
    )
    assert result.returncode == 1 and "REACHED" in result.stdout, result.stdout + result.stderr
    assert "eval_longest6_v2.sh named no result folder" in result.stderr
    assert report_calls(record) == []


@pytest.mark.parametrize("script", ["5_eval_longest6_v1.sh", "6_eval_longest6_v2.sh", "8_eval_town13_val.sh", "9_eval_town13_1_0.sh"])
def test_a_carla_job_of_a_part_of_the_benchmark_cannot_report(site, script):
    """A run's CARLA number on wandb is the whole benchmark's: a job with other seeds, more repetitions, without the
    scenarios or with some of the routes that would report is refused before it starts (a one-seed try-out's result
    passed the report's own check until 2026-12-14); without the report it runs."""
    run_dir = make_run(site["inside"])
    record = put_report_stand_in(site)
    for settings in ({"SEEDS": "0"}, {"SEEDS": "3 4 5"}, {"SEEDS": ""}, {"REPETITIONS": 3}, {"SCENARIOS": 0}, {"ROUTE_SUBSET": "0 5"}):
        result = run_site_script(site, script, RUN_DIR=run_dir, REPORT_TO_WANDB=1, REPORT_RECORD=record, **settings)
        assert_refused(result, f"is not what a run's {REPORT_KINDS[script]} number on wandb means")
        reported(run_site_script(site, script, RUN_DIR=run_dir, REPORT_RECORD=record, **settings))
    assert report_calls(record) == []


@pytest.mark.parametrize("script", ["5_eval_longest6_v1.sh", "6_eval_longest6_v2.sh", "8_eval_town13_val.sh", "9_eval_town13_1_0.sh"])
def test_a_carla_job_with_other_settings_of_the_car_or_the_harness_can_report(site, script):
    """What the policy is told of its car is the caller's choice: k_0162_1000's numbers on wandb are, as planned, those of
    its jobs told 6.1 m/s^2 of acceleration (15031 and 15032)."""
    run_dir = make_run(site["inside"])
    record = put_report_stand_in(site)
    reported(run_site_script(
        site, script, RUN_DIR=run_dir, REPORT_TO_WANDB=1, REPORT_RECORD=record, COSIM_ACCEL_LIMIT_MPS2=6.1,
        SEEDS="0 1 2", REPETITIONS=1, SCENARIOS=1, ROUTE_SUBSET="",
    ))  # fmt: skip
    assert report_calls(record) == [report_call(script, run_dir)]


def test_the_step_refuses_to_report_an_evaluation_without_a_name(site):
    """A site script that forgot REPORT_KIND would report nothing; it is told before the evaluation starts."""
    record = put_report_stand_in(site)
    environment = site_environment(site, {"REPORT_TO_WANDB": 1, "REPORT_RECORD": record})
    command = ["bash", "scripts/kesai/eval_then_report.sh", "scripts/slurm/eval_selfplay_cpp.sh"]
    result = subprocess.run(command, cwd=site["root"], env=environment, capture_output=True, text=True)
    assert result.returncode != 0 and "REPORT_KIND must name the evaluation" in result.stderr
    assert "REACHED" not in result.stdout and report_calls(record) == []


# ---- scripts/kesai/submit_eval.sh


def run_submit(site, working_directory, arguments, **settings):
    """With a stand-in for sbatch that reports where and how it was called (never the real one: SBATCH names it)."""
    stand_in = site["outside"] / "sbatch_stand_in.sh"
    stand_in.write_text('#!/bin/bash\necho "SUBMITTED in $PWD: $*"\n')
    stand_in.chmod(0o755)
    environment = site_environment(site, {"SBATCH": stand_in, **settings})
    command = ["bash", str(site["root"] / "scripts" / "kesai" / "submit_eval.sh"), *arguments]
    return subprocess.run(command, cwd=working_directory, env=environment, capture_output=True, text=True)


def test_the_submit_script_submits_from_the_checkout_root(site):
    run_dir = make_run(site["inside"])
    result = run_submit(site, site["outside"], ["2_eval_selfplay.sh", "-w", "some-node", "-p", "low"], RUN_DIR=run_dir)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip() == f"SUBMITTED in {site['root']}: -w some-node -p low scripts/kesai/2_eval_selfplay.sh"
    assert (site["root"] / "experiments" / "logs").is_dir()  # the job's #SBATCH --output folder
    assert [path.name for path in site["outside"].iterdir()] == ["sbatch_stand_in.sh"]  # nothing where it was called


def test_the_submit_script_refuses_what_the_job_would_refuse_later(site):
    run_dir = make_run(site["inside"])
    relative = run_submit(site, site["inside"], ["2_eval_selfplay.sh"], RUN_DIR="a_run")
    assert relative.returncode != 0 and "absolute path" in relative.stderr and "SUBMITTED" not in relative.stdout
    missing = run_submit(site, site["outside"], ["2_eval_selfplay.sh"], RUN_DIR=site["inside"] / "no_such_run")
    assert missing.returncode != 0 and "is not a directory" in missing.stderr and "SUBMITTED" not in missing.stdout
    unknown = run_submit(site, site["outside"], ["9_eval_something.sh"], RUN_DIR=run_dir)
    assert unknown.returncode != 0 and "no scripts/kesai/9_eval_something.sh" in unknown.stderr
    assert "SUBMITTED" not in unknown.stdout
    without_script = run_submit(site, site["outside"], [], RUN_DIR=run_dir)
    assert without_script.returncode != 0 and "usage" in without_script.stderr


# ---- scripts/kesai/submit_run_evals.sh


def run_submit_run_evals(site, arguments, failing_call=0, **settings):
    """With a stand-in for sbatch that hands out job ids 101, 102, ... like `sbatch --parsable` and records its
    calls and the REPORT_TO_WANDB it was started with (sbatch hands its environment to the job); its call number
    failing_call fails. -> (result, the calls' arguments, the calls' REPORT_TO_WANDB)."""
    stand_in = site["outside"] / "sbatch_stand_in.sh"
    calls_path = site["outside"] / "sbatch_calls.txt"
    report_settings_path = site["outside"] / "sbatch_report_settings.txt"
    calls_path.write_text("")
    report_settings_path.write_text("")
    stand_in.write_text(
        "#!/bin/bash\n"
        f'echo "$*" >> "{calls_path}"\n'
        f'echo "${{REPORT_TO_WANDB-<unset>}}" >> "{report_settings_path}"\n'
        f'call=$(wc -l < "{calls_path}")\n'
        f'[ "$call" = "{failing_call}" ] && {{ echo "sbatch: error: stand-in failure" >&2; exit 1; }}\n'
        'echo "$((100 + call));cluster"\n'
    )
    stand_in.chmod(0o755)
    environment = site_environment(site, {"SBATCH": stand_in, **settings})
    command = ["bash", str(site["root"] / "scripts" / "kesai" / "submit_run_evals.sh"), *arguments]
    result = subprocess.run(command, cwd=site["outside"], env=environment, capture_output=True, text=True)
    return result, calls_path.read_text().splitlines(), report_settings_path.read_text().splitlines()


def test_the_evaluations_of_a_run_are_submitted_all_at_once(site):
    """In parallel (user, 2026-11-23): each waits for the training alone, none for another evaluation, and no node
    is named, so they spread over the free nodes. longest6 v1 only when it is named (user, 2026-11-26); AlpaSim
    since 2026-11-29 (user: "when you run eval suites include alpasim"), Town13 validation since 2026-12-09."""
    run_dir = make_run(site["inside"])
    result, calls, report_settings = run_submit_run_evals(site, [], RUN_DIR=run_dir, AFTER_JOB="77")
    assert result.returncode == 0, result.stdout + result.stderr
    assert calls == [f"--parsable --dependency=afterok:77 scripts/kesai/{script}" for script in DEFAULT_EVALUATIONS]
    assert result.stdout.splitlines() == [
        f"{script}: job {101 + index}, starts afterok:77" for index, script in enumerate(DEFAULT_EVALUATIONS)
    ]
    # every job reports its own result to wandb at its end: there is no report job
    assert report_settings == ["1"] * len(DEFAULT_EVALUATIONS)


def test_the_evaluations_of_a_finished_run_start_at_once(site):
    run_dir = make_run(site["inside"])
    chosen = "2_eval_selfplay.sh 5_eval_longest6_v1.sh"  # longest6 v1 runs when it is named
    result, calls, report_settings = run_submit_run_evals(
        site, ["-w", "some-node", "-p", "low"], RUN_DIR=run_dir, EVALUATIONS=chosen, REPORT_TO_WANDB=0
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert calls == [  # the sbatch options reach every job; nothing is waited for
        "--parsable -w some-node -p low scripts/kesai/2_eval_selfplay.sh",
        "--parsable -w some-node -p low scripts/kesai/5_eval_longest6_v1.sh",
    ]
    assert result.stdout.splitlines() == ["2_eval_selfplay.sh: job 101", "5_eval_longest6_v1.sh: job 102"]
    assert report_settings == ["0", "0"]  # the report can be switched off for all of them


def test_a_failed_submission_ends_the_submitting(site):
    run_dir = make_run(site["inside"])
    result, calls, _ = run_submit_run_evals(site, ["-w", "some-node"], failing_call=2, RUN_DIR=run_dir)
    assert result.returncode != 0 and "submitting 4_eval_nuplan_nonreactive.sh failed" in result.stderr
    assert len(calls) == 2  # nothing was submitted after the failure
    assert result.stdout.splitlines() == ["3_eval_nuplan_reactive.sh: job 101"]
    without_run, calls, _ = run_submit_run_evals(site, ["-w", "some-node"])
    assert without_run.returncode != 0 and calls == []


# ---- scripts/kesai/run_evals_in_job.sh: the evaluations inside the training job (user, 2026-12-06)

# a generic job that also shows what a job of its own would see differently from the training job
GENERIC_JOB_SHOWING_THE_JOB = GENERIC_JOB_STAND_IN.replace(
    'exit "${GENERIC_JOB_EXIT_CODE:-0}"',
    'echo "JOB PD=$PD SLURM_NTASKS=$SLURM_NTASKS SLURM_NPROCS=$SLURM_NPROCS SLURM_TASKS_PER_NODE=$SLURM_TASKS_PER_NODE'
    ' SLURM_CPUS_PER_TASK=$SLURM_CPUS_PER_TASK SLURM_NTASKS_PER_NODE=${SLURM_NTASKS_PER_NODE-<unset>}"\n'
    'exit "${GENERIC_JOB_EXIT_CODE:-0}"',
)


def run_evals_in_job(site, **settings):
    """As tools/cluster_train.sbatch calls it at the end of an 8-GPU training: from the repository's root (here a
    folder outside eval/, also the job's SLURM_SUBMIT_DIR), in job 4242 of eight ranks with 60 CPUs each.
    -> (result, the report calls)."""
    record = put_report_stand_in(site)
    training_job = {
        "SLURM_SUBMIT_DIR": site["outside"], "SLURM_JOB_ID": 4242, "SLURM_NTASKS": 8, "SLURM_NPROCS": 8,
        "SLURM_TASKS_PER_NODE": 8, "SLURM_NTASKS_PER_NODE": 8, "SLURM_CPUS_PER_TASK": 60, "SLURM_CPUS_ON_NODE": 480,
    }  # fmt: skip
    environment = site_environment(site, {**training_job, "REPORT_RECORD": record, **settings})
    command = ["bash", str(site["root"] / "scripts" / "kesai" / "run_evals_in_job.sh")]
    result = subprocess.run(command, cwd=site["outside"], env=environment, capture_output=True, text=True)
    return result, report_calls(record)


def job_log(site, script, ending=".out"):
    return (site["root"] / "experiments" / "logs" / f"{script[: -len('.sh')]}_4242{ending}").read_text()


def test_a_training_job_runs_the_evaluations_of_its_run_one_after_the_other(site):
    run_dir = make_run(site["inside"])
    for generic_job in (site["root"] / "scripts" / "slurm").glob("eval_*.sh"):
        generic_job.write_text(GENERIC_JOB_SHOWING_THE_JOB)
    result, reports = run_evals_in_job(site, RUN_DIR=run_dir, **own_city_bins(site))
    assert result.returncode == 0, result.stdout + result.stderr
    # every evaluation of the default list, in its order, each reporting its own result at its end
    assert reports == [report_call(script, run_dir) for script in DEFAULT_EVALUATIONS]
    started = [line.split()[3].rstrip(",") for line in result.stdout.splitlines() if ", log " in line]
    assert started == list(DEFAULT_EVALUATIONS)
    for script in DEFAULT_EVALUATIONS:
        log = job_log(site, script)
        assert "REACHED eval_" in log and f"SETTING RUN_DIR={run_dir}" in log
        # what a job of its own would see: eval/ as the checkout, one task with every CPU of the node
        assert (
            f"JOB PD={site['root']} SLURM_NTASKS=1 SLURM_NPROCS=1 SLURM_TASKS_PER_NODE=1 SLURM_CPUS_PER_TASK=480"
            " SLURM_NTASKS_PER_NODE=<unset>"
        ) in log, log
        assert f"reporting {REPORT_KINDS[script]} to wandb" in log
    # nothing written where it was called from, a log of each evaluation in eval/'s experiments/logs
    assert sorted(path.name for path in site["outside"].iterdir()) == []
    assert "ended with exit code 0" in result.stdout


def test_the_evaluations_after_a_failed_one_still_run_and_the_job_fails(site):
    run_dir = make_run(site["inside"])
    (site["root"] / "scripts" / "slurm" / "eval_selfplay_cpp.sh").write_text("#!/bin/bash\necho broken >&2\nexit 3\n")
    result, reports = run_evals_in_job(site, RUN_DIR=run_dir, **own_city_bins(site))
    assert result.returncode == 1
    assert "failed: 2_eval_selfplay.sh" in result.stderr
    assert "2_eval_selfplay.sh ended with exit code 3" in result.stdout
    # the failed evaluation reports nothing, the ones before and after it report theirs
    assert reports == [report_call(script, run_dir) for script in DEFAULT_EVALUATIONS if script != "2_eval_selfplay.sh"]
    assert "broken" in job_log(site, "2_eval_selfplay.sh", ".err")


def test_evaluations_named_replace_the_list_and_the_report_can_be_switched_off(site):
    run_dir = make_run(site["inside"])
    chosen = "2_eval_selfplay.sh 5_eval_longest6_v1.sh"
    result, reports = run_evals_in_job(site, RUN_DIR=run_dir, EVALUATIONS=chosen, REPORT_TO_WANDB=0)
    assert result.returncode == 0, result.stdout + result.stderr
    started = [line.split()[3].rstrip(",") for line in result.stdout.splitlines() if ", log " in line]
    assert started == chosen.split() and reports == []
    assert "REACHED eval_longest6_v1.sh" in job_log(site, "5_eval_longest6_v1.sh")


def test_the_runner_refuses_before_it_runs_anything(site):
    run_dir = make_run(site["inside"])
    relative, reports = run_evals_in_job(site, RUN_DIR="a_run")
    assert relative.returncode != 0 and "absolute path" in relative.stderr and reports == []
    missing, reports = run_evals_in_job(site, RUN_DIR=site["inside"] / "no_such_run")
    assert missing.returncode != 0 and "is not a directory" in missing.stderr and reports == []
    unknown, reports = run_evals_in_job(site, RUN_DIR=run_dir, EVALUATIONS="2_eval_selfplay.sh 9_eval_something.sh")
    assert unknown.returncode != 0 and "no scripts/kesai/9_eval_something.sh" in unknown.stderr
    assert reports == [] and ", log " not in unknown.stdout  # not even the evaluation named before it
