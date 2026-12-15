"""scripts/slurm/eval_alpasim.sh: AlpaSim's evaluation by AlpaSim's own wizard and this repository's spc_alpasim.

The job runs for real in a stand-in checkout, with stand-ins for AlpaSim's interpreter (for `-m alpasim_wizard` it
records its arguments, working folder and environment, writes generated-runtime-server.yaml and serves a port until
told to shut down; anything else runs in this Python), for spc_alpasim (it records its calls, selects two scenes,
writes the camera group and, for `evaluate`, the evaluation's files, then shuts the stand-in runtime down) and for
nvidia-smi, srun (pyxis), enroot and Slurm's tools. What is checked: the wizard gets the reference's settings and
this repository's (Hydra output, scene cache, no file discovery, read-only mounts of AlpaSim's source and the scenes,
the run's folder as its log folder), runs from AlpaSim's checkout without venv variables and without bytecode;
spc_alpasim gets the runtime's port and the evaluation's settings; nothing outside the run changes (AlpaSim's
checkout, the bins, scenes and images); a missing image, scenes given as links, FUSE tools that the wizard would
download again, a wizard that dies before its runtime is up and an unknown container runtime stop the job before
spc_alpasim evaluates. The two protocols: 441 (the default since 2026-12-15: every scene of its list, the route teacher
with AlpaSim's route from 40 m ahead, a folder tagged _p441, which with the corrected steering is the one a run's wandb
number is read from) and 405 (the default until then: the checked scenes of its list, the teacher with goals every 5 s,
an untagged result folder), the tags of settings that differ from the protocol's, and scenes given as links where the
site mounts their targets (USDZ_LINKS=mounted). And
scripts/eval/alpasim_fuse_tools_ready.py, the job's fuse check, with the wizard's own code where an AlpaSim checkout
is at hand, and scripts/eval/alpasim_port_window.py, the job's ports, against a port held on another address (job
13016).
"""

import os
import shutil
import socket
import stat
import subprocess
import sys
from pathlib import Path

import pytest

EVAL_ROOT = Path(__file__).resolve().parents[2]
SCENES = ("clipgt-00000000-1111-2222-3333-444444444444", "clipgt-55555555-6666-7777-8888-999999999999")
PROTOCOL_LISTS = {"405": "alpasim_eval_405.txt", "441": "alpasim_eval_441.txt"}
ROUTE_OFFSET = "runtime.simulation_config.route_start_offset_m=40.0"  # the route teacher's: AlpaSim's route from 40 m on
NOT_INHERITED = {"PD", "SLURM_SUBMIT_DIR", "SLURM_CPUS_PER_TASK", "SLURM_JOB_ID", "RUN_DIR", "ALPASIM_ROOT", "BINS",
                 "USDZ_DIR", "USDZ_LINKS", "SQSH_DIR", "FUSE_DIR", "CONTAINER_RUNTIME", "PROTOCOL", "SCENE_LIST",
                 "SCENE_CHECKS", "N_SCENES", "TOPOLOGY", "GOAL_MODE", "GOAL_RADIUS_M", "VRU_SIZE_PAD_M",
                 "PARTNER_SPLIT_LENGTH_M", "CORRECT_COMMANDS", "OBS_REPLAY", "RENDERER", "CAM_W", "CAM_H", "STAGE_DIR",
                 "SIM_TIMEOUT_S", "ALPASIM_LOG_LEVEL", "PROMETHEUS", "KEEP_ROLLOUT_LOGS", "SPC_ALPASIM", "SPC_COSIM_PAGES",
                 "VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT", "JOB_ENV_PRINTED_FOR", "RESULT_FOLDER_FILE"}

# AlpaSim's interpreter: the wizard serves a stand-in runtime; everything else (the tidy) runs in this Python
ALPASIM_PYTHON = f"""#!/bin/bash
if [ "$1" = "-B" ] && [ "$2" = "-m" ] && [ "$3" = "alpasim_wizard" ]; then
    shift 3
    printf '%s\\n' "$@" > "$WIZARD_RECORD"
    {{ echo "CWD $PWD"; echo "PYTHONDONTWRITEBYTECODE=${{PYTHONDONTWRITEBYTECODE:-}}"; echo "VIRTUAL_ENV=${{VIRTUAL_ENV:-<unset>}}"; }} > "$WIZARD_RECORD.env"
    [ "${{WIZARD_DIES:-0}}" = 1 ] && {{ echo "wizard: stand-in failure"; exit 3; }}
    log_dir=$(printf '%s\\n' "$@" | sed -n 's/^wizard.log_dir=//p')
    exec {sys.executable} -c '
import socket, sys
from pathlib import Path
server = socket.socket()
server.bind(("127.0.0.1", 0))
server.listen(8)
Path(sys.argv[1], "generated-runtime-server.yaml").write_text("host: localhost\\nport: %d\\n" % server.getsockname()[1])
while True:
    connection, _ = server.accept()
    if connection.recv(64).startswith(b"shutdown"):
        break
' "$log_dir"
fi
case "${2:-}" in
    *alpasim_page_data.py) echo "PAGE_DATA $3" >> "$PROGRAM_RECORD"; exit 0 ;;
    *alpasim_fuse_tools_ready.py) echo "FUSE_CHECK $3" >> "$PROGRAM_RECORD"; [ -e "$3/.fuse-tools-manifest.json" ]; exit $? ;;
    *alpasim_port_window.py) [ "${{NO_FREE_PORTS:-0}}" = 1 ] && {{ echo "stand-in: every window has a port in use" >&2; exit 1; }} ;;
esac
exec {sys.executable} "$@"
"""

SPC_ALPASIM = """#!/bin/bash
echo "SPC_ALPASIM $*" >> "$PROGRAM_RECORD"
value() { local name=$1; shift; while [ $# -gt 0 ]; do [ "$1" = "--$name" ] && { echo "$2"; return; }; shift; done; }
case "$1" in
    select) echo "2 of 2 converted scenes passed the conversion checks" >&2; printf '%s\\n' """ + " ".join(SCENES) + """ ;;
    cameras) mkdir -p "$(dirname "$(value out "$@")")" && echo "# cameras" > "$(value out "$@")" ;;
    evaluate)
        run=$(value run-dir "$@"); runtime=$(value runtime "$@"); wiz=$(value wizard-dir "$@")
        echo "complete: true" > "$run/evaluation.yaml"
        mkdir -p "$wiz/aggregate" && echo '{"rollouts": [], "metrics_results": []}' > "$wiz/aggregate/results-summary.json"
        replays=$(value obs-replay-dir "$@")
        [ -n "$replays" ] && mkdir -p "$replays" && echo replay > "$replays/clipgt-00000000-1111-2222-3333-444444444444.replay.zlib"
        printf 'official_score 0.5000  scenes 2  failed 0\\n' > "$(value results "$@")"
        [ "$(value shut-down-runtime "$@")" = 1 ] && echo shutdown > "/dev/tcp/${runtime%:*}/${runtime##*:}"
        exit "${EVALUATE_EXIT_CODE:-0}"
        ;;
esac
"""


def make_executable(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def snapshot(folder):
    return sorted((str(path.relative_to(folder)), path.stat().st_mtime_ns) for path in folder.rglob("*"))


@pytest.fixture
def job(tmp_path):
    root = tmp_path / "checkout" / "eval"
    shutil.copytree(EVAL_ROOT / "scripts", root / "scripts")
    (root / "cosim").mkdir()
    for protocol_list in PROTOCOL_LISTS.values():  # the protocols' own lists, for a job that names no SCENE_LIST
        shutil.copy(EVAL_ROOT / "cosim" / protocol_list, root / "cosim" / protocol_list)
    bin_dir = tmp_path / "bin"
    make_executable(bin_dir / "nvidia-smi", "#!/bin/bash\necho 'GPU 0: stand-in'\n")
    make_executable(bin_dir / "srun", "#!/bin/bash\necho '  --container-image=NAME'\n")
    make_executable(bin_dir / "enroot", "#!/bin/bash\necho 'enroot stand-in'\n")
    for tool in ("scontrol", "squeue", "scancel"):
        make_executable(bin_dir / tool, "#!/bin/bash\nexit 0\n")
    alpasim = tmp_path / "alpasim"
    make_executable(alpasim / ".venv" / "bin" / "python", ALPASIM_PYTHON)
    (alpasim / "pyproject.toml").write_text('[project]\nname = "alpasim"\nversion = "0.55.0"\n')
    (alpasim / "src" / "wizard" / "configs").mkdir(parents=True)
    (alpasim / "src" / "wizard" / "configs" / "base_config.yaml").write_text("image: nvcr.io/nvidia/nre/nre-ga:26.04\n")
    (alpasim / "plugins").mkdir()
    (alpasim / "data" / "nre-artifacts" / "ego-hoods").mkdir(parents=True)
    shared = tmp_path / "shared"
    for name in ("bins", "usdz", "sqsh"):
        (shared / name).mkdir(parents=True)
    (shared / "bins" / "scene_manifest.jsonl").write_text("{}\n")
    (shared / "usdz" / "scene.usdz").write_bytes(b"usdz")
    (shared / "sqsh" / "alpasim_base_0.55.0.sqsh").write_bytes(b"base")
    (shared / "sqsh" / "nre_ga_26.04.sqsh").write_bytes(b"nre")
    fuse = tmp_path / "fuse"
    for tool in ("squashfuse", "fuse-overlayfs"):
        make_executable(fuse / "bin" / tool, "#!/bin/bash\n")
    (fuse / ".fuse-tools-manifest.json").write_text("{}\n")  # the stand-in fuse check's sign of a complete copy
    scene_list = tmp_path / "scene_list.txt"
    scene_list.write_text("\n".join(SCENES) + "\n")
    program = tmp_path / "spc_alpasim"
    make_executable(program, SPC_ALPASIM)
    run_dir = tmp_path / "runs" / "a_run"
    run_dir.mkdir(parents=True)
    (run_dir / "final_model.safetensors").write_bytes(b"model")
    (run_dir / "config.yaml").write_text("env: {}\n")
    return {"root": root, "bin": bin_dir, "alpasim": alpasim, "shared": shared, "fuse": fuse, "scene_list": scene_list,
            "program": program, "run_dir": run_dir, "wizard_record": tmp_path / "wizard_args.txt",
            "program_record": tmp_path / "program_calls.txt"}


def run_job(job, **settings):
    environment = {key: value for key, value in os.environ.items() if key not in NOT_INHERITED}
    environment.update(
        PATH=f"{job['bin']}:{environment.get('PATH', '/usr/bin:/bin')}", SLURM_JOB_ID="7777",
        SLURM_CPUS_PER_TASK="8", RUN_DIR=str(job["run_dir"]), ALPASIM_ROOT=str(job["alpasim"]),
        BINS=str(job["shared"] / "bins"), USDZ_DIR=str(job["shared"] / "usdz"), SQSH_DIR=str(job["shared"] / "sqsh"),
        FUSE_DIR=str(job["fuse"]), CONTAINER_RUNTIME="pyxis", SCENE_LIST=str(job["scene_list"]), OBS_REPLAY="0",
        SPC_ALPASIM=str(job["program"]), WIZARD_RECORD=str(job["wizard_record"]),
        PROGRAM_RECORD=str(job["program_record"]), PYTHONDONTWRITEBYTECODE="1",
    )
    environment.update({name: str(value) for name, value in settings.items() if value is not None})
    for name, value in settings.items():
        if value is None:
            environment.pop(name, None)
    return subprocess.run(["bash", "scripts/slurm/eval_alpasim.sh"], cwd=job["root"], env=environment,
                          capture_output=True, text=True, timeout=300, check=False)


def program_calls(job):
    record = job["program_record"]
    lines = record.read_text().splitlines() if record.exists() else []
    return [line.split()[1:] for line in lines if line.startswith("SPC_ALPASIM ")]


def output_folder(job):
    folders = sorted((job["run_dir"] / "eval").glob("alpasim_*_7777"))
    assert len(folders) == 1, folders
    return folders[0]


PORT_WINDOW = EVAL_ROOT / "scripts" / "eval" / "alpasim_port_window.py"


def port_window(job_id):
    """scripts/eval/alpasim_port_window.py for a job: its exit code, the first port it prints, what it says on stderr."""
    result = subprocess.run([sys.executable, "-B", str(PORT_WINDOW), str(job_id)], capture_output=True, text=True,
                            timeout=60, check=False)
    return result.returncode, result.stdout.strip(), result.stderr


def own_window(job_id):
    return 6000 + (job_id % 40) * 100


def bindable(port):
    """The script's own test (the services' bind), to find ports this machine leaves free."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind(("0.0.0.0", port))
        except OSError:
            return False
    return True


def non_loopback_address():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        try:
            probe.connect(("10.255.255.255", 1))  # a UDP connect sends nothing, it only picks the route's address
        except OSError:
            return None
        address = probe.getsockname()[0]
    return None if address.startswith("127.") else address


def test_the_wizard_and_spc_alpasim_get_the_evaluations_settings(job):
    untouched = {name: snapshot(job[name]) for name in ("alpasim", "shared", "fuse")}
    result = run_job(job)
    assert result.returncode == 0, result.stdout + result.stderr
    out = output_folder(job)
    wiz = out / "alpagym" / "alpasim" / "wizard_0"
    usdz = (job["shared"] / "usdz").resolve()
    alpasim = job["alpasim"]
    arguments = job["wizard_record"].read_text().splitlines()
    for expected in (
        f"hydra.searchpath=[file://{wiz}/configs]", "deploy=local", "topology=1gpu", "driver_source=external_dynamic",
        "wizard.run_method=SLURM", "wizard.run_mode=SERVER", "wizard.debug_flags.use_localhost=true",
        "runtime.simulation_config.send_recording_ground_truth=true",
        "runtime.simulation_config.skip_driver_during_force_gt=true",
        "runtime.simulation_config.force_gt_duration_us=1700000", "runtime.simulation_config.control_timestep_us=100000",
        "runtime.simulation_config.n_sim_steps=4294967295", "+cameras=student", f"scenes.local_usdz_dir={usdz}",
        "defines.physics_cache_size=32", "runtime.scene_provider.usdz.artifact_cache_size=null",
        "runtime.endpoints.driver.skip=true",
        "wizard.log_level=WARNING", "wizard.prometheus.start_prometheus=false",
        "runtime.simulation_config.save_rollout_log=false", "defines.base_image=alpasim-base:0.55.0",
        f"wizard.sqshcaches=[{job['shared'] / 'sqsh'}]", "wizard.slurm_cpu_bind_none=true",
        # this repository's: nothing written outside the run
        f"hydra.run.dir={wiz}/hydra", f"scenes.scene_cache={usdz}", "wizard.prometheus.file_sd_dir=null",
        f'services.physics.volumes=["{usdz}:/mnt/nre-data:ro","{alpasim}/src:/repo/src:ro","{alpasim}/plugins:/repo/plugins:ro"]',
        (f'services.controller.volumes=["{wiz}/controller:/mnt/output","{wiz}:/mnt/config","{alpasim}/src:/repo/src:ro",'
         f'"{alpasim}/plugins:/repo/plugins:ro"]'),
        (f'services.runtime.volumes=["{usdz}:/mnt/nre-data:ro","{wiz}:/mnt/log_dir","{wiz}:/mnt/array_job_dir",'
         f'"{alpasim}/src:/repo/src:ro","{alpasim}/plugins:/repo/plugins:ro"]'),
        f"wizard.log_dir={wiz}", f'scenes.scene_ids=["{SCENES[0]}","{SCENES[1]}"]',
        # RENDERER=1 (the default): AlpaSim's NRE renderer with the evaluation's cameras
        "services.renderer.remap_root=true",
        f'services.renderer.volumes=["{usdz}:/mnt/nre-data:ro","{alpasim}/data/nre-artifacts/ego-hoods:/mnt/ego-hoods:ro"]',
    ):
        assert expected in arguments, expected
    assert not any(argument.startswith("runtime.endpoints.renderer.skip") for argument in arguments)
    assert not any(argument.startswith("wizard.fuse_dir=") for argument in arguments)  # pyxis: no fuse tools
    assert ROUTE_OFFSET in arguments  # protocol 441, the default: the route teacher's route from 40 m ahead
    code, base, _ = port_window(7777)  # the job's SLURM_JOB_ID
    assert code == 0 and f"wizard.baseport={base}" in arguments
    environment = job["wizard_record"].with_name("wizard_args.txt.env").read_text().splitlines()
    # in the run, not in AlpaSim's checkout: the wizard's config check writes Hydra's outputs/<date>/<time> into the
    # working folder (job 10787 left one in the checkout)
    assert f"CWD {wiz}" in environment
    assert "PYTHONDONTWRITEBYTECODE=1" in environment and "VIRTUAL_ENV=<unset>" in environment
    calls = program_calls(job)
    assert [call[0] for call in calls] == ["select", "cameras", "evaluate"]
    assert calls[0] == ["select", "--bins", str(job["shared"] / "bins"), "--scene-list", str(job["scene_list"]),
                        "--n-scenes", "0", "--checks", "ignore"]
    assert calls[1] == ["cameras", "--out", f"{wiz}/configs/cameras/student.yaml", "--width", "640", "--height", "360",
                        "--render-video", "0"]
    evaluate = calls[2]
    options = dict(zip(evaluate[1::2], evaluate[2::2]))
    assert options["--checkpoint"] == str(job["run_dir"] / "final_model.safetensors")
    assert options["--runtime"].startswith("127.0.0.1:")
    assert options["--run-dir"] == str(out / "alpagym") and options["--wizard-dir"] == str(wiz)
    assert options["--scene-file"] == str(out / "scenes.txt")
    assert (options["--parallel"], options["--init-step"], options["--goal-mode"], options["--goal-radius"]) == (
        "4", "17", "alpasim_route", "2")
    assert (options["--vru-size-pad-m"], options["--partner-split-length-m"]) == ("0.8", "7")
    assert options["--aggregation-python"] == str(alpasim / ".venv" / "bin" / "python")
    assert options["--results"] == str(out / "results.txt") and options["--shut-down-runtime"] == "1"
    assert "--obs-replay-dir" not in options  # OBS_REPLAY=0
    assert (out / "results.txt").read_text().startswith("official_score 0.5000  scenes 2  failed 0")
    run_info = (out / "run_info.txt").read_text().splitlines()
    assert "scenes 2" in run_info and "n_scenes 0" in run_info and "renderer 1" in run_info
    for line in ("protocol 441", f"bins {job['shared'] / 'bins'}", f"scene_list {job['scene_list']}", "scene_checks ignore"):
        assert line in run_info, line
    assert (out / "scenes.txt").read_text().split() == list(SCENES)
    for name, before in untouched.items():
        assert snapshot(job[name]) == before, name


def test_the_job_names_its_results_folder_for_its_report(job, tmp_path):
    """Into the file of scripts/kesai/eval_then_report.sh, which reports that folder to wandb."""
    folder_file = tmp_path / "result_folder"
    result = run_job(job, RESULT_FOLDER_FILE=folder_file)
    assert result.returncode == 0, result.stdout + result.stderr
    assert folder_file.read_text() == f"{output_folder(job).resolve()}\n"


def test_without_the_renderer_the_rollouts_are_headless_in_a_tagged_folder(job):
    """RENDERER=0: no NRE and no camera (a skipped renderer offers none, and AlpaSim refuses a rollout that declares
    one), the topology's settings for the freed GPU, a folder that is never a run's wandb number."""
    result = run_job(job, RENDERER="0")
    assert result.returncode == 0, result.stdout + result.stderr
    out = output_folder(job)
    assert out.name.startswith("alpasim_p441_headless_2"), out.name
    wiz = out / "alpagym" / "alpasim" / "wizard_0"
    arguments = job["wizard_record"].read_text().splitlines()
    for expected in ("runtime.endpoints.renderer.skip=true", "services.physics.replicas_per_container=4",
                     "runtime.nr_workers=4", "+cameras=student"):
        assert expected in arguments, expected
    assert not any(argument.startswith("services.renderer.") for argument in arguments)
    calls = program_calls(job)
    assert calls[1] == ["cameras", "--out", f"{wiz}/configs/cameras/student.yaml", "--headless", "1"]
    assert dict(zip(calls[2][1::2], calls[2][2::2]))["--parallel"] == "16"
    assert "renderer 0" in (out / "run_info.txt").read_text().splitlines()


@pytest.mark.parametrize(
    ("protocol", "checks", "goal_mode", "folder"),
    [(None, "ignore", "alpasim_route", "alpasim_p441_2"), ("441", "ignore", "alpasim_route", "alpasim_p441_2"),
     ("405", "require", "gt_time:5", "alpasim_2")],
)
def test_a_protocol_sets_the_scenes_the_checks_the_teacher_and_the_folder(job, protocol, checks, goal_mode, folder):
    """Without SCENE_LIST, SCENE_CHECKS and GOAL_MODE the protocol decides: 441 (also without PROTOCOL, since
    2026-12-15) is this repository's evaluation, whose folder has the protocol's tag and that of the corrected steering,
    which our site script switches on (scripts/kesai/report_run_evals.sh reads a run's wandb number from an
    alpasim_p441_corrected_<date> alone); 405, the evaluation until then, has no tag of its own."""
    result = run_job(job, PROTOCOL=protocol, SCENE_LIST=None)
    assert result.returncode == 0, result.stdout + result.stderr
    out = output_folder(job)
    assert out.name.startswith(folder), out.name
    scene_list = job["root"] / "cosim" / PROTOCOL_LISTS[protocol or "441"]
    calls = program_calls(job)
    assert calls[0] == ["select", "--bins", str(job["shared"] / "bins"), "--scene-list", str(scene_list),
                        "--n-scenes", "0", "--checks", checks]
    options = dict(zip(calls[2][1::2], calls[2][2::2]))
    assert (options["--goal-mode"], options["--goal-radius"], options["--init-step"]) == (goal_mode, "2", "17")
    arguments = job["wizard_record"].read_text().splitlines()
    assert (ROUTE_OFFSET in arguments) == (goal_mode == "alpasim_route")
    assert "runtime.simulation_config.skip_driver_during_force_gt=true" in arguments
    run_info = (out / "run_info.txt").read_text().splitlines()
    for line in (f"protocol {protocol or '441'}", f"scene_list {scene_list}", f"scene_checks {checks}"):
        assert line in run_info, line
    assert any(line.endswith(f"goal_mode {goal_mode} goal_radius_m 2") for line in run_info)


def test_the_protocols_lists_are_the_evaluations_scenes():
    """405: this repository's held-out scenes; 441: the AlpaSim challenge's validation split, which holds them all."""
    lists = {}
    for protocol, name in PROTOCOL_LISTS.items():
        lines = (EVAL_ROOT / "cosim" / name).read_text().splitlines()
        scenes = [line.strip() for line in lines if line.strip() and not line.startswith("#")]
        assert len(scenes) == int(protocol) and len(set(scenes)) == len(scenes), name
        assert all(scene.startswith("clipgt-") and len(scene) == len(SCENES[0]) for scene in scenes), name
        lists[protocol] = set(scenes)
    assert lists["405"] < lists["441"]


@pytest.mark.parametrize(
    ("settings", "folder", "route_offset"),
    [
        ({"PROTOCOL": "405", "GOAL_MODE": "alpasim_route"}, "alpasim_alpasim_route_2", True),  # on protocol 405's scenes
        ({"GOAL_MODE": "gt_time:5"}, "alpasim_p441_gt_time5_2", False),  # the time goals on protocol 441's scenes
        ({"GOAL_RADIUS_M": "6", "VRU_SIZE_PAD_M": "0"}, "alpasim_p441_r6_vrupad0_2", True),
        ({"PROTOCOL": "405", "GOAL_MODE": "gt", "PARTNER_SPLIT_LENGTH_M": "0"}, "alpasim_gt_split0_2", False),
        ({"CORRECT_COMMANDS": "1"}, "alpasim_p441_corrected_2", True),
        ({"PROTOCOL": "405", "CORRECT_COMMANDS": "1"}, "alpasim_corrected_2", False),
    ],
)
def test_a_setting_that_differs_from_the_protocols_tags_the_folder(job, settings, folder, route_offset):
    """Of these folders only alpasim_p441_corrected_<date> (our site script's default) is one a run's wandb number is read
    from; AlpaSim sends its route from 40 m ahead for the route teacher, whatever the protocol."""
    result = run_job(job, **settings)
    assert result.returncode == 0, result.stdout + result.stderr
    assert output_folder(job).name.startswith(folder), output_folder(job).name
    assert (ROUTE_OFFSET in job["wizard_record"].read_text().splitlines()) == route_offset
    evaluate = program_calls(job)[2]
    options = dict(zip(evaluate[1::2], evaluate[2::2]))
    assert options["--goal-mode"] == settings.get("GOAL_MODE", "gt_time:5" if settings.get("PROTOCOL") == "405" else "alpasim_route")
    assert options["--goal-radius"] == settings.get("GOAL_RADIUS_M", "2")
    assert options["--correct-commands"] == settings.get("CORRECT_COMMANDS", "0")


def test_scene_checks_and_the_list_can_be_set_apart_from_the_protocol(job):
    """An empty SCENE_LIST is the bins' whole manifest; SCENE_CHECKS reaches the selection as given."""
    result = run_job(job, SCENE_LIST="", SCENE_CHECKS="ignore", N_SCENES="1")
    assert result.returncode == 0, result.stdout + result.stderr
    assert program_calls(job)[0] == ["select", "--bins", str(job["shared"] / "bins"), "--n-scenes", "1", "--checks", "ignore"]
    run_info = (output_folder(job) / "run_info.txt").read_text().splitlines()
    assert "scene_list none" in run_info and "scene_checks ignore" in run_info and "n_scenes 1" in run_info


def test_scenes_given_as_links_run_where_the_site_mounts_their_targets(job):
    """USDZ_LINKS=mounted (our cluster: every container mounts the scenes' file system): links are scenes like any
    other, the containers get the folder that holds the links."""
    stored = job["shared"] / "stored"
    stored.mkdir()
    (stored / "other.usdz").write_bytes(b"usdz")
    (job["shared"] / "usdz" / "linked.usdz").symlink_to(stored / "other.usdz")
    result = run_job(job, USDZ_LINKS="mounted")
    assert result.returncode == 0, result.stdout + result.stderr
    usdz = (job["shared"] / "usdz").resolve()
    arguments = job["wizard_record"].read_text().splitlines()
    assert f"scenes.local_usdz_dir={usdz}" in arguments and f"scenes.scene_cache={usdz}" in arguments
    assert (job["shared"] / "usdz" / "linked.usdz").is_symlink()


def test_enroot_mounts_the_renderers_rc_local_read_only_and_names_the_fuse_tools(job):
    if not Path("/usr/bin/fusermount").exists():
        pytest.skip("the job checks for /usr/bin/fusermount, which this machine lacks")
    result_skip = run_job(job, CONTAINER_RUNTIME="enroot", RENDERER="0")
    assert result_skip.returncode == 0, result_skip.stdout + result_skip.stderr
    skip_args = job["wizard_record"].read_text().splitlines()
    assert "wizard.run_method=SLURM_ENROOT" in skip_args and f"wizard.fuse_dir={job['fuse']}" in skip_args
    assert not any(argument.startswith("services.renderer.volumes=") for argument in skip_args)

    shutil.rmtree(job["run_dir"] / "eval")
    job["program_record"].unlink()
    result = run_job(job, CONTAINER_RUNTIME="enroot")  # RENDERER=1, the default
    assert result.returncode == 0, result.stdout + result.stderr
    arguments = job["wizard_record"].read_text().splitlines()
    out = output_folder(job)
    assert out.name.startswith("alpasim_p441_2"), out.name
    assert "wizard.run_method=SLURM_ENROOT" in arguments and f"wizard.fuse_dir={job['fuse']}" in arguments
    renderer = next(argument for argument in arguments if argument.startswith("services.renderer.volumes="))
    assert renderer.endswith(f',"{out}/nre_rc.local:/etc/rc.local:ro"]')
    assert f"FUSE_CHECK {job['fuse']}" in job["program_record"].read_text().splitlines()  # the wizard's own test
    # the renderer's three cameras at CAM_W x CAM_H
    cameras = next(call for call in program_calls(job) if call[0] == "cameras")
    assert cameras == ["cameras", "--out", f"{out}/alpagym/alpasim/wizard_0/configs/cameras/student.yaml", "--width",
                       "640", "--height", "360", "--render-video", "0"]


def test_skip_renderer_scales_8gpu_and_2gpu_topologies(job):
    make_executable(job["bin"] / "nvidia-smi", "#!/bin/bash\nfor i in $(seq 0 7); do echo \"GPU $i: stand-in\"; done\n")
    result = run_job(job, RENDERER="0")
    assert result.returncode == 0, result.stdout + result.stderr
    arguments = job["wizard_record"].read_text().splitlines()
    for expected in (
        "topology=8gpu_64rollouts",
        "runtime.endpoints.renderer.skip=true",
        "services.physics.gpus=[0,1,2,3,4,5,6,7]",
        "services.trafficsim.gpus=[0,1,2,3,4,5,6,7]",
        "services.controller.replicas_per_container=32",
        "runtime.nr_workers=16",
    ):
        assert expected in arguments, expected
    options = dict(zip(program_calls(job)[2][1::2], program_calls(job)[2][2::2]))
    assert options["--parallel"] == "128"


def test_stage_dir_stages_sqsh_bins_source_and_stripped_usdz_and_cleans_up(job, tmp_path):
    import zipfile

    usdz_dir = job["shared"] / "usdz"
    (usdz_dir / "scene.usdz").unlink()
    for scene in SCENES:
        uuid = scene.removeprefix("clipgt-")
        scene_usdz = usdz_dir / uuid / f"{uuid}.usdz"
        scene_usdz.parent.mkdir(parents=True)
        with zipfile.ZipFile(scene_usdz, "w") as archive:
            archive.writestr("metadata.yaml", f"uuid: {uuid}\nscene_id: {scene}\n")
            archive.writestr("mesh_ground.ply", b"ply\n")
            archive.writestr("checkpoint.ckpt", b"X" * 4096)
            archive.writestr("volume.nurec", b"Y" * 2048)
            archive.writestr("frames/camera_front_wide_120fov/100.jpeg", b"JPEG")

    # Verify stage_alpasim_usdz.py strips the 3DGS blobs while keeping ground mesh and metadata.
    stage_probe = tmp_path / "usdz_probe"
    rc = subprocess.run(
        [sys.executable, "-B", str(EVAL_ROOT / "scripts" / "eval" / "stage_alpasim_usdz.py"),
         str(usdz_dir), str(job["scene_list"]), str(stage_probe), "refuse"],
        capture_output=True, text=True, check=False,
    )
    assert rc.returncode == 0, rc.stdout + rc.stderr
    for scene in SCENES:
        uuid = scene.removeprefix("clipgt-")
        with zipfile.ZipFile(stage_probe / f"{uuid}.usdz", "r") as staged_zip:
            assert sorted(staged_zip.namelist()) == ["mesh_ground.ply", "metadata.yaml"]

    stage_root = tmp_path / "stage_ram"
    stage_root.mkdir()
    untouched = {name: snapshot(job[name]) for name in ("alpasim", "shared", "fuse")}
    (job["shared"] / "sqsh" / "nre_ga_26.04.sqsh").unlink()  # RENDERER=0 does not need the 22 GB NRE image
    result = run_job(job, STAGE_DIR=stage_root, RENDERER="0")
    assert result.returncode == 0, result.stdout + result.stderr
    arguments = job["wizard_record"].read_text().splitlines()
    sqsh_arg = next(arg for arg in arguments if arg.startswith("wizard.sqshcaches="))
    usdz_arg = next(arg for arg in arguments if arg.startswith("scenes.local_usdz_dir="))
    assert str(stage_root) in sqsh_arg and str(stage_root) in usdz_arg
    options = dict(zip(program_calls(job)[2][1::2], program_calls(job)[2][2::2]))
    assert str(stage_root) in options["--bins"] and str(stage_root) in options["--checkpoint"]
    run_info = (output_folder(job) / "run_info.txt").read_text().splitlines()
    assert f"checkpoint {job['run_dir'] / 'final_model.safetensors'}" in run_info
    assert f"bins {job['shared'] / 'bins'}" in run_info
    assert list(stage_root.iterdir()) == []  # cleaned up on exit
    for name, before in untouched.items():
        if name != "shared":
            assert snapshot(job[name]) == before, name


def test_the_pages_are_alpasims_pandas_then_spc_cosim_pages(job):
    pages = job["program"].with_name("spc_cosim_pages")
    make_executable(pages, '#!/bin/bash\necho "PAGES $*" >> "$PROGRAM_RECORD"\n')
    result = run_job(job, OBS_REPLAY="imperfect", SPC_COSIM_PAGES=pages)
    assert result.returncode == 0, result.stdout + result.stderr
    out = output_folder(job)
    evaluate = program_calls(job)[2]
    options = dict(zip(evaluate[1::2], evaluate[2::2]))
    assert options["--obs-replay-dir"] == str(out / "alpagym" / "obs_replays")
    lines = job["program_record"].read_text().splitlines()
    page_data, render = f"PAGE_DATA {out}", f"PAGES --alpasim {out} --select imperfect --prune"
    assert page_data in lines and render in lines and lines.index(page_data) < lines.index(render)
    assert (out / "obs_html").is_dir() and (out / "details" / "results-summary.json").is_file()  # the tidy ran first


@pytest.mark.parametrize(
    ("breakage", "message"),
    [
        ("image", "missing image"),
        ("nre_image", "missing image"),
        ("renderer", "RENDERER must be 0 or 1, got 2"),
        ("link", "holds symlinks"),
        ("broken_link", "holds a link without target"),
        ("docker", "CONTAINER_RUNTIME must be enroot or pyxis"),
        ("fuse", "is no complete copy of the FUSE tools"),
        ("ports", "no free AlpaSim port window"),
        ("protocol", "PROTOCOL must be 405 or 441, got 400"),
        ("checks", "SCENE_CHECKS must be require or ignore, got maybe"),
        ("links", "USDZ_LINKS must be refuse or mounted, got follow"),
        ("list", "missing or not readable"),
    ],
)
def test_the_job_stops_before_anything_runs(job, breakage, message):
    settings = {}
    if breakage == "ports":
        settings["NO_FREE_PORTS"] = "1"
    elif breakage == "image":
        (job["shared"] / "sqsh" / "alpasim_base_0.55.0.sqsh").unlink()
    elif breakage == "nre_image":
        (job["shared"] / "sqsh" / "nre_ga_26.04.sqsh").unlink()
        settings["RENDERER"] = "1"
    elif breakage == "renderer":
        settings["RENDERER"] = "2"
    elif breakage == "link":
        (job["shared"] / "usdz" / "linked.usdz").symlink_to(job["shared"] / "usdz" / "scene.usdz")
    elif breakage == "broken_link":  # links allowed, but this one leads nowhere
        (job["shared"] / "usdz" / "linked.usdz").symlink_to(job["shared"] / "usdz" / "no_such_scene.usdz")
        settings["USDZ_LINKS"] = "mounted"
    elif breakage == "protocol":
        settings["PROTOCOL"] = "400"
    elif breakage == "checks":
        settings["SCENE_CHECKS"] = "maybe"
    elif breakage == "links":
        settings["USDZ_LINKS"] = "follow"
    elif breakage == "list":  # a protocol's list that the checkout lacks
        (job["root"] / "cosim" / PROTOCOL_LISTS["441"]).unlink()
        settings.update(PROTOCOL="441", SCENE_LIST=None)
    elif breakage == "fuse":  # the wizard would download into FUSE_DIR, outside the project
        if not Path("/usr/bin/fusermount").exists():
            pytest.skip("the job checks for /usr/bin/fusermount, which this machine lacks")
        (job["fuse"] / ".fuse-tools-manifest.json").unlink()
        settings["CONTAINER_RUNTIME"] = "enroot"
    else:
        settings["CONTAINER_RUNTIME"] = "docker"
    result = run_job(job, **settings)
    assert result.returncode != 0 and message in result.stdout + result.stderr, result.stdout + result.stderr
    assert not job["wizard_record"].exists()
    assert "evaluate" not in [call[0] for call in program_calls(job)]


def test_a_wizard_that_dies_before_its_runtime_is_up_ends_the_job(job):
    result = run_job(job, WIZARD_DIES="1")
    assert result.returncode == 1
    assert "exited before its runtime was ready" in result.stdout
    assert "wizard: stand-in failure" in result.stdout  # the end of services.log
    assert "evaluate" not in [call[0] for call in program_calls(job)]


def test_a_failed_evaluation_fails_the_job_after_the_tidy(job):
    result = run_job(job, EVALUATE_EXIT_CODE="1")
    assert result.returncode == 1
    assert "AlpaSim evaluation failed (exit 1)" in result.stdout
    assert (output_folder(job) / "results.txt").exists()


# AlpaSim checkouts with their .venv: the dev PC's beside this repository, the cluster's in the home
ALPASIM_CHECKOUTS = (EVAL_ROOT.parents[1] / "alpasim", Path.home() / "alpasim")


def alpasim_python():
    pythons = (root / ".venv" / "bin" / "python" for root in ALPASIM_CHECKOUTS)
    return next((python for python in pythons if python.exists()), None)


@pytest.mark.skipif(alpasim_python() is None, reason="no AlpaSim checkout with a .venv beside the repository or in ~")
def test_the_fuse_check_is_the_wizards_own_test(tmp_path):
    python = alpasim_python()
    script = EVAL_ROOT / "scripts" / "eval" / "alpasim_fuse_tools_ready.py"
    environment = {key: value for key, value in os.environ.items() if key not in {"PYTHONPATH", "VIRTUAL_ENV"}}
    environment["PYTHONDONTWRITEBYTECODE"] = "1"  # AlpaSim's checkout is only read

    def ready(*arguments):
        return subprocess.run([str(python), "-B", str(script), *map(str, arguments)], env=environment,
                              capture_output=True, text=True, timeout=120, check=False).returncode

    fuse = tmp_path / "fuse"
    assert ready() == 2
    assert ready(fuse) == 1  # nothing there: the wizard would download
    if not Path("/usr/bin/fusermount").exists():
        pytest.skip("a complete copy links fusermount3 to /usr/bin/fusermount, which this machine lacks")
    # the copy the wizard leaves after its download: the tools, the libraries, fusermount3's link, and the manifest the
    # wizard's own writer makes of them
    for tool in ("fuse-overlayfs", "squashfuse"):
        make_executable(fuse / "bin" / tool, f"#!/bin/sh\necho {tool}\n")
    (fuse / "lib").mkdir()
    for library in ("libsquashfuse.so.0", "libfuseprivate.so.0"):
        (fuse / "lib" / library).write_bytes(library.encode())
    (fuse / "bin" / "fusermount3").symlink_to("/usr/bin/fusermount")
    write_manifest = ("import sys\nfrom pathlib import Path\n"
                      "from alpasim_wizard.deployment.fuse_tools import _write_manifest\n_write_manifest(Path(sys.argv[1]))\n")
    subprocess.run([str(python), "-B", "-c", write_manifest, str(fuse)], env=environment, check=True, timeout=120)
    assert ready(fuse) == 0
    (fuse / "lib" / "libfuseprivate.so.0").write_bytes(b"another build")  # no longer the file the manifest names
    assert ready(fuse) == 1


@pytest.mark.parametrize("offset", [3, 85])  # 85: the 8-GPU topology's last port, the runtime's (jobs 12713, 12545)
def test_the_ports_are_the_jobs_own_window_unless_a_port_there_is_held_on_another_address(offset):
    """Job 13016: the wizard's own test, a connect to localhost, called a port free that a program held on the node's
    address, and the wizard's process exporter failed to bind it. The script passes over such a window, also for a port
    near its top: the 8-GPU topology takes 86 from the base, past a window of 50."""
    assert port_window("")[0] == 2 and port_window("x")[0] == 2
    address = non_loopback_address()
    if address is None:
        pytest.skip("no non-loopback address on this machine")
    # a job whose window and the next are free here (job % 40 below 39: the next window follows without wrapping)
    job_id = next((job for job in range(7680, 7719) if all(map(bindable, range(own_window(job), own_window(job) + 200)))),
                  None)
    if job_id is None:
        pytest.skip("no two neighbouring port windows are free on this machine")
    assert port_window(job_id)[:2] == (0, str(own_window(job_id)))
    held = own_window(job_id) + offset
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind((address, held))
        server.listen(1)
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as client:  # what the wizard's own test sees: free
            assert client.connect_ex(("127.0.0.1", held)) != 0
        code, base, said = port_window(job_id)
    assert (code, base) == (0, str(own_window(job_id) + 100))
    assert said.endswith(f"in use: {held}\n")
