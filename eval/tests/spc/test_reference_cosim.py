"""tools/reference_cosim.py, and through it the two tools that still run the reference's CARLA policy server and replay
pages, which eval/ no longer holds (spc_cosim_server and spc_cosim_pages replaced them on 2026-11-24):
tools/replay_cosim_messages.py --python and tools/export_cosim_goldens.py.

The reference's files, put back from the reference checkout at eval/REFERENCE_COMMIT's commit, make a copy of eval/
that runs as eval/ did before the removal: the golden route of the C++ tests (tests/golden/cosim/lb1_stream.jsonl),
replayed through the agents' link into that server, gives the pedals its goldens hold, within 1e-6. Bit for bit on the
machine and math settings the goldens were exported with: the reference's float32 CPU network rounds differently on
another instruction set (MKL_CBWR=COMPATIBLE or ONEDNN_MAX_CPU_ISA=AVX2 move the pedals by up to 1.9e-7 on the dev
PC; the thread count does not), so the test allows that much and no more. The reference checkout is
SPC_REFERENCE_ROOT's (CTest sets it) or ../PufferDrive next to this repository; the tests that need it are skipped
where it does not hold the commit.
"""

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

EVAL_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = EVAL_ROOT.parent
TOOLS_DIR = REPO_ROOT / "tools"
GOLDEN_DIR = REPO_ROOT / "tests" / "golden" / "cosim"
sys.path.insert(0, str(TOOLS_DIR))
import reference_cosim

REFERENCE_ROOT = Path(os.environ.get("SPC_REFERENCE_ROOT") or reference_cosim.DEFAULT_REFERENCE_ROOT)
INVENTORY_KINDS = ("file", "adapted", "replaced", "added")
# the math settings tests/smoke_tests/conftest.py pins for the whole pytest session (os.environ): not the server's
SMOKE_MATH_PINNING = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "OPENBLAS_CORETYPE",
    "MKL_CBWR",
    "ONEDNN_MAX_CPU_ISA",
    "DNNL_MAX_CPU_ISA",
)
PEDAL_TOLERANCE = 1e-6  # the float32 rounding of another instruction set (module docstring); a wrong server is far off
SERVER_MODULES = [
    path[: -len(".py")].replace("/", ".")
    for path in reference_cosim.REFERENCE_FILES
    if path.startswith("opengigaflow/") and not path.endswith("__init__.py")
]


def reference_holds_the_commit():
    result = subprocess.run(
        ["git", "-C", str(REFERENCE_ROOT), "cat-file", "-e", reference_cosim.reference_commit() + "^{commit}"],
        env=dict(os.environ, GIT_OPTIONAL_LOCKS="0"),
        capture_output=True,
        check=False,
    )
    return result.returncode == 0


needs_the_reference = pytest.mark.skipif(
    not reference_holds_the_commit(), reason=f"{REFERENCE_ROOT} does not hold eval/REFERENCE_COMMIT's commit"
)


def test_eval_holds_none_of_the_files_put_back():
    listed = {}
    for line in (EVAL_ROOT / "REFERENCE_COMMIT").read_text().splitlines():
        fields = line.split()
        if len(fields) == 2 and fields[0] in INVENTORY_KINDS:
            listed[fields[1]] = fields[0]
    assert len(SERVER_MODULES) == 9
    for path in (*reference_cosim.REFERENCE_FILES, *reference_cosim.NUPLAN_PAGES_REFERENCE_FILES):
        assert not (EVAL_ROOT / path).exists() and path not in listed, path
    # the reference's nuPlan planner: its files removed, or replaced by the thin planner's (adapted)
    for path in reference_cosim.NUPLAN_REFERENCE_FILES:
        assert listed.get(path) in (None, "adapted") and (EVAL_ROOT / path).exists() == (path in listed), path


def findable(name):
    """importlib.util.find_spec(name) finds it; a missing parent package (eval/ no longer holds carla/) finds nothing."""
    try:
        return importlib.util.find_spec(name) is not None
    except ModuleNotFoundError:
        return False


def test_the_removed_server_cannot_be_imported_here():
    """The reference's editable install would serve a module that this copy lacks from the reference checkout
    (test_eval_only_copy.py); none of the removed ones may be found."""
    for name in SERVER_MODULES:
        assert not findable(name), name


@needs_the_reference
def test_the_copy_runs_the_reference_server_and_pages_from_itself(tmp_path):
    tree = reference_cosim.materialize(REFERENCE_ROOT, tmp_path / "eval")
    for path in reference_cosim.REFERENCE_FILES:
        assert (tree / path).is_file(), path
    assert (tree / "opengigaflow" / "resources" / "carla" / "opendrive__Town01.bin").is_file()
    code = "import importlib, sys\nfor name in sys.argv[1:]:\n    print(importlib.import_module(name).__file__)"
    imported = subprocess.run(
        [sys.executable, "-B", "-c", code, *SERVER_MODULES],
        cwd=tmp_path,
        env=dict(os.environ, PYTHONPATH=str(tree)),
        capture_output=True,
        text=True,
        check=False,
    )
    assert imported.returncode == 0, imported.stderr
    files = [Path(line).resolve() for line in imported.stdout.splitlines()]
    assert len(files) == len(SERVER_MODULES) and all(file.is_relative_to(tree) for file in files), files
    pages = subprocess.run(  # the script puts its own tree on the path; --help needs every import done
        [sys.executable, "-B", str(tree / "scripts" / "eval" / "render_carla_obs_html.py"), "--help"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert pages.returncode == 0, pages.stderr
    with pytest.raises(FileExistsError):
        reference_cosim.materialize(REFERENCE_ROOT, tree)


@needs_the_reference
def test_the_copy_runs_the_reference_nuplan_pages_from_itself(tmp_path):
    """tools/export_nuplan_page_goldens.py runs the reference's render_obs_html.py from such a copy."""
    tree = reference_cosim.materialize(REFERENCE_ROOT, tmp_path / "eval", files=reference_cosim.NUPLAN_PAGES_REFERENCE_FILES)
    pages = subprocess.run(  # the script puts its own tree on the path; --help needs every import done
        [sys.executable, "-B", str(tree / "scripts" / "eval" / "render_obs_html.py"), "--help"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert pages.returncode == 0, pages.stderr
    assert "--max-score" in pages.stdout


@needs_the_reference
def test_the_reference_server_replays_the_golden_route_as_its_goldens_hold(tmp_path):
    # the golden run as the reference's server loads it: its model as a .pt file next to its config files
    run = tmp_path / "run"
    run.mkdir()
    for name in ("config.yaml", "config_full.yaml"):
        shutil.copy(GOLDEN_DIR / "run_reference" / name, run / name)
    subprocess.run(
        [sys.executable, "-B", str(TOOLS_DIR / "convert_checkpoint.py"), "to-pt",
         str(GOLDEN_DIR / "run_reference" / "final_model.safetensors"), str(run / "final_model.pt")],
        check=True,
        capture_output=True,
    )
    # the controls the goldens hold (lb1_expected.txt) as the replies of a recorded route
    replies = tmp_path / "golden.replies.jsonl"
    with replies.open("w") as replies_file:
        for line in (GOLDEN_DIR / "lb1_expected.txt").read_text().splitlines():
            tokens = line.split()
            if tokens and tokens[0] == "tick":
                control = [float.fromhex(value) for value in tokens[5:8]]
                replies_file.write(json.dumps({"type": "control", "control": control}) + "\n")
    replayed = subprocess.run(
        [sys.executable, "-B", str(TOOLS_DIR / "replay_cosim_messages.py"), str(GOLDEN_DIR / "lb1_stream.jsonl"),
         "--replies", str(replies), "--checkpoint", str(run / "final_model.pt"), "--python", sys.executable,
         "--reference", str(REFERENCE_ROOT), "--tolerance", str(PEDAL_TOLERANCE)],
        cwd=tmp_path,
        env={
            name: value
            for name, value in os.environ.items()
            if not name.startswith("COSIM_") and name not in SMOKE_MATH_PINNING
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert replayed.returncode == 0, replayed.stdout + replayed.stderr
    assert "300 ticks through reference_policy_server" in replayed.stdout, replayed.stdout
