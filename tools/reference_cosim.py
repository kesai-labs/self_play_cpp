"""The reference's CARLA policy server and replay pages for the tools that still run them, from the reference checkout.

eval/ held the reference's Python policy server of the CARLA evaluations (opengigaflow/ocean/cosim/carla/shadow_ego.py
behind carla/lb1/policy_server.py, with carla/lb1/ground_truth.py, carla/controller.py and carla_bridge.py) and its
replay pages (scripts/eval/render_carla_obs_html.py) until spc_cosim_server and spc_cosim_pages (src/cosim/README.md)
replaced them on 2026-11-24. Those six files were byte for byte the reference's at the commit of eval/REFERENCE_COMMIT,
so two tools read them from the reference checkout at that commit (git show, read-only, no optional locks) into a
temporary copy of eval/, which then runs as eval/ did before the removal:
    tools/export_cosim_goldens.py           the golden files of src/cosim (tests/golden/cosim)
    tools/replay_cosim_messages.py --python  a route recorded in CARLA, replayed into the reference's server
    tools/export_nuplan_goldens.py          the nuPlan planner's goldens (tests/golden/nuplan), with
                                            NUPLAN_REFERENCE_FILES: the reference's planner in a nuPlan run
    tools/export_nuplan_page_goldens.py     the nuPlan pages' goldens (tests/golden/nuplan/pages_*), with
                                            NUPLAN_PAGES_REFERENCE_FILES: the reference's
                                            scripts/eval/render_obs_html.py

    tree = materialize(reference_root, destination)      # destination/: opengigaflow, data_utils, scripts/eval
    server = write_server_wrapper(tree, python, path)     # an executable for COSIM_SERVER_BINARY

The rest of the tree is eval/'s own (its adapted arch.py and torch.py load this trainer's runs), with the simulator
binding as eval/ has it built (cd eval && <python> setup.py build_ext --inplace, or tools/run_eval_tests.sh).
Standard library only, any Python 3.7+ (tools/replay_cosim_messages.py imports it).
"""

import os
import shlex
import shutil
import stat
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
EVAL_ROOT = REPO_ROOT / "eval"
DEFAULT_REFERENCE_ROOT = REPO_ROOT.parent / "PufferDrive"  # as tools/check_eval_drift.sh and the CMake cache
# the reference's files that eval/ no longer holds (eval/REFERENCE_COMMIT listed them as "file": byte-identical); the
# last three went with the nuPlan planner's port (both reference servers import them)
REFERENCE_FILES = (
    "opengigaflow/ocean/cosim/carla_bridge.py",
    "opengigaflow/ocean/cosim/carla/controller.py",
    "opengigaflow/ocean/cosim/carla/shadow_ego.py",
    "opengigaflow/ocean/cosim/carla/lb1/ground_truth.py",
    "opengigaflow/ocean/cosim/carla/lb1/policy_server.py",
    "scripts/eval/render_carla_obs_html.py",
    "opengigaflow/ocean/cosim/goals.py",
    "opengigaflow/ocean/cosim/light_timing.py",
    "opengigaflow/ocean/cosim/obs_replay.py",
    # the packages and the framing of the server, which eval/ no longer holds since its agents moved to eval/cosim
    "opengigaflow/ocean/cosim/carla/__init__.py",
    "opengigaflow/ocean/cosim/carla/lb1/__init__.py",
    "opengigaflow/ocean/cosim/carla/lb1/lb1_protocol.py",
)
# the reference's nuPlan planner, which eval/ replaced on 2026-11-24 (spc_nuplan_server behind a thin planner; eval/
# holds the thin planner.py and the map half of nuplan_bridge.py): tools/export_nuplan_goldens.py runs it
NUPLAN_REFERENCE_FILES = (
    "opengigaflow/ocean/cosim/nuplan/planner.py",
    "opengigaflow/ocean/cosim/nuplan_bridge.py",
    "opengigaflow/ocean/cosim/nuplan_bicycle.py",
    "opengigaflow/ocean/cosim/goals.py",
    "opengigaflow/ocean/cosim/light_timing.py",
    "opengigaflow/ocean/cosim/obs_replay.py",
    # its package and Hydra configs (pkg://opengigaflow.ocean.cosim.nuplan.config), which moved to eval/cosim
    "opengigaflow/ocean/cosim/nuplan/__init__.py",
    "opengigaflow/ocean/cosim/nuplan/config/__init__.py",
    "opengigaflow/ocean/cosim/nuplan/config/planner/opengigaflow_planner.yaml",
    "opengigaflow/ocean/cosim/nuplan/config/simulation/closed_loop_nonreactive_agents_opengigaflow.yaml",
    "opengigaflow/ocean/cosim/nuplan/config/simulation/closed_loop_reactive_agents_opengigaflow.yaml",
)
# the reference's nuPlan replay pages, which eval/ replaced on 2026-11-24 (eval/scripts/eval/nuplan_page_data.py, then
# spc_cosim_pages --nuplan): tools/export_nuplan_page_goldens.py runs it
NUPLAN_PAGES_REFERENCE_FILES = ("scripts/eval/render_obs_html.py",)
COPIED_PARTS = ("opengigaflow", "data_utils", "scripts/eval")  # what of eval/ those files import or read
POLICY_SERVER = "opengigaflow/ocean/cosim/carla/lb1/policy_server.py"


def reference_commit():
    """The commit eval/ was copied at (eval/REFERENCE_COMMIT)."""
    for line in (EVAL_ROOT / "REFERENCE_COMMIT").read_text().splitlines():
        fields = line.split()
        if len(fields) == 2 and fields[0] == "commit":
            return fields[1]
    raise RuntimeError(f"{EVAL_ROOT / 'REFERENCE_COMMIT'} names no commit")


def reference_file(reference_root, path):
    """The bytes of <path> in the reference checkout at reference_commit()."""
    commit = reference_commit()
    result = subprocess.run(
        ["git", "-C", str(reference_root), "show", f"{commit}:{path}"],
        capture_output=True,
        env=dict(os.environ, GIT_OPTIONAL_LOCKS="0"),  # git only reads the reference checkout (CLAUDE.md)
        check=False,
    )
    if result.returncode != 0:
        error = result.stderr.decode(errors="replace").strip()
        raise RuntimeError(f"the reference checkout {reference_root} has no {path} at {commit}: {error}")
    return result.stdout


def materialize(reference_root, destination, files=REFERENCE_FILES):
    """Writes eval/'s opengigaflow, data_utils and scripts/eval into the new folder destination, with `files`
    (default: the CARLA files, REFERENCE_FILES) from the reference checkout; returns destination as an absolute path.
    Nothing in eval/ or the reference changes."""
    destination = Path(destination).resolve()
    if destination.exists():
        raise FileExistsError(f"{destination} exists; materialize writes a new folder")
    ignored = shutil.ignore_patterns("__pycache__", "*.pyc")
    for part in COPIED_PARTS:
        shutil.copytree(str(EVAL_ROOT / part), str(destination / part), ignore=ignored)
    for path in files:  # their folders too: eval/ no longer holds carla/ and nuplan/ (moved to eval/cosim)
        (destination / path).parent.mkdir(parents=True, exist_ok=True)
        (destination / path).write_bytes(reference_file(reference_root, path))
    return destination


def write_server_wrapper(tree, python, path):
    """Writes an executable at path that runs tree's policy_server.py in python with tree first on its import path:
    the agents' link (eval/cosim/server_link.py) starts it like spc_cosim_server when
    COSIM_SERVER_BINARY names it (same arguments, the socket inherited through exec). Returns path."""
    path = Path(path)
    tree = Path(tree).resolve()
    python = os.path.abspath(str(python))  # not resolved: a venv's python is a link that must stay the venv's
    server = tree / POLICY_SERVER
    path.write_text(
        "#!/bin/sh\n"
        f"# the reference's policy server from {tree} (tools/reference_cosim.py)\n"
        f"PYTHONPATH={shlex.quote(str(tree))} PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 "
        f"exec {shlex.quote(python)} -B {shlex.quote(str(server))} \"$@\"\n"
    )
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path
