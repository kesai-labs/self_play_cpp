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
    tools/export_alpasim_goldens.py         the AlpaSim driver's goldens (tests/golden/alpasim), with
                                            ALPASIM_REFERENCE_FILES: what alpasim-training's teacher imports
    tools/export_alpasim_page_goldens.py    the AlpaSim pages' goldens (tests/golden/alpasim/pages_*), with
                                            ALPASIM_PAGES_REFERENCE_FILES: the reference's render_alpasim_obs_html.py

    tree = materialize(reference_root, destination)      # destination/: opengigaflow, data_utils, scripts/eval
    server = write_server_wrapper(tree, python, path)     # an executable for COSIM_SERVER_BINARY

The rest of the tree is eval/'s own (its adapted arch.py and torch.py load this trainer's runs), with the simulator
binding as eval/ has it built (cd eval && <python> setup.py build_ext --inplace, or tools/run_eval_tests.sh), or
built for another Python inside the copy (build_binding). The exporters' shared helpers are here too: the golden run
with a .pt model (run_dir_with_pt) and the text forms of the goldens (hex_double, hex_float32, replay_lines).
Standard library only, any Python 3.7+ (tools/replay_cosim_messages.py imports it).
"""

import json
import os
import shlex
import shutil
import stat
import struct
import subprocess
import sys
import zlib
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
# the reference's AlpaSim replay pages, which eval/ replaced on 2026-11-24 (eval/scripts/eval/alpasim_page_data.py, then
# spc_cosim_pages --alpasim; the script imports render_page from render_obs_html.py): tools/export_alpasim_page_goldens.py
ALPASIM_PAGES_REFERENCE_FILES = ("scripts/eval/render_obs_html.py", "scripts/eval/render_alpasim_obs_html.py")
# what alpasim-training's AlpaSim teacher (alpagym_distill/teacher: shadow_scene.py, driver.py) imports from the
# reference that eval/ no longer holds (the C++ co-sims replaced them): tools/export_alpasim_goldens.py runs it
ALPASIM_REFERENCE_FILES = (
    "opengigaflow/ocean/cosim/goals.py",
    "opengigaflow/ocean/cosim/obs_replay.py",
)
GOLDEN_RUN_DIR = REPO_ROOT / "tests" / "golden" / "cosim" / "run_reference"  # a small run of the reference design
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


def build_binding(tree, python):
    """The reference's simulator binding for this Python, built inside the temporary tree (materialize)."""
    for name in ("setup.py", "pyproject.toml", "MANIFEST.in"):
        if (EVAL_ROOT / name).is_file():
            shutil.copy(str(EVAL_ROOT / name), str(Path(tree) / name))
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", CC="gcc", NO_TRAIN="1")
    built = subprocess.run(
        [python, "-B", "setup.py", "build_ext", "--inplace", "--force"], cwd=str(tree), env=env,
        capture_output=True, text=True, check=False,
    )
    if built.returncode != 0:
        raise RuntimeError(f"building the binding failed:\n{built.stdout[-3000:]}\n{built.stderr[-3000:]}")


def run_dir_with_pt(work, run_dir=GOLDEN_RUN_DIR, python=sys.executable):
    """work/run: run_dir's settings with its model as final_model.pt (tools/convert_checkpoint.py to-pt, run by
    python, which needs torch). Returns the .pt path."""
    run = Path(work) / "run"
    run.mkdir()
    for name in ("config.yaml", "config_full.yaml"):
        shutil.copy(str(Path(run_dir) / name), str(run / name))
    subprocess.run(
        [python, "-B", str(REPO_ROOT / "tools" / "convert_checkpoint.py"), "to-pt",
         str(Path(run_dir) / "final_model.safetensors"), str(run / "final_model.pt")],
        check=True, capture_output=True,
    )
    return run / "final_model.pt"


def hex_double(value):
    return float(value).hex()


def hex_float32(value):
    """A float32 value's bits, 8 hex digits."""
    return f"{struct.unpack('<I', struct.pack('<f', float(value)))[0]:08x}"


def replay_lines(replay_path, map_bin, placeholder):
    """A co-sim replay (.replay.zlib) as golden lines: its data size, its header (map_bin's path as placeholder) and
    every chunk's size and CRC32."""
    raw = zlib.decompress(Path(replay_path).read_bytes())
    header_length = struct.unpack("<I", raw[:4])[0]
    header = raw[4 : 4 + header_length].decode("utf-8")
    data_start = 4 + header_length + ((-(4 + header_length)) % 4)
    out = [f"replay_data {len(raw) - data_start}", "replay_header " + header.replace(str(map_bin), placeholder)]
    for name, meta in json.loads(header)["chunks"].items():
        chunk = raw[data_start + meta["offset"] : data_start + meta["offset"] + meta["nbytes"]]
        out.append(f"replay_chunk {name} {meta['nbytes']} {zlib.crc32(chunk):08x}")
    return out
