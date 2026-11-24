"""This copy of opengigaflow evaluates and does not train, and nothing it imports comes from another checkout.

The second point is not hypothetical: the reference's .venv has the reference installed in editable mode. That
install's import hook answers for every module of the reference that the normal path search does not find, so a
module missing from this copy is taken from the reference checkout without any error. It happened twice while this
copy was made: for the training extension opengigaflow._C, and for the reference's second top-level package
data_utils (map-file helpers of the co-simulations), which was missing here at first; the tests passed on the
machine with the editable install and failed on the cluster, whose environment has none.
"""

import importlib
import importlib.util
import os
import subprocess
import sys
import sysconfig
import types
from pathlib import Path

import pytest

import opengigaflow
from opengigaflow import rl


EVAL_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = EVAL_ROOT.parent
# every module an evaluation can load: rl.py's own imports, the co-simulations, and the lazy imports inside them
EVALUATION_MODULES = (
    "data_utils.mirror_map_bin",
    "opengigaflow.rl",
    "opengigaflow.viz",
    "opengigaflow.ocean.cuda_slot_encoder",
    "opengigaflow.ocean.cosim.mp4",
    "opengigaflow.ocean.cosim.carla.lb1.lb1_protocol",
    "opengigaflow.ocean.cosim.carla.lb1.policy_server_link",  # not in the reference: the agents' server link
    "opengigaflow.ocean.cosim.nuplan_bridge",
    "opengigaflow.ocean.cosim.nuplan.messages",  # not in the reference: what the planner sends spc_nuplan_server
)
# need a simulator package of their own environment (CARLA, nuPlan), so they cannot be imported here; the launchers
# check where they come from (scripts/slurm/eval_*.sh)
MODULES_OF_OTHER_ENVIRONMENTS = (
    "opengigaflow.ocean.cosim.carla.leaderboard_agent",
    "opengigaflow.ocean.cosim.carla.lb1.leaderboard_agent",
    "opengigaflow.ocean.cosim.nuplan.planner",
)


# the top-level packages of the reference repository that this copy holds
REFERENCE_PACKAGES = ("opengigaflow", "data_utils")
# third-party packages an environment may lack without being unusable for the evaluations: cuda-bindings (the fused
# encoder kernels; the policy falls back to PyTorch's layers). Any other failed import is a defect of this copy.
OPTIONAL_PACKAGES = ("cuda",)


def is_inside_this_copy(path):
    return Path(path).resolve().is_relative_to(EVAL_ROOT)


def import_evaluation_modules():
    for module_name in EVALUATION_MODULES:
        try:
            importlib.import_module(module_name)
        except ImportError as import_error:
            missing_package = (import_error.name or "").split(".")[0]
            assert missing_package in OPTIONAL_PACKAGES, f"{module_name}: {import_error!r}"


def test_every_opengigaflow_module_comes_from_this_copy():
    import_evaluation_modules()
    for module_name in MODULES_OF_OTHER_ENVIRONMENTS:
        module_spec = importlib.util.find_spec(module_name)
        assert module_spec is not None and is_inside_this_copy(module_spec.origin), module_name

    loaded = {name: module for name, module in sys.modules.items() if name.split(".")[0] in REFERENCE_PACKAGES}
    assert len(loaded) > 20
    for name, module in loaded.items():
        module_file = getattr(module, "__file__", None)
        if module_file is not None:
            assert is_inside_this_copy(module_file), f"{name} was imported from {module_file}"
        else:  # a namespace package (a folder without __init__.py): every folder it spans must be ours
            assert all(is_inside_this_copy(path) for path in module.__path__), f"{name} spans {list(module.__path__)}"


def test_no_module_comes_from_another_source_checkout():
    """Whatever the names: a loaded module is part of this repository or of the Python installation. A package of
    the reference that this copy lacks and an editable install serves would be neither."""
    import_evaluation_modules()
    installation_roots = {Path(sys.prefix), Path(sys.base_prefix), Path(sys.exec_prefix)}
    installation_roots |= {Path(path) for path in sysconfig.get_paths().values()}
    installation_roots |= {root.resolve() for root in installation_roots}
    allowed_roots = [EVAL_ROOT, REPO_ROOT / "tools", *installation_roots]
    foreign = {}
    for name, module in list(sys.modules.items()):
        module_file = getattr(module, "__file__", None)
        if module_file is None or name.startswith("__editable__"):
            continue
        # as it is named or where it really lies (Debian's sitecustomize.py is a link from the installation to /etc)
        candidates = (Path(module_file).absolute(), Path(module_file).resolve())
        if not any(candidate.is_relative_to(root) for candidate in candidates for root in allowed_roots):
            foreign[name] = module_file
    assert not foreign, f"modules from outside this repository and the Python installation: {foreign}"


# ---- scripts/check_import_origin.py: the same question, asked by every launcher of the interpreter it then uses


ORIGIN_CHECK_SCRIPT = EVAL_ROOT / "scripts" / "check_import_origin.py"


def run_origin_check(python_path_entries, modules=()):
    environment = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    environment["PYTHONPATH"] = os.pathsep.join(str(entry) for entry in python_path_entries)
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    command = [sys.executable, str(ORIGIN_CHECK_SCRIPT), str(EVAL_ROOT), *modules]
    return subprocess.run(command, env=environment, capture_output=True, text=True)


def test_the_launchers_origin_check_passes_for_this_copy():
    result = run_origin_check([EVAL_ROOT])
    assert result.returncode == 0, result.stdout + result.stderr
    assert "all from" in result.stdout and "binding: binding." in result.stdout


def test_the_launchers_origin_check_imports_the_modules_it_is_given():
    """The nuPlan launcher names its planner, whose process needs no simulator binding: none is imported then."""
    result = run_origin_check([EVAL_ROOT], ["opengigaflow.ocean.cosim.carla.lb1.policy_server_link"])
    assert result.returncode == 0, result.stdout + result.stderr
    assert "all from" in result.stdout and "(no simulator binding)" in result.stdout
    result = run_origin_check([EVAL_ROOT], ["opengigaflow.ocean.cosim.no_such_module"])
    assert result.returncode != 0 and "No module named" in result.stderr


def test_the_launchers_origin_check_names_a_module_of_another_checkout(tmp_path):
    """Another checkout first on the path, holding one of the packages: what an editable install of the reference
    does for a package this copy lacks."""
    foreign_package = tmp_path / "other_checkout" / "data_utils"
    foreign_package.mkdir(parents=True)
    (foreign_package / "__init__.py").write_text("")
    (foreign_package / "mirror_map_bin.py").write_text("")
    result = run_origin_check([tmp_path / "other_checkout", EVAL_ROOT])
    assert result.returncode != 0
    assert "imported from outside" in result.stderr
    assert str(foreign_package / "mirror_map_bin.py") in result.stderr
    assert "opengigaflow" not in result.stderr.split("imported from outside", 1)[1].split("\n", 1)[1]  # those are ours


def test_the_launchers_origin_check_looks_at_every_folder_of_a_namespace_package(tmp_path):
    """A package folder without __init__.py spans every folder of its name on the path and has no file of its own
    (the reference's data_utils is one, and with an editable install it spanned the reference checkout too)."""
    script_spec = importlib.util.spec_from_file_location("check_import_origin", ORIGIN_CHECK_SCRIPT)
    origin_check = importlib.util.module_from_spec(script_spec)
    script_spec.loader.exec_module(origin_check)

    regular_package = types.ModuleType("opengigaflow")
    regular_package.__file__ = str(EVAL_ROOT / "opengigaflow" / "__init__.py")
    namespace_package = types.ModuleType("data_utils")
    namespace_package.__path__ = [str(EVAL_ROOT / "data_utils"), str(tmp_path / "data_utils")]
    of_another_project = types.ModuleType("numpy")
    of_another_project.__file__ = str(tmp_path / "numpy" / "__init__.py")
    modules = {"opengigaflow": regular_package, "data_utils": namespace_package, "numpy": of_another_project, "gone": None}
    assert origin_check.foreign_locations(str(EVAL_ROOT), modules) == (2, [f"data_utils: {tmp_path / 'data_utils'}"])


def test_the_training_extension_is_never_imported():
    assert rl._C is None
    assert "opengigaflow._C" not in sys.modules


def test_training_is_refused(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["opengigaflow", "train"])
    with pytest.raises(opengigaflow.APIUsageError, match="evaluation-only copy"):
        rl.main()
    with pytest.raises(opengigaflow.APIUsageError, match="evaluation-only copy"):
        rl.compute_puff_advantage(None, None, None, 0.99, 0.95)
