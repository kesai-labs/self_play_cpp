"""Fails unless the reference's packages are imported from the given checkout.

    <python> scripts/check_import_origin.py <checkout root> [<module> ...]   (with the PYTHONPATH of the run that follows)

Imports the modules (default: opengigaflow, its compiled simulator binding and data_utils; the nuPlan launcher names
its planner, whose process needs no binding any more), then checks where every loaded module of these packages comes
from. The environments the evaluations run in belong to other checkouts; where one of them is
installed there in editable mode, its import hook serves every module this checkout lacks (a missing package, or a
binding that was never built for this interpreter) from that other checkout, without an error.

Run by every launcher under the interpreter that then runs the policy (scripts/slurm/eval_*.sh), so it must stay
valid for the oldest of them (Python 3.9, the nuPlan environment). Not in the reference.
"""

import importlib
import os
import sys

REFERENCE_PACKAGES = ("opengigaflow", "data_utils")
DEFAULT_MODULES = ("data_utils.mirror_map_bin", "opengigaflow", "opengigaflow.ocean.drive.binding")
BINDING_MODULE = "opengigaflow.ocean.drive.binding"


def is_inside(root, path):
    return os.path.commonpath([root, os.path.realpath(path)]) == root


def foreign_locations(root, modules):
    """(number of modules of the reference's packages in modules, "<name>: <path>" of every place outside root that
    one of them was loaded from). modules: a mapping like sys.modules."""
    checked_count = 0
    foreign = []
    for name, module in sorted(modules.items()):
        if module is None or name.split(".")[0] not in REFERENCE_PACKAGES:
            continue
        module_file = getattr(module, "__file__", None)
        # a namespace package (a folder without __init__.py) has no file and spans every folder of its name
        locations = [module_file] if module_file else list(getattr(module, "__path__", []))
        checked_count += 1
        foreign += ["%s: %s" % (name, location) for location in locations if not is_inside(root, location)]
    return checked_count, foreign


def main():
    if len(sys.argv) < 2:
        sys.exit("usage: check_import_origin.py <checkout root> [<module> ...]")
    root = os.path.realpath(sys.argv[1])
    for module_name in sys.argv[2:] or DEFAULT_MODULES:
        importlib.import_module(module_name)

    checked_count, foreign = foreign_locations(root, sys.modules)
    if foreign:
        sys.exit("ERROR: imported from outside %s:\n  %s" % (root, "\n  ".join(foreign)))
    binding = sys.modules.get(BINDING_MODULE)
    print("imports: %d modules of %s, all from %s (%s)"
          % (checked_count, " and ".join(REFERENCE_PACKAGES), root,
             "binding: " + os.path.basename(binding.__file__) if binding is not None else "no simulator binding"))


if __name__ == "__main__":
    main()
