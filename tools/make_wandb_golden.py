#!/usr/bin/env python3
"""Writes tests/golden/wandb/<design>.config.json: a run's settings in the form wandb stores them, read with PyYAML.

    PYTHONDONTWRITEBYTECODE=1 <reference venv>/bin/python tools/make_wandb_golden.py            # writes the files
    PYTHONDONTWRITEBYTECODE=1 <reference venv>/bin/python tools/make_wandb_golden.py --check    # compares, exit 1 on a difference

The reference trainer hands wandb the settings it read with PyYAML (wandb.init(config=args)). This trainer's uploader
(src/wandb/run_data.cpp, wandb_config_json_from_yaml) reads a run's config_full.yaml itself, so the two readings
must agree value by value and type by type. The input is the config_full.yaml of every design in
tests/golden/config/, which the C++ config writer produces (tests/config/test_trainer_config.cpp). The C++ test
tests/wandb/test_wandb_run_data.cpp compares its own conversion with these files; eval/tests/spc/
test_wandb_config_golden.py runs this script with --check, so the files cannot drift from what PyYAML reads.
Needs PyYAML and the standard library.
"""
import json
import math
import pathlib
import sys

import yaml

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
CONFIG_GOLDEN_ROOT = REPO_ROOT / "tests" / "golden" / "config"
WANDB_GOLDEN_ROOT = REPO_ROOT / "tests" / "golden" / "wandb"


def json_value(value):
    """PyYAML's value as JSON can hold it: infinities and NaN become the strings the uploader writes for them."""
    if isinstance(value, float) and not math.isfinite(value):
        return "NaN" if math.isnan(value) else ("Infinity" if value > 0 else "-Infinity")
    if isinstance(value, dict):
        return {key: json_value(item) for key, item in value.items()}
    return value


def wandb_config_text(config_yaml_path):
    settings = yaml.safe_load(config_yaml_path.read_text())
    config = {key: {"value": json_value(value)} for key, value in settings.items()}
    return json.dumps(config, ensure_ascii=False, allow_nan=False) + "\n"


def main():
    check_only = sys.argv[1:] == ["--check"]
    if sys.argv[1:] and not check_only:
        raise SystemExit(__doc__)
    differences = []
    design_dirs = sorted(path for path in CONFIG_GOLDEN_ROOT.iterdir() if (path / "config_full.yaml").is_file())
    if not design_dirs:
        raise SystemExit(f"no designs in {CONFIG_GOLDEN_ROOT}")
    for design_dir in design_dirs:
        text = wandb_config_text(design_dir / "config_full.yaml")
        golden_path = WANDB_GOLDEN_ROOT / f"{design_dir.name}.config.json"
        if check_only:
            if not golden_path.is_file() or golden_path.read_text() != text:
                differences.append(str(golden_path))
        else:
            WANDB_GOLDEN_ROOT.mkdir(parents=True, exist_ok=True)
            golden_path.write_text(text)
            print(f"wrote {golden_path}")
    if differences:
        raise SystemExit("not what PyYAML reads from the design's config_full.yaml: " + ", ".join(differences))
    if check_only:
        print(f"{len(design_dirs)} designs: the golden files are what PyYAML reads")


if __name__ == "__main__":
    main()
