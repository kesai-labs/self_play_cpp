"""tests/golden/wandb/*.config.json are what PyYAML reads from the designs' config_full.yaml.

The C++ uploader (src/wandb/run_data.cpp) converts a run's settings itself and is tested against these files
(tests/wandb/test_wandb_run_data.cpp). This test pins the files to Python's YAML reader, which is what the reference
trainer hands its settings to wandb with: together the two tests say that the uploader types every setting of
every design as the reference does. In the golden update mode (SPC_UPDATE_GOLDENS=1, tools/regenerate_goldens.sh)
it first writes the files anew from the config goldens, which tests/config/test_trainer_config.cpp writes.
"""

import os
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]


def test_the_golden_settings_files_are_what_pyyaml_reads():
    if os.environ.get("SPC_UPDATE_GOLDENS") == "1":
        written = subprocess.run(
            [sys.executable, str(REPO_ROOT / "tools" / "make_wandb_golden.py")],
            capture_output=True,
            text=True,
        )
        assert written.returncode == 0, written.stdout + written.stderr
    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / "tools" / "make_wandb_golden.py"), "--check"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "the golden files are what PyYAML reads" in result.stdout
