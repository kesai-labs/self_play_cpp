"""scripts/slurm/job_env.sh recognises the folder it runs from as this repository's eval/ folder.

It used to look for setup.py, which went with the reference's package on 2026-11-25 (eval/README.md, "What was
changed", last row); without a new mark every job would have stopped at its first line. Now it is REFERENCE_COMMIT
(the folder's inventory) and the script itself.
"""

import os
import subprocess
import sys
from pathlib import Path

EVAL_ROOT = Path(__file__).resolve().parents[2]


def source_job_env(pd):
    """Sources job_env.sh as a job does (from the eval folder, with PD set) and prints the PD it settled on."""
    environment = {key: value for key, value in os.environ.items() if not key.startswith("SLURM_")}
    environment["PD"] = str(pd)
    environment["VENV"] = sys.prefix  # job_env.sh wants a python there; any environment will do
    return subprocess.run(
        ["bash", "-c", 'source scripts/slurm/job_env.sh && echo "PD=$PD"'],
        cwd=EVAL_ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )


def test_the_eval_folder_is_recognised():
    result = source_job_env(EVAL_ROOT)
    assert result.returncode == 0, result.stderr
    assert f"PD={EVAL_ROOT}" in result.stdout


def test_a_folder_without_the_inventory_is_refused(tmp_path):
    (tmp_path / "scripts" / "slurm").mkdir(parents=True)
    (tmp_path / "scripts" / "slurm" / "job_env.sh").write_text("")
    (tmp_path / "setup.py").write_text("")  # the old mark is not enough
    result = source_job_env(tmp_path)
    assert result.returncode != 0
    assert "is not the repository's eval/ folder" in result.stderr
    assert "PD=" not in result.stdout
