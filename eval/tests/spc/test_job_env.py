"""scripts/slurm/job_env.sh recognises the folder it runs from as this repository's eval/ folder.

Its mark is scripts/slurm/build_spc_program.sh, which only this repository has. It used to be setup.py (gone with the
reference's package on 2026-11-25), then REFERENCE_COMMIT (gone with the reference checks the same day); without a
mark that exists every job would stop at its first line.
"""

import os
import subprocess
from pathlib import Path

EVAL_ROOT = Path(__file__).resolve().parents[2]


def source_job_env(pd):
    """Sources job_env.sh as a job does (from the eval folder, with PD set) and prints the PD it settled on."""
    environment = {key: value for key, value in os.environ.items() if not key.startswith("SLURM_")}
    environment["PD"] = str(pd)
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


def test_a_folder_without_the_build_script_is_refused(tmp_path):
    # the reference's layout: its own job_env.sh next to setup.py and REFERENCE_COMMIT, the old marks
    (tmp_path / "scripts" / "slurm").mkdir(parents=True)
    (tmp_path / "scripts" / "slurm" / "job_env.sh").write_text("")
    (tmp_path / "setup.py").write_text("")
    (tmp_path / "REFERENCE_COMMIT").write_text("")
    result = source_job_env(tmp_path)
    assert result.returncode != 0
    assert "is not the repository's eval/ folder" in result.stderr
    assert "PD=" not in result.stdout
