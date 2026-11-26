"""scripts/eval/alpasim_page_data.py on the golden run of the AlpaSim replay pages.

The golden run folder (tests/golden/alpasim/pages_input; recorded by tools/export_alpasim_page_goldens.py until
2026-11-25, git history) holds a tidied AlpaSim run (inputs) and the page_data.json this script wrote of it, from which
spc_cosim_pages --alpasim renders the golden pages (tests/cosim/test_alpasim_pages.cpp): the script must write it again
byte for byte. In the golden update mode (SPC_UPDATE_GOLDENS=1, tools/regenerate_goldens.sh) this test writes the
golden folder's file from the script's output.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("pyarrow")  # the metric files are parquet tables

EVAL_ROOT = Path(__file__).resolve().parents[2]
GOLDEN_RUN = EVAL_ROOT.parent / "tests" / "golden" / "alpasim" / "pages_input"
SCRIPT = EVAL_ROOT / "scripts" / "eval" / "alpasim_page_data.py"
PAGE_DATA = Path("obs_html") / "page_data.json"


def test_the_golden_runs_page_data_is_written_again_byte_for_byte(tmp_path):
    run = tmp_path / "run"
    shutil.copytree(GOLDEN_RUN, run)
    written = run / PAGE_DATA
    expected = written.read_bytes()
    written.unlink()
    result = subprocess.run([sys.executable, "-B", str(SCRIPT), str(run)], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    if os.environ.get("SPC_UPDATE_GOLDENS") == "1":  # golden update mode: the golden run's file anew
        expected = written.read_bytes()
        (GOLDEN_RUN / PAGE_DATA).write_bytes(expected)
    assert written.read_bytes() == expected
