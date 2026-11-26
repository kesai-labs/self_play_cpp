"""scripts/eval/nuplan_page_data.py: what a nuPlan run's replay pages show, read from nuPlan's files for spc_cosim_pages.

The golden group folder (tests/golden/nuplan/pages_input; recorded by tools/export_nuplan_page_goldens.py until
2026-11-25, git history) holds the page_data.json this script wrote of it when the reference's render_obs_html.py
rendered the folder's golden pages, and spc_cosim_pages renders those pages from that file
(tests/cosim/test_nuplan_pages.cpp): the script must write it again byte for byte. In the golden update mode
(SPC_UPDATE_GOLDENS=1, tools/regenerate_goldens.sh) that test writes the golden folder's file from the script's
output; the folder's other files are inputs. The rest are the reference's tests of the functions it kept (they were render_obs_html.py's; the
reference's tests were in tests/unit_tests/test_render_infraction_steps.py), now with comfort failures as numbers.
"""

import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import nuplan_page_data
import pandas as pd
import pytest

pytest.importorskip("pyarrow")  # the metric files are parquet tables

EVAL_ROOT = Path(__file__).resolve().parents[2]
GOLDEN_GROUP = EVAL_ROOT.parent / "tests" / "golden" / "nuplan" / "pages_input"
SCRIPT = EVAL_ROOT / "scripts" / "eval" / "nuplan_page_data.py"
SIMULATION = Path("simulation") / "closed_loop" / "2026.01.01.00.00.00"


def _run(group):
    return subprocess.run([sys.executable, "-B", str(SCRIPT), str(group)], capture_output=True, text=True, check=False)


def _write_series(metrics_dir, name, values, extra=None):
    row = {"scenario_name": "tok", "time_series_values": None if values is None else np.asarray(values, np.float64)}
    row.update(extra or {})
    pd.DataFrame([row]).to_parquet(metrics_dir / f"{name}.parquet")


@pytest.fixture
def metrics_dir(tmp_path):
    path = tmp_path / SIMULATION / "metrics"
    path.mkdir(parents=True)
    return path


def test_the_golden_groups_page_data_is_written_again_byte_for_byte(tmp_path):
    group = tmp_path / "group"
    shutil.copytree(GOLDEN_GROUP, group)
    written = group / "obs_html" / nuplan_page_data.PAGE_DATA_FILE
    expected = written.read_bytes()
    written.unlink()
    result = _run(group)
    assert result.returncode == 0, result.stderr
    assert result.stdout == ""
    if os.environ.get("SPC_UPDATE_GOLDENS") == "1":  # golden update mode: the golden folder's file anew
        expected = written.read_bytes()
        (GOLDEN_GROUP / "obs_html" / nuplan_page_data.PAGE_DATA_FILE).write_bytes(expected)
    assert written.read_bytes() == expected


def test_the_table_is_read_as_written():
    """Whichever pandas runs: its default parser reads the table's 0.9500000000000001 as 0.95 in pandas 3.0.3 (the
    dev PC) and exactly in 3.1.0 (the cluster), which made the test above fail there (job 7807)."""
    assert nuplan_page_data.scenario_rows(GOLDEN_GROUP)["1f00a7c3e5b20003"]["score"] == 0.9500000000000001


def test_rows_hold_every_column_as_text_or_number(tmp_path):
    data = json.loads((GOLDEN_GROUP / "obs_html" / nuplan_page_data.PAGE_DATA_FILE).read_text())
    rows = data["rows"]
    assert sorted(rows) == [f"1f00a7c3e5b2000{k}" for k in range(1, 7)]  # no scenario-type rows, no final score
    row = rows["1f00a7c3e5b20004"]
    assert row["scenario_type"] == "stationary_in_traffic" and row["planner_name"] == "OpenGigaFlowPlanner"
    assert math.isnan(row["score"]) and math.isnan(row["drivable_area_compliance"]) and math.isnan(row["num_scenarios"])
    assert row["no_ego_at_fault_collisions"] == 1.0
    assert rows["1f00a7c3e5b20002"]["score"] == 0.8512345678901234


def test_a_tidied_run_gives_the_same_data(tmp_path):
    """tidy_nuplan_run.py's layout: the table as details/aggregated_metrics.csv, the metric files in details/metrics."""
    group = tmp_path / "group"
    shutil.copytree(GOLDEN_GROUP, group)
    simulation = next((group / "simulation").glob("*/20*"))
    (group / "details").mkdir()
    shutil.move(str(next((simulation / "aggregator_metric").glob("*.csv"))), str(group / "details" / "aggregated_metrics.csv"))
    shutil.move(str(simulation / "metrics"), str(group / "details" / "metrics"))
    shutil.rmtree(group / "simulation")
    tidied, raw = nuplan_page_data.page_data(group), nuplan_page_data.page_data(GOLDEN_GROUP)
    assert json.dumps(tidied, sort_keys=True) == json.dumps(raw, sort_keys=True)  # as text: NaN is not NaN


def test_a_run_never_scored_has_no_rows(tmp_path, metrics_dir, capsys):
    _write_series(metrics_dir, "speed_limit_compliance", [0.0, 0.5])
    data = nuplan_page_data.page_data(tmp_path)
    assert data == {"rows": {}, "violation_steps": {"tok": {"speed_limit_compliance": 1}}, "comfort": {}}
    assert "no aggregator table, pages named by token only" in capsys.readouterr().out


def test_a_group_without_replays_is_refused(tmp_path, metrics_dir):
    result = _run(tmp_path)
    assert result.returncode != 0
    assert "no obs_html/*.replay.zlib or rendered pages under" in result.stderr
    assert not (tmp_path / "obs_html").exists()


# ---- the reference's tests of the functions kept here


def test_nuplan_violation_steps_from_metric_series(tmp_path, metrics_dir):
    _write_series(metrics_dir, "corners_in_drivable_area", [1.0, 1.0, 0.0, 0.0])
    _write_series(metrics_dir, "driving_direction_compliance", [0.0, -1.0, -3.0])
    _write_series(metrics_dir, "time_to_collision_within_bound", [np.inf, 2.0, 0.9])
    _write_series(metrics_dir, "speed_limit_compliance", [0.0, 0.0, 0.0, 0.4])
    assert nuplan_page_data.violation_steps(str(tmp_path)) == {
        "tok": {
            "drivable_area_compliance": 2,
            "driving_direction_compliance": 2,
            "time_to_collision_within_bound": 2,
            "speed_limit_compliance": 3,
        }
    }


def test_nuplan_violation_steps_skip_compliant_and_missing_series(tmp_path, metrics_dir):
    _write_series(metrics_dir, "speed_limit_compliance", [0.0, 0.0])
    _write_series(metrics_dir, "corners_in_drivable_area", None)
    assert nuplan_page_data.violation_steps(str(tmp_path)) == {}


def test_nuplan_comfort_failures_carry_first_out_of_bound_step(tmp_path, metrics_dir):
    stats = {
        "abs_ego_lon_jerk_within_bounds_stat_value": False,
        "min_ego_lon_jerk_stat_value": 1.0,
        "max_ego_lon_jerk_stat_value": 5.0,
    }
    _write_series(metrics_dir, "ego_lon_jerk", [1.0, 5.0, 1.0], stats)
    assert nuplan_page_data.comfort_failures(str(tmp_path)) == {
        "tok": [{"metric": "ego_lon_jerk", "min": 1.0, "max": 5.0, "bound": "|j| <= 4.13 m/s^3", "step": 1}]
    }


def test_selected_tokens_and_page_tokens_for_tidy_nuplan_run():
    rows = {
        "a": pd.Series({"score": 0.5, "no_ego_at_fault_collisions": 1.0}),
        "b": pd.Series({"score": 1.0, "no_ego_at_fault_collisions": 0.0}),
        "c": pd.Series({"score": float("nan"), "no_ego_at_fault_collisions": 1.0}),
    }
    assert nuplan_page_data.selected_tokens(rows, 0.9, []) == {"a"}
    assert nuplan_page_data.selected_tokens(rows, 0.0, ["no_ego_at_fault_collisions"]) == {"b"}
    assert nuplan_page_data.page_token("obs_html/s0.00_COL_turn_1f00a7c3e5b20001.html") == "1f00a7c3e5b20001"
