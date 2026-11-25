"""What a nuPlan run's replay pages show, read from nuPlan's files for spc_cosim_pages --nuplan, which renders them
(src/cosim/nuplan_pages.hpp); and which scenarios get a page, for tidy_nuplan_run.py.

Not in the reference: its scripts/eval/render_obs_html.py read these and rendered the pages itself, through
opengigaflow.viz and so the simulator binding. nuPlan's metric files are parquet tables, which pandas reads and C++
does not: this reads exactly what that script read, with its functions (kept here unchanged), and writes
<group>/obs_html/page_data.json (NaN and Infinity as Python's json writes them):
    {"rows": {token: {column: value}},          every column of the aggregator's per-scenario row: text as text,
                                                 scenario_type as str() of it (the pages print it so), the rest float()
     "violation_steps": {token: {metric: step}},                   the first step a per-step series left its bound
     "comfort": {token: [{"metric", "min", "max", "bound", "step"}]}  nuPlan's out-of-bound comfort sub-metrics, with
                                                 COMFORT_BOUNDS' label; step null when no step left the bound
Run with the nuPlan environment's Python (pandas, pyarrow; no opengigaflow) before spc_cosim_pages --nuplan:
    <python> scripts/eval/nuplan_page_data.py <group dir>
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nuplan_run_layout  # noqa: E402  (this folder's file layout of a nuPlan run)

PAGE_DATA_FILE = "page_data.json"  # in obs_html/; spc_cosim_pages reads it (kNuplanPageDataFile)
# render_obs_html.py's constants (the reference's)
REPLAY_SUFFIX = ".replay.zlib"
GALLERY_INDEX = "index.html"
FLAG_METRICS = (
    ("COL", "no_ego_at_fault_collisions"),
    ("OFF", "drivable_area_compliance"),
    ("DIR", "driving_direction_compliance"),
    ("STALL", "ego_is_making_progress"),
)
COMFORT_BOUNDS = {  # (lower, upper, label): nuPlan's within-bound thresholds
    "ego_lon_acceleration": (-4.05, 2.40, "-4.05..2.40 m/s^2"),
    "ego_lon_jerk": (-4.13, 4.13, "|j| <= 4.13 m/s^3"),
    "ego_jerk": (-8.37, 8.37, "|j| <= 8.37 m/s^3"),
    "ego_lat_acceleration": (-4.89, 4.89, "|a| <= 4.89 m/s^2"),
    "ego_yaw_acceleration": (-1.93, 1.93, "|a| <= 1.93 rad/s^2"),
    "ego_yaw_rate": (-0.95, 0.95, "|w| <= 0.95 rad/s"),
}
DRIVING_DIRECTION_COMPLIANCE_THRESHOLD_M = 2.0
TTC_LEAST_MIN_S = 0.95
VIOLATION_SERIES = (  # scored metric, parquet with its per-step series, (lower, upper) of a compliant value
    ("drivable_area_compliance", "corners_in_drivable_area", 1.0, None),
    ("driving_direction_compliance", "driving_direction_compliance", -DRIVING_DIRECTION_COMPLIANCE_THRESHOLD_M, None),
    ("time_to_collision_within_bound", "time_to_collision_within_bound", TTC_LEAST_MIN_S, None),
    ("speed_limit_compliance", "speed_limit_compliance", None, 0.0),
)
TEXT_AS_PRINTED = ("scenario_type",)  # columns the pages print with str()


def scenario_rows(group_dir):
    """token -> aggregator row (score + per-metric values); {} for a run that was never scored."""
    try:
        csv = nuplan_run_layout.aggregated_metrics_csv(group_dir)
    except FileNotFoundError as error:
        print(f"[render_obs_html] no aggregator table, pages named by token only: {error}")
        return {}
    # round_trip: the numbers as written. pandas 3.0.3's default parser reads 0.9500000000000001 as 0.95, the cluster's
    # pandas 3.1.0 exactly, and the page data must not depend on which pandas runs (tests/spc/test_nuplan_page_data.py)
    agg = pd.read_csv(csv, float_precision="round_trip")
    per_scenario = agg[(agg["scenario_type"] != "final_score") & (agg["scenario"] != agg["scenario_type"])]
    return {str(row["scenario"]): row for _, row in per_scenario.iterrows()}


def first_out_of_bounds(values, lower=None, upper=None):
    """-> first index with value < lower or value > upper, None when every value is within bounds."""
    values = np.asarray(values, dtype=np.float64)
    outside = np.zeros(values.shape, dtype=bool)
    if lower is not None:
        outside |= values < lower
    if upper is not None:
        outside |= values > upper
    hits = np.flatnonzero(outside)
    return int(hits[0]) if hits.size else None


def violation_steps(group_dir):
    """token -> {scored metric: first violating step} from the per-step time series nuPlan writes per metric."""
    metrics_dir = nuplan_run_layout.metrics_dir(group_dir)
    out = {}
    for metric, parquet_name, lower, upper in VIOLATION_SERIES:
        parquet_path = metrics_dir / f"{parquet_name}.parquet"
        if not parquet_path.exists():
            continue
        for _, r in pd.read_parquet(parquet_path).iterrows():
            values = r["time_series_values"]
            step = None if values is None else first_out_of_bounds(values, lower, upper)
            if step is not None:
                out.setdefault(str(r["scenario_name"]), {})[metric] = step
    return out


def comfort_failures(group_dir):
    """token -> [{metric, min, max, bound, step}, ...]: nuPlan's own out-of-bound comfort sub-metrics (the reference
    formatted each into its panel line here; spc_cosim_pages does)."""
    metrics_dir = nuplan_run_layout.metrics_dir(group_dir)
    out = {}
    for name, (lower, upper, bound_label) in COMFORT_BOUNDS.items():
        f = metrics_dir / f"{name}.parquet"
        if not f.exists():
            continue
        df = pd.read_parquet(f)
        flag = [c for c in df.columns if c.endswith("within_bounds_stat_value")]
        if not flag:
            continue
        for _, r in df[~df[flag[0]].astype(bool)].iterrows():
            step = first_out_of_bounds(r["time_series_values"], lower, upper)
            out.setdefault(str(r["scenario_name"]), []).append({
                "metric": name,
                "min": float(r[f"min_{name}_stat_value"]),
                "max": float(r[f"max_{name}_stat_value"]),
                "bound": bound_label,
                "step": step,
            })
    return out


def selected_tokens(rows, max_score, metrics):
    return {
        token for token, row in rows.items() if row["score"] < max_score or any(row[metric] < 1.0 for metric in metrics)
    }


def page_token(page_path):
    """-> scenario token of a rendered page: the last underscore-separated part of its name."""
    return Path(page_path).stem.rsplit("_", 1)[-1]


def json_row(row):
    """An aggregator row as page_data.json holds it: text as text, the columns the pages print as str(), else float."""
    return {
        str(column): str(value) if column in TEXT_AS_PRINTED else value if isinstance(value, str) else float(value)
        for column, value in row.items()
    }


def page_data(group_dir):
    return {
        "rows": {token: json_row(row) for token, row in scenario_rows(group_dir).items()},
        "violation_steps": violation_steps(group_dir),
        "comfort": comfort_failures(group_dir),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("group_dir")
    args = parser.parse_args()
    obs_dir = Path(args.group_dir) / "obs_html"
    if not obs_dir.is_dir():  # the planner wrote no replay
        raise SystemExit(f"no obs_html/*{REPLAY_SUFFIX} or rendered pages under {args.group_dir}")
    data = page_data(args.group_dir)
    (obs_dir / PAGE_DATA_FILE).write_text(json.dumps(data, sort_keys=True))


if __name__ == "__main__":
    main()
