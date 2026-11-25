"""What the replay pages of a tidied AlpaSim run read from AlpaSim's parquet metrics, for spc_cosim_pages --alpasim.

Not in the reference: its scripts/eval/render_alpasim_obs_html.py read the metrics and rendered the pages in one
script (with opengigaflow's viz.py and the simulator binding); since 2026-11-24 spc_cosim_pages --alpasim
(src/cosim/alpasim_pages.hpp of the repository) renders, and this step reads what C++ cannot (parquet, with pandas, in
AlpaSim's own environment) with that script's own functions, into <run>/obs_html/page_data.json:
    {"stop_gt_dist_m": eval-config.yaml's aggregation_modifiers.max_dist_to_gt_trajectory,
     "timelines": {clipgt: {"length": the rollout's per-step rows,
                            "start": the first eval-relevant row (length: none),
                            "stop": the row scoring stopped at (null: it never stopped),
                            "stop_reasons": why it stopped,
                            "scored": {series: first row > 0 inside the scoring window},
                            "after": {series: first row > 0 after it}}}}
The rows are the metrics table's (render_alpasim_obs_html.scoring_timeline's `wide`); the pages subtract
length - frames of the scene's replay, as that function did. Scenes are those of results-summary.json with per-step
metrics for their rollout.
    <AlpaSim's python> scripts/eval/alpasim_page_data.py <run dir>
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

SCORED_METRICS = ("collision_at_fault", "offroad", "left_corridor_laterally")
UNSCORED_SERIES = ("collision_any", "collision_front", "collision_lateral", "collision_rear", "wrong_lane")
PER_STEP_SERIES = (
    "collision_any",
    "collision_front",
    "collision_lateral",
    "collision_rear",
    "offroad",
    "left_corridor_laterally",
    "wrong_lane",
    "eval_relevant",
    "dist_to_gt_trajectory",
)
PAGE_DATA = "page_data.json"


def run_layout(run_dir):
    """-> (obs_html/, results-summary.json, metrics_unprocessed.parquet, eval-config.yaml) of a tidied run."""
    obs_dir, details_dir = run_dir / "obs_html", run_dir / "details"
    if not obs_dir.is_dir():
        raise SystemExit(f"no obs_html/ under {run_dir}")
    summary_path = details_dir / "results-summary.json"
    if not summary_path.is_file():
        raise SystemExit(f"no {summary_path}: the run has not been scored or tidied (tidy_alpasim_run.py)")
    return obs_dir, summary_path, details_dir / "metrics_unprocessed.parquet", details_dir / "eval-config.yaml"


def scene_rows(summary_path):
    """-> {clipgt: results-summary rollout row}."""
    summary = json.loads(summary_path.read_text())
    rows = {}
    for row in summary["rollouts"]:
        if row["clipgt_id"] in rows:
            raise SystemExit(f"{row['clipgt_id']} has several rollouts; the scene's single replay cannot be paired")
        rows[row["clipgt_id"]] = row
    return rows


def max_gt_dist_m(eval_config_path):
    return float(yaml.safe_load(eval_config_path.read_text())["aggregation_modifiers"]["max_dist_to_gt_trajectory"])


def scene_series(metrics_path, rows):
    """clipgt -> its rollout's per-step metrics (PER_STEP_SERIES rows of metrics_unprocessed.parquet)."""
    df = pd.read_parquet(metrics_path, columns=["name", "timestamps_us", "values", "clipgt_id", "rollout_id"])
    df = df[df["name"].isin(PER_STEP_SERIES)]
    series = {}
    for (clipgt, rollout_id), scene_df in df.groupby(["clipgt_id", "rollout_id"]):
        if clipgt in rows and rows[clipgt]["rollout_id"] == rollout_id:
            series[clipgt] = scene_df
    return series


def scoring_rows(df, stop_gt_dist_m):
    """render_alpasim_obs_html.scoring_timeline before its `- offset`: the same rows of the same table."""
    wide = df.pivot(index="timestamps_us", columns="name", values="values").sort_index()
    wide["collision_at_fault"] = ((wide["collision_front"] > 0) | (wide["collision_lateral"] > 0)).astype(np.float64)
    relevant = np.flatnonzero(wide["eval_relevant"].to_numpy() > 0)
    start = int(relevant[0]) if relevant.size else len(wide)
    stop_events = {
        "collision": wide["collision_any"].to_numpy() > 0,
        "offroad": wide["offroad"].to_numpy() > 0,
        f">= {stop_gt_dist_m:g} m from the gt trajectory": wide["dist_to_gt_trajectory"].to_numpy() >= stop_gt_dist_m,
    }
    stop_hits = np.flatnonzero(np.logical_or.reduce(list(stop_events.values())) & (np.arange(len(wide)) >= start))
    stop = int(stop_hits[0]) if stop_hits.size else len(wide) - 1
    timeline = {"length": len(wide), "start": start, "stop": None, "stop_reasons": [], "scored": {}, "after": {}}
    if stop_hits.size:
        timeline["stop"] = stop
        timeline["stop_reasons"] = [reason for reason, hits in stop_events.items() if hits[stop]]
    for name in SCORED_METRICS + UNSCORED_SERIES:
        hits = np.flatnonzero(wide[name].to_numpy() > 0)
        inside, later = hits[(hits >= start) & (hits <= stop)], hits[hits > stop]
        if inside.size:
            timeline["scored"][name] = int(inside[0])
        if later.size:
            timeline["after"][name] = int(later[0])
    return timeline


def page_data(run_dir):
    obs_dir, summary_path, metrics_path, eval_config_path = run_layout(run_dir)
    rows = scene_rows(summary_path)
    stop_gt_dist_m = max_gt_dist_m(eval_config_path)
    series = scene_series(metrics_path, rows)
    timelines = {clipgt: scoring_rows(df, stop_gt_dist_m) for clipgt, df in sorted(series.items())}
    return obs_dir, {"stop_gt_dist_m": stop_gt_dist_m, "timelines": timelines}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run_dir", type=Path, help="output dir of 7_eval_alpasim.sh, tidied (obs_html/ and details/)")
    args = parser.parse_args()
    obs_dir, data = page_data(args.run_dir)
    (obs_dir / PAGE_DATA).write_text(json.dumps(data, sort_keys=True) + "\n")
    print(f"[alpasim_page_data] {len(data['timelines'])} scenes -> {obs_dir / PAGE_DATA}")


if __name__ == "__main__":
    main()
