"""Goldens of the nuPlan runs' replay pages (spc_cosim_pages --nuplan, src/cosim/nuplan_pages.hpp;
tests/cosim/test_nuplan_pages.cpp): the reference's scripts/eval/render_obs_html.py on a synthetic group folder.

eval/ no longer holds render_obs_html.py (spc_cosim_pages --nuplan replaced it on 2026-11-24): it runs here from a
temporary copy of eval/ with the file put back from the reference checkout at eval/REFERENCE_COMMIT's commit
(tools/reference_cosim.py). The group folder (build_group) is nuPlan's simulation tree as scripts/slurm/eval_nuplan.sh leaves
it before the pages: the aggregator's table (with the real one's columns, empty cells where nuPlan leaves them
empty), the metric files the script reads (the real files' columns), and obs_html/ with the planner's replays. Its
scenarios: an at-fault collision the shadow env flagged, a collision it never flagged, comfort failures with and
without an out-of-bound step, a passing one, one without a score, one whose replay is gone and whose older page under
another name is the source, a replay nuPlan never scored, a selected token without a replay, and a page that is no
scenario's. eval/scripts/eval/nuplan_page_data.py writes its page_data.json first, as the job does.

Run with the reference venv (pandas, pyarrow; eval/'s simulator binding built for it, as tools/run_eval_tests.sh does):

    cd /home/jaeger/ordnung/internal/self_play_cpp && PYTHONDONTWRITEBYTECODE=1 \\
        /home/jaeger/ordnung/internal/PufferDrive/.venv/bin/python -B tools/export_nuplan_page_goldens.py \\
        [--reference <reference checkout>]

Writes only into tests/golden/nuplan/ of this repository:
    pages_input/         the group folder, page_data.json included, before rendering
    pages_expected.txt   what render_obs_html.py makes of it, rendered three times in a row (RENDERS) as the job and a
                         re-render by hand would: its printed lines (the folder as ${GROUP}), every file of obs_html/
                         after each render (size, CRC32), and the panel it put after the <body> of each page
"""

import argparse
import base64
import contextlib
import importlib.util
import io
import os
import shutil
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "tools"))
import reference_cosim  # noqa: E402  (tools/reference_cosim.py: eval/ with the reference's files put back)

GOLDEN_DIR = REPO_ROOT / "tests" / "golden" / "nuplan"
INPUT_DIR = "pages_input"
GROUP_PLACEHOLDER = "${GROUP}"
SIMULATION_DIR = "simulation/closed_loop_reactive_agents_opengigaflow/2026.11.24.10.00.00"
AGGREGATOR_CSV = "closed_loop_reactive_agents_opengigaflow_weighted_average_metrics_2026.11.24.10.00.00.csv"
FRAMES = 150
AGENTS = 3
AGENT_FIELDS = 6
METRIC_FIELDS = 18  # len(viz.METRIC_LABELS); "collision" is the first
COLUMNS = (  # the real aggregator table's columns, in its order
    "scenario", "log_name", "scenario_type", "num_scenarios", "planner_name", "aggregator_type",
    "corners_in_drivable_area", "drivable_area_compliance", "driving_direction_compliance", "ego_is_comfortable",
    "ego_is_making_progress", "ego_jerk", "ego_lane_change", "ego_lat_acceleration", "ego_lon_acceleration",
    "ego_lon_jerk", "ego_progress_along_expert_route", "ego_yaw_acceleration", "ego_yaw_rate",
    "no_ego_at_fault_collisions", "speed_limit_compliance", "time_to_collision_within_bound", "score",
)
SCORED = ("drivable_area_compliance", "driving_direction_compliance", "ego_is_comfortable", "ego_is_making_progress",
          "ego_progress_along_expert_route", "no_ego_at_fault_collisions", "speed_limit_compliance",
          "time_to_collision_within_bound")
UNSCORED_TOKEN = "2a00b8d4f6c30006"  # a replay without an aggregator row
ABSENT_TOKEN = "3b00c9e507d40007"  # selected by --tokens, no replay
NAN_TOKEN = "1f00a7c3e5b20004"
# token -> (scenario type, the scored metrics that are not 1.0, score; "" = an empty cell)
SCENARIOS = {
    "1f00a7c3e5b20001": ("starting_left_turn", {"no_ego_at_fault_collisions": "0.0", "time_to_collision_within_bound": "0.0",
                                                "ego_progress_along_expert_route": "0.8123456789012345"}, "0.0"),
    "1f00a7c3e5b20002": ("high_magnitude_speed", {"speed_limit_compliance": "0.8", "ego_is_comfortable": "0.0",
                                                  "ego_progress_along_expert_route": "0.95"}, "0.8512345678901234"),
    "1f00a7c3e5b20003": ("low_magnitude_speed", {"ego_progress_along_expert_route": "0.8"}, "0.9500000000000001"),
    NAN_TOKEN: ("stationary_in_traffic", {"drivable_area_compliance": ""}, ""),
    "1f00a7c3e5b20005": ("near_multiple_vehicles", {"drivable_area_compliance": "0.0", "driving_direction_compliance": "0.5",
                                                    "ego_is_making_progress": "0.0"}, "0.0"),
    "1f00a7c3e5b20006": ("following_lane_with_lead", {"no_ego_at_fault_collisions": "0.5"}, "0.4"),
}
COLLISION_FRAMES = {"1f00a7c3e5b20001": (37, 38, 90)}  # the shadow env's ego collision flags of a replay
NO_REPLAY = "1f00a7c3e5b20005"  # its replay is gone; an older page under another name holds it
OLD_PAGE = f"s0.60_DIR_old_type_{NO_REPLAY}.html"
SERIES = {  # metric file -> token -> per-step values (render_obs_html.VIOLATION_SERIES)
    "corners_in_drivable_area": {NO_REPLAY: [1.0, 1.0, 1.0, 0.0, 0.0], "1f00a7c3e5b20003": [1.0, 1.0], NAN_TOKEN: None},
    "driving_direction_compliance": {NO_REPLAY: [0.0] * 20 + [-2.5], "1f00a7c3e5b20002": [0.0, -1.0, -2.0]},
    "time_to_collision_within_bound": {"1f00a7c3e5b20001": [float("inf")] * 35 + [0.5]},
    "speed_limit_compliance": {"1f00a7c3e5b20002": [0.0] * 12 + [0.4, 0.0]},
}
COMFORT = {  # metric file -> token -> (within bounds, min, max, per-step values)
    "ego_lon_jerk": {"1f00a7c3e5b20002": (False, -2.71828, 5.25, [1.0] * 5 + [5.25, 1.0]),
                     "1f00a7c3e5b20003": (True, -1.0, 1.0, [0.5])},
    "ego_yaw_rate": {"1f00a7c3e5b20002": (False, -0.125, 0.875, [0.5, 0.875])},  # flagged, yet no step leaves the bound
    "ego_lon_acceleration": {"1f00a7c3e5b20006": (False, float("nan"), 2.5, [2.5])},
}
RENDERS = (  # (name, arguments after the group folder): every scenario, the job's failures, then infractions by hand
    ("all", ["--max-score", "1.01", "--tokens", NAN_TOKEN, UNSCORED_TOKEN, ABSENT_TOKEN, "--workers", "3"]),
    ("failures", ["--max-score", "0.9", "--prune", "--workers", "2"]),
    ("infractions", ["--max-score", "0", "--prune", "--metric", "no_ego_at_fault_collisions", "--metric",
                     "drivable_area_compliance", "--metric", "driving_direction_compliance", "--metric",
                     "ego_is_making_progress", "--workers", "1"]),
)


def write_bytes(name, data):
    path = GOLDEN_DIR / name
    path.write_bytes(data)
    print(f"wrote {path} ({len(data)} bytes)")


def replay(token):
    """A replay as viz._pack_replay_binary packs it: the ego on a line, two partners far away, the collision flags."""
    from opengigaflow import viz

    seed = int(token[-2:], 16)
    agents = np.zeros((FRAMES, AGENTS, AGENT_FIELDS), np.float32)
    frame = np.arange(FRAMES, dtype=np.float32)
    agents[:, 0, 0] = np.float32(seed) + np.float32(0.5) * frame
    agents[:, 0, 1] = np.float32(-seed) + np.float32(0.25) * frame
    agents[:, 1:, 0] = 5000.0
    metrics = np.zeros((FRAMES, AGENTS, METRIC_FIELDS), np.float32)
    metrics[list(COLLISION_FRAMES.get(token, ())), 0, 0] = 1.0
    metrics[:, 1, 0] = 1.0  # a partner's collisions are not the ego's
    road = np.arange(12, dtype=np.float32).reshape(4, 3)
    return viz._pack_replay_binary({"version": 1, "dt": 0.1}, {"road_points": road, "agent_f32": agents, "metrics_f32": metrics})


def minimal_page(path, payload):
    """A page as only its payload chunks matter to the renderer: two chunks (3 bytes split off the front)."""
    chunks = [payload[:3], payload[3:]]
    body = "\n".join(f'<script type="application/octet-stream" class="payload-chunk">{base64.b64encode(c).decode()}</script>'
                     for c in chunks)
    path.write_text(f"<html><body>\n{body}\n</body></html>\n")


def aggregator_csv():
    """The aggregator's table as nuPlan writes it: the scenarios, a row per scenario type, the final score."""
    lines = [",".join(COLUMNS)]
    for token, (scenario_type, values, score) in SCENARIOS.items():
        row = {name: "" for name in COLUMNS}
        row.update(scenario=token, log_name=f"2021.06.08.14.14.51_veh-35_{token[-5:]}", scenario_type=scenario_type,
                   planner_name="OpenGigaFlowPlanner", aggregator_type="weighted_average", score=score)
        row.update({metric: "1.0" for metric in SCORED})
        row.update(values)
        lines.append(",".join(row[name] for name in COLUMNS))
    for scenario_type in sorted({entry[0] for entry in SCENARIOS.values()}):
        row = {name: "" for name in COLUMNS}
        row.update(scenario=scenario_type, scenario_type=scenario_type, num_scenarios="1.0",
                   planner_name="OpenGigaFlowPlanner", aggregator_type="weighted_average", score="0.5")
        row.update({metric: "0.75" for metric in SCORED})
        lines.append(",".join(row[name] for name in COLUMNS))
    row = {name: "" for name in COLUMNS}
    row.update(scenario="final_score", scenario_type="final_score", num_scenarios="6.0",
               planner_name="OpenGigaFlowPlanner", aggregator_type="weighted_average", score="0.5")
    lines.append(",".join(row[name] for name in COLUMNS))
    return "\n".join(lines) + "\n"


def series_frame(name, rows):
    """A metric file with the real file's leading columns, one row per scenario."""
    return pd.DataFrame([
        {"log_name": "log", "scenario_name": token, "scenario_type": "t", "planner_name": "OpenGigaFlowPlanner",
         "metric_computator": name, "metric_statistics_name": name, **extra,
         "time_series_unit": "unit", "time_series_values": None if values is None else np.asarray(values, np.float64)}
        for token, values, extra in rows
    ])


def build_group(group):
    simulation = group / SIMULATION_DIR
    (simulation / "aggregator_metric").mkdir(parents=True)
    (simulation / "metrics").mkdir()
    (simulation / "aggregator_metric" / AGGREGATOR_CSV).write_text(aggregator_csv())
    for name, rows in SERIES.items():
        frame = series_frame(name, [(token, values, {f"{name}_stat_value": 1.0}) for token, values in rows.items()])
        frame.to_parquet(simulation / "metrics" / f"{name}.parquet")
    for name, rows in COMFORT.items():
        frame = series_frame(name, [
            (token, values, {f"max_{name}_stat_value": high, f"min_{name}_stat_value": low,
                             f"abs_{name}_within_bounds_stat_value": within})
            for token, (within, low, high, values) in rows.items()
        ])
        frame.to_parquet(simulation / "metrics" / f"{name}.parquet")
    obs = group / "obs_html"
    obs.mkdir()
    for token in [*SCENARIOS, UNSCORED_TOKEN]:
        if token != NO_REPLAY:
            (obs / f"{token}.replay.zlib").write_bytes(replay(token))
    minimal_page(obs / OLD_PAGE, replay(NO_REPLAY))
    (obs / "notes.html").write_text("<html><body>not a scenario's page</body></html>\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--reference", default=str(reference_cosim.DEFAULT_REFERENCE_ROOT))
    args = parser.parse_args()
    work = Path(tempfile.mkdtemp(prefix="nuplan_page_goldens_")).resolve()
    try:
        tree = reference_cosim.materialize(args.reference, work / "eval", files=reference_cosim.NUPLAN_PAGES_REFERENCE_FILES)
        sys.path[:0] = [str(tree), str(tree / "scripts" / "eval")]
        group = work / "group"
        build_group(group)
        subprocess.run([sys.executable, "-B", str(tree / "scripts/eval/nuplan_page_data.py"), str(group)], check=True,
                       env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
        input_dir = GOLDEN_DIR / INPUT_DIR
        if input_dir.exists():
            shutil.rmtree(input_dir)
        shutil.copytree(group, input_dir)
        print(f"wrote {input_dir}")

        spec = importlib.util.spec_from_file_location("render_obs_html", tree / "scripts/eval/render_obs_html.py")
        render = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(render)
        panels = {}
        original_render_page = render.render_page

        def recording_render_page(zlib_path, html_path, panel):
            panels[Path(html_path).name] = panel
            original_render_page(zlib_path, html_path, panel)

        render.render_page = recording_render_page
        lines = []
        for name, arguments in RENDERS:
            panels.clear()
            output = io.StringIO()
            argv = sys.argv
            sys.argv = ["render_obs_html.py", str(group), *arguments]
            try:
                with contextlib.redirect_stdout(output):
                    render.main()
            finally:
                sys.argv = argv
            lines.append(f"render {name} " + " ".join(arguments))
            lines += ["stdout " + line.replace(str(group), GROUP_PLACEHOLDER) for line in output.getvalue().splitlines()]
            for path in sorted((group / "obs_html").iterdir()):
                data = path.read_bytes()
                lines.append(f"file {path.name} {len(data)} {zlib.crc32(data):08x}")
            for page in sorted(panels):
                lines.append(f"panel {page} {panels[page]}")
        write_bytes("pages_expected.txt", ("\n".join(lines) + "\nend\n").encode())
    finally:
        shutil.rmtree(work)


if __name__ == "__main__":
    main()
