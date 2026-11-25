"""Goldens of the AlpaSim runs' replay pages (spc_cosim_pages --alpasim, src/cosim/alpasim_pages.hpp;
tests/cosim/test_alpasim_pages.cpp): the reference's scripts/eval/render_alpasim_obs_html.py on a synthetic tidied run.

eval/ no longer holds render_alpasim_obs_html.py and render_obs_html.py (spc_cosim_pages replaced them on 2026-11-24):
they run here from a temporary copy of eval/ with the files put back from the reference checkout at
eval/REFERENCE_COMMIT's commit (tools/reference_cosim.py). The run folder (build_run) is what
scripts/slurm/eval_alpasim.sh leaves before the pages once tidied: details/ with AlpaSim's results-summary.json, its
per-step metrics (metrics_unprocessed.parquet, the real table's columns) and eval-config.yaml, and obs_html/ with the
driver's replays. Its scenes: a pass, an at-fault collision (front) that stops scoring, offroad and the distance limit
stopping scoring together, a failed rollout with a failure text that needs escaping, slow progress with a collision
only after scoring stopped, a scene whose metrics table holds 3 rows more than its replay's frames (steps before the
handover), one whose replay is gone and whose older page under another name is the source, a replay AlpaSim never
scored, and a page that is no scene's. eval/scripts/eval/alpasim_page_data.py writes its page_data.json first, as the
job does.

Run with the reference venv (pandas, pyarrow; eval/'s simulator binding built for it, as tools/run_eval_tests.sh does):

    cd /home/jaeger/ordnung/internal/self_play_cpp && PYTHONDONTWRITEBYTECODE=1 \\
        /home/jaeger/ordnung/internal/PufferDrive/.venv/bin/python -B tools/export_alpasim_page_goldens.py \\
        [--reference <reference checkout>]

Writes only into tests/golden/alpasim/ of this repository:
    pages_input/         the run folder, page_data.json included, before rendering
    pages_expected.txt   what render_alpasim_obs_html.py makes of it, rendered three times in a row (RENDERS): its
                         printed lines (the folder as ${RUN}), every file of obs_html/ after each render (size, CRC32),
                         and the panel it put after the <body> of each page
"""

import argparse
import base64
import contextlib
import importlib.util
import io
import json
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
import reference_cosim  # tools/reference_cosim.py: eval/ with the reference's files put back

GOLDEN_DIR = REPO_ROOT / "tests" / "golden" / "alpasim"
INPUT_DIR = "pages_input"
RUN_PLACEHOLDER = "${RUN}"
FRAMES = 120
AGENTS = 2
AGENT_FIELDS = 6
METRIC_FIELDS = 18


def scene(number):
    return f"clipgt-{number:08x}-1111-2222-3333-444444444444"


PASS, AT_FAULT, OFFROAD, FAILED, SLOW, HANDOVER, NO_REPLAY, UNSCORED = (scene(n) for n in range(1, 9))
OLD_PAGE = f"s0.50_OFF_{NO_REPLAY}.html"  # an earlier render under the score of then
OTHER_PAGE = "notes_for_the_run.html"
CRITERIA = {
    "collision_at_fault": "no front/lateral contact & <none> at fault",
    "offroad": "stays on 'drivable' area",
    "left_corridor_laterally": "within the corridor",
}
RENDERS = (  # (name, arguments after the run folder): every scene, the job's default, then the failed ones by hand
    ("all", ["--select", "all", "--workers", "3"]),
    ("imperfect", ["--select", "imperfect", "--prune", "--workers", "2"]),
    ("failed", ["--select", "failed", "--workers", "1"]),
)


def replay(clipgt):
    """A replay as viz._pack_replay_binary packs it: the ego on a line, one partner far away."""
    from opengigaflow import viz

    seed = int(clipgt[7:15], 16)
    agents = np.zeros((FRAMES, AGENTS, AGENT_FIELDS), np.float32)
    frame = np.arange(FRAMES, dtype=np.float32)
    agents[:, 0, 0] = np.float32(seed) + np.float32(0.5) * frame
    agents[:, 0, 1] = np.float32(-seed) + np.float32(0.25) * frame
    agents[:, 1, 0] = 5000.0
    metrics = np.zeros((FRAMES, AGENTS, METRIC_FIELDS), np.float32)
    road = np.arange(12, dtype=np.float32).reshape(4, 3)
    header = {"version": 1, "dt": 0.1, "frames": FRAMES}  # the pages take the frame count from the header
    return viz._pack_replay_binary(header, {"road_points": road, "agent_f32": agents, "metrics_f32": metrics})


def minimal_page(path, payload):
    """A page as only its payload chunks matter to the renderer: two chunks (3 bytes split off the front)."""
    chunks = [payload[:3], payload[3:]]
    body = "\n".join(f'<script type="application/octet-stream" class="payload-chunk">{base64.b64encode(c).decode()}</script>'
                     for c in chunks)
    path.write_text(f"<html><body>\n{body}\n</body></html>\n")


def summary_row(clipgt, score, status, failure, score_metrics, metrics):
    full_metrics = {"collision_any": 0.0, "collision_front": 0.0, "collision_lateral": 0.0, "collision_rear": 0.0,
                    "wrong_lane": 0.0, "dist_traveled_m": 151.4, "gt_dist_traveled_m": 160.5,
                    "dist_to_gt_trajectory": 0.85, "lateral_dist_to_gt_trajectory": 0.25}
    full_metrics.update(metrics)
    full_score = {"collision_at_fault": 0.0, "offroad": 0.0, "left_corridor_laterally": 0.0, "progress_score": 1.0,
                  "progress_clipped_rel": 0.95}
    full_score.update(score_metrics)
    return {"clipgt_id": clipgt, "rollout_id": f"rollout-{clipgt[7:15]}", "score": score, "status": status,
            "failure_reason": failure, "metrics": full_metrics, "score_metrics": full_score}


def series_rows(clipgt, rollout_id, length, events):
    """The per-step table of one rollout: every series 0 except events {series: [(row, value), ...]};
    eval_relevant from row 2 on, dist_to_gt_trajectory 1.0."""
    rows = []
    timestamps = [1_000_000 + 100_000 * k for k in range(length)]
    names = ("collision_any", "collision_front", "collision_lateral", "collision_rear", "offroad",
             "left_corridor_laterally", "wrong_lane", "eval_relevant", "dist_to_gt_trajectory", "progress")
    for name in names:
        values = np.zeros(length)
        if name == "eval_relevant":
            values[2:] = 1.0
        if name == "dist_to_gt_trajectory":
            values[:] = 1.0
        for row, value in events.get(name, ()):
            values[row] = value
        rows.append({"name": name, "timestamps_us": timestamps, "values": values.tolist(), "clipgt_id": clipgt,
                     "rollout_id": rollout_id})
    return rows


def build_run(run):
    obs_dir, details = run / "obs_html", run / "details"
    obs_dir.mkdir(parents=True)
    details.mkdir()
    rows = [
        summary_row(PASS, 1.0, "pass", None, {}, {}),
        summary_row(AT_FAULT, 0.0, "pass", "", {"collision_at_fault": 1.0}, {"collision_any": 1.0, "collision_front": 1.0}),
        summary_row(OFFROAD, 0.25, "pass", None, {"offroad": 1.0, "progress_score": 0.5, "progress_clipped_rel": 0.4},
                    {"dist_to_gt_trajectory": 4.75}),
        summary_row(FAILED, 0.0, "fail", "rollout <timeout> & 'stalled'", {"progress_score": 0.0, "progress_clipped_rel": 0.0},
                    {"dist_traveled_m": 0.0}),
        summary_row(SLOW, 0.6, "pass", None, {"progress_score": 0.6, "progress_clipped_rel": 0.48}, {"collision_rear": 1.0}),
        summary_row(HANDOVER, 0.0, "pass", None, {"collision_at_fault": 1.0, "left_corridor_laterally": 1.0},
                    {"collision_any": 1.0, "collision_lateral": 1.0, "wrong_lane": 1.0}),
        summary_row(NO_REPLAY, 0.4, "pass", None, {"offroad": 1.0, "progress_score": 0.7, "progress_clipped_rel": 0.56}, {}),
    ]
    summary = {"schema_version": 1, "scene_score_enabled": True, "rollouts": rows, "metrics_results": [],
               "score_criteria": CRITERIA}
    (details / "results-summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    (details / "eval-config.yaml").write_text("aggregation_modifiers:\n  max_dist_to_gt_trajectory: 4.0\nscene_score: {}\n")
    events = {
        PASS: (FRAMES, {}),
        AT_FAULT: (FRAMES, {"collision_any": [(30, 1.0)], "collision_front": [(30, 1.0)], "wrong_lane": [(80, 1.0)]}),
        OFFROAD: (FRAMES, {"offroad": [(45, 1.0)], "dist_to_gt_trajectory": [(45, 4.5), (46, 5.0)]}),
        FAILED: (FRAMES, {}),
        SLOW: (FRAMES, {"dist_to_gt_trajectory": [(50, 4.2)], "collision_rear": [(1, 1.0), (110, 1.0)],
                        "collision_any": [(110, 1.0)]}),
        HANDOVER: (FRAMES + 3, {"collision_any": [(1, 1.0), (60, 1.0)], "collision_lateral": [(1, 1.0), (60, 1.0)],
                                "left_corridor_laterally": [(2, 1.0)], "wrong_lane": [(70, 1.0)]}),
        NO_REPLAY: (FRAMES, {"offroad": [(15, 1.0)]}),
    }
    table = []
    for clipgt, (length, scene_events) in events.items():
        table += series_rows(clipgt, f"rollout-{clipgt[7:15]}", length, scene_events)
    table += series_rows(AT_FAULT, "rollout-retried", FRAMES, {"offroad": [(3, 1.0)]})  # another rollout of the scene
    frame = pd.DataFrame(table).explode(["timestamps_us", "values"], ignore_index=True)
    frame["timestamps_us"] = frame["timestamps_us"].astype("int64")
    frame["values"] = frame["values"].astype("float64")
    frame.to_parquet(details / "metrics_unprocessed.parquet", index=False)
    for clipgt in (PASS, AT_FAULT, OFFROAD, FAILED, SLOW, HANDOVER, UNSCORED):
        (obs_dir / f"{clipgt}.replay.zlib").write_bytes(replay(clipgt))
    (obs_dir / f"{PASS}.html").write_text("<html><body>the driver's own page</body></html>\n")  # replaced by the render
    minimal_page(obs_dir / OLD_PAGE, replay(NO_REPLAY))
    (obs_dir / OTHER_PAGE).write_text("<html><body>no scene's page</body></html>\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--reference", default=str(reference_cosim.DEFAULT_REFERENCE_ROOT))
    args = parser.parse_args()
    work = Path(tempfile.mkdtemp(prefix="alpasim_page_goldens_")).resolve()
    try:
        tree = reference_cosim.materialize(args.reference, work / "eval",
                                           files=reference_cosim.ALPASIM_PAGES_REFERENCE_FILES)
        sys.path[:0] = [str(tree), str(tree / "scripts" / "eval")]
        run = work / "run"
        build_run(run)
        subprocess.run([sys.executable, "-B", str(REPO_ROOT / "eval/scripts/eval/alpasim_page_data.py"), str(run)],
                       check=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
        input_dir = GOLDEN_DIR / INPUT_DIR
        if input_dir.exists():
            shutil.rmtree(input_dir)
        shutil.copytree(run, input_dir)
        print(f"wrote {input_dir}")

        spec = importlib.util.spec_from_file_location("render_alpasim_obs_html",
                                                      tree / "scripts/eval/render_alpasim_obs_html.py")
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
            sys.argv = ["render_alpasim_obs_html.py", str(run), *arguments]
            try:
                with contextlib.redirect_stdout(output):
                    render.main()
            finally:
                sys.argv = argv
            lines.append(f"render {name} " + " ".join(arguments))
            lines += ["stdout " + line.replace(str(run), RUN_PLACEHOLDER) for line in output.getvalue().splitlines()]
            for path in sorted((run / "obs_html").iterdir()):
                data = path.read_bytes()
                lines.append(f"file {path.name} {len(data)} {zlib.crc32(data):08x}")
            for page in sorted(panels):
                lines.append(f"panel {page} {panels[page]}")
        (GOLDEN_DIR / "pages_expected.txt").write_text("\n".join(lines) + "\nend\n")
        print(f"wrote {GOLDEN_DIR / 'pages_expected.txt'}")
    finally:
        shutil.rmtree(work)


if __name__ == "__main__":
    main()
