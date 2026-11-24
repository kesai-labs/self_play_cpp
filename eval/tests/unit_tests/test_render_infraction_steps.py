"""Infraction -> replay step links in the obs replay panels of the nuPlan renderer, and viz.py's replay files.

Not in the reference: the tests of the CARLA renderer (render_carla_obs_html.py: infractions placed at the nearest
ego frame or the telemetry's red-light step, the ego marks, the town-offset fallback) are gone with it; its C++
port spc_cosim_pages is checked against its output in tests/cosim (test_cosim_pages)."""

import sys

import numpy as np
import pandas as pd
import render_obs_html as nuplan_render
from replay_fixtures import blank_replay

from opengigaflow import viz


FRAMES, AGENT_CAP = 3000, 3


def _replay(ego_xy, collision_frames=()):
    replay = blank_replay(FRAMES, AGENT_CAP)
    replay["agent_f32"][:, 0, :2] = ego_xy
    replay["metrics_f32"][list(collision_frames), 0, nuplan_render.COLLISION_METRIC_IDX] = 1.0
    return replay


def _straight_ego_xy():
    return np.column_stack([0.5 * np.arange(FRAMES), np.full(FRAMES, 100.0)])


def test_read_replay_zlib_chunk_subset_matches_full_read(tmp_path):
    path = tmp_path / "route.replay.zlib"
    viz.save_interactive_replay_zlib({}, _replay(_straight_ego_xy(), collision_frames=(7,)), str(path))
    header_full, chunks_full = viz.read_replay_zlib(path)
    header_part, chunks_part = viz.read_replay_zlib(path, chunk_names=("agent_f32", "metrics_f32"))
    assert header_part == header_full
    assert set(chunks_part) == {"agent_f32", "metrics_f32"}
    for name, arr in chunks_part.items():
        assert np.array_equal(arr, chunks_full[name])
    assert chunks_full["agent_f32"].nbytes > viz.REPLAY_HEADER_PROBE_BYTES


def _write_series(metrics_dir, name, values, extra=None):
    row = {"scenario_name": "tok", "time_series_values": None if values is None else np.asarray(values, np.float64)}
    row.update(extra or {})
    pd.DataFrame([row]).to_parquet(metrics_dir / f"{name}.parquet")


def test_nuplan_violation_steps_from_metric_series(tmp_path):
    metrics_dir = tmp_path / "simulation" / "closed_loop" / "2026.01.01.00.00.00" / "metrics"
    metrics_dir.mkdir(parents=True)
    _write_series(metrics_dir, "corners_in_drivable_area", [1.0, 1.0, 0.0, 0.0])
    _write_series(metrics_dir, "driving_direction_compliance", [0.0, -1.0, -3.0])
    _write_series(metrics_dir, "time_to_collision_within_bound", [np.inf, 2.0, 0.9])
    _write_series(metrics_dir, "speed_limit_compliance", [0.0, 0.0, 0.0, 0.4])
    assert nuplan_render.violation_steps(str(tmp_path)) == {
        "tok": {
            "drivable_area_compliance": 2,
            "driving_direction_compliance": 2,
            "time_to_collision_within_bound": 2,
            "speed_limit_compliance": 3,
        }
    }


def test_nuplan_violation_steps_skip_compliant_and_missing_series(tmp_path):
    metrics_dir = tmp_path / "simulation" / "closed_loop" / "2026.01.01.00.00.00" / "metrics"
    metrics_dir.mkdir(parents=True)
    _write_series(metrics_dir, "speed_limit_compliance", [0.0, 0.0])
    _write_series(metrics_dir, "corners_in_drivable_area", None)
    assert nuplan_render.violation_steps(str(tmp_path)) == {}


def test_nuplan_comfort_failures_carry_first_out_of_bound_step(tmp_path):
    metrics_dir = tmp_path / "simulation" / "closed_loop" / "2026.01.01.00.00.00" / "metrics"
    metrics_dir.mkdir(parents=True)
    stats = {
        "abs_ego_lon_jerk_within_bounds_stat_value": False,
        "min_ego_lon_jerk_stat_value": 1.0,
        "max_ego_lon_jerk_stat_value": 5.0,
    }
    _write_series(metrics_dir, "ego_lon_jerk", [1.0, 5.0, 1.0], stats)
    comfort = nuplan_render.comfort_failures(str(tmp_path))
    assert comfort == {
        "tok": [f"ego_lon_jerk 1.00..5.00 (bound |j| <= 4.13 m/s^3) &middot; {nuplan_render.step_link(1)}"]
    }


def test_nuplan_replay_collision_step(tmp_path):
    path = tmp_path / "tok.replay.zlib"
    viz.save_interactive_replay_zlib({}, _replay(np.zeros((FRAMES, 2)), collision_frames=(40, 41)), str(path))
    assert nuplan_render.replay_collision_step(str(path)) == 40
    viz.save_interactive_replay_zlib({}, _replay(np.zeros((FRAMES, 2))), str(path))
    assert nuplan_render.replay_collision_step(str(path)) is None


def test_nuplan_score_panel_links_violated_metrics_only():
    row = pd.Series(
        {metric: 1.0 for metric, _, _ in nuplan_render.SCORED_METRICS} | {"score": 0.4, "scenario_type": "t"}
    )
    row["speed_limit_compliance"] = 0.8
    row[nuplan_render.COLLISION_METRIC] = 0.0
    steps = {"speed_limit_compliance": 12, nuplan_render.COLLISION_METRIC: 40, "drivable_area_compliance": 3}
    panel = nuplan_render.score_panel("tok", row, [], steps)
    assert 'onclick="step=12;' in panel
    assert 'onclick="step=40;' in panel and "(shadow env flag)" in panel
    assert 'onclick="step=3;' not in panel


def _aggregator_csv(group_dir, scenarios):
    """scenarios: token -> (score, at-fault collision value); every other scored metric compliant."""
    sim = group_dir / "simulation" / "closed_loop" / "2026.01.01.00.00.00"
    (sim / "aggregator_metric").mkdir(parents=True, exist_ok=True)
    (sim / "metrics").mkdir(exist_ok=True)
    table = []
    for token, (score, collision) in scenarios.items():
        row = {"scenario": token, "log_name": "log", "scenario_type": "turn", "score": score}
        row.update({metric: 1.0 for metric, _, _ in nuplan_render.SCORED_METRICS})
        row[nuplan_render.COLLISION_METRIC] = collision
        table.append(row)
    table.append({"scenario": "final_score", "scenario_type": "final_score", "score": 0.5})
    pd.DataFrame(table).to_csv(sim / "aggregator_metric" / "closed_loop_weighted_average_metrics_2026.csv", index=False)


def test_page_payload_matches_the_replay_file(tmp_path):
    replay_path = tmp_path / "tok.replay.zlib"
    viz.save_interactive_replay_zlib({}, _replay(_straight_ego_xy(), collision_frames=(7,)), str(replay_path))
    page = tmp_path / "tok.html"
    viz.render_interactive_replay_zlib(str(replay_path), str(page))
    assert viz.read_replay_source(page) == replay_path.read_bytes()
    header, chunks = viz.read_replay_zlib(page, chunk_names=("metrics_f32",))
    header_from_file, chunks_from_file = viz.read_replay_zlib(replay_path)
    assert header == header_from_file
    assert np.array_equal(chunks["metrics_f32"], chunks_from_file["metrics_f32"])
    assert nuplan_render.replay_collision_step(page) == 7


def test_render_prune_deletes_every_replay_and_pages_re_render_from_themselves(tmp_path, monkeypatch):
    colliding, clean = "aaaa0000000000ad", "aaaa00000000900d"
    obs_dir = tmp_path / "obs_html"
    obs_dir.mkdir()
    _aggregator_csv(tmp_path, {colliding: (0.0, 0.0), clean: (1.0, 1.0)})
    for token in (colliding, clean):
        replay = _replay(np.zeros((FRAMES, 2)), collision_frames=(40,))
        viz.save_interactive_replay_zlib({}, replay, str(obs_dir / f"{token}.replay.zlib"))
    argv = ["render_obs_html", str(tmp_path), "--max-score", "0", "--metric", nuplan_render.COLLISION_METRIC, "--prune"]
    monkeypatch.setattr(sys, "argv", argv)
    nuplan_render.main()
    page = obs_dir / f"s0.00_COL_turn_{colliding}.html"
    assert sorted(p.name for p in obs_dir.iterdir()) == ["index.html", page.name]
    assert nuplan_render.replay_sources(obs_dir) == {colliding: page}
    assert nuplan_render.replay_collision_step(page) == 40
    payload = viz.read_replay_source(page)
    nuplan_render.main()
    assert sorted(p.name for p in obs_dir.iterdir()) == ["index.html", page.name]
    assert viz.read_replay_source(page) == payload
    assert 'onclick="step=40;' in page.read_text()
