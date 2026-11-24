"""viz.py's replay files, as the replay pages read them: a replay read through only some chunks, a page's payload.

Not in the reference: the tests of the CARLA renderer (render_carla_obs_html.py: infractions placed at the nearest
ego frame or the telemetry's red-light step, the ego marks, the town-offset fallback) are gone with it; its C++
port spc_cosim_pages is checked against its output in tests/cosim (test_cosim_pages). So are those of the nuPlan
renderer (render_obs_html.py: score panels, violation steps, the shadow env's collision step, pruning): its C++ port
spc_cosim_pages --nuplan is checked against its output in tests/cosim (test_nuplan_pages), and the functions that
read nuPlan's metric files, kept in scripts/eval/nuplan_page_data.py, in tests/spc/test_nuplan_page_data.py."""

import numpy as np
from opengigaflow import viz
from replay_fixtures import blank_replay

FRAMES, AGENT_CAP = 3000, 3
COLLISION_METRIC_IDX = viz.METRIC_LABELS.index("collision")


def _replay(ego_xy, collision_frames=()):
    replay = blank_replay(FRAMES, AGENT_CAP)
    replay["agent_f32"][:, 0, :2] = ego_xy
    replay["metrics_f32"][list(collision_frames), 0, COLLISION_METRIC_IDX] = 1.0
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
    assert int(np.flatnonzero(chunks["metrics_f32"][:, 0, COLLISION_METRIC_IDX] > 0)[0]) == 7
