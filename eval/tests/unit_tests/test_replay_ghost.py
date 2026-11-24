"""Explicit ghost (logged/human trajectory) in interactive replays: the encoder override.

Adapted: the reference's case of nuplan_bridge.logged_ego_boxes went with the planner's numeric half (spc_nuplan_server
puts the logged ego into the bin frame; tests/cosim/test_nuplan_planner.cpp checks the replay's ghost chunk)."""

import numpy as np
import pytest
from replay_fixtures import blank_replay

from opengigaflow import viz


FRAMES, AGENT_CAP = 6, 3


def _replay(ghost=None):
    replay = blank_replay(FRAMES, AGENT_CAP)
    if ghost is not None:
        replay["ghost_f32"] = ghost
    return replay


def _scenario_with_logged_agent():
    return {
        "num_total_agents": AGENT_CAP,
        "active_agent_indices": [0],
        "agents": [
            {
                "log_trajectory_x": list(range(FRAMES)),
                "log_trajectory_y": [0.0] * FRAMES,
                "log_heading": [0.0] * FRAMES,
                "log_valid": [1] * FRAMES,
                "sim_length": 4.0,
                "sim_width": 2.0,
            }
        ],
    }


def _ghost_values():
    ghost = np.zeros((FRAMES, 1, 5), np.float32)
    ghost[:, 0, 0] = np.arange(FRAMES) * 10.0
    ghost[:, 0, 1] = 7.0
    ghost[:, 0, 2] = 0.5
    ghost[:, 0, 3] = 5.0
    ghost[:, 0, 4] = 2.3
    return ghost


def test_explicit_ghost_overrides_scenario_log(tmp_path):
    path = tmp_path / "a.replay.zlib"
    ghost = _ghost_values()
    viz.save_interactive_replay_zlib(_scenario_with_logged_agent(), _replay(ghost), str(path))
    _, chunks = viz.read_replay_zlib(path)
    assert np.array_equal(chunks["ghost_f32"], ghost)


def test_scenario_log_still_used_without_explicit_ghost(tmp_path):
    path = tmp_path / "b.replay.zlib"
    viz.save_interactive_replay_zlib(_scenario_with_logged_agent(), _replay(), str(path))
    _, chunks = viz.read_replay_zlib(path)
    assert np.array_equal(chunks["ghost_f32"][:, 0, 0], np.arange(FRAMES, dtype=np.float32))
    assert np.all(chunks["ghost_f32"][:, 0, 4] == 2.0)


def test_explicit_ghost_shape_mismatch_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="ghost_f32 shape"):
        viz.save_interactive_replay_zlib({}, _replay(_ghost_values()[:2]), str(tmp_path / "c.replay.zlib"))
