"""scripts/ensure_pt_checkpoint.sh: the step that turns the C++ trainer's .safetensors checkpoint into the .pt file
every evaluation loads."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch


EVAL_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = EVAL_ROOT.parent
SCRIPT = EVAL_ROOT / "scripts" / "ensure_pt_checkpoint.sh"
sys.path.insert(0, str(REPO_ROOT / "tools"))
import convert_checkpoint  # noqa: E402  (tools/convert_checkpoint.py: writes the trainer's file format)


def run_script(pt_path, venv=sys.prefix):
    environment = {key: value for key, value in os.environ.items() if key != "VENV"}
    if venv is not None:
        environment["VENV"] = str(venv)
    return subprocess.run(["bash", str(SCRIPT), str(pt_path)], env=environment, capture_output=True, text=True)


@pytest.fixture
def state_dict():
    generator = torch.Generator().manual_seed(3)
    return {
        "actor_backbone.ego_encoder.0.weight": torch.randn(4, 3, generator=generator),
        "actor_backbone.ego_encoder.1.weight": torch.randn(4, generator=generator),
        "critic_head.2.bias": torch.randn(1, generator=generator),
    }


def write_trainer_checkpoint(run_dir, state_dict):
    path = run_dir / "final_model.safetensors"
    convert_checkpoint.write_safetensors(
        str(path), list(state_dict.items()), {"design.trunk_activation": "relu", "design.encoder_norm": "rms_norm"}
    )
    return path


def test_the_pt_file_is_written_once_and_holds_the_same_tensors(tmp_path, state_dict):
    write_trainer_checkpoint(tmp_path, state_dict)
    pt_path = tmp_path / "final_model.pt"

    first = run_script(pt_path)
    assert first.returncode == 0, first.stdout + first.stderr
    assert "identical: 3 tensors" in first.stdout  # the bit-for-bit comparison with the source ran
    loaded = torch.load(pt_path, weights_only=True)
    assert list(loaded) == list(state_dict)
    assert all(torch.equal(loaded[key], value) and loaded[key].dtype == value.dtype for key, value in state_dict.items())

    written_at = pt_path.stat().st_mtime_ns
    second = run_script(pt_path)
    assert second.returncode == 0 and "is current" in second.stdout
    assert pt_path.stat().st_mtime_ns == written_at


@pytest.mark.parametrize("safetensors_age_seconds", [-3600, 3600], ids=["older_source", "newer_source"])
def test_another_safetensors_file_replaces_the_pt_file(tmp_path, state_dict, safetensors_age_seconds):
    """The tensors decide, not the files' times: a checkpoint copied over this one (cp -p, rsync -t, tar) is older
    than the .pt file that was written from the one it replaced."""
    safetensors_path = write_trainer_checkpoint(tmp_path, state_dict)
    pt_path = tmp_path / "final_model.pt"
    assert run_script(pt_path).returncode == 0

    changed = {key: value + 1.0 for key, value in state_dict.items()}
    write_trainer_checkpoint(tmp_path, changed)
    source_time = pt_path.stat().st_mtime_ns + safetensors_age_seconds * 1_000_000_000
    os.utime(safetensors_path, ns=(source_time, source_time))
    result = run_script(pt_path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "is written again" in result.stdout and "bytes differ" in result.stdout
    loaded = torch.load(pt_path, weights_only=True)
    assert all(torch.equal(loaded[key], value) for key, value in changed.items())


def test_the_pt_file_of_a_shared_network_holds_the_backbone_twice_and_stays_current(tmp_path, state_dict):
    """design.shared_network=true: the trainer stores the one backbone once, the .pt file holds it as the policy's
    state_dict does (critic_backbone.* = actor_backbone.*), and the comparison reads the source that way."""
    convert_checkpoint.write_safetensors(
        str(tmp_path / "final_model.safetensors"),
        list(state_dict.items()),
        {"design.trunk_activation": "relu", "design.shared_network": "true"},
    )
    pt_path = tmp_path / "final_model.pt"
    first = run_script(pt_path)
    assert first.returncode == 0, first.stdout + first.stderr
    assert "identical: 5 tensors" in first.stdout  # the 2 backbone tensors twice, the head's once
    loaded = torch.load(pt_path, weights_only=True)
    assert list(loaded) == [
        "actor_backbone.ego_encoder.0.weight",
        "actor_backbone.ego_encoder.1.weight",
        "critic_backbone.ego_encoder.0.weight",
        "critic_backbone.ego_encoder.1.weight",
        "critic_head.2.bias",
    ]
    for name in ("ego_encoder.0.weight", "ego_encoder.1.weight"):
        assert torch.equal(loaded[f"critic_backbone.{name}"], state_dict[f"actor_backbone.{name}"])

    written_at = pt_path.stat().st_mtime_ns
    second = run_script(pt_path)
    assert second.returncode == 0 and "is current" in second.stdout, second.stdout + second.stderr
    assert pt_path.stat().st_mtime_ns == written_at


def test_a_pt_file_with_the_same_tensors_is_kept_whoever_wrote_it(tmp_path, state_dict):
    safetensors_path = write_trainer_checkpoint(tmp_path, state_dict)
    pt_path = tmp_path / "final_model.pt"
    torch.save(dict(state_dict), pt_path)
    older = safetensors_path.stat().st_mtime_ns - 3600 * 1_000_000_000
    os.utime(pt_path, ns=(older, older))  # older than its source: the time rule would have rewritten it
    content = pt_path.read_bytes()
    result = run_script(pt_path)
    assert result.returncode == 0 and "is current" in result.stdout, result.stdout + result.stderr
    assert pt_path.read_bytes() == content and pt_path.stat().st_mtime_ns == older


def test_an_unreadable_pt_file_is_written_again(tmp_path, state_dict):
    write_trainer_checkpoint(tmp_path, state_dict)
    pt_path = tmp_path / "final_model.pt"
    pt_path.write_bytes(b"half a file")
    result = run_script(pt_path)
    assert result.returncode == 0, result.stdout + result.stderr
    loaded = torch.load(pt_path, weights_only=True)
    assert all(torch.equal(loaded[key], value) for key, value in state_dict.items())


def test_a_checkpoint_of_the_reference_is_left_alone(tmp_path, state_dict):
    """No .safetensors neighbour: the .pt file is the run's own checkpoint (or missing, which the caller reports)."""
    pt_path = tmp_path / "final_model.pt"
    torch.save(state_dict, pt_path)
    content = pt_path.read_bytes()
    result = run_script(pt_path)
    assert result.returncode == 0 and result.stdout == ""
    assert pt_path.read_bytes() == content
    assert run_script(tmp_path / "missing.pt").returncode == 0
    assert not (tmp_path / "missing.pt").exists()


def test_wrong_calls_fail(tmp_path, state_dict):
    write_trainer_checkpoint(tmp_path, state_dict)
    assert run_script(tmp_path / "final_model.safetensors").returncode != 0  # the argument is the .pt path
    without_environment = run_script(tmp_path / "final_model.pt", venv=None)
    assert without_environment.returncode != 0 and "VENV" in without_environment.stderr
    assert not (tmp_path / "final_model.pt").exists()


def test_a_broken_safetensors_file_leaves_no_pt_file(tmp_path):
    (tmp_path / "final_model.safetensors").write_bytes(b"not a checkpoint")
    result = run_script(tmp_path / "final_model.pt")
    assert result.returncode != 0
    assert not (tmp_path / "final_model.pt").exists()


def test_a_broken_safetensors_file_fails_next_to_a_pt_file_too(tmp_path, state_dict):
    """The .pt file may be of the checkpoint the broken file replaced: the evaluation must not start from it."""
    pt_path = tmp_path / "final_model.pt"
    torch.save(dict(state_dict), pt_path)
    (tmp_path / "final_model.safetensors").write_bytes(b"not a checkpoint")
    assert run_script(pt_path).returncode != 0
