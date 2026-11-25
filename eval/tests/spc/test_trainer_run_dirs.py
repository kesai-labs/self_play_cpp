"""Run directories of this repository's C++ trainer as the evaluation reads them: config.yaml (the reference's
settings) plus config_full.yaml (those and the trainer's own sections), and a state_dict checkpoint.

Covers arch.apply_trainer_extensions, the two readers that call it (arch.load_checkpoint_config for the co-simulations
and the AlpaSim teacher, evaluation_utils.load_checkpoint_architecture for rl.py), the config schema, and one
evaluation end to end that builds its policy from such a directory.
"""

import copy
import inspect
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import torch
import yaml
from torch import nn

import opengigaflow
from opengigaflow import rl
from opengigaflow.config_schema import normalize_opengigaflow_config
from opengigaflow.ocean import torch as drive_torch
from opengigaflow.ocean.cosim import arch
from opengigaflow.ocean.drive.drive import Drive
from opengigaflow.ocean.evaluation_utils import evaluation_utils as drive_benchmark
from tests.eval import test_eval as reference_eval_test


EVAL_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(EVAL_ROOT.parent / "tools"))
import convert_checkpoint  # noqa: E402  (tools/convert_checkpoint.py: writes the trainer's file format)

BENCHMARK_NAME = "carla_test"
POLICY_SECTION = {"encoder_layer_norm": True, "backbone_activation": "relu", "fused_slot_encoder": True}
# config.yaml and config_full.yaml of the trainer's three network designs, written by the trainer's own config writer:
# tests/config/test_trainer_config.cpp (the_config_files_of_a_run_are_the_golden_files) fails when they are not what
# it writes today. The tests below read them the way the reference's tooling does.
GOLDEN_CONFIG_ROOT = Path(__file__).resolve().parents[3] / "tests" / "golden" / "config"
# design -> (the policy settings an evaluation must end up with, the settings that differ from the reference's defaults)
TRAINER_DESIGNS = {
    "reference_design": (
        {"backbone_activation": "gelu", "encoder_norm": "layer_norm", "fp32_heads": True, "shared_network": False},
        {},
    ),
    "second_design": (
        {"backbone_activation": "relu", "encoder_norm": "rms_norm", "fp32_heads": True, "shared_network": False},
        {"policy.backbone_activation": "relu"},
    ),
    "second_design_bf16_heads": (
        {"backbone_activation": "relu", "encoder_norm": "rms_norm", "fp32_heads": False, "shared_network": False},
        {"policy.backbone_activation": "relu", "policy.fp32_heads": False, "train.tf32": True},
    ),
    # one backbone for actor and critic: config.yaml is the one of second_design_bf16_heads (the setting is not one
    # of the reference's), the difference lies in config_full.yaml alone
    "second_design_bf16_heads_shared": (
        {"backbone_activation": "relu", "encoder_norm": "rms_norm", "fp32_heads": False, "shared_network": True},
        {"policy.backbone_activation": "relu", "policy.fp32_heads": False, "train.tf32": True},
    ),
}
# Settings of the reference's resolved config that the trainer's config.yaml does not carry: two env settings and
# policy.encoder_norm and policy.shared_network exist only in the schema (not in the reference's YAML, which the
# trainer's settings mirror; the latter two are the trainer's extensions and live in config_full.yaml), and the three
# sections are the reference launcher's own. An evaluation reads the policy section and the env keys that Drive
# accepts, nothing else.
NOT_IN_THE_TRAINERS_CONFIG = {
    "env.eval_mode",
    "env.max_scenarios_per_batch",
    "policy.encoder_norm",
    "policy.shared_network",
    "eval",
    "no_model_upload",
    "git",
}
TRAINER_SECTIONS = ("vec", "env", "policy", "train")  # the sections of the reference's config that the trainer has


def write_run_configs(run_dir, policy_section, extensions):
    """config.yaml and, when extensions is not None, config_full.yaml as the trainer writes them."""
    run_dir.mkdir(exist_ok=True)
    config = {"policy_name": "Drive", "env": {"dt": 0.1}, "policy": dict(policy_section)}
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    if extensions is not None:
        full_config = {**copy.deepcopy(config), "extensions": dict(extensions), "runtime": {"profile": False}}
        (run_dir / "config_full.yaml").write_text(yaml.safe_dump(full_config, sort_keys=False))
    return run_dir / "config.yaml"


def test_a_reference_run_has_no_extensions(tmp_path):
    config_path = write_run_configs(tmp_path, POLICY_SECTION, extensions=None)
    assert arch.load_checkpoint_config(config_path)["policy"] == POLICY_SECTION


@pytest.mark.parametrize("encoder_norm", ["layer_norm", "rms_norm"])
def test_the_trainers_extensions_reach_the_policy_settings(tmp_path, encoder_norm):
    config_path = write_run_configs(tmp_path, POLICY_SECTION, {"encoder_norm": encoder_norm})
    config = arch.load_checkpoint_config(config_path)
    assert config["policy"] == {**POLICY_SECTION, "encoder_norm": encoder_norm}
    assert "extensions" not in config and "runtime" not in config  # config.yaml stays the source of everything else


def test_the_checkpoint_one_level_below_the_run_finds_the_extensions(tmp_path):
    """models/model_*.pt: checkpoint_config_path returns the run's config.yaml, whose neighbour is config_full.yaml."""
    write_run_configs(tmp_path, POLICY_SECTION, {"encoder_norm": "rms_norm"})
    (tmp_path / "models").mkdir()
    checkpoint_path = tmp_path / "models" / "model_opengigaflow_000250.pt"
    checkpoint_path.write_bytes(b"")
    config = arch.load_checkpoint_config(arch.checkpoint_config_path(checkpoint_path))
    assert config["policy"]["encoder_norm"] == "rms_norm"


@pytest.mark.parametrize("shared_network", [False, True])
def test_the_shared_network_extension_reaches_the_policy_settings(tmp_path, shared_network):
    extensions = {"encoder_norm": "rms_norm", "shared_network": shared_network}
    config_path = write_run_configs(tmp_path, POLICY_SECTION, extensions)
    assert arch.load_checkpoint_config(config_path)["policy"] == {**POLICY_SECTION, **extensions}


@pytest.mark.parametrize("shared_network", [False, True])
def test_the_reference_s_own_shared_network_setting_stays_retired(tmp_path, shared_network):
    """policy.shared_network in config.yaml is a setting the reference removed: a run of the reference that carries
    it is read as before (dropped when false, refused when true), whatever the trainer's extension of that name does."""
    config_path = write_run_configs(tmp_path, {**POLICY_SECTION, "shared_network": shared_network}, extensions=None)
    if shared_network:
        with pytest.raises(ValueError, match="policy.shared_network=True; that feature was removed"):
            arch.load_checkpoint_config(config_path)
    else:
        assert arch.load_checkpoint_config(config_path)["policy"] == POLICY_SECTION


def test_an_extension_the_evaluation_does_not_implement_is_refused(tmp_path):
    extensions = {"encoder_norm": "rms_norm", "shared_network": True, "trunk_width": 2048}
    config_path = write_run_configs(tmp_path, POLICY_SECTION, extensions)
    expected_message = (
        r"trainer extension.*trunk_width.*does not implement.*"
        r"known: encoder_norm, shared_network, fp8_emulation, fp8_gradient_format, fp8_kernels, fp8_scaling"
    )
    with pytest.raises(ValueError, match=expected_message):
        arch.load_checkpoint_config(config_path)


@pytest.mark.parametrize("fp8_emulation, fp8_kernels, fp8_scaling",
                         [("disabled", "emulated", "tensor"), ("forward", "emulated", "tensor"),
                          ("all", "emulated", "tensor"), ("all", "native", "tensor"), ("all", "native", "block"),
                          ("all", "native", "tensor_sticky"), ("all", "native", "nvfp4")])
def test_the_fp8_emulation_is_known_and_is_no_policy_setting(tmp_path, fp8_emulation, fp8_kernels, fp8_scaling):
    """The trainer's FP8 emulation (whether it ran natively, with which scales) says how the training computed. An
    evaluation computes the same network with bf16 products, so the four keys must be accepted (every run of the
    trainer writes them) and must not reach the policy, whose class has no such keywords."""
    policy_extensions = {"encoder_norm": "rms_norm", "shared_network": True}
    extensions = {**policy_extensions, "fp8_emulation": fp8_emulation, "fp8_gradient_format": "e5m2",
                  "fp8_kernels": fp8_kernels, "fp8_scaling": fp8_scaling}
    config_path = write_run_configs(tmp_path, POLICY_SECTION, extensions)
    assert arch.load_checkpoint_config(config_path)["policy"] == {**POLICY_SECTION, **policy_extensions}
    assert not set(arch.TRAINER_NUMERICS_EXTENSIONS) & set(arch.TRAINER_POLICY_EXTENSIONS)


def test_config_files_of_two_runs_are_refused(tmp_path):
    config_path = write_run_configs(tmp_path, POLICY_SECTION, {"encoder_norm": "rms_norm"})
    other_policy = {**POLICY_SECTION, "backbone_activation": "gelu"}
    (tmp_path / "config.yaml").write_text(yaml.safe_dump({"policy_name": "Drive", "env": {}, "policy": other_policy}))
    with pytest.raises(ValueError, match="name different policies"):
        arch.load_checkpoint_config(config_path)


def test_an_empty_config_full_is_refused(tmp_path):
    """A run directory whose config_full.yaml was never filled must not read as a run without extensions."""
    config_path = write_run_configs(tmp_path, POLICY_SECTION, {"encoder_norm": "rms_norm"})
    (tmp_path / "config_full.yaml").write_text("")
    with pytest.raises(ValueError, match="holds no settings"):
        arch.load_checkpoint_config(config_path)


def flat_settings(config):
    """{"section.key": value} for the settings in sections, {"key": value} for the ones outside."""
    flat = {}
    for name, value in config.items():
        if isinstance(value, dict):
            flat.update({f"{name}.{key}": inner for key, inner in value.items()})
        else:
            flat[name] = value
    return flat


@pytest.mark.parametrize("design", sorted(TRAINER_DESIGNS))
def test_the_trainers_own_config_files_read_as_the_reference_reads_its_own(design):
    """Every setting in the trainer's config.yaml is one the reference has, PyYAML gives it the type the reference
    has for it (the trainer once wrote train.adam_eps as 1e-08, a string for PyYAML), and its value is the
    reference's default unless the design changes it."""
    policy_settings, changed_settings = TRAINER_DESIGNS[design]
    config_path = GOLDEN_CONFIG_ROOT / design / "config.yaml"
    written = flat_settings(yaml.safe_load(config_path.read_text()))
    reference_config = rl.load_config("opengigaflow", overrides=[])
    is_section = {name: isinstance(value, dict) for name, value in reference_config.items()}
    launcher_sections = {name for name in reference_config if is_section[name] and name not in TRAINER_SECTIONS}
    reference = flat_settings({name: value for name, value in reference_config.items() if name not in launcher_sections})

    assert set(written) <= set(reference), sorted(set(written) - set(reference))
    assert (set(reference) - set(written)) | launcher_sections == NOT_IN_THE_TRAINERS_CONFIG
    wrong_types = {
        name: (value, reference[name])
        for name, value in written.items()
        if value is not None and reference[name] is not None and type(value) is not type(reference[name])
    }
    assert wrong_types == {}
    assert {name: value for name, value in written.items() if value != reference[name]} == changed_settings

    # the two env settings the trainer does not write have Drive's own defaults in the reference's config, so a
    # co-simulation, which takes the env settings from the checkpoint's config alone, builds the same environment
    drive_parameters = inspect.signature(Drive.__init__).parameters
    for name in ("eval_mode", "max_scenarios_per_batch"):
        assert drive_parameters[name].default == reference_config["env"][name]

    # what an evaluation takes from the run: config.yaml plus the extensions of config_full.yaml
    config = arch.load_checkpoint_config(config_path)
    assert {name: config["policy"][name] for name in policy_settings} == policy_settings
    full_config = yaml.safe_load((GOLDEN_CONFIG_ROOT / design / "config_full.yaml").read_text())
    assert set(full_config) - set(config) == {"extensions", "runtime"}
    # the trainer writes every extension: the model's, each a policy setting of the same name and value, and those
    # that say how it computed, which no golden design changes: the trainer's defaults (PyYAML must read "disabled"
    # as that word: "off" would be a boolean; fp8_scaling's default is tensor_sticky since 2026-11-25)
    extensions = full_config["extensions"]
    assert set(extensions) == set(arch.TRAINER_POLICY_EXTENSIONS) | set(arch.TRAINER_NUMERICS_EXTENSIONS)
    assert {name: extensions[name] for name in arch.TRAINER_POLICY_EXTENSIONS} == {
        name: policy_settings[name] for name in arch.TRAINER_POLICY_EXTENSIONS
    }
    assert {name: extensions[name] for name in arch.TRAINER_NUMERICS_EXTENSIONS} == {
        "fp8_emulation": "disabled",
        "fp8_gradient_format": "e5m2",
        "fp8_kernels": "emulated",
        "fp8_scaling": "tensor_sticky",
    }
    assert config["policy"]["shared_network"] is policy_settings["shared_network"]
    merged = copy.deepcopy(reference_config)
    merged["policy"].update(config["policy"])
    merged["env"].update({name: value for name, value in config["env"].items() if name in drive_parameters})
    merged["train"]["tf32"] = config["train"]["tf32"]
    normalized = normalize_opengigaflow_config(merged, "test")  # the reference's schema accepts the settings
    assert {name: normalized["policy"][name] for name in policy_settings} == policy_settings


def test_the_schema_knows_the_encoder_norm():
    args = rl.load_config("opengigaflow", overrides=[])
    assert args["policy"]["encoder_norm"] == "layer_norm"  # the default, absent from the YAML
    args["policy"]["encoder_norm"] = "rms_norm"
    assert normalize_opengigaflow_config(args, "test")["policy"]["encoder_norm"] == "rms_norm"
    args["policy"]["encoder_norm"] = "batch_norm"
    with pytest.raises(opengigaflow.APIUsageError, match="encoder_norm"):
        normalize_opengigaflow_config(args, "test")


def test_the_schema_knows_the_shared_network():
    args = rl.load_config("opengigaflow", overrides=[])
    assert args["policy"]["shared_network"] is False  # the default, absent from the YAML
    args["policy"]["shared_network"] = True
    assert normalize_opengigaflow_config(args, "test")["policy"]["shared_network"] is True
    args["policy"]["shared_network"] = "sometimes"
    with pytest.raises(opengigaflow.APIUsageError, match="shared_network"):
        normalize_opengigaflow_config(args, "test")


# ---- one evaluation end to end from a run directory of the second design (ReLU trunk, RMSNorm encoders)


def build_policy(args):
    """The network of args on a throwaway single-process env (the policy class reads the observation layout)."""
    vecenv = opengigaflow.vector.make(Drive, env_kwargs=dict(args["env"]), backend="Serial", num_envs=1, seed=1)
    try:
        return getattr(drive_torch, args["policy_name"])(vecenv.driver_env, **args["policy"])
    finally:
        vecenv.close()


def write_second_design_run(output_root, fp32_heads=True, shared_network=False):
    """A run directory as the C++ trainer leaves it, with randomly initialised weights, and the arguments of a small
    self-play evaluation of it on the CPU. With shared_network the run has the trainer's model file (the backbone
    once, design.shared_network=true), and its .pt file is written by the evaluation jobs' conversion step."""
    benchmark_config_path = reference_eval_test._write_benchmark_config(
        output_root / "benchmark.yaml",
        name=BENCHMARK_NAME,
        map_dir=reference_eval_test.CARLA_MAP_DIR,
        simulation_mode="gigaflow",
        num_maps=reference_eval_test.CARLA_MAP_COUNT,
        num_scenarios=reference_eval_test.CARLA_SCENARIO_COUNT,
        scenario_length=reference_eval_test.CARLA_SCENARIO_LENGTH,
        max_agents_per_env=8,
        control_mode="control_vehicles",
    )
    args = reference_eval_test._standalone_eval_args(benchmark_config_path)
    args["policy"]["backbone_activation"] = "relu"
    args["policy"]["fp32_heads"] = fp32_heads

    # config.yaml holds the reference's settings only: no extensions, and fused_slot_encoder as the trainer writes it
    run_config = json.loads(json.dumps(args))
    del run_config["policy"]["encoder_norm"]
    del run_config["policy"]["shared_network"]
    assert run_config["policy"]["fused_slot_encoder"] is True
    run_dir = output_root / "run"
    run_dir.mkdir()
    (run_dir / "config.yaml").write_text(yaml.safe_dump(run_config))
    extensions = {"encoder_norm": "rms_norm", "shared_network": shared_network}
    full_config = {**run_config, "extensions": extensions, "runtime": {"profile": False}}
    (run_dir / "config_full.yaml").write_text(yaml.safe_dump(full_config))

    torch.manual_seed(11)
    policy = build_policy({**args, "policy": {**args["policy"], **extensions}})
    pt_path = run_dir / "final_model.pt"
    if shared_network:
        model_tensors = [
            (key, value) for key, value in policy.state_dict().items() if not key.startswith("critic_backbone.")
        ]
        model_metadata = {
            "design.trunk_activation": "relu",
            "design.encoder_norm": "rms_norm",
            "design.shared_network": "true",
        }
        convert_checkpoint.write_safetensors(str(run_dir / "final_model.safetensors"), model_tensors, model_metadata)
        converted = subprocess.run(
            ["bash", str(EVAL_ROOT / "scripts" / "ensure_pt_checkpoint.sh"), str(pt_path)],
            env={**os.environ, "VENV": sys.prefix},
            capture_output=True,
            text=True,
        )
        assert converted.returncode == 0, converted.stdout + converted.stderr
    else:
        torch.save(policy.state_dict(), pt_path)
    args["load_model_path"] = str(pt_path)
    return {"args": args, "run_dir": run_dir, "output_root": output_root, "state_dict": policy.state_dict()}


@pytest.fixture(scope="module")
def second_design_run(tmp_path_factory):
    return write_second_design_run(tmp_path_factory.mktemp("second_design"))


def test_load_checkpoint_architecture_applies_the_extensions(second_design_run):
    merged, config_path = drive_benchmark.load_checkpoint_architecture(second_design_run["args"])
    assert config_path == str(second_design_run["run_dir"] / "config.yaml")
    assert merged["policy"]["encoder_norm"] == "rms_norm"
    assert merged["policy"]["backbone_activation"] == "relu"


def test_an_evaluation_builds_the_second_design_from_the_run_directory(second_design_run, monkeypatch):
    loaded_policies = []
    original_load_policy = rl.load_policy

    def recording_load_policy(*load_args, **load_kwargs):
        policy = original_load_policy(*load_args, **load_kwargs)
        loaded_policies.append(policy)
        return policy

    monkeypatch.setattr(rl, "load_policy", recording_load_policy)
    results = rl.eval(
        env_name="opengigaflow",
        args=copy.deepcopy(second_design_run["args"]),
        eval_output_dir=str(second_design_run["output_root"]),
        eval_output_subdir="second_design",
        benchmark_names=BENCHMARK_NAME,
    )

    assert len(loaded_policies) == 1
    policy = rl.base_policy(loaded_policies[0])
    for backbone in (policy.actor_backbone, policy.critic_backbone):
        assert type(backbone.lane_encoder[1]) is nn.RMSNorm
        assert type(backbone.ego_encoder[1]) is nn.RMSNorm
        assert backbone.fused_slot_encoder is False
        assert all(type(module) is nn.ReLU for module in backbone.backbone[0::2])
    loaded = policy.state_dict()
    assert list(loaded) == list(second_design_run["state_dict"])
    assert all(torch.equal(loaded[key].cpu(), value) for key, value in second_design_run["state_dict"].items())

    output_dir = second_design_run["output_root"] / BENCHMARK_NAME / "second_design"
    metrics = pd.read_csv(output_dir / "episode_metrics.csv")
    assert len(metrics) == reference_eval_test.CARLA_SCENARIO_COUNT
    assert len(results[BENCHMARK_NAME]["episodes"]) == reference_eval_test.CARLA_SCENARIO_COUNT
    resolved = yaml.safe_load((output_dir / "resolved_benchmark.yaml").read_text())
    assert resolved["args"]["policy"]["encoder_norm"] == "rms_norm"  # the record of what was evaluated


def test_an_evaluation_without_config_full_refuses_the_rms_norm_checkpoint(second_design_run, tmp_path):
    """Without config_full.yaml the run reads as the reference's design; the checkpoint must then not load."""
    stripped_run_dir = tmp_path / "run"
    stripped_run_dir.mkdir()
    for file_name in ("config.yaml", "final_model.pt"):
        (stripped_run_dir / file_name).write_bytes((second_design_run["run_dir"] / file_name).read_bytes())
    args = copy.deepcopy(second_design_run["args"])
    args["load_model_path"] = str(stripped_run_dir / "final_model.pt")
    with pytest.raises(RuntimeError, match=r"Missing key\(s\) in state_dict"):
        rl.eval(
            env_name="opengigaflow",
            args=args,
            eval_output_dir=str(tmp_path),
            eval_output_subdir="stripped",
            benchmark_names=BENCHMARK_NAME,
        )


# ---- bf16 heads (policy.fp32_heads: false, a setting of the reference that the C++ trainer implements)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the reference checks its tf32 rule for bf16 runs on a GPU")
def test_a_run_with_bf16_heads_is_evaluated_with_tf32(tmp_path, monkeypatch):
    """rl.py refuses a policy with bf16 heads under train.tf32=false ("pure float32 products" need float32 heads),
    and an evaluation takes train.tf32 from its own defaults, not from the run. The reference's Python self-play job
    therefore passed train.tf32=True for such a run; this is that hand-over: refused without, evaluated with."""
    monkeypatch.setenv("OPENGIGAFLOW_NUMA_BIND", "0")  # leave this process's CPU affinity alone
    run = write_second_design_run(tmp_path, fp32_heads=False)
    assert yaml.safe_load((run["run_dir"] / "config.yaml").read_text())["policy"]["fp32_heads"] is False
    gpu_args = copy.deepcopy(run["args"])
    gpu_args["train"].update({"device": "cuda", "precision": "bfloat16"})

    refused_args = copy.deepcopy(gpu_args)
    assert refused_args["train"]["tf32"] is False  # the evaluation's default
    with pytest.raises(opengigaflow.APIUsageError, match="requires policy.fp32_heads=true"):
        rl.eval(
            env_name="opengigaflow",
            args=refused_args,
            eval_output_dir=str(tmp_path),
            eval_output_subdir="refused",
            benchmark_names=BENCHMARK_NAME,
        )

    loaded_policies = []
    original_load_policy = rl.load_policy

    def recording_load_policy(*load_args, **load_kwargs):
        policy = original_load_policy(*load_args, **load_kwargs)
        loaded_policies.append(policy)
        return policy

    monkeypatch.setattr(rl, "load_policy", recording_load_policy)
    gpu_args["train"]["tf32"] = True
    allow_tf32_before = torch.backends.cuda.matmul.allow_tf32
    matmul_precision_before = torch.get_float32_matmul_precision()
    try:
        results = rl.eval(
            env_name="opengigaflow",
            args=gpu_args,
            eval_output_dir=str(tmp_path),
            eval_output_subdir="bf16_heads",
            benchmark_names=BENCHMARK_NAME,
        )
    finally:
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32_before
        torch.backends.cudnn.allow_tf32 = allow_tf32_before
        torch.set_float32_matmul_precision(matmul_precision_before)
    assert len(results[BENCHMARK_NAME]["episodes"]) == reference_eval_test.CARLA_SCENARIO_COUNT
    policy = rl.base_policy(loaded_policies[0])
    assert policy.fp32_heads is False
    assert type(policy.actor_backbone.lane_encoder[1]) is nn.RMSNorm


# ---- the shared network (extensions.shared_network: one backbone for actor and critic; ReLU trunk, bf16 heads)


def test_an_evaluation_builds_the_shared_network_from_the_run_directory(tmp_path, monkeypatch):
    """The trainer's model file of a shared network, converted by the evaluation jobs' step
    (scripts/ensure_pt_checkpoint.sh), loads strictly into the policy that config_full.yaml describes: one backbone
    under both names. On the CPU, where the bf16 heads compute in float32."""
    run = write_second_design_run(tmp_path, fp32_heads=False, shared_network=True)
    merged, _ = drive_benchmark.load_checkpoint_architecture(run["args"])
    assert merged["policy"]["shared_network"] is True

    loaded_policies = []
    original_load_policy = rl.load_policy

    def recording_load_policy(*load_args, **load_kwargs):
        policy = original_load_policy(*load_args, **load_kwargs)
        loaded_policies.append(policy)
        return policy

    monkeypatch.setattr(rl, "load_policy", recording_load_policy)
    results = rl.eval(
        env_name="opengigaflow",
        args=copy.deepcopy(run["args"]),
        eval_output_dir=str(tmp_path),
        eval_output_subdir="shared_network",
        benchmark_names=BENCHMARK_NAME,
    )

    assert len(loaded_policies) == 1
    policy = rl.base_policy(loaded_policies[0])
    assert policy.shared_network is True and policy.critic_backbone is policy.actor_backbone
    assert type(policy.actor_backbone.lane_encoder[1]) is nn.RMSNorm
    loaded = policy.state_dict()
    assert list(loaded) == list(run["state_dict"])
    assert all(torch.equal(loaded[key].cpu(), value) for key, value in run["state_dict"].items())
    assert len(results[BENCHMARK_NAME]["episodes"]) == reference_eval_test.CARLA_SCENARIO_COUNT
    resolved = yaml.safe_load((tmp_path / BENCHMARK_NAME / "shared_network" / "resolved_benchmark.yaml").read_text())
    assert resolved["args"]["policy"]["shared_network"] is True  # the record of what was evaluated
