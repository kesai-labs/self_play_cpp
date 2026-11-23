"""The network designs of this repository's C++ trainer, built by the evaluation copy's policy (ocean/torch.py).

The trainer's kernels are tested against golden files that tools/export_policy_goldens.py computed with PyTorch
(tests/policy/test_policy_parity.cpp). These tests close the loop from the other side: the policy class of this
evaluation copy, built from the settings a run directory hands over, takes the golden parameters under the
trainer's state_dict names and reproduces the golden outputs. So what the evaluation runs is the function the
trainer was checked against, for every design.

The shared network (extensions.shared_network: one backbone for actor and critic) has golden files of its own: they
hold the backbone once, as the trainer's model files do, and tools/convert_checkpoint.py adds the critic_backbone.*
copies that the state_dict of such a policy holds.
"""

import collections
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from opengigaflow.ocean import torch as drive_torch


REPO_ROOT = Path(__file__).resolve().parents[3]
CONVERTER = REPO_ROOT / "tools" / "convert_checkpoint.py"
sys.path.insert(0, str(REPO_ROOT / "tools"))
import convert_checkpoint  # noqa: E402  (tools/convert_checkpoint.py: the safetensors reader)


GOLDEN_DIR = REPO_ROOT / "tests" / "golden" / "policy"
# golden file -> (the encoders' norm, the trunk's activation); the files' own metadata must agree
GOLDEN_DESIGNS = {
    "policy_small": ("layer_norm", "gelu"),
    "policy_small_relu": ("layer_norm", "relu"),
    "policy_small_dense": ("layer_norm", "gelu"),
    "policy_small_rms": ("rms_norm", "gelu"),
    "policy_small_design2": ("rms_norm", "relu"),
}
# the same for the shared network, which the trainer implements with a ReLU trunk and bf16 heads
SHARED_GOLDEN_DESIGNS = {
    "policy_small_relu_bf16_heads_shared": ("layer_norm", "relu"),
    "policy_small_design2_bf16_heads_shared": ("rms_norm", "relu"),
}
ENCODER_NAMES = (
    "ego_encoder",
    "lane_encoder",
    "boundary_encoder",
    "partner_encoder",
    "traffic_control_encoder",
    "context_encoder",
)
INT_POLICY_SETTINGS = (
    "ego_input_size",
    "partner_input_size",
    "lane_input_size",
    "boundary_input_size",
    "traffic_control_input_size",
    "context_input_size",
    "backbone_hidden_size",
    "backbone_num_layers",
    "actor_hidden_size",
    "actor_num_layers",
    "critic_hidden_size",
    "critic_num_layers",
)
BOOL_POLICY_SETTINGS = (
    "encoder_layer_norm",
    "backbone_layer_norm",
    "actor_head_layer_norm",
    "critic_head_layer_norm",
    "fp32_heads",
    "fused_slot_encoder",
)
STRING_POLICY_SETTINGS = ("encoder_activation", "backbone_activation", "action_type")
# Bounds for a GPU model or torch version other than the golden file's: sums are then taken in another order.
# The same allowance as the trainer's own comparison with PyTorch (tests/policy/test_policy_parity.cpp).
OTHER_GPU_RELATIVE_TOLERANCE = 2e-2
OTHER_GPU_ABSOLUTE_TOLERANCE = 2e-3


def load_golden(name):
    tensors, metadata = convert_checkpoint.read_safetensors(str(GOLDEN_DIR / f"{name}.safetensors"))
    by_name = {
        tensor_name: convert_checkpoint.tensor_from_bytes(dtype, shape, raw) for tensor_name, dtype, shape, raw in tensors
    }
    return by_name, metadata


def observation_layout_env(metadata):
    """What the policy class reads from an env: the observation layout the golden file was computed with."""
    return types.SimpleNamespace(
        ego_features=int(metadata["obs.ego_features"]),
        partner_features=int(metadata["obs.partner_features"]),
        lane_features=int(metadata["obs.lane_features"]),
        boundary_features=int(metadata["obs.boundary_features"]),
        traffic_control_features=int(metadata["obs.traffic_control_features"]),
        obs_slots_partners_n=int(metadata["obs.partner_slots"]),
        obs_slots_lane_kept=int(metadata["obs.lane_slots"]),
        obs_slots_boundary_kept=int(metadata["obs.boundary_slots"]),
        obs_slots_traffic_controls_n=int(metadata["obs.traffic_control_slots"]),
        # the policy only uses the sum of the two (the context encoder's input width)
        num_reward_coefs=int(metadata["obs.context_features"]),
        goal_dim=0,
    )


def policy_settings(metadata):
    """The keyword arguments a run directory hands to the policy class: config.yaml's policy section plus, through
    arch.apply_trainer_extensions, the trainer's extensions."""
    settings = {name: int(metadata[f"policy.{name}"]) for name in INT_POLICY_SETTINGS}
    settings.update({name: metadata[f"policy.{name}"] == "True" for name in BOOL_POLICY_SETTINGS})
    settings.update({name: metadata[f"policy.{name}"] for name in STRING_POLICY_SETTINGS})
    if "extensions.encoder_norm" in metadata:
        settings["encoder_norm"] = metadata["extensions.encoder_norm"]
    if "extensions.shared_network" in metadata:
        settings["shared_network"] = {"true": True, "false": False}[metadata["extensions.shared_network"]]
    return settings


def build_golden_policy(name):
    tensors, metadata = load_golden(name)
    policy = drive_torch.Drive(observation_layout_env(metadata), **policy_settings(metadata))
    parameters = collections.OrderedDict(
        (key[len("param/") :], value) for key, value in tensors.items() if key.startswith("param/")
    )
    return policy, parameters, tensors, metadata


def policy_state_dict(parameters, metadata):
    """The golden parameters as the state_dict of the policy: with the shared backbone's critic_backbone.* copies,
    added by the converter that writes the .pt file of a run (tools/convert_checkpoint.py to-pt)."""
    if metadata.get("extensions.shared_network") == "true":
        return convert_checkpoint.expand_shared_backbone(parameters, "golden file")
    return parameters


def run_converter(*arguments):
    return subprocess.run([sys.executable, str(CONVERTER), *map(str, arguments)], capture_output=True, text=True)


def encoders_of(policy):
    for backbone in (policy.actor_backbone, policy.critic_backbone):
        for encoder_name in ENCODER_NAMES:
            yield encoder_name, getattr(backbone, encoder_name)


@pytest.mark.parametrize("name", sorted(GOLDEN_DESIGNS))
def test_the_policy_has_the_trainers_state_dict_layout(name):
    """Names, order and shapes of the parameters are the trainer's (param_layout in src/policy/policy.cpp)."""
    policy, parameters, _, metadata = build_golden_policy(name)
    encoder_norm, trunk_activation = GOLDEN_DESIGNS[name]
    assert metadata.get("extensions.encoder_norm", "layer_norm") == encoder_norm
    assert metadata["policy.backbone_activation"] == trunk_activation

    state_dict = policy.state_dict()
    assert list(state_dict) == list(parameters)
    assert {key: tuple(value.shape) for key, value in state_dict.items()} == {
        key: tuple(value.shape) for key, value in parameters.items()
    }
    policy.load_state_dict(parameters)  # strict

    norm_class = nn.RMSNorm if encoder_norm == "rms_norm" else nn.LayerNorm
    for encoder_name, encoder in encoders_of(policy):
        assert type(encoder[1]) is norm_class, encoder_name
        assert encoder[1].eps == 1e-5, encoder_name
        assert (f"actor_backbone.{encoder_name}.1.bias" in state_dict) == (encoder_norm == "layer_norm")
    activation_class = {"gelu": nn.GELU, "relu": nn.ReLU}[trunk_activation]
    assert all(type(module) is activation_class for module in policy.actor_backbone.backbone[0::2])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the golden outputs were computed under bf16 autocast on a GPU")
@pytest.mark.parametrize("name", sorted(GOLDEN_DESIGNS) + sorted(SHARED_GOLDEN_DESIGNS))
def test_the_policy_reproduces_the_golden_outputs(name):
    """forward_eval under bf16 autocast, as rl.py runs an evaluation on a GPU: bit-identical to the golden file on
    the GPU model and torch version it was computed with, within the trainer's own parity bounds elsewhere."""
    policy, parameters, tensors, metadata = build_golden_policy(name)
    if policy.actor_backbone.fused_slot_encoder:
        pytest.importorskip("cuda.bindings", reason="the fused slot encoder needs cuda-bindings (NVRTC)")
    policy.load_state_dict(policy_state_dict(parameters, metadata))
    policy = policy.to("cuda").eval()
    observations = tensors["obs"].to("cuda").float()

    allow_tf32_before = torch.backends.cuda.matmul.allow_tf32
    matmul_precision_before = torch.get_float32_matmul_precision()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    try:
        with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits, values = policy.forward_eval(observations)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32_before
        torch.set_float32_matmul_precision(matmul_precision_before)
    logits = logits.float().cpu()
    values = values.float().flatten().cpu()

    # policy_small predates the gpu_name entry; it was computed on the same machine as the others
    golden_gpu_name = metadata.get("gpu_name", load_golden("policy_small_design2")[1]["gpu_name"])
    same_setup = torch.cuda.get_device_name(0) == golden_gpu_name and torch.__version__ == metadata["torch_version"]
    for computed, golden_name in ((logits, "infer/logits"), (values, "infer/values")):
        golden = tensors[golden_name]
        assert computed.shape == golden.shape
        if same_setup:
            assert torch.equal(computed, golden), f"{golden_name}: {(computed != golden).sum().item()} values differ"
        else:
            bound = OTHER_GPU_RELATIVE_TOLERANCE * golden.abs().max().item() + OTHER_GPU_ABSOLUTE_TOLERANCE
            assert (computed - golden).abs().max().item() <= bound, golden_name


def test_rms_norm_encoders_are_the_modules_the_goldens_were_exported_with():
    """encoder_norm=rms_norm builds what tools/export_policy_goldens.py builds by hand (replace_layer_norms_by_rms_norms):
    a reference policy whose encoder LayerNorms are swapped for torch.nn.RMSNorm(width, eps=1e-5)."""
    policy, parameters, tensors, metadata = build_golden_policy("policy_small_design2")
    policy.load_state_dict(parameters)

    swapped_settings = {**policy_settings(metadata), "encoder_norm": "layer_norm"}
    swapped = drive_torch.Drive(observation_layout_env(metadata), **swapped_settings)
    for _, encoder in encoders_of(swapped):
        assert isinstance(encoder[1], nn.LayerNorm)
        encoder[1] = nn.RMSNorm(encoder[1].normalized_shape[0], eps=1e-5)
    swapped.load_state_dict(parameters)

    observations = tensors["obs"].float()
    with torch.no_grad():
        logits, values = policy.eval().forward_eval(observations)
        swapped_logits, swapped_values = swapped.eval().forward_eval(observations)
    assert torch.equal(logits, swapped_logits)
    assert torch.equal(values, swapped_values)
    assert np.isfinite(logits.numpy()).all() and logits.abs().max() > 0


def test_rms_norm_is_the_documented_function():
    """y = x * rsqrt(mean(x^2) + 1e-5) * weight over the last dimension, no bias (src/policy/README.md)."""
    width = 64
    norm = drive_torch.create_encoder_norm("rms_norm", width)
    assert [name for name, _ in norm.named_parameters()] == ["weight"]
    generator = torch.Generator().manual_seed(7)
    with torch.no_grad():
        norm.weight.copy_(torch.rand(width, generator=generator) + 0.5)
    inputs = torch.randn(5, 3, width, generator=generator, dtype=torch.float64).float()
    expected = inputs.double() * torch.rsqrt(inputs.double().pow(2).mean(-1, keepdim=True) + 1e-5) * norm.weight.double()
    torch.testing.assert_close(norm(inputs).double(), expected, rtol=1e-6, atol=1e-7)
    assert type(drive_torch.create_encoder_norm("layer_norm", width)) is nn.LayerNorm


def test_the_fused_kernels_are_not_used_for_rms_norm():
    """The trainer writes fused_slot_encoder: true for every design; the reference's fused kernels compute a
    LayerNorm, so RMSNorm encoders must run as modules, and LayerNorm encoders keep the fused path."""
    _, metadata = load_golden("policy_small_design2")
    env = observation_layout_env(metadata)
    settings = {**policy_settings(metadata), "fused_slot_encoder": True}
    rms_policy = drive_torch.Drive(env, **settings)
    assert rms_policy.actor_backbone.fused_slot_encoder is False
    assert rms_policy.critic_backbone.fused_slot_encoder is False
    layer_policy = drive_torch.Drive(env, **{**settings, "encoder_norm": "layer_norm"})
    assert layer_policy.actor_backbone.fused_slot_encoder is True


def test_a_checkpoint_of_the_other_design_does_not_load():
    """What protects an evaluation whose run directory lost config_full.yaml: the policy is then built with
    LayerNorm, and the RMSNorm checkpoint is refused instead of evaluated with the wrong network."""
    _, parameters, _, metadata = build_golden_policy("policy_small_design2")
    layer_norm_policy = drive_torch.Drive(
        observation_layout_env(metadata), **{**policy_settings(metadata), "encoder_norm": "layer_norm"}
    )
    with pytest.raises(RuntimeError, match=r"Missing key\(s\) in state_dict.*encoder\.1\.bias"):
        layer_norm_policy.load_state_dict(parameters)


def test_invalid_encoder_norm_settings_are_rejected():
    _, metadata = load_golden("policy_small_design2")
    env = observation_layout_env(metadata)
    settings = policy_settings(metadata)
    with pytest.raises(ValueError, match="encoder_norm must be layer_norm or rms_norm"):
        drive_torch.Drive(env, **{**settings, "encoder_norm": "batch_norm"})
    with pytest.raises(ValueError, match="needs encoder_layer_norm=true"):
        drive_torch.Drive(env, **{**settings, "encoder_layer_norm": False})


# ---- the shared network (extensions.shared_network)


@pytest.mark.parametrize("name", sorted(SHARED_GOLDEN_DESIGNS))
def test_a_shared_policy_has_one_backbone_under_the_trainers_names(name):
    """One backbone module under both names. Its parameters are listed once, as the trainer stores them
    (actor_backbone.*, actor_head.*, critic_head.*); the state_dict holds the backbone twice, in the order in which
    the converter writes the .pt file of a run."""
    policy, parameters, _, metadata = build_golden_policy(name)
    encoder_norm, trunk_activation = SHARED_GOLDEN_DESIGNS[name]
    assert metadata["extensions.shared_network"] == "true"
    assert metadata["extensions.encoder_norm"] == encoder_norm
    assert metadata["policy.backbone_activation"] == trunk_activation
    assert metadata["policy.fp32_heads"] == "False"
    assert policy.shared_network is True
    assert policy.critic_backbone is policy.actor_backbone

    assert not any(key.startswith("critic_backbone.") for key in parameters)
    assert [key for key, _ in policy.named_parameters()] == list(parameters)
    assert {key: tuple(value.shape) for key, value in policy.named_parameters()} == {
        key: tuple(value.shape) for key, value in parameters.items()
    }
    state_dict = policy_state_dict(parameters, metadata)
    assert list(policy.state_dict()) == list(state_dict)
    policy.load_state_dict(state_dict)  # strict
    loaded = policy.state_dict()
    assert all(torch.equal(loaded[key], value) for key, value in parameters.items())

    norm_class = nn.RMSNorm if encoder_norm == "rms_norm" else nn.LayerNorm
    for encoder_name in ENCODER_NAMES:
        assert type(getattr(policy.actor_backbone, encoder_name)[1]) is norm_class, encoder_name


def test_a_shared_policy_computes_its_backbone_once_and_both_heads_train_it():
    """forward and forward_eval run the backbone once; in the backward pass the hidden tensor receives the sum of
    both heads' gradients, once, so the critic's loss trains the backbone the actor reads (on the CPU, in float32)."""
    policy, parameters, tensors, metadata = build_golden_policy("policy_small_design2_bf16_heads_shared")
    policy.load_state_dict(policy_state_dict(parameters, metadata))
    observations = tensors["obs"].float()
    outputs = []
    policy.actor_backbone.register_forward_hook(lambda module, inputs, output: outputs.append(output))
    with torch.no_grad():
        policy.forward_eval(observations)
    assert len(outputs) == 1
    outputs.clear()

    logits, values = policy(observations)
    assert len(outputs) == 1
    arrivals = []
    outputs[0].register_hook(arrivals.append)
    logits.sum().backward(retain_graph=True)
    values.sum().backward(retain_graph=True)
    (logits.sum() + values.sum()).backward()
    assert len(arrivals) == 3  # once per backward pass
    actor_gradient, critic_gradient, both_gradient = arrivals
    assert critic_gradient.abs().sum() > 0
    assert torch.equal(both_gradient, actor_gradient + critic_gradient)


def test_a_shared_policy_loads_a_converted_checkpoint_and_its_state_dict_round_trips(tmp_path):
    """The trainer's model file (the backbone once, design.shared_network=true) -> to-pt -> the shared policy, and
    the policy's state_dict -> to-safetensors --shared-network -> the trainer's file again, byte for byte."""
    policy, parameters, _, metadata = build_golden_policy("policy_small_design2_bf16_heads_shared")
    model_path = tmp_path / "final_model.safetensors"
    model_metadata = {
        "format": "pt",
        "design.trunk_activation": "relu",
        "design.encoder_norm": metadata["extensions.encoder_norm"],
        "design.shared_network": "true",
    }
    convert_checkpoint.write_safetensors(str(model_path), list(parameters.items()), model_metadata)
    pt_path = tmp_path / "final_model.pt"
    converted = run_converter("to-pt", model_path, pt_path)
    assert converted.returncode == 0, converted.stdout + converted.stderr
    backbone_tensor_count = sum(key.startswith("actor_backbone.") for key in parameters)
    assert f"wrote {pt_path}: {len(parameters) + backbone_tensor_count} tensors" in converted.stdout
    assert "one backbone for actor and critic" in converted.stdout

    policy.load_state_dict(torch.load(pt_path, weights_only=True))  # strict
    loaded = policy.state_dict()
    assert all(torch.equal(loaded[key], value) for key, value in parameters.items())

    saved_path = tmp_path / "saved.pt"
    torch.save(policy.state_dict(), saved_path)
    compared = run_converter("compare", model_path, saved_path)
    assert compared.returncode == 0, compared.stdout + compared.stderr
    assert "identical" in compared.stdout

    back_path = tmp_path / "back.safetensors"
    collapsed = run_converter("to-safetensors", "--shared-network", saved_path, back_path)
    assert collapsed.returncode == 0, collapsed.stdout + collapsed.stderr
    back_tensors, back_metadata = convert_checkpoint.read_safetensors(str(back_path))
    source_tensors, _ = convert_checkpoint.read_safetensors(str(model_path))
    assert back_tensors == source_tensors  # names, order, dtypes, shapes and bytes
    assert back_metadata == {"format": "pt", "design.shared_network": "true"}

    # without the option the conversion is what it always was (both copies kept), and it names the option
    plain_path = tmp_path / "plain.safetensors"
    plain = run_converter("to-safetensors", saved_path, plain_path)
    assert plain.returncode == 0 and "--shared-network" in plain.stdout
    plain_tensors, plain_metadata = convert_checkpoint.read_safetensors(str(plain_path))
    assert [entry[0] for entry in plain_tensors] == list(policy.state_dict())
    assert plain_metadata == {"format": "pt"}

    # the design key takes "true" or "false" only
    convert_checkpoint.write_safetensors(
        str(model_path), list(parameters.items()), {**model_metadata, "design.shared_network": "yes"}
    )
    refused = run_converter("to-pt", model_path, tmp_path / "refused.pt")
    assert refused.returncode == 2 and "design.shared_network is 'yes'" in refused.stderr


def test_a_checkpoint_of_two_backbones_does_not_load_into_a_shared_policy(tmp_path):
    """Loading writes critic_backbone.* over actor_backbone.* in a shared policy: a run of two backbones evaluated with
    shared_network=true would run its critic's backbone as the actor's. The policy refuses such a state_dict, and the
    converter refuses to store it as one backbone."""
    shared_policy, _, _, _ = build_golden_policy("policy_small_relu_bf16_heads_shared")
    _, two_backbones, _, _ = build_golden_policy("policy_small_relu_bf16_heads")
    with pytest.raises(RuntimeError, match="two different backbones"):
        shared_policy.load_state_dict(two_backbones)

    pt_path = tmp_path / "two_backbones.pt"
    torch.save(two_backbones, pt_path)
    refused = run_converter("to-safetensors", "--shared-network", pt_path, tmp_path / "refused.safetensors")
    assert refused.returncode == 2 and "is not a shared network" in refused.stderr
    assert not (tmp_path / "refused.safetensors").exists()


def test_a_policy_of_two_backbones_computes_the_same_outputs_from_a_shared_checkpoint():
    """What the converter's note says: the reference's policy (two backbones) loads the .pt file of a shared network
    as two equal backbones and computes the same outputs (the evaluation uses config_full.yaml all the same)."""
    shared_policy, parameters, tensors, metadata = build_golden_policy("policy_small_design2_bf16_heads_shared")
    state_dict = policy_state_dict(parameters, metadata)
    shared_policy.load_state_dict(state_dict)
    two_backbones = drive_torch.Drive(
        observation_layout_env(metadata), **{**policy_settings(metadata), "shared_network": False}
    )
    two_backbones.load_state_dict(state_dict)
    observations = tensors["obs"].float()
    with torch.no_grad():
        shared_logits, shared_values = shared_policy.eval().forward_eval(observations)
        logits, values = two_backbones.eval().forward_eval(observations)
    assert torch.equal(logits, shared_logits)
    assert torch.equal(values, shared_values)
