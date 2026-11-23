"""Exports golden data for the policy, loss and optimiser parity tests from the reference trainer.

Run from the reference checkout with its venv (never writes there; PYTHONDONTWRITEBYTECODE and -B keep Python
from writing bytecode next to the reference's sources):

    cd /home/jaeger/ordnung/internal/PufferDrive
    TOOL=/home/jaeger/ordnung/internal/self_play_cpp/tools/export_policy_goldens.py
    PYTHONDONTWRITEBYTECODE=1 GIT_OPTIONAL_LOCKS=0 .venv/bin/python -B $TOOL small
    PYTHONDONTWRITEBYTECODE=1 GIT_OPTIONAL_LOCKS=0 .venv/bin/python -B $TOOL full

small  a randomly initialised policy with 64-wide layers on 96 observation rows
       -> tests/golden/policy/policy_small.safetensors (kept in git, about 4 MB)
full   the released checkpoint weights/opengigaflow_v_1_0_0_seed_1000/final_model.pt on 512 rows
       -> tests/golden_large/policy_full.safetensors (gitignored, about 185 MB; regenerate with this script)

Modes for the second network design (ReLU trunk, RMSNorm encoders; tests/policy/test_policy_parity.cpp). They hold
the parameters, the outputs, the encoder outputs and the gradients, without the optimiser and advantage data:
small_relu     small with policy.backbone_activation=relu, the reference's own option (fused slot encoder)
small_dense    small with policy.fused_slot_encoder=false: the reference's encoders as PyTorch modules instead of
               its fused kernels. Same model as small; it shows how far apart the two encoder paths are, which is
               the yardstick for the RMSNorm modes (they can only use the PyTorch modules)
small_rms      small_dense with every encoder's nn.LayerNorm replaced by torch.nn.RMSNorm(width, eps=1e-5)
small_design2  small_rms with policy.backbone_activation=relu: the second design
               -> tests/golden/policy/policy_<mode>.safetensors (kept in git, about 1 MB each)
full_dense     full with policy.fused_slot_encoder=false: the released checkpoint through the PyTorch modules, the
               yardstick at the production sizes
full_design2   the second design at the production sizes, randomly initialised, on 512 rows
               -> tests/golden_large/policy_<mode>.safetensors (gitignored, about 65 MB each)
small_design2_bf16_heads, full_design2_bf16_heads
               small_design2 and full_design2 with policy.fp32_heads=false, the reference's own option: the heads
               run under the bf16 autocast like the trunk, so logits and values are bf16 values
small_relu_bf16_heads
               small_relu with policy.fp32_heads=false: the reference's own ReLU trunk, fused slot encoder and bf16
               heads, nothing swapped. This trainer matches the fused encoders bit for bit, so this file pins the
               bf16 heads' rounding points (the RMSNorm files above cannot: their encoders are PyTorch modules)
small_relu_bf16_heads_unequal
               the same with an actor head of 512 units (wider than the trunk and the concatenated encoder
               outputs) and a critic head of 32 (narrower than one 128-bit row of a ReLU mask)
small_relu_bf16_heads_shared, small_design2_bf16_heads_shared, full_design2_bf16_heads_shared
               small_relu_bf16_heads, small_design2_bf16_heads and full_design2_bf16_heads with one backbone for
               actor and critic (the trainer's extensions.shared_network): the reference's shared_network=True up
               to its commit 73ffdcbb (pufferlib/ocean/torch.py), rebuilt in memory by share_the_backbone
The reference has no RMSNorm and no shared backbone any more: these modes swap the modules of a reference policy
object in memory. Nothing in the reference checkout is changed.

Everything is computed by the reference's own code paths: Drive (ocean/torch.py) with the fused slot encoder
under bfloat16 autocast, PPOTrainer._ppo_loss, clip_grad_norm_, AdamW and CosineAnnealingLR as PPOTrainer sets
them up, and the compute_puff_advantage op. Tensors in the file:

    param/<state_dict key>      float32   parameters before any update
    obs                         float16   [rows][824] observation rows collected from the simulator
    infer/logits, infer/values  float32   forward_eval under no_grad (fused kernels without stored activations)
    train/logits, train/values  float32   forward with gradients enabled
    train/actor_concat, train/critic_concat   float32 [rows][concat]   the encoders' concatenated outputs, the
                                input of the trunk's first activation (design modes only; the shared modes have
                                train/actor_concat only, the output of the one set of encoders)
    ppo/actions int32, ppo/old_logprobs, ppo/advantages, ppo/returns, ppo/old_values   the minibatch
    ppo/loss_stats              float32   [policy_loss, value_loss, entropy, approx_kl, clipfrac, loss]
    ppo/grad_logits [rows][12], ppo/grad_values [rows]     d loss / d head outputs
    grad/<state_dict key>       float32   parameter gradients of that loss
    ppo/grad_group_norms        float32   [2] (shared modes only) the norms before clipping of the two gradient
                                groups PPOTrainer clips separately: actor = backbone + actor head, critic = critic head
The shared modes hold param/ and grad/ entries for actor_backbone.*, actor_head.* and critic_head.* only: the
critic_backbone.* entries of a PyTorch state_dict of such a policy are the same tensors as actor_backbone.*.
    opt/grad_norms              float32   [steps][2] actor and critic gradient norms before clipping
    opt/learning_rates          float64   [steps] learning rate used by each step
    opt/grad_step<k>/<key>      float32   gradients (before clipping) that PyTorch computed in step k, k >= 2
    opt/step<k>/<key>           float32   parameters after k optimiser steps (k = 1 and k = steps)
    gae/values, gae/rewards, gae/terminals, gae/masks, gae/advantages   [segments][horizon]
Metadata holds the hyperparameters, the network sizes, the trainer's extensions (extensions.encoder_norm,
extensions.shared_network) and the GPU model the file was computed on (the parity tests expect identical bits only
on that model: another model sums in a different order).
"""

import inspect
import json
import os
import struct
import sys

import numpy as np
import torch

import opengigaflow.pytorch
import opengigaflow.vector
from opengigaflow import rl
from opengigaflow.ocean import torch as drive_torch
from opengigaflow.ocean.drive.drive import Drive

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEVICE = "cuda"
OPTIMIZER_STEPS = 3
SCHEDULE_EPOCHS = 10  # CosineAnnealingLR T_max: short, so the learning rate changes visibly between steps

SAFETENSORS_DTYPES = {
    np.dtype("float64"): "F64",
    np.dtype("float32"): "F32",
    np.dtype("float16"): "F16",
    np.dtype("int64"): "I64",
    np.dtype("int32"): "I32",
    np.dtype("uint8"): "U8",
}


def write_safetensors(path, tensors, metadata):
    """Minimal writer of the safetensors container (8-byte header length, JSON header, raw little-endian data)."""
    header = {"__metadata__": {key: str(value) for key, value in metadata.items()}}
    offset = 0
    chunks = []
    for name, array in tensors.items():
        array = np.ascontiguousarray(array)
        data = array.tobytes()
        header[name] = {
            "dtype": SAFETENSORS_DTYPES[array.dtype],
            "shape": list(array.shape),
            "data_offsets": [offset, offset + len(data)],
        }
        offset += len(data)
        chunks.append(data)
    header_bytes = json.dumps(header, separators=(",", ":")).encode()
    header_bytes += b" " * (-len(header_bytes) % 8)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "wb") as file:
        file.write(struct.pack("<Q", len(header_bytes)))
        file.write(header_bytes)
        for data in chunks:
            file.write(data)
    os.replace(path + ".tmp", path)


def to_numpy(tensor):
    return tensor.detach().float().cpu().numpy() if tensor.is_floating_point() else tensor.detach().cpu().numpy()


def collect_observations(args, row_count, seed):
    """Observation rows from a few simulator steps with random actions, plus rows that exercise edge cases."""
    vec_kwargs = dict(args["vec"], backend="Serial", num_envs=1, seed=seed)
    vecenv = opengigaflow.vector.make(Drive, env_kwargs=args["env"], **vec_kwargs)
    vecenv.async_reset(seed)
    rng = np.random.default_rng(seed)
    rows = []
    step_count = 40
    for step in range(step_count):
        observations, _, _, _, _, _, _ = vecenv.recv()
        if step % 4 == 3:  # skip the nearly identical first steps, then sample every fourth step
            rows.append(np.array(observations, dtype=np.float32))
        actions = rng.uniform(-1.0, 1.0, size=(vecenv.num_agents, 2)).astype(np.float32)
        vecenv.send(actions)
    driver_env = vecenv.driver_env
    all_rows = np.concatenate(rows, axis=0)
    picked = all_rows[rng.choice(all_rows.shape[0], size=row_count, replace=False)].copy()
    # edge cases: no valid slots at all, and every slot count at its capacity
    count_columns = picked.shape[1] - 4
    picked[0, count_columns:] = 0.0
    capacities = (
        driver_env.obs_slots_lane_kept,
        driver_env.obs_slots_boundary_kept,
        driver_env.obs_slots_partners_n,
        driver_env.obs_slots_traffic_controls_n,
    )
    picked[1, count_columns:] = capacities
    return vecenv, picked.astype(np.float16)


ENCODER_NAMES = (
    "ego_encoder",
    "lane_encoder",
    "boundary_encoder",
    "partner_encoder",
    "traffic_control_encoder",
    "context_encoder",
)
RMS_NORM_EPS = 1e-5  # nn.LayerNorm's default eps; nn.RMSNorm's own default depends on the input dtype


def replace_layer_norms_by_rms_norms(policy):
    """Swaps the LayerNorm of every encoder (Linear, LayerNorm, ReLU, Linear) for an RMSNorm of the same width."""
    replaced = 0
    for backbone in (policy.actor_backbone, policy.critic_backbone):
        for name in ENCODER_NAMES:
            encoder = getattr(backbone, name, None)
            if encoder is None:
                continue
            assert isinstance(encoder[1], torch.nn.LayerNorm), f"{name}[1] is {type(encoder[1])}"
            encoder[1] = torch.nn.RMSNorm(encoder[1].normalized_shape[0], eps=RMS_NORM_EPS).to(DEVICE)
            replaced += 1
    assert replaced > 0
    assert not any(isinstance(module, torch.nn.LayerNorm) for module in policy.modules())


# The forward paths of the reference's policy class. share_the_backbone replaces forward; forward_eval calls
# self.forward (the backbone counts in export() check that each path runs the shared backbone once). A new path in
# the class must be looked at before a shared mode is exported again.
POLICY_FORWARD_METHODS = ["forward", "forward_eval"]


def share_the_backbone(policy):
    """The reference's shared_network=True as it was up to its commit 73ffdcbb (pufferlib/ocean/torch.py), rebuilt on
    a policy of the current class in memory: critic_backbone is the actor_backbone module, and forward computes it
    once and hands the same hidden tensor to both heads (there: `critic_hidden = actor_hidden`). Autograd then adds
    the two heads' gradients at that tensor, in its dtype (bf16 under the autocast), and runs one backward pass
    through the backbone. The class's own critic backbone is dropped; named_parameters() lists the shared parameters
    once, under actor_backbone.*, and state_dict() holds them twice, under both names."""
    forward_methods = sorted(name for name in dir(type(policy)) if name.startswith("forward"))
    assert forward_methods == POLICY_FORWARD_METHODS, f"forward paths of the policy class: {forward_methods}"
    policy.critic_backbone = policy.actor_backbone

    def shared_forward(observations):
        hidden = policy.actor_backbone(observations)
        return policy._run_heads(hidden, hidden)

    policy.forward = shared_forward  # the instance attribute: nn.Module.__call__ and forward_eval call self.forward


def count_backbone_runs(policy):
    """Hooks on the policy's backbone module(s) (one when shared) that count their forward calls and the gradients
    arriving at their outputs: autograd calls a tensor's hook once, with the sum of what all its users sent back.
    Returns the counts and the hook handles."""
    counts = {"forward": 0, "backward": 0, "gradient_dtypes": set()}

    def on_gradient(gradient):
        counts["backward"] += 1
        counts["gradient_dtypes"].add(gradient.dtype)

    def on_forward(module, inputs, output):
        counts["forward"] += 1
        if output.requires_grad:
            output.register_hook(on_gradient)

    backbones = {id(backbone): backbone for backbone in (policy.actor_backbone, policy.critic_backbone)}
    return counts, [backbone.register_forward_hook(on_forward) for backbone in backbones.values()]


def take_backbone_runs(counts, what, forward, backward=0):
    """Asserts the counts since the last call, then resets them."""
    observed = (counts["forward"], counts["backward"])
    assert observed == (forward, backward), f"{what}: backbone ran {observed} times (forward, backward)"
    print(f"{what}: backbone forward passes {forward}, backward passes {backward}")
    counts["forward"] = counts["backward"] = 0


# PPOTrainer.__init__ splits the parameters into the two groups it clips separately (separate_grad_clip) with these
# lines; clip_groups evaluates the same expressions after checking that they are still the reference's.
CLIP_GROUP_LINES = (
    'critic_params = [param for name, param in self.policy.named_parameters() if "critic" in name]',
    "actor_params = [param for param in self.policy.parameters() if id(param) not in critic_param_ids]",
)


def clip_groups(policy):
    """(actor parameters, critic parameters) as PPOTrainer groups them for gradient clipping."""
    trainer_source = inspect.getsource(rl.PPOTrainer.__init__)
    assert all(line in trainer_source for line in CLIP_GROUP_LINES), "PPOTrainer groups its parameters differently"
    critic_params = [param for name, param in policy.named_parameters() if "critic" in name]
    critic_param_ids = {id(param) for param in critic_params}
    actor_params = [param for param in policy.parameters() if id(param) not in critic_param_ids]
    return actor_params, critic_params


def build_policy(args, vecenv, checkpoint_path, seed, rms_norm=False, shared_network=False):
    torch.manual_seed(seed)
    policy = drive_torch.Drive(vecenv.driver_env, **args["policy"]).to(DEVICE)
    if rms_norm:
        assert not args["policy"]["fused_slot_encoder"], "the reference's fused kernels compute a LayerNorm"
        replace_layer_norms_by_rms_norms(policy)
    if shared_network:
        assert checkpoint_path is None, "the reference's released checkpoints have two backbones"
        share_the_backbone(policy)
    if checkpoint_path is not None:
        checkpoint = torch.load(checkpoint_path, map_location=DEVICE)
        policy = opengigaflow.pytorch.load_policy_weights(policy, checkpoint)
    else:
        # freshly initialised biases are zero and LayerNorm weights one: perturb them so that every parameter
        # contributes to the outputs and a wrong layout cannot hide
        with torch.no_grad():
            for name, param in policy.named_parameters():
                if param.dim() == 1:
                    param.add_(0.05 * torch.randn_like(param))
            # the actor's last layer is initialised with gain 0.01: scale it up to get non-uniform action
            # probabilities
            policy.actor_head[-1].weight.mul_(30.0)
    return policy


# mode -> (network overrides on top of the small or full sizes, RMSNorm encoders, one backbone for actor and critic)
DESIGN_MODES = {
    "small_relu": (["policy.backbone_activation=relu"], False, False),
    "small_dense": (["policy.fused_slot_encoder=false"], False, False),
    "small_rms": (["policy.fused_slot_encoder=false"], True, False),
    "small_design2": (["policy.fused_slot_encoder=false", "policy.backbone_activation=relu"], True, False),
    "full_dense": (["policy.fused_slot_encoder=false"], False, False),
    "full_design2": (["policy.fused_slot_encoder=false", "policy.backbone_activation=relu"], True, False),
    "small_relu_bf16_heads": (["policy.backbone_activation=relu", "policy.fp32_heads=false"], False, False),
    "small_relu_bf16_heads_unequal": (
        [
            "policy.backbone_activation=relu",
            "policy.fp32_heads=false",
            "policy.actor_hidden_size=512",
            "policy.critic_hidden_size=32",
        ],
        False,
        False,
    ),
    "small_design2_bf16_heads": (
        ["policy.fused_slot_encoder=false", "policy.backbone_activation=relu", "policy.fp32_heads=false"],
        True,
        False,
    ),
    "full_design2_bf16_heads": (
        ["policy.fused_slot_encoder=false", "policy.backbone_activation=relu", "policy.fp32_heads=false"],
        True,
        False,
    ),
    "small_relu_bf16_heads_shared": (["policy.backbone_activation=relu", "policy.fp32_heads=false"], False, True),
    "small_design2_bf16_heads_shared": (
        ["policy.fused_slot_encoder=false", "policy.backbone_activation=relu", "policy.fp32_heads=false"],
        True,
        True,
    ),
    "full_design2_bf16_heads_shared": (
        ["policy.fused_slot_encoder=false", "policy.backbone_activation=relu", "policy.fp32_heads=false"],
        True,
        True,
    ),
}


def export(mode):
    small_overrides = [
        "env.num_agents=64",
        "env.map_dir=opengigaflow/resources/carla",
        "env.num_maps=8",
        "policy.ego_input_size=64",
        "policy.partner_input_size=64",
        "policy.lane_input_size=64",
        "policy.boundary_input_size=64",
        "policy.traffic_control_input_size=64",
        "policy.context_input_size=64",
        "policy.backbone_hidden_size=64",
        "policy.actor_hidden_size=64",
        "policy.critic_hidden_size=64",
    ]
    full_overrides = ["env.num_agents=128", "env.map_dir=opengigaflow/resources/carla", "env.num_maps=8"]
    design_mode = mode in DESIGN_MODES  # no optimiser steps and no advantage data
    rms_norm = False
    shared_network = False
    checkpoint_path = None
    if mode == "small":
        overrides = small_overrides
        row_count = 96
        out_path = os.path.join(REPO_ROOT, "tests/golden/policy/policy_small.safetensors")
    elif mode == "full":
        overrides = full_overrides
        row_count = 512
        checkpoint_path = "weights/opengigaflow_v_1_0_0_seed_1000/final_model.pt"
        out_path = os.path.join(REPO_ROOT, "tests/golden_large/policy_full.safetensors")
    elif design_mode:
        design_overrides, rms_norm, shared_network = DESIGN_MODES[mode]
        is_small = mode.startswith("small_")
        overrides = (small_overrides if is_small else full_overrides) + design_overrides
        row_count = 96 if is_small else 512
        if mode == "full_dense":
            checkpoint_path = "weights/opengigaflow_v_1_0_0_seed_1000/final_model.pt"
        folder = "tests/golden/policy" if is_small else "tests/golden_large"
        out_path = os.path.join(REPO_ROOT, folder, f"policy_{mode}.safetensors")
    else:
        raise SystemExit("usage: export_policy_goldens.py small|full|" + "|".join(DESIGN_MODES))

    args = rl.load_config("opengigaflow", overrides=overrides)
    train_config = args["train"]
    vecenv, observations_f16 = collect_observations(args, row_count, seed=1234)
    policy = build_policy(args, vecenv, checkpoint_path, seed=4321, rms_norm=rms_norm, shared_network=shared_network)
    amp_context = torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    tensors = {"obs": observations_f16}
    state_dict = policy.state_dict()
    if shared_network:
        # the state_dict holds the shared backbone twice, as the same tensors; the trainer stores it once
        shared_names = [name for name in state_dict if name.startswith("critic_backbone.")]
        assert shared_names
        for name in shared_names:
            actor_name = "actor_backbone." + name.removeprefix("critic_backbone.")
            assert state_dict[name].data_ptr() == state_dict[actor_name].data_ptr(), name
        state_dict = {name: value for name, value in state_dict.items() if name not in shared_names}
        assert list(state_dict) == [name for name, _ in policy.named_parameters()]
    for name, param in state_dict.items():
        tensors[f"param/{name}"] = to_numpy(param)

    observations = torch.as_tensor(observations_f16).to(DEVICE)
    backbone_runs, backbone_hooks = count_backbone_runs(policy)
    runs_per_forward = 1 if shared_network else 2

    # ---- forward passes, as rl.py evaluate() and _ppo_loss() call them
    with torch.no_grad(), amp_context:
        logits, values = policy.forward_eval(observations.float())
    take_backbone_runs(backbone_runs, "forward_eval", runs_per_forward)
    tensors["infer/logits"] = to_numpy(logits)
    tensors["infer/values"] = to_numpy(values.flatten())
    if shared_network:
        # the class's own forward runs the aliased backbone twice, on the same weights: the same outputs
        with torch.no_grad(), amp_context:
            class_logits, class_values = type(policy).forward(policy, observations.float())
        take_backbone_runs(backbone_runs, "the class's forward on the aliased backbone", 2)
        assert torch.equal(class_logits, logits) and torch.equal(class_values, values)
    # the trunk's input (the concatenated encoder outputs) of both networks, caught on the way into the trunk
    concat_inputs = {}
    concat_sources = [("actor", policy.actor_backbone)]
    if not shared_network:
        concat_sources.append(("critic", policy.critic_backbone))
    hooks = [
        backbone.backbone.register_forward_pre_hook(
            lambda module, inputs, name=name: concat_inputs.__setitem__(name, inputs[0].detach())
        )
        for name, backbone in concat_sources
    ]
    with amp_context:
        logits, values = policy(observations.float())
    take_backbone_runs(backbone_runs, "forward with gradients", runs_per_forward)
    for hook in hooks:
        hook.remove()
    tensors["train/logits"] = to_numpy(logits)
    tensors["train/values"] = to_numpy(values.flatten())
    if design_mode:
        tensors["train/actor_concat"] = to_numpy(concat_inputs["actor"])
        if not shared_network:
            tensors["train/critic_concat"] = to_numpy(concat_inputs["critic"])

    # ---- a PPO minibatch: actions sampled from the policy, old log-probabilities shifted so that some ratios leave
    # the clip range on both sides
    generator = torch.Generator(device=DEVICE).manual_seed(99)
    with torch.no_grad():
        logits_f32 = logits.float()
        normalized = logits_f32 - logits_f32.logsumexp(dim=-1, keepdim=True)
        actions = torch.multinomial(normalized.exp(), 1, generator=generator).flatten().int()
        logprobs = normalized.gather(-1, actions.long().unsqueeze(-1)).squeeze(-1)
        old_logprobs = logprobs + 0.25 * torch.randn(row_count, device=DEVICE, generator=generator)
        advantages = torch.randn(row_count, device=DEVICE, generator=generator)
        advantages[5] = 0.0
        old_values = values.flatten().float() + 0.1 * torch.randn(row_count, device=DEVICE, generator=generator)
        returns = old_values + advantages
    tensors["ppo/actions"] = to_numpy(actions)
    tensors["ppo/old_logprobs"] = to_numpy(old_logprobs)
    tensors["ppo/advantages"] = to_numpy(advantages)
    tensors["ppo/returns"] = to_numpy(returns)
    tensors["ppo/old_values"] = to_numpy(old_values)

    # PPOTrainer._ppo_loss on a trainer shell that carries just what the method reads
    trainer = rl.PPOTrainer.__new__(rl.PPOTrainer)
    trainer.config = dict(train_config)
    trainer.policy = policy
    trainer.amp_context = amp_context
    trainer.global_step = 0

    captured = {}
    original_run_heads = policy._run_heads

    def run_heads_and_capture(actor_hidden, critic_hidden):
        head_logits, head_values = original_run_heads(actor_hidden, critic_hidden)
        head_logits.retain_grad()
        head_values.retain_grad()
        captured["logits"] = head_logits
        captured["values"] = head_values
        return head_logits, head_values

    policy._run_heads = run_heads_and_capture
    policy.zero_grad()
    loss, stats = trainer._ppo_loss(observations, actions, old_logprobs, old_values, returns, advantages)
    loss.backward()
    policy._run_heads = original_run_heads
    tensors["ppo/loss_stats"] = np.array(
        [
            stats["policy_loss"].item(),
            stats["value_loss"].item(),
            stats["entropy"].item(),
            stats["approx_kl"].item(),
            stats["clipfrac"].item(),
            loss.item(),
        ],
        dtype=np.float32,
    )
    tensors["ppo/grad_logits"] = to_numpy(captured["logits"].grad)
    tensors["ppo/grad_values"] = to_numpy(captured["values"].grad.flatten())
    for name, param in policy.named_parameters():
        tensors[f"grad/{name}"] = to_numpy(param.grad)
    take_backbone_runs(backbone_runs, "_ppo_loss and backward", runs_per_forward, runs_per_forward)
    for handle in backbone_hooks:
        handle.remove()

    if shared_network:
        # one backward pass through the backbone, fed with the sum of both heads' gradients, added in bf16
        assert backbone_runs["gradient_dtypes"] == {torch.bfloat16}, backbone_runs["gradient_dtypes"]
        # PPOTrainer's clipping groups: the shared backbone's parameters are named actor_backbone.* and fall into
        # the actor's group, so the critic's group is its head alone
        actor_params, critic_params = clip_groups(policy)
        parameter_names = {id(param): name for name, param in policy.named_parameters()}
        actor_names = [parameter_names[id(param)] for param in actor_params]
        critic_names = [parameter_names[id(param)] for param in critic_params]
        names = list(parameter_names.values())
        assert actor_names == [name for name in names if name.startswith(("actor_backbone.", "actor_head."))]
        assert critic_names == [name for name in names if name.startswith("critic_head.")]
        assert len(actor_names) + len(critic_names) == len(names)
        print(f"clipping groups: actor {len(actor_names)} tensors (actor_backbone.*, actor_head.*), "
              f"critic {len(critic_names)} tensors ({', '.join(critic_names)})")
        # the norms before clipping, from PPOTrainer._clip_gradients itself (it clips the gradients in place:
        # grad/<key> above are the ones before)
        trainer.separate_grad_clip = bool(train_config["separate_grad_clip"] and critic_params and actor_params)
        assert trainer.separate_grad_clip
        trainer.actor_params = actor_params
        trainer.critic_params = critic_params
        clip_stats = {}
        trainer._clip_gradients(clip_stats)
        tensors["ppo/grad_group_norms"] = np.array(
            [clip_stats["actor_grad_norm"].item(), clip_stats["critic_grad_norm"].item()], dtype=np.float32
        )

    segments, horizon = 37, 16
    if not design_mode:
        # ---- optimiser steps on the same minibatch, set up as PPOTrainer.__init__ does
        optimizer = torch.optim.AdamW(
            policy.parameters(),
            lr=train_config["learning_rate"],
            betas=(train_config["adam_beta1"], train_config["adam_beta2"]),
            eps=train_config["adam_eps"],
            weight_decay=train_config["adam_weight_decay"],
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=SCHEDULE_EPOCHS)
        actor_params, critic_params = clip_groups(policy)
        grad_norms = []
        learning_rates = []
        for step in range(1, OPTIMIZER_STEPS + 1):
            optimizer.zero_grad()
            loss, _ = trainer._ppo_loss(observations, actions, old_logprobs, old_values, returns, advantages)
            loss.backward()
            if step > 1:  # step 1 starts from the parameters and the minibatch of grad/<key>
                for name, param in policy.named_parameters():
                    tensors[f"opt/grad_step{step}/{name}"] = to_numpy(param.grad)
            actor_norm = torch.nn.utils.clip_grad_norm_(actor_params, train_config["max_grad_norm"])
            critic_norm = torch.nn.utils.clip_grad_norm_(critic_params, train_config["max_grad_norm"])
            grad_norms.append([actor_norm.item(), critic_norm.item()])
            learning_rates.append(optimizer.param_groups[0]["lr"])
            optimizer.step()
            scheduler.step()
            if step in (1, OPTIMIZER_STEPS):
                for name, param in policy.state_dict().items():
                    tensors[f"opt/step{step}/{name}"] = to_numpy(param)
        tensors["opt/grad_norms"] = np.array(grad_norms, dtype=np.float32)
        tensors["opt/learning_rates"] = np.array(learning_rates, dtype=np.float64)

        # ---- advantages from the reference op
        values = torch.randn(segments, horizon, device=DEVICE, generator=generator)
        rewards = 0.1 * torch.randn(segments, horizon, device=DEVICE, generator=generator)
        terminals = torch.rand(segments, horizon, device=DEVICE, generator=generator) < 0.1
        masks = torch.rand(segments, horizon, device=DEVICE, generator=generator) > 0.15
        dones = (terminals | ~masks).float()
        gae = rl.compute_puff_advantage(values, rewards, dones, train_config["gamma"], train_config["gae_lambda"])
        gae = gae.masked_fill(~masks, 0.0)
        tensors["gae/values"] = to_numpy(values)
        tensors["gae/rewards"] = to_numpy(rewards)
        tensors["gae/terminals"] = to_numpy(terminals.to(torch.uint8))
        tensors["gae/masks"] = to_numpy(masks.to(torch.uint8))
        tensors["gae/advantages"] = to_numpy(gae)

    driver_env = vecenv.driver_env
    metadata = {
        "mode": mode,
        "reference_commit": os.popen("git rev-parse HEAD").read().strip(),
        "torch_version": torch.__version__,
        "gpu_name": torch.cuda.get_device_name(0),
        "row_count": row_count,
        "optimizer_steps": OPTIMIZER_STEPS,
        "schedule_epochs": SCHEDULE_EPOCHS,
        "gae_segments": segments,
        "gae_horizon": horizon,
        **{f"train.{key}": train_config[key] for key in (
            "learning_rate", "gamma", "gae_lambda", "clip_coef", "vf_coef", "ent_coef", "max_grad_norm",
            "adam_beta1", "adam_beta2", "adam_eps", "adam_weight_decay")},
        **{f"policy.{key}": value for key, value in args["policy"].items()},
        "extensions.encoder_norm": "rms_norm" if rms_norm else "layer_norm",
        "extensions.shared_network": "true" if shared_network else "false",
        "obs.ego_features": driver_env.ego_features,
        "obs.context_features": driver_env.num_reward_coefs + driver_env.goal_dim,
        "obs.partner_slots": driver_env.obs_slots_partners_n,
        "obs.partner_features": driver_env.partner_features,
        "obs.lane_slots": driver_env.obs_slots_lane_kept,
        "obs.lane_features": driver_env.lane_features,
        "obs.boundary_slots": driver_env.obs_slots_boundary_kept,
        "obs.boundary_features": driver_env.boundary_features,
        "obs.traffic_control_slots": driver_env.obs_slots_traffic_controls_n,
        "obs.traffic_control_features": driver_env.traffic_control_features,
        "obs.row_floats": int(observations_f16.shape[1]),
    }
    write_safetensors(out_path, tensors, metadata)
    vecenv.close()
    size_mb = os.path.getsize(out_path) / 1e6
    print(f"wrote {out_path}: {len(tensors)} tensors, {size_mb:.1f} MB")


if __name__ == "__main__":
    export(sys.argv[1] if len(sys.argv) == 2 else "")
