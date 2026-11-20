"""Exports golden data for the policy, loss and optimiser parity tests from the reference trainer.

Run from the reference checkout with its venv (never writes there):

    cd /home/jaeger/ordnung/internal/PufferDrive
    .venv/bin/python /home/jaeger/ordnung/internal/self_play_cpp/tools/export_policy_goldens.py small
    .venv/bin/python /home/jaeger/ordnung/internal/self_play_cpp/tools/export_policy_goldens.py full

small  a randomly initialised policy with 64-wide layers on 96 observation rows
       -> tests/golden/policy/policy_small.safetensors (kept in git, about 4 MB)
full   the released checkpoint weights/opengigaflow_v_1_0_0_seed_1000/final_model.pt on 512 rows
       -> tests/golden_large/policy_full.safetensors (gitignored, about 185 MB; regenerate with this script)

Everything is computed by the reference's own code paths: Drive (ocean/torch.py) with the fused slot encoder
under bfloat16 autocast, PPOTrainer._ppo_loss, clip_grad_norm_, AdamW and CosineAnnealingLR as PPOTrainer sets
them up, and the compute_puff_advantage op. Tensors in the file:

    param/<state_dict key>      float32   parameters before any update
    obs                         float16   [rows][824] observation rows collected from the simulator
    infer/logits, infer/values  float32   forward_eval under no_grad (fused kernels without stored activations)
    train/logits, train/values  float32   forward with gradients enabled
    ppo/actions int32, ppo/old_logprobs, ppo/advantages, ppo/returns, ppo/old_values   the minibatch
    ppo/loss_stats              float32   [policy_loss, value_loss, entropy, approx_kl, clipfrac, loss]
    ppo/grad_logits [rows][12], ppo/grad_values [rows]     d loss / d head outputs
    grad/<state_dict key>       float32   parameter gradients of that loss
    opt/grad_norms              float32   [steps][2] actor and critic gradient norms before clipping
    opt/learning_rates          float64   [steps] learning rate used by each step
    opt/grad_step<k>/<key>      float32   gradients (before clipping) that PyTorch computed in step k, k >= 2
    opt/step<k>/<key>           float32   parameters after k optimiser steps (k = 1 and k = steps)
    gae/values, gae/rewards, gae/terminals, gae/masks, gae/advantages   [segments][horizon]
Metadata holds the hyperparameters and the network sizes.
"""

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


def build_policy(args, vecenv, checkpoint_path, seed):
    torch.manual_seed(seed)
    policy = drive_torch.Drive(vecenv.driver_env, **args["policy"]).to(DEVICE)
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


def export(mode):
    if mode == "small":
        overrides = [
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
        row_count = 96
        checkpoint_path = None
        out_path = os.path.join(REPO_ROOT, "tests/golden/policy/policy_small.safetensors")
    elif mode == "full":
        overrides = ["env.num_agents=128", "env.map_dir=opengigaflow/resources/carla", "env.num_maps=8"]
        row_count = 512
        checkpoint_path = "weights/opengigaflow_v_1_0_0_seed_1000/final_model.pt"
        out_path = os.path.join(REPO_ROOT, "tests/golden_large/policy_full.safetensors")
    else:
        raise SystemExit("usage: export_policy_goldens.py small|full")

    args = rl.load_config("opengigaflow", overrides=overrides)
    train_config = args["train"]
    vecenv, observations_f16 = collect_observations(args, row_count, seed=1234)
    policy = build_policy(args, vecenv, checkpoint_path, seed=4321)
    amp_context = torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    tensors = {"obs": observations_f16}
    for name, param in policy.state_dict().items():
        tensors[f"param/{name}"] = to_numpy(param)

    observations = torch.as_tensor(observations_f16).to(DEVICE)

    # ---- forward passes, as rl.py evaluate() and _ppo_loss() call them
    with torch.no_grad(), amp_context:
        logits, values = policy.forward_eval(observations.float())
    tensors["infer/logits"] = to_numpy(logits)
    tensors["infer/values"] = to_numpy(values.flatten())
    with amp_context:
        logits, values = policy(observations.float())
    tensors["train/logits"] = to_numpy(logits)
    tensors["train/values"] = to_numpy(values.flatten())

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

    # ---- optimiser steps on the same minibatch, set up as PPOTrainer.__init__ does
    optimizer = torch.optim.AdamW(
        policy.parameters(),
        lr=train_config["learning_rate"],
        betas=(train_config["adam_beta1"], train_config["adam_beta2"]),
        eps=train_config["adam_eps"],
        weight_decay=train_config["adam_weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=SCHEDULE_EPOCHS)
    critic_params = [param for name, param in policy.named_parameters() if "critic" in name]
    critic_param_ids = {id(param) for param in critic_params}
    actor_params = [param for param in policy.parameters() if id(param) not in critic_param_ids]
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
    segments, horizon = 37, 16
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
        "row_count": row_count,
        "optimizer_steps": OPTIMIZER_STEPS,
        "schedule_epochs": SCHEDULE_EPOCHS,
        "gae_segments": segments,
        "gae_horizon": horizon,
        **{f"train.{key}": train_config[key] for key in (
            "learning_rate", "gamma", "gae_lambda", "clip_coef", "vf_coef", "ent_coef", "max_grad_norm",
            "adam_beta1", "adam_beta2", "adam_eps", "adam_weight_decay")},
        **{f"policy.{key}": value for key, value in args["policy"].items()},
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
