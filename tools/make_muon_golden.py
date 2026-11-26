#!/usr/bin/env python3
"""Writes tests/golden/gpu/muon_torch.safetensors: steps of torch.optim.Muon, the reference of gpu/muon.hpp.

    PYTHONDONTWRITEBYTECODE=1 <python with torch 2.12 and a GPU> -B tools/make_muon_golden.py

On the dev PC the reference checkout's environment has that PyTorch: /home/jaeger/ordnung/internal/PufferDrive/.venv/
bin/python (read-only use: no bytecode, see CLAUDE.md). The file is a fixed reference (tests/golden/README.md): the
C++ code never writes it, tests/gpu/test_muon.cpp compares the GPU's Muon with it.

For three matrices (wide, tall, square) it records the initial weights, three gradients, and after each of three
torch.optim.Muon steps (nesterov, torch's default Newton-Schulz coefficients, adjust_lr_fn "match_rms_adamw") the
weights and the momentum buffer, plus the inputs and outputs of the first step's stages: the Nesterov update (float32)
and the orthogonalised update (bf16, torch.optim._muon._zeropower_via_newtonschulz). Computed on the GPU, as the
trainer computes; the metadata names the GPU and the versions.
"""
import json
import pathlib
import struct

import torch
from torch.optim import _muon

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
OUTPUT = REPO_ROOT / "tests" / "golden" / "gpu" / "muon_torch.safetensors"

CASES = {"wide": (24, 40), "tall": (40, 16), "square": (32, 32)}
STEPS = 3
LEARNING_RATE = 0.02
WEIGHT_DECAY = 0.1
MOMENTUM = 0.95


def safetensors_bytes(tensors, metadata):
    """The safetensors file of {name: contiguous CPU tensor} (F32 or BF16), names sorted, data 8-byte aligned."""
    header, chunks, offset = {"__metadata__": metadata}, [], 0
    for name in sorted(tensors):
        tensor = tensors[name]
        dtype = {torch.float32: "F32", torch.bfloat16: "BF16"}[tensor.dtype]
        data = tensor.contiguous().view(torch.uint8).numpy().tobytes()
        header[name] = {"dtype": dtype, "shape": list(tensor.shape), "data_offsets": [offset, offset + len(data)]}
        chunks.append(data)
        offset += len(data)
    header_bytes = json.dumps(header, separators=(",", ":")).encode()
    header_bytes += b" " * (-len(header_bytes) % 8)
    return struct.pack("<Q", len(header_bytes)) + header_bytes + b"".join(chunks)


def main():
    device = torch.device("cuda")
    generator = torch.Generator().manual_seed(20261126)
    tensors = {}
    for case, shape in CASES.items():
        weight = (0.1 * torch.randn(shape, generator=generator)).to(device)
        # gradients of different sizes from step to step, so the momentum matters
        grads = [(scale * torch.randn(shape, generator=generator)).to(device) for scale in (1e-3, 3e-4, 2e-3)]
        tensors[f"{case}/param_initial"] = weight.cpu()
        parameter = torch.nn.Parameter(weight.clone())
        optimizer = torch.optim.Muon([parameter], lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY, momentum=MOMENTUM,
                                     nesterov=True, adjust_lr_fn="match_rms_adamw")
        for step, grad in enumerate(grads, start=1):
            tensors[f"{case}/grad_step{step}"] = grad.cpu()
            if step == 1:
                # the first step's stages, as _single_tensor_muon computes them
                buffer = torch.zeros_like(grad)
                buffer.lerp_(grad, 1 - MOMENTUM)
                update = grad.lerp(buffer, MOMENTUM)
                coefficients = (_muon.DEFAULT_A, _muon.DEFAULT_B, _muon.DEFAULT_C)
                orthogonalized = _muon._zeropower_via_newtonschulz(update, coefficients, _muon.DEFAULT_NS_STEPS,
                                                                   _muon.EPS)
                tensors[f"{case}/update_step1"] = update.cpu()
                tensors[f"{case}/orthogonalized_step1"] = orthogonalized.cpu()
            parameter.grad = grad.clone()
            optimizer.step()
            tensors[f"{case}/param_step{step}"] = parameter.detach().cpu()
            tensors[f"{case}/momentum_step{step}"] = optimizer.state[parameter]["momentum_buffer"].cpu()
    metadata = {
        "writer": "tools/make_muon_golden.py",
        "torch_version": torch.__version__,
        "cuda_version": str(torch.version.cuda),
        "gpu": torch.cuda.get_device_name(device),
        "cases": ",".join(f"{case}:{rows}x{cols}" for case, (rows, cols) in CASES.items()),
        "steps": str(STEPS),
        "learning_rate": repr(LEARNING_RATE),
        "weight_decay": repr(WEIGHT_DECAY),
        "momentum": repr(MOMENTUM),
        "ns_coefficients": f"{_muon.DEFAULT_A},{_muon.DEFAULT_B},{_muon.DEFAULT_C}",
        "ns_steps": str(_muon.DEFAULT_NS_STEPS),
        "eps": repr(_muon.EPS),
        "adjust_lr_fn": "match_rms_adamw",
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_bytes(safetensors_bytes(tensors, metadata))
    print(f"wrote {OUTPUT} ({OUTPUT.stat().st_size} bytes) with torch {torch.__version__} on {metadata['gpu']}")


if __name__ == "__main__":
    main()
