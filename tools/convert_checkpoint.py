#!/usr/bin/env python3
"""Convert PyTorch state_dict checkpoints (.pt) to safetensors and back, and compare checkpoints bit for bit.

Needs only torch, numpy and the standard library: the safetensors container is simple enough to read and write with
json + struct, so the `safetensors` package is not required (it is not installed in the reference venv).

Run with the reference venv from the repo root:
    PY=/home/jaeger/ordnung/internal/PufferDrive/.venv/bin/python
    $PY tools/convert_checkpoint.py to-safetensors model.pt model.safetensors
    $PY tools/convert_checkpoint.py to-safetensors --shared-network model.pt model.safetensors
    $PY tools/convert_checkpoint.py to-pt model.safetensors model.pt
    $PY tools/convert_checkpoint.py compare a.pt b.safetensors     # any mix of .pt and .safetensors

What the conversion keeps and changes:
- Key names: kept, except that leading "module." / "_orig_mod." prefixes are stripped, exactly as
  clean_policy_state_dict in opengigaflow/pytorch.py does (the key order is kept).
- Dtypes, shapes and every tensor byte: kept. Non-contiguous tensors are written in row-major (C) order.
- The state_dict's `_metadata` attribute (per-module version numbers, all 1 for this policy) is not stored;
  load_state_dict works without it for the modules the policy uses.
- `compare` strips the same prefixes on both sides, then checks key sets, key order, dtypes, shapes and bytes.
- A shared network (the C++ trainer's extensions.shared_network: one backbone for actor and critic) is stored once
  in safetensors, as actor_backbone.*, with the metadata design.shared_network = "true" (a file without the key
  holds two backbones). The state_dict of such a PyTorch policy holds the backbone twice, also as
  critic_backbone.*. to-pt writes those copies (right after the last actor_backbone.* entry, where the policy's
  state_dict has them); to-safetensors --shared-network checks that they equal actor_backbone.* and leaves them
  out; compare reads a shared safetensors file with the copies, as the .pt file it converts to.

Format (https://github.com/huggingface/safetensors, README "Format"); the rules match src/io/safetensors.hpp:
    u64 little-endian header length N | N bytes of UTF-8 JSON, space-padded | data section
Writing produces the same bytes as the C++ writer (src/io/safetensors.cpp): compact JSON, "__metadata__" first,
tensor fields in the order dtype, shape, data_offsets, tensors in state_dict order, padding to a multiple of 8.
"""

import argparse
import collections
import collections.abc
import json
import os
import struct
import sys

import numpy as np
import torch

assert sys.byteorder == "little", "safetensors data is little-endian; this script copies raw bytes"

MAX_HEADER_BYTES = 100_000_000  # the format's limit

# safetensors dtype name <-> torch dtype, as in safetensors/torch.py
SAFETENSORS_TO_TORCH_DTYPE = {
    "F64": torch.float64,
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "F8_E4M3": torch.float8_e4m3fn,
    "F8_E5M2": torch.float8_e5m2,
    "I64": torch.int64,
    "I32": torch.int32,
    "I16": torch.int16,
    "I8": torch.int8,
    "U64": torch.uint64,
    "U32": torch.uint32,
    "U16": torch.uint16,
    "U8": torch.uint8,
    "BOOL": torch.bool,
}
TORCH_TO_SAFETENSORS_DTYPE = {torch_dtype: name for name, torch_dtype in SAFETENSORS_TO_TORCH_DTYPE.items()}
DTYPE_SIZE_BYTES = {name: torch.empty((), dtype=torch_dtype).element_size()
                    for name, torch_dtype in SAFETENSORS_TO_TORCH_DTYPE.items()}


class FormatError(Exception):
    """A malformed or unsupported file."""


# ---- state_dict helpers

def clean_state_key(key):
    """Same as opengigaflow.pytorch.clean_state_key."""
    prefixes = ("module.", "_orig_mod.")
    while key.startswith(prefixes):
        key = key.split(".", 1)[1]
    return key


def clean_policy_state_dict(state_dict):
    """Strips the DDP / torch.compile prefixes; refuses inputs where two keys collide after stripping."""
    cleaned = collections.OrderedDict()
    for key, value in state_dict.items():
        clean_key = clean_state_key(key)
        if clean_key in cleaned:
            raise FormatError(f"keys collide after stripping prefixes: {clean_key!r}")
        cleaned[clean_key] = value
    return cleaned


def tensor_bytes(tensor):
    """The tensor's elements as little-endian bytes in row-major order."""
    flat = tensor.detach().cpu().contiguous().reshape(-1)
    return flat.view(torch.uint8).numpy().tobytes()


def load_pt_state_dict(path):
    state_dict = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state_dict, collections.abc.Mapping):
        raise FormatError(f"{path}: expected a state_dict (a mapping of names to tensors), got {type(state_dict)}")
    for key, value in state_dict.items():
        if not isinstance(key, str) or not isinstance(value, torch.Tensor):
            raise FormatError(f"{path}: entry {key!r} is not a str -> Tensor pair (is this a trainer state file?)")
    return clean_policy_state_dict(state_dict)


# ---- safetensors container

def write_safetensors(path, tensors, metadata=None):
    """Writes [(name, tensor), ...] in the given order, atomically (temporary file, fsync, rename)."""
    header = collections.OrderedDict()
    if metadata:
        if not all(isinstance(k, str) and isinstance(v, str) for k, v in metadata.items()):
            raise FormatError("metadata must map str to str")
        header["__metadata__"] = dict(metadata)
    payloads = []
    offset = 0
    for name, tensor in tensors:
        if name == "__metadata__" or name in header:
            raise FormatError(f"invalid or duplicate tensor name {name!r}")
        if tensor.dtype not in TORCH_TO_SAFETENSORS_DTYPE:
            raise FormatError(f"tensor {name!r}: dtype {tensor.dtype} has no safetensors equivalent here")
        payload = tensor_bytes(tensor)
        dtype = TORCH_TO_SAFETENSORS_DTYPE[tensor.dtype]
        assert len(payload) == tensor.numel() * DTYPE_SIZE_BYTES[dtype]
        header[name] = {"dtype": dtype, "shape": list(tensor.shape), "data_offsets": [offset, offset + len(payload)]}
        offset += len(payload)
        payloads.append(payload)
    header_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
    header_bytes += b" " * ((8 - len(header_bytes) % 8) % 8)
    if len(header_bytes) > MAX_HEADER_BYTES:
        raise FormatError(f"header of {len(header_bytes)} bytes exceeds the format's limit")

    directory = os.path.dirname(os.path.abspath(path))
    temporary_path = f"{path}.tmp.{os.getpid()}"
    try:
        with open(temporary_path, "xb") as file:
            file.write(struct.pack("<Q", len(header_bytes)))
            file.write(header_bytes)
            for payload in payloads:
                file.write(payload)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary_path, path)
    except BaseException:
        if os.path.exists(temporary_path):
            os.remove(temporary_path)
        raise
    directory_fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def _reject_duplicate_keys(pairs):
    result = collections.OrderedDict()
    for key, value in pairs:
        if key in result:
            raise FormatError(f"duplicate key {key!r} in header")
        result[key] = value
    return result


def _reject_constant(name):
    raise FormatError(f"non-standard JSON constant {name} in header")


def read_safetensors(path):
    """Returns ([(name, dtype, shape, raw bytes)] in file order, metadata dict). Validates like the C++ reader."""
    with open(path, "rb") as file:
        data = file.read()
    if len(data) < 8:
        raise FormatError(f"{path}: shorter than the 8-byte length prefix")
    (header_length,) = struct.unpack("<Q", data[:8])
    if header_length > MAX_HEADER_BYTES or 8 + header_length > len(data):
        raise FormatError(f"{path}: invalid header length {header_length} for a file of {len(data)} bytes")
    header_text = data[8:8 + header_length]
    if not header_text.startswith(b"{"):
        raise FormatError(f"{path}: header does not start with '{{'")
    header = json.loads(header_text.decode("utf-8"), object_pairs_hook=_reject_duplicate_keys,
                        parse_constant=_reject_constant)
    if not isinstance(header, dict):
        raise FormatError(f"{path}: header is not an object")
    data_section = memoryview(data)[8 + header_length:]

    metadata = header.pop("__metadata__", {})
    if not isinstance(metadata, dict) or not all(isinstance(v, str) for v in metadata.values()):
        raise FormatError(f"{path}: __metadata__ must map str to str")
    entries = []
    for index, (name, info) in enumerate(header.items()):
        if not isinstance(info, dict) or set(info) != {"dtype", "shape", "data_offsets"}:
            raise FormatError(f"{path}: tensor {name!r}: needs exactly dtype, shape and data_offsets")
        dtype, shape, offsets = info["dtype"], info["shape"], info["data_offsets"]
        if dtype not in SAFETENSORS_TO_TORCH_DTYPE:
            raise FormatError(f"{path}: tensor {name!r}: unsupported dtype {dtype!r}")
        if not isinstance(shape, list) or not all(type(d) is int and d >= 0 for d in shape):
            raise FormatError(f"{path}: tensor {name!r}: invalid shape {shape!r}")
        if (not isinstance(offsets, list) or len(offsets) != 2
                or not all(type(o) is int and o >= 0 for o in offsets) or offsets[0] > offsets[1]):
            raise FormatError(f"{path}: tensor {name!r}: invalid data_offsets {offsets!r}")
        element_count = 1
        for extent in shape:
            element_count *= extent
        if offsets[1] - offsets[0] != element_count * DTYPE_SIZE_BYTES[dtype]:
            raise FormatError(f"{path}: tensor {name!r}: data_offsets do not match shape and dtype")
        entries.append((offsets[0], offsets[1], index, name, dtype, shape))
    entries.sort()
    expected_begin = 0
    for begin, end, _, name, _, _ in entries:
        if begin != expected_begin:
            raise FormatError(f"{path}: tensor {name!r}: data_offsets leave a hole or overlap")
        expected_begin = end
    if expected_begin != len(data_section):
        raise FormatError(f"{path}: tensors cover {expected_begin} bytes, data section has {len(data_section)}")
    tensors = [(name, dtype, shape, bytes(data_section[begin:end])) for begin, end, _, name, dtype, shape in entries]
    return tensors, metadata


def tensor_from_bytes(dtype, shape, raw):
    torch_dtype = SAFETENSORS_TO_TORCH_DTYPE[dtype]
    if len(raw) == 0:
        return torch.empty(shape, dtype=torch_dtype)
    # bytearray: a writable copy the tensor owns, so later in-place ops on the tensor are safe
    return torch.frombuffer(bytearray(raw), dtype=torch_dtype).reshape(shape)


def load_safetensors_state_dict(path):
    tensors, _ = read_safetensors(path)
    return collections.OrderedDict(
        (name, tensor_from_bytes(dtype, shape, raw)) for name, dtype, shape, raw in tensors)


def load_any_state_dict(path):
    """The state_dict a policy holds: a shared safetensors file comes with its critic_backbone.* copies."""
    if path.endswith(".safetensors"):
        tensors, metadata = read_safetensors(path)
        state_dict = clean_policy_state_dict(collections.OrderedDict(
            (name, tensor_from_bytes(dtype, shape, raw)) for name, dtype, shape, raw in tensors))
        if is_shared_network(metadata, path):
            state_dict = expand_shared_backbone(state_dict, path)
        return state_dict
    return load_pt_state_dict(path)


# ---- the shared network (one backbone for actor and critic)

SHARED_NETWORK_KEY = "design.shared_network"
ACTOR_BACKBONE_PREFIX = "actor_backbone."
CRITIC_BACKBONE_PREFIX = "critic_backbone."


def is_shared_network(metadata, path):
    """design.shared_network of a safetensors file: "true" or "false", absent = "false" (src/ppo/checkpoint.hpp)."""
    value = metadata.get(SHARED_NETWORK_KEY, "false")
    if value not in ("true", "false"):
        raise FormatError(f"{path}: {SHARED_NETWORK_KEY} is {value!r}, expected \"true\" or \"false\"")
    return value == "true"


def expand_shared_backbone(state_dict, path):
    """The state_dict of a shared policy: critic_backbone.<name> for every actor_backbone.<name>, the same tensor,
    inserted after the last actor_backbone.* entry (in PyTorch's order, the critic backbone's place)."""
    actor_keys = [key for key in state_dict if key.startswith(ACTOR_BACKBONE_PREFIX)]
    if not actor_keys:
        raise FormatError(f"{path}: {SHARED_NETWORK_KEY} is true, but there is no {ACTOR_BACKBONE_PREFIX}* tensor")
    if any(key.startswith(CRITIC_BACKBONE_PREFIX) for key in state_dict):
        raise FormatError(f"{path}: {SHARED_NETWORK_KEY} is true, but the file holds {CRITIC_BACKBONE_PREFIX}* tensors")
    expanded = collections.OrderedDict()
    for key, tensor in state_dict.items():
        expanded[key] = tensor
        if key == actor_keys[-1]:
            for actor_key in actor_keys:
                expanded[CRITIC_BACKBONE_PREFIX + actor_key[len(ACTOR_BACKBONE_PREFIX):]] = state_dict[actor_key]
    return expanded


def shared_backbone_problems(state_dict):
    """Why critic_backbone.* is not a copy of actor_backbone.* (an empty list when it is)."""
    actor_names = [key[len(ACTOR_BACKBONE_PREFIX):] for key in state_dict if key.startswith(ACTOR_BACKBONE_PREFIX)]
    critic_names = [key[len(CRITIC_BACKBONE_PREFIX):] for key in state_dict if key.startswith(CRITIC_BACKBONE_PREFIX)]
    if not actor_names:
        return [f"no {ACTOR_BACKBONE_PREFIX}* tensor"]
    actor_backbone = collections.OrderedDict(
        (name, state_dict[ACTOR_BACKBONE_PREFIX + name]) for name in actor_names)
    critic_backbone = collections.OrderedDict(
        (name, state_dict[CRITIC_BACKBONE_PREFIX + name]) for name in critic_names)
    return compare_state_dicts(
        actor_backbone, critic_backbone, ACTOR_BACKBONE_PREFIX + "*", CRITIC_BACKBONE_PREFIX + "*")


def collapse_shared_backbone(state_dict, path):
    """The state_dict without its critic_backbone.* copies, after checking that they are copies."""
    problems = shared_backbone_problems(state_dict)
    if problems:
        raise FormatError(f"{path} is not a shared network (--shared-network): " + "; ".join(problems[:5]))
    return collections.OrderedDict(
        (key, tensor) for key, tensor in state_dict.items() if not key.startswith(CRITIC_BACKBONE_PREFIX))


# ---- commands

def command_to_safetensors(arguments):
    state_dict = load_pt_state_dict(arguments.input)
    metadata = {"format": "pt"}
    if arguments.shared_network:
        state_dict = collapse_shared_backbone(state_dict, arguments.input)
        metadata[SHARED_NETWORK_KEY] = "true"
    write_safetensors(arguments.output, list(state_dict.items()), metadata)
    total_bytes = sum(t.numel() * t.element_size() for t in state_dict.values())
    print(f"wrote {arguments.output}: {len(state_dict)} tensors, {total_bytes} data bytes")
    if arguments.shared_network:
        print(f"note: one backbone for actor and critic ({SHARED_NETWORK_KEY}=true); its {CRITIC_BACKBONE_PREFIX}* "
              f"copies were checked and left out")
    elif any(key.startswith(CRITIC_BACKBONE_PREFIX) for key in state_dict) and not shared_backbone_problems(state_dict):
        print(f"note: {CRITIC_BACKBONE_PREFIX}* equals {ACTOR_BACKBONE_PREFIX}*: if this is a shared network, "
              f"convert it with --shared-network")
    return 0


def design_requirements(metadata):
    """What a reference policy needs before it can load a model of another network design than the default.

    The C++ trainer records the design in the metadata of its model files (src/ppo/checkpoint.hpp). A state_dict
    carries no such information, so the .pt file alone would load into a policy with the wrong activation.
    """
    requirements = []
    if metadata.get("design.trunk_activation") == "relu":
        requirements.append("policy.backbone_activation=relu")
    if metadata.get("design.encoder_norm") == "rms_norm":
        requirements.append(
            "RMSNorm encoders (extensions.encoder_norm=rms_norm), which the reference cannot build. The evaluation "
            "code in eval/ of this repository builds them when the run's config_full.yaml lies next to its "
            "config.yaml (eval/opengigaflow/ocean/cosim/arch.py, apply_trainer_extensions)")
    return requirements


def command_to_pt(arguments):
    tensors, metadata = read_safetensors(arguments.input)
    state_dict = collections.OrderedDict(
        (name, tensor_from_bytes(dtype, shape, raw)) for name, dtype, shape, raw in tensors)
    shared_network = is_shared_network(metadata, arguments.input)
    if shared_network:
        state_dict = expand_shared_backbone(state_dict, arguments.input)
    temporary_path = f"{arguments.output}.tmp.{os.getpid()}"
    torch.save(state_dict, temporary_path)
    os.replace(temporary_path, arguments.output)
    print(f"wrote {arguments.output}: {len(state_dict)} tensors")
    for requirement in design_requirements(metadata):
        print(f"note: this model is not of the reference's default design; a policy that loads it needs {requirement}")
    if shared_network:
        print(f"note: one backbone for actor and critic ({SHARED_NETWORK_KEY}=true), written twice as the state_dict "
              f"of such a policy holds it ({ACTOR_BACKBONE_PREFIX}* and {CRITIC_BACKBONE_PREFIX}*). A policy of the "
              "reference loads it as two equal backbones with the same outputs; the evaluation code in eval/ of this "
              "repository builds the shared policy when the run's config_full.yaml lies next to its config.yaml "
              "(extensions.shared_network)")
    return 0


def compare_state_dicts(first, second, first_label="first", second_label="second"):
    """Returns a list of difference descriptions (empty when the state_dicts are bit-identical)."""
    problems = []
    missing = [key for key in first if key not in second]
    extra = [key for key in second if key not in first]
    if missing:
        problems.append(f"{len(missing)} keys only in {first_label}: {missing[:10]}")
    if extra:
        problems.append(f"{len(extra)} keys only in {second_label}: {extra[:10]}")
    common_first_order = [key for key in first if key in second]
    common_second_order = [key for key in second if key in first]
    if common_first_order != common_second_order:
        problems.append("key order differs")
    for key in common_first_order:
        a, b = first[key], second[key]
        if a.dtype != b.dtype:
            problems.append(f"{key}: dtype {a.dtype} != {b.dtype}")
        elif tuple(a.shape) != tuple(b.shape):
            problems.append(f"{key}: shape {tuple(a.shape)} != {tuple(b.shape)}")
        elif tensor_bytes(a) != tensor_bytes(b):
            differing = int(np.count_nonzero(
                np.frombuffer(tensor_bytes(a), np.uint8) != np.frombuffer(tensor_bytes(b), np.uint8)))
            problems.append(f"{key}: {differing} bytes differ")
    return problems


def command_compare(arguments):
    first = load_any_state_dict(arguments.first)
    second = load_any_state_dict(arguments.second)
    problems = compare_state_dicts(first, second, arguments.first, arguments.second)
    total_bytes = sum(t.numel() * t.element_size() for t in first.values())
    if problems:
        print(f"MISMATCH between {arguments.first} and {arguments.second}:")
        for problem in problems:
            print(f"  {problem}")
        return 1
    print(f"identical: {len(first)} tensors, {total_bytes} data bytes; same keys, order, dtypes, shapes and bytes")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    to_safetensors = commands.add_parser("to-safetensors", help=".pt state_dict -> .safetensors")
    to_safetensors.add_argument("input")
    to_safetensors.add_argument("output")
    to_safetensors.add_argument(
        "--shared-network", action="store_true",
        help="the model has one backbone for actor and critic (extensions.shared_network): check that "
             "critic_backbone.* equals actor_backbone.*, store it once and record design.shared_network=true")
    to_safetensors.set_defaults(run=command_to_safetensors)
    to_pt = commands.add_parser("to-pt", help=".safetensors -> .pt state_dict")
    to_pt.add_argument("input")
    to_pt.add_argument("output")
    to_pt.set_defaults(run=command_to_pt)
    compare = commands.add_parser("compare", help="bit-exact comparison of two checkpoints (.pt or .safetensors)")
    compare.add_argument("first")
    compare.add_argument("second")
    compare.set_defaults(run=command_compare)
    arguments = parser.parse_args()
    try:
        return arguments.run(arguments)
    except FormatError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
