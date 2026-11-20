#!/usr/bin/env python3
"""Regenerates the golden files of the io module in tests/golden/io/ (checked in; tests/io reads them).

Run from the repo root with the reference venv (needs torch, numpy, tensorboard; nothing else):
    /home/jaeger/ordnung/internal/PufferDrive/.venv/bin/python tools/make_io_golden.py

Outputs:
  tests/golden/io/converter_all_dtypes.safetensors
      Written by tools/convert_checkpoint.py from a small state_dict that covers every supported dtype, special
      float values (signed zero, subnormals, infinities, NaN with payload), integer extremes, a 0-d tensor, empty
      tensors, a non-contiguous tensor and a prefixed key. The order puts 8- and 4-byte tensors at misaligned
      offsets on purpose, so the C++ reader's realignment path is exercised. tests/io/test_safetensors_golden.cpp
      hard-codes the same values; change both together.
  tests/golden/io/tensorboard_scalars.tfevents
      Written with tensorboard's own protobuf classes (tensorboard.compat.proto) and RecordWriter, so the C++
      encoder in src/io/tensorboard_writer.cpp is compared with the official serializer byte for byte.
      tests/io/test_tensorboard_writer.cpp writes the same events; change both together.

The script also self-checks: the safetensors file read back by the converter equals the source state_dict, and a
.pt round trip through the converter (in build/io_golden_check/) is bit-identical.
"""

import collections
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import convert_checkpoint  # noqa: E402

from tensorboard.compat.proto import event_pb2, summary_pb2  # noqa: E402
from tensorboard.summary.writer.record_writer import RecordWriter  # noqa: E402

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GOLDEN_DIR = os.path.join(REPO_ROOT, "tests", "golden", "io")
CHECK_DIR = os.path.join(REPO_ROOT, "build", "io_golden_check")


def from_bits(bits, numpy_bits_dtype, torch_dtype):
    """A tensor of `torch_dtype` with exactly these bit patterns."""
    signed = {np.uint8: torch.uint8, np.uint16: torch.int16}[numpy_bits_dtype]
    array = np.array(bits, dtype=numpy_bits_dtype)
    if numpy_bits_dtype is np.uint16:
        array = array.view(np.int16)
    return torch.from_numpy(array.copy()).to(signed).view(torch_dtype)


def golden_state_dict():
    state_dict = collections.OrderedDict()
    state_dict["f64.matrix"] = torch.tensor([[0.0, -0.0, 1.5], [-2.25, 1e-310, 1.7976931348623157e308]],
                                            dtype=torch.float64)
    # +inf, -inf, NaN with payload 1 (the payload must survive the round trip)
    state_dict["f64.special"] = torch.from_numpy(
        np.array([0x7FF0000000000000, 0xFFF0000000000000, 0x7FF8000000000001], dtype=np.uint64).view(np.float64).copy())
    state_dict["f32.cube"] = (torch.arange(8, dtype=torch.float32) * 0.375 - 1.0).reshape(2, 2, 2)
    state_dict["f32.scalar"] = torch.tensor(0.1, dtype=torch.float32)  # 0-d
    # non-contiguous (a transposed view); stored row-major: [[0, 3], [1, 4], [2, 5]]
    state_dict["f32.transposed"] = torch.arange(6, dtype=torch.float32).reshape(2, 3).t()
    # 1.0, -2.0, 65504 (largest), smallest subnormal
    state_dict["f16.vector"] = from_bits([0x3C00, 0xC000, 0x7BFF, 0x0001], np.uint16, torch.float16)
    # 1.0, -1.0, largest finite, smallest subnormal
    state_dict["bf16.vector"] = from_bits([0x3F80, 0xBF80, 0x7F7F, 0x0001], np.uint16, torch.bfloat16)
    state_dict["i64.vector"] = torch.tensor([-2**63, -1, 2**63 - 1], dtype=torch.int64)
    state_dict["i32.matrix"] = torch.tensor([[-2**31, -7], [0, 2**31 - 1]], dtype=torch.int32)
    state_dict["i16.vector"] = torch.tensor([-32768, 12345, 32767], dtype=torch.int16)
    state_dict["i8.vector"] = torch.tensor([-128, -1, 0, 127], dtype=torch.int8)
    state_dict["u8.vector"] = torch.tensor([0, 1, 127, 128, 255], dtype=torch.uint8)
    state_dict["bool.vector"] = torch.tensor([True, False, True])
    state_dict["u16.vector"] = torch.from_numpy(np.array([0, 65535], dtype=np.uint16))
    state_dict["u32.vector"] = torch.from_numpy(np.array([0, 4294967295], dtype=np.uint32))
    state_dict["u64.vector"] = torch.from_numpy(np.array([0, 2**64 - 1], dtype=np.uint64))
    # 1.0, -1.0, 448 (largest)
    state_dict["f8_e4m3.vector"] = from_bits([0x38, 0xB8, 0x7E], np.uint8, torch.float8_e4m3fn)
    # 1.0, -1.0, 57344 (largest)
    state_dict["f8_e5m2.vector"] = from_bits([0x3C, 0xBC, 0x7B], np.uint8, torch.float8_e5m2)
    state_dict["empty.f32"] = torch.zeros(0, dtype=torch.float32)
    state_dict["empty.i64"] = torch.zeros(2, 0, 3, dtype=torch.int64)
    state_dict["scalar.i64"] = torch.tensor(42, dtype=torch.int64)
    # the converter strips DDP / torch.compile prefixes: this becomes "prefixed.weight"
    state_dict["_orig_mod.module.prefixed.weight"] = torch.tensor([0.5, -0.5], dtype=torch.float32)
    return state_dict


GOLDEN_METADATA = {"format": "pt", "note": "golden für spc_io"}  # non-ASCII on purpose


def write_safetensors_golden():
    source = golden_state_dict()
    cleaned = convert_checkpoint.clean_policy_state_dict(source)
    path = os.path.join(GOLDEN_DIR, "converter_all_dtypes.safetensors")
    convert_checkpoint.write_safetensors(path, list(cleaned.items()), GOLDEN_METADATA)

    # self-check 1: the converter reads back what it wrote
    tensors, metadata = convert_checkpoint.read_safetensors(path)
    assert metadata == GOLDEN_METADATA, metadata
    read_back = convert_checkpoint.load_safetensors_state_dict(path)
    problems = convert_checkpoint.compare_state_dicts(cleaned, read_back, "source", "golden file")
    assert not problems, problems
    # self-check 2: .pt -> safetensors -> .pt is bit-identical
    os.makedirs(CHECK_DIR, exist_ok=True)
    pt_path = os.path.join(CHECK_DIR, "golden_source.pt")
    torch.save(source, pt_path)
    reloaded = convert_checkpoint.load_pt_state_dict(pt_path)
    problems = convert_checkpoint.compare_state_dicts(cleaned, reloaded, "source", "reloaded .pt")
    assert not problems, problems
    print(f"wrote {path} ({os.path.getsize(path)} bytes, {len(tensors)} tensors)")


def scalar_event(tag, value, step, wall_time):
    summary = summary_pb2.Summary(value=[summary_pb2.Summary.Value(tag=tag, simple_value=value)])
    return event_pb2.Event(wall_time=wall_time, step=step, summary=summary)


# (tag, value, step, wall_time); test_tensorboard_writer.cpp repeats this list
GOLDEN_SCALARS = [
    ("SPS", 12345.5, 0, 1700000001.25),
    ("losses/policy_loss", -0.0125, 1, 1700000002.0),
    ("environment/score", math.nan, 2**40, 1700000003.125),
    ("learning_rate", math.inf, -3, 1700000004.0),
    ("environment/größe", -math.inf, 7, 0.0),  # wall_time 0 is a proto3 default and is not serialized
    ("zero", 0.0, 0, 1700000005.0),            # step 0 likewise; simple_value 0.0 is (oneof member)
]
GOLDEN_FILE_VERSION_WALL_TIME = 1700000000.5


def write_tensorboard_golden():
    path = os.path.join(GOLDEN_DIR, "tensorboard_scalars.tfevents")
    with open(path, "wb") as file:
        writer = RecordWriter(file)
        writer.write(event_pb2.Event(wall_time=GOLDEN_FILE_VERSION_WALL_TIME,
                                     file_version="brain.Event:2").SerializeToString())
        for tag, value, step, wall_time in GOLDEN_SCALARS:
            writer.write(scalar_event(tag, value, step, wall_time).SerializeToString())
        writer.flush()
    print(f"wrote {path} ({os.path.getsize(path)} bytes, {1 + len(GOLDEN_SCALARS)} records)")


def main():
    os.makedirs(GOLDEN_DIR, exist_ok=True)
    write_safetensors_golden()
    write_tensorboard_golden()


if __name__ == "__main__":
    main()
