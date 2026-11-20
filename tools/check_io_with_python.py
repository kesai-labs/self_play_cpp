#!/usr/bin/env python3
"""Manual cross-check (not run by CTest): files written by the C++ io module are read correctly by Python.

Runs `spc_io_tool write-samples` (tests/io/io_tool.cpp) into a fresh build/io_python_check/ and checks:
  - events/events.out.tfevents.*: read with tensorboard's own record reader (PyRecordReader_New, which verifies
    both masked CRC-32Cs of every record and raises DataLossError on a mismatch) and decoded with tensorboard's
    protobuf classes; then read again with tensorboard's EventAccumulator (what the TensorBoard UI uses).
    A copy with one flipped byte must be rejected, which proves the reader really checks the CRCs.
  - sample.safetensors: decoded with plain Python + numpy, because the `safetensors` package is not installed in
    the reference venv. Checks the length prefix, 8-byte header padding, header fields, tiling and every value.
  - metrics.jsonl: every line parsed with Python's json module.
The expected values repeat the formulas in tests/io/io_tool.cpp; change both together.

Run from the repo root after building the tool (cmake --build --preset release -j 8 --target spc_io_tool):
    /home/jaeger/ordnung/internal/PufferDrive/.venv/bin/python tools/check_io_with_python.py
Exit code 0 and "all checks passed" on success; an AssertionError names the first mismatch.
"""

import glob
import json
import math
import os
import shutil
import struct
import subprocess
import sys

import numpy as np
from tensorboard.backend.event_processing import event_accumulator
from tensorboard.compat.proto import event_pb2
from tensorboard.compat.tensorflow_stub import errors, pywrap_tensorflow

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOL = os.path.join(REPO_ROOT, "build", "release", "tests", "io", "spc_io_tool")
SAMPLES_DIR = os.path.join(REPO_ROOT, "build", "io_python_check")

# ---- expected contents (tests/io/io_tool.cpp)
WALL_TIME_BASE = 1700000000.0
LOG_STEPS = 10
TAGS = ["SPS", "losses/policy_loss", "environment/score"]


def expected_metric(tag, k):
    if tag == "SPS":
        return 1000.0 + k * 10.5
    if tag == "losses/policy_loss":
        return -0.01 * k
    return math.nan if k == 5 else k / 8.0


def same_float32(actual, expected_double):
    """simple_value is float32: compare against the float32 rounding of the double that was logged."""
    expected = float(np.float32(expected_double))
    if math.isnan(expected):
        return math.isnan(actual)
    return actual == expected


def read_records_with_tensorboard(path):
    reader = pywrap_tensorflow.PyRecordReader_New(path)
    records = []
    while True:
        try:
            reader.GetNext()
        except errors.OutOfRangeError:  # clean end of file (anything partial raises DataLossError)
            break
        records.append(reader.record())
    return records


def check_events(events_dir):
    paths = glob.glob(os.path.join(events_dir, "events.out.tfevents.*"))
    assert len(paths) == 1, paths
    path = paths[0]
    name_parts = os.path.basename(path).split(".")
    assert name_parts[:3] == ["events", "out", "tfevents"] and name_parts[3] == "1700000000", name_parts
    assert name_parts[-1].isdigit() and name_parts[-2].isdigit(), name_parts  # pid, counter

    records = read_records_with_tensorboard(path)
    assert len(records) == 1 + LOG_STEPS * len(TAGS), len(records)
    events = [event_pb2.Event.FromString(record) for record in records]
    first = events[0]
    assert first.WhichOneof("what") == "file_version" and first.file_version == "brain.Event:2", first
    assert first.wall_time == WALL_TIME_BASE and first.step == 0, first
    index = 1
    for k in range(LOG_STEPS):
        for tag in TAGS:
            event = events[index]
            index += 1
            assert event.WhichOneof("what") == "summary", event
            assert event.step == k * 1000, (event.step, k)
            assert event.wall_time == WALL_TIME_BASE + k + 0.25, event.wall_time
            assert len(event.summary.value) == 1
            value = event.summary.value[0]
            assert value.tag == tag, value.tag
            assert value.WhichOneof("value") == "simple_value", value
            assert same_float32(value.simple_value, expected_metric(tag, k)), (tag, k, value.simple_value)
            # the re-serialized message must equal our bytes (no unknown or misencoded fields)
            assert event.SerializeToString() == records[index - 1], (tag, k)

    accumulator = event_accumulator.EventAccumulator(events_dir, size_guidance={event_accumulator.SCALARS: 0})
    accumulator.Reload()
    assert sorted(accumulator.Tags()["scalars"]) == sorted(TAGS), accumulator.Tags()
    for tag in TAGS:
        scalars = accumulator.Scalars(tag)
        assert len(scalars) == LOG_STEPS, (tag, len(scalars))
        for k, scalar in enumerate(scalars):
            assert scalar.step == k * 1000 and scalar.wall_time == WALL_TIME_BASE + k + 0.25, scalar
            assert same_float32(scalar.value, expected_metric(tag, k)), (tag, k, scalar.value)

    # negative control: a flipped payload byte must make tensorboard's reader fail
    corrupted_path = os.path.join(SAMPLES_DIR, "corrupted.tfevents")
    data = bytearray(open(path, "rb").read())
    data[len(data) // 2] ^= 0x01
    with open(corrupted_path, "wb") as file:
        file.write(data)
    try:
        read_records_with_tensorboard(corrupted_path)
    except errors.DataLossError:
        pass
    else:
        raise AssertionError("tensorboard's reader accepted a corrupted event file")
    finally:
        os.remove(corrupted_path)
    print(f"events ok: {len(records)} records in {os.path.basename(path)}, CRCs verified by tensorboard's reader, "
          f"EventAccumulator sees {len(TAGS)} tags x {LOG_STEPS} steps, corrupted copy rejected")


def check_safetensors(path):
    data = open(path, "rb").read()
    (header_length,) = struct.unpack("<Q", data[:8])
    assert (8 + header_length) % 8 == 0, header_length
    header_text = data[8:8 + header_length].decode("utf-8")
    assert header_text.startswith("{") and header_text.rstrip(" ").endswith("}"), header_text
    header = json.loads(header_text)
    assert header.pop("__metadata__") == {"format": "pt", "writer": "spc_io_tool"}
    assert list(header) == ["weights.f32", "counts.i64", "half.bf16", "flag.bool", "scalar.f64", "empty.f32"]
    data_section = data[8 + header_length:]
    offset = 0
    arrays = {}
    numpy_dtypes = {"F32": np.float32, "I64": np.int64, "BF16": np.uint16, "BOOL": np.bool_, "F64": np.float64}
    for name, info in header.items():
        assert set(info) == {"dtype", "shape", "data_offsets"}, info
        begin, end = info["data_offsets"]
        assert begin == offset, (name, begin, offset)  # tensors tile the data section in file order
        dtype = np.dtype(numpy_dtypes[info["dtype"]])
        assert end - begin == int(np.prod(info["shape"], dtype=np.int64)) * dtype.itemsize, name
        arrays[name] = np.frombuffer(data_section[begin:end], dtype=dtype).reshape(info["shape"])
        offset = end
    assert offset == len(data_section), (offset, len(data_section))

    assert header["weights.f32"]["dtype"] == "F32"
    assert np.array_equal(arrays["weights.f32"], (np.arange(12) * 0.5 - 3.0).astype(np.float32).reshape(3, 4))
    assert np.array_equal(arrays["counts.i64"], np.array([i * i * 1000003 - 7 for i in range(5)], dtype=np.int64))
    bf16_as_float = (arrays["half.bf16"].astype(np.uint32) << 16).view(np.float32)
    assert header["half.bf16"]["dtype"] == "BF16"
    assert np.array_equal(bf16_as_float, np.array([[1.0, 2.0], [-3.0, 0.0]], dtype=np.float32))
    assert header["flag.bool"]["dtype"] == "BOOL" and arrays["flag.bool"].tolist() == [True, False]
    assert header["scalar.f64"]["shape"] == [] and float(arrays["scalar.f64"]) == 2.718281828459045
    assert header["empty.f32"]["shape"] == [0, 4] and arrays["empty.f32"].size == 0
    print(f"safetensors ok: {len(header)} tensors, header {header_length} bytes (8-byte aligned data), "
          "values exact (decoded with plain Python + numpy; the safetensors package is not installed)")


def check_jsonl(path):
    lines = open(path, encoding="utf-8").read().splitlines()
    assert len(lines) == LOG_STEPS, len(lines)
    for k, line in enumerate(lines):
        record = json.loads(line)
        assert list(record) == ["step", "wall_time"] + TAGS, list(record)
        assert record["step"] == k * 1000 and isinstance(record["step"], int)
        assert record["wall_time"] == WALL_TIME_BASE + k + 0.25
        for tag in TAGS:
            expected = expected_metric(tag, k)
            if math.isnan(expected):
                assert record[tag] is None, (tag, k, record[tag])  # NaN is written as null
            else:
                assert record[tag] == expected, (tag, k, record[tag], expected)  # exact: shortest round trip
    print(f"jsonl ok: {len(lines)} lines, values exact, NaN as null")


def main():
    if not os.access(TOOL, os.X_OK):
        print(f"missing {TOOL}; build it with: cmake --build --preset release -j 8 --target spc_io_tool")
        return 2
    assert SAMPLES_DIR.startswith(os.path.join(REPO_ROOT, "build") + os.sep)
    shutil.rmtree(SAMPLES_DIR, ignore_errors=True)  # our own scratch directory in the gitignored build tree
    subprocess.run([TOOL, "write-samples", SAMPLES_DIR], check=True)
    check_events(os.path.join(SAMPLES_DIR, "events"))
    check_safetensors(os.path.join(SAMPLES_DIR, "sample.safetensors"))
    check_jsonl(os.path.join(SAMPLES_DIR, "metrics.jsonl"))
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
