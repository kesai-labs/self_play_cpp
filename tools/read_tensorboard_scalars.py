#!/usr/bin/env python3
"""Reads the scalars of TensorBoard event files without any package (standard library only).

    python3 tools/read_tensorboard_scalars.py <run dir or event file>... [--tags] [--tag NAME]... [--every N]
                                              [--max-step S]

Prints one JSON object per scalar: {"file", "tag", "step", "wall_time", "value"}, in file order. With --tags it
prints the tags and how many points each has instead. Used to compare a run of this trainer with a run of the
reference on a machine that has no TensorBoard installed (the cluster's login node). It can also be imported:
read_scalars(paths) returns {tag: [(step, wall_time, value), ...]} sorted by step, later files winning a tie.

File format (TFRecord): per record uint64 length, uint32 CRC of the length, the bytes, uint32 CRC of the bytes.
The CRCs are not checked. A record is an Event protobuf: wall_time (field 1, double), step (2, varint), summary
(5) with repeated value (1), each with tag (1) and either simple_value (2, float32) or a tensor (8) of one float
or double. A truncated last record (a run that is still writing) ends the file silently.
"""
import argparse
import glob
import json
import os
import struct
import sys


def read_varint(data, position):
    value = 0
    shift = 0
    while True:
        byte = data[position]
        position += 1
        value |= (byte & 0x7F) << shift
        if byte < 0x80:
            return value, position
        shift += 7


def fields(data):
    """Yields (field number, wire type, value) of one protobuf message; length-delimited values as memoryview."""
    position = 0
    end = len(data)
    while position < end:
        key, position = read_varint(data, position)
        number, wire_type = key >> 3, key & 7
        if wire_type == 0:
            value, position = read_varint(data, position)
        elif wire_type == 1:
            value = bytes(data[position:position + 8])
            position += 8
        elif wire_type == 2:
            length, position = read_varint(data, position)
            value = data[position:position + length]
            position += length
        elif wire_type == 5:
            value = bytes(data[position:position + 4])
            position += 4
        else:
            raise ValueError(f"unsupported protobuf wire type {wire_type}")
        yield number, wire_type, value


def tensor_scalar(tensor):
    """The single value of a TensorProto of dtype float (1) or double (2), or None."""
    dtype = 0
    content = None
    value = None
    for number, wire_type, field in fields(tensor):
        if number == 1 and wire_type == 0:
            dtype = field
        elif number == 4 and wire_type == 2:
            content = bytes(field)
        elif number == 5:  # float_val, packed or not
            raw = bytes(field)
            if len(raw) >= 4:
                value = struct.unpack("<f", raw[:4])[0]
        elif number == 6:  # double_val
            raw = bytes(field)
            if len(raw) >= 8:
                value = struct.unpack("<d", raw[:8])[0]
    if value is None and content is not None:
        if dtype == 1 and len(content) >= 4:
            value = struct.unpack("<f", content[:4])[0]
        elif dtype == 2 and len(content) >= 8:
            value = struct.unpack("<d", content[:8])[0]
    return value


def event_scalars(event):
    """[(tag, step, wall_time, value)] of one Event message."""
    wall_time = 0.0
    step = 0
    summaries = []
    for number, wire_type, field in fields(event):
        if number == 1 and wire_type == 1:
            wall_time = struct.unpack("<d", field)[0]
        elif number == 2 and wire_type == 0:
            step = field
        elif number == 5 and wire_type == 2:
            summaries.append(field)
    scalars = []
    for summary in summaries:
        for number, wire_type, value_message in fields(summary):
            if number != 1 or wire_type != 2:
                continue
            tag = None
            value = None
            for value_number, value_wire_type, field in fields(value_message):
                if value_number == 1 and value_wire_type == 2:
                    tag = bytes(field).decode("utf-8", "replace")
                elif value_number == 2 and value_wire_type == 5:
                    value = struct.unpack("<f", field)[0]
                elif value_number == 8 and value_wire_type == 2:
                    value = tensor_scalar(field)
            if tag is not None and value is not None:
                scalars.append((tag, step, wall_time, value))
    return scalars


def file_scalars(path):
    """Yields (tag, step, wall_time, value) of one event file."""
    with open(path, "rb") as event_file:
        data = memoryview(event_file.read())
    position = 0
    while position + 12 <= len(data):
        (length,) = struct.unpack_from("<Q", data, position)
        start = position + 12
        if start + length + 4 > len(data):
            return  # the writer has not finished this record
        yield from event_scalars(data[start:start + length])
        position = start + length + 4


def event_files(paths):
    """The event files behind the arguments: a file is itself, a directory its events.out.tfevents.* by name."""
    files = []
    for path in paths:
        if os.path.isdir(path):
            files.extend(sorted(glob.glob(os.path.join(path, "events.out.tfevents.*"))))
        else:
            files.append(path)
    return files


def read_scalars(paths):
    """{tag: [(step, wall_time, value)]} over all files, sorted by step; a later file replaces an equal step."""
    by_tag = {}
    for path in event_files(paths):
        for tag, step, wall_time, value in file_scalars(path):
            by_tag.setdefault(tag, {})[step] = (step, wall_time, value)
    return {tag: [points[step] for step in sorted(points)] for tag, points in by_tag.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+")
    parser.add_argument("--tags", action="store_true", help="list the tags and their point counts")
    parser.add_argument("--tag", action="append", default=[], help="only this tag (repeatable)")
    parser.add_argument("--every", type=int, default=1, help="print every N-th point of a tag")
    parser.add_argument("--max-step", type=float, default=float("inf"), help="skip points beyond this step")
    arguments = parser.parse_args()
    if arguments.tags:
        for tag, points in sorted(read_scalars(arguments.paths).items()):
            print(f"{len(points):8d}  {tag}  steps {points[0][0]} .. {points[-1][0]}")
        return
    for path in event_files(arguments.paths):
        seen = {}
        for tag, step, wall_time, value in file_scalars(path):
            if (arguments.tag and tag not in arguments.tag) or step > arguments.max_step:
                continue
            seen[tag] = seen.get(tag, 0) + 1
            if (seen[tag] - 1) % arguments.every:
                continue
            json.dump({"file": os.path.basename(path), "tag": tag, "step": step, "wall_time": wall_time,
                       "value": value}, sys.stdout)
            sys.stdout.write("\n")


if __name__ == "__main__":
    main()
