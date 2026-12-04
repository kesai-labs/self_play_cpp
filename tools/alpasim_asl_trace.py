#!/usr/bin/env python3
"""The driver's side of an AlpaSim rollout log (rollout.asl) as JSON lines: every message AlpaSim's runtime sent to
the driver, in the log's order, and the driver's answers. The inputs of tests/golden/alpasim_route/ are such traces
(tests/golden/README.md); tools/make_alpasim_route_goldens.py and the C++ tests replay them.

    PYTHONDONTWRITEBYTECODE=1 <alpasim>/.venv/bin/python -I -B tools/alpasim_asl_trace.py <rollout.asl> \
        <out.trace.jsonl.gz> [--summary]

Needs AlpaSim's protocol (alpasim_grpc.v0.logging_pb2: AlpaSim's own environment, only read). A run keeps its
rollout.asl files with runtime.simulation_config.save_rollout_log=true (KEEP_ROLLOUT_LOGS=all in
eval/scripts/slurm/eval_alpasim.sh; about 36 MB per scene).

Lines (numbers are the protocol's float32 values as doubles, which JSON round-trips exactly; a NaN is null):
    {"k":"session","uuid":<session uuid>}                                                    start_session
    {"k":"image","n":<count>}                                                               camera images in a row
    {"k":"ego","poses":[[t_us,x,y,z,qw,qx,qy,qz],...],"states":[[vx,vy,vz,wx,wy,wz],...]}   submit_egomotion_observation
    {"k":"route","t":t_us,"wp":[[x,y,z],...]}                                               submit_route (rig frame)
    {"k":"gt"}                                                                              submit_recording_ground_truth
    {"k":"drive","now":t_us,"query":t_us,"actors":[[id,x,y,z,qw,qx,qy,qz,sx,sy,sz,label],...]}
    {"k":"return","steer":rad,"accel":mps2}                                                 the driver's DirectControl
"""

import gzip
import json
import math
import struct
import sys

from alpasim_grpc.v0.logging_pb2 import LogEntry


def entries(path):
    """The log's entries: each a 4-byte big-endian length and a LogEntry."""
    with open(path, "rb") as file:
        while True:
            prefix = file.read(4)
            if not prefix:
                return
            (size,) = struct.unpack(">L", prefix)
            chunk = file.read(size)
            if len(chunk) != size:
                raise IOError(f"{path}: truncated entry ({len(chunk)} of {size} bytes)")
            yield LogEntry.FromString(chunk)


def number(value):
    return None if math.isnan(value) else value


def trace_lines(asl):
    lines, counts, images = [], {}, 0

    def flush_images():
        nonlocal images
        if images:
            lines.append({"k": "image", "n": images})
            images = 0

    for entry in entries(asl):
        kind = entry.WhichOneof("log_entry")
        counts[kind] = counts.get(kind, 0) + 1
        if kind == "driver_camera_image":
            images += 1
            continue
        if kind == "driver_session_request":
            flush_images()
            lines.append({"k": "session", "uuid": entry.driver_session_request.session_uuid})
        elif kind == "driver_ego_trajectory":
            flush_images()
            message = entry.driver_ego_trajectory
            poses = [
                [int(p.timestamp_us), p.pose.vec.x, p.pose.vec.y, p.pose.vec.z,
                 p.pose.quat.w, p.pose.quat.x, p.pose.quat.y, p.pose.quat.z]
                for p in message.trajectory.poses
            ]
            states = [
                [s.linear_velocity.x, s.linear_velocity.y, s.linear_velocity.z,
                 s.angular_velocity.x, s.angular_velocity.y, s.angular_velocity.z]
                for s in message.dynamic_states
            ]
            lines.append({"k": "ego", "poses": poses, "states": states})
        elif kind == "route_request":
            flush_images()
            route = entry.route_request.route
            lines.append({"k": "route", "t": int(route.timestamp_us),
                          "wp": [[number(w.x), number(w.y), number(w.z)] for w in route.waypoints]})
        elif kind == "ground_truth_request":
            flush_images()
            lines.append({"k": "gt"})
        elif kind == "driver_request":
            flush_images()
            request = entry.driver_request
            actors = [
                [a.actor_id, a.pose_local_to_aabb.vec.x, a.pose_local_to_aabb.vec.y, a.pose_local_to_aabb.vec.z,
                 a.pose_local_to_aabb.quat.w, a.pose_local_to_aabb.quat.x, a.pose_local_to_aabb.quat.y,
                 a.pose_local_to_aabb.quat.z, a.aabb.size_x, a.aabb.size_y, a.aabb.size_z, a.actor_label]
                for a in request.actor_states
            ]
            lines.append({"k": "drive", "now": int(request.time_now_us), "query": int(request.time_query_us),
                          "actors": actors})
        elif kind == "driver_return":
            flush_images()
            response = entry.driver_return
            which = response.WhichOneof("decision")
            if which != "direct_control":
                raise ValueError(f"driver_return without direct_control: {which}")
            control = response.direct_control
            lines.append({"k": "return", "steer": control.front_wheel_steering_angle_rad,
                          "accel": control.longitudinal_acceleration_mps2})
    flush_images()
    return lines, counts


def main():
    asl, out = sys.argv[1], sys.argv[2]
    lines, counts = trace_lines(asl)
    # allow_nan=False: a NaN or an infinity outside the route's padding is an error, not a line JSON cannot hold
    text = "\n".join(json.dumps(line, separators=(",", ":"), allow_nan=False) for line in lines) + "\n"
    with open(out, "wb") as raw, gzip.GzipFile(filename="", mode="wb", compresslevel=9, fileobj=raw, mtime=0) as stream:
        stream.write(text.encode())
    if "--summary" in sys.argv:
        print(asl)
        print("  entries:", dict(sorted(counts.items())))
        letters = {"session": "S", "ego": "e", "route": "r", "gt": "g", "image": "i", "drive": "D", "return": "R"}
        print("  order (first 120):", "".join(letters[line["k"]] for line in lines)[:120])
        drives = [line for line in lines if line["k"] == "drive"]
        routes = [line for line in lines if line["k"] == "route"]
        first = next(i for i, line in enumerate(lines) if line["k"] == "drive")
        times = [p[0] for line in lines[:first] if line["k"] == "ego" for p in line["poses"]]
        print("  drives:", len(drives), "actors per drive:", min(len(d["actors"]) for d in drives), "to",
              max(len(d["actors"]) for d in drives))
        print("  poses before the first drive:", len(times), "the last ones relative to it (ms):",
              [(t - drives[0]["now"]) / 1000 for t in times][-8:])
        print("  routes:", len(routes), "finite waypoints per route:",
              sorted({sum(w[0] is not None and w[1] is not None for w in r["wp"]) for r in routes}), "of",
              sorted({len(r["wp"]) for r in routes}))


if __name__ == "__main__":
    main()
