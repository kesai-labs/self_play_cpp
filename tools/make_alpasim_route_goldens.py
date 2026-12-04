#!/usr/bin/env python3
"""Writes the references of tests/golden/alpasim_route/: alpasim-training's TeacherDriver (main 2469b83: three goals
from AlpaSim's route every timestep, the takeover continuing the ego's motion; the teacher the released weights were
evaluated with on the 441 scenes) replayed on the CPU over what AlpaSim's runtime sent the driver in real rollouts
(the folder's <scene>.trace.jsonl.gz, made by tools/alpasim_asl_trace.py from rollout.asl logs).

The replay is open loop: the ego's poses, the actors and the routes are the logged run's (whose driver was this teacher
on a GPU), the teacher's own integrator state follows its own outputs. Every drive records what the teacher computed:
its command, its goals, the states, sizes and goals it wrote into the shadow env (CRC32 of the arrays), the CRC32 of
the observation row its policy saw and the policy's outputs (the C++ tests put them in the network's place); once the
takeover's fit; at the end the replay's bytes. Written: <scene>.expected.txt (what the C++ driver must compute bit for
bit), <scene>.takeover.txt (the takeover's fit and state: numpy's least squares, which the C++ fit meets to numpy's
rounding), <scene>.expected.safetensors, scenes.txt and python_numeric.txt (fixed inputs through the reference's
route goals, pose fit and takeover state, numpy's unwrap and the goal write's arithmetic: what the C++ unit tests
compare with). It also prints how far the replayed commands are from the ones the logged run sent (the traces'
"return" lines): with the logged run's bins and weights that is the GPU's rounding (1e-5 in the steering angle, 1e-3
in the acceleration, apart from a tick where a stopped ego's clamp flips).

    PUFFERDRIVE_ROOT=<PufferDrive cda8d310 with its binding built for this Python> PYTHONDONTWRITEBYTECODE=1 \
    <alpasim-training at 2469b83>/.venv/bin/python -I -B tools/make_alpasim_route_goldens.py \
        --checkpoint <opengigaflow_v_1_0_0_seed_2000>/final_model.pt [--golden tests/golden/alpasim_route] \
        [--scenes <scene id> ...]
    ... tools/make_alpasim_route_goldens.py --numeric-only      only python_numeric.txt (no checkpoint, no simulator)

Both checkouts and their environments are only read (no bytecode is written). PufferDrive's simulator at that commit:
`git archive cda8d310` of the reference checkout into a scratch folder, there
`NO_TRAIN=1 CC=gcc <that python> -B setup.py build_ext --inplace --force`; alpasim-training imports it through
PUFFERDRIVE_ROOT. The committed files were made on 2026-12-04 from the rollout logs of the evaluation of the seed
2000 weights (eval441_teacher_s2000_1203) with that evaluation's bins.

The C++ test (tests/cosim/test_alpasim_driver.cpp) writes <scene>.expected.txt itself in the golden update mode;
this script is how the reference's version of those files is made. Every other file here is written by this script
alone.
"""

import argparse
import gzip
import json
import math
import struct
import tempfile
import zlib
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch

GOAL_RADIUS_M = 2.0  # alpasim-training's GlobalConfig defaults and the evaluation's flags
VRU_SIZE_PAD_M = 0.8
PARTNER_SPLIT_LENGTH_M = 7.0
FORCE_GT_DURATION_US = 1_700_000
CONTROL_TIMESTEP_US = 100_000
INIT_STEP = FORCE_GT_DURATION_US // CONTROL_TIMESTEP_US
SCENE_BIN_PLACEHOLDER = "${SCENE_BIN}"


def hex_double(value):
    return float(value).hex()


def hex_float32(value):
    return f"{struct.unpack('<I', struct.pack('<f', float(value)))[0]:08x}"


def crc_of(arrays):
    """CRC32 of arrays' bytes in order (int32 for integer arrays, float32 otherwise); None entries as a marker."""
    crc = 0
    for array in arrays:
        if array is None:
            crc = zlib.crc32(b"none", crc)
            continue
        array = np.asarray(array)
        dtype = np.int32 if np.issubdtype(array.dtype, np.integer) else np.float32
        crc = zlib.crc32(np.ascontiguousarray(array, dtype).tobytes(), crc)
    return f"{crc:08x}"


def replay_lines(replay_path, map_bin, placeholder):
    raw = zlib.decompress(Path(replay_path).read_bytes())
    header_length = struct.unpack("<I", raw[:4])[0]
    header = raw[4 : 4 + header_length].decode("utf-8")
    data_start = 4 + header_length + ((-(4 + header_length)) % 4)
    out = [f"replay_data {len(raw) - data_start}", "replay_header " + header.replace(str(map_bin), placeholder)]
    for name, meta in json.loads(header)["chunks"].items():
        chunk = raw[data_start + meta["offset"] : data_start + meta["offset"] + meta["nbytes"]]
        out.append(f"replay_chunk {name} {meta['nbytes']} {zlib.crc32(chunk):08x}")
    return out


def record_env_writes(env, current):
    def wrap(name, crc):
        original = getattr(env, name)

        def recorded(*args, **kwargs):
            current.setdefault(name, []).append(crc(args, kwargs))
            return original(*args, **kwargs)

        setattr(env, name, recorded)

    wrap("set_agent_states", lambda a, k: crc_of(list(a) + [k.get("steering")]))
    wrap("set_agent_sizes", lambda a, k: crc_of(a))
    wrap("set_agent_goals", lambda a, k: f"{int(a[0])}:{len(a[1])}:" + crc_of(a[1:]))


def trace_lines(path):
    with gzip.open(path, "rt") as file:
        return [json.loads(line) for line in file if line.strip()]


def waypoint_value(value):
    """A route waypoint's coordinate: the traces write the route's NaN padding as null."""
    return math.nan if value is None else float(value)


def policy_inputs(types, trace):
    """The drive requests of a trace as the driver server builds its PolicyInputs (driver_server.py consume_tick,
    proto_conversion.py policy_input_from_tick_buffer): the poses since the last drive sorted by time, the dynamic
    states in arrival order, the latest route. Yields (policy_input, logged_return or None)."""
    poses, states, route, step = [], [], None, 0
    pending = None
    for line in trace:
        kind = line["k"]
        if kind == "ego":
            for p in line["poses"]:
                poses.append(types.EgoPose(timestamp_us=int(p[0]), pose=types.Pose(
                    vec=types.Vec3(p[1], p[2], p[3]), quat=types.Quaternion(p[4], p[5], p[6], p[7]))))
            for s in line["states"]:
                states.append(types.DynamicState(angular_velocity=types.Vec3(s[3], s[4], s[5]),
                                                 linear_velocity=types.Vec3(s[0], s[1], s[2])))
        elif kind == "route":
            route = line
        elif kind == "drive":
            if pending is not None:
                yield pending, None
            actors = []
            for a in line["actors"]:
                qw, qx, qy, qz = a[4], a[5], a[6], a[7]
                yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
                actors.append(types.ActorObservation(actor_id=str(a[0]), x=float(a[1]), y=float(a[2]), z=float(a[3]),
                                                     yaw=yaw, length=float(a[8]), width=float(a[9]),
                                                     height=float(a[10]), label=str(a[11])))
            pending = types.PolicyInput(
                step_index=step, time_now_us=int(line["now"]), time_query_us=int(line["query"]), camera_images=(),
                ego_trajectory=types.Trajectory(poses=tuple(sorted(poses, key=lambda pose: pose.timestamp_us))),
                route_waypoints=tuple(types.RouteWaypoint(x=waypoint_value(w[0]), y=waypoint_value(w[1]),
                                                          z=waypoint_value(w[2])) for w in route["wp"]),
                route_timestamp_us=int(route["t"]), calibration=(), ego_dynamic_states=tuple(states),
                actor_states=tuple(actors),
            )
            step += 1
            poses, states = [], []
        elif kind == "return":
            yield pending, (line["steer"], line["accel"])
            pending = None
    if pending is not None:
        yield pending, None


def export_scene(scene_id, row, bins, checkpoint, trace_path, out, replay_dir, modules):
    teacher_driver, types, bin_io = modules
    bin_path = bins / row["bin_path"]
    bin_data = bin_io.read_bin(bin_path)
    driver = teacher_driver.TeacherDriver(
        bin_path, checkpoint, goal_radius=GOAL_RADIUS_M, device="cpu", stream_bev=False, init_step=INIT_STEP,
        replay=None, vru_size_pad_m=VRU_SIZE_PAD_M, partner_split_length_m=PARTNER_SPLIT_LENGTH_M,
        obs_replay_dir=replay_dir,
    )
    scene = driver._scene
    current = {}
    record_env_writes(scene.env, current)
    policy_steps = []
    original_forward = driver._teacher.forward_outputs
    original_capture = driver._obs_replay.capture
    original_goals = driver._goals.update
    takeover = {}
    original_motion, original_takeover = teacher_driver.motion_from_poses, teacher_driver.takeover_state

    def motion_from_poses(poses):
        result = original_motion(poses)
        takeover["poses"] = len(poses)
        takeover["motion"] = result
        return result

    def takeover_state(*args):
        result = original_takeover(*args)
        takeover["state"] = result
        return result

    teacher_driver.motion_from_poses, teacher_driver.takeover_state = motion_from_poses, takeover_state

    def forward_outputs(obs):
        outputs = original_forward(obs)
        current["obs"] = crc_of([outputs.obs.cpu().numpy().reshape(-1)])
        current["env_action"] = outputs.env_action.cpu().numpy().reshape(-1).astype(np.float32)
        return outputs

    def capture(obs, actions, aux, action_index=None):
        policy_steps.append({
            "action": np.asarray(actions, np.float32).reshape(-1),
            "action_index": int(np.asarray(action_index).reshape(-1)[0]),
            "value": float(aux["value"][0]),
            "entropy": float(aux["entropy"][0]),
            "probs": np.asarray(aux["policy_probs"], np.float32).reshape(-1),
            "pools": {name: np.asarray(counts, np.int16).reshape(-1) for name, counts in aux["pool"].items()},
        })
        return original_capture(obs, actions, aux, action_index)

    def goals_update(route_waypoints, position_xy, yaw):
        goals = original_goals(route_waypoints, position_xy, yaw)
        current["route_goals"] = np.array(goals, np.float64, copy=True)
        current["finite_waypoints"] = sum(math.isfinite(w.x) and math.isfinite(w.y) for w in route_waypoints)
        return goals

    driver._teacher.forward_outputs = forward_outputs
    driver._obs_replay.capture = capture
    driver._goals.update = goals_update

    lines = [(f"scene {scene_id} bin {row['bin_path']} slots {len(bin_data['agents'])} "
              f"init_step {INIT_STEP} num_goals {scene.num_goals}")]
    takeover_line = None
    deviations = []
    try:
        for tick, (policy_input, logged) in enumerate(policy_inputs(types, trace_lines(trace_path))):
            current.clear()
            output = driver.step(policy_input)
            if tick == 0:
                speed, lateral_speed, yaw_rate, accel_long = takeover["motion"]
                state = takeover["state"]
                takeover_line = (
                    f"takeover poses {takeover['poses']} speed {hex_double(speed)} lateral_speed "
                    f"{hex_double(lateral_speed)} yaw_rate {hex_double(yaw_rate)} accel_long {hex_double(accel_long)} "
                    f"state {hex_double(state[0])} {hex_double(state[1])} {hex_double(state[2])}"
                )
            steering = float(output.front_wheel_steering_angle_rad)
            accel = float(output.longitudinal_acceleration_mps2)
            states = current.get("set_agent_states", ["-"])
            sizes = current.get("set_agent_sizes", ["-"])
            goals = current.get("set_agent_goals", ["-"])
            assert len(states) == 1 and len(sizes) == 1 and len(goals) == 1, (tick, current.keys())
            route_goals = current["route_goals"].reshape(-1)
            lines.append(
                f"tick {tick} time {policy_input.time_now_us} steering {hex_double(steering)} accel {hex_double(accel)} "
                f"action {hex_float32(current['env_action'][0])} {hex_float32(current['env_action'][1])} "
                f"index {policy_steps[-1]['action_index']} "
                f"route {current['finite_waypoints']} " + " ".join(hex_double(v) for v in route_goals) + " "
                f"states {states[0]} sizes {sizes[0]} goals {goals[0]} obs {current['obs']} "
                f"slots {crc_of([np.array(sorted(scene._slots.values()), np.int32)])} "
                f"actors {len(policy_input.actor_states)} poses {len(policy_input.ego_trajectory.poses)}"
            )
            if logged is not None:
                deviations.append((steering - logged[0], accel - logged[1], steering, accel))
        driver.close()
    finally:
        teacher_driver.motion_from_poses, teacher_driver.takeover_state = original_motion, original_takeover
    replay = replay_dir / f"{scene_id}.replay.zlib"
    lines.extend(replay_lines(replay, bin_path, SCENE_BIN_PLACEHOLDER))
    (out / f"{scene_id}.expected.txt").write_text("\n".join(lines) + "\n")
    (out / f"{scene_id}.takeover.txt").write_text(takeover_line + "\n")
    from safetensors.torch import save_file

    tensors = {
        "action": torch.from_numpy(np.stack([p["action"] for p in policy_steps])),
        "action_index": torch.tensor([p["action_index"] for p in policy_steps], dtype=torch.int32),
        "value": torch.tensor([p["value"] for p in policy_steps], dtype=torch.float32),
        "entropy": torch.tensor([p["entropy"] for p in policy_steps], dtype=torch.float32),
        "probs": torch.from_numpy(np.stack([p["probs"] for p in policy_steps])),
    }
    for name in sorted(policy_steps[0]["pools"]):
        tensors[name] = torch.from_numpy(np.stack([p["pools"][name] for p in policy_steps]))
    save_file(tensors, str(out / f"{scene_id}.expected.safetensors"), metadata={"scene_id": scene_id})
    deviations = np.array(deviations)
    return len(policy_steps), deviations


def exact_quadratic_fit(t, values):
    """The least-squares parabola a t^2 + b t + c through (t, values) in exact rational arithmetic, its coefficients
    (a, b, c) rounded to the nearest doubles: what np.polyfit(t, values, 2) approximates."""
    t = [Fraction(float(value)) for value in t]
    values = [Fraction(float(value)) for value in values]
    power = [sum(x**k for x in t) for k in range(5)]
    rows = [
        [power[4], power[3], power[2], sum(x * x * v for x, v in zip(t, values))],
        [power[3], power[2], power[1], sum(x * v for x, v in zip(t, values))],
        [power[2], power[1], power[0], sum(values)],
    ]
    for column in range(3):  # Gauss-Jordan on the normal equations
        pivot = next(r for r in range(column, 3) if rows[r][column] != 0)
        rows[column], rows[pivot] = rows[pivot], rows[column]
        rows[column] = [value / rows[column][column] for value in rows[column]]
        for r in range(3):
            if r != column:
                rows[r] = [value - rows[r][column] * head for value, head in zip(rows[r], rows[column])]
    return [float(rows[k][3]) for k in range(3)]


def exact_motion(dynamics, poses):
    """dynamics.motion_from_poses with exact_quadratic_fit in np.polyfit's place, every other operation the same."""
    t = np.array([pose.timestamp_us for pose in poses]) / 1e6
    t = t - t[-1]
    recent = t >= -0.5 - 1e-6
    x = np.array([pose.pose.vec.x for pose in poses])
    y = np.array([pose.pose.vec.y for pose in poses])
    yaw = np.unwrap([dynamics.quaternion_yaw(p.pose.quat.w, p.pose.quat.x, p.pose.quat.y, p.pose.quat.z) for p in poses])
    fit_x, fit_y, fit_yaw = (exact_quadratic_fit(t[recent], values[recent]) for values in (x, y, yaw))
    cos_yaw, sin_yaw = math.cos(yaw[-1]), math.sin(yaw[-1])
    forward_speed = fit_x[1] * cos_yaw + fit_y[1] * sin_yaw
    lateral_speed = -fit_x[1] * sin_yaw + fit_y[1] * cos_yaw
    accel_long = 2.0 * (fit_x[0] * cos_yaw + fit_y[0] * sin_yaw)
    return float(forward_speed), float(lateral_speed), float(fit_yaw[1]), float(accel_long)


def write_numeric(path):
    """python_numeric.txt: fixed inputs and what the reference computes from them, one case per line, every double as
    float.hex() (NaN as nan), every float32 as its bits.

        unwrap <n> <n values> <n values of np.unwrap>
        route_goals <object> <rig x> <rig y> <rig yaw> <n> <n waypoints: x y> <3 goals: x y>
            RouteGoals.update of the object's next call (its calls are the lines of that number, in order)
        goal_write <3 goals in the bin frame: x y> <ego x> <ego y> <ego z> <x[3] y[3] z[3] dir_x[3] dir_y[3]>
            what ShadowScene.sync gives env.set_agent_goals for them, as the float32 the binding makes of it
        motion <n> <n poses: timestamp_us x y qw qx qy qz> numpy <4> exact <4>
            (forward_speed, lateral_speed, yaw_rate, accel_long) of dynamics.motion_from_poses, and the same with the
            parabolas fitted exactly (exact_quadratic_fit)
        takeover_state <speed> <yaw_rate> <accel_long> <wheelbase> <accel_long accel_lat steering>
    """
    from alpagym_distill import dynamics, route_goals
    from alpagym_runtime import types

    rng = np.random.default_rng(20261204)
    f32 = lambda value: float(np.float32(value))  # a value AlpaSim's wire carries
    lines = []

    # ---- np.unwrap
    cases = [[], [0.25], [0.0, math.pi], [0.0, -math.pi], [math.pi, 0.0], [-math.pi, math.pi], [3.0, -3.0, 3.0, -3.0],
             [0.5, 0.5 + math.pi, 0.5], [1.0, 1.0, 1.0], [3.1, -3.1, -3.0, 3.0, 3.1, -3.1, 0.0, 6.5, -6.5]]
    for _ in range(40):
        walk = np.cumsum(rng.uniform(-4.0, 4.0, int(rng.integers(2, 31))))
        cases.append(list(np.arctan2(np.sin(walk), np.cos(walk))))
    for values in cases:
        unwrapped = np.unwrap(values) if values else []
        lines.append(" ".join(["unwrap", str(len(values))] + [hex_double(v) for v in values]
                              + [hex_double(v) for v in unwrapped]))

    # ---- RouteGoals.update
    def goals_line(number, goals, rig, waypoints):
        result = goals.update(tuple(types.RouteWaypoint(x=x, y=y, z=0.0) for x, y in waypoints), (rig[0], rig[1]), rig[2])
        lines.append(" ".join(["route_goals", str(number)] + [hex_double(v) for v in rig] + [str(len(waypoints))]
                              + [hex_double(v) for w in waypoints for v in w]
                              + [hex_double(v) for v in np.asarray(result, np.float64).reshape(-1)]))

    def arc(count, spacing, curvature, lateral):
        points, x, y, heading = [], 800.0 / 19.0, lateral, 0.0
        for _ in range(count):
            points.append((f32(x), f32(y)))
            heading += curvature * spacing
            x += spacing * math.cos(heading)
            y += spacing * math.sin(heading)
        return points

    nan = (math.nan, math.nan)
    goals = route_goals.RouteGoals()
    rig = (f32(120.5), f32(-33.25), 0.7)
    goals_line(0, goals, rig, [nan] * 20)  # no route yet: straight ahead of the rig
    goals_line(0, goals, (f32(121.4), f32(-32.5), 0.71), arc(10, 80.0 / 19.0, 0.01, 0.3) + [nan] * 10)
    goals_line(0, goals, (f32(122.3), f32(-31.7), 0.72), [(f32(42.0), f32(0.1))] + [nan] * 19)  # one point: kept
    goals_line(0, goals, (f32(123.2), f32(-30.9), 0.73), [(f32(42.0), f32(0.0)), (f32(42.3), f32(0.1)), (f32(42.6), f32(0.3))])
    goals_line(0, goals, (f32(124.1), f32(-30.1), 0.74), [(f32(42.0), f32(0.0)), (f32(42.5), f32(0.0)), (f32(42.5), f32(0.0))])
    goals_line(0, goals, (f32(125.0), f32(-29.3), 0.75),
               [(math.nan, f32(1.0)), (f32(42.0), math.inf), (f32(43.0), f32(0.5)), (f32(47.0), -math.inf), (f32(51.0), f32(1.5))])
    goals_line(0, goals, (f32(125.9), f32(-28.5), 0.76), [])  # an empty route: kept
    for number in range(1, 41):
        goals = route_goals.RouteGoals()
        rig = [f32(rng.uniform(-800.0, 800.0)), f32(rng.uniform(-800.0, 800.0)), float(rng.uniform(-math.pi, math.pi))]
        for _ in range(4):
            finite = int(rng.integers(0, 21))
            spacing = float(rng.choice([80.0 / 19.0, 80.0 / 19.0, 0.02]))  # a short route now and then
            goals_line(number, goals, tuple(rig),
                       arc(finite, spacing, float(rng.uniform(-0.03, 0.03)), float(rng.uniform(-2.0, 2.0)))
                       + [nan] * (20 - finite))
            rig = [f32(rig[0] + rng.uniform(0.0, 2.0)), f32(rig[1] + rng.uniform(-0.5, 0.5)), rig[2] + float(rng.uniform(-0.05, 0.05))]

    # ---- the goal write (shadow_scene.py ShadowScene.sync, its three lines before env.set_agent_goals; the binding
    # reads every array as float32)
    def goal_write_line(goals_bin, ego):
        goals32 = np.asarray(goals_bin, dtype=np.float32)
        steps = np.diff(np.vstack([[[ego[0], ego[1]]], goals32]), axis=0)
        directions = steps / np.maximum(np.linalg.norm(steps, axis=1, keepdims=True), 1e-6)
        written = [goals32[:, 0].copy(), goals32[:, 1].copy(), np.full(len(goals32), ego[2], np.float32),
                   directions[:, 0].copy(), directions[:, 1].copy()]
        lines.append(" ".join(["goal_write"] + [hex_double(v) for v in np.asarray(goals_bin, np.float64).reshape(-1)]
                              + [hex_double(v) for v in ego]
                              + [hex_float32(v) for array in written for v in np.asarray(array, np.float32)]))

    for _ in range(40):
        ego = [float(rng.uniform(-300.0, 300.0)), float(rng.uniform(-300.0, 300.0)), float(rng.uniform(-5.0, 5.0))]
        heading = float(rng.uniform(-math.pi, math.pi))
        bend = float(rng.uniform(-0.4, 0.4))
        points = [[ego[0] + d * math.cos(heading + k * bend), ego[1] + d * math.sin(heading + k * bend)]
                  for k, d in enumerate((42.1, 80.0, 280.0))]
        goal_write_line(points, ego)
    ego = [f32(12.5), f32(-7.25), 0.4]
    goal_write_line([[ego[0], ego[1]], [ego[0] + 30.0, ego[1]], [ego[0] + 230.0, ego[1]]], ego)  # goal 0 on the ego
    goal_write_line([[ego[0] + 40.0, ego[1] + 1.0], [ego[0] + 40.0, ego[1] + 1.0], [ego[0] + 40.0, ego[1] + 1.0]], ego)
    goal_write_line([[ego[0] + 3e-7, ego[1]], [ego[0] + 80.0, ego[1] + 2.0], [ego[0] + 280.0, ego[1] + 7.0]],
                    [ego[0] - 4e-7, ego[1] + 2e-7, -0.3])  # a step shorter than 1e-6 m

    # ---- motion_from_poses
    def pose(timestamp_us, x, y, yaw, tilt=0.0):
        norm = math.sqrt(1.0 + 2.0 * tilt * tilt)
        return types.EgoPose(timestamp_us=int(timestamp_us), pose=types.Pose(
            vec=types.Vec3(f32(x), f32(y), 0.0),
            quat=types.Quaternion(f32(math.cos(0.5 * yaw) / norm), f32(tilt / norm), f32(-tilt / norm),
                                  f32(math.sin(0.5 * yaw) / norm))))

    def motion_line(poses):
        numpy_fit = dynamics.motion_from_poses(poses)
        exact = exact_motion(dynamics, poses)
        fields = []
        for p in poses:
            fields += [str(p.timestamp_us)] + [hex_double(v) for v in (p.pose.vec.x, p.pose.vec.y, p.pose.quat.w,
                                                                    p.pose.quat.x, p.pose.quat.y, p.pose.quat.z)]
        lines.append(" ".join(["motion", str(len(poses))] + fields + ["numpy"] + [hex_double(v) for v in numpy_fit]
                              + ["exact"] + [hex_double(v) for v in exact]))

    def driven(count, step_us, speed, accel, yaw0, yaw_rate, origin, last_us=16_545_318_531, jitter_us=0):
        poses = []
        for k in range(count):
            t_us = -(count - 1 - k) * step_us + (int(rng.integers(-jitter_us, jitter_us + 1)) if k < count - 1 else 0)
            t = t_us / 1e6
            along = speed * t + 0.5 * accel * t * t
            yaw = yaw0 + yaw_rate * t
            yaw = math.atan2(math.sin(yaw), math.cos(yaw))
            poses.append(pose(last_us + t_us, origin[0] + along * math.cos(yaw0) - 0.5 * speed * yaw_rate * t * t * math.sin(yaw0),
                              origin[1] + along * math.sin(yaw0) + 0.5 * speed * yaw_rate * t * t * math.cos(yaw0), yaw,
                              tilt=float(rng.uniform(-0.01, 0.01))))
        return poses

    for _ in range(30):  # AlpaSim's first drive: 20 poses, 100 ms apart, six of them in the last 0.5 s
        motion_line(driven(20, 100_000, float(rng.uniform(0.0, 30.0)), float(rng.uniform(-4.0, 2.0)),
                           float(rng.uniform(-math.pi, math.pi)), float(rng.uniform(-0.4, 0.4)),
                           (float(rng.uniform(-400.0, 400.0)), float(rng.uniform(-400.0, 400.0)))))
    for yaw0 in (math.pi - 0.01, -math.pi + 0.01, math.pi):  # a heading that crosses +-pi in and before the window
        for yaw_rate in (0.35, -0.35):
            motion_line(driven(20, 100_000, 12.0, 0.5, yaw0, yaw_rate, (55.0, -20.0)))
    for _ in range(10):  # uneven pose times
        motion_line(driven(int(rng.integers(3, 12)), 60_000, float(rng.uniform(0.0, 20.0)), float(rng.uniform(-3.0, 2.0)),
                           float(rng.uniform(-math.pi, math.pi)), float(rng.uniform(-0.3, 0.3)),
                           (float(rng.uniform(-50.0, 50.0)), float(rng.uniform(-50.0, 50.0))), jitter_us=20_000))
    motion_line(driven(3, 250_000, 8.0, -1.0, 0.3, 0.1, (5.0, 6.0)))  # three poses, the first exactly 0.5 s back
    edge = driven(7, 100_000, 9.0, 1.0, -2.0, -0.2, (-30.0, 12.0))  # around the window's start
    for shift_us, k in ((-1, 1), (99_998, 0)):  # 0.500001 s and 0.500002 s back: at the window's 1e-6 s slack
        moved = edge[k]
        edge[k] = types.EgoPose(timestamp_us=moved.timestamp_us + shift_us, pose=moved.pose)
    motion_line(edge)
    motion_line([pose(16_545_318_531 - 100_000 * (5 - k), 3.0, -2.0, 1.0) for k in range(6)])  # standing still

    # ---- takeover_state
    cases = [(0.0, 0.0, 0.0, 2.9), (0.5, 0.3, 1.0, 2.9), (-0.5, 0.3, -1.0, 2.9), (-6.0, 0.2, 0.3, 3.1),
             (20.0, 0.5, 3.0, 2.85), (20.0, -0.5, -7.0, 2.85), (1.5, 2.5, 2.5, 3.4), (1.5, -2.5, -5.0, 3.4),
             (1.0, 0.56, 0.0, 2.7), (0.999, 4.5, 0.0, 2.7)]
    for _ in range(60):
        cases.append((float(rng.uniform(-3.0, 40.0)), float(rng.uniform(-1.0, 1.0)), float(rng.uniform(-8.0, 4.0)),
                      float(rng.uniform(2.2, 4.5))))
    for case in cases:
        lines.append(" ".join(["takeover_state"] + [hex_double(v) for v in case]
                              + [hex_double(v) for v in dynamics.takeover_state(*case)]))
    path.write_text("\n".join(lines) + "\n")
    print(f"[export] {path}: {len(lines)} cases", flush=True)


def main():
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--checkpoint", type=Path, help="final_model.pt, its config.yaml beside it")
    parser.add_argument("--golden", type=Path, default=repo_root / "tests" / "golden" / "alpasim_route",
                        help="the folder with the traces, the bins and scene_manifest.jsonl; the outputs go there")
    parser.add_argument("--scenes", nargs="*", default=None)
    parser.add_argument("--numeric-only", action="store_true", help="write only python_numeric.txt")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if not args.scenes:
        write_numeric(args.golden / "python_numeric.txt")
    if args.numeric_only:
        return
    if args.checkpoint is None:
        parser.error("--checkpoint is required unless --numeric-only")

    from alpagym_distill.teacher import driver as teacher_driver
    from alpagym_runtime import types
    from alpagym_teacher_maps import bin_io

    import opengigaflow

    print(f"[export] opengigaflow from {opengigaflow.__file__}", flush=True)
    rows = {}
    for line in (args.golden / "scene_manifest.jsonl").read_text().splitlines()[1:]:
        row = json.loads(line)
        rows[row["alpasim_scene_id"]] = row
    traces = sorted(args.golden.glob("*.trace.jsonl.gz"))
    summary = [(f"goal_mode alpasim_route goal_radius {hex_double(GOAL_RADIUS_M)} vru_size_pad_m "
                f"{hex_double(VRU_SIZE_PAD_M)} partner_split_length_m {hex_double(PARTNER_SPLIT_LENGTH_M)} "
                f"init_step {INIT_STEP}")]
    with tempfile.TemporaryDirectory() as replay_dir:
        for trace_path in traces:
            scene_id = trace_path.name.removesuffix(".trace.jsonl.gz")
            if args.scenes and scene_id not in args.scenes:
                continue
            row = rows[scene_id]
            ticks, deviations = export_scene(scene_id, row, args.golden, args.checkpoint, trace_path, args.golden,
                                             Path(replay_dir), (teacher_driver, types, bin_io))
            summary.append(f"scene {scene_id} {row['bin_path']}")
            if len(deviations):
                print(f"[export] {scene_id}: {ticks} drives; against the logged run's commands: steering max "
                      f"|d| {np.abs(deviations[:, 0]).max():.3e} (mean {np.abs(deviations[:, 0]).mean():.3e}), accel "
                      f"max |d| {np.abs(deviations[:, 1]).max():.3e} (mean {np.abs(deviations[:, 1]).mean():.3e})",
                      flush=True)
    if not args.scenes:
        (args.golden / "scenes.txt").write_text("\n".join(summary) + "\n")


if __name__ == "__main__":
    main()
