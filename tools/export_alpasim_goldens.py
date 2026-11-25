"""Goldens of the AlpaSim driver (tests/golden/alpasim/, tests/cosim/test_alpasim_driver.cpp): the teacher of
alpasim-training (alpagym_distill/teacher/driver.py TeacherDriver, the policy the reference's AlpaSim evaluation drives
with) on real NuRec scene bins, driven closed loop by a stand-in AlpaSim.

The teacher runs as the reference's evaluation runs it (eval/scripts/kesai/7_eval_alpasim.sh: goal mode gt_time:5, goal
radius 2 m, VRU pad 0.8 m, partner split 7 m, the force-GT handover at step 17, an observation replay per scene), on
the CPU, with the reference's opengigaflow files it imports put back by tools/reference_cosim.py and the simulator
binding built for alpasim-training's Python. The stand-in AlpaSim feeds it what AlpaSim's runtime would: each tick the
ego's rig pose (with a little pitch and roll), its rig-frame velocity and yaw rate, and the scene's logged actors
(interpolated to the tick's time, with AlpaSim's labels; one scene also gets parked extras, so that more actors than
agent slots arrive); it moves the ego with a kinematic bicycle on the teacher's steering angle and acceleration. Every
tick records the input and what the teacher computed: its outputs, the states, sizes and goals it wrote into the
shadow env (CRC32 of the arrays), its goal window, the CRC32 of the observation row its policy saw and the policy's
outputs (the C++ test puts them in the network's place); at the end the replay's bytes.

Written into --out (default tests/golden/alpasim):
    scene_manifest.jsonl, nurec__*.bin   the scenes (a copy of --bins' rows and files)
    run/config.yaml, run/config_full.yaml  the settings of --run-dir (the test needs no model: it injects the
                                         policy's recorded outputs)
    scenes.txt                           the settings and the scenes
    <scene>.inputs.jsonl.gz              one tick's input per line (time, ego, actors)
    <scene>.expected.txt                 the route goals, per tick the outputs, the shadow env's writes and the
                                         observation's CRC, the replay's header and chunk CRCs
    <scene>.expected.safetensors         per tick the policy's outputs (action, class, value, entropy, probabilities,
                                         pool winners)
    python_numeric.txt                   this Python's math.hypot, math.dist and numpy's float arange on random and
                                         edge-case inputs (src/cosim/cosim_numeric.hpp ports them)
    results_*                            a synthetic evaluation's results as the reference computes them
                                         (src/cosim/alpasim_eval.hpp ports them): results_input.json (its scenes and
                                         failures), results_summary.json (AlpaSim's aggregate), results_expected.txt
                                         (what the reference job's results.txt snippet writes), results_scalars.txt
                                         (PyYAML's float spellings, the official score)
    camera_config.yaml                   alpasim-training's GlobalConfig.camera_config_yaml at 640 x 360 (the
                                         reference evaluation's cameras/student.yaml)
    selection_*                          the reference job's scene selection (its snippet, run here) on this folder's
                                         manifest with selection_list.txt: selection_expected.txt

Run with alpasim-training's Python (3.12, torch; it builds the reference's simulator binding for that Python in a
temporary copy of eval/; about a minute per scene):
    <alpasim-training>/.venv/bin/python -I -B tools/export_alpasim_goldens.py --bins <folder with
        scene_manifest.jsonl and the scenes' bins> --run-dir <a trained run: final_model.safetensors, config.yaml,
        config_full.yaml>
The goldens of 2026-11-24 come from run 1 (experiments/cpp_k_scaled_0085_1000 in the cluster's project folder): a trained
model drives, turns and moves along its goals, where the small tests/golden/cosim/run_reference only brakes.
alpasim-training is only imported (its own environment); nothing is written outside the temporary folder and --out.
"""

import argparse
import gzip
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "tools"))
import convert_checkpoint  # tools/convert_checkpoint.py: write_safetensors
import reference_cosim  # tools/reference_cosim.py: eval/ with the reference's files put back
from reference_cosim import (  # the exporters' shared helpers
    build_binding,
    hex_double,
    hex_float32,
    replay_lines,
    run_dir_with_pt,
)

# the scenes: pedestrians and a cyclist with stops, a turn with stops, a 90 degree turn, a fast road with trucks
SCENES = (
    "ca7accbc-3505",
    "7a824ffa-5404",
    "8a365ac2-e5d5",
    "32be03e4-a072",
)
EXTRA_ACTOR_SCENE = 0  # SCENES index that also gets parked extras (more actors than the bin's agent slots)
TICKS = 150
# 7_eval_alpasim.sh and alpasim-training's GlobalConfig defaults
GOAL_MODE = "gt_time:5"
GOAL_RADIUS_M = 2.0
VRU_SIZE_PAD_M = 0.8
PARTNER_SPLIT_LENGTH_M = 7.0
FORCE_GT_DURATION_US = 1_700_000
CONTROL_TIMESTEP_US = 100_000
INIT_STEP = FORCE_GT_DURATION_US // CONTROL_TIMESTEP_US
FIRST_TICK_OFFSET_US = FORCE_GT_DURATION_US + 60_037  # AlpaSim's control grid lies off the bin's 0.1 s grid
ALPASIM_WHEELBASE_M = 2.85  # alpagym_distill/dynamics.py: AlpaSim's vehicle model
LABELS = {0: "unknown", 1: "automobile", 2: "person", 3: "rider"}  # by the bin's agent type
SCENE_BIN_PLACEHOLDER = "${SCENE_BIN}"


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


def quaternion_from_euler(yaw, pitch, roll):
    """(w, x, y, z) of yaw about z, then pitch about y, then roll about x (ZYX)."""
    cy, sy = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
    cp, sp = math.cos(0.5 * pitch), math.sin(0.5 * pitch)
    cr, sr = math.cos(0.5 * roll), math.sin(0.5 * roll)
    return (
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    )


class StandInAlpaSim:
    """One scene's world: the ego moved by the teacher's commands, the logged actors replayed at the tick's time."""

    def __init__(self, bin_data, row, extra_actors):
        self.bin = bin_data
        self.row = row
        self.centroid = row["centroid"]
        self.rig_to_aabb = row["ego"]["rig_to_aabb"]
        self.ego_height = row["ego"]["dims"][2]
        ego = bin_data["agents"][0]["cols"]
        self.ego_log = ego
        x, y, h = ego["x"][INIT_STEP], ego["y"][INIT_STEP], ego["h"][INIT_STEP]
        ox, oy, _ = self.rig_to_aabb
        self.x = x + self.centroid[0] - (math.cos(h) * ox - math.sin(h) * oy)
        self.y = y + self.centroid[1] - (math.sin(h) * ox + math.cos(h) * oy)
        self.yaw = h
        self.speed = math.hypot(ego["vx"][INIT_STEP], ego["vy"][INIT_STEP])
        self.yaw_rate = 0.0
        self.extra_actors = extra_actors
        if extra_actors:  # parked cars 25-110 m around the ego's start
            self.extras = [
                (f"zz_parked_{j}", self.x + 25.0 + 7.0 * j, self.y + (-1.0) ** j * (4.0 + j), self.yaw + 0.3 * j)
                for j in range(12)
            ]

    def time_us(self, tick):
        return int(self.row["rig_t0_us"]) + FIRST_TICK_OFFSET_US + tick * CONTROL_TIMESTEP_US

    def _log_step(self, time_us):
        return (time_us - int(self.row["rig_t0_us"])) / (float(self.row["dt"]) * 1e6)

    def ego_z(self, time_us):
        ego = self.ego_log
        step = min(max(round(self._log_step(time_us)), 0), len(ego["z"]) - 1)
        return ego["z"][step] + self.centroid[2] + 0.5 * self.ego_height - self.rig_to_aabb[2]

    def actors(self, tick, time_us):
        step = self._log_step(time_us)
        actors = []
        for index, agent in enumerate(self.bin["agents"][1:], start=1):
            cols = agent["cols"]
            lo = math.floor(step)
            if not 0 <= lo < len(cols["x"]) or not cols["valid"][lo]:
                continue
            w = step - lo
            hi = lo + 1 if lo + 1 < len(cols["x"]) and cols["valid"][lo + 1] else lo
            x, y, z, length, width, height = (
                cols[name][lo] + w * (cols[name][hi] - cols[name][lo]) for name in ("x", "y", "z", "len", "wid", "hgt")
            )
            yaw = cols["h"][lo] + w * math.remainder(cols["h"][hi] - cols["h"][lo], math.tau)
            actors.append([
                f"obj_{index}",
                x + self.centroid[0],
                y + self.centroid[1],
                z + self.centroid[2] + 0.5 * height,
                yaw,
                length,
                width,
                height,
                LABELS.get(agent["type"], "unknown"),
            ])
        if self.extra_actors and 30 <= tick < 90:
            for actor_id, x, y, yaw in self.extras:
                actors.append([actor_id, x, y, self.ego_z(time_us) + 0.8, yaw, 4.6, 1.9, 1.6, "automobile"])
        if tick % 2:  # AlpaSim's order carries no meaning: the driver must not depend on it
            actors.reverse()
        return actors

    def ego_input(self, tick, time_us):
        pitch, roll = 0.01 * math.sin(0.3 * tick), 0.004 * math.cos(0.2 * tick)
        qw, qx, qy, qz = quaternion_from_euler(self.yaw, pitch, roll)
        return {
            "x": self.x, "y": self.y, "z": self.ego_z(time_us),
            "qw": qw, "qx": qx, "qy": qy, "qz": qz,
            "vx": self.speed, "vy": 0.02 * self.speed * math.sin(0.2 * tick), "wz": self.yaw_rate,
        }

    def apply(self, steering, accel):
        """A kinematic bicycle on the rig origin (rear axle) over one control step."""
        dt = CONTROL_TIMESTEP_US / 1e6
        self.speed = max(0.0, self.speed + accel * dt)
        self.yaw_rate = self.speed * math.tan(steering) / ALPASIM_WHEELBASE_M
        self.yaw += self.yaw_rate * dt
        self.x += self.speed * math.cos(self.yaw) * dt
        self.y += self.speed * math.sin(self.yaw) * dt


def policy_input(types, tick, time_us, ego, actors):
    pose = types.Pose(vec=types.Vec3(ego["x"], ego["y"], ego["z"]),
                      quat=types.Quaternion(ego["qw"], ego["qx"], ego["qy"], ego["qz"]))
    dynamic = types.DynamicState(angular_velocity=types.Vec3(0.0, 0.0, ego["wz"]),
                                 linear_velocity=types.Vec3(ego["vx"], ego["vy"], 0.0))
    return types.PolicyInput(
        step_index=tick, time_now_us=time_us, time_query_us=time_us + CONTROL_TIMESTEP_US, camera_images=(),
        ego_trajectory=types.Trajectory(poses=(types.EgoPose(timestamp_us=time_us, pose=pose),)),
        route_waypoints=(), route_timestamp_us=time_us, calibration=None, ego_dynamic_states=(dynamic,),
        actor_states=tuple(types.ActorObservation(*actor) for actor in actors),
    )


def record_env_writes(env, current):
    """Wraps the shadow env's setters to record the CRC of what the teacher writes each tick."""
    def wrap(name, crc):
        original = getattr(env, name)
        def recorded(*args, **kwargs):
            current.setdefault(name, []).append(crc(args, kwargs))
            return original(*args, **kwargs)
        setattr(env, name, recorded)
    wrap("set_agent_states", lambda a, k: crc_of(list(a) + [k.get("steering")]))
    wrap("set_agent_sizes", lambda a, k: crc_of(a))
    wrap("set_agent_goals", lambda a, k: f"{int(a[0])}:{len(a[1])}:" + crc_of(a[1:]))


def write_python_numerics(path):
    """math.hypot, math.dist (CPython's vector_norm, not libm's hypot) and np.arange of floats on random and edge-case
    inputs, as hex floats; arange as its count and the CRC32 of its float64 values."""
    rng = random.Random(7)

    def value():
        kind = rng.random()
        if kind < 0.4:
            return rng.uniform(-50.0, 50.0)
        if kind < 0.7:
            return rng.uniform(-1.0, 1.0) * 10.0 ** rng.uniform(-8.0, 3.0)
        return float(np.float32(rng.uniform(-40.0, 40.0)))  # float32 values, as the bins hold

    lines = []
    specials = [(0.0, 0.0), (3.0, 4.0), (0.0, -2.5), (1e-310, 3e-310), (1e300, 1e300), (0.1, 0.2), (-0.0, 5e-324),
                (math.inf, math.nan), (math.nan, 1.0)]
    for x, y in specials + [(value(), value()) for _ in range(3000)]:
        lines.append(f"hypot {x.hex()} {y.hex()} {math.hypot(x, y).hex()}")
    for _ in range(1000):
        px, py, qx, qy = value(), value(), value(), value()
        lines.append(f"dist {px.hex()} {py.hex()} {qx.hex()} {qy.hex()} {math.dist((px, py), (qx, qy)).hex()}")
    cases = [(0.0, 125.3, 30.0), (12.5, 12.5, 20.0), (0.1, 0.3, 0.1), (0.0, -5.0, 1.0)]
    for _ in range(400):
        start = rng.uniform(0.0, 300.0)
        cases.append((start, start + rng.uniform(-10.0, 800.0), rng.choice([rng.uniform(20.0, 200.0), 30.0, 0.1])))
    for start, stop, step in cases:
        values = np.arange(start, stop, step)
        lines.append(f"arange {start.hex()} {stop.hex()} {step.hex()} {len(values)} "
                     f"{zlib.crc32(np.ascontiguousarray(values, np.float64).tobytes()):08x}")
    Path(path).write_text("\n".join(lines) + "\n")


RESULTS_SCRIPT = "scripts/kesai/7_eval_alpasim.sh"  # the reference job: its results.txt snippet


def write_results_goldens(out, reference_root, work):
    """A synthetic evaluation through the reference's results code: the snippet of the reference job that writes
    results.txt (read from the reference checkout, run here), PyYAML's float spellings and _official_score's rounding."""
    import statistics

    import yaml  # alpasim-training's environment has PyYAML

    script = reference_cosim.reference_file(reference_root, RESULTS_SCRIPT).decode()
    start = script.index("\"$OUT/results.txt\" <<'EOF'\n") + len("\"$OUT/results.txt\" <<'EOF'\n")
    snippet = script[start : script.index("\nEOF\n", start) + 1]
    metric_values = [0.0, 1.0, 1e-05, 2.5e16, 0.1, 123.456, -0.75, 1e-300, 7.0, 0.3333333333333333]
    names = ["collision_any", "collision_at_fault", "offroad", "progress", "dist_to_gt_trajectory", "wrong_lane"]
    rng = random.Random(3)
    scenes = []
    for k in range(4):
        metrics = {name: rng.choice(metric_values) for name in names if not (k == 2 and name == "offroad")}
        scenes.append({"scene_id": f"clipgt-0000000{k}-aaaa-bbbb-cccc-dddddddddddd", "session_uuid": f"{k:032x}",
                       "num_steps": 140 + k, "num_executed_poses": 160 + k, "metrics": metrics})
    failed = [{"scene_id": "clipgt-ffffffff-aaaa-bbbb-cccc-dddddddddddd", "session_uuid": "f" * 32,
               "error": "Traceback: 'renderer' said \"no\": timeout\nsecond line"}]
    rollout_scores = [rng.random() for _ in scenes] + [0.0]
    aggregate = {"rollouts": [{"score": score} for score in rollout_scores],
                 "metrics_results": [{"run_name": "run", "avg_dist_between_incidents": 12.3456789,
                                      "avg_dist_between_incidents_at_fault": None}]}
    official = {"score": round(statistics.mean(rollout_scores), 4), "num_scored": len(rollout_scores),
                "num_failed": len(failed)}
    summary = {"model_kind": "teacher", "image_architecture": "resnet34", "weights_path": None, "seed": 0,
               "device": "cpu", "action_selection": "mean", "complete": True, "scenes": scenes,
               "failed_scenes": failed, "official_score": official}
    (work / "evaluation.yaml").write_text(yaml.safe_dump(summary, sort_keys=False))
    (out / "results_summary.json").write_text(json.dumps(aggregate, indent=1) + "\n")
    subprocess.run([sys.executable, "-I", "-B", "-", str(work / "evaluation.yaml"), str(out / "results_summary.json"),
                    str(out / "results_expected.txt")], input=snippet, text=True, check=True, capture_output=True)
    (out / "results_input.json").write_text(json.dumps({
        "scenes": [dict(scene, metrics=[[name, value.hex()] for name, value in scene["metrics"].items()])
                   for scene in scenes],
        "failed_scenes": failed,
    }, indent=1) + "\n")
    lines = [f"official_score {official['score'].hex()} {official['num_scored']} {official['num_failed']}"]
    for value in [*metric_values, 1e16, 1e17, 1.5e-07, -0.0, 3.0, 12345678912345.0, math.inf, -math.inf, math.nan]:
        lines.append(f"yaml_float {value.hex()} {yaml.safe_dump(value).splitlines()[0]}")
    (out / "results_scalars.txt").write_text("\n".join(lines) + "\n")


def write_launch_goldens(out, reference_root):
    """The host's camera group at the evaluation's 640 x 360, and the reference job's scene selection on this folder's
    manifest (its snippet read from the reference checkout and run here) with a scene list of every kind of line."""
    from alpagym_host.global_config import GlobalConfig

    config = GlobalConfig()
    config.camera_width, config.camera_height = 640, 360
    (out / "camera_config.yaml").write_text(config.camera_config_yaml())
    script = reference_cosim.reference_file(reference_root, RESULTS_SCRIPT).decode()
    marker = "\"$SCENE_LIST\" <<'EOF'\n"
    start = script.index(marker) + len(marker)
    snippet = script[start : script.index("\nEOF\n", start) + 1]
    rows = [json.loads(line) for line in (out / "scene_manifest.jsonl").read_text().splitlines()[1:]]
    ids = [row["alpasim_scene_id"] for row in rows]
    listed = ["# held-out scenes", "", f"  {ids[2]}  ", ids[0].removeprefix("clipgt-"), "clipgt-not-a-converted-scene",
              ids[3], "#" + ids[1]]
    (out / "selection_list.txt").write_text("\n".join(listed) + "\n")
    lines = []
    for n_scenes, scene_list in ((0, ""), (0, str(out / "selection_list.txt")), (2, str(out / "selection_list.txt"))):
        done = subprocess.run([sys.executable, "-I", "-B", "-", str(out / "scene_manifest.jsonl"), str(n_scenes),
                               scene_list], input=snippet, text=True, check=True, capture_output=True)
        notes = done.stderr.replace(str(out), "${GOLDEN}").strip().splitlines()
        lines.append(f"case n_scenes {n_scenes} list {'yes' if scene_list else 'no'}")
        lines += [f"note {note}" for note in notes] + [f"scene {scene}" for scene in done.stdout.split()]
    (out / "selection_expected.txt").write_text("\n".join(lines) + "\n")


def export_scene(scene_index, row, bins, pt_path, replay_dir, out, modules, keep):
    teacher_driver, types, bin_io = modules
    bin_path = bins / row["bin_path"]
    bin_data = bin_io.read_bin(bin_path)
    world = StandInAlpaSim(bin_data, row, extra_actors=scene_index == EXTRA_ACTOR_SCENE)
    driver = teacher_driver.TeacherDriver(
        bin_path, pt_path, device="cpu", stream_bev=False, goal_mode=GOAL_MODE, goal_radius=GOAL_RADIUS_M,
        init_step=INIT_STEP, replay=None, vru_size_pad_m=VRU_SIZE_PAD_M, partner_split_length_m=PARTNER_SPLIT_LENGTH_M,
        obs_replay_dir=replay_dir,
    )
    scene = driver._scene
    current = {}
    record_env_writes(scene.env, current)
    policy_steps = []
    original_forward = driver._teacher.forward_outputs
    original_capture = driver._obs_replay.capture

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

    driver._teacher.forward_outputs = forward_outputs
    driver._obs_replay.capture = capture

    lines = [(f"scene {row['alpasim_scene_id']} bin {row['bin_path']} slots {len(bin_data['agents'])} "
              f"init_step {INIT_STEP} num_goals {scene.num_goals}")]
    inputs = []
    window_goals_written = False
    max_actors = 0
    for tick in range(TICKS):
        time_us = world.time_us(tick)
        ego = world.ego_input(tick, time_us)
        actors = world.actors(tick, time_us)
        max_actors = max(max_actors, len(actors))
        inputs.append(json.dumps({"tick": tick, "time_now_us": time_us, "ego": ego, "actors": actors},
                                 separators=(",", ":")))
        current.clear()
        output = driver.step(policy_input(types, tick, time_us, ego, actors))
        window = scene._route_window
        if window is not None and not window_goals_written:
            for k, goal in enumerate(window.goals):
                lines.append("goal {} {}".format(k, " ".join(hex_float32(v) for v in goal)))
            window_goals_written = True
        steering = float(output.front_wheel_steering_angle_rad)
        accel = float(output.longitudinal_acceleration_mps2)
        states = current.get("set_agent_states", ["-"])
        sizes = current.get("set_agent_sizes", ["-"])
        goals = current.get("set_agent_goals", ["-"])
        assert len(states) == 1 and len(sizes) == 1 and len(goals) == 1, (tick, current.keys())
        lines.append(
            f"tick {tick} time {time_us} steering {hex_double(steering)} accel {hex_double(accel)} "
            f"action {hex_float32(current['env_action'][0])} {hex_float32(current['env_action'][1])} "
            f"index {policy_steps[-1]['action_index']} "
            f"window {window.window_start if window is not None else '-'} "
            f"{window.current_index if window is not None else '-'} "
            f"states {states[0]} sizes {sizes[0]} goals {goals[0]} obs {current['obs']} "
            f"slots {crc_of([np.array(sorted(scene._slots.values()), np.int32)])} actors {len(actors)}"
        )
        world.apply(steering, accel)
    driver.close()
    scene_id = row["alpasim_scene_id"]
    replay = replay_dir / f"{scene_id}.replay.zlib"
    lines.extend(replay_lines(replay, bin_path, SCENE_BIN_PLACEHOLDER))  # not the .html: it differs run to run
    (out / f"{scene_id}.expected.txt").write_text("\n".join(lines) + "\n")
    with open(out / f"{scene_id}.inputs.jsonl.gz", "wb") as raw, gzip.GzipFile(
        filename="", mode="wb", compresslevel=9, fileobj=raw, mtime=0
    ) as stream:
        stream.write(("\n".join(inputs) + "\n").encode("utf-8"))
    tensors = [
        ("action", torch.from_numpy(np.stack([p["action"] for p in policy_steps]))),
        ("action_index", torch.tensor([p["action_index"] for p in policy_steps], dtype=torch.int32)),
        ("value", torch.tensor([p["value"] for p in policy_steps], dtype=torch.float32)),
        ("entropy", torch.tensor([p["entropy"] for p in policy_steps], dtype=torch.float32)),
        ("probs", torch.from_numpy(np.stack([p["probs"] for p in policy_steps]))),
    ]
    for name in sorted(policy_steps[0]["pools"]):
        tensors.append((name, torch.from_numpy(np.stack([p["pools"][name] for p in policy_steps]))))
    convert_checkpoint.write_safetensors(str(out / f"{scene_id}.expected.safetensors"), tensors,
                                         {"scene_id": scene_id})
    if keep:
        shutil.copy(replay, out / replay.name)
    return scene_id, max_actors, len(bin_data["agents"])


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--reference", type=Path, default=reference_cosim.DEFAULT_REFERENCE_ROOT)
    parser.add_argument("--bins", type=Path, required=True, help="a folder with scene_manifest.jsonl and the bins")
    parser.add_argument("--run-dir", type=Path, default=reference_cosim.GOLDEN_RUN_DIR,
                        help="the run whose model the teacher drives with")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "tests" / "golden" / "alpasim")
    parser.add_argument("--scenes", nargs="+", default=list(SCENES), help="prefixes of the scenes' NuRec uuids")
    parser.add_argument("--keep-work", action="store_true", help="leave the temporary folder for inspection")
    args = parser.parse_args()
    torch.set_num_threads(1)

    manifest_lines = (args.bins / "scene_manifest.jsonl").read_text().splitlines()
    rows = [json.loads(line) for line in manifest_lines[1:]]
    selected = []
    for prefix in args.scenes:
        matches = [row for row in rows if row["bin_path"].startswith(f"nurec__{prefix}")]
        if len(matches) != 1:
            raise SystemExit(f"{prefix}: {len(matches)} scenes in {args.bins} match")
        selected.append(matches[0])

    work = Path(tempfile.mkdtemp(prefix="alpasim_goldens_"))
    try:
        tree = reference_cosim.materialize(args.reference, work / "eval", files=reference_cosim.ALPASIM_REFERENCE_FILES)
        print(f"[export] building the reference's binding in {tree}", flush=True)
        build_binding(tree, sys.executable)
        pt_path = run_dir_with_pt(work, args.run_dir)
        bins = work / "bins"
        bins.mkdir()
        (bins / "scene_manifest.jsonl").write_text(
            "\n".join([manifest_lines[0]] + [json.dumps(row) for row in selected]) + "\n")
        for row in selected:
            shutil.copy(args.bins / row["bin_path"], bins / row["bin_path"])

        sys.path.insert(0, str(tree))
        os.environ["PUFFERDRIVE_ROOT"] = str(tree)
        # imported only now: the teacher must find the tree's opengigaflow first on the path
        from alpagym_distill.teacher import driver as teacher_driver
        from alpagym_runtime import types
        from alpagym_teacher_maps import bin_io
        foreign = sorted(name for name, module in sys.modules.items() if name.split(".")[0] == "opengigaflow"
                         and getattr(module, "__file__", None) and not Path(module.__file__).resolve().is_relative_to(tree))
        if foreign:
            raise SystemExit(f"opengigaflow modules from outside {tree}: {foreign}")

        out = args.out
        out.mkdir(parents=True, exist_ok=True)
        for old in list(out.glob("*.expected.*")) + list(out.glob("*.inputs.jsonl.gz")) + list(out.glob("*.bin")):
            old.unlink()
        shutil.copy(bins / "scene_manifest.jsonl", out / "scene_manifest.jsonl")
        (out / "run").mkdir(exist_ok=True)
        for name in ("config.yaml", "config_full.yaml"):
            shutil.copy(args.run_dir / name, out / "run" / name)
        summary = [(f"goal_mode {GOAL_MODE} goal_radius {hex_double(GOAL_RADIUS_M)} vru_size_pad_m "
                    f"{hex_double(VRU_SIZE_PAD_M)} partner_split_length_m {hex_double(PARTNER_SPLIT_LENGTH_M)} "
                    f"init_step {INIT_STEP} ticks {TICKS}")]
        replay_dir = work / "obs_replays"
        for index, row in enumerate(selected):
            shutil.copy(bins / row["bin_path"], out / row["bin_path"])
            scene_id, max_actors, slots = export_scene(
                index, row, bins, pt_path, replay_dir, out, (teacher_driver, types, bin_io), args.keep_work)
            summary.append(f"scene {scene_id} {row['bin_path']}")
            print(f"[export] {scene_id}: {TICKS} ticks, up to {max_actors} actors for {slots - 1} partner slots",
                  flush=True)
        (out / "scenes.txt").write_text("\n".join(summary) + "\n")
        write_python_numerics(out / "python_numeric.txt")
        write_results_goldens(out, args.reference, work)
        write_launch_goldens(out, args.reference)
    finally:
        if args.keep_work:
            print(f"[export] work folder kept: {work}")
        else:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
