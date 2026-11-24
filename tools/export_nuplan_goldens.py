"""Goldens of spc_nuplan_server (tests/golden/nuplan/, tests/cosim/test_nuplan_planner.cpp): the reference's nuPlan
planner on real scenarios, run here by nuPlan's own run_simulation.py.

The reference's planner (eval/opengigaflow/ocean/cosim/nuplan/planner.py at eval/REFERENCE_COMMIT, put back from the
reference checkout by tools/reference_cosim.py: eval/ holds the thin planner now) drives the scenarios under a
recording subclass. Every planning call the subclass computes the messages this repository's planner sends to
spc_nuplan_server (eval/cosim/nuplan_planner.py, the same map queries) and records next to them
what the reference computed: the observation row its policy saw, the policy's outputs (the C++ test puts them in the
network's place), the ActionTrajectory's acceleration, steering rate and raw action, the light states, the goal
window; once: the frame origin, the light connectors' elements, the route goals; at the end the replay's bytes.

Written into --out (default tests/golden/nuplan):
    nuplan__<city>.bin                 the city bin the scenarios ran on (a copy of --city-bins')
    scenarios.txt                      the city, its origin (hex) and the scenarios (token, type)
    <token>.messages.jsonl.gz          the planner's messages, one JSON per line (setup ... step ... finish); the
                                       settings' folders are placeholders, the test puts its own in their place
    <token>.expected.txt               setup reply, origin, connector map, route goals, per step the command, raw
                                       action, goal window, the CRC32 of the light states and of the observation
                                       row the policy saw, the replay's header and chunk CRCs
    <token>.expected.safetensors       per step the policy's outputs (pre-clip action, class, value, entropy,
                                       probabilities, pool winners) and the light states (the observation rows only
                                       as CRCs: about 1 MB per scenario otherwise; --keep-work keeps the records)

Run with the carl_nuplan env's Python (Python 3.9, nuPlan's devkit, CaRL, torch; a few minutes per scenario; it
builds the reference's simulator binding for that Python in a temporary copy of eval/):
    PYTHONDONTWRITEBYTECODE=1 <carl_nuplan python> -B tools/export_nuplan_goldens.py --carl-root <folder holding
        carl_nuplan> [--city-bins <folder>] [--nuplan-data <root>] [--nuplan-maps <root>]
CaRL must be the cluster's version (it has ActionTrajectory and one_stage_controller); nothing is written outside the
temporary folder and --out.
"""

import argparse
import gzip
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
EVAL_ROOT = REPO_ROOT / "eval"
sys.path.insert(0, str(REPO_ROOT / "tools"))
import convert_checkpoint  # noqa: E402  (tools/convert_checkpoint.py: the trainer's model file -> .pt)
import reference_cosim  # noqa: E402  (tools/reference_cosim.py: eval/ with the reference's files put back)

CITY = "us-pa-pittsburgh-hazelwood"
SCENARIO_TYPES = (
    "starting_straight_traffic_light_intersection_traversal",  # lights, the start-up jerk cap from standstill
    "waiting_for_pedestrian_to_cross",  # pedestrians: the VRU pad, a stop
    "near_trafficcone_on_driveable",  # static clutter: the lane filter
)
RUN_DIR = REPO_ROOT / "tests" / "golden" / "cosim" / "run_reference"  # a small run of the reference design
CITY_BIN_PLACEHOLDER = "${CITY_BIN}"
SETTINGS_FOLDER_PLACEHOLDERS = {"city_bin_dir": "${CITY_BINS}", "bin_cache_dir": "${BIN_CACHE}", "obs_html_dir": "${OBS_HTML}"}
HYDRA_SEARCHPATH = (
    "[pkg://opengigaflow.ocean.cosim.nuplan.config, pkg://carl_nuplan.planning.script.config.common, "
    "pkg://carl_nuplan.planning.script.config.simulation, pkg://nuplan.planning.script.config.common, "
    "pkg://nuplan.planning.script.experiments]"
)

# The recording subclass, written into the temporary tree; nuPlan instantiates it through Hydra.
RECORDER = '''"""A recording subclass of the reference's nuPlan planner (tools/export_nuplan_goldens.py)."""

import json
from pathlib import Path

import numpy as np
import torch

import nuplan_planner as messages  # eval/cosim/nuplan_planner.py: this repository's messages
from opengigaflow.ocean.cosim.nuplan.planner import ROADBLOCK_GOAL_MARGIN_M, OpenGigaFlowPlanner

SERVER_KWARGS = messages.SERVER_SETTINGS


class RecordingPlanner(OpenGigaFlowPlanner):
    def __init__(self, record_dir, **kwargs):
        super().__init__(**kwargs)
        self._record_dir = Path(record_dir)
        defaults = {"city_bin_dir": None, "sliding_goal_window": True, "startup_jerk_cap_seconds": 1.5,
                    "startup_accel_jerk_cap_mps3": 2.0, "startup_brake_jerk_cap_mps3": 2.0, "vru_size_pad_m": 0.8,
                    "bicycle_min_speed_mps": 0.0, "bicycle_center_accel_cap": True,
                    "bicycle_center_accel_cap_margin": 0.95, "env_overrides": None, "obs_html_dir": None,
                    "obs_html_max_steps": 800, "obs_html_render": True, "num_agents": 64}
        self._server_kwargs = {key: kwargs.get(key, defaults.get(key)) for key in SERVER_KWARGS}
        self._golden_messages = []
        self._golden_steps = []
        self._golden_once = None
        self._golden_static_on_lane = {}
        self._pending_policy = None

    def _policy_forward(self, obs):
        result = super()._policy_forward(obs)
        act, obs_tensor, logits, value, entropy, action = result
        probs = torch.softmax(logits if isinstance(logits, torch.Tensor) else logits[0], dim=-1)
        with torch.no_grad():
            pools = self._policy.pool_slot_counts(obs_tensor)
        self._pending_policy = {
            "obs": np.asarray(obs, np.float32).reshape(-1).copy(),
            "action": np.asarray(act, np.float32).reshape(-1).copy(),  # before the start-up clip
            "action_index": int(action.cpu().numpy().reshape(-1)[0]),
            "value": float(value.detach().cpu().numpy().reshape(-1)[0]),
            "entropy": float(entropy.detach().cpu().numpy().reshape(-1)[0]),
            "probs": probs.detach().cpu().numpy().astype(np.float32).reshape(-1).copy(),
            "pools": {name: counts.cpu().numpy().astype(np.int16).reshape(-1).copy() for name, counts in pools.items()},
        }
        return result

    def compute_planner_trajectory(self, current_input):
        first = self._env is None
        trajectory = super().compute_planner_trajectory(current_input)
        map_api = self._initialization.map_api
        if first:
            ego_state = current_input.history.current_state[0]
            settings = messages.server_settings(**self._server_kwargs)
            scenario = messages.scenario_setup(self._scenario, map_api, ego_state)
            goal_min_ahead_m = float(self._env.goal_radius) + ROADBLOCK_GOAL_MARGIN_M
            self._golden_messages.append({"type": "setup", "settings": settings, "scenario": scenario})
            init = messages.init_message(self._initialization, self._scenario, current_input, self._map_radius,
                                         self._goal_spacing, goal_min_ahead_m,
                                         with_logged_ego=self._obs_html_dir is not None)
            self._golden_messages.append(init)
            self._golden_once = {
                "goal_min_ahead_m": goal_min_ahead_m,
                "origin": [self._transform.ox, self._transform.oy],
                "connector_map": {str(k): int(v) for k, v in self._connector_map.items()},
                "route_connector_ids": [str(c) for c in self._route_connector_ids],
                "goals": self._goal_window.goals.astype(np.float32).tolist(),
                "num_traffic": int(self._num_traffic),
                "conditioning_accel_scale": float(self._arch["conditioning_accel_scale"]),
                "scenario_length": int(self._arch["scenario_length"]),
            }
            if init["route_connector_ids"] != self._golden_once["route_connector_ids"]:
                raise RuntimeError("the thin planner's route differs from the reference planner's")
        message = messages.step_message(current_input, map_api, self._golden_static_on_lane)
        self._golden_messages.append(message)
        policy, self._pending_policy = self._pending_policy, None
        lights = self._last_light_states
        self._golden_steps.append({
            "policy": policy,
            "accel": float(trajectory._acceleration),
            "steering_rate": float(trajectory._steering_rate),
            "raw_action": [float(a) for a in trajectory._raw_action],
            "window_start": int(self._goal_window.window_start),
            "current_index": int(self._goal_window.current_index),
            "tick": int(self._env.tick),
            "lights": None if lights is None else np.asarray(lights, np.int32).copy(),
        })
        return trajectory

    def generate_planner_report(self, clear_stats=True):
        if self._golden_once is not None:
            token = str(self._scenario.token)
            self._golden_messages.append({"type": "finish"})
            self._record_dir.mkdir(parents=True, exist_ok=True)
            with open(self._record_dir / (token + ".messages.jsonl"), "w") as out:
                for message in self._golden_messages:
                    out.write(json.dumps(message, separators=(",", ":")) + "\\n")
            arrays = {"steps": self._golden_steps, "once": self._golden_once,
                      "scenario_type": str(self._scenario.scenario_type)}
            torch.save(arrays, self._record_dir / (token + ".record.pt"))
        return super().generate_planner_report(clear_stats)
'''


def hex_double(value):
    return float(value).hex()


def hex_float32(value):
    """A float32 value's bits, 8 hex digits."""
    return f"{struct.unpack('<I', struct.pack('<f', float(value)))[0]:08x}"


def replay_lines(replay_path, city_bin):
    raw = zlib.decompress(replay_path.read_bytes())
    header_length = struct.unpack("<I", raw[:4])[0]
    header = raw[4 : 4 + header_length].decode("utf-8")
    data_start = 4 + header_length + ((-(4 + header_length)) % 4)
    out = [f"replay_data {len(raw) - data_start}", "replay_header " + header.replace(str(city_bin), CITY_BIN_PLACEHOLDER)]
    for name, meta in json.loads(header)["chunks"].items():
        chunk = raw[data_start + meta["offset"] : data_start + meta["offset"] + meta["nbytes"]]
        out.append(f"replay_chunk {name} {meta['nbytes']} {zlib.crc32(chunk):08x}")
    return out


def build_binding(tree, python):
    """The reference's simulator binding for this Python, built inside the temporary tree."""
    for name in ("setup.py", "pyproject.toml", "MANIFEST.in"):
        if (EVAL_ROOT / name).is_file():
            shutil.copy(EVAL_ROOT / name, tree / name)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", CC="gcc", NO_TRAIN="1")
    built = subprocess.run(
        [python, "-B", "setup.py", "build_ext", "--inplace", "--force"], cwd=tree, env=env, capture_output=True,
        text=True, check=False,
    )
    if built.returncode != 0:
        raise RuntimeError(f"building the binding failed:\n{built.stdout[-3000:]}\n{built.stderr[-3000:]}")


def run_dir_with_pt(work):
    run = work / "run"
    run.mkdir()
    for name in ("config.yaml", "config_full.yaml"):
        shutil.copy(RUN_DIR / name, run / name)
    subprocess.run(
        [sys.executable, "-B", str(REPO_ROOT / "tools" / "convert_checkpoint.py"), "to-pt",
         str(RUN_DIR / "final_model.safetensors"), str(run / "final_model.pt")],
        check=True, capture_output=True,
    )
    return run / "final_model.pt"


def write_scenario(out, record_dir, token, city_bin, obs_html_dir):
    record = torch.load(record_dir / f"{token}.record.pt", weights_only=False)
    once, steps = record["once"], record["steps"]
    messages_text = (record_dir / f"{token}.messages.jsonl").read_text()
    # the setup's folders were the export's temporary ones: placeholders (the test puts its own in their place)
    lines = messages_text.splitlines()
    setup = json.loads(lines[0])
    assert setup["type"] == "setup"
    for key, placeholder in SETTINGS_FOLDER_PLACEHOLDERS.items():
        setup["settings"][key] = placeholder
    messages_text = "\n".join([json.dumps(setup, separators=(",", ":"))] + lines[1:]) + "\n"
    # no file name and no time in the gzip header: the same messages give the same bytes
    with open(out / f"{token}.messages.jsonl.gz", "wb") as raw, gzip.GzipFile(
        filename="", mode="wb", compresslevel=9, fileobj=raw, mtime=0
    ) as stream:
        stream.write(messages_text.encode("utf-8"))
    lines = [
        f"setup goal_min_ahead_m {hex_double(once['goal_min_ahead_m'])} registration_needed 0",
        f"origin {hex_double(once['origin'][0])} {hex_double(once['origin'][1])}",
        f"conditioning_accel_scale {hex_double(once['conditioning_accel_scale'])}",
        f"scenario_length {once['scenario_length']}",
        f"num_traffic {once['num_traffic']}",
    ]
    for cid in sorted(once["connector_map"]):
        lines.append(f"connector {cid} {once['connector_map'][cid]}")
    for k, goal in enumerate(once["goals"]):
        lines.append("goal {} {}".format(k, " ".join(hex_float32(v) for v in goal)))
    for i, step in enumerate(steps):
        lights = step["lights"]
        light_crc = f"{zlib.crc32(lights.tobytes()):08x}" if lights is not None else "none"
        obs_crc = f"{zlib.crc32(step['policy']['obs'].tobytes()):08x}"
        lines.append(
            f"step {i} tick {step['tick']} accel {hex_double(step['accel'])} steering_rate "
            f"{hex_double(step['steering_rate'])} raw_action {hex_float32(step['raw_action'][0])} "
            f"{hex_float32(step['raw_action'][1])} window {step['window_start']} {step['current_index']} "
            f"lights {light_crc} obs {obs_crc}"
        )
    replay = obs_html_dir / f"{token}.replay.zlib"
    if replay.is_file():
        lines.extend(replay_lines(replay, city_bin))
    (out / f"{token}.expected.txt").write_text("\n".join(lines) + "\n")

    policies = [step["policy"] for step in steps]
    tensors = [
        ("action", torch.from_numpy(np.stack([p["action"] for p in policies]))),
        ("action_index", torch.tensor([p["action_index"] for p in policies], dtype=torch.int32)),
        ("value", torch.tensor([p["value"] for p in policies], dtype=torch.float32)),
        ("entropy", torch.tensor([p["entropy"] for p in policies], dtype=torch.float32)),
        ("probs", torch.from_numpy(np.stack([p["probs"] for p in policies]))),
    ]
    for name in sorted(policies[0]["pools"]):
        tensors.append((name, torch.from_numpy(np.stack([p["pools"][name] for p in policies]))))
    if steps[0]["lights"] is not None:
        tensors.append(("lights", torch.from_numpy(np.stack([s["lights"] for s in steps]))))
    convert_checkpoint.write_safetensors(str(out / f"{token}.expected.safetensors"), tensors,
                                         {"scenario_type": record["scenario_type"]})
    return record["scenario_type"], len(steps)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--reference", type=Path, default=reference_cosim.DEFAULT_REFERENCE_ROOT)
    parser.add_argument("--carl-root", type=Path, required=True, help="the folder holding carl_nuplan (the cluster's)")
    parser.add_argument("--nuplan-devkit", type=Path,
                        default=Path(os.environ.get("NUPLAN_DEVKIT_ROOT", "/home/jaeger/ordnung/internal/nuplan-devkit")))
    parser.add_argument("--nuplan-data", type=Path,
                        default=Path(os.environ.get("NUPLAN_DATA_ROOT", "/home/jaeger/ordnung/data/nuPlan")))
    parser.add_argument("--nuplan-maps", type=Path,
                        default=Path(os.environ.get("NUPLAN_MAPS_ROOT", "/home/jaeger/ordnung/data/nuPlan/maps")))
    parser.add_argument("--city-bins", type=Path, default=Path("/home/jaeger/ordnung/data/nuPlan/PufferDrive"))
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "tests" / "golden" / "nuplan")
    parser.add_argument("--scenario-types", nargs="+", default=list(SCENARIO_TYPES))
    parser.add_argument("--keep-work", action="store_true", help="leave the temporary folder for inspection")
    args = parser.parse_args()

    work = Path(tempfile.mkdtemp(prefix="nuplan_goldens_"))
    try:
        tree = reference_cosim.materialize(args.reference, work / "eval",
                                           files=reference_cosim.NUPLAN_REFERENCE_FILES)
        (tree / "nuplan_golden_recorder.py").write_text(RECORDER)
        print(f"[export] building the reference's binding in {tree}", flush=True)
        build_binding(tree, sys.executable)
        pt_path = run_dir_with_pt(work)
        # the city bin and its origin, trusted without a fingerprint (the copy has another modification time)
        city_bins = work / "city_bins"
        city_bins.mkdir()
        city_bin = city_bins / f"nuplan__{CITY}.bin"
        shutil.copy(args.city_bins / city_bin.name, city_bin)
        origin = json.loads((args.city_bins / f"nuplan__{CITY}.origin.json").read_text())["origin"]
        city_bin.with_suffix(".origin.json").write_text(json.dumps({"origin": origin}))
        record_dir, obs_html_dir = work / "records", work / "obs_html"
        scenario_types = "[" + ", ".join(args.scenario_types) + "]"
        command = [
            sys.executable, "-B", str(args.nuplan_devkit / "nuplan" / "planning" / "script" / "run_simulation.py"),
            "+simulation=closed_loop_reactive_agents_opengigaflow",
            "scenario_builder=nuplan_mini",
            f"scenario_builder.data_root={args.nuplan_data}/nuplan-v1.1/splits/mini",
            "scenario_filter=one_of_each_scenario_type",
            f"scenario_filter.map_names=[{CITY}]",
            f"scenario_filter.scenario_types={scenario_types}",
            "scenario_filter.num_scenarios_per_type=1",
            "planner=opengigaflow_planner",
            "planner.opengigaflow_planner._target_=nuplan_golden_recorder.RecordingPlanner",
            f"+planner.opengigaflow_planner.record_dir={record_dir}",
            f"planner.opengigaflow_planner.checkpoint_path={pt_path}",
            f"planner.opengigaflow_planner.city_bin_dir={city_bins}",
            f"planner.opengigaflow_planner.obs_html_dir={obs_html_dir}",
            "planner.opengigaflow_planner.obs_html_render=false",
            "worker=sequential",
            "callback=[timing_callback]",  # a list of names; timing writes nothing to the run folder
            "main_callback=[time_callback]",  # nuPlan builds them from a list of names; one it always has
            "run_metric=false",
            f"hydra.searchpath={HYDRA_SEARCHPATH}",
            f"hydra.run.dir={work / 'hydra'}",
            f"group={work / 'exp'}",
        ]
        env = dict(os.environ)
        env.update(
            PYTHONDONTWRITEBYTECODE="1",
            PYTHONPATH=os.pathsep.join(
                [str(tree), str(REPO_ROOT / "eval" / "cosim"), str(args.carl_root), str(args.nuplan_devkit)]
            ),
            NUPLAN_DATA_ROOT=str(args.nuplan_data),
            NUPLAN_MAPS_ROOT=str(args.nuplan_maps),
            NUPLAN_EXP_ROOT=str(work / "exp"),
            OMP_NUM_THREADS="1",
        )
        print(f"[export] nuPlan: {' '.join(command[2:])}", flush=True)
        simulated = subprocess.run(command, cwd=work, env=env, check=False)
        if simulated.returncode != 0:
            raise RuntimeError(f"run_simulation.py exited with {simulated.returncode}")
        tokens = sorted(path.name[: -len(".record.pt")] for path in record_dir.glob("*.record.pt"))
        if not tokens:
            raise RuntimeError(f"no scenario was recorded (see {work})")
        args.out.mkdir(parents=True, exist_ok=True)
        shutil.copy(city_bin, args.out / city_bin.name)
        index = [f"city {CITY} origin {hex_double(origin[0])} {hex_double(origin[1])}"]
        for token in tokens:
            scenario_type, step_count = write_scenario(args.out, record_dir, token, city_bin, obs_html_dir)
            index.append(f"scenario {token} {scenario_type} {step_count}")
            print(f"[export] {token} ({scenario_type}): {step_count} steps", flush=True)
        (args.out / "scenarios.txt").write_text("\n".join(index) + "\n")
    finally:
        if args.keep_work:
            print(f"[export] kept {work}", flush=True)
        else:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
