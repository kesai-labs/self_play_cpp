"""Exports the golden files of the C++ CARLA co-simulation (src/cosim/) from the reference's co-simulation code:
opengigaflow/ocean/cosim/carla/shadow_ego.py (ShadowEgo) behind carla/lb1/policy_server.py, with
carla/lb1/ground_truth.py for the telemetry's CARLA columns, and scripts/eval/render_carla_obs_html.py for the pages.
eval/ no longer holds those files (spc_cosim_server and spc_cosim_pages replaced them): the script runs them from a
temporary copy of eval/ with the reference's files put back from the reference checkout at eval/REFERENCE_COMMIT's
commit (tools/reference_cosim.py), so the copy's adapted modules (arch.py, torch.py) load this trainer's runs and its
town maps are eval/'s.

Run with the reference venv (eval/'s simulator binding built for it, as tools/run_eval_tests.sh does):

    cd /home/jaeger/ordnung/internal/self_play_cpp && PYTHONDONTWRITEBYTECODE=1 \\
        /home/jaeger/ordnung/internal/PufferDrive/.venv/bin/python -B tools/export_cosim_goldens.py \\
        [--reference <reference checkout>] [--pages-only]

Writes only into tests/golden/cosim/ of this repository:
    run_reference/, run_shared/  two small runs as the C++ trainer leaves them (config.yaml and config_full.yaml of
                                 tests/golden/config/<design>/ with every width POLICY_WIDTH, final_model.safetensors
                                 with seeded random weights): the reference design, and the second design with bf16
                                 heads and one backbone for actor and critic (RMSNorm, ReLU trunk)
    lb1_stream.jsonl             the messages the CARLA agent (eval/cosim/carla_agent.py) sends its policy server
                                 for a synthetic route through a Town01 junction: init, TICK_COUNT ticks, finish (one
                                 JSON per line)
    lb1_expected.txt             what the reference's server makes of them with run_reference (policy_server.serve):
                                 the route's set-up (calibration, light mapping, stop lines, goals), per tick the reply
                                 and the shadow env's state with the CRC32 of the observation row, the world log's meta
    lb1_expected.safetensors     per tick the policy's outputs (the action, its class, value, entropy, probabilities,
                                 pool winners); every OBS_ROW_STRIDE ticks the observation row; the world log's arrays
    lb1_telemetry.csv            the telemetry file (COSIM_TELEMETRY)
    lb1_replay.txt               the replay (COSIM_OBS_HTML, obs_replay.py): header and a CRC32 per chunk
    policy_<run>.safetensors     PyTorch's float32 CPU outputs of each small run for the observation rows of
                                 lb1_expected.safetensors (logits, value, entropy, probabilities, mean action, class,
                                 pool winners), what the C++ forward pass is compared with
    pages_input/                 a synthetic run folder of eval_longest6_v{1,2}.sh (build_pages_run): route folders and
                                 tidied flat files, a crashed attempt, a route whose replay survives only in its page,
                                 an older page, a passing route, routes.xml, report/index.html
    pages_expected.txt           what scripts/eval/render_carla_obs_html.py makes of it, run twice (PAGES_RENDERS): its
                                 output, every file of obs_html/ with size and CRC32, each page's panel and marks

The synthetic world (build_world): CARLA's frame of Town01 is the bin's with TOWN_OFFSETS moved by CARLA_SHIFT_M and
the height by CARLA_Z_OFFSET_M, so the server's calibration has an offset to find; the driving waypoints are the bin's
lanes every 10 m (and a few off-lane outliers); the lights are the bin's lights (pole across the junction, stop
waypoint on the stop line; the route's light 2.5 m upstream, so its stop line moves); the stop signs are two made-up
trigger volumes; the ego drives the route, stops at its light while it is red and starts again; five partners.
"""

import argparse
import json
import math
import os
import re
import shutil
import struct
import sys
import tempfile
import zlib
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
# The eval/ the reference's code runs from: main() sets it to the temporary copy (reference_cosim.materialize). The
# goldens write paths under it as ${EVAL_ROOT}/..., which the C++ tests read as the repository's eval/.
EVAL_ROOT = None
GOLDEN_DIR = REPO_ROOT / "tests" / "golden" / "cosim"
CONFIG_GOLDEN_DIR = REPO_ROOT / "tests" / "golden" / "config"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import convert_checkpoint  # noqa: E402  (tools/convert_checkpoint.py: writes the trainer's model file format)
import reference_cosim  # noqa: E402  (tools/reference_cosim.py: eval/ with the reference's server files put back)

TOWN = "Town01"
TICK_DT = 0.05
TICK_COUNT = 300
OBS_ROW_STRIDE = 8
POLICY_WIDTH = 64  # the smallest encoder width of the fused slot encoder (fused_slot_encoder.py ENCODER_WIDTHS)
CARLA_SHIFT_M = (0.35, -0.25)  # the synthetic CARLA frame against TOWN_OFFSETS: the offset calibration's answer
CARLA_Z_OFFSET_M = 0.6  # bin z = CARLA z + this
EGO_BLUEPRINT = "vehicle.lincoln.mkz2017"  # the Leaderboard 1.0 ego (pedal gains measured for it)
EGO_EXTENT = (2.4508416652679443, 1.0641621351242065, 0.7553732395172119)
EGO_BOX_Z = 0.7553732395172119
LIGHT_ID_BASE = 2000
STOP_SIGN_ID_BASE = 3000
ROUTE_BEFORE_STOP_M = 70.0
ROUTE_START_BEFORE_STOP_M = 56.0  # the route starts under the ego this far before the route light's stop line
ROUTE_AFTER_STOP_M = 90.0
ROUTE_LIGHT_UPSTREAM_M = 2.5  # the route light's stop waypoint against the bin's stop line
# (design folder of tests/golden/config, torch seed, model file metadata)
RUNS = {
    "reference": (
        "reference_design",
        11,
        {"design.trunk_activation": "gelu", "design.encoder_norm": "layer_norm",
         "design.head_precision": "float32", "design.shared_network": "false"},
    ),
    "shared": (
        "second_design_bf16_heads_shared",
        12,
        {"design.trunk_activation": "relu", "design.encoder_norm": "rms_norm",
         "design.head_precision": "bfloat16", "design.shared_network": "true"},
    ),
}
STREAM_RUN = "reference"
SIZE_KEYS = (
    "ego_input_size",
    "partner_input_size",
    "lane_input_size",
    "boundary_input_size",
    "traffic_control_input_size",
    "context_input_size",
    "backbone_hidden_size",
    "actor_hidden_size",
    "critic_hidden_size",
)


def write_bytes(name, data):
    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
    path = GOLDEN_DIR / name
    path.write_bytes(data)
    print(f"wrote {path} ({len(data)} bytes)")


def require_eval_copy():
    import opengigaflow

    package_dir = Path(opengigaflow.__file__).resolve().parent
    if package_dir != EVAL_ROOT / "opengigaflow":
        sys.exit(f"opengigaflow comes from {package_dir}, not from the copy {EVAL_ROOT}: was it imported before main()?")


def hex_double(value):
    return float(value).hex()


def hex_floats(values):
    return " ".join(float(v).hex() for v in np.asarray(values, dtype=np.float64).reshape(-1))


def crc(array):
    return f"{zlib.crc32(np.ascontiguousarray(array).tobytes()):08x}"


# ------------------------------------------------------------------------------------------------ the small runs


def small_config_text(design, file_name):
    """The trainer's own config file of a design with every width POLICY_WIDTH (the size lines edited in place, so
    the file keeps the trainer's format)."""
    text = (CONFIG_GOLDEN_DIR / design / file_name).read_text()
    for key in SIZE_KEYS:
        text, count = re.subn(rf"^(  {key}: )\d+$", rf"\g<1>{POLICY_WIDTH}", text, flags=re.M)
        if count != 1:
            sys.exit(f"{design}/{file_name}: expected one '{key}' line, found {count}")
    return text


def shadow_env_for_weights(config_path):
    """A shadow env of the co-sim's kind (ShadowEgo._load_policy_and_env's settings): the policy class reads its
    observation layout."""
    from opengigaflow.ocean.cosim import carla_bridge as cb
    from opengigaflow.ocean.cosim.arch import load_checkpoint_config, shadow_env_kwargs
    from opengigaflow.ocean.drive.drive import Drive

    cfg = load_checkpoint_config(config_path)
    env_cfg = cfg["env"]
    arch = shadow_env_kwargs(
        cfg,
        overrides=dict(
            map_dir=cb.bin_path_for_town(TOWN, cb.DEFAULT_TOWN_BIN_DIR),
            num_maps=1,
            num_agents=1,
            min_agents_per_env=1,
            cosim_partner_slots=int(env_cfg["max_agents_per_env"]) - 1,
            goal_source="external",
            dt=TICK_DT,
            scenario_length=1000,
            resample_frequency=0,
            termination_mode=0,
            collision_behavior="ignore",
            offroad_behavior="ignore",
            traffic_light_behavior="ignore",
            stop_sign_behavior="ignore",
            obs_slots_partners_n=40,
        ),
    )
    return cfg, Drive(**arch)


def init_weights(policy, seed):
    """Seeded weights that give the outputs some spread (the trainer's own initialisation makes the logits near 0)."""
    import torch

    torch.manual_seed(seed)
    with torch.no_grad():
        for module in policy.modules():  # a shared backbone is one module, visited once
            if isinstance(module, torch.nn.Linear):
                torch.nn.init.orthogonal_(module.weight, 1.0)
                module.bias.uniform_(-0.1, 0.1)
            elif isinstance(module, (torch.nn.LayerNorm, getattr(torch.nn, "RMSNorm", torch.nn.LayerNorm))):
                module.weight.uniform_(0.8, 1.2)
                if getattr(module, "bias", None) is not None:
                    module.bias.uniform_(-0.1, 0.1)
        policy.actor_head[-1].weight.mul_(6.0)  # logits of a few units: the mean action moves with the observation


def export_runs(work_dir):
    """run_<name>/ in the goldens and, in work_dir/run_<name>/, the same run with the .pt file the Python server
    loads. Returns {name: path of the .pt file}."""
    import torch

    import opengigaflow.ocean.torch as drive_torch

    pt_paths = {}
    for name, (design, seed, metadata) in RUNS.items():
        golden_run = GOLDEN_DIR / f"run_{name}"
        work_run = Path(work_dir) / f"run_{name}"
        golden_run.mkdir(parents=True, exist_ok=True)
        work_run.mkdir(parents=True)
        for file_name in ("config.yaml", "config_full.yaml"):
            text = small_config_text(design, file_name)
            (golden_run / file_name).write_text(text)
            (work_run / file_name).write_text(text)
        cfg, env = shadow_env_for_weights(work_run / "config.yaml")
        try:
            policy = getattr(drive_torch, cfg.get("policy_name", "Drive"))(env, **cfg["policy"])
        finally:
            env.close()
        init_weights(policy, seed)
        state_dict = policy.state_dict()
        pt_path = work_run / "final_model.pt"
        torch.save(state_dict, pt_path)
        shared = metadata["design.shared_network"] == "true"
        tensors = [(key, value) for key, value in state_dict.items() if not (shared and key.startswith("critic_backbone."))]
        convert_checkpoint.write_safetensors(
            str(golden_run / "final_model.safetensors"), tensors, {"format": "pt", **metadata}
        )
        print(f"wrote {golden_run} ({sum(v.numel() for _, v in tensors)} parameters)")
        pt_paths[name] = pt_path
    return pt_paths


# ------------------------------------------------------------------------------------------------ the synthetic world


class Frame:
    """The synthetic CARLA frame: bin = CARLA + (tx, ty) with y mirrored, bin z = CARLA z + CARLA_Z_OFFSET_M."""

    def __init__(self):
        from opengigaflow.ocean.cosim import carla_bridge as cb

        tx, ty = cb.TOWN_OFFSETS[TOWN]
        self.tx, self.ty = tx + CARLA_SHIFT_M[0], ty + CARLA_SHIFT_M[1]

    def xy(self, bx, by):
        return float(bx - self.tx), float(self.ty - by)

    @staticmethod
    def z(bz):
        return float(bz - CARLA_Z_OFFSET_M)

    @staticmethod
    def yaw_deg(heading):
        return float(-math.degrees(heading))

    @staticmethod
    def vec(bvx, bvy):
        return float(bvx), float(-bvy)


def f32(value):
    """A CARLA value: CARLA's API hands out float32 numbers."""
    return float(np.float32(value))


def lane_table(data):
    lanes = {}
    for road in data["roads"]:
        if 0 <= road["type"] <= 9:
            lanes[road["id"]] = {
                "x": np.asarray(road["x"], np.float64),
                "y": np.asarray(road["y"], np.float64),
                "z": np.asarray(road["z"], np.float64),
                "entry": list(road["entry_lanes"]),
                "exit": list(road["exit_lanes"]),
                "length": float(road["length"]),
            }
    return lanes


def straightest(lanes, lane_id, candidates):
    """The successor that continues lane_id's direction best."""
    lane = lanes[lane_id]
    d0 = np.array([lane["x"][-1] - lane["x"][-2], lane["y"][-1] - lane["y"][-2]])
    best, best_cos = None, -2.0
    for candidate in candidates:
        c = lanes[candidate]
        d1 = np.array([c["x"][1] - c["x"][0], c["y"][1] - c["y"][0]])
        cos = float(d0 @ d1 / max(np.linalg.norm(d0) * np.linalg.norm(d1), 1e-9))
        if cos > best_cos:
            best, best_cos = candidate, cos
    return best


def find_route(data, lanes):
    """(lane ids, traffic element) of the first light whose incoming lane has ROUTE_BEFORE_STOP_M of lanes behind its
    stop line and ROUTE_AFTER_STOP_M ahead."""
    for element_idx, element in enumerate(data["traffic"]):
        if element["type"] != 1:
            continue
        line = element["stop_line"]
        center = np.array([0.5 * (line[0] + line[3]), 0.5 * (line[1] + line[4])])
        for incoming in element["controlled_lanes"]:
            lane = lanes.get(incoming)
            if lane is None or math.hypot(lane["x"][-1] - center[0], lane["y"][-1] - center[1]) > 1.0:
                continue
            before, behind = [incoming], lane["length"]
            while behind < ROUTE_BEFORE_STOP_M and lanes[before[0]]["entry"]:
                before.insert(0, lanes[before[0]]["entry"][0])
                behind += lanes[before[0]]["length"]
            after, ahead = [], 0.0
            current = incoming
            while ahead < ROUTE_AFTER_STOP_M and lanes[current]["exit"]:
                current = straightest(lanes, current, lanes[current]["exit"])
                after.append(current)
                ahead += lanes[current]["length"]
            if behind >= ROUTE_BEFORE_STOP_M and ahead >= ROUTE_AFTER_STOP_M:
                return before + after, element_idx
    sys.exit(f"{TOWN}: no light with a long enough route")


def resample(points, spacing):
    """Points every `spacing` metres along the polyline (N, 3), the end included."""
    seg = np.diff(points[:, :2], axis=0)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(seg[:, 0], seg[:, 1]))])
    stations = np.append(np.arange(0.0, arc[-1], spacing), arc[-1])
    return np.column_stack([np.interp(stations, arc, points[:, k]) for k in range(3)]), stations


def route_polyline(lanes, lane_ids):
    pieces = []
    for k, lane_id in enumerate(lane_ids):
        lane = lanes[lane_id]
        pts = np.column_stack([lane["x"], lane["y"], lane["z"]])
        pieces.append(pts if k == 0 else pts[1:])
    return np.vstack(pieces)


class Route:
    """The ego's route in the bin frame: points every metre, their arc length, headings."""

    def __init__(self, polyline):
        self.points, self.arc = resample(polyline, 1.0)
        d = np.diff(self.points[:, :2], axis=0)
        self.headings = np.append(np.arctan2(d[:, 1], d[:, 0]), math.atan2(d[-1, 1], d[-1, 0]))

    def at(self, s):
        """(x, y, z, heading) at arc length s (bin frame)."""
        s = float(np.clip(s, 0.0, self.arc[-1]))
        x, y, z = (float(np.interp(s, self.arc, self.points[:, k])) for k in range(3))
        k = min(int(np.searchsorted(self.arc, s, side="right")) - 1, len(self.headings) - 1)
        h0, h1 = self.headings[k], self.headings[min(k + 1, len(self.headings) - 1)]
        span = self.arc[min(k + 1, len(self.arc) - 1)] - self.arc[k]
        frac = 0.0 if span <= 0 else (s - self.arc[k]) / span
        dh = math.atan2(math.sin(h1 - h0), math.cos(h1 - h0))
        return x, y, z, h0 + frac * dh


def light_phase(light_idx, tick, route_light_idx):
    """(state name, elapsed s, yellow time s) of a light at a tick: the route's light is green until tick 40, yellow
    to 60 (a 2 s yellow, cut short), red to 200 (the ego runs it at about tick 140), green again; the others cycle
    with offsets; light 3 has a frozen timer."""
    if light_idx == route_light_idx:
        if tick < 40:
            return "Green", tick * TICK_DT, 2.0
        if tick < 60:
            return "Yellow", (tick - 40) * TICK_DT, 2.0
        if tick < 200:
            return "Red", (tick - 60) * TICK_DT, 2.0
        return "Green", (tick - 200) * TICK_DT, 2.0
    cycle = 160
    phase = (tick + 37 * light_idx) % cycle
    yellow_time = 1.0e9 if light_idx == 3 else 3.0  # TrafficLightManipulator freezes the phase times
    if phase < 70:
        return "Green", phase * TICK_DT, yellow_time
    if phase < 90:
        return "Yellow", (phase - 70) * TICK_DT, yellow_time
    return ("Off" if light_idx == 5 else "Red"), (phase - 90) * TICK_DT, yellow_time


def build_world():
    """-> (init message, tick messages): the Leaderboard 1.0 agent's messages for the synthetic route."""
    import data_utils.mirror_map_bin as mbin
    from opengigaflow.ocean.cosim import carla_bridge as cb

    frame = Frame()
    data = mbin.read_bin(Path(cb.bin_path_for_town(TOWN, cb.DEFAULT_TOWN_BIN_DIR)))
    lanes = lane_table(data)
    lane_ids, route_element = find_route(data, lanes)
    route = Route(route_polyline(lanes, lane_ids))
    stop_line = data["traffic"][route_element]["stop_line"]
    stop_center = np.array([0.5 * (stop_line[0] + stop_line[3]), 0.5 * (stop_line[1] + stop_line[4])])
    stop_arc = float(route.arc[int(np.argmin(np.hypot(route.points[:, 0] - stop_center[0],
                                                      route.points[:, 1] - stop_center[1])))])
    route = Route(route.points[route.arc >= stop_arc - ROUTE_START_BEFORE_STOP_M])

    # driving waypoints: every lane every 10 m, plus three that match no lane (the calibration must reject them)
    driving_waypoints = []
    for lane_id in sorted(lanes):
        lane = lanes[lane_id]
        if lane["length"] < 12.0:
            continue
        pts, _ = resample(np.column_stack([lane["x"], lane["y"], lane["z"]]), 10.0)
        for k in range(1, len(pts) - 1):
            heading = math.atan2(pts[k + 1, 1] - pts[k - 1, 1], pts[k + 1, 0] - pts[k - 1, 0])
            cx, cy = frame.xy(pts[k, 0], pts[k, 1])
            dir_cx, dir_cy = frame.vec(math.cos(heading), math.sin(heading))
            driving_waypoints.append([f32(cx), f32(cy), f32(frame.z(pts[k, 2])), f32(-dir_cy), f32(dir_cx)])
    for k, (bx, by) in enumerate(((60.0, 60.0), (200.0, 10.0), (-30.0, 100.0))):
        cx, cy = frame.xy(bx + 7.0 * k, by)
        driving_waypoints.append([f32(cx), f32(cy), 0.0, 1.0, 0.0])

    # lights: one per bin light element
    stop_line_of = {}
    lights, light_elements = [], []
    for element_idx, element in enumerate(data["traffic"]):
        if element["type"] != 1:
            continue
        line = element["stop_line"]
        center = np.array([0.5 * (line[0] + line[3]), 0.5 * (line[1] + line[4])])
        heading = float(element["heading"])
        forward = np.array([math.cos(heading), math.sin(heading)])
        left = np.array([-forward[1], forward[0]])
        upstream = ROUTE_LIGHT_UPSTREAM_M if element_idx == route_element else 0.3
        stop = center - upstream * forward
        stop_line_of[element_idx] = (center, heading)
        backward = []
        # light 4's walk back misses every lane (20 m to the side): its match comes from the forward probes
        aside = 20.0 * left if len(lights) == 4 else np.zeros(2)
        for step in cb.LIGHT_PROBE_STEPS_M:
            px, py = frame.xy(*(stop - step * forward + aside))
            backward.append([f32(px), f32(py)])
        forward_probes = []
        for step in cb.LIGHT_PROBE_STEPS_M[1:]:
            px, py = frame.xy(*(stop + step * forward))
            forward_probes.append([f32(px), f32(py), f32(frame.yaw_deg(heading))])
        if len(lights) == 2:
            forward_probes[1] = None  # a probe CARLA found no waypoint for
        pole = center + 14.0 * forward + 5.0 * left
        if len(lights) == 7:
            pole = pole + np.array([140.0, -90.0])  # a pole that matched the wrong junction: dropped as an outlier
        trigger = center - 4.0 * forward
        sx, sy = frame.xy(*stop)
        lights.append(
            {
                "id": LIGHT_ID_BASE + element_idx,
                "x": f32(frame.xy(*pole)[0]),
                "y": f32(frame.xy(*pole)[1]),
                "trigger_x": f32(frame.xy(*trigger)[0]),
                "trigger_y": f32(frame.xy(*trigger)[1]),
                "stop_waypoints": [
                    {
                        "x": f32(sx),
                        "y": f32(sy),
                        "yaw_deg": f32(frame.yaw_deg(heading)),
                        "lane_width": 3.5,
                        "backward": backward,
                        "forward": forward_probes,
                    }
                ],
            }
        )
        light_elements.append(element_idx)
    route_light_idx = light_elements.index(route_element)
    route_stop_center, route_stop_heading = stop_line_of[route_element]
    route_stop_s = float(np.argmin(np.hypot(route.points[:, 0] - route_stop_center[0],
                                            route.points[:, 1] - route_stop_center[1])))
    route_stop_s = float(route.arc[int(route_stop_s)]) - ROUTE_LIGHT_UPSTREAM_M

    # two made-up stop signs: one beside the route behind the junction (box turned 90 degrees), one far away
    stop_signs = []
    for k, (s, yaw_turn) in enumerate(((30.0, 90.0), (25.0, 0.0))):
        bx, by, bz, heading = route.at(s)
        if k == 1:
            bx, by = bx + 300.0, by + 40.0
        cx, cy = frame.xy(bx, by)
        lane_yaw = frame.yaw_deg(heading)
        stop_signs.append(
            {
                "id": STOP_SIGN_ID_BASE + k,
                "center": [f32(cx), f32(cy), f32(frame.z(bz) + 0.5)],
                "extent": [2.0, 1.5, 1.0] if yaw_turn == 0.0 else [1.5, 2.0, 1.0],
                "yaw_deg": f32(lane_yaw + yaw_turn),
                "lane": [f32(cx), f32(cy), f32(frame.z(bz)), f32(lane_yaw)],
            }
        )

    # the ego (open loop: CARLA's plant does not follow the commands here): from s = 2 m at 5 m/s, up to 8 m/s; it
    # passes stop sign 0 without stopping (about tick 75), leaves the road for six ticks (100 to 105), runs its red
    # light (about tick 140), brakes behind the queue to a standstill (160 to 190), stands until tick 220, starts
    # again; the bicycle behind it hits it at ticks 280 to 282
    ticks = []
    s, v = 2.0, 5.0
    previous = None
    gear, shift_ticks = 2, 0
    ego_states = []
    for tick in range(TICK_COUNT):
        if 160 <= tick < 190:
            accel = -v / max((190 - tick) * TICK_DT, TICK_DT)
        elif 190 <= tick < 220:
            accel, v = 0.0, 0.0
        elif v < 8.0:
            accel = 2.0 if tick >= 220 else 1.5
        else:
            accel = 0.0
        v = max(v + accel * TICK_DT, 0.0)
        if v < 0.05 and accel <= 0.0:
            v, accel = 0.0, 0.0
        s += v * TICK_DT
        x, y, z, heading = route.at(s)
        lateral = 0.15 * math.sin(tick / 17.0) + (9.0 if 100 <= tick < 106 else 0.0)
        x, y = x - lateral * math.sin(heading), y + lateral * math.cos(heading)
        bvx, bvy = v * math.cos(heading), v * math.sin(heading)
        yaw_rate = 0.0 if previous is None else math.atan2(math.sin(heading - previous[3]),
                                                           math.cos(heading - previous[3])) / TICK_DT
        if previous is None:
            ax, ay = accel * math.cos(heading), accel * math.sin(heading)
        else:
            ax, ay = (bvx - previous[4]) / TICK_DT, (bvy - previous[5]) / TICK_DT
        previous = (x, y, z, heading, bvx, bvy)
        wanted_gear = 1 if v < 4.0 else (2 if v < 7.0 else 3)
        if wanted_gear != gear and shift_ticks == 0:
            gear, shift_ticks = wanted_gear, 4
        reported_gear = 0 if shift_ticks > 1 else gear
        shift_ticks = max(shift_ticks - 1, 0)
        cx, cy = frame.xy(x, y)
        cvx, cvy = frame.vec(bvx, bvy)
        cax, cay = frame.vec(ax, ay)
        ego_states.append((x, y, heading, v))
        ticks.append(
            {
                "ego": [f32(cx), f32(cy), f32(frame.z(z) + 0.02), f32(frame.yaw_deg(heading)), f32(cvx), f32(cvy),
                        0.0, f32(-math.degrees(yaw_rate)), f32(cax), f32(cay)],
                "ego_gear": int(reported_gear),
                "s": s,
            }
        )

    # partners in the bin frame per tick: (x, y, heading, speed, extent x, extent y, walker, two wheeler, id) or None
    other_lane = None
    for lane_id in sorted(lanes):
        lane = lanes[lane_id]
        if lane_id in lane_ids or lane["length"] < 40.0:
            continue
        mid = len(lane["x"]) // 2
        if np.min(np.hypot(route.points[:, 0] - lane["x"][mid], route.points[:, 1] - lane["y"][mid])) < 15.0:
            other_lane = lane_id
            break
    other = Route(lanes, [other_lane]) if other_lane is not None else route

    def partners_at(tick):
        ego_s = ticks[tick]["s"]
        rows = []
        lead_s = ego_s + 9.0 if 150 <= tick < 225 else ego_s + 22.0
        x, y, _, heading = route.at(lead_s)
        rows.append((x, y, heading, 0.0 if tick in range(185, 225) else 6.0, 2.2, 0.9, 0.0, 0.0, 101))
        x, y, _, heading = other.at((20.0 + 7.0 * tick * TICK_DT) % max(other.arc[-1], 1.0))
        rows.append((x, y, heading, 7.0, 2.0, 0.95, 0.0, 0.0, 102))
        x, y, _, heading = route.at(30.0)
        rows.append((x + 6.0 * math.sin(heading), y - 6.0 * math.cos(heading), heading, 0.0, 2.3, 1.0, 0.0, 0.0, 103))
        if 50 <= tick < 200:  # a walker crosses in front of the stop line
            cx, cy = route_stop_center
            fwd = np.array([math.cos(route_stop_heading), math.sin(route_stop_heading)])
            lat = np.array([-fwd[1], fwd[0]])
            p = np.array([cx, cy]) + 4.0 * fwd + (-6.0 + 1.4 * (tick - 50) * TICK_DT) * lat
            rows.append((p[0], p[1], route_stop_heading + math.pi / 2, 0.0 if tick in range(80, 90) else 1.4,
                         0.25, 0.25, 1.0, 0.0, 104))
        x, y, _, heading = route.at(max(ego_s - (0.5 if 280 <= tick < 283 else 12.0), 0.0))
        rows.append((x, y, heading, 4.0, 0.9, 0.35, 0.0, 1.0, 105))  # a bicycle behind the ego
        return rows

    tick_messages = []
    for tick in range(TICK_COUNT):
        ex, ey, _, _ = ego_states[tick]
        rows = []
        for x, y, heading, speed, ext_x, ext_y, walker, two_wheeler, actor_id in partners_at(tick):
            cx, cy = frame.xy(x, y)
            cvx, cvy = frame.vec(speed * math.cos(heading), speed * math.sin(heading))
            ground = frame.z(route.points[0, 2])
            row = [f32(cx), f32(cy), f32(ground), f32(frame.yaw_deg(heading)), f32(cvx), f32(cvy), 0.0,
                   f32(3.0 * math.sin(tick / 9.0 + actor_id)), f32(0.2 * math.cos(tick / 7.0)), 0.0,
                   f32(0.7 if walker == 0.0 else 0.9), f32(ext_x), f32(ext_y), f32(0.7 if walker == 0.0 else 0.9),
                   walker, two_wheeler, float(actor_id)]
            rows.append((math.hypot(x - ex, y - ey), row))
        rows.sort(key=lambda item: item[0])
        light_states, light_timers = [], []
        for light_idx, light in enumerate(lights):
            name, elapsed, yellow_time = light_phase(light_idx, tick, route_light_idx)
            light_states.append([light["id"], name])
            light_timers.append([light["id"], f32(elapsed), f32(yellow_time)])
        to_line = route_stop_s - ticks[tick]["s"]
        snapshot = {
            "ego": ticks[tick]["ego"],
            "ego_gear": ticks[tick]["ego_gear"],
            "partners": [row for _, row in rows],
            "light_states": light_states,
            "light_timers": light_timers,
            "ego_light_id": lights[route_light_idx]["id"] if -3.0 < to_line < 30.0 else -1,
        }
        _, _, _, heading = route.at(ticks[tick]["s"])
        ground_truth = {
            "collision": ["vehicle.bh.crossbike"] if tick in (280, 281) else [],
            "lane": [
                f32(abs(0.15 * math.sin(tick / 17.0)) + (9.0 if 100 <= tick < 106 else 0.0)),
                3.5,
                f32(1.1) if tick % 50 < 5 else -1.0,
                2.5 if tick % 50 < 5 else 0.0,
                f32(frame.yaw_deg(heading) + (180.0 if 250 <= tick < 254 else 0.0)),
                1.0 if 0.0 < -to_line < 20.0 else 0.0,
            ],
        }
        tick_messages.append({"type": "tick", "snapshot": snapshot, "ground_truth": ground_truth})

    dense = []
    for k in range(len(route.points)):
        cx, cy = frame.xy(route.points[k, 0], route.points[k, 1])
        dense.append([f32(cx), f32(cy), f32(frame.z(route.points[k, 2]))])
    sparse = [dense[k] for k in range(0, len(dense), 50)] + [dense[-1]]
    init = {
        "type": "init",
        "route": {
            "town": TOWN,
            "tick_dt": TICK_DT,
            "ego": {
                "extent": list(EGO_EXTENT),
                "box_z": EGO_BOX_Z,
                "blueprint": EGO_BLUEPRINT,
                "state": ticks[0]["ego"],
            },
            "sparse_plan": sparse,
            "dense_plan": dense,
            "driving_waypoints": driving_waypoints,
            "lights": lights,
            "stop_signs": stop_signs,
            "ground_truth": True,
        },
    }
    return init, tick_messages


# ------------------------------------------------------------------------------------------------ the reference's server


def run_reference_server(pt_path, init, tick_messages, out_dir):
    """policy_server.serve's handling of the messages with recording hooks -> (lines, tensors, telemetry text,
    replay path)."""
    import torch

    from opengigaflow.ocean.cosim import carla_bridge as cb
    from opengigaflow.ocean.cosim.carla import shadow_ego as se
    from opengigaflow.ocean.cosim.carla.lb1.ground_truth import LeaderboardOneGroundTruth

    for name in [k for k in os.environ if k.startswith("COSIM_")]:
        del os.environ[name]
    os.environ.update(
        {
            "COSIM_TELEMETRY": str(out_dir / "telemetry"),
            "COSIM_WORLD_LOG": str(out_dir / "world_log"),
            "COSIM_OBS_HTML": str(out_dir / "obs_html"),
            "COSIM_OBS_HTML_RENDER": "0",
        }
    )
    torch.set_num_threads(1)
    lines = []
    recorded = {}

    original_calibrate = cb.calibrate_town_offset

    def recording_calibrate(*args):
        offset, z_offset, before, after = original_calibrate(*args)
        recorded["calibration"] = (offset, z_offset, before, after)
        return offset, z_offset, before, after

    cb.calibrate_town_offset = recording_calibrate
    original_map_lights = cb.map_lights_to_bin

    def recording_map_lights(*args):
        mapping, count = original_map_lights(*args)
        recorded["light_map"] = [list(m) for m in mapping]
        return mapping, count

    cb.map_lights_to_bin = recording_map_lights
    original_overrides = cb.light_stop_line_overrides

    def recording_overrides(*args, **kwargs):
        indices, lines_ = original_overrides(*args, **kwargs)
        recorded["line_overrides"] = (indices.copy(), lines_.copy())
        return indices, lines_

    cb.light_stop_line_overrides = recording_overrides

    shadow = se.ShadowEgo(str(pt_path), "route_golden")
    per_tick = {name: [] for name in ("actions", "action_index", "value", "entropy", "policy_probs", "logits")}
    pools = {}
    obs_rows = []
    original_policy_actions = shadow._policy_actions

    def recording_policy_actions(obs):
        actions, aux = original_policy_actions(obs)
        with torch.no_grad():
            logits, _ = shadow.policy.forward_eval(torch.as_tensor(obs))
        per_tick["actions"].append(np.asarray(actions, np.float32).reshape(-1))
        per_tick["action_index"].append(int(np.asarray(aux["action_index"]).reshape(-1)[0]))
        per_tick["value"].append(np.asarray(aux["value"], np.float32).reshape(-1)[0])
        per_tick["entropy"].append(np.asarray(aux["entropy"], np.float32).reshape(-1)[0])
        per_tick["policy_probs"].append(np.asarray(aux["policy_probs"], np.float32).reshape(-1))
        per_tick["logits"].append(logits.numpy().astype(np.float32).reshape(-1))
        for pool_name, counts in aux["pool"].items():
            pools.setdefault(pool_name, []).append(np.asarray(counts, np.int16).reshape(-1))
        obs_rows.append(np.asarray(obs, np.float32).reshape(-1).copy())
        return actions, aux

    shadow._policy_actions = recording_policy_actions

    route = init["route"]
    shadow.init_route(route)
    ground_truth = LeaderboardOneGroundTruth(route["lights"], route["stop_signs"], route["ego"]["extent"][0])
    offset, z_offset, before, after = recorded["calibration"]
    lines.append(f"calibration {hex_double(offset[0])} {hex_double(offset[1])} {hex_double(z_offset)} "
                 f"{hex_double(before)} {hex_double(after)}")
    lines.append(f"transform {hex_double(shadow.transform.tx)} {hex_double(shadow.transform.ty)} "
                 f"{hex_double(shadow.transform.tz)}")
    lines.append("light_map " + json.dumps(recorded["light_map"], separators=(",", ":")))
    indices, override_lines = recorded["line_overrides"]
    lines.append(f"line_overrides {' '.join(str(int(i)) for i in indices)} | {hex_floats(override_lines)}")
    lines.append(f"stop_sign_lines {hex_floats(shadow._stop_sign_lines)}")
    lines.append(f"num_traffic {shadow.num_traffic}")
    lines.append(f"route_goals {len(shadow.route_goals)} {hex_floats(shadow.route_goals)}")
    lines.append(f"stop_line_centers {crc(np.asarray(shadow.stop_line_centers, np.float64))}")
    lines.append(f"partner_slots {shadow.partner_slots}")
    lines.append(f"env obs_slots_partners_n {shadow.env.obs_slots_partners_n} max_speed_mps "
                 f"{hex_double(shadow.env.max_speed_mps)} goal_radius {hex_double(shadow.env.goal_radius)} "
                 f"num_goals {shadow.env.num_goals}")

    for tick, message in enumerate(tick_messages):
        snapshot = message["snapshot"]
        result = shadow.step(snapshot)
        carla_flags = ground_truth.update(snapshot, message["ground_truth"])
        shadow.telemetry(result, carla_flags)
        steer, throttle, brake = (float(v) for v in result.control)
        pd = result.pd_flags
        lines.append(
            f"tick {tick} obs {crc(obs_rows[-1])} control {hex_double(steer)} {hex_double(throttle)} "
            f"{hex_double(brake)} pd {pd['collision']:.0f}{pd['offroad']:.0f}{pd['red_light']:.0f}"
            f"{pd['stop_sign']:.0f} carla {carla_flags['collision']:.0f}{carla_flags['offroad']:.0f}"
            f"{carla_flags['red_light']:.0f}{carla_flags['stop_sign']:.0f} target_speed "
            f"{hex_double(shadow.target_speed_mps)} goal {shadow.goal_window.current_index} "
            f"{shadow.goal_window.window_start} intent {hex_double(shadow._intent_accel_mps2)} "
            f"{hex_double(shadow._intent_steering_rad)} held {int(shadow._held)} gear "
            f"{shadow.controller._engaged_gear} lights {crc(shadow.last_light_states.astype(np.int32))} "
            f"{crc(shadow.last_yellow_remaining_s.astype(np.float32))}"
        )
    stats = shadow.controller.stats()
    lines.append("controller_stats " + json.dumps(stats, sort_keys=True))
    shadow.finish()

    world_log = np.load(out_dir / "world_log" / "route_golden.npz")
    tensors = {f"world_log.{name}": world_log[name] for name in world_log.files if name != "meta"}
    meta = json.loads(str(world_log["meta"]))
    meta["town_bin"] = meta["town_bin"].replace(str(EVAL_ROOT) + "/", "${EVAL_ROOT}/")
    lines.append("world_log_meta " + json.dumps(meta, sort_keys=True))
    for name in sorted(world_log.files):
        if name != "meta":
            lines.append(f"world_log {name} {world_log[name].dtype} {list(world_log[name].shape)} "
                         f"{crc(world_log[name])}")
    tensors["actions"] = np.stack(per_tick["actions"]).astype(np.float32)
    tensors["action_index"] = np.asarray(per_tick["action_index"], np.int32)
    tensors["value"] = np.asarray(per_tick["value"], np.float32)
    tensors["entropy"] = np.asarray(per_tick["entropy"], np.float32)
    tensors["policy_probs"] = np.stack(per_tick["policy_probs"]).astype(np.float32)
    tensors["logits"] = np.stack(per_tick["logits"]).astype(np.float32)
    for pool_name, rows in pools.items():
        tensors[pool_name] = np.stack(rows).astype(np.int16)
    tensors["obs_rows"] = np.stack(obs_rows[::OBS_ROW_STRIDE]).astype(np.float32)
    telemetry = (out_dir / "telemetry" / "route_golden.csv").read_text()
    return lines, tensors, telemetry, out_dir / "obs_html" / "route_golden.replay.zlib"


def replay_lines(replay_path):
    raw = zlib.decompress(replay_path.read_bytes())
    header_length = struct.unpack("<I", raw[:4])[0]
    header = raw[4 : 4 + header_length].decode("utf-8")
    data_start = 4 + header_length + ((-(4 + header_length)) % 4)
    out = [f"replay_data {len(raw) - data_start}", "replay_header " + header.replace(f'"{EVAL_ROOT}/', '"${EVAL_ROOT}/')]
    for name, meta in json.loads(header)["chunks"].items():
        chunk = raw[data_start + meta["offset"] : data_start + meta["offset"] + meta["nbytes"]]
        out.append(f"replay_chunk {name} {meta['nbytes']} {zlib.crc32(chunk):08x}")
    return out


def export_policy_outputs(pt_paths, obs_rows):
    """policy_<run>.safetensors: each run's PyTorch CPU outputs for the observation rows (sample_logits with mean
    selection, as ShadowEgo._policy_actions; obs_replay.policy_outputs for the probabilities and pool winners)."""
    import torch

    import opengigaflow.ocean.torch as drive_torch
    import opengigaflow.pytorch

    for name, pt_path in pt_paths.items():
        cfg, env = shadow_env_for_weights(Path(pt_path).parent / "config.yaml")
        try:
            if int(env.num_obs) != obs_rows.shape[1]:
                sys.exit(f"run_{name}: {env.num_obs} observation columns, the stream's rows have {obs_rows.shape[1]}")
            policy = getattr(drive_torch, cfg.get("policy_name", "Drive"))(env, **cfg["policy"])
        finally:
            env.close()
        policy.load_state_dict(torch.load(pt_path, map_location="cpu", weights_only=False))
        policy.eval()
        obs = torch.as_tensor(obs_rows)
        with torch.no_grad():
            logits, value = policy.forward_eval(obs)
            action, _, entropy, cont_action = opengigaflow.pytorch.sample_logits(
                logits, action_selection=opengigaflow.pytorch.ACTION_SELECT_MEAN, env_continuous=True, policy=policy
            )
            probs = torch.softmax(logits, dim=-1)
            pool = policy.pool_slot_counts(obs)
        tensors = {
            "obs_rows": obs_rows,
            "logits": logits.numpy().astype(np.float32),
            "value": value.numpy().reshape(-1).astype(np.float32),
            "entropy": entropy.numpy().reshape(-1).astype(np.float32),
            "policy_probs": probs.numpy().astype(np.float32),
            "actions": cont_action.numpy().astype(np.float32),
            "action_index": action.numpy().astype(np.int32).reshape(-1),
        }
        for pool_name, counts in pool.items():
            tensors[pool_name] = counts.numpy().astype(np.int16)
        save_tensors(f"policy_{name}.safetensors", tensors)


def save_tensors(name, tensors):
    """tests/golden/cosim/<name>: the arrays in the trainer's safetensors writer (the venv has no safetensors)."""
    import torch

    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
    entries = [(key, torch.from_numpy(np.ascontiguousarray(value))) for key, value in tensors.items()]
    convert_checkpoint.write_safetensors(str(GOLDEN_DIR / name), entries)
    print(f"wrote {GOLDEN_DIR / name} ({(GOLDEN_DIR / name).stat().st_size} bytes)")


# ------------------------------------------------------------------------------------------------ the replay pages

PAGES_INPUT_DIR = "pages_input"  # tests/golden/cosim/pages_input: the synthetic run folder before rendering
PAGES_FRAMES = 120
PAGES_AGENT_FIELDS = 6
PAGES_OFFSET = (-204.0, 148.5)  # a world log's calibrated offset (TOWN_OFFSETS["Town01"] is (-204.34, 148.75))
PAGES_RENDERS = (  # (name, command line after the run folder): the job scripts' render, then every route run
    ("failures", ["--routes", "{run}/routes.xml", "--select", "failures", "--workers", "3"]),
    ("all", ["--select", "all", "--workers", "2"]),
)
PAGES_ROUTES_XML = """<?xml version="1.0" encoding="UTF-8"?>
<routes>
   <!-- <route id="1" town="Town09"> commented out: ElementTree drops it -->
   <route id="0" town="Town01">
      <waypoint x="1.0" y="2.0" z="0.0"/>
   </route>
   <route id='1' town='Town01'/>
   <route id="2" town="Town02">
   </route>
   <route town="Town03" id="3"></route>
</routes>
"""
PANEL_KEYS = (
    "collisions_pedestrian", "collisions_vehicle", "collisions_layout", "red_light", "stop_infraction",
    "outside_route_lanes", "route_dev", "vehicle_blocked", "route_timeout", "scenario_timeouts",
    "min_speed_infractions", "yield_emergency_vehicle_infractions",
)


def pages_track(start, step):
    """The ego's bin-frame track of a synthetic replay: a straight line from start, step metres per frame."""
    frame = np.arange(PAGES_FRAMES, dtype=np.float32)
    return np.stack([np.float32(start[0]) + np.float32(step[0]) * frame, np.float32(start[1]) + np.float32(step[1]) * frame], 1)


def pages_replay(track):
    """A replay as viz._pack_replay_binary packs it: the ego on `track`, two partners far away, a few road points."""
    from opengigaflow import viz

    agents = np.zeros((PAGES_FRAMES, 3, PAGES_AGENT_FIELDS), np.float32)
    agents[:, 0, :2] = track
    agents[:, 1:, 0] = 5000.0
    agents[:, :, 2] = 0.25
    road = np.arange(12, dtype=np.float32).reshape(4, 3)
    return viz._pack_replay_binary({"version": 1, "dt": 0.05}, {"road_points": road, "agent_f32": agents})


def carla_position(track, frame, offset, jitter=(0.0, 0.0)):
    """The leaderboard's 'x=.., y=.., z=..' of the ego's bin position at `frame` (bin = (x + tx, -y + ty))."""
    x = float(track[frame, 0]) - offset[0] + jitter[0]
    y = -(float(track[frame, 1]) - offset[1]) + jitter[1]
    return f"x={round(x, 3)}, y={round(y, 3)}, z=0.032"


def pages_record(route_id, status, scores, infractions, meta):
    record = {"index": 0, "route_id": route_id, "status": status, "infractions": {key: [] for key in PANEL_KEYS},
              "scores": scores, "meta": meta, "num_infractions": sum(len(v or []) for v in infractions.values())}
    record["infractions"].update(infractions)
    return record


def write_result(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"_checkpoint": {"global_record": {}, "progress": [len(records), len(records)],
                                                "records": records}, "entry_status": "Finished"}, indent=2))


def write_telemetry(path, flagged_frames, line_end="\n"):
    header = ("step,current_speed,target_speed,ego_action,goal_cursor,goal_dist_m,near_light_dist_m,near_light_state,"
              "pd_infr_collision,pd_infr_offroad,pd_infr_red,pd_infr_stop,"
              "carla_infr_collision,carla_infr_offroad,carla_infr_red,carla_infr_stop")
    rows = [header]
    for step in range(PAGES_FRAMES):
        red = 1 if step in flagged_frames else 0
        rows.append(f"{step},4.000,5.000,0.25,{step // 10},12.0,-1.0,-1,0,0,0,0,0,0,{red},0")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((line_end.join(rows) + line_end + line_end).encode())  # an empty last line: DictReader skips it


def write_world_log(path, meta, compressed=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    save = np.savez_compressed if compressed else np.savez
    with open(path, "wb") as log_file:
        save(log_file, ego=np.zeros((2, 7), np.float32), meta=json.dumps(meta))


def minimal_page(path, payload):
    """A page as only its payload chunks matter to read_replay_source: two chunks (3 bytes split off the front)."""
    import base64

    chunks = [payload[:3], payload[3:]]
    body = "\n".join(f'<script type="application/octet-stream" class="payload-chunk">{base64.b64encode(c).decode()}</script>'
                     for c in chunks)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"<html><body>\n{body}\n</body></html>\n")


def build_pages_run(run):
    """The synthetic run folder (see export_pages)."""
    town01 = (-204.34, 148.75)
    town02 = (-93.70, 213.06)
    routes = run / "routes"
    obs = run / "obs_html"
    run.mkdir(parents=True)
    (run / "routes.xml").write_text(PAGES_ROUTES_XML)
    (run / "report").mkdir(parents=True)
    (run / "report" / "index.html").write_text("<html>analysis report</html>\n")
    obs.mkdir(parents=True)
    (obs / "notes.html").write_text("<html>not a route page</html>\n")

    # route_00_s1, a route folder: three records, two attempts that left files (the first record's attempt crashed)
    track_b = pages_track((100.0, -50.0), (0.5, 0.25))
    track_c = pages_track((140.0, -20.0), (-0.25, 0.5))
    folder = routes / "route_00_s1"
    stem_b, stem_c = "2026-11-20_10-00-00", "2026-11-20_11-00-00"
    record_a = pages_record("RouteScenario_0_rep0", "Failed - Agent crashed",
                            {"score_route": 0.0, "score_penalty": 1.0, "score_composed": 0.0}, {}, {})
    record_b = pages_record(
        "RouteScenario_0_rep1", "Failed - Agent got blocked",
        {"score_route": 45.6, "score_penalty": 0.6, "score_composed": 27.36},
        {
            "collisions_vehicle": [
                f"Agent collided against object with type=vehicle.audi.a2 and id=211 at ({carla_position(track_b, 10, PAGES_OFFSET, (0.4, -0.3))})",
                f"Agent collided against object with type=vehicle.bmw.grandtourer and id=212 at ({carla_position(track_b, 60, PAGES_OFFSET, (30.0, 0.0))})",
            ],
            "red_light": ["Agent ran a red light 2004 at (x=11.0, y=22.0, z=0.0)"],
            "vehicle_blocked": [f"Agent got blocked at ({carla_position(track_b, 115, PAGES_OFFSET, (1.0, 1.0))})"],
            "min_speed_infractions": ["Average agent speed is 2.1 m/s, 41.2% of the average of the other vehicles"],
        },
        {"route_length": 812.5, "duration_game": 95.5, "duration_system": 301.7},
    )
    record_c = pages_record(
        "RouteScenario_0_rep2", "Completed",
        {"score_route": 100.0, "score_penalty": 0.8, "score_composed": 80.0},
        {"stop_infraction": [f"Agent ran a stop with id=3001 at ({carla_position(track_c, 70, town01, (0.0, 2.0))})"]},
        {"route_length": 400.25, "duration_game": 40.0, "duration_system": 120.0},
    )
    write_result(folder / "result.json", [record_a, record_b, record_c])
    write_telemetry(folder / "telemetry" / f"{stem_b}.csv", {50})
    write_world_log(folder / "world_log" / f"{stem_b}.npz",
                    {"town": "Town01", "town_bin": "x/opendrive__Town01.bin", "dt": 0.1, "tick_dt": 0.05,
                     "offset": list(PAGES_OFFSET), "z_offset": 0.6})
    (folder / "obs_html").mkdir(parents=True)
    (folder / "obs_html" / f"{stem_b}.replay.zlib").write_bytes(pages_replay(track_b))
    (folder / "carla_view").mkdir(parents=True)
    (folder / "carla_view" / f"{stem_b}.mp4").write_bytes(b"")
    (folder / "obs_html" / f"{stem_c}.replay.zlib").write_bytes(pages_replay(track_c))
    write_world_log(folder / "world_log" / f"{stem_c}.npz", {"town": "Town01", "offset": []})  # no tick_dt

    # route_01_s2, tidied (flat files): one record, an older page of it in obs_html
    track_1 = pages_track((60.0, -90.0), (0.4, -0.3))
    long_message = ("Agent collided against object with type=static.prop & <name> \"quoted\" 'single' ü→ and a long tail "
                    + "x" * 60 + f" at ({carla_position(track_1, 90, PAGES_OFFSET, (0.5, 0.5))})")
    pedestrian = f"Agent collided against object with type=walker.pedestrian.0001 and id=7 at ({carla_position(track_1, 5, PAGES_OFFSET)})"
    record_1 = pages_record(
        "RouteScenario_1", "Failed - Agent deviated from the route",
        {"score_route": 52.5, "score_penalty": 0.0598, "score_composed": 3.14159},
        {
            "collisions_pedestrian": [pedestrian, pedestrian],
            "collisions_layout": [long_message],
            "red_light": ["Agent ran a red light 2001 at (x=1.0, y=2.0, z=0.0)", "Agent ran a red light 2002 at (x=3.0, y=4.0, z=0.0)"],
            "outside_route_lanes": ["Agent went outside its route lanes for about 32.123 meters (3.21% of the completed route)"],
            "route_dev": [f"Agent deviated from the route at ({carla_position(track_1, 100, PAGES_OFFSET, (-2.0, 1.5))})"],
            "scenario_timeouts": None,
        },
        {"route_length": 1234.5, "duration_game": 100.25, "duration_system": 333.0},
    )
    write_result(routes / "route_01_s2.result.json", [record_1])
    write_telemetry(routes / "route_01_s2.telemetry.csv", {20, 60}, line_end="\r\n")
    write_world_log(routes / "route_01_s2.world_log.npz",
                    {"town": "Town01", "dt": 0.1, "tick_dt": 0.05, "offset": list(PAGES_OFFSET)}, compressed=False)
    (routes / "route_01_s2.obs_html.replay.zlib").write_bytes(pages_replay(track_1))
    (obs / "ds099.0_Town01_route01_s2.html").write_text("<html>an older page of route 1, seed 2</html>\n")

    # route_02_s1, tidied without its replay: the page rendered before is the replay source
    track_2 = pages_track((-20.0, 30.0), (0.3, 0.3))
    record_2 = pages_record(
        "RouteScenario_2_rep0", "Failed - Agent timed out",
        {"score_route": 25, "score_penalty": 0.5, "score_composed": 12.5},
        {
            "collisions_vehicle": [f"Agent collided against object with type=vehicle.tesla.model3 and id=9 at ({carla_position(track_2, 33, town02)})"],
            "route_timeout": ["Route timeout."],
        },
        {"route_length": 99.0, "duration_game": 300.0, "duration_system": 900.0},
    )
    write_result(routes / "route_02_s1.result.json", [record_2])
    minimal_page(obs / "ds012.5_TIMEOUT_route02_s1.html", pages_replay(track_2))

    # route_03, a route folder of a run before the seeds: a route that passed
    track_3 = pages_track((0.0, 0.0), (1.0, 0.0))
    record_3 = pages_record("RouteScenario_3_rep0", "Completed",
                            {"score_route": 100, "score_penalty": 1, "score_composed": 100},
                            {"min_speed_infractions": ["Average agent speed is 5.0 m/s"]}, {})
    folder = routes / "route_03"
    write_result(folder / "result.json", [record_3])
    (folder / "obs_html").mkdir(parents=True)
    (folder / "obs_html" / "2026-11-21_09-00-00.replay.zlib").write_bytes(pages_replay(track_3))
    write_world_log(folder / "world_log" / "2026-11-21_09-00-00.npz", {"town": "Town01", "tick_dt": 0.05})


def export_pages(work_dir):
    """pages_input/ (the synthetic run folder) and pages_expected.txt: what the reference's
    scripts/eval/render_carla_obs_html.py does to it, rendered twice (PAGES_RENDERS): its output lines, every file of
    obs_html/ (size, CRC32), and per page the panel and marks it put after <body>."""
    import contextlib
    import importlib.util
    import io

    run = work_dir / "pages_run"
    build_pages_run(run)
    input_dir = GOLDEN_DIR / PAGES_INPUT_DIR
    if input_dir.exists():
        shutil.rmtree(input_dir)
    shutil.copytree(run, input_dir)
    print(f"wrote {input_dir}")

    spec = importlib.util.spec_from_file_location("render_carla_obs_html", EVAL_ROOT / "scripts/eval/render_carla_obs_html.py")
    render = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(render)
    panels = {}
    original_render_page = render.render_page

    def recording_render_page(zlib_path, html_path, panel):
        panels[Path(html_path).name] = panel
        original_render_page(zlib_path, html_path, panel)

    render.render_page = recording_render_page
    lines = []
    for name, arguments in PAGES_RENDERS:
        panels.clear()
        output = io.StringIO()
        argv = sys.argv
        sys.argv = ["render_carla_obs_html.py", str(run)] + [a.replace("{run}", str(run)) for a in arguments]
        try:
            with contextlib.redirect_stdout(output):
                render.main()
        finally:
            sys.argv = argv
        lines.append(f"render {name} " + " ".join(arguments))
        lines += ["stdout " + line.replace(str(run), "${RUN}") for line in output.getvalue().splitlines()]
        for path in sorted((run / "obs_html").iterdir()):
            data = path.read_bytes()
            lines.append(f"file {path.name} {len(data)} {zlib.crc32(data):08x}")
        for page in sorted(panels):
            lines.append(f"panel {page} {panels[page]}")
    write_bytes("pages_expected.txt", ("\n".join(lines) + "\nend\n").encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pages-only", action="store_true", help="write only pages_input/ and pages_expected.txt")
    parser.add_argument(
        "--reference",
        default=str(reference_cosim.DEFAULT_REFERENCE_ROOT),
        help="the reference checkout the removed server files are read from (default: %(default)s)",
    )
    args = parser.parse_args()
    global EVAL_ROOT
    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
    work_dir = Path(tempfile.mkdtemp(prefix="cosim_goldens_")).resolve()
    try:
        EVAL_ROOT = reference_cosim.materialize(args.reference, work_dir / "eval")
        sys.path.insert(0, str(EVAL_ROOT))
        require_eval_copy()
        if not args.pages_only:
            pt_paths = export_runs(work_dir)
            init, tick_messages = build_world()
            stream = [init] + tick_messages + [{"type": "finish"}]
            write_bytes("lb1_stream.jsonl", "".join(json.dumps(m, separators=(",", ":")) + "\n" for m in stream).encode())
            lines, tensors, telemetry, replay_path = run_reference_server(
                pt_paths[STREAM_RUN], init, tick_messages, work_dir / "server"
            )
            write_bytes("lb1_expected.txt", ("\n".join(lines) + "\nend\n").encode())
            save_tensors("lb1_expected.safetensors", tensors)
            write_bytes("lb1_telemetry.csv", telemetry.encode())
            write_bytes("lb1_replay.txt", ("\n".join(replay_lines(replay_path)) + "\nend\n").encode())
            export_policy_outputs(pt_paths, tensors["obs_rows"])
        export_pages(work_dir)
    finally:
        shutil.rmtree(work_dir)


if __name__ == "__main__":
    main()
