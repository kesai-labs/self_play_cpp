"""Exports the golden files of the C++ self-play evaluation (src/eval/, src/env/eval_*.cpp) from the reference's
evaluation code in this repository's eval/ folder.

Run with the reference venv, from eval/ (so the copied package and its relative benchmark and map paths are used):

    cd /home/jaeger/ordnung/internal/self_play_cpp/eval && PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD \\
        /home/jaeger/ordnung/internal/PufferDrive/.venv/bin/python -B ../tools/export_eval_goldens.py all

Writes only into tests/golden/eval/ of this repository. Subcommands:
    trace     trace_<case>.txt plus <case>_episode_metrics.csv and <case>_evaluation_summary.json: the eval loop of
              rl.py _run_eval_rollout (benchmark args, worker plan, vector env, reset) with scripted actions in place
              of the policy. Per step the CRC32 of every stream vecenv.step returns, every episode summary, and the
              reference's own report (evaluation_utils._write_eval_reports) of the collected episodes.
    actions   eval_actions.safetensors: logits and the continuous actions sample_logits gives for them with
              action_selection mean and mode under bf16 autocast, eager and compiled, and the replay capture's
              per-step outputs for them (the argmax class, the entropy, the softmax; see export_actions).
    numbers   numbers.txt: Python's float repr of chosen doubles and float(np.sum(list)) of generated float64 lists
              (the formatting and the pairwise summation of the report)
    replay    replay_rerun.txt: a failure re-run as rl.py _render_eval_failures plans it (two episodes of the
              selfplay_small trace by map and seed, one scenario of max_agents_per_env agents per worker) with the
              reference's EvalReplayCapture and scripted policy outputs (replay_policy_values): every episode's
              summary, and its replay payload (viz.encode_interactive_replay) as the header JSON and a CRC32 per chunk;
              replay_page_tiny.html: viz.render_interactive_replay_zlib of a 4-byte payload (the page template);
              replay_gallery/index.html: viz.build_gallery_index over three pages with failure metrics
    tidy      tidy_selected_failures.csv, tidy_failure_episodes.csv, tidy_gallery/index.html: the failure tables and
              the gallery of the reference's tidied self-play evaluation (scripts/eval/tidy_selfplay_eval.py, read
              from the reference commit: it is no longer in eval/) over two
              shards made of the trace goldens' episodes (shard00: selfplay_small, shard01: selfplay_offset_capped),
              each laid out as rl.py lays out a shard with eval.render_filter all_infractions: its episode_metrics.csv,
              failures/selected_failures.csv (select_render_rows) and, for the re-runs, failures/episode_metrics.csv
              (the selected episodes again, with has_replay and replay_path as EvalReplayCapture adds them, the
              replay_path naming the page /results/obs_html/<stem>.html) and the pages
    all       all of them
"""

import argparse
import json
import os
import struct
import sys
import zlib

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVAL_ROOT = os.path.join(REPO_ROOT, "eval")
# The reference checkout (CMake's SPC_REFERENCE_ROOT): only its git objects are read, never its working tree.
REFERENCE_ROOT = os.environ.get("SPC_REFERENCE_ROOT", os.path.join(os.path.dirname(REPO_ROOT), "PufferDrive"))
GOLDEN_DIR = os.path.join(REPO_ROOT, "tests", "golden", "eval")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from export_sim_goldens import crc, hex_double, trace_actions, yaml_value_text  # noqa: E402

# Small cases of the self-play benchmark's code path. selfplay_fast's settings with shorter scenarios and fewer of
# them; 13 scenarios over 3 workers give windows of 5, 4 and 4, so worker 0 runs a batch more than the others and
# the others are exhausted while it still steps. eval.num_agents 128 holds two scenarios of 50 agents per batch
# (28 rows stay unused). benchmark_env is set in the loaded benchmark's env, as a benchmark file would set it (no
# self-play benchmark caps its batches, and max_scenarios_per_batch is not a setting of the command line).
TRACE_CASES = {
    "selfplay_small": dict(
        benchmark="selfplay_fast",
        overrides=["num_scenarios=13", "vec.num_envs=3", "eval.num_agents=128", "env.scenario_length=40"],
        scenario_offset=0,
    ),
    "selfplay_offset_capped": dict(
        benchmark="selfplay_fast",
        overrides=["num_scenarios=7", "vec.num_envs=2", "eval.num_agents=128", "env.scenario_length=30"],
        benchmark_env={"max_scenarios_per_batch": 1},
        scenario_offset=1003,
    ),
}
# Keys of the per-worker env kwargs that the planner sets and the C++ side takes from its window, not its config.
PLANNED_KEYS = ("starting_map", "num_eval_scenarios", "capture_replay", "replay_worker_idx")
GOLDEN_ACTION_ROWS = 3072


def write_text(name, text):
    os.makedirs(GOLDEN_DIR, exist_ok=True)
    path = os.path.join(GOLDEN_DIR, name)
    with open(path, "w") as out:
        out.write(text)
    print(f"wrote {path} ({os.path.getsize(path)} bytes)")


def require_eval_copy():
    import opengigaflow

    package_dir = os.path.dirname(os.path.abspath(opengigaflow.__file__))
    if package_dir != os.path.join(EVAL_ROOT, "opengigaflow"):
        sys.exit(f"opengigaflow comes from {package_dir}, not from {EVAL_ROOT}: run from eval/ with PYTHONPATH=$PWD")


def benchmark_run_args(benchmark_name, overrides, scenario_offset, benchmark_env=None):
    """rl.py eval up to the worker plan, without a checkpoint: the defaults stand in for the run's settings."""
    from opengigaflow import rl
    from opengigaflow.core import MAX_C_SEED
    from opengigaflow.ocean.evaluation_utils import evaluation_utils

    args = rl.load_config(rl.ENV_NAME, overrides=list(overrides))
    eval_config = args["eval"]
    environment_config, benchmarks = evaluation_utils.load_benchmark_config(
        eval_config["benchmark_config"], [benchmark_name], eval_config["map_dir"], eval_config["num_scenarios"]
    )
    benchmark = benchmarks[0]
    if benchmark_env:
        benchmark = {**benchmark, "env": {**benchmark["env"], **benchmark_env}}
    run_args = evaluation_utils.build_benchmark_args(args, benchmark, environment_config, overrides)
    if scenario_offset:
        shard_seed = (run_args["train"]["seed"] + scenario_offset) % (MAX_C_SEED + 1)
        run_args["train"]["seed"] = shard_seed
        run_args["vec"]["seed"] = shard_seed
    return run_args


def portable(text):
    """A path under this checkout's eval/ folder as ${EVAL_ROOT}/...: the goldens hold no machine's absolute path
    (the reference resolves env.map_dir to an absolute path; tests/env/eval_trace_golden.hpp puts the reading
    checkout's eval/ back)."""
    return "${EVAL_ROOT}" + text[len(EVAL_ROOT):] if text == EVAL_ROOT or text.startswith(EVAL_ROOT + "/") else text


def summary_lines(step, index, summary):
    lines = [f"episode step {step} index {index}"]
    for key, value in summary.items():
        if isinstance(value, str):
            lines.append(f"  {key} str {portable(value)}")
        elif isinstance(value, int):
            lines.append(f"  {key} int {value}")
        else:
            lines.append(f"  {key} float {hex_double(value)}")
    return lines


def export_trace_case(name, case):
    import numpy as np

    import opengigaflow.vector
    from opengigaflow.ocean.drive.drive import Drive
    from opengigaflow.ocean.evaluation_utils import evaluation_utils

    scenario_offset = case["scenario_offset"]
    run_args = benchmark_run_args(case["benchmark"], case["overrides"], scenario_offset, case.get("benchmark_env"))
    num_scenarios = run_args["num_scenarios"]
    num_workers = min(run_args["vec"]["num_envs"], num_scenarios)
    scenario_length = run_args["env"]["scenario_length"]
    worker_env_kwargs, total_steps = evaluation_utils._plan_benchmark_eval_workers(
        run_args, num_scenarios, num_workers, scenario_length, capture_replay=False, scenario_offset=scenario_offset
    )
    case_seed = zlib.crc32(name.encode())
    lines = [f"# reference eval trace: tools/export_eval_goldens.py trace, case {name}", f"case {name}",
             f"benchmark {case['benchmark']}", "overrides " + " ".join(case["overrides"]),
             "benchmark_env " + " ".join(f"{key}={value}" for key, value in case.get("benchmark_env", {}).items()),
             f"scenario_offset {scenario_offset}", f"num_scenarios {num_scenarios}",
             f"train_seed {run_args['train']['seed']}", f"vec_seed {run_args['vec']['seed']}",
             f"workers {num_workers}", f"total_steps {total_steps}", f"action_seed {case_seed}"]
    # the env kwargs every worker gets, apart from its window (the C++ side builds them from the benchmark file)
    shared_kwargs = {key: value for key, value in worker_env_kwargs[0].items() if key not in PLANNED_KEYS}
    for kwargs in worker_env_kwargs[1:]:
        assert {key: value for key, value in kwargs.items() if key not in PLANNED_KEYS} == shared_kwargs
    for key in sorted(shared_kwargs):
        kind, text = yaml_value_text(shared_kwargs[key])
        lines.append(f"env {key} {kind} {portable(text) if kind == 'str' else text}")
    for worker, kwargs in enumerate(worker_env_kwargs):
        lines.append(f"window {worker} {kwargs['starting_map']} {kwargs['num_eval_scenarios']}")

    vecenv = opengigaflow.vector.make(
        [Drive] * num_workers,
        env_args=[[]] * num_workers,
        env_kwargs=worker_env_kwargs,
        backend="Multiprocessing",
        num_envs=num_workers,
        num_workers=num_workers,
        batch_size=num_workers,
        seed=run_args["vec"]["seed"],
    )
    episode_summaries = []
    try:
        agents_per_batch = vecenv.agents_per_batch
        lines.append(f"agents_per_batch {agents_per_batch}")
        obs, _ = vecenv.reset(run_args["train"]["seed"])
        lines.append(f"reset obs {crc(obs):08x}")
        for step in range(total_steps):
            actions = trace_actions(case_seed, step, 0, agents_per_batch)
            obs, rewards, terminals, truncations, infos = vecenv.step(actions)
            lines.append(f"step {step} obs {crc(obs):08x} rew {crc(rewards):08x} term {crc(terminals):08x} "
                         f"trunc {crc(truncations):08x}")
            # as _run_eval_rollout reads them: the step's info list holds the workers' episodes in worker order
            index = 0
            for worker_info in infos:
                items = worker_info if isinstance(worker_info, list) else [worker_info]
                for item in items:
                    if not isinstance(item, dict) or item.get("summary_type") != "evaluation_episode":
                        continue
                    item.pop("replay_environment_bundle", None)
                    item["agents_per_batch"] = agents_per_batch
                    lines += summary_lines(step, index, item)
                    episode_summaries.append(item)
                    index += 1
            if len(episode_summaries) >= num_scenarios:
                break
    finally:
        vecenv.close()
    assert len(episode_summaries) == num_scenarios, (len(episode_summaries), num_scenarios)
    lines.append("end")
    write_text(f"trace_{name}.txt", "\n".join(lines) + "\n")

    report_dir = os.path.join(GOLDEN_DIR, f"report_{name}")
    os.makedirs(report_dir, exist_ok=True)
    evaluation_utils._write_eval_reports(episode_summaries, report_dir, num_scenarios)
    for file_name in ("episode_metrics.csv", "evaluation_summary.json"):
        os.replace(os.path.join(report_dir, file_name), os.path.join(GOLDEN_DIR, f"{name}_{file_name}"))
        print(f"wrote {os.path.join(GOLDEN_DIR, f'{name}_{file_name}')}")
    os.rmdir(report_dir)


def export_actions():
    """sample_logits with action_selection mean and mode, as _run_eval_rollout calls it: under bf16 autocast, on the
    logits of a float32 head (float32) and of a bf16 head (bfloat16), eager and through torch.compile as the eval
    does by default. 15,360 rows (the production eval batch: 60 workers of 256 agents) so that compiled code takes
    its production path; the file keeps the first GOLDEN_ACTION_ROWS rows (every kind of special row repeats among
    them) and records in its metadata how many values of all rows differ between eager and compiled."""
    import numpy as np
    import torch

    from convert_checkpoint import write_safetensors

    import opengigaflow.pytorch
    from opengigaflow.ocean import torch as drive_torch
    from opengigaflow.ocean.drive.drive import Drive

    run_args = benchmark_run_args("selfplay_fast", [], 0)
    env = Drive(**run_args["env"], config_only=True)
    policy = drive_torch.Drive(env, **run_args["policy"]).cuda().eval()

    rows = 15360
    generator = np.random.default_rng(20261123)
    # spread of real policies: mostly peaked, some flat, a few with exact ties and very large magnitudes
    scales = np.array([0.3, 1.0, 3.0, 10.0, 30.0], dtype=np.float32)
    logits = generator.standard_normal((rows, 12)).astype(np.float32) * scales[np.arange(rows) % len(scales), None]
    logits[7::97] = 0.0                                  # all classes equal
    logits[11::101, 3] = logits[11::101, 5] = 25.0       # two equal maxima
    logits[13::103] *= 1000.0                            # magnitudes far outside a policy's
    tensors = {"logits_f32": logits}
    device_logits = {"f32": torch.from_numpy(logits).cuda(), "bf16": torch.from_numpy(logits).cuda().bfloat16()}
    tensors["logits_bf16_bits"] = device_logits["bf16"].view(torch.int16).cpu().numpy()  # bf16 bit patterns

    def select(logits_tensor, selection):
        with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            action, _, entropy, continuous = sample_function(
                logits_tensor, action_selection=selection, env_continuous=True, policy=policy
            )
        return continuous.float().cpu().numpy(), action.float().cpu().numpy(), entropy.float().cpu().numpy()

    for compiled in (False, True):
        sample_function = opengigaflow.pytorch.sample_logits
        if compiled:
            torch._dynamo.reset()
            sample_function = torch.compile(opengigaflow.pytorch.sample_logits, mode="default", fullgraph=False)
        kind = "compiled" if compiled else "eager"
        for head in ("f32", "bf16"):
            for selection in ("mean", "mode"):
                actions, classes, entropy = select(device_logits[head], selection)
                tensors[f"{selection}_{head}_{kind}"] = actions
                if selection == "mean":
                    # the replay capture's raw_action (the argmax class) and entropy (eval_replay.py capture_frame)
                    tensors[f"class_{head}_{kind}"] = classes
                    tensors[f"entropy_{head}_{kind}"] = entropy
    # capture_frame's policy_probs: torch.softmax of the logits outside the autocast, in the logits' dtype
    with torch.no_grad():
        for head in ("f32", "bf16"):
            tensors[f"probs_{head}"] = torch.softmax(device_logits[head], dim=-1).float().cpu().numpy()
    for head in ("f32", "bf16"):
        for selection in ("mean", "mode"):
            eager = tensors[f"{selection}_{head}_eager"]
            compiled = tensors[f"{selection}_{head}_compiled"]
            print(f"{selection} {head}: eager and compiled differ in {int((eager != compiled).sum())} of "
                  f"{eager.size} values")
    metadata = {"torch": torch.__version__, "gpu": torch.cuda.get_device_name(), "rows_computed": str(rows)}
    for head in ("f32", "bf16"):
        for selection in ("mean", "mode"):
            differing = tensors[f"{selection}_{head}_eager"] != tensors[f"{selection}_{head}_compiled"]
            metadata[f"eager_compiled_differ_{selection}_{head}"] = str(int(differing.sum()))
    tensors["action_table_physical"] = policy.action_table_physical.cpu().numpy()
    kept = {name: (array if name == "action_table_physical" else array[:GOLDEN_ACTION_ROWS])
            for name, array in tensors.items()}
    os.makedirs(GOLDEN_DIR, exist_ok=True)
    path = os.path.join(GOLDEN_DIR, "eval_actions.safetensors")
    write_safetensors(path, [(name, torch.from_numpy(np.ascontiguousarray(array))) for name, array in kept.items()],
                      metadata)
    print(f"wrote {path} ({os.path.getsize(path)} bytes)")


def number_value(seed, index):
    """Reproducible test value, exact in Python and C++: a 53-bit fraction scaled by a power of two, then rounded to
    float32 (as the episode logs are) when seed is odd."""
    import numpy as np
    from export_sim_goldens import splitmix64

    bits = splitmix64((seed * 1000003 + index) & 0xFFFFFFFFFFFFFFFF)
    value = ((bits >> 11) / 2.0**53 - 0.5) * 2.0 ** ((bits & 63) - 32)
    return float(np.float32(value)) if seed % 2 else value


def export_numbers():
    import numpy as np

    lines = ["# tools/export_eval_goldens.py numbers: repr <hex double> <text>, sum <seed> <count> <hex double>"]
    chosen = [0.0, -0.0, 1.0, -1.0, 0.1, 0.5, 1e-05, 0.0001, 0.001, 1e15, 1e16, 1e17, 123456789.0, 1.5e300,
              5e-324, 2.2250738585072014e-308, 1e22, 1e-07, 100.0, 1234567890123456.0, 12345678901234567.0,
              float(np.float32(0.3)), float(np.float32(0.1)), 9.999999999999999e-05, 0.00010000000000000002,
              float("inf"), float("-inf"), float("nan"), 3.0e-5, 65504.0, 4499.837828904297, 399985584.79149306]
    chosen += [number_value(seed, index) for seed in (1, 2) for index in range(200)]
    for value in chosen:
        lines.append(f"repr {hex_double(value)} {value!r}")
    for seed in (3, 4):
        for count in (0, 1, 7, 8, 9, 15, 16, 17, 127, 128, 129, 136, 1000, 8191, 8192, 8193, 80000):
            values = [number_value(seed, index) for index in range(count)]
            lines.append(f"sum {seed} {count} {hex_double(float(np.sum(values)))}")
    write_text("numbers.txt", "\n".join(lines) + "\n")


def replay_policy_values(step, row):
    """Scripted policy outputs of the replay golden (exact in Python and C++): class, value, entropy."""
    from export_sim_goldens import splitmix64

    bits = splitmix64(((step << 20) ^ row ^ 0x5EED) & 0xFFFFFFFFFFFFFFFF)
    return float((bits >> 32) % 12), ((bits >> 11) & 0xFFFF) / 65536.0 - 0.5, ((bits >> 40) & 0xFFF) / 1024.0


def export_replay():
    import numpy as np
    import torch

    import opengigaflow.viz as viz
    import opengigaflow.vector
    from opengigaflow.ocean.drive.drive import Drive
    from opengigaflow.ocean.evaluation_utils import eval_replay, evaluation_utils

    trace_name = "selfplay_small"
    case = TRACE_CASES[trace_name]
    run_args = benchmark_run_args(case["benchmark"], case["overrides"], 0)
    run_args["eval"]["capture_observations"] = True
    # the first two episodes of the trace (rl.py takes them from the CSV: map name and seed)
    lines = open(os.path.join(GOLDEN_DIR, f"trace_{trace_name}.txt")).read().splitlines()
    pairs = []
    for index, line in enumerate(lines):
        if line.startswith("episode ") and len(pairs) < 2:
            fields = {}
            for field_line in lines[index + 1:]:
                if not field_line.startswith("  "):
                    break
                key, kind, value = field_line.split(None, 2)
                fields[key] = value
            pairs.append((fields["map_name"], int(fields["seed"])))
    map_indices = evaluation_utils._resolve_map_indices(run_args["env"]["map_dir"], [name for name, _ in pairs])
    map_seed_pairs = list(zip(map_indices, [seed for _, seed in pairs]))
    failure_args = dict(run_args)
    failure_args["env"] = dict(run_args["env"], num_agents=run_args["env"]["max_agents_per_env"])
    num_workers = min(run_args["vec"]["num_envs"], len(map_seed_pairs))
    scenario_length = failure_args["env"]["scenario_length"]
    worker_env_kwargs, total_steps = evaluation_utils._plan_failure_replay_workers(
        failure_args, map_seed_pairs, num_workers, scenario_length
    )
    replay_dir = os.path.join(GOLDEN_DIR, "replay_tmp")
    os.makedirs(replay_dir, exist_ok=True)
    out = [f"# reference failure re-run with replay capture: tools/export_eval_goldens.py replay ({trace_name})",
           f"trace {trace_name}", f"workers {num_workers}", f"total_steps {total_steps}",
           f"train_seed {failure_args['train']['seed']}", f"vec_seed {failure_args['vec']['seed']}"]
    for map_index, seed in map_seed_pairs:
        out.append(f"pair {map_index} {seed}")
    vecenv = opengigaflow.vector.make([Drive] * num_workers, env_args=[[]] * num_workers, env_kwargs=worker_env_kwargs,
                                      backend="Multiprocessing", num_envs=num_workers, num_workers=num_workers,
                                      batch_size=num_workers, seed=failure_args["vec"]["seed"])
    summaries = []
    try:
        agents_per_batch = vecenv.agents_per_batch
        capture = eval_replay.EvalReplayCapture(failure_args, object(), replay_dir, True, num_workers,
                                                agents_per_batch, scenario_length, 0)
        obs, _ = vecenv.reset(failure_args["train"]["seed"])
        for step in range(total_steps):
            actions = trace_actions(zlib.crc32(b"replay"), step, 0, agents_per_batch)
            policy = [replay_policy_values(step, row) for row in range(agents_per_batch)]
            raw_action = np.asarray([value[0] for value in policy], dtype=np.float32)
            value = torch.tensor([value[1] for value in policy], dtype=torch.float32)
            entropy = torch.tensor([value[2] for value in policy], dtype=torch.float32)
            logits = torch.zeros((agents_per_batch, 12), dtype=torch.float32)
            capture.capture_frame(obs, None, raw_action, actions, logits, value, None, entropy)
            obs, _, _, _, infos = vecenv.step(actions)
            for worker_info in infos:
                for item in worker_info if isinstance(worker_info, list) else [worker_info]:
                    if not isinstance(item, dict) or item.get("summary_type") != "evaluation_episode":
                        continue
                    capture.queue_replay(item, len(summaries))
                    item["agents_per_batch"] = agents_per_batch
                    summaries.append(item)
            if capture.pending_count:
                capture.write_pending()
            if len(summaries) >= len(map_seed_pairs):
                break
    finally:
        vecenv.close()
    for episode_index, summary in enumerate(summaries):
        out += summary_lines(-1, episode_index, {k: v for k, v in summary.items() if k != "replay_path"})
        replay_path = summary["replay_path"]
        out.append(f"replay_file {os.path.basename(replay_path)}")
        compressed = open(replay_path, "rb").read()
        raw = zlib.decompress(compressed)
        header_length = struct.unpack("<I", raw[:4])[0]
        header = raw[4:4 + header_length].decode("utf-8")
        data_start = 4 + header_length + ((-(4 + header_length)) % 4)
        out.append(f"replay_data {len(raw) - data_start}")  # the bytes after the header (whose length has the path)
        out.append("replay_header " + header.replace(f'"{EVAL_ROOT}/', '"${EVAL_ROOT}/'))
        for name, meta in json.loads(header)["chunks"].items():
            chunk = raw[data_start + meta["offset"]:data_start + meta["offset"] + meta["nbytes"]]
            out.append(f"replay_chunk {name} {meta['nbytes']} {zlib.crc32(chunk):08x}")
        os.remove(replay_path)
    os.rmdir(replay_dir)
    out.append("end")
    write_text("replay_rerun.txt", "\n".join(out) + "\n")

    # the page around a payload of four bytes, and a gallery over three pages
    tiny = os.path.join(GOLDEN_DIR, "replay_tiny.replay.zlib")
    open(tiny, "wb").write(b"\x01\x02\x03\x04")
    viz.render_interactive_replay_zlib(tiny, os.path.join(GOLDEN_DIR, "replay_page_tiny.html"))
    os.remove(tiny)
    print(f"wrote {os.path.join(GOLDEN_DIR, 'replay_page_tiny.html')}")
    gallery = os.path.join(GOLDEN_DIR, "replay_gallery")
    os.makedirs(gallery, exist_ok=True)
    pages = ["opendrive__Town01__seed_7__episode_000000.html", "opendrive__Town02__seed_8__episode_000001.html",
             "opendrive__Town03__seed_9__episode_000002.html"]
    for page in pages:
        open(os.path.join(gallery, page), "w").write("page")
    metrics = {pages[0]: {"collision_rate": 0.02, "offroad_rate": 0.0, "score": 0.5},
               pages[1]: {"offroad_rate": 0.04, "at_fault_collision_rate": 0.0},
               pages[2]: {"red_light_violation_rate": 0.1, "collision_rate": 0.02, "at_fault_collision_rate": 0.02}}
    viz.build_gallery_index(gallery, file_metrics=metrics)
    for page in pages:
        os.remove(os.path.join(gallery, page))
    print(f"wrote {os.path.join(gallery, 'index.html')}")


def trace_summaries(name):
    """The episode dicts of a trace golden (summary_lines read back), in order."""
    summaries = []
    with open(os.path.join(GOLDEN_DIR, f"trace_{name}.txt")) as trace:
        current = None
        for line in trace:
            if line.startswith("episode "):
                current = {}
                summaries.append(current)
                continue
            if not line.startswith("  ") or current is None:
                current = None
                continue
            key, kind, value = line.strip().split(" ", 2)
            current[key] = value if kind == "str" else int(value) if kind == "int" else float.fromhex(value)
    return summaries


def reference_file(path):
    """<path> at the commit of eval/REFERENCE_COMMIT, from the reference checkout's git objects (read-only:
    GIT_OPTIONAL_LOCKS=0, as for every git call there)."""
    import subprocess

    with open(os.path.join(EVAL_ROOT, "REFERENCE_COMMIT")) as inventory:
        commit = next(line.split()[1] for line in inventory if line.startswith("commit "))
    return subprocess.run(["git", "-C", REFERENCE_ROOT, "show", f"{commit}:{path}"], check=True, capture_output=True,
                          env=dict(os.environ, GIT_OPTIONAL_LOCKS="0")).stdout


def export_tidy():
    import shutil
    import tempfile

    import pandas as pd

    from opengigaflow.ocean.evaluation_utils import evaluation_utils

    work = tempfile.mkdtemp(prefix="spc_tidy_")
    # the reference's tidy step was removed from eval/ with the Python self-play job (2026-11-23): its file of the
    # reference commit, next to nothing else; tidy_alpasim_run, which it imports, is still in eval/scripts/eval
    tidy_dir = os.path.join(work, "reference", "scripts", "eval")
    os.makedirs(tidy_dir)
    with open(os.path.join(tidy_dir, "tidy_selfplay_eval.py"), "wb") as out:
        out.write(reference_file("scripts/eval/tidy_selfplay_eval.py"))
    sys.path.insert(0, os.path.join(EVAL_ROOT, "scripts", "eval"))
    sys.path.insert(0, tidy_dir)
    import tidy_selfplay_eval

    stamp = "20261123-000000"
    aggregate = os.path.join(work, stamp)
    all_summaries = []
    for shard, name in enumerate(("selfplay_small", "selfplay_offset_capped")):
        summaries = trace_summaries(name)
        all_summaries += summaries
        shard_dir = os.path.join(work, f"{stamp}_shard{shard:02d}")
        failures_dir = os.path.join(shard_dir, "failures")
        os.makedirs(failures_dir)
        evaluation_utils._write_eval_reports(summaries, shard_dir, len(summaries))
        open(os.path.join(shard_dir, "resolved_benchmark.yaml"), "w").write(f"shard: {shard}\n")
        selected = evaluation_utils.select_render_rows(os.path.join(shard_dir, "episode_metrics.csv"),
                                                       "all_infractions")
        selected.to_csv(os.path.join(failures_dir, "selected_failures.csv"), index=False)
        print(f"shard{shard:02d}: {len(summaries)} episodes, {len(selected)} selected")
        if selected.empty:
            continue
        reruns = []
        pages_dir = os.path.join(failures_dir, "rendered_replays")
        os.makedirs(pages_dir)
        for episode_id, (_, row) in enumerate(selected.iterrows()):
            original = next(s for s in summaries if os.path.basename(str(s["map_name"])).split(".")[0] == row["map_name"]
                            and s["seed"] == row["seed"])
            rerun = {key: value for key, value in original.items() if key != "agents_per_batch"}
            stem = f"{os.path.splitext(os.path.basename(original['map_name']))[0]}__seed_{original['seed']}__episode_{episode_id:06d}"
            rerun["has_replay"] = 1
            rerun["replay_path"] = f"/results/obs_html/{stem}.html"
            rerun["agents_per_batch"] = original["agents_per_batch"]
            reruns.append(rerun)
            open(os.path.join(pages_dir, f"{stem}.html"), "w").write("page")
        evaluation_utils._write_eval_reports(reruns, failures_dir, len(reruns))
    os.makedirs(aggregate)
    frame = pd.concat([pd.read_csv(os.path.join(work, f"{stamp}_shard{shard:02d}", "episode_metrics.csv"))
                       for shard in range(2)], ignore_index=True)
    evaluation_utils._write_eval_reports(frame.to_dict("records"), aggregate, len(all_summaries))
    saved_argv = sys.argv
    sys.argv = ["tidy_selfplay_eval.py", aggregate]
    try:
        tidy_selfplay_eval.main()
    finally:
        sys.argv = saved_argv
    for source, target in (("details/selected_failures.csv", "tidy_selected_failures.csv"),
                           ("details/failure_episodes.csv", "tidy_failure_episodes.csv")):
        shutil.copyfile(os.path.join(aggregate, source), os.path.join(GOLDEN_DIR, target))
        print(f"wrote {os.path.join(GOLDEN_DIR, target)}")
    gallery = os.path.join(GOLDEN_DIR, "tidy_gallery")
    os.makedirs(gallery, exist_ok=True)
    shutil.copyfile(os.path.join(aggregate, "obs_html", "index.html"), os.path.join(gallery, "index.html"))
    print(f"wrote {os.path.join(gallery, 'index.html')}")
    shutil.rmtree(work)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=["trace", "actions", "numbers", "replay", "tidy", "all"])
    parser.add_argument("--case", action="append", help="trace case name (repeatable); default: all cases")
    args = parser.parse_args()
    if os.path.abspath(os.getcwd()) != EVAL_ROOT:
        sys.exit(f"run from {EVAL_ROOT} (the benchmark file and the maps are relative to it)")
    require_eval_copy()
    if args.what in ("trace", "all"):
        for name in args.case or TRACE_CASES:
            export_trace_case(name, TRACE_CASES[name])
    if args.what in ("actions", "all"):
        export_actions()
    if args.what in ("numbers", "all"):
        export_numbers()
    if args.what in ("replay", "all"):
        export_replay()
    if args.what in ("tidy", "all"):
        export_tidy()


if __name__ == "__main__":
    main()
