"""Exports the golden files of milestone M1 (simulator harness) from the Python reference trainer.

Run with the reference venv from the reference root (so `import opengigaflow` and the relative map paths work):

    cd /home/jaeger/ordnung/internal/PufferDrive && \
        .venv/bin/python /home/jaeger/ordnung/internal/self_play_cpp/tools/export_sim_goldens.py all

Writes only into this repo: small text goldens into tests/golden/sim/ (checksums, not raw arrays), optional raw
dumps (--dump-raw) into the gitignored tests/golden_large/sim/. Never writes into the reference checkout.

Subcommands:
    numpy     numpy_rng_vectors.txt: SeedSequence / PCG64 / integers / spawn_child_seeds / derive_rank_seeds vectors
    float16   float16_vectors.txt: torch's float32 -> float16 cast (the worker transport cast) on edge cases
    yaml      env_yaml_defaults.txt: the env: section of opengigaflow.yaml (key order, type, value)
    trace     trace_<case>.txt: per-recv CRC32s of every stream of the reference vector env (see TRACE_CASES)
    all       everything above

--output-dir <dir> writes the text goldens elsewhere (for comparisons); --binding <path.so> replaces
opengigaflow.ocean.drive.binding with another build of binding.c (used to check that
the installed extension matches the reference sources); it forces the fork start method so workers inherit it.
"""

import argparse
import math
import multiprocessing
import os
import struct
import sys
import zlib

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GOLDEN_DIR = os.path.join(REPO_ROOT, "tests", "golden", "sim")
RAW_DIR = os.path.join(REPO_ROOT, "tests", "golden_large", "sim")
YAML_PATH = "opengigaflow/config/opengigaflow.yaml"


def install_binding_override(path):
    import importlib.util

    import opengigaflow.ocean.drive as drive_package

    spec = importlib.util.spec_from_file_location("opengigaflow.ocean.drive.binding", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules["opengigaflow.ocean.drive.binding"] = module
    drive_package.binding = module
    multiprocessing.set_start_method("fork", force=True)


def write_lines(name, lines):
    os.makedirs(GOLDEN_DIR, exist_ok=True)
    path = os.path.join(GOLDEN_DIR, name)
    with open(path, "w") as out:
        out.write("\n".join(lines) + "\n")
    print(f"wrote {path} ({os.path.getsize(path)} bytes)")


def hex_double(value):
    return float(value).hex()


# ---------------------------------------------------------------- numpy


def export_numpy():
    import numpy as np

    from opengigaflow.rl import derive_rank_seeds
    from opengigaflow.vector import spawn_child_seeds

    lines = [
        "# numpy " + np.__version__ + " vectors for src/env/numpy_rng.cpp and src/env/seed_chain.cpp",
        "# <kind> <inputs...> -> <outputs...>, all decimal integers; see tools/export_sim_goldens.py export_numpy",
    ]

    def emit(kind, inputs, outputs):
        lines.append(" ".join([kind, *map(str, inputs), "->", *map(str, outputs)]))

    int_entropies = [0, 1, 2, 42, 12345, 2**31 - 1, 2**32 - 1, 2**32, 2**40 + 3, 2**63 - 1, 2**64 - 1]
    for entropy in int_entropies:
        sequence = np.random.SeedSequence(entropy)
        emit("ss_int_u32", [entropy, 9], sequence.generate_state(9, np.uint32).tolist())
        emit("ss_int_u64", [entropy, 5], sequence.generate_state(5, np.uint64).tolist())
    for entropy_list in ([], [0], [42, 42, 0], [42, 336, 7], [2**40, 5], [1, 2, 3, 4, 5, 6], [2**64 - 1, 0, 2**33]):
        sequence = np.random.SeedSequence(entropy_list)
        emit("ss_list_u32", [len(entropy_list), *entropy_list, 6], sequence.generate_state(6, np.uint32).tolist())
    for entropy in (0, 42, 2**35 + 1):
        for child_count in (1, 4):
            for child_idx in range(child_count):
                parent = np.random.SeedSequence(entropy)
                child = parent.spawn(child_count)[child_idx]
                emit("ss_spawn_u32", [entropy, child_count, child_idx, 4], child.generate_state(4, np.uint32).tolist())
        # a second spawn continues the counter; spawned children spawn again
        parent = np.random.SeedSequence(entropy)
        parent.spawn(3)
        emit("ss_respawn_u32", [entropy, 3, 2, 1, 4], parent.spawn(2)[1].generate_state(4, np.uint32).tolist())
        grandchild = np.random.SeedSequence(entropy).spawn(3)[2].spawn(2)[1]
        emit("ss_grandchild_u32", [entropy, 3, 2, 2, 1, 4], grandchild.generate_state(4, np.uint32).tolist())
    for seed in (0, 1, 42, 7, 2**31 - 1):
        for count in (1, 3, 8):
            emit("spawn_child_seeds", [seed, count], spawn_child_seeds(seed, count))
    for seed in (0, 1, 42, 123456789, 2**31 - 1, 2**62 + 11):
        emit("pcg64_raw", [seed, 6], np.random.default_rng(seed).bit_generator.random_raw(6).tolist())
        generator = np.random.default_rng(seed)
        emit("random_seed_63", [seed, 6], [int(generator.integers(0, 2**63, dtype=np.int64)) for _ in range(6)])
        for low, high in ((0, 2**32 + 1), (-5, 2**40 + 7), (10, 2**62), (-(2**63), 2**63 - 1), (0, 3 * 2**61)):
            generator = np.random.default_rng(seed)
            values = [int(generator.integers(low, high, dtype=np.int64)) for _ in range(5)]
            emit("integers_int64", [seed, low, high, 5], values)
    for vec_seed, train_seed, world_size, rank in ((42, 42, 8, 0), (42, 42, 8, 7), (42, 123, 1, 0), (0, 0, 2, 1),
                                                   (2**31 - 1, 2**32 - 1, 64, 63)):
        torch_seed, env_seed = derive_rank_seeds(vec_seed, train_seed, world_size, rank)
        emit("derive_rank_seeds", [vec_seed, train_seed, world_size, rank], [torch_seed, env_seed])
    write_lines("numpy_rng_vectors.txt", lines)


# ---------------------------------------------------------------- float16


def export_float16():
    import numpy as np
    import torch

    torch.set_num_threads(1)
    values = [0.0, -0.0, 1.0, -1.0, 1.0 / 3.0, 65504.0, 65519.99, 65520.0, 1e6, -1e6, 6.1e-5, 6.0e-8, 5.9e-8,
              2.9802322e-08, 2.98023259e-08, 1e-10, -1e-10, 0.1, 0.2, 0.30000001, float("inf"), float("-inf"),
              1.0009765625, 1.00048828125, 1.000732421875, 1.0014648, 2049.0, 2051.0, 4097.0, -0.5000001]
    rng = np.random.default_rng(1)
    values += rng.normal(0.0, 1.0, 64).tolist() + rng.uniform(-70000.0, 70000.0, 32).tolist()
    values += (rng.normal(0.0, 1.0, 32) * 1e-5).tolist()
    exponents = rng.integers(0, 256, 64, dtype=np.uint32) << 23
    values += np.frombuffer((exponents | rng.integers(0, 2**23, 64, dtype=np.uint32)).tobytes(), np.float32).tolist()
    source = np.array(values, dtype=np.float32)
    # NaNs (quiet, signalling, with payloads, negative) as bit patterns: Python floats would canonicalise them
    nan_bits = np.array([0x7FC00000, 0x7F800001, 0x7FA12345, 0x7FFFFFFF, 0xFFC00000, 0xFF812345, 0x7F802000],
                        dtype=np.uint32)
    source = np.concatenate([source, nan_bits.view(np.float32)])
    # odd length and a strided-free contiguous tensor: torch's vectorized copy kernel, as the worker uses it
    target = torch.empty(source.shape[0], dtype=torch.float16)
    target.copy_(torch.from_numpy(source))
    source_bits = source.view(np.uint32).tolist()
    target_bits = target.view(torch.int16).numpy().view(np.uint16).tolist()
    lines = [f"# torch {torch.__version__} float32 -> float16 copy_ (vector.py:260); <float32 bits> <float16 bits>"]
    lines += [f"{f32:08x} {f16:04x}" for f32, f16 in zip(source_bits, target_bits)]
    write_lines("float16_vectors.txt", lines)


# ---------------------------------------------------------------- yaml


def yaml_value_text(value):
    if value is None:
        return "null", "null"
    if isinstance(value, bool):
        return "bool", "true" if value else "false"
    if isinstance(value, int):
        return "int", str(value)
    if isinstance(value, float):
        return "float", hex_double(value)
    if isinstance(value, str):
        return "str", value
    raise TypeError(f"unsupported YAML value {value!r}")


def export_yaml():
    import yaml

    with open(YAML_PATH) as yaml_file:
        env = yaml.safe_load(yaml_file)["env"]
    lines = ["# env: section of " + YAML_PATH + " in file order: <key> <type> <value>; floats as C99 hex"]
    for key, value in env.items():
        kind, text = yaml_value_text(value)
        lines.append(f"{key} {kind} {text}")
    write_lines("env_yaml_defaults.txt", lines)


# ---------------------------------------------------------------- trace

# Each case runs the reference vector env the way rl.load_env creates it (opengigaflow.vector.make with the
# Multiprocessing backend) and drives it the way PPOTrainer.evaluate does: recv, then send actions for that batch.
# env: overrides of the YAML env section. events: ("reset", seed or None) = async_reset, ("steps", count) = that many
# recv + send pairs. Actions come from trace_action() so the C++ test regenerates them exactly.
TRACE_CARLA8 = {"map_dir": "opengigaflow/resources/carla", "num_maps": 8}
TRACE_SMALL = {"num_agents": 48, "scenario_length": 40, "init_step_min_horizon": 20}
TRACE_CASES = {
    "carla8_float32": dict(
        env={**TRACE_CARLA8, **TRACE_SMALL},
        vec=dict(num_envs=4, batch_size=2, seed=42, transport=None, pin_workers=False),
        events=[("reset", 42), ("steps", 90), ("reset", 7), ("steps", 90)],
        labels="cpu",
    ),
    "carla8_float16_pinned": dict(
        env={**TRACE_CARLA8, **TRACE_SMALL},
        vec=dict(num_envs=4, batch_size=2, seed=5, transport="float16", pin_workers=True),
        events=[("reset", 11), ("steps", 100), ("reset", None), ("steps", 60)],
        labels="cpu",
    ),
    "carla8_one_worker": dict(
        env={**TRACE_CARLA8, **TRACE_SMALL, "num_agents": 64},
        vec=dict(num_envs=1, batch_size=1, seed=3, transport="float16", pin_workers=False),
        events=[("reset", 3), ("steps", 100)],
        labels="cpu",
    ),
    "carla8_six_workers": dict(
        env={**TRACE_CARLA8, **TRACE_SMALL, "num_agents": 16, "max_agents_per_env": 8},
        vec=dict(num_envs=6, batch_size=2, seed=99, transport=None, pin_workers=False),
        events=[("reset", 1), ("steps", 150), ("reset", 2), ("steps", 120)],
        labels="cpu",
    ),
    "carla8_resample": dict(
        env={**TRACE_CARLA8, **TRACE_SMALL, "resample_frequency": 25, "preload_map_cache": False},
        vec=dict(num_envs=3, batch_size=1, seed=17, transport="float16", pin_workers=False),
        events=[("reset", 17), ("steps", 200)],
        labels="cpu",
    ),
    "default_maps128": dict(
        env={"num_agents": 96, "scenario_length": 50},
        vec=dict(num_envs=4, batch_size=2, seed=42, transport="float16", pin_workers=True),
        events=[("reset", 42), ("steps", 120), ("reset", 43), ("steps", 40)],
        labels="slow",
    ),
    # The YAML default config untouched, so a training worker as the full runs have it: 1,024 agents in
    # sub-environments of up to 150, scenarios of 1,200 steps that the simulator restarts itself (the first one of
    # every sub-environment is cut to a random length, env.init_step_min_horizon). 1,350 steps take every
    # sub-environment through the end of its first scenario and the early ones through the end of a full one.
    "default_scenario_end": dict(
        env={},
        vec=dict(num_envs=1, batch_size=1, seed=42, transport="float16", pin_workers=False),
        events=[("reset", 42), ("steps", 1350)],
        labels="slow",
    ),
}


def splitmix64(value):
    value = (value + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return value ^ (value >> 31)


def trace_action(case_seed, recv_index, row, component):
    """One scripted action value; every operation is exact in float32 and float64, so C++ reproduces it bit for bit.

    longitudinal (component 0): 3 k / 2^23 - 0.5 for a 22-bit k, in [-0.5, 1): mostly forward, so agents drive;
    lateral (component 1): k / 2^23 - 1 for a 24-bit k, in [-1, 1).
    """
    key = ((case_seed << 40) ^ (recv_index << 20) ^ (row << 1) ^ component) & 0xFFFFFFFFFFFFFFFF
    bits = splitmix64(key)
    if component == 0:
        return (3 * (bits >> 42)) / 2**23 - 0.5
    return (bits >> 40) / 2**23 - 1.0


def trace_actions(case_seed, recv_index, first_row, row_count):
    import numpy as np

    actions = np.empty((row_count, 2), dtype=np.float32)
    for row in range(row_count):
        for component in range(2):
            actions[row, component] = trace_action(case_seed, recv_index, first_row + row, component)
    return actions


def crc(array):
    import numpy as np

    return zlib.crc32(np.ascontiguousarray(array).tobytes())


def info_crc(infos):
    payload = bytearray()
    for info in infos:
        for key, value in info.items():
            payload += key.encode() + b"\0" + struct.pack("<d", float(value))
    return zlib.crc32(bytes(payload))


def load_env_args(env_overrides):
    import yaml

    with open(YAML_PATH) as yaml_file:
        config = yaml.safe_load(yaml_file)
    env = dict(config["env"])
    env.update(env_overrides)
    return env


def export_trace_case(name, case, dump_raw):
    import numpy as np

    import opengigaflow.utils
    import opengigaflow.vector
    from opengigaflow.ocean.drive.drive import Drive

    env_kwargs = load_env_args(case["env"])
    vec = case["vec"]
    vec_kwargs = dict(backend="Multiprocessing", num_envs=vec["num_envs"], num_workers=vec["num_envs"],
                      batch_size=vec["batch_size"], seed=vec["seed"], pin_workers=vec["pin_workers"])
    if vec["transport"]:
        vec_kwargs["observation_transport_dtype"] = vec["transport"]
    case_seed = zlib.crc32(name.encode())
    vecenv = opengigaflow.vector.make(Drive, env_kwargs=env_kwargs, **vec_kwargs)
    lines = [f"# reference trace: tools/export_sim_goldens.py trace, case {name}",
             f"case {name}", f"labels {case['labels']}"]
    for key in case["env"]:
        kind, text = yaml_value_text(env_kwargs[key])
        lines.append(f"env {key} {kind} {text}")
    lines.append(f"vec workers {vec['num_envs']} batch {vec['batch_size']} seed {vec['seed']} "
                 f"transport {vec['transport'] or 'float32'} pin {int(vec['pin_workers'])}")
    lines.append(f"action_seed {case_seed}")
    if vec["pin_workers"]:
        for worker, (cpu, share) in enumerate(zip(vecenv.worker_cpus, vecenv.worker_cache_shares)):
            lines.append(f"worker {worker} cpu {cpu} share {hex_double(share[0])} {hex_double(share[1])}")
        lines.append("driver_cpus " + " ".join(map(str, sorted(vecenv.driver_cpus or []))))
        lines.append("affinity " + " ".join(map(str, sorted(os.sched_getaffinity(0)))))
    raw = {}
    metric_sums = {}
    recv_index = 0
    try:
        for event, argument in case["events"]:
            if event == "reset":
                vecenv.async_reset(argument)
                lines.append(f"reset {'none' if argument is None else argument}")
                continue
            for _ in range(argument):
                obs, rewards, terminals, truncations, infos, agent_ids, masks = vecenv.recv()
                first_row = int(agent_ids[0])
                for info in infos:
                    weight = float(info.get(opengigaflow.utils.EPISODE_COUNT_KEY, 1.0))
                    for key, value in opengigaflow.unroll_nested_dict(info):
                        opengigaflow.utils.accumulate_environment_metric(metric_sums, key, value, weight)
                lines.append(
                    f"recv {recv_index} rows {first_row} {len(agent_ids)} obs {crc(obs):08x} rew {crc(rewards):08x} "
                    f"term {crc(terminals):08x} trunc {crc(truncations):08x} mask {crc(masks):08x} "
                    f"infos {len(infos)} {info_crc(infos):08x}")
                if dump_raw:
                    raw[f"obs_{recv_index}"] = np.array(obs)
                    for stream, array in (("rew", rewards), ("term", terminals), ("trunc", truncations),
                                          ("mask", masks)):
                        raw[f"{stream}_{recv_index}"] = np.array(array)
                actions = trace_actions(case_seed, recv_index, first_row, len(agent_ids))
                vecenv.send(actions)
                recv_index += 1
    finally:
        vecenv.close()
    for key, value in opengigaflow.utils.finalize_environment_metrics(metric_sums).items():
        lines.append(f"metric {key} {hex_double(value)}")
    lines.append("end")
    write_lines(f"trace_{name}.txt", lines)
    if dump_raw:
        os.makedirs(RAW_DIR, exist_ok=True)
        path = os.path.join(RAW_DIR, f"trace_{name}.npz")
        np.savez_compressed(path, **raw)
        print(f"wrote {path}")


def export_trace(case_names, dump_raw):
    for name in case_names or TRACE_CASES:
        export_trace_case(name, TRACE_CASES[name], dump_raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=["numpy", "float16", "yaml", "trace", "all"])
    parser.add_argument("--case", action="append", help="trace case name (repeatable); default: all cases")
    parser.add_argument("--dump-raw", action="store_true", help="also write raw arrays to tests/golden_large/sim/")
    parser.add_argument("--binding", help="path of another binding .so build to use instead of the installed one")
    parser.add_argument("--output-dir", help="write the text goldens here instead of tests/golden/sim/")
    args = parser.parse_args()
    if args.output_dir:
        global GOLDEN_DIR
        GOLDEN_DIR = os.path.abspath(args.output_dir)
    if not os.path.isfile(YAML_PATH):
        sys.exit("run from the reference root (the directory that holds opengigaflow/)")
    if args.binding:
        install_binding_override(args.binding)
    if args.what in ("numpy", "all"):
        export_numpy()
    if args.what in ("float16", "all"):
        export_float16()
    if args.what in ("yaml", "all"):
        export_yaml()
    if args.what in ("trace", "all"):
        export_trace(args.case, args.dump_raw)


if __name__ == "__main__":
    main()
