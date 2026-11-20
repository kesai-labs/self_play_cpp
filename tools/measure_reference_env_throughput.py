"""Agent steps per second of the reference vector env on the YAML default env config (comparison for
tests/env/env_throughput.cpp). Run from the reference root with its venv, memory-capped (about 6 GB + 0.3 GB/worker):

    cd /home/jaeger/ordnung/internal/PufferDrive && systemd-run --user --scope -p MemoryMax=12G -p MemorySwapMax=0 \
        .venv/bin/python /home/jaeger/ordnung/internal/self_play_cpp/tools/measure_reference_env_throughput.py 16 2000

Arguments: worker count (vec.num_envs), recv count; the driver does nothing but draw random actions, as in the C++
measurement, so this is the simulator plus transport, without a policy.
"""

import sys
import time

import numpy as np
import yaml

import opengigaflow.vector
from opengigaflow.ocean.drive.drive import Drive


def main():
    worker_count = int(sys.argv[1])
    recv_count = int(sys.argv[2])
    with open("opengigaflow/config/opengigaflow.yaml") as config_file:
        env_kwargs = yaml.safe_load(config_file)["env"]
    start = time.time()
    vecenv = opengigaflow.vector.make(Drive, env_kwargs=env_kwargs, backend="Multiprocessing", num_envs=worker_count,
                                      num_workers=worker_count, batch_size=max(worker_count // 2, 1), seed=42,
                                      observation_transport_dtype="float16")
    vecenv.async_reset(1)
    rng = np.random.default_rng(7)
    batch_agents = vecenv.agents_per_batch

    def exchange():
        vecenv.recv()
        vecenv.send(rng.uniform(-1.0, 1.0, (batch_agents, 2)).astype(np.float32))

    for _ in range(2 * 2 * 10):
        exchange()
    print(f"vector env of {worker_count} workers ready after {time.time() - start:.1f} s")
    start = time.time()
    for _ in range(recv_count):
        exchange()
    seconds = time.time() - start
    print(f"reference, {worker_count} workers x {env_kwargs['num_agents']} agents, {recv_count} recvs, random actions: "
          f"{recv_count * batch_agents / seconds:.0f} agent steps/s")
    vecenv.close()


if __name__ == "__main__":
    main()
