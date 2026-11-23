#!/usr/bin/env python3
"""Samples CPU and GPU utilisation of the spc_train ranks on this node and reports them per phase.

Run it on a compute node while a training job runs there (the cluster lets a user ssh into a node that runs one of
their jobs):

    python3 tools/sample_utilization.py [--seconds 60] [--interval-ms 100] [--series]

Per rank (one spc_train process per GPU):
  CPU utilisation = CPU time of the process, all threads / (wall time x CPUs the process may run on)
  GPU utilisation = nvidia-smi's utilization.gpu of the rank's GPU: the share of nvidia-smi's own sample period
                    (1/6 s to 1 s, depending on the product) in which a kernel was running
A sample belongs to the data collection phase when the rank's simulator threads are busy (CPU utilisation above
--collect-threshold, default 10 %); otherwise it belongs to the update phase, where only the driver thread runs.

Prints the mean CPU and GPU utilisation of both phases per rank and over all ranks. Reads /proc and nvidia-smi;
writes nothing.
"""
import argparse
import os
import subprocess
import threading
import time


def read_process_cpu_ticks(pid):
    """utime + stime of the whole process (all threads), in clock ticks."""
    with open(f"/proc/{pid}/stat") as stat_file:
        fields = stat_file.read().rsplit(")", 1)[1].split()
    return int(fields[11]) + int(fields[12])  # utime, stime: fields 14 and 15 of the full line


def allowed_cpu_count(pid):
    with open(f"/proc/{pid}/status") as status_file:
        for line in status_file:
            if line.startswith("Cpus_allowed_list:"):
                count = 0
                for part in line.split(":", 1)[1].strip().split(","):
                    low, _, high = part.partition("-")
                    count += int(high or low) - int(low) + 1
                return count
    return os.cpu_count()


def trainer_processes():
    """[(pid, gpu index)] of the spc_train processes of this user, in GPU order."""
    uuid_to_index = {}
    for line in subprocess.run(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
                               capture_output=True, text=True, check=True).stdout.splitlines():
        index, uuid = [part.strip() for part in line.split(",")]
        uuid_to_index[uuid] = int(index)
    processes = []
    for line in subprocess.run(["nvidia-smi", "--query-compute-apps=pid,gpu_uuid", "--format=csv,noheader"],
                               capture_output=True, text=True, check=True).stdout.splitlines():
        pid_text, uuid = [part.strip() for part in line.split(",")]
        try:
            with open(f"/proc/{pid_text}/comm") as comm_file:
                name = comm_file.read().strip()
        except OSError:
            continue  # another user's process
        if name == "spc_train" and os.stat(f"/proc/{pid_text}").st_uid == os.getuid():
            processes.append((int(pid_text), uuid_to_index[uuid]))
    return sorted(processes, key=lambda process: process[1])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seconds", type=float, default=60.0)
    parser.add_argument("--interval-ms", type=int, default=100)
    parser.add_argument("--collect-threshold", type=float, default=10.0,
                        help="CPU utilisation in percent above which a sample counts as data collection")
    parser.add_argument("--series", action="store_true", help="also print the time series of the first rank")
    arguments = parser.parse_args()

    processes = trainer_processes()
    if not processes:
        raise SystemExit("no spc_train process of this user holds a GPU on this node")
    cpu_counts = {pid: allowed_cpu_count(pid) for pid, _ in processes}
    ticks_per_second = os.sysconf("SC_CLK_TCK")

    # nvidia-smi keeps printing one "index, utilisation" line per GPU; a thread keeps the newest value per GPU
    latest_gpu_utilisation = {}
    smi = subprocess.Popen(["nvidia-smi", "--query-gpu=index,utilization.gpu", "--format=csv,noheader,nounits",
                            f"--loop-ms={arguments.interval_ms}"], stdout=subprocess.PIPE, text=True)

    def read_gpu_lines():
        for line in smi.stdout:
            index, _, utilisation = line.partition(",")
            try:
                latest_gpu_utilisation[int(index)] = float(utilisation)
            except ValueError:
                pass

    threading.Thread(target=read_gpu_lines, daemon=True).start()
    while len(latest_gpu_utilisation) < len(processes):
        time.sleep(0.05)

    samples = {pid: [] for pid, _ in processes}  # per rank: (cpu percent, gpu percent)
    previous_time = time.monotonic()
    previous_ticks = {pid: read_process_cpu_ticks(pid) for pid, _ in processes}
    end_time = previous_time + arguments.seconds
    while time.monotonic() < end_time:
        time.sleep(arguments.interval_ms / 1000.0)
        now = time.monotonic()
        for pid, gpu_index in processes:
            try:
                ticks = read_process_cpu_ticks(pid)
            except OSError:
                raise SystemExit(f"process {pid} ended while sampling")
            cpu_seconds = (ticks - previous_ticks[pid]) / ticks_per_second
            cpu_percent = 100.0 * cpu_seconds / ((now - previous_time) * cpu_counts[pid])
            samples[pid].append((cpu_percent, latest_gpu_utilisation[gpu_index]))
            previous_ticks[pid] = ticks
        previous_time = now
    smi.terminate()

    def mean(values):
        return sum(values) / len(values) if values else float("nan")

    print(f"{len(processes)} ranks, {arguments.seconds:.0f} s at {arguments.interval_ms} ms; "
          f"CPUs per rank: {sorted(set(cpu_counts.values()))}")
    print("rank GPU  collection: share  CPU %  GPU %  |  update: CPU %  GPU %")
    totals = {"collect_cpu": [], "collect_gpu": [], "update_cpu": [], "update_gpu": [], "share": []}
    for rank, (pid, gpu_index) in enumerate(processes):
        collect = [sample for sample in samples[pid] if sample[0] > arguments.collect_threshold]
        update = [sample for sample in samples[pid] if sample[0] <= arguments.collect_threshold]
        share = len(collect) / max(len(samples[pid]), 1)
        row = (mean([s[0] for s in collect]), mean([s[1] for s in collect]),
               mean([s[0] for s in update]), mean([s[1] for s in update]))
        print(f"{rank:4d} {gpu_index:3d}  {100 * share:16.1f} {row[0]:6.1f} {row[1]:6.1f}  |  {row[2]:13.1f} {row[3]:6.1f}")
        totals["share"].append(share)
        totals["collect_cpu"].append(row[0])
        totals["collect_gpu"].append(row[1])
        totals["update_cpu"].append(row[2])
        totals["update_gpu"].append(row[3])
    print(f" all      {100 * mean(totals['share']):16.1f} {mean(totals['collect_cpu']):6.1f} "
          f"{mean(totals['collect_gpu']):6.1f}  |  {mean(totals['update_cpu']):13.1f} {mean(totals['update_gpu']):6.1f}")
    if arguments.series:
        pid = processes[0][0]
        print("time series of rank 0 (cpu%/gpu% per sample):")
        print(" ".join(f"{cpu:.0f}/{gpu:.0f}" for cpu, gpu in samples[pid]))


if __name__ == "__main__":
    main()
