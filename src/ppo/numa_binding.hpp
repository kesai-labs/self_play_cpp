// NUMA binding of a rank's process to the CPUs of its GPU's socket, the port of rl.py bind_process_to_gpu_numa_node
// (rl.py:1244-1290). The trainer and the evaluation (spc_eval) call it once per rank, before they start worker
// threads: the threads inherit the process's CPUs.
#pragma once

#include <optional>

namespace spc {

// NUMA node of a CUDA device from sysfs, or nullopt when it is unknown (single-socket machines report -1).
std::optional<int> gpu_numa_node(int device_index);

// Pins this process (and the worker threads it creates later) to the CPUs of the GPU's NUMA node, shared evenly
// with the other ranks whose GPUs sit on the same node. Returns whether the CPUs were bound. SPC_NUMA_BIND=0 turns
// it off.
bool bind_process_to_gpu_numa_node(int device_index, int local_rank_count);

}  // namespace spc
