#include "ppo/numa_binding.hpp"

#include "env/cpu_topology.hpp"

#include <algorithm>
#include <cuda_runtime.h>
#include <format>
#include <fstream>
#include <iterator>
#include <print>
#include <string>
#include <string_view>

namespace spc {

// NUMA node of a CUDA device from sysfs, or nullopt when it is unknown (single-socket machines report -1).
std::optional<int> gpu_numa_node(int device_index) {
    char pci_bus_id[32] = {};
    if (cudaDeviceGetPCIBusId(pci_bus_id, sizeof pci_bus_id, device_index) != cudaSuccess) return std::nullopt;
    std::string id = pci_bus_id;
    for (char &character : id) {
        if (character >= 'A' && character <= 'F') character = (char) (character - 'A' + 'a');
    }
    std::ifstream file("/sys/bus/pci/devices/" + id + "/numa_node");
    int node = -1;
    if (!(file >> node) || node < 0) return std::nullopt;
    return node;
}

// Pins this process (and the worker threads it creates later) to the CPUs of the GPU's NUMA node, shared evenly
// with the other ranks whose GPUs sit on the same node. Returns whether the CPUs were bound.
bool bind_process_to_gpu_numa_node(int device_index, int local_rank_count) {
    const char *numa_bind = std::getenv("SPC_NUMA_BIND");
    if (numa_bind != nullptr && std::string_view(numa_bind) == "0") return false;
    std::optional<int> numa_node = gpu_numa_node(device_index);
    if (!numa_node) return false;
    std::ifstream cpulist_file(std::format("/sys/devices/system/node/node{}/cpulist", *numa_node));
    std::string cpulist;
    if (!std::getline(cpulist_file, cpulist)) return false;
    std::vector<int> node_cpus = parse_cpulist(cpulist);
    std::vector<int> allowed = current_thread_affinity();
    std::sort(node_cpus.begin(), node_cpus.end());
    std::sort(allowed.begin(), allowed.end());
    std::vector<int> cpus;
    std::set_intersection(node_cpus.begin(), node_cpus.end(), allowed.begin(), allowed.end(), std::back_inserter(cpus));
    if (cpus.empty()) {
        std::println("NUMA bind skipped: GPU {} is on node {} but none of its CPUs are in this process's affinity mask",
                     device_index, *numa_node);
        return false;
    }
    std::vector<int> node_devices;
    for (int device = 0; device < local_rank_count; ++device) {
        if (gpu_numa_node(device) == numa_node) node_devices.push_back(device);
    }
    std::vector<int> share_cpus = cpus;
    if (node_devices.size() > 1) {
        std::vector<CpuCore> node_cores = read_cpu_cores(cpus);
        int share_idx = (int) (std::find(node_devices.begin(), node_devices.end(), device_index) - node_devices.begin());
        share_cpus.clear();
        for (const CpuCore &core : rank_core_share(node_cores, (int) node_devices.size(), share_idx)) {
            share_cpus.insert(share_cpus.end(), core.cpus.begin(), core.cpus.end());
        }
    }
    const std::vector<int> &bound = share_cpus.empty() ? cpus : share_cpus;
    set_current_thread_affinity(bound);
    std::println("GPU {} on NUMA node {}: process and env workers bound to {} CPUs ({} local ranks on this node)",
                 device_index, *numa_node, bound.size(), node_devices.size());
    return !share_cpus.empty();
}

}  // namespace spc
