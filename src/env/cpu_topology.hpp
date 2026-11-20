// CPU topology and worker pinning, ported from the reference:
//   read_cpu_cores, plan_worker_cpus, cache_domain_shares   vector.py:163-204
//   the pin_workers block of Multiprocessing.__init__        vector.py:355-363 (plan_worker_pinning)
//   parse_cpulist, rank_core_share                           rl.py:1223-1258 (NUMA binding of ranks, used later)
// All functions are pure except read_cpu_cores (sysfs) and the affinity helpers (syscalls on the calling thread).
#pragma once

#include "env/env_config.hpp"

#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace spc {

// One physical core: its L3 cache domain key (the sysfs shared_cpu_list text, "" when unknown) and its hardware
// threads in CPU order.
struct CpuCore {
    std::string cache_domain;
    std::vector<int> cpus;
};

// Physical cores among cpus, in CPU order (a core appears where its first listed CPU does). sysfs_cpu_root is
// /sys/devices/system/cpu outside tests.
std::vector<CpuCore> read_cpu_cores(std::span<const int> cpus,
                                    const std::string &sysfs_cpu_root = "/sys/devices/system/cpu");

// One hardware thread per worker, siblings last, cores round-robin over cache domains (domains in first-seen
// order); wraps around when there are more workers than hardware threads.
std::vector<int> plan_worker_cpus(std::span<const CpuCore> cores, int worker_count);

// Per worker, the [start, end) fraction of a resource its cache domain owns, in proportion to the domain's workers.
std::vector<CacheDomainShare> cache_domain_shares(std::span<const std::string> worker_cache_domains);

struct WorkerPinningPlan {
    std::vector<int> worker_cpus;                 // [worker_count]
    std::vector<int> driver_cpus;                 // the core kept free for the driver thread; empty with one core
    std::vector<CacheDomainShare> worker_shares;  // [worker_count], from the workers' cache domains
};
// vector.py:355-363: the last core goes to the driver when there is more than one, the rest to the workers.
WorkerPinningPlan plan_worker_pinning(std::vector<CpuCore> cores, int worker_count);

// sysfs cpulist ("0-119,256-375") to sorted, distinct CPU ids. Malformed text fails a check.
std::vector<int> parse_cpulist(std::string_view cpulist);
// Contiguous slice of a NUMA node's cores for one of share_count ranks on that node.
std::vector<CpuCore> rank_core_share(std::span<const CpuCore> cores, int share_count, int share_idx);

// CPUs the calling thread may run on (os.sched_getaffinity(0)), sorted.
std::vector<int> current_thread_affinity();
// Restricts the calling thread to cpus (os.sched_setaffinity(0, cpus)); fails a check on error.
void set_current_thread_affinity(std::span<const int> cpus);

}  // namespace spc
