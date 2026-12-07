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

// Where the workers go that are left after the last whole pass over the hardware threads, when there are more
// workers than hardware threads (128 workers on a rank's 60: two passes and 8 workers).
enum class WorkerSpread {
    // vector.py: they take the first hardware threads of the plan's order again. That order interleaves the cache
    // domains core by core, so a small piece of a domain gets as many of them as a whole domain. A rank's CPUs are a
    // contiguous slice of its NUMA node (rank_core_share) and rarely end on a domain boundary: on the cluster's nodes
    // (15 domains of 8 cores per NUMA node, 4 ranks of 30 cores) the second rank has 2 + 8 + 8 + 8 + 4 cores, and its
    // 2-core piece carries 10 of the 128 workers, 2.5 per hardware thread where the other pieces carry 2.1.
    reference,
    // Not in the reference (runtime.even_worker_spread). One after the other they go to the cache domain that then
    // has the fewest workers per hardware thread (the first-seen domain among equals), onto that domain's hardware
    // threads in the plan's order. The whole passes are the reference's, and so is every plan with at most as many
    // workers as hardware threads.
    even,
};

// One hardware thread per worker, siblings last, cores round-robin over cache domains (domains in first-seen
// order); wraps around when there are more workers than hardware threads (WorkerSpread).
std::vector<int> plan_worker_cpus(std::span<const CpuCore> cores, int worker_count,
                                  WorkerSpread worker_spread = WorkerSpread::reference);

// Per worker, the [start, end) fraction of a resource its cache domain owns, in proportion to the domain's workers.
std::vector<CacheDomainShare> cache_domain_shares(std::span<const std::string> worker_cache_domains);

// Not in the reference (runtime.dedicated_maps). Per worker, a share for cache_domain_map_files: this rank's slice of
// the map_count maps, [shard_index, shard_index + 1) / shard_count of them in the maps' golden-ratio spread order,
// dealt to the workers in contiguous blocks in the order of their cache domains (by the domain's share, then worker
// index). With a plan in WorkerOrder::by_cache_domain that order is the workers' own (the domains' shares ascend with
// the worker index), so the result is the one for no shares at all: the pool's, pinned or not. With at least as many
// workers as maps in the slice, every worker gets one map and every map floor or ceil
// of worker_count / slice workers; with fewer workers, every worker gets floor or ceil of slice / worker_count maps
// and every map one worker. The workers of a domain then share few maps, whose data stays in the domain's L3 cache.
// worker_domain_shares: the workers' cache-domain shares (cache_domain_shares; one per worker), empty = all workers in
// one domain. Throws EnvError when the slice is empty (more ranks than maps).
std::vector<CacheDomainShare> dedicated_map_shares(std::span<const CacheDomainShare> worker_domain_shares,
                                                   int worker_count, int map_count, int shard_index, int shard_count);

// Where the driver thread runs relative to the pinned workers.
enum class DriverCore {
    // vector.py:355-363: the last core is kept free of workers when there is more than one. Right for a driver that
    // busy-waits (the reference's Python process; CUDA's spinning wait): on a worker's core it would slow that
    // worker, and a batch is as slow as its slowest worker.
    reserved,
    // Every core goes to the workers. Right for a driver that sleeps while it waits (CUDA's blocking wait): it
    // needs a CPU only for moments and finds an idle hardware thread among the workers that wait for the GPU.
    // With 64 workers on 64 hardware threads this is the difference between one worker per core and batch, and
    // two workers of the same batch on one core.
    shared,
};

// Which CPUs a worker thread may run on.
enum class WorkerAffinity {
    // One hardware thread per worker (vector.py). With more workers than hardware threads the surplus workers
    // share threads (DriverCore::reserved) or float in their cache domain (DriverCore::shared).
    hardware_thread,
    // Every worker may run on any hardware thread of its L3 cache domain. With more workers than hardware threads
    // the kernel can then always put a runnable worker on an idle thread of the domain, where a worker pinned to
    // one thread would wait for exactly that thread; the worker's maps stay in the domain's cache either way.
    cache_domain,
};

// Which worker gets which of the planned hardware threads.
enum class WorkerOrder {
    // vector.py: worker i takes the i-th hardware thread of the plan's order, which goes round the cache domains core
    // by core. Neighbouring workers sit in different domains, and the workers of an env batch (neighbours) spread
    // over all of them. What is then dealt out along the cache domains (cache_domain_shares: the reference's map
    // shares) depends on the CPUs a pool happens to get.
    reference,
    // Not in the reference (EnvPoolConfig::worker_order_by_cache_domain, the trainer's runtime.deterministic). The
    // same hardware threads, each with as many workers as in the reference's order, but dealt out domain after
    // domain: the domains in first-seen order, a domain's places in the plan's order. The first n0 workers sit in the
    // first domain, the next n1 in the second, and so on. A block of neighbouring workers then shares a cache domain
    // whatever the CPUs are, so the maps can be dealt to blocks of neighbouring workers (dedicated_map_shares) and
    // still stay in one domain's cache: a worker's index alone decides its map, and a pool's numbers do not depend on
    // the CPUs it runs on, pinned or not. The price: an env batch (neighbours) then lies in one domain or two instead
    // of in all, a domain's hardware threads serve whole batches in turn and idle while those wait for the GPU, and
    // with one thread per worker (WorkerAffinity::hardware_thread) a batch takes both hardware threads of the
    // domain's cores. Rollouts 7 % longer with executors, 12 % without (PLAN.md, 2026-11-25 17:04).
    by_cache_domain,
};

struct WorkerPinningPlan {
    std::vector<int> worker_cpus;                 // [worker_count]: the hardware thread of the worker's place
    // [worker_count]: the CPUs the worker's thread is restricted to. Its hardware thread alone, except with
    // DriverCore::shared for a worker whose hardware thread already belongs to an earlier worker (more workers
    // than hardware threads): that one may use every CPU of its cache domain and so runs on whichever hardware
    // thread is idle there, instead of halving the earlier worker's.
    std::vector<std::vector<int>> worker_affinities;
    std::vector<int> driver_cpus;                 // the core kept free for the driver thread; empty when none is
    std::vector<CacheDomainShare> worker_shares;  // [worker_count], from the workers' cache domains
};
WorkerPinningPlan plan_worker_pinning(std::vector<CpuCore> cores, int worker_count,
                                      DriverCore driver_core = DriverCore::reserved,
                                      WorkerAffinity worker_affinity = WorkerAffinity::hardware_thread,
                                      WorkerSpread worker_spread = WorkerSpread::reference,
                                      WorkerOrder worker_order = WorkerOrder::reference);

// For the log, the load of a plan per cache domain in the domains' first-seen order, as
// "128 workers on 60 hardware threads; workers / threads per cache domain: 10 / 4, 34 / 16, 34 / 16, 33 / 16, 17 / 8
// (at most 2.50 workers per thread)". A domain's threads are the hardware threads its workers were planned onto. A
// batch of workers is as slow as its slowest worker, so the domain with the most workers per thread paces a rank
// whose CPUs are busy.
std::string describe_worker_plan(const WorkerPinningPlan &plan);

// Not in the reference (EnvPoolConfig::replay_workers_per_batch: the tape workers, which a pool has beside the workers
// its plan was made for). One after the other, each of extra_count further workers goes to the cache domain that then
// has the fewest workers per CPU, the first domain among equals, and may run on every CPU that the plan's workers of
// that domain may run on. A domain's workers are the plan's plus the extra ones it has so far; its CPUs are the union
// of its planned workers' affinities. With WorkerAffinity::cache_domain that union is the affinity of each of them,
// so with executors an extra worker joins their piece and no piece is added; with one hardware thread per worker it
// floats over the domain's planned threads. The plan's workers keep their places, whatever extra_count is. The
// domains are in the order of describe_worker_plan (their shares' starts ascend).
struct ExtraWorkerPlan {
    std::vector<std::vector<int>> worker_affinities;  // [extra_count] sorted CPU lists; empty lists without a plan
    std::vector<int> domain_worker_counts;            // per cache domain of the plan: the extra workers it took
};
ExtraWorkerPlan plan_extra_workers(const WorkerPinningPlan &plan, int extra_count);

// sysfs cpulist ("0-119,256-375") to sorted, distinct CPU ids. Malformed text fails a check.
std::vector<int> parse_cpulist(std::string_view cpulist);
// Contiguous slice of a NUMA node's cores for one of share_count ranks on that node.
std::vector<CpuCore> rank_core_share(std::span<const CpuCore> cores, int share_count, int share_idx);

// CPUs the calling thread may run on (os.sched_getaffinity(0)), sorted.
std::vector<int> current_thread_affinity();
// Restricts the calling thread to cpus (os.sched_setaffinity(0, cpus)); fails a check on error.
void set_current_thread_affinity(std::span<const int> cpus);

}  // namespace spc
