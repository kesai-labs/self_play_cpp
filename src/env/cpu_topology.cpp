#include "env/cpu_topology.hpp"

#include "base/check.hpp"

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <numeric>
#include <sched.h>

namespace spc {

namespace {

// open(path).read().strip()
std::string read_stripped(const std::string &path) {
    std::ifstream file(path);
    SPC_CHECK(file.good(), "cannot read {}", path);
    std::string text((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    size_t first = text.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return {};
    size_t last = text.find_last_not_of(" \t\r\n");
    return text.substr(first, last - first + 1);
}

}  // namespace

std::vector<CpuCore> read_cpu_cores(std::span<const int> cpus, const std::string &sysfs_cpu_root) {
    std::vector<int> sorted_cpus(cpus.begin(), cpus.end());
    std::sort(sorted_cpus.begin(), sorted_cpus.end());
    std::vector<std::string> core_keys;  // thread_siblings_list text, parallel to cores
    std::vector<CpuCore> cores;
    for (int cpu : sorted_cpus) {
        std::string cpu_dir = std::format("{}/cpu{}", sysfs_cpu_root, cpu);
        std::string core_key = read_stripped(cpu_dir + "/topology/thread_siblings_list");
        std::string cache_path = cpu_dir + "/cache/index3/shared_cpu_list";
        std::string cache_domain = std::filesystem::exists(cache_path) ? read_stripped(cache_path) : std::string();
        auto found = std::find(core_keys.begin(), core_keys.end(), core_key);
        if (found == core_keys.end()) {
            core_keys.push_back(core_key);
            cores.push_back(CpuCore{cache_domain, {cpu}});
        } else {
            cores[static_cast<size_t>(found - core_keys.begin())].cpus.push_back(cpu);  // setdefault keeps the first domain
        }
    }
    return cores;
}

std::vector<int> plan_worker_cpus(std::span<const CpuCore> cores, int worker_count) {
    // domains.setdefault(cache_domain, []).append(core_threads), in first-seen order
    std::vector<std::string> domain_keys;
    std::vector<std::vector<const CpuCore *>> domains;
    for (const CpuCore &core : cores) {
        auto found = std::find(domain_keys.begin(), domain_keys.end(), core.cache_domain);
        if (found == domain_keys.end()) {
            domain_keys.push_back(core.cache_domain);
            domains.push_back({&core});
        } else {
            domains[static_cast<size_t>(found - domain_keys.begin())].push_back(&core);
        }
    }
    // zip_longest over the domains: the k-th core of every domain, then the k+1-th
    std::vector<const CpuCore *> interleaved_cores;
    size_t deepest_domain = 0;
    for (const std::vector<const CpuCore *> &domain : domains) deepest_domain = std::max(deepest_domain, domain.size());
    for (size_t layer = 0; layer < deepest_domain; ++layer) {
        for (const std::vector<const CpuCore *> &domain : domains) {
            if (layer < domain.size()) interleaved_cores.push_back(domain[layer]);
        }
    }
    // zip_longest over the cores' threads: first threads of every core, then the siblings
    std::vector<int> hardware_threads;
    size_t widest_core = 0;
    for (const CpuCore *core : interleaved_cores) widest_core = std::max(widest_core, core->cpus.size());
    for (size_t layer = 0; layer < widest_core; ++layer) {
        for (const CpuCore *core : interleaved_cores) {
            if (layer < core->cpus.size()) hardware_threads.push_back(core->cpus[layer]);
        }
    }
    SPC_CHECK(worker_count == 0 || !hardware_threads.empty(), "no CPU to pin {} workers to", worker_count);
    std::vector<int> worker_cpus;
    for (int worker_idx = 0; worker_idx < worker_count; ++worker_idx) {
        worker_cpus.push_back(hardware_threads[static_cast<size_t>(worker_idx) % hardware_threads.size()]);
    }
    return worker_cpus;
}

std::vector<CacheDomainShare> cache_domain_shares(std::span<const std::string> worker_cache_domains) {
    const double worker_count = static_cast<double>(worker_cache_domains.size());
    std::vector<std::string> domain_keys;  // first-seen order, as the reference's dict
    std::vector<int> domain_sizes;
    for (const std::string &domain : worker_cache_domains) {
        auto found = std::find(domain_keys.begin(), domain_keys.end(), domain);
        if (found == domain_keys.end()) {
            domain_keys.push_back(domain);
            domain_sizes.push_back(1);
        } else {
            ++domain_sizes[static_cast<size_t>(found - domain_keys.begin())];
        }
    }
    std::vector<CacheDomainShare> domain_shares;
    int workers_before = 0;
    for (int domain_size : domain_sizes) {
        domain_shares.push_back({static_cast<double>(workers_before) / worker_count,
                                 static_cast<double>(workers_before + domain_size) / worker_count});
        workers_before += domain_size;
    }
    std::vector<CacheDomainShare> shares;
    for (const std::string &domain : worker_cache_domains) {
        auto found = std::find(domain_keys.begin(), domain_keys.end(), domain);
        shares.push_back(domain_shares[static_cast<size_t>(found - domain_keys.begin())]);
    }
    return shares;
}

std::vector<CacheDomainShare> dedicated_map_shares(std::span<const CacheDomainShare> worker_domain_shares,
                                                   int worker_count, int map_count, int shard_index, int shard_count) {
    SPC_CHECK(worker_count > 0 && map_count > 0 && shard_count > 0 && shard_index >= 0 && shard_index < shard_count,
              "dedicated maps: {} workers, {} maps, shard {} of {}", worker_count, map_count, shard_index, shard_count);
    SPC_CHECK(worker_domain_shares.empty() || worker_domain_shares.size() == static_cast<size_t>(worker_count),
              "dedicated maps: {} domain shares for {} workers", worker_domain_shares.size(), worker_count);
    // the slice's positions in the spread order, in integers so that the shards partition the maps exactly
    const int64_t first = static_cast<int64_t>(shard_index) * map_count / shard_count;
    const int64_t last = static_cast<int64_t>(shard_index + 1) * map_count / shard_count;
    const int64_t slice = last - first;
    if (slice < 1) {
        throw EnvError(std::format("dedicated maps: shard {} of {} gets none of the {} maps (more ranks than maps; "
                                   "set runtime.dedicated_maps=false)", shard_index, shard_count, map_count));
    }
    std::vector<int> order(static_cast<size_t>(worker_count));
    std::iota(order.begin(), order.end(), 0);
    if (!worker_domain_shares.empty()) {
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
            return worker_domain_shares[static_cast<size_t>(a)].start < worker_domain_shares[static_cast<size_t>(b)].start;
        });
    }
    std::vector<CacheDomainShare> shares(static_cast<size_t>(worker_count));
    for (int k = 0; k < worker_count; ++k) {
        // the k-th worker's positions [k slice / W, (k + 1) slice / W) of the slice, at least the first of them:
        // one map while there are at least as many workers as maps, a block of floor or ceil of slice / W otherwise
        const int64_t begin = first + static_cast<int64_t>(k) * slice / worker_count;
        const int64_t end = std::max(first + static_cast<int64_t>(k + 1) * slice / worker_count, begin + 1);
        // a quarter of a map past each boundary, so that cache_domain_map_files' rounding (floor of share * map_count)
        // lands exactly on begin and end; a share may not end past 1
        shares[static_cast<size_t>(order[static_cast<size_t>(k)])]
            = {(static_cast<double>(begin) + 0.25) / map_count,
               std::min(1.0, (static_cast<double>(end) + 0.25) / map_count)};
    }
    return shares;
}

WorkerPinningPlan plan_worker_pinning(std::vector<CpuCore> cores, int worker_count, DriverCore driver_core,
                                      WorkerAffinity worker_affinity) {
    WorkerPinningPlan plan;
    if (driver_core == DriverCore::reserved && cores.size() > 1) {
        // a driver thread that shares a core with a worker slows that worker's whole buffer
        plan.driver_cpus = cores.back().cpus;
        std::sort(plan.driver_cpus.begin(), plan.driver_cpus.end());
        cores.pop_back();
    }
    plan.worker_cpus = plan_worker_cpus(cores, worker_count);
    std::vector<std::string> worker_domains;
    for (int cpu : plan.worker_cpus) {
        for (const CpuCore &core : cores) {
            if (std::find(core.cpus.begin(), core.cpus.end(), cpu) != core.cpus.end()) {
                worker_domains.push_back(core.cache_domain);
                break;
            }
        }
    }
    plan.worker_shares = cache_domain_shares(worker_domains);

    std::vector<int> taken_cpus;
    for (size_t worker_idx = 0; worker_idx < plan.worker_cpus.size(); ++worker_idx) {
        const int cpu = plan.worker_cpus[worker_idx];
        const bool taken = std::find(taken_cpus.begin(), taken_cpus.end(), cpu) != taken_cpus.end();
        if (worker_affinity == WorkerAffinity::cache_domain || (driver_core == DriverCore::shared && taken)) {
            std::vector<int> domain_cpus;
            for (const CpuCore &core : cores) {
                if (core.cache_domain != worker_domains[worker_idx]) continue;
                domain_cpus.insert(domain_cpus.end(), core.cpus.begin(), core.cpus.end());
            }
            std::sort(domain_cpus.begin(), domain_cpus.end());
            plan.worker_affinities.push_back(std::move(domain_cpus));
        } else {
            plan.worker_affinities.push_back({cpu});
            taken_cpus.push_back(cpu);
        }
    }
    return plan;
}

std::vector<int> parse_cpulist(std::string_view cpulist) {
    std::vector<int> cpus;
    auto parse = [&](std::string_view text) {
        int value = 0;
        auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
        SPC_CHECK(error == std::errc() && end == text.data() + text.size() && value >= 0, "bad cpulist '{}'", cpulist);
        return value;
    };
    size_t first = cpulist.find_first_not_of(" \t\r\n");
    size_t last = cpulist.find_last_not_of(" \t\r\n");
    std::string_view text = first == std::string_view::npos ? std::string_view() : cpulist.substr(first, last - first + 1);
    while (!text.empty()) {
        size_t comma = text.find(',');
        std::string_view part = text.substr(0, comma);
        text = comma == std::string_view::npos ? std::string_view() : text.substr(comma + 1);
        if (part.empty()) continue;
        size_t dash = part.find('-');
        int low = parse(part.substr(0, dash));
        int high = dash == std::string_view::npos ? low : parse(part.substr(dash + 1));
        for (int cpu = low; cpu <= high; ++cpu) cpus.push_back(cpu);
    }
    std::sort(cpus.begin(), cpus.end());
    cpus.erase(std::unique(cpus.begin(), cpus.end()), cpus.end());
    return cpus;
}

std::vector<CpuCore> rank_core_share(std::span<const CpuCore> cores, int share_count, int share_idx) {
    SPC_CHECK(share_count > 0 && share_idx >= 0 && share_idx < share_count, "share {} of {}", share_idx, share_count);
    size_t cores_per_share = cores.size() / static_cast<size_t>(share_count);
    size_t first = static_cast<size_t>(share_idx) * cores_per_share;
    return std::vector<CpuCore>(cores.begin() + static_cast<std::ptrdiff_t>(first),
                                cores.begin() + static_cast<std::ptrdiff_t>(first + cores_per_share));
}

std::vector<int> current_thread_affinity() {
    cpu_set_t set;
    CPU_ZERO(&set);
    SPC_CHECK(sched_getaffinity(0, sizeof set, &set) == 0, "sched_getaffinity failed");
    std::vector<int> cpus;
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        if (CPU_ISSET(cpu, &set)) cpus.push_back(cpu);
    }
    return cpus;
}

void set_current_thread_affinity(std::span<const int> cpus) {
    cpu_set_t set;
    CPU_ZERO(&set);
    for (int cpu : cpus) {
        SPC_CHECK(cpu >= 0 && cpu < CPU_SETSIZE, "cpu {}", cpu);
        CPU_SET(cpu, &set);
    }
    SPC_CHECK(sched_setaffinity(0, sizeof set, &set) == 0, "sched_setaffinity to {} CPUs failed", cpus.size());
}

}  // namespace spc
