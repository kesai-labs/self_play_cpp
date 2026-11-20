// cpu_topology.cpp: ports of the pinning tests of test_vector_driver.py and rank_core_share of
// test_training_transfers.py, plus sysfs parsing on a fixture tree and the affinity syscalls.
#include "env/cpu_topology.hpp"
#include "tests/harness/test_harness.hpp"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <set>
#include <thread>

namespace {

constexpr int kSiblingCpuOffset = 1000;
constexpr int kCacheDomainCoreCount = 8;

// Cores as read_cpu_cores reports them: (cache domain, [first thread, sibling thread]).
std::vector<spc::CpuCore> synthetic_cores(int core_count) {
    std::vector<spc::CpuCore> cores;
    for (int core_idx = 0; core_idx < core_count; ++core_idx) {
        cores.push_back({"domain" + std::to_string(core_idx / kCacheDomainCoreCount), {core_idx, core_idx + kSiblingCpuOffset}});
    }
    return cores;
}

// np.bincount of the workers' cache domains
std::vector<int> cache_domain_counts(std::span<const int> worker_cpus) {
    std::vector<int> counts;
    for (int cpu : worker_cpus) {
        size_t domain = static_cast<size_t>((cpu % kSiblingCpuOffset) / kCacheDomainCoreCount);
        if (counts.size() <= domain) counts.resize(domain + 1, 0);
        ++counts[domain];
    }
    return counts;
}

std::vector<int> sorted(std::vector<int> values) {
    std::sort(values.begin(), values.end());
    return values;
}

std::set<int> core_set(std::span<const int> cpus) {
    std::set<int> cores;
    for (int cpu : cpus) cores.insert(cpu % kSiblingCpuOffset);
    return cores;
}

void write_file(const std::filesystem::path &path, const std::string &text) {
    std::filesystem::create_directories(path.parent_path());
    std::ofstream(path) << text << "\n";
}

}  // namespace

TEST_CASE(pinning_gives_each_buffer_one_worker_per_core) {
    std::vector<int> worker_cpus = spc::plan_worker_cpus(synthetic_cores(32), 64);
    CHECK_EQ(std::set<int>(worker_cpus.begin(), worker_cpus.end()).size(), size_t{64});
    std::vector<int> first(worker_cpus.begin(), worker_cpus.begin() + 32), second(worker_cpus.begin() + 32, worker_cpus.end());
    std::vector<int> expected_first, expected_second;
    for (int core = 0; core < 32; ++core) {
        expected_first.push_back(core);
        expected_second.push_back(core + kSiblingCpuOffset);
    }
    CHECK_EQ(sorted(first), expected_first);
    CHECK_EQ(sorted(second), expected_second);
}

TEST_CASE(pinning_spreads_small_buffers_evenly_over_cache_domains) {
    std::vector<int> worker_cpus = spc::plan_worker_cpus(synthetic_cores(32), 64);
    for (size_t buffer_start = 0; buffer_start < 64; buffer_start += 16) {
        CHECK_EQ(cache_domain_counts(std::span<const int>(worker_cpus).subspan(buffer_start, 16)), (std::vector<int>{4, 4, 4, 4}));
    }
    std::set<int> first = core_set(std::span<const int>(worker_cpus).subspan(0, 16));
    std::set<int> second = core_set(std::span<const int>(worker_cpus).subspan(16, 16));
    for (int core : first) CHECK(!second.contains(core));
}

TEST_CASE(pinning_with_fewer_cores_than_workers_per_buffer_shares_threads_across_buffers) {
    std::vector<int> worker_cpus = spc::plan_worker_cpus(synthetic_cores(28), 64);
    CHECK_EQ(std::set<int>(worker_cpus.begin(), worker_cpus.end()).size(), size_t{56});
    std::set<int> first(worker_cpus.begin(), worker_cpus.begin() + 32), second(worker_cpus.begin() + 32, worker_cpus.end());
    CHECK_EQ(first.size(), size_t{32});
    CHECK_EQ(second.size(), size_t{32});
    CHECK_EQ(cache_domain_counts(std::span<const int>(worker_cpus).subspan(28, 4)), (std::vector<int>{1, 1, 1, 1}));
    int shared = 0;
    for (int cpu : first) shared += second.contains(cpu) ? 1 : 0;
    CHECK_EQ(shared, 8);
}

TEST_CASE(cache_domain_shares_partition_a_resource_in_proportion_to_workers) {
    std::vector<std::string> domains = {"a", "b", "a", "c", "b", "a", "a", "c"};
    std::vector<spc::CacheDomainShare> shares = spc::cache_domain_shares(domains);
    auto equal = [](spc::CacheDomainShare share, double start, double end) { return share.start == start && share.end == end; };
    for (size_t worker : {0, 2, 5, 6}) CHECK(equal(shares[worker], 0.0, 0.5));
    for (size_t worker : {1, 4}) CHECK(equal(shares[worker], 0.5, 0.75));
    for (size_t worker : {3, 7}) CHECK(equal(shares[worker], 0.75, 1.0));
}

TEST_CASE(the_last_core_is_kept_for_the_driver) {
    std::vector<spc::CpuCore> cores = {{"L3a", {0, 4}}, {"L3a", {1, 5}}, {"L3b", {2, 6}}, {"L3b", {3, 7}}};
    spc::WorkerPinningPlan plan = spc::plan_worker_pinning(cores, 5);
    CHECK_EQ(plan.driver_cpus, (std::vector<int>{3, 7}));
    CHECK_EQ(plan.worker_cpus, (std::vector<int>{0, 2, 1, 4, 6}));  // L3a, L3b, L3a cores first, then their siblings
    REQUIRE(plan.worker_shares.size() == size_t{5});
    CHECK(plan.worker_shares[0].start == 0.0 && plan.worker_shares[0].end == 0.6);  // 3 of 5 workers on L3a
    CHECK(plan.worker_shares[1].start == 0.6 && plan.worker_shares[1].end == 1.0);
    spc::WorkerPinningPlan single_core = spc::plan_worker_pinning({{"", {0, 1}}}, 3);
    CHECK(single_core.driver_cpus.empty());
    CHECK_EQ(single_core.worker_cpus, (std::vector<int>{0, 1, 0}));
}

TEST_CASE(read_cpu_cores_groups_siblings_and_cache_domains) {
    std::filesystem::path root = std::filesystem::path(SPC_TEST_OUTPUT_DIR) / "sysfs_cpu";
    std::filesystem::remove_all(root);
    const char *siblings[] = {"0,2", "1,3", "0,2", "1,3", "4-5", "4-5"};
    for (int cpu = 0; cpu < 6; ++cpu) {
        std::filesystem::path cpu_dir = root / ("cpu" + std::to_string(cpu));
        write_file(cpu_dir / "topology/thread_siblings_list", siblings[cpu]);
        if (cpu < 4) write_file(cpu_dir / "cache/index3/shared_cpu_list", "0-3");
    }
    std::vector<int> cpus = {5, 3, 0, 1, 2, 4};
    std::vector<spc::CpuCore> cores = spc::read_cpu_cores(cpus, root.string());
    REQUIRE(cores.size() == size_t{3});
    CHECK_EQ(cores[0].cpus, (std::vector<int>{0, 2}));
    CHECK_EQ(cores[0].cache_domain, std::string("0-3"));
    CHECK_EQ(cores[1].cpus, (std::vector<int>{1, 3}));
    CHECK_EQ(cores[2].cpus, (std::vector<int>{4, 5}));
    CHECK_EQ(cores[2].cache_domain, std::string());  // no L3 information
}

TEST_CASE(parse_cpulist_reads_sysfs_ranges) {
    CHECK_EQ(spc::parse_cpulist("0-3,8,10-11\n"), (std::vector<int>{0, 1, 2, 3, 8, 10, 11}));
    CHECK_EQ(spc::parse_cpulist("0-119,256-258"), [] {
        std::vector<int> cpus;
        for (int cpu = 0; cpu < 120; ++cpu) cpus.push_back(cpu);
        for (int cpu = 256; cpu < 259; ++cpu) cpus.push_back(cpu);
        return cpus;
    }());
    CHECK(spc::parse_cpulist("").empty());
}

// test_training_transfers.py test_ranks_on_one_numa_node_get_disjoint_equal_core_shares
TEST_CASE(ranks_on_one_numa_node_get_disjoint_equal_core_shares) {
    std::vector<spc::CpuCore> node_cores;
    for (int core = 0; core < 112; ++core) node_cores.push_back({"domain", {core, core + 256}});
    std::vector<spc::CpuCore> concatenated;
    for (int share = 0; share < 4; ++share) {
        std::vector<spc::CpuCore> cores = spc::rank_core_share(node_cores, 4, share);
        CHECK_EQ(cores.size(), size_t{28});
        concatenated.insert(concatenated.end(), cores.begin(), cores.end());
    }
    REQUIRE(concatenated.size() == node_cores.size());
    for (size_t core = 0; core < node_cores.size(); ++core) CHECK_EQ(concatenated[core].cpus, node_cores[core].cpus);
}

TEST_CASE(thread_affinity_can_be_narrowed_and_read_back) {
    std::vector<int> process_cpus = spc::current_thread_affinity();
    REQUIRE(!process_cpus.empty());
    std::vector<int> seen;
    std::thread worker([&] {
        spc::set_current_thread_affinity(std::span<const int>(&process_cpus.back(), 1));
        seen = spc::current_thread_affinity();
    });
    worker.join();
    CHECK_EQ(seen, std::vector<int>{process_cpus.back()});
    CHECK_EQ(spc::current_thread_affinity(), process_cpus);  // other threads keep theirs
}
