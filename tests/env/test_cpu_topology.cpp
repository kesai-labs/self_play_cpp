// cpu_topology.cpp: ports of the pinning tests of test_vector_driver.py and rank_core_share of
// test_training_transfers.py, plus sysfs parsing on a fixture tree, the affinity syscalls and dedicated_map_shares
// (not in the reference).
#include "env/cpu_topology.hpp"
#include "tests/harness/test_harness.hpp"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <format>
#include <map>
#include <set>
#include <thread>
#include <tuple>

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

namespace {

// Map files named by their index in file order; cache_domain_map_files returns the names it selects.
std::vector<std::string> numbered_maps(int count) {
    std::vector<std::string> maps;
    for (int map = 0; map < count; ++map) maps.push_back(std::format("map_{:03d}.bin", map));
    return maps;
}

// The one map each worker's share selects (a share that selects another number of maps fails the test).
std::vector<std::string> selected_maps(const std::vector<spc::CacheDomainShare> &shares,
                                       const std::vector<std::string> &maps) {
    std::vector<std::string> chosen;
    for (const spc::CacheDomainShare &share : shares) {
        std::vector<std::string> selected = spc::cache_domain_map_files(maps, share);
        CHECK_EQ(selected.size(), size_t{1});
        chosen.push_back(selected.empty() ? std::string() : selected.front());
    }
    return chosen;
}

}  // namespace

TEST_CASE(dedicated_map_shares_give_each_worker_one_map_and_the_shards_every_map_once) {
    // (workers per rank, maps, ranks): the cluster's 128 workers per rank and 8 ranks, the dev PC's 32 workers,
    // one rank, uneven divisions
    const std::tuple<int, int, int> cases[] = {{128, 128, 8}, {32, 128, 8}, {16, 16, 1}, {7, 7, 1}, {130, 128, 8},
                                               {34, 100, 3}, {5, 9, 2}};
    for (auto [workers, map_count, shards] : cases) {
        const std::vector<std::string> maps = numbered_maps(map_count);
        std::set<std::string> every_shard;
        size_t total = 0;
        for (int shard = 0; shard < shards; ++shard) {
            std::vector<std::string> chosen =
                selected_maps(spc::dedicated_map_shares({}, workers, map_count, shard, shards), maps);
            std::map<std::string, int> workers_per_map;
            for (const std::string &map : chosen) ++workers_per_map[map];
            // the slice holds this shard's share of the maps, and its maps' worker counts differ by at most one
            const int slice = (shard + 1) * map_count / shards - shard * map_count / shards;
            CHECK_EQ(static_cast<int>(workers_per_map.size()), slice);
            for (const auto &[map, count] : workers_per_map) {
                CHECK(count == workers / slice || count == (workers + slice - 1) / slice);
                every_shard.insert(map);
            }
            total += workers_per_map.size();
        }
        // the shards partition the maps: disjoint (no map counted twice) and complete
        CHECK_EQ(every_shard.size(), total);
        CHECK_EQ(every_shard.size(), maps.size());
    }
}

TEST_CASE(dedicated_map_shares_keep_a_cache_domains_workers_on_their_own_maps) {
    // 32 workers dealt over two L3 domains as plan_worker_cpus deals them (alternating), rank 0 of 8 with 128 maps:
    // each domain gets its own 8 of the rank's 16 maps, two workers on each
    std::vector<std::string> domains;
    for (int worker = 0; worker < 32; ++worker) domains.push_back(worker % 2 == 0 ? "a" : "b");
    const std::vector<std::string> chosen =
        selected_maps(spc::dedicated_map_shares(spc::cache_domain_shares(domains), 32, 128, 0, 8), numbered_maps(128));
    std::set<std::string> maps_a, maps_b;
    for (int worker = 0; worker < 32; ++worker) (worker % 2 == 0 ? maps_a : maps_b).insert(chosen[worker]);
    CHECK_EQ(maps_a.size(), size_t{8});
    CHECK_EQ(maps_b.size(), size_t{8});
    for (const std::string &map : maps_a) CHECK(maps_b.count(map) == 0);
    // three domains of 13, 13 and 6 workers on 7 maps: a domain shares at most one map with the next one
    std::vector<std::string> uneven;
    for (int worker = 0; worker < 32; ++worker) uneven.push_back(worker < 13 ? "x" : worker < 26 ? "y" : "z");
    const std::vector<std::string> chosen_uneven =
        selected_maps(spc::dedicated_map_shares(spc::cache_domain_shares(uneven), 32, 7, 0, 1), numbered_maps(7));
    std::set<std::string> maps_x, maps_y, maps_z;
    for (int worker = 0; worker < 32; ++worker) {
        (worker < 13 ? maps_x : worker < 26 ? maps_y : maps_z).insert(chosen_uneven[worker]);
    }
    CHECK(maps_x.size() <= 4 && maps_y.size() <= 4 && maps_z.size() <= 3);
    CHECK_EQ(maps_x.size() + maps_y.size() + maps_z.size() <= 7 + 2, true);
}

TEST_CASE(dedicated_map_shares_give_fewer_workers_than_maps_blocks_and_every_map_one_worker) {
    // (workers per rank, maps, ranks): the trainer tests' 2 workers on 8 maps, the dev PC's 32 workers on all 128
    // maps of one rank, uneven blocks, a slice that ends at the last map
    const std::tuple<int, int, int> cases[] = {{2, 8, 1}, {3, 8, 1}, {32, 128, 1}, {48, 128, 1}, {5, 128, 8},
                                               {4, 128, 8}, {7, 100, 3}};
    for (auto [workers, map_count, shards] : cases) {
        const std::vector<std::string> maps = numbered_maps(map_count);
        std::set<std::string> every_shard;
        size_t total = 0;
        for (int shard = 0; shard < shards; ++shard) {
            const int slice = (shard + 1) * map_count / shards - shard * map_count / shards;
            REQUIRE(slice > workers);
            std::set<std::string> this_shard;
            for (const spc::CacheDomainShare &share : spc::dedicated_map_shares({}, workers, map_count, shard, shards)) {
                const std::vector<std::string> block = spc::cache_domain_map_files(maps, share);
                CHECK(static_cast<int>(block.size()) == slice / workers ||
                      static_cast<int>(block.size()) == (slice + workers - 1) / workers);
                for (const std::string &map : block) CHECK(this_shard.insert(map).second);  // one worker per map
                total += block.size();
            }
            CHECK_EQ(static_cast<int>(this_shard.size()), slice);
            every_shard.insert(this_shard.begin(), this_shard.end());
        }
        CHECK_EQ(every_shard.size(), total);
        CHECK_EQ(every_shard.size(), maps.size());
    }
    // two domains of 16 workers on one rank's 128 maps: each domain's workers cover their own 64 maps
    std::vector<std::string> domains;
    for (int worker = 0; worker < 32; ++worker) domains.push_back(worker % 2 == 0 ? "a" : "b");
    const std::vector<spc::CacheDomainShare> shares =
        spc::dedicated_map_shares(spc::cache_domain_shares(domains), 32, 128, 0, 1);
    std::set<std::string> maps_a, maps_b;
    for (int worker = 0; worker < 32; ++worker) {
        for (const std::string &map : spc::cache_domain_map_files(numbered_maps(128), shares[worker])) {
            (worker % 2 == 0 ? maps_a : maps_b).insert(map);
        }
    }
    CHECK_EQ(maps_a.size(), size_t{64});
    CHECK_EQ(maps_b.size(), size_t{64});
    for (const std::string &map : maps_a) CHECK(maps_b.count(map) == 0);
}

TEST_CASE(dedicated_map_shares_refuse_a_rank_without_maps) {
    auto refused = [](int workers, int map_count, int shard, int shards) {
        try {
            spc::dedicated_map_shares({}, workers, map_count, shard, shards);
        } catch (const spc::EnvError &) {
            return true;
        }
        return false;
    };
    CHECK(refused(4, 3, 1, 8));  // shard 1 of 8 of 3 maps gets none
    CHECK(!refused(4, 128, 0, 8));
    CHECK(!refused(16, 128, 7, 8));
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

// ---- DriverCore::shared (this trainer's layout; not in the reference)

TEST_CASE(a_shared_driver_core_gives_every_core_to_the_workers) {
    std::vector<spc::CpuCore> cores = {{"L3a", {0, 4}}, {"L3a", {1, 5}}, {"L3b", {2, 6}}, {"L3b", {3, 7}}};
    spc::WorkerPinningPlan plan = spc::plan_worker_pinning(cores, 8, spc::DriverCore::shared);
    CHECK(plan.driver_cpus.empty());
    // cores interleaved over the cache domains, first threads, then the siblings in the same order
    CHECK_EQ(plan.worker_cpus, (std::vector<int>{0, 2, 1, 3, 4, 6, 5, 7}));
    REQUIRE(plan.worker_affinities.size() == size_t{8});
    for (size_t worker = 0; worker < 8; ++worker) {
        CHECK_EQ(plan.worker_affinities[worker], std::vector<int>{plan.worker_cpus[worker]});
    }
    REQUIRE(plan.worker_shares.size() == size_t{8});
    CHECK(plan.worker_shares[0].start == 0.0 && plan.worker_shares[0].end == 0.5);
    CHECK(plan.worker_shares[1].start == 0.5 && plan.worker_shares[1].end == 1.0);
}

TEST_CASE(with_a_shared_driver_core_64_workers_on_32_cores_never_share_a_core_within_a_batch) {
    spc::WorkerPinningPlan plan = spc::plan_worker_pinning(synthetic_cores(32), 64, spc::DriverCore::shared);
    CHECK_EQ(std::set<int>(plan.worker_cpus.begin(), plan.worker_cpus.end()).size(), size_t{64});
    // two batches of 32 and four batches of 16: a batch has at most one worker per core
    for (size_t batch_size : {size_t{32}, size_t{16}}) {
        for (size_t batch_start = 0; batch_start < 64; batch_start += batch_size) {
            CHECK_EQ(core_set(std::span<const int>(plan.worker_cpus).subspan(batch_start, batch_size)).size(), batch_size);
        }
    }
    // the reference's layout loses a core to the driver: the first batch of 32 then has two workers on one core
    spc::WorkerPinningPlan reserved = spc::plan_worker_pinning(synthetic_cores(32), 64);
    CHECK_EQ(core_set(std::span<const int>(reserved.worker_cpus).subspan(0, 32)).size(), size_t{31});
}

TEST_CASE(workers_beyond_the_hardware_threads_float_in_their_cache_domain_when_the_driver_core_is_shared) {
    std::vector<spc::CpuCore> cores = {{"L3a", {0, 4}}, {"L3a", {1, 5}}, {"L3b", {2, 6}}, {"L3b", {3, 7}}};
    spc::WorkerPinningPlan plan = spc::plan_worker_pinning(cores, 10, spc::DriverCore::shared);
    CHECK_EQ(plan.worker_cpus, (std::vector<int>{0, 2, 1, 3, 4, 6, 5, 7, 0, 2}));
    REQUIRE(plan.worker_affinities.size() == size_t{10});
    for (size_t worker = 0; worker < 8; ++worker) {
        CHECK_EQ(plan.worker_affinities[worker], std::vector<int>{plan.worker_cpus[worker]});
    }
    CHECK_EQ(plan.worker_affinities[8], (std::vector<int>{0, 1, 4, 5}));  // the whole domain of CPU 0
    CHECK_EQ(plan.worker_affinities[9], (std::vector<int>{2, 3, 6, 7}));  // the whole domain of CPU 2
    // their map shares still follow the cache domain of their place: 5 of 10 workers per domain
    CHECK(plan.worker_shares[8].start == 0.0 && plan.worker_shares[8].end == 0.5);
    CHECK(plan.worker_shares[9].start == 0.5 && plan.worker_shares[9].end == 1.0);

    // the reference's layout pins the surplus workers onto hardware threads that are taken
    spc::WorkerPinningPlan reserved = spc::plan_worker_pinning(cores, 10);
    REQUIRE(reserved.worker_affinities.size() == size_t{10});
    for (size_t worker = 0; worker < 10; ++worker) {
        CHECK_EQ(reserved.worker_affinities[worker], std::vector<int>{reserved.worker_cpus[worker]});
    }
}

TEST_CASE(with_cache_domain_affinity_every_worker_may_use_its_whole_domain) {
    std::vector<spc::CpuCore> cores = {{"L3a", {0, 4}}, {"L3a", {1, 5}}, {"L3b", {2, 6}}, {"L3b", {3, 7}}};
    spc::WorkerPinningPlan plan =
        spc::plan_worker_pinning(cores, 10, spc::DriverCore::shared, spc::WorkerAffinity::cache_domain);
    // the places, and with them the map shares, are those of the one-thread-per-worker plan
    CHECK_EQ(plan.worker_cpus, (std::vector<int>{0, 2, 1, 3, 4, 6, 5, 7, 0, 2}));
    REQUIRE(plan.worker_affinities.size() == size_t{10});
    for (size_t worker = 0; worker < 10; ++worker) {
        const bool first_domain = plan.worker_cpus[worker] == 0 || plan.worker_cpus[worker] == 1 ||
                                  plan.worker_cpus[worker] == 4 || plan.worker_cpus[worker] == 5;
        const std::vector<int> expected = first_domain ? std::vector<int>{0, 1, 4, 5} : std::vector<int>{2, 3, 6, 7};
        CHECK_EQ(plan.worker_affinities[worker], expected);
    }
    CHECK(plan.worker_shares[0].start == 0.0 && plan.worker_shares[0].end == 0.5);
    CHECK(plan.worker_shares[1].start == 0.5 && plan.worker_shares[1].end == 1.0);
}

// Workers and distinct hardware threads per cache domain of a plan, the domains in the order of their first core.
struct DomainLoad {
    std::vector<int> workers;
    std::vector<int> threads;
};
DomainLoad domain_load(std::span<const spc::CpuCore> cores, std::span<const int> worker_cpus) {
    std::vector<std::string> domains;
    for (const spc::CpuCore &core : cores) {
        if (std::find(domains.begin(), domains.end(), core.cache_domain) == domains.end()) domains.push_back(core.cache_domain);
    }
    DomainLoad load{std::vector<int>(domains.size(), 0), std::vector<int>(domains.size(), 0)};
    std::set<int> seen_cpus;
    for (int cpu : worker_cpus) {
        for (const spc::CpuCore &core : cores) {
            if (std::find(core.cpus.begin(), core.cpus.end(), cpu) == core.cpus.end()) continue;
            const size_t domain = static_cast<size_t>(std::find(domains.begin(), domains.end(), core.cache_domain) - domains.begin());
            ++load.workers[domain];
            if (seen_cpus.insert(cpu).second) ++load.threads[domain];
        }
    }
    return load;
}

// The case the option exists for: a NUMA node of the cluster has 120 usable cores in 15 cache domains of 8, and
// rank_core_share cuts them into 4 ranks of 30 cores, so three of the four slices start or end inside a domain.
TEST_CASE(the_reference_spread_crowds_a_small_piece_of_a_cache_domain_and_the_even_spread_does_not) {
    const std::vector<spc::CpuCore> node = synthetic_cores(120);
    struct Expected {
        std::vector<int> threads, reference_workers, even_workers;
    };
    const Expected expected[4] = {
        {{16, 16, 16, 12}, {34, 34, 34, 26}, {34, 34, 34, 26}},             // cores 8 + 8 + 8 + 6
        {{4, 16, 16, 16, 8}, {10, 34, 34, 33, 17}, {8, 35, 34, 34, 17}},    // cores 2 + 8 + 8 + 8 + 4
        {{8, 16, 16, 16, 4}, {18, 34, 34, 33, 9}, {17, 35, 34, 34, 8}},     // cores 4 + 8 + 8 + 8 + 2
        {{12, 16, 16, 16}, {26, 34, 34, 34}, {26, 34, 34, 34}},             // cores 6 + 8 + 8 + 8
    };
    for (int rank = 0; rank < 4; ++rank) {
        const std::vector<spc::CpuCore> cores = spc::rank_core_share(node, 4, rank);
        REQUIRE(cores.size() == size_t{30});
        const std::vector<int> reference = spc::plan_worker_cpus(cores, 128);
        const std::vector<int> even = spc::plan_worker_cpus(cores, 128, spc::WorkerSpread::even);
        CHECK_EQ(domain_load(cores, reference).threads, expected[rank].threads);
        CHECK_EQ(domain_load(cores, reference).workers, expected[rank].reference_workers);
        CHECK_EQ(domain_load(cores, even).threads, expected[rank].threads);
        CHECK_EQ(domain_load(cores, even).workers, expected[rank].even_workers);
        // the two whole passes over the 60 hardware threads are the reference's; only the last 8 workers differ
        REQUIRE(even.size() == size_t{128});
        CHECK(std::equal(even.begin(), even.begin() + 120, reference.begin()));
    }
    // the second rank's 2-core piece: 10 workers on 4 hardware threads, and its text for the log
    const std::vector<spc::CpuCore> second = spc::rank_core_share(node, 4, 1);
    CHECK_EQ(spc::describe_worker_plan(spc::plan_worker_pinning(second, 128, spc::DriverCore::shared)),
             std::string("128 workers on 60 hardware threads; workers / threads per cache domain: 10 / 4, 34 / 16, 34 / 16, "
                         "33 / 16, 17 / 8 (at most 2.50 workers per thread)"));
    const spc::WorkerPinningPlan even_plan = spc::plan_worker_pinning(second, 128, spc::DriverCore::shared,
                                                                      spc::WorkerAffinity::hardware_thread,
                                                                      spc::WorkerSpread::even);
    CHECK_EQ(spc::describe_worker_plan(even_plan),
             std::string("128 workers on 60 hardware threads; workers / threads per cache domain: 8 / 4, 35 / 16, 34 / 16, "
                         "34 / 16, 17 / 8 (at most 2.19 workers per thread)"));
    // a surplus worker floats in the cache domain it was planned into, and its map share is that domain's
    REQUIRE(even_plan.worker_affinities.size() == size_t{128});
    for (size_t worker = 120; worker < 128; ++worker) {
        const std::vector<int> &affinity = even_plan.worker_affinities[worker];
        CHECK(std::find(affinity.begin(), affinity.end(), even_plan.worker_cpus[worker]) != affinity.end());
        for (size_t other = 0; other < 120; ++other) {
            if (even_plan.worker_cpus[other] != even_plan.worker_cpus[worker]) continue;
            CHECK(even_plan.worker_shares[other].start == even_plan.worker_shares[worker].start);
        }
    }
}

TEST_CASE(the_even_spread_is_the_references_plan_without_surplus_workers) {
    for (int rank_count : {1, 3, 4, 7}) {
        for (int rank = 0; rank < rank_count; ++rank) {
            const std::vector<spc::CpuCore> cores = spc::rank_core_share(synthetic_cores(120), rank_count, rank);
            const int thread_count = 2 * static_cast<int>(cores.size());
            for (int worker_count : {1, 16, thread_count - 1, thread_count, 2 * thread_count, 3 * thread_count}) {
                CHECK_EQ(spc::plan_worker_cpus(cores, worker_count, spc::WorkerSpread::even),
                         spc::plan_worker_cpus(cores, worker_count));
            }
        }
    }
}

// No cache domain could hand one of its surplus workers to another domain and end with fewer workers per hardware
// thread than that domain then has: the largest number of workers per thread is as small as it can be.
TEST_CASE(the_even_spread_leaves_no_cache_domain_with_a_worker_another_domain_could_carry_better) {
    for (int node_cores : {112, 120, 128}) {
        for (int rank_count : {2, 3, 4, 5, 7, 8}) {
            for (int rank = 0; rank < rank_count; ++rank) {
                const std::vector<spc::CpuCore> cores = spc::rank_core_share(synthetic_cores(node_cores), rank_count, rank);
                const int thread_count = 2 * static_cast<int>(cores.size());
                for (int worker_count : {64, 128, 200}) {
                    if (worker_count <= thread_count) continue;
                    const std::vector<int> even = spc::plan_worker_cpus(cores, worker_count, spc::WorkerSpread::even);
                    REQUIRE(even.size() == static_cast<size_t>(worker_count));
                    const DomainLoad load = domain_load(cores, even);
                    const int passes = worker_count / thread_count;
                    int surplus_total = 0;
                    for (size_t from = 0; from < load.workers.size(); ++from) {
                        const int surplus = load.workers[from] - passes * load.threads[from];
                        CHECK(surplus >= 0);
                        surplus_total += surplus;
                        if (surplus == 0) continue;
                        for (size_t to = 0; to < load.workers.size(); ++to) {
                            // workers[from] / threads[from] <= (workers[to] + 1) / threads[to]
                            CHECK(load.workers[from] * load.threads[to] <= (load.workers[to] + 1) * load.threads[from]);
                        }
                    }
                    CHECK_EQ(surplus_total, worker_count - passes * thread_count);
                    // and never more workers per thread anywhere than the reference's spread has somewhere
                    const DomainLoad reference = domain_load(cores, spc::plan_worker_cpus(cores, worker_count));
                    double most_even = 0.0, most_reference = 0.0;
                    for (size_t domain = 0; domain < load.workers.size(); ++domain) {
                        most_even = std::max(most_even, static_cast<double>(load.workers[domain]) / load.threads[domain]);
                        most_reference = std::max(most_reference,
                                                  static_cast<double>(reference.workers[domain]) / reference.threads[domain]);
                    }
                    CHECK(most_even <= most_reference);
                }
            }
        }
    }
}

// Not in the reference (the tape workers of a pool, which its plan was not made for): each goes to the cache domain
// with the fewest workers per CPU and may run where that domain's planned workers may.
TEST_CASE(extra_workers_go_to_the_cache_domains_with_the_fewest_workers_per_cpu) {
    // the cluster's second rank (cores 2 + 8 + 8 + 8 + 4) with the executors' plan: every worker may use its domain
    const std::vector<spc::CpuCore> second = spc::rank_core_share(synthetic_cores(120), 4, 1);
    const spc::WorkerPinningPlan plan =
        spc::plan_worker_pinning(second, 128, spc::DriverCore::shared, spc::WorkerAffinity::cache_domain);
    // a domain's CPUs and workers, the domains in first-seen order (their shares' starts ascend in it)
    std::vector<std::vector<int>> domain_cpus;
    std::vector<int> planned;
    for (size_t worker = 0; worker < 128; ++worker) {
        const std::vector<int> &affinity = plan.worker_affinities[worker];
        const size_t domain =
            static_cast<size_t>(std::find(domain_cpus.begin(), domain_cpus.end(), affinity) - domain_cpus.begin());
        if (domain == domain_cpus.size()) {
            domain_cpus.push_back(affinity);
            planned.push_back(0);
        }
        planned[domain] += 1;
    }
    CHECK_EQ(planned, (std::vector<int>{10, 34, 34, 33, 17}));
    const spc::ExtraWorkerPlan extra_plan = spc::plan_extra_workers(plan, 32);
    const std::vector<std::vector<int>> &extra = extra_plan.worker_affinities;
    REQUIRE(extra.size() == size_t{32});
    std::vector<int> added(domain_cpus.size(), 0);
    for (const std::vector<int> &affinity : extra) {
        const auto domain = std::find(domain_cpus.begin(), domain_cpus.end(), affinity);
        REQUIRE(domain != domain_cpus.end());  // a piece of the plan: executors need no further group
        added[static_cast<size_t>(domain - domain_cpus.begin())] += 1;
    }
    // 22 of them bring every other domain to the crowded piece's 2.5 workers per thread, the rest go round
    CHECK_EQ(added, (std::vector<int>{1, 9, 9, 9, 4}));
    CHECK_EQ(extra_plan.domain_worker_counts, added);  // in the order of the plan's text
    // no domain got a worker that another domain could have carried better at that moment: what a domain had per CPU
    // before its last extra worker is at most what any other domain ends with
    for (size_t from = 0; from < domain_cpus.size(); ++from) {
        if (added[from] == 0) continue;
        for (size_t to = 0; to < domain_cpus.size(); ++to) {
            CHECK((planned[from] + added[from] - 1) * static_cast<int>(domain_cpus[to].size())
                  <= (planned[to] + added[to]) * static_cast<int>(domain_cpus[from].size()));
        }
    }
    // a shorter list is the start of a longer one: the extra workers are placed one after the other
    const std::vector<std::vector<int>> fewer = spc::plan_extra_workers(plan, 5).worker_affinities;
    REQUIRE(fewer.size() == size_t{5});
    CHECK(std::equal(fewer.begin(), fewer.end(), extra.begin()));
    CHECK(spc::plan_extra_workers(plan, 0).worker_affinities.empty());
    CHECK_EQ(spc::plan_extra_workers(plan, 0).domain_worker_counts, (std::vector<int>{0, 0, 0, 0, 0}));

    // one hardware thread per worker: 3 workers on two domains of 2 cores, the last core kept for the driver. The
    // extra workers float over the threads their domain's workers were planned onto.
    const std::vector<spc::CpuCore> cores = {{"L3a", {0, 4}}, {"L3a", {1, 5}}, {"L3b", {2, 6}}, {"L3b", {3, 7}}};
    const spc::WorkerPinningPlan pinned = spc::plan_worker_pinning(cores, 3);
    CHECK_EQ(pinned.worker_cpus, (std::vector<int>{0, 2, 1}));
    const spc::ExtraWorkerPlan floating = spc::plan_extra_workers(pinned, 4);
    // loads: L3a 2 workers on {0, 1}, L3b 1 on {2}: equal, so the first domain takes the first extra worker
    CHECK_EQ(floating.worker_affinities, (std::vector<std::vector<int>>{{0, 1}, {2}, {0, 1}, {0, 1}}));
    CHECK_EQ(floating.domain_worker_counts, (std::vector<int>{3, 1}));

    // a pool that does not pin has no plan, and its extra workers no CPUs
    const spc::ExtraWorkerPlan unpinned = spc::plan_extra_workers(spc::WorkerPinningPlan{}, 3);
    CHECK_EQ(unpinned.worker_affinities, (std::vector<std::vector<int>>{{}, {}, {}}));
    CHECK(unpinned.domain_worker_counts.empty());
}

// Not in the reference (WorkerOrder::by_cache_domain, the order of a pool with dedicated maps): the reference's places,
// dealt out domain after domain, so that a worker's index decides its map on any CPUs.
TEST_CASE(the_order_by_cache_domain_deals_the_references_places_domain_after_domain) {
    const std::vector<spc::CpuCore> node = synthetic_cores(120);
    std::vector<std::vector<spc::CpuCore>> layouts;
    for (int rank = 0; rank < 4; ++rank) layouts.push_back(spc::rank_core_share(node, 4, rank));  // the cluster's slices
    layouts.push_back(synthetic_cores(16));                         // two whole domains
    layouts.push_back(synthetic_cores(8));                          // one domain
    layouts.push_back({{"", {0, 1}}, {"", {2, 3}}, {"", {4, 5}}});  // no cache information: one domain ""
    {
        // as a job on a shared node gets its CPUs: pieces of 1, 5 and 3 cores of three domains, one without sibling
        std::vector<spc::CpuCore> irregular;
        for (int core : {7, 8, 9, 10, 11, 12, 21, 22, 23}) irregular.push_back(node[static_cast<size_t>(core)]);
        irregular.back().cpus.pop_back();
        layouts.push_back(irregular);
    }
    auto domain_of = [](const std::vector<spc::CpuCore> &cores, int cpu) {
        for (const spc::CpuCore &core : cores) {
            if (std::find(core.cpus.begin(), core.cpus.end(), cpu) != core.cpus.end()) return core.cache_domain;
        }
        return std::string("not a CPU of the plan");
    };
    int plans = 0, plans_that_differ = 0;
    for (const std::vector<spc::CpuCore> &cores : layouts) {
        for (int worker_count : {1, 5, 16, 64, 128}) {
            for (spc::DriverCore driver : {spc::DriverCore::shared, spc::DriverCore::reserved}) {
                for (spc::WorkerAffinity affinity : {spc::WorkerAffinity::hardware_thread, spc::WorkerAffinity::cache_domain}) {
                    for (spc::WorkerSpread spread : {spc::WorkerSpread::reference, spc::WorkerSpread::even}) {
                        const spc::WorkerPinningPlan reference =
                            spc::plan_worker_pinning(cores, worker_count, driver, affinity, spread);
                        const spc::WorkerPinningPlan grouped = spc::plan_worker_pinning(
                            cores, worker_count, driver, affinity, spread, spc::WorkerOrder::by_cache_domain);
                        ++plans;
                        if (grouped.worker_cpus != reference.worker_cpus) ++plans_that_differ;
                        REQUIRE(grouped.worker_cpus.size() == static_cast<size_t>(worker_count));
                        REQUIRE(grouped.worker_affinities.size() == static_cast<size_t>(worker_count));
                        REQUIRE(grouped.worker_shares.size() == static_cast<size_t>(worker_count));
                        // the same places with the same number of workers each, the same driver core, the same load
                        CHECK_EQ(sorted(grouped.worker_cpus), sorted(reference.worker_cpus));
                        CHECK_EQ(grouped.driver_cpus, reference.driver_cpus);
                        CHECK_EQ(spc::describe_worker_plan(grouped), spc::describe_worker_plan(reference));
                        // domain after domain, in the order in which the reference's plan first uses the domains
                        std::vector<std::string> reference_domains, grouped_domains;
                        for (int cpu : reference.worker_cpus) {
                            const std::string domain = domain_of(cores, cpu);
                            if (std::find(reference_domains.begin(), reference_domains.end(), domain) == reference_domains.end()) {
                                reference_domains.push_back(domain);
                            }
                        }
                        for (int cpu : grouped.worker_cpus) {
                            const std::string domain = domain_of(cores, cpu);
                            if (grouped_domains.empty() || grouped_domains.back() != domain) grouped_domains.push_back(domain);
                        }
                        CHECK_EQ(grouped_domains, reference_domains);  // no domain comes twice
                        // a domain's places in the reference's order
                        for (const std::string &domain : reference_domains) {
                            std::vector<int> reference_places, grouped_places;
                            for (int cpu : reference.worker_cpus) if (domain_of(cores, cpu) == domain) reference_places.push_back(cpu);
                            for (int cpu : grouped.worker_cpus) if (domain_of(cores, cpu) == domain) grouped_places.push_back(cpu);
                            CHECK_EQ(grouped_places, reference_places);
                        }
                        // every worker may run on its place, and with cache-domain affinity on its whole domain
                        for (int worker = 0; worker < worker_count; ++worker) {
                            const std::vector<int> &allowed = grouped.worker_affinities[static_cast<size_t>(worker)];
                            const int cpu = grouped.worker_cpus[static_cast<size_t>(worker)];
                            CHECK(std::find(allowed.begin(), allowed.end(), cpu) != allowed.end());
                            for (int other : allowed) CHECK_EQ(domain_of(cores, other), domain_of(cores, cpu));
                        }
                        // the domains' shares ascend with the worker index, so the maps dealt along the domains are
                        // the maps dealt along the worker index: those of a pool that does not pin
                        for (int worker = 1; worker < worker_count; ++worker) {
                            CHECK(grouped.worker_shares[static_cast<size_t>(worker - 1)].start
                                  <= grouped.worker_shares[static_cast<size_t>(worker)].start);
                        }
                        struct Maps {
                            int map_count, shard, shard_count;
                        };
                        for (const Maps &maps : {Maps{128, 3, 8}, Maps{16, 0, 1}, Maps{7, 0, 1}}) {
                            const std::vector<spc::CacheDomainShare> along_domains = spc::dedicated_map_shares(
                                grouped.worker_shares, worker_count, maps.map_count, maps.shard, maps.shard_count);
                            const std::vector<spc::CacheDomainShare> along_index =
                                spc::dedicated_map_shares({}, worker_count, maps.map_count, maps.shard, maps.shard_count);
                            REQUIRE(along_domains.size() == along_index.size());
                            for (size_t worker = 0; worker < along_index.size(); ++worker) {
                                CHECK_EQ(along_domains[worker].start, along_index[worker].start);
                                CHECK_EQ(along_domains[worker].end, along_index[worker].end);
                            }
                        }
                    }
                }
            }
        }
    }
    CHECK(plans_that_differ > plans / 4);  // with more than one domain and more than one worker the order is another
    // the second rank of a cluster node: the first 10 workers in its 2-core piece, then 34, 34, 33 and 17
    const std::vector<spc::CpuCore> second = spc::rank_core_share(node, 4, 1);
    const spc::WorkerPinningPlan plan = spc::plan_worker_pinning(second, 128, spc::DriverCore::shared, spc::WorkerAffinity::cache_domain,
                                                                 spc::WorkerSpread::reference, spc::WorkerOrder::by_cache_domain);
    std::vector<int> run_lengths;
    for (size_t worker = 0; worker < plan.worker_cpus.size(); ++worker) {
        if (worker == 0 || domain_of(second, plan.worker_cpus[worker]) != domain_of(second, plan.worker_cpus[worker - 1])) {
            run_lengths.push_back(0);
        }
        ++run_lengths.back();
    }
    CHECK_EQ(run_lengths, (std::vector<int>{10, 34, 34, 33, 17}));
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
