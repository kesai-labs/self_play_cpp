// Simulator throughput on the YAML default env config (128 maps preloaded, 1024 agents per worker), not a test:
//
//   env_throughput single  <steps>                 one DriveWorker on the calling thread
//   env_throughput pool    <workers> <recv count>  EnvPool with workers / 2 workers per batch, float16 transport
//   env_throughput peak    <workers> <seconds>     the simulator's ceiling: no worker ever waits (simulator_peak.hpp)
//   env_throughput tape    <store dir> <steps>     one TapeWorker of log-replay training on the calling thread: as
//                                                  many single-ego sub-environments as `single` has agents, on the
//                                                  scenarios of a store that spc_replay_pack wrote
//   [zero]                                          optional last argument: zero actions instead of random ones
//
// Prints agent steps per second (agents stepped / wall time, after a warm-up); `single` also prints what the
// float32 -> float16 pass of the transport costs per step and the mean number of valid slots per agent and
// observation block. `pool` and `peak` pin the workers when SPC_PIN_WORKERS is set (no reserved driver core), and
// `peak` lets them float in their cache domain when SPC_FLOAT_WORKERS is set as well and transports float32
// observations (no float16 pass) when SPC_FLOAT32_TRANSPORT is set. SPC_MAP_DIR replaces the config's map
// directory in every mode, SPC_NUM_MAPS=n takes the first n maps of it instead of 128 (with a directory of one map
// and n = 1: the cost of that map), and SPC_REFERENCE_OBSERVATIONS makes the workers of every mode compute observations
// with the reference's functions instead of sim/fast_observations.h. SPC_DEDICATED_MAPS=r/R makes the workers of
// `pool` and `peak` run with dedicated maps as rank r of R would (runtime.dedicated_maps). The maps are this
// repository's maps/ unless SPC_RESOURCE_ROOT names another root (resolve_resource_path).
// SPC_RED_LIGHT_LANES makes the workers of every mode count red lights by lane, as a training does by default
// (extensions.red_light_rule), instead of by line; with SPC_EGO_FOLLOWS_LOG the egos of `tape` replay their logs, so that
// they wait at lights and pass them as the logged drivers do.
// `tape` compares with `single`: both step one worker's rows on one thread, so the two times per row say what a
// replay row costs against a self-play row. SPC_REPLAY_WEIGHTS is extensions.log_replay_dataset_weights (unset:
// every scenario as likely as any other), SPC_AT_FAULT_ONLY sets log_replay_at_fault_collisions_only, and
// SPC_REPLAY_PLACE_ALL steps without the lean step (ReplaySettings::place_all_partners): what the lean step saves.
// `tape` also prints what opening the store took (replay_source_open maps every page of it), the time per step of
// each quarter of the run, the process's page faults and system time during the steps (no faults of the store: its
// pages are mapped), and how much of its memory is in transparent huge pages (run it with
// GLIBC_TUNABLES=glibc.malloc.hugetlb=1 to put the heap, and so the maps' tables, on them).
// Memory: about 5 GB for the map cache plus 5 MB per worker; `tape` holds the store's maps instead.
#include "env/drive_worker.hpp"
#include "env/env_pool.hpp"
#include "env/float16.hpp"
#include "env/simulator_peak.hpp"
#include "env/tape_worker.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <print>
#include <random>
#include <string>
#include <sys/resource.h>

namespace {

using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

// The YAML default env config, with the map directory from SPC_MAP_DIR when that is set.
SimEnvConfig benchmark_config() {
    SimEnvConfig config{};
    if (const char *map_dir = std::getenv("SPC_MAP_DIR")) {
        std::snprintf(config.map_dir, sizeof config.map_dir, "%s", map_dir);
    }
    if (const char *num_maps = std::getenv("SPC_NUM_MAPS")) {
        config.num_maps = std::atoi(num_maps);
        config.allow_map_subset = true;
    }
    return config;
}

bool reference_observations() {
    return std::getenv("SPC_REFERENCE_OBSERVATIONS") != nullptr;
}

int red_light_rule() {
    return std::getenv("SPC_RED_LIGHT_LANES") != nullptr ? SIM_RED_LIGHT_RULE_LANES : SIM_RED_LIGHT_RULE_LINES;
}

// SPC_DEDICATED_MAPS=r/R: dedicated maps as rank r of R (runtime.dedicated_maps)
void apply_dedicated_maps(spc::EnvPoolConfig &pool_config) {
    const char *text = std::getenv("SPC_DEDICATED_MAPS");
    if (text == nullptr) return;
    int shard_index = 0, shard_count = 0;
    if (std::sscanf(text, "%d/%d", &shard_index, &shard_count) != 2) {
        std::println(stderr, "SPC_DEDICATED_MAPS={} is not r/R", text);
        std::exit(2);
    }
    pool_config.dedicated_maps = true;
    pool_config.map_shard_index = shard_index;
    pool_config.map_shard_count = shard_count;
}

void fill_actions(std::vector<float> &actions, std::mt19937 &generator, bool zero) {
    std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
    for (float &action : actions) action = zero ? 0.0f : uniform(generator);
}

int run_single(int steps, bool zero_actions) {
    SimEnvConfig config = benchmark_config();
    std::vector<std::string> map_files = spc::list_map_files(config);
    spc::preload_map_cache(config, map_files);
    size_t rows = static_cast<size_t>(config.num_agents);
    std::vector<float> observations(rows * static_cast<size_t>(spc::observation_layout(config).row_float_count));
    std::vector<float> actions(rows * 2), rewards(rows);
    std::vector<unsigned char> terminals(rows), truncations(rows), masks(rows, 1);
    spc::DriveWorker *worker = spc::drive_worker_create(
        config, map_files, 42, std::nullopt,
        SimAgentBuffers{observations.data(), actions.data(), rewards.data(), terminals.data(), truncations.data(),
                        masks.data()},
        nullptr, reference_observations(), std::nullopt, red_light_rule());
    spc::drive_worker_reset(*worker, 1);
    std::mt19937 generator(7);
    SimLogValues log;
    for (int step = 0; step < 20; ++step) {
        fill_actions(actions, generator, zero_actions);
        spc::drive_worker_step(*worker, &log);
    }
    // The last four values of an observation row are the valid slot counts: lanes, boundaries, partners, traffic
    // controls. Their means say how much of the slot encoders' input is padding.
    const spc::ObservationLayout layout = spc::observation_layout(config);
    const size_t row_floats = static_cast<size_t>(layout.row_float_count);
    double count_sums[4] = {0.0, 0.0, 0.0, 0.0};
    double stepping_seconds = 0.0, conversion_seconds = 0.0;
    // the pool's workers cast their observations to float16 after every step (the transport buffer)
    std::vector<uint16_t> observations_float16(observations.size());
    for (int step = 0; step < steps; ++step) {
        fill_actions(actions, generator, zero_actions);  // not timed
        Clock::time_point start = Clock::now();
        spc::drive_worker_step(*worker, &log);
        stepping_seconds += seconds_since(start);
        start = Clock::now();
        spc::convert_float32_to_float16(observations.data(), observations_float16.data(), observations.size());
        conversion_seconds += seconds_since(start);
        for (size_t row = 0; row < rows; ++row) {
            const float *counts = &observations[(row + 1) * row_floats - 4];
            for (int block = 0; block < 4; ++block) count_sums[block] += counts[block];
        }
    }
    std::println("single worker, {} agents, {} steps, {} actions: {:.0f} agent steps/s ({:.3f} ms per step)",
                 config.num_agents, steps, zero_actions ? "zero" : "random",
                 static_cast<double>(steps) * static_cast<double>(config.num_agents) / stepping_seconds,
                 1000.0 * stepping_seconds / steps);
    std::println("float32 -> float16 pass over the {} values of a step: {:.3f} ms, {:.1f} % on top of the step",
                 observations.size(), 1000.0 * conversion_seconds / steps, 100.0 * conversion_seconds / stepping_seconds);
    const double row_steps = static_cast<double>(steps) * static_cast<double>(rows);
    std::println("mean valid slots per agent: lanes {:.1f} of {}, boundaries {:.1f} of {}, partners {:.1f} of {}, "
                 "traffic controls {:.2f} of {}",
                 count_sums[0] / row_steps, layout.lane_slot_count, count_sums[1] / row_steps,
                 layout.boundary_slot_count, count_sums[2] / row_steps, layout.partner_slot_count,
                 count_sums[3] / row_steps, layout.traffic_control_slot_count);
    spc::drive_worker_destroy(worker);
    spc::release_map_cache(config, map_files);
    return 0;
}

// The pages of the store's mapping by NUMA node, from /proc/self/numa_maps: "mapped=... N0=... N1=..." (the
// node a page lies on is the one where the page cache took it in, or where a copy of the store in tmpfs was written).
void print_store_nodes(const std::string &store_path) {
    std::FILE *file = std::fopen("/proc/self/numa_maps", "r");
    if (file == nullptr) return;
    std::string found;
    char line[4096];
    while (std::fgets(line, sizeof line, file) != nullptr) {
        const std::string text(line);
        if (text.find("file=" + store_path) == std::string::npos) continue;
        size_t start = 0;
        while (start < text.size()) {
            size_t end = text.find_first_of(" \n", start);
            if (end == std::string::npos) end = text.size();
            const std::string word = text.substr(start, end - start);
            const bool node_count = word.size() > 1 && word[0] == 'N' && word.find('=') != std::string::npos;
            if (word.starts_with("mapped=") || node_count) found += (found.empty() ? "" : " ") + word;
            start = end + 1;
        }
    }
    std::fclose(file);
    std::println("the store's pages by NUMA node: {}", found.empty() ? "not found in /proc/self/numa_maps" : found);
}

// The lines of /proc/self/smaps_rollup that say what the process has mapped and how much of it in huge pages.
void print_memory_lines() {
    std::FILE *file = std::fopen("/proc/self/smaps_rollup", "r");
    if (file == nullptr) return;
    std::string found;
    char line[256];
    while (std::fgets(line, sizeof line, file) != nullptr) {
        for (const char *key : {"Rss:", "Anonymous:", "AnonHugePages:", "FilePmdMapped:"}) {
            if (std::strncmp(line, key, std::strlen(key)) != 0) continue;
            char unit[16] = "";
            long long value = 0;
            if (std::sscanf(line + std::strlen(key), "%lld %15s", &value, unit) != 2) continue;
            found += std::format("{}{} {} {}", found.empty() ? "" : ", ", key, value, unit);
        }
    }
    std::fclose(file);
    std::println("memory of the process: {}", found);
}

// One tape worker on the calling thread, as run_single steps one DriveWorker.
int run_tape(const char *store_dir, int steps, bool zero_actions) {
    const SimEnvConfig config = benchmark_config();
    spc::ReplaySettings settings;
    settings.store_dir = store_dir;
    if (const char *weights = std::getenv("SPC_REPLAY_WEIGHTS")) settings.dataset_weights = weights;
    settings.at_fault_collisions_only = std::getenv("SPC_AT_FAULT_ONLY") != nullptr;
    settings.place_all_partners = std::getenv("SPC_REPLAY_PLACE_ALL") != nullptr;
    settings.ego_follows_log = std::getenv("SPC_EGO_FOLLOWS_LOG") != nullptr;
    settings.red_light_rule = red_light_rule();
    spc::ReplaySource *source = spc::replay_source_open(config, settings);
    std::println("{}", spc::describe_replay_source(*source));
    std::println("{}", spc::describe_replay_source_load(*source));
    print_store_nodes(source->store_path);
    const spc::ObservationLayout layout = spc::observation_layout(config);
    const size_t rows = static_cast<size_t>(config.num_agents);
    const size_t row_floats = static_cast<size_t>(layout.row_float_count);
    std::vector<float> observations(rows * row_floats);
    std::vector<float> actions(rows * 2), rewards(rows);
    std::vector<unsigned char> terminals(rows), truncations(rows), masks(rows, 1);
    spc::TapeWorker *worker = spc::tape_worker_create(
        *source, 42,
        SimAgentBuffers{observations.data(), actions.data(), rewards.data(), terminals.data(), truncations.data(),
                        masks.data()},
        nullptr, reference_observations());
    spc::tape_worker_reset(*worker, 1);
    std::mt19937 generator(7);
    SimLogValues log;
    SimTapeStats step_stats{};
    for (int step = 0; step < 20; ++step) {
        fill_actions(actions, generator, zero_actions);
        spc::tape_worker_step(*worker, &log, &step_stats);
    }
    double count_sums[4] = {0.0, 0.0, 0.0, 0.0};
    double stepping_seconds = 0.0, conversion_seconds = 0.0, masked_rows = 0.0;
    double quarter_seconds[4] = {0.0, 0.0, 0.0, 0.0};
    uint64_t episodes = 0, ego_steps = 0, partner_steps = 0, lean_steps = 0, blameless_collisions = 0;
    std::vector<uint16_t> observations_float16(observations.size());
    rusage usage_before{};
    getrusage(RUSAGE_SELF, &usage_before);
    for (int step = 0; step < steps; ++step) {
        fill_actions(actions, generator, zero_actions);  // not timed
        Clock::time_point start = Clock::now();
        spc::tape_worker_step(*worker, &log, &step_stats);
        const double step_seconds = seconds_since(start);
        stepping_seconds += step_seconds;
        quarter_seconds[static_cast<size_t>(4 * static_cast<int64_t>(step) / steps)] += step_seconds;
        start = Clock::now();
        spc::convert_float32_to_float16(observations.data(), observations_float16.data(), observations.size());
        conversion_seconds += seconds_since(start);
        episodes += step_stats.episodes;
        ego_steps += step_stats.steps;
        partner_steps += step_stats.partner_steps;
        lean_steps += step_stats.lean_steps;
        blameless_collisions += step_stats.blameless_collisions;
        for (size_t row = 0; row < rows; ++row) {
            const float *counts = &observations[(row + 1) * row_floats - 4];
            for (int block = 0; block < 4; ++block) count_sums[block] += counts[block];
            masked_rows += masks[row] == 0;
        }
    }
    rusage usage_after{};
    getrusage(RUSAGE_SELF, &usage_after);
    const auto seconds_of = [](const timeval &time) {
        return static_cast<double>(time.tv_sec) + 1e-6 * static_cast<double>(time.tv_usec);
    };
    const double row_steps = static_cast<double>(steps) * static_cast<double>(rows);
    std::println("single tape worker, {} sub-environments, {} steps, {} actions: {:.0f} rows/s ({:.3f} ms per step)",
                 rows, steps, zero_actions ? "zero" : "random", row_steps / stepping_seconds,
                 1000.0 * stepping_seconds / steps);
    // the quarters hold steps / 4 steps each up to rounding; the loop's faults and CPU time include the untimed
    // parts (the actions, the float16 pass, the sums)
    std::println("ms per step by quarter of the run: {:.3f}, {:.3f}, {:.3f}, {:.3f}; in the loop {} minor and {} major "
                 "page faults, {:.2f} s of user and {:.2f} s of system time",
                 4000.0 * quarter_seconds[0] / steps, 4000.0 * quarter_seconds[1] / steps,
                 4000.0 * quarter_seconds[2] / steps, 4000.0 * quarter_seconds[3] / steps,
                 usage_after.ru_minflt - usage_before.ru_minflt, usage_after.ru_majflt - usage_before.ru_majflt,
                 seconds_of(usage_after.ru_utime) - seconds_of(usage_before.ru_utime),
                 seconds_of(usage_after.ru_stime) - seconds_of(usage_before.ru_stime));
    std::println("float32 -> float16 pass over the {} values of a step: {:.3f} ms, {:.1f} % on top of the step",
                 observations.size(), 1000.0 * conversion_seconds / steps,
                 100.0 * conversion_seconds / stepping_seconds);
    // a row that resets its sub-environment (the switch to the next scenario) is not a simulated step
    std::println("of the rows: {:.1f} % simulated steps ({:.1f} % of them lean), {:.1f} % with mask 0; {} episodes "
                 "begun, {:.1f} simulated steps per episode, {:.1f} replayed agents per simulated step, {} episodes "
                 "ended as not at fault",
                 100.0 * static_cast<double>(ego_steps) / row_steps,
                 100.0 * static_cast<double>(lean_steps) / static_cast<double>(std::max<uint64_t>(ego_steps, 1)),
                 100.0 * masked_rows / row_steps, episodes,
                 static_cast<double>(ego_steps) / static_cast<double>(std::max<uint64_t>(episodes, 1)),
                 static_cast<double>(partner_steps) / static_cast<double>(std::max<uint64_t>(ego_steps, 1)),
                 blameless_collisions);
    std::println("mean valid slots per row: lanes {:.1f} of {}, boundaries {:.1f} of {}, partners {:.1f} of {}, "
                 "traffic controls {:.2f} of {}",
                 count_sums[0] / row_steps, layout.lane_slot_count, count_sums[1] / row_steps,
                 layout.boundary_slot_count, count_sums[2] / row_steps, layout.partner_slot_count,
                 count_sums[3] / row_steps, layout.traffic_control_slot_count);
    print_memory_lines();
    spc::tape_worker_destroy(worker);
    spc::replay_source_close(source);
    return 0;
}

int run_pool(int worker_count, int recv_count, bool zero_actions) {
    SimEnvConfig config = benchmark_config();
    spc::EnvPoolConfig pool_config;
    pool_config.worker_count = worker_count;
    pool_config.workers_per_batch = std::max(worker_count / 2, 1);
    pool_config.seed = 42;
    pool_config.observations_float16 = true;
    pool_config.pin_workers = std::getenv("SPC_PIN_WORKERS") != nullptr;
    pool_config.reserve_driver_core = false;
    pool_config.reference_observations = reference_observations();
    pool_config.red_light_rule = red_light_rule();
    apply_dedicated_maps(pool_config);
    Clock::time_point create_start = Clock::now();
    spc::EnvPool *pool = spc::env_pool_create(config, pool_config);
    std::println("pool of {} workers created in {:.1f} s (pin_workers {})", worker_count, seconds_since(create_start),
                 pool_config.pin_workers);
    spc::env_pool_async_reset(pool, 1);
    std::vector<float> actions(static_cast<size_t>(spc::env_pool_batch_agent_count(pool)) * 2);
    std::mt19937 generator(7);
    auto exchange = [&] {
        spc::EnvBatch batch = spc::env_pool_recv(pool);
        fill_actions(actions, generator, zero_actions);
        spc::env_pool_send(pool, actions.data());
        return batch.agent_row_count;
    };
    for (int recv = 0; recv < 2 * (worker_count / pool_config.workers_per_batch) * 10; ++recv) exchange();
    Clock::time_point start = Clock::now();
    double agent_steps = 0.0;
    for (int recv = 0; recv < recv_count; ++recv) agent_steps += exchange();
    double seconds = seconds_since(start);
    std::println("pool, {} workers x {} agents, {} recvs, {} actions: {:.0f} agent steps/s",
                 worker_count, config.num_agents, recv_count, zero_actions ? "zero" : "random", agent_steps / seconds);
    spc::env_pool_destroy(pool);
    return 0;
}

int run_peak(int worker_count, double seconds) {
    SimEnvConfig config = benchmark_config();
    spc::EnvPoolConfig pool_config;
    pool_config.worker_count = worker_count;
    pool_config.seed = 42;
    pool_config.observations_float16 = std::getenv("SPC_FLOAT32_TRANSPORT") == nullptr;
    pool_config.pin_workers = std::getenv("SPC_PIN_WORKERS") != nullptr;
    pool_config.reserve_driver_core = false;
    pool_config.workers_float_in_cache_domain = std::getenv("SPC_FLOAT_WORKERS") != nullptr;
    pool_config.reference_observations = reference_observations();
    pool_config.red_light_rule = red_light_rule();
    apply_dedicated_maps(pool_config);
    spc::SimulatorPeak peak = spc::measure_simulator_peak(config, pool_config, 0.2 * seconds, seconds);
    std::println("simulator peak, {} workers x {} agents on {} CPUs (pin_workers {}, float {}, float16 {}): {:.0f} agent "
                 "steps/s, {:.3f} ms per worker step, CPU utilisation {:.1f} %",
                 worker_count, config.num_agents, peak.usable_cpu_count, pool_config.pin_workers,
                 pool_config.workers_float_in_cache_domain, pool_config.observations_float16,
                 peak.agent_steps_per_second,
                 1000.0 * peak.measured_seconds * worker_count / static_cast<double>(peak.worker_steps),
                 100.0 * peak.cpu_utilization);
    return 0;
}

}  // namespace

int main(int argc, char **argv) {
    bool zero_actions = argc > 1 && std::strcmp(argv[argc - 1], "zero") == 0;
    if (argc >= 3 && std::strcmp(argv[1], "single") == 0) return run_single(std::atoi(argv[2]), zero_actions);
    if (argc >= 4 && std::strcmp(argv[1], "pool") == 0) {
        return run_pool(std::atoi(argv[2]), std::atoi(argv[3]), zero_actions);
    }
    if (argc >= 4 && std::strcmp(argv[1], "peak") == 0) return run_peak(std::atoi(argv[2]), std::atof(argv[3]));
    if (argc >= 4 && std::strcmp(argv[1], "tape") == 0) return run_tape(argv[2], std::atoi(argv[3]), zero_actions);
    std::println(stderr,
                 "usage: {} single <steps> [zero] | pool <workers> <recv count> [zero] | peak <workers> <seconds> | "
                 "tape <store dir> <steps> [zero]",
                 argv[0]);
    return 2;
}
