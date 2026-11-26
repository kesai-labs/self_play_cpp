// The trace parity of test_env_trace_parity.cpp for the YAML default config (128 training maps preloaded, float16
// transport, pinned workers with cache-domain map shares). Release only: building the 128 maps' geometry takes about
// 25 s and 5 GB, so this binary builds it once and keeps one cache reference for its lifetime; the runs' own
// preloads then only take references.
// Golden update mode: this test writes the recv and metric lines of its two cases (trace_runner.hpp).
#include "tests/env/trace_runner.hpp"

namespace {

void check(const char *case_name, bool through_env_pool) {
    golden::check_trace_case("test_env_trace_parity_maps128", case_name, through_env_pool);
}

void hold_map_cache_for_this_process(const std::string &case_name) {
    static bool held = false;
    if (held) return;
    golden::use_repository_maps();
    golden::TraceCase trace = golden::load_trace_case(case_name);
    std::vector<std::string> map_files = spc::list_map_files(trace.env_config);
    spc::preload_map_cache(trace.env_config, map_files);  // released by process exit
    held = true;
}

}  // namespace

TEST_CASE(default_maps128_env_pool) {
    hold_map_cache_for_this_process("default_maps128");
    check("default_maps128", true);
}

TEST_CASE(default_maps128_drive_workers) {
    hold_map_cache_for_this_process("default_maps128");
    check("default_maps128", false);
}

// One training worker exactly as the full runs have it (the YAML default config with nothing overridden: 1,024
// agents in sub-environments of up to 150, scenarios of 1,200 steps that the simulator restarts itself), for 1,350
// steps: every sub-environment passes the end of its first, randomly shortened scenario, the early ones also the
// end of a full-length one. The cases above stop after 160 steps of 96 agents.
TEST_CASE(default_scenario_end_env_pool) {
    hold_map_cache_for_this_process("default_scenario_end");
    check("default_scenario_end", true);
}

TEST_CASE(default_scenario_end_drive_workers) {
    hold_map_cache_for_this_process("default_scenario_end");
    check("default_scenario_end", false);
}
