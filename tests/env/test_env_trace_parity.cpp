// Bitwise parity of the observation, reward, terminal, truncation and mask streams, the env logs and the final
// environment metrics with the trace goldens (tests/golden/sim/trace_<case>.txt; recorded from the Python reference's
// vector env, see trace_golden.hpp), through DriveWorker + sim_api.h directly and through the threaded EnvPool. The
// 8-map cases; the 128-map default config is in test_env_trace_parity_maps128.cpp (label slow).
// Golden update mode: this test writes the recv and metric lines of its cases (trace_runner.hpp).
#include "tests/env/trace_runner.hpp"

namespace {

void check(const char *case_name, bool through_env_pool) {
    golden::check_trace_case("test_env_trace_parity", case_name, through_env_pool);
}

}  // namespace

TEST_CASE(carla8_float32_drive_workers) { check("carla8_float32", false); }
TEST_CASE(carla8_float32_env_pool) { check("carla8_float32", true); }
TEST_CASE(carla8_float16_pinned_drive_workers) { check("carla8_float16_pinned", false); }
TEST_CASE(carla8_float16_pinned_env_pool) { check("carla8_float16_pinned", true); }
TEST_CASE(carla8_one_worker_drive_workers) { check("carla8_one_worker", false); }
TEST_CASE(carla8_one_worker_env_pool) { check("carla8_one_worker", true); }
TEST_CASE(carla8_six_workers_drive_workers) { check("carla8_six_workers", false); }
TEST_CASE(carla8_six_workers_env_pool) { check("carla8_six_workers", true); }
TEST_CASE(carla8_resample_drive_workers) { check("carla8_resample", false); }
TEST_CASE(carla8_resample_env_pool) { check("carla8_resample", true); }
