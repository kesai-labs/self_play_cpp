// Bitwise parity of the observation, reward, terminal, truncation and mask streams, the env logs and the final
// environment metrics with the Python reference vector env (tests/golden/sim/trace_<case>.txt), through
// DriveWorker + sim_api.h directly and through the threaded EnvPool. The 8-map cases; the 128-map default config is
// in test_env_trace_parity_maps128.cpp (label slow).
#include "tests/env/trace_runner.hpp"

TEST_CASE(carla8_float32_drive_workers) { golden::check_trace_case("carla8_float32", false); }
TEST_CASE(carla8_float32_env_pool) { golden::check_trace_case("carla8_float32", true); }
TEST_CASE(carla8_float16_pinned_drive_workers) { golden::check_trace_case("carla8_float16_pinned", false); }
TEST_CASE(carla8_float16_pinned_env_pool) { golden::check_trace_case("carla8_float16_pinned", true); }
TEST_CASE(carla8_one_worker_drive_workers) { golden::check_trace_case("carla8_one_worker", false); }
TEST_CASE(carla8_one_worker_env_pool) { golden::check_trace_case("carla8_one_worker", true); }
TEST_CASE(carla8_six_workers_drive_workers) { golden::check_trace_case("carla8_six_workers", false); }
TEST_CASE(carla8_six_workers_env_pool) { golden::check_trace_case("carla8_six_workers", true); }
TEST_CASE(carla8_resample_drive_workers) { golden::check_trace_case("carla8_resample", false); }
TEST_CASE(carla8_resample_env_pool) { golden::check_trace_case("carla8_resample", true); }
