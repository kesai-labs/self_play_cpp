# Tests of src/env (and the end-to-end parity of sim/ + src/env with the recorded traces).
# Goldens: tests/golden/sim/ and tests/golden/eval/trace_*.txt (src/env/README.md, tests/golden/README.md). Label
# golden: the test writes its golden files in the golden update mode (SPC_UPDATE_GOLDENS=1,
# tools/regenerate_goldens.sh): the trace tests the recv and metric lines of the simulator traces.
# Tests that write files get their own scratch directory in the build tree (SPC_TEST_OUTPUT_DIR).
function(spc_add_env_test name)
    cmake_parse_arguments(ARG "" "TIMEOUT" "LABELS" ${ARGN})
    if(NOT ARG_TIMEOUT)
        set(ARG_TIMEOUT 300)
    endif()
    spc_add_test(${name} SOURCES ${name}.cpp LIBS spc_env LABELS ${ARG_LABELS} TIMEOUT ${ARG_TIMEOUT})
    target_compile_definitions(${name} PRIVATE SPC_TEST_OUTPUT_DIR="${CMAKE_CURRENT_BINARY_DIR}/${name}_output")
endfunction()

spc_add_env_test(test_numpy_rng LABELS cpu parity)
spc_add_env_test(test_float16 LABELS cpu parity)
spc_add_env_test(test_env_metrics LABELS cpu)
spc_add_env_test(test_futex_sequence LABELS cpu TIMEOUT 120)
spc_add_env_test(test_cpu_topology LABELS cpu)
spc_add_env_test(test_env_config LABELS cpu)
spc_add_env_test(test_drive_worker LABELS cpu)
# sim/fast_observations.h against the reference's observation functions, bit for bit
spc_add_env_test(test_fast_observations LABELS cpu parity)
spc_add_env_test(test_env_pool LABELS cpu)
# The tape workers of log-replay training (tape_worker.hpp) on a store packed from the fixtures of tests/replay.
if(TARGET spc_replay)
    spc_add_test(test_tape_worker SOURCES test_tape_worker.cpp LIBS spc_env spc_replay spc_io LABELS cpu)
    target_compile_definitions(test_tape_worker PRIVATE
                               SPC_TEST_OUTPUT_DIR="${CMAKE_CURRENT_BINARY_DIR}/test_tape_worker_output")
    # The env pool with tape workers beside its self-play workers (EnvPoolConfig::replay_workers_per_batch).
    spc_add_test(test_env_pool_replay SOURCES test_env_pool_replay.cpp LIBS spc_env spc_replay spc_io LABELS cpu
                 TIMEOUT 300)
    target_compile_definitions(test_env_pool_replay PRIVATE
                               SPC_TEST_OUTPUT_DIR="${CMAKE_CURRENT_BINARY_DIR}/test_env_pool_replay_output")
endif()
spc_add_env_test(test_simulator_peak LABELS cpu TIMEOUT 120)
spc_add_env_test(test_env_trace_parity LABELS cpu parity golden TIMEOUT 1800)
# YAML default config with 128 preloaded maps: about 30 s and 5 GB, so release only (no cpu label: the sanitizer
# presets skip it).
spc_add_env_test(test_env_trace_parity_maps128 LABELS parity slow golden TIMEOUT 900)

# Throughput measurement on the default config (not a test): see env_throughput.cpp.
spc_add_executable(env_throughput SOURCES env_throughput.cpp LIBS spc_env)
# What the scenes of a scenario store give an ego, and where goals lie in log replay and self-play (not a test): see
# replay_audit.cpp.
spc_add_executable(replay_audit SOURCES replay_audit.cpp LIBS spc_env spc_cosim)
# The eval workers (eval_worker.hpp, eval_pool.hpp) against the eval traces (tests/golden/eval/trace_*.txt). In the
# golden update mode it writes their reset, step and episode lines, under the header that test_eval_config
# (tests/eval) writes first.
spc_add_env_test(test_eval_trace_parity LABELS cpu parity golden TIMEOUT 900)
set_tests_properties(test_eval_trace_parity PROPERTIES DEPENDS test_eval_config)
