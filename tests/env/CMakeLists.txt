# Tests of src/env (and the end-to-end parity of sim/ + src/env against the Python reference).
# Goldens: tests/golden/sim/, written by tools/export_sim_goldens.py (removed 2026-11-25; git history) (see src/env/README.md).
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
spc_add_env_test(test_simulator_peak LABELS cpu TIMEOUT 120)
spc_add_env_test(test_env_trace_parity LABELS cpu parity TIMEOUT 1800)
# YAML default config with 128 preloaded maps: about 30 s and 5 GB, so release only (no cpu label: the sanitizer
# presets skip it).
spc_add_env_test(test_env_trace_parity_maps128 LABELS parity slow TIMEOUT 900)

# Throughput measurement on the default config (not a test): see env_throughput.cpp.
spc_add_executable(env_throughput SOURCES env_throughput.cpp LIBS spc_env)
# The eval workers (eval_worker.hpp, eval_pool.hpp) against the reference's eval loop: tests/golden/eval/, written by
# tools/export_eval_goldens.py (removed 2026-11-25; git history).
spc_add_env_test(test_eval_trace_parity LABELS cpu parity TIMEOUT 900)
