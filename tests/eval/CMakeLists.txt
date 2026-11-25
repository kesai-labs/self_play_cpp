# eval/: the evaluation code of the reference (a Python package with its launchers), copied and adapted for this
# trainer's models. Nothing is compiled here; the two tests check the copy.

# ---- eval/ is what its inventory says: verbatim files byte-identical to the reference commit, the simulator headers
# byte-identical to sim/drive (tools/check_eval_drift.sh, read-only git calls).
add_test(NAME eval_drift_check COMMAND "${CMAKE_SOURCE_DIR}/tools/check_eval_drift.sh" "${SPC_REFERENCE_ROOT}")
set_tests_properties(eval_drift_check PROPERTIES LABELS "cpu;parity" TIMEOUT 120)

# ---- The copy's own tests (pytest): the reference's tests of the copied modules and the tests of what was changed
# for this trainer (eval/tests/spc). They need a Python environment that can run the package: the reference's
# .venv, used as it is (tools/run_eval_tests.sh; exit code 77 = no such environment, the test is skipped). Not in
# sanitizer builds: no code of this build runs in them.
if(NOT SPC_SANITIZER)
    add_test(NAME eval_python_tests
             COMMAND "${CMAKE_SOURCE_DIR}/tools/run_eval_tests.sh" "${SPC_REFERENCE_ROOT}/.venv/bin/python")
    set_tests_properties(eval_python_tests PROPERTIES
        LABELS "gpu;parity" TIMEOUT 900 SKIP_RETURN_CODE 77 RESOURCE_LOCK gpu
        WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
    # the reference checkout, from which tests/spc/test_reference_cosim.py (removed 2026-11-25; git history) puts the reference's CARLA server back
    set(eval_test_environment "SPC_REFERENCE_ROOT=${SPC_REFERENCE_ROOT}")
    # the C++ policy server of the CARLA agent, driven through its link (eval/tests/cosim/test_server_link.py)
    if(TARGET spc_cosim_server)
        list(APPEND eval_test_environment "SPC_COSIM_SERVER=$<TARGET_FILE:spc_cosim_server>")
    endif()
    # nuPlan's planner's server, whose settings check the planner runs (eval/tests/cosim/test_nuplan_planner.py)
    if(TARGET spc_nuplan_server)
        list(APPEND eval_test_environment "SPC_NUPLAN_SERVER=$<TARGET_FILE:spc_nuplan_server>")
    endif()
    set_tests_properties(eval_python_tests PROPERTIES ENVIRONMENT "${eval_test_environment}")
endif()

# ---- The C++ self-play evaluation (src/eval). Goldens: tests/golden/eval/, written by tools/export_eval_goldens.py (removed 2026-11-25; git history).
function(spc_add_eval_test name)
    cmake_parse_arguments(ARG "" "TIMEOUT" "LABELS;LIBS" ${ARGN})
    if(NOT ARG_TIMEOUT)
        set(ARG_TIMEOUT 300)
    endif()
    spc_add_test(${name} SOURCES ${name}.cpp LIBS ${ARG_LIBS} LABELS ${ARG_LABELS} TIMEOUT ${ARG_TIMEOUT})
    target_compile_definitions(${name} PRIVATE SPC_TEST_OUTPUT_DIR="${CMAKE_CURRENT_BINARY_DIR}/${name}_output")
endfunction()
spc_add_eval_test(test_eval_report LIBS spc_eval_report spc_eval_replay spc_env LABELS cpu parity)
spc_add_eval_test(test_eval_config LIBS spc_eval_config LABELS cpu parity)
spc_add_eval_test(test_eval_replay LIBS spc_eval_replay LABELS cpu parity TIMEOUT 600)
# Development tool: the evaluation's policy against observations, logits and actions the reference recorded.
if(TARGET spc_eval_runner)
    spc_add_eval_test(test_eval_runner LIBS spc_eval_runner LABELS gpu parity TIMEOUT 600)
    spc_add_executable(eval_policy_probe SOURCES eval_policy_probe.cpp LIBS spc_eval_runner)
endif()
