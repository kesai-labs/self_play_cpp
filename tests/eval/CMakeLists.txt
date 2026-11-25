# eval/: the evaluation jobs' scripts, the co-simulation agents and their Python helpers (eval/README.md), and the
# C++ self-play evaluation's tests (src/eval).

# ---- eval/'s own tests (pytest): the tests of the tidy scripts and of what this repository changed (eval/tests/spc,
# eval/tests/cosim), in the toolchain's Python environment (tools/run_eval_tests.sh, tools/setup_toolchain.sh python;
# exit code 77 = no such environment, the test is skipped). Not in sanitizer builds: no code of this build runs in
# them.
if(NOT SPC_SANITIZER)
    add_test(NAME eval_python_tests
             COMMAND "${CMAKE_SOURCE_DIR}/tools/run_eval_tests.sh")
    set_tests_properties(eval_python_tests PROPERTIES
        LABELS "gpu;parity" TIMEOUT 900 SKIP_RETURN_CODE 77 RESOURCE_LOCK gpu
        WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
    set(eval_test_environment "")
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
