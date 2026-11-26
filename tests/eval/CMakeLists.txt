# eval/: the evaluation jobs' scripts, the co-simulation agents and their Python helpers (eval/README.md), and the
# C++ self-play evaluation's tests (src/eval).

# ---- eval/'s own tests (pytest): the tests of the tidy scripts and of what this repository changed (eval/tests/spc,
# eval/tests/cosim), in the toolchain's Python environment (tools/run_eval_tests.sh, tools/setup_toolchain.sh python;
# exit code 77 = no such environment, the test is skipped). Not in sanitizer builds: no code of this build runs in
# them. Label golden: in the golden update mode (SPC_UPDATE_GOLDENS=1, tools/regenerate_goldens.sh) the Python tests
# write their golden files, among them tests/golden/wandb/ from the config goldens test_trainer_config writes.
if(NOT SPC_SANITIZER)
    add_test(NAME eval_python_tests
             COMMAND "${CMAKE_SOURCE_DIR}/tools/run_eval_tests.sh")
    set_tests_properties(eval_python_tests PROPERTIES
        LABELS "gpu;parity;golden" TIMEOUT 900 SKIP_RETURN_CODE 77 RESOURCE_LOCK gpu
        DEPENDS test_trainer_config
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

# ---- The C++ self-play evaluation (src/eval). Goldens: tests/golden/eval/ (the reference's, from
# tools/export_eval_goldens.py until 2026-11-25, git history; tests/golden/README.md). Label golden: the test writes its
# golden files in the golden update mode (SPC_UPDATE_GOLDENS=1, tools/regenerate_goldens.sh).
function(spc_add_eval_test name)
    cmake_parse_arguments(ARG "" "TIMEOUT" "LABELS;LIBS" ${ARGN})
    if(NOT ARG_TIMEOUT)
        set(ARG_TIMEOUT 300)
    endif()
    spc_add_test(${name} SOURCES ${name}.cpp LIBS ${ARG_LIBS} LABELS ${ARG_LABELS} TIMEOUT ${ARG_TIMEOUT})
    target_compile_definitions(${name} PRIVATE SPC_TEST_OUTPUT_DIR="${CMAKE_CURRENT_BINARY_DIR}/${name}_output")
endfunction()
# golden: writes the reports, tidy tables and gallery of tests/golden/eval/ from the trace episodes
spc_add_eval_test(test_eval_report LIBS spc_eval_report spc_eval_replay spc_env LABELS cpu parity golden)
set_tests_properties(test_eval_report PROPERTIES DEPENDS test_eval_trace_parity)
# golden: writes the setup lines of tests/golden/eval/trace_*.txt (test_eval_trace_parity then writes their outputs)
spc_add_eval_test(test_eval_config LIBS spc_eval_config LABELS cpu parity golden)
# golden: writes replay_rerun.txt's outputs, replay_page_tiny.html and replay_gallery/index.html
spc_add_eval_test(test_eval_replay LIBS spc_eval_replay LABELS cpu parity golden TIMEOUT 600)
set_tests_properties(test_eval_replay PROPERTIES DEPENDS test_eval_trace_parity)
# Development tool: the evaluation's policy against observations, logits and actions the reference recorded.
if(TARGET spc_eval_runner)
    spc_add_eval_test(test_eval_runner LIBS spc_eval_runner LABELS gpu parity TIMEOUT 600)
    spc_add_executable(eval_policy_probe SOURCES eval_policy_probe.cpp LIBS spc_eval_runner)
endif()
