# The C++ co-simulation (src/cosim). Goldens: tests/golden/cosim/, written by tools/export_cosim_goldens.py.
if(NOT TARGET spc_cosim)
    return()
endif()
spc_add_test(test_cosim_policy SOURCES test_cosim_policy.cpp LIBS spc_cosim spc_comm_single LABELS cpu parity)
spc_add_test(test_cosim_shadow SOURCES test_cosim_shadow.cpp LIBS spc_cosim spc_comm_single LABELS cpu parity
             TIMEOUT 600)
target_compile_definitions(test_cosim_shadow PRIVATE SPC_TEST_OUTPUT_DIR="${CMAKE_CURRENT_BINARY_DIR}/test_cosim_shadow_output")
spc_add_test(test_cosim_pages SOURCES test_cosim_pages.cpp LIBS spc_cosim spc_comm_single LABELS cpu parity)
target_compile_definitions(test_cosim_pages PRIVATE SPC_TEST_OUTPUT_DIR="${CMAKE_CURRENT_BINARY_DIR}/test_cosim_pages_output")
spc_add_test(test_cosim_goals SOURCES test_cosim_goals.cpp LIBS spc_cosim spc_comm_single LABELS cpu parity)
spc_add_test(test_nuplan_bicycle SOURCES test_nuplan_bicycle.cpp LIBS spc_cosim spc_comm_single LABELS cpu parity)
spc_add_test(test_nuplan_bridge SOURCES test_nuplan_bridge.cpp LIBS spc_cosim spc_comm_single LABELS cpu parity)
target_compile_definitions(test_nuplan_bridge PRIVATE SPC_TEST_OUTPUT_DIR="${CMAKE_CURRENT_BINARY_DIR}/test_nuplan_bridge_output")
spc_add_test(test_nuplan_pages SOURCES test_nuplan_pages.cpp LIBS spc_cosim spc_comm_single LABELS cpu parity)
target_compile_definitions(test_nuplan_pages PRIVATE SPC_TEST_OUTPUT_DIR="${CMAKE_CURRENT_BINARY_DIR}/test_nuplan_pages_output")
# one case runs spc_cosim_pages --nuplan itself: the job scripts' command line
if(TARGET spc_cosim_pages)
    target_compile_definitions(test_nuplan_pages PRIVATE SPC_COSIM_PAGES_BINARY="$<TARGET_FILE:spc_cosim_pages>")
    add_dependencies(test_nuplan_pages spc_cosim_pages)
endif()
spc_add_test(test_nuplan_planner SOURCES test_nuplan_planner.cpp LIBS spc_cosim spc_comm_single LABELS cpu parity
             TIMEOUT 900)
target_compile_definitions(test_nuplan_planner PRIVATE SPC_TEST_OUTPUT_DIR="${CMAKE_CURRENT_BINARY_DIR}/test_nuplan_planner_output")
# Development tool: a recorded CARLA route through the C++ shadow ego with the reference server's actions.
spc_add_executable(cosim_recording_probe SOURCES cosim_recording_probe.cpp LIBS spc_cosim spc_comm_single)
