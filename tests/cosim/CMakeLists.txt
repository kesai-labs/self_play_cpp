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
# Development tool: a recorded CARLA route through the C++ shadow ego with the reference server's actions.
spc_add_executable(cosim_recording_probe SOURCES cosim_recording_probe.cpp LIBS spc_cosim spc_comm_single)
