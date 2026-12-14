# The C++ co-simulation (src/cosim). Goldens: tests/golden/cosim/, nuplan/ and alpasim/ (the reference's, from the
# tools/export_*_goldens.py exporters until 2026-11-25, git history; tests/golden/README.md) and alpasim_route/ (the
# reference's, from tools/make_alpasim_route_goldens.py). Label golden: the test writes its golden files in the golden
# update mode (SPC_UPDATE_GOLDENS=1, tools/regenerate_goldens.sh).
if(NOT TARGET spc_cosim)
    return()
endif()
spc_add_test(test_cosim_policy SOURCES test_cosim_policy.cpp LIBS spc_cosim spc_comm_single LABELS cpu parity golden)
target_compile_definitions(test_cosim_policy PRIVATE SPC_TEST_OUTPUT_DIR="${CMAKE_CURRENT_BINARY_DIR}/test_cosim_policy_output")
spc_add_test(test_cosim_shadow SOURCES test_cosim_shadow.cpp LIBS spc_cosim spc_comm_single LABELS cpu parity golden
             TIMEOUT 600)
target_compile_definitions(test_cosim_shadow PRIVATE SPC_TEST_OUTPUT_DIR="${CMAKE_CURRENT_BINARY_DIR}/test_cosim_shadow_output")
spc_add_test(test_cosim_pages SOURCES test_cosim_pages.cpp LIBS spc_cosim spc_comm_single LABELS cpu parity golden)
target_compile_definitions(test_cosim_pages PRIVATE SPC_TEST_OUTPUT_DIR="${CMAKE_CURRENT_BINARY_DIR}/test_cosim_pages_output")
spc_add_test(test_cosim_goals SOURCES test_cosim_goals.cpp LIBS spc_cosim spc_comm_single LABELS cpu parity)
spc_add_test(test_cosim_route_lanes SOURCES test_cosim_route_lanes.cpp LIBS spc_cosim spc_comm_single LABELS cpu)
spc_add_test(test_cosim_pedals SOURCES test_cosim_pedals.cpp LIBS spc_cosim spc_comm_single LABELS cpu parity)
spc_add_test(test_cosim_bridge SOURCES test_cosim_bridge.cpp LIBS spc_cosim spc_comm_single LABELS cpu parity)
spc_add_test(test_cosim_segment_grid SOURCES test_cosim_segment_grid.cpp LIBS spc_cosim spc_comm_single LABELS cpu parity)
spc_add_test(test_nuplan_bicycle SOURCES test_nuplan_bicycle.cpp LIBS spc_cosim spc_comm_single LABELS cpu parity)
spc_add_test(test_nuplan_bridge SOURCES test_nuplan_bridge.cpp LIBS spc_cosim spc_comm_single LABELS cpu parity)
target_compile_definitions(test_nuplan_bridge PRIVATE SPC_TEST_OUTPUT_DIR="${CMAKE_CURRENT_BINARY_DIR}/test_nuplan_bridge_output")
spc_add_test(test_nuplan_pages SOURCES test_nuplan_pages.cpp LIBS spc_cosim spc_comm_single LABELS cpu parity golden)
target_compile_definitions(test_nuplan_pages PRIVATE SPC_TEST_OUTPUT_DIR="${CMAKE_CURRENT_BINARY_DIR}/test_nuplan_pages_output")
# it renders from pages_input/obs_html/page_data.json, which eval/tests/spc/test_nuplan_page_data.py writes in the
# golden update mode
set_tests_properties(test_nuplan_pages PROPERTIES DEPENDS eval_python_tests)
# one case runs spc_cosim_pages --nuplan itself: the job scripts' command line
if(TARGET spc_cosim_pages)
    target_compile_definitions(test_nuplan_pages PRIVATE SPC_COSIM_PAGES_BINARY="$<TARGET_FILE:spc_cosim_pages>")
    add_dependencies(test_nuplan_pages spc_cosim_pages)
endif()
spc_add_test(test_nuplan_planner SOURCES test_nuplan_planner.cpp LIBS spc_cosim spc_comm_single LABELS cpu parity golden
             TIMEOUT 900)
target_compile_definitions(test_nuplan_planner PRIVATE SPC_TEST_OUTPUT_DIR="${CMAKE_CURRENT_BINARY_DIR}/test_nuplan_planner_output")
spc_add_test(test_alpasim_bridge SOURCES test_alpasim_bridge.cpp LIBS spc_cosim spc_comm_single LABELS cpu parity)
spc_add_test(test_alpasim_driver SOURCES test_alpasim_driver.cpp LIBS spc_cosim spc_comm_single LABELS cpu parity golden
             TIMEOUT 900)
target_compile_definitions(test_alpasim_driver PRIVATE SPC_TEST_OUTPUT_DIR="${CMAKE_CURRENT_BINARY_DIR}/test_alpasim_driver_output")
spc_add_test(test_alpasim_eval SOURCES test_alpasim_eval.cpp LIBS spc_cosim spc_comm_single LABELS cpu parity golden)
target_compile_definitions(test_alpasim_eval PRIVATE SPC_TEST_OUTPUT_DIR="${CMAKE_CURRENT_BINARY_DIR}/test_alpasim_eval_output")
spc_add_test(test_alpasim_pages SOURCES test_alpasim_pages.cpp LIBS spc_cosim spc_comm_single LABELS cpu parity golden)
target_compile_definitions(test_alpasim_pages PRIVATE SPC_TEST_OUTPUT_DIR="${CMAKE_CURRENT_BINARY_DIR}/test_alpasim_pages_output")
# likewise from the page_data.json that eval/tests/spc/test_alpasim_page_data.py writes in the golden update mode
set_tests_properties(test_alpasim_pages PROPERTIES DEPENDS eval_python_tests)
if(TARGET spc_cosim_pages)  # one case runs spc_cosim_pages --alpasim itself: the job script's command line
    target_compile_definitions(test_alpasim_pages PRIVATE SPC_COSIM_PAGES_BINARY="$<TARGET_FILE:spc_cosim_pages>")
    add_dependencies(test_alpasim_pages spc_cosim_pages)
endif()
spc_add_test(test_alpasim_service SOURCES test_alpasim_service.cpp LIBS spc_cosim spc_comm_single LABELS cpu parity)
target_compile_definitions(test_alpasim_service PRIVATE SPC_TEST_OUTPUT_DIR="${CMAKE_CURRENT_BINARY_DIR}/test_alpasim_service_output")
if(TARGET spc_alpasim_grpc)  # AlpaSim's gRPC side: only with the toolchain's gRPC (src/cosim/CMakeLists.txt)
    spc_add_test(test_alpasim_grpc SOURCES test_alpasim_grpc.cpp LIBS spc_alpasim_grpc spc_comm_single LABELS cpu)
    target_compile_definitions(test_alpasim_grpc PRIVATE SPC_TEST_OUTPUT_DIR="${CMAKE_CURRENT_BINARY_DIR}/test_alpasim_grpc_output")
    if(TARGET spc_alpasim)  # one case runs spc_alpasim itself: its command line
        target_compile_definitions(test_alpasim_grpc PRIVATE SPC_ALPASIM_BINARY="$<TARGET_FILE:spc_alpasim>")
        add_dependencies(test_alpasim_grpc spc_alpasim)
    endif()
endif()
# Development tool: a recorded CARLA route through the C++ shadow ego with the reference server's actions.
spc_add_executable(cosim_recording_probe SOURCES cosim_recording_probe.cpp LIBS spc_cosim spc_comm_single)
# Development tool: recorded AlpaSim rollouts through the C++ driver with a run's own network, against the logged
# driver's commands.
spc_add_executable(alpasim_trace_probe SOURCES alpasim_trace_probe.cpp LIBS spc_cosim spc_comm_single)
