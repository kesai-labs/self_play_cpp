# Tests of sim/: the simulator's C tests (c_tests/) and the sim_api.h port.

# ---- The simulator's 16 C tests (c_tests/: the reference's tests/drive at the commit sim/drive came from, copied on
# 2026-11-25 when the repository stopped reading the reference's checkout; the five cases that needed a nuPlan scenario
# map went with that map) and ours: test_drive_carl_reward (the CaRL reward mode, 2026-11-27), test_drive_human_pose
# (human_pose_reward, 2026-12-09), test_drive_wrecks (wreck_clear_share, 2026-12-13), test_drive_car_options (the
# car's options, 2026-12-13) and test_drive_turn_gates (turn_gate_share, 2026-12-14). They compile sim/drive/drive.h by itself, without sim.c's fast paths, so they test
# the simulator's own functions; tests/env/test_fast_observations.cpp checks that the fast paths give the same bits.
# Flags of the reference's Makefile; the maps come from maps/carla (SPC_REPO_ROOT), and the tests write no files.
set(SPC_SIM_C_TESTS
    test_error
    test_drive_geometry
    test_drive_observations_rewards
    test_drive_goals
    test_drive_metrics
    test_drive_red_light
    test_drive_stop_sign
    test_drive_traffic_lights
    test_drive_dynamics
    test_drive_map_cache
    test_drive_idm
    test_drive_pdm
    test_drive_speed_limits
    test_drive_cosim_setters
    test_drive_pedestrians
    test_drive_env_smoke
    test_drive_carl_reward
    test_drive_human_pose
    test_drive_wrecks
    test_drive_car_options
    test_drive_turn_gates)
foreach(test_name IN LISTS SPC_SIM_C_TESTS)
    set(target_name sim_c_${test_name})
    add_executable(${target_name} "${CMAKE_CURRENT_SOURCE_DIR}/c_tests/${test_name}.c")
    target_include_directories(${target_name} PRIVATE "${CMAKE_SOURCE_DIR}")
    target_compile_definitions(${target_name} PRIVATE SPC_REPO_ROOT="${CMAKE_SOURCE_DIR}")
    target_compile_options(${target_name} PRIVATE -O0 -g -std=c99 -D_GNU_SOURCE -Wall -Wextra -Wno-unused-function
                           -Wno-unused-variable -Wno-unused-parameter -Wno-implicit-function-declaration -Werror)
    target_link_libraries(${target_name} PRIVATE m)
    add_test(NAME ${target_name} COMMAND ${target_name})
    set_tests_properties(${target_name} PROPERTIES LABELS "cpu" TIMEOUT 600)
    if(SPC_SANITIZER MATCHES "undefined")
        # Known simulator bugs (ubsan_simulator_suppressions.txt) are suppressed one by one: only bounds checks become
        # recoverable, and halt_on_error keeps every unsuppressed finding fatal.
        target_compile_options(${target_name} PRIVATE -fsanitize-recover=bounds)
        set_tests_properties(${target_name} PROPERTIES ENVIRONMENT
            "UBSAN_OPTIONS=suppressions=${CMAKE_CURRENT_SOURCE_DIR}/ubsan_simulator_suppressions.txt:halt_on_error=1:print_stacktrace=1")
    endif()
endforeach()

# ---- sim_api.h: layout, action tables, validation, partition, sub-env creation and failures, SimEnvConfig's recorded
# defaults. Label golden: writes tests/golden/sim/env_yaml_defaults.txt in the golden update mode
# (SPC_UPDATE_GOLDENS=1, tools/regenerate_goldens.sh).
spc_add_test(test_sim_api SOURCES test_sim_api.cpp LIBS spc_sim spc_base LABELS cpu parity golden)
target_compile_definitions(test_sim_api PRIVATE SPC_TEST_OUTPUT_DIR="${CMAKE_CURRENT_BINARY_DIR}/test_sim_api_output")
