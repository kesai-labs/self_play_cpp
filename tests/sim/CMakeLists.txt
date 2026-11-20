# Tests of sim/: the reference simulator's own C tests and the sim_api.h port.

# ---- The 16 reference C tests (PufferDrive tests/drive/Makefile, UNIT_SRCS), compiled unchanged from the
# reference checkout against our verbatim copy in sim/drive/: their fixture includes
# "opengigaflow/ocean/drive/drive.h", which resolves through a build-tree directory whose opengigaflow/ocean/drive
# links to sim/drive (the reference root itself is not on the include path). Same flags as the Makefile; they read
# maps by paths relative to the reference root, so that is their working directory (they write no files).
set(SPC_REFERENCE_DRIVE_TESTS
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
    test_drive_env_smoke)
set(SPC_REFERENCE_DRIVE_INCLUDE "${CMAKE_CURRENT_BINARY_DIR}/reference_drive_include")
file(MAKE_DIRECTORY "${SPC_REFERENCE_DRIVE_INCLUDE}/opengigaflow/ocean")
file(CREATE_LINK "${CMAKE_SOURCE_DIR}/sim/drive" "${SPC_REFERENCE_DRIVE_INCLUDE}/opengigaflow/ocean/drive" SYMBOLIC)
foreach(test_name IN LISTS SPC_REFERENCE_DRIVE_TESTS)
    set(target_name sim_reference_${test_name})
    add_executable(${target_name} "${SPC_REFERENCE_ROOT}/tests/drive/${test_name}.c")
    target_include_directories(${target_name} PRIVATE "${SPC_REFERENCE_DRIVE_INCLUDE}")
    target_compile_options(${target_name} PRIVATE -O0 -g -std=c99 -D_GNU_SOURCE -Wall -Wextra -Wno-unused-function
                           -Wno-unused-variable -Wno-unused-parameter -Wno-implicit-function-declaration -Werror)
    target_link_libraries(${target_name} PRIVATE m)
    add_test(NAME ${target_name} COMMAND ${target_name})
    set_tests_properties(${target_name} PROPERTIES
        LABELS "cpu;parity"
        TIMEOUT 600
        WORKING_DIRECTORY "${SPC_REFERENCE_ROOT}")
    if(SPC_SANITIZER MATCHES "undefined")
        # Known reference bugs (ubsan_reference_suppressions.txt) are suppressed one by one: only bounds checks become
        # recoverable, and halt_on_error keeps every unsuppressed finding fatal.
        target_compile_options(${target_name} PRIVATE -fsanitize-recover=bounds)
        set_tests_properties(${target_name} PROPERTIES ENVIRONMENT
            "UBSAN_OPTIONS=suppressions=${CMAKE_CURRENT_SOURCE_DIR}/ubsan_reference_suppressions.txt:halt_on_error=1:print_stacktrace=1")
    endif()
endforeach()

# ---- sim_api.h: layout, action tables, validation, partition, sub-env creation and failures, SimEnvConfig vs YAML.
spc_add_test(test_sim_api SOURCES test_sim_api.cpp LIBS spc_sim spc_base LABELS cpu parity)
target_compile_definitions(test_sim_api PRIVATE SPC_TEST_OUTPUT_DIR="${CMAKE_CURRENT_BINARY_DIR}/test_sim_api_output")

# ---- sim/drive must stay byte-identical to the reference commit (tools/check_sim_drift.sh, read-only git calls).
add_test(NAME sim_drift_check COMMAND "${CMAKE_SOURCE_DIR}/tools/check_sim_drift.sh" "${SPC_REFERENCE_ROOT}")
set_tests_properties(sim_drift_check PROPERTIES LABELS "cpu;parity" TIMEOUT 60)
