# Tests of src/wandb. None of them needs the network or an API key: requests go to a stand-in server on 127.0.0.1
# (stand_in_server.hpp). They do start the system's curl program, which the uploader depends on.
# Every test executable gets its own scratch directory in the build tree (SPC_TEST_OUTPUT_DIR).
if(NOT TARGET spc_wandb_client)
    return()
endif()
function(spc_add_wandb_test name)
    cmake_parse_arguments(ARG "" "TIMEOUT" "LABELS" ${ARGN})
    if(NOT ARG_TIMEOUT)
        set(ARG_TIMEOUT 120)
    endif()
    spc_add_test(${name} SOURCES ${name}.cpp LIBS spc_wandb_client LABELS ${ARG_LABELS} TIMEOUT ${ARG_TIMEOUT})
    target_compile_definitions(${name} PRIVATE SPC_TEST_OUTPUT_DIR="${CMAKE_CURRENT_BINARY_DIR}/${name}_output")
endfunction()

spc_add_wandb_test(test_wandb_credentials LABELS cpu)
spc_add_wandb_test(test_wandb_http LABELS cpu)
spc_add_wandb_test(test_wandb_run_data LABELS cpu parity)
spc_add_wandb_test(test_wandb_api LABELS cpu)
spc_add_wandb_test(test_wandb_uploader LABELS cpu)
# The trainer's side of the upload, with the real spc_wandb program as the follower.
if(TARGET spc_wandb)
    spc_add_wandb_test(test_wandb_follower LABELS cpu)
    add_dependencies(test_wandb_follower spc_wandb)
    target_compile_definitions(test_wandb_follower PRIVATE SPC_WANDB_PROGRAM_FOR_TESTS="$<TARGET_FILE:spc_wandb>")
endif()

# tools/cluster_wandb_follow.sbatch without Slurm: one uploader per run folder, and a stop signal that reaches the
# uploaders and is waited for (stand-ins for srun and for the program).
add_test(NAME wandb_follow_launcher
         COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/test_follow_launcher.sh" "${CMAKE_SOURCE_DIR}"
                 "${CMAKE_CURRENT_BINARY_DIR}/follow_launcher_output")
set_tests_properties(wandb_follow_launcher PROPERTIES LABELS "cpu" TIMEOUT 120)

# tools/cluster_wandb_report.sbatch without Slurm: the upload first, the evaluations' report only after it succeeded,
# the exit code of what failed (stand-ins for the program and for the report script).
add_test(NAME wandb_report_job
         COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/test_report_job.sh" "${CMAKE_SOURCE_DIR}"
                 "${CMAKE_CURRENT_BINARY_DIR}/report_job_output")
set_tests_properties(wandb_report_job PROPERTIES LABELS "cpu" TIMEOUT 120)
