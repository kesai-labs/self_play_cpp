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
spc_add_wandb_test(test_wandb_eval_result LABELS cpu)
# The trainer's side of the upload, with the real spc_wandb program as the follower; the evaluation report, also
# through the program's command line.
if(TARGET spc_wandb)
    spc_add_wandb_test(test_wandb_follower LABELS cpu)
    add_dependencies(test_wandb_follower spc_wandb)
    target_compile_definitions(test_wandb_follower PRIVATE SPC_WANDB_PROGRAM_FOR_TESTS="$<TARGET_FILE:spc_wandb>")
    spc_add_wandb_test(test_wandb_report LABELS cpu)
    add_dependencies(test_wandb_report spc_wandb)
    target_compile_definitions(test_wandb_report PRIVATE SPC_WANDB_PROGRAM_FOR_TESTS="$<TARGET_FILE:spc_wandb>")
endif()

# No launcher scripts are tested here any more: wandb work is never a Slurm job of its own (user, 2026-11-23). The
# trainer starts its uploader itself (test_wandb_follower), and an evaluation job reports its result at its end
# (eval/scripts/kesai/eval_then_report.sh and report_run_evals.sh, tested in eval/tests/spc; the report they call is
# `spc_wandb report`, test_wandb_report).
