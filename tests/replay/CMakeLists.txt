# Tests of src/replay. Each test executable has its own scratch directory in the build tree (SPC_TEST_OUTPUT_DIR).
if(NOT TARGET spc_replay)
    return()
endif()
# The .bin reader and writer on every kind of fixture in the repository, and against the simulator's own loader.
spc_add_test(test_scenario_bin SOURCES test_scenario_bin.cpp LIBS spc_replay spc_sim spc_base LABELS cpu)
target_compile_definitions(test_scenario_bin PRIVATE
                           SPC_TEST_OUTPUT_DIR="${CMAKE_CURRENT_BINARY_DIR}/test_scenario_bin_output")
# The reference's replay mode with a single policy-controlled ego per scenario: what the tape environments must equal.
spc_add_test(test_replay_mode SOURCES test_replay_mode.cpp LIBS spc_replay spc_sim spc_base LABELS cpu)
target_compile_definitions(test_replay_mode PRIVATE
                           SPC_TEST_OUTPUT_DIR="${CMAKE_CURRENT_BINARY_DIR}/test_replay_mode_output")
# The scenario store: packing (NuRec scenes, the nuPlan city join), each tape against the reference's replayed agents,
# drop reasons, and the reader's checks on damaged files.
spc_add_test(test_replay_store SOURCES test_replay_store.cpp LIBS spc_replay spc_sim spc_base LABELS cpu)
target_compile_definitions(test_replay_store PRIVATE
                           SPC_TEST_OUTPUT_DIR="${CMAKE_CURRENT_BINARY_DIR}/test_replay_store_output")
# The packer on folders as the converters write them: the store directory, its report, the drop reasons, the tapes
# against the reference, thread independence, refusals, and the check of a store directory.
spc_add_test(test_replay_pack SOURCES test_replay_pack.cpp LIBS spc_replay spc_sim spc_io spc_base LABELS cpu)
target_compile_definitions(test_replay_pack PRIVATE
                           SPC_TEST_OUTPUT_DIR="${CMAKE_CURRENT_BINARY_DIR}/test_replay_pack_output")
# The tape environments (sim/replay_tape.h) against the reference's replay mode, bit for bit: observations, rewards,
# terminals, truncations, masks, agent states and logs, episode after episode; the at-fault option; scenario draws.
spc_add_test(test_replay_tape SOURCES test_replay_tape.cpp LIBS spc_replay spc_sim spc_io spc_base LABELS cpu)
target_compile_definitions(test_replay_tape PRIVATE
                           SPC_TEST_OUTPUT_DIR="${CMAKE_CURRENT_BINARY_DIR}/test_replay_tape_output")
