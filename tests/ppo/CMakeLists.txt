if(NOT TARGET spc_ppo)
    return()
endif()
# golden: in the golden update mode (SPC_UPDATE_GOLDENS=1, tools/regenerate_goldens.sh) test_ppo_update writes
# policy_small's loss, minibatch gradient and optimizer steps and the shared files' gradient group norms, after
# test_policy_parity wrote the forward outputs it starts from; test_ppo_kernels writes the advantages
spc_add_test(test_ppo_update SOURCES test_ppo_update.cpp LIBS spc_ppo spc_comm_single LABELS gpu parity golden)
set_tests_properties(test_ppo_update PROPERTIES DEPENDS test_policy_parity)
spc_add_test(test_ppo_kernels SOURCES test_ppo_kernels.cpp LIBS spc_ppo spc_comm_single LABELS gpu parity golden)
spc_add_test(test_checkpoint SOURCES test_checkpoint.cpp LIBS spc_ppo spc_comm_single LABELS cpu)
spc_add_test(test_ppo_epoch SOURCES test_ppo_epoch.cpp LIBS spc_ppo spc_comm_single LABELS gpu)
# Runs the real simulator on the eight evaluation maps (maps/carla).
# The large case needs 20 to 35 GB of free GPU memory and skips itself without them.
spc_add_test(test_chunking SOURCES test_chunking.cpp LIBS spc_ppo spc_comm_single LABELS gpu slow TIMEOUT 600)
# Runs the real trainer on the eight evaluation maps (maps/carla).
spc_add_test(test_trainer SOURCES test_trainer.cpp LIBS spc_ppo spc_comm_single LABELS gpu TIMEOUT 300)
# One case starts the trainer binary to see it refuse a checkpoint (a refusal ends the process).
if(TARGET spc_train)
    target_compile_definitions(test_trainer PRIVATE SPC_TRAIN_BINARY="$<TARGET_FILE:spc_train>")
    add_dependencies(test_trainer spc_train)
endif()
# Two cases train with wandb=true against an in-memory wandb server; the trainer starts the real spc_wandb for them.
if(TARGET spc_wandb)
    target_compile_definitions(test_trainer PRIVATE SPC_WANDB_PROGRAM_FOR_TESTS="$<TARGET_FILE:spc_wandb>")
    add_dependencies(test_trainer spc_wandb)
endif()
# The trainer with extensions.log_replay, on the eight evaluation maps and a scenario store packed from the fixtures
# of tests/replay. One case starts the trainer binary to read its start-up lines and its refusals, and one starts two
# ranks of it under mpirun where the build has MPI.
if(TARGET spc_replay)
    spc_add_test(test_trainer_log_replay SOURCES test_trainer_log_replay.cpp
                 LIBS spc_ppo spc_comm_single spc_replay spc_io LABELS gpu TIMEOUT 600)
    target_compile_definitions(test_trainer_log_replay PRIVATE
                               SPC_TEST_OUTPUT_DIR="${CMAKE_CURRENT_BINARY_DIR}/test_trainer_log_replay_output")
    if(TARGET spc_train)
        target_compile_definitions(test_trainer_log_replay PRIVATE SPC_TRAIN_BINARY="$<TARGET_FILE:spc_train>")
        add_dependencies(test_trainer_log_replay spc_train)
    endif()
endif()
# Two ranks under mpirun on one GPU; only with the MPI + NCCL backend (src/comm/mpi_nccl.cmake).
get_target_property(spc_comm_aliased_target spc_comm ALIASED_TARGET)
if(NOT spc_comm_aliased_target AND MPIEXEC_EXECUTABLE AND TARGET spc_train AND TARGET test_trainer_log_replay)
    # its two-rank case
    target_compile_definitions(test_trainer_log_replay PRIVATE SPC_MPIEXEC="${MPIEXEC_EXECUTABLE}")
endif()
if(NOT spc_comm_aliased_target AND MPIEXEC_EXECUTABLE AND TARGET spc_train)
    spc_add_test(test_multi_rank SOURCES test_multi_rank.cpp LIBS spc_base LABELS gpu slow TIMEOUT 600)
    target_compile_definitions(test_multi_rank PRIVATE SPC_MPIEXEC="${MPIEXEC_EXECUTABLE}"
                                                       SPC_TRAIN_BINARY="$<TARGET_FILE:spc_train>")
    add_dependencies(test_multi_rank spc_train)
endif()
