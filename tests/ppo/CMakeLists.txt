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
# Two ranks under mpirun on one GPU; only with the MPI + NCCL backend (src/comm/mpi_nccl.cmake).
get_target_property(spc_comm_aliased_target spc_comm ALIASED_TARGET)
if(NOT spc_comm_aliased_target AND MPIEXEC_EXECUTABLE AND TARGET spc_train)
    spc_add_test(test_multi_rank SOURCES test_multi_rank.cpp LIBS spc_base LABELS gpu slow TIMEOUT 600)
    target_compile_definitions(test_multi_rank PRIVATE SPC_MPIEXEC="${MPIEXEC_EXECUTABLE}"
                                                       SPC_TRAIN_BINARY="$<TARGET_FILE:spc_train>")
    add_dependencies(test_multi_rank spc_train)
endif()
