# app: the trainer executable spc_train.
if(NOT TARGET spc_ppo)
    return()
endif()
spc_add_executable(spc_train SOURCES main.cpp LIBS spc_ppo spc_comm)
# spc_bench: stage-by-stage timing of the update and of the inference pass on synthetic data.
spc_add_executable(spc_bench SOURCES bench_update.cpp LIBS spc_ppo spc_comm_single)
