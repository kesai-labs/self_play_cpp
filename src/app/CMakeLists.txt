# app: the executables. spc_wandb (uploads a run folder to a wandb server) needs no GPU module; the trainer does.
if(TARGET spc_wandb_client)
    spc_add_executable(spc_wandb SOURCES wandb_main.cpp LIBS spc_wandb_client)
endif()
if(NOT TARGET spc_ppo)
    return()
endif()
# spc_train: the trainer.
spc_add_executable(spc_train SOURCES main.cpp LIBS spc_ppo spc_comm)
# spc_bench: stage-by-stage timing of the update and of the inference pass on synthetic data.
spc_add_executable(spc_bench SOURCES bench_update.cpp LIBS spc_ppo spc_comm_single)
# spc_eval: the self-play evaluation of a trained run (src/eval/README.md).
spc_add_executable(spc_eval SOURCES eval_main.cpp LIBS spc_eval_runner spc_comm)
