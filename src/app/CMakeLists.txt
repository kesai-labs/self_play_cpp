# app: the executables. spc_wandb (uploads a run folder to a wandb server) needs no GPU module; the trainer does.
if(TARGET spc_wandb_client)
    spc_add_executable(spc_wandb SOURCES wandb_main.cpp LIBS spc_wandb_client)
endif()
# spc_replay_pack: converted nuPlan and NuRec scenarios into the scenario store of log-replay training, and the
# check of a store (src/replay/replay_pack.hpp). Host only.
if(TARGET spc_replay)
    spc_add_executable(spc_replay_pack SOURCES replay_pack_main.cpp LIBS spc_replay)
endif()
if(NOT TARGET spc_ppo)
    return()
endif()
# spc_train: the trainer.
spc_add_executable(spc_train SOURCES main.cpp LIBS spc_ppo spc_comm)
# spc_bench: stage-by-stage timing of the update and of the inference pass on synthetic data.
spc_add_executable(spc_bench SOURCES bench_update.cpp bench_fp8.cpp LIBS spc_ppo spc_comm_single CUDA::cublasLt)
# spc_eval: the self-play evaluation of a trained run (src/eval/README.md).
spc_add_executable(spc_eval SOURCES eval_main.cpp LIBS spc_eval_runner spc_comm)
# The CARLA leaderboard agents' policy server (src/cosim): CPU only, one process per route.
if(TARGET spc_cosim)
    spc_add_executable(spc_cosim_server SOURCES cosim_server_main.cpp LIBS spc_cosim spc_comm_single)
    # The CARLA runs' replay pages and gallery (render_carla_obs_html.py of the reference).
    spc_add_executable(spc_cosim_pages SOURCES cosim_pages_main.cpp LIBS spc_cosim spc_comm_single)
    # nuPlan's planner's server (src/cosim): CPU only, one process per scenario.
    spc_add_executable(spc_nuplan_server SOURCES nuplan_server_main.cpp LIBS spc_cosim spc_comm_single)
endif()
# AlpaSim's driver and evaluation client (src/cosim/alpasim_grpc.hpp): only with the toolchain's gRPC.
if(TARGET spc_alpasim_grpc)
    spc_add_executable(spc_alpasim SOURCES alpasim_main.cpp LIBS spc_alpasim_grpc spc_comm_single)
endif()
