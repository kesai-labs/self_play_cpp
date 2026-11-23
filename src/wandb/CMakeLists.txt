# wandb: uploads a run's metrics and settings to a Weights & Biases server, and reports evaluation results into a
# run. The program is spc_wandb (src/app); the trainer starts it as a child process when `wandb` is set and never
# talks to the network itself.
# Host C++ only, no third-party library: requests go through the system's curl program.
# Module documentation: README.md in this directory.
if(NOT TARGET spc_config)
    return()
endif()
spc_add_library(spc_wandb_client
    SOURCES
        credentials.cpp
        eval_report.cpp
        eval_result.cpp
        follower.cpp
        http.cpp
        run_data.cpp
        uploader.cpp
        wandb_api.cpp
    LIBS spc_io spc_config)
