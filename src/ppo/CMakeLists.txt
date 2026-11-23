# ppo: the PPO update, the rollout buffer and the training loop.
# The library does not link a comm backend: executables choose spc_comm (trainer) or spc_comm_single (tests).
if(NOT TARGET spc_policy OR NOT TARGET spc_env OR NOT TARGET spc_config OR NOT TARGET spc_wandb_client)
    return()
endif()
spc_add_library(spc_ppo
    SOURCES
        checkpoint.cpp
        numa_binding.cpp
        policy_config.cpp
        ppo_epoch.cpp
        ppo_update.cpp
        rollout.cpp
        trainer.cpp
    LIBS spc_policy spc_env spc_config spc_wandb_client)
