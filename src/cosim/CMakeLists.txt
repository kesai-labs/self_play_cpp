# cosim: the co-simulations in C++: the CARLA agents' policy server (spc_cosim_server), the nuPlan planner's server
# (spc_nuplan_server) and the replay pages of both (spc_cosim_pages). See README.md for the map to the reference's
# Python (eval/opengigaflow/ocean/cosim). Runs the policy on the CPU; the GPU libraries come in through the parameter
# layout of src/policy only.
if(NOT TARGET spc_ppo OR NOT TARGET spc_eval_replay OR NOT TARGET spc_eval_config)
    return()
endif()
find_package(ZLIB REQUIRED)
spc_add_library(spc_cosim
    SOURCES
        cosim_bridge.cpp
        cosim_env.cpp
        cosim_goals.cpp
        cosim_ground_truth.cpp
        cosim_npz.cpp
        cosim_obs_replay.cpp
        cosim_pages.cpp
        cosim_pedals.cpp
        cosim_policy.cpp
        cosim_server.cpp
        cosim_shadow.cpp
        cosim_town.cpp
        nuplan_bicycle.cpp
        nuplan_bridge.cpp
        nuplan_pages.cpp
        nuplan_planner.cpp
        nuplan_server.cpp
    LIBS spc_ppo spc_env spc_eval_replay spc_eval_config spc_io ZLIB::ZLIB)
