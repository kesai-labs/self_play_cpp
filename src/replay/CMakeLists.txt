# replay: the data side of log-replay training (README.md in this directory): the simulator's scenario files as C++
# data, and the packer that turns converted nuPlan and NuRec scenarios into the store the replay sub-environments
# read. Host C++ only.
spc_add_library(spc_replay
    SOURCES
        scenario_bin.cpp
        replay_store.cpp
        replay_pack.cpp
    LIBS spc_io spc_base spc_sim)
