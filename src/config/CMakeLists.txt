# config: reflection-driven configuration (reflect.hpp), the YAML subset reader, and the trainer's config structs.
# Waits for the simulator module because the env section is the struct in sim/sim_env_config.h.
if(NOT EXISTS "${CMAKE_SOURCE_DIR}/sim/sim_env_config.h")
    message(STATUS "config: sim/sim_env_config.h is missing, module skipped")
    return()
endif()
spc_add_library(spc_config SOURCES yaml_subset.cpp trainer_config.cpp LIBS spc_base)
