# env: everything between the simulator (sim/) and the trainer. See README.md for the map to the reference files.
spc_add_library(spc_env
    SOURCES
        cpu_topology.cpp
        drive_worker.cpp
        env_config.cpp
        env_metrics.cpp
        env_pool.cpp
        eval_pool.cpp
        eval_worker.cpp
        float16.cpp
        futex_sequence.cpp
        numpy_rng.cpp
        seed_chain.cpp
        simulator_peak.cpp
        tape_worker.cpp
    LIBS spc_base spc_sim)
