if(NOT TARGET spc_ppo)
    return()
endif()
# Needs tests/golden_large/policy_full.safetensors; tools/export_policy_goldens.py full creates it.
spc_add_test(test_ppo_update SOURCES test_ppo_update.cpp LIBS spc_ppo spc_comm_single LABELS gpu parity)
spc_add_test(test_ppo_kernels SOURCES test_ppo_kernels.cpp LIBS spc_ppo spc_comm_single LABELS gpu parity)
