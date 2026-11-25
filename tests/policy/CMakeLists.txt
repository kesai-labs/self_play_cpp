if(NOT TARGET spc_policy)
    return()
endif()
# Needs tests/golden_large/policy_full.safetensors (not in git: copy tests/golden_large/ from the dev PC or the
# cluster's project folder; tools/export_policy_goldens.py wrote it, removed 2026-11-25, see git history).
spc_add_test(test_policy_parity SOURCES test_policy_parity.cpp LIBS spc_policy LABELS gpu parity)
spc_add_test(test_policy_init SOURCES test_policy_init.cpp LIBS spc_policy LABELS cpu)
spc_add_test(test_row_independence SOURCES test_row_independence.cpp LIBS spc_policy LABELS gpu)
# Needs tests/golden_large/policy_full_design2_bf16_heads_shared.safetensors (tools/export_policy_goldens.py (removed 2026-11-25; git history)).
spc_add_test(test_fp8_emulation SOURCES test_fp8_emulation.cpp LIBS spc_policy LABELS gpu parity)
