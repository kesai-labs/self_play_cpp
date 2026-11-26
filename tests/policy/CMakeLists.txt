if(NOT TARGET spc_policy)
    return()
endif()
# golden: writes the forward outputs and one backward pass of tests/golden/policy/ in the golden update mode
# (SPC_UPDATE_GOLDENS=1, tools/regenerate_goldens.sh)
spc_add_test(test_policy_parity SOURCES test_policy_parity.cpp LIBS spc_policy LABELS gpu parity golden)
spc_add_test(test_policy_init SOURCES test_policy_init.cpp LIBS spc_policy LABELS cpu)
spc_add_test(test_row_independence SOURCES test_row_independence.cpp LIBS spc_policy LABELS gpu)
spc_add_test(test_fp8_emulation SOURCES test_fp8_emulation.cpp LIBS spc_policy LABELS gpu parity)
