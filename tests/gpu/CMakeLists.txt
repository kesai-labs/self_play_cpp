if(NOT TARGET spc_gpu)
    return()
endif()
spc_add_test(test_slot_encoder SOURCES test_slot_encoder.cpp LIBS spc_gpu LABELS gpu)
spc_add_test(test_dense SOURCES test_dense.cpp LIBS spc_gpu LABELS gpu)
spc_add_test(test_fp8 SOURCES test_fp8.cpp LIBS spc_gpu LABELS gpu)
spc_add_test(test_fp8_native SOURCES test_fp8_native.cpp LIBS spc_gpu LABELS gpu)
spc_add_test(test_mx SOURCES test_mx.cpp LIBS spc_gpu LABELS gpu)
spc_add_test(test_nvfp4 SOURCES test_nvfp4.cpp LIBS spc_gpu LABELS gpu)
spc_add_test(test_tensor_core_peak SOURCES test_tensor_core_peak.cpp LIBS spc_gpu LABELS gpu)
# Muon against its host reference and against torch.optim.Muon (tests/golden/gpu/muon_torch.safetensors, a fixed
# reference written by tools/make_muon_golden.py).
spc_add_test(test_muon SOURCES test_muon.cpp LIBS spc_gpu spc_io LABELS gpu parity)
# The evaluation's action selection against PyTorch (tests/golden/eval/eval_actions.safetensors). Label golden: writes
# that file's outputs in the golden update mode (SPC_UPDATE_GOLDENS=1, tools/regenerate_goldens.sh).
spc_add_test(test_eval_actions SOURCES test_eval_actions.cpp LIBS spc_gpu spc_io LABELS gpu parity golden)
# FP8 trunk products against cuBLASLt's (not a test): see fp8_cublas_bench.cpp.
spc_add_executable(fp8_cublas_bench SOURCES fp8_cublas_bench.cpp LIBS spc_gpu)
