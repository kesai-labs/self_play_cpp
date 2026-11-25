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
# The evaluation's action selection against PyTorch (tests/golden/eval/eval_actions.safetensors).
spc_add_test(test_eval_actions SOURCES test_eval_actions.cpp LIBS spc_gpu spc_io LABELS gpu parity)
# FP8 trunk products against cuBLASLt's (not a test): see fp8_cublas_bench.cpp.
spc_add_executable(fp8_cublas_bench SOURCES fp8_cublas_bench.cpp LIBS spc_gpu)
