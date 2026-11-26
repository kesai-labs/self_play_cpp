# gpu: CUDA kernels behind the C-style interface gpu_api.h, plus the host-side device utilities.
if(NOT SPC_ENABLE_CUDA)
    return()
endif()
spc_add_library(spc_gpu
    SOURCES
        device.cpp
        linear.cpp
        muon.cpp
        tensor_core_peak.cpp
        kernels/dense.cu
        kernels/eval_actions.cu
        kernels/fp8.cu
        kernels/fp8_gemm.cu
        kernels/mx.cu
        kernels/fp4.cu
        kernels/optimizer.cu
        kernels/ppo.cu
        kernels/select.cu
        kernels/slot_encoder.cu
        kernels/slot_encoder_native_backward.cu
        kernels/slot_encoder_native_forward.cu
        kernels/tensor_core_peak.cu
        reference/eval_actions_reference.cpp
        reference/fp8_reference.cpp
        reference/muon_reference.cpp
        reference/slot_encoder_reference.cpp
    LIBS spc_base CUDA::cudart_static CUDA::cublas CUDA::cublasLt)
# Same code generation options as the reference's NVRTC build of these kernels.
set_source_files_properties(kernels/slot_encoder.cu PROPERTIES COMPILE_OPTIONS "--extra-device-vectorization")
