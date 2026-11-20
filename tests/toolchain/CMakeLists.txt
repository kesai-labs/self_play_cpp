if(NOT SPC_ENABLE_CUDA)
    return()
endif()
# Toolchain smoke test inside the real build: a CUDA object (nvcc + GCC 15) linked into a GCC 16 C++26 executable.
spc_add_test(test_mixed_link SOURCES test_mixed_link.cpp mixed_link_kernel.cu LIBS CUDA::cudart_static LABELS gpu)
