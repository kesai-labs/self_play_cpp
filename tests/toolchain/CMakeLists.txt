# tools/configure_release.sh, the cluster scripts' configure step, against a stub cmake (no compiler involved).
add_test(NAME test_configure_release
         COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/test_configure_release.sh" "${CMAKE_SOURCE_DIR}")
set_tests_properties(test_configure_release PROPERTIES LABELS "cpu" TIMEOUT 30)

if(NOT SPC_ENABLE_CUDA)
    return()
endif()
# Toolchain smoke test inside the real build: a CUDA object (nvcc + GCC 15) linked into a GCC 16 C++26 executable.
spc_add_test(test_mixed_link SOURCES test_mixed_link.cpp mixed_link_kernel.cu LIBS CUDA::cudart_static LABELS gpu)
