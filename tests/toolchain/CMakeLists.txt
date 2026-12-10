# tools/configure_release.sh, the cluster scripts' configure step, against a stub cmake (no compiler involved).
add_test(NAME test_configure_release
         COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/test_configure_release.sh" "${CMAKE_SOURCE_DIR}")
set_tests_properties(test_configure_release PROPERTIES LABELS "cpu" TIMEOUT 30)
# tools/cluster_train.sbatch's evaluations inside the training job (EVALUATE=1), against a stub trainer and runner.
add_test(NAME test_cluster_train_evaluations
         COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/test_cluster_train_evaluations.sh" "${CMAKE_SOURCE_DIR}")
set_tests_properties(test_cluster_train_evaluations PROPERTIES LABELS "cpu" TIMEOUT 30)
# tools/regenerate_goldens.sh, the golden update run, against stub cmake, ctest and git.
add_test(NAME test_regenerate_goldens
         COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/test_regenerate_goldens.sh" "${CMAKE_SOURCE_DIR}")
set_tests_properties(test_regenerate_goldens PROPERTIES LABELS "cpu" TIMEOUT 30)
# README.md stays the short entry file (at most 50,000 bytes, its section 12 at most 15,000), and the docs/ files it names exist.
add_test(NAME test_readme_status_size
         COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/test_readme_status_size.sh" "${CMAKE_SOURCE_DIR}")
set_tests_properties(test_readme_status_size PROPERTIES LABELS "cpu" TIMEOUT 30)

if(NOT SPC_ENABLE_CUDA)
    return()
endif()
# Toolchain smoke test inside the real build: a CUDA object (nvcc + GCC 15) linked into a GCC 16 C++26 executable.
spc_add_test(test_mixed_link SOURCES test_mixed_link.cpp mixed_link_kernel.cu LIBS CUDA::cudart_static LABELS gpu)
