# Helper functions that every module's CMakeLists.txt uses, so targets are declared the same way everywhere.

# spc_add_library(<name> SOURCES <files...> [LIBS <targets...>])
# A static library of host C++ sources (GCC 16) and, when listed, CUDA sources (nvcc + GCC 15).
function(spc_add_library name)
    cmake_parse_arguments(ARG "" "" "SOURCES;LIBS" ${ARGN})
    add_library(${name} STATIC ${ARG_SOURCES})
    target_link_libraries(${name} PUBLIC spc_options ${ARG_LIBS})
    if(SPC_ENABLE_CUDA)
        target_link_libraries(${name} PRIVATE spc_cuda_options)
    endif()
    set_target_properties(${name} PROPERTIES LINKER_LANGUAGE CXX)
endfunction()

# spc_add_executable(<name> SOURCES <files...> [LIBS <targets...>])
function(spc_add_executable name)
    cmake_parse_arguments(ARG "" "" "SOURCES;LIBS" ${ARGN})
    add_executable(${name} ${ARG_SOURCES})
    target_link_libraries(${name} PRIVATE spc_options ${ARG_LIBS})
    if(SPC_ENABLE_CUDA)
        target_link_libraries(${name} PRIVATE spc_cuda_options)
    endif()
    # Always link with g++ 16: a target that also holds CUDA objects would otherwise be linked by nvcc's GCC 15.
    set_target_properties(${name} PROPERTIES LINKER_LANGUAGE CXX)
endfunction()

# spc_add_test(<name> SOURCES <files...> [LIBS <targets...>] LABELS <cpu|gpu|parity|slow ...> [TIMEOUT <seconds>])
# One test executable built on tests/harness, registered with CTest under the given labels.
#   cpu     needs no GPU; also runs under the asan and tsan presets
#   gpu     needs a CUDA device
#   parity  compares against golden files exported from the reference trainer
#   slow    takes longer than about 30 seconds
function(spc_add_test name)
    cmake_parse_arguments(ARG "" "TIMEOUT" "SOURCES;LIBS;LABELS" ${ARGN})
    if(NOT ARG_LABELS)
        message(FATAL_ERROR "spc_add_test(${name}): LABELS is required")
    endif()
    spc_add_executable(${name} SOURCES ${ARG_SOURCES} LIBS spc_test_harness ${ARG_LIBS})
    add_test(NAME ${name} COMMAND ${name})
    if(NOT ARG_TIMEOUT)
        set(ARG_TIMEOUT 120)
    endif()
    set_tests_properties(${name} PROPERTIES
        LABELS "${ARG_LABELS}"
        TIMEOUT ${ARG_TIMEOUT}
        WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
    # GPU tests take turns under `ctest -j`: some measure speed (the tensor-core peak test failed on the cluster
    # when another test shared the GPU), and one needs most of the GPU's memory (test_chunking).
    if("gpu" IN_LIST ARG_LABELS)
        set_tests_properties(${name} PROPERTIES RESOURCE_LOCK gpu)
    endif()
endfunction()
