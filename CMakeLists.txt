# self_play_cpp: C, C++ and CUDA port of the OpenGigaFlow PPO trainer.
#
# Three compilers build this project (PLAN.md section 6):
#   C     toolchain gcc 16   the simulator translation unit (sim/), built with the reference's flags
#   CXX   toolchain g++ 16   all host code (src/, tests/), C++26 with reflection
#   CUDA  toolkit nvcc 13.0  kernels (*.cu), with g++ 15 as nvcc's host compiler, C++20
# Configure through the presets in CMakePresets.json; they point at the compilers in toolchain/.
cmake_minimum_required(VERSION 4.0)
project(self_play_cpp LANGUAGES C CXX)

option(SPC_ENABLE_CUDA "Build the GPU modules and their tests" ON)
option(SPC_ENABLE_MPI "Build the multi-GPU comm backend (MPI + NCCL)" ON)
set(SPC_SANITIZER "" CACHE STRING "Sanitizers for C and C++ code, for example address,undefined or thread")
set(SPC_HOST_MARCH "x86-64-v4" CACHE STRING "-march for the C++ host code; the simulator keeps the reference flags")
set(SPC_REFERENCE_ROOT "${CMAKE_SOURCE_DIR}/../PufferDrive" CACHE PATH
    "Checkout of the reference trainer; tests read maps and reference C tests from it (read-only)")

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE RelWithDebInfo CACHE STRING "" FORCE)
endif()

set(CMAKE_CXX_STANDARD 26)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)  # no C++ modules here; scanning only slows the build down
set(CMAKE_CXX_FLAGS_RELWITHDEBINFO "-O3 -g -DNDEBUG")
set(CMAKE_C_FLAGS_RELWITHDEBINFO "-O3 -g -DNDEBUG")
set(CMAKE_POSITION_INDEPENDENT_CODE OFF)

# ---- options shared by all of our own C++ targets (not the verbatim simulator sources)
add_library(spc_options INTERFACE)
target_compile_options(spc_options INTERFACE
    $<$<COMPILE_LANGUAGE:CXX>:-freflection;-Wall;-Wextra;-Wpedantic;-Werror;-ffp-contract=off;-march=${SPC_HOST_MARCH}>)
target_include_directories(spc_options INTERFACE "${CMAKE_SOURCE_DIR}/src" "${CMAKE_SOURCE_DIR}")
target_compile_definitions(spc_options INTERFACE
    SPC_REPO_ROOT="${CMAKE_SOURCE_DIR}"
    SPC_REFERENCE_ROOT="${SPC_REFERENCE_ROOT}")

# The C compiler (the simulator) was GCC 15 until 2026-11-24 and is the toolchain's GCC 16 since (user decision).
# Its implicit library directories stay off the link line of the C++ targets, which choose their own static
# libstdc++: with GCC 15 they made the linker take GCC 15's libstdc++.a (undefined std::__cow_string and friends).
set(CMAKE_C_IMPLICIT_LINK_DIRECTORIES "")

find_package(Threads REQUIRED)
target_link_libraries(spc_options INTERFACE Threads::Threads)

get_filename_component(SPC_GXX_BIN_DIR "${CMAKE_CXX_COMPILER}" DIRECTORY)
get_filename_component(SPC_GXX_LIB_DIR "${SPC_GXX_BIN_DIR}/../lib64" ABSOLUTE)

if(SPC_SANITIZER)
    # Sanitizer runtimes are shared libraries of the GCC 16 install, so these builds use an rpath instead of static libstdc++.
    add_compile_options(-fsanitize=${SPC_SANITIZER} -fno-omit-frame-pointer -fno-sanitize-recover=all)
    add_link_options(-fsanitize=${SPC_SANITIZER})
    target_link_options(spc_options INTERFACE "LINKER:-rpath,${SPC_GXX_LIB_DIR}")
else()
    # The binary must run where GCC 16 is not installed (cluster nodes only have the system GCC 15).
    target_link_options(spc_options INTERFACE -static-libstdc++ -static-libgcc)
endif()

# ---- CUDA
if(SPC_ENABLE_CUDA)
    # sm_120a: RTX 5090 and RTX PRO 6000 Blackwell (compute capability 12.0), with the instructions specific to
    # that architecture; the native FP8 kernels need one of them (ldmatrix ... .trans.b8, 8-bit transposing loads).
    # The binary ran only on compute capability 12.0 before as well (120-real).
    set(CMAKE_CUDA_ARCHITECTURES 120a-real)
    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    set(CMAKE_CUDA_FLAGS_RELWITHDEBINFO "-O3 -g")
    # None: CMake adds no CUDA runtime libraries by itself. Targets name what they need (CUDA::cudart_static, CUDA::cublas).
    set(CMAKE_CUDA_RUNTIME_LIBRARY None)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    # nvcc's host compiler is GCC 15. Its library directories must not reach the link line of GCC 16 targets,
    # or the linker would pick GCC 15's libstdc++ (PLAN.md section 6, boundary rule).
    set(CMAKE_CUDA_IMPLICIT_LINK_DIRECTORIES "")
    set(CMAKE_CUDA_IMPLICIT_LINK_LIBRARIES "")

    add_library(spc_cuda_options INTERFACE)
    target_compile_options(spc_cuda_options INTERFACE $<$<COMPILE_LANGUAGE:CUDA>:-Werror=all-warnings>)
    target_include_directories(spc_cuda_options INTERFACE "${CMAKE_SOURCE_DIR}/src" "${CMAKE_SOURCE_DIR}")
    target_compile_definitions(spc_options INTERFACE SPC_ENABLE_CUDA=1)
endif()

enable_testing()
include(cmake/spc_targets.cmake)

# Every module lives in its own directory with its own CMakeLists.txt, and its tests in the matching tests/ directory.
# A module that needs CUDA starts its CMakeLists.txt with: if(NOT SPC_ENABLE_CUDA) return() endif()
# Order matters only where a module links targets of an earlier one.
set(SPC_MODULE_DIRS
    sim                 # C simulator (verbatim reference sources) behind sim/sim_api.h
    src/base            # fail-fast checks and small shared utilities
    src/config          # reflection-driven configuration
    src/env             # numpy-compatible seeding, simulator worker threads
    src/io              # safetensors, TensorBoard event files, JSONL
    src/wandb           # uploads a run's metrics and settings to a wandb server (through the curl program)
    src/gpu             # device memory, CUDA kernels and their CPU references
    src/policy          # parameter layout, forward and backward passes
    src/ppo             # rollout buffer, advantages, loss, optimiser, training loop
    src/comm            # single-rank and MPI + NCCL communication
    src/eval            # the self-play evaluation (spc_eval): benchmark config, eval loop, reports
    src/cosim           # the CARLA co-simulation's policy server (spc_cosim_server)
    src/app             # the trainer executable
    tests/harness
    tests/base
    tests/toolchain
    tests/sim
    tests/config
    tests/env
    tests/io
    tests/wandb
    tests/gpu
    tests/policy
    tests/ppo
    tests/comm
    tests/app
    tests/eval          # the evaluation copy in eval/: inventory check and its pytest suite
    tests/cosim)
# A build tree can leave modules out, for example while another agent's module is mid-change:
#   cmake --preset release -B build/mine -DSPC_SKIP_MODULES="src/io;tests/io"
set(SPC_SKIP_MODULES "" CACHE STRING "Module directories to leave out of this build tree")
foreach(module_dir IN LISTS SPC_MODULE_DIRS)
    if(module_dir IN_LIST SPC_SKIP_MODULES)
        message(STATUS "skipping module ${module_dir} (SPC_SKIP_MODULES)")
    elseif(EXISTS "${CMAKE_SOURCE_DIR}/${module_dir}/CMakeLists.txt")
        add_subdirectory(${module_dir})
    endif()
endforeach()
