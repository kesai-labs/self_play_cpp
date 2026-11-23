# sim: the reference simulator (verbatim sources in drive/) as exactly one C translation unit behind sim_api.h.
# Compiled by the system gcc 15 (CMAKE_C_COMPILER) with the reference's floating-point flags in every preset:
#   -O3 -ffp-contract=off   setup.py extra_compile_args; no FMA contraction, bit-identical trajectories depend on it
#   -fwrapv                 setup.py extra_link_args (applied to the LTO code generation of the reference build)
#   no -march               setup.py: "never -march=native"
# No -flto: the final link is done by g++ 16, whose LTO plugin cannot read GCC 15 bytecode. Without contraction
# and without -ffast-math, inlining decisions cannot change float results.
#
# sim.c includes <drive.h> from the build tree: the verbatim drive/drive.h with the two observation functions that
# fast_observations.h replaces renamed to *_reference (override_drive_header.cmake). The other reference headers
# come from drive/ unchanged.
set(SPC_SIM_GENERATED_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated")
add_custom_command(
    OUTPUT "${SPC_SIM_GENERATED_DIR}/drive.h"
    COMMAND "${CMAKE_COMMAND}" "-DINPUT=${CMAKE_CURRENT_SOURCE_DIR}/drive/drive.h"
            "-DOUTPUT=${SPC_SIM_GENERATED_DIR}/drive.h" -P "${CMAKE_CURRENT_SOURCE_DIR}/override_drive_header.cmake"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/drive/drive.h" "${CMAKE_CURRENT_SOURCE_DIR}/override_drive_header.cmake"
    COMMENT "sim: drive.h with the overridden observation functions"
    VERBATIM)
add_library(spc_sim_c STATIC sim.c "${SPC_SIM_GENERATED_DIR}/drive.h")
target_include_directories(spc_sim_c PRIVATE "${CMAKE_SOURCE_DIR}")
# SYSTEM: warnings inside the verbatim reference headers are not ours to fix (they must stay unedited). The
# generated directory comes first, so <drive.h> is the generated header.
target_include_directories(spc_sim_c SYSTEM PRIVATE "${SPC_SIM_GENERATED_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/drive")
set(SPC_SIM_MARCH "" CACHE STRING "-march for the simulator; empty = the reference's baseline x86-64")
target_compile_options(spc_sim_c PRIVATE -O3 -fwrapv -ffp-contract=off -Wall -Wextra -Wpedantic -Werror)
if(SPC_SIM_MARCH)
    target_compile_options(spc_sim_c PRIVATE -march=${SPC_SIM_MARCH})
endif()

# Consumers link spc_sim. It names the archive by path instead of linking the C target, because a C target in a
# g++ 16 link makes CMake add the C compiler's implicit link directories (-L/usr/lib/gcc/x86_64-linux-gnu/15), and
# the linker then takes GCC 15's libstdc++.a (PLAN.md section 6, boundary rule). The archive needs only libc and libm.
add_library(spc_sim INTERFACE)
add_dependencies(spc_sim spc_sim_c)
target_include_directories(spc_sim INTERFACE "${CMAKE_SOURCE_DIR}")
target_link_libraries(spc_sim INTERFACE "$<TARGET_FILE:spc_sim_c>" m Threads::Threads)
