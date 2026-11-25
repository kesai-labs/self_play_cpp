# sim: the simulator (drive/: the reference's sources, unchanged since commit c36636c5) as exactly one C translation
# unit behind sim_api.h.
# Compiled by the toolchain's gcc 16 (CMAKE_C_COMPILER; the system gcc 15 until 2026-11-24, user decision) with the
# reference's floating-point flags in every preset:
#   -O3 -ffp-contract=off   setup.py extra_compile_args; no FMA contraction, bit-identical trajectories depend on it
#   -fwrapv                 setup.py extra_link_args (applied to the LTO code generation of the reference build)
#   -march, -mtune          not the reference's (setup.py: "never -march=native"): SPC_SIM_ARCH_FLAGS below
# The compiler does not change results: with contraction off and without -ffast-math every float operation is the
# IEEE operation the source writes, whichever GCC schedules or inlines it (the Python trace tests check it). No -flto.
#
# sim.c includes <drive.h> from the build tree: drive/drive.h with the functions that
# fast_observations.h and fast_step.h replace renamed to *_reference (override_drive_header.cmake lists them). The
# other reference headers come from drive/ unchanged.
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
# SYSTEM: the headers of drive/ keep the reference's text, warnings included (an edit there needs the trace tests and
# the fast paths' assumptions, fast_step.h and fast_observations.h, checked again). The generated directory comes
# first, so <drive.h> is the generated header.
target_include_directories(spc_sim_c SYSTEM PRIVATE "${SPC_SIM_GENERATED_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/drive")
# Instruction set and tuning (user decision, 2026-11-24: "an easy win you should do it"): the host code's x86-64-v4
# (every machine of this project is a Zen 5) tuned for Zen 5. Neither changes a result: with contraction off and no
# fast-math flag a vectorised or differently scheduled float operation is still the IEEE operation of the source (the
# trace tests check it). Empty = the reference's baseline x86-64.
set(SPC_SIM_ARCH_FLAGS "-march=x86-64-v4;-mtune=znver5" CACHE STRING "-march/-mtune of the simulator unit (a list)")
target_compile_options(spc_sim_c PRIVATE -O3 -fwrapv -ffp-contract=off -Wall -Wextra -Wpedantic -Werror
                                         ${SPC_SIM_ARCH_FLAGS})

# Consumers link spc_sim. It names the archive by path instead of linking the C target, because a C target in a
# g++ link makes CMake add the C compiler's implicit link directories; with the C compiler at gcc 15 (until
# 2026-11-24) the linker then took GCC 15's libstdc++.a (PLAN.md section 6, boundary rule). The archive needs only
# libc and libm.
add_library(spc_sim INTERFACE)
add_dependencies(spc_sim spc_sim_c)
target_include_directories(spc_sim INTERFACE "${CMAKE_SOURCE_DIR}")
target_link_libraries(spc_sim INTERFACE "$<TARGET_FILE:spc_sim_c>" m Threads::Threads)
