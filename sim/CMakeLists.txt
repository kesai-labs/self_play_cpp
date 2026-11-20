# sim: the reference simulator (verbatim sources in drive/) as exactly one C translation unit behind sim_api.h.
# Compiled by the system gcc 15 (CMAKE_C_COMPILER) with the reference's floating-point flags in every preset:
#   -O3 -ffp-contract=off   setup.py extra_compile_args; no FMA contraction, bit-identical trajectories depend on it
#   -fwrapv                 setup.py extra_link_args (applied to the LTO code generation of the reference build)
#   no -march               setup.py: "never -march=native"
# No -flto: the final link is done by g++ 16, whose LTO plugin cannot read GCC 15 bytecode. Without contraction
# and without -ffast-math, inlining decisions cannot change float results.
add_library(spc_sim_c STATIC sim.c)
target_include_directories(spc_sim_c PRIVATE "${CMAKE_SOURCE_DIR}")
# SYSTEM: warnings inside the verbatim reference headers are not ours to fix (they must stay unedited).
target_include_directories(spc_sim_c SYSTEM PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/drive")
target_compile_options(spc_sim_c PRIVATE -O3 -fwrapv -ffp-contract=off -Wall -Wextra -Wpedantic -Werror)

# Consumers link spc_sim. It names the archive by path instead of linking the C target, because a C target in a
# g++ 16 link makes CMake add the C compiler's implicit link directories (-L/usr/lib/gcc/x86_64-linux-gnu/15), and
# the linker then takes GCC 15's libstdc++.a (PLAN.md section 6, boundary rule). The archive needs only libc and libm.
add_library(spc_sim INTERFACE)
add_dependencies(spc_sim spc_sim_c)
target_include_directories(spc_sim INTERFACE "${CMAKE_SOURCE_DIR}")
target_link_libraries(spc_sim INTERFACE "$<TARGET_FILE:spc_sim_c>" m Threads::Threads)
