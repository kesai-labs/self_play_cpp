# Toolchain

Part of the project's reference, split out of `AGENTS.md` on 2026-12-09 unchanged and under the section numbers it
had there. "Section N" here and anywhere in the repository, also written "AGENTS.md section N", is the section with
that number:
1 `docs/results.md`; 2, 3, 12 and 13 `AGENTS.md`; 4 `docs/training.md`; 5 and 6 `docs/speed.md`; 7 `docs/numerics.md`;
8 `docs/evaluation.md`; 9 `docs/cluster.md`; 10 `docs/toolchain.md`; 11 `docs/decisions.md`
(the table at the top of `AGENTS.md`). Keep this file current as `CLAUDE.md` says.

## 10. Toolchain

| Sources | Compiler | Flags |
|---|---|---|
| `.cu` | nvcc 13.0.2 with `-ccbin g++-15` (the system's) | `-std=c++20`, `sm_120a`, `-Werror=all-warnings` |
| `.cpp` | g++ 16.2 (toolchain) | `-std=c++26 -freflection -Wall -Wextra -Wpedantic -Werror -ffp-contract=off -march=x86-64-v4` |
| the simulator unit `sim.c` | gcc 16.2 (toolchain) | `-O3 -fwrapv -ffp-contract=off` and `-march=x86-64-v4 -mtune=znver5` (`SPC_SIM_ARCH_FLAGS`) |

- **Why these versions:** CUDA 13.0.x is the newest toolkit line that driver branch 580 (long-term support, on the
  cluster) fully supports. nvcc 13.0 accepts GCC up to 15 and C++ up to C++20. GCC 16.2 has the C++26 reflection the
  config module uses (marked experimental). Everything links with g++ 16 and `-static-libstdc++ -static-libgcc`.
- The simulator must be compiled as exactly one translation unit and with `-ffp-contract=off`: bit-identical
  trajectories depend on it.
- **Mixing the compilers at link time:** a g++ 16 link that contains a C target or CUDA runtime libraries gets GCC
  15's library directory from CMake and then picks GCC 15's `libstdc++.a`. The top-level `CMakeLists.txt` clears the
  implicit link directories and sets `CMAKE_CUDA_RUNTIME_LIBRARY None`; targets name the CUDA libraries they need, and
  MPI and NCCL are linked by full path.
- **CUDA 13.0 on glibc 2.42 and newer:** `crt/math_functions.h` declares `rsqrt` without an exception specifier and
  nvcc fails. `tools/patches/cuda-13.0.2/` adds the guard NVIDIA ships from 13.2 on; the setup script applies it.
- **The CUDA runfile on Ubuntu 26.04:** its installer needs `libxml2.so.2`, which is gone, so the script only unpacks
  the payload and overlays the components. NVIDIA's apt repository for 26.04 carries only CUDA 13.3 to 13.5.
- `/tmp` on the dev PC is a 29.6 GB tmpfs, that is RAM: never unpack or build large things there. `/usr/local/cuda`
  there points at Ubuntu's CUDA 13.1 compiler: never rely on that symlink.
- CMake: `CMAKE_CXX_SCAN_FOR_MODULES OFF`; `cmake --build` never re-reads the presets, so the job scripts call
  `tools/configure_release.sh`, which configures afresh when `CMakePresets.json` is newer than the cache. A private
  build tree that skips modules: `cmake --preset release -B build/<name> -DSPC_SKIP_MODULES="..."`.
- The reflection idiom that works on g++ 16.2 is in `src/config/reflect.hpp`. The fallback, should reflection
  misbehave, is an X-macro field table behind the same interface.
- **A newer CUDA brings no training speed that was substantiated.** CUDA 13.3 to 13.5 need driver branch 590 or newer
  for full support; nvcc then accepts C++23 and GCC 16. Before anyone asks the user to update the cluster: build the
  trainer against both toolkits on the dev PC (driver 595) and compare.
