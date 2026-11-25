# maps

The simulator's map files (`.bin`, the format `sim/` reads), for training, evaluation and the tests. All of them come
from the reference (PufferDrive at `sim/REFERENCE_COMMIT`, `opengigaflow/resources/`) byte for byte; this repository
no longer reads maps from the reference checkout.

| Folder | Files | Read by |
|---|---|---|
| `carla_128_affine_aug/` | 128 maps: each of the 8 CARLA towns in 16 versions (the town, scaled `Sc*` and sheared `Sh*`, each also mirrored `FlipX`), and `MD5SUMS` | training: the default `env.map_dir` (`sim/sim_env_config.h`) |
| `carla/` | the 8 CARLA towns `opendrive__Town{01..07,10HD}.bin` | the self-play benchmark (`src/eval/benchmark.yaml`: `selfplay`, `selfplay_fast`, `carla_render`); the CARLA policy server's town maps (`spc_cosim_server`, `COSIM_TOWN_BIN_DIR` unset); most C++ tests |

Relative map paths (`env.map_dir`, a benchmark's `map_dir`) resolve against `$SPC_RESOURCE_ROOT` (or
`runtime.resource_root`) when it is set, else against this repository's root (`src/env/env_config.hpp`), so
`maps/carla` works from any working directory.

Check the training set after copying it somewhere: `cd maps/carla_128_affine_aug && md5sum -c MD5SUMS`. The cluster's
`carla_128_affine_aug_v21` and `carla_v21` in the reference checkout there are identical copies of
`carla_128_affine_aug` and `carla` (same hashes, PLAN.md 2026-11-20).

The benchmarks `womd_multi` and `womd_single` name `maps/wod-motion_val`, and `nuplan_multi` and `nuplan_single` name
`maps/nuplan`; neither is in the repository: point `env.map_dir` at a converted copy to run them.
