# maps

The simulator's map files (`.bin`, the format `sim/` reads), for training, evaluation and the tests. All of them come
from the reference (PufferDrive at commit `c36636c5`, `opengigaflow/resources/`) byte for byte; this repository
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

## Town13 (not in git)

`opendrive__Town13.bin` is the map of CARLA's Town13 for the Town13 validation evaluation (`eval/README.md`,
`BENCHMARK=town13_val`). It is 858 MB (857,734,136 bytes, md5 `252d29661bca9079d98c7c7bd5f9f796`), nearly all of it
the table of route distances between its 14,574 lanes, so it is not in git. It is kept where the evaluation looks for
it: `experiments/carla_large_maps/` of the checkout (on the cluster the project folder's, with a `SOURCE.txt`; a
scratch tree gets a link to that folder). The reference has no Town13 map; this one was made on 2026-12-09 from
CARLA 0.9.15's OpenDRIVE file with the reference's map pipeline:

```bash
S=<an empty folder>
# 1. OpenDRIVE -> py123d Arrow map (py123d 0.7.0 bundles Town13.xodr.gz; 4 minutes, 453 MB)
PY123D_DATA_ROOT=$S/py123d <py123d>/.venv/bin/py123d-conversion dataset=opendrive execution=sequential_executor \
    'dataset.parser.xodr_paths=[Town13.xodr.gz]'
# 2. Arrow map -> bin (123Drive 0.3.2's bin_factory, run with py123d 0.7.0's Python: 123Drive's own environment had
#    py123d 0.6.0, which does not read 0.7.0's maps; 6.5 minutes, 5 GB of memory)
PYTHONPATH=<123Drive>/src <py123d>/.venv/bin/python -m bin_factory.main --preset opendrive \
    --py123d_path $S/py123d --output $S/bins
```

What it holds: 32,776 road elements (14,574 lanes with 127,700 segments and 898 km, the rest road edges and lines),
2,457 traffic controls (1,141 lights, 1,301 stop signs), x from -7,112 to 5,963 m, y from -3,892 to 6,054 m, lane
heights from -21 to 28 m. The pipeline centres a map on the mean of its lane centre-line points, here
(1100.98, -2642.11, 164.79) in OpenDRIVE's frame, so the town lies 165 m lower in the bin than in CARLA: the policy
server's town offset for Town13 carries that height (`src/cosim/cosim_bridge.cpp`, `carla_town_offset`). Checked
against the benchmark: every waypoint of the 20 validation routes lies within 0.13 m of a lane of the bin and within
0.11 m of its height. Town01 through the same two commands gives `maps/carla/opendrive__Town01.bin` but for one
heading written as its 2 pi equivalent and the 36 stop lines moved by up to 9 mm (same size, same counts), so the
pipeline is the one the training maps came from, in a slightly newer version.

The simulator loads it with two limits in sight (`sim/drive/map_data.h`): its road grid has 280,559 entries, more than
the 65,535 the neighbour cache's 16-bit indices can name, so an env on this map needs `use_neighbor_cache: false` (the
CARLA policy server sets it, `src/cosim/README.md`); and a grid cell holds at most 64 entries, of which Town13 uses 14.

The benchmarks `womd_multi` and `womd_single` name `maps/wod-motion_val`, and `nuplan_multi` and `nuplan_single` name
`maps/nuplan`; neither is in the repository: point `env.map_dir` at a converted copy to run them.
