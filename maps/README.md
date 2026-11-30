# maps

The simulator's map files (`.bin`, the format `sim/` reads), for training, evaluation and the tests. All of them come
from the reference (PufferDrive at commit `c36636c5`, `opengigaflow/resources/`) byte for byte; this repository
no longer reads maps from the reference checkout.

| Folder | Files | Read by |
|---|---|---|
| `carla_128_affine_aug/` | 128 maps: each of the 8 CARLA towns in 16 versions (the town, scaled `Sc*` and sheared `Sh*`, each also mirrored `FlipX`), and `MD5SUMS` | training: the default `env.map_dir` (`sim/sim_env_config.h`) |
| `carla_160_affine_aug/` | the 128 maps of `carla_128_affine_aug` (byte-identical) and Town_C and Town15 of CARLA 1.0 in the same 16 versions, and `MD5SUMS` | training with `env.map_dir=maps/carla_160_affine_aug env.num_maps=160` |
| `carla_160_sources/` | what Town_C and Town15 were built from: CARLA 1.0 stop points and two patches (section "How carla_160_affine_aug was built") | nothing at run time |
| `carla/` | the 8 CARLA towns `opendrive__Town{01..07,10HD}.bin` | the self-play benchmark (`src/eval/benchmark.yaml`: `selfplay`, `selfplay_fast`, `carla_render`); the CARLA policy server's town maps (`spc_cosim_server`, `COSIM_TOWN_BIN_DIR` unset); most C++ tests |

Relative map paths (`env.map_dir`, a benchmark's `map_dir`) resolve against `$SPC_RESOURCE_ROOT` (or
`runtime.resource_root`) when it is set, else against this repository's root (`src/env/env_config.hpp`), so
`maps/carla` works from any working directory.

Check the training set after copying it somewhere: `cd maps/carla_128_affine_aug && md5sum -c MD5SUMS`. The cluster's
`carla_128_affine_aug_v21` and `carla_v21` in the reference checkout there are identical copies of
`carla_128_affine_aug` and `carla` (same hashes, PLAN.md 2026-11-20).

The benchmarks `womd_multi` and `womd_single` name `maps/wod-motion_val`, and `nuplan_multi` and `nuplan_single` name
`maps/nuplan`; neither is in the repository: point `env.map_dir` at a converted copy to run them.

## How carla_160_affine_aug was built

The 128 maps of `carla_128_affine_aug` are copied unchanged. The OpenDRIVE files of Town01 to Town07 and Town10HD are
byte-identical in CARLA 0.9.15 and CARLA 1.0, so these maps already are the CARLA 1.0 towns. Town_C and Town15 are new,
from CARLA 1.0 (`Town_C.xodr` from the CARLA 1.0 build, `Town15.xodr` from its map cache; the CARLA 1.0 Town15 is not
the 0.9.15 one).

Tools, the ones that made `carla_128_affine_aug`:

- py123d at `46b81e33` (kesai-labs/py123d, Bernhard's `1_bernhard_dev`, 2026-11-17), with
  `carla_160_sources/py123d_46b81e33.patch`: the plan-view tolerance goes from 1 mm to 2 cm (Town_C has lanes up to
  11.4 mm longer than their road), and crosswalks with fewer than 4 outline corners are skipped (Town15 has one with 2).
- 123Drive at `74696f2` (vcharraut/123Drive, `0_bernhard_dev`), with `carla_160_sources/123drive_74696f2.patch`: a
  traffic light with no CARLA stop point near its stop line keeps its OpenDRIVE line instead of failing the town (only
  Town15's light 31, whose CARLA trigger volume lies one lane over). The stop points are
  `carla_160_sources/carla_light_stop_points.json`, copied to `src/bin_factory/data/` before converting: dumped with
  123Drive's `tools/dump_carla_light_stop_points.py` from CARLA 1.0 (lead's `standard_10` build on kesai, 2026-11-30),
  one server per town, `TownXX_Opt` for the old towns.

Steps: py123d's `OpenDriveParser` and `ArrowMapWriter` write `maps/opendrive/opendrive_<town>.arrow`, then
`convert --preset opendrive --map_only` writes `opendrive__<town>.bin`, then `mapforge --input_dir <bins> --output_dir
<out>` writes the 15 affine versions.

Checks:

- Town01 and Town02 rebuilt this way, with the CARLA 1.0 stop points, are byte-identical to `carla/`.
- Town03 to Town07 and Town10HD have the same lanes, road lines, crosswalks, traffic controls and stop lines; some road
  edge pieces differ (start vertex, 2 or 3 extra short edges), most likely another shapely or GEOS version in the
  polygon unions.
- `mapforge` reproduces the 15 versions of Town02 and Town10HD in `carla_128_affine_aug` byte for byte.

Known gap: Town_C's OpenDRIVE file has no signals, so its maps have no traffic lights or signs, although CARLA 1.0
places lights in the level (105 scored stop points).
