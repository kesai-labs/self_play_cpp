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

`opendrive__Town13.bin` is the map of CARLA's Town13 for the Town13 validation evaluations (`eval/README.md`,
`BENCHMARK=town13_val` and `town13_1_0`: CARLA 1.0's Town13 has the same lanes to the centimetre). It is 857 MB (857,188,284 bytes, md5 `b9cf1a7ef2c8c48a4384c83a6c3bbe72`), nearly all of it
the table of route distances between its 14,574 lanes, so it is not in git. It is kept where the evaluation looks for
it: `experiments/carla_large_maps/` of the checkout (on the cluster the project folder's, with a `SOURCE.txt`; a
scratch tree gets a link to that folder). The reference has no Town13 map; this one was made on 2026-12-09 from
CARLA 0.9.15's OpenDRIVE file with the tools the training maps come from, py123d and 123Drive's `bin_factory` (the
user's repositories; 123Drive's development branch is `3_bernhard_dev`, user, 2026-12-11, `docs/decisions.md`; this
map came from its forerunner `0_bernhard_dev`: user, 2026-12-09, "Ah I see we forgot to merge 0_bernhard_dev. Use
that branch then to convert the maps."):

```bash
S=<an empty folder>
# 1. OpenDRIVE -> py123d Arrow map (py123d v0.8.0, `main` at 0ce1fa35, bundles Town13.xodr.gz; 4 minutes, 447 MB)
PY123D_DATA_ROOT=$S/py123d <py123d>/.venv/bin/py123d-conversion dataset=opendrive execution=sequential_executor \
    'dataset.parser.xodr_paths=[Town13.xodr.gz]'
# 2. Arrow map -> bin (the bin_factory of 123Drive's branch `0_bernhard_dev`, 74696f2, as a `git archive` tree, with
#    the two additions below; run with py123d's Python: the branch pins py123d below 0.8 and works with 0.8.0; that
#    Python lacks joblib, which another environment's copy on PYTHONPATH gave; 5.5 minutes, 5 GB of memory)
PYTHONPATH=<the branch's tree>/src <py123d>/.venv/bin/python -m bin_factory.main --preset opendrive \
    --py123d_path $S/py123d --output $S/bins
```

The two additions to the branch's tree, both in `experiments/carla_large_maps/stop_lines_source/` of the cluster
project folder (and what the user's repository needs when the branch is merged):
- `src/bin_factory/data/carla_light_stop_points.json`, the stage's data, which the branch never had: the stop points
  CARLA 0.9.15's leaderboard scores at the lights of Town13, Town01, Town03 and Town10HD, written by the branch's
  `tools/dump_carla_light_stop_points.py` from a running CARLA (job 14777, 1 min 38 s on 4 CPUs).
- `carla_light_stop_lines_town13.patch` on the stage (`src/bin_factory/transforms/carla_light_stop_lines.py`), with
  `test_carla_light_stop_lines_town13.patch` on its test: a light without a scored stop point keeps the line the
  conversion gave it and is named in a warning, where the branch's stage stops with a `ValueError`. Town13's
  OpenDRIVE file has three such lights (1508, 1509 and 1510, one junction), for which CARLA has no actor.

Merging into 123Drive's `main` (2026-12-11; the merge is the user's): `main` holds `0_bernhard_dev` up to `4df4f13`
as the squash `b449a53`, so `git merge` conflicts in three files, while cherry-picks onto `main` apply cleanly. As
pushed, the branch fails 8 tests of `tests/bin_factory/test_pipeline.py` (their config lacks the new switch), the
stage's test of a town without points (no data file) and the repository's CI (ruff on the stage's test and the dump
tool, ty on the stage). The user chose a PR with only `0_bernhard_dev`'s two commits (branch `carla_stop_lines`)
and a fix commit, `experiments/scratch/123drive_merge/stop_lines_additions_0_only.patch` on the dev PC: the data file
as the user's own of 2026-11-17 (the eight training towns, byte for byte, md5 `18256f34...`; `*.json` had kept it
out of git, now an exception in `.gitignore`), and the test and CI fixes (327 tests pass; ruff, ty and `uv lock
--check` clean). Town01, Town03 and Town10HD in it are job 14777's points in the same lights, under other actor ids.
Merged as PR #7 (`ce35566`, 2026-12-11). Not in `main`: the Town13 patch above (`46d4fc7`), and `3afa3b6`, a
heading for stop zones inside curved connectors (`traffic_controls.py`, every dataset; not in the maps of this
folder). Both are on `3_bernhard_dev`, 123Drive's development branch (on `ce35566`: `4b9e99e`, `2357d66`; 330 tests
pass, ruff and ty clean). Town13's points are in no branch: without them the stage stops on Town13.
`stop_lines_additions.patch` in the same folder holds them (job 14777) in its data file.

**py123d must be v0.8.0 or newer.** Its CARLA conversion makes parking lanes part of the road
(`drivable_parking_lanes: true`, since `279c1d3a` of 2026-11-17), as the training maps have them. The first Town13
map (2026-12-09, in place until that evening; md5 `252d29661bca9079d98c7c7bd5f9f796`, 13,081 road edges) came from a
py123d checkout of 2026-10-14 and held every parking lane as a hole of the road with a closed line of road edges
around it, so the 8 routes that start in a parking lane started outside the road (user, 2026-12-09: "there is a bug
in the map here"; `docs/history/town13_val.md`, "The map from an old py123d"). The check that a pipeline is the
training maps': Town03 and Town10HD through the two commands are byte for byte the files of `maps/carla`, and Town01
but for one lane heading written as its 2 pi equivalent.

**The lights' stop lines are where CARLA's leaderboard scores them**, as in the training maps: the stage
`carla_light_stop_lines` moves a light's line onto the stop point of its lanes that `RunningRedLightTest` scores (no
closer than 0.25 m to the junction lanes), adds the lanes that lead to the line to the light's controlled lanes and
aligns its heading with them. In this map the scored point nearest to a light's line is 0.06 m away at the median
and 0.25 m at most, for the 1,138 lights CARLA has an actor for; a light controls 3 to 6 lanes (one light 2). The
second Town13 map (in place from 2026-12-09 22:47 to 2026-12-10 00:51; md5 `01e0b3b820a0422e560aa8d2ededd8e2`, the
first score of the whole benchmark was driven on it) came from py123d_flow's `main` (`aae6d5e`), which has no such
stage: its lines lie at the entries of the junction lanes, 0.24 to 0.98 m past the scored points, with the junction
lanes alone as controlled lanes; lanes, lines and road edges are the same in both. Without the stage, Town01, Town03
and Town10HD differ from `maps/carla` in their lights too (stop lines by up to 0.7, 8.5 and 0.8 m).

What it holds: 29,983 road elements (14,574 lanes with 127,700 segments and 898 km, 10,288 road edges, the rest
lines), 2,457 traffic controls (1,141 lights, 1,301 stop signs), x from -7,112 to 5,963 m, y from -3,892 to 6,054 m,
lane heights from -21 to 28 m. The pipeline centres a map on the mean of its lane centre-line points, here
(1100.98, -2642.11, 164.79) in OpenDRIVE's frame, so the town lies 165 m lower in the bin than in CARLA: the policy
server's town offset for Town13 carries that height (`src/cosim/cosim_bridge.cpp`, `carla_town_offset`). Checked
against the benchmark: every waypoint of the 20 validation routes lies within 0.13 m of a lane of the bin and within
0.12 m of its height.

The simulator loads it with two limits in sight (`sim/drive/map_data.h`): its road grid has 251,000 entries, more than
the 65,535 the neighbour cache's 16-bit indices can name, so an env on this map needs `use_neighbor_cache: false` (the
CARLA policy server sets it, `src/cosim/README.md`); and a grid cell holds at most 64 entries, of which Town13 uses 14.

The benchmarks `womd_multi` and `womd_single` name `maps/wod-motion_val`, and `nuplan_multi` and `nuplan_single` name
`maps/nuplan`; neither is in the repository: point `env.map_dir` at a converted copy to run them.
