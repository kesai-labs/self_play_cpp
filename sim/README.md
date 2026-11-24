# sim: the reference simulator behind a C API

The driving simulator of the reference trainer (PufferDrive, package `opengigaflow`, commit in `REFERENCE_COMMIT`),
compiled as one C translation unit, plus the port of the reference's C binding layer. C++ code reaches the simulator
only through `sim_api.h`; it never duplicates a simulator constant.

## Files

| File | What it is |
|---|---|
| `drive/*.h` | Verbatim copies of `opengigaflow/ocean/drive/{drive,map_data,idm,pdm,constants,datatypes,rng,error}.h`. Never edit them; `tools/check_sim_drift.sh` (also the CTest test `sim_drift_check`) fails on any byte difference. |
| `REFERENCE_COMMIT` | Commit, source directory and file list of the copies. |
| `sim_env_config.h` | `SimEnvConfig`: every key of the YAML `env:` section, in YAML order, with the YAML default (C++ only) and a comment. Rules for the reflection-based config system are in the header. |
| `sim_api.h` | The C API (opaque `SimVecEnv`, layout, action tables, validation, partition, map cache, logs). |
| `sim.c` | The translation unit: includes `<drive.h>` once and implements `sim_api.h`. `<drive.h>` is the build tree's copy of `drive/drive.h` (next two rows). |
| `override_drive_header.cmake` | Build step that writes that copy: the verbatim file with the definitions of the functions the fast paths replace renamed to `<name>_reference`, and a prototype of the name in front (same line, so line numbers stay). Stops the build when a definition is not found exactly once. The verbatim files are never edited. |
| `fast_map.h` | The fast paths' shared state: CPU check, switch to the reference, the per-map side table (compact copies of the road data the step reads), the per-sub-environment context `sim.c` sets around each call. See "Fast paths". |
| `fast_observations.h` | Exact AVX-512 versions of the observation code (`compute_observations`, `write_road_obs_kind`; partner, road and traffic-control rows), with the reference's functions as the fallback. |
| `fast_step.h` | Exact versions of `c_step`, `collision_check`, `update_agent_z` and `find_lane_and_offroad` on compact data, with the reference's functions as the fallback. |
| `CMakeLists.txt` | `spc_sim_c` (the archive, gcc 16) and `spc_sim` (what consumers link; see "Linking"). |

## Mapping to the reference

| `sim_api.h` | Reference |
|---|---|
| `sim_validate_env_config` | `drive.py` `Drive.__init__` checks (drive.py:156-447), `binding.c` `my_shared` (binding.c:253-268) and `my_init` (binding.c:483-681) checks, in that order |
| `sim_scripted_pedestrian_slots` | `drive.py` `_scripted_pedestrian_slots` (drive.py:637-640), Python `round(x, 6)` reproduced with correctly rounded printf/strtod |
| `sim_observation_layout` | `drive.py` `num_obs` (drive.py:377-400) and `compute_effective_road_obs_count`; cross-checked against `drive.h` `compute_observation_size` on every call |
| `sim_discrete_action_table` | `ocean/torch.py` `action_table` (torch.py:270-283), float32 |
| `sim_partition_plan` | `binding.c` `my_shared` (binding.c:206-397) with `eval_mode` 0 |
| `sim_vec_env_create` | `env_binding.h` `env_init` + `vectorize` (env_binding.h:17-162), `binding.c` `my_init` with the kwargs of `drive.py` `_env_init_kwargs` (drive.py:523-635) |
| `sim_vec_env_reset` / `_step` / `_destroy` | `env_binding.h` `vec_reset` (with `my_reseed`), `vec_step`, `vec_close` |
| `sim_vec_env_log`, `sim_log_key_name` | `env_binding.h` `vec_log` (env_binding.h:268-312) and `binding.c` `my_log` (binding.c:741-789); values are the float32 values handed to Python, keys in dict insertion order |
| `sim_map_cache_preload` / `_release` | `binding.c` `map_cache_preload_py` / `map_cache_release_py` (binding.c:399-481) |
| `sim_partition_plan_eval` | `binding.c` `my_shared` with `eval_mode` 1, gigaflow (binding.c:206-317) |
| `sim_vec_env_create_eval` | `sim_vec_env_create` with the Drive constructor's `eval_mode` 1 |
| `sim_vec_env_episode_logs` | `env_binding.h` `vec_per_episode_log` (env_binding.h:198-234) with `binding.c` `my_episode_to_dict` (binding.c:694-739) |
| `sim_replay_field_counts`, `sim_replay_feature_counts` | `constants.h`: the field counts of the viewer's frame arrays and the observation feature counts its metadata names |
| `sim_vec_env_replay_scenario` / `_agent` / `_road` / `_traffic` | `binding.c` `my_get` (the scenario the viewer's page draws: agents with their logged trajectories, road elements, traffic controls) |
| `sim_vec_env_replay_frame` | `env_binding.h` `vec_get_obs_html_frame` (one frame of the viewer's arrays for one sub-environment) |

`drive.py`'s stateful parts (the numpy RNG, `reset`, `step` with resampling) are in `src/env/drive_worker.cpp`.

Drive constructor keys that the YAML does not set keep their training values in `sim.c` (`SIM_TRAINING_EVAL_MODE`,
`SIM_CONDITIONING_ACCEL_SCALE`, `SIM_COSIM_*`, `SIM_USE_EXACT_EPISODE_SEED`); the `*_eval` functions set `eval_mode` 1
for the self-play evaluation (`src/eval/README.md`), and the failure re-runs of its replay pages set
`use_exact_episode_seed` with the episodes' seeds. Co-simulation is not ported.

## Invariants

- **Floating point:** `sim.c` is compiled by the toolchain's gcc 16 (`toolchain/gcc-16.2.0/bin/gcc`; it was the
  system gcc 15 until 2026-11-24) with `-O3 -fwrapv -ffp-contract=off` and no `-march` in every preset (the reference's
  flags from `setup.py`). Without `-ffp-contract=off` trajectories stop being bit-identical. With contraction off and
  no fast-math, neither the compiler version nor inlining can change results (the trace tests check it); no `-flto`. Values cross the API as the reference converts them: config doubles
  become float exactly where `my_init` casts (`(float) unpack(...)`), derived values (`int(n * (1 - dropout))`, the
  `max_speed_mps` default, ...) are computed in double first, as Python does.
- **Threads:** `drive/map_data.h` keeps a process-global map cache. Every function that can touch it takes one
  internal mutex (`g_sim_map_cache_mutex`): `sim_map_cache_*`, `sim_partition_plan`, `sim_vec_env_create`,
  `sim_vec_env_destroy`. Reset, step and log take no lock and may run concurrently on different `SimVecEnv`s;
  shared geometry is read-only after creation (TSan-clean in `tests/env/test_env_pool.cpp` and the trace tests).
  In the reference every worker process had its own cache copy; here all threads share one. The geometry is built
  deterministically, so who builds it first does not change results.
- **Buffers** (`SimAgentBuffers`, caller-owned, one row per agent): observations float32 `[rows][row_float_count]`,
  actions float32 `[rows][2]`, rewards float32, terminals/truncations/masks uint8. Sub-env `i` owns rows
  `[agent_offsets[i], agent_offsets[i+1])`.
- **Seeds** given to the simulator must be below 2^63 (the binding's non-negative int64 rule).
- **Defaults** of `SimEnvConfig` exist only in C++ (`SIM_DEFAULT`); C code always receives a filled struct.
  Enum values equal the simulator's `#define`s (`_Static_assert`s at the top of `sim.c`).

## Fast paths

Replacements for the hottest functions of the reference's step that give its results bit for bit. Each file's
comment gives the argument and the assumptions about the verbatim sources that must be re-checked when `drive/`
changes.

- `fast_observations.h` (2026-11-21): on a node whose cores all simulate, building observations was 60 % of the
  simulator's time, most of it in scalar scans with a hard-to-predict branch per candidate (road segments of the
  ego's neighbourhood; every agent of the sub-environment as a partner candidate, then a selection of the 20
  nearest). It runs these scans 16 candidates at a time with AVX-512, keeps the nearest partners in a sorted register
  buffer in one pass (falling back to the reference's swap order when two are equally far), chooses the road rows
  that survive the YAML's road dropout before writing them instead of after (65 rows per agent instead of 120), and
  leaves every statement that writes an observation value as the reference has it. Since 2026-11-24 it also scans
  the traffic controls 16 at a time, reads the road midpoints and the lanes of road rows from the side table and the
  partners' row fields from a 40-byte copy per agent instead of the 800-byte `Agent`.
- `fast_step.h` (2026-11-24): `c_step` is the reference's with one addition: after the agents moved, it copies what
  `collision_check` reads about every agent once (32 bytes per agent), and `collision_check` then pre-tests 16 agents
  at a time. `update_agent_z` and `find_lane_and_offroad` run the reference's statements on the side table's copies
  of the grid points and of the road points (x, y, z and heading side by side), and `update_agent_z` computes depth
  points only for the points it uses.
- Measured 2026-11-24 on the dev PC (`env_throughput peak 32 30`, 128 maps, against the previous version built by
  the same gcc 16): 5.91 -> 6.35 M agent steps per second with every hardware thread simulating (+7.5 %), 0.424 ->
  0.465 M for one worker alone (+10 %). The loaded simulator waits for map data: under `perf` every hot line is the
  first touch of a list entry, segment record or road point, so less arithmetic shows little there.
- `fast_map.h`: the side table holds copies, built when the first sub-environment on a map is created and freed with
  the last (`sim_fast_map_acquire` / `_release` in `sim.c`, under the map cache mutex): about 0.3 MB per map. A fast
  function runs only when the calling thread's context names its sub-environment (`sim_enter` / `sim_leave` around
  every call from `sim.c`, also the co-simulation setters); otherwise, for example from map loading, it runs the
  reference's function.

- Measured on 2 x EPYC 9755 with every core simulating: 6.55 M -> 8.2 M agent steps per second per 68 hardware
  threads (+24 %); one worker alone on a Ryzen 9950X: 3.22 -> 2.29 ms per step of 1,024 agents (+40 %). The
  loaded node gains less because the simulator waits for memory there: what is left of the road rows' time is
  mostly the cache misses of fetching the candidates' midpoints.
- They run when the CPU has AVX-512 F, BW, DQ, VL and BMI1/2 (`sim_fast_observations_available`); otherwise, and
  for a `SimVecEnv` that asked for it (`sim_vec_env_use_reference_observations`, which switches every fast path;
  trainer: `runtime.reference_observations`; `env_throughput`: `SPC_REFERENCE_OBSERVATIONS`), the reference's
  functions run. `sim_vec_env_fast_paths_active` tells whether all of them run for a `SimVecEnv`.
- To replace another function of `drive.h`: add an `override_definition` call to `override_drive_header.cmake`,
  define the name in a `fast_*.h` as "fast version when `sim_fast_env_for(env)` gives a context, else
  `<name>_reference`", and extend `tests/env/test_fast_observations.cpp` so that a config reaches every branch of it.
  Where the next candidates are: `perf record` on `env_throughput peak` with every hardware thread simulating
  (`perf_event_paranoid` is 2 on the dev PC since 2026-11-24; `tools/profile_sim_loaded.sh` on a cluster node); a
  single worker's profile is dominated by the map preload and tells nothing.

## Linking

Consumers link `spc_sim`, an interface target that names the `spc_sim_c` archive by path. Linking the C target
directly makes CMake add the C compiler's implicit link directory to g++ 16 links; while the C compiler was gcc 15
(until 2026-11-24) the linker then picked GCC 15's `libstdc++.a` (undefined `std::__cow_string` symbols). The
top-level `CMakeLists.txt` also empties `CMAKE_C_IMPLICIT_LINK_DIRECTORIES`, so the wrapper is belt and braces now.

## Tests

- `tests/sim/`: the 16 reference C tests (`tests/drive/*.c` of the reference, compiled unchanged against `sim/drive`
  through a build-tree include directory, run from the reference root), `test_sim_api.cpp` (SimEnvConfig vs the YAML
  via reflection, enum naming, layout, action tables, validation, partition, map cache, map-load failures),
  `sim_drift_check`.
- Bitwise parity with the Python reference: `tests/env/test_env_trace_parity*.cpp` (see `src/env/README.md`); they
  run the fast paths on every machine of this project.
- `tests/env/test_fast_observations.cpp`: every fast path against the reference's functions, bit for bit over every
  buffer and every step in eleven configs (among them collisions and offroad that do not stop the agents, 0.6 s
  steps, and maps of the 128-map training set), each first checking that the fast worker runs all fast paths; and
  the vector partner selection against the reference's loop on tie-heavy lists.
- Under the asan preset the reference C tests run with `tests/sim/ubsan_reference_suppressions.txt`: one known
  out-of-bounds read in the reference's `roll_goals` (`list_goal_lane[current_goal_idx - 1]` with index -1, rolling
  goals with route source) is suppressed; every other UBSan finding stays fatal.

## Known limitations

- Eval mode is ported for the self-play benchmarks only (gigaflow simulation without `eval_training_render`, with
  the failure re-runs' `eval_map_indices` / `eval_scenario_seeds` and the replay capture of their pages); the `*_eval`
  functions refuse the rest. Co-simulation setters and the other `vec_get*` functions are not ported. Parity:
  `tests/env/test_eval_trace_parity.cpp` (`src/env/README.md`), the capture: `tests/eval/test_eval_replay.cpp`.
- Replay simulation mode is ported (partition probing, sub-env creation) but not covered by a parity trace; the
  reference loops forever when no map has controllable agents, `sim_partition_plan` gives up after 100000 empty
  draws instead; and where the reference lets the last sub-env write past its rows (its row count capped at
  num_agents), `sim_vec_env_create` fails with a message.
