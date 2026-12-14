# sim: the simulator behind a C API

The driving simulator of the reference trainer (PufferDrive, package `opengigaflow`, commit `c36636c5`),
compiled as one C translation unit, plus the port of the reference's C binding layer. C++ code reaches the simulator
only through `sim_api.h`; it never duplicates a simulator constant.

## Files

| File | What it is |
|---|---|
| `drive/*.h` | The reference's `opengigaflow/ocean/drive/{drive,map_data,idm,pdm,constants,datatypes,rng,error}.h` at commit `c36636c5`, unchanged. They are this repository's simulator now (no drift check against the reference since 2026-11-25): an edit changes trajectories, so the trace tests' goldens and the fast paths' assumptions (`fast_step.h`, `fast_observations.h`) have to be checked again. |
| `sim_env_config.h` | `SimEnvConfig`: every key of the YAML `env:` section, in YAML order, with the YAML default (C++ only) and a comment. Rules for the reflection-based config system are in the header. |
| `sim_api.h` | The C API (opaque `SimVecEnv`, layout, action tables, validation, partition, map cache, logs). |
| `sim.c` | The translation unit: includes `<drive.h>` once and implements `sim_api.h`. `<drive.h>` is the build tree's copy of `drive/drive.h` (next two rows). |
| `override_drive_header.cmake` | Build step that writes that copy: `drive/drive.h` with the definitions of the functions the fast paths replace renamed to `<name>_reference`, and a prototype of the name in front (same line, so line numbers stay). Stops the build when a definition is not found exactly once. `drive/` itself is not edited by it. |
| `inline_math.h` | `fminf` and `fmaxf` as inline functions that give libm's bits, included before `<drive.h>` so that `drive/` stops calling libm for them. See "Fast paths". |
| `fast_map.h` | The fast paths' shared state: CPU check, switch to the reference, the per-map side table (compact copies of the road data the step reads), the per-sub-environment context `sim.c` sets around each call. See "Fast paths". |
| `fast_observations.h` | Exact AVX-512 versions of the observation code (`compute_observations`, the road observation with its scan, dropout draw and register-transposed rows, the reward-coefficient normalisation, the partner selection seeded by 16/32-lane bitonic sort and the partner and traffic-control rows), float16 rows straight from a per-agent row buffer with tail-only zeroing, with the reference's functions as the fallback. |
| `fast_step.h` | Exact versions of `c_step` (fusing `seconds_stopped` into the collision snapshot), `collision_check`, `check_red_light_violation`, `update_stop_sign_state` (on a per-step snapshot of active red lights and precomputed stop-sign frames), `update_agent_z` (its points 16 at a time, the nearest ones' order from vector compares) and `find_lane_and_offroad` (road-edge tests and lane segment distances 16 at a time) on compact data, with the reference's functions as the fallback. |
| `replay_store_format.h` | The layout of the scenario store of log-replay training (`src/replay/README.md`): one "tape" per logged scenario, with the state of the replayed agents per frame. Shared with the packer in `src/replay`. |
| `replay_store.h` | The store's reader (`sim_api.h` `sim_replay_store_*`): maps the file, checks header and tables at open and a tape on request. `sim.c` also holds the arithmetic the packer takes from the simulator (`sim_replay_remove_bad_trajectory`, `sim_replay_track_state`, `sim_replay_trig_fingerprint`). |
| `replay_tape.h` | Tape environments (`sim_api.h` `sim_tape_maps_*`, `sim_vec_env_create_tape`, `sim_vec_env_tape_*`): sub-environments with one policy-controlled ego in which every other agent replays a tape of the store. See "Tape environments". |
| `tape_frame.h` | A tape environment's replayed agents at one frame, as a view of the frame's block in the store (`SimTapeFrame`): what makes one of them an `Agent` (`sim_tape_frame_agent`), and what the fast paths read in place of `Agent` structs in a lean step. See "Tape environments". |
| `CMakeLists.txt` | `spc_sim_c` (the archive, gcc 16) and `spc_sim` (what consumers link; see "Linking"). |

## Mapping to the reference

| `sim_api.h` | Reference |
|---|---|
| `sim_validate_env_config` | `drive.py` `Drive.__init__` checks (drive.py:156-447), `binding.c` `my_shared` (binding.c:253-268) and `my_init` (binding.c:483-681) checks, in that order |
| `sim_scripted_pedestrian_slots` | `drive.py` `_scripted_pedestrian_slots` (drive.py:637-640), Python `round(x, 6)` reproduced with correctly rounded printf/strtod |
| `sim_observation_layout` | `drive.py` `num_obs` (drive.py:377-400) and `compute_effective_road_obs_count`; cross-checked against `drive.h` `compute_observation_size` on every call |
| `sim_discrete_action_table` | `ocean/torch.py` `action_table` (torch.py:270-283), float32; four classes more with `env.swerve_jerk_mps3` (ours) |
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
  system gcc 15 until 2026-11-24) with `-O3 -fwrapv -ffp-contract=off` in every preset (the reference's flags from
  `setup.py`) plus `-march=x86-64-v4 -mtune=znver5` (`SPC_SIM_ARCH_FLAGS`; user decision of 2026-11-24, the reference
  builds without `-march`). Without `-ffp-contract=off` trajectories stop being bit-identical. With contraction off and
  no fast-math, neither the compiler version, the instruction set nor inlining can change results (the trace tests
  check it); no `-flto`. **No fast-math flag, and none is worth it:** `-ffast-math` gave 14 % on the simulator of
  2026-11-24 morning, but the exact changes of that night took what it gained (libm calls for `fminf`/`fmaxf`,
  divisions one at a time), and on top of them it adds 1.3 % (`-ffinite-math-only` alone 1.6 %,
  `-freciprocal-math` 0.2 %, `-fassociative-math` -0.5 %; dev PC, loaded) while every trajectory would leave the
  reference's. Values cross the API as the reference converts them: config doubles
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

## How far the road rows reach

The road observation has a fixed number of rows (`obs_slots_lane_n` 70, `obs_slots_boundary_n` 50): the nearest pieces of
every lane and edge around the car, so on a road with many lanes they end long before `obs_range_road_front_m` (numbers:
`docs/history/log_replay.md`, "It drives in fog, but that is not why it is slow"). Up to `obs_lane_stride` or `obs_boundary_stride` map segments make one piece, a
straight chord (`merge_strided_observation_segments`, `drive/map_data.h`; a chord ends where the heading has turned by 15
degrees). Longer strides see further with the same rows, but a chord cuts the bends: its middle is up to 0.0086 times the
radius beside the lane.

## Parking goals

GigaFlow's rule: the last goal of a set counts only at `goal_speed` (3 m/s) or less, so a policy brakes for every last goal it
sees, also on an empty highway. In log replay that was what held the highway speed down: with the last goal out of reach the
same models drive 100 to 113 km/h where the human drives 112 to 144, with the goals as trained 74 to 82 (`docs/history/log_replay.md`,
"The stop at the last goal").
`env.parking_goal_share` (ours, 2026-12-08; null, the default, is the reference's rule) replaces it. User: "the policy gets some sort
of flag with the last goal. If the flag is true to policy needs to slow down to 0 m/s to get the goal ... and if not any speed
collects the goal. We can then randomize that in maybe 10% of goals the car has to park?" For every new set of goals it is drawn
whether the last one is a parking goal (probability `parking_goal_share`), which counts only for an agent slower than 0.2 m/s
(`AGENT_STOPPED_SPEED_THRESHOLD`), or counts at any speed. The flag is the goal-speed column of the observation (column 12), which
had shown the constant 3 m/s: 0 (-1) for a parking goal, 20 m/s, the end of its range (1), for any speed. So the row and the
network keep their size (`draw_parking_goal`, `too_fast_for_last_goal`, `drive/drive.h`). `goal_speed` and `goal_reach_requires_speed`
are then not read. The draw is the sub-environment's generator's; without the setting there is none.
Log replay has a share of its own, `extensions.log_replay_parking_goal_share` (0): recorded cars do not react to a car that stops
in front of them. The evaluations of a run with the setting use 0 (`src/eval/eval_config.cpp`, `src/cosim/cosim_env.cpp`): no goal
asks for a stop. Its self-play kilometres per infraction therefore do not compare exactly with a run's under the old rule,
whose agents slow down at every last goal there.

## The braking limit per agent

GigaFlow's jerk model clips every agent's longitudinal acceleration at -5 m/s² (`ACCEL_LONG_LIMIT`), the same for all, and the
policy is not told. So a car ahead never brakes harder than the ego can, and a policy learns gaps and a braking onset that hold
against such cars only: CARLA's cars stop at 7 m/s² and more at full pedal, and against the scenario that stops them
(HardBreakRoute of Leaderboard 2.0) run `k_0151_1000` hit the car ahead in 6 of 7 stops from 15 m/s or more with a gap below 2 s
(`docs/history/town13_val.md`, "Cars ahead that brake hard"; what CARLA's cars brake and accelerate and what real cars
accelerate: `eval/cosim/README.md`).
`env.brake_limit_random_max_mps2` (ours, 2026-12-11; null, the simulator's default, is the reference's constant; a training's
default is 11 since 2026-12-13, `docs/training.md` section 4.3) draws the limit per agent.
User: "Maybe we should set it to random between -5 to -11 and tell the policy about it as an input? then we can configure it at
inference time to match the CARLA cars physical limits."
- **The draw.** With `reward_randomization` each agent's limit is drawn from U(5, the key's value) m/s² with its reward
  coefficients, once per episode (`draw_brake_limit`, called by `generate_reward_coefs`; one draw more from the
  sub-environment's generator, and none without the key). Without `reward_randomization` (the evaluations) it is 5, and in a
  co-simulation what `SimCosimSettings.brake_limit_mps2` names (0: 5; else within 5 to the key's value and only with the key:
  `sim_vec_env_create_cosim` refuses anything else).
- **The dynamics.** `move_dynamics` clips at the agent's own floor (`accel_long_floor`: the constant without the key, so the
  reference's bits). Nothing else changes: the braking jerk stays 15 m/s³ times C_throttle (user: "Lets go more slowly with
  the changes and not do jerk scaling for now"), so the floor is 0.33 s away at 5 m/s² and 0.73 s at 11; a phantom braker
  brakes to its own floor; the comfort thresholds (3 m/s², 5 m/s³) and the positive cap (2.5 m/s² times C_acc) are as before.
- **The observation.** One column after the 18 reward coefficients, -1 at 5 m/s² and 1 at the key's value (`brake_limit_obs`,
  written by `write_reward_target_obs` and by the fast path, `fast_observations.h`): a row has one float more (825 with this key alone),
  `reward_coefficient_count` is 19 and the context encoder has 28 inputs (`coefficient_obs_count`, `sim_observation_layout`).
  The ego's acceleration column keeps its scale (m/s² over 5), so it reaches -2.2 at 11 m/s². An agent does not see another
  agent's limit: against a car ahead it has to assume a hard one.
- **A replay ego starts within its own limits** (2026-12-14; user: "If you think it side effect free fix it then.").
  `init_dynamics_state_from_log` clips the log's acceleration at the car's own floor and, with `env.accel_scale_random_max`,
  at its own cap of 2.5 m/s² × C_acc; without a key that end is the reference's constant, which leaves C_acc out. Until then
  both ends were the constants, so a car that may brake at 9 m/s² started, and saw itself, at 5 at most. Few starts differ:
  NuRec's 1,739 lie between -2.5 and 3.3 m/s², 5 of them above 2.5; in 337 h of nuPlan's training logs (without Las Vegas)
  0.0001 % of the moments are below -5 and 0.025 % above 2.5. No evaluation differs: where one starts from a log, its
  limits are 5 and 2.5.
- **Not touched.** IDM and PDM keep their own limits, and the replay frame's coefficients stay 18 (the page shows the limit
  as the observation's column "brake limit").

Tests: `c_tests/test_drive_dynamics.c` (the floor with and without the key, the same jerk, the draw's range and that there is
none without the key or without `reward_randomization`, the column's values, a replay ego's start with and without the two
keys), `tests/sim/test_sim_api.cpp` (the layout, the column per agent in training, evaluation and co-simulation, what a
co-simulation is refused), `tests/env/test_fast_observations.cpp` (the fast path's rows with the key, float32 and float16).
Checked on the dev PC (2026-12-11): a training of 12 M steps with the key at 11 runs on the FP8 kernels, and `spc_eval`
plays and renders its model (`experiments/scratch/brake_limit_check`).

## The range of the acceleration limit

GigaFlow's jerk model caps every agent's positive acceleration at 2.5 m/s² (`ACCEL_LONG_LIMIT[1]`) times its C_acc, a
reward-conditioning coefficient that training draws per agent and episode from 0.5 U(1/1.5, 1) + 0.5 U(1, 1.5) and shows the
policy (`REWARD_BOUNDS`, 0.666 to 1.5). So no policy has driven a car stronger than 3.75 m/s², while CARLA's ego gives 6.1 m/s²
at full throttle from 5 to 15 m/s and today's family cars 3 to 5 (`eval/cosim/README.md`, "What real cars accelerate at").
`env.accel_scale_random_max` (ours, 2026-12-11; null, the simulator's default, is the reference's draw; a training's default is
3.0 since 2026-12-13) moves the top of the range. User:
"ok lets design a new training ablation based on the higher limit", and to the design: "ok implement k_0162_1000".
- **The draw.** With `reward_randomization` the lower half stays U(1/1.5, 1) and the upper half is U(1, the key) instead of
  U(1, 1.5), with the same two draws from the sub-environment's generator (`sample_accel_scale`, called by
  `generate_reward_coefs`), so the episode's random stream is the reference's and only the values of the upper half
  change. At 3.0 the caps span 1.67 to 7.5 m/s², and 37.5 % of the agents get more than the old top. The value must be above
  1.5 and at most 4 (10 m/s², about what a car's tyres give).
- **The observation.** The same column, scaled over [0.666, the key] instead of [0.666, 1.5] (`reward_coef_bounds`, read by
  `write_reward_target_obs` and the fast path): the layout is the reference's, but a model trained with the key reads the
  column on another scale, so it is another model, and its evaluations read the key from its `config_full.yaml`.
- **The dynamics and the co-simulations.** `move_dynamics` caps at 2.5 m/s² × C_acc as before; the jerk stays 4 m/s³ times
  C_throttle, so 7.5 m/s² is 1.9 s away. Without `reward_randomization` (the evaluations) C_acc is
  `conditioning_accel_scale`, 1 unless a co-simulation names another, which `sim_vec_env_create_cosim` accepts up to the
  key (up to 1.5 without it); the CARLA server's `COSIM_ACCEL_LIMIT_MPS2` names it in m/s² (`src/cosim/README.md`).
- **Not touched.** The comfort term still counts every step above 3 m/s² (nuPlan allows 2.40, `docs/decisions.md`), IDM
  and PDM keep their own limits, and log replay's ego draws C_acc as self-play's agents do (its start: the section above).

Tests: `c_tests/test_drive_dynamics.c` (the reference's draw value for value without the key; with it the lower half and the
generator's state unchanged, the range, the shares below 1 and above 1.5, the observation's bounds, full throttle reaching
7.5 m/s² with the reference's jerk), `tests/sim/test_sim_api.cpp` (refused values, the layout, the draw in training, what a
co-simulation may name with and without the key), `tests/env/test_fast_observations.cpp` (the fast path's rows with the key,
float32 and float16), `tests/config/test_trainer_config.cpp` (default, override, both files),
`tests/env/test_env_config.cpp` (refused values: the env section's checks, which the trainer runs at its start),
`tests/cosim/test_cosim_shadow.cpp` (`COSIM_ACCEL_LIMIT_MPS2` up to 7.5 m/s² for a run trained with 3.0).

## The car's options

GigaFlow's car is the same for every agent but for its size, its strength and how hard it answers: it turns about the centre of
its box, steers by 31.5 degrees and corners at 4 m/s² at most, and does at once and exactly what it is told. The cars of the
evaluations do not: they turn about the rear axle, turn tighter, answer 0.05 to 0.4 s late, and AlpaSim's and CARLA's turn less
the faster they drive (`docs/history/vehicle_dynamics.md`). Ten keys (ours, 2026-12-13; user, to the plan of the vehicle
dynamics report: "Ok implement it and execute the plan doing the 4 ablations individually and a 5th one combining all") make the
training car more like them. All are off by default here; then nothing is drawn and `move_dynamics` computes the reference's
bits. A training has nine of the ten on by default since 2026-12-14, with the values of run `k_0168_1000` without
`env.swerve_jerk_mps3`, which stays `null` (12 actions) and is kept only for existing 16-action policies, to be removed in
the future (`docs/training.md` section 4.3).
What a car *can do* is drawn per agent and episode and told; how it *answers* is drawn and hidden. The draws are
`draw_car`'s, one per key that is on, behind the braking limit's in `generate_reward_coefs`; without `reward_randomization`
(the evaluations) the value in the last column holds.

| Key (`env.`) | The car | Drawn from | Told | Evaluation |
|---|---|---|---|---|
| `steer_limit_random_max_rad` | its largest steering angle, in place of 0.55 rad | U(0.5, key) | one column | 0.55; a co-simulation's `steer_limit_rad` |
| `lateral_limit_random_max_mps2` | its largest lateral acceleration, in place of 4 m/s² | U(4, key) | one column | 4; a co-simulation's `lateral_limit_mps2` |
| `swerve_jerk_mps3` | four actions more: this lateral jerk to either side while the acceleration is held or falls by 15 m/s³ (`null` by default; deprecated, kept for `k_0167`–`k_0169`, to be removed) | | its own actions | the same |
| `grip_circle` | braking, driving and cornering share a circle whose radius is its strongest braking (`brake_limit_random_max_mps2`, which the key needs) | | by the braking limit | 8 m/s² at least |
| `rear_axle_random_max_ratio` | turns about its rear axle, this share of its length behind the box centre | U(0.25, key) | no | 0.28 |
| `understeer_random_max_s2pm2` | drives tan(steering) / (wheelbase (1 + k v²)) | k ~ U(0, key) | no | 0; a co-simulation's `understeer_s2pm2` |
| `steer_lag_random_max_s` | its wheels follow the steering by a first-order lag | U(0, key) | no | 0 |
| `accel_lag_random_max_s` | its acceleration follows the command by a first-order lag | U(0, key) | no | 0 |
| `steer_offset_random_max_rad` | once a minute on average its wheels stand off the steering for 0.3 to 0.6 s | U(-key, key) | no | never |
| `obs_measured_motion` | | | what the car really does, three columns | the same |

- **The rear axle.** The arc of a step is the rear axle's, and the box centre lies `rear_axle_ratio` × length ahead of it along
  the heading. The stored velocity stays the car's speed along its heading, which is the same at every point between the axles;
  the sideways swing of the centre (up to the ratio × length × yaw rate) is not in it. 0.25 to 0.34 spans CARLA's Lincoln (0.26),
  nuPlan's and AlpaSim's cars (0.28) and the classes from small car to truck of a PufferDrive fork (0.30 to 0.34).
- **The steering limit** replaces `MAX_STEERING_ANGLE_RAD`; the rate of 0.6 rad/s stays. `c_set_agent_states` lets a
  co-simulation's car stand at a limit above `STEERING_LIMIT`.
- **The swerves** (`env.swerve_jerk_mps3`, off by default since 2026-12-14 and slated for removal once the 16-action policies
  `k_0167_1000` to `k_0169_2000` no longer need loading) are the classes 12 to 15 behind the reference's 12 (`sim_discrete_action_jerks`), so the policy has 16 logits, as many
  as the bf16 heads and the evaluation's action kernel take; a full product of five lateral jerks would have 20. A lateral
  action of 1 is then the key's jerk (`sim_jerk_lat_scale`). C_steer scales them as every lateral jerk.
  *No (-4, ±15) is missed* (2026-12-14, to a reviewer's note; `experiments/scratch/swerve_classes/`). The classes are jerks:
  under (0, ±15) a car that brakes gently goes on doing so. The evaluations drive the mean over the classes, which reaches
  every pair between (-15, ±15) and (0, ±15): on longest6 v2, above 3 m/s, a fifth of the steps in which `k_0168_1000` and
  `k_0169_2000` steer with more than 4 m/s³ brake with 1 to 8 m/s³. In training, one class per step, the pair would lengthen
  a dodge of about 2.4 m in 1.5 s by 0.5 to 4.4 cm on average. The scale changes no motion: table and `move_dynamics` use the same
  one, and the recorded drives have 15.0 m/s³ per unit of lateral action.
- **The grip circle** (`cut_to_grip`) cuts a demand beyond it back along its own direction, after the limits of each axis. So a
  told braking limit is met when the car brakes straight, and less is left in a corner. This is what tyres do once they slide:
  the car runs wide and does not spin, as one with stability control. It has no draw of its own: the braking limit's 5 to 11
  m/s² are a wet and a dry road. In the evaluations the radius is 8 m/s² at least (`GRIP_EVAL_MPS2`): the 5 m/s² that the
  reference's car brakes with there is a choice and not its tyres, and as a radius it would keep the car from braking and
  cornering at once as the reference's does.
  *The lateral limit and the circle hold the command, not the motion* (2026-12-14, to a reviewer's note;
  `experiments/scratch/lateral_recompute/`). Behind them `move_dynamics` sets `accel_lat` anew, as the reference does: the speed at
  the step's end squared times the curvature of the angle that the wheels have reached, and they turn back by 0.6 rad/s at most. So a
  car that accelerates hard out of the full lock can go beyond both: a 4.5 m car with the strongest engine up to 1.5 times its
  lateral limit (1.7 with the swerves), for three steps at most, at 4 to 9 m/s; the evaluations' cars 1 % at most in such a launch.
  The policies do not do it: `k_0168_1000` and `k_0169_2000` in training's self-play (171 million moving steps) were over the
  lateral limit for this reason in 1 step and over the circle in 110, and in none of 1.9 million starts from below 1 m/s. An
  understeering car that brakes in a corner is up to 8 % over the lateral limit, which is the one at the step's first speed
  (0.0008 % of the steps). A clip behind the recomputation would not hold the car: the path of such a launch stays the same to
  1 cm, and a policy that steers back would read 0 while the car still corners at 4.6 m/s².
- **The lags** are solved exactly over a step (`lag_behind_ramp` for the acceleration, whose command the reference integrates as a
  straight line; `lag_behind_constant` for the steering, which the reference applies for the whole step), so a lag shorter than
  the step of 0.3 s counts too. A car that stops has no acceleration left to catch up with.
- **Understeer** is per metre of wheelbase, so that a short car answers as a long one: AlpaSim's car has k = 0.00122, CARLA's
  0.00025 to 0.00065. `accel_lat` stays the command, what the steering would give without understeer. The lateral limit, the
  comfort thresholds and the grip circle are the road's: an understeering car may ask for 1 + k v² times as much
  (`lateral_command_limit_mps2`), or it could not follow a motorway's curve at 30 m/s. A co-simulation names how its car
  understeers behind the commands it gets (`SimCosimSettings.understeer_s2pm2`): 0 but for AlpaSim with the commands as they are
  (`src/cosim/README.md`). Until 2026-12-14 the limit alone allowed a co-simulation what the key's value would need
  (`docs/history/vehicle_dynamics.md`, "The lateral limit in the co-simulations").
- **The steering offset** is CARLA's ControlLoss scenario, which adds up to 3.4 degrees to the steering near three patches. Its
  effect is at most 3 m/s² (`STEER_OFFSET_MAX_ACCEL_MPS2`): the angle that nudges a car in town would throw it off a motorway.
- **The measured motion** (`write_ego_obs`): yaw rate in rad/s, longitudinal acceleration over 5 and speed × yaw rate over 4 m/s²,
  the scales of the commands' columns, behind the ego's 11. The commands' columns stay the commands, as in every co-simulation.
  A policy without memory sees in the pair how its car answers. The pose noise is not in it. A co-simulation writes it
  with `sim_cosim_set_agent_measured_motion` (`src/cosim/README.md`).
- **A replay ego** (`init_dynamics_state_from_log`) starts on the log's path: an understeering one steers for more than the path takes.

The layout: a column each for the steering and the lateral limit behind the braking limit's (`write_limit_obs`, shared with the fast
path; -1 at the low end of the draw, 1 at the key), three for the measured motion, so another model for each of them, for the
swerves another output layer. Not in it: the reaction of IDM and PDM cars, which keep their own models. A tyre model: what one
adds at a step of 0.3 s is the build-up of the side force within 0.05 to 0.1 s; its steady state is the understeer, and
its end the grip circle (`docs/history/vehicle_dynamics.md`).

Tests: `c_tests/test_drive_car_options.c` (without the keys nothing is drawn and nothing read; each draw's range and the
generator's state; a car drawn without lag, understeer and offset drives the reference's path bit for bit; the rear axle's path is
the reference's centre's; the limits, the swerve, the circle; the lags against 30,000 Euler steps; a steady turn; a replay
start; a co-simulation's car at its told limit on the road; the offset's rate, length and worth; the columns),
`tests/sim/test_sim_api.cpp` (refused values, the layout, the action table, what a co-simulation may name and command),
`tests/env/test_fast_observations.cpp` (the fast paths with every key on, float32 and
float16), `tests/cosim/` (what each co-simulation tells and measures; nuPlan's and AlpaSim's own cars driven to the told limit). Breaking the C code in 29 places, one at a time, fails the
first of them every time (2026-12-13).

## Wrecks that are cleared

An agent that collides, leaves the road or runs a red light or a stop sign is stopped (`*_behavior: stop`) and stands there to
the episode's end, up to 6 minutes: a wreck. In the world that `k_0162_1000` was trained in, 9.7 % of the vehicles present are
wrecks, and since a red light lasts at most 10 s they are nearly all that stands for long: of the vehicles that have stood for
20 s 93 % are wrecks, and 4 % move within the next 10 s. So the policy learns that a standing vehicle never moves again and
drives around it, or takes another way; on Town13 that ends a third of the route runs (`docs/history/town13_val.md`, "Blocked
turns", with the measurement).
`env.wreck_clear_share` (ours, 2026-12-13; 0, the simulator's default, is the reference; a training's default is 0.75 since
run `k_0163_1000`) lets wrecks leave. User, to that finding: "Implement
that and queue a training run as an ablation."
- **The rule.** In its first step as a wreck an agent draws whether waiting clears it (probability `wreck_clear_share`) and
  after how long, U(3, 20) s (`clear_waited_wrecks`, `drive/drive.h`; two draws from the sub-environment's generator per wreck,
  none without the setting). The time runs only in steps in which another agent waits for it: an agent that is no wreck,
  slower than 1 m/s, with the wreck's centre ahead of it and less than 10 m away (`WRECK_*`, `drive/constants.h`). Then the
  wreck is removed, in the same step for everyone's observation, collisions and all. The other wrecks stay to the end, so going
  around what does not move is still learned.
- **Why waiting and not time.** If wrecks left by themselves, or once anyone had passed, those that have stood for long would
  still be the ones that stay, and a long stand is what a policy sees of CARLA's blocking cars. So how long a wreck has stood
  says nothing about whether it will leave, and how long the agent itself has waited, which it sees, does.
- **Why 10 m.** The car of CARLA's BlockedIntersection leaves 10 s after the ego has come within 13 m, centre to centre. A
  policy that learns to wait within a longer distance could stop too far away there.
- **Why from centre to centre, and no test for the lane** (measured 2026-12-14, `experiments/scratch/wreck_waits/`). Training's
  vehicles are 0.8 to 7 m long, so even the longest two are 9.5 m apart at a gap of 2.5 m; wrecks of 5.5 to 7 m left as often
  (52 %) as those under 4 m (46 %). On Town13 the ego waits before it has finished its turn: the car stood outside a corridor of
  half the two widths + 0.5 m in 58 of `k_0163_1000`'s 99 waits within the 13 m, and in 25 of 44 of `k_0162_1000`'s, trained
  without the rule. The price: in about half of the time that runs nobody stands behind the wreck in its lane, and in 19 % only
  agents that stand for a light, a stop sign or another vehicle or are erratic (`k_0163_1000`'s policy, 556 wrecks).
- **What does not change.** The observation, the network and the rewards; the wreck's own agent stays out of the episode
  (mask 0, terminal), counts as inactive (`inactive_agent_threshold`) and does not come back. Only training's self-play has
  it: the function returns at once in eval mode, in a co-simulation and in log replay, so a run's evaluations are the same
  with and without it.

Tests: `c_tests/test_drive_wrecks.c` (nothing drawn and nobody removed without the setting, in eval mode, in a co-simulation
and in replay mode; the time's range and mean, the share, who counts as waiting, a wreck's way through `c_step` and the
next reset), `tests/env/test_fast_observations.cpp` (the fast `c_step` against `drive.h`'s with the setting, both transports, and
that wrecks do leave a crowded road), `tests/env/test_env_config.cpp`, `tests/sim/test_sim_api.cpp` and
`tests/config/test_trainer_config.cpp` (refused values, the default, both files).

## Turn gates

Self-play's goals are one to three points on a random lane walk, 20 to 200 m apart, each counting within the agent's goal radius,
drawn from 2 to 12 m for the episode. 69 % of the walks are thrown away because the lane's heading changes by more than
`goal_heading_max_deg`, so a goal rarely lies in front of a turn with the next one behind it, as the goals of CARLA's routes do at
every junction. `env.turn_gate_share` (ours, 2026-12-14; 0, the default, is the reference) puts them there; `src/cosim/README.md`,
"Goal lanes and turn gates", has CARLA's half. User: "keep 10 m on straight multi-lane cruising segments and place a tighter (3–4 m)
pre-junction gate goal on the mandatory turn-connector entry lane whenever the route changes road/heading at an upcoming junction
(both in CARLA route generation and in self-play route-goal sampling). [...] Can you implement it and test it?"
- **The gate** (`chain_gated_goals`, `turn_needs_its_lane`, `drive/drive.h`). For the given share of the turns on the way to a goal
  that one lane alone takes, the end of that lane becomes a goal of its own in front of it. One lane alone takes a turn when its
  connector turns by 30 degrees or more, a lane of the same direction ends 2 to 5 m beside it, and no exit of that lane ends
  beside the connector's end in its direction (`TURN_GATE_*`, `drive/constants.h`): 226 of the 924 such turns of the eight towns. A
  turn without a lane beside it has no gate, as the radius changes nothing there (`src/cosim/README.md`).
- **Its radius** is drawn for every set of goals from U(2, `turn_gate_radius_max`) m, 2.5 by default, and never above the agent's own.
  Not the 3 to 4 m of the proposal: the lanes of the maps are 3.1 to 3.5 m apart, so from 3 m on a gate is reached from the lane
  beside. The goal-radius coefficient holds the radius of the current goal (`set_current_goal`), so the reach test and the
  observation's column, which the network has as ever, follow it.
- **The walk** may turn by more than `goal_heading_max_deg` when it has a gate. A set still has at most `num_goals` goals, gates
  included, and never ends with a gate, as the last goal has rules of its own. A gate pays `reward_goal`.
- **A gate that the agent passes on another lane** (`missed_turn_gate`: in this step its radius fell behind the agent, at most 8 m
  beside it and driving within 60 degrees of its lane) is skipped without a reward, as CARLA's harness skips a passed goal: an
  agent does not turn back for it.
- **What it changes** at a share of 1 over the eight towns: 9.2 % of the goals are gates (8.6 % of longest6's, 3.6 % of Town13's),
  17.7 % of the sets have one, 2.11 goals a set instead of 2.00, 75 m between goals instead of 80. Town01 and Town02, whose roads have
  one lane a direction, have none. It costs 0.13 µs per set of goals. Only training's self-play has it: evaluations, the
  co-simulations and log replay draw the reference's goals, and without the option nothing is drawn or computed differently.
- **What to expect of it**: little for the choice of lane. `k_0169_2000`, trained without, reaches 98.0 +- 0.4 % of the gates it is given
  in this world and the goal behind them in 99.4 % (1,467 gates, `experiments/scratch/gate_goals/probe/gate_watch.cpp`). No full run has
  been trained with it.

Tests: `c_tests/test_drive_turn_gates.c` (which turns need their lane, against a search through all lanes of three towns; the
recorded walk against the reference's; where gates lie and what follows them; the share; the radius after a reset; a gate reached from
its lane, skipped from the lane beside, and kept by an agent that comes towards it; the reference's goals and draws without the
option and in eval mode), `test_sim_api.cpp` and `test_env_config.cpp` (refused values).

## CaRL reward mode

`env.reward_mode: carl` (ours, 2026-11-27; the user's design after CaRL, arXiv 2504.17838, for the on-policy study of
`docs/results.md` section 1.5; its runs: section 1.3). The default, `gigaflow`, is the reference's reward:
`compute_rewards_gigaflow` is the old body of `compute_rewards`, moved, and that mode writes the same bits as before.
- **Reward.** Only a reached goal pays: `reward_goal` times the factor of the ride to it (from the last goal or the
  episode's start), the product over the soft penalties of 1 - strength x share. It never falls below the product of
  (1 - strength). The last waypoint of a set pays nothing when reached faster than the goal speed (GigaFlow's rule).
  - State penalties count by the share of the ride's distance spent in them, each metre weighted by its severity in
    [0, 1] (`carl_state_severities`): lane centre beyond 0.5 m from the lane centre plus the agent's center bias,
    rising linearly to 1 at the lane marking (the lane's width at the agent, `Agent.lane_width_m`), where GigaFlow's
    lane-centre term applies (heading within 60 degrees of the lane); wrong way -cos(heading to the lane), GigaFlow's
    lane-alignment penalty; overspeed (speed - limit) / 2.23 m/s, at most 1 (CaRL: full at 8 km/h over); reverse 1
    while reversing.
  - Comfort: `compute_metrics`' three tests (longitudinal acceleration above 3 m/s^2, lateral above 3, jerk above 5
    m/s^3), each part once per ride; factor 1 - strength x parts / 3.
  - Hard infractions end the agent's episode (the infraction behaviours) and subtract `carl_terminal_penalty` at a
    collision or a red-light violation (CaRL's choice). Default 0, the user's decision: early in training a random
    driver earns about 0.002 per episode before it crashes, so a larger penalty makes standing still the better
    choice again (`docs/results.md` section 1.5, "Standing still").
  - `carl_gigaflow_penalties` (default false; user, 2026-11-29: "draw from the same uniform distribution as
    gigaflow"): also GigaFlow's own penalties, as `compute_rewards_gigaflow` charges them, at all four hard
    infractions: collision the collision coefficient + 0.1 per m/s of speed, off-road the off-road coefficient, red
    light and stop sign the stop-line coefficient. The coefficients are GigaFlow's: drawn per agent and episode from
    `REWARD_BOUNDS` (U(0, 3), U(0, 3), U(0, 1)) with `reward_randomization`, `reward_collision`, `reward_offroad`
    and `reward_stop_line` without it (the evaluations: 3, 3 and 1), and the actor sees them in their observation
    columns over GigaFlow's ranges, so one run trains every level and an evaluation picks one. The draws are taken
    with the switch off too (and then set to 0), so the random stream does not depend on it.
  - `carl_velocity_reward` (default 0, off): GigaFlow's velocity term (dt x max(cos, 0) per step above 2.5 m/s) times
    the ride's factor, for the case that agents do not start moving early in training; nothing for standing still.
  - `carl_share_length_m` (default 0, off; user, 2026-11-30): wrong way and overspeed count their severity-weighted
    metres against this fixed length instead of the ride's distance, at most 1 (`carl_ride_share`), so a metre costs
    the same on any ride. At 30 m and strength 0.9 a metre of full wrong-way driving costs 0.9 / 30 = 3 % of the goal
    (GigaFlow's lane-alignment term about 2.75 % at 8 m/s with the evaluation's coefficients); over the ride's
    distance it cost 0.45 to 4.5 % (rides of 20 to 200 m in training). The factor still never falls below the
    product of (1 - strength). Lane centre and reverse keep the ride's distance.
- **Strengths** `carl_<penalty>_strength` (default 0.5 each): with `reward_randomization` an agent draws U(0,
  strength) per episode, without it (evaluation) it takes the strength. They sit in the reward-coefficient slots of
  GigaFlow's terms of the same kind (`CARL_STATE_COEF`; comfort's slot for comfort), normalized over [0, strength]
  in the observation (`reward_coef_bounds`); the slots of GigaFlow's other terms hold 0 (with
  `carl_gigaflow_penalties` the collision, off-road and stop-line slots hold GigaFlow's coefficients), the velocity
  slot `carl_velocity_reward`. The observation keeps its columns.
- **Value-head-only columns.** The reward depends on the ride's state, which the actor's columns do not show. Nine
  columns behind the valid counts hold it for the critic head only (`write_carl_critic_obs`, like CaRL's value
  measurements): the ride's distance / 100 m (at most 4), the four shares (those the factor uses, so with
  `carl_share_length_m` the fixed-length ones), the three comfort flags and the factor so
  far; `SimObservationLayout.critic_feature_count`, and `src/policy/policy.hpp` ("Value-head-only inputs"). A
  truncation writes them with the pre-reset observation, so the bootstrap value sees the ride. As in GigaFlow mode the
  time limit, the early reset and the resample are truncations the trainer bootstraps, so the critic needs no time
  left (CaRL's CARLA timeout is a termination and needs one).
- **Logs.** The infractions' rates as in GigaFlow mode; `reward_components/goal` is the paid goal reward,
  `reward_components/collision` and `red_light` the terminal penalty (with `carl_gigaflow_penalties` plus GigaFlow's,
  which also fills `offroad` and `stop_sign`), `reward_components/velocity` the velocity term, the other components 0. Four more keys, `carl/<penalty>_share` (sim_api.h): the mean over agents of the share of an
  agent's distance spent in that state penalty (over the distance also with `carl_share_length_m`, so runs compare).
  The mean factor of a paid goal is `reward_components/goal` /
  `num_goals_reached` (with `reward_goal` 1).
- **Tests:** `tests/sim/c_tests/test_drive_carl_reward.c`.

## The human's pose in log replay

`env.human_pose_reward` (ours; user, 2026-12-09: "the policy gets rewarded for being close to the human position
during log replay ... It is only meant to regularize such that everything else equal the policy will prefer human like
actions"). Default 0, off: no reward, no column, the same bits as before. `docs/history/human_pose_reward.md` ("A reward for being
where the human is") has what the local tests showed.
Kept in the code and off (user, 2026-12-10, `docs/decisions.md`): in full runs it helped in no evaluation and cost
nuPlan progress from 0.05 per second on, because more than half of it is paid for standing while the human stands
and that timing is learned per log (`docs/training.md` section 4.2). The strength to come back to with more data and
a benchmark that scores closeness to the human is 0.05 with `extensions.truncation_value_max=30` (`k_0159_1000`).
- **Reward.** In replay mode an agent with a log earns `human_pose_reward x dt x share` per step, on top of either
  reward mode's own terms (`compute_reward_human_pose`, called by `compute_rewards`): a reward per second, as
  GigaFlow's shaping terms are. The actor's columns do not show the logged pose, so the policy has to tell from the
  traffic where a human would be.
- **Share** (`human_pose_relation`): 1 at the pose the log has at the same step (frame `env->timestep`), falling
  linearly to 0. The distance is the mean over the four corners of the agent's box of the way from the corner at the
  agent's pose to the same corner at the logged pose (the agent's own length and width for both), each way measured
  in radii in the human's frame: its part across the human's heading divided by `human_pose_reward_radius_m`, its part
  along it by `human_pose_reward_along_radius_m`. `share = max(0, 1 - mean)`.
  - With equal headings and equal radii this is the user's cone over the centres' distance ("within 2 meters radius
    ... starts at 0 and then increases its strength the closer the center of the policy vehicle is to the center of
    the human vehicle").
  - The corners make the heading count without an angle in the formula (the user's "distance between the 4 corner
    points"): a box turned by an angle a about its centre moves each corner by 2 sin(a / 2) times the half diagonal
    (4.5 cm per degree for a 4.6 m x 1.9 m car).
  - Two radii because a policy's ego leaves its log along the road far sooner than across it (`docs/history/human_pose_reward.md`,
    as above).
- **Who earns nothing:** a self-play agent (no log), a step behind the log's end, a frame the log marks invalid, and
  an ego the reset stopped (its rewards are not computed). The step that removes an ego at its route's end pays, as
  it pays the other terms.
- **Value-head-only columns** (`human_pose_critic_inputs`, `write_human_pose_critic_obs`, behind the CaRL mode's
  nine): a self-play row has no such reward and what a replay row still earns depends on the logged pose, neither of
  which the actor's columns show. Only with the reward on.
  - `flag`: one column, 1 while the agent has a logged pose at this step, 0 in every self-play row.
  - `pose` (default): the flag and six more: the share, the human's centre in the agent's frame ahead and to the
    left as m / (|m| + 5 m), sine and cosine of the human's heading minus the agent's, and the human's logged speed
    minus the agent's signed speed as v / (|v| + 5 m/s). All 0 without a logged pose.
  - `none`: no column; the critic then sees a replay row as a self-play row.
  - `flag` and `pose` need the shared network (`src/policy/policy.hpp`, "Value-head-only inputs"); a truncation
    writes the columns with the pre-reset observation, as the CaRL mode's.
- **Logs.** Two keys behind the CaRL mode's four (`sim_api.h`, keys 44 and 45; a log without the option ends before
  them): `reward_components/human_pose`, the reward's sum per episode, and `human_pose_share`, the mean share over
  an agent's steps (1: always at the logged pose). Both are "no metric" in self-play, so a training has them as
  `log_replay/...` only.
- **Tests:** `tests/sim/c_tests/test_drive_human_pose.c` (the geometry, the columns, the reward in both modes, the
  log), `tests/replay/test_replay_tape.cpp` (the tape's log of the ego is the reference's; an ego that follows its
  log earns the whole rate at every step; fast paths and float16 rows), `tests/ppo/test_trainer_log_replay.cpp` (a
  training with each kind of columns).

## Fast paths

Replacements for the hottest functions of the reference's step that give its results bit for bit. Each file's
comment gives the argument and the assumptions about `drive/` that must be re-checked when it changes.

- `fast_observations.h` (2026-11-21): on a node whose cores all simulate, building observations was 60 % of the
  simulator's time, most of it in scalar scans with a hard-to-predict branch per candidate (road segments of the
  ego's neighbourhood; every agent of the sub-environment as a partner candidate, then a selection of the 20
  nearest). It runs these scans 16 candidates at a time with AVX-512, keeps the nearest partners in a sorted register
  buffer in one pass (falling back to the reference's swap order when two are equally far), chooses the road rows
  that survive the YAML's road dropout before writing them instead of after (65 rows per agent instead of 120), and
  leaves every statement that writes an observation value as the reference has it. Since 2026-11-24 it also scans
  the traffic controls 16 at a time and reads the partners' row fields from a 40-byte copy per agent instead of the
  800-byte `Agent`.
- `fast_step.h` (2026-11-24): `c_step` is the reference's with one addition: after the agents moved, it copies what
  `collision_check` reads about every agent once (32 bytes per agent), and `collision_check` then pre-tests 16 agents
  at a time. `update_agent_z` and `find_lane_and_offroad` run the reference's statements on the side table's copies
  of the grid points and of the road points, and `update_agent_z` computes depth points only for the points it uses.
- **The second pass of 2026-11-24 (evening; PLAN.md section 10, entries from 19:53):** a loaded simulator spent about
  15,000 cycles and 25,000 instructions per agent and step with 95 second-level cache misses; what follows brought
  it to about 11,300 cycles, every value still the reference's (`test_fast_observations`, the trace tests):
  - **Float16 rows straight from the agent's row** (`sim_vec_env_publish_float16`, `sim_api.h`): the fast
    `compute_observations` builds one agent's row in a thread-local buffer (3.3 KB, first-level cache) and converts it
    there with non-temporal stores. Before, a sub-environment's float32 rows went through a shared scratch of up to
    495 KB, half of a core's second-level cache (all of it with the SMT sibling's), which pushed the map data out.
  - **`fminf` / `fmaxf` inline** (`inline_math.h`): the reference calls them 82 times, twelve per road-edge segment in
    the off-road test; each was a libm call. The inline form is glibc's own instruction sequence as C and calls libm
    only for a NaN (`the_inline_fminf_and_fmaxf_return_libms_bits` compares 8 M pairs).
  - **The road dropout's draws** without `rng_below`'s division per draw (a low word of at least the range is
    accepted without computing Lemire's rejection bound), with the generator's state in registers, and the draws
    made before the swaps they decide.
  - **Road-edge segments 16 at a time** (`sim_first_crossing_edge`): the reference's quick test (all four projected
    end points beyond one face of the agent's box) on the side table's edge points; the 0.26 segments per agent it
    does not rule out get the reference's function. The lanes in front of the first crossed edge are scored
    afterwards, the same lanes in the same order.
  - **Lane segment distances 16 at a time** (`sim_scan_lane_segment_range_avx512`), with the reference's first
    smallest distance.
  - **The road observation in two phases** (then `write_road_obs_avx512`; since the third pass
    `select_road_obs_avx512` and `write_selected_road_obs_avx512`): both kinds' candidates are scanned and thinned
    by the dropout (lanes first, as in the reference: the draws keep their order) before either kind's rows are
    computed, 16 rows at a time (vector divisions, the rows' records and lane-graph distances by gathers), so the
    data a selection names is in flight while the other kind is scanned. The scan reads an 8-byte midpoint per
    segment (`SimSegmentMidpoint`, 40 KB per map) instead of the 32-byte record, and the next agent's lists are
    prefetched.
  - **Compiler flags:** `-march=x86-64-v4 -mtune=znver5` (under 2 % by themselves).
  - **Tried and dropped (each measured):** counting instead of the sorted buffer for the partner selection (slower:
    a bound from 32 samples keeps 60 % of the candidates), prefetching the next agents' grid cells and lane query
    lists in `c_step` (1 % slower), the road scan on the 32-byte records with the rows vectorised (1 % slower than the
    midpoint array).
  - **What limits it now** (perf, dev PC, every hardware thread simulating): about 50 fills from the third-level
    cache and 2 from memory per agent and step, spread over the lists, the rows' records, the agents' own structs
    (800 bytes each) and the grid; no single function above 12 %. The agents of a worker are spread over a map and
    each brings its neighbourhood in cold, so what is left is per-agent data that no table of the map can make
    smaller.
- **The third pass of 2026-11-25 (night; PLAN.md section 10, entry of 2026-11-25 01:03):** no single limit is left.
  Counted on the dev PC with every hardware thread simulating (`perf stat -M PipelineL1,PipelineL2`): of a thread's
  dispatch slots 24 % retire instructions, 30 % go to the core's other hardware thread, 22 % wait on the back end
  (12 memory, 10 execution), 19 % on the front end (22 instruction-cache fills per agent and step: the two threads
  of a core run different parts of a 250 KB unit, and the agents' data pushes code out of the second-level cache)
  and 5 % are mispredicted. An agent step is about 20,000 instructions, 260 scalar divisions and 59 mispredicted
  branches. What still helped, every value the reference's:
  - **Partner rows:** their nine divisions per row (150 of the 260) run 16 values at a time over the block of rows,
    after the reference's statements stored the dividends (`sim_divide_rows`): +0.8 %. So the divider was not a
    limit either.
  - **The road selection of both kinds in one function** (`select_two_road_kinds_avx512`): the dropout's draws made
    from the generator's outputs 8 at a time and the two kinds' swaps taking turns
    (`sim_subsample_two_road_kinds`), the traffic-control rows written between the selection and the road rows
    (the rows' records are prefetched at the selection), and three helpers forced inline (`SIM_FORCE_INLINE`: the
    candidate scan, the lane segment scan, the road-edge test): +2 % together (the inlining alone +1 %, the new
    order alone nothing).
  - **The height update** (`update_agent_z_fast`): the 3 x 3 cells' points 16 at a time from one block of x, y, z
    and entity indices per cell (`SimFastMap::grid_blocks`), and the order of the nearest points from vector
    compares (`sim_average_nearest_z`: each point's place is the number of nearer points plus the equally near
    ones in front of it) instead of libc's `qsort`, which called the comparison through a pointer; `qsort` stays
    for more than 32 points or a NaN distance. +1.3 % together with the vector draws.
  - **Tried and dropped (each measured):** the traffic-control selection and its rows' divisions in vectors (1 %
    slower: their few values are loaded as vectors right behind the scalar stores that wrote them, and such a load
    waits until the stores have left the store buffer), and that selection as the reference's swaps in two
    registers (1.1 % slower: 18 controls on average, and the scalar passes overlap with the work around them where
    the register version is one chain); `-O2`, `-funroll-loops -fpeel-loops -ftracer`,
    `-fno-tree-vectorize`, 64-byte alignment and `-fno-inline-functions` for the unit (0 to -1.5 %); a
    profile-guided build (+3.4 % with one profile, +0.8 % with the next: what it gained was the inlining that is
    now forced by hand, and it needs a profile file that goes stale with every change of the simulator); forcing
    the partner selection or the road rows inline (-1 %); four arrays instead of one block per cell for the grid
    points (the same speed).
  - The per-kind fast path `write_road_obs_kind` (its own override of the reference's function) had no caller left
    after the two-phase road observation and is gone; an ego without a cached neighbour list gets the reference's
    `write_road_obs` whole.
  - The unit still builds for the baseline x86-64 (`SPC_SIM_ARCH_FLAGS` empty): the fast paths carry their own
    target attribute (`SIM_AVX512`, which now names F16C for the half-float conversion of the second pass, and
    which the callers of the forced inlines need too). Checked by compiling it that way and running the simulator
    tests on that build (2026-11-25); no preset builds it.
- **The fourth pass of 2026-12-03 (`fast_observations.h`, `fast_step.h`, `fast_map.h`, `override_drive_header.cmake`):**
  every value still bit-identical (`test_fast_observations` 19/19, trace parity suites, and 4-rank deterministic
  `final_model.safetensors` SHA-256 on `rtx-01`, job 12741):
  - **Register-only `sim_store_road_rows` and tail-only row zeroing** (`fast_observations.h`): 8 road rows at a time
    transposed in ZMM registers (`_mm512_shuffle_f32x4` + `_mm512_permutex2var_ps`, 3 ZMMs for 6-column boundaries, 5
    ZMMs for 10-column lanes) instead of a 640-byte stack spill + scalar `memcpy` scatter (avoiding narrow-store to
    64-byte-load forwarding stalls into `sim_stream_row_float16`), and zeroing only unfilled slot tails (~184 B)
    instead of upfront `memset(obs, 0, 3296)`.
  - **Bitonic-seeded, single-pass `select_nearest_partners_sorted_avx512`** (`fast_observations.h`): the first 16 or 32
    candidates are sorted in registers by a symmetric 10-stage bitonic network + 4-stage merge, `watch_lane = to_write`
    (`< 32`) tracks the `(to_write + 1)`-th smallest key in-register inside the candidate loop (updating `threshold` on
    each insertion and catching boundary ties without a second pass over `dist_sq`).
  - **Vectorised `write_reward_target_obs_avx512`** (`fast_observations.h`): `reward_coef_bounds` precomputed once per
    `compute_observations` call and all 18 reward coefficients normalised 16 lanes at a time.
  - **Traffic-control step snapshot and fused `seconds_stopped` pass** (`fast_step.h`, `fast_map.h`): `c_step` updates
    `seconds_stopped` inside the `collision_check` snapshot pass (one read of the 800-byte `Agent` structs instead of
    two) and builds `SimTrafficSnapshot` once per step (active red lights at `env->timestep` and precomputed
    `StopLineFrame` for valid stop signs, eliminating per-agent `cosf`/`sinf` calls), with 16-wide AVX-512 distance and
    height pre-filters in `check_red_light_violation` and `update_stop_sign_state`.
  - Measured: dev PC (`env_throughput peak 32 8`, pinned, `SPC_DEDICATED_MAPS=0/16`) 13.15 -> 14.32 M agent steps/s
    (+8.9 %); `rtx-01` (4 ranks x 60 CPUs, 128 workers per rank, job 12741) simulator peak 12.88 -> 13.67 M agent
    steps/s per rank (+6.1 %), slowest-rank rollout 1.428 -> 1.378 s (-50 ms, -3.5 %), `MFU_rollout` 26.12 -> 27.05 %,
    half-scale SPS 22.80 -> 23.19 M (+1.71 % at identical 0.277 kept fraction).
- Measured on the dev PC (`env_throughput peak 32 15`, pinned, `SPC_DEDICATED_MAPS=0/16`: four maps per
  third-level cache as on a training node): 9.61 M agent steps per second before the second pass of 2026-11-24,
  12.8 M after it (+33 %), 13.35 M after the third (+4.7 %, +39 % in all). The first pass of 2026-11-24 had
  given +7.5 % (5.91 -> 6.35 M with all 128 maps). On a cluster node (2 x EPYC 9755, 128 workers on 60 CPUs per
  instance): the second pass +30 % (8 instances on an idle node, 10.2 -> 13.3 M each), the third +3.2 % (5
  instances, both binaries in turns on the same cores, job 8566).
- `fast_map.h`: the side table holds copies, built when the first sub-environment on a map is created and freed with
  the last (`sim_fast_map_acquire` / `_release` in `sim.c`, under the map cache mutex): about 1 MB per map (grid
  points, segment records and midpoints, element headers, road points as records and as three arrays, the
  road-edge points and each lane query entry's edge segment). A fast function runs only when the calling thread's
  context names its sub-environment (`sim_enter` / `sim_leave` around every call from `sim.c`, also the
  co-simulation setters); otherwise, for example from map loading, it runs the reference's function.

- Measured on 2 x EPYC 9755 with every core simulating: 6.55 M -> 8.2 M agent steps per second per 68 hardware
  threads (+24 %); one worker alone on a Ryzen 9950X: 3.22 -> 2.29 ms per step of 1,024 agents (+40 %). The
  loaded node gains less because the simulator waits for memory there: what is left of the road rows' time is
  mostly the cache misses of fetching the candidates' midpoints.
- They run when the CPU has AVX-512 F, BW, DQ, VL, BMI1/2 and F16C (`sim_fast_observations_available`); otherwise, and
  for a `SimVecEnv` that asked for it (`sim_vec_env_use_reference_observations`, which switches every fast path;
  trainer: `runtime.reference_observations`; `env_throughput`: `SPC_REFERENCE_OBSERVATIONS`), the reference's
  functions run. `sim_vec_env_fast_paths_active` tells whether all of them run for a `SimVecEnv`.
- To replace another function of `drive.h`: add an `override_definition` call to `override_drive_header.cmake`,
  define the name in a `fast_*.h` as "fast version when `sim_fast_env_for(env)` gives a context, else
  `<name>_reference`", and extend `tests/env/test_fast_observations.cpp` so that a config reaches every branch of it.
  A piece that no config reaches from outside (a rare fallback, a sort) gets a test hook in `sim_api.h`
  (`sim_test_*`) and a case that compares it with the reference's function directly.
  Where the next candidates are: `perf record` on `env_throughput peak` with every hardware thread simulating
  (`perf_event_paranoid` is 2 on the dev PC since 2026-11-24; `tools/profile_sim_loaded.sh` on a cluster node); a
  single worker's profile is dominated by the map preload and tells nothing. To compare two versions: saved
  binaries in alternating runs on the quiet dev PC, and on the cluster `tools/cluster_sim_ab.sbatch` (both
  binaries in turns inside one allocation; separate jobs on a shared node differ by more than a few percent).

## Tape environments

Not in the reference (log-replay training, `docs/history/log_replay.md`). A tape environment is a sub-environment with one
policy-controlled vehicle, the ego, in which every other agent replays a logged scenario: the reference's replay mode
(`simulation_mode: replay`, `control_mode: control_sdc_only`) without its loader. The scenario is a tape of the
scenario store (`src/replay/README.md`), the store's maps stay loaded for the whole run, and a reset points the
sub-environment at another tape. **An episode is, bit for bit, the first episode of a reference environment created
on that scenario with the same seed**: observation rows, rewards, terminals, truncations, masks, the state of the ego
and of every replayed agent, and the episode's log. The file comment of `replay_tape.h` says how and why, and lists
what it assumes about `drive/` (re-check it when `drive/` changes; the tests fail when an assumption breaks).

**The one difference** is in rows that nothing trains on. An ego that comes to the end of its route is removed
(`generate_new_goals_from_route` retires it once less than `goal_radius` of the route is left) and parked at the
invalid position. The reference's partner scan then finds the replayed agents that are not in the frame, which are
parked at the same position, and its observation lists up to `obs_slots_partners_n` of them as partners at distance
zero. A tape environment has only the agents of the frame, so the row of a removed ego lists no partner: zeros in the
partner slots and in their count. Such a row has mask 0 and every step of a removed ego has a terminal, so the row
is neither in the loss nor a truncation's bootstrap, and the transition into it is a terminal one for the advantages
(`src/gpu/kernels/ppo.cu`). `test_replay_tape` compares everything else in those rows and holds them to mask 0 and
terminal 1 (`compare_row`; fixture: a scenario whose ego starts at its route's end).

**Use** (`sim_api.h`, section "Tape environments"):

| Call | What it does |
|---|---|
| `sim_tape_maps_load(config, store, map_dir)` | Once per process and store. Loads every map of the store's table into the map cache, after comparing the file's size and hash with the table, and makes the fast paths' side table and the speed limits of each map. Refuses a store packed where `cosf` and `sinf` give other bits, and a config whose step is not the tapes' time between two frames (1 %). With `use_neighbor_cache: false` the maps' road lists are built on demand (below). |
| `sim_vec_env_create_tape(config, store, maps, options, env_count, env_seeds, buffers)` | One worker: `env_count == config.num_agents` sub-environments of one row each. `SimTapeOptions`: the datasets' weights in the draw (none: every scenario is as likely as any other), `retire_at_route_end`, `truncate_at_route_end`, `valid_starts_only`, `top_speed_covers_log`, and for tests and measurements `place_all_partners` (no lean step) and `ego_follows_log` (the ego replays its log: what the logged drivers do in the simulator's terms, `tests/env/replay_audit.cpp`). `sim_test_agent_goals` reads an agent's goals. |
| `sim_vec_env_reset`, `_reset_one`, `_step`, `_step_one`, `_log`, `_episode_logs`, `_share_observations`, `_publish_float16`, `_use_reference_observations`, `_destroy` | As for every `SimVecEnv`. `sim_vec_env_reseed` seeds the generators that draw the scenarios. |
| `sim_vec_env_tape_next(vec, env_idx, scenario, seed)` | The next reset of that sub-environment takes this scenario and seed instead of drawing (tests, checks of a store). |
| `sim_vec_env_tape_episode`, `sim_vec_env_tape_stats` | The scenario, seed and step of a sub-environment's episode; a worker's counts (episodes, ego steps, how many of them were lean, replayed agent steps, episodes that ended at the route's end, rejected starts). |
| `sim_tape_maps_release(maps)` | After the last tape `SimVecEnv` of the maps is destroyed; refuses before. |
| `sim_test_tape_grid_cells`, `sim_test_tape_road_list` | Test hooks: a map's number of grid cells, and the road list of one as an ego's observation gets it. |
| `sim_test_agent_state`, `sim_test_agent_goals`, `sim_test_traffic_controls`, `sim_test_agent_lights` | Measurement and test hooks (also for a `SimVecEnv` without tapes): an agent's state and goals; a sub-environment's traffic controls at its step (type, state at the step and the step before, stop line, heading, controlled lanes); an agent's red-light latch (`drive.h` `check_red_light_footprint`: the step that sets it from -1 is a violation; by lane it is a light only once that light counted, and the lights the rule holds are listed), lane, route and the step. `tests/env/replay_audit.cpp` measures stores with them. |

The co-simulation setters and the viewer's `sim_vec_env_replay_*` are not for a tape `SimVecEnv`.

**The config** must be a single-ego replay config, or creation is refused with the reason: `simulation_mode: replay`,
`control_mode: control_sdc_only`, `sdc_controller: policy`, `goal_source: route`, `init_step: 0`, `scenario_length` one
less than the tapes' frame count, and 0 for `speed_limit_random_prob` (a map's speed limits are one array for all its
sub-environments), `partner_blindness_prob`, `phantom_braking_prob` and `scripted_pedestrian_ratio` (there is one policy
agent). The road observation ranges and strides and `use_neighbor_cache` must be the ones the maps were loaded with.
Everything else is free: reward mode and randomization, pose noise, the behaviours at infractions,
`stagger_first_episode`, the observation dropout.

**The maps' road lists** (2026-12-07). The reference's neighbour cache (`use_neighbor_cache`, `drive/map_data.h`) lists
for every 5 m grid cell the road segments around it. Over a whole map that is most of the map's memory and 97 % of the
time it takes to load, and NuRec has a map per scene. A tape environment's ego sees a small part of its map, so a
training loads its tape maps with `use_neighbor_cache: false` (`src/env/tape_worker.cpp` `tape_env_config`), and the
fast observation builds a cell's list when an ego is first in that cell (`fast_map.h` `SimNeighborCell`): the
reference's own function, so the same list and the same observation. The workers of a process share the lists, without
a lock: a finished list is published with a compare-and-swap. Self-play's maps keep the reference's cache (its agents
are everywhere on its 128 maps). Where the reference's functions run, they take their own way without the cache,
through a scratch list that a worker's sub-environments share. `test_replay_tape` runs its tape workers this way next
to reference environments with the cache, compares the list of every grid cell with the cache's while eight threads
build them, and steps a worker on maps with the cache beside one without.

| Per rank, cluster (jobs 13830 and 13831) | With the cache | Lists on demand |
|---|---|---|
| NuRec's 1,739 maps (after 20 epochs) | 32 GB | 5.0 GB, growing by 0.3 GB over the 20 epochs, ever slower |
| The four nuPlan cities (dev PC) | 1.2 GB | 0.3 GB |
| Loading both / the cities alone | 387 s / 18 s | 6.6 s / 0.4 s |

**A reset** takes another scenario: the sub-environment's own generator (seeded with its `env_seeds` entry) draws a
dataset by weight, one of its scenarios, and a 63-bit seed, and the episode is the one a new environment on that
scenario with that seed would start with. Only a sub-environment's very first episode is staggered (as a new
worker's first episodes are in self-play); the draws a new environment's `init` makes before that are reproduced
(`sim_tape_init_draws`).

**Memory and layout.** One worker holds one `Agent` array: an entry per sub-environment for its ego, then entries for
the replayed agents of the sub-environment that is being reset or stepped (the store's largest frame, plus one), which
all the worker's sub-environments use in turn. They also share one fast-path context (`SimVecEnv.fast[0]`) and one view
of the frame being stepped (`SimTapeFrame`). Per sub-environment: a `Drive` (1,256 bytes), an `Agent` (960) and 480
bytes of tape state, 2.8 MB for the 1,024 of a worker; and its scenario's traffic controls in three forms, each
grown to the largest scenario it has played: the reference's elements (64 bytes each), the fast step's lists (16
bytes per traffic light, 40 per stop sign) and the observation's scan arrays (16 bytes each), about 10 KB at the
nuPlan train split's 94 controls. What a step reads from the store is the frame's block, 62 bytes per replayed agent.

**The lean step.** A replay row has one policy agent among the replayed ones of its frame (84 on average in the nuPlan
train split, at most 659), and what the reference's step does once per environment, which a self-play row shares with
the environment's other agents, a replay row pays alone: an `Agent` struct for every agent (960 bytes each), `c_step`'s
loop over every agent with the collision snapshot, the traffic snapshot, the observation's scan arrays. A tape
sub-environment therefore steps lean where it can: the frame's replayed agents stay in the tape's block, and the fast
paths read them there (`SimFastEnv.tape_frame`).

| What the reference does | In a lean step |
|---|---|
| `collision_check` over every agent | The reference's pre-test on the block's `x`, `y`, `radius` and displacement arrays, 16 entries at a time (`fast_step.h` `collision_check_tape_avx512`). An entry that passes is made an `Agent` (`sim_tape_frame_agent`) for the reference's own box test. |
| `c_step`'s update of every agent's `seconds_stopped` | The ego's alone. A replayed agent's is computed where it is read, from the block's `stopped_steps` (`sim_tape_frame_seconds_stopped`). No collision snapshot is taken. |
| `check_red_light_violation`, `update_stop_sign_state` | The fast step's lists, made once per scenario at the switch instead of at every step: every traffic light is in them, and the state is tested for the lights that pass the distance test (`sim_take_traffic_snapshot` with `red_any_state`). |
| the partner observation | The scan reads the block's `x`, `y` and `z`; the rows of the partners it keeps are gathered from the block (`fast_observations.h` `SimPartnerScan`). |
| the traffic-control observation's scan arrays, the partner rows' divisors, the reward coefficients' bounds | Filled once per scenario or once per worker, by the functions that otherwise fill them at every call. |
| (nothing) | Prefetches for the sub-environments that are stepped next: their structs, their next frame's block, their scenario's traffic arrays, the road lists of their ego's grid cell (`sim_tape_prefetch_ahead`). |

A step is lean when the fast paths run for the sub-environment, its map has the side table, and the evaluation metrics
are off (their time-to-collision reads every agent as an `Agent`). Otherwise, and always with
`SimTapeOptions.place_all_partners`, every replayed agent of the frame is copied into its entry before the step and
the simulator's functions run as for any environment. Both give the same bits: every case of `test_replay_tape` runs
lean where it can and is compared with the reference, and one case steps a lean worker and a copying one side by side.
`SimTapeStats.lean_steps` counts the lean steps, and a training reports their share (`log_replay/lean_step_fraction`).
Which functions read a replayed agent as an `Agent` during a step, and so what a lean step has to provide, is listed
in the file comment of `replay_tape.h`: re-check it when `drive/` changes.

**Every collision counts**, also one the ego could not have avoided: replayed agents do not react and drive into an ego that
stands or slows down where the logged vehicle did not. Two options that excused some of them were removed on 2026-12-08
(`at_fault_collisions_only`, `excuse_hits_from_behind`): policies trained with the first crashed 2.5 times as often in
self-play, with the second they were hit from behind in 21 % of the highway episodes (0.1 %) and in some scenes braked until
they were, because the excused hit pays the critic's own value (`docs/history/log_replay.md`, "The stop at the last goal").

**`retire_at_route_end`** (`SimTapeOptions`; off by default, and off is the reference; on in a training,
`extensions.log_replay_retire_at_route_end`). In replay mode the goals lie along the ego's logged route, and when
the route has no room for all of them, the last is the route's end itself (the last vertex of its last lane). The
reference retires the ego only once less than `goal_radius` (2 m) of its route is left; after it has reached the
goal at the route's end anywhere else, the regeneration finds no room for another goal and gives it the same one
again. A goal counts as reached within the agent's own radius, which `reward_randomization` draws from 2 to 12 m:
an ego that stays between the two radii, standing or creeping at no more than `goal_speed`, reaches that goal again
at every step, each time with `reward_goal`, until the episode ends (up to 66 steps of 0.3 s: a return of tens
where a goal is worth 1). With the option, reaching that goal ends the ego's episode: the step has the goal's
reward, and the ego is removed as at the route's end (mask 0 and a terminal; the reference's
`generate_new_goals_from_route`, which c_step calls to regenerate the goals, is replaced in `fast_step.h` and falls
back to the reference's for everything else). The first full run with log replay (`k_0123_1000`, AGENTS.md section
12) had it off.

**`truncate_at_route_end`** (`SimTapeOptions`; off by default, on in a training since 2026-12-07,
`extensions.log_replay_truncate_at_route_end`). Reaching the goal at the route's end ends the episode as its time limit
does, whatever `retire_at_route_end` says: a truncation and no terminal, with the goal still in the last observation and
without its reward. The critic's value of that observation stands for the goal's reward and for what would follow it, as
it stands for everything ahead of an ego whose log ends. Why: with `retire_at_route_end`'s terminal the step into that
goal has an advantage of 1 minus the critic's value, which is above 1 because the last goal of a set looks the same in
self-play, where new goals follow it, and policies trained so avoid the goal (`docs/history/log_replay.md`, "The ego that avoids
its last goal"). One-step advantage of that step on the drives of `k_0122_3000`, `k_0123_1000` and `k_0127_1000` in three
nuPlan scenes (168 to 182 episodes, `k_0127_1000` 7 and 8): -2.89, -21.47 and -1.41 with the terminal, -0.01, -0.02 and
+0.04 with the truncation. Paying the goal as well would count it twice, and the value would feed on itself.
How: c_step calls `compute_rewards` right after the goal check; `fast_step.h` replaces it to take the reached goal back,
as a reset does, and to make the step the episode's last. An infraction in the same step comes first. No step removes the
ego with the option: after a last goal within `goal_radius` of the route's end, where the reference removes it, the
route's end is the next goal. An ego with no route left at its reset is removed there as before (`valid_starts_only`
draws again for it). `SimTapeStats.route_ends` counts the episodes that a step ended at the route's end, with any of
these options or none.

**`valid_starts_only`** (`SimTapeOptions`; off by default, and off is the reference; on in a training,
`extensions.log_replay_valid_starts_only`). An episode starts where the recorded car was, and by the map's road edges
that is sometimes off the road: a car parked at the kerb, its box centimetres over the edge. The reference tests logged
vehicles before it gives them to a policy (`replay_spawn_fit_for_control`), but not the ego of `control_sdc_only`. Such
an ego is stopped by the reset itself: its first row has mask 0, the next step ends the episode, nothing trains on it,
and the log's `offroad_rate` does not count it. An ego that starts just inside the edge is worse: the pose noise (2.5 cm
a step, `env.pose_noise_xy_m`) puts it over the edge whatever it does, with the penalty. With the option a reset that
draws its scenario draws again while the ego's start ends the episode (off the road, inside another agent, its route
used up) or fails `spawn_agent`'s road-edge test, the box 10 % larger: for nuPlan's ego 11 cm at the sides and 26 cm at
the ends (`replay_tape.h` `sim_tape_start_is_valid`). Not asked for are its other two tests, 1.5 m to every other agent
and no red or yellow stop line under the box: logged cars queue closer than that, and stand at the line. The draws and
their order are those without the option; `SimTapeStats.rejected_starts` counts what was not played; a scenario named
by `sim_vec_env_tape_next` is played as it is; 1,000 rejected draws in a row stop the program. Measured:
`docs/history/log_replay.md`, "Starts off the road".

**`top_speed_covers_log`** (`SimTapeOptions`; off by default, and off is the reference; in a training
`extensions.log_replay_top_speed_covers_log`, on by default since 2026-12-08). The ego's top speed, C_vel times `base_max_speed_mps`, is drawn
like a self-play agent's, 10 to 40 m/s. The ego starts with its log's speed, and where that is higher, the first step's clip
cuts it to the top speed, whatever the car could brake. With the option the top speed is at least 1.1 times the fastest speed
of the log, at most the largest C_vel: a smaller draw goes linearly from [the smallest C_vel, that] to [that, the largest]
(`sim_tape_cover_log_speed`), so the generator's stream, the larger draws and every other column of the row stay as they are.

**Red lights by lane** (`sim_vec_env_set_red_light_rule`, `SimFastEnv.red_light_rule`; `SIM_RED_LIGHT_RULE_LINES` by
default, the reference's; a training sets `extensions.red_light_rule`, lanes by default since 2026-12-07, for self-play
and replay alike). The reference's check (`drive.h` `check_red_light_footprint`) counts every light that is red, within
30 m, with a heading within 90 degrees of the agent's, whose stop line the segment from 1 m behind the agent's rear to
0.3 m before its front crosses anywhere within the line plus 15 m beyond either end. On CARLA's maps a light stands for
a whole approach and its line spans it (4.94 controlled lanes a light, no two lights on one line); the nuPlan converter
makes a light per lane connector with its line at the connector's start (1.96 lanes a light, 23.7 % of the lights share
their line with another movement's), and there the check counts the neighbouring lanes' lights and the other movements
of the agent's own line.

`SIM_RED_LIGHT_RULE_LANES` (`fast_step.h`, "Red lights by lane", has the rule in full) keeps that footprint test, takes
every red light it finds, and counts driving on past the lines along a way that was red:

1. At the line. In self-play a light counts at once, as in the reference, for an agent off the lanes, on a lane the light
   controls up to its line (every CARLA light controls its approach) or on one that leads nowhere else. Every other light
   is undecided, and in log replay every light is: the logged drivers stop with their front on the line.
2. The agent's centre passes the line, on it or up to 15 m beside it. A light that is not red then is cleared. The light
   counts when no way on is open any more from the lane the agent was on at the line, or, if that lane leads nowhere past
   it (the oncoming lane), from the whole row of lines. A recorded light must have been without green for 2 s, in place
   of the yellow that nuPlan's lights do not have, and stay red for another second, by which their times are off.
3. Past the line, with a way open, the way the agent takes decides: the light counts when the agent drives along one of
   its connectors and nearer to it than to every open way, from 10 m past the line on when that is clear, and at the
   latest at the connector's end, where the nearer way wins. There is no gap between the lanes to drive through.

The first check after an agent's reset counts nothing (the reference ends an episode at its reset when its check finds a
violation there), but a line under the footprint is then undecided, so that driving on from there counts. Eval mode and
the co-simulation's semantics keep the reference's check. `Agent.red_light_lines`, `red_light_lanes` and
`red_light_passed` hold the lights that are not decided yet (32 entries; the most seen at once are 6).

This is the rule's third version. The first (2026-12-06, `k_0126_3000`) counted an agent's entry into a red light's
movement lane by the lane association, which names a crossing movement's lane when the agent is more than about 1.1 m off
its own (`find_lane_and_offroad`), and no front over a line. The second (2026-12-07, `k_0127_1000`, `k_0128_1000`) judged
only the first red light it found, once, at the line, and its policy learned to get past red lights: behind a
neighbouring lane's light that stands earlier in the list, beside the lines' ends, between the connectors, and from a
start with the front on the line (`docs/history/log_replay.md`, "The rule by lane, third version", has the numbers).
Tests: `test_tape_worker` (35 drives through an intersection, by line, by lane, and by lane with the reference's
functions), `test_drive_worker` (CARLA's maps: by lane counts what the line counts), `test_fast_observations` (with the
step's lists and without). The measurements: `tests/env/replay_audit.cpp` (`redlights` on logged drivers,
`selfplay_redlights` with a run's policy).

**The store's pages** (`sim_replay_store_populate`). A tape is read through the store's mapping, the file's pages in
the page cache, and the first read of a page in a process is a page fault. On CephFS that is a fault per 4 KB page
(no fault-around), and the faults of the processes that read the file wait for each other. Left to the steps, on
the store of the nuPlan train split (67.17 GB, 16.4 million pages; `docs/history/log_replay.md`, jobs 13166 and 13169): one
thread took 3.2 million faults in its first 3,000 steps of 1,024 rows, a step 5.3 ms instead of 4.3, and in a
2-rank training the first epoch ran at a fifth of the later epochs' speed and only the sixth came close to it.
`replay_source_open` (`src/env`) therefore maps every page when it opens the store: one process takes 6.5 to 7.0 s
for that store, after which a step takes no page fault for a tape. Eight processes at once took 190 s each (job
13172): a training of eight ranks pays that at its start unless the store is copied to the job's `/dev/shm` first
(`docs/history/log_replay.md`).

**What a replay row costs** (job 13172 on `rtx-01`, one thread on one core, random actions, the store's pages mapped,
means of two rounds; `env_throughput single` and `tape`; per 1,024 rows; the counters per row from a run of 5,000
steps minus one of 1,000, user mode):

| | self-play | replay, 200 scenarios of the split | 2,000 | the whole split (169,726) |
|---|---|---|---|---|
| ms per step | 2.17 | 3.40 | 4.08 | 4.31 |
| cycles per row | 9,033 | 14,061 | 16,775 | 17,778 |
| instructions per row | 16,578 | 21,133 | 21,280 | 21,370 |
| demand fills from memory per row | 2.4 | 9.2 | 23.2 | 25.3 |
| second-level TLB misses per row | 6.9 | 29.7 | 38.8 | 38.5 |

A replay row costs 2.0 self-play rows on the whole split (1.6 on 200 of its scenarios; copying every replayed agent,
`place_all_partners`, 6.2 ms per step in job 13169). From 200 to 2,000 scenarios the work is the same and waits for
memory: the egos of 2,000 scenarios stand at ten times as many places, so the map data around an ego comes from
memory, which a self-play row shares with the other agents of its scene. By the profile of the two runs most of the
additional fills are map data (the road candidates' gathers and lists, `compute_lane_progress`,
`find_lane_and_offroad`, the road-edge test, `update_agent_z_fast`), fewer are the tape's (`sim_tape_frame_agent` for
the collision check, the scenario's traffic lists at a switch). Beyond 2,000 scenarios the store's size adds 6 %. The
heap on transparent huge pages (`GLIBC_TUNABLES=glibc.malloc.hugetlb=1`, the maps' tables on 2 MB pages; job 13171)
gave 4.15 against 4.46 to 4.49 ms on the whole split and 3.98 against 4.01 to 4.26 on 2,000 scenarios, within the
noise of a node that is not idle; not pursued. Where the tapes lie matters: in the memory of the step's own NUMA node
a step on the whole split took 3.96 ms, on the other node's 4.47 ms (job 13174, copies in tmpfs; the runs above read
most tapes from the other node). Not tried: prefetching an ego's map data (the segments its cell's lists name, its
lane's points) for the sub-environments stepped next, as `sim_tape_prefetch_ahead` does for the first lines of the
lists.

## Linking

Consumers link `spc_sim`, an interface target that names the `spc_sim_c` archive by path. Linking the C target
directly makes CMake add the C compiler's implicit link directory to g++ 16 links; while the C compiler was gcc 15
(until 2026-11-24) the linker then picked GCC 15's `libstdc++.a` (undefined `std::__cow_string` symbols). The
top-level `CMakeLists.txt` also empties `CMAKE_C_IMPLICIT_LINK_DIRECTORIES`, so the wrapper is belt and braces now.

## Tests

- `tests/sim/`: the simulator's 16 C tests (`c_tests/`: the reference's `tests/drive/*.c`, copied on 2026-11-25
  without the five cases that needed a nuPlan scenario map; they compile `drive/drive.h` by itself, without the fast
  paths, and read `maps/carla`) and ours, `test_drive_carl_reward.c` (the CaRL reward mode),
  `test_drive_human_pose.c` (`human_pose_reward`), `test_drive_wrecks.c` (`wreck_clear_share`) and
  `test_drive_turn_gates.c` (`turn_gate_share`), `test_sim_api.cpp` (SimEnvConfig vs the YAML via reflection, enum
  naming, layout, action tables, validation, partition, map cache, map-load failures).
- Bitwise parity with the Python reference: `tests/env/test_env_trace_parity*.cpp` (see `src/env/README.md`); they
  run the fast paths on every machine of this project.
- `tests/env/test_fast_observations.cpp`: every fast path against the reference's functions, bit for bit over every
  buffer and every step in twelve configs (among them collisions and offroad that do not stop the agents, short
  traffic-light cycles with stop signs under both `STOP` and `IGNORE` plus disabled stop-sign infractions, 0.6 s
  steps, and maps of the 128-map training set), each first checking that the fast worker runs all fast paths; and,
  through test hooks of `sim_api.h`, the pieces no config reaches from outside against the reference's functions:
  the vector partner selection on tie-heavy lists, the inline `fminf` / `fmaxf`, the height update's order of the
  nearest points (ties, more than 32 points, NaN) and the road dropout's draws of both kinds (also the rare draw
  that takes a second output of the generator).
- `tests/replay/` (`src/replay/README.md` has the table): the reference's replay mode with one policy-controlled
  ego (`test_replay_mode`), the scenario store and its packer, and `test_replay_tape`: tape environments against
  the reference's replay of the same scenarios, bit for bit and episode after episode, the lean step against the
  step that copies every replayed agent, the at-fault option in both, the draw of scenarios and what is refused.
  `tests/replay/mutate_replay_tape.py` changes one place of `replay_tape.h`, of `tape_frame.h` or of what the fast
  paths do for a tape sub-environment at a time and requires that test to fail (`src/replay/README.md` has the
  counts).
- Under the asan preset the reference C tests run with `tests/sim/ubsan_reference_suppressions.txt`: one known
  out-of-bounds read in the reference's `roll_goals` (`list_goal_lane[current_goal_idx - 1]` with index -1, rolling
  goals with route source) is suppressed; every other UBSan finding stays fatal.

## Known limitations

- Eval mode is ported for the self-play benchmarks only (gigaflow simulation without `eval_training_render`, with
  the failure re-runs' `eval_map_indices` / `eval_scenario_seeds` and the replay capture of their pages); the `*_eval`
  functions refuse the rest. Co-simulation setters and the other `vec_get*` functions are not ported. Parity:
  `tests/env/test_eval_trace_parity.cpp` (`src/env/README.md`), the capture: `tests/eval/test_eval_replay.cpp`.
- Replay simulation mode is ported (partition probing, sub-env creation) but not covered by a parity trace against
  the Python reference (`tests/replay/test_replay_mode.cpp` tests its behaviour with one policy-controlled ego); the
  reference loops forever when no map has controllable agents, `sim_partition_plan` gives up after 100000 empty
  draws instead; and where the reference lets the last sub-env write past its rows (its row count capped at
  num_agents), `sim_vec_env_create` fails with a message.
