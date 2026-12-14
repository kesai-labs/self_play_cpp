# config: one declaration per parameter

| File | What it is |
|---|---|
| `reflect.hpp` | C++26 reflection over config structs: listing, parsing (`set_by_path`), printing, constraint annotations (`[[=cfg::positive]]`). Supported member types are listed at the top of the file. |
| `yaml_subset.{hpp,cpp}` | Reader for the part of YAML the reference's config files use. |
| `trainer_config.{hpp,cpp}` | The config structs (`vec`, `policy`, `train`, `extensions`, `runtime`; `env` is `SimEnvConfig` in `sim/sim_env_config.h`), YAML loading, `section.key=value` overrides, validation, YAML output, derived sizes. |

Adding a parameter = adding one member with its default (and an annotation if it has a range). Parameters of the
reference go into the section they have there, in the YAML's order (`opengigaflow/config/opengigaflow.yaml`), with the
reference's default, except the design: since 2026-12-01 the defaults are this trainer's best configuration (root
`docs/training.md` section 4.3), and `config_set_reference_design` sets the seven settings that differ back to the reference's
values; the sample budget: `train.total_timesteps` is 375 B since 2026-12-09, every row counted (300 B self-play
steps, run `k_0117_3000`'s budget and the default since 2026-12-04, and the 75 B replay rows of the default log
replay), the reference's 1 T, which `config_set_reference_design` leaves alone; and the training data and world: since 2026-12-07 run
`k_0129_1000`'s log replay and red-light rule (below), since 2026-12-13 run `k_0163_1000`'s cars and wrecks and since 2026-12-14
run `k_0168_1000`'s car without `env.swerve_jerk_mps3` (`config_default_env`: `env.brake_limit_random_max_mps2=11`,
`env.accel_scale_random_max=3.0`, `env.wreck_clear_share=0.75` and nine of the ten keys of the car's options, below;
`SimEnvConfig` by itself keeps the reference's, which the simulator's tests start from), and with
`extensions.truncation_value_max=30` (below). `config_set_reference_data` sets those fifteen and `env.swerve_jerk_mps3` back to
the reference's (`log_replay=false`, `red_light_rule=lines`, `truncation_value_max=null`, the `env` keys to `null`, `false`
and `0`). The golden files of `tests/golden/config/` pin every default. Parameters that exist only here
go into one of this trainer's own two sections: `RuntimeConfig` (`runtime`) when they change speed or memory and never
what is trained, `ExtensionConfig` (`extensions`) when they change the model (`extensions.encoder_norm` and
`extensions.shared_network`) or what the training computes (`extensions.fp8_emulation`,
`extensions.fp8_gradient_format`, `extensions.fp8_kernels`, `extensions.fp8_scaling`, Muon's
`extensions.muon_momentum`, `extensions.muon_update_rms` and `extensions.muon_weight_decay` (null:
`train.adam_weight_decay`), valid with every design; `docs/training.md` section 4.2; and log replay, below). A setting that is removed goes into
`REMOVED_SETTINGS` (`trainer_config.cpp`): for a training it is then an error that says so, and the runs whose
`config_full.yaml` holds it still load.

Log replay is eleven keys of `extensions` (`src/ppo/README.md`, "Log replay"). `log_replay` (true since 2026-12-07,
false before) is the switch: while it is false the other ten are not read, whatever they say (but their constraints are
checked). `log_replay_store_dir` (`experiments/log_replay_store_nuplan_nurec`, the store of the nuPlan train split and NuRec's train
scenes in the cluster's project folder; until 2026-12-07 nuPlan's alone; a relative path is resolved like `env.map_dir`) is the directory `spc_replay_pack` wrote;
without a store there a training stops at its start. `log_replay_ratio` (0.25, positive) is replay agent steps per
self-play agent step; the trainer turns it into whole replay workers per env batch and prints what that gave.
`log_replay_dataset_weights` (`nuplan=0.9,nurec=0.1`; a store of nuPlan alone needs `nuplan=1`) is each dataset's share of the episodes; it must name
exactly the store's datasets, which only the store can tell, so it is checked when the store is opened at the start of
a run and not by `config_validate` (an empty text makes every scenario as likely as any other).
`log_replay_top_speed_covers_log` (true since 2026-12-08, as run `k_0151_1000` trained; false is the reference's replay) gives the
replay ego a top speed of at least 1.1 times its log's fastest speed; as drawn, its first step may cut the log's speed
(`docs/history/log_replay.md`, "The slow car on the highway"). `log_replay_retire_at_route_end` (true, 2026-12-05) ends the ego's episode when it
reaches the goal at its route's end; false is the reference's replay mode, which gives that goal again until less than
`env.goal_radius` of the route is left (`sim/README.md`, "`retire_at_route_end`"; `docs/history/log_replay.md`, run
`k_0123_1000`). `log_replay_valid_starts_only` (true, 2026-12-07) makes a reset draw another scenario while the ego's
logged start fails self-play's road-edge test of a spawn (off the road or next to its edge) or the reset itself ends the
episode; false is the reference's replay mode, which plays every start (`sim/README.md`, "`valid_starts_only`").
`log_replay_truncate_at_route_end` (true since 2026-12-07, run `k_0129_1000`'s) makes reaching the goal at the route's end a truncation with the
goal unpaid and still in the last observation, in place of `log_replay_retire_at_route_end`'s terminal, whose policies
avoid that goal; that key is then not read (`sim/README.md`, "`truncate_at_route_end`").
`train.use_value_bootstrapping=false` (no truncation pays a value) needs `log_replay_truncate_at_route_end=false` in a
training with replay (`config_validate`), because that truncation takes the goal's reward back for a value which is then
never paid.
`log_replay_parking_goal_share` (0, 2026-12-08) is the replay ego's share of parking goals with `env.parking_goal_share`, and not
read without it (`sim/README.md`, "Parking goals").
`log_replay_min_goal_spacing` and `log_replay_max_goal_spacing` (35 and 350 since 2026-12-07, null
before) space the replay ego's goals along its route instead of `env.min_goal_spacing` and `env.max_goal_spacing`,
which stay self-play's; null is env's value (the reference's replay), and `config_validate` refuses a pair that is no
range, a null end counting as env's (`src/env/README.md`, "The goals' spacing"; `docs/history/log_replay.md`, run
`k_0125_1000`). The YAML writer quotes a text of weights that holds a comma.

`extensions.red_light_rule` (`lanes` since 2026-12-07, `lines` before) is which red lights count in training, in the
self-play and the replay workers alike: `lines` the reference's (every red light whose line, 15 m longer at either end,
lies within the agent's footprint), `lanes` the same footprint test with a light counted when the agent drives on along
a way that was red (`sim/README.md`, "Red lights by lane", also for the two earlier versions that `k_0126_3000`,
`k_0127_1000` and `k_0128_1000` trained with). The evaluations keep the reference's.

`env.brake_limit_random_max_mps2` (11 since 2026-12-13; null, the reference; 2026-12-11) draws each agent's strongest braking from U(5, the
value) m/s² and shows the policy its own in one more input column (`sim/README.md`, "The braking limit per agent"); a value
must be above 5 and at most 20 (the env section's checks, `env_config_error` in `src/env/env_config.cpp`, which the
trainer runs at its start, not `config_validate`; and the simulator's own). A run's evaluations read the key from its
`config_full.yaml`; a file without it reads as null.

`env.accel_scale_random_max` (3.0 since 2026-12-13; null, the reference; 2026-12-11) is the top of C_acc's draw, the factor on the positive
acceleration cap of 2.5 m/s², instead of 1.5, and of the range its observation column is scaled over (`sim/README.md`, "The
range of the acceleration limit"); a value must be above 1.5 and at most 4, checked in the same two places
(`tests/env/test_env_config.cpp`). A file without it reads as null.

`env.comfort_ignores_gas` (false, the reference; 2026-12-14, an ablation that no run has trained with yet) takes speeding up out of
the comfort term, which then counts a longitudinal acceleration beyond 3 m/s² only when the car brakes (`sim/README.md`, "Gas and the
comfort term"). A file without it reads as false, and the evaluations count the gas whatever the run's file says.

The ten keys of the car's options (2026-12-13, nine on by default since 2026-12-14; null or false, the reference; `sim/README.md`, "The
car's options"), each with its default and its range: `env.steer_limit_random_max_rad` (0.85; above 0.55, at most 1.2),
`env.lateral_limit_random_max_mps2` (8; 4 to 12), `env.swerve_jerk_mps3` (null, reverted to the original 12-action space on
2026-12-14, kept only for existing 16-action policies and to be removed in the future; 4 to 40; a policy with 16 logits),
`env.grip_circle` (true; needs `env.brake_limit_random_max_mps2`), `env.rear_axle_random_max_ratio` (0.34; 0.28 to 0.5),
`env.understeer_random_max_s2pm2` (0.002; 0 to 0.01), `env.steer_lag_random_max_s` and `env.accel_lag_random_max_s` (0.3; 0 to 1),
`env.steer_offset_random_max_rad` (0.07; 0 to 0.3) and `env.obs_measured_motion` (true); the low end is excluded, checked in the
same two places. A file without them reads as the reference's car.

`env.wreck_clear_share` (0.75; 0, the reference; 2026-12-13) is the share of the wrecks, agents that an infraction stopped, that
are taken off the road once another agent has waited for them (`sim/README.md`, "Wrecks that are cleared"); a value must be
in [0, 1], checked in the same two places. Training's self-play alone reads it. A file without it reads as 0.

`env.human_pose_reward` above 0 (2026-12-09; the reward of a replay ego at the human's logged pose, `sim/README.md`, "The
human's pose in log replay") needs `extensions.log_replay=true`: without replay workers it would pay nobody
(`config_validate`). Its `env.human_pose_critic_inputs` `flag` and `pose` need `extensions.shared_network=true`, as the
CaRL reward mode does: the value head's own columns exist for the shared network only; `none` and a reward of 0 ask
for nothing.

`extensions.truncation_value_max` (30 by default since 2026-12-14; 2026-12-09, after run `k_0154_1000`) is the most of the
critic's value that a truncated step pays (`gamma x min(V, the bound)`; `src/ppo/README.md`, "Rollout"); `null` pays all of it,
as the reference does, and a run's file without the key reads as `null`. It must be above 0; with
`train.use_value_bootstrapping=false` no truncation pays a value and it does nothing. The number is in units of reward: 30, run `k_0155_1000`'s, was
chosen for `env.reward_goal=1`, `env.reward_mode=gigaflow`, no `train.normalize_rewards` and `train.gamma=0.999`, and has
to be chosen anew when the rewards' size, the discount or how often a goal comes change (`docs/training.md`, section 4.2).
`config_truncation_value_max_text` is the line a run prints at its start: the bound, and a warning that names each of those
four settings that differs (`TRUNCATION_VALUE_MAX_CHOSEN_FOR_*`).

A removed parameter goes into `REMOVED_SETTINGS` (`trainer_config.cpp`) with a note: config files and overrides that
name it are refused with that note, and `config_load_run_settings` reads past it. So far: `extensions.optimizer`
(`adamw` or `muon`, removed on 2026-12-01; every run steps with Muon), thirteen settings on 2026-12-08 (root `AGENTS.md`
section 11, "Options removed"), four on 2026-12-09, the work on what a replay log's end is worth, which run
`k_0153_1000`'s file holds: `extensions.log_replay_end_value`, `extensions.log_replay_route_ends_with_log`,
`env.critic_time_left` and `env.time_limit_terminal` (`docs/history/highway_130.md`, "What a log's end is worth"), and two on
2026-12-14, self-play's turn gates, never trained with but written into every run's files by commit c18e039:
`env.turn_gate_share` and `env.turn_gate_radius_max` (`docs/decisions.md`, "Goals that count only in the route's lane").
`config_load_run_settings` is how the
evaluation programs read a finished run's settings (`config_full.yaml`, else `config.yaml`): a key the file lacks
(written before the key existed, or the reference's own `config.yaml`) reads as the behaviour before it, for the keys
whose default is another: the seven design keys, `log_replay`, `red_light_rule`, `log_replay_retire_at_route_end`,
`log_replay_valid_starts_only`, `log_replay_truncate_at_route_end`, `log_replay_top_speed_covers_log` and the replay goals'
spacing (`trainer_config.hpp`), so a file reads as what its run trained.
Both sections are left out of the `config.yaml` a run writes for the Python tooling and are in its
`config_full.yaml`. A reference setting this trainer cannot honour gets a line in `collect_unsupported_settings`.

The second network design is two keys: `policy.backbone_activation=relu` (a reference key) and
`extensions.encoder_norm=rms_norm` (`src/policy/README.md`). `policy.fp32_heads=false` (a reference key: bf16
heads) is accepted with `policy.backbone_activation=relu` only, and together with `train.tf32=true`: the
reference refuses `tf32=false` ("pure float32 products") with bf16 heads, in training and in evaluation, and this
trainer follows it. The value changes nothing here, because no float32 matrix product is left with bf16 heads.
`extensions.shared_network=true` (one backbone for actor and critic) is accepted on top of both, with either
encoder norm. It is a key of this trainer although the reference once had `policy.shared_network`: the reference
removed the option, and its tooling refuses a `config.yaml` that sets it. Every evaluation runs the policy in this
repository's C++ from the run's `config_full.yaml` (`eval/README.md`, since 2026-11-25), so it knows every key of
`extensions`; a new extension that changes the network still needs the evaluations' policy to build it.
`extensions.fp8_emulation=forward` or `all` (the FP8 emulation of the backbone's matrix products,
`src/policy/README.md`) is accepted on the ReLU trunk with bf16 heads, shared or not; `extensions.fp8_gradient_format`
(`e5m2`, `e4m3`) is read with `all`. They change no tensor and no file format, and the evaluation's copy knows them
and does not apply them. The value for no emulation is `disabled`, not `off` or `none`: PyYAML reads `off` as a
boolean, and this module's own reader takes `none` for null. `extensions.fp8_kernels` (`emulated`, `native`) says
whether the products that have an FP8 kernel run on the FP8 tensor cores (`src/policy/README.md`,
"Native FP8"); `native` needs `fp8_emulation` `forward` or `all`. `extensions.fp8_scaling` (`tensor_sticky`,
`tensor`, `block`, `nvfp4`) picks the scales of the FP8 operands. `tensor_sticky` is the default (user decision of
2026-11-25) and valid with every setting, like `tensor`: it differs from `tensor` only where a native trunk runs
(`fp8_kernels=native` with `fp8_emulation=all`), whose gradient scales may then stay, and only with `tensor` do
native kernels give the emulation's numbers bit for bit. `block` needs `fp8_kernels=native` with
`fp8_emulation=all`. `nvfp4` (the trunk's forward products and input gradients on 4-bit operands,
`src/policy/README.md`, "NVFP4 trunk") needs the same, `shared_network=true`, and `policy.backbone_hidden_size` and
the sum of the six `policy.*_input_size` as multiples of 128. The evaluation's copy knows both keys too.

**The written files are read by other code.** `config.yaml` is loaded by the reference's Python tooling with
PyYAML, which follows YAML 1.1: a float needs a point in its mantissa (`1.0e-08`; `1e-08` is a string there, and the
trainer wrote `train.adam_eps` that way until 2026-11-21, so the run directories written before then read it as a
string). `format_scalar(double)` in `reflect.hpp` writes floats accordingly, and `string_needs_quotes` quotes every
text PyYAML would take for something else: the booleans and null of YAML 1.1 in any capitalisation (`yes`, `No`,
`ON`, `True`, `NULL`), and anything that starts like a number or a date (`0085`, `0x1F`, `1_000`, `2026-11-21`,
`./runs/a`). The wandb uploader reads the same files with the same typing (`src/wandb/run_data.hpp`;
`tests/golden/wandb/` pins it to PyYAML's reading of the golden files). The contract is pinned from both
sides by `tests/golden/config/<design>/config.yaml` and `config_full.yaml` (the four network designs with all
other settings at their defaults): `the_config_files_of_a_run_are_the_golden_files` fails when the writer produces
anything else, and `tools/make_wandb_golden.py --check` (`eval/tests/spc/test_wandb_config_golden.py`) reads the
same files with PyYAML. Until 2026-11-25 `eval/tests/spc/test_trainer_run_dirs.py` also read them with the
reference's loaders and checked every key, type and value against the reference's own resolved configuration; it
went with the reference's package (git history). After a deliberate change of the writer or of a default, the
golden update mode writes the files anew: `tools/regenerate_goldens.sh 'test_trainer_config|eval_python_tests'`
(the second writes the wandb goldens from them; it needs `toolchain/python`).

`spc_train --print-config [overrides]` prints the effective configuration.
