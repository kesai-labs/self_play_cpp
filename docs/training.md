# What is trained

Part of the project's reference, split out of `AGENTS.md` on 2026-12-09 unchanged and under the section numbers it
had there. "Section N" here and anywhere in the repository, also written "AGENTS.md section N", is the section with
that number:
1 `docs/results.md`; 2, 3, 12 and 13 `AGENTS.md`; 4 `docs/training.md`; 5 and 6 `docs/speed.md`; 7 `docs/numerics.md`;
8 `docs/evaluation.md`; 9 `docs/cluster.md`; 10 `docs/toolchain.md`; 11 `docs/decisions.md`
(the table at the top of `AGENTS.md`). Keep this file current as `CLAUDE.md` says.

## 4. What is trained

### 4.1 Model and algorithm

- **Observation row:** 830 floats per agent by default since 2026-12-14 (825 the day before, 824 in the reference): ego 14 (the
  reference's 11 and the car's measured motion, section 4.2), context 30 (the reference's 27 and the agent's own braking,
  steering and lateral limit), partners 20 x 11, lanes 35 x 10, boundaries 30 x 6,
  traffic controls 4 x 8, valid counts 4. Real rows are almost full (lanes 34.8 of 35, boundaries 30.0 of 30, partners
  17.1 of 20, traffic controls 3.5 of 4), so skipping empty slots gains nothing.
- **Policy (reference design):** six encoders (Linear, LayerNorm, ReLU, Linear; widths ego 128, partner 256, lane 256,
  boundary 256, traffic control 128, context 128), max over the valid slots, a GELU trunk 1152 -> 1024 -> 1024 ->
  1024, heads 1024 -> 256 -> 12 logits or 1 value. Actor and critic each have a backbone. Backbones compute in
  bfloat16, heads in float32, observations travel as float16. 7.6 M parameters; 37.66 M matmul FLOPs per transition
  forward and 68.77 M forward plus backward with every slot valid, as section 5 counts them (the reference's own
  count has 112.15 M).
- **Policy (the defaults since 2026-12-01, section 4.3):** the reference design with a ReLU trunk, RMSNorm encoders,
  bf16 heads and one backbone for actor and critic, 4,070,925 parameters (4,071,693 with the six inputs of the defaults
  since 2026-12-14; 4,072,721 in runs with `env.swerve_jerk_mps3`, 16 logits), 19.36 M matmul FLOPs per transition
  forward and 35.97 M forward plus backward (57.66 M in the reference's count); the backbone's products run on FP8
  operands (section 4.2).
- **PPO:** GAE (gamma 0.999, lambda 0.95), an advantage filter that keeps `|advantage| >= 0.01 x` an EMA of the batch
  maximum, 3 update epochs over the kept transitions in minibatches of 393,216, clipped policy loss, value loss,
  entropy, gradient norm clipped at 0.5 per group, a cosine schedule from 5e-4 to 0 over the run's samples (300 B by
  default since 2026-12-04; the reference's 1 T, 7,451 epochs on 8 GPUs). The reference steps every
  parameter with AdamW; this trainer (since 2026-12-01) the hidden weight matrices with Muon and the rest with AdamW.
- **What the filter does to speed:** it keeps about 0.9 of the transitions in the first epochs and 0.24 to 0.29 at the
  end. Early epochs are therefore mostly update, SPS climbs over the first epochs, and a late epoch of the fastest
  configuration has 10 whole minibatches per pass, 30 optimizer steps.
- **What the kept fraction does to learning:** nothing that shows between about 0.10 and 0.40; at 0.02 self-play's return falls by
  0.4 (2026-12-14, `docs/history/advantage_filter.md`). With log replay it collapses when a replay scene's value runs away, which
  `extensions.truncation_value_max` (section 4.2) prevents: 12 of 16 full runs without it had such rows, none of 5 with it.
- The mapping to the reference's files and lines is in the module READMEs.

### 4.2 Options

| Option | What it does | Measured (one RTX PRO 6000, update of a 393,216-row minibatch) | Numbers |
|---|---|---|---|
| the reference's design (the seven settings of section 4.3; the defaults until 2026-12-01) | GELU trunk, LayerNorm encoders, float32 heads, two backbones, bf16 products | 214.0 ms | the reference's |
| `policy.backbone_activation=relu` | ReLU trunk: activations inside the products, no GELU passes | 202.9 ms | a model the reference can build (its own key) |
| `extensions.encoder_norm=rms_norm` | RMSNorm in the encoders: two row reductions instead of four | 199.5 ms; with the ReLU trunk 187.9 ms | another model |
| `policy.fp32_heads=false train.tf32=true` | bf16 heads (ReLU trunk only) | 169.8 ms | the reference's key; `train.tf32` is a label without effect that the validation demands |
| `extensions.shared_network=true` | one backbone for actor and critic: 4,070,925 parameters, 35.97 M FLOPs forward plus backward where two backbones have 68.77 M | 92.4 ms | another model |
| `extensions.fp8_emulation=all` | the backbone's products on values rounded to FP8 (`forward`: weights and activations only) | 104.8 to 107.4 ms: slower, it exists to validate the numerics | another model; the files are the same |
| `extensions.fp8_kernels=native` | the same numbers from 8-bit operands on the FP8 tensor cores | 52.0 ms, against 85.7 ms for bf16 on the same tree (1.65 x) | the emulation's bits with `extensions.fp8_scaling=tensor` |
| `extensions.fp8_scaling=tensor_sticky` (default) | the native trunk's gradient scales stay while they are at most two binades too coarse | 3.8 to 4.2 % less per optimizer step in training | not the emulation's bits |
| `extensions.fp8_scaling=nvfp4` | NVFP4 operands for the trunk's forward products and input gradients | 51.1 ms | another model; never run at full scale (section 6.6) |
| `extensions.fp8_scaling=block` | MXFP8-style scales per block of 32 | slower as built (unfused) | kept as a tested option, unused |
| Muon (no setting since 2026-12-01; `extensions.optimizer=muon` before) | Muon for the hidden layers' weight matrices, AdamW for the rest (below) | +0.8 to 1.2 ms per optimizer step (RTX 5090, 196,608 rows, shared network; the stage "optimizer step: muon" 1.23 ms) | another optimizer; the same model files; in 1 T runs a final return of 6.263 (momentum 0.98) against AdamW's 5.652 (section 1.3) |

The defaults (since 2026-12-01) are the rows down to `extensions.fp8_kernels=native`, with `tensor_sticky` scales and
Muon. The design table with what each part changes is in `src/policy/README.md`. A model trained with FP8 loads
without it, and the evaluations run it with bf16 or float32 products.

`extensions.log_replay=true` (the default since 2026-12-07, section 4.3) trains the same policy on logged scenarios
beside self-play, by default 90 % the nuPlan train split's and 10 % NuRec's: in a replay worker's sub-environments only the ego is the
policy's, every other agent replays its log (`src/ppo/README.md`, "Log replay"). It changes the data, not the model.
`train.total_timesteps`, a log line's `step` (wandb's x axis) and `SPS` count every collected row, the replay rows
with self-play's (since 2026-12-09, section 11; `log_replay/agent_steps` and `log_replay/SPS` are the replay rows'
part), so the option takes its rows out of the budget: a fifth at the default ratio (section 4.3, "The sample
budget"; `src/ppo/README.md`, "What counts as a step").
At the default ratio of 0.25 it costs about a third of self-play's SPS (37 % on 2 GPUs, the rollout 55 % longer and the
update 62 %; `docs/history/log_replay.md`). `extensions.log_replay_truncate_at_route_end=true` (the default since 2026-12-07) ends
a replay episode at the ego's route's end as a truncation instead of a terminal, whose policies avoid that goal (`docs/history/log_replay.md`,
"The ego that avoids its last goal"). `extensions.log_replay_top_speed_covers_log=true` (the default since 2026-12-08, run
`k_0151_1000`) gives the replay ego a car that can drive its log's speed. Off by default, with runs on 2026-12-08 (`docs/history/highway_130.md`):
`env.parking_goal_share=<share>` lets the last goal of a set count at any speed, but for that share of the sets, whose last goal
asks for a stop, in place of 3 m/s at every one; the policy is told which (`sim/README.md`, "Parking goals").
`train.use_value_bootstrapping=false extensions.log_replay_truncate_at_route_end=false` makes every episode of a run finite,
self-play's too: no end pays a value (in a training with log replay `config_validate` asks for the second with the first:
the truncation at a route's end takes its goal back for a value that would never be paid).
Removed on 2026-12-09, after the full run `k_0153_1000` (`docs/history/highway_130.md`, "What a log's end is worth"; section 11): the four
options of the work on a replay log's end, `extensions.log_replay_end_value` (what follows a replay episode: the critic's
value of its last observation, the mean value at which the replay episodes of the rollout before started, or nothing),
`env.critic_time_left` (the time left in the episode as two inputs of the value head alone), `env.time_limit_terminal` (the
step that reaches an episode's time limit is a terminal) and `extensions.log_replay_route_ends_with_log` (the replay ego's
route ends where the human's log does). A training that names one of them is refused with a note, and `k_0153_1000`'s
settings still load (`REMOVED_SETTINGS`, `src/config/README.md`).

`env.brake_limit_random_max_mps2=<m/s²>` (ours; user, 2026-12-11; 11 by default since 2026-12-13, section 4.3; null is the
reference's fixed 5 m/s² for every agent; `sim/README.md`, "The braking limit per agent") draws each agent's strongest braking per episode from U(5, the value)
and shows the policy its own in one more input (825 floats per row, a context encoder of 28 inputs, so another model: its
files load in the evaluations, which read the key from the run's `config_full.yaml`, and no earlier model continues with
it). Jerk, comfort thresholds and the positive cap are unchanged. In the evaluations every agent's limit is 5 unless a
co-simulation names its car's: the CARLA server's `COSIM_BRAKE_LIMIT_MPS2` (`eval/README.md`, "CARLA Town13 validation"),
7 for CARLA 0.9.15's cars (`eval/cosim/README.md`, "What CARLA 0.9.15's vehicles brake at full pedal"). Why: the cars of
Town13's HardBreakRoute stop harder than any car of the training (section 12). Its full run is `k_0161_1000`.

`env.accel_scale_random_max=<C_acc>` (ours; user, 2026-12-11; 3.0 by default since 2026-12-13, section 4.3; null is the
reference's draw of C_acc from 0.666 to 1.5;
`sim/README.md`, "The range of the acceleration limit") moves the top of C_acc, the factor on the positive acceleration cap
of 2.5 m/s² that every agent draws and is shown: the upper half of the draw is U(1, the value) instead of U(1, 1.5), and the
column is scaled over [0.666, the value], so it is another model (the same inputs, another scale). Jerk, comfort thresholds and
the braking limit are unchanged. In the evaluations C_acc is 1 unless a co-simulation names its car's: the CARLA server's
`COSIM_ACCEL_LIMIT_MPS2` in m/s², up to 2.5 × the value, 6.1 for CARLA 0.9.15's ego (`eval/cosim/README.md`, "What CARLA
0.9.15's vehicles accelerate at full throttle"). Why: at C_acc 1.5 the strongest request still gives the CARLA ego only 0.73
to 0.86 throttle from 2.6 to 17 m/s. Its full run is `k_0162_1000` (3.0 on `k_0161_1000`'s settings): as good as
`k_0161_1000` (`docs/results.md`), but told 6.1 m/s² on CARLA it accelerates less than told 2.5, as `k_0161_1000` does
told 3.75 (`eval/cosim/README.md`, "A higher cap makes the car slower").

`env.comfort_ignores_gas=true` (ours; user, 2026-12-14: "Implement this as an ablation turned off by default."; off by default;
`sim/README.md`, "Gas and the comfort term") is meant to make a car use the stronger engine it is told: the comfort term then counts
a longitudinal acceleration beyond 3 m/s² only when the car brakes. Why: the term holds nearly every launch below 3 m/s² whatever
the told cap, and the reward asks for that: the best launch at a cap of 6 m/s² peaks at 2.4 and takes 3.6 to 3.8 s from 0 to 8 m/s
for every coefficient from 0.01 on, with the key at 4.8 to 6.0 and 2.1 to 2.9 s (dynamic programming in the jerk model,
`docs/history/launch_accel.md`). It changes the reward of the cars told more than 3 m/s² alone (45 % of a training's agents), not
the model, the observation or the dynamics. Every standard evaluation tells less (2.3 to 2.6), so what it can change there is what
the policy learns among cars that launch harder. Its full run is `k_0171_2000`, `k_0170_2000`'s command with this key and nothing
else changed (queued 2026-12-14). To read it: launches by told cap in the training's world
(`experiments/scratch/launch_accel/run_world.sh` and `launches.py`), CARLA told more than 3 m/s², and nuPlan, whose comfort the user
asked about.

The car's options (ours; user, 2026-12-13, to the plan of the vehicle dynamics report: "Ok implement it and execute the plan
doing the 4 ablations individually and a 5th one combining all"; nine of the ten on by default since 2026-12-14, section 4.3;
`sim/README.md`, "The car's options") make the training car more like the evaluations' cars. Four groups, each a full run on
`k_0162_1000`'s settings, and all of them in `k_0168_1000`:
- `env.rear_axle_random_max_ratio=0.34`: the car turns about its rear axle, 0.25 to 0.34 of its length behind the box centre,
  hidden (`k_0164_1000`). Why: five tight right turns of `k_0151_1000` touch the road edge with AlpaSim's car and pass with ours.
- `env.steer_limit_random_max_rad=0.85`: its largest steering angle is drawn from 0.5 rad up to that, instead of 0.55, and told in
  one more input (`k_0165_1000`). Why: on Town13 `k_0162_1000` is at the limit in 10 % of the ticks in tight turns.
- `env.understeer_random_max_s2pm2=0.002 env.steer_lag_random_max_s=0.3 env.accel_lag_random_max_s=0.3
  env.steer_offset_random_max_rad=0.07 env.obs_measured_motion=true`: the car turns less the faster it drives, answers late
  and now and then steers off by itself, hidden, and the policy sees its real yaw rate and accelerations beside its commands,
  three more inputs (`k_0166_1000`). Why: this mismatch costs 13 of 400 scenes in our stand-in for AlpaSim and 0.008 to 0.019
  of the score in AlpaSim itself unless our driver cancels it with AlpaSim's own parameters; the run succeeds if its score
  without that correction reaches the score with it.
- `env.lateral_limit_random_max_mps2=8.0 env.swerve_jerk_mps3=15.0 env.grip_circle=true`: the largest lateral acceleration is
  drawn from 4 m/s² up to that and told, four more actions swerve with 15 m/s³ (16 logits), and braking and cornering share the
  grip that the told braking limit stands for (`k_0167_1000`). Why: a dodge of 2 m takes 1.3 s with the reference's 4 m/s³ and
  4 m/s², 0.8 s with these.
What came of them (`docs/history/vehicle_dynamics.md`, "What came of the five runs"; one seed each): no group moves a
benchmark's score by more than two trainings differ anyway. Nine of the ten are defaults (section 4.3); `env.swerve_jerk_mps3`
was reverted to `null` (the original 12-action space) by default on 2026-12-14 and is kept only so existing 16-action policies
(`k_0167_1000` to `k_0169_2000`) load, to be removed in the future (section 11). The hidden answer has the clearest effect: nuPlan's comfort +2.4 and +2.6 points, 1.6 less progress. It
does not replace the correction on AlpaSim: 0.9423 without it against 0.9468 with it, `k_0168_1000` 0.9516 against 0.9613.
The rear axle passes the five tight turns and has 33 km per at-fault incident on AlpaSim, the runs without it 13. On
Town13 a car with the wider limits corners above 5 m/s² for about a second an hour.
With a told limit the model has another input, so it is another model: its files load in the evaluations, which read the keys from
the run's `config_full.yaml`. What each co-simulation tells such a run of its car is in `src/cosim/README.md`.

`env.wreck_clear_share=<share>` (ours; user, 2026-12-13; 0.75 by default since that day, section 4.3; 0 is the reference;
`sim/README.md`, "Wrecks that are cleared")
takes this share of self-play's wrecks off the road once another agent has waited for them: U(3, 20) s in all, slower than 1
m/s, the wreck ahead within 10 m. A wreck is an agent that an infraction stopped; without the option it stands to the episode's
end, so in training nearly every vehicle that has stood for long never moves again (93 % at 20 s). It changes the world
alone: the same model, observation and rewards, and no evaluation. Why: on Town13 the ego leaves its route where a vehicle
stands in its turn, which holds 55 % of the route that is not driven (`docs/history/town13_val.md`, "Blocked turns"). Its full
run is `k_0163_1000` (0.75 on `k_0162_1000`'s settings): Town13 56.0 % route completion and NDS 16.26 against 44.0 % and 10.05,
longest6 v2, nuPlan and self-play as good, AlpaSim 0.9369 against 0.9629 (`docs/results.md`); one seed.

`env.human_pose_reward=<per second>` (ours; user, 2026-12-09; default 0, off; `sim/README.md`, "The human's pose in log
replay") pays a log-replay ego for being where the human of its log is at the same step: the rate at the logged pose,
falling linearly to 0 at `env.human_pose_reward_radius_m` across the human's heading and
`env.human_pose_reward_along_radius_m` along it (2 m each by default), measured over the four corners of the ego's
box, so that the heading counts too. The actor is not shown the logged pose. `env.human_pose_critic_inputs` (`pose`,
the default; `flag`; `none`) gives the value head alone columns for it: a flag that the row is a replay row with a
logged pose, and with `pose` the human's pose relative to the ego. It needs `extensions.log_replay=true`, and for the
columns the shared network. The evaluations keep the option as they keep a run's other env keys: their agents have no
log, so the columns are 0 and nothing is paid. `docs/history/human_pose_reward.md` ("A reward for being where the human is") has the local
tests and the full run `k_0154_1000` (0.01 per second, training since 2026-12-09).
How strong (measured 2026-12-09; the same file, its last two items): the rate is what a second on the pose pays, so a
replay episode of 19.65 s earns at most 19.65 times it and, at the share of 0.26 that a run at 0.01 reaches, 5 times
it. 0.01 is 12 % of the episode's goal reward (0.43) and 0.085 equals it. Full runs: 0.01 (`k_0155_1000`) reaches a
share of 0.26 to 0.28 and leaves self-play's return where it is without the reward; 0.1 (`k_0156_1000`) holds 0.47
from its first 100 epochs on, at the humans' speed in replay (5.0 m/s where the others drive 6.8), and is 9 to 12 %
behind in self-play's return at epochs 900 to 1,500; 0.3 (`k_0157_1000`) reaches 0.50 and does not learn self-play
(0.8 goals at epoch 900 where the others have 4.9). Self-play pays for a reward it never receives because the
advantage filter's threshold is 1 % of the largest |advantage| of all rows and a minibatch's advantages are normalised
together: the rows that earn more take the update (at 0.3 two thirds of the kept rows are replay rows, a fifth of the
data, from epoch 100 on), and the one policy carries the humans' pace into self-play. A probe that continued a trained
model for 300 epochs understated this (no cost at 0.1, 13 % at 0.3; 63 % at 1.0 and the end of self-play at 10): a
trained policy goes on driving where a new one does not learn to. The return to read: `environment/episode_return` is
self-play's alone and holds no human reward, `log_replay/episode_return` is replay's and holds it, and
`total/episode_return` (added 2026-12-09; the runs up to `k_0157_1000` do not log it) is the mean over the episodes
of both kinds, of which about five of six are replay's (`src/ppo/README.md`, "Log replay", its metrics). By that total
a stronger reward collects more (at epoch 1,220: 0.89 without, 0.94 at 0.01, 1.56 at 0.1, 2.33 at 0.3, estimated from
the runs' logs with episode counts of valid rows over episode length), which is why the optimiser gives up self-play
for it. `avg_distance_per_infraction` at epoch 1,700: in replay 7,346 m without, 7,781 m at 0.01 and 11,132 m at 0.1; in
self-play 18,671, 18,383 and 18,533 m, so 0.1 is as safe per metre in self-play and drives 7 % less far per episode.
**In the evaluations the reward helps nowhere and costs from 0.05 on** (2026-12-10; the runs at 0.01, 0.05, 0.1, 0.15
and 0.3 in section 1.2; the same file, its last item): 0.01 is the baseline within what runs differ by; 0.05 leaves
self-play and CARLA alone and costs nuPlan 1.9 points; from 0.1 on self-play and CARLA fall too (the update, above).
nuPlan loses progress and nothing else: the ego drives 0.92 and 0.87 of its expert's metres at 0.1 and 0.15 (1.04
without) and newly stands in about 25 of the 1,118 scenarios, mostly turns that start at a junction. The cause is
what the reward is, not a fault in it. More than half of it is paid for standing while the human stands (the humans
of the nuPlan scenes stand in 34 % of their steps; an ego that never moves earns a share of 0.276), so by its weight
it is a reward for the human's timing. In the scenes a training plays (each nuPlan log about 6,000 times, always with
the same human) the policy learns that timing, though it does not see the human: at 0.15 it drives 1.00 of its
human's metres and starts within 0.9 s of it. In scenes it has not seen the timing is gone and its average is left,
a slower ego that waits longer: in Val14 the ego's progress agrees with its expert's no better than without the
reward (correlation 0.95 for both). What does carry over is where the human drives (AlpaSim's held-out scenes:
distance to the recorded path 28.8 m without, 13.0 m at 0.1 and 9.1 m at 0.15; out of the corridor in 19.5 %, 8.8 %
and 5.8 % of the scenes), which no score in use counts.
**Decided (user, 2026-12-10, section 11): the option stays in the code, off, and the defaults stay `k_0151_1000`'s.**
The strength to come back to, once there is more replay data and a benchmark that can score closeness to the
human, is 0.05 with the bound, `k_0159_1000`'s configuration: `env.human_pose_reward=0.05
extensions.truncation_value_max=30`. It is the one strength that makes the driving more human-like without a cost
to self-play and CARLA (AlpaSim's held-out scenes: distance to the recorded path 15.2 m against 28.8 m, out of the
corridor in 9.8 % against 19.5 %; share 0.41 in training's scenes); its price today is the 1.9 points in nuPlan.
Not built: a reward for the human's path alone, without its timing.

`extensions.truncation_value_max=<value>` (ours; user, 2026-12-09; 30 by default since 2026-12-14, section 4.3; `null`
is the reference, which pays all of it; `ExtensionConfig` in `src/config/trainer_config.hpp`) bounds what a truncated
step pays: its reward gets `gamma x min(V, the bound)` in place of `gamma x V` of the last observation
(`spc_rollout_step`; with `train.use_value_bootstrapping=false` nothing is paid there and it does nothing). The
stored value and every other row are unchanged, and a bound that no value reaches changes no bit. It is there for log
replay: an episode of about 66 steps ends by truncation, so 94 % of its first value is the value its end pays, the
critic's own. In a scene whose passes earn next to nothing that value has no other source; in run `k_0154_1000` one ran
away to 600, and its advantages starved the advantage filter of every rank (`docs/history/human_pose_reward.md`, the
item on the dip; nine earlier log-replay runs show the same signature, smaller). Of the 16 full runs with NuRec's
scenes and without the bound 12 had such values, `k_0162_1000` and `k_0163_1000` among them; none of the 5 with it
(`docs/history/advantage_filter.md`). A bound stops the damage, not the error: such a scene's value then sits at the bound.
**Warning: the number is in units of reward.** 30, run `k_0155_1000`'s, was chosen for the default rewards
(`env.reward_goal=1`, `env.reward_mode=gigaflow`, no `train.normalize_rewards`), `train.gamma=0.999` and the default
goal spacings. With those a healthy run's largest value is 16 to 19 in self-play and 28 to 30 in log replay (26 in
`k_0169_2000`, with the cars and wrecks of the defaults of 2026-12-14), and the
filter's largest advantage about 18 (`k_0151_1000`'s final model): 30 almost never binds there, and what it lets
through costs the filter little (single rows of 75 to 150 cost `k_0154_1000` a tenth of its kept fraction, rows of
200 and more nine tenths). After a change to the size of the rewards, to the discount or to how often a goal comes
(goal spacings, speeds), choose it anew from a healthy run's largest values: too low and it cuts values that are real,
too high and it bounds nothing. **A stronger `env.human_pose_reward` is no reason to raise it** (a probe, not yet a
full run). It makes replay values above 30 real (an ego on the pose earns 300 times the rate at this gamma), but what
the bound protects is the filter, whose scale the rest of the training sets: in the probe of 2026-12-09 a bound raised
with the reward (330 at 1.0 per second) let the largest advantage climb to 53 and rising where 30 held it at 36,
self-play's return fell to a quarter of the other arm's, and the share earned was the same. With 30 a replay value
stays below 30 plus what the episode still pays, and the runs of the stronger reward keep it. It does not hold the
filter's scale there: in the full run at 0.1 (`k_0156_1000`) `losses/ema_max` climbs from 18 at epoch 900 to 22 at
epoch 1,500 where the run at 0.01 stays at 17, and the filter keeps 0.17 of the self-play rows instead of 0.25. A run
prints the bound at its start, with a warning when `env.reward_goal`,
`env.reward_mode`, `train.normalize_rewards` or `train.gamma` are not the ones 30 was chosen for
(`config_truncation_value_max_text`); the goal spacings it does not check.

**Muon** (the user's ablation of 2026-11-26, then the setting `extensions.optimizer=muon`; since 2026-12-01 the
optimizer of every run, when that setting and AdamW for every parameter went; `src/gpu/muon.hpp`, `src/ppo/README.md`):
- Muon steps the 2-D weights between activations (`policy_hidden_matrices`): the encoders' second layers, the trunk
  and the heads' first layers, 4,046,848 of the shared network's 4,070,925 parameters. AdamW keeps the encoders'
  first layers (they read the observations), the heads' output layers, biases and norm weights, as Moonshot
  (Moonlight, Kimi K2) and DeepSeek-V4 keep embedding, output layer and vectors on AdamW.
- The step is `torch.optim.Muon`'s (Nesterov momentum `extensions.muon_momentum`, by default 0.98 since 2026-12-01,
  the study's best, where torch has 0.95 (section 1.3); a bf16 Newton-Schulz iteration; decoupled weight decay
  `extensions.muon_weight_decay`, by default `train.adam_weight_decay`'s 0.01) at `train.learning_rate` and its
  schedule, from the gradient clipped by its group's norm as for AdamW. It differs from torch in two places:
  - PufferLib 5.0's coefficient schedule (one triple per step): the update ends with singular values in [0.98, 1.03]
    instead of [0.68, 1.13], at the same cost.
  - Moonshot's step-size rule with `extensions.muon_update_rms` 0.4 in place of their 0.2: a step's RMS is 0.4 times
    the learning rate per element.
- Why 0.4: Moonshot matched the RMS of AdamW's steps in their LLM trainings. In job 10770's final trainer state the RMS
  of AdamW's normalised step m/(sqrt(v)+eps) on these matrices is 0.33 to 0.48 (trunk 0.35 to 0.38, critic head's
  first layer 0.73), 0.39 weighted by size, so 0.4 keeps the baseline's step size. Smaller steps cost this trainer
  much more than samples (the CaRL run, section 1.3).
- But AdamW's steps are smaller early and with fewer rows per step: after 20 epochs on the dev PC (16 workers,
  minibatches of 65,536 rows, seed 1000, the fastest configuration; `experiments/{adamw,muon}_smoke*`) their RMS is
  0.11 to 0.21 (0.13 weighted). There, over epochs 16 to 20, AdamW had a KL of 0.0079 and a clip fraction of 0.105,
  Muon at 0.2 0.0090 and 0.125, and Muon at 0.4 0.0161 and 0.229; the return was the same in all three (-0.46 to
  -0.48, from -1.02). The full runs decided for 0.4 (section 1.3): 0.2 ended at 6.044, 0.4 at 6.212 to 6.228.
- PufferLib 5.0's own Muon (its native trainer, `src/algo.cu`) differs in more ways: Muon on every matrix (input and
  output layers too), heavy-ball momentum, no weight decay, plain Nesterov SGD for vectors at the same learning rate
  (0.015 by default, 0.001 for its Drive environment), and Keller Jordan's step factor sqrt(max(1, rows/cols)), which
  needs a learning rate of its own.
- Exactness: with torch's coefficients the GPU's steps are `torch.optim.Muon`'s bit for bit (RTX 5090,
  `tests/gpu/test_muon.cpp`).

### 4.3 Defaults that differ from the reference

**The design.** Since 2026-12-01 the defaults are this trainer's best configuration, run `k_0109_3000`'s (user: "Make
the best config the default", section 11). Its design differs from the reference's in seven settings, which
`config_set_reference_design` (`src/config/trainer_config.hpp`) sets back:

| Default here | The reference's value | What differs |
|---|---|---|
| `policy.backbone_activation=relu` | `gelu` | another model (section 4.2) |
| `extensions.encoder_norm=rms_norm` | `layer_norm` | another model |
| `policy.fp32_heads=false`, `train.tf32=true` | `true`, `false` | bf16 heads; `train.tf32` is a label that the validation demands |
| `extensions.shared_network=true` | `false` | one backbone for actor and critic |
| `extensions.fp8_emulation=all`, `extensions.fp8_kernels=native` | `disabled`, `emulated` | the backbone's products on FP8 operands, on the FP8 tensor cores (sm_120 here); the same model files |

- A run's saved settings that lack one of these keys, or one of the training data's below, read as the behaviour before
  the key existed (`config_load_run_settings`, which `spc_eval` and the co-simulations' policy servers use): a file
  lacks the keys that came after it was written (the first runs' `config_full.yaml` has no `extensions` design key, the
  reference's `config.yaml` no `extensions` section), so every run reads as what it trained.
- **The optimizer has no setting back:** Muon steps the hidden weight matrices and AdamW the rest (section 4.2). AdamW
  for every parameter, the reference's, was `extensions.optimizer=adamw` until 2026-12-01 (user: "you can remove the
  old option"); it remains only as the update's mode for the tests against PyTorch (`PpoSettings::muon`) and in
  `spc_bench ... adamw`. The setting is refused in a config file or override with that note, read past in a run's
  saved settings, and a trainer state of AdamW is refused (`src/ppo/checkpoint.hpp`).

**The sample budget.** `train.total_timesteps` is 375 B where the reference's is 1 T, and counts every row a run
trains on, the log-replay workers' as much as self-play's (since 2026-12-09, user: "Can't we rather put total
timesteps to 375B?", section 11): 300 B self-play steps and, at the default ratio of one replay worker beside four
self-play workers, 75 B replay steps. It is the last step a run logs. Until that day the budget counted self-play
steps alone and was 300 B, which with log replay was the same training: the same 2,236 epochs on 8 GPUs and the same
schedules. What follows from the count:
- A run with log replay from before that day that sections 1 and 12 call 100 B or 300 B named
  self-play steps; the same run is `train.total_timesteps=125000000000` or `375000000000` now.
- Without log replay every row is self-play's: `extensions.log_replay=false` with the default budget trains 375 B of
  self-play, and run `k_0117_3000`'s training is `train.total_timesteps=300000000000` with it.
- Another `extensions.log_replay_ratio` divides the same budget differently (0.5: 250 B and 125 B).

The 300 B of self-play are run `k_0117_3000`'s settings, the default since 2026-12-04 (user: "Make the config of this
run the default (using 300 B samples)", section 11), which were the defaults above with that budget. The cosine
schedule ends there: 2,236 epochs on 8 GPUs, 2 h 13 min on one node. That run reached the training return of AdamW's 1 T runs (5.680 against 5.633 to 5.686) and their
evaluations in nuPlan, self-play and AlpaSim, not in longest6 (section 1.6); Muon's 500 B and 1 T runs end higher
(5.99 to 6.00 and 6.26 to 6.27). `config_set_reference_design` sets the design back, not the budget: run 0085's
recipe also needs `train.total_timesteps=1000000000000`, and so does a run to compare with the 1 T rows of section 1.
A run's saved settings always hold the budget it trained, so evaluations are unaffected; a run with log replay from
before 2026-12-09 holds it in self-play steps, and one that is not finished is relaunched with a quarter more
(`src/ppo/README.md`, "Log replay", Files).

**The training data.** Since 2026-12-07 the defaults train run `k_0129_1000`'s data (user: "k_0129_1000 seems superior to
128 so it can become the new default", section 11; earlier that day `k_0127_1000`'s): log replay of the nuPlan train split
(90 %) and NuRec's train scenes (10 %) beside self-play (75 B replay steps beside the 300 B of self-play: the 375 B
of `train.total_timesteps`), and red lights
counted by lane; since 2026-12-08 with a replay ego whose top speed covers its log, which made them run `k_0151_1000`'s
(section 11); and since 2026-12-14 with at most a value of 30 paid at a truncation (user: "ok add this as default to run 170").
`config_set_reference_data` sets the first and the last two back, and the twelve settings of the training's world
below (plus `env.swerve_jerk_mps3`), which makes it self-play as the reference trains it:

| Default here | The reference's value | What differs |
|---|---|---|
| `extensions.log_replay=true` | `false` (the reference has no such option) | replay workers beside the self-play workers (section 4.2); about a third of self-play's SPS |
| `extensions.log_replay_store_dir=experiments/log_replay_store_nuplan_nurec`, `extensions.log_replay_dataset_weights=nuplan=0.9,nurec=0.1` | none | the store of both datasets in the cluster's project folder (67.5 GB); `k_0127_1000` trained on nuPlan's alone (`experiments/log_replay_store_nuplan`, `nuplan=1`) |
| `extensions.log_replay_min_goal_spacing=35`, `extensions.log_replay_max_goal_spacing=350` | `null`: env's 20 to 200 m | replay goals as sparse per km as self-play's (`docs/history/log_replay.md`, `k_0125_1000`) |
| `extensions.log_replay_truncate_at_route_end=true` | `false` (the reference gives the goal at the route's end again) | reaching the route's end ends a replay episode as its time limit does (`docs/history/log_replay.md`, "The ego that avoids its last goal") |
| `extensions.log_replay_valid_starts_only=true` | `false` | no replay episode starts off the road or right at its edge: 1.5 % of the nuPlan scenarios are not played (`docs/history/log_replay.md`, "Starts off the road") |
| `extensions.log_replay_top_speed_covers_log=true` | `false` (the reference draws the replay ego's top speed like a self-play agent's) | the replay ego's top speed is at least 1.1 times its log's fastest speed, so its first step no longer brakes it in front of recorded cars (`sim/README.md`, "`top_speed_covers_log`"; `docs/history/log_replay.md`, "The slow car on the highway") |
| `extensions.red_light_rule=lanes` | `lines` | which red lights count, in self-play and replay (`sim/README.md`, "Red lights by lane"); on the CARLA maps nearly as `lines`, in the nuPlan scenes only the lights of the ego's own way (0.9 % of the logged drivers violate one, by line 17 %); the evaluations keep the reference's check |
| `extensions.truncation_value_max=30` | `null`: the critic's whole value | the most that a truncated step pays, so that a replay scene's value cannot run away through what its own end pays (section 4.2, with the warning to choose it anew when the rewards change); no bit differs until a value passes 30 |

**The training's world.** Since 2026-12-13 the defaults have run `k_0163_1000`'s configuration (user: "ok add the 163 to the
default then so that future runs all use this setting", section 11), which is `k_0151_1000`'s with three settings of the `env`
section (section 4.2), and since 2026-12-14 the car of run `k_0168_1000` without `env.swerve_jerk_mps3` (user: "Ok make 168 the
default + 163", then "Ok revert to the original action space. I guess only by default for now to not brake existing policies but
make a note that we remove this feature in the future."), nine of the ten keys of the car's options (`k_0169_2000`, queued at
commit `6f81515`, still trained with `env.swerve_jerk_mps3=15`). They are the trainer's defaults (`config_default_env`,
`src/config/trainer_config.hpp`); the simulator's own (`sim/sim_env_config.h`) stay the reference's, which its exactness tests
compare with:

| Default here | The reference's value | What differs |
|---|---|---|
| `env.brake_limit_random_max_mps2=11` | `null`: 5 m/s² for every agent, not told | each agent's strongest braking is drawn from 5 to 11 m/s² and is one more input of the policy, so another model (run `k_0161_1000`); the CARLA jobs tell such a run its car's 7 m/s² (`eval/README.md`) |
| `env.accel_scale_random_max=3.0` | `null`: C_acc up to 1.5, 3.75 m/s² | cars that accelerate at up to 7.5 m/s² (run `k_0162_1000`) |
| `env.wreck_clear_share=0.75` | `0`: a wreck stands to the episode's end | three in four wrecks leave once another agent has waited for them (run `k_0163_1000`) |
| `env.steer_limit_random_max_rad=0.85`, `env.lateral_limit_random_max_mps2=8` | `null`: 0.55 rad and 4 m/s² for every agent, not told | each agent's largest steering angle (0.5 to 0.85 rad) and lateral acceleration (4 to 8 m/s²) are drawn and are two more inputs; the CARLA jobs tell such a run its car's 0.83 and 7 (`eval/README.md`) |
| `env.grip_circle=true` | `false` | braking and cornering share the grip that the told braking limit stands for (`env.swerve_jerk_mps3` stays `null`, 12 logits, kept only for existing policies and to be removed) |
| `env.rear_axle_random_max_ratio=0.34` | `null`: the car turns about its box centre | it turns about its rear axle, 0.25 to 0.34 of its length behind the centre, hidden |
| `env.understeer_random_max_s2pm2=0.002`, `env.steer_lag_random_max_s=0.3`, `env.accel_lag_random_max_s=0.3`, `env.steer_offset_random_max_rad=0.07` | `null`: the car does at once and exactly what it is told | it turns less the faster it drives, answers up to 0.3 s late and now and then steers off by itself, hidden |
| `env.obs_measured_motion=true` | `false` | the policy sees its real yaw rate and accelerations beside its commands, three more inputs |

- `k_0168_1000` (the car's options without the wreck rule) against `k_0162_1000` (neither), seven GPUs, seed 1000: nuPlan 0.9336
  and 0.9174 (0.9300 and 0.9180), AlpaSim 0.9613 and 27.4 km per at-fault incident (0.9629 and 11.8), longest6 v2 65.23 (67.43),
  Town13 45.5 % and an NDS of 12.19 (44.0 %, 10.05), self-play 51,201 km per infraction (71,492): the extra ones leave the road.
- `k_0163_1000` against `k_0151_1000`, both on seven GPUs with seed 1000: nuPlan 0.9349 and 0.9273 (0.9382 and 0.9309),
  self-play 61,712 km per infraction (104,181), AlpaSim 0.9369 (0.9338), longest6 v2 70.21 with the CARLA jobs' settings of
  2026-12-12 (65.89 with the earlier ones), Town13 56.0 % route completion and an NDS of 16.26 (25.5 and 21.0 %, 7.07 and
  6.94 with earlier settings). The steps between them one by one: `docs/results.md` section 1.2.
- `k_0151_1000` against `k_0129_1000`, both on seven GPUs with seed 1000: nuPlan 0.9382 and 0.9309 (0.9352 and 0.9314), self-play
  104,181 km per infraction (88,970), longest6 v2 65.89 (62.64), AlpaSim with corrected steering 0.9338 (0.9183), its 77
  highway scenes 0.942 with 4 at 0 (0.824 and 11). One seed; at 100 B the same step had cost self-play and longest6
  (`k_0149_1000` against `k_0132_1000`: 38,337 km against 58,698, 65.21 against 73.62).
- `k_0129_1000` against `k_0127_1000`, both on seven GPUs: nuPlan 0.9352 and 0.9314 (0.9359 and 0.9265), self-play 88,970 km
  per infraction (76,243), AlpaSim 0.9023 (0.8853), longest6 v2 62.64 (72.03: 48 vehicle collisions against 8).
- On the same seven GPUs, `k_0127_1000` trained in 3 h 44 min with the build (22.5 M self-play and 5.6 M replay SPS, MFU
  24.7 %) to a final self-play return of 5.445. Against self-play alone (`k_0117_3000`, 8 GPUs, 5.680) it gives up
  self-play: 76,243 km per infraction against 182,778. It gains on real-world maps and in CARLA's scenarios: nuPlan
  0.9359 and 0.9265 against 0.9066 and 0.8780, longest6 v2 72.03 against 61.57, AlpaSim 0.8853 against 0.8138
  (section 1.2; seed and GPU count differ too).
- The default `train.seed` stays 42, and the GPU count is the job's: `k_0127_1000` ran with seed 1000 on 7 GPUs.
- Without its store a training with the defaults stops at its start with the store's path (the dev PC has none: section
  2.3).

**The rest.** Each changes speed, or numbers at seed level, and has a setting that gives the reference's behaviour:

| Default here | The reference's behaviour | What differs |
|---|---|---|
| `runtime.collection=collectors`, `vec.batch_size: auto` (env batches of 16 workers, two on the GPU) | `runtime.collection=driver` | The batch size changes rounding like another seed; with FP8 it also sets the scales of inference |
| `runtime.reserve_driver_core=false` | `true` | Which worker runs on which core, and so which maps it loads |
| `runtime.dedicated_maps=true` | `false`: every sub-environment draws its map from all maps of its cache domain's share | The map assignment: every worker simulates one map of its rank's slice; every map still gets the same number of agents |
| `runtime.worker_executors=true` | one thread per worker | Time only; the same model bit for bit |
| `runtime.update_chunk_rows=auto` (one chunk per minibatch when it fits) | accumulation only through `train.max_minibatch_size` | Rounding only |
| `runtime.inference_head_on_tensor_cores=true` | `false`: bit-identical to PyTorch in the rollout | The order of float32 additions in the float32 heads' first layer |
| `runtime.overlap_gradient_allreduce=true` | `false`: one all-reduce | Last bits (NCCL's summation order) |
| Rollout buffers time-major | agent-major | Which transitions a permutation picks |
| Actions by inverse cumulative sum with a 24-bit uniform number | `torch.multinomial` | The far tail: the first action class has a floor of 6e-8 per step here, the reference never draws below about 6e-8 (the user left it, 2026-11-25) |
| Ranks compare a parameter checksum after every epoch and stop when it differs | no check | |
| Unknown override keys are errors | a warning | |
| A failed wandb start is a warning; the run trains on and uploads later | `wandb.init` stops the run | |

### 4.4 Evidence that the port is the reference

- **Simulator layer:** observations, rewards, terminals, truncations, masks, log dictionaries and final metrics are
  bit-identical to the reference's Python vector env in every trace case, including one worker of 1,024 agents on the
  128 training maps over 1,350 steps with 78,377 agent episodes. The reference's 16 C tests run in the suite
  (`tests/sim/c_tests/`).
- **Layers against PyTorch, on the GPU model that made the goldens (RTX 5090):** on the released checkpoint, logits
  and values bit-identical; trunk, head and slot-encoder gradients bit-identical; a minibatch gradient 95.8 %
  bit-identical; an AdamW step from PyTorch's gradients bit-identical in all 7.6 M parameters over three steps; GAE
  equal to the reference's op. (The production-size cases of these tests were removed on 2026-11-25, section 2.2; the
  small-network cases remain.) The ported tables of `test_ppo_accumulation.py` give the reference's counts in all 22
  cases.
- **Trainer against trainer** (2026-11-22, both run from identical weights on the cluster over many seeds): the same
  behaviour at converged weights (32 seeds each: lane-centre rate 0.5230 against 0.5224, return 5.671 against 5.659);
  the same expected update per module at 1, 2 and 7 ranks (noise-corrected cosine 1.000, length ratio within about 1
  %); the same rollout statistics at frozen weights over several scenario generations; each trainer's update pass
  reproduces its own rollout pass to the last float32 digit (at learning rate 0, KL and clip fraction are 0).
- **One real difference, of rounding size:** a policy is moved 1 to 3 % less per epoch by the trainer that made it. It
  matters only when one trainer continues the other's policy, which no run does.
- **Leads that were chance, not to be followed again:** 1 % more collisions at one and two ranks (0.996 at seven); a
  policy-loss difference at two ranks; a "rough end" of run 1 (higher KL and clip fraction in its last 400 epochs),
  which belongs to that policy, not its binary, and which the reference's best-centred run shows more strongly.
- **Full scale:** the first binary and the binaries after the simulator and kernel speed-ups of 2026-11-21 give
  byte-identical models for the same seed on 7 GPUs (with `runtime.overlap_gradient_allreduce` and
  `runtime.inference_head_on_tensor_cores` off), so those speed-ups changed no result. Later exact changes were
  checked the same way in 2-rank runs: equal losses, or equal models.
