# Decisions of the user on record

Part of the project's reference, split out of `AGENTS.md` on 2026-12-09 unchanged and under the section numbers it
had there. "Section N" here and anywhere in the repository, also written "AGENTS.md section N", is the section with
that number:
1 `docs/results.md`; 2, 3, 12 and 13 `AGENTS.md`; 4 `docs/training.md`; 5 and 6 `docs/speed.md`; 7 `docs/numerics.md`;
8 `docs/evaluation.md`; 9 `docs/cluster.md`; 10 `docs/toolchain.md`; 11 `docs/decisions.md`
(the table at the top of `AGENTS.md`). Keep this file current as `CLAUDE.md` says.

## 11. Decisions of the user on record

`CLAUDE.md` holds the standing rules. These decisions shaped the code and are not to be re-argued without cause:

- **No LibTorch** (2026-11-20). The expensive layers have hand-written kernels anyway; LibTorch has no
  `torch.compile`; its builds for CUDA 13.0 ended and use GCC 13. The price is hand-written backward code, hence the
  gradient tests.
- **"Same model" means equal within seed noise;** bit-identical runs against Python are not required.
- **Strict PPO order.** No collection during the update: "training phase should stay separate to not introduce policy
  lag" (2026-11-20), "I do not want this for now, this introduces policy lag" (2026-11-24).
- **The PRO 6000 is the target:** "5090 is not so important to be fast" (2026-11-23).
- **Determinism is kept** in the FP8 kernels (it costs under 1 %). Bitwise reproducibility against the reference may
  be given up "if the speedup is significant ... if the erros are small"; own kernels are preferred when they match
  cuBLAS (2026-11-24).
- **MFU counts FP8 products against the FP8 peak** (2026-11-23).
- **MFU counts the FLOPs the model requires** (2026-12-04, when `k_0121_1000` read 30 % where the runs before read
  43 %: "Clearly MFU has a correct definition"; then, to this file's finding that the count since commit 249b514 is
  the published definition's and the reference's count is not: "Yes keep the new count"). Valid slots only, and
  behind the max over the slots one winning slot per output channel in both gradients of an encoder's second layer;
  section 5 has the rule and its source, section 1.1 every full run in this count.
- **FP8 criterion:** "if it stays within variance also fine. We just don't want a significant drop like 10% lower
  return" (2026-11-23).
- **Second design:** worth building only above 1 % SPS, ablated with a full run (2026-11-21).
- **Kernel redesigns** are kept "as a seperate file to compare" (2026-11-23).
- **The simulator** may be changed for speed while every value stays the reference's; it is built with GCC 16 and may
  use C++ features (2026-11-24). Dedicated maps: "Since it helped turn it on by default".
- **New defaults** (2026-11-25): executors and sticky FP8 scales. `runtime.deterministic` exists for seed determinism
  at a price in speed.
- **The optimization session is closed** (2026-11-25): "this isn't worth it. Lets wrap up this optimization session.
  We had quite good results training is now running at 40M SPS whereas previously it was at 10.5M SPS."
- **Evaluation:** as much of the co-simulation code as possible in C++, "its ok if the speedup is not great"; the HTML
  replay pages stay; results go to wandb (2026-11-23 and 2026-11-24). The self-play evaluation renders at most 10
  failed episodes per shard, 80 in all (2026-12-10: "there is a number of max selplay infraction examples that are
  rendered. Can you cut it in half"; 20 before, `eval.max_rendered_failures`).
- **The repository is standalone** (2026-11-25): "Now that we have finished the port I think we don't need reference
  files or checks comparing to the original anymore."
- **The entry file for agents is `AGENTS.md`, and `README.md` is a short introduction for human readers**
  (2026-12-10): "I would like to move the README into an Agents.md something so that agents know to read this file.
  And have the main repository README be a small file written for humans giving a brief introudction what this repo
  does and achieved". The file kept its content and section numbers, and every citation was renamed with it
  (`AGENTS.md` section 13). `CLAUDE.md` keeps the rules.
- **Reports of runs:** "Run. SPS (whole run), MFU (whole run), final return", with the row names of section 1.1.
- **Run names** (2026-11-26): "new model runs should have the same number scheme as they used to with the following
  pattern. k_0085_1000 k_0086_1000 k_0087_1000 ...": `k_<number>_<seed>`, numbered on from the reference's last run
  (section 2.4).
- **longest6 v1 is not run by default** (2026-11-26): "I want to disable evals for longest6 v1 by default".
- **AlpaSim belongs to every evaluation suite** (2026-11-29): "when you run eval suites include alpasim it seems to be
  missing in your analysis" (`submit_run_evals.sh` submits it by default since).
- **CARLA's Town13 validation belongs to every evaluation suite** (2026-12-09, the day it was set up): "Make town 13
  eval one that is automatically queued at the end of training (or executed in parallel)". It is the last of
  `default_evaluations.sh`: a training job with `EVALUATE=1` runs it after AlpaSim, `submit_run_evals.sh` submits it
  with the others (section 2).
- **Town 13 1.0 is a second Town13 benchmark, to replace the first** (2026-12-14, to the analysis of the benchmarking repository's
  CARLA 1.0 and Leaderboard 2.1): "add this as a second town 13 benchmark, which we call Town 13 1.0 for now. In the future
  we will remove the original one once we successfully transistioned to the new one. Do the Car calibrations." Two proposals of the
  analysis went in with it, not objected to: the policy is shown Town13's stop signs, from the map, although the new leaderboard
  can book none; and our own job drives the benchmark's evaluator, routes and scoring as they are. What the policy is told and
  shown is what is decided for the first one (`eval/README.md`, "Town 13 1.0", which also lists what goes with the original).
- **A benchmark is driven as it is** (2026-12-09, to a Town13 result from routes without their 8 ParkingExit
  scenarios, which the policy does not get out of): "No we definetly don't drop scenarios or hack the benchmark in any other way. Fix this. If there is an issue with parking we work on
  the harness or policy". So no scenario is dropped and no route, scenario or scoring rule of a benchmark is changed;
  what a policy fails at is work on the harness (what the policy is shown, how its actions reach the simulator) or on
  the policy. The setting that dropped scenarios (`DROP_SCENARIOS`) is removed, and the Town13 job refuses another
  routes file (`eval/README.md`, "CARLA Town13 validation").
- **A CARLA replay holds the whole route, as one page** (2026-12-09, on job 14731's pages, which end after a
  route's first 20,000 ticks: "Can we store the whole run?"; 2026-12-11, on the page per 20,000 ticks that came of
  it: "that the html replay is capped to 19999 is a bug", and "Is that really necessary or could we have 1 bigger
  replay"). The CARLA jobs keep of a tick the ego, its 50 nearest partners at most and the traffic controls near
  the route (`COSIM_OBS_HTML_COMPACT=50`; the 50 are this file's choice, not the user's word: the policy is shown
  20) and a route of any length in one file (`COSIM_OBS_HTML_MAX_STEPS=100000`;
  `eval/README.md`, "CARLA Town13 validation").
- **Town13 validation does not zero the other vehicles' stopped time** (2026-12-09): "turn it off for town 13
  please." `eval_longest6_v2.sh` sets `COSIM_ZERO_PARTNER_STOPPED_TIME=0` for `BENCHMARK=town13_val`; longest6 v1
  and v2 keep the server's default of 1, the reference's.
- **The policy is shown the open doors of vehicles on CARLA** (2026-12-09, on a Town13 route where the ego hit the
  open door of a parked car): "We should add these open doors into the observation of the policy. I have done
  something similar here I think which you can use for inspiration" (CaRL). The Leaderboard 2.0 agent sends CaRL's
  box of the door as a partner, on by default (`COSIM_OPEN_DOORS`; `eval/README.md`, "CARLA Town13 validation"). No
  longest6 route opens a door, so only Town13's numbers differ from those without it. Static props stayed off
  then (`COSIM_STATIC_PROPS`): the word was for the doors.
- **On Town13 the policy is shown the static props and the parked cars** (2026-12-11, on two collisions of job
  14799 with what the policy was not shown, the settings for it existing and off: "I thought we had fixed this kind
  of issues already but they are still all there."). `eval_longest6_v2.sh` sets `COSIM_STATIC_PROPS=1` and
  `COSIM_PARKED_CARS=1` for `BENCHMARK=town13_val`; longest6 keeps 0, where no static prop was hit (`eval/README.md`,
  "CARLA Town13 validation"). The parked cars are this file's reading of "this kind of issues": the user named a
  sign trailer and a guardrail.
- **The CARLA path can drive backwards, as an option that Town13 validation has on** (2026-12-11, to the plan for
  it, on the parking starts where the policy asks to back up and the harness held the ego on the brake: "ok implement
  it and make it optional. turn it on by default for the Town 13 eval. A speed floor at -2 m/s good idea. A measured
  steering check in reverse. Also do it. maybe you need to tune the conversion differently for backwards driving,
  play around a bit with this after you have implemented it"). `COSIM_PEDAL_REVERSE` (the server's default 0;
  `eval_longest6_v2.sh` sets 1 for `BENCHMARK=town13_val`), the floor at the jerk model's `MAX_BACKWARD_SPEED`,
  `yaw_rate_gain_reverse` in the route's summary line, and reverse gains for both cars that are measured instead
  of the reference's (`eval/cosim/README.md`, "The reverse gear"). longest6 keeps 0: its numbers so far were driven
  without, and the reference's reversing lost 2.4 driving score there. This ends "we will do at a later time"
  (2026-12-10).
- **Backing up, the ego is told its car's yaw, not the travel heading, on Town13** (2026-12-11, after the finding
  that the heading shown while backing up turned against the steer, to its question "Could it be that if the model
  is driving backwards the steering is somehow inverted?": "Can you fix it?"). `COSIM_SLIP_FORWARD_ONLY` (the server's
  default 0; `eval_longest6_v2.sh` sets 1 for `BENCHMARK=town13_val`): the slip of the commanded steer is added to
  CARLA's yaw only forwards, faded in up to 0.5 m/s (`eval/cosim/README.md`, "The reverse gear"). longest6 keeps 0:
  its ego never backs up, and the setting would change only its heading at walking speed and at standstill. The fade
  forwards is this file's reading of the fix: without it the heading would jump where the car changes direction.
- **The CARLA evaluations show a two-wheeler's true box, walkers keep their pad** (2026-12-11, on bicycles that
  the policy failed to overtake, after the finding that log replay trains on cyclists at their logged size and that
  CARLA's bicycles lie in that range unpadded). First for Town13 only: "So you suggest splitting the setting for
  bicycles and pedestrians and turning it off for bicycles on Town 13? If yes do it and queue a one seed Town 13 eval
  run with this change + all the other fixes we did today" (commit 49ce421, job 15018). Then, after job 15018's
  result: "lets make the smaller bicycles the default then", and to the question whether that meant all CARLA
  evaluations or nuPlan and AlpaSim too: "All CARLA evals". `COSIM_TWO_WHEELER_SIZE_PAD_M`, the policy server's
  default 0 (the reference's 0.8 drives as before), for longest6 v1, v2 and Town13. Walkers stay padded by
  `COSIM_VRU_SIZE_PAD_M` because CARLA's 0.38 m walkers are smaller than any pedestrian in training; nuPlan and
  AlpaSim keep one pad for both (`eval/cosim/README.md`, "Eval adjustments"). "All the other fixes we did today" is
  this file's reading of the clone's c4025be: the Town13 defaults committed that day, not the size margin and the
  standstill deadband of jobs 15015 and 15017, which were ablations.
- **Town13 shows the ego its true box and has no standstill deadband** (2026-12-11, after job 15017, the one-seed
  Town13 validation with both at 0: "i have seen the agent now solve some scenarios that required tight
  maneuvering. I want to keep this setting as default for now"; asked whether for Town13 only or for every
  co-simulation: "Town13 only"). `COSIM_PERCEIVED_SIZE_MARGIN_M` and `COSIM_STANDSTILL_JERK_DEADBAND_MPS3`, settings of
  the policy server whose unset value is the reference's `COSIM_EVAL_OVERRIDES`, 0.2 m and 1.5 m/s^3, which longest6,
  nuPlan and AlpaSim keep; `eval_longest6_v2.sh` sets 0 and 0 for `BENCHMARK=town13_val` (`eval/README.md`). The
  two values are not in a run's config but in the overrides every co-simulation applies on top of it, so a default of
  their own needed code (the user's question: "why are you changing the c++ code and not just the default values in
  the config?").
- **Town13's stop signs get lines across their lanes, where the leaderboard counts the stop** (2026-12-11: "In the
  town 13 evaluations the model still gets stop sign infractions. This is likely due to stop signs not being correctly
  put into the map of the policy. Fix it."). `COSIM_STOP_SIGN_LANE_LINES` (the server's default 0;
  `eval_longest6_v2.sh` sets 1): the line spans the driving lane and lies 0.295 m past the
  trigger centre on Town13 (`eval/cosim/README.md`, "Stop signs"). longest6, whose hand-placed signs already give lines
  across the lane (2.70 to 5.12 m), followed on 2026-12-12 (next item).
- **The CARLA jobs drive with a goal radius of 5 m, an acceleration cap of 2.6 m/s² and stop lines across the lanes, on
  Town13 and on longest6 v2** (2026-12-12, to the sweeps of radius and cap with `k_0162_1000`: "Ok so lets queue a run
  that combines the best config. Use 5m radius, limit of 2.6 and the stop sign fix. Also make those the default
  values.", and for longest6: "Also put the same values on longest6 than on Town 13."). `COSIM_GOAL_RADIUS_M` 5,
  `COSIM_ACCEL_LIMIT_MPS2` 2.6 and `COSIM_STOP_SIGN_LANE_LINES` 1 in `eval_longest6_v2.sh`; the policy server's own
  defaults and the other co-simulations keep the reference's. "The same values" is read as these three: the ego's true
  size, the standstill deadband, the reverse gear, props, parked cars and the stopped time stay Town13's alone. On
  Town13 the normalized driving score counts beside the driving score ("more robust to the exponential nature of
  collisions"). Later longest6 v2 scores do not compare directly with those from before (`docs/results.md`).
- **The braking limit is drawn per agent and shown to the policy, as an option, and one thing is changed per run**
  (2026-12-11, after route 13 of job 14799 hit the car ahead at six of Town13's hard stops: "Maybe we should set it to
  random between -5 to -11 and tell the policy about it as an input? then we can configure it at inference time to
  match the CARLA cars physical limits."). `env.brake_limit_random_max_mps2` (null by default; `sim/README.md`, "The
  braking limit per agent") and the CARLA server's `COSIM_BRAKE_LIMIT_MPS2`. To the rest of the plan: no braking jerk
  that grows with the limit ("Lets go more slowly with the changes and not do jerk scaling for now and see if it
  works without"); the positive acceleration in the CARLA evaluations stays at C_acc 1 for now ("Lets put it on the
  todo then to tune later, lets not confound too many things at once"; section 12); a cap by power on the positive
  acceleration is an ablation of its own ("This sounds like it should be a seperate ablation?"); and the first step
  after the implementation is the training run with the limit drawn from 5 to 11 m/s² and nothing else changed.
- **A training whose positive acceleration reaches the CARLA car's is a potential future ablation** (2026-12-11, to
  the finding that C_acc 1.5, the most any run is trained with, still leaves the 5 to 7 m/s² that CARLA's ego reaches
  between 2.6 and 17 m/s out of the policy's reach: "Ok note that down as potential future ablation"): a wider C_acc
  range in training, or the cap by power of the item above. Nothing is planned. The CARLA evaluations can tell the
  policy C_acc up to 1.5 (`COSIM_ACCEL_LIMIT_MPS2`, unset: 1); its try-out with brake 7 is Town13 job 15027 ("Queue an
  ablation with brake limit 7 m/s², acceleration limit 3.75 m/s² (C_acc 1.5)"; `docs/history/town13_val.md`, "The
  acceleration cap in the CARLA evaluations").
- **The comfort thresholds are raised only within nuPlan's comfort limits** (2026-12-11, for the training with a
  higher acceleration limit: "As for the comfort penalty can we raise it while still staying within the nuPlan comfort
  limits? If not we keep them."). nuPlan allows 2.40 m/s² of positive longitudinal acceleration and 4.13 m/s³ of
  longitudinal jerk, below training's 3.0 and 5.0 already, so those stay (`eval/cosim/README.md`, "The comfort
  thresholds against nuPlan's comfort limits"). The training ablation of the higher limit is based on `k_0161_1000`
  (user: "base should be 161").
- **The comfort term may leave the gas out, as an ablation that is off by default** (2026-12-14, to the finding that the term and not
  the told cap holds launches below 3 m/s², after asking "Would that reduce nuPlan scores or is the jerk limit through the action
  space already fine?", and told that it goes beyond the item above: "Implement this as an ablation turned off by default.").
  `env.comfort_ignores_gas` (`sim/README.md`, "Gas and the comfort term"). By default the item above holds as it stands. nuPlan's car is
  told 2.30 m/s², so its reward is the same with and without the key (`docs/history/launch_accel.md`). Its run is `k_0171_2000` (the same
  evening: "Can you queue 171 ablation with the comfort ignores gas ablation?"), `k_0170_2000` with the key and nothing else changed.
- **No hyperparameter sweep over sample budgets** (rungs of 1 B to 1 T samples, the training return as the target): reviewed,
  and the user declined the proposal: "too much compute for too little potential gain". Section 1.4 holds what the review
  measured. (In AGENTS.md section 12 until 2026-12-13.)
- **The training car gets what the evaluations' cars are like, as options, one group a run and a fifth run with all**
  (2026-12-13, to the plan of the report on vehicle dynamics, `docs/history/vehicle_dynamics.md`: "Ok implement it and execute
  the plan doing the 4 ablations individually and a 5th one combining all. There is a lot of free GPUs right now you can queue
  many runs in parallel."). Ten keys, all off by default (`sim/README.md`, "The car's options"), and the runs `k_0164_1000`
  to `k_0168_1000` on `k_0162_1000`'s settings (`docs/training.md` section 4.2). Drawn and hidden is how a car answers, drawn
  and told what it can do. The agent's readings of the plan: the faster sideways jerk is four more actions and not a wider
  C_steer, whose cars could not steer finely; the grip is the told braking limit and has no hidden draw; understeer is per metre
  of wheelbase, and the lateral limit and the comfort thresholds are the road's, so for an understeering car more of its command
  (the thresholds themselves stay, the item above). No tyre model is among them; the user asked why ("I do not see any plan
  to use a tyre model in your plan even though it is so cheap. Why?"), and a sixth run with one is not decided; the agent
  advises against it since the results (`docs/history/vehicle_dynamics.md`, "What came of the five runs"). Nine of the ten are
  defaults since 2026-12-14 (`env.swerve_jerk_mps3` was reverted to `null` the same day and is slated for removal, below).
- **Training's wrecks may leave, as an option, and one run tries it** (2026-12-13, to the finding that the vehicles that
  stand for long in training are wrecks, which never move, and that the policy drives around them: "Implement that and
  queue a training run as an ablation."). `env.wreck_clear_share` (`sim/README.md`, "Wrecks that are
  cleared"), 0.75 in `k_0163_1000`, which is `k_0162_1000` otherwise; the default since its result (next item). "That" is read as the first of the four
  suggestions the user had been given; the numbers (three in four, 3 to 20 s, within 10 m) are the agent's. The other
  three are not built: scripted standing cars behind junctions, a price on leaving the route, goals that count only in
  their own lane (proposed again as the next run: "That was a change you proposed that we didn't test yet? No we don't do
  that for now", 2026-12-13; for turns it came a day later, "Goals that count only in the route's lane" below).
- **`k_0163_1000`'s configuration is the default** (2026-12-13, to its results: "ok add the 163 to the default then so that
  future runs all use this setting"). Read as everything that run had beside the defaults of before: braking limits drawn up
  to 11 m/s², C_acc up to 3.0 and three in four wrecks that leave (`docs/training.md` section 4.3, "The training's world");
  the models from before read as they were trained. And so that such a run is evaluated as `k_0163_1000` was without naming
  it, the CARLA jobs tell a run trained with braking limits of 7 m/s² or more the CARLA car's 7 (`eval/README.md`, "The
  car's braking limit"). The published weights stay `k_0151_1000`'s.
- **`k_0168_1000`'s car joins `k_0163_1000`'s defaults, and a new run trains both** (2026-12-14, first "So far I think its either
  168 or 164 for the new default. I am concerned why 164 was bad on Town 13.", then, to the reason
  (`docs/history/vehicle_dynamics.md`, "Why `k_0164_1000` is weak on Town13") and the proposal to train 168's options on the
  defaults with a new seed first: "Ok make 168 the default + 163. Afterwards queue a new run since this is a new total setting so
  we need another training."). Nine of the ten car's options stay at `k_0168_1000`'s values by default (`docs/training.md` section
  4.3; `env.swerve_jerk_mps3` was reverted to `null` later the same day, next item), and the CARLA jobs tell a run trained up to them the Lincoln's 0.83 rad and 7 m/s² of cornering, as `k_0168_1000` was told
  by name (`eval/README.md`, "The car's steering and lateral limits"). The run queued at `6f81515` (before `env.swerve_jerk_mps3` was reverted) is `k_0169_2000`. What spoke for 168: on AlpaSim the
  two runs with the rear axle had 33 km per at-fault incident, the others 13, and `k_0164_1000` gets stuck on Town13's narrow roads.
- **The action space reverts to the original 12 actions by default, and `env.swerve_jerk_mps3` will be removed in the future**
  (2026-12-14: "About the action space I do not remember approving a change in action space this must have slipped through.", then
  "Ok revert to the original action space. I guess only by default for now to not brake existing policies but make a note that we
  remove this feature in the future."). `config_default_env` leaves `env.swerve_jerk_mps3` at `null` (12 logits); the option stays in
  the simulator, policy, evaluations and config loader only so existing 16-action checkpoints (`k_0167_1000`, `k_0168_1000`,
  `k_0169_2000`) continue to load, and is noted in `AGENTS.md` section 12 for future removal.
- **A truncation pays at most a value of 30 by default, and `k_0170_2000` trains with it** (2026-12-14, to the finding that replay
  values which run away are what starves the advantage filter, that every run since `k_0161_1000` had trained without the bound, and to
  the question whether to make 30 the default and to resubmit the queued run with it: "ok add this as default to run 170").
  `extensions.truncation_value_max=30` (`docs/training.md` sections 4.2 and 4.3); `null` pays all of it, and the runs from before read as
  they trained. It is a backstop and no cure: a scene that runs away then sits at 30, and the number has to be chosen anew when the
  rewards change. With it goes the demand for `train.use_value_bootstrapping`: a default must not refuse a run that pays no value at a
  truncation. Not done, and not asked for: a filter split by source (`docs/history/advantage_filter.md`).
- **Goals that count only in the route's lane, in front of turns, exist as options on CARLA, not in self-play** (2026-12-14: "Instead of
  shrinking COSIM_GOAL_RADIUS_M=5 everywhere (which broke longest6_v2 obstacle bypassing), keep 10 m on straight multi-lane cruising
  segments and place a tighter (3–4 m) pre-junction gate goal on the mandatory turn-connector entry lane whenever the route changes
  road/heading at an upcoming junction (both in CARLA route generation and in self-play route-goal sampling). This sounds like a good
  idea. Can you implement it and test it?"). `COSIM_GATE_GOAL_RADIUS_M` and `COSIM_ROUTE_GOAL_LANES`, both off. The agent's readings: a
  radius of 2 m, as 3 to 4 m are still reached from the lane beside; a gate only where a lane beside the route's leads elsewhere; the
  goals' lanes corrected on the way, as an option of its own. Both are Town13's defaults since 2026-12-14 (the next entry; `eval/README.md`,
  "Goal lanes and turn gates"). The self-play half (`env.turn_gate_share`, `env.turn_gate_radius_max`) was built and removed the same day,
  never trained with: asked what it was for and told that `k_0169_2000` reaches 98 % of such gates without it, the user said "yes remove
  it". It is in commit c18e039; with a later fix (rolling goals) in `experiments/scratch/gate_goals/selfplay_turn_gates.patch` on
  `jaeger-home`.
- **Town13 is driven with the goals' lanes corrected, turn gates of 2 m, and without parked vehicles that the ego cannot be at within 3 s**
  (2026-12-14, to the results of the first versions: "Ok make it the default and try to see if you can improve it with your careful version.
  But make sure you use principled solutions /heuristic not benchmark specific hacks."; earlier that day, on the third: "how do you
  identify parked cars? This is a policy specific eval hack you should note that down for future documentation"). So a goal's lane is
  changed only where it is none of the route's, and a parked vehicle is known by how it stands and left out by the ego's reach, not by
  CARLA's label and a distance. The third stays documented as an adjustment to today's policies, with what follows for scores that have it:
  `eval/README.md`, "Goal lanes and turn gates" and "Parked vehicles out of the ego's reach are not sent". Confirmed on 2026-12-15, to the
  results of four models (route completion +14.4 +- 4.0 points, NDS +4.7 +- 1.4, the DS unchanged; the goals' lanes neither better nor worse):
  "ok so the new setting is clearly better on Town 13. Make it the default on that benchmark if that is not yet the case". It was; longest6,
  where the three change nothing, drives without them as before.
- **In the co-simulations the told lateral limit is the car's on the road** (2026-12-14, to a reviewer's note on the limit: "Do you
  agree that this is a bug we should fix?", then, to the answer that one line of it was wrong and how seldom that acted: "ok fix
  it"). Each shadow env knows how its simulator's car understeers behind the commands (`src/cosim/README.md`, "What a run with the
  car's options is told") and allows no more than that takes; before, it allowed what training's most understeering car would need.
  There is no option for the old limit. Which evaluations are from before, and what it does to a score: `docs/evaluation.md`
  section 8.3.
- **The longest6 v2 job asks for what it uses** (2026-12-09, after the Town13 try-outs had shown 0 MiB on the GPUs
  and the user had seen a pending longest6 v2 job wait for 8 of them: "I see that longest6 v2 eval still requests 8
  GPUs why is that?"; to the measurement without a GPU: "ok so update the longest6 eval script for future runs so
  that it only requests the ressources that it effectively uses", "*longest6 v2"). As a job of its own it asks for 128
  CPUs and 160 GB, no GPU and not the whole node (section 8.1; `eval/README.md`, "On the cluster"). The other
  evaluations' requests are as they were: the word was for longest6 v2.
- **The Town13 validation job asks for what it uses** (2026-12-11, on its two jobs of `k_0161_1000`, 15010 and
  15012, that waited for whole 8-GPU nodes: "I don't see why the town 13 runs need GPUs should run faster on CPU only
  or", then "So update it for future training runs to only request the ressources they need"). As a job of its own
  it asks for 160 CPUs and 480 GB for 4 hours, no GPU and not the whole node, and drives one route run per 12 GB of
  the job's memory, at most 64 (`eval/README.md`, "CARLA Town13 validation"). Jobs queued before keep their request.
- **AlpaSim is the fork's branch `damiano/e2e-corridor-fix`** (2026-12-04, commit b04a6ad, in `~/alpasim` here and
  on the cluster): "I switched alpasim folders to damiano/e2e-corridor-fix here and on the cluster". Before it was
  commit b52dbf2 of `damiano/direct-actions`. The branch decides AlpaSim's corridor verdict otherwise (section 8.3)
  and lacks b52dbf2's port test, which the AlpaSim job does itself since (`eval/README.md`). The older runs are not
  evaluated again and wandb keeps their b52dbf2 scores (asked whether to re-score section 1.2's column and move
  wandb's numbers: "Lets do neither.").
- **The released weights are evaluated in AlpaSim the way their own evaluation was** (2026-12-04), to compare
  numbers with it: "It's all the 441 evaluation scenes as defined in:
  https://github.com/NVlabs/alpasim/tree/e2e_challenge/e2e_challenge/local_evaluation Damiano also changed the eval
  scenes and I want to match him." and "I want to use the same eval settings as him for now also"; asked whether to
  port that evaluation's teacher for it: "Yes". That is the AlpaSim job's `PROTOCOL=441` (`eval/README.md`,
  "AlpaSim's two protocols"; section 8.3). This file's reading of "for now" was that the evaluation suite's AlpaSim
  job and the wandb number stay protocol 405 until the user says otherwise; they did on 2026-12-15 (next entry).
- **AlpaSim's protocol 441 is the default** (2026-12-15). A colleague had found that protocol 405's goals, where the
  logged drive was every 5 s, tell the policy more than the AlpaSim challenge allows. The user asked "so our protocol 441
  is not the default?", was told it was not, and answered the question whether to make it so: "Make it the default now".
  Since then the evaluation suite, a training's own evaluations and wandb's `final_eval/alpasim_score` and
  `final_eval/alpasim_km_per_at_fault_incident` are protocol 441's with the corrected steering (result folder
  `alpasim_p441_corrected_<date>_<job>`, which the summary's `final_eval/alpasim_score_source` names); before, they were
  protocol 405's (`alpasim_corrected_*`), and the two do not compare (section 8.3). This file's reading of what the words
  left open: the corrected steering stays on in our evaluations (the entry of 2026-12-08), wandb keeps its two keys, as
  when the corridor verdict changed (above), and the runs evaluated before keep their protocol-405 numbers until they
  are evaluated again, which is the user's call (section 12).
- **AlpaSim's protocol 405 is removed** (2026-12-15, after queueing protocol 441 for `k_0163_1000`, `k_0170_2000` and
  `k_0171_2000`): "Afterward remove the old 405 setting we don't need it anymore". The evaluation job refuses
  `PROTOCOL=405` and the two settings that made it, `SCENE_CHECKS` and `GOAL_MODE`, and the protocol's scene list is
  gone (`eval/README.md`, "AlpaSim's protocol"). Asked then whether `spc_alpasim`'s goal modes of that protocol's teacher
  (alpasim-training `3b8a0b0`), which no job selected any more, should go too, with the tests and goldens that
  reproduced it bit for bit: "yes". They went the same day (`src/cosim/README.md`, "The teacher before it, removed").
- **CaRL's wrong-way and overspeed shares over a fixed 30 m** (2026-11-30), of two proposals (the other: GigaFlow's
  additive overspeed and lane-alignment terms in their place): "Keep CaRL's multiplicative form but count wrong-way and
  overspeed metres against a fixed 30 m instead of the ride's length ... Implement this." (`env.carl_share_length_m`,
  sim/README.md "CaRL reward mode").
- **The defaults are the best configuration** (2026-12-01; section 4.3). First "Yes make the best config you found the
  default" (Muon's momentum 0.98), then "No we do not need to keep training a reference model. Our initial goal was
  to reproduce opengigaflow but now that we have it we want to improve it. Make the best config the default. Also you
  can remove the old option (AdamW I guess)." So the defaults are run `k_0109_3000`'s settings (the second design
  with bf16 heads and one shared network, native FP8, Muon at step 0.4, momentum 0.98 and weight decay 0.01), the
  setting `extensions.optimizer` is gone, and the reference's design is the seven settings of section 4.3.
- **The defaults train 300 B samples** (2026-12-04, after the 300 B run's evaluations, section 1.6): "k_0117_3000
  Make the config of this run the default (using 300 B samples)". The run's other settings were the defaults
  already, so the change is `train.total_timesteps` from 1 T to 300 B (section 4.3). The default `train.seed` stays
  42: a run names its own (section 2.4).
- **nuPlan's copies go into the job's memory** (2026-12-04). Asked first whether they went to the node's scratch
  ("for memory disk you are using the 1TB temporary storage in scratch?", "the nodes have: Scratch storage: 1 TB
  local SSD per node as /tmp"), then, with both measured (section 8.1: 3 to 5 s against 20 s to copy, the same
  simulation time, 89 GB of memory against none): "if ram is faster and fits use the ram as default". So the kesai
  script's `STAGE_DIR` is `/dev/shm`, and `/tmp` is for a job with less memory.
- **Self-play evaluates 20,000 scenarios** (2026-12-04): "80,000 scenarios reduce this to 20.000 scenarios. So a 4x
  reduction in eval time." (`src/eval/benchmark.yaml`; what it costs in resolution: section 8.3).
- **Log-replay training is an option** (2026-12-04; off by default until 2026-12-07, when run `k_0127_1000`'s settings
  became the defaults, below; `docs/history/log_replay.md` has the plan and its state). Asked for: joint training on self-play and on
  logged scenarios in which only the ego is the policy's and every other agent replays its log (nuPlan's train split,
  and NuRec's train scenes that the AlpaSim evaluation does not use), "this should be an optional feature that I can
  turn on with a config flag", without the reference's resampling of whole environments (`resample_frequency`) and with
  an eye on the caches. Decided on the plan:
  - 300 B self-play samples as before plus 75 B replay samples (an 80/20 mix): "Sounds good". A full run of 2 h
    45 min to 3 h 10 min (an estimate) instead of 2 h 13 min "is acceptable".
  - Maps stay loaded for the whole run ("ok for nuPLan"), and every reset takes a new scenario from the whole set:
    "I want the maximum possible log replay data diversity."
  - Inside the replay share 90 % nuPlan and 10 % NuRec; one step is 0.3 s, every third frame of the 10 Hz logs.
  - A collision the ego did not cause: whether it ends the episode without a penalty is a setting, so both can be
    trained ("Hm not obvious. We also want the agent to avoid collisions from unreactive agents that i could have
    avoided. Can you make this a flag to ablate?").
  - First comparison: one run with seed 3000 against `k_0117_3000`, a second seed only if the gain in nuPlan
    non-reactive is small.
  - nuPlan's converted scenarios live under `/cephfs/data/nuplan` ("I would rather have nuPlan logs in the
    /cephfs/data/nuplan folder somewhere"); what this repository packs from them stays in the project folder.
- **No watchdog for a run that stops logging** (2026-12-02, to the proposal of a watch in
  `tools/cluster_train.sbatch` that ends a job when no epoch arrives, made after job 12344 had hung for 17 hours,
  section 6.12): "no watchdog needed we want code that has no bugs". Nothing of the kind is built or proposed again.
  This file's reading of it: a hang is answered by finding and removing its cause and by tests and checks that would
  have caught it, not by a guard around the trainer.
- **A full run evaluates itself in its training job** (2026-12-06): "also in the future can you start evals alls on
  the same job as the train sequentially then they dont need to requeue". The evaluations of `submit_run_evals.sh`
  run one after the other in the training's allocation once the run has finished (`EVALUATE=1` of
  `tools/cluster_train.sbatch`, section 2), in place of jobs of their own that wait for 8-GPU nodes after the
  training (those of `k_0124_1000` waited more than a day). The decision of 2026-11-23 (side by side in `dev`) stays
  for a run that has ended without them.
- **AlpaSim's corrected steering is off by default and on in our evaluations** (2026-12-08): "Off by default but on in our evals",
  "The alpasim score in our evals should include it"; earlier that day "keep this an option. i want to investigste solutions
  later that dont assume knowledge of the vehicle model". So the driver and the generic job keep `CORRECT_COMMANDS` 0, our site
  script (`eval/scripts/kesai/7_eval_alpasim.sh`) sets 1 for protocol 405 (since 2026-12-15 for 441, the only one), and a run's
  AlpaSim number on wandb is an `alpasim_corrected_*`'s (since 2026-12-15 an `alpasim_p441_corrected_*`'s: the entry on
  protocol 441 above). The runs before it have the number without the correction there, 0.016 and 0.019 lower in the two
  runs that have both (`k_0129_1000`, `k_0146_1000`).
- **An evaluation job reports the folder it wrote, and a run's CARLA number on wandb is the whole benchmark's** (2026-12-14, "Ok
  fix it", to the finding that the report took the result folder whose name sorted last and that a one-seed run passed its check,
  and to the fix proposed): a report by hand lists results with different settings and asks for one; a CARLA job with other seeds
  or repetitions, without the scenarios or with some of the routes cannot report, one with other `COSIM_*` settings can when it is
  submitted to (`eval/README.md`, "Results on wandb"). longest6 v1's folder names say what its policy is told of the car, but its
  defaults stay the server's: the car's limits, the goal radius and the stop lines of Town13 and longest6 v2 are not v1's.
- **Every collision of the replay ego counts** (2026-12-08): hits from behind are no longer excused, "Yes since it gave no benefit.
  Couting all collisions seems intuitively better to me."
- **Parking goals in place of the stop at every last goal** (2026-12-08): "Make an option where the policy gets some sort of flag
  with the last goal. If the flag is true to policy needs to slow down to 0 m/s to get the goal (instead of the 3 we currently
  use) and if not any speed collects the goal. We can then randomize that in maybe 10% of goals the car has to park? ... Tell me
  if you disagree." Built as `env.parking_goal_share` (`sim/README.md`, "Parking goals"; off by default until a run has shown what
  it does). In log replay, whose recorded cars do not react, the share is 0 (the agent's proposal; user: "0% is ok I
  think"; `extensions.log_replay_parking_goal_share`).
- **No cap on the critic's value at a log's end** (2026-12-08): "I don't think your cap is a good idea thats a hack that will bite us down
  the line." Superseded: an option since 2026-12-09, the default since 2026-12-14 ("A truncation pays at most a value of 30 by default").
- **What follows a replay episode** (2026-12-08): "Ok try your idea." (another scene follows: `extensions.log_replay_end_value`,
  off by default), and, as a second idea to explore, finite episodes: "Couldn't we just generally terminate instead of truncate when
  either the time limit is exceeded or the final goal is reached. As in the total amount of reward that could be obtained is always
  limited regardless of discount factor?", for self-play as well ("Why can't we have finite episodes for both?"), with the remaining
  time as an input of the critic alone ("as is done in CaRL"; built as `env.critic_time_left`, off by default). `docs/history/highway_130.md`, "What a
  log's end is worth".
- **Options removed** (2026-12-08): "Ok remove those then" (`extensions.light_traffic_maps`, `_max_agents` and `_penalty_scale`,
  `overspeed_reward_scale`, `crashed_agent_seconds`, `goal_reward_spread`, `env.obs_merge_max_deviation_m`,
  `log_replay_at_fault_collisions_only`), "Yes since it gave no benefit" (`log_replay_excuse_hits_from_behind`), "The experiment showed
  this didn't help right? Then remove it" (`log_replay_next_scenario_at_route_end`), "Ok do it" (`adv_filter_quantile`,
  `env.comfort_max_brake_mps2` and `_lateral_mps2`; their code is in commit 026f38b). The runs that name them still load
  (`REMOVED_SETTINGS`, `src/config/trainer_config.cpp`). The code they trained with: the two patches against commit 63fe7ce in the
  dev PC's `experiments/scratch/removed_options/`, and the cluster's `experiments/scratch/trees/rear_hits`.
- **`k_0153_1000` is a failure, and the options of that work are removed** (2026-12-09): "so 153 was a failure. Explain to me
  briefly again what it changed and then remove the code that is not needed anymore afterward I will commit". Removed, as the
  agent read "not needed anymore" (built for the question what a replay log's end is worth, and no run was better for it):
  `extensions.log_replay_end_value` (with the metric `log_replay/start_value` and the state's `replay_start_value`),
  `env.critic_time_left`, `env.time_limit_terminal` and `extensions.log_replay_route_ends_with_log`. None of them was ever in
  a commit. A training that names one is refused; `k_0153_1000`'s file, which holds all four, still loads (`REMOVED_SETTINGS`).
  Kept: parking goals (`env.parking_goal_share`, off by default, in the commits since 2026-12-08; with them `k_0150_1000` held
  121 km/h on NuRec's highways, and its critic ran away at the logs' ends; whether they go too is the user's to say), the
  default `extensions.log_replay_top_speed_covers_log=true` (`k_0151_1000`'s), and the rule that
  `train.use_value_bootstrapping=false` needs `extensions.log_replay_truncate_at_route_end=false` with log replay. The code
  that went: the dev PC's `experiments/scratch/removed_options/working_tree_2026-12-09_against_dfd55f4.patch` (the whole
  working tree before the removal as one patch against commit dfd55f4), the cluster's built tree
  `experiments/scratch/trees/finite` with `experiments/scratch/finite_run/tree.patch`, and `k_0153_1000`'s own `programs/`.
- **The full run with parking goals and a log's end that is a terminal is to be made** (2026-12-08, late evening, after the
  analysis of `k_0151_1000`'s AlpaSim problems): "Since there are idle gpus just do the full run with both you mentioned", and
  "also I can't commit right now so you need to copy the code onto the cluster yourself to do a run". So the hold of the next
  decision is lifted for this one run, `k_0153_1000` (section 9.2 has its settings and how the code gets there; section 12
  what is running).
- **A fault of our own harness gets fixed; NuRec's data is out of scope, py123d and 123Drive are ours** (2026-12-08, late
  evening): "If its a bug that is caused by our harness fix it", and on where a map error may be fixed: "if the problem is neurec
  that is outside of scope. if it is py123d or 123drive that is something we can fix as that is our software and other approaches
  evaluating alpasim do not depend on it." The case asked about, scene `0fd06bc3`'s lanes against the traffic, is NuRec's data
  (`docs/history/highway_130.md`, "`0fd06bc3`: the scene's map, not the goal builder"), so nothing was changed.
- **The converter is 123Drive (`github.com/vcharraut/123Drive`), its development branch `3_bernhard_dev`; py123d_flow
  is not its successor** (2026-12-11): "note in the repo documentation that this is the current dev branch. I think I
  incorrctly changed it to 123d_flow some time". `3_bernhard_dev` (`2357d66`) is 123Drive's `main` after PR #7
  (`ce35566`: the stop-line stage of `0_bernhard_dev` and its data for the eight training towns) plus
  `2_bernhard_dev`'s two Town13 commits (`maps/README.md`, "Town13"). Where the history names py123d_flow as
  123Drive's new name (`docs/history/town13_val.md`, 2026-12-09) it is superseded; the log-replay data of 2026-12-04
  was converted with the cluster's checkout `/cephfs/home/bjaeger/py123d_flow` (`docs/history/log_replay.md`).
- **The next-scene end value is dropped, and the route-end ideas wait until their benefit can be measured** (2026-12-08, evening):
  "yeah lets drop the next scene idea. [...] I think the whole thing came up because we tried to make the policy be able to drive
  at high speeds. But since 151 seems to have high Alpasim score maybe it is already able to drive at high speeds. I think I first
  need to be able to understand the remaining Alpasim problems of that model. [...] The stop at the last goal idea is still
  interesting to me but it needs some care and I would prefer the finite episode idea if possible. But doing so would not lead to
  a measureable performance improvement we can also put the idea on hold until we can measure its benefits later." So
  `extensions.log_replay_end_value=next_scene` is not pursued and `k_0152_1000` is not run (section 9.2; the option's code
  went on 2026-12-09, the decision "`k_0153_1000` is a failure" above). Parking goals and finite episodes are
  on hold, finite episodes preferred. The analysis asked for is in `docs/history/highway_130.md` ("What is left of `k_0151_1000`'s AlpaSim
  problems"); it answers the premise (the run does not hold 130 km/h, AlpaSim's score cannot show it) and names the measure with
  which a benefit would show.
- **A reward for being where the human is in log replay, as an ablation behind a config flag** (2026-12-09): "we will have a
  new reward only in the log replay scenes where the policy gets rewarded for being close to the human position during log
  replay. The policy of course is not told where the human is so it needs to figure this out from the traffic situation. The
  reward should be relatively small for example like the velocity bonus [...] It is only meant to regularize such that
  everything else equal the policy will prefer human like actions." A reward per second, within about 2 m, rising towards
  the human's centre, perhaps over the four corner points for the orientation; for the value head alone a flag that the
  episode is a replay episode, and perhaps the human's relative pose ("might help it predict the return but might also be a
  shortcut for the value function to predict higher returns when closer to the human vehicle which is another pull for the
  policy"). Built as `env.human_pose_reward` (section 4.2), off by default. "Do some local experiments to see what exact
  implementation details you would recommend. Then report back and I will review your report. Afterwards I will give the go
  ahead to start a full scale run". While the tests ran (the same day): "Once you are confident you found a decent config you
  can copy the code onto the cluster and start a full training run already I will review later and we can revise if
  necessary", so the run `k_0154_1000` was started with the agent's choice (`docs/history/human_pose_reward.md`, "A reward for being where the human
  is"; section 9.2) and the choice is the user's to revise.
- **A bound on the value a truncation pays, as an option, and `k_0154_1000` again with it** (2026-12-09, after that
  run's dip, `docs/history/human_pose_reward.md`). Asked which bound the agent would choose (it had named a bound, a
  filter threshold that one row cannot set and finite episodes as the remedies), the agent said 30, and the user: "ok
  add that as a configurable value and option. Turn it on and rerun 154 with that option. We need to be careful as
  that number would need to be changed potentially as we change the reward in the future so note down this warning".
  Built as `extensions.truncation_value_max` (section 4.2, which has the warning; it is also at the setting, at the
  env section's rewards in `sim/sim_env_config.h`, and in the line a run prints). The agent read "turn it on" as on
  in the run and left the default null, as every option before its run's result; the run is `k_0155_1000` (section
  9.2). Making 30 the default was left to the user's word after that run; it came on 2026-12-14 (above).
- **The strength of the human-pose reward is studied in three full runs** (2026-12-09): "I would like to train a couple
  of ablations where we systematically increase the strength of the human reward (to the point where its reasonable)
  to study the effect. Can you queue three runs maybe at 10x, 100x and 1000x (if 1000x does not eceed the goal rewards
  too much). Also make sure the clipping from 155 causes no problems. At what strenght would the human reward exceed
  the goal rewards significanlty?" The agent's answers, the user's to revise: the reward equals a replay episode's goal
  reward at 8 times today's 0.01 and is 12 to 45 times it at 100 times, 120 to 450 times at 1000; a probe of 300
  epochs found 10 times harmless, 30 times to cost self-play 13 % of its return, 100 times 63 %, and 1000 times to stop
  self-play. So the runs are 0.1, 0.3 and 1.0 per second (`k_0156_1000`, `k_0157_1000`, `k_0158_1000`; section 9.2):
  1000 times fails the condition, 30 times takes its place, and 100 times runs last although it is past what the
  probe finds reasonable, because the user named it. The bound of `k_0155_1000` stays 30 in all three: raised with the
  reward it did harm in the probe (section 4.2). `docs/history/human_pose_reward.md`, the item on the strength.
  With the first two running (the same evening): "It seems 157 is not learning well in terms of return. if that was
  30x maybe we need to tune more around 10x and cancel the 100x run." `k_0157_1000` is the run at 30 times, so
  `k_0158_1000` was cancelled before it started. Which strengths come next is open: the agent proposed 0.03 and 0.05,
  below 10 times, because the share is nearly as high at 10 times as at 30 (0.47, 0.50) and self-play pays already
  there (the history's last item).
  - **Two more at 5 and 15 times** (user, 2026-12-10: "ok now submit 2 more runs to tune around the 10x model which seems to
    learn fine and then we finish and wait for results tomorrow. Maybe 5x and 15x?"): `k_0159_1000` (0.05, job 14790) and
    `k_0160_1000` (0.15, job 14793), bound 30, tree `truncation_bound`, evaluations as for `k_0156_1000`.
- **The human-pose reward stays in the code, off; 0.05 is the strength to come back to** (2026-12-10, to the report
  that it helps in no evaluation and costs from 0.05 on, and that `k_0159_1000` at 0.05 is the one strength that
  makes the driving more human-like without losing self-play and CARLA): "Lets keep 0.05 and revisit this later when
  we have more data and benchmarks that can measure the improvements. (so keep the feature but turn it off. 151
  should remain the default)". So `env.human_pose_reward` keeps its default 0 and is not removed, although its runs
  showed no benefit (unlike the options of "Options removed" above); the defaults stay `k_0151_1000`'s
  configuration. The agent's reading: `extensions.truncation_value_max` stays null by default as well (30 since 2026-12-14), and the
  configuration to come back to is `k_0159_1000`'s, `env.human_pose_reward=0.05
  extensions.truncation_value_max=30` (section 4.2). Do not propose further strengths or variants of the reward
  before there is more replay data or a benchmark that scores closeness to the human.
- **One return over self-play and replay is logged** (user, 2026-12-09: "We need one plot with the total return, even
  though we can have each one seperate as well"): `total/episode_return`, the mean over the episodes of both kinds;
  `environment/episode_return` and `log_replay/episode_return` stay (`src/ppo/README.md`, "Log replay", its metrics).
- **wandb shows all samples** (2026-12-09, asked why a log-replay run of 300 B shows 300 B): "Clearly wandb should show
  all samples. Fix it", "and log replay samples should also be included in SPS". So a log line's `step` and `SPS` count
  the replay rows with self-play's (section 4.2). The agent first left `train.total_timesteps` counting self-play steps
  (commit 9507a32: a default run ended at step 375 B of a budget of 300 B); the user, the same day: "Can't we rather put
  total timesteps to 375B?", "so 375B => ~ 300B self-play and 75B replay, doesn't need to be exact but roughly", "so that
  the config trains the roughly same model as 151". So the budget counts every row too and its default is 375 B (section
  4.3, "The sample budget"): with the default log replay 300 B self-play and 75 B replay steps, the epochs and schedules
  of `k_0151_1000`. Runs from before that day stay on the server as they are (their x axis ends at 300 B, their `SPS` is
  self-play's): nothing there is rewritten.
- **The defaults are run `k_0151_1000`'s settings** (2026-12-08, after that run's evaluations, section 1.2): "So the results seem
  strong enough for k_0151_1000 to become the new default?" The agent answered yes and changed the one default that makes them
  so, `extensions.log_replay_top_speed_covers_log=true` (section 4.3; a finished run's file without the key still reads as
  false). Told with it: `k_0148_1000`, which also excused hits from behind, is 0.029 +- 0.012 better on AlpaSim and 0.016 to 0.020
  worse on nuPlan; every collision stays counted (the decision above).
- **The defaults were run `k_0129_1000`'s settings** (2026-12-07, after that run's evaluations, section 1.2): "k_0129_1000
  seems superior to 128 so it can become the new default." So a training with the defaults replays 90 % nuPlan and 10 %
  NuRec, skips starts off the road and truncates at the route's end. It replaces the next decision of the same day.
- **The defaults were run `k_0127_1000`'s settings** (2026-12-07, after that run's evaluations, section 1.2): "ok make
  k_0127_1000 the new default values." So a training with the defaults runs log replay of the nuPlan train split beside
  self-play, with replay goals 35 to 350 m apart and red lights counted by lane (section 4.3, "The training data"; its
  design and budget were the defaults already). The default `train.seed` stays 42, the GPU count is the job's, and the
  evaluations keep the reference's red-light check.
