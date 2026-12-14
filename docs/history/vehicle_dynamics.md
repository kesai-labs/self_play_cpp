# The vehicle model: ours, nuPlan's, AlpaSim's, and a proposal

A log (`docs/history/README.md`). Written on 2026-12-13 for the user's question: "I want to look at the dynamics model
being used in OpenGigaflow. I think it is a very naive one and we could use one that has more accuracy and domain
randomization. I think some prior attempt has been done that tries to use a dynamic bicycle model in PufferDrive. [...]
Also I want to understand what dynamics models nuPlan and Alpasim use and how they differ from ours. Also I want to
understand what we currently domain randomize in the bicycle model and what not." The report is the user's Claude doc
"Vehicle dynamics: our model, nuPlan and AlpaSim" (https://claude.ai/artifact/K2wLFdk9iiKPpM1JCYsTM6). This file keeps
its measurements and where they came from, then what was built from its plan and the runs ("The five runs", below).

Scripts on `jaeger-home`: `experiments/scratch/vehicle_dynamics/` (its `README.md` has the commands; 10 s on one core).

- **The models compared are the originals' arithmetic.** Numpy copies against the code itself: AlpaSim's `VehicleModel`
  (b52dbf2) equal to 1.4e-14 in every state over 800 random steps, nuPlan's `KinematicBicycleModel` (devkit e924167) to
  2.1e-14, our `move_dynamics` (a0e8d4b) to 0.1 mm forwards. AlpaSim's class, fed the commands of the four traces in
  `tests/golden/alpasim_route`, ends 0.01 to 0.46 m from the recorded drives after 53 to 391 m.
- **What differs.** Ours turns about the box centre, has no lag and no understeer. nuPlan turns about the rear axle
  (1.461 m behind the centre) with low passes of 0.2 s (acceleration) and 0.05 s (steering), stepped by Euler, so a
  command moves the car one step of 0.1 s later. AlpaSim has linear tyres and lags of 0.1 s; its understeer is K =
  0.00348 rad per m/s² (1.96 degrees per g), so it turns 0.891, 0.672 and 0.476 of ours at 10, 20 and 30 m/s. CARLA's
  steering gains in `src/cosim/cosim_pedals.cpp` are worth 1.04, 0.56 and 0.40 degrees per g at these speeds
  (`mkz_2020`).
- **The same commands into our car and AlpaSim's**, distance of the box centres after 3 s, 95th percentile, the parts
  added one after the other (the recorded commands from 540 starting points; human turns: 6,073 windows of nuPlan mini):

  | | ours | + rear axle | + understeer | + both lags |
  |---|---|---|---|---|
  | recorded, 1 to 7 m/s | 1.18 m | 0.45 | 0.42 | 0.25 |
  | recorded, 18 to 38 m/s | 1.31 m | 1.41 | 0.40 | 0.10 |
  | human turns, 1 to 5 m/s | 1.26 m | 0.61 | 0.62 | 0.30 |
  | human turns, 5 to 10 m/s | 0.85 m | 0.95 | 0.65 | 0.21 |
  | human turns, 10 to 16 m/s | 0.39 m | 0.61 | 0.55 | 0.14 |

  The rear axle alone makes it worse above 5 m/s: there the two errors partly cancel. With commands held for 0.3 s and
  one 0.3 s step of the extended model (lags solved exactly): 0.26 m in town and 0.10 m on the highway, ours 1.10 and
  1.20 m. Open loop: a policy corrects what it sees.
- **nuPlan's plant, the same human turns,** with our planner's inverted filters: 1.19 m, with the rear axle 0.50 m.
- **A tight turn by geometry.** Box centre on a 6 m radius, nuPlan's car (5.18 x 2.30 m): the rear-axle car points 14
  degrees further out, passes 0.18 m further inside and reaches 0.46 m further outside: 3.39 m of road against 2.75 m.
- **The real car.** nuPlan mini's 64 logs (7.2 h at 100 Hz, smoothed over 0.5 s): the point without sideways speed is
  -0.07 to +0.10 m from the rear axle below 10 m/s; above, too few turns to tell. Sideways acceleration while moving:
  99.9 % below 2.8 m/s², none above 4. Tyre slip at the rear axle cannot be separated from the noise at these speeds.
- **Cost per car and step of 0.3 s** (one idle core, 9950X): `move_dynamics` 35 ns, the three additions 24 ns more,
  AlpaSim's dynamic bicycle at its 10 ms steps 430 ns. A whole agent step is 2.2 µs (`docs/speed.md` section 6.1).
- **What PufferDrive has.** On the training car: PR 478 (Victor Bares, branch `vb/slip_angle`, opened 2026-06-04, merged
  06-17 as e7c228f1) put the slip angle into `move_dynamics`, so that the car turned about its rear axle (0.5 x wheelbase
  behind the centre), and narrowed the widest training car from 3.0 to 2.7 m to keep the off-road rates of models without
  it. PR 499 (c00b4c8c, 06-29) took it out, no reason given. The model stayed kinematic. Branch `SHIFT` has the same as
  `env.jerk_rear_axle_slip` (aa21a3b4): tracking of 303 nuPlan logs 12.3 to 5.1 cm (95th percentile), one self-play run
  of 100 B with it and none without. PR 419 (2026-05, never merged, branch `gsp_v0`, e0ace3f7) caps acceleration,
  steering and yaw acceleration of the delta action model; PR 561 (e724ca62, 2026-08-07, never merged) adds noise to
  jerk, speed and heading. With tyres: only the skid mode of the steering-wheel demo (branch `aditya/wheel_demo`,
  c78c1b57, `GRIP_MODE_SKID`), for the human's car alone.
  The fork casko97/PufferDrive (branch `domain-randomization`, 2026-11-09, `domain_randomization.md`) draws one of five
  vehicle classes per episode, each with its wheelbase and rear overhang, and integrates the jerk model at the rear axle:
  that lies 0.30 to 0.34 of the length behind the centre (small car 0.318, large car 0.308, van 0.318, truck 0.339, bus
  0.30), where nuPlan's and NuRec's egos have 0.28 and CARLA's `mkz_2020` 0.26.
  *How it was searched* (the first answer named only the wheel demo; user: "I meant an ealier attempts from maybe 6 months
  ago. There might be an unmerged pull request or so"): the whole local history without regard to case (cornering,
  stiffness, inertia, friction, understeer, ...), and on GitHub all 172 pull requests of Emerge-Lab/PufferDrive that were
  never merged (August 2025 to November 2026): the code of 167, the titles and commits of the five that are too large to
  download. No other tyre model, and PR 478 is the one change of the bicycle from June 2026. Of 23 forks the names of
  the first 20 branches each: only casko97's has its own work on the vehicle.
- **Randomized today:** C_throttle, C_steer, C_acc, C_vel, the box and, as an option, the braking limit, all shown to the
  policy; hidden only the pose noise. Never varied: turning point, understeer, lag, delay, grip, engine power, the
  lateral limit and the steering limits. Every co-simulation shows the policy its own commanded steering and
  acceleration, not the plant's.
- **Follow-up questions** (user, 2026-12-13, after reading the report: is 0.6 x length realistic, which evaluations have
  lag, what does the car turn around, should the steering and lateral limits be drawn and told, what does a tyre model
  really cost, and "CARLA leaderboard has a control loss scenario and sometimes requires evasive maneuvers no?").
  - *Wheelbase over length:* nuPlan 0.597, AlpaSim 0.547 to 0.608 (2.85 m for every ego), a real Lincoln MKZ 0.58. In
    `move_dynamics` the wheelbase only sets the tightest turn: the action is a lateral acceleration.
  - *CARLA's steering lag,* not known before: commanded steer against the real yaw rate in job 15125 (`k_0162_1000`,
    Town13, 12.3 h; `carla_steering_lag.py`): 0.05 s at 3 to 6 m/s, 0.1 s at 6 to 10, 0.15 to 0.25 s above. The fit is
    shallow (residual 0.029 against 0.032 rad/s without a lag). The pedal map's gain is right (0.96 to 1.02).
  - *The steering limit binds on Town13* (`limits_used.py`, `limit_at_end.py`, the same job): 10.2 % of the ticks in turns
    tighter than 12.5 m, 46 of 60 runs touch it, 8 of 42 failed runs were at it in their last 10 s, none of the 18
    completed ones, 1.8 % of any other 10 s. Our limit is a 4.8 m radius for CARLA's car, which can do 2.7 m; AlpaSim
    allows 3.6 m, nuPlan 1.8 m, a real Pacifica does about 4.3 m. Not shown: that a tighter limit would save those runs.
  - *The lateral cap does not bind:* 0.014 % of the moving ticks ask for more than 3.9 m/s², 99.9 % for at most 3.0.
    A dodge of 2 m takes 1.32 s with today's jerk of 4 m/s³, 1.30 s with a cap of 8 alone, 1.00 s with a jerk of 15
    alone, 0.82 s with both.
  - *ControlLoss* (CaRL's scenario_runner, `control_loss.py` and `AddNoiseToRouteEgo`): within 2 m of each of three dirt
    patches it adds +-0.055 (deviation 0.015) to our steer and +-0.03 to our throttle, every tick. That is 0.021 1/m or 3.4
    degrees of steering and up to 4.4 degrees of heading a patch. The friction is not touched.
  - *Tyre models* (`tyre_need.py`, `cost2.c`): against a car with Pacejka tyres and load transfer, a turn at 12 m/s and 4
    m/s² is off after 3 s by 0.21 m with AlpaSim's linear tyres, 0.51 m with the three additions and 0.40 m with a grip
    limit on them; at half the grip 1.06, 1.36 and 0.13 m. Written for 16 cars at a time (30 steps of 10 ms) linear tyres
    cost 17 ns and full tyres 51 ns per car and step, not the 430 ns of AlpaSim's integration written car by car: the
    report's argument from cost was wrong. A rollout is about half of an epoch (2.4 of 4.6 to 4.8 s in these runs).
  - *Test-time signals:* real yaw rate and acceleration come with every tick from nuPlan and CARLA; AlpaSim sends both
    (`submit_trajectory`'s dynamic states), our driver reads the yaw rate only.
- **The proposal, which the user took** (changed after those questions; "The five runs" below has what became of it): how a car answers is drawn and hidden, what it can do is drawn
  and told. (1) A training car that turns about its rear axle, 0.25 to 0.34 of the length behind the centre, evaluated with
  AlpaSim's correction as today. PR 478 was the same change: ask its authors why it went. (2) The largest steering angle,
  0.5 to 0.85 rad, told like the braking limit. (3) Understeer (0 to 0.006 rad per m/s²), lags (0 to 0.3 s each) and a rare
  steering offset (up to 4 degrees for half a second), hidden, with the real yaw rate and acceleration as two new inputs:
  it works if AlpaSim's score without the correction reaches the score with it. (4) Later a faster lateral jerk together
  with a higher lateral limit, then a grip limit. Against (3): arXiv 2504.02420 (a racing policy without memory turns
  cautious when every parameter is drawn widely) and arXiv 1911.12905 (randomized steering response and latency drove
  worse on a real car).

## The five runs

User, 2026-12-13, to the report's plan: "Ok implement it and execute the plan doing the 4 ablations individually and a 5th one
combining all. There is a lot of free GPUs right now you can queue many runs in parallel. Also I do not see any plan to use a tyre
model in your plan even though it is so cheap. Why?"

- **What was built:** ten keys, all off by default (`sim/README.md`, "The car's options"; `docs/decisions.md` has the readings of
  the plan that are the agent's). Three things came up on the way:
  - *The faster sideways jerk could not be a fifth lateral action:* 4 x 5 = 20 classes, and the bf16 heads' backward kernel and
    the evaluation's action kernel take 16. A wider C_steer (as C_acc's) would have given a car of 15 m/s³ no small steps: one
    action would move it by 4.5 m/s². So four swerves stand behind the reference's 12 classes, which gives 16 logits.
  - *The grip has no hidden draw:* the braking limit (5 to 11 m/s²) is drawn and told already, and is what the tyres give. A
    second, hidden grip below it would have made the told limit wrong.
  - *An understeering car hit the lateral limit too early:* the limit of 4 m/s² was the command's, so at 30 m/s and k = 0.002 the
    car could turn by 1.4 m/s² at most, less than a motorway's curve takes, and the comfort term punished the command. Both are
    the road's now (`lateral_command_limit_mps2`). Found when the finished change was read again, before any run.
  - *The grip circle would have made the evaluations' car worse than the baseline's:* nuPlan, AlpaSim and self-play tell the
    reference's 5 m/s² of braking, and a circle of 5 does not hold the reference's 5 and 4 m/s² at once. In the evaluations its
    radius is 8 m/s² at least (`GRIP_EVAL_MPS2`). A training computes the same with and without it.
- **Not built: a tyre model.** At a step of 0.3 s linear tyres are the understeer, tyres that let go are the grip circle. What is
  left is the build-up of the side force (0.05 to 0.1 s, a third of a step) and the spin, which stability control prevents.
  Written for 16 cars at a time it would cost 17 ns (linear) or 51 ns (full) per car and step of 2.2 µs.
- **The runs:** `k_0162_1000`'s settings and one group each: `k_0164_1000` the rear axle, `k_0165_1000` the steering limit,
  `k_0166_1000` understeer, lags, steering offset and the measured motion, `k_0167_1000` the lateral limit, the swerves and the
  grip circle, `k_0168_1000` all (`docs/training.md` section 4.2 has the values). 7 ranks each as the baseline, also on nodes of 8
  GPUs: another number of ranks is another batch. Scripts, patches and checks on the cluster: `experiments/scratch/car_options/`;
  tree `experiments/scratch/trees/car_options` (the clone's `e83e7bc` with `car_options.patch` and then `car_options_eval.patch`).
- **The checks:** job 15171 on `rtx-01` built the first patch without a warning, trained three epochs of every run's settings and
  of the baseline's side by side (2.8 to 3.0 M steps per second on one GPU for all six), played a short self-play evaluation and
  loaded the CARLA server with every model. Then 107 of the suite's 112 tests passed, one was skipped (`eval_python_tests`: the
  cluster's toolchain has no Python) and four failed, so nothing started behind it: the three recorded replay pages of
  `tests/cosim`, whose template had grown by 800 bytes, and two tolerances of the new test of 16 classes (a mean of 4e-9 in place
  of 0 where jerks to both sides cancel, and an entropy at logits of 512). The second patch renews the records (47 sizes, each 800
  larger), sets the tolerances to float32's and holds the circle of the item above. Job 15194, the runs' gate with it, built
  it and passed the suite (107 tests and the skipped one) without the four slow trainer tests, which had passed in 15171; job
  15195 then passed the whole suite (111 and the skipped one).
- **The jobs.** All five trainings started at 15:56 on 2026-12-13, on `rtx-00` to `rtx-04`, and ran at the baseline's speed (20 to
  23 M steps per second after eight epochs, the baseline's 21.4 M). `k_0165_1000`'s first job, 15176, died on `rtx-03` after 10
  epochs: one of the node's GPUs failed (CUDA error 999 in `cudaStreamSynchronize`), and the node's health check took it out of
  service four minutes later ("gpus=7/8", every GPU to be rebooted). It started again from scratch as job 15200 on `rtx-07`
  (`resubmit.sh`; what the dead start had written is in the run's `dead_start_15176/`). The evaluations wait behind their run:

  | Run | Training, nuPlan, self-play | longest6 v2 | Town13 | AlpaSim | AlpaSim, commands as they are |
  |---|---|---|---|---|---|
  | `k_0164_1000` | 15172 (`dev`) | 15173 | 15174 | 15175 | |
  | `k_0165_1000` | 15200 (`low`) | 15177 | 15178 | 15179 | |
  | `k_0166_1000` | 15180 (`dev`) | 15181 | 15182 | 15183 | 15184 |
  | `k_0167_1000` | 15185 (`low`) | 15186 | 15187 | 15188 | |
  | `k_0168_1000` | 15189 (`dev`) | 15190 | 15191 | 15192 | 15193 |

  CARLA tells every run 7 m/s² of braking, and those that know the limit 0.83 rad of steering and 7 m/s² of cornering.
- **What the baseline has** (`k_0162_1000`): nuPlan 0.9300 reactive and 0.9180 non-reactive, self-play 60 infractions (71,492 km
  each), AlpaSim 0.9629 with the corrected commands, longest6 v2 85.8 % and DS 67.43 (job 15126), Town13 44.0 % and NDS 10.05
  (job 15125). What to look for: the five tight right turns on AlpaSim (`k_0164_1000`), Town13 runs that end in tight turns
  (`k_0165_1000`), AlpaSim without the correction against with it, nuPlan progress and self-play kilometres per infraction as signs
  of a timid policy (`k_0166_1000`).

## What came of the five runs

2026-12-13, 22:05 to 23:30; one seed each. The scripts are on `jaeger-home` in `experiments/scratch/vehicle_dynamics/results/`
(`README.md` there).

- **No group of options raises a benchmark's score by more than two trainings of one recipe differ anyway; the rear axle does
  better on AlpaSim's distance between at-fault incidents (next item)** (0.005 and 0.014 on
  nuPlan, 0.017 on AlpaSim, 3.3 DS on longest6 v2, a factor of 1.4 in self-play's km per infraction; `docs/evaluation.md`
  section 8.3), and all of them together are not the sum of the parts. The score, then the difference from `k_0162_1000` with its
  standard error over the scenarios, scenes or routes (Town13's 20 routes are ten roads, each driven with two sets of scenarios,
  so ten differences):

  | | nuPlan reactive | nuPlan non-reactive | AlpaSim | longest6 v2 DS | Town13 completion | Town13 NDS | self-play: infractions (km each) |
  |---|---|---|---|---|---|---|---|
  | `k_0162_1000` | 0.9300 | 0.9180 | 0.9629 | 67.43 | 43.96 % | 10.05 | 60 (71,492) |
  | `k_0164_1000`, rear axle | 0.9310, +0.001 +- 0.004 | 0.9093, -0.009 +- 0.006 | 0.9564, -0.007 +- 0.011 | 62.98, -4.5 +- 4.1 | 20.00 %, -24.0 +- 8.6 | 6.35, -3.7 +- 2.1 | 55 (79,486) |
  | `k_0165_1000`, steering limit | 0.9337, +0.004 +- 0.004 | 0.9256, +0.008 +- 0.005 | 0.9467, -0.016 +- 0.011 | 73.01, +5.6 +- 3.8 | 32.09 %, -11.9 +- 7.4 | 10.31, +0.3 +- 2.2 | 37 (114,794) |
  | `k_0166_1000`, hidden answer, measured motion | 0.9357, +0.006 +- 0.004 | 0.9288, +0.011 +- 0.006 | 0.9468, -0.016 +- 0.010 | 70.25, +2.8 +- 4.5 | 29.76 %, -14.2 +- 10.2 | 7.07, -3.0 +- 1.6 | 44 (94,321) |
  | `k_0167_1000`, lateral limit, swerves, grip | 0.9391, +0.009 +- 0.004 | 0.9281, +0.010 +- 0.006 | 0.9559, -0.007 +- 0.010 | 66.71, -0.7 +- 4.0 | 27.37 %, -16.6 +- 9.6 | 9.36, -0.7 +- 2.0 | 43 (100,946) |
  | `k_0168_1000`, all | 0.9336, +0.004 +- 0.005 | 0.9174, -0.001 +- 0.007 | 0.9613, -0.002 +- 0.010 | 65.23, -2.2 +- 3.9 | 45.45 %, +1.5 +- 8.3 | 12.19, +2.1 +- 1.7 | 82 (51,201) |

- **The rear axle does what it was built for: AlpaSim drives farther between at-fault incidents, though its score stays.** The
  user, 2026-12-13, to a table without it: "include km/infraction in alpasim which is what we expected to improve". The two runs
  with it had 5 at-fault incidents in 164 km (32.8 km each), the five others of `k_0162_1000` to `k_0168_1000` 31 in 409 km
  (13.2): one-sided p 0.03, or 0.02 with `k_0151`, `k_0155` and `k_0161_1000` among the others. One run alone proves little:
  `k_0155_1000` reached 40.4 km without it. (`alpasim_km.py`; an incident is a scene that touches the road edge or collides.)

  | | km per at-fault incident | at fault: road edge, collision | km per incident of any kind | scenes at 0 for leaving the corridor |
  |---|---|---|---|---|
  | `k_0162_1000` | 11.8 | 6, 1 | 8.2 | 4 |
  | `k_0163_1000`, wrecks that leave | 13.6 | 4, 2 | 10.2 | 16 |
  | `k_0164_1000`, rear axle | 41.0 | 2, 0 | 20.5 | 10 |
  | `k_0165_1000`, steering limit | 16.3 | 2, 3 | 11.7 | 13 |
  | `k_0166_1000`, hidden answer (without the correction) | 9.0 (8.0) | 5, 4 (7, 3) | 6.8 (6.7) | 8 (9) |
  | `k_0167_1000`, lateral limit, swerves, grip | 20.6 | 4, 0 | 8.2 | 10 |
  | `k_0168_1000`, all (without the correction) | 27.4 (13.6) | 1, 2 (4, 2) | 13.7 (10.2) | 10 (11) |

  The five tight right turns all pass (`k_0164_1000` 5 of 5; `k_0168_1000` 4, the fifth left the corridor; `k_0151_1000` 0,
  `k_0162_1000` 3). The score also counts the scenes that leave the corridor, of which the baseline happened to have the fewest, so it
  does not show the gain. Against it: `k_0164_1000` has the weakest Town13 and the lowest non-reactive nuPlan score of the five.
- **The steering limit has the best self-play and the best longest6 v2 of the five, neither beyond the noise**: `k_0162_1000`'s
  own 17 longest6 v2 evaluations, whose settings differ a little, lie between 63.8 and 73.9 DS. Failed Town13 runs end in a turn
  tighter than the reference's 0.55 rad as often as before: 9 of 51 were in one in their last 10 s (8 of 42).
- **The hidden answer makes the car calmer, the clearest effect of all.** nuPlan's comfort rises by 2.4 +- 0.7 points (reactive)
  and 2.6 +- 0.8 (non-reactive), its time to collision by 1.2 +- 0.5 and 3.3 +- 0.8; `k_0168_1000`, the other run with it, gains
  2.5 +- 0.7 and 2.8 +- 0.8 in comfort too, and both break self-play's comfort bounds about a quarter less often. The price is
  progress: -1.6 +- 0.3 points on nuPlan reactive, 3 % less way in self-play.
  *Without our driver's correction* AlpaSim gives it 0.9423 against 0.9468 with it (-0.005 +- 0.005; 8 scenes better, 12 worse).
  In three runs trained on the reference's car the correction was worth 0.016 (`k_0129_1000`), 0.008 (`k_0132_1000`) and 0.019
  (`k_0146_1000`). `k_0168_1000`, the other run with the hidden answer, has 0.9516 against 0.9613 (job 15245, 2026-12-14: -0.010 +-
  0.006; 4 scenes better, 12 worse) and 6 at-fault incidents against 3, the three more at the road edge. So the aim, the score of
  the corrected commands without the correction, is not shown to be reached: the two runs lose 0.007 +- 0.004 without it, the
  three on the reference's car 0.014 +- 0.004, and the 0.007 +- 0.006 between them may be chance. The correction stays on in our
  AlpaSim evaluation. (`raw_pairs.py`, `raw_pairs2.py`)
- **The wider limits are hardly used.** `k_0167_1000` has the best reactive nuPlan score of any run here, 0.9391, by a margin that
  says nothing (`k_0151_1000` 0.9382). On CARLA, where it is told 7 m/s² and may swerve, it hits as many vehicles per km as the
  baseline (0.51 against 0.49 on Town13, 0.25 against 0.22 on longest6 v2).
- **No sixth run with a tyre model** is the advice. Tyres matter above about 5 m/s² of cornering, and on Town13 the two runs that may
  corner at 7 m/s² do so for 0.016 % (`k_0167_1000`, 5 s in 8.4 h) and 0.029 % (`k_0168_1000`, 15 s in 14.4 h) of the time they
  move, in 7 and 14 of 60 runs; 99.9 % of it is below 3.5 m/s² (3.0 in the baseline).
- **Town13 says little about one training.** The seven with the same evaluation settings (`k_0162_1000` to `k_0168_1000`) lie between
  20.0 and 56.0 % (mean 36.4, standard deviation 12.5). 31 to 53 of a model's 60 runs end off the route, and most at the same
  few junctions for every model (7.8, 13.5, 16.6, 18, 21.8 and 25.5 % of a route), so the number is which of those
  junctions a training happens to get through (`town13_val.md`, "Blocked turns").
- **Why `k_0164_1000` is weak on Town13: narrow roads with oncoming traffic** (user, 2026-12-13: "So far I think its either 168 or
  164 for the new default. I am concerned why 164 was bad on Town 13."). At InvadingTurn, two-way construction sites, accidents,
  parked cars and open doors it fails 15 times, where the six other trainings' rates at the same places give 4.2; `k_0168_1000` 9
  against 12.1 (`narrow.py`). Of the visits to the 65 such places both met, it gets through in 149 of 166 and `k_0168_1000` in 321
  of 327. It stops before the oncoming or standing car, backs up and tries again until the leaderboard ends the run after 30 m
  in reverse; `k_0168_1000` moves 0.3 to 0.7 m to the right and passes (road 7, metre 540: 1 of 6 against 5 of 6).
  *Is it the rear axle?* Partly, it seems. Both cars with it keep more distance: on the same stretches 2.4 and 3.9 % of their
  passes are closer than 0.5 m to the other vehicle, 5.0 to 7.1 % of the five others'. But `k_0168_1000` has the axle too.
  It may steer further and does: beyond the reference's 31.5 degrees at 10 % of these places, while 6 of `k_0164_1000`'s 17
  failed visits were at that limit. So its other options probably make up for what the axle costs there; one seed each does not
  prove it. Cars that stand behind a turn cost `k_0164_1000` 26 runs (18.9 expected) and `k_0168_1000` 17 (21.7). It backs up no
  more than the others on the stretches both drive: the 38 m per km of its whole Town13 job come from where its runs end.
- **The trainings were sound.** 2,555 epochs each, no run-away values, the settings differ from `k_0162_1000`'s in the named keys
  alone. `k_0162_1000` itself is the odd one: in its second half its value loss jumps to 4.1 and its critic's gradient norm to
  280 (at most 0.7 and 46 in the others), and in its last 455 epochs its advantage filter keeps 13 % of the rows (22 to 27 % in the
  six later runs), so its epochs end at 3.5 s against 4.2 to 4.7. The cause is a replay value that ran away, found on 2026-12-14
  (`advantage_filter.md`); `k_0166_1000` and `k_0167_1000` had small ones.
- **What happened to the jobs.** `k_0165_1000` and `k_0167_1000` were preempted in `low` once and three times and went on.
  `k_0167_1000` was evaluated on nuPlan twice that way: the same scores to the last digit in all 1,118 scenarios. Job 15193
  (`k_0168_1000` on AlpaSim, commands as they are) crashed (below); its repeat 15244 waited for a whole node and was replaced
  by job 15245 on two GPUs of `rtx-01` (1 h 48 min).
- **The crash of `spc_alpasim`** (jobs 14696, 2026-12-09, `rtx-00`, and 15193, `rtx-07`; 2 of 45 full evaluations). The user: "the
  crash might have been the faulty pcie connection on rtx-03 it crashes around once per week". That fits `k_0165_1000`'s first
  training, which ran there; these two ran elsewhere, and the defect was ours.
  - *What happened:* a rollout failed on its scene's first frame, before its first drive. In job 14696 the renderer reported
    "Expected all tensors to be on the same device"; in 15193 three render calls ended as cancelled, the renderers' logs show no
    reason. AlpaSim closes such a session and plays the rollout again, three times at most. Our driver wrote the closed
    session's replay, which had no frame, read the first row of an empty array and took all 400 scenes with it, within 150 ms.
    nuPlan's and CARLA's drivers had the check for a replay without frames, AlpaSim's did not.
  - *How it was found:* the service alone was clean: all 400 scenes under the address sanitizer (73,661 drives), 64 cold starts at once
    under the thread sanitizer. The evaluator against a fake runtime over gRPC crashed in 16 of 136 cold starts, each time after a
    rollout that had failed before its first drive, and the sanitized build gave the stack. With the fix none of 240 crashed.
    (`results/crash/`; the sanitizer presets do not build the co-simulations, which need the GPU modules' parameter layout.)
  - *Fixed* with tests that fail on the old code: no replay without a frame, and the writer refuses one. Found beside it: the gRPC
    server had 2 threads per rollout and refuses a call that finds none, where the reference's pool lets it wait; a rollout
    sends six calls at once. Now 8 per rollout. No evaluation shows a refused call (49 logs). Job 15247 passed the whole suite
    on the committed code with this patch (111 tests, and `eval_python_tests` skipped for want of a Python there).

## The lateral limit in the co-simulations

2026-12-14, to a reviewer's note that the user asked about ("Do you agree that this is a bug we should fix?", then "ok fix it").
Scripts and tables on `bernhard-jaeger-kesai`: `experiments/scratch/understeer_limit/` (`results.txt`).

- **The defect.** In a co-simulation `lateral_command_limit_mps2` allowed told limit x (1 + 0.002 v²), because "a co-simulation does
  not know how its car understeers". Each of them does: in steady turns the car's own lateral acceleration is 1.00 to 1.03 of the
  commanded one at every speed there is data for, on nuPlan (a kinematic car; up to 12 m/s), CARLA (the pedal map takes the
  understeer out; up to 30) and AlpaSim with corrected commands (up to 40). Only AlpaSim with the commands as they are has less,
  0.94 at 5 m/s to 0.55 at 27 (k = 0.00122). So in the four standard evaluations a run trained with the key could corner harder
  than it is told, which a training car does only while a steering offset lasts. Runs without the key and every training were not
  touched. `cut_to_grip` and the comfort metric counted the command as the road's there, which is right: the limit was wrong, not
  the circle (the note had asked for the circle to follow the limit).
- **How much.** Commands above the told limit, of the moving ticks in the pages that exist (AlpaSim and nuPlan keep failed scenes
  only): AlpaSim corrected 0.04 to 0.42 %, at most 4.6 m/s² (told 4); nuPlan 0.28 to 0.56 %, at most 4.9; CARLA 0.009 % on Town13
  and 0.030 % on longest6 v2, at most 8.0 (told 7), where the circle ends it. The circle took longitudinal command because of it
  on 120 ticks of 17.7 h on CARLA (median 0.1, at most 0.6 m/s²) and never on AlpaSim or nuPlan. The eight reactive nuPlan
  scenarios concerned score 0 for `k_0162_1000` too, which has no such headroom. nuPlan's own lateral bound (4.89) does not see
  it: for a simulated ego the metric reads about 0. On CARLA 66 of longest6 v2's 90 such ticks are within 2 s after a crash.
- **The fix:** the shadow env is told its car's understeer as it is told its limits (`SimCosimSettings.understeer_s2pm2`): 0 for
  CARLA, nuPlan and AlpaSim with corrected commands, 0.00122 for AlpaSim without; the special branch is gone, so limit, circle and
  comfort use one number. The tests drive nuPlan's and AlpaSim's own car models with a policy that steers ever more: 4.02 and 4.00
  m/s² on the road at every speed, with and without the correction (told 4). 13 copies of the code broken on purpose, the old rule
  among them, each fail a test (`mutate.py`).
- **What it does to nuPlan's score:** nothing. `k_0169_2000` on all of Val14 with the fix (on `bernhard-jaeger-kesai`, `run_nuplan.sh`: the
  databases, maps and city bins are there, 6 to 13 minutes a mode) against the cluster's evaluation without it: reactive 0.9339
  and 0.9339, 1,113 of 1,118 scenarios equal to the last digit; non-reactive 0.9278 and 0.9274, 1,115 equal, one scenario 0.5 to
  0.875. No command went over 4.000 m/s²; the limit held one back on 0.04 and 0.02 % of the moving steps, in 9 and 7 scenarios.
- **CARLA and AlpaSim are not measured.** Route runs of `k_0168_1000` on longest6 v2, driven here with the fixed and the old server
  (`run_route.sh`), are the same bits until the limit first acts, right after a crash, and then part: 18 against 57 DS on route 28
  (it left the route a minute later, at walking speed) and 37 against 47 on route 25. That says nothing: on route 24 the limit acted in
  neither drive and they ended at 16 and 58.
- **Which numbers are from before:** every evaluation of `k_0166_1000`, `k_0168_1000` and `k_0169_2000` on the cluster, the jobs 15250
  to 15252 included.

## The new default and its run, `k_0169_2000`

User, 2026-12-14, after the two sections above: "Ok make 168 the default + 163. Afterwards queue a new run since this is a new
total setting so we need another training."

- **What was changed:** `config_default_env` (`src/config/trainer_config.hpp`) has the ten keys of the car's options with
  `k_0168_1000`'s values beside `k_0163_1000`'s three, `config_set_reference_data` sets all thirteen back, and a run's file without
  them reads as before (`docs/training.md` section 4.3, "The training's world"). The CARLA jobs tell a run trained up to them 0.83
  rad and 7 m/s² of cornering without being asked, as they told the braking limit (`eval/scripts/slurm/eval_longest6_v2.sh`).
  `--print-config` of the new defaults differs from `k_0168_1000`'s recorded settings in `wreck_clear_share` alone. The 88 CPU
  tests passed on `jaeger-home`.
- **The run:** the defaults with no setting named, seed 2000 (both candidates had 1000), 7 ranks, any node but `rtx-03`. Tree
  `experiments/scratch/trees/default_168` (the clone's `ea1f2cc` with `default_168.patch`: every uncommitted change of code,
  tests and job scripts of that night, the other session's and the crash fix among them; the user committed them the same night
  as 6f81515, all 33 files byte for byte), scripts in `experiments/scratch/default_168/`.
- **The jobs:** the check 15248 on `rtx-01` (build, three epochs of the defaults and what they record, CARLA's policy server with
  the told limits, `k_0151_1000`, `k_0163_1000` and `k_0168_1000` in the old and the new evaluation program, the whole suite); behind
  it the training 15249 with nuPlan and self-play; behind that longest6 v2 15250, Town13 15251 and AlpaSim 15252.
- **The check passed** (16 min): no warning; three epochs at 2.8 to 3.1 M SPS on one GPU, whose recorded settings differ from
  `k_0168_1000`'s in `wreck_clear_share` alone and from `k_0163_1000`'s in the ten car's options; CARLA's server took 7 m/s² of
  braking, 0.83 rad and 7 m/s² of cornering; the three older runs had the same 251 lines of episode metrics in both programs;
  111 tests passed, `eval_python_tests` skipped for want of a Python there (it needs `eval`'s environment). Run on
  `jaeger-home` instead: everything that can run there passes, after one repair. The golden route through the real CARLA server
  (`eval/tests/cosim/test_server_link.py`) had failed since 14d0600 (2026-12-11), which made the server show bicycles unpadded:
  the test compares with the reference, which pads them, and now says so. Nobody had seen it, because the cluster skips the
  Python tests and by hand this one is skipped unless `SPC_COSIM_SERVER` names the server.
- **What to read in it:** AlpaSim's km per at-fault incident (33 with the rear axle, 13 without), Town13's narrow roads
  (`k_0164_1000` failed there, `k_0168_1000` did not) and its cars behind a turn (`k_0163_1000` passed 91 %), self-play's agents
  that leave the road (`k_0168_1000` had 31 in a million, the others 6 to 13).
- **What came of it** (2026-12-14: training, nuPlan and self-play in job 15249, 3 h 48 min on `rtx-01`; longest6 v2 15250, Town13 15251,
  AlpaSim 15252). One training, with another seed than the two it combines, so every
  difference holds the seed too. The training was sound: value loss at most 0.34, the critic's gradient norm at most 16, final
  return 5.86 (`k_0163_1000` 6.29, `k_0168_1000` 4.92). Scripts: `experiments/scratch/run_0169/` on `bernhard-jaeger-kesai`.

  | | `k_0169_2000` | `k_0168_1000` | `k_0163_1000` | `k_0162_1000` |
  |---|---|---|---|---|
  | nuPlan reactive, non-reactive | 0.9339, 0.9274 | 0.9336, 0.9174 | 0.9349, 0.9273 | 0.9300, 0.9180 |
  | self-play: infractions (km each), agents off the road | 30 (141,056), 2 | 82 (51,201), 31 | 71 (61,712), 13 | 60 (71,492), 6 |
  | slow self-play episodes, Town07 and Town02 | 21.8 and 15.8 % | 11.4 and 6.5 % | 7.6 and 13.4 % | 8.1 and 3.8 % |
  | longest6 v2 DS, route completion | 66.85, 85.8 % | 65.23, 79.1 % | 70.21, 95.0 % | 67.43, 85.8 % |
  | Town13 route completion, DS, NDS | 48.9 %, 5.42, 10.51 | 45.5 %, 6.49, 12.19 | 56.0 %, 7.93, 16.26 | 44.0 %, 4.88, 10.05 |
  | Town13 runs completed, off the route | 19, 39 | 13, 45 | 22, 31 | 18, 40 |
  | Town13's blocking cars passed | 98 of 118, 83 % | 83 of 100, 83 % | 147 of 162, 91 % | 60 of 77, 78 % |
  | Town13 ends on narrow roads, the other seven's rates give | 8, 14.4 | 9, 11.4 | 12, 20.3 | 6, 11.3 |
  | AlpaSim with the corrected steering, km per at-fault incident | 0.9424, 20.2 | 0.9613, 27.4 | 0.9369, 13.6 | 0.9629, 11.8 |

  - *No benchmark tells it from its two parents:* against `k_0163_1000` and `k_0168_1000` -0.001 and +0.000 +- 0.004 on nuPlan reactive,
    +0.000 +- 0.006 and +0.010 +- 0.006 non-reactive, -3.4 +- 3.6 and +1.6 +- 4.2 DS on longest6 v2, -7 +- 12 and +3 +- 9 points of
    Town13's route completion (ten roads).
  - *`k_0164_1000`'s weakness on narrow roads is not in it* (`town13/narrow.py`: the scenario types of the item above; a run that ends
    within 150 m of the trigger fails there. The same count gives `k_0164_1000` 17 against 3.7.)
  - *Cars behind a turn:* 98 of 118 passed where the rates of the six trainings without the wreck rule give 90.6 at the same places
    (`k_0163_1000` 138 of 153 against 121). Of the two places that `k_0163_1000` had gained one came again: road 2 at metre 2,955, 5
    of 5 (5 of 6; the six without the rule 5 of 29), but not road 9 at metre 1,668, 0 of 6 (4 of 6; 1 of 30).
  - *Self-play:* the fewest infractions of any run with log replay, though `k_0165_1000`'s 37 are within the counting error, and
    `k_0168_1000`'s agents off the road were that training's. But its cars jam more than any sound 300 B run's: `selfplay_loss.md`,
    "The wreck rule and the jams".
- **`env.swerve_jerk_mps3` reverted to `null` by default later on 2026-12-14** (user: "About the action space I do not remember
  approving a change in action space this must have slipped through.", then "Ok revert to the original action space. I guess only
  by default for now to not brake existing policies but make a note that we remove this feature in the future."). `config_default_env`
  keeps the other nine keys of `k_0168_1000`'s car and leaves `env.swerve_jerk_mps3` at `null` (12 actions); the option remains
  temporarily so `k_0167_1000`, `k_0168_1000` and `k_0169_2000` still load, and is marked for removal (`AGENTS.md` section 12,
  `docs/decisions.md`).

## The defaults without the swerves and their run, `k_0170_2000`

User, 2026-12-14: "Now queue a training run with the fixes we made today based on 169. I think the main one was the smaller action
space."

- **What differs from `k_0169_2000`.** In the settings it records two things, so a difference between the two runs is not the action
  space's alone: `env.swerve_jerk_mps3`, null in place of 15 (12 actions, not 16, and 4 m/s³ of lateral jerk at most), and
  `extensions.truncation_value_max`, 30 in place of null (below). The second changes no bit until a replay value passes 30, which in
  `k_0169_2000` it did: 7 epochs had a row that only such a value gives (`advantage_filter.md`). In the code since 6f81515 that a
  training runs, one thing: a replay ego starts with its
  log's acceleration clipped at its own car's limits, no longer at -5 and 2.5 m/s² (`sim/README.md`, "The braking limit per agent"),
  which is another value in few starts. Seed 2000, 7 ranks and the rest of the command are the same.
- **What differs in its evaluations:** the co-simulations hold the policy to the lateral limit it is told, `k_0169_2000`'s did not
  ("The lateral limit in the co-simulations" above). nuPlan's score does not move with that; CARLA's and AlpaSim's were not measured.
- **The jobs** (scripts in `experiments/scratch/twelve_actions/`): all from `experiments/scratch/trees/k_0170`, a `git archive` copy of
  f6bd5a7. The check 15358 on `rtx-06`, without a GPU, builds it, runs the CPU tests, compares what the trainer would record with
  `k_0169_2000`'s settings, and lets CARLA's policy server read a model with 12 and one with 16 actions. The GPU tests passed on this
  commit on the dev PC. Behind the check the training 15359 with nuPlan and self-play, which also waits for two Town13 jobs of ours on
  `rtx-07`, and behind that longest6 v2 15360, Town13 15361 and AlpaSim 15362. The check passed (3 min 32 s: no warning,
  90 of 90 CPU tests, the swerves the only setting that differs). A first submission (15353 to 15357) was to run from the clone and
  failed: its check waited 47 minutes for room on `rtx-01`, and by then the clone had moved on to the next commit.
- **Submitted once more with the truncation cap** (user, the same evening: "ok add this as default to run 170"; the default of the trainer
  since then, `docs/decisions.md`). 15359 had started at 18:30 and was cancelled after its first epoch, 15360 to 15362 with it; its folder
  is `twelve_actions/k_0170_2000_15359_no_cap`. The run is 15365 (18:34, `rtx-07`), its evaluations 15366 to 15368, from the same tree and
  programs. `submit_truncation_max30.sh` compared what the trainer would record with what check 15358 had passed: the cap alone, beside
  the tag. wandb goes on with the run `k_0170_2000` that 15359 had opened.
- **What to read in it:** whether anything is lost without the swerves (the runs that had them hardly used them: "The wider limits are
  hardly used" above), and the jams in self-play (21.8 % slow episodes in Town07 and 15.8 % in Town02 with `k_0169_2000`). It is one
  training: `k_0169_2000` and its parents lie 2 to 3 DS apart on longest6 v2 and 3 to 7 points of Town13's route completion, and no
  benchmark tells them apart.
