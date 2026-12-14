# Why a car that is told a stronger engine launches slower

A log (`docs/history/README.md`). 2026-12-14, on `bernhard-jaeger-kesai`. The user pasted another model's plan for launches of 3.5 to
6 m/s² ("I want my policy to be able to access the full action space of real cars in some sense") and asked: "Do you agree with the
following analysis. If so what would you propose to improve things". Scripts, tables (`results.txt`) and how to run
them: `experiments/scratch/launch_accel/README.md`. What was built of the proposal the same day is at the end: `env.comfort_ignores_gas`,
off by default, and its run, `k_0171_2000`.

## What was found

- **The comfort term's 3 m/s² is what stops the launch, exactly.** Final policies played in the world they trained in (0.3 s steps,
  sampled actions, every agent's coefficients drawn; launches from a stand to 8 m/s on a free road, 2,804 of `k_0162_1000` and 2,006 of
  `k_0169_2000`). Below 3 m/s² a launch peaks at the told cap. Above, it peaks at the last multiple of the agent's own gas step (4 m/s³ ×
  C_throttle × 0.3 s) below 3: in 99 to 100 % of `k_0162_1000`'s launches with a cap above 4 (96 to 100 % of `k_0169_2000`'s) in every
  band of step sizes but the smallest, where the third push would end at 2.88 to 3.0 and is left out.
- **The evaluations' finer step takes the rest.** With the mean action every 0.05 s, as CARLA is driven, the same policies stop pushing at
  1.7 m/s²: from there one gas step of the training would reach 3. Median peak and time from 0 to 8 m/s:

  | Told cap | `k_0162_1000`, training | the same, 0.05 s and mean action | `k_0169_2000`, training | the same, 0.05 s and mean action |
  |---|---|---|---|---|
  | 2.4 to 2.7 m/s² | 2.46, 3.48 s | 2.46, 3.26 s | 2.47, 3.60 s | 2.46, 3.33 s |
  | 3.5 to 4.5 | 2.41, 3.67 s | 1.74, 4.80 s | 2.46, 3.84 s | 1.69, 5.02 s |
  | 6.0 to 7.6 | 2.45, 3.71 s | 1.73, 4.80 s | 2.40, 3.95 s | 1.71, 4.95 s |

  So the slow launches told 6.1 on CARLA (`eval/cosim/README.md`, "A higher cap makes the car slower") appear without CARLA. Everyday
  braking and cornering are softer at the finer step too: a stop from 8 m/s brakes with 1.8 instead of 2.6 m/s² at most (median).
- **The comfort weight makes no difference**, also not below 0.003: the same peaks in every band of α_comfort.
- **The policy does what the reward asks.** A second saved is worth 0.0145 of reward (reward per second on a free road; (1 - γ)V gives
  0.0139), one 0.3 s step above 3 m/s² costs 0.05 at the evaluations' weight, as much as 3.4 s of driving earn. The best launch in the
  jerk model (dynamic programming, `optimal_launch.py`) stays at 2.4 m/s² for every weight above 0.005, which is 95 % of the agents.
- **It does go above 3 m/s² when that pays.** Told 6.1 on Town13 (job 15032, 241 km): 100 stretches, 0.85 s and 4.5 m/s² in the median, 20
  with full throttle.

## The other model's plan, point by point

It named the comfort threshold as a cause, rightly, and its table of throttle against acceleration is right. Not so:

- *A smooth cost above 3 m/s² (up to twice the weight at 6) as the remedy.* Under it the best launch at the evaluations' weight is the same
  2.4 m/s²; a second would have to be worth ten times as much. From 4.5 m/s² on it is dearer than today's term, so the short bursts above
  would become rarer. Only agents with a weight of 0 would launch hard, and that also frees braking, cornering and jerk.
- *First a full run with an immediate throttle release and a power limit.* The comfort term keeps the car below 3 m/s² under those too, so
  that run could show faster braking, but nothing about launches.
- *The slow release of the gas (0.4 s from 6 m/s²) caused job 15032's 0.63 vehicle collisions per km against 0.44.* Told 6.1 the car had
  more than 3 m/s² at 6 % of its hard-brake onsets and within 3 s before 7 of 81 collisions; the second job at 6.1 (15127) had 0.47 per
  km, as at 2.6 (0.47 and 0.49). At today's cap of 2.6 the release takes 0.1 s on average.
- *Town13's hills (165 m, 5 to 7 degrees, 1 m/s²).* The heights along the 20 validation routes span 48 m; 165 m is the map's offset. Of their
  249 km 99 % are flatter than 2.4 degrees (0.4 m/s²), the median is 0.5. The pedal map misses what the slope takes, as
  `eval/cosim/README.md` says; in 99 % of the moving ticks of job 15125 that was less than 0.33 m/s².
- *`k_0147_1000` as the proof that a higher comfort threshold for the gas is dangerous.* That run raised the bounds for braking and
  cornering; the gas kept its 3 m/s².
- *`extensions.truncation_value_max` from 20 to 30.* Its default is null, and it was null in `k_0162_1000`.

## Would it cost nuPlan anything?

The user, the same day, to point 1 below: "Would that reduce nuPlan scores or is the jerk limit through the action space already fine?"
Not directly, and for the gas it is fine. From the recorded Val14 evaluations of `k_0161_1000`, `k_0162_1000`, `k_0163_1000`, `k_0166_1000`,
`k_0168_1000` and `k_0169_2000`, 13,416 scenes (`nuplan_comfort.py`, `nuplan_edges.py`, `gas_above3.py`):

- **The nuPlan car's reward does not change.** It is told 2.304 m/s² and the term starts at 3. In the training world no car told up to 3 m/s²
  had its gas above 3 in 2.2 M steps, and no car's gas ever counted as jerk (at most 4 m/s³ × 1.25, the test is > 5).
- **The cap and the gas step keep the gas inside nuPlan's limits.** Acceleration (limit 2.40): one scene above it, at its last sample. Jerk
  (limit 4.13): a gas step is 4.0 there, 2.0 in the first 1.5 s; nuPlan takes the slope over 1.5 s, where the gas alone reads at most
  2.20, half the limit. The 40 scenes in which the gas alone breaks it do so at their first (7) or last sample (33), where the filter extrapolates.
  The car already reaches the cap in 36 to 53 % of the scenes.
- **Most of the lost comfort score is braking**, and the action space does not limit that (-15 m/s³, -5 m/s²). `k_0169_2000`, reactive and
  non-reactive: 66 and 48 of 1,118 scenes uncomfortable, 43 and 28 of them below -4.05 m/s²; the score loses 0.0061 and 0.0044, of it at most
  0.0021 and 0.0013 in scenes that need the gas to break a limit (19 and 16, most of them swings between gas and brake).
- **Open: the traffic of the training.** 45 % of its cars are told more than 3 m/s² and would launch harder. What that does to the nuPlan car
  only a training shows; two trainings differ by 0.004 to 0.007 (paired standard error), so only a change above 0.01 would be seen.
  `k_0147_1000`, whose nuPlan car itself was freed to brake and corner at 4.05, lost 0.005 +- 0.005 and 0.009 +- 0.006, with clearly more
  speeding (its speed limit score -0.005 +- 0.002 and -0.012 +- 0.003) and its comfort score within the noise (-0.002 and -0.006 +- 0.007).

## Proposed

1. **The comfort term no longer counts gas** (built as an option, off: the next section; braking, cornering and jerk as they are). Then the told cap is the governor at every
   value, as it is below 3 today. No car with a cap up to 3 m/s² has another reward, which is every standard evaluation (nuPlan 2.3, AlpaSim
   and self-play 2.5, CARLA 2.6). First a continued training of 250 epochs on the dev PC with and without it, read with `launches.py`, and
   nuPlan's Val14 of both there; then a full run. Today's defaults (12 actions) have no run yet, so a pair with the same seed would compare
   cleanly. The continued model brings a critic that learned the penalty, so a launch that stays slow there says nothing about a training
   from scratch. The change goes beyond the user's decision of 2026-12-11 that the thresholds are raised only within nuPlan's limits (`docs/decisions.md`;
   the gas's 2.40 is below today's 3 already), so it needs their word.
2. Then the cap by power, min(2.5 × C_acc, P / v), drawn and told, as an ablation of its own (user, 2026-12-11). Until then 4.2 m/s² is true for
   CARLA's Lincoln up to 18 m/s, 6.1 up to 12.
3. The immediate release only if cars that do launch at 4 to 6 m/s² are seen to brake late.

What to expect: no higher score. Launches twice as slow (told 6.1 instead of 2.5) cost 2.2 +- 2.6 DS on longest6 v2. With step 1 a car told 6.1 uses it in
every launch; a calm car that keeps it in reserve would need the threshold itself drawn and told.

## Built: `env.comfort_ignores_gas`, off by default

The user, to the answer on nuPlan above, which ended with two questions, whether the gas may leave the comfort term although that goes
beyond the decision of 2026-12-11 and whether the check on the dev PC should run: "Implement this as an ablation turned off by default."
Read as: the option, off. The run came with the user's next word: "I pulled on the cluster. Can you queue 171 ablation with the comfort
ignores gas ablation?"

- **What it is:** `sim/README.md`, "Gas and the comfort term". The agent's choices: a switch and not a second bound, because the told cap
  already is one; by the sign of the acceleration; in both reward modes; not told to the policy, so the network keeps its inputs; and the
  evaluations count the gas whatever a run trained with, so that their comfort scores compare.
- **What the reward asks for with it** (`optimal_launch.py`, the rows "no positive part"): at a cap of 6 m/s² the best launch peaks at 4.8
  to 6.0 m/s² and takes 2.1 to 2.9 s from 0 to 8 m/s at every coefficient. Without it, from a coefficient of 0.01 on: 2.4 m/s², 3.6 to 3.8 s.
- **Checked** (`experiments/scratch/comfort_ignores_gas/`): the whole suite passes on the dev PC (113 tests; `eval_python_tests` skipped for
  want of `toolchain/python`), and eleven copies of the code with one line broken each fail at least one of the new tests. Four epochs of
  training with log replay give the old programs' model to the byte with the key off; with it on, the first epoch, which the same policy
  drives, differs in the comfort numbers and what follows from the rewards alone; and a state trained without the key continues with it.
  The simulator executes 1.3 instructions more per agent step (0.008 %; the key is one more field read), too little for a timing to show.
- **Its run, `k_0171_2000`** (queued 2026-12-14): `k_0170_2000`'s command (seed 2000, 7 ranks; as it runs since that evening, job 15365,
  with `extensions.truncation_value_max=30`: `submit_truncation_max30.sh` in the cluster's `experiments/scratch/twelve_actions/`) with
  `env.comfort_ignores_gas=true`, the one difference between the two: `k_0170_2000` runs f6bd5a7, this one a copy of bd523ca, and of what a
  training runs only this key and the default of 30 differ between them. Jobs 15369 (check: build, CPU tests, the recorded settings
  against `k_0170_2000`'s), 15370 (training, nuPlan, self-play), 15371 to 15373 (longest6 v2, Town13, AlpaSim) and 15374 (longest6 v2 told
  4.2 m/s², no report). It trains on `rtx-04` since 18:59. Its first epoch has every logged value of `k_0170_2000`'s but the comfort
  numbers and what is computed from the rewards, so the pair differs in the key alone at full scale too. Scripts:
  `experiments/scratch/comfort_ignores_gas/` there, `.../cluster/` here. The continued training of point 1 was
  not run first. If launches stayed slow there it would prove nothing (the critic that learned the penalty), and if
  they got faster the same full run would follow.
- **What to expect of it** (user: "we would expect the model to learn how to accelerate harder or drive fasteR?"): harder launches of cars
  told more than 3 m/s², and no higher speed. Below 3, where every car uses its cap in full, a stronger engine does not make a car of the
  training faster: told 2.4 to 3.0 m/s² it drives 5.96 +- 0.10 m/s on average (`k_0162_1000`) and 5.80 +- 0.13 (`k_0169_2000`), told 1.7 to
  2.0 6.14 +- 0.08 and 5.89 +- 0.09 (`speed_by_cap.py`). What did make the cars faster was freeing braking and cornering, which the key
  leaves as they are: `k_0147_1000` 7.60 against 7.04 m/s in self-play, with twice the infractions.
- **To read it:** launches by told cap in the training's world (`launches.py`); nuPlan against `k_0170_2000`'s (a change below 0.01 is
  noise); and CARLA once more told more than 3 m/s², because the standard evaluations tell 2.6 and would not show a stronger launch:
  4.2 m/s² is what the Lincoln gives up to 18 m/s (point 2).
