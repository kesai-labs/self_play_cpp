# The Muon study: Muon against AdamW

Moved out of `AGENTS.md` section 1.6 on 2026-12-09 as it stood. Nobody reads it by default: that section keeps the
verdict, this file the detail behind it (settings, runs, jobs, numbers, the user's words). Where the two differ,
the section is right. "Section N" in the text is a section by the number it had in `AGENTS.md`: the table at the top of `AGENTS.md`
says which file holds it.

# 1.6 Muon against AdamW

The Muon study (user, 2026-11-26 to 2026-12-01; approval in section 9.2) asked whether Muon (section 4.1), with its
hyperparameters tuned, beats AdamW in `environment/episode_return` on job 10770's configuration, and then (user,
2026-11-30: "I would like to know if we can reduce samples with the better optimizer") whether it needs fewer
samples. **It beats AdamW by 10 % in training return, and 500 B samples of Muon give about what 1 T of AdamW gives in
the evaluations, in half the time.** Its first defaults (step 0.4, momentum 0.95, weight decay 0.01) ended at 6.217
on three seeds against AdamW's 5.652, the tuned setting (momentum 0.98) at 6.263 on two seeds, and that setting with
500 B samples at 6.004, level with AdamW's 2 T run. With 300 B it ends at 5.680, AdamW's 1 T return, with 200 B at
5.421 and with 100 B at 4.579; the return of the reference's run 0085 (5.87 to 5.93) needs about 410 to 455 B
("Fewer than 500 B samples" below). The evaluations show the gain beyond their noise at most in nuPlan's reactive
score, where the three momentum-0.98 runs with 500 B and 1 T are above every AdamW seed; the 300 B run is level
with AdamW's 1 T in every evaluation but longest6, where it is below.
Since 2026-12-01 the tuned setting with the rest of `k_0109_3000`'s configuration is the default, and Muon is the
only optimizer (section 11). Where the runs, trees and scripts are: section 9.4.

- **Setting.** Job 10770's command (section 1.1's "new defaults": seed 3000, 1 T samples, the second design with bf16
  heads, a shared backbone and native FP8, learning rate 5e-4 with the cosine schedule) with
  `extensions.optimizer=muon`, a setting removed on 2026-12-01. Muon steps the 11 hidden weight matrices, AdamW the
  rest (the input and output layers, biases, norms). Muon's step per element is the learning rate times
  `extensions.muon_update_rms`. Tuned one at a time: that step, Muon's momentum `extensions.muon_momentum`, its
  weight decay `extensions.muon_weight_decay` (null = `train.adam_weight_decay`, 0.01) and the AdamW part's
  learning rate. Baseline: the configuration's three AdamW seeds, job 10770 (seed 3000) 5.686, job 7498 (1000)
  5.636 and job 7630 (2000) 5.633. All trainings ran one after another in one 8-GPU job of `dev` (job 11470 on
  `rtx-07`, 2026-11-26 20:34 to 2026-12-01 09:47). Final return as in section 1.1, the returns at sample marks as
  in section 1.4.

  | Run | Setting (from `k_0094_3000` on with the fixed sampler) | Final return |
  |---|---|---|
  | `k_0087_3000` | step 0.4, momentum 0.95, weight decay 0.01, old sampler | 6.187 |
  | `k_0088_3000` | step 0.8, old sampler | stopped at 2.5 h, behind 0.4 at every mark |
  | `k_0091_3000` | step 0.2, old sampler | 6.044 |
  | `k_0094_3000`, `k_0094_1000`, `k_0094_2000` | step 0.4, momentum 0.95, weight decay 0.01 (Muon's first defaults), seeds 3000, 1000 and 2000 | 6.212, 6.212, 6.228 |
  | `k_0098_3000` | step 0.6 | 6.224 |
  | `k_0104_3000` | step 0.8 | 6.203 |
  | `k_0099_3000` | momentum 0.9 | 6.074 |
  | `k_0109_3000`, `k_0109_1000` | momentum 0.98, seeds 3000 and 1000 | 6.267, 6.259 |
  | `k_0112_3000` | momentum 0.99 | 6.235 |
  | `k_0110_3000` | Muon's weight decay 0 | 6.150 |
  | `k_0097_3000` | Muon's weight decay 0.1 | 6.205 |
  | `k_0107_3000` | the AdamW part's learning rate halved: `train.learning_rate=0.00025 extensions.muon_update_rms=0.8 train.adam_weight_decay=0.02` (Muon's step and every decay as at 0.4) | 6.147 |
  | `k_0108_3000` | the AdamW part's learning rate doubled: `train.learning_rate=0.001 extensions.muon_update_rms=0.2 train.adam_weight_decay=0.005` | 6.230 |
  | `k_0114_3000` | momentum 0.98 with `train.total_timesteps=500000000000` | 6.004 |

- **Step size: a flat optimum from 0.4 to 0.8.** Larger steps are behind in the middle of the run and catch up in
  its last fifth; 0.2 is level to 700 B and behind in the last third, where the cosine schedule has made the steps
  small. 0.4 learns fastest on the way.
- **Momentum: 0.98.** 0.9 6.074, 0.95 6.217 (three seeds), 0.98 6.263 (two seeds), 0.99 6.235. Both 0.98 seeds are
  ahead of all three 0.95 seeds from 500 B on (seed 3000 at every mark: 1.53 at 30 B, 3.79 at 100 B); 0.99 starts
  fastest (1.64 at 30 B, 3.80 at 100 B), falls behind 0.98 from 200 B on and ends with the lowest entropy (1.19
  against 1.30 to 1.35 in every other Muon run) and a higher clip fraction.
- **Weight decay: 0.01.** Over a run (job 10770's learning rates and 311k optimizer steps) it shrinks a weight
  without gradient to 0.43 of its size, 0.1 to 2e-4. Without it (6.150) the run falls behind from 700 B on: Muon's
  update has a fixed size, so weights that no decay holds back take relatively smaller steps as they grow. At 0.1
  (6.205, Moonshot's value) it is behind for nine tenths of the run and catches up only where the learning rate, and
  with it the decay, has nearly vanished.
- **The AdamW part's learning rate: 5e-4.** Half (6.147) loses in the last fifth, as Muon's small step does; double
  (6.230) ends level and learns more slowly on the way. A higher learning rate for Muon than for AdamW does not pay
  either way.
- **Faster from the start.** Ahead of AdamW at every mark (momentum 0.95: 0.29 to 1.03 against -0.19 to -0.14 at
  30 B, 3.15 to 3.49 against 1.52 to 2.02 at 100 B); the 0.95 seeds' 50 B means reach AdamW's mean final return at
  680 to 696 B. Muon takes off after 1.5 to 2.1 times fewer optimizer steps (section 1.5). Seed spread at the end:
  6.212 to 6.228 (standard deviation 0.009) against AdamW's 5.633 to 5.686 (0.030); every 0.95 seed ends at least
  0.525 above every AdamW seed. Cost: 39.7 to 41.4 M SPS against job 10770's 41.25 M, the update 1.95 to 2.07 s
  against 1.96 s (section 1.1).
- **KL outliers found a sampler bug.** `k_0087_3000` had 48 epochs with an `approx_kl` above 0.05 (up to 6e22,
  policy losses up to 6e9) from 37 % of the run on, while the median stayed normal (job 10770: never above 0.03).
  The sampler's draw of exactly 0 took the first action of any nonzero probability in about 8 rows of every epoch
  (section 7, "Action sampling draws from (0, 1]", fixed in commit 2edddd5 on 2026-11-27): the rollout had given
  those actions probabilities of e^-13 down to e^-68, and only under Muon did training disagree that much on their
  log-probability, so a minibatch's clipped gradient became that one row's. The damage grows with the step
  (`k_0088_3000`, 0.8: 82 outlier epochs in its first 2,496). The fix removed the outliers (`k_0094_3000`: at most
  0.022) and moved seed 3000's return by +0.025, inside the AdamW seeds' range; the AdamW runs had the same draws
  without outliers, so their results with the old sampler stay the baseline. An AdamW run with the fix was to
  follow if the fix had given Muon more than 0.05 (above 6.24); it was not run, and AdamW alone left the code on
  2026-12-01 (the tree `muon_fix` still has it).
- **500 B samples** (`k_0114_3000`, momentum 0.98, the cosine schedule over the 500 B, seed 3000; 3 h 32 min): final
  return 6.004, 0.35 above AdamW's 1 T seeds, level with AdamW's 2 T run (6.012, 13 h 18 min) and 0.26 below its
  own 1 T run (6.267); the 1 T Muon seeds pass 6.004 at 769 and 780 B (100-epoch means), the AdamW 1 T seeds never.
  Ending the schedule at 500 B was worth +0.60 (`k_0109_3000` had 5.40 over the 100 epochs before 500 B); AdamW
  gained +0.28 from ending at 1 T instead of 2 T.
- **500 B samples with the tuned kernels** (`k_0120_3000`: `k_0114_3000`'s command and seed with the code of commit
  c8c1548, job 12540, 3 h 33 min): final return 5.990 against 6.004, and the same on the way (100-epoch means
  before 100, 200, 300, 400 and 500 B: 3.92, 4.68, 5.27, 5.78 and 5.99 against 3.90, 4.70, 5.27, 5.77 and 6.00).
  The difference of 0.014 is what seeds differ by (the three 1 T seeds of the first defaults: 6.212 to 6.228): the
  tuned kernels, which are not bit-identical to the old ones, train the same. Its evaluations (jobs 12541 to
  12545) are the last column of the table under "Evaluations" below.
- **Fewer than 500 B samples** (user, 2026-12-01: "to see how many samples we actually need with the new muon to
  reach the old opengigaflow return"; the reference's run 0085 ended at 5.867 to 5.931 with 1 T, AdamW in this
  design at 5.633 to 5.686). `k_0120_3000`'s command, code (commit c8c1548), seed and node (`rtx-03`) with
  `train.total_timesteps` of 300, 200 and 100 B; the cosine schedule runs over each run's own length. The 300 B
  run's configuration is the default since 2026-12-04 (section 4.3).

  | Samples | Run | Duration | SPS (whole run) | Kept fraction | Final return | Against run 0085's seeds |
  |---|---|---|---|---|---|---|
  | 500 B | `k_0120_3000` (job 12540) | 3 h 33 min | 39.38 M | 0.346 | 5.990 | 0.06 to 0.12 above |
  | 300 B | `k_0117_3000` (job 12477) | 2 h 13 min | 38.01 M | 0.371 | 5.680 | 0.19 to 0.25 below |
  | 200 B | `k_0118_3000` (job 12478) | 1 h 30 min | 37.60 M | 0.383 | 5.421 | 0.45 to 0.51 below |
  | 100 B | `k_0119_3000` (job 12479) | 48 min | 35.64 M | 0.424 | 4.579 | 1.29 to 1.35 below |

  - **The reference's return needs about 410 to 455 B.** 300 B are not enough and 500 B are. The final return
    rises by 0.84 from 100 to 200 B, by 0.42 to 0.44 per doubling of the samples from 200 to 500 B and by 0.26 to
    0.28 from 500 B to the 1 T runs' 6.267, so along the logarithm of the samples between 300 and 500 B it meets
    run 0085's three seeds at 410, 435 and 455 B; a straight line in the samples says 420, 445 and 460 B. One seed
    per budget: the spread between seeds is measured only at 1 T (0.016 over three seeds, section 1.1), which would
    be 10 B here.
  - **300 B give AdamW's 1 T return:** 5.680 is inside the range of AdamW's three 1 T seeds in this design, with
    30 % of their samples and a third of the time (2 h 13 min against job 10770's 6 h 47 min). 200 B (5.421) are
    0.21 to 0.27 below them, 100 B (4.579) 1.05 to 1.11. In nuPlan the 300 B run is level with them too: 0.9066
    reactive and 0.8780 non-reactive against job 10770's 0.9063 and 0.8804, both inside the AdamW seeds' ranges
    (0.9035 to 0.9093 and 0.8739 to 0.8804), and 0.006 and 0.011 below the two 500 B runs in the reactive score.
    In self-play (96 infractions, 182,778 km per infraction against the AdamW seeds' 128,529 to 307,443) and
    AlpaSim (0.7338 against job 10770's 0.7427) it is level with them as well, in longest6 v2 it is below all
    three (61.57 DS against 64.97 to 76.41): the table under "Evaluations" below has the column and the details.
  - **A run's return at a mark does not tell what a run ending there reaches.** The shorter schedule is ahead at
    equal samples (100-epoch means before each mark; a row's last number is the run's final return):

    | Schedule over | 100 B | 200 B | 300 B | 500 B | 1 T |
    |---|---|---|---|---|---|
    | 100 B (`k_0119_3000`) | 4.58 | | | | |
    | 200 B (`k_0118_3000`) | 4.22 | 5.42 | | | |
    | 300 B (`k_0117_3000`) | 4.06 | 5.05 | 5.68 | | |
    | 500 B (`k_0120_3000`) | 3.92 | 4.68 | 5.27 | 5.99 | |
    | 1 T (`k_0109_3000`, the code before the kernel tuning) | 3.78 | 4.44 | 4.81 | 5.40 | 6.27 |

    Ending the schedule at a mark is worth +0.35 to +0.66 at 100 B, +0.37 to +0.74 at 200 B and +0.41 at 300 B
    over the tuned code's longer runs, and +0.59 at 500 B over the 1 T run.
  - **A shorter run is slower per sample:** its filter keeps more over the run (0.424, 0.383, 0.371 and 0.346 of
    the transitions with 100, 200, 300 and 500 B), so the update takes 2.43, 2.23, 2.19 and 2.06 s per epoch with
    the same 1.33 to 1.34 s of rollout (3.76, 3.57, 3.52 and 3.40 s per epoch; last 100 epochs 39.29, 42.05, 43.01
    and 45.56 M SPS).
  - The shorter runs trained as the longer ones did: largest `approx_kl` 0.0164 to 0.0165 (0.0170 in the 500 B
    run), entropy 1.31 to 1.32 at the end, score 0.705, 0.766 and 0.782 against 0.800
    (`experiments/scratch/muon_samples/marks.py` prints these and the marks). Their metrics are on the dev PC in
    `experiments/scratch/muon_samples/` (`<run>_metrics.jsonl`), their run directories in the cluster's project
    folder.
- **Evaluations** (section 1.2; all seed 3000; `k_0094_3000`'s from the tree `muon_fix`, `k_0109_3000`'s and
  `k_0114_3000`'s from `carl_gf`, `k_0120_3000`'s and `k_0117_3000`'s with the programs of commit c8c1548, whose
  evaluation code is `carl_gf`'s: the same network code in the CPU servers of nuPlan, CARLA and AlpaSim, and in
  `spc_eval` the tuned kernels):

  | Evaluation | AdamW 1 T: job 10770 (range of the three seeds) | Muon 0.95, 1 T (`k_0094_3000`) | Muon 0.98, 1 T (`k_0109_3000`) | Muon 0.98, 500 B (`k_0114_3000`) | Muon 0.98, 500 B, tuned kernels (`k_0120_3000`) | Muon 0.98, 300 B, tuned kernels (`k_0117_3000`) |
  |---|---|---|---|---|---|---|
  | nuPlan reactive | 0.9063 (0.9035 to 0.9093) | 0.9017 | 0.9174 | 0.9171 | 0.9123 | 0.9066 |
  | nuPlan non-reactive | 0.8804 (0.8739 to 0.8804) | 0.8649 | 0.8853 | 0.8922 | 0.8787 | 0.8780 |
  | longest6 v2 DS | 76.41 (64.97 to 76.41) | 68.75 | 70.19 | 64.43 | 67.76 | 61.57 |
  | Self-play km per infraction | 128,529 (128,529 to 307,443) | 564,025 | 257,296 | 148,706 | 211,538 | 182,778 |
  | Self-play lane-centre rate | 0.8241 | 0.8150 | 0.8190 | 0.8159 | 0.8269 | 0.8237 |
  | AlpaSim score | 0.7427 | | 0.7453 | 0.7307 | 0.7140 | 0.7338 |

  **The two 500 B runs are one recipe and seed trained twice:** `k_0120_3000`'s kernels differ from
  `k_0114_3000`'s in the last bits, which acts as another seed. They differ by 0.005 and 0.014 in nuPlan, 3.3 DS
  in longest6, a factor of 1.4 in km per infraction, 0.011 in the lane-centre rate and 0.017 in AlpaSim. Read
  every other difference of this table against that; for AlpaSim it is the first measurement of it.

  nuPlan is deterministic for a model and the reference's ten runs span 0.013 (reactive): 0.98's 500 B and 1 T runs are
  above every AdamW seed in the reactive score, the lowest by 0.003. In the non-reactive score the first two are
  (`k_0114_3000`'s 0.8922 above the reference's ten runs too, 0.8526 to 0.8864) and `k_0120_3000` is inside the
  AdamW seeds' range; 0.95's seed was just below AdamW's range in both. longest6 resolves about 5.5 DS: job 10770
  is the AdamW seeds' high end, 12 and 9 above the 500 B runs, the second of which is inside the AdamW seeds'
  range and the first just below it. What cost the first 500 B run its score does not repeat in the second: 24
  collisions with vehicles in the 108 route runs against 50 (the Muon 1 T run 34, job 10770 38) and 90.8 % of the
  routes completed against 87.9 % (91.3 % and 96.2 %). The second ran 14 red lights instead, at seven traffic
  lights and mostly in two of the three traffic seeds, where the other two Muon models ran none and job 10770's
  one. Self-play counts 69, 121 and 84 infractions for the 0.98 runs (counting errors 12, 9 and 11 %), all inside
  the AdamW seeds' range; 0.95's seed is far above it. In AlpaSim the 500 B runs are 0.012 and 0.029 below job
  10770, the second with a collision in more scenes (60 of 400 against 41; the 1 T run 50, job 10770 46) and with
  fewer incidents at fault (7.75 km per at-fault incident against 4.59; 5.28 and 5.83).

  So: 500 B of Muon are above 1 T of AdamW in training return (6.004 and 5.990 against 5.633 to 5.686) and in
  nuPlan's reactive score, above and inside its seeds' range in the non-reactive score, inside it in self-play,
  just below and inside it in longest6 (64.43 and 67.76 against 64.97 to 76.41) and 0.012 and 0.029 below job
  10770 in AlpaSim, where no AdamW seed range is measured. Muon's second 500 B pay in training return (+0.26 and
  +0.28). In the evaluations its 1 T run is ahead of both 500 B runs in longest6 (+5.8 and +2.4), self-play (1.7
  and 1.2 times the km per infraction) and AlpaSim (+0.015 and +0.031) and level in nuPlan, which is about as
  much as the two 500 B runs differ from each other. As with AdamW's 2 T run (section 1.3), most of the higher
  training return does not show beyond the evaluations' noise.

  **The 300 B run** (`k_0117_3000`, training return 5.680 against job 10770's 5.686) is level with AdamW's 1 T in
  every evaluation but longest6. nuPlan: 0.9066 and 0.8780 against job 10770's 0.9063 and 0.8804, inside the AdamW
  seeds' ranges; the reactive score is 0.006 and 0.011 below the two 500 B runs, which differ by 0.005. Self-play:
  96 infractions (counting error 10 %), 182,778 km per infraction, inside the AdamW seeds' range and between the
  two 500 B runs; lane-centre rate 0.8237 against 0.8241. AlpaSim: 0.7338, 0.009 below job 10770 and above both
  500 B runs, with a collision in 44 of the 400 scenes (job 10770 46) and 5.36 km per at-fault incident (5.83).
  longest6 v2: 61.57 DS (per-seed means 63.69, 58.81 and 62.20), 14.8 below job 10770, 3.4 below the lowest AdamW
  seed and 2.9 and 6.2 below the 500 B runs, where one evaluation resolves about 5.5 DS and the two 500 B
  trainings differ by 3.3. It collided with vehicles 60 times in the 108 route runs (job 10770 38, the 500 B runs
  50 and 24), stood blocked 24 times (the leaderboard's `vehicle_blocked`; job 10770 6, `k_0120_3000` 13),
  completed 85.3 % of the routes (96.2 %; 87.9 and 90.8 %) and ran one red light. So 300 B of Muon reach AdamW's
  1 T in training return, nuPlan, self-play and AlpaSim; in longest6 they are below job 10770 by more than the
  evaluation resolves, and below the lowest of the three AdamW seeds by less than that.
