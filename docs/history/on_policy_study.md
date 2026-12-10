# The on-policy study: one optimizer step per rollout against PPO

Moved out of `README.md` section 1.5 on 2026-12-09 as it stood. Nobody reads it by default: that section keeps the
verdict, this file the detail behind it (settings, runs, jobs, numbers, the user's words). Where the two differ,
the section is right. "Section N" in the text is a section by the number it had in `README.md`: the table at the top of `README.md`
says which file holds it.

# 1.5 One optimizer step per rollout against PPO

The on-policy study (user, 2026-11-26 to 2026-12-01; approval in section 9.2) asked whether full on-policy training,
one optimizer step per rollout, matches or beats job 10770's final return (5.686) in its wall-clock time (6 h 47 min
on 8 GPUs, the same model), and whether the advantage filter helps there. **It does not: per optimizer step
on-policy is ahead, per sample and per second it is behind, with either reward and either optimizer, so PPO
stays.** The best run with the GigaFlow reward (`k_0100_3000`) ended at 2.839 (4.20 goals per episode against
6.80). With the CaRL reward and Muon (`k_0106_3000`) it ended at 6.77 goals, level with job 10770 at 2.6 times its
off-road and 2.2 times its collision rate, and behind PPO with the same reward and optimizer (`k_0105_3000`: 7.33
at the same wall time, 8.25 at its end). No on-policy run was evaluated (user, 2026-11-29: "lets focus on getting
the CaRL like reward right first"). Where the runs, trees and scripts are: section 9.4.

- **Setting.** `train.update_epochs=1` and `train.minibatch_size` = `train.max_minibatch_size` = the rollout's rows
  per GPU, so the kept rows form the one minibatch (`src/ppo/ppo_epoch.cpp`) and the PPO clip and the value clip are
  inert (ratio 1). "Filter off" is `train.adv_filter_threshold_scale=1e-9`: it drops only each rollout's last step,
  which the reference's GAE convention gives advantage 0. Seed 3000, 128 workers per GPU, the horizon T
  (`train.bptt_horizon`) as named; actions sampled as in job 10770, without the sampler fix of section 7 (the clip
  fraction stayed 0, so the rare draw of 0 cannot have blown up a step). Final return: the mean of the last 100
  epochs (the CaRL runs in their own units); goals per episode at the end (the CaRL runs: 15-minute means).

  | Run | Setting | Samples, wall time, SPS | Final return | Goals per episode |
  |---|---|---|---|---|
  | `k_0089_3000` | T 4, filter off, learning rate 1e-4, entropy coefficient 0.05 | stopped at 1.0 h | -0.37 at 1 h (job 10770: 2.69) | 0 |
  | `k_0090_3000` | as `k_0089` at entropy 0.03 | stopped at 2.45 h, 48 M SPS | -0.33 (last 30 minutes) | 0 |
  | `k_0092_3000` | as `k_0090`, the entropy coefficient falling linearly from 0.04 to 0.01 | 1.08 T, 6.34 h, 47 M SPS | -0.220 | 0.05 |
  | `k_0093_3000` | T 32, filter off, learning rate 3e-4, entropy 0.03 | 1.05 T, 6.30 h, 46 M SPS | 0.439 | 1.25 |
  | `k_0095_3000` | as `k_0093` at learning rate 6e-4 | 1.12 T, 6.77 h, 46 M SPS | 0.859 | 1.77 |
  | `k_0096_3000` | as `k_0093` with the threshold filter (0.01) | 1.4 T, 6.16 h, 63 M SPS | 2.019 | 3.29 |
  | `k_0100_3000` | as `k_0096` at learning rate 6e-4 | 1.4 T, 6.10 h, 63.8 M SPS | 2.839 | 4.20 |
  | job 10770 | PPO: the new defaults of section 1.1 | 1 T, 6 h 47 min, 41.25 M SPS | 5.686 | 6.80 |
  | `k_0103_3000` | `k_0100` with the CaRL reward (strengths up to 0.5) and 2.0 T scheduled | 1.43 T, stopped at 6 h 47 min, 58.9 M SPS | 3.41 (CaRL units) | 4.74 |
  | `k_0106_3000` | `k_0103` with Muon and the overspeed and wrong-way strengths at 0.9 (as `k_0105_3000`), 1.45 T | 1.45 T, 6 h 47 min, 60 M SPS | 4.94 (CaRL units) | 6.77 |

- **Standing still.** At learning rate 5e-4 the policy collapsed in every shape (entropy from 2.48 to 0.0 to 0.3
  within 63 steps; job 10770: 1.60 after 63 epochs, about 2,400 steps): with Adam every step moves each weight by
  about the learning rate, and on-policy nothing like the PPO clip stops steps that keep pointing the same way. At
  1e-4 to 1e-5 every shape, T 4 to T 128, learned to stand still within 1 to 5 minutes (speed 0, episodes to the
  1,200-step limit, return about -1.36; job 10770 +0.13 at 20 minutes): a smaller step delays the stop, a longer
  rollout does not prevent it. It is a local optimum of the objective the trainer optimizes, not a biased gradient
  (`onpolicy_diag_T16_lr1e-4_ent0.02`: T 16, learning rate 1e-4, entropy 0.02, filter off; 1-minute means):

  | Minute | Speed | Episode length | `environment/episode_return` | `losses/value_mean` (the critic) | Correct value of standing |
  |---|---|---|---|---|---|
  | 1 | 1.43 | 16 | -0.81 | -1.79 | |
  | 2 | 0.20 | 563 | -1.02 | -1.31 | |
  | 3 | 0.00 | 1,175 | -1.39 | -1.09 | -1.19 |
  | 4 | 0.00 | 1,199 | -1.37 | -1.11 | -1.15 |
  | 10 to 18 | 0.00 | 1,199 | -1.36 | -1.10 to -1.12 | -1.13 |

  The correct value of standing is the reward per step (about -0.00113, mostly the lane-centre term) divided by
  1 - gamma, as every episode runs to the time limit, where the value is bootstrapped. The critic has it right the
  moment the agents stop, and it rates driving with random steering worse (-1.79): by the trainer's objective the
  stop is an improvement, so a faster-learning critic (which the user had approved if the test showed a lag) would
  have nothing to correct and was not built. The logged return says the opposite because it counts something else:
  a crash (collision or off-road, 1.5 each) stops an agent for good, a scenario resets once 40 % of its agents have
  crashed (`env.inactive_agent_threshold: 0.4`), and the agents still driving are then truncated; the logged return
  stops counting them, the objective adds their value, the crash they would still have had. Per episode, standing
  costs -1.36 (lane centre -1.07, charged at speed 0 too; off-road -0.24 before the stop), driving at random -0.75
  (off-road -0.48, collision -0.18); goals pay about +0.005 in both. PPO's way out is to learn to steer before the
  brakes commit: job 10770 slowed down too (speed 0.64 at 10 minutes) and found lane keeping and goals from 10
  minutes on. Braking is right in every state, so every row's gradient agrees on it, while steering depends on the
  state; with about 40 steps per rollout PPO learns to steer in time, one step per rollout commits to the brakes
  first. A stopped policy stays stopped: the entropy settles at ln 3 = 1.09 (the longitudinal choice fixed, the
  steering uniform, which does nothing at speed 0). CaRL (arXiv 2504.17838, Sec. 3 and Table 3) reports the same
  trap for Roach's summed reward at 4 times larger minibatches with 4 times fewer iterations, while its own reward
  kept improving; hence the CaRL reward of section 1.3, with which this setting neither stood still nor learned in
  20 minutes (`carl_diag_T16_lr1e-4_ent0.02`: 0.006 goals per episode throughout, episodes of 16 to 18 steps).
- **The entropy coefficient holds the stop off, at a cost.** At `train.ent_coef` 0.03 to 0.05 no training stood
  still (0.02 and below did, and so did larger steps at T 4: 3e-4 and 1e-3 at 0.03), but every setting from 3e-5 to
  3e-4, T 4 to T 64, with or without the filter, first sat on a plateau near -0.35: the agents did not learn to stay
  on the road (off-road about 0.33 against 0.17 for job 10770 at 10 minutes, episodes of 25 to 70 steps) and reached
  no goals. T 4 at 1e-4 never left it (`k_0090`, `k_0092`, also with the coefficient falling to 0.01); T 32 took off
  after about 2 hours (`k_0093`). A reading: in PPO the clip ends a row's policy gradient after the first few of the
  rollout's many optimizer steps, while the entropy term acts in all of them, so 0.01 weighs far more there than in
  one unclipped step.
- **What helped** (GigaFlow reward): the horizon T 32 instead of T 4 (`k_0093`, the first to take off); twice the
  learning rate, 6e-4 (`k_0095`, +0.42); the threshold filter at 0.01 (`k_0096`, +1.58), which trains 30 to 35 % of
  a rollout's rows instead of 66 to 70 %, so the update takes 0.18 to 0.22 s instead of 0.37 to 0.42 s and the run
  makes 1.9 to 2.0 optimizer steps per second instead of 1.3 to 1.4; both together (`k_0100`, 2.839). An epoch at
  T 32 on 8 GPUs (33.5 M rows) is the rollout, 0.32 s, then the update, about 17 ms plus 0.57 s times the share of
  the rollout's rows it trains.
- **Per optimizer step ahead, per second and per sample behind** (optimizer steps counted as `train.update_epochs`
  times the minibatches the kept rows fill, at least one): at 20,000 steps `k_0100` had 2.29 goals per episode
  against job 10770's 0.65, and `k_0103` 3.07 against `k_0101`'s 0.38 (CaRL reward); PPO reaches the on-policy runs'
  final goals only after about 100,000 steps. So an on-policy step, on about 4 times PPO's rows (all kept rows of a
  33.5 M-row rollout, about 13 M, against minibatches of 3.1 M), is worth 2 to 4 PPO steps, but PPO makes 45 to 55
  steps per rollout, 13.8 to 14.1 per second, and the on-policy runs 1.8 to 1.9 per second: 7 to 8 times fewer. Per
  second, at 360 minutes: 4.21 goals against 6.72 (GigaFlow reward) and 4.50 against 7.59 (CaRL). Per sample, at
  0.6 T: 2.09 against 6.16 and 2.75 against 7.09.
- **The take-off comes after a number of optimizer steps, not of samples or minutes.** Every run that took off
  reached 0.1 goals per episode after 7.4 k to 16.1 k AdamW steps (job 10770 12.0 k, `k_0101` 16.1 k, `k_0093`
  11.8 k, `k_0095` 9.1 k, `k_0096` 10.1 k, `k_0100` 7.4 k, `k_0103` 9.2 k): within a factor of 2.2, against 11.6 in
  minutes (12 to 139) and 12.8 in samples (31 to 397 B). Doubling the learning rate saved 21 to 27 % of the steps,
  the threshold filter 14 to 19 %; the reward, the rows per step (PPO 3.1 M, on-policy 1.3 M to 32 M), the entropy
  (`k_0103` took off at 2.0 to 2.1, `k_0101` at 0.9 to 1.5) and the critic (with the CaRL reward its explained
  variance rose from about 0 to 0.9 over the first 8,000 steps) moved it within that factor. Muon needs 1.5 to 2.1
  times fewer steps, with either reward and in either regime:

  | Run | Optimizer, regime, reward | Goals 0.1 | Goals 1.0 |
  |---|---|---|---|
  | job 10770 | AdamW, PPO, GigaFlow | 12.0 k, 12 min | 21.7 k, 22 min |
  | `k_0087_3000`, `k_0094_3000` (Muon study) | Muon 0.4, PPO, GigaFlow | 8.2 k and 7.3 k, 8 and 7 min | 11.6 k and 10.8 k, 12 and 11 min |
  | `k_0101_3000` | AdamW, PPO, CaRL (strengths up to 0.5) | 16.1 k, 24 min | 27.6 k, 36 min |
  | `k_0105_3000` | Muon, PPO, CaRL (overspeed and wrong way up to 0.9) | 7.8 k, 10 min | 16.2 k, 19 min |
  | `k_0111_3000` | Muon, PPO, CaRL (up to 0.9) with GigaFlow's penalties | 5.3 k, 6 min | 10.0 k, 12 min |
  | `k_0103_3000` | AdamW, on-policy, CaRL (up to 0.5) | 9.2 k, 66 min | 11.9 k, 93 min |
  | `k_0106_3000` | Muon, on-policy, CaRL (up to 0.9) | 5.4 k, 43 min | 6.3 k, 52 min |

- **After the take-off the gap stays.** From 1 to 4 goals per episode, PPO against on-policy with the same reward
  and optimizer took 53 against 174 minutes (GigaFlow reward, AdamW: job 10770, `k_0100`), 34 against 177 (CaRL,
  AdamW: `k_0101`, `k_0103`) and 17 against 44 (CaRL, Muon: `k_0105`, `k_0106`): 2.6 to 5.2 times the wall time,
  0.26 to 0.53 of the steps, 4.5 to 10 times the samples. The whole curve is stretched by the step rate, not only its
  start. Muon's saving in steps holds after the take-off too (1 to 4 goals: 18.9 k against 48.3 k steps with the
  GigaFlow reward, `k_0094` against job 10770; 16.4 k against 32.5 k with the CaRL reward), and with the CaRL reward
  it shrank the on-policy run's lag behind PPO at equal wall time from 40 to 8 % in goals (CaRL runs: 15-minute
  means):

  | Minute | job 10770 | `k_0101` | `k_0105` | `k_0111` | `k_0103` | `k_0106` |
  |---|---|---|---|---|---|---|
  | 60 | 3.27 | 2.84 | 4.58 | 5.67 | 0.03 | 1.04 |
  | 120 | 4.59 | 4.39 | 6.08 | 6.50 | 1.75 | 4.46 |
  | 240 | 5.95 | 6.24 | 7.00 | 7.51 | 3.66 | 6.21 |
  | 403 to 407 | 6.80 | 7.85 | 7.33 | 8.63 | 4.74 | 6.77 |
  | end (minute) | 6.80 (404) | 8.09 (483) | 8.25 (503) | 8.83 (456) | 4.74 (405) | 6.77 (403) |
  | off-road, collisions at the end | 0.015, 0.074 | 0.028, 0.131 | 0.024, 0.126 | 0.017, 0.087 | 0.067, 0.199 | 0.040, 0.163 |

  Part of `k_0106`'s lead over `k_0103` is the schedule (`k_0106`'s ran out at the stop, `k_0103`'s stood at 19 % of
  its start), but at 240 minutes, with the learning rates at 36 and 60 % of their starts, it is 6.21 against 3.66.
- **The CaRL reward on-policy.** With `k_0100`'s setting the threshold filter first kept only 2 to 6 % of the rows
  (the CaRL reward's advantages are near zero away from goals; `k_0100` 44 to 61 %), so `k_0102_3000`, that setting
  with 1.55 T scheduled, would have ended after about 5 h and was stopped after 16 minutes for `k_0103` with 2.0 T.
  `k_0103` drove from the first minutes, but first learned to stay on the road while driving backwards (reverse
  share 0.95 at 15 minutes, 0.80 at 60, 0.03 at the end: reversing costs only through a goal's factor, and goals
  were rare), its entropy stuck near 2.1 at the coefficient 0.03 (`k_0101` 1.39: the entropy term outweighs the
  sparse reward's gradient); it took off at 70 to 90 minutes, like `k_0100`. The normalized AdamW step
  m/(sqrt(v)+eps) over all 2-D weights at the end (the Muon study's `adam_update_rms.py`) was 0.264 for `k_0103`,
  0.336 for `k_0101` and 0.39 for job 10770, so Muon's step 0.4 is about 1.5 times the on-policy AdamW step.
- **Not run:** the step-rate test, `k_0103`'s setting with 8.4 M rows per step (T 32 with 32 workers, or T 8 with
  128), about 5 to 8 steps per second; by the counts above it would take off at 11 to 18 minutes with Muon instead
  of `k_0106`'s 43, if a step on a quarter of the rows keeps about its worth. Queued as `k_0115_3000` (T 32, 32
  workers), it did not start before the study's deadline, and the user dropped it (2026-12-01).
