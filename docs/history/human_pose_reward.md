# A reward for being where the human is (`env.human_pose_reward`)

A log, moved out of `README.md` section 12 on 2026-12-09 as it stood: what was tried and found, in the order it was
written, with job numbers and the user's words. Nobody reads it by default. What holds now is in `README.md` (results
in section 1, options and defaults in section 4, decisions in section 11, what is open in section 12); where the two
differ, `README.md` is right. "Section N" in the text is a section by the number it had in `README.md`: the table at the top of `README.md`
says which file holds it. "Section 12", "this section",
"above" and "below" that point beyond an item mean the other files of this folder, which its `README.md` lists in
the order they had. Add to the log as the work goes on.

- **A reward for being where the human is: the full run `k_0154_1000` is training** (user, 2026-12-09, section 11; the option
  is `env.human_pose_reward`, section 4.2 and `sim/README.md`, "The human's pose in log replay"; off by default).
  - *The run* (submitted 2026-12-09 13:51 on the user's word of that day, section 9.2): `k_0151_1000`'s command (the defaults,
    300 B samples, seed 1000, 7 ranks) with `env.human_pose_reward=0.01`, the two radii at 2 m and
    `env.human_pose_critic_inputs=pose` (both defaults), on `rtx-06`, the node `k_0151_1000` trained on. Job 14694 with nuPlan
    reactive and non-reactive and self-play on 7 shards inside it; longest6 v2 and AlpaSim are jobs 14695 and 14696 behind it.
    Started 13:52; at epoch 58 the replay egos' share is 0.34 and the reward 0.042 per episode.
    wandb group `human_pose`, tag `nuplan90_nurec10_human_pose_0p01_300b_7gpu`. Compare with `k_0151_1000` (section 1.2).
    **It runs from uncommitted code:** the scratch tree `experiments/scratch/trees/human_pose` in the cluster's project folder
    (commit 72801ee with the dev PC's working tree of 12:56 as one patch, 46 files equal by sha256; scripts and patch in
    `experiments/scratch/human_pose_run/` on both machines). Its check job 14691 built it with no warning, passed the whole
    suite and trained three epochs of the command (with 0.025 per second: the rate was chosen after it). Once the change is
    committed and pulled and the run's evaluations have ended, the tree is no longer needed; deleting it is the user's to do
    or to approve.
  - *How the local tests were made* (`experiments/scratch/human_reward/`: `arm.sh`, `split_arm.sh`, `summary.py`, `compare.py`,
    `ends.py`). An arm continues `k_0151_1000`'s final model for 250 epochs at a constant learning rate of 1e-4 on the dev PC
    (9 minutes) and then plays 8,000 nuPlan replay episodes on the CPU, the same scenarios and seeds for every arm. "Share" is
    what the 2 m cone pays as a share of its maximum (1: always at the logged pose), "+-" the standard error over the scenarios
    of an arm's difference to the control, scenario by scenario. One seed per arm; the second control seed shows what that is
    worth. **The dev PC's store has 200 nuPlan scenarios, so an arm is played on the scenes it trained on**, and 250 epochs on
    them change a model by themselves: the control ends 49 of 8,000 episodes with an infraction where `k_0151_1000`'s untouched
    model ends 98, and its share is 0.039 +- 0.012 lower (0.203 against 0.242). What generalises is the split below.

    | Arm | Rate per second | Value-head columns | Share in the plays | Ego's path over the human's | Median distance after 6 s, at the log's end | Replay speed in training (m/s) | Replay goals per episode | Explained variance | `MFU_train` (%) |
    |---|---|---|---|---|---|---|---|---|---|
    | control, seed 1000 | off | | 0.203 | 1.41 | 7.0 m, 24.2 m | 6.92 | 0.411 | 0.9846 | 51.1 |
    | control, seed 2000 | off | | 0.208 (+0.006 +- 0.011) | 1.42 | 7.2 m, 23.0 m | 7.02 | 0.417 | 0.9847 | 51.2 |
    | the velocity bonus's rate | 0.0025 | pose | 0.226 (+0.023 +- 0.012) | 1.46 | 6.7 m, 24.2 m | 7.07 | 0.418 | 0.9840 | 49.1 |
    | **the full run's** | 0.01 | pose | 0.274 (+0.071 +- 0.013) | 1.40 | 6.0 m, 23.4 m | 6.82 | 0.405 | 0.9851 | 49.1 |
    | ten times the bonus | 0.025 | pose | 0.334 (+0.132 +- 0.015) | 1.34 | 2.9 m, 16.6 m | 6.55 | 0.390 | 0.9866 | 48.6 |
    | the same, a flag only | 0.025 | flag | 0.333 (+0.131 +- 0.015) | 1.39 | 3.1 m, 17.6 m | 6.91 | 0.419 | 0.9844 | 49.3 |
    | the same, no columns | 0.025 | none | 0.327 (+0.124 +- 0.015) | 1.39 | 3.6 m, 17.8 m | 6.82 | 0.409 | 0.9850 | 51.2 |
    | 10 m along the road | 0.025 | pose | 0.335 (+0.133 +- 0.013) | 1.31 | 2.3 m, 9.6 m | 6.56 | 0.399 | 0.9867 | 48.7 |

  - *What they show.*
    - **The reward works, in proportion to its rate:** +0.023, +0.071 and +0.132 of share at 1, 4 and 10 times the velocity
      bonus's rate, against +0.006 between the two controls. At the bonus's rate little is to be seen after 250 epochs: over
      the horizon of the advantage estimate the reward is then at most 0.015, a tenth of what the advantage filter keeps a
      row for (1 % of the largest advantage, 0.15).
    - **A part of it is the scenes it trained on, a part is not** (`split_arm.sh`: trained on 150 of the 200 scenarios, played on
      the 50 others, at 0.025 with the pose columns against a control trained the same way): on scenes never seen the share
      rises by 0.064 +- 0.025 (0.198 to 0.262), on the trained ones by 0.154 +- 0.017; the ego's path over the human's falls
      from 1.36 to 1.26 on the unseen scenes and the median distance at the log's end from 16.5 m to 7.4 m. So about 40 % of
      the closeness carries over, mostly as the human's pace. The full run trains on 169,726 nuPlan scenarios, where no
      log can be learned by heart: expect the smaller number. (The unseen scenes also show what this recipe costs: both arms
      fail whole scenes they were not trained on, the control 612 of 4,000 episodes and the reward's arm 372, per scenario
      -0.057 +- 0.027. Read that as no harm, not as a gain.)
    - **Which columns the value head gets does not change how close the ego comes** (0.334, 0.333, 0.327 at 0.025), but at that
      rate the arms with the human's pose are the ones that slow towards the human's pace (6.55 and 6.56 m/s; flag 6.91, no
      columns 6.82, controls 6.92 and 7.02; the split's pair 6.66 against 7.30) and whose critic explains more (0.9866 and
      0.9867; flag 0.9844, no columns 0.9850, controls 0.9846 and 0.9847). That fits the user's guess that the pose is a
      second pull on the policy; it is three arms against two, one seed each. The flag alone does nothing the arm without
      columns does not do.
    - **The columns cost 4 % of the update on the dev PC:** `MFU_train` is 51.1 to 51.2 % in the four arms without them (the
      split's control included) and 48.6 to 49.3 % in the six with them (49.1 to 49.2 in the three that trained with nothing
      else running). The rollout is unchanged there, and so is the arm with the reward and no columns: the reward itself
      (a few products per replay ego and step) costs nothing that shows.
      **On the cluster it is more: `k_0154_1000` runs 7 % slower than `k_0151_1000`** on the same node over the same epochs
      (20 to 62, the same kept fraction of 0.418): 20.8 M against 22.4 M SPS, the update 3.15 s against 2.89 s (+9 %), the
      rollout 2.46 s against 2.36 s (+4 %, its GPU time 1.75 s against 1.68 s).
      **Where it goes** (user, 2026-12-09: "Why is it so much slower"; job 14698, one RTX PRO 6000, the run's command for 8
      epochs with `none` and with `pose`, the GPU stages of epoch 4, `runtime.profile_interval_epochs`; `stages.py`): a
      minibatch of 393,216 rows takes 57.4 ms instead of 53.3 ms (+7.7 %), in five stages. With value-head-only columns the
      shared network's two heads compute one after the other instead of side by side (`shared_heads_side_by_side`,
      `src/policy/README.md`), and most of the time is that, not the columns:

      | Stage, ms per minibatch | `none` | `pose` | What it is |
      |---|---|---|---|
      | backward trunk output sum | 0 | 1.53 | the two heads' gradients of the trunk's output added in a pass of its own; only with separate heads |
      | backward head input gemm | 1.47 | 2.68 | two products for those gradients instead of one kernel for both; the columns play no part |
      | forward head | 1.16 | 2.00 | two first-layer products, each reading the trunk's output (805 MB), and the columns' product |
      | backward head weight gemm | 1.18 | 1.75 | two weight-gradient products instead of one, and the columns' weight gradient |
      | prepare encoder inputs | 1.30 | 1.58 | gathering the columns from the rows |

      So 2.7 of the 4.1 ms are separate heads alone, 0.3 ms the columns alone, and 1.4 ms both. No trunk product ran twice
      (3 calls per minibatch in both). A rollout's inference call takes 4.84 ms instead of 4.71 ms (+2.7 %: the heads
      0.68 ms against 0.59 ms). The dev PC's table has the same five stages (17.05 ms against 16.09 ms at 98,304 rows).
    - **At ten times the bonus the reward is no longer small:** 0.144 per replay episode beside 0.39 to 0.42 for the goals
      and 0.033 for the velocity bonus; goals fall by 5 % and the speed by 0.4 m/s. At 0.01 it earns 0.048 per episode,
      the size of the velocity bonus, and goals (0.405 against 0.411 and 0.417) and speed are at the edge of what two
      controls differ by. That is why the full run has 0.01: the smallest rate with a plain effect here, and a full
      training gives it 300 B samples instead of 250 epochs.
    - **Infractions and self-play: nothing to tell at this size.** Replay infractions per agent in training are 0.0044 to
      0.0068 over the arms (controls 0.0050 and 0.0054), the training's self-play score 0.625 to 0.649 (controls 0.635 and
      0.658). In the plays three scenes hold about half of the infraction ends (scenarios 152, 196 and 25: 23 of the
      control's 49), so the arms' counts (17 to 49 of 8,000) say little.
    - **Corners instead of centres cost nothing:** within 2 m the mean corner distance and the centres' distance differ by 3
      to 4 mm in the median, since an ego that close has the human's heading (`shapes.py`).
    - **The 10 m radius along the road** keeps the ego with its human for longer (9.6 m apart at the log's end against 16.6 m)
      but had 8 times the control's red-light rate in training (0.0025 against 0.0003) and 12 red-light episodes of 8,065
      in a play against 2. In the recorded play 17 of its 38 infraction ends are in one scene, scenario 25 (5 of the
      control's 49), 10 of them with the ego creeping at 0.3 to 0.8 m/s, 1.5 to 1.6 m in front of its standing human. That
      reads as waiting where the human waits and rolling over the stop line; the recording does not hold the infraction's
      kind, so it is a reading. One scene of 194, not looked into further; the user asked for 2 m, and the run has 2 m.
  - *Open:* the run's result; everything above is one seed per arm on 200 scenarios. If the run shows nothing, 0.025 is the
    next rate (the effect there is plain, at the price above). The pose columns' 7 % of a run's speed: `none` came as
    close to the human in the local test without them; keeping them for good would mean two heads that run side by side
    with the extra columns (the fused first-layer product without its ReLU, then one kernel that adds the columns'
    product to the critic's half and applies the ReLU; the backward pass of the trunk's output does not see the columns
    and can stay the fused one). Not built: the run's result decides first whether the option stays.

- **`k_0154_1000`'s return dips from epoch 2,189 on: a replay scene's value ran away, and the filter starved the update**
  (user, 2026-12-09: "154 seemed to dip surprisingly at the end of training can you look into it?"; training ended 17:14,
  2,555 epochs; scripts, metrics and dumps in `experiments/scratch/k0154_dip/` on the cluster and on the computer
  `jaeger-home`).
  - *What the log shows* (`metrics.jsonl` of the run and of `k_0151_1000`; `dip.py`, `onset.py`, `maxadv.py`). Until epoch
    2,188 the two runs are level (100-epoch means at 2,055: return 5.155 and 5.052, kept fraction 0.196 and 0.251). From
    2,189 on `losses/ema_max` jumps every few epochs. It is the mean over the 7 ranks of each rank's running largest
    |advantage| (`adv_filter_ewma_beta` 0.25), so an epoch's own mean is (ema - 0.75 x the epoch before) / 0.25: 45 at
    2,189, 74 at 2,198, 107 to 125 from 2,300 on, against 17 to 22 in every epoch of `k_0151_1000`. One rank alone then
    has a row of about 45 x 7 - 6 x 18 = 207, later 400 to 760. The threshold is 1 % of that rank's running maximum and
    every rank trims to the rank that keeps least (`ppo_epoch.cpp`), so one row cuts all ranks: kept fraction 0.019 at
    2,189, 0.023 to 0.032 over the last 300 epochs (0.25 in `k_0151_1000`). With it: value loss 0.21 to 2.2 and 2.8,
    critic gradient norm 2.8 to 48 and 87, `losses/value_mean` 4.37 to 2.6 (4.76), self-play return 5.19 to 4.84 and
    4.91 (5.28), goals 6.08 to 5.6 and 5.7 (6.27), speed 5.48 to 5.15 and 5.22 m/s (5.63), replay collisions per agent
    0.0090 to 0.0151 (0.0086), replay goals 0.435 to 0.42. Smaller forerunners from epoch 1,872 (an epoch's mean 26 to
    37, one rank's row 75 to 150).
  - *What the rows are* (job 14721, one GPU on `rtx-01`, 4 min: the run's tree copied to
    `experiments/scratch/trees/k0154_dip` with a debug-only dump in `src/ppo/ppo_epoch.cpp`, `SPC_DEBUG_TOP_ADV`; six
    rollouts of rank 0 with the final model at a learning rate of 1e-9, and the same with `k_0151_1000`'s model; the
    dump's file is `ppo_epoch.debug.cpp`, the job `dump.sbatch`, the output `run_14721_<run>.log`). In `k_0154_1000`'s
    model 3,250 to 3,850 of a rollout's 4.13 M valid replay rows have a value above 30 and 180 to 740 one above 100,
    the largest 596 to 624; in `k_0151_1000`'s none is above 30 (largest 28 to 30). Self-play rows are alike in both
    (largest value 16.5 to 19). The rows above 500 are passes of one scene (three agents of one rollout show the same
    path): the value is 544 at the first step and 608 at the last with rewards of 0.000 to 0.004 a step, and the log's
    end pays 0.999 x 608 = 607.4, which is that value's only source. So it is the mechanism of 2026-12-07
    (`log_replay.md`, "Why so few transitions: the critic's values in NuRec's scenes": "nothing holds that value"),
    grown to four times the 154 found then. Such a pass has advantages of 30 to 55 in every rollout (5 to 14 rows above
    30 per rank), and a pass that ends early loses the whole value, which is the rows of several hundred. The scene was
    not identified. 3 to 11 passes above 100 in a rollout's 62,000 replay episodes is how often one or two NuRec scenes
    come (a rank passes each about 4 times a rollout, a nuPlan scene 0.3 times): an inference from the count.
  - *The signature is not new with the reward.* The same computation over every run directory left on the cluster
    (`experiments/k_01*/metrics.jsonl`): no epoch with a mean above 30 in any run without log replay (`k_0116` to
    `k_0122`) nor in the log-replay runs `k_0125` to `k_0127`, `k_0131`, `k_0151` and `k_0153` (finite episodes); 1 to
    6 epochs in `k_0129`, `k_0137`, `k_0139` and `k_0147`; but 36 in `k_0128_1000` (largest 42), 183 in `k_0130_1000`
    (56), 184 in `k_0148_1000` (67, from epoch 1,256), 495 in `k_0124_1000` (56, from 1,801), 111 in `k_0124_3000`
    (197), nearly all of `k_0123_1000` (111) and of the 100 B runs `k_0133`, `k_0134` and `k_0150` (675). `k_0123` and
    the two `k_0124` replay nuPlan alone, so NuRec is not needed for it. The damage goes with the size: `k_0148_1000`
    ends with a kept fraction of 0.094, a value mean that stays at 4.1 and a return of 5.169 (`k_0151` 0.259, 4.76,
    5.283); `k_0124_1000` dips as this run does, smaller (kept 0.22 to 0.052, value mean 4.4 to 3.2, return 4.00 to
    3.48, then back to 3.72). `k_0154_1000` is the worst of the 300 B runs. Only the signature was compared: a scene's
    value itself was looked at in `k_0128_1000` (2026-12-07) and here, and those runs may have other sources of large
    advantages. Whether the reward or its value-head columns make a run-away likelier cannot be told from one run:
    each pass of a scene starts at the human's pose (share 1), and the columns give the critic one more way to tell a
    scene's steps apart.
  - *Why the value mean and the driving fall* is a reading: with 2 to 3 % kept, the update sees only the largest
    advantages, which outside the run-away scene are crashes (the top rows of `k_0151_1000`'s rollouts are all
    negative), so critic and policy learn from losses alone; the mean value of self-play rows is 2.3 to 2.6 in the
    final model where `k_0151_1000`'s has 4.3 to 4.5, at returns of 4.9 and 5.3.
  - *The evaluations so far measure the damaged model*, since only the final model is kept: nuPlan 0.9320 reactive and
    0.9199 non-reactive (`k_0151_1000` 0.9382 and 0.9309; ego progress 0.909 and 0.937 against 0.927 and 0.947),
    self-play 87,435 km per infraction with 45 infractions (104,181 km, 42), 35.9 goals an episode (40.2), 6.55 m/s
    (7.29), lane-centre rate 0.809 (0.840). longest6 v2 and AlpaSim (jobs 14695 and 14696) were waiting for a node at
    17:40. So the run does not answer whether the reward helps. Before the dip (epochs 2,055 to 2,154) its training
    metrics are `k_0151_1000`'s or slightly better: self-play return 5.155 against 5.052, replay infractions per agent
    0.0134 against 0.0146, replay lane-centre rate 0.646 against 0.628, replay return without the new reward 0.307
    against 0.303; `log_replay/human_pose_share` is 0.26 from epoch 1,755 to the end.
  - *Nothing was changed by this item* (remedy (2) followed the same day, next item). What would stop it, each the
    user's call: (1) an end of the log that does not pay the
    critic's own value (finite episodes, on hold since 2026-12-08, `highway_130.md`; this run is a measured cost of the
    present end); (2) a bound on the value paid at a truncation; (3) a filter threshold that one row cannot set (a
    quantile instead of the maximum, or each rank trimming by its own count). (2) and (3) treat the symptom: the scene's
    value still has no anchor. The scratch tree `experiments/scratch/trees/k0154_dip` (573 MB with its build) is no
    longer needed once this is settled.
- **A bound on the value paid at a truncation: `extensions.truncation_value_max`, and the full run `k_0155_1000` with 30**
  (user, 2026-12-09, asked which value: 30; then "ok add that as a configurable value and option. Turn it on and rerun
  154 with that option. We need to be careful as that number would need to be changed potentially as we change the
  reward in the future so note down this warning").
  - *The option.* A truncated, non-terminal step pays `gamma * min(V, bound)` instead of `gamma * V`
    (`rollout_step_kernel`, `src/gpu/kernels/ppo.cu`); the stored value and the critic's target elsewhere are unchanged,
    so a run is bit-identical while no value exceeds the bound. Null (off) by default: "turn it on" was read as on in
    the run, the default being the user's word after the result (`docs/decisions.md`).
  - *Why 30.* With the default rewards a healthy run pays at most 16 to 19 on self-play rows and 28 to 30 on replay rows
    (`k_0151_1000`, job 14721), and `k_0154_1000`'s scene had 544 to 608. 30 leaves the healthy values alone and caps
    what one scene can feed itself at 30 instead of nothing. It treats the symptom: the scene's value still has no
    anchor below 30.
  - *The warning the user asked for* (the number is in units of reward and has to be chosen again when the rewards,
    their normalization or `train.gamma` change) is at the option in `src/config/trainer_config.hpp`, at the rewards in
    `sim/sim_env_config.h`, in `docs/training.md` section 4.2, `docs/decisions.md`, `src/config/README.md` and
    `src/ppo/README.md`, and the trainer prints it at start-up when `env.reward_goal`, `env.reward_mode`,
    `train.normalize_rewards` or `train.gamma` differ from what 30 was chosen for (`config_truncation_value_max_text`).
  - *Checks* (this computer has no build, so all on the cluster, one GPU each, `low`): two trees in
    `experiments/scratch/trees/`, `truncation_bound` (`k_0154_1000`'s tree `human_pose` plus the option: the run's code)
    and `head_truncation_bound` (commit 39bbfb9 plus the option: the repository's version). Jobs 14725 and 14726 did
    not build (`-Werror=missing-field-initializers`, the new field in the kernel test's initializer); 14727 and 14728
    failed the new trainer test, whose tiny run has only negative values, so an upper bound never bound (the test now
    runs with non-negative rewards and asserts a positive value mean; quick job 14732); 14728 also failed
    `test_wandb_run_data`, which commit 39bbfb9 fails without this change (the wandb goldens still had 300 B
    `total_timesteps`; regenerated with `tools/make_wandb_golden.py`). Jobs 14733 (run tree) and 14734 (repository
    version) passed: 0 warnings, 106 of 106 tests, three epochs, the start-up line `truncations: a truncated step pays at
    most a value of 30`. The working tree of this computer also holds other sessions' uncommitted changes, which no job
    tested together with this one.
  - *The run.* `k_0155_1000`, job 14735, started 2026-12-09 18:24 on `rtx-06` (7 GPUs, `dev`): `k_0154_1000`'s command
    plus `extensions.truncation_value_max=30`, wandb group `human_pose`, tag
    `nuplan90_nurec10_human_pose_0p01_truncation_max30_300b_7gpu`; nuPlan and self-play evaluations run in the job,
    longest6 v2 and AlpaSim are jobs 14736 and 14737 behind it (`experiments/scratch/truncation_bound/submit.sh`). What
    to read when it ends, against `k_0154_1000` and `k_0151_1000`: `losses/ema_max` stays near 18, the kept fraction near
    0.2, no fall of return and speed after epoch 2,189; then the evaluations answer what `k_0154_1000` could not,
    whether the human-pose reward helps. A value pinned at 30 for many scenes would show as a kept fraction that
    falls slowly instead of suddenly.
- **The final models of `k_0154_1000` and `k_0151_1000` on the same replay scenes: the reward brings the policy a
  little closer to its human** (user, 2026-12-09: "make me another report like this where you show the policy at the
  end of training in the log replay scenes with lr=0 (neurec and nuPlan) for the model k_0154_1000 I want to know
  whether the human reward helped the policy to drive closer to the human log"; the report with 100 replays is the
  artifact https://claude.ai/artifact/6JBK24Apg74dkRrx9uQUSx, the one it follows is `k_0151_1000`'s of
  `highway_130.md`).
  - *How.* The program that made `k_0151_1000`'s pages exists only on the dev PC, so it was written again as a scratch
    program, `experiments/scratch/training_replays_0154/` (this computer and the cluster): `training_replays.cpp`
    (tape workers of `src/env`, the CPU policy of `src/cosim`, the page writer of `src/eval`) and two read-only
    functions appended to `sim/sim.c` (`sim_page_hooks.c.inc`), built in the scratch tree
    `experiments/scratch/trees/training_replays_0154` (a copy of `k_0154_1000`'s tree `human_pose`). Both models play
    the same list of scenarios and seeds, with the same random number for each sampled action (a hash of scenario,
    seed and step), the first staggered episode of a row is not recorded, scenes whose start is not on the road are
    left out. `play.sbatch` (CPU only, `low`, `rtx-01`, 100 CPUs, store staged to `/dev/shm`): trial job 14738 did not
    build (a name used twice), 14739 (300 episodes) showed the tape's episode log has no metres driven (now the
    recorded path's length), job 14741 is the run: 12,000 nuPlan scenarios drawn at random and the 1,739 NuRec scenes
    three times, 2 min 38 s for both models and the pages. `analyse.py` pairs the episodes (differences with their
    standard error over the scenes), `build_report.py` makes the artifact's files.
  - *Checks.* The pages pass reproduces the statistics pass exactly (50 of 50 episodes per model); the sum of the
    program's share equals the simulator's `human_pose_share_sum` in every episode (largest difference 0.007, the
    printed digits); the share over the paid steps of a 90/10 mix is 0.257, the training logged 0.26;
    `k_0151_1000`'s nuPlan return is 0.244 (0.225 in its own report of 3,000 episodes), its collisions 0.81 % (1.33 %).
    At-fault collisions are not available: training runs without `compute_eval_metrics`.
  - *Numbers* (mean over the scenes, with the reward against without, difference ± standard error):

    | | nuPlan (11,837 episodes) | NuRec (5,178 episodes, 1,726 scenes) |
    |---|---|---|
    | share of the 2 m cone, start frame included | 0.281 / 0.244, +0.038 ± 0.001 | 0.144 / 0.120, +0.025 ± 0.002 |
    | time within 2 m of the human | 38.6 % / 34.7 % | 21.8 % / 18.2 % |
    | mean distance to the human | 19.6 / 21.4 m, −1.8 ± 0.1 | 27.2 / 29.7 m, −2.5 ± 0.4 |
    | distance after 2 s, 6 s, 19.8 s | 1.44 / 1.67, 9.0 / 10.0, 47.4 / 50.0 m | 1.61 / 1.99, 12.1 / 14.3, 64.2 / 66.8 m |
    | lead over the human | 14.5 / 16.0 m | 10.6 / 16.3 m |
    | speed (the human's) | 6.36 / 6.49 m/s (4.32) | 11.53 / 12.04 m/s (10.50) |
    | scenes in which it is the closer one | 58 % | 62 % |
    | goals | 0.378 / 0.392 | 0.825 / 0.869 |
    | return without the new reward | 0.214 / 0.244 | 0.791 / 0.852 |
    | ends in a collision | 1.85 % / 0.81 % | 0.50 % / 0.12 % |
    | ends at a red light | 0.40 % / 0.16 % | none |
    | stuck (within 2 m for 5 s while the human drives 15 m) | 1.39 % / 1.58 % | 2.76 % / 1.33 % |

  - *Reading.* The gain is real and small: it appears in the first 2 s, is mostly a smaller lead, and leaves both
    policies far from their human (the policy drives 126 m where its nuPlan human drives 85 m; the reward pays only
    within 2 m, and its mean share is 0.32 after 3 s and 0.16 at the log's end on nuPlan, 0.02 on NuRec). The model is
    the one after the dip, so the fewer goals and the additional collisions cannot be told from the damage, and each
    side is one training; `k_0155_1000` has to repeat the comparison (the same job with the run names changed). The
    critic of `k_0154_1000` still gives NuRec scene `f128a0bb` (scenario 171353 of the store) a value of 616; the
    largest of `k_0151_1000` is 29.
  - *Left on the cluster*, to delete on the user's word: the tree `experiments/scratch/trees/training_replays_0154`
    (335 MB and its build) and `experiments/scratch/training_replays_0154/job_14739` and `job_14741` (36 and 160 MB,
    copies in the same folder of this computer under `jobs/`).
- **The reward's strength: three full runs at 10, 30 and 100 times `k_0155_1000`'s 0.01 (`k_0156_1000`, `k_0157_1000`,
  `k_0158_1000`), a probe before them, and the bound stays at 30** (user, 2026-12-09: "I would like to train a couple of
  ablations where we systematically increase the strength of the human reward (to the point where its reasonable) to
  study the effect. Can you queue three runs maybe at 10x, 100x and 1000x (if 1000x does not eceed the goal rewards too
  much). Also make sure the clipping from 155 causes no problems. At what strenght would the human reward exceed the
  goal rewards significanlty?").
  - *How large the reward is beside the goals.* A replay episode of `k_0154_1000` before its dip (epochs 2,055 to 2,155;
    65.5 steps, 19.65 s) earns 0.435 from goals, 0.051 from the human reward at a share of 0.26 (0.197 if the ego never
    left the pose), 0.033 from the velocity term, and returns 0.358; a self-play episode (1,200 steps, 360 s) earns 6.08
    from goals. An episode's human reward is so 5.1 times the rate per second at that share and 19.65 times at most:
    it equals the episode's goal reward at 0.085 per second (0.022 for an ego that is always on the pose), and at
    0.065 it pays per second, at that share, what self-play earns from goals per second (0.0169). With the policy as
    it is that is 0.12 of the episode's goal reward at 0.01, 1.2 at 0.1, 3.5 at 0.3, 12 at 1.0 and 120 at 10 (at most
    0.45, 4.5, 14, 45 and 450). The probe measured more, 2.1, 8.7, 32 and 336, because the policy then earns more of
    the one and less of the other. Over all rows of a rollout, self-play's included (four self-play rows for each
    replay row), the human reward is about half of all goal reward at 0.1, twice at 0.3 and ten times at 1.0. For
    scale: a collision or leaving the road costs 1.5, a red light 1.0.
  - *The probe* (job 14745, `experiments/scratch/human_pose_strength/probe.sbatch`; `rtx-01`, `low`, 7 GPUs, 36 min):
    seven arms at once, one GPU and 32 CPUs each. Each continues `k_0155_1000`'s model of epoch 1,350 (copied while
    the run trained, without its trainer state, so the optimizer starts fresh) for 300 epochs of one rank at a constant
    learning rate of 1e-4, with the run's other settings and the tree's programs: the reward at 0.01 (the control),
    0.1, 0.3, 1.0 and 10 with the bound at 30, and 0.3 and 1.0 with the bound raised by the reward's largest value
    (300 times the rate at gamma 0.999: 120 and 330). Job 14743 before it failed at once: it named the checkpoint of
    epoch 1,200, and a run keeps only its newest. Means over epochs 251 to 300 (`probe_table.py`; the kept share of
    the self-play rows is computed from the three logged fractions):

    | reward per second (bound) | 0.01 (30) | 0.1 (30) | 0.3 (30) | 0.3 (120) | 1.0 (30) | 1.0 (330) | 10 (30) |
    |---|---|---|---|---|---|---|---|
    | `log_replay/human_pose_share` | 0.265 | 0.375 | 0.432 | 0.434 | 0.439 | 0.431 | 0.443 |
    | replay episode: human reward | 0.051 | 0.731 | 2.53 | 2.54 | 8.50 | 8.33 | 83.0 |
    | replay episode: goals | 0.420 | 0.353 | 0.291 | 0.285 | 0.266 | 0.268 | 0.247 |
    | replay speed, m/s | 6.99 | 5.98 | 5.14 | 5.07 | 4.86 | 4.90 | 4.80 |
    | replay collision rate | 0.0167 | 0.0128 | 0.0138 | 0.0139 | 0.0226 | 0.0245 | 0.0585 |
    | self-play return | 4.44 | 4.36 | 3.85 | 3.86 | 1.66 | 0.41 | -0.86 |
    | self-play goals | 5.44 | 5.45 | 4.92 | 4.92 | 2.92 | 1.41 | 0.01 |
    | self-play speed, m/s | 5.17 | 5.22 | 4.85 | 4.85 | 3.48 | 2.32 | 0.31 |
    | self-play infractions per agent | 0.115 | 0.126 | 0.120 | 0.122 | 0.182 | 0.307 | 0.375 |
    | `losses/ema_max` | 18.3 | 18.2 | 23.3 | 23.2 | 36.3 | 53.1 | 175 |
    | self-play rows the filter keeps | 0.251 | 0.260 | 0.178 | 0.180 | 0.058 | 0.024 | 0.003 |
    | replay rows among the kept (`log_replay/kept_share`) | 0.272 | 0.312 | 0.511 | 0.510 | 0.798 | 0.904 | 0.989 |
    | entropy | 1.399 | 1.345 | 1.246 | 1.224 | 1.048 | 0.943 | 0.771 |
    | explained variance | 0.981 | 0.983 | 0.989 | 0.989 | 0.989 | 0.990 | 0.982 |

  - *Reading of the strengths.* 0.1 raises the share by 0.11 and is still rising at the probe's end (0.334, 0.353,
    0.365, 0.375 over the spans 41-60, 91-110, 151-200, 251-300); the replay speed falls from 7.0 to 6.0 m/s (the
    humans of a 90/10 mix drive 4.9), replay collisions fall, and neither self-play (return -2 %, goals equal) nor the
    filter moves. 0.3 gains 0.17 of share and costs self-play 13 % of its return and 10 % of its goals; half of the
    kept rows are replay rows. 1.0 has no more share than 0.3 at that point (0.439 against 0.432), and self-play's
    return is 63 % lower and falling (2.10, 1.94, 1.66 over the last three spans). At 10 self-play stops within five
    epochs (0.04 goals by epoch 8, 0.3 m/s), and replay itself collides 3.5 times as often. Why self-play pays for a
    reward it never receives: the filter keeps the rows above 1 % of the running largest |advantage| of all rows, and a
    minibatch's advantages are normalised together, so replay rows with larger advantages lift the threshold over
    self-play's rows (0.18 at 0.01 and 0.1, then 0.23, 0.36 and 1.75) and shrink the rest. In these arms the kept
    share of the self-play rows halves for every 10 that `losses/ema_max` rises. The probe is a jump of the reward
    under a trained policy, not a training from scratch, and 300 epochs of 2,555: the full runs cost self-play far
    more (the next item: 0.1 9 to 12 % of its return, 0.3 all of its learning).
  - *What the bound does there.* It does not blunt the reward: it bounds what a log's end pays, not what the steps
    pay, and the share with the bound at 30 is the one with the raised bound (0.432 and 0.434, 0.439 and 0.431).
    Raised with the reward it lets the damage grow: at 1.0 the largest advantage is 53 and rising with 330 (40, 47,
    50, 53 over the spans) and 36 with 30 (38, 39, 38, 36), the filter keeps 2.4 % of the self-play rows instead of
    5.8 %, and self-play's return is 0.41 instead of 1.66. At 0.3 the two bounds do not differ within 300 epochs. So
    the bound is not chosen anew for these runs, against the letter of section 4.2's warning: a stronger reward makes
    replay values above 30 real (an ego on the pose earns 300 times the rate at gamma 0.999: 30 at 0.1, 90 at 0.3,
    300 at 1.0), but what the bound protects is the filter, whose scale is the largest advantage of the rest of the
    training (18), and real values of 100 starve it as the runaway of `k_0154_1000` did. With 30 a replay value stays
    below 30 plus what the episode still pays (at most 19.65 times the rate: 2, 6 and 20). What that costs where the
    values pass 30 (at 1.0 in the probe; without a bound the mean scene's value would settle near 17 at 0.1, 45 at 0.3
    and 140 at 1.0, an episode's reward over the 6.3 % that 65 steps discount): every such log's end pays the same,
    so a good and a bad state at the end no longer differ, and the capped value depends on the steps left, which the
    critic does not see (explained variance is 0.98 to 0.99 in every arm). Not shown by 300 epochs: how far a full
    run's `losses/ema_max` climbs towards 30 plus the episode's reward once its values have had time to rise, at 0.1
    too. `k_0155_1000` itself, at 0.01 with the bound, had no dip where `k_0154_1000` had its own: at epoch 2,311
    (21:42, 244 epochs before its end) `losses/ema_max` is 16.9 to 17.4 over the blocks of 50 epochs since 2,100 (no
    block's largest above 18.6 since epoch 1,900), the kept fraction 0.25 to 0.27, the return 5.26 and rising.
  - *The choice*, the agent's under the user's conditions: 0.1, 0.3 and 1.0. 10 is not run: 120 to 450 times a replay
    episode's goal reward (336 measured), and the probe's self-play is gone after five epochs, so the condition "if
    1000x does not eceed the goal rewards too much" fails. 0.3 takes its place, where the cost to self-play begins.
    1.0 is past what is reasonable for self-play by the probe; it runs because the user named it and it closes the
    study from above, as the last of the three, so that it can be cancelled (0.03 would be the third point then).
    `extensions.truncation_value_max=30` in all three: the reward is the only change.
  - *The runs* (`experiments/scratch/human_pose_strength/submit.sh <probe job> <run> <reward> <tag part>`, submitted
    2026-12-09 21:05): `k_0155_1000`'s command from its tree `experiments/scratch/trees/truncation_bound` (unchanged
    since check job 14733: `patched_files.sha256`), 300 B self-play samples, seed 1000, 7 ranks in `dev` on `rtx-01` or
    `rtx-06` (the 8-GPU nodes excluded), wandb group `human_pose`; nuPlan reactive and non-reactive and self-play run in
    the job, longest6 v2 and AlpaSim are jobs behind it from the same tree, as `k_0155_1000`'s (both wait for an 8-GPU
    node).

    | run | `env.human_pose_reward` | training job | longest6 v2, AlpaSim | tag |
    |---|---|---|---|---|
    | `k_0156_1000` | 0.1 | 14756 | 14757, 14758 | `nuplan90_nurec10_human_pose_0p1_truncation_max30_300b_7gpu` |
    | `k_0157_1000` | 0.3 | 14759 | 14760, 14761 | `nuplan90_nurec10_human_pose_0p3_truncation_max30_300b_7gpu` |
    | `k_0158_1000` | 1.0 | 14762 | 14763, 14764 | `nuplan90_nurec10_human_pose_1p0_truncation_max30_300b_7gpu` |

    To read in each: `log_replay/human_pose_share` and the replay speed against self-play's return and goals;
    `losses/ema_max`, `losses/kept_fraction` and `log_replay/kept_share` for the filter (17.5, 0.27 and 0.26 in
    `k_0155_1000` at epoch 1,450); then the evaluations against `k_0155_1000` (0.01) and `k_0151_1000` (no reward),
    and the distance to the human on the replay scenes with the program of the item above.
    `k_0156_1000` started at 21:20 on `rtx-01` (its `spc_train` is `k_0155_1000`'s byte for byte, its config has the
    reward at 0.1 and the bound at 30, epoch 14 after 189 s); the other two wait for `rtx-06` (`k_0155_1000` and its
    evaluations until about 22:07) and for `rtx-01` again. Its epochs 151 to 197 against `k_0155_1000`'s 151 to 200:
    share 0.458 against 0.307, self-play return 1.10 against 1.26, `losses/ema_max` 9.3 against 8.5.
  - *Left on the cluster*, to delete on the user's word: `experiments/scratch/human_pose_strength/probe_14745` (the
    seven arms with their models, 664 MB) and `start/` (the copied model, 16 MB).
- **`k_0156_1000` and `k_0157_1000` after 1,553 and 949 epochs: self-play's return is lower because the replay rows take
  the update; `k_0158_1000` is cancelled** (user, 2026-12-09 23:30: "156 and 157 are running. It seems 157 is not
  learning well in terms of return. if that was 30x maybe we need to tune more around 10x and cancel the 100x run. I
  don't quite understand why these runs have lower returns even though they get an extra reward. Is the replay reward
  not counted in the episode_return metric (it should be). Can you look at the wandb logs and see if you can find the
  reason").
  - *Read from* the runs' `metrics.jsonl` on the cluster, the lines the trainer uploads to wandb; no request to the
    server. `k_0155_1000` had ended by then (22:21, 2,555 epochs, no dip: return 5.31 and `losses/ema_max` 17.2 over
    its last 50 epochs).
  - *Which return.* `environment/episode_return` is self-play's alone, and self-play pays no human reward
    (`environment/reward_components/` has no `human_pose`). Replay's return is `log_replay/episode_return`, and the
    human reward is in it: the logged components sum to the logged return in every run (0.2245 + 0.9260 = 1.1505 in
    `k_0156_1000`, 0.1550 + 2.9456 = 3.1006 in `k_0157_1000`). The extra reward shows where it is paid.
  - *Numbers* (means over epochs 851 to 900; in brackets over 1,504 to 1,553, which `k_0157_1000` had not reached):

    | | `k_0151_1000`, none | `k_0155_1000`, 0.01 | `k_0156_1000`, 0.1 | `k_0157_1000`, 0.3 |
    |---|---|---|---|---|
    | self-play return | 3.80 (4.61) | 3.91 (4.65) | 3.51 (4.14) | 0.22 |
    | self-play goals | 4.82 (5.55) | 4.94 (5.61) | 4.50 (5.07) | 0.78 |
    | self-play speed, m/s | 4.76 (5.20) | 4.86 (5.26) | 4.55 (4.89) | 1.82 |
    | self-play episodes not finished | 0.079 | 0.075 | 0.093 | 0.410 |
    | replay return | 0.251 (0.284) | 0.303 (0.336) | 1.141 (1.151) | 3.108 |
    | replay return without the human reward | 0.251 | 0.249 | 0.218 | 0.156 |
    | replay goals | 0.401 | 0.402 | 0.278 | 0.262 |
    | replay speed, m/s | 6.75 | 6.78 | 5.00 | 4.85 |
    | replay collision rate | 0.0205 (0.0136) | 0.0206 (0.0138) | 0.0079 (0.0055) | 0.0114 |
    | `log_replay/human_pose_share` | | 0.277 | 0.472 | 0.505 |
    | `losses/ema_max` | 16.1 (16.7) | 17.3 (17.2) | 18.5 (22.2) | 26.4 |
    | self-play rows the filter keeps | 0.292 (0.263) | 0.250 (0.247) | 0.242 (0.163) | 0.096 |
    | replay rows among the kept | 0.256 (0.273) | 0.267 (0.257) | 0.341 (0.407) | 0.675 |

  - *Why 0.3 does not learn self-play.* The filter trains the rows above 1 % of the running largest |advantage| of all
    rows. From epoch 30 on that largest advantage is replay's and twice the other runs' (13.4 against 6.1 at epoch
    100, 26 against 17 at epoch 900). Until epoch 80 the three runs reach the same 0.06 goals in self-play; at epoch
    100, when self-play's first goals come, the filter keeps 17 % of its rows instead of 34 %, and at epoch 200 the
    run has 0.36 goals where the others have 2.2 and 2.6. From there 9 to 12 % of the self-play rows train, two
    thirds of every update are replay rows (a fifth of the data), a minibatch's advantages are normalised together,
    and self-play stays where a run is at epoch 120: 1.3 to 1.8 m/s, 41 % of the episodes not finished, no rise since
    epoch 500. Replay is learned at once: share 0.49 at epoch 100, the humans' speed.
  - *Why 0.1 is behind.* Until epoch 900 the filter keeps as many self-play rows as in `k_0155_1000` (0.26), and
    self-play is 9 % behind already, at a 6 % lower speed: the one policy that learns the humans' pace in replay (5.0
    m/s where the others drive 6.8) also drives slower where nothing pays for it. From epoch 900 `losses/ema_max`
    climbs away from the baseline's 17 (18, 20, 21, 22 by epoch 1,500) as replay values rise towards the bound, which
    the probe could not show; the filter then keeps 0.17 of the self-play rows against 0.25, and the gap widens to
    12 %.
  - *In replay itself* the return without the human reward falls (0.22 and 0.16 against 0.25): an ego at the human's
    pace reaches 0.28 and 0.26 goals instead of 0.40, which fewer collisions (0.008 against 0.021) do not make up.
    0.3 gains only 0.03 of share over 0.1.
  - *The probe understated the cost.* A trained policy goes on driving under 0.3 (13 % less return in 300 epochs) and
    under 0.1 (2 % less); learning self-play under 0.3 from the start does not happen, and under 0.1 it costs 9 to
    12 %. Section 4.2 and the item above carry the correction.
  - *Done.* `k_0158_1000` (1.0) and its evaluation jobs cancelled before the run started (jobs 14762 to 14764, 23:38),
    its empty run folder removed. `k_0157_1000` runs on, the user's call: it ends about 02:05 and its nuPlan numbers
    would be those of a policy trained on replay almost alone.
  - *Proposed, the user's call.* Strengths below 0.1, where the share moves (0.27 at 0.01, 0.47 at 0.1, 0.50 at 0.3):
    0.03 and 0.05. And for the cause of 0.3's failure, not built: the filter's threshold and the advantage
    normalisation for self-play rows and replay rows apart, so that a reward of one kind of row cannot take the
    update from the other.

- **The total return and the distance per infraction of the four runs (2026-12-09/10)**. User: "We need one plot with
  the total return, even though we can have each one seperate as well", and of `avg_distance_per_infraction`: "This
  seems a fair metric that seems to suggest 156 is doing well compared to past runs".
  - **The metric**: `total/episode_return`, the mean return of all episodes that ended in the window, self-play's and
    the replay workers' together (`src/ppo/trainer.cpp`: the two kinds' sums merged with `env_metric_sums_merge`;
    `src/ppo/README.md`, "Log replay", its metrics). Logged without log replay too. Late in a training about 82,000
    self-play episodes and 442,000 replay episodes end per epoch on 7 GPUs, so replay's weight is 0.84.
  - **The four runs, estimated** from their `metrics.jsonl` (episode counts as rows with mask 1 over the mean episode
    length; counting every self-play row instead gives a total a tenth higher), at epoch 1,220, total / self-play /
    replay: `k_0151_1000` 0.89 / 4.31 / 0.27, `k_0155_1000` 0.94 / 4.30 / 0.32, `k_0156_1000` 1.56 / 3.87 / 1.14,
    `k_0157_1000` 2.33 / 0.25 / 3.13. The plots: https://claude.ai/artifact/WQjcVA86WgGW9LYMVoRY99.
  - **Distance per infraction** at epoch 1,700, `k_0151_1000` / `k_0155_1000` / `k_0156_1000`: replay 7,346 / 7,781 /
    11,132 m (infractions per episode 0.0189 / 0.0178 / 0.0090, distance per episode 138 / 138 / 100 m); self-play
    18,671 / 18,383 / 18,533 m with 1,907 / 1,904 / 1,770 m per episode. 0.1 is as safe per metre in self-play and
    slower; in replay it is 45 % further per infraction, where the human's path is free by construction because the
    other road users follow their logs. `k_0157_1000` at epoch 1,100: 4,491 m in replay, 1,279 m in self-play.
  - **Checked** in the scratch tree `experiments/scratch/trees/total_return` on the cluster (commit 7e92244 with the
    three changed source files), job script `experiments/scratch/total_return/check.sbatch`.

- **Two more full runs around 0.1 (2026-12-10)**. User: "ok now submit 2 more runs to tune around the 10x model which
  seems to learn fine and then we finish and wait for results tomorrow. Maybe 5x and 15x?" `k_0159_1000` (0.05, job
  14790, longest6 v2 and AlpaSim 14791/14792) and `k_0160_1000` (0.15, job 14793, 14794/14795), submitted 00:05 with
  `submit.sh 14745 <run> <reward> <tag part>`: `k_0156_1000`'s tree and command, so without `total/episode_return`.
  The name `k_0158_1000` stays the cancelled run at 1.0.

- **Why the human-pose reward failed in the evaluations: it is mostly a reward for the human's timing, the timing is
  learned per log, and no benchmark pays for it (2026-12-10)**. User: "The runs that had a human reward from 155-160
  all seemed to be less robust or worse than the baseline 151. This is suprising particular on nuPlan where I though
  the human reward might help. Can you look into why the idea failed. Is it fundamental or was there an
  implementation detail wrong?" Scripts, copies of the result files and the plays:
  `experiments/scratch/human_pose_failure/` on the dev PC (`nuplan_progress.py`, `where_reward.py`, `play.sbatch`;
  its `README.md`).
  - *The evaluations* (all six runs ended with their five evaluations; `k_0154_1000`'s AlpaSim job 14696 failed after
    5 minutes and was not looked into):

    | run | reward per second | nuPlan reactive | non-reactive | longest6 v2 DS | self-play infractions (km per infraction) | AlpaSim |
    |---|---|---|---|---|---|---|
    | `k_0151_1000` | none | 0.9382 | 0.9309 | 65.89 | 42 (104,181) | 0.9338 |
    | `k_0155_1000` | 0.01 | 0.9360 | 0.9234 | 66.15 | 42 (103,260) | 0.9570 |
    | `k_0159_1000` | 0.05 | 0.9195 | 0.9102 | 65.36 | 49 (88,789) | 0.9246 |
    | `k_0156_1000` | 0.1 | 0.9031 | 0.9056 | 55.63 | 88 (47,593) | 0.9087 |
    | `k_0160_1000` | 0.15 | 0.9012 | 0.9009 | 45.75 | 175 (21,606) | 0.9171 |
    | `k_0157_1000` | 0.3 | 0.8411 | 0.8528 | 32.14 | 3,997 (602) | 0.8846 |

    For scale: the nine log-replay runs of section 1.2 from `k_0139_1000` to `k_0151_1000` (without the failed
    `k_0153_1000`) lie between 0.922 and 0.938 in nuPlan reactive, and the six of them with an AlpaSim score between
    0.909 and 0.963. So 0.01 is the baseline within what runs differ by, 0.05 is just below that range in nuPlan,
    and from 0.1 on every evaluation but AlpaSim is plainly lower.
  - *No fault was found in the implementation.* The reward compares the ego after a step with the log's frame of the
    same step, the frame the other logged agents are moved to (`c_step`: `timestep++`, `move_expert`, then
    `compute_rewards`; `tests/replay/test_replay_tape.cpp`: an ego that follows its log earns the whole rate). The
    actor cannot see the logged pose (`tests/policy/test_critic_inputs.cpp`: its logits keep their bits whatever the
    columns hold; and what the plays show, a share that decays from 0.89 after 1.5 s to 0.33 after 19.5 s, is a driver
    that does not see its target). The policies collect the reward as it is defined (below).
  - *What nuPlan loses is progress, nothing else* (`nuplan_progress.py`; per scenario, the runs' `scenarios.csv` and
    `ego_progress_along_expert_route.parquet`). Reactive, against `k_0151_1000`, in points of the score and net of the
    scenarios that got better:

    | run | total | at-fault collision | not making progress | drivable area, direction | progress along the expert's route | time to collision | speed limit, comfort |
    |---|---|---|---|---|---|---|---|
    | `k_0159_1000` (0.05) | -1.87 | -0.04 | -1.45 | -0.16 | -0.71 | +0.20 | +0.30 |
    | `k_0156_1000` (0.1) | -3.51 | -0.60 | -1.73 | -0.16 | -1.47 | +0.20 | +0.24 |
    | `k_0160_1000` (0.15) | -3.70 | -0.41 | -1.54 | +0.19 | -2.13 | -0.06 | +0.24 |

    The ego's metres over the expert's, summed over the 1,118 scenarios: 1.04 without the reward, 1.04, 0.99, 0.92,
    0.87 and 0.74 with it (non-reactive 1.07, 1.05, 1.01, 0.97, 0.92, 0.85). The scenarios in which the ego makes less
    than a fifth of the expert's progress go from 10 to 33, 36 and 31: of the 25 new ones of `k_0159_1000`, 12 are
    `starting_left_turn` (9 of 27 and 6 of 24 in the next two, with 4 and 7 `starting_right_turn`), an ego that
    drives 5 to 15 m and then waits where the expert makes 55 to 65 m. Collisions, time to collision and comfort
    do not gain: `k_0151_1000` is at 0.989, 0.961 and 0.953 there.
  - *Where the reward is, in the training's scenes* (`where_reward.py`; `play.sbatch`, job 14886, `rtx-01`, `low`,
    100 CPUs, 4 min: the program and the 12,000 nuPlan and 5,217 NuRec episodes of job 14741 with the final models of
    the five runs, `k_0151_1000`'s from that job; 11,837 and 5,178 episodes played by all). The humans of the nuPlan
    scenes stand (below 0.3 m/s) in 34 % of their steps, and in 20 % of the episodes they move less than 2 m in 20 s.
    **An ego that never moves would earn a share of 0.276**, more than `k_0151_1000`'s policy collects by chance
    (0.242) and what the run at 0.01 reaches (0.278). 67 % of what `k_0151_1000`'s policy would earn comes from steps
    in which the human stands, and 54 to 60 % of what the runs from 0.05 on earn. Per model, nuPlan:

    | | none | 0.01 | 0.05 | 0.1 | 0.15 | 0.3 |
    |---|---|---|---|---|---|---|
    | share | 0.242 | 0.278 | 0.414 | 0.484 | 0.498 | 0.523 |
    | ego speed, m/s (the humans' 4.32) | 6.50 | 6.47 | 5.21 | 4.37 | 4.32 | 4.18 |
    | the human stands: the ego stands too | 0.647 | 0.686 | 0.843 | 0.905 | 0.916 | 0.935 |
    | the human never moves 2 m: the ego's path, m | 28.6 | 26.9 | 7.7 | 1.4 | 1.0 | 0.4 |
    | correlation of the ego's path with its human's | 0.822 | 0.814 | 0.874 | 0.954 | 0.977 | 0.984 |
    | mean difference of the two paths, m | 47.7 | 47.0 | 24.3 | 10.2 | 7.5 | 6.2 |
    | human starts from a stand: the ego's start against it, mean absolute, s | 2.74 | 2.47 | 1.34 | 0.92 | 0.89 | 0.76 |
    | mean distance to the human at the same step, m (NuRec) | 21.4 (29.7) | 20.5 (29.0) | 10.0 (18.0) | 4.6 (10.8) | 3.5 (7.0) | 2.6 (3.4) |
    | mean distance across the human's heading, m | 4.45 | 4.41 | 2.18 | 1.32 | 0.79 | 0.36 |
    | goals per episode | 0.392 | 0.383 | 0.298 | 0.227 | 0.227 | 0.218 |
    | ends in a collision | 0.81 % | 0.96 % | 0.63 % | 0.44 % | 0.50 % | 0.90 % |

    So in the scenes it trains on the reward does what it was built for, half of it at 0.05 and all of it from 0.1
    on: the ego drives its human's metres (1.01 and 1.00 of them at 0.1 and 0.15), stands where it stands, starts
    within a second of it and stays 3 to 5 m from a target it cannot see.
  - *That timing does not carry over to scenes the training has not seen.* In nuPlan's Val14 with logged traffic
    (non-reactive, as in training) the agreement of the ego's progress with its expert's is no better with the
    reward: correlation 0.953 without, 0.942 at 0.1 and 0.951 at 0.15, mean difference 10.7, 10.3 and 10.5 m. The
    ego is only slower: it makes less than 0.8 of the expert's progress in 10 %, 17 % and 26 % of the scenarios
    with a moving expert (reactive 18 %, 34 % and 39 %), where in the training's scenes that is 3 to 6 % for every
    model. In AlpaSim's 400 held-out NuRec scenes the distance to the recorded position at the same time
    (`dist_to_gt_location`) falls from 42.6 m to 33.8 m at 0.1, 27.7 m at 0.15 and 26.3 m at 0.3, where in NuRec's
    training scenes it falls from 29.7 m to 10.8, 7.0 and 3.4 m. A training plays each of its 169,726 nuPlan
    scenarios about 6,000 times and each NuRec scene about 65,000 times (442,000 replay episodes an epoch, 2,555
    epochs), always with the same human: when that human goes can be learned scene by scene, and that is where the
    closeness of the table above comes from. **What does carry over is the path:** in AlpaSim's scenes the distance
    to the recorded path (`dist_to_gt_trajectory`) falls from 28.8 m to 13.0 m and 9.1 m, the distance across it
    from 4.9 m to 2.8 m and 1.9 m, leaving the corridor from 19.5 % of the scenes to 8.8 % and 5.8 %. And of the
    timing its average: a slower ego that waits more (AlpaSim's distance driven 230 m without, 204 m and 203 m,
    where the humans drive 212 m; `progress_rel` 0.86, 0.81 and 0.80).
    The two comparisons are across simulators (the nuPlan simulator and AlpaSim against the training's own), and
    in Val14 `k_0151_1000` already follows its expert's pace far closer than in the training's scenes (1.07 of its
    metres against 1.50). Held-out logs packed as a store and played with `training_replays` would be the same
    measurement on both sides; not done.
  - *The second cause, from 0.1 on, is the one found on 2026-12-09:* the replay rows take the update. Self-play's
    return over the last 100 epochs is 5.28 without the reward, 5.33 at 0.01, 5.36 at 0.05, then 4.65, 3.63 and
    1.10; `losses/ema_max` 17.5, 17.3, 18.7, 21.6, 25.1, 27.9; the replay rows among the kept 0.27, 0.24, 0.21,
    0.39, 0.52, 0.71. That is what longest6 and the self-play evaluation lose (longest6's collisions with vehicles
    0.18 a km without and at 0.05, 0.51 at 0.1). **At 0.05 self-play is untouched** (return, longest6 65.4, 49
    infractions) **and nuPlan is 1.9 points lower already**: the loss there is the reward's own doing, not the
    update's.
  - *So: not an implementation detail, and not all of the idea.* "The place of the human at the same time, within
    2 m" is by its weight a reward for the human's timing: over half of it is paid for standing while the human
    stands, and away from a standing human an ego that is 10 % off its pace at 10 m/s has left the 2 m after 2 s
    and cannot know where to return to. The timing of a human the actor does not see is learned per log, and what
    is left of it in a new scene is to drive slower and to wait longer. The benchmarks measure against that:
    nuPlan's only comparison with the human is one-sided (progress below the expert's costs, a pose near it earns
    nothing), and `k_0151_1000` is already at the ceiling of the terms that human behaviour could have improved.
    The part that is knowledge about roads and not about logs, where a human drives, transfers, and no score in
    use counts it.
  - *Not done, the user's call:* (1) a reward for the human's path alone (the distance to the logged path, whatever
    the time, nothing for standing), which would keep the part that transfers and leave the pace to the goals;
    (2) held-out logs as a store, to measure the transfer in one simulator; (3) the filter's threshold and the
    advantage normalisation for replay and self-play rows apart (proposed on 2026-12-09), which removes the second
    cause and not the first; (4) whether `env.human_pose_reward` stays in the code (section 11's rule for options
    that did not help).
  - *Left on the cluster*, to delete on the user's word: `experiments/scratch/human_pose_failure/job_14886` (306 MB,
    the plays; copies in `experiments/scratch/human_pose_failure/plays/` on the dev PC).
  - *Decided* (user, the same day, asked which strength drives best and told `k_0155_1000` by the scores and
    `k_0159_1000` for a more human-like driver that is not broken: "Lets keep 0.05 and revisit this later when we
    have more data and benchmarks that can measure the improvements. (so keep the feature but turn it off. 151
    should remain the default)"). Nothing in the code changes: the reward's default is 0 and the bound's null, as
    before. That settles (4) and, for now, (1) and (3); (2) waits with them. `docs/decisions.md`; section 4.2.
