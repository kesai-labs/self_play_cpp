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
