# The advantage filter with self-play and log replay in one update

2026-12-14. The user, on another model's plan to split the filter by source: "Tell me what you think of this analysis of our
filter problems with mixing self-play and replay? Do you agree to it? Would you do something differently?" What came of it the
same day: the cap on the value a truncation pays is the default ("The advice" below); the filter is unchanged. Scripts, tables and the
probe's patch are on `bernhard-jaeger-kesai` in `experiments/scratch/filter_split/` (`README.md`, `results.txt`, `results_logs.txt`).

**The plan.** Self-play's rows set their own threshold and replay keeps the same fraction of its rows (`matched`); each source's
advantages are normalised by their own mean and std; the threshold follows a top fraction (2e-5 to 5e-5) instead of the largest
row; the ranks share the filter's state. Expected of it: a replay share of exactly 20 %, runs 5 to 8 % faster, an update that the
size of replay's rewards cannot change, better evaluations.

**What holds in it.** One largest |advantage| serves two kinds of data; every rank keeps its own running largest and all trim to the
rank that keeps least, so one row on one rank cuts everyone (the reference does the same, `opengigaflow/rl.py`); the trainer state
holds rank 0's value only; one normalisation serves both kinds; splitting the threshold alone is not enough when replay's
advantages are larger. `matched` is the better of its two modes.

**What was measured** (the logs of every run with log replay; and five final models with frozen weights, 6 rollouts each):

- **Two failures, not one.** *One huge row starves both sources alike:* in the dips of `k_0161_1000` to `k_0169_2000` replay's share
  of the kept rows hardly moves (0.27 to 0.28 in `k_0162_1000`, at most 0.27 to 0.32 in `k_0163_1000`). *Replay takes the update* only
  where its advantages are larger as a whole: the runs before the goals' spacing (`k_0123_1000`, `k_0124_*`), `k_0150_1000` and the
  human-pose rewards from 0.1 on (`k_0157_1000` 0.70). Today's defaults have the first failure alone.
- **The huge rows come from replay values that run away.** Estimated from the logged mean over the ranks, 12 of the 16 runs of 300 B
  with NuRec and no bound had epochs with a row above 75 (normal: 17): `k_0162_1000` 114 epochs, up to 565; `k_0163_1000` 28, up to
  1,127 near epoch 1,045, from which it recovered within 25 epochs; `k_0166_1000` and `k_0167_1000` a few, up to 121 and 130. None of
  the 5 runs with `extensions.truncation_value_max=30` had one, nor any of the 7 without log replay.
  `k_0162_1000`'s late collapse (13 % of the rows kept) is this too: its final model gives one to three NuRec scenes values of up to
  324, self-play at most 17; such a pass earns 0.0 in 66 steps and its end pays the critic's own 318.
- **The bound, twice the same run.** `k_0154_1000` and `k_0155_1000` (the bound is the only difference) are equal bit for bit until
  epoch 1,348. After epoch 2,200: 2 % of self-play's rows kept against 25 %, return 4.90 against 5.33 at the end. `k_0169_2000`'s
  replay values reach 26, so 30 would not bind in a healthy scene of today's defaults.
- **How many rows are kept hardly matters above about 10 %.** `k_0130_1000` and `k_0131_1000` differ in the filter's rule alone: from
  epoch 1,000 to 2,400 the second trained on 2.3 to 3.9 times the self-play rows, the returns stay within 0.15 of each other, and the
  evaluations are no better. `k_0162_1000` at 11 to 17 % ends level with `k_0165_1000` at 25 %. What costs is 2 %.
- **The spread of the kept advantages**, replay over self-play: 1.19 in `k_0169_2000`, 1.25 in `k_0151_1000`, 1.14 in `k_0162_1000`,
  0.80 in the recordings of `k_0129_1000`. The plan's example (2.4 against 0.6) is 4. With the human-pose reward at 0.3 it is 1.9, and
  3.8 for the rows `matched` keeps: there the second normalisation is needed, in the defaults it moves a weight by about 20 %.
- **The critic is the larger path, and the plan leaves it out.** Both heads share one backbone, and the value loss is not
  normalised. On the backbone of `k_0157_1000` (reward 0.3) replay's value loss has 4.3 times the gradient of all policy terms
  together, and 3.5 times with the plan's rows and normalisation. In `k_0154_1000` (run-away) 3.6 times, and 1.6 with the plan. In
  `k_0169_2000` 0.3 in both. So the size of replay's rewards still reaches the policy through the backbone.
- **Numbers of the plan that do not hold.** Replay has 27 % of the kept rows over a run, not 43 % (that was 2026-12-05, before the goals'
  spacing). `matched` gives 23 to 26 %, replay's share of the valid rows, not 20 %: more of self-play's rows are masked. It saves 2.5 %
  of a run's time at most, and if self-play gets the threshold of a training without replay the run takes about 10 % longer. With a top
  fraction of 2e-5 and the scale left at 0.01 the filter keeps 0.47 of the rows in place of 0.24.

**The advice.** (1) The next full run with `extensions.truncation_value_max=30`: built, tested, and it removes the cause. The user called
a cap a hack on 2026-12-08 (`docs/decisions.md`), and the number is in units of reward. *Done* (user, 2026-12-14: "ok add this as default to
run 170"): 30 is the default, and `k_0170_2000` trains with it. The rest is not done, and the user's call. (2) The
split only when a reward comes back that replay alone pays, and then with a value loss scaled per source. Which of threshold,
normalisation and critic makes `k_0157_1000` fail is not known: trainings on one GPU from scratch, about 400 epochs, one piece added at a
time, would tell (`k_0157_1000` shows it by epoch 200 to 400; a probe from a trained model hid it on 2026-12-09). (3) If it is built:
`matched` with self-play's plain largest, no top fraction, one filter state for all ranks. (4) Judged by the absence of dips and no loss
in the evaluations, not by a gain: the nine runs since `k_0161_1000` lie between 51,000 and 141,000 km per infraction.

**Limits.** The gradients are those of final models, on the dev PC's store: all NuRec scenes but 200 of nuPlan's 170,000, whose own value
errors repeat in every rollout. That overstates replay's value part: in `k_0157_1000` the gradient measured here is 2.0 long where the run
logged 0.83, which still leaves the value part at more than twice the policy's. The kept fractions agree with the runs' logs (at
`k_0151_1000`'s logged level 0.264 and 0.328 here, 0.240 and 0.312 there).
