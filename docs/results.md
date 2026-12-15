# Results

Part of the project's reference, split out of `AGENTS.md` on 2026-12-09 unchanged and under the section numbers it
had there. "Section N" here and anywhere in the repository, also written "AGENTS.md section N", is the section with
that number:
1 `docs/results.md`; 2, 3, 12 and 13 `AGENTS.md`; 4 `docs/training.md`; 5 and 6 `docs/speed.md`; 7 `docs/numerics.md`;
8 `docs/evaluation.md`; 9 `docs/cluster.md`; 10 `docs/toolchain.md`; 11 `docs/decisions.md`
(the table at the top of `AGENTS.md`). Keep this file current as `CLAUDE.md` says.

## 1. Results

### 1.1 Full runs

All runs: 8 RTX PRO 6000, one rank (process) per GPU with 60 CPUs, the recipe of the reference's run `k_scaled_0085`,
whose sizes are this trainer's defaults: 128 workers of 1,024 agents and 128 steps per rank and epoch (16,777,216
transitions per rank, 134,217,728 per epoch), threshold advantage filter, 1e12 agent steps = 7,451 epochs where the
row names no other budget (the default is 300 B, 2,236 epochs, since 2026-12-04: section 4.3). On wandb:
`bern_jaeger-ke-sai/self_play_cpp`, group `k_scaled_0085`. On the cluster only three of these run directories are
left, with their models and evaluations (section 9.4).

Definitions, which reports keep (user, 2026-11-23): **SPS (whole run)** is the transitions per epoch divided by the
mean epoch time (the harmonic mean of the logged per-epoch `SPS`; the plain mean reads about 0.1 M higher; with log
replay the logged `SPS`, a line's `step` and `train.total_timesteps` count the replay rows too since 2026-12-09 and
self-play's alone in the runs before, section 4.3: the tables' 100 B and 300 B runs with log replay name self-play
steps). **MFU
(whole run)** is weighted by time the same way and counts the FLOPs as section 5 defines them; the brackets hold
what the run logged, which is what wandb shows (the bullets below the table). **Final return** is the mean
`environment/episode_return` of the last 100 epochs. Each row's configuration contains the rows above it, down to "new defaults"; the rows below that one are
variants of it.

| Row | Run directory | Configuration | Seed | Duration | SPS (whole run) | MFU (whole run); in brackets as logged | Final return |
|---|---|---|---|---|---|---|---|
| 0085, Python trainer | `k_scaled_0085_<seed>` (reference checkout) | the reference | 1000 / 2000 / 3000 | about 25.5 h | 10.53 / 10.48 / 10.50 M | 23.3 / 23.2 / 23.2 % (31.7 / 31.6 / 31.7 %) | 5.867 / 5.905 / 5.931 |
| run 1 | `cpp_k_scaled_0085_1000` | reference design, the first binary (2026-11-20) | 1000 | 24 h 17 min | 11.45 M | 25.2 % (34.4 %) | 5.885 |
| C++ (run 3) | `cpp_k_scaled_0085_2000_v2` | reference design, tree of 2026-11-21 | 2000 | 19 h 20 min | 14.40 M | 32.1 % (43.9 %) | 5.906 |
| ReLU + RMS norm | `cpp_design2_0085_1000` | `policy.backbone_activation=relu extensions.encoder_norm=rms_norm` | 1000 | 17 h 30 min | 15.92 M | 35.3 % (48.3 %) | 5.643 |
| + bf16 heads | `cpp_design2_bf16heads_0085_1000` | `policy.fp32_heads=false` | 1000 | 16 h 34 min | 16.84 M | 37.6 % (51.4 %) | 5.673 |
| + shared backbone (run 6) | `cpp_design2_bf16heads_shared_0085_1000` | `extensions.shared_network=true` | 1000 | 12 h 07 min | 23.03 M | 28.2 % (38.6 %) | 5.649 |
| + FP8 emulation | `cpp_design2_bf16heads_shared_fp8all_0085_1000` | `extensions.fp8_emulation=all` | 1000 | 13 h 27 min | 20.72 M | 26.3 % (36.3 %) | 5.740 |
| + native FP8 (job 7498) | `cpp_design2_bf16heads_shared_fp8native_0085_1000` | `extensions.fp8_kernels=native`, tree of 2026-11-24 01:13 | 1000 | 10 h 31 min | 26.51 M | 18.6 % (28.1 %) | 5.636 |
| native FP8, tuned (job 7630) | `cpp_design2_bf16heads_shared_fp8native_0085_2000` | same options; FP8 kernel tuning, first exact simulator fast paths, dedicated maps (commit 5fb450d) | 2000 | 8 h 38 min | 32.32 M | 22.8 % (34.5 %) | 5.633 |
| new defaults (job 10770) | `cpp_design2_bf16heads_shared_fp8native_sticky_0085_3000` | same options; executors, sticky FP8 scales, simulator passes 2 and 3, joint heads (commit 57ec9e7) | 3000 | 6 h 47 min | 41.25 M | 28.9 % (43.6 %) | 5.686 |
| 1,048,576-row minibatches, learning rate 0.001 (job 11043) | `cpp_design2_bf16heads_shared_fp8native_sticky_mb1m_lr1em3_0085_3000` | new defaults with `train.minibatch_size=1048576 train.max_minibatch_size=1048576 train.learning_rate=0.001` (commit 277ff0e) | 3000 | 6 h 44 min | 41.49 M | 29.2 % (44.1 %) | 5.110 |
| CaRL hyperparameters (job 11061) | `cpp_design2_bf16heads_shared_fp8native_sticky_carl_0085_3000` | new defaults with the eleven settings named in section 1.3 (commit 277ff0e) | 3000 | 6 h 31 min | 42.91 M | 29.0 % (43.4 %) | 2.605 |
| 2 T samples (jobs 11078 and 11320) | `cpp_design2_bf16heads_shared_fp8native_sticky_2t_0085_3000` | new defaults with `train.total_timesteps=2000000000000` (commit 277ff0e) | 3000 | 13 h 18 min (two jobs, resumed at epoch 7,150) | 42.20 M | 28.6 % (42.8 %) | 6.012 |
| Muon, step 0.4 (job 11470, section 1.6) | `k_0094_3000` | new defaults with `extensions.optimizer=muon extensions.muon_update_rms=0.4`, fixed action sampler (the code of commit 2edddd5) | 3000 | 6 h 53 min | 40.60 M | 28.2 % (42.3 %) | 6.212 |
| Muon, step 0.4, seed 1000 | `k_0094_1000` | the same | 1000 | 6 h 50 min | 40.90 M | 28.1 % (42.2 %) | 6.212 |
| Muon, step 0.4, seed 2000 | `k_0094_2000` | the same | 2000 | 6 h 49 min | 41.03 M | 28.3 % (42.5 %) | 6.228 |
| Muon, momentum 0.98 (the defaults from 2026-12-01, with 1 T samples) | `k_0109_3000` | `k_0094_3000` with `extensions.muon_momentum=0.98` | 3000 | 6 h 45 min | 41.41 M | 28.4 % (42.6 %) | 6.267 |
| Muon, momentum 0.98, seed 1000 | `k_0109_1000` | the same | 1000 | 6 h 48 min | 41.13 M | 28.2 % (42.4 %) | 6.259 |
| Muon, momentum 0.98, 500 B samples | `k_0114_3000` | `k_0109_3000` with `train.total_timesteps=500000000000` (3,726 epochs) | 3000 | 3 h 32 min | 39.90 M | 28.3 % (42.7 %) | 6.004 |
| the same with the tuned kernels (job 12540) | `k_0120_3000` | `k_0114_3000`'s command with the code of commit c8c1548; on `rtx-03`, the rows above from `k_0094_3000` on ran on `rtx-07` (see below) | 3000 | 3 h 33 min | 39.38 M | 27.9 % (27.8 %) | 5.990 |
| the same with the kernels and the simulator of commit 2de5c1b (job 12745) | `k_0121_1000` | `k_0120_3000`'s command with `train.seed=1000` and the code of commit 2de5c1b; on `rtx-00` | 1000 | 3 h 22 min | 41.56 M | 29.5 % (29.4 %) | 5.999 |

- MFU compares runs only where the counted FLOPs and the number formats are the same. A shared backbone halves the
  FLOPs per transition while the rollout stays bound by the simulator, and FP8 products are counted against the FP8
  peak, which is twice the bf16 peak. Compare designs by SPS and by time per optimizer step.
- SPS between runs depends on how much the advantage filter keeps (`losses/kept_fraction`), which sets the optimizer
  steps per epoch. The like-for-like numbers are the rollout time and the time per optimizer step (section 6.11).
- The rows of jobs 7630 and 10770 were computed on 2026-11-25 from the runs' `metrics.jsonl` with the definitions
  above; the same computation reproduces the rows of run 6 and job 7498.
- **The MFU column is in one count:** the one the user confirmed on 2026-12-04 (sections 5 and 11), which the
  trainer and `spc_bench` use since commit 249b514 (2026-12-01). It counts the FLOPs the model requires: each
  encoder's valid slots only (its mean over the rollout) and, behind the max over the slots, one winning slot per
  output channel in both gradients of an encoder's second layer. The reference's trainer and every run down to
  `k_0114_3000` logged the reference's count (every slot, and those two gradients as dense products over every
  slot): their brackets. The two rows of the tuned kernels logged this count with one product against the wrong peak
  (ego's and context's second-layer weight gradient, a bf16 product, against the FP8 peak; fixed on 2026-12-04):
  their brackets are 0.03 points low.
- **How the older rows were converted** (2026-12-04; `experiments/scratch/mfu_count/mfu_table.py` on the dev PC). A
  run's MFU is the rollout's part (agent steps times the forward FLOPs) plus the update's part (trained transitions
  times the forward plus backward FLOPs). Each part is scaled by the ratio of a transition's FLOPs in the two counts,
  with `k_0120_3000`'s valid slots (lanes 34.8 of 35, partners 17.8 of 20, traffic controls 3.6 of 4, if the missing
  slots spread as in section 4.1) and an FP8 product at half weight:

  | Design | Forward, FLOPs per transition | Forward plus backward | Rollout's part | Update's part |
  |---|---|---|---|---|
  | two backbones, bf16 (down to "+ bf16 heads") | 36.99 against 37.66 M | 68.07 against 112.15 M | x 0.982 | x 0.607 |
  | one backbone, bf16 ("+ shared backbone", "+ FP8 emulation") | 19.02 against 19.36 M | 35.62 against 57.66 M | x 0.983 | x 0.618 |
  | one backbone, native FP8 (job 7498 to `k_0114_3000`), at the bf16 peak's weight | 10.24 against 10.41 M | 20.03 against 36.49 M | x 0.983 | x 0.549 |

  So for the same speed `MFU_rollout` reads 1.7 to 1.8 % lower than in the reference's count and `MFU_train` 38 to
  45 % lower. `k_0114_3000`'s 42.7 % (rollout 28.9, train 51.4) is 28.3 % (28.5 and 28.2); `k_0120_3000`'s 27.9 %
  (27.5 and 28.2) would be 42.4 % in the reference's count (27.9 and 51.9) and `k_0121_1000`'s 29.5 % (28.3 and
  30.3) 44.7 % (28.8 and 55.4). The runs whose `metrics.jsonl` is on the dev PC (jobs 7498, 7630 and 10770, the 2 T
  run and every `k_` run) were converted epoch by epoch from `MFU_rollout` and `MFU_train`, the reference's from its
  TensorBoard files. The others (run 1 to "+ FP8 emulation", jobs 11043 and 11061) were converted from the table's
  SPS and MFU: the rollout's part of an MFU is the forward FLOPs times SPS over the 8 GPUs' bf16 peak. Where both
  ways are possible they agree to 0.01 points; the table's rounding adds 0.03 points either way.
- SPS between runs on different nodes carries the nodes' difference: `k_0120_3000` on `rtx-03` is 1.3 % behind
  `k_0114_3000` on `rtx-07`, all of it in the rollout, while on one node its code is level to 0.6 % ahead (section
  6.11, "Full runs on different nodes"). `k_0121_1000` on `rtx-00` (commit 2de5c1b, another seed) is 4.2 % ahead of
  `k_0114_3000` and 5.5 % ahead of `k_0120_3000`. Its update, which compares between nodes, takes 1.95 s at a kept
  fraction of 0.35 against 2.10 and 2.08 s (-7.2 and -6.4 %; `like_for_like.py`, section 6.11). Its rollout takes
  1.30 s, as `k_0114_3000`'s (1.29 s), although its simulator's ceiling is 1.16 s against 1.21 s (`ceiling.py`): it
  runs at 89 % of the ceiling where that run ran at 94 %, the GPU slots busy for 1.28 of the 1.30 s. The faster
  simulator shows in the wait and not in the length: a collector waits 0.72 s for its workers against 0.88 s, a
  GPU slot is taken for 98.8 % of the rollout against 96.9 %, and the fastest rank's rollout takes 1.269 against
  1.267 s (why the GPU side takes that long is open, section 12). The 4.2 % against `k_0114_3000` are the
  code's, not the node's: `rtx-00`'s simulator is `rtx-07`'s (its ranks' peaks, 14.24 to 14.68 M agent steps/s
  with a mean of 14.52 M, are `rtx-07`'s 13.84 M times the code's -0.86 and +6.1 %, 14.56 M; sections 6.11 and
  6.2), and at an equal kept fraction of 0.345 the two runs make 41.63 and 39.83 M SPS (+4.5 %). Epochs 2,490 to
  2,945 of `k_0121_1000` had a rollout of 1.33 instead of 1.29 s (the GPU side 1.31 instead of 1.28 s), from one
  epoch to the next at both ends and with no other job on the node (`sacct -a -N rtx-00`): 24 s of the run's
  12,032 s, 0.2 %, cause not known.

Per epoch, means over the whole run (`profile/rollout_seconds` is the mean over the ranks; `profile/update_seconds`
contains each rank's wait for the slowest rank's rollout):

| Run | Rollout | Update | Epoch | Kept fraction |
|---|---|---|---|---|
| 0085, Python trainer | fits 6.0 to 6.2 s fixed | plus 230 to 238 ms per optimizer step | 12.7 s | |
| run 1 | 4.52 s | 7.20 s | 11.72 s | 0.282 |
| C++ (run 3) | 2.69 s | 6.63 s | 9.31 s | 0.287 |
| ReLU + RMS norm | 2.63 s | 5.79 s | 8.42 s | 0.287 |
| + bf16 heads | 2.65 s | 5.31 s | 7.95 s | 0.289 |
| + shared backbone | 2.61 s | 3.22 s | 5.83 s | 0.322 |
| + native FP8 (7498) | 2.59 s | 2.48 s | 5.06 s | 0.342 |
| native FP8, tuned (7630) | 1.91 s (slowest rank 2.07 s) | 2.24 s | 4.15 s | 0.343 |
| new defaults (10770) | 1.29 s (slowest rank 1.32 s) | 1.96 s | 3.25 s | 0.338 |
| 1,048,576-row minibatches (11043) | 1.28 s (slowest rank 1.31 s) | 1.95 s | 3.24 s | 0.375 |
| CaRL hyperparameters (11061), epochs of half the length | 0.64 s | 0.92 s | 1.56 s | 0.319 |
| 2 T samples (11078 and 11320) | 1.31 s (slowest rank 1.34 s) | 1.87 s | 3.18 s | 0.319 |
| Muon, step 0.4 (`k_0094_3000`) | 1.30 s (slowest rank 1.33 s) | 2.00 s | 3.30 s | 0.330 |
| Muon, seed 1000 (`k_0094_1000`) | 1.30 s (slowest rank 1.32 s) | 1.97 s | 3.27 s | 0.326 |
| Muon, seed 2000 (`k_0094_2000`) | 1.29 s (slowest rank 1.31 s) | 1.98 s | 3.27 s | 0.328 |
| Muon, momentum 0.98 (`k_0109_3000`) | 1.29 s (slowest rank 1.31 s) | 1.95 s | 3.24 s | 0.323 |
| Muon, momentum 0.98, seed 1000 (`k_0109_1000`) | 1.30 s (slowest rank 1.32 s) | 1.96 s | 3.26 s | 0.324 |
| Muon, momentum 0.98, 500 B samples (`k_0114_3000`) | 1.29 s (slowest rank 1.32 s) | 2.07 s | 3.36 s | 0.343 |
| the same with the tuned kernels (`k_0120_3000`, on `rtx-03`) | 1.34 s (slowest rank 1.38 s) | 2.06 s | 3.40 s | 0.346 |
| the same with commit 2de5c1b (`k_0121_1000`, on `rtx-00`) | 1.30 s (slowest rank 1.33 s) | 1.93 s | 3.23 s | 0.345 |

Last 100 epochs, where the filter keeps least and SPS is highest (MFU in the column's count, converted the same
way): 0085 11.4 to 11.5 M SPS (MFU 23.1 to 23.2 %, rollout 22 to 23 %, update 24 %); run 3 16.06 M (32.7 %, 49.3 %,
24.9 %); ReLU + RMS norm 17.10 M (35.5 %); + bf16 heads 18.31 M (38.0 %); + shared 24.73 M (27.5 %); 7498 28.00 M
(18.1 %); 7630 34.44 M (22.4 %); 10770 44.67 M (28.8 %); Muon 45.99, 46.11 and 46.00 M (28.2, 28.3 and 28.2 %; seeds
3000, 1000 and 2000), with momentum 0.98 46.59 and 46.30 M (28.6 and 28.4 %; seeds 3000 and 1000), with 500 B samples
45.21 M (28.4 %; its filter keeps more, 0.343 of the transitions over the run against 0.323), the same with the tuned
kernels 45.56 M (28.0 %), with commit 2de5c1b 45.80 M (29.1 %).

### 1.2 Evaluations

Self-play: 80,000 scenarios of 50 agents on the 8 CARLA towns in every row below; 20,000 since 2026-12-04 (section
8.3). Its infractions are collisions and leaving the road: the benchmark, as the reference's, checks neither red
lights nor stop signs. nuPlan: Val14, 1,118 scenarios, closed-loop score.
longest6: 36 routes with 3 traffic seeds, driving score (DS). Reference columns: the user's evaluations of run 0085's
seeds, and seed 1000's checkpoint through this repository's pipeline for CARLA. The longest6 v2 scores of this table
were driven with the reference's goal radius (10 m), acceleration cap (2.5 m/s²) and stop lines; since 2026-12-12 the
job's defaults are 5 m, 2.6 m/s² and lines across the lanes (user, section 11), so a later score does not compare
directly with them: `k_0162_1000` has 67.43 with the new ones (job 15126) and 71.26 with the old.

| Run | nuPlan reactive | nuPlan non-reactive | longest6 v2 DS | longest6 v1 DS | Self-play infractions (km per infraction) | Self-play lane-centre rate | AlpaSim score |
|---|---|---|---|---|---|---|---|
| 0085, seeds 1000 / 2000 / 3000 | 0.9176 / 0.9177 / 0.9202 | 0.8763 / 0.8697 / 0.8792 | 55.37 (seed 1000) | 86.14 (seed 1000) | 19 to 32 (561,000 to 949,000) | 0.8401 / 0.8450 / 0.8308 | |
| the reference's ten finished runs 0078 to 0085 | 0.9166 to 0.9298 | 0.8526 to 0.8864 | | | | mean 0.836, standard deviation 0.009 | |
| run 1 | 0.9122 | 0.8671 | 60.49 | 90.80 | 38 (479,788) | 0.8104 | |
| C++ (run 3) | 0.9183 | 0.8782 | 64.36 | 89.31 | 45 (399,986); `spc_eval`: 33 (545,395) | 0.8298 | |
| ReLU + RMS norm | 0.9201 | 0.8699 | 65.32 | 89.92 | 22 (802,514) | 0.8293 | |
| + bf16 heads | 0.9165 | 0.8735 | 62.70 | 88.15 | 53 (330,523) | 0.8315 | |
| + shared backbone | 0.9121 | 0.8808 | 73.13 | 91.67 | 71 (254,114); `spc_eval`: 58 (311,082) | 0.8214 | |
| + FP8 emulation | 0.9064 | 0.8851 | 69.66 +- 5.36 | 89.39 +- 0.73 | 77 (225,712) | 0.838 | |
| + native FP8, seed 1000 (7498) | 0.9093 | 0.8747 | 64.97 | 89.77 +- 1.96 | 120 (146,282) | | |
| native FP8, tuned, seed 2000 (7630) | 0.9035 | 0.8739 | 65.58 +- 2.77 | 90.09 +- 2.33 | 57 (307,443) | | |
| new defaults, seed 3000 (10770) | 0.9063 | 0.8804 | 76.41 +- 3.54 | 90.84 +- 1.22 | 136 (128,529) | 0.8241 | 0.7427 |
| 1,048,576-row minibatches, learning rate 0.001 (11043) | 0.9095 | 0.8781 | 69.90 +- 0.75 | 90.40 +- 3.39 | 106 (160,089) | 0.8291 | |
| CaRL hyperparameters (11061) | 0.9248 | 0.8671 | 56.65 +- 2.14 | 82.72 +- 1.17 | 7,345 (2,456) | 0.7293 | |
| 2 T samples (11078 and 11320) | 0.9065 | 0.8680 | 67.75 +- 2.20 | 89.15 +- 2.52 | 90 (199,530) | 0.7952 | |
| Muon, step 0.4 (`k_0094_3000`) | 0.9017 | 0.8649 | 68.75 +- 0.29 | 88.63 +- 1.38 | 32 (564,025) | 0.8150 | |
| CaRL-style reward (`env.reward_mode=carl`, `k_0101_3000`) | 0.8830 | 0.8492 | 58.13 +- 4.60 | | 806 (22,386) | 0.8766 | |
| CaRL reward with Muon, overspeed and wrong-way strengths 0.9 (`k_0105_3000`) | 0.9049 | 0.8587 | 59.96 +- 2.23 | | 682 (26,072) | 0.9054 | 0.7498 |
| the same with GigaFlow's infraction penalties (`k_0111_3000`) | 0.8891 | 0.8497 | 63.17 +- 2.34 | | 78 (227,443) | 0.8760 | 0.7218 |
| the same with wrong way and overspeed priced over a fixed 30 m (`k_0113_3000`, stopped by the study's deadline at 877 B samples) | 0.9021 | 0.8507 | 66.63 +- 1.51 | | 73 (236,763) | 0.9045 | 0.7218 |
| Muon, momentum 0.98: the defaults from 2026-12-01, with 1 T samples (`k_0109_3000`) | 0.9174 | 0.8853 | 70.19 +- 3.26 | | 69 (257,296) | 0.8190 | 0.7453 |
| the same with 500 B samples (`k_0114_3000`) | 0.9171 | 0.8922 | 64.43 +- 3.11 | | 121 (148,706) | 0.8159 | 0.7307 |
| the 500 B run again with the tuned kernels of commit c8c1548 (`k_0120_3000`) | 0.9123 | 0.8787 | 67.76 +- 0.80 | | 84 (211,538) | 0.8269 | 0.7140 |
| the tuned kernels with 300 B samples: the defaults of 2026-12-04 to 2026-12-07 (`k_0117_3000`) | 0.9066 | 0.8780 | 61.57 +- 2.04 | | 96 (182,778) | 0.8237 | 0.7338 |
| the same with log replay on the nuPlan train split, 7 GPUs, seed 1000 (`k_0123_1000`, `docs/history/log_replay.md`: self-play score 0.0008 in training) | 0.8580 | 0.8437 | | | | | 0.7905 |
| the same with the fix of the route's end (`k_0124_1000`, `docs/history/log_replay.md`: self-play score 0.63 in training) | 0.9130 | 0.9057 | 64.32 | | 177 (14,162) | 0.8080 | 0.8594 |
| the same with 8 GPUs and seed 3000 (`k_0124_3000`) | 0.9070 | 0.9111 | 64.37 | | 171 (24,337) | 0.8287 | 0.8818 |
| `k_0124_1000` with replay goals 35 to 350 m apart (`k_0125_1000`) | 0.9327 | 0.9198 | 70.77 | | 47 (93,514) | 0.8208 | 0.8770 |
| the same with the red-light rule by lane (its first version), 8 GPUs, seed 3000 (`k_0126_3000`) | 0.9324 | 0.9342 | 63.58 | | 63 (67,687) | 0.8540 | 0.8945 |
| `k_0125_1000` with the rule by lane's second version: the defaults since 2026-12-07 (`k_0127_1000`) | 0.9359 | 0.9265 | 72.03 | | 57 (76,243) | 0.8448 | 0.8853 |
| the same with 10 % of the replay episodes from NuRec (`k_0128_1000`) | 0.9301 | 0.9225 | 63.84 | | 55 (78,867) | 0.8183 | 0.9001 |
| the same with the red-light rule's third version, no starts off the road and the route's end as a truncation (`k_0129_1000`) | 0.9352 | 0.9314 | 62.64 | | 49 (88,970) | 0.8264 | 0.9023 |
| the same, but at the route's end the goal is paid and the ego goes on in another scenario (`k_0130_1000`) | 0.9273 | 0.9248 | 66.48 | | 47 (89,749) | 0.8287 | 0.9146 |
| the same with the advantage filter's threshold on a quantile (`k_0131_1000`, `docs/history/log_replay.md`) | 0.9263 | 0.9217 | 60.15 | | 45 (91,765) | 0.841 | 0.9037 |
| `k_0129_1000`'s setting, the defaults since 2026-12-07, with 100 B samples (`k_0132_1000`) | 0.9310 | 0.9304 | **73.62** | | 72 (58,698) | 0.837 | **0.9165** |
| the same with at most 30 cars on Town04 and Town06 (`k_0136_1000`, 100 B) | 0.9337 | 0.9294 | 73.34 | | 72 (58,420) | 0.845 | 0.9008 |
| `k_0129_1000` with at most 30 cars on Town04 and Town06 (`k_0139_1000`, 300 B) | 0.9367 | 0.9174 | 63.30 | | 49 (88,099) | 0.827 | 0.9094 |
| `k_0136_1000` with only the replay ego's own faults counted (`k_0141_1000`, 100 B) | 0.9366 | **0.9347** | 65.45 | | 182 (23,339) | 0.852 | |
| the same and a replay car that can drive its log (`k_0142_1000`, 100 B) | 0.9363 | 0.9230 | 72.63 | | 174 (24,914) | 0.812 | |
| the same with NuRec's highway scenes eight times as often (`k_0144_1000`, 100 B) | 0.9346 | 0.9269 | | | 165 (25,611) | 0.823 | |
| `k_0136_1000` with a replay car that can drive its log and hits from behind excused (`k_0146_1000`, 100 B) | 0.9232 | 0.9279 | 68.61 | | 79 (52,827) | 0.839 | 0.9117 |
| `k_0129_1000` with the same two replay settings (`k_0148_1000`, 300 B) | 0.9224 | 0.9111 | 70.66 | | 45 (95,714) | 0.814 | 0.9630 (corrected steering; `k_0129_1000` 0.9183) |
| `k_0132_1000` with a replay car that can drive its log (`k_0149_1000`, 100 B) | 0.9352 | 0.9288 | 65.21 | | 110 (38,337) | 0.837 | 0.9364 (corrected steering; `k_0132_1000` 0.9248) |
| `k_0129_1000` with a replay car that can drive its log: the defaults from 2026-12-08 to 2026-12-13 (`k_0151_1000`, 300 B) | 0.9382 | 0.9309 | 65.89 | | 42 (104,181) | 0.840 | 0.9338 (corrected steering; `k_0129_1000` 0.9183) |
| `k_0151_1000` with parking goals, the time limit as a terminal, a replay route that ends with the log and replay goals 20 to 60 m apart (`k_0153_1000`, 300 B; `docs/history/highway_130.md`, "What a log's end is worth"; a failure by the user's word, its two new options removed on 2026-12-09) | 0.9142 | 0.8871 | 65.54 | | 153 (31,143) | 0.825 | 0.9376 (corrected steering; 5.3 km per at-fault incident against `k_0151_1000`'s 8.9) |
| `k_0151_1000` with `env.human_pose_reward=0.01` (`k_0154_1000`, 300 B; a replay scene's value ran away from epoch 2,189 on, so the model is a damaged one; `docs/history/human_pose_reward.md`) | 0.9320 | 0.9199 | 65.94 | | 45 (87,435) | 0.809 | (job 14696 failed) |
| the same with `extensions.truncation_value_max=30` (`k_0155_1000`, 300 B; all AlpaSim scores of the human-pose runs with corrected steering) | 0.9360 | 0.9234 | 66.15 | | 42 (103,260) | 0.832 | 0.9570 |
| `k_0155_1000` with the reward at 0.05 (`k_0159_1000`, 300 B) | 0.9195 | 0.9102 | 65.36 | | 49 (88,789) | 0.810 | 0.9246 |
| at 0.1 (`k_0156_1000`, 300 B) | 0.9031 | 0.9056 | 55.63 | | 88 (47,593) | 0.790 | 0.9087 |
| at 0.15 (`k_0160_1000`, 300 B) | 0.9012 | 0.9009 | 45.75 | | 175 (21,606) | 0.843 | 0.9171 |
| at 0.3 (`k_0157_1000`, 300 B; does not learn self-play) | 0.8411 | 0.8528 | 32.14 | | 3,997 (602) | 0.844 | 0.8846 |
| `k_0151_1000` with the braking limit drawn from 5 to 11 m/s² per agent (`k_0161_1000`, 300 B; CARLA told 7) | 0.9297 | 0.9269 | 70.84 | | 84 (52,098) | 0.835 | 0.9516 (corrected steering) |
| `k_0161_1000` with C_acc drawn up to 3.0 (`k_0162_1000`, 300 B; CARLA told 7; told 6.1 m/s² of acceleration too, longest6 v2 is 69.04, the number on wandb) | 0.9300 | 0.9180 | 71.26 | | 60 (71,492) | 0.822 | **0.9629** (corrected steering) |
| `k_0162_1000` with wrecks that leave once someone waits for them: the defaults of 2026-12-13 (`k_0163_1000`, 300 B; `env.wreck_clear_share=0.75`; CARLA with the defaults of 2026-12-12 and told 7, to compare with `k_0162_1000`'s 67.43) | 0.9349 | 0.9273 | 70.21 | | 71 (61,712) | 0.834 | 0.9369 (corrected steering) |
| `k_0162_1000` with a training car that turns about its rear axle (`k_0164_1000`, 300 B, as the next four; `docs/history/vehicle_dynamics.md`, "What came of the five runs"; CARLA told 7 and with the defaults of 2026-12-12, to compare with 67.43) | 0.9310 | 0.9093 | 62.98 | | 55 (79,486) | 0.819 | 0.9564 (corrected steering; 41.0 km per at-fault incident against `k_0162_1000`'s 11.8) |
| `k_0162_1000` with the steering limit drawn up to 0.85 rad and told (`k_0165_1000`; CARLA told 0.83 rad) | 0.9337 | 0.9256 | 73.01 | | 37 (114,794) | 0.843 | 0.9467 (corrected steering; 16.3 km) |
| `k_0162_1000` with hidden understeer, lags and steering offsets, and the measured motion shown (`k_0166_1000`) | 0.9357 | 0.9288 | 70.25 | | 44 (94,321) | 0.821 | 0.9468 (corrected steering; 9.0 km; 0.9423 and 8.0 km without) |
| `k_0162_1000` with the lateral limit drawn up to 8 m/s² and told, swerves of 15 m/s³ and the grip circle (`k_0167_1000`; CARLA told 7 m/s² of cornering) | **0.9391** | 0.9281 | 66.71 | | 43 (100,946) | 0.828 | 0.9559 (corrected steering; 20.6 km) |
| `k_0162_1000` with the options of all four, which are defaults since 2026-12-14 (`k_0168_1000`; CARLA told 0.83 rad and 7 m/s² of cornering) | 0.9336 | 0.9174 | 65.23 | | 82 (51,201) | 0.820 | 0.9613 (corrected steering; 27.4 km; 0.9516 and 13.6 km without) |
| `k_0168_1000`'s car with `k_0163_1000`'s wrecks, seed 2000 (`k_0169_2000`, 300 B: the defaults of 2026-12-14 as they were until the swerves left them that day; CARLA told 0.83 rad and 7 m/s² of cornering; `docs/history/vehicle_dynamics.md`, its last section) | 0.9339 | 0.9274 | 66.85 | | 30 (141,056) | 0.820 | 0.9424 (corrected steering; 20.2 km) |
| `k_0132_1000` with the comfort bounds for braking and cornering at 4.05 m/s² (`k_0147_1000`, 100 B) | 0.9261 | 0.9211 | 57.15 | | 145 (31,456) | 0.820 | 0.9316 (corrected steering; `k_0132_1000` 0.9248) |

- The runs down to the shared backbone were evaluated with the reference's Python pipeline; the two `spc_eval` numbers
  are the C++ self-play evaluation of the same checkpoints. From the FP8 emulation run on, self-play is `spc_eval`.
  Job 7498's CARLA evaluations ran with the Python policy server, those of job 7630 and of every later run with the
  C++ servers.
- CARLA Town13 validation (Leaderboard 2.0's 20 validation routes, three seeds) has no column yet:
  `k_0151_1000` DS 7.00, route completion 11.19 % with the harness of commit 0b528ac (job 14998, 2026-12-11; DS 2.92
  and 9.51 % with the harness of 2026-12-09, job 14772; `eval/README.md`, "CARLA Town13 validation").
  `k_0161_1000` (the braking limit drawn per agent) told 7 m/s², with the harness of 4c2efd3 (the ego's true size, no
  standstill deadband, unpadded bicycles, the heading while backing up): DS 6.43, route completion 33.70 % (job
  15024). 8 of the 60 runs completed their route (none in job 14998), none ended blocked (8), the average speed
  14.7 km/h (11.2). The driving score stays because the runs go three times as far: infraction penalty 0.51 (0.80),
  vehicle collisions 0.66 per km (0.25), most on routes 5, 15, 6 and 7 (6 to 10 per run). The 8 routes that start
  from a parking lane complete 11 % (5 to 19), the other 12 49 % (18 to 68). Model and harness both differ from job
  14998; the told limit made no difference (job 15025, not told: DS 7.05, 31.86 %).
  The same harness and 7 m/s² with more acceleration told (`COSIM_ACCEL_LIMIT_MPS2`): `k_0161_1000` at 3.75 m/s² DS
  6.45, 34.85 % (job 15027); `k_0162_1000` at 2.5 DS 5.40, 37.23 % (job 15035), at 2.95 DS 5.61, 32.71 % (job 15089),
  at 2.95 with a goal radius of 2 m instead of 10 DS 6.22, 39.80 % (job 15091), at 6.1 DS 5.97, 30.07 % (job 15032, the
  number on wandb). No two of these seven differ by two standard errors: that of a difference over the 20 routes is 0.6
  to 1.4 in DS and 3.4 to 6.8 points in route completion, and the three seeds of one job lie up to 28 points apart.
  `docs/history/town13_val.md`, "The acceleration cap in the CARLA evaluations".
  The normalized driving score (NDS: `results.csv`, "Avg. Normalized DS"; user, 2026-12-12: "more robust to the
  exponential nature of collisions") shows the progress that DS hides: `k_0151_1000` 1.69 (job 14772), 1.90 (14799), 5.68
  (14998), and with the current harness and stop lines across the lanes 7.07 and 6.94 (job 15068, two evaluations: DS
  6.78 and 7.18, 25.5 and 21.0 %); `k_0161_1000` 8.69 (job 15024); `k_0162_1000` 9.72 (job 15035). With that model a goal
  radius of 3 to 7 m gave 43 to 48 % (8 to 10 m: 37 to 39 %; +8.5 +- 2.4 points) and an NDS of 9.3 to 11.9 (9.2 to 10.2), and no cap from 2.6 to 2.95 m/s² changed
  a score beyond the noise (`eval/README.md`, "The goal radius"). All of it is from before the defaults of 2026-12-12
  (goal radius 5 m, cap 2.6 m/s², stop lines across the lanes; section 11), as far as no other value is given; with them
  `k_0162_1000` has DS 4.88, 44.0 % and NDS 10.05 (job 15125), and `k_0163_1000`, the same training with wrecks that leave
  once someone waits for them, DS 7.93, 56.0 % and NDS 16.26 (job 15154). Five more trainings of `k_0162_1000`'s settings with
  other changes lie at 20.0, 32.1, 29.8, 27.4 and 45.5 % and an NDS of 6.35, 10.31, 7.07, 9.36 and 12.19 (`k_0164_1000` to
  `k_0168_1000`, the car's options; jobs 15174, 15178, 15182, 15187 and 15191), and `k_0169_2000`, the wrecks and all the car's
  options together, has DS 5.42, 48.9 % and NDS 10.51 (job 15251), so one training says little about a change of ten points (`docs/history/town13_val.md`, "Blocked turns").
  All of these are without the goal settings that are Town13's defaults since commit cb48f91 (2026-12-14: the goals' lanes corrected, turn
  gates of 2 m, parked vehicles sent only within the ego's reach of 3 s; section 11). With them: `k_0163_1000` DS 9.89, 65.7 %, NDS 22.74 (job
  15399), `k_0169_2000` 4.0, 68.4 %, 13.6 (jobs 15412 to 15416), `k_0170_2000` 6.5, 52.4 %, 13.9 (15418; 5.75, 40.3 %, 9.09 without, 15367) and
  `k_0171_2000` 7.6, 43.5 %, 12.1 (15419; 7.51, 28.5 %, 7.67 without, 15372): over the four +14.4 +- 4.0 points of route completion and +4.7
  +- 1.4 NDS, the DS unchanged (`eval/README.md`, "Goal lanes and turn gates").
- AlpaSim (official score, 400 scenes: protocol 405, the evaluations' until 2026-12-14; since 2026-12-15 they run protocol
  441, whose numbers do not belong into this column, and the job no longer has 405, section 8.3. Its first runs of ours,
  with the corrected steering: `k_0163_1000` 0.9181 with 6.37 km per at-fault incident, `k_0170_2000` 0.9488 with 12.96
  km, `k_0171_2000` 0.9326 with 8.83 km, jobs 15432 to 15434, where protocol 405 gave them 0.9369, 0.9561 and 0.9422;
  scene by scene 170 is 0.031 +- 0.013 above 163 and 171 0.016 +- 0.011 below 170): the reference's run 86
  model (`reference_runs/k_scaled_0086_1000`) 0.7901,
  with the reference's pipeline (the user's job 6823) and with `spc_alpasim`; since 2026-11-29 in every evaluation
  suite (user). Job 10770's run 0.7427 (5.83 km per at-fault incident, a collision in 11.5 % of the scenes) and
  `k_0105_3000` 0.7498 (5.19 km, 14.0 %), jobs 11980 and 11979 with the tree `carl_gf`'s `spc_alpasim`: the CaRL
  reward and the GigaFlow reward score alike here (run 86: 8.3 % of scenes with a collision, relative progress 0.79
  against 0.74 in both). `k_0111_3000` 0.7218 (4.74 km, 15.0 %, relative progress 0.71; job 11983). Muon with
  momentum 0.98 (the same tree): `k_0109_3000` 0.7453 (5.28 km, 12.5 %, relative progress 0.73; job 12253),
  `k_0114_3000` with 500 B samples 0.7307 (4.59 km, 10.3 %, 0.74; job 12265), and that run again with the tuned
  kernels, `k_0120_3000`, 0.7140 (7.75 km, 15.0 %, 0.72; job 12545, the programs of commit c8c1548). Those two
  trainings of one recipe differ by 0.017, the one measurement of what AlpaSim resolves between runs (section 8.3);
  a count of N scenes carries an error of about the square root of N. The tuned kernels with 300 B samples,
  `k_0117_3000`: 0.7338 (5.36 km, 11.0 %, 0.74; job 12713, the same programs). Every score of the column is AlpaSim
  b52dbf2's. Since 2026-12-04 the checkout is b04a6ad (section 11), whose corridor verdict scores the same drives of
  `k_0117_3000` 0.8138 (job 13030): set a new evaluation against an older run only after evaluating that run again
  (section 8.3). With b04a6ad the reference's run 0085, seed 1000 (the released opengigaflow v1.0.0 weights,
  `reference_runs/opengigaflow_v_1_0_0_seed_1000`) scores 0.8898 on the same 400 scenes (job 13072: 8.80 km
  between at-fault incidents, which 8 of the 400 rollouts had; relative progress 0.876), against that 0.8138
  (5.36 km, relative progress 0.826). The released weights' own evaluation is another protocol
  (441 scenes, another teacher; section 8.3), whose numbers do not belong into this column. The log-replay runs, the
  same protocol (AlpaSim b04a6ad with its renderer; their first evaluations ran no scene, `eval/README.md`, "AlpaSim
  without its renderer"): `k_0123_1000` 0.7905 (job 13659: 2.58 km between at-fault incidents, relative progress
  0.73), `k_0124_1000` 0.8594 (job 13658: 8.59 km, 0.77), `k_0124_3000` 0.8818 (job 13657: 8.75 km, 0.79),
  `k_0125_1000` 0.8770 (job 13655: 5.45 km, 0.80), `k_0126_3000` 0.8945 (job 13656: 11.83 km, 0.79), `k_0127_1000`
  0.8853 (job 13714: 8.72 km, 0.80), `k_0128_1000` with NuRec 0.9001 (job 13840: 6.25 km, 0.85; `docs/history/log_replay.md`), `k_0129_1000` 0.9023 (job 13879: 8.30 km; `docs/history/log_replay.md`), against
  `k_0117_3000`'s 0.8138 (5.36 km, 0.83) and run 0085's 0.8898 (8.80 km,
  0.88): log replay raises AlpaSim's score by having fewer at-fault incidents at a little less progress.
- How much these numbers resolve is in section 8.3. In short: an infraction count N carries a counting error of about
  the square root of N, three seeds of one recipe gave 57, 120 and 136, and one longest6 evaluation resolves about 5
  DS. The two 500 B rows are one recipe and seed trained twice (kernels that differ in the last bits): they differ
  by 0.005 and 0.014 in nuPlan, 3.3 DS in longest6, a factor of 1.4 in km per infraction, 0.011 in the lane-centre
  rate and 0.017 in AlpaSim.
- Since 2026-11-26 longest6 v1 runs only when asked for (section 2.4), so later rows may leave its column empty.

### 1.3 What each step showed

- **This trainer with the reference design** is the reference's trainer by every test made (section 4.4). Its two runs
  ended inside run 0085's seed range in training return, nuPlan and CARLA, and at the unfavourable edge of that range
  in the self-play lane-centre rate and infraction count, inside the spread of the reference's run 81 seeds. The user
  closed the question of a third seed on 2026-11-23 ("Not needed").
- **ReLU trunk and RMSNorm encoders** (the "second design"): +6 % SPS at the end of a run, 4 % less training return
  (5.643 against 5.906, outside the seeds' range), evaluations like the reference design, a little smoother and slower
  on the road. It learns later at the start: at epoch 300 it was below every run of the reference design, by epoch
  1,000 inside their spread. Two seeds of one design differ as much at epoch 300, so never judge a design from a
  300-epoch run.
- **bf16 heads**: +7 % SPS at the end of a run, the same training return. Its self-play result has 16 agents leaving
  the road in Town07, where this trainer's other runs and the reference's recent seeds have 0 to 7 infractions of any
  kind. That weakness is in this run's weights, not in the head's precision at inference: the same weights evaluated
  with float32 heads gave 74 infractions against 53, and float32-trained weights evaluated with bf16 heads were
  unchanged. One seed only.
- **Shared backbone**: +35 % SPS at the end of a run, +37 % over the whole run, the same training return, a score
  0.011 lower, better CARLA and nuPlan non-reactive, worse nuPlan reactive and self-play infractions. Training is less
  stable: nine sudden score drops (epochs 1,156 to 4,436; a drop is a mean score of 20 epochs more than 0.12 below
  that of the 20 epochs that ended 20 epochs earlier), each made up within a few hundred epochs. The untested reading:
  the value loss's gradient goes through the features the actor reads and is clipped together with the policy's, so a
  jump of the value loss shrinks the policy's update. Three untested remedies: weigh the critic's gradient into the
  backbone down (or lower `train.vf_coef`, which was never tuned for one backbone); clip the two contributions
  separately; share the encoders only (about 0.68 instead of 0.54 of the two-network update time).
- **FP8**: the emulation run lost no return (5.740 against 5.649). The three native runs (jobs 7498, 7630 and 10770:
  seeds 1000, 2000 and 3000, the third with the new defaults) have 5.636, 5.633 and 5.686. Against the one bf16 run:
  nuPlan reactive 0.904 to 0.909 against 0.912 and non-reactive 0.874 to 0.880 against 0.881; longest6 v1 89.8, 90.1
  and 90.8 against 91.7; longest6 v2 65.0, 65.6 and 76.4 against 73.1 (the other designs' runs: 62.7 to 65.3);
  self-play 120, 57 and 136 infractions against 71. The FP8 seeds differ more from each other, in self-play and in
  longest6 v2, than they differ from bf16; one bf16 seed is all there is to compare with.
- **Executors, sticky FP8 scales and the simulator passes** (job 10770 against 7630): 41.25 against 32.32 M SPS over
  the whole run (+27.6 %) at a final return of 5.686 against 5.633. Rollouts take 1.29 s against 1.91 s and run at
  95.4 % of the simulator's ceiling against 88.5 %; the slowest rank is 0.03 s behind the mean where it was 0.15 s;
  `MFU_train` is 29.3 % against 25.9 % (53.3 against 47.2 % as logged, section 1.1).
- **Minibatches of 1,048,576 rows per GPU with twice the learning rate** (job 11043 against 10770, same seed): 10 %
  less training return (5.110 against 5.686; score 0.746 against 0.785) at the same speed (41.49 against 41.25 M
  SPS). The run was behind at every stage (return 1.99 against 3.35 over epochs 1,001 to 2,000, 3.24 against 5.10
  over 4,001 to 5,000) and less stable: 19 sudden score drops against 6. In 18 epochs its logged KL was above 0.05,
  in 6 of them above 1 (up to 13,879), with an ordinary clip fraction in the same epochs, so a few rows with an
  extreme probability ratio and not a jump of the policy; job 10770 has no such epoch. Which rows those were was not
  looked into. An optimizer step covers 8.39 M rows here, and the run took 95,649 optimizer steps where job 10770
  took 252,942 (38 %), over the same number of trained rows (100.3 against 99.5 billion per rank: each pass drops
  more of the kept rows, section 6.8, but the filter kept more, 0.375 against 0.338). Twice the learning rate did not
  make up for the missing steps. For scale: the reference's multi-node script trains 12.6 M rows per step at 0.0015,
  a quarter of the single-node steps per sample at three times the rate. Its evaluations do not show the lower
  return: every score lies among those of the three native FP8 seeds of the baseline (section 1.2).
- **The CaRL hyperparameters** (job 11061 against 10770, same seed; values from arXiv 2504.17838, table 9, and from
  the code at github.com/autonomousvision/CaRL for what the table leaves out, with this trainer's env count and the
  fixed-count advantage filter in place of CaRL's four minibatches per pass; settings
  `train.learning_rate=0.00025 train.gamma=0.99 train.clip_coef=0.1 train.vf_clip_coef=0.1 train.bptt_horizon=64`
  `train.adv_filter_fixed_minibatch_count=4 train.minibatch_size=524288 train.max_minibatch_size=524288`
  `train.adam_eps=1e-5 train.adam_weight_decay=0 train.separate_grad_clip=false`): less than half the training
  return after 1 T samples (2.605 against 5.686; score 0.444 against 0.785; 3.3 goals per episode against 6.8) at
  42.91 M SPS. It was still rising at the end: 1.26 at half of the samples, 2.09 at three quarters. Explained variance
  0.57 at a tenth of the samples and 0.93 at the end (job 10770: 0.96 after 11 B samples). 178,824 optimizer steps
  of 4.19 M rows. Evaluations: nuPlan reactive 0.9248, the highest of this trainer's runs, and non-reactive 0.8671;
  longest6 v2 56.7 and v1 82.7, the lowest of all runs; in self-play 7,345 infractions in 80,000 episodes (2,456 km
  per infraction; the other runs 22 to 136) and a lane-centre rate of 0.729 (the others 0.810 to 0.838).
  Why it is behind (2026-11-26, from both runs' `metrics.jsonl` and final
  `trainer_state.safetensors`): it learned the baseline's way, only later, reaching each level of goals, return and
  score after 3.2 to 7.7 times the samples. At equal goals per episode the two runs drive alike (the CaRL run with
  somewhat fewer infractions, 0.17 against 0.20 per agent at 3 goals, and more episodes without a goal); its final
  level is the baseline's at 111 to 116 B samples. Each sample moved its weights less: half the learning rate; 0.71
  of the optimizer steps per sample (0.32 in the first billion, where the threshold filter keeps 0.8 to 0.9 of the
  valid transitions and the fixed count a third); and `train.adam_eps=1e-5`, about the size of a typical parameter's
  gradient here (section 7.4), so that Adam's steps kept about 0.6 of their size and the critic head's about 0.07.
  Learning rate times optimizer steps times that share sums to 0.22 of the baseline's, and measured in that sum the
  CaRL run reached every level at 0.74 to 1.31 of the baseline's amount. Its weights ended 0.29 times as far from the
  initial weights both runs share as the baseline's (critic head 0.18). Its critic stayed weaker: explained variance
  0.4 to 0.8 between 2 and 250 B samples against 0.93 to 0.98, and in the first 6 B samples every kept transition's
  |advantage| exceeded the value clip of 0.1. The shorter discount, the two clips and the horizon cannot be told
  apart in this run; the line-up leaves little room for them. The per-epoch KL is no measure of update size in these
  FP8 runs: it fell 7-fold while the learning rate fell 5,000-fold.
- **2 T samples instead of 1 T** (jobs 11078 and 11320 against 10770: the same settings and seed with
  `train.total_timesteps=2000000000000`, so the cosine schedule spans the 2 T): final return 6.012 against 5.686
  (+5.7 %; score 0.801 against 0.785, 7.17 goals per episode against 6.80) at 42.20 M SPS, in 13 h 18 min of
  training. The configuration's three FP8 seeds ended 1 T between 5.633 and 5.686; this is one seed. The return,
  mean of the 100 epochs before each mark: 2.07 against 1.31 at 100 B, then behind job 10770 (3.32 against 4.62 at
  400 B, 5.02 against 5.52 at 800 B, 5.41 against 5.69 at 1 T, where its learning rate was still half the start
  value), job 10770's final return at about 1.4 T, 5.92 at 1.6 T and 6.07 at 1.8 T. 12 sudden score drops (the
  definition above) against job 10770's 6, all but one in its first 0.6 T, where its learning rate stayed higher.
  478,986 optimizer steps. The resume at epoch 7,150 shows as one more drop: every scenario starts afresh, the score
  fell to 0.006 and was back at 0.76 after 9 epochs. The evaluations do not show the higher return beyond their noise
  (section 8.3): nuPlan reactive 0.9065 and non-reactive 0.8680 against job 10770's 0.9063 and 0.8804, longest6 v2
  67.8 and v1 89.2 against 76.4 and 90.8 (the native FP8 runs before had 65.0 and 65.6 in v2), self-play 90
  infractions against 136 (the three seeds of the 1 T runs: 57 to 136). Its lane-centre rate, 0.795 against 0.824, is
  the lowest of the runs with a normal return (the others 0.810 to 0.838).
- **Muon** (`extensions.optimizer=muon` with step 0.4, momentum 0.95 and weight decay 0.01, its first defaults; three
  seeds against the configuration's three AdamW seeds, 2026-11-27 to 29; the study in section 1.6): final return
  6.212, 6.212 and 6.228 (seeds 3000, 1000 and 2000) against 5.686, 5.636 and 5.633, so **+0.566 (+10.0 %)**; every
  Muon seed ends at least 0.525 above every AdamW seed, ten times the AdamW seeds' range of 0.053. Ahead at every
  mark (0.29 to 1.03 against -0.19 to -0.14 at 30 B, 3.1 to 3.5 against 1.5 to 2.0 at 100 B); its 50 B mean reaches
  the AdamW seeds' mean final return (5.652) at 680 to 696 B. AdamW with 2 T samples (above) ended at 6.012. Cost:
  SPS 40.60 to 41.03 M against job 10770's 41.25 M (update 1.97 to 2.00 s against 1.96 s). The tuning, one seed
  each: step 0.2 6.044, 0.6 6.224, 0.8 6.203 (flat from 0.4 to 0.8, 0.4 fastest on the way), weight decay 0.1
  6.205 and 0 6.150 (0.01 stays), the AdamW part's learning rate halved 6.147 and doubled 6.230 (5e-4 stays),
  momentum 0.9 6.074, **0.98 6.267 and 6.259** (seeds 3000 and 1000: mean 6.263, +0.046 over 0.95's three seeds,
  both above all three and ahead of them from 500 B on) and 0.99 6.235 (the lowest entropy at the end, 1.19 against
  1.30 to 1.35). So the best setting is momentum 0.98 with the rest unchanged; since 2026-12-01 this whole
  configuration is the default (section 4.3). **With 500 B samples** (`k_0114_3000`, the cosine schedule over the
  500 B; 3 h 32 min) it ends at **6.004**: 0.35 above AdamW's 1 T seeds, level with AdamW's 2 T run (6.012) and 0.26
  below its own 1 T run; over 100 epochs the 1 T Muon seeds pass 6.004 at 769 and 780 B, the AdamW 1 T seeds never.
  The evaluations (five Muon runs, all seed 3000; section 1.6) show the higher return beyond their noise at most
  in nuPlan's reactive score, where the three momentum-0.98 runs with 500 B and 1 T are above every AdamW seed
  (`k_0094_3000`, momentum 0.95, was just below them); in the non-reactive score the 500 B run of the tuned
  kernels (`k_0120_3000`) is inside the AdamW seeds' range. In longest6 v2 these runs score 64.4 to 70.2 against
  the AdamW seeds' 65.0 to 76.4 (job 10770 is their high end, 9 and 12 above the two 500 B runs); in self-play
  148,706 to 564,025 km per infraction against 128,529 to 307,443; in AlpaSim the 1 T run is level with job 10770
  (0.7453 against 0.7427), the two 500 B runs 0.012 and 0.029 below, 0.017 apart. So 500 B of Muon give about
  what 1 T of AdamW gives, in half the time; Muon's 1 T run is ahead of both 500 B runs in longest6, self-play
  and AlpaSim, by about what the two 500 B runs differ by, and level in nuPlan. The 300 B run (`k_0117_3000`,
  AdamW's 1 T return) is level with job 10770 in nuPlan, self-play and AlpaSim and below every AdamW seed in
  longest6 (61.6, 14.8 below job 10770). The AdamW seeds drew their actions with the old
  sampler, the Muon seeds with the fixed one (section 7): in Muon the fix moved seed 3000's return by +0.025, and in
  the AdamW runs the sampler's draws of 0 caused no KL outliers.
- **A CaRL-style reward** (`env.reward_mode=carl`, the user's design, `sim/README.md` "CaRL reward mode"; the runs
  `k_0101_3000`, `k_0105_3000`, `k_0111_3000` and `k_0113_3000` against job 10770, 2026-11-28 to 2026-12-01). Alone it
  gave more goals and more infractions. Overspeed and wrong-way strengths of 0.9 with Muon fixed what they price, not
  the hard infractions. With GigaFlow's infraction penalties self-play's hard infractions fell to the GigaFlow reward's
  level, the other evaluations did not follow, and wrong-way driving doubled. Every run's numbers, the pricing over a
  fixed 30 m and the lane-centre rate under this reward: `docs/history/carl_reward.md`.

### 1.4 Training return against samples, and what a run costs

From the three runs of the fastest configuration (7498, 7630, 10770), mean over the last 20 % of the epochs before
each mark. An epoch is 134,217,728 transitions: 1 B is 7 epochs, 100 B 745, 1 T 7,451.

| Samples | 1 B | 10 B | 30 B | 100 B | 300 B | 1 T |
|---|---|---|---|---|---|---|
| `environment/episode_return` | -0.80 | -0.32 | -0.16 | 1.75 | 3.68 | 5.67 |
| `environment/num_goals_reached` | 0.007 | 0.011 | 0.07 | 2.4 | 4.6 | 6.7 |
| Time on one 8-GPU node (job 10770) | | 4.7 min | 12 min | 44 min | 2.16 h | 6.7 h |

- The return stays above 0 from 35 to 43 B on and the goals per episode above 1 from 49 to 59 B on: a run of 1 B or 10
  B ends before the policy reaches goals, and half of a 100 B run is that start.
- Seed spread by this measure: 5.668 and 5.665 at 1 T (seeds 1000 and 2000), 1.34 to 2.02 at the 100 B mark. Those two
  seeds differ 2.1 times in self-play infractions, so the training return does not rank finished runs the way the
  self-play evaluation does.
- These numbers come from the review of a hyperparameter sweep over sample budgets, which the user declined (section
  11).
- A run that ends at a mark reaches more than a longer run has at that mark, because its learning-rate schedule ends
  there. Measured with Muon (section 1.6, "Fewer than 500 B samples"): runs of 100, 200, 300 and 500 B end at 4.58,
  5.42, 5.68 and 5.99 in 48 min, 1 h 30 min, 2 h 13 min and 3 h 33 min, where the 1 T run has 3.78, 4.44, 4.81 and
  5.40 at those marks.

### 1.5 One optimizer step per rollout against PPO

The on-policy study (user, 2026-11-26 to 2026-12-01; approval in section 9.2) asked whether full on-policy training,
one optimizer step per rollout, matches or beats job 10770's final return (5.686) in its wall-clock time (6 h 47 min
on 8 GPUs, the same model), and whether the advantage filter helps there. **It does not: per optimizer step
on-policy is ahead, per sample and per second it is behind, with either reward and either optimizer, so PPO
stays.** The best run with the GigaFlow reward (`k_0100_3000`) ended at 2.839 (4.20 goals per episode against
6.80). With the CaRL reward and Muon (`k_0106_3000`) it ended at 6.77 goals, level with job 10770 at 2.6 times its
off-road and 2.2 times its collision rate, and behind PPO with the same reward and optimizer (`k_0105_3000`: 7.33
at the same wall time, 8.25 at its end). No on-policy run was evaluated (user, 2026-11-29: "lets focus on getting
the CaRL like reward right first"). Where the runs, trees and scripts are: section 9.4.

The study point by point (setting, the policy that stands still, the entropy coefficient, what helped, the take-off,
the gap after it, the CaRL reward on-policy, what was not run): `docs/history/on_policy_study.md`.

### 1.6 Muon against AdamW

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

The study point by point (setting, step size, momentum, weight decay, the sampler bug its KL outliers found, the 500 B
runs, "Fewer than 500 B samples", the evaluations): `docs/history/muon_study.md`. A citation of this section with a
title in quotes points into that file.

### 1.7 300 B samples on the dev PC's RTX 5090

`k_0122_3000` (user, 2026-12-04: "I would like to train a model based on k_0117_3000 on this local computer with its
5090 and Ryzen 9 to see how long it takes and whether it will work."; "I want the 300B run."): `k_0117_3000`'s
configuration, seed and 300 B samples on one RTX 5090 (32 GB) and the Ryzen 9 9950X, with half of a rank's rollout
and minibatch, which is what the card holds (`vec.num_envs=64 train.minibatch_size=196608
train.max_minibatch_size=196608 runtime.pin_workers=true`; sections 2.3, 6.1 and 6.8): 8,388,608 transitions per
epoch and 196,608 rows per optimizer step, where `k_0117_3000` had 134,217,728 and 3,145,728 on 8 GPUs. The programs
of commit 8376477, 2026-12-04 21:13 to 2026-12-05 19:47 without a stop. **It works: 300 B samples in 22 h 34 min on
one GPU, to `k_0117_3000`'s final return.**

| | `k_0122_3000` (one RTX 5090) | `k_0117_3000` (8 RTX PRO 6000) |
|---|---|---|
| Duration | 22 h 34 min (22.6 GPU-hours) | 2 h 13 min (17.7 GPU-hours) |
| SPS (whole run, section 1.1) | 3.70 M | 38.01 M |
| Epochs; optimizer steps (from the kept and masked fractions) | 35,763; 1,317,159 | 2,236; 83,100 |
| Kept fraction (mean over the run) | 0.380 | 0.371 |
| Final return | 5.714 (its last 1,600 epochs: the samples of the other's last 100) | 5.680 |

- **The time was the estimate's, a little less:** 22 h 34 min against the 23.5 h estimated from two probes (section
  6.1), 3.70 M SPS against 3.55 M: the rollouts took 1.13 s on average (1.20 s in the probes), 11.3 h in all, and
  the updates another 11.3 h. The speed rose from 3.3 M SPS in the first hour to 4.0 M in the last 500 epochs as
  the filter kept less. 1.27 times `k_0117_3000`'s GPU-hours.
- **The same return at the end, not on the way.** Return at the same samples (means of the 160 and 10 epochs
  before each mark), `k_0122_3000` against `k_0117_3000`: 25 B 1.69 and 0.88, 50 B 2.48 and 3.19, 100 B 2.77 and
  4.20, 150 B 3.72 and 4.72, 200 B 4.62 and 5.10, 225 B 5.08 and 5.31, 250 B 5.41 and 5.53, 275 B 5.66 and 5.71,
  300 B 5.69 and 5.66. Ahead until about 25 B, behind by up to 1.43 from 50 B on, level only in the last tenth,
  as the cosine schedule took the learning rate to 0. Why is not measured. One reading: Muon's step has a fixed
  size per element (section 1.6), so 16 times the steps on a sixteenth of the rows move the weights further per
  sample in noisier directions, until the schedule shrinks the step.
- **The other training metrics at the end** (its last 1,600 against the last 100 epochs): score 0.777 against
  0.782, goals reached per episode 6.81 against 6.71, `environment/avg_distance_per_infraction` 22,900 against
  24,200, collision rate 0.079 against 0.075, offroad rate 0.018 against 0.016, entropy 1.24 against 1.32. The
  final returns differ by 0.034, twice the spread of the three Muon seeds at 1 T (0.016) with one run each: level.
  Against the reference's run 0085 (5.867 to 5.931) it is 0.15 to 0.22 below, as `k_0117_3000` is.
- On wandb since 2026-12-07 (`self_play_cpp/k_0122_3000`, group `local_5090`, tag `rtx5090_300b`; a line for each
  of the 35,763 epochs). Not evaluated (section 12). On the dev PC: the run folder `experiments/k_0122_3000` (final
  model, the best model of epoch 33,650, `metrics.jsonl`, TensorBoard, the programs it ran) and the log
  `experiments/logs/k_0122_3000.log`; `experiments/scratch/local_5090/progress.py` prints these numbers.
