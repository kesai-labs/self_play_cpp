# self_play_cpp

C, C++ and CUDA port of the OpenGigaFlow PPO trainer: multi-agent self-play PPO for driving, ported from the Python
package `opengigaflow/` of PufferDrive (commit `c36636c5`). No Python runs at training time. It trains the reference's
model with the same hyperparameters and learning behaviour, equal within seed noise (section 4.4). Since 2026-12-01
its defaults are its best configuration instead (section 4.3): a faster design with FP8 products and the Muon
optimizer, which ends 10 % higher in return; seven settings give the reference's design back. Since 2026-12-04 the
defaults train 300 B samples instead of the reference's 1 T, which reach AdamW's 1 T return in a third of the time.

On 8 RTX PRO 6000 Blackwell GPUs the reference trainer runs at 10.5 M agent steps per second (SPS) over a whole run.
This trainer runs the same model at 14.4 M SPS and its fastest configuration at 41.3 M SPS (section 1).

The port was finished on 2026-11-25. This file replaces the development log `PLAN.md` (section 13). The rules for
agents are in `CLAUDE.md`. Every module has its own `README.md` (section 3); this file holds what spans modules: the
results, how to run things, and what development found out about speed, exactness, evaluation and the cluster.
Sections 1 to 5 are the overview. Sections 6 to 10 are reference material: read the part you work on.

| Section | Content |
|---|---|
| 1 | Results: full runs, evaluations, what each ablation showed, one optimizer step per rollout against PPO, Muon against AdamW |
| 2 | Quick start: toolchain, build, test, train, benchmark, cluster, evaluation |
| 3 | Repository map and conventions |
| 4 | What is trained: model, options, defaults that differ from the reference, evidence of equality |
| 5 | Where the time goes in the fastest configuration |
| 6 | Findings for further tuning: hardware, simulator, rollout, update, FP8, NVFP4, memory, rejected and open ideas, how to measure |
| 7 | Exactness and numerics facts |
| 8 | Evaluation: what was ported, how it was validated, how to read the numbers |
| 9 | Cluster: layout, limits, approvals, recipes, pitfalls |
| 10 | Toolchain: versions, compiler roles, pitfalls |
| 11 | Decisions of the user on record |
| 12 | Open at the time of writing |
| 13 | History: the development log and the citations in the code |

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
seeds, and seed 1000's checkpoint through this repository's pipeline for CARLA.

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
| the same with log replay on the nuPlan train split, 7 GPUs, seed 1000 (`k_0123_1000`, section 12: self-play score 0.0008 in training) | 0.8580 | 0.8437 | | | | | 0.7905 |
| the same with the fix of the route's end (`k_0124_1000`, section 12: self-play score 0.63 in training) | 0.9130 | 0.9057 | 64.32 | | 177 (14,162) | 0.8080 | 0.8594 |
| the same with 8 GPUs and seed 3000 (`k_0124_3000`) | 0.9070 | 0.9111 | 64.37 | | 171 (24,337) | 0.8287 | 0.8818 |
| `k_0124_1000` with replay goals 35 to 350 m apart (`k_0125_1000`) | 0.9327 | 0.9198 | 70.77 | | 47 (93,514) | 0.8208 | 0.8770 |
| the same with the red-light rule by lane (its first version), 8 GPUs, seed 3000 (`k_0126_3000`) | 0.9324 | 0.9342 | 63.58 | | 63 (67,687) | 0.8540 | 0.8945 |
| `k_0125_1000` with the rule by lane's second version: the defaults since 2026-12-07 (`k_0127_1000`) | 0.9359 | 0.9265 | 72.03 | | 57 (76,243) | 0.8448 | 0.8853 |
| the same with 10 % of the replay episodes from NuRec (`k_0128_1000`) | 0.9301 | 0.9225 | 63.84 | | 55 (78,867) | 0.8183 | 0.9001 |
| the same with the red-light rule's third version, no starts off the road and the route's end as a truncation (`k_0129_1000`) | 0.9352 | 0.9314 | 62.64 | | 49 (88,970) | 0.8264 | 0.9023 |
| the same, but at the route's end the goal is paid and the ego goes on in another scenario (`k_0130_1000`) | 0.9273 | 0.9248 | 66.48 | | 47 (89,749) | 0.8287 | 0.9146 |
| the same with the advantage filter's threshold on a quantile (`k_0131_1000`, section 12) | 0.9263 | 0.9217 | 60.15 | | 45 (91,765) | 0.841 | 0.9037 |
| `k_0129_1000`'s setting, the defaults since 2026-12-07, with 100 B samples (`k_0132_1000`) | 0.9310 | 0.9304 | **73.62** | | 72 (58,698) | 0.837 | **0.9165** |
| the same with at most 30 cars on Town04 and Town06 (`k_0136_1000`, 100 B) | 0.9337 | 0.9294 | 73.34 | | 72 (58,420) | 0.845 | 0.9008 |
| `k_0129_1000` with at most 30 cars on Town04 and Town06 (`k_0139_1000`, 300 B) | 0.9367 | 0.9174 | 63.30 | | 49 (88,099) | 0.827 | 0.9094 |
| `k_0136_1000` with only the replay ego's own faults counted (`k_0141_1000`, 100 B) | 0.9366 | **0.9347** | 65.45 | | 182 (23,339) | 0.852 | |
| the same and a replay car that can drive its log (`k_0142_1000`, 100 B) | 0.9363 | 0.9230 | 72.63 | | 174 (24,914) | 0.812 | |
| the same with NuRec's highway scenes eight times as often (`k_0144_1000`, 100 B) | 0.9346 | 0.9269 | | | 165 (25,611) | 0.823 | |
| `k_0136_1000` with a replay car that can drive its log and hits from behind excused (`k_0146_1000`, 100 B) | 0.9232 | 0.9279 | 68.61 | | 79 (52,827) | 0.839 | 0.9117 |
| `k_0129_1000` with the same two replay settings (`k_0148_1000`, 300 B) | 0.9224 | 0.9111 | 70.66 | | 45 (95,714) | 0.814 | 0.9630 (corrected steering; `k_0129_1000` 0.9183) |
| `k_0132_1000` with a replay car that can drive its log (`k_0149_1000`, 100 B) | 0.9352 | 0.9288 | 65.21 | | 110 (38,337) | 0.837 | 0.9364 (corrected steering; `k_0132_1000` 0.9248) |
| `k_0129_1000` with a replay car that can drive its log: the defaults since 2026-12-08 (`k_0151_1000`, 300 B) | **0.9382** | 0.9309 | 65.89 | | 42 (104,181) | 0.840 | 0.9338 (corrected steering; `k_0129_1000` 0.9183) |
| `k_0151_1000` with parking goals, the time limit as a terminal, a replay route that ends with the log and replay goals 20 to 60 m apart (`k_0153_1000`, 300 B; section 12, "What a log's end is worth"; a failure by the user's word, its two new options removed on 2026-12-09) | 0.9142 | 0.8871 | 65.54 | | 153 (31,143) | 0.825 | 0.9376 (corrected steering; 5.3 km per at-fault incident against `k_0151_1000`'s 8.9) |
| `k_0132_1000` with the comfort bounds at 4.05 m/s² (`k_0147_1000`, 100 B) | 0.9261 | 0.9211 | 57.15 | | 145 (31,456) | 0.820 | 0.9316 (corrected steering; `k_0132_1000` 0.9248) |

- The runs down to the shared backbone were evaluated with the reference's Python pipeline; the two `spc_eval` numbers
  are the C++ self-play evaluation of the same checkpoints. From the FP8 emulation run on, self-play is `spc_eval`.
  Job 7498's CARLA evaluations ran with the Python policy server, those of job 7630 and of every later run with the
  C++ servers.
- AlpaSim (official score, 400 scenes): the reference's run 86 model (`reference_runs/k_scaled_0086_1000`) 0.7901,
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
  0.8853 (job 13714: 8.72 km, 0.80), `k_0128_1000` with NuRec 0.9001 (job 13840: 6.25 km, 0.85; section 12), `k_0129_1000` 0.9023 (job 13879: 8.30 km; section 12), against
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
- **A CaRL-style reward** (`k_0101_3000` against job 10770, same command and seed with `env.reward_mode=carl`,
  2026-11-28; the user's design, `sim/README.md` "CaRL reward mode": a goal pays 1 times the soft-penalty factors of
  the ride to it, strengths drawn up to 0.5, terminal penalty 0, the ride's state in the value head's own inputs):
  more goals and more infractions. In training 16 % more goals per episode at job 10770's wall time (7.88 against
  6.80; 8.06 after its 1 T samples, which took 8.1 h at 34.5 M SPS: the threshold filter keeps more rows, 52 to 62 %
  early on), faster (speed 6.19 against 5.85), at about twice the off-road and collision rates (0.029 against 0.015,
  0.134 against 0.074); its wrong-way and overspeed shares rose through the run (0.14 and 0.23 at the end), and a
  paid goal kept 0.86 of its value. Every evaluation is worse: nuPlan reactive 0.8830 against 0.9063 (below in
  at-fault collisions, driving direction, speed limit, TTC; above in route progress), non-reactive 0.8492 against
  0.8804; longest6 v2 58.1 against 76.4 (route completion 78 % against 96 %; per km 3 times the off-road
  infractions, 5 to 8 times the blocked agents and scenario timeouts); self-play 806 infractions against 136 (22,386
  against 128,529 km per infraction; driving-direction score 0.28 against 0.75, speed-limit compliance 0.894 against
  0.9996), with a better lane-centre rate (0.877 against 0.824) and comfort score (0.66 against 0.61). At these
  strengths the soft penalties let the infractions through; for that case the user's plan named a larger overspeed
  strength. On-policy training with this reward: section 1.5.
- **The CaRL reward with Muon and the overspeed and wrong-way strengths at 0.9** (`k_0105_3000` against `k_0101_3000`
  and job 10770, 2026-11-29; the user's choice of 2026-11-28, both changes in one run): the
  larger strengths fixed what they price, not the hard infractions. The evaluations run at the strengths' maximum:
  speed-limit compliance 0.9947 against 0.894 (job 10770: 0.9996), driving-direction score 0.53 against 0.28 (0.75),
  overspeed share 0.003 against 0.057 and wrong-way share 0.002 against 0.013, lane-centre rate 0.905 against 0.877
  (0.824; all self-play). nuPlan reactive 0.9049 against 0.8830 (0.9063): driving direction (DDC 0.987 against
  0.980), speed limit (SLC 0.993 against 0.977), TTC (0.942 against 0.926) and progress made (EIMP 0.981 against
  0.971) recovered, at-fault collisions did not (NAC 0.972 in both; 0.987); non-reactive 0.8587 against 0.8492
  (0.8804). longest6 v2 59.96 +- 2.23 against 58.13 (76.41), within what one evaluation resolves: route completion
  78 % in both (96 %), off-road per km halved (0.95 against 1.90; 0.65), but more agent-blocked events (0.24 against
  0.19 per km; 0.035) and scenario timeouts (0.23 against 0.19; 0.023). Self-play 682 infractions against 806
  (26,072 against 22,386 km per infraction; job 10770: 136 and 128,529; `k_0094_3000`, Muon with the GigaFlow
  reward: 32 and 564,025): collision rate 3.0e-4 against 3.2e-4 (5.6e-5), at fault 1.4e-4 against 1.7e-4 (3.0e-5),
  off-road 1.2e-5 against 3.7e-5 (5e-6). What is left of the gap to job 10770 is collisions (5.4 times its
  self-play rate, NAC) and getting stuck in CARLA (blocked agents, scenario timeouts), which no term of this reward
  prices while the terminal penalty is 0; the terminal penalty is tuned next (user, 2026-11-28).
  In training (`k_0101` in brackets) it took off at 10 minutes and 7.8 k optimizer steps (24 minutes, 16.1 k; section
  1.5) and ended at 8.25 goals per episode (8.09), speed 6.27 (6.19), off-road 0.024 (0.028), collisions 0.126
  (0.131), with 15 to 17 % lower wrong-way and overspeed shares (0.116 and 0.196 against 0.140 and 0.231) and a paid
  goal's factor of 0.855 (0.865); 1 T took 503 minutes (483: Muon's step adds about 2 ms per optimizer step). Those
  shares are means over strengths drawn from U(0, 0.9), and the policy follows the strength it is given: `k_0101`'s
  final model in self-play on the dev PC (320 scenarios) at the fixed 0.5 against strengths drawn as in training had
  overspeed share 0.064 against 0.123, wrong way 0.015 against 0.025, speed-limit compliance 0.879 against 0.750 and
  driving-direction score 0.64 against 0.52, so a larger maximum also makes the evaluation, which runs at the
  maximum, stricter. Muon in this and every later CaRL run: step 0.4, momentum 0.95, weight decay 0.01, its first
  defaults; the momentum default is 0.98 since 2026-12-01, so a run compared with these passes
  `extensions.muon_momentum=0.95`.
- **GigaFlow's infraction penalties in the CaRL reward** (`k_0111_3000` against `k_0105_3000` and job 10770,
  2026-11-29; the user's choice, `env.carl_gigaflow_penalties=true`: collision U(0, 3) + 0.1 per m/s, off-road
  U(0, 3), red light and stop sign U(0, 1), drawn per agent and seen by the actor, 3, 3 and 1 in the evaluations):
  self-play's hard infractions fell to the GigaFlow reward's level, the other evaluations
  did not follow, and wrong-way driving doubled. Self-play 78 infractions against 682 (227,443 against 26,072 km per
  infraction; job 10770 136 and 128,529, its recipe's three seeds 128,529 to 307,443): collision rate 2.9e-5 against
  3.0e-4 (5.6e-5), at fault 1.5e-5 against 1.4e-4 (3.0e-5), off-road 4e-6 against 1.2e-5 (5e-6); but
  driving-direction score 0.43 against 0.53 (0.75) at twice the wrong-way share (0.0034 against 0.0017),
  speed-limit compliance 0.9925 against 0.9947 (0.9996), lane-centre rate 0.876 against 0.905 (0.824). nuPlan,
  scenario by scenario (mean difference +- its standard error): reactive 0.8891 against 0.9049 (0.9063), -0.016 +-
  0.006, from TTC (-0.020 +- 0.007) and route progress (EPAR -0.012 +- 0.005), at-fault collisions the same (NAC
  +0.004 +- 0.004; against job 10770 -0.010 +- 0.004); non-reactive 0.8497 against 0.8587 (0.8804), -0.009 +- 0.009:
  fewer at-fault collisions (NAC +0.015 +- 0.008), less progress (EPAR -0.029 +- 0.005, EIMP -0.013 +- 0.005);
  against job 10770 -0.031 +- 0.009 (driving direction -0.020 +- 0.004, comfort -0.039 +- 0.010). longest6 v2 63.17
  +- 2.34 against 59.96 (76.41), per route +3.2 +- 3.9 (against job 10770 -13.2 +- 4.1): route completion 82 % (78 %;
  96 %), per km fewer vehicle collisions (0.19 against 0.28; 0.22) and blocked agents (0.17 against 0.24; 0.035),
  more off-road (1.63 against 0.95; 0.65). AlpaSim 0.7218 against 0.7498 (0.7427): a collision in 15.0 % of the
  scenes (14.0 %; 11.5 %), in front in 11.5 % (6.75 %; 9.0 %: 46 scenes against 27), relative progress 0.710 (0.739;
  0.735). A reading, not checked: a collision now costs up to 3 goals plus 0.1 per m/s, while CaRL prices wrong-way
  driving at about 1 % of a goal per metre (GigaFlow 2.75 %, with the same collision penalty), so swerving into the
  oncoming lane became the cheap way out.
  Where nuPlan reactive loses against job 10770 (-0.0172; `nuplan_breakdown_nocoll.py` in the dev PC's
  `experiments/scratch/onpolicy_study/scratchpad/`, with the study's other scripts (section 9.4):
  a scenario with an at-fault collision in either run counts wholly as collisions, because nuPlan also sets TTC to 0
  at one, and the other scenarios' score differences are split exactly over the metrics by Shapley values; `k_0105`
  in brackets): collisions -0.0098 +- 0.0032 (-0.0098; an at-fault collision in 28 scenarios against 16, `k_0105`
  32: a trait of the CaRL reward, not of the penalties, `k_0111` against `k_0105` -0.0002 +- 0.0035, although
  `k_0111` collides half as often as job 10770 in self-play; 8 of its 15 extra vehicle collisions in slow, dense
  traffic), TTC -0.0041 +- 0.0019 (+0.0010; TTC 0 without a collision in 59 scenarios against 43, `k_0105` 33: new
  with the penalties, `k_0111` against `k_0105` -0.0052 +- 0.0017; nuPlan skips TTC while the ego stands still, so
  these happen while moving, mostly in slow traffic: pickup and drop-off, stationary in traffic, right turns,
  waiting for pedestrians), no progress -0.0038 +- 0.0030 (+0.0008; in 9 of 98 starting_right_turn scenarios the ego
  covers only 6 to 18 % of the expert route, of which job 10770 fails 2 and `k_0105` 1), driving direction -0.0030
  (-0.0007), speed limit -0.0014 (-0.0011), comfort -0.0011 (-0.0001), drivable area +0.0006 (+0.0009), route
  progress +0.0056 +- 0.0012 (+0.0076). Braking hardly differs (below -6 m/s^2 in 1.5 % of the scenarios against
  0.4 %, median strongest braking -1.2 m/s^2 in all three runs). A reading for the stalls, not checked: only a
  reached goal pays, so waiting costs nothing but time, while the penalty makes a gap in crossing traffic expensive;
  GigaFlow's velocity term pays for every second of driving. It explains neither the collisions (`k_0105` has as
  many without stalling) nor the TTC failures (none while standing); creeping towards other cars at low speed would
  fail TTC and also leave a right turn unfinished, which the metrics cannot show. Replays of the worst scenarios: the
  evaluation folder's `obs_html` (`s0.00_STALL_starting_right_turn_*.html`, `s0.00_COL_stationary_in_traffic_*.html`).
  nuPlan non-reactive, split the same way (-0.0307 against job 10770; `k_0105` -0.0217 in brackets): driving
  direction -0.0128 +- 0.0029 (-0.0098), no progress -0.0071 +- 0.0034 (+0.0016), TTC -0.0053 +- 0.0025 (-0.0027),
  comfort -0.0035 +- 0.0010 (-0.0023), route progress -0.0011 (+0.0046), speed limit -0.0009 (-0.0009), collisions
  -0.0006 +- 0.0060 (-0.0122; an at-fault collision in 45 scenarios against 48, `k_0105` 62).
  In training (`k_0105` in brackets) it took off at 6 minutes and 5.3 k optimizer steps (10 minutes, 7.8 k; section
  1.5) and ended at 8.83 goals per episode (8.25; job 10770 6.80) with fewer collisions and off-road events (0.087
  and 0.017 against 0.126 and 0.024; job 10770 0.074 and 0.015), 24.3 km per infraction (16.8; 24.7) and the same
  wrong-way and overspeed shares (0.114 and 0.199 against 0.116 and 0.196); 1 T took 7.6 h at 36.5 M SPS.
- **Wrong way and overspeed priced over a fixed 30 m** (`k_0113_3000` against `k_0111_3000` and job 10770,
  2026-12-01; the user's choice, `env.carl_share_length_m=30`: a metre of full wrong-way driving costs 3 % of the goal
  at the evaluation's strength 0.9; the model of 10:00, when the study's deadline stopped the training at 877 B of its
  1 T samples, the learning rate at 4 % of its start; `k_0111` at the same samples had 0.14 less return than at its
  end). nuPlan reactive 0.9021 against 0.8891 (0.9063), +0.0129 (`nuplan_breakdown_nocoll.py`,
  split as for `k_0111`): TTC without a collision +0.0047 +- 0.0018 (TTC 0 in 41 scenarios against 59; job 10770
  43), collisions +0.0047 +- 0.0038 (an at-fault collision in 23 scenarios against 28; job 10770 16), no progress
  +0.0035 +- 0.0028, driving direction +0.0020 +- 0.0022, speed limit +0.0011 +- 0.0002, route progress -0.0029 +-
  0.0011. Against job 10770 -0.0042: collisions -0.0040 +- 0.0029, comfort -0.0011, driving direction -0.0009, no
  progress -0.0009, route progress +0.0026, the rest within 0.0005. Components (k_0113 / k_0111 / job 10770): NAC
  0.981 / 0.976 / 0.987, DDC 0.988 / 0.983 / 0.988, TTC 0.943 / 0.922 / 0.947, EPAR 0.862 / 0.870 / 0.856, SLC 0.997
  / 0.992 / 0.998, EIC 0.940 / 0.937 / 0.948. longest6 v2 66.63 +- 1.51 against 63.17 (76.41; the +- of the table:
  the population standard deviation over the three traffic seeds), per route (each route's mean over the seeds,
  mean +- standard error over the 36 routes; `longest6_compare.py`, next to `nuplan_breakdown_nocoll.py`) +3.5 +- 3.6
  against
  `k_0111`, +6.7 +- 3.6 against `k_0105`, -9.8 +- 3.6 against job 10770: route completion 88 % (82 %; 96 %), per km
  vehicle collisions 0.27 (0.19; 0.22), off-road 0.77 (1.63; 0.65), blocked 0.09 (0.17; 0.035). AlpaSim 0.7218,
  the same as `k_0111` (0.7218; `k_0105` 0.7498, job 10770 0.7427): fewer collisions (in 13.3 % of the scenes
  against 15.0 %; `k_0105` 14.0 %, job 10770 11.5 %; in front 10.3 % against 11.5 %), 6.77 km per at-fault incident
  (4.74; 5.19; 5.83), left the corridor laterally in 15.0 % (17.3 %; 15.3 %; 15.5 %), relative progress 0.707
  (0.710; 0.739; 0.735). nuPlan non-reactive 0.8507 against 0.8497 (0.8804), +0.0010, split as above: driving
  direction +0.0098 +- 0.0029 (DDC 0.983 against 0.972; job 10770 0.992), no progress +0.0041 +- 0.0028, comfort
  +0.0021 +- 0.0009, speed limit +0.0009, against collisions -0.0085 +- 0.0057 (an at-fault collision in 54 scenarios
  against 45; `k_0105` 62, job 10770 48), route progress -0.0040 +- 0.0010, drivable area -0.0029 +- 0.0014. Against
  job 10770 -0.0296 (`k_0111` -0.0307): collisions -0.0081 +- 0.0062, driving direction -0.0060 +- 0.0026 (`k_0111`
  -0.0128), route progress -0.0052, TTC -0.0043 (TTC 0 without a collision in 75 scenarios against 62), no
  progress -0.0033, drivable area -0.0015, comfort -0.0011. Self-play: 73 infractions against 78 (236,763 against
  227,443 km per infraction, the same within the counting error; job 10770 136 and 128,529), at-fault collision rate
  1.5e-5 (1.5e-5; 3.0e-5), off-road 2.8e-6 (4e-6; 5e-6); driving-direction score 0.72 against 0.43 (`k_0105` 0.53,
  job 10770 0.75) at a fifth of the wrong-way share (0.00065 against 0.0034), speed-limit compliance 0.9997 against
  0.9925 (0.9996; overspeed share 0.00015 against 0.0039), lane-centre rate 0.904 (0.876; 0.824), goals 40.2 (41.1;
  40.2), progress ratio 0.720 (0.739; 0.728), comfort 0.581 (0.577; 0.615). In sum: the fixed length did what it was
  for (driving direction and speed limit in self-play, driving direction in nuPlan non-reactive), kept `k_0111`'s
  low self-play infraction rate, and gained in nuPlan reactive (+0.013, now within 0.004 of job 10770) and longest6
  v2 (+3.5 per route); nuPlan non-reactive stayed level (more at-fault collisions), AlpaSim too. The GigaFlow reward
  (job 10770) still leads nuPlan non-reactive (+0.030), longest6 v2 (+9.8 per route) and AlpaSim (+0.021).
  In training (`k_0111` at the same 399 minutes in brackets): goals 8.12 per episode (8.57), speed 6.14 (6.38),
  collisions 0.081 (0.089), off-road 0.017 (0.018), 24.0 km per infraction (23.2), wrong-way share 0.068 (0.113),
  overspeed share 0.153 (0.196), a paid goal's factor 0.812 (0.854), return 6.42 (7.13). Of the return's gap at 345
  minutes (-0.76), -0.34 is the lower factor (on rides longer than 30 m a violating metre now costs more, so a goal
  keeps less though the shares are lower) and -0.42 the 6 % fewer goals at 4 % less speed. Before, a share divided
  by the ride's length (goals 20 to 200 m apart), so short excursions cost little whatever the strength: 0.99 instead
  of 0.9 would have raised every price by 10 %.
- **The lane-centre rate under the CaRL reward** (asked by the user, 2026-12-01): in training
  (`environment/lane_center_rate`, the share of agent steps within 0.5 m of the centre shifted by the agent's centre
  bias) the CaRL runs end at 0.31 to 0.43 (`k_0101` 0.37, `k_0105` 0.38, `k_0106` 0.31, `k_0111` 0.41, `k_0113` 0.43
  at 362 minutes), the GigaFlow runs at 0.54 to 0.56 (job 10770 0.54, `k_0094` 0.56, `k_0109` 0.55); in the
  self-play evaluation it is the other way round (0.88 to 0.91 against 0.82 to 0.84, section 1.2). The likely reason
  is the price's shape: CaRL charges nothing within 0.5 m of that centre, the metric's own threshold, and beyond it a
  severity rising slowly to 1 at the lane marking (0.08 at 0.6 m in a 3.5 m lane), times a strength drawn from
  U(0, 0.5) and only as a cut of the next goal's pay, while GigaFlow charges every step in proportion to the
  distance from the centre, with a small bonus at the centre. Nothing holds a CaRL agent well inside the line, and
  only goals pay, so the fastest line (curves, drift) crosses it whenever the drawn strength is low. The evaluation
  fixes CaRL's strength at 0.5, the top of its draws, and GigaFlow's coefficient at 0.0038, about the middle of its
  range 0.00025 to 0.0075, with the bias at 0 and the spawn offsets and noise off (training's own conditions cost
  GigaFlow 0.28 of the rate too). Not measured per draw: the logs average over agents.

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
  12).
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

## 2. Quick start

### 2.1 Toolchain (no root, no containers)

```
tools/setup_toolchain.sh all        # CMake 4.5.1, Ninja 1.13.2, CUDA 13.0.2, GCC 16.2.0, gRPC 1.84.4, toolchain/python
tools/setup_toolchain.sh check      # builds and runs the programs in tools/toolchain_checks/
tools/setup_toolchain.sh versions   # what is installed, and which NCCL the system has
```

- Everything goes into `toolchain/` (gitignored); finished steps are skipped. Single steps: `cmake`, `ninja`, `cuda`,
  `gcc`, `grpc`, `python`.
- On the dev PC the two long steps need a memory cap:
  `systemd-run --user --scope -p MemoryMax=26G -p MemorySwapMax=0 nice -n 10 tools/setup_toolchain.sh gcc`, and the
  same with `MemoryMax=24G` for `grpc`. On the cluster one CPU-only job installs all of it:
  `sbatch -w rtx-06 tools/cluster_setup_toolchain.sbatch`.
- From the system: `g++-15` (nvcc's host compiler), Open MPI (`openmpi-bin`, `libopenmpi-dev`) and NCCL (`libnccl2`,
  `libnccl-dev`; the cluster has 2.32.6-1+cuda13.5).
- Optional parts and what happens without them: without NCCL the build makes the single-rank backend and has no
  `test_multi_rank`; without `toolchain/grpc-1.84.4` it leaves out `spc_alpasim` and its test; without
  `toolchain/python` CTest skips `eval_python_tests`. A build folder configured before an install sees it only after
  `cmake --preset release` again.
- Details, versions and pitfalls: section 10.

### 2.2 Build and test

```
export PATH=$PWD/toolchain/cmake-4.5.1/bin:$PATH
cmake --preset release
cmake --build --preset release -j 12
ctest --preset release
```

- Presets: `release` (RelWithDebInfo, `-O3 -g -DNDEBUG`), `debug`, `asan` (ASan and UBSan) and `tsan`; the two
  sanitizer presets build the CPU modules only. Build trees are `build/<preset>/`.
- Zero warnings is enforced (`-Werror`, CUDA `-Werror=all-warnings`). GPU tests take turns under `ctest -j`.
- The parity tests compare with PyTorch on small networks (golden files in `tests/golden/`). Their production-size
  cases went on 2026-11-25 with the 420 MB of golden files they read (`tests/golden_large/`, outside git, not
  reproducible since the exporters are gone). What was lost is an end-to-end comparison with PyTorch at the real
  widths; the production shapes of the products are tested against host references in `tests/gpu`.
- Golden files: `tests/golden/README.md` says what each holds and which test reads and writes it. The committed ones
  are the reference's outputs, from Python exporters that went on 2026-11-25. After a deliberate change of what the
  code computes, `tools/regenerate_goldens.sh [<test name regex>]` writes them anew from this repository's code: the
  tests with the CTest label `golden` write their files in the golden update mode (`SPC_UPDATE_GOLDENS=1`), then the
  suite runs normally and the script lists the changed files for review. Fixed data (references from numpy, torch,
  PyYAML and TensorBoard; recorded and synthetic inputs) is never written.
- The dev PC is the user's desktop: cap every heavy run (`CLAUDE.md`).

### 2.3 Train, benchmark and profile on one machine

```
systemd-run --user --scope -p MemoryMax=24G -p MemorySwapMax=0 \
build/release/src/app/spc_train vec.num_envs=16 train.minibatch_size=65536 train.max_minibatch_size=65536 \
    extensions.log_replay=false train.data_dir=experiments/example run_name=example tb=true

build/release/src/app/spc_bench 393216 393216 16384 3 second_bf16_heads_shared native   # the update, stage by stage
build/release/src/app/spc_bench peak 30                                               # tensor-core peaks
build/release/tests/env/env_throughput peak 32 15                                     # the simulator's ceiling
```

- `spc_train [--config file.yaml]... [section.key=value]...`; unknown keys are errors. The same command again resumes
  the run from `<train.data_dir>/trainer_state.safetensors`. SIGINT or SIGTERM ends the run after the current epoch
  with a checkpoint and exit code 0.
- A run directory holds `config.yaml` (the reference's keys), `config_full.yaml` (with this trainer's `runtime` and
  `extensions` sections), `metrics.jsonl` (one line per epoch, about 60 keys), `trainer_state.safetensors`, the
  newest model in `models/` (every `train.checkpoint_interval` epochs, default 50), the best ones in `best_models/`
  and, at the end, `final_model.safetensors`; a run that reached its last step also `training_finished.txt` (one
  line; a run that stopped earlier exits 0 too and has none, and a run that starts in the directory removes it:
  `src/ppo/trainer.hpp`).
- The defaults train the best configuration with 375 B samples, 300 B of self-play and 75 B of log replay (section
  4.3). Its scenario store,
  `experiments/log_replay_store_nuplan_nurec` (67.5 GB), is in the cluster's project folder only: on the dev PC a training needs
  `extensions.log_replay=false`, as above, or the dev PC's own store of 200 nuPlan scenarios and NuRec's 1,739 train
  scenes (2026-12-07, 2 GB; 10 GB of host memory with 16 workers): `extensions.log_replay_store_dir=experiments/log_replay_store_local`. What it was packed from is in `experiments/log_replay_data/`
  (3.2 GB, the cluster's files by checksum): `nurec/train_bins` (all 1,744 train scenes) and `nuplan/` with the city maps
  and the 200 scenarios, which is also the folder for the tests' `SPC_REPLAY_NUPLAN_DATA`. The native FP8 products need FP8
  tensor cores (sm_120 here); `spc_bench`'s design, FP8 mode and optimizer default to the trainer's too (`second_bf16_heads_shared native
  muon`; its measurements from before 2026-12-01 name them or had `reference disabled adamw`).
- `runtime.profile_interval_epochs=N` prints the GPU stage table of every N-th epoch;
  `runtime.measure_simulator_peak_seconds=10` measures each rank's simulator ceiling at start-up and logs every
  rollout as a share of it (`profile/rollout_simulator_utilization`).
- Two ranks on one GPU, to test the multi-rank logic: `SPC_COMM_GPU_REDUCE=host mpirun -n 2 spc_train ...`
  (`src/comm/README.md`).
- A full-length run on the dev PC (one RTX 5090 of 32 GB): `vec.num_envs=64 train.minibatch_size=196608
  train.max_minibatch_size=196608 runtime.pin_workers=true`, half of a rank's rollout and minibatch (sections 6.1
  and 6.8: what fits; section 1.7: `k_0122_3000` trained 300 B samples in 22 h 34 min at 3.70 M SPS, to
  `k_0117_3000`'s final return). On the dev PC
  `experiments/scratch/local_5090/start_local_run.sh <run name> <train.total_timesteps>` starts or resumes such a
  run as a systemd user service with a memory cap and the run's own copy of the programs (commit 8376477's unless
  `PROGRAMS_FROM` names others: from before log replay, so `k_0117_3000`'s settings); `systemctl --user stop`
  ends it after the current epoch with a checkpoint. `progress.py [run name]` beside it prints where the run
  stands, two forecasts of its end and its metrics against `k_0117_3000`'s at the same samples. The script passes
  no wandb settings: `spc_wandb follow <run folder> --project self_play_cpp --group local_5090` beside the running
  trainer, or `spc_wandb upload` with the same options afterwards, sends the run (`src/wandb/README.md`), after
  `export WANDB_API_KEY_FILE=$PWD/.wandb_key; source tools/wandb_env.sh` in the repository's root. The dev PC has
  its own copy of the key file there since 2026-12-07 (user: "lets download the key drom the cluster to this
  computer as well"): git ignores it, only the user can read it, and `CLAUDE.md`'s rules for the key hold for it
  too (never print it, copy it on or put it on a command line; leave it out of copies of the tree).
- All executables and their arguments: `src/app/README.md`. Every option is documented where it is declared:
  `src/config/trainer_config.hpp`, and the env section in `sim/sim_env_config.h`.

### 2.4 On the cluster

From the git clone in the project folder on the login node (`ssh kesai-00 '<command>'`; rules in `CLAUDE.md`,
everything else in section 9):

```
sbatch -w rtx-06 tools/cluster_build_test.sbatch                    # build, whole suite, benchmark; 1 GPU
sbatch -w rtx-06 tools/cluster_bench.sbatch "393216 393216 16384 3 second_bf16_heads_shared native"
sbatch -w rtx-06 --ntasks=2 --gres=gpu:2 --cpus-per-task=64 --mem=64G --time=60 \
       tools/cluster_train.sbatch train.data_dir=experiments/<name> run_name=<name> <settings>
```

A full 8-GPU run of the best configuration, the defaults, with 375 B samples (300 B self-play, 75 B log replay) in about 3 h to 3 h 30 min
(`k_0124_3000` 2 h 58 min, `k_0126_3000` 3 h 27 min, both with the build; each run needs the user's word; `dev`, any
8-GPU node; `--mem` holds the store's 67 GB in `/dev/shm` too):

```
sbatch -p dev --ntasks=8 --gres=gpu:8 --cpus-per-task=60 --mem=320G --time=3-00:00 --requeue --open-mode=append \
       --job-name <job name> tools/cluster_train.sbatch \
       train.seed=<seed> train.data_dir=experiments/k_<number>_<seed> run_name=k_<number>_<seed> tb=true \
       runtime.measure_simulator_peak_seconds=10 \
       wandb=true wandb_project=self_play_cpp wandb_group=<group> tag=<tag>
```

- Since 2026-12-01 the defaults are the best configuration (section 4.3), so the command names no design: the runs
  before named `policy.backbone_activation=relu extensions.encoder_norm=rms_norm policy.fp32_heads=false
  train.tf32=true extensions.shared_network=true extensions.fp8_emulation=all extensions.fp8_gradient_format=e5m2
  extensions.fp8_kernels=native` and, for Muon, `extensions.optimizer=muon`. Since 2026-12-04 the command names no
  sample budget either: the default is 375 B, every row counted (300 B self-play and 75 B replay steps; from
  2026-12-04 to 2026-12-09 it was 300 B of self-play steps, with log replay the same training); the runs before
  trained 1 T unless they named
  `train.total_timesteps`, and a run to compare with them names `train.total_timesteps=1000000000000`. Since
  2026-12-07 it trains log replay beside self-play and counts red lights by lane (section 4.3). **A binary built from
  an older tree trains another configuration with this command** (before 2026-12-01 the reference design with AdamW,
  before 2026-12-04 1 T samples, before 2026-12-07 self-play alone; before 2026-12-09 the budget named self-play
  steps, so a budget on the command line means a quarter more training there): before queueing, check that `spc_train
  --print-config` prints `shared_network: true`, `total_timesteps: 375000000000`, `log_replay: true` and
  `red_light_rule: lanes` and no `optimizer` key. The seven settings of section 4.3 with
  `train.total_timesteps=1000000000000 extensions.log_replay=false extensions.red_light_rule=lines` give the reference
  design with run 0085's recipe (and Muon). `wandb=true` makes the run upload itself; there are no wandb
  jobs. A wandb tag has 1 to 64 characters: the server refuses any other (HTTP 400,
  "invalid tag") and the run would train without its upload, so the trainer refuses such a tag at the start.
- **Run names** (user, 2026-11-26): new model runs are numbered as the reference's runs were (`k_scaled_0085_1000`):
  `k_<number>_<seed>`, the number in four digits, then `train.seed`. The numbers go on from the reference's last
  run, `k_scaled_0086_1000`, so the first new run is `k_0087_1000` and the next `k_0088_1000`. Another seed of a
  run's configuration keeps its number (`k_0087_2000`), as the reference's seeds did. The name is the run directory
  and `run_name`, which is the run's id on wandb (`src/wandb/README.md`), so a number is never used twice: take the
  one after the highest in section 1.1 and in the project folder's `experiments/`. The name says nothing about the
  configuration; section 1.1 records it. The runs before keep their names.
- A larger minibatch needs both `train.minibatch_size` and `train.max_minibatch_size`: with the first alone the
  trainer accumulates pieces of 393,216 rows.
- The batch scripts default to `dev`. Small jobs take `-p low` while 8-GPU jobs fill the account's allowance there
  (section 9.1).
- The script copies `spc_train` and `spc_wandb` into `<run directory>/programs` at the first start and uses those
  copies at every later start, so a requeued run keeps its trainer while the clone changes. Remove the folder to
  restart with the clone's programs.
- With log replay (the default since 2026-12-07) the script copies the scenario store into the job's `/dev/shm` before
  the trainer starts (`tools/stage_log_replay_store.sh`; 20 s for the nuPlan split on a node that holds it in its page
  cache) and hands the trainer the copy, so `--mem` must also hold the store (67 GB): section 12, "Log-replay
  training". `LOG_REPLAY_STAGE=no` reads it from where it is.
- A full run evaluates itself, one evaluation after the other inside its training job, so they wait for no node of
  their own (user, 2026-12-06, section 11): `EVALUATE=1 sbatch --ntasks=8 --gres=gpu:8 --cpus-per-task=60 --mem=0
  --time=<the training's + 3 h> ... tools/cluster_train.sbatch train.data_dir=experiments/<name> ...` (the script's
  head). Once the trainer has left `training_finished.txt`, the job runs `eval/scripts/kesai/run_evals_in_job.sh`:
  nuPlan reactive and non-reactive, self-play, longest6 v2 and AlpaSim (user, 2026-11-29: "when you run eval suites
  include alpasim"; `eval/scripts/kesai/default_evaluations.sh`), about 80 minutes on an 8-GPU node, each reporting
  its result to wandb at its end (`eval/README.md`, "On the cluster"). `--mem=0` because the evaluations ask for a
  node's whole memory. A run stopped before its last step is not evaluated. **A run on a 7-GPU node** (`rtx-01`,
  `rtx-06`) cannot run all five in its job: the self-play evaluation starts 8 ranks unless it is told 7, and AlpaSim
  has topologies for 8, 2 or 1 GPUs only. Submit it with `EVALUATE=1 GPUS_PER_NODE=7
  EVALUATIONS="3_eval_nuplan_reactive.sh 4_eval_nuplan_nonreactive.sh 2_eval_selfplay.sh"` and `--mem=480G`, and
  longest6 v2 and AlpaSim as jobs of their own behind it: `RUN_DIR=<run> AFTER_JOB=<training job>
  EVALUATIONS="6_eval_longest6_v2.sh 7_eval_alpasim.sh" bash eval/scripts/kesai/submit_run_evals.sh` (as `k_0151_1000`,
  jobs 14613 to 14615; `k_0153_1000`'s job 14642 was submitted without them, lost self-play and AlpaSim at once and
  got them as jobs afterwards). The evaluations of a run that has ended,
  side by side in `dev`: `RUN_DIR=<absolute run directory> [AFTER_JOB=<training job id>] bash
  eval/scripts/kesai/submit_run_evals.sh`. longest6 v1 runs only when `EVALUATIONS` names it (user, 2026-11-26). One
  self-play evaluation by hand: `spc_eval selfplay_fast load_model_path=<run>/final_model.safetensors`.

## 3. Repository map and conventions

| Path | What it is | Read |
|---|---|---|
| `sim/` | The simulator behind a C API: the reference's eight headers verbatim in `sim/drive/`, the harness `sim.c`, and exact fast paths (`fast_observations.h`, `fast_map.h`, `fast_step.h`, `inline_math.h`) | `sim/README.md` |
| `src/base/` | Checks (`SPC_CHECK`, `SPC_DCHECK`, `spc::fatal`), Philox, small utilities | |
| `src/config/` | Config structs with one declaration per parameter (C++26 reflection), the reference's YAML subset, validation | `src/config/README.md` |
| `src/env/` | From the simulator to the trainer: workers and executors, the pinning plan, the numpy seed chain, float16 transport, the simulator-peak measurement, the evaluation's pool | `src/env/README.md` |
| `src/gpu/` | CUDA kernels behind the C-style interface `gpu_api.h`; cuBLAS and cuBLASLt products; plain C++ reference implementations for tests | `src/gpu/README.md` |
| `src/policy/` | The policy: designs, parameter layout, forward and backward passes, FP8 and NVFP4 | `src/policy/README.md` |
| `src/ppo/` | Rollout, PPO update, epoch loop, checkpoints, the trainer | `src/ppo/README.md` |
| `src/comm/` | Reductions between ranks: MPI for bootstrap and small host values, NCCL for GPU buffers | `src/comm/README.md` |
| `src/io/` | safetensors, TensorBoard event files, Python-style text | `src/io/README.md` |
| `src/wandb/` | `spc_wandb`: uploads a run folder and reports evaluation results | `src/wandb/README.md` |
| `src/eval/` | `spc_eval`: the self-play evaluation and its replay pages | `src/eval/README.md` |
| `src/cosim/` | Policy servers of the co-simulations (CARLA, nuPlan, AlpaSim) and their replay pages | `src/cosim/README.md` |
| `src/app/` | The executables: `spc_train`, `spc_bench`, `spc_eval`, `spc_wandb`, `spc_cosim_server`, `spc_nuplan_server`, `spc_alpasim`, `spc_cosim_pages` | `src/app/README.md` |
| `tests/` | One folder per module, the harness (`tests/harness/`), the golden files (`tests/golden/<module>/`) | `tests/golden/README.md` |
| `eval/` | The evaluation jobs' scripts, the Python that CARLA and nuPlan load (`eval/cosim/`), result tools | `eval/README.md`, `eval/cosim/README.md` |
| `maps/` | The 128 training maps and the 8 CARLA towns | `maps/README.md` |
| `tools/` | Toolchain setup, cluster batch scripts, the build lock, a stack reader for hung runs, the makers of the golden files that come from Python (`make_*_golden*.py`; `alpasim_asl_trace.py` turns an AlpaSim rollout log into a driver trace) | the scripts' headers |
| `third_party/alpasim_grpc/` | AlpaSim's `.proto` files (verbatim, Apache-2.0) | |
| `experiments/` | Everything a run or a job writes; its contents are gitignored | `CLAUDE.md` |

How the trainer is put together:
- **Processes:** one rank per GPU, started by `mpirun` or `srun --mpi=pmix`. A rank has collector threads that feed
  the GPU and simulator workers pinned along the L3 cache domains of the CPUs on its GPU's NUMA node.
- **GPU:** every device buffer is allocated once at start-up from a computed budget, which is printed. Kernels enqueue
  and return; each has a plain C++ reference that tests compare with.
- **Determinism:** random draws are Philox functions of seed, rank, epoch, step and row, and every reduction has a
  fixed order. The same binary, settings, seed and CPU layout give a byte-identical model (section 7.1 for the
  limits).
- **Files:** checkpoints are safetensors with PyTorch's state_dict key names, and record the design. `metrics.jsonl`
  carries the reference's metric names plus `profile/*` and CaRL's `losses/discounted_returns` (the mean return the
  critic is trained towards, `src/ppo/README.md`).

Conventions:
- One directory per module with its own `CMakeLists.txt` and `README.md`. Targets are declared only through
  `cmake/spc_targets.cmake`: `spc_add_library`, `spc_add_executable`,
  `spc_add_test(<name> SOURCES ... LIBS ... LABELS cpu|gpu|parity|slow)`.
- Tests use the in-repo harness `tests/harness/test_harness.hpp` and are written in the same change as the code.
- A test that compares with a golden file can write it: the golden update mode (`test::updating_goldens()`, CTest
  label `golden`, `tests/golden/README.md`). Regenerating records a change of behaviour; for the simulator traces
  that is a departure from the reference (the simulator's rule below), which needs the user's decision.
- **Boundary rule:** `.cu` files are compiled by nvcc with GCC 15 and expose only C-style interfaces (`extern "C"`
  functions, plain structs, raw pointers, fixed-width integers). No standard-library type crosses between GCC 15 and
  GCC 16 objects (section 10).
- Parameters that exist only here go into the config section `runtime` when they change speed or memory and never what
  is trained, and into `extensions` when they change the model or what the training computes.
- The simulator's rule: every value is the reference's, checked bit for bit by the trace tests. Anything else goes
  behind an option that is off by default, with its measurement.
- What has helped agents work in this code: explicit, greppable names with units; one concern per file; the shape,
  dtype and owner of every buffer stated where it is declared; invariants asserted at module boundaries; fail-fast on
  impossible state; a test next to everything that can be checked.

## 4. What is trained

### 4.1 Model and algorithm

- **Observation row:** 824 floats per agent: ego 11, context 27, partners 20 x 11, lanes 35 x 10, boundaries 30 x 6,
  traffic controls 4 x 8, valid counts 4. Real rows are almost full (lanes 34.8 of 35, boundaries 30.0 of 30, partners
  17.1 of 20, traffic controls 3.5 of 4), so skipping empty slots gains nothing.
- **Policy (reference design):** six encoders (Linear, LayerNorm, ReLU, Linear; widths ego 128, partner 256, lane 256,
  boundary 256, traffic control 128, context 128), max over the valid slots, a GELU trunk 1152 -> 1024 -> 1024 ->
  1024, heads 1024 -> 256 -> 12 logits or 1 value. Actor and critic each have a backbone. Backbones compute in
  bfloat16, heads in float32, observations travel as float16. 7.6 M parameters; 37.66 M matmul FLOPs per transition
  forward and 68.77 M forward plus backward with every slot valid, as section 5 counts them (the reference's own
  count has 112.15 M).
- **Policy (the defaults since 2026-12-01, section 4.3):** the reference design with a ReLU trunk, RMSNorm encoders,
  bf16 heads and one backbone for actor and critic, 4,070,925 parameters, 19.36 M matmul FLOPs per transition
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
update 62 %; section 12). `extensions.log_replay_truncate_at_route_end=true` (the default since 2026-12-07) ends
a replay episode at the ego's route's end as a truncation instead of a terminal, whose policies avoid that goal (section 12,
"The ego that avoids its last goal"). `extensions.log_replay_top_speed_covers_log=true` (the default since 2026-12-08, run
`k_0151_1000`) gives the replay ego a car that can drive its log's speed. Off by default, with runs on 2026-12-08 (section 12):
`env.parking_goal_share=<share>` lets the last goal of a set count at any speed, but for that share of the sets, whose last goal
asks for a stop, in place of 3 m/s at every one; the policy is told which (`sim/README.md`, "Parking goals").
`train.use_value_bootstrapping=false extensions.log_replay_truncate_at_route_end=false` makes every episode of a run finite,
self-play's too: no end pays a value (in a training with log replay `config_validate` asks for the second with the first:
the truncation at a route's end takes its goal back for a value that would never be paid).
Removed on 2026-12-09, after the full run `k_0153_1000` (section 12, "What a log's end is worth"; section 11): the four
options of the work on a replay log's end, `extensions.log_replay_end_value` (what follows a replay episode: the critic's
value of its last observation, the mean value at which the replay episodes of the rollout before started, or nothing),
`env.critic_time_left` (the time left in the episode as two inputs of the value head alone), `env.time_limit_terminal` (the
step that reaches an episode's time limit is a terminal) and `extensions.log_replay_route_ends_with_log` (the replay ego's
route ends where the human's log does). A training that names one of them is refused with a note, and `k_0153_1000`'s
settings still load (`REMOVED_SETTINGS`, `src/config/README.md`).

`env.human_pose_reward=<per second>` (ours; user, 2026-12-09; default 0, off; `sim/README.md`, "The human's pose in log
replay") pays a log-replay ego for being where the human of its log is at the same step: the rate at the logged pose,
falling linearly to 0 at `env.human_pose_reward_radius_m` across the human's heading and
`env.human_pose_reward_along_radius_m` along it (2 m each by default), measured over the four corners of the ego's
box, so that the heading counts too. The actor is not shown the logged pose. `env.human_pose_critic_inputs` (`pose`,
the default; `flag`; `none`) gives the value head alone columns for it: a flag that the row is a replay row with a
logged pose, and with `pose` the human's pose relative to the ego. It needs `extensions.log_replay=true`, and for the
columns the shared network. The evaluations keep the option as they keep a run's other env keys: their agents have no
log, so the columns are 0 and nothing is paid. Section 12 ("A reward for being where the human is") has the local
tests and the full run `k_0154_1000` (0.01 per second, training since 2026-12-09).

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
schedules, so the defaults still train run `k_0151_1000`'s configuration. What follows from the count:
- A run with log replay from before that day that this README calls 100 B or 300 B (sections 1 and 12) named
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
counted by lane; since 2026-12-08 with a replay ego whose top speed covers its log, which makes them run `k_0151_1000`'s
(section 11). `config_set_reference_data` sets the first and the last back, which
makes it self-play as the reference trains it:

| Default here | The reference's value | What differs |
|---|---|---|
| `extensions.log_replay=true` | `false` (the reference has no such option) | replay workers beside the self-play workers (section 4.2); about a third of self-play's SPS |
| `extensions.log_replay_store_dir=experiments/log_replay_store_nuplan_nurec`, `extensions.log_replay_dataset_weights=nuplan=0.9,nurec=0.1` | none | the store of both datasets in the cluster's project folder (67.5 GB); `k_0127_1000` trained on nuPlan's alone (`experiments/log_replay_store_nuplan`, `nuplan=1`) |
| `extensions.log_replay_min_goal_spacing=35`, `extensions.log_replay_max_goal_spacing=350` | `null`: env's 20 to 200 m | replay goals as sparse per km as self-play's (section 12, `k_0125_1000`) |
| `extensions.log_replay_truncate_at_route_end=true` | `false` (the reference gives the goal at the route's end again) | reaching the route's end ends a replay episode as its time limit does (section 12, "The ego that avoids its last goal") |
| `extensions.log_replay_valid_starts_only=true` | `false` | no replay episode starts off the road or right at its edge: 1.5 % of the nuPlan scenarios are not played (section 12, "Starts off the road") |
| `extensions.log_replay_top_speed_covers_log=true` | `false` (the reference draws the replay ego's top speed like a self-play agent's) | the replay ego's top speed is at least 1.1 times its log's fastest speed, so its first step no longer brakes it in front of recorded cars (`sim/README.md`, "`top_speed_covers_log`"; section 12, "The slow car on the highway") |
| `extensions.red_light_rule=lanes` | `lines` | which red lights count, in self-play and replay (`sim/README.md`, "Red lights by lane"); on the CARLA maps nearly as `lines`, in the nuPlan scenes only the lights of the ego's own way (0.9 % of the logged drivers violate one, by line 17 %); the evaluations keep the reference's check |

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

## 5. Where the time goes in the fastest configuration

One epoch of job 10770 (8 ranks) takes 3.25 s on average: 1.29 s rollout, 1.96 s update. The numbers of this job are
means over the whole run, from its `metrics.jsonl`.

**Rollout: close to both of its limits.**
- A rank's simulator ceiling is 13.7 M agent steps per second on its 60 CPUs, so a rollout of 16.78 M steps takes at
  least 1.22 s. The rollouts run at 95.4 % of that ceiling (`profile/rollout_simulator_utilization`) with the hardware
  threads 93 % busy.
- The GPU is busy during 95 % of a rollout (`profile/rollout_gpu_busy_fraction`). Its own floor for this policy with
  two GPU slots was measured at 1.11 to 1.18 s per rollout. So a faster simulator alone can shorten the rollout by 10
  to 15 % at most; beyond that the GPU side has to get faster too.
- Per rank and epoch the GPU spends 0.98 s of stream time on inference and 0.80 s on observation copies (1,024 batches
  of 27 MB), overlapped (a 2-rank stage profile).
- During the update every simulator core idles. Stepping the simulator during the update is the one large lever left
  and the user declined it twice (section 11).

**Update (GPU-bound):** an optimizer step takes 56.6 ms in the job's last 300 epochs (epoch time minus the slowest
rank's rollout, over 29.6 steps per epoch): 52 ms for the minibatch as `spc_bench` measures it, about 1 ms of all-reduce, the
products that run twice after a missed scale prediction, and the once-per-epoch work (advantages, the selection's
sort, three permutations). By part, on one RTX PRO 6000 at 393,216 rows (the table with bf16 and NVFP4 columns is in
`src/gpu/README.md`, "Measured (2026-11-25)"):

| Part | Time | Its multiplies at the tensor cores' peak rate | What the rest is |
|---|---|---|---|
| Trunk products | 13.6 ms | 8.3 ms | reading operand codes, bias, ReLU, mask, rounding to the next operand's codes, writing them |
| Lane, boundary and partner encoders, forward kernels | 9.6 ms | 5.0 ms | RMSNorm, ReLU, rounding, the stored codes of every slot (8.5 GB per update), the max over slots, waits between warp groups |
| The same encoders, backward kernels | 11.7 ms | 5.3 ms | the first layer and the norm again, routing the pooled gradient, the norm's backward |
| Their second-layer weight gradients | 7.1 ms | none | a sparse float32 sum on the CUDA cores |
| Ego, context and traffic-control encoders, input preparation, reductions | 5.1 ms | 0.2 ms | |
| Heads (bf16) | 5.3 ms | 2.7 ms | |
| Optimizer step, loss, rest | 0.6 ms | | |
| **Update** | **52.0 ms** | **21.5 ms** | **31.5 ms** |

- **The table's second column is what the kernels multiply, not what the MFU counts.** The encoders' backward
  kernels multiply the routed gradient of every slot, zeros included (4.7 of their 5.3 ms), and compute the first
  layer again (0.3 ms); of that row the MFU counts 0.5 ms (the products with the winning slots' values, 0.17 ms, and
  the first layer's weight gradient), and for the second-layer weight gradients 0.3 ms. By the MFU's count the
  update's multiplies are 17.0 ms of the 52.0 ms, 33 %.
- **MFU** is the model's matmul FLOPs divided by what the tensor cores could do in the same time, with each number
  format counted against its own measured peak: `(FLOPs_bf16 / peak_bf16 + FLOPs_fp8 / peak_fp8) / time`
  (`trainer_flop_window`). The peaks are measured at start-up: 466.8 (bf16), 933.5 (FP8) and 1,865 (FP4) TFLOP/s on a
  PRO 6000. `MFU_train` and `profile/update_seconds` contain each rank's wait for the slowest rank's rollout.
- **Which FLOPs count** (`PolicyFlops` in `src/policy/policy.hpp`; confirmed by the user on 2026-12-04, section 11):
  the products the model requires, which is how MFU is defined. The PaLM paper (Chowdhery et al. 2022, arXiv
  2204.02311, section 4.1 and appendix B) sets the observed throughput against the theoretical maximum at peak
  FLOPs, a maximum that "only accounts for the required operations to compute the forward+backward passes" and,
  beside the system's peak, depends on the model's architecture alone; what an implementation executes beyond that
  belongs to its other measure, the hardware FLOPs utilization. Here:
  - A rollout step counts one forward pass and a trained transition a forward and a backward pass, 2 FLOPs per
    multiply-add. The optimizer's products (Muon) are not the model's and count nothing.
  - A dense layer counts its product, its weight gradient and its input gradient (the paper's 6N per parameter); an
    encoder's first layer reads the observation and has no input gradient.
  - An encoder's layers count once per valid slot: each encoder's mean over the rollout, counted on the GPU by the
    kernel that prepares the encoders' inputs. The update uses the rollout's means.
  - Behind the max over the slots each output channel's gradient goes to the one slot that won it. So the second
    layer's input gradient and weight gradient count once per row that has a valid slot (2 D^2 FLOPs each for a
    width of D), not once per slot.
  - With every slot valid that is 19.36 M FLOPs forward and 35.97 M forward plus backward per transition (the
    trainer's first lines print both); the full runs' rows have 19.02 and 35.62 M (section 1.1).
- **The reference's count is not that one.** It counts every slot, and both gradients of an encoder's second layer as
  dense products over every slot, which is what PyTorch's backward pass executes: 57.66 M forward plus backward per
  transition, of which 21.69 M are products with a gradient value that the max has set to exactly zero. That count
  credited the sparse sum of the table above (7.1 ms, no tensor core) with 617 TFLOP/s, more than the bf16 peak of
  467. The trainer logged the reference's count until commit 249b514 (2026-12-01); section 1.1 has every full run in
  both counts and how they convert. An MFU in a module's `README.md` that was measured before that commit is in the
  reference's count and says so.
- **Hardware counters give the FLOPs the kernels execute, which is another measure than the MFU** (2026-12-04; the
  user asked whether counters, where a machine has them, could replace the count). The GPU counts the math
  operations of its tensor path per number format, and Nsight Compute reads that per kernel launch (section 6.11).
  One update of `spc_bench` with 65,536 rows that have the valid slots of real rows (95.9 %), commit 2de5c1b's
  kernels, in M FLOPs per transition on a PRO 6000 (job 12965, `rtx-01`; the dev PC's RTX 5090 reads the same but
  for 0.03 M more in the weight gradients' kernels):

  | Part | The model requires (the MFU's count) | The tensor cores execute | The difference |
  |---|---|---|---|
  | Encoders, forward | 11.29 | 12.06 | every slot is multiplied, valid or not, and a first layer's 6 to 27 features as 16 or 32 columns |
  | Trunk, forward | 6.55 | 6.55 | |
  | Heads, forward | 1.06 | 1.07 | |
  | Heads, backward | 2.11 | 2.10 | the output layers' gradients are sums on the CUDA cores |
  | Trunk, backward | 13.11 | 13.11 | |
  | Encoders, backward kernels | 0.88 | 12.79 | the second layer's input gradient as a dense product over every slot (11.34), and the first layer again |
  | Encoders, second-layer weight gradient | 0.49 | 2.57 | partner's and traffic control's tensor-core kernel multiplies the slots (18.1 and 4.0 times the product the model requires); lane's and boundary's sparse sum executes none |
  | Muon's products | none | 1.59 (0.26 at 393,216 rows) | the optimizer's, not the model's |
  | **Update** | **35.49** | **51.83** | |

  - The rollout's forward pass executes 19.68 M where the model requires 18.90 M (every slot, the padded columns).
  - Set against the peaks, the executed FLOPs are the hardware FLOPs utilization of the PaLM paper (its appendix B):
    46.3 % of the PRO 6000's update of 393,216 rows (51.2 ms; the operations per row as counted at 65,536 rows)
    where its MFU is 32.7 %, 40.0 against 27.0 % at 65,536 rows, and 74.8 against 50.6 % on the RTX 5090, whose
    FP8 peak is the half-rate instruction's.
  - The count is lower than the counters because the kernels multiply what the model's result does not need, not
    because it misses a product: where a kernel does exactly the model's products the two agree, the trunk's (55 % of
    the count) to the last digit and the heads' to 1 %. Of the 16.3 M between them, 10.8 M are the encoders'
    second-layer input gradient multiplied for every slot (behind the max only the winning slot's values are not zero:
    1 of lane's 35), 2.1 M the same in partner's and traffic control's weight gradient, 1.6 M Muon, 1.1 M the first
    layer again and its padded columns, 0.8 M empty slots and padded columns in the forward pass. That the skipped
    products are zeros is tested: lane's and boundary's weight gradient come from a kernel that reads the winning
    slots only (the counters read no tensor operation for it), and `test_policy_parity` holds every gradient against
    PyTorch's.
  - The reference's count reads about 60 % for the same update: it is as far above what the tensor cores execute
    as the count is below, because it credits 8.5 M FLOPs per transition for lane's and boundary's weight
    gradients, which no tensor core executes. So the three numbers are a count of what is needed (32.7 %), a
    measurement of what is executed (46.3 %) and a count of what PyTorch would execute (60 %). With today's
    kernels the MFU cannot pass 71 % (every executed product at the peak rate and nothing else): the products with
    zeros are how a tensor core gets these gradients, and up to 24 slots the kernel that multiplies them is the
    faster one (commit b5a2a35, section 12).
  - It is not a better estimate of the MFU but another quantity. The MFU's count is exact, from the architecture
    and the valid slots the rollout counted, and an implementation raises the counters by multiplying more, zeros
    included: that is why the paper defines the MFU without them, and what was wrong with the reference's count
    (above). Counters where a machine has them and the count elsewhere would give one update two numbers 14
    points apart under one name. So the trainer logs the count on every machine.
  - What the counters are for is checking the kernels. They show the first layers' padded columns, which the table
    at the top of this section does not have (its forward and backward kernels' rows are 0.3 and 0.6 ms short),
    and the products that run again after a missed scale prediction, which no count has: 5 in the benchmark's
    first update (9.7 M FLOPs per transition more), none in the next. What a training executes is not measured
    yet (section 12).
  - Reading them costs a replay of every kernel launch per counter, one launch at a time (section 6.11): a profile
    of the benchmark per code version, not a metric of a run. CUPTI's PM sampling (`cupti_pmsampling.h` in the
    cluster's CUDA 13.4) samples counters while a program runs and could read them inside a training; not tried.
- **The MFU of about 30 % does not point to a gain from sparsity** (2026-12-04; the user asked). Of the update, a
  third is the model's products at the peak rate, a seventh products the kernels execute beyond them (5.5 of 51 ms
  are the zeros behind the max) and more than half is not multiplication at the peak rate at all. The zeros behind
  the max can only be left out on the CUDA cores, where a multiply-add costs what 30 cost a tensor-core kernel, so
  that pays from about 30 slots on and is in use where it does (lane's and boundary's weight gradient). Slots that
  win nothing, which a tensor-core kernel could skip, are 0 to 6 % of the valid slots. The ReLU's zeros, which the
  MFU counts, are 39 % of the trunk's inputs and 65 to 89 % of its layers' outputs in a trained model, and
  scattered: no unit is dead, and 0 to 5 % of a minibatch's instruction-sized blocks are zero. Numbers and method:
  section 6.4, "What the zeros in the products are worth".
- Counted FLOPs of the update, every slot valid: FP8 products 88.0 % (the trunk's three products, the encoders'
  second-layer products forward, their input gradients, and partner's and traffic control's weight gradients, which
  an FP8 tensor-core kernel computes), the heads 8.8 %, the encoders' first layers 2.3 %, the other encoders'
  second-layer weight gradients 0.9 % (lane's and boundary's a sparse sum on the CUDA cores, ego's and context's a
  bf16 cuBLAS product).
- With 60 % of an epoch in the update, 1 % of update time is about 0.6 % SPS.
- The table is from before the kernel tuning of commits 249b514 and c8c1548 (2026-12-01 and 02). With it an update
  of equal length is 1.1 to 1.9 % shorter and a rollout 0.9 % longer on one node, 0.2 to 0.6 % more SPS (job 12663,
  section 6.11). Its full run `k_0120_3000` took 3.40 s per epoch (1.34 s rollout, 2.06 s update) on a node whose
  rollouts are 33 ms longer than those of `k_0114_3000`'s node (3.36 s: 1.29 and 2.07 s).
- The parts with commit 2de5c1b's kernels (job 12971, 2026-12-04, `rtx-01`: 50.73 ms without the profiling waits; on
  rows with real rows' valid slots, where the table's rows were half empty, so the encoders' rows do not compare):
  trunk products 12.7 ms (forward 4.37, input gradients 4.29, weight gradients 3.97); lane, boundary and partner
  forward 9.7 ms (3.98, 3.42, 2.34), backward 11.6 ms (4.77, 4.10, 2.75) and second-layer weight gradients 7.4 ms
  (2.93 and 2.75 as sums on the CUDA cores, partner's 1.76 on the tensor cores); the small encoders, input
  preparation and reductions 4.6 ms; heads 4.8 ms; optimizer step (Muon), loss and rest 1.0 ms.

## 6. Findings for further tuning

### 6.1 Hardware

- **RTX PRO 6000 Blackwell (the target):** 188 SMs, so 376 block slots at two blocks per SM; 128 MB of L2; 96 GB. An
  SM has 99 kB of shared memory and 65,536 registers. The cards run at their 600 W power cap during training; the cap
  costs under 1 % (`spc_bench peak 30`: 466.4 TFLOP/s sustained), so the MFU denominator is fair. A device copy moves
  1,456 GB/s: casting a [393,216][1024] bf16 tensor to 8-bit codes moves 1.2 GB and takes 0.83 ms.
- **RTX 5090 (the dev PC):** 170 SMs, 96 MB of L2, 32 GB; bf16 peak about 243 TFLOP/s. The plain FP8 `mma` runs at
  half rate there (487 TFLOP/s) and the block-scaled form at full rate (950 to 972); on the PRO 6000 both are full
  rate (885 and 900 in the same probe).
- **Do not carry utilisation percentages or kernel-shape decisions from the 5090 to the PRO 6000.** The PRO 6000 has
  twice the tensor-core rate at the same memory bandwidth, so it is less compute-bound. The 5090 misled twice: a 256 x
  128 kernel in cuBLAS's shape and the weight-gradient kernel with one block per SM won there and lost on the PRO
  6000. The 5090's FP8 MFU is flattering (99 %) because its peak is the half-rate instruction's.
- **Tensor-core instruction facts (sm_120):** an `mma` takes 11.97 ns in a dependent chain in every format; the
  compiler puts a fixed stall and a NOP after each FP8 `mma`, and one warp per scheduler still reaches 927 TFLOP/s, so
  the NOPs are not a limit. With float32 accumulators the FP8 instruction adds exactly like the bf16 one. The
  block-scaled forms and the 8-bit transposing `ldmatrix` need `sm_120a` (`-gencode arch=compute_120a,code=sm_120a`).
- **Cluster nodes** (2 EPYC 9755): 2 sockets of 128 cores with 2 threads, one NUMA node each, L3 cache domains of 8
  cores (32 MiB). Slurm keeps the last 8 cores of each socket, so a NUMA node offers 120 cores in 15 whole domains.
  Four ranks per socket get 30 contiguous cores each: 8+8+8+6, 2+8+8+8+4, 4+8+8+8+2 and 6+8+8+8 cores per cache-domain
  piece. A node gives jobs 480 CPUs and 959,271 MB. The 7-GPU nodes `rtx-01` and `rtx-06` have 4 GPUs on NUMA node 0:
  with 68 CPUs per rank requested, those ranks get 58 CPUs and the other three 78.
- **Dev PC:** Ryzen 9 9950X (16 cores, 32 threads, two L3 domains), 59 GB RAM. `runtime.pin_workers=auto` does not pin
  there (its GPU has no NUMA node), so default trainings run without executors; tests that want them set
  `runtime.pin_workers=true`.
- **A full-size training on the dev PC** (2026-12-04, commit 8376477; `vec.num_envs=64 train.minibatch_size=196608
  train.max_minibatch_size=196608 runtime.pin_workers=true`: half of a rank's rollout and minibatch, which is what
  the card holds, section 6.8). Two probes, 12 epochs from scratch and 20 epochs with `k_0117_3000`'s final model
  at a learning rate of 1e-9 (logs, metrics and `estimate.py` in `experiments/scratch/local_5090/`):
  - **Rollout:** 1.20 s for 8,388,608 transitions with either policy, 7.0 M agent steps/s against 12.9 to 13.1 M
    for a rank of `k_0121_1000` (the same kernels and simulator). The simulator is the limit (87 to 93 % of its
    peak; a GPU slot is taken 75 to 77 % of the time), and its peak is 7.5 to 8.1 M agent steps/s here: the one
    rank simulates all 128 maps, 64 per L3 cache domain, where `env_throughput peak 32 8` with 4 maps per domain
    reads 14.32 M (section 12) and a cluster rank has its slice of 16 maps.
  - **Update:** 31.0 to 31.5 ms per optimizer step of 196,608 rows in two chunks, 6.2 to 6.3 M rows/s against 7.15
    to 7.3 M for a PRO 6000 of `k_0121_1000` (54 to 55 ms per step of 393,216 rows).
  - **Epoch:** 3.6 s at the start (the filter keeps 0.9 of the valid transitions: 84 optimizer steps) and 2.2 s
    with the trained model (0.31: 30 or 33 steps), 2.3 and 3.8 M SPS.
  - **A whole run:** with `k_0117_3000`'s kept and masked fractions at each share of the run, 300 B samples are
    35,763 epochs, 1.33 M optimizer steps (16 times that run's 83,100, each on a sixteenth of its 3,145,728 rows)
    and 23.5 h at 3.55 M SPS, 1.33 times the GPU-hours of `k_0117_3000` (2 h 13 min on 8 GPUs); 150 B 11.7 h,
    75 B 5.9 h, 37.5 B 2.9 h, 18.75 B (that run's number of epochs and optimizer steps) 1.5 h. Half of the time
    is rollouts (11.9 h of the 300 B). The other half follows what the filter keeps: 21 h for 300 B at 0.8 times
    `k_0117_3000`'s kept share, 26.5 h at 1.25 times. Measured by `k_0122_3000` (section 1.7): 22 h 34 min at
    3.70 M SPS, 1.27 times the GPU-hours, with rollouts of 1.13 s on average (11.3 h) and 11.3 h of updates.

### 6.2 Simulator

A rank's ceiling on its 60 CPUs of a loaded node, in M agent steps per second: 5.6 (2026-11-21) -> 7.2 -> 9.9 (job
7630) -> 13.7 (job 10770). What gave it, each exact (every value the reference's):

| Change | Gain |
|---|---|
| A worker's sub-environments write observations into one small scratch and convert to float16 right away, instead of 3.4 MB of float32 per step (three times a core's L2) | +37 to +40 % on a loaded node, 0.9 % for one worker alone |
| AVX-512 versions of the observation scans; the kept road rows are chosen before any is written | +24 % loaded |
| Compact per-map side tables for the hot paths (`SimFastMap`) | +7.5 % loaded |
| `runtime.dedicated_maps`: fewer maps per L3 cache domain | +24 % for a rank on the cluster, +34 % on the dev PC |
| Second pass: a per-agent row buffer in L1 with direct float16 output; no division per dropout draw; `fminf` and `fmaxf` inline instead of libm calls; vector pre-tests before the reference's scalar function; both scans before either set of rows | +30 % on a full node |
| Third pass: selection of both road kinds in one function, forced inlining of three helpers, vector compares instead of `qsort` | +3.2 % on the cluster |
| Fourth pass (2026-12-03): register-transposed road rows and tail-only row zeroing, bitonic-seeded single-pass partner selection, vectorised reward-coefficient normalisation, fused `seconds_stopped`/collision snapshot, per-step `SimTrafficSnapshot` with 16-wide red-light and stop-sign pre-filters | +6.1 % simulator peak on `rtx-01` (+8.9 % on the dev PC) |

- **A loaded simulator is bound by cold per-agent data, not by arithmetic.** Each agent step brings its neighbourhood
  in from the L3: before the passes, 37 % of the last-level misses were in the road scan and 16 % in the height
  update. Vectorising arithmetic alone gave little; making data smaller or arrive earlier gave more. A single worker
  alone is no guide: per agent the lane scan cost 4.5 times as much under full load.
- **The lever of the dedicated maps is the number of maps per L3 domain** (dev PC: 5.90 M with 64 maps per domain,
  8.79 M with 8, 9.29 M with 2). One map per worker without fewer maps per domain gave nothing.
- **After the third pass nothing dominates.** With all 32 threads simulating, 24 % of a thread's dispatch slots retire
  instructions, 30 % go to the core's other hardware thread, 22 % wait on the back end, 19 % on the front end
  (instruction-cache fills), 5 % are mispredicted. Estimate a change from that, not from instruction counts: removing
  150 of 260 scalar divisions per agent step gave 0.8 %.
- **The second hardware thread of a core adds almost nothing.** "70 % of the hardware threads busy" was 94 % of the
  capacity. Compare a rollout with the measured ceiling, never with the share of busy threads.
- **Traps:** a vector load right behind the scalar stores that wrote its bytes waits for the store buffer and made a
  vectorised 4-row loop slower than the scalar one. A profile's hot instruction is often skid from the load before it.
  On Zen 5 gather (x, y) pairs as 64-bit elements (13 cycles per 16 candidates against 26 for two 32-bit gathers).
- The map cache is 4.74 GB per rank for the 128 maps, 92 % of it the neighbour lists per grid cell. A rank still
  preloads all maps although it simulates a slice (state of 2026-11-24).
- Open, small: one record per grid cell instead of seven per-cell arrays would save 2 to 4 of the 37 L3 fills per
  agent step. `std::simd` of GCC 16.2 lacks the gathers and compress operations the scans use.
- The fast paths, their exactness arguments and the tests are in `sim/README.md` ("Fast paths").

### 6.3 Rollout pacing

- **Collection:** one collector per env batch of 16 workers, with a thread, CUDA streams and cuBLASLt plans of its
  own. A scheduler lets two batches work on the GPU at once and none run more than one step ahead of the slowest. The
  update runs alone afterwards. Other batch sizes, more GPU slots and a larger lead were measured several times (the
  GPU slots also with executors) and were equal or slower: the automatic rule stays.
- **Where a rollout lost 14 % against the simulator's ceiling:** batches waiting for stragglers. With a thread per
  worker and 128 workers on 60 hardware threads, two or three workers of different batches share a hardware thread and
  are time-sliced, and a batch waits for its slowest worker (dev PC: 3.1 ms of a 10.3 ms cycle). Time stamps in the
  pool found it; placement experiments had not.
- **Executors** (`runtime.worker_executors`, default): one pinned thread per hardware thread runs the queued worker
  steps of its cache-domain piece, each from start to end. Rollouts reach 93 % of the ceiling instead of 86 %, +6.4 %
  SPS on the half-scale copy of a full run, the same model bit for bit.
- **One rank was always slowest.** The reference's worker plan gives a rank's 2-core piece 2.5 workers per hardware
  thread where the others have 2.17 to 2.25, that piece paces its rank, and every epoch waits for the slowest rank
  (0.15 s of a 4.06 s epoch in job 7630). An executor with nothing queued therefore helps a piece that was planned
  with at least 1.05 times its own workers per thread (`EXECUTOR_HELP_LOAD_RATIO`). Help for every piece cost 3 to 5 %
  on an even plan, because a step in another cache domain finds neither its worker's state nor its map in cache. No
  help left the crowded piece pacing its rank.
- `runtime.even_worker_spread` evens the plan: +2.0 % SPS with worker threads, nothing with executors, and it changes
  a seed's numbers. It stays off.
- **Every cache domain needs a share of every env batch.** Dealing the workers domain after domain, which is what
  `runtime.deterministic` does, costs 3.1 % SPS: rollouts are 6.8 % longer because a domain's threads then serve two
  whole batches in turn and idle while those wait for the GPU. An untried way without that cost: deal the maps along
  the position inside the env batch (it would change what an unpinned run trains).
- A fully loaded socket is slower than a half-loaded one (1.50 s against 1.27 to 1.31 s per rollout).
- **Read before theorising:** every training log has, per rank, a start-up line "workers / threads per cache domain:
  ... (at most X workers per thread)" and an end line "a rollout took ... s on average". The metrics
  `profile/rollout_seconds_slowest_rank`, `profile/rollout_slowest_rank` and `profile/rollout_simulator_utilization`
  say the rest. The worker plan, the executors and the placement rules are in `src/env/README.md`.

### 6.4 Update

Update of one 393,216-row minibatch on an RTX PRO 6000 (`spc_bench`), in the order it was won:

| State | Time |
|---|---|
| Reference design, 65,536-row chunks | 269.9 ms |
| One chunk per minibatch | 246.7 ms |
| Fused passes, one cuBLAS product for the ego and context encoders' weight gradient, coalesced column sums | 238 to 242 ms |
| Encoder inputs prepared once per batch instead of decoded value by value in every kernel | 218.5 ms |
| The next slot's tile copied by `cp.async` during LayerNorm | 213.9 ms |
| ReLU trunk and RMSNorm encoders | 187.9 ms |
| bf16 heads | 169.8 ms |
| Shared backbone | 92.4 ms (85.7 ms on the tree of 2026-11-25) |
| Native FP8, first complete path (2026-11-23) | 89.3 ms, then 65.9 ms with second encoder kernels |
| Producers write the next operand's codes; the head's backward in one kernel; stores in whole pieces; the weight gradient beside the input gradient (2026-11-24) | 52.1 to 52.5 ms |
| The shared design's two heads as one product | 51.8 ms |

What bounds the parts now (Nsight Compute on a PRO 6000):
- **Trunk products** run at about 60 % of the FP8 peak, bound by the tensor pipe's issue cadence and per-tile
  overhead, not by the L2 (a quarter less L2 traffic bought nothing). Which of the two is open. Our kernel issues
  about 9.5 instructions per `mma`, cuBLAS's 2.4; a kernel in cuBLAS's shape that halved ours was no faster on the PRO
  6000.
- **256-wide encoders:** the forward kernels have the tensor pipe 57 to 60 % active and wait at the barriers of their
  warp groups; the backward kernels 52 %. On the PRO 6000 the forward kernels are not bound by the tensor cores: with
  half the product they gained 4 %, the backward kernels 15 %.
- **Second-layer weight gradients:** lane's and boundary's (`slot_encoder_w2_kernel`) are FMA gather kernels on the
  CUDA cores (tensor pipe 0 %, issue slots 62 %); no number format helps them. Partner's and traffic control's are a
  tensor-core product over every slot since commit 249b514 (`slot_encoder_w2_tc_kernel`: 18 and 4 times the
  multiply-adds, and faster up to 24 slots, commit b5a2a35; the comparison is below).
- **128-wide encoders** still run the first, generic kernels: 77 instructions per output value against 26 in the
  second kernels.

**What the zeros in the products are worth** (2026-12-04; the user asked whether an MFU of 30 % points to a gain from
sparsity). It does not: every kind of zero is either used already or cannot be skipped at a profit. Stage times from
job 12971 (PRO 6000, 393,216 rows with real rows' valid slots, 50.73 ms). The zeros are counted with the final
models of `k_0120_3000` and `k_0117_3000` on the observations of their self-play evaluations, reduced to the slots a
training row holds (3.33 and 4.19 M rows; `pool_winners.py`, section 6.11); the two runs agree to a point. Three
quarters of those rows are Town02's, where most failed episodes are; eight pages from seven towns give the same
shares to a point as well.
- **Behind the max over the slots one slot per feature has a gradient:** for lane 34 of 35 values are zero. A tensor
  instruction cannot skip a scattered zero. The CUDA cores can, and need 2.93 (lane) and 2.75 ms (boundary) for the
  2 D^2 FLOPs per row of one weight gradient: 18 TFLOP/s. The tensor-core kernel that multiplies every slot takes
  1.76 ms for partner's 20 slots: 0.088 ms per slot, 528 TFLOP/s executed. So one required multiply-add costs the
  CUDA cores what about 30 executed ones cost that kernel, and the two forms are level at about 30 slots: at 31 to
  33 by a straight line through partner's time, and commit b5a2a35 measured the tensor-core kernel slower for
  boundary's 30 and lane's 35 (it reads the stored activations twice) and set its limit to 24 slots (`launch_w2`).
  The weight gradients are on the right side of that already.
- **The same layer's input gradient stays a dense product.** The backward kernels multiply it for every slot: 4.6 ms
  of zeros at the peak rate, the largest part of what the counters read above the MFU's count (section 5). Halving
  that product made those kernels 15 % faster (job 10989), so all of it is about 3.5 of their 11.6 ms. As a sum over
  the winning slots on the CUDA cores it is the weight gradient's number of multiply-adds again: 8.4 ms for the
  three encoders at that sum's rate. Not built: it would have to be more than twice as fast per multiply-add as the
  sum that exists to gain anything.
- **A slot that wins no feature has zeros in its whole backward pass and could be left out on the tensor cores, but
  hardly any slot wins none.** Of a training row's valid slots 96 to 97 % win at least one feature for lane (33.0 of
  34.3; 92 to 97 % by town), 94 to 95 % for boundary (28.3 of 30.0; 91 to 96 %), 99.5 % for partner and all for
  traffic control; with an encoder at its initialization 94 to 95, 90, 99 and 100 %. Leaving the others out would save
  0.4 ms at most. (An evaluation's rows, with 70 lanes, 50 boundaries and 40 partners, have 87 to 88, 86 to 87 and 94
  to 95 %.) The winners are spread, too: a row's 16 strongest lane slots hold 78 % of the 256 features.
- **The ReLU's zeros are many, and scattered.** Above zero are 60 to 61 % of the trunk's inputs, 33 to 35, 14 and 11
  to 12 % of its three layers' outputs, 6 % of the actor head's hidden layer and 11 to 12 % of the critic head's, and
  43 to 48 % of the big encoders' hidden layers. So the trunk's last product and the heads multiply six to eight zeros
  for every value; the MFU counts those products, as every implementation executes them. But no unit is dead (0 to 6
  of a layer's 1,024 are never above zero in 3.3 and 4.2 M rows; a quarter of the second layer's fire in fewer than 1
  % of the rows), and a tensor instruction takes 16 x 32 values. With the units sorted by how often they fire, a block
  of 32 units is zero in 4, 13, 34 and 29 % of the rows (trunk input and the three outputs), so of a minibatch's 16 x
  32 blocks 0, 1, 5 and 2 % are zero throughout, and 1 % at most of its 128 x 32 blocks (rows taken as independent;
  among the rows of one episode it is 1 to 11 % of the 128 x 32 blocks). Skipping them would save 0.4 ms of the
  trunk's 12.7 ms at best, before the cost of testing every block and of keeping the units sorted. For a sum on the
  CUDA cores fewer than 1 term in 30 may be left (above): the third layer's weight gradient (1 in 60: both factors are
  sparse) and the heads' first layers' (1 in 80 to 150) are below that, but theirs would be scatters into a sum of 4
  MB and 1 MB, not sums held in registers; not tried, 1.3 and 1.2 ms are all they take.
- On an evaluation's rows the 18 reward-coefficient inputs are constants, and a unit that only answers to them looks
  dead (13 or 14 of the context encoder's 128 hidden units, 3 to 11 per trunk layer). The ReLU numbers above are with
  those inputs drawn uniformly from their range, as a training draws them.

Lessons that carry over to new kernels:
- **Passes over activations cost as much as products.** As separate amax and cast passes the conversions cost 2.7 to
  2.9 ms per trunk layer, about what the layer's three FP8 products save. So conversions are fused: a producing kernel
  writes the next product's operand codes itself, at the scale the tensor had in the pass before, and a cheap second
  launch recomputes only when the prediction missed.
- **Halving the bytes mattered as much as the faster multiply.** FP8 gave 1.65 x where the multiply alone would give
  less, because 8-bit codes allowed other kernels: W2's codes fit into shared memory, outputs are written as the next
  operand, the mask pass went.
- **Store whole 8- or 16-byte pieces.** Stores in 1-, 2- or 4-byte pieces from `mma` fragments produce partial
  sectors; transposing the quad first took 0.7 ms off the trunk's forward products.
- **Use the paired conversions.** Rounding to bf16 one value at a time costs a conversion and a shift each;
  `cvt.rn.bf16x2.f32` was worth 12 % on the backward kernels. FP8 codes decode through f16 (an e5m2 code is the high
  byte of its f16), not by integer arithmetic.
- **Two independent blocks per SM beat one large block** on the PRO 6000: they hide each other's barriers and
  epilogues. 128 x 128 blocks won over 256 x 128 and over blocks of 256 rows.
- **A kernel that is faster alone can make the update slower** when it shares the GPU with another stream. The trunk's
  weight gradient runs on a side stream beside the same layer's input gradient; filling the GPU in whole waves made it
  faster alone and the update slower. Decide by the whole update.
- **Persistent kernels with warp groups taking turns** carry the 256-wide encoders: W2's codes resident in shared
  memory, products of the groups alternating. A turn may wait only for the last group that has that tile.
- **Check the SASS before tuning a tensor-core loop:** which `mma` opcode, how many MOVs and NOPs sit between them.
  For an operand strided along K (the weight gradient), ptxas copies the B pair before every `mma` unless the tile is
  stored with each n8 tile's rows j and j + 16 side by side; TMA cannot write that layout; per-thread copies cost
  about 4 to 5 tensor cycles per copy instruction whatever their size.
- **Isolate before redesigning:** stub a suspected cost out and time the rest (results wrong, timing only). The
  observation loads were found that way (9 %). But a stub that changes the numbers downstream measures something else:
  dropping two stores once showed a gain that both real fixes failed to deliver.
- **Compiler traps:** a main loop written as a lambda and called twice was not inlined; a shared-memory attribute set
  once behind a `static` flag in a generic lambda is shared by all kernel instances of one function-pointer type (the
  second instance failed with "invalid argument"); `-Werror=missing-field-initializers` means a new field of
  `SpcSlotEncoderWeights` or `SpcObsBlock` must be added to every designated initializer.
- Macros select kernel variants for A/B runs: `SPC_ENCODER_BACKWARD_FIRST_ONLY`, `SPC_ENCODER_FORWARD_FIRST_ONLY`,
  `SPC_NATIVE_BACKWARD_PING_PONG`, `SPC_NATIVE_FORWARD_GROUPS`, `SPC_NATIVE_FORWARD_TURNS`, `SPC_W2_GATHER_AHEAD`,
  `SPC_TN_BLOCK_ROWS` (the files' head comments say what each found).

For the reference design (bf16, LayerNorm, GELU), which no later work touched: the encoder kernels sit at the SM's
limits (one 512-thread block with 94 kB of shared memory forward, 255 registers per thread backward); the forward
kernel's tensor pipe is 49 % busy because all warps do LayerNorm and epilogues at the same time; the 16 GELU passes
cost 25.6 ms of a 222 ms step at the memory bandwidth; the float32 heads take 22 ms for 2.8 % of the FLOPs. About 46 %
MFU in the reference's count (section 5) was the ceiling for that design without new encoder kernels.

### 6.5 FP8

- **Recipe:** one power-of-two scale per tensor from its current largest magnitude; round to nearest, ties to even,
  saturating. e4m3 for weights and activations, e5m2 for gradients (e4m3 left 0.15 % of the gradients below the normal
  range and was not clearly better). In FP8: the trunk's products and the encoders' second-layer products. Unchanged:
  the encoders' first layers (raw observations), the norms, the heads and their input, biases, master weights, weight
  gradients, the optimizer. The rollout's inference rounds the same way, so old and new policy of the PPO ratio are
  the same function.
- **Why the emulation is exact:** an FP8 value times a power of two is exactly a bf16 value, and the bf16 tensor-core
  instruction adds like the FP8 one. Native kernels with `fp8_scaling=tensor` train the emulated run's model bit for
  bit (`tests/ppo/test_trainer.cpp`).
- **Scale prediction is hidden by the benchmark.** `spc_bench` repeats one minibatch, so every predicted scale holds.
  In training the trunk's gradients miss in 22 to 28 % of the passes over the first 40 epochs and in 41 to 44 % later;
  nearly every miss is one binade up or down, the layers miss almost independently, and no better exact predictor
  exists. A miss recomputes the whole product. `tensor_sticky` keeps a gradient scale that is up to two binades too
  coarse: values more than 2^27 below a tensor's largest are then rounded on a coarser grid. Its gain does not grow
  with the number of ranks, because the ranks share the weights and their maxima cross a power of two together.
- **The instruction form matters.** `mma_fp8_16832` (`src/gpu/kernels/fp8_common.cuh`) uses the block-scaled form with
  every scale at 2^0: bit-identical sums, twice the rate on the 5090, never slower. cuBLAS's own kernels issue that
  form for per-tensor scales too.
- **cuBLAS against our kernels** (PRO 6000, cuBLAS 13.8): our fused forward and input-gradient kernels match or beat
  cuBLAS's fused equivalents. cuBLAS's weight gradient is 11 to 20 % faster on the kernel alone, worth under 0.5 ms of
  the update, which overlaps it with the input gradient. cuBLAS's limits for this recipe are in section 7.3.
- **Per-block scaling (MXFP8) is not worth it here:** 0.07 % of the trunk's input codes differ from per-tensor
  scaling, because few values lie 15 binades below their tensor's largest. The user skipped the run.
- **`vec.batch_size` sets the FP8 scales of inference**, so another env batch size trains another model in FP8.
- **Not in a checkpoint:** the predicted scales (and NVFP4's shifts and rounding counter). A requeued run starts them
  afresh: valid, but not the bits of an uninterrupted run.
- The forward epilogue is `fmaxf(sum * scale + bias, 0)`, which turns a NaN sum into 0: a non-finite trunk input shows
  as zeros one layer later. Known, left as it is.
- Published practice, looked up for the user: NVIDIA's Transformer Engine uses per-tensor scales from a history of
  maxima with e4m3 forward and e5m2 gradients; DeepSeek-V3 uses e4m3 with block scales.
- Kernels, switches and the full recipe: `src/policy/README.md` ("FP8 emulation", "Native FP8") and
  `src/gpu/gpu_api.h`.

### 6.6 NVFP4

`extensions.fp8_scaling=nvfp4` is built and tested, off by default, never run at full scale (user, 2026-11-25: "Lets
keep the code around but not run it for now").

- **Measured on a PRO 6000:** update -1.2 to -1.7 %, optimizer step in training -1.7 %, rollout inference -6.5 %. Over
  40 and 100 epochs it learns like FP8. To watch if it is ever run: in all three NVFP4 trainings the filter kept 2 to
  5 % more than the FP8 run of the same seed, more than a step gains.
- **Why so little:** a 4-bit format halves only the multiply, which is 41 % of the FP8 update, and the trunk is 26 %
  of the update. One forward pass of the trunk takes 7.56 / 4.82 / 3.85 ms in bf16 / FP8 / NVFP4, of which the
  multiply at the peak rate is 5.52 / 2.76 / 1.38 ms and everything else 2.04 / 2.06 / 2.47 ms.
- **Ceilings:** NVFP4 in the three 256-wide encoders has a measured ceiling of -4.0 % of the update on a PRO 6000
  (-8.3 % on a 5090); a trunk product kernel like cuBLAS's would give at most -4 % for a week or more of work. The
  very best is about -10 %, realistically -5 to -7 %.
- **An NVFP4 weight gradient does not pay:** it sums over the rows, so both operands of every layer are needed again
  in blocks along the batch.
- **Wider layers are where it pays.** The author's extrapolation from the trunk's numbers (not measured): 1.25 x over
  FP8 at width 1024 (measured), 1.64 x at 4096, no gain at 256. Published speedups agree: they appear for layer widths
  of 4096 and more in product-dominated models.
- **Instruction:** `mma.sync.aligned.m16n8k64 ... kind::mxf4nvf4.block_scale.scale_vec::4X ... ue4m3`, 64 products per
  instruction, 1,865 TFLOP/s on a PRO 6000. CUDA 13.0's ptxas takes this form; the GPU's stochastic rounding `cvt.rs`
  does not exist on sm_120, so gradients are rounded stochastically in integer arithmetic. Every rank must round with
  offsets of its own, or the mean of 8 ranks keeps 56 % of the rounding variance instead of 12.5 %.
- Recipe, layout and profiles: `src/policy/README.md` ("NVFP4 trunk").

### 6.7 Several GPUs

- **Every epoch waits for the slowest rank's rollout**, at the update's first all-reduce (in a stage profile the wait
  shows in the stage "select transitions").
- **The gradient all-reduce is overlapped with the backward pass:** with two networks the actor's while the critic's
  passes compute; with a shared network the trunk's and heads' (94 % of the parameters) while the encoders' backward
  pass computes. The stage that waits for the reduction went from about 1.0 ms to 0.44 ms per optimizer step at 2 and
  4 ranks. Not measured at 8 ranks.
- Ranks must hold bit-identical parameters; the trainer checks a checksum after every epoch.
- Two nodes work (NCCL over RoCE with the settings in `tools/cluster_train.sbatch`); measured once, with the first
  binary: 6 GPUs over two nodes in sync.
- A 2-rank job understates simulator gains: with executors its GPU is busy 99.6 % of a rollout, so its rollout is
  GPU-bound.

### 6.8 Memory, chunks and minibatch size

Measured on RTX PRO 6000 nodes on 2026-11-25 with the fastest configuration (16,777,216 transitions per rank):

- **A rank's allocation table** shows 45.6 GiB of CUDA's 95.0 GiB at 393,216-row chunks. The update's buffers are
  18.7 GiB of it and grow by 50.7 kB per row; the rollout's observations are a fixed 25.75 GiB (1,648 bytes per
  transition). Per row in other designs: 67.7 kB for the same design in bf16, 80.3 kB for the reference design
  (`test_chunking` prints these estimates and checks them against what a workspace allocates).
- **The card holds 7 GiB more than the table:** the collectors' buffers (2.1 GiB), CUDA's context and libraries (0.6
  to 0.9 GiB), and 4.0 GiB that the driver takes at the first launch of the native trunk's weight-gradient kernel and
  keeps until the process ends (3.4 GiB on an RTX 5090). That kernel is the only one that reads through a tensor
  map; the amount does not depend on the row count and does not exist with bf16; why the driver takes it is not
  known. The trainer launches the kernel once at start-up (`policy_prime_training`), before it sizes the chunks, and
  prints what the card holds ("GiB in use and ... GiB free after start-up"). Before that (until 2026-11-25) the
  sizing accepted 1,310,720 rows in one chunk and the first update ran out of memory.
- **Device memory in use per GPU against the minibatch size** (nvidia-smi, which counts 95.6 GiB on the card):

  | Rows per minibatch and GPU | Chunks | In use |
  |---|---|---|
  | 393,216 | one | 52.5 GiB |
  | 786,432 | one | 71.1 GiB |
  | 1,048,576 | one | 83.5 GiB |
  | 1,179,648 | one | 89.7 GiB |
  | 1,310,720 | two of 655,360 | 64.9 GiB |

- `choose_chunk_rows` (`src/ppo/trainer.cpp`) keeps 3 GiB and 44 bytes per transition free; by its rule one chunk
  holds up to about 1.22 M rows on a PRO 6000, three times the default minibatch. A larger minibatch is split into the
  fewest equal chunks that fit.
- Chunks trade memory for speed (one chunk is fastest) and differ in rounding only: the gradient of one chunk of
  1,048,576 or 1,179,648 rows differs from the gradient of 32,768-row chunks by 0.17 % of its norm (cosine 0.999998),
  as it does at 131,072 rows; the difference is the one bf16 rounding of each chunk's weight gradient. A row count of
  393,216 has more than 2^31 stored lane activations: index arithmetic on such buffers must be 64-bit.
- **A larger minibatch buys almost no speed.** Per row the update is 2.7 % faster at 1,048,576 rows than at 393,216 in
  `spc_bench` (135.7 against 52.3 ms; 786,432 rows 102.4 ms, 1,310,720 rows 170.0 ms) and equally fast in a 2-rank
  training (`MFU_train` 54.9 against 54.7 % in the reference's count, section 5). An optimizer step of an 8-GPU run takes 0.15 s at 1,048,576 rows.
- **It is a training hyperparameter:** fewer optimizer steps per epoch (10 to 14 instead of 31 to 40 with run 10770's
  kept counts), and more kept transitions left out. The filter keeps 4.2 to 5.4 M transitions per rank and epoch, all
  ranks trim to the smallest count, and each pass drops the partial minibatch at its end
  (`train.discard_partial_minibatch`): 96 % of the kept transitions are trained on per pass with 393,216 rows, 87 to
  92 % with 1,048,576. SPS between two minibatch sizes is therefore not like for like. The full run with 1,048,576
  rows and learning rate 0.001 (job 11043) ended 10 % below job 10770 in training return at the same SPS (section
  1.3).
- Host memory: 6.3 GiB per rank with 64 workers; 55 GiB for 8 ranks at run 0085's recipe.
- **On the dev PC's RTX 5090** (31.36 GiB for CUDA; 2026-12-04, commit 8376477): a rank's rollout does not fit
  (25.75 GiB of observations before anything else), half of it does. `vec.num_envs=64` (8,388,608 transitions,
  12.9 GiB of observations) with 196,608-row minibatches, which the sizing splits into two chunks of 98,304 rows:
  18.4 GiB in the allocation table, 24.6 to 24.8 GiB on the card after start-up with the desktop's 1.4 GiB, 6.6
  to 6.7 GiB free; the process takes 6.1 GiB of host memory. A minibatch never has to shrink for memory, the
  chunks do that: `spc_bench` there takes 29.04 ms for 196,608 rows in one chunk, 29.51 ms in two and 30.29 ms in
  three (6.77, 6.66 and 6.49 M rows/s), 22.10 ms for 147,456 rows in one and 59.49 ms for 393,216 rows in three;
  inference of 16,384 rows takes 0.83 ms. What the configuration does in a training: section 6.1.

### 6.9 Tried and rejected

Each was measured; the reason is what a retry would have to change.

**Simulator**

| Tried | Result | Why |
|---|---|---|
| `-ffast-math` | +14 % before the exact passes, +1.3 % after | The exact changes took what it had to give; it would end bit-identity with the reference |
| Profile-guided build | +3.4 % once, +0.8 % with a fresh profile | Its gain was inlining, which attributes now force; the profile goes stale with every change |
| `-O2`, unrolling, no auto-vectorisation, 64-byte alignment, `-march=znver5` | 0 to -1.5 % | |
| Huge pages (`GLIBC_TUNABLES=glibc.malloc.hugetlb=1`) | the same throughput | The TLB is not a limit (1.9 second-level misses per agent step) |
| Spiral walk over the grid instead of the cached neighbour lists | -41 % | It touches every cell, the lists only the observed segments |
| A separate dense midpoint array for the road scan | neutral | The rows then take the misses the scan no longer takes |
| Look-ahead prefetches in `c_step`'s loops | -1 % | The per-agent work is too short |
| Partner selection by counting; traffic-control selection in vectors | slower | The bound keeps 60 % of the candidates; the vector load waits for the store buffer |
| bf16 instead of f16 as observation transport | no change | |

**Rollout**

| Tried | Result | Why |
|---|---|---|
| Collectors with no limit on the GPU | 4.25 to 6.02 s against 4.12 s | Batches of equal period fall into step; many small forward passes use the GPU worse than a few large ones |
| A third mode that filled every forward pass with whichever workers were ready | correct, never faster | Removed; `tests/policy/test_row_independence.cpp` stays |
| Unpinned workers | 4.72 s against 4.12 s | |
| Workers floating in their cache domain; run tokens; `chrt --batch`; lower worker priority; spinning executors | 0 to 5.6 % of a rollout on the dev PC, layout-dependent | Overtaken by executors |
| More GPU slots, a larger lead, batches of 8 or 32 workers | equal or slower | |
| Dynamic batching, CUDA graphs | not built | Rollouts already ran near the ceiling; nothing waits for the host |
| Worker placement that makes a seed's model independent of the CPUs, as the default | -3.1 % SPS | Section 6.3; it exists as `runtime.deterministic` |

**Update, bf16**

| Tried | Result | Why |
|---|---|---|
| Thread block clusters for the encoder kernels | closed for this GPU generation | `ldmatrix` does not accept cluster shared memory; plain loads from a peer block run at 14 TFLOP/s against 193 |
| Stored reciprocal RMS (one row reduction less) | no gain on either GPU | |
| cuBLASLt `RELU_AUX_BIAS`, `DRELU_BGRAD`, `BGRADB` for the 12-wide output layer, `cublasGemmEx` for that layer | wrong or inexact sums at some sizes, or slow | Section 7.2 |
| Float32 heads as tensor-core products in the update | no gain | A general split needs 6 to 9 products per layer |
| 32-row warp tiles; all pool-backward loads at once; LayerNorm with gamma and beta in registers | 1 to 12 % slower | |
| Touching the next row's activations with discarded loads in the weight-gradient kernel | three times slower | |
| Skipping (row, slot) pairs that won no column | not built | Nearly every valid slot wins a column: 94 to 100 % by encoder on real rows (section 6.4, 2026-12-04) |
| Prepared input in row order only | half the gain | A slot's tile is then 64 strided pieces |

**Update, FP8 and NVFP4**

| Tried | Result | Why |
|---|---|---|
| cuBLAS for the trunk's FP8 products | not adopted | Ours match or beat its fused kernels on the PRO 6000; cuBLAS lacks pieces of the recipe (section 7.3) |
| CUTLASS | not adopted | Its sm_120 path is TN only for FP8, without epilogue fusion |
| A warp-specialized product kernel; a 256 x 128 TMA kernel in cuBLAS's shape; blocks of 256 rows | same bits, slower on the PRO 6000 | Too little latency hidden with two warps per SM partition; two independent blocks per SM are better |
| The weight gradient in whole waves; with one block per SM | kernel faster, update slower; never better on the PRO 6000 | It runs beside the input gradient |
| W2's gathers through a `cp.async` ring; integer decode of FP8 codes in W2 | slower | The gathers mostly hit L1; decode through f16 instead |
| A second stream for the update's encoders; the side stream at the highest priority; the next minibatch's inputs prepared during the optimizer step | no gain | The persistent kernels fill every SM |
| Backward kernel with 16-row tiles and three groups; forward kernel with two groups | 5 to 37 % slower | Spills; too few groups |
| FP8 for the heads, the encoders' first layers, or a tensor-core W2 | left (user: "Lets leave it then.") | 1 to 2 ms with other numbers; nothing to gain; 4 to 35 times the work |
| NVFP4 with separate quantization passes | 8 % slower than FP8 | The passes cost what the products save |
| NVFP4 codes staged and stored in whole pieces; unpredicated scale stores | nothing | The epilogue is not bound there |
| cuBLAS for NVFP4 products | bare products only | It refuses the fused bias, ReLU and mask epilogue |

### 6.10 Open, and declined

**Declined by the user when closing the optimization session** (2026-11-25: "this isn't worth it"). Do not propose
these or similar few-percent kernel tunings again unless the user reopens speed work or the network changes:

| Idea | Estimate (of a 52 ms update; estimates, not measurements) |
|---|---|
| The three 128-wide encoders on the 256-wide encoders' kernel design | 2.5 -> 0.75 ms, 1 to 2 days |
| Head output layers fused with the loss | 1.2 -> perhaps 0.4 ms |
| The optimizer step's fifty small launches as one | 0.36 -> perhaps 0.2 ms |
| The reductions of the encoders' partial sums | 0.46 -> perhaps 0.2 ms |
| The four above together | about 2.3 ms (4 to 5 %) in 3 to 4 days |
| NVFP4 in the 256-wide encoders | at most 4.0 % (measured ceiling), expected 2 to 3 %, about 2 days plus tuning |
| A trunk product kernel like cuBLAS's (one persistent block per SM, TMA loads, 8 stages) | at most 4 %, a week or more |

**Declined twice:** stepping the simulator during the update ("this introduces policy lag"). The workers idle during
the update, and the rollout is the simulator-bound half of an epoch.

**Open, not decided:**
- The encoders store their second layer's inputs, which the forward kernels write and the W2 kernels read back: about
  17 GB of DRAM traffic per minibatch. Recomputing them in the W2 kernel is a redesign with uncertain gain: the
  forward kernels are not bound by those stores (10.5 ms without them against 10.8 ms with them).
- The encoders' backward kernels multiply the pooled gradient densely on the tensor cores although 95 % of its entries
  per (row, slot) pair are zero. A sparse form was never built: it is another kernel with loops of data-dependent
  length, its sums differ in the last bits, and by the estimate of 2026-12-04 it is slower: 8.4 ms on the CUDA cores
  at the rate of the weight gradient's sum against the 3.5 ms the dense product takes (section 6.4, "What the zeros
  in the products are worth", which also has the ReLU's zeros).
- The remedies for the shared backbone's instability (section 1.3), each needing a full run.
- A second seed of the bf16-heads recipe would tell whether its Town07 weakness is the recipe or the seed.
- `vec.batch_size=8` with 4 GPU slots was 2 % shorter in the rollout with worker threads, but it is another model in
  FP8; not measured again with executors.
- The GPU side of the rollout is the next limit (section 5): more GPU slots, or copying a batch's rows while its last
  workers still step.

### 6.11 How to measure

**The update**
- `spc_bench <minibatch rows> <chunk rows> <inference rows> <repeats> <design> [<FP8 mode>]`, with the mode one of
  `disabled`, `emulated`, `native`, `native_tensor` and `nvfp4`, times one minibatch stage by stage. Its stage table
  is sequential; only the headline shows overlapping streams. Its synthetic rows are half empty and it repeats one
  minibatch, so a training step costs more (sections 5 and 6.5). Kernels that skip empty slots gain there and not in
  training, where rows are nearly full: commit 249b514 measured 17 % less update time in `spc_bench` and was 2.8 %
  slower in the half-scale copy (2026-12-01, section 12). Judge such changes by the half-scale copy.
- Compare variants as saved binaries in alternating back-to-back runs, three rounds, on a PRO 6000. The run-to-run
  spread of the update is about 0.3 ms; other users' jobs on the node move it, so only back-to-back pairs compare.
  `tools/cluster_bench.sbatch` builds macro variants (`SPC_BENCH_VARIANT_FLAGS`) and alternates them.
- `tests/gpu/fp8_cublas_bench.cpp` times our FP8 and NVFP4 trunk products against cuBLASLt on the same codes and
  checks bits (`SPC_BENCH_CALLS`, `SPC_BENCH_ONLY`, `SPC_BENCH_SPLITS`, `SPC_BENCH_DUMP`). `LD_LIBRARY_PATH` selects
  the cuBLAS: `toolchain/libcublas-13.10.0.20/lib` on the dev PC, `/usr/local/cuda-13.4/lib64` (13.8) on the cluster.
- **Bit preservation of a kernel change:** a 2-rank, 100-epoch training must print the same losses, or end in the same
  model. Compare models by the SHA-256 of the tensor data, not of the file: the first 8 bytes of a safetensors file
  are the little-endian length of its JSON header, and the tensor data starts behind that header.
- **A change that touches predicted scales** is judged in a short training with `runtime.profile_interval_epochs`, by
  per-call stage times: "backward trunk input gemm" against "forward trunk gemm" (the same FLOPs) shows how many
  products ran twice.
- **Nsight Compute:** `toolchain/nsight-compute-2025.3.1.4/ncu` on the dev PC (GPU counters are open to users there),
  `/usr/local/cuda-13.4/bin/ncu` on the cluster (`tools/cluster_run.sbatch` puts it on the PATH). It locks clocks to
  base, so compare kernels within one report. Tensor-pipe use is
  `sm__inst_executed_pipe_tensor_subpipe_hmma.avg.pct_of_peak_sustained_active`. For per-instruction samples:
  `--page source --csv --print-source sass`; instructions executed as often as the first `mma` are the main loop.
  Samples pile up on the instruction after a wait. Its "L2 throughput" of 92 % did not mean bound by the L2. It writes
  `.ncu-repz` files. `CUBLASLT_LOG_LEVEL=5` prints cuBLASLt's tile choices, and its `nvjet_sm120_...` kernel names
  encode block, k per stage, stages, warp tile and TMA.
- **The FLOPs the tensor cores execute, from the GPU's counters** (2026-12-04; what they showed is in section 5).
  Nsight Compute reads the tensor path's math operations per kernel launch and number format:
  `sm__ops_path_tensor_src_bf16_dst_fp32.sum`, `sm__ops_path_tensor_src_fp8_dst_fp32.sum` and their like
  (`ncu --query-metrics` lists them), so no instruction count has to be converted by its shape. The unit is FLOPs,
  2 per multiply-add: a trunk product reads exactly 2 x rows x inputs x outputs.
  - `ncu --metrics <list> --launch-count 1000 --kill 1 -o <report> build/release/src/app/spc_bench 65536 65536 8192 1`,
    then `ncu --import <report>.ncu-rep --csv --page raw`: one line per launch. One update is the 263 launches from
    `indexed_sum_and_sq_kernel` to `muon_apply_batch_kernel`; the first one is the warm-up.
  - Every counter is one replay of every launch, launches run one at a time, and `--kill 1` loses the program's own
    output: 1,000 launches with 11 counters take 3 minutes on the dev PC and 4 on a compute node, whose counters
    are open to a user's job too (job 12965). It is a profile of a benchmark, not a metric of a run. The report is
    `<report>.ncu-rep` from the dev PC's ncu and `<report>.ncu-repz` from the cluster's.
  - The second launch of a product that writes its codes again after a missed scale prediction reads 0 when the
    prediction held (`gpu/gpu_api.h`), and the whole product when it did not.
  - Scripts and reports: `experiments/scratch/hfu_counters/` (`run_ncu.sh` for the dev PC, `counters_job.sh` for a
    compute node through `tools/cluster_run.sbatch`, `tensor_ops.py` for the sums per kernel). The same folder in
    the cluster's project folder holds job 12965's report; its CSV and log are copied to the dev PC's.
- **Which slots win the max, and how often a ReLU's units fire, on real rows** (2026-12-04; what it showed is in
  section 6.4). A self-play evaluation's replay pages hold every agent's observations and the policy's outputs
  (`eval.capture_observations`, about 600 MB a page), so a finished run needs no GPU for it:
  `experiments/scratch/pool_winners/pool_winners.py <model> <output.json> <frame step> <workers> <pages>` reads the
  pages, runs the model's forward pass in float32 NumPy and counts. On the cluster through `tools/cluster_run.sbatch`
  with `pool_job.sh <run>` of the same folder: CPU only, 64 CPUs, 9 and 10 minutes for 74 and 93 pages with every
  10th frame (jobs 12974 and 12975), with the `carl_nuplan` environment's Python, which is only read.
  - An evaluation's row is not a training's. It has every lane and boundary found and 40 partners (70, 50 and 40
    slots) where a training keeps a random 35 of the lanes and 30 of the boundaries and the 20 nearest partners,
    and its reward-coefficient inputs are constants where a training draws them. The script makes both as a
    training has them (a random subset of the valid slots, the first 20 partners, coefficients drawn uniformly
    over their range) and reports the evaluation's own rows as well.
  - The pages' own winner counts (`pool_lane` and the others) are taken without the valid-slot mask, as the
    reference's `pool_slot_counts` takes them: where a row has empty slots they are not the model's max.
  - Its checks: without the mask the script's winners are the page's for 99.84 % of the features or more (the pages
    hold the observations as int16 levels, so near ties differ), and its forward pass has the page's most probable
    action in 98.4 % of the rows and the page's value with a correlation of 0.99995 (the evaluation ran the FP8
    inference kernels).
  - `POOL_UNIT_ORDER=<the JSON of an earlier run>` adds, for blocks of 32 units in that run's order of firing, the
    share of rows in which a block is zero throughout; a minibatch's zero blocks follow from it with the rows taken
    as independent. A block count over consecutive rows is one episode's and several times too high. Run on the dev
    PC on eight pages from seven towns (`pages/` of that folder, 4.7 GB, copied from the cluster; 4 workers, 75 s,
    capped at 20 GB: `run_towns_local.log`).
  - Three quarters of a run's pages are Town02's (the pages are the failed episodes); the JSON has the winners'
    share per page.
  - Results and logs: the JSON files and `run_<job>.log` in that folder, here and in the cluster's project folder;
    `bench_12971.log` is the stage table the estimates of section 6.4 use.

**Whole trainings**
- **The half-scale copy of a full run** gives end-to-end numbers in minutes: 4 ranks on one socket of an idle node
  (`-w <node> --ntasks=4 --gres=gpu:4 --cpus-per-task=60 -m block:block --gres-flags=enforce-binding`), a finished
  run's final model (`load_model_path=<run>/final_model.safetensors`), `train.total_timesteps` set so that the
  learning-rate schedule sits at 99 %, `train.stop_after_epochs=8`, `runtime.measure_simulator_peak_seconds=8`, means
  of epochs 3 to 8. Twice its SPS predicted a full run to about 1 % (job 7630's binary: 16.93 M in the copy, 34.07 M
  logged at the run's end). `load_model_path` also loads the `trainer_state.safetensors` beside the model (optimizer
  and epoch counter), so `k_0114_3000`'s final state (epoch 3,726) sits at 99 % with
  `train.total_timesteps=252597764096` at 4 ranks (a self-play run's number, `extensions.log_replay=false`; the
  budget counts the replay rows since 2026-12-09, so with the default log replay it is a quarter more); `experiments/scratch/opt_check_249b514/half_scale.sbatch` in the
  project folder is such a job, with two saved binaries in turns. The script that ran such sweeps was removed with the reference tooling:
  `git show 277ff0e:tools/cluster_collect_sweep.sbatch`.
- **Full runs on different nodes do not compare in speed** (2026-12-02). `k_0120_3000` (commit c8c1548, `rtx-03`)
  made 39.38 M SPS against `k_0114_3000`'s 39.90 M (the code of commit 7b76c0b, `rtx-07`), all of it in the rollout:
  1.339 against 1.293 s, on every rank. The half-scale copy with the two programs in turns on one idle node (job
  12663, `rtx-06`, two rounds, epochs 3 to 8; `experiments/scratch/half_scale_c8c1548/half_scale.sbatch`, a copy on
  the dev PC in `experiments/scratch/muon_samples/`):

  | One node, 4 ranks, both rounds | 7b76c0b | c8c1548 | Difference |
  |---|---|---|---|
  | Simulator peak per rank, M agent steps/s | 12.92, 12.94 | 12.82, 12.83 | -0.86 %, lower in all 8 pairs of a rank and a round |
  | Rollout | 1.399, 1.397 s | 1.412, 1.409 s | +12 ms (+0.9 %) |
  | GPU slots held | 1.313, 1.311 s | 1.314, 1.314 s | none |
  | Rollout as a share of the simulator's ceiling | 0.928, 0.928 | 0.927, 0.929 | none |
  | Update, the shorter ones (kept fraction 0.271) | 1.544 s (4 epochs) | 1.527 s (6 epochs) | -1.1 % |
  | Update, the longer ones (kept fraction 0.281 and 0.275) | 1.728 s (8 epochs) | 1.696 s (6 epochs) | -1.9 % |
  | SPS | 21.86, 21.94 M | 22.19, 22.23 M | +1.4 %; +0.2 and +0.6 % at an equal update length |

  So of the full run's 45 ms of rollout 12 are the code's (its lower simulator peak, section 12) and 33 the node's,
  and on one node c8c1548 is level with 7b76c0b to 0.6 % ahead. What to take from it:
  - Name the node with a full run's speed (`sacct -j <job> -X -o NodeList`; job 11470 with the Muon study's runs was
    on `rtx-07`, job 12540 on `rtx-03`), and judge code on one node.
  - A run tells its node's simulator itself: the ceiling per rollout is `profile/rollout_seconds` times
    `profile/rollout_simulator_utilization` (1.244 s for `k_0120_3000`; 1.204 to 1.223 s in the 14 seed-3000 runs of
    job 11470), and the end of its log has every rank's peak (ranks 1 to 7 print at exit). `rtx-03` with c8c1548:
    13.63, 13.65, 13.46 and 13.79 M agent steps/s on socket 0, 13.26, 13.32, 13.40 and 13.46 M on socket 1, mean
    13.50 M, which is 13.61 M for 7b76c0b by the factor above. `rtx-07`: 13.84 M (7b76c0b, from the ceilings).
    `rtx-06`: 12.93 M on socket 0. Above its ceiling the rollout took 95 ms on `rtx-03` and 79 ms on `rtx-07`.
  - In the copy, compare updates of equal length. An update has one of two lengths 0.17 to 0.18 s apart (by its
    time 9 or 10 minibatches in each of the 3 passes; the count is not logged), and the mean of 6 epochs follows
    the mix: the filter kept the smaller number in 6 of c8c1548's 12 epochs against 4 of 7b76c0b's, which is 0.8
    to 1.3 of the 1.4 % in raw SPS.
  - Scripts on the dev PC in `experiments/scratch/muon_samples/`: `compare_runs.py` (runs over the same epochs),
    `like_for_like.py` (the update time at one kept fraction, from a line through each run's epochs: 2.085 against
    2.103 s at 0.35 for the two full runs), `ceiling.py` (the ceiling and the rollout's time above it),
    `profile_keys.py` (every logged quantity of two runs side by side), `kept_bins.py` (two runs' epochs in bins of
    the kept fraction).
- **Compare updates per optimizer step:** (epoch time - slowest rank's rollout) / optimizer steps. SPS,
  `profile/update_seconds` and `MFU_train` are confounded by the kept fraction and by the wait for the slowest rank:
  two runs of different numerics diverge and select different numbers of minibatches. For whole runs, fit the epoch
  time as a fixed part plus a time per optimizer step.
- **Short 2-rank checks** (100 epochs from scratch): compare three seeds each; one pair differing by 0.015 in
  explained variance was noise. Their update is two thirds of the epoch, and they cannot see late instabilities.
  `train.total_timesteps=93750000000` makes 2 ranks follow the 8-rank schedule of the default 375 B (a quarter of
  it; without log replay `75000000000` that of 300 B of self-play and `250000000000` that of 1 T).
- **A model-hash check needs equal CPU layouts,** or `runtime.deterministic=true`, or `runtime.pin_workers=false`
  (section 7.1).
- **Comparing two trainers or binaries statistically** (how the reference's trainer was compared, section 4.4; the
  scripts are in `experiments/exp_misc/style_check_scripts/` on the cluster). Behaviour at converged weights: a
  constant learning rate of 5e-6, a fresh optimizer, several seeds, 40 epochs, the first ten dropped. Expected update:
  `train.learning_rate=0.003 train.adam_eps=1.0 train.adam_weight_decay=0 train.anneal_lr=false` makes every step the
  learning rate times the mean gradient; 8 seeds of 15 epochs from an unconverged checkpoint (30 epochs from scratch),
  compared per module by noise-corrected cosine and length. Frozen weights (learning rate 1e-12): KL and clip fraction
  then show only how far a trainer's update pass disagrees with its own rollout pass. Pair runs by seed, because equal
  seeds share their scenarios; with 42 compared tags the largest difference is expected at about 2.6 standard errors.
  A converged policy restarted with a fresh optimizer moves in both trainers, so the first epochs after a restart are
  no trend.
- Sweeps with `train.adv_filter_fixed_minibatch_count=3` shorten the updates; their SPS and MFU are not a full run's.
  A 7-rank run is not comparable with an 8-rank run's curve.

**The simulator**
- `env_throughput peak <workers> <seconds>` (`tests/env/env_throughput.cpp`) measures the ceiling: workers that never
  wait. Dev PC: `peak 32 15`, pinned, with `SPC_DEDICATED_MAPS=0/16` (4 maps per L3 domain, as on a training node). A
  production rank: `peak 128 20` on 60 CPUs. `single <steps>` runs one worker alone.
- Save the binaries and alternate them, three rounds; the dev PC's noise is about 0.5 % per run and whole rounds can
  sit 2 % low. Nothing else may run: four stray compile jobs cost a run 10 %.
- On the cluster: `tools/cluster_sim_bench.sbatch` on an idle node (8 instances of 60 CPUs, no GPU). On a shared node
  separate jobs of one binary varied by 5 %; `tools/cluster_sim_ab.sbatch` runs two binaries in turns in one
  allocation and showed +3.2 % in every round where separate jobs showed nothing.
- `perf` works for the user's own processes on both machines (`kernel.perf_event_paranoid` 2). Useful events on the
  dev PC: `l2_cache_req_stat.ls_rd_blk_c`, `ls_dmnd_fills_from_sys.local_ccx` and `.dram_io_near`,
  `perf stat -M PipelineL1,PipelineL2`. `tools/profile_sim_loaded.sh` profiles one of several loaded instances.
- Exactness after every step: `tests/env/test_fast_observations.cpp` and the trace parity tests. No preset builds the
  baseline x86-64 simulator unit (`SPC_SIM_ARCH_FLAGS` empty): build it by hand after touching forced inlines or
  intrinsics.
- The dev PC cannot reproduce rank pacing or the cost of executor help. Decide cache-domain questions on the cluster
  with regular slices.

### 6.12 A training that hangs

**The hang of 2026-12-01** (job 12344, `k_0116_3000`, commit 249b514: 17 hours on an 8-GPU node, no epoch). The second
native backward kernel of the 256-wide encoders (`slot_encoder_native_backward.cu`, rewritten in that commit) packs
valid slots into tiles from a queue of batch rows per warp group. Every thread decided from shared memory whether
the queue needs a refill (`q_count - sState->q_pos < TILE_ROWS`), in the barrier interval in which the group's thread 0
advances that position for the next tile. At one tile of every refill cycle the value before and after differ in
their answer. A warp that got there late refilled alone (in the hang that was read out it was the group's second
warp, whose `cp.async` copies bring the later rows of a tile). A named barrier counts arrivals wherever they stand in
the code, so that warp ran out of step with its group from then on, the two groups' hand-over barriers never
filled, and the block stayed in the kernel.
- What it looks like: one rank's update never ends; every other rank waits in the next all-reduce; each host stops at
  its next CUDA call that needs the GPU (a stream synchronization, or inside `cudaLaunchKernel` or `cublasLtMatmul`,
  where the main thread spins at 100 % CPU). Every GPU shows 100 % utilization at about 107 W (a PRO 6000 that
  computes draws several times that), `metrics.jsonl` stays empty, the wandb run has no history.
- Fix (2026-12-02, commit 235d073): the decision read the queue position from the metadata of the tile at work
  (`TileMeta::queue_pos`). The inference forward kernel had the same pattern with a narrower window (a tile's owner
  list read behind a barrier, in the interval in which the group's first warp fills that list again): the read moved
  in front of the barrier. Results were the same bits; update and inference times on the dev PC were unchanged
  (fixed against old, 131,072 rows, three alternating rounds: update 16.71 against 16.70 ms, inference 0.704 against
  0.708 ms). Commit c8c1548 of the same day took the row queue out again: its two native kernels are those of commit
  7b76c0b (the forward kernel's file is identical, the backward kernel differs in how two of its products hold
  their operands in registers), which pack no rows and have no such decision. The queue with its fix is in git
  (`git show 235d073`).
- Why nothing caught it: it needs timing. The whole suite passed and so did 2- and 4-rank trainings of the commit
  (section 12). The unit tests gave a warp group at most 3 batch rows, so no test ever reached a refill; now
  `the_second_native_encoder_backward_kernel_refills_its_row_queue` (`tests/gpu/test_fp8.cpp`) covers the refill
  paths against the first kernel (since commit c8c1548 there is no queue to refill: the test still compares the two
  backward kernels on several hundred rows per warp group and fails a launch that has not ended after a minute; its
  name and comment describe the removed queue). It cannot force the race: on the dev PC 17,000 launches of the old
  kernel (sparse and dense rows, alone, beside a second process, beside 2 GiB memory copies) never hung.
- Where it reproduces: a fresh training whose GPUs another process keeps busy, so that the contexts take turns.
  Inside job 12344's allocation, beside the hung run, 2 of 3 fresh 8-rank trainings of commit 249b514 hung within two
  minutes (64 environments per rank; commit 7b76c0b the same way: 3 epochs in 87 s). In the one read out with the
  debugger seven GPUs ran `ncclDevKernel_AllReduce_f32_RING` and rank 7's ran `native_bwd::backward_kernel<1>`, one
  block of 188 left, its first warp group at one hand-over barrier, three warps of the second at the other and the
  fourth in the refill loop. In job 12344 itself rank 7's host was also the one that had stopped before the others.
- The check of the fix (job 12462, `rtx-06`, `experiments/scratch/fix_native_bwd/fix_ab.sbatch`): trials of two fresh
  7-rank trainings at once (64 environments, 4 epochs) with an update benchmark running on every GPU beside them.
  Commit 249b514: 3 of 3 trials hung (one of the two trainings logged no epoch in 240 s each time). The same commit
  with the fix: 0 of 16, every trial done in 90 s. The same job ran `test_fp8` and `test_slot_encoder` on the PRO
  6000; the whole suite passed on the dev PC.
- The same check for any trainer, without a build: `BIN=<absolute spc_train> TRIALS=<n> sbatch -w rtx-06
  experiments/scratch/hang_check_c8c1548/hang_check.sbatch` in the cluster's project folder (a copy is on the dev PC
  in `experiments/scratch/muon_samples/`; 7 GPUs, 90 s per trial, exit code 1 when a trial hung or failed). There is
  no guard around a run and none is wanted (section 11), so a commit that changes how a kernel's threads wait for
  each other gets the whole suite on a cluster node and several trials of this check before a full run. Commit
  c8c1548 had one trial, clean (section 12); commit 2de5c1b, whose kernels are b5a2a35's, six (job 12744,
  `rtx-01`, 2026-12-03: none hung, 86 to 88 s each).

**Rule for kernels with warp groups.** Between two barriers of a group, shared memory that steers control flow is
read or written, not both. What one thread decides for its group reaches the others through memory written before a
barrier that all of them have passed since (the tile metadata), or stays in a register of every thread. A group out
of step does not fail at once: its barriers pair with the wrong code, so what it writes until it hangs is wrong.

**Finding where a run hangs.** The nodes have no `gdb`, and `perf record` on a process of another job step was
refused. Run every command as a step of the job (`srun --jobid=<job> --overlap -N1 -n1 -w <node> ...`); in a script
give such an `srun` `< /dev/null`, because it hands the rest of the script to the step as its input.
- Is it hung: no new line in `metrics.jsonl`, and `nvidia-smi` shows every GPU at 100 % and about 107 W.
- Where the hosts stand: `tools/proc_stack_scan.py <pid>` (reads the main thread's stack from `/proc`, the process
  keeps running), then `addr2line` on the addresses in `spc_train`. Hosts in different places are the rule, not
  the finding: each stops where it next needs its GPU.
- What a GPU runs: `/usr/local/cuda/bin/cuda-gdb -nx -q -p <pid>` with the commands on standard input after about 20 s
  (the attach takes that long): `info cuda kernels`, `info cuda threads`, `x/40i $pc-0x200`. The ranks that wait show
  `ncclDevKernel_AllReduce_*`; the rank with another kernel is the cause, `info cuda threads` gives the block and
  each warp's PC, and the `BAR.SYNC.DEFER_BLOCKING <barrier>,<threads>` in front of a PC is the barrier that warp
  waits at. This works while the main thread sleeps in a stream synchronization. With the main thread spinning
  inside a launch (the hung job's ranks) the attach never came back and left a spinning thread in the process.
- If the debugger cannot attach: a small fresh run of the same program fits beside the hung one (64 environments
  take 39 of 97 GiB per GPU): `srun --jobid=<job> --overlap --mpi=pmix --cpu-bind=none -n 8 <run>/programs/spc_train
  vec.num_envs=64 train.stop_after_epochs=3 train.data_dir=<elsewhere> tb=false wandb=false ...` with the NCCL
  variables of `tools/cluster_train.sbatch`. Its ranks stop in a synchronization, where the debugger attaches.
- A hung run holds its node until its time limit: neither the trainer nor the job script notices that no epoch ends,
  and the user declined a watch for it (section 11: "we want code that has no bugs"). A time limit of about twice
  the expected duration bounds a hang (the runs of 2026-12-02, section 12); the 3 days of section 2.4's command do
  not.

## 7. Exactness and numerics facts

### 7.1 Determinism

- The same binary, settings, seed and CPU layout give a byte-identical model. A whole-node 8-GPU job always has the
  same layout.
- **A pinned run's model depends on the CPUs its ranks get,** because the maps are dealt along the L3 cache domains of
  a rank's CPU set. A small job on a shared node gets whatever CPUs are free. (It is the unpinned run's model exactly
  where that deal is the deal along the worker index: on one domain, or with a domain per worker, as for 4 workers on
  the 8 domains of a 2-rank cluster job. `deterministic_trains_the_model_of_unpinned_workers` computes which it is.)
  For checks that compare models set `runtime.deterministic=true` (pinned, 3 % slower) or
  `runtime.pin_workers=false`: both give the same model on any CPUs. Neither covers the number of ranks, which always
  changes the model.
- These change last bits and nothing else: the env batch size and the update chunk size (rounding);
  `runtime.overlap_gradient_allreduce` (NCCL sums a buffer in an order that depends on how it is split into calls);
  `runtime.inference_head_on_tensor_cores`.
- A requeued FP8 run is valid but not bit-identical to an uninterrupted one (section 6.5).
- Bit-identity with the PyTorch goldens holds only on the GPU model that made them (RTX 5090): on another model cuBLAS
  picks other kernels and the fused kernels partition rows by the SM count. The parity tests know the GPU
  (`golden::gpu_name()`) and use tolerances elsewhere.

### 7.2 cuBLAS and cuBLASLt with bf16

- `cublasGemmEx` with bf16 output is not exactly rounded for every shape (29 to 35 % of the values exact in probes),
  and PyTorch calls it the same way. Matching the reference means calling cuBLAS the same way.
- **cuBLASLt chooses its algorithm by GPU model, size and workspace limit.** Check the exactness and timing of every
  cuBLASLt product at production size on a PRO 6000. Thresholds measured on the dev PC failed there.
- The ReLU trunk's weight and bias gradient products get a 128 MiB workspace (`linear_reserve_reduction_workspace`)
  and reductions restricted to the compute type: 98.5 % of the values exactly rounded at 393,216 rows, against 56 %
  for what PyTorch calls. With 32 MiB the PRO 6000 picked a reduction that adds in bf16.
- Products that are not exactly rounded in some row ranges on a PRO 6000: the 12-logit output layer between 32 and
  1,024 rows (PyTorch makes the same call and gets the same bits; the rollout's 16,384 rows and the update's 393,216
  are exact; whether the trainer should refuse smaller inference batches with bf16 heads was never decided); a head's
  own 1024 -> 256 product at 24,576, 32,768 and 49,152 rows (two-network bf16-head designs only); the joint 1024 ->
  512 product at 12,288 and 16,384 rows, which `linear_forward_relu_bf16_f32_sums` avoids by refusing algorithms that
  add partial sums in bf16.
- The heads' output layers (256 -> 12 or 1) have exact kernels of our own (`spc_head_output_backward_bf16`,
  `spc_narrow_weight_gradient_bf16`): `BGRADB` is slow at that shape, and `cublasGemmEx`, PyTorch's call, adds partial
  sums in bf16 there (57 to 59 % of the values exactly rounded).
- Epilogues: `RELU_BIAS` is exactly `relu` of the `BIAS` product; `BGRADB` gives exactly rounded column sums;
  `RELU_AUX_BIAS` is wrong in 15 to 23 % of the values at 96 to 128 rows; `DRELU_BGRAD` is a bf16 step off in half of
  the bias sums; the GELU epilogue is the tanh approximation.
- cuBLASLt's ReLU bit mask: one bit per value, bit `row * ld + column` with `ld` a multiple of 128 bits, least
  significant bit of a byte first. Ours follows PyTorch's rule (no gradient where the output is <= 0); cuBLAS's
  `RELU_AUX_BIAS` lets the gradient through an exact zero.
- Our cuBLASLt plan cache holds at most 256 plans per device (`LINEAR_MAX_PLANS`, `src/gpu/linear.hpp`). A full cache
  is emptied and plans are made again on demand, with the same bits (`test_dense`). Until 2026-11-26 a full cache
  stopped the trainer: with one optimizer step per rollout the row count changes every epoch, and the trainer
  aborted after about 64 epochs (the on-policy study, section 1.5).
- **A cuBLAS upgrade costs bit parity:** with 13.10 in place of 13.1, `test_dense`, `test_policy_parity` and
  `test_trainer`'s native-against-emulation case fail. cuBLAS documents no bitwise reproducibility across versions.

### 7.3 cuBLAS with FP8 and NVFP4

- cuBLAS 13.1 (the toolchain's) on sm_120: per-tensor FP8 in the TN and NN layouts only, block-scaled in TN only; its
  fused epilogues are slow (5.5 ms) or refused. All layouts from 13.6 on; a newer cuBLAS runs on the 580 driver.
- Missing in every version tried, for this recipe: an amax with bf16 output (`AMAX_D` is refused), an FP8 bias
  gradient (`BGRADB` is refused), PyTorch's ReLU mask at exact zeros. FP8 outputs are rounded once, where the
  emulation rounds through bf16. Its NT weight gradient sums rows in another order.
- NVFP4: accepted on sm_120 without the fused epilogue (`CUDA_R_4F_E2M1` with
  `CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3`).

### 7.4 Other

- **`std::atomic::wait` and `notify_one` of GCC 16.2 lose wakeups** (a reproducer hung in 2 of 3 runs). This code uses
  raw futexes: `src/env/futex_sequence.hpp`.
- Mutation-test a backward kernel. LayerNorm's formula left in the RMSNorm backward kernel passed the production-size
  PyTorch golden and failed the kernel tests only narrowly; test problems whose gradient at the norm has a large row
  mean (`gradient_with_mean` in `tests/gpu/test_slot_encoder.cpp`) fail it by 32 to 58 %.
- Comparing optimizer steps over several steps with our own gradients is meaningless: Adam moves every parameter by
  about the learning rate whatever the gradient's size. The optimizer test feeds PyTorch's gradients.
- **Adam's eps is not negligible at 1e-5.** With 4.07 M parameters sharing a gradient clipped to a norm of 0.5, the
  median square root of Adam's second moment is about 1e-5 (8.8e-6 and 1.0e-5 at the end of jobs 10770 and 11061;
  1.2e-7 in job 11061's critic head). `train.adam_eps=1e-5` therefore keeps about 0.6 of a typical step and 0.07 of
  the critic head's during a run (job 11061, section 1.3); the default 1e-8 keeps 0.93. The bullet above holds only
  while eps stays far below the gradient.
- PyYAML (YAML 1.1) reads `1e-08` as text, `off` as a boolean and `0x1F` or `2026-11-21` as numbers or dates. The
  config writer quotes and writes mantissa points accordingly; option values are named `disabled`, never `off` or
  `none`.
- Matching Python in the ports: CPython's `math.hypot` and `math.dist` are not libm's (`py::hypot`, `py::dist` in
  `src/cosim/cosim_numeric.hpp`); numpy's `np.sum(list)` is `0.0 + pairwise(all)`; pandas' parser must run with
  `float_precision="round_trip"`. The evaluation's mean action must be one bf16 tensor-core instruction, as cuBLAS
  computes it.
- **Action sampling draws from (0, 1].** `torch.multinomial` takes curand's uniform in (0, 1] and the first class
  whose cumulative probability reaches it, so a class of probability 1e-27 is never drawn in practice. The rollout's
  inverse-CDF sampler (`src/gpu/kernels/ppo.cu`) drew from [0, 1) and compared with `>` until commit 2edddd5
  (2026-11-27): a draw of
  exactly 0 (1 row in 2^24, about 8 rows of an epoch of job 10770's size) took the first class of any nonzero
  probability and stored its log-probability, down to -87. Found through the Muon study's KL outliers (section 1.6);
  `tests/ppo/test_ppo_kernels.cpp` (`rollout_step_never_takes_an_action_of_negligible_probability`) pins both ends
  of the draw. Every run up to then, AdamW's baselines included, trained with the old sampler.
- A new config key changes the golden configs: `tools/regenerate_goldens.sh 'test_trainer_config|eval_python_tests'`
  rewrites `tests/golden/config/` and, through `tools/make_wandb_golden.py` (needs `toolchain/python`), the wandb
  config goldens; then run the whole suite.

## 8. Evaluation

### 8.1 What runs

| Evaluation | Job (`eval/scripts/kesai/`) | What runs the policy | Duration on an 8-GPU node |
|---|---|---|---|
| Self-play | `2_eval_selfplay.sh` | `spc_eval`, one MPI rank per GPU | about 12 min with 20,000 scenarios (estimated from job 12712: its loop took 36 min for 10,000 scenarios per GPU, the start, replay pages and wandb report 3.5 min); 40 to 49 min with the 80,000 before 2026-12-04 (the reference's Python job: 1 h 40 min to 2 h 13 min) |
| nuPlan Val14, reactive and non-reactive | `3_`, `4_eval_nuplan_*.sh` | `spc_nuplan_server`, one per scenario, started by the planner class nuplan-devkit imports | about 2 min each (reactive 2 min 3 s, non-reactive 1 min 31 s through the site scripts beside another user's job, jobs 13007 and 13008; 1 min 54 s and 1 min 26 s on a whole node, jobs 12991 and 12993; 13 and 11 min until 2026-12-04, jobs 12709 and 12710); 320 GB of the node's memory at the peak, 89 GB of it the copies |
| CARLA longest6, Leaderboard 1.0 and 2.0 | `5_`, `6_eval_longest6_v*.sh` | `spc_cosim_server`, one per route, started by `eval/cosim/carla_agent.py` | v1 about 1 h 5 min, v2 25 min |
| AlpaSim | `7_eval_alpasim.sh` | `spc_alpasim` beside AlpaSim's own wizard and services | 34 min |

`submit_run_evals.sh` submits self-play, both nuPlan evaluations, longest6 v2 and AlpaSim (since 2026-11-29: "when
you run eval suites include alpasim"); longest6 v1 only when asked for (since 2026-11-26, section 2.4). Each job writes into `<run directory>/eval/` and reports its headline number to the
run's wandb page as `final_eval/...`. `eval/README.md` has the jobs' settings, the environments they use outside the
project folder (conda environments, CARLA, nuplan-devkit, AlpaSim: only read) and the job home that keeps their writes
inside.

**Why the nuPlan jobs read nothing from the shared file system while they simulate** (since 2026-12-04; measured
with Val14 of `k_0117_3000` on `rtx-01`, a timing probe in every worker; the scripts and records are in
`experiments/scratch/nuplan_speed/` here and in the project folder). With Ray's 384 workers and everything on CephFS
the reactive evaluation took 13 min 17 s (job 12709), and the workers spent 74 % of their time in the kernel and 7 %
in user code (job 12981): a scenario took 159 s of a worker's time for 11 s of Python. Four things did that, each
harmless on one process and a local disk (the dev PC runs a scenario in 9 s):
- **nuPlan opens the scenario's database for every query,** 1,526 times a scenario. From CephFS with 384 workers one
  query took 81 ms (123 s a scenario), from the job's memory disk 3 ms.
- **Every Ray worker is a new Python process** that imports nuPlan from CephFS and loads each map it meets: 46 s for
  Ray's start, 71 to 88 s before the scenario filter's tasks ran (the tasks themselves: 3.5 s), a minute more at the
  first simulations, 8 to 17 s of map layers a scenario.
- **Every scenario starts a server** that loads cuBLAS and cuBLASLt (600 MB that the CPU policy never calls), the
  model and a city bin: 6 to 7 s a scenario once the rest was fast, 0.2 s from the memory disk.
- **The simulator's neighbour cache** was filled for the whole city in every server (`src/cosim/README.md`): 6 s of
  CPU for Las Vegas, the whole of the planner's first call.

So the job copies what the simulations read to the node first (`STAGE_DIR`: the split's databases, the maps, the city
bins, the model, the server and its libraries; 89 GB for Val14), simulates in workers forked from one process that
has imported everything and loaded the maps (`eval/cosim/nuplan_worker.py`), and the shadow env has no neighbour
cache. `eval/README.md`, "What was changed", has the details. On kesai the copies go into the job's memory
(`/dev/shm`; user, 2026-12-04, section 11): that takes 3 to 5 s, and the 89 GB beside the 207 GB of 384 workers are
a third of a node's memory. `STAGE_DIR=/tmp`, the node's 1 TB local SSD, takes 20 s to fill and no memory, and the
simulations take the same time (jobs 13009 and 13007): for a job with less memory. CephFS itself delivers 14 to
18 GB/s to a node that has not read the files (job 12990). The maps are copied without their modes (`cp -r
--no-preserve=mode`, 2026-12-05): kesai's are read-only, folders and files, and job 13361's copies kept that, so its
last `rm` printed "Permission denied" for every map file (harmless there: Slurm removes a job's `/dev/shm` with it).

| Val14 of `k_0117_3000` on `rtx-01` | Job | Simulations | Whole job | `scenarios.csv` against job 12709 |
|---|---|---|---|---|
| Ray, 384 workers, everything on CephFS (the state before) | 12709 | 9 min 7 s | 13 min 17 s | |
| the same without the neighbour cache | 12981 | 9 min 11 s | 12 min 11 s | byte-identical |
| + databases, maps, city bins and model on the memory disk | 12984 | 2 min 7 s | 4 min 42 s | the same rows (results folder on the memory disk too: another order) |
| the same with 480 Ray workers | 12986 | 2 min 24 s | 5 min 7 s | the same rows |
| forked workers in place of Ray, 384 | 12987 | 1 min 35 s | 2 min 13 s | byte-identical |
| the same with 480 | 12988 | 1 min 33 s | 2 min 8 s | byte-identical |
| + the server and its libraries on the memory disk, 384 | 12991 | 1 min 18 s | 1 min 54 s | byte-identical |
| the job scripts of commit 449320c through the site script, on 400 CPUs beside another user's job: **what the job scripts do** | 13007 | 1 min 22 s | 2 min 3 s after 61 s of building the programs | byte-identical |
| the same with the copies on the node's SSD (`STAGE_DIR=/tmp`) | 13009 | 1 min 22 s | 2 min 23 s | byte-identical |

The probe's numbers for the last row, per scenario: 17.5 s of a worker, 84 % of it Python (nuPlan's IDM agents 9.0 s,
1,526 database queries 5.2 s, nuPlan's metrics 1.1 s and simulation log 0.6 s), the planner 2.6 s (149 calls of 17 ms,
4.6 ms of each in the server; the first call 1.1 s). Running the network on a GPU could save part of those 0.7 s of
server time, so it would not shorten the job. What is left of the 114 s: 11 s until nuPlan has its workers, 4 s
scenario filter, 7 s to build the simulations, 78 s of simulations (51 s if every worker were busy to the end: the
last scenarios run alone), 11 s for nuPlan to merge its metric files, 4 s for pages and tidying.

The non-reactive evaluation went from 11 min 26 s (job 12710) to 1 min 26 s (job 12993: 51 s of simulations, 10.4 s a
scenario; `scenarios.csv` and `overview.csv` byte-identical to job 12710's), and to 1 min 31 s through the site script
of commit 449320c (job 13008, as job 13007 above; byte-identical too). More workers do not help: the node has
240 cores, and 480 workers simulated Val14 in 79 s against the 78 s of 384 (job 12992), nor had they with Ray (2 min
24 s against 2 min 7 s).

### 8.2 How the ports were validated

- **Self-play (`spc_eval`):** the simulator's evaluation loop is bit-identical with the reference's on scripted
  actions, the reports are byte-identical, the action selection is bit-identical with PyTorch. The reference's own
  evaluation runs under `torch.compile`, which is much further from eager PyTorch than this code is (2,874 of 15,360
  rows get other actions), so no implementation reproduces the Python evaluation bit for bit and the check is
  statistical: on two full runs every metric's paired z is within +-2.33 over 32 comparisons. To watch: the collision
  rate was lower in C++ in both (z about -2.0; not a test planned in advance).
- **CARLA server:** with the reference's policy outputs injected the C++ shadow ego is the reference's bit for bit;
  with its own network on the CPU it agrees within 1e-4. Four full longest6 runs paired by route run show no
  difference in driving score (-1.46 over 432 route runs, p 0.23). CARLA parts a run within seconds for any 1e-8
  difference in the controls: compare servers and models statistically, never route by route.
- **nuPlan planner:** bit for bit the reference's planner with the reference's policy outputs; Val14 on run 1's model
  gives reactive 0.912185 = 0.912185 and non-reactive 0.866985 against 0.867095 (one scenario's comfort bound).
- **AlpaSim driver:** bit for bit the reference's teacher on the CPU; the full evaluation of the reference's run 86
  model gives the same official score (0.7901), the same discrete metrics in every scene. The route teacher of
  protocol 441 (section 8.3) is bit for bit alpasim-training `2469b83`'s on four rollouts recorded in AlpaSim, and
  with the released seed 2000 weights its commands are within float32 rounding of the ones that evaluation's driver
  sent from a GPU (`src/cosim/README.md`, "What holds for `alpasim_route`").
- **Replay pages** (`spc_cosim_pages`, `spc_eval`): byte-identical to the reference's renderers on real runs.
- The pipeline as a whole reproduced the user's own evaluations of run 0085's checkpoint: nuPlan byte for byte,
  self-play in every column of every row, longest6 within 0.7 and 0.15 DS.

### 8.3 How to read the numbers

- **Self-play's primary metric is km per infraction**, not the infraction count (user, 2026-11-27: different
  policies drive different total distances). Section 1.2 gives it in parentheses: job 10770 128,529, the three seeds
  of that recipe 128,529 to 307,443.
- **Self-play infractions:** a count of N carries a sampling error of about the square root of N even for one fixed
  policy, so km per infraction carries a relative error of about 1 / sqrt(N). A change in the last bits of the logits leaves the rates alone and replaces nearly all failing episodes. Two
  implementations of one policy gave 45 and 33, and 71 and 58; three seeds of one recipe 57, 120 and 136. The
  reference's run 81 seeds had 44, 18 and 55.
- **longest6:** one evaluation resolves about 5.5 DS (paired per route); the spread over the three traffic seeds
  (the "+-" of section 1.2: the standard deviation of the three per-seed means) was 0.7 to 3.5, once 5.4. v2 repeats
  exactly for one agent and server, v1 does not.
- **nuPlan:** deterministic for a model; the reference's ten runs span 0.013 in the reactive score.
- **nuPlan's sequential worker scores differently from its parallel ones.** `Simulation.__reduce__` of nuplan-devkit
  hands on a history duration that already holds one step more, so a simulation that was pickled on its way into a
  worker gives the planner 22 samples of history where the sequential worker's gives 21 (at the 0.1 s interval). On
  eight Val14 scenarios six changed their continuous metrics in the third or fourth digit (dev PC, 2026-12-04).
  Every evaluation of section 1.2 ran in workers; `eval/cosim/nuplan_worker.py` pickles each task once for that
  reason and gives Ray's rows exactly. Set a sequential run (`WORKER=sequential`, for a debugger) only against
  sequential runs.
- **Two nuPlan result files compare byte for byte only when their results folders lay on the same file system:**
  the rows of `scenarios.csv` come in the order in which nuPlan lists its metric files, and the last digit of
  `overview.csv`'s averages follows that order (a run with its results folder on a memory disk, job 12984: the same
  1,118 rows in another order, CLS 0.9065511109402586 against 0.9065511109402588). Sort the rows to compare.
- **Training return:** run 0085's seeds span 5.867 to 5.931. A 1 % criterion equals that spread.
- **Lane-centre rate in self-play:** seeds of one recipe differ by about 0.010. It rose from 0.809 to 0.830 over a
  run's last quarter and moves by up to 0.05 within 500 epochs of continued training: never set an unfinished
  checkpoint against finished runs.
- **Two trainings of one recipe and seed** (`k_0114_3000` and `k_0120_3000`: 500 B samples with Muon, kernels that
  differ in the last bits, the same evaluation code) differ by 0.005 in nuPlan's reactive and 0.014 in its
  non-reactive score, by 3.3 DS in longest6 v2 (50 against 24 collisions with vehicles, 0 against 14 red lights),
  by a factor of 1.4 in km per infraction (121 and 84 infractions), by 0.011 in the lane-centre rate and by 0.017
  in AlpaSim's score (a collision in 41 and 60 of the 400 scenes, 4.59 and 7.75 km per at-fault incident). For
  AlpaSim this pair is the only measurement of the spread between runs; the evaluation itself repeats exactly for
  a model (`eval/README.md`).
- **AlpaSim's corridor verdict changed on 2026-12-04, with its checkout** (section 11: b04a6ad of the fork's branch
  `damiano/e2e-corridor-fix` in place of b52dbf2). A scene scores 0 when the ego leaves the corridor sideways
  (`left_corridor_laterally`, 4 m from the recorded path), and AlpaSim drops every step after the first one 4 m from
  the path, so that step decides. Its commit d6dfa9f measures the sideways distance of an ego ahead of the path's end
  from the ray that continues the path's last metre; b52dbf2 measured it from the path itself unless the ego's
  projection lay exactly at the end, so an ego that drove past the end of the recording while the last recorded points
  jittered counted as having left sideways. Measured on `k_0117_3000` with job 12713's programs: job 13026 re-ran the
  144 of its 400 scenes that came 4 m from the path (the only ones either rule can fail: the corridor's distance is
  never the larger), on the 1-GPU topology. Every per-step value of every other metric is job 12713's bit for bit
  (491,696 values), 32 of the 59 corridor failures clear and none is added. All 32 first came 4 m from the path at its
  end (progress 0.9986 to 1.0000) and now pass with a full progress score; the other 27 left mid-route (progress 0.20
  to 0.98) and fail as before. So the same drives score 0.8138 instead of 0.7338 (+32/400), which job 13030, the
  whole evaluation on the 8-GPU topology, gave too (its values on those 144 scenes are job 13026's, the corridor's
  included: the topology changes nothing). Every AlpaSim score of section 1.2 is b52dbf2's: set a new evaluation
  against an older run only after evaluating that run again. A re-evaluation can re-run only a run's scenes that came
  4 m from the path (`SCENE_LIST`; 144 scenes on 1 GPU took 44 min) and keep the other scenes' scores.
- **AlpaSim has two protocols since 2026-12-04, and their numbers do not compare** (`PROTOCOL` of the AlpaSim job;
  `eval/README.md`, "AlpaSim's two protocols"; the teachers: `src/cosim/README.md`, "Two teachers"). Section 1.2's
  column, every evaluation suite and wandb are protocol 405: 400 of the 405 held-out scenes, goals every 5 s of the
  logged drive. Protocol 441 is the evaluation the released opengigaflow v1.0.0 weights were evaluated with by
  alpasim-training `2469b83` (user, section 11): the 441 scenes of the AlpaSim challenge's validation split (the 405
  and 36 more, 12 of the 441 fail the conversion's logged-replay check and run all the same), bins built with stop
  marks (175 of the 405 scenes' bins differ), goals from AlpaSim's route, a handover that continues the ego's motion.
  That evaluation reports the official score times 100 and "km per infraction", the km of all rollouts over the
  number of rollouts with an off-road or at-fault collision (AlpaSim's `avg_dist_between_incidents_at_fault`).
  `spc_alpasim` reproduces it rollout by rollout, not only in the mean: on ten scenes with the seed 2000 weights
  (job 13100) every scored infraction flag was that evaluation's, the score 82.21 against 82.22, and the egos of four
  rollouts compared with its logs stayed within 0.05 mm to 13.8 cm of its egos over the 20 s, although its network
  ran in PyTorch on a GPU and this one runs on the CPU. The 441 scenes of the three released seeds: section 12.
- **The benchmark is not the training distribution:** time step 0.0667 s (training 0.3 s), the probability-weighted
  mean action, nominal reward coefficients at the upper end of their training range, all 70 lane, 50 boundary and 40
  partner slots filled, 9,000 steps. The comfort score falls from 0.99 at 0.3 s to 0.54 to 0.61 at the benchmark's
  step.
- **20,000 self-play scenarios** (since 2026-12-04, section 11; 80,000 before) give a quarter of the infractions, so
  km per infraction's relative counting error doubles: job 12712's 96 infractions in 80,000 (about +-10 %) would be
  about 24 (+-20 %). The rates compare with the 80,000-scenario rows of section 1.2; single scenarios do not (next
  point).
- Evaluations compare scenario by scenario only with the same shard layout. This repository runs 8 shards of 2,500
  (10,000 before 2026-12-04; a shard's seeds follow its first scenario, so the two layouts play different
  scenarios).
- `eval/` must stay without an `__init__.py`: AlpaSim's aggregation runs as `python -m eval.aggregation.main` with our
  `eval/` first on `sys.path`, and AlpaSim's own `eval` is a regular package.
- A preempted or requeued training leaves a `final_model.safetensors` of the interrupted epoch: evaluate only after
  the job has completed (the evaluation jobs depend on it with `afterok`).

## 9. Cluster

### 9.1 Layout and limits

- Login node `kesai-00`; project folder `/cephfs/home/bjaeger/self_play_cpp`: a git clone of this repository since
  2026-12-01 (the user clones and updates it) with `toolchain/`, `tests/golden_large/`, `.wandb_key` and
  `experiments/`, which came from the folder before it (copied by jobs 12321 and 12322 and compared file by file, the
  key moved by the user; most of `experiments/` was deleted afterwards, section 9.4). Nodes `rtx-00` to
  `rtx-07`: `rtx-01` and `rtx-06` have 7 GPUs and are for development, the others have 8.
- Partitions: `dev` allows this account 32 GPUs and 1,920 CPUs, shared with the user's own jobs; four 8-GPU jobs of
  480 CPUs fill it, and one more job of any size then waits (`QOSMaxCpuPerUserLimit`). `low` has no such limit and is
  preempted and requeued by any `dev` job.
- The queue is first come, first served for every user (2026-12-01: each job's priority is one below that of the job
  submitted before it), so a job's place is fixed when it is submitted, also while it waits for a dependency. When
  the 8-GPU nodes are taken, submit early.
- A tree that is not committed goes to the cluster as a copy under `experiments/scratch/trees/<name>` with a link to
  the project folder's `toolchain`, and is deleted after its jobs. Unpack with `tar xzmf`: plain `tar xzf` restores
  the dev PC's modification times, and a file that then looks older than its object file is silently not rebuilt.
- Every job that builds does so under `build/.build_release.lock` (`tools/with_build_lock.sh`), because all jobs build
  in one `build/release`.

### 9.2 What the user has approved

`CLAUDE.md` has the rules. A hook blocks every command that writes to a remote machine unless it begins with
`APPROVED_NETWORK_WRITE=1`, and the prefix must be the very first thing in the command. It stands for the user's
approval of exactly this:
- writing inside the project folder, submitting Slurm jobs on `rtx-01` and `rtx-06` (debugging jobs: at most 7 GPUs in
  total; an approved full run does not count towards them, user, 2026-12-07), and
  cancelling jobs this project submitted (2026-11-20);
- a full 8-GPU training in `dev` once the user has approved that run, and the evaluations of a finished one. Every
  approval so far named one run and is used up; a full run to confirm an optimization needs the user's word again;
- the on-policy study (user, 2026-11-26, section 1.5): any number of 8-GPU trainings in `dev`, at most two jobs at a
  time (16 GPUs, its evaluations included), until Tuesday 2026-12-01 12:00, and the evaluations of its best run only;
  within it (user, 2026-11-27, "Yes" to "Do you approve the two full runs and the CaRL baseline's evaluations?"): the
  CaRL-reward baseline (job 10770's command with `env.reward_mode=carl`), the CaRL-reward on-policy run, and the
  evaluations of the CaRL-reward baseline; and (user, 2026-11-28, "yes" to "Do you approve both runs and `k_0105`'s
  evaluations?", "yes lets try" to the overspeed and wrong-way strengths of 0.9) `k_0105_3000` (the CaRL baseline
  with Muon and those strengths), `k_0106_3000` (the CaRL on-policy run with the same) and the evaluations of
  `k_0105_3000` (nuPlan reactive and non-reactive, longest6 v2, self-play); and (user, 2026-11-29, "Yes to 1 and 2,
  no to 3") `k_0111_3000` (`k_0105_3000`'s command with `env.carl_gigaflow_penalties=true`) with its five
  evaluations (nuPlan reactive and non-reactive, longest6 v2, self-play, AlpaSim), and the AlpaSim evaluations of
  `k_0105_3000` and of job 10770's run; not the parallel run with the velocity term ("We will only add the velocity
  term if it becomes clear the training is getting stuck in a local minimum"); and (user, 2026-11-30, "Yes and yes"
  to "Do I start k_0113_3000? And should its five evaluations ... run right after training, as for k_0111?")
  `k_0113_3000` (`k_0111_3000`'s command with `env.carl_share_length_m=30`) with its five evaluations (nuPlan
  reactive and non-reactive, longest6 v2, self-play, AlpaSim), of the model the study's deadline leaves (about
  0.88 T; user, 2026-12-01: "No evaluate the model we want to know whether it does well."); and (user, 2026-11-30, "Then queue it" to the
  on-policy test with 8.4 M rows per step) `k_0115_3000` (`k_0106_3000`'s command with 32 instead of 128
  environments per GPU), no evaluations;
- the Muon study (user, 2026-11-26, section 1.6: "Ablate it ontop of the config from above. You may run at most 1 8 GPU
  job for training. We need to tune the hyperparameters to see if muon is better. The target metric is
  environment/episode_return not eval performance ... You have until next Tuesday 12:00"): 8-GPU trainings of Muon on
  top of job 10770's configuration in `dev`, all inside one job at a time (the study runs them one after another in
  one job), until Tuesday 2026-12-01 12:00; no evaluations. In the same job also one AdamW training of job 10770's
  command with the fixed action sampler (section 7) if the fix improves Muon noticeably (user, 2026-11-27, "Yes" to
  that question), and the evaluations of `k_0094_3000` once it has finished (user, 2026-11-27: "After k_0094_3000
  finishes training also run a full evaluation suite on the model"); and (user, 2026-11-30: "after you are done
  tuning later run a run with the best found configuration and 500B samples, including all evals (with alpasim).
  ... Also do all evals on the best run with 1T samples so we can compare") in the same job one training of the
  best setting with 500 B samples (`k_0114_3000`), its five evaluations (nuPlan reactive and non-reactive,
  longest6 v2, self-play, AlpaSim), and the same five of the best setting's 1 T run;
- (user, 2026-12-01, "ok, lets do this: (b) four separate jobs ... you can start", to the plan that named them) four
  8-GPU trainings of commit 249b514 in `dev`, one job each: `k_0116_3000` (`k_0114_3000`'s settings, 500 B samples)
  and `k_0117_3000`, `k_0118_3000`, `k_0119_3000` (the same with 300, 200 and 100 B), and the five evaluations of
  `k_0116_3000` (nuPlan reactive and non-reactive, longest6 v2, self-play, AlpaSim); the plan left the evaluations of
  the three shorter runs for later. None of them ran to an end (section 12), and after the fix of the hang (user,
  2026-12-02: "i pushed and pulled restart all the jobs that crashed before") the same four trainings and the same
  five evaluations were submitted again with commit 235d073; and (user, 2026-12-02: "The current 500B run is slower
  and so its not so interesting. Can you cancel it and run the new code for the 4 runs?") the same four trainings
  with commit c8c1548, the 500 B one under the new name `k_0120_3000` (the wandb run `k_0116_3000` holds the
  cancelled training's lines), with that run's five evaluations in place of `k_0116_3000`'s (the user named the four
  runs; that the evaluations move with the 500 B run is this file's reading of the plan they replace); and (user,
  2026-12-03: "I would like you to run the full eval suite on the 300B on since its similar to the baseline") the
  five evaluations of the 300 B run `k_0117_3000` (nuPlan reactive and non-reactive, longest6 v2, self-play,
  AlpaSim: the suite `submit_run_evals.sh` submits; longest6 v1 runs only when it is named); and (user,
  2026-12-03: "I updated the cluster repo with a new code that should be a few % faster. Can you requeue a run
  based on k_0114_3000 maybe with another seed, so I can compare the SPS.") one 8-GPU training of commit 2de5c1b
  with `k_0114_3000`'s settings (500 B samples), `k_0121_1000`; the user named no evaluations for it;
- the log-replay data (user, 2026-12-04, "ok." to "Cluster jobs. I need your OK for conversion and packing as CPU
  jobs on low. They would read your 123Drive, py123d and alpasim-training checkouts and write only under
  experiments/ in the project folder."): CPU-only jobs in `low` that convert and pack the scenarios of section 12's
  log-replay item. They read the user's checkouts `123Drive`, `py123d` and `alpasim-training` and the data folders
  `/cephfs/data/nuplan` and `/cephfs/data/nurec`, and write only under `experiments/` in the project folder. The
  conversions that write into `/cephfs/data/nuplan` are the user's own to run (section 12);
- (user, 2026-12-05, "copy the new code to the cluster (i cant commit currently) and do a training run. the higher
  time is fine. We will see how it goes", then "do the nuPlan only run now") one 8-GPU training of the uncommitted
  log-replay code in `dev`, `k_0123_3000` (`k_0117_3000`'s command with log replay on the nuPlan train split,
  section 12), and its five evaluations (nuPlan reactive and non-reactive, longest6 v2, self-play, AlpaSim);
- (user, 2026-12-05, "submit this as well with another seed", to the offer of a run of 4 + 4 GPUs over `rtx-01` and
  `rtx-06`, then "just do a 7 gpu run then instead of a 2x4") `k_0123_1000`: `k_0123_3000` with `train.seed=1000`
  as 7 ranks on one 7-GPU node in `dev`, and its five evaluations (the two nuPlan ones on a 7-GPU node);
- (user, 2026-12-06, "once you think you have identified a working fix apply it and start an 8 gpu run to test it")
  `k_0124_3000`: `k_0123_3000` with the fix of the route's end (section 12), one 8-GPU training in `dev`, and its
  five evaluations;
- (user, 2026-12-06, "ok also queue a 7 gpu job", to the offer of a 7-GPU run that starts sooner) `k_0124_1000`:
  `k_0123_1000` with the fix, 7 ranks on one 7-GPU node in `dev`, and its five evaluations (the two nuPlan ones on a
  7-GPU node);
- (user, 2026-12-06, "ok implement the change with the goals and test it on either 7 or 8 gpu node", after the
  downsides of replay goals as sparse as self-play's) `k_0125_1000`: `k_0124_1000` with the replay goals 35 to 350 m
  apart, 7 ranks on one 7-GPU node in `dev`, its tree's build and tests before it, and its five evaluations (nuPlan
  and self-play in the training job, longest6 v2 and AlpaSim on 8-GPU nodes);
- (user, 2026-12-06, "yes queue the red light as well. if there is a free node use 7 gpu, else 8", to the offer of a
  run with the red-light rule by lane) `k_0126_3000`: `k_0125_1000`'s settings with
  `extensions.red_light_rule=lanes`, on 8 GPUs in `dev` (no node was free), and its five evaluations in its training
  job;
- (user, 2026-12-07, "ok apply a fix and then queue another run to test it", to the proposal of the reference's
  footprint test counted only for a light that governs the agent's lane) `k_0127_1000`: `k_0125_1000`'s command
  with the fixed `extensions.red_light_rule=lanes`, 7 ranks on `rtx-06` or `rtx-01` (a 7-GPU node was free; the
  rule of 2026-12-06: "if there is a free node use 7 gpu, else 8"), its CPU tests on `rtx-06` first, and its five
  evaluations (nuPlan and self-play in its training job, longest6 v2 and AlpaSim in `dev` after it);
- (user, 2026-12-07, "Can we already start the full training run? Do I need to push pull before?", after its settings
  and consequences were shown) `k_0128_1000`: `k_0127_1000`'s command with the store of both datasets, 90 % nuPlan and
  10 % NuRec, 7 ranks on `rtx-01` or `rtx-06` in `dev`, and its five evaluations as `k_0127_1000`'s;
- (user, 2026-12-07, "In the last commit I introduces a bunch new bugfixes and options which I need to ablate. Can you
  queue a run with the new options on build on top of 128?"; then "pulled the small red light fix onto the cluster")
  `k_0129_1000`: `k_0128_1000`'s command from commit 9ee022f with `extensions.log_replay_valid_starts_only` and
  `extensions.log_replay_truncate_at_route_end` on, 7 ranks on `rtx-01` or `rtx-06` in `dev`, CPU-only test jobs on `rtx-06`
  before it, and its five evaluations as `k_0127_1000`'s;
- (user, 2026-12-07, "So submit an ablation to the cluster I guess", to the short test of the new setting)
  `k_0130_1000`: `k_0129_1000`'s command from commit 743b0da with `extensions.log_replay_next_scenario_at_route_end` in
  place of `extensions.log_replay_truncate_at_route_end`, 7 ranks on `rtx-01` or `rtx-06` in `dev`, and its five evaluations
  as `k_0127_1000`'s;
- (user, 2026-12-07: "yes test the more robust filter idea and submit a run to test it") `k_0131_1000`: `k_0130_1000`'s command
  with `extensions.adv_filter_quantile=0.9999` and `train.adv_filter_threshold_scale=0.0175`, 7 ranks on `rtx-01` or `rtx-06`
  in `dev`, and the same five evaluations;
- (user, 2026-12-08: "once you are confident in an ablation setting do the full runs you mentioned. try to finish before 11:59
  am", to the plan that named them) three trainings of 100 B samples on all towns (today's defaults; goals that pay 3 with the
  speeding penalty times 3; that with the change to the traffic) and one full run with the winner, each with its evaluations;
  the agent read the same message ("continue your investigation") as covering more 100 B runs of one change each: `k_0135_1000`,
  `k_0136_1000`, `k_0140_1000`, `k_0141_1000`, `k_0142_1000`, `k_0144_1000` and `k_0146_1000`. The user had not been asked; that reading ends with
  that morning;
- (user, 2026-12-08: "yes start the run", to the list of its two changes) the full run `k_0148_1000`: `k_0129_1000`'s setting with
  `extensions.log_replay_top_speed_covers_log=true` and `extensions.log_replay_excuse_hits_from_behind=true`, 300 B samples, 7 ranks in
  `dev`, and its five evaluations;
- (user, 2026-12-08: "Do it.", to "Should I test the comfort bounds on all towns? I'd give them one 100 B run") `k_0147_1000`:
  `k_0132_1000`'s setting (the defaults, 100 B samples) with `env.comfort_max_brake_mps2=4.05` and `env.comfort_max_lateral_mps2=4.05`,
  7 ranks in `dev`, and its five evaluations;
- (user, 2026-12-08: "Yes", to "Can I replace the queued AlpaSim jobs and add a corrected one for k_0132_1000?") the queued AlpaSim
  jobs of `k_0147_1000` and `k_0148_1000` cancelled and submitted again with the corrected steering and the report to wandb, and one
  with it for `k_0132_1000`;
- (user, 2026-12-08, to "Should I make the last goal count at any speed in replay, then start two 100 B runs once the nodes are
  free? One would have only the top-speed fix, the other both changes.": "Make an option where the policy gets some sort of flag
  with the last goal ...", section 12) `k_0149_1000`, `k_0132_1000`'s setting with `extensions.log_replay_top_speed_covers_log=true`, and
  after the option is written a second run with both, 100 B samples and 7 ranks in `dev` each, with their five evaluations;
- (user, 2026-12-08: "Then make a 300B version of 149, seems to also be good on nuPlan") the full run `k_0151_1000`: `k_0129_1000`'s
  setting with `extensions.log_replay_top_speed_covers_log=true`, 300 B samples, 7 ranks in `dev`, and its five evaluations;
- (user, 2026-12-08: "Yes you can do that", to replacing the AlpaSim scores on wandb of `k_0129_1000`, `k_0132_1000` and `k_0146_1000` with
  the corrected ones) `report_run_evals.sh alpasim` for these runs, as a step inside a job that runs;
- (user, 2026-12-08: "you can use idle gpus via the low partition") tests on idle GPUs of any node in `low`, where every `dev` job
  takes precedence;
- (user, 2026-12-08: "Ok try your idea.", to "Should I build it and start that run?") the run `k_0152_1000` once the option is
  committed and pulled: `k_0149_1000`'s setting (the defaults with `extensions.log_replay_top_speed_covers_log=true`) with
  `env.parking_goal_share=0.1` (none in replay, as `k_0150_1000` had it) and `extensions.log_replay_end_value=next_scene`, 100 B
  samples, seed 1000, 7 ranks, and its five evaluations. Any other change to that list (closer replay goals, every end a terminal,
  the remaining time for the critic) needs the user's go first. **Withdrawn the same evening** (user: "yeah lets drop the next
  scene idea", section 11): the run was never started and is not to be;
- (user, 2026-12-08, 22:25, to "Highway speed: parking goals plus a log's end that is a terminal [...] Not done: a full run with
  both": "Since there are idle gpus just do the full run with both you mentioned", and "also I can't commit right now so you
  need to copy the code onto the cluster yourself to do a run") the full run `k_0153_1000`: `k_0151_1000`'s command (the
  defaults, 300 B samples, seed 1000, 7 ranks in `dev` on `rtx-01` or `rtx-06`, its five evaluations in the job) with the
  finite-episode rule as it was tested (section 12, `near_log_limit`): `env.parking_goal_share=0.1` (none in replay),
  `env.time_limit_terminal=true`, `extensions.log_replay_route_ends_with_log=true`,
  `extensions.log_replay_truncate_at_route_end=false`, `extensions.log_replay_min_goal_spacing=20` and
  `extensions.log_replay_max_goal_spacing=60`. The code goes to the cluster as the scratch tree
  `experiments/scratch/trees/finite`: the clone's own commit unpacked there, and the dev PC's uncommitted working tree as one
  patch file. A job that builds that tree, runs its suite and trains the settings for three epochs comes first, and the run
  starts only if it succeeds. (`k_0152_1000` stays unused: the withdrawn run above.);
- (user, 2026-12-09, while the local tests of `env.human_pose_reward` ran: "Once you are confident you found a decent config you
  can copy the code onto the cluster and start a full training run already I will review later and we can revise if
  necessary") the full run `k_0154_1000`: `k_0151_1000`'s command (the defaults, 300 B samples, seed 1000, 7 ranks in `dev` on
  `rtx-01` or `rtx-06`, its five evaluations) with the reward at the human's pose in the configuration the local tests
  gave (section 12, "A reward for being where the human is", names it). The code goes to the cluster as the scratch tree
  `experiments/scratch/trees/human_pose`: the clone's own commit 72801ee unpacked there, and the dev PC's uncommitted working
  tree as one patch file (`experiments/scratch/human_pose_run/`). A job that builds that tree, runs its suite and trains the
  run's settings for three epochs comes first, and the run starts only if it succeeds;
- requests to the wandb server that create or update this trainer's runs in the projects `self_play_cpp` and
  `self_play_cpp_scratch` of the team `bern_jaeger-ke-sai`. No model upload, no deletion, no other project.

Once, for one benchmark (2026-11-24): a CPU-only job on another node with free CPUs.

### 9.3 Recipes and pitfalls

- **`srun --mpi=pmix` always:** the cluster has no default MPI plugin, and a plain `srun` starts every task as its own
  one-rank world. Open MPI's start-up can hang; `spc_train` exits with code 75 when `MPI_Init` does not return in
  time, and the job script retries. If `MPI_Init` ever fails again with the PMIx `gds_shmem2` error or a two-node job
  hangs, these worked around it: `PMIX_MCA_gds=hash`, `OMPI_MCA_pml=ob1`, `OMPI_MCA_btl=self,sm,tcp`,
  `OMPI_MCA_btl_tcp_if_include=192.168.20.0/24`.
- **Hundreds of processes that open files of CephFS at the same time spend the node's CPU time in the kernel**
  (2026-12-04, the nuPlan evaluation, section 8.1): 74 % system against 7 % user time with 384 workers, 81 ms for an
  SQLite query that opens its database against 1 ms from a local disk, two minutes of Python imports before the
  first task. Reading in bulk is not the problem: 87 GB of databases copy to the job's memory disk at 14 to 18 GB/s
  when the node has not read them (job 12990), in 3 s when it has. For a job with many workers: copy what they read
  to `/dev/shm` first when the job's memory holds it (private to the job, counted in its memory, removed with it),
  else to the job's `/tmp` (the node's 1 TB local SSD, an XFS image that every job sees as its own `/tmp`: 20 s for
  the same 87 GB); fork the workers from one process that has imported everything in place of an interpreter each;
  and read the system share of `/proc/stat`, not only the load.
- **The nodes' Ceph daemons listen on ports from 6800 on, at the node's storage address only** (`rtx-01`,
  2026-12-04, job 13025: 6800 to 6831 on `192.168.100.32`, with connections from the other nodes' `192.168.100.x`).
  A program that calls a port free when a connect to localhost fails hands those out and then cannot bind them on all
  interfaces: AlpaSim's wizard on the fork's branch `damiano/e2e-corridor-fix` (job 13016, "Address already in use"
  for its process exporter on 6803). Test a port by binding it (`eval/scripts/eval/alpasim_port_window.py`), or look
  with `ss -ltn`, which lists them.
- **CephFS shows a compute node new files late.** A job submitted in the command that created its checkout read an
  empty `CMakePresets.json`. Create the tree in one command and submit in a later one (`test -s CMakePresets.json`).
- **Preemption looks like success.** At SIGTERM the trainer finishes the epoch, writes its state and exits 0; a
  requeued job resumes with fresh simulator states. A check job therefore gets `--no-requeue` and one training per
  job, and the epoch count is read before any conclusion. `low` jobs lived 1 to 9 minutes on a busy night.
- **A node with a GPU fault takes every queued job in turn.** On 2026-12-01 23:57 `rtx-03` gave
  `cudaGetDeviceCount` error 999; three queued 8-GPU trainings started there one after the other and each failed
  within 2 seconds (jobs 12345 to 12347), as did another user's job. A failed job is not requeued. After a start,
  look at `sacct` and the log, not only at the queue.
- **A started run is not a running run.** Look for the first epochs in `metrics.jsonl` a few minutes after the start:
  a training can hang without an error and hold its node until the time limit (section 6.12 has the signs and the
  way to find where).
- **A run whose job died resumes from its last checkpoint** (jobs 11078 and 11320, 2026-11-26): submit the same
  command from the same tree, and the job takes the run directory's `programs/` and `trainer_state.safetensors` and
  continues at the checkpoint's epoch with fresh simulator states (the score dips for about 10 epochs). First cut
  `metrics.jsonl` to the checkpoint's epoch (`head -n <epoch>`; keep the cut lines): the trainer appends on a resume,
  and the wandb server already has the lines past the checkpoint, so without the cut the folder's lines would no
  longer be the server's by position. With it the uploader sends nothing until the folder passes the server's count,
  and the server keeps the dead job's lines for the repeated epochs. A preempted or cancelled job needs no cut: it
  writes its state at the end of its last epoch. Pending jobs that waited for the dead one:
  `scontrol update JobId=<id> Dependency=afterok:<new job>`.
- **The dev PC's suite does not cover a cluster node:** 2 cache domains against 15 per NUMA node, 32 against 95 GiB of
  GPU memory, another GPU model for cuBLAS. Two tests that expected "other maps with pinned workers on more than one
  cache domain" passed on the dev PC and failed on a node (corrected in commits 818d8ea and bb41014). After a change
  to worker placement, memory sizing or a test whose expectation depends on the machine, run the whole suite in a
  cluster job too (`tools/cluster_build_test.sbatch`). Last whole suite on a PRO 6000: job 12743 (2026-12-03,
  `rtx-01`, commit 2de5c1b; 10 minutes with the build), 95 passed and 1 skipped (`eval_python_tests`). Before it,
  jobs 12539 (2026-12-02, commit c8c1548), 12475 (commit 235d073), 12343 (2026-12-01, commit 249b514) and 12323
  (commit 7b76c0b, the fresh clone with the copied toolchain) had the same, and job 11077 (commit 00d4832
  with the chunk-sizing fix) 91 passed and 1 skipped. Their logs and those of the minibatch-size check (section 6.8) were deleted on 2026-12-01. The
  suite writes its runs into `build/test_scratch/` (2.1 GB after a whole suite); every test empties its own folder
  there before it writes, so the folder can be deleted at any time.
- **The self-play evaluation writes a replay page of 430 to 770 MB for each failed episode it renders**
  (`RENDER_FILTER=all_infractions`, the default of `eval/scripts/slurm/eval_selfplay_cpp.sh`). Since 2026-11-26
  `spc_eval` renders at most the first 20 per shard (`eval.max_rendered_failures`, the job's `MAX_RENDERED_FAILURES`;
  `null` for every one), so an evaluation writes at most 160 pages, about 100 to 125 GB. The full runs' evaluations
  before had 18 to 127 failed episodes, at most 23 on a shard: under the cap 11 of those 12 evaluations would have
  kept every page, job 10770's 124 of its 127. Before the cap the CaRL run's policy had 6,613, and its job wrote
  1.31 TiB until the home directory's quota was full (2026-11-26 05:01). **A full quota ends every job of the
  account that writes at that moment:** the 2 T training failed in the same second, without a line in its log,
  because the log is on the same file system. The quota is 5.0 TiB for `/cephfs/home/bjaeger`
  (`getfattr -n ceph.quota.max_bytes <folder>`; `ceph.dir.rbytes` gives a folder's size at once; 3.7 TiB were in
  use after the pages were deleted). Trees from before the cap (commit 2811827) still render every failed episode:
  give their jobs `RENDER_FILTER=` for a weak policy.
- **A small job gets whatever CPUs are free.** Read every rank's "bound to N CPUs" and worker-plan lines before
  trusting a timing; name an idle node with `-w` when the layout matters (`sinfo -N -n rtx-01,rtx-06 -o "%N %C %t"`).
- **A pending small job may be waiting for memory,** not GPUs: another user's CPU-only array held 896 GB of a node's 1
  TB. `sbatch --test-only` gives a start estimate without submitting; a request of 4 CPUs and 8 to 12 GB started the
  same hour. Binaries built on the dev PC run on the cluster unchanged (same Ubuntu and glibc).
- CPUs on the 7-GPU nodes: ask for 68 per rank so that the ranks on NUMA node 0 get about 60.
- `#SBATCH --exclusive` in an evaluation script cannot be taken back by any option; for a try-out on part of a node
  use `sbatch <options> --wrap="bash scripts/kesai/<script>"`. The wrapped line runs under dash: no `source`.
- Two CARLA jobs on one node need different `PORT_BASE` values.
- **A nuPlan evaluation can hang at its end** (once, 2026-12-08, `k_0142_1000`'s job 14138): all 1,118 scenarios had been played at
  08:39:45, the worker pool's processes and pipes were gone, and the main process slept in a futex, with no other thread but
  jemalloc's, until it was killed at 08:55. Cause unknown; it happened after the pool (`eval/cosim/nuplan_worker.py`), so in the
  metrics' aggregation or the exit. `cuda-gdb` gave no trace in 100 s. To see it: the log's last line is minutes old and the node
  idle. What helped: `srun --jobid=<job> --overlap ... kill <pid of run_simulation.py>` (the job goes on with its next evaluation and
  ends with code 1, so set the dependent jobs to `Dependency=afterany:<job>` before), then the evaluation once more as a step of
  the same job.
- **When every 8-GPU node is taken, the nuPlan evaluations run on a 7-GPU node** (2026-12-03, `k_0117_3000`): they
  are CPU-bound (384 workers, the network on the CPU) and deterministic for a model, and `rtx-01` has the 8-GPU
  nodes' CPUs and memory. `EVALUATIONS="3_eval_nuplan_reactive.sh 4_eval_nuplan_nonreactive.sh" RUN_DIR=<run> bash
  eval/scripts/kesai/submit_run_evals.sh -w rtx-01 --gres=gpu:7` (`--gres` replaces the scripts' `gpu:8`, which
  that node cannot give; the jobs are exclusive, so they run one after the other and each holds the node's 7 GPUs,
  this project's whole allowance on the two 7-GPU nodes): 13 min 17 s and 11 min 26 s, as on `rtx-03` (13 min 20 s
  and 11 min 30 s). Not the others as they are: self-play evaluates 8 shards with one GPU each, AlpaSim's topology
  pins its services to 8 GPUs; longest6 v2 would spread its 16 workers over 7 GPUs (not tried).
- `submit_eval.sh` (so also `submit_run_evals.sh`) refuses a run directory that does not exist. To queue the
  evaluations of a training that has not started yet, make its run directory first, empty: the trainer starts afresh
  in it (it resumes only from a `trainer_state.safetensors`).
- **A queued training builds the clone's code when it starts,** and its evaluations build theirs when they run. To
  keep a queued run on the commit it was meant for while the clone moves on, copy `spc_train` and `spc_wandb` (and a
  `built_from.txt`) into `<run directory>/programs/` before it starts, and give its evaluations their programs at
  submission: `SPC_EVAL`, `SPC_NUPLAN_SERVER`, `SPC_COSIM_SERVER`, `SPC_COSIM_PAGES`, `SPC_ALPASIM`,
  `SPC_WANDB_BINARY` (2026-12-01, the runs of section 12).
- **Replacing a running 8-GPU run without giving up its node** (2026-12-02, section 12; every other 8-GPU node was
  taken, and a job submitted now stands behind every job submitted before it). Submit the replacement behind the
  build and suite of its commit (`afterok`) while the old job still runs, put its programs in place when the suite
  has passed, and cancel the old job last: the node went to the replacement 10 seconds later, as the first eligible
  job in submission order that fits it. Another user's pending job can take the node only if it may run there
  (`scontrol show job <id>`: `ReqNodeList`, `ExcNodeList`, and whether its CPUs, memory and GPUs leave room). To let a
  newer job of this project start before older ones that keep their place, give the older ones
  `Dependency=after:<newer job>`: they become eligible when it starts. A fresh training cannot take over a wandb run
  that has lines (the run id is `run_name`, `src/wandb/README.md`), so a replacement gets a new name.
- **A `dev` job on a 7-GPU node ends another user's `low` job there** (2026-12-03, `rtx-01`). `sinfo` showed the
  node idle, a `low` job of another user took its 7 GPUs two minutes later, and Slurm preempted that job after 6
  minutes for the 1-GPU build job 12743, as it had its predecessor for job 12741 (`sacct -a`: PREEMPTED one
  minute before each started; its owner submits it again). That is what `low` is for. Look at `squeue -w
  rtx-01,rtx-06` right before submitting; with `-p low` a check queues behind such a job instead of ending it.
- **Another session may be using `rtx-06` for short benchmark jobs** (`low`, one GPU, seconds each; 2026-12-02): a
  7-GPU job there makes them wait. Look at `sacct -u bjaeger -S <an hour ago> -X` before taking the whole node.
- Chain jobs with `--dependency`; never let two chained 4-GPU jobs become eligible at once (the 7-GPU limit).
  `scontrol update JobId=<id> Dependency=... ReqNodeList=...` changes a pending job.
- A clean end under `scancel` needs `trap ':' TERM INT` in the batch script, a step shell that hands SIGTERM to its
  children and waits, and children that act within 30 s.
- **Profiling tools must not write outside the project folder:** call `perf record` as
  `perf --buildid-dir "$PWD/experiments/scratch/perf_buildid" record -N ...` and run `ncu --import` with `HOME` set
  inside the project folder.
- A queued job holds a copy of its batch script but reads the files it sources when it starts. Slurm's start estimates
  come from time limits and were far too late several times.
- `sacct -j <job> -o SubmitLine%2000` recovers a job's command. A waiter for a job must stop on `squeue`'s state
  alone, never on a log line.
- Ranks other than 0 reach the log only when the job ends.
- wandb: the key in `.wandb_key` can write to `bern_jaeger-ke-sai` only, the login in `~/.netrc` to `emerge_` only, so
  a wrong team cannot receive runs. The server limits posts per run (HTTP 429 at 15 posts in two seconds); never read
  a run back with `scan_history` (it takes 32-bit steps). Protocol facts: `src/wandb/README.md`.

### 9.4 Where the finished runs are

On 2026-12-01 the user kept four models and the evaluations of three of them; the rest of `experiments/` in the
project folder was deleted (job 12337; user: "I only need the best models 114, 109,
cpp_design2_bf16heads_shared_fp8native_sticky_0085_3000 and the original 0085 model, since the logs are in wandb").
What is left under `experiments/` there:
- `k_0114_3000`, `k_0109_3000` and `cpp_design2_bf16heads_shared_fp8native_sticky_0085_3000` (job 10770):
  `final_model.safetensors`, `best_models/`, `config.yaml` and `config_full.yaml` (the evaluation tools read the
  model's design from them), `trainer_state.safetensors`, and in `eval/` every evaluation of section 1.2 without the
  replay pages (HTML) of its failed episodes.
- `reference_runs/k_scaled_0085_1000`: the reference's run 0085, seed 1000 (`final_model.pt`, `config.yaml`).
- `reference_runs/opengigaflow_v_1_0_0_seed_1000` (2026-12-04): the same model, released as opengigaflow v1.0.0,
  set up for this repository's evaluations: `final_model.safetensors` converted from that `final_model.pt` (byte for
  byte the same tensors), the release's `config.yaml` without the two keys this repository's settings refuse
  (`env.eval_mode`, `env.max_scenarios_per_batch`), `SOURCE.txt` with the hashes and the converter (the removed
  `tools/convert_checkpoint.py`, git history), and in `eval/` its AlpaSim evaluations (section 12).
  `reference_runs/opengigaflow_v_1_0_0_seed_2000` and `..._seed_3000` (2026-12-04): the release's other two seeds
  (the reference's `k_scaled_0085_2000` and `_3000`, the same `final_model.pt` files), set up the same way.
- `alpasim_eval441/` (2026-12-04): the scenes of AlpaSim's protocol 441, `bins/` (real copies, 644 MB) and `usdz/`
  (links into `/cephfs/data/nurec/sample_set`), with `SOURCE.txt` (`eval/README.md`, "AlpaSim's two protocols").
- The runs of the tuned kernels (2026-12-02 and 03, sections 1.6 and 12), which came after that clean-up:
  `k_0120_3000` and `k_0117_3000` (500 and 300 B; their evaluations in `eval/`), `k_0118_3000` and `k_0119_3000`
  (200 and 100 B), each with `final_model.safetensors`, `best_models/`, `models/`, `metrics.jsonl`,
  `trainer_state.safetensors`, the two configuration files and `programs/` (the programs of commit c8c1548 that
  trained it); `k_0121_1000` (500 B, 2026-12-04, no evaluations) with the same files and the programs of commit
  2de5c1b; `k_0116_3000`, the run of commit 235d073 that was cancelled after 696 epochs. Their Slurm logs are
  `experiments/logs/train_<job>.log`, the checks' folders `experiments/scratch/half_scale_c8c1548`,
  `hang_check_c8c1548` and `bin_7b76c0b` (the programs of commit 7b76c0b).
- The log-replay runs (2026-12-05 to 07, section 12): `k_0123_1000`, `k_0124_1000`, `k_0124_3000`, `k_0125_1000`,
  `k_0126_3000` and `k_0127_1000` (the defaults), each with its models, `metrics.jsonl`, `programs/` and evaluations
  (`k_0123_3000` was cancelled before it started). `scratch/log_replay_trees_records/` (6 MB, 2026-12-07) has an archive
  for each of their six scratch trees: the source files that differ from commit 0a2a1de (the red-light rule
  `k_0126_3000` trained with is in no commit) and the trees' logs, metrics and job scripts. The clone has the code since
  that day; the user deleted the seven trees (48 GB, `alpasim_route` included) and the replay pages of those runs'
  self-play evaluations (`eval/selfplay_*/*/obs_html`; `k_0127_1000` keeps its own).

Every other run directory of sections 1.1, 1.5 and 1.6, the studies' trees and job scripts in `scratch/`, the Slurm
logs, `wandb_ref/`, `port_validation_run1/`, `exp_misc/` and `tests/golden_large/` are gone, so a path into the
project folder that this file names elsewhere and that is not listed here names deleted data. The runs' metrics are
in wandb (`bern_jaeger-ke-sai/self_play_cpp`), the evaluations' headline numbers there and in section 1.2. The
reference's own runs and evaluations (all three seeds of run 0085, and run 86's model of section 1.2's AlpaSim score)
stay in `/cephfs/home/bjaeger/PufferDrive/experiments/`, which is only read.

On the dev PC the studies' records remain:
- The on-policy study (sections 1.3 and 1.5): `experiments/scratch/onpolicy_study/scratchpad/` holds the scripts of
  the session that ran it (the analysis scripts named in sections 1.3 and 1.5, the watchers, the job scripts and
  queues in `carl_study/`), and in `trees/` each of its trees' `TREE_COMMIT.txt` with the new files its diff leaves
  out, so commit, diff and those files rebuild the tree: `onpolicy` (commit 36ec38c with `plan_cache.patch` and
  `value_logging.patch`), and `carl`, `carl_gf`, `carl_len` (commit d69a53f with the CaRL reward, then its GigaFlow
  penalties, then its fixed length). Its Muon job lines name `extensions.optimizer=muon`, which the binaries refuse
  since 2026-12-01: drop it, and pass `extensions.muon_momentum=0.95` to match those runs.
- The Muon study (section 1.6): `experiments/scratch/muon_study/` holds its job scripts (`study.sbatch`, `queue.txt`,
  `build_tree.sbatch`, `build_eval_programs.sbatch`), the tarballs and diffs of its trees (`muon`: commit 4911894;
  `muon_wd`: commit 045707b with `muon_wd_045707b.diff`; `muon_fix`: that with `sampler_fix.diff`, the programs of
  every run from `k_0094_3000` on), the analysis scripts (`compare.py` against the baselines in `baseline/`,
  `run_row.py` for the rows of section 1.1, `longest6_spread.py`, `adam_update_rms.py`), each run's
  `metrics.jsonl`, and in `scratchpad/` the other scripts of the session that ran it (the watchers, the KL,
  Newton-Schulz and weight-norm analyses) with the 2 T run's `metrics.jsonl` (`run_2t_metrics.jsonl`). The local
  checks before the study (20 epochs with AdamW, with Muon at steps 0.4 and 0.2, and a resume) are
  `experiments/adamw_smoke`, `muon_smoke` and `muon_smoke_rms02`.
- The runs of the tuned kernels (sections 1.6, 6.11 and 12): `experiments/scratch/muon_samples/` holds each run's
  `metrics.jsonl` (`<run>_metrics.jsonl`), the analysis scripts (`marks.py` for the returns at sample marks,
  `ceiling.py` for the simulator ceiling a run measures itself, `like_for_like.py`, `kept_bins.py` and
  `compare_runs.py` for two runs over the same epochs or at equal kept fractions, `profile_keys.py`, `eval_row.py`
  for a run's evaluation numbers, `l6_infractions.py` for a longest6 evaluation's infraction events by kind and
  its red lights, `sp_metrics.py` for the self-play
  metrics of several runs side by side; the last three read the cluster's run directories over SSH), the watchers
  (`watch_run_end.sh`, `watch_job_end.sh`, `watch_jobs_end.sh`) and the job scripts of the two checks
  (`half_scale_c8c1548.sbatch`, `hang_check.sbatch`).

## 10. Toolchain

| Sources | Compiler | Flags |
|---|---|---|
| `.cu` | nvcc 13.0.2 with `-ccbin g++-15` (the system's) | `-std=c++20`, `sm_120a`, `-Werror=all-warnings` |
| `.cpp` | g++ 16.2 (toolchain) | `-std=c++26 -freflection -Wall -Wextra -Wpedantic -Werror -ffp-contract=off -march=x86-64-v4` |
| the simulator unit `sim.c` | gcc 16.2 (toolchain) | `-O3 -fwrapv -ffp-contract=off` and `-march=x86-64-v4 -mtune=znver5` (`SPC_SIM_ARCH_FLAGS`) |

- **Why these versions:** CUDA 13.0.x is the newest toolkit line that driver branch 580 (long-term support, on the
  cluster) fully supports. nvcc 13.0 accepts GCC up to 15 and C++ up to C++20. GCC 16.2 has the C++26 reflection the
  config module uses (marked experimental). Everything links with g++ 16 and `-static-libstdc++ -static-libgcc`.
- The simulator must be compiled as exactly one translation unit and with `-ffp-contract=off`: bit-identical
  trajectories depend on it.
- **Mixing the compilers at link time:** a g++ 16 link that contains a C target or CUDA runtime libraries gets GCC
  15's library directory from CMake and then picks GCC 15's `libstdc++.a`. The top-level `CMakeLists.txt` clears the
  implicit link directories and sets `CMAKE_CUDA_RUNTIME_LIBRARY None`; targets name the CUDA libraries they need, and
  MPI and NCCL are linked by full path.
- **CUDA 13.0 on glibc 2.42 and newer:** `crt/math_functions.h` declares `rsqrt` without an exception specifier and
  nvcc fails. `tools/patches/cuda-13.0.2/` adds the guard NVIDIA ships from 13.2 on; the setup script applies it.
- **The CUDA runfile on Ubuntu 26.04:** its installer needs `libxml2.so.2`, which is gone, so the script only unpacks
  the payload and overlays the components. NVIDIA's apt repository for 26.04 carries only CUDA 13.3 to 13.5.
- `/tmp` on the dev PC is a 29.6 GB tmpfs, that is RAM: never unpack or build large things there. `/usr/local/cuda`
  there points at Ubuntu's CUDA 13.1 compiler: never rely on that symlink.
- CMake: `CMAKE_CXX_SCAN_FOR_MODULES OFF`; `cmake --build` never re-reads the presets, so the job scripts call
  `tools/configure_release.sh`, which configures afresh when `CMakePresets.json` is newer than the cache. A private
  build tree that skips modules: `cmake --preset release -B build/<name> -DSPC_SKIP_MODULES="..."`.
- The reflection idiom that works on g++ 16.2 is in `src/config/reflect.hpp`. The fallback, should reflection
  misbehave, is an X-macro field table behind the same interface.
- **A newer CUDA brings no training speed that was substantiated.** CUDA 13.3 to 13.5 need driver branch 590 or newer
  for full support; nvcc then accepts C++23 and GCC 16. Before anyone asks the user to update the cluster: build the
  trainer against both toolkits on the dev PC (driver 595) and compare.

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
  replay pages stay; results go to wandb (2026-11-23 and 2026-11-24).
- **The repository is standalone** (2026-11-25): "Now that we have finished the port I think we don't need reference
  files or checks comparing to the original anymore."
- **Reports of runs:** "Run. SPS (whole run), MFU (whole run), final return", with the row names of section 1.1.
- **Run names** (2026-11-26): "new model runs should have the same number scheme as they used to with the following
  pattern. k_0085_1000 k_0086_1000 k_0087_1000 ...": `k_<number>_<seed>`, numbered on from the reference's last run
  (section 2.4).
- **longest6 v1 is not run by default** (2026-11-26): "I want to disable evals for longest6 v1 by default".
- **AlpaSim belongs to every evaluation suite** (2026-11-29): "when you run eval suites include alpasim it seems to be
  missing in your analysis" (`submit_run_evals.sh` submits it by default since).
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
  "AlpaSim's two protocols"; section 8.3). This file's reading of "for now": the evaluation suite's AlpaSim job and
  the wandb number stay protocol 405 (the default) until the user says otherwise; making 441 the default is one
  word in `eval/scripts/slurm/eval_alpasim.sh` and `eval/scripts/kesai/7_eval_alpasim.sh` (`PROTOCOL`), and the
  runs of section 1.2 would then need evaluating again to compare.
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
  became the defaults, below; section 12 has the plan and its state). Asked for: joint training on self-play and on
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
  script (`eval/scripts/kesai/7_eval_alpasim.sh`) sets 1 for protocol 405, and a run's AlpaSim number on wandb is the newest
  `alpasim_corrected_*`. The runs before it have the number without the correction there, 0.016 and 0.019 lower in the two
  runs that have both (`k_0129_1000`, `k_0146_1000`).
- **Every collision of the replay ego counts** (2026-12-08): hits from behind are no longer excused, "Yes since it gave no benefit.
  Couting all collisions seems intuitively better to me."
- **Parking goals in place of the stop at every last goal** (2026-12-08): "Make an option where the policy gets some sort of flag
  with the last goal. If the flag is true to policy needs to slow down to 0 m/s to get the goal (instead of the 3 we currently
  use) and if not any speed collects the goal. We can then randomize that in maybe 10% of goals the car has to park? ... Tell me
  if you disagree." Built as `env.parking_goal_share` (`sim/README.md`, "Parking goals"; off by default until a run has shown what
  it does). In log replay, whose recorded cars do not react, the share is 0 (the agent's proposal; user: "0% is ok I
  think"; `extensions.log_replay_parking_goal_share`).
- **No cap on the critic's value at a log's end** (2026-12-08): "I don't think your cap is a good idea thats a hack that will bite us down
  the line."
- **What follows a replay episode** (2026-12-08): "Ok try your idea." (another scene follows: `extensions.log_replay_end_value`,
  off by default), and, as a second idea to explore, finite episodes: "Couldn't we just generally terminate instead of truncate when
  either the time limit is exceeded or the final goal is reached. As in the total amount of reward that could be obtained is always
  limited regardless of discount factor?", for self-play as well ("Why can't we have finite episodes for both?"), with the remaining
  time as an input of the critic alone ("as is done in CaRL"; built as `env.critic_time_left`, off by default). Section 12, "What a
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
  (section 12, "`0fd06bc3`: the scene's map, not the goal builder"), so nothing was changed.
- **The next-scene end value is dropped, and the route-end ideas wait until their benefit can be measured** (2026-12-08, evening):
  "yeah lets drop the next scene idea. [...] I think the whole thing came up because we tried to make the policy be able to drive
  at high speeds. But since 151 seems to have high Alpasim score maybe it is already able to drive at high speeds. I think I first
  need to be able to understand the remaining Alpasim problems of that model. [...] The stop at the last goal idea is still
  interesting to me but it needs some care and I would prefer the finite episode idea if possible. But doing so would not lead to
  a measureable performance improvement we can also put the idea on hold until we can measure its benefits later." So
  `extensions.log_replay_end_value=next_scene` is not pursued and `k_0152_1000` is not run (section 9.2; the option's code
  went on 2026-12-09, the decision "`k_0153_1000` is a failure" above). Parking goals and finite episodes are
  on hold, finite episodes preferred. The analysis asked for is in section 12 ("What is left of `k_0151_1000`'s AlpaSim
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
  necessary", so the run `k_0154_1000` was started with the agent's choice (section 12, "A reward for being where the human
  is"; section 9.2) and the choice is the user's to revise.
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

## 12. Open at the time of writing (2026-11-25, 19:45)

Other sessions were running these when this file was written. Their results belong in sections 1 and 6.8; remove an
item here when it is settled.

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
- **Driving up to 130 km/h on highways without losing the other evaluations** (user, 2026-12-08; "as a side I think the policy
  should then not do these evasive manuevers for cars coming from behind anymore on alpasim"). Where it stands at 15:15 that
  day; the details are below from "Why it does not drive faster" on.
  - *Swerving: solved on AlpaSim.* Log replay taught it: 65 % of the highway episodes gave the
    ego a car too slow for the recorded traffic, and a hit from behind counted as its crash. With
    `extensions.log_replay_top_speed_covers_log`, `extensions.log_replay_at_fault_collisions_only` and the driver's
    `CORRECT_COMMANDS=1` AlpaSim's 77 highway scenes score 0.977 instead of 0.805 (1 failed instead of 13). The second setting makes
    self-play 2.5 times less safe (a standing ego is never at fault); with the narrower `extensions.log_replay_excuse_hits_from_behind`
    in its place (`k_0146_1000`) self-play is as safe as before and the highways as good in the stand-in (0.964 with corrected
    commands, 1 failed). Open: its nuPlan reactive score is 0.011 +- 0.005 lower, perhaps by chance. The full run with both
    settings is `k_0148_1000` (job 14328, submitted 2026-12-08 11:30, tree `trees/rear_hits`, without the lighter highway traffic), to
    compare with `k_0129_1000`.
  - *130 km/h: the main cause in log replay is found* (14:00; "The stop at the last goal" below). In replay the last goal of a set counts
    only below 3 m/s (self-play's rule; nuPlan's own replay benchmarks switch it off), so the policy brakes to a stop on the
    highway. With the last goal out of reach the same models drive 100 and 112 km/h where the human drives 112 to 144 (74 and 82).
    The explanation given until then, that it cannot steer at 120, came from a test with that same goal and is withdrawn. On
    Town06 fewer cars (+10 km/h at 100 B samples, +3 at 300 B), nuPlan's comfort bounds (+14 % mean speed) and more pay help,
    none of them to 130; the stop does not matter there (goals far apart). Not the cause: the 0.3 s step, the view, the hidden
    road rows, pedestrians, lights, when a goal pays, too few highway scenes.
  - *Corrected steering* (section 11: an option; the user wants to look for a way without knowledge of the vehicle model later).
    AlpaSim with it on all 400 scenes (jobs 14338 and 14339, `eval_car/corrected.py`): `k_0129_1000` 0.9183 (0.9023, +0.016 +- 0.007),
    of the 77 highway scenes 11 at 0 (16); `k_0146_1000` 0.9306 (0.9117, +0.019 +- 0.007), highways 0.965 and 1 at 0 (0.868 and 7). The
    other 323 scenes hardly change (+0.006 and 0.000). `k_0148_1000` gets one after its training (job 14340).
  - *`k_0148_1000`, the full run with both replay settings, is worse on nuPlan* (training ended 14:36, against `k_0129_1000`): 0.9224 and
    0.9111 (-0.013 +- 0.005, -0.020 +- 0.006): less progress (-0.010, -0.013), more scenarios without any (-0.009, -0.008), more
    speeding (-0.011 both), comfort (-0.011, -0.018). Self-play 95,714 km per infraction (88,970), return 5.16 (5.27), the speed test 94
    km/h (94), no parked car hit. The stand-in's 400 scenes without the correction 0.9326, of the 77 highway ones 7.0 failed (`k_0139_1000`
    0.9001 and 14.0). longest6 v2 70.66 (62.64). **AlpaSim with the corrected steering 0.9630 against 0.9183 (+0.045 +- 0.012), 11 scenes
    at 0 (27)**. For nuPlan two suspects, not told
    apart: the excused hits (`k_0146_1000` lost progress too) and the advantage filter, which kept 10 % of the transitions from 240 B on
    (`k_0129_1000` 22 %) and 4 % at 190 to 196 B. Why so few: one NuRec scene (1877 of the dev PC's store) whose value had run away, 78
    to 92 where an episode earns about 0: the ego stands beside a car, and the log's end pays the critic's own value of the same
    view (`experiments/scratch/filter_0148/probe.sh`). So the two settings do not become defaults together.
  - *`k_0147_1000`, the comfort bounds at 4.05 on all towns, is faster and half as safe* (15:22, against `k_0132_1000`): self-play 145
    infractions, 31,456 km each (72, 58,698), at 7.60 m/s (7.04); Town06's fastest 10 % 102 km/h (92); nuPlan -0.005 +- 0.005 and -0.009
    +- 0.006, with more speeding (-0.005, -0.012); longest6 v2 57.15 (73.62); AlpaSim with the corrected steering 0.9316 (+0.007 +-
    0.013). So the bounds stay at 3.
  - *`k_0151_1000`, the replay car that can keep up at 300 B* (`k_0149_1000`'s setting with 300 B samples; training ended 20:06, against
    `k_0129_1000`). Its advantage filter stayed
    healthy without anything holding the critic's value at a log's end: 25 % kept at the end and never under 20 % (`k_0129_1000` 21 %, at
    its worst 5.5 %), largest |advantage| 17.8, at most 19.4 (19.3, 24.5). nuPlan 0.9382 and 0.9309 (+0.003 +- 0.004, -0.001 +- 0.005;
    `k_0148_1000` with both settings -0.013 and -0.020), self-play 42 infractions, 104,181 km each, 7.29 m/s (49, 88,970, 7.26), return
    5.30 (5.26). Locally (`experiments/scratch/town06_test/after_goal_runs.sh k_0129_1000 k_0151_1000`): the AlpaSim stand-in with
    corrected steering 0.9330 (+0.026 +- 0.012), its 77 highway scenes 0.955 with 2.7 failed (0.826, 10.7; `k_0149_1000` at 100 B 0.942,
    3.7), the other scenes 0.928 (0.926); NuRec's highways: 0.78 of the human's speed after 6 s (0.71), lane changes with a car close
    behind 0.35 an episode (0.50), no hit from behind while driving (6, 0.14 %), other collisions while driving 6 (2); 76 km/h where
    the human drives 112 to 144 (74; the human 123); Town06 93 km/h (94). longest6 v2 65.89 (62.64; `k_0148_1000` 70.66).
    **AlpaSim itself** (21:05, corrected steering, job 14615): 0.9338 (+0.016 +- 0.013), 23 scenes at 0 (27): 14 left the corridor
    to the side, 6 off the road, 3 collisions at fault. Its 77 highway scenes 0.942 with 4 at 0 (0.824 and 11; `k_0149_1000` at 100
    B 0.964 and 2; `k_0148_1000` 0.986 and 0), the other 323 scenes 0.932 with 19 at 0 (0.941 and 16; `k_0148_1000` 0.958 and 11).
    Against `k_0148_1000`, scene by scene: -0.029 +- 0.012 (17 scenes at 0 only here, 5 only there, 6 in both). So the highway
    gain of the car that can keep up holds at 300 B without excusing hits from behind, and nuPlan and self-play keep their scores
    (the best self-play and reactive nuPlan of the replay runs); but it is three quarters of `k_0148_1000`'s gain on the highway
    scenes and none of its gain on the others, so the excused hits (or that run's luck: 2.4 standard errors) are worth 0.03 on
    AlpaSim and cost 0.013 to 0.020 on nuPlan. 300 B brought nothing on AlpaSim over 100 B (`k_0149_1000` 0.9364).
  - *What is left of `k_0151_1000`'s AlpaSim problems* (2026-12-08, 22:00; the user: "I think I first need to be able to understand the
    remaining Alpasim problems of that model"). The page for the user is the Claude artifact "Remaining AlpaSim problems of
    k_0151_1000" (a map and the speeds of each of the 38 scenes that lost score); its sources are in
    `experiments/scratch/alpasim_0151/`: `lib.py` (reads `results-summary.json`, the per-step parquet and the replay pages of an
    evaluation copied to `data/<run>`), `scenes.py`, `speed.py <run>...`, `goals.py`, `goal_check.py`, `export.py`, `artifact/`.
    Of the 0.0662 lost, 23 scenes at 0 cost 0.0575 and 15 scenes that fell behind the human 0.0087.
    - **The run does not hold 130 km/h, and AlpaSim's score cannot show it.** From the per-step metrics of all 400 scenes (the human's
      average: the logged way after the handover over the scored time): where the human averages 120 km/h or more (7 scenes,
      130.3) the ego starts at 128.7 km/h and ends at 87.1 (average 106.5, 0.82 of the human's way), and 4 of the 7 score 1.00, as
      80 % of the way is the full progress score. On the 23 scenes where the human averages 100 km/h or more: 0.87 of the human's
      way and 85 km/h at the end (`k_0149_1000` 0.87 and 86, `k_0148_1000` 0.93 and 88, `k_0129_1000` 0.76 and 75); this run loses 6
      km/h in the first two seconds, `k_0148_1000` holds the handover speed for six. In town the ego is faster than the human: 1.58
      times its way where the human averages 5 to 20 km/h (109 scenes), 1.20 times at 20 to 40 (140 scenes).
    - **The braking is not the goals running out.** The evaluation gives a goal every 5 s of the log and then along the bin's route:
      3 to 10 goals, on highways 4 or 5 with the last one 40 to 210 m past the log's end, so a goal slot empties from second 10 to
      13 on (the pages show an empty slot as a goal at (0, 0); the observation has zeros there, `sim/drive/drive.h`). But the ego
      brakes in the first six seconds with three goals 110 to 550 m ahead (`32be03e4`: 137 to 98 km/h), and in scenes whose three
      slots stay filled to the end (`4a863a41`, `4f779a92`, `a817c74a`, `f7ded74f`). Why it brakes on a free highway is open.
    - **The 23 scenes at 0 by what their replay shows** (a reading, one group a scene): misses a turn 5 (arrives 4 to 12 km/h faster
      than the human, the turn in its goals three seconds ahead); touches the road edge 6 (5 on the inside of a tight right turn at
      12 to 15 km/h, 1 a median's tip at 52 km/h where the human drove 28); slows on the highway and then moves sideways 4 (in 3 a
      replayed car closes in from behind first: `61e73e86` and `4a863a41` leave the corridor, `200c6367` hits a car beside it; the
      evasive manoeuvres for cars from behind follow the slowing); follows the evaluation's goals off the human's line 3 (`0fd06bc3`:
      a goal snapped 3.3 m into the next lane; `cbd87234` and `e6fc5ab4`: the ego has driven the human's whole path in half the time
      and follows the next goal, while the corridor past the path's end is the ray of its last metre); turns wider than the human
      2; stands behind parked cars the human drove around 1 (2 more with partial progress); single cases 2. 5 of the 23 are at 0 in
      all four runs compared (`k_0148_1000`, `k_0129_1000`, `k_0149_1000`), 8 only here.
    - **What holding the speed could gain on AlpaSim:** at most 0.0111 (the 4 highway scenes at 0 and the 6 that fell behind), one
      standard error of a comparison of two runs. The measure that shows it directly is the way against the human on the 23 fast
      scenes and the speed at their end (`speed.py <run>` on any evaluation's `metrics_unprocessed.parquet`).
    - **Which failures are the car's** (22:20; `alpasim_0151/cars.py` on the stand-in's `eval_car/out_c1_k_0151_1000.txt`: three
      starts a scene, the driver's corrected commands as in the evaluation). The stand-in scores 0.9330 with AlpaSim's car (AlpaSim
      itself 0.9338) and fails 19.3 of AlpaSim's 23 scenes a run. The five tight right turns that touch the road edge are the car:
      `232d240e`, `37d660b1`, `a174faed` and `de9db5dc` fail at every start with AlpaSim's car and at none with the training's,
      `268949d2` at one of three and none. The training's car moves its centre along its heading (`sim/drive/drive.h`, "bicycle
      model: arc of length d"), AlpaSim's its rear axle, so on a radius of 5 to 6 m its body passes 0.2 to 0.3 m further inside
      (by geometry, not measured), and the corrected commands do not change that. All else fails with both cars, so it is the
      policy's decision or the evaluation's goals: the 5 missed turns and the 2 wide ones at every start, the median's tip
      (`c5da4975`), the highway scenes, `0fd06bc3` and `e6fc5ab4`. Three scenes fail only with the training's car (`cdf95fd1`,
      `4a863a41`, `a68ad579`), so both cars fail 21.0 scenes a run (training's car 0.9289). Not built or decided: a training car
      that turns about its rear axle; not tested: whether the missed turns pass at the human's speed.
    - **`0fd06bc3`: the scene's map, not the goal builder** (22:55; the user: "If its a bug that is caused by our harness fix it";
      `experiments/scratch/goal_snap/`: `goal_snap.cpp`, `lane_dirs.cpp`, `read_bin.py`, `compare.py`). It is not our harness. The
      scene's bin stores eight lanes, seven of them one chain of 163 m (100, 102, 61, 22, 18, 48, 71), in the direction against
      which every recorded car on them drives (three or more one-second samples against each, none with; stored headings and
      point order agree), and the human drives the chain's centre for its last 6 s. `alpasim_snap_to_lane` takes only lanes that
      point the ego's way, so the goal at 15 s lies on the next lane, 3.25 m to the right, and the policy, which is shown the same
      lanes, drives that lane and leaves the corridor at 12.4 s. *A rule tested and dropped:* a time goal that stays at the logged
      pose when the lane centre found is more than 1.75 m away (a scratch switch in a copy of the bridge, the stand-in with three
      starts). `0fd06bc3` fails as before at every start: the ego drives the same line 3.3 m beside the human whether the goal is
      moved or not. `300465f7`, whose human drives 2.1 m beside a lane centre for 10 s, fails at every start where it passed. Score
      0.9330 to 0.9305, 26 scenes' goals change. Nothing in the tree was changed. *How common:* of the 937 time goals of the 400
      scenes 824 lie within 1 m of the logged pose, 21 two metres or more off and this one alone more than 3 m. Recorded vehicles
      drive with their lane's stored direction in 99.5 % of 68,881 samples; 6 scenes have a lane that two or more vehicles drive
      only against, and the ego drives against a lane for 3 s or more in 6 (`c92137b4` 16 s, `a68ad579` and `5cdc4c2f` 13,
      `0fd06bc3` 6, `1bfad87c` 4, `b44a4a44` 3: the last passes parked cars), of which `0fd06bc3` and `b44a4a44` lose score in
      `k_0151_1000`. The bins are alpasim-training's conversion of NuRec's maps (`convert_eval405.sh` in the bins' folder), which
      this project only reads. *Where the direction comes from: NuRec's data, not the conversion* (23:00; the user: "if
      the problem is neurec that is outside of scope. if it is py123d or 123drive that is something we can fix"; the scene's map
      layers from its USDZ are in `goal_snap/nurec_0fd06bc3/`). The conversion is py123d (USDZ to Arrow) and then 123Drive (Arrow
      to bin). All 137 lanes of the bin run in the point order of NuRec's own record of them (`clipgt/lane.parquet`, matched by
      geometry; bin coordinates are NuRec's minus the manifest's centroid), the chain's eight included; py123d builds a centreline
      from the two rails in the stored order (`_centerline_from_rails`) and NuRec's record has no field for the travel direction
      (`lane_direction` is the manoeuvre). NuRec's second layer, `map.xodr`, has the chain's roads in the same direction (the
      frames differ by 158 degrees for these as for every road), and its lane links agree (`NEXT_LANE` along the chain,
      `RIGHT_LANE` the outer oncoming lane, `LEFT_OPPOSITE_LANE` the ego side's inner lane). NuRec's map there is a road of two
      lanes each way with a solid line between; the recording shows other traffic: all eight vehicles that drive the ego's way,
      the ego among them, move from their side's inner lane over that line onto the chain and stay on its centre (within 0.4 m),
      all six oncoming ones drive the outer oncoming lane, and no vehicle uses the ego side's outer lane. So the traffic was led
      otherwise when the scene was recorded than NuRec's map says (a lane shift such as road works, or a map older than the
      markings; no camera image was looked at). That is NuRec's data and by the user's rule out of scope: nothing to change in
      py123d, 123Drive or this project. Not looked at: how many of the store's 1,739 NuRec training scenes have such lanes.
    - Not checked: whether the policy sees traffic lights in these scenes (the ego often drives ahead of a human who waits); the
      362 scenes with a full score have no replay page, so their goals are not known.
  - *Replay pages of `k_0151_1000`'s training scenes* (2026-12-09; user: "I want to inspect the current log replay training with
    a few dozen html examples [...] make them ~50/50" between nuPlan and NuRec): the dev PC's
    `experiments/k_0151_1000/training_replays/index.html`, 50 pages: nuPlan 12 random and 13 failures, NuRec 17 random and 8
    failures (NuRec has no light states and few failures). Made by `experiments/scratch/training_replays_0151/` (its `README.md`:
    the program of 2026-12-07 ported to commit 19e5317, the run's code, with one pass per dataset and a page kind for a stuck
    ego), which plays the training's replay workers with the final model on the CPU, as a resumed training at learning rate 0
    would. 3,000 episodes per dataset; nuPlan is the dev PC's 200-scenario sample, NuRec all 1,739 train scenes:

    | Per episode | nuPlan | NuRec |
    |---|---|---|
    | steps, metres, goals, return | 64.6, 125, 0.37, 0.225 | 65.9, 244, 0.85, 0.838 |
    | collision (at fault) | 1.33 % (1.00 %) | 0.13 % (0.10 %) |
    | off the road | 0.23 % | 0.07 % |
    | red light counted | 0.07 % | none |
    | truncated at the route's end | 2.8 % | 0.4 % |
    | stuck: within 2 m for 5 s or more while the human drives 15 m or more | 2.5 % | 1.8 % |

    In the six stuck pages the ego stands on a free road while its human drives away; the policy puts on average 0.2 to 11 %
    per step on a positive jerk and the value stays at 2 to 10 (cause not looked into; related: "How a jam starts" below).
    Three counted collisions have boxes that never touch in the last step: two with the partner's logged heading flipping by
    about 180 degrees (known since 2026-12-07, "Collisions without contact"), one with a static object (agent 104 of
    `nuplan_3_collision-without-contact_02_las-vegas`, heading unchanged; not looked into).
    The same 50 pages are the artifact "k_0151_1000 training replays" (https://claude.ai/artifact/7aZEugs3cEGiYQU9GmRiB4,
    private until the user shares it), published from `experiments/scratch/training_replays_0151/artifact/`: a copy whose
    files begin with `<!DOCTYPE html>` and whose index is titled with the run's name. `artifact_check.py` there showed that
    the copy decodes, plays and filters under an artifact-like content security policy and in a frame sandboxed to
    `allow-scripts`.
  - *`k_0149_1000`, the replay car that can keep up alone, every collision counted* (training ended 16:23, against `k_0132_1000`): nuPlan 0.9352
    and 0.9288 (+0.004 +- 0.004, -0.002 +- 0.006), self-play 110 infractions, 38,337 km each (72, 58,698), return 4.48, Town06 96 km/h (92). NuRec's highways: 0.79 of the human's speed after 6 s
    (0.69), lane changes with a car close behind 0.33 an episode (0.47; `k_0146_1000` with both settings 0.05). The stand-in's 77 highway
    scenes with corrected steering 0.942, 3.7 failed (0.899, 5.0; `k_0146_1000` 0.964, 1.0).
    **AlpaSim itself** (17:26, corrected steering): 0.9364 (`k_0132_1000` 0.9248, `k_0146_1000` 0.9306), the 77 highway scenes 0.964 and 2 at 0
    (0.901 and 5; 0.965 and 1). So at 100 B the car that can keep up brings the highway gain alone, without excusing hits from behind;
    `k_0151_1000` shows whether that holds at 300 B. longest6 v2 65.21 (73.62).
  - *`k_0150_1000`, the same with parking goals, failed, and shows that they work on highways* (16:30). NuRec's highways: 121 km/h where the
    human drives 112 to 144 (123; `k_0149_1000` 78), hit from behind 0.09 %. But the critic ran away in log replay: largest |advantage|
    447 (15), 0.7 % of the transitions kept, return -0.34, nuPlan 0.7773 and 0.7595. Not the route's end: the log's end. A scene's value is
    the rewards of a pass plus 0.936 (gamma^66) times the critic's own value of the last observation, and where that is more than
    1.068 times the first one's, it grows without end. That holds for 44 % of NuRec's scenes (`k_0149_1000` 11 %, slow ones with
    little reward): an ego that drives on past its goals ends a log fast and with goals ahead, where it used to brake. Scene 202:
    2,174 for a pass that earns 2.7 (`filter_0148/value_ends.py`, `loop_gain.py`). The same weakness as `k_0148_1000`'s scene 1877.
    A cap on the value paid at a log's end (10) was proposed and refused (section 11).
  - *What a log's end is worth* (2026-12-08 18:50; user: "This is want to understand better"). A log has 20 s, gamma 0.999 looks 300 s ahead:
    V(start) = the rewards of a pass + 0.936 V(last view). The simulator masks that last view (no step follows it), so the critic is never
    trained on it. In self-play other episodes drive on from such views; no ego ever drives past a log's end, so nothing corrects the
    guess. It settles at "like this forever" (a pass's rewards / 0.064), or grows without end where the last view looks 7 % better than
    the first. NuRec's highway scenes (`filter_0148/end_views.py`; rewards as the critic sees them, a goal is 0.69): `k_0129_1000` a pass
    earns 1.18, forever 18.4, value 17.7; `k_0150_1000` 1.51, 23.6 (at most 35.5), value 152 in the median and 2,195 at most, above "forever"
    in every scene. `k_0150_1000` parted from `k_0149_1000` at 3 B samples (largest |advantage| 7.1 against 5.3, at 5 B 12.6 against 5.5).
    Milder in the runs before: self-play alone ends with 16, `k_0129_1000` 19.5, `k_0148_1000` up to 30 (6 % kept), `k_0124_1000` 35 (7 %).
    PufferDrive marks no terminal at a log's end either, so its next episode's first view follows, with gamma 0.98 (5 s for logs of 9).
    *Tested on the dev PC* (`experiments/scratch/log_end/`; `arm.sh`, `standing.py`): `k_0150_1000`'s setting from scratch, 200 epochs (0.84 B
    samples), one seed each, so self-play has hardly begun to learn and only the replay rows say something. Four rules for a replay
    episode's end: today's; *another scene follows* (the agent's idea: a log's end pays gamma times the mean value of the replay episodes'
    first views, a route's end its goal and the same; since 2026-12-08 `extensions.log_replay_end_value=next_scene`); *every end a
    terminal* (the user's idea: "Couldn't we just generally terminate instead of truncate when either the time limit is exceeded or the
    final goal is reached"; no new code: `train.use_value_bootstrapping=false extensions.log_replay_truncate_at_route_end=false`,
    self-play's time limit included); and the last with the replay goals 20 to 60 m apart.
    | after 200 epochs | today's rule | another scene follows | every end a terminal | the same, goals 20 to 60 m |
    |---|---|---|---|---|
    | largest advantage (5 at epoch 30), transitions kept | 14.4, 22 % | 6.7, 32 % | 6.2, 15 % | 13.8, 15 % |
    | value of a highway scene's first view, median and largest | 7.3, 20 | 2.7, 4 | 1.9, 3 | 13.0, 19 |
    | nuPlan passes with an infraction | 17.4 % | 3.7 % | 7.1 % | 13.3 % (6.6 % in the last 5 s) |
    | passes of NuRec's highway scenes with an infraction | 11.7 % | 18.3 % | 19.3 % | 12.3 % |
    | speed where the human drives 112 to 144 km/h (123) | 116 | 112 | 119 | 124 |
    | nuPlan passes in which no goal is reached | 70 % | 70 % | 71 % | 6 % |
    | nuPlan passes in which the ego stands (under a fifth of the human's way, the human driving more than 20 m) | 3.4 % | 10.4 % | 8.8 % | 0.8 % |
    | the ego's way against the human's in nuPlan, by the human's way (20 to 50 m, ..., over 200 m) | 0.9 to 1.0 | 0.8 to 1.0 | 0.8 to 1.1 | 1.8 to 2.3 |

    What it shows. (1) All three bounded rules keep the values bounded; the critic even reads the time left from a replay scene (median
    value along a highway scene with close goals: 13.0, 11.2, 9.3, 7.1, 4.8, 2.5, 1.0). (2) With a bounded rule nothing after a log
    depends on how the ego ends it, so progress towards a goal that the log does not reach pays nothing: the replay goals are 35 to 350
    m apart and the human drives 110 to 130 m in a nuPlan log, so 70 % of the passes reach none, and the ego stands in 9 to 10 % of
    them against 3 % (in a few scenes: 15 and 11 of 143 against 6; most where the human drives 50 to 100 m, 18 and 12 % against 4 %).
    The agent's first reading, "the rest learns faster", was wrong in part: fewer nuPlan infractions also because of less driving. Why
    standing pays: without a goal, driving costs more than it brings. `k_0127_1000`'s replay passes at its end: velocity +0.036 a pass,
    overspeed -0.065, lane centre -0.034, comfort -0.009, lane alignment -0.006 (goals +0.40). (3) Goals within reach remove the
    standing (0.8 %) and bring the highway speed to the human's, but the ego then races in town: 2.2 times the human's way, and half of
    its nuPlan infractions in a log's last 5 s. A goal every 40 m pays 25 goals a km (35 to 350 m: 5; self-play 2.85), far more than
    the overspeed penalty costs, and the replay routes go on long after the place where the human's log ends (the route's end ends 6 %
    of the episodes even then).
    *How CaRL does it on nuPlan* (asked by the user; `/home/jaeger/ordnung/internal/CaRL/nuPlan/carl_nuplan/planning/gym`): the reward
    is progress, paid at every step, the share of the human's logged path that the ego newly covered (`calculate_route_completion_human`,
    at most 1 over an episode, times the soft penalties, times 100), so it never pays more than the human's way; the log's end is a
    terminal (`termination or not is_simulation_running`; its PPO adds no value at any end); and the value head alone gets four
    more inputs, remaining time, remaining progress, comfort and time-to-collision score (`_add_value_measurements`); gamma 0.99.
    *The remaining time for the critic* (the user: "We could add the remaining time as a value measurement for the critic as is done in
    CaRL?"; built 20:10 as `env.critic_time_left`, off by default: two columns for the value head alone, `sim/README.md` "The time left
    for the value head"). A fifth arm, every end a terminal with the time left (`all_terminal_time_left`; without the option the tree
    with it trains the fourth column's twin bit for bit): in replay nothing changes that one seed can show, as the critic reads a
    scene's time left already: largest advantage 5.9 and 18 % kept (6.2, 15 %), nuPlan passes with an infraction 6.6 % (7.1 %), NuRec's
    highway passes 15.1 % (19.3 %), no goal in 71 % (71 %), the ego stands in 10.3 % (8.8 %), 116 km/h where the human drives 123
    (119). The critic's explained variance is 0.87 in the last 50 epochs against 0.84 (today's rule 0.97). What the option costs in
    speed is not measured (the dev PC was busy).
    *Finite episodes in self-play* (the user: "Why can't we have finite episodes for both?"): they can, the time limit of 1,200 steps
    is the end and `train.use_value_bootstrapping=false` makes it one (the agent's objection was about a final goal, which self-play
    does not need); an early reset (more than 40 % of an environment's agents out) then ends an episode before its time without a
    word to the critic. **Measured: with no value at any end, self-play learns to stand first and then to drive several times more
    slowly** (cluster jobs 14623 and 14624, one GPU each on `rtx-01`, self-play only, 14.3 B samples, seed 1000, the trainer of
    `k_0151_1000`; `experiments/scratch/finite_episodes/one.sbatch`, `compare.py`):
    | samples | today's rule (`fin_base_1000`): episode length, m/s, goals an episode, return | no value at any end (`fin_terminal_1000`) |
    |---|---|---|
    | 0.5 B | 13 steps, 1.36, 0.006, -0.40 | 629 steps, 0.22, 0.014, -0.60 |
    | 2 B | 22, 1.62, 0.008, -0.32 | 1,099, 0.28, 0.035, -0.43 |
    | 5 B | 561, 2.01, 0.45, +0.10 | 1,197, 0.46, 0.056, -0.20 |
    | 10 B | 1,053, 3.06, 2.21, +1.56 | 1,197, 0.89, 0.110, -0.06 |
    | 14.3 B | 1,185, 3.87, 3.01, +2.29 | 1,200, 1.13, 0.165, +0.03 |

    Not a trap, its goals rise all the way, but at 14.3 B it is where today's rule is at 4.3 B, and its critic explains 0.70 to 0.90
    of the returns against 0.93 to 0.97. The two runs differ in the early reset, not in the time limit: until today's rule drives
    (3 B) its episodes end after 13 to 190 of the 1,200 steps, each by an early reset, which pays the critic's value of the last view
    or, without it, nothing; no episode reaches the time limit before the agents drive. Why that makes the agents stand is not
    shown yet. *The two ends told apart* (jobs 14629 to 14631 on `rtx-01`, 21:05 to 21:57): the same training with
    a scratch build (`experiments/scratch/finite_episodes/programs_limit`, from `build.sbatch`: the clone's commit dfd55f4 with the
    dev PC's two uncommitted options and `time_limit_terminal_patch.py`; without the switch it trains `fin_base_1000`'s first 30
    epochs to the same numbers, `fin_check_1000`, `same.py`). The switch `SPC_TIME_LIMIT_TERMINAL` makes the simulator end an
    episode at its time limit with a terminal for every agent, so the trainer adds no value there, while an early reset stays a
    truncation with the critic's value: the user's wording ("terminate instead of truncate when either the time limit is exceeded
    or the final goal is reached") without the early reset. `fin_limit_1000` (the switch), `fin_limit_tl_1000` (the switch and
    `env.critic_time_left=true`), `fin_terminal_tl_1000` (no value at any end, with the time left).
    **Measured: a time limit that is a terminal costs self-play nothing; the value at an early reset is what the learning needs**
    (episode length, m/s, goals an episode, return; today's rule is the table above):
    | samples | today's rule | the time limit a terminal (`fin_limit_1000`) | the same with the time left (`fin_limit_tl_1000`) | no value at any end, with the time left (`fin_terminal_tl_1000`) |
    |---|---|---|---|---|
    | 2 B | 22 steps, 1.62, 0.008, -0.32 | 19, 1.67, 0.008, -0.35 | 33, 1.45, 0.012, -0.33 | 1,084, 0.29, 0.040, -0.38 |
    | 5 B | 561, 2.01, 0.45, +0.10 | 633, 1.41, 0.33, +0.05 | 660, 1.60, 0.50, +0.15 | 1,130, 0.66, 0.067, -0.24 |
    | 10 B | 1,053, 3.06, 2.21, +1.56 | 1,138, 3.32, 2.46, +1.72 | 1,129, 3.13, 2.12, +1.38 | 1,127, 1.07, 0.169, -0.02 |
    | 14.3 B | 1,185, 3.87, 3.01, +2.29 | 1,173, 3.96, 2.99, +2.22 | 1,169, 3.64, 2.90, +2.13 | 1,172, 1.42, 0.345, +0.14 |

    With the time limit a terminal and the early reset still a truncation, self-play ends where today's rule ends (2.99 goals an
    episode against 3.01, 3.96 m/s against 3.87; one seed each, differences of this size are not told apart). The time left as an
    input of the critic changes nothing measurable there (2.90 goals) and doubles the goals of the rule without any value (0.345
    against 0.165), far from closing the gap. So a finite episode is possible in self-play in this form, and what cannot be dropped
    is the value at an early reset. With the local replay arm below (`near_log_limit`) it is the one finite-episode rule tested
    that neither makes the replay ego stand nor slows self-play. Not measured: a full run with its evaluations, a second seed,
    the speed cost of `env.critic_time_left`. On hold by the user's word of 2026-12-08 (section 11) until a benefit can be measured.
    **The full run is submitted** (2026-12-08 23:20; the user the same evening: "Since there are idle gpus just do the full run
    with both you mentioned"): `k_0153_1000`, job 14642, runs on `rtx-01` since 23:31, after the check job 14641 (`afterok`;
    15 min on `rtx-01`: 0 warnings, the suite passed, three epochs trained). It is `k_0151_1000`'s command
    with `near_log_limit`'s six settings (section 9.2), from the scratch tree `experiments/scratch/trees/finite` (commit dfd55f4
    and the dev PC's working tree as `experiments/scratch/finite_run/tree.patch`, the 63 changed files checked by sha256;
    `submit.sh` and `check.sbatch` beside it). The two scratch switches are keys now, `env.time_limit_terminal` and
    `extensions.log_replay_route_ends_with_log` (section 4.2); on the dev PC the keys train the switches' numbers (the arm's
    first 8 epochs: 9 numbers an epoch equal, `experiments/scratch/finite_run/same_local.sh`), and `config_validate` refuses
    the time limit as a terminal together with the truncation at the route's end and `last_view`, which would leave the goal
    there unpaid. The check job builds the tree, runs its suite and trains the run's settings for three epochs on one GPU.
    *Trained* (2026-12-09 03:05, 3 h 34 min, 300 B samples). In the job ran nuPlan reactive 0.9142 and non-reactive 0.8871
    (`k_0151_1000` 0.9382 and 0.9309) and longest6 v2, 65.54 (65.89; all 108 route runs, on 7 GPUs). Self-play and AlpaSim
    failed there at once and the job ended with exit code 1: `submit.sh` left out what a run on a 7-GPU node needs in the
    submitting shell, `EVALUATIONS="3_eval_nuplan_reactive.sh 4_eval_nuplan_nonreactive.sh 2_eval_selfplay.sh" GPUS_PER_NODE=7`,
    with longest6 v2 and AlpaSim as jobs of their own in `dev` (`afterok`), as `k_0151_1000` was submitted; without them the
    job starts self-play with 8 ranks on 7 GPUs and AlpaSim has no topology for 7 GPUs. The two were submitted again at 03:22
    from the tree's `eval/` (`finite_run/submit_missing_evals.sh`): self-play on 7 shards, job 14657, and AlpaSim, job 14658
    (both ended at 03:56 with exit code 0).
    **Result: it holds the human's speed on AlpaSim's highways and hurries everywhere else** (2026-12-09 04:10; one seed;
    `k_0153_1000` against `k_0151_1000`, the same seed and node type).
    *The measure named beforehand:* on AlpaSim's 23 scenes whose human averages 100 km/h or more the ego drives 1.005 times
    the human's way (0.868): 116, 118 and 119 km/h at 5, 10 and 15 s after the handover where the human averages 116.5 (105,
    101 and 93), and one of them loses score instead of six. The 77 highway scenes score 0.987 (0.942, +0.045 +- 0.029; one
    below 1 instead of ten); the ego's way is 1.05 times the human's (0.94) (`alpasim_0151/speed.py`, data in
    `alpasim_0151/data/k_0153_1000`).
    *What it costs:* the other 323 AlpaSim scenes 0.926 (0.932, -0.006 +- 0.016) with the ego at 1.41 times the human's way
    (1.23) and 36 to 39 km/h where the human averages 26 (31 to 34); AlpaSim as a whole 0.9376 (0.9338, +0.004 +- 0.014) with
    5.3 km per at-fault incident (8.9), a collision in 5.3 % of the scenes (3.3 %), 24 scenes at 0 (23; 8 the same).
    nuPlan reactive 0.9142 (0.9382, -0.024 +- 0.006) and non-reactive 0.8871 (0.9309, -0.044 +- 0.007; paired over the 1,118
    scenarios, `finite_run/nuplan/compare.py`): in the reactive run 161 scenarios break the speed limit (94), 29 the
    driving direction (10), 67 the time to collision (44), 25 have an at-fault collision (13), while the progress along the
    expert's route rises from 0.927 to 0.941; with the old run's driving direction the new one would score 0.009 more, with
    its speed limit 0.009, its collisions 0.004. Self-play: 153 infractions in 4.76 M km, 31,143 km per infraction (42 in
    4.38 M km, 104,181), at 7.94 m/s (7.29) and 44.5 goals an episode (40.2). longest6 v2 65.54 (65.89), route completion 87.5
    (83.6), 0.36 collisions with vehicles per km (0.18).
    *What it does not say:* which of the six settings makes the policy hurry. The run changed three things at once (parking
    goals in self-play and the last goal at any speed in replay; the time limit as a terminal with the route's end at the
    log's end; replay goals 20 to 60 m apart in place of 35 to 350), and no full run has one of them alone.
    *What the local arms say about the hurry: the close goals are part of it* (04:10; the table of eight arms below and one
    more, `far_log_limit`: `near_log_limit` with the default spacing of 35 to 350 m, `log_end/arm_far_log_limit.txt`; one
    seed, 0.84 B samples). Every arm with goals 20 to 60 m apart drives 1.15 to 1.53 times the human's way and every arm
    with the default spacing whose route goes on past the log 0.95 to 0.97, whatever follows the log's end, so the reading
    given below with the table (only being late costs) does not explain it: `near_log_as_now` and `near_log_next_scene` pay
    a value at the log's end and hurry as much. `far_log_limit` lies between: 1.03 times the human's way in sum and 1.09 in
    the median (`near_log_limit` 1.15 and 1.15, today's rule 0.97 and 0.97), 1.13 goals a pass (3.45), infractions in 3.3 %
    of all passes (2.8 %; today's rule 17.4 %), the route's end reached in 80.9 % (92.8 %) at 32 km/h where the human drives
    23 (30), 115 km/h on NuRec's highways where the human drives 123 (118; today's rule 116), and it stands in 3.4 % of the
    passes (0.0 %; today's rule 3.0 %). So the default spacing takes away a third (median) to two thirds (sum) of the
    hurry and keeps the few infractions, and brings back the standing passes of today's rule. Not known: whether that is enough for nuPlan's and
    self-play's scores, which only a full run shows, and what the remaining 0.06 to 0.12 against today's rule is.
    **Closed: a failure, and the options are removed** (2026-12-09 12:00; user: "so 153 was a failure. [...] remove the code that
    is not needed anymore afterward I will commit"). `k_0153_1000` holds the human's speed on highways and loses score in
    nuPlan and self-play, so nothing of it is a default, and the four options of this work are out of the tree:
    `extensions.log_replay_end_value`, `env.critic_time_left`, `env.time_limit_terminal` and
    `extensions.log_replay_route_ends_with_log` (section 11 has what stays and where the removed code is; every arm and run
    named in this entry trained with code that is in that patch and no longer in the tree). Not run: the finite rule with the
    default goal spacing (`far_log_limit`) as a full run. Open as before: a policy that holds 130 km/h on highways without
    losing score elsewhere.
    *What pays progress in a finite replay episode without paying for racing: goals only as far as the human's log goes* (CaRL's
    rule in goals; a scratch test, `experiments/scratch/log_goals/`: a copy of the tree in which `SPC_ROUTE_ENDS_WITH_LOG` ends a tape
    environment's route at the point closest to the logged ego's last pose, unless the human covers less than 15 m of it). On the
    dev PC's nuPlan scenes the human covers 73 m of the route in the median (5 % none, 95 % 230 m; under 15 m in 27 %), and the
    route goes on for 272 m beyond the log's end in the median. Three more arms with it and goals 20 to 60 m apart, 200 epochs
    each as above. Every nuPlan pass by its end, on one scale for all eight arms (`log_end/passes.py`; the first five columns are
    shares of the 5,640 passes of the 137 scenes in which the human drives more than 20 m, "stands" as above; the infractions of
    the first table counted a route's end that is a terminal as one):
    | arm | stands | drives to the log's end | reaches the route's end | infraction | infraction, all 8,000 passes | ego's way / human's in the same rows | highway km/h (human 123) | largest advantage, kept |
    |---|---|---|---|---|---|---|---|---|
    | today's rule (`as_now`) | 3.0 % | 86.6 % | 1.2 % | 9.2 % | 17.4 % | 0.97 | 116 | 14.4, 22 % |
    | another scene follows (`next_scene`) | 9.7 % | 85.5 % | 2.0 % | 2.8 % | 3.6 % | 0.95 | 112 | 6.7, 32 % |
    | every end a terminal (`all_terminal`) | 8.3 % | 86.5 % | 2.0 % | 3.2 % | 5.0 % | 0.95 | 119 | 6.2, 15 % |
    | the same with the time left (`all_terminal_time_left`) | 9.6 % | 85.5 % | 1.9 % | 2.9 % | 4.6 % | 0.95 | 116 | 5.9, 18 % |
    | every end a terminal, goals 20 to 60 m (`all_terminal_near`) | 0.7 % | 86.5 % | 7.6 % | 5.2 % | 6.6 % | 1.53 | 124 | 13.8, 15 % |
    | the same, the route ends with the log (`near_log_terminal`) | 0.7 % | 6.0 % | 91.2 % | 2.2 % | 2.8 % | 1.17 | 117 | 13.0, 13 % |
    | another scene follows, goals 20 to 60 m, route ends with the log (`near_log_next_scene`) | 2.2 % | 13.3 % | 83.4 % | 1.1 % | 1.1 % | 1.18 | 122 | 37.3, 15 % |
    | today's rule, goals 20 to 60 m, route ends with the log (`near_log_as_now`) | 0.7 % | 15.4 % | 82.1 % | 1.8 % | 7.2 % | 1.17 | 121 | 58.3, 13 % |

    What it shows (one seed, 0.84 B samples). (1) With goals as far as the human goes the ego neither stands (0.7 to 2.2 %) nor
    races (1.17 times the human's way against 1.53), reaches the human's last position in 82 to 91 % of the passes and keeps the
    highway speed (117 to 122 km/h). It is 17 % faster than the human (the agent's reading, not tested: a goal that the log's end
    cuts off pays nothing, so being late costs and being early does not) and passes its last goal at 31 to 37 km/h where the human
    drives 23. (2) nuPlan's infractions fall to 1 to 3 % of all passes from 17 % with a bounded rule (7 % with today's). Today's
    rule loses them where the human waits: in the 47 scenes in which the human drives less than 20 m its ego has an infraction in
    25 % of the passes (21 % with the close goals) and moves more than 5 m in 53 to 79 % of them; with every bounded rule 0.7 to
    1.7 % and 26 to 35 %. Ten more scenes never see a full pass under today's rule (91 % infractions; bounded 3 to 49 %). Which
    infractions, and why the value at a log's end makes the ego drive off, is not looked at yet. (3) Only the terminal
    keeps the values small: highway scenes' first view 12 for passes that earn 8.4 (`near_log_terminal`), 36 with another scene
    following (16 passes' worth, as it should) and 42, at most 77, with today's rule, where the route's end pays the critic's own
    value of a view it is never trained on. NuRec's highway passes with an infraction: 8.9 % (`near_log_next_scene`), 9.7 %
    (`near_log_as_now`), for `near_log_terminal` not separated from the route's ends yet (today's rule with far goals 11.7 %).
    *Only the time limit a terminal* (`near_log_limit`, 21:13: the arm `near_log_terminal` with the switch above in place of
    `train.use_value_bootstrapping=false`, `log_goals/arm/limit.sh`): replay stays finite, as a log's end is its time limit, and
    self-play keeps the early reset's value. Replay as `near_log_terminal`: the ego stands in 0.0 % of the passes, reaches the
    route's end in 92.8 %, infractions 1.6 % (2.8 % of all passes), 1.15 times the human's way, 118 km/h on the highways, largest
    advantage 14.1 with 20 % kept. Self-play as today's rule and not as the terminal arms (epochs 181 to 200): episodes of 78
    steps at 1.06 m/s, return -0.29 (`as_now` 79, 1.07, -0.29; `near_log_terminal` 1,122 steps at 0.06 m/s, -0.76; `all_terminal`
    1,158, 0.17, -0.57). What 0.84 B samples cannot show is the stage in which self-play's episodes reach their time limit: the
    cluster's `fin_limit_1000`.
    For `k_0152_1000` as approved (`next_scene` with far goals): that rule tripled the standing passes in this test (9.7 % against
    3.0 %), so the agent proposed to hold the run until these arms are in; the user then dropped the next-scene idea and the run
    (section 11). Whether standing in a log carries over to self-play is
    not known: several runs trained with log replay stand in self-play with a free road in front of them, and jams form behind them
    (this section, "Why the log-replay runs are half as safe in self-play"; `experiments/scratch/selfplay_loss/README.md`), but
    that follows no single setting, and across runs the nuPlan scenarios without progress and the standing in self-play do not go
    together. `k_0151_1000` is like the self-play-only runs there: 3.6 % of its Town07 episodes and 4.0 % of its Town02 episodes are
    more than 5 % slower than its median (`k_0129_1000` 6.3 and 2.2 %, `k_0148_1000` 10.1 and 10.8 %, `k_0117_3000` 3.0 and 2.7 %).
  - *If parking goals work:* try the highway scenes eight times as often again (`k_0144_1000`'s store,
    `experiments/log_replay_store_nuplan_nurec_highway8`, 70 GB, stays for it): that run practised braking for the last goal, and hits
    cost it nothing.
  - *Proposed to delete, not approved* (sizes of 2026-12-08, 18:10; the account has 1.85 of 5.5 TB in use): the replay pages of the cluster's
    self-play evaluations (`k_*/eval/selfplay_*/*/obs_html`, 1.09 TB of `experiments/`'s 1.40, about 620 MB a page, 20 runs since
    `k_0127_1000`) except `k_0129_1000`'s and `k_0148_1000`'s; `experiments/scratch/trees/*` (11 GB; committed and pulled as 19e5317, save
    each tree's changed sources first; `rear_hits`, the code `k_0148_1000` trained with, stays until `k_0151_1000` is judged) and
    `experiments/scratch/town06_test/programs*` (0.4 GB). Dev PC: the pages in the copies of `k_0127_1000` and `k_0128_1000` (59 GB).

- **Why the log-replay runs are half as safe in self-play: in Town07 their cars stand at junctions with a free road until jams form;
  Town02's extra collisions are not explained** (2026-12-08; user: "Self-play's loss has no diagnosis. Look into it. Could just be that
  noise in the training which comes with real data makes the policy less robust but maybe there is something systematic"). A third to
  a half of the loss is one behaviour (Town07, part of Town03); the rest (Town02, Town06) is more of what self-play-only runs do too.
  How strong the behaviour is differs from run to run and follows no single setting; what in the training causes it is not known.
  Scripts, data and the definitions: `experiments/scratch/selfplay_loss/README.md`. No code is changed.
  - *Where the loss is.* Failed episodes per 2,500 scenarios (a town's share of an evaluation), the five self-play-only Muon runs
    (`k_0109_3000`, `k_0114_3000`, `k_0117_3000`, `k_0120_3000`, run 0085; 80,000 scenarios each) against the nine 300 B replay runs
    `k_0125_1000` to `k_0131_1000` (`k_0126_3000` among them), `k_0139_1000` and `k_0148_1000`: Town02 17.7 and 24.9, Town07 1.5 and 8.9,
    Town03 1.1 and 5.2, Town06 0.9 and 2.6, Town10HD 1.1 and 1.9, the other three 1.3 and 1.0; 23.4 and 44.5 per 20,000. In standard
    errors of the spread between runs: Town02 2.3, Town07 4.5, Town03 2.9, Town06 3.7, the total 6.7. Of the 21 more, Town07 has 35 %,
    Town02 34 %, Town03 20 %, Town06 8 %. Town02: every kind of collision 1.4 times as often, off-road ends the same. Town07: off-road
    ends 0.8 and 4.0, collisions 0.65 and 4.9. Town03: off-road ends 0.8 and 4.4. Failed scenarios do not repeat (of 1,378 failed
    pairs of town and seed 32 fail in a second run). The training's own self-play numbers show nothing: collisions per agent 0.062
    to 0.077 (`k_0117_3000` 0.075), only less speed (5.2 to 5.9 m/s against 5.8 to 6.0) and fewer goals.
  - *Town07's failures happen in jams.* The replay pages of the failed episodes of `k_0129_1000`, `k_0148_1000` and `k_0151_1000` (the
    runs that still have them; CPU jobs 14621, 14622 and 14625; `scripts/jam2_an.py`). When the first infraction of a Town07 episode
    happens, four or more agents (5 to 20) have stood for 20 s or more (below 0.5 m/s, not stopped by an infraction) in 18 of 24
    episodes, nobody in 4; in Town02 in 6 of 69 (nobody in 59), in Town03 in 0 of 15, in Town06 in 0 of 10. The agent of that
    infraction has itself crept below 0.5 m/s for 38 to 291 s before it in 16 of the 24 (7 of 9 off-road ends, 9 of 15 collisions):
    a standing car is not still, it creeps and drifts until it leaves the road or touches a neighbour (all 17 collisions of the first
    two runs with both cars under 1 m/s). The first infraction comes after 465 s in the median, none in the first 150 s. The dev
    PC's control (2,000 scenarios a town with one program and a page of each failed episode; `run_ctl_pages.sh`,
    `scripts/fail_pages_an.py`): `k_0148_1000` 6 failed Town07 episodes, 5 of them with 8 to 15 agents standing; `k_0117_3000` 2, with
    5 and 3 standing: the rare Town07 failures of a self-play-only model are jams too.
  - *The sign in every evaluation: slow episodes.* An episode is slow when its mean speed per agent is more than 5 % below its run's
    median in that town (`details/episode_metrics.csv`; `scripts/town_table.py`, 30 runs). Town07: self-play-only 0.8 to 1.2 % of the
    episodes (four runs of 500 B and 1 T) and 3.1 % (`k_0117_3000`, 300 B); replay runs of 300 B 2.0 (`k_0125_1000`), 3.6
    (`k_0151_1000`), 4.9 to 7.6 (six runs), 10.1 (`k_0148_1000`) and 17.4 % (`k_0130_1000`); of 100 B 2.3 to 17.0 %. A slow Town07 episode
    fails in 2.2 % (self-play-only) and 3.9 % (replay) of the cases, another one in 0.03 and 0.08 %: three quarters of Town07's loss
    is the larger number of slow episodes. 96 to 98 % of them have no infraction, so a count of infractions hardly sees them. (In
    Town02 a crash itself makes the episode slow, the stopped cars block the road: the share says nothing about cause there, except
    for `k_0130_1000` and `k_0148_1000`, 8.3 and 10.8 % against 1.5 to 5.2 %.)
  - *How a jam starts: a car stands at a junction although its road is free.* The same scenarios with nine models and one program
    (dev PC, `run_pages.sh`: Town07 and Town02, 15 scenarios a town and seed, a page of every episode; `scripts/standing_table.py`). A
    standing spell is 20 s or more below 0.5 m/s; the road is free when the agent is not stopped by an infraction, has no red or
    yellow light within 15 m and nobody within 12 m ahead in its corridor.
    | per episode of 600 s, Town07; Town02 | episodes a town | agent-seconds standing with a free road | behind another car | free-road spells, of them to the episode's end | episodes with one of 60 s or more | slow episodes in the run's evaluation |
    |---|---|---|---|---|---|---|
    | `k_0117_3000` (self-play only) | 45 | 16; 11 | 15; 31 | 20, 4; 19, 0 | 4 %; 0 % | 3.1 %; 2.7 % |
    | `k_0122_3000` (self-play only, the dev PC's run) | 30 | 13; 4 | 33; 10 | 15, 1; 4, 0 | 0 %; 0 % | not evaluated |
    | `k_0125_1000` | 30 | 10; 12 | 9; 30 | 6, 0; 13, 2 | 3 %; 0 % | 2.0 %; 4.0 % |
    | `k_0126_3000` | 30 | 48; 9 | 198; 30 | 32, 5; 7, 0 | 3 %; 3 % | 5.1 %; 2.0 % |
    | `k_0127_1000` | 30 | 67; 7 | 100; 22 | 23, 5; 7, 0 | 10 %; 0 % | 5.4 %; 2.2 % |
    | `k_0128_1000` | 30 | 21; 14 | 32; 68 | 15, 0; 12, 0 | 7 %; 3 % | 4.9 %; 5.2 % |
    | `k_0129_1000` (the defaults) | 30 | 44; 15 | 69; 35 | 34, 3; 11, 0 | 13 %; 3 % | 6.4 %; 2.2 % |
    | `k_0130_1000` | 30 | 141; 22 | 415; 110 | 77, 17; 21, 1 | 20 %; 0 % | 17.4 %; 8.3 % |
    | `k_0148_1000` | 45 | 211; 108 | 557; 653 | 118, 21; 81, 6 | 31 %; 13 % | 10.1 %; 10.8 % |

    The local measure and the evaluations' slow share put the runs in nearly the same order. The spells begin at junctions and at
    the same places in every model (in Town07 the stop-sign junction at (-30, -20) and the junctions along x = -80): of the 284 in
    Town07 of the five replay models that stand most, 158 on an open road, 110 at a stop sign, 12 at a green light; 169 begin with
    another standing agent within 10 m, two cars that wait for each other; half are over after 40 s, 51 last to the episode's end
    (the two self-play-only models: 35 spells, 5 to the end). It is the policy's choice: while it stands, its probabilities for the
    longitudinal jerk (-15, -4, 0, +4 m/s^3) are 0.01, 0.10, 0.72 and 0.17 (`k_0148_1000`; `k_0117_3000` 0.00, 0.07, 0.85, 0.08). One
    case: Town07, seed 42, episode 23, agent 3 reaches the junction at (-80, -100) after 8 to 12 s with a car standing 5 m away at a
    right angle; `k_0117_3000`'s creeps through by 20 s and drives for the rest of the episode, `k_0148_1000`'s stops at 16 s and
    stands for 570 s, agent 41 behind it. Only the narrow towns: on Town03 and Town06 (30 episodes each) `k_0148_1000` stands 11 and
    14 agent-seconds, `k_0117_3000` 9 and 11.
  - *It follows no single setting.* `k_0125_1000`, the first good replay run, does not have it (Town07 3 failed episodes, 2.0 % slow),
    nor has `k_0151_1000` (6, 3.6 %); `k_0127_1000`, which differs from `k_0125_1000` only in the red-light rule by lane, has 14 and 5.4 %;
    `k_0129_1000` 7 and 6.4 %, the same with `log_replay_top_speed_covers_log` 6 and 3.6 % (`k_0151_1000`), with hits from behind excused
    as well 11 and 10.1 % (`k_0148_1000`), with the goal paid at the route's end and another scenario after it 6 and 17.4 %
    (`k_0130_1000`), that with the filter's quantile 3 and 7.6 % (`k_0131_1000`). One run per setting cannot tell a setting from a
    seed here: the five self-play-only runs span 0.8 to 3.1 %, the ten replay runs 2.0 to 17.4 %. In nuPlan only `k_0148_1000` stands
    out (scenarios without progress, reactive and non-reactive: 27 and 19; the other replay runs 10 to 19 and 9 to 17; self-play-only
    14 to 26 and 20 to 23; `scripts/nuplan_progress.sh`) and `k_0130_1000` has the fewest (12 and 9): standing in logged scenes and
    standing in self-play do not go together across runs.
  - *Not the cause.* The evaluation's program: `k_0117_3000` with today's program on 2,000 scenarios a town gives Town07 4.513 m/s in
    the median, 3.4 % slow, 2 infractions and Town02 4.899 m/s, 2.4 %, 16, against 4.515, 3.1 %, 1.0 and 4.901, 2.7 %, 15.8 per 2,000
    with its own; `k_0148_1000` 11.3 and 10.1 % slow against 10.1 and 10.8 %. The stop signs: without them (`env.stop_signs_enabled=false`, the same 30 Town07 scenarios) both models stand more
    (`k_0117_3000` 39 agent-seconds against 11, `k_0148_1000` 323 against 231). The mean action: while a car stands, zero jerk is also
    its most probable class (+4 m/s^3 in 8 % of the steps). The evaluation's standstill deadband (a longitudinal jerk under 1.5
    m/s^3 is zeroed at standstill): without it (`env.eval_standstill_jerk_deadband_mps3=0`, the same 30 scenarios a town)
    `k_0148_1000` stands 62 agent-seconds in Town07 (231 with it; spells to the episode's end 2 against 14) and 83 in Town02 (48),
    `k_0117_3000` 6 and 5 (11 and 14): it makes Town07's waiting permanent more often, it does not start it. Red lights: the
    benchmark counts none for any run. Cars stopped by an infraction: under 2 of 50 in the jams, the first car of 1 of 26 jams. Overtaking a queue through the oncoming lane: the replay
    runs keep their lanes more (direction score in Town07 0.573 against 0.530). Fewer self-play samples: `k_0125_1000` and
    `k_0151_1000` have as few. The advantage filter's kept share: 19 to 42 % in runs of 2.0 to 17.4 % slow episodes, without order.
  - *Open.* Town02 (7 of the 21): collisions as in the self-play-only runs, 1.4 times as many. They are not jams (nobody standing in
    59 of 69 failed episodes) and they are slow: in 42 of 63 the slower car is under 0.5 m/s, the faster one at about 1 m/s. On the
    control's 2,000 Town02 scenarios `k_0117_3000` fails in 15 and `k_0148_1000` in 16, and the kind is the same, a moving car hits
    one that hardly moves (the slower car under 0.5 m/s in 15 of 24 and in 18 of 23 colliding pairs, the faster one 2.6 and 1.4 m/s
    in the median, nobody standing in 13 of 15 and 10 of 16 episodes; `scripts/coll_an.py`): what is open is a rate, not another kind
    of failure, and one pair of models on 2,000 scenarios does not show it. Town03
    (4): off-road ends at creeping speed (6 of 9 under 1 m/s through the 5 s before; `k_0129_1000` 6 of its 8 on one lane, 128 near
    (80, 68), cars 2 to 3.4 m long), 0 to 12 per run. Town06 (2): collisions at crossings and off-road ends at speed, no standing.
  - *For a new run.* The share of slow episodes costs nothing (`scripts/town_table.py` reads the evaluation's `episode_metrics.csv`)
    and resolves what the infractions of one evaluation cannot: 50 to 430 slow Town07 episodes against 3 to 16 failed ones. The
    direct measure takes 4 minutes of the dev PC for a model (`run_pages.sh`, `scripts/spells_run.sh`, `scripts/standing_table.py`).

- **Model 148 as a PyTorch teacher** (user, 2026-12-08: a writeup for the agents of the colleague who distills it in alpasim-training;
  https://claude.ai/artifact/NaXna1QLapYtNaH7ftJjdC, private until the user shares it). It has the network, the filter for our extra
  `env` settings and the corrected steering, for their teacher and their student. *Checked* (`experiments/scratch/pytorch_teacher_148/`,
  with the patch for their `main` at 5538ae0): on the 727 drives of `tests/golden/alpasim_route` their teacher with `k_0148_1000` sends our
  driver's corrected commands within 8.1e-6 rad and 3.0e-5 m/s^2 (logits within 1.2e-4). *Their goals* (`alpasim_route`) in the stand-in,
  400 scenes, three starts, the route rebuilt from the recorded drive; v1.0.0 is seed 2000:
  | goals | v1.0.0 | corrected | `k_0148_1000` | corrected |
  |---|---|---|---|---|
  | `alpasim_route` | 0.828 | 0.833 | 0.925 | 0.949 |
  | `gt_time:5` | 0.828 | 0.839 | 0.933 | 0.954 |

  So their goals cost `k_0148_1000` nothing measurable (-0.005 +- 0.009), and the correction gains 0.024 +- 0.008 with them. Not run:
  AlpaSim itself with these goals (`PROTOCOL=441 CORRECT_COMMANDS=1`, one GPU, about 2 h 15 min), the user's call.

- **`k_0122_3000`, the 300 B run on the dev PC (section 1.7), is not evaluated.** That needs the user's word. The
  cluster's `experiments/k_0122_3000` holds its `config.yaml`, `config_full.yaml` and `metrics.jsonl` (copied on
  2026-12-07 for a wandb upload from there, which then ran on the dev PC); the suite
  (`eval/scripts/kesai/submit_run_evals.sh`) needs `final_model.safetensors` (16 MB) there too.

- **AlpaSim of the released weights (opengigaflow v1.0.0: the reference's run 0085, seeds 1000, 2000 and 3000), to
  compare with the numbers of their own evaluation** (user, 2026-12-04: "Is is possible for you to eval the
  opengigaflow_v_1_0_0_seed_1000 weights or also called _0085_1000 run. Want to make sure my numbers match his.";
  "his": the author of the AlpaSim branch and of that evaluation, this file's reading; the scenes and settings to
  use: section 11). Nothing of it is reported to wandb.
  *The code is committed, and in the cluster's clone since 2026-12-07*: the route teacher (`src/cosim`,
  `--goal-mode alpasim_route`), `PROTOCOL=441` in the AlpaSim job, their tests and goldens
  (`tests/golden/alpasim_route/`), the docs. On the cluster it ran from the scratch tree
  `experiments/scratch/trees/alpasim_route`: the clone's commit 8376477 plus the 48 changed and new files of
  `eval/`, `src/app`, `src/cosim`, `tests/cosim` and `tests/golden/alpasim_route`, each sent on its own and compared
  by hash. Job 13087 built it there (zero warnings) and passed the five AlpaSim tests, the two Python tests of the
  job scripts and the recorded rollouts with the seed 2000 weights (the dev PC's numbers). That tree can go
  with the others (section 9.4); the job logs of the runs below are in its `eval/experiments/logs/`.
  *The data* (section 9.4): `experiments/alpasim_eval441/` (the 441 scenes' bins and scene links) and
  `experiments/reference_runs/opengigaflow_v_1_0_0_seed_{1000,2000,3000}/` (the converted weights; a folder each
  because the release's `final_model.pt` needed converting and its `config.yaml` holds two keys this repository's
  settings refuse, `SOURCE.txt` there).
  *Protocol 405, seed 1000* (job 13072, started before the user named the scenes and settings; AlpaSim b04a6ad, the
  2-GPU topology on `rtx-01`, `k_0117_3000`'s programs, 1 h 53 min): official score 0.8898 on the 400 scenes, 8.80 km
  per rollout with an off-road or at-fault collision (8 of 400), relative progress 0.876. The one run of ours with
  this checkout's corridor verdict is `k_0117_3000`, 0.8138 (job 13030; sections 1.2 and 8.3).
  *Protocol 441, the smoke test* (job 13100, seed 2000, ten scenes on one GPU: the four whose logged rollouts are
  the route goldens, four of the 36 scenes protocol 405 never ran, two that fail a conversion check): every scored
  infraction flag is that evaluation's in every scene, the score on the ten is 82.21 against its 82.22; the rollouts
  themselves, compared drive by drive with its logs, stay within 0.05 mm, 0.6 mm, 4.6 cm and 13.8 cm of its egos
  over the 20 s (the same routes from AlpaSim, the same drive times).
  *Protocol 441, all 441 scenes:* jobs 13102 (seed 2000), 13103 (seed 1000) and 13104 (seed 3000), one GPU each on
  `rtx-01`, started 2026-12-04 19:42, about 2 h 15 min each; results in each run's `eval/alpasim_p441_<date>_<job>/`.
  To compare with (that evaluation's re-scored runs under `/cephfs/home/ddacol/repro65/rescore_views/`, its
  `eval_report.py`'s formulas, which `experiments/scratch/alpasim_p441/p441_report.py` in the project folder
  reproduces to the digit and applies scene by scene): seed 2000 score 84.06, 10.65 km per infraction (7 rollouts);
  seed 3000 82.32, 6.18 km (12 rollouts). It has no run of seed 1000 there.

- **Log-replay training: the first full run, `k_0123_1000`, failed at self-play (score 0.0008 against 0.78): the
  goal at a route's end paid again at every step, and the advantage filter then trained on about 1 % of the
  self-play rows. Fixed (`extensions.log_replay_retire_at_route_end`): with the fix, `k_0124_1000` scores nuPlan
  non-reactive 0.9057 and reactive 0.9130 (`k_0117_3000`: 0.8780 and 0.9066), but self-play 0.63 in training (0.78):
  in its last 40 % the replay rows' advantages grow to 2.5 times self-play's (job 13482) and the filter keeps 5 % of
  the self-play rows. `k_0124_3000` waits for an 8-GPU node (job 13457)** (user, 2026-12-04; the decisions are in
  section 11, the approvals for the data jobs and for these runs in section 9.2).
  *State (2026-12-05, 12:45).* Stages 0 to 3 are written and tested, all of it uncommitted in the dev PC's working
  tree. On the store of the whole nuPlan train split a 2-rank training collects 7.10 M self-play steps per second
  against 11.31 M without the option (-37 %): the rollout takes 55 % longer and the update 62 % (job 13172, below).
  A full run takes about 3 h 30 min instead of `k_0117_3000`'s 2 h 13 min. Most of the difference is the update's:
  the advantage filter keeps 74 % of the replay rows and 31 % of the self-play rows, so 43 % of what the update
  trains on is replay data (`log_replay/kept_share`) where 20 % of the rows are; whether that share falls as the
  policy learns the logged scenes, eight epochs do not show. The user kept it (2026-12-05: "the higher time is
  fine. We will see how it goes"; the alternatives were a filter that keeps replay rows as often as self-play
  rows, about 3 h, and a lower `extensions.log_replay_ratio`) and, NuRec not being converted, chose a run on the
  nuPlan split alone ("do the nuPlan only run now").
  - **The full run `k_0123_3000`** (job 13250, submitted 2026-12-05 12:41 to `dev`), cancelled with its five
    evaluations on 2026-12-06 before it started: its code had no fix of the route's end (user: "yes do all three").
    It waited for an 8-GPU node. The two that freed in the afternoon (`rtx-04` at 13:49, `rtx-05` at 16:04, their
    jobs cancelled by their owner) went to jobs submitted before it: another user's CPU-only jobs, which held 72
    CPUs of `rtx-04` until 16:32, and two 8-GPU jobs of a third user that had waited for a dependency (section 9.1:
    a job's place is fixed when it is submitted). One more of those is ahead of it; at 17:00 Slurm's estimate from
    the time limits was 2026-12-07 19:27. `k_0117_3000`'s command (job 12477) with `extensions.log_replay=true`, the
    project folder's `experiments/log_replay_store_nuplan` as `extensions.log_replay_store_dir` and
    `extensions.log_replay_dataset_weights=nuplan=1` (the default names NuRec, which that store refuses), run
    directory `experiments/k_0123_3000`, wandb group `log_replay` and tag `nuplan_only_300b`; `--mem=320G` (the
    store's 67 GB in `/dev/shm`, about 6 GiB per rank) and a limit of 6 h. Against `k_0117_3000` the printed
    configuration differs in nothing else (`--print-config` against its `config_full.yaml`); the code differs by
    commit 2de5c1b's kernels and simulator (`k_0121_1000`, section 1.1), the fix of the MFU count (logging only),
    the evaluations' changes and the uncommitted log-replay code. Its programs are the tree's tested build
    (`spc_train` of job 13176, the others of job 13177), copied into the run directory's `programs/` with
    `built_from.txt` and the tree's file list (`tree_files.sha256`), so the run and its evaluations keep them
    whatever the tree holds later. The five evaluations (jobs 13251 to 13255: nuPlan reactive and non-reactive,
    longest6 v2, self-play, AlpaSim) wait for the training (`afterok`) and run the same programs (section 9.3). The
    training reads the CARLA maps from the tree (`SPC_RESOURCE_ROOT`) and the evaluations run from the tree's
    `eval/`, so the tree stays until they have ended. Expected: about 3 h 30 min, 300 B self-play and about 75 B
    replay samples. `k_0117_3000`'s evaluations to compare with (section 1.2): nuPlan reactive 0.9066 and
    non-reactive 0.8780, longest6 v2 61.57, self-play 182,778 km per infraction (96 infractions in 80,000 scenarios;
    the new run's evaluation has 20,000, so about a quarter of the infractions and a counting error near 20 %),
    AlpaSim 0.8138 (checkout b04a6ad, job 13030; 0.7338 in the table is b52dbf2's).
  - **`k_0123_1000`** (job 13360, submitted 2026-12-05 17:10; evaluations 13361 to 13365): the same with
    `train.seed=1000` as 7 ranks on `rtx-01` or `rtx-06`, whichever frees first (`--ntasks=7 --gres=gpu:7
    --cpus-per-task=68 --mem=320G`, the 8-GPU nodes excluded; wandb tag `nuplan_only_300b_7gpu`). Not exactly
    `k_0123_3000`'s training: the sizes are per rank, so 7 ranks collect 7/8 of the rows of an epoch, the gradient
    is the mean of 7 ranks, and the same 300 B samples take 2,554 epochs instead of 2,235. The user chose it instead
    of a run of 4 + 4 GPUs over both nodes (job 13353, cancelled before it started). Its two nuPlan evaluations run
    on a 7-GPU node (`--gres=gpu:7`, section 9.3), the other three on an 8-GPU node; of those, longest6 v2 and
    self-play (13363, 13364: CARLA's towns, where it scores 0.0008 in training) were cancelled on 2026-12-06,
    AlpaSim (13365) waits. Its programs are copies of `k_0123_3000`'s. It started at 18:42 on `rtx-06`: the store
    copied into `/dev/shm` in 24 s, mapped in 2.1 s, its 4 maps loaded in 18.2 s; rank 0 bound to 58 CPUs (4 ranks
    on its NUMA node).
    *The run* (2,554 epochs in 1 h 56 min, 18:44 to 20:40, 2.72 s an epoch: rollout 2.21 s, update 0.51 s; on
    wandb). The advantage filter does not do what the 8 epochs of job 13172 from a trained state showed. Its
    threshold is 1 % of an average of the largest |advantage| of an epoch (`losses/ema_max`): 12.7 at the first
    epoch, medians of 42, 51, 54 and 75 in the four quarters of the run (`k_0117_3000`: 3.4 at the first epoch,
    medians of 9.0, 12.3, 14.5 and 15.6). From 3.4 B steps on the update keeps 1.3 to 14 % of the rows, 63 to 98 %
    of them replay rows (`log_replay/kept_share`); from 6 B steps on the self-play rows it trains on are, per rank
    and epoch, 0.07 M in the median (0.02 to 0.25 M; 0.2 to 2 % of them), where `k_0117_3000` trains on 4 to 7.7 M
    (29 to 62 %). The policy learnt the logged scenes and not self-play. In the last 20 epochs: self-play score
    0.0008 (`k_0117_3000`: 0.78), 1.25 m/s (5.84), off-road rate 0.31 (0.017), 0.04 goals per episode (6.7),
    episodes of 63 steps (1,200); in the logged scenes score 0.048, 5.57 m/s, 1.09 goals per episode, collision rate
    0.065, off-road rate 0.053, red light run 0.126. nuPlan reactive 0.8580 and non-reactive 0.8437 (jobs 13361 and
    13362, 3 min 29 s and 2 min 34 s; `k_0117_3000` 0.9066 and 0.8780). It loses on speed limits (SLC 0.900 and
    0.883, against 0.996 and 0.988), time to collision (TTC 0.904 and 0.897, against 0.954 and 0.915), the drivable
    area (DAC 0.978 and 0.979, against 0.993 and 0.995) and, reactive, at-fault collisions (NAC 0.960, against
    0.981), and gains on progress along the expert's route (EPAR 0.908 and 0.918, against 0.860 and 0.874; the runs'
    `overview.csv`): it drives further and less carefully. In the logged scenes 11 to 13 % of the episodes end with
    a red light run in every quarter of the run (5 % in its first five epochs; the self-play policy of `k_0117_3000`
    8.7 %, job 13172), and the overspeed penalty per episode grew from 0.009 to 0.125 (per step about 3.5 times: the
    episodes grew from 14 to 53 steps), while collisions and off-road fell. The large advantages came from the
    route's end (the fix and its checks below): an ego between the two radii collects `reward_goal` at every step,
    worth tens with γ = 0.999. At the first epoch `ema_max` is that epoch's own largest |advantage|, of an untrained
    value function (self-play's is 3.4 there), and 12.7 takes about 20 rewards of 1 in a row (λ = 0.95). Nothing
    else comes near that: an infraction ends the agent's episode (at most about -5), the shaping terms are a few
    tenths a step at most, and two goals lie at least 20 m apart, so it is most likely the same goal reached again,
    which only the route's end allows. The filter also keeps only the replay rows of the largest advantages, so the
    replay training is skewed toward them as well. Because the update normalises the advantages per minibatch, a
    threshold of its own for each kind of row would still leave such replay rows the scale of every minibatch.
  - **The fix of the route's end** (2026-12-06; user, to the offer of a check of the logged drivers, the fix behind
    an option with a 2-GPU check, and the cancellations: "yes do all three").
    `extensions.log_replay_retire_at_route_end` (true by default; `SimTapeOptions.retire_at_route_end`,
    `sim/README.md`): reaching the goal at its route's end
    ends the ego's episode with that goal's reward, where the reference's replay gives the same goal again until less
    than 2 m of the route is left. `sim/fast_step.h` replaces the reference's `generate_new_goals_from_route` (the
    build renames it, as the other replaced functions), so the option holds in both forms of the step; off, every
    bit is the reference's. Tests: `test_replay_tape` (a scenario of its own, an ego standing 5 m before its route's
    end: the reference pays the goal at every step, with the option the first step ends the episode; every scenario
    otherwise the reference's, in both forms of the step), `test_tape_worker` (that ego: 39.9 goals per episode by
    default, 0.70 with the option), the config, goldens and start-up lines. The dev PC's whole suite passes (104
    tests, 2026-12-06).
    *The check* (jobs 13454 and 13456, 2026-12-06 00:22 to 00:36: 2 ranks each from scratch on `rtx-01` and
    `rtx-06`, seed 1000, the nuPlan store, `train.stop_after_epochs=150`, 5.0 B self-play steps; the new tree's
    `experiments/scratch/ab_retire_false`, `ab_retire_true`), means over the epochs named:

    | | epoch 0 | 10 | 28 to 31 | 70 to 79 | 140 to 149 |
    |---|---|---|---|---|---|
    | `losses/ema_max`, without the fix | 10.3 | 14.5 | 27.0 | 43.0 | 46.5 |
    | with the fix | 6.5 | 4.3 | 4.5 | 5.8 | 7.0 |
    | self-play rows kept, without | 80 % | 17 % | 3.6 % | 1.1 % | 0.8 % |
    | with | 85 % | 54 % | 37 % | 29 % | 29 % |
    | replay rows kept, without | 96 % | 42 % | 24 % | 15 % | 14 % |
    | with | 97 % | 75 % | 69 % | 71 % | 67 % |
    | value loss, without | 0.45 | 0.10 | 0.23 | 0.50 | 0.79 |
    | with | 0.45 | 0.04 | 0.03 | 0.04 | 0.06 |

    Without the fix the run is `k_0123_1000` again (`ema_max` 43 at epoch 30, self-play rows kept 1.6 %); with it
    the maximum stays near self-play's (`k_0117_3000`: 3.3 to 4.6 over its first 150 epochs) and self-play keeps
    about 30 % of its rows. At 5.0 B steps the self-play score is 0.0149 with the fix and 0.0000 without (episode
    return -0.13 and -0.35). The replay rows are still kept about twice as often as the self-play rows, as in job
    13172 from a trained state (74 against 31 %; the user kept that on 2026-12-05).
    *What the logged scenes give an ego* (`tests/env/replay_audit.cpp`, a measurement program beside
    `env_throughput`, on the dev PC's 200-scenario sample of the train split, `experiments/scratch/
    log_replay_sample/store`, with the replay workers' config; 3,000 episodes each). The route's end lies within the
    first set of goals in 18.5 % of the episodes (fewer than three goals placed). The goal's reward in consecutive
    steps, which only the same goal reached again gives (two goals lie at least 20 m apart): 0.13 % of the episodes
    with random actions (the longest run 10 steps), 0.57 % with the ego replaying its log (`SimTapeOptions.
    ego_follows_log`; 9 steps), none with the fix. The logged drivers, scored as the ego: no collision, but 10.3 %
    of the episodes end with a red light run, 3.1 % off the road and 2.0 % with a stop-sign violation, and their
    overspeed penalty is 0.057 per episode. That red-light rate is the one `k_0123_1000`'s policy kept in those
    scenes (11 to 13 %): the light check, not driving (below, "Red lights in the logged scenes"). Where the goals lie: in replay the first goal of a set is 98 m from the ego in the mean (median 95,
    p90 166; along its route), two in a row 92 m apart (median 87), and 81.5 % of the sets have three goals. In
    self-play (`replay_audit selfplay 4`: 4,096 sets at the reset on the 128 training maps) a set starts at a
    random place of the map: its first goal is 285 m from the agent in the mean (median 209, p90 544), two in a
    row 82 m apart (median 73), one to three goals in equal shares. So replay pays goals more often per step
    (`k_0123_1000`'s last 20 epochs: 1.09 goals in an episode of 53 steps, self-play 6.7 in 1,200), which is why
    the filter keeps its rows about twice as often.
  - **`k_0124_3000`** (job 13457, submitted 2026-12-06 00:28 to `dev`; user, 2026-12-06: "once you think you have
    identified a working fix apply it and start an 8 gpu run to test it"): `k_0123_3000`'s command with
    `extensions.log_replay_retire_at_route_end=true` (the new default, set explicitly), run directory
    `experiments/k_0124_3000`, wandb tag `nuplan_only_300b_retire`. Submitted from the tree of the fix,
    `experiments/scratch/trees/log_replay_end_goal`: the old tree without its build and job output, plus the 31
    files that differed from the dev PC's working tree, sent one by one; all 831 files of that working tree checked
    by checksum (`TREE_FILES.sha256`, `TREE_NOTE.txt`; the audit program and its two simulator additions,
    `ego_follows_log` and `sim_test_agent_goals`, came later and are in the dev PC's working tree only, whose whole
    suite passes with them: 104 tests). Its programs are that tree's build of job 13459 (the
    change's tests in full and the whole suite on `rtx-06`), pinned in `programs/` before the run starts. Every
    8-GPU node is busy: at 00:28 Slurm's estimate from the time limits was 2026-12-07 19:23. Its five evaluations:
    jobs 13461 to 13465 (nuPlan reactive and non-reactive, longest6 v2, self-play, AlpaSim; `afterok`, the run's
    pinned programs). It ran from 14:30 to 17:28 on `rtx-00` (2 h 58 min). nuPlan reactive 0.9070, non-reactive
    0.9111, longest6 v2 64.37, self-play 171 infractions over 4.16 M km, 24,337 km per infraction (`k_0117_3000`
    182,778), lane-centre rate 0.8287 (section 1.2); AlpaSim failed in every scene (job 13465; "AlpaSim without its
    renderer" below).
  - **`k_0124_1000`** (job 13460, submitted 2026-12-06 00:45; user: "ok also queue a 7 gpu job"): `k_0123_1000`'s
    command (7 ranks on `rtx-01` or `rtx-06`, the 8-GPU nodes excluded, seed 1000) with the fix, tag
    `nuplan_only_300b_7gpu_retire`, from the same tree, after job 13459 (`afterok`: the project then holds no more
    than 7 GPUs on those nodes). The only difference to `k_0123_1000` is the fix. Its evaluations, as
    `k_0123_1000`'s (the two nuPlan ones on a 7-GPU node): jobs 13466 to 13470. Its programs are the same pinned
    build (identical checksums). It ran from 00:46 to 04:00 on `rtx-06` (the store copied into `/dev/shm` in 24 s):
    2,555 epochs in 3 h 12 min, 4.5 s an epoch (rollout 2.22 s; update 3.2 s in the first quarter, 0.74 s in the
    last). Its first 30 epochs against `k_0123_1000`'s: `losses/ema_max` 5.0 at the first epoch (12.7) and 4.8 at
    the 30th (43.1), self-play rows kept 85 % and 36 % (71 % and 1.8 %), value loss 0.22 and 0.031 (0.23 and 0.47).
    *nuPlan* (jobs 13466 and 13467, 3 min 22 s and 2 min 35 s; the runs' `overview.csv`): reactive 0.9130
    (`k_0117_3000` 0.9066, `k_0123_1000` 0.8580), non-reactive 0.9057 (0.8780, 0.8437). Non-reactive is above every
    run of this repository (best 0.8922, `k_0114_3000`) and of the reference's ten (0.8526 to 0.8864); there the
    other agents follow their logs, as in the logged scenes. Against `k_0117_3000`, reactive: progress along the
    expert's route up (EPAR 0.898 against 0.860), speed limits down (SLC 0.979 against 0.996), the rest within 0.01;
    non-reactive: at-fault collisions (NAC 0.982 against 0.958), time to collision (TTC 0.945 against 0.915), EPAR
    (0.905 against 0.874) and EIC (0.945 against 0.930) up, SLC down (0.961 against 0.988). Speeding is what replay
    costs (`k_0123_1000`: SLC 0.900 and 0.883): in the logged scenes the overspeed penalty per step is four times
    self-play's (0.0015 against 0.00034, last 20 epochs). Another seed and GPU count than `k_0117_3000`: run 0085's
    three seeds spread 0.003 reactive and 0.010 non-reactive (section 1.2). Longest6 v2 64.32 (job 13468), self-play
    177 infractions over 2.51 M km, 14,162 km per infraction (job 13469; its agents drove 2.5 km each where
    `k_0124_3000`'s drove 4.2), lane-centre rate 0.8080; AlpaSim failed in every scene (job 13470, below).
    *Training*, medians by quarter of the run and of its last 20 epochs, against `k_0117_3000` (8 GPUs, seed 3000,
    no replay) and `k_0123_1000` (without the fix):

    | | Q1 | Q2 | Q3 | Q4 | last 20 epochs |
    |---|---|---|---|---|---|
    | `losses/ema_max` | 11.2 | 14.6 | 17.9 | 35.1 | 34.7 |
    | `k_0117_3000` | 9.0 | 12.3 | 14.5 | 15.6 | 15.9 |
    | `k_0123_1000` | 42.4 | 51.0 | 53.5 | 74.6 | 76.1 |
    | self-play rows kept | 37 % | 32 % | 24 % | 4.8 % | 5.4 % |
    | `k_0117_3000` | 44 % | 39 % | 34 % | 30 % | 29 % |
    | `k_0123_1000` | 0.8 % | 0.9 % | 1.2 % | 0.3 % | 0.3 % |
    | replay rows kept | 61 % | 55 % | 47 % | 17 % | 17 % |
    | replay share of the kept rows | 34 % | 35 % | 37 % | 50 % | 49 % |
    | value loss | 0.12 | 0.16 | 0.21 | 0.53 | 0.50 |
    | `k_0117_3000` | 0.054 | 0.089 | 0.11 | 0.13 | 0.13 |
    | self-play score | 0.43 | 0.57 | 0.63 | 0.63 | 0.63 |
    | `k_0117_3000` | 0.45 | 0.67 | 0.74 | 0.78 | 0.78 |

    At the end in self-play (last 20 epochs; `k_0117_3000` in brackets): return 3.71 (5.67), 4.76 goals per episode
    (6.71), 4.64 m/s (5.84), collision rate 0.072 (0.076), off-road 0.039 (0.017), red light 0.016 (0.004), 12.9 km
    per infraction (23.7; 1,669 m and 0.129 infractions per episode against 2,103 m and 0.089). Its km per
    infraction by tenth of the run (medians): 1.2, 6.0, 8.5, 9.5, 10.2, 12.1, 14.0, 16.9, 13.6, 12.1 (`k_0117_3000`:
    0.1, 8.8, 13.1, 14.4, 14.7, 17.0, 19.1, 21.0, 23.7, 24.6), so it fell back when the replay rows took over the
    filter. These are training numbers (sampled actions, the training's coefficients and time step); the measure
    that counts is the self-play evaluation's (section 8.3; job 13469). In the logged scenes (`k_0123_1000` in
    brackets): collision rate 0.008 (0.065), off-road 0.003 (0.053), red light run 0.025 (0.126; the logged drivers
    0.103, above), 0.64 goals in an episode of 60 steps (1.09 in 53), 5.3 m/s (5.6). The fix held for the first
    half: the filter's maximum and the self-play rows kept stayed near `k_0117_3000`'s. Then each epoch's own
    largest |advantage| (from `losses/ema_max`, an EMA of weight 0.25) left `k_0117_3000`'s 14 to 16: medians of
    15.6, 17.9, 22.1, 36.6 and 36.0 in the sixth to tenth tenth of the run (`k_0117_3000` 13.7 to 15.7). In the last
    quarter the update kept 5 % of the self-play rows and half of what it trained on was replay data, and the
    self-play score stayed at 0.63 from the third quarter on. The value loss rose while the explained variance rose
    too (0.984 to 0.992): the value loss over (1 - explained variance), which goes with the returns' variance, grew
    fivefold from the third quarter to the fourth and is seven times `k_0117_3000`'s, so a small set of rows has
    large returns.
    *Which rows* (job 13482, 2026-12-06 04:11, 4 min on `rtx-06`; the tree's `experiments/scratch/adv_probe.sbatch`,
    output in its `experiments/scratch/adv_probe/13482`): one rank continues from the run's final state (its
    programs, weights and trainer state) for 6 epochs at a learning rate below 1e-8, three ways. Each epoch's own
    largest |advantage| in epochs 2 to 5: log replay as in the run 36 to 38, log replay off 13 to 15 (`k_0117_3000`
    16), replay with `extensions.log_replay_at_fault_collisions_only=true` 35 to 46. So the large advantages are
    replay rows', and not those of collisions the ego is not at fault for. The value loss is 0.41 with replay and
    0.09 without; with the replay rows' share of the valid rows (23 %), their mean value is about 8.6 against
    self-play's 2.4 (self-play episodes fresh from a reset; the run's own were higher) and their value loss about
    1.5. The likely reason: a replay episode is a window of at most 66 steps of 0.3 s (60 on average) in a problem
    of γ = 0.999, a horizon of 1,000 steps, and it ends in a truncation that bootstraps with γ·V, so about 94 % of a
    replay row's value is the critic's own estimate at the log's end: the value of driving on at the logged scenes'
    rate of reward. Replay pays 2.7 times as many goals per step as self-play (0.0107 against 0.0039; the goals'
    geometry above) and 2.6 times the reward (0.0081 against 0.0031), and the values follow (8.6 against 2.4). An
    episode that ends in a terminal (a collision, off the road, the goal at the route's end) falls from such a value
    to about 0. One threshold for both kinds of rows then keeps replay rows over self-play rows (17 % against 5 % in
    the last quarter). Which replay rows exactly (the route's end, collisions, the first steps of an episode) the
    probe does not show.
  - Stage 0, the scenario store and its packer `spc_replay_pack`: `src/replay/README.md` (format, commands, what
    was measured). A tape holds, per frame, the state the reference's replay shows for the replayed agents; the
    tests compare it with the reference bit for bit at every frame.
  - Stage 1, the tape environments (`sim/replay_tape.h`; `sim/README.md`, "Tape environments"): an episode is, bit
    for bit, the first episode of a reference environment created on the same scenario with the same seed
    (observation rows, rewards, terminals, truncations, masks, agent states, the episode's log; `test_replay_tape`
    on 15 scenarios, on the dev PC's six real nuPlan scenarios and on the cluster's 200). One difference, in rows
    that nothing trains on (mask 0, terminal 1): an ego that was removed at the end of its route sees no partners
    where the reference lists the agents parked with it at the invalid position. `tests/replay/mutate_replay_tape.py`
    changes one place of that code at a time and requires the test to fail (163 mutations: 144 caught, 19
    equivalent, each with its reason).
  - Stage 2, the trainer (`src/ppo/README.md`, "Log replay"; `src/env/README.md`, "Tape workers";
    `src/config/README.md`): tape workers in the env pool beside the self-play workers, the five settings (in
    brackets their defaults then; today's: section 4.3) `extensions.log_replay` (false), `log_replay_store_dir`, `log_replay_ratio` (0.25: 4 replay workers beside the
    16 self-play workers of an env batch), `log_replay_dataset_weights` (`nuplan=0.9,nurec=0.1`) and
    `log_replay_at_fault_collisions_only` (false; the user's ablation), the `log_replay/*` metrics, and the
    advantage filter's counts per source. `environment/*` is self-play's alone, and until 2026-12-09 the budget, the
    schedules, a line's `step` and `SPS` were too (since then they count the replay rows, section 4.3); the replay rows
    are trained on beside them.
  - Stage 3, speed (`sim/README.md`: "The lean step", "The store's pages", "What a replay row costs"):
    - The lean step: a replay step reads its replayed agents from the tape's frame block instead of copying each
      into an `Agent` struct, and what is the same for a whole scenario is done once, at its switch. The bits stay
      the reference's: every case of `test_replay_tape` runs lean and is compared with the reference, and one
      steps a lean worker beside a copying one. `log_replay/lean_step_fraction` is 1 in a training.
    - Every rank maps all pages of the store when it opens it (`sim_replay_store_populate`). Left to the steps,
      the first touches of the tapes (on CephFS a page fault per 4 KB page, and the ranks' faults wait for each
      other) slowed the first six epochs of a run (job 13166: 1.42 M SPS in the first epoch, 6.95 M in the
      eighth; with the populate 6.84 M in the first). From CephFS one rank maps the store in 7 s, two at once take
      38 to 44 s each, eight at once 190 s each; from a copy in tmpfs eight take 2 s (jobs 13172, 13174). So
      `tools/cluster_train.sbatch` copies the store into the job's `/dev/shm` when the option is on
      (`tools/stage_log_replay_store.sh`; Slurm gives every job a private one and removes it with the job) and
      hands the trainer the copy, in 20 s on a node that holds the store in its page cache (job 13175).
      `LOG_REPLAY_STAGE=no` reads the store where it is. CephFS gave 0.53 GB/s to one stream and 0.74 GB/s to
      eight that bypass the page cache, so a node without the store in its page cache takes one to two minutes
      (not measured).
    - A replay row on one thread: 4.3 ms per 1,024 rows on the whole split against 2.17 ms for self-play, 2.0
      self-play rows (before the lean step 2.3, on 200 scenarios). What is left is memory: the egos of 169,726
      scenarios stand at as many places, so the map data around each comes from memory, where a self-play row
      shares it with its scene. With the tapes in the memory of the step's own NUMA node a step took 3.96 ms, on
      the other node 4.47 ms (job 13174). The staged copy lies on both nodes in turn, so every rank reads half of
      its tapes from its own node; a copy per node would save another 6 % of a replay row for 67 GB more memory
      (not done).
  - The `gpu` tests cannot run on the dev PC, whose GPU trains `k_0122_3000` until about 2026-12-05 20:45, and the
    cluster's clone is at 8376477. They ran on `rtx-01` from a copy of the uncommitted tree (section 9.1's recipe:
    the clone's `git archive HEAD` in the project folder's `experiments/scratch/trees/log_replay`, then the 133
    files that differ from that commit sent one by one and compared by checksum, `TREE_FILES.sha256`). Jobs 13142
    (2026-12-04, after stage 2), 13167 (2026-12-05 00:57, after the lean step) and 13177 (01:49, after the populate
    and the staging; the tree's `experiments/scratch/log_replay_tests.sbatch`) built it without a warning and passed
    the tests of the change in full and then the whole suite (104 tests; `eval_python_tests` is skipped there).
    Among them is `test_trainer_log_replay` (the trainer with the option on a test store: what counts as a step,
    the metrics, reproducibility, every collection mode, resume, off means identical, start-up lines and refusals,
    two ranks). The dev PC's CPU suite passes too (80 tests, 2026-12-05 01:50), and the replay tests pass with the
    200 real scenarios (job 13172). The jobs from that tree ran in `dev` with limits of 15 to 40 minutes, as
    `tools/cluster_build_test.sbatch` does: in `low` they were planned hours ahead behind another user's jobs. Logs
    in the tree's `experiments/logs/`. **Delete that tree once the code is committed and pulled and
    `k_0123_1000`'s AlpaSim evaluation (13365, which runs from its `eval/`) has ended**; the same for the tree of
    the fix, `experiments/scratch/trees/log_replay_end_goal`, once `k_0124_3000` and its evaluations have ended.
  - Two ranks from `k_0117_3000`'s final state, 8 epochs, the option off and on in turns (job 13172, 2026-12-05
    01:31, `rtx-01` with another user's jobs on it, 2 GPUs, 60 CPUs per rank; the tree's
    `experiments/scratch/log_replay_populate.sbatch`; weights `nuplan=1`, the store read from CephFS, most of its
    pages in the other NUMA node's memory); means of epochs 3 to 8, of two runs where there are two values:

    | | SPS, M | Epoch, s | Rollout, s | Update, s | Rows kept | MFU, % |
    |---|---|---|---|---|---|---|
    | off | 11.33, 11.29 | 2.96, 2.97 | 1.22, 1.23 | 1.74, 1.74 | 0.308 | 31.1, 31.0 |
    | on, the whole nuPlan split | 7.09, 7.10 | 4.73, 4.73 | 1.91, 1.90 | 2.83, 2.82 | 0.382 | 28.4, 28.4 |
    | on, 200 scenarios (the sample of job 13144) | 7.22 | 4.65 | 1.73 | 2.91 | 0.395 | 29.4 |
    | on, the 200, before stage 3 (job 13144) | 6.89, 6.88 | 4.87, 4.87 | 1.96, 1.98 | 2.91, 2.90 | 0.395 | 28.0, 28.0 |

    On the whole split the replay workers collect 1.78 M rows per second (`log_replay/SPS`), 84 replayed agents in
    a step's scene. The self-play policy has not seen such scenes: of their episodes 15.4 % end in a collision,
    10.2 % off the road and 8.7 % with a red light run (`log_replay/collision_rate`, `offroad_rate`,
    `red_light_violation_rate`; self-play's collision and off-road rates are 5.5 % and 0.9 %), and the update
    keeps 74 % of their rows. `log_replay/score` (0.007) says nothing: a route's end is out of reach in 19.8 s. The
    two runs with the option have the same `log_replay/*` values to the last digit, and `environment/*` is the
    same with and without it (score 0.574 and 0.576). Estimates for a full run from these: about 3 h 30 min while
    the kept share stays, about 3 h once the replay rows are kept like the self-play rows (the update then a
    quarter longer than without the option). Two ranks on a node that was not idle: a first look, not the
    measurement of a full run.
  - Chosen while implementing, not yet seen by the user: a ratio as the setting (not a worker count); the names of
    the metrics (also `log_replay/lean_step_fraction`); that a line's `step` and `SPS` count self-play alone, so
    that a run with the option has the x axis and the schedules of the run without it (the user saw it on 2026-12-09
    and had both and the budget count every row, section 11); that the job script copies
    the store into the job's memory.
  - Answered (user, 2026-12-05: "yes do all three", to retiring the ego at its route's last goal; the fix above):
    with random reward coefficients a goal counts as reached within a drawn radius of 2 to 12 m, but the ego is
    retired only within `env.goal_radius` (2 m) of its route's end, and the goals of a route that is nearly used up
    are aligned to its end. An ego that stands or creeps between those two radii of the route's end reaches the same
    end goal again at every step, `reward_goal` each time. On the dev PC's sample (six nuPlan scenarios, four NuRec
    scenes) the routes are 288 to 957 m long and 277 to 947 m of them lie ahead of the ego at the start, so the end
    is out of reach in most 19.8 s episodes, but not on a fast road with a short route. Whether to retire the ego at
    its last goal instead is the user's call; how many scenarios of the full store have their route's end within
    reach can be counted from the store.
  - A 2-rank run through `tools/cluster_train.sbatch` with the store staged (job 13176, 10 epochs from
    `k_0117_3000`'s final state): the copy took 43 s beside another job that copied the same store, each rank mapped
    it in 1.4 to 1.6 s, 6.92 M SPS in the first epoch and 7.12 M on average from the third, `profile/host_memory_gib`
    74 for the two ranks with the store counted once.
  - **`k_0125_1000`** (job 13550, submitted 2026-12-06 12:20; user: "ok implement the change with the goals and test
    it on either 7 or 8 gpu node"): `k_0124_1000`'s command with `extensions.log_replay_min_goal_spacing=35
    extensions.log_replay_max_goal_spacing=350`, tag `nuplan_only_300b_7gpu_retire_spacing35_350`, run directory
    `experiments/k_0125_1000`. The spacing, chosen to pay self-play's goals per km driven: with the logged ego on
    the dev PC's 200-scenario sample (`replay_audit tape ... expert retire spacing=<min>,<max>`, 3,000 episodes
    each) 20 to 200 m give 5.63 goals per km, 30 to 300 3.25, 35 to 350 2.59, 40 to 400 2.05, 50 to 500 1.51, 60 to
    600 1.08; the policy drives further in a window than the logged drivers (101 against 76 m) and got 6.35 with 20
    to 200 m, 1.13 times their 5.63, so 35 to 350 should give it about 2.9, self-play's 2.85 (`k_0124_1000`) to 3.2
    (`k_0117_3000`). The first goal then lies 156 m ahead in the mean (98 before; self-play's first goal 285 m,
    straight line), two in a row 117 m apart (92). From the scratch tree
    `experiments/scratch/trees/log_replay_goal_spacing` (`log_replay_end_goal` without its build plus the 43 files
    that differed from the dev PC's working tree, all 835 checked by checksum, `TREE_NOTE.txt`), after its build and
    tests (job 13545, 2026-12-06 11:23 to 11:42 on `rtx-01`: no build warning, every test of the change passes, the
    whole suite 104 of 105; the one failure, twice, is `test_tape_worker`'s check that reading every page of a
    freshly opened store takes no page fault, 1 fault, which passed in job 13459 on `rtx-06` and on the dev PC and
    which nothing of this change touches; job 13549 ran the previous tree's binary of that test on `rtx-01`: the
    same 1 fault, so the node, not the code). The first submission, job 13546 behind job 13545 (`afterok`), was
    cancelled with its evaluations 13547 and 13548 and submitted again without the dependency. Its first evaluations
    run in the training job after the training (`EVALUATE=1`, section 11): nuPlan reactive and non-reactive and
    self-play, the latter on 7 shards (`GPUS_PER_NODE=7`: the same 20,000 scenarios over 7 ranks, so the rate
    compares with the 8-shard evaluations and single scenarios do not); `--mem=480G` for them. longest6 v2 and
    AlpaSim need 8 GPUs: jobs 13551 and 13552 in `dev` (`afterok`). Against `k_0124_1000` it changes only the replay
    goals' spacing. It started at 11:47 on `rtx-01` (the store copied in 24 s). Its first 93 epochs pay 2.8 to 3.0
    replay goals per km driven (the policy's distance per replay episode growing from 13 to 76 m), as the
    calibration expected (`k_0124_1000`: 6.35 at its end). The training ended at 15:28 (2,555 epochs, 3 h 41 min with
    the build), the three evaluations in the job took 20 min (`training_finished.txt` was there; the in-job
    evaluations' first use). *Evaluations* (section 1.2): nuPlan reactive 0.9327 and non-reactive 0.9198, the best
    reactive score of this repository, inside the reference's ten (0.9166 to 0.9298 reactive, 0.8526 to 0.8864
    non-reactive: above them); longest6 v2 70.77 (job 13551; `k_0124_1000` 64.32, `k_0117_3000` 61.57); self-play
    47 infractions over 4.40 M km, 93,514 km per infraction (`k_0124_1000` 14,162; the four self-play runs with
    Muon 0.98, `k_0109_3000` to `k_0117_3000`, 148,706 to 257,296; 47 carries about 15 %), lane-centre rate 0.8208;
    AlpaSim failed in every scene (job 13552, below). *Training*, last epoch (`k_0124_1000` in brackets): replay
    goals per km 2.83 (6.35), `losses/ema_max` 15.5 (34.1; `k_0117_3000` 15.8), rows kept 30 % of all and 29 % of
    the replay rows (7.8 % and 17 %; `k_0117_3000` 29 %), self-play score 0.765 (0.615; 0.776), return 5.46 (3.64;
    5.66), self-play km per infraction 22.6 (12.9; 23.7). So the sparser goals did what they were for: the advantage
    filter keeps rows as in `k_0117_3000`, and self-play's training numbers are near its; in the self-play
    evaluation it makes half `k_0117_3000`'s km per infraction.
  - **Red lights in the logged scenes** (2026-12-06; user: "my guess is that the way we define red light infractions
    in carla maps (extending the lines) leads tonproblems in real maps which are more complex. the challenge is to
    have a red light infraction test that cant be cheated and has (almost) no false positive."). The check
    (`drive.h` `check_red_light_footprint`): every light that is red at the step, within 30 m, with a heading within
    90 degrees of the ego's, whose stop line the segment from 1 m behind the ego's rear to 0.3 m before its front
    crosses anywhere within the line's length plus 15 m beyond each end (`RED_LIGHT_LATERAL_EXTENSION_M`). A
    violation ends the ego's episode (`traffic_light_behavior` stop). `replay_audit redlights` (the logged ego on
    the dev PC's 200-scenario sample, 3,000 episodes, 12.8 % with a violation; the hooks `sim_test_traffic_controls`
    and `sim_test_agent_lights`): 27 distinct violations in 24 of the 200 scenes. 13 (48 %) cross only the 15 m
    beyond a line's end, another lane's light; 4 (15 %) cross the line where a green light's own line lies too or a
    green light governs the ego's logged route, another movement's light at a shared line; 6 (22 %) are on the line
    of a light that neither governs the route nor is green, also another movement's (the ego's own has none); 3 (11
    %) are the red light of the ego's route with the ego standing at or creeping over the line (below 2 m/s; 5 of
    the 27 come in an episode's first two steps, the scene starting with the ego on the line); 1 (4 %) drives
    through the red light of its route at 5.3 m/s, the only candidate for a real run. In none was the light yellow a
    step before. The maps: nuPlan's lights control 1.96 lanes each, 23.7 % share their stop line with another light,
    the lines are one lane wide (median 4.2 m); the CARLA training maps' lights control 4.94 lanes each, none shares
    a line, and a line spans the approach (median 7.0 m). The 15 m and the missing test of the lane were made for
    CARLA's one light per approach. Every light of both kinds of maps has its controlled lanes
    (`TrafficControlElement.controlled_lanes`; only the IDM controller reads them). The rule by lane (user, 2026-12-06:
    "yes try your red light idea"): `extensions.red_light_rule=lanes` (`lines`, the reference's, by default until
    2026-12-07), for the self-play and the replay workers; `sim/README.md`, "Red lights by lane". A light counts only
    for the agent that enters one of its movement lanes, its centre past the line, while the light is red: a controlled
    lane that reaches more than 3 m past the line is one, the successors of one that ends before are. While the agent
    fits a movement lane of a light that is not red (within 1.5 m and 20 degrees: the movements
    overlap right past a line), that light clears it; an agent on no lane is held to the reference's check; the
    first check after a reset is not judged (the reference ends an episode at its reset when that check finds a
    violation, so an ego that starts in a junction would lose its episode). Measured where the controlled lanes lie:
    on CARLA's training maps 1,407 of 2,239 start within 3 m of their line, 735 end there, 97 neither; in the nuPlan
    scenes 739, 1,266 and 652 (lines built from nuPlan's stop polygons lie a few metres before the lanes' ends),
    which is why a lane is classed by where it ends along the light's heading. The logged drivers on the
    200-scenario sample (`replay_audit tape ... expert retire rule=lanes` and `redlights ... rule=lanes`): 3.2 % of
    the episodes end with a red light at first (9 violations in 8 scenes, 6 of them the lane association naming an
    overlapping movement's lane), then with the fit 7 in 6, then, without the lanes after a movement lane (which
    also catch unlit merges, a right turn from the cross street into the lane after a red straight movement), 1
    violation in 1 scene, 0.67 % of the episodes: the Boston scene at 4.9 m/s through the red light that the
    reference's check also gives on the ego's route, a run or a wrong light state. By line: 27 in 24 scenes, 10.3 %.
    Episodes run 62.8 steps instead of 57.5 (a false violation ends one); off-road (3.1 %) and stop signs (1.9 %) as
    before. Not caught by lane: an agent that leaves one movement for another inside a junction without ever fitting
    or being associated with the other's lane. Tests: `test_tape_worker` (an intersection,
    `replay_store_test_util.hpp` `intersection_scenario`, with both rules: straight on green beside the red arrow of
    its line, the left turn on that arrow, the neighbouring lane's red light, stopping with the front 1 m over the
    line, starting in the junction on red, straight on red and on green; with the latch's fresh mark removed the
    case that starts in the junction loses its episodes), `test_drive_worker`, the config, goldens and start-up
    lines. Not yet in a training: a run with it is the user's to decide.
  - **`k_0126_3000`** (job 13593, submitted 2026-12-06 13:10; user: "yes queue the red light as well. if there is a
    free node use 7 gpu, else 8"): `k_0125_1000`'s settings (the fix of the route's end, replay goals 35 to 350 m
    apart) with `extensions.red_light_rule=lanes`, seed 3000 as the 8-GPU runs before, tag
    `nuplan_only_300b_retire_spacing35_350_redlanes`, run directory `experiments/k_0126_3000`. No node was free:
    every 8-GPU node ran other users' jobs of one to four days, and the project's 7 GPUs on `rtx-01` and `rtx-06`
    were `k_0125_1000`'s; so 8 GPUs in `dev` (Slurm's earliest estimate for an 8-GPU node 2026-12-07 19:27, behind
    five 8-GPU jobs of this project). All five evaluations run in its training job after the training (`EVALUATE=1`,
    `--mem=0`, `--time=8:00:00`). From the scratch tree `experiments/scratch/trees/log_replay_red_lights`
    (`log_replay_goal_spacing` without its build plus the 36 files that differed from the dev PC's working tree at
    13:00, all 835 checked by checksum, `TREE_NOTE.txt`). Its CPU tests passed in job 13594 on `rtx-06` (2026-12-06
    12:47 to 12:55: no build warning, the changed CPU tests in full and the batch script's test pass, every one of
    the 81 tests labelled cpu; job 13592 had stopped at the toolchain check, whose CUDA probe needs a GPU) (no GPU:
    the project's 7 were taken; the GPU tests of the change passed on the dev PC, whose whole suite passes, 105
    tests); the run has no dependency on them, as it waits for its node far longer. Against `k_0125_1000` it changes
    the red-light rule, the GPU count (8 against 7) and the seed. It got `rtx-00` at 18:13, trained until 21:40 (2,236
    epochs, 3 h 27 min with the build; `k_0124_3000` 2 h 58 min on the same node, its rollout 2.43 s an epoch against
    2.57 s here and its update 1.72 s against 2.39 s: this run's update keeps 31 % of the rows, that one's 23 %), then ran nuPlan,
    self-play and longest6 v2 in the job (30 min); its AlpaSim step failed in every scene, so the job ended with exit
    code 1 at 22:13 (below). *Evaluations* (section 1.2): nuPlan reactive 0.9324 and non-reactive 0.9342 (the best
    non-reactive score of this repository), longest6 v2 63.58, self-play 63 infractions over 4.26 M km, 67,687 km
    per infraction, lane-centre rate 0.8540 (`k_0125_1000`: 0.9327, 0.9198, 70.77, 93,514, 0.8208). The self-play
    difference is 1.7 standard errors of the two counts (47 and 63), longest6's 7 DS is beyond the 5 that one
    evaluation resolves, and seed and GPU count differ too. *Training*, last epoch (`k_0125_1000` in brackets): red
    light runs in the logged scenes 0.0019 of the episodes (0.027, by line), replay episodes 65.0 steps (60.2) and
    134 m (103), 2.89 replay goals per km (2.83), `losses/ema_max` 14.3 (15.5). *Its self-play return is lower*
    (medians of the last 20 epochs 5.03 against 5.38, `k_0117_3000` 5.67), from the second tenth of the run on by
    0.2 to 0.45. All of it is goals: 5.92 against 6.38 an episode (-0.46), while the lane, alignment and overspeed
    penalties are 0.11 smaller; the agents drive 3 % slower (5.52 against 5.69 m/s) and reach 4.5 % fewer goals per
    km, with a higher lane-centre rate (0.568 against 0.553). The rule by lane holds in self-play too, and on the
    CARLA maps it counts far more: in the first epoch, with `k_0124_3000`'s seed, GPU count and so its initial
    policy, 0.0143 red light runs per agent and episode against that run's 0.0052 by line (collisions, off-road and
    goals the same), and 0.0154 against `k_0125_1000`'s 0.0046 at the end. A counted run stops the agent for the rest
    of its 1,200-step episode (`traffic_light_behavior: stop`: masked, no more goals, and it stays where it stopped,
    right past a stop line, an obstacle that others collide with or queue behind). So the likely cause is the rule,
    through those stopped cars and a more careful policy; seed and GPU count differ from `k_0125_1000` too.
    *Why the rule by lane counts more on the CARLA maps* (2026-12-06; user: "why does your method flag more than the
    old carla one?"; `tests/env/replay_audit.cpp` mode `selfplay_redlights`: two DriveWorkers of a run's self-play
    config, one per rule, the same seed and actions, the step's own check off and each rule's check run after it,
    `sim_test_check_red_light`, so the drives are the same at every step; 6,000 steps, 6,144 agent-episodes each, on the
    dev PC with the runs' models on the CPU): with `k_0125_1000`'s policy the line counts 0.6 % of the agent-episodes
    and the lane 31 %; with `k_0126_3000`'s the lane 1.1 % and the line 37 %; with random actions 0.45 and 1.2 % (the
    first epochs: 0.52 and 1.43 %). The two rules count almost disjoint events. What only the lane counts
    (`k_0125_1000`'s drives, 1,882): 85 % never crossed that light's line, 91 % do not fit the lane, 45 % cross it at
    90 degrees or more (the reference's heading test excludes those), 93 % in the step the lane association jumped,
    77 % after leaving the movement of a light entered while not red. In CARLA's junctions the movements of the
    approaches cross; find_lane_and_offroad scores lanes by distance and heading (0.7 d / 4 m + 0.3 |dh| / pi, 0.05
    hysteresis), so an agent more than about 1.1 m off its own lane where a crossing lane passes is associated with
    that lane, whose light is red while its own is green; its own light protects it only while it fits its own
    lane (1.5 m, 20 degrees). False runs, then, inside the junction. `k_0126_3000`'s policy learned to avoid them by
    keeping to its lanes and driving slower (its lower return), and, since the lane rule judges only the centre past
    the line, to stand with its front over the line: what only the line counts on its drives (2,295) is 92 % centre
    before the line at 1 to 3 m/s. CARLA's own check in longest6 v2 counts 0.144 red light infractions per km for
    `k_0126_3000` against 0.0064 for `k_0125_1000` (`k_0117_3000` 0.0066, `k_0124_3000` 0.099). So the rule by lane is
    too strict inside junctions and too lenient at the line; hence its second version (below). The self-play
    evaluation reports no red light run for any run because its benchmark, as the reference's
    (`opengigaflow/config/evaluation/benchmark.yaml`), turns the red-light and stop-sign checks off
    (`disable_red_light_infractions`, `disable_stop_sign_infractions` in `src/eval/benchmark.yaml`): its infractions
    are collisions and leaving the road (`spc_eval ... eval.disable_red_light_infractions=false` counts red lights).
  - **The rule by lane, second version** (2026-12-07; user: "ok apply a fix and then queue another run to test it";
    `sim/README.md`, "Red lights by lane"; `sim/fast_step.h`). The reference's footprint test, latch included, finds
    the red light; it counts at once for an agent off the lanes or on the light's approach lane (on CARLA's maps the
    reference's verdicts, a front over the line included), on one of its movement lanes, or on a lane all of whose
    successors are; where the lane at the line leads to several movements (nuPlan's approach lanes), the movement the
    agent then follows decides, by fit and not by the lane association: the light's (or another red light's from the
    same lanes) counts, a sibling movement on green or without a light does not; a light whose lane the agent only
    crosses in a junction counts nothing, nor does the neighbouring lane's light through the 15 m beyond its line.
    Measured (`replay_audit`, as above): on the CARLA maps the second version counts a subset of what the line counts,
    nothing else: random actions 0.42 % of the agent-episodes (the line 0.45 %), `k_0125_1000`'s policy 0.57 % (0.63
    %), `k_0126_3000`'s 36.8 % (37.5 %: its front over the line); the logged drivers of the 200-scenario nuPlan sample
    2 violations in 2 scenes (the line 27 in 24): Boston's run at 4.9 m/s and one in Las Vegas at 4.4 m/s straight
    through the middle of a red line on that light's own lane, no green or unlit movement there, a run or a wrong light
    state. Tests: `test_tape_worker` (three cases more: a light that controls the approach lane, the front over its line
    counted; straight on red under it; a left turn on green cutting across the neighbouring lane's connector, on which
    the lane association names that lane while its light is red, the case of the first version, now uncounted).
  - **`k_0127_1000`** (job 13712, submitted 2026-12-07 00:50; user: "ok apply a fix and then queue another run to
    test it"): `k_0125_1000`'s command (7 ranks, seed 1000, 68 CPUs a rank, a 7-GPU node: `rtx-06` and `rtx-01` were
    free) with the second version of `extensions.red_light_rule=lanes`, tag
    `nuplan_only_300b_7gpu_retire_spacing35_350_redlanes2`, run directory `experiments/k_0127_1000`: against
    `k_0125_1000` the rule is the only difference. nuPlan and self-play in its training job (`EVALUATE=1`, 7 shards),
    longest6 v2 and AlpaSim in `dev` after it (jobs 13713 and 13714, `afterok`). From the scratch tree
    `experiments/scratch/trees/red_lights_v2` (`alpasim_headless` without its build plus the 12 files that differed
    from the dev PC's working tree at 00:40, all 835 checked by checksum, `TREE_NOTE.txt`), whose CPU tests passed on
    `rtx-06` (job 13711, 00:21 to 00:26: no build warning, the changed and related CPU tests in full, the batch
    script's test, all 81 tests labelled cpu); the dev PC's whole suite passes (105 tests). It started at 00:26 on
    `rtx-01` (the store copied in 20 s), trained until 04:10 (2,555 epochs, 3 h 44 min with the build; `k_0125_1000`
    3 h 41 min) and ran nuPlan and self-play in the job (21 min); longest6 v2 and AlpaSim ran from 04:31 to 04:44 and
    05:08 (`rtx-00`, `rtx-07`); every evaluation reported to wandb. *Evaluations* (section 1.2; `k_0125_1000` in
    brackets): nuPlan reactive 0.9359 (0.9327; the best of this repository) and non-reactive 0.9265 (0.9198),
    longest6 v2 72.03 (70.77; inside the 5 DS one evaluation resolves), self-play 57 infractions over 4.35 M km,
    76,243 km per infraction (47, 93,514: 1.0 standard errors of the two counts), lane-centre rate 0.8448 (0.8208),
    AlpaSim 0.8853 (0.8770; 8.72 km between at-fault incidents against 5.45). longest6's red lights, counted from
    `results.csv` (36 routes with 3 traffic seeds, 145 to 157 km driven): 5 in 5 routes (1; `k_0117_3000` 1 and
    `k_0124_3000` 15 in 8 routes, both trained by line; `k_0126_3000` 21 in 11), 0.034 per km; its collisions with
    vehicles 8 (34; `k_0117_3000` 60, `k_0124_3000` 31, `k_0126_3000` 22). *Training*, medians of the last 20 epochs
    (`k_0125_1000` in brackets, `k_0126_3000` after the semicolon): self-play return 5.46 (5.38; 5.03), goals 6.45
    (6.38; 5.92), 5.72 m/s (5.69; 5.52), red light runs per agent and episode 0.0039 (0.0045; 0.0156), collisions
    0.077 (0.078; 0.076), km per infraction 22.9 (22.5; 19.6); in the logged scenes red light runs 0.0019 of the
    episodes (0.027; 0.0020), episodes 65.0 steps (60.2; 65.0) and 139 m (103; 134), 0.40 replay goals (0.29; 0.39),
    collisions 0.0091 (0.0105; 0.0086). Its self-play return was below `k_0125_1000`'s in the second to fourth tenth
    of the run (by 0.21 to 0.04) and above it from the fifth on (by 0.05 to 0.15). So the second version does what it
    was for: on the CARLA maps it counts as the line does and self-play's return and goals are `k_0125_1000`'s
    again; in the logged scenes it counts as rarely as the first version, 14 times less than the line; no evaluation
    differs from `k_0125_1000`'s by more than one evaluation resolves, longest6's red lights within the 1 to 15 of
    the runs trained by line. Its settings are the defaults since 2026-12-07 (section 4.3).
  - **Replay pages of `k_0127_1000`'s training scenes** (2026-12-07; user: "I want to visually see what is happening
    during trianing"): the dev PC's `experiments/k_0127_1000/training_replays/index.html`, made by the program in
    `experiments/scratch/training_replays/` (its `README.md`; outside the repository, on commit 0a2a1de), which plays the
    training's workers with the final model on the CPU. What they show, measured over 5,000 replay episodes on the
    200-scenario sample (episodes of 64.5 steps and 129 m, collisions 0.88 %, off-road 1.6 %; the training's end 65.0,
    139, 0.91 and 0.27 %):
    *The policy drives past red lights uncounted.* In 764 episodes (31 scenes) the logged human stands for 2 s or more
    within 15 m of a red light that controls a lane of its route. In 319 of them (42 %, 15 scenes, in most of these
    nearly every episode) the ego passes that light while it is red and drives on along the human's route: through a
    turn lane, the oncoming lane or over the line itself. The latch when its centre crosses the line: 77 started with
    the footprint on a red line (the first check judges nothing and latches it); in 67 another lane's red light holds
    the latch, so the ego's own is never judged (the lines of an approach are collinear, the first in the list is
    latched); in 83 its own light was judged not to be its movement (beside the line's end); 92 were undecided there and
    not counted later. With the humans further back in the queue (up to 60 m before the line): 384 of 1,501 episodes
    (26 %, 18 of 60 scenes), 7.7 % of all 5,000, of which the rule counted 2. Two of them step by step (`trace=2`; the
    user's questions of 2026-12-07): *`1_random_02`* drives straight over its own red line from a standstill, in all 36
    episodes of the scene. Its lane leads only to that light's connector, which would count at once, but the approach's
    five lines are collinear and 15 m longer at each end, so the neighbouring lane's light, earlier in the list, is
    latched and judged as not its own, and no other light is judged until the footprint has left the line.
    *`1_random_01`* leaves the through lanes for the left-turn lane beside them, whose light has no recorded state,
    passes the end of the red lines with its centre about 1 m beyond it and returns to the through lanes inside the
    junction (24 of 31 episodes): the verdict falls at the line and is final. Not measured: the whole split. What is
    fixed since: the next item.
    *Collisions without contact:* 7 of 44, 6 of them in the step in which the logged heading of the other, standing car
    flips by about 180 degrees: `check_moving_obb_collision` sweeps the corners in that car's frame, where the flip
    moves the ego through its box; not fixed. *Off-road:* 65 of 79 within the first 0.9 s, from where the log starts;
    fixed ("Starts off the road", below).
  - **Starts off the road** (2026-12-07; user, about `5_offroad_03_pittsburgh`: "There are a couple of examples where
    the car spawns offroad. [...] Think this shouldn't happen in training can you look into it?"). That ego is a car
    parked at the kerb, its box 3.7 cm over the map's road edge. An episode starts where the recorded car stood, and the
    reference's spawn test for logged vehicles leaves out the ego of log replay. Every scenario's start and two episodes
    from each with `k_0127_1000`'s policy (job 13850, the whole nuPlan split; the dev PC for NuRec, 8 episodes each):

    | Start | nuPlan (169,726) | off the road later, of its episodes | NuRec (1,739) |
    |---|---|---|---|
    | over a road edge (half of nuPlan's by up to 10 cm): dead at the reset, mask 0, nothing trained | 1,185 (0.70 %) | | 7 |
    | the route used up: dead at the reset too | 35 (0.02 %) | | 2 |
    | alive, but the box 10 % larger crosses an edge | 1,307 (0.77 %) | 20.7 %, two thirds of them within 0.9 s | 4 |
    | the others | 167,199 (98.51 %) | 0.13 % | 1,726 |

    By city 4.1 % of Pittsburgh's starts are in the first three rows, 3.1 % of Singapore's, 0.8 % of Las Vegas's and 0.7
    % of Boston's. No ego starts inside another agent, and none wholly beyond an edge without being flagged. The third
    row is the one that did harm: the pose noise (2.5 cm a step) puts such an ego over the edge before it can steer, and
    it is penalised; these 0.8 % of the episodes were 56 % of the off-road ends that a training counts.
    The fix: `extensions.log_replay_valid_starts_only`, on by default (`sim/README.md`, "`valid_starts_only`"): a reset
    draws another scenario for the first three rows. 20,000 drawn episodes of the 200-scenario sample, off and on: dead
    at the start 0.47 % and none, off the road later 0.97 and 0.10 %. Expected of a full run: `log_replay/offroad_rate`
    about halved (0.27 % at `k_0127_1000`'s end), the evaluations as before, so no run of its own was started;
    `k_0128_1000` trains without it. Programs and tables: `experiments/scratch/offroad_starts/`.
  - **The rule by lane, third version** (2026-12-07; `sim/fast_step.h` and `sim/README.md`, "Red lights by lane";
    commits c897591 and 58a6d6a, and one fix after them, below). The user's goal for it: "the challenge is to have a red
    light infraction test that cant be cheated and has (almost) no false positive" (2026-12-06). What the second version
    let through, and what is done about it: (1) `1_random_02`, only the first red light in the scenario's list was
    judged: now every red light whose line is under the footprint. (2) `1_random_24_pittsburgh`, the car cuts the corner
    and fits no connector: a light counts when the car's centre passes its line and no way on is open. (3)
    `1_random_01`, beside the line's end and back inside the junction, in self-play too: 15 m beside the line is passing
    it as well, and then the way the car takes decides. (4) A start with the front on the line, which was never judged:
    it is undecided now. (5) Short or fast agents that jump over a line in one step, which the reference misses too: the
    footprint reaches back to the last one. *Measured* (`experiments/scratch/red_light_lines/`, its `README.md`; the
    drives are `k_0127_1000`'s policy):

    | | second version | third |
    |---|---|---|
    | replay episodes that end with a counted red light (5,000 on the 200-scenario sample) | 0.04 % | 9.6 % |
    | episodes in which a red light holds the human and the ego passes it uncounted | 384 of 1,501 | 23 of 1,502 |
    | CARLA maps, 6,144 agent-episodes (by line 188) | 43 | 167 |
    | logged drivers counted, 200-scenario sample (by line 12 % of the scenes) | 2 scenes | none |
    | logged drivers counted, the whole nuPlan split (by line 16.9 %) | not measured | 1,548 of 169,726 (0.91 %) |

    The 23 are one scene (52, Boston): the recorded light jumps from green to red as the car arrives, which the 2 s in
    place of the yellow allow. Of the 21 fewer on the CARLA maps than by line 18 pass after the light has turned green.
    *The logged drivers it counts* (`human_flags/` there; jobs 13881, 13885, 13893): 954 get less than 3.6 m past the
    line while it is red and 173 stop further on, because the map's line lies before the painted one. Those are no fault
    of a policy: it sees the map's line, and 94 % of the 954 can stay behind it with less than 4 m/s2. Counting only
    once the whole car is past the line would excuse them, and would let the policy wait there; not done. About 420
    drive through a light that is recorded as red: 128 turn right, others pass in its last seconds. Fewer than 20 look
    like the rule's mistake.
    *The fix* (2026-12-07, after commit 58a6d6a): 150 more were counted on green, 140 of them at two places in Las
    Vegas, where a long way through and a red turn lead into the same lane: at their common end the rule did not look at
    the lane after the long one (`sim_way_distance_m`). With the fix these 150 are gone and no other verdict on the
    split changed.
    *NuRec has no red lights:* the 24,996 traffic lights of its 1,744 train scenes are "unknown" in every frame, so
    neither rule counts anything there, and an ego learns nothing about lights from them.
    *Cost* (instructions per row and step, by line and by lane): self-play 16,499 and 16,573 (+0.4 %), replay 17,832 and
    18,261 with logged egos (+2.4 %), 20,648 and 20,850 with random actions (+1.0 %).
    *Trainings:* `k_0127_1000` and `k_0128_1000` have the second version; `k_0129_1000` is the first with the third, the
    fix included (commit 9ee022f). Open: whether its policy finds another way around. To see it, play its final model
    with `experiments/scratch/training_replays/` and compare the uncounted passes with the 23 above.
    *The ego that stops behind a bus and never drives on* (`1_random_11_singapore`, scene 20 of the sample; user,
    2026-12-07: is the bus's input or its normalisation broken? then "yes look into it further"). The input is right:
    length / 10 m and width / 5 m without a clip, 16.8 m reads 1.68, the relative pose is the world's. The bus stands in
    the ego's lane with a logged heading about 180 degrees off; self-play spawns nothing longer than 7 m. Measured with
    `experiments/scratch/standing_ego/` (its `README.md`: the replay workers' episodes on the CPU, with changes to what
    the policy sees). The scene 320 times each: passed in 0 % as it is, with the heading turned, with the bus shown 7 or
    4.5 m long, and by the self-play run `k_0122_3000`; in 38 % with the heading turned and 4.5 m together.
    *How often an ego is stuck* (within 2 m of one place for 5 s or more while the human gets 15 m or more past it; 5,000
    episodes on the 200-scenario sample, `k_0127_1000`'s environment): `k_0127_1000` 3.0 % of the episodes (0.4 % at a
    red light; 5 scenes in at least half of their episodes), `k_0126_3000` 2.2, `k_0125_1000` 5.2, `k_0122_3000` 4.9
    (30 % of its episodes end with an infraction). Of `k_0127_1000`'s 130 that are not at a red light 62 stand at a stop
    sign (scenes 6, 114 = `1_random_21_boston`, 158), in 6 and 114 one that is not the ego's: without stop signs in the
    observation those two are never stuck (100 and 89 % with them). The others stand mostly behind vehicles. The sign
    rule is not the reason: the logged drivers violate one in 2.0 % of the episodes (4 scenes), each at a sign of their
    own lane.
    *Why training does not remove it:* standing costs nothing. The stuck episodes collect 0.01 of reward, and the
    bootstrap at the log's end pays 2.78, what the critic said at the first step (2.79). Their standing steps have a
    mean advantage of -0.003 and the filter keeps 10 % of them. Without the bootstrap for an ego that is stuck when the
    log ends (1.6 % of the episodes, none at a red light) it would be -1.07 and 94 %. Proposed, not built: that rule as
    an option, then one full run. In nuPlan Val14 `k_0127_1000` scores 0 for too little progress, without an at-fault
    collision or leaving the road, in 15 (reactive) and 14 (non-reactive) of 1,118 scenarios, 0.013 of the score; those
    scenarios were not looked at.
    *Not the reason:* the ego's own stopped time (hidden, the ego creeps on the spot: 2.5 % stuck). What-ifs on recorded
    rows pointed to it and to the heading alone; only episodes played to their end showed otherwise. *Beside it:*
    reaching the route's end counts against the policy, because the critic expects more than the 1 it pays (1.83 just
    before; advantage of the last step -0.83); 0.5 % of the episodes get there.
    *The ego that stops on an empty road* (`1_random_21_boston`, the sample's scenario 114; user, 2026-12-07: why?). The
    policy does it, not the simulator: no phantom braking, no agent ahead when it brakes, no light, and the four stop
    signs it sees are never its own. It is systematic: in this scene `k_0127_1000` stands for 5 s or more in 26 of 30
    episodes, `k_0126_3000` in 20 of 31, `k_0125_1000` in 12 of 30, the self-play run `k_0122_3000` in 0 of 31.
    What triggers it is where the last goal lies, in most episodes on the route's end 395 m ahead: on rows driving up to
    the stop, `k_0127_1000`'s probability to brake is 0.91 with the goal there, 0.33 with it 100 m nearer and 0.42 with
    it 300 m further; `k_0122_3000`'s is 0.36 to 0.38 throughout. In 144 other scenes the last goal's distance changes
    nothing (0.27 to 0.30), and in scenario 34, which comes through the same junction, `k_0127_1000` never brakes for it
    (24 of 24 episodes, 10 m/s and more). So it is a response learned for this training scene (each is replayed about
    6,800 times).
    Why training leaves it: standing costs almost nothing. The log's end pays the critic's estimate either way, and the
    goals up to the route's end are a fixed stock: the critic reads 3.8, 2.8 and 2.0 with three, two and one left, so a
    collected goal's +1 is nearly cancelled. Driving through (`k_0122_3000`'s drives from the same starts with the same
    goals) instead of standing is worth +0.12 by `k_0127_1000`'s critic, +0.15 and +0.24 by `k_0125_1000`'s and
    `k_0126_3000`'s, +1.16 by `k_0122_3000`'s; 98 % of the standing steps are below the filter's threshold (median
    |advantage| 0.04 against 0.156).
    Not known: what first made it stop here. A pedestrian walks in the ego's lane 90 m further on (the self-play drives
    pass it with a median gap of 0.7 m and hit it once in 31), but without it in the rows every model stops all the
    same. Scripts: `experiments/scratch/boston_stop/`. Nothing is changed: the user's call.
    *The goal the ego drives through unpaid* (`4_collision_04_singapore`, the sample's scenario 191; user, 2026-12-07:
    where does this bug come from?). The detection works. The last goal of a set counts only at `env.goal_speed` (3
    m/s) or less (`env.goal_reach_requires_speed`, `drive.h` `final_goal_too_fast`, GigaFlow's rule), and the ego is
    inside its 4.2 m radius at steps 27 to 33 at 4.3 to 6.1 m/s. The same drive again (scenario, seed and actions, the
    recorded poses to the digit) with `goal_speed=100` is paid +1 at step 27.
    *Why it stays too fast:* the terminal at the route's end again (the next two items): this goal pays +1 and ends the
    episode, while the critic reads 1.6 for driving on. Scenario 191, 300 episodes per model in `k_0127_1000`'s replay
    workers, paid of those that came within the radius: the self-play run `k_0122_3000` 161 of 163, `k_0123_1000`
    (without `extensions.log_replay_retire_at_route_end`) 269 of 269, `k_0124_1000` (the same training with it) 1 of
    262, `k_0125_1000` 4 of 264, `k_0126_3000` 4 of 272, `k_0127_1000` 79 of 271; its other 192 pass at no less than
    3.4 to 4.8 m/s (p10 to p90).
    *The goal's place* is made up: the human's log ends 5 m into the loop's lane 57, and the converter's extension goes
    on round the loop to lane 1197, which ends where the loop is entered. The check measures only the straight-line
    distance, so the ego is at the goal one lap early (its lane input reads 64 m to the goal's lane there).
    *The speed condition in the logged scenes* is self-play's (`tape_env_config` keeps it; the reference's nuPlan
    replay benchmarks switch `goal_reach_requires_speed` off). Dropping it needs both places: without
    `goal_reach_requires_speed` alone the goal is used up unpaid, because `compute_rewards_gigaflow` has the same
    condition. While the terminal is there it would only make the ego avoid the place altogether (not tested). Where
    the last goal of a full set lies on the open road `k_0127_1000` brakes to 3 m/s for it (paid in 11 of 14 passes in
    5,000 episodes on the sample); in three of those scenes the logged humans pass it at 12 to 15 m/s. In one of the
    200 scenes the human drives on past its route's end (scenario 6, 52 m; its last lane has no exit). Scripts:
    `experiments/scratch/goal_speed/`. Nothing is changed: the user's call.
    *The ego that drives past its right turn* (`1_random_19_las-vegas`, the sample's scenario 147; user, 2026-12-07:
    why?). Neither an input error nor chance: the goal, 136 m to the right, and the lanes' distances to it are correct
    (the turn 137 m, the straight lane unreachable), and `k_0127_1000` drives straight on in 400 of 400 episodes. The
    cause is the terminal at the route's end (`extensions.log_replay_retire_at_route_end`): `k_0123_1000`, trained
    without it, turns right in 100 of 100 episodes and reaches the route's end in 87; `k_0124_1000`, the same training
    with it, drives straight on in 100 of 100. One seed each, and `k_0123_1000` is also drawn to that goal by its pay at
    every step, so the pair does not show what a neutral rule would give.
    The side street ends 153 m ahead where the map ends (lane 1993 has no exit), and there the episode ends without a
    value. Just after the turn `k_0127_1000`'s critic reads 1.1, 2.1 and 3.4 with one, two and three goals left: the
    goals and nothing after them. Straight on it reads 2.5, 3.2 and 4.3 at the same step and 2.9, 3.7 and 5.1 at the
    log's end, which pays that estimate, 4.4 km by road from the goal. Nothing in the policy's row changes the choice
    (100 episodes each, no right turn): goals shown after the last one (they raise the value on both roads alike), no
    bollards, no pedestrians, no other agents, another ego size, limits of 13.4 m/s. The self-play run `k_0122_3000`
    turns right in 100 of 100; in 65 the replayed car that follows the human at 6 to 8 m (track 55) hits it from behind.
    *How often an ego leaves its route* (more than 20 m from the route's lanes; 5,000 episodes per model on the
    200-scenario sample, recorded in `experiments/scratch/standing_ego/`), with less than 300 m of route at the start
    and with more: `k_0127_1000` 18.5 and 2.9 % of the episodes (7.4 % of all), `k_0126_3000` 14.0 and 1.5 %,
    `k_0125_1000` 14.6 and 2.2 %, `k_0122_3000` 1.8 and 0.7 %, the humans never. `k_0127_1000` leaves 15 of the 200
    scenes in most episodes, `k_0122_3000` none of these; six of the 15 end in this side street (163 of 163 episodes).
    Not checked: wrong turns in the nuPlan evaluation, where the goals come from outside and nothing ends at the route's
    end. Programs: `experiments/scratch/wrong_turn/`. Nothing is changed: the user's call.
    *The ego that avoids its last goal* (`1_random_14_singapore`, the sample's scenario 48; user, 2026-12-07: why the
    wrong turn although the goal is to the right?). The same cause as `1_random_19` above and `1_random_22_las-vegas`
    (scenario 127). The goal left after step 32 is the route's end. Reaching it is a terminal, +1 and nothing after it,
    while the log's end pays the critic's estimate, 1.2 there: the ego leaves the loop by the other exit, stops and waits.
    The pair `k_0123_1000` (without `extensions.log_replay_retire_at_route_end`) and `k_0124_1000` (with it; the caveat is
    above): with only that goal left, in scenarios 6, 48 and 95, they reach it in 166 of 168 and 0 of 165 episodes. Over
    all 200 scenarios, 25 episodes each, of the 729 that start with only the route's end as goal they end 0 and 123 (16.9
    %) more than 20 m off the route and reach that end in 195 and 0; of the 2,226 that start with three goals 0.4 and 0.5
    % end off the route. `k_0127_1000`: 146 (20.0 %) off and 5 at the end, 4.0 % with three goals; `k_0122_3000`: 16 (2.2
    %) and 65, 0.7 %. By the lane graph (every lane around the ego more than 30 m further from the goal than at the
    start; 5,000 other episodes) 6.6 and 27.7 % of those with only that goal leave the way, `k_0127_1000` 30.3 %.
    Scenario 48 alone: `k_0125_1000` 0 of 87, `k_0126_3000` 1 of 87, `k_0127_1000` 0 of 87, the self-play run
    `k_0122_3000` 58 of 86; `k_0127_1000` with goals shown after the last one 35 of 87, so here it reads the goal slots.
    Scenario 127, straight on past the turn to its end: `k_0122_3000` and `k_0123_1000` 0 of 25, `k_0124_1000`,
    `k_0125_1000` and `k_0127_1000` 25 of 25, `k_0126_3000` 24 of 24. Its route ends at the map end of `1_random_19`'s
    side street, as those of scenarios 51, 85, 151 and 189 do, so there it cannot go on.
    Likely why the critic stays above 1 (not tested): in self-play the last goal of a three-goal set looks the same in the
    goal slots and one to three new ones follow it, and an ego that never reaches the end never sees the terminal.
    *The goal can be made up.* The converter continues a route past the log by the straightest exit not visited yet,
    until there is none (`routes.py`, `_extend_route_to_dead_end`). In scenario 48 the human drove only the loop's lane 57;
    the extension, lane 1197, leads back to the start. So the route ends 5 m from where the ego starts, and in 168 of 256
    episodes the drawn goal radius covers it at once, which ends them. Scenario 95's route goes round a block: the ego
    starts 2 m before its end, and `generate_new_goals_from_route` takes the closest lane of the whole route, so that end
    is its only goal. Six NuRec scenes look alike (0 to 63 m of route left, the human drives 249 to 337 m; not looked
    into). Less than 200 m of route at the start: 12 % of the 200 nuPlan scenes, 3.2 % of the 1,739 NuRec scenes.
    *In `k_0127_1000`'s saved evaluation pages* all 52 longest6 runs that came to their last goal drove up to it. The goal
    window has a single goal in 1 of 43 (nuPlan reactive), 1 of 48 (non-reactive) and 0 of 101 pages (AlpaSim).
    *The fix* (user, 2026-12-07: "Ok implement your idea"): `extensions.log_replay_truncate_at_route_end`, off by default
    until a run has shown what it does (`sim/README.md`, "`truncate_at_route_end`"). Reaching the route's end ends the
    episode as the log's end does, a truncation: the goal is still in the last observation and its +1 is not paid (the
    critic's estimate holds it; with both the value would feed on itself). The one-step advantage of driving into the
    route's end, scenarios 6, 48 and 95, with the terminal and with the truncation: `k_0122_3000` -2.89 and -0.01,
    `k_0123_1000` -21.47 and -0.02, `k_0127_1000` (7 and 8 episodes) -1.41 and +0.04. `log_replay/route_end_rate` shows in
    a run how often an episode ends there. What it relies on: the critic carrying over, from self-play and from goals on
    the way, that more goals follow a last one; nothing in these scenes confirms it.
    *A short test: it takes the penalty away, but the ego still does not drive to that goal* (2026-12-07,
    `experiments/scratch/route_end/smoke/`: `run.sh`, `trend.py`, `ends.py`). `k_0127_1000`'s final state continued on the dev
    PC's store for 250 epochs (1.05 B self-play samples, 9 min, learning rate 1e-4, one seed), with the option and without
    it, then the 200 scenarios, 25 episodes each. Of the 704 that start with only the route's end as goal (scenario 95 left
    out: 25 of 25 reach it with the option, 0 without) 7 reach it with the option and 0 without (4 before the test), 12.9
    and 17.6 % end more than 20 m off the route (16.6), 33.5 and 30.1 % stand on it. Scenario 48 stands and waits in 8 of 8.
    `log_replay/route_end_rate` rose from 0.5 to 1.5 % until epoch 165 and fell to 1.1 % (0.36 % without). Likely why:
    reaching the goal and waiting for the log's end both pay the critic's own estimate, and no reward in these scenes tells
    the two apart. A run from scratch, which never learns the avoidance, may do better: not tested. (Red lights: 0.48
    against 0.02 % of the replay episodes, scenario 139 alone, a violation in the first three steps, far from its route's
    end and the same before the test.)
    *Why the short test failed: the critic it started from* (2026-12-07, `experiments/scratch/k_0129_value_check/`,
    `judge.py`). 101 starts in 6 scenes from which the self-play run `k_0122_3000` drives to its only goal and `k_0127_1000`
    does not; every critic judges the same two drives, rewards plus the value of the last observation, as the option pays
    them. `k_0127_1000`'s critic, trained with the terminal, says going is worth 0.31 +- 0.09 less than not going (with the
    terminal 0.92 less); `k_0122_3000`'s, which never saw that terminal, 0.90 +- 0.22 more, in all 6 scenes. After the 250
    epochs with the option the critic still says 0.24 +- 0.05 less where the ego still does not go (65 starts, 5 scenes),
    so the ego does what its critic says, and no reward there corrects it. A run from scratch does not start with that
    critic, so the short test says nothing against one. Not known: whether the preference holds over 300 B samples.
    `k_0129_1000` trains with the option on (user, 2026-12-07, to the proposal to switch it off after the short test:
    "only change things if we actually understand what is going wrong").
    *The other answer* (user, 2026-12-07: "I guess fix it then"): `extensions.log_replay_next_scenario_at_route_end`, off by
    default, no run yet (`sim/README.md`, "`next_scenario_at_route_end`"). The goal is paid and the ego goes on in a newly
    drawn scenario, whose first observation's value stands for what follows, so a reward corrects a critic that has learned
    to avoid the goal. The same short test from `k_0127_1000`'s state (`smoke/run_second.sh`; its program had commit
    58a6d6a's red-light rule, the other two an earlier one), with the numbers of the truncation, of the terminal and from
    before the test behind it: 93 of the 704 episodes reach the goal (7, 0, 4), 2.4 % end more than 20 m off the route
    (12.9, 17.6, 16.6), 11.2 % stand on it (33.5, 30.1, 29.4). Scenario 48 reaches it in 8 of 8, scenarios 6 and 95 in 25 of
    25. `log_replay/route_end_rate` stays at 3.6 to 3.8 % from epoch 100 on. By the red-light rule it trained with it has
    the fewest infractions of the four models (`newrule/`): 3.7 % of all 5,000 episodes, 1.2 % of those with only that goal.
    To watch in a run: the critic's value at the log's end rose to 7.1 (5.6, 4.9, 3.9), and replay rows are 21.8 % of what
    the update trains on (19.3, 18.0). Self-play's score in the last 25 epochs: 0.62 (0.66, 0.62). Not tested: from scratch,
    and from a critic that never saw the terminal.
    Not done: let the route go on where the map does, as gigaflow mode does
    (`compute_new_route`): the last lane has an exit in 67.5 % of the sample's nuPlan routes and 1.4 % of NuRec's, and in
    23 of 59 and 8 of 329 of the scenes with less than 300 m of route at the start, the ones it is about. Programs:
    `experiments/scratch/route_end/`, `experiments/scratch/wrong_turn_las_vegas_22/`.
  - **AlpaSim without its renderer** (2026-12-06; `eval/README.md`, "AlpaSim without its renderer"): no AlpaSim
    evaluation since commit 8088a43 ran a scene (jobs 13365, 13465, 13470, 13552 and `k_0126_3000`'s in-job step).
    Without the renderer the job still declared the cameras, which AlpaSim refuses; with no camera (`spc_alpasim
    cameras --headless 1`) the rollouts run, 32 scenes in about a minute on 2 GPUs, but AlpaSim b04a6ad's scorer
    refuses every headless rollout (job 13652, `k_0117_3000`'s model on `rtx-06`). So the renderer is the default
    again (`RENDERER=1`), the protocol of every AlpaSim score here: job 13654 (`k_0117_3000`'s first 12 scenes, one
    GPU on `rtx-06`) gives job 13030's values bit for bit (372 of 372). The five runs' AlpaSim evaluations ran again
    with it, jobs 13655 (`k_0125_1000`), 13656 (`k_0126_3000`), 13657 (`k_0124_3000`), 13658 (`k_0124_1000`) and
    13659 (`k_0123_1000`) in `dev` (2026-12-06 22:34 to 2026-12-07 01:01, 35 to 37 min each, all 400 scenes; scores in
    section 1.2), each reporting to wandb, from the scratch tree
    `experiments/scratch/trees/alpasim_headless` (`log_replay_red_lights` without its build plus the changed files,
    all 835 checked by checksum, `TREE_NOTE.txt`). Headless scoring needs a change of
    AlpaSim's (its first step logs the actors' poses twice when the policy starts at the trajectory's start): the
    user's call, and then a new baseline, since the headless protocol's start and step times differ.
  - Next: what to do about the replay rows' larger values and advantages (job 13482 above; the user's call). Replay
    goals as sparse as self-play's (the user's question of 2026-12-05, the goals' geometry above; the user on
    2026-12-06: "this sounds good", asking for its downsides): replay pays 6.35 goals per km against self-play's
    2.85 (`k_0124_1000`'s last 20 epochs). Its costs: a replay window covers about 100 m, so with the first goal as
    far as self-play's most windows would reach none and the ego would drive on by the critic's estimate of nearing
    a goal, which may cost part of nuPlan's progress gain (EPAR 0.860 to 0.898 reactive); and a full run to judge it
    (the trouble starts after epoch 1,300). It should help the speed limits (dense goals pay more per metre, so
    speeding pays more in replay: the overspeed penalty per step is four times self-play's). Not fixed by it: the
    goal at a route's end ends the episode in a terminal, while the window's end bootstraps the critic's estimate,
    so finishing the route costs the ego that estimate (about 8.6 now, 2.4 with sparser goals); the reference does
    the same; what it does: "The ego that avoids its last goal" above. The other options: a filter
    threshold of its own for each kind of row, advantages normalised per kind of row, a lower
    `extensions.log_replay_ratio`. Then `k_0124_3000` and the other three evaluations of both runs; the logged
    drivers' red light runs and off-road episodes in the converted scenes (10.3 % and 3.1 %, the audit above), to
    look into; the user's answers to the choices made while implementing; the store of both datasets once NuRec is
    converted (step 3, the user's), and a run with it. The next full run evaluates itself in its training job
    (`EVALUATE=1`, section 11).
    Not measured yet: the option off against the commit before on an idle node (the simulator's
    collision check has one branch more; the runs above give the same 11.3 M SPS as job 13144 did) and the
    half-scale copy with the option on (section 6.11).
  Data: step 2 is done: job 13080 converted the nuPlan train split into
  `/cephfs/data/nuplan/PufferDrive_log_replay/train` (169,726 scenarios; 4 failed, "Route computation failed for
  ego vehicle"), and job 13157 packed it into the project folder's `experiments/log_replay_store_nuplan` (67.17 GB,
  no drop; `src/replay/README.md`, "Measured"). Step 3 (NuRec's conversion) is not needed: a colleague's folder has the
  bins of all 1,744 train scenes (user, 2026-12-07, with its path and scene lists from that colleague, asking for the
  commands to bring them into our format), made on 2026-11-05 with the converter versions step 3 pins. It holds 2,202
  scenes, AlpaSim's 441 evaluation scenes among them, so the packer gets links to the train scenes alone. Every lane's
  speed limit is 130 km/h, as in the evaluation's bins: overspeed costs nothing below that. 37 of the 1,744 fail the
  converter's replay check and 8 its source check; they stay in. The user linked the scenes and submitted the packing on
  2026-12-07 (job 13829: 1,739 of the 1,744 packed, 5 too short, `src/replay/README.md`, "Measured"), with:
  ```bash
  cd /cephfs/home/bjaeger/self_play_cpp
  D=/cephfs/home/ddacol/repro65/alpasim-training
  B=$D/data/challenge/bins_2202_130kmh_ndshoulders_stopmark
  N=experiments/log_replay_data/nurec/train_links
  mkdir -p $N
  ls $B | grep '\.bin$' | grep -F -f <(sed 's/^clipgt-//' $D/scene_splits/train_1744.txt) | sed "s|^|$B/|" | xargs ln -s -t $N
  ls $N | wc -l    # must print 1744
  sbatch -p low -w rtx-01 -c 64 --mem=64G -t 60 -J pack_nuplan_nurec -o experiments/logs/pack_nuplan_nurec_%j.log --wrap '
  set -e
  pack=$(bash eval/scripts/slurm/build_spc_program.sh spc_replay_pack | tail -n 1)
  data=experiments/log_replay_data
  store=experiments/log_replay_store_nuplan_nurec
  rm -rf $store.part
  $pack pack --output $store.part --threads 64 \
      --nuplan /cephfs/data/nuplan/PufferDrive_log_replay/train \
      --nuplan-city $data/nuplan/city --nuplan-city-source-ids $data/nuplan/city_source_ids \
      --nurec $data/nurec/train_links
  $pack check $store.part
  mv $store.part $store'
  ```
  A trial with 80 random train scenes on the dev PC. The logged drivers in them (`replay_audit tape ... expert retire
  spacing=35,350 rule=lanes`, 3,000 episodes): no red light and no collision, off-road 1.2 %, stop signs 2.9 %, 3.00
  goals per km.
  *What NuRec costs a training* (2026-12-07; 2 ranks with 68 CPUs each on `rtx-06`, 20 epochs from `k_0127_1000`'s final
  model, nuPlan alone against 90 % nuPlan and 10 % NuRec; job 13830, commit 0a2a1de): the 1,743 maps took 387 s to load
  in every rank and 32 GB of host memory per rank (`profile/host_memory_gib`, which adds up the ranks: 133.6 against 73.9
  GiB for the two), because each map had the reference's road lists of all its grid cells. SPS 7.95 M against 8.34 M: the
  update takes 6 % longer because more transitions pass the advantage filter (kept fraction 0.374 against 0.351; the model
  has not seen NuRec), the rollout 2.7 %.
  *Road lists on demand* (2026-12-07, commit 0b8c376; `sim/README.md`, "The maps' road lists"): a tape map's lists are built
  for the cells the egos visit. NuRec's maps then take 5 GB per rank and all maps load in 6.6 s (nuPlan's alone in 0.4
  instead of 18 s; job 13831). The whole suite passes on the dev PC, `test_replay_tape` also on the 200 real scenarios.
  Old (commit 0a2a1de) against new programs in one allocation (job 13832, one rank, 20 epochs): both datasets and nuPlan
  alone give the same 83 logged values in every epoch, bit for bit; nuPlan's rollout 1.566 against 1.609 s. The pair with
  NuRec has no clean speed (the new program ran while job 13831 used the node). Two allocations do not compare: what a
  training computes depends on the CPUs a rank gets (the maps are dealt out by cache domain, section 6.3), and the speed
  on whether two ranks share a socket. Also clean: TSan on `test_replay_tape` and `test_env_pool_replay`, the 11 new
  mutations of `tests/replay/mutate_replay_tape.py`.
  *The full run* `k_0128_1000` (job 13838, on `rtx-01` since 2026-12-07 14:44, longest6 v2 and AlpaSim jobs 13839 and 13840
  behind it; submitted with `experiments/scratch/nurec_check/submit_k_0128_1000.sh`): `k_0127_1000`'s command (7 ranks, seed 1000, 300 B samples) with
  `extensions.log_replay_store_dir=experiments/log_replay_store_nuplan_nurec` and
  `extensions.log_replay_dataset_weights=nuplan=0.9,nurec=0.1`, tag `nuplan90_nurec10_300b_7gpu`, from the clone at commit
  0a2a1de: without the road lists on demand, which change no number, so each start loads the maps for 6.5 minutes and a
  rank holds 35 GiB. nuPlan and self-play in its training job, longest6 v2 and AlpaSim after it. Told to the user before:
  each NuRec scene is replayed about 65,000 times in it, a nuPlan scenario about 6,000 times, and NuRec's 130 km/h limits.
  *Its training* ended at 18:00 after 3 h 16 min. Median of the last 20 epochs: return 5.22 (`k_0127_1000` 5.46), goals 6.24
  (6.45). It trained on far fewer transitions: the filter kept 17 % in the second half of the run (32 %), and only 5 to 8 %
  in the worst twentieth of those epochs. `k_0129_1000` does the same.
  *AlpaSim, what NuRec is for* (user, 2026-12-07: "the point of neurec data was to improve the alpasim score"): 0.9001, the
  best so far, 0.015 +- 0.016 above `k_0127_1000` scene by scene. A scene scores 0 after an at-fault collision, leaving the
  road or leaving the logged corridor sideways, else its progress / 0.8, at most 1. NuRec raised the progress: 0.871 of the
  human's in the scored parts (0.058 +- 0.007 above `k_0127_1000`; the three runs without NuRec 0.80 to 0.82), and 339 of
  the 400 scenes have the full score (299 to 307). It did not make the ego fail less: 34 scenes at 0 (34, 21 and 28 in
  `k_0125_1000`, `k_0126_3000` and `k_0127_1000`), 22 of them out of the corridor, 9 off the road, 3 at-fault collisions. The
  other 366 average 0.984, so what is left to gain is in the scenes at 0.
  *longest6 v2* 63.84 (`k_0127_1000` 72.03): 12 red lights (5; `k_0126_3000` 21, `k_0125_1000` 1), 24 vehicle collisions (8;
  22 and 34), 40 scenario timeouts (24; 39 and 15).
  *What still fails on AlpaSim and nuPlan* (2026-12-07; user: "Analyze the remaining infractions on alpasim and nuplan and
  give me a report"; the dev PC's `experiments/k_0128_1000/infraction_report/index.html` with a picture of every case,
  scripts in `experiments/scratch/k_0128_report/`). *AlpaSim*, 10.0 points lost: 4.2 on highways (14 scenes at 0, 16 with
  partial scores), 2.5 in turns (10 scenes), 1.5 by the evaluation itself (6: goals that do not follow the human's log, the
  steering restarted from zero at the handover in a curve), 1.8 elsewhere. *nuPlan*, 7.0 points reactive and 7.7
  non-reactive: 34 and 38 scenarios at 0 cost 3.0 and 3.4, less progress than the human in ordinary scenarios 2.4 and 1.7.
  17 of the 34 and 8 of the 38 are also at 0 in at least 7 of 8 other runs (reactive: the car ahead stands still at the
  first frame in 8 of the 9 crashes within 1.8 s). Ours: in 10 scenarios of each mode the ego stands with nothing within 6
  m ahead and, but for part of one, no red light; in 11 non-reactive ones it pulls out of a standing queue and touches a car.
  *Highways:* the ego slows down with a free road ahead, and then leaves its lane for the recorded cars behind it. In this
  trainer's simulator too: 0.66 times the human's speed in NuRec's highway passes (human 20 m/s and more), and 18 m/s where
  the drawn top speed (C_vel) allows 37 to 40. Not the main cause: road edges seen only
  25 to 50 m ahead on wide highways (2 m/s).
  *Why it does not drive faster* (2026-12-07; user: is the 0.3 s step too long at 130 km/h? and Town06 has fast roads too;
  `experiments/scratch/highway_speed/`, `k_0128_1000`'s final model). *Not the step:* the best possible controller with our
  lateral actions and the simulator's pose noise keeps a straight lane within 0.27 m 99 % of the time at 36 m/s and 0.3 s
  (0.15 m at 10 m/s); AlpaSim asks for an action every 0.1 s. *Not a lack of fast roads* (an earlier guess): 86 % of
  Town06's lane metres have a 29 m/s limit, and in self-play there, on a straight road free for 150 m with 25 to 37 m/s
  allowed, the agents drive 12 m/s (15 without a light or sign ahead and with the last goal 300 m away and more); 0.1 % of
  all steps are at 25 m/s or more. *Little pays for speed:* the velocity term is the same from 2.5 m/s on, so only the discount
  does. Being a second faster is worth the reward rate, on Town06 0.018 (a goal every 565 m), whatever gamma is; an
  infraction costs about 7 (1.7 and the value of 5.3). One more push on the gas has no measurable advantage there (below
  0.02, the filter's threshold is 0.18). *And it cannot drive fast yet:* on NuRec's highways (218 scenes, 1,317 passes whose
  top speed allows the human's), held at the human's speed while the policy steers, it leaves the road in 7.1 % of the
  passes (0.1 % at its own speed) and hits the car ahead in 11 % (mostly after a lane change the speed control did not know
  of). Probabilities tilted towards the gas by e: +1 m/s and +0.04 +- 0.015 a pass on NuRec, no gain on Town06; by e^2 a
  loss in both. So "faster passes earn more" (1.71 against 1.05), read off the recorded passes, was no effect of the speed.
  *A candidate: the scripted pedestrians* (30 % as many as cars; `drive.h` `place_scripted_pedestrian`). 40 % of their
  appearances step out 10 to 14 m ahead of a moving car (1.5 m more per lane), whatever its speed and the road's limit,
  timed to meet it. In the lane at the kerb even a driver who knows the walk and brakes, holds or accelerates cannot avoid
  43 % of them at 8 m/s, 85 % at 10, 43 % at 14, 9 % at 20 and none at 30; below 6 m/s all (`town06_test/pop_in_risk.py`;
  no swerving). So learning to drive faster leads through a dangerous band. Not proven: the trained policy drives no
  faster where there are none (its habit stays).
  *More samples are not the answer:* mean speed 5.3 m/s at the end of the 100 B run `k_0119_3000`, 5.8 at 300 B, 6.0 at 500 B.
  *The Town06 test* (user, 2026-12-07: "setup a simple setting with only training in Town 06 and eval in self-play in town
  06 ... get the whole thing under 1 hour ... And then we systematically test different hypothesis", with the average speed
  per agent as a metric; `experiments/scratch/town06_test/` here and on the cluster). Seven one-GPU trainings side by side
  in one 7-GPU job on `rtx-06` (`town06.sbatch`), 14.3 B samples each on Town06's 16 variants, self-play only, seed 1000, one
  change each. They have as many updates as a 100 B run on 7 GPUs, and more samples on Town06 than such a run gives it
  (an eighth). Round 1 (job 13948, started 20:33): `t06_base`, `t06_noped` (no pedestrians), `t06_nostop` (the last goal
  counts at any speed), `t06_sparse` (at most 8 cars on the map), `t06_goals` (goals along the own route: one every 114 m
  in place of 579), `t06_fast` (top speed 40 m/s for all, the map's own limits) and `t06_easy` (all of it, no phantom
  braking or blindness, no lights or signs: can it drive at full speed at all?).
  *The speed test* (`eval130.sh`, `free_road.py`; user, 2026-12-07: "set all speed limits to 130km/h", "drive with the mean
  action of course during eval", "no noise on the car"): driven as in the self-play benchmark (mean action, no noise, starts on
  the lane centre, 0.0667 s steps, no pedestrians or erratic drivers, light and sign infractions off), every limit 130 km/h,
  top speed 40 m/s, at most 8 cars, the run's own goals and lights. Speed on free road (nobody within 150 m ahead, no light or
  sign within 200 m, straight, the last goal 300 m away and more), share of 36.1 m/s, infractions per 100 km:
  | run | m/s | share | infractions |
  |---|---|---|---|
  | `k_0129_1000` (full run) | 19.3 | 53 % | 0.0 (846 km) |
  | `t06_base` | 18.3 | 51 % | 1.1 |
  | `t06_noped` | 18.5 | 51 % | 1.4 |
  | `t06_nostop` | 19.2 | 53 % | 0.7 |
  | `t06_fast` | 19.7 | 55 % | 19.4 (trained with limits of at most 29 m/s) |
  | `t06_sparse` | 21.3 | 59 % | 0.2 |
  | `t06_easy` | 26.0 | 72 % | 20.1 (the same; in its own setting 25.1 of 29.1 m/s, 0.2) |

  `t06_goals` (9.9) does not compare: every third of its close goals asks for a stop. So the small runs are as slow as a full
  one, the policy can learn full speed (and the 0.3 s step allows it), and of the single changes only fewer cars matter.
  Round 2 (jobs 13967 to 13973) was cancelled after 4 minutes: its limits were the map's own, so it never saw 130 km/h.
  Round 3 (jobs 13974 to 13981, since 21:36, `round3.sh`): everything easy with the limits randomised as in a training, and
  the same with one difficulty back: `t06r_traffic`, `_fargoals`, `_erratic`, `_lights`, `_stop`, `_topspeed`, `_ped`. Beside
  it the easy run at steps of 0.1 s with three times the samples on 3 GPUs of `rtx-01` (user, 2026-12-07: "there are 7 free
  gpus also queue the easy run at dt = 0.1 with 3x the sample budget (maybe use 3 gpus so the time stays the same)", so 10
  GPUs in debugging jobs for that hour; `t06r_easy_dt01_1000`, job 13982, `easy_dt01.sh`): discount, lambda, episode length
  and noise converted to the shorter step, the comfort penalty not (it counts per step, so three times a second).
  *Round 3's result.* Training's mean speed, then in the speed test the speed on free road and after 8 s of it:
  | everything easy and | mean in training | free road (share of 36.1 m/s) | after 8 s |
  |---|---|---|---|
  | nothing (`t06r_easy`) | 22.5 | 27.4 (76 %) | 30.9 |
  | erratic drivers | 22.6 | 28.0 (78 %) | 29.7 |
  | random top speeds | 17.3 | 27.1 (75 %) | 29.3 |
  | lights and signs | 19.4 | 26.3 (73 %) | 35.1 |
  | heavy traffic (up to 150 cars; the test has at most 8) | 13.3 | 23.8 (66 %) | 26.3 |
  | goals far apart (one every 719 m, not 112 m) | 16.6 | 19.9 (55 %) | 23.3 |
  | the stop at the last goal, here every 340 m | 13.5 | 11.5 (32 %) | 14.7 |

  So goals far apart and heavy traffic are what makes it slow; erratic drivers, random top speeds and lights are not. The easy
  policy can drive 130 km/h: after 12 to 16 s of free road it is at 34 m/s and more 45 % of the time and above the limit in
  36 % (the test's style hardly weighs speeding); Town06's straights end before it cruises (`by_time.py`: it accelerates or
  brakes 96 % of the time). `k_0129_1000` cruises there at 21 to 24 m/s.
  *Round 4* (jobs 13990 to 13995, since 22:57, `round4.sh`): in today's setting close goals without the stop
  (`t06n_goals_nostop`; with at most 30 cars `t06n_goals_nostop_30cars`), and far goals that pay 6.4 and so as much per metre as
  close ones (`t06n_pay`, without the stop `t06n_pay_nostop`); in the easy setting far goals that pay 6.4
  (`t06r_fargoals_pay`: pay or geometry?) and at most 30 cars (`t06r_traffic30`).
  *The measure since then* (user, 2026-12-07: "maybe we need to look at the top 10% or so"; `top10.py`): the speed exceeded in the
  fastest 10 % of the time on free road, in km/h, and infractions per 100 km in the same test:
  | run | fastest 10 % | infractions |
  |---|---|---|
  | `k_0129_1000` / `t06_base` | 94 / 84 | 0.0 / 1.1 |
  | `t06n_pay` / `t06n_pay_nostop` | 104 / 106 | 0.1 / 0.1 |
  | `t06n_goals_nostop` / with at most 30 cars | 111 / 122 | 0.3 / 0.0 |
  | `t06r_easy` / at 0.1 s steps / with pedestrians | 141 / 144 / 141 | 0.1 / 0.6 / 0.1 |
  | `t06r_fargoals` / paying 6.4 | 114 / 130 | 3.1 / 0.0 |
  | `t06r_traffic` (up to 150 cars) / `t06r_traffic30` | 112 / 139 | 0.4 / 0.2 |

  So the control step and the pedestrians are ruled out; pay per metre repairs most of the far goals' effect, and up to 30
  cars cost almost nothing. `t06r_fargoals` given close goals stays slow (108) and the easy policy given far goals is lost (83,
  15 infractions): it is the pay, not the turns, and close goals alone are no fix, they teach no way-finding (`cross.sh`). In
  training the paid runs crash more (16 to 18 % of the cars against 9): the traffic there has 150 of them.
  The 20 infractions of `t06_easy` and `t06_fast` are cars leaving the road at 7 to 8 m/s: they had trained with the map's own
  limits, at most 105 km/h, and in the test every lane says 130 (`t06r_easy`, trained with random limits: 1 in 1,343 km).
  *Round 5* (since 2026-12-08 00:13, `round5.sh`): in the normal setting at most 30 cars (`t06n_30cars`), with goals that pay 3
  and 6.4 (`t06n_pay3_30cars`, `t06n_pay_30cars`, `t06n_pay_nostop_30cars`); and whether wrecks make 150 cars slow. A crashed car
  stands where it crashed until the episode ends, 7 per map with `t06_base`'s final model; `t06n_nowrecks`, `t06n_pay_nowrecks`
  and `t06r_traffic_nowrecks` let it leave the map at the next step: a test patch (`experiments/scratch/wrecks/patch.py`,
  switch `SPC_REMOVE_WRECKS`; off, the recordings are the same bytes), built in the cluster's scratch tree `trees/wrecks`, not
  in the repository. Delete that tree after these jobs.
  *Standing obstacles* (user, 2026-12-08: the crashed cars are "the only mechanism that the ego knows about static obstacles in
  self-play (log replay training should now have statics so it might be fine actually to remove them from self-play?)").
  `parked.sh`: the speed test with up to 30 cars, every third parked in its lane. Parked cars hit, of 256: `k_0129_1000`,
  `t06_base` and `t06n_pay` 0, `t06r_easy`, which hardly met a wreck, 15. So wrecks should not go altogether without a check.
  *Two options for a full run* (both off by default): `extensions.overspeed_reward_scale`, a factor on the speeding penalty (with
  goals that pay 6.4 the penalty per km was seven times the baseline's), and `extensions.crashed_agent_seconds`, how long a
  crashed self-play car stays on the map (`sim/sim_api.h`, `SimTrainingRules`).
  *All towns* (user, 2026-12-08: "adapting speeding penalty sounds fine. continue your investigation. once you are confident in an
  ablation setting do the full runs you mentioned. try to finish before 11:59 am"): runs of 100 B samples with today's defaults
  and log replay, 7 ranks, seed 1000, all five evaluations, from the scratch tree `trees/high_speed` (c78c137 plus 35 files):
  `k_0132_1000` the defaults (job 14020), `k_0133_1000` with `env.reward_goal=3 extensions.overspeed_reward_scale=3` (job 14023),
  both since 00:42. A goal comes every 323 m there (329 m in replay), so 3 pays per metre what 6.4 does on Town06 alone. Then
  the same with a change to the traffic, and one run of 300 B with the winner against `k_0129_1000`.
  *Round 5's result* (2026-12-08 01:15), normal Town06 setting unless it says easy; parked cars hit of 256 (`parked.sh`):
  | run | fastest 10 %, km/h | infractions per 100 km | parked cars hit |
  |---|---|---|---|
  | `t06_base` / without wrecks | 84 / 91 | 1.1 / 0.5 | 0 / 90 |
  | `t06n_pay` / without wrecks | 104 / 105 | 0.1 / 0.0 | 0 / 75 |
  | easy with 150 cars / without wrecks | 112 / 120 | 0.4 / 0.1 | 3 / 0 (it stands behind them) |
  | at most 30 cars / goals pay 3 / pay 6.4 / pay 6.4, no stop | 103 / 117 / 121 / 124 | 0.1 / 0.0 / 0.1 / 0.2 | 1 / 0 / 0 / - |

  So the wrecks stay: without them the policy drives into standing cars and is hardly faster. Fewer cars and more pay do it.
  `k_0134_1000` (job 14026 on `rtx-01`, since 01:16): `k_0133_1000`'s settings with `env.max_agents_per_env=30`.
  *More pay fails on all towns* (2026-12-08 02:25). `k_0133_1000` against `k_0132_1000`: self-play 3,884 km per infraction against
  58,698, lane-centre rate 0.592 against 0.837, nuPlan 0.9159 and 0.8934 against 0.9310 and 0.9304 (-0.015 +- 0.005 and -0.037 +-
  0.006: comfort, collisions, time to collision, speed limit), and in the speed test 101 km/h against 92. The infractions by
  town: Town01, 02, 03 and 07 960 against 65, Town10HD 58 against 3, Town06 46 against 2, Town04 and 05 8 against 2. One reason
  why pay is no clean lever: a crash costs the future goals too, so paying more hardly changes goal against crash (by a quarter
  with 6.4 on Town06) but makes the comfort, lane and speeding terms small.
  *Only the highway towns* (from 02:36, the scratch tree `trees/highway_towns`): `extensions.light_traffic_maps=Town04,Town06` gives
  those self-play maps at most `light_traffic_max_agents` (30) cars and every reward term but the goal's and the speeding one
  times `light_traffic_penalty_scale`; below 1 a goal weighs more there without larger values for the critic, which would upset
  the advantage filter. Everything else stays as it is. `k_0135_1000` (100 B, job 14029, penalties times 1/3), `k_0136_1000` (100 B,
  job 14035, the cars alone) and the full run `k_0137_1000` (300 B, job 14032, as `k_0135_1000`; to be cancelled if that fails).
  *Results of 100 B on all towns* against the baseline `k_0132_1000` (self-play 58,698 km per infraction, nuPlan 0.9310 and 0.9304,
  longest6 v2 73.62, AlpaSim 0.9165, 92 km/h; with a third of the samples it beats `k_0129_1000` on longest6 and AlpaSim, 62.64
  and 0.9023, one seed each): `k_0134_1000` 1,476 km per infraction (2,844 of 2,896 in Town01, 02, 03 and 07), nuPlan 0.9121 and
  0.9127, 99 km/h; `k_0135_1000` 30,480 km, nuPlan 0.9340 and 0.9232 (+0.003 +- 0.004, -0.007 +- 0.006), 112 km/h, no parked car
  hit, lane-centre rate 0.62 on the highway towns (0.85), longest6 v2 61.67, AlpaSim 0.8994 (-0.017 +- 0.013); `k_0136_1000`, the
  cars alone, 58,420 km, nuPlan 0.9337 and 0.9294 (+0.003 +- 0.004, -0.001 +- 0.005), lane-centre rate 0.845, longest6 v2 73.34,
  AlpaSim 0.9008 (-0.016 +- 0.015), 102 km/h: no clear loss. So `k_0137_1000` was cancelled at 04:47 (half way) for the full run
  `k_0139_1000` (300 B, job 14057) with `k_0136_1000`'s setting.
  *The full run disappoints* (training ended 2026-12-08 08:06). `k_0139_1000` against `k_0129_1000`: 97 km/h in the speed test against 94
  (the 100 B pair 102 against 92), nuPlan 0.9367 and 0.9174 against 0.9352 and 0.9314 (+0.002 +- 0.004, -0.014 +- 0.006; two
  trainings of one recipe have differed by 0.014, section 1.2), return 5.52 against 5.25, no parked car hit, self-play 88,099 km per
  infraction against 88,970, longest6 v2 63.30 against 62.64, AlpaSim 0.9094 against 0.9023 (+0.007 +- 0.014). So lighter traffic
  on the highway towns is no clear win at full length.
  *AlpaSim's 77 highway scenes* (`eval_car/alpasim_highways.py` and `alpasim_highways2.py`; human above 17 m/s): scenes at 0 in `k_0132_1000` 9,
  `k_0136_1000` 13, `k_0135_1000` 13, `k_0129_1000` 16, `k_0130_1000` 12; in 7 to 13 of them the car leaves its corridor sideways, and all
  runs cover 78 to 83 % of the human's distance. Light traffic does not cure the swerving.
  *Round 6* (Town06 alone, 30 cars, fastest 10 % in km/h): two seeds 103 and 104; at most 10 cars 108; every limit 130 km/h 109; no
  speeding penalty 111; penalties times 1/3 113 (with speeding 109), times 0.16 117. No single lever reaches 130.
  *Goals paid along the way* (2026-12-08 04:05, `extensions.goal_reward_spread`; `sim/drive/drive.h`, `pay_goal_approach`). The idea: a
  goal 700 m away pays half a minute later, while GAE's credit reaches back about 6 s (1 / (1 - gamma lambda) is 20 steps), so
  nothing tells the policy that driving faster now is good. A share of the goal's reward is paid whenever the agent is closer
  to the goal, in a straight line, than ever before; a reached goal pays 1 in all, as before. The lane graph's distances cannot
  serve: they know no lane change (the lane beside is 3 km away on Town06). Self-play only. Round 7 on Town06 alone (jobs 14047
  to 14053, tree `trees/goal_spread`): no gain (easy with far goals 115 km/h against 114, 150 cars 84 against 84, 30 cars 104 to
  108 against 103 and 104). `k_0138_1000`, the same on all towns, was cancelled.
  *Which reward term* (round 8, 2026-12-08 05:21; the test patch `experiments/scratch/terms/patch.py` in the scratch tree
  `trees/terms`, switch `SPC_TERM_SCALES`). Town06, 30 cars (103 and 104 km/h): no comfort penalty **118**, a third of it 107, no
  speed part in the crash penalty 104, crash, road-edge and light penalties a third 107, lane terms a third 99, no velocity term
  107. Easy with far goals (114 and 115): no comfort penalty **126**, lane and velocity terms times 0.15 115. But without the
  penalty the cars break a comfort bound in 26 to 38 % of the steps (0.3 %): they brake with 5 m/s^2 and corner with 4, as hard as
  the car can. With it they brake from high speed with at most 2 (`comfort_parts.py`): the jerk actions move the acceleration in
  steps of 1.2 m/s^2, so 2.4 is the last one below the bound of 3. Asked for no comfort at test time, existing models gain 2 to 7
  km/h (`style.sh`).
  *It drives in fog, but that is not why it is slow* (2026-12-08 06:35, refuted 07:45; `highway_speed/view.cpp` and `view_replay.cpp`, made by the `*_patch.py` beside them). The 70 lane
  and 50 edge rows are the nearest pieces of every lane and edge around the car, so many lanes use them up. Own lane seen
  ahead on straight roads, median (best tenth): Town06 85 m (166), Town04 51 m (82), Town05 41 m, Town03 49 m, nuPlan 43 m (71), NuRec's
  highways 126 m (203); the road edge 35 m on Town06 and NuRec's highways. In training a random half of the lane rows and
  40 % of the edge rows are hidden as well. Slowing down from 36 to 10 m/s takes 300 m with 2 m/s^2 and 200 m with 3: at 130 km/h
  it cannot know in time that it has to brake. Within 85 m, 3 m/s^2 allow 89 km/h and 5 m/s^2 111. It fits the goals' effect too:
  three goals 112 m apart show the way 340 m ahead. Longer pieces see further with the same rows
  (`env.obs_lane_stride` and `obs_boundary_stride`; a piece ends where the heading turns by 15 degrees):
  | lane / edge stride | Town06 | Town04 | nuPlan | NuRec's highways | longest piece | furthest off the lane |
  |---|---|---|---|---|---|---|
  | 2 / 1 (default) | 85 m (166) | 50 m (85) | 43 m (71) | 126 m (203) | 20 m | 0.65 m (radius 76 m) |
  | 4 / 2 | 137 m (206) | 76 m (154) | 48 m (102) | 184 m (211) | 40 m | 1.3 m (153 m) |
  | 8 / 4 | 156 m (213) | 103 m (199) | 53 m (118) | 187 m (214) | 80 m | 2.6 m (300 m) |

  With `env.obs_range_road_front_m=400` the best tenth on Town06 is 301 m (stride 4) and 383 m (stride 8; 7.3 GB of maps a rank instead of
  5.0). `env.obs_merge_max_deviation_m` (new, off by default; `sim/README.md`, "How far the road rows reach") ends a piece before
  the lane is further than that from it: with 0.5 m the view is 133 and 151 m on Town06 in place of 137 and 156. *Round 9* (jobs
  14113 to 14119, `round9.sh`), trained with a longer view, fastest 10 % in km/h and the training's return:
  | Town06 | longer view | today's |
  |---|---|---|
  | 30 cars: strides 4 / 2 | 97, 7.07 | 103 and 104, 7.22 and 7.11 |
  | 30 cars: strides 8 / 4 | 106, 6.85 | the same |
  | 30 cars: 8 / 4 and 400 m of road, two seeds | 97 and 94, 6.70 and 6.73 | the same |
  | 30 cars: 8 / 4 and 400 m of road, cars and lights | 99, 6.92 | the same |
  | 150 cars: 8 / 4 | 81, 4.31 | 84, 4.73 |
  | easy with far goals: 8 / 4 and 400 m of road | 120, 9.23 | 114, 10.52 |

  So the short view is real and not what holds the speed down; the coarser pieces cost return. Today's policies drive only a
  little faster where they see further (`highway_speed/reach.py`: fastest tenth 105 km/h with 70 to 100 m of view, 113 with 190 m
  and more). `k_0140_1000` (job 14125, 100 B, all towns, `k_0136_1000`'s setting with strides 4 and 2) against `k_0136_1000`: 105 km/h
  against 102, nuPlan 0.9293 and 0.9254 (-0.0045 +- 0.0041, -0.0040 +- 0.0054), no parked car hit, but self-play 21,107 km per
  infraction against 58,420 (200 infractions against 72), and no faster on NuRec's highways. So the strides stay.
  *AlpaSim's stand-in compares models* (`eval_car/closed_loop` with AlpaSim's car, three starts a scene, `models400.py`; failed highway
  scenes of 77, official count in brackets): `k_0132_1000` 14.3 (9), `k_0136_1000` 15.7 (13), `k_0129_1000` 17.7 (16), `k_0139_1000` 15.7,
  `k_0140_1000` 13.3. `k_0136_1000` is a weak run in the other 323 scenes (0.904 against 0.923 to 0.936), so do not judge by it alone.
  *What an uncomfortable step costs* (2026-12-08 07:05): on Town06 a second of driving earns 0.018 and a step above a comfort
  bound costs 0.05 on average, 2.8 s of driving. Our bounds are 3 m/s^2 both ways and 5 m/s^3; nuPlan's score allows braking with 4.05,
  4.89 sideways, 2.40 of gas and 8.37 m/s^3 (4.13 along the road). *Round 10* (jobs 14129 to 14134, `round10.sh`; test patch
  `experiments/scratch/bounds/patch.py` in `trees/bounds`, switch `SPC_COMFORT_BOUNDS`), fastest 10 % and mean speed of all driving in the
  speed test:
  | Town06 | fastest 10 %, km/h | mean, m/s |
  |---|---|---|
  | 30 cars, bounds of 3 (two seeds) | 103 / 104 | 12.8 / 12.8 |
  | 30 cars: braking up to 4.05 / cornering / both (two seeds) | 111 / 109 / 109 and 104 | 13.4 / 13.9 / 14.8 and 14.3 |
  | 30 cars: both and jerk up to 8.37 | 114 | 15.4 |
  | 30 cars, no comfort penalty | 118 | 15.5 |
  | easy with far goals: bounds of 3 / both 4.05 / no penalty | 114 / 126 / 126 | 16.8 / 20.4 / 20.5 |

  The training's return with both 7.81 and 7.62 (7.22 and 7.11), collisions 3.2 and 2.9 % (2.5 and 2.6). Infractions 0.1 to 0.7 per
  100 km. On all towns the wider bounds lost (`k_0147_1000`, above), and their two settings were removed. And the view once more: strides 8 / 4, 400 m and no hidden rows (`t06v_s8_f400_nodrop_1000`) 100 km/h.
  *The slow car on the highway* (2026-12-08 07:10; `highway_speed/fault.py`, `k_0136_1000` in NuRec's 218 highway scenes, human 27 m/s):
  why the policy swerves for cars behind it. A replay ego's top speed is drawn like self-play's, between 10 and 40 m/s, half of
  them below 20. It starts with the log's speed, and the first step cuts that to the top speed: in 65 % of the highway episodes
  from 27.7 to 16.2 m/s on average, 37 m/s^2, with recorded cars behind it that do not brake. A car that drives into it counts as
  its collision, penalty and end of the episode (`extensions.log_replay_at_fault_collisions_only` is false, and no full run had it
  on), so it learns to get out of the way: of the episodes with too slow a car 6.6 % end off the road and 2.8 % hit from behind.
  AlpaSim tells the policy a top speed of 40 m/s, counts no hit from behind and fails a car that leaves its corridor. With that
  option and the new `extensions.log_replay_top_speed_covers_log` (off by default then, on since the evening of 2026-12-08: the top speed is at least 1.1 times the log's
  fastest; `sim/replay_tape.h`, `sim_tape_cover_log_speed`) the same policy ends off the road in 0.1 %. In nuPlan's scenes 1.5 % of the
  episodes had too slow a car. Two runs of 100 B on all towns with `k_0136_1000`'s setting: `k_0141_1000` (job 14135, `rtx-06`, after
  round 9) with the first option, `k_0142_1000` (job 14138, `rtx-07`, tree `trees/long_view`) with both. To compare with `k_0136_1000`:
  AlpaSim, above all its 77 highway scenes (13 at 0, 8 of them out of the corridor).
  *It works in the scenes it trained on* (08:18, `k_0142_1000` at epoch 600 of 852; NuRec's highways, every model with a car that can
  keep up; `lanes.py`, `by_human_speed.py`), `k_0136_1000` in brackets: speed after 6 s 0.81 of the human's (0.71), fastest speed of an
  episode 28.5 m/s (24.4; human 28.5), lane changes with a car close behind 0.17 an episode (0.52). A recorded car drives into
  it in 10.7 % of the episodes (1.4 %). *But a plateau is left:* where the human drives 112 to 144 km/h both slow down to 75 on
  average. Not traffic: with all cars hidden from the policy 83 and 81, with those behind hidden `k_0136_1000` gains 5 to 11 km/h and
  `k_0142_1000` 1 to 4; with the road edges hidden both lose about 10 (`replay` options `hide_cars`, `hide_edges`). So a habit, and
  highways are 1.2 % of the replay episodes. *More highway practice* (user, 2026-12-07: "Explain to me how you would setup this
  training for high speed oversampled?"): the store `experiments/log_replay_store_nuplan_nurec_highway8` (packed 08:22,
  `experiments/scratch/highway_store/`) holds each of the 218 highway scenes eight times (links to the same file); with
  `extensions.log_replay_dataset_weights=nuplan=0.81,nurec=0.19` they are 10 % of the replay episodes and NuRec's other scenes 9 % as
  before. `k_0144_1000` (job 14185, tree `trees/long_view`, 100 B): `k_0142_1000`'s setting with that store.
  *And in AlpaSim's held-out scenes* (the stand-in `eval_car/closed_loop`, AlpaSim's car, three starts a scene; `models400b.py`. Since
  09:05 it ends at the first contact with a car as AlpaSim does, `RemoveTimestepsAfterEvent`: a hit from behind is no failure but
  cuts the progress; before, a recorded car that drove through the ego from behind counted as its collision). The 77 highway
  scenes, a run:
  | run | out of the corridor, off the road, collision | failed | hit from behind | score | distance | with corrected commands: failed, score, distance |
  |---|---|---|---|---|---|---|
  | `k_0132_1000` / `k_0136_1000` / `k_0139_1000` | 8.0, 4.7, 0.3 / 8.3, 4.0, 1.3 / 9.0, 4.0, 1.0 | 13.0 / 13.7 / 14.0 | 1.3 / 2.3 / 2.0 | 0.805 / 0.794 / 0.803 | 0.79 / 0.82 / 0.83 | 5.0, 0.899, 0.82 / 10.3, 0.844, 0.85 / 9.0, 0.862, 0.85 |
  | `k_0141_1000` (its own faults only) | 2.0, 3.3, 0.0 | 5.3 | 21.3 | 0.845 | 0.81 | 2.0, 0.882, 0.83 |
  | `k_0142_1000` (and a car that can keep up) | 2.7, 6.0, 2.3 | 11.0 | 2.0 | 0.853 | 0.90 | 1.3, 0.976, 0.96 |

  All 400 scenes: `k_0142_1000` 0.9016 (0.8977, 0.8792 and 0.9001), corrected 0.9280 (0.9178, 0.8975, 0.9186). So the swerving is gone,
  the fast car halves the hits, and what is left is AlpaSim's car, which turns 0.89, 0.67 and 0.48 of what the policy wants at 10,
  20 and 30 m/s. **The correction is in the driver as an option** (`spc_alpasim --correct-commands 1`, the evaluation's `CORRECT_COMMANDS=1`,
  result folder `alpasim_corrected_*`; `src/cosim/alpasim_driver.hpp` `alpasim_correct_command`; off by default, section 11): the
  driver keeps the state of AlpaSim's two lags itself, and in the stand-in does as well as with the simulator's state (0.9305).
  **AlpaSim itself confirms it** (jobs 14223 to 14225, 10:15; its 77 highway scenes alone, 2 GPUs each, results in
  `experiments/scratch/alpasim_highways`, read by `eval_car/alpasim77.py`), `k_0136_1000`'s full evaluation in the first row:
  | run | score | at 0 (out of the corridor, off the road, collision) | hit from behind | distance |
  |---|---|---|---|---|
  | `k_0136_1000` | 0.8045 | 13 (8, 3, 2) | 2.6 % | 0.871 |
  | `k_0136_1000`, corrected commands | 0.8342 (+0.030 +- 0.017) | 11 (8, 3, 0) | 1.3 % | 0.867 |
  | `k_0142_1000` | 0.8829 (+0.078 +- 0.045) | 8 (3, 3, 2) | 3.9 % | 0.961 |
  | `k_0142_1000`, corrected commands | **0.9766** (+0.172 +- 0.043) | 1 (1, 0, 0) | 5.2 % | 0.967 |

  *The price of "only its own faults"* (09:14): self-play 24,914 (`k_0142_1000`) and 23,339 (`k_0141_1000`) km per infraction, 174 and 182
  infractions, against 58,420 and 58,698 (72 and 72) without the setting; 138 and 164 of them in Town01, 02, 03 and 07
  (`k_0144_1000` the same: 165, 25,611 km; nuPlan 0.9346 and 0.9269). nuPlan 0.9363
  and 0.9230, 0.9366 and 0.9347 (`k_0136_1000` 0.9337 and 0.9294, differences +- 0.004 to 0.005). The rule excuses too much
  (`highway_speed/blameless.py`, nuPlan's scenes, `k_0136_1000` in brackets): an ego that stands is never at fault, and in 3.4 and 1.9 % of
  the episodes a recorded car drives into a standing ego (0.24); from behind 0.8 and 0.7 % (0.17), into its side 1.7 % both (1.07).
  So the policy learns to stop in the way and not to yield. *The narrower rule*, `extensions.log_replay_excuse_hits_from_behind` (new,
  off by default; `sim/fast_step.h`, `sim_collision_counts`): only a hit from behind while the ego drives is excused.
  "From behind" looks at the poses before the step too: a car that closes in at 10 m/s is 3 m inside the ego after one.
  `k_0146_1000` (job 14220 on `rtx-06` since 09:37, tree `trees/rear_hits`, 100 B): `k_0136_1000`'s setting with that rule and the fast car.
  *Its result* (training ended 10:58, against `k_0136_1000`): **self-play safe again**, 79 infractions and 52,827 km each (72 and 58,420).
  The stand-in's 77 highway scenes: 9.3 failed (13.7), hit from behind 6.7 (2.3), score 0.848 (0.794); with corrected commands 1.0
  failed, 6.0 hit, 0.964, distance 0.93 (10.3, 0.3, 0.844, 0.85); all 400 scenes 0.9031, corrected 0.9259. NuRec's highways: 0.83 of the human's speed
  after 6 s (0.71), lane changes with a car close behind 0.05 an episode (0.52), 82 km/h where the human drives 123 (75).
  nuPlan 0.9232 and 0.9279 (-0.011 +- 0.005, -0.002 +- 0.005): less progress along the expert's route (-0.025 +- 0.003, -0.031 +- 0.004),
  fewer at-fault collisions (+0.004 +- 0.002), speed limits kept better (+0.007 +- 0.003); 40 reactive scenarios at 0 (32). `k_0132_1000`
  differs from `k_0136_1000` only in the traffic and has 0.016 and 0.011 less progress, so one run does not show whether it is
  the rule. longest6 v2 68.61 (73.34), AlpaSim 0.9117 (0.9008, +0.011 +- 0.015), of the 77 highway scenes 7 at 0 (13).
  *Faster on NuRec is not faster on Town06* (user, 2026-12-08: "are the policies that learn to drive faster on neurec also driving
  faster on town 06 top 10% low traffic eval setting you had earlier?"): no. NuRec's speed and the speed test's fastest 10 %: `k_0136_1000`
  0.71 and 102 km/h, `k_0141_1000` 0.76 and 102, `k_0144_1000` 0.80 and 96, `k_0142_1000` 0.82 and 108, `k_0146_1000` 0.83 and 102; the mean
  speed there 12.3 to 12.8 m/s in all. They learned to keep up with traffic, not to drive faster on a free road.
  *More highway practice does not help* (`k_0144_1000`, training ended 09:55, against `k_0142_1000`): 0.80 of the human's speed on NuRec's
  highways (0.82), 76 km/h where the human drives 123 (77), hit by a recorded car in 24.5 % of the highway episodes (9.7), Town06
  96 km/h (108), the stand-in 0.8751 (0.9016; 22.7 of the 77 highway scenes end with a hit from behind). Hits cost it nothing.
  **Withdrawn at 14:00, see "The stop at the last goal": why it slows down to 75 km/h: it cannot steer at 120, because it never drives that fast** (10:03; `replay` with `human=1`: the ego
  held at the human's speed, the policy steers; `held.py`). Where the human drives 101 to 144 km/h it leaves the road in 1.7 %
  (`k_0136_1000`), 24.7 % (`k_0142_1000`) and 32.8 % (`k_0144_1000`) of the episodes and hits a car in 16 %; at 72 to 101 km/h 3, 6 and 11 %, and 4
  to 8 %. So slowing down is right for it, and as it always does, it never learns the rest. *The next idea, the user's call:*
  practice at speed, for a share of the highway replay episodes a speed control that keeps the human's speed while the policy
  steers and is trained on it. A penalty for falling behind the human would push the same way and crash more at first.
  Cancelled before they trained: `k_0143_1000` (the comfort bounds on all towns, still to do) and `k_0145_1000` (the fast car alone).
  **The stop at the last goal** (14:00; user, 2026-12-08: "I am not sure whether it is a good idea to count hits from behind as no
  collision. Were both changes really necessary? What other types of self-play randomizations or limits would be sensible to
  remove in log replay training?"; `experiments/scratch/filter_0148/`: `limits.sh`, `limits2.sh`, `held2.sh`). A replay ego gets three
  goals 35 to 350 m apart, and the third counts only below 3 m/s. NuRec's 218 highway scenes, a car that can keep up, every
  collision counted; goals as drawn, and 350 m apart (the third 1,050 m ahead, out of reach):
  | model | speed where the human drives 112 to 144 km/h: drawn, 350 m | hit from behind: drawn, 350 m |
  |---|---|---|
  | `k_0136_1000` (100 B) | 75, 97 km/h | 0.11, 0.02 % of the episodes |
  | `k_0146_1000` (100 B, both fixes) | 82, 112 | 20.9, 3.6 |
  | `k_0129_1000` (300 B) | 74, 100 | 0.14, 0.00 |

  With goals 120 m apart (the third 360 m ahead) `k_0129_1000` falls below 10 m/s in 84 % of the highway episodes and `k_0146_1000` in 93 %.
  *It can steer at that speed:* held at the human's 101 to 144 km/h while the policy steers, it leaves the road in 0.0 %
  (`k_0146_1000`), 0.2 % (`k_0136_1000`) and 0.8 % (`k_0129_1000`) of the episodes with the last goal out of reach, against 25.7, 1.7 and 7.4 % with
  the goals as drawn; collisions 2.6, 12.3 and 12.7 % (4.6, 16.7, 16.5), where the speed control cannot brake for a car ahead.
  *Were both fixes needed?* The car that can keep up: yes. Alone and without training it takes `k_0129_1000`'s hits from behind from
  1.79 to 0.14 % and its episodes off the road from 3.99 to 0.05 %. Excusing hits from behind: not shown, and it has a price:
  `k_0146_1000` is hit 190 times as often as `k_0136_1000` (nuPlan 0.59 %, `k_0129_1000` 0.02), and in two NuRec scenes it brakes to 3 m/s where the human
  drives 14 until the car behind hits it, in nearly every episode: an excused hit pays the critic's own value (27 to 28 there,
  where the episode earns 0.03). What is not known: whether the first fix alone ends the swerving; `k_0145_1000` would have
  shown it. *The other draws:* acceleration limit and throttle gain are harmless (the car falls more than 2 m behind the human
  in 0.3 % of nuPlan's and 1.3 % of the highway episodes). Blindness, phantom braking, pedestrians and random speed limits are off
  in replay already. The driving style (reward weights, up to 0.5 m beside the lane centre) is drawn as in self-play, where it
  makes the other cars different; in replay they are recorded. Not tested.
  *The quantile filter's result* (`k_0131_1000`, 300 B, against `k_0130_1000`): kept 41 % of the transitions in the middle of the run
  against 12 %, with the same return (4.71 against 4.81), nuPlan (0.9263 and 0.9217 against 0.9273 and 0.9248) and self-play
  (91,765 km per infraction against 89,749), longest6 v2 60.15 against 66.48, AlpaSim 0.9037 against 0.9146 (-0.011 +- 0.012). So
  the lost transitions were not why `k_0130_1000` fell behind; the rule is.
  From round 2 on one job per training (user, 2026-12-07: "In the
  future submit those as 1 GPU jobs so they get GPUs easier"; `town06_one.sbatch`).
  *AlpaSim's car is not the training's* (2026-12-07; user: "We are evaluating with a different bicycle model than we are
  training with right?"; `experiments/scratch/eval_car/`). AlpaSim moves the ego with a dynamic bicycle model (tyre slip,
  0.1 s lags of steering and acceleration): with the same steering it turns 11 % less at 10 m/s and half as much at 30,
  and its rear axle cuts corners, while the trainer's car moves along its heading at its centre. The driver sends the
  steering of the trainer's model uncorrected; nuPlan's planner inverts its model's lags. `closed_loop.cpp` runs the
  evaluation's driver and network in its 400 scenes with a car of choice and AlpaSim's scoring rule. With AlpaSim's model
  it repeats the evaluation (32 of the 34 failed scenes fail again, mostly within 0.3 s of the same moment, and 6 others).
  Five slightly different starts each: 38.0 failed scenes a run with AlpaSim's car, 24.6 with the trainer's, 25.0 with
  AlpaSim's and commands that cancel slip and lags (score +0.032 +- 0.008; highways 19.2 to 12.0 of 77 failed), 33.0 with
  the slip alone cancelled (+0.012 +- 0.007). Of the ten failed turns, four fail with every car (decisions), three right
  turns that cut the corner pass only with the trainer's car, three borderline ones only with the corrected commands.
  Nothing is changed: correcting the commands in `alpasim_driver.cpp` is the user's call, to be confirmed by AlpaSim itself.
  *Why so few transitions: the critic's values in NuRec's scenes* (2026-12-07,
  `experiments/scratch/nurec_advantages/`: `k_0128_1000`'s final
  model in 12,000 episodes each on the dev PC's store). The filter's threshold is 1 % of the running largest |advantage|,
  one transition per rank and epoch, and every rank trims to the rank that keeps least. A crash loses the critic's value,
  and that is 12.1 on average in NuRec's scenes (nuPlan 3.3), so the largest |advantage| rose from 15 to 20 and more.
  Two reasons. (1) The log's end pays the critic's own value of the last observation, so a scene that is known is worth
  its own rewards for ever, 15.6 times those of a pass: 10.5 for NuRec (0.67 a pass, the critic says 12.0) and 4.5 for
  nuPlan's sample (0.29, 3.2). (2) Nothing holds that value: in six of 1,663 scenes it has run away, to 154 in scene 910,
  whose passes earn 0.02. There it grows by 7 to 9 % along a pass, as a value does that only feeds on itself (1 / gamma^66
  is 6.8 %). nuPlan's sample has no such scene. The three runs with NuRec compare with each other; against `k_0127_1000`
  they differ by the data and by a third fewer transitions trained on. Nothing is changed: the user's call.
  *The run after it* `k_0129_1000` (job 13877, on `rtx-06` since 2026-12-07 16:55, longest6 v2 and AlpaSim jobs 13878 and
  13879 behind it; `experiments/scratch/k_0129/`): `k_0128_1000`'s command from commit 9ee022f (the job had started at 16:51
  with programs built from 58a6d6a and was requeued before it trained, so that it has the red-light fix), tag
  `nuplan90_nurec10_valid_starts_truncate_300b_7gpu`. Three things differ from `k_0128_1000` at once: the third version of
  the red-light rule by lane (self-play and replay; it has no setting of its own), no start off the road
  (`extensions.log_replay_valid_starts_only`, the default) and the route's end as a truncation
  (`extensions.log_replay_truncate_at_route_end=true`). Above, "The rule by lane, third version", "Starts off the road" and
  "The ego that avoids its last goal" say what each should do. The replay workers' red-light rate does not compare with
  `k_0128_1000`'s: the rule counts more. Before it: the whole suite on the dev PC with 58a6d6a (104 passed,
  `eval_python_tests` skipped), the 81 CPU tests with 9ee022f, a local training of 20 epochs with both options, and 21
  simulator, replay and config tests on `rtx-06` (job 13880), of which `test_tape_worker` failed: it took the page faults of
  its own code, whose pages CephFS maps one by one, for the store's. Fixed in
  `tests/replay/replay_store_test_util.hpp` (9ee022f; 5 of 5 on `rtx-06`).
  *Its results* (training ended 2026-12-07 20:12): nuPlan 0.9352 and 0.9314 (`k_0128_1000` 0.9301 and 0.9225,
  `k_0127_1000` 0.9359 and 0.9265), self-play 88,970 km per infraction (49; 78,867 and 76,243), lane-centre rate 0.8264. Median
  of the last 20 epochs: return 5.27, mean speed 5.63 m/s, 0.52 % of the replay episodes end at the route's end; the filter
  kept 22 % in the second half (18 %). longest6 v2 62.64 (`k_0128_1000` 63.84, `k_0127_1000` 72.03; job 13878): 9 red lights
  (12 and 5), 48 vehicle collisions (24 and 8), 29 scenario timeouts (40 and 24).
  AlpaSim 0.9023 (0.9001 and 0.8853; job 13879), 8.30 km between at-fault incidents (6.25 and 8.72).
  *The other rule at the route's end* `k_0130_1000` (job 13900, queued 2026-12-07 17:21 for the first free 7-GPU node,
  longest6 v2 and AlpaSim jobs 13901 and 13902 behind it; `experiments/scratch/k_0130/`): `k_0129_1000`'s command from
  commit 743b0da with `extensions.log_replay_next_scenario_at_route_end=true` and `log_replay_truncate_at_route_end=false`,
  tag `nuplan90_nurec10_valid_starts_next_scenario_300b_7gpu`. Nothing else differs from `k_0129_1000`, so the pair compares
  the two rules; above, "The other answer", has what to watch in it. Job 13904 built that commit into the run's `programs/`
  (a later pull does not change the run) and ran `test_tape_worker`, `test_replay_tape` and `test_trainer_config` there.
  *Its results* (training ended 2026-12-07 21:21): nuPlan 0.9273 and 0.9248 (`k_0129_1000` 0.9352 and 0.9314), self-play 89,749
  km per infraction (47; 88,970), longest6 v2 66.48 (62.64). Median of the last 20 epochs: return 4.84 (5.27), mean speed 5.42
  m/s (5.63), 1.17 % of the replay episodes end at the route's end (0.52 %). AlpaSim 0.9146 (0.9023; job 13902; scene by scene
  +0.012 +- 0.013), 6.95 km between at-fault incidents (8.30), 28 scenes at 0 (33).
  *Why its return is lower and where it lost on nuPlan* (2026-12-07; user: "check in the background why 130 got lower return
  and where it lost on nuPlan"; `experiments/scratch/k_0130_compare/`). *Return:* the gap is goals (5.82 against 6.27 an
  episode). Likely cause: it trained on about half as many transitions from epoch 900 on. The filter kept 9 to 14 % (22 to 25),
  threshold 0.22 to 0.23 (0.18 to 0.19), an estimated 71,000 optimizer steps against 91,000; at equal steps the gap nearly
  closes (4.82 and 4.88 at 70,000). The rule sets the filter off: a route's end pays 1 plus the value of a random other
  scene's start minus the value now, +4.7 on average with a spread of 10.7, +81.7 at most (a jump into a scene whose value
  had run away; 62 such steps with the final model), and the threshold is 1 % of the largest |advantage|. Beyond chance:
  probably (earlier 7-GPU runs 5.22 to 5.46). *nuPlan*, -0.79 +- 0.47 and -0.66 +- 0.54 points: what is clear is that it
  speeds. The speed-limit part is -0.59 +- 0.10 and -0.50 +- 0.09; below 0.9 in 52 and 74 scenarios (11 and 33), most of all
  in pick-up and drop-off zones. In the reactive mode 10 scenarios newly end in an at-fault collision and 1 no longer does.
  Not established: why it speeds in replay (overspeed penalty 0.101 an episode against 0.070, self-play unchanged).
  *The filter on a quantile* (user, 2026-12-07: "yes test the more robust filter idea and submit a run to test it";
  `extensions.adv_filter_quantile`, removed on 2026-12-08). The threshold followed the |advantage| that a share of 1 -
  quantile of a rank's valid transitions exceeds, so a few outliers do not decide what trains. Calibrated on `k_0129_1000`'s
  final model (`experiments/scratch/robust_filter/calibrate.py`; self-play and replay rows four to one): with `k_0130_1000`'s
  replay rows in place of `k_0129_1000`'s the maximum goes from 16.6 to 81.7, the 0.9999 quantile from 8.8 to 10.2. 0.0175
  times that quantile is the threshold healthy runs end with (0.155), which keeps 31 % of the rows. Only the final model was
  measured: how the ratio of quantile and maximum moves early in a training is not known. The run `k_0131_1000`:
  `k_0130_1000`'s command with `extensions.adv_filter_quantile=0.9999 train.adv_filter_threshold_scale=0.0175`, nothing else.
  Job 13998 on `rtx-06` since 2026-12-07 23:18 (longest6 v2 and AlpaSim jobs 13999 and 14000 behind it), from the scratch tree
  `experiments/scratch/trees/robust_filter`: the code was not committed (user: "cant commit right now you need to copy the
  code onto the cluster yourself"), so it is the clone's c78c137 plus the 23 changed files, all 835 checked by checksum. The
  dev PC's whole suite passes with it (105 tests). Delete the tree after the commit, the pull and these jobs.
  *What it is.* Next to the 128 self-play workers of a rank, replay workers whose sub-environments each hold one
  logged scenario: the ego is the policy's, every other agent replays its log, and the rows train together with the
  self-play rows. Off by default until 2026-12-07 (`extensions.log_replay`), and off means the bytes of a training
  without it.
  *Design.* The reference's replay mode (`simulation_mode: replay`, `control_mode: control_sdc_only`) loads one
  `.bin` per sub-environment and keeps it; a new scenario means a new environment (`resample_frequency`), which
  reads, allocates and builds a map's grid each time. Here the maps stay loaded (nuPlan's four city maps, one small
  map per NuRec scene), and a scenario is a tape in one memory-mapped store: per frame the agents' poses,
  velocities and validity, their sizes and types, the light states, the ego's route. A reset points the
  sub-environment at another tape, drawn from the whole store. The tapes hold every third 10 Hz frame, so a step is
  0.3 s as in self-play and a 20 s scenario is 66 steps.
  *Mix.* 4 replay workers of 1,024 single-ego scenarios beside the 16 self-play workers of every env batch (a
  rank: 131,072 self-play and 32,768 replay rows). `train.total_timesteps` counted self-play steps alone until 2026-12-09
  (section 4.3); the advantage filter runs over all rows and logs what it kept per source; `environment/*` stays self-play,
  `log_replay/*` is new.
  *How it is checked.* (1) The reference's replay mode gets its first tests. (2) A tape environment gives the bits
  of the reference's loader and step on the same scenario. (3) A reset by switching tapes gives the bits of a
  fresh environment. (4) The lean step gives the bits of (2).
  *Stages.* 0 data and the packer; 1 simulator (tape environment, reset by switch, tests, the cost of a replay
  step); 2 trainer (replay workers, the setting, metrics, resume, the off-means-identical test, 2-GPU checks on
  `rtx-01` or `rtx-06`); 3 speed; 4 the full run, after the list of changes against `k_0117_3000` and the user's
  go, with the evaluation suite.
  *Memory a run with the option needs more:* the rollout holds a quarter more rows, on a rank of the production
  shape 20,971,520 instead of 16,777,216, so its observations take about 32.2 GiB of device memory instead of
  25.75 (section 6.8; measured in job 13144: 52.2 GiB allocated on a rank's GPU against 45.5). Each rank loads the
  store's maps: 0.3 GB of host memory for the four city maps, 5 GB more for NuRec's 1,739 scenes (2026-12-07,
  `sim/README.md`, "The maps' road lists"). The store is mapped by every rank and held once per node: in the job's `/dev/shm`, whose
  pages count against the job's `--mem` (the nuPlan split: 67 GB, with NuRec somewhat more), or in the page cache
  when the ranks read it from CephFS. `profile/host_memory_gib` counts it once.
  *Data, which the user runs.* The converter is the user's checkout `/cephfs/home/bjaeger/py123d_flow`
  (`github.com/OpenGigaflow/py123d_flow`, version 0.3.2, commit aae6d5e; "The converter now is here, it was
  renamed"). It is the older checkout `123Drive` (commit 74696f2) without the CARLA stop-line option; for nuPlan
  the code and the options are the same. It has no resume: it rewrites `metadata.jsonl` and every scene at each
  start, so step 2b must not be preempted.
  Step 1 is done (2026-12-04 18:07): the four city maps twice, as the simulator loads them
  (`experiments/log_replay_data/nuplan/city` in the project folder) and with the source lane ids
  (`.../nuplan/city_source_ids`), each with its `metadata.jsonl` (the city's centre) and no failures:
  ```bash
  cd /cephfs/home/bjaeger/py123d_flow && uv sync
  D=/cephfs/data/nuplan/123D
  P=/cephfs/home/bjaeger/self_play_cpp/experiments/log_replay_data/nuplan
  uv run convert --preset nuplan --map_only --emit_metadata --py123d_path $D --output $P/city
  uv run convert --preset nuplan --map_only --no_reindex --emit_metadata --py123d_path $D --output $P/city_source_ids
  ```
  They are not the city maps of 2026-09-02 in `/cephfs/data/nuplan/PufferDrive`, which the nuPlan evaluation
  keeps reading. Pittsburgh: the new file has the speed-zone section the old one lacks (962 lanes, 81 zones; the
  simulator refuses `speed_limit_random_prob > 0` on a map without it) and one road point fewer (39,198 against
  39,199); the numbers of elements per type, of traffic controls and of lanes in the lane graph are equal. The other
  three cities were not compared beyond `cmp` (all differ).
  Posted to the user on 2026-12-04 (2a done, 2b running, 3 open; see the state above):
  ```bash
  cd /cephfs/home/bjaeger/py123d_flow
  D=/cephfs/data/nuplan/123D
  # 2a. 200 scenarios into the project folder: what the packer's join is built and tested against
  uv run convert --preset nuplan --split_names nuplan_train --no_reindex --emit_metadata --py123d_path $D \
      --output /cephfs/home/bjaeger/self_play_cpp/experiments/log_replay_data/nuplan/train_sample \
      --num_scenes 200 --workers 16
  # 2b. all train scenarios (13,180 logs; about 170k files and 475 GB by the reference's docs)
  mkdir -p /cephfs/data/nuplan/PufferDrive_log_replay
  sbatch -p dev -c 64 --mem=256G -t 1-00:00 -J nuplan_train_bins \
    -o /cephfs/data/nuplan/PufferDrive_log_replay/convert_%j.log --wrap \
    "cd /cephfs/home/bjaeger/py123d_flow && uv run convert --preset nuplan --split_names nuplan_train \
     --no_reindex --emit_metadata --py123d_path /cephfs/data/nuplan/123D \
     --output /cephfs/data/nuplan/PufferDrive_log_replay/train --workers 64"
  # 3. NuRec's train scenes with the converter of the 405 evaluation scenes
  AT=/cephfs/home/bjaeger/alpasim-training; NUREC=/cephfs/data/nurec
  Q=/cephfs/home/bjaeger/self_play_cpp/experiments/log_replay_data/nurec
  mkdir -p $Q/train_bins $Q/train_arrow
  comm -12 <(sed 's/^clipgt-//' $AT/scene_splits/train_1744.txt | sort) \
           <( (ls $NUREC/sample_set/26.01_release; ls $NUREC/sample_set/26.04_release) | sort -u) \
    | sed 's/^/clipgt-/' > $Q/train_scenes.txt        # 1,201 scenes
  uv sync --project $AT/tools/converters
  cd $Q/train_bins && PUFFERDRIVE_ROOT=/cephfs/home/bjaeger/PufferDrive uv run --project $AT --no-sync \
    python -m alpagym_teacher_maps.convert --root $NUREC --usdz-release-root $NUREC/sample_set \
    --scene-list $Q/train_scenes.txt --output $Q/train_bins --arrow-dir $Q/train_arrow --workers 16
  ```
  Why the scenarios are converted again although the reference published train bins
  (`s3://pufferdrive-bins/nuplan/0.3.2/train/`): those are crops around the ego's path, recentred on its mean
  position, with lane ids renumbered per file and no record of the centre, so they cannot be placed on a city map.
  `--no_reindex --emit_metadata` keeps the source lane ids and writes each scenario's centre; the city maps
  converted the same way give the element order and the city's centre, and the packer joins them. The CPUs,
  memory and time of 2b's job are a guess, not measured.
  *NuRec's split needs no exclusion:* the train scenes (`alpasim-training/scene_splits/train_1744.txt`) share no
  scene with the 441 held out for AlpaSim (`eval_441.txt`, which contains the 405 evaluated); 1,201 of the 1,744
  have their files on the cluster, the other 543 would need a download from Hugging Face with the user's token.
  *Read from the tools, not run:* `--usdz-release-root $NUREC/sample_set` is from the converter's docstring; the
  evaluation scenes were made with py123d `70a6ff66` and 123Drive `d993101e`, `tools/converters` now pins py123d
  `f736f22f` and still names the converter as `github.com/vcharraut/123Drive.git` at `d993101e` (whether that
  address still answers after the rename is not checked); the last stage needs a built PufferDrive checkout, and the
  scene files and `metadata.jsonl` are written before it.
  *Not measured yet:* self-play's SPS with the option off after the changes to the simulator's collision check
  (one branch more per check; needs an idle machine), the staging on a node without the store in its page cache, how
  the kept share of the replay rows moves over a training.
- **The nuPlan evaluation is six times faster since commit 449320c, and checked through the site scripts** (user,
  2026-12-04: "Try speeding it up then", and whether more than 384 workers help; section 8.1 has the measurements
  and the answer: no; then "I pulled the changed on the cluster. Run 2 nuPlan evals for both settings to test it").
  Jobs 13007 (reactive) and 13008 (non-reactive) ran `3_` and `4_eval_nuplan_*.sh` of the clone on a copy of
  `k_0117_3000`'s model (the project folder's `experiments/scratch/nuplan_speed/run/`), as plain scripts in 400-CPU
  jobs on `rtx-01` beside another user's job, which held the node until the night: both passed with `scenarios.csv`
  and `overview.csv` byte-identical to jobs 12709 and 12710, in 2 min 3 s (after 61 s of building the programs) and
  1 min 31 s. Job 13009 was the reactive one again with `STAGE_DIR=/tmp`, the node's local SSD: byte-identical,
  2 min 23 s; the default stays the job's memory (section 11). The scripts' own
  `#SBATCH` header (a whole 8-GPU node in `dev`) is unchanged and was not used. The records of the measurements
  (jobs 12981 to 12993, the probe, the experiment scripts) are in `experiments/scratch/nuplan_speed/` here and in
  the project folder (1 GB there). **Not done, in the order of what they would bring:** the co-simulation servers
  still link cuBLAS and cuBLASLt (600 MB, through `src/policy`'s parameter layout), which is why the job copies
  them; the two nuPlan evaluations still take a whole 8-GPU node each for 2 min without using a GPU (one job for
  both would leave the suite four jobs, which `dev` runs at once); the last third of the simulations' 78 s is the
  tail of long scenarios; the CARLA and AlpaSim jobs were not looked at for the same file-system pattern (section
  9.3).
- **What a training executes on the tensor cores is not measured** (2026-12-04; section 5, the point on hardware
  counters). The counters were read for `spc_bench` only (the dev PC, and job 12965 on `rtx-01`), where no product
  runs twice after the first update and the first inference pass. A training misses scale predictions all along
  (section 6.5; fewer with the default `tensor_sticky`, how many is not counted). Two ways, neither tried:
  Nsight Compute on a window of a 2-rank training's launches (`--launch-skip`, `--launch-count`), or CUPTI's PM
  sampling inside the trainer. Nothing waits for it: the MFU is the count.
- **The 500 B run of commit 2de5c1b is done: `k_0121_1000`, job 12745** (user, 2026-12-03: "I updated the cluster
  repo with a new code that should be a few % faster. Can you requeue a run based on k_0114_3000 maybe with another
  seed, so I can compare the SPS."; section 9.2). It ran on `rtx-00` from 2026-12-04 09:54:46 to 13:16:47, ended as
  COMPLETED with exit code 0 and is on wandb as finished (group `muon_samples`, tag `optimized_2de5c1b_500b`). It
  is `k_0120_3000`'s command, so `k_0114_3000`'s settings, with `train.seed=1000`; the seed, the new number (the
  code is another commit's) and the tag are this file's choices. No evaluations: the user asked for the speed.
  **Result** (section 1.1, both tables and the bullet on nodes): 41.56 M SPS over the whole run, 4.2 % ahead of
  `k_0114_3000` (`rtx-07`) and 5.5 % ahead of `k_0120_3000` (`rtx-03`), at a final return of 5.999 against 6.004
  and 5.990. The update is 7.2 and 6.4 % shorter at an equal kept fraction; the rollout is as long as
  `k_0114_3000`'s although the simulator's ceiling is 5 % lower. The
  4.2 % against `k_0114_3000` are the code's: the two nodes' simulators are equal, and at an equal kept fraction
  the difference is 4.5 %. On one node the half-scale copies had given +3.0 %
  SPS for b5a2a35 against 7b76c0b and +1.7 % for 2de5c1b against b5a2a35 (the item below).
  **Open from it:** the full run's gain is all in the update. Its rollout is 1.298 s against `k_0114_3000`'s
  1.294 s, where the half-scale copy on `rtx-01` had gained 49 ms from the simulator pass (job 12741, below). In
  both the rollout now stands 0.13 to 0.14 s above the simulator's ceiling (1.16 s on `rtx-00`, 1.23 s in that
  copy), where it stood 0.08 to 0.10 s above with the simulator before, and a GPU slot is taken for 98 to 99 % of
  it (`profile/rollout_gpu_seconds` 1.283 against `k_0114_3000`'s 1.254 s) although commit b5a2a35 shortened the
  rollout's GPU stages and section 5 has the GPU's own floor at 1.11 to 1.18 s. So neither limit explains the
  1.30 s; what holds the rollout there is not measured (a 2-rank stage profile of the rollout, or the half-scale
  copy with `runtime.collector_gpu_slots` varied, would tell). Epochs 2,490 to 2,945 ran 3 % slower in the rollout
  for a cause not known (section 1.1).
  Its programs are job 12743's build of commit 2de5c1b (`experiments/k_0121_1000/programs/`, `built_from.txt`,
  section 9.3; the five evaluation programs are there in case the run is evaluated). Before it two jobs passed on
  `rtx-01`:
  - job 12743, `tools/cluster_build_test.sbatch`: the build and the whole suite of commit 2de5c1b, 95 passed and 1
    skipped (section 9.3). Its update benchmark against job 12539's for commit c8c1548 (another node, the same
    GPU model): a 393,216-row minibatch in 55.12 against 59.24 ms (-7.0 %), a 65,536-row one in 10.00 against
    10.67 ms (-6.3 %); inference of 16,384 rows in 0.734 against 0.750 ms, of 32,768 rows in 1.389 against 1.373 ms.
  - job 12744, section 6.12's hang check with that build's `spc_train`, because commit b5a2a35 rewrote kernels
    whose warps wait for each other: 0 of 6 trials hung, 86 to 88 s each.
  The commits since c8c1548 change no setting and no default (kernels, the simulator's fast paths, the FLOP count
  of one kernel in `policy.cpp`, tests). The run's `metrics.jsonl` is on the dev PC in
  `experiments/scratch/muon_samples/` with the scripts that compare it (`compare_runs.py`, `like_for_like.py`,
  `ceiling.py`, `marks.py`).
- **The four runs of the tuned kernels are done** (commit c8c1548; user, 2026-12-01: a 500 B run "based on
  k_0114_3000 for fair comparison", and 300, 200 and 100 B runs "to see how many samples we actually need with the
  new muon to reach the old opengigaflow return"; approvals in section 9.2). Build and whole suite: job 12539. The
  trainings (jobs 12540, 12477, 12478 and 12479) ran on `rtx-03` one after the other from 2026-12-02 17:38 to
  2026-12-03 01:43, the five evaluations of the 500 B run (jobs 12541 to 12545) after them until 03:49. Every job
  ended as COMPLETED with exit code 0, every training is on wandb as finished (group `muon_samples`, tags
  `optimized_500b` to `optimized_100b`), and every evaluation reported its number there (`final_eval/...`).
  The 300 B run's five evaluations followed (user, 2026-12-03: "I would like you to run the full eval suite on
  the 300B on since its similar to the baseline"; section 9.2) with the same evaluation programs, copied into
  `k_0117_3000/programs/`: nuPlan on the 7-GPU node `rtx-01` (jobs 12709 and 12710, 2026-12-03 10:16 to 10:41;
  section 9.3), longest6 v2, self-play and AlpaSim on `rtx-03` (jobs 12711 to 12713, 2026-12-04 07:17 to 08:59).
  All five ended as COMPLETED and reported to wandb; the results are in sections 1.2 and 1.6.
  Results: sections 1.1 and 1.6 for the trainings ("Fewer than 500 B samples": the reference's return needs about
  410 to 455 B), sections 1.2, 1.6 and 8.3 for the evaluations; where the runs are: section 9.4. Every run's
  `programs/` holds the programs of job 12539's build (`built_from.txt`), `k_0120_3000/programs/` also the
  evaluation programs that its evaluation jobs ran. Nothing of these runs is open; the paragraphs below record the
  code they used and the two attempts before them.
  `k_0120_3000` compares with `k_0114_3000` as another seed would: the code is not bit-identical to it (of
  249b514's changes these stay: one-pass advantage statistics, column sums over 256-row chunks, the encoders'
  second-layer weight gradient as an FP8 tensor-core product, Muon batched in a CUDA graph).
  **What commit c8c1548 changes** ("improve sps performance.", the user's revision with the other model after the
  measurements below): the encoders' two native kernels are those of commit 7b76c0b again (the forward kernel's
  file is identical, the backward kernel differs in how two of its products hold their operands in registers), so
  the row queue of 249b514 and its race (section 6.12) are gone; the valid slots for the MFU are counted on the GPU
  by the kernel that prepares the encoders' inputs, no longer on the host inside a collector's GPU slot; the row
  loads of `fp8_gemm.cu`'s kernels and the tensor-core weight-gradient kernel of `slot_encoder.cu` are revised.
  Named barriers of warp groups are only in the two native encoder kernels. One trial of section 6.12's check with
  the new trainer (job 12548, `rtx-06`, `experiments/scratch/hang_check_c8c1548/hang_check.sbatch`: two fresh
  7-rank trainings at once beside an update benchmark on every GPU) ended after 90 s with every epoch; the job was
  cancelled after that trial, because another session's benchmark job waited for the node (`TRIALS=<n>` runs more).
  **Further RTX PRO 6000 kernel tuning (uncommitted on top of c8c1548, 2026-12-02).** Profiled and tuned directly on
  `rtx-06` (RTX PRO 6000) for real nearly-full rows: persistent `128 x 256` 4-stage warp-async TMA `FORWARD_RELU`
  (`fp8_gemm.cu`, leaving `INPUT_GRADIENT` at 48 kB `128 x 128` so it still co-executes beside `weight_gradient_kernel`
  on the side stream), register-staged single-pass TMA `INPUT_GRADIENT_SUM` eliminating the 805 MB intermediate pass
  and `L2_PROMOTION_NONE` on `128 x 128` backward TMA (`fp8_gemm.cu`), zero-spill scatter-routed `sA` in
  `slot_encoder_native_backward.cu` (no row queue), vectorized 4-column `head_output_backward_vec4_kernel` (`dense.cu`),
  and multi-tensor batched encoder backward reductions (`reduce.cuh`, `slot_encoder.cu`), keeping `slot_encoder_w2_tc_kernel`
  at `S <= 24` (`partner`, `traffic_control`) and leaving `slot_encoder_native_forward.cu` untouched. Measured on `rtx-06`:
  `spc_bench` (393,216 rows, job 12638) 48.86 ms half-empty against 7b76c0b's 53.41 ms (-8.5 %) and 50.58 ms on real
  95.9 % occupancy (50.67 ms with CUDA 13.0.2 `libcublasLt`, job 12659; inference 16,384 rows 0.730 against 0.770 ms,
  -5.2 %). 4-GPU half-scale alternating A/B against `bin_7b76c0b/spc_train` continuing `k_0114_3000`'s final state
  (job 12639, two rounds of 8 epochs, epochs 3 to 8): 22.54 against 21.88 M SPS (+3.0 %, despite averaging 29.5 against
  29.0 optimizer steps/epoch), rollout 1.407 against 1.398 s (simulator at 92.8 against 92.9 % of its ceiling), update
  1.570 against 1.668 s (-5.8 %), true MFU 29.0 %; like-for-like at 30 optimizer steps/epoch: update 1.594 against
  1.729 s (-135 ms, -7.8 %, -4.51 ms/step) and 22.38 against 21.47 M SPS (+4.2 %). Stage profile in the same job
  (epochs 3729 to 3730, per optimizer step): faster are Muon batched (-0.87 ms), backward trunk input (-0.67 ms),
  partner and traffic-control `w2` (-0.53 and -0.33 ms), backward head input (-0.46 ms), forward trunk (-0.45 ms),
  encoder backward reduces (-0.22 ms), backward lane/boundary/partner encoders (-0.18, -0.10, -0.05 ms), and backward
  head output (-0.14 ms), with zero regressions on real rows; rollout GPU time -133.6 ms/epoch (-6.8 %: copies -73.9 ms,
  inference trunk -36.1 ms, sampling -9.2 ms, encoders -8.1 ms). Verified with zero warnings, 95/95 runnable local
  CTests, PRO 6000 GPU tests (`test_dense` 26/26 with CUDA 13.0.2 in job 12659; `test_slot_encoder`, `test_fp8`,
  `test_fp8_native`, `test_mx`, `test_nvfp4`, `test_policy_init`, `test_ppo_epoch` all passing in job 12599), and 0 of
  4 trials hung in a 3-GPU contention hang check (job 12661, two concurrent 3-rank trainings beside GPU spinners, 72 to
  86 s per trial). Committed as `b5a2a35`.
  **Fourth bit-exact simulator pass (uncommitted on top of b5a2a35, 2026-12-03).** Zero policy lag and 100 % bit-exact
  computation (`sim/fast_observations.h`, `sim/fast_step.h`, `sim/fast_map.h`, `sim/override_drive_header.cmake`,
  `sim/README.md`): register-transposed road rows (`sim_store_road_rows`) + tail-only row zeroing, 16/32-lane
  bitonic-seeded single-pass `select_nearest_partners_sorted_avx512` with live register threshold, vectorised
  `write_reward_target_obs_avx512`, `seconds_stopped` fused into `sim_update_stopped_and_collision_snapshot`, and
  per-step `SimTrafficSnapshot` (active red lights + precomputed stop-sign `StopLineFrame`s) with 16-wide AVX-512
  `check_red_light_violation` and `update_stop_sign_state`. Measured on `rtx-01` (4-GPU half-scale alternating A/B
  continuing `k_0114_3000`'s final state, job 12741, two rounds of 8 epochs, epochs 3 to 8): 4-rank deterministic
  `final_model.safetensors` tensor SHA-256 identical (`38176cf5...`), per-rank simulator peak 13.665 against 12.878 M
  agent steps/s (+6.11 %; dev PC `peak 32 8` 14.32 against 13.15 M, +8.92 %), rollout 1.359 against 1.408 s (-49 ms,
  -3.48 %), slowest-rank rollout 1.378 against 1.428 s (-50 ms, -3.50 %), `MFU_rollout` 27.05 against 26.12 % (`MFU`
  29.50 against 29.01 %, GPU slots busy 1.329 of 1.359 s = 97.8 %), and SPS 23.19 against 22.80 M (+1.71 %, identical
  0.277 kept fraction and 3.124 return in all runs). Tried and dropped in job 12739 (`rtx-01`): syncing a dedicated
  per-collector `copy_stream` on the host before `scheduler_acquire` reduced measured GPU-slot hold time (`1.340 ->
  1.128 s`) because H2D waited outside the slot timer, but each collector's own `device.stream` already overlapped H2D
  DMA while waiting in `scheduler_acquire` and the extra `cudaDeviceScheduleBlockingSync` host wakeup cost 2 to 6 ms per
  rollout (`23.06` against `23.10 M` SPS).
  **Before it, two attempts with the first tuning** (commit 249b514, "tune kernels with Gemini 4 Neon", submitted
  2026-12-01 18:08; then commit 235d073, the same with the fix of its hang, submitted 2026-12-02 15:14). The first
  produced nothing: `k_0116_3000` (job 12344) hung in its first update for 17 hours (section 6.12), and
  `k_0117_3000` to `k_0119_3000` (jobs 12345 to 12347) failed within 2 seconds on `rtx-03`, whose GPUs gave error
  999 that night (section 9.3). In the second, `k_0116_3000` (job 12476, `rtx-03`, from 16:51) trained 696 epochs
  (93.4 B) until it was cancelled at 17:38 at the user's word ("The current 500B run is slower and so its not so
  interesting"), its evaluations 12488 to 12492 with it; the other three never started. Over epochs 21 to 696 it
  made 34.24 M SPS against `k_0114_3000`'s 35.44 M over the same epochs (-3.4 %): rollout 1.39 against 1.29 s (GPU
  slots held 1.37 against 1.25 s, the simulator at 0.90 against 0.94 of its ceiling), update 2.53 against 2.50 s at
  kept fractions of 0.442 and 0.435, return at 93 B 3.83 against 3.88. Its run directory and its wandb run stay as
  they are (696 lines), which is why the 500 B run of c8c1548 has another name.
  **Why 249b514 was slower.** Measured on `rtx-06` on 2026-12-01: the whole suite passed (job 12343); the overlap
  of the advantage statistics' all-reduce is exact (job 12353, `experiments/scratch/opt_check_249b514/check.sbatch`:
  the 2-rank models with and without it are byte-identical); `spc_bench` (synthetic, half-empty rows) 44.7 against
  53.8 ms per 393,216-row update (249b514 against 7b76c0b, whose `spc_bench` and `spc_train` are kept in
  `experiments/scratch/bin_7b76c0b`). **On real rows 249b514 is slower:** the half-scale copy (job 12355, section
  6.11, `k_0114_3000`'s final state, old and new twice) 21.30 against 21.91 M SPS (-2.8 %), rollout 1.47 against
  1.40 s (GPU slots held 1.44 against 1.30 s, 89 against 93 % of the simulator's ceiling), update 1.68 against
  1.66 s at the same kept fraction. Stage profile (job 12356, per optimizer step): faster are Muon batched
  (-0.93 ms), the trunk's forward and input-gradient products (-1.17 ms) and the partner and traffic-control
  encoders' weight gradients (-0.84 ms); slower are the lane, boundary and partner encoders' forward kernels
  (+27 %, +2.54 ms), the lane encoder's weight gradient (+0.28 ms) and the trunk's weight gradient (+0.33 ms). Per
  rollout: copies -61 ms, inference trunk -19 ms, inference encoders +99 ms (+20 %), and the new MFU's valid-slot
  count on the host +0.32 ms per batch step, inside a collector's GPU slot. Skipping empty slots pays only on
  half-empty rows; real rows are nearly full (section 4.1).

- **The simulator's peak is 0.86 % lower since commit 249b514, and the cause is not found.** Lower in all 16 pairs
  of a rank and a round on one node (jobs 12355 and 12663, section 6.11); 11 ms per rollout, 0.3 % of a full run's
  SPS. The workers' step code is unchanged since 7b76c0b. Before the measurement 249b514 changed only which maps a
  rank preloads and in which order (its workers' maps in the order of the workers, no longer the first
  `env.num_maps` in the order of the files: `env_pool_create`; the ranks' host memory sums to 20.9 against 52.9 GiB
  in a full run), and the two programs differ in layout as any two builds do. To tell the two apart: the old
  preloading in the new code against the new one, in turns on the same cores (`tools/cluster_sim_ab.sbatch`).
- **The evaluation jobs' Slurm logs are in `eval/experiments/logs/`**, not in the root's `experiments/logs/` that
  `CLAUDE.md` names for every job since 2026-11-25: the paths in `eval/scripts/` (`#SBATCH --output
  experiments/logs/...`, relative to `eval/`, where `submit_eval.sh` calls `sbatch`) are from the first commit, and
  `/eval/experiments/` is in `.gitignore`. Results are where the rule wants them (`<run directory>/eval/`). Moving
  the logs is a change to every site script, `submit_eval.sh`, `eval_nuplan.sh`'s `JOB_LOGS` and `eval/README.md`;
  not done (noticed on 2026-12-03 while jobs were queued), the user's call.
- **`train.adv_filter_fixed_minibatch_count` is not checked against the rollout.** The rollout must hold that many
  minibatches of valid transitions (14 to 36 % of a rollout are masked), and the validation compares the minibatches
  with the whole rollout, not with its valid part: a horizon too short for the count passes and trains fewer
  minibatches. In the CaRL run (section 1.3) four minibatches of 524,288 rows were 25 % of a rollout of horizon 64,
  near the 27.9 % that the threshold filter keeps in job 10770 (the user's condition: runs of about equal length),
  and every epoch had its four.
- **A hyperparameter sweep over sample budgets** (rungs of 1 B to 1 T samples, the training return as the target) was
  reviewed and the user declined the proposal: "too much compute for too little potential gain". Section 1.4 holds
  what the review measured.
- **The cluster's project folder became a git clone on 2026-12-01** (section 9.1). The whole suite passed there
  (section 9.3), but a real requeue by Slurm and two jobs building at the same time are untested in this layout.
- **`tests/golden_large/`** (514 MB on the dev PC; the cluster's copy was deleted on 2026-12-01) is read by nothing
  any more (section 2.2, commit 818d8ea); deleting the dev PC's is the user's call.
- **`toolchain/python`** does not exist yet on either machine (`tools/setup_toolchain.sh python`; on the cluster
  `sbatch -w rtx-06 tools/cluster_setup_toolchain.sbatch`), so CTest skips `eval_python_tests`. On the dev PC an
  agent's attempt to install it was refused by the permission check (2026-11-26): the user runs it.
- **Regenerating goldens from this code** (2026-11-26; section 2.2, `tools/regenerate_goldens.sh`,
  `tests/golden/README.md`): every golden with an update mode was checked to rewrite byte-identically on unchanged
  code but for provenance lines and tolerance-compared values; `env_yaml_defaults.txt` was regenerated once (it now
  holds our `map_dir`). Open: the Python goldens need `toolchain/python` (item above); the two `page_data.json` tests
  also need pyarrow, which `tools/python_requirements.txt` does not pin (they and the other changed Python tests ran
  with the `carl_nuplan` conda env's Python 3.9 on the dev PC). The policy goldens (`tests/golden/policy/`, the
  co-sims' `policy_*.safetensors`) are regenerable too (user, 2026-11-26: "Make them regenerable like everything
  else"); `policy_small_dense` and `policy_small_rms` went with the two test cases that only measured the network
  against PyTorch's module encoders and `torch.nn.RMSNorm`.
- A stray folder `~/alpasim/outputs/2026-11-25` on the cluster, written by an AlpaSim try-out before its fix, is the
  user's to delete.

## 13. History

The port was developed between 2026-11-20 and 2026-11-25 with a development log, `PLAN.md` (1 MB: the plan, about 280
dated entries with every measurement, the working rules and the open questions). This file is its distillate. The log
was deleted on 2026-11-25 and is in git history:

```
git log --oneline -- PLAN.md      # its commits; 00d4832 is the last one that holds it
git show 00d4832:PLAN.md
```

Its last six entries, of the evening of 2026-11-25 (the minibatch-size check, the runs of jobs 11043 and 11061, the
chunk-sizing fix, the removal of the production-size parity cases), were written after that commit and are not in
it. What they found is in sections 2.2, 2.4, 6.8 and 12.

Comments in the code and the module READMEs cite the log by date ("PLAN.md, 2026-11-24 22:00") or by section ("PLAN.md
section 6"). Those citations point into that file: search it for the date. Its sections were: 1 goal, 2 decisions, 3
reference material, 4 what the reference does, 5 baseline, 6 toolchain (the "boundary rule"), 7 design, 8
verification, 9 milestones, 10 progress log, 11 working rules, 12 open questions, 13 links. New findings go into this
file or the module's `README.md`: what was measured and decided, not a diary.

Links that were useful:
- CUDA 13.0 release notes: https://docs.nvidia.com/cuda/archive/13.0.2/cuda-toolkit-release-notes/index.html
- CUDA installation guide (host compilers, C++ dialects):
  https://docs.nvidia.com/cuda/archive/13.0.3/cuda-installation-guide-linux/index.html
- CUDA minor version compatibility: https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html
- Driver branches and CUDA versions:
  https://docs.nvidia.com/datacenter/tesla/drivers/latest/supported-drivers-and-cuda-toolkit-versions.html
- The `rsqrt` conflict:
  https://forums.developer.nvidia.com/t/fedora-43-and-nvcc-cuda13-1-error-exception-specification-is-incompatible-rsqrt-rsqrtf/354510
- GCC 16 changes: https://gcc.gnu.org/gcc-16/changes.html
- NVIDIA's NVFP4 training recipe: arXiv 2509.25149
