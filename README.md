# self_play_cpp

C, C++ and CUDA port of the OpenGigaFlow PPO trainer: multi-agent self-play PPO for driving, ported from the Python
package `opengigaflow/` of PufferDrive (commit `c36636c5`). No Python runs at training time. It trains the reference's
model with the same hyperparameters and learning behaviour, equal within seed noise (section 4.4). Since 2026-12-01
its defaults are its best configuration instead (section 4.3): a faster design with FP8 products and the Muon
optimizer, which ends 10 % higher in return; seven settings give the reference's design back.

On 8 RTX PRO 6000 Blackwell GPUs the reference trainer runs at 10.5 M agent steps per second (SPS) over a whole run.
This trainer runs the same model at 14.4 M SPS and its fastest configuration at 41.3 M SPS (section 1).

The port was finished on 2026-11-25. This file replaces the development log `PLAN.md` (section 13). The rules for
agents are in `CLAUDE.md`. Every module has its own `README.md` (section 3); this file holds what spans modules: the
results, how to run things, and what development found out about speed, exactness, evaluation and the cluster.
Sections 1 to 5 are the overview. Sections 6 to 10 are reference material: read the part you work on.

| Section | Content |
|---|---|
| 1 | Results: full runs, evaluations, what each ablation showed |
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
transitions per rank, 134,217,728 per epoch), threshold advantage filter, 1e12 agent steps = 7,451 epochs. On wandb:
`bern_jaeger-ke-sai/self_play_cpp`, group `k_scaled_0085`. On the cluster: `experiments/<run directory>`.

Definitions, which reports keep (user, 2026-11-23): **SPS (whole run)** is the transitions per epoch divided by the
mean epoch time (the harmonic mean of the logged per-epoch `SPS`; the plain mean reads about 0.1 M higher). **MFU
(whole run)** is weighted by time the same way. **Final return** is the mean `environment/episode_return` of the last
100 epochs. Each row's configuration contains the rows above it, down to "new defaults"; the rows below that one are
variants of it.

| Row | Run directory | Configuration | Seed | Duration | SPS (whole run) | MFU (whole run) | Final return |
|---|---|---|---|---|---|---|---|
| 0085, Python trainer | `k_scaled_0085_<seed>` (reference checkout) | the reference | 1000 / 2000 / 3000 | about 25.5 h | 10.53 / 10.48 / 10.50 M | 31.7 / 31.6 / 31.7 % | 5.867 / 5.905 / 5.931 |
| run 1 | `cpp_k_scaled_0085_1000` | reference design, the first binary (2026-11-20) | 1000 | 24 h 17 min | 11.45 M | 34.4 % | 5.885 |
| C++ (run 3) | `cpp_k_scaled_0085_2000_v2` | reference design, tree of 2026-11-21 | 2000 | 19 h 20 min | 14.40 M | 43.9 % | 5.906 |
| ReLU + RMS norm | `cpp_design2_0085_1000` | `policy.backbone_activation=relu extensions.encoder_norm=rms_norm` | 1000 | 17 h 30 min | 15.92 M | 48.3 % | 5.643 |
| + bf16 heads | `cpp_design2_bf16heads_0085_1000` | `policy.fp32_heads=false` | 1000 | 16 h 34 min | 16.84 M | 51.4 % | 5.673 |
| + shared backbone (run 6) | `cpp_design2_bf16heads_shared_0085_1000` | `extensions.shared_network=true` | 1000 | 12 h 07 min | 23.03 M | 38.6 % | 5.649 |
| + FP8 emulation | `cpp_design2_bf16heads_shared_fp8all_0085_1000` | `extensions.fp8_emulation=all` | 1000 | 13 h 27 min | 20.72 M | 36.3 % | 5.740 |
| + native FP8 (job 7498) | `cpp_design2_bf16heads_shared_fp8native_0085_1000` | `extensions.fp8_kernels=native`, tree of 2026-11-24 01:13 | 1000 | 10 h 31 min | 26.51 M | 28.1 % | 5.636 |
| native FP8, tuned (job 7630) | `cpp_design2_bf16heads_shared_fp8native_0085_2000` | same options; FP8 kernel tuning, first exact simulator fast paths, dedicated maps (commit 5fb450d) | 2000 | 8 h 38 min | 32.32 M | 34.5 % | 5.633 |
| new defaults (job 10770) | `cpp_design2_bf16heads_shared_fp8native_sticky_0085_3000` | same options; executors, sticky FP8 scales, simulator passes 2 and 3, joint heads (commit 57ec9e7) | 3000 | 6 h 47 min | 41.25 M | 43.6 % | 5.686 |
| 1,048,576-row minibatches, learning rate 0.001 (job 11043) | `cpp_design2_bf16heads_shared_fp8native_sticky_mb1m_lr1em3_0085_3000` | new defaults with `train.minibatch_size=1048576 train.max_minibatch_size=1048576 train.learning_rate=0.001` (commit 277ff0e) | 3000 | 6 h 44 min | 41.49 M | 44.1 % | 5.110 |
| CaRL hyperparameters (job 11061) | `cpp_design2_bf16heads_shared_fp8native_sticky_carl_0085_3000` | new defaults with the eleven settings named in section 1.3 (commit 277ff0e) | 3000 | 6 h 31 min | 42.91 M | 43.4 % | 2.605 |
| 2 T samples (jobs 11078 and 11320) | `cpp_design2_bf16heads_shared_fp8native_sticky_2t_0085_3000` | new defaults with `train.total_timesteps=2000000000000` (commit 277ff0e) | 3000 | 13 h 18 min (two jobs, resumed at epoch 7,150) | 42.20 M | 42.8 % | 6.012 |
| Muon, step 0.4 (job 11470, section 12) | `k_0094_3000` | new defaults with `extensions.optimizer=muon extensions.muon_update_rms=0.4`, fixed action sampler (the code of commit 2edddd5) | 3000 | 6 h 53 min | 40.60 M | 42.3 % | 6.212 |
| Muon, step 0.4, seed 1000 | `k_0094_1000` | the same | 1000 | 6 h 50 min | 40.90 M | 42.2 % | 6.212 |
| Muon, step 0.4, seed 2000 | `k_0094_2000` | the same | 2000 | 6 h 49 min | 41.03 M | 42.5 % | 6.228 |
| Muon, momentum 0.98 | `k_0109_3000` | `k_0094_3000` with `extensions.muon_momentum=0.98` | 3000 | 6 h 45 min | 41.41 M | 42.6 % | 6.267 |
| Muon, momentum 0.98, seed 1000 | `k_0109_1000` | the same | 1000 | 6 h 48 min | 41.13 M | 42.4 % | 6.259 |
| Muon, momentum 0.98, 500 B samples | `k_0114_3000` | `k_0109_3000` with `train.total_timesteps=500000000000` (3,726 epochs) | 3000 | 3 h 32 min | 39.90 M | 42.7 % | 6.004 |

- MFU compares runs only where the counted FLOPs and the number formats are the same. A shared backbone halves the
  FLOPs per transition while the rollout stays bound by the simulator, and FP8 products are counted against the FP8
  peak, which is twice the bf16 peak. Compare designs by SPS and by time per optimizer step.
- SPS between runs depends on how much the advantage filter keeps (`losses/kept_fraction`), which sets the optimizer
  steps per epoch. The like-for-like numbers are the rollout time and the time per optimizer step (section 6.11).
- The rows of jobs 7630 and 10770 were computed on 2026-11-25 from the runs' `metrics.jsonl` with the definitions
  above; the same computation reproduces the rows of run 6 and job 7498.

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

Last 100 epochs, where the filter keeps least and SPS is highest: 0085 11.4 to 11.5 M SPS (MFU 31.0 %, rollout 23 %,
update 39 %); run 3 16.06 M (43.9 %, 50.2 %, 41.0 %); ReLU + RMS norm 17.10 M (47.9 %); + bf16 heads 18.31 M (51.2 %);
+ shared 24.73 M (37.0 %); 7498 28.00 M; 7630 34.44 M; 10770 44.67 M (42.7 %); Muon 45.99, 46.11 and 46.00 M (41.3,
41.4 and 41.3 %; seeds 3000, 1000 and 2000), with momentum 0.98 46.59 and 46.30 M (41.8 and 41.5 %; seeds 3000 and
1000), with 500 B samples 45.21 M (41.8 %; its filter keeps more, 0.343 of the transitions over the run against
0.323).

### 1.2 Evaluations

Self-play: 80,000 scenarios of 50 agents on the 8 CARLA towns. nuPlan: Val14, 1,118 scenarios, closed-loop score.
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

- The runs down to the shared backbone were evaluated with the reference's Python pipeline; the two `spc_eval` numbers
  are the C++ self-play evaluation of the same checkpoints. From the FP8 emulation run on, self-play is `spc_eval`.
  Job 7498's CARLA evaluations ran with the Python policy server, those of job 7630 and of every later run with the
  C++ servers.
- AlpaSim (official score, 400 scenes): the reference's run 86 model (`reference_runs/k_scaled_0086_1000`) 0.7901,
  with the reference's pipeline (the user's job 6823) and with `spc_alpasim`; since 2026-11-29 in every evaluation
  suite (user). Job 10770's run 0.7427 (5.83 km per at-fault incident, a collision in 11.5 % of the scenes) and
  `k_0105_3000` 0.7498 (5.19 km, 14.0 %), jobs 11980 and 11979 with the tree `carl_gf`'s `spc_alpasim`: the CaRL
  reward and the GigaFlow reward score alike here (run 86: 8.3 % of scenes with a collision, relative progress 0.79
  against 0.74 in both). `k_0111_3000` 0.7218 (4.74 km, 15.0 %, relative progress 0.71; job 11983). AlpaSim's
  resolution is not measured; a count of N scenes carries an error of about the square root of N.
- How much these numbers resolve is in section 8.3. In short: an infraction count N carries a counting error of about
  the square root of N, three seeds of one recipe gave 57, 120 and 136, and one longest6 evaluation resolves about 5
  DS.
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
  `MFU_train` is 53.3 % against 47.2 %.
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
  seeds against the configuration's three AdamW seeds, 2026-11-27 to 29; the study in section 12): final return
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
  The evaluations
  of momentum 0.95's seed 3000 (`k_0094_3000`): self-play 564,025 km per infraction, 4.4 times job 10770's and 1.8
  times the best AdamW seed's; nuPlan and CARLA the same within what one
  evaluation and the seeds resolve (nuPlan non-reactive at the low edge, 0.8649 against 0.8739 to 0.8804). The
  AdamW seeds drew their actions with the old sampler, the Muon seeds with the fixed one (section 7): in Muon the
  fix moved seed 3000's return by +0.025, and in the AdamW runs the sampler's draws of 0 caused no KL outliers.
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
  strength. On-policy training with this reward: section 12.
- **The CaRL reward with Muon and the overspeed and wrong-way strengths at 0.9** (`k_0105_3000` against `k_0101_3000`
  and job 10770, 2026-11-29; the user's choice of 2026-11-28, both changes in one run, training in section 12): the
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
- **GigaFlow's infraction penalties in the CaRL reward** (`k_0111_3000` against `k_0105_3000` and job 10770,
  2026-11-29; the user's choice, `env.carl_gigaflow_penalties=true`: collision U(0, 3) + 0.1 per m/s, off-road
  U(0, 3), red light and stop sign U(0, 1), drawn per agent and seen by the actor, 3, 3 and 1 in the evaluations;
  training in section 12): self-play's hard infractions fell to the GigaFlow reward's level, the other evaluations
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
  Where nuPlan reactive loses against job 10770 (-0.0172; `nuplan_breakdown_nocoll.py` in the session's scratchpad:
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
- **Wrong way and overspeed priced over a fixed 30 m** (`k_0113_3000` against `k_0111_3000` and job 10770,
  2026-12-01; the user's choice, `env.carl_share_length_m=30`: a metre of full wrong-way driving costs 3 % of the goal
  at the evaluation's strength 0.9; the model of 10:00, when the study's deadline stopped the training at 877 B of its
  1 T samples, the learning rate at 4 % of its start; `k_0111` at the same samples had 0.14 less return than at its
  end; training in section 12). nuPlan reactive 0.9021 against 0.8891 (0.9063), +0.0129 (`nuplan_breakdown_nocoll.py`,
  split as for `k_0111`): TTC without a collision +0.0047 +- 0.0018 (TTC 0 in 41 scenarios against 59; job 10770
  43), collisions +0.0047 +- 0.0038 (an at-fault collision in 23 scenarios against 28; job 10770 16), no progress
  +0.0035 +- 0.0028, driving direction +0.0020 +- 0.0022, speed limit +0.0011 +- 0.0002, route progress -0.0029 +-
  0.0011. Against job 10770 -0.0042: collisions -0.0040 +- 0.0029, comfort -0.0011, driving direction -0.0009, no
  progress -0.0009, route progress +0.0026, the rest within 0.0005. Components (k_0113 / k_0111 / job 10770): NAC
  0.981 / 0.976 / 0.987, DDC 0.988 / 0.983 / 0.988, TTC 0.943 / 0.922 / 0.947, EPAR 0.862 / 0.870 / 0.856, SLC 0.997
  / 0.992 / 0.998, EIC 0.940 / 0.937 / 0.948. longest6 v2 66.63 +- 1.51 against 63.17 (76.41; the +- of the table:
  the population standard deviation over the three traffic seeds), per route (each route's mean over the seeds,
  mean +- standard error over the 36 routes; `longest6_compare.py` in the session's scratchpad) +3.5 +- 3.6 against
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
    train.data_dir=experiments/example run_name=example tb=true

build/release/src/app/spc_bench 393216 393216 16384 3 second_bf16_heads_shared native   # the update, stage by stage
build/release/src/app/spc_bench peak 30                                               # tensor-core peaks
build/release/tests/env/env_throughput peak 32 15                                     # the simulator's ceiling
```

- `spc_train [--config file.yaml]... [section.key=value]...`; unknown keys are errors. The same command again resumes
  the run from `<train.data_dir>/trainer_state.safetensors`. SIGINT or SIGTERM ends the run after the current epoch
  with a checkpoint and exit code 0.
- A run directory holds `config.yaml` (the reference's keys), `config_full.yaml` (with this trainer's `runtime` and
  `extensions` sections), `metrics.jsonl` (one line per epoch, about 60 keys), `trainer_state.safetensors`, the newest
  model in `models/` (every `train.checkpoint_interval` epochs, default 50), the best ones in `best_models/` and, at
  the end, `final_model.safetensors`.
- The defaults train the best configuration (section 4.3), whose native FP8 products need FP8 tensor cores (sm_120
  here); `spc_bench`'s design, FP8 mode and optimizer default to the trainer's too (`second_bf16_heads_shared native
  muon`; its measurements from before 2026-12-01 name them or had `reference disabled adamw`).
- `runtime.profile_interval_epochs=N` prints the GPU stage table of every N-th epoch;
  `runtime.measure_simulator_peak_seconds=10` measures each rank's simulator ceiling at start-up and logs every
  rollout as a share of it (`profile/rollout_simulator_utilization`).
- Two ranks on one GPU, to test the multi-rank logic: `SPC_COMM_GPU_REDUCE=host mpirun -n 2 spc_train ...`
  (`src/comm/README.md`).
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

A full 8-GPU run of the best configuration, the defaults (each one needs the user's word; `dev`, any 8-GPU node):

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
  extensions.fp8_kernels=native` and, for Muon, `extensions.optimizer=muon`. **A binary built from an older tree
  trains the reference design with AdamW with this command**: before queueing, check that `spc_train
  --print-config` prints `shared_network: true` and no `optimizer` key. The seven settings of section 4.3 give the
  reference design with run 0085's recipe (and Muon). `wandb=true` makes the run upload itself; there are no wandb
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
- All evaluations of a finished run, side by side in `dev`, each reporting its result to wandb at its end:
  `RUN_DIR=<absolute run directory> AFTER_JOB=<training job id> bash eval/scripts/kesai/submit_run_evals.sh`
  (`eval/README.md`, "On the cluster"): nuPlan reactive and non-reactive, longest6 v2, self-play and AlpaSim
  (user, 2026-11-29: "when you run eval suites include alpasim"). longest6 v1 runs only when `EVALUATIONS` names it
  (user, 2026-11-26). One self-play evaluation by hand:
  `spc_eval selfplay_fast load_model_path=<run>/final_model.safetensors`.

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
| `tools/` | Toolchain setup, cluster batch scripts, the build lock | the scripts' headers |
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
  forward and 112.15 M forward plus backward.
- **Policy (the defaults since 2026-12-01, section 4.3):** the reference design with a ReLU trunk, RMSNorm encoders,
  bf16 heads and one backbone for actor and critic, 4,070,925 parameters and 57.66 M matmul FLOPs per transition
  forward plus backward; the backbone's products run on FP8 operands (section 4.2).
- **PPO:** GAE (gamma 0.999, lambda 0.95), an advantage filter that keeps `|advantage| >= 0.01 x` an EMA of the batch
  maximum, 3 update epochs over the kept transitions in minibatches of 393,216, clipped policy loss, value loss,
  entropy, gradient norm clipped at 0.5 per group, a cosine schedule from 5e-4 to 0. The reference steps every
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
| `extensions.shared_network=true` | one backbone for actor and critic: 4,070,925 parameters, 57.66 M FLOPs forward plus backward | 92.4 ms | another model |
| `extensions.fp8_emulation=all` | the backbone's products on values rounded to FP8 (`forward`: weights and activations only) | 104.8 to 107.4 ms: slower, it exists to validate the numerics | another model; the files are the same |
| `extensions.fp8_kernels=native` | the same numbers from 8-bit operands on the FP8 tensor cores | 52.0 ms, against 85.7 ms for bf16 on the same tree (1.65 x) | the emulation's bits with `extensions.fp8_scaling=tensor` |
| `extensions.fp8_scaling=tensor_sticky` (default) | the native trunk's gradient scales stay while they are at most two binades too coarse | 3.8 to 4.2 % less per optimizer step in training | not the emulation's bits |
| `extensions.fp8_scaling=nvfp4` | NVFP4 operands for the trunk's forward products and input gradients | 51.1 ms | another model; never run at full scale (section 6.6) |
| `extensions.fp8_scaling=block` | MXFP8-style scales per block of 32 | slower as built (unfused) | kept as a tested option, unused |
| Muon (no setting since 2026-12-01; `extensions.optimizer=muon` before) | Muon for the hidden layers' weight matrices, AdamW for the rest (below) | +0.8 to 1.2 ms per optimizer step (RTX 5090, 196,608 rows, shared network; the stage "optimizer step: muon" 1.23 ms) | another optimizer; the same model files; in 1 T runs a final return of 6.263 (momentum 0.98) against AdamW's 5.652 (section 1.3) |

The defaults (since 2026-12-01) are the rows down to `extensions.fp8_kernels=native`, with `tensor_sticky` scales and
Muon. The design table with what each part changes is in `src/policy/README.md`. A model trained with FP8 loads
without it, and the evaluations run it with bf16 or float32 products.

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

- A run's saved settings that lack one of these keys read as the reference's value (`config_load_run_settings`, which
  `spc_eval` and the co-simulations' policy servers use): a file lacks the keys that came after it was written (the
  first runs' `config_full.yaml` has no `extensions` design key, the reference's `config.yaml` no `extensions`
  section), so every run evaluates as the design it trained.
- **The optimizer has no setting back:** Muon steps the hidden weight matrices and AdamW the rest (section 4.2). AdamW
  for every parameter, the reference's, was `extensions.optimizer=adamw` until 2026-12-01 (user: "you can remove the
  old option"); it remains only as the update's mode for the tests against PyTorch (`PpoSettings::muon`) and in
  `spc_bench ... adamw`. The setting is refused in a config file or override with that note, read past in a run's
  saved settings, and a trainer state of AdamW is refused (`src/ppo/checkpoint.hpp`).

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

- **MFU** is the model's matmul FLOPs divided by what the tensor cores could do in the same time, with each number
  format counted against its own measured peak: `(FLOPs_bf16 / peak_bf16 + FLOPs_fp8 / peak_fp8) / time`
  (`trainer_flop_window`). The peaks are measured at start-up: 466.8 (bf16), 933.5 (FP8) and 1,865 (FP4) TFLOP/s on a
  PRO 6000. `MFU_train` and `profile/update_seconds` contain each rank's wait for the slowest rank's rollout.
- Counted FLOPs of the update: FP8 products 73.4 %, the encoders' second-layer weight gradient 19.7 % (counted as the
  dense product, computed as a sparse sum), the heads 5.5 %, the encoders' first layers 1.4 %.
- With 60 % of an epoch in the update, 1 % of update time is about 0.6 % SPS.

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
- **Second-layer weight gradients** (`slot_encoder_w2_kernel`) are FMA gather kernels on the CUDA cores (tensor pipe 0
  %, issue slots 62 %). No number format helps them. A tensor-core form would be the dense product over all slots, 4
  to 35 times the work.
- **128-wide encoders** still run the first, generic kernels: 77 instructions per output value against 26 in the
  second kernels.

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
MFU was the ceiling for that design without new encoder kernels.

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
  training (`MFU_train` 54.9 against 54.7 %). An optimizer step of an 8-GPU run takes 0.15 s at 1,048,576 rows.
- **It is a training hyperparameter:** fewer optimizer steps per epoch (10 to 14 instead of 31 to 40 with run 10770's
  kept counts), and more kept transitions left out. The filter keeps 4.2 to 5.4 M transitions per rank and epoch, all
  ranks trim to the smallest count, and each pass drops the partial minibatch at its end
  (`train.discard_partial_minibatch`): 96 % of the kept transitions are trained on per pass with 393,216 rows, 87 to
  92 % with 1,048,576. SPS between two minibatch sizes is therefore not like for like. The full run with 1,048,576
  rows and learning rate 0.001 (job 11043) ended 10 % below job 10770 in training return at the same SPS (section
  1.3).
- Host memory: 6.3 GiB per rank with 64 workers; 55 GiB for 8 ranks at run 0085's recipe.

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
| Skipping (row, slot) pairs that won no column | not built | Nearly every valid slot wins a column |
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
  length, its sums differ in the last bits, and nothing guarantees that it is faster.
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
  minibatch, so a training step costs more (sections 5 and 6.5).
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

**Whole trainings**
- **The half-scale copy of a full run** gives end-to-end numbers in minutes: 4 ranks on one socket of an idle node
  (`-w <node> --ntasks=4 --gres=gpu:4 --cpus-per-task=60 -m block:block --gres-flags=enforce-binding`), a finished
  run's final model (`load_model_path=<run>/final_model.safetensors`), `train.total_timesteps` set so that the
  learning-rate schedule sits at 99 %, `train.stop_after_epochs=8`, `runtime.measure_simulator_peak_seconds=8`, means
  of epochs 3 to 8. Twice its SPS predicted a full run to about 1 % (job 7630's binary: 16.93 M in the copy, 34.07 M
  logged at the run's end). The script that ran such sweeps was removed with the reference tooling:
  `git show 277ff0e:tools/cluster_collect_sweep.sbatch`.
- **Compare updates per optimizer step:** (epoch time - slowest rank's rollout) / optimizer steps. SPS,
  `profile/update_seconds` and `MFU_train` are confounded by the kept fraction and by the wait for the slowest rank:
  two runs of different numerics diverge and select different numbers of minibatches. For whole runs, fit the epoch
  time as a fixed part plus a time per optimizer step.
- **Short 2-rank checks** (100 epochs from scratch): compare three seeds each; one pair differing by 0.015 in
  explained variance was noise. Their update is two thirds of the epoch, and they cannot see late instabilities.
  `train.total_timesteps=250000000000` makes 2 ranks follow the 8-rank schedule.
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
  aborted after about 64 epochs (README.md section 12, Stage A).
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
  probability and stored its log-probability, down to -87. Found through the Muon study's KL outliers (section 12);
  `tests/ppo/test_ppo_kernels.cpp` (`rollout_step_never_takes_an_action_of_negligible_probability`) pins both ends
  of the draw. Every run up to then, AdamW's baselines included, trained with the old sampler.
- A new config key changes the golden configs: `tools/regenerate_goldens.sh 'test_trainer_config|eval_python_tests'`
  rewrites `tests/golden/config/` and, through `tools/make_wandb_golden.py` (needs `toolchain/python`), the wandb
  config goldens; then run the whole suite.

## 8. Evaluation

### 8.1 What runs

| Evaluation | Job (`eval/scripts/kesai/`) | What runs the policy | Duration on an 8-GPU node |
|---|---|---|---|
| Self-play | `2_eval_selfplay.sh` | `spc_eval`, one MPI rank per GPU | 40 to 49 min (the reference's Python job: 1 h 40 min to 2 h 13 min) |
| nuPlan Val14, reactive and non-reactive | `3_`, `4_eval_nuplan_*.sh` | `spc_nuplan_server`, one per scenario, started by the planner class nuplan-devkit imports | 16 to 18 min; about 1.1 GB per worker with its server |
| CARLA longest6, Leaderboard 1.0 and 2.0 | `5_`, `6_eval_longest6_v*.sh` | `spc_cosim_server`, one per route, started by `eval/cosim/carla_agent.py` | v1 about 1 h 5 min, v2 25 min |
| AlpaSim | `7_eval_alpasim.sh` | `spc_alpasim` beside AlpaSim's own wizard and services | 34 min |

`submit_run_evals.sh` submits self-play, both nuPlan evaluations, longest6 v2 and AlpaSim (since 2026-11-29: "when
you run eval suites include alpasim"); longest6 v1 only when asked for (since 2026-11-26, section 2.4). Each job writes into `<run directory>/eval/` and reports its headline number to the
run's wandb page as `final_eval/...`. `eval/README.md` has the jobs' settings, the environments they use outside the
project folder (conda environments, CARLA, nuplan-devkit, AlpaSim: only read) and the job home that keeps their writes
inside.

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
  model gives the same official score (0.7901), the same discrete metrics in every scene.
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
- **Training return:** run 0085's seeds span 5.867 to 5.931. A 1 % criterion equals that spread.
- **Lane-centre rate in self-play:** seeds of one recipe differ by about 0.010. It rose from 0.809 to 0.830 over a
  run's last quarter and moves by up to 0.05 within 500 epochs of continued training: never set an unfinished
  checkpoint against finished runs.
- **The benchmark is not the training distribution:** time step 0.0667 s (training 0.3 s), the probability-weighted
  mean action, nominal reward coefficients at the upper end of their training range, all 70 lane, 50 boundary and 40
  partner slots filled, 9,000 steps. The comfort score falls from 0.99 at 0.3 s to 0.54 to 0.61 at the benchmark's
  step.
- Evaluations compare scenario by scenario only with the same shard layout. This repository runs 8 shards of 10,000.
- `eval/` must stay without an `__init__.py`: AlpaSim's aggregation runs as `python -m eval.aggregation.main` with our
  `eval/` first on `sys.path`, and AlpaSim's own `eval` is a regular package.
- A preempted or requeued training leaves a `final_model.safetensors` of the interrupted epoch: evaluate only after
  the job has completed (the evaluation jobs depend on it with `afterok`).

## 9. Cluster

### 9.1 Layout and limits

- Login node `kesai-00`; project folder `/cephfs/home/bjaeger/self_play_cpp`: a git clone of this repository (the user
  sets it up and updates it; section 12) with `toolchain/`, `.wandb_key` and `experiments/`. Nodes `rtx-00` to
  `rtx-07`: `rtx-01` and `rtx-06` have 7 GPUs and are for development, the others have 8.
- Partitions: `dev` allows this account 32 GPUs and 1,920 CPUs, shared with the user's own jobs; four 8-GPU jobs of
  480 CPUs fill it, and one more job of any size then waits (`QOSMaxCpuPerUserLimit`). `low` has no such limit and is
  preempted and requeued by any `dev` job.
- A tree that is not committed goes to the cluster as a copy under `experiments/scratch/trees/<name>` with a link to
  the project folder's `toolchain`, and is deleted after its jobs. Unpack with `tar xzmf`: plain `tar xzf` restores
  the dev PC's modification times, and a file that then looks older than its object file is silently not rebuilt.
- Every job that builds does so under `build/.build_release.lock` (`tools/with_build_lock.sh`), because all jobs build
  in one `build/release`.

### 9.2 What the user has approved

`CLAUDE.md` has the rules. A hook blocks every command that writes to a remote machine unless it begins with
`APPROVED_NETWORK_WRITE=1`, and the prefix must be the very first thing in the command. It stands for the user's
approval of exactly this:
- writing inside the project folder, submitting Slurm jobs on `rtx-01` and `rtx-06` (at most 7 GPUs in total), and
  cancelling jobs this project submitted (2026-11-20);
- a full 8-GPU training in `dev` once the user has approved that run, and the evaluations of a finished one. Every
  approval so far named one run and is used up; a full run to confirm an optimization needs the user's word again;
- the on-policy study (user, 2026-11-26, section 12): any number of 8-GPU trainings in `dev`, at most two jobs at a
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
- the Muon study (user, 2026-11-26, section 12: "Ablate it ontop of the config from above. You may run at most 1 8 GPU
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
- requests to the wandb server that create or update this trainer's runs in the projects `self_play_cpp` and
  `self_play_cpp_scratch` of the team `bern_jaeger-ke-sai`. No model upload, no deletion, no other project.

Once, for one benchmark (2026-11-24): a CPU-only job on another node with free CPUs.

### 9.3 Recipes and pitfalls

- **`srun --mpi=pmix` always:** the cluster has no default MPI plugin, and a plain `srun` starts every task as its own
  one-rank world. Open MPI's start-up can hang; `spc_train` exits with code 75 when `MPI_Init` does not return in
  time, and the job script retries. If `MPI_Init` ever fails again with the PMIx `gds_shmem2` error or a two-node job
  hangs, these worked around it: `PMIX_MCA_gds=hash`, `OMPI_MCA_pml=ob1`, `OMPI_MCA_btl=self,sm,tcp`,
  `OMPI_MCA_btl_tcp_if_include=192.168.20.0/24`.
- **CephFS shows a compute node new files late.** A job submitted in the command that created its checkout read an
  empty `CMakePresets.json`. Create the tree in one command and submit in a later one (`test -s CMakePresets.json`).
- **Preemption looks like success.** At SIGTERM the trainer finishes the epoch, writes its state and exits 0; a
  requeued job resumes with fresh simulator states. A check job therefore gets `--no-requeue` and one training per
  job, and the epoch count is read before any conclusion. `low` jobs lived 1 to 9 minutes on a busy night.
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
  cluster job too (`tools/cluster_build_test.sbatch`). Last whole suite on a PRO 6000 (job 11077): commit 00d4832
  with the eleven source and test files of the chunk-sizing fix as they are in bb41014, 91 passed and 1 skipped
  (`eval_python_tests`); commit 818d8ea's removal of the production-size parity cases was not in that tree. Its logs
  and those of the minibatch-size check (section 6.8, jobs 11035 to 11041, 11046, 11062) are in
  `experiments/logs/minibatch_check_2026-11-25/` of the project folder.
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

Under `experiments/` in the project folder: the twelve finished run directories of section 1.1 (and
`cpp_k_scaled_0085_2000`, cancelled at epoch 995), each with `slurm_logs/`, its evaluations in `eval/` and, except run
1, the tree it was trained from in `checkout/`. Also `reference_runs/` (`k_scaled_0085_1000`, `k_scaled_0086_1000`
with the AlpaSim result), `port_validation_run1/` (the validation results of the nuPlan port and the CARLA agent
merge), `wandb_ref/` (the reference's three seeds as uploaded) and `exp_misc/` (the scripts of the trainer comparison
among it). The reference's own runs and evaluations are in `/cephfs/home/bjaeger/PufferDrive/experiments/` and are
only read.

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

## 12. Open at the time of writing (2026-11-25, 19:45)

Other sessions were running these when this file was written. Their results belong in sections 1 and 6.8; remove an
item here when it is settled.

- **Muon study** (user, 2026-11-26; approval in section 9.2; ends Tuesday 2026-12-01 12:00). Question: does Muon
  (section 4.2), with its hyperparameters tuned, beat AdamW in `environment/episode_return` on job 10770's
  configuration? Baseline: job 10770, final return 5.686 (mean of the last 100 epochs, section 1.1); the
  configuration's three FP8 seeds ended between 5.633 and 5.686. **Answered 2026-11-29: yes**, Muon with its
  defaults ends at 6.217 on three seeds against AdamW's 5.652 (+10.0 %, every seed far outside the other's range;
  section 1.3). Tuning found more in the momentum: 0.98 ended at 6.267 and 6.259 (`k_0109_3000` and
  `k_0109_1000`; mean 6.263, +0.046 over 0.95's three seeds), 0.99 at 6.235; tuning done 2026-12-01. The best
  setting with 500 B samples (user, 2026-11-30: whether Muon needs fewer samples) ended at 6.004, level with AdamW's
  2 T run; open: its evaluations and those of the best 1 T run (`k_0109_3000`).
  - Setting: job 10770's command (section 2.4: seed 3000, 1 T samples, the design and FP8 options, learning rate
    5e-4 with the cosine schedule, AdamW on everything Muon does not step) with `extensions.optimizer=muon`. Tuned
    first: Muon's step size `extensions.muon_update_rms` (0.4 first, then 0.2 or 0.8 by what 0.4 shows, then between
    the best two); then `extensions.muon_momentum` and Muon's own weight decay `extensions.muon_weight_decay` at the
    best step size. That key came on 2026-11-26 for this study (null = `train.adam_weight_decay`, 0.01, which the
    AdamW parameters keep): job 10770 makes 311k optimizer steps (three passes over the full minibatches of the rows
    the advantage filter keeps), and at its learning rates a decay of 0.01 shrinks a weight without gradient to 0.43
    of its size over the run.
  - Procedure: one job (`muon_study`) holds one 8-GPU node of `dev` and runs the queued trainings one after another, so
    the study waits for a node once: `experiments/scratch/muon_study/study.sbatch` in the project folder (its header
    says how), the queue `queue.txt` next to it, built from the tree `experiments/scratch/trees/muon` (commit 4911894).
    A run that sets `extensions.muon_weight_decay` takes the programs of the tree `experiments/scratch/trees/muon_wd`
    (commit 045707b with the uncommitted change; tarball and diff in `experiments/scratch/muon_study/`), built by
    `experiments/scratch/muon_study/build_tree.sbatch` (a CPU-only job on `rtx-01`; job 11552 built it on 2026-11-26
    at 20:49) and copied into the run's
    `programs/` before the study job reaches it (the job copies its own build only into a run without programs).
    The tree `experiments/scratch/trees/muon_fix` is that one with the sampler fix (section 7; `sampler_fix.diff`
    beside the tarballs), built the same way by job 11610 on 2026-11-27. Both changes are in commit 2edddd5: the
    tree's changed code files are byte-identical to that commit's, whose one other code change (the plan cache of
    `src/gpu/linear.*`) acts only past 256 cuBLASLt plans, which a training with fixed minibatches never reaches.
    A run that at 2.5 h or later has a 30-minute mean return more than 0.6 below job 10770's at the same samples and
    below the best Muon run's is stopped (a `STOP` file in its directory), as in the on-policy study. In job 11470 a
    `STOP` file kills the run at once: that copy of the script signals `srun`, which takes SIGTERM as an abort (exit
    code 137; the last periodic checkpoint stays, the wandb run is not finished). `scancel --signal=TERM
    11470.<step>` ends a run there cleanly (the job then marks it `DONE`); the script now signals the ranks for
    later jobs. Run numbers are
    claimed with a plain `mkdir` of the next free `experiments/k_<n>_3000` when a run is queued (agreed with the
    on-policy study, which does the same); wandb group `muon`.
  - Local checks before the study (20 epochs of the fastest configuration with AdamW and with Muon at both step
    sizes, and a resume) are in `experiments/{adamw,muon}_smoke*` on the dev PC. The comparison:
    `experiments/scratch/muon_study/compare.py` on the dev PC (with the baselines' `metrics.jsonl` beside it). The
    baselines' seed spread by sample mark (section 1.4's measure): 1.52 to 2.02 at 100 B, 3.00 to 3.19 at 200 B,
    4.54 to 4.63 at 500 B, 5.16 to 5.22 at 700 B, 5.665 to 5.695 at 1 T.
  - Job 11470 (`muon_study`, submitted 2026-11-26 19:05, running on `rtx-07` since 2026-11-26 20:34; log
    `experiments/logs/muon_study_11470.log`).
  - Runs (mean return over the last 20 % of the samples before a mark, section 1.4; job 10770's three seeds: -0.19
    to -0.14 at 30 B, 1.52 to 2.02 at 100 B, 3.00 to 3.19 at 200 B, 3.56 to 3.81 at 300 B):
    - `k_0087_3000`, `extensions.muon_update_rms=0.4` (2026-11-26 20:36 to 2026-11-27 03:27, 6 h 51 min, done):
      **final return 6.187 against job 10770's 5.686** (mean of the last 100 epochs; 6.162 at 1 T against
      5.665 to 5.695), above even the 2 T run's 6.012. By mark: 1.17 at 30 B, 3.56 at 100 B, 4.26 at 200 B, 4.69 at
      300 B, 5.12 at 500 B, 5.58 at 700 B. At 2.55 h (348 B) the 30-minute mean was 4.79 against job 10770's 3.91
      over the same samples; job 10770's mean over as many epochs first reached 4.79 at 518 B (3.63 h). Median KL
      0.003 to 0.011 over the run (job 10770 0.002 to 0.008), clip fraction 0.10 against 0.087 at 2.5 h; entropy
      1.31 at the end (1.27); 38 to 46 M SPS, as job 10770.
    - KL outliers in `k_0087_3000`: 48 epochs have an `approx_kl` above 0.05 (up to 6e22, with policy losses up to
      6e9), from 37 % of the run on, while the median stays normal; job 10770 never exceeds 0.03, the other two
      seeds 0.058 and 0.047, the 2 T run 0.11. An epoch's KL k from one row is a ratio of about k times 393,216
      rows times the minibatches of a pass (about 11 late in the run): 0.05 is a log-ratio of 13, 6e22 one of 68, so
      the rollout had given that action a probability of e^-13 down to e^-68. A run draws an action of probability
      e^-30 legitimately about once in 10 runs, but the sampler's draw of exactly 0 took the first action of any
      nonzero probability in about 8 rows of every epoch (section 7, "Action sampling draws from (0, 1]", fixed in
      commit 2edddd5 on 2026-11-27). The second ingredient, rollout and training disagreeing that much on such an
      action's log-probability, appeared only with Muon (the AdamW runs had the same draws of 0). The clipped
      gradient of such a minibatch is essentially that one row's.
    - `k_0088_3000`, `extensions.muon_update_rms=0.8` (2026-11-27 03:27 to 06:02, stopped at 2.5 h): behind 0.4 at
      every mark (0.46 at 30 B, 3.17 at 100 B, 3.88 at 200 B, 4.21 at 300 B), still ahead of AdamW; at 335 B the
      30-minute mean was 4.34 against 0.4's 4.75 and job 10770's 3.88. Clip fraction 0.115. It had 82 KL outlier
      epochs (32 above 1e3) in its first 2,496, from epoch 335 on, where the 0.4 run had none: the sampler bug's
      damage grows with the step size, so this run says little about 0.8 itself. Stopped (by judgment, not the stop
      rule) for a run that the bug hardly touches.
    - `k_0091_3000`, `extensions.muon_update_rms=0.2` (2026-11-27 06:02 to 12:52, 6 h 47 min, done, the unchanged
      tree `muon`): **final return 6.044**, below 0.4's 6.187, above job 10770's 5.686. Level with 0.4 up to about
      700 B (by mark 0.50 at 30 B, 3.67 at 100 B, 4.41 at 200 B, 4.67 at 300 B, 5.18 at 500 B, 5.56 at 700 B; 0.4:
      1.17, 3.56, 4.26, 4.69, 5.12, 5.58), behind it from there (6.00 at 1 T against 6.16): the larger step pays in
      the last third, where the cosine schedule has made the steps small. Not one KL outlier in the whole run (max
      0.014); median KL 0.004 to 0.010, as 0.4's. (0089 and 0090 are the on-policy study's.)
    - Step size (final return): 0.2 6.044, 0.4 6.187 and with the fixed sampler 6.212, 0.6 6.224, 0.8 6.203 (both
      with the fixed sampler). The optimum is flat from 0.4 to 0.8: a larger step is behind in the middle of the run
      and catches up in its last fifth, a smaller one (0.2) is ahead from 100 B to 500 B and falls behind in the
      last third, where the cosine schedule has made the steps small. 0.4 learns fastest on the way at the same end.
    - `k_0094_3000`, `extensions.muon_update_rms=0.4` with the sampler fix (2026-11-27 12:52 to 19:45, 6 h 53 min,
      done, step 11470.3): **final return 6.212** against `k_0087_3000`'s 6.187 (6.165 at 1 T against 6.162). By
      mark 1.03 at 30 B, 3.46 at 100 B, 4.24 at 200 B, 4.62 at 300 B, 5.05 at 500 B, 5.55 at 700 B: a little behind
      `k_0087_3000` at every mark before the end. Not one KL outlier (max 0.022, job 10770's 0.030; median KL 0.003
      to 0.011 as in `k_0087_3000`): the fix removed them, but they had cost the 0.4 run no return that shows. The
      +0.025 is inside the 0.05 spread of the AdamW seeds' final returns, and the two runs together give a first
      measure of Muon's own run-to-run spread at 0.4. So the criterion for the AdamW run with the fix (above 6.24,
      `k_0087_3000`'s 6.187 plus that 0.05) is not met: that run is not queued, the AdamW runs with the old sampler
      stay the baseline, and 0.8 with the fix waits for 0.6's result. The run is `k_0087_3000`'s command with the
      programs of the tree `muon_fix`, copied by hand into its `programs/` (`built_from.txt`); its
      `config_full.yaml` differs from `k_0087_3000`'s only in the names and in `muon_weight_decay: null` (the
      start-up line says weight decay 0.01); the two runs draw the same random numbers, but the fix changes about 8
      actions in the first epoch already, and the trajectories drift apart from there. (0092 and 0093 are the
      on-policy study's.) Evaluations (user, 2026-11-27, section 9.2): the full suite, submitted 2026-11-27 19:53
      from the tree `muon_fix`'s `eval/` as earlier runs' were from their trees: jobs 11723 (nuPlan reactive), 11724
      (nuPlan non-reactive), 11725 (self-play), 11726 (longest6 v2), 11727 (longest6 v1, so that every column of job
      10770's row in section 1.2 has its counterpart); AlpaSim has no number of job 10770 to compare with. Logs in
      the tree's `eval/experiments/logs/`, results in the run's `eval/`, each job reports to wandb at its end. With
      three other 8-GPU jobs of this account in `dev` they get one node at a time. Results so far: nuPlan reactive
      0.9017 (job 10770: 0.9063; nuPlan is deterministic, the reference's ten runs span 0.013), non-reactive 0.8649
      (job 10770: 0.8804, the recipe's other seeds 0.8747 and 0.8739; the reference's ten runs 0.8526 to 0.8864),
      **self-play 564,025 km per infraction** (32 infractions in 18.05 M km, so about +-18 %; job 10770: 128,529,
      136 in 17.48 M km; the recipe's best seed 307,443; run 0085's seeds 561,000 to 949,000), collision rate
      1.3e-5 (5.6e-5), at fault 6e-6 (3e-5), progress ratio 0.752 (0.728), lane-centre rate 0.815 (0.824), comfort
      score 0.523 (0.615); 38 min. longest6 v2 DS 68.75 +- 0.29 (job 10770: 76.41 +- 3.54; the recipe's other
      seeds 64.97 and 65.58; route completion 88.6 % against 96.2 %, 86.7 % and 81.9 %; agent blocked 0.152 per
      km against 0.035, 0.131 and 0.199): inside the recipe's seed range, where job 10770 is the high end.
      longest6 v1 DS 88.63 +- 1.38 (job 10770: 90.84 +- 1.22, the other seeds 89.77 and 90.09). All five ended by
      2026-11-28 05:11 and reported themselves to wandb; the run's rows are in sections 1.1 and 1.2. In short: far
      better in self-play (4.4 times job 10770's km per infraction, 1.8 times the recipe's best seed), the same in
      nuPlan and CARLA within what one evaluation and the seeds resolve (non-reactive nuPlan at the low edge). Job 11719
      (`experiments/scratch/muon_study/build_eval_programs.sbatch`, CPU only on `rtx-01`) built the evaluation
      programs in that tree beforehand, under the lock the evaluation jobs take (2026-11-27 18:14, 39 s; `spc_train`
      and `spc_wandb` were left as they were).
    - `k_0097_3000`, 0.4 with `extensions.muon_weight_decay=0.1` (Moonshot's value; with job 10770's learning rates
      and step count the sum of learning rate times decay is 8.5 against 0.85 at 0.01, so a weight without gradient
      shrinks to 2e-4 of its size over the run instead of to 0.43; 2026-11-27 19:45 to 2026-11-28 02:35, 6 h 50 min,
      done, step 11470.4, sampler fix): **final return 6.205** against `k_0094_3000`'s 6.212, the same within the
      noise, but behind it for nine tenths of the run: by mark 0.92 at 30 B, 3.45 at 100 B, 3.93 at 200 B, 4.23 at
      300 B, 4.76 at 500 B, 5.41 at 700 B, 6.11 at 1 T (0.01: 1.03, 3.46, 4.24, 4.62, 5.05, 5.55, 6.17); by 50 B
      window from 700 B 5.69, 5.82, 5.96, 6.09, 6.19, 6.21 against 5.85, 5.93, 6.06, 6.16, 6.22, 6.23, so it caught
      up only in the last 100 B, where the learning rate and with it the decay have nearly vanished. Entropy over
      the last 100 epochs 1.346 against 1.320. No KL outlier (max 0.016). So the stronger decay slows the learning
      and buys nothing at the end: Muon's weight decay stays at 0.01 (null).
    - `k_0098_3000`, 0.6 with the sampler fix (2026-11-28 02:35 to 09:33, 6 h 58 min, done, step 11470.5): **final
      return 6.224** against 0.4's 6.212 (`k_0094_3000`), level within the noise. By mark 0.54 at 30 B, 3.43 at
      100 B, 4.11 at 200 B, 4.48 at 300 B, 4.99 at 500 B, 5.46 at 700 B, 6.17 at 1 T (0.4: 1.03, 3.46, 4.24, 4.62,
      5.05, 5.55, 6.17); by 50 B window from 700 B 5.76, 5.93, 6.05, 6.17, 6.23, 6.25 against 0.4's 5.85, 5.93,
      6.06, 6.16, 6.22, 6.23: behind in the middle, level from 750 B, a little ahead in the last 100 B. No KL outlier
      (max 0.018); entropy over the last 100 epochs 1.321 (1.320). SPS 40.09 M, MFU 42.4 %.
    - `k_0099_3000`, 0.4 with `extensions.muon_momentum=0.9` (2026-11-28 09:33 to 16:23, 6 h 49 min, done, step
      11470.6, sampler fix): **final return 6.074** against 0.95's 6.212 (`k_0094_3000`). Behind from 30 B on: by
      mark 0.65 at 30 B, 3.35 at 100 B, 4.08 at 200 B, 4.41 at 300 B, 5.02 at 500 B, 5.42 at 700 B, 6.02 at 1 T
      (0.95: 1.03, 3.46, 4.24, 4.62, 5.05, 5.55, 6.17); by 50 B window from 700 B 5.68, 5.81, 5.91, 6.01, 6.08,
      6.09 against 5.85, 5.93, 6.06, 6.16, 6.22, 6.23. Unlike the larger decay and the larger step it does not
      catch up at the end: 0.14 behind, nearly three times the AdamW seeds' spread. Entropy over the last 100
      epochs 1.319 (1.320). One KL outlier epoch (0.055 at epoch 2900, 389 B; otherwise at most 0.042), where the
      0.95 runs with the fix have none. So the momentum stays at 0.95; the other side, 0.98, is untested. SPS
      41.00 M, MFU 42.4 %.
    - `k_0104_3000`, 0.8 with the sampler fix (2026-11-28 16:23 to 23:25, 7 h 02 min, done, step 11470.7): **final
      return 6.203**, level with 0.4's 6.212 and 0.6's 6.224. By mark 0.41 at 30 B, 3.36 at 100 B, 3.91 at 200 B,
      4.28 at 300 B, 4.83 at 500 B, 5.35 at 700 B, 6.14 at 1 T (0.4: 1.03, 3.46, 4.24, 4.62, 5.05, 5.55, 6.17); by
      50 B window from 700 B 5.65, 5.82, 6.00, 6.12, 6.21, 6.22 against 0.4's 5.85, 5.93, 6.06, 6.16, 6.22, 6.23
      and 0.6's 5.76, 5.93, 6.05, 6.17, 6.23, 6.25: the furthest behind in the middle, level only in the last
      100 B. So the end gain does not go on above 0.6, and twice Muon's step relative to AdamW's buys nothing. No
      KL outlier (max 0.021, where the old sampler had given the first 0.8 run 82). Median clip fraction 0.140,
      0.119 and 0.108 in the first tenth, the next two tenths and the two after (0.4: 0.122, 0.107, 0.096), the same
      as 0.4's from the middle on (0.026 against 0.028 in the last twentieth); entropy over the last 100 epochs
      1.316. SPS 39.73 M, MFU 42.6 %, update 2.07 s (0.4: 2.00 s).
    - `k_0094_1000`, seed 1000 of the default 0.4 (2026-11-28 23:25 to 2026-11-29 06:15, 6 h 50 min, done, step
      11470.8): **final return 6.212**, the same as seed 3000's 6.212; the AdamW seed 1000 (job 7498) ended at
      5.636, so +0.576 (seed 3000: +0.526 over job 10770's 5.686). The two Muon seeds part early (0.29 against 1.03
      at 30 B, 3.15 against 3.46 at 100 B, 3.97 against 4.24 at 200 B) and are level from 300 B on (4.58, 5.08,
      5.55, 6.17 at 300 B, 500 B, 700 B and 1 T against 4.62, 5.05, 5.55, 6.17); by 50 B window from 700 B 5.85,
      5.95, 6.07, 6.16, 6.22, 6.24 against seed 3000's 5.85, 5.93, 6.06, 6.16, 6.22, 6.23 and AdamW seed 1000's
      5.42, 5.51, 5.61, 5.67, 5.71, 5.69. One KL outlier epoch (0.073 at epoch 1736, 233 B, policy loss 0.010), in
      the range of the AdamW seeds' maxima (0.030, 0.058, 0.047). Entropy over the last 100 epochs 1.321 (AdamW
      seed 1000: 1.297). SPS 40.90 M, MFU 42.2 %.
    - `k_0094_2000`, seed 2000 of the default 0.4 (2026-11-29 06:15 to 13:04, 6 h 49 min, done, step 11470.9):
      **final return 6.228**; the AdamW seed 2000 (job 7630) ended at 5.633, so +0.595. By mark 0.64 at 30 B, 3.49
      at 100 B, 4.10 at 200 B, 4.57 at 300 B, 5.11 at 500 B, 5.59 at 700 B, 6.19 at 1 T; by 50 B window from 700 B
      5.89, 5.98, 6.09, 6.19, 6.24, 6.25 against AdamW seed 2000's 5.39, 5.52, 5.59, 5.66, 5.72, 5.68. No KL
      outlier (max 0.015). Entropy over the last 100 epochs 1.317 (AdamW seed 2000: 1.304). SPS 41.03 M, MFU 42.5 %.
    - **Answer on three seeds** (section 1.3): Muon 6.212, 6.212, 6.228 (mean 6.217, standard deviation 0.009)
      against AdamW 5.686, 5.636, 5.633 (mean 5.652, 0.030): +0.566, +10.0 %, per seed +0.526, +0.576, +0.595.
      The Muon seeds' 50 B means reach AdamW's mean final return at 680 to 696 B (68 to 70 % of the samples).
    - `k_0107_3000`, the AdamW part's learning rate halved with Muon's step and every decay as at 0.4
      (`train.learning_rate=0.00025 extensions.muon_update_rms=0.8 train.adam_weight_decay=0.02`, checked in its
      `config_full.yaml`; 2026-11-29 13:04 to 19:58, 6 h 54 min, done, step 11470.10): **final return 6.147**
      against the default's three seeds 6.212 to 6.228, so 0.07 behind, four times their range. Level with them up
      to 800 B: by 100 B window from 500 B 5.35 and 5.62 against 5.32 to 5.38 and 5.60 to 5.64, by 50 B window
      from 700 B 5.83, 5.94 against 5.85 to 5.89, 5.93 to 5.98; behind from there: 6.04, 6.12, 6.18, 6.18 against
      6.06 to 6.09, 6.16 to 6.19, 6.22 to 6.24, 6.23 to 6.25. The pattern of Muon's smaller step 0.2: the loss
      comes in the last fifth, where the schedule has made the steps small. Entropy (1.320), value loss (0.144
      against 0.146 to 0.147) and explained variance (0.989) over the last 100 epochs as the defaults'; no KL
      outlier (max 0.016). So the colleague's "higher learning rate for Muon than for Adam" does not pay here
      either way: raising Muon's step (`k_0104_3000`, 0.8) ended level, lowering AdamW's costs 0.07; what the
      AdamW part (the input and output layers, biases, norms) needs is its own step at the end, which
      `k_0108_3000` (doubled) tests. SPS 40.50 M, MFU 42.4 %.
    - `k_0108_3000`, the AdamW part's learning rate doubled with Muon's step and every decay as at 0.4
      (`train.learning_rate=0.001 extensions.muon_update_rms=0.2 train.adam_weight_decay=0.005`, checked in its
      `config_full.yaml`; 2026-11-29 19:58 to 2026-11-30 02:45, 6 h 46 min, done, step 11470.11): **final return
      6.230**, level with the default's three seeds (6.212 to 6.228, mean 6.217). Behind them on the way: 4.34 at
      300 B against 4.57 to 4.62, by 50 B window from 700 B 5.81, 5.90, 6.02 against 5.85 to 5.89, 5.93 to 5.98,
      6.06 to 6.09; level in the last 150 B (6.13, 6.21, 6.24 against 6.16 to 6.19, 6.22 to 6.24, 6.23 to 6.25).
      The pattern of Muon's larger steps (0.6, 0.8). Entropy over the last 100 epochs 1.312 (1.317 to 1.321), value
      loss and explained variance as the defaults'; no KL outlier (max 0.017). So the AdamW part's learning rate has
      the flat optimum that Muon's step has: half costs 0.07 at the end, twice ends level and learns more slowly on
      the way; 5e-4 stays. SPS 41.31 M, MFU 42.5 %.
    - `k_0109_3000`, 0.4 with `extensions.muon_momentum=0.98` (checked in its `config_full.yaml`; 2026-11-30 02:45
      to 09:30, 6 h 45 min, done, step 11470.12): **final return 6.267**, the first setting above the default's
      three seeds (6.212 to 6.228, mean 6.217): +0.050 over their mean, +0.039 over the best. Ahead of them at every
      mark: 1.53 at 30 B (0.29 to 1.03), 3.79 at 100 B (3.15 to 3.49), 4.38 at 200 B (3.97 to 4.24), 4.76 at
      300 B (4.57 to 4.62), 5.24 at 500 B (5.05 to 5.11), 5.74 at 700 B (5.55 to 5.59), 6.22 at 1 T (6.17 to
      6.19); by 100 B window from 500 B 5.53, 5.79 against 5.32 to 5.38, 5.60 to 5.64, by 50 B window from 700 B
      5.93, 6.03, 6.12, 6.21, 6.27, 6.29 against 5.85 to 5.89, 5.93 to 5.98, 6.06 to 6.09, 6.16 to 6.19, 6.22 to
      6.24, 6.23 to 6.25. With momentum 0.9's 6.074 a steady trend: 0.9 6.074, 0.95 6.217, 0.98 6.267. Entropy over
      the last 100 epochs 1.304, the lowest of the Muon runs (the defaults 1.317 to 1.321); value loss and explained
      variance as the defaults'; no KL outlier (max 0.023). SPS 41.41 M, MFU 42.6 %, update 1.95 s. One seed: seed
      1000 is queued, and 0.99 after it.
    - `k_0110_3000`, 0.4 with `extensions.muon_weight_decay=0` (the AdamW part keeps 0.01; 2026-11-30 09:30 to
      16:25, 6 h 55 min, done, step 11470.13): **final return 6.150**, 0.067 below the default's three seeds (6.212
      to 6.228), four times their range. Level with them to 500 B (0.89 at 30 B, 3.51 at 100 B, 4.20 at 200 B,
      4.66 at 300 B, 5.09 at 500 B; they 0.29 to 1.03, 3.15 to 3.49, 3.97 to 4.24, 4.57 to 4.62, 5.05 to 5.11),
      behind from 700 B on: 5.50 at 700 B, 6.13 at 1 T (5.55 to 5.59, 6.17 to 6.19); by 50 B window from 700 B
      5.81, 5.91, 6.03, 6.13, 6.18, 6.17 against 5.85 to 5.89, 5.93 to 5.98, 6.06 to 6.09, 6.16 to 6.19, 6.22 to
      6.24, 6.23 to 6.25. Entropy (1.319), value loss (0.147) and explained variance (0.989) over the last 100
      epochs as the defaults'; no KL outlier (max 0.023). The loss at the end is that of the smaller steps (Muon's
      0.2, the AdamW part's half): Muon's update has a fixed size, so weights that no decay holds back take
      relatively smaller steps as they grow. Weight decay (final return): 0 6.150, 0.01 6.217 (three seeds), 0.1
      6.205 (slower on the way); 0.01 (null) stays. SPS 40.42 M, MFU 42.3 %.
    - `k_0109_1000`, seed 1000 of momentum 0.98 (2026-11-30 16:25 to 23:13, 6 h 48 min, done, step 11470.14):
      **final return 6.259**, next to seed 3000's 6.267, so 0.98 holds: mean 6.263 against the default's 6.217
      (three seeds, 6.212 to 6.228), +0.046; per seed +0.047 (against `k_0094_1000`'s 6.212) and +0.055. By mark
      0.56 at 30 B, 3.55 at 100 B, 4.26 at 200 B, 4.61 at 300 B, 5.16 at 500 B, 5.71 at 700 B, 6.21 at 1 T (the
      default's seed 1000: 0.29, 3.15, 3.97, 4.58, 5.08, 5.55, 6.17; the three at 300 B 4.57 to 4.62): ahead of
      all three default seeds from 500 B on; by 100 B window from 500 B 5.50, 5.75 against 5.32 to 5.38, 5.60 to
      5.64, by 50 B window from 700 B 5.93, 6.00, 6.11, 6.19, 6.25, 6.28 against 5.85 to 5.89, 5.93 to 5.98, 6.06
      to 6.09, 6.16 to 6.19, 6.22 to 6.24, 6.23 to 6.25. Entropy over the last 100 epochs 1.311 (seed 3000 1.304,
      the defaults 1.317 to 1.321); value loss (0.145) and explained variance (0.989) as the defaults'; no KL
      outlier (max 0.019). SPS 41.13 M, MFU 42.4 %, update 1.96 s.
    - `k_0112_3000`, 0.4 with `extensions.muon_momentum=0.99` (2026-11-30 23:13 to 2026-12-01 06:08, 6 h 55 min,
      done, step 11470.15; 0111 is another study's): **final return 6.235**, below both 0.98 seeds (6.267, 6.259),
      at the top of the default's (6.212 to 6.228). The fastest start of all runs (1.64 at 30 B, 3.80 at 100 B),
      then behind 0.98: 4.25 at 200 B, 4.56 at 300 B, 5.20 at 500 B, 5.64 at 700 B, 6.13 at 1 T (0.98: 4.26 to
      4.38, 4.61 to 4.76, 5.16 to 5.24, 5.71 to 5.74, 6.21 to 6.22); by 50 B window from 700 B 5.84, 5.90, 6.00,
      6.08, 6.18, 6.24 against 0.98's 5.93, 6.00 to 6.03, 6.11 to 6.12, 6.19 to 6.21, 6.25 to 6.27, 6.28 to 6.29.
      Entropy over the last 100 epochs 1.187, far below every other Muon run (1.30 to 1.35), with a higher clip
      fraction at the end (median 0.040 in the last twentieth, the defaults about 0.027); value loss and explained
      variance as the defaults'; no KL outlier (max 0.034). SPS 40.48 M, MFU 42.3 %. Momentum (final return): 0.9
      6.074, 0.95 6.217 (three seeds), 0.98 6.263 (two seeds), 0.99 6.235: the optimum is near 0.98.
    - **Tuning done** (2026-12-01 06:08): the best setting is step 0.4, momentum 0.98, weight decay 0.01, the AdamW
      part at the learning rate 5e-4 (`extensions.optimizer=muon extensions.muon_update_rms=0.4
      extensions.muon_momentum=0.98`), 6.263 on two seeds against 0.95's 6.217 on three and AdamW's 5.652; the
      code's default since 2026-12-01 (section 11). An AdamW run with the fixed sampler would need the user's go (its
      criterion of 2026-11-27 was not met) and the tree `muon_fix`: AdamW alone left the code on 2026-12-01. Every
      run from `k_0094_3000` on took the programs of the tree
      `muon_fix`, copied by hand, and was checked with `spc_train --print-config` before it was queued. (0095,
      0096, 0100 to 0103, 0105, 0106, 0111, 0113 and 0115 are other studies'.)
    - **500 B run and evaluations** (user, 2026-11-30: "after you are done tuning later run a run with the best
      found configuration and 500B samples, including all evals (with alpasim). I would like to know if we can
      reduce samples with the better optimizer. Also do all evals on the best run with 1T samples so we can
      compare."): `k_0114_3000`, the best setting with `train.total_timesteps=500000000000` (the cosine schedule
      spans the 500 B), seed 3000, momentum 0.98 (the best setting, above), queued 2026-11-30 14:05; ran 2026-12-01
      06:08 to 09:39 (step 11470.16, 3 h 32 min, done): **final return 6.004** (section 1.3). The 1 T run evaluated
      is the best setting's seed 3000, `k_0109_3000`, the seed of job 10770 and of
      `k_0114_3000`: its five evaluations were submitted 2026-12-01 06:10, jobs 12249 (nuPlan reactive), 12250
      (nuPlan non-reactive), 12251 (longest6 v2), 12252 (self-play) and 12253 (AlpaSim). Both runs get
      `submit_run_evals.sh`'s five (nuPlan reactive and non-reactive, longest6 v2, self-play, AlpaSim) from the tree
      `experiments/scratch/trees/carl_gf`, whose `spc_alpasim` gave job 10770's AlpaSim score: its changes against
      `muon_fix` touch only the CaRL reward mode (the default writes the same bits, `sim/README.md`) and the value
      head's own inputs of CaRL runs. The 500 B run's were submitted 2026-12-01 09:46: jobs 12261 (nuPlan
      reactive), 12262 (nuPlan non-reactive), 12263 (longest6 v2), 12264 (self-play) and 12265 (AlpaSim); the study
      job was ended with its `END` file at 09:46. Open: the ten evaluations, then rows in section 1.2.
      Expectation was 5.7: in the AdamW runs, ending the schedule at 1 T instead of 2 T was worth +0.28 at 1 T (job
      10770's 5.686 against the 2 T run's 5.408 over the last 100 epochs before 1 T), and `k_0109_3000` had 5.40
      over the last 100 epochs before 500 B (momentum 0.95: 5.17 to 5.19). Ending the schedule at 500 B was worth
      +0.60 to Muon.

- **On-policy study** (user, 2026-11-26; approval in section 9.2; ends Tuesday 2026-12-01 12:00). Question: does
  full on-policy PPO, one optimizer step per rollout, match or beat job 10770's final return (5.686) in the same
  wall-clock time (6 h 47 min) on 8 GPUs with the same model (the new defaults' design and FP8 settings, section 2.4)?
  And does the advantage filter help there? Only the best run is evaluated (nuPlan both, longest6 v2, self-play).
  - Setting: `train.update_epochs=1` and `train.minibatch_size` = `train.max_minibatch_size` = the rollout's rows per
    GPU, so the kept rows form the one minibatch (`src/ppo/ppo_epoch.cpp`); the loss is a mean over them, so a
    varying count changes the noise of a step, not its size. The PPO clip and the value clip are inert (ratio 1).
    "Filter off" is `train.adv_filter_threshold_scale=1e-9`: it drops only the last step of each rollout, which the
    reference's GAE convention gives advantage 0 (its reward is never used: 1/T of the simulation is wasted). Per
    run: `train.checkpoint_interval` for one checkpoint per about 10 min, `tb=false`, seed 3000 (the baseline's).
  - Dimensions: rows per optimizer step per GPU from about 160k to 1.5 M (the old minibatch, 393,216, was the
    largest that converged with three passes, and fewer steps was the likely reason, user), shaped as workers per GPU
    (`vec.num_envs` 128, 64, 32) times rollout length (`train.bptt_horizon` 4 to 32); learning rate (start: 5e-4 at
    about 315k rows, 1e-3 at 1.5 M, square-root rule); filter (off, threshold 0.01, top-k with
    `train.adv_filter_fixed_minibatch_count=1`); then `train.ent_coef` and `train.vf_coef`. Not tuned: model,
    environment, gamma, AdamW, `max_grad_norm`.
  - Procedure: Stage A times every shape (short trainings on one node, also from job 10770's final model for the
    late-run counts) and gives each run's `train.total_timesteps` for about 6 h 45 min. Then full-length runs, two at
    a time, against job 10770's return over wall-clock time (2.76 at 1 h, 3.85 at 2 h, 4.25 at 2.5 h, 4.43 at 3 h,
    5.00 at 4 h, 5.45 at 5 h, 5.69 at the end); a run whose 30-minute mean at 2.5 h is more than 0.6 below both that
    curve and the best on-policy run is stopped (the three FP8 seeds were 0.2 to 0.4 apart mid-run, once 1.0). Rounds:
    (1) about 315k rows (128 workers, T 4, lr 5e-4) against about 1.5 M (128 workers, T 16, lr 1e-3); (2) toward the
    winner; (3) the filter at the best size (threshold and top-k on a rollout about three times larger); (4) learning
    rate, entropy, `vf_coef`; (5) combination, a second seed if time is left. Final return: the mean of the last 100
    epochs and the mean over the last 5.4 min (the span of the baseline's last 100 epochs).
  - Tree `experiments/scratch/trees/onpolicy` (commit 36ec38c with `plan_cache.patch`; it samples actions as job 10770
    did, without the sampler fix of 2026-11-27 in section 7: every on-policy step so far had a clip fraction of 0,
    so the rare draw of 0 cannot have blown up a step); wandb `self_play_cpp`, group `onpolicy`; Stage A's
    trainings in `experiments/scratch/onpolicy_stage_a/`. Run names: the next free `k_<n>_3000` from 0087 on, shared
    with the Muon study (its own item): a number is claimed by a plain `mkdir experiments/k_<n>_3000` in the project
    folder right before the run is queued (it fails when the folder exists), so the two studies' numbers interleave.
  - From 2026-11-27 11:20 the trainings run through `experiments/scratch/onpolicy_study/study.sbatch` in the project
    folder (the Muon study's script; its header says how): an 8-GPU job holds a node and trains the lines of
    `queue.txt` beside it one after another, each job taking the first line that no other job has claimed (the
    symbolic link `CLAIM` in the run directory), at most two jobs at a time. A `STOP` file in a run directory ends
    that run after its epoch (marked `STOPPED`), `END_<job id>` ends a job, and at 2026-12-01 10:00 both end, so that
    the best run's evaluations finish by 12:00. Jobs 11698 (after job 11622) and 11699 (after job 11624).
  - From 2026-11-27 13:25 the tree also carries `value_logging.patch` (beside `TREE_COMMIT.txt`, sha256 314cbfae...):
    the main tree's `losses/discounted_returns` and the new `losses/value_mean` (the critic's mean prediction,
    `src/ppo/README.md`), logging only. Every run from `k_0095_3000` on has them.
  - Stage A (job 11414, `rtx-02`, 2026-11-26 20:10 to 20:45; `experiments/scratch/onpolicy_stage_a/`): every
    training from scratch aborted after 64 epochs: the cuBLASLt plan cache held at most 256 shapes and the step's
    row count changes every epoch (fixed since: section 7.2; the tree carries `plan_cache.patch`). The three from
    job 10770's final model stopped at once: they load its counters, already at 1 T samples. Measured over the 64
    epochs (128 workers unless named): T 4: 94 ms per epoch (rollout 45, update 49), 294k trained rows per GPU and
    step, 44.5 M SPS; T 8: 187 ms, 689k, 44.9 M; T 16: 374 ms, 1.45 M, 44.9 M; T 32: 753 ms, 3.0 M, 43.7 M; T 16 with
    the threshold filter: 245 ms, 616k (kept 0.40), 65.2 M; 64 workers T 4: 54 ms, 147k, 38.3 M; 64 workers T 8:
    104 ms, 343k, 40.1 M; 32 workers T 8: 71 ms, 171k, 29.8 M; 32 workers T 16: 138 ms (123 ms with
    `vec.batch_size=8`), 363k, 30.5 M (33.7 M). The fixed cost per epoch is about 0. **At learning rate 5e-4 the
    policy collapsed in every shape:** entropy from 2.48 to 0.0 to 0.3 within 63 steps, against 1.60 for job 10770
    after 63 epochs (about 2,400 steps). With Adam every step moves each weight by about the learning rate, and
    on-policy nothing like the PPO clip stops steps that keep pointing the same way.
  - Stage A2, the learning-rate scan (submitted 20:53): the first 20 minutes of full-length trainings (1 T samples
    scheduled) at 1e-4, 3e-5 and 1e-5, for 128 workers with T 4 (job 11556) and T 16 (job 11557), in
    `experiments/scratch/onpolicy_stage_a2/`. The whole suite on the patched tree (job 11558, `rtx-06`): 91 passed,
    `eval_python_tests` skipped. At 1e-4 both shapes learned to stand still within 1 to 2 minutes (speed 0.00,
    episodes of the full 1,200 steps, no goals, return -1.36 against +0.13 for job 10770 at 20 min; entropy 0.0 at
    T 4, 1.0 at T 16 with the acceleration settled). Job 10770 slowed down too (speed 1.51 at 1 min, 0.49 at 5 min)
    but kept its entropy near 1.5, found goals at 10 minutes and drove at speed 2.4 at 20 minutes. At 3e-5 and 1e-5
    every training stood still too, only later: T 4 after about 2 minutes at both rates, T 16 after 2 to 3 (3e-5) and
    3 to 5 minutes (1e-5); all at a return of about -1.35. A smaller step delays the collapse, it does not prevent it.
  - Stage A3 (submitted 22:10, `experiments/scratch/onpolicy_stage_a3/`): two explanations, 20 minutes each at 3e-5.
    Exploration dies before a goal is ever reached: `train.ent_coef` 0.05 and 0.2 at 128 workers, T 16 (job 11586).
    Short rollouts bias the advantages toward the immediate crash penalties: the same 2.1 M rows per step as 32 workers
    x T 64 and 16 workers x T 128, the baseline's length (job 11587). Result: **the rollout length is not the cause**
    (T 64 and T 128 stood still after 2 to 3 minutes); **the entropy coefficient is**: at 0.05 and 0.2 the policy kept
    its entropy (2.0 to 2.3) and its speed (0.7 to 1.0) and the return rose steadily (0.05: -0.89 at 1 min, -0.48 at
    20 min; 0.2: -0.64), but slowly: no goals and 25-step episodes at 20 minutes. A reading: in PPO the clip ends a
    row's policy gradient after the first few of job 10770's ~30 steps per rollout, while the entropy term acts in
    all of them, so the 0.01 weighs far more there than in one unclipped step.
  - Stage A4 (submitted 2026-11-27 00:05, `experiments/scratch/onpolicy_stage_a3/`, 20 minutes each): with the
    entropy holding, faster rates. T 16: 1e-4 and 3e-4 at 0.05, 1e-4 at 0.02 (job 11594); T 4: 3e-5 and 1e-4 at
    0.05, 3e-5 at 0.02 (job 11595). Result at 20 minutes (job 10770: +0.13): 0.02 stood still within 4 minutes in
    both shapes; at 0.05 no training stood still and none reached a goal yet (entropy 1.9 to 2.0, episodes of 25 to 40
    steps): T 16 1e-4 -0.41, 3e-4 -0.43 (flat after 10 minutes), T 4 3e-5 -0.42, 1e-4 -0.36.
  - Stage A5 (job 11606, 2026-11-27 02:30): T 4 1e-4 at 0.03; T 4 3e-4 at 0.05; T 16 1e-4 at 0.05 with the
    threshold filter (0.01).
  - Why one step per rollout ends standing still (2026-11-27): **a local optimum of the objective the trainer
    optimizes, not a biased gradient** (measured by `onpolicy_diag_T16_lr1e-4_ent0.02`, job 11699, 14:08 to 14:31:
    Stage A4's training that stood still within 4 minutes, 3,000 epochs, with `losses/value_mean`; 1-minute means):

    | Minute | Speed | Episode length | `environment/episode_return` | `losses/value_mean` (the critic) | Correct value of standing |
    |---|---|---|---|---|---|
    | 1 | 1.43 | 16 | -0.81 | -1.79 | |
    | 2 | 0.20 | 563 | -1.02 | -1.31 | |
    | 3 | 0.00 | 1,175 | -1.39 | -1.09 | -1.19 |
    | 4 | 0.00 | 1,199 | -1.37 | -1.11 | -1.15 |
    | 10 to 18 | 0.00 | 1,199 | -1.36 | -1.10 to -1.12 | -1.13 |

    The correct value of standing is the reward per step (episode return / episode length, about -0.00113, mostly
    the lane-centre term) divided by 1 - gamma, as every episode runs to the time limit, where the value is
    bootstrapped. The critic has it right the moment the agents stop, so it is not short-sighted (the explanation of
    a slow-learning critic, written here before the test, is refuted). And the critic rates driving with random
    steering worse than standing (-1.79 against -1.1): by the trainer's objective the stop is an improvement, which
    the critic's mean shows (-1.79, -1.31, -1.09). The logged return says the opposite (-0.81 to -1.37) because it
    counts something else. A crash (collision or off-road, 1.5 each) stops the agent for good, and a scenario resets
    once 40 % of its agents have crashed (`env.termination_mode`, `env.inactive_agent_threshold: 0.4`); the agents
    still driving then are truncated. The logged return stops counting them; the objective adds their value, the
    crash they would still have had. So a policy that cannot steer yet is better off standing, by the objective, and
    PPO's way out is to learn to steer before the brakes commit: job 10770 slowed down too (speed 1.51 at 1 minute,
    0.64 at 10, episodes of 407 steps) and got out with lane keeping and goals from 10 minutes on. Braking is one
    choice for every state, so every row's gradient agrees on it, while steering depends on the state; with about 40
    steps per rollout PPO learns to steer in time, one step per rollout commits to the brakes first. A stopped policy
    stays: the 12 actions are 4 longitudinal jerks (-15, -4, 0, +4 m/s^3) times 3 lateral ones
    (`sim/drive/constants.h`), and at T 16 the entropy ended at 1.09 = ln 3 (the longitudinal choice fixed, steering
    uniform: it does nothing at speed 0), at T 4 with 1e-3 at 0.0. A uniform choice brakes on average (mean jerk
    -3.75 m/s^3), so a high entropy also slows the agents (the plateau's speed of about 0.5). Consequence: a critic
    that learns faster (a higher learning rate for its head, which the user approved on the condition that the test
    confirm the lag) has nothing to correct and was not built.
  - What the trap compares (reward terms per episode, `environment/reward_*`): standing (the diagnostic, minutes 10
    to 18) -1.36 = lane centre -1.07 (charged every step, also at speed 0), off-road -0.24 (before the stop), lane
    align -0.03, collision -0.01, goals +0.005; driving at random (`k_0093` at 2 minutes, 16-step episodes) -0.75 =
    off-road -0.48, collision -0.18, comfort -0.07, velocity +0.001, goals +0.006. Early on the trainer weighs the
    lane-centre charge of standing against the crash penalty; the positive terms are too small to count. With
    `env.reward_randomization` on (the training default) the collision, off-road and stop-line coefficients are
    drawn per agent from `REWARD_BOUNDS` (U(0, 3), U(0, 3), U(0, 1); `sim/drive/drive.h`), and `env.reward_collision`
    and its siblings apply only with it off; the collision penalty adds -0.1 x speed outside its coefficient. A
    crashed agent gets no reward after the crash, so with crashes free, crashing would end the lane-centre charge
    and become the cheaper choice instead. CaRL (arXiv 2504.17838, Sec. 3 and Table 3) reports the same trap for
    Roach's summed reward at 4x larger minibatches with 4x fewer iterations (DS 34 to 2, "stuck in the local
    minimum of not driving"), while its own reward (route completion times factors in [0, 1], hard infractions end
    the episode, terminal penalty at most 1 of 100) rose (21 to 38).
  - CaRL-style reward as an ablation of the GigaFlow reward (the user's idea and design, 2026-11-27, approved with
    "start working and afterwards running experiments"): a baseline with job 10770's recipe on it, then on-policy
    training on it. Built 2026-11-27 (`sim/README.md` "CaRL reward mode", `src/policy/README.md`
    "Value-head-only inputs"): `env.reward_mode=carl`; the goal reward stays 1 at goal collection, times the factors
    of the ride there; no dense progress term, since that would need a route to each goal (A*), as CaRL has; no TTC.
    The user's decisions: the four state penalties (lane centre, wrong way, overspeed, reversing) count by the share
    of the ride's distance in violation, weighted by severity, the comfort parts once per goal; strengths up to 0.5
    each (the overspeed one may have to rise if the policy ignores it); terminal penalty 0; no reward change during
    a training unless absolutely necessary; GigaFlow's velocity term (`env.carl_velocity_reward`) only if the agents
    do not start moving early. The time limit, the early reset and the resample stay truncations that the trainer
    bootstraps with the value of the pre-reset state (`train.use_value_bootstrapping`), so the critic needs no time
    left (CaRL's CARLA timeout is a termination, hence its remaining-time input); the ride's state reaches the
    critic head only, in nine observation columns written with the pre-reset observation. It replaced the
    zero-crash-penalty test. Measured locally (RTX 5090): with the new weight at zero the outputs are the
    network's without the inputs bit for bit; the fast simulator paths equal the reference functions in this mode.
  - CaRL runs: tree `experiments/scratch/trees/carl` (commit d69a53f with the working tree of 2026-11-27 18:44,
    `TREE_COMMIT.txt`, `carl_tree.diff`), queue `experiments/scratch/carl_study/queue.txt`, script
    `carl_study.sbatch` (the on-policy study's with a queue of its own, so that jobs built from the GigaFlow tree never
    take a CaRL line). Job 11721 starts when one of the jobs 11698 and 11699 ends, job 11722 when both have; a
    watcher on the dev PC (`end_old_jobs.sh` in the session's scratchpad) writes `END_<job>` for job 11699 or 11698
    once `k_0095` and `k_0096` are done (the one not running `k_0100`) and for the other once `k_0100` is done, so the
    study stays at two dev jobs. Job 11720 (`low`, `rtx-06`) builds the tree and runs the suite there.
    `carl_diag_T16_lr1e-4_ent0.02` first: the stand-still diagnostic's setting with the CaRL reward; then
    `k_0101_3000`, the CaRL baseline (job 10770's command with `env.reward_mode=carl`, wandb group `carl`); then
    `k_0102_3000`, the CaRL on-policy run (`k_0100`'s setting with the CaRL reward). Job 11720 passed the suite
    (96 of 96). Job 11699 ended 2026-11-27 20:47; job 11721 then waited for a dev node until 01:12. For the CaRL
    baseline's evaluations the tree got `carl_tree_eval_fix.diff` (2026-11-28 02:46, noted in `TREE_COMMIT.txt`;
    `spc_train` unchanged): the co-sims' CPU network adds the value-head-only inputs in its value head (their actions
    were right before, the value on their replay pages was not), and tests that a CaRL run is evaluated
    (`src/eval/README.md`, `src/cosim/README.md`); job 11786 (`low`, `rtx-06`) built that tree and passed the suite
    (96 of 96). The CaRL baseline's evaluations, submitted 2026-11-28 03:00 from that tree, run one after the other
    (the study's two dev jobs): 11787 nuPlan reactive once job 11721 has ended successfully, then 11788 nuPlan
    non-reactive, 11789 longest6 v2 and 11790 self-play, each after the one before (afterany); a watcher on the dev
    PC (`end_k0101_job.sh`) writes `END_11721` once `k_0101` is done, and cancels the four if it ends otherwise.
    Job 11722 ended 2026-11-28 09:40 after `k_0103` (`END_11722` written by hand: no approved run was left in its
    queue), job 11721 at 09:44 after `k_0101`; 11787 ran 09:44 to 09:57 (`rtx-02`), all 1,118 scenarios: nuPlan reactive
    CLS 0.8830 (job 10770: 0.9063), lower in at-fault collisions (NAC 0.972 against 0.987), driving direction (DDC
    0.980 against 0.988), speed limit (SLC 0.977 against 0.998), TTC (0.926 against 0.947) and progress made (EIMP
    0.971 against 0.981), a little higher in route progress (EPAR 0.867 against 0.856): the infractions of the
    training, which the soft penalties at strengths up to 0.5 let through. 11788 (nuPlan non-reactive, 0.8492), 11789
    (longest6 v2, 58.13 +- 4.60) and 11790 (self-play, 806 infractions) followed; all four ended with exit code 0 by
    11:10 and reported to wandb (section 1.2, section 1.3). A further CaRL on-policy run (horizon T 8, entropy 0.01)
    was refused by the permission check on 2026-11-28 03:55; the step-count test below the table replaced it and was
    not run: the user chose Muon runs instead (2026-11-28, section 9.2). `k_0105_3000` and `k_0106_3000` (rows in
    the table) were queued 2026-11-28 15:29 in `queue.txt` and started at once: job 11824 (`rtx-04`) runs `k_0105`,
    job 11823 (`rtx-03`) `k_0106`. `k_0105`'s evaluations wait in two chains, so that the study never holds more
    than two dev jobs: 11825 nuPlan reactive (afterok 11824), then 11826 longest6 v2; 11827 nuPlan non-reactive
    (afterok 11824 and afterany 11823), then 11828 self-play. A watcher on the dev PC (`watch_k0105_k0106.sh` in the
    session's scratchpad) writes `k_0106`'s STOP at 22:16:58 (6 h 47 min after its claim) unless it has ended, then
    `END_11823` once `k_0106` has ended, and `END_11824` once `k_0105` has ended (cancelling 11825 to 11828 first if
    `k_0105` did not end with DONE). Both ended with DONE: `k_0106` at 22:16 after its 1.45 T samples (before the STOP
    time), `k_0105` at 23:57; job 11824 ended at 23:58 (COMPLETED), 11825 started on `rtx-04` right after, 11827 waited
    for a free node. The four then ran one after the other on `rtx-04` from 23:57 to 01:25 (nuPlan reactive 14 min,
    longest6 v2 21 min, nuPlan non-reactive 12 min, self-play 41 min), all with exit code 0, each reporting itself to
    wandb (`final_eval/*` of the run `k_0105_3000`); results in sections 1.2 and 1.3.
    `k_0111_3000` (2026-11-29, section 9.2; row in the table): tree `experiments/scratch/trees/carl_gf` (commit d69a53f
    with the working tree of 2026-11-29 13:27, `TREE_COMMIT.txt`, `carl_gf_tree.diff`: the CaRL tree plus
    `env.carl_gigaflow_penalties` and AlpaSim in `submit_run_evals.sh`), queued 13:31 in `queue.txt`. Job 11977
    (`low`, `rtx-06`) built the tree and passed the suite there (96 of 96, the Python tests skipped, no warnings; 11.5
    minutes); job 11978 trained `k_0111` from 13:31 to 21:10 (`rtx-05`, ended with DONE; the watcher wrote
    `END_11978` at 21:11, the job ended COMPLETED at 21:12). Its five
    evaluations wait in two chains behind it (afterok 11978): 11981 nuPlan reactive, then 11982 longest6 v2, then 11983
    AlpaSim; 11984 nuPlan non-reactive, then 11985 self-play. All five ran from 21:12 and ended with exit code 0, each
    reporting itself to wandb (`final_eval/*` of the run `k_0111_3000`): 11981 (13 min), 11982 (21 min) and 11983 (39
    min) on `rtx-04` until 22:25, 11984 (12 min) and 11985 (39 min) on `rtx-05` until 22:03; results in sections 1.2
    and 1.3. The AlpaSim evaluations for comparison run in the
    other slot meanwhile: 11979 `k_0105_3000`, then 11980 job 10770's run
    (`cpp_design2_bf16heads_shared_fp8native_sticky_0085_3000`); both ran on `rtx-04` from 13:30 to 14:46 (38 and 37
    minutes), ended with exit code 0 and reported to wandb: 0.7498 and 0.7427 (section 1.2). Watchers on the dev PC (session scratchpad,
    `carl_study/`): `watch_k0111.sh` writes `END_11978` once `k_0111` has ended (cancelling 11981 to 11985 first if
    it did not end with DONE); `wait_minute60.sh` shows the session `k_0111` at 62 minutes for the stop rule (below
    0.1 goals per episode at 60 minutes: stop; the velocity term only once it is clear that the training is stuck in
    a local minimum, user 2026-11-29).
  - Runs (full length: `train.total_timesteps=1000000000000`, about 6.7 h at 44 M SPS; checkpoints every 6,000
    epochs):

    | Run | Job | Settings | State |
    |---|---|---|---|
    | `k_0089_3000` | 11605 | 128 workers, T 4 (524,288 rows per GPU), filter off, lr 1e-4, `train.ent_coef=0.05` | stopped at 1.0 h (2026-11-27 03:27): return -0.37 against 2.69 for job 10770 at 1 h, flat since 20 minutes, entropy fixed at 1.91, no goals, episodes 20 to 55 steps |
    | `k_0090_3000` | 11611 | as `k_0089` with `train.ent_coef=0.03`, `train.total_timesteps=1080000000000` (6.7 h at 45 M SPS) | stopped at 2.45 h (07:12): at 1 h -0.41, at 2 h -0.33, last 30 minutes -0.33 (job 10770: 2.69, 3.85, 3.86), entropy 1.64, off-road 0.29, episodes about 72 steps, no goals; 48 M SPS |
    | `k_0092_3000` | 11622 | as `k_0090` with the entropy coefficient falling linearly from 0.04 to 0.01 over the run (`train.ent_coef_anneal=true train.ent_coef_anneal_start_frac=0 train.ent_coef_final=0.01`) | running since 07:08; at 1 h -0.33 (coefficient 0.035); from 80 minutes on it drove fast and crashed (speed 1.4, episodes of 15 steps, -0.46 at 100 minutes), as `k_0090` did for a while at 60 to 75 minutes; at 2.5 h -0.30 (job 10770: 4.25), recovered, episodes 63 steps, goals 0.011; at 4 h -0.24 (4.90; coefficient 0.021, entropy 1.54), episodes 140 steps, goals 0.03, off-road 0.23; **done 13:31 after 6.34 h (1.08 T samples, 47 M SPS): final return -0.220** (last 100 epochs and last 5.4 min; job 10770: 5.686), goals 0.05, episodes 170 steps, entropy 1.27 with the coefficient at 0.01 at the end and no stand-still once the agents drove |
    | `k_0093_3000` | 11624 | 128 workers, T 32 (4,194,304 rows per GPU, about 3 M trained), filter off, lr 3e-4, `train.ent_coef=0.03`, 1.05 T samples, checkpoints every 800 epochs | running since 07:48; **took off at about 2 h**: return (15-minute means) -0.36 at 1 h, -0.28 at 2 h, -0.20 at 2.5 h, -0.02 at 3.25 h (job 10770: 2.60, 3.79, 4.08, 4.41); over that time goals 0.01 to 0.54, episodes 110 to 393 steps, off-road 0.27 to 0.16, speed 0.47 to 1.87, entropy 1.92 to 1.81; 0.34 at 4.8 h (5.23) with goals 1.12; **done 14:08 after 6.30 h (1.05 T samples, 46 M SPS): final return 0.439** (last 100 epochs and last 5.4 min; job 10770: 5.686), goals 1.25, entropy 1.78; the best on-policy run so far |
    | `k_0095_3000` | 11698 | as `k_0093` at lr 6e-4, 1.12 T samples (about 6.6 h at 47.5 M SPS) | running since 13:31 (`rtx-02`, the first run with `losses/value_mean`); no stand-still at 35 minutes: -0.38 over the last 100 epochs, entropy 1.90, episodes 100 to 130 steps, level with `k_0093` at that time; took off at about 2 h like `k_0093`, at 2.5 h -0.11 (30-minute mean; `k_0093` -0.22), about 30 minutes ahead; **done 20:20 after 6.77 h (1.12 T samples, 46 M SPS): final return 0.859** (last 100 epochs; job 10770: 5.686), goals 1.77, entropy 1.78; at 4, 5 and 6 h 0.47, 0.74, 0.84 (12-minute means; `k_0093` 0.25, 0.40, 0.44) |
    | `k_0096_3000` | 11699 | as `k_0093` with the threshold filter (0.01), 1.4 T samples (6.1 to 6.7 h at 58 to 64 M SPS), checkpoints every 1,200 epochs | running since 14:31 (`rtx-03`, after the diagnostic), with `losses/value_mean`; at 1.5 h -0.24 (30-minute mean; `k_0093` -0.35), speed 1.11, about 45 minutes ahead of `k_0093`; 62 to 67 M SPS (the filter halves the update, see below the table); ahead per optimizer step too (500-epoch means at epoch 16,000: 0.19, `k_0093` -0.03, `k_0095` 0.30; at 14,000: 0.08, -0.14, 0.08); **done 20:43 after 6.16 h (1.4 T samples, 63 M SPS): final return 2.019** (last 100 epochs), goals 3.29, entropy 1.69, episodes 1,084 steps, speed 3.96; at 3, 4, 5 and 6 h 0.81, 1.48, 1.92, 2.02 |
    | `k_0100_3000` | 11698 | as `k_0096` at lr 6e-4: the two changes that beat `k_0093`, combined | ran from 20:20 (`rtx-02`); at 1, 2, 3, 4 and 5 h -0.23, 0.34, 1.32, 2.26, 2.78 (`k_0096` -0.30, 0.10, 0.81, 1.48, 1.92), 2.84 at 5.5 h; **done 2026-11-28 02:29 after 6.10 h (1.4 T samples, 63.8 M SPS): final return 2.839** (last 100 epochs; job 10770: 5.686), goals 4.20, entropy 1.67, episodes 1,191 steps, speed 4.54; flat over its last 40 minutes; the best on-policy run with the GigaFlow reward |
    | `carl_diag_T16_lr1e-4_ent0.02` | 11721 | the stand-still diagnostic's setting (T 16, lr 1e-4, ent 0.02, filter off, 3,000 epochs) with `env.reward_mode=carl` | done 2026-11-28 01:35 (20 minutes, 50 B samples, `rtx-05`): no stand-still, and no learning either: entropy 2.43 to 2.37, speed 1.4 to 1.1, episodes 16 to 18 steps (the early reset ends an episode once 40 % of its agents have crashed or left the road), goals 0.006 per episode throughout, value 0.002; with the GigaFlow reward this setting stood still within 2 minutes |
    | `k_0101_3000` | 11721 | job 10770's command with `env.reward_mode=carl`: the CaRL baseline, wandb group `carl` | ran 2026-11-28 01:35 to 09:42 (`rtx-05`); at 14 minutes the agents drive (speed 2.2 and rising), off-road 0.38 to 0.13, collisions 0.06 to 0.27 (free at terminal penalty 0; off-road plus collisions is the 0.4 of the early reset, so episodes last 34 steps), goals 0.018 and rising (job 10770 at 15 minutes: 0.17, episodes 655 steps), entropy 0.92 at 7 minutes and 1.42 at 14; the agents move, so no velocity term; took off at 25 minutes: at 70 minutes goals 3.5 (job 10770 at 60 minutes: 3.41), speed 4.08 (4.08), episodes 894 steps (1,153), off-road 0.10 (0.05), collisions 0.20 to 0.25 (0.09 to 0.14), and the overspeed share rising (0.06 at 20 minutes, 0.12 at 30, 0.19 at 73: the case the user named for a larger overspeed strength), wrong way 0.01 to 0.07, factor of a paid goal 0.87; 30 M SPS against job 10770's 38 M at that time: the threshold filter keeps 52 to 62 % of the rows (job 10770: 38 to 48 %), so the update takes 3.0 to 3.5 s (2.2 to 2.6 s), and the rollout is about 8 % slower (1.37 s against 1.27 s): 1 T samples take about 9 h; at 130 minutes goals 5.8 (job 10770: 4.7), speed 4.9 (4.7), collisions 0.15 to 0.20 (0.12), off-road 0.07 (0.03), wrong-way share 0.115 (0.014 at 30 minutes), overspeed share 0.20: more goals than the GigaFlow reward, bought with infractions that the soft penalties at strengths up to 0.5 charge little (factor of a paid goal 0.86); **done 09:42 after 8.06 h (1 T samples, 34.5 M SPS on average): return 6.960 (last 100 epochs, CaRL units), goals 8.06 per episode** (job 10770 at its end: 6.80), speed 6.19 (5.85), episodes 1,196 steps (1,200), off-road 0.029 (0.015), collisions 0.134 (0.074), entropy 1.32, wrong-way share 0.14, overspeed share 0.23, reverse 0.02, factor of a paid goal 0.86; at job 10770's wall time (6 h 44 min) return 6.88 and goals 7.88: 16 % more goals than with the GigaFlow reward, at about twice its off-road and collision rates; its evaluations (11787 to 11790) start after job 11721 |
    | `k_0102_3000` | 11722 | `k_0100` with `env.reward_mode=carl`: the CaRL on-policy run, 1.55 T samples (6.8 h at `k_0100`'s 63.5 M SPS), wandb group `carl` | ran 02:33 to 02:49 (`rtx-02`), stopped: at 85 to 88 M SPS 1.55 T would have taken about 5 h, since the threshold filter kept 2 to 6 % of the rows (`losses/kept_fraction`; `k_0100` 44 to 61 %): the CaRL reward's advantages are near zero away from goals; at 13 minutes no stand-still and no learning yet: speed 1.0, episodes 16 to 24 steps, off-road 0.30 (`k_0101` 0.13), goals 0.006, entropy 1.6 to 2.1 |
    | `k_0103_3000` | 11722 | `k_0102` with 2.0 T samples (6.4 h at 87 M SPS); a watcher on the dev PC (`stop_k0103.sh`) writes its STOP file at the baseline's 6 h 47 min (2026-11-28 09:36) if it has not ended | ran 2026-11-28 02:49 to 09:38 (`rtx-02`); the same `spc_train` as `k_0101` and `k_0102`; no stand-still, and at 15 minutes it had learned to stay on the road (off-road 0.29 to 0.10, `k_0100` 0.24 at 60 minutes) but drove backwards (reverse share 0.95 at 15 minutes, 0.80 at 60: the CaRL reward charges reversing only through the factor of a goal, and goals are rare) and collided (0.25 to 0.30); entropy stuck at 2.1 (ln 12 = 2.48; `k_0101` 1.39, `k_0100` 1.65): at 0.03 the entropy term outweighs the sparse reward's gradient; at 60 minutes goals 0.034 and rising (`k_0100` 0.031, then took off at 70 minutes; `k_0101` 2.98), value 0.10; SPS 87 M at first, 66.5 M on average by 60 minutes (the filter keeps more rows once the agents stay on the road): 2.0 T would take about 8.4 h, so the STOP at 09:36 applied; took off at 70 to 90 minutes like `k_0100` (goals over minutes 60 to 90: 0.37, `k_0100` 0.23; at 120 minutes 1.97, `k_0100` 1.06) and stopped reversing as it did (reverse share 0.38 over minutes 60 to 90, 0.11 over 90 to 120, 0.03 at the end), entropy 1.97 then, 1.83 at the end; **stopped at the baseline's 6 h 47 min (09:38, 1.43 T samples, 58.9 M SPS on average): return 3.61 over the last 5.4 minutes (3.41 over the last 100 epochs, which span 1 minute; CaRL units; `k_0101` at the same wall time 6.88), goals 4.78 per episode** (`k_0101` 7.88; `k_0100` 4.21 at its end), off-road 0.066 (0.031; 0.049), collisions 0.20 (0.13; 0.12), speed 4.39, episodes 1,069 steps, wrong-way share 0.17, overspeed share 0.19, reverse 0.03, factor of a paid goal 0.75 (`k_0101` 0.86); per optimizer step ahead of `k_0101`, per sample and per second behind (below the table) |
    | `k_0105_3000` | 11824 | `k_0101` with `extensions.optimizer=muon` (the Muon study's best: step 0.4, momentum 0.95, weight decay 0.01) and the overspeed and wrong-way strengths at 0.9 (U(0, 0.9), 0.9 in the evaluations): the CaRL baseline with Muon, 1 T samples | ran 2026-11-28 15:29 to 23:57 (`rtx-04`, 8.4 h, 33 M SPS on average: the threshold filter kept 37 to 45 % of the rows); took off at 10 minutes and 7.8 k optimizer steps (goals 0.1; `k_0101` 24 minutes, 16.1 k); **done: goals 8.25 per episode** (15-minute means; `k_0101` 8.09, job 10770 6.80), return 7.06 (CaRL units at strengths up to 0.9, not comparable with `k_0101`'s), speed 6.27 (6.19), off-road 0.024 (0.028), collisions 0.126 (0.131), wrong-way share 0.116 (0.140), overspeed share 0.196 (0.231), lane centre 0.231 (0.205), factor of a paid goal 0.855 (0.865), entropy 1.34; at job 10770's wall time goals 7.33 (`k_0101` 7.85); evaluations (sections 1.2 and 1.3): nuPlan reactive 0.9049 (`k_0101` 0.8830), non-reactive 0.8587 (0.8492), longest6 v2 59.96 +- 2.23 (58.13), self-play 682 infractions, 26,072 km per infraction (806, 22,386) |
    | `k_0106_3000` | 11823 | `k_0103` with the same changes and 1.45 T samples | ran 2026-11-28 15:29 to 22:16 (`rtx-03`, 6 h 47 min, ended with DONE after its 1.45 T samples before the STOP time, 60 M SPS on average); took off at 43 minutes and 5.4 k optimizer steps (goals 0.1; `k_0103` 66 minutes, 9.2 k); **done: goals 6.77 per episode** (15-minute means; `k_0103` 4.74 at the same wall time, `k_0105` 7.33, job 10770 6.80), return 4.94 (CaRL units), speed 5.44 (4.37), off-road 0.040 (0.067; job 10770 0.015), collisions 0.163 (0.199; 0.074), wrong-way share 0.139 (0.169), overspeed share 0.202 (0.184), lane centre 0.267 (0.261), factor of a paid goal 0.730 (0.754), entropy 1.80; its schedule ran out at the end, `k_0103`'s stood at 19 % of its start (2.0 T scheduled); the best on-policy run |
    | `k_0111_3000` | 11978 | `k_0105` with `env.carl_gigaflow_penalties=true`: GigaFlow's infraction penalties drawn per agent (collision U(0, 3) + 0.1 per m/s, off-road U(0, 3), red light and stop sign U(0, 1)), seen by the actor, 3, 3 and 1 in the evaluations; 1 T samples | ran 2026-11-29 13:31 to 21:10 (`rtx-05`, 7.6 h, 36.5 M SPS on average); no stand-still: took off at 6 minutes and 5.3 k optimizer steps (goals 0.1; `k_0105` 10 minutes, 7.8 k), 1.0 goals at 12 minutes and 10.0 k (`k_0105` 19, 16.2 k), episodes of about 1,000 steps by 7 minutes (`k_0105` 64); at 60 minutes (15-minute means) goals 5.67 (`k_0105` 4.58, job 10770 3.27), collisions 0.113 (0.215); **done: goals 8.83 per episode** (15-minute means; `k_0105` 8.25, job 10770 6.80), speed 6.52 (6.27; 5.85), off-road 0.017 (0.024; 0.015), collisions 0.087 (0.126; 0.074), red light 0.0031 (0.0036; 0.0037), 24.3 km per infraction (16.8; 24.7), wrong-way share 0.114 (0.116), overspeed share 0.199 (0.196), lane centre 0.199 (0.231), factor of a paid goal 0.853 (0.855), entropy 1.37 (1.34), return 7.35 (CaRL units with the penalties, not comparable); at job 10770's wall time goals 8.63 (`k_0105` 7.33); evaluations (sections 1.2 and 1.3): nuPlan reactive 0.8891 (`k_0105` 0.9049), non-reactive 0.8497 (0.8587), longest6 v2 63.17 +- 2.34 (59.96), self-play 78 infractions, 227,443 km per infraction (682, 26,072), driving-direction score 0.43 (0.53), AlpaSim 0.7218 (0.7498) |
    | `k_0113_3000` | 12170 | `k_0111` with `env.carl_share_length_m=30`: wrong way and overspeed priced per metre over a fixed 30 m instead of the ride's length (3 % of a goal per metre of full wrong-way driving at 0.9), the user's choice of 2026-11-30; 1 T samples | queued 2026-11-30 13:55; ran 2026-12-01 03:19 to 10:00 (`rtx-03`, freed early), at the pace of `k_0111` (2.2 B samples per minute), and the study's deadline ended it (`STOPPED`, exit code 0, final model written) after 877 B samples and 398 minutes, the learning rate then at 4 % of its start (`k_0111` at 877 B: return 7.20, goals 8.67, against 7.34 and 8.83 at 1 T); no stand-still: at 60 minutes goals 5.47 (`k_0111` 5.67), collisions 0.131 (0.113), off-road 0.047 (0.044), 11.1 km per infraction (12.1), wrong-way share 0.038 (0.081), overspeed share 0.138 (0.167), lane centre 0.279 (0.265), factor of a paid goal 0.761 (0.781); at 345 minutes (760 B) goals 7.78 (8.27), speed 5.97 (6.20), collisions 0.093 (0.094), off-road 0.022 (0.022), 20.3 km per infraction (20.9), lane-centre rate 0.43 (0.40), wrong-way share 0.068 (0.116), overspeed share 0.151 (0.191), factor 0.807 (0.851), return 6.08 (6.84): of the return's -0.76, -0.34 is the lower factor (the reward change: on rides longer than 30 m a violating metre costs more, so a goal keeps less though the shares are lower) and -0.42 the 6 % fewer goals at 4 % less speed (the penalties' part is -0.20 in both); **at its end** (15-minute means; `k_0111` at the same 399 minutes): goals 8.12 (8.57), speed 6.14 (6.38), collisions 0.081 (0.089), off-road 0.017 (0.018), 24.0 km per infraction (23.2), lane-centre rate 0.44 (0.41), wrong-way share 0.068 (0.113), overspeed share 0.153 (0.196), factor 0.812 (0.854), return 6.42 (7.13; 100-epoch means at 877 B: 6.45 against 7.20); its five evaluations run on the 10:00 model (the user, 2026-12-01: "No evaluate the model we want to know whether it does well."; below the table): from 10:00 one after another on `rtx-03` (the Muon study's job ended 09:47 and another user's 3-day job took `rtx-07`; the other 8-GPU nodes are held without a time limit), done 12:02 (jobs 12171 to 12175, each reported to wandb): nuPlan reactive 0.9021, non-reactive 0.8507, longest6 v2 66.63, AlpaSim 0.7218, self-play 73 infractions (236,763 km per infraction), driving direction 0.72 (sections 1.2 and 1.3) |
    | `k_0115_3000` | 12176 | `k_0106` with 32 instead of 128 environments per GPU: 8.4 M rows per optimizer step instead of 33.5 M (on-policy, Muon, CaRL with strengths 0.9), the step-rate test; 1.05 T samples, STOP at 6 h 47 min | queued 2026-11-30 14:50; never started: Slurm's estimate on 2026-12-01 04:20 was 15:35, after the deadline, and the user dropped it ("no skip it", 2026-12-01 09:20, against an hour on 7 GPUs of `rtx-06` instead); job 12176 cancelled 09:22, its line in `queue.txt` left unclaimed (no study job takes a line after the deadline) |

    The on-policy runs against PPO on three axes (2026-11-28, `compare_axes.py` in the session's scratchpad: means over
    the epochs within 5 % of each point; optimizer steps counted as `train.update_epochs` times the minibatches the
    kept rows fill, at least one): **per optimizer step on-policy is ahead, per sample and per second it is behind,
    with both rewards.** Goals per episode at 20,000 steps: `k_0103` 3.07, `k_0101` 0.38 (CaRL reward); `k_0100`
    2.29, job 10770 0.65 (GigaFlow reward); at 42,000 steps 4.69 against 3.05 and 4.21 against 2.24. PPO reaches the
    on-policy runs' final goals only at about 100,000 steps (`k_0101` 4.23, job 10770 4.62): there one on-policy step
    is worth about 2.4 PPO steps. But PPO makes on average 45 (job 10770) and 55 (`k_0101`) steps per rollout (three
    passes, minibatches of 393,216 rows per GPU over the kept rows, 33 to 62 % of 16.8 M), 13.8 and 14.1 per second, the
    on-policy runs one per epoch of 0.53 to 0.62 s (rollout 0.33 to 0.35 s, update 0.18 to 0.27 s at a kept share of
    36 to 56 %), 1.90 (`k_0100`) and 1.76 (`k_0103`) per second: 7 to 8 times fewer. Per second: at 360 minutes
    goals 4.50 against 7.59 (CaRL) and 4.21 against 6.72 (GigaFlow), off-road 0.068 against 0.036 and 0.049 against
    0.016, collisions 0.20 against 0.14 and 0.12 against 0.07. Per sample (PPO passes over each three times): at
    0.6 T samples goals 2.75 against 7.09 and 2.09 against 6.16. At that per-step worth, an on-policy run would need
    about 6 steps per second to keep pace with PPO, three to four times `k_0103`'s: horizon T 8 would give about 5.5
    by the epoch model (the rollout scales with T, Stage A; the update is 17 ms plus 0.57 s times the trained share
    of a T 32 rollout), with 8.4 M rows per step instead of 33.5 M (PPO's minibatch: 3.1 M), if a step loses little
    from the shorter horizon and the fewer rows. The CaRL reward removed the stand-still trap but not the slow start:
    `k_0103` drove from the first minutes, yet took off at 70 to 90 minutes, like `k_0100`.

    Where the slow start comes from (2026-11-28, `takeoff.py` in the session's scratchpad, steps counted as above;
    the user is reviewing this reading): **counted in optimizer steps, every run that took off did so after about
    10,000 AdamW updates.** Goals per episode reached 0.1 after 12.0 k steps (job 10770, PPO), 16.1 k (`k_0101`, PPO,
    CaRL), 11.8 k (`k_0093`), 9.1 k (`k_0095`), 10.1 k (`k_0096`), 7.4 k (`k_0100`) and 9.2 k (`k_0103`, CaRL): within a
    factor of 2.2, against 11.6 in minutes (12 to 139) and 12.8 in samples (31 to 397 B); 1.0 goals after 11.9 k to
    27.6 k steps. The early curves line up the same way (at 10,000 steps job 10770 and `k_0100` both at off-road 0.17
    and episodes of about 390 steps, at 10 and 87 minutes). Within that factor: the reward (`k_0100` 7.4 k, `k_0103`
    9.2 k); the rows per step (PPO 3.1 M, `k_0093` 32 M, `k_0103` 1.3 to 11 M kept before its take-off); the entropy
    (`k_0103` took off at 2.0 to 2.1, `k_0101` at 0.9 to 1.5); the critic (with the CaRL reward the explained variance
    rose from about 0 to 0.9 over the first 8,000 steps in both runs, with the GigaFlow reward it was about 0.9 from
    the start). Doubling the learning rate saved 21 to 27 % of the steps (`k_0093` to `k_0095`, `k_0096` to
    `k_0100`); the threshold filter 14 to 19 % per step, and it gave 37 % more steps per second. The on-policy runs
    make 1.4 to 1.9 steps per second, PPO 14. Exception: horizon T 4 at 1e-4 (`k_0090`, `k_0092`, 11 steps per
    second, 3.1 M rows per step) never took off in 99 k and 257 k steps. Proposed test (the T 32 variant queued
    2026-11-30 as `k_0115_3000`, with Muon, below): `k_0103`'s
    setting with 8.4 M rows per step, once as T 32 with 32 workers (horizon kept, about 5 steps per second) and once
    as T 8 with 128 workers (about 6 to 8); by this reading both take off at about 10 k steps, 20 to 35 minutes in
    instead of 66; if only the first does, the short horizon is what breaks.

    The CaRL policy follows the strengths it is given (2026-11-28, `k_0101`'s final model, the self-play benchmark
    on the dev PC with 320 scenarios of 100 s, the same seeds): at the evaluation's fixed 0.5 against strengths drawn
    from U(0, 0.5) as in training, overspeed share 0.064 against 0.123, wrong way 0.015 against 0.025, lane centre
    0.036 against 0.126, speed-limit compliance 0.879 against 0.750, driving-direction score 0.64 against 0.52, speed
    7.40 against 7.81. So a larger maximum also makes the evaluation stricter (it runs at the maximum). The
    self-play gap to job 10770 is mostly hard infractions, which the strengths do not price: collisions 3.2e-4
    against 5.6e-5, at fault 1.7e-4 against 3.0e-5, off-road 3.7e-5 against 5e-6 (`k_0101`'s full evaluation). The
    normalized AdamW step m/(sqrt(v)+eps) over all 2-D weights (the Muon study's `adam_update_rms.py`, final trainer
    states): `k_0103` 0.264, `k_0101` 0.336 (job 10770: 0.39), so Muon's default step 0.4 is about 1.5 times the
    on-policy AdamW step. Approved and running (user, 2026-11-28, section 9.2): `k_0105_3000`, `k_0101`'s command
    with `extensions.optimizer=muon env.carl_overspeed_strength=0.9 env.carl_wrong_way_strength=0.9`, and
    `k_0106_3000`, `k_0103`'s with the same three and 1.45 T samples (the schedule ends at the 6 h 47 min stop). The
    terminal penalty is tuned after the Muon experiments (user, 2026-11-28: "Not yet but we will tune the terminal
    penalty after the muon experiments").

    Muon in the CaRL runs (2026-11-29; `takeoff.py` and `carl_compare.py` in the session's scratchpad, 15-minute
    means before each mark): **Muon reaches the take-off in 1.5 to 2.1 times fewer optimizer steps, with either
    reward and in PPO and on-policy alike, and it shrinks the on-policy run's lag behind PPO at equal wall time from
    40 to 8 % in goals; PPO stays ahead.** First goals (0.1 and 1.0 per episode), in optimizer steps and minutes:

    | Run | Optimizer, regime, reward | Goals 0.1 | Goals 1.0 |
    |---|---|---|---|
    | job 10770 | AdamW, PPO, GigaFlow | 12.0 k, 12 min | 21.7 k, 22 min |
    | `k_0087_3000`, `k_0094_3000` (Muon study) | Muon 0.4, PPO, GigaFlow | 8.2 k and 7.3 k, 8 and 7 min | 11.6 k and 10.8 k, 12 and 11 min |
    | `k_0101_3000` | AdamW, PPO, CaRL (strengths up to 0.5) | 16.1 k, 24 min | 27.6 k, 36 min |
    | `k_0105_3000` | Muon, PPO, CaRL (overspeed and wrong way up to 0.9) | 7.8 k, 10 min | 16.2 k, 19 min |
| `k_0111_3000` | Muon, PPO, CaRL (up to 0.9) with GigaFlow's penalties | 5.3 k, 6 min | 10.0 k, 12 min |
    | `k_0103_3000` | AdamW, on-policy, CaRL (up to 0.5) | 9.2 k, 66 min | 11.9 k, 93 min |
    | `k_0106_3000` | Muon, on-policy, CaRL (up to 0.9) | 5.4 k, 43 min | 6.3 k, 52 min |

    So the step-count reading above holds with the optimizer as a factor: the Muon runs took off after 5.4 k to
    8.2 k steps, the AdamW runs after 7.4 k to 16.1 k; on-policy is ahead per step with either optimizer and behind
    per minute (1.8 steps per second against 13.8). Goals per episode at equal wall time:

    | Minute | job 10770 | `k_0101` | `k_0105` | `k_0111` | `k_0103` | `k_0106` |
    |---|---|---|---|---|---|---|
    | 60 | 3.27 | 2.84 | 4.58 | 5.67 | 0.03 | 1.04 |
    | 120 | 4.59 | 4.39 | 6.08 | 6.50 | 1.75 | 4.46 |
    | 240 | 5.95 | 6.24 | 7.00 | 7.51 | 3.66 | 6.21 |
    | 403 to 407 | 6.80 | 7.85 | 7.33 | 8.63 | 4.74 | 6.77 |
    | end (minute) | 6.80 (404) | 8.09 (483) | 8.25 (503) | 8.83 (456) | 4.74 (405) | 6.77 (403) |
    | off-road, collisions at the end | 0.015, 0.074 | 0.028, 0.131 | 0.024, 0.126 | 0.017, 0.087 | 0.067, 0.199 | 0.040, 0.163 |

    - On-policy: `k_0106` ends with 43 % more goals than `k_0103` (6.77 against 4.74) and fewer infractions. Part of
      the end gap is the schedule (`k_0106`'s ran out at the stop, `k_0103`'s stood at 19 % of its start), but at
      240 minutes, with the learning rates at 36 and 60 % of their starts, it is 6.21 against 3.66. It matches job
      10770's goals at the same wall time (6.77 against 6.80) at 2.6 times its off-road and 2.2 times its collision
      rate, and stays behind PPO with the same reward and optimizer: `k_0105` had 7.33 at that wall time, 80 % through
      its samples (learning rate at 10 % of its start), and ended at 8.25.
    - PPO: `k_0105` against `k_0101` changes two things (Muon and the strengths). Ahead until 240 minutes, behind at
      407 (7.33 against 7.85, slower: speed 5.79 against 6.06), level at the end (8.25 against 8.09 goals, speed 6.27
      against 6.19, off-road 0.024 against 0.028, collisions 0.126 against 0.131).
    - The strengths of 0.9 in training: wrong-way share 0.116 against 0.140, overspeed 0.196 against 0.231 (15 to 17 %
      lower), lane centre 0.231 against 0.205 (PPO; on-policy 0.139 against 0.169 and 0.202 against 0.184); factor of
      a paid goal 0.855 against 0.865. These are means over agents whose strengths are drawn from U(0, 0.9); what
      counts is the evaluation at 0.9 (self-play, job 11828), as the local check above showed for 0.5.
    - Trainer speed: `k_0105` took 503 minutes for 1 T (`k_0101` 483). Its update took 3 to 5 % longer per trained
      row (Muon's step, on another node: about 2 ms per optimizer step), and the threshold filter's kept share differed
      (early 0.45 against 0.54, in the middle 0.43 against 0.42, at the end 0.37 against 0.38); at the end both ran
      35.8 M SPS. `k_0106` averaged 60 M SPS (`k_0103` 59 M).
    - By these counts the step-rate test proposed above (8.4 M rows per step, 5 to 8 steps per second) would take off
      at 11 to 18 minutes with Muon instead of 43.

    After the take-off (2026-11-30, `after_takeoff.py` in the session's scratchpad: goals smoothed as in `takeoff.py`,
    from the first 1.0 per episode on): **on-policy stays behind PPO in wall time after the take-off by about the same
    factor as before it; per optimizer step it stays ahead.** From 1 to 4 goals per episode, PPO against on-policy with
    the same reward and optimizer: GigaFlow and AdamW (job 10770, `k_0100`) 53 against 174 minutes, 48.3 k against
    19.4 k steps, 116 against 652 B samples; CaRL and AdamW (`k_0101`, `k_0103`) 34 against 177 minutes, 32.5 k
    against 17.1 k, 57 against 573 B; CaRL and Muon (`k_0105`, `k_0106`) 17 against 44 minutes, 16.4 k against 4.2 k,
    31 against 141 B. So 2.6 to 5.2 times the wall time (to the take-off 2.7 to 5.1), 0.26 to 0.53 of the steps (to
    the take-off 0.39 to 0.59), 4.5 to 10 times the samples. The whole curve is stretched by the step rate, not only
    its start: an on-policy step on about 4 times PPO's rows is worth 2 to 4 PPO steps, while PPO makes 7 to 8 times
    as many steps per second. (Rows per step after the threshold filter: PPO's kept rows fill whole minibatches of
    393,216 rows per GPU, 3.1 M per step; an on-policy step takes all kept rows of its rollout, `k_0106` 40 % of
    33.5 M on average, about 13 M: 34 % in the first hour, 45 % from 60 to 240 minutes, 37 % after.) Muon's saving in steps also holds after the take-off: from 1 to 4 goals 18.9 k
    against 48.3 k steps (GigaFlow, `k_0094` against job 10770) and 16.4 k against 32.5 k (CaRL, `k_0105` against
    `k_0101`); to 6 goals 152.7 k against 167.0 k (the GigaFlow pair close by then) and 58.8 k against 120.2 k.

    Next (2026-11-29, the user's decisions; approved and run as `k_0111_3000`, row in the table: it took off sooner
    than `k_0105` and ended with more goals and 31 % fewer collisions and off-road events; its evaluations, section
    1.3: self-play's hard infractions at the GigaFlow reward's level, nuPlan reactive lower, the driving-direction score
    lower; next: the fixed 30 m for wrong way and overspeed, the user's choice of 2026-11-30, `k_0113_3000` below): the terminal
    penalty (user, 2026-11-28: "we will tune the terminal penalty after the muon experiments"), since `k_0105`'s
    remaining gap is collisions and off-road. Decided (user, 2026-11-29): GigaFlow's own penalties, drawn per agent
    from GigaFlow's distributions ("Can we not draw from the same uniform distribution as gigaflow?"), at all four hard
    infractions ("Yes" to charging off-road and stop sign too): `env.carl_gigaflow_penalties=true`, collision U(0, 3)
    + 0.1 per m/s of speed, off-road U(0, 3), red light and stop sign U(0, 1) (sim/README.md "CaRL reward mode"). The
    actor sees the drawn coefficients, so one run trains every level and an evaluation picks one: the evaluations run
    at GigaFlow's maxima 3, 3 and 1, which they set already. The user's further decisions: no evaluation of `k_0106`
    and no on-policy step-rate test for now ("lets focus on getting the CaRL like reward right first"); AlpaSim belongs
    to every evaluation suite ("when you run eval suites include alpasim"; `submit_run_evals.sh` submits it since).
    Proposed run: `k_0105`'s command plus `env.carl_gigaflow_penalties=true`, 1 T samples. Risk: in CaRL mode only
    goals pay, while early on a random driver earns about 0.005 goals per episode and crashes about 0.43 times, so for
    almost every drawn penalty standing still pays better at first; GigaFlow mode has its velocity term besides (up to
    0.0025 per second of driving along the lane). A run below 0.1 goals per episode at 60 minutes would be stopped
    (`k_0105` 4.58); the fallback is `env.carl_velocity_reward=0.0025` (GigaFlow's velocity coefficient), which the
    user reserved for agents that do not start moving.
    Strengths above 0.9 (asked by the user, 2026-11-29): the reward a violation costs is strength x share of the ride
    (times the other factors), so 0.9 -> 0.99 raises it by 10 % at every share; a ride entirely in violation keeps
    0.01 instead of 0.1 of its goal, but the evaluation's violations are short excursions (overspeed share 0.003,
    wrong way 0.002). Against GigaFlow's evaluation coefficients CaRL charges small excursions little: about 0.02 of a
    goal per second at 0.5 m/s over the limit (GigaFlow 0.1 per second for any excess) and about 1 % of a goal per
    metre of full wrong-way driving (GigaFlow 2.75 %), because the overspeed ramp reaches 1 only at 8 km/h over and a
    share divides by the ride's length (goals 20 to 200 m apart). nuPlan does not show the gap (DDC 0.987 against
    job 10770's 0.988, SLC 0.993 against 0.998); the self-play direction score halves an agent's score after 2 m of
    wrong-way driving in 600 s. The lever would be the ramps' shape, not the strength; not tried yet.
    Next run (2026-11-30, the user's choice of the fixed length, section 11; implemented and tested, waiting for the
    user's go, evaluations not yet approved): `k_0113_3000`, `k_0111`'s command with `env.carl_share_length_m=30`:
    wrong way and overspeed count their severity-weighted metres against 30 m instead of the ride's distance, at most
    1. A metre of full wrong-way driving then costs strength / 30 of the goal: 3 % at the evaluation's 0.9 (GigaFlow
    about 2.75 % at 8 m/s), 1.5 % at the training draws' mean of 0.45 (`k_0111`: strength / ride length, 0.45 to 4.5 %
    at 0.9 for rides of 20 to 200 m, about 0.8 % at the self-play evaluation's 110 m). Overspeed costs 3 % times its
    severity (excess / 2.23 m/s) per metre: 0.7 % at 0.5 m/s over, 3 % from 2.23 m/s over (GigaFlow 0.1 per second
    over the limit, 1.25 % per metre at 8 m/s). A ride still keeps at least 1 - strength per penalty. Expected: a
    higher driving-direction score and speed-limit compliance; the risk is the take-off (a goal pays less while the
    driving is still poor), under the stop rule of 0.1 goals per episode at 60 minutes. Tree
    `experiments/scratch/trees/carl_len` (commit d69a53f with the working tree of 2026-11-30 13:30, `TREE_COMMIT.txt`,
    `carl_len_tree.diff`: the `carl_gf` tree plus `env.carl_share_length_m`; the suite passed on the dev PC, 96 of
    96 and the evaluation's Python tests 133 of 133 with the `carl_nuplan` environment's Python); job 12169 (`low`,
    `rtx-06`) built it and passed the suite there (96 of 96, the Python tests skipped, no warnings; 11.7 minutes,
    ended 13:43). Queued 2026-11-30 13:55 after the user's go ("Yes and yes"; the line in `queue.txt` differs from
    `k_0111`'s only by the key and the tag): job 12170 (`dev`) waits for a node, because `rtx-00`, `rtx-02`, `rtx-04`
    and `rtx-05` hold another user's jobs without a time limit, `rtx-03` one until about Tuesday 10:00 and `rtx-07`
    the Muon study (`rtx-01` and `rtx-06` have 7 GPUs); Slurm's estimate is Tuesday 09:51, and at 10:00 the study's
    deadline would end the run. The user: "just let it queue" (not moved into the Muon study's job). Its evaluations
    wait in two chains (afterok 12170): 12171 nuPlan reactive, then 12172 longest6 v2, then 12173 AlpaSim; 12174
    nuPlan non-reactive, then 12175 self-play. Watchers on the dev PC (session scratchpad, `carl_study/`):
    `watch_k0113.sh` writes `END_12170` once `k_0113` has ended (cancelling 12171 to 12175 first if it did not end
    with DONE); `wait_minute60.sh k_0113_3000 k_0111_3000` shows the session the run at 62 minutes for the stop rule.
    Job 12170 started 2026-12-01 03:19 on `rtx-03` (its previous job ended early), so the deadline ends `k_0113` at
    10:00 after about 0.88 T (the row in the table). The trainer writes `final_model.safetensors` at every end, a
    deadline stop included, and the job then exits 0, so the evaluations can start at 10:00 (about 75 minutes with the
    two chains in parallel, so they would end by about 11:20 if two `dev` nodes are free). The session's choice of 04:40,
    confirmed by the user at 09:10 ("No evaluate the model we want to know whether it does well.", against finishing
    the 1 T first or no evaluations): `watch_k0113.sh` (restarted at 04:40) keeps the evaluations also after
    a stop by the deadline at at least 800 B samples with a final model, and cancels them after any other end but
    DONE. Not chosen: resume `k_0113` in a new job after 10:00 to finish its 1 T (about 55 minutes plus start-up),
    then evaluate (results about 12:20, after the study's end), or no evaluations. Handicap of the 10:00 model against
    `k_0111`'s 1 T model, by `k_0111` itself: return 7.20 against 7.34 and goals 8.67 against 8.83 (100-epoch means at
    877 B and at 1 T).
    Muon momentum: every CaRL run with Muon (`k_0105`, `k_0106`, `k_0111`, `k_0113`, `k_0115`) took the default of
    its tree, 0.95 (`carl_gf` and `carl_len` keep it); the shared tree's default is 0.98 since 2026-12-01 (the Muon
    study), so a later CaRL run that is compared with these passes `extensions.muon_momentum=0.95`. Since the same day
    Muon is the only optimizer and `extensions.optimizer` is refused in an override (the Muon study's change): the
    queue lines above name it, so a line for a binary of the current tree drops `extensions.optimizer=muon` (the
    design and FP8 keys it names stay valid; `spc_train --print-config` shows the result).
    Lane-centre rate (asked by the user, 2026-12-01): in training (`environment/lane_center_rate`, the share of agent
    steps within 0.5 m of the centre shifted by the agent's center bias) the CaRL runs end at 0.31 to 0.43 (`k_0101`
    0.37, `k_0105` 0.38, `k_0106` 0.31, `k_0111` 0.41, `k_0113` 0.43 at 362 minutes), the GigaFlow runs at 0.54 to
    0.56 (job 10770 0.54, `k_0094` 0.56, `k_0109` 0.55); in the self-play evaluation it is the other way round (CaRL
    0.88 to 0.91, GigaFlow 0.82 to 0.84, section 1.2). The likely reason is the price's shape: CaRL charges nothing
    within 0.5 m of that centre, the metric's own threshold, and beyond it a severity rising slowly to 1 at the lane
    marking (0.08 at 0.6 m in a 3.5 m lane), times a strength drawn from U(0, 0.5) and only as a cut of the next
    goal's pay, while GigaFlow charges every step in proportion to the distance from the centre itself, with a small
    bonus at the centre. Nothing holds a CaRL agent well inside the line, and only goals pay, so the fastest line
    (curves, drift) crosses it whenever the drawn strength is low. The evaluation fixes CaRL's strength at 0.5, the top
    of its draws, GigaFlow's coefficient at 0.0038, about the middle of its range 0.00025 to 0.0075 (and the bias at 0,
    the spawn offsets and noise off: training's own conditions cost GigaFlow 0.28 of the rate too). Not measured
    per draw (the logs average over agents).
    `k_0115_3000`, the on-policy step-rate test (user, 2026-11-30: "Then queue it"; row in the table): `k_0106`'s
    command with `vec.num_envs=32` instead of 128 (8.4 M rows per optimizer step instead of 33.5 M, about 3.4 M after
    the threshold filter at `k_0106`'s kept share of 40 %, near PPO's 3.1 M; horizon 32 kept;
    about 5 steps per second expected from Stage A), `train.minibatch_size` and `train.max_minibatch_size` 1,048,576
    (one step per rollout), `train.total_timesteps` 1.05 T (the schedule ends near 6 h 47 min at about 44 M SPS) and
    `train.checkpoint_interval=3600` (about as often in minutes as `k_0106`'s 1200); tree `carl_len` with its new
    options off (`k_0106`'s reward). Queued 14:50 in `queue.txt` behind `k_0113`, own job 12176 (`dev`, waiting for a
    node like 12170); `k_0113_3000/CLAIM` was linked to 12170 by hand, so that the job that starts first cannot take
    `k_0113`. The study's two-job limit: 12174 (`k_0113`'s second evaluation chain) waits for 12170 (afterok) and
    for 12176 (afterany). Watcher `watch_k0115.sh` (session scratchpad, `carl_study/`): STOP at the claim + 6 h 47
    min, `END_12176` once the run has ended, and it cancels 12176 if `k_0113` has ended while 12176 has not started.
    No evaluations (section 9.2). Question it answers: does on-policy take off sooner in wall time at four times the
    step rate, that is, does a step on a quarter of the rows keep about its worth (by the counts above: take-off at
    11 to 18 minutes instead of `k_0106`'s 43)?

    (`k_0087`, `k_0088`, `k_0091`, `k_0094`, `k_0097` to `k_0099`, `k_0104`, `k_0107` to `k_0110`, `k_0112` and
    `k_0114` are the Muon study's.) At 0.03 larger steps were worse at T 4 (job
    11621): 3e-4 stood still at 10 minutes, recovered by 14 (the entropy term pulled it out) and ended at -0.63;
    1e-3 stood still within 4 minutes and stayed. T 32 at 3e-4: -0.39 at 20 minutes with episodes still growing (80
    steps) and the off-road rate falling (0.29), the most promising trend of the scans with 32 workers x T 64.

    Stage A5 (job 11606) at 20 minutes: T 4 1e-4 at 0.03 -0.38, entropy 1.70, slowing down (speed 0.5) with
    episodes growing to 73 to 85 steps and the first goals (0.009), the path job 10770 took in its first 5 minutes;
    T 4 3e-4 at 0.05 -0.42; T 16 1e-4 at 0.05 with the threshold filter -0.37 (kept fraction 0.75 falling to 0.44;
    without the filter -0.41). Stage A6 (job 11607) at 20 minutes: T 4 1e-4 at 0.04 -0.35; T 16 1e-4 at 0.03
    -0.37 (entropy 1.91). Every setting so far either stands still (0.02 and below) or sits on a plateau near -0.35
    (0.03 to 0.05) at any rate from 3e-5 to 3e-4, T 4 to 16, with or without the filter: the agents do not learn to
    stay on the road (off-road rate about 0.33 against 0.17 for job 10770 at 10 minutes, episodes of 25 to 70 steps)
    and never reach goals. `k_0090` showed the same plateau for its first 45 minutes. Stage A7 (job 11620, after
    job 11607): at 0.03, T 32 with 128 workers, T 64 with 32 workers, and T 16 with `train.vf_coef=2.0`; at 20
    minutes -0.43, -0.39 (episodes still growing, 78 steps) and -0.41 (episodes shrinking): the same plateau. Stage A8
    (job 11621, after job 11620): larger steps at 0.03: T 4 at 3e-4 and 1e-3, T 32 at 3e-4. For comparison, job 10770
    clipped 18 % of the rows in its first epochs and 9 to 12 % later, with a KL of about 0.01 per epoch: its PPO steps
    changed the policy little per rollout, and at an entropy like the plateau's (1.6) its agents learned to keep the
    lane within 5 to 10 minutes. The difference looks like learning per wall-clock time: PPO uses each sample three
    times at 5e-4, one step per rollout uses it once at a rate kept small by the collapse. In numbers: job 10770
    makes about 42 optimizer steps per rollout of 16.8 M rows per GPU (311k steps over 7,450 rollouts of 3.05 s),
    13.7 per second at 5e-4; `k_0093` makes 1.3 per second at 3e-4 and `k_0092` 10.6 at 1e-4 (both rates before
    the cosine schedule). The full runs end after about 6.3 h, not 6.7: they run at 47 to 48 M SPS, not Stage A's 44
    to 45 M. An on-policy epoch (T 32, 8 GPUs, 33.5 M rows) is the rollout, 0.32 s in every run, then the update, one
    after the other (`profile/rollout_seconds`, `profile/update_seconds`); the update takes about 17 ms plus 0.57 s
    times the share of the rollout's rows it trains (`k_0093`, `k_0095`, `k_0096` within 2 %). Without the filter
    that share is 66 to 70 % (masked rows 26 to 34 %, and the segment's last step, advantage 0, about 3.6 %), so the
    update takes 0.37 to 0.42 s and SPS falls from 48 M to 45 M as fewer agents crash and fewer rows are masked;
    the threshold filter at 0.01 trains 30 to 35 % (`k_0096`: 41 to 47 % of the valid rows have |advantage| of at
    least 0.01 times the EMA of the largest, 0.03 to 0.06), so its update takes 0.18 to 0.22 s and it runs at 62 to
    67 M SPS, 1.9 to 2.0 optimizer steps per second against 1.3 to 1.4.

- **`train.adv_filter_fixed_minibatch_count` is not checked against the rollout.** The rollout must hold that many
  minibatches of valid transitions (14 to 36 % of a rollout are masked), and the validation compares the minibatches
  with the whole rollout, not with its valid part: a horizon too short for the count passes and trains fewer
  minibatches. In the CaRL run (section 1.3) four minibatches of 524,288 rows were 25 % of a rollout of horizon 64,
  near the 27.9 % that the threshold filter keeps in job 10770 (the user's condition: runs of about equal length),
  and every epoch had its four.
- **A hyperparameter sweep over sample budgets** (rungs of 1 B to 1 T samples, the training return as the target) was
  reviewed and the user declined the proposal: "too much compute for too little potential gain". Section 1.4 holds
  what the review measured.
- **The cluster's project folder is not a git clone yet.** The user sets it up (`git init`, `git remote add`,
  `git fetch`, `git checkout -f main` in the folder; the ignored parts are in place). Until then uncommitted and
  committed trees alike run from `experiments/scratch/trees/<name>`. A real requeue by Slurm and two jobs building at
  the same time are untested in the new layout.
- **`tests/golden_large/`** (514 MB on the dev PC and in the cluster's project folder) is read by nothing any more
  (section 2.2, commit 818d8ea); deleting the folders is the user's call.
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
