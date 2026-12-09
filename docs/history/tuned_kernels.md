# The runs of the tuned kernels (commits c8c1548 and 2de5c1b)

A log, moved out of `README.md` section 12 on 2026-12-09 as it stood: what was tried and found, in the order it was
written, with job numbers and the user's words. Nobody reads it by default. What holds now is in `README.md` (results
in section 1, options and defaults in section 4, decisions in section 11, what is open in section 12); where the two
differ, `README.md` is right. "Section N" in the text is a section by the number it had in `README.md`: the table at the top of `README.md`
says which file holds it. "Section 12", "this section",
"above" and "below" that point beyond an item mean the other files of this folder, which its `README.md` lists in
the order they had. Add to the log as the work goes on.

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
