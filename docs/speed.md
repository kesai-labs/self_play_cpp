# Speed: where the time goes, and findings for further tuning

Part of the project's reference, split out of `README.md` on 2026-12-09 unchanged and under the section numbers it
had there. "Section N" here and anywhere in the repository, also written "README.md section N", is the section with
that number:
1 `docs/results.md`; 2, 3, 12 and 13 `README.md`; 4 `docs/training.md`; 5 and 6 `docs/speed.md`; 7 `docs/numerics.md`;
8 `docs/evaluation.md`; 9 `docs/cluster.md`; 10 `docs/toolchain.md`; 11 `docs/decisions.md`
(the table at the top of `README.md`). Keep this file current as `CLAUDE.md` says.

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
    faster one (commit b5a2a35, `docs/history/tuned_kernels.md`).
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
    reads 14.32 M (`docs/history/tuned_kernels.md`) and a cluster rank has its slice of 16 maps.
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
  slower in the half-scale copy (2026-12-01, `docs/history/tuned_kernels.md`). Judge such changes by the half-scale copy.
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
  (`docs/history/tuned_kernels.md`). The unit tests gave a warp group at most 3 batch rows, so no test ever reached a refill; now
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
  c8c1548 had one trial, clean (`docs/history/tuned_kernels.md`); commit 2de5c1b, whose kernels are b5a2a35's, six (job 12744,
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
  the expected duration bounds a hang (the runs of 2026-12-02, `docs/history/tuned_kernels.md`); the 3 days of section 2.4's command do
  not.
