# Exactness and numerics facts

Part of the project's reference, split out of `AGENTS.md` on 2026-12-09 unchanged and under the section numbers it
had there. "Section N" here and anywhere in the repository, also written "AGENTS.md section N", is the section with
that number:
1 `docs/results.md`; 2, 3, 12 and 13 `AGENTS.md`; 4 `docs/training.md`; 5 and 6 `docs/speed.md`; 7 `docs/numerics.md`;
8 `docs/evaluation.md`; 9 `docs/cluster.md`; 10 `docs/toolchain.md`; 11 `docs/decisions.md`
(the table at the top of `AGENTS.md`). Keep this file current as `CLAUDE.md` says.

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
  changes the model. On a GPU that other programs use too, name `runtime.update_chunk_rows` as well: `auto` fits the chunks into the
  memory that is free at the start, and their size changes last bits (2026-12-14: 32,768 rows beside another job and 65,536
  alone gave two models).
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
