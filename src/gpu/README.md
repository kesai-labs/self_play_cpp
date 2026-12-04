# gpu: CUDA kernels and device utilities

Everything that runs on the GPU sits behind the C-style interface `gpu_api.h`. The `.cu` files are compiled by nvcc
with GCC 15 (C++20); host code is GCC 16 (C++26); only plain structs, raw pointers and fixed-width integers cross
between them (PLAN.md section 6).

| File | What it is | Reference |
|---|---|---|
| `gpu_api.h` | Declarations and contracts of every kernel-launching function. Read this first. | |
| `device.{hpp,cpp}` | One device with its main stream, a side stream (`device_fork` / `device_join`: two independent groups of kernels share the GPU) and one cuBLAS handle; tracked allocations (`device_alloc`), error macros `SPC_CUDA` / `SPC_CUBLAS`, optional stage profiler (`device_stage`), optional blocking waits (`device_open(..., blocking_sync)`). | |
| `linear.{hpp,cpp}` | Matrix products of the dense layers: cuBLASLt matmul with BIAS epilogue for forward layers, `cublasGemmEx` / `cublasSgemm` for the backward products; for a ReLU trunk the products that contain the activation (cuBLASLt epilogues RELU_BIAS, DRELU, BGRADB) and for the rollout head the three-product float32 layer. | what `torch.addmm` and `torch.mm` call |
| `muon.{hpp,cpp}` | Muon on one weight matrix (the trainer's optimizer of the hidden matrices): momentum and Nesterov update, the normalisation, a Newton-Schulz iteration of bf16 products (`linear.hpp`, `matmul_bf16`: cuBLASLt with alpha, beta and an output apart from C, float32 reductions only), the update at a step RMS of `update_rms` times the learning rate. Two coefficient schedules: torch's (Keller Jordan's, five times) and PufferLib 5.0's (a triple per step; the trainer's). | `torch.optim.Muon` (PyTorch 2.12, `torch/optim/_muon.py`), PufferLib 5.0 `src/algo.cu` `muon_step` |
| `tensor_core_peak.{hpp,cpp}` | Measures the bf16 tensor-core peak (denominator of MFU). | `opengigaflow/tensor_core_peak.py` |
| `slot_encoder_layout.hpp` | Host-side conversion of an encoder's float32 weights into the kernel layouts (tests, loading). | `fused_slot_encoder.py` `pad_weight`, `_feature_pad` |
| `kernels/kernel_common.cuh` | PTX wrappers (`mma.sync`, `ldmatrix`, `cp.async`), bf16/f16 conversions, the accessors of `SpcObsBlock` (raw observation rows) and `SpcSlotInput` (prepared encoder input). | `cuda_slot_encoder.py` helper strings |
| `kernels/slot_encoder.cu` | Fused slot encoder: input preparation (one decode of the observation block per batch, from f16 rows or, for the evaluation, from float32 rows: `SpcObsBlock::rows_f32`), forward, backward, second-layer weight gradient, reduction of partial sums; the dispatch to the second kernels below. Both forward kernels can also write the pooled values' e4m3 codes at a predicted scale (`SpcPooledCodes`: a native FP8 trunk's layer-0 input, checked by `spc_fp8_resolve_codes_bf16`) and, for the NVFP4 trunk, their NVFP4 codes and block scales at a predicted tensor shift (`SpcPooledCodes::nvfp4_codes`, checked by `spc_nvfp4_resolve_codes_bf16`), and store their outputs 8 columns per lane (`quad_transpose`). | `cuda_slot_encoder.py` `CUDA_SRC_FWD`, `CUDA_SRC_BWD`, `CUDA_SRC_W2` |
| `kernels/slot_encoder_native_forward.cu`, `kernels/slot_encoder_native_backward.cu`, `kernels/slot_encoder_common.cuh` | The second forward and backward kernels of the production encoders (width 256, RMSNorm, native FP8; the backward with one scale per tensor and 16 slots or more), which the calls use unless `SpcSlotEncoderWeights::kernel` is `SPC_ENCODER_KERNELS_FIRST`: persistent blocks of independent groups of 4 warps with named barriers, W2's codes resident in shared memory, the groups' products taking turns. The forward gives the first kernel's results bit for bit; the backward the same per-value steps with its weight gradients summed in another order (each file's head comment says why and how). `slot_encoder_common.cuh`: what they share with `slot_encoder.cu` (the W2 code-stage swizzle, the launch declarations). | none |
| `kernels/dense.cu` | bf16 GELU forward and backward (also fused with the cast at the head border and with the bias gradient's column sum), ReLU backward, the ReLU trunk's bit masks and casts, column sums, a bf16 head's output-layer backward in one pass (`spc_head_output_backward_bf16`; `_strided` for a head's columns of rows that hold both heads of a shared network), weight refresh. | PyTorch's element-wise CUDA kernels |
| `kernels/fp8.cu`, `kernels/fp8_common.cuh` | FP8 emulation (`gpu_api.h`, "FP8 emulation"): rounds a bf16 tensor in place to e4m3 or e5m2 values at the tensor's own power-of-two scale (largest magnitude, then the rounding); the device helpers also serve the forward encoder kernel's FP8 modes. Native FP8 ("Native FP8"): the same rounding as codes and a shift (`spc_fp8_cast_bf16`, one pass with a known amax `spc_fp8_cast_bf16_with_amax`, and `spc_fp8_resolve_codes_bf16`, which casts only when the codes its producers wrote at a predicted scale were at the wrong one), the rounding with a known amax (of a whole tensor, or of a column range at a tensor's scale: `spc_fp8_round_bf16_columns_with_amax`), the transpose of a code matrix, and an encoder's W2 codes rearranged for its backward kernel (`spc_fp8_transpose_chunked_codes`). `fp8_common.cuh` also holds the FP8 `mma` (`mma_fp8_16832`), the decodes through f16 and the scale rule of a tensor (`fp8_tensor_scale`) that the native kernels share. | none (the reference has no FP8 path) |
| `kernels/fp8_gemm.cu` | Native FP8 products (`mma.m16n8k32`, float32 sums, fixed order): the dense layer's forward product with bias, ReLU, mask and amax in the epilogue, the masked input gradient, and the weight and bias gradients (operands read as stored, flipped by the 8-bit transposing `ldmatrix` of sm_120a; rows split into parts added in order). The forward and input-gradient products can write their output as FP8 codes instead of bf16 (`*_codes`: at a predicted scale, corrected by a second launch when the output's largest magnitude gives another; `tn::CodesOut`; the two gradient products' `*_slack` forms also keep a predicted scale that is up to `scale_slack` binades too coarse, which is no longer the cast's scale: `extensions.fp8_scaling: tensor_sticky`). The input-gradient product also takes bf16 operands on the same tiles (`mma.m16n8k16`; `spc_bf16_linear_backward_input_masked`, cuBLASLt's bits), and the sum of two such products, each rounded, in one kernel (`spc_bf16_linear_backward_input_masked_sum`: the shared network's heads; `_strided` when their gradients lie side by side in one buffer). Blocks of 128 x 128, 8 warps, 3-slot cp.async pipelines, widths in multiples of 64. | none |
| `kernels/fp4.cu` | NVFP4 quantization (`gpu_api.h`, "NVFP4"): a bf16 matrix to packed e2m1 codes with a ue4m3 scale byte per block of 16 of a row at the tensor's power-of-two scale, rounded to nearest even or stochastically, optionally with the tensor's FP8 codes in the same read; a weight in tiles of 16 x 16 written by rows and transposed; the amax pass; the check of codes that a producer wrote at a predicted tensor shift (`spc_nvfp4_resolve_codes_bf16`). The products on these operands are `kernels/fp8_gemm.cu`'s `tn::linear_kernel` with the operand format `NVFP4_OPERANDS` (the same tiles, one `mma_nvfp4_16864` of 64 products per 32-byte k step), whose epilogue can write the output as NVFP4 codes (`tn::CodesOut`). | none (not in the reference) |
| `kernels/ppo.cu` | Rollout step (action sampling, bookkeeping), GAE, advantage statistics, loss gradients. | `rl.py` `evaluate`, `_ppo_loss`, `_compute_advantages`; `pytorch.py` `sample_logits`; `custom_gae.cu` |
| `kernels/optimizer.cu` | Sum of squares, clipped AdamW step (with a mask of the elements it leaves to Muon), Muon's element-wise steps (momentum with the Nesterov update and its sum of squares, normalisation, update). | `clip_grad_norm_`, `torch.optim.AdamW` (foreach), `torch.optim.Muon` |
| `kernels/select.cu` | Thrust: valid transitions sorted by absolute advantage, random permutations. | `rl.py` 574-642 |
| `kernels/reduce.cuh` | Deterministic reductions: float64 scalar statistics (fixed tree per block, then level by level) and float32 column sums of partial rows (`launch_column_reduce`: groups of 32 rows per thread, coalesced, level by level). | |
| `kernels/tensor_core_peak.cu` | The spin kernels: bf16 (the reference's) and FP8 (e4m3, m16n8k32; the peak for native FP8 products). | `tensor_core_peak.py` `SPIN_SOURCE` |
| `kernels/eval_actions.cu` | The evaluation's continuous actions from the logits: mean (PyTorch's warp softmax, then the 12-class dot product as one bf16 `mma.sync` m16n8k16, as cuBLAS computes it; a float32 sum is not the same) and mode. Bit-identical to PyTorch (`tests/gpu/test_eval_actions.cpp`). For the replay pages: the class probabilities, the argmax class and the entropy (`spc_eval_policy_outputs`; probabilities and class bit-identical to PyTorch's), and the pool winners of a slot encoder in float32 (`spc_eval_slot_features_f32`, `spc_eval_norm_relu_f32`, `spc_eval_pool_winner_counts`, with `gpu::linear_forward_f32` between them; `src/eval/eval_runner.hpp` `eval_pool_winner_counts`). | `pytorch.py` `sample_logits` (mean, mode), `ocean/torch.py` `discrete_probs_to_continuous_mean`, `pool_slot_counts`; `eval_replay.py` `capture_frame` |
| `reference/eval_actions_reference.*` | Plain C++ model of the evaluation's action selection, for tests. | |
| `reference/fp8_reference.*` | Plain C++ of the FP8 rounding rules (nearest value, ties to even, saturating, the scale of a tensor), for tests. | |
| `reference/muon_reference.*` | Plain C++ of Muon's step with the same rounding points (the products' sums in double), for tests. | |
| `reference/slot_encoder_reference.*` | Plain C++ forward and backward of the slot encoder with the same rounding points, for tests. | |

## Invariants
- Launch functions enqueue on the given stream and return without waiting; they return 0 or the `cudaError_t`.
  Only the Thrust-based functions in `select.cu` that return a count wait for the stream.
- No device memory is allocated after start-up except inside Thrust's sorts and cuBLAS's internal workspaces.
- Rounding points mirror PyTorch's bf16 autocast (list in `policy/policy.hpp`). The slot encoder arithmetic is the
  reference's; changing it breaks bit-level parity tests. nvcc's default FMA contraction is on for device code, as
  it is in the reference's NVRTC build; `optimizer.cu` spells out where FMAs belong.
- Every reduction has a fixed order of additions, so results are reproducible run to run.
- 16-byte loads: buffers passed to the slot encoder (pooled rows, gradient rows) and to the vectorised element-wise
  kernels must be 16-byte aligned; `device_alloc` returns 256-byte aligned memory.

- Sizes: row counts are 32-bit, element counts and offsets 64-bit. A chunk of 393,216 rows has more than 2^31
  stored lane activations; index arithmetic on such buffers must be `int64_t`.

## The encoders' input

The encoder kernels do not read the observation rows. `spc_slot_encoder_prepare_input` decodes an encoder's block
once per batch (row gather through `row_index`, f16 to bf16, one-hot expansion of the traffic-control columns,
padding to the tile width, valid-slot counts) into a `SpcSlotInput`, and the forward and backward kernels of both
networks copy their x tiles from it in 16-byte pieces. The policy prepares all its encoders at once
(`spc_slot_encoder_prepare_inputs`, the same bits): a block copies 16 whole rows into shared memory in 16-byte pieces
and writes every encoder's pieces from there, one read of each row instead of one per encoder (1.27 instead of
1.50 ms for 393,216 rows, job 7585). Its order is `x_by_block` (blocks of 64 batch rows, slot after
slot): the forward kernel's tiles (64 rows of one slot) are contiguous there; the backward kernels walk the (row,
slot) pairs row by row and gather each pair's 32 bytes (`slot_input_pair`). Measured on the PRO 6000: reading the f16
rows value by value inside the kernels cost 23 ms of a 239 ms minibatch (with the loads stubbed out: 215.5 ms); the
prepared input brings it to 218.5 ms, of which the preparation is 2.3 ms. Until 2026-11-24 the preparation also
wrote a second copy in the backward kernels' order (`x_by_row`); without it (job 7538, native FP8, 393,216 rows) the
preparation takes 1.50 instead of 2.33 ms and the backward kernels gather (lane 4.69 against 4.41 ms, boundary 4.02
against 3.79, partner 2.69 against 2.54): about 0.15 ms faster in all, and 1.2 GB less workspace.

## Measured (2026-11-25): the production update, part by part
One RTX PRO 6000, one job (10992): `spc_bench 393216 393216 16384 5 second_bf16_heads_shared` without a mode (bf16),
with `native` (the default of a training) and with `nvfp4`: the shared second design with bf16 heads, which is what
a full run trains. Stage times in ms; they include about 1 ms of profiling waits per update.

| Part | bf16 | native FP8 | NVFP4 trunk | The multiplies alone (FP8) |
|---|---|---|---|---|
| Trunk products | 24.6 | 13.6 | 11.7 | 8.3 |
| Lane, boundary and partner encoders: forward kernels | 17.6 | 9.6 | 9.7 | 5.0 |
| The same encoders: backward kernels | 23.1 | 11.7 | 11.7 | 5.3 |
| The same encoders: second-layer weight gradients (`slot_encoder_w2_kernel`) | 8.9 | 7.1 | 7.1 | 0 |
| Ego, context and traffic-control encoders, input preparation, reductions | 6.3 | 5.1 | 5.5 | 0.2 |
| Heads (bf16 in all three) | 5.2 | 5.3 | 5.5 | 2.7 |
| Optimizer step, loss, rest | 0.4 | 0.6 | 0.8 | 0 |
| **Update (without the profiling waits)** | **85.66** | **51.96** | **51.09** | 21.5 |
| Inference of 16,384 rows | 1.151 | 0.774 | 0.724 | |

- **"The multiplies alone"** is the time the products that a part's kernels execute would take at the tensor
  cores' measured peak rate (bf16 466.8, FP8 933.5 TFLOP/s), with every slot valid. It is not the MFU's count
  (`policy_matmul_flops_per_transition`; root `README.md` section 5), which has the products the model requires
  and no others:
  - The backward kernels multiply the routed gradient of every slot, although behind the max over the slots only
    the winning slot's values are not zero (4.7 of the 5.3 ms), and compute the first layer again (0.3 ms). The
    MFU counts 0.5 ms for that row: the products with the winning slots' values (0.17 ms) and the first layer's
    weight gradient.
  - The second-layer weight gradient of these encoders was a sparse float32 sum on the CUDA cores when the table
    was measured (one 256-vector of the winning slot per row and feature): no tensor-core product, so 0 here.
    The MFU counts the product the model requires, once per row: 0.3 ms. Since commit 249b514 an FP8 tensor-core
    kernel computes it for some encoders (`launch_w2`; since commit b5a2a35 those with at most 24 slots, partner
    and traffic control), and the count weighs theirs against the FP8 peak.
  - By the MFU's count the update's multiplies are 17.0 ms, not 21.5 ms.
- **What is not the multiply stays when the format gets narrower.** One forward pass of the trunk (three products)
  takes 7.56 / 4.82 / 3.85 ms in bf16 / FP8 / NVFP4 (bf16 plus a mask pass of 1.83 ms); the multiply at the peak rate
  is 5.52 / 2.76 / 1.38 ms of that and everything else 2.04 / 2.06 / 2.47 ms (reading the operand, bias, ReLU, mask,
  rounding to the next operand's codes, writing them). FP8 was 1.65 times faster than bf16 because it also halved
  the bytes and allowed other kernels (W2's codes fit into shared memory, fused outputs, no mask pass); a format
  of 4 bits halves only a multiply that is 41 % of the update.
- **A narrower format in the 256-wide encoders has a measured ceiling of 4.0 % of the update** (PRO 6000; 8.3 % on
  an RTX 5090): their second-layer product loops with every second k32 step, numbers wrong on purpose (job 10989,
  PLAN.md section 10, 2026-11-25 15:25). The forward kernels gain 4 % from it, the backward kernels 15 %.
- **The 128-wide encoders run the first kernels** (`fwd::slot_encoder_forward_kernel`, `bwd::...`): 2.4 to 7.9 ps
  per output value in the forward pass against 1.1 ps in the 256-wide encoders' second kernels, 77 against 26
  instructions per output value. Bringing them to the second kernels' design was estimated at 1.5 ms of the update
  for 1 to 2 days and declined by the user on 2026-11-25, as were the other candidates of that day (PLAN.md,
  section 10, entries of 15:54 and after).

## Measured (2026-11-21)
`build/<preset>/src/app/spc_bench <minibatch rows> <chunk rows> <inference rows> <repeats>` prints the stage table
and times inference with both heads. Its synthetic observation rows had half-empty slot blocks then; real rows are
almost full (lanes 34.8 of 35), and a minibatch step of a real run took about 4 % longer than the benchmark said.
Since commit c8c1548 the benchmark's rows have the valid slots of real rows, and its eighth argument `half` gives
the rows of this section (`src/app/README.md`).

The MFU values of this section are in the reference's FLOP count (every slot, and both gradients of an encoder's
second layer once per slot; root `README.md` section 5), which the trainer and the benchmark printed until commit
249b514. On those half-empty rows today's count reads 0.50 times the update's MFU and 0.69 times the inference's.
The times stand.

| GPU | Update | Inference (rollout head on the tensor cores / float32 head) |
|---|---|---|
| RTX 5090 (peak 246 TFLOP/s) | 65,536 rows: 49.2 ms, MFU 61 % (PyTorch, uncompiled policy: 54.2 ms) | 16,384 rows: 3.74 / 3.78 ms |
| RTX PRO 6000 Blackwell (peak 467 TFLOP/s) | 393,216 rows in one chunk: 213.9 ms, MFU 44.2 % | 16,384 rows: 2.52 / 2.72 ms (MFU 52.5 / 48.6 %); 32,768 rows: 4.99 / 5.36 ms |
| the same, second network design (`spc_bench ... second`) | 187.9 ms, MFU 50.5 % (ReLU trunk alone 202.9 ms, RMSNorm encoders alone 199.5 ms) | 16,384 rows: 2.30 ms (MFU 57.4 %); 32,768 rows: 4.53 ms |

**The two GPUs do not rank changes the same way.** On the 5090 the tensor cores are the limit almost everywhere
(MFU above 60 %); on the PRO 6000 they are 1.9 times faster and everything else is not, so the fused encoder
kernels are bound by what happens between the products. Measure kernel changes on the PRO 6000
(`tools/cluster_bench.sbatch`, or two binaries side by side with `tools/cluster_run.sbatch`).

Per 393,216-row minibatch on the PRO 6000 (both networks): encoder backward main kernels 58 ms, encoder forward
39.6 ms, second-layer weight-gradient kernels 26 ms, trunk products 42 ms (cuBLAS bf16, 80 % of the peak), GELU
passes 26 ms (at the memory bandwidth), float32 heads 22 ms, input preparation 2.3 ms.

**The second network design** (`policy/README.md`) removes work of exactly those kinds. Per minibatch on the PRO
6000: the GELU passes (24.9 ms) become mask passes for the hidden layers (2.4 ms; the encoder kernels write the
first mask in their last store), the cast in front of the float32 head (3.4 ms) and the cast back with the mask
(3.3 ms), and the masked input-gradient products take 3 ms more than the plain ones (17.0 against 14.1 ms); the
weight-gradient products, which now also give the bias gradients, take 13.4 against 12.9 ms. RMSNorm
brings the backward kernels of the lane, boundary and partner encoders from 58 to
46 ms (lane 23.6 -> 18.8) and the forward kernels from 39.6 to 38.1 ms. What cuBLASLt's epilogues can and cannot be trusted with is in the header of
`linear.hpp` and pinned by `tests/gpu/test_dense.cpp`: the ReLU forward epilogue (RELU_BIAS) and the masked gradient
(DRELU) are bit-identical to the plain product plus the element-wise step at every trunk shape tried (the one
exception found is the input gradient of a bf16 head's 256 <- 12 layer: 3 values per million one bf16 step from
`cublasGemmEx`, both within the rounding of the exact sum), the weight gradient
with the bias gradient (BGRADB) is at least as exact as `cublasGemmEx`; its mask-writing epilogue (RELU_AUX_BIAS) is
wrong by several bf16 steps below about 500 rows whichever algorithm is picked, and the bias gradient of
DRELU_BGRAD is one bf16 step off in half of the sums. So the masks come from this module's own kernels
(`spc_relu_mask_bf16` and the encoder kernels, in the bit layout DRELU reads) and the bias gradient from BGRADB.
One more thing to know about cuBLASLt: for a product over many rows it splits the rows into groups, and two of
its three ways to add the groups' results do so in the output type, bf16. `linear.cpp` allows only the float32
one for the ReLU trunk's backward products and gives the weight-gradient product 128 MiB of scratch memory of its
own, so that cuBLASLt can use the 13 to 20 groups it prefers for 393,216 rows (with the 32 MiB of the other
products: 6 or 7 groups and 5 ms more per step; unrestricted and with 32 MiB: the bf16 reduction).

What Nsight Compute shows for the 256-wide encoder kernels (`ncu --set full`, then `ncu --import <report> --page
source --print-source sass --csv` for stall samples per instruction; recipe in `tools/cluster_run.sbatch`):
- Forward (inference variant): tensor pipe 54 % busy. One block of 512 threads per SM: 94 kB of shared memory and
  128 registers per thread are both the SM's limit, so no second block fits. By phase: second-layer product 66 %
  of the time with the tensor pipe about 82 % busy, LayerNorm 20 %, epilogues 14 %. All 16 warps of an SM do
  LayerNorm at the same time, and the tensor cores idle meanwhile.
- Backward: tensor pipe 36 % busy, 8 warps per SM at 255 registers per thread (again the SM's limit). Pool
  backward 19 %, the two products about 45 %, LayerNorm backward 23 %, first-layer weight gradient 10 %. With 8
  warps an SM is limited by instruction latency.
- Second-layer weight gradient: 61 % of the warp time waits for global memory, DRAM at 76 % of its bandwidth: it
  reads the stored activations of the winning slots, about 4 GB per lane launch.

Tried on the PRO 6000, in order of what they taught:
- kept: the next slot's x tile by `cp.async` right after the first product instead of load-to-register and store
  (the old form made every slot wait for global memory at the barrier in front of LayerNorm): forward encoders
  44.7 -> 39.6 ms, inference 5.42 -> 5.35 ms. The backward kernel's x tile the same way and its pool-backward loads
  one pass ahead: 0.3 %.
- lost, reverted: all pool-backward loads of a tile at once (256-wide backward kernels 12 % slower); LayerNorm
  with one 8-column piece of four rows per thread and gamma/beta in registers (bit-identical, inference 3.6 %
  slower: the partial sums then pass from lane to lane in four stages); pool backward by bit masks (no change);
  skipping the stream of second-layer weights (2 %, so the stream is not the limit); in the weight-gradient
  kernel, touching the next row's activations one row early with discarded volatile loads (three times slower).
- Thread block clusters (distributed shared memory) cannot hold the second-layer weights for the product:
  `ldmatrix` does not read a peer block's shared memory, and plain loads from it feed a tensor-core loop at 7 %
  of the local rate (RTX 5090). So a 256-wide block cannot get a second activation buffer (99 kB of shared
  memory per SM), which is what overlapping LayerNorm with the product would need.
- The stall reasons say where warps wait, not what a change gains. A faster kernel needs the tensor cores busy
  while LayerNorm and the epilogues run, which within the register and shared-memory limits means another kernel
  design, not a tuning step.

## Tests
`tests/gpu/test_slot_encoder.cpp` (the prepared input value by value, and all encoders' in one pass against one
pass each; kernels against the C++
reference: shapes, tile boundaries, gather, one-hot, counts; the same with RMSNorm and with the ReLU on the pooled
output; the RMSNorm backward formula as a derivative), `tests/gpu/test_dense.cpp` (element-wise kernels against
host formulas, fused kernels against the separate steps, column sums, the ReLU masks and casts on both paths, the
ReLU trunk's three products against the plain products from 7 to 40,000 rows and at 393,216, the same for the two
layer shapes of a bf16 head, the head output layer's one-pass backward against the separate kernels bit for bit and
against cuBLASLt's masked product, the bf16-operand product and the two-head sum against cuBLASLt and the separate
sum bit for bit (bf16 and codes for any scale prediction), the cast of a float32 gradient to bf16, the side stream,
blocking waits),
`tests/gpu/test_tensor_core_peak.cpp` (both peaks; FP8 is twice bf16), `tests/gpu/test_fp8.cpp` (the FP8 rounding
against the host reference bit for bit, and the forward encoder kernel with `fp8_normed` 1 and 2: mode 2 gives mode
1's bits, and with `normed_codes` stores their codes, from which the backward pass gives the gradients of the bf16
values bit for bit; the second forward kernel against the first bit for bit; the second backward kernel against the
first: the same bits where every sum is order-free, float32 rounding otherwise), `tests/gpu/test_fp8_native.cpp` (also:
the products and the gradient sum that write codes give the cast's codes for any predicted scale, and with a scale slack the cast's codes at the shift they report, which is the prediction when that is 0 to slack binades above the tensor's) (the casts against the emulation bit for bit, the native products against
exact sums and against the emulation's cuBLASLt calls: forward and input gradient bit-identical, weight gradient
98 to 100 %), `tests/gpu/test_muon.cpp` (Muon: three steps against `torch.optim.Muon` from
`tests/golden/gpu/muon_torch.safetensors`, bit-identical on an RTX 5090 in the momentum, the orthogonalised update and
the weights; the element-wise kernels against the host reference bit for bit; the iteration against the host's sums
in double, 0 to 7e-3 relative at shapes up to 256 x 1024, wide and tall; at the trainer's shapes PufferLib's schedule
leaves an RMS of s^2 - 1 of 0.031 to 0.039 over the singular values, torch's 0.24 to 0.38; a step's RMS is
`update_rms` times the learning rate within 0.2 %; the AdamW mask), and the PyTorch parity tests in `tests/policy/`
and `tests/ppo/`. The build targets sm_120a
(`CMAKE_CUDA_ARCHITECTURES 120a-real`): the native FP8 weight gradient needs its 8-bit transposing `ldmatrix`.
