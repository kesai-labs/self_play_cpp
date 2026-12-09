# policy: the Drive policy on the GPU

Port of `opengigaflow/ocean/torch.py` (`Drive`, `DriveBackbone`) and `opengigaflow/pytorch.py` (`layer_init`).

| File | What it is |
|---|---|
| `policy.{hpp,cpp}` | Shapes (`policy_shape`), the flat parameter buffer and its state_dict names (`param_layout`), FLOP counting for MFU, working copies of the weights, the inference forward pass (rollouts) and the training forward and backward passes: of one network (`policy_forward_train`, `policy_backward`), or of a shared network with both heads (`policy_forward_train_shared`, `policy_backward_shared`). |
| `policy_init.{hpp,cpp}` | Orthogonal initialisation (Gram-Schmidt on Philox Gaussians), gains as in the reference. |
| `policy_io.{hpp,cpp}` | Parameters to and from safetensors tensors named like the PyTorch state_dict. |

## Network designs
`PolicyDesign` (in `PolicyShape`, from the config) selects between the reference's design and the parts of the
second one, which exists because it is faster on the GPU (user's ablation of 2026-11-21). Since 2026-12-01 the
config's defaults are all parts of the second design with native FP8 (`docs/training.md` section 4.3);
`config_set_reference_design` gives the reference's:

| Part | Config key | What changes | Update step on an RTX PRO 6000 (393,216 rows) |
|---|---|---|---|
| reference | `config_set_reference_design` (the defaults until 2026-12-01) | GELU trunk, LayerNorm encoders | 214.0 ms, MFU 44.3 % |
| ReLU trunk | `policy.backbone_activation=relu` (the reference has this key) | no pass over the activations for the activation: the first ReLU is the encoder kernels' last store, the others are epilogues of the matrix products (`gpu/linear.hpp`), the backward pass masks inside the input-gradient products, which read ReLU bit masks; the bias gradients come out of the weight-gradient products. The encoder kernels write the first mask. Left: one pass per hidden layer that writes its mask, and the two casts at the float32 head | 202.9 ms, MFU 46.7 % |
| RMSNorm encoders | `extensions.encoder_norm=rms_norm` (this trainer only) | `torch.nn.RMSNorm(width, eps=1e-5)` in place of `nn.LayerNorm`: no mean, no bias. The parameters `<encoder>.1.bias` do not exist (2,304 fewer; 80 tensors instead of 92). The backward kernel needs two row reductions instead of four | 199.5 ms, MFU 47.4 % |
| second design | both | | **187.9 ms, MFU 50.5 %**; rollout inference of 32,768 rows 5.03 -> 4.53 ms. In a 300-epoch run on 7 GPUs: 201 against 228 ms per minibatch step, epoch MFU 49.0 against 44.5 % |
| bf16 heads | `policy.fp32_heads=false train.tf32=true` (reference keys; the reference demands the second with the first; here for the ReLU trunk only) | the heads compute in bfloat16 like the trunk, as PyTorch does under autocast: Linear -> ReLU -> Linear as two more tensor-core products (`RELU_BIAS`, `BIAS`), logits and values rounded to bf16 and then cast for the float32 loss; the loss gradient is rounded to bf16 on its way back, each head layer's weight and bias gradient come from one product (`BGRADB`), and the input gradients are masked inside the products (`DRELU`: the head's own ReLU mask, then the trunk's last one). No float32 product and no cast of the trunk's output is left. Same parameter tensors | on top of the second design: **169.8 ms, MFU 55.6 %** (head stages 9.1 ms instead of 28.8 ms); rollout inference of 32,768 rows 4.54 -> 4.22 ms (MFU 62.7 %) |
| shared network | `extensions.shared_network=true` (this trainer only: the reference had it as `policy.shared_network` until its commit `cda8d310` removed the option; here on the ReLU trunk with bf16 heads only, either encoder norm) | one backbone (the six encoders and the trunk) for actor and critic, a head each. The tensors `critic_backbone.*` do not exist: 4,070,925 parameters instead of 7,613,709 on top of the second design. One backbone pass per row in the rollout and in the update: 19.36 M matmul FLOPs forward and 35.97 M forward + backward per transition instead of 37.66 M and 68.77 M (52.3 %) with every slot valid (57.66 M instead of 112.15 M, 51.4 %, in the reference's count, which this table's MFU values use: the points below). In the update both heads read the trunk's output; their two bf16 gradients of it are added in float32 and rounded once (`spc_add_bf16`'s rounding, inside the heads' input-gradient kernel `spc_bf16_linear_backward_input_masked_sum` when the widths suit it), as autograd adds them under autocast, and one backward pass runs through the backbone. The value loss therefore trains the backbone too, weighted by `train.vf_coef`. The gradient-clipping groups are the ones the reference formed by name: the backbone with the actor head, and the critic head alone | on top of bf16 heads (both measured in one job, 2026-11-23): **92.4 ms, MFU 52.6 %** against 170.0 ms, 55.5 %; rollout inference of 32,768 rows 4.22 -> 2.43 ms (MFU 62.6 -> 55.9 %), of 16,384 rows, the collectors' batch, 2.14 -> 1.49 ms (61.7 -> 45.6 %). What does not halve: the two heads (9.1 ms), the input preparation (2.3 ms) and the sum of the two gradients (1.6 ms), together 13 of the 92 ms. In a full 8-GPU run: an update step in 54 % of the time, the rollout unchanged at 2.5 s (it waits for the simulator), see PLAN.md section 10 |

- The matrix products and therefore the FLOP count of the MFU are the same in every design with two networks. A
  shared network computes and counts its backbone once (`policy_matmul_flops_per_transition`): its MFU is measured
  against the FLOPs it requires, so compare designs by SPS and step time, not by MFU alone.
- Which FLOPs the MFU counts is stated above `PolicyFlops` (`policy.hpp`) and in `docs/speed.md` section 5: the
  products the model requires, which are an encoder's layers once per valid slot and, behind the max over the
  slots, both gradients of its second layer once per row. `policy_matmul_flops_per_transition(shape, fp8, stats)`
  takes the valid slots from `PolicySlotStats` (counted on the GPU in the rollout) and counts every slot without
  them; it also names, product by product, which kernel runs it and so which peak it counts against.
- The table's MFU values are older than that count (2026-11-23 and before; the count is commit 249b514's, of
  2026-12-01, with the fix of 2026-12-04). They are in the reference's count (every slot, and those two gradients
  once per slot) on the benchmark's rows of that time, which had half of the slots valid (`spc_bench ... half`
  today). On such rows today's count reads 0.50 times the table's update MFU and 0.69 times its inference MFU with
  two networks, 0.52 and 0.70 times with a shared one. The step times stand.
- A seed gives every design the same initial matrices (`policy_init.cpp`); a shared network gets the actor's
  backbone and both heads of the design with two networks.
- Checkpoints record the design, including the heads' precision and whether the backbone is shared, and refuse to
  load into another one (`ppo/checkpoint.hpp`).
- **Value-head-only inputs** (ours, 2026-11-27, for `env.reward_mode: carl`, and since 2026-12-09 for
  `env.human_pose_reward`; `policy.hpp` file comment): the observation's last `critic_feature_count` columns (9, the
  CaRL reward's state: `sim/README.md` "CaRL reward mode"; 7 or 1, the logged human's pose or its flag: "The human's
  pose in log replay"; both: 16 or 10) reach only the critic head, `relu(trunk_out @ W1^T + b1 + inputs @ Wc^T)` with
  `critic_head.value_inputs.weight` [256][the columns padded to a multiple of 8] (zero at the start, padding columns
  stay 0, AdamW like the encoders' first layers). Shared network only;
  its heads then compute one after the other instead of side by side, and the NVFP4 trunk (side by side only) is
  unavailable. Tests: `tests/policy/test_critic_inputs.cpp` (for 9, 7 and 1 columns: layout and initialization;
  logits keep their bits whatever the inputs; with a zero weight the outputs are the network's without the inputs,
  bit-identical on an RTX 5090; the weight's gradient against a host sum) and `tests/gpu/test_dense.cpp` (both
  kernels bit for bit).
- The ReLU trunk's forward pass is bit-identical to the reference's (`backbone_activation: relu` there). Its weight
  gradients are too while cuBLASLt makes one pass over the rows; for large batches it splits the rows into groups
  and adds the groups in float32, which is closer to the exactly rounded product than what PyTorch calls (98.5 %
  of the values exactly rounded at 393,216 rows against 56 %, `tests/gpu/test_dense.cpp`).
- **How it trains is the open question** (PLAN.md section 10, 2026-11-21): in the first 300 epochs on 7 GPUs the
  second design reached a tenth of the reference design's score with the same seed. Runs of each part alone and
  of a second seed, and the full ablation run, are what decides whether it is usable.

## FP8 emulation
`extensions.fp8_emulation` (`Policy::fp8`, set by `policy_set_fp8`; the user's experiment of 2026-11-23) makes the
passes compute what FP8 tensor-core products would, on the bf16 products that exist: the operands of the backbone's
products are rounded to 8-bit float values at power-of-two scales, which are bf16 values, and the tensor cores add
FP8 products as they add bf16 products (`gpu/gpu_api.h`, "FP8 emulation"; measured in PLAN.md, 2026-11-23). It costs
time (two passes over every rounded tensor) and is there to answer whether training survives FP8, before any FP8
kernel is written.

| What | Format | Scale | Where |
|---|---|---|---|
| trunk weights, encoders' second-layer weights (both layouts) | e4m3 | the tensor's largest magnitude | `policy_refresh_weights`, after every optimizer step; the master weights stay float32 |
| every trunk layer's input (`trunk_in[0 .. layers - 1]`) | e4m3 | the largest magnitude of the pass's rows | in place, after the layer's ReLU mask is written (`backbone_forward_train`; the same in `policy_forward_inference`) |
| the encoders' second-layer input `normed` | e4m3 | fixed, 2^-3 (`SPC_FP8_NORMED_SHIFT`) | inside the forward kernel, which stores the rounded values (`SpcSlotEncoderWeights::fp8_normed`) |
| every trunk layer's output gradient, the gradient of the pooled values (`fp8_emulation=all` only) | `fp8_gradient_format`: e5m2 or e4m3 | the largest magnitude of the pass's rows | in place, in front of the products that read it (`trunk_backward_relu`) |

- Not rounded: the encoders' first layer (its inputs are raw observations), the norms, both heads (the trunk's
  output stays bf16), biases, weight gradients, the optimizer. A rounding is the identity for the backward pass.
- A scale is a power of two, so the rounding is the same at every scale (4 significant bits for e4m3, 3 for e5m2)
  and the scale only sets where the format ends. On the golden files a rounding moves a tensor by 2.6 % of its norm
  (e4m3) or 5.3 % (e5m2), and 0.01 % of the activations and 0.15 % of the gradients (as e4m3) lie below the
  format's normal values.
- The rollout's pass rounds like the training pass: with the same rows the two give the same bits. With other rows
  in the pass a tensor's scale can differ, which moves a few small values, and since a rounding is a step function a
  last-bit change can move a later activation by a whole e4m3 step: at the production sizes 68 % of the logits were
  bit-identical between a pass of 259 rows and the same rows in a pass of 512, the largest difference 0.6 % of the
  peak. So the policy that collected a transition and the policy of the update differ by that much at equal weights.
- It changes no tensor and no file: a model trained with it loads without it, a run resumes in another mode
  (`tests/ppo/test_trainer.cpp`), and the Python evaluations run the model with bf16 products (`eval/README.md`).

### Native FP8
`extensions.fp8_kernels: native` (`Fp8Options::native`; PLAN.md from 2026-11-23 19:25) computes the same numbers on
the FP8 tensor cores (`gpu/gpu_api.h`, "Native FP8"; "the same numbers" holds with `extensions.fp8_scaling: tensor`,
the trainer's default `tensor_sticky` changes the trunk's gradient scales, see "Gradient scales that may stay"
below): the operands are stored as e4m3/e5m2 codes with the tensor's
shift, the products are `mma.m16n8k32` with float32 sums, and the two scales (powers of two) multiply the sums
before the epilogue. Which products are native:

| Product | Native with | How |
|---|---|---|
| encoders' second layer, forward | `forward` and `all` | the forward kernel's mode 2 (`SpcSlotEncoderWeights::fp8_normed`): normed's codes in shared memory, W2's codes streamed (`w2_fp8_chunked`, cast at every refresh before the rounding); for the 256-wide RMSNorm encoders the second forward kernel (`gpu/kernels/slot_encoder_native_forward.cu`: W2's codes resident, the same bits) |
| trunk forward, input gradient, weight gradient | `all` only (`fp8_native_trunk`) | `spc_fp8_linear_forward_relu` (epilogue: bias, ReLU, bf16 store, the next layer's ReLU mask, the output's largest magnitude), `spc_fp8_linear_backward_input_masked` (reads the weight's transposed codes; epilogue: mask, largest magnitude), `spc_fp8_weight_gradient` (reads both operands as stored, with 8-bit transposing loads) |
| encoders' second layer, input gradient | `all` only | the backward kernel with a `SpcSlotEncoderFp8Gradient` (template `GRAD_FP8`): the pooled gradient rounded to codes at load, multiplied by W2^T's codes (`w2t_fp8_chunked`, `spc_fp8_transpose_chunked_codes` at every refresh); for the 256-wide RMSNorm encoders with 16 slots or more the second backward kernel (`gpu/kernels/slot_encoder_native_backward.cu`) |

- With the native trunk layer 0's input becomes codes at the scale of the largest magnitude the encoder kernels
  reported (`pooled_amax_out`): the encoder kernels write the codes themselves at the scale of the pass before
  (`SpcPooledCodes`), and `spc_fp8_resolve_codes_bf16` casts only when that scale was not the right one (in the update
  0.04 ms where the cast took 0.93). The rollout's pass does the same per network (`InferenceWorkspace::trunk_shifts`
  keeps the predictions from call to call) and writes every later layer's input as codes too (inference of 16,384
  rows 0.865 -> 0.813 ms; with a shared network its six encoders also run on two streams, split by their work, 0.780
  ms; with all encoders' inputs prepared in one pass, 0.756 ms). In the update every later input and every gradient
  between trunk layers is
  written as codes by the kernel that produces it (`spc_fp8_linear_forward_relu_codes`,
  `spc_fp8_linear_backward_input_masked_codes`, and for the top gradient of a shared network the kernel of both heads'
  masked products and their sum, `spc_bf16_linear_backward_input_masked_sum`, see below): at the scale the tensor had
  in the pass before, kept in the first word of its
  shift pair (`TrainWorkspace::trunk_in_shifts`, `grad_shifts`), and written again by a second launch only when the
  tensor's largest magnitude gives another scale. No bf16 copy and no cast pass for those tensors; the codes are the
  cast's codes bit for bit. With two networks the top gradient comes from cuBLAS and takes a cast with its own amax
  pass. Layer 0's bf16 input stays unrounded; the codes hold the emulation's values (`TrainWorkspace::trunk_in_codes`,
  the weight gradients read them).
  `forward` keeps the emulated trunk: its backward pass reads the rounded inputs as bf16.
- The gradient of the pooled values stays unrounded with the native trunk: the encoders' backward and W2 kernels round
  it as they load it (at the scale of the largest magnitude the trunk's first input gradient reported,
  `TrainWorkspace::grad_amax[1]`), and the ego and context columns, which cuBLAS reads, are rounded in place
  (`encoders_backward`). With `forward` the encoders' backward is bf16, as in the emulation.
- The encoders store their second layer's inputs as e4m3 codes, one byte per value (`SpcSlotEncoderWeights::
  normed_codes`, `TrainWorkspace::normed` and `normed_codes`, `encoder_stores_codes`): the same values in half the
  bytes, which the forward kernels write and the W2 kernels read (about 45 kB per row in bf16 with the production
  observation layout). Not the ego and context encoders: their weight gradient is a cuBLAS product of bf16 values.
  The workspace's format follows the FP8 options it is made with; `backbone_forward_train` checks that the policy's
  are the same.
- With `fp8_scaling: tensor` the numbers are the emulation's: the encoder products and the trunk's forward and input-gradient products give the
  emulated bits (`tests/gpu/test_fp8.cpp`, `tests/gpu/test_fp8_native.cpp`); the weight gradient adds its float32 sums
  in another order (row parts added in order, reproducible), at the trainer's sizes 98 % of its values bit-identical
  to cuBLASLt's and the rest one bf16 step apart. The second encoder backward kernel (the production encoders: width
  256, RMSNorm, 16 slots or more) does the same with the encoders' first-layer, b1, gamma and b2 gradients: the same
  values summed in another order (`SpcSlotEncoderWeights::kernel` selects the first kernels for comparisons). On the
  golden files every output is bit-identical to the emulation and at least 97 % of the gradients
  (`tests/policy/test_fp8_emulation.cpp`); a three-epoch training with 64-wide encoders, which only the first kernels
  serve, trains the emulated run's model bit for bit (`tests/ppo/test_trainer.cpp`).
- **Gradient scales that may stay** (`extensions.fp8_scaling: tensor_sticky`, `Fp8Options::sticky_gradient_scale`;
  PLAN.md, 2026-11-24 23:12). The trainer's default since 2026-11-25 (user decision), in effect where these products
  exist, with a native trunk (`trainer_fp8_options`); with emulated kernels the default is `tensor`, and
  `fp8_scaling: tensor` gives a native trunk the emulation's numbers. A gradient's largest magnitude moves between
  minibatches, so the scale
  its codes were written at (the pass before's) is wrong in 22 to 44 % of the passes per tensor in a training, and
  each miss computes the product a second time. With this option the three gradients that the backward products
  write as codes (the two inner trunk gradients, the gradient of the trunk's output) keep a predicted scale that is
  0 to `FP8_STICKY_GRADIENT_SLACK` = 2 binades larger than the tensor's own, and a new scale is the tensor's plus one
  binade (`gpu_api.h`, `spc_fp8_linear_backward_input_masked_codes_slack`). The update is 3.8 % faster per minibatch
  on an RTX PRO 6000 (job 7806), and 3.8 to 4.2 % per optimizer step with 2 and with 4 ranks on run 7630's final
  model (PLAN.md, 2026-11-25 04:04). Other numbers than the emulation's: values more than 2^27 times smaller than an e5m2
  gradient's largest are rounded on a grid up to 4 times coarser, all others are the same. The forward inputs keep
  the exact rule (they miss in 1 to 4 % of the passes).
- The kernels take widths that are multiples of 64 (the trunk's 1152 and 1024, the tests' 384 and 64).
- MFU counts the native products against the measured FP8 peak (`policy_matmul_flops_per_transition(shape, fp8)`).

### NVFP4 trunk
`extensions.fp8_scaling: nvfp4` (`Fp8Options::nvfp4_trunk`; user, 2026-11-25: an ablation next to FP8; PLAN.md,
entries of 2026-11-25 from 11:34) runs the trunk's forward products and input gradients on 4-bit operands
(`gpu/gpu_api.h`, "NVFP4"): values in e2m1 (0, 0.5, 1, 1.5, 2, 3, 4, 6 and their negatives), two per byte, a ue4m3
scale byte per block of 16 values along the summed dimension, a power-of-two scale per tensor. The tensor cores
multiply the block scales in (`mma ... kind::mxf4nvf4.block_scale.scale_vec::4X`, 64 products per instruction: twice
the FP8 instruction's at the same instruction rate, 1,968 against 972 TFLOP/s on an RTX 5090).

- **The recipe** (NVIDIA, "Pretraining Large Language Models with NVFP4", arXiv 2509.25149, where it fits this
  network): activations and weights are rounded to nearest even, the weights in tiles of 16 x 16 with one scale each,
  so that the forward product and the input gradient read the same rounded weight (`spc_nvfp4_quantize_weight`, at
  every refresh); gradients are rounded stochastically (a hash of row, column, a pass counter and the rank's seed:
  a seed gives the same model every time, and every rank has offsets of its own, `TrainWorkspace::nvfp4_stream`;
  with the same offsets on all ranks their rounding errors would be correlated and the mean gradient noisier). The
  heads stay bf16 and the encoders keep their FP8 products, as NVIDIA keeps the first and last layers in higher
  precision.
- **What stays FP8: the trunk's weight gradients.** They sum over the rows, so their operands would need blocks along
  the batch dimension: a second copy of every activation and gradient in another layout. They read the e4m3 codes of
  a layer's input and the e5m2 codes of its output gradient, as in the native FP8 trunk; the kernels that write a
  tensor's NVFP4 codes write those codes beside them. NVIDIA's random Hadamard transform belongs to an NVFP4 weight
  gradient and is not there.
- **Who writes the operands:** the products themselves (`spc_nvfp4_linear_forward_relu_codes`,
  `spc_nvfp4_linear_backward_input_masked_codes`, and the heads' gradient sum with its NVFP4 copy): the epilogue takes
  the largest magnitude of each block of 16 outputs, writes the scale byte and the codes at the tensor shift of the
  pass before, and a second launch writes them again only when that shift is not 0 to 2 binades above the one of the
  output's largest magnitude. A shift that is too large by s makes the scale bytes 2^s times smaller and leaves the
  values alone as long as a block's scale stays a normal ue4m3 number, so the prediction costs nothing (the FP8 codes
  beside them follow the FP8 rules: the inputs' exactly, the gradients' with the slack of `tensor_sticky`). Layer
  0's input is the encoders' pooled output, and their forward kernels write its NVFP4 codes the same way
  (`SpcPooledCodes::nvfp4_codes`; every encoder's columns start and end on a multiple of 16, so a block lies in one
  encoder), with `spc_nvfp4_resolve_codes_bf16` as the launch that quantizes again when the predicted shift does not
  hold. No tensor of the trunk takes a quantization pass of its own. The rollout's pass does the same without the
  FP8 codes, and computes the training pass's values.
- **The conversions:** rounding to nearest is the GPU's own instruction (`cvt.rn.satfinite.e2m1x2.f32`, two values
  per instruction); the stochastic one exists on other chips only (`cvt.rs`: sm_100a, sm_103a), so the gradients'
  rounding is integer arithmetic on the float's bits (`f32_to_e2m1_stochastic`).
- **Speed, 393,216 rows (2026-11-25, `spc_bench ... second_bf16_heads_shared nvfp4` against `native`, back to
  back):** PRO 6000: update 51.24 ms against 51.87 ms (-1.2 %), inference of 16,384 rows 0.726 ms against 0.773 ms
  (-6 %); in a 2-rank training 54.5 ms against 55.3 ms per optimizer step. RTX 5090: update 57.2 ms against
  59.6 ms, inference 0.774 ms against 0.836 ms (plain FP8 runs at half rate on that card, so it gains more).
  The products are 1.2 to 1.4 times faster than the FP8 ones, not the 2 times of the instruction: by Nsight Compute
  the NVFP4 forward product spends 46 % of its time in the k steps (20 % at the tensor-core instructions
  themselves), 38 % in the epilogue and 15 % in the per-stage loading, with the tensor cores 45 % busy. And the
  update gets less than the products give: the heads' gradient sum writes a second copy (+0.27 ms on the PRO 6000),
  the weights are quantized at every step (+0.20 ms), four encoders write layer 0's codes (+0.5 ms), and the weight
  gradients are FP8 as before. PLAN.md (2026-11-25) has the steps, the profiles and what more would take.
- **A tensor that is not finite** has no NVFP4 codes (e2m1 has no NaN, and a NaN scale byte does not make the tensor
  cores' product NaN): its tensor shift is `SPC_NVFP4_SHIFT_NOT_FINITE`, and a product with such an operand multiplies
  its sums by NaN, which is what the NaN codes of an FP8 tensor give.
- **Needs** `fp8_kernels: native`, `fp8_emulation: all`, a shared network, and a hidden width and a concatenated
  encoder width that are multiples of 128 (the products' k steps are 64 values, two to a tile row of 64 bytes).
- **MFU** counts these products against the FP4 peak (`PolicyFlops::forward_fp4`, `TensorCorePrecision::fp4`).
- **How close to bf16** (production sizes, the golden batch of 512 rows; `the_nvfp4_trunk_stays_close_to_bf16`):
  logits cosine 0.961 (per-tensor FP8: 0.996), values 0.878 (0.986), whole gradient 0.918 (0.981): the noise of one
  mantissa bit in three layers.

## Things to know
- The parameter buffer holds all actor tensors, then all critic tensors, so the two gradient-clipping groups are
  contiguous ranges. Checkpoint files use state_dict order (both backbones, then both heads).
- The actor and the critic are processed one after the other in the update; their losses do not interact.
- A shared network (`PolicyDesign::shared_network`) is the exception to both. Its backbone is the actor's part of
  the buffer and the critic's range is its head alone; the critic's backbone offsets in `ParamLayout` are the
  actor's, so code that reads "the critic's encoders" reads the shared ones. `policy_forward_train` and
  `policy_backward` refuse it; the update calls `policy_forward_train_shared` (backbone once, both heads) and
  `policy_backward_shared` (both heads, the bf16 sum of their gradients, one pass through trunk and encoders).
  Its model file holds the backbone once (`actor_backbone.*`); PyTorch's state_dict of such a policy has it under
  both names (`critic_backbone.*` too).
- The ego and context encoders run through the fused slot-encoder kernels as one always-valid slot. The reference
  runs them as dense PyTorch layers: same math, slightly different (more exact) weight-gradient rounding. One
  piece is computed as in the reference: their second-layer weight gradient is a single cuBLAS product
  (`policy_backward`), because the fused path's sparse kernel for it costs ten times as much with one slot.
- Two streams (`gpu::device_fork` / `device_join`; with a stage profile the fork returns the main stream, so the
  stage times stay sequential): inference runs the critic's encoder kernels on the device's side stream while the
  main stream runs the actor's, and a shared network splits its six encoders across the two streams by their work;
  they write different columns. The update's native FP8 trunk runs each layer's weight gradient on the side stream
  beside the layer's input gradient (`trunk_backward_relu`): the weight gradient is one wave that leaves block slots
  free, both only read the layer's gradient codes, and the main stream joins at the end of the layer. Same kernels,
  same bits; everything else is on the main stream.
- Observation rows reach the encoders as IEEE half (the rollouts' f16 transport, `policy_forward_inference`) or as
  float32 (`policy_forward_inference_f32`, the self-play evaluation, which feeds float32 rows as the reference's
  evaluation does): each value is rounded to bf16 once either way, so both give the same bits for f16-representable
  values (`tests/gpu/test_slot_encoder.cpp`, `float32_rows_decode_each_value_to_bf16_once`).
- The encoders' inputs are decoded from the observation rows once per batch (`EncoderInputs`: inference before the
  two networks' encoders, training in `policy_prepare_chunk`, which reads the minibatch's rows through its row
  index), all encoders in one pass over the rows (`spc_slot_encoder_prepare_inputs`), in the forward kernel's order;
  the backward kernels gather their pairs from it (`SpcSlotInput` in `gpu/gpu_api.h`). `policy_forward_train` and
  `policy_backward` of both networks read those.
- Supported architecture family: see `config_validate` in `src/config/trainer_config.cpp`.

## Tests and goldens
- `tests/policy/test_policy_parity.cpp`: forward and backward against PyTorch. On the released checkpoint logits
  and values are bit-identical for all rows; gradients are bit-identical except the ego/context encoder weights.
  The second design's parts against PyTorch too: the ReLU trunk against the reference's own (bit-identical
  logits), RMSNorm against `torch.nn.RMSNorm` swapped into a reference policy. That is only possible with the
  reference's encoders as PyTorch modules, which are themselves a bf16 step away from its fused kernels in 6 to 8 %
  of the encoder outputs; the file comment has the measured distances and why the tolerances are what they are.
- `tests/policy/test_policy_init.cpp`, `tests/policy/test_row_independence.cpp` (both designs).
- Goldens (`tests/golden/policy/`): small networks' inputs with the outputs PyTorch computed for them, recorded by
  `tools/export_policy_goldens.py <mode>` (removed 2026-11-25; git history) from the reference checkout. Since
  2026-11-26 the tests write the outputs anew in the golden update mode (`tools/regenerate_goldens.sh`,
  `tests/golden/README.md`): `test_policy_parity` the forward outputs and one backward pass of every file,
  `test_ppo_update` after it `policy_small`'s loss, minibatch gradient and optimizer steps. Regenerated files pin this
  code's earlier results instead of PyTorch's. `small` is a random 64-wide policy of the reference design;
  `small_relu`, `small_design2`, `small_design2_bf16_heads` and `small_relu_bf16_heads(_unequal)` are the other
  designs, `small_relu_bf16_heads_shared` and `small_design2_bf16_heads_shared` the shared ones (in git, 0.9 to 1.9
  MB each). Gone: the production-size files (`full_*`, README.md section 2.2), and on 2026-11-26 `small_dense` and
  `small_rms`, which only measured the fused encoders against PyTorch's module encoders and `torch.nn.RMSNorm`
  (measured distances: `test_policy_parity.cpp`'s comment on the second design).
- The shared network is tested twice in `test_policy_parity.cpp` (`tests/policy/shared_network_twin.hpp`). Against
  its "twin", this trainer's two networks with the critic's backbone a copy of the actor's: logits, values and all
  head gradients bit for bit, the backbone's gradient the sum of the twin's two (within 0.8 % of a tensor's peak,
  cosine above 0.9999: the twin rounds each head's gradient on its own way down, the shared pass rounds their sum
  once). And against PyTorch (`policy_*_bf16_heads_shared` goldens: a reference policy with `critic_backbone =
  actor_backbone` and one backbone pass, as the reference's code had it; `share_the_backbone` in the export tool).
  With the reference's fused encoders nothing differs but the code: logits, values, encoder outputs and every head
  gradient are bit-identical, and so are the backbone's gradients up to the two known exceptions (the LayerNorm
  parameters' float32 sums at 1e-7, the ego/context first-layer weights at 0.6 % of the peak). That pins the one
  rounding point this design adds. With RMSNorm encoders the bounds are the second design's.
  `test_ppo_update` checks the minibatch gradient and the two clipping groups' norms against PyTorch's
  (`ppo/grad_group_norms`, from `PPOTrainer._clip_gradients`), `test_policy_init`, `test_checkpoint`,
  `test_trainer` and `test_multi_rank` the rest (layout and FLOPs, files, a run end to end, two ranks).
- The FP8 emulation has no PyTorch counterpart. `tests/gpu/test_fp8.cpp` checks the rounding kernel against a host
  reference bit for bit (every bf16 value of a format's range at one scale; sizes and ranges at random; the scale
  rule; special tensors) and that the encoder kernel stores e4m3 values and multiplies exactly those.
  `tests/policy/test_fp8_emulation.cpp` checks on the golden files of the shared second design (small and production
  sizes) and of the second design with two networks that the rounded tensors are FP8 values and the others are not
  (the trunk's output, the first-layer weights, the gradients without `all`, the gradient format), that weights are
  the host's rounding of the bf16 working copies, that the rollout's pass equals the training pass, that the modes
  differ where they should and `disabled` restores the plain pass, and that outputs and gradients stay near the bf16
  ones (logits cosine 0.996; the least gradient cosine over the backbone's tensors 0.92 at the production sizes).
- A shared network's two heads compute side by side (`shared_heads_side_by_side`: hidden width a multiple of 64,
  head widths multiples of 32; user, 2026-11-24: the changed bits are "just numerics"). The critic's first-layer
  weight rows and bias lie behind the actor's in one buffer, each row of the hidden values and of their gradients
  holds the actor's columns and then the critic's, and the kernels around them take a row stride
  (`spc_head_output_backward_bf16_strided`, `linear_forward_bf16_strided`):
  - **Forward:** both first layers are one cuBLASLt product, 1024 -> 256 + 256, which reads the trunk's output
    (805 MB at 393,216 rows) once instead of twice. Its plan refuses algorithms that add partial sums in bf16
    (`linear_forward_relu_bf16_f32_sums`): cuBLASLt's first choice for that shape is such an algorithm at 12,288 to
    49,152 rows on an RTX PRO 6000, which includes the rollout's batches of 16,384 (81 to 87 % of the outputs
    exactly rounded; job 7772). With the plan it is exactly rounded at every size tried, and at 16,384 and 393,216
    rows it gives the bits of the heads' own products. (cuBLASLt's first choice for a head's own 1024 -> 256 has
    the same weakness at 24,576 to 49,152 rows, where the two-network designs still use it: PyTorch's call.)
    The rollout's pass computes the same product, so the old and the new policy of the PPO ratio stay one function.
  - **Weight and bias gradients of the first layers:** one cuBLASLt product over both heads' gradient columns
    (rows 0 .. actor width - 1 of the result are the actor's). The float32 sums of the row groups can come out in
    another order than in a head's own product: 0.2 to 1.3 % of the values differ, each by rounding only
    (`test_dense`).
  - **Gradient of the trunk's output:** one kernel (`spc_bf16_linear_backward_input_masked_sum_strided`): each
    block computes its tile of the actor head's masked product (bf16 operands on the FP8 product kernel's tiles,
    `mma.m16n8k16`, the summed dimension in order), stores it, computes the critic's, and adds the two bf16 values
    with `spc_add_bf16`'s rounding, writing bf16 or, for a native FP8 trunk, the codes at the predicted scale. Its
    bits are those of the two cuBLASLt products and the sum it replaced (`test_dense`: cuBLASLt adds the k steps in
    order too, 0 of 85 million values differ on an RTX 5090), with or without the stride; the heads keep transposed
    bf16 copies of their first weights for it (`NetworkWeights::head_w1_transposed`).
  - Measured on an RTX PRO 6000 (job 7777, 393,216 rows, three alternating rounds): update step 52.53 -> 51.80 ms;
    forward head 1.43 -> 1.12 ms, first layers' weight gradients 1.54 -> 1.16 ms, the output layers' backward
    0.89 -> 0.73 ms (their strided rows), the input-gradient kernel 1.85 -> 1.90 ms; rollout inference of 16,384
    rows 0.770 -> 0.760 ms.
- The weight gradient of a bf16 head's output layer (12 or 1 columns) is not a matrix product: cuBLASLt's
  product with the bias gradient takes 23 ms of a 192 ms step for it, and `cublasGemmEx`, which PyTorch calls,
  adds partial sums in bf16 there (up to fifteen bf16 steps off on small entries). The kernel
  `spc_narrow_weight_gradient_bf16` adds the row products in float32 by a fixed tree and rounds once (exactly
  rounded in 3,072 of 3,072 values at 393,216 rows, `tests/gpu/test_dense.cpp`).
- That layer's whole backward pass is one kernel, `spc_head_output_backward_bf16`: one read of the head's hidden
  values (which also give its ReLU mask: no mask pass in the forward), the loss gradient's cast, the weight and
  bias gradients with the bits of `spc_narrow_weight_gradient_bf16` and the column sum, and the masked input
  gradient as float32 fused multiply-adds over the 12 or 1 outputs in order (identical to cuBLASLt's masked
  product in every value of `test_dense`'s shapes on an RTX 5090). It replaced five passes that took 3.2 ms of an
  update on an RTX PRO 6000 (job 7508: cast, weight sum, bias sum, the masked product, the mask).
- bf16 heads are tested twice in `test_policy_parity.cpp`: against PyTorch with `policy.fp32_heads=false` (the
  second design's tolerances; 36 to 41 % of the logits bit-identical, since both sides round them to bf16), and
  against this trainer's float32 heads on the same parameters and inputs, where everything in front of the head is
  bit-identical and the difference is the heads' rounding alone (logits within 0.8 % of the peak, every gradient
  tensor with a cosine above 0.999; a wrong mask in the head's backward pass fails all three cases).
