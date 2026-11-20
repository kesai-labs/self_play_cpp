# self_play_cpp: implementation plan and handover

Last updated: 2026-11-20 evening, weekend implementation run in progress. State: see section 10 (progress log) and the "Repository conventions" part of section 7.

If you are an agent taking over: read this whole file, then re-read section 11 (working rules) before running anything. Record progress and changed decisions in section 10.

Fact tags: **[measured]** = measured on the dev PC during planning. **[docs]** = taken from vendor documentation by a research agent (links in section 13). **[review]** = from a sub-agent's code review, not re-checked. **[unverified]** = assumption.

## 1. Goal

Port the OpenGigaFlow trainer (multi-agent self-play PPO for driving) from Python/PyTorch to C, C++ and CUDA, so that no Python runs at training time. Reproduce the same model (same architecture, hyperparameters and learning behaviour, within seed noise) while maximising SPS (agent steps per second) and MFU (model FLOP utilisation: the model's matmul FLOPs divided by what the GPU's tensor cores could do in the same wall time).

User priorities, in order: correct code > fast code > memory efficiency > few lines of code. Procedural style is preferred over object-oriented, without being dogmatic. The config system must need one declaration per parameter.

## 2. Decisions (user, 2026-11-20)

| Topic | Decision |
|---|---|
| Network backend | Confirmed: no LibTorch. Custom CUDA kernels plus cuBLAS with hand-written backward passes. Reasons below the table. |
| Containers | None (no Docker/Apptainer) unless they bring a massive benefit. Native installs. The user is admin on the cluster. |
| CUDA and driver | CUDA 13.0.x on driver branch 580 (long-term support). The user could update the cluster drivers but will not unless a newer CUDA brings a real gain; none is substantiated so far (section 6, "Newer CUDA"). |
| Compilers | Confirmed: CUDA sources with nvcc + GCC 15, everything else with GCC 16.2 and C++26 reflection for the config system. Fallback in section 6. |
| Toolchain location | `<repo>/toolchain/`, gitignored. |
| Scaling | Multi-GPU and multi-node are required. The user will give cluster access for testing later. |
| "Same model" | Equal within seed noise is enough. Bit-identical runs versus Python are not required. |
| Collection | Strict PPO order. No overlap of collection and update for now. |
| Logging | TensorBoard event files, uploaded to wandb. A small native wandb client is acceptable later (minimal feature set). |
| Checkpoints | Must be importable by PyTorch. Custom loading code on the Python side is acceptable. |
| PufferLib 5.0 | Read it for inspiration only. Do not use or copy it; we build our own code. |
| Simulator vectorisation | Later, not before Monday 2026-11-23: try C++26 `std::simd` and the GCC 16 auto-vectoriser with `-march=znver5` on the simulator, and keep them if they speed the simulator up (section 9). |
| Git | Development happens on `main`. The user makes all commits; agents never commit. |
| Code style | The code is read and edited only by agents: write it to be easy for an agent to work with, as long as that does not reduce SPS or MFU. The reference repo's `CLAUDE.md` standards are inspiration, not rules. |
| Sub-agent models | Never Sonnet or Haiku: correctness matters too much. Fable, or Opus 5.5 at the agent's discretion (it has a larger token allowance). |
| Usage limits | No usage credits. The user monitors usage, applies limit resets manually and prompts a stopped session to continue. |
| Cluster | Use only the nodes `rtx-01` and `rtx-06`, always through Slurm, and never more than 7 GPUs in total across all jobs and both nodes. Multi-node tests may use both nodes at once with fewer GPUs each (for example 3 + 4). For real-hardware and multi-GPU tests. Agents reach it with `ssh kesai-00 '<command>'`. The project gets its own new folder on the cluster: work only there and never delete data in any existing folder. |

**Why no LibTorch** (recorded so it is not re-argued):
- The expensive layers already have hand-written CUDA forward and backward kernels; LibTorch would only wrap them.
- LibTorch has no `torch.compile`, so the remaining layers would run slower than the Python reference until they were replaced by custom kernels too.
- LibTorch builds for CUDA 13.0 ended with 2.14.1, and its binaries are built with GCC 13, an ABI risk next to GCC 16 code **[docs]**.
- Accepted cost: every architecture change needs hand-written backward code, so the gradient parity tests against PyTorch in section 8 are mandatory.
- PyTorch import does not need LibTorch: checkpoints are written as safetensors with the state_dict key names (section 7).

## 3. Reference material

- **Reference trainer:** `/home/jaeger/ordnung/internal/PufferDrive`, package `opengigaflow/`, commit `c36636c5`. Read-only: never modify it. Run it with `cd /home/jaeger/ordnung/internal/PufferDrive && .venv/bin/python -m opengigaflow.rl train key=value ...` (the `opengigaflow` console script is not installed in `.venv`) **[measured]**. Its venv has Python 3.14, torch 2.12.0+cu130, cuBLAS 13.1.1.3, cudart 13.0.96, NCCL 2.29.7 **[measured]**.
- **ppo.cpp:** `/home/jaeger/ordnung/internal/ppo.cpp`, the user's earlier LibTorch PPO port. Inspiration only. Worth reading: `src/distributed.cpp` (MPI broadcasts the NCCL unique id, NCCL all-reduce on its own stream), `include/thread_affinity.h`, `include/rollout_buffer.h`. Problems found **[review]**: five edits per config parameter and visible drift; env reset seeds ignore the rank; it assumes one node (`local_rank == rank`); a per-minibatch `.item()` forces GPU syncs.
- **PufferLib 5.0:** github.com/PufferAI/PufferLib, default branch. Python-free CUDA-C trainer (`src/pufferl.cu`, `src/algo.cu`, `src/kernels.cu`); its linear layers call `cublasGemmEx` with `CUDA_R_16BF` **[docs]**. Not read yet.
- **Released checkpoints:** `PufferDrive/weights/opengigaflow_v_1_0_0_seed_{1000,2000,3000}/final_model.pt` plus `config.yaml` (30.5 MB each).
- **Maps:** `PufferDrive/opengigaflow/resources/carla_128_affine_aug/` (128 `.bin` maps, 108 MB) for training, `resources/carla/` (8 maps) for eval.

## 4. What the reference does

### 4.1 Simulator (already C)
- `opengigaflow/ocean/drive/`: `drive.h` (5,215 lines), `map_data.h`, `idm.h`, `pdm.h`, `constants.h`, `datatypes.h`, `rng.h`, `error.h`. Needs only libc, libm and POSIX. No Python headers.
- Entry points: `init`, `c_reset`, `c_step`, `c_close` on one `Drive*`; `load_map_binary`, `preload_map_cache`. There is no vectorised C API **[review]**.
- It must be compiled as exactly one translation unit (non-static definitions in headers, no include guards) **[review]**. `#include "drive.h"` alone compiles with gcc 15.2 as C (`-std=gnu11 -D_GNU_SOURCE -O3 -ffp-contract=off`, one warning under `-Wall -Wextra`) and as C++20 **[measured]**.
- Reference build flags: `-O3 -flto=auto -ffp-contract=off`. Keep `-ffp-contract=off`: bit-identical trajectories depend on it **[review]**.
- Thread safety **[review]**: `c_step`/`c_reset` on different `Drive` structs are safe (per-env RNG, read-only maps). `init` and `c_close` touch the global map cache and are not: serialise them or preload the cache first.
- Buffers per agent row: observations float32 `[rows, 824]`, actions float32 `[rows, 2]` in [-1, 1], rewards float32, terminals/truncations/masks uint8. Episode end sets truncations, zeroes masks; the next `c_step` resets and ignores that step's action **[review]**.

### 4.2 Logic that lives only in Python or binding code (must be ported)
All **[review]**; read the sources before porting.
- `ocean/drive/binding.c`: `my_init` (field setup, unit conversions, `timestep = -1`), `my_shared` (splits a worker's agents into sub-envs of 1–150 agents and samples maps with its own xoshiro RNG), `my_log`.
- `ocean/env_binding.h`: `vec_step`, `vec_reset`, `vec_log` (sums `Log` structs every step, divides by n, resets).
- `ocean/drive/drive.py`: string-to-enum mapping, derived values (`obs_slots_*_kept = int(n * (1 - dropout))`, pedestrian slot count, speed defaults), map list (sorted `*.bin`), reset reseeding, optional resampling.
- Seeding chain: `np.random.SeedSequence(seed).spawn(n)` then `generate_state(1)[0] & 0x7fffffff` per worker and per reset (`vector.py:18-21`); each worker draws from `np.random.default_rng` (PCG64) with `integers(0, 2**63)`. Port SeedSequence and PCG64 so the same top-level seed gives the same env streams as Python.
- `config_schema.py`: validation and cross-field rules.

### 4.3 Vectorisation (`opengigaflow/vector.py`)
- Per GPU rank: `vec.num_envs` worker processes (default 128, production 64), each owning 1,024 agents. Shared memory for observations/actions/rewards, pipes for commands.
- Workers are stepped in two half-batches so the GPU runs inference for one half while the other half simulates **[review: vector.py:529]**.
- Observations are converted to float16 in the worker; the shared buffer is page-locked with `cudaHostRegister`.
- Pinning: one hardware thread per worker, SMT siblings last, round-robin over L3 cache domains, one core kept free for the driver; each rank is bound to its GPU's NUMA node (`rl.py:1244-1290`).

### 4.4 Policy (`opengigaflow/ocean/torch.py`)
- Observation row, default config, 824 floats in this column order: ego 11; context 27 (18 reward coefficients + 9 goal values); partners 20 × 11; lanes 35 × 10; boundaries 30 × 6; traffic controls 4 × 8; valid counts 4 (lane, boundary, partner, traffic control).
- Traffic-control rows: the last two columns are type and state indices, expanded to one-hot (4 types, 5 states), giving 15 features.
- Actor and critic each have their own backbone with identical shape (no shared weights).
- Encoder: Linear(in→W) → LayerNorm(W, eps 1e-5) → ReLU → Linear(W→W). W: ego 128, partner 256, lane 256, boundary 256, traffic control 128, context 128.
- Slot encoders run per slot, then max over the valid slots (slots at or beyond the count are excluded; output is zero when the count is 0).
- Concatenation order: ego, lane, boundary, partner, traffic control, context = 1,152 features.
- Backbone: GELU → Linear(1152→1024) → GELU → Linear(1024→1024) → GELU → Linear(1024→1024) → GELU (exact erf GELU).
- Heads: Linear(1024→256) → ReLU → Linear(256→12) for the actor (last-layer init gain 0.01) and → 1 for the critic (gain 1).
- Init: orthogonal with gain sqrt(2), zero biases (`pytorch.py:14`).
- Precision: backbones under bfloat16 autocast (LayerNorm computes in fp32), heads in fp32 with TF32 off, rollout observations stored as float16.
- Actions: 12 classes = 4 longitudinal × 3 lateral jerk values (`constants.h:95-98`); class k = long_idx × 3 + lat_idx. The env receives the normalised pair from `action_table` (`torch.py:270-291`).
- 7.6M parameters. Matmul FLOPs per transition by the rule in `matmul_flops_per_transition`: about 37.65M forward, about 112M forward plus backward (planning agent's arithmetic).
- Fused kernels: `ocean/cuda_slot_encoder.py` holds NVRTC source strings for forward (template on width D, padded features, store flag), backward and the second-layer weight gradient, using inline PTX (`mma.sync ... bf16`, `ldmatrix`, `cp.async`). Glue and limits in `ocean/fused_slot_encoder.py` (widths 64/128/256, feature pad 16/32). Tests: `tests/unit_tests/test_fused_slot_encoder.py`.

### 4.5 PPO (`opengigaflow/rl.py`)
- Rollout (`evaluate`, 337-430): store obs, action, logprob, reward, done = terminal or truncation, value, mask per `[agent, step]`. Truncated-but-not-terminal agents get `reward += gamma * V(obs)`. Actions are sampled from the softmax of the logits (`pytorch.py:49-91`).
- Advantages (551-557 and `extensions/cuda/custom_gae.cu`): dones = terminal | not mask. Per row, for t from horizon-2 down to 0: `delta = r[t+1] + gamma * v[t+1] * (1 - done[t+1]) - v[t]`; `last = delta + gamma * lambda * last * (1 - done[t+1])`; `adv[t] = last`. The last slot stays 0. Masked rows get advantage 0. returns = adv + values.
- Advantage filter (579-616): threshold mode keeps `|adv| >= 0.01 * ema_max`, where `ema_max` is the batch max at epoch 0 and `0.25 * max + 0.75 * ema_max` afterwards. Production uses fixed mode: keep the top `3 × minibatch_size` transitions by `|adv|`. With several ranks, all trim to the global minimum kept count.
- Update (631-693): 3 epochs; fresh random permutation per epoch; minibatches of `min(minibatch_size, max_minibatch_size)` with gradient accumulation when the first exceeds the second; partial trailing minibatches are dropped. Per minibatch: normalise advantages with the minibatch mean and unbiased std (all-reduced across ranks), clipped policy loss (0.2), value loss `0.5 * MSE` (no clipping), entropy; `loss = pg + 0.5 * v - 0.01 * entropy`.
- Optimiser: clip actor and critic gradient norms separately at 0.5, then AdamW (lr 5e-4, betas 0.9/0.999, eps 1e-8, weight decay 0.01 on every parameter).
- Schedule: cosine annealing to 0 over `total_timesteps // batch_size` epochs, one step per epoch.
- Defaults: gamma 0.999, lambda 0.95, horizon 128 (production 64), minibatch 393,216, total 1e12 steps. Full list with comments: `opengigaflow/config/opengigaflow.yaml`.
- Checkpoints (761-811): policy state_dict every 50 epochs plus `trainer_state.pt` (optimiser, scheduler, step counters, `ema_max`, RNG state); `config.yaml` in the run dir.
- Metrics: `SPS`, `MFU`, `MFU_train`, `MFU_rollout` (695-706), `losses/*`, `environment/*`, `learning_rate`. Tensor-core peak measurement: `opengigaflow/tensor_core_peak.py`.

### 4.6 Multi-GPU semantics in the reference (torchrun + DDP, one process per GPU)
- Per-rank seeds: `derive_rank_seeds` (`rl.py:1214-1220`).
- `total_timesteps` is divided by the world size; gradients are averaged across ranks at every backward; advantage statistics and kept counts are all-reduced; rank 0 logs and checkpoints.

## 5. Baseline on the dev PC [measured]

Command (8 epochs, about 90 s including `torch.compile` warm-up):
`systemd-run --user --scope -p MemoryMax=30G -p MemorySwapMax=0 .venv/bin/python -m opengigaflow.rl train vec.num_envs=16 train.minibatch_size=65536 train.max_minibatch_size=65536 train.stop_after_epochs=8 train.data_dir=<dir outside the repo> run_name=<name>`

| Quantity | Value |
|---|---|
| Steady-state speed | about 0.5M SPS (445k–520k) |
| PPO update | 62% of wall time (forward 22%, backward and optimiser 38%) |
| Rollout | 37% (policy forward 19%, waiting for the simulator 13%, copies 4%) |
| Tensor-core peak, RTX 5090 | 247.6 TFLOP/s (reference tool); 246.9 with the same kernel compiled offline |
| MFU estimate | about 65% in the update, 20% in rollout, 48% overall (planning agent's arithmetic) |

The default 393,216 minibatch does not fit in 32 GB (about 34 GB of stored slot-encoder activations, planning agent's arithmetic). The GPU is the limit on this PC, so the C++ version must first match this speed.

### Production reference numbers [measured: wandb project `nightly-multi-long`, read 2026-11-20]
Runs `k_scaled_0083` to `k_scaled_0086` on 8 × RTX PRO 6000 Blackwell. Query them with the wandb Python API from the reference venv.

| Quantity | Value |
|---|---|
| SPS (8 GPUs) | 9.1M to 11.5M |
| Tensor-core peak per GPU | about 466 TFLOP/s (the RTX 5090 measures 247) |
| `MFU` | 30% to 32% |
| `MFU_train` | 39% to 40% |
| `MFU_rollout` | 22% to 23% |

These logged values are the numbers to beat on the target. The dev-PC estimate above is higher mainly because the 5090's measured peak is about half the PRO 6000's, so do not transfer utilisation percentages between the two cards.

## 6. Toolchain

### Machines
- **Dev PC [measured]:** Ubuntu 26.04.1, kernel 7.0, glibc 2.43, Ryzen 9 9950X (16 cores, 32 threads), 59 GB RAM, one RTX 5090 (32 GB, compute capability 12.0), driver 595.99.02. System gcc/g++ 15.2.0. The `gcc-16` package is a March 2026 pre-release snapshot: do not use it. cmake and ninja are not installed system-wide (they are in `toolchain/`). `/usr/local/cuda-13.1` holds Ubuntu's CUDA 13.1 compiler only (nvcc, cudart, no cuBLAS headers); `/usr/local/cuda` points at it via alternatives, so never rely on that symlink. Nsight Compute is at `/usr/local/cuda-13.4/bin/ncu`. `uv` is available.
- **Target [docs + reference README]:** 8 × RTX PRO 6000 Blackwell (96 GB, same compute capability 12.0), 2 × EPYC 9755, driver branch 580 (long-term support until June 2028; newest 580.196.07).
- **Cluster [measured 2026-11-20 on `rtx-01` and the login node]:** login node `kesai-00`; Slurm 25.11.2 with partitions `dev` (default), `low`, `high` over `rtx-[00-07]`; the `dev` partition requeues preempted jobs. `rtx-01` and `rtx-06` each expose 7 × RTX PRO 6000 Blackwell Server Edition (97,887 MiB), driver 580.178.04, 2 × EPYC 9755 (512 threads, 2 NUMA nodes), about 1 TB RAM. Login and compute nodes run Ubuntu 26.04.1 with glibc 2.43 and gcc/g++ 15.2.0, the same as the dev PC, so `tools/setup_toolchain.sh` applies unchanged. cmake, ninja and apptainer exist; nvcc is not on the PATH; **no MPI is installed**; NCCL is installed system-wide (`/usr/include/nccl.h`, `/usr/lib/x86_64-linux-gnu/libnccl.so`). `/tmp` is a RAM-backed tmpfs there too. Home is `/cephfs/home/bjaeger` on CephFS (38 TB free); shared datasets are under `/cephfs/data`. The reference checkout is `/cephfs/home/bjaeger/PufferDrive`, and production training jobs run from it: never touch it. NCCL network settings the reference uses on this cluster (RoCE on `mlx5_0`, GID index 3, `NCCL_P2P_LEVEL=SYS`, tree algorithm across nodes) are in `PufferDrive/scripts/kesai/cluster_env.sh`.

### Versions
- **CUDA 13.0.2** by default (same CUDA libraries as the reference PyTorch build; needs driver ≥ 580.95.05). 13.0.3 is the newest 13.0.x and needs ≥ 580.126.20 **[docs]**. CUDA 13.1 and newer need a 590+ driver for full support.
- nvcc 13.0 accepts GCC 6–15 as host compiler and C++ up to C++20 **[docs]**. The installed nvcc 13.1 rejects `-std=c++23` and GCC above 15 **[measured]**.
- **GCC 16.2** (released 2026-08-07) for host C++: `-std=c++26 -freflection`, header `<meta>`; reflection is marked experimental **[docs]**. GCC 16's C++20 library components are not ABI-compatible with older releases **[docs]**.

### Compiler roles
| Sources | Compiler | Flags |
|---|---|---|
| `.cu` | nvcc 13.0 with `-ccbin g++-15` | `-std=c++20 -arch=sm_120` (nvcc defaults to sm_75) |
| `.cpp` | g++ 16.2 | `-std=c++26 -freflection` |
| simulator `sim.c` | system gcc 15.2 | `-O3 -ffp-contract=off`, as the reference builds it |

**Boundary rule:** `.cu` files expose only C-style interfaces (`extern "C"` functions, plain structs, raw pointers, fixed-width integers) and use almost no libstdc++. No standard-library type crosses between GCC 15 and GCC 16 objects. Link with g++ 16 and `-static-libstdc++ -static-libgcc` (or an rpath) so the binary runs where GCC 16 is not installed.

**Fallback if reflection misbehaves:** an X-macro field table (one line per parameter generates field, parser and printer). This was compiled and run on GCC 15.2 during planning. Keep the config module behind a small interface so the swap stays local.

### Installing (no root, no containers)
Everything lives under `<repo>/toolchain/` (listed in `.gitignore`), so autonomous sessions stay inside the working directory. One script installs it with pinned versions and checksums and needs no root:

- `tools/setup_toolchain.sh all` installs CMake 4.5.1, Ninja 1.13.2, CUDA 13.0.2 (nvcc 13.0.88) and GCC 16.2.0. Single steps: `cmake`, `ninja`, `cuda`, `gcc`. Steps already done are skipped.
- `tools/setup_toolchain.sh check` builds and runs the programs in `tools/toolchain_checks/`: the tensor-core probe (nvcc), a reflection test (GCC 16) and a GCC 15 + GCC 16 mixed link test.
- The GCC bootstrap needs a memory cap on the dev PC: `systemd-run --user --scope -p MemoryMax=26G -p MemorySwapMax=0 nice -n 10 tools/setup_toolchain.sh gcc`.
- Resulting paths: `toolchain/cuda-13.0.2`, `toolchain/gcc-16.2.0`, `toolchain/cmake-4.5.1/bin`, `toolchain/ninja-1.13.2`. The system `g++-15` stays the host compiler for nvcc.

What the script works around on Ubuntu 26.04 **[measured]**:
- The CUDA runfile's installer binary needs `libxml2.so.2`, which Ubuntu 26.04 no longer ships. The script only unpacks the payload (makeself `--noexec --target`) and overlays the needed component directories, as the installer's manifest describes.
- Without a TTY the runfile header tries to open a terminal window; `--nox11` prevents that.
- `/tmp` is RAM-backed (see pitfalls), so the script unpacks in `toolchain/tmp/`.
- NVIDIA's apt repo for Ubuntu 26.04 only carries CUDA 13.3–13.5, hence the runfile.

Later, for multi-GPU: OpenMPI is installed system-wide on the dev PC (`mpicc`, `mpicxx`); NCCL 2.29.7 (header and library) sits in the reference venv under `site-packages/nvidia/nccl`; 2.28.9 is the newest NCCL built for CUDA 13.0 **[docs]**. Use whatever MPI the cluster has.

### Known pitfalls
- **glibc ≥ 2.42 and CUDA 13.0 [measured]:** `crt/math_functions.h` in CUDA 13.0 declares `rsqrt`/`rsqrtf` without an exception specifier. On glibc 2.43 nvcc 13.0.2 fails with "exception specification is incompatible with that of previous function rsqrt". `tools/patches/cuda-13.0.2/0001-rsqrt-noexcept-for-glibc-2.42.patch` adds the guard NVIDIA ships from 13.2 on (taken from Ubuntu's fixed 13.1 header); the setup script applies it. With the patch, nvcc 13.0.2 + g++ 15.2 builds the tensor-core probe, which measured 243 TFLOP/s while the GCC build was loading the CPU.
- **`/tmp` is a 29.6 GB tmpfs [measured]:** it is RAM. Never unpack or build large things there; the session scratchpad lives there too, so keep it small.
- **VRAM:** 32 GB here versus 96 GB on the target. Use small minibatches with accumulation locally.
- **One GPU here:** multi-GPU code cannot be validated on the dev PC.

### Newer CUDA (not planned)
What CUDA 13.3 to 13.5 on a newer driver branch would bring **[docs]**:
- nvcc accepts C++23 (from 13.3) and GCC 16 as host compiler (from 13.4), so one compiler could build everything. Reflection would still stay out of `.cu` files.
- apt packages exist for Ubuntu 26.04, and the `rsqrt` conflict is fixed.
- Driver branch 620 is long-term support until September 2029 (580: June 2028).
- PyTorch 2.15 no longer ships CUDA 13.0 builds, which matters for the Python eval stack, not for this trainer.

No training-speed gain is substantiated. Before anyone asks the user to update the cluster, measure it: the dev PC's 595 driver runs CUDA 13.2 natively, so build the same trainer against 13.0 and against a 13.1 or 13.2 toolkit and compare kernel and cuBLAS throughput.

## 7. Design

- **Process model:** one process per GPU ("rank"), started by `mpirun`/`srun`, which also covers multiple nodes. Inside a rank: one driver thread owning the CUDA context, plus `vec.num_envs` simulator worker threads that replace the Python worker processes, pinned as in `vector.py`. Start with the same partition as Python (one worker = 1,024 agents, same seeds) so trajectories can be compared one to one.
- **`comm` module:** init, all-reduce of GPU float buffers, scalar all-reduce (sum/min), broadcast, log gather. Two implementations: single-rank no-ops, and NCCL plus MPI with one rank per GPU. MPI is used through its C API only, for rank bootstrap, broadcasting the NCCL unique id and small host-side reductions, as in ppo.cpp's `src/distributed.cpp`; GPU buffers go through NCCL. The MPI is Ubuntu 26.04's OpenMPI 5.0.10 (`openmpi-bin`, `libopenmpi-dev`): installed on the dev PC, and the user offered on 2026-11-20 to install it on the cluster, where Slurm provides the `pmix` plugin (`srun --mpi=pmix`). It is installed there (login node, `rtx-01`, `rtx-06`) and works **[measured 2026-11-20, after the user's cluster-side fix]**: `srun -p dev -N 2 -w rtx-01,rtx-06 -n 4 --ntasks-per-node=2 --mpi=pmix ./mpi_hello` passes with no extra environment. Always pass `--mpi=pmix`: the cluster sets no `MpiDefault`, and a plain `srun` starts every task as its own one-rank MPI world. If MPI ever fails again the way it did before the fix (`PMIX_ERR_FILE_OPEN_FAILURE` in `gds_shmem2.c` inside `MPI_Init`, or a two-node job hanging), these job variables worked around it: `PMIX_MCA_gds=hash`, `OMPI_MCA_pml=ob1`, `OMPI_MCA_btl=self,sm,tcp`, `OMPI_MCA_btl_tcp_if_include=192.168.20.0/24`. Mirror the reference's DDP semantics from 4.6.
- **GPU side:** all buffers allocated once at startup from a computed budget; print the budget and abort before training if it does not fit. Linear layers outside the fused kernels use `cublasGemmEx` (bf16) and `cublasSgemm` (fp32 heads). Every kernel has a plain C++ CPU reference used by tests.
- **Determinism:** counter-based RNG (Philox) for action sampling and permutations, keyed by seed, rank, epoch, step and row, so results do not depend on thread timing. Fixed reduction orders.
- **Config:** plain structs per section (`vec`, `env`, `policy`, `train`) with defaults; parsing, printing and saving generated by reflection. Same `section.key=value` override syntax as today. Reads the two-level YAML of the reference. Unknown keys are errors. A test asserts the defaults equal `opengigaflow/config/opengigaflow.yaml`.
- **Checkpoints:** safetensors with the PyTorch state_dict key names (for example `actor_backbone.lane_encoder.0.weight`), so Python loads them with `load_state_dict(safetensors.torch.load_file(path))`. Trainer state (AdamW moments, counters, RNG) in a second file. `tools/convert_checkpoint.py` converts `.pt` ↔ safetensors. Writing `.pt` directly from C++ is a later option.
- **Logging:** own minimal TensorBoard scalar writer plus a JSONL file, metric names as in 4.5; upload with `wandb sync` **[unverified that it handles our event files; test it]**. Terminal dashboard with `std::print`.
- **Repository conventions (in force since 2026-11-20):**
  - One directory per module, each with its own `CMakeLists.txt`: `sim/` (C simulator), `src/{base,config,env,io,gpu,policy,ppo,comm,app}/`, tests in the matching `tests/<module>/`, golden files in `tests/golden/<module>/` (small, in git) and `tests/golden_large/` (gitignored, regenerated on demand). The top-level `CMakeLists.txt` adds every directory of `SPC_MODULE_DIRS` that has a `CMakeLists.txt`; CUDA-only modules start with `if(NOT SPC_ENABLE_CUDA) return() endif()`.
  - Targets are declared only through `cmake/spc_targets.cmake`: `spc_add_library`, `spc_add_executable`, `spc_add_test(<name> SOURCES ... LIBS ... LABELS cpu|gpu|parity|slow)`. Everything links with g++ 16 (`LINKER_LANGUAGE CXX`); `CMAKE_CUDA_RUNTIME_LIBRARY` is `None`, so targets name the CUDA libraries they need (`CUDA::cudart_static`, `CUDA::cublas`).
  - Build and test: `export PATH=$PWD/toolchain/cmake-4.5.1/bin:$PATH; cmake --preset release; cmake --build --preset release -j 12; ctest --preset release`. Presets: `release` (RelWithDebInfo, `-O3 -g -DNDEBUG`), `debug`, `asan` (ASan + UBSan, CPU modules only), `tsan` (CPU modules only). Build trees are in `build/<preset>/` (gitignored).
  - Host C++ flags: `-std=c++26 -freflection -Wall -Wextra -Wpedantic -Werror -ffp-contract=off -march=x86-64-v4` (both machines are Zen 5 with AVX-512). CUDA: `-std=c++20`, `sm_120`, `-Werror=all-warnings`. The simulator translation unit keeps the reference's flags.
  - Tests use the in-repo harness `tests/harness/test_harness.hpp` (`TEST_CASE`, `CHECK`, `CHECK_EQ`, `CHECK_NEAR`, `CHECK_ARRAY_EQ`, `CHECK_ARRAY_NEAR`, `CHECK_ARRAY_BF16_ULP`, `REQUIRE`). Fail-fast checks in production code: `SPC_CHECK` / `SPC_DCHECK` / `spc::fatal` from `src/base/check.hpp`.
  - Every module has a short `README.md` (files, reference mapping, invariants, how to regenerate goldens).
  - The env section of the config is the C/C++-shared struct `SimEnvConfig` in `sim/sim_env_config.h` (one declaration per parameter, defaults through `SIM_DEFAULT(...)`, YAML floats as `double`, string options as C enums whose option text is the enumerator name minus the common prefix, lower-cased).
- **Proposed layout (superseded by the conventions above where they differ):** `sim/` (verbatim simulator sources + `sim.c`), `src/` (`config`, `env_pool`, `numpy_rng`, `gpu`, `kernels/*.cu`, `kernels_ref.cpp`, `policy`, `rollout`, `ppo`, `comm`, `checkpoint`, `logging`, `main`), `tests/`, `tools/` (Python golden exporters and converter; never used at training time), `toolchain/` (gitignored).

## 8. Verification

Tolerances are initial proposals; tighten or justify changes in section 10.
1. **Simulator:** the 16 reference C tests (`PufferDrive/tests/drive/*.c`, fixture in `tests/drive/include/drive_fixture.h`) pass against our build. Bitwise equality of observation, reward, terminal, truncation and mask streams versus Python for fixed seeds and scripted actions, across at least two episode resets.
2. **Seed chain:** SeedSequence/PCG64 port equals numpy exactly on test vectors.
3. **Fused encoder:** forward equals the Python fused kernels bitwise (same source); inference path equals training-path forward bitwise, as the reference test checks.
4. **Full forward:** logits and values on a released checkpoint versus PyTorch, with the tolerances the reference test uses for bf16 paths and rtol 1e-5 for the fp32 heads.
5. **Gradients:** versus PyTorch autograd goldens (loss and every parameter gradient), plus finite differences on an fp64 CPU reference.
6. **Optimiser:** parameters after 10 AdamW steps with clipping and cosine schedule versus PyTorch (rtol 1e-6).
7. **GAE and filter:** exact versus the reference kernel; same kept set as the reference on goldens.
8. **Closed loop:** self-play eval of a released checkpoint gives the same metrics as the Python eval within noise.
9. **Training curves:** C++ versus Python at the section 5 config, at least two seeds each; equal within seed noise.

### Unit tests (required, user decision 2026-11-20)

Every module gets unit tests, written in the same change as the code they cover. The parity checks above sit on top of them; they do not replace them.

- **Where and how:** `tests/`, one test file per source file, run through CTest with one command for the whole suite. Labels: `cpu` (no GPU needed), `gpu`, `parity` (needs golden files), `slow`. The `cpu` tests also run under the ASan+UBSan and TSan presets.
- **Harness:** a small in-repo header (registration, checks that print file, line and both values, array comparators with absolute, relative and bf16-ulp tolerances, a name filter). No third-party framework: it must stay warning-free under GCC 16 with C++26.
- **What a unit test covers:** every kernel against its plain C++ CPU reference on small hand-checkable inputs and on random inputs, including edge cases (zero valid slots, full slots, single row, sizes that do not fill a tile); config parsing, validation and derived values; the seed chain; rollout bookkeeping; GAE; the advantage filter; the optimiser step; checkpoint round trips; the log writers.
- **Golden files** for parity tests come from Python scripts in `tools/` run with the reference venv. Keep them small (tens of rows) so they can live in the repo; anything large is regenerated on demand into a gitignored directory.
- **Done means:** a change is not finished until the whole suite passes, and a failing test is reported with its output.

Reference tests and what happens to each:

| Reference tests | Use |
|---|---|
| `tests/drive/*.c` (16 C tests of the simulator, fixture in `tests/drive/include/drive_fixture.h`) | Reuse unchanged: compile them against our simulator build and run them in CTest. They are built `-O0 -g -std=c99` in the reference and read maps by relative path. |
| `test_fused_slot_encoder.py`, `test_drive_backbone.py` | Port: fused kernels versus the dense reference, inference path equals training path, masking of padded slots, shape limits. |
| `test_ppo_accumulation.py` | Port: gradient accumulation equals one large batch; the fixed-count filter keeps the top advantages. |
| `test_model_flop_utilization.py` | Port: FLOP counting per layer and slot, MFU windows. |
| `test_action_selection.py` | Port: sample, mode and mean action selection. |
| `test_rank_seeding.py` | Port: per-rank seeds are distinct and deterministic. |
| `test_vector_driver.py`, `test_cache_domain_maps.py`, `test_training_transfers.py` | Port what applies to threads: pinning plan, cache-domain shares, float16 observations, reset behaviour, a dead worker raises instead of hanging. |
| `test_config_schema.py`, `test_drive_config.py`, `test_single_agent_yaml.py` | Port: validation rules, derived values, and that the shipped YAML configs load. |
| `test_environment_metric_weighting.py`, `test_stagger_first_episode.py`, `test_map_load_failure.py` | Port: metric aggregation weights, first-episode staggering, fail-fast on bad maps. |
| Simulator behaviour tests that go through the Python binding (`test_scripted_pedestrians.py`, `test_light_timing.py`, `test_traffic_light_yellow_remaining.py`, `test_pdm_controller.py`, `test_route_goal_window_sliding.py`, `test_waypoint_burn_through.py`, `test_obs_lane_width_clip.py`, `test_global_agent_state.py`, `test_replay_ghost.py`) | Not ported at first: the simulator sources are identical and check 1 compares its streams bitwise with Python. Port one when it would cover a path the trace does not reach. |
| `tests/smoke_tests/` (golden rollout, short training run) | Replace with our trace parity test and a short C++ training smoke test. |
| Co-simulation, CARLA, nuPlan, AlpaSim, replay rendering, wandb report and cluster-script tests | Out of scope: that tooling stays in Python. |

Read each reference test before porting it; this table was made from the file names and test names only **[unverified]**.

## 9. Milestones

Each milestone is done only when its checks pass and section 10 says so.
- **M0 Toolchain and skeleton.** Install per section 6. CMake presets: release, debug, ASan+UBSan, TSan. First binaries: tensor-core peak probe built with nvcc 13.0 (expect about 247 TFLOP/s on the 5090), a reflection smoke test on GCC 16.2, a link test mixing a `.cu` object and a GCC 16 object. Read PufferLib 5.0's trainer for ideas.
- **M1 Simulator harness.** `sim.c`, `env_pool` (ports 4.2), seed chain, worker threads with pinning, stats aggregation. Checks 1 and 2, plus a TSan run.
- **M2 Inference path.** Parameter layout, checkpoint loading, fused encoder forward, remaining forward kernels, action sampling. Checks 3, 4 and 8.
- **M3 Training math.** Backward kernels, PPO loss, AdamW, clipping, GAE, advantage filter. Checks 5, 6 and 7.
- **M4 Single-GPU trainer.** Rollout buffer, epoch loop, schedule, checkpoints and resume, logging, MFU accounting. Check 9; SPS at least equal to the section 5 baseline.
- **M5 Performance (strict PPO order).** float16 written directly by the simulator threads, pipelining depth, fused backbone and head kernels, CUDA graphs. Re-run check 9 after each change.
- **M6 Multi-GPU and multi-node.** MPI + NCCL `comm`, per-rank seeding and NUMA binding. Needs cluster access.
- **Later:** direct `.pt` writer, native wandb client, C++ eval harness for the benchmarks.
- **Later, not before Monday 2026-11-23 (user request): simulator vectorisation with GCC 16.** Try GCC 16's new vectorisation support on the simulator's hot loops and keep it only if it measurably speeds the simulator up. Candidates: C++26 `std::simd` (experimental in GCC 16 **[docs]**) and the GCC 16 auto-vectoriser with `-march=znver5` (both machines are Zen 5: Ryzen 9 9950X here, EPYC 9755 on the cluster; the reference build sets no `-march`; check the flag on the cluster with `gcc -march=native -Q --help=target`). Preconditions: the bitwise simulator parity test from M1 exists, and a profile shows which loops matter. Any change that breaks bit-identical trajectories versus the reference needs the user's explicit approval. The user confirmed both candidates on 2026-11-20.
- **Later: CUDA version comparison**, as described in section 6 under "Newer CUDA".

## 10. Progress log

- 2026-11-20: planning done. Probes passed on the dev PC: offline-compiled bf16 `mma.sync` kernel (nvcc 13.1 + g++ 15.2); simulator as one C translation unit; C++23 library features on GCC 15.2 (`std::print`, `std::expected`, `std::flat_map`, `std::generator`; no `<mdspan>`). Nothing installed, nothing implemented.
- 2026-11-20, later: the user confirmed no LibTorch, the GCC 15 + GCC 16.2 split, `toolchain/` (gitignored), no containers, multi-GPU and multi-node, strict PPO order, and that agents never commit. Production MFU values were read from wandb (section 5).
- 2026-11-20, 18:50: **toolchain installed and checked** (first part of M0). `tools/setup_toolchain.sh` installed CMake 4.5.1, Ninja 1.13.2, CUDA 13.0.2 (nvcc 13.0.88, with the `rsqrt` patch) and GCC 16.2.0 into `toolchain/`; the GCC bootstrap took 17 minutes at 16 jobs under a 26 GB cap. `tools/setup_toolchain.sh check` passes: tensor-core probe 239 to 243 TFLOP/s with nvcc 13.0.2 + g++ 15.2; C++26 reflection works on g++ 16.2 (`__cpp_impl_reflection` 202603) with the idiom `template for (constexpr std::meta::info member : std::define_static_array(std::meta::nonstatic_data_members_of(^^T, std::meta::access_context::unchecked())))`, `std::meta::identifier_of(member)` and `object.[:member:]`; a GCC 15 `.cu` object links and runs with a GCC 16 object (`-static-libstdc++ -static-libgcc`, `-lcudart_static -ldl -lrt -pthread`). Still open in M0: CMake presets and project skeleton, the unit-test harness, reading PufferLib 5.0.
- 2026-11-20, 19:40: **cluster access works** via `ssh kesai-00 '<command>'`. Read-only facts collected (section 6, "Machines"); one 2-minute, 1-GPU probe job ran on `rtx-01`. Nothing was created or changed on the cluster. User rules added: Slurm only, at most 7 GPUs in total, own new project folder, never delete data in existing folders.
- 2026-11-20, 20:00: the user approved cluster writes within the scope in section 11 and installed OpenMPI 5.0.10. Created `/cephfs/home/bjaeger/self_play_cpp/tmp/mpi_check/` with `mpi_hello.c`. The MPI check passes on the dev PC (4 ranks). On the cluster, job 6622 (4 ranks over `rtx-01` and `rtx-06`, no GPUs) failed in `MPI_Init` with the PMIx `gds_shmem2` error; the rerun with `PMIX_MCA_gds=hash` (job 6623) got past that error but hung until its 2-minute limit. Job 6627 (one node, 2 ranks, hash store) passed; job 6628 (two nodes, 4 ranks, hash store plus TCP restricted to the cluster network) passed. After the user fixed MPI on the cluster, job 6631 (two nodes, 4 ranks, `--mpi=pmix`, no workaround variables) passed; job 6632 (same without `--mpi=pmix`) started four one-rank worlds, as expected with no `MpiDefault`. Slurm job ids submitted by this project so far: 6622, 6623, 6627, 6628, 6631, 6632, all finished.
- 2026-11-20, evening: the user confirmed `std::simd` plus `-march=znver5` as the vectorisation candidates (cluster CPUs: EPYC 9755), set the code-style rule (agent-friendly, reference standards as inspiration only), banned Sonnet and Haiku for sub-agents, and ruled out usage credits.
- 2026-11-20, 19:25 to 19:45 (weekend run, go-ahead given by the user: deadline Monday 2026-11-23 13:00 CET; the task is correct and fast code that does the same as the reference up to numerics and seeds, a full training reproduction is not required). **M0 skeleton done:** `CMakeLists.txt`, `CMakePresets.json` (release, debug, asan, tsan), `cmake/spc_targets.cmake`, the test harness in `tests/harness/`, `src/base/check.hpp`, a mixed GCC 15 / GCC 16 link test inside the real build (`tests/toolchain/`). All four presets configure, build and pass. Two findings: CMake enables C++ module scanning for C++26 (switched off with `CMAKE_CXX_SCAN_FOR_MODULES OFF`), and CMake's default CUDA runtime linking adds `-lcudadevrt -lcudart_static` without a library path when g++ links (fixed with `CMAKE_CUDA_RUNTIME_LIBRARY None`).
- 2026-11-20, 19:50: two Opus 5.5 sub-agents started in the background. (1) Simulator harness, M1: owns `sim/`, `src/env/`, `tests/sim/`, `tests/env/`, `tests/golden/sim/`, new files in `tools/`; acceptance = bitwise trace parity with the Python vector env. (2) File I/O: owns `src/io/`, `tests/io/`, `tests/golden/io/`: JSON, safetensors reader/writer, TensorBoard event writer, JSONL, `tools/convert_checkpoint.py`. The main session does the config system and then the GPU side (M2, M3). If a session resumes and these directories are half-finished, read their `README.md` first.
- 2026-11-20, 19:50 to 20:25 (clock times in the entries above this one were estimated, not read; from here on they are read from `date`). **Config system done** (`src/config/`: `reflect.hpp`, `yaml_subset.*`, `trainer_config.*`; tests in `tests/config/`): one declaration per parameter with constraints as C++26 annotations (`[[=cfg::positive]] int num_envs = 128;`, GCC 16.2 supports `annotations_of_with_type`), `section.key=value` overrides, a reader for the reference's YAML subset, validation ported from `config_schema.py` plus a list of settings this trainer rejects as not implemented. The test asserts that the defaults and their order equal the reference YAML for every key (113 env keys from `sim/sim_env_config.h`, plus vec, policy, train and the top level). Our own settings live in a `runtime` section. C enum option text is the enumerator name minus the type name in upper snake case (the sub-agent found that a common-prefix rule breaks on `CONTROL_VEHICLES` / `CONTROL_SDC_ONLY`).
- 2026-11-20, same session. **File I/O sub-agent finished** (`src/io/`: JSON, safetensors reader and writer, TensorBoard event writer, JSONL, CRC32C, atomic file writes; `tools/convert_checkpoint.py`, `tools/check_io_with_python.py`, `tools/verify_checkpoint_roundtrip.sh`). Its 8 tests pass on release, asan and tsan. The released checkpoint round-trips bit-identically `.pt` -> safetensors -> C++ reader -> C++ writer -> `.pt`; TensorBoard's own reader accepts our event files. Not verified: the official `safetensors` Python loader (not installed in the reference venv) and `wandb sync`.
- 2026-11-20, same session. **GPU forward and backward done and verified against PyTorch** (M2 core, M3 backward): `src/gpu/` (`gpu_api.h` C interface, `device.*`, `kernels/slot_encoder.cu` = the reference's three fused NVRTC kernels ported to offline nvcc with f16 observation input, row gather, one-hot expansion and valid counts read in the kernel; `kernels/dense.cu`; CPU reference in `reference/`), `src/policy/` (`policy.*` parameter layout, inference forward, training forward and backward with cuBLAS bf16 for the trunk and float32 for the heads; `policy_io.*`). Goldens come from `tools/export_policy_goldens.py small|full` (run with the reference venv; `small` is in git, `full` goes to the gitignored `tests/golden_large/`). Results on the released checkpoint, 512 rows: **logits and values bit-identical to PyTorch; trunk, head and slot-encoder gradients bit-identical**, float32 sums equal to 5e-7. Only the ego and context encoder weight gradients differ (60 % of elements identical, the rest one bfloat16 step): the reference runs these two as dense layers and cuBLAS's bf16 product is not exactly rounded for that shape, this trainer runs them through the fused kernels as one always-valid slot (see "Decided without the user").
- Finding worth knowing: cuBLAS `GemmEx` with bf16 output is not exactly rounded for every shape (measured against float64: m=11, k=512 gives 29 % exact; 128 x 128 with k=4096 gives 35 % exact and 29 % off by more than one step). PyTorch has the same behaviour, so matching the reference means calling cuBLAS the same way; a custom trunk kernel would be more accurate.
- Private build tree of the main session: `cmake --preset release -B build/main -DSPC_SKIP_MODULES="sim;src/env;tests/sim;tests/env"` (the shared `build/release` breaks whenever a sub-agent's module is mid-change).

### Decided without the user
- Ego and context encoders run through the fused slot-encoder kernels (one slot, always valid) instead of dense layers. Same math and rounding points, fewer code paths, more accurate weight gradients; forward outputs stay bit-identical on the released checkpoint.
- The C++ trainer implements the reference's default architecture family only: encoder = Linear, LayerNorm, ReLU, Linear; GELU backbone with at least one layer; one-layer heads without LayerNorm; discrete actions; bf16 backbones with float32 heads; float16 rollout observations. `config_validate` rejects everything else with a message naming the key. Also rejected: `train.min_batch_size`, `train.adv_filter_leak_fraction > 0`, `train.render`, `wandb: true`, and a `train.batch_size` that differs from one pass over the agents.
- `runtime.update_chunk_rows` (ours): a minibatch is processed in chunks whose gradients are added, so the default 393,216 minibatch fits in 32 GB. Advantage normalisation still uses the whole minibatch, so the semantics equal one large batch; only rounding differs.
- Rollout buffers are time-major (`[step][agent]`), the reference's are agent-major. Only the meaning of a flat transition index changes, which matters for nothing but the random permutation (seed-level difference).
- Integers may be written in float notation in overrides (`train.total_timesteps=1e9`); unknown override keys are errors (the reference warns and ignores them).

## 11. Working rules for agents

- **No sudo, ever, not even as a probe.** If root is needed, give the user the exact command.
- **No containers.**
- **Never modify** `/home/jaeger/ordnung/internal/PufferDrive` or `/home/jaeger/ordnung/internal/ppo.cpp`. Running the reference trainer is fine if its outputs go elsewhere (`train.data_dir=`).
- **No OOM.** This PC is the user's desktop. Before any heavy run, compute host RAM and VRAM needs, then wrap the run in `systemd-run --user --scope -p MemoryMax=<n>G -p MemorySwapMax=0`.
- **No Python at training time.** Python is allowed only in `tools/` for golden export and checkpoint conversion, run with the reference venv.
- **Zero compiler warnings.** Tests before optimisation: no kernel is optimised until its parity test exists and passes.
- **Unit tests with every change** (section 8). Run the whole suite before calling anything done.
- **Code style:** this code is read and edited only by agents (user decision, 2026-11-20). Write it so an agent can navigate, verify and change it safely, as long as that costs no SPS or MFU. Use your own judgement; the reference repo's `CLAUDE.md` standards are inspiration, not rules. What has helped so far: explicit, greppable names with units; one concern per file; the shape, dtype and owner of every buffer stated where it is declared; invariants asserted at module boundaries; fail-fast on impossible state; determinism; a test next to everything that can be checked.
- **Sub-agents:** never run them on Sonnet or Haiku. Use Fable, or Opus 5.5 when the task allows. Avoid broad research fan-outs: the planning session's four research agents used about 1M tokens.
- **Usage limits:** the user will not buy usage credits. If a limit stops the session, the user applies the reset and prompts it to continue, so keep section 10 current enough that work can resume from it.
- **Cluster:** use only the nodes `rtx-01` and `rtx-06`, submit everything through Slurm, and never hold more than 7 GPUs in total across all jobs and both nodes (user rule, 2026-11-20). Multi-node tests may use both nodes at once with fewer GPUs each. **Never delete data from existing folders on the cluster** (user rule, 2026-11-20): this project lives in a new folder of its own; create, change and delete files only inside it, and treat everything else there as read-only. Access from the dev PC is `ssh kesai-00 '<command>'`, with the host first and no client options: a user permission rule allows exactly that form since 2026-11-20 (the earlier denials came from a generic `ssh` deny rule the user removed). Use no other host. Reading `~/.ssh` stays off-limits. Do not ask another session to run SSH for you. The project folder on the cluster is `/cephfs/home/bjaeger/self_play_cpp` (confirmed by the user, 2026-11-20).
- **Network writes need the user's approval.** The user's PreToolUse hook rejects any command that sends, changes or deletes data on a remote machine unless the command string begins with `APPROVED_NETWORK_WRITE=1`. That prefix asserts the user's explicit approval: never add it for anything the user has not approved. Reading from the cluster works without it (`ssh kesai-00 'cat <file>' > <local file>` was tested). **Approved by the user on 2026-11-20, and nothing beyond this:** writing inside `/cephfs/home/bjaeger/self_play_cpp`, submitting Slurm jobs on `rtx-01` and `rtx-06`, and cancelling jobs this project submitted. For exactly those actions use `APPROVED_NETWORK_WRITE=1 ssh kesai-00 '<command>'` (tested: creating the folder and uploading a file with `< file` both work in that form).
- **Git:** development happens on `main`. Never commit, push, create or switch branches, stash, reset or otherwise change git state: the user makes all commits. Read-only git commands (`status`, `diff`, `log`, `show`) are fine. Leave your changes in the working tree and summarise them for the user.
- **Report honestly:** failed checks are stated with their output; unverified claims are tagged.

### Working without feedback (weekend run from 2026-11-20; stop when the task is done, the usage limit ends the session, or it is Monday 2026-11-23)

- Work through section 9 in order. A milestone is done when its checks pass; write that into section 10 with the date and what was measured.
- When something is ambiguous, choose what stays closest to the reference trainer's behaviour, and record the choice in section 10 under "Decided without the user" so the user can review it.
- When something needs the user (root, a permission, a missing install, an approval), write it into section 12 and carry on with work that does not depend on it. Do not wait and do not work around the block.
- Keep section 10 current enough that a session with no memory of this conversation can continue from this file alone.
- Dev PC: every heavy run is sized first and memory-capped. Cluster: every job goes through Slurm with a time limit, on `rtx-01` or `rtx-06` only, at most 7 GPUs in total at any moment; note each submitted job id in section 10, cancel only job ids listed there, and leave no idle allocation behind.
- Be economical with tokens: no broad research fan-outs, sub-agents only on Fable or Opus 5.5, and read only the parts of the reference you need for the step at hand.

## 12. Open questions for the user

1. The wandb project name for C++ runs comes on Monday 2026-11-23; log TensorBoard files only until then.
2. CUDA 13.0.2 (matches the reference PyTorch libraries) or 13.0.3 (newest 13.0.x)?
3. Simulator sources: copy verbatim into `sim/` at commit `c36636c5` with a drift check (planned default), or build against the PufferDrive checkout?
4. Is Python in `tools/` (golden export, checkpoint conversion) acceptable? Assumed yes.
## 13. Links

- CUDA 13.0 Update 2 release notes: https://docs.nvidia.com/cuda/archive/13.0.2/cuda-toolkit-release-notes/index.html
- CUDA 13.0 Update 3 release notes: https://docs.nvidia.com/cuda/archive/13.0.3/cuda-toolkit-release-notes/index.html
- CUDA 13.0 installation guide (host compilers, C++ dialects): https://docs.nvidia.com/cuda/archive/13.0.3/cuda-installation-guide-linux/index.html
- CUDA minor version compatibility: https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html
- Driver branches and CUDA versions: https://docs.nvidia.com/datacenter/tesla/drivers/latest/supported-drivers-and-cuda-toolkit-versions.html
- `rsqrt` conflict report: https://forums.developer.nvidia.com/t/fedora-43-and-nvcc-cuda13-1-error-exception-specification-is-incompatible-rsqrt-rsqrtf/354510
- GCC releases: https://gcc.gnu.org/releases.html
- GCC 16 changes: https://gcc.gnu.org/gcc-16/changes.html
- PyTorch 2.15.0 release notes (cu130 dropped): https://github.com/pytorch/pytorch/releases/tag/v2.15.0
- PufferLib 4.0 engineering post: https://puffer.ai/blog/engineering-4.0/
