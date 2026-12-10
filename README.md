# self_play_cpp

This repo contains code for training planning policies, written in C, C++ and CUDA. The code features log replay training as well as self-play training and can reproduce [OpenGigaflow](https://github.com/OpenGigaflow/OpenGigaflow). Policies are trained with PPO. The code runs no Python while it trains.

The simulator is written in C code, the rollout, the networks, the PPO update and the optimizer are hand-written (agent-written) C++ and CUDA kernels, with one process per GPU.
No deep learning library like PyTorch or LibTorch is being used, the code is calculating gradients directly in CUDA. It was written by Fable 5.2, Opus 5.5 and Gemini 4 Carbon under the supervision of [Bernhard Jaeger](https://kait0.github.io/). The code is meant to be read and edited by agents, not humans.
It is currently under active development and may change constantly.


The code is pushing for maximum training efficiency leveraging hardware-specific instructions to achieve the highest possible speed.
Currently you need an x86-64 version 4 CPU supporting AVX-512 instructions and an RTX PRO 6000 or RTX 5090 to run.
If you do not have this hardware you may ask your agent to adapt it to your hardware but you might experience lower efficiency.

As this is currently under development we offer no support for issues.

## What it reached

This code is optimized for servers using 2 EPYC 9755 CPUs and 8 RTX PRO 6000 Blackwell GPUs. We report speed in agent steps per second (SPS) over a whole run.

**Speed**

| Trainer | Speed | Train time |
|---|---|---|
| OpenGigaflow (Python) | 10.5 M | 25 h 30 min |
| OpenGigaflow (C++/CUDA, no change) | 14.4 M | 19 h 20 min |
| OpenGigaflow (C++/CUDA, optimized architecture) | **41.3 M** | 6 h 47 min |
| OpenGigaflow (C++/CUDA, optimized architecture, Muon) | 38.0 M | **2 h 13 min** |

The fastest design shares one backbone between actor and critic and computes its matrix products on **FP8** tensor cores. We use ReLU instead of GELU and RMSNorm instead of LayerNorm.
In total our training code is **4x faster** than OpenGigaflow.
Additionally, our training is **3.3x more sample efficient**, requiring only 300 B samples for the same performance, due to a better **Muon**-based optimizer.
Together this codebase can reproduce a model with the same/similar performance as OpenGigaflow **12x faster**.
Training the model with the hardware above takes 2 hours.
Additionally, we also were able to reproduce an OpenGigaflow model on a **desktop computer** with an RTX 5090 + Ryzen 9 9950X CPU in under 24 hours using this codebase.
Compared to the original [GIGAFLOW](https://arxiv.org/abs/2502.03349) report our training is ~100x faster.

Besides reproducing OpenGigaflow, this codebase supports training the policy on log replay data in addition to self-play data. This significantly improves the model on nuPlan and AlpaSim at the cost of ~35% lower SPS (around 26 M SPS).

**Driving quality**

The default training mixes self-play (300 B samples) with replays of recorded drives from nuPlan and NuRec (75 B
samples). The latest config (run `k_0151_1000`) compared to OpenGigaflow seed 1000:

| Benchmark | OpenGigaflow | This trainer's defaults |
|---|---|---|
| nuPlan Val14, reactive (closed-loop score) | 91.7 | **93.8** |
| nuPlan Val14, non-reactive | 87.6 | **93.1** |
| CARLA longest6 v2 (driving score) | 55 | **66** |
| AlpaSim (score) | 86.3 | **93.4** |
| Self-play (km per infraction) | **820,000** | 104,000 |

## Build and run

It needs Linux, an NVIDIA GPU and no root rights. The default design needs FP8 tensor cores (RTX 50 series, RTX PRO
Blackwell). `g++-15`, Open MPI and NCCL come from the system; the script installs everything else (CMake, Ninja,
CUDA 13.0, GCC 16, gRPC) into `toolchain/`.

```
tools/setup_toolchain.sh all
export PATH=$PWD/toolchain/cmake-4.5.1/bin:$PATH
cmake --preset release
cmake --build --preset release -j 12
ctest --preset release
```

A small training on one GPU, without the recorded drives:

```
build/release/src/app/spc_train vec.num_envs=16 train.minibatch_size=65536 train.max_minibatch_size=65536 \
    extensions.log_replay=false train.data_dir=experiments/example run_name=example tb=true
```

The run writes its metrics, checkpoints and final model into `experiments/example`. The same command again resumes
it.

## Where things are

| Path | Content |
|---|---|
| `sim/` | The simulator |
| `src/` | The trainer, one folder per module, each with its own `README.md` |
| `tests/` | The tests of every module |
| `eval/` | The evaluations: self-play, nuPlan, CARLA, AlpaSim |
| `maps/` | The training maps and the CARLA towns |
| `docs/` | Results, what is trained, speed, numerics, evaluation, cluster, toolchain |
| `AGENTS.md`, `CLAUDE.md` | The entry file and the rules for coding agents |

This code is written and maintained by coding agents. [AGENTS.md](AGENTS.md) is their entry file: how to build and
run in detail, the map of the repository and what is currently open.

## License

We publish this source code and models under [responsible AI licenses (RAIL)](https://www.licenses.ai/).
These are open licenses that have specific use-based restrictions or conditions at the end of the document.
The source code is published under the following Civil OpenRAIL-MS license, see [LICENSE](LICENSE).
It is an open license with two restrictions on use. In short:

- You may use, change and share the code free of charge, also commercially.
- **Civil clause:** it may not be used in or built into weapons, and may not be sold to or used by entities legally
  authorized to initiate force against persons.
- **Notice of commercial use:** if you offer a paid product or service that builds on it, you tell KE:SAI by email
  within 90 days. Research, evaluation, teaching, personal and other non-commercial use needs no notice. [KE:SAI](https://kesai.eu/) is a non-profit organization. We use this information to document for our donors the impact of their donations.
- Licenses of derivative works need to keep both restrictions in place.
- There is no warranty.

This summary is no substitute for the license's text.

Some models we release are trained on public data such as nuPlan that requires models trained on that data to only be released under non-commercial licenses.
These models can be found in [weights/non_commercial](weights/non_commercial/) and are published under a Civil NonCommercial RAIL-MS license which can be found here: [LICENSE](weights/non_commercial/LICENSE).

Models that are trained only on data that allows commercial usage are stored in [weights/commercial_allowed](weights/commercial_allowed/) and are published under the same license as the code: [LICENSE](LICENSE).

Parts of the codebase build upon Apache 2.0 or MIT licensed code, which can be used under the original license terms:

- [OpenGigaflow](https://github.com/OpenGigaflow/OpenGigaflow) (Apache 2.0): [third_party/opengigaflow](third_party/opengigaflow/).
- AlpaSim's gRPC protocol files (NVIDIA, Apache 2.0): [third_party/alpasim_grpc](third_party/alpasim_grpc/), with
  their [license](third_party/alpasim_grpc/LICENSE).
- [PufferLib](https://github.com/PufferAI/PufferLib) (MIT, PufferAI): [third_party/pufferlib](third_party/pufferlib/).

## Citation

If you find this project useful, please consider giving it a star ⭐ on GitHub and citing it:

```bibtex
@misc{Jaeger2026OpenGigaflow2-dev,
  title        = {{OpenGigaflow 2.0-dev}},
  author       = {Bernhard Jaeger},
  year         = {2026},
  howpublished = {\url{https://github.com/kesai-labs/self_play_cpp}}
}
```
