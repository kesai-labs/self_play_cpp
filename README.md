# self_play_cpp

A trainer for driving policies, written in C, C++ and CUDA. It trains a policy with PPO by letting many copies of it
drive against each other in a simulator (self-play), and it runs no Python while it trains.

It is a port of the OpenGigaFlow trainer, the Python package `opengigaflow/` of PufferDrive. The simulator is the
reference's C code, kept exact; the rollout, the networks, the PPO update and the optimizer are hand-written C++ and
CUDA kernels, with one process per GPU.

## What it reached

Numbers as of 2026-12-10, on one node with 8 RTX PRO 6000 Blackwell GPUs. Speed is in agent steps per second over a
whole run.

**Speed**

| Trainer | Speed | Time for 1 T samples |
|---|---|---|
| Reference (Python) | 10.5 M | about 25.5 h |
| This trainer, the reference's model | 14.4 M | 19 h 20 min |
| This trainer, its fastest design | 41.3 M | 6 h 47 min |

- With the reference's model and settings it learns as the reference does: the final return is 5.906 where the
  reference's three seeds end at 5.867 to 5.931.
- The fastest design shares one backbone between actor and critic and computes its matrix products on FP8 tensor
  cores.
- With the Muon optimizer the training ends 10 % higher in return, and 300 B samples reach the return that AdamW
  reaches with 1 T. The default training therefore takes 3 to 3.5 hours instead of a day.

**Driving quality**

The default training mixes self-play (300 B samples) with replays of recorded drives from nuPlan and NuRec (75 B
samples). Its model (run `k_0151_1000`) against the reference's (run 0085):

| Benchmark | Reference | This trainer's defaults |
|---|---|---|
| nuPlan Val14, reactive (closed-loop score) | 0.918 to 0.920 | 0.938 |
| nuPlan Val14, non-reactive | 0.870 to 0.879 | 0.931 |
| CARLA longest6 v2 (driving score) | 55.4 | 65.9 |
| AlpaSim (score) | | 0.934 |
| Self-play (km per collision or road departure) | 561,000 to 949,000 | 104,000 |

Not reached yet:

- In pure self-play the default model is less safe than the reference's, since recorded drives joined the training.
  The cause is not known.
- CARLA's Town13 validation gives a driving score of 2.92: the policy does not drive out of the parking spots
  where many of its routes start.
- On highways the policy drives slower than the human drivers in the recordings.

All runs, their settings and every evaluation are in [docs/results.md](docs/results.md).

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

Civil OpenRAIL-MS, see [LICENSE](LICENSE).
