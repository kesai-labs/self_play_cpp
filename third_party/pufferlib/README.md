# PufferLib: what this repository takes from it, and its license

PufferLib (https://github.com/PufferAI/PufferLib) is published under the MIT License, Copyright (c) 2022 PufferAI.
`LICENSE` in this folder is its license file. It was `eval/LICENSE` until 2026-12-10, from the time when the reference
was a fork of PufferLib. The evaluation code in `eval/` is not PufferLib's, and the simulator's overlap with PufferLib
is negligible (user, 2026-12-10).

No code is in this folder. What goes back to PufferLib is where it is used:

| Path | What it is |
|---|---|
| `src/gpu/kernels/ppo.cu`, `advantages_kernel` | The advantage estimate: a port of the reference's `compute_puff_advantage` (its `custom_gae.cu`), which is PufferLib's |
| `src/gpu/muon.hpp`, `NEWTON_SCHULZ_PUFFERLIB` | The five coefficient triples of Muon's Newton-Schulz iteration, from PufferLib 5.0's `src/algo.cu` (`ns_coeffs`) |

The repository as a whole is published under the license in its root (`LICENSE`). This folder holds what the MIT
License asks for: its copyright notice and permission notice.
