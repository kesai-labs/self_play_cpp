# OpenGigaflow: what this repository takes from it, and its license

This repository is based on OpenGigaflow (https://github.com/OpenGigaflow/OpenGigaflow), which is published under the
Apache License 2.0, Copyright 2026 Valentin Charraut, Bernhard Jaeger, Eugene Vinitsky. `LICENSE` in this folder is a
copy of its license file (branch `main`, fetched on 2026-12-10); it has no `NOTICE` file. The documents of this
repository call OpenGigaflow "the reference" and name the checkout the code was taken from: PufferDrive, package
`opengigaflow`, commit `c36636c5`.

No code is in this folder. What comes from OpenGigaflow is where it is used:

| Path | What it is | Changed |
|---|---|---|
| `sim/drive/*.h` | The simulator's eight core headers (`opengigaflow/ocean/drive/`) | No |
| `maps/` | The map files (`opengigaflow/resources/`) | No |
| `eval/` | The evaluation's job scripts, result tools, map helpers and co-simulation agents | Yes: `eval/README.md`, "What was changed" |
| `sim/` (the rest), `src/`, `tests/` | A port of its Python trainer, its C binding layer and their tests to C, C++ and CUDA, written for this repository | Written anew after it |
| `tests/golden/` | Outputs of its Python code that the tests compare with | `tests/golden/README.md` says which |

The repository as a whole is published under the license in its root (`LICENSE`). This folder holds what the Apache
License 2.0 asks of a work based on OpenGigaflow: a copy of the license and its copyright notice.
