#!/usr/bin/env bash
# Runs the tests of eval/ (the evaluation jobs' scripts, the co-simulation agents and helpers) with pytest.
#
#   tools/run_eval_tests.sh [python]     (default: ../PufferDrive/.venv/bin/python next to this repo)
#
# The interpreter needs pytest, numpy, pandas, PyYAML and matplotlib: the reference's .venv has them, and it is only
# used, never changed (no bytecode is written, and the caches that libraries would keep under $HOME go to
# build/eval_tests_cache). Exit code 77 (CTest: skipped) only when there is no interpreter at that path: a machine
# without the reference's environment cannot run these tests. An interpreter that is there but cannot import what
# the tests need is a failure, not a reason to skip.
set -uo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python="${1:-${repo_root}/../PufferDrive/.venv/bin/python}"
export PYTHONDONTWRITEBYTECODE=1
if [[ ! -x "${python}" ]]; then
    echo "run_eval_tests: no interpreter at ${python}; skipped"
    exit 77
fi
if ! "${python}" -c "import pytest, numpy, pandas, yaml, matplotlib"; then
    echo "run_eval_tests: ${python} cannot import a package the tests need (see the error above)" >&2
    exit 1
fi

cache_root="${repo_root}/build/eval_tests_cache"
mkdir -p "${cache_root}" || exit 1
export XDG_CACHE_HOME="${cache_root}" XDG_CONFIG_HOME="${cache_root}/config" MPLCONFIGDIR="${cache_root}/matplotlib"
export CUDA_CACHE_PATH="${cache_root}/nv" TRITON_CACHE_DIR="${cache_root}/triton"
cd "${repo_root}/eval" || exit 1
exec "${python}" -m pytest tests -q -p no:cacheprovider
