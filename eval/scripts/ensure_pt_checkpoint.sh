#!/bin/bash
# Makes sure a checkpoint exists as the PyTorch state_dict file every evaluation loads (torch.load):
#   bash scripts/ensure_pt_checkpoint.sh <checkpoint>.pt
# The C++ trainer of this repository writes <checkpoint>.safetensors. When that file is there, the .pt file next to
# it is compared with it bit for bit; when it is missing or holds other tensors, it is written
# (tools/convert_checkpoint.py to-pt, atomic rename) and compared. The files' modification times decide nothing:
# a .safetensors file copied over another one can be older than the .pt file of the one it replaced. A checkpoint
# without a .safetensors neighbour (a run of the reference) is left alone. The network design is not in the .pt
# file: it reaches the policy through config_full.yaml (opengigaflow/ocean/cosim/arch.py, apply_trainer_extensions).
# Needs VENV: an environment whose python has torch and numpy (scripts/slurm/job_env.sh sets it).
set -u
PT_PATH=${1:?usage: ensure_pt_checkpoint.sh <checkpoint>.pt}
case "$PT_PATH" in *.pt) ;; *) echo "ensure_pt_checkpoint.sh: $PT_PATH does not end in .pt" >&2; exit 1 ;; esac
SAFETENSORS_PATH=${PT_PATH%.pt}.safetensors
[ -f "$SAFETENSORS_PATH" ] || exit 0

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
CONVERTER=$SCRIPT_DIR/../../tools/convert_checkpoint.py
PYTHON=${VENV:?ensure_pt_checkpoint.sh: VENV is not set (scripts/slurm/job_env.sh)}/bin/python
[ -f "$CONVERTER" ] || { echo "ensure_pt_checkpoint.sh: missing $CONVERTER (eval/ must stay inside its repository)" >&2; exit 1; }
[ -x "$PYTHON" ] || { echo "ensure_pt_checkpoint.sh: no python at $PYTHON" >&2; exit 1; }

# evals of one run that start together (the two nuPlan evals) would otherwise convert at the same time
exec 8> "$PT_PATH.lock" || exit 1
flock 8
if [ -f "$PT_PATH" ]; then
    if COMPARISON=$("$PYTHON" "$CONVERTER" compare "$SAFETENSORS_PATH" "$PT_PATH" 2>&1); then
        echo "checkpoint: $PT_PATH is current ($COMPARISON)"
        exit 0
    fi
    echo "checkpoint: $PT_PATH does not hold the tensors of $SAFETENSORS_PATH and is written again:"
    echo "$COMPARISON" | tail -n 12
fi
"$PYTHON" "$CONVERTER" to-pt "$SAFETENSORS_PATH" "$PT_PATH" || exit 1
"$PYTHON" "$CONVERTER" compare "$SAFETENSORS_PATH" "$PT_PATH" || { echo "ensure_pt_checkpoint.sh: $PT_PATH differs from its source" >&2; rm -f "$PT_PATH"; exit 1; }
