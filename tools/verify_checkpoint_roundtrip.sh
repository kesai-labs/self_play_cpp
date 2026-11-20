#!/usr/bin/env bash
# Manual check (not run by CTest): a PyTorch checkpoint survives the trip through the C++ safetensors code.
#
#   original .pt --convert_checkpoint.py to-safetensors--> converted.safetensors
#                --spc_io_tool copy-safetensors (C++ safetensors_read + safetensors_write)--> cpp_rewritten.safetensors
#                --convert_checkpoint.py to-pt--> roundtrip.pt
# then: cmp of the two safetensors files (the C++ writer must reproduce the converter's bytes), and a bit-exact
# comparison of roundtrip.pt with the original (key set and order, dtypes, shapes, every byte).
#
# Usage, from anywhere:  tools/verify_checkpoint_roundtrip.sh [checkpoint.pt]
#   default checkpoint: the released v1.0.0 seed-1000 model of the reference repo (read only)
# Needs the release build of spc_io_tool:  cmake --build --preset release -j 8 --target spc_io_tool
# Outputs go to build/io_checkpoint_roundtrip/ (gitignored). Peak memory is torch's import plus about three copies
# of the checkpoint (well under 2 GB for the 30 MB policy).
set -euo pipefail

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
python=/home/jaeger/ordnung/internal/PufferDrive/.venv/bin/python
checkpoint=${1:-/home/jaeger/ordnung/internal/PufferDrive/weights/opengigaflow_v_1_0_0_seed_1000/final_model.pt}
tool="$repo_root/build/release/tests/io/spc_io_tool"
converter="$repo_root/tools/convert_checkpoint.py"
out="$repo_root/build/io_checkpoint_roundtrip"

if [[ ! -x "$tool" ]]; then
    echo "missing $tool; build it with: cmake --build --preset release -j 8 --target spc_io_tool" >&2
    exit 2
fi
mkdir -p "$out"

"$python" "$converter" to-safetensors "$checkpoint" "$out/converted.safetensors"
"$tool" copy-safetensors "$out/converted.safetensors" "$out/cpp_rewritten.safetensors"
cmp "$out/converted.safetensors" "$out/cpp_rewritten.safetensors"
echo "cmp: the C++ rewrite is byte-identical to the converter's safetensors file"
"$python" "$converter" to-pt "$out/cpp_rewritten.safetensors" "$out/roundtrip.pt"
"$python" "$converter" compare "$checkpoint" "$out/roundtrip.pt"
"$python" "$converter" compare "$checkpoint" "$out/cpp_rewritten.safetensors"
echo "checkpoint round trip passed"
