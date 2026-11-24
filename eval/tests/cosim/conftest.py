"""Puts eval/cosim on sys.path, as the simulators' processes have it (the leaderboards add the agent's folder,
eval_nuplan.sh exports it in PYTHONPATH): its modules import each other as top-level modules."""

import sys
from pathlib import Path

COSIM_DIR = Path(__file__).resolve().parents[2] / "cosim"
if str(COSIM_DIR) not in sys.path:
    sys.path.insert(0, str(COSIM_DIR))
