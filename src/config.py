"""Variant and paths. Student ID ends in 3005 -> a=3, b=0, c=0, d=5."""
import os
from pathlib import Path

A, B, C, D = 3, 0, 0, 5
S = 1000 * A + 100 * B + 10 * C + D          # 3005: seed for split, init, shuffling
H = 100 + 10 * D                             # 150: hidden layer size

ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = os.environ.get("GTSRB_ROOT", str(ROOT / "data"))   # torchvision root
CACHE = ROOT / "data" / "gtsrb32.npz"                           # 32x32 uint8 cache
ART = ROOT / "artifacts"
FIG = ROOT / "figures"
FORCE_RETRAIN = os.environ.get("FORCE_RETRAIN", "0") == "1"

ART.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)
