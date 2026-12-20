"""Run every training stage (cached in artifacts/, logged in experiments.csv).

Usage:  python scripts/run_experiments.py          # skip stages already cached
        FORCE_RETRAIN=1 python scripts/run_experiments.py
The notebook report.ipynb calls the same cached stages, so after this script
'Restart and run all' only loads results."""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch  # noqa: E402

from src import pipeline  # noqa: E402

if __name__ == "__main__":
    torch.set_num_threads(os.cpu_count() or 4)
    t0 = time.time()
    pipeline.run_all()
    print(f"all stages done in {(time.time() - t0) / 60:.1f} min")
