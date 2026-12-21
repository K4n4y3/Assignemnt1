# GTSRB — neural networks from scratch, CNNs, PyTorch, ReLU geometry

Variant: ID ending **3005** → a=3, b=0, c=0, d=5, **s = 3005** (seed for split, initialisation, shuffling),
**H = 150**.

| part | what | where |
|---|---|---|
| B1 | NumPy library: FullyConnected, ReLU, Dropout, BatchNorm1d, softmax-CE, L2, SGD+momentum, Adam, LR schedules, gradient checks, MLP | `nnlib/`, `src/b1.py` |
| B2 | Conv2d / MaxPool2d via im2col, check against `torch.nn.functional.conv2d`, NumPy CNN with NumPy augmentation | `nnlib/conv.py`, `src/augment.py`, `src/b2.py` |
| B3 | NumPy ↔ PyTorch cross-check, best PyTorch CNN, class-imbalance analysis | `src/torch_models.py`, `src/b3.py` |
| B4 | linear regions of ReLU MLPs on `make_moons` | `src/b4.py` |
| report | all results, plots and conclusions | `report.ipynb` |
| log | one row per training run | `experiments.csv` |

## Run

```bash
pip install -r requirements.txt
jupyter notebook report.ipynb        # Kernel -> Restart & Run All
```

The dataset is downloaded by `torchvision.datasets.GTSRB(download=True)` into `data/` and resized once
to 32×32 (`data/gtsrb32.npz`). If the download host is blocked, put the three official zip files
(`GTSRB-Training_fixed.zip`, `GTSRB_Final_Test_Images.zip`, `GTSRB_Final_Test_GT.zip`) into
`data/gtsrb/`; torchvision then extracts them instead of downloading.

Training results are cached in `artifacts/`, so *Restart & Run All* takes a few minutes. To retrain
everything (≈ 2 h on a 4-core laptop CPU; B3 is much faster on a GPU):

```bash
FORCE_RETRAIN=1 python scripts/run_experiments.py      # or set FORCE_RETRAIN=1 before starting Jupyter
```

`python scripts/build_notebook.py` regenerates `report.ipynb` from `scripts/build_notebook.py` and
`scripts/report_text.py`.
