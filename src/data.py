"""GTSRB loading (via torchvision), 32x32 cache, track-aware splits."""
import os
from pathlib import Path

import numpy as np

NUM_CLASSES = 43

SIGN_NAMES = [
    "Speed 20", "Speed 30", "Speed 50", "Speed 60", "Speed 70", "Speed 80",
    "End speed 80", "Speed 100", "Speed 120", "No passing", "No passing >3.5t",
    "Right-of-way next", "Priority road", "Yield", "Stop", "No vehicles",
    "No vehicles >3.5t", "No entry", "General caution", "Curve left",
    "Curve right", "Double curve", "Bumpy road", "Slippery road",
    "Road narrows right", "Road work", "Traffic signals", "Pedestrians",
    "Children crossing", "Bicycles crossing", "Ice/snow", "Wild animals",
    "End all limits", "Turn right ahead", "Turn left ahead", "Ahead only",
    "Straight or right", "Straight or left", "Keep right", "Keep left",
    "Roundabout", "End no passing", "End no passing >3.5t",
]


def _load_split(root, split, size):
    from PIL import Image
    from torchvision.datasets import GTSRB

    ds = GTSRB(root=root, split=split, download=True)
    samples = ds._samples  # list of (path, label)
    X = np.empty((len(samples), size, size, 3), dtype=np.uint8)
    y = np.empty(len(samples), dtype=np.int64)
    tracks = np.full(len(samples), -1, dtype=np.int64)
    for i, (path, label) in enumerate(samples):
        with Image.open(path) as im:
            X[i] = np.asarray(im.convert("RGB").resize((size, size), Image.BILINEAR))
        y[i] = label
        if split == "train":
            # .../Training/000LL/TTTTT_FFFFF.ppm  -> track = class*1000 + TTTTT
            tracks[i] = label * 1000 + int(Path(path).name.split("_")[0])
    return X, y, tracks


def load_gtsrb(root="data", size=32, cache=None):
    """Returns dict with X_train (N,32,32,3 uint8), y_train, track_train,
    X_test, y_test. The resized arrays are cached in an .npz file, so the
    slow decode/resize of ~39k images happens once."""
    cache = cache or os.path.join(root, f"gtsrb{size}.npz")
    if os.path.exists(cache):
        d = np.load(cache)
        return {k: d[k] for k in d.files}
    Xtr, ytr, ttr = _load_split(root, "train", size)
    Xte, yte, _ = _load_split(root, "test", size)
    out = dict(X_train=Xtr, y_train=ytr, track_train=ttr, X_test=Xte, y_test=yte)
    np.savez_compressed(cache, **out)
    return out


def track_split(tracks, y, val_frac=0.2, seed=3005):
    """Split by physical sign (track): all ~30 frames of a track go to the
    same side. Stratified by class: in every class round(val_frac * n_tracks)
    tracks (at least one) go to validation. Returns boolean val mask."""
    rng = np.random.default_rng(seed)
    val_tracks = []
    for c in np.unique(y):
        tr = np.unique(tracks[y == c])
        tr = rng.permutation(tr)
        k = max(1, int(round(val_frac * len(tr))))
        val_tracks.extend(tr[:k])
    return np.isin(tracks, np.array(val_tracks))


def random_split(n, val_frac=0.2, seed=3005):
    """Frame-level random split (leaks frames of one sign to both sides)."""
    rng = np.random.default_rng(seed)
    mask = np.zeros(n, dtype=bool)
    mask[rng.permutation(n)[: int(round(val_frac * n))]] = True
    return mask


class Preprocessor:
    """Per-channel standardisation with statistics of the training part."""

    def fit(self, X_uint8):
        x = X_uint8.astype(np.float32) / 255.0
        self.mean = x.mean(axis=(0, 1, 2))
        self.std = x.std(axis=(0, 1, 2))
        return self

    def transform(self, X_uint8, layout="NCHW", dtype=np.float32):
        x = (X_uint8.astype(np.float32) / 255.0 - self.mean) / self.std
        if layout == "NCHW":
            x = x.transpose(0, 3, 1, 2)
        elif layout == "flat":
            x = x.reshape(len(x), -1)
        return np.ascontiguousarray(x, dtype=dtype)
