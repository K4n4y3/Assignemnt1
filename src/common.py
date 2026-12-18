"""Shared helpers: result caching and the prepared dataset."""
import pickle

import numpy as np

from .config import ART, CACHE, DATA_ROOT, FORCE_RETRAIN, S
from .data import Preprocessor, load_gtsrb, random_split, track_split


def cached(name, fn, force=False):
    """Run fn() once and pickle its result in artifacts/<name>.pkl.
    Later calls (e.g. 'Restart and run all') load the pickle instead of
    retraining. Set FORCE_RETRAIN=1 to recompute everything; the training
    functions append to experiments.csv only when they actually run."""
    path = ART / f"{name}.pkl"
    if path.exists() and not (force or FORCE_RETRAIN):
        with open(path, "rb") as f:
            return pickle.load(f)
    res = fn()
    with open(path, "wb") as f:
        pickle.dump(res, f)
    return res


_DATA = None


def get_data():
    """Raw uint8 images plus the track split (seed S) and its complement.
    The test arrays are returned too but are used only for final results."""
    global _DATA
    if _DATA is None:
        d = load_gtsrb(root=DATA_ROOT, cache=str(CACHE))
        val = track_split(d["track_train"], d["y_train"], val_frac=0.2, seed=S)
        d["val_mask"] = val
        d["rand_val_mask"] = random_split(len(val), val_frac=float(val.mean()), seed=S)
        _DATA = d
    return _DATA


def prepared(layout, mask_name="val_mask", dtype=np.float32):
    """(X_tr, y_tr, X_val, y_val, pre) standardised with train statistics."""
    d = get_data()
    m = d[mask_name]
    pre = Preprocessor().fit(d["X_train"][~m])
    X_tr = pre.transform(d["X_train"][~m], layout, dtype)
    X_val = pre.transform(d["X_train"][m], layout, dtype)
    return X_tr, d["y_train"][~m], X_val, d["y_train"][m], pre
