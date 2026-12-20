"""B1: the NumPy MLP — overfitting test, training, split-gap experiment."""
import time

import numpy as np

from nnlib import (Adam, BatchNorm1d, CosineLR, Dropout, FullyConnected, ReLU, SGD,
                   Sequential, StepLR, accuracy, fit)

from .common import get_data, prepared
from .config import H, S
from .explog import log_run


def make_mlp(d_in=3072, h=H, p=0.3, reg=1e-4, seed=S, dtype=np.float32):
    """FC(H) -> BN -> ReLU -> Dropout -> FC(H) -> BN -> ReLU -> FC(43)."""
    rng = np.random.default_rng(seed)
    return Sequential([
        FullyConnected(d_in, h, rng, dtype), BatchNorm1d(h, dtype=dtype), ReLU(),
        Dropout(p, rng),
        FullyConnected(h, h, rng, dtype), BatchNorm1d(h, dtype=dtype), ReLU(),
        FullyConnected(h, 43, rng, dtype),
    ], reg=reg)


def make_optimizer(model, cfg):
    params = model.params()
    if cfg["opt"] == "adam":
        opt = Adam(params, lr=cfg["lr"])
    else:
        opt = SGD(params, lr=cfg["lr"], momentum=cfg.get("momentum", 0.9))
    if cfg.get("sched") == "cosine":
        sch = CosineLR(opt, cfg["epochs"], warmup=cfg.get("warmup", 0))
    elif cfg.get("sched") == "step":
        sch = StepLR(opt, step_size=cfg.get("step_size", 10), gamma=0.3)
    else:
        sch = None
    return opt, sch


def overfit_32(epochs=20, lr=1e-2):
    """Full-batch Adam on 32 training images, dropout off, no L2.
    Accuracy is reported in training mode (BatchNorm uses the statistics of
    the 32-image batch, i.e. the function the optimiser actually fits) and
    in evaluation mode (running statistics, which lag behind after only
    20 momentum-0.1 updates)."""
    X_tr, y_tr, _, _, _ = prepared("flat")
    rng = np.random.default_rng(S)
    idx = rng.choice(len(X_tr), 32, replace=False)
    X, y = X_tr[idx], y_tr[idx]
    model = make_mlp(p=0.0, reg=0.0)
    cfg = dict(opt="adam", lr=lr, epochs=epochs, batch=32, p=0.0, reg=0.0)
    opt, _ = make_optimizer(model, cfg)
    hist = {"loss": [], "train_acc_trainmode": [], "train_acc_evalmode": []}
    t0 = time.time()
    for _ in range(epochs):
        model.train()
        hist["loss"].append(float(model.compute_loss_and_gradients(X, y)))
        opt.step()
        hist["train_acc_trainmode"].append(accuracy(model.forward(X).argmax(1), y))
        hist["train_acc_evalmode"].append(accuracy(model.predict(X), y))
    dt = time.time() - t0
    acc = hist["train_acc_trainmode"]
    first100 = next((i + 1 for i, a in enumerate(acc) if a == 1.0), None)
    log_run("B1.4", "overfit-32", cfg, val_acc=None, train_time_s=dt, epochs=epochs,
            notes=f"train acc (train-mode BN) = {acc[-1]:.4f}, first 100% at epoch {first100}; "
                  f"eval-mode = {hist['train_acc_evalmode'][-1]:.4f}")
    return dict(hist=hist, first_epoch_100=first100, labels=y)


def train_mlp(name, cfg, mask_name="val_mask", task="B1.5", verbose=True):
    X_tr, y_tr, X_val, y_val, pre = prepared("flat", mask_name)
    model = make_mlp(p=cfg["p"], reg=cfg["reg"])
    opt, sch = make_optimizer(model, cfg)
    rng = np.random.default_rng(S)
    t0 = time.time()
    hist = fit(model, opt, X_tr, y_tr, X_val, y_val, cfg["epochs"], cfg["batch"], rng,
               scheduler=sch, verbose=verbose)
    dt = time.time() - t0
    split = "random" if mask_name == "rand_val_mask" else "track"
    log_run(task, name, cfg, val_acc=hist["val_acc"][-1], train_time_s=dt,
            epochs=cfg["epochs"], split=split)
    return dict(name=name, cfg=cfg, hist=hist, state=model.state_dict(),
                mean=pre.mean, std=pre.std, time=dt, split=split)


def evaluate_test(res, task="B1.5"):
    """Final result: the selected model on the test set (logged)."""
    from .data import Preprocessor
    d = get_data()
    pre = Preprocessor()
    pre.mean, pre.std = res["mean"], res["std"]
    model = make_mlp(p=res["cfg"]["p"], reg=res["cfg"]["reg"])
    model.load_state_dict(res["state"])
    X_te = pre.transform(d["X_test"], "flat")
    pred = model.predict(X_te)
    acc = accuracy(pred, d["y_test"])
    log_run(task, res["name"] + " [final test]", res["cfg"], val_acc=res["hist"]["val_acc"][-1],
            train_time_s=res["time"], epochs=res["cfg"]["epochs"], test_acc=acc,
            notes="selected by validation accuracy; test touched once")
    return dict(test_acc=acc, pred=pred)


def one_nn_accuracy(X_tr, y_tr, X_val, y_val, chunk=512):
    """1-nearest-neighbour accuracy with Euclidean distance (vectorised)."""
    tr_sq = (X_tr ** 2).sum(1)
    correct = 0
    for i in range(0, len(X_val), chunk):
        xv = X_val[i:i + chunk]
        dist = tr_sq[None, :] - 2 * xv @ X_tr.T
        correct += int((y_tr[dist.argmin(1)] == y_val[i:i + chunk]).sum())
    return correct / len(X_val)


def split_gap(mlp_cfg):
    """The same models evaluated on a random frame-level split and on the
    track split (both with seed S and the same validation fraction)."""
    rows = []
    for mask_name, split in [("rand_val_mask", "random"), ("val_mask", "track")]:
        X_tr, y_tr, X_val, y_val, _ = prepared("flat", mask_name)
        t0 = time.time()
        acc = one_nn_accuracy(X_tr, y_tr, X_val, y_val)
        dt = time.time() - t0
        log_run("B0.split", "1-NN pixels", {"k": 1}, val_acc=acc, train_time_s=dt, split=split)
        rows.append(dict(model="1-NN (pixels)", split=split, val_acc=acc))
        res = train_mlp("MLP split-gap", mlp_cfg, mask_name, task="B0.split", verbose=False)
        rows.append(dict(model="MLP (B1 net)", split=split, val_acc=res["hist"]["val_acc"][-1]))
    return rows
