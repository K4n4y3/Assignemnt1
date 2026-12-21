"""B2: CNN built from the NumPy library, trained with NumPy augmentation."""
import time

import numpy as np

from nnlib import (Adam, BatchNorm1d, BatchNorm2d, Conv2d, CosineLR, Dropout, Flatten,
                   FullyConnected, MaxPool2d, ReLU, Sequential, accuracy, fit)

from .augment import augment_batch
from .common import get_data, prepared
from .config import S
from .explog import log_run


def make_cnn(widths=(32, 64, 128), fc=256, p=0.3, reg=5e-5, seed=S, dtype=np.float32):
    """[Conv3x3(pad 1) -> BN2d -> ReLU -> MaxPool2] x 3 -> FC(fc) -> BN -> ReLU
    -> Dropout -> FC(43).  32x32 -> 16 -> 8 -> 4."""
    rng = np.random.default_rng(seed)
    layers, c = [], 3
    for w in widths:
        layers += [Conv2d(c, w, 3, rng, stride=1, padding=1, dtype=dtype),
                   BatchNorm2d(w, dtype=dtype), ReLU(), MaxPool2d(2)]
        c = w
    side = 32 // 2 ** len(widths)
    layers += [Flatten(), FullyConnected(c * side * side, fc, rng, dtype),
               BatchNorm1d(fc, dtype=dtype), ReLU(), Dropout(p, rng),
               FullyConnected(fc, 43, rng, dtype)]
    return Sequential(layers, reg=reg)


def time_one_epoch_estimate(model, X, y, batch=128, n_batches=10, seed=S):
    """Time n_batches training steps (with augmentation) and extrapolate."""
    rng = np.random.default_rng(seed)
    opt = Adam(model.params(), lr=1e-3)
    model.train()
    t0 = time.time()
    for i in range(n_batches):
        idx = rng.choice(len(X), batch, replace=False)
        model.compute_loss_and_gradients(augment_batch(X[idx], rng), y[idx])
        opt.step()
    per_batch = (time.time() - t0) / n_batches
    return per_batch * int(np.ceil(len(X) / batch))


def train_cnn(name, cfg, verbose=True):
    X_tr, y_tr, X_val, y_val, pre = prepared("NCHW")
    model = make_cnn(widths=tuple(cfg["widths"]), fc=cfg["fc"], p=cfg["p"], reg=cfg["reg"])
    opt = Adam(model.params(), lr=cfg["lr"])
    sch = CosineLR(opt, cfg["epochs"], warmup=1)
    rng = np.random.default_rng(S)
    aug = augment_batch if cfg.get("augment", True) else None
    t0 = time.time()
    hist = fit(model, opt, X_tr, y_tr, X_val, y_val, cfg["epochs"], cfg["batch"], rng,
               scheduler=sch, augment=aug, verbose=verbose, eval_train_subset=3000)
    dt = time.time() - t0
    log_run("B2.3", name, cfg, val_acc=hist["val_acc"][-1], train_time_s=dt,
            epochs=cfg["epochs"],
            notes=f"mean epoch time {np.mean(hist['epoch_time']):.1f}s")
    return dict(name=name, cfg=cfg, hist=hist, state=model.state_dict(), mean=pre.mean,
                std=pre.std, time=dt)


def evaluate_test(res):
    from .data import Preprocessor
    d = get_data()
    pre = Preprocessor()
    pre.mean, pre.std = res["mean"], res["std"]
    cfg = res["cfg"]
    model = make_cnn(widths=tuple(cfg["widths"]), fc=cfg["fc"], p=cfg["p"], reg=cfg["reg"])
    model.load_state_dict(res["state"])
    pred = model.predict(pre.transform(d["X_test"], "NCHW"), batch_size=500)
    acc = accuracy(pred, d["y_test"])
    log_run("B2.3", res["name"] + " [final test]", cfg, val_acc=res["hist"]["val_acc"][-1],
            train_time_s=res["time"], epochs=cfg["epochs"], test_acc=acc,
            notes="test touched once")
    return dict(test_acc=acc, pred=pred)


def compare_conv_with_torch(seed=S):
    """Random inputs, several (stride, padding) settings: max abs difference
    of outputs and of dx, dW, dB between nnlib.Conv2d and F.conv2d (float64)."""
    import torch
    import torch.nn.functional as F
    rng = np.random.default_rng(seed)
    rows = []
    for (n, c, h, w, f, k, s, p) in [(4, 3, 9, 9, 5, 3, 1, 1), (4, 3, 9, 9, 5, 3, 2, 1),
                                     (2, 4, 10, 8, 6, 5, 2, 2), (3, 2, 7, 7, 4, 1, 1, 0),
                                     (2, 3, 11, 11, 8, 3, 3, 0)]:
        conv = Conv2d(c, f, k, rng, stride=s, padding=p, dtype=np.float64)
        conv.B.value[:] = rng.standard_normal(f)
        x = rng.standard_normal((n, c, h, w))
        out = conv.forward(x)
        R = rng.standard_normal(out.shape)
        dx = conv.backward(R)
        xt = torch.tensor(x, requires_grad=True)
        Wt = torch.tensor(conv.W.value, requires_grad=True)
        Bt = torch.tensor(conv.B.value, requires_grad=True)
        ot = F.conv2d(xt, Wt, Bt, stride=s, padding=p)
        (ot * torch.tensor(R)).sum().backward()
        rows.append(dict(
            shape=f"x{(n, c, h, w)} k={k} s={s} p={p}",
            out=float(np.abs(out - ot.detach().numpy()).max()),
            dx=float(np.abs(dx - xt.grad.numpy()).max()),
            dW=float(np.abs(conv.W.grad - Wt.grad.numpy()).max()),
            dB=float(np.abs(conv.B.grad - Bt.grad.numpy()).max())))
    return rows
