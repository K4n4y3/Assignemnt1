"""All training stages, each cached in artifacts/ (see common.cached).

The notebook calls these functions; scripts/run_experiments.py calls them
all in order so the long runs can happen outside Jupyter. Each run appends
one row per training run to experiments.csv when (and only when) it trains."""
import copy

import numpy as np

from .common import cached, get_data

# ------------------------------------------------------------------ B1 ----
B1_CONFIGS = {
    "adam-cosine p0.3": dict(opt="adam", lr=1e-3, p=0.3, reg=1e-4, epochs=30, batch=128, sched="cosine"),
    "sgd-momentum step p0.3": dict(opt="sgd", lr=0.05, momentum=0.9, p=0.3, reg=1e-4, epochs=30,
                                   batch=128, sched="step", step_size=10),
    "adam-cosine p0.5 reg5e-4": dict(opt="adam", lr=1e-3, p=0.5, reg=5e-4, epochs=40, batch=128,
                                     sched="cosine"),
}


def stage_split_gap():
    from . import b1
    return cached("split_gap", lambda: b1.split_gap(B1_CONFIGS["adam-cosine p0.3"]))


def stage_b1_overfit():
    from . import b1
    return cached("b1_overfit", b1.overfit_32)


def stage_b1():
    from . import b1

    def run():
        runs = {name: b1.train_mlp(name, cfg, verbose=False) for name, cfg in B1_CONFIGS.items()}
        best = max(runs, key=lambda k: runs[k]["hist"]["val_acc"][-1])
        test = b1.evaluate_test(runs[best])
        return dict(runs=runs, best=best, test=test)

    return cached("b1_mlp", run)


# ------------------------------------------------------------------ B2 ----
B2_CONFIG = dict(widths=[32, 64, 128], fc=256, p=0.3, reg=5e-5, lr=2e-3, epochs=12, batch=128,
                 augment=True)


def stage_b2():
    from . import b2

    def run():
        res = b2.train_cnn("numpy-cnn 3xconv-bn", B2_CONFIG)
        res["test"] = b2.evaluate_test(res)
        return res

    return cached("b2_cnn", run)


def run_all():
    stage_split_gap()
    stage_b1_overfit()
    stage_b1()
    stage_b2()
