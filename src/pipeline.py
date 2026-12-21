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


# ------------------------------------------------------------------ B3 ----
B3_BASE = dict(widths=[32, 64, 128], convs=1, fc=256, drop=0.5, bn=False, augment=False,
               epochs=10, batch=128, lr=1e-3, wd=5e-4, ls=0.0)


def b3_experiments():
    """Each experiment changes one thing relative to the previous one."""
    e = []
    c = copy.deepcopy(B3_BASE)
    e.append(("E1", "baseline: 3 conv blocks, no BN, no augmentation", copy.deepcopy(c)))
    c.update(bn=True, lr=2e-3)
    e.append(("E2", "+ BatchNorm (lr 1e-3 -> 2e-3)", copy.deepcopy(c)))
    c.update(augment=True, epochs=15)
    e.append(("E3", "+ augmentation (affine + brightness/contrast), 15 epochs", copy.deepcopy(c)))
    c.update(convs=2)
    e.append(("E4", "+ 2 convs per block (deeper)", copy.deepcopy(c)))
    c.update(ls=0.1, epochs=25)
    e.append(("E5", "+ label smoothing 0.1, 25 epochs", copy.deepcopy(c)))
    return e


def stage_b3_experiments():
    from . import b3
    out = {}
    for name, change, cfg in b3_experiments():
        out[name] = cached(f"b3_{name}", lambda: b3.run_experiment(name, change, cfg))
    return out


def stage_b3_final(exps):
    """Best configuration by validation accuracy, retrained on the whole
    training set (train + validation tracks), evaluated once on test."""
    from . import b3
    best = max(exps, key=lambda k: exps[k]["hist"]["val_acc"][-1])
    cfg = exps[best]["cfg"]

    def run():
        res = b3.run_experiment(f"FINAL({best})", f"config of {best} retrained on all 26,640 images",
                                cfg, full_train=True)
        res["test"] = b3.test_predictions(res)
        res["selected"] = best
        return res

    return cached("b3_final", run)


def stage_b3_imbalance(exps):
    """Same configuration as the best experiment, trained on the same
    training part, with an inverse-frequency class-weighted loss."""
    from . import b3
    best = max(exps, key=lambda k: exps[k]["hist"]["val_acc"][-1])
    cfg = exps[best]["cfg"]

    def run():
        d = get_data()
        y_tr = d["y_train"][~d["val_mask"]]
        w = b3.inverse_frequency_weights(y_tr)
        res = b3.run_experiment(f"{best}+class-weights", "inverse-frequency class-weighted loss",
                                cfg, task="B3.3", class_weights=w)
        res["weights"] = w
        res["test"] = b3.test_predictions(res, task="B3.3")
        base_test = b3.test_predictions(exps[best], task="B3.3", tag="[unweighted, test]")
        return dict(weighted=res, unweighted_test=base_test, best=best,
                    val_weighted=b3.val_predictions(res), val_unweighted=b3.val_predictions(exps[best]))

    return cached("b3_imbalance", run)


# ------------------------------------------------------------------ B4 ----
def stage_b4():
    from . import b4
    return {name: cached(f"b4_{name}", lambda: b4.train_arch(name)) for name in b4.ARCHS}


def run_all():
    stage_split_gap()
    stage_b1_overfit()
    stage_b1()
    stage_b4()
    exps = stage_b3_experiments()
    stage_b3_final(exps)
    stage_b3_imbalance(exps)
    stage_b2()
