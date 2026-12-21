"""B3: PyTorch cross-check, best model, class-imbalance analysis."""
import time

import numpy as np
import torch
import torch.nn.functional as F

from .common import get_data, prepared
from .config import H, S
from .data import Preprocessor
from .explog import log_run
from .torch_models import ConvNet, TorchMLP, predict_logits, train_torch

torch.set_num_threads(max(1, torch.get_num_threads()))


# ---------------------------------------------------------------- B3.1 ----
def crosscheck_mlp(b1_res, batch=64):
    """Copy the trained NumPy B1 weights into TorchMLP (float64), run one
    training-mode forward/backward on the same batch with the same dropout
    mask, and compare logits, loss, every parameter gradient and the updated
    BatchNorm running statistics. L2 is switched off on both sides so that
    the comparison is of the network itself."""
    from nnlib.gradcheck import freeze_dropout
    from .b1 import make_mlp

    d = get_data()
    tr_idx = np.flatnonzero(~d["val_mask"])
    pre = Preprocessor().fit(d["X_train"][tr_idx])
    idx = np.random.default_rng(S).choice(tr_idx, batch, replace=False)
    X, y = pre.transform(d["X_train"][idx], "flat", np.float64), d["y_train"][idx]

    np_model = make_mlp(p=b1_res["cfg"]["p"], reg=0.0, dtype=np.float64)
    np_model.load_state_dict({k: v.astype(np.float64) for k, v in b1_res["state"].items()})
    t_model = TorchMLP(3072, H, p=b1_res["cfg"]["p"]).double()
    t_model.load_from_numpy(np_model)  # copies weights AND running stats before the step

    np_model.train()
    freeze_dropout(np_model, X)          # freezes the mask and runs one forward...
    np_model.load_state_dict({k: v.astype(np.float64) for k, v in b1_res["state"].items()})  # ...undo its BN update
    mask = np_model.layers[3].mask
    loss_np = np_model.compute_loss_and_gradients(X, y)
    logits_np = np_model.layers[-1].X @ np_model.layers[-1].W.value + np_model.layers[-1].B.value

    t_model.train()
    t_model.drop.mask = torch.from_numpy(mask)
    Xt = torch.from_numpy(X)
    out = t_model(Xt)
    loss_t = F.cross_entropy(out, torch.from_numpy(y))
    t_model.zero_grad()
    loss_t.backward()

    L = np_model.layers
    pairs = {
        "logits": (logits_np, out.detach().numpy()),
        "loss": (np.array(loss_np), np.array(loss_t.item())),
        "fc1.W": (L[0].W.grad, t_model.fc1.weight.grad.numpy().T),
        "fc1.b": (L[0].B.grad, t_model.fc1.bias.grad.numpy()),
        "bn1.gamma": (L[1].gamma.grad, t_model.bn1.weight.grad.numpy()),
        "bn1.beta": (L[1].beta.grad, t_model.bn1.bias.grad.numpy()),
        "fc2.W": (L[4].W.grad, t_model.fc2.weight.grad.numpy().T),
        "fc2.b": (L[4].B.grad, t_model.fc2.bias.grad.numpy()),
        "bn2.gamma": (L[5].gamma.grad, t_model.bn2.weight.grad.numpy()),
        "bn2.beta": (L[5].beta.grad, t_model.bn2.bias.grad.numpy()),
        "fc3.W": (L[7].W.grad, t_model.fc3.weight.grad.numpy().T),
        "fc3.b": (L[7].B.grad, t_model.fc3.bias.grad.numpy()),
        "bn1.running_mean": (L[1].running_mean, t_model.bn1.running_mean.numpy()),
        "bn1.running_var": (L[1].running_var, t_model.bn1.running_var.numpy()),
    }
    return [dict(quantity=k, max_abs_diff=float(np.abs(a - b).max()),
                 max_abs_value=float(np.abs(b).max())) for k, (a, b) in pairs.items()]


# ---------------------------------------------------------------- B3.2 ----
def tensors(mask_name="val_mask", full_train=False):
    d = get_data()
    if full_train:
        pre = Preprocessor().fit(d["X_train"])
        X_tr = torch.from_numpy(pre.transform(d["X_train"], "NCHW"))
        y_tr = torch.from_numpy(d["y_train"])
        X_val = y_val = None
    else:
        X_tr, y_tr, X_val, y_val, pre = prepared("NCHW", mask_name)
        X_tr, X_val = torch.from_numpy(X_tr), torch.from_numpy(X_val)
        y_tr, y_val = torch.from_numpy(y_tr), torch.from_numpy(y_val)
    X_te = torch.from_numpy(pre.transform(d["X_test"], "NCHW"))
    return X_tr, y_tr, X_val, y_val, X_te, torch.from_numpy(d["y_test"]), pre


def build(cfg):
    return ConvNet(widths=tuple(cfg["widths"]), convs_per_block=cfg["convs"], fc=cfg["fc"],
                   drop=cfg["drop"], block_drop=cfg.get("block_drop", 0.0), bn=cfg["bn"])


def train_cfg(cfg):
    return dict(epochs=cfg["epochs"], batch_size=cfg["batch"], lr=cfg["lr"],
                weight_decay=cfg["wd"], label_smoothing=cfg.get("ls", 0.0),
                augment=cfg["augment"])


def run_experiment(name, change, cfg, task="B3.2", class_weights=None, sampler_weights=None,
                   full_train=False, verbose=True):
    X_tr, y_tr, X_val, y_val, X_te, y_te, pre = tensors(full_train=full_train)
    torch.manual_seed(S)
    model = build(cfg)
    t0 = time.time()
    hist = train_torch(model, X_tr, y_tr, X_val, y_val, class_weights=class_weights,
                       sampler_weights=sampler_weights, seed=S, verbose=verbose, **train_cfg(cfg))
    dt = time.time() - t0
    val_acc = hist["val_acc"][-1] if hist["val_acc"] else None
    log_run(task, name, cfg, val_acc=val_acc, train_time_s=dt, epochs=cfg["epochs"],
            split="train+val" if full_train else "track",
            notes=change + (f"; mean epoch {np.mean(hist['epoch_time']):.0f}s"))
    return dict(name=name, change=change, cfg=cfg, hist=hist, time=dt,
                state={k: v.clone() for k, v in model.state_dict().items()},
                mean=pre.mean, std=pre.std, n_params=sum(p.numel() for p in model.parameters()),
                full_train=full_train)


def test_predictions(res, log=True, task="B3.2", tag="[final test]"):
    d = get_data()
    pre = Preprocessor()
    pre.mean, pre.std = res["mean"], res["std"]
    model = build(res["cfg"])
    model.load_state_dict(res["state"])
    X_te = torch.from_numpy(pre.transform(d["X_test"], "NCHW"))
    logits = predict_logits(model, X_te)
    pred = logits.argmax(1).numpy()
    acc = float((pred == d["y_test"]).mean())
    if log:
        val = res["hist"]["val_acc"][-1] if res["hist"]["val_acc"] else None
        log_run(task, f"{res['name']} {tag}", res["cfg"], val_acc=val, train_time_s=res["time"],
                epochs=res["cfg"]["epochs"], test_acc=acc,
                split="train+val" if res["full_train"] else "track", notes="test touched once")
    return dict(test_acc=acc, pred=pred, probs=torch.softmax(logits, 1).numpy())


def val_predictions(res):
    _, _, X_val, y_val, _, _, _ = tensors()
    model = build(res["cfg"])
    model.load_state_dict(res["state"])
    return predict_logits(model, X_val).argmax(1).numpy(), y_val.numpy()


# ---------------------------------------------------------------- B3.3 ----
def class_metrics(y, pred, n_classes=43):
    recall = np.array([(pred[y == c] == c).mean() for c in range(n_classes)])
    return dict(acc=float((pred == y).mean()), balanced_acc=float(recall.mean()), recall=recall)


def inverse_frequency_weights(y, n_classes=43):
    counts = np.bincount(y, minlength=n_classes)
    return len(y) / (n_classes * counts)
