"""Builds report.ipynb from the cells below (python scripts/build_notebook.py).
Keeping the notebook as code makes it diff-able in git."""
import os
import sys

import nbformat as nbf

sys.path.insert(0, os.path.dirname(__file__))
from report_text import TEXT  # noqa: E402

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

# =========================================================================
md(TEXT["title"])
code(r'''
%matplotlib inline
import os, sys, time, json, warnings
ROOT = os.path.abspath(".")
sys.path.insert(0, ROOT)
import numpy as np, pandas as pd, matplotlib.pyplot as plt, torch, sklearn
from src.config import A, B, C, D, S, H, FORCE_RETRAIN
from src.explog import read_log, LOG_PATH
from src.common import get_data, prepared
from src.data import SIGN_NAMES
from src import pipeline, b1, b2, b3, b4
torch.set_num_threads(os.cpu_count() or 4)
plt.rcParams.update({"figure.dpi": 100, "axes.grid": True, "grid.alpha": 0.3})
pd.set_option("display.max_colwidth", 120)
print(f"variant: a={A} b={B} c={C} d={D}  ->  s={S}, H = 100 + 10*d = {H}")
print(f"numpy {np.__version__} | torch {torch.__version__} | sklearn {sklearn.__version__} | FORCE_RETRAIN={FORCE_RETRAIN}")
''')

md(TEXT["data_intro"])
code(r'''
d = get_data()
counts = np.bincount(d["y_train"], minlength=43)
print(f"train images: {len(d['y_train'])}, tracks: {len(np.unique(d['track_train']))}, test images: {len(d['y_test'])}")
print(f"images per class: min {counts.min()} (class {counts.argmin()}: {SIGN_NAMES[counts.argmin()]}), "
      f"max {counts.max()} (class {counts.argmax()}: {SIGN_NAMES[counts.argmax()]}), ratio {counts.max()/counts.min():.1f}")
fig, ax = plt.subplots(1, 2, figsize=(15, 3.6), gridspec_kw={"width_ratios": [1.3, 1]})
ax[0].bar(range(43), counts, color="tab:blue")
ax[0].set(title="GTSRB training set: images per class", xlabel="class id", ylabel="number of images")
ex = np.array([np.flatnonzero(d["y_train"] == c)[15] for c in range(43)])
mont = np.zeros((4 * 34, 11 * 34, 3), np.uint8) + 255
for i, idx in enumerate(ex):
    r, c = divmod(i, 11)
    mont[r * 34:r * 34 + 32, c * 34:c * 34 + 32] = d["X_train"][idx]
ax[1].imshow(mont); ax[1].set_title("one 32x32 example per class (row-major, class 0..42)"); ax[1].axis("off"); ax[1].grid(False)
plt.tight_layout(); plt.show()
''')

md(TEXT["split_intro"])
code(r'''
tr = d["track_train"]; v = d["val_mask"]; rv = d["rand_val_mask"]
shared_track = len(set(tr[v]) & set(tr[~v]))
shared_rand = len(set(tr[rv]) & set(tr[~rv]))
print(f"track split : {(~v).sum()} train / {v.sum()} val images, {len(np.unique(tr[v]))} val tracks; "
      f"tracks on both sides = {shared_track}; classes present in val = {len(np.unique(d['y_train'][v]))}")
print(f"random split: {(~rv).sum()} train / {rv.sum()} val images; tracks on both sides = {shared_rand} of {len(np.unique(tr))}")
gap = pd.DataFrame(pipeline.stage_split_gap())
gap_t = gap.pivot(index="model", columns="split", values="val_acc")[["random", "track"]]
gap_t["gap (pp)"] = 100 * (gap_t["random"] - gap_t["track"])
display(gap_t.style.format({"random": "{:.4f}", "track": "{:.4f}", "gap (pp)": "{:.1f}"}))
ax = (100 * gap_t[["random", "track"]]).plot.bar(rot=0, figsize=(6, 3.5), color=["tab:red", "tab:green"])
ax.set(title="Validation accuracy: random frame split vs track split", ylabel="validation accuracy (%)", xlabel="")
ax.legend(["random split (leaky)", "track split"], loc="upper left"); ax.set_ylim(0, 110)
for p in ax.patches: ax.annotate(f"{p.get_height():.1f}", (p.get_x() + p.get_width() / 2, p.get_height() + 0.5), ha="center")
plt.show()
''')
md(TEXT["split_concl"])

# =========================================================================
md(TEXT["b1_intro"])
code(r'''
from nnlib import (Param, FullyConnected, ReLU, Dropout, BatchNorm1d, Sequential, softmax_with_cross_entropy,
                   l2_regularization, SGD, Adam, StepLR, CosineLR)
# numerical stability of the loss: huge logits give a finite loss and gradient
loss, g = softmax_with_cross_entropy(np.array([[1000.0, 0.0, -1000.0], [-5e4, 5e4, 0.0]]), np.array([0, 2]))
print("loss with logits ±1000 / ±5e4:", loss, "| gradient finite:", np.isfinite(g).all())
naive = lambda z, t: -np.log(np.exp(z[np.arange(len(t)), t]) / np.exp(z).sum(1)).mean()
with np.errstate(all="ignore"):
    print("naive softmax+log on the same logits:", naive(np.array([[1000.0, 0.0, -1000.0], [-5e4, 5e4, 0.0]]), np.array([0, 2])))
# optimisers on f(w) = 0.5 * w^T diag(1, 50) w, and the two schedules
def run(opt_cls, **kw):
    p = Param(np.array([1.0, 1.0])); o = opt_cls({"w": p}, **kw); path = []
    for _ in range(100):
        p.grad[...] = np.array([1.0, 50.0]) * p.value; o.step(); path.append(0.5 * (p.value ** 2 * [1, 50]).sum())
    return path
fig, ax = plt.subplots(1, 2, figsize=(12, 3.5))
for name, f in [("SGD lr=0.01", run(SGD, lr=0.01, momentum=0.0)), ("SGD+momentum 0.9 lr=0.01", run(SGD, lr=0.01, momentum=0.9)),
                ("Adam lr=0.1", run(Adam, lr=0.1))]:
    ax[0].semilogy(f, label=name)
ax[0].set(title="Optimisers on an ill-conditioned quadratic", xlabel="step", ylabel="f(w)"); ax[0].legend()
for name, sch in [("CosineLR (warm-up 1)", lambda o: CosineLR(o, 30, warmup=1)), ("StepLR (10, x0.3)", lambda o: StepLR(o, 10, 0.3))]:
    o = Adam({"w": Param(np.zeros(1))}, lr=1e-3); s = sch(o); lrs = [o.lr] + [s.step() for _ in range(29)]
    ax[1].plot(lrs, label=name)
ax[1].set(title="Learning-rate schedules (base lr 1e-3)", xlabel="epoch", ylabel="learning rate"); ax[1].legend()
plt.tight_layout(); plt.show()
''')

md(TEXT["b13_intro"])
code(r'''
from nnlib.gradcheck import check_layer_gradient, check_layer_param_gradient, check_gradient, check_model_gradient, freeze_dropout
rng = np.random.default_rng(S)
x = rng.standard_normal((10, 7))
rows = []
def add(name, res): rows.append(dict(check=name, max_rel_error=res[1], passed=res[1] < 1e-5))
fc = FullyConnected(7, 5, rng)
add("FullyConnected  d/dx", check_layer_gradient(fc, x.copy()))
add("FullyConnected  d/dW", check_layer_param_gradient(fc, x.copy(), "W"))
add("FullyConnected  d/dB", check_layer_param_gradient(fc, x.copy(), "B"))
add("ReLU            d/dx", check_layer_gradient(ReLU(), x.copy()))
dr = Dropout(0.4, rng); dr.freeze_mask(x.shape)
add("Dropout (fixed mask, train) d/dx", check_layer_gradient(dr, x.copy()))
bn = BatchNorm1d(7)
add("BatchNorm1d train  d/dx", check_layer_gradient(bn, x.copy()))
add("BatchNorm1d train  d/dgamma", check_layer_param_gradient(bn, x.copy(), "gamma"))
add("BatchNorm1d train  d/dbeta", check_layer_param_gradient(bn, x.copy(), "beta"))
bn.eval(); add("BatchNorm1d eval   d/dx", check_layer_gradient(bn, x.copy())); bn.train()
y = rng.integers(0, 5, 10)
add("softmax_with_cross_entropy d/dlogits", check_gradient(lambda z: softmax_with_cross_entropy(z, y), rng.standard_normal((10, 5))))
w8 = rng.uniform(0.2, 3, 5)
add("weighted cross-entropy d/dlogits", check_gradient(lambda z: softmax_with_cross_entropy(z, y, w8), rng.standard_normal((10, 5))))
add("l2_regularization d/dW", check_gradient(lambda W: l2_regularization(W, 1e-2), rng.standard_normal((6, 4))))
gc_layers = pd.DataFrame(rows)
gc_layers.style.format({"max_rel_error": "{:.2e}"})
''')
code(r'''
# full model of B1.5 (H = 150, real images, float64), every parameter, 60 random coordinates each
from src.data import Preprocessor
tr_idx = np.flatnonzero(~d["val_mask"])
pre_tr = Preprocessor().fit(d["X_train"][tr_idx])
idx = np.random.default_rng(S).choice(tr_idx, 32, replace=False)
Xg, yg = pre_tr.transform(d["X_train"][idx], "flat", np.float64), d["y_train"][idx]
net = b1.make_mlp(p=0.3, reg=1e-3, dtype=np.float64)
net.train(); freeze_dropout(net, Xg)
res = check_model_gradient(net, Xg, yg, max_checks=60)
net.compute_loss_and_gradients(Xg, yg)
full = pd.DataFrame([dict(parameter=k, max_rel_error=e, n_nonzero_checked=n, passed=ok,
                          max_abs_grad=float(np.abs(net.params()[k].grad).max())) for k, (ok, e, n) in res.items()])
full.style.format({"max_rel_error": "{:.2e}", "max_abs_grad": "{:.2e}"})
''')
code(r'''
# which parameters get a zero gradient?  the biases of the two FC layers that feed a BatchNorm
zero = full[full.max_abs_grad < 1e-12]
print("parameters with |grad| < 1e-12 everywhere:", list(zero.parameter))
fc1 = net.layers[0]
shifted = b1.make_mlp(p=0.3, reg=0.0, dtype=np.float64); shifted.load_state_dict(net.state_dict())
shifted.layers[0].B.value += 5.0   # shift every pre-BN activation by a constant
for l_a, l_b in zip(net.layers, shifted.layers):
    if isinstance(l_a, Dropout): l_b.freeze_mask(l_a.mask.shape); l_b.mask = l_a.mask
net.train(); shifted.train()
print("max |logits(b) - logits(b + 5)| in training mode:", np.abs(net.forward(Xg) - shifted.forward(Xg)).max())
''')
md(TEXT["b13_concl"])

md(TEXT["b14_intro"])
code(r'''
ov = pipeline.stage_b1_overfit()
h = ov["hist"]
print(f"first epoch with 100% training accuracy (train-mode BN): {ov['first_epoch_100']}; "
      f"final: train-mode {h['train_acc_trainmode'][-1]:.3f}, eval-mode {h['train_acc_evalmode'][-1]:.3f}; "
      f"distinct classes among the 32 images: {len(np.unique(ov['labels']))}")
fig, ax = plt.subplots(1, 2, figsize=(12, 3.5))
ep = np.arange(1, len(h["loss"]) + 1)
ax[0].semilogy(ep, h["loss"], "o-"); ax[0].set(title="Overfitting 32 images: loss", xlabel="epoch", ylabel="training loss (log)")
ax[1].plot(ep, h["train_acc_trainmode"], "o-", label="train mode (batch statistics)")
ax[1].plot(ep, h["train_acc_evalmode"], "s--", label="eval mode (running statistics)")
ax[1].set(title="Overfitting 32 images: accuracy", xlabel="epoch", ylabel="training accuracy"); ax[1].legend()
plt.tight_layout(); plt.show()
''')
md(TEXT["b14_concl"])

md(TEXT["b15_intro"])
code(r'''
r1 = pipeline.stage_b1()
tab = pd.DataFrame([dict(run=k, **{kk: v["cfg"].get(kk) for kk in ["opt", "lr", "sched", "p", "reg", "epochs"]},
                         val_acc=v["hist"]["val_acc"][-1], time_s=v["time"]) for k, v in r1["runs"].items()])
display(tab.style.format({"val_acc": "{:.4f}", "time_s": "{:.0f}"}))
best = r1["runs"][r1["best"]]
print(f"selected by validation accuracy: '{r1['best']}'  ->  TEST accuracy = {r1['test']['test_acc']:.4f}  (target >= 0.82)")
fig, ax = plt.subplots(1, 2, figsize=(12, 3.6))
for k, v in r1["runs"].items():
    e = np.arange(1, len(v["hist"]["loss"]) + 1)
    ax[0].plot(e, v["hist"]["loss"], label=f"{k} train"); ax[0].plot(e, v["hist"]["val_loss"], "--", label=f"{k} val")
    ax[1].plot(e, v["hist"]["train_acc"], label=f"{k} train"); ax[1].plot(e, v["hist"]["val_acc"], "--", label=f"{k} val")
ax[0].set(title="B1 MLP: loss", xlabel="epoch", ylabel="cross-entropy (+L2 for train)", ylim=(0, 2.5)); ax[0].legend(fontsize=7)
ax[1].axhline(0.82, color="k", lw=0.8, ls=":"); ax[1].set(title="B1 MLP: accuracy", xlabel="epoch", ylabel="accuracy", ylim=(0.4, 1.01))
ax[1].legend(fontsize=7); plt.tight_layout(); plt.show()
''')
md(TEXT["b15_concl"])

# =========================================================================
md(TEXT["b2_intro"])
code(r'''
from nnlib import Conv2d, MaxPool2d, BatchNorm2d
rng = np.random.default_rng(S)
rows = []
xi = rng.standard_normal((2, 3, 8, 8))
for (k, s, p) in [(3, 1, 1), (3, 2, 1), (3, 2, 0), (5, 1, 2), (1, 1, 0)]:
    cv = Conv2d(3, 4, k, rng, stride=s, padding=p)
    for what, fn in [("d/dx", lambda: check_layer_gradient(cv, xi.copy())), ("d/dW", lambda: check_layer_param_gradient(cv, xi.copy(), "W")),
                     ("d/dB", lambda: check_layer_param_gradient(cv, xi.copy(), "B"))]:
        e = fn()[1]; rows.append(dict(check=f"Conv2d k={k} s={s} p={p} {what}", max_rel_error=e, passed=e < 1e-5))
for (k, s) in [(2, 2), (3, 2), (2, 1)]:
    e = check_layer_gradient(MaxPool2d(k, s), rng.standard_normal((2, 3, 8, 8)))[1]
    rows.append(dict(check=f"MaxPool2d k={k} s={s} d/dx", max_rel_error=e, passed=e < 1e-5))
e = check_layer_gradient(BatchNorm2d(3), xi.copy())[1]; rows.append(dict(check="BatchNorm2d train d/dx", max_rel_error=e, passed=e < 1e-5))
gc_conv = pd.DataFrame(rows)
gc_conv.style.format({"max_rel_error": "{:.2e}"})
''')
code(r'''
cmp = pd.DataFrame(b2.compare_conv_with_torch())
print("all differences below 1e-6:", bool((cmp[["out", "dx", "dW", "dB"]] < 1e-6).all().all()))
cmp.style.format({c: "{:.1e}" for c in ["out", "dx", "dW", "dB"]})
''')
md(TEXT["b22_concl"])
code(r'''
r2 = pipeline.stage_b2()
cfg = r2["cfg"]; h = r2["hist"]
print("architecture: 3 x [Conv3x3 -> BN2d -> ReLU -> MaxPool2] (channels", cfg["widths"], f") -> FC({cfg['fc']}) -> BN -> ReLU -> Dropout({cfg['p']}) -> FC(43)")
print(f"epoch time on this CPU: mean {np.mean(h['epoch_time']):.0f}s, max {np.max(h['epoch_time']):.0f}s (limit 180 s); "
      f"total {r2['time']/60:.1f} min for {cfg['epochs']} epochs")
print(f"final validation accuracy {h['val_acc'][-1]:.4f}  ->  TEST accuracy = {r2['test']['test_acc']:.4f}  (target >= 0.90)")
fig, ax = plt.subplots(1, 3, figsize=(16, 3.6)); e = np.arange(1, cfg["epochs"] + 1)
ax[0].plot(e, h["loss"], "o-", label="train (augmented, incl. L2)"); ax[0].plot(e, h["val_loss"], "s--", label="validation")
ax[0].set(title="NumPy CNN: loss", xlabel="epoch", ylabel="cross-entropy"); ax[0].legend()
ax[1].plot(e, h["train_acc"], "o-", label="train (subset, eval mode)"); ax[1].plot(e, h["val_acc"], "s--", label="validation")
ax[1].axhline(0.90, color="k", lw=0.8, ls=":"); ax[1].set(title="NumPy CNN: accuracy", xlabel="epoch", ylabel="accuracy"); ax[1].legend()
ax[2].bar(e, h["epoch_time"], color="tab:gray", label="epoch time"); ax[2].axhline(180, color="r", ls="--", label="3-minute limit")
ax[2].set(title="NumPy CNN: time per epoch", xlabel="epoch", ylabel="seconds"); ax[2].legend()
plt.tight_layout(); plt.show()
''')
code(r'''
# the NumPy augmentation (no flips: they would turn 'keep left' into 'keep right')
from src.augment import augment_batch
sel = np.random.default_rng(S).choice(tr_idx, 8, replace=False)
Xs = pre_tr.transform(d["X_train"][sel], "NCHW")
aug = augment_batch(Xs, np.random.default_rng(1))
show = lambda z: np.clip((z.transpose(0, 2, 3, 1) * pre_tr.std + pre_tr.mean), 0, 1)
fig, ax = plt.subplots(2, 8, figsize=(12, 3.3))
for i in range(8):
    ax[0, i].imshow(show(Xs)[i]); ax[1, i].imshow(show(aug)[i]); ax[0, i].axis("off"); ax[1, i].axis("off")
ax[0, 0].set_title("original", loc="left"); ax[1, 0].set_title("augmented", loc="left")
fig.suptitle("NumPy augmentation: random rotation ±10°, scale 0.9-1.1, shift ±2 px, contrast/brightness"); plt.tight_layout(); plt.show()
''')
md(TEXT["b2_concl"])

# =========================================================================
md(TEXT["b31_intro"])
code(r'''
cc = pd.DataFrame(b3.crosscheck_mlp(r1["runs"][r1["best"]]))
print("all max |numpy - torch| below 1e-6:", bool((cc.max_abs_diff < 1e-6).all()))
cc.style.format({"max_abs_diff": "{:.1e}", "max_abs_value": "{:.2e}"})
''')
md(TEXT["b31_concl"])

md(TEXT["b32_intro"])
code(r'''
exps = pipeline.stage_b3_experiments()
fin = pipeline.stage_b3_final(exps)
log = read_log()
b32 = log[log.task == "B3.2"][["date", "name", "split", "epochs", "val_acc", "test_acc", "train_time_s", "notes"]].reset_index(drop=True)
display(b32.style.format({"val_acc": "{:.4f}", "test_acc": "{:.4f}", "train_time_s": "{:.0f}"}, na_rep="—"))
print(f"selected configuration: {fin['selected']} ({exps[fin['selected']]['n_params']:,} parameters)")
print(f"FINAL model (selected config retrained on all training images): TEST accuracy = {fin['test']['test_acc']:.4f}  "
      f"(human 0.9884, target >= 0.9885)")
''')
code(r'''
fig, ax = plt.subplots(1, 2, figsize=(13, 3.8))
for k, v in exps.items():
    e = np.arange(1, len(v["hist"]["val_acc"]) + 1)
    ax[0].plot(e, v["hist"]["val_loss"], label=k); ax[1].plot(e, 100 * np.array(v["hist"]["val_acc"]), label=f"{k}: {v['change'][:38]}")
ax[0].set(title="B3 experiments: validation loss", xlabel="epoch", ylabel="cross-entropy", yscale="log"); ax[0].legend()
ax[1].axhline(98.85, color="k", ls=":", lw=0.8, label="human 98.84%")
ax[1].set(title="B3 experiments: validation accuracy", xlabel="epoch", ylabel="accuracy (%)", ylim=(85, 100)); ax[1].legend(fontsize=7)
plt.tight_layout(); plt.show()
hf = fin["hist"]; e = np.arange(1, len(hf["loss"]) + 1)
fig, ax = plt.subplots(1, 2, figsize=(13, 3.3))
ax[0].plot(e, hf["loss"], "o-"); ax[0].set(title="Final model (all training data): training loss", xlabel="epoch", ylabel="label-smoothed CE")
ax[1].plot(e, hf["train_acc"], "o-"); ax[1].set(title="Final model: training accuracy on augmented batches", xlabel="epoch", ylabel="accuracy")
plt.tight_layout(); plt.show()
''')
md(TEXT["b32_concl"])

md(TEXT["b33_intro"])
code(r'''
imb = pipeline.stage_b3_imbalance(exps)
yte = d["y_test"]; n_tr = np.bincount(d["y_train"][~d["val_mask"]], minlength=43)
m_u = b3.class_metrics(yte, imb["unweighted_test"]["pred"]); m_w = b3.class_metrics(yte, imb["weighted"]["test"]["pred"])
vu, vy = imb["val_unweighted"]; vw, _ = imb["val_weighted"]
mv_u = b3.class_metrics(vy, vu); mv_w = b3.class_metrics(vy, vw)
rare5 = np.argsort(n_tr)[:5]
weak5 = np.argsort(m_u["recall"])[:5]
summary = pd.DataFrame({
    "val accuracy": [mv_u["acc"], mv_w["acc"]], "val balanced acc": [mv_u["balanced_acc"], mv_w["balanced_acc"]],
    "test accuracy": [m_u["acc"], m_w["acc"]], "test balanced acc": [m_u["balanced_acc"], m_w["balanced_acc"]],
    "test mean recall, 5 rarest": [m_u["recall"][rare5].mean(), m_w["recall"][rare5].mean()],
    "test mean recall, 5 weakest": [m_u["recall"][weak5].mean(), m_w["recall"][weak5].mean()]},
    index=[f"{imb['best']} (plain loss)", f"{imb['best']} + class weights"])
display(summary.style.format("{:.4f}"))
def cls_table(ids, title):
    t = pd.DataFrame({"class": ids, "name": [SIGN_NAMES[i] for i in ids], "train images": n_tr[ids],
                      "test images": np.bincount(yte, minlength=43)[ids],
                      "recall plain": m_u["recall"][ids], "recall weighted": m_w["recall"][ids]})
    print(title); display(t.style.format({"recall plain": "{:.4f}", "recall weighted": "{:.4f}"}).hide(axis="index"))
cls_table(rare5, "five rarest classes (fewest training images)")
cls_table(weak5, "five weakest classes (lowest test recall of the plain model)")
print("overlap between rarest and weakest:", sorted(set(rare5) & set(weak5)))
print("Spearman correlation(train images, recall plain) =", round(pd.Series(n_tr).corr(pd.Series(m_u["recall"]), method="spearman"), 3))
''')
code(r'''
from sklearn.metrics import confusion_matrix
pred_f = fin["test"]["pred"]
cm = confusion_matrix(yte, pred_f, labels=range(43))
fig, ax = plt.subplots(figsize=(9, 8))
im = ax.imshow(np.log10(cm + 1), cmap="viridis"); ax.grid(False)
ax.set(title=f"Confusion matrix of the final model on the test set (log10(count+1)); errors = {(pred_f != yte).sum()}",
       xlabel="predicted class", ylabel="true class", xticks=range(0, 43, 2), yticks=range(0, 43, 2))
plt.colorbar(im, ax=ax, fraction=0.046, label="log10(count + 1)"); plt.show()
off = cm.copy(); np.fill_diagonal(off, 0)
pairs = np.dstack(np.unravel_index(np.argsort(off.ravel())[::-1], off.shape))[0][:8]
print("most frequent confusions (true -> predicted: count)")
for t, p in pairs: print(f"  {t:2d} {SIGN_NAMES[t]:>22s} -> {p:2d} {SIGN_NAMES[p]:<22s}: {off[t, p]}")
''')
code(r'''
probs = fin["test"]["probs"]
for t, p in pairs[:2]:
    idx = np.flatnonzero((yte == t) & (pred_f == p))[:10]
    ref = d["X_train"][np.flatnonzero(d["y_train"] == p)[15]]
    fig, ax = plt.subplots(1, 11, figsize=(15, 1.9))
    for i in range(11): ax[i].axis("off")
    for i, j in enumerate(idx):
        ax[i].imshow(d["X_test"][j]); ax[i].set_title(f"p={probs[j, p]:.2f}", fontsize=8)
    ax[10].imshow(ref); ax[10].set_title(f"a real {p}", fontsize=8)
    fig.suptitle(f"true {t} ({SIGN_NAMES[t]}) predicted as {p} ({SIGN_NAMES[p]}): {len(idx)} of {off[t, p]} shown "
                 f"(p = predicted probability)", fontsize=10)
    plt.show()
''')
md(TEXT["b33_concl"])

# =========================================================================
md(TEXT["b4_intro"])
code(r'''
r4 = pipeline.stage_b4()
Xm, ym = b4.moons()
G, ext = b4.grid(Xm)
cols = plt.cm.tab20(np.linspace(0, 1, 20))
fig, ax = plt.subplots(1, 4, figsize=(18, 4.4))
for a, (name, res) in zip(ax, r4.items()):
    ep = res["epochs"]; ids = res["snaps"][ep]
    perm = np.random.default_rng(0).permutation(ids.max() + 1)
    a.imshow(cols[perm[ids] % 20].reshape(400, 400, 4), extent=ext, origin="lower", interpolation="nearest")
    m = b4.load_model(res)
    with torch.no_grad(): f = m(torch.from_numpy(G)); f = (f[:, 1] - f[:, 0]).numpy().reshape(400, 400)
    a.contour(np.linspace(ext[0], ext[1], 400), np.linspace(ext[2], ext[3], 400), f, levels=[0], colors="k", linewidths=2)
    a.scatter(Xm[:, 0], Xm[:, 1], c=np.where(ym == 1, "white", "black"), s=3, alpha=0.6)
    a.set(title=f"{name}: {res['counts'][ep]} regions, train acc {res['acc'][ep]:.3f}", xlabel="$x_1$", ylabel="$x_2$"); a.grid(False)
fig.suptitle("Linear regions (colour = activation pattern) and decision boundary (black) after training"); plt.tight_layout(); plt.show()
cnt = pd.DataFrame({name: res["counts"] for name, res in r4.items()}).T
cnt.columns = [f"epoch {c}" for c in cnt.columns]
cnt.insert(0, "hidden units", [sum(b4.ARCHS[n]) for n in cnt.index]); cnt
''')
code(r'''
fig, ax = plt.subplots(1, 2, figsize=(13, 3.8))
for name, res in r4.items():
    e, c = zip(*res["all_counts"]); ax[0].plot(e, c, label=name)
    tr = sorted(res["counts"]); ax[1].plot(range(len(tr)), [res["counts"][t] for t in tr], "o-", label=name)
    ax[1].set_xticks(range(len(tr)), [str(t) for t in tr])
ax[0].set(title="Number of linear regions during training (every 10 epochs)", xlabel="epoch", ylabel="regions on 400x400 grid", yscale="log"); ax[0].legend()
ax[1].set(title="Regions at epochs 0, 1, 5, 20 and the last", xlabel="epoch", ylabel="regions", yscale="log"); ax[1].legend()
plt.tight_layout(); plt.show()
# region maps of 2x16 at the tracked epochs
res = r4["2x16"]; eps = sorted(res["snaps"])
fig, ax = plt.subplots(1, len(eps), figsize=(3.6 * len(eps), 3.4))
for a, e in zip(ax, eps):
    ids = res["snaps"][e]; perm = np.random.default_rng(0).permutation(ids.max() + 1)
    a.imshow(cols[perm[ids] % 20].reshape(400, 400, 4), extent=ext, origin="lower", interpolation="nearest")
    a.set(title=f"2x16, epoch {e}: {res['counts'][e]} regions", xticks=[], yticks=[]); a.grid(False)
plt.tight_layout(); plt.show()
''')
code(r'''
# B4.4: one region's affine map from the weights and its activation pattern
res = r4["2x16"]; m = b4.load_model(res)
ids, R, pat = b4.region_map(m, G)
region = np.bincount(ids).argmax()               # the largest region
pts = np.flatnonzero(ids == region)
Aff, c = b4.affine_map(m, pat[pts[0]])
with torch.no_grad(): net_out = m(torch.from_numpy(G[pts])).double().numpy()
aff_out = G[pts].astype(np.float64) @ Aff.T + c
print(f"region {region}: {len(pts)} grid points, {int(pat[pts[0]].sum())} of {pat.shape[1]} units active")
print("A =\n", np.round(Aff, 4), "\nc =", np.round(c, 4))
print(f"max |network(x) - (A x + c)| over the region's grid points: {np.abs(net_out - aff_out).max():.2e}")
other = np.flatnonzero(ids != region)[:2000]
print(f"same affine map evaluated outside the region: max error {np.abs(m(torch.from_numpy(G[other])).detach().double().numpy() - (G[other] @ Aff.T + c)).max():.2f}")
''')
md(TEXT["b4_concl"])

md(TEXT["bugs"])
code(r'''
# Bug 1 (commit 2, fixed in commit 3): BatchNorm1d.backward treated the batch mean and variance as constants
class BuggyBatchNorm1d(BatchNorm1d):
    def backward(self, d_out):
        self.gamma.grad += (d_out * self.xhat).sum(0); self.beta.grad += d_out.sum(0)
        return d_out * self.gamma.value * self.inv_std
rng = np.random.default_rng(S); xb = rng.standard_normal((10, 7))
print("Bug 1  BatchNorm1d d/dx  buggy: rel. error %.2e   fixed: %.2e" % (
    check_layer_gradient(BuggyBatchNorm1d(7), xb.copy())[1], check_layer_gradient(BatchNorm1d(7), xb.copy())[1]))

# Bug 2 (commit 5, fixed in commit 6): col2im assigned instead of accumulating overlapping windows
import nnlib.conv as conv_mod
def buggy_col2im(dcols, x_shape, k, stride, ho, wo):
    n, c, h, w = x_shape
    dd = dcols.reshape(n, ho, wo, c, k, k).transpose(0, 3, 4, 5, 1, 2); dx = np.zeros(x_shape)
    for i in range(k):
        for j in range(k):
            dx[:, :, i:i + stride * ho:stride, j:j + stride * wo:stride] = dd[:, :, i, j]
    return dx
xc = rng.standard_normal((2, 3, 8, 8))
for (k, s) in [(3, 1), (2, 2)]:
    cv = Conv2d(3, 4, k, rng, stride=s, padding=0)
    good = check_layer_gradient(cv, xc.copy())[1]
    orig = conv_mod.col2im; conv_mod.col2im = buggy_col2im
    try: bad = check_layer_gradient(cv, xc.copy())[1]
    finally: conv_mod.col2im = orig
    print(f"Bug 2  Conv2d k={k} stride={s} d/dx  buggy: rel. error {bad:.2e}   fixed: {good:.2e}")
''')
md(TEXT["bugs_concl"])

md(TEXT["summary_intro"])
code(r'''
log = read_log()
print(f"experiments.csv: {len(log)} rows, written {log.date.min()} .. {log.date.max()}")
summary = pd.DataFrame([
    ["Track vs random split gap (MLP, val)", f"{gap_t.loc['MLP (B1 net)', 'gap (pp)']:.1f} pp", "show the gap"],
    ["B1.3 max rel. error (layers, loss, L2, full model)", f"{max(gc_layers.max_rel_error.max(), full.max_rel_error.max()):.1e}", "< 1e-5"],
    ["B2.1 max rel. error (Conv2d, MaxPool2d)", f"{gc_conv.max_rel_error.max():.1e}", "< 1e-5"],
    ["B1.4 overfit 32 images", f"100% at epoch {ov['first_epoch_100']}", "100% in <= 20 epochs"],
    ["B1.5 MLP test accuracy", f"{r1['test']['test_acc']:.4f}", ">= 0.82"],
    ["B2.2 Conv2d vs torch max diff", f"{cmp[['out','dx','dW','dB']].values.max():.1e}", "<= 1e-6"],
    ["B2.3 NumPy CNN mean epoch time", f"{np.mean(r2['hist']['epoch_time']):.0f} s", "< 180 s"],
    ["B2.3 NumPy CNN test accuracy", f"{r2['test']['test_acc']:.4f}", ">= 0.90"],
    ["B3.1 NumPy vs torch max diff", f"{cc.max_abs_diff.max():.1e}", "<= 1e-6"],
    ["B3.2 PyTorch CNN test accuracy", f"{fin['test']['test_acc']:.4f}", ">= 0.9885"],
    ["B3.3 balanced acc plain / weighted", f"{m_u['balanced_acc']:.4f} / {m_w['balanced_acc']:.4f}", "compare"],
], columns=["item", "result", "requirement"])
summary.style.hide(axis="index")
''')
md(TEXT["final"])

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = os.path.join(os.path.dirname(__file__), "..", "report.ipynb")
nbf.write(nb, out)
print("wrote", os.path.abspath(out), "with", len(cells), "cells")
