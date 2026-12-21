"""B4: linear regions of ReLU MLPs on make_moons."""
import time

import numpy as np
import torch
import torch.nn as nn

from .config import S
from .explog import log_run

ARCHS = {"1x8": [8], "1x32": [32], "1x128": [128], "2x16": [16, 16]}
TRACK_EPOCHS = [0, 1, 5, 20]


def moons():
    from sklearn.datasets import make_moons
    X, y = make_moons(n_samples=1000, noise=0.2, random_state=S)
    return X.astype(np.float32), y.astype(np.int64)


class MLP(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        dims = [2] + list(hidden)
        self.hidden = nn.ModuleList([nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:])])
        self.out = nn.Linear(dims[-1], 2)

    def forward(self, x, return_pattern=False):
        pats = []
        for l in self.hidden:
            z = l(x)
            pats.append(z > 0)
            x = torch.relu(z)
        out = self.out(x)
        return (out, torch.cat(pats, 1)) if return_pattern else out


def grid(X, n=400, margin=0.5):
    x0, x1 = X[:, 0].min() - margin, X[:, 0].max() + margin
    y0, y1 = X[:, 1].min() - margin, X[:, 1].max() + margin
    xs, ys = np.linspace(x0, x1, n), np.linspace(y0, y1, n)
    gx, gy = np.meshgrid(xs, ys)
    return np.stack([gx.ravel(), gy.ravel()], 1).astype(np.float32), (x0, x1, y0, y1)


@torch.no_grad()
def region_map(model, G):
    """Activation pattern of every grid point -> region id (0..R-1)."""
    _, pat = model(torch.from_numpy(G), return_pattern=True)
    pat = pat.numpy()
    packed = np.packbits(pat, axis=1)
    _, ids = np.unique(packed, axis=0, return_inverse=True)
    return ids.ravel(), int(ids.max() + 1), pat


def train_arch(name, epochs=300, lr=1e-2, batch=64):
    X, y = moons()
    G, ext = grid(X)
    torch.manual_seed(S)
    model = MLP(ARCHS[name])
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    lossf = nn.CrossEntropyLoss()
    Xt, yt = torch.from_numpy(X), torch.from_numpy(y)
    gen = torch.Generator().manual_seed(S)
    snaps, counts, acc_hist = {}, {}, {}
    track = sorted(set(TRACK_EPOCHS + [epochs]))
    all_counts = []

    def snapshot(ep):
        ids, r, _ = region_map(model, G)
        counts[ep] = r
        snaps[ep] = ids.astype(np.int32)
        with torch.no_grad():
            acc_hist[ep] = float((model(Xt).argmax(1) == yt).float().mean())

    snapshot(0)
    all_counts.append((0, counts[0]))
    t0 = time.time()
    for ep in range(1, epochs + 1):
        perm = torch.randperm(len(X), generator=gen)
        for i in range(0, len(X), batch):
            idx = perm[i:i + batch]
            loss = lossf(model(Xt[idx]), yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        if ep in track:
            snapshot(ep)
        if ep % 10 == 0 or ep in track:
            all_counts.append((ep, region_map(model, G)[1]))
    dt = time.time() - t0
    log_run("B4", f"moons MLP {name}", dict(hidden=ARCHS[name], epochs=epochs, lr=lr, batch=batch),
            val_acc=None, train_time_s=dt, epochs=epochs,
            notes=f"train acc {acc_hist[epochs]:.4f}; regions {counts[epochs]}")
    return dict(name=name, model_state={k: v.clone() for k, v in model.state_dict().items()},
                counts=counts, snaps=snaps, acc=acc_hist, all_counts=all_counts, extent=ext,
                epochs=epochs)


def load_model(res):
    m = MLP(ARCHS[res["name"]])
    m.load_state_dict(res["model_state"])
    return m


def affine_map(model, pattern):
    """For a fixed activation pattern the network is affine: f(x) = A x + c.
    pattern: boolean vector over all hidden units (layer by layer).
    D_l = diag(pattern of layer l);  A = W_out D_L W_L ... D_1 W_1."""
    A = np.eye(2)
    c = np.zeros(2)
    start = 0
    for l in model.hidden:
        W, b = l.weight.detach().double().numpy(), l.bias.detach().double().numpy()
        m = pattern[start:start + W.shape[0]].astype(float)
        start += W.shape[0]
        A = m[:, None] * (W @ A)
        c = m * (W @ c + b)
    Wo, bo = model.out.weight.detach().double().numpy(), model.out.bias.detach().double().numpy()
    return Wo @ A, Wo @ c + bo
