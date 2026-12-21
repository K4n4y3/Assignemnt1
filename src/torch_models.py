"""PyTorch models for B3: the B1 MLP (for the cross-check) and CNNs."""
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------- B3.1 ----
class FixedMaskDropout(nn.Module):
    """Dropout whose mask can be set from outside (to match NumPy exactly)."""

    def __init__(self, p):
        super().__init__()
        self.p = p
        self.mask = None

    def forward(self, x):
        if not self.training:
            return x
        if self.mask is not None:
            return x * self.mask
        return F.dropout(x, self.p, True)


class TorchMLP(nn.Module):
    """FC(H) -> BN -> ReLU -> Dropout -> FC(H) -> BN -> ReLU -> FC(43)."""

    def __init__(self, d_in, h, n_classes=43, p=0.3):
        super().__init__()
        self.fc1 = nn.Linear(d_in, h)
        self.bn1 = nn.BatchNorm1d(h, momentum=0.1, eps=1e-5)
        self.drop = FixedMaskDropout(p)
        self.fc2 = nn.Linear(h, h)
        self.bn2 = nn.BatchNorm1d(h, momentum=0.1, eps=1e-5)
        self.fc3 = nn.Linear(h, n_classes)

    def forward(self, x):
        x = self.drop(F.relu(self.bn1(self.fc1(x))))
        x = F.relu(self.bn2(self.fc2(x)))
        return self.fc3(x)

    @torch.no_grad()
    def load_from_numpy(self, np_model):
        """np_model: nnlib Sequential with layers
        [FC, BN, ReLU, Dropout, FC, BN, ReLU, FC]. NumPy stores W as
        (in, out), PyTorch as (out, in)."""
        L = np_model.layers
        for tl, nl in [(self.fc1, L[0]), (self.fc2, L[4]), (self.fc3, L[7])]:
            tl.weight.copy_(torch.from_numpy(nl.W.value.T.copy()))
            tl.bias.copy_(torch.from_numpy(nl.B.value.copy()))
        for tb, nb in [(self.bn1, L[1]), (self.bn2, L[5])]:
            tb.weight.copy_(torch.from_numpy(nb.gamma.value.copy()))
            tb.bias.copy_(torch.from_numpy(nb.beta.value.copy()))
            tb.running_mean.copy_(torch.from_numpy(nb.running_mean.copy()))
            tb.running_var.copy_(torch.from_numpy(nb.running_var.copy()))


# ---------------------------------------------------------------- B3.2 ----
class ConvNet(nn.Module):
    """Blocks of [conv3x3-BN-ReLU] x convs_per_block + maxpool, then an MLP
    head. With bn=False the BatchNorm layers are replaced by identities."""

    def __init__(self, widths=(32, 64, 128), convs_per_block=2, fc=256, drop=0.5,
                 block_drop=0.0, bn=True, n_classes=43):
        super().__init__()
        layers, c = [], 3
        for w in widths:
            for _ in range(convs_per_block):
                layers += [nn.Conv2d(c, w, 3, padding=1, bias=not bn),
                           nn.BatchNorm2d(w) if bn else nn.Identity(), nn.ReLU(inplace=True)]
                c = w
            layers.append(nn.MaxPool2d(2))
            if block_drop > 0:
                layers.append(nn.Dropout2d(block_drop))
        self.features = nn.Sequential(*layers)
        side = 32 // 2 ** len(widths)
        self.head = nn.Sequential(
            nn.Flatten(), nn.Linear(c * side * side, fc),
            nn.BatchNorm1d(fc) if bn else nn.Identity(), nn.ReLU(inplace=True),
            nn.Dropout(drop), nn.Linear(fc, n_classes))

    def forward(self, x):
        return self.head(self.features(x))


def torch_augment(x, gen, max_rot=10.0, scale=(0.9, 1.1), max_shift=0.1,
                  contrast=(0.8, 1.2), brightness=0.2):
    """Random affine (rotation, scale, shift as a fraction of the half-width)
    via affine_grid/grid_sample, plus brightness/contrast. No flips."""
    n = x.shape[0]
    u = lambda lo, hi: torch.rand(n, generator=gen) * (hi - lo) + lo
    a = torch.deg2rad(u(-max_rot, max_rot))
    s = u(*scale)
    tx, ty = u(-max_shift, max_shift), u(-max_shift, max_shift)
    theta = torch.zeros(n, 2, 3)
    theta[:, 0, 0] = torch.cos(a) / s
    theta[:, 0, 1] = -torch.sin(a) / s
    theta[:, 1, 0] = torch.sin(a) / s
    theta[:, 1, 1] = torch.cos(a) / s
    theta[:, 0, 2], theta[:, 1, 2] = tx, ty
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="border", align_corners=False)
    return x * u(*contrast).view(n, 1, 1, 1) + u(-brightness, brightness).view(n, 1, 1, 1)


@torch.no_grad()
def predict_logits(model, X, batch_size=1024):
    model.eval()
    return torch.cat([model(X[i:i + batch_size]) for i in range(0, len(X), batch_size)])


def train_torch(model, X_tr, y_tr, X_val, y_val, epochs=20, batch_size=128, lr=2e-3,
                weight_decay=5e-4, label_smoothing=0.0, augment=True, class_weights=None,
                sampler_weights=None, seed=3005, verbose=True):
    """AdamW + one-cycle-style cosine schedule with 1 warm-up epoch.
    X_* are float tensors (N,3,32,32), y_* long tensors. If X_val is None
    no validation is done. Returns history dict."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    steps_per_epoch = math.ceil(len(X_tr) / batch_size)
    total = epochs * steps_per_epoch
    warm = steps_per_epoch

    def lr_lambda(step):
        if step < warm:
            return (step + 1) / warm
        t = (step - warm) / max(1, total - warm)
        return 0.5 * (1 + math.cos(math.pi * t))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    cw = None if class_weights is None else torch.as_tensor(class_weights, dtype=torch.float32)
    crit = nn.CrossEntropyLoss(weight=cw, label_smoothing=label_smoothing)
    hist = {k: [] for k in ["loss", "train_acc", "val_loss", "val_acc", "epoch_time"]}
    n = len(X_tr)
    for ep in range(epochs):
        t0 = time.time()
        model.train()
        if sampler_weights is not None:
            perm = torch.multinomial(torch.as_tensor(sampler_weights, dtype=torch.double), n,
                                     replacement=True, generator=gen)
        else:
            perm = torch.randperm(n, generator=gen)
        tot_loss, correct = 0.0, 0
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            xb, yb = X_tr[idx], y_tr[idx]
            if augment:
                xb = torch_augment(xb, gen)
            out = model(xb)
            loss = crit(out, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot_loss += loss.item() * len(idx)
            correct += (out.argmax(1) == yb).sum().item()
        dt = time.time() - t0
        hist["loss"].append(tot_loss / n)
        hist["train_acc"].append(correct / n)
        hist["epoch_time"].append(dt)
        if X_val is not None:
            lv = predict_logits(model, X_val)
            hist["val_loss"].append(F.cross_entropy(lv, y_val).item())
            hist["val_acc"].append((lv.argmax(1) == y_val).float().mean().item())
        if verbose:
            v = f"val {hist['val_acc'][-1]:.4f}" if X_val is not None else ""
            print(f"epoch {ep + 1:3d}/{epochs} loss {hist['loss'][-1]:.4f} "
                  f"train{'(aug)' if augment else ''} {hist['train_acc'][-1]:.4f} {v} {dt:.1f}s", flush=True)
    return hist
