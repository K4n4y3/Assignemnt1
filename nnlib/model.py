"""Sequential model, training loop and evaluation helpers."""
import time

import numpy as np

from .losses import l2_regularization, softmax_with_cross_entropy


class Sequential:
    def __init__(self, layers, reg=0.0):
        self.layers = layers
        self.reg = reg

    # --- modes -----------------------------------------------------------
    def train(self):
        for l in self.layers:
            l.train()

    def eval(self):
        for l in self.layers:
            l.eval()

    # --- parameters ------------------------------------------------------
    def params(self):
        out = {}
        for i, l in enumerate(self.layers):
            for name, p in l.params().items():
                out[f"{i}.{type(l).__name__}.{name}"] = p
        return out

    def zero_grad(self):
        for p in self.params().values():
            p.zero_grad()

    def state_dict(self):
        sd = {k: p.value.copy() for k, p in self.params().items()}
        for i, l in enumerate(self.layers):
            if hasattr(l, "running_mean"):
                sd[f"{i}.running_mean"] = l.running_mean.copy()
                sd[f"{i}.running_var"] = l.running_var.copy()
        return sd

    def load_state_dict(self, sd):
        for k, p in self.params().items():
            p.value[...] = sd[k]
        for i, l in enumerate(self.layers):
            if hasattr(l, "running_mean"):
                l.running_mean = sd[f"{i}.running_mean"].copy()
                l.running_var = sd[f"{i}.running_var"].copy()

    # --- computation -----------------------------------------------------
    def forward(self, x):
        for l in self.layers:
            x = l.forward(x)
        return x

    def backward(self, d):
        for l in reversed(self.layers):
            d = l.backward(d)
        return d

    def l2_params(self):
        """Weights that L2 regularisation applies to: W of FC and conv
        layers. Biases and BatchNorm parameters are not regularised."""
        return [p for k, p in self.params().items() if k.endswith(".W")]

    def compute_loss_and_gradients(self, X, y, class_weights=None):
        """Forward + backward on one batch. Zeroes the gradients first.
        Returns the total loss (data loss + L2)."""
        self.zero_grad()
        logits = self.forward(X)
        loss, d = softmax_with_cross_entropy(logits, y, class_weights)
        self.backward(d)
        if self.reg > 0:
            for p in self.l2_params():
                l2, g = l2_regularization(p.value, self.reg)
                loss += l2
                p.grad += g
        return loss

    def predict_logits(self, X, batch_size=1024):
        was_training = [l.training for l in self.layers]
        self.eval()
        out = [self.forward(X[i:i + batch_size]) for i in range(0, len(X), batch_size)]
        for l, t in zip(self.layers, was_training):
            l.training = t
        return np.concatenate(out)

    def predict(self, X, batch_size=1024):
        return self.predict_logits(X, batch_size).argmax(axis=1)


def accuracy(pred, y):
    return float(np.mean(pred == y))


def fit(model, optimizer, X_train, y_train, X_val, y_val, epochs, batch_size, rng,
        scheduler=None, augment=None, class_weights=None, verbose=True, eval_train_subset=5000):
    """Mini-batch training. Shuffling uses ``rng``. Returns a history dict
    with per-epoch train loss, train accuracy (on a fixed subset, eval mode),
    val loss, val accuracy, learning rate and epoch time."""
    hist = {k: [] for k in ["loss", "train_acc", "val_loss", "val_acc", "lr", "epoch_time"]}
    n = len(X_train)
    sub = rng.choice(n, size=min(eval_train_subset, n), replace=False)
    for epoch in range(epochs):
        t0 = time.time()
        model.train()
        perm = rng.permutation(n)
        losses = []
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            xb, yb = X_train[idx], y_train[idx]
            if augment is not None:
                xb = augment(xb, rng)
            loss = model.compute_loss_and_gradients(xb, yb, class_weights)
            optimizer.step()
            losses.append(loss)
        lr = optimizer.lr
        if scheduler is not None:
            scheduler.step()
        dt = time.time() - t0
        val_logits = model.predict_logits(X_val)
        val_loss, _ = softmax_with_cross_entropy(val_logits, y_val)
        hist["loss"].append(float(np.mean(losses)))
        hist["train_acc"].append(accuracy(model.predict(X_train[sub]), y_train[sub]))
        hist["val_loss"].append(float(val_loss))
        hist["val_acc"].append(accuracy(val_logits.argmax(1), y_val))
        hist["lr"].append(lr)
        hist["epoch_time"].append(dt)
        if verbose:
            print(f"epoch {epoch + 1:3d}/{epochs}  loss {hist['loss'][-1]:.4f}  "
                  f"train {hist['train_acc'][-1]:.4f}  val {hist['val_acc'][-1]:.4f}  "
                  f"lr {lr:.2e}  {dt:.1f}s", flush=True)
    return hist
