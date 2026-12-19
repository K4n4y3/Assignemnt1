"""Dense layers: FullyConnected, ReLU, Dropout, BatchNorm1d, Flatten."""
import numpy as np

from .core import Layer, Param


class FullyConnected(Layer):
    """y = x W + b. He initialisation (suited to a following ReLU)."""

    def __init__(self, n_in, n_out, rng, dtype=np.float64):
        scale = np.sqrt(2.0 / n_in)
        self.W = Param((rng.standard_normal((n_in, n_out)) * scale).astype(dtype), "W")
        self.B = Param(np.zeros(n_out, dtype=dtype), "B")
        self.X = None

    def forward(self, x):
        self.X = x
        return x @ self.W.value + self.B.value

    def backward(self, d_out):
        self.W.grad += self.X.T @ d_out
        self.B.grad += d_out.sum(axis=0)
        return d_out @ self.W.value.T

    def params(self):
        return {"W": self.W, "B": self.B}


class ReLU(Layer):
    def forward(self, x):
        self.mask = x > 0
        return x * self.mask

    def backward(self, d_out):
        return d_out * self.mask


class Dropout(Layer):
    """Inverted dropout: in training, zero each unit with probability p and
    scale the survivors by 1/(1-p), so evaluation needs no rescaling.

    For gradient checking the mask can be frozen with ``freeze_mask(shape)``:
    then every forward pass reuses the same mask."""

    def __init__(self, p, rng):
        assert 0.0 <= p < 1.0
        self.p = p
        self.rng = rng
        self.mask = None
        self.frozen = False

    def _new_mask(self, shape, dtype):
        keep = self.rng.random(shape) >= self.p
        return keep.astype(dtype) / (1.0 - self.p)

    def freeze_mask(self, shape, dtype=np.float64):
        self.mask = self._new_mask(shape, dtype)
        self.frozen = True

    def unfreeze(self):
        self.frozen = False

    def forward(self, x):
        if not self.training or self.p == 0.0:
            self.mask = None
            return x
        if not self.frozen:
            self.mask = self._new_mask(x.shape, x.dtype)
        return x * self.mask

    def backward(self, d_out):
        if self.mask is None:
            return d_out
        return d_out * self.mask


class BatchNorm1d(Layer):
    """Batch normalisation over the batch axis of an (N, D) input.

    Training: normalise with the batch mean and (biased) variance and update
    the running statistics (unbiased variance, like PyTorch).
    Evaluation: normalise with the running statistics."""

    def __init__(self, n, momentum=0.1, eps=1e-5, dtype=np.float64):
        self.gamma = Param(np.ones(n, dtype=dtype), "gamma")
        self.beta = Param(np.zeros(n, dtype=dtype), "beta")
        self.running_mean = np.zeros(n, dtype=dtype)
        self.running_var = np.ones(n, dtype=dtype)
        self.momentum = momentum
        self.eps = eps

    def forward(self, x):
        if self.training:
            n = x.shape[0]
            mu = x.mean(axis=0)
            var = x.var(axis=0)
            m = self.momentum
            self.running_mean = (1 - m) * self.running_mean + m * mu
            unbiased = var * n / max(n - 1, 1)
            self.running_var = (1 - m) * self.running_var + m * unbiased
        else:
            mu, var = self.running_mean, self.running_var
        self.inv_std = 1.0 / np.sqrt(var + self.eps)
        self.xhat = (x - mu) * self.inv_std
        return self.gamma.value * self.xhat + self.beta.value

    def backward(self, d_out):
        self.gamma.grad += (d_out * self.xhat).sum(axis=0)
        self.beta.grad += d_out.sum(axis=0)
        dxhat = d_out * self.gamma.value
        if not self.training:
            return dxhat * self.inv_std
        n = d_out.shape[0]
        # x enters through xhat directly and through the batch mean and
        # variance; the last two terms are their contributions.
        return (self.inv_std / n) * (
            n * dxhat
            - dxhat.sum(axis=0)
            - self.xhat * (dxhat * self.xhat).sum(axis=0)
        )

    def params(self):
        return {"gamma": self.gamma, "beta": self.beta}


class Flatten(Layer):
    def forward(self, x):
        self.shape = x.shape
        return x.reshape(x.shape[0], -1)

    def backward(self, d_out):
        return d_out.reshape(self.shape)
