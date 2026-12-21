"""Convolution and pooling via im2col (no Python loops over pixels).

Layout is NCHW, weights are (C_out, C_in, k, k) like PyTorch, so weights can
be copied between the two libraries without transposing."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .core import Layer, Param


def im2col(x, k, stride):
    """x: (N, C, H, W), already padded. Returns cols of shape
    (N*Ho*Wo, C*k*k) and (Ho, Wo). Built from a strided view; the only
    copy is the final reshape."""
    win = sliding_window_view(x, (k, k), axis=(2, 3))[:, :, ::stride, ::stride]
    n, c, ho, wo = win.shape[:4]
    cols = win.transpose(0, 2, 3, 1, 4, 5).reshape(n * ho * wo, c * k * k)
    return cols, ho, wo


def col2im(dcols, x_shape, k, stride, ho, wo):
    """Adjoint of im2col: scatter-add the column gradients back to the image.
    The loop runs over the k*k kernel offsets only; each iteration adds a
    whole strided slice, so overlapping windows accumulate."""
    n, c, h, w = x_shape
    d = dcols.reshape(n, ho, wo, c, k, k).transpose(0, 3, 4, 5, 1, 2)  # n c ki kj ho wo
    dx = np.zeros(x_shape, dtype=dcols.dtype)
    for i in range(k):
        for j in range(k):
            dx[:, :, i:i + stride * ho:stride, j:j + stride * wo:stride] += d[:, :, i, j]
    return dx


class Conv2d(Layer):
    def __init__(self, in_channels, out_channels, kernel_size, rng, stride=1, padding=0, dtype=np.float64):
        k = kernel_size
        fan_in = in_channels * k * k
        self.W = Param((rng.standard_normal((out_channels, in_channels, k, k)) * np.sqrt(2.0 / fan_in)).astype(dtype), "W")
        self.B = Param(np.zeros(out_channels, dtype=dtype), "B")
        self.k, self.stride, self.padding = k, stride, padding

    def forward(self, x):
        p = self.padding
        if p:
            x = np.pad(x, ((0, 0), (0, 0), (p, p), (p, p)))
        self.xp_shape = x.shape
        cols, ho, wo = im2col(x, self.k, self.stride)
        self.cols, self.ho, self.wo = cols, ho, wo
        f = self.W.value.shape[0]
        out = cols @ self.W.value.reshape(f, -1).T + self.B.value
        return out.reshape(x.shape[0], ho, wo, f).transpose(0, 3, 1, 2)

    def backward(self, d_out):
        f = self.W.value.shape[0]
        dmat = d_out.transpose(0, 2, 3, 1).reshape(-1, f)
        self.W.grad += (dmat.T @ self.cols).reshape(self.W.value.shape)
        self.B.grad += dmat.sum(axis=0)
        dcols = dmat @ self.W.value.reshape(f, -1)
        dx = col2im(dcols, self.xp_shape, self.k, self.stride, self.ho, self.wo)
        p = self.padding
        if p:
            dx = dx[:, :, p:-p, p:-p]
        return dx

    def params(self):
        return {"W": self.W, "B": self.B}


class MaxPool2d(Layer):
    def __init__(self, kernel_size=2, stride=None):
        self.k = kernel_size
        self.stride = stride or kernel_size

    def forward(self, x):
        k, s = self.k, self.stride
        win = sliding_window_view(x, (k, k), axis=(2, 3))[:, :, ::s, ::s]
        n, c, ho, wo = win.shape[:4]
        flat = win.reshape(n, c, ho, wo, k * k)
        self.argmax = flat.argmax(axis=-1)
        self.x_shape, self.ho, self.wo = x.shape, ho, wo
        return np.take_along_axis(flat, self.argmax[..., None], axis=-1)[..., 0]

    def backward(self, d_out):
        k, s = self.k, self.stride
        n, c, ho, wo = d_out.shape
        dwin = np.zeros((n, c, ho, wo, k * k), dtype=d_out.dtype)
        np.put_along_axis(dwin, self.argmax[..., None], d_out[..., None], axis=-1)
        dwin = dwin.reshape(n, c, ho, wo, k, k)
        dx = np.zeros(self.x_shape, dtype=d_out.dtype)
        for i in range(k):
            for j in range(k):
                dx[:, :, i:i + s * ho:s, j:j + s * wo:s] += dwin[..., i, j]
        return dx


class BatchNorm2d(Layer):
    """Spatial batch norm: BatchNorm1d over (N*H*W, C)."""

    def __init__(self, c, momentum=0.1, eps=1e-5, dtype=np.float64):
        from .layers import BatchNorm1d
        self.bn = BatchNorm1d(c, momentum, eps, dtype)

    def train(self):
        self.training = True
        self.bn.train()

    def eval(self):
        self.training = False
        self.bn.eval()

    @property
    def running_mean(self):
        return self.bn.running_mean

    @running_mean.setter
    def running_mean(self, v):
        self.bn.running_mean = v

    @property
    def running_var(self):
        return self.bn.running_var

    @running_var.setter
    def running_var(self, v):
        self.bn.running_var = v

    def forward(self, x):
        n, c, h, w = x.shape
        y = self.bn.forward(x.transpose(0, 2, 3, 1).reshape(-1, c))
        return y.reshape(n, h, w, c).transpose(0, 3, 1, 2)

    def backward(self, d_out):
        n, c, h, w = d_out.shape
        d = self.bn.backward(d_out.transpose(0, 2, 3, 1).reshape(-1, c))
        return d.reshape(n, h, w, c).transpose(0, 3, 1, 2)

    def params(self):
        return self.bn.params()
