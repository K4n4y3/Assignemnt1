"""Core building blocks: Param and the Layer base class."""
import numpy as np


class Param:
    """A trainable parameter: holds the value and the accumulated gradient."""

    def __init__(self, value, name=""):
        self.value = value
        self.grad = np.zeros_like(value)
        self.name = name

    def zero_grad(self):
        self.grad[...] = 0

    def __repr__(self):
        return f"Param({self.name}, shape={self.value.shape})"


class Layer:
    """Base class. Every layer has forward/backward and may own Params."""

    training = True

    def forward(self, x):
        raise NotImplementedError

    def backward(self, d_out):
        raise NotImplementedError

    def params(self):
        return {}

    def train(self):
        self.training = True

    def eval(self):
        self.training = False

    def __call__(self, x):
        return self.forward(x)
